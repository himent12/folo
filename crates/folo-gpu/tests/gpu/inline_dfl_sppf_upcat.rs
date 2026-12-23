//! GPU integration tests for Wave 2 PR-2B:
//! 1. Inline DFL moments + entropy (`STATS_MASK`) in `detect.wgsl` and `sites_decode.wgsl`
//! 2. Fused single-dispatch 3-stage `sppf_maxpool3` across all 3 modes (F32 & F16, NaN-poisoned, bit-exact)
//! 3. Batched & generalized `project_upcat2x` (`B >= 1`, `folo2-n-plus` & `folo-s` tuples, TC/portable routing)

use std::cmp::Ordering;

use folo_core::backend::DETECT_RECORD_WORDS;
use folo_core::rng::Rng;
use folo_core::{ClassSites, DType, DetectDecode, Error as CoreError, Tensor, with_no_grad};
use folo_gpu::{
    DETECT_STATS_ENTROPY, DETECT_STATS_MOMENTS, ForwardPlans, detect_candidates_with_stats,
    detect_decode_sites_with_iou_stats, detect_decode_sites_with_stats, detect_record_words,
    try_project_upcat2x, try_sppf_maxpool3,
};

use super::{
    PoisonGuard, TEST_LOCK, TcDevs, assert_close, assert_plan_replays, assert_registered, f16_bits, f32_bits,
    f32s, private_dev, private_no_f16_dev, quant_f16, to_dev, trace_ops,
};

fn sigmoid_cpu(x: f32) -> f32 {
    if x.is_nan() {
        x
    } else if x <= -88.722_84 {
        0.0
    } else if x >= 0.0 {
        1.0 / (1.0 + (-x).exp())
    } else {
        let e = x.exp();
        e / (1.0 + e)
    }
}

fn fuse_cls_iou_cpu(p_cls: f32, p_iou: f32, alpha: f32) -> f32 {
    if alpha == 0.0 {
        p_cls
    } else if alpha == 1.0 {
        p_iou
    } else {
        let s = if p_cls.is_nan() { f32::NAN } else { p_cls.clamp(0.0, 1.0) };
        if alpha == 0.5 { (s * p_iou).sqrt() } else { s.powf(1.0 - alpha) * p_iou.powf(alpha) }
    }
}

/// CPU reference for DFL side `(mean, second_moment, entropy)` on one side's `rm` logits.
fn cpu_dfl_side(logits: &[f32]) -> (f32, f32, f32) {
    let mut m = logits[0];
    let mut bad = m.is_nan();
    for &v in &logits[1..] {
        bad |= v.is_nan();
        m = m.max(v);
    }
    if bad || !m.is_finite() {
        return (f32::NAN, f32::NAN, f32::NAN);
    }
    let (mut z, mut e, mut e2, mut su) = (0.0f64, 0.0f64, 0.0f64, 0.0f64);
    for (k, &v) in logits.iter().enumerate() {
        let u = (v - m) as f64;
        let p = u.exp();
        let kf = k as f64;
        z += p;
        e += p * kf;
        e2 += p * kf * kf;
        if p > 0.0 {
            su += p * u;
        }
    }
    let inv_z = 1.0 / z;
    let m1 = (e * inv_z) as f32;
    let m2 = (e2 * inv_z) as f32;
    let ent = (z.ln() - su * inv_z).max(0.0) as f32;
    (m1, m2, ent)
}

#[derive(Clone)]
struct InlineRec {
    anchor: u32,
    class: u32,
    score: f32,
    bbox: [f32; 4],
    m1: Option<[f32; 4]>,
    m2: Option<[f32; 4]>,
    ent: Option<f32>,
}

fn unpack_inline(
    words: &[u32],
    b: usize,
    slots: usize,
    header: usize,
    stats_mask: u32,
) -> Vec<Vec<InlineRec>> {
    let rec_w = detect_record_words(stats_mask);
    let stride = header + rec_w * slots;
    let has_m = (stats_mask & DETECT_STATS_MOMENTS) != 0;
    let has_e = (stats_mask & DETECT_STATS_ENTROPY) != 0;
    (0..b)
        .map(|img| {
            let row = &words[img * stride..(img + 1) * stride];
            if header == 2 {
                assert_eq!(row[1], 0, "unexpected overflow flag");
            }
            let n = row[0] as usize;
            assert!(n <= slots, "count {n} > {slots}");
            let mut out = Vec::with_capacity(n);
            for r in row[header..header + rec_w * n].chunks_exact(rec_w) {
                let mut off = DETECT_RECORD_WORDS;
                let (m1, m2) = if has_m {
                    let a = [
                        f32::from_bits(r[off]),
                        f32::from_bits(r[off + 1]),
                        f32::from_bits(r[off + 2]),
                        f32::from_bits(r[off + 3]),
                    ];
                    let b = [
                        f32::from_bits(r[off + 4]),
                        f32::from_bits(r[off + 5]),
                        f32::from_bits(r[off + 6]),
                        f32::from_bits(r[off + 7]),
                    ];
                    off += 8;
                    (Some(a), Some(b))
                } else {
                    (None, None)
                };
                let ent = has_e.then(|| f32::from_bits(r[off]));
                out.push(InlineRec {
                    anchor: r[0],
                    class: r[1],
                    score: f32::from_bits(r[2]),
                    bbox: [
                        f32::from_bits(r[3]),
                        f32::from_bits(r[4]),
                        f32::from_bits(r[5]),
                        f32::from_bits(r[6]),
                    ],
                    m1,
                    m2,
                    ent,
                });
            }
            out.sort_by_key(|r| r.anchor);
            out
        })
        .collect()
}

fn make_anchors(levels: &[(usize, usize, f32)]) -> (Tensor, Vec<f32>, usize) {
    let a: usize = levels.iter().map(|&(h, w, _)| h * w).sum();
    let mut anc = Vec::with_capacity(3 * a);
    for k in 0..3 {
        for &(h, w, s) in levels {
            anc.extend((0..h * w).map(|p| [(p % w) as f32 + 0.5, (p / w) as f32 + 0.5, s][k]));
        }
    }
    (Tensor::from_vec(anc.clone(), [3, a]).unwrap(), anc, a)
}

#[track_caller]
fn assert_f32_or_nan(got: f32, want: f32, tol: f32, label: &str) {
    if want.is_nan() {
        assert!(got.is_nan(), "{label}: expected NaN, got {got}");
    } else {
        assert!(got.is_finite() && (got - want).abs() <= tol, "{label}: got {got}, want {want} (tol={tol})");
    }
}

#[test]
fn inline_dfl_stats_detect_and_sites_match_cpu_and_dfl_stats_kernel() {
    let _guard = TEST_LOCK.read().unwrap();
    let Some((dev, ctx)) = private_dev() else { return };
    if ctx.caps().max_storage_buffers < 5 {
        return;
    }

    let levels = [(8usize, 8usize, 8.0f32), (4, 4, 16.0)];
    let (anc_cpu, anc_vec, a) = make_anchors(&levels);
    let anc_gpu = anc_cpu.to_device(dev).unwrap();
    let dts: &[DType] = if ctx.caps().shader_f16 { &[DType::F32, DType::F16] } else { &[DType::F32] };

    // Test both R <= 32 (register-cached, rm = 16) and R > 32 (streaming loop, rm = 34), B = 1 and B = 4.
    for &(b, rm, nc) in &[(1usize, 16usize, 4usize), (4, 16, 6), (2, 34, 4)] {
        for &dt in dts {
            let mut rng = Rng::seed(700 + (b * 31 + rm * 7 + usize::from(dt == DType::F16)) as u64);
            let mut box_v = f32s(&Tensor::rand_uniform([b, 4 * rm, a], -4.0, 4.0, &mut rng));
            let mut cls_v = f32s(&Tensor::rand_uniform([b, nc, a], -1.5, 2.0, &mut rng));
            let iou_v = f32s(&Tensor::rand_uniform([b, 1, a], -2.0, 2.0, &mut rng));

            // Inject extreme & degenerate box logits on guaranteed-passing anchors 0..5 of image 0.
            cls_v[..6].fill(6.0);
            let bidx = |img: usize, side: usize, k: usize, an: usize| ((img * 4 + side) * rm + k) * a + an;
            // Anchor 0: uniform zeros (max entropy = ln(rm))
            for side in 0..4 {
                for k in 0..rm {
                    box_v[bidx(0, side, k, 0)] = 0.0;
                }
            }
            // Anchor 1: one-hot ([-inf, ..., 10.0, ..., -inf]) -> zero entropy
            for side in 0..4 {
                for k in 0..rm {
                    box_v[bidx(0, side, k, 1)] = if k == (side * 3) % rm { 10.0 } else { f32::NEG_INFINITY };
                }
            }
            // Anchor 2: NaN on side 1
            box_v[bidx(0, 1, 3, 2)] = f32::NAN;
            // Anchor 3: +inf on side 2
            box_v[bidx(0, 2, 1, 3)] = f32::INFINITY;
            // Anchor 4: all -inf on side 0
            for k in 0..rm {
                box_v[bidx(0, 0, k, 4)] = f32::NEG_INFINITY;
            }
            // Anchor 5: large magnitude +-80 (F32) / +-20 (F16) to test max-shift stability
            let big = if dt == DType::F16 { 20.0 } else { 80.0 };
            for side in 0..4 {
                for k in 0..rm {
                    box_v[bidx(0, side, k, 5)] = if k == rm - 1 { big } else { -big };
                }
            }

            let box_cpu = Tensor::from_vec(box_v, [b, 4 * rm, a]).unwrap();
            let cls_cpu = Tensor::from_vec(cls_v, [b, nc, a]).unwrap();
            let iou_cpu = Tensor::from_vec(iou_v, [b, 1, a]).unwrap();
            let box_ref = f32s(&if dt == DType::F16 { quant_f16(&box_cpu) } else { box_cpu.clone() });
            let cls_ref = f32s(&if dt == DType::F16 { quant_f16(&cls_cpu) } else { cls_cpu.clone() });
            let iou_ref = f32s(&if dt == DType::F16 { quant_f16(&iou_cpu) } else { iou_cpu.clone() });

            let box_g = to_dev(&box_cpu, dev, dt);
            let cls_g = to_dev(&cls_cpu, dev, dt);
            let iou_g = to_dev(&iou_cpu, dev, dt);

            let conf = 0.40f32;
            let dec = DetectDecode { reg_max: rm, num_classes: nc, conf };

            for &(use_iou, alpha) in &[(false, 0.0f32), (true, 0.25f32)] {
                let iou_opt = use_iou.then_some(&iou_g);
                for stats_mask in
                    [DETECT_STATS_MOMENTS, DETECT_STATS_ENTROPY, DETECT_STATS_MOMENTS | DETECT_STATS_ENTROPY]
                {
                    let (words_t, ops) = trace_ops(&ctx, || {
                        detect_candidates_with_stats(
                            &box_g, &cls_g, iou_opt, &anc_gpu, &dec, alpha, stats_mask,
                        )
                        .unwrap()
                        .unwrap()
                    });
                    let op_names: Vec<&str> = ops.iter().map(|o| o.name).collect();
                    assert!(
                        op_names.contains(&"detect") && !op_names.contains(&"det_dfl_stats"),
                        "expected single-pass detect without det_dfl_stats, got {op_names:?}"
                    );
                    let got = unpack_inline(&words_t.to_vec::<u32>().unwrap(), b, a, 1, stats_mask);

                    // Bit-exact comparison against standalone `folo_gpu::detect::dfl_stats` when `rm <= 32`.
                    let standalone = if rm <= 32 {
                        let want_m = (stats_mask & DETECT_STATS_MOMENTS) != 0;
                        let want_e = (stats_mask & DETECT_STATS_ENTROPY) != 0;
                        let st = folo_gpu::detect::dfl_stats(&box_g, rm, want_m, want_e).unwrap().unwrap();
                        Some((f32s(&st), (if want_m { 8 } else { 0 }) + usize::from(want_e)))
                    } else {
                        None
                    };

                    for img in 0..b {
                        let mut expected_anchors = Vec::new();
                        for an in 0..a {
                            let p_iou = if use_iou { sigmoid_cpu(iou_ref[img * a + an]) } else { 1.0 };
                            let (mut bc, mut bs) = (0u32, f32::NEG_INFINITY);
                            for c in 0..nc {
                                let p = sigmoid_cpu(cls_ref[(img * nc + c) * a + an]);
                                let sc = if use_iou { fuse_cls_iou_cpu(p, p_iou, alpha) } else { p };
                                if c == 0 || sc > bs {
                                    (bc, bs) = (c as u32, sc);
                                }
                            }
                            if bs.partial_cmp(&conf) == Some(Ordering::Greater) {
                                expected_anchors.push((an as u32, bc, bs));
                            }
                        }
                        assert_eq!(got[img].len(), expected_anchors.len(), "b={b} rm={rm} dt={dt:?}");
                        for (rec, &(an, bc, bs)) in got[img].iter().zip(&expected_anchors) {
                            assert_eq!((rec.anchor, rec.class), (an, bc));
                            assert!((rec.score - bs).abs() <= 2e-5);
                            let an_u = an as usize;
                            let mut esum = 0.0f32;
                            let mut enan = false;
                            for side in 0..4 {
                                let logits: Vec<f32> =
                                    (0..rm).map(|k| box_ref[bidx(img, side, k, an_u)]).collect();
                                let (cm1, cm2, cent) = cpu_dfl_side(&logits);
                                let (ax, ay, st) = (anc_vec[an_u], anc_vec[a + an_u], anc_vec[2 * a + an_u]);
                                let want_box = match side {
                                    0 => (ax - cm1) * st,
                                    1 => (ay - cm1) * st,
                                    2 => (ax + cm1) * st,
                                    _ => (ay + cm1) * st,
                                };
                                assert_f32_or_nan(
                                    rec.bbox[side],
                                    want_box,
                                    1e-3 * (1.0 + want_box.abs()),
                                    "bbox",
                                );
                                if let (Some(gm1), Some(gm2)) = (rec.m1, rec.m2) {
                                    assert_f32_or_nan(gm1[side], cm1, 5e-5, "m1");
                                    assert_f32_or_nan(gm2[side], cm2, 5e-4, "m2");
                                    if let Some((ref st_v, ch)) = standalone {
                                        let sm1 = st_v[(img * ch + side) * a + an_u];
                                        let sm2 = st_v[(img * ch + 4 + side) * a + an_u];
                                        if sm1.is_nan() {
                                            assert!(gm1[side].is_nan());
                                        } else {
                                            assert_eq!(gm1[side].to_bits(), sm1.to_bits(), "m1 bit-exact");
                                        }
                                        if sm2.is_nan() {
                                            assert!(gm2[side].is_nan());
                                        } else {
                                            assert_eq!(gm2[side].to_bits(), sm2.to_bits(), "m2 bit-exact");
                                        }
                                    }
                                }
                                if cent.is_nan() {
                                    enan = true;
                                } else {
                                    esum += cent;
                                }
                            }
                            if let Some(ge) = rec.ent {
                                let want_e = if enan { f32::NAN } else { 0.25 * esum };
                                assert_f32_or_nan(ge, want_e, 5e-5, "entropy");
                                if let Some((ref st_v, ch)) = standalone {
                                    let se_ch = if (stats_mask & DETECT_STATS_MOMENTS) != 0 { 8 } else { 0 };
                                    let se = st_v[(img * ch + se_ch) * a + an_u];
                                    if se.is_nan() {
                                        assert!(ge.is_nan());
                                    } else {
                                        assert_eq!(ge.to_bits(), se.to_bits(), "entropy bit-exact");
                                    }
                                }
                            }
                        }
                    }

                    // Also test `detect_decode_sites_with_stats` / `detect_decode_sites_with_iou_stats`
                    // on the exact same tensors split across the 2 levels.
                    if !use_iou {
                        let mut level_tensors = Vec::new();
                        let mut start = 0usize;
                        for &(lh, lw, lstride) in &levels {
                            let la = lh * lw;
                            let cls_l = cls_g.narrow(2, start, la).unwrap().reshape([b, nc, lh, lw]).unwrap();
                            let (sites, recs, _field) =
                                cls_l.detect_class_sites(&ClassSites { conf, cap: la }).unwrap().unwrap();
                            let s_host = sites.to_vec::<u32>().unwrap();
                            let box_l = box_g.narrow(2, start, la).unwrap();
                            // Gather box logits at the selected sites into [B, 4*rm, cap]
                            let box_l_f32 = f32s(&box_l);
                            let mut raw_sites = vec![0.0f32; b * 4 * rm * la];
                            for img in 0..b {
                                let row = &s_host[img * (1 + la)..(img + 1) * (1 + la)];
                                let n = row[0] as usize;
                                for slot in 0..n {
                                    let cell = row[1 + slot] as usize;
                                    for ch in 0..4 * rm {
                                        raw_sites[(img * 4 * rm + ch) * la + slot] =
                                            box_l_f32[(img * 4 * rm + ch) * la + cell];
                                    }
                                }
                            }
                            let raw_g =
                                to_dev(&Tensor::from_vec(raw_sites, [b, 4 * rm, la]).unwrap(), dev, dt);
                            level_tensors.push((raw_g, sites, recs, lw, lstride, start));
                            start += la;
                        }
                        let parts: Vec<_> = level_tensors
                            .iter()
                            .map(|(r, s, rc, lw, st, beg)| (r, s, rc, *lw, *st, *beg))
                            .collect();
                        let (s_words, s_ops) = trace_ops(&ctx, || {
                            detect_decode_sites_with_stats(&parts, rm, stats_mask).unwrap().unwrap()
                        });
                        let s_names: Vec<&str> = s_ops.iter().map(|o| o.name).collect();
                        assert!(
                            s_names.contains(&"sites_decode") && !s_names.contains(&"det_dfl_stats"),
                            "expected single-pass sites_decode without det_dfl_stats, got {s_names:?}"
                        );
                        let s_got = unpack_inline(&s_words.to_vec::<u32>().unwrap(), b, a, 2, stats_mask);
                        for img in 0..b {
                            assert_eq!(s_got[img].len(), got[img].len(), "sites count mismatch");
                            for (sr, dr) in s_got[img].iter().zip(&got[img]) {
                                assert_eq!(
                                    (sr.anchor, sr.class, sr.score.to_bits()),
                                    (dr.anchor, dr.class, dr.score.to_bits())
                                );
                                for k in 0..4 {
                                    assert_eq!(sr.bbox[k].is_nan(), dr.bbox[k].is_nan());
                                    if !dr.bbox[k].is_nan() {
                                        assert_eq!(sr.bbox[k].to_bits(), dr.bbox[k].to_bits());
                                    }
                                }
                                if let (Some(sm1), Some(dm1)) = (sr.m1, dr.m1) {
                                    for k in 0..4 {
                                        assert_eq!(sm1[k].is_nan(), dm1[k].is_nan());
                                        if !dm1[k].is_nan() {
                                            assert_eq!(sm1[k].to_bits(), dm1[k].to_bits());
                                        }
                                    }
                                }
                                if let (Some(sm2), Some(dm2)) = (sr.m2, dr.m2) {
                                    for k in 0..4 {
                                        assert_eq!(sm2[k].is_nan(), dm2[k].is_nan());
                                        if !dm2[k].is_nan() {
                                            assert_eq!(sm2[k].to_bits(), dm2[k].to_bits());
                                        }
                                    }
                                }
                                if let (Some(se), Some(de)) = (sr.ent, dr.ent) {
                                    assert_eq!(se.is_nan(), de.is_nan());
                                    if !de.is_nan() {
                                        assert_eq!(se.to_bits(), de.to_bits());
                                    }
                                }
                            }
                        }

                        // Also exercise `detect_decode_sites_with_iou_stats` using the prefilter `pre_conf`
                        // required by `detect_decode_sites_with_iou` so every post-fusion survivor is admitted.
                        let pre_conf = (conf.powf(1.0 / (1.0 - 0.25)) - 1e-4).max(0.0);
                        let box_g_f32 = f32s(&box_g);
                        let iou_l_f32 = f32s(&iou_g);
                        let mut iou_level_tensors = Vec::new();
                        let mut iou_tensors = Vec::new();
                        let mut cls_tensors = Vec::new();
                        start = 0;
                        for &(lh, lw2, lstride) in &levels {
                            let la = lh * lw2;
                            let cls_l =
                                cls_g.narrow(2, start, la).unwrap().reshape([b, nc, lh, lw2]).unwrap();
                            let (sites, recs, _field) = cls_l
                                .detect_class_sites(&ClassSites { conf: pre_conf, cap: la })
                                .unwrap()
                                .unwrap();
                            let s_host = sites.to_vec::<u32>().unwrap();
                            let mut raw_sites = vec![0.0f32; b * 4 * rm * la];
                            let mut iou_sites = vec![0.0f32; b * la];
                            for img in 0..b {
                                let row = &s_host[img * (1 + la)..(img + 1) * (1 + la)];
                                for slot in 0..row[0] as usize {
                                    let cell = row[1 + slot] as usize;
                                    for ch in 0..4 * rm {
                                        raw_sites[(img * 4 * rm + ch) * la + slot] =
                                            box_g_f32[(img * 4 * rm + ch) * a + start + cell];
                                    }
                                    iou_sites[img * la + slot] = iou_l_f32[img * a + start + cell];
                                }
                            }
                            let raw_g =
                                to_dev(&Tensor::from_vec(raw_sites, [b, 4 * rm, la]).unwrap(), dev, dt);
                            iou_level_tensors.push((raw_g, sites, recs, lw2, lstride, start));
                            iou_tensors.push(to_dev(
                                &Tensor::from_vec(iou_sites, [b, 1, la]).unwrap(),
                                dev,
                                dt,
                            ));
                            cls_tensors.push(cls_l);
                            start += la;
                        }
                        let iou_parts: Vec<_> = iou_level_tensors
                            .iter()
                            .map(|(r, s, rc, lw, st, beg)| (r, s, rc, *lw, *st, *beg))
                            .collect();
                        let iou_refs: Vec<&Tensor> = iou_tensors.iter().collect();
                        let cls_refs: Vec<&Tensor> = cls_tensors.iter().collect();
                        let (si_words, si_ops) = trace_ops(&ctx, || {
                            detect_decode_sites_with_iou_stats(
                                &iou_parts, &iou_refs, &cls_refs, rm, conf, 0.25, stats_mask,
                            )
                            .unwrap()
                            .unwrap()
                        });
                        let si_names: Vec<&str> = si_ops.iter().map(|o| o.name).collect();
                        assert!(
                            si_names.contains(&"sites_decode_iou") && !si_names.contains(&"det_dfl_stats"),
                            "expected sites_decode_iou without det_dfl_stats, got {si_names:?}"
                        );
                        let si_got = unpack_inline(&si_words.to_vec::<u32>().unwrap(), b, a, 2, stats_mask);
                        // Every emitted IoU site (including count, m1, m2, and entropy) must match CPU reference.
                        for img in 0..b {
                            let mut want_iou = Vec::new();
                            for an in 0..a {
                                let p_iou = sigmoid_cpu(iou_ref[img * a + an]);
                                let (mut bc, mut bs) = (0u32, f32::NEG_INFINITY);
                                for c in 0..nc {
                                    let p = sigmoid_cpu(cls_ref[(img * nc + c) * a + an]);
                                    let sc = fuse_cls_iou_cpu(p, p_iou, 0.25);
                                    if c == 0 || sc > bs {
                                        (bc, bs) = (c as u32, sc);
                                    }
                                }
                                if bs.partial_cmp(&conf) == Some(Ordering::Greater) {
                                    want_iou.push((an as u32, bc, bs));
                                }
                            }
                            assert_eq!(si_got[img].len(), want_iou.len(), "sites_iou count mismatch");
                            for (sr, &(an, bc, bs)) in si_got[img].iter().zip(&want_iou) {
                                assert_eq!((sr.anchor, sr.class), (an, bc));
                                assert!((sr.score - bs).abs() <= 2e-5);
                                let an_u = an as usize;
                                let (mut esum, mut enan) = (0.0f32, false);
                                for side in 0..4 {
                                    let logits: Vec<f32> =
                                        (0..rm).map(|k| box_ref[bidx(img, side, k, an_u)]).collect();
                                    let (cm1, cm2, cent) = cpu_dfl_side(&logits);
                                    if let (Some(gm1), Some(gm2)) = (sr.m1, sr.m2) {
                                        assert_f32_or_nan(gm1[side], cm1, 5e-5, "sites_iou m1");
                                        assert_f32_or_nan(gm2[side], cm2, 5e-4, "sites_iou m2");
                                    }
                                    if cent.is_nan() {
                                        enan = true;
                                    } else {
                                        esum += cent;
                                    }
                                }
                                if let Some(ge) = sr.ent {
                                    let want_e = if enan { f32::NAN } else { 0.25 * esum };
                                    assert_f32_or_nan(ge, want_e, 5e-5, "sites_iou entropy");
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    // ForwardPlans replay for detect_candidates_with_stats.
    let mut rng = Rng::seed(777);
    let cls_ext = to_dev(&Tensor::rand_uniform([1, 4, a], -1.0, 2.0, &mut rng), dev, DType::F32);
    let dec = DetectDecode { reg_max: 16, num_classes: 4, conf: 0.4 };
    let plans = ForwardPlans::new();
    let list_ext = |f: &mut dyn FnMut(&Tensor)| {
        f(&cls_ext);
        f(&anc_gpu);
    };
    with_no_grad(|| {
        for step in 0..4 {
            let bx = to_dev(&Tensor::rand_uniform([1, 64, a], -3.0, 3.0, &mut rng), dev, DType::F32);
            let direct =
                detect_candidates_with_stats(&bx, &cls_ext, None, &anc_gpu, &dec, 0.0, 3).unwrap().unwrap();
            let planned = plans
                .run(&[901], &bx, &list_ext, |inp| {
                    Ok::<_, CoreError>(vec![
                        detect_candidates_with_stats(inp, &cls_ext, None, &anc_gpu, &dec, 0.0, 3)?.unwrap(),
                    ])
                })
                .unwrap();
            let sort_raw = |w: &[u32]| {
                let n = w[0] as usize;
                let mut rows: Vec<[u32; 16]> = w[1..1 + 16 * n].as_chunks::<16>().0.to_vec();
                rows.sort_by_key(|r| r[0]);
                (n, rows)
            };
            assert_eq!(
                sort_raw(&planned[0].to_vec::<u32>().unwrap()),
                sort_raw(&direct.to_vec::<u32>().unwrap()),
                "inline detect plan step {step}"
            );
        }
    });
    assert!(plans.replays() >= 2 && plans.refusal().is_none());

    // Shared-StorageCell views (narrow slices of one packed head tensor) must not deadlock.
    let packed = to_dev(&Tensor::rand_uniform([1, 68, a], -2.0, 2.0, &mut rng), dev, DType::F32);
    let bx_view = packed.narrow(1, 0, 64).unwrap();
    let cl_view = packed.narrow(1, 64, 4).unwrap();
    let got_shared =
        detect_candidates_with_stats(&bx_view, &cl_view, None, &anc_gpu, &dec, 0.0, 3).unwrap().unwrap();
    let got_dense = detect_candidates_with_stats(
        &bx_view.contiguous().unwrap(),
        &cl_view.contiguous().unwrap(),
        None,
        &anc_gpu,
        &dec,
        0.0,
        3,
    )
    .unwrap()
    .unwrap();
    assert_eq!(
        unpack_inline(&got_shared.to_vec::<u32>().unwrap(), 1, a, 1, 3)[0].len(),
        unpack_inline(&got_dense.to_vec::<u32>().unwrap(), 1, a, 1, 3)[0].len(),
        "shared-StorageCell view parity"
    );

    // Invalid stats_mask is rejected on a GPU device.
    let bx_bad = to_dev(&Tensor::zeros([1, 64, a]), dev, DType::F32);
    assert!(detect_candidates_with_stats(&bx_bad, &cls_ext, None, &anc_gpu, &dec, 0.0, 4).is_err());

    // Capability / device check runs before argument validation: CPU inputs with mismatched dtypes return Ok(None).
    let bx_cpu = Tensor::zeros([1, 64, a]);
    let cl_cpu = Tensor::zeros([1, 4, a]);
    let bad_anc_cpu = Tensor::zeros_with([3, a], DType::U32, folo_core::Device::Cpu).unwrap();
    assert!(
        detect_candidates_with_stats(&bx_cpu, &cl_cpu, None, &bad_anc_cpu, &dec, 0.0, 3).unwrap().is_none()
    );

    // !shader_f16 fallback check: F32 succeeds, F16 returns Ok(None).
    if let Some((no16_dev, _no16_ctx)) = private_no_f16_dev() {
        let bx32 = to_dev(&Tensor::zeros([1, 64, a]), no16_dev, DType::F32);
        let cl32 = to_dev(&Tensor::zeros([1, 4, a]), no16_dev, DType::F32);
        let an32 = anc_cpu.to_device(no16_dev).unwrap();
        assert!(detect_candidates_with_stats(&bx32, &cl32, None, &an32, &dec, 0.0, 3).unwrap().is_some());
        let bx16 = to_dev(&Tensor::zeros([1, 64, a]), no16_dev, DType::F16);
        let cl16 = to_dev(&Tensor::zeros([1, 4, a]), no16_dev, DType::F16);
        assert!(detect_candidates_with_stats(&bx16, &cl16, None, &an32, &dec, 0.0, 3).unwrap().is_none());
    }

    assert_registered(&ctx, "inline_dfl_stats");
}

fn cpu_sppf_maxpool3(x: &Tensor) -> Tensor {
    let y1 = x.max_pool2d(5, 1, 2).unwrap();
    let y2 = y1.max_pool2d(5, 1, 2).unwrap();
    let y3 = y2.max_pool2d(5, 1, 2).unwrap();
    Tensor::cat(&[x, &y1, &y2, &y3], 1).unwrap()
}

#[test]
fn sppf_maxpool3_bit_exact_all_modes_poisoned_and_planned() {
    let _poison = PoisonGuard::enable();
    let Some((dev, ctx)) = private_dev() else { return };
    let dts: &[DType] = if ctx.caps().shader_f16 { &[DType::F32, DType::F16] } else { &[DType::F32] };

    // Cover all 3 modes:
    // MODE=0 (PLANE_VEC4): 4x4, 12x20, 20x20 (cap=100), 24x24 (cap=256), 40x40 (cap=512)
    // MODE=1 (PLANE_SCALAR): 1x1, 3x5, 7x11, 13x19, 26x26
    // MODE=2 (TILED_16X16): 48x48, 51x53
    let shapes: &[[usize; 4]] = &[
        [1, 3, 4, 4],
        [1, 4, 12, 20],
        [4, 8, 20, 20],
        [16, 4, 20, 20],
        [2, 3, 24, 24],
        [1, 2, 40, 40],
        [2, 3, 1, 1],
        [2, 3, 3, 5],
        [1, 4, 7, 11],
        [2, 3, 13, 19],
        [1, 2, 26, 26],
        [1, 2, 48, 48],
        [2, 2, 51, 53],
    ];

    with_no_grad(|| {
        for &dt in dts {
            for (idx, &shape) in shapes.iter().enumerate() {
                let mut rng = Rng::seed(2000 + idx as u64 + u64::from(dt == DType::F16) * 500);
                let mut data = f32s(&Tensor::rand_uniform(shape, -5.0, 5.0, &mut rng));
                // Inject edge values: NaN, +inf, -inf, -0.0, +0.0.
                if data.len() >= 5 {
                    data[0] = -0.0;
                    data[1] = 0.0;
                    data[2] = f32::NEG_INFINITY;
                    data[3] = f32::INFINITY;
                    let mid = data.len() / 2;
                    data[mid] = f32::NAN;
                }
                let x_cpu = Tensor::from_vec(data, shape).unwrap();
                let x_ref = if dt == DType::F16 { quant_f16(&x_cpu) } else { x_cpu.clone() };
                let want = cpu_sppf_maxpool3(&x_ref);

                let x_gpu = to_dev(&x_cpu, dev, dt);
                let (got, ops) = trace_ops(&ctx, || try_sppf_maxpool3(&x_gpu).unwrap().unwrap());
                assert_eq!(
                    ops.iter().map(|o| o.name).filter(|&n| n == "sppf_maxpool3").count(),
                    1,
                    "shape={shape:?} dt={dt:?}: ops={:?}",
                    ops.iter().map(|o| o.name).collect::<Vec<_>>()
                );
                assert_eq!(got.dims(), want.dims());
                assert_eq!(got.dtype(), dt);
                if dt == DType::F32 {
                    let gb = f32_bits(&got);
                    let wb = f32_bits(&want);
                    for (i, (&g, &w)) in gb.iter().zip(&wb).enumerate() {
                        if f32::from_bits(w).is_nan() {
                            assert!(f32::from_bits(g).is_nan(), "shape={shape:?} F32[{i}] expected NaN");
                        } else {
                            assert_eq!(
                                g,
                                w,
                                "shape={shape:?} F32[{i}]: {} vs {}",
                                f32::from_bits(g),
                                f32::from_bits(w)
                            );
                        }
                    }
                } else {
                    let gb = f16_bits(&got);
                    let wb = f16_bits(&want.to_dtype(DType::F16).unwrap());
                    for (i, (&g, &w)) in gb.iter().zip(&wb).enumerate() {
                        if half::f16::from_bits(w).is_nan() {
                            assert!(
                                half::f16::from_bits(g).is_nan(),
                                "shape={shape:?} F16[{i}] expected NaN"
                            );
                        } else {
                            assert_eq!(g, w, "shape={shape:?} F16[{i}]");
                        }
                    }
                }
            }
        }

        // All-negative inputs across all 3 modes (0=PLANE_VEC4, 1=PLANE_SCALAR, 2=TILED_16X16)
        // verify out-of-bounds `-inf` padding never beats negative activations.
        for &neg_shape in &[[2usize, 4, 20, 20], [2, 3, 7, 11], [1, 2, 48, 48]] {
            let x_neg = Tensor::rand_uniform(neg_shape, -10.0, -1.0, &mut Rng::seed(2098));
            let want_neg = cpu_sppf_maxpool3(&x_neg);
            let got_neg = try_sppf_maxpool3(&to_dev(&x_neg, dev, DType::F32)).unwrap().unwrap();
            assert_eq!(f32_bits(&got_neg), f32_bits(&want_neg), "all-negative shape={neg_shape:?}");
        }

        // Non-contiguous input view (narrow along channel dim).
        let x_full =
            to_dev(&Tensor::rand_uniform([2, 8, 20, 20], -2.0, 2.0, &mut Rng::seed(2099)), dev, DType::F32);
        let x_view = x_full.narrow(1, 2, 4).unwrap();
        let got_view = try_sppf_maxpool3(&x_view).unwrap().unwrap();
        let want_view = cpu_sppf_maxpool3(&x_view.to_device(folo_core::Device::Cpu).unwrap());
        assert_eq!(f32_bits(&got_view), f32_bits(&want_view), "narrow view bit-exact");
    });

    // Returns None when grad is enabled.
    let x_g = to_dev(&Tensor::zeros([1, 4, 20, 20]), dev, DType::F32);
    assert!(try_sppf_maxpool3(&x_g).unwrap().is_none());

    // !shader_f16 fallback: F32 works, F16 returns Ok(None).
    if let Some((no16_dev, _)) = private_no_f16_dev() {
        with_no_grad(|| {
            let x32 = to_dev(&Tensor::zeros([1, 4, 20, 20]), no16_dev, DType::F32);
            let x16 = to_dev(&Tensor::zeros([1, 4, 20, 20]), no16_dev, DType::F16);
            assert!(try_sppf_maxpool3(&x32).unwrap().is_some());
            assert!(try_sppf_maxpool3(&x16).unwrap().is_none());
        });
    }

    // ForwardPlans replay check.
    let mut rng = Rng::seed(2100);
    assert_plan_replays(
        902,
        &[],
        || to_dev(&Tensor::rand_uniform([2, 8, 20, 20], -3.0, 3.0, &mut rng), dev, DType::F32),
        |inp| Ok(try_sppf_maxpool3(inp)?.unwrap()),
        "sppf_maxpool3 plan",
    );

    assert_registered(&ctx, "sppf_maxpool3");
}

#[test]
fn project_upcat2x_batched_v2_tuples_and_tc_routing() {
    let _poison = PoisonGuard::enable();
    let Some(devs) = TcDevs::new() else { return };

    // Test folo2-n-plus, folo-s, and folo2-s tuples at B=1, B=4, and B=16.
    let cases: &[(usize, usize, usize, usize, usize, usize, usize)] = &[
        // (B, lo, hi, detail, out, H, W)
        (1, 192, 128, 0, 128, 20, 20),  // folo2-n / folo2-n-plus P4
        (4, 192, 128, 0, 128, 12, 16),  // batched folo2-n-plus P4
        (1, 128, 128, 32, 64, 20, 20),  // folo2-n-plus P3 with P2 detail
        (4, 128, 128, 32, 64, 16, 16),  // batched folo2-n-plus P3
        (16, 256, 128, 0, 128, 16, 8),  // B=16 folo-n P4 (16*8=128 >= 128 sites)
        (2, 512, 256, 0, 256, 16, 10),  // folo-s P4
        (2, 256, 256, 0, 128, 16, 10),  // folo-s P3
        (2, 256, 256, 64, 128, 16, 10), // folo2-s P3 with detail=64
    ];

    let dts: &[DType] = if devs.has_f16() { &[DType::F32, DType::F16] } else { &[DType::F32] };

    with_no_grad(|| {
        for &dt in dts {
            for (idx, &(b, lo, hi, detail, out, h, w)) in cases.iter().enumerate() {
                let mut rng = Rng::seed(3000 + idx as u64 + u64::from(dt == DType::F16) * 100);
                let low_c = Tensor::rand_uniform([b, lo, h, w], -0.4, 0.4, &mut rng);
                let skip_c = Tensor::rand_uniform([b, hi, h * 2, w * 2], -0.4, 0.4, &mut rng);
                let det_c = (detail > 0)
                    .then(|| Tensor::rand_uniform([b, detail, h * 2, w * 2], -0.4, 0.4, &mut rng));
                let c_in = lo + hi + detail;
                let w_c = Tensor::rand_uniform([out, c_in, 1, 1], -0.15, 0.15, &mut rng);
                let bias_c = Tensor::rand_uniform([out], -0.2, 0.2, &mut rng);

                // Compute reference on non-TC GPU via upsample_nearest2d + cat + conv2d_act (SiLU).
                let low_g = to_dev(&low_c, devs.dev_notc, dt);
                let skip_g = to_dev(&skip_c, devs.dev_notc, dt);
                let det_g = det_c.as_ref().map(|t| to_dev(t, devs.dev_notc, dt));
                let w_g = to_dev(&w_c, devs.dev_notc, dt);
                let b_g = to_dev(&bias_c, devs.dev_notc, dt);

                let up = low_g.upsample_nearest2d(2).unwrap();
                let mut cat_parts = vec![&up, &skip_g];
                if let Some(ref d) = det_g {
                    cat_parts.push(d);
                }
                let cat = Tensor::cat(&cat_parts, 1).unwrap();
                let want = cat
                    .conv2d_act(
                        &w_g,
                        Some(&b_g),
                        &super::conv_params(1, 0, 1, 1),
                        Some(folo_core::backend::UnaryOp::Silu),
                    )
                    .unwrap();

                let (got, ops) = trace_ops(&devs.ctx_notc, || {
                    try_project_upcat2x(&low_g, &skip_g, det_g.as_ref(), &w_g, &b_g).unwrap().unwrap()
                });
                assert_eq!(
                    ops.iter().map(|o| o.name).filter(|&n| n == "project_upcat2x").count(),
                    1,
                    "case {idx} {dt:?}: ops={:?}",
                    ops.iter().map(|o| o.name).collect::<Vec<_>>()
                );
                let tol = if dt == DType::F16 { 5e-3 } else { 2e-4 };
                assert_close(&got, &want, tol, tol, &format!("project_upcat2x case={idx} dt={dt:?}"));
            }
        }

        // TC routing: F16 with tensor cores enabled returns None (keeps faster coop_gemm_cat),
        // while F32 still dispatches project_upcat2x even when tensor cores are enabled.
        if devs.has_tc() {
            let mut rng = Rng::seed(3500);
            let low = Tensor::rand_uniform([2, 192, 20, 20], -0.3, 0.3, &mut rng);
            let skip = Tensor::rand_uniform([2, 128, 40, 40], -0.3, 0.3, &mut rng);
            let w = Tensor::rand_uniform([128, 320, 1, 1], -0.1, 0.1, &mut rng);
            let b = Tensor::rand_uniform([128], -0.1, 0.1, &mut rng);

            let r16 = try_project_upcat2x(
                &to_dev(&low, devs.dev_tc, DType::F16),
                &to_dev(&skip, devs.dev_tc, DType::F16),
                None,
                &to_dev(&w, devs.dev_tc, DType::F16),
                &to_dev(&b, devs.dev_tc, DType::F16),
            )
            .unwrap();
            assert!(r16.is_none(), "F16TC should keep coop_gemm_cat");

            let r32 = try_project_upcat2x(
                &to_dev(&low, devs.dev_tc, DType::F32),
                &to_dev(&skip, devs.dev_tc, DType::F32),
                None,
                &to_dev(&w, devs.dev_tc, DType::F32),
                &to_dev(&b, devs.dev_tc, DType::F32),
            )
            .unwrap();
            assert!(r32.is_some(), "F32 should still use project_upcat2x when TC is enabled");
        }

        // !shader_f16 check: F32 succeeds, F16 returns None.
        if let Some((no16_dev, _)) = private_no_f16_dev() {
            let low = Tensor::zeros([2, 192, 20, 20]);
            let skip = Tensor::zeros([2, 128, 40, 40]);
            let w = Tensor::zeros([128, 320, 1, 1]);
            let b = Tensor::zeros([128]);
            assert!(
                try_project_upcat2x(
                    &to_dev(&low, no16_dev, DType::F32),
                    &to_dev(&skip, no16_dev, DType::F32),
                    None,
                    &to_dev(&w, no16_dev, DType::F32),
                    &to_dev(&b, no16_dev, DType::F32),
                )
                .unwrap()
                .is_some()
            );
            assert!(
                try_project_upcat2x(
                    &to_dev(&low, no16_dev, DType::F16),
                    &to_dev(&skip, no16_dev, DType::F16),
                    None,
                    &to_dev(&w, no16_dev, DType::F16),
                    &to_dev(&b, no16_dev, DType::F16),
                )
                .unwrap()
                .is_none()
            );
        }
    });

    // ForwardPlans replay check.
    let mut rng = Rng::seed(3600);
    let skip_ext =
        to_dev(&Tensor::rand_uniform([2, 128, 40, 40], -0.3, 0.3, &mut rng), devs.dev_notc, DType::F32);
    let det_ext =
        to_dev(&Tensor::rand_uniform([2, 32, 40, 40], -0.3, 0.3, &mut rng), devs.dev_notc, DType::F32);
    let w_ext =
        to_dev(&Tensor::rand_uniform([64, 288, 1, 1], -0.1, 0.1, &mut rng), devs.dev_notc, DType::F32);
    let b_ext = to_dev(&Tensor::rand_uniform([64], -0.1, 0.1, &mut rng), devs.dev_notc, DType::F32);
    assert_plan_replays(
        903,
        &[skip_ext.clone(), det_ext.clone(), w_ext.clone(), b_ext.clone()],
        || to_dev(&Tensor::rand_uniform([2, 128, 20, 20], -0.3, 0.3, &mut rng), devs.dev_notc, DType::F32),
        |inp| Ok(try_project_upcat2x(inp, &skip_ext, Some(&det_ext), &w_ext, &b_ext)?.unwrap()),
        "project_upcat2x batched plan",
    );

    assert_registered(&devs.ctx_notc, "project_upcat2x");
}
