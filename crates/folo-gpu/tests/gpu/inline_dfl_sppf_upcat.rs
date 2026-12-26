//! GPU integration tests for Wave 2 PR-2B:
//! 1. Inline DFL moments + entropy (`STATS_MASK`) in `detect.wgsl` and `sites_decode.wgsl`
//! 2. Fused single-dispatch 3-stage `sppf_maxpool3` across all 3 modes (F32 & F16, NaN-poisoned, bit-exact)
//! 3. Batched & generalized `project_upcat2x` (`B >= 1`, `folo2-n-plus` & `folo-s` tuples, TC/portable routing)

use folo_core::backend::{DETECT_RECORD_WORDS, UnaryOp};
use folo_core::rng::Rng;
use folo_core::{DType, DetectDecode, Device, Error as CoreError, Tensor, with_no_grad};
use folo_gpu::{
    DETECT_STATS_ENTROPY, DETECT_STATS_MOMENTS, ForwardPlans, detect_candidates_with_stats,
    detect_decode_sites_with_iou_stats, detect_decode_sites_with_stats, detect_record_words,
    try_project_upcat2x, try_sppf_maxpool3,
};

use super::{
    PoisonGuard, TEST_LOCK, TcDevs, assert_plan_replays, assert_registered, close, conv_params, cpu_dfl_side,
    dev_unif, expected_detect_winners, f16_bits, f32_bits, f32s, float_dtypes, gather_site_levels,
    make_anchors, op_names, private_dev, private_dev_with_buffers, private_no_f16_dev, rounded, site_parts,
    to_dev, trace_ops,
};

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
    let (rec_w, has_m, has_e) = (
        detect_record_words(stats_mask),
        (stats_mask & DETECT_STATS_MOMENTS) != 0,
        (stats_mask & DETECT_STATS_ENTROPY) != 0,
    );
    let stride = header + rec_w * slots;
    (0..b)
        .map(|img| {
            let row = &words[img * stride..(img + 1) * stride];
            if header == 2 {
                assert_eq!(row[1], 0, "unexpected overflow flag");
            }
            let n = row[0] as usize;
            assert!(n <= slots, "count {n} > {slots}");
            let mut out: Vec<InlineRec> = row[header..header + rec_w * n]
                .chunks_exact(rec_w)
                .map(|r| {
                    let off = DETECT_RECORD_WORDS;
                    let (m1, m2, e_off) = if has_m {
                        (
                            Some(std::array::from_fn(|k| f32::from_bits(r[off + k]))),
                            Some(std::array::from_fn(|k| f32::from_bits(r[off + 4 + k]))),
                            off + 8,
                        )
                    } else {
                        (None, None, off)
                    };
                    InlineRec {
                        anchor: r[0],
                        class: r[1],
                        score: f32::from_bits(r[2]),
                        bbox: std::array::from_fn(|k| f32::from_bits(r[3 + k])),
                        m1,
                        m2,
                        ent: has_e.then(|| f32::from_bits(r[e_off])),
                    }
                })
                .collect();
            out.sort_by_key(|r| r.anchor);
            out
        })
        .collect()
}

#[track_caller]
fn assert_bits_or_nan(got: f32, want: f32, field: &str) {
    assert_eq!(got.is_nan(), want.is_nan(), "{field}: got {got}, want {want}");
    if !want.is_nan() {
        assert_eq!(got.to_bits(), want.to_bits(), "{field} bit-exact");
    }
}

#[track_caller]
fn assert_f32_or_nan(got: f32, want: f32, tol: f32, label: &str) {
    if want.is_nan() {
        assert!(got.is_nan(), "{label}: expected NaN, got {got}");
    } else {
        assert!(
            got.is_finite() && (got as f64 - want as f64).abs() <= tol as f64,
            "{label}: {got} vs {want} (tol={tol})"
        );
    }
}

type InlineRefs<'a> = (&'a [f32], &'a [f32], Option<&'a [f32]>, Option<&'a [f32]>);

fn check_inline_recs(
    got: &[Vec<InlineRec>],
    (box_ref, cls_ref, iou_ref, anc_vec): InlineRefs<'_>,
    standalone: Option<&(Vec<f32>, usize)>,
    (b, a, nc, rm): (usize, usize, usize, usize),
    (conf, alpha, stats_mask): (f32, f32, u32),
    label: &str,
) {
    let bidx = |img: usize, side: usize, k: usize, an: usize| ((img * 4 + side) * rm + k) * a + an;
    for img in 0..b {
        let want = expected_detect_winners(cls_ref, iou_ref, (img, a, nc), (conf, alpha));
        assert_eq!(got[img].len(), want.len(), "{label}: count mismatch");
        for (rec, &(an, bc, bs)) in got[img].iter().zip(&want) {
            assert_eq!((rec.anchor, rec.class), (an, bc));
            assert!((rec.score - bs).abs() <= 2e-5);
            let (an_u, mut esum, mut enan) = (an as usize, 0.0f32, false);
            for side in 0..4 {
                let logits: Vec<f32> = (0..rm).map(|k| box_ref[bidx(img, side, k, an_u)]).collect();
                let (cm1, cm2, cent) = cpu_dfl_side(&logits);
                if let Some(av) = anc_vec {
                    let (ax, ay, st) = (av[an_u], av[a + an_u], av[2 * a + an_u]);
                    let wb = [(ax - cm1) * st, (ay - cm1) * st, (ax + cm1) * st, (ay + cm1) * st][side];
                    assert_f32_or_nan(rec.bbox[side], wb, 1e-3 * (1.0 + wb.abs()), "bbox");
                }
                if let (Some(gm1), Some(gm2)) = (rec.m1, rec.m2) {
                    assert_f32_or_nan(gm1[side], cm1, 5e-5, "m1");
                    assert_f32_or_nan(gm2[side], cm2, 5e-4, "m2");
                    if let Some((st_v, ch)) = standalone {
                        assert_bits_or_nan(gm1[side], st_v[(img * ch + side) * a + an_u], "m1");
                        assert_bits_or_nan(gm2[side], st_v[(img * ch + 4 + side) * a + an_u], "m2");
                    }
                }
                if cent.is_nan() {
                    enan = true;
                } else {
                    esum += cent;
                }
            }
            if let Some(ge) = rec.ent {
                assert_f32_or_nan(ge, if enan { f32::NAN } else { 0.25 * esum }, 5e-5, "entropy");
                if let Some((st_v, ch)) = standalone {
                    let se_ch = if (stats_mask & DETECT_STATS_MOMENTS) != 0 { 8 } else { 0 };
                    assert_bits_or_nan(ge, st_v[(img * ch + se_ch) * a + an_u], "entropy");
                }
            }
        }
    }
}

#[test]
fn inline_dfl_stats_detect_and_sites_match_cpu_and_dfl_stats_kernel() {
    let _guard = TEST_LOCK.read().unwrap();
    let Some((dev, ctx)) = private_dev_with_buffers(5) else { return };
    let levels = [(8usize, 8usize, 8.0f32), (4, 4, 16.0)];
    let (anc_cpu, anc_vec, a) = make_anchors(&levels);
    let anc_gpu = anc_cpu.to_device(dev).unwrap();

    for &(b, rm, nc) in &[(1usize, 16usize, 4usize), (4, 16, 6), (2, 34, 4)] {
        for &dt in float_dtypes(ctx.caps().shader_f16) {
            let mut rng = Rng::seed(700 + (b * 31 + rm * 7 + usize::from(dt == DType::F16)) as u64);
            let mut box_v = f32s(&Tensor::rand_uniform([b, 4 * rm, a], -4.0, 4.0, &mut rng));
            let mut cls_v = f32s(&Tensor::rand_uniform([b, nc, a], -1.5, 2.0, &mut rng));
            let iou_v = f32s(&Tensor::rand_uniform([b, 1, a], -2.0, 2.0, &mut rng));

            cls_v[..6].fill(6.0);
            let bidx = |img: usize, side: usize, k: usize, an: usize| ((img * 4 + side) * rm + k) * a + an;
            let big = if dt == DType::F16 { 20.0 } else { 80.0 };
            for (side, k) in (0..4).flat_map(|s| (0..rm).map(move |k| (s, k))) {
                box_v[bidx(0, side, k, 0)] = 0.0;
                box_v[bidx(0, side, k, 1)] = if k == (side * 3) % rm { 10.0 } else { f32::NEG_INFINITY };
                box_v[bidx(0, side, k, 5)] = if k == rm - 1 { big } else { -big };
            }
            (box_v[bidx(0, 1, 3, 2)], box_v[bidx(0, 2, 1, 3)]) = (f32::NAN, f32::INFINITY);
            (0..rm).for_each(|k| box_v[bidx(0, 0, k, 4)] = f32::NEG_INFINITY);

            let (box_cpu, cls_cpu, iou_cpu) = (
                Tensor::from_vec(box_v, [b, 4 * rm, a]).unwrap(),
                Tensor::from_vec(cls_v, [b, nc, a]).unwrap(),
                Tensor::from_vec(iou_v, [b, 1, a]).unwrap(),
            );
            let [box_ref, cls_ref, iou_ref] = [&box_cpu, &cls_cpu, &iou_cpu].map(|t| f32s(&rounded(t, dt)));
            let [box_g, cls_g, iou_g] = [&box_cpu, &cls_cpu, &iou_cpu].map(|t| to_dev(t, dev, dt));

            let (mut cls_lv, mut box_lv, mut iou_lv, mut start) =
                (Vec::new(), Vec::new(), Vec::new(), 0usize);
            for &(lh, lw, _) in &levels {
                let la = lh * lw;
                cls_lv.push(cls_g.narrow(2, start, la).unwrap().reshape([b, nc, lh, lw]).unwrap());
                box_lv.push(box_g.narrow(2, start, la).unwrap());
                iou_lv.push(iou_g.narrow(2, start, la).unwrap());
                start += la;
            }
            let (conf, dec) = (0.40f32, DetectDecode { reg_max: rm, num_classes: nc, conf: 0.40 });

            for &(use_iou, alpha) in &[(false, 0.0f32), (true, 0.25f32)] {
                for mask in
                    [DETECT_STATS_MOMENTS, DETECT_STATS_ENTROPY, DETECT_STATS_MOMENTS | DETECT_STATS_ENTROPY]
                {
                    let (words_t, ops) = trace_ops(&ctx, || {
                        detect_candidates_with_stats(
                            &box_g,
                            &cls_g,
                            use_iou.then_some(&iou_g),
                            &anc_gpu,
                            &dec,
                            alpha,
                            mask,
                        )
                        .unwrap()
                        .unwrap()
                    });
                    let names = op_names(&ops);
                    assert!(names.contains(&"detect") && !names.contains(&"det_dfl_stats"), "got {names:?}");
                    let got = unpack_inline(&words_t.to_vec::<u32>().unwrap(), b, a, 1, mask);

                    let standalone = (rm <= 32).then(|| {
                        let (wm, we) =
                            ((mask & DETECT_STATS_MOMENTS) != 0, (mask & DETECT_STATS_ENTROPY) != 0);
                        (
                            f32s(&folo_gpu::detect::dfl_stats(&box_g, rm, wm, we).unwrap().unwrap()),
                            (if wm { 8 } else { 0 }) + usize::from(we),
                        )
                    });
                    check_inline_recs(
                        &got,
                        (&box_ref, &cls_ref, use_iou.then_some(&iou_ref[..]), Some(&anc_vec)),
                        standalone.as_ref(),
                        (b, a, nc, rm),
                        (conf, alpha, mask),
                        &format!("b={b} rm={rm}"),
                    );

                    if !use_iou {
                        let (lv_owned, _) =
                            gather_site_levels((&cls_lv, &box_lv, None), &levels, (b, rm, conf, dev, dt));
                        let (s_words, s_ops) = trace_ops(&ctx, || {
                            detect_decode_sites_with_stats(&site_parts(&lv_owned), rm, mask).unwrap().unwrap()
                        });
                        let s_names = op_names(&s_ops);
                        assert!(s_names.contains(&"sites_decode") && !s_names.contains(&"det_dfl_stats"));
                        let s_got = unpack_inline(&s_words.to_vec::<u32>().unwrap(), b, a, 2, mask);
                        for img in 0..b {
                            assert_eq!(s_got[img].len(), got[img].len());
                            for (sr, dr) in s_got[img].iter().zip(&got[img]) {
                                assert_eq!(
                                    (sr.anchor, sr.class, sr.score.to_bits()),
                                    (dr.anchor, dr.class, dr.score.to_bits())
                                );
                                for (fld, s, d) in [
                                    ("bbox", Some(sr.bbox), Some(dr.bbox)),
                                    ("m1", sr.m1, dr.m1),
                                    ("m2", sr.m2, dr.m2),
                                ] {
                                    if let (Some(s), Some(d)) = (s, d) {
                                        (0..4).for_each(|k| assert_bits_or_nan(s[k], d[k], fld));
                                    }
                                }
                                if let (Some(se), Some(de)) = (sr.ent, dr.ent) {
                                    assert_bits_or_nan(se, de, "entropy");
                                }
                            }
                        }

                        let pre_conf = (conf.powf(1.0 / (1.0 - 0.25)) - 1e-4).max(0.0);
                        let (iou_lv_owned, iou_sites) = gather_site_levels(
                            (&cls_lv, &box_lv, Some(&iou_lv)),
                            &levels,
                            (b, rm, pre_conf, dev, dt),
                        );
                        let (iou_refs, cls_refs): (Vec<_>, Vec<_>) =
                            (iou_sites.iter().collect(), cls_lv.iter().collect());
                        let (si_words, si_ops) = trace_ops(&ctx, || {
                            detect_decode_sites_with_iou_stats(
                                &site_parts(&iou_lv_owned),
                                &iou_refs,
                                &cls_refs,
                                rm,
                                conf,
                                0.25,
                                mask,
                            )
                            .unwrap()
                            .unwrap()
                        });
                        let si_names = op_names(&si_ops);
                        assert!(
                            si_names.contains(&"sites_decode_iou") && !si_names.contains(&"det_dfl_stats")
                        );
                        let si_got = unpack_inline(&si_words.to_vec::<u32>().unwrap(), b, a, 2, mask);
                        check_inline_recs(
                            &si_got,
                            (&box_ref, &cls_ref, Some(&iou_ref), None),
                            None,
                            (b, a, nc, rm),
                            (conf, 0.25, mask),
                            "sites_iou",
                        );
                    }
                }
            }
        }
    }

    // ForwardPlans replay + shared StorageCell + validation + !shader_f16.
    let (mut rng, dec) = (Rng::seed(777), DetectDecode { reg_max: 16, num_classes: 4, conf: 0.4 });
    let cls_ext = dev_unif([1, 4, a], -1.0, 2.0, dev, DType::F32, &mut rng);
    let plans = ForwardPlans::new();
    with_no_grad(|| {
        let sort_raw = |w: &[u32]| {
            let n = w[0] as usize;
            let mut rows: Vec<[u32; 16]> = w[1..1 + 16 * n].as_chunks::<16>().0.to_vec();
            rows.sort_by_key(|r| r[0]);
            (n, rows)
        };
        for step in 0..4 {
            let bx = dev_unif([1, 64, a], -3.0, 3.0, dev, DType::F32, &mut rng);
            let direct =
                detect_candidates_with_stats(&bx, &cls_ext, None, &anc_gpu, &dec, 0.0, 3).unwrap().unwrap();
            let planned = plans
                .run(&[901], &bx, &|f| [&cls_ext, &anc_gpu].into_iter().for_each(f), |inp| {
                    Ok::<_, CoreError>(vec![
                        detect_candidates_with_stats(inp, &cls_ext, None, &anc_gpu, &dec, 0.0, 3)?.unwrap(),
                    ])
                })
                .unwrap();
            assert_eq!(
                sort_raw(&planned[0].to_vec::<u32>().unwrap()),
                sort_raw(&direct.to_vec::<u32>().unwrap()),
                "step {step}"
            );
        }
    });
    assert!(plans.replays() >= 2 && plans.refusal().is_none());

    let packed = dev_unif([1, 68, a], -2.0, 2.0, dev, DType::F32, &mut rng);
    let (bx_v, cl_v) = (packed.narrow(1, 0, 64).unwrap(), packed.narrow(1, 64, 4).unwrap());
    let run_s = |bx: &Tensor, cl: &Tensor, an: &Tensor, m| {
        detect_candidates_with_stats(bx, cl, None, an, &dec, 0.0, m)
    };
    let got_sh = run_s(&bx_v, &cl_v, &anc_gpu, 3).unwrap().unwrap();
    let got_dn =
        run_s(&bx_v.contiguous().unwrap(), &cl_v.contiguous().unwrap(), &anc_gpu, 3).unwrap().unwrap();
    assert_eq!(
        unpack_inline(&got_sh.to_vec::<u32>().unwrap(), 1, a, 1, 3)[0].len(),
        unpack_inline(&got_dn.to_vec::<u32>().unwrap(), 1, a, 1, 3)[0].len()
    );
    assert!(run_s(&to_dev(&Tensor::zeros([1, 64, a]), dev, DType::F32), &cls_ext, &anc_gpu, 4).is_err());
    let bad_anc = Tensor::zeros_with([3, a], DType::U32, Device::Cpu).unwrap();
    assert!(run_s(&Tensor::zeros([1, 64, a]), &Tensor::zeros([1, 4, a]), &bad_anc, 3).unwrap().is_none());
    if let Some((no16_dev, _)) = private_no_f16_dev() {
        let an32 = anc_cpu.to_device(no16_dev).unwrap();
        for (dt, want_some) in [(DType::F32, true), (DType::F16, false)] {
            let (bx, cl) = (
                to_dev(&Tensor::zeros([1, 64, a]), no16_dev, dt),
                to_dev(&Tensor::zeros([1, 4, a]), no16_dev, dt),
            );
            assert_eq!(run_s(&bx, &cl, &an32, 3).unwrap().is_some(), want_some);
        }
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
        for &dt in float_dtypes(ctx.caps().shader_f16) {
            for (idx, &shape) in shapes.iter().enumerate() {
                let mut rng = Rng::seed(2000 + idx as u64 + u64::from(dt == DType::F16) * 500);
                let mut data = f32s(&Tensor::rand_uniform(shape, -5.0, 5.0, &mut rng));
                if data.len() >= 5 {
                    let mid = data.len() / 2;
                    (data[0], data[1], data[2], data[3], data[mid]) =
                        (-0.0, 0.0, f32::NEG_INFINITY, f32::INFINITY, f32::NAN);
                }
                let x_cpu = Tensor::from_vec(data, shape).unwrap();
                let want = cpu_sppf_maxpool3(&rounded(&x_cpu, dt));
                let x_gpu = to_dev(&x_cpu, dev, dt);
                let (got, ops) = trace_ops(&ctx, || try_sppf_maxpool3(&x_gpu).unwrap().unwrap());
                assert_eq!(
                    (ops.iter().filter(|o| o.name == "sppf_maxpool3").count(), got.dims(), got.dtype()),
                    (1, want.dims(), dt)
                );
                if dt == DType::F32 {
                    for (i, (&g, &w)) in f32_bits(&got).iter().zip(&f32_bits(&want)).enumerate() {
                        assert_bits_or_nan(
                            f32::from_bits(g),
                            f32::from_bits(w),
                            &format!("{shape:?} F32[{i}]"),
                        );
                    }
                } else {
                    for (i, (&g, &w)) in
                        f16_bits(&got).iter().zip(&f16_bits(&want.to_dtype(DType::F16).unwrap())).enumerate()
                    {
                        if half::f16::from_bits(w).is_nan() {
                            assert!(half::f16::from_bits(g).is_nan(), "{shape:?} F16[{i}]");
                        } else {
                            assert_eq!(g, w, "{shape:?} F16[{i}]");
                        }
                    }
                }
            }
        }

        for &neg_shape in &[[2usize, 4, 20, 20], [2, 3, 7, 11], [1, 2, 48, 48]] {
            let x_neg = Tensor::rand_uniform(neg_shape, -10.0, -1.0, &mut Rng::seed(2098));
            assert_eq!(
                f32_bits(&try_sppf_maxpool3(&to_dev(&x_neg, dev, DType::F32)).unwrap().unwrap()),
                f32_bits(&cpu_sppf_maxpool3(&x_neg))
            );
        }
        let x_view = dev_unif([2, 8, 20, 20], -2.0, 2.0, dev, DType::F32, &mut Rng::seed(2099))
            .narrow(1, 2, 4)
            .unwrap();
        assert_eq!(
            f32_bits(&try_sppf_maxpool3(&x_view).unwrap().unwrap()),
            f32_bits(&cpu_sppf_maxpool3(&x_view.to_device(Device::Cpu).unwrap()))
        );
    });

    assert!(try_sppf_maxpool3(&to_dev(&Tensor::zeros([1, 4, 20, 20]), dev, DType::F32)).unwrap().is_none());
    if let Some((no16_dev, _)) = private_no_f16_dev() {
        with_no_grad(|| {
            assert!(
                try_sppf_maxpool3(&to_dev(&Tensor::zeros([1, 4, 20, 20]), no16_dev, DType::F32))
                    .unwrap()
                    .is_some()
            );
            assert!(
                try_sppf_maxpool3(&to_dev(&Tensor::zeros([1, 4, 20, 20]), no16_dev, DType::F16))
                    .unwrap()
                    .is_none()
            );
        });
    }

    let mut rng = Rng::seed(2100);
    assert_plan_replays(
        902,
        &[],
        || dev_unif([2, 8, 20, 20], -3.0, 3.0, dev, DType::F32, &mut rng),
        |inp| Ok(try_sppf_maxpool3(inp)?.unwrap()),
        "sppf_maxpool3 plan",
    );
    assert_registered(&ctx, "sppf_maxpool3");
}

#[test]
fn project_upcat2x_batched_v2_tuples_and_tc_routing() {
    let _poison = PoisonGuard::enable();
    let Some(devs) = TcDevs::new() else { return };
    let cases = [
        (1, 192, 128, 0, 128, 20, 20),
        (4, 192, 128, 0, 128, 12, 16),
        (1, 128, 128, 32, 64, 20, 20),
        (4, 128, 128, 32, 64, 16, 16),
        (16, 256, 128, 0, 128, 16, 8),
        (2, 512, 256, 0, 256, 16, 10),
        (2, 256, 256, 0, 128, 16, 10),
        (2, 256, 256, 64, 128, 16, 10),
    ];

    with_no_grad(|| {
        for &dt in float_dtypes(devs.has_f16()) {
            for (idx, &(b, lo, hi, detail, out, h, w)) in cases.iter().enumerate() {
                let mut rng = Rng::seed(3000 + idx as u64 + u64::from(dt == DType::F16) * 100);
                let low_g = dev_unif([b, lo, h, w], -0.4, 0.4, devs.dev_notc, dt, &mut rng);
                let skip_g = dev_unif([b, hi, h * 2, w * 2], -0.4, 0.4, devs.dev_notc, dt, &mut rng);
                let det_g = (detail > 0)
                    .then(|| dev_unif([b, detail, h * 2, w * 2], -0.4, 0.4, devs.dev_notc, dt, &mut rng));
                let w_g = dev_unif([out, lo + hi + detail, 1, 1], -0.15, 0.15, devs.dev_notc, dt, &mut rng);
                let b_g = dev_unif([out], -0.2, 0.2, devs.dev_notc, dt, &mut rng);

                let up = low_g.upsample_nearest2d(2).unwrap();
                let mut cat_parts = vec![&up, &skip_g];
                if let Some(ref d) = det_g {
                    cat_parts.push(d);
                }
                let want = Tensor::cat(&cat_parts, 1)
                    .unwrap()
                    .conv2d_act(&w_g, Some(&b_g), &conv_params(1, 0, 1, 1), Some(UnaryOp::Silu))
                    .unwrap();
                let (got, ops) = trace_ops(&devs.ctx_notc, || {
                    try_project_upcat2x(&low_g, &skip_g, det_g.as_ref(), &w_g, &b_g).unwrap().unwrap()
                });
                assert_eq!(ops.iter().filter(|o| o.name == "project_upcat2x").count(), 1);
                close(
                    &got,
                    &want,
                    if dt == DType::F16 { 5e-3 } else { 2e-4 },
                    &format!("project_upcat2x {idx}"),
                );
            }
        }

        let try_on = |dev, dt, [low, skip, w, b]: [&Tensor; 4]| {
            let [l, s, w, b] = [low, skip, w, b].map(|t| to_dev(t, dev, dt));
            try_project_upcat2x(&l, &s, None, &w, &b).unwrap()
        };
        if devs.has_tc() {
            let mut rng = Rng::seed(3500);
            let ts = [
                Tensor::rand_uniform([2, 192, 20, 20], -0.3, 0.3, &mut rng),
                Tensor::rand_uniform([2, 128, 40, 40], -0.3, 0.3, &mut rng),
                Tensor::rand_uniform([128, 320, 1, 1], -0.1, 0.1, &mut rng),
                Tensor::rand_uniform([128], -0.1, 0.1, &mut rng),
            ];
            assert!(try_on(devs.dev_tc, DType::F16, ts.each_ref()).is_none());
            assert!(try_on(devs.dev_tc, DType::F32, ts.each_ref()).is_some());
        }
        if let Some((no16_dev, _)) = private_no_f16_dev() {
            let zs = [
                Tensor::zeros([2, 192, 20, 20]),
                Tensor::zeros([2, 128, 40, 40]),
                Tensor::zeros([128, 320, 1, 1]),
                Tensor::zeros([128]),
            ];
            assert!(try_on(no16_dev, DType::F32, zs.each_ref()).is_some());
            assert!(try_on(no16_dev, DType::F16, zs.each_ref()).is_none());
        }
    });

    let mut rng = Rng::seed(3600);
    let skip_ext = dev_unif([2, 128, 40, 40], -0.3, 0.3, devs.dev_notc, DType::F32, &mut rng);
    let det_ext = dev_unif([2, 32, 40, 40], -0.3, 0.3, devs.dev_notc, DType::F32, &mut rng);
    let w_ext = dev_unif([64, 288, 1, 1], -0.1, 0.1, devs.dev_notc, DType::F32, &mut rng);
    let b_ext = dev_unif([64], -0.1, 0.1, devs.dev_notc, DType::F32, &mut rng);
    assert_plan_replays(
        903,
        &[skip_ext.clone(), det_ext.clone(), w_ext.clone(), b_ext.clone()],
        || dev_unif([2, 128, 20, 20], -0.3, 0.3, devs.dev_notc, DType::F32, &mut rng),
        |inp| Ok(try_project_upcat2x(inp, &skip_ext, Some(&det_ext), &w_ext, &b_ext)?.unwrap()),
        "project_upcat2x batched plan",
    );
    assert_registered(&devs.ctx_notc, "project_upcat2x");
}
