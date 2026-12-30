use super::*;
use crate::error::GpuError;
use crate::kernels::assert_no_const_nonfinite;
use crate::pipeline::portable_wgsl;
use crate::pool::GpuBuffer;
use crate::tests::{ctx, raw_buf, read_pod, upload_pod};
use folo_core::rng::Rng;

#[test]
fn cdn_loss_wgsl_is_portable_and_clean() {
    for r in [0u32, 4, 8, 16, 32] {
        for has_margin in [false, true] {
            let sd = Spec::new().u32("R", r).bool("HAS_MARGIN", has_margin);
            for (def, tag) in [
                (&SPARSE_CDN_DECODE_FWD, "sparse_cdn_decode_fwd"),
                (&SPARSE_CDN_DECODE_BWD, "sparse_cdn_decode_bwd"),
            ] {
                let wgsl = portable_wgsl(def, sd.clone());
                assert!(!wgsl.contains("atomic"), "{tag}: unexpected atomic:\n{wgsl}");
                assert!(!wgsl.contains("subgroup"), "{tag}: unexpected subgroup:\n{wgsl}");
                assert!(!wgsl.contains("enable f16"), "{tag}: unexpected f16:\n{wgsl}");
                assert_no_const_nonfinite(&wgsl, tag);
            }
            for has_iou in [false, true] {
                let sf = Spec::new().u32("R", r).bool("HAS_MARGIN", has_margin).bool("HAS_IOU", has_iou);
                let fw = portable_wgsl(&SPARSE_CDN_BOX_FWD, sf);
                assert!(!fw.contains("atomic") && !fw.contains("subgroup") && !fw.contains("enable f16"));
                assert_no_const_nonfinite(&fw, "sparse_cdn_box_fwd");

                for (need_box, need_iou) in [(true, false), (true, true), (false, true)] {
                    if need_iou && !has_iou {
                        continue;
                    }
                    let sb = Spec::new()
                        .u32("R", r)
                        .bool("HAS_MARGIN", has_margin)
                        .bool("HAS_IOU", has_iou)
                        .bool("NEED_BOX", need_box)
                        .bool("NEED_IOU", need_iou);
                    let bw = portable_wgsl(&SPARSE_CDN_BOX_BWD, sb);
                    assert!(!bw.contains("atomic") && !bw.contains("subgroup") && !bw.contains("enable f16"));
                    assert_no_const_nonfinite(&bw, "sparse_cdn_box_bwd");
                }
            }
        }
    }

    for cls_kind in 0u32..=2 {
        for neg_mode in 0u32..=3 {
            let qfl_modes: &[u32] = if cls_kind == 2 { &[0, 1, 2, 3] } else { &[0] };
            for &qfl_mode in qfl_modes {
                for uses_quality in [false, true] {
                    let sc = Spec::new()
                        .u32("CLS_KIND", cls_kind)
                        .u32("NEG_MODE", neg_mode)
                        .u32("QFL_MODE", qfl_mode)
                        .bool("USES_QUALITY", uses_quality);
                    for (def, tag) in [
                        (&SPARSE_CDN_CLS_FWD, "sparse_cdn_cls_fwd"),
                        (&SPARSE_CDN_CLS_BWD, "sparse_cdn_cls_bwd"),
                    ] {
                        let wgsl = portable_wgsl(def, sc.clone());
                        assert!(
                            !wgsl.contains("atomic")
                                && !wgsl.contains("subgroup")
                                && !wgsl.contains("enable f16"),
                            "{tag}:\n{wgsl}"
                        );
                        assert_no_const_nonfinite(&wgsl, tag);
                    }
                }
            }
        }
    }

    let rw = portable_wgsl(&SPARSE_CDN_REDUCE_SUM, Spec::new());
    assert!(!rw.contains("atomic") && !rw.contains("subgroup") && !rw.contains("enable f16"));
    assert_no_const_nonfinite(&rw, "sparse_cdn_reduce_sum");
}

const EPS: f64 = 1e-7;

/// CPU reference: `[x1, y1, x2, y2]` of one query from its `4 * R` DFL logits and `[ax, ay, stride]`.
fn decode_cpu(logits: &[f64], anc: [f64; 3], margin: u32) -> [f64; 4] {
    let r = logits.len() / 4;
    let d: Vec<f64> = logits
        .chunks(r)
        .map(|side| {
            let m = side.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            let (mut z, mut num) = (0.0, 0.0);
            for (i, &x) in side.iter().enumerate() {
                let e = (x - m).exp();
                z += e;
                num += e * i as f64;
            }
            num / z
        })
        .collect();
    let [ax, ay, st] = anc;
    let [x1, y1, x2, y2] = [ax - d[0] * st, ay - d[1] * st, ax + d[2] * st, ay + d[3] * st];
    let shrink = |w: f64| ((w.max(0.0) - 0.5) * 0.5).clamp(0.0, f64::from(margin));
    let (dx, dy) = (shrink(x2 - x1), shrink(y2 - y1));
    [x1 + dx, y1 + dy, x2 - dx, y2 - dy]
}

/// CPU reference: `(CIoU + Charbonnier L1, IoU, alpha)` of one query. `alpha` is a constant of the
/// backward pass, so finite differences pass the unperturbed value.
fn box_cpu(pd: [f64; 4], gt: [f64; 4], img: [f64; 2], alpha: Option<f64>) -> (f64, f64, f64) {
    let size = |b: [f64; 4]| ((b[2] - b[0]).max(0.0) + EPS, (b[3] - b[1]).max(0.0) + EPS);
    let ((w1, h1), (w2, h2)) = (size(pd), size(gt));
    let iw = (pd[2].min(gt[2]) - pd[0].max(gt[0])).max(0.0);
    let ih = (pd[3].min(gt[3]) - pd[1].max(gt[1])).max(0.0);
    let iou = iw * ih / ((w1 * h1 + w2 * h2 - iw * ih).max(0.0) + EPS);
    let cw = pd[2].max(gt[2]) - pd[0].min(gt[0]);
    let ch = pd[3].max(gt[3]) - pd[1].min(gt[1]);
    let (dx, dy) = (gt[0] + gt[2] - pd[0] - pd[2], gt[1] + gt[3] - pd[1] - pd[3]);
    let dist = 0.25 * (dx * dx + dy * dy) / (cw * cw + ch * ch + EPS);
    let aspect = |w: f64, h: f64| {
        let u = (w - h) / (w + h + EPS);
        u / (1.0 + 0.28125 * u * u)
    };
    let v = 4.0 / std::f64::consts::PI.powi(2) * (aspect(w2, h2) - aspect(w1, h1)).powi(2);
    let alpha = alpha.unwrap_or_else(|| v / (v - iou + 1.0 + EPS).max(EPS));
    let l1: f64 = (0..4).map(|k| (((pd[k] - gt[k]) / img[k % 2]).powi(2) + 1e-6).sqrt() - 1e-3).sum();
    (1.0 - iou + dist + v * alpha + l1, iou, alpha)
}

/// CPU reference: classification loss of one logit with target `t` and one-hot `oh`.
fn cls_cpu(p: &CdnClsParams, z: f64, oh: f64, active: f64, t: f64) -> f64 {
    let softplus = |x: f64| x.max(0.0) + (-x.abs()).exp().ln_1p();
    let sig = 1.0 / (1.0 + (-z).exp());
    let bce = softplus(z) - z * t;
    let (neg_scale, neg_gamma, pos) = match p.cls_loss {
        ClsLossKind::Bce => (1.0, p.mal_gamma, bce * oh),
        ClsLossKind::Vfl => (p.vfl_alpha, p.vfl_gamma, bce * t),
        ClsLossKind::Qfl => {
            let w = ((sig - t).powi(2) + 1e-12).sqrt().powf(f64::from(p.qfl_beta));
            (1.0, p.qfl_beta, w * bce * oh)
        }
    };
    f64::from(neg_scale) * sig.powf(f64::from(neg_gamma)) * softplus(z) * (active - oh) + pos
}

/// Central difference of `f` at `x`.
fn slope(x: f64, f: impl Fn(f64) -> f64) -> f64 {
    let h = 1e-5;
    (f(x + h) - f(x - h)) / (2.0 * h)
}

#[track_caller]
fn assert_matches(got: &[f32], want: &[f64], atol: f64, rtol: f64, tag: &str) {
    assert_eq!(got.len(), want.len(), "{tag}: length");
    for (i, (&g, &w)) in got.iter().zip(want).enumerate() {
        let diff = (f64::from(g) - w).abs();
        assert!(diff <= atol + rtol * w.abs(), "{tag}[{i}]: got {g}, want {w}");
    }
}

/// Packs `parts` into one uploaded buffer at non-zero, unaligned offsets, with sentinels in the gaps.
fn pack(ctx: &GpuContext, parts: &[&[f32]]) -> (GpuBuffer, Vec<usize>) {
    let (mut host, mut offs) = (vec![-777.0f32; 4], Vec::new());
    for (i, part) in parts.iter().enumerate() {
        offs.push(host.len());
        host.extend_from_slice(part);
        host.extend(std::iter::repeat_n(-777.0, 3 + 2 * i));
    }
    (upload_pod(ctx, &host), offs)
}

fn unif(rng: &mut Rng, n: usize, lo: f32, hi: f32) -> Vec<f32> {
    (0..n).map(|_| rng.uniform(lo, hi)).collect()
}

#[test]
fn cdn_loss_raw_box_kernels_match_cpu_with_packed_offsets() {
    let Some(ctx) = ctx() else { return };
    if ctx.caps().max_storage_buffers < 8 {
        return;
    }
    let mut rng = Rng::seed(2101);
    for &(n, reg_max, dfl_margin, has_iou) in &[
        (1usize, 8usize, 0u32, false),
        (37, 16, 1, true),
        (193, 16, 2, true),
        (7, 36, 1, true), // R=0 dynamic fallback (> MAX_REG_MAX=32)
    ] {
        let tag = format!("n={n} R={reg_max}");
        let ch = 4 * reg_max;
        let box_base = unif(&mut rng, n * ch, -2.0, 2.0);
        let d_box = unif(&mut rng, n * ch, -0.5, 0.5);
        let d_iou = unif(&mut rng, n, -1.5, 1.5);
        let g_boxes = unif(&mut rng, n * 4, -1.0, 1.0);
        let mut anchors = vec![0.0f32; 4 * n];
        let mut gt = vec![0.0f32; 4 * n];
        for q in 0..n {
            anchors[q] = rng.uniform(40.0, 280.0);
            anchors[n + q] = rng.uniform(40.0, 280.0);
            anchors[2 * n + q] = [8.0, 16.0, 32.0][q % 3];
            anchors[3 * n + q] = if q % 3 == 1 { 0.0 } else { rng.uniform(0.3, 1.0) };
            let gx1 = rng.uniform(10.0, 200.0);
            let gy1 = rng.uniform(10.0, 200.0);
            gt[q * 4] = gx1;
            gt[q * 4 + 1] = gy1;
            gt[q * 4 + 2] = gx1 + rng.uniform(8.0, 100.0);
            gt[q * 4 + 3] = gy1 + rng.uniform(8.0, 100.0);
        }
        let g_out = 2.5f32;
        let p = CdnBoxParams {
            n,
            reg_max,
            dfl_margin,
            img_w: 320.0,
            img_h: 256.0,
            box_scale: 0.75,
            iou_scale: if has_iou { 0.4 } else { 0.0 },
        };

        // CPU reference values, and gradients as f64 central differences of those same functions.
        let (box_scale, iou_scale) = (f64::from(p.box_scale), f64::from(p.iou_scale));
        let mut want_loss = 0.0;
        let (mut want_pd, mut want_dec, mut want_iou) = (vec![], vec![], vec![]);
        let (mut want_gbox, mut want_gdec, mut want_giou) = (vec![], vec![], vec![]);
        for q in 0..n {
            let base: Vec<f64> = box_base[q * ch..(q + 1) * ch].iter().map(|&v| f64::from(v)).collect();
            let logits: Vec<f64> =
                (0..ch).map(|k| f64::from(box_base[q * ch + k] + d_box[q * ch + k])).collect();
            let anc = [0, 1, 2].map(|row| f64::from(anchors[row * n + q]));
            let pos_w = f64::from(anchors[3 * n + q]);
            let g4: [f64; 4] = std::array::from_fn(|k| f64::from(gt[q * 4 + k]));
            let gb: [f64; 4] = std::array::from_fn(|k| f64::from(g_boxes[q * 4 + k]));
            let img = [f64::from(p.img_w), f64::from(p.img_h)];

            let pd = decode_cpu(&logits, anc, dfl_margin);
            let (l_box, iou, alpha) = box_cpu(pd, g4, img, None);
            let z = f64::from(d_iou[q]);
            let bce = |z: f64| z.exp().ln_1p() - z * iou;
            want_loss += pos_w * (box_scale * l_box + iou_scale * bce(z));
            want_pd.extend(pd);
            want_dec.extend(decode_cpu(&base, anc, dfl_margin));
            want_iou.push(iou);
            want_giou.push(f64::from(g_out) * pos_w * iou_scale * slope(z, bce));
            for k in 0..ch {
                let at = |x: f64| {
                    let mut l = logits.clone();
                    l[k] = x;
                    decode_cpu(&l, anc, dfl_margin)
                };
                want_gbox.push(if pos_w == 0.0 {
                    0.0
                } else {
                    let d = slope(logits[k], |x| box_cpu(at(x), g4, img, Some(alpha)).0);
                    f64::from(g_out) * pos_w * box_scale * d
                });
                want_gdec.push(slope(logits[k], |x| at(x).iter().zip(gb).map(|(b, g)| b * g).sum::<f64>()));
            }
        }

        // All read-only staging in ONE buffer, so every binding goes through a non-zero offset.
        let (pb, o) = pack(&ctx, &[&box_base, &anchors, &gt, &d_iou, &g_boxes, &[g_out]]);
        let db = upload_pod(&ctx, &d_box);
        let s = |i: usize| BufSlice::new(pb.raw(), o[i]);
        let dbs = BufSlice::new(db.raw(), 0);
        let alloc = |elems: usize| ctx.alloc(DType::F32.bytes(elems)).unwrap();
        let (pd_buf, dec_buf, iou_buf, loss_buf) = (alloc(n * 4), alloc(n * 4), alloc(n), alloc(1));
        let (gbox_buf, giou_buf, gdec_buf) = (alloc(n * ch), alloc(n), alloc(n * ch));
        let di = has_iou.then_some(s(3));
        sparse_cdn_box_fwd(&ctx, s(0), dbs, s(1), s(2), di, pd_buf.raw(), iou_buf.raw(), loss_buf.raw(), &p)
            .unwrap();
        sparse_cdn_box_bwd(
            &ctx,
            s(0),
            dbs,
            s(1),
            s(2),
            di,
            s(5),
            Some(gbox_buf.raw()),
            Some(giou_buf.raw()),
            &p,
        )
        .unwrap();
        sparse_cdn_decode_fwd(&ctx, s(0), s(1), dec_buf.raw(), n, reg_max, dfl_margin).unwrap();
        sparse_cdn_decode_bwd(&ctx, s(0), dbs, s(1), s(4), gdec_buf.raw(), n, reg_max, dfl_margin).unwrap();

        let read = |b: &GpuBuffer, len: usize| read_pod::<f32>(&ctx, b.raw(), len);
        assert_matches(&read(&pd_buf, n * 4), &want_pd, 1e-4, 1e-6, &format!("{tag} pd_boxes"));
        assert_matches(&read(&dec_buf, n * 4), &want_dec, 1e-4, 1e-6, &format!("{tag} decode_fwd"));
        assert_matches(&read(&iou_buf, n), &want_iou, 2e-6, 1e-5, &format!("{tag} iou_det"));
        assert_matches(&read(&loss_buf, 1), &[want_loss], 1e-6, 1e-5, &format!("{tag} loss"));
        let gbox = read(&gbox_buf, n * ch);
        assert_matches(&gbox, &want_gbox, 1e-6, 1e-3, &format!("{tag} grad_d_box"));
        assert_matches(&read(&gdec_buf, n * ch), &want_gdec, 2e-5, 1e-4, &format!("{tag} decode_bwd"));
        // Without an IoU term the requested `grad_d_iou` is written as exact zeros (`iou_scale == 0`).
        assert_matches(&read(&giou_buf, n), &want_giou, 1e-6, 1e-5, &format!("{tag} grad_d_iou"));
        // Zero-weight (negative or padded) queries get exact zeros.
        for q in (1..n).step_by(3) {
            assert!(gbox[q * ch..(q + 1) * ch].iter().all(|&v| v == 0.0), "{tag} q={q}: expected 0 grad");
        }
    }
}

#[test]
fn cdn_loss_raw_cls_kernels_match_cpu_with_packed_offsets() {
    let Some(ctx) = ctx() else { return };
    if ctx.caps().max_storage_buffers < 8 {
        return;
    }
    let mut rng = Rng::seed(2102);
    let base = CdnClsParams {
        n: 0,
        nc: 0,
        cls_loss: ClsLossKind::Bce,
        mal_gamma: 0.0,
        vfl_alpha: 0.75,
        vfl_gamma: 2.0,
        qfl_beta: 2.0,
        cls_scale: 0.3,
    };
    let modes = [
        ("bce", base),
        ("mal", CdnClsParams { mal_gamma: 1.5, ..base }),
        ("vfl", CdnClsParams { cls_loss: ClsLossKind::Vfl, ..base }),
        ("qfl", CdnClsParams { cls_loss: ClsLossKind::Qfl, ..base }),
        ("qfl b=1", CdnClsParams { cls_loss: ClsLossKind::Qfl, qfl_beta: 1.0, ..base }),
        ("qfl b=1.5", CdnClsParams { cls_loss: ClsLossKind::Qfl, qfl_beta: 1.5, ..base }),
    ];
    for (n, nc) in [(3usize, 5usize), (37, 80)] {
        let total = n * nc;
        let cls_base = unif(&mut rng, total, -2.0, 1.0);
        let d_cls = unif(&mut rng, total, -2.0, 2.0);
        let iou_det = unif(&mut rng, n, 0.0, 1.0);
        let (mut onehot, mut pos_w, mut active) = (vec![0.0f32; total], vec![0.0f32; n], vec![1.0f32; n]);
        for q in 0..n {
            match q % 3 {
                0 => {
                    onehot[q * nc + q % nc] = 1.0;
                    pos_w[q] = rng.uniform(0.3, 1.0);
                }
                1 => {} // hard negative: active, no positive class
                _ => active[q] = 0.0,
            }
        }
        let g_out = 2.5f32;
        let (pb, o) = pack(&ctx, &[&cls_base, &onehot, &pos_w, &active, &iou_det, &[g_out]]);
        let db = upload_pod(&ctx, &d_cls);
        let s = |i: usize| BufSlice::new(pb.raw(), o[i]);
        let dbs = BufSlice::new(db.raw(), 0);
        for (mode, p) in modes {
            let p = CdnClsParams { n, nc, ..p };
            let tag = format!("{mode} {n}x{nc}");
            let quality = p.cls_loss != ClsLossKind::Bce || p.mal_gamma > 0.0;
            let scale = f64::from(p.cls_scale);
            let (mut want_loss, mut want_g) = (0.0, vec![]);
            for i in 0..total {
                let q = i / nc;
                let (oh, z) = (f64::from(onehot[i]), f64::from(cls_base[i] + d_cls[i]));
                let quality = if quality { f64::from(iou_det[q]).clamp(0.05, 1.0) } else { 1.0 };
                let t = oh * f64::from(pos_w[q]) * quality;
                let f = |z: f64| scale * cls_cpu(&p, z, oh, f64::from(active[q]), t);
                want_loss += f(z);
                want_g.push(f64::from(g_out) * slope(z, f));
            }
            let loss_buf = ctx.alloc(4).unwrap();
            let g_buf = ctx.alloc(DType::F32.bytes(total)).unwrap();
            sparse_cdn_cls_fwd(&ctx, s(0), dbs, s(1), s(2), s(3), s(4), loss_buf.raw(), &p).unwrap();
            sparse_cdn_cls_bwd(&ctx, s(0), dbs, s(1), s(2), s(3), s(4), s(5), g_buf.raw(), &p).unwrap();
            let loss = read_pod::<f32>(&ctx, loss_buf.raw(), 1);
            assert_matches(&loss, &[want_loss], 1e-6, 1e-5, &format!("{tag} loss"));
            let g = read_pod::<f32>(&ctx, g_buf.raw(), total);
            assert_matches(&g, &want_g, 1e-6, 1e-4, &format!("{tag} grad_d_cls"));
        }
    }
}

#[test]
fn cdn_loss_raw_kernels_propagate_non_finite_dfl_logits() {
    let Some(ctx) = ctx() else { return };
    if ctx.caps().max_storage_buffers < 8 {
        return;
    }
    let n = 5usize;
    for (reg_max, dfl_margin) in [(8usize, 0u32), (8, 1), (36, 1)] {
        let tag = format!("R={reg_max} margin={dfl_margin}");
        let ch = 4 * reg_max;
        let mut rng = Rng::seed(2103);
        let mut logits = unif(&mut rng, n * ch, -2.0, 2.0);
        logits[reg_max + 2] = f32::NAN; // q0 top: one NaN bin
        logits[ch + 2 * reg_max] = f32::INFINITY; // q1 right: one +Inf bin
        logits[2 * ch..2 * ch + reg_max].fill(f32::NEG_INFINITY); // q2 left: no live bin
        logits[3 * ch + 3 * reg_max..4 * ch - 2].fill(f32::NEG_INFINITY); // q3 bottom: two live bins
        let bad = [(0, 1), (1, 2), (2, 0)];
        let anchors: Vec<f32> = [100.0, 90.0, 8.0, 1.0].iter().flat_map(|&v| [v; 5]).collect();
        let gt = [60.0f32, 50.0, 130.0, 140.0].repeat(n);

        let (lb, zb) = (upload_pod(&ctx, &logits), upload_pod(&ctx, &vec![0.0f32; n * ch]));
        let (ab, gb, go) = (upload_pod(&ctx, &anchors), upload_pod(&ctx, &gt), upload_pod(&ctx, &[1.0f32]));
        let s = |b| BufSlice::new(GpuBuffer::raw(b), 0);
        let alloc = |elems: usize| ctx.alloc(DType::F32.bytes(elems)).unwrap();
        let (dec, pd, iou, loss, g) = (alloc(n * 4), alloc(n * 4), alloc(n), alloc(1), alloc(n * ch));
        let p = CdnBoxParams {
            n,
            reg_max,
            dfl_margin,
            img_w: 320.0,
            img_h: 320.0,
            box_scale: 1.0,
            iou_scale: 0.0,
        };
        sparse_cdn_decode_fwd(&ctx, s(&lb), s(&ab), dec.raw(), n, reg_max, dfl_margin).unwrap();
        // The non-finite logits arrive through `d_box` here, as they would from a diverging head.
        sparse_cdn_box_fwd(&ctx, s(&zb), s(&lb), s(&ab), s(&gb), None, pd.raw(), iou.raw(), loss.raw(), &p)
            .unwrap();
        sparse_cdn_box_bwd(&ctx, s(&zb), s(&lb), s(&ab), s(&gb), None, s(&go), Some(g.raw()), None, &p)
            .unwrap();

        let (dec, pd) = (read_pod::<f32>(&ctx, dec.raw(), n * 4), read_pod::<f32>(&ctx, pd.raw(), n * 4));
        let g = read_pod::<f32>(&ctx, g.raw(), n * ch);
        for q in 0..n {
            let row: Vec<f64> = logits[q * ch..(q + 1) * ch].iter().map(|&v| f64::from(v)).collect();
            let want = decode_cpu(&row, [100.0, 90.0, 8.0], dfl_margin);
            for k in 0..4 {
                let is_bad = bad.contains(&(q, k));
                assert_eq!(want[k].is_nan(), is_bad, "{tag} q={q} side={k}: reference");
                for (name, got) in [("decode_fwd", dec[q * 4 + k]), ("box_fwd", pd[q * 4 + k])] {
                    let ok = if is_bad { got.is_nan() } else { (f64::from(got) - want[k]).abs() < 1e-4 };
                    assert!(ok, "{tag} {name} q={q} side={k}: got {got}, want {}", want[k]);
                }
                let side = &g[(q * 4 + k) * reg_max..(q * 4 + k + 1) * reg_max];
                if is_bad {
                    assert!(side.iter().all(|v| v.is_nan()), "{tag} grad q={q} side={k}: {side:?}");
                } else if q >= 3 {
                    assert!(side.iter().all(|v| v.is_finite()), "{tag} grad q={q} side={k}: {side:?}");
                }
            }
        }
        assert!(read_pod::<f32>(&ctx, loss.raw(), 1)[0].is_nan(), "{tag}: a NaN box must poison the loss");
    }
}

/// A buffer without `COPY_DST`, as a caller of the raw kernels may own, holding `init`.
fn storage_only(ctx: &GpuContext, init: &[f32]) -> wgpu::Buffer {
    let buf = ctx.wgpu_device().create_buffer(&wgpu::BufferDescriptor {
        label: None,
        size: size_of_val(init) as u64,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        mapped_at_creation: true,
    });
    buf.slice(..).get_mapped_range_mut().unwrap().copy_from_slice(bytemuck::cast_slice(init));
    buf.unmap();
    buf
}

#[test]
fn cdn_loss_raw_kernels_validate_aliasing_bounds_and_empty() {
    let Some(ctx) = ctx() else { return };
    if ctx.caps().max_storage_buffers < 8 {
        return;
    }
    // Exact sizes: the bounds below are tight, and the pool may serve a 1024 B request with 1280 B.
    let usage = wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC | wgpu::BufferUsages::COPY_DST;
    let exact = |elems: usize| raw_buf(ctx.wgpu_device(), DType::F32.bytes(elems), usage);
    let bufs: Vec<_> = (0..8).map(|_| exact(256)).collect();
    let s = |i: usize| BufSlice::new(&bufs[i], 0);
    let ok_box = CdnBoxParams {
        n: 2,
        reg_max: 4,
        dfl_margin: 0,
        img_w: 64.0,
        img_h: 64.0,
        box_scale: 1.0,
        iou_scale: 0.5,
    };
    let ok_cls = CdnClsParams {
        n: 2,
        nc: 4,
        cls_loss: ClsLossKind::Bce,
        mal_gamma: 0.0,
        vfl_alpha: 0.75,
        vfl_gamma: 2.0,
        qfl_beta: 2.0,
        cls_scale: 1.0,
    };

    // Invalid reg_max / img dims / negative scales rejected.
    assert!(matches!(
        sparse_cdn_box_fwd(
            &ctx,
            s(0),
            s(1),
            s(2),
            s(3),
            None,
            &bufs[5],
            &bufs[6],
            &bufs[7],
            &CdnBoxParams { reg_max: 1, ..ok_box }
        ),
        Err(GpuError::Shape(_))
    ));
    assert!(matches!(
        sparse_cdn_box_fwd(
            &ctx,
            s(0),
            s(1),
            s(2),
            s(3),
            None,
            &bufs[5],
            &bufs[6],
            &bufs[7],
            &CdnBoxParams { img_w: 0.0, ..ok_box }
        ),
        Err(GpuError::Shape(_))
    ));
    assert!(matches!(
        sparse_cdn_cls_fwd(
            &ctx,
            s(0),
            s(1),
            s(2),
            s(3),
            s(4),
            s(5),
            &bufs[6],
            &CdnClsParams { cls_scale: -1.0, ..ok_cls }
        ),
        Err(GpuError::Shape(_))
    ));

    // Writable output aliasing rejected.
    assert!(matches!(
        sparse_cdn_box_fwd(&ctx, s(0), s(1), s(2), s(3), Some(s(4)), &bufs[0], &bufs[6], &bufs[7], &ok_box),
        Err(GpuError::Shape(_))
    ));
    assert!(matches!(
        sparse_cdn_cls_bwd(&ctx, s(0), s(1), s(2), s(3), s(4), s(5), s(6), &bufs[1], &ok_cls),
        Err(GpuError::Shape(_))
    ));

    // Offsets that overflow `usize` or `u32`, and slices that run past their buffer, are rejected before
    // anything is bound: `bufs` hold 256 elements, box logits need 32, the class tensors 8.
    let fwd = |base: BufSlice<'_>, anc: BufSlice<'_>, di: BufSlice<'_>| {
        let (pd, iou, loss) = (&bufs[5], &bufs[6], &bufs[7]);
        sparse_cdn_box_fwd(&ctx, base, s(1), anc, s(3), Some(di), pd, iou, loss, &ok_box)
    };
    let at = |i: usize, offset: usize| BufSlice::new(&bufs[i], offset);
    fwd(at(0, 256 - 32), at(2, 256 - 8), at(4, 256 - 2)).unwrap();
    for off in [usize::MAX, usize::MAX - 1, u32::MAX as usize] {
        assert!(matches!(fwd(at(0, off), s(2), s(4)), Err(GpuError::Limit(_))), "offset {off}");
        assert!(matches!(fwd(s(0), at(2, off), s(4)), Err(GpuError::Limit(_))), "offset {off}");
        assert!(matches!(
            sparse_cdn_cls_bwd(&ctx, s(0), s(1), s(2), at(3, off), s(4), s(5), s(6), &bufs[7], &ok_cls),
            Err(GpuError::Limit(_))
        ));
    }
    assert!(matches!(fwd(at(0, 256 - 31), s(2), s(4)), Err(GpuError::Shape(_))));
    assert!(matches!(fwd(s(0), at(2, 256 - 7), s(4)), Err(GpuError::Shape(_))));
    assert!(matches!(fwd(s(0), s(2), at(4, 256 - 1)), Err(GpuError::Shape(_))));
    assert!(matches!(
        sparse_cdn_cls_fwd(&ctx, s(0), at(1, 256 - 7), s(2), s(3), s(4), s(5), &bufs[7], &ok_cls),
        Err(GpuError::Shape(_))
    ));
    assert!(matches!(
        sparse_cdn_decode_bwd(&ctx, s(0), s(1), s(2), at(3, 256 - 7), &bufs[7], 2, 4, 0),
        Err(GpuError::Shape(_))
    ));
    let small = exact(4); // pd_boxes needs 8 elements
    assert!(matches!(sparse_cdn_decode_fwd(&ctx, s(0), s(2), &small, 2, 4, 0), Err(GpuError::Shape(_))));
}

#[test]
fn cdn_loss_raw_zero_outputs_need_no_copy_dst() {
    let Some(ctx) = ctx() else { return };
    if ctx.caps().max_storage_buffers < 8 {
        return;
    }
    let bufs: Vec<_> = (0..7).map(|_| ctx.alloc(1024).unwrap()).collect();
    let s = |i: usize| BufSlice::new(bufs[i].raw(), 0);
    let pb = CdnBoxParams {
        n: 0,
        reg_max: 4,
        dfl_margin: 0,
        img_w: 64.0,
        img_h: 64.0,
        box_scale: 1.0,
        iou_scale: 0.0,
    };
    let pc = CdnClsParams {
        n: 0,
        nc: 4,
        cls_loss: ClsLossKind::Bce,
        mal_gamma: 0.0,
        vfl_alpha: 0.75,
        vfl_gamma: 2.0,
        qfl_beta: 2.0,
        cls_scale: 1.0,
    };

    // Empty batches write a 0.0 loss, and only the loss element.
    let loss = storage_only(&ctx, &[9.5, 7.0]);
    sparse_cdn_box_fwd(&ctx, s(0), s(1), s(2), s(3), None, bufs[5].raw(), bufs[6].raw(), &loss, &pb).unwrap();
    assert_eq!(read_pod::<f32>(&ctx, &loss, 2), [0.0, 7.0]);
    for p in [pc, CdnClsParams { n: 2, nc: 0, ..pc }] {
        let loss = storage_only(&ctx, &[9.5, 7.0]);
        sparse_cdn_cls_fwd(&ctx, s(0), s(1), s(2), s(3), s(4), s(5), &loss, &p).unwrap();
        assert_eq!(read_pod::<f32>(&ctx, &loss, 2), [0.0, 7.0]);
    }

    // A disabled IoU term zeroes the `n` requested `grad_d_iou` elements, with and without `d_iou`.
    for d_iou in [None, Some(s(4))] {
        let g_iou = storage_only(&ctx, &[3.0; 6]);
        let p = CdnBoxParams { n: 5, ..pb };
        sparse_cdn_box_bwd(&ctx, s(0), s(1), s(2), s(3), d_iou, s(5), None, Some(&g_iou), &p).unwrap();
        assert_eq!(read_pod::<f32>(&ctx, &g_iou, 6), [0.0, 0.0, 0.0, 0.0, 0.0, 3.0]);
    }
}
