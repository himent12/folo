use super::*;
use crate::error::GpuError;
use crate::kernels::assert_clean_portable_wgsl;
use crate::pool::GpuBuffer;
use crate::tests::{alloc_f32, ctx, raw_buf, read_pod, unif_vec, upload_pod};
use folo_core::rng::Rng;

const EPS: f64 = 1e-7;

fn ctx8() -> Option<GpuContext> {
    ctx().filter(|c| c.caps().max_storage_buffers >= 8)
}

fn default_cls(n: usize, nc: usize, cls_scale: f32) -> CdnClsParams {
    CdnClsParams {
        n,
        nc,
        cls_loss: ClsLossKind::Bce,
        mal_gamma: 0.0,
        vfl_alpha: 0.75,
        vfl_gamma: 2.0,
        qfl_beta: 2.0,
        cls_scale,
    }
}

fn default_box(
    n: usize,
    reg_max: usize,
    dfl_margin: u32,
    img: f32,
    box_scale: f32,
    iou_scale: f32,
) -> CdnBoxParams {
    CdnBoxParams { n, reg_max, dfl_margin, img_w: img, img_h: img, box_scale, iou_scale }
}

#[test]
fn cdn_loss_wgsl_is_portable_and_clean() {
    for r in [0u32, 4, 8, 16, 32] {
        for has_margin in [false, true] {
            let sd = Spec::new().u32("R", r).bool("HAS_MARGIN", has_margin);
            for def in [&SPARSE_CDN_DECODE_FWD, &SPARSE_CDN_DECODE_BWD] {
                assert_clean_portable_wgsl(def, sd.clone(), false, &[]);
            }
            for has_iou in [false, true] {
                let sf = sd.clone().bool("HAS_IOU", has_iou);
                assert_clean_portable_wgsl(&SPARSE_CDN_BOX_FWD, sf.clone(), false, &[]);
                for (nb, ni) in [(true, false), (true, true), (false, true)] {
                    if !ni || has_iou {
                        assert_clean_portable_wgsl(
                            &SPARSE_CDN_BOX_BWD,
                            sf.clone().bool("NEED_BOX", nb).bool("NEED_IOU", ni),
                            false,
                            &[],
                        );
                    }
                }
            }
        }
    }
    for ck in 0u32..=2 {
        for nm in 0u32..=3 {
            for &qm in if ck == 2 { &[0u32, 1, 2, 3][..] } else { &[0] } {
                for uq in [false, true] {
                    let sc = Spec::new()
                        .u32("CLS_KIND", ck)
                        .u32("NEG_MODE", nm)
                        .u32("QFL_MODE", qm)
                        .bool("USES_QUALITY", uq);
                    for def in [&SPARSE_CDN_CLS_FWD, &SPARSE_CDN_CLS_BWD] {
                        assert_clean_portable_wgsl(def, sc.clone(), false, &[]);
                    }
                }
            }
        }
    }
    assert_clean_portable_wgsl(&SPARSE_CDN_REDUCE_SUM, Spec::new(), false, &[]);
}

fn decode_cpu(logits: &[f64], [ax, ay, st]: [f64; 3], margin: u32) -> [f64; 4] {
    let d: Vec<f64> = logits
        .chunks(logits.len() / 4)
        .map(|side| {
            let m = side.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            let (z, num) = side.iter().enumerate().fold((0.0, 0.0), |(z, num), (i, &x)| {
                let e = (x - m).exp();
                (z + e, num + e * i as f64)
            });
            num / z
        })
        .collect();
    let [x1, y1, x2, y2] = [ax - d[0] * st, ay - d[1] * st, ax + d[2] * st, ay + d[3] * st];
    let shrink = |w: f64| ((w.max(0.0) - 0.5) * 0.5).clamp(0.0, f64::from(margin));
    let (dx, dy) = (shrink(x2 - x1), shrink(y2 - y1));
    [x1 + dx, y1 + dy, x2 - dx, y2 - dy]
}

fn box_cpu(pd: [f64; 4], gt: [f64; 4], img: [f64; 2], alpha: Option<f64>) -> (f64, f64, f64) {
    let sz = |b: [f64; 4]| ((b[2] - b[0]).max(0.0) + EPS, (b[3] - b[1]).max(0.0) + EPS);
    let ((w1, h1), (w2, h2)) = (sz(pd), sz(gt));
    let iw = (pd[2].min(gt[2]) - pd[0].max(gt[0])).max(0.0);
    let ih = (pd[3].min(gt[3]) - pd[1].max(gt[1])).max(0.0);
    let iou = iw * ih / ((w1 * h1 + w2 * h2 - iw * ih).max(0.0) + EPS);
    let (cw, ch) = (pd[2].max(gt[2]) - pd[0].min(gt[0]), pd[3].max(gt[3]) - pd[1].min(gt[1]));
    let (dx, dy) = (gt[0] + gt[2] - pd[0] - pd[2], gt[1] + gt[3] - pd[1] - pd[3]);
    let dist = 0.25 * (dx * dx + dy * dy) / (cw * cw + ch * ch + EPS);
    let asp = |w: f64, h: f64| {
        let u = (w - h) / (w + h + EPS);
        u / (1.0 + 0.28125 * u * u)
    };
    let v = 4.0 / std::f64::consts::PI.powi(2) * (asp(w2, h2) - asp(w1, h1)).powi(2);
    let alpha = alpha.unwrap_or_else(|| v / (v - iou + 1.0 + EPS).max(EPS));
    let l1: f64 = (0..4).map(|k| (((pd[k] - gt[k]) / img[k % 2]).powi(2) + 1e-6).sqrt() - 1e-3).sum();
    (1.0 - iou + dist + v * alpha + l1, iou, alpha)
}

fn cls_cpu(p: &CdnClsParams, z: f64, oh: f64, active: f64, t: f64) -> f64 {
    let sp = |x: f64| x.max(0.0) + (-x.abs()).exp().ln_1p();
    let (sig, bce) = (1.0 / (1.0 + (-z).exp()), sp(z) - z * t);
    let (neg_scale, neg_gamma, pos) = match p.cls_loss {
        ClsLossKind::Bce => (1.0, p.mal_gamma, bce * oh),
        ClsLossKind::Vfl => (p.vfl_alpha, p.vfl_gamma, bce * t),
        ClsLossKind::Qfl => {
            (1.0, p.qfl_beta, ((sig - t).powi(2) + 1e-12).sqrt().powf(f64::from(p.qfl_beta)) * bce * oh)
        }
    };
    f64::from(neg_scale) * sig.powf(f64::from(neg_gamma)) * sp(z) * (active - oh) + pos
}

fn slope(x: f64, f: impl Fn(f64) -> f64) -> f64 {
    (f(x + 1e-5) - f(x - 1e-5)) / 2e-5
}

#[track_caller]
fn assert_matches(got: &[f32], want: &[f64], atol: f64, rtol: f64, tag: &str) {
    assert_eq!(got.len(), want.len(), "{tag}: length");
    for (i, (&g, &w)) in got.iter().zip(want).enumerate() {
        assert!((f64::from(g) - w).abs() <= atol + rtol * w.abs(), "{tag}[{i}]: got {g}, want {w}");
    }
}

fn pack(ctx: &GpuContext, parts: &[&[f32]]) -> (GpuBuffer, Vec<usize>) {
    let (mut host, mut offs) = (vec![-777.0f32; 4], Vec::new());
    for (i, part) in parts.iter().enumerate() {
        offs.push(host.len());
        host.extend_from_slice(part);
        host.extend(std::iter::repeat_n(-777.0, 3 + 2 * i));
    }
    (upload_pod(ctx, &host), offs)
}

#[test]
fn cdn_loss_raw_box_kernels_match_cpu_with_packed_offsets() {
    let Some(ctx) = ctx8() else { return };
    let mut rng = Rng::seed(2101);
    for &(n, reg_max, dfl_margin, has_iou) in
        &[(1usize, 8usize, 0u32, false), (37, 16, 1, true), (193, 16, 2, true), (7, 36, 1, true)]
    {
        let (tag, ch) = (format!("n={n} R={reg_max}"), 4 * reg_max);
        let (box_base, d_box, d_iou, g_boxes) = (
            unif_vec(&mut rng, n * ch, -2.0, 2.0),
            unif_vec(&mut rng, n * ch, -0.5, 0.5),
            unif_vec(&mut rng, n, -1.5, 1.5),
            unif_vec(&mut rng, n * 4, -1.0, 1.0),
        );
        let (mut anchors, mut gt) = (vec![0.0f32; 4 * n], vec![0.0f32; 4 * n]);
        for q in 0..n {
            (anchors[q], anchors[n + q], anchors[2 * n + q]) =
                (rng.uniform(40.0, 280.0), rng.uniform(40.0, 280.0), [8.0, 16.0, 32.0][q % 3]);
            anchors[3 * n + q] = if q % 3 == 1 { 0.0 } else { rng.uniform(0.3, 1.0) };
            let (gx1, gy1) = (rng.uniform(10.0, 200.0), rng.uniform(10.0, 200.0));
            gt[q * 4..q * 4 + 4].copy_from_slice(&[
                gx1,
                gy1,
                gx1 + rng.uniform(8.0, 100.0),
                gy1 + rng.uniform(8.0, 100.0),
            ]);
        }
        let g_out = 2.5f32;
        let p = CdnBoxParams {
            img_w: 320.0,
            img_h: 256.0,
            ..default_box(n, reg_max, dfl_margin, 320.0, 0.75, if has_iou { 0.4 } else { 0.0 })
        };
        let (box_scale, iou_scale, mut want_loss) = (f64::from(p.box_scale), f64::from(p.iou_scale), 0.0);
        let (mut want_pd, mut want_dec, mut want_iou) = (vec![], vec![], vec![]);
        let (mut want_gbox, mut want_gdec, mut want_giou) = (vec![], vec![], vec![]);
        for q in 0..n {
            let base: Vec<f64> = box_base[q * ch..(q + 1) * ch].iter().map(|&v| f64::from(v)).collect();
            let logits: Vec<f64> =
                (0..ch).map(|k| f64::from(box_base[q * ch + k] + d_box[q * ch + k])).collect();
            let (anc, pos_w) =
                ([0, 1, 2].map(|row| f64::from(anchors[row * n + q])), f64::from(anchors[3 * n + q]));
            let (g4, gb, img): ([f64; 4], [f64; 4], [f64; 2]) = (
                std::array::from_fn(|k| f64::from(gt[q * 4 + k])),
                std::array::from_fn(|k| f64::from(g_boxes[q * 4 + k])),
                [320.0, 256.0],
            );
            let pd = decode_cpu(&logits, anc, dfl_margin);
            let (l_box, iou, alpha) = box_cpu(pd, g4, img, None);
            let (z, bce) = (f64::from(d_iou[q]), |z: f64| z.exp().ln_1p() - z * iou);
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
                    f64::from(g_out)
                        * pos_w
                        * box_scale
                        * slope(logits[k], |x| box_cpu(at(x), g4, img, Some(alpha)).0)
                });
                want_gdec.push(slope(logits[k], |x| at(x).iter().zip(gb).map(|(b, g)| b * g).sum::<f64>()));
            }
        }
        let ((pb, o), db) =
            (pack(&ctx, &[&box_base, &anchors, &gt, &d_iou, &g_boxes, &[g_out]]), upload_pod(&ctx, &d_box));
        let (s, dbs) = (|i: usize| BufSlice::new(pb.raw(), o[i]), BufSlice::new(db.raw(), 0));
        let (pd_b, dec_b, iou_b, loss_b) =
            (alloc_f32(&ctx, n * 4), alloc_f32(&ctx, n * 4), alloc_f32(&ctx, n), alloc_f32(&ctx, 1));
        let (gbox_b, giou_b, gdec_b) = (alloc_f32(&ctx, n * ch), alloc_f32(&ctx, n), alloc_f32(&ctx, n * ch));
        let di = has_iou.then_some(s(3));
        sparse_cdn_box_fwd(&ctx, s(0), dbs, s(1), s(2), di, pd_b.raw(), iou_b.raw(), loss_b.raw(), &p)
            .unwrap();
        sparse_cdn_box_bwd(&ctx, s(0), dbs, s(1), s(2), di, s(5), Some(gbox_b.raw()), Some(giou_b.raw()), &p)
            .unwrap();
        sparse_cdn_decode_fwd(&ctx, s(0), s(1), dec_b.raw(), n, reg_max, dfl_margin).unwrap();
        sparse_cdn_decode_bwd(&ctx, s(0), dbs, s(1), s(4), gdec_b.raw(), n, reg_max, dfl_margin).unwrap();

        let rd = |b: &GpuBuffer, len| read_pod::<f32>(&ctx, b.raw(), len);
        assert_matches(&rd(&pd_b, n * 4), &want_pd, 1e-4, 1e-6, &format!("{tag} pd_boxes"));
        assert_matches(&rd(&dec_b, n * 4), &want_dec, 1e-4, 1e-6, &format!("{tag} decode_fwd"));
        assert_matches(&rd(&iou_b, n), &want_iou, 2e-6, 1e-5, &format!("{tag} iou_det"));
        assert_matches(&rd(&loss_b, 1), &[want_loss], 1e-6, 1e-5, &format!("{tag} loss"));
        let gbox = rd(&gbox_b, n * ch);
        assert_matches(&gbox, &want_gbox, 1e-6, 1e-3, &format!("{tag} grad_d_box"));
        assert_matches(&rd(&gdec_b, n * ch), &want_gdec, 2e-5, 1e-4, &format!("{tag} decode_bwd"));
        assert_matches(&rd(&giou_b, n), &want_giou, 1e-6, 1e-5, &format!("{tag} grad_d_iou"));
        for q in (1..n).step_by(3) {
            assert!(gbox[q * ch..(q + 1) * ch].iter().all(|&v| v == 0.0), "{tag} q={q}: expected 0 grad");
        }
    }
}

#[test]
fn cdn_loss_raw_cls_kernels_match_cpu_with_packed_offsets() {
    let Some(ctx) = ctx8() else { return };
    let mut rng = Rng::seed(2102);
    let base = default_cls(0, 0, 0.3);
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
        let (cls_base, d_cls, iou_det) = (
            unif_vec(&mut rng, total, -2.0, 1.0),
            unif_vec(&mut rng, total, -2.0, 2.0),
            unif_vec(&mut rng, n, 0.0, 1.0),
        );
        let (mut onehot, mut pos_w, mut active) = (vec![0.0f32; total], vec![0.0f32; n], vec![1.0f32; n]);
        for q in 0..n {
            match q % 3 {
                0 => {
                    onehot[q * nc + q % nc] = 1.0;
                    pos_w[q] = rng.uniform(0.3, 1.0);
                }
                1 => {}
                _ => active[q] = 0.0,
            }
        }
        let g_out = 2.5f32;
        let ((pb, o), db) = (
            pack(&ctx, &[&cls_base, &onehot, &pos_w, &active, &iou_det, &[g_out]]),
            upload_pod(&ctx, &d_cls),
        );
        let (s, dbs) = (|i: usize| BufSlice::new(pb.raw(), o[i]), BufSlice::new(db.raw(), 0));
        for (mode, p) in modes {
            let (p, tag) = (CdnClsParams { n, nc, ..p }, format!("{mode} {n}x{nc}"));
            let (quality, scale) =
                (p.cls_loss != ClsLossKind::Bce || p.mal_gamma > 0.0, f64::from(p.cls_scale));
            let (mut want_loss, mut want_g) = (0.0, vec![]);
            for i in 0..total {
                let (q, oh, z) = (i / nc, f64::from(onehot[i]), f64::from(cls_base[i] + d_cls[i]));
                let t = oh
                    * f64::from(pos_w[q])
                    * if quality { f64::from(iou_det[q]).clamp(0.05, 1.0) } else { 1.0 };
                let f = |z: f64| scale * cls_cpu(&p, z, oh, f64::from(active[q]), t);
                want_loss += f(z);
                want_g.push(f64::from(g_out) * slope(z, f));
            }
            let (loss_b, g_b) = (alloc_f32(&ctx, 1), alloc_f32(&ctx, total));
            sparse_cdn_cls_fwd(&ctx, s(0), dbs, s(1), s(2), s(3), s(4), loss_b.raw(), &p).unwrap();
            sparse_cdn_cls_bwd(&ctx, s(0), dbs, s(1), s(2), s(3), s(4), s(5), g_b.raw(), &p).unwrap();
            assert_matches(
                &read_pod::<f32>(&ctx, loss_b.raw(), 1),
                &[want_loss],
                1e-6,
                1e-5,
                &format!("{tag} loss"),
            );
            assert_matches(
                &read_pod::<f32>(&ctx, g_b.raw(), total),
                &want_g,
                1e-6,
                1e-4,
                &format!("{tag} grad_d_cls"),
            );
        }
    }
}

#[test]
fn cdn_loss_raw_kernels_propagate_non_finite_dfl_logits() {
    let Some(ctx) = ctx8() else { return };
    let n = 5usize;
    for (reg_max, dfl_margin) in [(8usize, 0u32), (8, 1), (36, 1)] {
        let (tag, ch, mut rng) = (format!("R={reg_max} margin={dfl_margin}"), 4 * reg_max, Rng::seed(2103));
        let mut logits = unif_vec(&mut rng, n * ch, -2.0, 2.0);
        logits[reg_max + 2] = f32::NAN;
        logits[ch + 2 * reg_max] = f32::INFINITY;
        logits[2 * ch..2 * ch + reg_max].fill(f32::NEG_INFINITY);
        logits[3 * ch + 3 * reg_max..4 * ch - 2].fill(f32::NEG_INFINITY);
        let bad = [(0, 1), (1, 2), (2, 0)];
        let anchors: Vec<f32> = [100.0, 90.0, 8.0, 1.0].iter().flat_map(|&v| [v; 5]).collect();
        let (lb, zb) = (upload_pod(&ctx, &logits), upload_pod(&ctx, &vec![0.0f32; n * ch]));
        let (ab, gb, go) = (
            upload_pod(&ctx, &anchors),
            upload_pod(&ctx, &[60.0f32, 50.0, 130.0, 140.0].repeat(n)),
            upload_pod(&ctx, &[1.0f32]),
        );
        let s = |b| BufSlice::new(GpuBuffer::raw(b), 0);
        let (dec, pd, iou, loss, g) = (
            alloc_f32(&ctx, n * 4),
            alloc_f32(&ctx, n * 4),
            alloc_f32(&ctx, n),
            alloc_f32(&ctx, 1),
            alloc_f32(&ctx, n * ch),
        );
        let p = default_box(n, reg_max, dfl_margin, 320.0, 1.0, 0.0);
        sparse_cdn_decode_fwd(&ctx, s(&lb), s(&ab), dec.raw(), n, reg_max, dfl_margin).unwrap();
        sparse_cdn_box_fwd(&ctx, s(&zb), s(&lb), s(&ab), s(&gb), None, pd.raw(), iou.raw(), loss.raw(), &p)
            .unwrap();
        sparse_cdn_box_bwd(&ctx, s(&zb), s(&lb), s(&ab), s(&gb), None, s(&go), Some(g.raw()), None, &p)
            .unwrap();
        let (dec, pd, g) = (
            read_pod::<f32>(&ctx, dec.raw(), n * 4),
            read_pod::<f32>(&ctx, pd.raw(), n * 4),
            read_pod::<f32>(&ctx, g.raw(), n * ch),
        );
        for q in 0..n {
            let row: Vec<f64> = logits[q * ch..(q + 1) * ch].iter().map(|&v| f64::from(v)).collect();
            let want = decode_cpu(&row, [100.0, 90.0, 8.0], dfl_margin);
            for k in 0..4 {
                let is_bad = bad.contains(&(q, k));
                assert_eq!(want[k].is_nan(), is_bad, "{tag} q={q} side={k}: reference");
                for (name, got) in [("decode_fwd", dec[q * 4 + k]), ("box_fwd", pd[q * 4 + k])] {
                    assert!(
                        if is_bad { got.is_nan() } else { (f64::from(got) - want[k]).abs() < 1e-4 },
                        "{tag} {name} q={q} side={k}: got {got}, want {}",
                        want[k]
                    );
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
    let Some(ctx) = ctx8() else { return };
    let usage = wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC | wgpu::BufferUsages::COPY_DST;
    let exact = |elems: usize| raw_buf(ctx.wgpu_device(), DType::F32.bytes(elems), usage);
    let bufs: Vec<_> = (0..8).map(|_| exact(256)).collect();
    let (s, at) = (|i: usize| BufSlice::new(&bufs[i], 0), |i: usize, off| BufSlice::new(&bufs[i], off));
    let (ok_box, ok_cls, small) = (default_box(2, 4, 0, 64.0, 1.0, 0.5), default_cls(2, 4, 1.0), exact(4));
    let fwd = |base, anc, di| {
        sparse_cdn_box_fwd(&ctx, base, s(1), anc, s(3), Some(di), &bufs[5], &bufs[6], &bufs[7], &ok_box)
    };
    for r in [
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
            &CdnBoxParams { reg_max: 1, ..ok_box },
        ),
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
            &CdnBoxParams { img_w: 0.0, ..ok_box },
        ),
        sparse_cdn_cls_fwd(
            &ctx,
            s(0),
            s(1),
            s(2),
            s(3),
            s(4),
            s(5),
            &bufs[6],
            &CdnClsParams { cls_scale: -1.0, ..ok_cls },
        ),
        sparse_cdn_box_fwd(&ctx, s(0), s(1), s(2), s(3), Some(s(4)), &bufs[0], &bufs[6], &bufs[7], &ok_box),
        sparse_cdn_cls_bwd(&ctx, s(0), s(1), s(2), s(3), s(4), s(5), s(6), &bufs[1], &ok_cls),
        fwd(at(0, 256 - 31), s(2), s(4)),
        fwd(s(0), at(2, 256 - 7), s(4)),
        fwd(s(0), s(2), at(4, 256 - 1)),
        sparse_cdn_cls_fwd(&ctx, s(0), at(1, 256 - 7), s(2), s(3), s(4), s(5), &bufs[7], &ok_cls),
        sparse_cdn_decode_bwd(&ctx, s(0), s(1), s(2), at(3, 256 - 7), &bufs[7], 2, 4, 0),
        sparse_cdn_decode_fwd(&ctx, s(0), s(2), &small, 2, 4, 0),
    ] {
        assert!(matches!(r, Err(GpuError::Shape(_))));
    }
    fwd(at(0, 256 - 32), at(2, 256 - 8), at(4, 256 - 2)).unwrap();
    for off in [usize::MAX, usize::MAX - 1, u32::MAX as usize] {
        for r in [
            fwd(at(0, off), s(2), s(4)),
            fwd(s(0), at(2, off), s(4)),
            sparse_cdn_cls_bwd(&ctx, s(0), s(1), s(2), at(3, off), s(4), s(5), s(6), &bufs[7], &ok_cls),
        ] {
            assert!(matches!(r, Err(GpuError::Limit(_))), "offset {off}");
        }
    }
}

#[test]
fn cdn_loss_raw_zero_outputs_need_no_copy_dst() {
    let Some(ctx) = ctx8() else { return };
    let bufs: Vec<_> = (0..7).map(|_| ctx.alloc(1024).unwrap()).collect();
    let s = |i: usize| BufSlice::new(bufs[i].raw(), 0);
    let (pb, pc) = (default_box(0, 4, 0, 64.0, 1.0, 0.0), default_cls(0, 4, 1.0));
    let loss = storage_only(&ctx, &[9.5, 7.0]);
    sparse_cdn_box_fwd(&ctx, s(0), s(1), s(2), s(3), None, bufs[5].raw(), bufs[6].raw(), &loss, &pb).unwrap();
    assert_eq!(read_pod::<f32>(&ctx, &loss, 2), [0.0, 7.0]);
    for p in [pc, CdnClsParams { n: 2, nc: 0, ..pc }] {
        let loss = storage_only(&ctx, &[9.5, 7.0]);
        sparse_cdn_cls_fwd(&ctx, s(0), s(1), s(2), s(3), s(4), s(5), &loss, &p).unwrap();
        assert_eq!(read_pod::<f32>(&ctx, &loss, 2), [0.0, 7.0]);
    }
    for d_iou in [None, Some(s(4))] {
        let g_iou = storage_only(&ctx, &[3.0; 6]);
        sparse_cdn_box_bwd(
            &ctx,
            s(0),
            s(1),
            s(2),
            s(3),
            d_iou,
            s(5),
            None,
            Some(&g_iou),
            &CdnBoxParams { n: 5, ..pb },
        )
        .unwrap();
        assert_eq!(read_pod::<f32>(&ctx, &g_iou, 6), [0.0, 0.0, 0.0, 0.0, 0.0, 3.0]);
    }
}
