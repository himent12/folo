use super::*;
use crate::tests::backend::{assert_close_t, dev};

fn default_settings(reg_max: usize) -> LossSettings {
    LossSettings {
        reg_max,
        gains: [7.5, 0.5, 1.5],
        tal: TalSettings {
            topk: 4,
            topk2: None,
            alpha: 0.5,
            beta: 6.0,
            eps: 1e-9,
            min_box_size: 0.0,
            eps_free: false,
            nwd_weight: 0.0,
            stal_min_px: 0.0,
        },
        mal_gamma: 0.0,
        cls_loss: ClsLossKind::Bce,
        vfl_alpha: 0.75,
        vfl_gamma: 2.0,
        qfl_beta: 2.0,
        nwd_weight: 0.0,
        box_loss: BoxLossKind::Ciou,
        rpiou_beta: 0.5,
        rpiou_kappa: 2.0,
        rpiou_delta: 0.5,
        dfl_ot_weight: 0.0,
        dfl_crps_weight: 0.0,
    }
}

struct SmallFixture {
    bx: Tensor,
    cx: Tensor,
    pts: Vec<[f32; 2]>,
    strides: Vec<f32>,
    gt_boxes: Vec<[f32; 4]>,
    gt_labels: Vec<u32>,
}

fn small_fixture(dev: Device, reg_max: usize) -> SmallFixture {
    let pts: Vec<_> = (0..4).flat_map(|y| (0..4).map(move |x| [x as f32 + 0.5, y as f32 + 0.5])).collect();
    let mut rng = folo_core::rng::Rng::seed(1234);
    let bx = Tensor::rand_uniform([1, 4 * reg_max, pts.len()], -1.0, 1.5, &mut rng).to_device(dev).unwrap();
    let cx = Tensor::rand_uniform([1, 3, pts.len()], -2.0, 1.0, &mut rng).to_device(dev).unwrap();
    SmallFixture {
        bx,
        cx,
        strides: vec![8.0; pts.len()],
        pts,
        gt_boxes: vec![[4.0, 4.0, 28.0, 28.0]],
        gt_labels: vec![1],
    }
}

impl SmallFixture {
    fn anchors(&self) -> AnchorTable<'_> {
        AnchorTable { points: &self.pts, strides: &self.strides }
    }
    fn gts(&self) -> [ImageGt<'_>; 1] {
        [ImageGt { boxes: &self.gt_boxes, labels: &self.gt_labels, ..Default::default() }]
    }
    fn leaves(&self) -> (Tensor, Tensor) {
        (self.bx.detach().requires_grad_(), self.cx.detach().requires_grad_())
    }
}

#[test]
fn detect_backward_f16_grad_device_mismatch_and_mal_gamma_cap() {
    let dev = dev!();
    let f = small_fixture(dev, 8);
    let (anchors, gts, mut cfg) = (f.anchors(), f.gts(), default_settings(8));
    cfg.mal_gamma = 5.1;
    assert!(detection_loss(&f.bx, &f.cx, &anchors, &gts, &cfg).is_err());
    cfg.mal_gamma = 5.0;
    assert!(detection_loss(&f.bx, &f.cx, &anchors, &gts, &cfg).is_ok());
    cfg.mal_gamma = 0.0;
    let (b_leaf, c_leaf) = f.leaves();
    let loss = detection_loss(&b_leaf, &c_leaf, &anchors, &gts, &cfg).unwrap();
    assert!(matches!(loss.total.backward_with(&Tensor::scalar(2.0f32)), Err(Error::DeviceMismatch { .. })));
    if folo_core::backend::computes_f16(dev) {
        let ((b32, c32), (b16, c16)) = (f.leaves(), f.leaves());
        let g32 = Tensor::scalar(2.5f32).to_device(dev).unwrap();
        let gr32 =
            detection_loss(&b32, &c32, &anchors, &gts, &cfg).unwrap().total.backward_with(&g32).unwrap();
        let g16 = g32.to_dtype(DType::F16).unwrap();
        let gr16 =
            detection_loss(&b16, &c16, &anchors, &gts, &cfg).unwrap().total.backward_with(&g16).unwrap();
        assert_close_t(gr16.get(&b16).unwrap(), gr32.get(&b32).unwrap(), 1e-5, 1e-5, "detect f16 g dbox");
        assert_close_t(gr16.get(&c16).unwrap(), gr32.get(&c32).unwrap(), 1e-5, 1e-5, "detect f16 g dcls");
    }
}

#[test]
fn detect_non_finite_grad_propagates_in_det_box() {
    let (dev, base) = (dev!(), default_settings(8));
    let f = small_fixture(dev, 8);
    let (anchors, gts) = (f.anchors(), f.gts());
    let cases = [
        ("rpiou", LossSettings { box_loss: BoxLossKind::Rpiou, gains: [7.5, 0.5, 0.0], ..base }),
        ("saeiou", LossSettings { box_loss: BoxLossKind::Saeiou, gains: [7.5, 0.5, 0.0], ..base }),
        ("ot_dfl", LossSettings { dfl_ot_weight: 0.5, gains: [0.0, 0.5, 1.5], ..base }),
        ("crps_dfl", LossSettings { dfl_crps_weight: 0.5, gains: [0.0, 0.5, 1.5], ..base }),
    ];
    for (label, cfg) in &cases {
        for bad_g in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            let (b_leaf, c_leaf) = f.leaves();
            let loss = detection_loss(&b_leaf, &c_leaf, &anchors, &gts, cfg).unwrap();
            assert!(loss.stats.to_vec::<f32>().unwrap()[4] > 0.0, "{label}: expected positive anchors");
            let g_bad = Tensor::scalar(bad_g).to_device(dev).unwrap();
            let dbox =
                loss.total.backward_with(&g_bad).unwrap().get(&b_leaf).unwrap().to_vec::<f32>().unwrap();
            assert!(
                dbox.iter().any(|v| !v.is_finite()) && (!bad_g.is_nan() || dbox.iter().any(|v| v.is_nan())),
                "{label} g={bad_g}"
            );
        }
    }
}

/// Classification loss of one logit `x` with soft target `t`, and its derivative, in f64 (docs/MODEL.md §7.4).
fn cls_ref(cfg: &LossSettings, x: f64, t: f64) -> (f64, f64) {
    let (p, q, sp) = (1.0 / (1.0 + (-x).exp()), 1.0 / (1.0 + x.exp()), x.max(0.0) + (-x.abs()).exp().ln_1p());
    if t == 0.0 {
        let (al, g) = match cfg.cls_loss {
            ClsLossKind::Bce => (1.0, cfg.mal_gamma as f64),
            ClsLossKind::Vfl => (cfg.vfl_alpha as f64, cfg.vfl_gamma as f64),
            ClsLossKind::Qfl => (1.0, cfg.qfl_beta as f64),
        };
        return (al * p.powf(g) * sp, al * p.powf(g) * (g * q * sp + p));
    }
    let bce = sp - x * t;
    match cfg.cls_loss {
        ClsLossKind::Bce => (bce, p - t),
        ClsLossKind::Vfl => (t * bce, t * (p - t)),
        ClsLossKind::Qfl => {
            let (b, diff) = (cfg.qfl_beta as f64, p - t);
            let d = diff.abs();
            (d.powf(b) * bce, d.powf(b) * diff + b * d.powf(b - 1.0) * diff.signum() * p * q * bce)
        }
    }
}

#[test]
fn detect_saeiou_sharp_dfl_jacobian_and_focal_specializations() {
    let (dev, reg_max) = (dev!(), 8);
    let (pts, strides, gt_boxes, gt_labels) =
        ([[2.5f32, 2.5]], [8.0f32], [[2.0f32, 2.0, 38.0, 38.0]], [0u32]);
    let (anchors, gts) = (
        AnchorTable { points: &pts, strides: &strides },
        [ImageGt { boxes: &gt_boxes, labels: &gt_labels, ..Default::default() }],
    );
    let mut bx_data = vec![-100.0f32; 4 * reg_max];
    (0..4).for_each(|s| (bx_data[s * reg_max + 2], bx_data[s * reg_max + 3]) = (30.0, 0.0));
    let bx = Tensor::from_vec(bx_data, [1, 4 * reg_max, 1]).unwrap().to_device(dev).unwrap().requires_grad_();
    let cx = Tensor::from_slice(&[1.0f32, -1.0], [1, 2, 1]).unwrap().to_device(dev).unwrap().requires_grad_();
    let base = default_settings(reg_max);
    let cfg = LossSettings {
        box_loss: BoxLossKind::Saeiou,
        gains: [7.5, 0.0, 0.0],
        tal: TalSettings { topk: 1, ..base.tal },
        ..base
    };
    let g = detection_loss(&bx, &cx, &anchors, &gts, &cfg).unwrap().total.backward().unwrap();
    let dbox = g.get(&bx).unwrap().to_vec::<f32>().unwrap();
    for side in 0..4 {
        let (g2, g3) = (dbox[side * reg_max + 2], dbox[side * reg_max + 3]);
        assert!(
            g2.is_finite() && g2.abs() > 1e-16 && g3.is_finite() && g3.abs() > 1e-16,
            "side {side}: {g2:e}, {g3:e}"
        );
        assert!(((g2 + g3) / g3.abs()).abs() < 1e-4, "side {side}: g2={g2:e}, g3={g3:e}");
    }

    let f2 = small_fixture(dev, reg_max);
    let (bx2, anc2, gts2, a2, base_cls) = (
        Tensor::zeros_with([1, 4 * reg_max, f2.pts.len()], DType::F32, dev).unwrap(),
        f2.anchors(),
        f2.gts(),
        f2.pts.len(),
        f2.cx.to_vec::<f32>().unwrap(),
    );
    let cls_cfg = |cls_loss, mal_gamma, vfl_gamma, qfl_beta| LossSettings {
        cls_loss,
        mal_gamma,
        vfl_gamma,
        qfl_beta,
        gains: [0.0, 1.0, 0.0],
        ..base
    };
    for (label, cfg) in [
        ("mal_g1", cls_cfg(ClsLossKind::Bce, 1.0, base.vfl_gamma, base.qfl_beta)),
        ("mal_g2", cls_cfg(ClsLossKind::Bce, 2.0, base.vfl_gamma, base.qfl_beta)),
        ("vfl_g1", cls_cfg(ClsLossKind::Vfl, 0.0, 1.0, base.qfl_beta)),
        ("vfl_g2", cls_cfg(ClsLossKind::Vfl, 0.0, 2.0, base.qfl_beta)),
        ("qfl_b1", cls_cfg(ClsLossKind::Qfl, 0.0, base.vfl_gamma, 1.0)),
        ("qfl_b2", cls_cfg(ClsLossKind::Qfl, 0.0, base.vfl_gamma, 2.0)),
    ] {
        let c_leaf = f2.cx.detach().requires_grad_();
        let (loss, asg) = detection_loss_with_assignment(&bx2, &c_leaf, &anc2, &gts2, &cfg).unwrap();
        let (stats, dense) = (loss.stats.to_vec::<f32>().unwrap(), asg.dense.to_vec::<u32>().unwrap());
        let dcls = loss.total.backward().unwrap().get(&c_leaf).unwrap().to_vec::<f32>().unwrap();
        let (scale, mut sum_ref) = (stats[9] as f64, 0.0f64);
        for c in 0..3 {
            for a in 0..a2 {
                let (idx, x) = (c * a2 + a, base_cls[c * a2 + a] as f64);
                let t = if dense[a] == (c + 1) as u32 { f32::from_bits(dense[a2 + a]) as f64 } else { 0.0 };
                let (elem, gx) = cls_ref(&cfg, x, t);
                sum_ref += elem;
                let want_g = (scale * gx) as f32;
                assert!(
                    (dcls[idx] - want_g).abs() <= 1e-5 + 1e-4 * want_g.abs(),
                    "{label}[{idx}]: {} vs {want_g}",
                    dcls[idx]
                );
            }
        }
        let want_loss = (sum_ref / stats[7] as f64) as f32;
        assert!(
            (stats[2] - want_loss).abs() <= 1e-5 + 1e-4 * want_loss.abs(),
            "{label}: {} vs {want_loss}",
            stats[2]
        );
    }
}

#[test]
fn multi_label_candidates_iou_screens_raw_cls_f32_f16_wide_nc_nan_and_overflow() {
    let dev = dev!();
    let sigm = |z: f32| if z >= 0.0 { 1.0 / (1.0 + (-z).exp()) } else { z.exp() / (1.0 + z.exp()) };
    let run_on = |target_dev: Device, dts: &[DType], label: &str| {
        for &nc in &[5usize, 129usize] {
            let (b, a, conf) = (2usize, 11usize, 0.30f32);
            let conf_guard = conf * (1.0 - 1e-4);
            let mut rng = folo_core::rng::Rng::seed(9900 + nc as u64);
            let mut dec = vec![0.0f32; b * (4 + nc) * a];
            let mut iou = vec![0.0f32; b * a];
            for i in 0..b {
                for j in 0..a {
                    for k in 0..4 {
                        dec[(i * (4 + nc) + k) * a + j] = (j * 4 + k) as f32;
                    }
                    iou[i * a + j] = match (i, j) {
                        (0, 2) => f32::NAN,
                        (0, 3) => f32::INFINITY,
                        (0, 4) => f32::NEG_INFINITY,
                        _ => rng.next_f32() * 8.0 - 4.0,
                    };
                    for c in 0..nc {
                        dec[(i * (4 + nc) + 4 + c) * a + j] = match (i, j, c) {
                            (1, 3, 1) => f32::NAN,
                            (0, 3, 0) => 0.9,
                            (0, 3, 1) => f32::INFINITY,
                            (0, 4, 0) => 0.95,
                            (1, 5, c) if c == nc - 1 => 0.95,
                            _ => rng.next_f32(),
                        };
                    }
                }
            }
            let dec_g = Tensor::from_vec(dec.clone(), [b, 4 + nc, a]).unwrap().to_device(target_dev).unwrap();
            for &dt in dts {
                let iou_cpu = Tensor::from_vec(iou.clone(), [b, 1, a]).unwrap();
                let iou_src = if dt == DType::F16 { iou_cpu.to_dtype(DType::F16).unwrap() } else { iou_cpu };
                let iou_g = iou_src.to_device(target_dev).unwrap();
                let iou_eff = if dt == DType::F16 {
                    iou_src.to_dtype(DType::F32).unwrap().to_vec::<f32>().unwrap()
                } else {
                    iou.clone()
                };
                for cap in [a * nc, 4usize] {
                    let out = multi_label_candidates_iou(&dec_g, &iou_g, conf_guard, cap).unwrap();
                    let words = out.to_vec::<u32>().unwrap();
                    let region = candidate_region_words(cap);
                    for i in 0..b {
                        let count = words[i * region] as usize;
                        let mut got = Vec::new();
                        for w in words[i * region + 1..][..3 * count.min(cap)].as_chunks::<3>().0 {
                            got.push((w[0] as usize, w[1] as usize, w[2]));
                        }
                        got.sort_unstable();
                        let mut want_strict = Vec::new();
                        for j in 0..a {
                            let z = iou_eff[i * a + j];
                            if z.is_nan() {
                                continue;
                            }
                            let p_iou = sigm(z);
                            for c in 0..nc {
                                let cls = dec[(i * (4 + nc) + 4 + c) * a + j];
                                if !cls.is_nan() && (cls.clamp(0.0, 1.0) * p_iou).sqrt() > conf {
                                    want_strict.push((j, c, cls.to_bits()));
                                }
                            }
                        }
                        if cap >= a * nc {
                            assert!(
                                count >= want_strict.len(),
                                "{label} nc={nc} {dt:?} img={i}: count {count} < {}",
                                want_strict.len()
                            );
                            for item in &want_strict {
                                assert!(
                                    got.binary_search(item).is_ok(),
                                    "{label} nc={nc} {dt:?} img={i}: missing {item:?}"
                                );
                            }
                            for &(j, c, bits) in &got {
                                assert!(!iou_eff[i * a + j].is_nan());
                                assert_eq!(bits, dec[(i * (4 + nc) + 4 + c) * a + j].to_bits());
                            }
                        } else {
                            assert!(count >= want_strict.len());
                        }
                    }
                }
                // Explicit +Inf IoU (`cls = 0.9, conf = 0.8 -> sqrt(0.9) ~ 0.949`) + -Inf/NaN exclusion.
                let out_hi = multi_label_candidates_iou(&dec_g, &iou_g, 0.8 * (1.0 - 1e-4), a * nc).unwrap();
                let w_hi = out_hi.to_vec::<u32>().unwrap();
                let n0 = w_hi[0] as usize;
                let pairs0: Vec<(u32, u32, u32)> =
                    w_hi[1..1 + 3 * n0].as_chunks::<3>().0.iter().map(|r| (r[0], r[1], r[2])).collect();
                assert!(
                    pairs0.contains(&(3, 0, 0.9f32.to_bits())),
                    "{label} {dt:?}: +Inf iou anchor with cls=0.9 must survive conf=0.8"
                );
                assert!(
                    pairs0.contains(&(3, 1, f32::INFINITY.to_bits())),
                    "{label} {dt:?}: +Inf cls with +Inf iou must survive conf=0.8"
                );
                assert!(
                    pairs0.iter().all(|&(an, _, _)| an != 2 && an != 4),
                    "{label} {dt:?}: NaN and -Inf iou anchors must be excluded"
                );
            }
        }
    };

    run_on(dev, &[DType::F32, DType::F16], "default");
    if let Some((ctx_nf, dev_nf)) = crate::tests::alloc_private_no_f16_dev() {
        assert!(!ctx_nf.caps().shader_f16);
        run_on(dev_nf, &[DType::F32, DType::F16], "no_shader_f16");
    }
}

#[test]
fn detect_aux_reduce_subgroup_matches_portable() {
    let dev = dev!();
    let f = small_fixture(dev, 8);
    let (loss, asg) =
        detection_loss_with_assignment(&f.bx, &f.cx, &f.anchors(), &f.gts(), &default_settings(8)).unwrap();
    let mut rng = folo_core::rng::Rng::seed(777);
    let iou = Tensor::randn([1, 1, f.pts.len()], 0.0, 1.0, &mut rng).to_device(dev).unwrap();
    let early = Tensor::randn([1, 32, f.pts.len()], 0.0, 1.0, &mut rng).to_device(dev).unwrap();

    let l_iou_sg = iou_quality_loss(&iou, &f.bx, &asg, &loss.stats, 1.0).unwrap().item::<f32>().unwrap();
    let l_gl_sg = go_lsd_loss(&early, &f.bx, &asg, &loss.stats, 2.0, 0.5).unwrap().item::<f32>().unwrap();

    let prev = crate::kernels::FORCE_NO_SUBGROUPS.with(|c| c.replace(true));
    let l_iou_port = iou_quality_loss(&iou, &f.bx, &asg, &loss.stats, 1.0).unwrap().item::<f32>().unwrap();
    let l_gl_port = go_lsd_loss(&early, &f.bx, &asg, &loss.stats, 2.0, 0.5).unwrap().item::<f32>().unwrap();
    crate::kernels::FORCE_NO_SUBGROUPS.with(|c| c.set(prev));

    assert!((l_iou_sg - l_iou_port).abs() < 1e-6, "iou sg={l_iou_sg} vs port={l_iou_port}");
    assert!((l_gl_sg - l_gl_port).abs() < 1e-6, "golsd sg={l_gl_sg} vs port={l_gl_port}");
}

#[test]
fn detect_ignore_dispatch_masks_overlaps_and_preserves_positives() {
    // Trace a private context so parallel tests cannot contribute dispatches.
    let Some((ctx, device)) = crate::tests::alloc_private_dev() else { return };
    let f = small_fixture(device, 8);
    let run = |gt, stal_min_px| {
        let mut tal = default_settings(8).tal;
        tal.stal_min_px = stal_min_px;
        let (asg, mut ops) =
            crate::tests::trace_with(&ctx, || assign(&f.bx, &f.cx, &f.anchors(), &[gt], 8, &tal).unwrap());
        // Traces also include the anchor copy and buffer clears.
        ops.retain(|name| name.starts_with("tal_"));
        (asg.dense.to_vec::<u32>().unwrap(), ops)
    };
    let ignore = ImageGt {
        ignore_boxes: &[[0., 0., 16., 32.], [8., 0., 24., 32.]],
        ignore_labels: &[0, 2],
        ..Default::default()
    };
    let (mask, ops) = run(ignore, 0.);
    assert_eq!(ops, ["tal_ignore", "tal_decode"]);
    let n = f.pts.len();
    for a in 0..n {
        // At x = 4, 12, 20, 28 the regions cover one, both, one and neither class.
        assert_eq!(mask[a], [1, u32::MAX, 3, 0][a % 4]);
        assert_eq!(mask[n + a], if a % 4 == 3 { 0 } else { (-1.0f32).to_bits() });
    }
    let [active] = f.gts();
    let mixed = ImageGt { boxes: active.boxes, labels: active.labels, ..ignore };
    for (stal, count) in [(0., 5), (16., 6)] {
        let (plain, ops) = run(active, stal);
        let (masked, with_ignore) = run(mixed, stal);
        assert_eq!(ops.len(), count);
        assert_eq!(with_ignore[0], "tal_ignore");
        assert_eq!(with_ignore[1..], ops);
        assert!(plain[..n].contains(&2));
        for a in 0..n {
            let expected = if plain[a] == 0 { &mask } else { &plain };
            assert_eq!((masked[a], masked[n + a]), (expected[a], expected[n + a]));
        }
    }
    crate::tests::assert_registered(&ctx);
}

#[test]
fn detect_stal_rescues_sub_stride_boxes_supports_aux_losses_and_validates() {
    let dev = dev!();
    let f = small_fixture(dev, 8);
    // Tiny 4x4 box strictly between stride-8 centers (4, 12, 20, 28) with min_box_size=0.0.
    let tiny_gt = [[6.0f32, 6.0, 10.0, 10.0]];
    let tiny_lbl = [1u32];
    let gts = [ImageGt { boxes: &tiny_gt, labels: &tiny_lbl, ..Default::default() }];
    let anchors = f.anchors();

    let mut cfg = default_settings(8);
    let (loss0, asg0) = detection_loss_with_assignment(&f.bx, &f.cx, &anchors, &gts, &cfg).unwrap();
    assert_eq!(loss0.stats.to_vec::<f32>().unwrap()[4], 0.0, "standard TAL misses 4x4 box between centers");
    assert_eq!(asg0.desc.stal_min_px, 0.0);

    cfg.tal.stal_min_px = 16.0;
    let (b_leaf, c_leaf) = f.leaves();
    let (loss_s, asg_s) = detection_loss_with_assignment(&b_leaf, &c_leaf, &anchors, &gts, &cfg).unwrap();
    let st = loss_s.stats.to_vec::<f32>().unwrap();
    assert!(st[0].is_finite() && st[4] >= 2.0 && st[5] > 0.0, "STAL must rescue >= 2 anchors: {st:?}");
    let grads = loss_s.total.backward().unwrap();
    assert!(grads.get(&b_leaf).unwrap().to_vec::<f32>().unwrap().iter().any(|v| v.abs() > 1e-6));
    assert!(grads.get(&c_leaf).unwrap().to_vec::<f32>().unwrap().iter().all(|v| v.is_finite()));

    let mut rng = folo_core::rng::Rng::seed(808);
    let iou = Tensor::randn([1, 1, f.pts.len()], 0.0, 1.0, &mut rng).to_device(dev).unwrap().requires_grad_();
    let early =
        Tensor::randn([1, 32, f.pts.len()], 0.0, 1.0, &mut rng).to_device(dev).unwrap().requires_grad_();
    let l_iou = iou_quality_loss(&iou, &f.bx, &asg_s, &loss_s.stats, 0.5).unwrap();
    let l_gl = go_lsd_loss(&early, &f.bx, &asg_s, &loss_s.stats, 2.0, 0.5).unwrap();
    assert!(l_iou.item::<f32>().unwrap().is_finite() && l_gl.item::<f32>().unwrap().is_finite());
    assert!(
        l_iou.backward().unwrap().get(&iou).unwrap().to_vec::<f32>().unwrap().iter().any(|v| v.abs() > 1e-6)
    );
    assert!(
        l_gl.backward().unwrap().get(&early).unwrap().to_vec::<f32>().unwrap().iter().any(|v| v.abs() > 1e-6)
    );

    for bad in [-0.5f32, f32::NAN, f32::INFINITY] {
        let mut bad_cfg = cfg;
        bad_cfg.tal.stal_min_px = bad;
        assert!(detection_loss(&f.bx, &f.cx, &anchors, &gts, &bad_cfg).is_err(), "stal={bad}");
    }
    assert!(crate::GpuContext::shared().unwrap().kernels_without_registry().is_empty());
}

/// Bits of a tensor widened to `F32`, so equal vectors mean bit-equal values.
fn bits(t: &Tensor) -> Vec<u32> {
    t.to_dtype(DType::F32).unwrap().to_vec::<f32>().unwrap().iter().map(|v| v.to_bits()).collect()
}

/// `(stats, d box_raw, d cls_raw)` of one loss at upstream gradient 1024 (a `GradScaler` factor).
fn loss_and_grads(
    (bx, cx): (&Tensor, &Tensor),
    (anchors, gts): (&AnchorTable<'_>, &[ImageGt<'_>]),
    cfg: &LossSettings,
    cast: bool,
) -> (Vec<u32>, Vec<u32>, Vec<u32>) {
    weighted_loss_and_grads((bx, cx), (anchors, gts), cfg, cast, None)
}

/// [`loss_and_grads`] with a weight per class.
fn weighted_loss_and_grads(
    (bx, cx): (&Tensor, &Tensor),
    (anchors, gts): (&AnchorTable<'_>, &[ImageGt<'_>]),
    cfg: &LossSettings,
    cast: bool,
    weights: Option<&Tensor>,
) -> (Vec<u32>, Vec<u32>, Vec<u32>) {
    let (b_leaf, c_leaf) = (bx.detach().requires_grad_(), cx.detach().requires_grad_());
    let input = |t: &Tensor| if cast { t.to_dtype(DType::F32).unwrap() } else { t.clone() };
    let (bx_in, cx_in) = (input(&b_leaf), input(&c_leaf));
    let loss = detection_loss_weighted(&bx_in, &cx_in, anchors, gts, cfg, weights).unwrap().0;
    let grads = loss.total.mul_scalar(1024.0).unwrap().backward().unwrap();
    let (gb, gc) = (grads.get(&b_leaf).unwrap(), grads.get(&c_leaf).unwrap());
    assert_eq!((gb.dtype(), gc.dtype()), (bx.dtype(), cx.dtype()));
    (bits(&loss.stats), bits(gb), bits(gc))
}

/// Every classification kernel variant, spread over the box, DFL, and assigner modes. DX12 runs without STAL, whose
/// kernels its shader compiler rejects (docs/GPU.md, known limitations).
fn loss_modes(dev: Device, reg_max: usize) -> Vec<LossSettings> {
    let base = default_settings(reg_max);
    let stal_min_px = if context_for(dev).unwrap().summary().backend == "Dx12" { 0.0 } else { 32.0 };
    let stal = TalSettings { stal_min_px, eps_free: true, ..base.tal };
    let (vfl, qfl) = (ClsLossKind::Vfl, ClsLossKind::Qfl);
    vec![
        base,
        LossSettings { mal_gamma: 1.5, dfl_ot_weight: 0.25, tal: stal, ..base },
        LossSettings { cls_loss: vfl, box_loss: BoxLossKind::Rpiou, ..base },
        LossSettings { cls_loss: vfl, vfl_gamma: 0.0, dfl_crps_weight: 0.5, ..base },
        LossSettings { cls_loss: qfl, box_loss: BoxLossKind::Saeiou, nwd_weight: 0.5, ..base },
        LossSettings { cls_loss: qfl, qfl_beta: 2.5, rpiou_kappa: 1e7, box_loss: BoxLossKind::Rpiou, ..base },
        LossSettings {
            cls_loss: qfl,
            qfl_beta: 0.0,
            tal: TalSettings { topk2: Some(1), ..base.tal },
            ..base
        },
    ]
}

/// F16 heads against F32 casts made before the loss, in every loss mode, with `tag` naming the device.
fn check_f16_heads(dev: Device, tag: &str) {
    let f = small_fixture(dev, 8);
    let gts = f.gts();
    // 16 anchors take four per thread; the first 15 take the scalar kernels.
    for a in [16usize, 15] {
        let anchors = AnchorTable { points: &f.pts[..a], strides: &f.strides[..a] };
        let head = |t: &Tensor, dt| t.narrow(2, 0, a).unwrap().contiguous().unwrap().to_dtype(dt).unwrap();
        for (i, cfg) in loss_modes(dev, 8).iter().enumerate() {
            for (box_dt, cls_dt) in [(DType::F16, DType::F16), (DType::F32, DType::F16)] {
                let (bx, cx) = (head(&f.bx, box_dt), head(&f.cx, cls_dt));
                let native = loss_and_grads((&bx, &cx), (&anchors, &gts), cfg, false);
                let cast = loss_and_grads((&bx, &cx), (&anchors, &gts), cfg, true);
                assert!(native == cast, "{tag}: A={a}, mode {i}, {box_dt:?}/{cls_dt:?}");
                assert!(native.1.iter().chain(&native.2).any(|&v| v << 1 != 0), "{tag}: zero gradient");
            }
        }
    }
}

#[test]
fn detect_f16_heads_match_an_f32_cast_bit_for_bit() {
    let dev = dev!();
    if folo_core::backend::computes_f16(dev) {
        check_f16_heads(dev, "native f16");
    }
}

#[test]
fn detect_f16_heads_without_shader_f16_match_an_f32_cast() {
    let Some((ctx, dev)) = crate::tests::alloc_private_no_f16_dev() else { return };
    check_f16_heads(dev, "without shader-f16");
    crate::tests::assert_registered(&ctx);
}

/// Bit for bit on Vulkan. Elsewhere to a relative `1e-5`, because a driver may round the two widths differently.
#[test]
fn detect_lanes_match_scalar_kernels_bit_for_bit() {
    let dev = dev!();
    let exact = context_for(dev).unwrap().summary().backend == "Vulkan";
    let same = |a: &[u32], b: &[u32]| {
        let peak = b.iter().fold(0.0f32, |m, &v| m.max(f32::from_bits(v).abs()));
        let close = |x: u32, y: u32| (f32::from_bits(x) - f32::from_bits(y)).abs() <= 1e-5 * peak;
        a.len() == b.len() && a.iter().zip(b).all(|(&x, &y)| x == y || (!exact && close(x, y)))
    };
    let f = small_fixture(dev, 8);
    let gts = f.gts();
    // A far anchor changes no assignment and turns A = 16 into 17, which only the scalar kernels take.
    let (mut pts, mut strides) = (f.pts.clone(), f.strides.clone());
    pts.push([500.5, 500.5]);
    strides.push(8.0);
    let odd = AnchorTable { points: &pts, strides: &strides };
    let widen = |t: &Tensor| Tensor::cat(&[t.clone(), t.narrow(2, 0, 1).unwrap()], 2).unwrap();
    let (bx, cx) = (widen(&f.bx), widen(&f.cx));
    let first16 = |v: &[u32]| -> Vec<u32> { v.chunks(17).flat_map(|row| row[..16].to_vec()).collect() };
    for (i, cfg) in loss_modes(dev, 8).iter().enumerate() {
        let four = loss_and_grads((&f.bx, &f.cx), (&f.anchors(), &gts), cfg, false);
        let one = loss_and_grads((&bx, &cx), (&odd, &gts), cfg, false);
        assert!(same(&four.1, &first16(&one.1)), "mode {i}: d box_raw");
        assert!(same(&four.2, &first16(&one.2)), "mode {i}: d cls_raw");
    }
}

/// Two images, two class groups (8 + 3), and two anchor chunks (1024 + 1 or + 4), against the f64 reference.
#[test]
fn detect_classification_tiles_match_the_reference_across_every_boundary() {
    let dev = dev!();
    let (b, nc, reg_max) = (2usize, 11usize, 4usize);
    let base = default_settings(reg_max);
    let modes = [
        LossSettings { mal_gamma: 1.5, ..base },
        LossSettings { cls_loss: ClsLossKind::Vfl, ..base },
        LossSettings { cls_loss: ClsLossKind::Qfl, ..base },
    ];
    // Rows of 40 anchors at stride 8, so anchor 1024 sits at (196, 204). Each image has one box centred near an
    // anchor, and two ignore regions of different classes that overlap, where every class is ignored.
    let points: Vec<_> = (0..1028).map(|i| [(i % 40) as f32 + 0.5, (i / 40) as f32 + 0.5]).collect();
    let (boxes, labels) = ([[[30.0f32, 30.0, 59.0, 57.0]], [[182.0, 190.0, 209.0, 219.0]]], [[2u32], [9]]);
    let ignore = [[100.0f32, 40.0, 180.0, 90.0], [140.0, 60.0, 330.0, 90.0], [214.0, 196.0, 330.0, 212.0]];
    let gts = [0, 1].map(|i| ImageGt {
        boxes: &boxes[i],
        labels: &labels[i],
        ignore_boxes: &ignore,
        ignore_labels: &[1, 9, 10],
        ..Default::default()
    });
    let dtypes: &[DType] =
        if folo_core::backend::computes_f16(dev) { &[DType::F32, DType::F16] } else { &[DType::F32] };
    let mut rng = folo_core::rng::Rng::seed(4242);
    // 1025 anchors leave one for the second chunk's scalar threads, 1028 one group of four.
    for (a, &dt) in [1025usize, 1028].into_iter().flat_map(|a| dtypes.iter().map(move |dt| (a, dt))) {
        let anchors = AnchorTable { points: &points[..a], strides: &vec![8.0; a] };
        let bx = Tensor::zeros_with([b, 4 * reg_max, a], dt, dev).unwrap();
        let cx = Tensor::rand_uniform([b, nc, a], -4.0, 3.0, &mut rng).to_device(dev).unwrap();
        let cx = cx.to_dtype(dt).unwrap().detach().requires_grad_();
        let logits = cx.to_dtype(DType::F32).unwrap().to_vec::<f32>().unwrap();
        for (m, cfg) in modes.iter().enumerate() {
            let (loss, asg) = detection_loss_with_assignment(&bx, &cx, &anchors, &gts, cfg).unwrap();
            let (st, dense) = (loss.stats.to_vec::<f32>().unwrap(), asg.dense.to_vec::<u32>().unwrap());
            let target = |i: usize| (dense[i], f32::from_bits(dense[b * a + i]));
            assert!(target(a + 1024).0 == 10 && target(a + 1024).1 > 0.0, "positive past the first chunk");
            assert!(a == 1025 || (target(a + 1027).0 == 11 && target(a + 1027).1 < 0.0), "ignored class");
            assert!((0..b).all(|i| dense[i * a..][..a].contains(&u32::MAX)), "fully ignored anchors");

            let grads = loss.total.backward().unwrap();
            let got = grads.get(&cx).unwrap().to_dtype(DType::F32).unwrap().to_vec::<f32>().unwrap();
            let (rel, mut sum) = (if dt == DType::F16 { 6e-4 } else { 1e-4 }, 0.0f64);
            for (i, (&x, &g)) in logits.iter().zip(&got).enumerate() {
                let (cell, c) = (i / (nc * a) * a + i % a, (i / a % nc) as u32);
                let (label, val) = target(cell);
                let own = label == c + 1;
                let (elem, gx) = if label == u32::MAX || (own && val < 0.0) {
                    (0.0, 0.0)
                } else {
                    cls_ref(cfg, f64::from(x), if own { f64::from(val) } else { 0.0 })
                };
                sum += elem;
                let want = (f64::from(st[9]) * gx) as f32;
                assert!(
                    (g - want).abs() <= 1e-6 + rel * want.abs(),
                    "{dt:?} A={a} mode {m} [{i}]: {g} vs {want}"
                );
            }
            let want = (sum / f64::from(st[7]) * f64::from(cfg.gains[1])) as f32;
            assert!((st[2] - want).abs() <= 1e-4 * want, "{dt:?} A={a} mode {m}: {} vs {want}", st[2]);
        }
        // The last logit of the last partial tile still reaches the overflow flag.
        let mut poisoned = logits;
        *poisoned.last_mut().unwrap() = f32::NAN;
        let cx =
            Tensor::from_vec(poisoned, [b, nc, a]).unwrap().to_device(dev).unwrap().to_dtype(dt).unwrap();
        let st = detection_loss(&bx, &cx, &anchors, &gts, &modes[0]).unwrap().stats.to_vec::<f32>().unwrap();
        assert!(st[6] == 1.0 && st[0].is_nan(), "{dt:?} A={a}: {st:?}");
    }
}

#[test]
fn detect_non_finite_logits_reach_the_flag_in_every_variant() {
    let dev = dev!();
    let f = small_fixture(dev, 8);
    let gts = f.gts();
    let dtypes: &[DType] =
        if folo_core::backend::computes_f16(dev) { &[DType::F32, DType::F16] } else { &[DType::F32] };
    for (a, &dt) in [16usize, 13].into_iter().flat_map(|a| dtypes.iter().map(move |dt| (a, dt))) {
        let anchors = AnchorTable { points: &f.pts[..a], strides: &f.strides[..a] };
        let head = |t: &Tensor| t.narrow(2, 0, a).unwrap().contiguous().unwrap();
        for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            for in_box in [true, false] {
                let poison = |t: &Tensor, on: bool| {
                    let mut v = t.to_vec::<f32>().unwrap();
                    if on {
                        *v.last_mut().unwrap() = bad;
                    }
                    Tensor::from_vec(v, t.dims()).unwrap().to_device(dev).unwrap().to_dtype(dt).unwrap()
                };
                let (bx, cx) = (poison(&head(&f.bx), in_box), poison(&head(&f.cx), !in_box));
                for cfg in loss_modes(dev, 8) {
                    let st = detection_loss(&bx, &cx, &anchors, &gts, &cfg).unwrap().stats;
                    let st = st.to_vec::<f32>().unwrap();
                    assert!(st[6] == 1.0 && st[0].is_nan(), "{dt:?} A={a} {bad} in_box={in_box}: {st:?}");
                }
            }
        }
    }
}

#[test]
fn detect_heads_of_one_step_share_a_target_upload() {
    let Some((ctx, dev)) = crate::tests::alloc_private_dev() else { return };
    let f = small_fixture(dev, 8);
    let cfg = default_settings(8);
    let ignore = [[0.0f32, 0.0, 16.0, 32.0]];
    let run = |boxes: &[[f32; 4]], ignore: &[[f32; 4]], weights: Option<&[f32]>| {
        let labels = vec![1u32; boxes.len()];
        let ignore_labels = vec![0u32; ignore.len()];
        let gt =
            ImageGt { boxes, labels: &labels, weights, ignore_boxes: ignore, ignore_labels: &ignore_labels };
        let before = ctx.work_stats().submissions;
        let (loss, asg) = detection_loss_with_assignment(&f.bx, &f.cx, &f.anchors(), &[gt], &cfg).unwrap();
        let uploads = ctx.work_stats().submissions - before;
        ctx.flush();
        (uploads, bits(&loss.stats), asg.meta.to_vec::<u32>().unwrap())
    };
    // Leave work in the open batch, so an upload has something to flush.
    let run = |boxes: &[[f32; 4]], ignore: &[[f32; 4]], weights| {
        let _open = f.bx.add_scalar(1.0).unwrap();
        run(boxes, ignore, weights)
    };
    let first = run(&f.gt_boxes, &[], None);
    assert!(first.0 > 0, "new targets are uploaded");
    assert_eq!(run(&f.gt_boxes, &[], None), (0, first.1.clone(), first.2.clone()));
    // Any difference in boxes, ignore regions, or weights is a different batch.
    let moved = run(&[[4.0, 4.0, 28.0, 27.0]], &[], None);
    assert!(moved.0 > 0 && moved.2 != first.2);
    assert!(run(&f.gt_boxes, &ignore, None).0 > 0);
    assert!(run(&f.gt_boxes, &[], Some(&[0.5])).0 > 0);
    // Evicted by now, and packed again to the same values.
    let again = run(&f.gt_boxes, &[], None);
    assert!(again.0 > 0);
    assert_eq!((again.1, again.2), (first.1, first.2));

    // A captured plan would replay stale targets, so a cached batch must refuse capture like an uploaded one.
    let guard = ctx.record_begin().unwrap();
    assign(&f.bx, &f.cx, &f.anchors(), &f.gts(), 8, &cfg.tal).unwrap();
    let err = ctx.build_plan(guard.finish(), &[], &[], &[]).err().unwrap();
    assert!(err.contains("upload"), "{err}");
    crate::tests::assert_registered(&ctx);
}

/// Weights scale the classification loss and its gradient by class and change nothing else, in every kernel variant.
#[test]
fn class_weights_scale_each_class_of_the_loss_and_its_gradient() {
    let dev = dev!();
    let f = small_fixture(dev, 8);
    let gts = f.gts();
    let on_dev = |w: [f32; 3]| Tensor::from_slice(&w, [3]).unwrap().to_device(dev).unwrap();
    let (w, ones) = ([0.25f32, 3.0, 0.0], on_dev([1.0; 3]));
    let weights = on_dev(w);
    let float = |v: &[u32]| -> Vec<f64> { v.iter().map(|&b| f32::from_bits(b) as f64).collect() };
    let near = |got: f64, want: f64| (got - want).abs() <= 1e-5 + 1e-4 * want.abs();
    let mut modes = loss_modes(dev, 8);
    modes.push(LossSettings { mal_gamma: 1.5, ..default_settings(8) });
    // 16 anchors take four per thread; the first 15 take the scalar kernels.
    for a in [16usize, 15] {
        let anchors = AnchorTable { points: &f.pts[..a], strides: &f.strides[..a] };
        let head = |t: &Tensor| t.narrow(2, 0, a).unwrap().contiguous().unwrap();
        let (bx, cx) = (head(&f.bx), head(&f.cx));
        let x = cx.to_vec::<f32>().unwrap();
        for (i, cfg) in modes.iter().enumerate() {
            let run = |w| weighted_loss_and_grads((&bx, &cx), (&anchors, &gts), cfg, false, w);
            let (plain, weighted) = (run(None), run(Some(&weights)));
            assert!(plain == run(Some(&ones)), "A={a}, mode {i}: weights of 1 change the loss");
            assert_eq!(plain.1, weighted.1, "A={a}, mode {i}: the box gradient depends on the weights");

            let asg = assign(&bx, &cx, &anchors, &gts, 8, &cfg.tal).unwrap();
            let dense = asg.dense.to_vec::<u32>().unwrap();
            assert!(dense[..a].contains(&2), "A={a}, mode {i}: no positive");
            let (stats, grad) = (float(&weighted.0), float(&weighted.2));
            let mut sum = 0.0;
            for c in 0..3 {
                for n in 0..a {
                    let own = dense[n] == c as u32 + 1;
                    let t = if own { f32::from_bits(dense[a + n]) as f64 } else { 0.0 };
                    let (elem, gx) = cls_ref(cfg, x[c * a + n] as f64, t);
                    sum += w[c] as f64 * elem;
                    let want = 1024.0 * stats[9] * w[c] as f64 * gx;
                    let got = grad[c * a + n];
                    assert!(
                        near(got / 1024.0, want / 1024.0),
                        "A={a}, mode {i}, [{c}, {n}]: {got} vs {want}"
                    );
                }
            }
            let want = cfg.gains[1] as f64 * sum / stats[7];
            assert!(near(stats[2], want), "A={a}, mode {i}: {} vs {want}", stats[2]);
            for k in [1, 3, 4, 5, 7] {
                assert_eq!(plain.0[k], weighted.0[k], "A={a}, mode {i}: stats[{k}]");
            }
        }
    }
}

#[test]
fn class_weights_keep_f16_heads_exact_and_refuse_a_wrong_tensor() {
    let dev = dev!();
    let f = small_fixture(dev, 8);
    let (anchors, gts, cfg) = (f.anchors(), f.gts(), default_settings(8));
    let cpu = Tensor::from_slice(&[0.5f32, 2.0, 1.25], [3]).unwrap();
    let weights = cpu.to_device(dev).unwrap();
    if folo_core::backend::computes_f16(dev) {
        let half = |t: &Tensor| t.to_dtype(DType::F16).unwrap();
        let (bx, cx) = (half(&f.bx), half(&f.cx));
        let run = |cast| weighted_loss_and_grads((&bx, &cx), (&anchors, &gts), &cfg, cast, Some(&weights));
        assert!(run(false) == run(true));
    }
    let check = |w: &Tensor| detection_loss_weighted(&f.bx, &f.cx, &anchors, &gts, &cfg, Some(w)).err();
    assert!(check(&weights).is_none());
    assert!(matches!(check(&cpu), Some(Error::DeviceMismatch { .. })));
    let short = weights.narrow(0, 0, 2).unwrap();
    let err = check(&short).unwrap().to_string();
    assert!(err.contains("one per class"), "{err}");

    // The gradient needs the weights of the forward pass.
    let leaf = f.cx.detach().requires_grad_();
    let (loss, _) = detection_loss_weighted(&f.bx, &leaf, &anchors, &gts, &cfg, Some(&weights)).unwrap();
    folo_core::with_no_grad(|| weights.mul_scalar_assign(2.0)).unwrap();
    assert!(matches!(loss.total.backward(), Err(Error::ModifiedInPlace { .. })));
}
