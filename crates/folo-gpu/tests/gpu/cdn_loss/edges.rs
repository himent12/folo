//! Finite-difference, edge-case, `GradScaler`, `ModifiedInPlace`, `PoisonGuard`, determinism,
//! `ForwardPlans`, dispatch-collapse, and tape-VRAM tests for fused CDN loss kernels.

use std::collections::HashSet;

use folo_core::rng::Rng;
use folo_core::{DType, Error as CoreError, Tensor, with_no_grad};
use folo_gpu::detect::ClsLossKind;
use folo_gpu::{
    CdnBoxLossConfig, CdnClsLossConfig, set_storage_preflight_cap, try_sparse_cdn_box_loss,
    try_sparse_cdn_cls_loss, try_sparse_cdn_decode,
};

use super::super::{
    PoisonGuard, TEST_LOCK, assert_modified_in_place, assert_nan_pattern_matches, assert_ops,
    assert_registered, assert_slice_close, check_nan_grads, check_replay, dev_unif, f32_bits, f32s,
    gpu_finite_diff_sampled, gpu_vec, leaf, measure_vram_delta, op_names, private_dev_with_buffers, to_dev,
    trace_ops, zeros_on,
};
use super::{box_loss_ref, cls_loss_ref, make_synth_cdn, pack_on_gpu};

struct PreflightCapGuard(Option<u64>);
impl PreflightCapGuard {
    fn set(cap: u64) -> Self {
        Self(set_storage_preflight_cap(Some(cap)))
    }
}
impl Drop for PreflightCapGuard {
    fn drop(&mut self) {
        set_storage_preflight_cap(self.0);
    }
}

/// CIoU aspect penalty `v` and its detached weight `alpha` for one decoded box, in `f64`.
fn aspect_terms(pd: &[f32], gt: &[f32], iou: f64) -> (f64, f64) {
    let aspect = |b: &[f32]| {
        let (w, h) = (f64::from(b[2]) - f64::from(b[0]), f64::from(b[3]) - f64::from(b[1]));
        let u = (w - h) / (w + h);
        u / (1.0 + 0.28125 * u * u)
    };
    let v = 4.0 / std::f64::consts::PI.powi(2) * (aspect(gt) - aspect(pd)).powi(2);
    (v, v / (v - iou + 1.0))
}

/// Finite differences of the fused box loss that cannot pass on small gradients or detached drift.
///
/// The backward treats the CIoU weight `alpha` and the IoU target `iou_det` as constants, but the forward
/// recomputes both at every perturbed point, so its plain difference is not the gradient. Each evaluation
/// here swaps the recomputed terms for their unperturbed values. Only the two bins per side that move the
/// decoded distance most are perturbed (picked from the inputs, not from the gradient under test), on
/// positive queries, and the comparison is relative.
fn fd_box_loss_frozen(
    [box_base, d_box, d_iou, anchors, gt]: [&Tensor; 5],
    cfg: CdnBoxLossConfig,
    pd_weight: Option<&Tensor>,
    label: &str,
) {
    let (n, r) = (gt.dims()[0], cfg.reg_max);
    let (anc, gt_v, bb, di) = (f32s(anchors), f32s(gt), f32s(box_base), f32s(d_iou));
    let (db, w) = (f32s(d_box), pd_weight.map(f32s));
    let pos_w = &anc[3 * n..];
    // Loss with `alpha` and `iou_det` held at `frozen` (`None` returns them for the base point).
    let eval = |db_t: &Tensor, di_t: &Tensor, frozen: Option<&[(f64, f64)]>| -> (f64, Vec<(f64, f64)>) {
        let o = try_sparse_cdn_box_loss(box_base, db_t, Some(di_t), anchors, gt, cfg).unwrap().unwrap();
        let (pd, iou, z) = (f32s(&o.pd_boxes), f32s(&o.iou_det), f32s(di_t));
        let mut loss = f64::from(f32s(&o.loss)[0]);
        let mut detached = Vec::with_capacity(n);
        for q in 0..n {
            let iou_q = f64::from(iou[q]);
            let (v, alpha) = aspect_terms(&pd[q * 4..q * 4 + 4], &gt_v[q * 4..q * 4 + 4], iou_q);
            if let Some(f) = frozen {
                let (alpha0, iou0) = f[q];
                let (bs, is) = (f64::from(cfg.box_scale), f64::from(cfg.iou_scale));
                loss +=
                    f64::from(pos_w[q]) * (bs * v * (alpha0 - alpha) + is * f64::from(z[q]) * (iou_q - iou0));
            }
            detached.push((alpha, iou_q));
        }
        if let Some(w) = &w {
            loss += pd.iter().zip(w).map(|(&b, &w)| f64::from(b) * f64::from(w)).sum::<f64>();
        }
        (loss, detached)
    };

    let (db_l, di_l) = (d_box.detach().requires_grad_(), d_iou.detach().requires_grad_());
    let o = try_sparse_cdn_box_loss(box_base, &db_l, Some(&di_l), anchors, gt, cfg).unwrap().unwrap();
    let obj = match pd_weight {
        Some(w) => o.loss.add(&o.pd_boxes.mul(w).unwrap().sum_all().unwrap()).unwrap(),
        None => o.loss,
    };
    let g = obj.backward().unwrap();
    let (g_box, g_iou) = (f32s(g.get(&db_l).unwrap()), f32s(g.get(&di_l).unwrap()));
    let (_, frozen) = eval(d_box, d_iou, None);

    let h = 1e-2f32;
    let central = |base: &[f32], like: &Tensor, j: usize, run: &dyn Fn(&Tensor) -> f64| -> f64 {
        let at = |x: f32| {
            let mut v = base.to_vec();
            v[j] = x;
            run(&Tensor::from_vec(v, like.dims()).unwrap().to_device(like.device()).unwrap())
        };
        let (hi, lo) = (base[j] + h, base[j] - h);
        (at(hi) - at(lo)) / (f64::from(hi) - f64::from(lo))
    };
    let (mut checked, mut strongest) = (0usize, 0.0f64);
    for q in (0..n).filter(|&q| pos_w[q] > 0.0) {
        for side in 0..4 {
            let row = (q * 4 + side) * r;
            let e: Vec<f64> = (0..r).map(|k| f64::from(bb[row + k] + db[row + k]).exp()).collect();
            let z: f64 = e.iter().sum();
            let dist = e.iter().enumerate().map(|(k, e)| e * k as f64).sum::<f64>() / z;
            let pull = |k: usize| (e[k] / z * (k as f64 - dist)).abs();
            let mut bins: Vec<usize> = (0..r).collect();
            bins.sort_by(|&a, &b| pull(b).total_cmp(&pull(a)));
            for &k in &bins[..2] {
                let j = row + k;
                let num = central(&db, d_box, j, &|t| eval(t, d_iou, Some(&frozen)).0);
                let ana = f64::from(g_box[j]);
                assert!(
                    (ana - num).abs() <= 1e-2 * num.abs() + 1e-4,
                    "{label} d_box q={q} side={side} bin={k}: analytical {ana} vs numerical {num}"
                );
                checked += usize::from(num.abs() > 5e-3);
                strongest = strongest.max(num.abs());
            }
        }
        let num = central(&di, d_iou, q, &|t| eval(d_box, t, Some(&frozen)).0);
        let ana = f64::from(g_iou[q]);
        assert!((ana - num).abs() <= 1e-2 * num.abs() + 1e-4, "{label} d_iou q={q}: {ana} vs {num}");
    }
    let total = 8 * pos_w.iter().filter(|&&w| w > 0.0).count();
    assert!(
        checked * 4 >= total * 3 && strongest > 2e-2,
        "{label}: only {checked}/{total} bins had a meaningful gradient (largest {strongest})"
    );
}

#[test]
fn cdn_loss_fd_edges_gradscaler_poison_determinism_and_dispatch() {
    let _poison = PoisonGuard::enable();
    let Some((dev, ctx)) = private_dev_with_buffers(8) else { return };
    let mut rng = Rng::seed(2120);

    // 1. GPU finite-difference checks:
    //    (a) Box + IoU + iterative pd_boxes on positive queries with detached terms held fixed.
    {
        let (b, n_dn, reg_max) = (2usize, 8usize, 8usize);
        let n = b * n_dn;
        let s = make_synth_cdn(b, n_dn, reg_max, 4, &mut rng);
        let bb_g = to_dev(&s.box_base, dev, DType::F32).detach();
        let anc_g = to_dev(&s.anchors_and_weight, dev, DType::F32).detach();
        let db_g = to_dev(&s.d_box, dev, DType::F32).detach();
        let di_g = to_dev(&s.d_iou, dev, DType::F32).detach();
        // GT boxes offset from the decoded ones by a fixed fraction of their size, so no max/min/relu
        // kink is within reach of a perturbation: enclosing, enclosed, two shifted, disjoint, and one
        // about ten times wider than tall, where the CIoU aspect term carries weight.
        let pd =
            f32s(&try_sparse_cdn_decode(&bb_g.add(&db_g).unwrap(), &anc_g, reg_max, 1).unwrap().unwrap());
        let offsets = [
            [-0.3f32, -0.2, 0.25, 0.6],
            [0.2, 0.15, -0.25, -0.1],
            [0.25, -0.2, 0.3, -0.35],
            [-0.25, 0.3, -0.3, 0.3],
            [1.4, 0.2, 1.9, 0.4],
            [-1.0, 0.35, 1.0, -0.35],
        ];
        let mut positives = 0usize;
        let mut gt_v = Vec::with_capacity(n * 4);
        for (q, bx) in pd.chunks(4).enumerate() {
            let (w, h) = (bx[2] - bx[0], bx[3] - bx[1]);
            let f = offsets[positives % offsets.len()];
            positives += usize::from(f32s(&s.pos_weight)[q] > 0.0);
            gt_v.extend([bx[0] + f[0] * w, bx[1] + f[1] * h, bx[2] + f[2] * w, bx[3] + f[3] * h]);
        }
        assert!(positives >= offsets.len(), "every offset pattern needs a positive query");
        let gt_g = gpu_vec(gt_v, [n, 4], dev, DType::F32);
        let pd_w = dev_unif([n, 4], -0.2, 0.2, dev, DType::F32, &mut rng);
        let inputs = [&bb_g, &db_g, &di_g, &anc_g, &gt_g];
        let cfg = CdnBoxLossConfig {
            reg_max,
            dfl_margin: 1,
            img_h: 320.0,
            img_w: 320.0,
            box_scale: 1.0,
            iou_scale: 1.0,
            need_boxes_grad: false,
        };
        fd_box_loss_frozen(inputs, cfg, None, "cdn box ciou+l1+iou fd");
        // `box_scale == 0` leaves only `sparse_cdn_decode_bwd` behind the `d_box` gradient.
        let iter = CdnBoxLossConfig { box_scale: 0.0, need_boxes_grad: true, ..cfg };
        fd_box_loss_frozen(inputs, iter, Some(&pd_w), "cdn iterative decode fd");

        // (b) Cls loss FD across ALL 4 modes (BCE, MAL 1.5, VFL, QFL 1.5).
        let cb_g = to_dev(&s.cls_base, dev, DType::F32).detach();
        let oh_g = to_dev(&s.pos_onehot, dev, DType::F32).detach();
        let pw_g = to_dev(&s.pos_weight, dev, DType::F32).detach();
        let am_g = to_dev(&s.active_mask, dev, DType::F32).detach();
        let iou_g = to_dev(&s.iou_det, dev, DType::F32).detach();
        for (tag, cfg_c) in [
            (
                "cdn_cls bce fd",
                CdnClsLossConfig {
                    cls_loss: ClsLossKind::Bce,
                    mal_gamma: 0.0,
                    vfl_alpha: 0.75,
                    vfl_gamma: 2.0,
                    qfl_beta: 2.0,
                    cls_scale: 1.0,
                },
            ),
            (
                "cdn_cls mal fd",
                CdnClsLossConfig {
                    cls_loss: ClsLossKind::Bce,
                    mal_gamma: 1.5,
                    vfl_alpha: 0.75,
                    vfl_gamma: 2.0,
                    qfl_beta: 2.0,
                    cls_scale: 1.0,
                },
            ),
            (
                "cdn_cls vfl fd",
                CdnClsLossConfig {
                    cls_loss: ClsLossKind::Vfl,
                    mal_gamma: 0.0,
                    vfl_alpha: 0.75,
                    vfl_gamma: 2.0,
                    qfl_beta: 2.0,
                    cls_scale: 1.0,
                },
            ),
            (
                "cdn_cls qfl fd",
                CdnClsLossConfig {
                    cls_loss: ClsLossKind::Qfl,
                    mal_gamma: 0.0,
                    vfl_alpha: 0.75,
                    vfl_gamma: 2.0,
                    qfl_beta: 1.5,
                    cls_scale: 1.0,
                },
            ),
        ] {
            let dc_g = leaf(&s.d_cls, dev, DType::F32);
            gpu_finite_diff_sampled(
                &[dc_g],
                |xs| {
                    try_sparse_cdn_cls_loss(&cb_g, &xs[0], &oh_g, &pw_g, &am_g, &iou_g, cfg_c)
                        .unwrap()
                        .unwrap()
                },
                Some(24),
                1e-2,
                tag,
            );
        }
    }

    // 2. Partial grads, iou_scale==0 non-leakage, GradScaler (65536x + F16 upstream),
    //    DeviceMismatch, InvalidArgument, ModifiedInPlace, NaN propagation, zero-dim N=0 & nc=0
    //    under PoisonGuard, and storage preflight cap fallback.
    {
        let s = make_synth_cdn(2, 13, 8, 5, &mut rng);
        let (packed, bb_g, anc_g, gt_g, cb_g, oh_g, pw_g, am_g) = pack_on_gpu(&s, dev);
        let iou_g = to_dev(&s.iou_det, dev, DType::F32).detach();
        let cfg_b = CdnBoxLossConfig {
            reg_max: 8,
            dfl_margin: 1,
            img_h: 320.0,
            img_w: 320.0,
            box_scale: 0.8,
            iou_scale: 0.4,
            need_boxes_grad: false,
        };
        let cfg_c = CdnClsLossConfig {
            cls_loss: ClsLossKind::Vfl,
            mal_gamma: 0.0,
            vfl_alpha: 0.75,
            vfl_gamma: 2.0,
            qfl_beta: 2.0,
            cls_scale: 0.5,
        };

        // Reference gradients.
        let db_r = s.d_box.detach().requires_grad_();
        let di_r = s.d_iou.detach().requires_grad_();
        let dc_r = s.d_cls.detach().requires_grad_();
        let (lb_r, _, _) =
            box_loss_ref(&s.box_base, &db_r, Some(&di_r), &s.anchors_and_weight, &s.gt_boxes, cfg_b);
        let gr_b = lb_r.backward().unwrap();
        let lc_r =
            cls_loss_ref(&s.cls_base, &dc_r, &s.pos_onehot, &s.pos_weight, &s.active_mask, &s.iou_det, cfg_c);
        let gr_c = lc_r.backward().unwrap();

        // Partial requires_grad subsets on box+iou.
        for &(rb, ri) in &[(true, false), (false, true), (true, true), (false, false)] {
            let db_g =
                if rb { leaf(&s.d_box, dev, DType::F32) } else { to_dev(&s.d_box, dev, DType::F32).detach() };
            let di_g =
                if ri { leaf(&s.d_iou, dev, DType::F32) } else { to_dev(&s.d_iou, dev, DType::F32).detach() };
            let o =
                try_sparse_cdn_box_loss(&bb_g, &db_g, Some(&di_g), &anc_g, &gt_g, cfg_b).unwrap().unwrap();
            if !(rb || ri) {
                assert!(!o.loss.requires_grad());
                continue;
            }
            let g = o.loss.backward().unwrap();
            assert_eq!((g.get(&db_g).is_some(), g.get(&di_g).is_some()), (rb, ri));
            if rb {
                assert_slice_close(
                    &f32s(g.get(&db_g).unwrap()),
                    &f32s(gr_b.get(&db_r).unwrap()),
                    5e-4,
                    5e-4,
                    "part db",
                );
            }
            if ri {
                assert_slice_close(
                    &f32s(g.get(&di_g).unwrap()),
                    &f32s(gr_b.get(&di_r).unwrap()),
                    2e-4,
                    2e-4,
                    "part di",
                );
            }
        }

        // d_iou = Some with iou_scale == 0.0 must NOT leak gradients into d_iou.
        {
            let db_0 = leaf(&s.d_box, dev, DType::F32);
            let di_0 = leaf(&s.d_iou, dev, DType::F32);
            let o = try_sparse_cdn_box_loss(
                &bb_g,
                &db_0,
                Some(&di_0),
                &anc_g,
                &gt_g,
                CdnBoxLossConfig { iou_scale: 0.0, ..cfg_b },
            )
            .unwrap()
            .unwrap();
            let g = o.loss.backward().unwrap();
            assert!(g.get(&db_0).is_some());
            assert!(g.get(&di_0).is_none(), "iou_scale == 0 must not produce d_iou grad");
        }

        // GradScaler 65536x scaling (plus F16 scalar upstream when shader_f16 is available).
        let scale = 65536.0f32;
        let db_g = leaf(&s.d_box, dev, DType::F32);
        let di_g = leaf(&s.d_iou, dev, DType::F32);
        let dc_g = leaf(&s.d_cls, dev, DType::F32);
        let ob = try_sparse_cdn_box_loss(&bb_g, &db_g, Some(&di_g), &anc_g, &gt_g, cfg_b).unwrap().unwrap();
        let lc = try_sparse_cdn_cls_loss(&cb_g, &dc_g, &oh_g, &pw_g, &am_g, &iou_g, cfg_c).unwrap().unwrap();
        let up = Tensor::from_slice(&[scale], &[] as &[usize]).unwrap().to_device(dev).unwrap();
        let gb_s = ob.loss.backward_with(&up).unwrap();
        let gc_s = lc.backward_with(&up).unwrap();
        assert_slice_close(
            &f32s(&gb_s.get(&db_g).unwrap().mul_scalar(1.0 / scale).unwrap()),
            &f32s(gr_b.get(&db_r).unwrap()),
            5e-4,
            5e-4,
            "gs db",
        );
        assert_slice_close(
            &f32s(&gb_s.get(&di_g).unwrap().mul_scalar(1.0 / scale).unwrap()),
            &f32s(gr_b.get(&di_r).unwrap()),
            2e-4,
            2e-4,
            "gs di",
        );
        assert_slice_close(
            &f32s(&gc_s.get(&dc_g).unwrap().mul_scalar(1.0 / scale).unwrap()),
            &f32s(gr_c.get(&dc_r).unwrap()),
            2e-4,
            2e-4,
            "gs dc",
        );
        if ctx.caps().shader_f16 {
            let up16 = Tensor::from_slice(&[2.5f32], &[] as &[usize])
                .unwrap()
                .to_device(dev)
                .unwrap()
                .to_dtype(DType::F16)
                .unwrap();
            let gb_16 = ob.loss.backward_with(&up16).unwrap();
            let gc_16 = lc.backward_with(&up16).unwrap();
            assert_slice_close(
                &f32s(&gb_16.get(&db_g).unwrap().mul_scalar(1.0 / 2.5).unwrap()),
                &f32s(gr_b.get(&db_r).unwrap()),
                5e-4,
                5e-4,
                "f16 up db",
            );
            assert_slice_close(
                &f32s(&gc_16.get(&dc_g).unwrap().mul_scalar(1.0 / 2.5).unwrap()),
                &f32s(gr_c.get(&dc_r).unwrap()),
                2e-4,
                2e-4,
                "f16 up dc",
            );
        }

        // DeviceMismatch and InvalidArgument checks.
        assert!(matches!(
            try_sparse_cdn_box_loss(&s.box_base, &db_g, Some(&di_g), &anc_g, &gt_g, cfg_b),
            Err(CoreError::DeviceMismatch { .. })
        ));
        assert!(matches!(
            try_sparse_cdn_box_loss(
                &bb_g,
                &db_g,
                None,
                &anc_g,
                &gt_g,
                CdnBoxLossConfig { img_w: 0.0, ..cfg_b }
            ),
            Err(CoreError::InvalidArgument { .. })
        ));
        assert!(matches!(
            try_sparse_cdn_cls_loss(&s.cls_base, &dc_g, &oh_g, &pw_g, &am_g, &iou_g, cfg_c),
            Err(CoreError::DeviceMismatch { .. })
        ));
        assert!(matches!(
            try_sparse_cdn_cls_loss(
                &cb_g,
                &dc_g,
                &oh_g,
                &pw_g,
                &am_g,
                &iou_g,
                CdnClsLossConfig { cls_scale: -1.0, ..cfg_c }
            ),
            Err(CoreError::InvalidArgument { .. })
        ));

        // ModifiedInPlace on d_box, d_cls, AND a shared packed staging buffer!
        let db_mip = leaf(&s.d_box, dev, DType::F32);
        let lb_mip =
            try_sparse_cdn_box_loss(&bb_g, &db_mip, Some(&di_g), &anc_g, &gt_g, cfg_b).unwrap().unwrap().loss;
        assert_modified_in_place(&db_mip, &lb_mip);
        let dc_mip = leaf(&s.d_cls, dev, DType::F32);
        let lc_mip =
            try_sparse_cdn_cls_loss(&cb_g, &dc_mip, &oh_g, &pw_g, &am_g, &iou_g, cfg_c).unwrap().unwrap();
        assert_modified_in_place(&dc_mip, &lc_mip);
        let packed_mut = packed.add_scalar(0.0).unwrap().detach();
        let bb_m = packed_mut.narrow(0, 0, s.box_base.numel()).unwrap().reshape(s.box_base.dims()).unwrap();
        let lb_pmip =
            try_sparse_cdn_box_loss(&bb_m, &db_g, None, &anc_g, &gt_g, cfg_b).unwrap().unwrap().loss;
        assert_modified_in_place(&packed_mut, &lb_pmip);

        // NaN upstream grad propagation parity.
        let nan_s = gpu_vec(vec![f32::NAN], &[] as &[usize], dev, DType::F32);
        let db_n = leaf(&s.d_box, dev, DType::F32);
        let dc_n = leaf(&s.d_cls, dev, DType::F32);
        let ob_n = try_sparse_cdn_box_loss(&bb_g, &db_n, None, &anc_g, &gt_g, cfg_b).unwrap().unwrap();
        let lc_n =
            try_sparse_cdn_cls_loss(&cb_g, &dc_n, &oh_g, &pw_g, &am_g, &iou_g, cfg_c).unwrap().unwrap();
        let gb_n = ob_n.loss.backward_with(&nan_s).unwrap();
        let gc_n = lc_n.backward_with(&nan_s).unwrap();
        let (lb_nr, _, _) = box_loss_ref(&s.box_base, &db_r, None, &s.anchors_and_weight, &s.gt_boxes, cfg_b);
        let gr_bn = lb_nr.backward_with(&Tensor::from_slice(&[f32::NAN], &[] as &[usize]).unwrap()).unwrap();
        let gr_cn = lc_r.backward_with(&Tensor::from_slice(&[f32::NAN], &[] as &[usize]).unwrap()).unwrap();
        assert_nan_pattern_matches(&ob_n.loss, &lb_nr, 2e-3, 1e-4, "nan box fwd");
        check_nan_grads(&gb_n, &gr_bn, &[(&db_n, &db_r)], 5e-4, "nan box bwd");
        check_nan_grads(&gc_n, &gr_cn, &[(&dc_n, &dc_r)], 5e-4, "nan cls bwd");

        // Non-finite DFL logits in a positive query (q = 3): one NaN bin, one +Inf bin, or no live bin.
        for (tag, bins, val) in [
            ("nan bin", 2..3, f32::NAN),
            ("+inf bin", 0..1, f32::INFINITY),
            ("all -inf", 0..8, f32::NEG_INFINITY),
        ] {
            let mut v = f32s(&s.d_box);
            let row = (3 * 4 + 1) * 8;
            v[row + bins.start..row + bins.end].fill(val);
            let db_c = Tensor::from_vec(v, s.d_box.dims()).unwrap().requires_grad_();
            let db_x = leaf(&db_c.detach(), dev, DType::F32);
            let (lr, iou_r, pd_r) =
                box_loss_ref(&s.box_base, &db_c, None, &s.anchors_and_weight, &s.gt_boxes, cfg_b);
            let o = try_sparse_cdn_box_loss(&bb_g, &db_x, None, &anc_g, &gt_g, cfg_b).unwrap().unwrap();
            assert!(f32s(&lr)[0].is_nan(), "{tag}: the reference loss must be NaN");
            assert_nan_pattern_matches(&o.loss, &lr, 2e-3, 1e-4, tag);
            assert_nan_pattern_matches(&o.pd_boxes, &pd_r, 2e-3, 1e-4, tag);
            assert_nan_pattern_matches(&o.iou_det, &iou_r, 1e-4, 1e-4, tag);
            check_nan_grads(
                &o.loss.backward().unwrap(),
                &lr.backward().unwrap(),
                &[(&db_x, &db_c)],
                5e-4,
                tag,
            );
        }

        // Zero-dim N == 0 and nc == 0 under PoisonGuard -> scalar loss MUST be exact 0.0 (never NaN!).
        let z_bb = zeros_on([0, 32], DType::F32, dev);
        let z_db = zeros_on([0, 32], DType::F32, dev).requires_grad_();
        let z_di = zeros_on([0], DType::F32, dev).requires_grad_();
        let z_anc = zeros_on([4, 0], DType::F32, dev);
        let z_gt = zeros_on([0, 4], DType::F32, dev);
        let zb_o = try_sparse_cdn_box_loss(
            &z_bb,
            &z_db,
            Some(&z_di),
            &z_anc,
            &z_gt,
            CdnBoxLossConfig { need_boxes_grad: true, ..cfg_b },
        )
        .unwrap()
        .unwrap();
        assert_eq!(f32s(&zb_o.loss), vec![0.0]);
        assert_eq!((zb_o.iou_det.dims(), zb_o.pd_boxes.dims()), (&[0][..], &[0, 4][..]));
        let zg_b = zb_o.loss.backward().unwrap();
        assert_eq!(zg_b.get(&z_db).unwrap().dims(), &[0, 32]);
        assert_eq!(zg_b.get(&z_di).unwrap().dims(), &[0]);
        let zg_dec = zb_o.pd_boxes.backward_with(&zeros_on([0, 4], DType::F32, dev)).unwrap();
        assert_eq!(zg_dec.get(&z_db).unwrap().dims(), &[0, 32]);

        let z_cb = zeros_on([4, 0], DType::F32, dev);
        let z_dc = zeros_on([4, 0], DType::F32, dev).requires_grad_();
        let z_oh = zeros_on([4, 0], DType::F32, dev);
        let z_pw = zeros_on([4], DType::F32, dev);
        let z_am = zeros_on([4, 1], DType::F32, dev);
        let z_io = zeros_on([4], DType::F32, dev);
        let zc_l = try_sparse_cdn_cls_loss(&z_cb, &z_dc, &z_oh, &z_pw, &z_am, &z_io, cfg_c).unwrap().unwrap();
        assert_eq!(f32s(&zc_l), vec![0.0]);
        assert_eq!(zc_l.backward().unwrap().get(&z_dc).unwrap().dims(), &[4, 0]);

        // Storage preflight cap fallback returns Ok(None) cleanly.
        {
            let _cap = PreflightCapGuard::set(256);
            assert!(
                try_sparse_cdn_box_loss(&bb_g, &db_g, Some(&di_g), &anc_g, &gt_g, cfg_b).unwrap().is_none()
            );
            assert!(
                try_sparse_cdn_cls_loss(&cb_g, &dc_g, &oh_g, &pw_g, &am_g, &iou_g, cfg_c).unwrap().is_none()
            );
        }
    }

    // 3. 16-replay bitwise determinism on multi-WG workload (B=4, N_dn=50, reg_max=16, nc=80).
    {
        let s = make_synth_cdn(4, 50, 16, 80, &mut rng);
        let (_, bb_g, anc_g, gt_g, cb_g, oh_g, pw_g, am_g) = pack_on_gpu(&s, dev);
        let cfg_b = CdnBoxLossConfig {
            reg_max: 16,
            dfl_margin: 1,
            img_h: 640.0,
            img_w: 640.0,
            box_scale: 0.25,
            iou_scale: 0.1,
            need_boxes_grad: true,
        };
        let cfg_c = CdnClsLossConfig {
            cls_loss: ClsLossKind::Qfl,
            mal_gamma: 0.0,
            vfl_alpha: 0.75,
            vfl_gamma: 2.0,
            qfl_beta: 1.5,
            cls_scale: 0.1,
        };
        let pd_w = dev_unif([200, 4], -0.1, 0.1, dev, DType::F32, &mut rng);
        let mut hashes = HashSet::new();
        for _ in 0..16 {
            let db_g = leaf(&s.d_box, dev, DType::F32);
            let di_g = leaf(&s.d_iou, dev, DType::F32);
            let dc_g = leaf(&s.d_cls, dev, DType::F32);
            let ob =
                try_sparse_cdn_box_loss(&bb_g, &db_g, Some(&di_g), &anc_g, &gt_g, cfg_b).unwrap().unwrap();
            let lc = try_sparse_cdn_cls_loss(&cb_g, &dc_g, &oh_g, &pw_g, &am_g, &ob.iou_det, cfg_c)
                .unwrap()
                .unwrap();
            let tot =
                ob.loss.add(&lc).unwrap().add(&ob.pd_boxes.mul(&pd_w).unwrap().sum_all().unwrap()).unwrap();
            let gs = tot.backward().unwrap();
            let mut bits = f32_bits(&tot);
            bits.extend(f32_bits(gs.get(&db_g).unwrap()));
            bits.extend(f32_bits(gs.get(&di_g).unwrap()));
            bits.extend(f32_bits(gs.get(&dc_g).unwrap()));
            hashes.insert(bits);
        }
        assert_eq!(hashes.len(), 1, "expected 1/16 bit-exact replay hashes");
    }

    // 4. Dispatch collapse, ForwardPlans replay, and tape VRAM savings (without poison_uninit noise).
    drop(_poison);
    let _lk = TEST_LOCK.read().unwrap();
    {
        // Small N=32, nc=4 (1-WG -> 1 dispatch fwd, 1 dispatch bwd!).
        let s_sm = make_synth_cdn(1, 32, 16, 4, &mut rng);
        let (_, bb_s, anc_s, gt_s, cb_s, oh_s, pw_s, am_s) = pack_on_gpu(&s_sm, dev);
        let db_s = leaf(&s_sm.d_box, dev, DType::F32);
        let di_s = leaf(&s_sm.d_iou, dev, DType::F32);
        let dc_s = leaf(&s_sm.d_cls, dev, DType::F32);
        let cfg_b = CdnBoxLossConfig {
            reg_max: 16,
            dfl_margin: 1,
            img_h: 640.0,
            img_w: 640.0,
            box_scale: 0.5,
            iou_scale: 0.25,
            need_boxes_grad: false,
        };
        let cfg_c = CdnClsLossConfig {
            cls_loss: ClsLossKind::Bce,
            mal_gamma: 1.5,
            vfl_alpha: 0.75,
            vfl_gamma: 2.0,
            qfl_beta: 2.0,
            cls_scale: 0.25,
        };
        let one = gpu_vec(vec![1.0], &[] as &[usize], dev, DType::F32);
        let ob_s = assert_ops(&ctx, &["sparse_cdn_box_fwd"], "cdn box 1-wg fwd", || {
            try_sparse_cdn_box_loss(&bb_s, &db_s, Some(&di_s), &anc_s, &gt_s, cfg_b).unwrap().unwrap()
        });
        assert_ops(&ctx, &["sparse_cdn_box_bwd"], "cdn box bwd", || ob_s.loss.backward_with(&one).unwrap());
        let lc_s = assert_ops(&ctx, &["sparse_cdn_cls_fwd"], "cdn cls 1-wg fwd", || {
            try_sparse_cdn_cls_loss(&cb_s, &dc_s, &oh_s, &pw_s, &am_s, &ob_s.iou_det, cfg_c).unwrap().unwrap()
        });
        assert_ops(&ctx, &["sparse_cdn_cls_bwd"], "cdn cls bwd", || lc_s.backward_with(&one).unwrap());

        // ForwardPlans replay under no_grad!
        let bb_indep = to_dev(&s_sm.box_base, dev, DType::F32).detach();
        let want_dec = with_no_grad(|| try_sparse_cdn_decode(&bb_indep, &anc_s, 16, 1).unwrap().unwrap());
        check_replay(&ctx, 1, &[&want_dec], |plans| {
            plans.run(&[211], &bb_indep, &|f| f(&anc_s), |inp| {
                Ok(vec![try_sparse_cdn_decode(inp, &anc_s, 16, 1)?.unwrap()])
            })
        });
        let (db_d, di_d, dc_d) = (db_s.detach(), di_s.detach(), dc_s.detach());
        let want_b = with_no_grad(|| {
            try_sparse_cdn_box_loss(&bb_s, &db_d, Some(&di_d), &anc_s, &gt_s, cfg_b).unwrap().unwrap()
        });
        check_replay(&ctx, 1, &[&want_b.loss, &want_b.iou_det, &want_b.pd_boxes], |plans| {
            plans.run(&[212], &db_d, &|f| [&bb_s, &di_d, &anc_s, &gt_s].into_iter().for_each(f), |inp| {
                let o = try_sparse_cdn_box_loss(&bb_s, inp, Some(&di_d), &anc_s, &gt_s, cfg_b)?.unwrap();
                Ok(vec![o.loss, o.iou_det, o.pd_boxes])
            })
        });
        let want_c = with_no_grad(|| {
            try_sparse_cdn_cls_loss(&cb_s, &dc_d, &oh_s, &pw_s, &am_s, &want_b.iou_det, cfg_c)
                .unwrap()
                .unwrap()
        });
        check_replay(&ctx, 1, &[&want_c], |plans| {
            plans.run(
                &[213],
                &dc_d,
                &|f| [&cb_s, &oh_s, &pw_s, &am_s, &want_b.iou_det].into_iter().for_each(f),
                |inp| {
                    Ok(vec![
                        try_sparse_cdn_cls_loss(&cb_s, inp, &oh_s, &pw_s, &am_s, &want_b.iou_det, cfg_c)?
                            .unwrap(),
                    ])
                },
            )
        });

        // Large N=2400, nc=80 dispatch collapse & tape VRAM savings vs unfused!
        let s_lg = make_synth_cdn(24, 100, 16, 80, &mut rng);
        let (_, bb_l, anc_l, gt_l, cb_l, oh_l, pw_l, am_l) = pack_on_gpu(&s_lg, dev);
        let db_l = leaf(&s_lg.d_box, dev, DType::F32);
        let di_l = leaf(&s_lg.d_iou, dev, DType::F32);
        let dc_l = leaf(&s_lg.d_cls, dev, DType::F32);

        let (_, unf_ops) = trace_ops(&ctx, || {
            let (lb, iou, _) = box_loss_ref(&bb_l, &db_l, Some(&di_l), &anc_l, &gt_l, cfg_b);
            let lc = cls_loss_ref(&cb_l, &dc_l, &oh_l, &pw_l, &am_l, &iou, cfg_c);
            lb.add(&lc).unwrap()
        });
        let (_, fus_ops) = trace_ops(&ctx, || {
            let ob =
                try_sparse_cdn_box_loss(&bb_l, &db_l, Some(&di_l), &anc_l, &gt_l, cfg_b).unwrap().unwrap();
            let lc = try_sparse_cdn_cls_loss(&cb_l, &dc_l, &oh_l, &pw_l, &am_l, &ob.iou_det, cfg_c)
                .unwrap()
                .unwrap();
            ob.loss.add(&lc).unwrap()
        });
        assert!(unf_ops.len() >= 100, "expected >= 100 unfused fwd dispatches, got {}", unf_ops.len());
        assert_eq!(fus_ops.len(), 5, "expected 5 fused fwd dispatches (2+2+1), got {:?}", op_names(&fus_ops));

        let unf_vram = measure_vram_delta(&ctx, || {
            let (lb, iou, _) = box_loss_ref(&bb_l, &db_l, Some(&di_l), &anc_l, &gt_l, cfg_b);
            let lc = cls_loss_ref(&cb_l, &dc_l, &oh_l, &pw_l, &am_l, &iou, cfg_c);
            lb.add(&lc).unwrap()
        });
        let fus_vram = measure_vram_delta(&ctx, || {
            let ob =
                try_sparse_cdn_box_loss(&bb_l, &db_l, Some(&di_l), &anc_l, &gt_l, cfg_b).unwrap().unwrap();
            let lc = try_sparse_cdn_cls_loss(&cb_l, &dc_l, &oh_l, &pw_l, &am_l, &ob.iou_det, cfg_c)
                .unwrap()
                .unwrap();
            ob.loss.add(&lc).unwrap()
        });
        assert!(
            fus_vram * 4 < unf_vram,
            "expected >4x tape VRAM savings: unfused={unf_vram}B vs fused={fus_vram}B"
        );
    }
    assert_registered(&ctx, "cdn_loss edges");
}
