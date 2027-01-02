//! Edge cases, FD checks, determinism, ForwardPlans, and VRAM savings for fused CDN loss.

use super::*;

#[test]
fn cdn_loss_fd_edges_gradscaler_poison_determinism_and_dispatch() {
    let _poison = PoisonGuard::enable();
    let Some((dev, ctx)) = private_dev_with_buffers(8) else { return };
    let mut rng = Rng::seed(2120);

    // 1. GPU finite-difference checks (box + IoU + iterative decode; all 4 cls modes).
    let s_fd = make_synth(2, 8, 8, 4, &mut rng);
    let [bb_f, anc_f, db_f, di_f] =
        [&s_fd.box_base, &s_fd.anc, &s_fd.d_box, &s_fd.d_iou].map(|t| to_dev(t, dev, DType::F32).detach());
    let pd = f32s(&try_sparse_cdn_decode(&bb_f.add(&db_f).unwrap(), &anc_f, 8, 1).unwrap().unwrap());
    let offs = [
        [-0.3f32, -0.2, 0.25, 0.6],
        [0.2, 0.15, -0.25, -0.1],
        [0.25, -0.2, 0.3, -0.35],
        [-0.25, 0.3, -0.3, 0.3],
        [1.4, 0.2, 1.9, 0.4],
        [-1.0, 0.35, 1.0, -0.35],
    ];
    let (mut pos_n, mut gt_v) = (0usize, Vec::with_capacity(64));
    for (q, bx) in pd.chunks(4).enumerate() {
        let ((w, h), f) = ((bx[2] - bx[0], bx[3] - bx[1]), offs[pos_n % offs.len()]);
        pos_n += usize::from(f32s(&s_fd.pos_w)[q] > 0.0);
        gt_v.extend([bx[0] + f[0] * w, bx[1] + f[1] * h, bx[2] + f[2] * w, bx[3] + f[3] * h]);
    }
    assert!(pos_n >= offs.len());
    let (gt_f, pd_w, cfg_f) = (
        gpu_vec(gt_v, [16, 4], dev, DType::F32),
        dev_unif([16, 4], -0.2, 0.2, dev, DType::F32, &mut rng),
        box_cfg(8, 1, 320.0, 1.0, 1.0),
    );
    fd_box_loss_frozen([&bb_f, &db_f, &di_f, &anc_f, &gt_f], cfg_f, None, "cdn box fd");
    let cfg_it = CdnBoxLossConfig { box_scale: 0.0, need_boxes_grad: true, ..cfg_f };
    fd_box_loss_frozen([&bb_f, &db_f, &di_f, &anc_f, &gt_f], cfg_it, Some(&pd_w), "cdn iter fd");

    let [cb_f, oh_f, pw_f, am_f, iou_f] =
        [&s_fd.cls_base, &s_fd.onehot, &s_fd.pos_w, &s_fd.active, &s_fd.iou_det]
            .map(|t| to_dev(t, dev, DType::F32).detach());
    let bc = cls_cfg(1.0);
    for (tag, cc) in [
        ("bce fd", bc),
        ("mal fd", CdnClsLossConfig { mal_gamma: 1.5, ..bc }),
        ("vfl fd", CdnClsLossConfig { cls_loss: ClsLossKind::Vfl, ..bc }),
        ("qfl fd", CdnClsLossConfig { cls_loss: ClsLossKind::Qfl, qfl_beta: 1.5, ..bc }),
    ] {
        gpu_finite_diff_sampled(
            &[leaf(&s_fd.d_cls, dev, DType::F32)],
            |x| try_sparse_cdn_cls_loss(&cb_f, &x[0], &oh_f, &pw_f, &am_f, &iou_f, cc).unwrap().unwrap(),
            Some(24),
            1e-2,
            tag,
        );
    }

    // 2. Partial grads, iou_scale==0, GradScaler, validation, MIP, NaN/Inf, zero-dim, preflight cap.
    let s = make_synth(2, 13, 8, 5, &mut rng);
    let [packed, bb_g, anc_g, gt_g, cb_g, oh_g, pw_g, am_g] = pack_gpu(&s, dev);
    let iou_g = to_dev(&s.iou_det, dev, DType::F32).detach();
    let cfg_b = box_cfg(8, 1, 320.0, 0.8, 0.4);
    let cfg_c = CdnClsLossConfig { cls_loss: ClsLossKind::Vfl, ..cls_cfg(0.5) };
    let (db_r, di_r, dc_r) = (cpu_leaf(&s.d_box), cpu_leaf(&s.d_iou), cpu_leaf(&s.d_cls));
    let (lb_r, _, _) = box_loss_ref(&s.box_base, &db_r, Some(&di_r), &s.anc, &s.gt, cfg_b);
    let lc_r = cls_loss_ref(&s.cls_base, &dc_r, &s.onehot, &s.pos_w, &s.active, &s.iou_det, cfg_c);
    let (gr_b, gr_c) = (lb_r.backward().unwrap(), lc_r.backward().unwrap());

    for &(rb, ri) in &[(true, false), (false, true), (true, true), (false, false)] {
        let (db, di) = (maybe_leaf(&s.d_box, dev, DType::F32, rb), maybe_leaf(&s.d_iou, dev, DType::F32, ri));
        let o = try_sparse_cdn_box_loss(&bb_g, &db, Some(&di), &anc_g, &gt_g, cfg_b).unwrap().unwrap();
        if !(rb || ri) {
            assert!(!o.loss.requires_grad());
            continue;
        }
        let g = o.loss.backward().unwrap();
        assert_eq!((g.get(&db).is_some(), g.get(&di).is_some()), (rb, ri));
        if rb {
            check_grad(&g, &gr_b, &db, &db_r, 5e-4, 5e-4, "part db");
        }
        if ri {
            check_grad(&g, &gr_b, &di, &di_r, 2e-4, 2e-4, "part di");
        }
    }
    let [db_g, di_g, dc_g] = [&s.d_box, &s.d_iou, &s.d_cls].map(|t| leaf(t, dev, DType::F32));
    let c_no_iou = CdnBoxLossConfig { iou_scale: 0.0, ..cfg_b };
    let g0 = try_sparse_cdn_box_loss(&bb_g, &db_g, Some(&di_g), &anc_g, &gt_g, c_no_iou)
        .unwrap()
        .unwrap()
        .loss
        .backward()
        .unwrap();
    assert!(g0.get(&db_g).is_some() && g0.get(&di_g).is_none());

    let ob = try_sparse_cdn_box_loss(&bb_g, &db_g, Some(&di_g), &anc_g, &gt_g, cfg_b).unwrap().unwrap();
    let lc = try_sparse_cdn_cls_loss(&cb_g, &dc_g, &oh_g, &pw_g, &am_g, &iou_g, cfg_c).unwrap().unwrap();
    let up = gpu_vec(vec![65536.0], &[] as &[usize], dev, DType::F32);
    let (gb_s, gc_s) = (ob.loss.backward_with(&up).unwrap(), lc.backward_with(&up).unwrap());
    check_unscaled_grads(&gb_s, &gr_b, 65536.0, &[("db", &db_g, &db_r)], 5e-4, "gs");
    check_unscaled_grads(&gb_s, &gr_b, 65536.0, &[("di", &di_g, &di_r)], 2e-4, "gs");
    check_unscaled_grads(&gc_s, &gr_c, 65536.0, &[("dc", &dc_g, &dc_r)], 2e-4, "gs");
    if ctx.caps().shader_f16 {
        let up16 = gpu_vec(vec![2.5], &[] as &[usize], dev, DType::F16);
        check_unscaled_grads(
            &ob.loss.backward_with(&up16).unwrap(),
            &gr_b,
            2.5,
            &[("db", &db_g, &db_r)],
            5e-4,
            "f16",
        );
        check_unscaled_grads(
            &lc.backward_with(&up16).unwrap(),
            &gr_c,
            2.5,
            &[("dc", &dc_g, &dc_r)],
            2e-4,
            "f16",
        );
    }

    assert!(matches!(
        try_sparse_cdn_box_loss(&s.box_base, &db_g, Some(&di_g), &anc_g, &gt_g, cfg_b),
        Err(CoreError::DeviceMismatch { .. })
    ));
    assert!(matches!(
        try_sparse_cdn_box_loss(&bb_g, &db_g, None, &anc_g, &gt_g, CdnBoxLossConfig { img_w: 0.0, ..cfg_b }),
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

    let (db_m, dc_m, pk_m) = (
        leaf(&s.d_box, dev, DType::F32),
        leaf(&s.d_cls, dev, DType::F32),
        packed.add_scalar(0.0).unwrap().detach(),
    );
    assert_modified_in_place(
        &db_m,
        &try_sparse_cdn_box_loss(&bb_g, &db_m, Some(&di_g), &anc_g, &gt_g, cfg_b).unwrap().unwrap().loss,
    );
    assert_modified_in_place(
        &dc_m,
        &try_sparse_cdn_cls_loss(&cb_g, &dc_m, &oh_g, &pw_g, &am_g, &iou_g, cfg_c).unwrap().unwrap(),
    );
    let bb_m = pk_m.narrow(0, 0, s.box_base.numel()).unwrap().reshape(s.box_base.dims()).unwrap();
    assert_modified_in_place(
        &pk_m,
        &try_sparse_cdn_box_loss(&bb_m, &db_g, None, &anc_g, &gt_g, cfg_b).unwrap().unwrap().loss,
    );

    let (nan_g, nan_c) = (
        gpu_vec(vec![f32::NAN], &[] as &[usize], dev, DType::F32),
        Tensor::from_slice(&[f32::NAN], &[] as &[usize]).unwrap(),
    );
    let ob_n = try_sparse_cdn_box_loss(&bb_g, &db_g, None, &anc_g, &gt_g, cfg_b).unwrap().unwrap();
    let (lb_nr, _, _) = box_loss_ref(&s.box_base, &db_r, None, &s.anc, &s.gt, cfg_b);
    check_nan_grads(
        &ob_n.loss.backward_with(&nan_g).unwrap(),
        &lb_nr.backward_with(&nan_c).unwrap(),
        &[(&db_g, &db_r)],
        5e-4,
        "nan box",
    );
    check_nan_grads(
        &lc.backward_with(&nan_g).unwrap(),
        &lc_r.backward_with(&nan_c).unwrap(),
        &[(&dc_g, &dc_r)],
        5e-4,
        "nan cls",
    );
    for (tag, bins, val) in
        [("nan", 2..3, f32::NAN), ("+inf", 0..1, f32::INFINITY), ("-inf", 0..8, f32::NEG_INFINITY)]
    {
        let mut v = f32s(&s.d_box);
        v[104 + bins.start..104 + bins.end].fill(val);
        let db_c = Tensor::from_vec(v, s.d_box.dims()).unwrap().requires_grad_();
        let db_x = leaf(&db_c.detach(), dev, DType::F32);
        let (lr, ir, pr) = box_loss_ref(&s.box_base, &db_c, None, &s.anc, &s.gt, cfg_b);
        let o = try_sparse_cdn_box_loss(&bb_g, &db_x, None, &anc_g, &gt_g, cfg_b).unwrap().unwrap();
        assert!(f32s(&lr)[0].is_nan());
        assert_nan_pattern_matches(&o.loss, &lr, 2e-3, 1e-4, tag);
        assert_nan_pattern_matches(&o.pd_boxes, &pr, 2e-3, 1e-4, tag);
        assert_nan_pattern_matches(&o.iou_det, &ir, 1e-4, 1e-4, tag);
        check_nan_grads(&o.loss.backward().unwrap(), &lr.backward().unwrap(), &[(&db_x, &db_c)], 5e-4, tag);
    }

    let (z_db, z_di) = (
        zeros_on([0, 32], DType::F32, dev).requires_grad_(),
        zeros_on([0], DType::F32, dev).requires_grad_(),
    );
    let zc = CdnBoxLossConfig { need_boxes_grad: true, ..cfg_b };
    let zbo = try_sparse_cdn_box_loss(
        &zeros_on([0, 32], DType::F32, dev),
        &z_db,
        Some(&z_di),
        &zeros_on([4, 0], DType::F32, dev),
        &zeros_on([0, 4], DType::F32, dev),
        zc,
    )
    .unwrap()
    .unwrap();
    assert_eq!(
        (f32s(&zbo.loss), zbo.iou_det.dims(), zbo.pd_boxes.dims()),
        (vec![0.0], &[0][..], &[0, 4][..])
    );
    let zgb = zbo.loss.backward().unwrap();
    assert_eq!((zgb.get(&z_db).unwrap().dims(), zgb.get(&z_di).unwrap().dims()), (&[0, 32][..], &[0][..]));
    assert_eq!(
        zbo.pd_boxes.backward_with(&zeros_on([0, 4], DType::F32, dev)).unwrap().get(&z_db).unwrap().dims(),
        &[0, 32]
    );
    let z_dc = zeros_on([4, 0], DType::F32, dev).requires_grad_();
    let zcl = try_sparse_cdn_cls_loss(
        &zeros_on([4, 0], DType::F32, dev),
        &z_dc,
        &zeros_on([4, 0], DType::F32, dev),
        &zeros_on([4], DType::F32, dev),
        &zeros_on([4, 1], DType::F32, dev),
        &zeros_on([4], DType::F32, dev),
        cfg_c,
    )
    .unwrap()
    .unwrap();
    assert_eq!((f32s(&zcl), zcl.backward().unwrap().get(&z_dc).unwrap().dims()), (vec![0.0], &[4, 0][..]));

    {
        let _cap = PreflightCapGuard::set(256);
        assert!(try_sparse_cdn_box_loss(&bb_g, &db_g, Some(&di_g), &anc_g, &gt_g, cfg_b).unwrap().is_none());
        assert!(try_sparse_cdn_cls_loss(&cb_g, &dc_g, &oh_g, &pw_g, &am_g, &iou_g, cfg_c).unwrap().is_none());
    }

    // 3. 16-replay bitwise determinism on multi-WG workload.
    let s_det = make_synth(4, 50, 16, 80, &mut rng);
    let [_, bbd, ancd, gtd, cbd, ohd, pwd, amd] = pack_gpu(&s_det, dev);
    let cbd_cfg = CdnBoxLossConfig { need_boxes_grad: true, ..box_cfg(16, 1, 640.0, 0.25, 0.1) };
    let ccd_cfg = CdnClsLossConfig { cls_loss: ClsLossKind::Qfl, qfl_beta: 1.5, ..cls_cfg(0.1) };
    let pdw_d = dev_unif([200, 4], -0.1, 0.1, dev, DType::F32, &mut rng);
    assert_deterministic(16, "cdn det", || {
        let [db, di, dc] = [&s_det.d_box, &s_det.d_iou, &s_det.d_cls].map(|t| leaf(t, dev, DType::F32));
        let ob = try_sparse_cdn_box_loss(&bbd, &db, Some(&di), &ancd, &gtd, cbd_cfg).unwrap().unwrap();
        let lc = try_sparse_cdn_cls_loss(&cbd, &dc, &ohd, &pwd, &amd, &ob.iou_det, ccd_cfg).unwrap().unwrap();
        let tot =
            ob.loss.add(&lc).unwrap().add(&ob.pd_boxes.mul(&pdw_d).unwrap().sum_all().unwrap()).unwrap();
        let gs = tot.backward().unwrap();
        (f32_bits(&tot), [&db, &di, &dc].map(|t| f32_bits(gs.get(t).unwrap())))
    });

    // 4. Dispatch collapse, ForwardPlans replay, and tape VRAM savings.
    drop(_poison);
    let _lk = TEST_LOCK.read().unwrap();
    let s_sm = make_synth(1, 32, 16, 4, &mut rng);
    let [_, bbs, ancs, gts, cbs, ohs, pws, ams] = pack_gpu(&s_sm, dev);
    let [dbs, dis, dcs] = [&s_sm.d_box, &s_sm.d_iou, &s_sm.d_cls].map(|t| leaf(t, dev, DType::F32));
    let (cb_s, cc_s) =
        (box_cfg(16, 1, 640.0, 0.5, 0.25), CdnClsLossConfig { mal_gamma: 1.5, ..cls_cfg(0.25) });
    let one = gpu_vec(vec![1.0], &[] as &[usize], dev, DType::F32);
    let obs = assert_ops(&ctx, &["sparse_cdn_box_fwd"], "box fwd", || {
        try_sparse_cdn_box_loss(&bbs, &dbs, Some(&dis), &ancs, &gts, cb_s).unwrap().unwrap()
    });
    assert_ops(&ctx, &["sparse_cdn_box_bwd"], "box bwd", || obs.loss.backward_with(&one).unwrap());
    let lcs = assert_ops(&ctx, &["sparse_cdn_cls_fwd"], "cls fwd", || {
        try_sparse_cdn_cls_loss(&cbs, &dcs, &ohs, &pws, &ams, &obs.iou_det, cc_s).unwrap().unwrap()
    });
    assert_ops(&ctx, &["sparse_cdn_cls_bwd"], "cls bwd", || lcs.backward_with(&one).unwrap());

    let (bbi, dbd, did, dcd) =
        (to_dev(&s_sm.box_base, dev, DType::F32).detach(), dbs.detach(), dis.detach(), dcs.detach());
    let run_all = |ins: &[&Tensor]| -> Result<Vec<Tensor>, CoreError> {
        let dec = try_sparse_cdn_decode(ins[0], &ancs, 16, 1)?.unwrap();
        let ob = try_sparse_cdn_box_loss(&bbs, ins[1], Some(&did), &ancs, &gts, cb_s)?.unwrap();
        let lc = try_sparse_cdn_cls_loss(&cbs, ins[2], &ohs, &pws, &ams, &ob.iou_det, cc_s)?.unwrap();
        Ok(vec![dec, ob.loss, ob.iou_det, ob.pd_boxes, lc])
    };
    let eager = with_no_grad(|| run_all(&[&bbi, &dbd, &dcd]).unwrap());
    let erefs: Vec<_> = eager.iter().collect();
    check_replay(&ctx, 3, &erefs, |plans| {
        plans.run_many(
            &[211],
            &[&bbi, &dbd, &dcd],
            &|f| [&bbs, &did, &ancs, &gts, &cbs, &ohs, &pws, &ams].into_iter().for_each(f),
            run_all,
        )
    });

    let s_lg = make_synth(24, 100, 16, 80, &mut rng);
    let [_, bbl, ancl, gtl, cbl, ohl, pwl, aml] = pack_gpu(&s_lg, dev);
    let [dbl, dil, dcl] = [&s_lg.d_box, &s_lg.d_iou, &s_lg.d_cls].map(|t| leaf(t, dev, DType::F32));
    let run_unf = || {
        let (lb, iou, _) = box_loss_ref(&bbl, &dbl, Some(&dil), &ancl, &gtl, cb_s);
        lb.add(&cls_loss_ref(&cbl, &dcl, &ohl, &pwl, &aml, &iou, cc_s)).unwrap()
    };
    let run_fus = || {
        let ob = try_sparse_cdn_box_loss(&bbl, &dbl, Some(&dil), &ancl, &gtl, cb_s).unwrap().unwrap();
        let lc = try_sparse_cdn_cls_loss(&cbl, &dcl, &ohl, &pwl, &aml, &ob.iou_det, cc_s).unwrap().unwrap();
        ob.loss.add(&lc).unwrap()
    };
    assert!(trace_ops(&ctx, run_unf).1.len() >= 100);
    let (_, fops) = trace_ops(&ctx, run_fus);
    assert_eq!(fops.len(), 5, "got {:?}", op_names(&fops));
    assert_vram_less(&ctx, 4, "cdn_loss VRAM", run_fus, run_unf);
    assert_registered(&ctx, "cdn_loss edges");
}
