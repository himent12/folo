//! GPU integration tests for differentiable fused FOLO v2 `LoopedFdrHead` training ops:
//! `try_fdr_summary`, `try_fdr_film_silu`, and `try_fdr_edge_sample`.

use folo_core::rng::Rng;
use folo_core::{DType, Device, Error as CoreError, Tensor, with_no_grad};
use folo_gpu::{try_fdr_edge_sample, try_fdr_film_silu, try_fdr_summary};

use super::{
    PoisonGuard, TEST_LOCK, assert_all_finite, assert_close, assert_modified_in_place,
    assert_nan_pattern_matches, assert_ops, assert_registered, assert_slice_close, assert_vram_less,
    check_grad, check_named_grads, check_nan_grads, check_replay, close, cpu_leaf, dev_unif, f32_bits, f32s,
    full_on, gpu_finite_diff_check, gpu_finite_diff_sampled, gpu_vec, leaf, leaf_vec, maybe_leaf, nc_leaf_t,
    nc_pad_leaf, nc_view_t, private_dev_with_buffers, private_no_f16_dev, rand_u, rounded, rounded_leaf,
    to_dev, to_f32_t, zeros_on,
};

fn fdr_s(x: &Tensor, rm: usize, dt: DType) -> Tensor {
    try_fdr_summary(x, rm, dt).unwrap().unwrap()
}
fn fdr_f(h: &Tensor, g: &Tensor, b: &Tensor) -> Tensor {
    try_fdr_film_silu(h, g, b).unwrap().unwrap()
}
fn fdr_e(f: &Tensor, o: &Tensor, s: f32) -> Tensor {
    try_fdr_edge_sample(f, o, s).unwrap().unwrap()
}

fn summary_ref(x: &Tensor, rm: usize, out_dt: DType) -> Tensor {
    let (b, _, h, w) = x.dims4().unwrap();
    let bins = with_no_grad(|| {
        let v: Vec<f32> = (0..rm).map(|r| r as f32 / (rm - 1) as f32).collect();
        gpu_vec(v, [1, 1, rm, 1, 1], x.device(), DType::F32)
    });
    let l5 = to_f32_t(x).reshape([b, 4, rm, h, w]).unwrap();
    let (p, lp) = (l5.softmax(2).unwrap(), l5.log_softmax(2).unwrap());
    let dist = p.mul(&bins).unwrap().sum(2, false).unwrap();
    let z = with_no_grad(|| Tensor::zeros_like(&p).unwrap());
    let slp = p.gt_scalar(0.0).unwrap().where_cond(&lp, &z).unwrap();
    let ent = p.mul(&slp).unwrap().sum(2, false).unwrap().mul_scalar(-1.0 / (rm as f32).ln()).unwrap();
    let out = Tensor::cat(&[&dist, &ent], 1).unwrap();
    if out_dt == DType::F32 { out } else { out.to_dtype(out_dt).unwrap() }
}

fn film_ref(h: &Tensor, g: &Tensor, b: &Tensor) -> Tensor {
    let (dt, c) = (h.dtype(), g.numel());
    let sc = to_f32_t(g).tanh().unwrap().add_scalar(1.0).unwrap().reshape([1, c, 1, 1]).unwrap();
    let bv = to_f32_t(b).reshape([1, c, 1, 1]).unwrap();
    let out = to_f32_t(h).mul(&sc).unwrap().add(&bv).unwrap().silu().unwrap();
    if dt == DType::F32 { out } else { out.to_dtype(dt).unwrap() }
}

fn check_summary(
    dev: Device,
    (xc, uc): (&Tensor, &Tensor),
    rm: usize,
    (id, od, ud): (DType, DType, DType),
    (ft, bt): (f32, f32),
) {
    let xr = rounded_leaf(xc, id);
    let yr = summary_ref(&xr, rm, DType::F32);
    let gr = yr.backward_with(&rounded(uc, ud)).unwrap();
    let xg = leaf(xc, dev, id);
    let yg = fdr_s(&xg, rm, od);
    assert_eq!((yg.dtype(), yg.dims()), (od, uc.dims()));
    let gg = yg.backward_with(&to_dev(uc, dev, ud)).unwrap();
    let dx = gg.get(&xg).unwrap();
    assert_eq!(dx.dtype(), id);
    close(&yg, &yr, ft, "summary fwd");
    close(dx, gr.get(&xr).unwrap(), bt, "summary bwd");
}

fn check_film(
    dev: Device,
    [hc, gc, bc, uc]: [&Tensor; 4],
    [hd, gd, bd, ud]: [DType; 4],
    (yt, pt): (f32, f32),
) -> (Tensor, Tensor) {
    let (hr, gr, br) = (rounded_leaf(hc, hd), rounded_leaf(gc, gd), rounded_leaf(bc, bd));
    let yr = film_ref(&hr, &gr, &br);
    let gref = yr.backward_with(&rounded(uc, ud)).unwrap();
    let (hg, gg, bg) = (leaf(hc, dev, hd), leaf(gc, dev, gd), leaf(bc, dev, bd));
    let yg = fdr_f(&hg, &gg, &bg);
    assert_eq!((yg.dtype(), yg.dims()), (hd, hc.dims()));
    let ggpu = yg.backward_with(&to_dev(uc, dev, ud)).unwrap();
    let (dh, dg, db) = (ggpu.get(&hg).unwrap(), ggpu.get(&gg).unwrap(), ggpu.get(&bg).unwrap());
    assert_eq!((dh.dtype(), dg.dtype(), db.dtype()), (hd, gd, bd));
    close(&yg, &yr, yt, "film y");
    close(dh, gref.get(&hr).unwrap(), yt, "film dh");
    assert_close(dg, gref.get(&gr).unwrap(), pt, 3e-3, "film dg");
    assert_close(db, gref.get(&br).unwrap(), pt, 3e-3, "film db");
    (dg.clone(), db.clone())
}

#[test]
fn fdr_summary_and_film_parity_fd_noncontig_and_nof16() {
    let _lk = TEST_LOCK.read().unwrap();
    let Some((dev, ctx)) = private_dev_with_buffers(6) else { return };
    let (mut rng, f16) = (Rng::seed(3310), ctx.caps().shader_f16);

    // 1. fdr_summary parity (dtypes + reg_max + non-contiguous + CPU/!f16).
    let s_combos: &[(DType, DType, DType)] = if f16 {
        &[
            (DType::F32, DType::F32, DType::F32),
            (DType::F16, DType::F16, DType::F16),
            (DType::F16, DType::F32, DType::F32),
            (DType::F32, DType::F16, DType::F16),
        ]
    } else {
        &[(DType::F32, DType::F32, DType::F32)]
    };
    for &dts in s_combos {
        let tols = if dts == (DType::F32, DType::F32, DType::F32) { (2e-5, 2e-5) } else { (2e-3, 3e-3) };
        for &(b, rm, h, w) in &[(2usize, 4usize, 4usize, 4usize), (2, 16, 5, 7), (1, 36, 3, 5)] {
            let (xc, uc) =
                (rand_u([b, 4 * rm, h, w], -4.5, 4.5, &mut rng), rand_u([b, 8, h, w], -1.5, 1.5, &mut rng));
            check_summary(dev, (&xc, &uc), rm, dts, tols);
        }
    }
    let (xc, uc) = (rand_u([2, 64, 4, 5], -3.0, 3.0, &mut rng), rand_u([2, 8, 4, 5], -1.0, 1.0, &mut rng));
    let (xsrc, xv) = nc_leaf_t(&xc, 2, 3, dev);
    let (yg, xr) = (fdr_s(&xv, 16, DType::F32), cpu_leaf(&xc));
    let yr = summary_ref(&xr, 16, DType::F32);
    close(&yg, &yr, 2e-5, "sum nc fwd");
    let gg = yg.backward_with(&nc_view_t(&uc, 2, 3, dev)).unwrap();
    let gr = yr.backward_with(&uc).unwrap();
    close(&gg.get(&xsrc).unwrap().transpose(2, 3).unwrap(), gr.get(&xr).unwrap(), 2e-5, "sum nc bwd");
    assert!(try_fdr_summary(&xc.clone().requires_grad_(), 16, DType::F32).unwrap().is_none());

    // 2. fdr_film_silu parity (dtypes + shapes + determinism + non-contiguous + CPU/!f16).
    let f_modes: &[[DType; 4]] = if f16 {
        &[
            [DType::F32; 4],
            [DType::F16, DType::F32, DType::F32, DType::F16],
            [DType::F16; 4],
            [DType::F32, DType::F16, DType::F32, DType::F16],
        ]
    } else {
        &[[DType::F32; 4]]
    };
    for &dts in f_modes {
        let f32_all = dts == [DType::F32; 4];
        let tols = if f32_all { (2e-5, 5e-4) } else { (3e-3, 5e-2) };
        for &(b, c, h, w) in &[(2usize, 7usize, 5usize, 7usize), (8, 16, 32, 32)] {
            let ins = [
                rand_u([b, c, h, w], -3.0, 3.0, &mut rng),
                rand_u([c], -2.0, 2.0, &mut rng),
                rand_u([c], -1.0, 1.0, &mut rng),
                rand_u([b, c, h, w], -1.0, 1.0, &mut rng),
            ];
            let (dg, db) = check_film(dev, ins.each_ref(), dts, tols);
            if h == 32 && f32_all {
                let (dg2, db2) = check_film(dev, ins.each_ref(), dts, tols);
                assert_eq!((f32_bits(&dg), f32_bits(&db)), (f32_bits(&dg2), f32_bits(&db2)));
            }
        }
    }
    let (hc, gc, bc, fuc) = (
        rand_u([2, 6, 4, 5], -2.0, 2.0, &mut rng),
        rand_u([6], -1.0, 1.0, &mut rng),
        rand_u([6], -0.5, 0.5, &mut rng),
        rand_u([2, 6, 4, 5], -1.0, 1.0, &mut rng),
    );
    let ((hs, hv), (gs, gv), (bs, bv)) =
        (nc_leaf_t(&hc, 2, 3, dev), nc_pad_leaf(&gc, 0, 2, dev), nc_pad_leaf(&bc, 0, 3, dev));
    let [hr, gr_l, br] = [&hc, &gc, &bc].map(cpu_leaf);
    let (yf, yfr) = (fdr_f(&hv, &gv, &bv), film_ref(&hr, &gr_l, &br));
    let (gf, gfr) =
        (yf.backward_with(&nc_view_t(&fuc, 2, 3, dev)).unwrap(), yfr.backward_with(&fuc).unwrap());
    close(&yf, &yfr, 2e-5, "film nc");
    close(&gf.get(&hs).unwrap().transpose(2, 3).unwrap(), gfr.get(&hr).unwrap(), 2e-5, "film nc dh");
    close(&gf.get(&gs).unwrap().narrow(0, 2, 6).unwrap(), gfr.get(&gr_l).unwrap(), 5e-5, "film nc dg");
    close(&gf.get(&bs).unwrap().narrow(0, 3, 6).unwrap(), gfr.get(&br).unwrap(), 5e-5, "film nc db");
    assert!(try_fdr_film_silu(&hr, &gr_l, &br).unwrap().is_none());

    if let Some((dnf, cnf)) = private_no_f16_dev() {
        for dt in [DType::F32, DType::F16] {
            let t = if dt == DType::F32 { 2e-5 } else { 3e-3 };
            check_summary(dnf, (&xc, &uc), 16, (dt, dt, dt), (t, t));
        }
        let [hg, gg, bg] = [&hc, &gc, &bc].map(|t| leaf(t, dnf, DType::F32));
        let (ynf, yr) = (fdr_f(&hg, &gg, &bg), film_ref(&hr, &gr_l, &br));
        close(&ynf, &yr, 2e-5, "!f16 film");
        let (gnf, grf) =
            (ynf.sum_all().unwrap().backward().unwrap(), yr.sum_all().unwrap().backward().unwrap());
        check_grad(&gnf, &grf, &hg, &hr, 2e-5, 2e-5, "!f16 dh");
        check_named_grads(&gnf, &grf, &[("dg", &gg, &gr_l), ("db", &bg, &br)], 1e-4, 1e-4, "!f16");
        let h16 = to_dev(&hc, dnf, DType::F16);
        assert!(try_fdr_film_silu(&h16, &gg, &bg).unwrap().is_none());
        assert_registered(&cnf, "fdr !f16");
    }

    // 3. GPU finite-difference checks.
    for rm in [4usize, 16] {
        let x = dev_unif([1, 4 * rm, 2, 3], -2.5, 2.5, dev, DType::F32, &mut rng);
        let w = to_dev(&Tensor::randn([1, 8, 2, 3], 0.0, 1.0, &mut rng), dev, DType::F32);
        gpu_finite_diff_sampled(
            &[x],
            |v| fdr_s(&v[0], rm, DType::F32).mul(&w).unwrap(),
            Some(64),
            2e-3,
            "sum fd",
        );
    }
    let ins = [
        dev_unif([1, 3, 2, 3], -2.5, 2.5, dev, DType::F32, &mut rng),
        dev_unif([3], -1.5, 1.5, dev, DType::F32, &mut rng),
        dev_unif([3], -1.0, 1.0, dev, DType::F32, &mut rng),
    ];
    let wf = to_dev(&Tensor::randn([1, 3, 2, 3], 0.0, 1.0, &mut rng), dev, DType::F32);
    gpu_finite_diff_check(&ins, |v| fdr_f(&v[0], &v[1], &v[2]).mul(&wf).unwrap(), 2e-3, "film fd");

    // 4. Dispatch collapse, ForwardPlans replay, and tape VRAM savings.
    let dt = if f16 { DType::F16 } else { DType::F32 };
    let xd = dev_unif([2, 64, 16, 16], -2.0, 2.0, dev, dt, &mut rng).requires_grad_();
    let ys = assert_ops(&ctx, &["fdr_summary"], "sum fwd", || fdr_s(&xd, 16, dt));
    let up_s = full_on([2, 8, 16, 16], 1.0, dt, dev);
    assert_ops(&ctx, &["fdr_summary_bwd"], "sum bwd", || ys.backward_with(&up_s).unwrap());
    let hd = dev_unif([2, 32, 16, 16], -2.0, 2.0, dev, dt, &mut rng).requires_grad_();
    let (gd, bd) = (
        dev_unif([32], -0.5, 0.5, dev, DType::F32, &mut rng).requires_grad_(),
        dev_unif([32], -0.5, 0.5, dev, DType::F32, &mut rng).requires_grad_(),
    );
    let yf = assert_ops(&ctx, &["fdr_film_silu_fwd"], "film fwd", || fdr_f(&hd, &gd, &bd));
    let up_f = full_on([2, 32, 16, 16], 1.0, dt, dev);
    assert_ops(&ctx, &["fdr_film_silu_bwd_dx_part", "fdr_film_silu_bwd_reduce"], "film bwd", || {
        yf.backward_with(&up_f).unwrap()
    });

    let (xp, hp, gp, bp) = (xd.detach(), hd.detach(), gd.detach(), bd.detach());
    let (ds, df) = with_no_grad(|| (fdr_s(&xp, 16, dt), fdr_f(&hp, &gp, &bp)));
    check_replay(&ctx, 2, &[&ds, &df], |plans| {
        plans.run(&[33], &xp, &|f| [&hp, &gp, &bp].into_iter().for_each(f), |i| {
            Ok(vec![try_fdr_summary(i, 16, dt)?.unwrap(), try_fdr_film_silu(&hp, &gp, &bp)?.unwrap()])
        })
    });
    let (bx, hv, gv, bv) = (
        dev_unif([8, 64, 40, 40], -2.0, 2.0, dev, dt, &mut rng).requires_grad_(),
        dev_unif([8, 64, 40, 40], -2.0, 2.0, dev, dt, &mut rng).requires_grad_(),
        dev_unif([64], -0.5, 0.5, dev, DType::F32, &mut rng).requires_grad_(),
        dev_unif([64], -0.5, 0.5, dev, DType::F32, &mut rng).requires_grad_(),
    );
    assert_vram_less(
        &ctx,
        3,
        "fdr VRAM",
        || (fdr_s(&bx, 16, dt), fdr_f(&hv, &gv, &bv)),
        || (summary_ref(&bx, 16, dt), film_ref(&hv, &gv, &bv)),
    );
    assert_registered(&ctx, "fdr summary+film");
}

#[test]
fn fdr_train_extremes_partial_scaler_and_poison() {
    let _poison = PoisonGuard::enable();
    let Some((dev, ctx)) = private_dev_with_buffers(6) else { return };

    // 1. Extreme logits / NaN / Inf for summary & film.
    let (mut xd, mut ud) = (vec![0.5f32; 128], vec![0.75f32; 64]);
    (xd[8], xd[16], xd[1], xd[9], xd[18], xd[3]) =
        (f32::NEG_INFINITY, 1.5, 500.0, -500.0, f32::NAN, f32::INFINITY);
    (0..4).for_each(|k| xd[k * 8 + 4] = f32::NEG_INFINITY);
    (ud[13], ud[46], ud[15], ud[55]) = (f32::NAN, f32::NAN, f32::INFINITY, f32::NEG_INFINITY);
    let (xc, uc) =
        (Tensor::from_vec(xd, [1, 16, 2, 4]).unwrap(), Tensor::from_vec(ud, [1, 8, 2, 4]).unwrap());
    let (xr, xg) = (cpu_leaf(&xc), leaf(&xc, dev, DType::F32));
    let (yr, yg) = (summary_ref(&xr, 4, DType::F32), fdr_s(&xg, 4, DType::F32));
    assert_nan_pattern_matches(&yg, &yr, 2e-5, 2e-5, "sum ext fwd");
    check_nan_grads(
        &yg.backward_with(&to_dev(&uc, dev, DType::F32)).unwrap(),
        &yr.backward_with(&uc).unwrap(),
        &[(&xg, &xr)],
        2e-5,
        "sum ext bwd",
    );

    let mut hd = vec![0.5f32; 36];
    hd[..4].copy_from_slice(&[500.0, -500.0, 25.0, -25.0]);
    (hd[4], hd[8], hd[9]) = (f32::NAN, f32::INFINITY, f32::NEG_INFINITY);
    let gd = vec![0.3f32, 0.2, 0.5, 50.0, -50.0, 0.4, f32::NAN, f32::INFINITY, f32::NEG_INFINITY];
    let bd = vec![0.1f32, -0.2, 0.0, 0.5, -0.5, 0.2, 0.1, 0.25, -0.35];
    let mut fud = vec![1.25f32; 36];
    (fud[13], fud[20]) = (f32::NAN, f32::INFINITY);
    let fug = gpu_vec(fud, [1, 9, 2, 2], dev, DType::F32);
    let mk = || {
        (
            leaf_vec(hd.clone(), [1, 9, 2, 2], dev, DType::F32),
            leaf_vec(gd.clone(), [9], dev, DType::F32),
            leaf_vec(bd.clone(), [9], dev, DType::F32),
        )
    };
    let ((hr, gr, br), (hg, gg, bg)) = (mk(), mk());
    let (yfr, yfg) = (film_ref(&hr, &gr, &br), fdr_f(&hg, &gg, &bg));
    let (gfr, gfg) = (yfr.backward_with(&fug).unwrap(), yfg.backward_with(&fug).unwrap());
    assert_nan_pattern_matches(&yfg, &yfr, 2e-5, 2e-5, "film ext y");
    check_nan_grads(&gfg, &gfr, &[(&hg, &hr)], 2e-5, "film ext dh");
    check_nan_grads(&gfg, &gfr, &[(&gg, &gr), (&bg, &br)], 5e-5, "film ext dgb");

    // 2. Partial requires_grad subsets + DeviceMismatch + ModifiedInPlace + zero-dim + GradScaler.
    let mut rng = Rng::seed(3340);
    let (hc, gc, bc, uc) = (
        rand_u([2, 8, 4, 4], -1.5, 1.5, &mut rng),
        rand_u([8], -0.8, 0.8, &mut rng),
        rand_u([8], -0.4, 0.4, &mut rng),
        rand_u([2, 8, 4, 4], -1.0, 1.0, &mut rng),
    );
    let [hr, gr_l, br] = [&hc, &gc, &bc].map(cpu_leaf);
    let (gref, upg) = (film_ref(&hr, &gr_l, &br).backward_with(&uc).unwrap(), to_dev(&uc, dev, DType::F32));
    for (rh, rg, rb) in
        [(true, false, false), (false, true, true), (true, true, false), (false, false, false)]
    {
        let (ht, gt, bt) = (
            maybe_leaf(&hc, dev, DType::F32, rh),
            maybe_leaf(&gc, dev, DType::F32, rg),
            maybe_leaf(&bc, dev, DType::F32, rb),
        );
        let out = fdr_f(&ht, &gt, &bt);
        if !(rh || rg || rb) {
            assert!(!out.requires_grad());
            continue;
        }
        let want: &[&str] = if rh && !rg && !rb {
            &["fdr_film_silu_bwd_dx_part"]
        } else {
            &["fdr_film_silu_bwd_dx_part", "fdr_film_silu_bwd_reduce"]
        };
        let gs = assert_ops(&ctx, want, "film part", || out.backward_with(&upg).unwrap());
        assert_eq!((gs.get(&ht).is_some(), gs.get(&gt).is_some(), gs.get(&bt).is_some()), (rh, rg, rb));
        if rh {
            check_grad(&gs, &gref, &ht, &hr, 2e-5, 2e-5, "part dh");
        }
        if rg {
            check_grad(&gs, &gref, &gt, &gr_l, 5e-5, 5e-5, "part dg");
        }
        if rb {
            check_grad(&gs, &gref, &bt, &br, 5e-5, 5e-5, "part db");
        }
    }

    let x1 = dev_unif([1, 16, 2, 2], -1.0, 1.0, dev, DType::F32, &mut rng).requires_grad_();
    let h1 = dev_unif([1, 4, 2, 2], -1.0, 1.0, dev, DType::F32, &mut rng).requires_grad_();
    let (g1, b1) = (
        dev_unif([4], -0.5, 0.5, dev, DType::F32, &mut rng).requires_grad_(),
        dev_unif([4], -0.5, 0.5, dev, DType::F32, &mut rng).requires_grad_(),
    );
    assert!(matches!(
        fdr_s(&x1, 4, DType::F32).backward_with(&Tensor::ones([1, 8, 2, 2])),
        Err(CoreError::DeviceMismatch { .. })
    ));
    assert!(matches!(
        try_fdr_film_silu(&h1, &Tensor::zeros([4]), &b1),
        Err(CoreError::DeviceMismatch { .. })
    ));
    assert_modified_in_place(&x1, &fdr_s(&x1, 4, DType::F32).sum_all().unwrap());
    assert_modified_in_place(&h1, &fdr_f(&h1, &g1, &b1).sum_all().unwrap());

    let (zh, zg, zb, zu) = (
        zeros_on([0, 4, 2, 2], DType::F32, dev).requires_grad_(),
        leaf_vec(vec![0.1, -0.2, 0.3, 0.0], [4], dev, DType::F32),
        zeros_on([4], DType::F32, dev).requires_grad_(),
        zeros_on([0, 4, 2, 2], DType::F32, dev),
    );
    let zgs = fdr_f(&zh, &zg, &zb).backward_with(&zu).unwrap();
    assert_eq!((f32s(zgs.get(&zg).unwrap()), f32s(zgs.get(&zb).unwrap())), (vec![0.0; 4], vec![0.0; 4]));
    if ctx.caps().shader_f16 {
        let x16 = dev_unif([2, 64, 4, 4], -1.0, 1.0, dev, DType::F16, &mut rng).requires_grad_();
        let g16 = fdr_s(&x16, 16, DType::F16)
            .backward_with(&full_on([2, 8, 4, 4], 16_384.0, DType::F16, dev))
            .unwrap();
        assert_all_finite(g16.get(&x16).unwrap(), "sum scaler");
        let h16 = dev_unif([2, 8, 4, 4], -0.5, 0.5, dev, DType::F16, &mut rng).requires_grad_();
        let (gf, bf) = (
            dev_unif([8], -0.5, 0.5, dev, DType::F32, &mut rng).requires_grad_(),
            dev_unif([8], -0.5, 0.5, dev, DType::F32, &mut rng).requires_grad_(),
        );
        let gsf =
            fdr_f(&h16, &gf, &bf).backward_with(&full_on([2, 8, 4, 4], 1024.0, DType::F16, dev)).unwrap();
        [&h16, &gf, &bf].into_iter().for_each(|t| assert_all_finite(gsf.get(t).unwrap(), "film scaler"));
    }
    assert_registered(&ctx, "fdr edges");
}

fn edge_ref(
    feat: &[f32],
    off: &[f32],
    up: &[f32],
    [b, ce, h, w]: [usize; 4],
    co: usize,
    sc: f32,
) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
    let hw = h * w;
    let (mut out, mut df, mut doff) =
        (vec![0.0f32; b * 4 * ce * hw], vec![0.0f64; b * ce * hw], vec![0.0f32; b * co * hw]);
    for bi in 0..b {
        for side in 0..4 {
            let (hor, sgn) = (side == 0 || side == 2, if side < 2 { -1.0f32 } else { 1.0f32 });
            let lim = if hor { w - 1 } else { h - 1 };
            let mc = lim as f32;
            for (y, x) in (0..h).flat_map(|y| (0..w).map(move |x| (y, x))) {
                let (p, oi) = (y * w + x, (bi * co + side) * hw + y * w + x);
                let d = off[oi] * sc;
                if d.is_nan() {
                    (0..ce).for_each(|c| out[((bi * 4 + side) * ce + c) * hw + p] = f32::NAN);
                    doff[oi] = f32::NAN;
                    continue;
                }
                let raw = (if hor { x } else { y }) as f32 + sgn * d;
                let u = raw.clamp(0.0, mc);
                let c0 = (u.floor() as usize).min(lim);
                let (c1, w1) = ((c0 + 1).min(lim), u - c0 as f32);
                let w0 = 1.0 - w1;
                let (p0, p1) = if hor { (y * w + c0, y * w + c1) } else { (c0 * w + x, c1 * w + x) };
                let (inb, mut acc) = (raw > 0.0 && raw < mc, 0.0f64);
                for c in 0..ce {
                    let (fc, out_i) = ((bi * ce + c) * hw, ((bi * 4 + side) * ce + c) * hw + p);
                    let (v0, v1, g) = (feat[fc + p0], feat[fc + p1], up[out_i]);
                    out[out_i] = if w1 == 0.0 { v0 } else { w0 * v0 + w1 * v1 };
                    df[fc + p0] += f64::from(g * w0);
                    if w1 != 0.0 {
                        df[fc + p1] += f64::from(g * w1);
                    }
                    if inb {
                        acc += f64::from(g) * f64::from(v1 - v0);
                    }
                }
                doff[oi] = if inb { (acc * f64::from(sgn * sc)) as f32 } else { 0.0 };
            }
        }
    }
    (out, df.into_iter().map(|v| v as f32).collect(), doff)
}

#[test]
fn fdr_edge_sample_diff_parity_edges_plans_and_nof16() {
    let _poison = PoisonGuard::enable();
    let Some((dev, ctx)) = private_dev_with_buffers(5) else { return };
    let (mut rng, f16) = (Rng::seed(4420), ctx.caps().shader_f16);
    let combos: &[(DType, DType, DType)] = if f16 {
        &[
            (DType::F32, DType::F32, DType::F32),
            (DType::F16, DType::F16, DType::F16),
            (DType::F16, DType::F32, DType::F16),
            (DType::F32, DType::F16, DType::F32),
        ]
    } else {
        &[(DType::F32, DType::F32, DType::F32)]
    };
    for &(fd, od, ud) in combos {
        let (ft, dft, dot) = if (fd, od, ud) == (DType::F32, DType::F32, DType::F32) {
            (2e-5, 4e-5, 4e-5)
        } else {
            (3e-3, 3e-2, 8e-2)
        };
        for &(b, ce, h, w, co, sc) in
            &[(2usize, 8usize, 6usize, 7usize, 4usize, 1.0f32), (2, 16, 5, 4, 8, 15.0)]
        {
            let (fc, oc, uc) = (
                rand_u([b, ce, h, w], -1.5, 1.5, &mut rng),
                rand_u([b, co, h, w], -0.2, 1.2, &mut rng),
                rand_u([b, 4 * ce, h, w], -1.0, 1.0, &mut rng),
            );
            let (wf, wdf, wdo) = edge_ref(
                &f32s(&rounded(&fc, fd)),
                &f32s(&rounded(&oc, od)),
                &f32s(&rounded(&uc, ud)),
                [b, ce, h, w],
                co,
                sc,
            );
            let (fg, og) = (leaf(&fc, dev, fd), leaf(&oc, dev, od));
            let yg = fdr_e(&fg, &og, sc);
            assert_eq!((yg.dtype(), yg.dims()), (fd, &[b, 4 * ce, h, w][..]));
            let gg = yg.backward_with(&to_dev(&uc, dev, ud)).unwrap();
            let (dfg, dog) = (gg.get(&fg).unwrap(), gg.get(&og).unwrap());
            assert_eq!((dfg.dtype(), dog.dtype()), (fd, od));
            assert_slice_close(&f32s(&yg), &wf, ft, ft, "edge fwd");
            assert_slice_close(&f32s(dfg), &wdf, dft, dft, "edge df");
            assert_slice_close(&f32s(dog), &wdo, dot, dot, "edge do");
        }
    }

    let fc = rand_u([2, 4, 4, 5], -1.0, 1.0, &mut rng);
    let oc = Tensor::from_vec(
        (0..160).map(|_| rng.uniform(0.0, 3.0).floor() + rng.uniform(0.2, 0.8)).collect(),
        [2, 4, 4, 5],
    )
    .unwrap();
    let uc = rand_u([2, 16, 4, 5], -0.8, 0.8, &mut rng);
    let (wf, wdf, wdo) = edge_ref(&f32s(&fc), &f32s(&oc), &f32s(&uc), [2, 4, 4, 5], 4, 1.0);
    let ((ft, fv), (ot, ov)) = (nc_leaf_t(&fc, 2, 3, dev), nc_leaf_t(&oc, 2, 3, dev));
    let ync = fdr_e(&fv, &ov, 1.0);
    let gnc = ync.backward_with(&nc_view_t(&uc, 2, 3, dev)).unwrap();
    assert_slice_close(&f32s(&ync), &wf, 2e-5, 2e-5, "nc fwd");
    assert_slice_close(&f32s(&gnc.get(&ft).unwrap().transpose(2, 3).unwrap()), &wdf, 3e-5, 3e-5, "nc df");
    assert_slice_close(&f32s(&gnc.get(&ot).unwrap().transpose(2, 3).unwrap()), &wdo, 3e-5, 3e-5, "nc do");

    let (fl, ol, ug) = (leaf(&fc, dev, DType::F32), leaf(&oc, dev, DType::F32), to_dev(&uc, dev, DType::F32));
    let gf = fdr_e(&fl, &ol.detach(), 1.0).backward_with(&ug).unwrap();
    assert!(gf.get(&ol).is_none());
    assert_slice_close(&f32s(gf.get(&fl).unwrap()), &wdf, 3e-5, 3e-5, "f-only");
    let go = fdr_e(&fl.detach(), &ol, 1.0).backward_with(&ug).unwrap();
    assert!(go.get(&fl).is_none());
    assert_slice_close(&f32s(go.get(&ol).unwrap()), &wdo, 3e-5, 3e-5, "o-only");
    gpu_finite_diff_sampled(
        &[fl.clone(), ol.clone()],
        |x| fdr_e(&x[0], &x[1], 1.0).mul(&ug).unwrap(),
        Some(24),
        1e-2,
        "edge fd",
    );
    assert_modified_in_place(&fl, &fdr_e(&fl, &ol, 1.0).sum_all().unwrap());
    assert!(matches!(try_fdr_edge_sample(&fl, &oc, 1.0), Err(CoreError::DeviceMismatch { .. })));

    let (mut onan, mut unan) = (vec![0.3f32; 16], vec![1.0f32; 32]);
    (onan[1], unan[1]) = (f32::NAN, f32::NAN);
    let (ong, fng) = (
        leaf_vec(onan, [1, 4, 2, 2], dev, DType::F32),
        dev_unif([1, 2, 2, 2], -1.0, 1.0, dev, DType::F32, &mut rng).requires_grad_(),
    );
    let yng = fdr_e(&fng, &ong, 1.0);
    let ynv = f32s(&yng);
    assert!(ynv[1].is_nan() && ynv[5].is_nan() && ynv[0].is_finite());
    assert!(
        f32s(yng.backward_with(&full_on([1, 8, 2, 2], 1.0, DType::F32, dev)).unwrap().get(&ong).unwrap())[1]
            .is_nan()
    );
    let ocl = leaf_vec(vec![0.4f32; 16], [1, 4, 2, 2], dev, DType::F32);
    let gun = fdr_e(&fng, &ocl, 1.0).backward_with(&gpu_vec(unan, [1, 8, 2, 2], dev, DType::F32)).unwrap();
    let (dfu, dou) = (f32s(gun.get(&fng).unwrap()), f32s(gun.get(&ocl).unwrap()));
    assert!(
        dfu[0].is_nan() && dfu[1].is_nan() && dfu[4].is_finite() && dou[1].is_nan() && dou[2].is_finite()
    );

    let (zf, zo) = (
        zeros_on([1, 0, 2, 2], DType::F32, dev).requires_grad_(),
        dev_unif([1, 4, 2, 2], 0.0, 1.0, dev, DType::F32, &mut rng).requires_grad_(),
    );
    let zy = fdr_e(&zf, &zo, 1.0);
    assert_eq!(
        (
            zy.dims(),
            f32s(zy.backward_with(&zeros_on([1, 0, 2, 2], DType::F32, dev)).unwrap().get(&zo).unwrap())
        ),
        (&[1, 0, 2, 2][..], vec![0.0; 16])
    );

    if let Some((nfd, nfc)) = private_no_f16_dev() {
        let (f16t, o16t) = (leaf(&fc, nfd, DType::F16), leaf(&oc, nfd, DType::F16));
        let y16 = fdr_e(&f16t, &o16t, 1.0);
        let g16 = y16.backward_with(&to_dev(&uc, nfd, DType::F16)).unwrap();
        assert_slice_close(&f32s(&y16), &wf, 3e-3, 3e-3, "!f16 edge");
        assert_slice_close(&f32s(g16.get(&f16t).unwrap()), &wdf, 3e-2, 3e-2, "!f16 df");
        assert_slice_close(&f32s(g16.get(&o16t).unwrap()), &wdo, 8e-2, 8e-2, "!f16 do");
        assert_registered(&nfc, "edge !f16");
    }

    drop(_poison);
    let _lk = TEST_LOCK.read().unwrap();
    let dt = if f16 { DType::F16 } else { DType::F32 };
    let fd = dev_unif([2, 8, 8, 8], -1.0, 1.0, dev, dt, &mut rng).requires_grad_();
    let od = dev_unif([2, 8, 8, 8], 0.0, 1.0, dev, dt, &mut rng).requires_grad_();
    let yd = assert_ops(&ctx, &["fdr_edge_sample_fwd"], "edge fwd", || fdr_e(&fd, &od, 15.0));
    let up_e = full_on([2, 32, 8, 8], 1.0, dt, dev);
    assert_ops(&ctx, &["fdr_edge_sample_bwd", "fdr_edge_feat_bwd"], "edge bwd", || {
        yd.backward_with(&up_e).unwrap()
    });
    let (fdn, odn) = (fd.detach(), od.detach());
    let yng = with_no_grad(|| fdr_e(&fdn, &odn, 15.0));
    check_replay(&ctx, 1, &[&yng], |plans| {
        plans.run(&[44], &fdn, &|f| f(&odn), |i| Ok(vec![try_fdr_edge_sample(i, &odn, 15.0)?.unwrap()]))
    });
    assert_registered(&ctx, "fdr_edge");
}
