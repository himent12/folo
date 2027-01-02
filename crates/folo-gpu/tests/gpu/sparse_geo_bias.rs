//! GPU integration tests for differentiable fused pairwise geometric relation bias (`try_sparse_geo_bias`).

use folo_core::rng::Rng;
use folo_core::{DType, Device, Error as CoreError, Tensor, with_no_grad};
use folo_gpu::try_sparse_geo_bias;

use super::{
    PoisonGuard, PreflightCapGuard, TEST_LOCK, assert_deterministic, assert_modified_in_place,
    assert_nan_pattern_matches, assert_ops, assert_registered, assert_slice_close, assert_vram_less,
    check_grad, check_named_grads, check_nan_grads, check_replay, check_unscaled_grads, cpu_leaf, dev_unif,
    f32_bits, f32s, full_on, gpu_finite_diff_sampled, leaf, leaf_vec, maybe_leaf, maybe_leaf_cpu, nc_leaf_t,
    nc_pad_leaf, nc_view_t, private_dev_with_buffers, private_no_f16_dev, rand_u, rounded, to_dev, to_f32_t,
    trace_ops, zeros_on,
};

fn geo(boxes: &Tensor, w1: &Tensor, b1: &Tensor, w2: &Tensor) -> Tensor {
    try_sparse_geo_bias(boxes, w1, b1, w2).unwrap().unwrap()
}

fn unfused_geo(boxes: &Tensor, w1: &Tensor, b1: &Tensor, w2: &Tensor, max_rows: usize) -> Tensor {
    let ((b, n, _), (heads, _)) = (boxes.dims3().unwrap(), w2.dims2().unwrap());
    let [x1, y1, x2, y2] = [0, 1, 2, 3].map(|k| boxes.narrow(2, k, 1).unwrap().reshape([b, n]).unwrap());
    let (cx, cy) =
        (x1.add(&x2).unwrap().mul_scalar(0.5).unwrap(), y1.add(&y2).unwrap().mul_scalar(0.5).unwrap());
    let (bw, bh) = (
        x2.sub(&x1).unwrap().maximum_scalar(1e-3).unwrap(),
        y2.sub(&y1).unwrap().maximum_scalar(1e-3).unwrap(),
    );
    let (u2, u1) = (|t: &Tensor| t.unsqueeze(2).unwrap(), |t: &Tensor| t.unsqueeze(1).unwrap());
    let ad =
        |t: &Tensor| u2(t).sub(&u1(t)).unwrap().square().unwrap().add_scalar(1e-6).unwrap().sqrt().unwrap();
    let g0 = ad(&cx).div(&u2(&bw)).unwrap().add_scalar(1e-3).unwrap().log().unwrap();
    let g1 = ad(&cy).div(&u2(&bh)).unwrap().add_scalar(1e-3).unwrap().log().unwrap();
    let g2 = u1(&bw).div(&u2(&bw)).unwrap().clamp(1e-4, 1e4).unwrap().log().unwrap();
    let g3 = u1(&bh).div(&u2(&bh)).unwrap().clamp(1e-4, 1e4).unwrap().log().unwrap();
    let iw =
        u2(&x2).minimum(&u1(&x2)).unwrap().sub(&u2(&x1).maximum(&u1(&x1)).unwrap()).unwrap().relu().unwrap();
    let ih =
        u2(&y2).minimum(&u1(&y2)).unwrap().sub(&u2(&y1).maximum(&u1(&y1)).unwrap()).unwrap().relu().unwrap();
    let (inter, area) = (iw.mul(&ih).unwrap(), bw.mul(&bh).unwrap());
    let union = u2(&area).add(&u1(&area)).unwrap().sub(&inter).unwrap().maximum_scalar(1e-6).unwrap();
    let gf = Tensor::stack(&[&g0, &g1, &g2, &g3, &inter.div(&union).unwrap()], 3)
        .unwrap()
        .reshape([b * n * n, 5])
        .unwrap();
    let (w1t, b1f, w2t) = (to_f32_t(w1).t().unwrap(), to_f32_t(b1), to_f32_t(w2).t().unwrap());
    let mlp = |x: &Tensor| x.matmul(&w1t).unwrap().add(&b1f).unwrap().silu().unwrap().matmul(&w2t).unwrap();
    let (tot, step) = (b * n * n, max_rows.max(1));
    let out = if tot <= step {
        mlp(&gf)
    } else {
        let ps: Vec<_> = (0..tot)
            .step_by(step)
            .map(|s| mlp(&gf.narrow(0, s, step.min(tot - s)).unwrap().contiguous().unwrap()))
            .collect();
        Tensor::cat(&ps, 0).unwrap()
    };
    out.reshape([b, n, n, heads]).unwrap().transpose(2, 3).unwrap().transpose(1, 2).unwrap()
}

fn make_boxes(b: usize, n: usize, rng: &mut Rng) -> Tensor {
    let mut v = Vec::with_capacity(b * n * 4);
    for idx in 0..b * n {
        let bx = match idx % 11 {
            0 => [0.0, 0.0, 0.0, 0.0],
            1 => [50.0, 40.0, 42.0, 35.0],
            2 | 3 => [12.0, 18.0, 64.0, 82.0],
            4 => [0.0, 0.0, 640.0, 640.0],
            5 => [310.0, 310.0, 310.01, 310.01],
            6 => [520.0, 520.0, 600.0, 620.0],
            7 => [12.0, 100.0, 64.0, 140.0],
            _ => {
                let (x1, y1) = (rng.uniform(0.0, 520.0), rng.uniform(0.0, 520.0));
                [x1, y1, (x1 + rng.uniform(4.0, 180.0)).min(640.0), (y1 + rng.uniform(4.0, 180.0)).min(640.0)]
            }
        };
        v.extend_from_slice(&bx);
    }
    Tensor::from_vec(v, [b, n, 4]).unwrap()
}

fn rand_params(h: usize, p: usize, rng: &mut Rng) -> (Tensor, Tensor, Tensor) {
    (rand_u([h, 5], -0.4, 0.4, rng), rand_u([h], -0.25, 0.25, rng), rand_u([p, h], -0.4, 0.4, rng))
}

#[test]
fn sparse_geo_bias_parity_dtypes_shapes_noncontig_and_nof16() {
    let _lk = TEST_LOCK.read().unwrap();
    let Some((dev, ctx)) = private_dev_with_buffers(6) else { return };
    let (mut rng, f16) = (Rng::seed(7210), ctx.caps().shader_f16);

    let check = |d: Device,
                 [b, n, h, p]: [usize; 4],
                 gb: bool,
                 dts @ [w1d, b1d, w2d, ud]: [DType; 4],
                 rng: &mut Rng| {
        let (bxc, (w1c, b1c, w2c)) = (make_boxes(b, n, rng), rand_params(h, p, rng));
        let us = 1.0 / ((b * n) as f32).sqrt();
        let uc = rand_u([b, p, n, n], -us, us, rng);
        let rd = if n >= 300 { d } else { Device::Cpu };
        let mkr = |t: &Tensor, dt, req| {
            let r = rounded(t, dt);
            if rd.is_cpu() { maybe_leaf_cpu(&r, req) } else { maybe_leaf(&r, rd, DType::F32, req) }
        };
        let (br, w1r, b1r, w2r) =
            (mkr(&bxc, DType::F32, gb), mkr(&w1c, w1d, true), mkr(&b1c, b1d, true), mkr(&w2c, w2d, true));
        let yr = unfused_geo(&br, &w1r, &b1r, &w2r, 65_520);
        let ur = rounded(&uc, ud);
        let gr = yr.backward_with(&if rd.is_cpu() { ur } else { to_dev(&ur, rd, DType::F32) }).unwrap();
        let (bg, w1g, b1g, w2g) =
            (maybe_leaf(&bxc, d, DType::F32, gb), leaf(&w1c, d, w1d), leaf(&b1c, d, b1d), leaf(&w2c, d, w2d));
        let yg = geo(&bg, &w1g, &b1g, &w2g);
        assert_eq!((yg.dtype(), yg.dims()), (DType::F32, &[b, p, n, n][..]));
        let gg = yg.backward_with(&to_dev(&uc, d, ud)).unwrap();
        assert_eq!(gg.get(&bg).is_some(), gb);
        assert_eq!(
            (gg.get(&w1g).unwrap().dtype(), gg.get(&b1g).unwrap().dtype(), gg.get(&w2g).unwrap().dtype()),
            (w1d, b1d, w2d)
        );
        let (ft, dbt, dpt) = if dts == [DType::F32; 4] { (5e-5, 5e-4, 2e-3) } else { (1e-4, 2e-3, 5e-2) };
        assert_slice_close(&f32s(&yg), &f32s(&yr), ft, ft, "sgb fwd");
        if gb {
            check_grad(&gg, &gr, &bg, &br, dbt, dbt, "sgb db");
        }
        check_named_grads(
            &gg,
            &gr,
            &[("w1", &w1g, &w1r), ("b1", &b1g, &b1r), ("w2", &w2g, &w2r)],
            dpt,
            dpt,
            "sgb",
        );
    };

    let combos: &[[DType; 4]] = if f16 {
        &[
            [DType::F32; 4],
            [DType::F16; 4],
            [DType::F16, DType::F32, DType::F16, DType::F32],
            [DType::F32, DType::F32, DType::F32, DType::F16],
        ]
    } else {
        &[[DType::F32; 4]]
    };
    let shapes = [
        ([1, 1, 16, 2], true),
        ([2, 17, 16, 3], true),
        ([1, 300, 16, 4], true),
        ([20, 20, 16, 4], false),
        ([1, 19, 24, 11], true),
        ([1, 9, 32, 32], true),
    ];
    for &dts in combos {
        for &(sh, gb) in &shapes {
            if dts == [DType::F32; 4] || (sh[1] <= 64 && sh[3] <= 12) {
                check(dev, sh, gb, dts, &mut rng);
            }
        }
    }

    let (bxc, (w1c, b1c, w2c), uc) = (
        make_boxes(2, 13, &mut rng),
        rand_params(16, 4, &mut rng),
        rand_u([2, 4, 13, 13], -0.2, 0.2, &mut rng),
    );
    let [br, w1r, b1r, w2r] = [&bxc, &w1c, &b1c, &w2c].map(cpu_leaf);
    let yr = unfused_geo(&br, &w1r, &b1r, &w2r, 65_520);
    let gr = yr.backward_with(&uc).unwrap();
    let (bs, bv) = nc_leaf_t(&Tensor::cat(&[&Tensor::zeros([1, 13, 4]), &bxc], 0).unwrap(), 1, 2, dev);
    let ((w1s, w1v), (b1s, b1v), (w2s, w2v)) =
        (nc_pad_leaf(&w1c, 0, 2, dev), nc_pad_leaf(&b1c, 0, 3, dev), nc_leaf_t(&w2c, 0, 1, dev));
    let ync = geo(&bv.narrow(0, 1, 2).unwrap(), &w1v, &b1v, &w2v);
    let gnc = ync.backward_with(&nc_view_t(&uc, 2, 3, dev)).unwrap();
    assert_slice_close(&f32s(&ync), &f32s(&yr), 5e-5, 5e-5, "nc fwd");
    assert_slice_close(
        &f32s(&gnc.get(&bs).unwrap().transpose(1, 2).unwrap().narrow(0, 1, 2).unwrap()),
        &f32s(gr.get(&br).unwrap()),
        5e-4,
        5e-4,
        "nc db",
    );
    assert_slice_close(
        &f32s(&gnc.get(&w1s).unwrap().narrow(0, 2, 16).unwrap()),
        &f32s(gr.get(&w1r).unwrap()),
        1e-3,
        1e-3,
        "nc w1",
    );
    assert_slice_close(
        &f32s(&gnc.get(&b1s).unwrap().narrow(0, 3, 16).unwrap()),
        &f32s(gr.get(&b1r).unwrap()),
        1e-3,
        1e-3,
        "nc b1",
    );
    assert_slice_close(
        &f32s(&gnc.get(&w2s).unwrap().t().unwrap()),
        &f32s(gr.get(&w2r).unwrap()),
        1e-3,
        1e-3,
        "nc w2",
    );

    assert!(try_sparse_geo_bias(&bxc, &w1c, &b1c, &w2c).unwrap().is_none());
    let bxg = to_dev(&bxc, dev, DType::F32);
    for (hb, pb) in [(33, 4), (16, 33), (0, 4)] {
        assert!(
            try_sparse_geo_bias(
                &bxg,
                &zeros_on([hb, 5], DType::F32, dev),
                &zeros_on([hb], DType::F32, dev),
                &zeros_on([pb, hb], DType::F32, dev)
            )
            .unwrap()
            .is_none()
        );
    }
    if let Some((nfd, nfc)) = private_no_f16_dev() {
        check(nfd, [2, 8, 16, 4], true, [DType::F16; 4], &mut rng);
        assert_registered(&nfc, "sgb !f16");
    }
    assert_registered(&ctx, "sgb parity");
}

#[test]
fn sparse_geo_bias_fd_edges_gradscaler_poison_partial_grads_and_determinism() {
    let _poison = PoisonGuard::enable();
    let Some((dev, ctx)) = private_dev_with_buffers(6) else { return };
    let mut rng = Rng::seed(7220);

    // 1. GPU FD check (staggered boxes avoid kinks).
    let mut bv = Vec::with_capacity(48);
    for k in 0..12 {
        let (x1, y1) =
            (10.0 + k as f32 * 3.7 + rng.uniform(0.3, 1.7), 12.0 + k as f32 * 3.33 + rng.uniform(0.3, 1.7));
        bv.extend_from_slice(&[x1, y1, x1 + rng.uniform(24.0, 45.0), y1 + rng.uniform(22.0, 43.0)]);
    }
    let ins = [
        leaf_vec(bv, [2, 6, 4], dev, DType::F32),
        dev_unif([8, 5], -0.4, 0.4, dev, DType::F32, &mut rng).requires_grad_(),
        dev_unif([8], -0.25, 0.25, dev, DType::F32, &mut rng).requires_grad_(),
        dev_unif([3, 8], -0.4, 0.4, dev, DType::F32, &mut rng).requires_grad_(),
    ];
    let wt = dev_unif([2, 3, 6, 6], -0.5, 0.5, dev, DType::F32, &mut rng);
    gpu_finite_diff_sampled(
        &ins,
        |x| geo(&x[0], &x[1], &x[2], &x[3]).mul(&wt).unwrap(),
        Some(24),
        1e-2,
        "sgb fd",
    );

    // 2. Partial grads, GradScaler, validation, MIP, NaN, zero-dim, overflow, preflight cap.
    let (bxc, (w1c, b1c, w2c), uc) = (
        make_boxes(2, 11, &mut rng),
        rand_params(16, 4, &mut rng),
        rand_u([2, 4, 11, 11], -0.2, 0.2, &mut rng),
    );
    let [br, w1r, b1r, w2r] = [&bxc, &w1c, &b1c, &w2c].map(cpu_leaf);
    let (gr, ug) = (
        unfused_geo(&br, &w1r, &b1r, &w2r, 65_520).backward_with(&uc).unwrap(),
        to_dev(&uc, dev, DType::F32),
    );
    for &[rb, rw1, rb1, rw2] in &[
        [true, false, false, false],
        [false, true, true, true],
        [true, false, false, true],
        [false, false, false, false],
    ] {
        let [bg, w1g, b1g, w2g] = [(&bxc, rb), (&w1c, rw1), (&b1c, rb1), (&w2c, rw2)]
            .map(|(t, r)| maybe_leaf(t, dev, DType::F32, r));
        let y = geo(&bg, &w1g, &b1g, &w2g);
        if !(rb || rw1 || rb1 || rw2) {
            assert!(!y.requires_grad());
            continue;
        }
        let gs = y.backward_with(&ug).unwrap();
        assert_eq!([&bg, &w1g, &b1g, &w2g].map(|t| gs.get(t).is_some()), [rb, rw1, rb1, rw2]);
        for (on, tol, g, r) in
            [(rb, 5e-4, &bg, &br), (rw1, 1e-3, &w1g, &w1r), (rb1, 1e-3, &b1g, &b1r), (rw2, 1e-3, &w2g, &w2r)]
        {
            if on {
                check_grad(&gs, &gr, g, r, tol, tol, "part");
            }
        }
    }

    let [bg, w1g, b1g, w2g] = [&bxc, &w1c, &b1c, &w2c].map(|t| leaf(t, dev, DType::F32));
    let gs = geo(&bg, &w1g, &b1g, &w2g).backward_with(&ug.mul_scalar(65536.0).unwrap()).unwrap();
    check_unscaled_grads(
        &gs,
        &gr,
        65536.0,
        &[("db", &bg, &br), ("w1", &w1g, &w1r), ("b1", &b1g, &b1r), ("w2", &w2g, &w2r)],
        1e-3,
        "gs",
    );
    assert!(matches!(try_sparse_geo_bias(&bg, &w1c, &b1g, &w2g), Err(CoreError::DeviceMismatch { .. })));
    let (bxb, bxn) = nc_pad_leaf(&bxc, 0, 1, dev);
    assert_modified_in_place(&bxb, &geo(&bxn, &w1g, &b1g, &w2g).sum_all().unwrap());
    assert_modified_in_place(&w1g, &geo(&bg, &w1g, &b1g, &w2g).sum_all().unwrap());

    let (bn, mut uv) = (make_boxes(1, 4, &mut rng), vec![0.25f32; 64]);
    uv[5] = f32::NAN;
    let un = Tensor::from_vec(uv, [1, 4, 4, 4]).unwrap();
    let ([bnr, w1nr, b1nr, w2nr], [bng, w1ng, b1ng, w2ng]) =
        ([&bn, &w1c, &b1c, &w2c].map(cpu_leaf), [&bn, &w1c, &b1c, &w2c].map(|t| leaf(t, dev, DType::F32)));
    let (ynr, yng) = (unfused_geo(&bnr, &w1nr, &b1nr, &w2nr, 65_520), geo(&bng, &w1ng, &b1ng, &w2ng));
    assert_nan_pattern_matches(&yng, &ynr, 5e-5, 5e-5, "nan fwd");
    check_nan_grads(
        &yng.backward_with(&to_dev(&un, dev, DType::F32)).unwrap(),
        &ynr.backward_with(&un).unwrap(),
        &[(&bng, &bnr), (&w1ng, &w1nr), (&b1ng, &b1nr), (&w2ng, &w2nr)],
        1e-3,
        "nan bwd",
    );

    for &(zb, zn) in &[(0usize, 8usize), (2, 0)] {
        let zbx = zeros_on([zb, zn, 4], DType::F32, dev).requires_grad_();
        let [zw1, zb1, zw2] = [&w1c, &b1c, &w2c].map(|t| leaf(t, dev, DType::F32));
        let zy = geo(&zbx, &zw1, &zb1, &zw2);
        let zg = zy.backward_with(&zeros_on([zb, 4, zn, zn], DType::F32, dev)).unwrap();
        assert_eq!(
            (
                zy.dims(),
                f32s(zg.get(&zw1).unwrap()),
                f32s(zg.get(&zb1).unwrap()),
                f32s(zg.get(&zw2).unwrap())
            ),
            (&[zb, 4, zn, zn][..], vec![0.0; 80], vec![0.0; 16], vec![0.0; 64])
        );
    }
    let ovf = zeros_on([0, 1, 4], DType::F32, dev).broadcast_to([0, usize::MAX / 2, 4]).unwrap();
    assert!(try_sparse_geo_bias(&ovf, &w1g, &b1g, &w2g).unwrap().is_none());
    {
        let _cap = PreflightCapGuard::set(512);
        let (bxs, w1s, b1s, w2s) = (
            dev_unif([1, 2, 4], 0.0, 100.0, dev, DType::F32, &mut rng).requires_grad_(),
            dev_unif([16, 5], -0.4, 0.4, dev, DType::F32, &mut rng).requires_grad_(),
            dev_unif([16], -0.2, 0.2, dev, DType::F32, &mut rng).requires_grad_(),
            dev_unif([4, 16], -0.4, 0.4, dev, DType::F32, &mut rng).requires_grad_(),
        );
        assert!(
            try_sparse_geo_bias(&bxs, &w1s, &b1s, &w2s).unwrap().is_none()
                && with_no_grad(|| try_sparse_geo_bias(&bxs, &w1s, &b1s, &w2s).unwrap()).is_some()
        );
    }

    // 3. 16-replay bitwise determinism + dispatch collapse + ForwardPlans + VRAM.
    for &(b, n, h, p) in &[(4usize, 64usize, 16usize, 6usize), (2, 37, 24, 12)] {
        let (bxc, (w1c, b1c, w2c)) = (make_boxes(b, n, &mut rng), rand_params(h, p, &mut rng));
        let ug = dev_unif([b, p, n, n], -0.2, 0.2, dev, DType::F32, &mut rng);
        assert_deterministic(16, "sgb det", || {
            let [bg, w1g, b1g, w2g] = [&bxc, &w1c, &b1c, &w2c].map(|t| leaf(t, dev, DType::F32));
            let gs = geo(&bg, &w1g, &b1g, &w2g).backward_with(&ug).unwrap();
            [&bg, &w1g, &b1g, &w2g].map(|t| f32_bits(gs.get(t).unwrap()))
        });
    }

    drop(_poison);
    let _lk = TEST_LOCK.read().unwrap();
    let (bg, w1g, b1g, w2g, ug) = (
        dev_unif([4, 64, 4], 0.0, 400.0, dev, DType::F32, &mut rng).requires_grad_(),
        dev_unif([16, 5], -0.4, 0.4, dev, DType::F32, &mut rng).requires_grad_(),
        dev_unif([16], -0.2, 0.2, dev, DType::F32, &mut rng).requires_grad_(),
        dev_unif([4, 16], -0.4, 0.4, dev, DType::F32, &mut rng).requires_grad_(),
        full_on([4, 4, 64, 64], 0.1, DType::F32, dev),
    );
    for ([bx, w1, b1, w2], wb) in [
        (
            [bg.clone(), w1g.clone(), b1g.clone(), w2g.clone()],
            &[
                "sparse_geo_bias_bwd_boxes",
                "sparse_geo_bias_bwd_params_part",
                "sparse_geo_bias_bwd_params_reduce",
            ][..],
        ),
        (
            [bg.detach(), w1g.clone(), b1g.clone(), w2g.clone()],
            &["sparse_geo_bias_bwd_params_part", "sparse_geo_bias_bwd_params_reduce"][..],
        ),
        ([bg.clone(), w1g.detach(), b1g.detach(), w2g.detach()], &["sparse_geo_bias_bwd_boxes"][..]),
    ] {
        let y = assert_ops(&ctx, &["sparse_geo_bias_fwd"], "sgb fwd", || geo(&bx, &w1, &b1, &w2));
        assert_ops(&ctx, wb, "sgb bwd", || y.backward_with(&ug).unwrap());
    }
    let [bd, w1d, b1d, w2d] = [&bg, &w1g, &b1g, &w2g].map(Tensor::detach);
    let want = with_no_grad(|| geo(&bd, &w1d, &b1d, &w2d));
    check_replay(&ctx, 1, &[&want], |plans| {
        plans.run(&[72], &bd, &|f| [&w1d, &b1d, &w2d].into_iter().for_each(f), |i| {
            Ok(vec![try_sparse_geo_bias(i, &w1d, &b1d, &w2d)?.unwrap()])
        })
    });
    let bx_big = make_boxes(4, 300, &mut rng).to_device(dev).unwrap().requires_grad_();
    assert!(trace_ops(&ctx, || unfused_geo(&bx_big, &w1g, &b1g, &w2g, 65_520)).1.len() >= 40);
    assert_vram_less(
        &ctx,
        4,
        "sgb VRAM",
        || geo(&bx_big, &w1g, &b1g, &w2g),
        || unfused_geo(&bx_big, &w1g, &b1g, &w2g, 65_520),
    );
    assert_registered(&ctx, "sgb edges");
}
