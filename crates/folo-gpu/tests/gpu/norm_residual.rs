//! Integration tests for fused `norm_res_*`, `gated_res_*`, and `split_col_sum_finish`.

use folo_core::rng::Rng;
use folo_core::{DType, Tensor, no_grad};
use folo_gpu::{
    try_gated_residual_add, try_gated_residual_add_nchw, try_norm_residual_adaln, try_norm_residual_affine,
};

use crate::{
    PoisonGuard, SlotsCapGuard, TEST_LOCK, assert_all_finite, assert_all_zero, assert_close,
    assert_deterministic, assert_modified_in_place, assert_ops, assert_registered, assert_vram_less,
    check_grad, check_named_grads, check_unscaled_grads, f32_bits, float_dtypes, gpu_finite_diff_sampled,
    leaf, maybe_leaf, maybe_leaf_cpu, op_names, private_dev, private_no_f16_dev, randn, randn_s, rounded,
    rounded_leaf, shared_gpu_locked, to_dev, to_f32_t, trace_ops, zeros_on,
};

fn nr_aff([x, dl, db, gt, w, b]: [&Tensor; 6], eps: f32, wx: bool, dt: DType) -> (Option<Tensor>, Tensor) {
    try_norm_residual_affine(x, dl, Some(db), Some(gt), Some(w), Some(b), eps, wx, dt).unwrap().unwrap()
}

fn unf_gated(x: &Tensor, dl: &Tensor, db: Option<&Tensor>, gt: Option<&Tensor>, dt: DType) -> Tensor {
    let mut t = to_f32_t(dl);
    if let Some(b) = db {
        t = t.add(&to_f32_t(b)).unwrap();
    }
    if let Some(g) = gt {
        let mut sh = vec![1usize; x.rank()];
        sh[x.rank() - 1] = *x.dims().last().unwrap();
        t = t.mul(&to_f32_t(g).reshape(sh).unwrap()).unwrap();
    }
    let y = to_f32_t(x).add(&t).unwrap();
    if y.dtype() == dt { y } else { y.to_dtype(dt).unwrap() }
}

fn unf_nr(
    [x, dl]: [&Tensor; 2],
    (db, gt): (Option<&Tensor>, Option<&Tensor>),
    (w, b): (Option<&Tensor>, Option<&Tensor>),
    eps: f32,
    dt: DType,
) -> (Tensor, Tensor) {
    let t1 = unf_gated(x, dl, db, gt, x.dtype());
    let (wf, bf) = (w.map(to_f32_t), b.map(to_f32_t));
    let y = to_f32_t(&t1).layer_norm(wf.as_ref(), bf.as_ref(), eps).unwrap();
    (t1, if y.dtype() == dt { y } else { y.to_dtype(dt).unwrap() })
}

fn mk_nr([b, s, d]: [usize; 3], seed: u64, (sx, sdb, sgt, swb): (f32, f32, f32, f32)) -> [Tensor; 6] {
    [
        randn_s(&[b, s, d], seed, sx),
        randn_s(&[b, s, d], seed + 1, sx),
        randn_s(&[d], seed + 2, sdb),
        randn_s(&[d], seed + 3, sgt),
        randn_s(&[d], seed + 4, swb).add_scalar(1.0).unwrap(),
        randn_s(&[d], seed + 5, swb),
    ]
}

#[test]
fn norm_residual_and_gated_add_poison_zero_dim_and_slot_cap() {
    let _poison = PoisonGuard::enable();
    let Some((_lock, ctx, dev)) = shared_gpu_locked() else { return };
    let (mut rng, has_8) = (Rng::seed(9901), ctx.caps().max_storage_buffers >= 8);

    {
        let _ng = no_grad();
        for &dt in float_dtypes(folo_core::backend::computes_f16(dev)) {
            let tol = if dt == DType::F16 { 3e-2 } else { 2e-3 };
            for &sh @ [b, _, d] in &[[1usize, 3, 19], [2, 5, 64], [1, 1, 4128], [1, 513, 768]] {
                let (xc, dc, dbc) = (
                    Tensor::randn(sh, 0.0, 1.0, &mut rng),
                    Tensor::randn(sh, 0.0, 1.0, &mut rng),
                    Tensor::randn([d], 0.0, 0.2, &mut rng),
                );
                let [gc, scc, shc] = [0, 1, 2].map(|_| Tensor::randn([b, d], 0.0, 0.3, &mut rng));
                let [xg, dg, dbg, gg, scg, shg] =
                    [&xc, &dc, &dbc, &gc, &scc, &shc].map(|t| to_dev(t, dev, dt));
                let xref =
                    xc.add(&dc.add(&dbc).unwrap().mul(&gc.reshape([b, 1, d]).unwrap()).unwrap()).unwrap();
                let yref = xref.layer_norm_adaln(None, None, Some(&scc), Some(&shc), 1e-5).unwrap();
                if has_8 {
                    for wx in [true, false] {
                        let (xo, y) = try_norm_residual_adaln(
                            &xg,
                            &dg,
                            Some(&dbg),
                            Some(&gg),
                            Some(&scg),
                            Some(&shg),
                            1e-5,
                            wx,
                            dt,
                        )
                        .unwrap()
                        .unwrap();
                        assert_close(&to_f32_t(&y), &yref, tol, tol, "adaln y");
                        if let Some(xo) = xo {
                            assert_close(&to_f32_t(&xo), &xref, tol, tol, "adaln xo");
                        }
                    }
                }
                let ya = try_gated_residual_add(&xg, &dg, Some(&dbg), Some(&gg), dt).unwrap().unwrap();
                assert_close(&to_f32_t(&ya), &xref, tol, tol, "add");
            }
            let (nx, nd, ng) = (
                to_dev(&Tensor::randn([2, 12, 3, 5], 0.0, 1.0, &mut rng), dev, dt),
                to_dev(&Tensor::randn([2, 12, 3, 5], 0.0, 1.0, &mut rng), dev, dt),
                to_dev(&Tensor::randn([12], 0.0, 0.3, &mut rng), dev, DType::F32),
            );
            assert_all_finite(
                &to_f32_t(&try_gated_residual_add_nchw(&nx, &nd, None, Some(&ng), dt).unwrap().unwrap()),
                "nchw",
            );
        }
    }

    if ctx.caps().max_storage_buffers >= 9 {
        for sh in [[0usize, 4, 16], [2, 0, 16]] {
            let [x, dl] = [0, 1].map(|_| zeros_on(sh, DType::F32, dev).requires_grad_());
            let [db, gt, w, bi] =
                [15001, 15002, 15003, 15004].map(|s| leaf(&randn(&[16], s), dev, DType::F32));
            let ((t1, n2), g0) =
                (nr_aff([&x, &dl, &db, &gt, &w, &bi], 1e-6, true, DType::F32), zeros_on(sh, DType::F32, dev));
            assert_eq!(t1.unwrap().dims(), &sh);
            let gs = n2.backward_with(&g0).unwrap();
            [&db, &gt, &w, &bi].into_iter().for_each(|p| assert_all_zero(gs.get(p).unwrap(), "z nr"));
            let ga = try_gated_residual_add(&x, &dl, Some(&db), Some(&gt), DType::F32)
                .unwrap()
                .unwrap()
                .backward_with(&g0)
                .unwrap();
            [&db, &gt].into_iter().for_each(|p| assert_all_zero(ga.get(p).unwrap(), "z add"));
        }
    }

    // Storage-slot cap for one-pass LayerNorm / RMSNorm backward.
    let Some((pdev, pctx)) = private_dev() else { return };
    let caps = pctx.caps();
    let one_pass = caps.subgroups && caps.subgroup_size == (32, 32) && caps.max_storage_buffers >= 8;
    let (x, w, b, g) = (
        randn(&[300, 96], 9981),
        randn(&[96], 9982),
        randn(&[96], 9983),
        to_dev(&randn(&[300, 96], 9984), pdev, DType::F32),
    );
    let run = |rms: bool, cap: Option<u32>| {
        let _cap = SlotsCapGuard::set(cap);
        let [xl, wl, bl] = [&x, &w, &b].map(|t| leaf(t, pdev, DType::F32));
        let y = if rms { xl.rms_norm(Some(&wl), 1e-5) } else { xl.layer_norm(Some(&wl), Some(&bl), 1e-5) }
            .unwrap();
        let (gs, ops) = trace_ops(&pctx, || y.backward_with(&g).unwrap());
        (
            [&xl, &wl, &bl].into_iter().filter_map(|t| gs.get(t).cloned()).collect::<Vec<_>>(),
            op_names(&ops).contains(&"norm_bwd_one_pass"),
        )
    };
    for rms in [false, true] {
        let ((free, f1), (at8, o8), (at7, o7)) = (run(rms, None), run(rms, Some(8)), run(rms, Some(7)));
        assert_eq!((f1, o8, o7, free.len()), (one_pass, one_pass, false, if rms { 2 } else { 3 }));
        for ((a, b), c) in free.iter().zip(&at8).zip(&at7) {
            assert_eq!(f32_bits(a), f32_bits(b));
            assert_close(c, a, 1e-3, 1e-3, "slot cap");
        }
    }
    assert_registered(&ctx, "norm_residual poison");
    assert_registered(&pctx, "norm_bwd slot cap");
}

#[test]
fn gated_res_and_norm_res_affine_train_parity_fd_and_edges() {
    let _read = TEST_LOCK.read().unwrap_or_else(|e| e.into_inner());
    let Some((dev, ctx)) = private_dev() else { return };
    if ctx.caps().max_storage_buffers < 9 {
        return;
    }
    let Some((dev_nf, ctx_nf)) = private_no_f16_dev() else { return };
    let has_f16 = folo_core::backend::computes_f16(dev);

    // 1. Forward + backward parity across all kernel tiers.
    let shapes = [[2, 5, 19], [2, 8, 384], [1, 3, 4128], [1, 1604, 384], [2, 260, 768]];
    let modes: &[(&str, [DType; 4])] = if has_f16 {
        &[
            ("F32", [DType::F32; 4]),
            ("AMP16", [DType::F32, DType::F16, DType::F32, DType::F16]),
            ("AMP32", [DType::F32, DType::F16, DType::F32, DType::F32]),
            ("F16", [DType::F16; 4]),
        ]
    } else {
        &[("F32", [DType::F32; 4])]
    };
    let dot = |a: &Tensor, b: &Tensor| to_f32_t(a).mul(&to_f32_t(b)).unwrap().sum_all().unwrap();

    for (si, &sh @ [_, s, d]) in shapes.iter().enumerate() {
        let seed = 14000 + si as u64 * 23;
        let srcs = mk_nr(sh, seed, (0.5, 0.2, 0.25, 0.2));
        let (g1c, g2c) = (randn_s(&sh, seed + 6, 0.3), randn_s(&sh, seed + 7, 0.3));
        for &(mlbl, [xd, dd, pd, yd]) in modes {
            if (d > 1000 || s > 100) && mlbl == "F16" {
                continue;
            }
            let (atol, rtol) = if [xd, dd, pd, yd].contains(&DType::F16) {
                (4e-2, 4e-2)
            } else if d > 1000 || s > 100 {
                (3e-3, 2e-3)
            } else {
                (1e-3, 1e-3)
            };
            let dts = [xd, dd, pd, pd, pd, pd];
            let r: [Tensor; 6] = std::array::from_fn(|i| rounded_leaf(&srcs[i], dts[i]));
            let (g1r, g2r) = (rounded(&g1c, xd), rounded(&g2c, yd));
            let (t1r, n2r) =
                unf_nr([&r[0], &r[1]], (Some(&r[2]), Some(&r[3])), (Some(&r[4]), Some(&r[5])), 1e-6, yd);
            let gr = dot(&t1r, &g1r).add(&dot(&n2r, &g2r)).unwrap().backward().unwrap();

            let g: [Tensor; 6] = std::array::from_fn(|i| leaf(&srcs[i], dev, dts[i]));
            let (g1g, g2g) = (to_dev(&g1c, dev, xd), to_dev(&g2c, dev, yd));
            let (t1o, n2g) = nr_aff(g.each_ref(), 1e-6, true, yd);
            let t1g = t1o.unwrap();
            assert_eq!((t1g.dtype(), n2g.dtype()), (xd, yd));
            assert_close(&t1g, &t1r, atol, rtol, mlbl);
            assert_close(&n2g, &n2r, atol, rtol, mlbl);
            let gg = dot(&t1g, &g1g).add(&dot(&n2g, &g2g)).unwrap().backward().unwrap();
            let pairs = [
                ("dx", &g[0], &r[0]),
                ("dd", &g[1], &r[1]),
                ("ddb", &g[2], &r[2]),
                ("dgt", &g[3], &r[3]),
                ("dw", &g[4], &r[4]),
                ("db", &g[5], &r[5]),
            ];
            pairs.iter().for_each(|&(_, gl, _)| assert_eq!(gg.get(gl).unwrap().dtype(), gl.dtype()));
            check_named_grads(&gg, &gr, &pairs, atol, rtol, mlbl);

            let a: [Tensor; 4] = std::array::from_fn(|i| leaf(&srcs[i], dev, dts[i]));
            let (ya, yar) = (
                try_gated_residual_add(&a[0], &a[1], Some(&a[2]), Some(&a[3]), xd).unwrap().unwrap(),
                unf_gated(&r[0], &r[1], Some(&r[2]), Some(&r[3]), xd),
            );
            assert_close(&ya, &yar, atol, rtol, "add fwd");
            check_named_grads(
                &ya.backward_with(&g1g).unwrap(),
                &yar.backward_with(&g1r).unwrap(),
                &[("dx", &a[0], &r[0]), ("dd", &a[1], &r[1]), ("ddb", &a[2], &r[2]), ("dgt", &a[3], &r[3])],
                atol,
                rtol,
                "add",
            );
        }
    }

    // 2. Partial-grad subsets + optional None operands + zero-copy d_x/d_delta.
    let srcs = mk_nr([2, 6, 32], 14501, (0.5, 0.2, 0.25, 0.2));
    let gc = randn_s(&[2, 6, 32], 14507, 0.3);
    let gg_c = to_dev(&gc, dev, DType::F32);
    for (rx, rd, rdb, rgt, hdb, hgt) in [
        (true, false, false, false, true, true),
        (false, true, false, false, true, true),
        (false, true, false, false, false, false),
        (false, false, true, true, true, true),
    ] {
        let (xg, dlg) =
            (maybe_leaf(&srcs[0], dev, DType::F32, rx), maybe_leaf(&srcs[1], dev, DType::F32, rd));
        let (dbg, gtg) = (
            hdb.then(|| maybe_leaf(&srcs[2], dev, DType::F32, rdb)),
            hgt.then(|| maybe_leaf(&srcs[3], dev, DType::F32, rgt)),
        );
        let (xr, dlr) = (maybe_leaf_cpu(&srcs[0], rx), maybe_leaf_cpu(&srcs[1], rd));
        let (dbr, gtr) =
            (hdb.then(|| maybe_leaf_cpu(&srcs[2], rdb)), hgt.then(|| maybe_leaf_cpu(&srcs[3], rgt)));
        let gr = unf_gated(&xr, &dlr, dbr.as_ref(), gtr.as_ref(), DType::F32).backward_with(&gc).unwrap();
        let yg = try_gated_residual_add(&xg, &dlg, dbg.as_ref(), gtg.as_ref(), DType::F32).unwrap().unwrap();
        let (gg, ops) = trace_ops(&ctx, || yg.backward_with(&gg_c).unwrap());
        let ns = op_names(&ops);
        assert!(!(rx && !rd && !rdb && !rgt) || ns.is_empty());
        assert!(!(!rx && rd && !rdb && !rgt && hgt) || ns == vec!["gated_res_bwd_dd"]);
        assert!(!(!rdb && !rgt && !hgt) || ns.is_empty());
        for (on, gl, rl) in [
            (rx, Some(&xg), Some(&xr)),
            (rd, Some(&dlg), Some(&dlr)),
            (rdb, dbg.as_ref(), dbr.as_ref()),
            (rgt, gtg.as_ref(), gtr.as_ref()),
        ] {
            if on {
                check_grad(&gg, &gr, gl.unwrap(), rl.unwrap(), 1e-4, 1e-4, "sub add");
            }
        }
    }
    for (wx, ut1, un2, rres, rw, rb, hwb) in [
        (false, false, true, true, true, true, true),
        (true, true, false, true, true, true, true),
        (true, true, true, true, false, false, false),
    ] {
        let [xg, dlg, dbg, gtg] = [0, 1, 2, 3].map(|i| maybe_leaf(&srcs[i], dev, DType::F32, rres));
        let [xr, dlr, dbr, gtr] = [0, 1, 2, 3].map(|i| maybe_leaf_cpu(&srcs[i], rres));
        let (wg, bg) = (
            hwb.then(|| maybe_leaf(&srcs[4], dev, DType::F32, rw)),
            hwb.then(|| maybe_leaf(&srcs[5], dev, DType::F32, rb)),
        );
        let (wr, br) = (hwb.then(|| maybe_leaf_cpu(&srcs[4], rw)), hwb.then(|| maybe_leaf_cpu(&srcs[5], rb)));
        let (t1r, n2r) =
            unf_nr([&xr, &dlr], (Some(&dbr), Some(&gtr)), (wr.as_ref(), br.as_ref()), 1e-6, DType::F32);
        let (t1g, n2g) = try_norm_residual_affine(
            &xg,
            &dlg,
            Some(&dbg),
            Some(&gtg),
            wg.as_ref(),
            bg.as_ref(),
            1e-6,
            wx,
            DType::F32,
        )
        .unwrap()
        .unwrap();
        assert_eq!(t1g.is_some(), wx);
        let loss = |t1: Option<&Tensor>, n2: &Tensor, g: &Tensor| match (ut1, un2) {
            (true, true) => dot(t1.unwrap(), g).add(&dot(n2, g)).unwrap(),
            (true, false) => dot(t1.unwrap(), g),
            _ => dot(n2, g),
        };
        let (gr, gg) = (
            loss(Some(&t1r), &n2r, &gc).backward().unwrap(),
            loss(t1g.as_ref(), &n2g, &gg_c).backward().unwrap(),
        );
        check_named_grads(
            &gg,
            &gr,
            &[("dx", &xg, &xr), ("dd", &dlg, &dlr), ("ddb", &dbg, &dbr), ("dgt", &gtg, &gtr)],
            5e-4,
            5e-4,
            "sub nr",
        );
        if rw && un2 {
            check_grad(&gg, &gr, wg.as_ref().unwrap(), wr.as_ref().unwrap(), 5e-4, 5e-4, "sub dw");
        }
        if rb && un2 {
            check_grad(&gg, &gr, bg.as_ref().unwrap(), br.as_ref().unwrap(), 5e-4, 5e-4, "sub db");
        }
    }

    // 3. GPU FD, GradScaler(65536), ModifiedInPlace, !shader_f16, determinism, dispatch, VRAM.
    let ins: Vec<_> = (0..6)
        .map(|i| to_dev(&randn_s(if i < 2 { &[2, 4, 12] } else { &[12] }, 14600 + i, 0.4), dev, DType::F32))
        .collect();
    let (w1, w2) = (
        to_dev(&randn_s(&[2, 4, 12], 14610, 0.5), dev, DType::F32),
        to_dev(&randn_s(&[2, 4, 12], 14611, 0.5), dev, DType::F32),
    );
    gpu_finite_diff_sampled(
        &ins[..4],
        |x| {
            try_gated_residual_add(&x[0], &x[1], Some(&x[2]), Some(&x[3]), DType::F32)
                .unwrap()
                .unwrap()
                .mul(&w1)
                .unwrap()
        },
        Some(40),
        3e-3,
        "fd add",
    );
    gpu_finite_diff_sampled(
        &ins,
        |x| {
            let (t1, n2) = nr_aff([&x[0], &x[1], &x[2], &x[3], &x[4], &x[5]], 1e-5, true, DType::F32);
            t1.unwrap().mul(&w1).unwrap().add(&n2.mul(&w2).unwrap()).unwrap()
        },
        Some(40),
        5e-3,
        "fd nr",
    );

    if has_f16 {
        let sc = mk_nr([2, 16, 64], 14701, (0.3, 0.2, 0.2, 0.1));
        let (g2c, dts) = (
            randn_s(&[2, 16, 64], 14707, 0.2),
            [DType::F32, DType::F16, DType::F32, DType::F32, DType::F32, DType::F32],
        );
        let r: [Tensor; 6] = std::array::from_fn(|i| rounded_leaf(&sc[i], dts[i]));
        let gr =
            unf_nr([&r[0], &r[1]], (Some(&r[2]), Some(&r[3])), (Some(&r[4]), Some(&r[5])), 1e-6, DType::F16)
                .1
                .backward_with(&rounded(&g2c, DType::F16))
                .unwrap();
        let g: [Tensor; 6] = std::array::from_fn(|i| leaf(&sc[i], dev, dts[i]));
        let gg = nr_aff(g.each_ref(), 1e-6, true, DType::F16)
            .1
            .backward_with(&to_dev(&g2c.mul_scalar(65536.0).unwrap(), dev, DType::F16))
            .unwrap();
        check_unscaled_grads(
            &gg,
            &gr,
            65536.0,
            &[
                ("dx", &g[0], &r[0]),
                ("dd", &g[1], &r[1]),
                ("ddb", &g[2], &r[2]),
                ("dgt", &g[3], &r[3]),
                ("dw", &g[4], &r[4]),
                ("db", &g[5], &r[5]),
            ],
            5e-2,
            "amp nr",
        );
    }

    let gm = mk_nr([1, 4, 16], 14801, (1.0, 1.0, 1.0, 1.0)).map(|t| leaf(&t, dev, DType::F32));
    assert_modified_in_place(
        &gm[1],
        &try_gated_residual_add(&gm[0], &gm[1], Some(&gm[2]), Some(&gm[3]), DType::F32)
            .unwrap()
            .unwrap()
            .sum_all()
            .unwrap(),
    );
    let (t1m, n2m) = nr_aff(gm.each_ref(), 1e-6, true, DType::F32);
    assert_modified_in_place(&t1m.unwrap(), &n2m.sum_all().unwrap());

    let (x32, d32, g32) = (
        leaf(&randn(&[1, 4, 16], 14810), dev_nf, DType::F32),
        leaf(&randn(&[1, 4, 16], 14811), dev_nf, DType::F32),
        leaf(&randn(&[16], 14812), dev_nf, DType::F32),
    );
    assert_all_finite(
        try_gated_residual_add(&x32, &d32, None, Some(&g32), DType::F32)
            .unwrap()
            .unwrap()
            .sum_all()
            .unwrap()
            .backward()
            .unwrap()
            .get(&g32)
            .unwrap(),
        "!f16",
    );
    let d16 = leaf(&randn(&[1, 4, 16], 14811), dev_nf, DType::F16);
    assert!(try_gated_residual_add(&x32, &d16, None, Some(&g32), DType::F32).unwrap().is_none());
    assert!(
        try_norm_residual_affine(&x32, &d16, None, Some(&g32), None, None, 1e-6, true, DType::F32)
            .unwrap()
            .is_none()
    );

    let ydt = if has_f16 { DType::F16 } else { DType::F32 };
    let base = mk_nr([1, 1604, 384], 14901, (0.4, 0.2, 0.2, 0.1));
    let bdev: [Tensor; 6] =
        std::array::from_fn(|i| to_dev(&base[i], dev, if i == 1 { ydt } else { DType::F32 }));
    let g2 = to_dev(&randn_s(&[1, 1604, 384], 14907, 0.3), dev, ydt);
    let mk = || bdev.each_ref().map(|t| t.detach().requires_grad_());
    assert_deterministic(16, "nr det", || {
        let l = mk();
        let gs = nr_aff(l.each_ref(), 1e-6, true, ydt).1.backward_with(&g2).unwrap();
        l.each_ref().map(|t| f32_bits(gs.get(t).unwrap()))
    });
    let ls = mk();
    let (_, n2) =
        assert_ops(&ctx, &["norm_res_train_fwd"], "nr fwd", || nr_aff(ls.each_ref(), 1e-6, true, ydt));
    let (_, bops) = trace_ops(&ctx, || n2.backward_with(&g2).unwrap());
    let caps = ctx.caps();
    let nops: &[&str] = if caps.subgroups && caps.subgroup_size == (32, 32) {
        &["norm_bwd_one_pass"]
    } else {
        &["norm_res_bwd_dx", "norm_res_bwd_dwb"]
    };
    assert_eq!(
        op_names(&bops),
        [nops, &["split_col_sum_finish", "gated_res_bwd", "split_col_sum_finish"]].concat()
    );
    assert_vram_less(
        &ctx,
        1,
        "nr VRAM",
        || {
            let l = mk();
            nr_aff(l.each_ref(), 1e-6, true, ydt)
        },
        || {
            let l = mk();
            unf_nr([&l[0], &l[1]], (Some(&l[2]), Some(&l[3])), (Some(&l[4]), Some(&l[5])), 1e-6, ydt)
        },
    );
    assert_registered(&ctx, "norm_residual");
    assert_registered(&ctx_nf, "norm_residual !f16");
}
