//! Fused GPU `Gated-Residual (+ optional delta_bias) + LayerNorm/AdaLN` (`norm_res_fwd`),
//! `Gated-Residual Add` (`gated_res_add`, token & NCHW), and warp-per-row `norm_fwd`/`norm_adaln_fwd`
//! parity, mixed-precision F16/AMP, `PoisonGuard`, edge cases, dispatch traces, and `ForwardPlans` tests.

use folo_core::{DType, Tensor, no_grad};

use super::fixtures::{
    assert_close_t, assert_f16_ov4, assert_registered, assert_traced_ops, bits_v, check_plans_replay_many,
    close_t, dev, f16_dtypes, f16_randn, f16_round, f32_t, f32_v, for_portable, g_full, g_slice, g_vec,
    randn, randn_s, randn_w, to_dev, to_dev_all,
};
use crate::backend::{
    try_gated_residual_add, try_gated_residual_add_nchw, try_norm_residual_adaln, try_norm_residual_affine,
};
use crate::tests::alloc_private_dev;

#[allow(clippy::too_many_arguments)]
fn cpu_residual_ref(
    x: &Tensor,
    delta: &Tensor,
    delta_bias: Option<&Tensor>,
    gate: Option<&Tensor>,
    nchw: bool,
) -> Tensor {
    let mut d = f32_t(delta);
    if let Some(db) = delta_bias {
        let b = f32_t(db);
        if nchw {
            let c = b.numel();
            d = d.add(&b.reshape([1, c, 1, 1]).unwrap()).unwrap();
        } else {
            d = d.add(&b).unwrap();
        }
    }
    if let Some(g) = gate {
        let g = f32_t(g);
        let g = if nchw {
            match g.rank() {
                1 => g.reshape([1, g.numel(), 1, 1]).unwrap(),
                2 => g.reshape([g.dims()[0], g.dims()[1], 1, 1]).unwrap(),
                _ => g,
            }
        } else if g.rank() == 2 && x.rank() > 2 {
            let mut sh = vec![1usize; x.rank()];
            sh[0] = g.dims()[0];
            *sh.last_mut().unwrap() = g.dims()[1];
            g.reshape(sh).unwrap()
        } else {
            g
        };
        d = d.mul(&g).unwrap();
    }
    f32_t(x).add(&d).unwrap()
}

#[allow(clippy::too_many_arguments)]
fn cpu_norm_res_ref(
    x: &Tensor,
    delta: &Tensor,
    db: Option<&Tensor>,
    gate: Option<&Tensor>,
    sc: Option<&Tensor>,
    sh: Option<&Tensor>,
    eps: f32,
    adaln: bool,
) -> (Tensor, Tensor) {
    let raw = cpu_residual_ref(x, delta, db, gate, false);
    let x_out = if x.dtype() == DType::F16 { f16_round(&raw) } else { raw };
    let (a, b) = (sc.map(f32_t), sh.map(f32_t));
    let y = if adaln {
        x_out.layer_norm_adaln(None, None, a.as_ref(), b.as_ref(), eps)
    } else {
        x_out.layer_norm(a.as_ref(), b.as_ref(), eps)
    }
    .unwrap();
    (x_out, y)
}

#[allow(clippy::too_many_arguments)]
fn nr_run(
    adaln: bool,
    x: &Tensor,
    d: &Tensor,
    db: Option<&Tensor>,
    g: Option<&Tensor>,
    a: Option<&Tensor>,
    b: Option<&Tensor>,
    eps: f32,
    wx: bool,
    dt: DType,
) -> (Option<Tensor>, Tensor) {
    if adaln {
        try_norm_residual_adaln(x, d, db, g, a, b, eps, wx, dt).unwrap().expect("fused adaln")
    } else {
        try_norm_residual_affine(x, d, db, g, a, b, eps, wx, dt).unwrap().expect("fused affine")
    }
}

#[test]
fn norm_residual_and_gated_add_match_cpu_all_paths() {
    let dev = dev!();
    let Some(ctx) = crate::context_for(dev) else { return };
    if ctx.caps().max_storage_buffers < 8 {
        return;
    }
    let _ng = no_grad();

    // 1. Warp-per-row (d <= 512 vec4 / d <= 128 scalar), 256-thread cached (d=768, 1024, 2048),
    //    256-thread streaming (d=1029 scalar, d=4128 vec4), odd rows, and portable non-subgroup.
    let token_cases: &[(&[usize], &str)] = &[
        (&[1, 1, 1], "d=1 odd warp"),
        (&[1, 3, 3], "d=3 scalar warp"),
        (&[2, 5, 19], "d=19 scalar warp"),
        (&[3, 7, 32], "d=32 vec4 odd-rows warp"),
        (&[2, 16, 256], "d=256 dit-n warp"),
        (&[1, 9, 384], "d=384 dit-s warp"),
        (&[2, 4, 512], "d=512 max-warp"),
        (&[2, 3, 768], "d=768 cached-256"),
        (&[2, 3, 1024], "d=1024 cached-256"),
        (&[1, 2, 2048], "d=2048 cached-256"),
        (&[1, 2, 1029], "d=1029 scalar streaming"),
        (&[1, 2, 4128], "d=4128 vec4 streaming"),
        (&[3, 32], "rank2 vec4"),
        (&[2, 2, 3, 24], "rank4 vec4"),
    ];
    for (idx, &(shape, label)) in token_cases.iter().enumerate() {
        let (b, d, s) = (shape[0], *shape.last().unwrap(), 7000 + idx as u64 * 7);
        let (x_c, d_c, db_c) = (randn(shape, s), randn(shape, s + 1), randn_s(&[d], s + 2, 0.3));
        let (g_c, sc_c, sh_c) =
            (randn_s(&[b, d], s + 3, 0.4), randn_s(&[b, d], s + 4, 0.3), randn_s(&[b, d], s + 5, 0.3));
        let (w_c, b_c) = (randn_w(&[d], s + 6), randn_s(&[d], s + 7, 0.3));
        let [x_g, d_g, db_g, g_g, sc_g, sh_g, w_g, b_g] =
            to_dev_all([&x_c, &d_c, &db_c, &g_c, &sc_c, &sh_c, &w_c, &b_c], dev, DType::F32);
        let tol = if d > 1000 { 2e-3 } else { 3e-4 };
        let (want_x_ad, want_y_ad) =
            cpu_norm_res_ref(&x_c, &d_c, Some(&db_c), Some(&g_c), Some(&sc_c), Some(&sh_c), 1e-5, true);
        let (want_x_af, want_y_af) =
            cpu_norm_res_ref(&x_c, &d_c, Some(&db_c), Some(&g_c), Some(&w_c), Some(&b_c), 1e-6, false);

        for_portable(|portable| {
            for wx in [true, false] {
                let (xo, y) = nr_run(
                    true,
                    &x_g,
                    &d_g,
                    Some(&db_g),
                    Some(&g_g),
                    Some(&sc_g),
                    Some(&sh_g),
                    1e-5,
                    wx,
                    DType::F32,
                );
                assert_eq!(xo.is_some(), wx);
                if let Some(xo) = xo {
                    close_t(&xo, &want_x_ad, 1e-5, &format!("adaln x_out {label} p={portable}"));
                }
                assert_close_t(&y, &want_y_ad, tol, 3e-4, &format!("adaln y {label} w={wx} p={portable}"));
            }
            let (xo, y) = nr_run(
                false,
                &x_g,
                &d_g,
                Some(&db_g),
                Some(&g_g),
                Some(&w_g),
                Some(&b_g),
                1e-6,
                true,
                DType::F32,
            );
            close_t(xo.as_ref().unwrap(), &want_x_af, 1e-5, &format!("affine x {label} p={portable}"));
            assert_close_t(&y, &want_y_af, tol, 3e-4, &format!("affine y {label} p={portable}"));
        });
        let got_add =
            try_gated_residual_add(&x_g, &d_g, Some(&db_g), Some(&g_g), DType::F32).unwrap().expect("add");
        close_t(&got_add, &want_x_ad, 1e-5, &format!("gated_res_add {label}"));
    }

    // 2. Strided AdaLNZero `[B, 6*D]` narrow slices, unaligned slices, transposed views, broadcast `[D]`, None.
    let (b, s_len, d) = (3usize, 8usize, 16usize);
    let (x_c, d_c) = (randn(&[b, s_len, d], 7401), randn(&[b, s_len, d], 7402));
    let (proj6_c, unal_c, g_t_c, g_1d_c) = (
        randn_s(&[b, 6 * d], 7403, 0.25),
        randn_s(&[b, d + 8], 7404, 0.25),
        randn_s(&[d, b], 7405, 0.25),
        randn_s(&[d], 7406, 0.25),
    );
    let [x_g, d_g, proj6_g, unal_g, g_t_g, g_1d_g] =
        to_dev_all([&x_c, &d_c, &proj6_c, &unal_c, &g_t_c, &g_1d_c], dev, DType::F32);
    let sl = |p: &Tensor, off: usize| p.narrow(1, off, d).unwrap().reshape([b, 1, d]).unwrap();
    let check_case = |c: [Option<&Tensor>; 3], g: [Option<&Tensor>; 3], adaln: bool, tag: &str| {
        let (wx, wy) = cpu_norm_res_ref(&x_c, &d_c, None, c[0], c[1], c[2], 1e-5, adaln);
        let (xo, y) = nr_run(adaln, &x_g, &d_g, None, g[0], g[1], g[2], 1e-5, true, DType::F32);
        close_t(xo.as_ref().unwrap(), &wx, 1e-5, &format!("{tag} x"));
        close_t(&y, &wy, 3e-4, &format!("{tag} y"));
    };
    let (g_c, sc_c, sh_c) = (sl(&proj6_c, 2 * d), sl(&proj6_c, 4 * d), sl(&proj6_c, 3 * d));
    let (g_v, sc_v, sh_v) = (sl(&proj6_g, 2 * d), sl(&proj6_g, 4 * d), sl(&proj6_g, 3 * d));
    check_case(
        [Some(&g_c), Some(&sc_c), Some(&sh_c)],
        [Some(&g_v), Some(&sc_v), Some(&sh_v)],
        true,
        "strided",
    );
    let (ug_c, usc_c, ush_c) =
        (g_t_c.transpose(0, 1).unwrap(), unal_c.narrow(1, 1, d).unwrap(), unal_c.narrow(1, 3, d).unwrap());
    let (ug_g, usc_g, ush_g) =
        (g_t_g.transpose(0, 1).unwrap(), unal_g.narrow(1, 1, d).unwrap(), unal_g.narrow(1, 3, d).unwrap());
    check_case(
        [Some(&ug_c), Some(&usc_c), Some(&ush_c)],
        [Some(&ug_g), Some(&usc_g), Some(&ush_g)],
        true,
        "unal",
    );
    check_case([Some(&g_1d_c), None, None], [Some(&g_1d_g), None, None], true, "bcast [D] gate");
    check_case([None, None, None], [None, None, None], false, "all-none");

    // 3. NCHW `try_gated_residual_add_nchw` across vec4, odd scalar hw, hw=1, broadcast & per-batch gates.
    for (idx, &([nb, nc, nh, nw], label)) in
        [([2usize, 16, 4, 4], "nchw vec4"), ([2, 12, 3, 5], "nchw odd hw=15"), ([1, 8, 1, 1], "nchw hw=1")]
            .iter()
            .enumerate()
    {
        let s = 7500 + idx as u64 * 5;
        let (xc, dc, dbc) =
            (randn(&[nb, nc, nh, nw], s), randn(&[nb, nc, nh, nw], s + 1), randn_s(&[nc], s + 2, 0.3));
        let [xg, dg, dbg] = to_dev_all([&xc, &dc, &dbc], dev, DType::F32);
        for g_shape in [vec![nc], vec![1, nc, 1, 1], vec![nb, nc], vec![nb, nc, 1, 1]] {
            let gc = randn_s(&g_shape, s + 3 + g_shape.len() as u64, 0.4);
            let want = cpu_residual_ref(&xc, &dc, Some(&dbc), Some(&gc), true);
            let got = try_gated_residual_add_nchw(
                &xg,
                &dg,
                Some(&dbg),
                Some(&to_dev(&gc, dev, DType::F32)),
                DType::F32,
            )
            .unwrap()
            .unwrap();
            close_t(&got, &want, 1e-5, &format!("{label} g={g_shape:?}"));
        }
        let gp_c = randn_s(&[nb, 2 * nc], s + 9, 0.3);
        let want_s = cpu_residual_ref(&xc, &dc, None, Some(&gp_c.narrow(1, nc, nc).unwrap()), true);
        let got_s = try_gated_residual_add_nchw(
            &xg,
            &dg,
            None,
            Some(&to_dev(&gp_c, dev, DType::F32).narrow(1, nc, nc).unwrap()),
            DType::F32,
        )
        .unwrap()
        .unwrap();
        close_t(&got_s, &want_s, 1e-5, &format!("{label} strided gate"));
    }
}

#[test]
fn norm_residual_f16_mixed_edges_traces_and_plans() {
    let Some((ctx, dev)) = alloc_private_dev() else { return };

    // 1. Guard checks: inference-only ops under grad enabled, per-batch gate under grad enabled,
    //    invalid eps, CPU tensors, d=0, mismatched shapes -> Ok(None).
    {
        let (xg, dg) = (g_full([2, 4, 8], 1.0, dev), g_full([2, 4, 8], 0.5, dev));
        let (xg_r, gb_r) = (xg.detach().requires_grad_(), g_full([2, 8], 0.25, dev).requires_grad_());
        let nchw_g = g_full([2, 4, 2, 2], 1.0, dev);
        let adaln_none = |x: &Tensor, d: &Tensor, eps: f32| {
            try_norm_residual_adaln(x, d, None, None, None, None, eps, true, DType::F32).unwrap().is_none()
        };
        assert!(adaln_none(&xg, &dg, 1e-5));
        assert!(try_gated_residual_add_nchw(&nchw_g, &nchw_g, None, None, DType::F32).unwrap().is_none());
        // Differentiable affine/token ops fall back cleanly on per-batch `[B, D]` gates.
        assert!(
            try_norm_residual_affine(&xg_r, &dg, None, Some(&gb_r), None, None, 1e-5, true, DType::F32)
                .unwrap()
                .is_none()
        );
        assert!(try_gated_residual_add(&xg_r, &dg, None, Some(&gb_r), DType::F32).unwrap().is_none());
        let _ng = no_grad();
        for bad_eps in [-1e-5f32, f32::NAN, f32::INFINITY] {
            assert!(adaln_none(&xg, &dg, bad_eps));
        }
        let (xc, dc) = (Tensor::ones([2, 4, 8]), Tensor::ones([2, 4, 8]));
        assert!(adaln_none(&xc, &dc, 1e-5));
        assert!(try_gated_residual_add(&xc, &dc, None, None, DType::F32).unwrap().is_none());
        let d0 = g_full([2, 4, 0], 0.0, dev);
        assert!(adaln_none(&d0, &d0, 1e-5));
        assert!(adaln_none(&xg, &g_full([2, 3, 8], 0.5, dev), 1e-5));
    }

    let _ng = no_grad();
    let has_8 = ctx.caps().max_storage_buffers >= 8;
    let has_sg = ctx.caps().subgroups && ctx.caps().subgroup_size == (32, 32);

    // 2. Zero-dim shapes (F32 & F16) return valid empty tensors without dispatching.
    for &dt in f16_dtypes(dev) {
        for (xs, ps) in [([0usize, 4, 16], [0, 16]), ([2, 0, 16], [2, 16])] {
            let [xe, de] = [0, 1].map(|_| to_dev(&Tensor::zeros(xs), dev, dt));
            let [ge, sce, she] = [0, 1, 2].map(|_| to_dev(&Tensor::zeros(ps), dev, dt));
            if has_8 {
                let (xo, y) = nr_run(true, &xe, &de, None, Some(&ge), Some(&sce), Some(&she), 1e-5, true, dt);
                assert_eq!((xo.unwrap().dims(), y.dims(), y.dtype()), (&xs[..], &xs[..], dt));
            }
            let ya = try_gated_residual_add(&xe, &de, None, Some(&ge), dt).unwrap().unwrap();
            assert_eq!((ya.dims(), ya.dtype()), (&xs[..], dt));
        }
        let d0 = to_dev(&Tensor::zeros([2, 4, 0]), dev, dt);
        assert_eq!(try_gated_residual_add(&d0, &d0, None, None, dt).unwrap().unwrap().dims(), &[2, 4, 0]);
        for nchw_s in [[0usize, 4, 2, 2], [2, 0, 2, 2], [2, 4, 0, 4]] {
            let xe = to_dev(&Tensor::zeros(nchw_s), dev, dt);
            let ya = try_gated_residual_add_nchw(&xe, &xe, None, None, dt).unwrap().unwrap();
            assert_eq!((ya.dims(), ya.dtype()), (&nchw_s[..], dt));
        }
    }

    // 3. Extreme finite magnitudes (`1e20`, `1e-23`, `1e38` sum overflow, `eps = 0`, streaming 4100) + NaN/±Inf.
    if has_8 {
        let uncached_hi: Vec<f32> = (0..4100).map(|i| if i < 2050 { 1e37 } else { -1e37 }).collect();
        for_portable(|portable| {
            for vals in [
                &[1e20f32, -1e20, 1e20, -1e20][..],
                &[1e-23, -1e-23, 1e-23, -1e-23],
                &[1e38, 1e38, 1e38, 1e38, -1e38, -1e38, -1e38, -1e38],
                &uncached_hi[..],
            ] {
                let d = vals.len();
                let x_c = Tensor::from_slice(vals, [1, 1, d]).unwrap();
                let (_, y) = nr_run(
                    true,
                    &g_slice(vals, [1, 1, d], dev),
                    &g_full([1, 1, d], 0.0, dev),
                    None,
                    None,
                    None,
                    None,
                    0.0,
                    false,
                    DType::F32,
                );
                close_t(
                    &y,
                    &x_c.layer_norm(None, None, 0.0).unwrap(),
                    1e-4,
                    &format!("ext d={d} p={portable}"),
                );
            }
            let sp =
                Tensor::from_slice(&[1.0f32, f32::NAN, 2.0, 3.0, f32::INFINITY, 1.0, 2.0, 3.0], [1, 2, 4])
                    .unwrap();
            let (xo_sp, y_sp) = nr_run(
                true,
                &g_vec(f32_v(&sp), [1, 2, 4], dev),
                &g_full([1, 2, 4], 0.0, dev),
                None,
                None,
                None,
                None,
                1e-5,
                true,
                DType::F32,
            );
            close_t(xo_sp.as_ref().unwrap(), &sp, 0.0, &format!("NaN/Inf x_out p={portable}"));
            close_t(
                &y_sp,
                &sp.layer_norm(None, None, 1e-5).unwrap(),
                0.0,
                &format!("NaN/Inf y p={portable}"),
            );
        });

        // 4. Poisoned-buffer integrity + non-aliasing.
        let (x_orig, d_orig) = (randn(&[2, 5, 32], 7601), randn(&[2, 5, 32], 7602));
        let [x_g, d_g] = to_dev_all([&x_orig, &d_orig], dev, DType::F32);
        let (xo_p, y_p) = nr_run(true, &x_g, &d_g, None, None, None, None, 1e-5, true, DType::F32);
        let xo_p = xo_p.unwrap();
        assert!(xo_p.id() != x_g.id() && y_p.id() != xo_p.id());
        assert_eq!((f32_v(&x_g), f32_v(&d_g)), (f32_v(&x_orig), f32_v(&d_orig)));
        assert!(f32_v(&xo_p).iter().chain(f32_v(&y_p).iter()).all(|v| v.is_finite()));
    }

    // 5. F16 pure + mixed AMP parity + F16 overflow guard + cancellation consistency.
    if folo_core::backend::computes_f16(dev) && has_8 {
        let (x_q, d_q, db_q, g_q, sc_q, sh_q) = (
            f16_randn(&[2, 16, 64], 7701),
            f16_randn(&[2, 16, 64], 7702),
            f16_round(&randn_s(&[64], 7703, 0.25)),
            f16_round(&randn_s(&[2, 64], 7704, 0.3)),
            f16_round(&randn_s(&[2, 64], 7705, 0.3)),
            f16_round(&randn_s(&[2, 64], 7706, 0.3)),
        );
        let (wx, wy) =
            cpu_norm_res_ref(&x_q, &d_q, Some(&db_q), Some(&g_q), Some(&sc_q), Some(&sh_q), 1e-5, true);
        let [xf, df, dbf, gf, scf, shf] =
            to_dev_all([&x_q, &d_q, &db_q, &g_q, &sc_q, &sh_q], dev, DType::F16);
        let (xo16, y16) =
            nr_run(true, &xf, &df, Some(&dbf), Some(&gf), Some(&scf), Some(&shf), 1e-5, true, DType::F16);
        assert_eq!((xo16.as_ref().unwrap().dtype(), y16.dtype()), (DType::F16, DType::F16));
        close_t(&f32_t(xo16.as_ref().unwrap()), &wx, 6e-3, "f16 pure adaln x_out");
        close_t(&f32_t(&y16), &wy, 1e-2, "f16 pure adaln y");

        let (g1_c, w_c, b_c) = (randn_s(&[64], 7710, 0.3), randn_w(&[64], 7711), randn_s(&[64], 7712, 0.25));
        let (wx_m, wy_m) =
            cpu_norm_res_ref(&x_q, &d_q, Some(&db_q), Some(&g1_c), Some(&w_c), Some(&b_c), 1e-6, false);
        let [x32, g32, w32, b32] = to_dev_all([&x_q, &g1_c, &w_c, &b_c], dev, DType::F32);
        let (xo_m, y_m) =
            nr_run(false, &x32, &df, Some(&dbf), Some(&g32), Some(&w32), Some(&b32), 1e-6, true, DType::F16);
        assert_eq!((xo_m.as_ref().unwrap().dtype(), y_m.dtype()), (DType::F32, DType::F16));
        close_t(xo_m.as_ref().unwrap(), &wx_m, 2e-5, "mixed affine x_out F32");
        close_t(&f32_t(&y_m), &wy_m, 8e-3, "mixed affine y F16");

        let (ax_c, ad_c, ag_c, aw_c, ab_c) = (
            randn(&[1, 24, 192], 7713),
            f16_randn(&[1, 24, 192], 7714),
            randn_s(&[192], 7715, 0.05),
            randn_w(&[192], 7716),
            randn_s(&[192], 7717, 0.2),
        );
        let (wax, way) =
            cpu_norm_res_ref(&ax_c, &ad_c, None, Some(&ag_c), Some(&aw_c), Some(&ab_c), 1e-6, false);
        let [ax_g, ag_g, aw_g, ab_g] = to_dev_all([&ax_c, &ag_c, &aw_c, &ab_c], dev, DType::F32);
        let ad_g = to_dev(&ad_c, dev, DType::F16);
        let (axo, ay) =
            nr_run(false, &ax_g, &ad_g, None, Some(&ag_g), Some(&aw_g), Some(&ab_g), 1e-6, true, DType::F32);
        assert_eq!((axo.as_ref().unwrap().dtype(), ay.dtype()), (DType::F32, DType::F32));
        close_t(axo.as_ref().unwrap(), &wax, 1e-5, "mixed amp x_out F32");
        close_t(&ay, &way, 2e-4, "mixed amp y F32");
        let aadd = try_gated_residual_add(&ax_g, &ad_g, None, Some(&ag_g), DType::F32).unwrap().unwrap();
        close_t(&aadd, &wax, 1e-5, "mixed amp gated_res_add F32");

        let (nx_c, nd_c, ng_c) =
            (f16_randn(&[2, 16, 4, 4], 7720), f16_randn(&[2, 16, 4, 4], 7721), randn_s(&[16], 7722, 0.3));
        let got_n = try_gated_residual_add_nchw(
            &to_dev(&nx_c, dev, DType::F16),
            &to_dev(&nd_c, dev, DType::F16),
            None,
            Some(&to_dev(&ng_c, dev, DType::F32)),
            DType::F16,
        )
        .unwrap()
        .unwrap();
        assert_eq!(got_n.dtype(), DType::F16);
        close_t(
            &f32_t(&got_n),
            &cpu_residual_ref(&nx_c, &nd_c, None, Some(&ng_c), true),
            6e-3,
            "mixed nchw f16",
        );

        let ov_vals = [65_520.0f32, 65_519.0, f32::NAN, 1.0];
        let (x_ov, z_ov) = (g_slice(&ov_vals, [1, 1, 4], dev), g_full([1, 1, 4], 0.0, dev));
        assert_f16_ov4(&f32_v(
            &try_gated_residual_add(&x_ov, &z_ov, None, None, DType::F16).unwrap().unwrap(),
        ));
        let (_, nr_ov_t) = nr_run(
            true,
            &to_dev(&Tensor::ones([1, 2, 4]), dev, DType::F16),
            &to_dev(&Tensor::zeros([1, 2, 4]), dev, DType::F16),
            None,
            None,
            None,
            Some(&g_slice(&ov_vals, [1, 4], dev)),
            1.0,
            false,
            DType::F16,
        );
        assert_f16_ov4(&f32_v(&nr_ov_t));

        for (vals_x, vals_d, shape, tag) in [
            (&[1024.0f32, 1024.0][..], &[0.125f32, -0.125][..], [1, 1, 2], "scalar F16 cancel"),
            (&[1024.0f32; 4][..], &[0.125f32, -0.125, 0.125, -0.125][..], [1, 1, 4], "vec4 F16 cancel"),
        ] {
            let d = shape[2];
            let [xg, dg, gg, zmod] = to_dev_all(
                [
                    &Tensor::from_slice(vals_x, shape).unwrap(),
                    &Tensor::from_slice(vals_d, shape).unwrap(),
                    &Tensor::ones([1, d]),
                    &Tensor::zeros([1, d]),
                ],
                dev,
                DType::F16,
            );
            let x_unfused = xg.add(&dg.mul(&gg.reshape([1, 1, d]).unwrap()).unwrap()).unwrap();
            let y_unfused = x_unfused.layer_norm_adaln(None, None, Some(&zmod), Some(&zmod), 1e-5).unwrap();
            for wx in [true, false] {
                let (xo, y) =
                    nr_run(true, &xg, &dg, None, Some(&gg), Some(&zmod), Some(&zmod), 1e-5, wx, DType::F16);
                if let Some(xo) = xo {
                    assert_eq!(f32_v(&xo), f32_v(&x_unfused), "{tag} wx={wx} x_out");
                }
                assert_eq!(f32_v(&y), f32_v(&y_unfused), "{tag} wx={wx} y");
            }
        }
    }

    // 5b. Extreme-scale & cancellation-sensitive non-power-of-two rows on subgroup & portable paths.
    let (c1e5_a, c1e5_b) = (100_000.0f32 + 1.0 / 64.0, 100_000.0f32 + 3.0 / 64.0);
    for_portable(|portable| {
        let tag = if portable { "portable" } else { "sg" };
        for (vals, eps, label) in [
            (&[c1e5_a, c1e5_a, c1e5_a][..], 1e-5f32, "const 1e5+1/64 d=3"),
            (&[c1e5_b, c1e5_b, c1e5_b][..], 1e-5f32, "const 1e5+3/64 d=3"),
            (&[1e37f32, 1e37, 1e37][..], 1e-5f32, "const 1e37 d=3"),
            (&[1e20f32, 1e20, 1e20, 1e20, 1e20][..], 1e-5, "const 1e20 d=5"),
            (&[1e37f32, 1e37 + 1e30, 1e37 - 1e30][..], 1e-5, "near-const 1e37 d=3"),
            (&[1e-35f32, 1e-35, 1e-35][..], 1e-5, "const 1e-35 d=3 eps>0"),
            (&[1e-35f32, 2e-35, 3e-35][..], 0.0, "tiny 1e-35 d=3 eps=0"),
            (&[1e37f32, 1e37, 1e37][..], 0.0, "const 1e37 d=3 eps=0"),
        ] {
            let d = vals.len();
            let xc = Tensor::from_vec(vals.to_vec(), [1, 1, d]).unwrap();
            let [xg, zg] = to_dev_all([&xc, &Tensor::zeros([1, 1, d])], dev, DType::F32);
            let is_const = vals.iter().all(|&v| v == vals[0]);
            let want_ln = if is_const && eps > 0.0 {
                Tensor::zeros([1, 1, d])
            } else {
                xc.layer_norm(None, None, eps).unwrap()
            };
            let check = |got: &Tensor, kind: &str| {
                if eps == 0.0 && is_const {
                    assert!(f32_v(got).iter().all(|v| v.is_nan()), "{tag} {kind} {label} expected NaN");
                } else {
                    close_t(got, &want_ln, 1e-4, &format!("{tag} {kind} {label}"));
                }
            };
            check(&xg.layer_norm(None, None, eps).unwrap(), "ln");
            check(&xg.layer_norm_adaln(None, None, None, None, eps).unwrap(), "adaln");
            if has_8 {
                let (_, got_nr) = nr_run(true, &xg, &zg, None, None, None, None, eps, false, DType::F32);
                check(&got_nr, "nr");
            }
        }
    });

    // 5b2. Asymmetric 1-ULP extreme-scale row on `WARP_ROW` `layer_norm`.
    if has_sg {
        folo_core::with_grad(|| {
            let a = 2.0f32.powi(100);
            let x_g = g_slice(&[a, a, a, a + 2.0f32.powi(77)], [1, 4], dev);
            let w_g = g_full([4], 1.0, dev).requires_grad_();
            let y_g = x_g.layer_norm(Some(&w_g), None, 1e-5).unwrap();
            let dw_g = y_g.sum_all().unwrap().backward().unwrap().get(&w_g).unwrap().clone();
            close_t(&dw_g, &y_g.reshape([4]).unwrap(), 1e-5, "warp extreme asymmetric fwd vs bwd dweight");
        });
    }

    // 5c. Raw kernel writable buffer alias rejection.
    {
        use crate::kernels::layer_norm::{
            GatedResAddConfig, NormResConfig, gated_residual_add, norm_residual_forward,
        };
        let [bx, bd, bxo, by] = [0; 4].map(|_| ctx.alloc(16 * 4).unwrap());
        let dt = crate::DType::F32;
        let add_cfg = GatedResAddConfig {
            batch: 1,
            mid: 4,
            inner: 4,
            nchw: false,
            x_dtype: dt,
            delta_dtype: dt,
            y_dtype: dt,
        };
        assert!(gated_residual_add(&ctx, bx.raw(), bd.raw(), None, None, bx.raw(), add_cfg).is_err());
        assert!(gated_residual_add(&ctx, bx.raw(), bd.raw(), None, None, bd.raw(), add_cfg).is_err());
        assert!(gated_residual_add(&ctx, bx.raw(), bx.raw(), None, None, by.raw(), add_cfg).is_ok());
        if has_8 {
            let nr_cfg = NormResConfig {
                batch: 1,
                s_len: 4,
                d: 4,
                eps: 1e-5,
                adaln: true,
                x_dtype: dt,
                delta_dtype: dt,
                y_dtype: dt,
            };
            let run_nr =
                |d, xo, y| norm_residual_forward(&ctx, bx.raw(), d, None, None, None, None, xo, y, nr_cfg);
            assert!(run_nr(bd.raw(), Some(bx.raw()), by.raw()).is_err());
            assert!(run_nr(bd.raw(), Some(bxo.raw()), bxo.raw()).is_err());
            assert!(run_nr(bd.raw(), None, bd.raw()).is_err());
            assert!(run_nr(bx.raw(), Some(bxo.raw()), by.raw()).is_ok());
        }
    }

    // 6. Dispatch traces: single dispatch, zero casts/moves, and `WARP_ROW` on subgroup adapters.
    let [x_tr, d_tr, p6_tr] = to_dev_all(
        [&randn(&[2, 16, 64], 7801), &randn(&[2, 16, 64], 7802), &randn_s(&[2, 384], 7803, 0.2)],
        dev,
        DType::F32,
    );
    let sl64 = |p: &Tensor, off: usize| p.narrow(1, off, 64).unwrap().reshape([2, 1, 64]).unwrap();
    let assert_single_warp = |name: &str, f: &dyn Fn()| {
        ctx.trace_begin();
        f();
        let tr = ctx.trace_end();
        assert_eq!((tr.len(), tr[0].name), (1, name));
        if has_sg {
            assert!(tr[0].spec.contains("WARP_ROW=1"), "{name} expected WARP_ROW=1, got {}", tr[0].spec);
        }
    };
    if has_8 {
        assert_single_warp("norm_res_fwd", &|| {
            nr_run(
                true,
                &x_tr,
                &d_tr,
                None,
                Some(&sl64(&p6_tr, 128)),
                Some(&sl64(&p6_tr, 256)),
                Some(&sl64(&p6_tr, 192)),
                1e-5,
                true,
                DType::F32,
            );
        });
    }
    assert_traced_ops(&ctx, &["gated_res_add"], || {
        try_gated_residual_add(&x_tr, &d_tr, None, Some(&sl64(&p6_tr, 320)), DType::F32).unwrap().unwrap()
    });
    assert_traced_ops(&ctx, &["gated_res_add"], || {
        let nx = to_dev(&randn(&[1, 16, 4, 4], 7804), dev, DType::F32);
        let ng = to_dev(&randn_s(&[16], 7805, 0.2), dev, DType::F32);
        try_gated_residual_add_nchw(&nx, &nx, None, Some(&ng), DType::F32).unwrap().unwrap()
    });
    if has_sg {
        assert_single_warp("norm_fwd", &|| {
            x_tr.layer_norm(None, None, 1e-5).unwrap();
        });
        assert_single_warp("norm_fwd", &|| {
            x_tr.rms_norm(None, 1e-5).unwrap();
        });
        assert_single_warp("norm_adaln_fwd", &|| {
            x_tr.layer_norm_adaln(None, None, Some(&sl64(&p6_tr, 64)), Some(&sl64(&p6_tr, 0)), 1e-5).unwrap();
        });
    }

    // 7. ForwardPlans::run_many bit-identical replay including alternating input buffers.
    if has_8 {
        let [nx_p, nd_p, ng_p] = to_dev_all(
            [&randn(&[1, 16, 4, 4], 7810), &randn(&[1, 16, 4, 4], 7811), &randn_s(&[16], 7812, 0.2)],
            dev,
            DType::F32,
        );
        let run_body = |ins: &[&Tensor]| -> folo_core::Result<Vec<Tensor>> {
            let [g1, sh2, sc2, g2] =
                [128, 192, 256, 320].map(|o| ins[2].narrow(1, o, 64).unwrap().reshape([2, 1, 64]).unwrap());
            let (x1, y1) = try_norm_residual_adaln(
                ins[0],
                ins[1],
                None,
                Some(&g1),
                Some(&sc2),
                Some(&sh2),
                1e-5,
                true,
                DType::F32,
            )?
            .unwrap();
            let x1 = x1.unwrap();
            let (_, y_fin) = try_norm_residual_adaln(
                &x1,
                ins[1],
                None,
                Some(&g2),
                Some(&sc2),
                Some(&sh2),
                1e-5,
                false,
                DType::F32,
            )?
            .unwrap();
            let y_add = try_gated_residual_add(&x1, ins[1], None, Some(&g2), DType::F32)?.unwrap();
            let y_nchw = try_gated_residual_add_nchw(ins[3], ins[4], None, Some(&ng_p), DType::F32)?.unwrap();
            Ok(vec![x1, y1, y_fin, y_add, y_nchw])
        };
        check_plans_replay_many(
            77,
            &[&x_tr, &d_tr, &p6_tr, &nx_p, &nd_p],
            &[&ng_p],
            run_body,
            "norm_residual ForwardPlans",
        );

        let [x_alt, d_alt, p6_alt, nx_alt, nd_alt] = to_dev_all(
            [
                &randn(&[2, 16, 64], 7821),
                &randn(&[2, 16, 64], 7822),
                &randn_s(&[2, 384], 7823, 0.25),
                &randn(&[1, 16, 4, 4], 7824),
                &randn(&[1, 16, 4, 4], 7825),
            ],
            dev,
            DType::F32,
        );
        let plans = crate::ForwardPlans::with_enabled(true);
        let sets: [&[&Tensor]; 2] =
            [&[&x_tr, &d_tr, &p6_tr, &nx_p, &nd_p], &[&x_alt, &d_alt, &p6_alt, &nx_alt, &nd_alt]];
        let fresh: Vec<Vec<Vec<u32>>> =
            sets.iter().map(|ins| run_body(ins).unwrap().iter().map(bits_v).collect()).collect();
        assert_ne!(fresh[0][1], fresh[1][1], "alternating inputs must differ");
        for step in 0..5 {
            let idx = step % 2;
            let got: Vec<Vec<u32>> = plans
                .run_many(&[78], sets[idx], &|v| v(&ng_p), run_body)
                .unwrap()
                .iter()
                .map(bits_v)
                .collect();
            assert_eq!(got, fresh[idx], "alternating ForwardPlans replay step {step}");
        }
        assert!(plans.replays() >= 3 && plans.refusal().is_none());
    }
    assert_registered(&ctx);
}
