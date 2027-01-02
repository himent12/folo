//! Integration tests for differentiable fused GPU `try_bias_act` (`GELU` & `SiLU`) and
//! `try_bias_mask_softmax`: F32/F16/mixed-AMP parity across scalar/vec4/split-K/warp/cached/streaming
//! tiers, partial grads, non-contiguous views, GPU finite-difference checks, `GradScaler`, extreme/NaN
//! edges, `ModifiedInPlace`, `!shader_f16`, `ForwardPlans`, 16-replay bitwise determinism, dispatch
//! collapse, peak/tape VRAM, and zero-dim `PoisonGuard`.

use folo_core::rng::Rng;
use folo_core::{DType, Tensor, no_grad};
use folo_gpu::{BiasAct, try_bias_act, try_bias_mask_softmax};

use crate::{
    PoisonGuard, TEST_LOCK, assert_all_finite, assert_all_zero, assert_close, assert_deterministic,
    assert_modified_in_place, assert_nan_pattern_matches, assert_ops, assert_plan_replays, assert_registered,
    assert_vram_less, check_grad, check_named_grads, check_unscaled_grads, f32_bits, f32s,
    gpu_finite_diff_sampled, leaf, maybe_leaf, maybe_leaf_cpu, op_names, private_dev, private_no_f16_dev,
    randn, randn_s, rounded, rounded_leaf, to_dev, to_f32_t, trace_ops, zeros_on,
};

fn ba(x: &Tensor, bias: Option<&Tensor>, act: BiasAct, out_dt: DType) -> Tensor {
    try_bias_act(x, bias, act, out_dt).unwrap().unwrap()
}

fn sbm(scores: &Tensor, bias: &Tensor, mask: Option<&Tensor>) -> Tensor {
    try_bias_mask_softmax(scores, bias, mask).unwrap().unwrap()
}

fn unfused_bias_act(x: &Tensor, bias: Option<&Tensor>, act: BiasAct, out_dt: DType) -> Tensor {
    let mut z = to_f32_t(x);
    if let Some(b) = bias {
        z = z.add(&to_f32_t(b)).unwrap();
    }
    let y = match act {
        BiasAct::Gelu => z.gelu().unwrap(),
        BiasAct::Silu => z.silu().unwrap(),
    };
    if y.dtype() == out_dt { y } else { y.to_dtype(out_dt).unwrap() }
}

fn unfused_bias_mask_softmax(scores: &Tensor, bias: &Tensor, mask: Option<&Tensor>) -> Tensor {
    let mut s = scores.add(bias).unwrap();
    if let Some(mk) = mask {
        s = s.add(mk).unwrap();
    }
    s.softmax(3).unwrap()
}

#[test]
fn bias_act_parity_fd_scaler_plans_determinism_and_edges() {
    let _read = TEST_LOCK.read().unwrap_or_else(|e| e.into_inner());
    let Some((dev, ctx)) = private_dev() else { return };
    let Some((dev_nof16, ctx_nof16)) = private_no_f16_dev() else { return };
    let has_f16 = folo_core::backend::computes_f16(dev);

    // 1. Forward + backward parity across 1-D/2-D/3-D, odd scalar, vec4, and split-K shapes
    //    (DINOv2-S MLP `1604x1536` and SparseRefine FFN `1200x512`) for GELU & SiLU.
    let shapes: &[(&str, &[usize])] = &[
        ("1d odd", &[19]),
        ("1d vec4", &[64]),
        ("2d odd", &[7, 19]),
        ("3d odd", &[2, 5, 19]),
        ("3d vec4", &[2, 16, 128]),
        ("split-K odd", &[1, 513, 19]),
        ("split-K SparseFFN", &[4, 300, 512]),
        ("split-K DINOv2 MLP", &[1, 1604, 1536]),
    ];
    let mut modes = vec![("F32", DType::F32, DType::F32, DType::F32)];
    if has_f16 {
        modes.push(("AMP fc1 F16+F32->F16", DType::F16, DType::F32, DType::F16));
        modes.push(("AMP ffn1 F16+F32->F32", DType::F16, DType::F32, DType::F32));
        modes.push(("mixed F16+F16->F32", DType::F16, DType::F16, DType::F32));
        modes.push(("pure F16", DType::F16, DType::F16, DType::F16));
        modes.push(("F32->F16", DType::F32, DType::F32, DType::F16));
    }

    for (si, &(label, shape)) in shapes.iter().enumerate() {
        let d = *shape.last().unwrap();
        let seed = 16000 + si as u64 * 31;
        let (x_c, b_c, g_c) =
            (randn_s(shape, seed, 0.9), randn_s(&[d], seed + 1, 0.3), randn_s(shape, seed + 2, 0.35));

        for &act in &[BiasAct::Gelu, BiasAct::Silu] {
            for &(mlbl, x_dt, b_dt, y_dt) in &modes {
                // Keep split-K giant test fast while covering both AMP and F32 thoroughly.
                if d >= 512 && matches!(mlbl, "mixed F16+F16->F32" | "pure F16" | "F32->F16") {
                    continue;
                }
                let is_half = x_dt == DType::F16 || b_dt == DType::F16 || y_dt == DType::F16;
                let (atol, rtol) = if is_half {
                    (4e-2, 4e-2)
                } else if d >= 512 {
                    (2e-3, 1e-3)
                } else {
                    (5e-4, 5e-4)
                };

                let (xr, br, gr_up) =
                    (rounded_leaf(&x_c, x_dt), rounded_leaf(&b_c, b_dt), rounded(&g_c, y_dt));
                let yr = unfused_bias_act(&xr, Some(&br), act, y_dt);
                let g_ref = yr.backward_with(&gr_up).unwrap();

                let (xg, bg, gg_up) = (leaf(&x_c, dev, x_dt), leaf(&b_c, dev, b_dt), to_dev(&g_c, dev, y_dt));
                let yg = ba(&xg, Some(&bg), act, y_dt);
                assert_eq!(yg.dtype(), y_dt);
                assert_close(&yg, &yr, atol, rtol, &format!("ba fwd {act:?} {label} {mlbl}"));

                let g_got = yg.backward_with(&gg_up).unwrap();
                assert_eq!((g_got.get(&xg).unwrap().dtype(), g_got.get(&bg).unwrap().dtype()), (x_dt, b_dt));
                check_named_grads(
                    &g_got,
                    &g_ref,
                    &[("dx", &xg, &xr), ("db", &bg, &br)],
                    atol,
                    rtol,
                    &format!("ba {act:?} {label} {mlbl}"),
                );
            }
        }
    }

    // 2. Partial-grad subsets, bias=None, and non-contiguous strided views.
    {
        let (b, s, d) = (2usize, 6usize, 32usize);
        let (x_c, b_c, g_c) =
            (randn_s(&[b, s, d], 16401, 0.7), randn_s(&[d], 16402, 0.3), randn_s(&[b, s, d], 16403, 0.4));
        let g_g = to_dev(&g_c, dev, DType::F32);

        for &act in &[BiasAct::Gelu, BiasAct::Silu] {
            for (rx, rb, has_b) in
                [(true, false, true), (true, false, false), (false, true, true), (false, false, true)]
            {
                let (xg, bg) = (
                    maybe_leaf(&x_c, dev, DType::F32, rx),
                    has_b.then(|| maybe_leaf(&b_c, dev, DType::F32, rb)),
                );
                let (xr, br) = (maybe_leaf_cpu(&x_c, rx), has_b.then(|| maybe_leaf_cpu(&b_c, rb)));
                let yr = unfused_bias_act(&xr, br.as_ref(), act, DType::F32);
                let yg = ba(&xg, bg.as_ref(), act, DType::F32);
                assert_close(&yg, &yr, 1e-4, 1e-4, "sub ba fwd");
                if !rx && !rb {
                    assert!(!yg.requires_grad());
                    continue;
                }
                let gr = yr.backward_with(&g_c).unwrap();
                let (gg, bwd_ops) = trace_ops(&ctx, || yg.backward_with(&g_g).unwrap());
                assert_eq!(
                    op_names(&bwd_ops),
                    vec![if rx && !rb { "bias_act_bwd_dx" } else { "bias_act_bwd" }]
                );
                if rx {
                    check_grad(&gg, &gr, &xg, &xr, 2e-4, 2e-4, "sub ba dx");
                } else {
                    assert!(gg.get(&xg).is_none());
                }
                if rb {
                    check_grad(&gg, &gr, bg.as_ref().unwrap(), br.as_ref().unwrap(), 2e-4, 2e-4, "sub ba db");
                } else if let Some(b_t) = bg.as_ref() {
                    assert!(gg.get(b_t).is_none());
                }
            }
        }

        // Non-contiguous offset + transposed input view.
        let (wide_c, b_nc_c) = (randn_s(&[3, 10, 24], 16420, 0.6), randn_s(&[10], 16421, 0.3));
        let x_nc_r = wide_c.narrow(0, 1, 2).unwrap().transpose(1, 2).unwrap().detach().requires_grad_();
        let b_nc_r = b_nc_c.detach().requires_grad_();
        let y_nc_r = unfused_bias_act(&x_nc_r, Some(&b_nc_r), BiasAct::Gelu, DType::F32);
        let g_nc_r = y_nc_r.mul(&y_nc_r).unwrap().sum_all().unwrap().backward().unwrap();

        let x_nc_g = to_dev(&wide_c, dev, DType::F32)
            .narrow(0, 1, 2)
            .unwrap()
            .transpose(1, 2)
            .unwrap()
            .detach()
            .requires_grad_();
        let b_nc_g = leaf(&b_nc_c, dev, DType::F32);
        let y_nc_g = ba(&x_nc_g, Some(&b_nc_g), BiasAct::Gelu, DType::F32);
        assert_close(&y_nc_g, &y_nc_r, 1e-4, 1e-4, "non-contiguous ba fwd");
        let g_nc_g = y_nc_g.mul(&y_nc_g).unwrap().sum_all().unwrap().backward().unwrap();
        check_named_grads(
            &g_nc_g,
            &g_nc_r,
            &[("dx", &x_nc_g, &x_nc_r), ("db", &b_nc_g, &b_nc_r)],
            2e-4,
            2e-4,
            "non-contiguous ba",
        );
    }

    // 3. GPU finite-difference checks (GELU & SiLU, vec4 & odd scalar).
    for (tag, shape, act) in [
        ("fd gelu vec4", [2usize, 4, 12], BiasAct::Gelu),
        ("fd gelu odd", [2, 3, 9], BiasAct::Gelu),
        ("fd silu vec4", [2, 4, 12], BiasAct::Silu),
        ("fd silu odd", [2, 3, 9], BiasAct::Silu),
    ] {
        let x0 = to_dev(&randn_s(&shape, 16500 + act.code() as u64, 0.8), dev, DType::F32);
        let b0 = to_dev(&randn_s(&[shape[2]], 16510 + act.code() as u64, 0.4), dev, DType::F32);
        let w = to_dev(&randn_s(&shape, 16520, 0.5), dev, DType::F32);
        gpu_finite_diff_sampled(
            &[x0, b0],
            |xs| ba(&xs[0], Some(&xs[1]), act, DType::F32).mul(&w).unwrap(),
            Some(48),
            3e-3,
            tag,
        );
    }

    // 4. GradScaler(65536.0) in F16 AMP (both F16 out and F32 out).
    if has_f16 {
        let loss_scale = 65536.0f32;
        for &(tag, act, out_dt) in &[
            ("scaler gelu F16->F16", BiasAct::Gelu, DType::F16),
            ("scaler silu F16->F32", BiasAct::Silu, DType::F32),
        ] {
            let (x_c, b_c, g_c) = (
                randn_s(&[2, 16, 64], 16601, 0.6),
                randn_s(&[64], 16602, 0.2),
                randn_s(&[2, 16, 64], 16603, 0.25),
            );
            let (xr, br) = (rounded_leaf(&x_c, DType::F16), rounded_leaf(&b_c, DType::F32));
            let gr =
                unfused_bias_act(&xr, Some(&br), act, out_dt).backward_with(&rounded(&g_c, out_dt)).unwrap();
            let (xg, bg) = (leaf(&x_c, dev, DType::F16), leaf(&b_c, dev, DType::F32));
            let yg = ba(&xg, Some(&bg), act, out_dt);
            let gg = yg.backward_with(&to_dev(&g_c.mul_scalar(loss_scale).unwrap(), dev, out_dt)).unwrap();
            check_unscaled_grads(&gg, &gr, loss_scale, &[("dx", &xg, &xr), ("db", &bg, &br)], 4e-2, tag);
        }
    }

    // 5. Extreme/NaN propagation + ModifiedInPlace + `!shader_f16` + `ForwardPlans`.
    {
        let vals = [
            f32::NEG_INFINITY,
            -100.0,
            -12.0,
            -10.0,
            -1.5,
            0.0,
            1.5,
            10.0,
            12.0,
            100.0,
            f32::NAN,
            f32::INFINITY,
        ];
        for &act in &[BiasAct::Gelu, BiasAct::Silu] {
            let (x_c, b_c, g_c) = (
                Tensor::from_slice(&vals, [1, 12]).unwrap(),
                Tensor::from_vec(vec![0.1; 12], [12]).unwrap(),
                Tensor::from_vec(vec![0.5; 12], [1, 12]).unwrap(),
            );
            let (x_r, b_r) = (x_c.detach().requires_grad_(), b_c.detach().requires_grad_());
            let y_r = unfused_bias_act(&x_r, Some(&b_r), act, DType::F32);
            let gs_r = y_r.backward_with(&g_c).unwrap();
            let (x_g, b_g) = (leaf(&x_c, dev, DType::F32), leaf(&b_c, dev, DType::F32));
            let y_g = ba(&x_g, Some(&b_g), act, DType::F32);
            assert_nan_pattern_matches(&y_g, &y_r, 1e-4, 1e-4, &format!("ba extreme/NaN fwd {act:?}"));
            let gs_g = y_g.backward_with(&to_dev(&g_c, dev, DType::F32)).unwrap();
            assert_nan_pattern_matches(
                gs_g.get(&x_g).unwrap(),
                gs_r.get(&x_r).unwrap(),
                1e-4,
                1e-4,
                &format!("ba extreme/NaN dx {act:?}"),
            );
        }

        // ModifiedInPlace on x and bias.
        for (act, seed, mutate_b) in [(BiasAct::Gelu, 16701u64, false), (BiasAct::Silu, 16703, true)] {
            let (xm, bm) = (
                leaf(&randn(&[2, 8, 16], seed), dev, DType::F32),
                leaf(&randn(&[16], seed + 1), dev, DType::F32),
            );
            let ym = ba(&xm, Some(&bm), act, DType::F32);
            assert_modified_in_place(if mutate_b { &bm } else { &xm }, &ym.sum_all().unwrap());
        }

        // `!shader_f16`: F32 fuses cleanly, F16 input/bias/output returns `Ok(None)`.
        let (x32, b32) = (
            leaf(&randn(&[2, 8, 16], 16710), dev_nof16, DType::F32),
            leaf(&randn(&[16], 16711), dev_nof16, DType::F32),
        );
        let y32 = ba(&x32, Some(&b32), BiasAct::Gelu, DType::F32);
        assert_all_finite(&y32, "!f16 ba fwd");
        let g32 = y32.sum_all().unwrap().backward().unwrap();
        assert_all_finite(g32.get(&x32).unwrap(), "!f16 ba dx");
        assert_all_finite(g32.get(&b32).unwrap(), "!f16 ba db");
        let x16 = to_dev(&randn(&[2, 8, 16], 16710), dev_nof16, DType::F16);
        assert!(try_bias_act(&x16, Some(&b32), BiasAct::Gelu, DType::F32).unwrap().is_none());
        assert!(try_bias_act(&x32, Some(&b32), BiasAct::Gelu, DType::F16).unwrap().is_none());

        // `ForwardPlans` bit-exact replay (`no_grad`).
        let mut s_rng = Rng::seed(16720);
        let b_plan = to_dev(&Tensor::randn([64], 0.0, 0.2, &mut s_rng), dev, DType::F32);
        for (id, act) in [(721, BiasAct::Gelu), (722, BiasAct::Silu)] {
            let bp = b_plan.clone();
            assert_plan_replays(
                id,
                std::slice::from_ref(&b_plan),
                || to_dev(&Tensor::randn([2, 16, 64], 0.0, 0.6, &mut s_rng), dev, DType::F32),
                |x| Ok(try_bias_act(x, Some(&bp), act, DType::F32)?.unwrap()),
                &format!("plan bias_act {act:?}"),
            );
        }
    }

    // 6. 16-replay bitwise determinism + dispatch collapse + VRAM check on split-K `[1, 1604, 1536]`.
    {
        let shape = [1usize, 1604, 1536];
        let x_dt = if has_f16 { DType::F16 } else { DType::F32 };
        let (x_b, b_b, go) = (
            to_dev(&randn_s(&shape, 16801, 0.6), dev, x_dt),
            to_dev(&randn_s(&[1536], 16802, 0.2), dev, DType::F32),
            to_dev(&randn_s(&shape, 16803, 0.3), dev, x_dt),
        );

        assert_deterministic(16, "bias_act split-K determinism", || {
            let (x, b) = (x_b.detach().requires_grad_(), b_b.detach().requires_grad_());
            let y = ba(&x, Some(&b), BiasAct::Gelu, x_dt);
            let gs = y.backward_with(&go).unwrap();
            (f32_bits(&y), f32_bits(gs.get(&x).unwrap()), f32_bits(gs.get(&b).unwrap()))
        });

        let (x_tr, b_tr) = (x_b.detach().requires_grad_(), b_b.detach().requires_grad_());
        let y_tr = assert_ops(&ctx, &["bias_act_fwd"], "bias_act single fwd dispatch", || {
            ba(&x_tr, Some(&b_tr), BiasAct::Gelu, x_dt)
        });
        assert_ops(&ctx, &["bias_act_bwd", "split_col_sum_finish"], "bias_act bwd", || {
            y_tr.backward_with(&go).unwrap()
        });

        assert_vram_less(
            &ctx,
            1,
            "fused bias_act tape VRAM",
            || ba(&x_b.detach().requires_grad_(), Some(&b_b.detach().requires_grad_()), BiasAct::Gelu, x_dt),
            || {
                unfused_bias_act(
                    &x_b.detach().requires_grad_(),
                    Some(&b_b.detach().requires_grad_()),
                    BiasAct::Gelu,
                    x_dt,
                )
            },
        );
    }

    assert_registered(&ctx, "bias_act");
    assert_registered(&ctx_nof16, "bias_act !f16");
}

#[test]
fn bias_mask_softmax_parity_fd_plans_determinism_and_edges() {
    let _read = TEST_LOCK.read().unwrap_or_else(|e| e.into_inner());
    let Some((dev, ctx)) = private_dev() else { return };

    // 1. Forward & backward parity across warp vec4 (`N=300`, `N=64`), warp odd (`N=19`),
    //    256t cached (`N=600`, `N=257`), and 256t streaming (`N=4128`) with diverse mask shapes.
    type Case<'a> = (&'a str, [usize; 4], Option<&'a [usize]>);
    let cases: &[Case<'_>] = &[
        ("warp vec4 K=300 no-mask", [2, 6, 12, 300], None),
        ("warp vec4 K=300 cdn-mask", [2, 6, 12, 300], Some(&[2, 1, 12, 300])),
        ("warp vec4 shared-mask", [2, 4, 8, 64], Some(&[1, 1, 8, 64])),
        ("warp vec4 full-mask", [2, 4, 8, 64], Some(&[2, 4, 8, 64])),
        ("warp vec4 2d-mask", [2, 4, 8, 64], Some(&[8, 64])),
        ("warp vec4 key-mask", [2, 4, 8, 64], Some(&[2, 1, 1, 64])),
        ("warp odd N=19", [2, 3, 5, 19], Some(&[2, 1, 5, 19])),
        ("256t cached vec4 N=600", [1, 2, 4, 600], Some(&[1, 1, 4, 600])),
        ("256t cached odd N=257", [1, 2, 4, 257], None),
        ("256t streaming vec4 N=4128", [1, 1, 2, 4128], Some(&[1, 1, 1, 4128])),
    ];
    for (ci, &(label, sh, mask_sh)) in cases.iter().enumerate() {
        let seed = 17000 + ci as u64 * 19;
        let sc_c = randn(&sh, seed).mul_scalar(0.6).unwrap();
        let bi_c = randn(&sh, seed + 1).mul_scalar(0.5).unwrap();
        let go_c = randn(&sh, seed + 2).mul_scalar(0.4).unwrap();
        let mk_c = mask_sh.map(|ms| {
            let n_el: usize = ms.iter().product();
            let v: Vec<f32> = (0..n_el).map(|i| if i % 7 == 0 { -1e9 } else { 0.0 }).collect();
            Tensor::from_vec(v, ms).unwrap()
        });

        let (sc_r, bi_r) = (sc_c.detach().requires_grad_(), bi_c.detach().requires_grad_());
        let mk_r = mk_c.as_ref().map(|t| t.detach().requires_grad_());
        let yr = unfused_bias_mask_softmax(&sc_r, &bi_r, mk_r.as_ref());
        let gr = yr.backward_with(&go_c).unwrap();

        let (sc_g, bi_g) = (leaf(&sc_c, dev, DType::F32), leaf(&bi_c, dev, DType::F32));
        let mk_g = mk_c.as_ref().map(|t| leaf(t, dev, DType::F32));
        let yg = sbm(&sc_g, &bi_g, mk_g.as_ref());
        assert_close(&yg, &yr, 1e-5, 1e-5, &format!("sbm fwd {label}"));

        let gg = yg.backward_with(&to_dev(&go_c, dev, DType::F32)).unwrap();
        check_named_grads(&gg, &gr, &[("dscores", &sc_g, &sc_r), ("dbias", &bi_g, &bi_r)], 1e-4, 1e-4, label);
        if let (Some(mg), Some(mr)) = (mk_g.as_ref(), mk_r.as_ref()) {
            check_grad(&gg, &gr, mg, mr, 5e-4, 5e-4, &format!("sbm dmask {label}"));
        }
    }

    // 2. All-blocked (-1e9) CDN row + NaN propagation + FD check + ModifiedInPlace + ForwardPlans.
    {
        let (sc_c, bi_c) = (randn_s(&[1, 2, 4, 16], 17301, 0.5), randn_s(&[1, 2, 4, 16], 17302, 0.5));
        let mut mk_v = vec![0.0f32; 4 * 16];
        mk_v[2 * 16..3 * 16].fill(-1e9); // entire row 2 blocked
        let mk_c = Tensor::from_vec(mk_v, [1, 1, 4, 16]).unwrap();
        let yr = unfused_bias_mask_softmax(&sc_c, &bi_c, Some(&mk_c));
        let yg = sbm(
            &to_dev(&sc_c, dev, DType::F32),
            &to_dev(&bi_c, dev, DType::F32),
            Some(&to_dev(&mk_c, dev, DType::F32)),
        );
        assert_all_finite(&yg, "all-blocked row finite");
        assert_close(&yg, &yr, 1e-5, 1e-5, "all-blocked row parity");

        // NaN propagation matches unfused softmax.
        let mut sc_nan = f32s(&sc_c);
        sc_nan[17] = f32::NAN;
        let sc_nt = Tensor::from_vec(sc_nan, [1, 2, 4, 16]).unwrap();
        let yr_n = unfused_bias_mask_softmax(&sc_nt, &bi_c, None);
        let yg_n = sbm(&to_dev(&sc_nt, dev, DType::F32), &to_dev(&bi_c, dev, DType::F32), None);
        assert_nan_pattern_matches(&yg_n, &yr_n, 1e-5, 1e-5, "sbm NaN");

        // All-`-Inf` row must portably produce `NaN` (not rely on `0.0 * Inf`) across warp,
        // 256t cached, and 256t streaming paths while leaving sibling rows finite and exact.
        for &(tag, sh) in &[
            ("warp vec4 all -Inf", [1usize, 2, 4, 16]),
            ("warp odd all -Inf", [1, 2, 3, 19]),
            ("256t cached all -Inf", [1, 1, 3, 600]),
            ("256t streaming all -Inf", [1, 1, 2, 4128]),
        ] {
            let [b, h, m, n] = sh;
            let (sc_i, bi_i) = (randn_s(&sh, 17305 + n as u64, 0.5), randn_s(&sh, 17306 + n as u64, 0.5));
            let mut mk_i = vec![0.0f32; m * n];
            let neg_row = m - 1;
            mk_i[neg_row * n..(neg_row + 1) * n].fill(f32::NEG_INFINITY);
            let mk_t = Tensor::from_vec(mk_i, [1, 1, m, n]).unwrap();
            let yr_i = unfused_bias_mask_softmax(&sc_i, &bi_i, Some(&mk_t));
            let yg_i = sbm(
                &to_dev(&sc_i, dev, DType::F32),
                &to_dev(&bi_i, dev, DType::F32),
                Some(&to_dev(&mk_t, dev, DType::F32)),
            );
            assert_nan_pattern_matches(&yg_i, &yr_i, 1e-5, 1e-5, tag);
            let got = f32s(&yg_i);
            for bh in 0..(b * h) {
                let (row0, ok0) = ((bh * m + neg_row) * n, bh * m * n);
                assert!(got[row0..row0 + n].iter().all(|v| v.is_nan()), "{tag}: all-NaN -Inf row (bh={bh})");
                assert!(got[ok0..ok0 + n].iter().all(|v| v.is_finite()), "{tag}: finite row 0 (bh={bh})");
            }
        }

        // `F16` upstream gradient `g` into `try_bias_mask_softmax` backward (`F32` inputs).
        if folo_core::backend::computes_f16(dev) {
            let sh = [2usize, 4, 8, 32];
            let (sc_f, bi_f, mk_f, go_f) = (
                randn_s(&sh, 17308, 0.5),
                randn_s(&sh, 17309, 0.5),
                randn_s(&[2, 1, 8, 32], 17310, 0.2),
                randn_s(&sh, 17311, 0.4),
            );
            let go_f16_r = rounded(&go_f, DType::F16).to_dtype(DType::F32).unwrap();
            let [sc_r, bi_r, mk_r] = [&sc_f, &bi_f, &mk_f].map(|t| t.detach().requires_grad_());
            let gr_f = unfused_bias_mask_softmax(&sc_r, &bi_r, Some(&mk_r)).backward_with(&go_f16_r).unwrap();
            let [sc_g, bi_g, mk_g] = [&sc_f, &bi_f, &mk_f].map(|t| leaf(t, dev, DType::F32));
            let gg_f = sbm(&sc_g, &bi_g, Some(&mk_g)).backward_with(&to_dev(&go_f, dev, DType::F16)).unwrap();
            assert_eq!(gg_f.get(&sc_g).unwrap().dtype(), DType::F32);
            check_named_grads(
                &gg_f,
                &gr_f,
                &[("dscores", &sc_g, &sc_r), ("dbias", &bi_g, &bi_r)],
                5e-4,
                5e-4,
                "sbm f16-g",
            );
            check_grad(&gg_f, &gr_f, &mk_g, &mk_r, 1e-3, 1e-3, "sbm f16-g dmask");
        }

        // GPU finite-difference check.
        let (s0, b0, m0, w) = (
            to_dev(&randn_s(&[1, 2, 4, 12], 17310, 0.5), dev, DType::F32),
            to_dev(&randn_s(&[1, 2, 4, 12], 17311, 0.5), dev, DType::F32),
            to_dev(&randn_s(&[1, 1, 4, 12], 17312, 0.3), dev, DType::F32),
            to_dev(&randn_s(&[1, 2, 4, 12], 17313, 0.5), dev, DType::F32),
        );
        gpu_finite_diff_sampled(
            &[s0, b0, m0],
            |xs| sbm(&xs[0], &xs[1], Some(&xs[2])).mul(&w).unwrap(),
            Some(48),
            3e-3,
            "fd bias_mask_softmax",
        );

        // ModifiedInPlace on output probs.
        let pm = sbm(&leaf(&sc_c, dev, DType::F32), &leaf(&bi_c, dev, DType::F32), None);
        assert_modified_in_place(&pm, &pm.sum_all().unwrap());

        // ForwardPlans bit-exact replay.
        let mut s_rng = Rng::seed(17320);
        let b_plan = to_dev(&Tensor::randn([1, 4, 8, 32], 0.0, 0.5, &mut s_rng), dev, DType::F32);
        let m_plan = to_dev(&Tensor::zeros([1, 1, 8, 32]), dev, DType::F32);
        assert_plan_replays(
            723,
            &[b_plan.clone(), m_plan.clone()],
            || to_dev(&Tensor::randn([1, 4, 8, 32], 0.0, 0.5, &mut s_rng), dev, DType::F32),
            |x| Ok(try_bias_mask_softmax(x, &b_plan, Some(&m_plan))?.unwrap()),
            "plan bias_mask_softmax",
        );
    }

    // 3. 16-replay bitwise determinism + single forward & single backward dispatch.
    {
        let sh = [2usize, 6, 32, 300];
        let (s_b, b_b, g_b) = (
            to_dev(&randn_s(&sh, 17401, 0.5), dev, DType::F32),
            to_dev(&randn_s(&sh, 17402, 0.5), dev, DType::F32),
            to_dev(&randn_s(&sh, 17403, 0.3), dev, DType::F32),
        );
        assert_deterministic(16, "sbm determinism", || {
            let (s, b) = (s_b.detach().requires_grad_(), b_b.detach().requires_grad_());
            let y = sbm(&s, &b, None);
            let gs = y.backward_with(&g_b).unwrap();
            (f32_bits(&y), f32_bits(gs.get(&s).unwrap()), f32_bits(gs.get(&b).unwrap()))
        });

        let (s_tr, b_tr) = (s_b.detach().requires_grad_(), b_b.detach().requires_grad_());
        let y_tr = assert_ops(&ctx, &["softmax_bias_mask_fwd"], "sbm single fwd dispatch", || {
            sbm(&s_tr, &b_tr, None)
        });
        assert_ops(&ctx, &["softmax_bwd_rows"], "sbm bwd", || y_tr.backward_with(&g_b).unwrap());
    }

    assert_registered(&ctx, "bias_mask_softmax");
}

#[test]
fn bias_act_and_bias_softmax_poison_guard_and_zero_dim() {
    let _poison = PoisonGuard::enable();
    let Some((dev, ctx)) = private_dev() else { return };

    // Zero-dim `try_bias_act`: outer==0 (`[0, 16]`, `[2, 0, 16]`) must zero-fill `d_bias`; d==0 (`[2, 0]`) must succeed.
    for (shape, d) in [(&[0usize, 16][..], 16usize), (&[2, 0, 16][..], 16), (&[2, 0][..], 0)] {
        let (x, b) =
            (zeros_on(shape, DType::F32, dev).requires_grad_(), leaf(&randn(&[d], 17501), dev, DType::F32));
        let y = ba(&x, Some(&b), BiasAct::Gelu, DType::F32);
        assert_eq!(y.dims(), shape);
        let gs = y.backward_with(&zeros_on(shape, DType::F32, dev)).unwrap();
        assert_eq!((gs.get(&x).unwrap().dims(), gs.get(&b).unwrap().dims()), (shape, &[d][..]));
        if d > 0 {
            assert_all_zero(gs.get(&b).unwrap(), &format!("zero-dim ba db {shape:?}"));
        }
    }

    // Non-empty poisoned `try_bias_act` (odd scalar + vec4, train + no_grad).
    for &(shape, act) in &[([2usize, 5, 19], BiasAct::Gelu), ([1, 300, 64], BiasAct::Silu)] {
        let (x, b) =
            (leaf(&randn(&shape, 17510), dev, DType::F32), leaf(&randn(&[shape[2]], 17511), dev, DType::F32));
        let y = ba(&x, Some(&b), act, DType::F32);
        assert_all_finite(&y, "poison ba fwd");
        let gs = y.backward_with(&to_dev(&randn(&shape, 17512), dev, DType::F32)).unwrap();
        assert_all_finite(gs.get(&x).unwrap(), "poison ba dx");
        assert_all_finite(gs.get(&b).unwrap(), "poison ba db");
        let _ng = no_grad();
        assert_all_finite(&ba(&x, Some(&b), act, DType::F32), "poison ba no_grad");
    }

    // Zero-dim & poisoned `try_bias_mask_softmax`.
    for sh in [[0usize, 2, 4, 16], [2, 2, 0, 16], [2, 2, 4, 0]] {
        let [s, b] = [(); 2].map(|_| zeros_on(sh, DType::F32, dev).requires_grad_());
        let y = sbm(&s, &b, None);
        assert_eq!(y.dims(), &sh);
        let gs = y.backward_with(&zeros_on(sh, DType::F32, dev)).unwrap();
        assert_eq!((gs.get(&s).unwrap().dims(), gs.get(&b).unwrap().dims()), (&sh[..], &sh[..]));
    }
    let (s_p, b_p) = (
        leaf(&randn(&[2, 3, 5, 19], 17520), dev, DType::F32),
        leaf(&randn(&[2, 3, 5, 19], 17521), dev, DType::F32),
    );
    let y_p = sbm(&s_p, &b_p, None);
    assert_all_finite(&y_p, "poison sbm fwd");
    let g_p = y_p.backward_with(&to_dev(&randn(&[2, 3, 5, 19], 17522), dev, DType::F32)).unwrap();
    assert_all_finite(g_p.get(&s_p).unwrap(), "poison sbm dscores");
    assert_all_finite(g_p.get(&b_p).unwrap(), "poison sbm dbias");

    assert_registered(&ctx, "bias_act & bias_softmax poison");
}
