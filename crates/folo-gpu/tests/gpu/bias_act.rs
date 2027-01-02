//! Integration tests for differentiable fused GPU `try_bias_act` (`GELU`/`SiLU`) and `try_bias_mask_softmax`.

use folo_core::rng::Rng;
use folo_core::{DType, Tensor};
use folo_gpu::{BiasAct, try_bias_act, try_bias_mask_softmax};

use crate::{
    PoisonGuard, TEST_LOCK, assert_all_finite, assert_all_zero, assert_close, assert_deterministic,
    assert_modified_in_place, assert_nan_pattern_matches, assert_ops, assert_plan_replays, assert_registered,
    assert_vram_less, check_grad, check_named_grads, check_unscaled_grads, cpu_leaf, f32_bits, f32s,
    gpu_finite_diff_sampled, leaf, maybe_leaf, maybe_leaf_cpu, op_names, private_dev, private_no_f16_dev,
    randn, randn_s, rounded, rounded_leaf, to_dev, to_f32_t, trace_ops, zeros_on,
};

fn ba(x: &Tensor, b: Option<&Tensor>, act: BiasAct, dt: DType) -> Tensor {
    try_bias_act(x, b, act, dt).unwrap().unwrap()
}
fn sbm(s: &Tensor, b: &Tensor, m: Option<&Tensor>) -> Tensor {
    try_bias_mask_softmax(s, b, m).unwrap().unwrap()
}
fn unf_ba(x: &Tensor, b: Option<&Tensor>, act: BiasAct, dt: DType) -> Tensor {
    let z = b.map_or_else(|| to_f32_t(x), |b| to_f32_t(x).add(&to_f32_t(b)).unwrap());
    let y = match act {
        BiasAct::Gelu => z.gelu(),
        BiasAct::Silu => z.silu(),
    }
    .unwrap();
    if y.dtype() == dt { y } else { y.to_dtype(dt).unwrap() }
}
fn unf_sbm(s: &Tensor, b: &Tensor, m: Option<&Tensor>) -> Tensor {
    let z = s.add(b).unwrap();
    m.map_or(z.clone(), |m| z.add(m).unwrap()).softmax(3).unwrap()
}

#[test]
fn bias_act_parity_fd_scaler_plans_determinism_and_edges() {
    let _read = TEST_LOCK.read().unwrap_or_else(|e| e.into_inner());
    let Some((dev, ctx)) = private_dev() else { return };
    let Some((dev_nf, ctx_nf)) = private_no_f16_dev() else { return };
    let has_f16 = folo_core::backend::computes_f16(dev);

    // 1. Forward + backward parity across 1D/2D/3D, odd scalar, vec4, and split-K shapes for GELU & SiLU.
    let shapes: &[&[usize]] = &[&[19], &[7, 19], &[2, 16, 128], &[1, 513, 19], &[1, 1604, 1536]];
    let modes: &[(&str, [DType; 3])] = if has_f16 {
        &[
            ("F32", [DType::F32; 3]),
            ("AMP16", [DType::F16, DType::F32, DType::F16]),
            ("AMP32", [DType::F16, DType::F32, DType::F32]),
            ("F16", [DType::F16; 3]),
        ]
    } else {
        &[("F32", [DType::F32; 3])]
    };
    for (si, &sh) in shapes.iter().enumerate() {
        let (d, sd) = (*sh.last().unwrap(), 16000 + si as u64 * 31);
        let (xc, bc, gc) = (randn_s(sh, sd, 0.9), randn_s(&[d], sd + 1, 0.3), randn_s(sh, sd + 2, 0.35));
        for &act in &[BiasAct::Gelu, BiasAct::Silu] {
            for &(mlbl, [xd, bd, yd]) in modes {
                if d >= 512 && mlbl == "F16" {
                    continue;
                }
                let (at, rt) = if [xd, bd, yd].contains(&DType::F16) {
                    (4e-2, 4e-2)
                } else if d >= 512 {
                    (2e-3, 1e-3)
                } else {
                    (5e-4, 5e-4)
                };
                let (xr, br) = (rounded_leaf(&xc, xd), rounded_leaf(&bc, bd));
                let yr = unf_ba(&xr, Some(&br), act, yd);
                let gref = yr.backward_with(&rounded(&gc, yd)).unwrap();
                let (xg, bg) = (leaf(&xc, dev, xd), leaf(&bc, dev, bd));
                let yg = ba(&xg, Some(&bg), act, yd);
                assert_eq!(yg.dtype(), yd);
                assert_close(&yg, &yr, at, rt, mlbl);
                let ggot = yg.backward_with(&to_dev(&gc, dev, yd)).unwrap();
                assert_eq!((ggot.get(&xg).unwrap().dtype(), ggot.get(&bg).unwrap().dtype()), (xd, bd));
                check_named_grads(&ggot, &gref, &[("dx", &xg, &xr), ("db", &bg, &br)], at, rt, mlbl);
            }
        }
    }

    // 2. Partial-grad subsets, bias=None, non-contiguous view, FD, GradScaler, extreme/NaN, MIP, !f16, plans, det, VRAM.
    let (xc, bc, gc) =
        (randn_s(&[2, 6, 32], 16401, 0.7), randn_s(&[32], 16402, 0.3), randn_s(&[2, 6, 32], 16403, 0.4));
    let gg_c = to_dev(&gc, dev, DType::F32);
    for (rx, rb, hb) in [(true, false, true), (true, false, false), (false, true, true), (false, false, true)]
    {
        let (xg, bg) =
            (maybe_leaf(&xc, dev, DType::F32, rx), hb.then(|| maybe_leaf(&bc, dev, DType::F32, rb)));
        let (xr, br) = (maybe_leaf_cpu(&xc, rx), hb.then(|| maybe_leaf_cpu(&bc, rb)));
        let (yr, yg) = (
            unf_ba(&xr, br.as_ref(), BiasAct::Gelu, DType::F32),
            ba(&xg, bg.as_ref(), BiasAct::Gelu, DType::F32),
        );
        assert_close(&yg, &yr, 1e-4, 1e-4, "sub");
        if !rx && !rb {
            assert!(!yg.requires_grad());
            continue;
        }
        let (gr, (gg, ops)) =
            (yr.backward_with(&gc).unwrap(), trace_ops(&ctx, || yg.backward_with(&gg_c).unwrap()));
        assert_eq!(op_names(&ops), vec![if rx && !rb { "bias_act_bwd_dx" } else { "bias_act_bwd" }]);
        if rx {
            check_grad(&gg, &gr, &xg, &xr, 2e-4, 2e-4, "sub dx");
        } else {
            assert!(gg.get(&xg).is_none());
        }
        if rb {
            check_grad(&gg, &gr, bg.as_ref().unwrap(), br.as_ref().unwrap(), 2e-4, 2e-4, "sub db");
        }
    }
    let (wc, bnc) = (randn_s(&[3, 10, 24], 16420, 0.6), randn_s(&[10], 16421, 0.3));
    let (xnr, bnr) = (cpu_leaf(&wc.narrow(0, 1, 2).unwrap().transpose(1, 2).unwrap()), cpu_leaf(&bnc));
    let (xng, bng) = (
        to_dev(&wc, dev, DType::F32)
            .narrow(0, 1, 2)
            .unwrap()
            .transpose(1, 2)
            .unwrap()
            .detach()
            .requires_grad_(),
        leaf(&bnc, dev, DType::F32),
    );
    let (yr, yg) = (
        unf_ba(&xnr, Some(&bnr), BiasAct::Gelu, DType::F32),
        ba(&xng, Some(&bng), BiasAct::Gelu, DType::F32),
    );
    assert_close(&yg, &yr, 1e-4, 1e-4, "nc");
    check_named_grads(
        &yg.mul(&yg).unwrap().sum_all().unwrap().backward().unwrap(),
        &yr.mul(&yr).unwrap().sum_all().unwrap().backward().unwrap(),
        &[("dx", &xng, &xnr), ("db", &bng, &bnr)],
        2e-4,
        2e-4,
        "nc",
    );

    for act in [BiasAct::Gelu, BiasAct::Silu] {
        let (x0, b0, w) = (
            to_dev(&randn_s(&[2, 3, 9], 16500 + act.code() as u64, 0.8), dev, DType::F32),
            to_dev(&randn_s(&[9], 16510 + act.code() as u64, 0.4), dev, DType::F32),
            to_dev(&randn_s(&[2, 3, 9], 16520, 0.5), dev, DType::F32),
        );
        gpu_finite_diff_sampled(
            &[x0, b0],
            |x| ba(&x[0], Some(&x[1]), act, DType::F32).mul(&w).unwrap(),
            Some(48),
            3e-3,
            "fd ba",
        );
    }
    if has_f16 {
        let (x1, b1, g1) = (
            randn_s(&[2, 16, 64], 16601, 0.6),
            randn_s(&[64], 16602, 0.2),
            randn_s(&[2, 16, 64], 16603, 0.25),
        );
        for &(act, odt) in &[(BiasAct::Gelu, DType::F16), (BiasAct::Silu, DType::F32)] {
            let ((xr, br), (xg, bg)) = (
                (rounded_leaf(&x1, DType::F16), rounded_leaf(&b1, DType::F32)),
                (leaf(&x1, dev, DType::F16), leaf(&b1, dev, DType::F32)),
            );
            let gr = unf_ba(&xr, Some(&br), act, odt).backward_with(&rounded(&g1, odt)).unwrap();
            let gg = ba(&xg, Some(&bg), act, odt)
                .backward_with(&to_dev(&g1.mul_scalar(65536.0).unwrap(), dev, odt))
                .unwrap();
            check_unscaled_grads(&gg, &gr, 65536.0, &[("dx", &xg, &xr), ("db", &bg, &br)], 4e-2, "scaler ba");
        }
    }
    let vals =
        [f32::NEG_INFINITY, -100.0, -12.0, -10.0, -1.5, 0.0, 1.5, 10.0, 12.0, 100.0, f32::NAN, f32::INFINITY];
    for act in [BiasAct::Gelu, BiasAct::Silu] {
        let (xe, be, ge) = (
            Tensor::from_slice(&vals, [1, 12]).unwrap(),
            Tensor::from_vec(vec![0.1; 12], [12]).unwrap(),
            Tensor::from_vec(vec![0.5; 12], [1, 12]).unwrap(),
        );
        let ((xr, br), (xg, bg)) =
            ((cpu_leaf(&xe), cpu_leaf(&be)), (leaf(&xe, dev, DType::F32), leaf(&be, dev, DType::F32)));
        let (yr, yg) = (unf_ba(&xr, Some(&br), act, DType::F32), ba(&xg, Some(&bg), act, DType::F32));
        assert_nan_pattern_matches(&yg, &yr, 1e-4, 1e-4, "ext fwd");
        assert_nan_pattern_matches(
            yg.backward_with(&to_dev(&ge, dev, DType::F32)).unwrap().get(&xg).unwrap(),
            yr.backward_with(&ge).unwrap().get(&xr).unwrap(),
            1e-4,
            1e-4,
            "ext dx",
        );
    }
    let (xm, bm) =
        (leaf(&randn(&[2, 8, 16], 16701), dev, DType::F32), leaf(&randn(&[16], 16702), dev, DType::F32));
    assert_modified_in_place(&xm, &ba(&xm, Some(&bm), BiasAct::Gelu, DType::F32).sum_all().unwrap());
    assert_modified_in_place(&bm, &ba(&xm, Some(&bm), BiasAct::Silu, DType::F32).sum_all().unwrap());
    let (x32, b32) = (
        leaf(&randn(&[2, 8, 16], 16710), dev_nf, DType::F32),
        leaf(&randn(&[16], 16711), dev_nf, DType::F32),
    );
    let y32 = ba(&x32, Some(&b32), BiasAct::Gelu, DType::F32);
    assert_all_finite(y32.sum_all().unwrap().backward().unwrap().get(&x32).unwrap(), "!f16");
    assert!(
        try_bias_act(
            &to_dev(&randn(&[2, 8, 16], 16710), dev_nf, DType::F16),
            Some(&b32),
            BiasAct::Gelu,
            DType::F32
        )
        .unwrap()
        .is_none()
    );
    assert!(try_bias_act(&x32, Some(&b32), BiasAct::Gelu, DType::F16).unwrap().is_none());

    let mut srng = Rng::seed(16720);
    let bp = to_dev(&Tensor::randn([64], 0.0, 0.2, &mut srng), dev, DType::F32);
    assert_plan_replays(
        721,
        std::slice::from_ref(&bp),
        || to_dev(&Tensor::randn([2, 16, 64], 0.0, 0.6, &mut srng), dev, DType::F32),
        |x| Ok(try_bias_act(x, Some(&bp), BiasAct::Gelu, DType::F32)?.unwrap()),
        "plan ba",
    );

    let (sh, xdt) = ([1usize, 1604, 1536], if has_f16 { DType::F16 } else { DType::F32 });
    let (xb, bb, go) = (
        to_dev(&randn_s(&sh, 16801, 0.6), dev, xdt),
        to_dev(&randn_s(&[1536], 16802, 0.2), dev, DType::F32),
        to_dev(&randn_s(&sh, 16803, 0.3), dev, xdt),
    );
    assert_deterministic(16, "ba det", || {
        let (x, b) = (cpu_leaf(&xb), cpu_leaf(&bb));
        let y = ba(&x, Some(&b), BiasAct::Gelu, xdt);
        let gs = y.backward_with(&go).unwrap();
        (f32_bits(&y), f32_bits(gs.get(&x).unwrap()), f32_bits(gs.get(&b).unwrap()))
    });
    let (xt, bt) = (cpu_leaf(&xb), cpu_leaf(&bb));
    let yt = assert_ops(&ctx, &["bias_act_fwd"], "ba fwd", || ba(&xt, Some(&bt), BiasAct::Gelu, xdt));
    assert_ops(&ctx, &["bias_act_bwd", "split_col_sum_finish"], "ba bwd", || yt.backward_with(&go).unwrap());
    assert_vram_less(
        &ctx,
        1,
        "ba VRAM",
        || ba(&cpu_leaf(&xb), Some(&cpu_leaf(&bb)), BiasAct::Gelu, xdt),
        || unf_ba(&cpu_leaf(&xb), Some(&cpu_leaf(&bb)), BiasAct::Gelu, xdt),
    );
    assert_registered(&ctx, "bias_act");
    assert_registered(&ctx_nf, "bias_act !f16");
}

#[test]
fn bias_mask_softmax_and_poison_zero_dim() {
    {
        let _read = TEST_LOCK.read().unwrap_or_else(|e| e.into_inner());
        let Some((dev, ctx)) = private_dev() else { return };

        // 1. Forward & backward parity across warp/odd/cached/streaming tiers & mask shapes.
        let cases: &[([usize; 4], Option<&[usize]>)] = &[
            ([2, 6, 12, 300], None),
            ([2, 6, 12, 300], Some(&[2, 1, 12, 300])),
            ([2, 4, 8, 64], Some(&[1, 1, 8, 64])),
            ([2, 4, 8, 64], Some(&[8, 64])),
            ([2, 3, 5, 19], Some(&[2, 1, 5, 19])),
            ([1, 1, 2, 4128], Some(&[1, 1, 1, 4128])),
        ];
        for (ci, &(sh, msh)) in cases.iter().enumerate() {
            let sd = 17000 + ci as u64 * 19;
            let (scc, bic, goc) =
                (randn_s(&sh, sd, 0.6), randn_s(&sh, sd + 1, 0.5), randn_s(&sh, sd + 2, 0.4));
            let mkc = msh.map(|ms| {
                Tensor::from_vec(
                    (0..ms.iter().product()).map(|i| if i % 7 == 0 { -1e9 } else { 0.0 }).collect(),
                    ms,
                )
                .unwrap()
            });
            let (scr, bir, mkr) = (cpu_leaf(&scc), cpu_leaf(&bic), mkc.as_ref().map(cpu_leaf));
            let yr = unf_sbm(&scr, &bir, mkr.as_ref());
            let gr = yr.backward_with(&goc).unwrap();
            let (scg, big, mkg) = (
                leaf(&scc, dev, DType::F32),
                leaf(&bic, dev, DType::F32),
                mkc.as_ref().map(|t| leaf(t, dev, DType::F32)),
            );
            let yg = sbm(&scg, &big, mkg.as_ref());
            assert_close(&yg, &yr, 1e-5, 1e-5, "sbm fwd");
            let gg = yg.backward_with(&to_dev(&goc, dev, DType::F32)).unwrap();
            check_named_grads(&gg, &gr, &[("ds", &scg, &scr), ("db", &big, &bir)], 1e-4, 1e-4, "sbm");
            if let (Some(mg), Some(mr)) = (mkg.as_ref(), mkr.as_ref()) {
                check_grad(&gg, &gr, mg, mr, 5e-4, 5e-4, "sbm dm");
            }
        }

        // 2. All-blocked, NaN, all -Inf across all 4 tiers, F16 upstream, FD, MIP, plans, determinism, dispatch.
        let (scc, bic) = (randn_s(&[1, 2, 4, 16], 17301, 0.5), randn_s(&[1, 2, 4, 16], 17302, 0.5));
        let mut mkv = vec![0.0f32; 64];
        mkv[32..48].fill(-1e9);
        let mkc = Tensor::from_vec(mkv, [1, 1, 4, 16]).unwrap();
        let yg = sbm(
            &to_dev(&scc, dev, DType::F32),
            &to_dev(&bic, dev, DType::F32),
            Some(&to_dev(&mkc, dev, DType::F32)),
        );
        assert_all_finite(&yg, "blocked");
        assert_close(&yg, &unf_sbm(&scc, &bic, Some(&mkc)), 1e-5, 1e-5, "blocked");

        let mut sn = f32s(&scc);
        sn[17] = f32::NAN;
        let snt = Tensor::from_vec(sn, [1, 2, 4, 16]).unwrap();
        assert_nan_pattern_matches(
            &sbm(&to_dev(&snt, dev, DType::F32), &to_dev(&bic, dev, DType::F32), None),
            &unf_sbm(&snt, &bic, None),
            1e-5,
            1e-5,
            "sbm NaN",
        );

        for &sh @ [b, h, m, n] in &[[1usize, 2, 4, 16], [1, 2, 3, 19], [1, 1, 3, 600], [1, 1, 2, 4128]] {
            let (si, bi, mut mi) = (
                randn_s(&sh, 17305 + n as u64, 0.5),
                randn_s(&sh, 17306 + n as u64, 0.5),
                vec![0.0f32; m * n],
            );
            mi[(m - 1) * n..m * n].fill(f32::NEG_INFINITY);
            let mt = Tensor::from_vec(mi, [1, 1, m, n]).unwrap();
            let ygi = sbm(
                &to_dev(&si, dev, DType::F32),
                &to_dev(&bi, dev, DType::F32),
                Some(&to_dev(&mt, dev, DType::F32)),
            );
            assert_nan_pattern_matches(&ygi, &unf_sbm(&si, &bi, Some(&mt)), 1e-5, 1e-5, "all -Inf");
            let got = f32s(&ygi);
            for bh in 0..b * h {
                assert!(
                    got[(bh * m + m - 1) * n..(bh * m + m) * n].iter().all(|v| v.is_nan())
                        && got[bh * m * n..(bh * m + 1) * n].iter().all(|v| v.is_finite())
                );
            }
        }

        if folo_core::backend::computes_f16(dev) {
            let sh = [2usize, 4, 8, 32];
            let (sf, bf, mf, gf) = (
                randn_s(&sh, 17308, 0.5),
                randn_s(&sh, 17309, 0.5),
                randn_s(&[2, 1, 8, 32], 17310, 0.2),
                randn_s(&sh, 17311, 0.4),
            );
            let ([sr, br, mr], [sg, bg, mg]) =
                ([&sf, &bf, &mf].map(cpu_leaf), [&sf, &bf, &mf].map(|t| leaf(t, dev, DType::F32)));
            let grf = unf_sbm(&sr, &br, Some(&mr)).backward_with(&rounded(&gf, DType::F16)).unwrap();
            let ggf = sbm(&sg, &bg, Some(&mg)).backward_with(&to_dev(&gf, dev, DType::F16)).unwrap();
            assert_eq!(ggf.get(&sg).unwrap().dtype(), DType::F32);
            check_named_grads(&ggf, &grf, &[("ds", &sg, &sr), ("db", &bg, &br)], 5e-4, 5e-4, "sbm f16-g");
            check_grad(&ggf, &grf, &mg, &mr, 1e-3, 1e-3, "sbm f16-g dm");
        }

        let (s0, b0, m0, w) = (
            to_dev(&randn_s(&[1, 2, 4, 12], 17310, 0.5), dev, DType::F32),
            to_dev(&randn_s(&[1, 2, 4, 12], 17311, 0.5), dev, DType::F32),
            to_dev(&randn_s(&[1, 1, 4, 12], 17312, 0.3), dev, DType::F32),
            to_dev(&randn_s(&[1, 2, 4, 12], 17313, 0.5), dev, DType::F32),
        );
        gpu_finite_diff_sampled(
            &[s0, b0, m0],
            |x| sbm(&x[0], &x[1], Some(&x[2])).mul(&w).unwrap(),
            Some(48),
            3e-3,
            "fd sbm",
        );
        let pm = sbm(&leaf(&scc, dev, DType::F32), &leaf(&bic, dev, DType::F32), None);
        assert_modified_in_place(&pm, &pm.sum_all().unwrap());
        let mut srng = Rng::seed(17320);
        let (bp, mp) = (
            to_dev(&Tensor::randn([1, 4, 8, 32], 0.0, 0.5, &mut srng), dev, DType::F32),
            zeros_on([1, 1, 8, 32], DType::F32, dev),
        );
        assert_plan_replays(
            723,
            &[bp.clone(), mp.clone()],
            || to_dev(&Tensor::randn([1, 4, 8, 32], 0.0, 0.5, &mut srng), dev, DType::F32),
            |x| Ok(try_bias_mask_softmax(x, &bp, Some(&mp))?.unwrap()),
            "plan sbm",
        );

        let (sb, bb, gb) = (
            to_dev(&randn_s(&[2, 6, 32, 300], 17401, 0.5), dev, DType::F32),
            to_dev(&randn_s(&[2, 6, 32, 300], 17402, 0.5), dev, DType::F32),
            to_dev(&randn_s(&[2, 6, 32, 300], 17403, 0.3), dev, DType::F32),
        );
        assert_deterministic(16, "sbm det", || {
            let (s, b) = (cpu_leaf(&sb), cpu_leaf(&bb));
            let y = sbm(&s, &b, None);
            let gs = y.backward_with(&gb).unwrap();
            (f32_bits(&y), f32_bits(gs.get(&s).unwrap()), f32_bits(gs.get(&b).unwrap()))
        });
        let (st, bt) = (cpu_leaf(&sb), cpu_leaf(&bb));
        let yt = assert_ops(&ctx, &["softmax_bias_mask_fwd"], "sbm fwd", || sbm(&st, &bt, None));
        assert_ops(&ctx, &["softmax_bwd_rows"], "sbm bwd", || yt.backward_with(&gb).unwrap());
        assert_registered(&ctx, "sbm");
    }

    // 3. Zero-dim under PoisonGuard.
    let _poison = PoisonGuard::enable();
    let Some((pdev, pctx)) = private_dev() else { return };
    for (sh, d) in [(&[0usize, 16][..], 16usize), (&[2, 0, 16][..], 16), (&[2, 0][..], 0)] {
        let (x, b) =
            (zeros_on(sh, DType::F32, pdev).requires_grad_(), leaf(&randn(&[d], 17501), pdev, DType::F32));
        let gs = ba(&x, Some(&b), BiasAct::Gelu, DType::F32)
            .backward_with(&zeros_on(sh, DType::F32, pdev))
            .unwrap();
        assert_eq!((gs.get(&x).unwrap().dims(), gs.get(&b).unwrap().dims()), (sh, &[d][..]));
        if d > 0 {
            assert_all_zero(gs.get(&b).unwrap(), "z ba db");
        }
    }
    for sh in [[0usize, 2, 4, 16], [2, 2, 0, 16], [2, 2, 4, 0]] {
        let [s, b] = [(); 2].map(|_| zeros_on(sh, DType::F32, pdev).requires_grad_());
        let gs = sbm(&s, &b, None).backward_with(&zeros_on(sh, DType::F32, pdev)).unwrap();
        assert_eq!((gs.get(&s).unwrap().dims(), gs.get(&b).unwrap().dims()), (&sh[..], &sh[..]));
    }
    assert_registered(&pctx, "bias poison");
}
