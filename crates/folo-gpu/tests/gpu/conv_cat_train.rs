//! GPU parity (F32, F16 non-TC, F16 TC, `!shader_f16`), 3x3 + 1x1 + split-K + strided channel-slice,
//! inference AND differentiable training (`dx_i`, `dw`, `db`), finite-difference grad check,
//! `GradScaler(65536)` AMP, duplicate-input & zero-channel branches, `ForwardPlans` 100% replay,
//! `ModifiedInPlace`, NaN, and zero-dim (`poison_uninit(true)`) tests for `Tensor::conv2d_act_cat`.

use folo_core::backend::UnaryOp;
use folo_core::rng::Rng;
use folo_core::{DType, Error as CoreError, Tensor, with_autocast, with_no_grad};
use folo_gpu::TracedOp;
use folo_gpu::kernels::gemm_cat::CAT_STORAGE_BUFFERS;

use super::{
    ConvFixture, ConvInput, ConvPass, PoisonGuard, TEST_LOCK, TcDevs, assert_all_zero,
    assert_modified_in_place, check_conv, check_conv_amp_scaler, check_conv_nan, check_dx, check_grad,
    check_replay, close, conv_params, cpu_leaf, dev_randn, float_dtypes, gpu_finite_diff_check, leaf,
    op_names, private_no_f16_dev, quant_f16, rounded_leaf, to_dev, trace_ops, zeros_on,
};

fn ref_cat(
    xs: &[&Tensor],
    w: &Tensor,
    b: Option<&Tensor>,
    [s, p, d]: [usize; 3],
    act: Option<UnaryOp>,
) -> Tensor {
    let y = Tensor::cat(xs, 1).unwrap().conv2d(w, b, s, p, d, 1).unwrap();
    act.map_or(y.clone(), |op| y.unary(op).unwrap())
}

#[test]
fn conv2d_act_cat_3x3_and_train_parity_f32_f16_tc_nontc_and_no_f16() {
    let _lk = TEST_LOCK.read().unwrap();
    let Some(tc) = TcDevs::new() else { return };
    let Some((dev_nof16, ctx_nof16)) = private_no_f16_dev() else { return };
    let has_7buf = tc.ctx_tc.caps().max_storage_buffers >= CAT_STORAGE_BUFFERS;
    let mut rng = Rng::seed(5301);

    type CatCase = ([usize; 4], &'static [usize], [usize; 4], Option<UnaryOp>, [bool; 3], &'static str);
    let cases: &[CatCase] = &[
        ([2, 16, 6, 6], &[16, 8], [3, 1, 1, 1], Some(UnaryOp::Sigmoid), [true, false, false], "3x3 2p sig"),
        ([2, 8, 5, 7], &[16, 8], [3, 1, 1, 1], Some(UnaryOp::Tanh), [true, true, false], "3x3 odd strided"),
        ([1, 12, 8, 8], &[4, 6, 5], [3, 2, 1, 1], None, [false, false, false], "3x3 3p s2p1"),
        ([1, 8, 7, 7], &[4, 4, 4, 4], [3, 1, 2, 2], Some(UnaryOp::Silu), [true, false, false], "3x3 4p dil2"),
        ([2, 16, 8, 8], &[8, 8, 8], [1, 1, 0, 1], None, [true, false, false], "1x1 3p"),
        (
            [1, 32, 16, 16],
            &[32, 32],
            [3, 1, 1, 1],
            Some(UnaryOp::Sigmoid),
            [true, false, true],
            "3x3 split-K",
        ),
    ];

    for &([b, co, h, w_dim], chs, [k, s, p, dil], act, [bias, strided, split], lbl) in cases {
        let ci: usize = chs.iter().sum();
        let (oh, ow) = ((h + 2 * p - dil * (k - 1) - 1) / s + 1, (w_dim + 2 * p - dil * (k - 1) - 1) / s + 1);
        let inputs = chs
            .iter()
            .enumerate()
            .map(|(i, &c)| {
                let st = strided && i == 0;
                ConvInput::channels(
                    Tensor::randn([b, if st { c + 4 } else { c }, h, w_dim], 0.0, 0.35, &mut rng),
                    st,
                    2,
                    c,
                )
            })
            .collect();
        let case = ConvFixture {
            inputs,
            weight: Tensor::randn([co, ci, k, k], 0.0, 0.25, &mut rng),
            bias: bias.then(|| Tensor::randn([co], 0.0, 0.2, &mut rng)),
            upstream: Tensor::randn([b, co, oh, ow], 0.0, 0.3, &mut rng),
        };
        let cp = conv_params(s, p, dil, 1);
        let fused = |v: &ConvPass| Tensor::conv2d_act_cat(&v.refs(), &v.w, v.b.as_ref(), &cp, act).unwrap();

        for (dt, modes) in tc.conv_modes() {
            let r = case.reference(dt);
            let yr = ref_cat(&r.refs(), &r.w, r.b.as_ref(), [s, p, dil], act);
            let gr = yr.backward_with(&r.go).unwrap();
            for (mode, dev, ctx, is_tc) in modes {
                let v = case.upload(dev, dt, false);
                let check_ops = |ops: &[TracedOp]| {
                    if !has_7buf {
                        return;
                    }
                    let ns = op_names(ops);
                    assert!(ns.contains(if is_tc { &"coop_gemm_cat" } else { &"gemm_cat" }));
                    assert!(!ns.iter().any(|&n| matches!(n, "move" | "move_vec4" | "scatter")));
                    assert!(!(dt == DType::F32 && split) || ns.contains(&"conv_split_finish"));
                };
                with_no_grad(|| fused(&v));
                if dt == DType::F32 {
                    let (inf, ops) = trace_ops(ctx, || with_no_grad(|| fused(&v)));
                    check_ops(&ops);
                    close(&inf, &yr, 5e-4, &format!("cat F32 infer {lbl}"));
                }
                let (y, ops) = trace_ops(ctx, || fused(&v));
                assert_eq!(y.dtype(), dt);
                check_ops(&ops);
                let (gg, tag) = (y.backward_with(&v.go).unwrap(), format!("cat {mode} {lbl}"));
                check_conv(&v, &r, &y, &yr, &gg, &gr, &tag);
                for (i, (x, xr)) in v.xs.iter().zip(&r.xs).enumerate() {
                    check_dx(&gg, &gr, x, xr, &format!("{tag} dx[{i}]"));
                }
            }
            if dt == DType::F32 && !split {
                let v = case.upload(dev_nof16, dt, true);
                let y = with_autocast(true, || fused(&v));
                assert_eq!(y.dtype(), dt);
                let gg = y.backward_with(&v.go).unwrap();
                close(&y, &yr, 5e-4, &format!("cat !f16 {lbl}"));
                check_grad(&gg, &gr, &v.w, &r.w, 2e-3, 2e-3, &format!("cat !f16 dw {lbl}"));
            }
        }
    }
    tc.assert_all_registered(&ctx_nof16);
}

#[test]
fn conv2d_act_cat_grad_check_amp_plan_and_edges() {
    let _poison; // Drop private devices before releasing the later write lock.
    let _lk = TEST_LOCK.read().unwrap();
    let Some(tc) = TcDevs::new() else { return };
    let (dev, cp3, mut rng) = (tc.dev_tc, conv_params(1, 1, 1, 1), Rng::seed(5302));

    for act in [None, Some(UnaryOp::Sigmoid), Some(UnaryOp::Tanh), Some(UnaryOp::Silu)] {
        let ins = [
            dev_randn([1, 2, 3, 3], 0.5, dev, DType::F32, &mut rng),
            dev_randn([1, 3, 3, 3], 0.5, dev, DType::F32, &mut rng),
            dev_randn([4, 5, 3, 3], 0.4, dev, DType::F32, &mut rng),
            dev_randn([4], 0.3, dev, DType::F32, &mut rng),
        ];
        let coeff = dev_randn([1, 4, 3, 3], 0.5, dev, DType::F32, &mut rng);
        gpu_finite_diff_check(
            &ins,
            |x| {
                Tensor::conv2d_act_cat(&[&x[0], &x[1]], &x[2], Some(&x[3]), &cp3, act)
                    .unwrap()
                    .mul(&coeff)
                    .unwrap()
            },
            1e-3,
            &format!("cat fd {act:?}"),
        );
    }

    if tc.has_f16() {
        let xs = [
            Tensor::randn([2, 16, 8, 8], 0.0, 0.35, &mut rng),
            Tensor::randn([2, 8, 8, 8], 0.0, 0.35, &mut rng),
        ];
        let wc = Tensor::randn([16, 24, 3, 3], 0.0, 0.2, &mut rng);
        let bc = Tensor::randn([16], 0.0, 0.15, &mut rng);
        let goc = Tensor::randn([2, 16, 8, 8], 0.0, 0.02, &mut rng);
        check_conv_amp_scaler(
            &tc,
            &xs,
            &wc,
            &bc,
            &goc,
            |x, w, b| ref_cat(x, w, Some(b), [1, 1, 1], Some(UnaryOp::Sigmoid)),
            |x, w, b| Tensor::conv2d_act_cat(x, w, Some(b), &cp3, Some(UnaryOp::Sigmoid)).unwrap(),
            "cat AMP",
        );

        let xs5: Vec<_> = (0..5).map(|_| Tensor::randn([1, 2, 4, 4], 0.0, 0.35, &mut rng)).collect();
        let w5 = Tensor::randn([4, 10, 3, 3], 0.0, 0.2, &mut rng);
        let b5 = Tensor::randn([4], 0.0, 0.15, &mut rng);
        let go5 = Tensor::randn([1, 4, 4, 4], 0.0, 0.25, &mut rng);
        let xr5: Vec<_> = xs5.iter().map(|t| rounded_leaf(t, DType::F16)).collect();
        let (wr5, br5) = (rounded_leaf(&w5, DType::F16), rounded_leaf(&b5, DType::F16));
        let y5r =
            ref_cat(&xr5.iter().collect::<Vec<_>>(), &wr5, Some(&br5), [1, 1, 1], Some(UnaryOp::Sigmoid));
        let g5r = y5r.backward_with(&quant_f16(&go5)).unwrap();
        let xg5: Vec<_> = xs5
            .iter()
            .enumerate()
            .map(|(i, t)| leaf(t, dev, if i % 2 == 0 { DType::F16 } else { DType::F32 }))
            .collect();
        let (wg5, bg5, gog5) =
            (leaf(&w5, dev, DType::F32), leaf(&b5, dev, DType::F32), to_dev(&go5, dev, DType::F16));
        let y5g = with_autocast(true, || {
            Tensor::conv2d_act_cat(
                &xg5.iter().collect::<Vec<_>>(),
                &wg5,
                Some(&bg5),
                &cp3,
                Some(UnaryOp::Sigmoid),
            )
        })
        .unwrap();
        assert_eq!(y5g.dtype(), DType::F16);
        close(&y5g, &y5r, 3e-2, "cat AMP 5-branch");
        let g5g = y5g.backward_with(&gog5).unwrap();
        for (i, (xg, xr)) in xg5.iter().zip(&xr5).enumerate() {
            assert_eq!(g5g.get(xg).unwrap().dtype(), xg.dtype());
            check_grad(&g5g, &g5r, xg, xr, 4e-2, 4e-2, &format!("cat AMP dx[{i}]"));
        }
        assert_eq!(
            (g5g.get(&wg5).unwrap().dtype(), g5g.get(&bg5).unwrap().dtype()),
            (DType::F32, DType::F32)
        );
        check_grad(&g5g, &g5r, &wg5, &wr5, 4e-2, 4e-2, "cat AMP dw");
        check_grad(&g5g, &g5r, &bg5, &br5, 4e-2, 4e-2, "cat AMP db");

        let (nc0, nc1_base) = (leaf(&xs5[0], dev, DType::F16), leaf(&xs5[1], dev, DType::F32));
        let wnc = Tensor::randn([4, 4, 3, 3], 0.0, 0.2, &mut rng);
        let (wnc_g, bnc_g) = (leaf(&wnc, dev, DType::F16), leaf(&b5, dev, DType::F32));
        let ync = with_autocast(true, || {
            Tensor::conv2d_act_cat(
                &[&nc0, &nc1_base.transpose(2, 3).unwrap()],
                &wnc_g,
                Some(&bnc_g),
                &cp3,
                Some(UnaryOp::Tanh),
            )
        })
        .unwrap();
        let ync_r = ref_cat(
            &[&quant_f16(&xs5[0]), &quant_f16(&xs5[1]).transpose(2, 3).unwrap()],
            &quant_f16(&wnc),
            Some(&quant_f16(&b5)),
            [1, 1, 1],
            Some(UnaryOp::Tanh),
        );
        close(&ync, &ync_r, 3e-2, "cat AMP nc");
        let gnc = ync.backward_with(&gog5).unwrap();
        assert_eq!(
            [&nc0, &nc1_base, &wnc_g, &bnc_g].map(|t| gnc.get(t).unwrap().dtype()),
            [DType::F16, DType::F32, DType::F16, DType::F32]
        );
    }

    let (ac, wc, goc) = (
        Tensor::randn([2, 4, 4, 4], 0.0, 0.4, &mut rng),
        Tensor::randn([6, 8, 3, 3], 0.0, 0.25, &mut rng),
        Tensor::randn([2, 6, 4, 4], 0.0, 0.3, &mut rng),
    );
    let (al, wl) = (cpu_leaf(&ac), cpu_leaf(&wc));
    let gc = ref_cat(&[&al, &al], &wl, None, [1, 1, 1], Some(UnaryOp::Tanh)).backward_with(&goc).unwrap();
    let (ag, wg, gog) =
        (leaf(&ac, dev, DType::F32), leaf(&wc, dev, DType::F32), to_dev(&goc, dev, DType::F32));
    let gg = Tensor::conv2d_act_cat(&[&ag, &ag], &wg, None, &cp3, Some(UnaryOp::Tanh))
        .unwrap()
        .backward_with(&gog)
        .unwrap();
    check_grad(&gg, &gc, &ag, &al, 1e-3, 1e-3, "cat dup da");
    check_grad(&gg, &gc, &wg, &wl, 1e-3, 1e-3, "cat dup dw");
    let empty = zeros_on([2, 0, 4, 4], DType::F32, dev).requires_grad_();
    let bg = dev_randn([2, 4, 4, 4], 0.4, dev, DType::F32, &mut rng).requires_grad_();
    let gz = Tensor::conv2d_act_cat(&[&ag, &empty, &bg], &wg, None, &cp3, None)
        .unwrap()
        .backward_with(&gog)
        .unwrap();
    assert_eq!(gz.get(&empty).unwrap().dims(), &[2, 0, 4, 4]);

    let dt = if tc.has_f16() { DType::F16 } else { DType::F32 };
    let w = dev_randn([16, 24, 3, 3], 0.25, dev, dt, &mut rng);
    let b = dev_randn([16], 0.2, dev, dt, &mut rng);
    let (x0, x1) =
        (dev_randn([1, 16, 8, 8], 0.4, dev, dt, &mut rng), dev_randn([1, 8, 8, 8], 0.4, dev, dt, &mut rng));
    let (eager, ops) = trace_ops(&tc.ctx_tc, || {
        with_no_grad(|| {
            Tensor::conv2d_act_cat(&[&x0, &x1], &w, Some(&b), &cp3, Some(UnaryOp::Sigmoid)).unwrap()
        })
    });
    check_replay(&tc.ctx_tc, ops.len() as u64, &[&eager], |plans| {
        plans.run_many(&[3], &[&x0, &x1], &|f| [&w, &b].into_iter().for_each(f), |i| {
            Ok::<_, CoreError>(vec![Tensor::conv2d_act_cat(
                &[i[0], i[1]],
                &w,
                Some(&b),
                &cp3,
                Some(UnaryOp::Sigmoid),
            )?])
        })
    });

    let (m0, m1, mw) = (
        dev_randn([1, 4, 4, 4], 0.3, dev, DType::F32, &mut rng).requires_grad_(),
        dev_randn([1, 4, 4, 4], 0.3, dev, DType::F32, &mut rng).requires_grad_(),
        dev_randn([4, 8, 3, 3], 0.2, dev, DType::F32, &mut rng).requires_grad_(),
    );
    assert_modified_in_place(
        &m1,
        &Tensor::conv2d_act_cat(&[&m0, &m1], &mw, None, &cp3, Some(UnaryOp::Sigmoid))
            .unwrap()
            .sum_all()
            .unwrap(),
    );

    let x0n = Tensor::randn([1, 4, 4, 4], 0.0, 0.3, &mut rng);
    let mut x1v = Tensor::randn([1, 4, 4, 4], 0.0, 0.3, &mut rng).to_vec::<f32>().unwrap();
    x1v[0] = f32::NAN;
    let x1n = Tensor::from_vec(x1v, [1, 4, 4, 4]).unwrap();
    let wn = Tensor::randn([8, 8, 3, 3], 0.0, 0.2, &mut rng);
    check_conv_nan(
        &tc,
        &[x0n, x1n],
        &wn,
        |xs, w| ref_cat(&[&xs[0], &xs[1]], w, None, [1, 1, 1], None),
        |xs, w| Tensor::conv2d_act_cat(&[&xs[0], &xs[1]], w, None, &cp3, None).unwrap(),
        "cat NaN",
    );

    drop(_lk);
    _poison = PoisonGuard::enable();
    for &dt in float_dtypes(tc.has_f16()) {
        let w = dev_randn([6, 8, 3, 3], 0.2, dev, dt, &mut rng).requires_grad_();
        let [z0, z1] = [(); 2].map(|_| zeros_on([0, 4, 4, 4], dt, dev).requires_grad_());
        let y = Tensor::conv2d_act_cat(&[&z0, &z1], &w, None, &cp3, Some(UnaryOp::Sigmoid)).unwrap();
        assert_eq!(y.dims(), &[0, 6, 4, 4]);
        assert_all_zero(
            y.backward_with(&zeros_on([0, 6, 4, 4], dt, dev)).unwrap().get(&w).unwrap(),
            "cat z dw",
        );
    }
}
