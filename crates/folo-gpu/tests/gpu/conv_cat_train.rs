//! GPU parity (F32, F16 non-TC, F16 TC, `!shader_f16`), 3x3 + 1x1 + split-K + strided channel-slice,
//! inference AND differentiable training (`dx_i`, `dw`, `db`), finite-difference grad check,
//! `GradScaler(65536)` AMP, duplicate-input & zero-channel branches, `ForwardPlans` 100% replay,
//! `ModifiedInPlace`, NaN, and zero-dim (`poison_uninit(true)`) tests for `Tensor::conv2d_act_cat`.

use folo_core::backend::UnaryOp;
use folo_core::rng::Rng;
use folo_core::{DType, Error as CoreError, Tensor, no_grad, with_autocast, with_no_grad};
use folo_gpu::kernels::gemm_cat::CAT_STORAGE_BUFFERS;
use folo_gpu::{ForwardPlans, TracedOp};

use super::{
    ConvFixture, ConvInput, ConvPass, PoisonGuard, TEST_LOCK, TcDevs, assert_all_zero,
    assert_modified_in_place, check_conv, check_conv_amp_scaler, check_conv_nan, check_dx, check_grad, close,
    conv_params, dev_randn, f32_bits, float_dtypes, gpu_finite_diff_check, leaf, op_names,
    private_no_f16_dev, quant_f16, rounded_leaf, to_dev, trace_ops, zeros_on,
};

fn ref_conv_act_cat(
    xs: &[&Tensor],
    w: &Tensor,
    bias: Option<&Tensor>,
    [s, p, d]: [usize; 3],
    act: Option<UnaryOp>,
) -> Tensor {
    let y = Tensor::cat(xs, 1).unwrap().conv2d(w, bias, s, p, d, 1).unwrap();
    act.map_or(y.clone(), |op| y.unary(op).unwrap())
}

#[test]
fn conv2d_act_cat_3x3_and_train_parity_f32_f16_tc_nontc_and_no_f16() {
    let _lk = TEST_LOCK.read().unwrap();
    let Some(tc) = TcDevs::new() else { return };
    let Some((dev_nof16, ctx_nof16)) = private_no_f16_dev() else { return };
    let has_7buf = tc.ctx_tc.caps().max_storage_buffers >= CAT_STORAGE_BUFFERS;
    let mut rng = Rng::seed(5301);

    // ((b, co, h, w), chs, [k, s, p, dil], act, [bias, strided, split], label)
    type CatCase = ([usize; 4], &'static [usize], [usize; 4], Option<UnaryOp>, [bool; 3], &'static str);
    let cases: &[CatCase] = &[
        (
            [2, 16, 6, 6],
            &[16, 8],
            [3, 1, 1, 1],
            Some(UnaryOp::Sigmoid),
            [true, false, false],
            "3x3 2-part sigmoid",
        ),
        (
            [2, 8, 5, 7],
            &[16, 8],
            [3, 1, 1, 1],
            Some(UnaryOp::Tanh),
            [true, true, false],
            "3x3 2-part odd tanh strided",
        ),
        ([1, 12, 8, 8], &[4, 6, 5], [3, 2, 1, 1], None, [false, false, false], "3x3 3-part s2p1 none"),
        (
            [1, 8, 7, 7],
            &[4, 4, 4, 4],
            [3, 1, 2, 2],
            Some(UnaryOp::Silu),
            [true, false, false],
            "3x3 4-part dil=2 silu",
        ),
        ([2, 16, 8, 8], &[8, 8, 8], [1, 1, 0, 1], None, [true, false, false], "1x1 3-part train"),
        (
            [1, 32, 16, 16],
            &[32, 32],
            [3, 1, 1, 1],
            Some(UnaryOp::Sigmoid),
            [true, false, true],
            "3x3 split-K cat",
        ),
    ];

    for &([b, co, h, w_dim], chs, [k, s, p, dil], act, [has_bias, strided_first, expect_split], label) in
        cases
    {
        let ci: usize = chs.iter().sum();
        let (oh, ow) = ((h + 2 * p - dil * (k - 1) - 1) / s + 1, (w_dim + 2 * p - dil * (k - 1) - 1) / s + 1);
        let inputs = chs
            .iter()
            .enumerate()
            .map(|(i, &c)| {
                let st = strided_first && i == 0;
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
            bias: has_bias.then(|| Tensor::randn([co], 0.0, 0.2, &mut rng)),
            upstream: Tensor::randn([b, co, oh, ow], 0.0, 0.3, &mut rng),
        };
        let cp = conv_params(s, p, dil, 1);
        let fused = |v: &ConvPass| Tensor::conv2d_act_cat(&v.refs(), &v.w, v.b.as_ref(), &cp, act).unwrap();

        for (dt, modes) in tc.conv_modes() {
            let r = case.reference(dt);
            let yr = ref_conv_act_cat(&r.refs(), &r.w, r.b.as_ref(), [s, p, dil], act);
            let gr = yr.backward_with(&r.go).unwrap();
            for (mode, dev, ctx, is_tc) in modes {
                let v = case.upload(dev, dt, false);
                let check_ops = |ops: &[TracedOp]| {
                    if !has_7buf {
                        return;
                    }
                    let names = op_names(ops);
                    assert!(names.contains(if is_tc { &"coop_gemm_cat" } else { &"gemm_cat" }));
                    assert!(!names.iter().any(|&n| matches!(n, "move" | "move_vec4" | "scatter")));
                    if dt == DType::F32 && expect_split {
                        assert!(names.contains(&"conv_split_finish"));
                    }
                };
                with_no_grad(|| fused(&v));
                if dt == DType::F32 {
                    let (infer, ops) = trace_ops(ctx, || with_no_grad(|| fused(&v)));
                    check_ops(&ops);
                    close(&infer, &yr, 5e-4, &format!("cat F32 infer {label}"));
                }
                let (y, ops) = trace_ops(ctx, || fused(&v));
                assert_eq!(y.dtype(), dt);
                check_ops(&ops);
                let gg = y.backward_with(&v.go).unwrap();
                let tag = format!("cat {mode} train {label}");
                check_conv(&v, &r, &y, &yr, &gg, &gr, &tag);
                for (i, (x, xr)) in v.xs.iter().zip(&r.xs).enumerate() {
                    check_dx(&gg, &gr, x, xr, &format!("{tag} dx[{i}]"));
                }
            }
            if dt == DType::F32 && !expect_split {
                let v = case.upload(dev_nof16, dt, true);
                let y = with_autocast(true, || fused(&v));
                assert_eq!(y.dtype(), dt);
                let gg = y.backward_with(&v.go).unwrap();
                close(&y, &yr, 5e-4, &format!("cat !f16 fwd {label}"));
                check_grad(&gg, &gr, &v.w, &r.w, 2e-3, 2e-3, &format!("cat !f16 dw {label}"));
            }
        }
    }
    tc.assert_all_registered(&ctx_nof16);
}

#[test]
fn conv2d_act_cat_grad_check_amp_plan_and_edges() {
    let _poison; // Drop the private devices before releasing the later write lock.
    let _lk = TEST_LOCK.read().unwrap();
    let Some(tc) = TcDevs::new() else { return };
    let mut rng = Rng::seed(5302);
    let (dev, cp3) = (tc.dev_tc, conv_params(1, 1, 1, 1));

    // 1. Finite-difference gradient check on GPU F32 (< 1e-3).
    for act in [None, Some(UnaryOp::Sigmoid), Some(UnaryOp::Tanh), Some(UnaryOp::Silu)] {
        let x0 = dev_randn([1, 2, 3, 3], 0.5, dev, DType::F32, &mut rng);
        let x1 = dev_randn([1, 3, 3, 3], 0.5, dev, DType::F32, &mut rng);
        let w = dev_randn([4, 5, 3, 3], 0.4, dev, DType::F32, &mut rng);
        let b = dev_randn([4], 0.3, dev, DType::F32, &mut rng);
        let coeff = dev_randn([1, 4, 3, 3], 0.5, dev, DType::F32, &mut rng);
        gpu_finite_diff_check(
            &[x0, x1, w, b],
            |xs| {
                Tensor::conv2d_act_cat(&[&xs[0], &xs[1]], &xs[2], Some(&xs[3]), &cp3, act)
                    .unwrap()
                    .mul(&coeff)
                    .unwrap()
            },
            1e-3,
            &format!("cat grad_check {act:?}"),
        );
    }

    // 2. GradScaler(65536) AMP + 5-branch mixed fallback + non-contiguous branch.
    if tc.has_f16() {
        let xs = [
            Tensor::randn([2, 16, 8, 8], 0.0, 0.35, &mut rng),
            Tensor::randn([2, 8, 8, 8], 0.0, 0.35, &mut rng),
        ];
        let (w_c, b_c, go_c) = (
            Tensor::randn([16, 24, 3, 3], 0.0, 0.2, &mut rng),
            Tensor::randn([16], 0.0, 0.15, &mut rng),
            Tensor::randn([2, 16, 8, 8], 0.0, 0.02, &mut rng),
        );
        check_conv_amp_scaler(
            &tc,
            &xs,
            &w_c,
            &b_c,
            &go_c,
            |x, w, b| ref_conv_act_cat(x, w, Some(b), [1, 1, 1], Some(UnaryOp::Sigmoid)),
            |x, w, b| Tensor::conv2d_act_cat(x, w, Some(b), &cp3, Some(UnaryOp::Sigmoid)).unwrap(),
            "cat AMP",
        );

        let xs5_c: Vec<_> = (0..5).map(|_| Tensor::randn([1, 2, 4, 4], 0.0, 0.35, &mut rng)).collect();
        let (w5_c, b5_c, go5_c) = (
            Tensor::randn([4, 10, 3, 3], 0.0, 0.2, &mut rng),
            Tensor::randn([4], 0.0, 0.15, &mut rng),
            Tensor::randn([1, 4, 4, 4], 0.0, 0.25, &mut rng),
        );
        let xs5_r: Vec<_> = xs5_c.iter().map(|t| rounded_leaf(t, DType::F16)).collect();
        let (w5_r, b5_r) = (rounded_leaf(&w5_c, DType::F16), rounded_leaf(&b5_c, DType::F16));
        let y5_r = ref_conv_act_cat(
            &xs5_r.iter().collect::<Vec<_>>(),
            &w5_r,
            Some(&b5_r),
            [1, 1, 1],
            Some(UnaryOp::Sigmoid),
        );
        let g5_r = y5_r.backward_with(&quant_f16(&go5_c)).unwrap();
        let xs5_g: Vec<_> = xs5_c
            .iter()
            .enumerate()
            .map(|(i, t)| leaf(t, dev, if i % 2 == 0 { DType::F16 } else { DType::F32 }))
            .collect();
        let (w5_g, b5_g, go5_g) =
            (leaf(&w5_c, dev, DType::F32), leaf(&b5_c, dev, DType::F32), to_dev(&go5_c, dev, DType::F16));
        let y5_g = with_autocast(true, || {
            Tensor::conv2d_act_cat(
                &xs5_g.iter().collect::<Vec<_>>(),
                &w5_g,
                Some(&b5_g),
                &cp3,
                Some(UnaryOp::Sigmoid),
            )
        })
        .unwrap();
        assert_eq!(y5_g.dtype(), DType::F16);
        close(&y5_g, &y5_r, 3e-2, "cat AMP 5-branch fwd");
        let g5_g = y5_g.backward_with(&go5_g).unwrap();
        for (i, (xg, xr)) in xs5_g.iter().zip(&xs5_r).enumerate() {
            assert_eq!(g5_g.get(xg).unwrap().dtype(), xg.dtype());
            check_grad(&g5_g, &g5_r, xg, xr, 4e-2, 4e-2, &format!("cat AMP mixed dx[{i}]"));
        }
        assert_eq!(
            (g5_g.get(&w5_g).unwrap().dtype(), g5_g.get(&b5_g).unwrap().dtype()),
            (DType::F32, DType::F32)
        );
        check_grad(&g5_g, &g5_r, &w5_g, &w5_r, 4e-2, 4e-2, "cat AMP mixed dw");
        check_grad(&g5_g, &g5_r, &b5_g, &b5_r, 4e-2, 4e-2, "cat AMP mixed db");

        let (nc0_g, nc1_base) = (leaf(&xs5_c[0], dev, DType::F16), leaf(&xs5_c[1], dev, DType::F32));
        let nc1_g = nc1_base.transpose(2, 3).unwrap();
        let wnc_c = Tensor::randn([4, 4, 3, 3], 0.0, 0.2, &mut rng);
        let (wnc_g, bnc_g) = (leaf(&wnc_c, dev, DType::F16), leaf(&b5_c, dev, DType::F32));
        let ync_g = with_autocast(true, || {
            Tensor::conv2d_act_cat(&[&nc0_g, &nc1_g], &wnc_g, Some(&bnc_g), &cp3, Some(UnaryOp::Tanh))
        })
        .unwrap();
        let ync_r = ref_conv_act_cat(
            &[&quant_f16(&xs5_c[0]), &quant_f16(&xs5_c[1]).transpose(2, 3).unwrap()],
            &quant_f16(&wnc_c),
            Some(&quant_f16(&b5_c)),
            [1, 1, 1],
            Some(UnaryOp::Tanh),
        );
        assert_eq!(ync_g.dtype(), DType::F16);
        close(&ync_g, &ync_r, 3e-2, "cat AMP non-contig fwd");
        let gnc = ync_g.backward_with(&go5_g).unwrap();
        assert_eq!(
            (
                gnc.get(&nc0_g).unwrap().dtype(),
                gnc.get(&nc1_base).unwrap().dtype(),
                gnc.get(&wnc_g).unwrap().dtype(),
                gnc.get(&bnc_g).unwrap().dtype()
            ),
            (DType::F16, DType::F32, DType::F16, DType::F32),
        );
    }

    // 3. Duplicate input &[&a, &a] & zero-channel middle branch.
    {
        let (a_c, w_c, go_c) = (
            Tensor::randn([2, 4, 4, 4], 0.0, 0.4, &mut rng),
            Tensor::randn([6, 8, 3, 3], 0.0, 0.25, &mut rng),
            Tensor::randn([2, 6, 4, 4], 0.0, 0.3, &mut rng),
        );
        let (ac, wc) = (a_c.detach().requires_grad_(), w_c.detach().requires_grad_());
        let gc = ref_conv_act_cat(&[&ac, &ac], &wc, None, [1, 1, 1], Some(UnaryOp::Tanh))
            .backward_with(&go_c)
            .unwrap();
        let (ag, wg, gog) =
            (leaf(&a_c, dev, DType::F32), leaf(&w_c, dev, DType::F32), to_dev(&go_c, dev, DType::F32));
        let gg = Tensor::conv2d_act_cat(&[&ag, &ag], &wg, None, &cp3, Some(UnaryOp::Tanh))
            .unwrap()
            .backward_with(&gog)
            .unwrap();
        check_grad(&gg, &gc, &ag, &ac, 1e-3, 1e-3, "cat dup da");
        check_grad(&gg, &gc, &wg, &wc, 1e-3, 1e-3, "cat dup dw");

        let (empty, b_g) = (
            zeros_on([2, 0, 4, 4], DType::F32, dev).requires_grad_(),
            dev_randn([2, 4, 4, 4], 0.4, dev, DType::F32, &mut rng).requires_grad_(),
        );
        let g_z = Tensor::conv2d_act_cat(&[&ag, &empty, &b_g], &wg, None, &cp3, None)
            .unwrap()
            .backward_with(&gog)
            .unwrap();
        assert_eq!(g_z.get(&empty).unwrap().dims(), &[2, 0, 4, 4]);
    }

    // 4. ForwardPlans 100% replay verification (2-input run_many).
    {
        let dt = if tc.has_f16() { DType::F16 } else { DType::F32 };
        let (w, b, plans, _ng) = (
            dev_randn([16, 24, 3, 3], 0.25, dev, dt, &mut rng),
            dev_randn([16], 0.2, dev, dt, &mut rng),
            ForwardPlans::new(),
            no_grad(),
        );
        let ext = |f: &mut dyn FnMut(&Tensor)| [&w, &b].into_iter().for_each(f);
        for step in 0..4 {
            let (x0, x1) = (
                dev_randn([1, 16, 8, 8], 0.4, dev, dt, &mut rng),
                dev_randn([1, 8, 8, 8], 0.4, dev, dt, &mut rng),
            );
            let direct =
                Tensor::conv2d_act_cat(&[&x0, &x1], &w, Some(&b), &cp3, Some(UnaryOp::Sigmoid)).unwrap();
            let planned = plans
                .run_many(&[3], &[&x0, &x1], &ext, |i| {
                    Ok::<_, CoreError>(vec![Tensor::conv2d_act_cat(
                        &[i[0], i[1]],
                        &w,
                        Some(&b),
                        &cp3,
                        Some(UnaryOp::Sigmoid),
                    )?])
                })
                .unwrap();
            assert_eq!(f32_bits(&planned[0]), f32_bits(&direct), "cat ForwardPlans step {step}");
        }
        assert!(plans.replays() >= 2 && plans.refusal().is_none());
    }

    // 5. ModifiedInPlace version check.
    {
        let (x0, x1, w) = (
            dev_randn([1, 4, 4, 4], 0.3, dev, DType::F32, &mut rng).requires_grad_(),
            dev_randn([1, 4, 4, 4], 0.3, dev, DType::F32, &mut rng).requires_grad_(),
            dev_randn([4, 8, 3, 3], 0.2, dev, DType::F32, &mut rng).requires_grad_(),
        );
        assert_modified_in_place(
            &x1,
            &Tensor::conv2d_act_cat(&[&x0, &x1], &w, None, &cp3, Some(UnaryOp::Sigmoid))
                .unwrap()
                .sum_all()
                .unwrap(),
        );
    }

    // 6. NaN propagation across F32, F16 non-TC, F16 TC.
    {
        let x0_c = Tensor::randn([1, 4, 4, 4], 0.0, 0.3, &mut rng);
        let mut x1v = Tensor::randn([1, 4, 4, 4], 0.0, 0.3, &mut rng).to_vec::<f32>().unwrap();
        x1v[0] = f32::NAN;
        let (x1_c, w_c) =
            (Tensor::from_vec(x1v, [1, 4, 4, 4]).unwrap(), Tensor::randn([8, 8, 3, 3], 0.0, 0.2, &mut rng));
        check_conv_nan(
            &tc,
            &[x0_c, x1_c],
            &w_c,
            |xs, w| ref_conv_act_cat(&[&xs[0], &xs[1]], w, None, [1, 1, 1], None),
            |xs, w| Tensor::conv2d_act_cat(&[&xs[0], &xs[1]], w, None, &cp3, None).unwrap(),
            "cat NaN",
        );
    }

    // 7. Zero-dim zero-fill under poison_uninit(true).
    drop(_lk);
    _poison = PoisonGuard::enable();
    for &dt in float_dtypes(tc.has_f16()) {
        let w = dev_randn([6, 8, 3, 3], 0.2, dev, dt, &mut rng).requires_grad_();
        let (z0, z1) = (
            zeros_on([0, 4, 4, 4], dt, dev).requires_grad_(),
            zeros_on([0, 4, 4, 4], dt, dev).requires_grad_(),
        );
        let y = Tensor::conv2d_act_cat(&[&z0, &z1], &w, None, &cp3, Some(UnaryOp::Sigmoid)).unwrap();
        assert_eq!(y.dims(), &[0, 6, 4, 4]);
        let g = y.backward_with(&zeros_on([0, 6, 4, 4], dt, dev)).unwrap();
        assert_all_zero(g.get(&w).unwrap(), "cat zero-dim dw");
    }
}
