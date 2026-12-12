//! GPU parity (F32, F16 non-TC, F16 TC, `!shader_f16`), 3x3 + 1x1 + split-K + strided channel-slice,
//! inference AND differentiable training (`dx_i`, `dw`, `db`), finite-difference grad check,
//! `GradScaler(65536)` AMP, duplicate-input & zero-channel branches, `ForwardPlans` 100% replay,
//! `ModifiedInPlace`, NaN, and zero-dim (`poison_uninit(true)`) tests for `Tensor::conv2d_act_cat`.

use folo_core::backend::UnaryOp;
use folo_core::rng::Rng;
use folo_core::{DType, Error as CoreError, Tensor, no_grad, with_autocast};
use folo_gpu::ForwardPlans;
use folo_gpu::kernels::gemm_cat::CAT_STORAGE_BUFFERS;

use super::{
    PoisonGuard, TEST_LOCK, TcDevs, assert_close, assert_nan_pattern_matches, assert_registered, conv_params,
    f32_bits, f32s, gpu_finite_diff_check, leaf, leaf_opt, private_no_f16_dev, quant_f16, to_dev, trace_ops,
    zeros_on,
};

fn ref_conv_act_cat(
    xs: &[&Tensor],
    w: &Tensor,
    bias: Option<&Tensor>,
    s: usize,
    p: usize,
    d: usize,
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

    // (b, chs, co, h, w, k, s, p, dil, act, has_bias, strided_first, expect_split, label)
    #[allow(clippy::type_complexity)]
    let cases: &[(
        usize,
        &[usize],
        usize,
        usize,
        usize,
        usize,
        usize,
        usize,
        usize,
        Option<UnaryOp>,
        bool,
        bool,
        bool,
        &str,
    )] = &[
        (2, &[16, 8], 16, 6, 6, 3, 1, 1, 1, Some(UnaryOp::Sigmoid), true, false, false, "3x3 2-part sigmoid"),
        (
            2,
            &[16, 8],
            8,
            5,
            7,
            3,
            1,
            1,
            1,
            Some(UnaryOp::Tanh),
            true,
            true,
            false,
            "3x3 2-part odd tanh strided",
        ),
        (1, &[4, 6, 5], 12, 8, 8, 3, 2, 1, 1, None, false, false, false, "3x3 3-part s2p1 none"),
        (
            1,
            &[4, 4, 4, 4],
            8,
            7,
            7,
            3,
            1,
            2,
            2,
            Some(UnaryOp::Silu),
            true,
            false,
            false,
            "3x3 4-part dil=2 silu",
        ),
        (2, &[8, 8, 8], 16, 8, 8, 1, 1, 0, 1, None, true, false, false, "1x1 3-part train"),
        (1, &[32, 32], 32, 16, 16, 3, 1, 1, 1, Some(UnaryOp::Sigmoid), true, false, true, "3x3 split-K cat"),
    ];

    for &(b, chs, co, h, w_dim, k, s, p, dil, act, has_bias, strided_first, expect_split, label) in cases {
        let ci: usize = chs.iter().sum();
        let (oh, ow) = ((h + 2 * p - dil * (k - 1) - 1) / s + 1, (w_dim + 2 * p - dil * (k - 1) - 1) / s + 1);
        let raw_xs: Vec<Tensor> = chs
            .iter()
            .enumerate()
            .map(|(i, &c)| {
                Tensor::randn(
                    [b, c + if strided_first && i == 0 { 4 } else { 0 }, h, w_dim],
                    0.0,
                    0.35,
                    &mut rng,
                )
            })
            .collect();
        let cpu_xs: Vec<Tensor> = raw_xs
            .iter()
            .enumerate()
            .map(|(i, t)| if strided_first && i == 0 { t.narrow(1, 2, chs[0]).unwrap() } else { t.clone() })
            .collect();
        let w_cpu = Tensor::randn([co, ci, k, k], 0.0, 0.25, &mut rng);
        let b_cpu = has_bias.then(|| Tensor::randn([co], 0.0, 0.2, &mut rng));
        let go_cpu = Tensor::randn([b, co, oh, ow], 0.0, 0.3, &mut rng);
        let cp = conv_params(s, p, dil, 1);

        let xr: Vec<Tensor> = cpu_xs.iter().map(|t| t.detach().requires_grad_()).collect();
        let xr_refs: Vec<&Tensor> = xr.iter().collect();
        let (wr, br) = (w_cpu.detach().requires_grad_(), b_cpu.as_ref().map(|t| t.detach().requires_grad_()));
        let y_ref = ref_conv_act_cat(&xr_refs, &wr, br.as_ref(), s, p, dil, act);
        let gr_ref = y_ref.backward_with(&go_cpu).unwrap();

        let mk_xs = |dev, dt| -> Vec<Tensor> {
            raw_xs
                .iter()
                .enumerate()
                .map(|(i, t)| {
                    let g = to_dev(t, dev, dt);
                    if strided_first && i == 0 {
                        g.narrow(1, 2, chs[0]).unwrap().requires_grad_()
                    } else {
                        g.detach().requires_grad_()
                    }
                })
                .collect()
        };

        // 1. GPU F32
        let xg = mk_xs(tc.dev_tc, DType::F32);
        let xg_refs: Vec<&Tensor> = xg.iter().collect();
        let (wg, bg, gog) = (
            leaf(&w_cpu, tc.dev_tc, DType::F32),
            leaf_opt(b_cpu.as_ref(), tc.dev_tc, DType::F32),
            to_dev(&go_cpu, tc.dev_tc, DType::F32),
        );
        {
            let _ng = no_grad();
            let _ = Tensor::conv2d_act_cat(&xg_refs, &wg, bg.as_ref(), &cp, act).unwrap();
        }
        let (y_inf, ops_inf) = trace_ops(&tc.ctx_tc, || {
            let _ng = no_grad();
            Tensor::conv2d_act_cat(&xg_refs, &wg, bg.as_ref(), &cp, act).unwrap()
        });
        let (y_trn, ops_trn) =
            trace_ops(&tc.ctx_tc, || Tensor::conv2d_act_cat(&xg_refs, &wg, bg.as_ref(), &cp, act).unwrap());
        if has_7buf {
            for ops in [&ops_inf, &ops_trn] {
                let names: Vec<_> = ops.iter().map(|o| o.name).collect();
                assert!(
                    names.contains(&"gemm_cat")
                        && !names.iter().any(|&n| matches!(n, "move" | "move_vec4" | "scatter"))
                );
                if expect_split {
                    assert!(names.contains(&"conv_split_finish"));
                }
            }
        }
        assert_close(&y_inf, &y_ref, 5e-4, 5e-4, &format!("cat F32 infer {label}"));
        assert_close(&y_trn, &y_ref, 5e-4, 5e-4, &format!("cat F32 train fwd {label}"));
        let gg = y_trn.backward_with(&gog).unwrap();
        for (i, (gx, rx)) in xg.iter().zip(&xr).enumerate() {
            assert_close(
                gg.get(gx).unwrap(),
                gr_ref.get(rx).unwrap(),
                1e-3,
                1e-3,
                &format!("cat F32 dx[{i}] {label}"),
            );
        }
        assert_close(
            gg.get(&wg).unwrap(),
            gr_ref.get(&wr).unwrap(),
            2e-3,
            2e-3,
            &format!("cat F32 dw {label}"),
        );
        if let (Some(bg), Some(br)) = (&bg, &br) {
            assert_close(
                gg.get(bg).unwrap(),
                gr_ref.get(br).unwrap(),
                1e-3,
                1e-3,
                &format!("cat F32 db {label}"),
            );
        }

        // 2. GPU F16 non-TC & F16 TC
        if tc.has_f16() {
            let xr16: Vec<Tensor> = cpu_xs.iter().map(|t| quant_f16(t).detach().requires_grad_()).collect();
            let xr16_refs: Vec<&Tensor> = xr16.iter().collect();
            let (wr16, br16) = (
                quant_f16(&w_cpu).detach().requires_grad_(),
                b_cpu.as_ref().map(|t| quant_f16(t).detach().requires_grad_()),
            );
            let y_ref16 = ref_conv_act_cat(&xr16_refs, &wr16, br16.as_ref(), s, p, dil, act);
            let gr_ref16 = y_ref16.backward_with(&quant_f16(&go_cpu)).unwrap();
            for (mname, dev, ctx, is_tc) in tc.f16_modes() {
                let x16 = mk_xs(dev, DType::F16);
                let x16_refs: Vec<&Tensor> = x16.iter().collect();
                let (w16, b16, go16) = (
                    leaf(&w_cpu, dev, DType::F16),
                    leaf_opt(b_cpu.as_ref(), dev, DType::F16),
                    to_dev(&go_cpu, dev, DType::F16),
                );
                {
                    let _ng = no_grad();
                    let _ = Tensor::conv2d_act_cat(&x16_refs, &w16, b16.as_ref(), &cp, act).unwrap();
                }
                let (y16, ops16) = trace_ops(ctx, || {
                    Tensor::conv2d_act_cat(&x16_refs, &w16, b16.as_ref(), &cp, act).unwrap()
                });
                assert_eq!(y16.dtype(), DType::F16);
                if has_7buf {
                    let names: Vec<_> = ops16.iter().map(|o| o.name).collect();
                    assert!(names.contains(if is_tc { &"coop_gemm_cat" } else { &"gemm_cat" }));
                    assert!(!names.iter().any(|&n| matches!(n, "move" | "move_vec4" | "scatter")));
                }
                let g16 = y16.backward_with(&go16).unwrap();
                assert_close(&y16, &y_ref16, 3e-2, 3e-2, &format!("cat {mname} fwd {label}"));
                for (i, (gx, rx)) in x16.iter().zip(&xr16).enumerate() {
                    assert_close(
                        g16.get(gx).unwrap(),
                        gr_ref16.get(rx).unwrap(),
                        5e-2,
                        4e-2,
                        &format!("cat {mname} dx[{i}] {label}"),
                    );
                }
                assert_close(
                    g16.get(&w16).unwrap(),
                    gr_ref16.get(&wr16).unwrap(),
                    6e-2,
                    5e-2,
                    &format!("cat {mname} dw {label}"),
                );
            }
        }

        // 3. `!shader_f16` fallback device
        if !expect_split {
            let x_nf: Vec<Tensor> = cpu_xs.iter().map(|t| leaf(t, dev_nof16, DType::F32)).collect();
            let x_nf_refs: Vec<&Tensor> = x_nf.iter().collect();
            let (w_nf, b_nf, go_nf) = (
                leaf(&w_cpu, dev_nof16, DType::F32),
                leaf_opt(b_cpu.as_ref(), dev_nof16, DType::F32),
                to_dev(&go_cpu, dev_nof16, DType::F32),
            );
            let y_nf =
                with_autocast(true, || Tensor::conv2d_act_cat(&x_nf_refs, &w_nf, b_nf.as_ref(), &cp, act))
                    .unwrap();
            assert_eq!(y_nf.dtype(), DType::F32);
            let g_nf = y_nf.backward_with(&go_nf).unwrap();
            assert_close(&y_nf, &y_ref, 5e-4, 5e-4, &format!("cat !f16 fwd {label}"));
            assert_close(
                g_nf.get(&w_nf).unwrap(),
                gr_ref.get(&wr).unwrap(),
                2e-3,
                2e-3,
                &format!("cat !f16 dw {label}"),
            );
        }
    }

    for (tag, ctx) in [("TC", &tc.ctx_tc), ("non-TC", &tc.ctx_notc), ("!f16", &ctx_nof16)] {
        assert_registered(ctx, tag);
    }
}

#[test]
fn conv2d_act_cat_grad_check_amp_plan_and_edges() {
    let _lk = TEST_LOCK.read().unwrap();
    let Some(tc) = TcDevs::new() else { return };
    let mut rng = Rng::seed(5302);
    let cp3 = conv_params(1, 1, 1, 1);

    // 1. Finite-difference gradient check on GPU F32 (< 1e-3).
    for act in [None, Some(UnaryOp::Sigmoid), Some(UnaryOp::Tanh), Some(UnaryOp::Silu)] {
        let x0 = Tensor::randn([1, 2, 3, 3], 0.0, 0.5, &mut rng).to_device(tc.dev_tc).unwrap();
        let x1 = Tensor::randn([1, 3, 3, 3], 0.0, 0.5, &mut rng).to_device(tc.dev_tc).unwrap();
        let w = Tensor::randn([4, 5, 3, 3], 0.0, 0.4, &mut rng).to_device(tc.dev_tc).unwrap();
        let b = Tensor::randn([4], 0.0, 0.3, &mut rng).to_device(tc.dev_tc).unwrap();
        let coeff = Tensor::randn([1, 4, 3, 3], 0.0, 0.5, &mut rng).to_device(tc.dev_tc).unwrap();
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
        let (x0_c, x1_c, w_c, b_c, go_c) = (
            Tensor::randn([2, 16, 8, 8], 0.0, 0.35, &mut rng),
            Tensor::randn([2, 8, 8, 8], 0.0, 0.35, &mut rng),
            Tensor::randn([16, 24, 3, 3], 0.0, 0.2, &mut rng),
            Tensor::randn([16], 0.0, 0.15, &mut rng),
            Tensor::randn([2, 16, 8, 8], 0.0, 0.02, &mut rng),
        );
        let (x0r, x1r, wr, br) = (
            quant_f16(&x0_c).detach().requires_grad_(),
            quant_f16(&x1_c).detach().requires_grad_(),
            quant_f16(&w_c).detach().requires_grad_(),
            quant_f16(&b_c).detach().requires_grad_(),
        );
        let gr_ref = ref_conv_act_cat(&[&x0r, &x1r], &wr, Some(&br), 1, 1, 1, Some(UnaryOp::Sigmoid))
            .backward_with(&quant_f16(&go_c))
            .unwrap();
        let (x0g, x1g, wg, bg) = (
            leaf(&x0_c, tc.dev_tc, DType::F32),
            leaf(&x1_c, tc.dev_tc, DType::F32),
            leaf(&w_c, tc.dev_tc, DType::F32),
            leaf(&b_c, tc.dev_tc, DType::F32),
        );
        let loss_scale = 65536.0f32;
        let scaled_go = to_dev(&go_c.mul_scalar(loss_scale).unwrap(), tc.dev_tc, DType::F16);
        let y_amp = with_autocast(true, || {
            Tensor::conv2d_act_cat(&[&x0g, &x1g], &wg, Some(&bg), &cp3, Some(UnaryOp::Sigmoid))
        })
        .unwrap();
        assert_eq!(y_amp.dtype(), DType::F16);
        let g_amp = y_amp.backward_with(&scaled_go).unwrap();
        assert_eq!(
            (g_amp.get(&wg).unwrap().dtype(), g_amp.get(&bg).unwrap().dtype()),
            (DType::F32, DType::F32)
        );
        for (name, got, want) in [
            ("dx0", g_amp.get(&x0g).unwrap(), gr_ref.get(&x0r).unwrap()),
            ("dx1", g_amp.get(&x1g).unwrap(), gr_ref.get(&x1r).unwrap()),
            ("dw", g_amp.get(&wg).unwrap(), gr_ref.get(&wr).unwrap()),
            ("db", g_amp.get(&bg).unwrap(), gr_ref.get(&br).unwrap()),
        ] {
            assert_close(
                &got.to_dtype(DType::F32).unwrap().mul_scalar(1.0 / loss_scale).unwrap(),
                want,
                4e-2,
                4e-2,
                &format!("cat AMP {name}"),
            );
        }

        let xs5_c: Vec<Tensor> = (0..5).map(|_| Tensor::randn([1, 2, 4, 4], 0.0, 0.35, &mut rng)).collect();
        let (w5_c, b5_c, go5_c) = (
            Tensor::randn([4, 10, 3, 3], 0.0, 0.2, &mut rng),
            Tensor::randn([4], 0.0, 0.15, &mut rng),
            Tensor::randn([1, 4, 4, 4], 0.0, 0.25, &mut rng),
        );
        let xs5_r: Vec<Tensor> = xs5_c.iter().map(|t| quant_f16(t).detach().requires_grad_()).collect();
        let xs5_rp: Vec<&Tensor> = xs5_r.iter().collect();
        let (w5_r, b5_r) =
            (quant_f16(&w5_c).detach().requires_grad_(), quant_f16(&b5_c).detach().requires_grad_());
        let y5_r = ref_conv_act_cat(&xs5_rp, &w5_r, Some(&b5_r), 1, 1, 1, Some(UnaryOp::Sigmoid));
        let g5_r = y5_r.backward_with(&quant_f16(&go5_c)).unwrap();

        let xs5_g: Vec<Tensor> = xs5_c
            .iter()
            .enumerate()
            .map(|(i, t)| leaf(t, tc.dev_tc, if i % 2 == 0 { DType::F16 } else { DType::F32 }))
            .collect();
        let xs5_gp: Vec<&Tensor> = xs5_g.iter().collect();
        let (w5_g, b5_g, go5_g) = (
            leaf(&w5_c, tc.dev_tc, DType::F32),
            leaf(&b5_c, tc.dev_tc, DType::F32),
            to_dev(&go5_c, tc.dev_tc, DType::F16),
        );
        let y5_g = with_autocast(true, || {
            Tensor::conv2d_act_cat(&xs5_gp, &w5_g, Some(&b5_g), &cp3, Some(UnaryOp::Sigmoid))
        })
        .unwrap();
        assert_eq!(y5_g.dtype(), DType::F16);
        assert_close(&y5_g, &y5_r, 3e-2, 3e-2, "cat AMP 5-branch fwd");
        let g5_g = y5_g.backward_with(&go5_g).unwrap();
        for (i, (xg, xr)) in xs5_g.iter().zip(&xs5_r).enumerate() {
            assert_eq!(g5_g.get(xg).unwrap().dtype(), xg.dtype());
            assert_close(
                g5_g.get(xg).unwrap(),
                g5_r.get(xr).unwrap(),
                4e-2,
                4e-2,
                &format!("cat AMP mixed dx[{i}]"),
            );
        }
        assert_eq!(
            (g5_g.get(&w5_g).unwrap().dtype(), g5_g.get(&b5_g).unwrap().dtype()),
            (DType::F32, DType::F32)
        );
        assert_close(g5_g.get(&w5_g).unwrap(), g5_r.get(&w5_r).unwrap(), 4e-2, 4e-2, "cat AMP mixed dw");
        assert_close(g5_g.get(&b5_g).unwrap(), g5_r.get(&b5_r).unwrap(), 4e-2, 4e-2, "cat AMP mixed db");

        let (nc0_g, nc1_base) =
            (leaf(&xs5_c[0], tc.dev_tc, DType::F16), leaf(&xs5_c[1], tc.dev_tc, DType::F32));
        let nc1_g = nc1_base.transpose(2, 3).unwrap();
        let wnc_c = Tensor::randn([4, 4, 3, 3], 0.0, 0.2, &mut rng);
        let (wnc_g, bnc_g) = (leaf(&wnc_c, tc.dev_tc, DType::F16), leaf(&b5_c, tc.dev_tc, DType::F32));
        let ync_g = with_autocast(true, || {
            Tensor::conv2d_act_cat(&[&nc0_g, &nc1_g], &wnc_g, Some(&bnc_g), &cp3, Some(UnaryOp::Tanh))
        })
        .unwrap();
        assert_eq!(ync_g.dtype(), DType::F16);
        let ync_r = ref_conv_act_cat(
            &[&quant_f16(&xs5_c[0]), &quant_f16(&xs5_c[1]).transpose(2, 3).unwrap()],
            &quant_f16(&wnc_c),
            Some(&quant_f16(&b5_c)),
            1,
            1,
            1,
            Some(UnaryOp::Tanh),
        );
        assert_close(&ync_g, &ync_r, 3e-2, 3e-2, "cat AMP non-contig fwd");
        let gnc = ync_g.backward_with(&go5_g).unwrap();
        assert_eq!(
            (
                gnc.get(&nc0_g).unwrap().dtype(),
                gnc.get(&nc1_base).unwrap().dtype(),
                gnc.get(&wnc_g).unwrap().dtype(),
                gnc.get(&bnc_g).unwrap().dtype()
            ),
            (DType::F16, DType::F32, DType::F16, DType::F32)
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
        let gc = ref_conv_act_cat(&[&ac, &ac], &wc, None, 1, 1, 1, Some(UnaryOp::Tanh))
            .backward_with(&go_c)
            .unwrap();
        let (ag, wg, gog) = (
            leaf(&a_c, tc.dev_tc, DType::F32),
            leaf(&w_c, tc.dev_tc, DType::F32),
            to_dev(&go_c, tc.dev_tc, DType::F32),
        );
        let gg = Tensor::conv2d_act_cat(&[&ag, &ag], &wg, None, &cp3, Some(UnaryOp::Tanh))
            .unwrap()
            .backward_with(&gog)
            .unwrap();
        assert_close(gg.get(&ag).unwrap(), gc.get(&ac).unwrap(), 1e-3, 1e-3, "cat dup da");
        assert_close(gg.get(&wg).unwrap(), gc.get(&wc).unwrap(), 1e-3, 1e-3, "cat dup dw");

        let empty = zeros_on([2, 0, 4, 4], DType::F32, tc.dev_tc).requires_grad_();
        let b_g =
            Tensor::randn([2, 4, 4, 4], 0.0, 0.4, &mut rng).to_device(tc.dev_tc).unwrap().requires_grad_();
        let g_z = Tensor::conv2d_act_cat(&[&ag, &empty, &b_g], &wg, None, &cp3, None)
            .unwrap()
            .backward_with(&gog)
            .unwrap();
        assert_eq!(g_z.get(&empty).unwrap().dims(), &[2, 0, 4, 4]);
    }

    // 4. ForwardPlans 100% replay verification (2-input run_many).
    {
        let dt = if tc.has_f16() { DType::F16 } else { DType::F32 };
        let (w, b) = (
            to_dev(&Tensor::randn([16, 24, 3, 3], 0.0, 0.25, &mut rng), tc.dev_tc, dt),
            to_dev(&Tensor::randn([16], 0.0, 0.2, &mut rng), tc.dev_tc, dt),
        );
        let plans = ForwardPlans::new();
        let _ng = no_grad();
        let ext = |f: &mut dyn FnMut(&Tensor)| {
            f(&w);
            f(&b);
        };
        for step in 0..4 {
            let x0 = to_dev(&Tensor::randn([1, 16, 8, 8], 0.0, 0.4, &mut rng), tc.dev_tc, dt);
            let x1 = to_dev(&Tensor::randn([1, 8, 8, 8], 0.0, 0.4, &mut rng), tc.dev_tc, dt);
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
        let x0 =
            Tensor::randn([1, 4, 4, 4], 0.0, 0.3, &mut rng).to_device(tc.dev_tc).unwrap().requires_grad_();
        let x1 =
            Tensor::randn([1, 4, 4, 4], 0.0, 0.3, &mut rng).to_device(tc.dev_tc).unwrap().requires_grad_();
        let w =
            Tensor::randn([4, 8, 3, 3], 0.0, 0.2, &mut rng).to_device(tc.dev_tc).unwrap().requires_grad_();
        let y = Tensor::conv2d_act_cat(&[&x0, &x1], &w, None, &cp3, Some(UnaryOp::Sigmoid)).unwrap();
        {
            let _ng = no_grad();
            x1.copy_from(&x1.add_scalar(1.0).unwrap()).unwrap();
        }
        assert!(matches!(y.sum_all().unwrap().backward(), Err(CoreError::ModifiedInPlace { .. })));
    }

    // 6. NaN propagation across F32, F16 non-TC, F16 TC.
    {
        let x0_c = Tensor::randn([1, 4, 4, 4], 0.0, 0.3, &mut rng);
        let mut x1v = Tensor::randn([1, 4, 4, 4], 0.0, 0.3, &mut rng).to_vec::<f32>().unwrap();
        x1v[0] = f32::NAN;
        let x1_c = Tensor::from_vec(x1v, [1, 4, 4, 4]).unwrap();
        let w_c = Tensor::randn([8, 8, 3, 3], 0.0, 0.2, &mut rng);
        let y_ref = ref_conv_act_cat(&[&x0_c, &x1_c], &w_c, None, 1, 1, 1, None);
        for (name, dev, dt, _, tol) in tc.parity_targets(1e-3, 4e-2) {
            let yg = Tensor::conv2d_act_cat(
                &[&to_dev(&x0_c, dev, dt), &to_dev(&x1_c, dev, dt)],
                &to_dev(&w_c, dev, dt),
                None,
                &cp3,
                None,
            )
            .unwrap();
            assert_nan_pattern_matches(&yg, &y_ref, tol, tol, &format!("cat NaN {name}"));
        }
    }

    // 7. Zero-dim zero-fill under poison_uninit(true).
    drop(_lk);
    let _poison = PoisonGuard::enable();
    for &dt in if tc.has_f16() { &[DType::F32, DType::F16][..] } else { &[DType::F32][..] } {
        let w = leaf(&Tensor::randn([6, 8, 3, 3], 0.0, 0.2, &mut rng), tc.dev_tc, dt);
        let y = Tensor::conv2d_act_cat(
            &[
                &zeros_on([0, 4, 4, 4], dt, tc.dev_tc).requires_grad_(),
                &zeros_on([0, 4, 4, 4], dt, tc.dev_tc).requires_grad_(),
            ],
            &w,
            None,
            &cp3,
            Some(UnaryOp::Sigmoid),
        )
        .unwrap();
        assert_eq!(y.dims(), &[0, 6, 4, 4]);
        assert!(
            f32s(y.backward_with(&zeros_on([0, 6, 4, 4], dt, tc.dev_tc)).unwrap().get(&w).unwrap())
                .iter()
                .all(|&v| v == 0.0)
        );
    }
}
