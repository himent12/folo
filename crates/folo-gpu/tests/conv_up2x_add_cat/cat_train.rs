//! GPU parity (F32, F16 non-TC, F16 TC, `!shader_f16`), 3×3 + 1×1 + split-K + strided channel-slice,
//! inference AND differentiable training (`dx_i`, `dw`, `db`), finite-difference grad check,
//! `GradScaler(65536)` AMP, duplicate-input & zero-channel branches, `ForwardPlans` 100% replay,
//! `ModifiedInPlace`, NaN, and zero-dim (`poison_uninit(true)`) tests for `Tensor::conv2d_act_cat`.

use folo_core::backend::UnaryOp;
use folo_core::rng::Rng;
use folo_core::{DType, Error as CoreError, Tensor, no_grad, with_autocast};
use folo_gpu::kernels::gemm_cat::CAT_STORAGE_BUFFERS;
use folo_gpu::{ForwardPlans, GpuOptions};

use super::{
    PoisonGuard, TEST_LOCK, assert_close, assert_nan_pattern_matches, check_tc_enabled, conv_params,
    f32_bits, f32s, gpu_finite_diff_check, private_dev, private_dev_opts, quant_f16, trace_ops, zeros_on,
};

fn ref_conv_act_cat(
    xs: &[&Tensor],
    w: &Tensor,
    bias: Option<&Tensor>,
    stride: usize,
    pad: usize,
    dil: usize,
    act: Option<UnaryOp>,
) -> Tensor {
    let cat = Tensor::cat(xs, 1).unwrap();
    let y = cat.conv2d(w, bias, stride, pad, dil, 1).unwrap();
    match act {
        Some(op) => y.unary(op).unwrap(),
        None => y,
    }
}

#[test]
fn conv2d_act_cat_3x3_and_train_parity_f32_f16_tc_nontc_and_no_f16() {
    let _lk = TEST_LOCK.read().unwrap();
    let tc_opts = GpuOptions { tensor_cores: true, ..GpuOptions::from_env() };
    let Some((dev_tc, ctx_tc)) = private_dev_opts(42, tc_opts) else { return };
    let Some((dev_notc, ctx_notc)) = private_dev(43) else { return };
    ctx_notc.set_tensor_cores(false);
    let no_f16_opts = GpuOptions { enable_f16: false, tensor_cores: false, ..GpuOptions::from_env() };
    let Some((dev_nof16, ctx_nof16)) = private_dev_opts(44, no_f16_opts) else { return };
    check_tc_enabled(&ctx_tc);

    let has_f16 = ctx_tc.caps().shader_f16;
    let has_tc = ctx_tc.tensor_cores();
    let has_7buf = ctx_tc.caps().max_storage_buffers >= CAT_STORAGE_BUFFERS;
    let mut rng = Rng::seed(5301);

    struct Case {
        b: usize,
        chs: &'static [usize],
        co: usize,
        h: usize,
        w_dim: usize,
        k: usize,
        s: usize,
        p: usize,
        dil: usize,
        act: Option<UnaryOp>,
        has_bias: bool,
        strided_first: bool,
        expect_split: bool,
        label: &'static str,
    }
    let cases = [
        Case {
            b: 2,
            chs: &[16, 8],
            co: 16,
            h: 6,
            w_dim: 6,
            k: 3,
            s: 1,
            p: 1,
            dil: 1,
            act: Some(UnaryOp::Sigmoid),
            has_bias: true,
            strided_first: false,
            expect_split: false,
            label: "3x3 2-part sigmoid (SpatialMemory)",
        },
        Case {
            b: 2,
            chs: &[16, 8],
            co: 8,
            h: 5,
            w_dim: 7,
            k: 3,
            s: 1,
            p: 1,
            dil: 1,
            act: Some(UnaryOp::Tanh),
            has_bias: true,
            strided_first: true,
            expect_split: false,
            label: "3x3 2-part odd tanh strided",
        },
        Case {
            b: 1,
            chs: &[4, 6, 5],
            co: 12,
            h: 8,
            w_dim: 8,
            k: 3,
            s: 2,
            p: 1,
            dil: 1,
            act: None,
            has_bias: false,
            strided_first: false,
            expect_split: false,
            label: "3x3 3-part s2p1 none",
        },
        Case {
            b: 1,
            chs: &[4, 4, 4, 4],
            co: 8,
            h: 7,
            w_dim: 7,
            k: 3,
            s: 1,
            p: 2,
            dil: 2,
            act: Some(UnaryOp::Silu),
            has_bias: true,
            strided_first: false,
            expect_split: false,
            label: "3x3 4-part dil=2 silu",
        },
        Case {
            b: 2,
            chs: &[8, 8, 8],
            co: 16,
            h: 8,
            w_dim: 8,
            k: 1,
            s: 1,
            p: 0,
            dil: 1,
            act: None,
            has_bias: true,
            strided_first: false,
            expect_split: false,
            label: "1x1 3-part train",
        },
        Case {
            b: 1,
            chs: &[32, 32],
            co: 32,
            h: 16,
            w_dim: 16,
            k: 3,
            s: 1,
            p: 1,
            dil: 1,
            act: Some(UnaryOp::Sigmoid),
            has_bias: true,
            strided_first: false,
            expect_split: true,
            label: "3x3 split-K cat",
        },
    ];

    for &Case { b, chs, co, h, w_dim, k, s, p, dil, act, has_bias, strided_first, expect_split, label } in
        &cases
    {
        let ci: usize = chs.iter().sum();
        let oh = (h + 2 * p - dil * (k - 1) - 1) / s + 1;
        let ow = (w_dim + 2 * p - dil * (k - 1) - 1) / s + 1;

        let raw_xs: Vec<Tensor> = chs
            .iter()
            .enumerate()
            .map(|(i, &c)| {
                let extra = if strided_first && i == 0 { 4 } else { 0 };
                Tensor::randn([b, c + extra, h, w_dim], 0.0, 0.35, &mut rng)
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

        // CPU composite reference (forward + backward).
        let xr: Vec<Tensor> = cpu_xs.iter().map(|t| t.detach().requires_grad_()).collect();
        let xr_refs: Vec<&Tensor> = xr.iter().collect();
        let wr = w_cpu.detach().requires_grad_();
        let br = b_cpu.as_ref().map(|t| t.detach().requires_grad_());
        let y_ref = ref_conv_act_cat(&xr_refs, &wr, br.as_ref(), s, p, dil, act);
        let gr_ref = y_ref.backward_with(&go_cpu).unwrap();

        // 1. GPU F32: both inference (no_grad) and training (grad-enabled) run fused with zero cat copy!
        let g_raws: Vec<Tensor> = raw_xs.iter().map(|t| t.to_device(dev_tc).unwrap()).collect();
        let xg: Vec<Tensor> = g_raws
            .iter()
            .enumerate()
            .map(|(i, t)| {
                if strided_first && i == 0 {
                    t.narrow(1, 2, chs[0]).unwrap().requires_grad_()
                } else {
                    t.detach().requires_grad_()
                }
            })
            .collect();
        let xg_refs: Vec<&Tensor> = xg.iter().collect();
        let wg = w_cpu.to_device(dev_tc).unwrap().detach().requires_grad_();
        let bg = b_cpu.as_ref().map(|t| t.to_device(dev_tc).unwrap().detach().requires_grad_());
        let gog = go_cpu.to_device(dev_tc).unwrap();

        let cp = conv_params(s, p, dil, 1);
        // Warmup then trace inference and training forward.
        let _ = {
            let _ng = no_grad();
            Tensor::conv2d_act_cat(&xg_refs, &wg, bg.as_ref(), &cp, act).unwrap()
        };
        let (y_inf, ops_inf) = trace_ops(&ctx_tc, || {
            let _ng = no_grad();
            Tensor::conv2d_act_cat(&xg_refs, &wg, bg.as_ref(), &cp, act).unwrap()
        });
        let (y_trn, ops_trn) =
            trace_ops(&ctx_tc, || Tensor::conv2d_act_cat(&xg_refs, &wg, bg.as_ref(), &cp, act).unwrap());
        if has_7buf {
            for (phase, ops) in [("infer", &ops_inf), ("train", &ops_trn)] {
                let names: Vec<_> = ops.iter().map(|o| o.name).collect();
                assert!(names.contains(&"gemm_cat"), "{label} F32 {phase}: expected gemm_cat in {names:?}");
                assert!(
                    !names.iter().any(|&n| n == "move" || n == "move_vec4" || n == "scatter"),
                    "{label} F32 {phase}: unexpected cat copy kernel in {names:?}"
                );
                if expect_split {
                    assert!(
                        names.contains(&"conv_split_finish"),
                        "{label} F32 {phase}: expected conv_split_finish in {names:?}"
                    );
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

        // 2. GPU F16 non-TC & F16 TC (training + inference)
        if has_f16 {
            let xr16: Vec<Tensor> = cpu_xs.iter().map(|t| quant_f16(t).detach().requires_grad_()).collect();
            let xr16_refs: Vec<&Tensor> = xr16.iter().collect();
            let wr16 = quant_f16(&w_cpu).detach().requires_grad_();
            let br16 = b_cpu.as_ref().map(|t| quant_f16(t).detach().requires_grad_());
            let go16 = quant_f16(&go_cpu);
            let y_ref16 = ref_conv_act_cat(&xr16_refs, &wr16, br16.as_ref(), s, p, dil, act);
            let gr_ref16 = y_ref16.backward_with(&go16).unwrap();

            let mut modes = vec![("F16 non-TC", dev_notc, &ctx_notc, false)];
            if has_tc {
                modes.push(("F16 TC", dev_tc, &ctx_tc, true));
            }
            for (mname, dev, ctx, is_tc) in modes {
                let raw16: Vec<Tensor> =
                    raw_xs.iter().map(|t| t.to_device(dev).unwrap().to_dtype(DType::F16).unwrap()).collect();
                let x16: Vec<Tensor> = raw16
                    .iter()
                    .enumerate()
                    .map(|(i, t)| {
                        if strided_first && i == 0 {
                            t.narrow(1, 2, chs[0]).unwrap().requires_grad_()
                        } else {
                            t.detach().requires_grad_()
                        }
                    })
                    .collect();
                let x16_refs: Vec<&Tensor> = x16.iter().collect();
                let w16 =
                    w_cpu.to_device(dev).unwrap().to_dtype(DType::F16).unwrap().detach().requires_grad_();
                let b16 = b_cpu.as_ref().map(|t| {
                    t.to_device(dev).unwrap().to_dtype(DType::F16).unwrap().detach().requires_grad_()
                });
                let go_g16 = go_cpu.to_device(dev).unwrap().to_dtype(DType::F16).unwrap();

                let _ = {
                    let _ng = no_grad();
                    Tensor::conv2d_act_cat(&x16_refs, &w16, b16.as_ref(), &cp, act).unwrap()
                };
                let (y16, ops16) = trace_ops(ctx, || {
                    Tensor::conv2d_act_cat(&x16_refs, &w16, b16.as_ref(), &cp, act).unwrap()
                });
                assert_eq!(y16.dtype(), DType::F16);
                if has_7buf {
                    let names: Vec<_> = ops16.iter().map(|o| o.name).collect();
                    let want = if is_tc { "coop_gemm_cat" } else { "gemm_cat" };
                    assert!(names.contains(&want), "{label} {mname}: expected {want} in {names:?}");
                    assert!(
                        !names.iter().any(|&n| n == "move" || n == "move_vec4" || n == "scatter"),
                        "{label} {mname}: unexpected cat copy in {names:?}"
                    );
                }
                let g16 = y16.backward_with(&go_g16).unwrap();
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
            let x_nf: Vec<Tensor> =
                cpu_xs.iter().map(|t| t.to_device(dev_nof16).unwrap().detach().requires_grad_()).collect();
            let x_nf_refs: Vec<&Tensor> = x_nf.iter().collect();
            let w_nf = w_cpu.to_device(dev_nof16).unwrap().detach().requires_grad_();
            let b_nf = b_cpu.as_ref().map(|t| t.to_device(dev_nof16).unwrap().detach().requires_grad_());
            let go_nf = go_cpu.to_device(dev_nof16).unwrap();
            let y_nf =
                with_autocast(true, || Tensor::conv2d_act_cat(&x_nf_refs, &w_nf, b_nf.as_ref(), &cp, act))
                    .unwrap();
            assert_eq!(y_nf.dtype(), DType::F32);
            let g_nf = y_nf.backward_with(&go_nf).unwrap();
            assert_close(&y_nf, &y_ref, 5e-4, 5e-4, &format!("cat !shader_f16 fwd {label}"));
            assert_close(
                g_nf.get(&w_nf).unwrap(),
                gr_ref.get(&wr).unwrap(),
                2e-3,
                2e-3,
                &format!("cat !shader_f16 dw {label}"),
            );
        }
    }

    for (tag, ctx) in [("TC", &ctx_tc), ("non-TC", &ctx_notc), ("!f16", &ctx_nof16)] {
        assert!(
            ctx.kernels_without_registry().is_empty(),
            "conv2d_act_cat {tag} unregistered kernels: {:?}",
            ctx.kernels_without_registry()
        );
    }
}

#[test]
fn conv2d_act_cat_grad_check_amp_plan_and_edges() {
    let _lk = TEST_LOCK.read().unwrap();
    let tc_opts = GpuOptions { tensor_cores: true, ..GpuOptions::from_env() };
    let Some((dev_tc, ctx_tc)) = private_dev_opts(45, tc_opts) else { return };
    let Some((dev_notc, ctx_notc)) = private_dev(46) else { return };
    ctx_notc.set_tensor_cores(false);
    let has_f16 = ctx_tc.caps().shader_f16;
    let has_tc = ctx_tc.tensor_cores();
    let mut rng = Rng::seed(5302);

    let cp3 = conv_params(1, 1, 1, 1);
    // 1. Finite-difference gradient check on GPU F32 (< 1e-3) for None, Sigmoid, Tanh, Silu.
    for act in [None, Some(UnaryOp::Sigmoid), Some(UnaryOp::Tanh), Some(UnaryOp::Silu)] {
        let x0 = Tensor::randn([1, 2, 3, 3], 0.0, 0.5, &mut rng).to_device(dev_tc).unwrap();
        let x1 = Tensor::randn([1, 3, 3, 3], 0.0, 0.5, &mut rng).to_device(dev_tc).unwrap();
        let w = Tensor::randn([4, 5, 3, 3], 0.0, 0.4, &mut rng).to_device(dev_tc).unwrap();
        let b = Tensor::randn([4], 0.0, 0.3, &mut rng).to_device(dev_tc).unwrap();
        let coeff = Tensor::randn([1, 4, 3, 3], 0.0, 0.5, &mut rng).to_device(dev_tc).unwrap();
        gpu_finite_diff_check(
            &[x0, x1, w, b],
            |xs| {
                Tensor::conv2d_act_cat(&[&xs[0], &xs[1]], &xs[2], Some(&xs[3]), &cp3, act)
                    .unwrap()
                    .mul(&coeff)
                    .unwrap()
            },
            1e-3,
            &format!("gpu conv2d_act_cat grad_check {act:?}"),
        );
    }

    // 2. GradScaler(65536) AMP test (F32 master weights + F16 inputs, fused 3x3 train forward).
    if has_f16 {
        let x0_c = Tensor::randn([2, 16, 8, 8], 0.0, 0.35, &mut rng);
        let x1_c = Tensor::randn([2, 8, 8, 8], 0.0, 0.35, &mut rng);
        let w_c = Tensor::randn([16, 24, 3, 3], 0.0, 0.2, &mut rng);
        let b_c = Tensor::randn([16], 0.0, 0.15, &mut rng);
        let go_c = Tensor::randn([2, 16, 8, 8], 0.0, 0.02, &mut rng);

        let x0r = quant_f16(&x0_c).detach().requires_grad_();
        let x1r = quant_f16(&x1_c).detach().requires_grad_();
        let wr = quant_f16(&w_c).detach().requires_grad_();
        let br = quant_f16(&b_c).detach().requires_grad_();
        let gr_ref = ref_conv_act_cat(&[&x0r, &x1r], &wr, Some(&br), 1, 1, 1, Some(UnaryOp::Sigmoid))
            .backward_with(&quant_f16(&go_c))
            .unwrap();

        let x0g = x0_c.to_device(dev_tc).unwrap().detach().requires_grad_();
        let x1g = x1_c.to_device(dev_tc).unwrap().detach().requires_grad_();
        let wg = w_c.to_device(dev_tc).unwrap().detach().requires_grad_();
        let bg = b_c.to_device(dev_tc).unwrap().detach().requires_grad_();
        let loss_scale = 65536.0f32;
        let scaled_go =
            go_c.mul_scalar(loss_scale).unwrap().to_device(dev_tc).unwrap().to_dtype(DType::F16).unwrap();

        let y_amp = with_autocast(true, || {
            Tensor::conv2d_act_cat(&[&x0g, &x1g], &wg, Some(&bg), &cp3, Some(UnaryOp::Sigmoid))
        })
        .unwrap();
        assert_eq!(y_amp.dtype(), DType::F16);
        let g_amp = y_amp.backward_with(&scaled_go).unwrap();
        assert_eq!(g_amp.get(&wg).unwrap().dtype(), DType::F32);
        assert_eq!(g_amp.get(&bg).unwrap().dtype(), DType::F32);
        for (name, got, want) in [
            ("dx0", g_amp.get(&x0g).unwrap(), gr_ref.get(&x0r).unwrap()),
            ("dx1", g_amp.get(&x1g).unwrap(), gr_ref.get(&x1r).unwrap()),
            ("dw", g_amp.get(&wg).unwrap(), gr_ref.get(&wr).unwrap()),
            ("db", g_amp.get(&bg).unwrap(), gr_ref.get(&br).unwrap()),
        ] {
            let unscaled = got.to_dtype(DType::F32).unwrap().mul_scalar(1.0 / loss_scale).unwrap();
            assert_close(&unscaled, want, 4e-2, 4e-2, &format!("cat AMP GradScaler(65536) {name}"));
        }

        // Mixed F16/F32 AMP training fallback (xs.len() == 5 > MAX_CAT_PARTS and non-contiguous branch).
        let xs5_c: Vec<Tensor> = (0..5).map(|_| Tensor::randn([1, 2, 4, 4], 0.0, 0.35, &mut rng)).collect();
        let w5_c = Tensor::randn([4, 10, 3, 3], 0.0, 0.2, &mut rng);
        let b5_c = Tensor::randn([4], 0.0, 0.15, &mut rng);
        let go5_c = Tensor::randn([1, 4, 4, 4], 0.0, 0.25, &mut rng);
        let xs5_r: Vec<Tensor> = xs5_c.iter().map(|t| quant_f16(t).detach().requires_grad_()).collect();
        let xs5_rp: Vec<&Tensor> = xs5_r.iter().collect();
        let (w5_r, b5_r) =
            (quant_f16(&w5_c).detach().requires_grad_(), quant_f16(&b5_c).detach().requires_grad_());
        let y5_r = ref_conv_act_cat(&xs5_rp, &w5_r, Some(&b5_r), 1, 1, 1, Some(UnaryOp::Sigmoid));
        let g5_r = y5_r.backward_with(&quant_f16(&go5_c)).unwrap();

        let xs5_g: Vec<Tensor> = xs5_c
            .iter()
            .enumerate()
            .map(|(i, t)| {
                let g = t.to_device(dev_tc).unwrap();
                let g = if i % 2 == 0 { g.to_dtype(DType::F16).unwrap() } else { g };
                g.detach().requires_grad_()
            })
            .collect();
        let xs5_gp: Vec<&Tensor> = xs5_g.iter().collect();
        let w5_g = w5_c.to_device(dev_tc).unwrap().detach().requires_grad_();
        let b5_g = b5_c.to_device(dev_tc).unwrap().detach().requires_grad_();
        let y5_g = with_autocast(true, || {
            Tensor::conv2d_act_cat(&xs5_gp, &w5_g, Some(&b5_g), &cp3, Some(UnaryOp::Sigmoid))
        })
        .unwrap();
        assert_eq!(y5_g.dtype(), DType::F16);
        assert_close(&y5_g, &y5_r, 3e-2, 3e-2, "cat AMP mixed 5-branch fwd");
        let go5_g = go5_c.to_device(dev_tc).unwrap().to_dtype(DType::F16).unwrap();
        let g5_g = y5_g.backward_with(&go5_g).unwrap();
        for (i, (xg, xr)) in xs5_g.iter().zip(&xs5_r).enumerate() {
            assert_eq!(g5_g.get(xg).unwrap().dtype(), xg.dtype(), "cat AMP mixed 5-branch dx[{i}] dtype");
            assert_close(
                g5_g.get(xg).unwrap(),
                g5_r.get(xr).unwrap(),
                4e-2,
                4e-2,
                &format!("cat AMP mixed dx[{i}]"),
            );
        }
        assert_eq!(g5_g.get(&w5_g).unwrap().dtype(), DType::F32);
        assert_eq!(g5_g.get(&b5_g).unwrap().dtype(), DType::F32);
        assert_close(
            g5_g.get(&w5_g).unwrap(),
            g5_r.get(&w5_r).unwrap(),
            4e-2,
            4e-2,
            "cat AMP mixed 5-branch dw",
        );
        assert_close(
            g5_g.get(&b5_g).unwrap(),
            g5_r.get(&b5_r).unwrap(),
            4e-2,
            4e-2,
            "cat AMP mixed 5-branch db",
        );

        // Non-contiguous branch (transposed) with F16 weight and F32 bias under AMP.
        let nc0_g =
            xs5_c[0].to_device(dev_tc).unwrap().to_dtype(DType::F16).unwrap().detach().requires_grad_();
        let nc1_base = xs5_c[1].to_device(dev_tc).unwrap().detach().requires_grad_();
        let nc1_g = nc1_base.transpose(2, 3).unwrap();
        let wnc_c = Tensor::randn([4, 4, 3, 3], 0.0, 0.2, &mut rng);
        let wnc_g = wnc_c.to_device(dev_tc).unwrap().to_dtype(DType::F16).unwrap().detach().requires_grad_();
        let bnc_g = b5_c.to_device(dev_tc).unwrap().detach().requires_grad_();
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
        assert_close(&ync_g, &ync_r, 3e-2, 3e-2, "cat AMP non-contig F16-w/F32-b fwd");
        let gnc = ync_g.backward_with(&go5_g).unwrap();
        assert_eq!(gnc.get(&nc0_g).unwrap().dtype(), DType::F16);
        assert_eq!(gnc.get(&nc1_base).unwrap().dtype(), DType::F32);
        assert_eq!(gnc.get(&wnc_g).unwrap().dtype(), DType::F16);
        assert_eq!(gnc.get(&bnc_g).unwrap().dtype(), DType::F32);
    }

    // 3. Duplicate input &[&a, &a] & zero-channel branch &[&a, &empty, &b].
    {
        let a_c = Tensor::randn([2, 4, 4, 4], 0.0, 0.4, &mut rng);
        let w_c = Tensor::randn([6, 8, 3, 3], 0.0, 0.25, &mut rng);
        let go_c = Tensor::randn([2, 6, 4, 4], 0.0, 0.3, &mut rng);

        let ac = a_c.detach().requires_grad_();
        let wc = w_c.detach().requires_grad_();
        let gc = ref_conv_act_cat(&[&ac, &ac], &wc, None, 1, 1, 1, Some(UnaryOp::Tanh))
            .backward_with(&go_c)
            .unwrap();

        let ag = a_c.to_device(dev_tc).unwrap().detach().requires_grad_();
        let wg = w_c.to_device(dev_tc).unwrap().detach().requires_grad_();
        let gog = go_c.to_device(dev_tc).unwrap();
        let gg = Tensor::conv2d_act_cat(&[&ag, &ag], &wg, None, &cp3, Some(UnaryOp::Tanh))
            .unwrap()
            .backward_with(&gog)
            .unwrap();
        assert_close(gg.get(&ag).unwrap(), gc.get(&ac).unwrap(), 1e-3, 1e-3, "cat dup-input da");
        assert_close(gg.get(&wg).unwrap(), gc.get(&wc).unwrap(), 1e-3, 1e-3, "cat dup-input dw");

        // Zero-channel middle branch:
        let empty = zeros_on([2, 0, 4, 4], DType::F32, dev_tc).requires_grad_();
        let b_g = Tensor::randn([2, 4, 4, 4], 0.0, 0.4, &mut rng).to_device(dev_tc).unwrap().requires_grad_();
        let y_z = Tensor::conv2d_act_cat(&[&ag, &empty, &b_g], &wg, None, &cp3, None).unwrap();
        let g_z = y_z.backward_with(&gog).unwrap();
        assert_eq!(g_z.get(&empty).unwrap().dims(), &[2, 0, 4, 4]);
    }

    // 4. ForwardPlans 100% replay verification (bit-exact vs direct).
    {
        let dt = if has_f16 { DType::F16 } else { DType::F32 };
        let w = Tensor::randn([16, 24, 3, 3], 0.0, 0.25, &mut rng)
            .to_device(dev_tc)
            .unwrap()
            .to_dtype(dt)
            .unwrap();
        let b = Tensor::randn([16], 0.0, 0.2, &mut rng).to_device(dev_tc).unwrap().to_dtype(dt).unwrap();
        let plans = ForwardPlans::new();
        let _ng = no_grad();
        let ext = |f: &mut dyn FnMut(&Tensor)| {
            f(&w);
            f(&b);
        };
        for step in 0..4 {
            let x0 = Tensor::randn([1, 16, 8, 8], 0.0, 0.4, &mut rng)
                .to_device(dev_tc)
                .unwrap()
                .to_dtype(dt)
                .unwrap();
            let x1 = Tensor::randn([1, 8, 8, 8], 0.0, 0.4, &mut rng)
                .to_device(dev_tc)
                .unwrap()
                .to_dtype(dt)
                .unwrap();
            let direct =
                Tensor::conv2d_act_cat(&[&x0, &x1], &w, Some(&b), &cp3, Some(UnaryOp::Sigmoid)).unwrap();
            let planned = plans
                .run_many(&[3], &[&x0, &x1], &ext, |inps| {
                    Ok::<_, CoreError>(vec![Tensor::conv2d_act_cat(
                        &[inps[0], inps[1]],
                        &w,
                        Some(&b),
                        &cp3,
                        Some(UnaryOp::Sigmoid),
                    )?])
                })
                .unwrap();
            assert_eq!(f32_bits(&planned[0]), f32_bits(&direct), "cat ForwardPlans step {step} bit-exact");
        }
        assert!(
            plans.replays() >= 2 && plans.refusal().is_none(),
            "cat ForwardPlans expected replays >= 2 (replays={}, refusal={:?})",
            plans.replays(),
            plans.refusal()
        );
    }

    // 5. ModifiedInPlace version check.
    {
        let x0 = Tensor::randn([1, 4, 4, 4], 0.0, 0.3, &mut rng).to_device(dev_tc).unwrap().requires_grad_();
        let x1 = Tensor::randn([1, 4, 4, 4], 0.0, 0.3, &mut rng).to_device(dev_tc).unwrap().requires_grad_();
        let w = Tensor::randn([4, 8, 3, 3], 0.0, 0.2, &mut rng).to_device(dev_tc).unwrap().requires_grad_();
        let y = Tensor::conv2d_act_cat(&[&x0, &x1], &w, None, &cp3, Some(UnaryOp::Sigmoid)).unwrap();
        {
            let _ng = no_grad();
            x1.copy_from(&x1.add_scalar(1.0).unwrap()).unwrap();
        }
        assert!(
            matches!(y.sum_all().unwrap().backward(), Err(CoreError::ModifiedInPlace { .. })),
            "expected ModifiedInPlace after mutating saved cat branch"
        );
    }

    // 6. NaN propagation across F32, F16 non-TC, F16 TC.
    {
        let x0_c = Tensor::randn([1, 4, 4, 4], 0.0, 0.3, &mut rng);
        let mut x1v = Tensor::randn([1, 4, 4, 4], 0.0, 0.3, &mut rng).to_vec::<f32>().unwrap();
        x1v[0] = f32::NAN;
        let x1_c = Tensor::from_vec(x1v, [1, 4, 4, 4]).unwrap();
        let w_c = Tensor::randn([8, 8, 3, 3], 0.0, 0.2, &mut rng);
        let y_ref = ref_conv_act_cat(&[&x0_c, &x1_c], &w_c, None, 1, 1, 1, None);
        let mut targets = vec![("F32", dev_tc, DType::F32, 1e-3f32)];
        if has_f16 {
            targets.push(("F16 non-TC", dev_notc, DType::F16, 4e-2));
        }
        if has_tc {
            targets.push(("F16 TC", dev_tc, DType::F16, 4e-2));
        }
        for (name, dev, dt, tol) in targets {
            let x0g = x0_c.to_device(dev).unwrap().to_dtype(dt).unwrap();
            let x1g = x1_c.to_device(dev).unwrap().to_dtype(dt).unwrap();
            let wg = w_c.to_device(dev).unwrap().to_dtype(dt).unwrap();
            let yg = Tensor::conv2d_act_cat(&[&x0g, &x1g], &wg, None, &cp3, None).unwrap();
            assert_nan_pattern_matches(&yg, &y_ref, tol, tol, &format!("cat NaN {name}"));
        }
    }

    // 7. Zero-dim zero-fill under poison_uninit(true) (exclusive write lock).
    drop(_lk);
    let _wlk = TEST_LOCK.write().unwrap();
    let _poison = PoisonGuard::on();
    for &dt in if has_f16 { &[DType::F32, DType::F16][..] } else { &[DType::F32][..] } {
        let x0 = zeros_on([0, 4, 4, 4], dt, dev_tc).requires_grad_();
        let x1 = zeros_on([0, 4, 4, 4], dt, dev_tc).requires_grad_();
        let w = Tensor::randn([6, 8, 3, 3], 0.0, 0.2, &mut rng)
            .to_device(dev_tc)
            .unwrap()
            .to_dtype(dt)
            .unwrap()
            .requires_grad_();
        let y = Tensor::conv2d_act_cat(&[&x0, &x1], &w, None, &cp3, Some(UnaryOp::Sigmoid)).unwrap();
        assert_eq!(y.dims(), &[0, 6, 4, 4]);
        let g = y.backward_with(&zeros_on([0, 6, 4, 4], dt, dev_tc)).unwrap();
        assert!(f32s(g.get(&w).unwrap()).iter().all(|&v| v == 0.0), "cat B=0 dw {dt} must be zero");
    }
}
