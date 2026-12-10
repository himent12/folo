//! GPU parity (F32, F16 non-TC, F16 TC, `!shader_f16`), split-K, strided channel-slice,
//! finite-difference grad check, `GradScaler(65536)` AMP, `ForwardPlans` 100% replay,
//! tape VRAM reduction, `ModifiedInPlace`, NaN, and zero-dim (`poison_uninit(true)`) tests
//! for algebraically exact 4-quadrant `Tensor::conv2d_up2x`.

use folo_core::rng::Rng;
use folo_core::{DType, Error as CoreError, Tensor, no_grad, with_autocast};
use folo_gpu::{ForwardPlans, GpuOptions};

use super::{
    PoisonGuard, TEST_LOCK, assert_close, assert_nan_pattern_matches, check_tc_enabled, f32_bits, f32s,
    gpu_finite_diff_check, private_dev, private_dev_opts, quant_f16, trace_ops, zeros_on,
};

fn ref_up2x(x: &Tensor, w: &Tensor, bias: Option<&Tensor>) -> Tensor {
    x.upsample_nearest2d(2).unwrap().conv2d(w, bias, 1, 1, 1, 1).unwrap()
}

#[test]
fn conv2d_up2x_parity_f32_f16_tc_nontc_and_no_f16() {
    let _lk = TEST_LOCK.read().unwrap();
    let tc_opts = GpuOptions { tensor_cores: true, ..GpuOptions::from_env() };
    let Some((dev_tc, ctx_tc)) = private_dev_opts(32, tc_opts) else { return };
    let Some((dev_notc, ctx_notc)) = private_dev(33) else { return };
    ctx_notc.set_tensor_cores(false);
    let no_f16_opts = GpuOptions { enable_f16: false, tensor_cores: false, ..GpuOptions::from_env() };
    let Some((dev_nof16, ctx_nof16)) = private_dev_opts(34, no_f16_opts) else { return };
    check_tc_enabled(&ctx_tc);

    let has_f16 = ctx_tc.caps().shader_f16;
    let has_tc = ctx_tc.tensor_cores();
    let mut rng = Rng::seed(5101);

    // Cover 1x1 (4 corners simultaneous), 2x2, odd 3x5, 4x4, 16x16, strided channel-slice,
    // with/without bias, and large-K split-K (C_in=256, K=1024, H=8, W=8 => out_elems=16384 >= 8000).
    struct Case {
        b: usize,
        ci: usize,
        co: usize,
        h: usize,
        w_dim: usize,
        has_bias: bool,
        strided_slice: bool,
        expect_split: bool,
        label: &'static str,
    }
    let cases = [
        Case {
            b: 1,
            ci: 4,
            co: 8,
            h: 1,
            w_dim: 1,
            has_bias: true,
            strided_slice: false,
            expect_split: false,
            label: "1x1 corners",
        },
        Case {
            b: 2,
            ci: 6,
            co: 5,
            h: 2,
            w_dim: 2,
            has_bias: false,
            strided_slice: false,
            expect_split: false,
            label: "2x2 nobias odd ch",
        },
        Case {
            b: 2,
            ci: 8,
            co: 12,
            h: 3,
            w_dim: 5,
            has_bias: true,
            strided_slice: false,
            expect_split: false,
            label: "3x5 odd spatial",
        },
        Case {
            b: 1,
            ci: 16,
            co: 16,
            h: 4,
            w_dim: 4,
            has_bias: true,
            strided_slice: true,
            expect_split: false,
            label: "4x4 strided channel-slice",
        },
        Case {
            b: 2,
            ci: 16,
            co: 24,
            h: 16,
            w_dim: 16,
            has_bias: true,
            strided_slice: false,
            expect_split: false,
            label: "16x16 unet stage",
        },
        Case {
            b: 1,
            ci: 256,
            co: 64,
            h: 8,
            w_dim: 8,
            has_bias: true,
            strided_slice: false,
            expect_split: true,
            label: "8x8 split-K large K",
        },
    ];

    for &Case { b, ci, co, h, w_dim, has_bias, strided_slice, expect_split, label } in &cases {
        let raw_ci = if strided_slice { ci + 6 } else { ci };
        let x_raw = Tensor::randn([b, raw_ci, h, w_dim], 0.0, 0.35, &mut rng);
        let x_cpu = if strided_slice { x_raw.narrow(1, 3, ci).unwrap() } else { x_raw.clone() };
        let w_cpu = Tensor::randn([co, ci, 3, 3], 0.0, 0.25, &mut rng);
        let b_cpu = has_bias.then(|| Tensor::randn([co], 0.0, 0.2, &mut rng));
        let go_cpu = Tensor::randn([b, co, h * 2, w_dim * 2], 0.0, 0.3, &mut rng);

        // Exact reference: Upsample2x + Conv3x3 on CPU.
        let xr = x_cpu.detach().requires_grad_();
        let wr = w_cpu.detach().requires_grad_();
        let br = b_cpu.as_ref().map(|t| t.detach().requires_grad_());
        let y_ref = ref_up2x(&xr, &wr, br.as_ref());
        let gr_ref = y_ref.backward_with(&go_cpu).unwrap();

        // 1. GPU F32
        let xg_raw = x_raw.to_device(dev_tc).unwrap();
        let xg = if strided_slice {
            xg_raw.narrow(1, 3, ci).unwrap().requires_grad_()
        } else {
            xg_raw.detach().requires_grad_()
        };
        let wg = w_cpu.to_device(dev_tc).unwrap().detach().requires_grad_();
        let bg = b_cpu.as_ref().map(|t| t.to_device(dev_tc).unwrap().detach().requires_grad_());
        let gog = go_cpu.to_device(dev_tc).unwrap();

        // Warmup pipeline then trace.
        let _ = with_no_grad_eval(&xg, &wg, bg.as_ref());
        let ((yg, gg), ops_f32) = trace_ops(&ctx_tc, || {
            let y = xg.conv2d_up2x(&wg, bg.as_ref()).unwrap();
            let g = y.backward_with(&gog).unwrap();
            (y, g)
        });
        assert!(
            ops_f32.iter().any(|o| o.name == "conv2d_up2x_pack"),
            "{label} F32: expected conv2d_up2x_pack in {:?}",
            ops_f32.iter().map(|o| o.name).collect::<Vec<_>>()
        );
        assert!(
            ops_f32.iter().any(|o| o.name == "conv2d_up2x_dx_pack")
                && ops_f32.iter().any(|o| o.name == "conv2d_up2x_dw_fold"),
            "{label} F32: expected up2x backward pack/fold kernels"
        );
        assert!(
            !ops_f32.iter().any(|o| o.name.starts_with("upsample")),
            "{label} F32: must not dispatch upsample kernel"
        );
        if expect_split {
            assert!(
                ops_f32.iter().any(|o| o.name == "conv_up2x_split_finish"),
                "{label} F32: expected conv_up2x_split_finish in {:?}",
                ops_f32.iter().map(|o| o.name).collect::<Vec<_>>()
            );
        }
        assert_close(&yg, &y_ref, 5e-4, 5e-4, &format!("up2x F32 fwd {label}"));
        assert_close(
            gg.get(&xg).unwrap(),
            gr_ref.get(&xr).unwrap(),
            1e-3,
            1e-3,
            &format!("up2x F32 dx {label}"),
        );
        assert_close(
            gg.get(&wg).unwrap(),
            gr_ref.get(&wr).unwrap(),
            2e-3,
            2e-3,
            &format!("up2x F32 dw {label}"),
        );
        if let (Some(bg), Some(br)) = (&bg, &br) {
            assert_close(
                gg.get(bg).unwrap(),
                gr_ref.get(br).unwrap(),
                1e-3,
                1e-3,
                &format!("up2x F32 db {label}"),
            );
        }

        // 2. GPU F16 non-TC & F16 TC
        if has_f16 {
            let xr16 = quant_f16(&x_cpu).detach().requires_grad_();
            let wr16 = quant_f16(&w_cpu).detach().requires_grad_();
            let br16 = b_cpu.as_ref().map(|t| quant_f16(t).detach().requires_grad_());
            let go16 = quant_f16(&go_cpu);
            let y_ref16 = ref_up2x(&xr16, &wr16, br16.as_ref());
            let gr_ref16 = y_ref16.backward_with(&go16).unwrap();

            let mut modes = vec![("F16 non-TC", dev_notc, &ctx_notc, false)];
            if has_tc {
                modes.push(("F16 TC", dev_tc, &ctx_tc, true));
            }
            for (mname, dev, ctx, is_tc) in modes {
                let x_raw16 = x_raw.to_device(dev).unwrap().to_dtype(DType::F16).unwrap();
                let x16 = if strided_slice {
                    x_raw16.narrow(1, 3, ci).unwrap().requires_grad_()
                } else {
                    x_raw16.detach().requires_grad_()
                };
                let w16 =
                    w_cpu.to_device(dev).unwrap().to_dtype(DType::F16).unwrap().detach().requires_grad_();
                let b16 = b_cpu.as_ref().map(|t| {
                    t.to_device(dev).unwrap().to_dtype(DType::F16).unwrap().detach().requires_grad_()
                });
                let go_g16 = go_cpu.to_device(dev).unwrap().to_dtype(DType::F16).unwrap();

                let _ = with_no_grad_eval(&x16, &w16, b16.as_ref());
                let ((y16, g16), ops16) = trace_ops(ctx, || {
                    let y = x16.conv2d_up2x(&w16, b16.as_ref()).unwrap();
                    let g = y.backward_with(&go_g16).unwrap();
                    (y, g)
                });
                assert_eq!(y16.dtype(), DType::F16);
                if is_tc {
                    assert!(
                        ops16.iter().any(|o| o.name == "coop_gemm"),
                        "{label} {mname}: expected coop_gemm in {:?}",
                        ops16.iter().map(|o| o.name).collect::<Vec<_>>()
                    );
                }
                if expect_split {
                    assert!(
                        ops16.iter().any(|o| o.name == "conv_up2x_split_finish"),
                        "{label} {mname}: expected conv_up2x_split_finish in {:?}",
                        ops16.iter().map(|o| o.name).collect::<Vec<_>>()
                    );
                }
                let (atol, rtol) = (3e-2, 3e-2);
                assert_close(&y16, &y_ref16, atol, rtol, &format!("up2x {mname} fwd {label}"));
                assert_close(
                    g16.get(&x16).unwrap(),
                    gr_ref16.get(&xr16).unwrap(),
                    5e-2,
                    4e-2,
                    &format!("up2x {mname} dx {label}"),
                );
                assert_close(
                    g16.get(&w16).unwrap(),
                    gr_ref16.get(&wr16).unwrap(),
                    6e-2,
                    5e-2,
                    &format!("up2x {mname} dw {label}"),
                );
                if let (Some(b16), Some(br16)) = (&b16, &br16) {
                    assert_close(
                        g16.get(b16).unwrap(),
                        gr_ref16.get(br16).unwrap(),
                        5e-2,
                        4e-2,
                        &format!("up2x {mname} db {label}"),
                    );
                }
            }
        }

        // 3. `!shader_f16` fallback device (F32 + autocast staying F32 cleanly)
        if !expect_split {
            let x_nf = x_cpu.to_device(dev_nof16).unwrap().detach().requires_grad_();
            let w_nf = w_cpu.to_device(dev_nof16).unwrap().detach().requires_grad_();
            let b_nf = b_cpu.as_ref().map(|t| t.to_device(dev_nof16).unwrap().detach().requires_grad_());
            let go_nf = go_cpu.to_device(dev_nof16).unwrap();
            let y_nf = with_autocast(true, || x_nf.conv2d_up2x(&w_nf, b_nf.as_ref())).unwrap();
            assert_eq!(y_nf.dtype(), DType::F32);
            let g_nf = y_nf.backward_with(&go_nf).unwrap();
            assert_close(&y_nf, &y_ref, 5e-4, 5e-4, &format!("up2x !shader_f16 fwd {label}"));
            assert_close(
                g_nf.get(&x_nf).unwrap(),
                gr_ref.get(&xr).unwrap(),
                1e-3,
                1e-3,
                &format!("up2x !shader_f16 dx {label}"),
            );
            assert_close(
                g_nf.get(&w_nf).unwrap(),
                gr_ref.get(&wr).unwrap(),
                2e-3,
                2e-3,
                &format!("up2x !shader_f16 dw {label}"),
            );
        }
    }

    for (tag, ctx) in [("TC", &ctx_tc), ("non-TC", &ctx_notc), ("!f16", &ctx_nof16)] {
        assert!(
            ctx.kernels_without_registry().is_empty(),
            "up2x {tag} unregistered kernels: {:?}",
            ctx.kernels_without_registry()
        );
    }
}

fn with_no_grad_eval(x: &Tensor, w: &Tensor, b: Option<&Tensor>) -> Tensor {
    let _ng = no_grad();
    x.conv2d_up2x(w, b).unwrap()
}

#[test]
fn conv2d_up2x_grad_check_amp_plan_edges_and_vram() {
    let _lk = TEST_LOCK.read().unwrap();
    let tc_opts = GpuOptions { tensor_cores: true, ..GpuOptions::from_env() };
    let Some((dev_tc, ctx_tc)) = private_dev_opts(35, tc_opts) else { return };
    let Some((dev_notc, ctx_notc)) = private_dev(36) else { return };
    ctx_notc.set_tensor_cores(false);
    let has_f16 = ctx_tc.caps().shader_f16;
    let has_tc = ctx_tc.tensor_cores();
    let mut rng = Rng::seed(5102);

    // 1. Finite-difference gradient check on GPU F32 (< 1e-3).
    {
        let x = Tensor::randn([1, 3, 2, 3], 0.0, 0.5, &mut rng).to_device(dev_tc).unwrap();
        let w = Tensor::randn([4, 3, 3, 3], 0.0, 0.4, &mut rng).to_device(dev_tc).unwrap();
        let b = Tensor::randn([4], 0.0, 0.3, &mut rng).to_device(dev_tc).unwrap();
        let coeff = Tensor::randn([1, 4, 4, 6], 0.0, 0.5, &mut rng).to_device(dev_tc).unwrap();
        gpu_finite_diff_check(
            &[x, w, b],
            |xs| xs[0].conv2d_up2x(&xs[1], Some(&xs[2])).unwrap().mul(&coeff).unwrap(),
            1e-3,
            "gpu conv2d_up2x grad_check",
        );
    }

    // 2. GradScaler(65536) AMP test (F32 master weights + cached F16 shadows, finite F32 grads).
    if has_f16 {
        let x_c = Tensor::randn([2, 16, 8, 8], 0.0, 0.35, &mut rng);
        let w_c = Tensor::randn([16, 16, 3, 3], 0.0, 0.2, &mut rng);
        let b_c = Tensor::randn([16], 0.0, 0.15, &mut rng);
        let go_c = Tensor::randn([2, 16, 16, 16], 0.0, 0.02, &mut rng);

        let xr = quant_f16(&x_c).detach().requires_grad_();
        let wr = quant_f16(&w_c).detach().requires_grad_();
        let br = quant_f16(&b_c).detach().requires_grad_();
        let gr_ref = ref_up2x(&xr, &wr, Some(&br)).backward_with(&quant_f16(&go_c)).unwrap();

        let xg = x_c.to_device(dev_tc).unwrap().detach().requires_grad_();
        let wg = w_c.to_device(dev_tc).unwrap().detach().requires_grad_();
        let bg = b_c.to_device(dev_tc).unwrap().detach().requires_grad_();
        let loss_scale = 65536.0f32;
        let scaled_go =
            go_c.mul_scalar(loss_scale).unwrap().to_device(dev_tc).unwrap().to_dtype(DType::F16).unwrap();

        let y_amp = with_autocast(true, || xg.conv2d_up2x(&wg, Some(&bg))).unwrap();
        assert_eq!(y_amp.dtype(), DType::F16);
        let g_amp = y_amp.backward_with(&scaled_go).unwrap();
        assert_eq!(g_amp.get(&wg).unwrap().dtype(), DType::F32, "AMP master weight grad must be F32");
        assert_eq!(g_amp.get(&bg).unwrap().dtype(), DType::F32, "AMP master bias grad must be F32");
        for (name, got, want) in [
            ("dx", g_amp.get(&xg).unwrap(), gr_ref.get(&xr).unwrap()),
            ("dw", g_amp.get(&wg).unwrap(), gr_ref.get(&wr).unwrap()),
            ("db", g_amp.get(&bg).unwrap(), gr_ref.get(&br).unwrap()),
        ] {
            let unscaled = got.to_dtype(DType::F32).unwrap().mul_scalar(1.0 / loss_scale).unwrap();
            assert_close(&unscaled, want, 4e-2, 4e-2, &format!("up2x AMP GradScaler(65536) {name}"));
        }
    }

    // 3. ForwardPlans 100% replay verification (bit-exact vs direct).
    {
        let dt = if has_f16 { DType::F16 } else { DType::F32 };
        let w = Tensor::randn([16, 16, 3, 3], 0.0, 0.25, &mut rng)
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
            let x = Tensor::randn([1, 16, 8, 8], 0.0, 0.4, &mut rng)
                .to_device(dev_tc)
                .unwrap()
                .to_dtype(dt)
                .unwrap();
            let direct = x.conv2d_up2x(&w, Some(&b)).unwrap();
            let planned = plans
                .run(&[1], &x, &ext, |inp| Ok::<_, CoreError>(vec![inp.conv2d_up2x(&w, Some(&b))?]))
                .unwrap();
            assert_eq!(f32_bits(&planned[0]), f32_bits(&direct), "up2x ForwardPlans step {step} bit-exact");
        }
        assert!(
            plans.replays() >= 2 && plans.refusal().is_none(),
            "up2x ForwardPlans expected replays >= 2 (replays={}, refusal={:?})",
            plans.replays(),
            plans.refusal()
        );
    }

    // 4. Tape VRAM reduction check: conv2d_up2x saves coarse [B, C, H, W] instead of 4x upsampled [B, C, 2H, 2W].
    {
        let (b, ci, co, h, w_dim) = (2usize, 64usize, 64usize, 64usize, 64usize);
        let x =
            Tensor::randn([b, ci, h, w_dim], 0.0, 0.3, &mut rng).to_device(dev_tc).unwrap().requires_grad_();
        let w = Tensor::randn([co, ci, 3, 3], 0.0, 0.2, &mut rng).to_device(dev_tc).unwrap().requires_grad_();
        let _ = ctx_tc.sync();
        let base_live = ctx_tc.vram_stats().live_bytes;

        let y_ref = ref_up2x(&x, &w, None);
        let _ = ctx_tc.sync();
        let ref_delta = ctx_tc.vram_stats().live_bytes.saturating_sub(base_live);
        drop(y_ref);
        let _ = ctx_tc.sync();

        let y_up2x = x.conv2d_up2x(&w, None).unwrap();
        let _ = ctx_tc.sync();
        let up2x_delta = ctx_tc.vram_stats().live_bytes.saturating_sub(base_live);
        drop(y_up2x);

        let upsampled_bytes = (b * ci * (h * 2) * (w_dim * 2) * 4) as u64;
        assert!(
            ref_delta >= up2x_delta + upsampled_bytes / 2,
            "expected conv2d_up2x tape VRAM ({up2x_delta} B) to avoid saving 4x upsampled tensor ({upsampled_bytes} B) vs ref ({ref_delta} B)"
        );
    }

    // 5. ModifiedInPlace version check.
    {
        let x = Tensor::randn([1, 4, 4, 4], 0.0, 0.3, &mut rng).to_device(dev_tc).unwrap().requires_grad_();
        let w = Tensor::randn([4, 4, 3, 3], 0.0, 0.2, &mut rng).to_device(dev_tc).unwrap().requires_grad_();
        let y = x.conv2d_up2x(&w, None).unwrap();
        {
            let _ng = no_grad();
            x.copy_from(&x.add_scalar(1.0).unwrap()).unwrap();
        }
        assert!(
            matches!(y.sum_all().unwrap().backward(), Err(CoreError::ModifiedInPlace { .. })),
            "expected ModifiedInPlace after mutating saved x"
        );
    }

    // 6. NaN propagation (F32, F16 non-TC, F16 TC).
    {
        let mut xv = Tensor::randn([1, 8, 4, 4], 0.0, 0.3, &mut rng).to_vec::<f32>().unwrap();
        xv[0] = f32::NAN;
        let x_c = Tensor::from_vec(xv, [1, 8, 4, 4]).unwrap().requires_grad_();
        let w_c = Tensor::randn([8, 8, 3, 3], 0.0, 0.2, &mut rng).requires_grad_();
        let y_ref = ref_up2x(&x_c, &w_c, None);
        let mut targets = vec![("F32", dev_tc, DType::F32, 1e-3f32)];
        if has_f16 {
            targets.push(("F16 non-TC", dev_notc, DType::F16, 4e-2));
        }
        if has_tc {
            targets.push(("F16 TC", dev_tc, DType::F16, 4e-2));
        }
        for (name, dev, dt, tol) in targets {
            let xg = x_c.detach().to_device(dev).unwrap().to_dtype(dt).unwrap();
            let wg = w_c.detach().to_device(dev).unwrap().to_dtype(dt).unwrap();
            let yg = xg.conv2d_up2x(&wg, None).unwrap();
            assert_nan_pattern_matches(&yg, &y_ref, tol, tol, &format!("up2x NaN {name}"));
        }
    }

    // 7. Zero-dim zero-fill under poison_uninit(true) (exclusive write lock).
    drop(_lk);
    let _wlk = TEST_LOCK.write().unwrap();
    let _poison = PoisonGuard::on();
    for &dt in if has_f16 { &[DType::F32, DType::F16][..] } else { &[DType::F32][..] } {
        // C_in = 0 without bias -> exact zeros; with bias -> exact broadcast bias.
        let x0 = zeros_on([1, 0, 3, 3], dt, dev_tc).requires_grad_();
        let w0 = zeros_on([4, 0, 3, 3], dt, dev_tc).requires_grad_();
        let b0 = Tensor::from_slice(&[1.5f32, -2.0, 0.25, 3.0], [4])
            .unwrap()
            .to_device(dev_tc)
            .unwrap()
            .to_dtype(dt)
            .unwrap()
            .requires_grad_();
        let y_nb = x0.conv2d_up2x(&w0, None).unwrap();
        assert_eq!(y_nb.dims(), &[1, 4, 6, 6]);
        assert!(f32s(&y_nb).iter().all(|&v| v == 0.0), "up2x C_in=0 nobias {dt} must be all zero");
        let y_wb = x0.conv2d_up2x(&w0, Some(&b0)).unwrap();
        let y_wb_v = f32s(&y_wb);
        for (c, &bv) in [1.5f32, -2.0, 0.25, 3.0].iter().enumerate() {
            assert!(y_wb_v[c * 36..(c + 1) * 36].iter().all(|&v| (v - bv).abs() < 1e-3));
        }

        // B = 0, C_out = 0, H = 0 -> zero outputs and exact zero weight grad.
        let xb0 = zeros_on([0, 4, 3, 3], dt, dev_tc).requires_grad_();
        let wb = Tensor::randn([4, 4, 3, 3], 0.0, 0.2, &mut rng)
            .to_device(dev_tc)
            .unwrap()
            .to_dtype(dt)
            .unwrap()
            .requires_grad_();
        let yb0 = xb0.conv2d_up2x(&wb, None).unwrap();
        assert_eq!(yb0.dims(), &[0, 4, 6, 6]);
        let gb0 = yb0.backward_with(&zeros_on([0, 4, 6, 6], dt, dev_tc)).unwrap();
        assert!(f32s(gb0.get(&wb).unwrap()).iter().all(|&v| v == 0.0), "up2x B=0 dw {dt} must be zero");

        let x_h0 = zeros_on([1, 4, 0, 3], dt, dev_tc).requires_grad_();
        let y_h0 = x_h0.conv2d_up2x(&wb, None).unwrap();
        assert_eq!(y_h0.dims(), &[1, 4, 0, 6]);
        let g_h0 = y_h0.backward_with(&zeros_on([1, 4, 0, 6], dt, dev_tc)).unwrap();
        assert!(f32s(g_h0.get(&wb).unwrap()).iter().all(|&v| v == 0.0), "up2x H=0 dw {dt} must be zero");

        let x_co = Tensor::randn([1, 4, 2, 2], 0.0, 0.3, &mut rng)
            .to_device(dev_tc)
            .unwrap()
            .to_dtype(dt)
            .unwrap()
            .requires_grad_();
        let w_co0 = zeros_on([0, 4, 3, 3], dt, dev_tc).requires_grad_();
        let y_co0 = x_co.conv2d_up2x(&w_co0, None).unwrap();
        assert_eq!(y_co0.dims(), &[1, 0, 4, 4]);
        let g_co0 = y_co0.backward_with(&zeros_on([1, 0, 4, 4], dt, dev_tc)).unwrap();
        assert!(
            f32s(g_co0.get(&x_co).unwrap()).iter().all(|&v| v == 0.0),
            "up2x C_out=0 dx {dt} must be zero"
        );
    }
}
