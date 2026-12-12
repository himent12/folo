//! GPU parity (F32, F16 non-TC, F16 TC, `!shader_f16`), split-K, strided channel-slice,
//! finite-difference grad check, `GradScaler(65536)` AMP, `ForwardPlans` 100% replay,
//! tape VRAM reduction, `ModifiedInPlace`, NaN, and zero-dim (`poison_uninit(true)`) tests
//! for algebraically exact 4-quadrant `Tensor::conv2d_up2x`.

use folo_core::rng::Rng;
use folo_core::{DType, Error as CoreError, Tensor, no_grad, with_autocast};

use super::{
    PoisonGuard, TEST_LOCK, TcDevs, assert_close, assert_nan_pattern_matches, assert_plan_replays,
    assert_registered, f32s, gpu_finite_diff_check, leaf, leaf_opt, private_no_f16_dev, quant_f16, to_dev,
    trace_ops, zeros_on,
};

fn ref_up2x(x: &Tensor, w: &Tensor, bias: Option<&Tensor>) -> Tensor {
    x.upsample_nearest2d(2).unwrap().conv2d(w, bias, 1, 1, 1, 1).unwrap()
}

#[test]
fn conv2d_up2x_parity_f32_f16_tc_nontc_and_no_f16() {
    let _lk = TEST_LOCK.read().unwrap();
    let Some(tc) = TcDevs::new() else { return };
    let Some((dev_nof16, ctx_nof16)) = private_no_f16_dev() else { return };
    let mut rng = Rng::seed(5101);

    // (b, ci, co, h, w, has_bias, strided_slice, expect_split, label)
    let cases = [
        (1, 4, 8, 1, 1, true, false, false, "1x1 corners"),
        (2, 6, 5, 2, 2, false, false, false, "2x2 nobias odd ch"),
        (2, 8, 12, 3, 5, true, false, false, "3x5 odd spatial"),
        (1, 16, 16, 4, 4, true, true, false, "4x4 strided channel-slice"),
        (2, 16, 24, 16, 16, true, false, false, "16x16 unet stage"),
        (1, 256, 64, 8, 8, true, false, true, "8x8 split-K large K"),
    ];

    for &(b, ci, co, h, w_dim, has_bias, strided_slice, expect_split, label) in &cases {
        let raw_ci = if strided_slice { ci + 6 } else { ci };
        let x_raw = Tensor::randn([b, raw_ci, h, w_dim], 0.0, 0.35, &mut rng);
        let x_cpu = if strided_slice { x_raw.narrow(1, 3, ci).unwrap() } else { x_raw.clone() };
        let w_cpu = Tensor::randn([co, ci, 3, 3], 0.0, 0.25, &mut rng);
        let b_cpu = has_bias.then(|| Tensor::randn([co], 0.0, 0.2, &mut rng));
        let go_cpu = Tensor::randn([b, co, h * 2, w_dim * 2], 0.0, 0.3, &mut rng);

        let (xr, wr, br) = (
            x_cpu.detach().requires_grad_(),
            w_cpu.detach().requires_grad_(),
            b_cpu.as_ref().map(|t| t.detach().requires_grad_()),
        );
        let y_ref = ref_up2x(&xr, &wr, br.as_ref());
        let gr_ref = y_ref.backward_with(&go_cpu).unwrap();

        let mk_x = |dev, dt| {
            let r = to_dev(&x_raw, dev, dt);
            if strided_slice {
                r.narrow(1, 3, ci).unwrap().requires_grad_()
            } else {
                r.detach().requires_grad_()
            }
        };

        // 1. GPU F32
        let (xg, wg, bg, gog) = (
            mk_x(tc.dev_tc, DType::F32),
            leaf(&w_cpu, tc.dev_tc, DType::F32),
            leaf_opt(b_cpu.as_ref(), tc.dev_tc, DType::F32),
            to_dev(&go_cpu, tc.dev_tc, DType::F32),
        );
        {
            let _ng = no_grad();
            let _ = xg.conv2d_up2x(&wg, bg.as_ref()).unwrap();
        }
        let ((yg, gg), ops) = trace_ops(&tc.ctx_tc, || {
            let y = xg.conv2d_up2x(&wg, bg.as_ref()).unwrap();
            let g = y.backward_with(&gog).unwrap();
            (y, g)
        });
        assert!(ops.iter().any(|o| o.name == "conv2d_up2x_pack"));
        assert!(
            ops.iter().any(|o| o.name == "conv2d_up2x_dx_pack")
                && ops.iter().any(|o| o.name == "conv2d_up2x_dw_fold")
        );
        assert!(ops.iter().all(|o| !o.name.starts_with("upsample")));
        if expect_split {
            assert!(ops.iter().any(|o| o.name == "conv_up2x_split_finish"));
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
        if tc.has_f16() {
            let (xr16, wr16, br16) = (
                quant_f16(&x_cpu).detach().requires_grad_(),
                quant_f16(&w_cpu).detach().requires_grad_(),
                b_cpu.as_ref().map(|t| quant_f16(t).detach().requires_grad_()),
            );
            let y_ref16 = ref_up2x(&xr16, &wr16, br16.as_ref());
            let gr_ref16 = y_ref16.backward_with(&quant_f16(&go_cpu)).unwrap();
            for (mname, dev, ctx, is_tc) in tc.f16_modes() {
                let (x16, w16, b16, go16) = (
                    mk_x(dev, DType::F16),
                    leaf(&w_cpu, dev, DType::F16),
                    leaf_opt(b_cpu.as_ref(), dev, DType::F16),
                    to_dev(&go_cpu, dev, DType::F16),
                );
                {
                    let _ng = no_grad();
                    let _ = x16.conv2d_up2x(&w16, b16.as_ref()).unwrap();
                }
                let ((y16, g16), ops16) = trace_ops(ctx, || {
                    let y = x16.conv2d_up2x(&w16, b16.as_ref()).unwrap();
                    let g = y.backward_with(&go16).unwrap();
                    (y, g)
                });
                assert_eq!(y16.dtype(), DType::F16);
                if is_tc {
                    assert!(ops16.iter().any(|o| o.name == "coop_gemm"));
                }
                if expect_split {
                    assert!(ops16.iter().any(|o| o.name == "conv_up2x_split_finish"));
                }
                assert_close(&y16, &y_ref16, 3e-2, 3e-2, &format!("up2x {mname} fwd {label}"));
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

        // 3. `!shader_f16` fallback device
        if !expect_split {
            let (x_nf, w_nf, b_nf, go_nf) = (
                leaf(&x_cpu, dev_nof16, DType::F32),
                leaf(&w_cpu, dev_nof16, DType::F32),
                leaf_opt(b_cpu.as_ref(), dev_nof16, DType::F32),
                to_dev(&go_cpu, dev_nof16, DType::F32),
            );
            let y_nf = with_autocast(true, || x_nf.conv2d_up2x(&w_nf, b_nf.as_ref())).unwrap();
            assert_eq!(y_nf.dtype(), DType::F32);
            let g_nf = y_nf.backward_with(&go_nf).unwrap();
            assert_close(&y_nf, &y_ref, 5e-4, 5e-4, &format!("up2x !f16 fwd {label}"));
            assert_close(
                g_nf.get(&x_nf).unwrap(),
                gr_ref.get(&xr).unwrap(),
                1e-3,
                1e-3,
                &format!("up2x !f16 dx {label}"),
            );
            assert_close(
                g_nf.get(&w_nf).unwrap(),
                gr_ref.get(&wr).unwrap(),
                2e-3,
                2e-3,
                &format!("up2x !f16 dw {label}"),
            );
        }
    }

    for (tag, ctx) in [("TC", &tc.ctx_tc), ("non-TC", &tc.ctx_notc), ("!f16", &ctx_nof16)] {
        assert_registered(ctx, tag);
    }
}

#[test]
fn conv2d_up2x_grad_check_amp_plan_edges_and_vram() {
    let _lk = TEST_LOCK.read().unwrap();
    let Some(tc) = TcDevs::new() else { return };
    let mut rng = Rng::seed(5102);

    // 1. Finite-difference gradient check on GPU F32 (< 1e-3).
    {
        let x = Tensor::randn([1, 3, 2, 3], 0.0, 0.5, &mut rng).to_device(tc.dev_tc).unwrap();
        let w = Tensor::randn([4, 3, 3, 3], 0.0, 0.4, &mut rng).to_device(tc.dev_tc).unwrap();
        let b = Tensor::randn([4], 0.0, 0.3, &mut rng).to_device(tc.dev_tc).unwrap();
        let coeff = Tensor::randn([1, 4, 4, 6], 0.0, 0.5, &mut rng).to_device(tc.dev_tc).unwrap();
        gpu_finite_diff_check(
            &[x, w, b],
            |xs| xs[0].conv2d_up2x(&xs[1], Some(&xs[2])).unwrap().mul(&coeff).unwrap(),
            1e-3,
            "up2x grad_check",
        );
    }

    // 2. GradScaler(65536) AMP test.
    if tc.has_f16() {
        let (x_c, w_c, b_c, go_c) = (
            Tensor::randn([2, 16, 8, 8], 0.0, 0.35, &mut rng),
            Tensor::randn([16, 16, 3, 3], 0.0, 0.2, &mut rng),
            Tensor::randn([16], 0.0, 0.15, &mut rng),
            Tensor::randn([2, 16, 16, 16], 0.0, 0.02, &mut rng),
        );
        let (xr, wr, br) = (
            quant_f16(&x_c).detach().requires_grad_(),
            quant_f16(&w_c).detach().requires_grad_(),
            quant_f16(&b_c).detach().requires_grad_(),
        );
        let gr_ref = ref_up2x(&xr, &wr, Some(&br)).backward_with(&quant_f16(&go_c)).unwrap();
        let (xg, wg, bg) = (
            leaf(&x_c, tc.dev_tc, DType::F32),
            leaf(&w_c, tc.dev_tc, DType::F32),
            leaf(&b_c, tc.dev_tc, DType::F32),
        );
        let loss_scale = 65536.0f32;
        let scaled_go = to_dev(&go_c.mul_scalar(loss_scale).unwrap(), tc.dev_tc, DType::F16);
        let y_amp = with_autocast(true, || xg.conv2d_up2x(&wg, Some(&bg))).unwrap();
        assert_eq!(y_amp.dtype(), DType::F16);
        let g_amp = y_amp.backward_with(&scaled_go).unwrap();
        assert_eq!(
            (g_amp.get(&wg).unwrap().dtype(), g_amp.get(&bg).unwrap().dtype()),
            (DType::F32, DType::F32)
        );
        for (name, got, want) in [
            ("dx", g_amp.get(&xg).unwrap(), gr_ref.get(&xr).unwrap()),
            ("dw", g_amp.get(&wg).unwrap(), gr_ref.get(&wr).unwrap()),
            ("db", g_amp.get(&bg).unwrap(), gr_ref.get(&br).unwrap()),
        ] {
            assert_close(
                &got.to_dtype(DType::F32).unwrap().mul_scalar(1.0 / loss_scale).unwrap(),
                want,
                4e-2,
                4e-2,
                &format!("up2x AMP {name}"),
            );
        }
    }

    // 3. ForwardPlans 100% replay verification.
    {
        let dt = if tc.has_f16() { DType::F16 } else { DType::F32 };
        let w = to_dev(&Tensor::randn([16, 16, 3, 3], 0.0, 0.25, &mut rng), tc.dev_tc, dt);
        let b = to_dev(&Tensor::randn([16], 0.0, 0.2, &mut rng), tc.dev_tc, dt);
        assert_plan_replays(
            1,
            &[w.clone(), b.clone()],
            || to_dev(&Tensor::randn([1, 16, 8, 8], 0.0, 0.4, &mut rng), tc.dev_tc, dt),
            |inp| inp.conv2d_up2x(&w, Some(&b)),
            "up2x ForwardPlans",
        );
    }

    // 4. Tape VRAM reduction check.
    {
        let x =
            Tensor::randn([2, 64, 64, 64], 0.0, 0.3, &mut rng).to_device(tc.dev_tc).unwrap().requires_grad_();
        let w =
            Tensor::randn([64, 64, 3, 3], 0.0, 0.2, &mut rng).to_device(tc.dev_tc).unwrap().requires_grad_();
        let _ = tc.ctx_tc.sync();
        let base = tc.ctx_tc.vram_stats().live_bytes;
        let y_ref = ref_up2x(&x, &w, None);
        let _ = tc.ctx_tc.sync();
        let ref_delta = tc.ctx_tc.vram_stats().live_bytes.saturating_sub(base);
        drop(y_ref);
        let _ = tc.ctx_tc.sync();
        let y_up2x = x.conv2d_up2x(&w, None).unwrap();
        let _ = tc.ctx_tc.sync();
        let up2x_delta = tc.ctx_tc.vram_stats().live_bytes.saturating_sub(base);
        drop(y_up2x);
        assert!(ref_delta >= up2x_delta + (2 * 64 * 128 * 128 * 4u64) / 2);
    }

    // 5. ModifiedInPlace version check.
    {
        let x =
            Tensor::randn([1, 4, 4, 4], 0.0, 0.3, &mut rng).to_device(tc.dev_tc).unwrap().requires_grad_();
        let w =
            Tensor::randn([4, 4, 3, 3], 0.0, 0.2, &mut rng).to_device(tc.dev_tc).unwrap().requires_grad_();
        let y = x.conv2d_up2x(&w, None).unwrap();
        {
            let _ng = no_grad();
            x.copy_from(&x.add_scalar(1.0).unwrap()).unwrap();
        }
        assert!(matches!(y.sum_all().unwrap().backward(), Err(CoreError::ModifiedInPlace { .. })));
    }

    // 6. NaN propagation (F32, F16 non-TC, F16 TC).
    {
        let mut xv = Tensor::randn([1, 8, 4, 4], 0.0, 0.3, &mut rng).to_vec::<f32>().unwrap();
        xv[0] = f32::NAN;
        let x_c = Tensor::from_vec(xv, [1, 8, 4, 4]).unwrap();
        let w_c = Tensor::randn([8, 8, 3, 3], 0.0, 0.2, &mut rng);
        let y_ref = ref_up2x(&x_c, &w_c, None);
        for (name, dev, dt, _, tol) in tc.parity_targets(1e-3, 4e-2) {
            let yg = to_dev(&x_c, dev, dt).conv2d_up2x(&to_dev(&w_c, dev, dt), None).unwrap();
            assert_nan_pattern_matches(&yg, &y_ref, tol, tol, &format!("up2x NaN {name}"));
        }
    }

    // 7. Zero-dim zero-fill under poison_uninit(true).
    drop(_lk);
    let _poison = PoisonGuard::enable();
    for &dt in if tc.has_f16() { &[DType::F32, DType::F16][..] } else { &[DType::F32][..] } {
        let (x0, w0) = (
            zeros_on([1, 0, 3, 3], dt, tc.dev_tc).requires_grad_(),
            zeros_on([4, 0, 3, 3], dt, tc.dev_tc).requires_grad_(),
        );
        let b0 = leaf(&Tensor::from_slice(&[1.5f32, -2.0, 0.25, 3.0], [4]).unwrap(), tc.dev_tc, dt);
        let y_nb = x0.conv2d_up2x(&w0, None).unwrap();
        assert_eq!(y_nb.dims(), &[1, 4, 6, 6]);
        assert!(f32s(&y_nb).iter().all(|&v| v == 0.0));
        let y_wb_v = f32s(&x0.conv2d_up2x(&w0, Some(&b0)).unwrap());
        for (c, &bv) in [1.5f32, -2.0, 0.25, 3.0].iter().enumerate() {
            assert!(y_wb_v[c * 36..(c + 1) * 36].iter().all(|&v| (v - bv).abs() < 1e-3));
        }

        let wb = leaf(&Tensor::randn([4, 4, 3, 3], 0.0, 0.2, &mut rng), tc.dev_tc, dt);
        for (in_sh, out_sh) in [([0, 4, 3, 3], [0, 4, 6, 6]), ([1, 4, 0, 3], [1, 4, 0, 6])] {
            let y = zeros_on(in_sh, dt, tc.dev_tc).requires_grad_().conv2d_up2x(&wb, None).unwrap();
            assert_eq!(y.dims(), &out_sh);
            let g = y.backward_with(&zeros_on(out_sh, dt, tc.dev_tc)).unwrap();
            assert!(f32s(g.get(&wb).unwrap()).iter().all(|&v| v == 0.0));
        }
        let x_co = leaf(&Tensor::randn([1, 4, 2, 2], 0.0, 0.3, &mut rng), tc.dev_tc, dt);
        let y_co0 = x_co.conv2d_up2x(&zeros_on([0, 4, 3, 3], dt, tc.dev_tc).requires_grad_(), None).unwrap();
        assert_eq!(y_co0.dims(), &[1, 0, 4, 4]);
        assert!(
            f32s(y_co0.backward_with(&zeros_on([1, 0, 4, 4], dt, tc.dev_tc)).unwrap().get(&x_co).unwrap())
                .iter()
                .all(|&v| v == 0.0)
        );
    }
}
