//! GPU parity (F32, F16 non-TC, F16 TC, `!shader_f16`), split-K, strided channel-slice,
//! finite-difference grad check, `GradScaler(65536)` AMP, `ForwardPlans` 100% replay,
//! tape VRAM reduction, `ModifiedInPlace`, NaN, and zero-dim (`poison_uninit(true)`) tests
//! for algebraically exact 4-quadrant `Tensor::conv2d_up2x`.

use folo_core::rng::Rng;
use folo_core::{DType, Error as CoreError, Tensor, no_grad, with_autocast, with_no_grad};

use super::{
    ConvFixture, ConvInput, ConvPass, PoisonGuard, TEST_LOCK, TcDevs, assert_close,
    assert_nan_pattern_matches, assert_plan_replays, assert_registered, check_conv, check_dx, check_grad,
    f32s, gpu_finite_diff_check, leaf, private_no_f16_dev, quant_f16, to_dev, trace_ops, zeros_on,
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
        let w_cpu = Tensor::randn([co, ci, 3, 3], 0.0, 0.25, &mut rng);
        let b_cpu = has_bias.then(|| Tensor::randn([co], 0.0, 0.2, &mut rng));
        let go_cpu = Tensor::randn([b, co, h * 2, w_dim * 2], 0.0, 0.3, &mut rng);

        let case = ConvFixture {
            inputs: vec![ConvInput::channels(x_raw, strided_slice, 3, ci)],
            weight: w_cpu,
            bias: b_cpu,
            upstream: go_cpu,
        };
        let fused = |v: &ConvPass| v.xs[0].conv2d_up2x(&v.w, v.b.as_ref()).unwrap();
        for (dt, modes) in tc.conv_modes() {
            let r = case.reference(dt);
            let yr = ref_up2x(&r.xs[0], &r.w, r.b.as_ref());
            let gr = yr.backward_with(&r.go).unwrap();
            for (mode, dev, ctx, is_tc) in modes {
                let v = case.upload(dev, dt, false);
                with_no_grad(|| fused(&v));
                let ((y, gg), ops) = trace_ops(ctx, || {
                    let y = fused(&v);
                    let gg = y.backward_with(&v.go).unwrap();
                    (y, gg)
                });
                assert_eq!(y.dtype(), dt);
                let names: Vec<_> = ops.iter().map(|o| o.name).collect();
                if dt == DType::F32 {
                    for want in ["conv2d_up2x_pack", "conv2d_up2x_dx_pack", "conv2d_up2x_dw_fold"] {
                        assert!(names.contains(&want), "{label}: expected {want} in {names:?}");
                    }
                    assert!(names.iter().all(|n| !n.starts_with("upsample")));
                } else if is_tc {
                    assert!(names.contains(&"coop_gemm"));
                }
                if expect_split {
                    assert!(names.contains(&"conv_up2x_split_finish"));
                }
                let tag = format!("up2x {mode} {label}");
                check_conv(&v, &r, &y, &yr, &gg, &gr, &tag);
                check_dx(&gg, &gr, &v.xs[0], &r.xs[0], &format!("{tag} dx"));
                if dt == DType::F16
                    && let (Some(b), Some(br)) = (&v.b, &r.b)
                {
                    check_grad(&gg, &gr, b, br, 5e-2, 4e-2, &format!("{tag} db"));
                }
            }
            if dt == DType::F32 && !expect_split {
                let v = case.upload(dev_nof16, dt, true);
                let y = with_autocast(true, || fused(&v));
                assert_eq!(y.dtype(), dt);
                let gg = y.backward_with(&v.go).unwrap();
                assert_close(&y, &yr, 5e-4, 5e-4, &format!("up2x !f16 fwd {label}"));
                check_grad(&gg, &gr, &v.xs[0], &r.xs[0], 1e-3, 1e-3, &format!("up2x !f16 dx {label}"));
                check_grad(&gg, &gr, &v.w, &r.w, 2e-3, 2e-3, &format!("up2x !f16 dw {label}"));
            }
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
        let [xr, wr, br] = [&x_c, &w_c, &b_c].map(|t| quant_f16(t).detach().requires_grad_());
        let gr_ref = ref_up2x(&xr, &wr, Some(&br)).backward_with(&quant_f16(&go_c)).unwrap();
        let [xg, wg, bg] = [&x_c, &w_c, &b_c].map(|t| leaf(t, tc.dev_tc, DType::F32));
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
