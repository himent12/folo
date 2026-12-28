//! GPU parity (F32, F16 non-TC, F16 TC, `!shader_f16`), split-K, strided channel-slice,
//! finite-difference grad check, `GradScaler(65536)` AMP, `ForwardPlans` 100% replay,
//! tape VRAM reduction, `ModifiedInPlace`, NaN, and zero-dim (`poison_uninit(true)`) tests
//! for algebraically exact 4-quadrant `Tensor::conv2d_up2x`.

use folo_core::rng::Rng;
use folo_core::{DType, Tensor, with_no_grad};

use super::{
    ConvFixture, ConvInput, ConvPass, PoisonGuard, TEST_LOCK, TcDevs, assert_all_zero,
    assert_modified_in_place, assert_plan_replays, check_conv, check_conv_amp_scaler, check_conv_nan,
    check_conv_nof16, check_dx, check_grad, dev_randn, f32s, float_dtypes, gpu_finite_diff_check, leaf,
    measure_vram_delta, op_names, private_no_f16_dev, trace_ops, zeros_on,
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
    let cases = [
        ([1, 4, 8, 1, 1], [true, false, false], "1x1 corners"),
        ([2, 6, 5, 2, 2], [false, false, false], "2x2 nobias odd ch"),
        ([2, 8, 12, 3, 5], [true, false, false], "3x5 odd spatial"),
        ([1, 16, 16, 4, 4], [true, true, false], "4x4 strided channel-slice"),
        ([2, 16, 24, 16, 16], [true, false, false], "16x16 unet stage"),
        ([1, 256, 64, 8, 8], [true, false, true], "8x8 split-K large K"),
    ];
    for &([b, ci, co, h, w_dim], [has_bias, strided_slice, expect_split], label) in &cases {
        let raw_ci = if strided_slice { ci + 6 } else { ci };
        let case = ConvFixture {
            inputs: vec![ConvInput::channels(
                Tensor::randn([b, raw_ci, h, w_dim], 0.0, 0.35, &mut rng),
                strided_slice,
                3,
                ci,
            )],
            weight: Tensor::randn([co, ci, 3, 3], 0.0, 0.25, &mut rng),
            bias: has_bias.then(|| Tensor::randn([co], 0.0, 0.2, &mut rng)),
            upstream: Tensor::randn([b, co, h * 2, w_dim * 2], 0.0, 0.3, &mut rng),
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
                let names = op_names(&ops);
                if dt == DType::F32 {
                    let req = ["conv2d_up2x_pack", "conv2d_up2x_dx_pack", "conv2d_up2x_dw_fold"];
                    assert!(
                        req.iter().all(|w| names.contains(w))
                            && names.iter().all(|n| !n.starts_with("upsample"))
                    );
                } else if is_tc {
                    assert!(names.contains(&"coop_gemm"));
                }
                assert!(!expect_split || names.contains(&"conv_up2x_split_finish"));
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
                let lbl = format!("up2x !f16 {label}");
                check_conv_nof16(
                    &case,
                    dev_nof16,
                    &yr,
                    &gr,
                    &r,
                    fused,
                    |v, gg| check_grad(gg, &gr, &v.w, &r.w, 2e-3, 2e-3, &format!("{lbl} dw")),
                    &lbl,
                );
            }
        }
    }
    tc.assert_all_registered(&ctx_nof16);
}

#[test]
fn conv2d_up2x_grad_check_amp_plan_edges_and_vram() {
    let _poison; // Drop the private devices before releasing the later write lock.
    let _lk = TEST_LOCK.read().unwrap();
    let Some(tc) = TcDevs::new() else { return };
    let (dev, mut rng) = (tc.dev_tc, Rng::seed(5102));

    // 1. Finite-difference gradient check on GPU F32 (< 1e-3).
    let (x, w, b, coeff) = (
        dev_randn([1, 3, 2, 3], 0.5, dev, DType::F32, &mut rng),
        dev_randn([4, 3, 3, 3], 0.4, dev, DType::F32, &mut rng),
        dev_randn([4], 0.3, dev, DType::F32, &mut rng),
        dev_randn([1, 4, 4, 6], 0.5, dev, DType::F32, &mut rng),
    );
    let fd = |xs: &[Tensor]| xs[0].conv2d_up2x(&xs[1], Some(&xs[2])).unwrap().mul(&coeff).unwrap();
    gpu_finite_diff_check(&[x, w, b], fd, 1e-3, "up2x grad_check");

    // 2. GradScaler(65536) AMP test.
    if tc.has_f16() {
        let xs = [Tensor::randn([2, 16, 8, 8], 0.0, 0.35, &mut rng)];
        let (wc, bc, goc) = (
            Tensor::randn([16, 16, 3, 3], 0.0, 0.2, &mut rng),
            Tensor::randn([16], 0.0, 0.15, &mut rng),
            Tensor::randn([2, 16, 16, 16], 0.0, 0.02, &mut rng),
        );
        check_conv_amp_scaler(
            &tc,
            &xs,
            &wc,
            &bc,
            &goc,
            |x, w, b| ref_up2x(x[0], w, Some(b)),
            |x, w, b| x[0].conv2d_up2x(w, Some(b)).unwrap(),
            "up2x AMP",
        );
    }

    // 3. ForwardPlans 100% replay verification.
    let dt = if tc.has_f16() { DType::F16 } else { DType::F32 };
    let (wp, bp) =
        (dev_randn([16, 16, 3, 3], 0.25, dev, dt, &mut rng), dev_randn([16], 0.2, dev, dt, &mut rng));
    assert_plan_replays(
        1,
        &[wp.clone(), bp.clone()],
        || dev_randn([1, 16, 8, 8], 0.4, dev, dt, &mut rng),
        |i| i.conv2d_up2x(&wp, Some(&bp)),
        "up2x ForwardPlans",
    );

    // 4. Tape VRAM reduction check.
    let (xv, wv) = (
        dev_randn([2, 64, 64, 64], 0.3, dev, DType::F32, &mut rng).requires_grad_(),
        dev_randn([64, 64, 3, 3], 0.2, dev, DType::F32, &mut rng).requires_grad_(),
    );
    let ref_delta = measure_vram_delta(&tc.ctx_tc, || ref_up2x(&xv, &wv, None));
    let up2x_delta = measure_vram_delta(&tc.ctx_tc, || xv.conv2d_up2x(&wv, None).unwrap());
    assert!(ref_delta >= up2x_delta + (2 * 64 * 128 * 128 * 4u64) / 2);

    // 5. ModifiedInPlace version check.
    let (xm, wm) = (
        dev_randn([1, 4, 4, 4], 0.3, dev, DType::F32, &mut rng).requires_grad_(),
        dev_randn([4, 4, 3, 3], 0.2, dev, DType::F32, &mut rng).requires_grad_(),
    );
    assert_modified_in_place(&xm, &xm.conv2d_up2x(&wm, None).unwrap().sum_all().unwrap());

    // 6. NaN propagation (F32, F16 non-TC, F16 TC).
    let mut xv = Tensor::randn([1, 8, 4, 4], 0.0, 0.3, &mut rng).to_vec::<f32>().unwrap();
    xv[0] = f32::NAN;
    let (xn, wn) =
        (Tensor::from_vec(xv, [1, 8, 4, 4]).unwrap(), Tensor::randn([8, 8, 3, 3], 0.0, 0.2, &mut rng));
    check_conv_nan(
        &tc,
        &[xn],
        &wn,
        |xs, w| ref_up2x(&xs[0], w, None),
        |xs, w| xs[0].conv2d_up2x(w, None).unwrap(),
        "up2x NaN",
    );

    // 7. Zero-dim zero-fill under poison_uninit(true).
    drop(_lk);
    _poison = PoisonGuard::enable();
    for &dt in float_dtypes(tc.has_f16()) {
        let (x0, w0) = (
            zeros_on([1, 0, 3, 3], dt, dev).requires_grad_(),
            zeros_on([4, 0, 3, 3], dt, dev).requires_grad_(),
        );
        let b0 = leaf(&Tensor::from_slice(&[1.5f32, -2.0, 0.25, 3.0], [4]).unwrap(), dev, dt);
        let y_nb = x0.conv2d_up2x(&w0, None).unwrap();
        assert_eq!(y_nb.dims(), &[1, 4, 6, 6]);
        assert_all_zero(&y_nb, "up2x C_in=0 nobias");
        let y_wb = f32s(&x0.conv2d_up2x(&w0, Some(&b0)).unwrap());
        for (c, &bv) in [1.5f32, -2.0, 0.25, 3.0].iter().enumerate() {
            assert!(y_wb[c * 36..(c + 1) * 36].iter().all(|&v| (v - bv).abs() < 1e-3));
        }
        let wb = dev_randn([4, 4, 3, 3], 0.2, dev, dt, &mut rng).requires_grad_();
        for (in_sh, out_sh) in [([0, 4, 3, 3], [0, 4, 6, 6]), ([1, 4, 0, 3], [1, 4, 0, 6])] {
            let y = zeros_on(in_sh, dt, dev).requires_grad_().conv2d_up2x(&wb, None).unwrap();
            assert_eq!(y.dims(), &out_sh);
            assert_all_zero(
                y.backward_with(&zeros_on(out_sh, dt, dev)).unwrap().get(&wb).unwrap(),
                "up2x zero-dim dw",
            );
        }
        let x_co = dev_randn([1, 4, 2, 2], 0.3, dev, dt, &mut rng).requires_grad_();
        let y_co0 = x_co.conv2d_up2x(&zeros_on([0, 4, 3, 3], dt, dev).requires_grad_(), None).unwrap();
        assert_eq!(y_co0.dims(), &[1, 0, 4, 4]);
        assert_all_zero(
            y_co0.backward_with(&zeros_on([1, 0, 4, 4], dt, dev)).unwrap().get(&x_co).unwrap(),
            "up2x co=0 dx",
        );
    }
}
