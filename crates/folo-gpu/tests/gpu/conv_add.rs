//! GPU parity (F32, F16 non-TC, F16 TC, `!shader_f16`), split-K residual finish, 1x1 + 3x3 + grouped,
//! finite-difference grad check, `GradScaler(65536)` AMP, self-residual aliasing, detached operands,
//! `ForwardPlans` 100% replay, NaN, and zero-dim (`poison_uninit(true)`) tests for `Tensor::conv2d_add`.

use folo_core::rng::Rng;
use folo_core::{DType, Tensor, with_autocast, with_no_grad};

use super::{
    ConvFixture, ConvInput, ConvPass, PoisonGuard, TEST_LOCK, TcDevs, assert_all_zero, assert_plan_replays,
    check_conv, check_conv_amp_scaler, check_conv_nan, check_conv_nof16, check_dx, check_grad, close,
    conv_params, dev_randn, float_dtypes, gpu_finite_diff_check, leaf, op_names, private_no_f16_dev,
    quant_f16, rounded_leaf, to_dev, trace_ops, zeros_on,
};

fn ref_add(
    x: &Tensor,
    w: &Tensor,
    b: Option<&Tensor>,
    res: &Tensor,
    (s, p, g): (usize, usize, usize),
) -> Tensor {
    x.conv2d(w, b, s, p, 1, g).unwrap().add(res).unwrap()
}

#[test]
fn conv2d_add_parity_f32_f16_tc_nontc_and_no_f16() {
    let _lk = TEST_LOCK.read().unwrap();
    let Some(tc) = TcDevs::new() else { return };
    let Some((dev_nof16, ctx_nof16)) = private_no_f16_dev() else { return };
    let (has_5buf, mut rng) = (tc.ctx_tc.caps().max_storage_buffers >= 5, Rng::seed(5201));
    let cases = [
        ([2, 16, 16, 8, 8, 1, 1, 0, 1], [true, false, false], "1x1 even"),
        ([1, 8, 12, 5, 7, 1, 1, 0, 1], [false, true, false], "1x1 odd strided res"),
        ([2, 16, 16, 8, 8, 3, 1, 1, 1], [true, false, false], "3x3 s1p1 even"),
        ([1, 12, 10, 5, 7, 3, 1, 1, 1], [false, false, false], "3x3 s1p1 odd nobias"),
        ([2, 8, 16, 8, 8, 3, 2, 1, 1], [true, false, false], "3x3 s2p1"),
        ([1, 8, 12, 6, 6, 3, 1, 1, 2], [true, false, false], "3x3 grouped g=2"),
        ([1, 64, 32, 16, 16, 3, 1, 1, 1], [true, false, true], "3x3 split-K residual finish"),
    ];
    for &([b, ci, co, h, w_dim, k, s, p, g], [has_bias, strided_res, expect_split], label) in &cases {
        let (oh, ow) = ((h + 2 * p - k) / s + 1, (w_dim + 2 * p - k) / s + 1);
        let x_cpu = Tensor::randn([b, ci, h, w_dim], 0.0, 0.35, &mut rng);
        let w_cpu = Tensor::randn([co, ci / g, k, k], 0.0, 0.25, &mut rng);
        let b_cpu = has_bias.then(|| Tensor::randn([co], 0.0, 0.2, &mut rng));
        let res_raw = Tensor::randn([b, if strided_res { co + 4 } else { co }, oh, ow], 0.0, 0.4, &mut rng);
        let go_cpu = Tensor::randn([b, co, oh, ow], 0.0, 0.3, &mut rng);
        let cp = conv_params(s, p, 1, g);
        let case = ConvFixture {
            inputs: vec![ConvInput::dense(x_cpu), ConvInput::channels(res_raw, strided_res, 2, co)],
            weight: w_cpu,
            bias: b_cpu,
            upstream: go_cpu,
        };
        let fused = |v: &ConvPass| v.xs[0].conv2d_add(&v.w, v.b.as_ref(), &v.xs[1], &cp).unwrap();
        for (dt, modes) in tc.conv_modes() {
            let r = case.reference(dt);
            let yr = ref_add(&r.xs[0], &r.w, r.b.as_ref(), &r.xs[1], (s, p, g));
            let gr = yr.backward_with(&r.go).unwrap();
            for (mode, dev, ctx, is_tc) in modes {
                let v = case.upload(dev, dt, false);
                with_no_grad(|| fused(&v));
                let (y, ops) = trace_ops(ctx, || fused(&v));
                assert_eq!(y.dtype(), dt);
                if has_5buf {
                    let names = op_names(&ops);
                    let want = match (expect_split, is_tc) {
                        (true, _) => "conv_split_finish_res",
                        (false, true) => "coop_gemm_res",
                        _ => "gemm_res",
                    };
                    assert!(!names.contains(&"ew2") && !names.contains(&"binary") && names.contains(&want));
                }
                let (gg, tag) = (y.backward_with(&v.go).unwrap(), format!("add {mode} {label}"));
                check_conv(&v, &r, &y, &yr, &gg, &gr, &tag);
                check_dx(&gg, &gr, &v.xs[0], &r.xs[0], &format!("{tag} dx"));
                let tol = if dt == DType::F16 { 2e-3 } else { 1e-5 };
                check_grad(&gg, &gr, &v.xs[1], &r.xs[1], tol, tol, &format!("{tag} dres"));
            }
            if dt == DType::F32 && !expect_split {
                let lbl = format!("add !f16 {label}");
                check_conv_nof16(
                    &case,
                    dev_nof16,
                    &yr,
                    &gr,
                    &r,
                    fused,
                    |v, gg| check_grad(gg, &gr, &v.xs[1], &r.xs[1], 1e-5, 1e-5, &format!("{lbl} dres")),
                    &lbl,
                );
            }
        }
    }
    tc.assert_all_registered(&ctx_nof16);
}

#[test]
fn conv2d_add_grad_check_amp_plan_aliasing_and_edges() {
    let _poison; // Drop the private devices before releasing the later write lock.
    let _lk = TEST_LOCK.read().unwrap();
    let Some(tc) = TcDevs::new() else { return };
    let (dev, cp3, mut rng) = (tc.dev_tc, conv_params(1, 1, 1, 1), Rng::seed(5202));

    // 1. Finite-difference gradient check on GPU F32 (< 1e-3).
    let (x, w, b, r, coeff) = (
        dev_randn([1, 3, 4, 4], 0.5, dev, DType::F32, &mut rng),
        dev_randn([4, 3, 3, 3], 0.4, dev, DType::F32, &mut rng),
        dev_randn([4], 0.3, dev, DType::F32, &mut rng),
        dev_randn([1, 4, 4, 4], 0.5, dev, DType::F32, &mut rng),
        dev_randn([1, 4, 4, 4], 0.5, dev, DType::F32, &mut rng),
    );
    let fd =
        |xs: &[Tensor]| xs[0].conv2d_add(&xs[1], Some(&xs[2]), &xs[3], &cp3).unwrap().mul(&coeff).unwrap();
    gpu_finite_diff_check(&[x, w, b, r], fd, 1e-3, "add grad_check");

    // 2. GradScaler(65536) AMP + depthwise AMP fallback.
    if tc.has_f16() {
        let xs = [
            Tensor::randn([2, 16, 8, 8], 0.0, 0.35, &mut rng),
            Tensor::randn([2, 16, 8, 8], 0.0, 0.35, &mut rng),
        ];
        let (wc, bc, goc) = (
            Tensor::randn([16, 16, 3, 3], 0.0, 0.2, &mut rng),
            Tensor::randn([16], 0.0, 0.15, &mut rng),
            Tensor::randn([2, 16, 8, 8], 0.0, 0.02, &mut rng),
        );
        check_conv_amp_scaler(
            &tc,
            &xs,
            &wc,
            &bc,
            &goc,
            |x, w, b| ref_add(x[0], w, Some(b), x[1], (1, 1, 1)),
            |x, w, b| x[0].conv2d_add(w, Some(b), x[1], &cp3).unwrap(),
            "add AMP",
        );

        let cp_dw = conv_params(1, 1, 1, 8);
        let (xdc, wdc, bdc, rdc, godc) = (
            Tensor::randn([2, 8, 6, 6], 0.0, 0.35, &mut rng),
            Tensor::randn([8, 1, 3, 3], 0.0, 0.25, &mut rng),
            Tensor::randn([8], 0.0, 0.2, &mut rng),
            Tensor::randn([2, 8, 6, 6], 0.0, 0.35, &mut rng),
            Tensor::randn([2, 8, 6, 6], 0.0, 0.3, &mut rng),
        );
        let [xdr, wdr, bdr, rdr] = [&xdc, &wdc, &bdc, &rdc].map(|t| rounded_leaf(t, DType::F16));
        let ydr = ref_add(&xdr, &wdr, Some(&bdr), &rdr, (1, 1, 8));
        let gdr = ydr.backward_with(&quant_f16(&godc)).unwrap();
        let (xdg, wdg, bdg, rdg, godg) = (
            leaf(&xdc, dev, DType::F16),
            leaf(&wdc, dev, DType::F16),
            leaf(&bdc, dev, DType::F32),
            leaf(&rdc, dev, DType::F16),
            to_dev(&godc, dev, DType::F16),
        );
        let ydg = with_autocast(true, || xdg.conv2d_add(&wdg, Some(&bdg), &rdg, &cp_dw)).unwrap();
        assert_eq!(ydg.dtype(), DType::F16);
        close(&ydg, &ydr, 3e-2, "add AMP depthwise fwd");
        let gdg = ydg.backward_with(&godg).unwrap();
        for (nm, g, r, dt) in [
            ("dx", &xdg, &xdr, DType::F16),
            ("dw", &wdg, &wdr, DType::F16),
            ("db", &bdg, &bdr, DType::F32),
            ("dres", &rdg, &rdr, DType::F16),
        ] {
            assert_eq!(gdg.get(g).unwrap().dtype(), dt);
            check_grad(&gdg, &gdr, g, r, 4e-2, 4e-2, &format!("add AMP dw {nm}"));
        }
        let rf32 = leaf(&rdc, dev, DType::F32);
        let yr32 = with_autocast(true, || xdg.conv2d_add(&wdg, None, &rf32, &cp_dw)).unwrap();
        assert_eq!(yr32.dtype(), DType::F16);
        close(&yr32, &ref_add(&xdr, &wdr, None, &rdr, (1, 1, 8)), 3e-2, "add AMP dw F32-res fwd");
        let gr32 = yr32.backward_with(&godg).unwrap();
        assert_eq!(gr32.get(&rf32).unwrap().dtype(), DType::F32);
        close(gr32.get(&rf32).unwrap(), &godc, 3e-2, "add AMP dw F32-res dres");
    }

    // 3. Self-residual res.same_storage(x) + detached operand combinations.
    let (xc, wc, goc) = (
        Tensor::randn([2, 8, 6, 6], 0.0, 0.35, &mut rng),
        Tensor::randn([8, 8, 3, 3], 0.0, 0.2, &mut rng),
        Tensor::randn([2, 8, 6, 6], 0.0, 0.3, &mut rng),
    );
    let (xcl, wcl) = (xc.detach().requires_grad_(), wc.detach().requires_grad_());
    let gc = ref_add(&xcl, &wcl, None, &xcl, (1, 1, 1)).backward_with(&goc).unwrap();
    let (xg, wg, gog) =
        (leaf(&xc, dev, DType::F32), leaf(&wc, dev, DType::F32), to_dev(&goc, dev, DType::F32));
    let gg = xg.conv2d_add(&wg, None, &xg, &cp3).unwrap().backward_with(&gog).unwrap();
    check_grad(&gg, &gc, &xg, &xcl, 1e-3, 1e-3, "add self-res dx+dres");
    check_grad(&gg, &gc, &wg, &wcl, 1e-3, 1e-3, "add self-res dw");
    let (x_det, w_det, r_only) =
        (to_dev(&xc, dev, DType::F32), to_dev(&wc, dev, DType::F32), leaf(&xc, dev, DType::F32));
    let g_ro = x_det.conv2d_add(&w_det, None, &r_only, &cp3).unwrap().backward_with(&gog).unwrap();
    assert!(g_ro.get(&x_det).is_none() && g_ro.get(&w_det).is_none());
    close(g_ro.get(&r_only).unwrap(), &goc, 1e-5, "add res-only grad");
    let (x_only, gc_xo) = (leaf(&xc, dev, DType::F32), xc.detach().requires_grad_());
    let g_xo = x_only.conv2d_add(&w_det, None, &x_det, &cp3).unwrap().backward_with(&gog).unwrap();
    let gc_xonly = gc_xo.conv2d(&wc, None, 1, 1, 1, 1).unwrap().backward_with(&goc).unwrap();
    check_grad(&g_xo, &gc_xonly, &x_only, &gc_xo, 1e-3, 1e-3, "add x-only grad");

    // 4. ForwardPlans 100% replay verification.
    let dt = if tc.has_f16() { DType::F16 } else { DType::F32 };
    let (wp, bp) =
        (dev_randn([16, 16, 3, 3], 0.25, dev, dt, &mut rng), dev_randn([16], 0.2, dev, dt, &mut rng));
    assert_plan_replays(
        2,
        &[wp.clone(), bp.clone()],
        || dev_randn([1, 16, 8, 8], 0.4, dev, dt, &mut rng),
        |i| i.conv2d_add(&wp, Some(&bp), i, &cp3),
        "add ForwardPlans",
    );

    // 5. NaN propagation from residual (F32, F16 non-TC, F16 TC).
    let (xn, wn) =
        (Tensor::randn([1, 8, 4, 4], 0.0, 0.3, &mut rng), Tensor::randn([8, 8, 3, 3], 0.0, 0.2, &mut rng));
    let mut rv = Tensor::randn([1, 8, 4, 4], 0.0, 0.3, &mut rng).to_vec::<f32>().unwrap();
    rv[5] = f32::NAN;
    let rn = Tensor::from_vec(rv, [1, 8, 4, 4]).unwrap();
    check_conv_nan(
        &tc,
        &[xn, rn],
        &wn,
        |xs, w| ref_add(&xs[0], w, None, &xs[1], (1, 1, 1)),
        |xs, w| xs[0].conv2d_add(w, None, &xs[1], &cp3).unwrap(),
        "add NaN",
    );

    // 6. Zero-dim zero-fill under poison_uninit(true).
    drop(_lk);
    _poison = PoisonGuard::enable();
    for &dt in float_dtypes(tc.has_f16()) {
        let r0 = dev_randn([1, 4, 4, 4], 0.5, dev, dt, &mut rng);
        let y0 = zeros_on([1, 0, 4, 4], dt, dev)
            .conv2d_add(&zeros_on([4, 0, 3, 3], dt, dev), None, &r0, &cp3)
            .unwrap();
        close(&y0, &r0, 1e-3, &format!("add C_in=0 {dt}"));
        let wb = dev_randn([4, 4, 3, 3], 0.2, dev, dt, &mut rng).requires_grad_();
        let yb0 = zeros_on([0, 4, 4, 4], dt, dev)
            .requires_grad_()
            .conv2d_add(&wb, None, &zeros_on([0, 4, 4, 4], dt, dev).requires_grad_(), &cp3)
            .unwrap();
        assert_eq!(yb0.dims(), &[0, 4, 4, 4]);
        let g = yb0.backward_with(&zeros_on([0, 4, 4, 4], dt, dev)).unwrap();
        assert_all_zero(g.get(&wb).unwrap(), "add zero-dim dw");
    }
}
