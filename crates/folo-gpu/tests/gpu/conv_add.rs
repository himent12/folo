//! GPU parity (F32, F16 non-TC, F16 TC, `!shader_f16`), split-K residual finish, 1x1 + 3x3 + grouped,
//! finite-difference grad check, `GradScaler(65536)` AMP, self-residual aliasing, detached operands,
//! `ForwardPlans` 100% replay, NaN, and zero-dim (`poison_uninit(true)`) tests for `Tensor::conv2d_add`.

use folo_core::rng::Rng;
use folo_core::{DType, Tensor, with_autocast, with_no_grad};

use super::{
    ConvFixture, ConvInput, ConvPass, PoisonGuard, TEST_LOCK, TcDevs, assert_close,
    assert_nan_pattern_matches, assert_plan_replays, assert_registered, check_conv, check_dx, check_grad,
    conv_params, f32s, gpu_finite_diff_check, leaf, private_no_f16_dev, quant_f16, to_dev, trace_ops,
    zeros_on,
};

fn ref_conv_add(
    x: &Tensor,
    w: &Tensor,
    bias: Option<&Tensor>,
    res: &Tensor,
    s: usize,
    p: usize,
    g: usize,
) -> Tensor {
    x.conv2d(w, bias, s, p, 1, g).unwrap().add(res).unwrap()
}

#[test]
fn conv2d_add_parity_f32_f16_tc_nontc_and_no_f16() {
    let _lk = TEST_LOCK.read().unwrap();
    let Some(tc) = TcDevs::new() else { return };
    let Some((dev_nof16, ctx_nof16)) = private_no_f16_dev() else { return };
    let has_5buf = tc.ctx_tc.caps().max_storage_buffers >= 5;
    let mut rng = Rng::seed(5201);

    // (b, ci, co, h, w, k, s, p, g, has_bias, strided_res, expect_split, label)
    let cases = [
        (2, 16, 16, 8, 8, 1, 1, 0, 1, true, false, false, "1x1 even"),
        (1, 8, 12, 5, 7, 1, 1, 0, 1, false, true, false, "1x1 odd strided res"),
        (2, 16, 16, 8, 8, 3, 1, 1, 1, true, false, false, "3x3 s1p1 even"),
        (1, 12, 10, 5, 7, 3, 1, 1, 1, false, false, false, "3x3 s1p1 odd nobias"),
        (2, 8, 16, 8, 8, 3, 2, 1, 1, true, false, false, "3x3 s2p1"),
        (1, 8, 12, 6, 6, 3, 1, 1, 2, true, false, false, "3x3 grouped g=2"),
        (1, 64, 32, 16, 16, 3, 1, 1, 1, true, false, true, "3x3 split-K residual finish"),
    ];

    for &(b, ci, co, h, w_dim, k, s, p, g, has_bias, strided_res, expect_split, label) in &cases {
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
            let yr = ref_conv_add(&r.xs[0], &r.w, r.b.as_ref(), &r.xs[1], s, p, g);
            let gr = yr.backward_with(&r.go).unwrap();
            for (mode, dev, ctx, is_tc) in modes {
                let v = case.upload(dev, dt, false);
                with_no_grad(|| fused(&v));
                let (y, ops) = trace_ops(ctx, || fused(&v));
                assert_eq!(y.dtype(), dt);
                if has_5buf {
                    let names: Vec<_> = ops.iter().map(|o| o.name).collect();
                    assert!(!names.contains(&"ew2") && !names.contains(&"binary"));
                    let want = if expect_split {
                        "conv_split_finish_res"
                    } else if is_tc {
                        "coop_gemm_res"
                    } else {
                        "gemm_res"
                    };
                    assert!(names.contains(&want), "{label} {mode}: expected {want} in {names:?}");
                }
                let gg = y.backward_with(&v.go).unwrap();
                let tag = format!("add {mode} {label}");
                check_conv(&v, &r, &y, &yr, &gg, &gr, &tag);
                check_dx(&gg, &gr, &v.xs[0], &r.xs[0], &format!("{tag} dx"));
                let tol = if dt == DType::F16 { 2e-3 } else { 1e-5 };
                check_grad(&gg, &gr, &v.xs[1], &r.xs[1], tol, tol, &format!("{tag} dres"));
            }
            if dt == DType::F32 && !expect_split {
                let v = case.upload(dev_nof16, dt, true);
                let y = with_autocast(true, || fused(&v));
                assert_eq!(y.dtype(), dt);
                let gg = y.backward_with(&v.go).unwrap();
                assert_close(&y, &yr, 5e-4, 5e-4, &format!("add !f16 fwd {label}"));
                check_grad(&gg, &gr, &v.xs[0], &r.xs[0], 1e-3, 1e-3, &format!("add !f16 dx {label}"));
                check_grad(&gg, &gr, &v.xs[1], &r.xs[1], 1e-5, 1e-5, &format!("add !f16 dres {label}"));
            }
        }
    }

    for (tag, ctx) in [("TC", &tc.ctx_tc), ("non-TC", &tc.ctx_notc), ("!f16", &ctx_nof16)] {
        assert_registered(ctx, tag);
    }
}

#[test]
fn conv2d_add_grad_check_amp_plan_aliasing_and_edges() {
    let _lk = TEST_LOCK.read().unwrap();
    let Some(tc) = TcDevs::new() else { return };
    let mut rng = Rng::seed(5202);
    let cp3 = conv_params(1, 1, 1, 1);

    // 1. Finite-difference gradient check on GPU F32 (< 1e-3).
    {
        let x = Tensor::randn([1, 3, 4, 4], 0.0, 0.5, &mut rng).to_device(tc.dev_tc).unwrap();
        let w = Tensor::randn([4, 3, 3, 3], 0.0, 0.4, &mut rng).to_device(tc.dev_tc).unwrap();
        let b = Tensor::randn([4], 0.0, 0.3, &mut rng).to_device(tc.dev_tc).unwrap();
        let r = Tensor::randn([1, 4, 4, 4], 0.0, 0.5, &mut rng).to_device(tc.dev_tc).unwrap();
        let coeff = Tensor::randn([1, 4, 4, 4], 0.0, 0.5, &mut rng).to_device(tc.dev_tc).unwrap();
        gpu_finite_diff_check(
            &[x, w, b, r],
            |xs| xs[0].conv2d_add(&xs[1], Some(&xs[2]), &xs[3], &cp3).unwrap().mul(&coeff).unwrap(),
            1e-3,
            "add grad_check",
        );
    }

    // 2. GradScaler(65536) AMP + depthwise AMP fallback.
    if tc.has_f16() {
        let (x_c, w_c, b_c, r_c, go_c) = (
            Tensor::randn([2, 16, 8, 8], 0.0, 0.35, &mut rng),
            Tensor::randn([16, 16, 3, 3], 0.0, 0.2, &mut rng),
            Tensor::randn([16], 0.0, 0.15, &mut rng),
            Tensor::randn([2, 16, 8, 8], 0.0, 0.35, &mut rng),
            Tensor::randn([2, 16, 8, 8], 0.0, 0.02, &mut rng),
        );
        let [xr, wr, br, rr] = [&x_c, &w_c, &b_c, &r_c].map(|t| quant_f16(t).detach().requires_grad_());
        let gr_ref =
            ref_conv_add(&xr, &wr, Some(&br), &rr, 1, 1, 1).backward_with(&quant_f16(&go_c)).unwrap();
        let [xg, wg, bg, rg] = [&x_c, &w_c, &b_c, &r_c].map(|t| leaf(t, tc.dev_tc, DType::F32));
        let loss_scale = 65536.0f32;
        let scaled_go = to_dev(&go_c.mul_scalar(loss_scale).unwrap(), tc.dev_tc, DType::F16);
        let y_amp = with_autocast(true, || xg.conv2d_add(&wg, Some(&bg), &rg, &cp3)).unwrap();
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
            ("dres", g_amp.get(&rg).unwrap(), gr_ref.get(&rr).unwrap()),
        ] {
            assert_close(
                &got.to_dtype(DType::F32).unwrap().mul_scalar(1.0 / loss_scale).unwrap(),
                want,
                4e-2,
                4e-2,
                &format!("add AMP {name}"),
            );
        }

        let cp_dw = conv_params(1, 1, 1, 8);
        let (xdw_c, wdw_c, bdw_c, rdw_c, godw_c) = (
            Tensor::randn([2, 8, 6, 6], 0.0, 0.35, &mut rng),
            Tensor::randn([8, 1, 3, 3], 0.0, 0.25, &mut rng),
            Tensor::randn([8], 0.0, 0.2, &mut rng),
            Tensor::randn([2, 8, 6, 6], 0.0, 0.35, &mut rng),
            Tensor::randn([2, 8, 6, 6], 0.0, 0.3, &mut rng),
        );
        let [xdwr, wdwr, bdwr, rdwr] =
            [&xdw_c, &wdw_c, &bdw_c, &rdw_c].map(|t| quant_f16(t).detach().requires_grad_());
        let ydw_ref = ref_conv_add(&xdwr, &wdwr, Some(&bdwr), &rdwr, 1, 1, 8);
        let gdw_ref = ydw_ref.backward_with(&quant_f16(&godw_c)).unwrap();
        let (xdw_g, wdw_g, bdw_g, rdw_g, godw_g) = (
            leaf(&xdw_c, tc.dev_tc, DType::F16),
            leaf(&wdw_c, tc.dev_tc, DType::F16),
            leaf(&bdw_c, tc.dev_tc, DType::F32),
            leaf(&rdw_c, tc.dev_tc, DType::F16),
            to_dev(&godw_c, tc.dev_tc, DType::F16),
        );
        let ydw_g = with_autocast(true, || xdw_g.conv2d_add(&wdw_g, Some(&bdw_g), &rdw_g, &cp_dw)).unwrap();
        assert_eq!(ydw_g.dtype(), DType::F16);
        assert_close(&ydw_g, &ydw_ref, 3e-2, 3e-2, "add AMP depthwise fwd");
        let gdw_g = ydw_g.backward_with(&godw_g).unwrap();
        assert_eq!(
            (
                gdw_g.get(&xdw_g).unwrap().dtype(),
                gdw_g.get(&wdw_g).unwrap().dtype(),
                gdw_g.get(&bdw_g).unwrap().dtype(),
                gdw_g.get(&rdw_g).unwrap().dtype()
            ),
            (DType::F16, DType::F16, DType::F32, DType::F16)
        );
        for (name, got, want) in [
            ("dx", gdw_g.get(&xdw_g).unwrap(), gdw_ref.get(&xdwr).unwrap()),
            ("dw", gdw_g.get(&wdw_g).unwrap(), gdw_ref.get(&wdwr).unwrap()),
            ("db", gdw_g.get(&bdw_g).unwrap(), gdw_ref.get(&bdwr).unwrap()),
            ("dres", gdw_g.get(&rdw_g).unwrap(), gdw_ref.get(&rdwr).unwrap()),
        ] {
            assert_close(got, want, 4e-2, 4e-2, &format!("add AMP depthwise {name}"));
        }

        let rdw_f32 = leaf(&rdw_c, tc.dev_tc, DType::F32);
        let ydw_r32 = with_autocast(true, || xdw_g.conv2d_add(&wdw_g, None, &rdw_f32, &cp_dw)).unwrap();
        assert_eq!(ydw_r32.dtype(), DType::F16);
        assert_close(
            &ydw_r32,
            &ref_conv_add(&xdwr, &wdwr, None, &rdwr, 1, 1, 8),
            3e-2,
            3e-2,
            "add AMP dw F32-res fwd",
        );
        let gdw_r32 = ydw_r32.backward_with(&godw_g).unwrap();
        assert_eq!(gdw_r32.get(&rdw_f32).unwrap().dtype(), DType::F32);
        assert_close(gdw_r32.get(&rdw_f32).unwrap(), &godw_c, 3e-2, 3e-2, "add AMP dw F32-res dres");
    }

    // 3. Self-residual res.same_storage(x) + detached operand combinations.
    {
        let (x_c, w_c, go_c) = (
            Tensor::randn([2, 8, 6, 6], 0.0, 0.35, &mut rng),
            Tensor::randn([8, 8, 3, 3], 0.0, 0.2, &mut rng),
            Tensor::randn([2, 8, 6, 6], 0.0, 0.3, &mut rng),
        );
        let (xc, wc) = (x_c.detach().requires_grad_(), w_c.detach().requires_grad_());
        let gc = ref_conv_add(&xc, &wc, None, &xc, 1, 1, 1).backward_with(&go_c).unwrap();
        let (xg, wg, gog) = (
            leaf(&x_c, tc.dev_tc, DType::F32),
            leaf(&w_c, tc.dev_tc, DType::F32),
            to_dev(&go_c, tc.dev_tc, DType::F32),
        );
        let gg = xg.conv2d_add(&wg, None, &xg, &cp3).unwrap().backward_with(&gog).unwrap();
        super::check_grad(&gg, &gc, &xg, &xc, 1e-3, 1e-3, "add self-res dx+dres");
        super::check_grad(&gg, &gc, &wg, &wc, 1e-3, 1e-3, "add self-res dw");

        let (x_det, w_det, r_only) = (
            to_dev(&x_c, tc.dev_tc, DType::F32),
            to_dev(&w_c, tc.dev_tc, DType::F32),
            leaf(&x_c, tc.dev_tc, DType::F32),
        );
        let g_ro = x_det.conv2d_add(&w_det, None, &r_only, &cp3).unwrap().backward_with(&gog).unwrap();
        assert!(g_ro.get(&x_det).is_none() && g_ro.get(&w_det).is_none());
        assert_close(g_ro.get(&r_only).unwrap(), &go_c, 1e-5, 1e-5, "add res-only grad");

        let (x_only, r_det) = (leaf(&x_c, tc.dev_tc, DType::F32), to_dev(&x_c, tc.dev_tc, DType::F32));
        let g_xo = x_only.conv2d_add(&w_det, None, &r_det, &cp3).unwrap().backward_with(&gog).unwrap();
        let gc_xo = x_c.detach().requires_grad_();
        let gc_xonly = gc_xo.conv2d(&w_c, None, 1, 1, 1, 1).unwrap().backward_with(&go_c).unwrap();
        super::check_grad(&g_xo, &gc_xonly, &x_only, &gc_xo, 1e-3, 1e-3, "add x-only grad");
    }

    // 4. ForwardPlans 100% replay verification.
    {
        let dt = if tc.has_f16() { DType::F16 } else { DType::F32 };
        let w = to_dev(&Tensor::randn([16, 16, 3, 3], 0.0, 0.25, &mut rng), tc.dev_tc, dt);
        let b = to_dev(&Tensor::randn([16], 0.0, 0.2, &mut rng), tc.dev_tc, dt);
        assert_plan_replays(
            2,
            &[w.clone(), b.clone()],
            || to_dev(&Tensor::randn([1, 16, 8, 8], 0.0, 0.4, &mut rng), tc.dev_tc, dt),
            |inp| inp.conv2d_add(&w, Some(&b), inp, &cp3),
            "add ForwardPlans",
        );
    }

    // 5. NaN propagation from residual (F32, F16 non-TC, F16 TC).
    {
        let (x_c, w_c) = (
            Tensor::randn([1, 8, 4, 4], 0.0, 0.3, &mut rng),
            Tensor::randn([8, 8, 3, 3], 0.0, 0.2, &mut rng),
        );
        let mut rv = Tensor::randn([1, 8, 4, 4], 0.0, 0.3, &mut rng).to_vec::<f32>().unwrap();
        rv[5] = f32::NAN;
        let r_c = Tensor::from_vec(rv, [1, 8, 4, 4]).unwrap();
        let y_ref = ref_conv_add(&x_c, &w_c, None, &r_c, 1, 1, 1);
        for (name, dev, dt, _, tol) in tc.parity_targets(1e-3, 4e-2) {
            let yg = to_dev(&x_c, dev, dt)
                .conv2d_add(&to_dev(&w_c, dev, dt), None, &to_dev(&r_c, dev, dt), &cp3)
                .unwrap();
            assert_nan_pattern_matches(&yg, &y_ref, tol, tol, &format!("add NaN {name}"));
        }
    }

    // 6. Zero-dim zero-fill under poison_uninit(true).
    drop(_lk);
    let _poison = PoisonGuard::enable();
    for &dt in if tc.has_f16() { &[DType::F32, DType::F16][..] } else { &[DType::F32][..] } {
        let r0 = to_dev(&Tensor::randn([1, 4, 4, 4], 0.0, 0.5, &mut rng), tc.dev_tc, dt);
        assert_close(
            &zeros_on([1, 0, 4, 4], dt, tc.dev_tc)
                .conv2d_add(&zeros_on([4, 0, 3, 3], dt, tc.dev_tc), None, &r0, &cp3)
                .unwrap(),
            &r0,
            1e-3,
            1e-3,
            &format!("add C_in=0 {dt}"),
        );

        let wb = leaf(&Tensor::randn([4, 4, 3, 3], 0.0, 0.2, &mut rng), tc.dev_tc, dt);
        let yb0 = zeros_on([0, 4, 4, 4], dt, tc.dev_tc)
            .requires_grad_()
            .conv2d_add(&wb, None, &zeros_on([0, 4, 4, 4], dt, tc.dev_tc).requires_grad_(), &cp3)
            .unwrap();
        assert_eq!(yb0.dims(), &[0, 4, 4, 4]);
        assert!(
            f32s(yb0.backward_with(&zeros_on([0, 4, 4, 4], dt, tc.dev_tc)).unwrap().get(&wb).unwrap())
                .iter()
                .all(|&v| v == 0.0)
        );
    }
}
