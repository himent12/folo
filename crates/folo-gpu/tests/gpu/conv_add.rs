//! GPU parity (F32, F16 non-TC, F16 TC, `!shader_f16`), split-K residual finish, 1x1 + 3x3 + grouped,
//! finite-difference grad check, `GradScaler(65536)` AMP, self-residual aliasing, detached operands,
//! `ForwardPlans` 100% replay, NaN, and zero-dim (`poison_uninit(true)`) tests for `Tensor::conv2d_add`.

use folo_core::rng::Rng;
use folo_core::{DType, Tensor, no_grad, with_autocast};

use super::{
    PoisonGuard, TEST_LOCK, TcDevs, assert_close, assert_nan_pattern_matches, assert_plan_replays,
    assert_registered, conv_params, f32s, gpu_finite_diff_check, leaf, leaf_opt, private_no_f16_dev,
    quant_f16, to_dev, trace_ops, zeros_on,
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
        let res_cpu = if strided_res { res_raw.narrow(1, 2, co).unwrap() } else { res_raw.clone() };
        let go_cpu = Tensor::randn([b, co, oh, ow], 0.0, 0.3, &mut rng);
        let cp = conv_params(s, p, 1, g);

        let (xr, wr, br, rr) = (
            x_cpu.detach().requires_grad_(),
            w_cpu.detach().requires_grad_(),
            b_cpu.as_ref().map(|t| t.detach().requires_grad_()),
            res_cpu.detach().requires_grad_(),
        );
        let y_ref = ref_conv_add(&xr, &wr, br.as_ref(), &rr, s, p, g);
        let gr_ref = y_ref.backward_with(&go_cpu).unwrap();

        let mk_res = |dev, dt| {
            let r = to_dev(&res_raw, dev, dt);
            if strided_res {
                r.narrow(1, 2, co).unwrap().requires_grad_()
            } else {
                r.detach().requires_grad_()
            }
        };

        // 1. GPU F32
        let (xg, wg, bg, rg, gog) = (
            leaf(&x_cpu, tc.dev_tc, DType::F32),
            leaf(&w_cpu, tc.dev_tc, DType::F32),
            leaf_opt(b_cpu.as_ref(), tc.dev_tc, DType::F32),
            mk_res(tc.dev_tc, DType::F32),
            to_dev(&go_cpu, tc.dev_tc, DType::F32),
        );
        {
            let _ng = no_grad();
            let _ = xg.conv2d_add(&wg, bg.as_ref(), &rg, &cp).unwrap();
        }
        let (yg, ops_fwd) = trace_ops(&tc.ctx_tc, || xg.conv2d_add(&wg, bg.as_ref(), &rg, &cp).unwrap());
        if has_5buf {
            let names: Vec<_> = ops_fwd.iter().map(|o| o.name).collect();
            assert!(!names.contains(&"ew2") && !names.contains(&"binary"));
            assert!(names.contains(if expect_split { &"conv_split_finish_res" } else { &"gemm_res" }));
        }
        let gg = yg.backward_with(&gog).unwrap();
        assert_close(&yg, &y_ref, 5e-4, 5e-4, &format!("add F32 fwd {label}"));
        assert_close(
            gg.get(&xg).unwrap(),
            gr_ref.get(&xr).unwrap(),
            1e-3,
            1e-3,
            &format!("add F32 dx {label}"),
        );
        assert_close(
            gg.get(&wg).unwrap(),
            gr_ref.get(&wr).unwrap(),
            2e-3,
            2e-3,
            &format!("add F32 dw {label}"),
        );
        assert_close(
            gg.get(&rg).unwrap(),
            gr_ref.get(&rr).unwrap(),
            1e-5,
            1e-5,
            &format!("add F32 dres {label}"),
        );
        if let (Some(bg), Some(br)) = (&bg, &br) {
            assert_close(
                gg.get(bg).unwrap(),
                gr_ref.get(br).unwrap(),
                1e-3,
                1e-3,
                &format!("add F32 db {label}"),
            );
        }

        // 2. GPU F16 non-TC & F16 TC
        if tc.has_f16() {
            let (xr16, wr16, br16, rr16) = (
                quant_f16(&x_cpu).detach().requires_grad_(),
                quant_f16(&w_cpu).detach().requires_grad_(),
                b_cpu.as_ref().map(|t| quant_f16(t).detach().requires_grad_()),
                quant_f16(&res_cpu).detach().requires_grad_(),
            );
            let y_ref16 = ref_conv_add(&xr16, &wr16, br16.as_ref(), &rr16, s, p, g);
            let gr_ref16 = y_ref16.backward_with(&quant_f16(&go_cpu)).unwrap();
            for (mname, dev, ctx, is_tc) in tc.f16_modes() {
                let (x16, w16, b16, r16, go16) = (
                    leaf(&x_cpu, dev, DType::F16),
                    leaf(&w_cpu, dev, DType::F16),
                    leaf_opt(b_cpu.as_ref(), dev, DType::F16),
                    mk_res(dev, DType::F16),
                    to_dev(&go_cpu, dev, DType::F16),
                );
                {
                    let _ng = no_grad();
                    let _ = x16.conv2d_add(&w16, b16.as_ref(), &r16, &cp).unwrap();
                }
                let (y16, ops16) = trace_ops(ctx, || x16.conv2d_add(&w16, b16.as_ref(), &r16, &cp).unwrap());
                assert_eq!(y16.dtype(), DType::F16);
                if has_5buf {
                    let names: Vec<_> = ops16.iter().map(|o| o.name).collect();
                    assert!(!names.contains(&"ew2") && !names.contains(&"binary"));
                    let want = if expect_split {
                        "conv_split_finish_res"
                    } else if is_tc {
                        "coop_gemm_res"
                    } else {
                        "gemm_res"
                    };
                    assert!(names.contains(&want), "{label} {mname}: expected {want} in {names:?}");
                }
                let g16 = y16.backward_with(&go16).unwrap();
                assert_close(&y16, &y_ref16, 3e-2, 3e-2, &format!("add {mname} fwd {label}"));
                assert_close(
                    g16.get(&x16).unwrap(),
                    gr_ref16.get(&xr16).unwrap(),
                    5e-2,
                    4e-2,
                    &format!("add {mname} dx {label}"),
                );
                assert_close(
                    g16.get(&w16).unwrap(),
                    gr_ref16.get(&wr16).unwrap(),
                    6e-2,
                    5e-2,
                    &format!("add {mname} dw {label}"),
                );
                assert_close(
                    g16.get(&r16).unwrap(),
                    gr_ref16.get(&rr16).unwrap(),
                    2e-3,
                    2e-3,
                    &format!("add {mname} dres {label}"),
                );
            }
        }

        // 3. `!shader_f16` fallback device
        if !expect_split {
            let (x_nf, w_nf, b_nf, r_nf, go_nf) = (
                leaf(&x_cpu, dev_nof16, DType::F32),
                leaf(&w_cpu, dev_nof16, DType::F32),
                leaf_opt(b_cpu.as_ref(), dev_nof16, DType::F32),
                leaf(&res_cpu, dev_nof16, DType::F32),
                to_dev(&go_cpu, dev_nof16, DType::F32),
            );
            let y_nf = with_autocast(true, || x_nf.conv2d_add(&w_nf, b_nf.as_ref(), &r_nf, &cp)).unwrap();
            assert_eq!(y_nf.dtype(), DType::F32);
            let g_nf = y_nf.backward_with(&go_nf).unwrap();
            assert_close(&y_nf, &y_ref, 5e-4, 5e-4, &format!("add !f16 fwd {label}"));
            assert_close(
                g_nf.get(&x_nf).unwrap(),
                gr_ref.get(&xr).unwrap(),
                1e-3,
                1e-3,
                &format!("add !f16 dx {label}"),
            );
            assert_close(
                g_nf.get(&r_nf).unwrap(),
                gr_ref.get(&rr).unwrap(),
                1e-5,
                1e-5,
                &format!("add !f16 dres {label}"),
            );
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
        let (xr, wr, br, rr) = (
            quant_f16(&x_c).detach().requires_grad_(),
            quant_f16(&w_c).detach().requires_grad_(),
            quant_f16(&b_c).detach().requires_grad_(),
            quant_f16(&r_c).detach().requires_grad_(),
        );
        let gr_ref =
            ref_conv_add(&xr, &wr, Some(&br), &rr, 1, 1, 1).backward_with(&quant_f16(&go_c)).unwrap();
        let (xg, wg, bg, rg) = (
            leaf(&x_c, tc.dev_tc, DType::F32),
            leaf(&w_c, tc.dev_tc, DType::F32),
            leaf(&b_c, tc.dev_tc, DType::F32),
            leaf(&r_c, tc.dev_tc, DType::F32),
        );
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
        let (xdwr, wdwr, bdwr, rdwr) = (
            quant_f16(&xdw_c).detach().requires_grad_(),
            quant_f16(&wdw_c).detach().requires_grad_(),
            quant_f16(&bdw_c).detach().requires_grad_(),
            quant_f16(&rdw_c).detach().requires_grad_(),
        );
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
        assert_close(gg.get(&xg).unwrap(), gc.get(&xc).unwrap(), 1e-3, 1e-3, "add self-res dx+dres");
        assert_close(gg.get(&wg).unwrap(), gc.get(&wc).unwrap(), 1e-3, 1e-3, "add self-res dw");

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
        assert_close(
            g_xo.get(&x_only).unwrap(),
            gc_xonly.get(&gc_xo).unwrap(),
            1e-3,
            1e-3,
            "add x-only grad",
        );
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
