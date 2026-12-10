//! GPU parity (F32, F16 non-TC, F16 TC, `!shader_f16`), split-K residual finish, 1×1 + 3×3 + grouped,
//! finite-difference grad check, `GradScaler(65536)` AMP, self-residual `res.same_storage(x)` aliasing,
//! detached combinations, `ForwardPlans` 100% replay, NaN, and zero-dim (`poison_uninit(true)`) tests
//! for fused residual epilogue `Tensor::conv2d_add`.

use folo_core::rng::Rng;
use folo_core::{DType, Tensor, no_grad, with_autocast};
use folo_gpu::{ForwardPlans, GpuOptions};

use super::{
    PoisonGuard, TEST_LOCK, assert_close, assert_nan_pattern_matches, check_tc_enabled, conv_params,
    f32_bits, f32s, gpu_finite_diff_check, private_dev, private_dev_opts, quant_f16, trace_ops, zeros_on,
};

fn ref_conv_add(
    x: &Tensor,
    w: &Tensor,
    bias: Option<&Tensor>,
    res: &Tensor,
    stride: usize,
    pad: usize,
    groups: usize,
) -> Tensor {
    x.conv2d(w, bias, stride, pad, 1, groups).unwrap().add(res).unwrap()
}

#[test]
fn conv2d_add_parity_f32_f16_tc_nontc_and_no_f16() {
    let _lk = TEST_LOCK.read().unwrap();
    let tc_opts = GpuOptions { tensor_cores: true, ..GpuOptions::from_env() };
    let Some((dev_tc, ctx_tc)) = private_dev_opts(37, tc_opts) else { return };
    let Some((dev_notc, ctx_notc)) = private_dev(38) else { return };
    ctx_notc.set_tensor_cores(false);
    let no_f16_opts = GpuOptions { enable_f16: false, tensor_cores: false, ..GpuOptions::from_env() };
    let Some((dev_nof16, ctx_nof16)) = private_dev_opts(39, no_f16_opts) else { return };
    check_tc_enabled(&ctx_tc);

    let has_f16 = ctx_tc.caps().shader_f16;
    let has_tc = ctx_tc.tensor_cores();
    let has_5buf = ctx_tc.caps().max_storage_buffers >= 5;
    let mut rng = Rng::seed(5201);

    struct Case {
        b: usize,
        ci: usize,
        co: usize,
        h: usize,
        w_dim: usize,
        k: usize,
        s: usize,
        p: usize,
        g: usize,
        has_bias: bool,
        strided_res: bool,
        expect_split: bool,
        label: &'static str,
    }
    let cases = [
        Case {
            b: 2,
            ci: 16,
            co: 16,
            h: 8,
            w_dim: 8,
            k: 1,
            s: 1,
            p: 0,
            g: 1,
            has_bias: true,
            strided_res: false,
            expect_split: false,
            label: "1x1 even",
        },
        Case {
            b: 1,
            ci: 8,
            co: 12,
            h: 5,
            w_dim: 7,
            k: 1,
            s: 1,
            p: 0,
            g: 1,
            has_bias: false,
            strided_res: true,
            expect_split: false,
            label: "1x1 odd strided res",
        },
        Case {
            b: 2,
            ci: 16,
            co: 16,
            h: 8,
            w_dim: 8,
            k: 3,
            s: 1,
            p: 1,
            g: 1,
            has_bias: true,
            strided_res: false,
            expect_split: false,
            label: "3x3 s1p1 even",
        },
        Case {
            b: 1,
            ci: 12,
            co: 10,
            h: 5,
            w_dim: 7,
            k: 3,
            s: 1,
            p: 1,
            g: 1,
            has_bias: false,
            strided_res: false,
            expect_split: false,
            label: "3x3 s1p1 odd nobias",
        },
        Case {
            b: 2,
            ci: 8,
            co: 16,
            h: 8,
            w_dim: 8,
            k: 3,
            s: 2,
            p: 1,
            g: 1,
            has_bias: true,
            strided_res: false,
            expect_split: false,
            label: "3x3 s2p1",
        },
        Case {
            b: 1,
            ci: 8,
            co: 12,
            h: 6,
            w_dim: 6,
            k: 3,
            s: 1,
            p: 1,
            g: 2,
            has_bias: true,
            strided_res: false,
            expect_split: false,
            label: "3x3 grouped g=2",
        },
        Case {
            b: 1,
            ci: 64,
            co: 32,
            h: 16,
            w_dim: 16,
            k: 3,
            s: 1,
            p: 1,
            g: 1,
            has_bias: true,
            strided_res: false,
            expect_split: true,
            label: "3x3 split-K residual finish",
        },
    ];

    for &Case { b, ci, co, h, w_dim, k, s, p, g, has_bias, strided_res, expect_split, label } in &cases {
        let oh = (h + 2 * p - k) / s + 1;
        let ow = (w_dim + 2 * p - k) / s + 1;
        let x_cpu = Tensor::randn([b, ci, h, w_dim], 0.0, 0.35, &mut rng);
        let w_cpu = Tensor::randn([co, ci / g, k, k], 0.0, 0.25, &mut rng);
        let b_cpu = has_bias.then(|| Tensor::randn([co], 0.0, 0.2, &mut rng));
        let res_raw = Tensor::randn([b, if strided_res { co + 4 } else { co }, oh, ow], 0.0, 0.4, &mut rng);
        let res_cpu = if strided_res { res_raw.narrow(1, 2, co).unwrap() } else { res_raw.clone() };
        let go_cpu = Tensor::randn([b, co, oh, ow], 0.0, 0.3, &mut rng);

        let xr = x_cpu.detach().requires_grad_();
        let wr = w_cpu.detach().requires_grad_();
        let br = b_cpu.as_ref().map(|t| t.detach().requires_grad_());
        let rr = res_cpu.detach().requires_grad_();
        let y_ref = ref_conv_add(&xr, &wr, br.as_ref(), &rr, s, p, g);
        let gr_ref = y_ref.backward_with(&go_cpu).unwrap();

        // 1. GPU F32
        let xg = x_cpu.to_device(dev_tc).unwrap().detach().requires_grad_();
        let wg = w_cpu.to_device(dev_tc).unwrap().detach().requires_grad_();
        let bg = b_cpu.as_ref().map(|t| t.to_device(dev_tc).unwrap().detach().requires_grad_());
        let rg_raw = res_raw.to_device(dev_tc).unwrap();
        let rg = if strided_res {
            rg_raw.narrow(1, 2, co).unwrap().requires_grad_()
        } else {
            rg_raw.detach().requires_grad_()
        };
        let gog = go_cpu.to_device(dev_tc).unwrap();

        let cp = conv_params(s, p, 1, g);
        let _ = {
            let _ng = no_grad();
            xg.conv2d_add(&wg, bg.as_ref(), &rg, &cp).unwrap()
        };
        let (yg, ops_fwd) = trace_ops(&ctx_tc, || xg.conv2d_add(&wg, bg.as_ref(), &rg, &cp).unwrap());
        if has_5buf {
            let names: Vec<_> = ops_fwd.iter().map(|o| o.name).collect();
            assert!(
                !names.contains(&"ew2") && !names.contains(&"binary"),
                "{label} F32: unexpected Add in {names:?}"
            );
            if expect_split {
                assert!(
                    names.contains(&"conv_split_finish_res"),
                    "{label} F32: expected conv_split_finish_res in {names:?}"
                );
            } else {
                assert!(names.contains(&"gemm_res"), "{label} F32: expected gemm_res in {names:?}");
            }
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
        if has_f16 {
            let xr16 = quant_f16(&x_cpu).detach().requires_grad_();
            let wr16 = quant_f16(&w_cpu).detach().requires_grad_();
            let br16 = b_cpu.as_ref().map(|t| quant_f16(t).detach().requires_grad_());
            let rr16 = quant_f16(&res_cpu).detach().requires_grad_();
            let go16 = quant_f16(&go_cpu);
            let y_ref16 = ref_conv_add(&xr16, &wr16, br16.as_ref(), &rr16, s, p, g);
            let gr_ref16 = y_ref16.backward_with(&go16).unwrap();

            let mut modes = vec![("F16 non-TC", dev_notc, &ctx_notc, false)];
            if has_tc {
                modes.push(("F16 TC", dev_tc, &ctx_tc, true));
            }
            for (mname, dev, ctx, is_tc) in modes {
                let x16 =
                    x_cpu.to_device(dev).unwrap().to_dtype(DType::F16).unwrap().detach().requires_grad_();
                let w16 =
                    w_cpu.to_device(dev).unwrap().to_dtype(DType::F16).unwrap().detach().requires_grad_();
                let b16 = b_cpu.as_ref().map(|t| {
                    t.to_device(dev).unwrap().to_dtype(DType::F16).unwrap().detach().requires_grad_()
                });
                let r_raw16 = res_raw.to_device(dev).unwrap().to_dtype(DType::F16).unwrap();
                let r16 = if strided_res {
                    r_raw16.narrow(1, 2, co).unwrap().requires_grad_()
                } else {
                    r_raw16.detach().requires_grad_()
                };
                let go_g16 = go_cpu.to_device(dev).unwrap().to_dtype(DType::F16).unwrap();

                let _ = {
                    let _ng = no_grad();
                    x16.conv2d_add(&w16, b16.as_ref(), &r16, &cp).unwrap()
                };
                let (y16, ops16) = trace_ops(ctx, || x16.conv2d_add(&w16, b16.as_ref(), &r16, &cp).unwrap());
                assert_eq!(y16.dtype(), DType::F16);
                if has_5buf {
                    let names: Vec<_> = ops16.iter().map(|o| o.name).collect();
                    assert!(
                        !names.contains(&"ew2") && !names.contains(&"binary"),
                        "{label} {mname}: unexpected Add"
                    );
                    if expect_split {
                        assert!(
                            names.contains(&"conv_split_finish_res"),
                            "{label} {mname}: expected split finish res"
                        );
                    } else if is_tc {
                        assert!(
                            names.contains(&"coop_gemm_res"),
                            "{label} {mname}: expected coop_gemm_res in {names:?}"
                        );
                    } else {
                        assert!(
                            names.contains(&"gemm_res"),
                            "{label} {mname}: expected gemm_res in {names:?}"
                        );
                    }
                }
                let g16 = y16.backward_with(&go_g16).unwrap();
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
            let x_nf = x_cpu.to_device(dev_nof16).unwrap().detach().requires_grad_();
            let w_nf = w_cpu.to_device(dev_nof16).unwrap().detach().requires_grad_();
            let b_nf = b_cpu.as_ref().map(|t| t.to_device(dev_nof16).unwrap().detach().requires_grad_());
            let r_nf = res_cpu.to_device(dev_nof16).unwrap().detach().requires_grad_();
            let go_nf = go_cpu.to_device(dev_nof16).unwrap();
            let y_nf = with_autocast(true, || x_nf.conv2d_add(&w_nf, b_nf.as_ref(), &r_nf, &cp)).unwrap();
            assert_eq!(y_nf.dtype(), DType::F32);
            let g_nf = y_nf.backward_with(&go_nf).unwrap();
            assert_close(&y_nf, &y_ref, 5e-4, 5e-4, &format!("add !shader_f16 fwd {label}"));
            assert_close(
                g_nf.get(&x_nf).unwrap(),
                gr_ref.get(&xr).unwrap(),
                1e-3,
                1e-3,
                &format!("add !shader_f16 dx {label}"),
            );
            assert_close(
                g_nf.get(&r_nf).unwrap(),
                gr_ref.get(&rr).unwrap(),
                1e-5,
                1e-5,
                &format!("add !shader_f16 dres {label}"),
            );
        }
    }

    for (tag, ctx) in [("TC", &ctx_tc), ("non-TC", &ctx_notc), ("!f16", &ctx_nof16)] {
        assert!(
            ctx.kernels_without_registry().is_empty(),
            "conv2d_add {tag} unregistered kernels: {:?}",
            ctx.kernels_without_registry()
        );
    }
}

#[test]
fn conv2d_add_grad_check_amp_plan_aliasing_and_edges() {
    let _lk = TEST_LOCK.read().unwrap();
    let tc_opts = GpuOptions { tensor_cores: true, ..GpuOptions::from_env() };
    let Some((dev_tc, ctx_tc)) = private_dev_opts(40, tc_opts) else { return };
    let Some((dev_notc, ctx_notc)) = private_dev(41) else { return };
    ctx_notc.set_tensor_cores(false);
    let has_f16 = ctx_tc.caps().shader_f16;
    let has_tc = ctx_tc.tensor_cores();
    let mut rng = Rng::seed(5202);

    let cp3 = conv_params(1, 1, 1, 1);
    // 1. Finite-difference gradient check on GPU F32 (< 1e-3).
    {
        let x = Tensor::randn([1, 3, 4, 4], 0.0, 0.5, &mut rng).to_device(dev_tc).unwrap();
        let w = Tensor::randn([4, 3, 3, 3], 0.0, 0.4, &mut rng).to_device(dev_tc).unwrap();
        let b = Tensor::randn([4], 0.0, 0.3, &mut rng).to_device(dev_tc).unwrap();
        let r = Tensor::randn([1, 4, 4, 4], 0.0, 0.5, &mut rng).to_device(dev_tc).unwrap();
        let coeff = Tensor::randn([1, 4, 4, 4], 0.0, 0.5, &mut rng).to_device(dev_tc).unwrap();
        gpu_finite_diff_check(
            &[x, w, b, r],
            |xs| xs[0].conv2d_add(&xs[1], Some(&xs[2]), &xs[3], &cp3).unwrap().mul(&coeff).unwrap(),
            1e-3,
            "gpu conv2d_add grad_check",
        );
    }

    // 2. GradScaler(65536) AMP test (F32 master weights + F16 activations + F16 residual).
    if has_f16 {
        let x_c = Tensor::randn([2, 16, 8, 8], 0.0, 0.35, &mut rng);
        let w_c = Tensor::randn([16, 16, 3, 3], 0.0, 0.2, &mut rng);
        let b_c = Tensor::randn([16], 0.0, 0.15, &mut rng);
        let r_c = Tensor::randn([2, 16, 8, 8], 0.0, 0.35, &mut rng);
        let go_c = Tensor::randn([2, 16, 8, 8], 0.0, 0.02, &mut rng);

        let xr = quant_f16(&x_c).detach().requires_grad_();
        let wr = quant_f16(&w_c).detach().requires_grad_();
        let br = quant_f16(&b_c).detach().requires_grad_();
        let rr = quant_f16(&r_c).detach().requires_grad_();
        let gr_ref =
            ref_conv_add(&xr, &wr, Some(&br), &rr, 1, 1, 1).backward_with(&quant_f16(&go_c)).unwrap();

        let xg = x_c.to_device(dev_tc).unwrap().detach().requires_grad_();
        let wg = w_c.to_device(dev_tc).unwrap().detach().requires_grad_();
        let bg = b_c.to_device(dev_tc).unwrap().detach().requires_grad_();
        let rg = r_c.to_device(dev_tc).unwrap().detach().requires_grad_();
        let loss_scale = 65536.0f32;
        let scaled_go =
            go_c.mul_scalar(loss_scale).unwrap().to_device(dev_tc).unwrap().to_dtype(DType::F16).unwrap();

        let y_amp = with_autocast(true, || xg.conv2d_add(&wg, Some(&bg), &rg, &cp3)).unwrap();
        assert_eq!(y_amp.dtype(), DType::F16);
        let g_amp = y_amp.backward_with(&scaled_go).unwrap();
        assert_eq!(g_amp.get(&wg).unwrap().dtype(), DType::F32);
        assert_eq!(g_amp.get(&bg).unwrap().dtype(), DType::F32);
        for (name, got, want) in [
            ("dx", g_amp.get(&xg).unwrap(), gr_ref.get(&xr).unwrap()),
            ("dw", g_amp.get(&wg).unwrap(), gr_ref.get(&wr).unwrap()),
            ("db", g_amp.get(&bg).unwrap(), gr_ref.get(&br).unwrap()),
            ("dres", g_amp.get(&rg).unwrap(), gr_ref.get(&rr).unwrap()),
        ] {
            let unscaled = got.to_dtype(DType::F32).unwrap().mul_scalar(1.0 / loss_scale).unwrap();
            assert_close(&unscaled, want, 4e-2, 4e-2, &format!("add AMP GradScaler(65536) {name}"));
        }

        // AMP fallback (depthwise, groups > 1): F16 x/weight/res with F32 bias, plus F32 residual-only.
        let cp_dw = conv_params(1, 1, 1, 8);
        let xdw_c = Tensor::randn([2, 8, 6, 6], 0.0, 0.35, &mut rng);
        let wdw_c = Tensor::randn([8, 1, 3, 3], 0.0, 0.25, &mut rng);
        let bdw_c = Tensor::randn([8], 0.0, 0.2, &mut rng);
        let rdw_c = Tensor::randn([2, 8, 6, 6], 0.0, 0.35, &mut rng);
        let godw_c = Tensor::randn([2, 8, 6, 6], 0.0, 0.3, &mut rng);
        let (xdwr, wdwr, bdwr, rdwr) = (
            quant_f16(&xdw_c).detach().requires_grad_(),
            quant_f16(&wdw_c).detach().requires_grad_(),
            quant_f16(&bdw_c).detach().requires_grad_(),
            quant_f16(&rdw_c).detach().requires_grad_(),
        );
        let ydw_ref = ref_conv_add(&xdwr, &wdwr, Some(&bdwr), &rdwr, 1, 1, 8);
        let gdw_ref = ydw_ref.backward_with(&quant_f16(&godw_c)).unwrap();

        let xdw_g = xdw_c.to_device(dev_tc).unwrap().to_dtype(DType::F16).unwrap().detach().requires_grad_();
        let wdw_g = wdw_c.to_device(dev_tc).unwrap().to_dtype(DType::F16).unwrap().detach().requires_grad_();
        let bdw_g = bdw_c.to_device(dev_tc).unwrap().detach().requires_grad_();
        let rdw_g = rdw_c.to_device(dev_tc).unwrap().to_dtype(DType::F16).unwrap().detach().requires_grad_();
        let ydw_g = with_autocast(true, || xdw_g.conv2d_add(&wdw_g, Some(&bdw_g), &rdw_g, &cp_dw)).unwrap();
        assert_eq!(ydw_g.dtype(), DType::F16);
        assert_close(&ydw_g, &ydw_ref, 3e-2, 3e-2, "add AMP depthwise F16-xwr/F32-b fwd");
        let godw_g = godw_c.to_device(dev_tc).unwrap().to_dtype(DType::F16).unwrap();
        let gdw_g = ydw_g.backward_with(&godw_g).unwrap();
        assert_eq!(gdw_g.get(&xdw_g).unwrap().dtype(), DType::F16);
        assert_eq!(gdw_g.get(&wdw_g).unwrap().dtype(), DType::F16);
        assert_eq!(gdw_g.get(&bdw_g).unwrap().dtype(), DType::F32);
        assert_eq!(gdw_g.get(&rdw_g).unwrap().dtype(), DType::F16);
        for (name, got, want) in [
            ("dx", gdw_g.get(&xdw_g).unwrap(), gdw_ref.get(&xdwr).unwrap()),
            ("dw", gdw_g.get(&wdw_g).unwrap(), gdw_ref.get(&wdwr).unwrap()),
            ("db", gdw_g.get(&bdw_g).unwrap(), gdw_ref.get(&bdwr).unwrap()),
            ("dres", gdw_g.get(&rdw_g).unwrap(), gdw_ref.get(&rdwr).unwrap()),
        ] {
            assert_close(got, want, 4e-2, 4e-2, &format!("add AMP depthwise F16-xwr/F32-b {name}"));
        }

        let rdw_f32 = rdw_c.to_device(dev_tc).unwrap().detach().requires_grad_();
        let ydw_r32 = with_autocast(true, || xdw_g.conv2d_add(&wdw_g, None, &rdw_f32, &cp_dw)).unwrap();
        assert_eq!(ydw_r32.dtype(), DType::F16);
        let ydw_r32_ref = ref_conv_add(&xdwr, &wdwr, None, &rdwr, 1, 1, 8);
        assert_close(&ydw_r32, &ydw_r32_ref, 3e-2, 3e-2, "add AMP depthwise F32-res fwd");
        let gdw_r32 = ydw_r32.backward_with(&godw_g).unwrap();
        assert_eq!(gdw_r32.get(&rdw_f32).unwrap().dtype(), DType::F32);
        assert_close(gdw_r32.get(&rdw_f32).unwrap(), &godw_c, 3e-2, 3e-2, "add AMP depthwise F32-res dres");
    }

    // 3. Self-residual res.same_storage(x) + detached operand combinations.
    {
        let x_c = Tensor::randn([2, 8, 6, 6], 0.0, 0.35, &mut rng);
        let w_c = Tensor::randn([8, 8, 3, 3], 0.0, 0.2, &mut rng);
        let go_c = Tensor::randn([2, 8, 6, 6], 0.0, 0.3, &mut rng);

        let xc = x_c.detach().requires_grad_();
        let wc = w_c.detach().requires_grad_();
        let gc = ref_conv_add(&xc, &wc, None, &xc, 1, 1, 1).backward_with(&go_c).unwrap();

        let xg = x_c.to_device(dev_tc).unwrap().detach().requires_grad_();
        let wg = w_c.to_device(dev_tc).unwrap().detach().requires_grad_();
        let gog = go_c.to_device(dev_tc).unwrap();
        let gg = xg.conv2d_add(&wg, None, &xg, &cp3).unwrap().backward_with(&gog).unwrap();
        assert_close(gg.get(&xg).unwrap(), gc.get(&xc).unwrap(), 1e-3, 1e-3, "add self-residual dx+dres");
        assert_close(gg.get(&wg).unwrap(), gc.get(&wc).unwrap(), 1e-3, 1e-3, "add self-residual dw");

        // Detached x and w, only res requires_grad:
        let x_det = x_c.to_device(dev_tc).unwrap().detach();
        let w_det = w_c.to_device(dev_tc).unwrap().detach();
        let r_only = x_c.to_device(dev_tc).unwrap().detach().requires_grad_();
        let g_ro = x_det.conv2d_add(&w_det, None, &r_only, &cp3).unwrap().backward_with(&gog).unwrap();
        assert!(g_ro.get(&x_det).is_none() && g_ro.get(&w_det).is_none());
        assert_close(g_ro.get(&r_only).unwrap(), &go_c, 1e-5, 1e-5, "add res-only grad");

        // Detached res, only x requires_grad:
        let x_only = x_c.to_device(dev_tc).unwrap().detach().requires_grad_();
        let r_det = x_c.to_device(dev_tc).unwrap().detach();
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

    // 4. ForwardPlans 100% replay verification (bit-exact vs direct).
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
            let direct = x.conv2d_add(&w, Some(&b), &x, &cp3).unwrap();
            let planned = plans
                .run(&[2], &x, &ext, |inp| {
                    Ok::<_, folo_core::Error>(vec![inp.conv2d_add(&w, Some(&b), inp, &cp3)?])
                })
                .unwrap();
            assert_eq!(f32_bits(&planned[0]), f32_bits(&direct), "add ForwardPlans step {step} bit-exact");
        }
        assert!(
            plans.replays() >= 2 && plans.refusal().is_none(),
            "add ForwardPlans expected replays >= 2 (replays={}, refusal={:?})",
            plans.replays(),
            plans.refusal()
        );
    }

    // 5. NaN propagation from residual (F32, F16 non-TC, F16 TC).
    {
        let x_c = Tensor::randn([1, 8, 4, 4], 0.0, 0.3, &mut rng);
        let w_c = Tensor::randn([8, 8, 3, 3], 0.0, 0.2, &mut rng);
        let mut rv = Tensor::randn([1, 8, 4, 4], 0.0, 0.3, &mut rng).to_vec::<f32>().unwrap();
        rv[5] = f32::NAN;
        let r_c = Tensor::from_vec(rv, [1, 8, 4, 4]).unwrap();
        let y_ref = ref_conv_add(&x_c, &w_c, None, &r_c, 1, 1, 1);
        let mut targets = vec![("F32", dev_tc, DType::F32, 1e-3f32)];
        if has_f16 {
            targets.push(("F16 non-TC", dev_notc, DType::F16, 4e-2));
        }
        if has_tc {
            targets.push(("F16 TC", dev_tc, DType::F16, 4e-2));
        }
        for (name, dev, dt, tol) in targets {
            let xg = x_c.to_device(dev).unwrap().to_dtype(dt).unwrap();
            let wg = w_c.to_device(dev).unwrap().to_dtype(dt).unwrap();
            let rg = r_c.to_device(dev).unwrap().to_dtype(dt).unwrap();
            let yg = xg.conv2d_add(&wg, None, &rg, &cp3).unwrap();
            assert_nan_pattern_matches(&yg, &y_ref, tol, tol, &format!("add NaN {name}"));
        }
    }

    // 6. Zero-dim zero-fill under poison_uninit(true) (exclusive write lock).
    drop(_lk);
    let _wlk = TEST_LOCK.write().unwrap();
    let _poison = PoisonGuard::on();
    for &dt in if has_f16 { &[DType::F32, DType::F16][..] } else { &[DType::F32][..] } {
        // C_in = 0: output must equal exact residual (+ bias).
        let x0 = zeros_on([1, 0, 4, 4], dt, dev_tc);
        let w0 = zeros_on([4, 0, 3, 3], dt, dev_tc);
        let r0 =
            Tensor::randn([1, 4, 4, 4], 0.0, 0.5, &mut rng).to_device(dev_tc).unwrap().to_dtype(dt).unwrap();
        let y0 = x0.conv2d_add(&w0, None, &r0, &cp3).unwrap();
        assert_close(&y0, &r0, 1e-3, 1e-3, &format!("add C_in=0 {dt}"));

        // B = 0: empty output, zero weight grad.
        let xb0 = zeros_on([0, 4, 4, 4], dt, dev_tc).requires_grad_();
        let wb = Tensor::randn([4, 4, 3, 3], 0.0, 0.2, &mut rng)
            .to_device(dev_tc)
            .unwrap()
            .to_dtype(dt)
            .unwrap()
            .requires_grad_();
        let rb0 = zeros_on([0, 4, 4, 4], dt, dev_tc).requires_grad_();
        let yb0 = xb0.conv2d_add(&wb, None, &rb0, &cp3).unwrap();
        assert_eq!(yb0.dims(), &[0, 4, 4, 4]);
        let gb0 = yb0.backward_with(&zeros_on([0, 4, 4, 4], dt, dev_tc)).unwrap();
        assert!(f32s(gb0.get(&wb).unwrap()).iter().all(|&v| v == 0.0), "add B=0 dw {dt} must be zero");
    }
}
