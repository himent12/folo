//! GPU integration tests for fused `Tensor::peak_suppress` forward + atomic-free backward:
//! CPU/GPU F32/F16/mixed/`!shader_f16` parity across all `need` subsets, finite-diff grad check,
//! spatial ties, `1x1`/odd/multi-tile shapes, extreme `alpha`/`gate`, NaN/`-Inf`, `GradScaler(65536)`,
//! `ForwardPlans` 100% replay + 3-level dispatch collapse, and zero-dim `poison_uninit(true)`.

use folo_core::backend::Backend;
use folo_core::rng::Rng;
use folo_core::{DType, Tensor, with_no_grad};
use folo_gpu::kernels::peak_suppress::{
    PeakSuppressConfig, PeakSuppressGradOut, peak_suppress_backward as kernel_peak_suppress_backward,
};
use folo_gpu::kernels::strided;
use folo_gpu::{DType as GpuDType, GpuBackend, tensor_from_buffer};

use super::{
    PoisonGuard, TEST_LOCK, assert_all_zero, assert_nan_pattern_matches, assert_ops, check_grad, check_grads,
    check_replay, close, dev_unif, f32s, float_dtypes, from_storage_t, full_on, gpu_vec, leaf, private_dev,
    private_dev_with_buffers, private_no_f16_dev, quant_f16, rounded, rounded_leaf, to_dev, trace_ops,
    zeros_on,
};

fn gpu_finite_diff_peak_suppress(cls: &Tensor, alpha: &Tensor, gate: &Tensor, tol: f32, label: &str) {
    let dev = cls.device();
    let weight = Tensor::randn(cls.dims(), 0.0, 1.0, &mut Rng::seed(8088)).to_device(dev).unwrap();
    let w_cpu = f32s(&weight);
    let [cl, al, gl] = [cls, alpha, gate].map(|t| t.detach().requires_grad_());
    let grads = cl.peak_suppress(&al, &gl).unwrap().backward_with(&weight).unwrap();
    let ana = [f32s(grads.get(&cl).unwrap()), f32s(grads.get(&al).unwrap()), f32s(grads.get(&gl).unwrap())];
    let eval_f64 = |c: &Tensor, a: &Tensor, g: &Tensor| -> f64 {
        with_no_grad(|| {
            f32s(&c.peak_suppress(a, g).unwrap())
                .iter()
                .zip(&w_cpu)
                .map(|(&y, &w)| f64::from(y) * f64::from(w))
                .sum()
        })
    };
    let (bases, shapes, mut pick) = (
        [f32s(cls), f32s(alpha), f32s(gate)],
        [cls.shape().clone(), alpha.shape().clone(), gate.shape().clone()],
        Rng::seed(9099),
    );

    for idx in 0..3 {
        let n = bases[idx].len();
        for k in 0..n.min(20) {
            let i = if n <= 20 { k } else { (pick.next_u64() as usize) % n };
            let (mut plus, mut minus) = (bases[idx].clone(), bases[idx].clone());
            let h = 1e-3f32 * bases[idx][i].abs().max(1.0);
            (plus[i], minus[i]) = (plus[i] + h, minus[i] - h);
            let (tp, tm) = (
                gpu_vec(plus, shapes[idx].clone(), dev, DType::F32),
                gpu_vec(minus, shapes[idx].clone(), dev, DType::F32),
            );
            let (lp, lm) = match idx {
                0 => (eval_f64(&tp, alpha, gate), eval_f64(&tm, alpha, gate)),
                1 => (eval_f64(cls, &tp, gate), eval_f64(cls, &tm, gate)),
                _ => (eval_f64(cls, alpha, &tp), eval_f64(cls, alpha, &tm)),
            };
            let num = (lp - lm) / (f64::from(bases[idx][i] + h) - f64::from(bases[idx][i] - h));
            assert!(
                ana[idx][i].is_finite() && (ana[idx][i] as f64 - num).abs() <= tol as f64 * (1.0 + num.abs()),
                "{label} in{idx}[{i}]: {} vs {num}",
                ana[idx][i]
            );
        }
    }
}

#[test]
fn peak_suppress_fwd_bwd_parity_f32_f16_mixed_and_nof16() {
    let _guard = TEST_LOCK.read().unwrap();
    let Some((dev, ctx)) = private_dev() else { return };

    for &(b, c, h, w) in
        &[(1, 1, 1, 1), (1, 3, 1, 7), (1, 3, 7, 1), (1, 4, 16, 16), (2, 5, 17, 19), (2, 6, 33, 35)]
    {
        let mut rng = Rng::seed((b * 1000 + c * 100 + h * 10 + w) as u64);
        let cls = Tensor::rand_uniform([b, c, h, w], -3.0, 3.0, &mut rng);
        let alpha = Tensor::rand_uniform([c], -2.0, 2.5, &mut rng);
        let gate = Tensor::rand_uniform([b, 1, h, w], -2.5, 2.5, &mut rng);
        let dy = Tensor::rand_uniform([b, c, h, w], -1.0, 1.0, &mut rng);
        let [cc, ac, gc] = [&cls, &alpha, &gate].map(|t| t.detach().requires_grad_());
        let y_cpu = cc.peak_suppress(&ac, &gc).unwrap();
        let g_cpu = y_cpu.backward_with(&dy).unwrap();

        let subsets: &[[bool; 3]] = if (h, w) == (17, 19) || (h, w) == (16, 16) {
            &[
                [true, true, true],
                [true, false, false],
                [false, true, false],
                [false, false, true],
                [true, true, false],
                [true, false, true],
                [false, true, true],
            ]
        } else {
            &[[true, true, true]]
        };
        for &need in subsets {
            let mk = |t: &Tensor, req: bool| {
                if req { leaf(t, dev, DType::F32) } else { to_dev(t, dev, DType::F32) }
            };
            let (cg, ag, gg) = (mk(&cls, need[0]), mk(&alpha, need[1]), mk(&gate, need[2]));
            let y_gpu = cg.peak_suppress(&ag, &gg).unwrap();
            close(&y_gpu, &y_cpu, 1e-5, &format!("F32 fwd {b}x{c}x{h}x{w}"));
            let gs = y_gpu.backward_with(&dy.to_device(dev).unwrap()).unwrap();
            if need[0] {
                check_grad(&gs, &g_cpu, &cg, &cc, 2e-5, 2e-5, "F32 d_cls");
            }
            if need[1] {
                check_grad(&gs, &g_cpu, &ag, &ac, 1e-4, 1e-4, "F32 d_alpha");
            }
            if need[2] {
                check_grad(&gs, &g_cpu, &gg, &gc, 2e-5, 2e-5, "F32 d_gate");
            }
        }
    }

    if ctx.caps().shader_f16 {
        let (mut rng, b, c, h, w) = (Rng::seed(4242), 2, 6, 19, 21);
        let cls = Tensor::rand_uniform([b, c, h, w], -2.5, 2.5, &mut rng);
        let alpha = Tensor::rand_uniform([c], -1.5, 2.0, &mut rng);
        let gate = Tensor::rand_uniform([b, 1, h, w], -2.0, 2.0, &mut rng);
        let dy = Tensor::rand_uniform([b, c, h, w], -1.0, 1.0, &mut rng);
        for (cdt, adt, gdt, dydt) in [
            (DType::F16, DType::F16, DType::F16, DType::F16),
            (DType::F16, DType::F32, DType::F16, DType::F16),
            (DType::F16, DType::F32, DType::F16, DType::F32),
            (DType::F32, DType::F32, DType::F16, DType::F32),
        ] {
            let (cr, ar, gr) = (rounded_leaf(&cls, cdt), rounded_leaf(&alpha, adt), rounded_leaf(&gate, gdt));
            let y_ref = cr.peak_suppress(&ar, &gr).unwrap();
            let gs_ref = y_ref.backward_with(&rounded(&dy, dydt)).unwrap();
            let (cg, ag, gg) = (leaf(&cls, dev, cdt), leaf(&alpha, dev, adt), leaf(&gate, dev, gdt));
            let yg = cg.peak_suppress(&ag, &gg).unwrap();
            assert_eq!(yg.dtype(), cdt);
            let gs = yg.backward_with(&to_dev(&dy, dev, dydt)).unwrap();
            close(&yg, &y_ref, 5e-3, "mixed fwd");
            check_grads(&gs, &gs_ref, &[(&cg, &cr), (&gg, &gr)], 1e-2, "mixed dcg");
            check_grad(&gs, &gs_ref, &ag, &ar, 5e-2, 2e-2, "mixed d_alpha");
        }
    }

    if let Some((dev_nf, ctx_nf)) = private_no_f16_dev() {
        assert!(!ctx_nf.caps().shader_f16);
        let mut rng = Rng::seed(5151);
        let cls = Tensor::rand_uniform([1, 4, 9, 11], -2.0, 2.0, &mut rng);
        let alpha = Tensor::rand_uniform([4], -1.0, 1.5, &mut rng);
        let gate = Tensor::rand_uniform([1, 1, 9, 11], -2.0, 2.0, &mut rng);
        let dy = Tensor::rand_uniform([1, 4, 9, 11], -1.0, 1.0, &mut rng);
        for (cdt, gdt, dydt, via_f32, tol_c, tol_a) in [
            (DType::F16, DType::F16, DType::F32, true, 1e-2f32, 2e-2f32),
            (DType::F16, DType::F16, DType::F16, false, 1e-2, 2e-2),
            (DType::F32, DType::F32, DType::F16, false, 2e-5, 1e-4),
        ] {
            let (cr, ar, gr) =
                (rounded_leaf(&cls, cdt), alpha.detach().requires_grad_(), rounded_leaf(&gate, gdt));
            let y_ref = cr.peak_suppress(&ar, &gr).unwrap();
            let gs_ref = y_ref.backward_with(&rounded(&dy, dydt)).unwrap();
            let (cg, ag, gg) =
                (leaf(&cls, dev_nf, cdt), leaf(&alpha, dev_nf, DType::F32), leaf(&gate, dev_nf, gdt));
            let yg = cg.peak_suppress(&ag, &gg).unwrap();
            assert_eq!(yg.dtype(), cdt);
            close(&yg, &y_ref, tol_c, "!f16 fwd");
            let gs = if via_f32 {
                yg.to_dtype(DType::F32).unwrap().backward_with(&to_dev(&dy, dev_nf, DType::F32)).unwrap()
            } else {
                yg.backward_with(&to_dev(&dy, dev_nf, dydt)).unwrap()
            };
            assert_eq!(
                (gs.get(&cg).unwrap().dtype(), gs.get(&ag).unwrap().dtype(), gs.get(&gg).unwrap().dtype()),
                (cdt, DType::F32, gdt)
            );
            check_grads(&gs, &gs_ref, &[(&cg, &cr), (&gg, &gr)], tol_c, "!f16 dcg");
            check_grad(&gs, &gs_ref, &ag, &ar, tol_a, tol_a, "!f16 d_alpha");
        }
    }
}

#[test]
fn peak_suppress_finite_diff_grad_check_on_gpu() {
    let _guard = TEST_LOCK.read().unwrap();
    let Some((dev, _)) = private_dev() else { return };
    let mut rng = Rng::seed(6060);

    for &(b, c, h, w) in &[(1, 2, 1, 1), (2, 3, 7, 9), (1, 3, 17, 19)] {
        let cls = dev_unif([b, c, h, w], -2.0, 2.0, dev, DType::F32, &mut rng);
        let alpha = dev_unif([c], -2.0, 2.0, dev, DType::F32, &mut rng);
        let gate = dev_unif([b, 1, h, w], -2.0, 2.0, dev, DType::F32, &mut rng);
        gpu_finite_diff_peak_suppress(&cls, &alpha, &gate, 1e-3, &format!("fd {b}x{c}x{h}x{w}"));
    }

    let cls = dev_unif([1, 6, 5, 5], -2.0, 2.0, dev, DType::F32, &mut rng);
    let alpha = gpu_vec(vec![-100.0, -20.0, 0.0, 0.54132485, 20.0, 100.0], [6], dev, DType::F32);
    let gate = gpu_vec(
        (0..25).map(|i| [-100.0, -12.0, 0.0, 12.0, 100.0][i % 5]).collect(),
        [1, 1, 5, 5],
        dev,
        DType::F32,
    );
    gpu_finite_diff_peak_suppress(&cls, &alpha, &gate, 1e-3, "fd extreme");
}

#[test]
fn peak_suppress_ties_nan_inf_and_grad_scaler_amp() {
    let _guard = TEST_LOCK.read().unwrap();
    let Some((dev, ctx)) = private_dev() else { return };

    let cls_tie =
        Tensor::from_slice(&[2.0f32, 2.0, 1.0, 2.0, 0.5, 2.0, 0.0, 1.0, 2.0], [1, 1, 3, 3]).unwrap();
    let (alpha_tie, gate_tie) = (
        Tensor::from_slice(&[1.2f32], [1]).unwrap(),
        Tensor::from_slice(&[0.3f32; 9], [1, 1, 3, 3]).unwrap(),
    );
    let dy_tie =
        Tensor::from_slice(&[1.0f32, -2.0, 3.0, -4.0, 5.0, -6.0, 7.0, -8.0, 9.0], [1, 1, 3, 3]).unwrap();
    let [cc, ac, gc] = [&cls_tie, &alpha_tie, &gate_tie].map(|t| t.detach().requires_grad_());
    let g_cpu = cc.peak_suppress(&ac, &gc).unwrap().backward_with(&dy_tie).unwrap();
    let [cg, ag, gg] = [&cls_tie, &alpha_tie, &gate_tie].map(|t| leaf(t, dev, DType::F32));
    let g_gpu = cg.peak_suppress(&ag, &gg).unwrap().backward_with(&dy_tie.to_device(dev).unwrap()).unwrap();
    check_grads(&g_gpu, &g_cpu, &[(&cg, &cc), (&ag, &ac), (&gg, &gc)], 1e-5, "tie");

    let mut nan_v = vec![1.0f32; 16];
    nan_v[5] = f32::NAN;
    let (cls_nan, gate_4) = (Tensor::from_vec(nan_v, [1, 1, 4, 4]).unwrap(), Tensor::zeros([1, 1, 4, 4]));
    let [cn_g, at_g, g4_g] = [&cls_nan, &alpha_tie, &gate_4].map(|t| t.to_device(dev).unwrap());
    assert_nan_pattern_matches(
        &cn_g.peak_suppress(&at_g, &g4_g).unwrap(),
        &cls_nan.peak_suppress(&alpha_tie, &gate_4).unwrap(),
        1e-5,
        1e-5,
        "NaN",
    );

    let (cls_ninf, dy_1) = (Tensor::full([1, 1, 3, 3], f32::NEG_INFINITY), Tensor::ones([1, 1, 3, 3]));
    let (cc_ni, cg_ni) = (cls_ninf.detach().requires_grad_(), leaf(&cls_ninf, dev, DType::F32));
    let g_ni_cpu = cc_ni.peak_suppress(&alpha_tie, &gate_tie).unwrap().backward_with(&dy_1).unwrap();
    let g_ni_gpu = cg_ni
        .peak_suppress(&at_g, &gate_tie.to_device(dev).unwrap())
        .unwrap()
        .backward_with(&dy_1.to_device(dev).unwrap())
        .unwrap();
    assert_nan_pattern_matches(
        g_ni_gpu.get(&cg_ni).unwrap(),
        g_ni_cpu.get(&cc_ni).unwrap(),
        1e-5,
        1e-5,
        "all -Inf",
    );

    let mut rng = Rng::seed(777);
    let cls_amp = dev_unif([2, 4, 32, 32], -2.0, 2.0, dev, DType::F32, &mut rng);
    let alpha_amp = full_on([4], 0.54132485, DType::F32, dev).requires_grad_();
    let gate_dt = if ctx.caps().shader_f16 { DType::F16 } else { DType::F32 };
    let gate_amp = dev_unif([2, 1, 32, 32], -1.0, 1.0, dev, gate_dt, &mut rng).requires_grad_();
    let cls_in = if ctx.caps().shader_f16 {
        quant_f16(&cls_amp).detach().requires_grad_()
    } else {
        cls_amp.detach().requires_grad_()
    };
    let out_amp = cls_in.peak_suppress(&alpha_amp, &gate_amp).unwrap();
    assert_eq!(out_amp.dtype(), DType::F32);
    let ga = out_amp
        .sum_all()
        .unwrap()
        .mul_scalar(65_536.0)
        .unwrap()
        .backward()
        .unwrap()
        .get(&alpha_amp)
        .unwrap()
        .clone();
    assert_eq!(ga.dtype(), DType::F32);
    let gav = f32s(&ga);
    assert!(gav.iter().all(|v| v.is_finite()) && gav.iter().any(|v| v.abs() > 1e5));
}

#[test]
fn peak_suppress_forward_plans_and_dispatch_collapse() {
    let _guard = TEST_LOCK.read().unwrap();
    let Some((dev, ctx)) = private_dev_with_buffers(4) else { return };
    let (dt, mut rng, c) =
        (if ctx.caps().shader_f16 { DType::F16 } else { DType::F32 }, Rng::seed(9001), 16usize);
    let mk = |h, w, rng: &mut Rng| {
        (
            dev_unif([1, c, h, w], -2.0, 2.0, dev, dt, rng),
            full_on([c], 0.54132485, DType::F32, dev),
            dev_unif([1, 1, h, w], -1.5, 1.5, dev, dt, rng),
        )
    };
    let ((c3, a3, g3), (c4, a4, g4), (c5, a5, g5)) =
        (mk(32, 32, &mut rng), mk(16, 16, &mut rng), mk(8, 8, &mut rng));

    let (ref_outs, composite_ops) = trace_ops(&ctx, || {
        with_no_grad(|| {
            let run = |cls: &Tensor, alpha: &Tensor, gate: &Tensor| {
                let (z32, g32, a) = (
                    cls.to_dtype(DType::F32).unwrap(),
                    gate.sigmoid().unwrap().to_dtype(DType::F32).unwrap(),
                    alpha.softplus().unwrap().reshape([1, c, 1, 1]).unwrap(),
                );
                let y = z32
                    .sub(
                        &z32.max_pool2d(3, 1, 1)
                            .unwrap()
                            .sub(&z32)
                            .unwrap()
                            .mul(&g32)
                            .unwrap()
                            .mul(&a)
                            .unwrap(),
                    )
                    .unwrap();
                if cls.dtype() == DType::F32 { y } else { y.to_dtype(cls.dtype()).unwrap() }
            };
            vec![run(&c3, &a3, &g3), run(&c4, &a4, &g4), run(&c5, &a5, &g5)]
        })
    });
    assert!(composite_ops.len() >= 21);

    let traced_outs = assert_ops(&ctx, &["peak_suppress_fwd"; 3], "peak_suppress 3-level", || {
        with_no_grad(|| {
            vec![
                c3.peak_suppress(&a3, &g3).unwrap(),
                c4.peak_suppress(&a4, &g4).unwrap(),
                c5.peak_suppress(&a5, &g5).unwrap(),
            ]
        })
    });
    let tol = if dt == DType::F16 { 5e-3 } else { 1e-5 };
    (0..3).for_each(|l| close(&traced_outs[l], &ref_outs[l], tol, &format!("level {l}")));

    let eager_refs: Vec<&Tensor> = traced_outs.iter().collect();
    check_replay(&ctx, 3, &eager_refs, |plans| {
        plans.run_many(
            &[2u64],
            &[&c3, &g3, &c4, &g4, &c5, &g5],
            &|f| [&a3, &a4, &a5].into_iter().for_each(f),
            |x| {
                Ok(vec![
                    x[0].peak_suppress(&a3, x[1])?,
                    x[2].peak_suppress(&a4, x[3])?,
                    x[4].peak_suppress(&a5, x[5])?,
                ])
            },
        )
    });
}

#[test]
fn peak_suppress_zero_dim_under_poison_uninit() {
    let _poison = PoisonGuard::enable();
    let Some((dev, ctx)) = private_dev() else { return };

    for &(b, c, h, w) in &[(0usize, 4, 8, 8), (2, 0, 8, 8), (2, 4, 0, 8), (2, 4, 8, 0)] {
        let (cls, alpha, gate) = (
            zeros_on([b, c, h, w], DType::F32, dev).requires_grad_(),
            full_on([c], 0.5, DType::F32, dev).requires_grad_(),
            zeros_on([b, 1, h, w], DType::F32, dev).requires_grad_(),
        );
        let out = cls.peak_suppress(&alpha, &gate).unwrap();
        assert_eq!(out.dims(), &[b, c, h, w]);
        let gs = out.backward_with(&zeros_on([b, c, h, w], DType::F32, dev)).unwrap();
        assert_all_zero(gs.get(&alpha).unwrap(), "zero-dim d_alpha");
        assert_all_zero(gs.get(&gate).unwrap(), "zero-dim d_gate");
    }

    let (dts, be) = (float_dtypes(ctx.caps().shader_f16), GpuBackend::new(ctx.clone(), dev));
    let shapes = [(0usize, 4usize, 8usize, 8usize), (2, 0, 3, 3), (1, 0, 3, 3)];
    if ctx.caps().max_storage_buffers >= 5 {
        for (&dt, &(b, c, h, w)) in dts.iter().flat_map(|dt| shapes.iter().map(move |s| (dt, s))) {
            let (cls, alpha, gate, dy) = (
                zeros_on([b, c, h, w], dt, dev),
                zeros_on([c], dt, dev),
                zeros_on([b, 1, h, w], dt, dev),
                zeros_on([b, c, h, w], dt, dev),
            );
            let [dc_s, da_s, dg_s] = cls
                .with_view(|cv| {
                    alpha.with_view(|av| {
                        gate.with_view(|gv| {
                            dy.with_view(|dv| be.peak_suppress_backward(cv, av, gv, dv, [true; 3]))
                        })
                    })
                })
                .unwrap();
            assert_eq!(dc_s.unwrap().len(), 0);
            assert_all_zero(&from_storage_t(da_s.unwrap(), &[c]), "backend zero-dim d_alpha");
            assert_all_zero(&from_storage_t(dg_s.unwrap(), &[b, 1, h, w]), "backend zero-dim d_gate");
        }
    }

    for &dt in dts {
        let (gdt, nan_w) =
            if dt == DType::F16 { (GpuDType::F16, 0x7e00_7e00u32) } else { (GpuDType::F32, 0x7fc0_0000u32) };
        for &(b, c, h, w) in &shapes {
            let gate_n = b * h * w;
            let (empty, alpha_b, gate_b, da_b, dg_b) = (
                ctx.alloc(4).unwrap(),
                ctx.alloc(gdt.bytes(c).max(4)).unwrap(),
                ctx.alloc(gdt.bytes(gate_n).max(4)).unwrap(),
                ctx.alloc(GpuDType::F32.bytes(c).max(4)).unwrap(),
                ctx.alloc(gdt.bytes(gate_n).max(4)).unwrap(),
            );
            if c > 0 {
                strided::fill_words(&ctx, da_b.raw(), c, 0x7fc0_0000, 0x7fc0_0000).unwrap();
            }
            if gate_n > 0 {
                strided::fill_words(&ctx, dg_b.raw(), (gate_n * gdt.size()).div_ceil(4), nan_w, nan_w)
                    .unwrap();
            }
            let cfg = PeakSuppressConfig { b, c, h, w, cls_dtype: gdt, alpha_dtype: gdt, gate_dtype: gdt };
            let out = PeakSuppressGradOut {
                d_cls: Some(empty.raw()),
                d_alpha: Some(da_b.raw()),
                d_gate: Some(dg_b.raw()),
            };
            kernel_peak_suppress_backward(
                &ctx,
                empty.raw(),
                alpha_b.raw(),
                gate_b.raw(),
                empty.raw(),
                gdt,
                out,
                cfg,
            )
            .unwrap();
            if c > 0 {
                assert_all_zero(
                    &tensor_from_buffer(dev, DType::F32, [c], da_b).unwrap(),
                    "kernel zero-dim d_alpha",
                );
            }
            if gate_n > 0 {
                assert_all_zero(
                    &tensor_from_buffer(dev, dt, [b, 1, h, w], dg_b).unwrap(),
                    "kernel zero-dim d_gate",
                );
            }
        }
    }
}
