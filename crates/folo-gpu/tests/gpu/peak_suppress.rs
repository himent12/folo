//! GPU integration tests for fused `Tensor::peak_suppress` forward + atomic-free backward:
//! CPU/GPU F32/F16/mixed/`!shader_f16` parity across all `need` subsets, finite-diff grad check,
//! spatial ties, `1x1`/odd/multi-tile shapes, extreme `alpha`/`gate`, NaN/`-Inf`, `GradScaler(65536)`,
//! `ForwardPlans` 100% replay + 3-level dispatch collapse, and zero-dim `poison_uninit(true)`.

use folo_core::backend::Backend;
use folo_core::rng::Rng;
use folo_core::{DType, Shape, Tensor, with_no_grad};
use folo_gpu::kernels::peak_suppress::{
    PeakSuppressConfig, PeakSuppressGradOut, peak_suppress_backward as kernel_peak_suppress_backward,
};
use folo_gpu::kernels::strided;
use folo_gpu::{DType as GpuDType, ForwardPlans, GpuBackend, tensor_from_buffer};

use super::{
    PoisonGuard, TEST_LOCK, assert_close, assert_nan_pattern_matches, f32s, leaf, private_dev,
    private_no_f16_dev, quant_f16, to_dev, trace_ops, zeros_on,
};

fn gpu_finite_diff_peak_suppress(cls: &Tensor, alpha: &Tensor, gate: &Tensor, tol: f32, label: &str) {
    let dev = cls.device();
    let weight = Tensor::randn(cls.dims(), 0.0, 1.0, &mut Rng::seed(8088)).to_device(dev).unwrap();
    let w_cpu = f32s(&weight);
    let (cl, al, gl) =
        (cls.detach().requires_grad_(), alpha.detach().requires_grad_(), gate.detach().requires_grad_());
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
    let bases = [f32s(cls), f32s(alpha), f32s(gate)];
    let shapes = [cls.shape().clone(), alpha.shape().clone(), gate.shape().clone()];
    let mut pick = Rng::seed(9099);

    for idx in 0..3 {
        let n = bases[idx].len();
        for k in 0..n.min(20) {
            let i = if n <= 20 { k } else { (pick.next_u64() as usize) % n };
            let (mut plus, mut minus) = (bases[idx].clone(), bases[idx].clone());
            let h = 1e-3f32 * bases[idx][i].abs().max(1.0);
            (plus[i], minus[i]) = (plus[i] + h, minus[i] - h);
            let tp = Tensor::from_vec(plus, shapes[idx].clone()).unwrap().to_device(dev).unwrap();
            let tm = Tensor::from_vec(minus, shapes[idx].clone()).unwrap().to_device(dev).unwrap();
            let (lp, lm) = match idx {
                0 => (eval_f64(&tp, alpha, gate), eval_f64(&tm, alpha, gate)),
                1 => (eval_f64(cls, &tp, gate), eval_f64(cls, &tm, gate)),
                _ => (eval_f64(cls, alpha, &tp), eval_f64(cls, alpha, &tm)),
            };
            let num = ((lp - lm) / (f64::from(bases[idx][i] + h) - f64::from(bases[idx][i] - h))) as f32;
            assert!(
                (ana[idx][i] - num).abs() <= tol + tol * num.abs(),
                "{label} in{idx}[{i}]: got {} vs {num}",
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
        let (cls, alpha, gate, dy) = (
            Tensor::rand_uniform([b, c, h, w], -3.0, 3.0, &mut rng),
            Tensor::rand_uniform([c], -2.0, 2.5, &mut rng),
            Tensor::rand_uniform([b, 1, h, w], -2.5, 2.5, &mut rng),
            Tensor::rand_uniform([b, c, h, w], -1.0, 1.0, &mut rng),
        );
        let (cc, ac, gc) =
            (cls.detach().requires_grad_(), alpha.detach().requires_grad_(), gate.detach().requires_grad_());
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
            let mut cg = cls.to_device(dev).unwrap();
            let mut ag = alpha.to_device(dev).unwrap();
            let mut gg = gate.to_device(dev).unwrap();
            if need[0] {
                cg = cg.requires_grad_();
            }
            if need[1] {
                ag = ag.requires_grad_();
            }
            if need[2] {
                gg = gg.requires_grad_();
            }
            let y_gpu = cg.peak_suppress(&ag, &gg).unwrap();
            assert_close(&y_gpu, &y_cpu, 1e-5, 1e-5, &format!("F32 fwd {b}x{c}x{h}x{w}"));
            let gs = y_gpu.backward_with(&dy.to_device(dev).unwrap()).unwrap();
            if need[0] {
                assert_close(gs.get(&cg).unwrap(), g_cpu.get(&cc).unwrap(), 2e-5, 2e-5, "F32 d_cls");
            }
            if need[1] {
                assert_close(gs.get(&ag).unwrap(), g_cpu.get(&ac).unwrap(), 1e-4, 1e-4, "F32 d_alpha");
            }
            if need[2] {
                assert_close(gs.get(&gg).unwrap(), g_cpu.get(&gc).unwrap(), 2e-5, 2e-5, "F32 d_gate");
            }
        }
    }

    if ctx.caps().shader_f16 {
        let mut rng = Rng::seed(4242);
        let (b, c, h, w) = (2, 6, 19, 21);
        let (cls, alpha, gate, dy) = (
            Tensor::rand_uniform([b, c, h, w], -2.5, 2.5, &mut rng),
            Tensor::rand_uniform([c], -1.5, 2.0, &mut rng),
            Tensor::rand_uniform([b, 1, h, w], -2.0, 2.0, &mut rng),
            Tensor::rand_uniform([b, c, h, w], -1.0, 1.0, &mut rng),
        );
        for (cdt, adt, gdt, dydt) in [
            (DType::F16, DType::F16, DType::F16, DType::F16),
            (DType::F16, DType::F32, DType::F16, DType::F16),
            (DType::F16, DType::F32, DType::F16, DType::F32),
            (DType::F32, DType::F32, DType::F16, DType::F32),
        ] {
            let q = |t: &Tensor, dt| if dt == DType::F16 { quant_f16(t) } else { t.clone() };
            let (cr, ar, gr) = (
                q(&cls, cdt).requires_grad_(),
                q(&alpha, adt).requires_grad_(),
                q(&gate, gdt).requires_grad_(),
            );
            let y_ref = cr.peak_suppress(&ar, &gr).unwrap();
            let gs_ref = y_ref.backward_with(&q(&dy, dydt)).unwrap();
            let (cg, ag, gg, dyg) =
                (leaf(&cls, dev, cdt), leaf(&alpha, dev, adt), leaf(&gate, dev, gdt), to_dev(&dy, dev, dydt));
            let yg = cg.peak_suppress(&ag, &gg).unwrap();
            assert_eq!(yg.dtype(), cdt);
            let gs = yg.backward_with(&dyg).unwrap();
            assert_close(&yg, &y_ref, 5e-3, 5e-3, "mixed fwd");
            assert_close(gs.get(&cg).unwrap(), gs_ref.get(&cr).unwrap(), 1e-2, 1e-2, "mixed d_cls");
            assert_close(gs.get(&ag).unwrap(), gs_ref.get(&ar).unwrap(), 5e-2, 2e-2, "mixed d_alpha");
            assert_close(gs.get(&gg).unwrap(), gs_ref.get(&gr).unwrap(), 1e-2, 1e-2, "mixed d_gate");
        }
    }

    if let Some((dev_nf, ctx_nf)) = private_no_f16_dev() {
        assert!(!ctx_nf.caps().shader_f16);
        let mut rng = Rng::seed(5151);
        let (cls, alpha, gate, dy) = (
            Tensor::rand_uniform([1, 4, 9, 11], -2.0, 2.0, &mut rng),
            Tensor::rand_uniform([4], -1.0, 1.5, &mut rng),
            Tensor::rand_uniform([1, 1, 9, 11], -2.0, 2.0, &mut rng),
            Tensor::rand_uniform([1, 4, 9, 11], -1.0, 1.0, &mut rng),
        );
        for (cdt, gdt, dydt, via_f32_cast, tol_c, tol_a) in [
            (DType::F16, DType::F16, DType::F32, true, 1e-2f32, 2e-2f32),
            (DType::F16, DType::F16, DType::F16, false, 1e-2, 2e-2),
            (DType::F32, DType::F32, DType::F16, false, 2e-5, 1e-4),
        ] {
            let q = |t: &Tensor, dt| if dt == DType::F16 { quant_f16(t) } else { t.clone() };
            let (cr, ar, gr) = (
                q(&cls, cdt).requires_grad_(),
                alpha.detach().requires_grad_(),
                q(&gate, gdt).requires_grad_(),
            );
            let y_ref = cr.peak_suppress(&ar, &gr).unwrap();
            let gs_ref = y_ref.backward_with(&q(&dy, dydt)).unwrap();
            let (cg, ag, gg) =
                (leaf(&cls, dev_nf, cdt), leaf(&alpha, dev_nf, DType::F32), leaf(&gate, dev_nf, gdt));
            let yg = cg.peak_suppress(&ag, &gg).unwrap();
            assert_eq!(yg.dtype(), cdt);
            assert_close(&yg, &y_ref, tol_c, tol_c, "!f16 fwd");
            let gs = if via_f32_cast {
                yg.to_dtype(DType::F32).unwrap().backward_with(&to_dev(&dy, dev_nf, DType::F32)).unwrap()
            } else {
                yg.backward_with(&to_dev(&dy, dev_nf, dydt)).unwrap()
            };
            assert_eq!(
                (gs.get(&cg).unwrap().dtype(), gs.get(&ag).unwrap().dtype(), gs.get(&gg).unwrap().dtype()),
                (cdt, DType::F32, gdt)
            );
            assert_close(gs.get(&cg).unwrap(), gs_ref.get(&cr).unwrap(), tol_c, tol_c, "!f16 d_cls");
            assert_close(gs.get(&ag).unwrap(), gs_ref.get(&ar).unwrap(), tol_a, tol_a, "!f16 d_alpha");
            assert_close(gs.get(&gg).unwrap(), gs_ref.get(&gr).unwrap(), tol_c, tol_c, "!f16 d_gate");
        }
    }
}

#[test]
fn peak_suppress_finite_diff_grad_check_on_gpu() {
    let _guard = TEST_LOCK.read().unwrap();
    let Some((dev, _)) = private_dev() else { return };
    let mut rng = Rng::seed(6060);

    for &(b, c, h, w) in &[(1, 2, 1, 1), (2, 3, 7, 9), (1, 3, 17, 19)] {
        let cls = Tensor::rand_uniform([b, c, h, w], -2.0, 2.0, &mut rng).to_device(dev).unwrap();
        let alpha = Tensor::rand_uniform([c], -2.0, 2.0, &mut rng).to_device(dev).unwrap();
        let gate = Tensor::rand_uniform([b, 1, h, w], -2.0, 2.0, &mut rng).to_device(dev).unwrap();
        gpu_finite_diff_peak_suppress(&cls, &alpha, &gate, 1e-3, &format!("fd {b}x{c}x{h}x{w}"));
    }

    let cls = Tensor::rand_uniform([1, 6, 5, 5], -2.0, 2.0, &mut rng).to_device(dev).unwrap();
    let alpha = Tensor::from_slice(&[-100.0f32, -20.0, 0.0, 0.54132485, 20.0, 100.0], [6])
        .unwrap()
        .to_device(dev)
        .unwrap();
    let gvals: Vec<f32> = (0..25).map(|i| [-100.0f32, -12.0, 0.0, 12.0, 100.0][i % 5]).collect();
    let gate = Tensor::from_vec(gvals, [1, 1, 5, 5]).unwrap().to_device(dev).unwrap();
    gpu_finite_diff_peak_suppress(&cls, &alpha, &gate, 1e-3, "fd extreme");
}

#[test]
fn peak_suppress_ties_nan_inf_and_grad_scaler_amp() {
    let _guard = TEST_LOCK.read().unwrap();
    let Some((dev, ctx)) = private_dev() else { return };

    // 1. Spatial ties.
    let cls_tie =
        Tensor::from_slice(&[2.0f32, 2.0, 1.0, 2.0, 0.5, 2.0, 0.0, 1.0, 2.0], [1, 1, 3, 3]).unwrap();
    let alpha_tie = Tensor::from_slice(&[1.2f32], [1]).unwrap();
    let gate_tie = Tensor::from_slice(&[0.3f32; 9], [1, 1, 3, 3]).unwrap();
    let dy_tie =
        Tensor::from_slice(&[1.0f32, -2.0, 3.0, -4.0, 5.0, -6.0, 7.0, -8.0, 9.0], [1, 1, 3, 3]).unwrap();
    let (cc, ac, gc) = (
        cls_tie.detach().requires_grad_(),
        alpha_tie.detach().requires_grad_(),
        gate_tie.detach().requires_grad_(),
    );
    let g_cpu = cc.peak_suppress(&ac, &gc).unwrap().backward_with(&dy_tie).unwrap();
    let (cg, ag, gg) = (
        leaf(&cls_tie, dev, DType::F32),
        leaf(&alpha_tie, dev, DType::F32),
        leaf(&gate_tie, dev, DType::F32),
    );
    let g_gpu = cg.peak_suppress(&ag, &gg).unwrap().backward_with(&dy_tie.to_device(dev).unwrap()).unwrap();
    assert_close(g_gpu.get(&cg).unwrap(), g_cpu.get(&cc).unwrap(), 1e-5, 1e-5, "tie d_cls");
    assert_close(g_gpu.get(&ag).unwrap(), g_cpu.get(&ac).unwrap(), 1e-5, 1e-5, "tie d_alpha");
    assert_close(g_gpu.get(&gg).unwrap(), g_cpu.get(&gc).unwrap(), 1e-5, 1e-5, "tie d_gate");

    // 2. NaN & all-(-Inf) window.
    let mut nan_v = vec![1.0f32; 16];
    nan_v[5] = f32::NAN;
    let (cls_nan, gate_4) = (Tensor::from_vec(nan_v, [1, 1, 4, 4]).unwrap(), Tensor::zeros([1, 1, 4, 4]));
    assert_nan_pattern_matches(
        &cls_nan
            .to_device(dev)
            .unwrap()
            .peak_suppress(&alpha_tie.to_device(dev).unwrap(), &gate_4.to_device(dev).unwrap())
            .unwrap(),
        &cls_nan.peak_suppress(&alpha_tie, &gate_4).unwrap(),
        1e-5,
        1e-5,
        "NaN",
    );

    let (cls_ninf, dy_1) = (
        Tensor::from_slice(&[f32::NEG_INFINITY; 9], [1, 1, 3, 3]).unwrap(),
        Tensor::from_slice(&[1.0f32; 9], [1, 1, 3, 3]).unwrap(),
    );
    let (cc_ni, cg_ni) = (cls_ninf.detach().requires_grad_(), leaf(&cls_ninf, dev, DType::F32));
    let g_ni_cpu = cc_ni.peak_suppress(&alpha_tie, &gate_tie).unwrap().backward_with(&dy_1).unwrap();
    let g_ni_gpu = cg_ni
        .peak_suppress(&alpha_tie.to_device(dev).unwrap(), &gate_tie.to_device(dev).unwrap())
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

    // 3. GradScaler(65536) AMP check on GPU.
    let mut rng = Rng::seed(777);
    let cls_amp = Tensor::rand_uniform([2, 4, 32, 32], -2.0, 2.0, &mut rng).to_device(dev).unwrap();
    let alpha_amp = Tensor::full_with([4], 0.54132485, DType::F32, dev).unwrap().requires_grad_();
    let gate_dt = if ctx.caps().shader_f16 { DType::F16 } else { DType::F32 };
    let gate_amp = leaf(&Tensor::rand_uniform([2, 1, 32, 32], -1.0, 1.0, &mut rng), dev, gate_dt);
    let cls_in = if ctx.caps().shader_f16 {
        quant_f16(&cls_amp).detach().requires_grad_()
    } else {
        cls_amp.detach().requires_grad_()
    };
    let out_amp = cls_in.peak_suppress(&alpha_amp, &gate_amp).unwrap();
    assert_eq!(out_amp.dtype(), DType::F32);
    let gs = out_amp.sum_all().unwrap().mul_scalar(65_536.0).unwrap().backward().unwrap();
    let ga = gs.get(&alpha_amp).unwrap();
    assert_eq!(ga.dtype(), DType::F32);
    let gav = f32s(ga);
    assert!(gav.iter().all(|v| v.is_finite()) && gav.iter().any(|v| v.abs() > 1e5));
}

#[test]
fn peak_suppress_forward_plans_and_dispatch_collapse() {
    let _guard = TEST_LOCK.read().unwrap();
    let Some((dev, ctx)) = private_dev() else { return };
    if ctx.caps().max_storage_buffers < 4 {
        return;
    }
    let dt = if ctx.caps().shader_f16 { DType::F16 } else { DType::F32 };
    let (mut rng, c) = (Rng::seed(9001), 16usize);
    let mk = |h: usize, w: usize, rng: &mut Rng| {
        (
            to_dev(&Tensor::rand_uniform([1, c, h, w], -2.0, 2.0, rng), dev, dt),
            Tensor::full_with([c], 0.54132485, DType::F32, dev).unwrap(),
            to_dev(&Tensor::rand_uniform([1, 1, h, w], -1.5, 1.5, rng), dev, dt),
        )
    };
    let ((c3, a3, g3), (c4, a4, g4), (c5, a5, g5)) =
        (mk(32, 32, &mut rng), mk(16, 16, &mut rng), mk(8, 8, &mut rng));

    let (ref_outs, composite_ops) = trace_ops(&ctx, || {
        with_no_grad(|| {
            let run = |cls: &Tensor, alpha: &Tensor, gate: &Tensor| {
                let z32 = cls.to_dtype(DType::F32).unwrap();
                let g32 = gate.sigmoid().unwrap().to_dtype(DType::F32).unwrap();
                let a = alpha.softplus().unwrap().reshape([1, c, 1, 1]).unwrap();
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

    let (traced_outs, fused_ops) = trace_ops(&ctx, || {
        with_no_grad(|| {
            vec![
                c3.peak_suppress(&a3, &g3).unwrap(),
                c4.peak_suppress(&a4, &g4).unwrap(),
                c5.peak_suppress(&a5, &g5).unwrap(),
            ]
        })
    });
    assert_eq!(fused_ops.iter().map(|o| o.name).collect::<Vec<_>>(), vec!["peak_suppress_fwd"; 3]);

    let plans = ForwardPlans::with_enabled(true);
    let ins = [&c3, &g3, &c4, &g4, &c5, &g5];
    let run_fused = || {
        with_no_grad(|| {
            plans
                .run_many::<folo_core::Error>(
                    &[2u64],
                    &ins,
                    &|f| {
                        f(&a3);
                        f(&a4);
                        f(&a5);
                    },
                    |x| {
                        Ok(vec![
                            x[0].peak_suppress(&a3, x[1])?,
                            x[2].peak_suppress(&a4, x[3])?,
                            x[4].peak_suppress(&a5, x[5])?,
                        ])
                    },
                )
                .unwrap()
        })
    };
    let (_outs1, outs2) = (run_fused(), run_fused());
    assert!(plans.refusal().is_none());
    ctx.sync().unwrap();
    let (rep0, d0) = (plans.replays(), ctx.work_stats().dispatches);
    let outs3 = run_fused();
    ctx.sync().unwrap();
    assert_eq!((plans.replays(), ctx.work_stats().dispatches - d0), (rep0 + 1, 3));

    let tol = if dt == DType::F16 { 5e-3 } else { 1e-5 };
    for l in 0..3 {
        assert_close(&traced_outs[l], &ref_outs[l], tol, tol, &format!("level {l} fused vs composite"));
        assert_close(&outs2[l], &traced_outs[l], 0.0, 0.0, &format!("level {l} record vs eager"));
        assert_close(&outs3[l], &outs2[l], 0.0, 0.0, &format!("level {l} replay vs record"));
    }
}

#[test]
fn peak_suppress_zero_dim_under_poison_uninit() {
    let _poison = PoisonGuard::enable();
    let Some((dev, ctx)) = private_dev() else { return };

    for &(b, c, h, w) in &[(0usize, 4, 8, 8), (2, 0, 8, 8), (2, 4, 0, 8), (2, 4, 8, 0)] {
        let cls = zeros_on([b, c, h, w], DType::F32, dev).requires_grad_();
        let alpha = Tensor::full_with([c], 0.5, DType::F32, dev).unwrap().requires_grad_();
        let gate = zeros_on([b, 1, h, w], DType::F32, dev).requires_grad_();
        let out = cls.peak_suppress(&alpha, &gate).unwrap();
        assert_eq!(out.dims(), &[b, c, h, w]);
        let gs = out.backward_with(&zeros_on([b, c, h, w], DType::F32, dev)).unwrap();
        assert!(f32s(gs.get(&alpha).unwrap()).iter().all(|&v| v == 0.0));
        assert!(f32s(gs.get(&gate).unwrap()).iter().all(|&v| v == 0.0));
    }

    let dts: &[DType] = if ctx.caps().shader_f16 { &[DType::F32, DType::F16] } else { &[DType::F32] };
    let be = GpuBackend::new(ctx.clone(), dev);
    let shapes = [(0usize, 4usize, 8usize, 8usize), (2, 0, 3, 3), (1, 0, 3, 3)];

    if ctx.caps().max_storage_buffers >= 5 {
        for &dt in dts {
            for &(b, c, h, w) in &shapes {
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
                                dy.with_view(|dyv| be.peak_suppress_backward(cv, av, gv, dyv, [true; 3]))
                            })
                        })
                    })
                    .unwrap();
                assert_eq!(dc_s.unwrap().len(), 0);
                let da = f32s(&Tensor::from_storage(da_s.unwrap(), Shape::new(&[c])).unwrap());
                let dg = f32s(&Tensor::from_storage(dg_s.unwrap(), Shape::new(&[b, 1, h, w])).unwrap());
                assert!(
                    da.len() == c
                        && da.iter().all(|&v| v == 0.0)
                        && dg.len() == b * h * w
                        && dg.iter().all(|&v| v == 0.0)
                );
            }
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
            kernel_peak_suppress_backward(
                &ctx,
                empty.raw(),
                alpha_b.raw(),
                gate_b.raw(),
                empty.raw(),
                gdt,
                PeakSuppressGradOut {
                    d_cls: Some(empty.raw()),
                    d_alpha: Some(da_b.raw()),
                    d_gate: Some(dg_b.raw()),
                },
                cfg,
            )
            .unwrap();
            if c > 0 {
                assert!(
                    f32s(&tensor_from_buffer(dev, DType::F32, [c], da_b).unwrap()).iter().all(|&v| v == 0.0)
                );
            }
            if gate_n > 0 {
                assert!(
                    f32s(&tensor_from_buffer(dev, dt, [b, 1, h, w], dg_b).unwrap()).iter().all(|&v| v == 0.0)
                );
            }
        }
    }
}
