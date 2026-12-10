use folo_core::rng::Rng;
use folo_core::{DType, Tensor, with_no_grad};
use folo_gpu::{ForwardPlans, GpuOptions, poison_uninit};

use super::{TEST_LOCK, assert_close, f32s, private_dev, private_dev_opts, quant_f16, trace_ops};

fn gpu_finite_diff_peak_suppress(cls: &Tensor, alpha: &Tensor, gate: &Tensor, tol: f32, label: &str) {
    let dev = cls.device();
    let mut rng = Rng::seed(8088);
    let weight = Tensor::randn(cls.dims(), 0.0, 1.0, &mut rng).to_device(dev).unwrap();
    let w_cpu = f32s(&weight);

    let (cl, al, gl) =
        (cls.detach().requires_grad_(), alpha.detach().requires_grad_(), gate.detach().requires_grad_());
    let y = cl.peak_suppress(&al, &gl).unwrap();
    let grads = y.backward_with(&weight).unwrap();
    let ana = [f32s(grads.get(&cl).unwrap()), f32s(grads.get(&al).unwrap()), f32s(grads.get(&gl).unwrap())];

    let eps = 1e-3f32;
    let eval_f64 = |c: &Tensor, a: &Tensor, g: &Tensor| -> f64 {
        with_no_grad(|| {
            let yv = f32s(&c.peak_suppress(a, g).unwrap());
            yv.iter().zip(&w_cpu).map(|(&y, &w)| f64::from(y) * f64::from(w)).sum()
        })
    };

    let bases = [f32s(cls), f32s(alpha), f32s(gate)];
    let shapes = [cls.shape().clone(), alpha.shape().clone(), gate.shape().clone()];
    let names = ["cls", "alpha", "gate"];
    let mut pick_rng = Rng::seed(9099);

    for idx_in in 0..3 {
        let n = bases[idx_in].len();
        let checks = n.min(20);
        for k in 0..checks {
            let i = if n <= 20 { k } else { (pick_rng.next_u64() as usize) % n };
            let mut plus = bases[idx_in].clone();
            let mut minus = bases[idx_in].clone();
            let h = eps * bases[idx_in][i].abs().max(1.0);
            plus[i] += h;
            minus[i] -= h;
            let actual_2h = f64::from(plus[i]) - f64::from(minus[i]);
            let tp = Tensor::from_vec(plus, shapes[idx_in].clone()).unwrap().to_device(dev).unwrap();
            let tm = Tensor::from_vec(minus, shapes[idx_in].clone()).unwrap().to_device(dev).unwrap();
            let (lp, lm) = match idx_in {
                0 => (eval_f64(&tp, alpha, gate), eval_f64(&tm, alpha, gate)),
                1 => (eval_f64(cls, &tp, gate), eval_f64(cls, &tm, gate)),
                _ => (eval_f64(cls, alpha, &tp), eval_f64(cls, alpha, &tm)),
            };
            let num = ((lp - lm) / actual_2h) as f32;
            let got = ana[idx_in][i];
            let err = (got - num).abs();
            assert!(
                err <= tol + tol * num.abs(),
                "{label} {}[{i}]: analytic={got}, numeric={num}, err={err} (tol={tol})",
                names[idx_in]
            );
        }
    }
}

#[test]
fn peak_suppress_fwd_bwd_parity_f32_f16_mixed_and_nof16() {
    let _guard = TEST_LOCK.read().unwrap();
    let Some((dev, ctx)) = private_dev(44) else { return };

    // Shapes covering 1x1, 1xW, Hx1, single-tile (<=16x16), odd multi-tile (17x19), larger multi-tile (33x35).
    for &(b, c, h, w) in
        &[(1, 1, 1, 1), (1, 3, 1, 7), (1, 3, 7, 1), (1, 4, 16, 16), (2, 5, 17, 19), (2, 6, 33, 35)]
    {
        let mut rng = Rng::seed((b * 1000 + c * 100 + h * 10 + w) as u64);
        let cls = Tensor::rand_uniform([b, c, h, w], -3.0, 3.0, &mut rng);
        let alpha = Tensor::rand_uniform([c], -2.0, 2.5, &mut rng);
        let gate = Tensor::rand_uniform([b, 1, h, w], -2.5, 2.5, &mut rng);
        let dy = Tensor::rand_uniform([b, c, h, w], -1.0, 1.0, &mut rng);

        // CPU reference.
        let (cc, ac, gc) =
            (cls.detach().requires_grad_(), alpha.detach().requires_grad_(), gate.detach().requires_grad_());
        let y_cpu = cc.peak_suppress(&ac, &gc).unwrap();
        let g_cpu = y_cpu.backward_with(&dy).unwrap();

        // F32 GPU parity across all 7 non-empty `need` subsets on odd multi-tile and single-tile shapes.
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
            let dyg = dy.to_device(dev).unwrap();
            let y_gpu = cg.peak_suppress(&ag, &gg).unwrap();
            assert_close(&y_gpu, &y_cpu, 1e-5, 1e-5, &format!("F32 fwd {b}x{c}x{h}x{w}"));
            let gs = y_gpu.backward_with(&dyg).unwrap();
            if need[0] {
                assert_close(
                    gs.get(&cg).unwrap(),
                    g_cpu.get(&cc).unwrap(),
                    2e-5,
                    2e-5,
                    &format!("F32 d_cls {b}x{c}x{h}x{w} {need:?}"),
                );
            }
            if need[1] {
                assert_close(
                    gs.get(&ag).unwrap(),
                    g_cpu.get(&ac).unwrap(),
                    1e-4,
                    1e-4,
                    &format!("F32 d_alpha {b}x{c}x{h}x{w} {need:?}"),
                );
            }
            if need[2] {
                assert_close(
                    gs.get(&gg).unwrap(),
                    g_cpu.get(&gc).unwrap(),
                    2e-5,
                    2e-5,
                    &format!("F32 d_gate {b}x{c}x{h}x{w} {need:?}"),
                );
            }
        }
    }

    // Native F16 & mixed-dtype combinations (including AMP F32 cls + F32 alpha + F16 gate, and F32 dy on F16 cls).
    if ctx.caps().shader_f16 {
        let mut rng = Rng::seed(4242);
        let (b, c, h, w) = (2, 6, 19, 21);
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
            let c_ref_in = if cdt == DType::F16 { quant_f16(&cls) } else { cls.clone() }.requires_grad_();
            let a_ref_in = if adt == DType::F16 { quant_f16(&alpha) } else { alpha.clone() }.requires_grad_();
            let g_ref_in = if gdt == DType::F16 { quant_f16(&gate) } else { gate.clone() }.requires_grad_();
            let dy_ref = if dydt == DType::F16 { quant_f16(&dy) } else { dy.clone() };
            let y_ref = c_ref_in.peak_suppress(&a_ref_in, &g_ref_in).unwrap();
            let gs_ref = y_ref.backward_with(&dy_ref).unwrap();

            let cg = cls.to_device(dev).unwrap().to_dtype(cdt).unwrap().detach().requires_grad_();
            let ag = alpha.to_device(dev).unwrap().to_dtype(adt).unwrap().detach().requires_grad_();
            let gg = gate.to_device(dev).unwrap().to_dtype(gdt).unwrap().detach().requires_grad_();
            let dyg = dy.to_device(dev).unwrap().to_dtype(dydt).unwrap();
            let yg = cg.peak_suppress(&ag, &gg).unwrap();
            assert_eq!(yg.dtype(), cdt);
            let gs = yg.backward_with(&dyg).unwrap();
            let tag = format!("mixed ({cdt:?},{adt:?},{gdt:?},{dydt:?})");
            assert_close(&yg, &y_ref, 5e-3, 5e-3, &format!("{tag} fwd"));
            assert_close(
                gs.get(&cg).unwrap(),
                gs_ref.get(&c_ref_in).unwrap(),
                1e-2,
                1e-2,
                &format!("{tag} d_cls"),
            );
            assert_close(
                gs.get(&ag).unwrap(),
                gs_ref.get(&a_ref_in).unwrap(),
                5e-2,
                2e-2,
                &format!("{tag} d_alpha"),
            );
            assert_close(
                gs.get(&gg).unwrap(),
                gs_ref.get(&g_ref_in).unwrap(),
                1e-2,
                1e-2,
                &format!("{tag} d_gate"),
            );
        }
    }

    // `!shader_f16` fallback with F16 inputs must cleanly cast to F32 on GPU, run fused F32 kernel, and return F16.
    if let Some((dev_nof16, _)) =
        private_dev_opts(45, GpuOptions { enable_f16: false, ..GpuOptions::default() })
    {
        let mut rng = Rng::seed(5151);
        let cls = Tensor::rand_uniform([1, 4, 9, 11], -2.0, 2.0, &mut rng);
        let alpha = Tensor::rand_uniform([4], -1.0, 1.5, &mut rng);
        let gate = Tensor::rand_uniform([1, 1, 9, 11], -2.0, 2.0, &mut rng);
        let dy = Tensor::rand_uniform([1, 4, 9, 11], -1.0, 1.0, &mut rng);
        let (cr, ar, gr) = (
            quant_f16(&cls).requires_grad_(),
            alpha.detach().requires_grad_(),
            quant_f16(&gate).requires_grad_(),
        );
        let y_ref = cr.peak_suppress(&ar, &gr).unwrap();
        let gs_ref = y_ref.backward_with(&dy).unwrap();

        let cg = cls.to_device(dev_nof16).unwrap().to_dtype(DType::F16).unwrap().detach().requires_grad_();
        let ag = alpha.to_device(dev_nof16).unwrap().detach().requires_grad_();
        let gg = gate.to_device(dev_nof16).unwrap().to_dtype(DType::F16).unwrap().detach().requires_grad_();
        let yg = cg.peak_suppress(&ag, &gg).unwrap();
        assert_eq!(yg.dtype(), DType::F16);
        assert_close(&yg, &y_ref, 5e-3, 5e-3, "!shader_f16 fwd");
        let gs = yg.to_dtype(DType::F32).unwrap().backward_with(&dy.to_device(dev_nof16).unwrap()).unwrap();
        assert_close(gs.get(&ag).unwrap(), gs_ref.get(&ar).unwrap(), 2e-2, 2e-2, "!shader_f16 d_alpha");
    }
}

#[test]
fn peak_suppress_finite_diff_grad_check_on_gpu() {
    let _guard = TEST_LOCK.read().unwrap();
    let Some((dev, _)) = private_dev(46) else { return };
    let mut rng = Rng::seed(6060);

    // Smooth general shape + 1x1 + multi-tile odd shape.
    for &(b, c, h, w) in &[(1, 2, 1, 1), (2, 3, 7, 9), (1, 3, 17, 19)] {
        let cls = Tensor::rand_uniform([b, c, h, w], -2.0, 2.0, &mut rng).to_device(dev).unwrap();
        let alpha = Tensor::rand_uniform([c], -2.0, 2.0, &mut rng).to_device(dev).unwrap();
        let gate = Tensor::rand_uniform([b, 1, h, w], -2.0, 2.0, &mut rng).to_device(dev).unwrap();
        gpu_finite_diff_peak_suppress(&cls, &alpha, &gate, 1e-3, &format!("fd {b}x{c}x{h}x{w}"));
    }

    // Large negative & positive alpha and gate_logit (saturated softplus / sigmoid regimes).
    let cls = Tensor::rand_uniform([1, 6, 5, 5], -2.0, 2.0, &mut rng).to_device(dev).unwrap();
    let alpha = Tensor::from_slice(&[-100.0f32, -20.0, 0.0, 0.54132485, 20.0, 100.0], [6])
        .unwrap()
        .to_device(dev)
        .unwrap();
    let mut gvals = vec![0.0f32; 25];
    for (i, v) in gvals.iter_mut().enumerate() {
        *v = [-100.0f32, -12.0, 0.0, 12.0, 100.0][i % 5];
    }
    let gate = Tensor::from_vec(gvals, [1, 1, 5, 5]).unwrap().to_device(dev).unwrap();
    gpu_finite_diff_peak_suppress(&cls, &alpha, &gate, 1e-3, "fd extreme alpha/gate");
}

#[test]
fn peak_suppress_ties_nan_inf_and_grad_scaler_amp() {
    let _guard = TEST_LOCK.read().unwrap();
    let Some((dev, ctx)) = private_dev(47) else { return };

    // 1. Spatial ties: top-left winner in 3x3 scan must match CPU max_pool2d(3, 1, 1) backward bit-accurately.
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
        cls_tie.to_device(dev).unwrap().requires_grad_(),
        alpha_tie.to_device(dev).unwrap().requires_grad_(),
        gate_tie.to_device(dev).unwrap().requires_grad_(),
    );
    let g_gpu = cg.peak_suppress(&ag, &gg).unwrap().backward_with(&dy_tie.to_device(dev).unwrap()).unwrap();
    assert_close(g_gpu.get(&cg).unwrap(), g_cpu.get(&cc).unwrap(), 1e-5, 1e-5, "tie d_cls");
    assert_close(g_gpu.get(&ag).unwrap(), g_cpu.get(&ac).unwrap(), 1e-5, 1e-5, "tie d_alpha");
    assert_close(g_gpu.get(&gg).unwrap(), g_cpu.get(&gc).unwrap(), 1e-5, 1e-5, "tie d_gate");

    // 2. NaN propagation & all-(-Inf) window (exercises `bi == 0xffffffffu` sentinel).
    let mut nan_v = vec![1.0f32; 16];
    nan_v[5] = f32::NAN;
    let cls_nan = Tensor::from_vec(nan_v, [1, 1, 4, 4]).unwrap();
    let gate_4 = Tensor::zeros([1, 1, 4, 4]);
    let y_nan_cpu = cls_nan.peak_suppress(&alpha_tie, &gate_4).unwrap();
    let y_nan_gpu = cls_nan
        .to_device(dev)
        .unwrap()
        .peak_suppress(&alpha_tie.to_device(dev).unwrap(), &gate_4.to_device(dev).unwrap())
        .unwrap();
    assert_close(&y_nan_gpu, &y_nan_cpu, 1e-5, 1e-5, "NaN propagation");

    let cls_ninf = Tensor::from_slice(&[f32::NEG_INFINITY; 9], [1, 1, 3, 3]).unwrap();
    let dy_1 = Tensor::from_slice(&[1.0f32; 9], [1, 1, 3, 3]).unwrap();
    let cc_ni = cls_ninf.detach().requires_grad_();
    let g_ni_cpu = cc_ni.peak_suppress(&alpha_tie, &gate_tie).unwrap().backward_with(&dy_1).unwrap();
    let cg_ni = cls_ninf.to_device(dev).unwrap().requires_grad_();
    let g_ni_gpu = cg_ni
        .peak_suppress(&alpha_tie.to_device(dev).unwrap(), &gate_tie.to_device(dev).unwrap())
        .unwrap()
        .backward_with(&dy_1.to_device(dev).unwrap())
        .unwrap();
    assert_close(g_ni_gpu.get(&cg_ni).unwrap(), g_ni_cpu.get(&cc_ni).unwrap(), 1e-5, 1e-5, "all -Inf d_cls");

    // 3. GradScaler(65536) AMP check on GPU: F32 d_alpha reduction must not overflow F16 max (65504).
    let mut rng = Rng::seed(777);
    let cls_amp = Tensor::rand_uniform([2, 4, 32, 32], -2.0, 2.0, &mut rng).to_device(dev).unwrap();
    let alpha_amp = Tensor::full_with([4], 0.54132485, DType::F32, dev).unwrap().requires_grad_();
    let gate_dt = if ctx.caps().shader_f16 { DType::F16 } else { DType::F32 };
    let gate_amp = Tensor::rand_uniform([2, 1, 32, 32], -1.0, 1.0, &mut rng)
        .to_device(dev)
        .unwrap()
        .to_dtype(gate_dt)
        .unwrap()
        .detach()
        .requires_grad_();
    let cls_in = if ctx.caps().shader_f16 {
        cls_amp.to_dtype(DType::F16).unwrap().to_dtype(DType::F32).unwrap().detach().requires_grad_()
    } else {
        cls_amp.detach().requires_grad_()
    };
    let out_amp = cls_in.peak_suppress(&alpha_amp, &gate_amp).unwrap();
    assert_eq!(out_amp.dtype(), DType::F32);
    let loss_scaled = out_amp.sum_all().unwrap().mul_scalar(65_536.0).unwrap();
    let gs = loss_scaled.backward().unwrap();
    let ga = gs.get(&alpha_amp).expect("d_alpha");
    assert_eq!(ga.dtype(), DType::F32);
    let gav = f32s(ga);
    assert!(gav.iter().all(|v| v.is_finite()), "GradScaler(65536) d_alpha overflowed: {gav:?}");
    assert!(
        gav.iter().any(|v| v.abs() > 1e5),
        "expected scaled d_alpha > 1e5 to genuinely test F16 overflow protection, got {gav:?}"
    );
}

#[test]
fn peak_suppress_forward_plans_and_dispatch_collapse() {
    let _guard = TEST_LOCK.read().unwrap();
    let Some((dev, ctx)) = private_dev(48) else { return };
    let dt = if ctx.caps().shader_f16 { DType::F16 } else { DType::F32 };
    let mut rng = Rng::seed(9001);
    let c = 16usize;

    let mk = |h: usize, w: usize, rng: &mut Rng| -> (Tensor, Tensor, Tensor) {
        let cls =
            Tensor::rand_uniform([1, c, h, w], -2.0, 2.0, rng).to_device(dev).unwrap().to_dtype(dt).unwrap();
        let alpha = Tensor::full_with([c], 0.54132485, DType::F32, dev).unwrap();
        let gate =
            Tensor::rand_uniform([1, 1, h, w], -1.5, 1.5, rng).to_device(dev).unwrap().to_dtype(dt).unwrap();
        (cls, alpha, gate)
    };
    let (c3, a3, g3) = mk(32, 32, &mut rng);
    let (c4, a4, g4) = mk(16, 16, &mut rng);
    let (c5, a5, g5) = mk(8, 8, &mut rng);

    // Measure composite dispatch count across 3 pyramid levels (old PeakSuppress::apply post-gate path).
    let (ref_outs, composite_ops) = trace_ops(&ctx, || {
        with_no_grad(|| {
            let run_unfused = |cls: &Tensor, alpha: &Tensor, gate: &Tensor| -> Tensor {
                let g = gate.sigmoid().unwrap();
                let z32 =
                    if cls.dtype() == DType::F32 { cls.clone() } else { cls.to_dtype(DType::F32).unwrap() };
                let g32 = if g.dtype() == DType::F32 { g } else { g.to_dtype(DType::F32).unwrap() };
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
            vec![run_unfused(&c3, &a3, &g3), run_unfused(&c4, &a4, &g4), run_unfused(&c5, &a5, &g5)]
        })
    });
    assert!(
        composite_ops.len() >= 21,
        "expected >= 21 composite dispatches across 3 levels, got {}",
        composite_ops.len()
    );

    // Record fused 3-level pass inside ForwardPlans: must collapse to EXACTLY 3 dispatches!
    let plans = ForwardPlans::new();
    plans.set_enabled(true);
    let ext = |f: &mut dyn FnMut(&Tensor)| {
        f(&a3);
        f(&a4);
        f(&a5);
    };
    let ins = [&c3, &g3, &c4, &g4, &c5, &g5];
    let run_fused = || {
        with_no_grad(|| {
            plans
                .run_many::<folo_core::Error>(&[2u64], &ins, &ext, |x| {
                    Ok(vec![
                        x[0].peak_suppress(&a3, x[1])?,
                        x[2].peak_suppress(&a4, x[3])?,
                        x[4].peak_suppress(&a5, x[5])?,
                    ])
                })
                .unwrap()
        })
    };

    let op_names = |ops: &[folo_gpu::TracedOp]| ops.iter().map(|o| o.name).collect::<Vec<_>>();
    // 1. Traced eager pass: 3 pyramid levels collapse from >= 21 composite dispatches to EXACTLY 3 `peak_suppress_fwd`.
    let (traced_outs, fused_ops) = trace_ops(&ctx, || {
        with_no_grad(|| {
            vec![
                c3.peak_suppress(&a3, &g3).unwrap(),
                c4.peak_suppress(&a4, &g4).unwrap(),
                c5.peak_suppress(&a5, &g5).unwrap(),
            ]
        })
    });
    assert_eq!(
        op_names(&fused_ops),
        vec!["peak_suppress_fwd"; 3],
        "expected 3 fused peak_suppress dispatches, got: {:?}",
        op_names(&fused_ops)
    );

    // 2. ForwardPlans lifecycle (outside `trace_ops`, which bypasses plans):
    //    call 1 = warm, call 2 = record, call 3 = 100% replay issuing 3 dispatches.
    let _outs1 = run_fused();
    let outs2 = run_fused();
    assert!(plans.refusal().is_none(), "unexpected plan refusal: {:?}", plans.refusal());

    ctx.sync().unwrap();
    let rep0 = plans.replays();
    let d0 = ctx.work_stats().dispatches;
    let outs3 = run_fused();
    ctx.sync().unwrap();
    assert_eq!(plans.replays(), rep0 + 1, "expected 100% ForwardPlans replay");
    assert_eq!(ctx.work_stats().dispatches - d0, 3, "replayed 3-level peak_suppress must issue 3 dispatches");

    let tol = if dt == DType::F16 { 5e-3 } else { 1e-5 };
    for l in 0..3 {
        assert_close(&traced_outs[l], &ref_outs[l], tol, tol, &format!("level {l} fused vs composite"));
        assert_close(&outs2[l], &traced_outs[l], 0.0, 0.0, &format!("level {l} record vs eager"));
        assert_close(&outs3[l], &outs2[l], 0.0, 0.0, &format!("level {l} replay vs record"));
    }
}

struct PoisonGuard;
impl Drop for PoisonGuard {
    fn drop(&mut self) {
        poison_uninit(false);
    }
}

#[test]
fn peak_suppress_zero_dim_under_poison_uninit() {
    let _write_guard = TEST_LOCK.write().unwrap();
    let Some((dev, _)) = private_dev(49) else { return };
    poison_uninit(true);
    let _reset = PoisonGuard;

    for &(b, c, h, w) in &[(0usize, 4, 8, 8), (2, 0, 8, 8), (2, 4, 0, 8), (2, 4, 8, 0)] {
        let cls = Tensor::zeros_with([b, c, h, w], DType::F32, dev).unwrap().requires_grad_();
        let alpha = Tensor::full_with([c], 0.5, DType::F32, dev).unwrap().requires_grad_();
        let gate = Tensor::zeros_with([b, 1, h, w], DType::F32, dev).unwrap().requires_grad_();
        let out = cls.peak_suppress(&alpha, &gate).unwrap();
        assert_eq!(out.dims(), &[b, c, h, w]);
        let dy = Tensor::zeros_with([b, c, h, w], DType::F32, dev).unwrap();
        let gs = out.backward_with(&dy).unwrap();
        let da = f32s(gs.get(&alpha).unwrap());
        assert!(da.iter().all(|&v| v == 0.0), "zero-dim {b}x{c}x{h}x{w} poisoned d_alpha: {da:?}");
        let dg = f32s(gs.get(&gate).unwrap());
        assert!(dg.iter().all(|&v| v == 0.0), "zero-dim {b}x{c}x{h}x{w} poisoned d_gate: {dg:?}");
    }
}
