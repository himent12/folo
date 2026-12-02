//! Multi-group GPU optimizer coalescing, cross-group aliasing, AGC, cautious optimizers, deferred AMP unscale/clip,
//! mixed-step AdamW, and GPU AMP layer parity tests.

use super::*;

#[test]
fn multi_group_coalesced_gpu_sgd_and_adamw_match_cpu() {
    let dev = gpu!();
    let mut rng = Rng::seed(2026);
    let shapes: [&[usize]; 6] = [&[8, 4, 3, 3], &[4, 4, 1, 1], &[8], &[4], &[8], &[4]];
    let init: Vec<Tensor> = shapes.iter().map(|s| Tensor::randn(*s, 0.0, 0.5, &mut rng)).collect();

    for kind in [OptimKind::Sgd, OptimKind::AdamW] {
        let mk_ps = |d: Device| -> Vec<Tensor> {
            init.iter()
                .map(|t| to_gpu_leaf(&Tensor::from_vec(f32s(t), t.shape().clone()).unwrap(), d))
                .collect()
        };
        let (cpu_ps, gpu_ps) = (mk_ps(Device::Cpu), mk_ps(dev));
        let mk_opt = |ps: &[Tensor]| -> Box<dyn Optimizer> {
            let gs = vec![
                ParamGroup::new("decay", vec![("w0".into(), ps[0].clone()), ("w1".into(), ps[1].clone())])
                    .lr(0.02)
                    .momentum(0.9)
                    .weight_decay(5e-4),
                ParamGroup::new("bn", vec![("bn0".into(), ps[2].clone()), ("bn1".into(), ps[3].clone())])
                    .lr(0.02)
                    .momentum(0.9),
                ParamGroup::new("bias", vec![("b0".into(), ps[4].clone()), ("b1".into(), ps[5].clone())])
                    .lr(0.02)
                    .momentum(0.9),
            ];
            match kind {
                OptimKind::Sgd => Box::new(Sgd::new(gs).unwrap()),
                OptimKind::AdamW => Box::new(AdamW::new(gs).unwrap()),
                OptimKind::MuSgd => unreachable!(),
            }
        };
        let (mut opt_c, mut opt_g) = (mk_opt(&cpu_ps), mk_opt(&gpu_ps));
        for _ in 0..3 {
            let (gc, gg) = paired_grads(&cpu_ps, &gpu_ps, dev, |_, cp| {
                Some(Tensor::randn(cp.shape().clone(), 0.0, 0.2, &mut rng))
            });
            opt_c.step(&gc).unwrap();
            opt_g.step(&gg).unwrap();
        }
        assert_eq!(cpu_ps.len(), gpu_ps.len());
        for (i, (cp, gp)) in cpu_ps.iter().zip(&gpu_ps).enumerate() {
            close(gp, cp, 1e-5, 1e-5, &format!("{kind:?} param {i}"));
        }
    }
}

fn run_two_group_alias_sgd(
    dev: Device,
    p0_c: Tensor,
    p1_c: Tensor,
    g0: Tensor,
    cautious_g0: bool,
    label: &str,
) {
    let (p0_g, p1_g) = (to_gpu_leaf(&p0_c, dev), to_gpu_leaf(&p1_c, dev));
    let mk = |p0: &Tensor, p1: &Tensor| {
        Sgd::new(vec![
            ParamGroup::new("bn", vec![("p0".into(), p0.clone())])
                .lr(0.1)
                .momentum(0.0)
                .cautious(cautious_g0),
            ParamGroup::new("bias", vec![("p1".into(), p1.clone())]).lr(0.1).momentum(0.0),
        ])
        .unwrap()
    };
    let (mut opt_c, mut opt_g) = (mk(&p0_c, &p1_c), mk(&p0_g, &p1_g));
    let (mut gc, mut gg) = (Grads::default(), Grads::default());
    gc.insert(&p0_c, g0.clone());
    gc.insert(&p1_c, p0_c.detach());
    gg.insert(&p0_g, to_dev(&g0, dev));
    gg.insert(&p1_g, p0_g.detach());
    opt_c.step(&gc).unwrap();
    opt_g.step(&gg).unwrap();
    close(&p0_g, &p0_c, 1e-6, 1e-6, &format!("{label} p0"));
    close(&p1_g, &p1_c, 1e-6, 1e-6, &format!("{label} p1"));
}

#[test]
fn multi_group_gpu_cross_group_alias_falls_back_cleanly() {
    let dev = gpu!();
    run_two_group_alias_sgd(
        dev,
        Tensor::from_slice(&[1.0f32, 2.0, 3.0, 4.0], [4]).unwrap().requires_grad_(),
        Tensor::from_slice(&[5.0f32, 6.0, 7.0, 8.0], [4]).unwrap().requires_grad_(),
        Tensor::from_slice(&[0.5f32, -0.5, 1.0, -1.0], [4]).unwrap(),
        false,
        "cross-alias",
    );
}

#[test]
fn agc_gpu_parity() {
    let dev = gpu!();
    let mut rng = Rng::seed(2027);
    let w_cpu = Tensor::rand_uniform([4, 3, 3, 3], -1.0, 1.0, &mut rng);
    let g_cpu = Tensor::rand_uniform([4, 3, 3, 3], -5.0, 5.0, &mut rng);
    let (w_gpu, g_gpu) = (to_dev(&w_cpu, dev), to_dev(&g_cpu, dev));
    assert_eq!(
        clip_grad_agc_tensor(&w_cpu, &g_cpu, 0.01, 1e-3).unwrap(),
        clip_grad_agc_tensor(&w_gpu, &g_gpu, 0.01, 1e-3).unwrap()
    );
    assert_eq!((g_gpu.device(), f32s(&g_gpu)), (dev, f32s(&g_cpu)));
}

#[test]
fn cautious_optim_gpu_parity_and_large_cross_group_alias_order() {
    let dev = gpu!();
    let init = [1.0f32, -2.0, 0.5, 3.0, -1.5, 2.5];
    let gs = [
        [2.0f32, -2.0, 3.0, -1.0, 1.5, -2.5],
        [0.4f32, 0.2, 0.8, 0.3, -0.1, -0.5],
        [-0.05f32, 0.05, -0.05, 0.05, -0.05, 0.05],
    ];
    for mode in 0..3 {
        let p_c = Tensor::from_slice(&init, [2, 3]).unwrap().requires_grad_();
        let p_g = to_gpu_leaf(&p_c, dev);
        let mk_opt = |p: &Tensor| -> Box<dyn Optimizer> {
            let g = ParamGroup::new("decay", vec![("w".into(), p.clone())])
                .lr(0.05)
                .momentum(0.9)
                .weight_decay(0.02)
                .nesterov(false)
                .cautious(true);
            let g = if mode == 2 { g.decoupled_wd(true).cautious_wd(true) } else { g };
            if mode == 0 {
                Box::new(AdamW::new(vec![g]).unwrap())
            } else {
                Box::new(Sgd::new(vec![g]).unwrap())
            }
        };
        let (mut opt_c, mut opt_g) = (mk_opt(&p_c), mk_opt(&p_g));
        for g in &gs {
            let gt = Tensor::from_slice(g, [2, 3]).unwrap();
            let (gc, gg) =
                paired_grads(std::slice::from_ref(&p_c), std::slice::from_ref(&p_g), dev, |_, _| {
                    Some(gt.clone())
                });
            opt_c.step(&gc).unwrap();
            opt_g.step(&gg).unwrap();
            close(&p_g, &p_c, 1e-5, 1e-5, &format!("cautious mode {mode}"));
        }
    }

    let n = 40_000usize;
    let v0: Vec<f32> = (0..n).map(|i| ((i % 7) as f32 - 3.0) * 0.25).collect();
    let v1: Vec<f32> = (0..n).map(|i| ((i % 5) as f32 - 2.0) * 0.3).collect();
    let g0: Vec<f32> = (0..n).map(|i| if i % 2 == 0 { 0.5 } else { -0.5 }).collect();
    run_two_group_alias_sgd(
        dev,
        Tensor::from_vec(v0, [n]).unwrap().requires_grad_(),
        Tensor::from_vec(v1, [n]).unwrap().requires_grad_(),
        Tensor::from_vec(g0, [n]).unwrap(),
        true,
        "large cautious cross-alias",
    );
}

#[test]
fn deferred_unscale_clip_and_live_finite_probe_match_sync() {
    use folo_nn::LiveFiniteCheck;
    let dev = gpu!();
    let ctx = folo_gpu::context_for(dev).expect("gpu context");
    let mut rng = Rng::seed(2028);
    let shapes: [&[usize]; 3] = [&[16, 8, 3, 3], &[16], &[40, 7]];
    let inv = 1.0f32 / 65536.0;

    let build_acc = |passes: usize, poison: Option<f32>, rng: &mut Rng| -> (Vec<Tensor>, GradAccumulator) {
        let ps: Vec<Tensor> = shapes.iter().map(|s| gpu_zeros(s, dev).requires_grad_()).collect();
        let mut acc = GradAccumulator::new(&ps);
        for pass in 0..passes {
            let mut grads = Grads::default();
            assert_eq!(ps.len(), shapes.len());
            for (i, (p, s)) in ps.iter().zip(&shapes).enumerate() {
                let mut host = f32s(&Tensor::randn(*s, 0.0, 2e4, rng));
                if pass + 1 == passes
                    && i == 2
                    && let Some(bad) = poison
                {
                    host[11] = bad;
                }
                grads.insert(p, to_dev(&Tensor::from_vec(host, *s).unwrap(), dev));
            }
            acc.add_owned(grads).unwrap();
        }
        (ps, acc)
    };
    let dl_finite = |t: &Tensor| {
        folo_gpu::download_deferred(&ctx, t).unwrap().finish().unwrap().item::<f32>().unwrap().is_finite()
    };
    let dl_u32 = |t: &Tensor| {
        folo_gpu::download_deferred(&ctx, t).unwrap().finish().unwrap().to_vec::<u32>().unwrap()[0]
    };
    let run_deferred_clip = |acc: &mut GradAccumulator, max_norm: f64| -> bool {
        let plan = acc.unscale_clip_device_prepare(inv, max_norm).unwrap().expect("gpu plan");
        let dl = folo_gpu::download_deferred(&ctx, plan.finite_scalar()).unwrap();
        plan.apply().unwrap();
        ctx.flush();
        dl.finish().unwrap().item::<f32>().unwrap().is_finite()
    };

    let empty_ps: Vec<Tensor> = shapes.iter().map(|s| gpu_zeros(s, dev).requires_grad_()).collect();
    let mut empty_acc = GradAccumulator::new(&empty_ps);
    assert!(empty_acc.unscale_clip_device_prepare(inv, 10.0).unwrap().is_none());
    assert!(empty_acc.unscale_prepare_device(inv).unwrap().is_none());
    let (_, mut nan_norm_acc) = build_acc(1, None, &mut rng);
    assert!(nan_norm_acc.unscale_clip_device_prepare(inv, f64::NAN).unwrap().is_none());
    assert!(nan_norm_acc.unscale_clip_device_prepare(inv, 0.0).unwrap().is_none());

    for (passes, max_norm) in [(1, 1.0), (1, 1e9), (3, 1.0)] {
        let (ps_sync, mut acc_sync) = build_acc(passes, None, &mut Rng::seed(3100 + passes as u64));
        let (ps_def, mut acc_def) = build_acc(passes, None, &mut Rng::seed(3100 + passes as u64));
        assert!(
            acc_sync.unscale_clip(inv, max_norm).unwrap() && run_deferred_clip(&mut acc_def, max_norm),
            "passes={passes} max_norm={max_norm}"
        );
        assert_eq!(ps_sync.len(), ps_def.len());
        for (a, b) in ps_sync.iter().zip(&ps_def) {
            assert_bits_eq(acc_sync.grad(a).unwrap(), acc_def.grad(b).unwrap(), "deferred clip mismatch");
        }
    }

    for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        let (_, mut acc) = build_acc(2, Some(bad), &mut rng);
        assert!(!run_deferred_clip(&mut acc, 10.0), "missed {bad} with clip");
        let (_, mut acc0) = build_acc(2, Some(bad), &mut rng);
        assert_ne!(dl_u32(&acc0.unscale_prepare_device(inv).unwrap().expect("gpu flag")), 0, "missed {bad}");
    }

    let (ps_sync, mut acc_sync) = build_acc(2, None, &mut Rng::seed(3200));
    let (ps_def, mut acc_def) = build_acc(2, None, &mut Rng::seed(3200));
    assert!(acc_sync.unscale_clip(inv, 0.0).unwrap());
    assert_eq!(dl_u32(&acc_def.unscale_prepare_device(inv).unwrap().expect("gpu flag")), 0);
    assert_eq!(ps_sync.len(), ps_def.len());
    for (a, b) in ps_sync.iter().zip(&ps_def) {
        assert_bits_eq(acc_sync.grad(a).unwrap(), acc_def.grad(b).unwrap(), "unscale no-clip");
    }

    let mut m = Sequential::new().push(BatchNorm2d::new(3)).push(BatchNorm2d::new(4));
    m.to_device(dev).unwrap();
    let snap = RunningStats::capture_training(&m).unwrap();
    let probe = || match snap.prepare_live_finite_check().unwrap() {
        LiveFiniteCheck::DeviceScalar(s) => dl_finite(&s),
        _ => panic!("expected GPU DeviceScalar"),
    };
    assert!(probe());
    for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        {
            let _g = no_grad();
            m.named_buffers().into_iter().nth(2).unwrap().1.fill_assign(bad).unwrap();
        }
        assert!(!probe(), "probe missed {bad}");
        snap.restore().unwrap();
    }
    m.eval();
    assert!(matches!(
        RunningStats::capture_training(&m).unwrap().prepare_live_finite_check().unwrap(),
        LiveFiniteCheck::Ready(true)
    ));
}

#[test]
fn mixed_step_adamw_gpu_coalescing_alias_and_preflight() {
    let dev = gpu!();
    let mut rng = Rng::seed(2029);
    let init: Vec<Tensor> =
        [32, 32, 16, 16].iter().map(|&n| Tensor::randn([n], 0.0, 0.5, &mut rng)).collect();
    let mk_ps = |d: Device| -> Vec<Tensor> {
        init.iter().map(|t| to_gpu_leaf(&Tensor::from_vec(f32s(t), t.shape().clone()).unwrap(), d)).collect()
    };
    let (cpu_ps, gpu_ps) = (mk_ps(Device::Cpu), mk_ps(dev));
    let mk_adam = |ps: &[Tensor]| {
        AdamW::new(vec![
            ParamGroup::new("decay", vec![("bb_w".into(), ps[0].clone()), ("hd_w".into(), ps[1].clone())])
                .lr(0.01)
                .momentum(0.9)
                .weight_decay(0.02),
            ParamGroup::new("bias", vec![("bb_b".into(), ps[2].clone()), ("hd_b".into(), ps[3].clone())])
                .lr(0.01)
                .momentum(0.9),
        ])
        .unwrap()
    };
    let (mut opt_c, mut opt_g) = (mk_adam(&cpu_ps), mk_adam(&gpu_ps));
    for s in 0..25 {
        let (gc, gg) = paired_grads(&cpu_ps, &gpu_ps, dev, |i, cp| {
            (!(s < 20 && (i == 0 || i == 2))).then(|| Tensor::randn(cp.shape().clone(), 0.0, 0.2, &mut rng))
        });
        opt_c.step(&gc).unwrap();
        opt_g.step(&gg).unwrap();
    }
    assert_eq!((opt_g.param_step(0, 0), opt_g.param_step(0, 1)), (Some(5), Some(25)));
    assert_eq!(cpu_ps.len(), gpu_ps.len());
    for (i, (cp, gp)) in cpu_ps.iter().zip(&gpu_ps).enumerate() {
        close(gp, cp, 1e-5, 1e-5, &format!("mixed-step AdamW param {i}"));
    }

    let (before_p0, before_m0) = (f32s(&gpu_ps[0]), f32s(opt_g.moments(0, 0).unwrap().0));
    let mut bad = Grads::default();
    bad.insert(&gpu_ps[0], to_dev(&Tensor::ones([32]), dev));
    bad.insert(&gpu_ps[1], to_dev(&Tensor::ones([7]), dev));
    assert!(opt_g.step(&bad).is_err());
    assert_eq!(
        (f32s(&gpu_ps[0]), f32s(opt_g.moments(0, 0).unwrap().0), opt_g.step_count(), opt_g.param_step(0, 0)),
        (before_p0, before_m0, 25, Some(5))
    );

    let a_c = [
        Tensor::from_slice(&[1.0f32, 2.0, 3.0, 4.0], [4]).unwrap().requires_grad_(),
        Tensor::from_slice(&[5.0f32, 6.0, 7.0, 8.0], [4]).unwrap().requires_grad_(),
        Tensor::from_slice(&[-1.0f32, 0.5, -0.5, 2.0], [4]).unwrap().requires_grad_(),
    ];
    let a_g: Vec<Tensor> = a_c.iter().map(|t| to_gpu_leaf(t, dev)).collect();
    let mk_alias = |ps: &[Tensor]| {
        AdamW::new(vec![
            ParamGroup::new("g0", vec![("p0".into(), ps[0].clone()), ("p1".into(), ps[1].clone())])
                .lr(0.05)
                .momentum(0.9),
            ParamGroup::new("g1", vec![("p2".into(), ps[2].clone())]).lr(0.05).momentum(0.9),
        ])
        .unwrap()
    };
    let (mut ac, mut ag) = (mk_alias(&a_c), mk_alias(&a_g));
    let g_step = Tensor::from_slice(&[0.5f32, -0.5, 1.0, -1.0], [4]).unwrap();
    let (gc0, gg0) = paired_grads(&a_c[1..2], &a_g[1..2], dev, |_, _| Some(g_step.clone()));
    ac.step(&gc0).unwrap();
    ag.step(&gg0).unwrap();
    let (mut gc1, mut gg1) = paired_grads(&a_c[0..2], &a_g[0..2], dev, |_, _| Some(g_step.clone()));
    gc1.insert(&a_c[2], a_c[0].detach());
    gg1.insert(&a_g[2], a_g[0].detach());
    ac.step(&gc1).unwrap();
    ag.step(&gg1).unwrap();
    for i in 0..3 {
        close(&a_g[i], &a_c[i], 1e-5, 1e-5, &format!("mixed-step alias p{i}"));
    }
}

#[test]
fn amp_linear_bias_batchnorm_eval_and_conv_bn_act_gpu() {
    use folo_core::autocast;
    let dev = gpu!();
    if !folo_core::backend::computes_f16(dev) {
        eprintln!("note: skipping GPU AMP test, adapter has no shader-f16");
        return;
    }
    let to_f16 = |t: &Tensor| to_dev(t, dev).to_dtype(DType::F16).unwrap();
    let in_amp = |f: &dyn Fn() -> Tensor| {
        let _a = autocast();
        f()
    };

    // 1. `Linear::bias` under AMP: scaled F16 upstream grad 8192 across 16 rows sums to 131_072 (> f16::MAX).
    let lin = Linear::from_tensors(
        to_gpu_leaf(&Tensor::full([4, 4], 0.25f32), dev),
        Some(gpu_zeros(&[4], dev).requires_grad_()),
    )
    .unwrap();
    let x = to_f16(&Tensor::ones([16, 4])).detach().requires_grad_();
    let g_up = to_f16(&Tensor::full([16, 4], 8192.0f32));
    let y = in_amp(&|| lin.forward(&x).unwrap());
    assert_eq!(y.dtype(), DType::F16);
    let grads = y.backward_with(&g_up).unwrap();
    for t in [lin.bias.as_ref().unwrap(), &lin.weight] {
        let gt = grads.get(t).unwrap();
        assert_eq!(gt.dtype(), DType::F32);
        assert!(f32s(gt).iter().all(|&v| v.is_finite() && (v - 131_072.0).abs() < 1e-1));
    }
    let gx = grads.get(&x).unwrap();
    assert_eq!(gx.dtype(), DType::F16);
    assert!(f32s(&gx.to_dtype(DType::F32).unwrap()).iter().all(|&v| (v - 8192.0).abs() < 1.0));

    let lin_no_b =
        Linear::from_tensors(to_gpu_leaf(&Tensor::full([4, 4], 0.25f32), dev), Some(gpu_zeros(&[4], dev)))
            .unwrap();
    let g2 = in_amp(&|| lin_no_b.forward(&x).unwrap()).backward_with(&g_up).unwrap();
    assert!(g2.get(lin_no_b.bias.as_ref().unwrap()).is_none() && g2.get(&x).is_some());

    let lin_only_b = Linear::from_tensors(
        to_dev(&Tensor::full([4, 4], 0.25f32), dev),
        Some(gpu_zeros(&[4], dev).requires_grad_()),
    )
    .unwrap();
    let x_ng = x.detach();
    let g3 = in_amp(&|| lin_only_b.forward(&x_ng).unwrap()).backward_with(&g_up).unwrap();
    assert!(
        g3.get(&x_ng).is_none()
            && f32s(g3.get(lin_only_b.bias.as_ref().unwrap()).unwrap()) == vec![131_072.0; 4]
    );

    // 2. `BatchNorm2d` eval mode on GPU with F16 input + F32 master params & scaled grad > 65504.
    let mut rng = Rng::seed(2029);
    let mut bn = BatchNorm2d::new(3);
    randomize_bn(&bn, 3, &mut rng);
    bn.eval();
    bn.to_device(dev).unwrap();
    let xb_f32 = to_dev(
        &Tensor::randn([2, 3, 2, 4], 0.3, 1.0, &mut rng)
            .to_dtype(DType::F16)
            .unwrap()
            .to_dtype(DType::F32)
            .unwrap(),
        dev,
    );
    let xb16 = xb_f32.to_dtype(DType::F16).unwrap().detach().requires_grad_();
    let (yb16, yb32) = (bn.forward(&xb16).unwrap(), bn.forward(&xb_f32).unwrap());
    assert_eq!(yb16.dtype(), DType::F16);
    close(&yb16.to_dtype(DType::F32).unwrap(), &yb32, 2e-3, 2e-3, "bn eval f16");
    let bgrads = yb16.backward_with(&to_f16(&Tensor::full([2, 3, 2, 4], 8192.0f32))).unwrap();
    let (b_db, b_dw) = (bgrads.get(&bn.bias).unwrap(), bgrads.get(&bn.weight).unwrap());
    assert_eq!(
        (b_db.dtype(), b_dw.dtype(), bgrads.get(&xb16).unwrap().dtype()),
        (DType::F32, DType::F32, DType::F16)
    );
    assert!(
        f32s(b_dw).iter().all(|v| v.is_finite()) && f32s(b_db).iter().all(|&v| (v - 131_072.0).abs() < 1e-1)
    );

    // 3. Frozen / eval `ConvBnAct` (`forward` and `forward_cat`) under `autocast()` natively produces F16.
    let mut cba = ConvBnAct::new(8, 6, 1, 1, 1, Activation::Silu, &mut rng);
    cba.eval();
    cba.to_device(dev).unwrap();
    cba.parameters().into_iter().for_each(|p| p.set_requires_grad(false));
    let (xa, xb) = (
        to_dev(&Tensor::randn([1, 4, 6, 6], 0.0, 1.0, &mut rng), dev),
        to_dev(&Tensor::randn([1, 4, 6, 6], 0.0, 1.0, &mut rng), dev),
    );
    let xcat = Tensor::cat(&[&xa, &xb], 1).unwrap();
    let want_f32 = cba.forward(&xcat).unwrap();
    let (got_fwd, got_cat) =
        (in_amp(&|| cba.forward(&xcat).unwrap()), in_amp(&|| cba.forward_cat(&[&xa, &xb]).unwrap()));
    assert_eq!((got_fwd.dtype(), got_cat.dtype()), (DType::F16, DType::F16));
    close(&got_fwd.to_dtype(DType::F32).unwrap(), &want_f32, 2e-2, 2e-2, "conv_bn_act eval autocast");
    close(&got_cat.to_dtype(DType::F32).unwrap(), &want_f32, 2e-2, 2e-2, "conv_bn_act cat eval autocast");
}

#[test]
fn global_grad_norm_mixed_empty_cpu_and_gpu_uses_host_f64() {
    let dev = gpu!();
    let p_cpu = Tensor::zeros([0]).requires_grad_();
    let p_gpu = gpu_zeros(&[2], dev).requires_grad_();
    let small = 2.0f32.powi(-12);
    let mut grads = Grads::default();
    grads.insert(&p_cpu, Tensor::zeros([0]));
    grads.insert(&p_gpu, to_dev(&Tensor::from_slice(&[1.0f32, small], [2]).unwrap(), dev));

    let got = global_grad_norm(&[p_cpu, p_gpu], &grads).unwrap();
    let want = (1.0f64 + (small as f64) * (small as f64)).sqrt();
    assert_eq!(got.to_bits(), want.to_bits(), "got {got:?} != host f64 {want:?}");
    assert_ne!(got, 1.0, "must not round to f32 GPU norm 1.0");
}
