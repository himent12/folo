//! Multi-group GPU optimizer coalescing, cross-group aliasing, AGC, cautious optimizers, deferred AMP unscale/clip,
//! mixed-step AdamW, and GPU AMP layer parity tests.

use super::*;

fn run_alias_sgd(dev: Device, p0_c: Tensor, p1_c: Tensor, g0: Tensor, cautious_g0: bool, label: &str) {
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
    let (mut oc, mut og) = (mk(&p0_c, &p1_c), mk(&p0_g, &p1_g));
    let (mut gc, mut gg) = (Grads::default(), Grads::default());
    gc.insert(&p0_c, g0.clone());
    gc.insert(&p1_c, p0_c.detach());
    gg.insert(&p0_g, to_dev(&g0, dev));
    gg.insert(&p1_g, p0_g.detach());
    oc.step(&gc).unwrap();
    og.step(&gg).unwrap();
    close(&p0_g, &p0_c, 1e-6, 1e-6, &format!("{label} p0"));
    close(&p1_g, &p1_c, 1e-6, 1e-6, &format!("{label} p1"));
}

#[test]
fn multi_group_coalescing_alias_agc_and_cautious_gpu_parity() {
    let dev = gpu!();
    let mut rng = Rng::seed(2026);
    let shapes: [&[usize]; 6] = [&[8, 4, 3, 3], &[4, 4, 1, 1], &[8], &[4], &[8], &[4]];
    let init: Vec<Tensor> = shapes.iter().map(|s| Tensor::randn(*s, 0.0, 0.5, &mut rng)).collect();
    for kind in [OptimKind::Sgd, OptimKind::AdamW] {
        let mk_ps = |d: Device| {
            init.iter()
                .map(|t| to_gpu_leaf(&Tensor::from_vec(f32s(t), t.shape().clone()).unwrap(), d))
                .collect::<Vec<_>>()
        };
        let (cp, gp) = (mk_ps(Device::Cpu), mk_ps(dev));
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
            if kind == OptimKind::Sgd {
                Box::new(Sgd::new(gs).unwrap())
            } else {
                Box::new(AdamW::new(gs).unwrap())
            }
        };
        let (mut oc, mut og) = (mk_opt(&cp), mk_opt(&gp));
        for _ in 0..3 {
            let (gc, gg) = paired_grads(&cp, &gp, dev, |_, p| {
                Some(Tensor::randn(p.shape().clone(), 0.0, 0.2, &mut rng))
            });
            oc.step(&gc).unwrap();
            og.step(&gg).unwrap();
        }
        for (i, (c, g)) in cp.iter().zip(&gp).enumerate() {
            close(g, c, 1e-5, 1e-5, &format!("{kind:?}[{i}]"));
        }
    }

    run_alias_sgd(
        dev,
        Tensor::from_slice(&[1.0f32, 2.0, 3.0, 4.0], [4]).unwrap().requires_grad_(),
        Tensor::from_slice(&[5.0f32, 6.0, 7.0, 8.0], [4]).unwrap().requires_grad_(),
        Tensor::from_slice(&[0.5f32, -0.5, 1.0, -1.0], [4]).unwrap(),
        false,
        "cross-alias",
    );

    // AGC GPU parity.
    let (wc, gc) = (
        Tensor::rand_uniform([4, 3, 3, 3], -1.0, 1.0, &mut rng),
        Tensor::rand_uniform([4, 3, 3, 3], -5.0, 5.0, &mut rng),
    );
    let (wg, gg) = (to_dev(&wc, dev), to_dev(&gc, dev));
    assert_eq!(
        clip_grad_agc_tensor(&wc, &gc, 0.01, 1e-3).unwrap(),
        clip_grad_agc_tensor(&wg, &gg, 0.01, 1e-3).unwrap()
    );
    assert_eq!((gg.device(), f32s(&gg)), (dev, f32s(&gc)));

    // Cautious optimizer GPU parity + large cross-group alias order.
    let init_c = [1.0f32, -2.0, 0.5, 3.0, -1.5, 2.5];
    let gs_c = [
        [2.0f32, -2.0, 3.0, -1.0, 1.5, -2.5],
        [0.4, 0.2, 0.8, 0.3, -0.1, -0.5],
        [-0.05, 0.05, -0.05, 0.05, -0.05, 0.05],
    ];
    for mode in 0..3 {
        let pc = Tensor::from_slice(&init_c, [2, 3]).unwrap().requires_grad_();
        let pg = to_gpu_leaf(&pc, dev);
        let mk = |p: &Tensor| -> Box<dyn Optimizer> {
            let mut g = ParamGroup::new("decay", vec![("w".into(), p.clone())])
                .lr(0.05)
                .momentum(0.9)
                .weight_decay(0.02)
                .nesterov(false)
                .cautious(true);
            if mode == 2 {
                g = g.decoupled_wd(true).cautious_wd(true);
            }
            if mode == 0 {
                Box::new(AdamW::new(vec![g]).unwrap())
            } else {
                Box::new(Sgd::new(vec![g]).unwrap())
            }
        };
        let (mut oc, mut og) = (mk(&pc), mk(&pg));
        for g in &gs_c {
            let gt = Tensor::from_slice(g, [2, 3]).unwrap();
            let (gc, gg) = paired_grads(std::slice::from_ref(&pc), std::slice::from_ref(&pg), dev, |_, _| {
                Some(gt.clone())
            });
            oc.step(&gc).unwrap();
            og.step(&gg).unwrap();
            close(&pg, &pc, 1e-5, 1e-5, &format!("cautious {mode}"));
        }
    }
    let n = 40_000usize;
    run_alias_sgd(
        dev,
        Tensor::from_vec((0..n).map(|i| ((i % 7) as f32 - 3.0) * 0.25).collect(), [n])
            .unwrap()
            .requires_grad_(),
        Tensor::from_vec((0..n).map(|i| ((i % 5) as f32 - 2.0) * 0.3).collect(), [n])
            .unwrap()
            .requires_grad_(),
        Tensor::from_vec((0..n).map(|i| if i % 2 == 0 { 0.5 } else { -0.5 }).collect(), [n]).unwrap(),
        true,
        "large cautious alias",
    );
}

#[test]
fn deferred_unscale_clip_and_live_finite_probe_match_sync() {
    let dev = gpu!();
    let ctx = folo_gpu::context_for(dev).expect("gpu context");
    let mut rng = Rng::seed(2028);
    let shapes: [&[usize]; 3] = [&[16, 8, 3, 3], &[16], &[40, 7]];
    let inv = 1.0f32 / 65536.0;

    let build_acc = |passes: usize, poison: Option<f32>, r: &mut Rng| -> (Vec<Tensor>, GradAccumulator) {
        let ps: Vec<Tensor> = shapes.iter().map(|s| gpu_zeros(s, dev).requires_grad_()).collect();
        let mut acc = GradAccumulator::new(&ps);
        for pass in 0..passes {
            let mut grads = Grads::default();
            for (i, (p, s)) in ps.iter().zip(&shapes).enumerate() {
                let mut host = f32s(&Tensor::randn(*s, 0.0, 2e4, r));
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
    let run_def = |acc: &mut GradAccumulator, max_norm: f64| -> bool {
        let plan = acc.unscale_clip_device_prepare(inv, max_norm).unwrap().expect("gpu plan");
        let dl = folo_gpu::download_deferred(&ctx, plan.finite_scalar()).unwrap();
        plan.apply().unwrap();
        ctx.flush();
        dl.finish().unwrap().item::<f32>().unwrap().is_finite()
    };

    let mut empty = GradAccumulator::new(&[gpu_zeros(&[4], dev).requires_grad_()]);
    assert!(
        empty.unscale_clip_device_prepare(inv, 10.0).unwrap().is_none()
            && empty.unscale_prepare_device(inv).unwrap().is_none()
    );
    let (_, mut nan_acc) = build_acc(1, None, &mut rng);
    assert!(
        nan_acc.unscale_clip_device_prepare(inv, f64::NAN).unwrap().is_none()
            && nan_acc.unscale_clip_device_prepare(inv, 0.0).unwrap().is_none()
    );

    for (passes, max_norm) in [(1, 1.0), (1, 1e9), (3, 1.0)] {
        let (ps_s, mut acc_s) = build_acc(passes, None, &mut Rng::seed(3100 + passes as u64));
        let (ps_d, mut acc_d) = build_acc(passes, None, &mut Rng::seed(3100 + passes as u64));
        assert!(acc_s.unscale_clip(inv, max_norm).unwrap() && run_def(&mut acc_d, max_norm));
        for (a, b) in ps_s.iter().zip(&ps_d) {
            assert_bits_eq(acc_s.grad(a).unwrap(), acc_d.grad(b).unwrap(), "deferred clip");
        }
    }
    for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        assert!(!run_def(&mut build_acc(2, Some(bad), &mut rng).1, 10.0));
        assert_ne!(
            dl_u32(&build_acc(2, Some(bad), &mut rng).1.unscale_prepare_device(inv).unwrap().expect("flag")),
            0
        );
    }
    let (ps_s, mut acc_s) = build_acc(2, None, &mut Rng::seed(3200));
    let (ps_d, mut acc_d) = build_acc(2, None, &mut Rng::seed(3200));
    assert!(
        acc_s.unscale_clip(inv, 0.0).unwrap()
            && dl_u32(&acc_d.unscale_prepare_device(inv).unwrap().expect("flag")) == 0
    );
    for (a, b) in ps_s.iter().zip(&ps_d) {
        assert_bits_eq(acc_s.grad(a).unwrap(), acc_d.grad(b).unwrap(), "unscale no-clip");
    }

    let mut m = Sequential::new().push(BatchNorm2d::new(3)).push(BatchNorm2d::new(4));
    m.to_device(dev).unwrap();
    let snap = RunningStats::capture_training(&m).unwrap();
    let probe = || match snap.prepare_live_finite_check().unwrap() {
        LiveFiniteCheck::DeviceScalar(s) => dl_finite(&s),
        _ => panic!("expected DeviceScalar"),
    };
    assert!(probe());
    for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        {
            let _g = no_grad();
            m.named_buffers().into_iter().nth(2).unwrap().1.fill_assign(bad).unwrap();
        }
        assert!(!probe());
        snap.restore().unwrap();
    }
    m.eval();
    assert!(matches!(
        RunningStats::capture_training(&m).unwrap().prepare_live_finite_check().unwrap(),
        LiveFiniteCheck::Ready(true)
    ));
}

#[test]
fn mixed_step_adamw_and_amp_layers_gpu() {
    use folo_core::autocast;
    let dev = gpu!();
    let mut rng = Rng::seed(2029);
    let init: Vec<Tensor> =
        [32, 32, 16, 16].iter().map(|&n| Tensor::randn([n], 0.0, 0.5, &mut rng)).collect();
    let mk_ps = |d: Device| {
        init.iter()
            .map(|t| to_gpu_leaf(&Tensor::from_vec(f32s(t), t.shape().clone()).unwrap(), d))
            .collect::<Vec<_>>()
    };
    let (cp, gp) = (mk_ps(Device::Cpu), mk_ps(dev));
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
    let (mut oc, mut og) = (mk_adam(&cp), mk_adam(&gp));
    for s in 0..25 {
        let (gc, gg) = paired_grads(&cp, &gp, dev, |i, p| {
            (!(s < 20 && (i == 0 || i == 2))).then(|| Tensor::randn(p.shape().clone(), 0.0, 0.2, &mut rng))
        });
        oc.step(&gc).unwrap();
        og.step(&gg).unwrap();
    }
    assert_eq!((og.param_step(0, 0), og.param_step(0, 1)), (Some(5), Some(25)));
    for (i, (c, g)) in cp.iter().zip(&gp).enumerate() {
        close(g, c, 1e-5, 1e-5, &format!("mixed-step {i}"));
    }

    let (bp0, bm0) = (f32s(&gp[0]), f32s(og.moments(0, 0).unwrap().0));
    let mut bad = Grads::default();
    bad.insert(&gp[0], to_dev(&Tensor::ones([32]), dev));
    bad.insert(&gp[1], to_dev(&Tensor::ones([7]), dev));
    assert!(og.step(&bad).is_err());
    assert_eq!(
        (f32s(&gp[0]), f32s(og.moments(0, 0).unwrap().0), og.step_count(), og.param_step(0, 0)),
        (bp0, bm0, 25, Some(5))
    );

    // Non-uniform mixed-step cross-group alias: g1's grad aliases g0's p0 while g0 has distinct per-param steps.
    let (a0, a1, a2) = (Tensor::full([8], 0.1f32), Tensor::full([8], -0.2f32), Tensor::full([8], 0.3f32));
    let (ac, ag) = (
        [a0.detach().requires_grad_(), a1.detach().requires_grad_(), a2.detach().requires_grad_()],
        [to_gpu_leaf(&a0, dev), to_gpu_leaf(&a1, dev), to_gpu_leaf(&a2, dev)],
    );
    let mk_ma = |p: &[Tensor; 3]| {
        AdamW::new(vec![
            ParamGroup::new("g0", vec![("p0".into(), p[0].clone()), ("p1".into(), p[1].clone())]).lr(0.5),
            ParamGroup::new("g1", vec![("p2".into(), p[2].clone())]).lr(0.25),
        ])
        .unwrap()
    };
    let (mut oac, mut oag) = (mk_ma(&ac), mk_ma(&ag));
    let mut g_seed_c = Grads::default();
    g_seed_c.insert(&ac[1], Tensor::full([8], 0.4f32));
    let mut g_seed_g = Grads::default();
    g_seed_g.insert(&ag[1], to_dev(&Tensor::full([8], 0.4f32), dev));
    oac.step(&g_seed_c).unwrap();
    oag.step(&g_seed_g).unwrap();
    assert_eq!((oag.param_step(0, 0), oag.param_step(0, 1)), (Some(0), Some(1)));
    let (mut g_al_c, mut g_al_g) = (Grads::default(), Grads::default());
    g_al_c.insert(&ac[0], Tensor::full([8], 1.0f32));
    g_al_c.insert(&ac[1], Tensor::full([8], -0.3f32));
    g_al_c.insert(&ac[2], ac[0].clone());
    g_al_g.insert(&ag[0], to_dev(&Tensor::full([8], 1.0f32), dev));
    g_al_g.insert(&ag[1], to_dev(&Tensor::full([8], -0.3f32), dev));
    g_al_g.insert(&ag[2], ag[0].clone());
    oac.step(&g_al_c).unwrap();
    oag.step(&g_al_g).unwrap();
    assert!(f32s(&ag[0])[0] < 0.0, "p0 write must flip sign of aliased grad");
    for i in 0..3 {
        close(&ag[i], &ac[i], 1e-5, 1e-5, &format!("mixed-step alias {i}"));
    }

    // Mixed empty CPU + GPU global_grad_norm uses host f64.
    let (p_cpu, p_gpu) = (Tensor::zeros([0]).requires_grad_(), gpu_zeros(&[2], dev).requires_grad_());
    let small = 2.0f32.powi(-12);
    let mut mg = Grads::default();
    mg.insert(&p_cpu, Tensor::zeros([0]));
    mg.insert(&p_gpu, to_dev(&Tensor::from_slice(&[1.0f32, small], [2]).unwrap(), dev));
    let got = global_grad_norm(&[p_cpu, p_gpu], &mg).unwrap();
    assert_eq!(got.to_bits(), (1.0f64 + (small as f64).powi(2)).sqrt().to_bits());

    if !folo_core::backend::computes_f16(dev) {
        return;
    }
    let to_f16 = |t: &Tensor| to_dev(t, dev).to_dtype(DType::F16).unwrap();
    let in_amp = |f: &dyn Fn() -> Tensor| {
        let _a = autocast();
        f()
    };

    // Linear::bias under AMP + cached F16 shadow invalidation on in-place update.
    let lin = Linear::from_tensors(
        to_gpu_leaf(&Tensor::full([4, 4], 0.25f32), dev),
        Some(gpu_zeros(&[4], dev).requires_grad_()),
    )
    .unwrap();
    let (x, g_up) =
        (to_f16(&Tensor::ones([16, 4])).detach().requires_grad_(), to_f16(&Tensor::full([16, 4], 8192.0f32)));
    let y = in_amp(&|| lin.forward(&x).unwrap());
    assert_eq!(y.dtype(), DType::F16);
    let grads = y.backward_with(&g_up).unwrap();
    for t in [lin.bias.as_ref().unwrap(), &lin.weight] {
        let gt = grads.get(t).unwrap();
        assert!(gt.dtype() == DType::F32 && f32s(gt).iter().all(|&v| (v - 131_072.0).abs() < 1e-1));
    }
    assert_eq!(grads.get(&x).unwrap().dtype(), DType::F16);

    let x_ng = x.detach();
    let y_pre = in_amp(&|| lin.forward(&x_ng).unwrap()).to_dtype(DType::F32).unwrap();
    {
        let _g = no_grad();
        lin.bias
            .as_ref()
            .unwrap()
            .add_assign(&Tensor::full_with([4], 10.0, DType::F32, dev).unwrap())
            .unwrap();
    }
    let y_post = in_amp(&|| lin.forward(&x_ng).unwrap()).to_dtype(DType::F32).unwrap();
    assert!(f32s(&y_pre).iter().zip(&f32s(&y_post)).all(|(a, b)| ((b - a) - 10.0).abs() < 5e-2));

    // Partial requires_grad AMP Linear backward: frozen bias (lin_no_b) and bias-only (lin_only_b).
    let lin_no_b =
        Linear::from_tensors(to_gpu_leaf(&Tensor::full([4, 4], 0.25f32), dev), Some(gpu_zeros(&[4], dev)))
            .unwrap();
    let g_nb = in_amp(&|| lin_no_b.forward(&x).unwrap()).backward_with(&g_up).unwrap();
    assert!(g_nb.get(lin_no_b.bias.as_ref().unwrap()).is_none() && g_nb.get(&lin_no_b.weight).is_some());
    let lin_only_b = Linear::from_tensors(
        to_dev(&Tensor::full([4, 4], 0.25f32), dev),
        Some(gpu_zeros(&[4], dev).requires_grad_()),
    )
    .unwrap();
    let g_ob = in_amp(&|| lin_only_b.forward(&x_ng).unwrap()).backward_with(&g_up).unwrap();
    let gb_only = g_ob.get(lin_only_b.bias.as_ref().unwrap()).unwrap();
    assert!(
        g_ob.get(&lin_only_b.weight).is_none()
            && gb_only.dtype() == DType::F32
            && f32s(gb_only).iter().all(|&v| (v - 131_072.0).abs() < 1e-1)
    );

    // BatchNorm2d eval F16 input + F32 master params, and frozen ConvBnAct (forward & forward_cat).
    let mut bn = BatchNorm2d::new(3);
    randomize_bn(&bn, 3, &mut rng);
    bn.eval();
    bn.to_device(dev).unwrap();
    let xb32 = to_dev(
        &Tensor::randn([2, 3, 2, 4], 0.3, 1.0, &mut rng)
            .to_dtype(DType::F16)
            .unwrap()
            .to_dtype(DType::F32)
            .unwrap(),
        dev,
    );
    let xb16 = xb32.to_dtype(DType::F16).unwrap().detach().requires_grad_();
    let (yb16, yb32) = (bn.forward(&xb16).unwrap(), bn.forward(&xb32).unwrap());
    assert_eq!(yb16.dtype(), DType::F16);
    close(&yb16.to_dtype(DType::F32).unwrap(), &yb32, 2e-3, 2e-3, "bn eval f16");
    let bg = yb16.backward_with(&to_f16(&Tensor::full([2, 3, 2, 4], 8192.0f32))).unwrap();
    let (bdb, bdw) = (bg.get(&bn.bias).unwrap(), bg.get(&bn.weight).unwrap());
    assert_eq!(
        (bdb.dtype(), bdw.dtype(), bg.get(&xb16).unwrap().dtype()),
        (DType::F32, DType::F32, DType::F16)
    );
    assert!(
        f32s(bdw).iter().all(|v| v.is_finite()) && f32s(bdb).iter().all(|&v| (v - 131_072.0).abs() < 1e-1)
    );

    let mut cba = ConvBnAct::new(8, 6, 1, 1, 1, Activation::Silu, &mut rng);
    cba.eval();
    cba.to_device(dev).unwrap();
    cba.parameters().into_iter().for_each(|p| p.set_requires_grad(false));
    let (xa, xb) = (
        to_dev(&Tensor::randn([1, 4, 6, 6], 0.0, 1.0, &mut rng), dev),
        to_dev(&Tensor::randn([1, 4, 6, 6], 0.0, 1.0, &mut rng), dev),
    );
    let want = cba.forward(&Tensor::cat(&[&xa, &xb], 1).unwrap()).unwrap();
    let (gf, gc) = (
        in_amp(&|| cba.forward(&Tensor::cat(&[&xa, &xb], 1).unwrap()).unwrap()),
        in_amp(&|| cba.forward_cat(&[&xa, &xb]).unwrap()),
    );
    assert_eq!((gf.dtype(), gc.dtype()), (DType::F16, DType::F16));
    close(&gf.to_dtype(DType::F32).unwrap(), &want, 2e-2, 2e-2, "cba fwd");
    close(&gc.to_dtype(DType::F32).unwrap(), &want, 2e-2, 2e-2, "cba cat");
}
