//! Multi-group GPU optimizer coalescing (`step_many`) and cross-group alias fallback tests.

use super::*;

#[test]
fn multi_group_coalesced_gpu_sgd_and_adamw_match_cpu() {
    let dev = gpu!();
    let mut rng = Rng::seed(2026);
    let shapes: [&[usize]; 6] = [&[8, 4, 3, 3], &[4, 4, 1, 1], &[8], &[4], &[8], &[4]];
    let init: Vec<Vec<f32>> = shapes
        .iter()
        .map(|s| Tensor::randn(s.to_vec(), 0.0, 0.5, &mut rng).to_vec::<f32>().unwrap())
        .collect();

    for kind in [OptimKind::Sgd, OptimKind::AdamW] {
        let mk_ps = |d: Device| -> Vec<Tensor> {
            shapes
                .iter()
                .zip(&init)
                .map(|(s, v)| {
                    Tensor::from_vec(v.clone(), s.to_vec())
                        .unwrap()
                        .to_device(d)
                        .unwrap()
                        .detach()
                        .requires_grad_()
                })
                .collect()
        };
        let cpu_ps = mk_ps(Device::Cpu);
        let gpu_ps = mk_ps(dev);
        // Groups 1 ("bn") and 2 ("bias") share identical OptimStep (lr, momentum, wd = 0) so step_many
        // coalesces them into one GPU optimizer_step_many_ batch, while group 0 ("decay") has wd > 0.
        let mk_groups = |ps: &[Tensor]| {
            vec![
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
            ]
        };
        let (mut opt_c, mut opt_g): (Box<dyn Optimizer>, Box<dyn Optimizer>) = match kind {
            OptimKind::Sgd => (
                Box::new(Sgd::new(mk_groups(&cpu_ps)).unwrap()),
                Box::new(Sgd::new(mk_groups(&gpu_ps)).unwrap()),
            ),
            OptimKind::AdamW => (
                Box::new(AdamW::new(mk_groups(&cpu_ps)).unwrap()),
                Box::new(AdamW::new(mk_groups(&gpu_ps)).unwrap()),
            ),
            OptimKind::MuSgd => unreachable!(),
        };
        for _ in 0..3 {
            let mut gc = folo_core::Grads::default();
            let mut gg = folo_core::Grads::default();
            for (cp, gp) in cpu_ps.iter().zip(&gpu_ps) {
                let g = Tensor::randn(cp.shape().clone(), 0.0, 0.2, &mut rng);
                gc.insert(cp, g.clone());
                gg.insert(gp, g.to_device(dev).unwrap());
            }
            opt_c.step(&gc).unwrap();
            opt_g.step(&gg).unwrap();
        }
        for (i, (cp, gp)) in cpu_ps.iter().zip(&gpu_ps).enumerate() {
            close(gp, cp, 1e-5, 1e-5, &format!("{kind:?} param {i}"));
        }
    }
}

#[test]
fn multi_group_gpu_cross_group_alias_falls_back_cleanly() {
    let dev = gpu!();
    // Two GPU groups with identical OptimStep where group 1's gradient aliases group 0's parameter storage.
    // Coalescing must decline merging and update group 0 then group 1 sequentially (matching CPU).
    let p0_c = Tensor::from_slice(&[1.0f32, 2.0, 3.0, 4.0], [4]).unwrap().requires_grad_();
    let p1_c = Tensor::from_slice(&[5.0f32, 6.0, 7.0, 8.0], [4]).unwrap().requires_grad_();
    let p0_g = p0_c.to_device(dev).unwrap().detach().requires_grad_();
    let p1_g = p1_c.to_device(dev).unwrap().detach().requires_grad_();

    let mk = |p0: &Tensor, p1: &Tensor| {
        Sgd::new(vec![
            ParamGroup::new("bn", vec![("p0".into(), p0.clone())]).lr(0.1).momentum(0.0),
            ParamGroup::new("bias", vec![("p1".into(), p1.clone())]).lr(0.1).momentum(0.0),
        ])
        .unwrap()
    };
    let mut opt_c = mk(&p0_c, &p1_c);
    let mut opt_g = mk(&p0_g, &p1_g);

    let g0 = Tensor::from_slice(&[0.5f32, -0.5, 1.0, -1.0], [4]).unwrap();
    let mut gc = folo_core::Grads::default();
    gc.insert(&p0_c, g0.clone());
    gc.insert(&p1_c, p0_c.detach());
    let mut gg = folo_core::Grads::default();
    gg.insert(&p0_g, g0.to_device(dev).unwrap());
    gg.insert(&p1_g, p0_g.detach());

    opt_c.step(&gc).unwrap();
    opt_g.step(&gg).unwrap();
    close(&p0_g, &p0_c, 1e-6, 1e-6, "cross-alias p0");
    close(&p1_g, &p1_c, 1e-6, 1e-6, "cross-alias p1");
}

#[test]
fn agc_gpu_parity() {
    use folo_nn::optim::clip_grad_agc_tensor;

    let dev = gpu!();
    let mut rng = Rng::seed(2027);

    // AGC bit-exact CPU vs GPU parity.
    let w_cpu = Tensor::rand_uniform([4, 3, 3, 3], -1.0, 1.0, &mut rng);
    let g_cpu = Tensor::rand_uniform([4, 3, 3, 3], -5.0, 5.0, &mut rng);
    let w_gpu = w_cpu.to_device(dev).unwrap();
    let g_gpu = g_cpu.to_device(dev).unwrap();
    let st_c = clip_grad_agc_tensor(&w_cpu, &g_cpu, 0.01, 1e-3).unwrap();
    let st_g = clip_grad_agc_tensor(&w_gpu, &g_gpu, 0.01, 1e-3).unwrap();
    assert_eq!(st_c, st_g);
    assert_eq!(g_gpu.device(), dev);
    assert_eq!(g_gpu.to_vec::<f32>().unwrap(), g_cpu.to_vec::<f32>().unwrap());
}

#[test]
fn cautious_optim_gpu_parity_and_large_cross_group_alias_order() {
    let dev = gpu!();

    // 1. GPU vs CPU parity for Cautious AdamW, Cautious coupled SGD, and Cautious decoupled+cautious_wd SGD
    // across step 1 (all active), step 2 (partial sign flips), and step 3 (all masked, active == 0).
    let init = [1.0f32, -2.0, 0.5, 3.0, -1.5, 2.5];
    let g1 = [2.0f32, -2.0, 3.0, -1.0, 1.5, -2.5];
    let g2 = [0.4f32, 0.2, 0.8, 0.3, -0.1, -0.5]; // mixed agreement / flips
    let g3 = [-0.05f32, 0.05, -0.05, 0.05, -0.05, 0.05]; // opposite to accumulated momentum -> active == 0

    for mode in 0..3 {
        let p_c = Tensor::from_slice(&init, [2, 3]).unwrap().requires_grad_();
        let p_g = p_c.to_device(dev).unwrap().detach().requires_grad_();
        let mk = |p: &Tensor| {
            let g = ParamGroup::new("decay", vec![("w".into(), p.clone())])
                .lr(0.05)
                .momentum(0.9)
                .weight_decay(0.02)
                .nesterov(false)
                .cautious(true);
            if mode == 2 { g.decoupled_wd(true).cautious_wd(true) } else { g }
        };
        let (mut opt_c, mut opt_g): (Box<dyn Optimizer>, Box<dyn Optimizer>) = if mode == 0 {
            (Box::new(AdamW::new(vec![mk(&p_c)]).unwrap()), Box::new(AdamW::new(vec![mk(&p_g)]).unwrap()))
        } else {
            (Box::new(Sgd::new(vec![mk(&p_c)]).unwrap()), Box::new(Sgd::new(vec![mk(&p_g)]).unwrap()))
        };
        for g in [&g1, &g2, &g3] {
            let gt = Tensor::from_slice(g, [2, 3]).unwrap();
            let mut gc = folo_core::Grads::default();
            gc.insert(&p_c, gt.clone());
            let mut gg = folo_core::Grads::default();
            gg.insert(&p_g, gt.to_device(dev).unwrap());
            opt_c.step(&gc).unwrap();
            opt_g.step(&gg).unwrap();
            close(&p_g, &p_c, 1e-5, 1e-5, &format!("cautious mode {mode}"));
        }
    }

    // 2. Large (>= PAR_THRESHOLD = 65,536 elements) cross-group storage alias with a cautious group:
    // group 1's gradient aliases group 0's parameter storage, so canonical order must hold on both CPU & GPU.
    let n = 40_000usize; // 2 * 40,000 = 80,000 >= 65,536
    let v0: Vec<f32> = (0..n).map(|i| ((i % 7) as f32 - 3.0) * 0.25).collect();
    let v1: Vec<f32> = (0..n).map(|i| ((i % 5) as f32 - 2.0) * 0.3).collect();
    let g0_v: Vec<f32> = (0..n).map(|i| if i % 2 == 0 { 0.5 } else { -0.5 }).collect();

    let p0_c = Tensor::from_vec(v0.clone(), [n]).unwrap().requires_grad_();
    let p1_c = Tensor::from_vec(v1.clone(), [n]).unwrap().requires_grad_();
    let p0_g = p0_c.to_device(dev).unwrap().detach().requires_grad_();
    let p1_g = p1_c.to_device(dev).unwrap().detach().requires_grad_();

    let mk_alias = |p0: &Tensor, p1: &Tensor| {
        Sgd::new(vec![
            ParamGroup::new("g0", vec![("p0".into(), p0.clone())]).lr(0.1).momentum(0.0).cautious(true),
            ParamGroup::new("g1", vec![("p1".into(), p1.clone())]).lr(0.1).momentum(0.0),
        ])
        .unwrap()
    };
    let mut opt_c = mk_alias(&p0_c, &p1_c);
    let mut opt_g = mk_alias(&p0_g, &p1_g);
    let g0_t = Tensor::from_vec(g0_v, [n]).unwrap();
    let mut gc = folo_core::Grads::default();
    gc.insert(&p0_c, g0_t.clone());
    gc.insert(&p1_c, p0_c.detach());
    let mut gg = folo_core::Grads::default();
    gg.insert(&p0_g, g0_t.to_device(dev).unwrap());
    gg.insert(&p1_g, p0_g.detach());

    opt_c.step(&gc).unwrap();
    opt_g.step(&gg).unwrap();
    close(&p0_g, &p0_c, 1e-6, 1e-6, "large cautious cross-alias p0");
    close(&p1_g, &p1_c, 1e-6, 1e-6, "large cautious cross-alias p1");
}

/// Two-phase GPU AMP `unscale_clip_device_prepare`/`apply`, `unscale_prepare_device`, and
/// `RunningStats::prepare_live_finite_check` with `folo_gpu::download_deferred` match the synchronous paths
/// bit for bit across normal, clipped, multi-pass accumulated, and NaN/Inf overflow inputs.
#[test]
fn deferred_unscale_clip_and_live_finite_probe_match_sync() {
    use folo_core::DType;
    use folo_nn::LiveFiniteCheck;
    let dev = gpu!();
    let ctx = folo_gpu::context_for(dev).expect("gpu context");
    let mut rng = Rng::seed(2028);
    let shapes: [&[usize]; 3] = [&[16, 8, 3, 3], &[16], &[40, 7]];
    let inv = 1.0f32 / 65536.0;

    let build_acc = |passes: usize, poison: Option<f32>, rng: &mut Rng| -> (Vec<Tensor>, GradAccumulator) {
        let ps: Vec<Tensor> = shapes
            .iter()
            .map(|s| Tensor::zeros_with(*s, DType::F32, dev).unwrap().requires_grad_())
            .collect();
        let mut acc = GradAccumulator::new(&ps);
        for pass in 0..passes {
            let mut grads = folo_core::Grads::default();
            for (i, (p, s)) in ps.iter().zip(&shapes).enumerate() {
                let mut host = Tensor::randn(*s, 0.0, 2e4, rng).to_vec::<f32>().unwrap();
                if pass + 1 == passes
                    && i == 2
                    && let Some(bad) = poison
                {
                    host[11] = bad;
                }
                grads.insert(p, Tensor::from_vec(host, *s).unwrap().to_device(dev).unwrap());
            }
            acc.add_owned(grads).unwrap();
        }
        (ps, acc)
    };

    // Empty accumulator and non-positive / NaN max_norm return None cleanly.
    let empty_ps: Vec<Tensor> =
        shapes.iter().map(|s| Tensor::zeros_with(*s, DType::F32, dev).unwrap().requires_grad_()).collect();
    let mut empty_acc = GradAccumulator::new(&empty_ps);
    assert!(empty_acc.unscale_clip_device_prepare(inv, 10.0).unwrap().is_none());
    assert!(empty_acc.unscale_prepare_device(inv).unwrap().is_none());
    let (_, mut nan_norm_acc) = build_acc(1, None, &mut rng);
    assert!(nan_norm_acc.unscale_clip_device_prepare(inv, f64::NAN).unwrap().is_none());
    assert!(nan_norm_acc.unscale_clip_device_prepare(inv, 0.0).unwrap().is_none());

    // Clipped (max_norm=1.0), unclipped (max_norm=1e9), and multi-pass accumulation (passes=3): bit-exact.
    for (passes, max_norm) in [(1, 1.0), (1, 1e9), (3, 1.0)] {
        let mut r1 = Rng::seed(3100 + passes as u64);
        let mut r2 = Rng::seed(3100 + passes as u64);
        let (ps_sync, mut acc_sync) = build_acc(passes, None, &mut r1);
        let (ps_def, mut acc_def) = build_acc(passes, None, &mut r2);
        let ok_sync = acc_sync.unscale_clip(inv, max_norm).unwrap();
        let plan = acc_def.unscale_clip_device_prepare(inv, max_norm).unwrap().expect("gpu plan");
        let dl = folo_gpu::download_deferred(&ctx, plan.finite_scalar()).unwrap();
        plan.apply().unwrap();
        ctx.flush();
        let ok_def = dl.finish().unwrap().item::<f32>().unwrap().is_finite();
        assert!(ok_sync && ok_def, "passes={passes} max_norm={max_norm}");
        for (a, b) in ps_sync.iter().zip(&ps_def) {
            let ga = acc_sync.grad(a).unwrap().to_vec::<f32>().unwrap();
            let gb = acc_def.grad(b).unwrap().to_vec::<f32>().unwrap();
            assert_eq!(
                ga.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                gb.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                "bit-exact mismatch for passes={passes} max_norm={max_norm}"
            );
        }
    }

    // Overflow (NaN, +Inf, -Inf) with clipping and without clipping (max_norm=0).
    for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        let (_, mut acc) = build_acc(2, Some(bad), &mut rng);
        let plan = acc.unscale_clip_device_prepare(inv, 10.0).unwrap().expect("gpu plan");
        let dl = folo_gpu::download_deferred(&ctx, plan.finite_scalar()).unwrap();
        plan.apply().unwrap();
        ctx.flush();
        assert!(!dl.finish().unwrap().item::<f32>().unwrap().is_finite(), "missed {bad} with clip");

        let (_, mut acc0) = build_acc(2, Some(bad), &mut rng);
        let flag = acc0.unscale_prepare_device(inv).unwrap().expect("gpu flag");
        let dl0 = folo_gpu::download_deferred(&ctx, &flag).unwrap();
        assert_ne!(dl0.finish().unwrap().to_vec::<u32>().unwrap()[0], 0, "missed {bad} without clip");
    }

    // Finite without clipping (max_norm=0) matches synchronous unscale_ bit for bit.
    {
        let mut r1 = Rng::seed(3200);
        let mut r2 = Rng::seed(3200);
        let (ps_sync, mut acc_sync) = build_acc(2, None, &mut r1);
        let (ps_def, mut acc_def) = build_acc(2, None, &mut r2);
        assert!(acc_sync.unscale_clip(inv, 0.0).unwrap());
        let flag = acc_def.unscale_prepare_device(inv).unwrap().expect("gpu flag");
        let dl = folo_gpu::download_deferred(&ctx, &flag).unwrap();
        assert_eq!(dl.finish().unwrap().to_vec::<u32>().unwrap()[0], 0);
        for (a, b) in ps_sync.iter().zip(&ps_def) {
            let ga = acc_sync.grad(a).unwrap().to_vec::<f32>().unwrap();
            let gb = acc_def.grad(b).unwrap().to_vec::<f32>().unwrap();
            assert_eq!(
                ga.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                gb.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
            );
        }
    }

    // RunningStats::prepare_live_finite_check returns a DeviceScalar on GPU and detects NaN/+Inf/-Inf.
    let mut m = Sequential::new().push(BatchNorm2d::new(3)).push(BatchNorm2d::new(4));
    m.to_device(dev).unwrap();
    let snap = RunningStats::capture_training(&m).unwrap();
    let probe = snap.prepare_live_finite_check().unwrap();
    let LiveFiniteCheck::DeviceScalar(s) = probe else { panic!("expected GPU DeviceScalar probe") };
    assert!(
        folo_gpu::download_deferred(&ctx, &s).unwrap().finish().unwrap().item::<f32>().unwrap().is_finite()
    );

    for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        let (_, buf) = m.named_buffers().into_iter().nth(2).unwrap();
        {
            let _g = no_grad();
            buf.fill_assign(bad).unwrap();
        }
        let LiveFiniteCheck::DeviceScalar(s) = snap.prepare_live_finite_check().unwrap() else {
            panic!("expected GPU DeviceScalar probe");
        };
        assert!(
            !folo_gpu::download_deferred(&ctx, &s)
                .unwrap()
                .finish()
                .unwrap()
                .item::<f32>()
                .unwrap()
                .is_finite(),
            "probe missed {bad}"
        );
        snap.restore().unwrap();
    }

    m.eval();
    let frozen = RunningStats::capture_training(&m).unwrap();
    assert!(matches!(frozen.prepare_live_finite_check().unwrap(), LiveFiniteCheck::Ready(true)));
}

#[test]
fn mixed_step_adamw_gpu_coalescing_alias_and_preflight() {
    let dev = gpu!();
    let mut rng = Rng::seed(2029);

    // 1. Mixed per-parameter step counts inside shared decay/bias groups (as after `freeze_backbone_epochs`
    // with `backbone_lr_scale = 1.0`) stay GPU-batched via `step_many_per_param` and match CPU.
    let mk_ps = |d: Device, vals: &[Vec<f32>]| -> Vec<Tensor> {
        vals.iter()
            .map(|v| {
                Tensor::from_vec(v.clone(), [v.len()])
                    .unwrap()
                    .to_device(d)
                    .unwrap()
                    .detach()
                    .requires_grad_()
            })
            .collect()
    };
    let init: Vec<Vec<f32>> = [32, 32, 16, 16]
        .iter()
        .map(|&n| Tensor::randn([n], 0.0, 0.5, &mut rng).to_vec::<f32>().unwrap())
        .collect();
    let cpu_ps = mk_ps(Device::Cpu, &init);
    let gpu_ps = mk_ps(dev, &init);
    let mk_groups = |ps: &[Tensor]| {
        vec![
            ParamGroup::new("decay", vec![("bb_w".into(), ps[0].clone()), ("hd_w".into(), ps[1].clone())])
                .lr(0.01)
                .momentum(0.9)
                .weight_decay(0.02),
            ParamGroup::new("bias", vec![("bb_b".into(), ps[2].clone()), ("hd_b".into(), ps[3].clone())])
                .lr(0.01)
                .momentum(0.9),
        ]
    };
    let mut opt_c = AdamW::new(mk_groups(&cpu_ps)).unwrap();
    let mut opt_g = AdamW::new(mk_groups(&gpu_ps)).unwrap();

    // 20 frozen-backbone steps (only head params receive grads), then 5 joint steps with mixed step counts.
    for s in 0..25 {
        let mut gc = folo_core::Grads::default();
        let mut gg = folo_core::Grads::default();
        for (i, (cp, gp)) in cpu_ps.iter().zip(&gpu_ps).enumerate() {
            if s < 20 && (i == 0 || i == 2) {
                continue;
            }
            let g = Tensor::randn(cp.shape().clone(), 0.0, 0.2, &mut rng);
            gc.insert(cp, g.clone());
            gg.insert(gp, g.to_device(dev).unwrap());
        }
        opt_c.step(&gc).unwrap();
        opt_g.step(&gg).unwrap();
    }
    assert_eq!(opt_g.param_step(0, 0), Some(5));
    assert_eq!(opt_g.param_step(0, 1), Some(25));
    for (i, (cp, gp)) in cpu_ps.iter().zip(&gpu_ps).enumerate() {
        close(gp, cp, 1e-5, 1e-5, &format!("mixed-step AdamW param {i}"));
    }

    // 2. Malformed gradient on a later param in a mixed-step GPU group must fail in preflight without
    // mutating earlier params, moments, or step counters.
    let before_p0 = gpu_ps[0].to_vec::<f32>().unwrap();
    let before_m0 = opt_g.moments(0, 0).unwrap().0.to_vec::<f32>().unwrap();
    let mut bad = folo_core::Grads::default();
    bad.insert(&gpu_ps[0], Tensor::ones([32]).to_device(dev).unwrap());
    bad.insert(&gpu_ps[1], Tensor::ones([7]).to_device(dev).unwrap());
    assert!(opt_g.step(&bad).is_err());
    assert_eq!(gpu_ps[0].to_vec::<f32>().unwrap(), before_p0);
    assert_eq!(opt_g.moments(0, 0).unwrap().0.to_vec::<f32>().unwrap(), before_m0);
    assert_eq!(opt_g.step_count(), 25);
    assert_eq!(opt_g.param_step(0, 0), Some(5));

    // 3. Cross-group storage alias in mixed-step GPU AdamW preserves strict canonical order (matches CPU).
    let a0_c = Tensor::from_slice(&[1.0f32, 2.0, 3.0, 4.0], [4]).unwrap().requires_grad_();
    let a1_c = Tensor::from_slice(&[5.0f32, 6.0, 7.0, 8.0], [4]).unwrap().requires_grad_();
    let a2_c = Tensor::from_slice(&[-1.0f32, 0.5, -0.5, 2.0], [4]).unwrap().requires_grad_();
    let a0_g = a0_c.to_device(dev).unwrap().detach().requires_grad_();
    let a1_g = a1_c.to_device(dev).unwrap().detach().requires_grad_();
    let a2_g = a2_c.to_device(dev).unwrap().detach().requires_grad_();
    let mk_alias = |p0: &Tensor, p1: &Tensor, p2: &Tensor| {
        AdamW::new(vec![
            ParamGroup::new("g0", vec![("p0".into(), p0.clone()), ("p1".into(), p1.clone())])
                .lr(0.05)
                .momentum(0.9),
            ParamGroup::new("g1", vec![("p2".into(), p2.clone())]).lr(0.05).momentum(0.9),
        ])
        .unwrap()
    };
    let mut ac = mk_alias(&a0_c, &a1_c, &a2_c);
    let mut ag = mk_alias(&a0_g, &a1_g, &a2_g);
    let g_step = Tensor::from_slice(&[0.5f32, -0.5, 1.0, -1.0], [4]).unwrap();
    // Advance p1 once so g0 has mixed step counts (p0 at 0, p1 at 1).
    let mut gc0 = folo_core::Grads::default();
    gc0.insert(&a1_c, g_step.clone());
    let mut gg0 = folo_core::Grads::default();
    gg0.insert(&a1_g, g_step.to_device(dev).unwrap());
    ac.step(&gc0).unwrap();
    ag.step(&gg0).unwrap();
    // Now g1's gradient aliases g0's p0 storage.
    let mut gc1 = folo_core::Grads::default();
    gc1.insert(&a0_c, g_step.clone());
    gc1.insert(&a1_c, g_step.clone());
    gc1.insert(&a2_c, a0_c.detach());
    let mut gg1 = folo_core::Grads::default();
    gg1.insert(&a0_g, g_step.to_device(dev).unwrap());
    gg1.insert(&a1_g, g_step.to_device(dev).unwrap());
    gg1.insert(&a2_g, a0_g.detach());
    ac.step(&gc1).unwrap();
    ag.step(&gg1).unwrap();
    close(&a0_g, &a0_c, 1e-5, 1e-5, "mixed-step alias p0");
    close(&a1_g, &a1_c, 1e-5, 1e-5, "mixed-step alias p1");
    close(&a2_g, &a2_c, 1e-5, 1e-5, "mixed-step alias p2");
}

#[test]
fn amp_linear_bias_batchnorm_eval_and_conv_bn_act_gpu() {
    use folo_core::{DType, autocast};

    let dev = gpu!();
    if !folo_core::backend::computes_f16(dev) {
        eprintln!("note: skipping GPU AMP test, adapter has no shader-f16");
        return;
    }

    // 1. `Linear::bias` under AMP: scaled F16 upstream grad 8192 across 16 rows sums to 131_072 (> f16::MAX).
    let w = Tensor::full([4, 4], 0.25f32).to_device(dev).unwrap().detach().requires_grad_();
    let b = Tensor::zeros_with([4], DType::F32, dev).unwrap().requires_grad_();
    let lin = Linear::from_tensors(w, Some(b)).unwrap();
    let x =
        Tensor::ones([16, 4]).to_device(dev).unwrap().to_dtype(DType::F16).unwrap().detach().requires_grad_();
    let g_up = Tensor::full([16, 4], 8192.0f32).to_device(dev).unwrap().to_dtype(DType::F16).unwrap();
    let y = {
        let _a = autocast();
        lin.forward(&x).unwrap()
    };
    assert_eq!(y.dtype(), DType::F16);
    let grads = y.backward_with(&g_up).unwrap();
    let gb = grads.get(lin.bias.as_ref().unwrap()).unwrap();
    assert_eq!(gb.dtype(), DType::F32);
    for v in gb.to_vec::<f32>().unwrap() {
        assert!(v.is_finite() && (v - 131_072.0).abs() < 1e-1, "expected 131072.0, got {v}");
    }
    let gw = grads.get(&lin.weight).unwrap();
    assert_eq!(gw.dtype(), DType::F32);
    for v in gw.to_vec::<f32>().unwrap() {
        assert!(v.is_finite() && (v - 131_072.0).abs() < 1e-1, "expected 131072.0, got {v}");
    }
    let gx = grads.get(&x).unwrap();
    assert_eq!(gx.dtype(), DType::F16);
    for v in gx.to_dtype(DType::F32).unwrap().to_vec::<f32>().unwrap() {
        assert!((v - 8192.0).abs() < 1.0, "expected 8192.0, got {v}");
    }

    // Selective requires_grad on `Linear::bias`: frozen bias produces no bias grad; frozen x/weight produces exact F32 bias grad.
    let lin_no_b_grad = Linear::from_tensors(
        Tensor::full([4, 4], 0.25f32).to_device(dev).unwrap().detach().requires_grad_(),
        Some(Tensor::zeros_with([4], DType::F32, dev).unwrap()),
    )
    .unwrap();
    let y2 = {
        let _a = autocast();
        lin_no_b_grad.forward(&x).unwrap()
    };
    let g2 = y2.backward_with(&g_up).unwrap();
    assert!(g2.get(lin_no_b_grad.bias.as_ref().unwrap()).is_none());
    assert!(g2.get(&x).is_some());

    let lin_only_b = Linear::from_tensors(
        Tensor::full([4, 4], 0.25f32).to_device(dev).unwrap(),
        Some(Tensor::zeros_with([4], DType::F32, dev).unwrap().requires_grad_()),
    )
    .unwrap();
    let x_ng = x.detach();
    let y3 = {
        let _a = autocast();
        lin_only_b.forward(&x_ng).unwrap()
    };
    let g3 = y3.backward_with(&g_up).unwrap();
    assert!(g3.get(&x_ng).is_none());
    assert_eq!(
        g3.get(lin_only_b.bias.as_ref().unwrap()).unwrap().to_vec::<f32>().unwrap(),
        vec![131_072.0; 4]
    );

    // 2. `BatchNorm2d` eval mode on GPU with F16 input + F32 master params & scaled grad > 65504.
    let mut rng = Rng::seed(2029);
    let mut bn = BatchNorm2d::new(3);
    {
        let _g = no_grad();
        bn.weight.copy_from(&Tensor::rand_uniform([3], 0.5, 1.5, &mut rng)).unwrap();
        bn.bias.copy_from(&Tensor::rand_uniform([3], -0.5, 0.5, &mut rng)).unwrap();
        bn.running_mean.copy_from(&Tensor::rand_uniform([3], -0.2, 0.2, &mut rng)).unwrap();
        bn.running_var.copy_from(&Tensor::rand_uniform([3], 0.5, 1.5, &mut rng)).unwrap();
    }
    bn.eval();
    bn.to_device(dev).unwrap();
    let xb_f32 = Tensor::randn([2, 3, 2, 4], 0.3, 1.0, &mut rng)
        .to_dtype(DType::F16)
        .unwrap()
        .to_dtype(DType::F32)
        .unwrap()
        .to_device(dev)
        .unwrap();
    let xb16 = xb_f32.to_dtype(DType::F16).unwrap().detach().requires_grad_();
    let yb16 = bn.forward(&xb16).unwrap();
    let yb32 = bn.forward(&xb_f32).unwrap();
    assert_eq!(yb16.dtype(), DType::F16);
    close(&yb16.to_dtype(DType::F32).unwrap(), &yb32, 2e-3, 2e-3, "bn eval f16");
    let gb_up = Tensor::full([2, 3, 2, 4], 8192.0f32).to_device(dev).unwrap().to_dtype(DType::F16).unwrap();
    let bgrads = yb16.backward_with(&gb_up).unwrap();
    let b_db = bgrads.get(&bn.bias).unwrap();
    let b_dw = bgrads.get(&bn.weight).unwrap();
    assert_eq!(
        (b_db.dtype(), b_dw.dtype(), bgrads.get(&xb16).unwrap().dtype()),
        (DType::F32, DType::F32, DType::F16)
    );
    assert!(b_dw.to_vec::<f32>().unwrap().iter().all(|v| v.is_finite()));
    for v in b_db.to_vec::<f32>().unwrap() {
        assert!((v - 131_072.0).abs() < 1e-1, "bn eval dbias expected 131072.0, got {v}");
    }

    // 3. Frozen / eval `ConvBnAct` (`forward` and `forward_cat`) under `autocast()` natively produces F16.
    let mut cba = ConvBnAct::new(8, 6, 1, 1, 1, Activation::Silu, &mut rng);
    cba.eval();
    cba.to_device(dev).unwrap();
    for p in cba.parameters() {
        p.set_requires_grad(false);
    }
    let xa = Tensor::randn([1, 4, 6, 6], 0.0, 1.0, &mut rng).to_device(dev).unwrap();
    let xb = Tensor::randn([1, 4, 6, 6], 0.0, 1.0, &mut rng).to_device(dev).unwrap();
    let xcat = Tensor::cat(&[&xa, &xb], 1).unwrap();
    let want_f32 = cba.forward(&xcat).unwrap();
    let (got_fwd, got_cat) = {
        let _a = autocast();
        (cba.forward(&xcat).unwrap(), cba.forward_cat(&[&xa, &xb]).unwrap())
    };
    assert_eq!(got_fwd.dtype(), DType::F16);
    assert_eq!(got_cat.dtype(), DType::F16);
    close(&got_fwd.to_dtype(DType::F32).unwrap(), &want_f32, 2e-2, 2e-2, "conv_bn_act eval autocast");
    close(&got_cat.to_dtype(DType::F32).unwrap(), &want_f32, 2e-2, 2e-2, "conv_bn_act cat eval autocast");
}
