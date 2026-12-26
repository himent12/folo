//! Tests for `TimeSchedule`, CFG variance rescaling (`cfg_rescale`), deterministic zero-noise
//! initialization (`deterministic_init`), zero-sync `FlowObjective` discrete CFG dropout &
//! binary one-hot `done` targets (CPU & GPU parity), and `ForwardPlans` plan-key isolation.

use std::sync::{Arc, Mutex};

use folo_core::rng::Rng;
use folo_core::{DType, Device, Tensor, no_grad};
use folo_data::world::Action;
use folo_world::{
    BatchedNoiseMode, BatchedRolloutEngine, FlowObjective, FlowObjectiveConfig, FlowWorldModel, OdeSolver,
    RolloutEngine, SampleConfig, TimeSchedule, VelocityOutput, WorldActionConfig, WorldModelConfig,
    sample_next_frame, sample_next_frame_from_noise,
};

use super::common::{
    FnWorldModel, assert_close, assert_slice_close, bits, clone_flow_model, f32s, gpu, perturb_layers,
    tiny_cfg, vel_only,
};

fn sample_std(vals: &[f32]) -> f32 {
    let mean = vals.iter().copied().sum::<f32>() / (vals.len() as f32);
    (vals.iter().map(|&v| (v - mean).powi(2)).sum::<f32>() / (vals.len() as f32)).sqrt()
}

#[test]
fn sample_validation_reports_the_first_invalid_field() {
    let mut cfg = SampleConfig {
        cfg_scale: f32::NAN,
        context_noise_level: f32::INFINITY,
        schedule: TimeSchedule::Shifted(-0.0),
        cfg_rescale: -0.5,
        ..Default::default()
    };
    let message = |cfg: &SampleConfig| match cfg.validate() {
        Err(folo_world::WorldError::Invalid(msg)) => msg,
        other => panic!("expected an invalid sample config, got {other:?}"),
    };
    assert_eq!(message(&cfg), "SampleConfig::cfg_scale must be finite and >= 0.0, got NaN");
    cfg.cfg_scale = -0.0;
    assert_eq!(message(&cfg), "SampleConfig::context_noise_level must be finite and in [0.0, 1.0], got inf");
    cfg.context_noise_level = 1.0;
    assert_eq!(message(&cfg), "TimeSchedule::Shifted shift must be finite and > 0.0, got -0");
    cfg.schedule = TimeSchedule::Uniform;
    assert_eq!(message(&cfg), "SampleConfig::cfg_rescale must be finite and in [0.0, 1.0], got -0.5");
    cfg.cfg_rescale = 0.0;
    cfg.validate().unwrap();
}

#[test]
fn time_schedule_bounds_validation_serde_and_solvers() {
    for sched in [
        TimeSchedule::Uniform,
        TimeSchedule::Shifted(0.3),
        TimeSchedule::Shifted(1.0),
        TimeSchedule::Shifted(3.0),
        TimeSchedule::Cosine,
    ] {
        sched.validate().unwrap();
        assert_eq!(sched.t_at(0, 0), 0.0);
        for n in [1usize, 2, 4, 8] {
            assert_eq!((sched.t_at(0, n), sched.t_at(n, n), sched.t_at(n + 2, n)), (0.0, 1.0, 1.0));
            let mut prev = 0.0f32;
            for k in 1..=n {
                let tk = sched.t_at(k, n);
                assert!(tk.is_finite() && tk > prev && tk <= 1.0);
                prev = tk;
            }
        }
        assert_eq!(
            serde_json::from_str::<TimeSchedule>(&serde_json::to_string(&sched).unwrap()).unwrap(),
            sched
        );
    }
    assert!((TimeSchedule::Shifted(3.0).t_at(1, 2) - 0.75).abs() < 1e-6);
    assert!((TimeSchedule::Shifted(0.5).t_at(1, 2) - (1.0 / 3.0)).abs() < 1e-6);
    assert!((TimeSchedule::Cosine.t_at(2, 4) - 0.5).abs() < 1e-6);
    for bad in [0.0f32, -0.5, f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        assert!(TimeSchedule::Shifted(bad).validate().is_err());
    }
    let rich = SampleConfig::new(OdeSolver::Heun, 6)
        .with_cfg_scale(2.0)
        .with_schedule(TimeSchedule::Shifted(3.0))
        .with_cfg_rescale(0.7)
        .with_deterministic_init(true);
    assert_eq!(serde_json::from_str::<SampleConfig>(&serde_json::to_string(&rich).unwrap()).unwrap(), rich);
    let legacy: SampleConfig = serde_json::from_str(r#"{"solver":"midpoint","num_steps":3,"cfg_scale":1.5,"context_noise_level":0.1,"clamp_output":false}"#).unwrap();
    assert_eq!(
        (legacy.solver, legacy.num_steps, legacy.schedule, legacy.cfg_rescale, legacy.deterministic_init),
        (OdeSolver::Midpoint, 3, TimeSchedule::Uniform, 0.0, false)
    );

    // Analytic v(t) = 2*t integration across Euler, Midpoint, Heun and all schedules.
    let (m_cfg, ctx, z0, act, n) = (
        tiny_cfg(16, 1, 2),
        Tensor::zeros([1, 3, 16, 16]),
        Tensor::zeros([1, 3, 16, 16]),
        Tensor::from_slice(&[0u32], [1]).unwrap(),
        4usize,
    );
    let lin_vel = FnWorldModel::new(m_cfg, |x, _, t, _, _| {
        let tv = t.to_vec::<f32>()?[0];
        Ok(vel_only(Tensor::full_with(x.dims(), (2.0 * tv) as f64, x.dtype(), x.device())?))
    });
    for sched in [TimeSchedule::Uniform, TimeSchedule::Shifted(3.0), TimeSchedule::Cosine] {
        for solver in [OdeSolver::Euler, OdeSolver::Midpoint, OdeSolver::Heun, OdeSolver::UniPc2] {
            let mut sc = SampleConfig::new(solver, n).with_schedule(sched);
            sc.clamp_output = false;
            let got = f32s(&sample_next_frame_from_noise(&lin_vel, &ctx, &act, &z0, &sc).unwrap().frame)[0];
            let want: f32 = match solver {
                OdeSolver::Midpoint => 1.0,
                OdeSolver::Euler => {
                    (0..n).map(|k| 2.0 * sched.t_at(k, n) * (sched.t_at(k + 1, n) - sched.t_at(k, n))).sum()
                }
                OdeSolver::Heun => (0..n)
                    .map(|k| {
                        let (t0, t1) = (sched.t_at(k, n), sched.t_at(k + 1, n));
                        if k + 1 < n { (t0 + t1) * (t1 - t0) } else { 2.0 * t0 * (t1 - t0) }
                    })
                    .sum(),
                OdeSolver::UniPc2 => 1.0 - sched.t_at(1, n).powi(2),
            };
            assert!((got - want).abs() < 1e-5, "{solver:?}/{sched:?}: {got} vs {want}");
        }
    }
}

#[test]
fn cfg_rescale_accuracy_zero_variance_f16_and_neg_zero_tau() {
    for bad in [-0.01f32, 1.01, f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        assert!(SampleConfig::default().with_cfg_rescale(bad).validate().is_err());
    }
    let mk_analytic = |cfg: WorldModelConfig, vc: Tensor, vu: Tensor| {
        let tau_bits = Arc::new(Mutex::new(None::<u32>));
        let tb = tau_bits.clone();
        let WorldActionConfig::Discrete { num_actions } = cfg.action else { unreachable!() };
        let m = FnWorldModel::new(cfg, move |_, _, _, tau, a| {
            *tb.lock().unwrap() =
                Some(tau.to_device(Device::Cpu)?.to_dtype(DType::F32)?.to_vec::<f32>()?[0].to_bits());
            let v = if a.to_device(Device::Cpu)?.to_vec::<u32>()?[0] == num_actions as u32 {
                vu.clone()
            } else {
                vc.clone()
            };
            Ok(vel_only(v))
        });
        (m, tau_bits)
    };
    let mut rng = Rng::seed(101);
    let m_cfg = tiny_cfg(16, 1, 4);
    let vc = Tensor::cat(
        &[Tensor::randn([1, 3, 4, 4], 0.2, 0.5, &mut rng), Tensor::randn([1, 3, 4, 4], -0.4, 2.0, &mut rng)],
        0,
    )
    .unwrap();
    let vu = Tensor::randn([2, 3, 4, 4], 0.0, 0.3, &mut rng);
    let (model, _) = mk_analytic(m_cfg.clone(), vc.clone(), vu.clone());
    let (ctx, z0, act) = (
        Tensor::zeros([2, 3, 4, 4]),
        Tensor::zeros([2, 3, 4, 4]),
        Tensor::from_slice(&[1u32, 2], [2]).unwrap(),
    );
    let mut base = SampleConfig::new(OdeSolver::Euler, 1).with_cfg_scale(3.0);
    base.clamp_output = false;

    let raw = sample_next_frame_from_noise(&model, &ctx, &act, &z0, &base).unwrap();
    let want_cfg = vu.add(&vc.sub(&vu).unwrap().mul_scalar(3.0).unwrap()).unwrap();
    assert_eq!(bits(&raw.frame), bits(&want_cfg));

    let full = sample_next_frame_from_noise(&model, &ctx, &act, &z0, &base.with_cfg_rescale(1.0)).unwrap();
    let (vcv, vcfgv, vfullv, per) = (f32s(&vc), f32s(&want_cfg), f32s(&full.frame), 48);
    for bi in 0..2 {
        assert!(
            (sample_std(&vfullv[bi * per..(bi + 1) * per]) - sample_std(&vcv[bi * per..(bi + 1) * per]))
                .abs()
                < 1e-5
        );
    }
    let blend = sample_next_frame_from_noise(&model, &ctx, &act, &z0, &base.with_cfg_rescale(0.7)).unwrap();
    let want_blend: Vec<f32> = vfullv.iter().zip(&vcfgv).map(|(&r, &c)| 0.7 * r + 0.3 * c).collect();
    assert_slice_close(&f32s(&blend.frame), &want_blend, 1e-5, 0.0, "cfg_rescale=0.7");

    let (zero_m, _) = mk_analytic(m_cfg.clone(), Tensor::zeros([2, 3, 4, 4]), Tensor::zeros([2, 3, 4, 4]));
    assert!(
        f32s(
            &sample_next_frame_from_noise(&zero_m, &ctx, &act, &z0, &base.with_cfg_rescale(1.0))
                .unwrap()
                .frame
        )
        .iter()
        .all(|&v| v == 0.0)
    );
    let c_vc =
        Tensor::cat(&[Tensor::full([1, 3, 4, 4], 1.0), Tensor::randn([1, 3, 4, 4], 1.0, 0.5, &mut rng)], 0)
            .unwrap();
    let (c_m, c_tau) =
        mk_analytic(m_cfg.clone(), c_vc.clone(), c_vc.mul_scalar(1.5).unwrap().sub_scalar(1.0).unwrap());
    assert_slice_close(
        &f32s(
            &sample_next_frame_from_noise(&c_m, &ctx, &act, &z0, &base.with_cfg_rescale(1.0)).unwrap().frame,
        ),
        &vec![2.0; 96],
        1e-5,
        0.0,
        "const guided",
    );
    sample_next_frame_from_noise(
        &c_m,
        &ctx,
        &act,
        &z0,
        &SampleConfig::new(OdeSolver::Euler, 1).with_context_noise_level(-0.0),
    )
    .unwrap();
    assert_eq!(*c_tau.lock().unwrap(), Some(0.0f32.to_bits()));

    let (c32, _) =
        mk_analytic(tiny_cfg(32, 1, 4), Tensor::zeros([1, 3, 32, 32]), Tensor::full([1, 3, 32, 32], -0.882));
    let mut c32_sc = SampleConfig::new(OdeSolver::Euler, 1).with_cfg_scale(2.0).with_cfg_rescale(1.0);
    c32_sc.clamp_output = false;
    let out32 = sample_next_frame_from_noise(
        &c32,
        &Tensor::zeros([1, 3, 32, 32]),
        &Tensor::from_slice(&[1u32], [1]).unwrap(),
        &Tensor::zeros([1, 3, 32, 32]),
        &c32_sc,
    )
    .unwrap();
    assert_slice_close(&f32s(&out32.frame), &vec![0.882; 3 * 1024], 1e-6, 0.0, "0.882 anchor");

    if let Some(dev) = gpu() {
        let alt: Vec<f32> = (0..48).map(|i| if i % 2 == 0 { 1000.0 } else { -1000.0 }).collect();
        let (f16_m, _) = mk_analytic(
            m_cfg,
            Tensor::from_slice(&alt, [1, 3, 4, 4])
                .unwrap()
                .to_device(dev)
                .unwrap()
                .to_dtype(DType::F16)
                .unwrap(),
            Tensor::zeros_with([1, 3, 4, 4], DType::F16, dev).unwrap(),
        );
        let mut sc = SampleConfig::new(OdeSolver::Euler, 1).with_cfg_scale(100.0).with_cfg_rescale(1.0);
        sc.clamp_output = false;
        let z = Tensor::zeros_with([1, 3, 4, 4], DType::F16, dev).unwrap();
        let out = sample_next_frame_from_noise(
            &f16_m,
            &z,
            &Tensor::from_slice(&[1u32], [1]).unwrap().to_device(dev).unwrap(),
            &z,
            &sc,
        )
        .unwrap();
        assert_eq!(out.frame.dtype(), DType::F16);
        assert_slice_close(&f32s(&out.frame), &alt, 1.0, 0.0, "F16 high-CFG");
    }
}

#[test]
fn deterministic_init_zero_noise_parity_and_rollout_engines() {
    let mut rng = Rng::seed(2025);
    let model = FlowWorldModel::new(tiny_cfg(16, 2, 4).with_reward_done(true), &mut Rng::seed(17)).unwrap();
    perturb_layers(&model, 2025, 0.15, &["out_conv.", "film.proj."]);
    let _g = no_grad();
    let (ctx, act_t) =
        (Tensor::randn([1, 6, 16, 16], 0.0, 0.4, &mut rng), Tensor::from_slice(&[2u32], [1]).unwrap());
    let det = SampleConfig::new(OdeSolver::Euler, 2)
        .with_schedule(TimeSchedule::Shifted(2.5))
        .with_deterministic_init(true);

    let (mut r1, mut r1c, mut r2) = (Rng::seed(111), Rng::seed(111), Rng::seed(999_999));
    let o1 = sample_next_frame(&model, &ctx, &act_t, &det, &mut r1).unwrap();
    let o2 = sample_next_frame(&model, &ctx, &act_t, &det, &mut r2).unwrap();
    let oz =
        sample_next_frame_from_noise(&model, &ctx, &act_t, &Tensor::zeros([1, 3, 16, 16]), &det).unwrap();
    assert!(
        bits(&o1.frame) == bits(&o2.frame)
            && bits(&o1.frame) == bits(&oz.frame)
            && r1.next_f32() == r1c.next_f32()
    );

    let mut ea = RolloutEngine::new(clone_flow_model(&model, Device::Cpu), det, 1).unwrap();
    let mut eb = RolloutEngine::new(clone_flow_model(&model, Device::Cpu), det, 42_424).unwrap();
    let mut es =
        RolloutEngine::new(clone_flow_model(&model, Device::Cpu), det.with_deterministic_init(false), 1)
            .unwrap();
    for (e, s) in [(&mut ea, 1), (&mut eb, 42_424), (&mut es, 1)] {
        e.reset_tensor(ctx.clone(), Some(s)).unwrap();
    }
    let actions = [Action::Discrete(1), Action::Discrete(3), Action::Discrete(0)];
    let mut single_frames = Vec::new();
    for a in &actions {
        let (sa, sb, ss) = (ea.step(a).unwrap(), eb.step(a).unwrap(), es.step(a).unwrap());
        assert!(bits(&sa.frame) == bits(&sb.frame) && bits(&sa.frame) != bits(&ss.frame));
        single_frames.push(sa.frame);
    }
    for mode in [BatchedNoiseMode::Shared, BatchedNoiseMode::Independent] {
        let mut beng = BatchedRolloutEngine::new(clone_flow_model(&model, Device::Cpu), det, 2, 777).unwrap();
        beng.set_noise_mode(mode);
        beng.reset_tensor_broadcast(ctx.clone(), Some(777)).unwrap();
        for (i, a) in actions.iter().enumerate() {
            let frames = beng.step_batch(&[a.clone(), a.clone()]).unwrap().frames.unwrap();
            let (b0, b1) = (frames.narrow(0, 0, 1).unwrap(), frames.narrow(0, 1, 1).unwrap());
            assert_eq!(bits(&b0), bits(&b1));
            assert_close(&b0, &single_frames[i], 1e-5, 0.0, &format!("{mode:?} step {i}"));
        }
    }
}

#[test]
fn flow_objective_discrete_cfg_dropout_and_done_one_hot_cpu_and_gpu_parity() {
    let (batch, ctx_len) = (4usize, 3usize);
    let logits_v = [1.2f32, -0.3, -0.5, 1.5, 0.4, 0.4, -2.0, 0.8];
    let (u32s, i64s) = (Arc::new(Mutex::new(Vec::<u32>::new())), Arc::new(Mutex::new(Vec::<i64>::new())));
    let (u32c, i64c, logits_t) =
        (u32s.clone(), i64s.clone(), Tensor::from_slice(&logits_v, [batch, 2]).unwrap());
    let cap = FnWorldModel::new(tiny_cfg(16, ctx_len, 5).with_reward_done(true), move |x, _, _, _, a| {
        let cpu = a.to_device(Device::Cpu)?;
        match cpu.dtype() {
            DType::U32 => *u32c.lock().unwrap() = cpu.to_vec::<u32>()?,
            _ => *i64c.lock().unwrap() = cpu.to_vec::<i64>()?,
        }
        let dl = if logits_t.device() == x.device() {
            logits_t.clone()
        } else {
            logits_t.to_device(x.device())?
        };
        Ok(VelocityOutput {
            velocity: Tensor::zeros_like(x)?,
            reward: None,
            done_logits: Some(dl),
            memory_out: None,
        })
    });
    let obj = FlowObjective::new(FlowObjectiveConfig {
        t_zero_prob: 1.0,
        cfg_drop_prob: 0.5,
        context_noise_prob: 0.0,
        done_loss_weight: 1.0,
        done_pos_weight: 3.5,
        ..Default::default()
    })
    .unwrap();
    let expected_ce: f32 = [false, true, true, false]
        .iter()
        .enumerate()
        .map(|(i, &pos)| {
            let (l0, l1) = (logits_v[i * 2], logits_v[i * 2 + 1]);
            let m = l0.max(l1);
            let lse = m + ((l0 - m).exp() + (l1 - m).exp()).ln();
            if pos { -3.5 * (l1 - lse) } else { -(l0 - lse) }
        })
        .sum::<f32>()
        / batch as f32;

    let (mut ref1_u32, mut ref2_u32, mut ref1_i64, mut ref2_i64) = (None, None, None, None);
    for dev in [Some(Device::Cpu), gpu()].into_iter().flatten() {
        let (x1, ctx) = (
            Tensor::zeros_with([batch, 3, 16, 16], DType::F32, dev).unwrap(),
            Tensor::zeros_with([batch, 9, 16, 16], DType::F32, dev).unwrap(),
        );
        let a1u = Tensor::from_slice(&[0u32, 1, 2, 3], [batch]).unwrap().to_device(dev).unwrap();
        let d_u8 = Tensor::from_slice(&[9u8, 0, 1, 2, 0, 7], [6])
            .unwrap()
            .to_device(dev)
            .unwrap()
            .narrow(0, 1, batch)
            .unwrap();
        let l = obj.compute_loss(&cap, &x1, &ctx, &a1u, None, Some(&d_u8), &mut Rng::seed(777)).unwrap();
        assert!((l.done - expected_ce).abs() < 1e-5);
        let g1u = u32s.lock().unwrap().clone();
        assert!(g1u.contains(&5) && g1u.iter().any(|&v| v < 5));
        if dev.is_cpu() {
            ref1_u32 = Some(g1u);
        } else {
            assert_eq!(Some(g1u), ref1_u32);
        }

        let a2u = Tensor::from_slice(&[0u32, 3, 1, 4, 1, 4, 2, 0, 2, 0, 3, 1], [ctx_len, batch])
            .unwrap()
            .to_device(dev)
            .unwrap()
            .transpose(0, 1)
            .unwrap();
        let d_st = Tensor::from_slice(&[9u8, 0, 7, 1, 8, 2, 6, 0], [batch, 2])
            .unwrap()
            .to_device(dev)
            .unwrap()
            .narrow(1, 1, 1)
            .unwrap();
        assert!(
            (obj.compute_loss(&cap, &x1, &ctx, &a2u, None, Some(&d_st), &mut Rng::seed(777)).unwrap().done
                - expected_ce)
                .abs()
                < 1e-5
        );
        let g2u = u32s.lock().unwrap().clone();
        if dev.is_cpu() {
            ref2_u32 = Some(g2u);
        } else {
            assert_eq!(Some(g2u), ref2_u32);
        }

        let a1i = Tensor::from_slice(&[0i64, 1, 2, 3], [batch]).unwrap().to_device(dev).unwrap();
        let d_i64 = Tensor::from_slice(&[0i64, 1, -3, 0], [batch]).unwrap().to_device(dev).unwrap();
        assert!(
            (obj.compute_loss(&cap, &x1, &ctx, &a1i, None, Some(&d_i64), &mut Rng::seed(777)).unwrap().done
                - expected_ce)
                .abs()
                < 1e-5
        );
        let g1i = i64s.lock().unwrap().clone();
        if dev.is_cpu() {
            ref1_i64 = Some(g1i);
        } else {
            assert_eq!(Some(g1i), ref1_i64);
        }

        let a2i = Tensor::from_slice(&[0i64, 1, 2, 3, 4, 0, 1, 2, 3, 4, 0, 1], [batch, ctx_len])
            .unwrap()
            .to_device(dev)
            .unwrap();
        obj.compute_loss(&cap, &x1, &ctx, &a2i, None, Some(&d_i64), &mut Rng::seed(777)).unwrap();
        let g2i = i64s.lock().unwrap().clone();
        if dev.is_cpu() {
            ref2_i64 = Some(g2i);
        } else {
            assert_eq!(Some(g2i), ref2_i64);
        }

        let ab1 = Tensor::from_slice(&[0u32, 1, 2, 3], [batch, 1]).unwrap().to_device(dev).unwrap();
        obj.compute_loss(&cap, &x1, &ctx, &ab1, None, None, &mut Rng::seed(777)).unwrap();
        assert_eq!(Some(u32s.lock().unwrap().clone()), ref1_u32);
        let nodrop = FlowObjective::new(FlowObjectiveConfig {
            t_zero_prob: 1.0,
            cfg_drop_prob: 1e-6,
            context_noise_prob: 0.0,
            ..Default::default()
        })
        .unwrap();
        nodrop.compute_loss(&cap, &x1, &ctx, &a1u, None, None, &mut Rng::seed(777)).unwrap();
        assert_eq!(u32s.lock().unwrap().as_slice(), &[0u32, 1, 2, 3]);
    }
}

#[test]
fn gpu_shifted_cfg_rescaled_deterministic_init_forward_plans_replay() {
    let Some(dev) = gpu() else { return };
    let mut rng = Rng::seed(404);
    let cpu_model =
        FlowWorldModel::new(tiny_cfg(32, 2, 5).with_reward_done(true), &mut Rng::seed(21)).unwrap();
    perturb_layers(&cpu_model, 404, 0.15, &["out_conv.", "film.proj."]);
    let cfg = SampleConfig::new(OdeSolver::Midpoint, 2)
        .with_cfg_scale(2.0)
        .with_cfg_rescale(0.7)
        .with_schedule(TimeSchedule::Shifted(3.0))
        .with_deterministic_init(true);
    let init_ctx = Tensor::randn([1, 6, 32, 32], 0.0, 0.4, &mut rng);
    let actions = [Action::Discrete(1), Action::Discrete(2), Action::Discrete(3), Action::Discrete(0)];

    let mut c_eng = RolloutEngine::new(clone_flow_model(&cpu_model, Device::Cpu), cfg, 10).unwrap();
    let mut g_eng = RolloutEngine::new(clone_flow_model(&cpu_model, dev), cfg, 9999).unwrap();
    c_eng.reset_tensor(init_ctx.clone(), Some(10)).unwrap();
    g_eng.reset_tensor(init_ctx.clone(), Some(9999)).unwrap();
    for (i, a) in actions.iter().enumerate() {
        assert_close(
            &g_eng.step(a).unwrap().frame,
            &c_eng.step(a).unwrap().frame,
            5e-3,
            0.0,
            &format!("single step {i}"),
        );
    }
    assert!(g_eng.plan_replays() >= 1, "refusal={:?}", g_eng.plan_refusal());
    let snap = g_eng.fork_state();
    let base_b = bits(&g_eng.step_with_config(&Action::Discrete(1), &cfg).unwrap().frame);
    for alt in [
        cfg.with_schedule(TimeSchedule::Cosine),
        cfg.with_cfg_rescale(0.0),
        cfg.with_deterministic_init(false),
    ] {
        g_eng.restore_state(snap.clone()).unwrap();
        assert_ne!(base_b, bits(&g_eng.step_with_config(&Action::Discrete(1), &alt).unwrap().frame));
    }

    let mut c_beng =
        BatchedRolloutEngine::new(clone_flow_model(&cpu_model, Device::Cpu), cfg, 2, 10).unwrap();
    let mut g_beng = BatchedRolloutEngine::new(clone_flow_model(&cpu_model, dev), cfg, 2, 8888).unwrap();
    c_beng.reset_tensor_broadcast(init_ctx.clone(), Some(10)).unwrap();
    g_beng.reset_tensor_broadcast(init_ctx, Some(8888)).unwrap();
    for (i, a) in actions.iter().enumerate() {
        let pair = [a.clone(), Action::Discrete((i as u32 + 1) % 5)];
        assert_close(
            g_beng.step_batch(&pair).unwrap().frames.as_ref().unwrap(),
            c_beng.step_batch(&pair).unwrap().frames.as_ref().unwrap(),
            5e-3,
            0.0,
            &format!("batched step {i}"),
        );
    }
    assert!(g_beng.plan_replays() >= 1, "refusal={:?}", g_beng.plan_refusal());
    g_beng.set_noise_mode(BatchedNoiseMode::Shared);
    let bsnap = g_beng.fork_state();
    let bpair = [Action::Discrete(1), Action::Discrete(2)];
    let b_base = bits(g_beng.step_batch_with_config(&bpair, &cfg).unwrap().frames.as_ref().unwrap());
    for alt in [
        cfg.with_schedule(TimeSchedule::Shifted(1.5)),
        cfg.with_cfg_rescale(0.0),
        cfg.with_deterministic_init(false),
    ] {
        g_beng.restore_state(bsnap.clone()).unwrap();
        assert_ne!(
            b_base,
            bits(g_beng.step_batch_with_config(&bpair, &alt).unwrap().frames.as_ref().unwrap())
        );
    }
}
