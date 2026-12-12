//! Tests for `TimeSchedule`, CFG variance rescaling (`cfg_rescale`), deterministic zero-noise
//! initialization (`deterministic_init`), zero-sync `FlowObjective` discrete CFG dropout &
//! binary one-hot `done` targets (CPU & GPU parity), and `ForwardPlans` plan-key isolation.

use std::sync::Mutex;

use folo_core::rng::Rng;
use folo_core::{DType, Device, Tensor, no_grad};
use folo_data::world::Action;
use folo_nn::Module;
use folo_world::{
    BatchedNoiseMode, BatchedRolloutEngine, FlowObjective, FlowObjectiveConfig, FlowWorldModel, OdeSolver,
    RolloutEngine, SampleConfig, TimeSchedule, VelocityOutput, WorldActionConfig, WorldModel,
    WorldModelConfig, sample_next_frame, sample_next_frame_from_noise,
};

use super::common::{
    assert_close, assert_slice_close, bits, clone_flow_model, f32s, gpu, perturb_layers, tiny_cfg,
};

fn sample_std(vals: &[f32]) -> f32 {
    let mean = vals.iter().copied().sum::<f32>() / (vals.len() as f32);
    (vals.iter().map(|&v| (v - mean).powi(2)).sum::<f32>() / (vals.len() as f32)).sqrt()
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
    struct LinearVel {
        cfg: WorldModelConfig,
        seen: Mutex<Vec<f32>>,
    }
    impl Module for LinearVel {}
    impl WorldModel for LinearVel {
        fn config(&self) -> &WorldModelConfig {
            &self.cfg
        }
        fn predict_velocity(
            &self,
            x: &Tensor,
            _: &Tensor,
            t: &Tensor,
            _: &Tensor,
            _: &Tensor,
        ) -> folo_world::Result<VelocityOutput> {
            let tv = t.to_vec::<f32>()?[0];
            self.seen.lock().unwrap().push(tv);
            Ok(VelocityOutput {
                velocity: Tensor::full_with(x.dims(), (2.0 * tv) as f64, x.dtype(), x.device())?,
                reward: None,
                done_logits: None,
                memory_out: None,
            })
        }
    }
    let (m_cfg, ctx, z0, act, n) = (
        tiny_cfg(16, 1, 2),
        Tensor::zeros([1, 3, 16, 16]),
        Tensor::zeros([1, 3, 16, 16]),
        Tensor::from_slice(&[0u32], [1]).unwrap(),
        4usize,
    );
    for sched in [TimeSchedule::Uniform, TimeSchedule::Shifted(3.0), TimeSchedule::Cosine] {
        for solver in [OdeSolver::Euler, OdeSolver::Midpoint, OdeSolver::Heun] {
            let m = LinearVel { cfg: m_cfg.clone(), seen: Default::default() };
            let mut sc = SampleConfig::new(solver, n).with_schedule(sched);
            sc.clamp_output = false;
            let got = f32s(&sample_next_frame_from_noise(&m, &ctx, &act, &z0, &sc).unwrap().frame)[0];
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
    struct AnalyticCfg {
        cfg: WorldModelConfig,
        vc: Tensor,
        vu: Tensor,
        tau_bits: Mutex<Option<u32>>,
    }
    impl Module for AnalyticCfg {}
    impl WorldModel for AnalyticCfg {
        fn config(&self) -> &WorldModelConfig {
            &self.cfg
        }
        fn predict_velocity(
            &self,
            _: &Tensor,
            _: &Tensor,
            _: &Tensor,
            tau: &Tensor,
            a: &Tensor,
        ) -> folo_world::Result<VelocityOutput> {
            *self.tau_bits.lock().unwrap() =
                Some(tau.to_device(Device::Cpu)?.to_dtype(DType::F32)?.to_vec::<f32>()?[0].to_bits());
            let WorldActionConfig::Discrete { num_actions } = self.cfg.action else { unreachable!() };
            let v = if a.to_device(Device::Cpu)?.to_vec::<u32>()?[0] == num_actions as u32 {
                self.vu.clone()
            } else {
                self.vc.clone()
            };
            Ok(VelocityOutput { velocity: v, reward: None, done_logits: None, memory_out: None })
        }
    }
    let mut rng = Rng::seed(101);
    let m_cfg = tiny_cfg(16, 1, 4);
    let vc = Tensor::cat(
        &[Tensor::randn([1, 3, 4, 4], 0.2, 0.5, &mut rng), Tensor::randn([1, 3, 4, 4], -0.4, 2.0, &mut rng)],
        0,
    )
    .unwrap();
    let vu = Tensor::randn([2, 3, 4, 4], 0.0, 0.3, &mut rng);
    let model =
        AnalyticCfg { cfg: m_cfg.clone(), vc: vc.clone(), vu: vu.clone(), tau_bits: Default::default() };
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

    // Zero-variance, constant guided fallback, and constant 32x32 anchor + `-0.0` tau normalization.
    let zero_m = AnalyticCfg {
        cfg: m_cfg.clone(),
        vc: Tensor::zeros([2, 3, 4, 4]),
        vu: Tensor::zeros([2, 3, 4, 4]),
        tau_bits: Default::default(),
    };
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
    let c_vu = c_vc.mul_scalar(1.5).unwrap().sub_scalar(1.0).unwrap();
    let c_m = AnalyticCfg { cfg: m_cfg.clone(), vc: c_vc, vu: c_vu, tau_bits: Default::default() };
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
    assert_eq!(*c_m.tau_bits.lock().unwrap(), Some(0.0f32.to_bits()));

    let c32 = AnalyticCfg {
        cfg: tiny_cfg(32, 1, 4),
        vc: Tensor::zeros([1, 3, 32, 32]),
        vu: Tensor::full([1, 3, 32, 32], -0.882),
        tau_bits: Default::default(),
    };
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

    // F16 high-CFG on GPU widens to F32 before forming guided velocity.
    if let Some(dev) = gpu() {
        let alt: Vec<f32> = (0..48).map(|i| if i % 2 == 0 { 1000.0 } else { -1000.0 }).collect();
        let f16_m = AnalyticCfg {
            cfg: m_cfg,
            vc: Tensor::from_slice(&alt, [1, 3, 4, 4])
                .unwrap()
                .to_device(dev)
                .unwrap()
                .to_dtype(DType::F16)
                .unwrap(),
            vu: Tensor::zeros_with([1, 3, 4, 4], DType::F16, dev).unwrap(),
            tau_bits: Default::default(),
        };
        let mut sc = SampleConfig::new(OdeSolver::Euler, 1).with_cfg_scale(100.0).with_cfg_rescale(1.0);
        sc.clamp_output = false;
        let out = sample_next_frame_from_noise(
            &f16_m,
            &Tensor::zeros_with([1, 3, 4, 4], DType::F16, dev).unwrap(),
            &Tensor::from_slice(&[1u32], [1]).unwrap().to_device(dev).unwrap(),
            &Tensor::zeros_with([1, 3, 4, 4], DType::F16, dev).unwrap(),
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
    assert_eq!(bits(&o1.frame), bits(&o2.frame));
    assert_eq!(bits(&o1.frame), bits(&oz.frame));
    assert_eq!(r1.next_f32(), r1c.next_f32());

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
    struct CapModel {
        cfg: WorldModelConfig,
        u32s: Mutex<Vec<u32>>,
        i64s: Mutex<Vec<i64>>,
        logits: Tensor,
    }
    impl Module for CapModel {}
    impl WorldModel for CapModel {
        fn config(&self) -> &WorldModelConfig {
            &self.cfg
        }
        fn predict_velocity(
            &self,
            x: &Tensor,
            _: &Tensor,
            _: &Tensor,
            _: &Tensor,
            a: &Tensor,
        ) -> folo_world::Result<VelocityOutput> {
            let cpu = a.to_device(Device::Cpu)?;
            match cpu.dtype() {
                DType::U32 => *self.u32s.lock().unwrap() = cpu.to_vec::<u32>()?,
                _ => *self.i64s.lock().unwrap() = cpu.to_vec::<i64>()?,
            }
            let dl = if self.logits.device() == x.device() {
                self.logits.clone()
            } else {
                self.logits.to_device(x.device())?
            };
            Ok(VelocityOutput {
                velocity: Tensor::zeros_like(x)?,
                reward: None,
                done_logits: Some(dl),
                memory_out: None,
            })
        }
    }
    let (batch, ctx_len) = (4usize, 3usize);
    let logits_v = [1.2f32, -0.3, -0.5, 1.5, 0.4, 0.4, -2.0, 0.8];
    let cap = CapModel {
        cfg: tiny_cfg(16, ctx_len, 5).with_reward_done(true),
        u32s: Default::default(),
        i64s: Default::default(),
        logits: Tensor::from_slice(&logits_v, [batch, 2]).unwrap(),
    };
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

    let mut devices = vec![Device::Cpu];
    if let Some(d) = gpu() {
        devices.push(d);
    }
    let (mut ref1_u32, mut ref2_u32, mut ref1_i64, mut ref2_i64) = (None, None, None, None);

    for &dev in &devices {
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
        let g1u = cap.u32s.lock().unwrap().clone();
        assert!(g1u.contains(&5) && g1u.iter().any(|&v| v < 5));
        if dev.is_cpu() {
            ref1_u32 = Some(g1u);
        } else {
            assert_eq!(Some(g1u), ref1_u32);
        }

        // Strided [B, L] U32 + strided U8 done.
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
        let l2 = obj.compute_loss(&cap, &x1, &ctx, &a2u, None, Some(&d_st), &mut Rng::seed(777)).unwrap();
        assert!((l2.done - expected_ce).abs() < 1e-5);
        let g2u = cap.u32s.lock().unwrap().clone();
        if dev.is_cpu() {
            ref2_u32 = Some(g2u);
        } else {
            assert_eq!(Some(g2u), ref2_u32);
        }

        // I64 [B] & [B, L] with negative non-zero done flag (-3).
        let a1i = Tensor::from_slice(&[0i64, 1, 2, 3], [batch]).unwrap().to_device(dev).unwrap();
        let d_i64 = Tensor::from_slice(&[0i64, 1, -3, 0], [batch]).unwrap().to_device(dev).unwrap();
        let li = obj.compute_loss(&cap, &x1, &ctx, &a1i, None, Some(&d_i64), &mut Rng::seed(777)).unwrap();
        assert!((li.done - expected_ce).abs() < 1e-5);
        let g1i = cap.i64s.lock().unwrap().clone();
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
        let g2i = cap.i64s.lock().unwrap().clone();
        if dev.is_cpu() {
            ref2_i64 = Some(g2i);
        } else {
            assert_eq!(Some(g2i), ref2_i64);
        }

        // [B, 1] U32 when context_len > 1 + positive tiny cfg_drop_prob that drops 0 rows.
        let ab1 = Tensor::from_slice(&[0u32, 1, 2, 3], [batch, 1]).unwrap().to_device(dev).unwrap();
        obj.compute_loss(&cap, &x1, &ctx, &ab1, None, None, &mut Rng::seed(777)).unwrap();
        assert_eq!(Some(cap.u32s.lock().unwrap().clone()), ref1_u32);
        let nodrop = FlowObjective::new(FlowObjectiveConfig {
            t_zero_prob: 1.0,
            cfg_drop_prob: 1e-6,
            context_noise_prob: 0.0,
            ..Default::default()
        })
        .unwrap();
        nodrop.compute_loss(&cap, &x1, &ctx, &a1u, None, None, &mut Rng::seed(777)).unwrap();
        assert_eq!(cap.u32s.lock().unwrap().as_slice(), &[0u32, 1, 2, 3]);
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

    // Single-stream RolloutEngine GPU parity + ForwardPlans replay + plan-key isolation.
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

    // BatchedRolloutEngine GPU parity + ForwardPlans replay + plan-key isolation.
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
