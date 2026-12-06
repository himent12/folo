//! Tests for `TimeSchedule`, CFG variance rescaling (`cfg_rescale`), deterministic zero-noise
//! initialization (`deterministic_init`), zero-sync `FlowObjective` discrete CFG dropout and
//! binary one-hot `done` targets (CPU & GPU parity), and `ForwardPlans` plan-key isolation.

use std::sync::Mutex;

use folo_core::rng::Rng;
use folo_core::{DType, Device, Tensor, no_grad};
use folo_data::world::Action;
use folo_nn::Module;
use folo_world::{
    BatchedNoiseMode, BatchedRolloutEngine, FlowObjective, FlowObjectiveConfig, FlowWorldModel, OdeSolver,
    RolloutEngine, SampleConfig, TimeSchedule, VelocityOutput, WorldActionConfig, WorldModel,
    WorldModelConfig, WorldScale, sample_next_frame, sample_next_frame_from_noise,
};

fn gpu() -> Option<Device> {
    let ctx = match folo_gpu::GpuContext::shared() {
        Ok(c) => c,
        Err(e) => {
            eprintln!("note: skipping GPU test, no adapter: {e}");
            return None;
        }
    };
    if ctx.summary().device_type == "Cpu" && std::env::var("FOLO_GPU_TEST_SOFTWARE").is_err() {
        eprintln!("note: skipping GPU test on software adapter {}", ctx.summary().name);
        return None;
    }
    folo_gpu::init().ok()
}

fn cpu_f32s(t: &Tensor) -> Vec<f32> {
    t.to_device(Device::Cpu).unwrap().to_vec::<f32>().unwrap()
}

fn cpu_bits(t: &Tensor) -> Vec<u32> {
    cpu_f32s(t).into_iter().map(f32::to_bits).collect()
}

fn assert_close(got: &[f32], want: &[f32], atol: f32, label: &str) {
    assert_eq!(got.len(), want.len(), "{label}: length mismatch");
    for (i, (&a, &b)) in got.iter().zip(want).enumerate() {
        assert!((a - b).abs() <= atol, "{label}[{i}]: got {a}, want {b} (atol {atol})");
    }
}

fn sample_std(vals: &[f32]) -> f32 {
    let mean = vals.iter().copied().sum::<f32>() / (vals.len() as f32);
    let var = vals.iter().map(|&v| (v - mean) * (v - mean)).sum::<f32>() / (vals.len() as f32);
    var.sqrt()
}

fn clone_flow_model(src: &FlowWorldModel, dev: Device) -> FlowWorldModel {
    let mut dst = FlowWorldModel::new(src.config().clone(), &mut Rng::seed(999)).unwrap();
    let _g = no_grad();
    for (d, s) in dst.named_tensors().iter().zip(src.named_tensors()) {
        let s_cpu = s.tensor.to_device(Device::Cpu).unwrap();
        d.tensor.copy_from(&s_cpu).unwrap();
    }
    if !dev.is_cpu() {
        dst.to_device(dev).unwrap();
    }
    dst
}

#[test]
fn time_schedule_bounds_monotonicity_validation_and_serde() {
    let valid_schedules = [
        TimeSchedule::Uniform,
        TimeSchedule::Shifted(0.3),
        TimeSchedule::Shifted(1.0),
        TimeSchedule::Shifted(3.0),
        TimeSchedule::Cosine,
    ];
    for sched in valid_schedules {
        sched.validate().unwrap();
        assert_eq!(sched.t_at(0, 0), 0.0);
        for n in [1usize, 2, 4, 8, 16] {
            assert_eq!(sched.t_at(0, n), 0.0, "{sched:?} n={n} step=0");
            assert_eq!(sched.t_at(n, n), 1.0, "{sched:?} n={n} step=n");
            assert_eq!(sched.t_at(n + 3, n), 1.0, "{sched:?} n={n} step>n");
            let mut prev = 0.0f32;
            for k in 1..=n {
                let tk = sched.t_at(k, n);
                assert!(tk.is_finite() && tk > prev && tk <= 1.0, "{sched:?} n={n} k={k}: {tk} <= {prev}");
                prev = tk;
            }
        }
    }

    // Analytic identities.
    for k in 0..=8 {
        assert!(
            (TimeSchedule::Shifted(1.0).t_at(k, 8) - TimeSchedule::Uniform.t_at(k, 8)).abs() < 1e-6,
            "Shifted(1.0) must equal Uniform at k={k}"
        );
    }
    assert!((TimeSchedule::Shifted(3.0).t_at(1, 2) - 0.75).abs() < 1e-6);
    assert!((TimeSchedule::Shifted(0.5).t_at(1, 2) - (1.0 / 3.0)).abs() < 1e-6);
    assert!((TimeSchedule::Cosine.t_at(2, 4) - 0.5).abs() < 1e-6);
    assert!(TimeSchedule::Cosine.t_at(1, 4) < 0.25);
    assert!(TimeSchedule::Cosine.t_at(3, 4) > 0.75);

    // Invalid shift values must fail validation.
    for bad in [0.0f32, -0.5, f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        assert!(TimeSchedule::Shifted(bad).validate().is_err(), "expected invalid shift {bad}");
        assert!(SampleConfig::default().with_schedule(TimeSchedule::Shifted(bad)).validate().is_err());
    }

    // Serde round-trip for TimeSchedule and SampleConfig.
    for sched in [TimeSchedule::Uniform, TimeSchedule::Shifted(2.5), TimeSchedule::Cosine] {
        let s = serde_json::to_string(&sched).unwrap();
        let back: TimeSchedule = serde_json::from_str(&s).unwrap();
        assert_eq!(back, sched);
    }
    let rich = SampleConfig::new(OdeSolver::Heun, 6)
        .with_cfg_scale(2.0)
        .with_schedule(TimeSchedule::Shifted(3.0))
        .with_cfg_rescale(0.7)
        .with_deterministic_init(true);
    rich.validate().unwrap();
    let rich_json = serde_json::to_string(&rich).unwrap();
    let rich_back: SampleConfig = serde_json::from_str(&rich_json).unwrap();
    assert_eq!(rich_back, rich);

    // Legacy SampleConfig JSON omitting newer fields must preserve backward-compatible defaults.
    let legacy_json = r#"{"solver":"midpoint","num_steps":3,"cfg_scale":1.5,"context_noise_level":0.1,"clamp_output":false}"#;
    let legacy: SampleConfig = serde_json::from_str(legacy_json).unwrap();
    assert_eq!(legacy.solver, OdeSolver::Midpoint);
    assert_eq!(legacy.num_steps, 3);
    assert_eq!(legacy.cfg_scale, 1.5);
    assert_eq!(legacy.context_noise_level, 0.1);
    assert!(!legacy.clamp_output);
    assert_eq!(legacy.schedule, TimeSchedule::Uniform);
    assert_eq!(legacy.cfg_rescale, 0.0);
    assert!(!legacy.deterministic_init);
}

#[test]
fn non_uniform_time_schedules_step_correctly_across_all_solvers() {
    // Model with analytic velocity v(t) = 2 * t, whose exact integral over [0, 1] is 1.0.
    struct LinearTimeVelModel {
        cfg: WorldModelConfig,
        seen_t: Mutex<Vec<f32>>,
    }
    impl Module for LinearTimeVelModel {}
    impl WorldModel for LinearTimeVelModel {
        fn config(&self) -> &WorldModelConfig {
            &self.cfg
        }
        fn predict_velocity(
            &self,
            x_t: &Tensor,
            _context: &Tensor,
            t: &Tensor,
            _tau: &Tensor,
            _action: &Tensor,
        ) -> folo_world::Result<VelocityOutput> {
            let tv = t.to_vec::<f32>()?[0];
            self.seen_t.lock().unwrap().push(tv);
            let v = Tensor::full_with(x_t.dims(), (2.0 * tv) as f64, x_t.dtype(), x_t.device())?;
            Ok(VelocityOutput { velocity: v, reward: None, done_logits: None, memory_out: None })
        }
    }

    let m_cfg = WorldModelConfig::new(
        WorldScale::TinyTest,
        [16, 16],
        1,
        WorldActionConfig::Discrete { num_actions: 2 },
    );
    let ctx = Tensor::zeros([1, 3, 16, 16]);
    let z0 = Tensor::zeros([1, 3, 16, 16]);
    let act = Tensor::from_slice(&[0u32], [1]).unwrap();
    let n = 4usize;

    for sched in [TimeSchedule::Uniform, TimeSchedule::Shifted(3.0), TimeSchedule::Cosine] {
        // 1. Midpoint integrates linear-in-t velocity v(t) = 2*t EXACTLY on any non-uniform grid.
        let model = LinearTimeVelModel { cfg: m_cfg.clone(), seen_t: Default::default() };
        let mut sc = SampleConfig::new(OdeSolver::Midpoint, n).with_schedule(sched);
        sc.clamp_output = false;
        let out = sample_next_frame_from_noise(&model, &ctx, &act, &z0, &sc).unwrap();
        let vals = cpu_f32s(&out.frame);
        assert!(
            vals.iter().all(|&v| (v - 1.0).abs() < 1e-5),
            "Midpoint on {sched:?} must integrate 2*t to 1.0, got {}",
            vals[0]
        );
        let seen = model.seen_t.lock().unwrap().clone();
        let mut want_t = Vec::new();
        for k in 0..n {
            let t0 = sched.t_at(k, n);
            let t1 = sched.t_at(k + 1, n);
            want_t.push(t0);
            want_t.push(0.5 * (t0 + t1));
        }
        assert_close(&seen, &want_t, 1e-6, &format!("Midpoint t-grid {sched:?}"));

        // 2. Euler evaluates at t_k and integrates sum_k 2 * t_k * (t_{k+1} - t_k).
        let model_e = LinearTimeVelModel { cfg: m_cfg.clone(), seen_t: Default::default() };
        let mut sc_e = SampleConfig::new(OdeSolver::Euler, n).with_schedule(sched);
        sc_e.clamp_output = false;
        let out_e = sample_next_frame_from_noise(&model_e, &ctx, &act, &z0, &sc_e).unwrap();
        let want_euler: f32 =
            (0..n).map(|k| 2.0 * sched.t_at(k, n) * (sched.t_at(k + 1, n) - sched.t_at(k, n))).sum();
        assert!((cpu_f32s(&out_e.frame)[0] - want_euler).abs() < 1e-5, "Euler {sched:?}");

        // 3. Heun integrates trapezoidal on steps 0..n-1 and Euler on the final step (EDM Alg. 1).
        let model_h = LinearTimeVelModel { cfg: m_cfg.clone(), seen_t: Default::default() };
        let mut sc_h = SampleConfig::new(OdeSolver::Heun, n).with_schedule(sched);
        sc_h.clamp_output = false;
        let out_h = sample_next_frame_from_noise(&model_h, &ctx, &act, &z0, &sc_h).unwrap();
        let mut want_heun = 0.0f32;
        for k in 0..n {
            let t0 = sched.t_at(k, n);
            let t1 = sched.t_at(k + 1, n);
            let dt = t1 - t0;
            if k + 1 < n {
                want_heun += 0.5 * (2.0 * t0 + 2.0 * t1) * dt;
            } else {
                want_heun += (2.0 * t0) * dt;
            }
        }
        assert!((cpu_f32s(&out_h.frame)[0] - want_heun).abs() < 1e-5, "Heun {sched:?}");
    }
}

#[test]
fn cfg_rescale_numerical_accuracy_validation_and_zero_variance_safety() {
    for bad in [-0.01f32, 1.01, f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        assert!(SampleConfig::default().with_cfg_rescale(bad).validate().is_err(), "bad cfg_rescale {bad}");
    }

    // Mock model returning distinct known per-sample `v_cond` and `v_uncond` for B = 2.
    struct AnalyticCfgModel {
        cfg: WorldModelConfig,
        v_cond: Tensor,
        v_uncond: Tensor,
    }
    impl Module for AnalyticCfgModel {}
    impl WorldModel for AnalyticCfgModel {
        fn config(&self) -> &WorldModelConfig {
            &self.cfg
        }
        fn predict_velocity(
            &self,
            _x_t: &Tensor,
            _context: &Tensor,
            _t: &Tensor,
            _tau: &Tensor,
            action: &Tensor,
        ) -> folo_world::Result<VelocityOutput> {
            let WorldActionConfig::Discrete { num_actions } = self.cfg.action else { unreachable!() };
            let first = action.to_device(Device::Cpu)?.to_vec::<u32>()?[0];
            let v = if first == num_actions as u32 { self.v_uncond.clone() } else { self.v_cond.clone() };
            Ok(VelocityOutput { velocity: v, reward: None, done_logits: None, memory_out: None })
        }
    }

    let m_cfg = WorldModelConfig::new(
        WorldScale::TinyTest,
        [16, 16],
        1,
        WorldActionConfig::Discrete { num_actions: 4 },
    );
    let mut rng = Rng::seed(101);
    let b0_cond = Tensor::randn([1, 3, 4, 4], 0.2, 0.5, &mut rng);
    let b1_cond = Tensor::randn([1, 3, 4, 4], -0.4, 2.0, &mut rng);
    let v_cond = Tensor::cat(&[b0_cond, b1_cond], 0).unwrap();
    let v_uncond = Tensor::randn([2, 3, 4, 4], 0.0, 0.3, &mut rng);

    let model = AnalyticCfgModel { cfg: m_cfg.clone(), v_cond: v_cond.clone(), v_uncond: v_uncond.clone() };
    let ctx = Tensor::zeros([2, 3, 4, 4]);
    let z0 = Tensor::zeros([2, 3, 4, 4]);
    let act = Tensor::from_slice(&[1u32, 2], [2]).unwrap();
    let cfg_scale = 3.0f32;

    let mut base_sc = SampleConfig::new(OdeSolver::Euler, 1).with_cfg_scale(cfg_scale);
    base_sc.clamp_output = false;

    // 1. cfg_rescale == 0.0 matches unrescaled CFG bit-for-bit.
    let out_raw = sample_next_frame_from_noise(&model, &ctx, &act, &z0, &base_sc).unwrap();
    let want_cfg = v_uncond.add(&v_cond.sub(&v_uncond).unwrap().mul_scalar(cfg_scale).unwrap()).unwrap();
    assert_eq!(cpu_bits(&out_raw.frame), cpu_bits(&want_cfg), "cfg_rescale=0.0 must match unrescaled CFG");

    // 2. cfg_rescale == 1.0 matches std(v_cond) per sample independently!
    let out_full =
        sample_next_frame_from_noise(&model, &ctx, &act, &z0, &base_sc.with_cfg_rescale(1.0)).unwrap();
    let vc_vals = cpu_f32s(&v_cond);
    let vcfg_vals = cpu_f32s(&want_cfg);
    let vfull_vals = cpu_f32s(&out_full.frame);
    let per = 3 * 4 * 4;
    for bi in 0..2 {
        let s_cond = sample_std(&vc_vals[bi * per..(bi + 1) * per]);
        let s_full = sample_std(&vfull_vals[bi * per..(bi + 1) * per]);
        assert!(
            (s_full - s_cond).abs() < 1e-5,
            "sample {bi}: cfg_rescale=1.0 std {s_full} != std(v_cond) {s_cond}"
        );
    }

    // 3. cfg_rescale == 0.7 blends linearly between rescaled and unrescaled CFG.
    let phi = 0.7f32;
    let out_blend =
        sample_next_frame_from_noise(&model, &ctx, &act, &z0, &base_sc.with_cfg_rescale(phi)).unwrap();
    let want_blend: Vec<f32> =
        vfull_vals.iter().zip(&vcfg_vals).map(|(&vr, &vc)| phi * vr + (1.0 - phi) * vc).collect();
    assert_close(&cpu_f32s(&out_blend.frame), &want_blend, 1e-5, "cfg_rescale=0.7 blend");

    // 4. Zero-variance safety: zero and non-zero constant guided velocities never produce NaN/Inf,
    //    never zero out a constant velocity, and never blow up by 1/1e-6.
    let zero_model = AnalyticCfgModel {
        cfg: m_cfg.clone(),
        v_cond: Tensor::zeros([2, 3, 4, 4]),
        v_uncond: Tensor::zeros([2, 3, 4, 4]),
    };
    for phi_test in [0.7f32, 1.0] {
        let out_z =
            sample_next_frame_from_noise(&zero_model, &ctx, &act, &z0, &base_sc.with_cfg_rescale(phi_test))
                .unwrap();
        let zv = cpu_f32s(&out_z.frame);
        assert!(zv.iter().all(|&v| v == 0.0), "zero-variance cfg_rescale={phi_test} must stay 0.0");
    }
    // Non-zero constant guided field with non-zero std_cond (cancellation case) and zero std_cond.
    let const_guided_v_cond =
        Tensor::cat(&[Tensor::full([1, 3, 4, 4], 1.0), Tensor::randn([1, 3, 4, 4], 1.0, 0.5, &mut rng)], 0)
            .unwrap();
    // Choose v_uncond so guided = v_uncond + 3*(v_cond - v_uncond) = 3*v_cond - 2*v_uncond == const(2.0):
    // v_uncond = (3*v_cond - 2.0) / 2.0
    let const_guided_v_uncond = const_guided_v_cond.mul_scalar(1.5).unwrap().sub_scalar(1.0).unwrap();
    let const_model =
        AnalyticCfgModel { cfg: m_cfg.clone(), v_cond: const_guided_v_cond, v_uncond: const_guided_v_uncond };
    let out_const =
        sample_next_frame_from_noise(&const_model, &ctx, &act, &z0, &base_sc.with_cfg_rescale(1.0)).unwrap();
    assert_close(&cpu_f32s(&out_const.frame), &vec![2.0; 2 * 3 * 4 * 4], 1e-5, "constant guided fallback");

    // 5. When cfg_scale == 1.0, cfg_rescale has no effect and returns exact v_cond.
    let mut no_cfg_sc = SampleConfig::new(OdeSolver::Euler, 1).with_cfg_scale(1.0).with_cfg_rescale(1.0);
    no_cfg_sc.clamp_output = false;
    let out_nocfg = sample_next_frame_from_noise(&model, &ctx, &act, &z0, &no_cfg_sc).unwrap();
    assert_eq!(cpu_bits(&out_nocfg.frame), cpu_bits(&v_cond));

    // 6. R1 regression: F16 guidance on GPU must widen to F32 before forming
    //    `v_uncond + s*(v_cond - v_uncond)` so large cfg_scale cannot overflow F16 (max 65504)
    //    before cfg_rescale scales it back down.
    let f16_act_cpu = Tensor::from_slice(&[1u32], [1]).unwrap();
    if let Some(dev) = gpu() {
        let mut alt_vals = vec![0.0f32; 3 * 4 * 4];
        for (i, v) in alt_vals.iter_mut().enumerate() {
            *v = if i % 2 == 0 { 1000.0 } else { -1000.0 };
        }
        let f16_v_cond = Tensor::from_slice(&alt_vals, [1, 3, 4, 4])
            .unwrap()
            .to_device(dev)
            .unwrap()
            .to_dtype(DType::F16)
            .unwrap();
        let f16_v_uncond = Tensor::zeros_with([1, 3, 4, 4], DType::F16, dev).unwrap();
        let f16_model = AnalyticCfgModel { cfg: m_cfg.clone(), v_cond: f16_v_cond, v_uncond: f16_v_uncond };
        let f16_ctx = Tensor::zeros_with([1, 3, 4, 4], DType::F16, dev).unwrap();
        let f16_z0 = Tensor::zeros_with([1, 3, 4, 4], DType::F16, dev).unwrap();
        let f16_act = f16_act_cpu.to_device(dev).unwrap();
        let mut f16_sc = SampleConfig::new(OdeSolver::Euler, 1).with_cfg_scale(100.0).with_cfg_rescale(1.0);
        f16_sc.clamp_output = false;
        let out_f16 = sample_next_frame_from_noise(&f16_model, &f16_ctx, &f16_act, &f16_z0, &f16_sc).unwrap();
        assert_eq!(out_f16.frame.dtype(), DType::F16);
        let f16_got = out_f16
            .frame
            .to_dtype(DType::F32)
            .unwrap()
            .to_device(Device::Cpu)
            .unwrap()
            .to_vec::<f32>()
            .unwrap();
        assert!(f16_got.iter().all(|v| v.is_finite()), "F16 rescaled CFG must not overflow: {f16_got:?}");
        assert_close(&f16_got, &alt_vals, 1.0, "F16 high-CFG rescaled velocity");
    }

    // 7. R1 regression: exactly constant [1, 3, 32, 32] field filled with 0.882f32 must reduce to
    //    exact zero std after anchoring rather than triggering F32 reduction roundoff (~2.44e-6).
    let const32_cfg = WorldModelConfig::new(
        WorldScale::TinyTest,
        [32, 32],
        1,
        WorldActionConfig::Discrete { num_actions: 4 },
    );
    let const32_model = AnalyticCfgModel {
        cfg: const32_cfg,
        v_cond: Tensor::zeros([1, 3, 32, 32]),
        v_uncond: Tensor::full([1, 3, 32, 32], -0.882),
    };
    let mut c32_sc = SampleConfig::new(OdeSolver::Euler, 1).with_cfg_scale(2.0).with_cfg_rescale(1.0);
    c32_sc.clamp_output = false;
    let out_c32 = sample_next_frame_from_noise(
        &const32_model,
        &Tensor::zeros([1, 3, 32, 32]),
        &f16_act_cpu,
        &Tensor::zeros([1, 3, 32, 32]),
        &c32_sc,
    )
    .unwrap();
    assert_close(&cpu_f32s(&out_c32.frame), &vec![0.882; 3 * 32 * 32], 1e-6, "0.882 constant 32x32 field");

    // 8. R1 regression: signed `-0.0` context_noise_level is normalized to `+0.0` in `tau`.
    struct TauCaptureModel {
        cfg: WorldModelConfig,
        tau_bits: Mutex<Option<u32>>,
    }
    impl Module for TauCaptureModel {}
    impl WorldModel for TauCaptureModel {
        fn config(&self) -> &WorldModelConfig {
            &self.cfg
        }
        fn predict_velocity(
            &self,
            x_t: &Tensor,
            _context: &Tensor,
            _t: &Tensor,
            tau: &Tensor,
            _action: &Tensor,
        ) -> folo_world::Result<VelocityOutput> {
            *self.tau_bits.lock().unwrap() = Some(tau.to_vec::<f32>()?[0].to_bits());
            Ok(VelocityOutput {
                velocity: Tensor::zeros_like(x_t)?,
                reward: None,
                done_logits: None,
                memory_out: None,
            })
        }
    }
    let tau_cap = TauCaptureModel { cfg: m_cfg, tau_bits: Default::default() };
    let neg_zero_cfg = SampleConfig::new(OdeSolver::Euler, 1).with_context_noise_level(-0.0);
    sample_next_frame_from_noise(&tau_cap, &ctx, &act, &z0, &neg_zero_cfg).unwrap();
    assert_eq!(
        *tau_cap.tau_bits.lock().unwrap(),
        Some(0.0f32.to_bits()),
        "context_noise_level=-0.0 must normalize tau tensor to +0.0"
    );
}

#[test]
fn deterministic_init_zero_noise_parity_and_rollout_engines() {
    let mut rng = Rng::seed(2025);
    let m_cfg = WorldModelConfig::new(
        WorldScale::TinyTest,
        [16, 16],
        2,
        WorldActionConfig::Discrete { num_actions: 4 },
    )
    .with_reward_done(true);
    let model = FlowWorldModel::new(m_cfg, &mut Rng::seed(17)).unwrap();
    {
        let _g = no_grad();
        for (name, p) in model.named_parameters() {
            if name.starts_with("out_conv.") || name.contains("film.proj.") {
                p.copy_from(&Tensor::randn(p.dims(), 0.0, 0.15, &mut rng)).unwrap();
            }
        }
    }

    let _g = no_grad();
    let ctx = Tensor::randn([1, 6, 16, 16], 0.0, 0.4, &mut rng);
    let act_t = Tensor::from_slice(&[2u32], [1]).unwrap();
    let det_cfg = SampleConfig::new(OdeSolver::Euler, 2)
        .with_schedule(TimeSchedule::Shifted(2.5))
        .with_deterministic_init(true);

    // 1. sample_next_frame with deterministic_init matches explicit z0 = 0 and does not advance rng.
    let mut r1 = Rng::seed(111);
    let mut r1_clone = Rng::seed(111);
    let mut r2 = Rng::seed(999_999);
    let out_r1 = sample_next_frame(&model, &ctx, &act_t, &det_cfg, &mut r1).unwrap();
    let out_r2 = sample_next_frame(&model, &ctx, &act_t, &det_cfg, &mut r2).unwrap();
    let out_zero =
        sample_next_frame_from_noise(&model, &ctx, &act_t, &Tensor::zeros([1, 3, 16, 16]), &det_cfg).unwrap();
    assert_eq!(cpu_bits(&out_r1.frame), cpu_bits(&out_r2.frame), "deterministic_init must ignore seed");
    assert_eq!(cpu_bits(&out_r1.frame), cpu_bits(&out_zero.frame), "deterministic_init must equal z0=0");
    assert_eq!(r1.next_f32(), r1_clone.next_f32(), "deterministic_init must leave rng untouched");

    // 2. RolloutEngine with deterministic_init is bit-identical across seeds and differs from stochastic.
    let mut eng_a = RolloutEngine::new(clone_flow_model(&model, Device::Cpu), det_cfg, 1).unwrap();
    let mut eng_b = RolloutEngine::new(clone_flow_model(&model, Device::Cpu), det_cfg, 42_424_242).unwrap();
    let mut eng_stoch =
        RolloutEngine::new(clone_flow_model(&model, Device::Cpu), det_cfg.with_deterministic_init(false), 1)
            .unwrap();
    eng_a.reset_tensor(ctx.clone(), Some(1)).unwrap();
    eng_b.reset_tensor(ctx.clone(), Some(42_424_242)).unwrap();
    eng_stoch.reset_tensor(ctx.clone(), Some(1)).unwrap();

    let actions = [Action::Discrete(1), Action::Discrete(3), Action::Discrete(0)];
    let mut single_frames = Vec::new();
    for a in &actions {
        let sa = eng_a.step(a).unwrap();
        let sb = eng_b.step(a).unwrap();
        let ss = eng_stoch.step(a).unwrap();
        assert_eq!(
            cpu_bits(&sa.frame),
            cpu_bits(&sb.frame),
            "RolloutEngine deterministic_init seed-invariant"
        );
        assert_ne!(
            cpu_bits(&sa.frame),
            cpu_bits(&ss.frame),
            "deterministic_init must differ from Gaussian z0"
        );
        single_frames.push(sa.frame);
    }

    // 3. BatchedRolloutEngine matches RolloutEngine for both Shared and Independent noise modes.
    for mode in [BatchedNoiseMode::Shared, BatchedNoiseMode::Independent] {
        let mut beng =
            BatchedRolloutEngine::new(clone_flow_model(&model, Device::Cpu), det_cfg, 2, 777_777).unwrap();
        beng.set_noise_mode(mode);
        beng.reset_tensor_broadcast(ctx.clone(), Some(777_777)).unwrap();
        for (i, a) in actions.iter().enumerate() {
            let bs = beng.step_batch(&[a.clone(), a.clone()]).unwrap();
            let frames = bs.frames.as_ref().unwrap();
            let b0 = frames.narrow(0, 0, 1).unwrap();
            let b1 = frames.narrow(0, 1, 1).unwrap();
            assert_eq!(cpu_bits(&b0), cpu_bits(&b1), "{mode:?} step {i}: all branches identical");
            assert_close(
                &cpu_f32s(&b0),
                &cpu_f32s(&single_frames[i]),
                1e-5,
                &format!("{mode:?} step {i} vs RolloutEngine"),
            );
        }
    }
}

#[test]
fn flow_objective_discrete_cfg_dropout_and_done_one_hot_cpu_and_gpu_parity() {
    // 1. Verify on-device discrete CFG dropout for U32 and I64, shapes [B] and [B, L], partial & full drop.
    struct ActionCaptureModel {
        cfg: WorldModelConfig,
        captured_dtype: Mutex<Option<DType>>,
        captured_u32: Mutex<Vec<u32>>,
        captured_i64: Mutex<Vec<i64>>,
        fixed_done_logits: Tensor,
    }
    impl Module for ActionCaptureModel {}
    impl WorldModel for ActionCaptureModel {
        fn config(&self) -> &WorldModelConfig {
            &self.cfg
        }
        fn predict_velocity(
            &self,
            x_t: &Tensor,
            _context: &Tensor,
            _t: &Tensor,
            _tau: &Tensor,
            action: &Tensor,
        ) -> folo_world::Result<VelocityOutput> {
            *self.captured_dtype.lock().unwrap() = Some(action.dtype());
            let cpu = action.to_device(Device::Cpu)?;
            match cpu.dtype() {
                DType::U32 => *self.captured_u32.lock().unwrap() = cpu.to_vec::<u32>()?,
                DType::I64 => *self.captured_i64.lock().unwrap() = cpu.to_vec::<i64>()?,
                dt => panic!("unexpected action dtype {dt}"),
            }
            let done_logits = if self.fixed_done_logits.device() == x_t.device() {
                self.fixed_done_logits.clone()
            } else {
                self.fixed_done_logits.to_device(x_t.device())?
            };
            Ok(VelocityOutput {
                velocity: Tensor::zeros_like(x_t)?,
                reward: None,
                done_logits: Some(done_logits),
                memory_out: None,
            })
        }
    }

    let num_actions = 5usize;
    let ctx_len = 3usize;
    let batch = 4usize;
    let m_cfg = WorldModelConfig::new(
        WorldScale::TinyTest,
        [16, 16],
        ctx_len,
        WorldActionConfig::Discrete { num_actions },
    )
    .with_reward_done(true);

    // Fixed done logits `[B, 2]` so CE can be checked analytically.
    let done_logits_vals = [1.2f32, -0.3, -0.5, 1.5, 0.4, 0.4, -2.0, 0.8];
    let done_logits = Tensor::from_slice(&done_logits_vals, [batch, 2]).unwrap();
    let cap_model = ActionCaptureModel {
        cfg: m_cfg.clone(),
        captured_dtype: Default::default(),
        captured_u32: Default::default(),
        captured_i64: Default::default(),
        fixed_done_logits: done_logits,
    };

    let x1_cpu = Tensor::zeros([batch, 3, 16, 16]);
    let ctx_cpu = Tensor::zeros([batch, 3 * ctx_len, 16, 16]);

    // Test both CPU and GPU (if hardware GPU available).
    let mut devices = vec![Device::Cpu];
    if let Some(dev) = gpu() {
        devices.push(dev);
    }

    let obj_partial = FlowObjective::new(FlowObjectiveConfig {
        t_zero_prob: 1.0,
        cfg_drop_prob: 0.5,
        context_noise_prob: 0.0,
        done_loss_weight: 1.0,
        done_pos_weight: 3.5,
        ..FlowObjectiveConfig::default()
    })
    .unwrap();

    // Expected manual done CE for flags [0, 1, 1 (via 2/-3), 0] with pos_weight = 3.5:
    let expected_done_ce = {
        let pos_w = 3.5f32;
        let is_pos = [false, true, true, false];
        let mut sum = 0.0f32;
        for (i, &pos) in is_pos.iter().enumerate() {
            let l0 = done_logits_vals[i * 2];
            let l1 = done_logits_vals[i * 2 + 1];
            let m = l0.max(l1);
            let lse = m + ((l0 - m).exp() + (l1 - m).exp()).ln();
            let lp0 = l0 - lse;
            let lp1 = l1 - lse;
            sum += if pos { -pos_w * lp1 } else { -lp0 };
        }
        sum / (batch as f32)
    };

    // Keep CPU reference results to assert exact GPU parity.
    let mut cpu_ref_1d_u32: Option<Vec<u32>> = None;
    let mut cpu_ref_2d_u32: Option<Vec<u32>> = None;
    let mut cpu_ref_1d_i64: Option<Vec<i64>> = None;
    let mut cpu_ref_2d_i64: Option<Vec<i64>> = None;

    for &dev in &devices {
        let x1 = x1_cpu.to_device(dev).unwrap();
        let ctx = ctx_cpu.to_device(dev).unwrap();

        // (a) [B] U32 + done U8 (non-contiguous narrow view to also test strided done_target!).
        let act_1d_u32 = Tensor::from_slice(&[0u32, 1, 2, 3], [batch]).unwrap().to_device(dev).unwrap();
        let done_u8_padded =
            Tensor::from_slice(&[9u8, 0, 1, 2, 0, 7], [batch + 2]).unwrap().to_device(dev).unwrap();
        let done_u8 = done_u8_padded.narrow(0, 1, batch).unwrap();
        let loss_u8 = obj_partial
            .compute_loss(&cap_model, &x1, &ctx, &act_1d_u32, None, Some(&done_u8), &mut Rng::seed(777))
            .unwrap();
        assert_eq!(*cap_model.captured_dtype.lock().unwrap(), Some(DType::U32));
        let got_1d_u32 = cap_model.captured_u32.lock().unwrap().clone();
        assert!(got_1d_u32.contains(&(num_actions as u32)), "expected at least one dropped item");
        assert!(got_1d_u32.iter().any(|&v| v < num_actions as u32), "expected at least one kept item");
        for (i, &v) in got_1d_u32.iter().enumerate() {
            assert!(v == i as u32 || v == num_actions as u32, "slot {i} corrupted: {v}");
        }
        assert!(
            (loss_u8.done - expected_done_ce).abs() < 1e-5,
            "{dev:?} U8 done CE: got {}, want {expected_done_ce}",
            loss_u8.done
        );
        if dev.is_cpu() {
            cpu_ref_1d_u32 = Some(got_1d_u32);
        } else {
            assert_eq!(Some(got_1d_u32), cpu_ref_1d_u32, "GPU vs CPU [B] U32 CFG dropout mismatch");
        }

        // (b) [B, L] U32 + done U32.
        let act_2d_u32 = Tensor::from_slice(&[0u32, 1, 2, 3, 4, 0, 1, 2, 3, 4, 0, 1], [batch, ctx_len])
            .unwrap()
            .to_device(dev)
            .unwrap();
        let done_u32 = Tensor::from_slice(&[0u32, 1, 42, 0], [batch]).unwrap().to_device(dev).unwrap();
        let loss_u32 = obj_partial
            .compute_loss(&cap_model, &x1, &ctx, &act_2d_u32, None, Some(&done_u32), &mut Rng::seed(777))
            .unwrap();
        let got_2d_u32 = cap_model.captured_u32.lock().unwrap().clone();
        assert!(
            (loss_u32.done - expected_done_ce).abs() < 1e-5,
            "{dev:?} U32 done CE: got {}, want {expected_done_ce}",
            loss_u32.done
        );
        // Every dropped row must have ALL ctx_len slots equal to num_actions; kept rows unchanged.
        for bi in 0..batch {
            let row = &got_2d_u32[bi * ctx_len..(bi + 1) * ctx_len];
            let was_dropped = cpu_ref_1d_u32.as_ref().unwrap()[bi] == num_actions as u32;
            if was_dropped {
                assert_eq!(row, &[num_actions as u32; 3], "{dev:?} dropped row {bi}");
            } else {
                assert!(row.iter().all(|&v| v < num_actions as u32), "{dev:?} kept row {bi}: {row:?}");
            }
        }
        if dev.is_cpu() {
            cpu_ref_2d_u32 = Some(got_2d_u32);
        } else {
            assert_eq!(Some(got_2d_u32), cpu_ref_2d_u32, "GPU vs CPU [B, L] U32 CFG dropout mismatch");
        }

        // (c) [B] I64 + done I64 (including negative non-zero `-3i64` to verify `v != 0` semantics!).
        let act_1d_i64 = Tensor::from_slice(&[0i64, 1, 2, 3], [batch]).unwrap().to_device(dev).unwrap();
        let done_i64 = Tensor::from_slice(&[0i64, 1, -3, 0], [batch]).unwrap().to_device(dev).unwrap();
        let loss_i64 = obj_partial
            .compute_loss(&cap_model, &x1, &ctx, &act_1d_i64, None, Some(&done_i64), &mut Rng::seed(777))
            .unwrap();
        assert_eq!(*cap_model.captured_dtype.lock().unwrap(), Some(DType::I64));
        let got_1d_i64 = cap_model.captured_i64.lock().unwrap().clone();
        assert!(
            (loss_i64.done - expected_done_ce).abs() < 1e-5,
            "{dev:?} I64 done CE (with negative non-zero): got {}, want {expected_done_ce}",
            loss_i64.done
        );
        if dev.is_cpu() {
            cpu_ref_1d_i64 = Some(got_1d_i64);
        } else {
            assert_eq!(Some(got_1d_i64), cpu_ref_1d_i64, "GPU vs CPU [B] I64 CFG dropout mismatch");
        }

        // (d) [B, L] I64.
        let act_2d_i64 = Tensor::from_slice(&[0i64, 1, 2, 3, 4, 0, 1, 2, 3, 4, 0, 1], [batch, ctx_len])
            .unwrap()
            .to_device(dev)
            .unwrap();
        obj_partial
            .compute_loss(&cap_model, &x1, &ctx, &act_2d_i64, None, Some(&done_i64), &mut Rng::seed(777))
            .unwrap();
        let got_2d_i64 = cap_model.captured_i64.lock().unwrap().clone();
        if dev.is_cpu() {
            cpu_ref_2d_i64 = Some(got_2d_i64);
        } else {
            assert_eq!(Some(got_2d_i64), cpu_ref_2d_i64, "GPU vs CPU [B, L] I64 CFG dropout mismatch");
        }

        // (e) Genuinely strided (transposed) discrete action [B, L] & strided done_target, plus [B, 1]
        //     discrete action when context_len > 1, and positive cfg_drop_prob that selects zero rows.
        let act_col_major = Tensor::from_slice(&[0u32, 3, 1, 4, 1, 4, 2, 0, 2, 0, 3, 1], [ctx_len, batch])
            .unwrap()
            .to_device(dev)
            .unwrap();
        let act_strided = act_col_major.transpose(0, 1).unwrap();
        let done_mat =
            Tensor::from_slice(&[9u8, 0, 7, 1, 8, 2, 6, 0], [batch, 2]).unwrap().to_device(dev).unwrap();
        let done_strided = done_mat.narrow(1, 1, 1).unwrap();
        let loss_strided = obj_partial
            .compute_loss(&cap_model, &x1, &ctx, &act_strided, None, Some(&done_strided), &mut Rng::seed(777))
            .unwrap();
        assert_eq!(
            Some(cap_model.captured_u32.lock().unwrap().clone()),
            cpu_ref_2d_u32,
            "{dev:?} strided [B, L] U32 CFG dropout mismatch"
        );
        assert!(
            (loss_strided.done - expected_done_ce).abs() < 1e-5,
            "{dev:?} strided U8 done CE mismatch: {}",
            loss_strided.done
        );

        let act_b1 = Tensor::from_slice(&[0u32, 1, 2, 3], [batch, 1]).unwrap().to_device(dev).unwrap();
        obj_partial.compute_loss(&cap_model, &x1, &ctx, &act_b1, None, None, &mut Rng::seed(777)).unwrap();
        assert_eq!(
            Some(cap_model.captured_u32.lock().unwrap().clone()),
            cpu_ref_1d_u32,
            "{dev:?} [B, 1] U32 CFG dropout mismatch"
        );

        let obj_nodrop = FlowObjective::new(FlowObjectiveConfig {
            t_zero_prob: 1.0,
            cfg_drop_prob: 1e-6,
            context_noise_prob: 0.0,
            ..FlowObjectiveConfig::default()
        })
        .unwrap();
        obj_nodrop.compute_loss(&cap_model, &x1, &ctx, &act_1d_u32, None, None, &mut Rng::seed(777)).unwrap();
        assert_eq!(
            cap_model.captured_u32.lock().unwrap().as_slice(),
            &[0u32, 1, 2, 3],
            "{dev:?} positive cfg_drop_prob with zero rows dropped must preserve actions"
        );
    }
}

#[test]
fn gpu_shifted_cfg_rescaled_deterministic_init_forward_plans_replay() {
    let Some(dev) = gpu() else { return };
    let mut rng = Rng::seed(404);
    let m_cfg = WorldModelConfig::new(
        WorldScale::TinyTest,
        [32, 32],
        2,
        WorldActionConfig::Discrete { num_actions: 5 },
    )
    .with_reward_done(true);

    let cpu_model = FlowWorldModel::new(m_cfg.clone(), &mut Rng::seed(21)).unwrap();
    {
        let _g = no_grad();
        for (name, p) in cpu_model.named_parameters() {
            if name.starts_with("out_conv.") || name.contains("film.proj.") {
                p.copy_from(&Tensor::randn(p.dims(), 0.0, 0.15, &mut rng)).unwrap();
            }
        }
    }
    let gpu_model = clone_flow_model(&cpu_model, dev);

    let cfg_shifted_rescaled = SampleConfig::new(OdeSolver::Midpoint, 2)
        .with_cfg_scale(2.0)
        .with_cfg_rescale(0.7)
        .with_schedule(TimeSchedule::Shifted(3.0))
        .with_deterministic_init(true);

    let init_ctx = Tensor::randn([1, 6, 32, 32], 0.0, 0.4, &mut rng);
    let mut cpu_eng =
        RolloutEngine::new(clone_flow_model(&cpu_model, Device::Cpu), cfg_shifted_rescaled, 10).unwrap();
    let mut gpu_eng =
        RolloutEngine::new(clone_flow_model(&cpu_model, dev), cfg_shifted_rescaled, 9999).unwrap();
    cpu_eng.reset_tensor(init_ctx.clone(), Some(10)).unwrap();
    gpu_eng.reset_tensor(init_ctx.clone(), Some(9999)).unwrap();

    let actions = [Action::Discrete(1), Action::Discrete(2), Action::Discrete(3), Action::Discrete(0)];
    for (i, a) in actions.iter().enumerate() {
        let sc = cpu_eng.step(a).unwrap();
        let sg = gpu_eng.step(a).unwrap();
        assert_close(
            &cpu_f32s(&sg.frame),
            &cpu_f32s(&sc.frame),
            5e-3,
            &format!("GPU/CPU shifted+rescale step {i}"),
        );
    }
    assert!(
        gpu_eng.plan_replays() >= 1,
        "expected ForwardPlans replay for Shifted+CFG-rescale+deterministic_init (replays={}, refusal={:?})",
        gpu_eng.plan_replays(),
        gpu_eng.plan_refusal()
    );

    // Switching schedule, cfg_rescale, or deterministic_init on the same GPU engine must NOT hit a
    // stale plan from the previous config, and each distinct config must replay cleanly.
    let snap = gpu_eng.fork_state();
    let base_out = gpu_eng.step_with_config(&Action::Discrete(1), &cfg_shifted_rescaled).unwrap();

    gpu_eng.restore_state(snap.clone()).unwrap();
    let cosine_cfg = cfg_shifted_rescaled.with_schedule(TimeSchedule::Cosine);
    let cosine_out = gpu_eng.step_with_config(&Action::Discrete(1), &cosine_cfg).unwrap();
    assert_ne!(
        cpu_bits(&base_out.frame),
        cpu_bits(&cosine_out.frame),
        "Cosine must not collide with Shifted plan"
    );

    gpu_eng.restore_state(snap.clone()).unwrap();
    let no_rescale_cfg = cfg_shifted_rescaled.with_cfg_rescale(0.0);
    let no_rescale_out = gpu_eng.step_with_config(&Action::Discrete(1), &no_rescale_cfg).unwrap();
    assert_ne!(
        cpu_bits(&base_out.frame),
        cpu_bits(&no_rescale_out.frame),
        "cfg_rescale=0.0 must not collide with cfg_rescale=0.7 plan"
    );

    gpu_eng.restore_state(snap).unwrap();
    let stoch_cfg = cfg_shifted_rescaled.with_deterministic_init(false);
    let stoch_out = gpu_eng.step_with_config(&Action::Discrete(1), &stoch_cfg).unwrap();
    assert_ne!(
        cpu_bits(&base_out.frame),
        cpu_bits(&stoch_out.frame),
        "deterministic_init=false must not collide with deterministic_init=true plan"
    );

    // Verify BatchedRolloutEngine on GPU also replays cleanly and matches CPU parity!
    let mut cpu_beng = BatchedRolloutEngine::new(cpu_model, cfg_shifted_rescaled, 2, 10).unwrap();
    let mut gpu_beng = BatchedRolloutEngine::new(gpu_model, cfg_shifted_rescaled, 2, 8888).unwrap();
    cpu_beng.reset_tensor_broadcast(init_ctx.clone(), Some(10)).unwrap();
    gpu_beng.reset_tensor_broadcast(init_ctx, Some(8888)).unwrap();
    for (i, a) in actions.iter().enumerate() {
        let pair = [a.clone(), Action::Discrete((i as u32 + 1) % 5)];
        let bc = cpu_beng.step_batch(&pair).unwrap();
        let bg = gpu_beng.step_batch(&pair).unwrap();
        assert_close(
            &cpu_f32s(bg.frames.as_ref().unwrap()),
            &cpu_f32s(bc.frames.as_ref().unwrap()),
            5e-3,
            &format!("GPU/CPU batched shifted+rescale step {i}"),
        );
    }
    assert!(
        gpu_beng.plan_replays() >= 1,
        "expected BatchedRolloutEngine ForwardPlans replay (replays={}, refusal={:?})",
        gpu_beng.plan_replays(),
        gpu_beng.plan_refusal()
    );

    // Switching shift parameter, cfg_rescale, and deterministic_init (which flips `tile_z0` under
    // BatchedNoiseMode::Shared) on the same BatchedRolloutEngine must not collide with cached plans.
    gpu_beng.set_noise_mode(BatchedNoiseMode::Shared);
    let bsnap = gpu_beng.fork_state();
    let bpair = [Action::Discrete(1), Action::Discrete(2)];
    let b_base = gpu_beng.step_batch_with_config(&bpair, &cfg_shifted_rescaled).unwrap();

    gpu_beng.restore_state(bsnap.clone()).unwrap();
    let b_shift15 = gpu_beng
        .step_batch_with_config(&bpair, &cfg_shifted_rescaled.with_schedule(TimeSchedule::Shifted(1.5)))
        .unwrap();
    assert_ne!(
        cpu_bits(b_base.frames.as_ref().unwrap()),
        cpu_bits(b_shift15.frames.as_ref().unwrap()),
        "BatchedRolloutEngine Shifted(1.5) must not collide with Shifted(3.0)"
    );

    gpu_beng.restore_state(bsnap.clone()).unwrap();
    let b_no_rescale =
        gpu_beng.step_batch_with_config(&bpair, &cfg_shifted_rescaled.with_cfg_rescale(0.0)).unwrap();
    assert_ne!(
        cpu_bits(b_base.frames.as_ref().unwrap()),
        cpu_bits(b_no_rescale.frames.as_ref().unwrap()),
        "BatchedRolloutEngine cfg_rescale=0.0 must not collide with cfg_rescale=0.7"
    );

    gpu_beng.restore_state(bsnap).unwrap();
    let b_stoch = gpu_beng
        .step_batch_with_config(&bpair, &cfg_shifted_rescaled.with_deterministic_init(false))
        .unwrap();
    assert_ne!(
        cpu_bits(b_base.frames.as_ref().unwrap()),
        cpu_bits(b_stoch.frames.as_ref().unwrap()),
        "BatchedRolloutEngine deterministic_init=false (tile_z0=true) must not collide with true"
    );
}
