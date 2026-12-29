//! Compare native sampling to full, independent forwards over the same weights and inputs.

#[path = "../common/full_forward.rs"]
mod full_forward;

use folo_core::rng::Rng;
use folo_core::testing::{GradCheck, grad_check_with};
use folo_core::{DType, Tensor, no_grad};
use folo_world::{
    DiTWorldModel, FlowWorldModel, LatentDiTWorldModel, LatentFlowWorldModel, NativeSampler, OdeSolver,
    SampleConfig, TimeSchedule, VelocityOutput, WorldActionConfig, WorldError, WorldModel, WorldModelConfig,
    WorldScale, sample_next_frame_from_noise, sample_next_frame_from_noise_with_memory,
};
use full_forward::FullForward;

use crate::common::*;

fn check(model: impl WorldModel, action: Tensor) {
    let _guard = no_grad();
    randomize_zero_init_layers(&model, 11, 0.04);
    assert!(model.native_sampler().is_some());
    let reference = FullForward(model);
    assert!(reference.native_sampler().is_none());
    let mut rng = Rng::seed(99);
    let ctx = Tensor::randn([2, 6, 8, 8], 0.0, 0.35, &mut rng);
    let z0 = Tensor::randn([2, 3, 8, 8], 0.0, 1.0, &mut rng);
    let mem = Tensor::randn(reference.0.memory_shape(2, [8, 8]).unwrap(), 0.0, 0.2, &mut rng);
    for cfg in [
        SampleConfig::new(OdeSolver::Euler, 3),
        SampleConfig::new(OdeSolver::Midpoint, 1).with_cfg_scale(1.7),
        // Predictor and corrected state share t but must have different stems.
        SampleConfig::new(OdeSolver::Heun, 3)
            .with_schedule(TimeSchedule::Shifted(2.5))
            .with_cfg_scale(2.0)
            .with_cfg_rescale(0.45),
    ] {
        let cfg = cfg.with_context_noise_level(0.17);
        let sample = |m: &dyn WorldModel, cfg: &SampleConfig| {
            sample_next_frame_from_noise_with_memory(m, &ctx, &action, &z0, Some(&mem), cfg).unwrap()
        };
        let (expected, got) = (sample(&reference, &cfg), sample(&reference.0, &cfg));
        if cfg.uses_cfg() {
            assert_ne!(
                bits(&sample(&reference, &cfg.with_cfg_scale(1.0)).raw_frame),
                bits(&expected.raw_frame)
            );
        }
        for (label, a, b) in [
            ("raw", got.raw_frame, expected.raw_frame),
            ("frame", got.frame, expected.frame),
            ("reward", got.reward.unwrap(), expected.reward.unwrap()),
            ("done", got.done_logits.unwrap(), expected.done_logits.unwrap()),
            ("memory", got.memory.unwrap(), expected.memory.unwrap()),
        ] {
            assert_all_finite(&a, label);
            assert_eq!(bits(&a), bits(&b), "{label} {cfg:?}");
        }
    }
}

#[test]
fn unet_discrete_history_and_memory_match_full_forwards() {
    check(
        flow_raw(tiny_cfg(8, 2, 5).with_memory_channels(4).with_reward_done(true), 31),
        t_u32(&[0, 3, 2, 1], [2, 2]),
    );
}

#[test]
fn dit_continuous_history_and_memory_match_full_forwards() {
    let mut cfg = tiny_dit_cfg(8, 2, 5).with_memory_channels(4).with_reward_done(true);
    cfg.base.action = WorldActionConfig::Continuous { dim: 2 };
    check(dit_raw(cfg, 43), Tensor::randn([2, 2, 2], 0.0, 0.4, &mut Rng::seed(63)));
}

// The transparent wrapper uses the same sampler, but its callbacks stay on the caller.
folo_world::define_shared_world_model!(CallerModel);

fn check_cpu_steps<W: WorldModel>(make: impl Fn() -> W) {
    let build = || {
        let model = make();
        randomize_zero_init_layers(&model, 72, 0.02);
        model
    };
    let cfg = SampleConfig::new(OdeSolver::Euler, 1);
    let mut native = rollout_e(build(), cfg, 35);
    let mut caller = rollout_e(CallerModel::new(build()), cfg, 35);
    let _cast = folo_core::autocast();
    for (id, cfg) in [(1, cfg), (2, SampleConfig::new(OdeSolver::Heun, 2).with_cfg_scale(1.5))] {
        let action = folo_data::world::Action::Discrete(id);
        let a = native.step_with_config(&action, &cfg).unwrap();
        let b = caller.step_with_config(&action, &cfg).unwrap();
        let (s, t) = (native.state(), caller.state());
        assert_eq!((a.step, s.step, s.rng_counter), (b.step, t.step, t.rng_counter));
        assert_eq!(s.action_history.to_vec::<u32>().unwrap(), t.action_history.to_vec::<u32>().unwrap());
        for (got, expected) in [
            (&a.frame, &b.frame),
            (&a.raw_latent, &b.raw_latent),
            (a.reward_tensor.as_ref().unwrap(), b.reward_tensor.as_ref().unwrap()),
            (a.done_logits.as_ref().unwrap(), b.done_logits.as_ref().unwrap()),
            (&s.context, &t.context),
            (s.memory.as_ref().unwrap(), t.memory.as_ref().unwrap()),
        ] {
            assert!(!got.requires_grad());
            assert_eq!(bits(got), bits(expected));
        }
        assert!(folo_core::is_grad_enabled());
        assert_eq!(folo_core::autocast_dtype(), Some(DType::F16));
    }
}

#[test]
fn pooled_cpu_rollouts_match_caller_steps_bit_for_bit() {
    check_cpu_steps(|| flow_raw(tiny_cfg(8, 2, 3).with_reward_done(true).with_memory_channels(4), 22));
    check_cpu_steps(|| dit_raw(tiny_dit_cfg(8, 2, 3).with_reward_done(true).with_memory_channels(4), 42));
}

#[test]
fn pooled_cpu_steps_include_latent_decoding() {
    check_cpu_steps(|| {
        let cfg = tiny_cfg(32, 2, 3).with_latent_channels(4).with_reward_done(true).with_memory_channels(4);
        LatentFlowWorldModel::new(flow_raw(cfg, 22), tiny_vae(4, 4, 9)).unwrap()
    });
    check_cpu_steps(|| {
        let cfg =
            tiny_dit_cfg(32, 2, 3).with_latent_channels(4).with_reward_done(true).with_memory_channels(4);
        LatentDiTWorldModel::new(dit_raw(cfg, 42), tiny_vae(4, 4, 9)).unwrap()
    });
}

fn check_gpu_grid(
    mut model: impl WorldModel,
    dev: folo_core::Device,
    actions: [Tensor; 2],
    cfg: SampleConfig,
    dtype: DType,
    exact_bits: bool,
) {
    let _guard = no_grad();
    randomize_zero_init_layers(&model, 72, 0.02);
    model.to_dtype(dtype).unwrap();
    model.to_device(dev).unwrap();
    model.eval();
    let [w, h] = model.config().image_size.map(|n| n as usize);
    let b = actions[0].dims()[0];
    let mut rng = Rng::seed(481);
    let mut rand = |dims| Tensor::randn_on(dims, 0., 0.4, dtype, dev, &mut rng).unwrap();
    let (ctx, z0, mem) =
        (rand([b, 6, h, w]), rand([b, 3, h, w]), rand(model.memory_shape(b, [h, w]).unwrap()));
    let params = model.named_tensors();
    let list = |visit: &mut dyn FnMut(&Tensor)| params.iter().for_each(|nt| visit(&nt.tensor));
    let reference = FullForward(model);
    let sample = |m: &dyn WorldModel, xs: &[&Tensor]| {
        let out = sample_next_frame_from_noise_with_memory(m, xs[0], xs[1], xs[2], Some(xs[3]), &cfg)?;
        Ok::<_, WorldError>(vec![
            out.raw_frame,
            out.reward.unwrap(),
            out.done_logits.unwrap(),
            out.memory.unwrap(),
        ])
    };
    let plans = folo_gpu::ForwardPlans::new();
    let first = actions[0].to_device(dev).unwrap();
    plans.run_many(&[], &[&ctx, &first, &z0, &mem], &list, |xs| sample(&reference.0, xs)).unwrap();
    let tol = if dtype == DType::F16 { 2e-3 } else { 2e-5 };
    for action in actions {
        let action = action.to_device(dev).unwrap();
        let z0 = if cfg.antithetic_mean { rand([b, 3, h, w]) } else { z0.clone() };
        let inputs = [&ctx, &action, &z0, &mem];
        let expected = sample(&reference, &inputs).unwrap();
        let got = plans.run_many(&[], &inputs, &list, |xs| sample(&reference.0, xs)).unwrap();
        for (actual, reference) in got.iter().zip(expected) {
            assert_close(actual, &reference, tol, tol, "packed vs independent GPU evaluations");
            if exact_bits {
                assert_eq!(bits(actual), bits(&reference), "batched {cfg:?} {dtype:?}");
            }
        }
    }
    assert!(plans.replays() > 0, "{:?}", plans.refusal());
}

#[test]
fn gpu_batched_grid_validates_geometry_before_action_history() {
    let Some(dev) = gpu() else { return };
    let _guard = no_grad();
    let model = prep_gpu(flow_raw(tiny_cfg(8, 2, 5), 23), dev, DType::F32, true);
    let bad_action = Tensor::zeros([2, 2]).to_device(dev).unwrap();
    for (h, error) in [(7, "spatial size"), (8, "discrete action must have dtype")] {
        let ctx = Tensor::zeros([2, 6, h, 8]).to_device(dev).unwrap();
        let z0 = Tensor::zeros([2, 3, h, 8]).to_device(dev).unwrap();
        let e = sample_next_frame_from_noise(&model, &ctx, &bad_action, &z0, &SampleConfig::default())
            .unwrap_err();
        assert!(e.to_string().contains(error), "{e}");
    }
}

#[test]
fn gpu_batched_conditioning_keeps_serial_guidance_and_replays_new_histories() {
    let Some(dev) = gpu() else { return };
    let mut rng = Rng::seed(67);
    for &dt in gpu_dtypes(dev) {
        // The same guided solve packs at B=2 (16 rows, crossing gemm_thin's M <= 8 warp-parallel K-reduction
        // boundary vs B=2 FullForward, so GPU parity checks tight tolerance rather than bitwise equality) and
        // falls back at B=3 (24 rows, where both paths run identical M=3 dispatches and match bit-exactly).
        let mut spec = tiny_dit_cfg(8, 2, 5).with_memory_channels(4).with_reward_done(true);
        spec.base.action = WorldActionConfig::Continuous { dim: 2 };
        for (batch, exact_bits) in [(2, false), (3, true)] {
            check_gpu_grid(
                dit_raw(spec.clone(), 24),
                dev,
                std::array::from_fn(|_| {
                    Tensor::randn([batch, 2, 2], 0., 0.4, &mut rng).to_dtype(dt).unwrap()
                }),
                SampleConfig::new(OdeSolver::Midpoint, 2)
                    .with_cfg_scale(1.7)
                    .with_context_noise_level(0.12)
                    .with_schedule(TimeSchedule::Shifted(1.7)),
                dt,
                exact_bits,
            );
        }
        check_gpu_grid(
            flow_raw(tiny_cfg(8, 2, 5).with_memory_channels(4).with_reward_done(true), 33),
            dev,
            [[0u32, 3, 2, 4, 1, 0], [1, 2, 4, 3, 0, 1]].map(|a| t_u32(&a, [3, 2])),
            SampleConfig::new(OdeSolver::Heun, 2).with_antithetic_mean(true),
            dt,
            true,
        );
    }
}

fn nano_unet_gpu_cfg() -> WorldModelConfig {
    let mut cfg = tiny_cfg(64, 2, 5).with_memory_channels(24).with_reward_done(true);
    cfg.scale = WorldScale::Nano;
    cfg
}

#[test]
fn gpu_paired_and_opposite_unet_and_dit_replay_correctly() {
    let Some(dev) = gpu() else { return };
    for (seed, sc) in [
        (
            23,
            SampleConfig::new(OdeSolver::Midpoint, 2)
                .with_schedule(TimeSchedule::Cosine)
                .with_cfg_scale(1.8)
                .with_context_noise_level(0.12),
        ),
        (
            39,
            SampleConfig::new(OdeSolver::Midpoint, 2)
                .with_antithetic_mean(true)
                .with_context_noise_level(0.12)
                .with_schedule(TimeSchedule::Shifted(1.7)),
        ),
    ] {
        check_gpu_grid(
            flow_raw(nano_unet_gpu_cfg(), seed),
            dev,
            [[0u32, 3], [1, 2]].map(|a| t_u32(&a, [1, 2])),
            sc,
            DType::F32,
            false,
        );
    }
    let mut spec = tiny_dit_cfg(8, 2, 5).with_memory_channels(4).with_reward_done(true);
    spec.base.action = WorldActionConfig::Continuous { dim: 2 };
    let rand_a = |rng: &mut Rng, dt| {
        std::array::from_fn(|_| Tensor::randn([1, 2, 2], 0., 0.4, rng).to_dtype(dt).unwrap())
    };
    let mut rng = Rng::seed(41);
    check_gpu_grid(
        dit_raw(spec.clone(), 24),
        dev,
        rand_a(&mut rng, DType::F32),
        SampleConfig::new(OdeSolver::Heun, 3)
            .with_schedule(TimeSchedule::Shifted(1.7))
            .with_cfg_scale(1.5)
            .with_cfg_rescale(0.4),
        DType::F32,
        false,
    );
    let mut rng2 = Rng::seed(38);
    for &dtype in gpu_dtypes(dev) {
        let model = DiTWorldModel::new(spec.clone(), &mut rng2).unwrap();
        let actions = rand_a(&mut rng2, dtype);
        check_gpu_grid(
            model,
            dev,
            actions,
            SampleConfig::new(OdeSolver::Heun, 3)
                .with_schedule(TimeSchedule::Cosine)
                .with_antithetic_mean(true),
            dtype,
            false,
        );
    }
}

#[test]
fn latent_wrappers_select_their_single_native_backbone() -> folo_world::Result<()> {
    let mut rng = Rng::seed(120);
    let unet = LatentFlowWorldModel::new(
        FlowWorldModel::new(tiny_cfg(32, 2, 3).with_latent_channels(4), &mut rng)?,
        tiny_vae(4, 4, 9),
    )?;
    let dit = LatentDiTWorldModel::new(
        DiTWorldModel::new(tiny_dit_cfg(32, 2, 3).with_patch_size(2).with_latent_channels(4), &mut rng)?,
        tiny_vae(4, 4, 9),
    )?;
    assert!(matches!(unet.native_sampler(), Some(NativeSampler::Unet(_))));
    assert!(matches!(dit.native_sampler(), Some(NativeSampler::Dit(_))));
    Ok(())
}

#[test]
fn custom_router_can_use_a_different_backbone_for_the_null_branch() -> folo_world::Result<()> {
    struct Router(FlowWorldModel, FlowWorldModel);
    impl folo_nn::Module for Router {
        fn visit_children(&self, f: &mut dyn FnMut(&str, &dyn folo_nn::Module)) {
            f("conditioned", &self.0);
            f("null", &self.1);
        }
    }
    impl WorldModel for Router {
        fn config(&self) -> &WorldModelConfig {
            self.0.config()
        }
        fn predict_velocity(
            &self,
            x: &Tensor,
            ctx: &Tensor,
            t: &Tensor,
            tau: &Tensor,
            a: &Tensor,
        ) -> folo_world::Result<VelocityOutput> {
            (if a.to_vec::<u32>()?[0] == 5 { &self.1 } else { &self.0 }).predict_velocity(x, ctx, t, tau, a)
        }
    }

    let (_guard, mut rng, cfg) = (no_grad(), Rng::seed(283), tiny_cfg(8, 2, 5));
    let router = Router(FlowWorldModel::new(cfg.clone(), &mut rng)?, FlowWorldModel::new(cfg, &mut rng)?);
    randomize_zero_init_layers(&router.0, 22, 0.04);
    randomize_zero_init_layers(&router.1, 24, 0.04);
    assert!(router.native_sampler().is_none());
    let (action, null) = (t_u32(&[2], [1]), t_u32(&[5], [1]));
    let (ctx, z0) =
        (Tensor::randn([1, 6, 8, 8], 0., 0.35, &mut rng), Tensor::randn([1, 3, 8, 8], 0., 1., &mut rng));
    let config = SampleConfig::new(OdeSolver::Euler, 2).with_cfg_scale(1.7).with_context_noise_level(0.2);
    let sample = sample_next_frame_from_noise_with_memory(&router, &ctx, &action, &z0, None, &config)?;
    let (tau, mut x) = (t_f32(&[0.2], [1]), z0);
    for time in [0.0f32, 0.5] {
        let t = t_f32(&[time], [1]);
        let (c, u) = (
            router.0.predict_velocity(&x, &ctx, &t, &tau, &action)?.velocity,
            router.1.predict_velocity(&x, &ctx, &t, &tau, &null)?.velocity,
        );
        assert_ne!(bits(&c), bits(&u));
        x = x.add(&u.add(&c.sub(&u)?.mul_scalar(1.7)?)?.mul_scalar(0.5)?)?;
    }
    assert_eq!(bits(&x), bits(&sample.raw_frame));
    Ok(())
}

#[test]
fn differentiable_solve_matches_factored_finite_differences() {
    let mut config = tiny_dit_cfg(8, 2, 5);
    config.base.action = WorldActionConfig::Continuous { dim: 1 };
    let mut rng = Rng::seed(75);
    let model = DiTWorldModel::new(config, &mut rng).unwrap();
    randomize_zero_init_layers(&model, 49, 0.025);
    let (ctx, act, z0) = (
        Tensor::randn([1, 6, 8, 8], 0.0, 0.35, &mut rng),
        t_f32(&[0.6, -0.2], [1, 2, 1]),
        Tensor::randn([1, 3, 8, 8], 0.0, 1.0, &mut rng),
    );
    let cfg = SampleConfig::new(OdeSolver::Euler, 2).with_cfg_scale(1.5).with_context_noise_level(0.2);
    grad_check_with(
        |xs| Ok(sample_next_frame_from_noise(&model, &xs[0], &xs[1], &xs[2], &cfg).unwrap().raw_frame),
        &[ctx, act, z0],
        &GradCheck { max_checks: 2, ..Default::default() },
    )
    .unwrap();
}
