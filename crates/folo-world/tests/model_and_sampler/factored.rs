//! Compare native sampling to full, independent forwards over the same weights and inputs.

#[path = "../common/full_forward.rs"]
mod full_forward;

use folo_core::rng::Rng;
use folo_core::testing::{GradCheck, grad_check_with};
use folo_core::{DType, Tensor, no_grad};
use folo_world::{
    DiTWorldModel, FlowWorldModel, OdeSolver, SampleConfig, TimeSchedule, WorldActionConfig, WorldModel,
    sample_next_frame_from_noise_with_memory,
};
use full_forward::FullForward;

use crate::common::{bits, f32s, randomize_zero_init_layers, tiny_cfg, tiny_dit_cfg};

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
        let expected = sample(&reference, &cfg);
        let got = sample(&reference.0, &cfg);
        if cfg.uses_cfg() {
            // A zero-init decoder or ignored actions would make a broken CFG cache invisible.
            let plain = sample(&reference, &cfg.with_cfg_scale(1.0));
            assert!(bits(&plain.raw_frame) != bits(&expected.raw_frame));
        }
        for (label, a, b) in [
            ("raw", got.raw_frame, expected.raw_frame),
            ("frame", got.frame, expected.frame),
            ("reward", got.reward.unwrap(), expected.reward.unwrap()),
            ("done", got.done_logits.unwrap(), expected.done_logits.unwrap()),
            ("memory", got.memory.unwrap(), expected.memory.unwrap()),
        ] {
            assert!(f32s(&a).iter().all(|v| v.is_finite()));
            assert_eq!(bits(&a), bits(&b), "{label} {cfg:?}");
        }
    }
}

#[test]
fn unet_discrete_history_and_memory_match_full_forwards() {
    let cfg = tiny_cfg(8, 2, 5).with_memory_channels(4).with_reward_done(true);
    let model = FlowWorldModel::new(cfg, &mut Rng::seed(31)).unwrap();
    check(model, Tensor::from_slice(&[0u32, 3, 2, 1], [2, 2]).unwrap());
}

#[test]
fn dit_continuous_history_and_memory_match_full_forwards() {
    let mut cfg = tiny_dit_cfg(8, 2, 5).with_memory_channels(4).with_reward_done(true);
    cfg.base.action = WorldActionConfig::Continuous { dim: 2 };
    let model = DiTWorldModel::new(cfg, &mut Rng::seed(43)).unwrap();
    check(model, Tensor::randn([2, 2, 2], 0.0, 0.4, &mut Rng::seed(63)));
}

fn check_gpu_grid(
    mut model: impl WorldModel,
    dev: folo_core::Device,
    actions: [Tensor; 2],
    cfg: SampleConfig,
    dtype: DType,
) {
    use folo_gpu::ForwardPlans;
    use folo_world::WorldError;

    let _guard = no_grad();
    randomize_zero_init_layers(&model, 72, 0.02);
    model.to_dtype(dtype).unwrap();
    model.to_device(dev).unwrap();
    model.eval();
    let [w, h] = model.config().image_size.map(|n| n as usize);
    let mut rng = Rng::seed(481);
    let mut rand = |dims| Tensor::randn_on(dims, 0., 0.4, dtype, dev, &mut rng).unwrap();
    let ctx = rand([1, 6, h, w]);
    let z0 = rand([1, 3, h, w]);
    let mem = rand(model.memory_shape(1, [h, w]).unwrap());
    let params = model.named_tensors();
    let list = |visit: &mut dyn FnMut(&Tensor)| {
        for nt in &params {
            visit(&nt.tensor);
        }
    };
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
    let plans = ForwardPlans::new();
    // First sighting warms the plan, second records, third replays a different input.
    let first = actions[0].to_device(dev).unwrap();
    plans.run_many(&[], &[&ctx, &first, &z0, &mem], &list, |xs| sample(&reference.0, xs)).unwrap();
    for action in actions {
        let action = action.to_device(dev).unwrap();
        // Replaying an opposite pair must also read the new initial noise
        // for both stems. Keep the guidance control fixed apart from action.
        let z0 = if cfg.antithetic_mean { rand([1, 3, h, w]) } else { z0.clone() };
        let inputs = [&ctx, &action, &z0, &mem];
        let expected = sample(&reference, &inputs).unwrap();
        let got = plans.run_many(&[], &inputs, &list, |xs| sample(&reference.0, xs)).unwrap();
        for (a, b) in got.iter().zip(expected) {
            let tol = if dtype == DType::F16 { 2e-3 } else { 2e-5 };
            crate::common::assert_close(a, &b, tol, tol, "packed vs independent GPU evaluations");
        }
    }
    assert!(plans.replays() > 0, "{:?}", plans.refusal());
}

#[test]
fn gpu_paired_unet_replays_changed_action_and_midpoint_rows() {
    let Some(dev) = crate::common::gpu() else { return };
    let mut cfg = tiny_cfg(64, 2, 5).with_memory_channels(24).with_reward_done(true);
    cfg.scale = folo_world::WorldScale::Nano;
    let model = FlowWorldModel::new(cfg, &mut Rng::seed(23)).unwrap();
    let actions = [[0u32, 3], [1, 2]].map(|a| Tensor::from_slice(&a, [1, 2]).unwrap());
    check_gpu_grid(
        model,
        dev,
        actions,
        SampleConfig::new(OdeSolver::Midpoint, 2)
            .with_schedule(TimeSchedule::Cosine)
            .with_cfg_scale(1.8)
            .with_context_noise_level(0.12),
        DType::F32,
    );
}

#[test]
fn gpu_paired_dit_reuses_heun_rows_with_implicit_action_flags() {
    let Some(dev) = crate::common::gpu() else { return };
    let mut cfg = tiny_dit_cfg(8, 2, 5).with_memory_channels(4).with_reward_done(true);
    cfg.base.action = WorldActionConfig::Continuous { dim: 2 };
    let model = DiTWorldModel::new(cfg, &mut Rng::seed(24)).unwrap();
    let mut rng = Rng::seed(41);
    let actions = std::array::from_fn(|_| Tensor::randn([1, 2, 2], 0., 0.4, &mut rng));
    check_gpu_grid(
        model,
        dev,
        actions,
        SampleConfig::new(OdeSolver::Heun, 3)
            .with_schedule(TimeSchedule::Shifted(1.7))
            .with_cfg_scale(1.5)
            .with_cfg_rescale(0.4),
        DType::F32,
    );
}

#[test]
fn gpu_opposite_unet_replays_both_stems_and_heads() {
    let Some(dev) = crate::common::gpu() else { return };
    let mut spec = tiny_cfg(64, 2, 5).with_memory_channels(24).with_reward_done(true);
    spec.scale = folo_world::WorldScale::Nano;
    let model = FlowWorldModel::new(spec, &mut Rng::seed(39)).unwrap();
    let actions = [[0u32, 3], [1, 2]].map(|a| Tensor::from_slice(&a, [1, 2]).unwrap());
    let cfg = SampleConfig::new(OdeSolver::Midpoint, 2)
        .with_antithetic_mean(true)
        .with_context_noise_level(0.12)
        .with_schedule(TimeSchedule::Shifted(1.7));
    check_gpu_grid(model, dev, actions, cfg, DType::F32);
}

#[test]
fn gpu_opposite_dit_averages_recurrent_predictions_with_changing_actions() {
    let Some(dev) = crate::common::gpu() else { return };
    let mut spec = tiny_dit_cfg(8, 2, 5).with_memory_channels(4).with_reward_done(true);
    spec.base.action = WorldActionConfig::Continuous { dim: 2 };
    let mut rng = Rng::seed(38);
    for dtype in [DType::F32, DType::F16] {
        if dtype == DType::F16 && !folo_core::backend::computes_f16(dev) {
            continue;
        }
        let model = DiTWorldModel::new(spec.clone(), &mut rng).unwrap();
        let actions =
            std::array::from_fn(|_| Tensor::randn([1, 2, 2], 0., 0.4, &mut rng).to_dtype(dtype).unwrap());
        let cfg = SampleConfig::new(OdeSolver::Heun, 3)
            .with_schedule(TimeSchedule::Cosine)
            .with_antithetic_mean(true);
        check_gpu_grid(model, dev, actions, cfg, dtype);
    }
}

#[test]
fn latent_wrappers_select_their_single_native_backbone() -> folo_world::Result<()> {
    use crate::common::tiny_vae;
    use folo_world::{LatentDiTWorldModel, LatentFlowWorldModel, NativeSampler};

    let mut rng = Rng::seed(120);
    let unet = FlowWorldModel::new(tiny_cfg(32, 2, 3).with_latent_channels(4), &mut rng)?;
    let dit =
        DiTWorldModel::new(tiny_dit_cfg(32, 2, 3).with_patch_size(2).with_latent_channels(4), &mut rng)?;
    let unet = LatentFlowWorldModel::new(unet, tiny_vae(4, 4, 9))?;
    let dit = LatentDiTWorldModel::new(dit, tiny_vae(4, 4, 9))?;
    assert!(matches!(unet.native_sampler(), Some(NativeSampler::Unet(_))));
    assert!(matches!(dit.native_sampler(), Some(NativeSampler::Dit(_))));
    Ok(())
}

#[test]
fn custom_router_can_use_a_different_backbone_for_the_null_branch() -> folo_world::Result<()> {
    use folo_world::{VelocityOutput, WorldModelConfig};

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
            context: &Tensor,
            t: &Tensor,
            tau: &Tensor,
            action: &Tensor,
        ) -> folo_world::Result<VelocityOutput> {
            let branch = if action.to_vec::<u32>()?[0] == 5 { &self.1 } else { &self.0 };
            branch.predict_velocity(x, context, t, tau, action)
        }
    }

    let _guard = no_grad();
    let mut rng = Rng::seed(283);
    let cfg = tiny_cfg(8, 2, 5);
    let router = Router(FlowWorldModel::new(cfg.clone(), &mut rng)?, FlowWorldModel::new(cfg, &mut rng)?);
    randomize_zero_init_layers(&router.0, 22, 0.04);
    randomize_zero_init_layers(&router.1, 24, 0.04);
    assert!(router.native_sampler().is_none());
    let action = Tensor::from_slice(&[2u32], [1])?;
    let null = Tensor::from_slice(&[5u32], [1])?;
    let ctx = Tensor::randn([1, 6, 8, 8], 0., 0.35, &mut rng);
    let z0 = Tensor::randn([1, 3, 8, 8], 0., 1., &mut rng);
    let config = SampleConfig::new(OdeSolver::Euler, 2).with_cfg_scale(1.7).with_context_noise_level(0.2);
    let sample = sample_next_frame_from_noise_with_memory(&router, &ctx, &action, &z0, None, &config)?;
    let tau = Tensor::from_slice(&[0.2f32], [1])?;
    let mut x = z0;
    for time in [0.0f32, 0.5] {
        let t = Tensor::from_slice(&[time], [1])?;
        let c = router.0.predict_velocity(&x, &ctx, &t, &tau, &action)?.velocity;
        let u = router.1.predict_velocity(&x, &ctx, &t, &tau, &null)?.velocity;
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
    let ctx = Tensor::randn([1, 6, 8, 8], 0.0, 0.35, &mut rng);
    let act = Tensor::from_slice(&[0.6f32, -0.2], [1, 2, 1]).unwrap();
    let z0 = Tensor::randn([1, 3, 8, 8], 0.0, 1.0, &mut rng);
    let cfg = SampleConfig::new(OdeSolver::Euler, 2).with_cfg_scale(1.5).with_context_noise_level(0.2);
    // grad_check_with runs the analytic pass with autograd and the probes under no_grad.
    grad_check_with(
        |xs| {
            Ok(folo_world::sample_next_frame_from_noise(&model, &xs[0], &xs[1], &xs[2], &cfg)
                .unwrap()
                .raw_frame)
        },
        &[ctx, act, z0],
        &GradCheck { max_checks: 2, ..Default::default() },
    )
    .unwrap();
}
