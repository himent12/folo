//! Compare native sampling to full, independent forwards over the same weights and inputs.

use folo_core::rng::Rng;
use folo_core::testing::{GradCheck, grad_check_with};
use folo_core::{DType, Tensor, no_grad};
use folo_world::{
    DiTWorldModel, FlowWorldModel, LatentDiTWorldModel, LatentFlowWorldModel, NativeSampler, OdeSolver,
    SampleConfig, TimeSchedule, VelocityOutput, WorldError, WorldModel, WorldModelConfig, WorldScale,
    sample_next_frame_from_noise, sample_next_frame_from_noise_with_memory,
};

use crate::common::*;

fn check(model: impl WorldModel, action: Tensor) {
    let _guard = no_grad();
    randomize_zero_init_layers(&model, 11, 0.04);
    assert!(model.native_sampler().is_some());
    let reference = FullForward(model);
    assert!(reference.native_sampler().is_none());
    let mut rng = Rng::seed(99);
    let (ctx, z0) =
        (Tensor::randn([2, 6, 8, 8], 0.0, 0.35, &mut rng), Tensor::randn([2, 3, 8, 8], 0.0, 1.0, &mut rng));
    let mem = Tensor::randn(reference.0.memory_shape(2, [8, 8]).unwrap(), 0.0, 0.2, &mut rng);
    for cfg in [
        euler(3),
        SampleConfig::new(OdeSolver::Midpoint, 1).with_cfg_scale(1.7),
        SampleConfig::new(OdeSolver::Heun, 3)
            .with_schedule(TimeSchedule::Shifted(2.5))
            .with_cfg_scale(2.0)
            .with_cfg_rescale(0.45),
    ] {
        let cfg = cfg.with_context_noise_level(0.17);
        let sample = |m: &dyn WorldModel, c: &SampleConfig| {
            sample_next_frame_from_noise_with_memory(m, &ctx, &action, &z0, Some(&mem), c).unwrap()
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

folo_world::define_shared_world_model!(CallerModel);

fn check_cpu_steps<W: WorldModel>(make: impl Fn() -> W) {
    let build = || {
        let m = make();
        randomize_zero_init_layers(&m, 72, 0.02);
        m
    };
    let cfg = euler(1);
    let (mut native, mut caller) =
        (rollout_e(build(), cfg, 35), rollout_e(CallerModel::new(build()), cfg, 35));
    let _cast = folo_core::autocast();
    for (id, c) in [(1, cfg), (2, SampleConfig::new(OdeSolver::Heun, 2).with_cfg_scale(1.5))] {
        let action = folo_data::world::Action::Discrete(id);
        let (a, b) =
            (native.step_with_config(&action, &c).unwrap(), caller.step_with_config(&action, &c).unwrap());
        let (s, t) = (native.state(), caller.state());
        assert_eq!((a.step, s.step, s.rng_counter), (b.step, t.step, t.rng_counter));
        for (got, expected) in [
            (&a.frame, &b.frame),
            (&a.raw_latent, &b.raw_latent),
            (a.reward_tensor.as_ref().unwrap(), b.reward_tensor.as_ref().unwrap()),
            (a.done_logits.as_ref().unwrap(), b.done_logits.as_ref().unwrap()),
            (&s.context, &t.context),
            (s.memory.as_ref().unwrap(), t.memory.as_ref().unwrap()),
        ] {
            assert!(!got.requires_grad() && bits(got) == bits(expected));
        }
        assert!(folo_core::is_grad_enabled() && folo_core::autocast_dtype() == Some(DType::F16));
    }
}

#[test]
fn native_factored_and_pooled_cpu_rollouts_match_full_forwards() {
    check(
        flow_raw(tiny_cfg(8, 2, 5).with_memory_channels(4).with_reward_done(true), 31),
        t_u32(&[0, 3, 2, 1], [2, 2]),
    );
    check(
        dit_raw(tiny_dit_cont_cfg(8, 2, 2).with_memory_channels(4).with_reward_done(true), 43),
        Tensor::randn([2, 2, 2], 0.0, 0.4, &mut Rng::seed(63)),
    );

    check_cpu_steps(|| flow_raw(tiny_cfg(8, 2, 3).with_reward_done(true).with_memory_channels(4), 22));
    check_cpu_steps(|| dit_raw(tiny_dit_cfg(8, 2, 3).with_reward_done(true).with_memory_channels(4), 42));
    let mk_unet_lat = || {
        LatentFlowWorldModel::new(
            flow_raw(
                tiny_cfg(32, 2, 3).with_latent_channels(4).with_reward_done(true).with_memory_channels(4),
                22,
            ),
            tiny_vae(4, 4, 9),
        )
        .unwrap()
    };
    let mk_dit_lat = || {
        LatentDiTWorldModel::new(
            dit_raw(
                tiny_dit_cfg(32, 2, 3).with_latent_channels(4).with_reward_done(true).with_memory_channels(4),
                42,
            ),
            tiny_vae(4, 4, 9),
        )
        .unwrap()
    };
    assert!(
        matches!(mk_unet_lat().native_sampler(), Some(NativeSampler::Unet(_)))
            && matches!(mk_dit_lat().native_sampler(), Some(NativeSampler::Dit(_)))
    );
    check_cpu_steps(mk_unet_lat);
    check_cpu_steps(mk_dit_lat);
}

fn check_gpu_grid(
    model: impl WorldModel,
    dev: folo_core::Device,
    actions: [Tensor; 2],
    cfg: SampleConfig,
    dtype: DType,
    exact_bits: bool,
) {
    let _guard = no_grad();
    randomize_zero_init_layers(&model, 72, 0.02);
    let model = prep_gpu(model, dev, dtype, true);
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
                assert_eq!(bits(actual), bits(&reference));
            }
        }
    }
    assert!(plans.replays() > 0, "{:?}", plans.refusal());
}

#[test]
fn gpu_batched_conditioning_validation_and_paired_replays() {
    let Some(dev) = gpu() else { return };
    {
        let _g = no_grad();
        let model = prep_gpu(flow_raw(tiny_cfg(8, 2, 5), 23), dev, DType::F32, true);
        let bad_action = Tensor::zeros([2, 2]).to_device(dev).unwrap();
        for (h, error) in [(7, "spatial size"), (8, "discrete action must have dtype")] {
            let e = sample_next_frame_from_noise(
                &model,
                &Tensor::zeros([2, 6, h, 8]).to_device(dev).unwrap(),
                &bad_action,
                &Tensor::zeros([2, 3, h, 8]).to_device(dev).unwrap(),
                &SampleConfig::default(),
            )
            .unwrap_err();
            assert!(e.to_string().contains(error), "{e}");
        }
    }

    let mut rng = Rng::seed(67);
    let spec = tiny_dit_cont_cfg(8, 2, 2).with_memory_channels(4).with_reward_done(true);
    for &dt in gpu_dtypes(dev) {
        check_gpu_grid(
            dit_raw(spec.clone(), 24),
            dev,
            std::array::from_fn(|_| Tensor::randn([3, 2, 2], 0., 0.4, &mut rng).to_dtype(dt).unwrap()),
            SampleConfig::new(OdeSolver::Midpoint, 2)
                .with_cfg_scale(1.7)
                .with_context_noise_level(0.12)
                .with_schedule(TimeSchedule::Shifted(1.7)),
            dt,
            true,
        );
        check_gpu_grid(
            flow_raw(tiny_cfg(8, 2, 5).with_memory_channels(4).with_reward_done(true), 33),
            dev,
            [[0u32, 3, 2, 4, 1, 0], [1, 2, 4, 3, 0, 1]].map(|a| t_u32(&a, [3, 2])),
            SampleConfig::new(OdeSolver::Heun, 2).with_antithetic_mean(true),
            dt,
            true,
        );
    }
    let mut nano_cfg = tiny_cfg(64, 2, 5).with_memory_channels(24).with_reward_done(true);
    nano_cfg.scale = WorldScale::Nano;
    check_gpu_grid(
        flow_raw(nano_cfg, 23),
        dev,
        [[0u32, 3], [1, 2]].map(|a| t_u32(&a, [1, 2])),
        SampleConfig::new(OdeSolver::Midpoint, 2)
            .with_schedule(TimeSchedule::Cosine)
            .with_cfg_scale(1.8)
            .with_context_noise_level(0.12),
        DType::F32,
        false,
    );
}

#[test]
fn custom_router_and_differentiable_factored_grad_check() -> folo_world::Result<()> {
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
    {
        let (_g, mut rng, cfg) = (no_grad(), Rng::seed(283), tiny_cfg(8, 2, 5));
        let router = Router(FlowWorldModel::new(cfg.clone(), &mut rng)?, FlowWorldModel::new(cfg, &mut rng)?);
        randomize_zero_init_layers(&router.0, 22, 0.04);
        randomize_zero_init_layers(&router.1, 24, 0.04);
        assert!(router.native_sampler().is_none());
        let (action, null) = (t_u32(&[2], [1]), t_u32(&[5], [1]));
        let (ctx, z0) =
            (Tensor::randn([1, 6, 8, 8], 0., 0.35, &mut rng), Tensor::randn([1, 3, 8, 8], 0., 1., &mut rng));
        let sample = sample_next_frame_from_noise_with_memory(
            &router,
            &ctx,
            &action,
            &z0,
            None,
            &euler(2).with_cfg_scale(1.7).with_context_noise_level(0.2),
        )?;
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
    }

    let mut rng = Rng::seed(75);
    let model = DiTWorldModel::new(tiny_dit_cont_cfg(8, 2, 1), &mut rng)?;
    randomize_zero_init_layers(&model, 49, 0.025);
    let (ctx, act, z0) = (
        Tensor::randn([1, 6, 8, 8], 0.0, 0.35, &mut rng),
        t_f32(&[0.6, -0.2], [1, 2, 1]),
        Tensor::randn([1, 3, 8, 8], 0.0, 1.0, &mut rng),
    );
    let cfg = euler(2).with_cfg_scale(1.5).with_context_noise_level(0.2);
    grad_check_with(
        |xs| Ok(sample_next_frame_from_noise(&model, &xs[0], &xs[1], &xs[2], &cfg).unwrap().raw_frame),
        &[ctx, act, z0],
        &GradCheck { max_checks: 2, ..Default::default() },
    )
    .unwrap();
    Ok(())
}
