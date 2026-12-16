//! The two trajectories in a point forecast read identical inputs except for the sign of z.

use super::*;

#[test]
fn antithetic_mean_is_opt_in_and_precedes_clamp_and_color() {
    let base = SampleConfig::new(OdeSolver::Euler, 1);
    let json = serde_json::to_string(&base).unwrap();
    assert!(!json.contains("antithetic_mean"));
    assert_eq!(serde_json::from_str::<SampleConfig>(&json).unwrap(), base);
    let cfg = base.with_antithetic_mean(true);
    assert_eq!(serde_json::from_str::<SampleConfig>(&serde_json::to_string(&cfg).unwrap()).unwrap(), cfg);
    assert!(cfg.with_deterministic_init(true).validate().is_err());

    // z = ±2 yields 2.5 and -1.5. Clamping each first would give zero.
    let model =
        FnWorldModel::new(tiny_cfg(8, 1, 3), |x, _, _, _, _| Ok(vel_only(x.mul(x)?.mul_scalar(0.125)?)));
    let ctx = Tensor::full([1, 3, 8, 8], 0.45);
    let z = Tensor::full([1, 3, 8, 8], 2.);
    let action = Tensor::from_vec(vec![0u32], [1]).unwrap();
    let run = |noise: &Tensor, cfg: &SampleConfig| {
        sample_next_frame_from_noise(&model, &ctx, &action, noise, cfg).unwrap()
    };
    let c = cfg.with_color_feedback(true);
    folo_core::with_no_grad(|| {
        let out = run(&z, &c);
        let raw = Tensor::full([1, 3, 8, 8], 0.5);
        let expected = c.finish_frame(raw.clone(), &ctx, true).unwrap().0;
        assert_ne!(bits(&raw), bits(&expected));
        assert_eq!(bits(&out.raw_frame), bits(&raw));
        assert_eq!(bits(&out.frame), bits(&expected));
    });
    use folo_core::testing::{GradCheck, grad_check_with};
    grad_check_with(
        |xs| Ok(run(&xs[0], &cfg).raw_frame),
        &[z],
        &GradCheck { max_checks: 3, ..Default::default() },
    )
    .unwrap();
}

fn independent(model: impl WorldModel, action: Tensor) {
    let _guard = no_grad();
    common::randomize_zero_init_layers(&model, 312, 0.025);
    let mut rng = Rng::seed(2591);
    let ctx = Tensor::randn([2, 6, 8, 8], 0., 0.35, &mut rng);
    let z = Tensor::randn([2, 3, 8, 8], 0., 1., &mut rng);
    let mem = Tensor::randn(model.memory_shape(2, [8, 8]).unwrap(), 0., 0.15, &mut rng);
    let before = bits(&mem);
    let run = |start: &Tensor, cfg: &SampleConfig| {
        folo_world::sample_next_frame_from_noise_with_memory(&model, &ctx, &action, start, Some(&mem), cfg)
            .unwrap()
    };
    for base in [
        SampleConfig::new(OdeSolver::Euler, 1),
        SampleConfig::new(OdeSolver::Midpoint, 1).with_cfg_scale(1.5),
        SampleConfig::new(OdeSolver::Heun, 2)
            .with_cfg_scale(1.6)
            .with_cfg_rescale(0.3)
            .with_schedule(folo_world::TimeSchedule::Cosine),
    ] {
        let a = run(&z, &base);
        let b = run(&z.mul_scalar(-1.).unwrap(), &base);
        let pair = run(&z, &base.with_antithetic_mean(true));
        for (x, y, m, name) in [
            (a.raw_frame, b.raw_frame, pair.raw_frame, "endpoint"),
            (a.memory.unwrap(), b.memory.unwrap(), pair.memory.unwrap(), "memory"),
            (a.reward.unwrap(), b.reward.unwrap(), pair.reward.unwrap(), "reward"),
            (a.done_logits.unwrap(), b.done_logits.unwrap(), pair.done_logits.unwrap(), "done logits"),
        ] {
            let want = x.add(&y).unwrap().mul_scalar(0.5).unwrap();
            assert_close(&m, &want, 1e-6, 1e-6, name);
        }
        assert_eq!(before, bits(&mem));
    }
}

#[test]
fn antithetic_trajectories_share_only_the_incoming_memory() {
    let unet = tiny_cfg(8, 2, 5).with_memory_channels(4).with_reward_done(true);
    independent(
        FlowWorldModel::new(unet, &mut Rng::seed(377)).unwrap(),
        Tensor::from_slice(&[2u32, 3, 1, 4], [2, 2]).unwrap(),
    );
    let mut dit = common::tiny_dit_cfg(8, 2, 5).with_memory_channels(4).with_reward_done(true);
    dit.base.action = WorldActionConfig::Continuous { dim: 2 };
    independent(
        folo_world::DiTWorldModel::new(dit, &mut Rng::seed(17)).unwrap(),
        Tensor::randn([2, 2, 2], 0., 0.45, &mut Rng::seed(55)),
    );
}

#[test]
fn antithetic_plan_does_not_replay_a_previous_single_trajectory() {
    let Some(dev) = common::gpu() else { return };
    let _guard = no_grad();
    let tiny = tiny_cfg(16, 2, 4).with_memory_channels(8).with_reward_done(true);
    let model = FlowWorldModel::new(tiny, &mut Rng::seed(53)).unwrap();
    common::randomize_zero_init_layers(&model, 723, 0.04);
    let base = SampleConfig::new(OdeSolver::Euler, 1);
    let build = || RolloutEngine::new(common::clone_flow_model(&model, dev), base, 991).unwrap();
    let (mut planned, mut eager) = (build(), build());
    eager.set_plans_enabled(false);
    let imgs = [common::synth_image(16, 16, 5), common::synth_image(16, 16, 13)];
    planned.reset_frames(&imgs, Some(610)).unwrap();
    eager.reset_frames(&imgs, Some(610)).unwrap();
    for use_pair in [false, true] {
        let cfg = base.with_antithetic_mean(use_pair);
        planned.set_sample_config(cfg).unwrap();
        eager.set_sample_config(cfg).unwrap();
        let start = planned.plan_replays();
        for a in [0, 1, 3] {
            let act = Action::Discrete(a);
            let got = planned.step(&act).unwrap();
            let want = eager.step(&act).unwrap();
            assert_close(&got.raw_latent, &want.raw_latent, 5e-5, 5e-5, "planned endpoint");
            assert_close(
                planned.state().memory.as_ref().unwrap(),
                eager.state().memory.as_ref().unwrap(),
                5e-5,
                5e-5,
                "planned memory",
            );
        }
        assert_eq!(planned.plan_replays(), start + 1, "{:?}", planned.plan_refusal());
    }
}
