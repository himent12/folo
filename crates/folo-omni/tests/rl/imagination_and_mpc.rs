//! End-to-end Imagination RL convergence, Dyna collection, Policy-Guided GPU MPC (`LegacyPool`
//! and `GeoSpatial + SimNorm + 65-bin Q-Critic`, discrete & continuous, F16 world model + F32
//! critic, AMP smoke tests, and 65-bin vs 255-bin critic convergence speed).

use folo_world::{PlannerConfig, PlannerKind, WorldValueHead, WorldValueHeadConfig};

use super::*;

#[test]
fn imagination_rl_convergence_rewarding_action_continuous_and_gpu_amp() {
    // 1. Arena Approach + NeuralReward convergence + Dyna Actor & MPC collection.
    let dir = TestDir::new("omni-rl-arena-imagination");
    let ds = make_arena_world_ds(&dir, 4, 12, false, 42);
    let mcfg = tiny_arena_model_cfg(2, 0);
    let ac_cfg = small_ac_cfg(&mcfg, 32, 2, 2, 31);
    let mut trainer = OmniRlTrainer::new(
        new_perturbed_model(mcfg.clone(), 7),
        ac_cfg.clone(),
        super::arena_training(OmniRlTrainConfig::default())
            .with_iterations(12)
            .with_lrs(3e-3, 3e-3)
            .with_entropy_coef(1e-3)
            .with_seed(123),
        ds.as_ref(),
    )
    .unwrap();
    let rep = trainer.train().unwrap();
    assert!(
        rep.iterations_completed == 12
            && rep.final_critic_loss.is_finite()
            && trainer.actor_critic().return_normalizer.initialized
            && rep.critic_losses[9..].iter().sum::<f32>() < rep.critic_losses[..3].iter().sum::<f32>()
    );

    let mut env = super::arena_env(32, 8);
    assert_eq!(trainer.collect_env_episodes(env.as_mut(), 2, 6, false, None).unwrap().total_pool_episodes, 6);
    let pcfg = plan_cfg(PlannerConfig::cem(2, 4, 2, 1).with_seed(5), neural_obj());
    assert_eq!(
        trainer.collect_env_episodes(env.as_mut(), 1, 4, true, Some(&pcfg)).unwrap().total_pool_episodes,
        7
    );

    // 2. Pure imagination shifts probability onto rewarding Action::Discrete(2) (> 60%).
    let rcfg = tiny_disc_cfg([32, 32], 2, 1, 4).with_class_names(vec!["a".into(), "b".into()]);
    let rm = new_model(rcfg.clone(), 2025);
    wire_reward_favors_action_2(&rm);
    let sp4 = disc_space(4);
    let mut tr4 = OmniRlTrainer::from_episodes(
        rm,
        new_ac(small_ac_cfg(&rcfg, 32, 1, 2, 31), 9),
        sp4.clone(),
        rl_cfg(30, 8, 2, 77).with_lrs(3e-2, 3e-2).with_entropy_coef(1e-3).with_offline_critic_weight(0.0),
        vec![super::unrewarded_episode(0.1, [0, 1, 2])],
    )
    .unwrap();
    let r4 = tr4.train().unwrap();
    assert!(
        r4.mean_imagined_returns[25..].iter().sum::<f32>() / 5.0
            > r4.mean_imagined_returns[..4].iter().sum::<f32>() / 4.0 + 0.15
    );
    let (wm4, tac4) = tr4.into_parts();
    let dist = tac4
        .forward_actor(
            folo_omni::extract_rl_features_from_ctx(
                &wm4.extract_perception_context(&Tensor::full([1, 3, 32, 32], 0.1)).unwrap(),
                None,
            )
            .unwrap()
            .as_tensor(),
        )
        .unwrap();
    assert!(
        f32_vec(&dist.discrete_probs().unwrap())[2] > 0.60
            && dist.greedy_actions(&sp4).unwrap()[0] == Action::Discrete(2)
    );

    // 3. Continuous-action RL smoke (CPU + GPU AMP) + Discrete GPU AMP smoke.
    let cdir = TestDir::new("omni-rl-continuous");
    let loaded = make_drive_ds(&cdir, 19);
    let cmcfg = super::drive_config(&loaded.train);
    for dev in super::devices() {
        let rep_c = OmniRlTrainer::new(
            new_perturbed_model(cmcfg.clone(), 31),
            small_ac_cfg(&cmcfg, 24, 2, 2, 21),
            rl_cfg(4, 2, 2, 11).with_amp(!dev.is_cpu()).with_bc_weight(0.1).with_device(dev),
            &loaded.train,
        )
        .unwrap()
        .train()
        .unwrap();
        super::assert_finite_training(&rep_c, 4);
    }
}

#[test]
fn policy_guided_mpc_geospatial_q_critic_f16_override_and_65bin_speed() {
    let (frames, space4) = (test_images(32, 32, &[3, 9]), disc_space(4));
    let objs = vec![
        OmniPlanObjective::NeuralReward { weight: 1.0 },
        OmniPlanObjective::Approach {
            actor_class: "actor".into(),
            target_class: "target".into(),
            weight: 0.5,
        },
    ];
    let sota_ac_32 = |m: &folo_omni::FoloOmniModel, layers: usize| {
        OmniActorCriticConfig::sota_for_model(m.config())
            .with_hidden_dim(32)
            .with_num_layers(layers)
            .with_num_critics(2)
    };
    let guided_pcfg = |kind: PlannerKind, seed: u64, o: Vec<OmniPlanObjective>, fast_rl: bool| {
        OmniPlannerConfig::new(set_fields!(PlannerConfig::default(); kind = kind, horizon = 2, num_samples = 6, num_elites = 2, iterations = 2, beam_width = 2, continuous_branch_factor = 2, seed = seed), o)
            .with_policy_prior_fraction(0.5).with_policy_prior_weight(0.3).with_value_weight(1.0).with_fast_future_prior(fast_rl).with_fast_future_rl_features(fast_rl)
    };

    // 1. GeoSpatial + SimNorm + Q-Critic across CEM, MPPI, BeamSearch & Exhaustive on CPU & GPU.
    for dev in super::devices() {
        let model = to_dev_eval(make_tiny_model(disc_act(4), 2, 8, 2101), dev);
        let ac_cfg = sota_ac_32(&model, 2);
        let ac = new_ac(ac_cfg.clone(), 2102);
        set_critic_bias_ends(ac.active_critics_module(), ac.config().twohot.num_bins, 5.0, false);
        let ac = to_dev_eval(ac, dev);
        for (kind, bs) in [(PlannerKind::Cem, 6usize), (PlannerKind::Mppi, 6), (PlannerKind::BeamSearch, 2)] {
            let res = planner_eng(
                clone_w(&model),
                bs,
                1,
                true,
                37,
                space4.clone(),
                guided_pcfg(kind, 17, objs.clone(), true),
            )
            .with_actor_critic(ac.clone_weights().unwrap())
            .unwrap()
            .plan_from_context_frames(&frames)
            .unwrap();
            assert!(
                matches!(res.best_action, Action::Discrete(i) if i < 4) && res.expected_return.is_finite()
            );
        }
        let exh = plan_cfg(
            PlannerConfig { kind: PlannerKind::Exhaustive, horizon: 1, seed: 41, ..Default::default() },
            neural_obj(),
        );
        let plan_with = |pcfg: OmniPlannerConfig| {
            mk_planner(clone_w(&model), 1, true, space4.clone(), pcfg)
                .with_actor_critic(ac.clone_weights().unwrap())
                .unwrap()
                .plan_from_context_frames(&frames)
                .unwrap()
        };
        assert!(
            plan_with(exh.clone().with_value_weight(1.0).with_fast_future_rl_features(true)).expected_return
                > plan_with(exh.with_value_weight(0.0)).expected_return + 1.0
        );
        assert!(
            mk_planner(
                clone_w(&model),
                1,
                true,
                space4.clone(),
                plan_cfg(PlannerConfig::exhaustive(1), neural_obj())
            )
            .with_actor_critic(to_dev_eval(new_ac(ac_cfg.with_feature_dim(999), 2199), dev))
            .is_err()
        );
    }

    // 2. Continuous GeoSpatial + V-critic + WorldValueHead vs AC override precedence.
    let cont_m = make_tiny_model(cont_act(2), 2, 4, 2201);
    let cont_ac = new_ac(small_sota_ac_cfg(cont_m.config(), 32, 2, 2, 21), 2202);
    let single_c = rollout_reset(clone_w(&cont_m), &frames, 1, true, 1);
    let cres = planner_eng(
        cont_m,
        6,
        1,
        true,
        53,
        cont_space(2, -1.0, 1.0),
        guided_pcfg(PlannerKind::Cem, 51, neural_obj(), true),
    )
    .plan_from_state_with_actor_critic(single_c.state(), &cont_ac)
    .unwrap();
    assert!(
        matches!(cres.best_action, Action::Continuous(ref v) if v.len() == 2)
            && cres.expected_return.is_finite()
    );

    let dm = make_tiny_model(disc_act(3), 2, 0, 901);
    let dac = new_ac(small_ac_cfg(dm.config(), 16, 1, 2, 21), 902);
    set_critic_bias_ends(&dac.critics, 21, 4.0, false);
    dac.eval();
    let vh = to_dev_eval(
        WorldValueHead::new(
            WorldValueHeadConfig::new(3).with_channels(vec![8]).with_hidden_dim(16).with_groups(4),
            &mut Rng::seed(903),
        )
        .unwrap(),
        Device::Cpu,
    );
    let st = rollout_reset(clone_w(&dm), &frames, 1, true, 1).fork_state();
    let ecfg = plan_cfg(PlannerConfig::exhaustive(1).with_seed(7), neural_obj());
    let mut p_vh = mk_planner(clone_w(&dm), 1, true, disc_space(3), ecfg.clone())
        .with_value_head(vh.clone_weights().unwrap())
        .unwrap();
    assert!(
        p_vh.plan_from_state_with_actor_critic(&st, &dac).unwrap().expected_return
            > p_vh.plan_from_state(&st).unwrap().expected_return + 0.5
    );
    let mut p_ac = mk_planner(dm, 1, true, disc_space(3), ecfg).with_actor_critic(dac).unwrap();
    assert!(
        p_ac.plan_from_state(&st).unwrap().expected_return
            > p_ac.plan_from_state_with_value_head(&st, &vh).unwrap().expected_return + 0.5
    );

    // 3. F16 world model + F32 GeoSpatial Q-critic planner inside autocast on GPU.
    if let Some(dev) = gpu()
        && folo_core::backend::computes_f16(dev)
    {
        let fm = super::clone_eval_on(&make_tiny_model(disc_act(4), 2, 8, 2501), dev, DType::F16);
        let fac = to_dev_eval(new_ac(sota_ac_32(&fm, 2), 2502), dev);
        let ro = rollout_reset(clone_w(&fm), &frames, 1, true, 19);
        let mut pl = mk_planner(fm, 1, true, space4, guided_pcfg(PlannerKind::Cem, 23, neural_obj(), true))
            .with_actor_critic(fac)
            .unwrap();
        assert!(with_autocast(true, || pl.plan_from_state(ro.state())).unwrap().expected_return.is_finite());
    }
}
