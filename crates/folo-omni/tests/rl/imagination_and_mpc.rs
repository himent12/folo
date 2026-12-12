//! End-to-end Imagination RL convergence, Dyna collection, Policy-Guided GPU MPC (`LegacyPool`
//! and `GeoSpatial + SimNorm + 65-bin Q-Critic`, discrete & continuous, F16 world model + F32
//! critic, AMP smoke tests, and 65-bin vs 255-bin critic convergence speed).

use folo_api::OmniPlanObjective;
use folo_core::rng::Rng;
use folo_core::{DType, Device, Tensor, no_grad, with_autocast};
use folo_data::Image;
use folo_data::world::{
    Action, ActionSpace, DoneFlag, EnvConfig, Environment, StepInfo, StepOut, WorldDataset, WorldSynthConfig,
    create_env, open_world, write_world_synth,
};
use folo_nn::Module;
use folo_nn::optim::{AdamW, GradAccumulator, Optimizer, StandardGroups};
use folo_test_support::TestDir;
use folo_vision::nms::NmsConfig;
use folo_world::{
    PlannerConfig, PlannerKind, SymlogTwoHot, WorldActionConfig, WorldValueHead, WorldValueHeadConfig,
};

use folo_omni::{
    BatchedOmniRolloutEngine, BatchedPriorMode, FoloOmniModel, OmniActorCritic, OmniActorCriticConfig,
    OmniModelConfig, OmniPlanner, OmniPlannerConfig, OmniRlEpisode, OmniRlFeatureMode, OmniRlTrainConfig,
    OmniRlTrainer, OmniRolloutEngine, OmniScale, load_omni_actor_critic_from_bytes,
    write_omni_actor_critic_to_bytes,
};

use super::{
    gpu, make_arena_world_ds, make_test_image, make_tiny_model, perturb_zero_inits, sample_1_det,
    tiny_arena_model_cfg, wire_reward_favors_action_2,
};

#[test]
fn imagination_rl_convergence_rewarding_action_continuous_and_gpu_amp() {
    let sample_1 = sample_1_det();
    // 1. Arena Approach + NeuralReward convergence, Dyna Actor & MPC collection, and select_action.
    let dir = TestDir::new("omni-rl-arena-imagination");
    let ds = make_arena_world_ds(&dir, 4, 12, false, 42);
    let mcfg = tiny_arena_model_cfg(2, 0);
    let mut rng = Rng::seed(7);
    let model = FoloOmniModel::new(mcfg.clone(), &mut rng).unwrap();
    perturb_zero_inits(&model, &mut rng);
    let ac_cfg = OmniActorCriticConfig::for_model(&mcfg)
        .with_hidden_dim(32)
        .with_num_layers(2)
        .with_num_critics(2)
        .with_twohot(SymlogTwoHot::new(31, 10.0).unwrap());
    let train_cfg = OmniRlTrainConfig::default()
        .with_iterations(12)
        .with_batch_size(4)
        .with_imagination_horizon(3)
        .with_lrs(3e-3, 3e-3)
        .with_entropy_coef(1e-3)
        .with_offline_critic_weight(0.5)
        .with_bc_weight(0.1)
        .with_objectives(vec![
            OmniPlanObjective::Approach {
                actor_class: "player".into(),
                target_class: "star".into(),
                weight: 2.0,
            },
            OmniPlanObjective::NeuralReward { weight: 1.0 },
        ])
        .with_sample(sample_1)
        .with_nms(NmsConfig { conf: 0.05, ..NmsConfig::default() })
        .with_seed(123);
    let mut trainer = OmniRlTrainer::new(model, ac_cfg.clone(), train_cfg, ds.as_ref()).unwrap();
    let rep = trainer.train().unwrap();
    assert!(
        rep.iterations_completed == 12
            && rep.actor_steps >= 10
            && rep.critic_steps >= 10
            && rep.final_critic_loss.is_finite()
            && rep.final_actor_loss.is_finite()
            && trainer.actor_critic().return_normalizer.initialized
    );
    assert!(rep.critic_losses[9..].iter().sum::<f32>() < rep.critic_losses[..3].iter().sum::<f32>());

    let mut env = create_env(
        "arena",
        EnvConfig { resolution: [32, 32], fps: 15.0, max_steps: 8, continuous: Some(false) },
    )
    .unwrap();
    assert_eq!(trainer.collect_env_episodes(env.as_mut(), 2, 6, false, None).unwrap().total_pool_episodes, 6);
    let pcfg = OmniPlannerConfig::new(
        PlannerConfig {
            kind: PlannerKind::Cem,
            horizon: 2,
            num_samples: 4,
            num_elites: 2,
            iterations: 1,
            seed: 5,
            ..Default::default()
        },
        vec![OmniPlanObjective::NeuralReward { weight: 1.0 }],
    );
    assert_eq!(
        trainer.collect_env_episodes(env.as_mut(), 1, 4, true, Some(&pcfg)).unwrap().total_pool_episodes,
        7
    );
    assert!(trainer.train_iterations(3).unwrap().final_critic_loss.is_finite());
    let (wm, ac) = trainer.into_parts();
    let mut rollout = OmniRolloutEngine::new(wm, sample_1, 1).unwrap();
    let r = env.reset(77);
    rollout.reset_frames(&[r.frame.clone(), r.frame], Some(1)).unwrap();
    assert!(
        matches!(ac.select_action(rollout.omni_model(), rollout.state(), &env.action_space(), true, &mut Rng::seed(3)).unwrap(), Action::Discrete(i) if i < 9)
    );

    // 2. Pure imagination shifts probability decisively onto rewarding Action::Discrete(2) (> 60%).
    let rcfg = OmniModelConfig::new(
        OmniScale::TinyTest,
        [32, 32],
        2,
        1,
        WorldActionConfig::Discrete { num_actions: 4 },
    )
    .with_class_names(vec!["a".into(), "b".into()]);
    let rm = FoloOmniModel::new(rcfg.clone(), &mut Rng::seed(2025)).unwrap();
    wire_reward_favors_action_2(&rm);
    let ep = OmniRlEpisode {
        num_frames: 4,
        frame_shape: [3, 32, 32],
        frames: vec![0.1f32; 4 * 3 * 32 * 32],
        actions_discrete: vec![0, 1, 2],
        actions_continuous: Vec::new(),
        rewards: None,
        dones: vec![DoneFlag::Running; 3],
    };
    let sp4 = ActionSpace::Discrete { names: vec!["a0".into(), "a1".into(), "a2".into(), "a3".into()] };
    let ac4 = OmniActorCritic::new(
        OmniActorCriticConfig::for_model(&rcfg)
            .with_hidden_dim(32)
            .with_num_layers(1)
            .with_num_critics(2)
            .with_twohot(SymlogTwoHot::new(31, 10.0).unwrap()),
        &mut Rng::seed(9),
    )
    .unwrap();
    let mut tr4 = OmniRlTrainer::from_episodes(
        rm,
        ac4,
        sp4.clone(),
        OmniRlTrainConfig::default()
            .with_iterations(30)
            .with_batch_size(8)
            .with_imagination_horizon(2)
            .with_lrs(3e-2, 3e-2)
            .with_entropy_coef(1e-3)
            .with_offline_critic_weight(0.0)
            .with_sample(sample_1)
            .with_seed(77),
        vec![ep],
    )
    .unwrap();
    let r4 = tr4.train().unwrap();
    assert!(
        r4.mean_imagined_returns[25..].iter().sum::<f32>() / 5.0
            > r4.mean_imagined_returns[..4].iter().sum::<f32>() / 4.0 + 0.15
    );
    assert!(
        r4.critic_losses[25..].iter().sum::<f32>() / 5.0 < r4.critic_losses[..4].iter().sum::<f32>() / 4.0,
        "pure-imagination critic loss should decrease: {:?}",
        r4.critic_losses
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
        dist.discrete_probs().unwrap().to_vec::<f32>().unwrap()[2] > 0.60
            && dist.greedy_actions(&sp4).unwrap()[0] == Action::Discrete(2)
    );

    // 3. Continuous-action RL smoke (CPU + GPU AMP) + Discrete GPU AMP smoke.
    let cdir = TestDir::new("omni-rl-continuous");
    write_world_synth(
        &WorldSynthConfig {
            environment: "drive".into(),
            episodes: 2,
            val_fraction: 0.0,
            resolution: [32, 32],
            max_steps: 6,
            seed: 19,
            include_boxes: false,
            ..Default::default()
        },
        cdir.path(),
    )
    .unwrap();
    let loaded = open_world(cdir.path()).unwrap();
    let cmcfg = OmniModelConfig::new(
        OmniScale::TinyTest,
        [32, 32],
        2,
        2,
        WorldActionConfig::from_action_space(loaded.train.action_space()).unwrap(),
    );
    let mut devs = vec![(Device::Cpu, false)];
    if let Some(d) = gpu() {
        devs.push((d, true));
    }
    for (dev, amp) in devs {
        let cm = FoloOmniModel::new(cmcfg.clone(), &mut Rng::seed(31)).unwrap();
        perturb_zero_inits(&cm, &mut Rng::seed(32));
        let cac = OmniActorCriticConfig::for_model(&cmcfg)
            .with_hidden_dim(24)
            .with_num_layers(2)
            .with_num_critics(2)
            .with_twohot(SymlogTwoHot::new(21, 10.0).unwrap());
        let rep_c = OmniRlTrainer::new(
            cm,
            cac,
            OmniRlTrainConfig::default()
                .with_iterations(4)
                .with_batch_size(2)
                .with_imagination_horizon(2)
                .with_amp(amp)
                .with_bc_weight(0.1)
                .with_sample(sample_1)
                .with_seed(11)
                .with_device(dev),
            &loaded.train,
        )
        .unwrap()
        .train()
        .unwrap();
        assert!(
            rep_c.iterations_completed == 4
                && rep_c.final_critic_loss.is_finite()
                && rep_c.final_actor_loss.is_finite()
        );
    }
    if let Some(dev) = gpu() {
        let gm = FoloOmniModel::new(mcfg, &mut Rng::seed(72)).unwrap();
        perturb_zero_inits(&gm, &mut Rng::seed(73));
        let rep_g = OmniRlTrainer::new(
            gm,
            ac_cfg,
            OmniRlTrainConfig::default()
                .with_iterations(4)
                .with_batch_size(4)
                .with_imagination_horizon(2)
                .with_amp(true)
                .with_sample(sample_1)
                .with_seed(74)
                .with_device(dev),
            ds.as_ref(),
        )
        .unwrap()
        .train()
        .unwrap();
        assert!(
            rep_g.iterations_completed == 4
                && rep_g.final_critic_loss.is_finite()
                && rep_g.final_actor_loss.is_finite()
        );
    }
}

#[test]
fn policy_guided_mpc_legacy_geospatial_q_critic_f16_and_dyna_guidance() {
    let sample_1 = sample_1_det();
    let frames = vec![make_test_image(32, 32, 3), make_test_image(32, 32, 9)];
    let space4 = ActionSpace::Discrete { names: vec!["a0".into(), "a1".into(), "a2".into(), "a3".into()] };
    let objs = vec![
        OmniPlanObjective::NeuralReward { weight: 1.0 },
        OmniPlanObjective::Approach {
            actor_class: "actor".into(),
            target_class: "target".into(),
            weight: 0.5,
        },
    ];

    // 1. GeoSpatial + SimNorm + Q-Critic across CEM, MPPI, BeamSearch (in-place + chunked), Exhaustive on CPU & GPU.
    let mut devs = vec![Device::Cpu];
    if let Some(d) = gpu() {
        devs.push(d);
    }
    for dev in devs {
        let mut model = make_tiny_model(WorldActionConfig::Discrete { num_actions: 4 }, 2, 8, 2101);
        model.to_device(dev).unwrap();
        model.eval();
        let ac_cfg = OmniActorCriticConfig::sota_for_model(model.config())
            .with_hidden_dim(32)
            .with_num_layers(2)
            .with_num_critics(2);
        let mut ac = OmniActorCritic::new(ac_cfg.clone(), &mut Rng::seed(2102)).unwrap();
        {
            let _ng = no_grad();
            let bins = ac.config().twohot.num_bins;
            for nt in ac.active_critics_module().named_tensors() {
                if nt.name.ends_with(".out.bias") {
                    let mut b = vec![0.0f32; nt.tensor.numel()];
                    for ch in b.chunks_mut(bins) {
                        *ch.last_mut().unwrap() = 5.0;
                    }
                    nt.tensor.copy_from(&Tensor::from_vec(b, nt.tensor.dims()).unwrap()).unwrap();
                }
            }
        }
        ac.to_device(dev).unwrap();
        ac.eval();

        for fast_rl in [false, true] {
            for (kind, bs) in [
                (PlannerKind::Cem, 6usize),
                (PlannerKind::Mppi, 6),
                (PlannerKind::BeamSearch, 8),
                (PlannerKind::BeamSearch, 2),
            ] {
                let pcfg = OmniPlannerConfig::new(
                    PlannerConfig {
                        kind,
                        horizon: 2,
                        num_samples: 6,
                        num_elites: 2,
                        iterations: 2,
                        beam_width: 2,
                        seed: 17,
                        ..Default::default()
                    },
                    objs.clone(),
                )
                .with_policy_prior_fraction(0.5)
                .with_policy_prior_weight(0.3)
                .with_value_weight(1.0)
                .with_fast_future_prior(fast_rl)
                .with_fast_future_rl_features(fast_rl);
                let mut pl = OmniPlanner::from_engine(
                    BatchedOmniRolloutEngine::new(model.clone_weights().unwrap(), sample_1, bs, 37).unwrap(),
                    space4.clone(),
                    pcfg,
                )
                .unwrap()
                .with_actor_critic(ac.clone_weights().unwrap())
                .unwrap();
                let res = pl.plan_from_context_frames(&frames).unwrap();
                assert!(
                    matches!(res.best_action, Action::Discrete(i) if i < 4)
                        && res.expected_return.is_finite()
                );
            }
        }
        // Exhaustive terminal Q-bootstrap lifts return + mismatched feature_dim rejected.
        let exh = OmniPlannerConfig::new(
            PlannerConfig { kind: PlannerKind::Exhaustive, horizon: 1, seed: 41, ..Default::default() },
            vec![OmniPlanObjective::NeuralReward { weight: 1.0 }],
        );
        let r0 = OmniPlanner::new(
            model.clone_weights().unwrap(),
            sample_1,
            space4.clone(),
            exh.clone().with_value_weight(0.0),
        )
        .unwrap()
        .with_actor_critic(ac.clone_weights().unwrap())
        .unwrap()
        .plan_from_context_frames(&frames)
        .unwrap();
        let r1 = OmniPlanner::new(
            model.clone_weights().unwrap(),
            sample_1,
            space4.clone(),
            exh.with_value_weight(1.0).with_fast_future_rl_features(true),
        )
        .unwrap()
        .with_actor_critic(ac.clone_weights().unwrap())
        .unwrap()
        .plan_from_context_frames(&frames)
        .unwrap();
        assert!(r1.expected_return > r0.expected_return + 1.0);

        let mut bad_ac = OmniActorCritic::new(
            ac_cfg.clone().with_feature_dim(ac_cfg.feature_dim + 4),
            &mut Rng::seed(2199),
        )
        .unwrap();
        bad_ac.to_device(dev).unwrap();
        assert!(
            OmniPlanner::new(
                model.clone_weights().unwrap(),
                sample_1,
                space4.clone(),
                OmniPlannerConfig::new(
                    PlannerConfig::exhaustive(1),
                    vec![OmniPlanObjective::NeuralReward { weight: 1.0 }]
                )
            )
            .unwrap()
            .with_actor_critic(bad_ac)
            .is_err()
        );
        assert_eq!(
            BatchedOmniRolloutEngine::new(model, sample_1, 2, 1)
                .unwrap()
                .with_prior_mode(BatchedPriorMode::FuturePyramidReuse)
                .prior_mode(),
            BatchedPriorMode::FuturePyramidReuse
        );
    }

    // 2. Continuous GeoSpatial + SimNorm + V-critic across CEM/MPPI/Beam + WorldValueHead override precedence + chunked tie-breaking.
    let cont_sp = ActionSpace::Continuous {
        dim: 2,
        low: vec![-1.0, -1.0],
        high: vec![1.0, 1.0],
        names: vec!["vx".into(), "vy".into()],
    };
    let cont_m = make_tiny_model(WorldActionConfig::Continuous { dim: 2 }, 2, 4, 2201);
    let cont_ac = OmniActorCritic::new(
        OmniActorCriticConfig::sota_for_model(cont_m.config())
            .with_hidden_dim(32)
            .with_num_layers(2)
            .with_num_critics(2)
            .with_twohot(SymlogTwoHot::new(21, 10.0).unwrap()),
        &mut Rng::seed(2202),
    )
    .unwrap();
    assert!(!cont_ac.config().use_q_critic && cont_ac.config().feature_mode == OmniRlFeatureMode::GeoSpatial);
    let mut single_c = OmniRolloutEngine::new(cont_m.clone_weights().unwrap(), sample_1, 1).unwrap();
    single_c.reset_frames(&frames, Some(1)).unwrap();
    for (kind, bs) in [
        (PlannerKind::Cem, 6usize),
        (PlannerKind::Mppi, 6),
        (PlannerKind::BeamSearch, 8),
        (PlannerKind::BeamSearch, 2),
    ] {
        let pcfg = OmniPlannerConfig::new(
            PlannerConfig {
                kind,
                horizon: 2,
                num_samples: 6,
                num_elites: 2,
                iterations: 1,
                beam_width: 2,
                continuous_branch_factor: 3,
                seed: 51,
                ..Default::default()
            },
            vec![OmniPlanObjective::NeuralReward { weight: 1.0 }],
        )
        .with_policy_prior_fraction(0.5)
        .with_policy_prior_weight(0.2)
        .with_value_weight(1.0)
        .with_fast_future_prior(true)
        .with_fast_future_rl_features(true);
        let mut pl = OmniPlanner::from_engine(
            BatchedOmniRolloutEngine::new(cont_m.clone_weights().unwrap(), sample_1, bs, 53).unwrap(),
            cont_sp.clone(),
            pcfg,
        )
        .unwrap();
        let res = pl.plan_from_state_with_actor_critic(single_c.state(), &cont_ac).unwrap();
        assert!(
            matches!(res.best_action, Action::Continuous(ref v) if v.len() == 2 && v.iter().all(|x| (-1.0..=1.0).contains(x)))
                && res.expected_return.is_finite()
        );
    }

    // Chunked BeamSearch policy prior tie-breaking steers to preferred Action 2.
    let z_m = FoloOmniModel::new(
        OmniModelConfig::new(
            OmniScale::TinyTest,
            [32, 32],
            2,
            1,
            WorldActionConfig::Discrete { num_actions: 3 },
        )
        .with_reward_done(false),
        &mut Rng::seed(12),
    )
    .unwrap();
    z_m.eval();
    let z_ac = OmniActorCritic::new(
        OmniActorCriticConfig::for_model(z_m.config())
            .with_hidden_dim(16)
            .with_num_layers(1)
            .with_num_critics(2),
        &mut Rng::seed(13),
    )
    .unwrap();
    {
        let _ng = no_grad();
        for nt in z_ac.actor.named_tensors() {
            if nt.name == "out.bias" {
                nt.tensor.copy_from(&Tensor::from_vec(vec![-4.0f32, -4.0, 4.0], [3]).unwrap()).unwrap();
            }
        }
    }
    z_ac.eval();
    let sp3 = ActionSpace::Discrete { names: vec!["a0".into(), "a1".into(), "a2".into()] };
    let mut pl_tie = OmniPlanner::from_engine(
        BatchedOmniRolloutEngine::new(z_m, sample_1, 2, 1).unwrap(),
        sp3,
        OmniPlannerConfig::new(
            PlannerConfig {
                kind: PlannerKind::BeamSearch,
                horizon: 2,
                beam_width: 2,
                seed: 9,
                ..Default::default()
            },
            vec![OmniPlanObjective::NeuralReward { weight: 1.0 }],
        )
        .with_policy_prior_weight(0.5)
        .with_value_weight(0.0),
    )
    .unwrap()
    .with_actor_critic(z_ac)
    .unwrap();
    assert_eq!(
        pl_tie.plan_from_context_frames(&[make_test_image(32, 32, 1)]).unwrap().action_sequence,
        vec![Action::Discrete(2), Action::Discrete(2)]
    );

    // 3. Dyna collect_env_episodes preserves GeoSpatial policy guidance on OmniPlanner.
    let mcfg_a = tiny_arena_model_cfg(1, 0);
    let wm = FoloOmniModel::new(mcfg_a.clone(), &mut Rng::seed(2301)).unwrap();
    {
        let _ng = no_grad();
        for (n, p) in wm.named_parameters() {
            if n.contains("reward_done_head.reward_out.") || n.contains("reward_done_head.done_out.") {
                p.copy_from(&Tensor::zeros(p.dims())).unwrap();
            }
        }
    }
    let ac_a = OmniActorCritic::new(
        OmniActorCriticConfig::sota_for_model(&mcfg_a)
            .with_hidden_dim(32)
            .with_num_layers(1)
            .with_num_critics(2),
        &mut Rng::seed(2302),
    )
    .unwrap();
    {
        let _ng = no_grad();
        for (n, p) in ac_a.actor.named_parameters() {
            if n == "out.weight" {
                p.copy_from(&Tensor::zeros(p.dims())).unwrap();
            } else if n == "out.bias" {
                let mut b = vec![-6.0f32; 9];
                b[5] = 12.0;
                p.copy_from(&Tensor::from_vec(b, p.dims()).unwrap()).unwrap();
            }
        }
    }
    struct RecEnv {
        inner: Box<dyn Environment>,
        taken: Vec<Action>,
    }
    impl Environment for RecEnv {
        fn name(&self) -> &'static str {
            self.inner.name()
        }
        fn action_space(&self) -> ActionSpace {
            self.inner.action_space()
        }
        fn resolution(&self) -> [u32; 2] {
            self.inner.resolution()
        }
        fn fps(&self) -> f32 {
            self.inner.fps()
        }
        fn reset(&mut self, seed: u64) -> StepOut {
            self.inner.reset(seed)
        }
        fn step(&mut self, a: &Action) -> StepOut {
            self.taken.push(a.clone());
            self.inner.step(a)
        }
        fn render(&self) -> Image {
            self.inner.render()
        }
        fn state_info(&self) -> StepInfo {
            self.inner.state_info()
        }
        fn clone_box(&self) -> Box<dyn Environment> {
            Box::new(RecEnv { inner: self.inner.clone_box(), taken: self.taken.clone() })
        }
    }
    let mut rec = RecEnv {
        inner: create_env(
            "arena",
            EnvConfig { resolution: [32, 32], fps: 15.0, max_steps: 4, continuous: Some(false) },
        )
        .unwrap(),
        taken: Vec::new(),
    };
    let seed_ep = OmniRlEpisode {
        num_frames: 2,
        frame_shape: [3, 32, 32],
        frames: vec![0.1; 2 * 3 * 32 * 32],
        actions_discrete: vec![0],
        actions_continuous: Vec::new(),
        rewards: Some(vec![0.0]),
        dones: vec![DoneFlag::Running],
    };
    let mut tr_g = OmniRlTrainer::from_episodes(
        wm,
        ac_a,
        rec.action_space(),
        OmniRlTrainConfig::sota()
            .with_iterations(1)
            .with_batch_size(4)
            .with_imagination_horizon(1)
            .with_sample(sample_1)
            .with_seed(2303),
        vec![seed_ep],
    )
    .unwrap();
    let pcfg_g = OmniPlannerConfig::new(
        PlannerConfig {
            kind: PlannerKind::Cem,
            horizon: 1,
            num_samples: 4,
            num_elites: 2,
            iterations: 1,
            seed: 77,
            ..Default::default()
        },
        vec![OmniPlanObjective::NeuralReward { weight: 1.0 }],
    )
    .with_policy_prior_fraction(1.0)
    .with_value_weight(0.0)
    .with_fast_future_prior(true)
    .with_fast_future_rl_features(true);
    let crep = tr_g.collect_env_episodes(&mut rec, 1, 4, true, Some(&pcfg_g)).unwrap();
    assert!(
        crep.episodes_collected == 1
            && !rec.taken.is_empty()
            && rec.taken.iter().all(|a| *a == Action::Discrete(5))
    );
    let (wm2, ac2) = tr_g.into_parts();
    let r0 = rec.reset(123);
    assert_eq!(
        OmniPlanner::new(wm2.clone_weights().unwrap(), sample_1, rec.action_space(), pcfg_g.clone())
            .unwrap()
            .with_actor_critic(ac2)
            .unwrap()
            .plan_from_context_frames(std::slice::from_ref(&r0.frame))
            .unwrap()
            .best_action,
        Action::Discrete(5)
    );
    assert_ne!(
        OmniPlanner::new(wm2, sample_1, rec.action_space(), pcfg_g)
            .unwrap()
            .plan_from_context_frames(&[r0.frame])
            .unwrap()
            .best_action,
        Action::Discrete(5)
    );

    // 4. F16 world model + F32 GeoSpatial Q-critic planner & select_action on GPU inside autocast.
    if let Some(dev) = gpu()
        && folo_core::backend::computes_f16(dev)
    {
        let mut fm = make_tiny_model(WorldActionConfig::Discrete { num_actions: 4 }, 2, 8, 2501);
        fm.to_device(dev).unwrap();
        fm.to_dtype(DType::F16).unwrap();
        fm.eval();
        let mut fac = OmniActorCritic::new(
            OmniActorCriticConfig::sota_for_model(fm.config())
                .with_hidden_dim(32)
                .with_num_layers(2)
                .with_num_critics(2),
            &mut Rng::seed(2502),
        )
        .unwrap();
        fac.to_device(dev).unwrap();
        fac.eval();
        let mut ro = OmniRolloutEngine::new(fm.clone_weights().unwrap(), sample_1, 19).unwrap();
        ro.reset_frames(&frames, Some(19)).unwrap();
        assert!(
            matches!(fac.select_action(&fm, ro.state(), &space4, true, &mut Rng::seed(2503)).unwrap(), Action::Discrete(i) if i < 4)
        );
        for fast_rl in [false, true] {
            for kind in [PlannerKind::Cem, PlannerKind::BeamSearch] {
                let pcfg = OmniPlannerConfig::new(
                    PlannerConfig {
                        kind,
                        horizon: 2,
                        num_samples: 4,
                        num_elites: 2,
                        iterations: 1,
                        beam_width: 2,
                        seed: 23,
                        ..Default::default()
                    },
                    vec![OmniPlanObjective::NeuralReward { weight: 1.0 }],
                )
                .with_policy_prior_fraction(0.5)
                .with_policy_prior_weight(0.15)
                .with_value_weight(1.0)
                .with_fast_future_prior(true)
                .with_fast_future_rl_features(fast_rl);
                let mut pl = OmniPlanner::new(fm.clone_weights().unwrap(), sample_1, space4.clone(), pcfg)
                    .unwrap()
                    .with_actor_critic(fac.clone_weights().unwrap())
                    .unwrap();
                assert!(
                    with_autocast(true, || pl.plan_from_state(ro.state()))
                        .unwrap()
                        .expected_return
                        .is_finite()
                );
            }
        }
    }

    // 5. Explicit override precedence in both directions (VH vs AC).
    let dm = make_tiny_model(WorldActionConfig::Discrete { num_actions: 3 }, 2, 0, 901);
    let dac = OmniActorCritic::new(
        OmniActorCriticConfig::for_model(dm.config())
            .with_hidden_dim(16)
            .with_num_layers(1)
            .with_num_critics(2)
            .with_twohot(SymlogTwoHot::new(21, 10.0).unwrap()),
        &mut Rng::seed(902),
    )
    .unwrap();
    {
        let _ng = no_grad();
        for nt in dac.critics.named_tensors() {
            if nt.name.ends_with(".out.bias") {
                let mut b = vec![0.0f32; nt.tensor.numel()];
                *b.last_mut().unwrap() = 4.0;
                nt.tensor.copy_from(&Tensor::from_vec(b, nt.tensor.dims()).unwrap()).unwrap();
            }
        }
    }
    dac.eval();
    let vh = WorldValueHead::new(
        WorldValueHeadConfig::new(3).with_channels(vec![8]).with_hidden_dim(16).with_groups(4),
        &mut Rng::seed(903),
    )
    .unwrap();
    vh.eval();
    let mut se = OmniRolloutEngine::new(dm.clone_weights().unwrap(), sample_1, 1).unwrap();
    se.reset_frames(&frames, Some(1)).unwrap();
    let st = se.fork_state();
    let sp3b = ActionSpace::Discrete { names: vec!["a0".into(), "a1".into(), "a2".into()] };
    let ecfg = OmniPlannerConfig::new(
        PlannerConfig::exhaustive(1).with_seed(7),
        vec![OmniPlanObjective::NeuralReward { weight: 1.0 }],
    );
    let mut p_vh = OmniPlanner::new(dm.clone_weights().unwrap(), sample_1, sp3b.clone(), ecfg.clone())
        .unwrap()
        .with_value_head(vh.clone_weights().unwrap())
        .unwrap();
    assert!(
        p_vh.plan_from_state_with_actor_critic(&st, &dac).unwrap().expected_return
            > p_vh.plan_from_state(&st).unwrap().expected_return + 0.5
    );
    let mut p_ac = OmniPlanner::new(dm, sample_1, sp3b, ecfg).unwrap().with_actor_critic(dac).unwrap();
    assert!(
        p_ac.plan_from_state(&st).unwrap().expected_return
            > p_ac.plan_from_state_with_value_head(&st, &vh).unwrap().expected_return + 0.5
    );
}

#[test]
fn sota_65bin_twohot_roundtrip_and_faster_critic_convergence() {
    let mcfg = tiny_arena_model_cfg(2, 0);
    let sota_cfg = OmniActorCriticConfig::sota_for_model(&mcfg).with_hidden_dim(32).with_num_layers(2);
    assert_eq!(
        (OmniActorCriticConfig::for_model(&mcfg).twohot.num_bins, sota_cfg.twohot.num_bins),
        (255, 65)
    );
    let space = ActionSpace::Discrete { names: (0..9).map(|i| format!("a{i}")).collect() };
    let bytes = write_omni_actor_critic_to_bytes(
        &OmniActorCritic::new(sota_cfg.clone(), &mut Rng::seed(2401)).unwrap(),
        &space,
        None,
    )
    .unwrap();
    let (reloaded, meta) = load_omni_actor_critic_from_bytes(bytes, Device::Cpu).unwrap();
    assert_eq!((meta.config.twohot.num_bins, reloaded.config().twohot), (65, sota_cfg.twohot));

    let mut rng = Rng::seed(2402);
    let feats = Tensor::randn([16, 16], 0.0, 0.8, &mut rng);
    let act_ids: Vec<u32> = (0..16u32).map(|i| i % 4).collect();
    let act_idx = Tensor::from_vec(act_ids.clone(), [16, 1]).unwrap();
    let target_vals: Vec<f32> = (0..16).map(|i| if i % 2 == 0 { 6.0f32 } else { -3.5 }).collect();
    let targets = Tensor::from_vec(target_vals.clone(), [16]).unwrap();

    let run = |bins: usize, tcfg: OmniRlTrainConfig| -> (f32, f32, f32) {
        let ac = OmniActorCritic::new(
            OmniActorCriticConfig {
                feature_dim: 16,
                action: WorldActionConfig::Discrete { num_actions: 4 },
                hidden_dim: 32,
                num_layers: 2,
                num_critics: 2,
                twohot: SymlogTwoHot::new(bins, 20.0).unwrap(),
                simnorm_groups: 8,
                use_q_critic: true,
                ..Default::default()
            },
            &mut Rng::seed(2403),
        )
        .unwrap();
        let mut opt = AdamW::new(StandardGroups::from_module(ac.active_critics_module()).into_groups(
            tcfg.critic_lr,
            0.9,
            1e-4,
        ))
        .unwrap();
        let mut acc = GradAccumulator::new(&ac.critic_parameters());
        let (mut first, mut last) = (0.0f32, 0.0f32);
        for s in 0..(60 * tcfg.ppo_epochs) {
            let qls = ac.forward_q_critic_logits(&feats).unwrap();
            let loss = ac
                .twohot_loss_from_logits(
                    &ac.gather_action_q_logits(&qls[0], &act_idx).unwrap(),
                    &targets,
                    None,
                )
                .unwrap()
                .add(
                    &ac.twohot_loss_from_logits(
                        &ac.gather_action_q_logits(&qls[1], &act_idx).unwrap(),
                        &targets,
                        None,
                    )
                    .unwrap(),
                )
                .unwrap()
                .mul_scalar(0.5)
                .unwrap();
            last = loss.item::<f32>().unwrap();
            if s == 0 {
                first = last;
            }
            acc.add(&loss.backward().unwrap()).unwrap();
            opt.step(&acc).unwrap();
            acc.zero();
        }
        let qp = {
            let _ng = no_grad();
            ac.predict_q_values(&feats).unwrap().to_vec::<f32>().unwrap()
        };
        let mae =
            (0..16).map(|i| (qp[i * 4 + act_ids[i] as usize] - target_vals[i]).abs()).sum::<f32>() / 16.0;
        (first, last, mae)
    };
    let (li, lf, lm) = run(255, OmniRlTrainConfig::default());
    let (si, sf, sm) = run(65, OmniRlTrainConfig::sota());
    assert!(si < li - 1.0 && sf < lf - 2.5 && sf < 2.2 && sm < lm * 0.5 && sm < 2.0);
}
