//! CPU + GPU integration tests wiring `OmniRlFeatureMode::GeoSpatial`, TD-MPC2 `SimNorm`,
//! and discrete `Q(s, a)` critics (`OmniActorCriticConfig::sota_for_model`) seamlessly into
//! `OmniPlanner` (`Cem`, `Mppi`, `BeamSearch` in-place + chunked, `Exhaustive`; both
//! `fast_future_rl_features = false` and `true`) and `OmniRlTrainer::collect_env_episodes`.

use folo_api::OmniPlanObjective;
use folo_core::rng::Rng;
use folo_core::{DType, Device, Tensor, no_grad, with_autocast};
use folo_data::Image;
use folo_data::world::{
    Action, ActionSpace, DoneFlag, EnvConfig, Environment, StepInfo, StepOut, create_env,
};
use folo_nn::Module;
use folo_nn::optim::{AdamW, GradAccumulator, Optimizer, StandardGroups};
use folo_world::{OdeSolver, PlannerConfig, PlannerKind, SampleConfig, SymlogTwoHot, WorldActionConfig};

use folo_omni::{
    BatchedOmniRolloutEngine, BatchedPriorMode, FoloOmniModel, OmniActorCritic, OmniActorCriticConfig,
    OmniModelConfig, OmniPlanner, OmniPlannerConfig, OmniRlEpisode, OmniRlFeatureMode, OmniRlTrainConfig,
    OmniRlTrainer, OmniRolloutEngine, load_omni_actor_critic_from_bytes, write_omni_actor_critic_to_bytes,
};

use super::{gpu, make_test_image, make_tiny_model, perturb_zero_inits, tiny_arena_model_cfg};

#[test]
fn geospatial_q_critic_planner_cem_mppi_beam_exhaustive_cpu_and_gpu() {
    let mut devices = vec![Device::Cpu];
    if let Some(dev) = gpu() {
        devices.push(dev);
    }
    let sample_cfg = SampleConfig {
        solver: OdeSolver::Euler,
        num_steps: 1,
        cfg_scale: 1.0,
        deterministic_init: true,
        ..SampleConfig::default()
    };
    let space = ActionSpace::Discrete { names: vec!["a0".into(), "a1".into(), "a2".into(), "a3".into()] };
    let frames = vec![make_test_image(32, 32, 3), make_test_image(32, 32, 9)];
    let objectives = vec![
        OmniPlanObjective::NeuralReward { weight: 1.0 },
        OmniPlanObjective::Approach {
            actor_class: "actor".into(),
            target_class: "target".into(),
            weight: 0.5,
        },
    ];

    for dev in devices {
        let mut model = make_tiny_model(WorldActionConfig::Discrete { num_actions: 4 }, 2, 8, 2101);
        model.to_device(dev).unwrap();
        model.eval();

        // Full SOTA policy: GeoSpatial + SimNorm + Q-Critic!
        let ac_cfg = OmniActorCriticConfig::sota_for_model(model.config())
            .with_hidden_dim(32)
            .with_num_layers(2)
            .with_num_critics(2);
        assert_eq!(ac_cfg.feature_mode, OmniRlFeatureMode::GeoSpatial);
        assert_eq!(ac_cfg.simnorm_groups, 8);
        assert!(ac_cfg.use_q_critic);

        let mut rng = Rng::seed(2102);
        let mut ac = OmniActorCritic::new(ac_cfg.clone(), &mut rng).unwrap();
        // Bias Q-critic output heads strongly positive so terminal V(s_H) = E_{pi}[Q(s_H, a)] is
        // non-zero and measurably changes terminal-bootstrapped returns!
        {
            let _ng = no_grad();
            let bins = ac.config().twohot.num_bins;
            for nt in ac.active_critics_module().named_tensors() {
                if nt.name.ends_with(".out.bias") {
                    let mut b = vec![0.0f32; nt.tensor.numel()];
                    for chunk in b.chunks_mut(bins) {
                        *chunk.last_mut().unwrap() = 5.0;
                    }
                    nt.tensor.copy_from(&Tensor::from_vec(b, nt.tensor.dims()).unwrap()).unwrap();
                }
            }
        }
        ac.to_device(dev).unwrap();
        ac.eval();

        // 1. CEM, MPPI, and in-place BeamSearch with BOTH `fast_future_rl_features = false` & `true`.
        for fast_rl in [false, true] {
            for (kind, pcfg) in [
                (
                    "cem",
                    OmniPlannerConfig::new(
                        PlannerConfig {
                            kind: PlannerKind::Cem,
                            horizon: 2,
                            num_samples: 6,
                            num_elites: 2,
                            iterations: 2,
                            seed: 17,
                            ..PlannerConfig::default()
                        },
                        objectives.clone(),
                    )
                    .with_policy_prior_fraction(0.5)
                    .with_value_weight(1.0)
                    .with_fast_future_prior(fast_rl)
                    .with_fast_future_rl_features(fast_rl),
                ),
                (
                    "mppi",
                    OmniPlannerConfig::new(
                        PlannerConfig {
                            kind: PlannerKind::Mppi,
                            horizon: 2,
                            num_samples: 6,
                            iterations: 2,
                            seed: 19,
                            ..PlannerConfig::default()
                        },
                        objectives.clone(),
                    )
                    .with_policy_prior_fraction(0.5)
                    .with_value_weight(1.0)
                    .with_fast_future_prior(fast_rl)
                    .with_fast_future_rl_features(fast_rl),
                ),
                (
                    "beam_inplace",
                    OmniPlannerConfig::new(
                        PlannerConfig {
                            kind: PlannerKind::BeamSearch,
                            horizon: 2,
                            beam_width: 2,
                            seed: 23,
                            ..PlannerConfig::default()
                        },
                        objectives.clone(),
                    )
                    .with_policy_prior_weight(0.3)
                    .with_value_weight(1.0)
                    .with_fast_future_prior(fast_rl)
                    .with_fast_future_rl_features(fast_rl),
                ),
            ] {
                let mut planner =
                    OmniPlanner::new(model.clone_weights().unwrap(), sample_cfg, space.clone(), pcfg)
                        .unwrap()
                        .with_actor_critic(ac.clone_weights().unwrap())
                        .unwrap();
                let res = planner.plan_from_context_frames_with_actions(&frames, &[]).unwrap();
                assert!(
                    matches!(res.best_action, Action::Discrete(i) if i < 4),
                    "{kind} (dev={dev:?}, fast_rl={fast_rl}): invalid action {:?}",
                    res.best_action
                );
                assert!(
                    res.expected_return.is_finite(),
                    "{kind} (dev={dev:?}, fast_rl={fast_rl}): non-finite return {}",
                    res.expected_return
                );
                assert!(res.imagined_steps > 0);
            }

            // 2. Chunked BeamSearch (batch_size=2 < beam_width*k = 2*4 = 8) on GeoSpatial + Q-critic.
            let chunked_cfg = OmniPlannerConfig::new(
                PlannerConfig {
                    kind: PlannerKind::BeamSearch,
                    horizon: 2,
                    beam_width: 2,
                    seed: 29,
                    ..PlannerConfig::default()
                },
                vec![OmniPlanObjective::NeuralReward { weight: 1.0 }],
            )
            .with_policy_prior_weight(0.25)
            .with_value_weight(1.0)
            .with_fast_future_prior(fast_rl)
            .with_fast_future_rl_features(fast_rl);
            let chunked_eng =
                BatchedOmniRolloutEngine::new(model.clone_weights().unwrap(), sample_cfg, 2, 37).unwrap();
            let mut chunked = OmniPlanner::from_engine(chunked_eng, space.clone(), chunked_cfg)
                .unwrap()
                .with_actor_critic(ac.clone_weights().unwrap())
                .unwrap();
            let res_chunked = chunked.plan_from_context_frames_with_actions(&frames, &[]).unwrap();
            assert!(matches!(res_chunked.best_action, Action::Discrete(i) if i < 4));
            assert!(res_chunked.expected_return.is_finite());
        }

        // 3. Exhaustive non-vacuity: biased Q-critic terminal bootstrap (`value_weight = 1.0`)
        //    must measurably raise `expected_return` vs `value_weight = 0.0`!
        let exh_base = OmniPlannerConfig::new(
            PlannerConfig { kind: PlannerKind::Exhaustive, horizon: 1, seed: 41, ..PlannerConfig::default() },
            vec![OmniPlanObjective::NeuralReward { weight: 1.0 }],
        );
        let mut p_no_val = OmniPlanner::new(
            model.clone_weights().unwrap(),
            sample_cfg,
            space.clone(),
            exh_base.clone().with_value_weight(0.0),
        )
        .unwrap()
        .with_actor_critic(ac.clone_weights().unwrap())
        .unwrap();
        let mut p_with_val = OmniPlanner::new(
            model.clone_weights().unwrap(),
            sample_cfg,
            space.clone(),
            exh_base.with_value_weight(1.0).with_fast_future_rl_features(true),
        )
        .unwrap()
        .with_actor_critic(ac.clone_weights().unwrap())
        .unwrap();
        let r0 = p_no_val.plan_from_context_frames_with_actions(&frames, &[]).unwrap();
        let r1 = p_with_val.plan_from_context_frames_with_actions(&frames, &[]).unwrap();
        assert!(
            r1.expected_return > r0.expected_return + 1.0,
            "Q-critic terminal bootstrap must lift Exhaustive return (dev={dev:?}): with_val={}, no_val={}",
            r1.expected_return,
            r0.expected_return
        );

        // 4. Mismatched GeoSpatial feature_dim is still cleanly rejected by validate_actor_critic!
        let bad_cfg = ac_cfg.clone().with_feature_dim(ac_cfg.feature_dim + 4);
        let mut bad_ac = OmniActorCritic::new(bad_cfg, &mut Rng::seed(2199)).unwrap();
        bad_ac.to_device(dev).unwrap();
        let bad_planner = OmniPlanner::new(
            model.clone_weights().unwrap(),
            sample_cfg,
            space.clone(),
            OmniPlannerConfig::new(
                PlannerConfig { kind: PlannerKind::Exhaustive, horizon: 1, ..PlannerConfig::default() },
                vec![OmniPlanObjective::NeuralReward { weight: 1.0 }],
            ),
        )
        .unwrap()
        .with_actor_critic(bad_ac);
        assert!(bad_planner.is_err());

        // Sanity: BatchedPriorMode re-exported at crate root works cleanly.
        let eng = BatchedOmniRolloutEngine::new(model, sample_cfg, 2, 1)
            .unwrap()
            .with_prior_mode(BatchedPriorMode::FuturePyramidReuse);
        assert_eq!(eng.prior_mode(), BatchedPriorMode::FuturePyramidReuse);
    }
}

#[test]
fn geospatial_continuous_planner_and_dyna_collect_uses_policy_guidance() {
    let sample_cfg = SampleConfig {
        solver: OdeSolver::Euler,
        num_steps: 1,
        cfg_scale: 1.0,
        deterministic_init: true,
        ..SampleConfig::default()
    };

    // Part A: Continuous GeoSpatial + SimNorm + V-critic across CEM, MPPI, and BeamSearch (in-place + chunked).
    let cont_space = ActionSpace::Continuous {
        dim: 2,
        low: vec![-1.0, -1.0],
        high: vec![1.0, 1.0],
        names: vec!["vx".into(), "vy".into()],
    };
    let cont_model = make_tiny_model(WorldActionConfig::Continuous { dim: 2 }, 2, 4, 2201);
    let cont_ac_cfg = OmniActorCriticConfig::sota_for_model(cont_model.config())
        .with_hidden_dim(32)
        .with_num_layers(2)
        .with_num_critics(2)
        .with_twohot(SymlogTwoHot::new(21, 10.0).unwrap());
    assert!(!cont_ac_cfg.use_q_critic);
    assert_eq!(cont_ac_cfg.feature_mode, OmniRlFeatureMode::GeoSpatial);
    let cont_ac = OmniActorCritic::new(cont_ac_cfg, &mut Rng::seed(2202)).unwrap();
    let frames = vec![make_test_image(32, 32, 5), make_test_image(32, 32, 11)];

    for (kind, batch) in [
        (PlannerKind::Cem, 6),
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
                seed: 51,
                ..PlannerConfig::default()
            },
            vec![OmniPlanObjective::NeuralReward { weight: 1.0 }],
        )
        .with_policy_prior_fraction(0.5)
        .with_policy_prior_weight(0.2)
        .with_value_weight(1.0)
        .with_fast_future_prior(true)
        .with_fast_future_rl_features(true);
        let eng = BatchedOmniRolloutEngine::new(cont_model.clone_weights().unwrap(), sample_cfg, batch, 53)
            .unwrap();
        let mut planner = OmniPlanner::from_engine(eng, cont_space.clone(), pcfg)
            .unwrap()
            .with_actor_critic(cont_ac.clone_weights().unwrap())
            .unwrap();
        let res = planner.plan_from_context_frames_with_actions(&frames, &[]).unwrap();
        assert!(matches!(res.best_action, Action::Continuous(ref v) if v.len() == 2));
        assert!(res.expected_return.is_finite());
    }

    // Part B: Verify `OmniRlTrainer::collect_env_episodes` actually attaches `GeoSpatial` policy
    // guidance to `OmniPlanner` (does NOT silently drop `ac_opt = None`!).
    // Setup: zero neural reward head so all actions tie at 0.0 under pure MPC, while Actor logits
    // strongly favor Action 5 + `policy_prior_fraction = 1.0` -> Policy-Guided CEM MUST pick Action 5!
    let mcfg: OmniModelConfig = tiny_arena_model_cfg(1, 0);
    let mut rng = Rng::seed(2301);
    let wm = FoloOmniModel::new(mcfg.clone(), &mut rng).unwrap();
    perturb_zero_inits(&wm, &mut rng);
    {
        let _ng = no_grad();
        let params: std::collections::HashMap<String, Tensor> = wm.named_parameters().into_iter().collect();
        for zero_name in [
            "dynamics.reward_done_head.reward_out.weight",
            "dynamics.reward_done_head.reward_out.bias",
            "dynamics.reward_done_head.done_out.weight",
            "dynamics.reward_done_head.done_out.bias",
        ] {
            if let Some(t) = params.get(zero_name) {
                t.copy_from(&Tensor::zeros(t.dims())).unwrap();
            }
        }
    }

    let ac_cfg = OmniActorCriticConfig::sota_for_model(&mcfg)
        .with_hidden_dim(32)
        .with_num_layers(1)
        .with_num_critics(2);
    let ac = OmniActorCritic::new(ac_cfg, &mut Rng::seed(2302)).unwrap();
    // Drive actor logits overwhelmingly to Action::Discrete(5) (`unimix = 0.01`, greedy = 5).
    {
        let _ng = no_grad();
        for (name, p) in ac.actor.named_parameters() {
            if name == "out.weight" {
                p.copy_from(&Tensor::zeros(p.dims())).unwrap();
            } else if name == "out.bias" {
                let mut b = vec![-6.0f32; 9];
                b[5] = 12.0;
                p.copy_from(&Tensor::from_vec(b, p.dims()).unwrap()).unwrap();
            }
        }
    }

    struct RecordingEnv {
        inner: Box<dyn Environment>,
        taken: Vec<Action>,
    }
    impl Environment for RecordingEnv {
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
        fn step(&mut self, action: &Action) -> StepOut {
            self.taken.push(action.clone());
            self.inner.step(action)
        }
        fn render(&self) -> Image {
            self.inner.render()
        }
        fn state_info(&self) -> StepInfo {
            self.inner.state_info()
        }
        fn clone_box(&self) -> Box<dyn Environment> {
            Box::new(RecordingEnv { inner: self.inner.clone_box(), taken: self.taken.clone() })
        }
    }

    let mut env = RecordingEnv {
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
        frames: vec![0.1f32; 2 * 3 * 32 * 32],
        actions_discrete: vec![0],
        actions_continuous: Vec::new(),
        rewards: Some(vec![0.0]),
        dones: vec![DoneFlag::Running],
    };
    let train_cfg = OmniRlTrainConfig::sota()
        .with_iterations(1)
        .with_batch_size(4)
        .with_imagination_horizon(1)
        .with_sample(sample_cfg)
        .with_seed(2303);
    let mut trainer =
        OmniRlTrainer::from_episodes(wm, ac, env.action_space(), train_cfg, vec![seed_ep]).unwrap();

    // `policy_prior_fraction = 1.0`, `iterations = 1`: all candidate branches come from the
    // GeoSpatial Actor (starting with greedy Action 5). If `ac_opt` were ever dropped to `None`,
    // random CEM samples over 9 discrete actions with tied 0.0 returns would NOT select Action 5
    // on every step.
    let pcfg = OmniPlannerConfig::new(
        PlannerConfig {
            kind: PlannerKind::Cem,
            horizon: 1,
            num_samples: 4,
            num_elites: 2,
            iterations: 1,
            seed: 77,
            ..PlannerConfig::default()
        },
        vec![OmniPlanObjective::NeuralReward { weight: 1.0 }],
    )
    .with_policy_prior_fraction(1.0)
    .with_value_weight(0.0)
    .with_fast_future_prior(true)
    .with_fast_future_rl_features(true);

    let report = trainer.collect_env_episodes(&mut env, 1, 4, true, Some(&pcfg)).unwrap();
    assert_eq!(report.episodes_collected, 1);
    assert!(report.transitions_collected >= 1);
    assert_eq!(trainer.num_episodes(), 2);
    assert!(!env.taken.is_empty());
    assert!(
        env.taken.iter().all(|a| *a == Action::Discrete(5)),
        "collect_env_episodes must keep GeoSpatial policy guidance attached (expected all Action 5, got {:?})",
        env.taken
    );

    // Non-vacuity check: verify `OmniPlanner` with `GeoSpatial` policy selects Action 5 on step 0,
    // whereas pure MPC (no policy) with the same seed picks a different exploratory action.
    let (wm2, ac2) = trainer.into_parts();
    let r = env.reset(123);
    let mut p_guided =
        OmniPlanner::new(wm2.clone_weights().unwrap(), sample_cfg, env.action_space(), pcfg.clone())
            .unwrap()
            .with_actor_critic(ac2)
            .unwrap();
    let guided = p_guided.plan_from_context_frames_with_actions(std::slice::from_ref(&r.frame), &[]).unwrap();
    assert_eq!(
        guided.best_action,
        Action::Discrete(5),
        "GeoSpatial Policy-Guided CEM must follow strong Actor preference to Action 5"
    );
    let mut p_pure = OmniPlanner::new(wm2, sample_cfg, env.action_space(), pcfg).unwrap();
    let pure = p_pure.plan_from_context_frames_with_actions(&[r.frame], &[]).unwrap();
    assert_ne!(
        pure.best_action,
        Action::Discrete(5),
        "pure MPC without policy guidance should differ from biased GeoSpatial Actor"
    );
}

#[test]
fn sota_65bin_twohot_roundtrip_and_faster_critic_convergence() {
    let mcfg = tiny_arena_model_cfg(2, 0);
    let legacy_cfg = OmniActorCriticConfig::for_model(&mcfg);
    let sota_cfg = OmniActorCriticConfig::sota_for_model(&mcfg).with_hidden_dim(32).with_num_layers(2);
    assert_eq!(legacy_cfg.twohot.num_bins, 255, "legacy for_model must stay at 255 bins");
    assert_eq!(sota_cfg.twohot.num_bins, 65, "sota_for_model must use 65 bins");
    assert_eq!(sota_cfg.twohot.max_symlog, 20.0);

    // 1. Verify `.folo` byte round-trip preserves 65-bin SOTA twohot codec & v2 fields cleanly.
    let space = ActionSpace::Discrete { names: (0..9).map(|i| format!("a{i}")).collect() };
    let ac_sota = OmniActorCritic::new(sota_cfg.clone(), &mut Rng::seed(2401)).unwrap();
    let bytes = write_omni_actor_critic_to_bytes(&ac_sota, &space, None).unwrap();
    let (reloaded, meta) = load_omni_actor_critic_from_bytes(bytes, Device::Cpu).unwrap();
    assert_eq!(meta.config.twohot.num_bins, 65);
    assert_eq!(reloaded.config().twohot, sota_cfg.twohot);
    assert_eq!(reloaded.config().feature_mode, OmniRlFeatureMode::GeoSpatial);
    assert!(reloaded.config().use_q_critic);

    // 2. Compare 60 RL iterations: SOTA (65-bin + `OmniRlTrainConfig::sota()` critic_lr & ppo_epochs)
    //    vs legacy (255-bin + `OmniRlTrainConfig::default()` critic_lr & ppo_epochs) on the same task,
    //    verifying BOTH two-hot CE loss AND decoded Q-value MAE drop dramatically faster!
    let mut rng = Rng::seed(2402);
    let feats = Tensor::randn([16, 16], 0.0, 0.8, &mut rng);
    let act_ids: Vec<u32> = (0..16u32).map(|i| i % 4).collect();
    let act_idx = Tensor::from_vec(act_ids.clone(), [16, 1]).unwrap();
    let target_vals: Vec<f32> = (0..16).map(|i| if i % 2 == 0 { 6.0f32 } else { -3.5f32 }).collect();
    let targets = Tensor::from_vec(target_vals.clone(), [16]).unwrap();

    let run_critic_warmup = |num_bins: usize, tcfg: OmniRlTrainConfig| -> (f32, f32, f32) {
        let cfg = OmniActorCriticConfig {
            feature_dim: 16,
            action: WorldActionConfig::Discrete { num_actions: 4 },
            hidden_dim: 32,
            num_layers: 2,
            num_critics: 2,
            twohot: SymlogTwoHot::new(num_bins, 20.0).unwrap(),
            simnorm_groups: 8,
            use_q_critic: true,
            ..OmniActorCriticConfig::default()
        };
        let ac = OmniActorCritic::new(cfg, &mut Rng::seed(2403)).unwrap();
        let mut opt = AdamW::new(StandardGroups::from_module(ac.active_critics_module()).into_groups(
            tcfg.critic_lr,
            0.9,
            1e-4,
        ))
        .unwrap();
        let mut acc = GradAccumulator::new(&ac.critic_parameters());
        let mut first_loss = 0.0f32;
        let mut last_loss = 0.0f32;
        let total_steps = 60 * tcfg.ppo_epochs;
        for step in 0..total_steps {
            let qls = ac.forward_q_critic_logits(&feats).unwrap();
            let g0 = ac.gather_action_q_logits(&qls[0], &act_idx).unwrap();
            let g1 = ac.gather_action_q_logits(&qls[1], &act_idx).unwrap();
            let loss = ac
                .twohot_loss_from_logits(&g0, &targets, None)
                .unwrap()
                .add(&ac.twohot_loss_from_logits(&g1, &targets, None).unwrap())
                .unwrap()
                .mul_scalar(0.5)
                .unwrap();
            let lv = loss.item::<f32>().unwrap();
            if step == 0 {
                first_loss = lv;
            }
            last_loss = lv;
            acc.add(&loss.backward().unwrap()).unwrap();
            opt.step(&acc).unwrap();
            acc.zero();
        }
        let q_pred = {
            let _ng = no_grad();
            ac.predict_q_values(&feats).unwrap().to_vec::<f32>().unwrap()
        };
        let mae =
            (0..16).map(|i| (q_pred[i * 4 + act_ids[i] as usize] - target_vals[i]).abs()).sum::<f32>() / 16.0;
        (first_loss, last_loss, mae)
    };

    let (leg_init, leg_final, leg_mae) = run_critic_warmup(255, OmniRlTrainConfig::default());
    let (sota_init, sota_final, sota_mae) = run_critic_warmup(65, OmniRlTrainConfig::sota());

    assert!(
        sota_init < leg_init - 1.0,
        "65-bin initial CE ({sota_init:.3}) must start well below 255-bin ({leg_init:.3})"
    );
    assert!(
        sota_final < leg_final - 2.5 && sota_final < 2.2,
        "65-bin + sota() must drop critic CE much faster over 60 iters: sota={sota_final:.3} vs legacy={leg_final:.3}"
    );
    assert!(
        sota_mae < leg_mae * 0.5 && sota_mae < 2.0,
        "65-bin + sota() must achieve much lower Q-value MAE over 60 iters: sota_mae={sota_mae:.3} vs legacy_mae={leg_mae:.3}"
    );
}

#[test]
fn f16_world_model_with_f32_geospatial_q_critic_planner_and_select_action_gpu() {
    let Some(dev) = gpu() else {
        return;
    };
    if !folo_core::backend::computes_f16(dev) {
        eprintln!("note: skipping F16 world model + F32 GeoSpatial Q-critic test, GPU lacks shader_f16");
        return;
    }

    let mut model = make_tiny_model(WorldActionConfig::Discrete { num_actions: 4 }, 2, 8, 2501);
    model.to_device(dev).unwrap();
    model.to_dtype(DType::F16).unwrap();
    model.eval();

    let space = ActionSpace::Discrete { names: vec!["a0".into(), "a1".into(), "a2".into(), "a3".into()] };
    let ac_cfg = OmniActorCriticConfig::sota_for_model(model.config())
        .with_hidden_dim(32)
        .with_num_layers(2)
        .with_num_critics(2);
    let mut ac = OmniActorCritic::new(ac_cfg, &mut Rng::seed(2502)).unwrap();
    ac.to_device(dev).unwrap();
    ac.eval();

    let sample_cfg = SampleConfig {
        solver: OdeSolver::Euler,
        num_steps: 1,
        cfg_scale: 1.0,
        deterministic_init: true,
        ..SampleConfig::default()
    };
    let frames = vec![make_test_image(32, 32, 5), make_test_image(32, 32, 11)];

    // 1. Direct F32 GeoSpatial + Q-critic policy selection over an F16 world model state.
    let mut rollout = OmniRolloutEngine::new(model.clone_weights().unwrap(), sample_cfg, 19).unwrap();
    assert_eq!(rollout.dtype(), DType::F16);
    rollout.reset_frames(&frames, Some(19)).unwrap();
    let act = ac.select_action(&model, rollout.state(), &space, true, &mut Rng::seed(2503)).unwrap();
    assert!(matches!(act, Action::Discrete(i) if i < 4));

    // 2. Mixed-dtype Policy-Guided OmniPlanner (F16 world model + F32 GeoSpatial Q-critic),
    //    exercising both CEM and BeamSearch with `fast_future_rl_features` on/off and inside
    //    `with_autocast(true, ...)` to confirm strict F32 Actor/Critic stability.
    let objectives = vec![OmniPlanObjective::NeuralReward { weight: 1.0 }];
    for fast_rl in [false, true] {
        for (label, pcfg) in [
            (
                "cem",
                OmniPlannerConfig::new(
                    PlannerConfig {
                        kind: PlannerKind::Cem,
                        horizon: 2,
                        num_samples: 4,
                        num_elites: 2,
                        iterations: 1,
                        seed: 23,
                        ..PlannerConfig::default()
                    },
                    objectives.clone(),
                )
                .with_policy_prior_fraction(0.5)
                .with_value_weight(1.0)
                .with_fast_future_prior(true)
                .with_fast_future_rl_features(fast_rl),
            ),
            (
                "beam",
                OmniPlannerConfig::new(
                    PlannerConfig {
                        kind: PlannerKind::BeamSearch,
                        horizon: 2,
                        beam_width: 2,
                        seed: 29,
                        ..PlannerConfig::default()
                    },
                    objectives.clone(),
                )
                .with_policy_prior_weight(0.15)
                .with_value_weight(1.0)
                .with_fast_future_prior(true)
                .with_fast_future_rl_features(fast_rl),
            ),
        ] {
            let mut planner =
                OmniPlanner::new(model.clone_weights().unwrap(), sample_cfg, space.clone(), pcfg)
                    .unwrap()
                    .with_actor_critic(ac.clone_weights().unwrap())
                    .unwrap();
            assert_eq!(planner.engine().dtype(), DType::F16);
            let res = with_autocast(true, || planner.plan_from_state(rollout.state())).unwrap();
            assert!(
                res.expected_return.is_finite(),
                "{label} (fast_rl={fast_rl}) expected_return not finite: {}",
                res.expected_return
            );
            assert!(matches!(res.best_action, Action::Discrete(i) if i < 4));
        }
    }
}
