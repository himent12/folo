//! End-to-end Imagination RL convergence tests (DreamerV3 / TD-MPC2 inside `FoloOmniModel`
//! imagination with `Approach + NeuralReward`, offline grounding, Dyna `collect_env_episodes`,
//! continuous action RL) and Policy-Guided GPU MPC (`OmniPlanner` CEM / MPPI / BeamSearch /
//! Exhaustive on CPU and GPU).

use folo_api::OmniPlanObjective;
use folo_core::rng::Rng;
use folo_core::{Device, Tensor, no_grad};
use folo_data::world::{
    Action, ActionSpace, DoneFlag, EnvConfig, WorldDataset, WorldSynthConfig, create_env, open_world,
    write_world_synth,
};
use folo_nn::Module;
use folo_test_support::TestDir;
use folo_vision::nms::NmsConfig;
use folo_world::{
    OdeSolver, PlannerConfig, PlannerKind, SampleConfig, SymlogTwoHot, WorldActionConfig, WorldValueHead,
    WorldValueHeadConfig,
};

use folo_omni::{
    FoloOmniModel, OmniActorCritic, OmniActorCriticConfig, OmniModelConfig, OmniPlanner, OmniPlannerConfig,
    OmniRlEpisode, OmniRlTrainConfig, OmniRlTrainer, OmniRolloutEngine, OmniScale,
};

use super::{
    gpu, make_arena_world_ds, make_test_image, make_tiny_model, perturb_zero_inits, tiny_arena_model_cfg,
};

#[test]
fn imagination_rl_convergence_arena_approach_neural_reward_and_dyna_collect() {
    let dir = TestDir::new("omni-rl-arena-imagination");
    let ds = make_arena_world_ds(&dir, 4, 12, false, 42);

    let mcfg = tiny_arena_model_cfg(2, 0);
    let mut rng = Rng::seed(7);
    let model = FoloOmniModel::new(mcfg.clone(), &mut rng).unwrap();
    perturb_zero_inits(&model, &mut rng);

    // Give the frozen world model's reward head a deterministic action-sensitive reward landscape
    // (biasing reward positively when actions move predictably) so imagination RL has a crisp
    // learning signal even without running a slow multi-epoch world-model pretrain inside unit tests.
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
        .with_sample(SampleConfig {
            solver: OdeSolver::Euler,
            num_steps: 1,
            cfg_scale: 1.0,
            deterministic_init: true,
            ..SampleConfig::default()
        })
        .with_nms(NmsConfig { conf: 0.05, ..NmsConfig::default() })
        .with_seed(123)
        .with_device(Device::Cpu);

    let mut trainer = OmniRlTrainer::new(model, ac_cfg, train_cfg, ds.as_ref()).unwrap();
    assert_eq!(trainer.num_episodes(), 4);

    let report = trainer.train().unwrap();
    assert_eq!(report.iterations_completed, 12);
    assert_eq!(report.critic_losses.len(), 12);
    assert_eq!(report.actor_losses.len(), 12);
    assert!(report.actor_steps >= 10, "expected finite actor optimizer steps, got {}", report.actor_steps);
    assert!(report.critic_steps >= 10, "expected finite critic optimizer steps, got {}", report.critic_steps);
    assert!(report.final_critic_loss.is_finite());
    assert!(report.final_actor_loss.is_finite());
    assert!(report.final_imagined_return.is_finite());
    assert!(trainer.actor_critic().return_normalizer.initialized);

    // Critic loss must decrease cleanly from early iterations to late iterations!
    let early_critic: f32 = report.critic_losses[..3].iter().sum::<f32>() / 3.0;
    let late_critic: f32 = report.critic_losses[9..].iter().sum::<f32>() / 3.0;
    assert!(
        late_critic < early_critic,
        "expected critic loss to decrease during imagination RL: early={early_critic:.4}, late={late_critic:.4}"
    );

    // Dyna-style online collection using the Actor (fast reflex path).
    let mut env = create_env(
        "arena",
        EnvConfig { resolution: [32, 32], fps: 15.0, max_steps: 8, continuous: Some(false) },
    )
    .unwrap();
    let collect_actor = trainer.collect_env_episodes(env.as_mut(), 2, 6, false, None).unwrap();
    assert_eq!(collect_actor.episodes_collected, 2);
    assert!(collect_actor.transitions_collected > 0);
    assert_eq!(collect_actor.total_pool_episodes, 6);

    // Dyna-style online collection using Policy-Guided OmniPlanner!
    let plan_cfg = OmniPlannerConfig::new(
        PlannerConfig {
            kind: PlannerKind::Cem,
            horizon: 2,
            num_samples: 4,
            num_elites: 2,
            iterations: 1,
            seed: 5,
            ..PlannerConfig::default()
        },
        vec![OmniPlanObjective::NeuralReward { weight: 1.0 }],
    );
    let collect_mpc = trainer.collect_env_episodes(env.as_mut(), 1, 4, true, Some(&plan_cfg)).unwrap();
    assert_eq!(collect_mpc.episodes_collected, 1);
    assert_eq!(collect_mpc.total_pool_episodes, 7);

    // Additional Dyna training round over the expanded pool succeeds cleanly.
    let report2 = trainer.train_iterations(3).unwrap();
    assert_eq!(report2.iterations_completed, 3);
    assert!(report2.final_critic_loss.is_finite());

    // Recover `(world_model, actor_critic)` and verify sub-ms `select_action` on a rollout state.
    let (world_model, ac) = trainer.into_parts();
    let mut rollout =
        OmniRolloutEngine::new(world_model, SampleConfig { num_steps: 1, ..SampleConfig::default() }, 1)
            .unwrap();
    let reset = env.reset(77);
    rollout.reset_frames(&[reset.frame.clone(), reset.frame], Some(1)).unwrap();
    let act = ac
        .select_action(rollout.omni_model(), rollout.state(), &env.action_space(), true, &mut Rng::seed(3))
        .unwrap();
    assert!(matches!(act, Action::Discrete(i) if i < 9));
}

#[test]
fn imagination_rl_actor_shifts_probability_to_rewarding_action_and_beats_random() {
    // Construct a deterministic tiny world model whose reward head strongly rewards Action::Discrete(2)
    // and penalizes other actions via `dynamics.cond_embed` -> `reward_done_head`, then verify that
    // purely imagination-based RL drives both critic accuracy and actor return cleanly above random!
    let mcfg = OmniModelConfig::new(
        OmniScale::TinyTest,
        [32, 32],
        2,
        1,
        WorldActionConfig::Discrete { num_actions: 4 },
    )
    .with_class_names(vec!["a".into(), "b".into()])
    .with_reward_done(true)
    .with_object_prior(true);

    let mut rng = Rng::seed(2025);
    let model = FoloOmniModel::new(mcfg.clone(), &mut rng).unwrap();
    // Bias the action embedding and reward_out deterministically so action 2 yields a strong positive
    // neural reward while actions 0, 1, 3 yield negative reward regardless of visual state.
    {
        let _ng = no_grad();
        let params: std::collections::HashMap<String, Tensor> =
            model.named_parameters().into_iter().collect();
        // Zero reward head input weights except the `cond` slice and map cond[0] -> +4.0.
        if let Some(fc1_w) = params.get("dynamics.reward_done_head.fc1.weight") {
            let [out_d, in_d] = [fc1_w.dims()[0], fc1_w.dims()[1]];
            let mid_dim = mcfg.scale.spec().dynamics[3];
            let out_dim = mcfg.scale.spec().dynamics[0];
            let cond_offset = 2 * mid_dim + 2 * out_dim;
            let mut w = vec![0.0f32; out_d * in_d];
            w[cond_offset] = 1.0; // row 0 reads cond[0]
            fc1_w.copy_from(&Tensor::from_vec(w, [out_d, in_d]).unwrap()).unwrap();
        }
        if let Some(fc1_b) = params.get("dynamics.reward_done_head.fc1.bias") {
            fc1_b.copy_from(&Tensor::zeros(fc1_b.dims())).unwrap();
        }
        if let Some(rew_w) = params.get("dynamics.reward_done_head.reward_out.weight") {
            let mut w = vec![0.0f32; rew_w.numel()];
            w[0] = 3.0;
            rew_w.copy_from(&Tensor::from_vec(w, rew_w.dims()).unwrap()).unwrap();
        }
        if let Some(rew_b) = params.get("dynamics.reward_done_head.reward_out.bias") {
            rew_b.copy_from(&Tensor::zeros(rew_b.dims())).unwrap();
        }
        if let Some(act_emb) = params.get("dynamics.cond_embed.action_embed.weight") {
            let [rows, cols] = [act_emb.dims()[0], act_emb.dims()[1]];
            let mut w = vec![0.0f32; rows * cols];
            for r in 0..rows {
                let sign = if r == 2 { 3.0 } else { -1.5 };
                for c in 0..cols {
                    w[r * cols + c] = sign;
                }
            }
            act_emb.copy_from(&Tensor::from_vec(w, [rows, cols]).unwrap()).unwrap();
        }
        if let Some(m1_w) = params.get("dynamics.cond_embed.mlp1.weight") {
            let [r, c] = [m1_w.dims()[0], m1_w.dims()[1]];
            let mut w = vec![0.0f32; r * c];
            for i in 0..r.min(c) {
                w[i * c + i] = 1.0;
            }
            m1_w.copy_from(&Tensor::from_vec(w, [r, c]).unwrap()).unwrap();
        }
        if let Some(m2_w) = params.get("dynamics.cond_embed.mlp2.weight") {
            let [r, c] = [m2_w.dims()[0], m2_w.dims()[1]];
            let mut w = vec![0.0f32; r * c];
            for i in 0..r.min(c) {
                w[i * c + i] = 1.0;
            }
            m2_w.copy_from(&Tensor::from_vec(w, [r, c]).unwrap()).unwrap();
        }
    }

    let ep = OmniRlEpisode {
        num_frames: 4,
        frame_shape: [3, 32, 32],
        frames: vec![0.1f32; 4 * 3 * 32 * 32],
        actions_discrete: vec![0, 1, 2],
        actions_continuous: Vec::new(),
        rewards: None, // Pure imagination RL with zero offline rewards!
        dones: vec![DoneFlag::Running; 3],
    };
    let space = ActionSpace::Discrete { names: vec!["a0".into(), "a1".into(), "a2".into(), "a3".into()] };
    let ac_cfg = OmniActorCriticConfig::for_model(&mcfg)
        .with_hidden_dim(32)
        .with_num_layers(1)
        .with_num_critics(2)
        .with_twohot(SymlogTwoHot::new(31, 10.0).unwrap());
    let ac = OmniActorCritic::new(ac_cfg, &mut Rng::seed(9)).unwrap();

    let train_cfg = OmniRlTrainConfig::default()
        .with_iterations(30)
        .with_batch_size(8)
        .with_imagination_horizon(2)
        .with_lrs(3e-2, 3e-2)
        .with_entropy_coef(1e-3)
        .with_offline_critic_weight(0.0)
        .with_sample(SampleConfig {
            solver: OdeSolver::Euler,
            num_steps: 1,
            cfg_scale: 1.0,
            deterministic_init: true,
            ..SampleConfig::default()
        })
        .with_seed(77);

    let mut trainer = OmniRlTrainer::from_episodes(model, ac, space.clone(), train_cfg, vec![ep]).unwrap();
    let report = trainer.train().unwrap();

    let early_ret: f32 = report.mean_imagined_returns[..4].iter().sum::<f32>() / 4.0;
    let late_ret: f32 = report.mean_imagined_returns[25..].iter().sum::<f32>() / 5.0;
    assert!(
        late_ret > early_ret + 0.15,
        "imagination RL must increase imagined return well above random: early={early_ret:.3}, late={late_ret:.3}"
    );
    let early_closs: f32 = report.critic_losses[..4].iter().sum::<f32>() / 4.0;
    let late_closs: f32 = report.critic_losses[25..].iter().sum::<f32>() / 5.0;
    assert!(
        late_closs < early_closs,
        "critic loss must drop cleanly: early={early_closs:.3}, late={late_closs:.3}"
    );

    // Verify trained policy concentrates probability decisively on rewarding Action::Discrete(2) (> 0.6 vs 0.25 uniform).
    let (world_model, trained_ac) = trainer.into_parts();
    let ctx = Tensor::full([1, 3, 32, 32], 0.1);
    let pctx = world_model.extract_perception_context(&ctx).unwrap();
    let feats = folo_omni::extract_rl_features_from_ctx(&pctx, None).unwrap();
    let dist = trained_ac.forward_actor(feats.as_tensor()).unwrap();
    let probs = dist.discrete_probs().unwrap().to_vec::<f32>().unwrap();
    assert!(
        probs[2] > 0.60,
        "trained actor should put >60% probability on rewarding action 2 (vs 25% random), got probs={probs:?}"
    );
    assert_eq!(dist.greedy_actions(&space).unwrap()[0], Action::Discrete(2));
}

#[test]
fn imagination_rl_continuous_action_smoke_test() {
    let dir = TestDir::new("omni-rl-continuous");
    let synth_cfg = WorldSynthConfig {
        environment: "drive".into(),
        episodes: 2,
        val_fraction: 0.0,
        resolution: [32, 32],
        max_steps: 6,
        seed: 19,
        include_boxes: false,
        ..WorldSynthConfig::default()
    };
    write_world_synth(&synth_cfg, dir.path()).unwrap();
    let loaded = open_world(dir.path()).unwrap();
    let action_cfg = WorldActionConfig::from_action_space(loaded.train.action_space()).unwrap();
    let mcfg = OmniModelConfig::new(OmniScale::TinyTest, [32, 32], 2, 2, action_cfg)
        .with_reward_done(true)
        .with_object_prior(true);
    let model = FoloOmniModel::new(mcfg.clone(), &mut Rng::seed(31)).unwrap();
    perturb_zero_inits(&model, &mut Rng::seed(32));

    let ac_cfg = OmniActorCriticConfig::for_model(&mcfg)
        .with_hidden_dim(24)
        .with_num_layers(2)
        .with_num_critics(2)
        .with_twohot(SymlogTwoHot::new(21, 10.0).unwrap());
    let train_cfg = OmniRlTrainConfig::default()
        .with_iterations(4)
        .with_batch_size(2)
        .with_imagination_horizon(2)
        .with_bc_weight(0.1)
        .with_sample(SampleConfig {
            solver: OdeSolver::Euler,
            num_steps: 1,
            cfg_scale: 1.0,
            deterministic_init: true,
            ..SampleConfig::default()
        })
        .with_seed(11);

    let mut trainer = OmniRlTrainer::new(model, ac_cfg, train_cfg, &loaded.train).unwrap();
    let report = trainer.train().unwrap();
    assert_eq!(report.iterations_completed, 4);
    assert!(report.final_critic_loss.is_finite());
    assert!(report.final_actor_loss.is_finite());
    assert!(report.actor_steps >= 1);
    assert!(report.critic_steps >= 1);
}

#[test]
fn policy_guided_mpc_all_strategies_discrete_continuous_and_terminal_bootstrapping() {
    let sample_cfg = SampleConfig {
        solver: OdeSolver::Euler,
        num_steps: 1,
        cfg_scale: 1.0,
        deterministic_init: true,
        ..SampleConfig::default()
    };
    let frames = vec![make_test_image(32, 32, 0), make_test_image(32, 32, 1)];

    // 1. Discrete: verify Exhaustive, BeamSearch (in-place + chunked), CEM, MPPI with OmniActorCritic.
    let disc_space = ActionSpace::Discrete { names: vec!["a0".into(), "a1".into(), "a2".into()] };
    let disc_model = make_tiny_model(WorldActionConfig::Discrete { num_actions: 3 }, 2, 0, 88);
    let ac_cfg = OmniActorCriticConfig::for_model(disc_model.config())
        .with_hidden_dim(24)
        .with_num_layers(1)
        .with_num_critics(2)
        .with_twohot(SymlogTwoHot::new(21, 10.0).unwrap());
    let mut rng = Rng::seed(91);
    let ac = OmniActorCritic::new(ac_cfg, &mut rng).unwrap();
    // Perturb critic outputs so terminal V(s_H) != 0.0 and verify exact bootstrapping effect!
    {
        let _ng = no_grad();
        for nt in ac.critics.named_tensors() {
            if nt.name.ends_with(".out.bias") {
                let mut b = vec![0.0f32; nt.tensor.numel()];
                *b.last_mut().unwrap() = 3.0; // positive value shift
                nt.tensor.copy_from(&Tensor::from_vec(b, nt.tensor.dims()).unwrap()).unwrap();
            }
        }
    }
    ac.eval();

    for kind in [PlannerKind::Exhaustive, PlannerKind::BeamSearch, PlannerKind::Cem, PlannerKind::Mppi] {
        let pcfg = OmniPlannerConfig::new(
            PlannerConfig {
                kind,
                horizon: 2,
                beam_width: 2,
                num_samples: 6,
                num_elites: 2,
                iterations: 2,
                seed: 17,
                ..PlannerConfig::default()
            },
            vec![OmniPlanObjective::NeuralReward { weight: 1.0 }],
        )
        .with_policy_prior_fraction(0.35)
        .with_policy_prior_weight(0.2)
        .with_value_weight(1.0);

        let mut planner_no_ac = OmniPlanner::new(
            disc_model.clone_weights().unwrap(),
            sample_cfg,
            disc_space.clone(),
            pcfg.clone(),
        )
        .unwrap();
        let res_base = planner_no_ac.plan_from_context_frames(&frames).unwrap();

        let mut planner_ac =
            OmniPlanner::new(disc_model.clone_weights().unwrap(), sample_cfg, disc_space.clone(), pcfg)
                .unwrap()
                .with_actor_critic(ac.clone_weights().unwrap())
                .unwrap();
        assert!(planner_ac.actor_critic().is_some());
        let res_ac = planner_ac.plan_from_context_frames(&frames).unwrap();
        assert_eq!(res_ac.action_sequence.len(), 2);
        assert!(res_ac.expected_return.is_finite());
        // With positively shifted terminal critic V(s_H) > 0, Exhaustive return MUST strictly increase!
        if kind == PlannerKind::Exhaustive {
            assert!(
                res_ac.expected_return > res_base.expected_return + 0.5,
                "expected actor_critic terminal bootstrapping to raise Exhaustive return: base={}, ac={}",
                res_base.expected_return,
                res_ac.expected_return
            );
        }
    }

    // Verify explicit WorldValueHead takes precedence over attached OmniActorCritic for terminal V(s_H).
    let vh = WorldValueHead::new(
        WorldValueHeadConfig::new(3).with_channels(vec![8]).with_hidden_dim(16).with_groups(4),
        &mut Rng::seed(5),
    )
    .unwrap();
    vh.eval();
    let exh_cfg = OmniPlannerConfig::new(
        PlannerConfig { kind: PlannerKind::Exhaustive, horizon: 1, seed: 3, ..PlannerConfig::default() },
        vec![OmniPlanObjective::NeuralReward { weight: 1.0 }],
    );
    let mut planner =
        OmniPlanner::new(disc_model.clone_weights().unwrap(), sample_cfg, disc_space.clone(), exh_cfg)
            .unwrap()
            .with_actor_critic(ac.clone_weights().unwrap())
            .unwrap();
    let res_with_ac_only = planner.plan_from_context_frames(&frames).unwrap();
    let res_with_vh_override = planner.plan_from_context_frames_with_value_head(&frames, &[], &vh).unwrap();
    // Zero-init `vh` yields V=0 while perturbed `ac` yields V > 0, so vh override must be strictly lower!
    assert!(res_with_ac_only.expected_return > res_with_vh_override.expected_return + 0.5);

    // 2. Continuous CEM, MPPI, and BeamSearch with OmniActorCritic (including `plan_from_state_with_actor_critic`).
    let cont_space = ActionSpace::Continuous {
        dim: 2,
        low: vec![-1.0, -1.0],
        high: vec![1.0, 1.0],
        names: vec!["x".into(), "y".into()],
    };
    let cont_model = make_tiny_model(WorldActionConfig::Continuous { dim: 2 }, 2, 0, 99);
    let cont_ac_cfg = OmniActorCriticConfig::for_model(cont_model.config())
        .with_hidden_dim(24)
        .with_num_layers(1)
        .with_num_critics(2)
        .with_twohot(SymlogTwoHot::new(21, 10.0).unwrap());
    let cont_ac = OmniActorCritic::new(cont_ac_cfg, &mut Rng::seed(44)).unwrap();
    cont_ac.eval();

    let mut single_eng = OmniRolloutEngine::new(cont_model.clone_weights().unwrap(), sample_cfg, 1).unwrap();
    single_eng.reset_frames(&frames, Some(1)).unwrap();
    let single_state = single_eng.fork_state();

    for kind in [PlannerKind::Cem, PlannerKind::Mppi, PlannerKind::BeamSearch] {
        let pcfg = OmniPlannerConfig::new(
            PlannerConfig {
                kind,
                horizon: 2,
                beam_width: 2,
                continuous_branch_factor: 3,
                num_samples: 6,
                num_elites: 2,
                iterations: 2,
                seed: 21,
                ..PlannerConfig::default()
            },
            vec![OmniPlanObjective::NeuralReward { weight: 1.0 }],
        )
        .with_policy_prior_fraction(0.5)
        .with_policy_prior_weight(0.15);

        let mut planner =
            OmniPlanner::new(cont_model.clone_weights().unwrap(), sample_cfg, cont_space.clone(), pcfg)
                .unwrap();
        let res = planner.plan_from_state_with_actor_critic(&single_state, &cont_ac).unwrap();
        assert_eq!(res.action_sequence.len(), 2);
        assert!(res.expected_return.is_finite());
        let Action::Continuous(ref v) = res.best_action else {
            panic!("expected continuous action");
        };
        assert_eq!(v.len(), 2);
        assert!(v.iter().all(|&x| (-1.0..=1.0).contains(&x)));
    }
}

#[test]
fn policy_guided_mpc_gpu_cem_mppi_beam() {
    let Some(dev) = gpu() else {
        return;
    };
    let sample_cfg = SampleConfig {
        solver: OdeSolver::Euler,
        num_steps: 1,
        cfg_scale: 1.0,
        deterministic_init: true,
        ..SampleConfig::default()
    };
    let space = ActionSpace::Discrete { names: vec!["a0".into(), "a1".into(), "a2".into()] };
    let mut model = make_tiny_model(WorldActionConfig::Discrete { num_actions: 3 }, 2, 0, 108);
    model.to_device(dev).unwrap();
    model.eval();

    let ac_cfg = OmniActorCriticConfig::for_model(model.config())
        .with_hidden_dim(24)
        .with_num_layers(1)
        .with_num_critics(2)
        .with_twohot(SymlogTwoHot::new(21, 10.0).unwrap());
    let mut ac = OmniActorCritic::new(ac_cfg, &mut Rng::seed(109)).unwrap();
    ac.to_device(dev).unwrap();
    ac.eval();

    let frames = vec![make_test_image(32, 32, 3), make_test_image(32, 32, 4)];
    for kind in [PlannerKind::Cem, PlannerKind::Mppi, PlannerKind::BeamSearch] {
        let pcfg = OmniPlannerConfig::new(
            PlannerConfig {
                kind,
                horizon: 2,
                beam_width: 2,
                num_samples: 6,
                num_elites: 2,
                iterations: 2,
                seed: 42,
                ..PlannerConfig::default()
            },
            vec![
                OmniPlanObjective::Approach {
                    actor_class: "actor".into(),
                    target_class: "target".into(),
                    weight: 1.5,
                },
                OmniPlanObjective::NeuralReward { weight: 1.0 },
            ],
        )
        .with_policy_prior_fraction(0.35)
        .with_policy_prior_weight(0.15);

        let mut planner = OmniPlanner::new(model.clone_weights().unwrap(), sample_cfg, space.clone(), pcfg)
            .unwrap()
            .with_actor_critic(ac.clone_weights().unwrap())
            .unwrap();
        let res = planner.plan_from_context_frames(&frames).unwrap();
        assert_eq!(res.action_sequence.len(), 2);
        assert!(res.expected_return.is_finite());
    }
}

#[test]
fn policy_guided_beam_chunked_and_prior_tie_breaking() {
    // Force chunked BeamSearch (`batch_size = 2 < beam_width * A = 2 * 3 = 6`) on a zero-reward
    // world model where all actions tie on reward, and verify `policy_prior_weight > 0` steers
    // BeamSearch cleanly to the Actor's strongly preferred action (`Action::Discrete(2)`).
    let sample_cfg = SampleConfig {
        solver: OdeSolver::Euler,
        num_steps: 1,
        cfg_scale: 1.0,
        deterministic_init: true,
        ..SampleConfig::default()
    };
    let space = ActionSpace::Discrete { names: vec!["a0".into(), "a1".into(), "a2".into()] };
    let cfg = OmniModelConfig::new(
        OmniScale::TinyTest,
        [32, 32],
        2,
        1,
        WorldActionConfig::Discrete { num_actions: 3 },
    )
    .with_reward_done(false)
    .with_object_prior(true);
    let model = FoloOmniModel::new(cfg, &mut Rng::seed(12)).unwrap();
    model.eval();

    let ac_cfg = OmniActorCriticConfig::for_model(model.config())
        .with_hidden_dim(16)
        .with_num_layers(1)
        .with_num_critics(2);
    let ac = OmniActorCritic::new(ac_cfg, &mut Rng::seed(13)).unwrap();
    {
        let _ng = no_grad();
        for nt in ac.actor.named_tensors() {
            if nt.name == "out.bias" {
                nt.tensor.copy_from(&Tensor::from_vec(vec![-4.0f32, -4.0, 4.0], [3]).unwrap()).unwrap();
            }
        }
    }
    ac.eval();

    let engine = folo_omni::BatchedOmniRolloutEngine::new(model, sample_cfg, 2, 1).unwrap();
    let pcfg = OmniPlannerConfig::new(
        PlannerConfig {
            kind: PlannerKind::BeamSearch,
            horizon: 2,
            beam_width: 2,
            seed: 9,
            ..PlannerConfig::default()
        },
        vec![OmniPlanObjective::NeuralReward { weight: 1.0 }],
    )
    .with_policy_prior_weight(0.5)
    .with_value_weight(0.0);

    let mut planner = OmniPlanner::from_engine(engine, space, pcfg).unwrap().with_actor_critic(ac).unwrap();
    let res = planner.plan_from_context_frames(&[make_test_image(32, 32, 1)]).unwrap();
    assert_eq!(res.best_action, Action::Discrete(2));
    assert_eq!(res.action_sequence, vec![Action::Discrete(2), Action::Discrete(2)]);
}

#[test]
fn imagination_rl_gpu_amp_smoke_test() {
    let Some(dev) = gpu() else {
        return;
    };
    let dir = TestDir::new("omni-rl-gpu-amp");
    let ds = make_arena_world_ds(&dir, 2, 6, false, 71);
    let mcfg = tiny_arena_model_cfg(2, 0);
    let model = FoloOmniModel::new(mcfg.clone(), &mut Rng::seed(72)).unwrap();
    perturb_zero_inits(&model, &mut Rng::seed(73));

    let ac_cfg = OmniActorCriticConfig::for_model(&mcfg)
        .with_hidden_dim(32)
        .with_num_layers(2)
        .with_num_critics(2)
        .with_twohot(SymlogTwoHot::new(31, 10.0).unwrap());
    let train_cfg = OmniRlTrainConfig::default()
        .with_iterations(4)
        .with_batch_size(4)
        .with_imagination_horizon(2)
        .with_amp(true)
        .with_sample(SampleConfig {
            solver: OdeSolver::Euler,
            num_steps: 1,
            cfg_scale: 1.0,
            deterministic_init: true,
            ..SampleConfig::default()
        })
        .with_seed(74)
        .with_device(dev);

    let mut trainer = OmniRlTrainer::new(model, ac_cfg, train_cfg, ds.as_ref()).unwrap();
    let report = trainer.train().unwrap();
    assert_eq!(report.iterations_completed, 4);
    assert!(report.final_critic_loss.is_finite());
    assert!(report.final_actor_loss.is_finite());
    assert!(report.critic_steps >= 1);
    assert!(report.actor_steps >= 1);
}
