//! End-to-end tests for SOTA `OmniRlTrainer` (`GeoSpatial` + `SimNorm` + `Q-critic` + Exact
//! Expected-Q + PPO + Epistemic Curiosity + Prioritized Replay + MPC Expert Distillation +
//! zero-duplicate-perception `FuturePyramid` imagination) plus a spatial navigation convergence
//! proof showing `GeoSpatial + Q-critic + PPO` dramatically outperforms `LegacyPool + REINFORCE`.

use folo_api::OmniPlanObjective;
use folo_core::rng::Rng;
use folo_core::{Device, Tensor, no_grad};
use folo_data::world::{
    Action, ActionSpace, DoneFlag, EnvConfig, WorldDataset, WorldSynthConfig, create_env, open_world,
    write_world_synth,
};
use folo_nn::Module;
use folo_nn::optim::{AdamW, GradAccumulator, Optimizer, StandardGroups};
use folo_test_support::TestDir;
use folo_vision::nms::NmsConfig;
use folo_world::{
    OdeSolver, PlannerConfig, PlannerKind, SampleConfig, SymlogTwoHot, WorldActionConfig, symlog_f32,
};

use folo_omni::rl::{OmniRlFeatureMode, expected_q_actor_loss, extract_rl_features_from_ctx_mode};
use folo_omni::{
    FoloOmniModel, OmniActorCritic, OmniActorCriticConfig, OmniModelConfig, OmniPerceptionContext,
    OmniPlannerConfig, OmniRlEpisode, OmniRlTrainConfig, OmniRlTrainer, OmniRolloutEngine, OmniScale,
};

use super::{gpu, make_arena_world_ds, perturb_zero_inits, tiny_arena_model_cfg};

#[test]
fn sota_trainer_geospatial_q_critic_ppo_curiosity_per_future_pyramid_cpu_and_gpu() {
    let dir = TestDir::new("omni-rl-sota-arena");
    let ds = make_arena_world_ds(&dir, 4, 10, false, 901);

    let mut devices = vec![(Device::Cpu, false)];
    if let Some(dev) = gpu() {
        devices.push((dev, true));
    }

    for (dev, amp) in devices {
        let mcfg = tiny_arena_model_cfg(2, 0);
        let mut rng = Rng::seed(902);
        let model = FoloOmniModel::new(mcfg.clone(), &mut rng).unwrap();
        perturb_zero_inits(&model, &mut rng);

        let ac_cfg = OmniActorCriticConfig::sota_for_model(&mcfg)
            .with_hidden_dim(32)
            .with_num_layers(2)
            .with_num_critics(2)
            .with_twohot(SymlogTwoHot::new(31, 10.0).unwrap());
        assert_eq!(ac_cfg.feature_mode, OmniRlFeatureMode::GeoSpatial);
        assert_eq!(ac_cfg.simnorm_groups, 8);
        assert!(ac_cfg.use_q_critic);

        let train_cfg = OmniRlTrainConfig::sota()
            .with_iterations(4)
            .with_batch_size(4)
            .with_imagination_horizon(3)
            .with_lrs(2e-3, 2e-3)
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
            .with_amp(amp)
            .with_seed(903)
            .with_device(dev);

        let mut trainer = OmniRlTrainer::new(model, ac_cfg, train_cfg, ds.as_ref()).unwrap();
        let report = trainer.train().unwrap();
        assert_eq!(report.iterations_completed, 4);
        // PPO 3 epochs x 4 iterations = up to 12 optimizer steps!
        assert!(report.actor_steps >= 8, "expected multi-epoch actor steps, got {}", report.actor_steps);
        assert!(report.critic_steps >= 8, "expected multi-epoch critic steps, got {}", report.critic_steps);
        assert!(report.final_critic_loss.is_finite());
        assert!(report.final_actor_loss.is_finite());
        assert!(report.final_imagined_return.is_finite());

        // Dyna collection on CPU path with BOTH Actor and pure MPC planner works cleanly on GeoSpatial!
        if dev.is_cpu() {
            let mut env = create_env(
                "arena",
                EnvConfig { resolution: [32, 32], fps: 15.0, max_steps: 6, continuous: Some(false) },
            )
            .unwrap();
            let c_act = trainer.collect_env_episodes(env.as_mut(), 1, 4, false, None).unwrap();
            assert_eq!(c_act.episodes_collected, 1);

            let pcfg = OmniPlannerConfig::new(
                PlannerConfig {
                    kind: PlannerKind::Cem,
                    horizon: 2,
                    num_samples: 4,
                    num_elites: 2,
                    iterations: 1,
                    seed: 7,
                    ..PlannerConfig::default()
                },
                vec![OmniPlanObjective::NeuralReward { weight: 1.0 }],
            );
            let c_mpc = trainer.collect_env_episodes(env.as_mut(), 1, 4, true, Some(&pcfg)).unwrap();
            assert_eq!(c_mpc.episodes_collected, 1);
            assert_eq!(trainer.num_episodes(), 6);

            let (wm, ac) = trainer.into_parts();
            let mut eng =
                OmniRolloutEngine::new(wm, SampleConfig { num_steps: 1, ..SampleConfig::default() }, 1)
                    .unwrap();
            let r = env.reset(55);
            eng.reset_frames(&[r.frame.clone(), r.frame], Some(1)).unwrap();
            let act = ac
                .select_action(eng.omni_model(), eng.state(), &env.action_space(), true, &mut Rng::seed(2))
                .unwrap();
            assert!(matches!(act, Action::Discrete(i) if i < 9));
        }
    }
}

#[test]
fn sota_trainer_continuous_geospatial_simnorm_ppo_and_future_pyramid() {
    let dir = TestDir::new("omni-rl-sota-cont");
    let synth_cfg = WorldSynthConfig {
        environment: "drive".into(),
        episodes: 2,
        val_fraction: 0.0,
        resolution: [32, 32],
        max_steps: 6,
        seed: 951,
        include_boxes: false,
        ..WorldSynthConfig::default()
    };
    write_world_synth(&synth_cfg, dir.path()).unwrap();
    let loaded = open_world(dir.path()).unwrap();
    let action_cfg = WorldActionConfig::from_action_space(loaded.train.action_space()).unwrap();
    let mcfg = OmniModelConfig::new(OmniScale::TinyTest, [32, 32], 2, 2, action_cfg)
        .with_reward_done(true)
        .with_object_prior(true);
    let model = FoloOmniModel::new(mcfg.clone(), &mut Rng::seed(952)).unwrap();
    perturb_zero_inits(&model, &mut Rng::seed(953));

    let ac_cfg = OmniActorCriticConfig::sota_for_model(&mcfg)
        .with_hidden_dim(32)
        .with_num_layers(2)
        .with_num_critics(2)
        .with_twohot(SymlogTwoHot::new(21, 10.0).unwrap());
    // sota_for_model automatically disables use_q_critic for continuous actions!
    assert!(!ac_cfg.use_q_critic);
    assert_eq!(ac_cfg.feature_mode, OmniRlFeatureMode::GeoSpatial);
    assert_eq!(ac_cfg.simnorm_groups, 8);

    let train_cfg = OmniRlTrainConfig::sota()
        .with_iterations(3)
        .with_batch_size(2)
        .with_imagination_horizon(2)
        .with_sample(SampleConfig {
            solver: OdeSolver::Euler,
            num_steps: 1,
            cfg_scale: 1.0,
            deterministic_init: true,
            ..SampleConfig::default()
        })
        .with_seed(954);
    let mut trainer = OmniRlTrainer::new(model, ac_cfg, train_cfg, &loaded.train).unwrap();
    let rep = trainer.train().unwrap();
    assert_eq!(rep.iterations_completed, 3);
    assert!(rep.actor_steps >= 6);
    assert!(rep.critic_steps >= 6);
    assert!(rep.final_critic_loss.is_finite());
    assert!(rep.final_actor_loss.is_finite());
}

#[test]
fn epistemic_curiosity_and_prioritized_replay_focus_high_surprise_states() {
    let mcfg = OmniModelConfig::new(
        OmniScale::TinyTest,
        [32, 32],
        2,
        1,
        WorldActionConfig::Discrete { num_actions: 3 },
    )
    .with_class_names(vec!["a".into(), "b".into()])
    .with_reward_done(true)
    .with_object_prior(true);
    let model = FoloOmniModel::new(mcfg.clone(), &mut Rng::seed(1101)).unwrap();

    // Fix neural reward head to output exact 0.0 so ONLY epistemic curiosity drives non-zero imagined returns!
    {
        let _ng = no_grad();
        let params: std::collections::HashMap<String, Tensor> =
            model.named_parameters().into_iter().collect();
        if let Some(rw) = params.get("dynamics.reward_done_head.reward_out.weight") {
            rw.copy_from(&Tensor::zeros(rw.dims())).unwrap();
        }
        if let Some(rb) = params.get("dynamics.reward_done_head.reward_out.bias") {
            rb.copy_from(&Tensor::zeros(rb.dims())).unwrap();
        }
    }

    let ep_calm = OmniRlEpisode {
        num_frames: 4,
        frame_shape: [3, 32, 32],
        frames: vec![0.0f32; 4 * 3 * 32 * 32],
        actions_discrete: vec![0, 1, 2],
        actions_continuous: Vec::new(),
        rewards: None,
        dones: vec![DoneFlag::Running; 3],
    };
    let ep_spicy = OmniRlEpisode {
        num_frames: 4,
        frame_shape: [3, 32, 32],
        frames: vec![0.8f32; 4 * 3 * 32 * 32],
        actions_discrete: vec![2, 1, 0],
        actions_continuous: Vec::new(),
        rewards: None,
        dones: vec![DoneFlag::Running; 3],
    };
    let space = ActionSpace::Discrete { names: vec!["a0".into(), "a1".into(), "a2".into()] };

    // Perturb live twin critics in OPPOSITE directions so std_k(V_k) > 0!
    let ac_cfg = OmniActorCriticConfig::for_model_geospatial(&mcfg)
        .with_hidden_dim(24)
        .with_num_layers(1)
        .with_num_critics(2)
        .with_simnorm_groups(4)
        .with_q_critic(true)
        .with_twohot(SymlogTwoHot::new(21, 10.0).unwrap());
    let ac = OmniActorCritic::new(ac_cfg, &mut Rng::seed(1102)).unwrap();
    {
        let _ng = no_grad();
        for nt in ac.active_critics_module().named_tensors() {
            if nt.name == "0.out.bias" {
                let mut b = vec![0.0f32; nt.tensor.numel()];
                for chunk in b.chunks_mut(21) {
                    *chunk.last_mut().unwrap() = 4.0; // critic 0 strongly positive
                }
                nt.tensor.copy_from(&Tensor::from_vec(b, nt.tensor.dims()).unwrap()).unwrap();
            } else if nt.name == "1.out.bias" {
                let mut b = vec![0.0f32; nt.tensor.numel()];
                for chunk in b.chunks_mut(21) {
                    chunk[0] = 4.0; // critic 1 strongly negative
                }
                nt.tensor.copy_from(&Tensor::from_vec(b, nt.tensor.dims()).unwrap()).unwrap();
            }
        }
    }

    let base_train = OmniRlTrainConfig::default()
        .with_iterations(2)
        .with_batch_size(4)
        .with_imagination_horizon(1)
        .with_td_lambda(0.0, 0.0)
        .with_offline_critic_weight(0.0)
        .with_prioritized_replay_alpha(0.6)
        .with_sample(SampleConfig {
            solver: OdeSolver::Euler,
            num_steps: 1,
            cfg_scale: 1.0,
            deterministic_init: true,
            ..SampleConfig::default()
        })
        .with_seed(1103);

    // Without curiosity -> imagined return == 0.0
    let mut tr_no_cur = OmniRlTrainer::from_episodes(
        model.clone_weights().unwrap(),
        ac.clone_weights().unwrap(),
        space.clone(),
        base_train.clone().with_curiosity_beta(0.0),
        vec![ep_calm.clone(), ep_spicy.clone()],
    )
    .unwrap();
    let rep_no_cur = tr_no_cur.train().unwrap();
    assert!(rep_no_cur.mean_imagined_returns[0].abs() < 1e-4);

    // With curiosity -> epistemic disagreement produces strictly positive imagined return AND updates priorities!
    let mut tr_cur = OmniRlTrainer::from_episodes(
        model,
        ac,
        space,
        base_train.with_curiosity_beta(0.2),
        vec![ep_calm, ep_spicy],
    )
    .unwrap();
    let prios_before = tr_cur.episode_priorities();
    assert_eq!(prios_before, vec![1.0, 1.0]);
    let rep_cur = tr_cur.train().unwrap();
    assert!(
        rep_cur.mean_imagined_returns[0] > 0.1,
        "epistemic curiosity must boost imagined reward on disagreeing critics, got {}",
        rep_cur.mean_imagined_returns[0]
    );
    let prios_after = tr_cur.episode_priorities();
    assert!(
        prios_after.iter().any(|&p| (p - 1.0).abs() > 1e-3),
        "prioritized replay must update episode priorities from root TD errors: {prios_after:?}"
    );
}

#[test]
fn mpc_distillation_steers_geospatial_q_actor_to_mpc_expert_action() {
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
    let model = FoloOmniModel::new(mcfg.clone(), &mut Rng::seed(1201)).unwrap();

    // Wire reward head deterministically so Action::Discrete(2) yields strong positive neural
    // reward while actions 0, 1, 3 yield negative reward -> Exhaustive MPC ALWAYS picks Action 2!
    {
        let _ng = no_grad();
        let params: std::collections::HashMap<String, Tensor> =
            model.named_parameters().into_iter().collect();
        let fc1_w = params.get("dynamics.reward_done_head.fc1.weight").expect("fc1.weight");
        let [out_d, in_d] = [fc1_w.dims()[0], fc1_w.dims()[1]];
        let mid_dim = mcfg.scale.spec().dynamics[3];
        let out_dim = mcfg.scale.spec().dynamics[0];
        let cond_offset = 2 * mid_dim + 2 * out_dim;
        let mut w = vec![0.0f32; out_d * in_d];
        w[cond_offset] = 1.0;
        fc1_w.copy_from(&Tensor::from_vec(w, [out_d, in_d]).unwrap()).unwrap();
        let fc1_b = params.get("dynamics.reward_done_head.fc1.bias").expect("fc1.bias");
        fc1_b.copy_from(&Tensor::zeros(fc1_b.dims())).unwrap();

        let rew_w = params.get("dynamics.reward_done_head.reward_out.weight").expect("reward_out.weight");
        let mut rw = vec![0.0f32; rew_w.numel()];
        rw[0] = 3.0;
        rew_w.copy_from(&Tensor::from_vec(rw, rew_w.dims()).unwrap()).unwrap();
        let rew_b = params.get("dynamics.reward_done_head.reward_out.bias").expect("reward_out.bias");
        rew_b.copy_from(&Tensor::full(rew_b.dims(), symlog_f32(0.0))).unwrap();

        let dw = params.get("dynamics.reward_done_head.done_out.weight").expect("done_out.weight");
        dw.copy_from(&Tensor::zeros(dw.dims())).unwrap();
        let db = params.get("dynamics.reward_done_head.done_out.bias").expect("done_out.bias");
        db.copy_from(&Tensor::from_vec(vec![4.0f32, -4.0], db.dims()).unwrap()).unwrap();

        for zero_name in [
            "dynamics.cond_embed.time_fc2.weight",
            "dynamics.cond_embed.time_fc2.bias",
            "dynamics.cond_embed.tau_fc2.weight",
            "dynamics.cond_embed.tau_fc2.bias",
            "dynamics.cond_embed.action.proj.bias",
            "dynamics.cond_embed.out_fc1.bias",
            "dynamics.cond_embed.out_fc2.bias",
        ] {
            let t = params.get(zero_name).unwrap_or_else(|| panic!("missing param {zero_name}"));
            t.copy_from(&Tensor::zeros(t.dims())).unwrap();
        }
        let act_emb = params.get("dynamics.cond_embed.action.emb.weight").expect("action.emb.weight");
        let [rows, cols] = [act_emb.dims()[0], act_emb.dims()[1]];
        let mut ew = vec![0.0f32; rows * cols];
        for r in 0..rows {
            let val = if r == 2 { 3.0 } else { -1.5 };
            for c in 0..cols {
                ew[r * cols + c] = val;
            }
        }
        act_emb.copy_from(&Tensor::from_vec(ew, [rows, cols]).unwrap()).unwrap();
        for id_name in [
            "dynamics.cond_embed.action.proj.weight",
            "dynamics.cond_embed.out_fc1.weight",
            "dynamics.cond_embed.out_fc2.weight",
        ] {
            let mw = params.get(id_name).unwrap_or_else(|| panic!("missing param {id_name}"));
            let [r, c] = [mw.dims()[0], mw.dims()[1]];
            let mut iw = vec![0.0f32; r * c];
            for i in 0..r.min(c) {
                iw[i * c + i] = 1.0;
            }
            mw.copy_from(&Tensor::from_vec(iw, [r, c]).unwrap()).unwrap();
        }
    }

    let ep = OmniRlEpisode {
        num_frames: 4,
        frame_shape: [3, 32, 32],
        frames: vec![0.2f32; 4 * 3 * 32 * 32],
        actions_discrete: vec![0, 1, 3],
        actions_continuous: Vec::new(),
        rewards: None,
        dones: vec![DoneFlag::Running; 3],
    };
    let space = ActionSpace::Discrete { names: vec!["a0".into(), "a1".into(), "a2".into(), "a3".into()] };
    let ac_cfg = OmniActorCriticConfig::sota_for_model(&mcfg)
        .with_hidden_dim(32)
        .with_num_layers(1)
        .with_num_critics(2)
        .with_twohot(SymlogTwoHot::new(21, 10.0).unwrap());
    let ac = OmniActorCritic::new(ac_cfg, &mut Rng::seed(1202)).unwrap();

    let planner_cfg = OmniPlannerConfig::new(
        PlannerConfig { kind: PlannerKind::Exhaustive, horizon: 1, seed: 5, ..PlannerConfig::default() },
        vec![OmniPlanObjective::NeuralReward { weight: 1.0 }],
    );
    let train_cfg = OmniRlTrainConfig::sota()
        .with_iterations(8)
        .with_batch_size(4)
        .with_imagination_horizon(1)
        .with_lrs(3e-2, 3e-2)
        .with_offline_critic_weight(0.0)
        .with_mpc_distill(2.0, 1, planner_cfg)
        .with_mpc_distill_batch_size(2)
        .with_sample(SampleConfig {
            solver: OdeSolver::Euler,
            num_steps: 1,
            cfg_scale: 1.0,
            deterministic_init: true,
            ..SampleConfig::default()
        })
        .with_seed(1203);

    let mut trainer = OmniRlTrainer::from_episodes(model, ac, space.clone(), train_cfg, vec![ep]).unwrap();
    let rep = trainer.train().unwrap();
    assert_eq!(rep.iterations_completed, 8);
    assert!(rep.final_actor_loss.is_finite());

    let (wm, trained_ac) = trainer.into_parts();
    let ctx = Tensor::full([1, 3, 32, 32], 0.2);
    let pctx = wm.extract_perception_context(&ctx).unwrap();
    let feats = trained_ac.extract_features_from_ctx(&pctx, None).unwrap();
    let dist = trained_ac.forward_actor(feats.as_tensor()).unwrap();
    let probs = dist.discrete_probs().unwrap().to_vec::<f32>().unwrap();
    assert!(
        probs[2] > 0.75,
        "MPC distillation + Q-critic must drive policy decisively onto Action 2, got probs={probs:?}"
    );
    assert_eq!(dist.greedy_actions(&space).unwrap()[0], Action::Discrete(2));
}

#[test]
fn spatial_navigation_convergence_geospatial_q_ppo_beats_legacy_reinforce() {
    // Construct a coordinate-dependent spatial navigation benchmark on an 8x8 P3 saliency map
    // (identical resolution to 64x64 Arena/Breakout!):
    // - Class 0 = player (single cell = 1.0), Class 1 = target star (single cell = 1.0).
    // - Notice: EVERY state has the EXACT SAME `GAP(s3)` (= 1/64) and `GMP(s3)` (= 1.0) and
    //   identical `n3`, `delta_n3`, `n5`! Only the (x, y) coordinates differ!
    // - Optimal action moves toward the target:
    //     0 = Left (dx < 0), 1 = Right (dx > 0), 2 = Up (dy < 0), 3 = Down (dy > 0),
    //   choosing the dominant axis (`|dx| >= |dy|` -> Left/Right else Up/Down).
    //   Reward = +1.0 for optimal action, -1.0 for suboptimal actions.
    let (h, w, cn3, nc, cn5) = (8usize, 8usize, 2usize, 2usize, 2usize);
    type GridState = ((usize, usize), (usize, usize), u32);
    let mut pairs: Vec<GridState> = Vec::new();
    let coords = [(1usize, 1usize), (1, 6), (6, 1), (6, 6), (3, 2), (5, 4), (2, 5), (4, 3)];
    for &p in &coords {
        for &t in &coords {
            if p == t {
                continue;
            }
            let dx = t.0 as isize - p.0 as isize;
            let dy = t.1 as isize - p.1 as isize;
            let opt = if dx.abs() >= dy.abs() {
                if dx < 0 { 0u32 } else { 1u32 }
            } else if dy < 0 {
                2u32
            } else {
                3u32
            };
            pairs.push((p, t, opt));
        }
    }
    let n_states = pairs.len();
    let mut s3_buf = vec![0.0f32; n_states * nc * h * w];
    for (i, &((px, py), (tx, ty), _)) in pairs.iter().enumerate() {
        s3_buf[i * nc * h * w + py * w + px] = 1.0; // class 0 = player
        s3_buf[i * nc * h * w + h * w + ty * w + tx] = 1.0; // class 1 = target
    }
    let s3 = Tensor::from_vec(s3_buf, [n_states, nc, h, w]).unwrap();
    let n3 = Tensor::zeros([n_states, cn3, h, w]);
    let dn3 = Tensor::zeros([n_states, cn3, h, w]);
    let n5 = Tensor::zeros([n_states, cn5, 2, 2]);
    let pctx = OmniPerceptionContext {
        n4: n3.clone(),
        s4: s3.clone(),
        s5: s3.clone(),
        scene_vec: Tensor::zeros([n_states, 4]),
        n3,
        n5,
        s3,
        delta_n3: dn3,
    };

    let f_legacy = extract_rl_features_from_ctx_mode(&pctx, None, OmniRlFeatureMode::LegacyPool).unwrap();
    let f_geo = extract_rl_features_from_ctx_mode(&pctx, None, OmniRlFeatureMode::GeoSpatial).unwrap();
    let opt_actions: Vec<u32> = pairs.iter().map(|p| p.2).collect();
    let space =
        ActionSpace::Discrete { names: vec!["left".into(), "right".into(), "up".into(), "down".into()] };

    // Helper: evaluate greedy accuracy and mean reward across all N spatial configurations.
    let eval_policy = |ac: &OmniActorCritic, feats: &Tensor| -> (f32, f32) {
        let _ng = no_grad();
        let dist = ac.forward_actor(feats).unwrap();
        let greedy = dist.greedy_actions(&space).unwrap();
        let mut correct = 0usize;
        let mut ret_sum = 0.0f32;
        for (i, act) in greedy.iter().enumerate() {
            if *act == Action::Discrete(opt_actions[i]) {
                correct += 1;
                ret_sum += 1.0;
            } else {
                ret_sum -= 1.0;
            }
        }
        (correct as f32 / n_states as f32, ret_sum / n_states as f32)
    };

    // --- Baseline 1: LegacyPool + V-critic + Vanilla REINFORCE (150 iterations) ---
    let mut rng_leg = Rng::seed(4201);
    let leg_cfg = OmniActorCriticConfig {
        feature_dim: f_legacy.feature_dim(),
        action: WorldActionConfig::Discrete { num_actions: 4 },
        hidden_dim: 32,
        num_layers: 2,
        num_critics: 2,
        twohot: SymlogTwoHot::new(21, 5.0).unwrap(),
        ..OmniActorCriticConfig::default()
    };
    let ac_leg = OmniActorCritic::new(leg_cfg, &mut rng_leg).unwrap();
    let mut leg_a_opt =
        AdamW::new(StandardGroups::from_module(&ac_leg.actor).into_groups(5e-3, 0.9, 0.0)).unwrap();
    let mut leg_c_opt =
        AdamW::new(StandardGroups::from_module(&ac_leg.critics).into_groups(5e-3, 0.9, 0.0)).unwrap();
    let mut leg_a_acc = GradAccumulator::new(&ac_leg.actor.parameters());
    let mut leg_c_acc = GradAccumulator::new(&ac_leg.critics.parameters());
    for _ in 0..150 {
        let sampled = {
            let _ng = no_grad();
            ac_leg.forward_actor(f_legacy.as_tensor()).unwrap().sample_actions(&space, &mut rng_leg).unwrap()
        };
        let mut ids = Vec::with_capacity(n_states);
        let mut rews = Vec::with_capacity(n_states);
        for (i, act) in sampled.iter().enumerate() {
            let Action::Discrete(a) = *act else { unreachable!() };
            ids.push(a);
            rews.push(if a == opt_actions[i] { 1.0f32 } else { -1.0 });
        }
        let act_t = Tensor::from_vec(ids, [n_states, 1]).unwrap();
        let rew_t = Tensor::from_vec(rews, [n_states]).unwrap();
        let v_base = {
            let _ng = no_grad();
            ac_leg.predict_value(f_legacy.as_tensor()).unwrap().detach()
        };
        let adv = rew_t.sub(&v_base).unwrap().detach();
        // Critic step
        let logits = ac_leg.forward_critic_logits(f_legacy.as_tensor()).unwrap();
        let cl = ac_leg
            .twohot_loss_from_logits(&logits[0], &rew_t, None)
            .unwrap()
            .add(&ac_leg.twohot_loss_from_logits(&logits[1], &rew_t, None).unwrap())
            .unwrap()
            .mul_scalar(0.5)
            .unwrap();
        leg_c_acc.add(&cl.backward().unwrap()).unwrap();
        leg_c_opt.step(&leg_c_acc).unwrap();
        leg_c_acc.zero();
        // Vanilla REINFORCE actor step
        let dist = ac_leg.forward_actor(f_legacy.as_tensor()).unwrap();
        let lp = dist.log_prob_discrete(&act_t).unwrap();
        let ent = dist.entropy().unwrap();
        let al = adv
            .mul(&lp)
            .unwrap()
            .mean_all()
            .unwrap()
            .neg()
            .unwrap()
            .sub(&ent.mean_all().unwrap().mul_scalar(1e-2).unwrap())
            .unwrap();
        leg_a_acc.add(&al.backward().unwrap()).unwrap();
        leg_a_opt.step(&leg_a_acc).unwrap();
        leg_a_acc.zero();
    }
    let (leg_acc, leg_ret) = eval_policy(&ac_leg, f_legacy.as_tensor());

    // --- Upgraded SOTA: GeoSpatial + SimNorm + Q-Critic + Exact Expected-Q + PPO (150 iterations) ---
    let mut rng_geo = Rng::seed(4201);
    let geo_cfg = OmniActorCriticConfig {
        feature_dim: f_geo.feature_dim(),
        action: WorldActionConfig::Discrete { num_actions: 4 },
        hidden_dim: 32,
        num_layers: 2,
        num_critics: 2,
        twohot: SymlogTwoHot::new(21, 5.0).unwrap(),
        feature_mode: OmniRlFeatureMode::GeoSpatial,
        simnorm_groups: 8,
        use_q_critic: true,
        ..OmniActorCriticConfig::default()
    };
    let ac_geo = OmniActorCritic::new(geo_cfg, &mut rng_geo).unwrap();
    let mut geo_a_opt =
        AdamW::new(StandardGroups::from_module(&ac_geo.actor).into_groups(5e-3, 0.9, 0.0)).unwrap();
    let mut geo_c_opt =
        AdamW::new(StandardGroups::from_module(ac_geo.active_critics_module()).into_groups(5e-3, 0.9, 0.0))
            .unwrap();
    let mut geo_a_acc = GradAccumulator::new(&ac_geo.actor.parameters());
    let mut geo_c_acc = GradAccumulator::new(&ac_geo.critic_parameters());
    for _ in 0..150 {
        let sampled = {
            let _ng = no_grad();
            ac_geo.forward_actor(f_geo.as_tensor()).unwrap().sample_actions(&space, &mut rng_geo).unwrap()
        };
        let mut ids = Vec::with_capacity(n_states);
        let mut rews = Vec::with_capacity(n_states);
        for (i, act) in sampled.iter().enumerate() {
            let Action::Discrete(a) = *act else { unreachable!() };
            ids.push(a);
            rews.push(if a == opt_actions[i] { 1.0f32 } else { -1.0 });
        }
        let act_t = Tensor::from_vec(ids, [n_states, 1]).unwrap();
        let rew_t = Tensor::from_vec(rews, [n_states]).unwrap();

        // Multi-epoch Q-critic update (3 PPO epochs)
        for _ in 0..3 {
            let qls = ac_geo.forward_q_critic_logits(f_geo.as_tensor()).unwrap();
            let g0 = ac_geo.gather_action_q_logits(&qls[0], &act_t).unwrap();
            let g1 = ac_geo.gather_action_q_logits(&qls[1], &act_t).unwrap();
            let cl = ac_geo
                .twohot_loss_from_logits(&g0, &rew_t, None)
                .unwrap()
                .add(&ac_geo.twohot_loss_from_logits(&g1, &rew_t, None).unwrap())
                .unwrap()
                .mul_scalar(0.5)
                .unwrap();
            geo_c_acc.add(&cl.backward().unwrap()).unwrap();
            geo_c_opt.step(&geo_c_acc).unwrap();
            geo_c_acc.zero();
        }

        // Multi-epoch Zero-Variance Exact Expected-Q + PPO-clipped Actor update (3 epochs)
        let (q_det, pi_old) = {
            let _ng = no_grad();
            (
                ac_geo.predict_q_values(f_geo.as_tensor()).unwrap().detach(),
                ac_geo.forward_actor(f_geo.as_tensor()).unwrap().discrete_probs().unwrap().detach(),
            )
        };
        for _ in 0..3 {
            let dist = ac_geo.forward_actor(f_geo.as_tensor()).unwrap();
            let (al, _) =
                expected_q_actor_loss(&dist, &q_det, Some(&pi_old), 1.0, 0.15, 0.2, true, None).unwrap();
            geo_a_acc.add(&al.backward().unwrap()).unwrap();
            geo_a_opt.step(&geo_a_acc).unwrap();
            geo_a_acc.zero();
        }
    }
    let (geo_acc, geo_ret) = eval_policy(&ac_geo, f_geo.as_tensor());

    assert!(
        leg_acc <= 0.40,
        "LegacyPool GAP/GMP erases (x,y) coords and should stay near chance (~25%), got acc={leg_acc:.3}, ret={leg_ret:.3}"
    );
    assert!(
        geo_acc >= 0.95 && geo_ret >= 0.90,
        "GeoSpatial + SimNorm + Q-critic + Expected-Q + PPO must crush spatial navigation: acc={geo_acc:.3}, ret={geo_ret:.3} (vs LegacyPool acc={leg_acc:.3}, ret={leg_ret:.3})"
    );
    assert!(
        geo_ret > leg_ret + 1.2,
        "GeoSpatial+Q+PPO return ({geo_ret:.3}) must exceed LegacyPool+REINFORCE ({leg_ret:.3}) by > +1.2"
    );
}
