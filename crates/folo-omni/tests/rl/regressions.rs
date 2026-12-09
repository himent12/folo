//! Regression tests covering all Round 1 dual-review findings on imagination RL (`folo_omni::rl`)
//! and Policy-Guided GPU MPC (`folo_omni::planner`).

use folo_api::OmniPlanObjective;
use folo_core::rng::Rng;
use folo_core::{Device, Tensor, no_grad};
use folo_data::world::{
    Action, ActionSpace, DoneFlag, EnvConfig, WorldDataset, WorldSynthConfig, create_env, env_entity_classes,
    open_world, write_world_synth,
};
use folo_nn::Module;
use folo_test_support::TestDir;
use folo_vision::nms::NmsConfig;
use folo_world::{
    BatchedNoiseMode, OdeSolver, PlannerConfig, PlannerKind, SampleConfig, SymlogTwoHot, WorldActionConfig,
    WorldVae, WorldVaeConfig, WorldValueHead, WorldValueHeadConfig, symlog_f32,
};

use folo_omni::{
    BatchedOmniRolloutEngine, FoloOmniModel, FuturePyramid, LatentOmniModel, OmniActorCritic,
    OmniActorCriticConfig, OmniError, OmniModelConfig, OmniPlanner, OmniPlannerConfig, OmniPolicyDist,
    OmniRlEpisode, OmniRlTrainConfig, OmniRlTrainer, OmniRolloutEngine, OmniScale, ReturnNormalizer,
    extract_rl_features_from_batched_state, extract_rl_features_from_ctx, extract_rl_features_from_future,
    extract_rl_features_from_state, load_omni_actor_critic, load_omni_actor_critic_from_bytes,
    save_omni_actor_critic, write_omni_actor_critic_to_bytes,
};

use super::{
    assert_close, gpu, make_arena_world_ds, make_test_image, make_tiny_model, perturb_zero_inits,
    tiny_arena_model_cfg,
};

/// Finding #1: `OmniRlTrainer::with_actor_critic` must move `LatentOmniModel` (both `omni` and
/// `WorldVae`) to `train_cfg.device` and `.eval()` BEFORE encoding the dataset.
#[test]
fn latent_omni_model_trainer_from_cpu_on_cpu_and_gpu() {
    let dir = TestDir::new("omni-rl-latent-device");
    let ds = make_arena_world_ds(&dir, 2, 4, false, 101);
    let classes: Vec<String> =
        env_entity_classes("arena").expect("arena classes").iter().map(|s| (*s).to_string()).collect();

    let mut devices = vec![Device::Cpu];
    if let Some(dev) = gpu() {
        devices.push(dev);
    }

    for dev in devices {
        let mut rng = Rng::seed(202);
        let vae_cfg = WorldVaeConfig::new(4, 4).with_base_channels(8);
        let vae = WorldVae::new(vae_cfg, &mut rng).unwrap();
        let mcfg = OmniModelConfig::new(
            OmniScale::TinyTest,
            [128, 128],
            classes.len(),
            2,
            WorldActionConfig::Discrete { num_actions: 9 },
        )
        .with_class_names(classes.clone())
        .with_latent(4, 4)
        .with_reward_done(true)
        .with_object_prior(true);
        let omni = FoloOmniModel::new(mcfg.clone(), &mut rng).unwrap();
        perturb_zero_inits(&omni, &mut rng);
        // Deliberately leave LatentOmniModel on CPU and in train mode!
        let latent = LatentOmniModel::new(omni, vae).unwrap();
        assert_eq!(latent.omni().device(), Device::Cpu);
        assert_eq!(latent.vae().device(), Device::Cpu);

        let ac_cfg = OmniActorCriticConfig::for_model(&mcfg)
            .with_hidden_dim(24)
            .with_num_layers(1)
            .with_num_critics(2)
            .with_twohot(SymlogTwoHot::new(21, 10.0).unwrap());
        let ac = OmniActorCritic::new(ac_cfg, &mut Rng::seed(203)).unwrap();
        let train_cfg = OmniRlTrainConfig::default()
            .with_iterations(2)
            .with_batch_size(2)
            .with_imagination_horizon(1)
            .with_sample(SampleConfig {
                solver: OdeSolver::Euler,
                num_steps: 1,
                cfg_scale: 1.0,
                deterministic_init: true,
                ..SampleConfig::default()
            })
            .with_seed(204)
            .with_device(dev);

        let mut trainer =
            OmniRlTrainer::with_actor_critic(latent, ac, ds.action_space().clone(), train_cfg, ds.as_ref())
                .unwrap();
        assert_eq!(trainer.world_model().omni().device(), dev);
        assert_eq!(trainer.world_model().vae().device(), dev);
        assert!(!trainer.world_model().is_training());

        let report = trainer.train().unwrap();
        assert_eq!(report.iterations_completed, 2);
        assert!(report.final_critic_loss.is_finite());
        assert!(report.final_actor_loss.is_finite());
    }
}

/// Finding #2: Offline critic grounding must apply the exact same `ObjectAwareBranchScorer`
/// reward multiplier / objective shaping as imagination rollouts (`NeuralReward { weight: 10.0 }`
/// and object-centric `KeepVisible` on unrewarded episodes).
#[test]
fn offline_critic_grounding_matches_scorer_reward_scale_and_object_objectives() {
    let mcfg = OmniModelConfig::new(
        OmniScale::TinyTest,
        [32, 32],
        2,
        1,
        WorldActionConfig::Discrete { num_actions: 2 },
    )
    .with_class_names(vec!["player".into(), "star".into()])
    .with_reward_done(true)
    .with_object_prior(true);
    let model = FoloOmniModel::new(mcfg.clone(), &mut Rng::seed(301)).unwrap();

    // Configure the world model's reward head to output exact raw reward = +1.0 everywhere.
    {
        let _ng = no_grad();
        let params: std::collections::HashMap<String, Tensor> =
            model.named_parameters().into_iter().collect();
        if let Some(rw) = params.get("dynamics.reward_done_head.reward_out.weight") {
            rw.copy_from(&Tensor::zeros(rw.dims())).unwrap();
        }
        if let Some(rb) = params.get("dynamics.reward_done_head.reward_out.bias") {
            rb.copy_from(&Tensor::full(rb.dims(), symlog_f32(1.0))).unwrap();
        }
    }

    let ep = OmniRlEpisode {
        num_frames: 4,
        frame_shape: [3, 32, 32],
        frames: vec![0.25f32; 4 * 3 * 32 * 32],
        actions_discrete: vec![0, 1, 0],
        actions_continuous: Vec::new(),
        rewards: Some(vec![1.0, 1.0, 1.0]),
        dones: vec![DoneFlag::Terminated; 3],
    };
    let space = ActionSpace::Discrete { names: vec!["a0".into(), "a1".into()] };
    let ac_cfg = OmniActorCriticConfig::for_model(&mcfg)
        .with_hidden_dim(24)
        .with_num_layers(1)
        .with_num_critics(2)
        .with_twohot(SymlogTwoHot::new(31, 10.0).unwrap());

    // gamma = 0.0, critic_slow_reg = 0.0 -> both imagination and offline 1-step targets equal `10.0 * 1.0 = 10.0`.
    let mut base_cfg = OmniRlTrainConfig::default()
        .with_iterations(25)
        .with_batch_size(4)
        .with_imagination_horizon(1)
        .with_td_lambda(0.0, 0.0)
        .with_lrs(1e-3, 3e-2)
        .with_objectives(vec![OmniPlanObjective::NeuralReward { weight: 10.0 }])
        .with_sample(SampleConfig {
            solver: OdeSolver::Euler,
            num_steps: 1,
            cfg_scale: 1.0,
            deterministic_init: true,
            ..SampleConfig::default()
        })
        .with_seed(303);
    base_cfg.critic_slow_reg = 0.0;

    // 1. Pure imagination (`offline_critic_weight = 0.0`)
    let ac_imag = OmniActorCritic::new(ac_cfg.clone(), &mut Rng::seed(302)).unwrap();
    let mut tr_imag = OmniRlTrainer::from_episodes(
        model.clone_weights().unwrap(),
        ac_imag,
        space.clone(),
        base_cfg.clone().with_offline_critic_weight(0.0),
        vec![ep.clone()],
    )
    .unwrap();
    let rep_imag = tr_imag.train().unwrap();

    // 2. Heavy offline grounding (`offline_critic_weight = 10.0`) on raw reward = 1.0
    let ac_off = OmniActorCritic::new(ac_cfg.clone(), &mut Rng::seed(302)).unwrap();
    let mut tr_off = OmniRlTrainer::from_episodes(
        model.clone_weights().unwrap(),
        ac_off,
        space.clone(),
        base_cfg.with_offline_critic_weight(10.0),
        vec![ep.clone()],
    )
    .unwrap();
    let rep_off = tr_off.train().unwrap();

    let v_imag = *rep_imag.mean_critic_values.last().unwrap();
    let v_off = *rep_off.mean_critic_values.last().unwrap();
    assert!((v_imag - 10.0).abs() < 1.5, "imagination critic should converge near 10.0, got {v_imag}");
    assert!(
        (v_off - 10.0).abs() < 1.5,
        "offline-grounded critic must converge near 10.0 (not raw 1.0!), got {v_off}"
    );
    assert!(
        (v_imag - v_off).abs() < 1.5,
        "imagination ({v_imag}) and offline-grounded ({v_off}) critic values must agree"
    );

    // 3. Object-centric objective (`KeepVisible`) with `offline_critic_weight > 0.0` on unrewarded episode.
    let mut unrewarded_ep = ep;
    unrewarded_ep.rewards = None;
    let obj_cfg = OmniRlTrainConfig::default()
        .with_iterations(2)
        .with_batch_size(2)
        .with_imagination_horizon(1)
        .with_offline_critic_weight(0.5)
        .with_objectives(vec![OmniPlanObjective::KeepVisible { class_name: "star".into(), bonus: 2.0 }])
        .with_nms(NmsConfig { conf: 0.05, ..NmsConfig::default() })
        .with_sample(SampleConfig { num_steps: 1, ..SampleConfig::default() })
        .with_seed(304);
    let ac_obj = OmniActorCritic::new(ac_cfg, &mut Rng::seed(305)).unwrap();
    let mut tr_obj =
        OmniRlTrainer::from_episodes(model, ac_obj, space, obj_cfg, vec![unrewarded_ep]).unwrap();
    let rep_obj = tr_obj.train().unwrap();
    assert!(rep_obj.final_critic_loss.is_finite());
    assert!(rep_obj.final_actor_loss.is_finite());
}

/// Finding #3: Malformed continuous and empty discrete `ActionSpace`s must return
/// `Err(OmniError::Invalid(..))` at every public entry point with zero panics.
#[test]
fn malformed_action_spaces_rejected_as_invalid_without_panics() {
    let mut rng = Rng::seed(401);
    let cont_dist = OmniPolicyDist::Continuous {
        mean: Tensor::zeros([2, 2]),
        log_std: Tensor::zeros([2, 2]),
        log_std_min: -5.0,
        log_std_max: 2.0,
    };
    let disc_dist = OmniPolicyDist::Discrete { logits: Tensor::zeros([2, 3]), unimix: 0.01 };

    let bad_cont_spaces = vec![
        ActionSpace::Continuous { dim: 0, names: vec![], low: vec![], high: vec![] },
        ActionSpace::Continuous {
            dim: 2,
            names: vec!["x".into(), "y".into()],
            low: vec![-1.0],
            high: vec![1.0, 1.0],
        },
        ActionSpace::Continuous {
            dim: 2,
            names: vec!["x".into(), "y".into()],
            low: vec![-1.0, -1.0],
            high: vec![1.0],
        },
        ActionSpace::Continuous {
            dim: 2,
            names: vec!["x".into(), "y".into()],
            low: vec![2.0, -1.0],
            high: vec![1.0, 1.0],
        },
        ActionSpace::Continuous {
            dim: 2,
            names: vec!["x".into(), "y".into()],
            low: vec![1.0, -1.0],
            high: vec![1.0, 1.0], // degenerate fixed-width bound
        },
        ActionSpace::Continuous {
            dim: 2,
            names: vec!["x".into(), "y".into()],
            low: vec![f32::NAN, -1.0],
            high: vec![1.0, 1.0],
        },
        ActionSpace::Continuous {
            dim: 2,
            names: vec!["x".into(), "y".into()],
            low: vec![-1.0, f32::NEG_INFINITY],
            high: vec![1.0, 1.0],
        },
    ];
    let bad_disc_spaces = vec![
        ActionSpace::Discrete { names: vec![] },
        ActionSpace::Discrete { names: vec!["a".into(), "  ".into()] },
    ];

    let raw_u = Tensor::zeros([2, 2]);
    let acts_t = Tensor::zeros([2, 2]);
    let cont_acts = vec![Action::Continuous(vec![0.0, 0.0]), Action::Continuous(vec![0.0, 0.0])];
    let disc_acts = vec![Action::Discrete(0), Action::Discrete(0)];

    for bad in &bad_cont_spaces {
        assert!(matches!(cont_dist.log_prob_continuous_raw(&raw_u, bad), Err(OmniError::Invalid(_))));
        assert!(matches!(cont_dist.log_prob_continuous(&acts_t, bad), Err(OmniError::Invalid(_))));
        assert!(matches!(cont_dist.log_prob_actions(&cont_acts, bad), Err(OmniError::Invalid(_))));
        assert!(matches!(cont_dist.greedy_actions(bad), Err(OmniError::Invalid(_))));
        assert!(matches!(cont_dist.sample_actions_with_raw(bad, &mut rng), Err(OmniError::Invalid(_))));
    }
    for bad in &bad_disc_spaces {
        assert!(matches!(disc_dist.log_prob_actions(&disc_acts, bad), Err(OmniError::Invalid(_))));
        assert!(matches!(disc_dist.greedy_actions(bad), Err(OmniError::Invalid(_))));
        assert!(matches!(disc_dist.sample_actions_with_raw(bad, &mut rng), Err(OmniError::Invalid(_))));
    }

    // Also test `OmniActorCritic::select_action` and `select_actions_batched`.
    let model = make_tiny_model(WorldActionConfig::Continuous { dim: 2 }, 1, 0, 402);
    let ac = OmniActorCritic::new(OmniActorCriticConfig::for_model(model.config()), &mut rng).unwrap();
    let sample_1 = SampleConfig { num_steps: 1, ..SampleConfig::default() };
    let mut eng = OmniRolloutEngine::new(model.clone_weights().unwrap(), sample_1, 1).unwrap();
    eng.reset_frames(&[make_test_image(32, 32, 0)], Some(1)).unwrap();
    let mut beng = BatchedOmniRolloutEngine::new(model, sample_1, 2, 1).unwrap();
    beng.reset_from_rollout_state(eng.state()).unwrap();

    for bad in bad_cont_spaces.iter().chain(bad_disc_spaces.iter()) {
        assert!(matches!(
            ac.select_action(eng.omni_model(), eng.state(), bad, true, &mut rng),
            Err(OmniError::Invalid(_))
        ));
        assert!(matches!(
            ac.select_actions_batched(beng.omni_model(), beng.state(), 1, bad, true, &mut rng),
            Err(OmniError::Invalid(_))
        ));
    }
}

/// Finding #4: Exact softplus tanh-Jacobian accuracy at large `|u| = 10.0` (both signs) and `0.0`.
#[test]
fn continuous_tanh_jacobian_softplus_exact_at_large_u() {
    let dist = OmniPolicyDist::Continuous {
        mean: Tensor::zeros([3, 1]),
        log_std: Tensor::zeros([3, 1]), // std = 1.0
        log_std_min: -5.0,
        log_std_max: 2.0,
    };
    let space = ActionSpace::Continuous {
        dim: 1,
        low: vec![-1.0],
        high: vec![1.0], // half_span = 1.0 -> log(half_span) = 0.0
        names: vec!["x".into()],
    };
    let raw_u = Tensor::from_vec(vec![10.0f32, -10.0, 0.0], [3, 1]).unwrap();
    let lp = dist.log_prob_continuous_raw(&raw_u, &space).unwrap().to_vec::<f32>().unwrap();

    let half_ln_2pi = 0.5 * (2.0 * std::f64::consts::PI).ln();
    let log_gauss_10 = -0.5 * 100.0 - half_ln_2pi;
    let exact_jac_10 = 2.0 * (std::f64::consts::LN_2 - 10.0 - (-20.0f64).exp().ln_1p()); // ~ -18.6137056
    let want_10 = (log_gauss_10 - exact_jac_10) as f32;
    let want_0 = (-half_ln_2pi) as f32;

    assert!(
        (lp[0] - want_10).abs() < 1e-4,
        "u=+10.0 log_prob mismatch: got {}, expected {} (exact jac={exact_jac_10:.5})",
        lp[0],
        want_10
    );
    assert!(
        (lp[1] - want_10).abs() < 1e-4,
        "u=-10.0 log_prob mismatch: got {}, expected {} (symmetry)",
        lp[1],
        want_10
    );
    assert!((lp[2] - want_0).abs() < 1e-5, "u=0.0 log_prob mismatch: got {}, expected {}", lp[2], want_0);
}

/// Finding #5: Continuous-action GPU AMP imagination RL smoke test (verifying F32 actor parity
/// under `amp = true` on GPU).
#[test]
fn imagination_rl_gpu_amp_continuous_smoke_test() {
    let Some(dev) = gpu() else {
        return;
    };
    let dir = TestDir::new("omni-rl-gpu-amp-cont");
    let synth_cfg = WorldSynthConfig {
        environment: "drive".into(),
        episodes: 2,
        val_fraction: 0.0,
        resolution: [32, 32],
        max_steps: 6,
        seed: 501,
        include_boxes: false,
        ..WorldSynthConfig::default()
    };
    write_world_synth(&synth_cfg, dir.path()).unwrap();
    let loaded = open_world(dir.path()).unwrap();
    let action_cfg = WorldActionConfig::from_action_space(loaded.train.action_space()).unwrap();
    let mcfg = OmniModelConfig::new(OmniScale::TinyTest, [32, 32], 2, 2, action_cfg)
        .with_reward_done(true)
        .with_object_prior(true);
    let model = FoloOmniModel::new(mcfg.clone(), &mut Rng::seed(502)).unwrap();
    perturb_zero_inits(&model, &mut Rng::seed(503));

    let ac_cfg = OmniActorCriticConfig::for_model(&mcfg)
        .with_hidden_dim(24)
        .with_num_layers(2)
        .with_num_critics(2)
        .with_twohot(SymlogTwoHot::new(21, 10.0).unwrap());
    let train_cfg = OmniRlTrainConfig::default()
        .with_iterations(4)
        .with_batch_size(4)
        .with_imagination_horizon(2)
        .with_amp(true)
        .with_bc_weight(0.1)
        .with_sample(SampleConfig {
            solver: OdeSolver::Euler,
            num_steps: 1,
            cfg_scale: 1.0,
            deterministic_init: true,
            ..SampleConfig::default()
        })
        .with_seed(504)
        .with_device(dev);

    let mut trainer = OmniRlTrainer::new(model, ac_cfg, train_cfg, &loaded.train).unwrap();
    let report = trainer.train().unwrap();
    assert_eq!(report.iterations_completed, 4);
    assert!(report.final_critic_loss.is_finite());
    assert!(report.final_actor_loss.is_finite());
    assert!(report.actor_steps >= 1);
    assert!(report.critic_steps >= 1);
}

/// Finding #6: `prev_n3_tag` provenance & shape validation in `extract_rl_features_from_state` and
/// `extract_rl_features_from_batched_state` (mutating `state.context` or passing to another model).
#[test]
fn prev_n3_provenance_invalidation_on_context_mutation_and_model_swap() {
    let sample_1 = SampleConfig { num_steps: 1, ..SampleConfig::default() };
    let model_a = make_tiny_model(WorldActionConfig::Discrete { num_actions: 3 }, 2, 0, 601);
    let model_b = make_tiny_model(WorldActionConfig::Discrete { num_actions: 3 }, 2, 0, 602);
    let frames = vec![make_test_image(32, 32, 1), make_test_image(32, 32, 7)];

    let mut eng = OmniRolloutEngine::new(model_a.clone_weights().unwrap(), sample_1, 1).unwrap();
    eng.reset_frames(&frames, Some(1)).unwrap();
    let state_a = eng.fork_state();

    // 1. Passing Model A's state (carrying Model A's cached `prev_n3`) to Model B must ignore stale
    // `prev_n3` and match fresh `model_b.extract_perception_context(&state_a.context)` identically!
    let f_b_state = extract_rl_features_from_state(&model_b, &state_a).unwrap();
    let pctx_b = model_b.extract_perception_context(&state_a.context).unwrap();
    let f_b_fresh = extract_rl_features_from_ctx(&pctx_b, None).unwrap();
    assert_close(
        f_b_state.as_tensor(),
        f_b_fresh.as_tensor(),
        1e-5,
        1e-5,
        "cross-model prev_n3 invalidation",
    );

    // 2. Mutating `state_a.context` in place must invalidate `prev_n3_tag.context_version`!
    {
        let _ng = no_grad();
        let replacement = Tensor::randn(state_a.context.dims(), 0.0, 0.5, &mut Rng::seed(603));
        state_a.context.copy_from(&replacement).unwrap();
    }
    let f_mut_state = extract_rl_features_from_state(eng.omni_model(), &state_a).unwrap();
    let pctx_mut = eng.omni_model().extract_perception_context(&state_a.context).unwrap();
    let f_mut_fresh = extract_rl_features_from_ctx(&pctx_mut, None).unwrap();
    assert_close(
        f_mut_state.as_tensor(),
        f_mut_fresh.as_tensor(),
        1e-5,
        1e-5,
        "mutated-context prev_n3 invalidation",
    );

    // 3. Same check for `BatchedOmniState`.
    let mut beng = BatchedOmniRolloutEngine::new(model_a, sample_1, 2, 1).unwrap();
    beng.reset_broadcast(&frames, &[], Some(1)).unwrap();
    let bstate = beng.fork_state();
    {
        let _ng = no_grad();
        let replacement = Tensor::randn(bstate.context.dims(), 0.0, 0.5, &mut Rng::seed(604));
        bstate.context.copy_from(&replacement).unwrap();
    }
    let fb_mut = extract_rl_features_from_batched_state(beng.omni_model(), &bstate, Some(2)).unwrap();
    let bpctx_mut = beng.omni_model().extract_perception_context(&bstate.context).unwrap();
    let fb_fresh = extract_rl_features_from_ctx(&bpctx_mut, None).unwrap();
    assert_close(
        fb_mut.as_tensor(),
        fb_fresh.as_tensor(),
        1e-5,
        1e-5,
        "batched mutated-context prev_n3 invalidation",
    );
}

/// Finding #7: Exact parity between `extract_rl_features_from_ctx` and
/// `extract_rl_features_from_future` when `FuturePyramid` matches `OmniNeckFeatures`, plus
/// channel-width validation on `f5` and `memory`.
#[test]
fn scene_feature_parity_ctx_vs_future_and_channel_width_validation() {
    for mem_ch in [0usize, 8usize] {
        let model = make_tiny_model(WorldActionConfig::Discrete { num_actions: 3 }, 2, mem_ch, 701);
        let ctx = Tensor::randn([2, 6, 32, 32], 0.0, 0.5, &mut Rng::seed(702));
        let mem = (mem_ch > 0).then(|| Tensor::randn([2, mem_ch, 4, 4], 0.0, 0.4, &mut Rng::seed(703)));

        let pctx = model.extract_perception_context(&ctx).unwrap();
        let f_ctx = extract_rl_features_from_ctx(&pctx, mem.as_ref()).unwrap();

        let prev_n3 = pctx.n3.sub(&pctx.delta_n3).unwrap();
        let fp = FuturePyramid { f3: pctx.n3.clone(), f4: pctx.n4.clone(), f5: pctx.n5.clone() };
        let f_fut = extract_rl_features_from_future(&model, &fp, Some(&prev_n3), mem.as_ref()).unwrap();
        assert_eq!(f_ctx.feature_dim(), OmniActorCriticConfig::feature_dim_for_model(model.config()));
        assert_close(f_fut.as_tensor(), f_ctx.as_tensor(), 1e-5, 1e-5, "ctx vs matching future parity");

        // Wrong `f5` channel width must be rejected!
        let bad_fp = FuturePyramid {
            f3: pctx.n3.clone(),
            f4: pctx.n4.clone(),
            f5: Tensor::zeros([2, model.config().scale.spec().neck[2] + 4, 1, 1]),
        };
        assert!(matches!(
            extract_rl_features_from_future(&model, &bad_fp, Some(&prev_n3), mem.as_ref()),
            Err(OmniError::Invalid(_))
        ));

        // Wrong `memory` channel width must be rejected!
        if mem_ch > 0 {
            let bad_mem = Tensor::zeros([2, mem_ch + 4, 4, 4]);
            assert!(matches!(
                extract_rl_features_from_future(&model, &fp, Some(&prev_n3), Some(&bad_mem)),
                Err(OmniError::Invalid(_))
            ));
        }
    }
}

/// Finding #8: `collect_env_episodes` validates `env.action_space()` before resetting and cleanly
/// resizes non-matching resolution `Environment` frames for both Actor and MPC collection paths.
#[test]
fn collect_env_episodes_validates_action_space_and_resizes_mismatched_resolution() {
    let dir = TestDir::new("omni-rl-collect-resize");
    let ds = make_arena_world_ds(&dir, 2, 4, false, 801);
    let mcfg = tiny_arena_model_cfg(2, 0); // 32x32 model
    let model = FoloOmniModel::new(mcfg.clone(), &mut Rng::seed(802)).unwrap();
    perturb_zero_inits(&model, &mut Rng::seed(803));

    let ac_cfg = OmniActorCriticConfig::for_model(&mcfg)
        .with_hidden_dim(24)
        .with_num_layers(1)
        .with_num_critics(2)
        .with_twohot(SymlogTwoHot::new(21, 10.0).unwrap());
    let train_cfg = OmniRlTrainConfig::default()
        .with_iterations(2)
        .with_batch_size(2)
        .with_imagination_horizon(1)
        .with_sample(SampleConfig { num_steps: 1, ..SampleConfig::default() })
        .with_seed(804);
    let mut trainer = OmniRlTrainer::new(model, ac_cfg, train_cfg, ds.as_ref()).unwrap();

    // 1. Mismatched action space (`drive` continuous env vs `arena` discrete trainer) -> Invalid error!
    let mut wrong_env = create_env(
        "drive",
        EnvConfig { resolution: [32, 32], fps: 15.0, max_steps: 4, continuous: Some(true) },
    )
    .unwrap();
    assert!(matches!(
        trainer.collect_env_episodes(wrong_env.as_mut(), 1, 3, true, None),
        Err(OmniError::Invalid(_))
    ));

    // 2. Non-matching resolution (64x64 env vs 32x32 model) succeeds on BOTH Actor and MPC paths!
    let mut hi_res_env = create_env(
        "arena",
        EnvConfig { resolution: [64, 64], fps: 15.0, max_steps: 6, continuous: Some(false) },
    )
    .unwrap();
    let rep_actor = trainer.collect_env_episodes(hi_res_env.as_mut(), 1, 4, false, None).unwrap();
    assert_eq!(rep_actor.episodes_collected, 1);
    assert!(rep_actor.transitions_collected >= 1);

    let pcfg = OmniPlannerConfig::new(
        PlannerConfig {
            kind: PlannerKind::Cem,
            horizon: 1,
            num_samples: 3,
            num_elites: 1,
            iterations: 1,
            seed: 5,
            ..PlannerConfig::default()
        },
        vec![OmniPlanObjective::NeuralReward { weight: 1.0 }],
    );
    let rep_mpc = trainer.collect_env_episodes(hi_res_env.as_mut(), 1, 3, true, Some(&pcfg)).unwrap();
    assert_eq!(rep_mpc.episodes_collected, 1);
    assert_eq!(rep_mpc.total_pool_episodes, 4);

    // Training over the newly collected resized episodes succeeds cleanly.
    let trep = trainer.train_iterations(2).unwrap();
    assert!(trep.final_critic_loss.is_finite());
}

/// Finding #9: Explicit `*_with_actor_critic` takes terminal-value precedence over attached
/// `WorldValueHead`, and symmetrically explicit `*_with_value_head` takes precedence over attached
/// `OmniActorCritic`.
#[test]
fn planner_explicit_override_precedence_both_directions() {
    let sample_1 = SampleConfig {
        solver: OdeSolver::Euler,
        num_steps: 1,
        cfg_scale: 1.0,
        deterministic_init: true,
        ..SampleConfig::default()
    };
    let frames = vec![make_test_image(32, 32, 1), make_test_image(32, 32, 2)];
    let space = ActionSpace::Discrete { names: vec!["a0".into(), "a1".into(), "a2".into()] };
    let model = make_tiny_model(WorldActionConfig::Discrete { num_actions: 3 }, 2, 0, 901);

    let ac_cfg = OmniActorCriticConfig::for_model(model.config())
        .with_hidden_dim(16)
        .with_num_layers(1)
        .with_num_critics(2)
        .with_twohot(SymlogTwoHot::new(21, 10.0).unwrap());
    let ac = OmniActorCritic::new(ac_cfg, &mut Rng::seed(902)).unwrap();
    {
        let _ng = no_grad();
        for nt in ac.critics.named_tensors() {
            if nt.name.ends_with(".out.bias") {
                let mut b = vec![0.0f32; nt.tensor.numel()];
                *b.last_mut().unwrap() = 4.0; // V_ac >> 0
                nt.tensor.copy_from(&Tensor::from_vec(b, nt.tensor.dims()).unwrap()).unwrap();
            }
        }
    }
    ac.eval();

    // Zero-init WorldValueHead -> V_vh == 0.0.
    let vh = WorldValueHead::new(
        WorldValueHeadConfig::new(3).with_channels(vec![8]).with_hidden_dim(16).with_groups(4),
        &mut Rng::seed(903),
    )
    .unwrap();
    vh.eval();

    let mut single_eng = OmniRolloutEngine::new(model.clone_weights().unwrap(), sample_1, 1).unwrap();
    single_eng.reset_frames(&frames, Some(1)).unwrap();
    let state = single_eng.fork_state();

    let pcfg = OmniPlannerConfig::new(
        PlannerConfig { kind: PlannerKind::Exhaustive, horizon: 1, seed: 7, ..PlannerConfig::default() },
        vec![OmniPlanObjective::NeuralReward { weight: 1.0 }],
    );

    // 1. Attached `vh` (V=0), explicit `*_with_actor_critic` (V > 0) -> AC MUST take precedence!
    let mut p_with_vh =
        OmniPlanner::new(model.clone_weights().unwrap(), sample_1, space.clone(), pcfg.clone())
            .unwrap()
            .with_value_head(vh.clone_weights().unwrap())
            .unwrap();
    let r_vh_frames = p_with_vh.plan_from_context_frames(&frames).unwrap();
    let r_ac_frames = p_with_vh.plan_from_context_frames_with_actor_critic(&frames, &[], &ac).unwrap();
    assert!(
        r_ac_frames.expected_return > r_vh_frames.expected_return + 0.5,
        "explicit context_frames_with_actor_critic must override attached value_head: vh={}, ac={}",
        r_vh_frames.expected_return,
        r_ac_frames.expected_return
    );
    let r_vh_state = p_with_vh.plan_from_state(&state).unwrap();
    let r_ac_state = p_with_vh.plan_from_state_with_actor_critic(&state, &ac).unwrap();
    assert!(
        r_ac_state.expected_return > r_vh_state.expected_return + 0.5,
        "explicit state_with_actor_critic must override attached value_head: vh={}, ac={}",
        r_vh_state.expected_return,
        r_ac_state.expected_return
    );

    // 2. Attached `ac` (V > 0), explicit `*_with_value_head` (V = 0) -> VH MUST take precedence!
    let mut p_with_ac =
        OmniPlanner::new(model, sample_1, space, pcfg).unwrap().with_actor_critic(ac).unwrap();
    let r_ac_only = p_with_ac.plan_from_state(&state).unwrap();
    let r_vh_override = p_with_ac.plan_from_state_with_value_head(&state, &vh).unwrap();
    assert!(
        r_ac_only.expected_return > r_vh_override.expected_return + 0.5,
        "explicit state_with_value_head must override attached actor_critic: ac={}, vh={}",
        r_ac_only.expected_return,
        r_vh_override.expected_return
    );
}

/// Finding #10: `.folo` RL loader rejects any non-finite (`NaN`, `+Inf`, `-Inf`) tensor in both
/// byte-based (`load_omni_actor_critic_from_bytes`) and disk (`load_omni_actor_critic`) entry points.
#[test]
fn omni_rl_loader_rejects_non_finite_parameters_bytes_and_disk() {
    let dir = TestDir::new("omni-rl-nan-io");
    let space = ActionSpace::Discrete { names: vec!["a0".into(), "a1".into(), "a2".into()] };
    let cfg = OmniActorCriticConfig {
        feature_dim: 16,
        action: WorldActionConfig::Discrete { num_actions: 3 },
        hidden_dim: 16,
        num_layers: 1,
        num_critics: 2,
        ..OmniActorCriticConfig::default()
    };

    for (tag, bad_val) in [("nan", f32::NAN), ("pos_inf", f32::INFINITY), ("neg_inf", f32::NEG_INFINITY)] {
        let model = OmniActorCritic::new(cfg.clone(), &mut Rng::seed(1001)).unwrap();
        {
            let _ng = no_grad();
            let p = &model.actor.named_tensors()[0].tensor;
            let mut vals = p.to_vec::<f32>().unwrap();
            vals[0] = bad_val;
            p.copy_from(&Tensor::from_vec(vals, p.dims()).unwrap()).unwrap();
        }
        let bytes = write_omni_actor_critic_to_bytes(&model, &space, None).unwrap();
        assert!(
            matches!(load_omni_actor_critic_from_bytes(bytes, Device::Cpu), Err(OmniError::Invalid(_))),
            "bytes loader must reject {tag} parameter"
        );
        let path = dir.path().join(format!("bad_{tag}.folo"));
        save_omni_actor_critic(&path, &model, &space, None).unwrap();
        assert!(
            matches!(load_omni_actor_critic(&path, Device::Cpu), Err(OmniError::Invalid(_))),
            "disk loader must reject {tag} parameter"
        );
    }
}

/// Findings #11 & #12a: Parent-level actor reuse gives exact parity between in-place and chunked
/// policy-guided `BeamSearch`, and survival weighting prevents dead branches (`surv = 0`) from
/// accumulating positive continuous log-density.
#[test]
fn beam_search_parent_reuse_in_place_vs_chunked_parity_and_survival_weighted_prior() {
    let sample_1 = SampleConfig {
        solver: OdeSolver::Euler,
        num_steps: 1,
        cfg_scale: 1.0,
        deterministic_init: true,
        ..SampleConfig::default()
    };
    let frames = vec![make_test_image(32, 32, 2), make_test_image(32, 32, 5)];

    // 1. In-place vs chunked BeamSearch exact parity (continuous with policy hints + policy prior).
    let cont_space = ActionSpace::Continuous {
        dim: 2,
        low: vec![-1.0, -1.0],
        high: vec![1.0, 1.0],
        names: vec!["x".into(), "y".into()],
    };
    let cont_model = make_tiny_model(WorldActionConfig::Continuous { dim: 2 }, 2, 0, 1101);
    let cont_ac = OmniActorCritic::new(
        OmniActorCriticConfig::for_model(cont_model.config()).with_hidden_dim(16).with_num_layers(1),
        &mut Rng::seed(1102),
    )
    .unwrap();
    cont_ac.eval();

    let beam_cfg = OmniPlannerConfig::new(
        PlannerConfig {
            kind: PlannerKind::BeamSearch,
            horizon: 2,
            beam_width: 2,
            continuous_branch_factor: 3,
            noise_mode: BatchedNoiseMode::Shared,
            seed: 42,
            ..PlannerConfig::default()
        },
        vec![OmniPlanObjective::NeuralReward { weight: 1.0 }],
    )
    .with_policy_prior_weight(0.25)
    .with_value_weight(1.0);

    let eng_fast =
        BatchedOmniRolloutEngine::new(cont_model.clone_weights().unwrap(), sample_1, 6, 42).unwrap();
    let eng_chunked = BatchedOmniRolloutEngine::new(cont_model, sample_1, 2, 42).unwrap();
    let mut p_fast = OmniPlanner::from_engine(eng_fast, cont_space.clone(), beam_cfg.clone())
        .unwrap()
        .with_actor_critic(cont_ac.clone_weights().unwrap())
        .unwrap();
    let mut p_chunked = OmniPlanner::from_engine(eng_chunked, cont_space.clone(), beam_cfg)
        .unwrap()
        .with_actor_critic(cont_ac)
        .unwrap();

    let r_fast = p_fast.plan_from_context_frames(&frames).unwrap();
    let r_chunked = p_chunked.plan_from_context_frames(&frames).unwrap();
    assert_eq!(r_fast.action_sequence, r_chunked.action_sequence);
    assert!(
        (r_fast.expected_return - r_chunked.expected_return).abs() < 1e-4,
        "in-place ({}) vs chunked ({}) beam return mismatch",
        r_fast.expected_return,
        r_chunked.expected_return
    );

    // 2. Survival weighting on policy prior: dead branch (`surv = 0` after step 0) must not beat
    // an alive branch by accumulating positive continuous log-density at step 1!
    let mcfg =
        OmniModelConfig::new(OmniScale::TinyTest, [32, 32], 2, 1, WorldActionConfig::Continuous { dim: 1 })
            .with_reward_done(true)
            .with_object_prior(true);
    let dead_model = FoloOmniModel::new(mcfg.clone(), &mut Rng::seed(1105)).unwrap();
    {
        let _ng = no_grad();
        let params: std::collections::HashMap<String, Tensor> =
            dead_model.named_parameters().into_iter().collect();
        // Zero reward_out so all step rewards = 0.0.
        if let Some(rw) = params.get("dynamics.reward_done_head.reward_out.weight") {
            rw.copy_from(&Tensor::zeros(rw.dims())).unwrap();
        }
        if let Some(rb) = params.get("dynamics.reward_done_head.reward_out.bias") {
            rb.copy_from(&Tensor::zeros(rb.dims())).unwrap();
        }
        // Route continuous action[0] straight through `cond_embed` -> `fc1[0]` -> `done_out`:
        // action > 0 => done_logit >> running_logit (dies at step 0, surv_1 ≈ 0);
        // action < 0 => running_logit >> done_logit (stays alive, surv_1 ≈ 1).
        for zero_name in [
            "dynamics.cond_embed.time_fc2.weight",
            "dynamics.cond_embed.time_fc2.bias",
            "dynamics.cond_embed.tau_fc2.weight",
            "dynamics.cond_embed.tau_fc2.bias",
            "dynamics.cond_embed.action.fc1.bias",
            "dynamics.cond_embed.action.fc2.bias",
            "dynamics.cond_embed.out_fc1.bias",
            "dynamics.cond_embed.out_fc2.bias",
            "dynamics.reward_done_head.fc1.bias",
        ] {
            if let Some(p) = params.get(zero_name) {
                p.copy_from(&Tensor::zeros(p.dims())).unwrap();
            }
        }
        if let Some(w_t) = params.get("dynamics.cond_embed.action.fc1.weight") {
            let mut w = vec![0.0f32; w_t.numel()];
            w[0] = 20.0; // row 0 reads action[0] -> gelu(20 * a) > 0 iff a > 0
            w_t.copy_from(&Tensor::from_vec(w, w_t.dims()).unwrap()).unwrap();
        }
        for pass_name in [
            "dynamics.cond_embed.action.fc2.weight",
            "dynamics.cond_embed.out_fc1.weight",
            "dynamics.cond_embed.out_fc2.weight",
        ] {
            if let Some(w_t) = params.get(pass_name) {
                let mut w = vec![0.0f32; w_t.numel()];
                w[0] = 1.0; // pass channel 0 straight through
                w_t.copy_from(&Tensor::from_vec(w, w_t.dims()).unwrap()).unwrap();
            }
        }
        if let Some(fc1_w) = params.get("dynamics.reward_done_head.fc1.weight") {
            let [out_d, in_d] = [fc1_w.dims()[0], fc1_w.dims()[1]];
            let mid_dim = mcfg.scale.spec().dynamics[3];
            let out_dim = mcfg.scale.spec().dynamics[0];
            let cond_offset = 2 * mid_dim + 2 * out_dim;
            let mut w = vec![0.0f32; out_d * in_d];
            w[cond_offset] = 1.0; // row 0 reads cond[0]
            fc1_w.copy_from(&Tensor::from_vec(w, [out_d, in_d]).unwrap()).unwrap();
        }
        if let Some(dw) = params.get("dynamics.reward_done_head.done_out.weight") {
            let [r, c] = [dw.dims()[0], dw.dims()[1]];
            let mut w = vec![0.0f32; r * c];
            w[0] = -40.0; // running logit drops when action > 0
            w[c] = 40.0; // done logit spikes when action > 0
            dw.copy_from(&Tensor::from_vec(w, [r, c]).unwrap()).unwrap();
        }
        if let Some(db) = params.get("dynamics.reward_done_head.done_out.bias") {
            // Default alive (+10 running, -10 done) when action <= 0!
            db.copy_from(&Tensor::from_vec(vec![10.0f32, -10.0], [2]).unwrap()).unwrap();
        }
    }
    dead_model.eval();

    let s1 = ActionSpace::Continuous { dim: 1, low: vec![-1.0], high: vec![1.0], names: vec!["x".into()] };
    let narrow_ac = OmniActorCritic::new(
        OmniActorCriticConfig::for_model(&mcfg)
            .with_hidden_dim(16)
            .with_num_layers(1)
            .with_log_std_bounds(-5.0, 2.0),
        &mut Rng::seed(1106),
    )
    .unwrap();
    {
        let _ng = no_grad();
        for nt in narrow_ac.actor.named_tensors() {
            if nt.name == "mean_out.weight" || nt.name == "log_std_out.weight" {
                nt.tensor.copy_from(&Tensor::zeros(nt.tensor.dims())).unwrap();
            } else if nt.name == "mean_out.bias" {
                // Slightly positive mean (+0.05 -> dies at step 0), while nearby negative action stays alive.
                nt.tensor.copy_from(&Tensor::from_vec(vec![0.05f32], [1]).unwrap()).unwrap();
            } else if nt.name == "log_std_out.bias" {
                // Narrow std (exp(-2) ≈ 0.135) -> positive continuous log-density (~ +1.08 at mean).
                nt.tensor.copy_from(&Tensor::from_vec(vec![-2.0f32], [1]).unwrap()).unwrap();
            }
        }
    }
    narrow_ac.eval();

    let make_cfg = |survival_weighting: bool| {
        OmniPlannerConfig::new(
            PlannerConfig {
                kind: PlannerKind::BeamSearch,
                horizon: 2,
                beam_width: 4,
                continuous_branch_factor: 6,
                init_std: 0.25,
                terminal_penalty: 0.0,
                survival_weighting,
                noise_mode: BatchedNoiseMode::Shared,
                seed: 9,
                ..PlannerConfig::default()
            },
            vec![OmniPlanObjective::NeuralReward { weight: 1.0 }],
        )
        .with_policy_prior_weight(1.0)
        .with_value_weight(0.0)
    };
    let img0 = [make_test_image(32, 32, 0)];
    let mut p_unsurv =
        OmniPlanner::new(dead_model.clone_weights().unwrap(), sample_1, s1.clone(), make_cfg(false))
            .unwrap()
            .with_actor_critic(narrow_ac.clone_weights().unwrap())
            .unwrap();
    let res_unsurv = p_unsurv.plan_from_context_frames(&img0).unwrap();

    let mut p_surv = OmniPlanner::new(dead_model, sample_1, s1, make_cfg(true))
        .unwrap()
        .with_actor_critic(narrow_ac)
        .unwrap();
    let res_surv = p_surv.plan_from_context_frames(&img0).unwrap();

    let Action::Continuous(ref a_unsurv) = res_unsurv.best_action else {
        panic!("expected continuous action");
    };
    let Action::Continuous(ref a_surv) = res_surv.best_action else {
        panic!("expected continuous action");
    };
    // Without survival weighting, the dead center action (+0.05) wins on raw log-density.
    // With survival weighting, dead branches get 0.0 step-1 prior so an alive negative action wins!
    assert!(
        a_unsurv[0] > 0.0,
        "without survival_weighting, dead positive action should win on step-0+1 density, got {:?}",
        a_unsurv
    );
    assert!(
        a_surv[0] < 0.0,
        "with survival_weighting, alive negative action must beat dead branch, got {:?}",
        a_surv
    );
}

/// Finding #12b: `ReturnNormalizer::validate` and `update` must reject EMA spans whose difference
/// `(f64::from(ema_hi) - f64::from(ema_lo)) as f32` overflows `f32`.
#[test]
fn return_normalizer_rejects_overflowing_ema_span() {
    let bad = ReturnNormalizer {
        ema_lo: -3.0e38,
        ema_hi: 3.0e38,
        initialized: true,
        ..ReturnNormalizer::default()
    };
    assert!(matches!(bad.validate(), Err(OmniError::Invalid(_))));

    // Uninitialized update overflowing f32 span must fail without mutating state.
    let mut fresh = ReturnNormalizer::new(0.9, 1.0).unwrap();
    assert!(matches!(fresh.update(&[-3.0e38, 3.0e38]), Err(OmniError::Invalid(_))));
    assert!(!fresh.initialized);

    // Initialized update whose EMA blend still overflows f32 span must fail transactionally.
    let mut norm = ReturnNormalizer::new(0.1, 1.0).unwrap();
    norm.update(&[-10.0, 10.0]).unwrap();
    let prev = norm.clone();
    assert!(matches!(norm.update(&[-3.0e38, 3.0e38]), Err(OmniError::Invalid(_))));
    assert_eq!(norm, prev);
}
