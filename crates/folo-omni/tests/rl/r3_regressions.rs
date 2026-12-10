//! Regression tests for PR #1009 dual-review findings:
//! 1. F16 frozen world model works cleanly in `OmniRlTrainer` for both `LegacyPool` and
//!    `GeoSpatial + Q-critic` with `use_future_pyramid_features` both `true` and `false`.
//! 2. Degenerate `SimNorm` (`hidden_dim == simnorm_groups`, width `v = 1`), zero dims, and
//!    non-float inputs are rejected cleanly, along with `ppo_epochs > 1 && ppo_clip_eps == 0.0`
//!    and `b == 0` in `gather_action_q_logits`.
//! 3. `use_future_pyramid_features` with `context_len >= 2` and `object_prior = false` seeds
//!    `prev_future_f3` from `n3(s_0)` so `delta_n3` at `h = 1` is non-zero.
//! 4. Epistemic curiosity bonus is gated by `step_alives` (zero on terminal transitions).
//! 5. Q-critic root PER priority uses `|G_0 - Q_target(s_0, a_0)|` rather than `V_target(s_0)`.
//! 6. `GeoSpatial` clamps negative synthetic `s3` maxima (`m >= 0.0`) and caches constant
//!    coordinate grids / pairwise indices across repeated calls & GPU `release_memory()`.
//! 7. `.folo` (`omni-rl`) v1/v2 spec version semantics: legacy writes `spec == 1`, v2 fields
//!    bump to `spec == 2`, loader accepts both `1` and `2`, and rejects invalid spec combinations.

use folo_api::OmniPlanObjective;
use folo_core::rng::Rng;
use folo_core::{DType, Device, Tensor, no_grad};
use folo_data::world::{ActionSpace, DoneFlag};
use folo_nn::Module;
use folo_world::{OdeSolver, SampleConfig, SymlogTwoHot, WorldActionConfig};

use folo_omni::rl::{OmniRlFeatureMode, extract_rl_features_from_ctx_mode, simnorm};
use folo_omni::{
    FoloOmniModel, OMNI_RL_FAMILY, OMNI_RL_FORMAT_SPEC, OmniActorCritic, OmniActorCriticConfig,
    OmniActorCriticMeta, OmniModelConfig, OmniPerceptionContext, OmniRlEpisode, OmniRlTrainConfig,
    OmniRlTrainer, OmniScale, ReturnNormalizer, load_omni_actor_critic_from_bytes,
    write_omni_actor_critic_to_bytes,
};

use super::{assert_close, gpu, perturb_zero_inits};

fn make_synthetic_episode(frames: usize, num_actions: usize, val: f32) -> OmniRlEpisode {
    let t_len = frames - 1;
    OmniRlEpisode {
        num_frames: frames,
        frame_shape: [3, 32, 32],
        frames: vec![val; frames * 3 * 32 * 32],
        actions_discrete: (0..t_len).map(|i| (i % num_actions) as u32).collect(),
        actions_continuous: Vec::new(),
        rewards: Some(vec![0.5f32; t_len]),
        dones: vec![DoneFlag::Running; t_len],
    }
}

/// BLOCKING 1: Frozen `F16` `FoloOmniModel` on an F16-capable GPU must work in `OmniRlTrainer`
/// without `Tensor::cat` dtype mismatch (`F32` cached root vs `F16` imagined steps) across BOTH
/// `LegacyPool` and `GeoSpatial + Q-critic` and BOTH `use_future_pyramid_features = false` and `true`.
#[test]
fn f16_frozen_world_model_trainer_legacy_and_geospatial_q() {
    let Some(dev) = gpu() else {
        return;
    };
    if !folo_core::backend::computes_f16(dev) {
        eprintln!("note: skipping F16 world model RL test, GPU lacks shader_f16");
        return;
    }

    let mcfg = OmniModelConfig::new(
        OmniScale::TinyTest,
        [32, 32],
        2,
        2,
        WorldActionConfig::Discrete { num_actions: 3 },
    )
    .with_class_names(vec!["player".into(), "star".into()])
    .with_reward_done(true)
    .with_object_prior(true);
    let space = ActionSpace::Discrete { names: vec!["a0".into(), "a1".into(), "a2".into()] };
    let ep = make_synthetic_episode(4, 3, 0.2);

    for (is_geo_q, use_fp) in [(false, false), (false, true), (true, false), (true, true)] {
        let mut rng = Rng::seed(9101);
        let mut model = FoloOmniModel::new(mcfg.clone(), &mut rng).unwrap();
        perturb_zero_inits(&model, &mut rng);
        model.to_dtype(DType::F16).unwrap();
        assert_eq!(model.weight_dtype(), DType::F16);

        let ac_cfg = if is_geo_q {
            OmniActorCriticConfig::sota_for_model(&mcfg)
                .with_hidden_dim(24)
                .with_num_layers(1)
                .with_num_critics(2)
                .with_simnorm_groups(4)
                .with_twohot(SymlogTwoHot::new(21, 10.0).unwrap())
        } else {
            OmniActorCriticConfig::for_model(&mcfg)
                .with_hidden_dim(24)
                .with_num_layers(1)
                .with_num_critics(2)
                .with_twohot(SymlogTwoHot::new(21, 10.0).unwrap())
        };
        let ac = OmniActorCritic::new(ac_cfg, &mut Rng::seed(9102)).unwrap();

        let train_cfg = OmniRlTrainConfig::sota()
            .with_iterations(2)
            .with_batch_size(2)
            .with_imagination_horizon(2)
            .with_use_future_pyramid_features(use_fp)
            .with_sample(SampleConfig {
                solver: OdeSolver::Euler,
                num_steps: 1,
                cfg_scale: 1.0,
                deterministic_init: true,
                ..SampleConfig::default()
            })
            .with_seed(9103)
            .with_device(dev);

        let mut trainer =
            OmniRlTrainer::from_episodes(model, ac, space.clone(), train_cfg, vec![ep.clone()]).unwrap();
        let rep = trainer.train().unwrap();
        assert_eq!(rep.iterations_completed, 2);
        assert!(
            rep.final_critic_loss.is_finite() && rep.final_actor_loss.is_finite(),
            "F16 world model failed for dev={dev:?}, geo_q={is_geo_q}, use_fp={use_fp}: {rep:?}"
        );
    }
}

/// BLOCKING 2 + NITs: Degenerate `SimNorm` (`v == 1`), empty dims, non-float inputs, unguarded
/// multi-epoch `ppo_epochs > 1 && ppo_clip_eps == 0.0`, and `b == 0` in `gather_action_q_logits`.
#[test]
fn simnorm_and_config_validation_reject_degenerate_inputs() {
    // 1. Degenerate `hidden_dim == simnorm_groups` (simplex width v = 1) must fail config validate().
    let bad_cfg = OmniActorCriticConfig::default().with_hidden_dim(8).with_simnorm_groups(8);
    assert!(bad_cfg.validate().is_err(), "v = 1 SimNorm must be rejected");
    let ok_cfg = OmniActorCriticConfig::default().with_hidden_dim(8).with_simnorm_groups(4);
    assert!(ok_cfg.validate().is_ok(), "v = 2 SimNorm must be accepted");

    // 2. Direct `simnorm` guards: v = 1, d = 0, b = 0, non-float, non-divisible.
    let x = Tensor::randn([2, 8], 0.0, 1.0, &mut Rng::seed(9201));
    assert!(simnorm(&x, 8).is_err(), "simnorm(x, d) with v = 1 must error");
    assert!(simnorm(&x, 3).is_err(), "non-divisible groups must error");
    assert!(simnorm(&Tensor::zeros([2, 0]), 4).is_err(), "d == 0 must error");
    assert!(simnorm(&Tensor::zeros([0, 8]), 4).is_err(), "b == 0 must error");
    let int_t = Tensor::from_vec(vec![1u32; 8], [2, 4]).unwrap();
    assert!(simnorm(&int_t, 2).is_err(), "non-float input must error");
    // Disabled groups == 0 passthrough remains valid.
    assert!(simnorm(&x, 0).is_ok());

    // 3. Unguarded multi-epoch REINFORCE (`ppo_epochs > 1 && ppo_clip_eps == 0.0`) rejected.
    assert!(OmniRlTrainConfig::default().with_ppo(2, 0.0).validate().is_err());
    assert!(OmniRlTrainConfig::default().with_ppo(2, 0.2).validate().is_ok());
    assert!(OmniRlTrainConfig::default().with_ppo(1, 0.0).validate().is_ok());

    // 4. `gather_action_q_logits` rejects `b == 0`.
    let q_cfg = OmniActorCriticConfig {
        feature_dim: 8,
        action: WorldActionConfig::Discrete { num_actions: 3 },
        hidden_dim: 16,
        num_layers: 1,
        num_critics: 1,
        twohot: SymlogTwoHot::new(15, 8.0).unwrap(),
        use_q_critic: true,
        ..OmniActorCriticConfig::default()
    };
    let ac = OmniActorCritic::new(q_cfg, &mut Rng::seed(9202)).unwrap();
    let empty_q = Tensor::zeros([0, 3, 15]);
    let empty_idx = Tensor::from_vec(Vec::<u32>::new(), [0, 1]).unwrap();
    assert!(ac.gather_action_q_logits(&empty_q, &empty_idx).is_err(), "b == 0 must error");
}

/// SHOULD-FIX 3: When `use_future_pyramid_features == true`, `context_len >= 2`, and
/// `object_prior == false`, `OmniRlTrainer` seeds `prev_future_f3` from `n3(s_0)` before `h = 0`
/// so `delta_n3` at `h = 1` is non-zero and training completes cleanly.
#[test]
fn future_pyramid_h1_delta_n3_seeded_without_object_prior() {
    let mcfg = OmniModelConfig::new(
        OmniScale::TinyTest,
        [32, 32],
        2,
        2,
        WorldActionConfig::Discrete { num_actions: 3 },
    )
    .with_class_names(vec!["a".into(), "b".into()])
    .with_reward_done(true)
    .with_object_prior(false);
    let mut rng = Rng::seed(9301);
    let model = FoloOmniModel::new(mcfg.clone(), &mut rng).unwrap();
    perturb_zero_inits(&model, &mut rng);
    assert!(model.object_prior.is_none());

    let ac_cfg = OmniActorCriticConfig::sota_for_model(&mcfg)
        .with_hidden_dim(24)
        .with_num_layers(1)
        .with_num_critics(2)
        .with_simnorm_groups(4)
        .with_twohot(SymlogTwoHot::new(21, 10.0).unwrap());
    let ac = OmniActorCritic::new(ac_cfg, &mut Rng::seed(9302)).unwrap();
    let space = ActionSpace::Discrete { names: vec!["a0".into(), "a1".into(), "a2".into()] };
    let ep = make_synthetic_episode(4, 3, 0.3);

    let train_cfg = OmniRlTrainConfig::sota()
        .with_iterations(2)
        .with_batch_size(2)
        .with_imagination_horizon(2)
        .with_use_future_pyramid_features(true)
        .with_sample(SampleConfig {
            solver: OdeSolver::Euler,
            num_steps: 1,
            cfg_scale: 1.0,
            deterministic_init: true,
            ..SampleConfig::default()
        })
        .with_seed(9303);

    let mut trainer = OmniRlTrainer::from_episodes(model, ac, space, train_cfg, vec![ep]).unwrap();
    let rep = trainer.train().unwrap();
    assert_eq!(rep.iterations_completed, 2);
    assert!(rep.final_critic_loss.is_finite());
    assert!(rep.final_actor_loss.is_finite());
}

/// SHOULD-FIX 5: Epistemic curiosity bonus must be multiplied by `step_alives` so terminal
/// transitions (`alive ≈ 0`) earn zero curiosity reward while alive transitions earn positive bonus.
#[test]
fn epistemic_curiosity_gated_by_step_alives_zero_on_terminal() {
    let mcfg = OmniModelConfig::new(
        OmniScale::TinyTest,
        [32, 32],
        2,
        1,
        WorldActionConfig::Discrete { num_actions: 2 },
    )
    .with_class_names(vec!["a".into(), "b".into()])
    .with_reward_done(true)
    .with_object_prior(true);

    let build_model_with_done = |done_bias: [f32; 2]| -> FoloOmniModel {
        let model = FoloOmniModel::new(mcfg.clone(), &mut Rng::seed(9501)).unwrap();
        let _ng = no_grad();
        let params: std::collections::HashMap<String, Tensor> =
            model.named_parameters().into_iter().collect();
        for name in [
            "dynamics.reward_done_head.reward_out.weight",
            "dynamics.reward_done_head.reward_out.bias",
            "dynamics.reward_done_head.done_out.weight",
        ] {
            if let Some(p) = params.get(name) {
                p.copy_from(&Tensor::zeros(p.dims())).unwrap();
            }
        }
        let db = params.get("dynamics.reward_done_head.done_out.bias").unwrap();
        db.copy_from(&Tensor::from_vec(done_bias.to_vec(), db.dims()).unwrap()).unwrap();
        model
    };

    let ac_cfg = OmniActorCriticConfig::for_model(&mcfg)
        .with_hidden_dim(16)
        .with_num_layers(1)
        .with_num_critics(2)
        .with_twohot(SymlogTwoHot::new(21, 10.0).unwrap());
    let ac = OmniActorCritic::new(ac_cfg, &mut Rng::seed(9502)).unwrap();
    {
        let _ng = no_grad();
        for nt in ac.critics.named_tensors() {
            if nt.name == "0.out.bias" {
                let mut b = vec![0.0f32; nt.tensor.numel()];
                *b.last_mut().unwrap() = 5.0;
                nt.tensor.copy_from(&Tensor::from_vec(b, nt.tensor.dims()).unwrap()).unwrap();
            } else if nt.name == "1.out.bias" {
                let mut b = vec![0.0f32; nt.tensor.numel()];
                b[0] = 5.0;
                nt.tensor.copy_from(&Tensor::from_vec(b, nt.tensor.dims()).unwrap()).unwrap();
            }
        }
    }

    let space = ActionSpace::Discrete { names: vec!["a0".into(), "a1".into()] };
    let ep = make_synthetic_episode(3, 2, 0.1);
    let tcfg = OmniRlTrainConfig::default()
        .with_iterations(1)
        .with_batch_size(2)
        .with_imagination_horizon(1)
        .with_td_lambda(0.0, 0.0)
        .with_offline_critic_weight(0.0)
        .with_curiosity_beta(0.5)
        .with_sample(SampleConfig {
            solver: OdeSolver::Euler,
            num_steps: 1,
            cfg_scale: 1.0,
            deterministic_init: true,
            ..SampleConfig::default()
        })
        .with_seed(9503);

    // Terminal transition (`done_logits = [-20, +20]` => `alive ≈ 0`): curiosity bonus must be ~0!
    let mut tr_term = OmniRlTrainer::from_episodes(
        build_model_with_done([-20.0, 20.0]),
        ac.clone_weights().unwrap(),
        space.clone(),
        tcfg.clone(),
        vec![ep.clone()],
    )
    .unwrap();
    let rep_term = tr_term.train().unwrap();
    assert!(
        rep_term.mean_imagined_returns[0].abs() < 1e-3,
        "terminal transition must get ~0 curiosity bonus, got {}",
        rep_term.mean_imagined_returns[0]
    );

    // Running transition (`done_logits = [+20, -20]` => `alive ≈ 1`): curiosity bonus must be > 0.2!
    let mut tr_alive =
        OmniRlTrainer::from_episodes(build_model_with_done([20.0, -20.0]), ac, space, tcfg, vec![ep])
            .unwrap();
    let rep_alive = tr_alive.train().unwrap();
    assert!(
        rep_alive.mean_imagined_returns[0] > 0.2,
        "alive transition must earn positive curiosity bonus, got {}",
        rep_alive.mean_imagined_returns[0]
    );
}

/// SHOULD-FIX 6B: When `use_q_critic == true`, root PER TD error must use `|G_0 - Q_target(s_0, a_0)|`
/// rather than `|G_0 - V_target(s_0)|`.
#[test]
fn q_critic_root_per_uses_action_q_target_not_state_v_target() {
    let mcfg = OmniModelConfig::new(
        OmniScale::TinyTest,
        [32, 32],
        2,
        1,
        WorldActionConfig::Discrete { num_actions: 2 },
    )
    .with_class_names(vec!["a".into(), "b".into()])
    .with_reward_done(true)
    .with_object_prior(true);
    let model = FoloOmniModel::new(mcfg.clone(), &mut Rng::seed(9601)).unwrap();
    {
        let _ng = no_grad();
        let params: std::collections::HashMap<String, Tensor> =
            model.named_parameters().into_iter().collect();
        for name in
            ["dynamics.reward_done_head.reward_out.weight", "dynamics.reward_done_head.reward_out.bias"]
        {
            if let Some(p) = params.get(name) {
                p.copy_from(&Tensor::zeros(p.dims())).unwrap();
            }
        }
    }

    let ac_cfg = OmniActorCriticConfig::for_model(&mcfg)
        .with_hidden_dim(16)
        .with_num_layers(1)
        .with_num_critics(1)
        .with_q_critic(true)
        .with_twohot(SymlogTwoHot::new(21, 5.0).unwrap());
    let ac = OmniActorCritic::new(ac_cfg, &mut Rng::seed(9602)).unwrap();
    {
        let _ng = no_grad();
        // Zero actor output -> exact uniform policy pi = [0.5, 0.5].
        for nt in ac.actor.named_tensors() {
            if nt.name == "out.weight" || nt.name == "out.bias" {
                nt.tensor.copy_from(&Tensor::zeros(nt.tensor.dims())).unwrap();
            }
        }
        // Set target Q-critic so Q_target(s, 0) >> +2 and Q_target(s, 1) << -2 symmetrically,
        // meaning V_target(s) = 0.5 * Q(s,0) + 0.5 * Q(s,1) == 0.0 identically!
        for nt in ac.active_target_critics_module().named_tensors() {
            if nt.name == "0.out.bias" {
                let mut b = vec![0.0f32; 2 * 21];
                b[20] = 8.0; // action 0 -> strong positive Q
                b[21] = 8.0; // action 1 -> strong negative Q (exact opposite)
                nt.tensor.copy_from(&Tensor::from_vec(b, nt.tensor.dims()).unwrap()).unwrap();
            }
        }
    }

    let space = ActionSpace::Discrete { names: vec!["a0".into(), "a1".into()] };
    let ep = make_synthetic_episode(3, 2, 0.0);
    let mut tcfg = OmniRlTrainConfig::default()
        .with_iterations(1)
        .with_batch_size(2)
        .with_imagination_horizon(1)
        .with_td_lambda(0.0, 0.0)
        .with_offline_critic_weight(0.0)
        .with_prioritized_replay_alpha(0.6)
        .with_objectives(vec![OmniPlanObjective::NeuralReward { weight: 1.0 }])
        .with_sample(SampleConfig {
            solver: OdeSolver::Euler,
            num_steps: 1,
            cfg_scale: 1.0,
            deterministic_init: true,
            ..SampleConfig::default()
        })
        .with_seed(9603);
    tcfg.critic_slow_reg = 0.0; // Explicitly verify root Q-TD works even when critic_slow_reg == 0!

    let mut trainer = OmniRlTrainer::from_episodes(model, ac, space, tcfg, vec![ep]).unwrap();
    trainer.train().unwrap();
    let prio = trainer.episode_priorities()[0];
    // Under V-error (|0 - 0| = 0), EMA priority would have dropped below 1.0 (to ~0.25..0.5).
    // Under Q-error (|0 - Q_target(s_0, a_0)| >> 2), EMA priority rises strictly above 2.0!
    assert!(
        prio > 2.0,
        "Q-critic root PER must use |G_0 - Q_target(s_0, a_0)| (> 2.0), not |G_0 - V_target(s_0)| (~0); got {prio}"
    );
}

/// SHOULD-FIX 8C + 9e: `GeoSpatial` clamps negative synthetic `s3` maxima (`m >= 0.0`) and
/// cached coordinate grids / pairwise indices remain bit-identical across repeated calls and
/// GPU `release_memory()`.
#[test]
fn geospatial_clamps_negative_s3_and_caches_grids_across_gpu_release_memory() {
    let n3 = Tensor::zeros([1, 2, 4, 4]);
    let s3_neg = Tensor::full([1, 3, 4, 4], -0.5);
    let dn3 = Tensor::zeros([1, 2, 4, 4]);
    let n5 = Tensor::zeros([1, 2, 2, 2]);
    let ctx = OmniPerceptionContext {
        n4: n3.clone(),
        s4: s3_neg.clone(),
        s5: s3_neg.clone(),
        scene_vec: Tensor::zeros([1, 4]),
        n3,
        n5,
        s3: s3_neg,
        delta_n3: dn3,
    };
    let f = extract_rl_features_from_ctx_mode(&ctx, None, OmniRlFeatureMode::GeoSpatial).unwrap();
    let vals = f.as_tensor().to_vec::<f32>().unwrap();
    // LegacyPool dim = 3*2 + 2*3 + 2*2 = 16. Moments [mu_x(3), mu_y(3), sigma_x(3), sigma_y(3)] start at 16.
    // Since all s3 == -0.5, clamped `m == 0.0` so all 12 moment entries MUST be exact 0.0!
    for (i, &v) in vals[16..28].iter().enumerate() {
        assert_eq!(v, 0.0, "negative synthetic s3 moment[{i}] must be gated to 0.0, got {v}");
    }

    // Repeated calls (cache hit) + GPU cache reclaim check.
    let mut rng = Rng::seed(9701);
    let mk_ctx = |dev: Device, r: &mut Rng| {
        let mut n3 = Tensor::randn([2, 2, 4, 4], 0.0, 0.5, r);
        let mut s3 = Tensor::randn([2, 4, 4, 4], 0.0, 0.5, r).sigmoid().unwrap();
        let mut dn3 = Tensor::randn([2, 2, 4, 4], 0.0, 0.5, r);
        let mut n5 = Tensor::randn([2, 2, 2, 2], 0.0, 0.5, r);
        if !dev.is_cpu() {
            n3 = n3.to_device(dev).unwrap();
            s3 = s3.to_device(dev).unwrap();
            dn3 = dn3.to_device(dev).unwrap();
            n5 = n5.to_device(dev).unwrap();
        }
        OmniPerceptionContext {
            n4: n3.clone(),
            s4: s3.clone(),
            s5: s3.clone(),
            scene_vec: Tensor::zeros([2, 4]),
            n3,
            n5,
            s3,
            delta_n3: dn3,
        }
    };
    let c_cpu = mk_ctx(Device::Cpu, &mut rng);
    let a = extract_rl_features_from_ctx_mode(&c_cpu, None, OmniRlFeatureMode::GeoSpatial).unwrap();
    let b = extract_rl_features_from_ctx_mode(&c_cpu, None, OmniRlFeatureMode::GeoSpatial).unwrap();
    assert_close(a.as_tensor(), b.as_tensor(), 0.0, 0.0, "CPU cached grid parity");

    if let Some(dev) = gpu() {
        let c_gpu = mk_ctx(dev, &mut Rng::seed(9702));
        let g1 = extract_rl_features_from_ctx_mode(&c_gpu, None, OmniRlFeatureMode::GeoSpatial).unwrap();
        let g2 = extract_rl_features_from_ctx_mode(&c_gpu, None, OmniRlFeatureMode::GeoSpatial).unwrap();
        assert_close(g1.as_tensor(), g2.as_tensor(), 0.0, 0.0, "GPU cached grid hit parity");
        if let Some(gctx) = folo_gpu::context_for(dev) {
            gctx.release_memory().unwrap();
        }
        let g3 = extract_rl_features_from_ctx_mode(&c_gpu, None, OmniRlFeatureMode::GeoSpatial).unwrap();
        assert_close(g1.as_tensor(), g3.as_tensor(), 0.0, 0.0, "GPU post-release_memory parity");
    }
}

/// NIT 9g: `OMNI_RL_FORMAT_SPEC` v1/v2 compatibility:
/// - Legacy config writes `spec == 1`; any v2 field (`GeoSpatial`, `simnorm_groups > 0`, `use_q_critic`)
///   writes `spec == 2`.
/// - Loader accepts both `spec == 1` and `spec == 2` cleanly.
/// - `spec == 1` with v2 fields and unknown `spec == 3` are rejected.
#[test]
fn omni_rl_io_v1_v2_spec_compatibility_and_validation() {
    let space = ActionSpace::Discrete { names: vec!["a0".into(), "a1".into(), "a2".into()] };
    let base_cfg = OmniActorCriticConfig {
        feature_dim: 12,
        action: WorldActionConfig::Discrete { num_actions: 3 },
        hidden_dim: 16,
        num_layers: 1,
        num_critics: 2,
        twohot: SymlogTwoHot::new(15, 8.0).unwrap(),
        ..OmniActorCriticConfig::default()
    };

    // 1. Legacy v1 writes spec == 1 and loads cleanly.
    let v1_model = OmniActorCritic::new(base_cfg.clone(), &mut Rng::seed(9801)).unwrap();
    let v1_bytes = write_omni_actor_critic_to_bytes(&v1_model, &space, None).unwrap();
    let (_, v1_meta) = load_omni_actor_critic_from_bytes(v1_bytes, Device::Cpu).unwrap();
    assert_eq!(v1_meta.spec, 1);

    // 2. Each v2 field independently bumps spec to 2 (`OMNI_RL_FORMAT_SPEC`).
    for v2_cfg in [
        base_cfg.clone().with_feature_mode(OmniRlFeatureMode::GeoSpatial),
        base_cfg.clone().with_simnorm_groups(4),
        base_cfg.clone().with_q_critic(true),
    ] {
        let m = OmniActorCritic::new(v2_cfg.clone(), &mut Rng::seed(9802)).unwrap();
        let bytes = write_omni_actor_critic_to_bytes(&m, &space, None).unwrap();
        let (_, meta) = load_omni_actor_critic_from_bytes(bytes, Device::Cpu).unwrap();
        assert_eq!(meta.spec, OMNI_RL_FORMAT_SPEC);
        assert_eq!(OMNI_RL_FORMAT_SPEC, 2);

        // Spec 1 with any v2 field must fail validation!
        let bad_v1 = OmniActorCriticMeta {
            family: OMNI_RL_FAMILY.into(),
            spec: 1,
            config: v2_cfg,
            action_space: space.clone(),
            return_normalizer: ReturnNormalizer::default(),
        };
        assert!(bad_v1.validate().is_err(), "spec 1 with v2 config fields must fail");
    }

    // 3. Spec 2 with legacy config is valid, while spec 3 is rejected.
    let v2_legacy = OmniActorCriticMeta {
        family: OMNI_RL_FAMILY.into(),
        spec: 2,
        config: base_cfg.clone(),
        action_space: space.clone(),
        return_normalizer: ReturnNormalizer::default(),
    };
    assert!(v2_legacy.validate().is_ok());
    let bad_v3 = OmniActorCriticMeta {
        family: OMNI_RL_FAMILY.into(),
        spec: 3,
        config: base_cfg,
        action_space: space,
        return_normalizer: ReturnNormalizer::default(),
    };
    assert!(bad_v3.validate().is_err());
}
