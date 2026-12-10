//! Policy loading, error isolation, hot-swap/detach with cached planner, continuous action-space
//! bounds preservation, and camelCase `OmniPlanOptions` deserialization tests for [`OmniRuntime`].

use folo_core::rng::Rng;
use folo_data::world::{Action, ActionSpace, EnvConfig, create_env};
use folo_omni::{
    FoloOmniModel, OmniActorCritic, OmniActorCriticConfig, OmniModelConfig, OmniRlFeatureMode, OmniScale,
    OmniWeightsMeta, write_omni_actor_critic_to_bytes, write_omni_weights_to_bytes,
};
use folo_wasm::{
    BackendChoice, OmniLoadOptions, OmniPlanOptions, OmniPolicyInfo, OmniRuntime, WorldActionValue,
    WorldPlanStrategy,
};
use folo_world::{OdeSolver, WorldActionConfig};

use crate::{arena_omni_bytes, class_names, detector_only_bytes, pattern_rgba, perturb_omni_zero_inits};

fn arena_action_space() -> ActionSpace {
    create_env("arena", EnvConfig { resolution: [32, 32], continuous: Some(false), ..Default::default() })
        .unwrap()
        .action_space()
}

fn arena_model_config(num_actions: usize) -> OmniModelConfig {
    OmniModelConfig::new(OmniScale::TinyTest, [32, 32], 3, 2, WorldActionConfig::Discrete { num_actions })
        .with_class_names(class_names())
        .with_memory_channels(8)
        .with_reward_done(true)
        .with_iou_head(true)
        .with_o2o_head(true)
        .with_object_prior(true)
        .with_predictive_fusion(true)
}

fn build_v1_policy_bytes(mcfg: &OmniModelConfig, space: &ActionSpace, seed: u64) -> Vec<u8> {
    let ac_cfg = OmniActorCriticConfig::for_model(mcfg).with_hidden_dim(32).with_num_layers(2);
    assert_eq!(ac_cfg.feature_mode, OmniRlFeatureMode::LegacyPool);
    assert_eq!(ac_cfg.simnorm_groups, 0);
    assert!(!ac_cfg.use_q_critic);
    assert_eq!(ac_cfg.twohot.num_bins, 255);
    let ac = OmniActorCritic::new(ac_cfg, &mut Rng::seed(seed)).unwrap();
    write_omni_actor_critic_to_bytes(&ac, space, None).unwrap()
}

fn build_v2_policy_bytes(mcfg: &OmniModelConfig, space: &ActionSpace, seed: u64) -> Vec<u8> {
    let ac_cfg = OmniActorCriticConfig::sota_for_model(mcfg).with_hidden_dim(32).with_num_layers(2);
    assert_eq!(ac_cfg.feature_mode, OmniRlFeatureMode::GeoSpatial);
    assert_eq!(ac_cfg.simnorm_groups, 8);
    assert!(ac_cfg.use_q_critic);
    assert_eq!(ac_cfg.twohot.num_bins, 65);
    let ac = OmniActorCritic::new(ac_cfg, &mut Rng::seed(seed)).unwrap();
    write_omni_actor_critic_to_bytes(&ac, space, None).unwrap()
}

#[test]
fn omni_v1_legacy_policy_loads_selects_action_and_plans_and_steps() {
    let bytes = arena_omni_bytes();
    let space = arena_action_space();
    let mcfg = arena_model_config(space.size());
    let v1_bytes = build_v1_policy_bytes(&mcfg, &space, 901);

    let rt = pollster::block_on(OmniRuntime::load_from_bytes(
        &bytes,
        OmniLoadOptions { backend: BackendChoice::Cpu, ..Default::default() },
    ))
    .unwrap();
    rt.reset_env("arena", 42).unwrap();

    // Calling select_policy_action before any policy is loaded must return an error.
    let err = rt.select_policy_action(true, 7).unwrap_err();
    assert!(err.contains("no omni-rl policy"), "{err}");

    let meta = rt.load_policy_from_bytes(&v1_bytes).unwrap();
    assert!(rt.has_policy());
    assert_eq!(meta.spec, 1);
    assert_eq!(meta.config.feature_mode, OmniRlFeatureMode::LegacyPool);
    assert_eq!(meta.config.simnorm_groups, 0);
    assert!(!meta.config.use_q_critic);
    assert_eq!(meta.config.twohot.num_bins, 255);

    // Check camelCase JS metadata wrapper serialization shape.
    let info_json = serde_json::to_value(OmniPolicyInfo::from(&meta)).unwrap();
    assert_eq!(info_json["family"], "folo-omni-rl");
    assert_eq!(info_json["spec"], 1);
    assert_eq!(info_json["featureMode"], "legacy_pool");
    assert_eq!(info_json["simnormGroups"], 0);
    assert_eq!(info_json["useQCritic"], false);
    assert_eq!(info_json["twohotBins"], 255);

    let greedy = rt.select_policy_action(true, 7).unwrap();
    let stochastic = rt.select_policy_action(false, 13).unwrap();
    assert!(matches!(greedy, Action::Discrete(i) if (i as usize) < space.size()));
    assert!(matches!(stochastic, Action::Discrete(i) if (i as usize) < space.size()));

    let ps = pollster::block_on(rt.plan_and_step(OmniPlanOptions {
        strategy: Some(WorldPlanStrategy::Cem),
        horizon: Some(2),
        branches: Some(4),
        iterations: Some(1),
        elites: Some(2),
        value_weight: Some(1.0),
        policy_prior_fraction: Some(0.5),
        fast_future_prior: Some(true),
        fast_future_rl_features: Some(true),
        ..Default::default()
    }))
    .unwrap();
    assert!(matches!(ps.plan.action, WorldActionValue::Discrete(i) if (i as usize) < space.size()));
    assert_eq!(ps.step.step, 1);
    assert_eq!(ps.step.rgba.len(), 32 * 32 * 4);
}

#[test]
fn omni_policy_load_errors_never_clobber_active_policy() {
    let bytes = arena_omni_bytes();
    let space = arena_action_space();
    let mcfg = arena_model_config(space.size());
    let valid_v2_bytes = build_v2_policy_bytes(&mcfg, &space, 902);

    let rt = pollster::block_on(OmniRuntime::load_from_bytes(
        &bytes,
        OmniLoadOptions { backend: BackendChoice::Cpu, ..Default::default() },
    ))
    .unwrap();
    rt.reset_env("arena", 42).unwrap();
    rt.load_policy_from_bytes(&valid_v2_bytes).unwrap();
    let baseline_act = rt.select_policy_action(true, 7).unwrap();

    // 1. Malformed / truncated bytes.
    let truncated = valid_v2_bytes[..32.min(valid_v2_bytes.len())].to_vec();
    // 2. Wrong `folo.task` (detector file and omni world file).
    let det_bytes = detector_only_bytes();
    // 3. Mismatched `feature_dim` (model config with memory_channels = 0 vs 8).
    let mut wrong_feat_cfg = mcfg.clone();
    wrong_feat_cfg.memory_channels = 0;
    let wrong_feat_bytes = build_v2_policy_bytes(&wrong_feat_cfg, &space, 903);
    // 4. Mismatched `action_space` (renamed discrete labels with same count, plus different action count).
    let renamed_space =
        ActionSpace::Discrete { names: (0..space.size()).map(|i| format!("renamed_{i}")).collect() };
    let wrong_names_bytes = build_v2_policy_bytes(&mcfg, &renamed_space, 904);
    let wrong_count_space = ActionSpace::Discrete { names: vec!["x0".into(), "x1".into()] };
    let wrong_count_cfg = arena_model_config(2);
    let wrong_count_bytes = build_v2_policy_bytes(&wrong_count_cfg, &wrong_count_space, 905);

    for (label, bad_bytes) in [
        ("empty", Vec::new()),
        ("garbage", b"not a folo file".to_vec()),
        ("truncated", truncated),
        ("wrong_task_detect", det_bytes),
        ("wrong_task_omni", bytes.clone()),
        ("wrong_feature_dim", wrong_feat_bytes),
        ("wrong_action_names", wrong_names_bytes),
        ("wrong_action_count", wrong_count_bytes),
    ] {
        let res = rt.load_policy_from_bytes(&bad_bytes);
        assert!(res.is_err(), "{label} should be rejected");
        assert!(rt.has_policy(), "{label}: existing policy must remain loaded");
        assert_eq!(
            rt.select_policy_action(true, 7).unwrap(),
            baseline_act,
            "{label}: active policy weights/action must remain unchanged"
        );
    }
}

#[test]
fn omni_policy_hotswap_and_detach_after_planner_cached() {
    let bytes = arena_omni_bytes();
    let space = arena_action_space();
    let mcfg = arena_model_config(space.size());
    let v1_bytes = build_v1_policy_bytes(&mcfg, &space, 910);
    let v2_bytes = build_v2_policy_bytes(&mcfg, &space, 911);

    let rt = pollster::block_on(OmniRuntime::load_from_bytes(
        &bytes,
        OmniLoadOptions { backend: BackendChoice::Cpu, ..Default::default() },
    ))
    .unwrap();
    rt.reset_env("arena", 42).unwrap();

    // Prime `inner.planner` WITHOUT any policy attached.
    let plan_opts = OmniPlanOptions {
        strategy: Some(WorldPlanStrategy::Cem),
        horizon: Some(2),
        branches: Some(4),
        iterations: Some(1),
        elites: Some(2),
        policy_prior_fraction: Some(0.5),
        fast_future_prior: Some(true),
        fast_future_rl_features: Some(true),
        ..Default::default()
    };
    let p0 = pollster::block_on(rt.plan(plan_opts.clone())).unwrap();
    assert!(matches!(p0.best_action(), Action::Discrete(i) if (i as usize) < space.size()));

    // Attach v1 policy *after* `inner.planner` is already cached.
    let m1 = rt.load_policy_from_bytes(&v1_bytes).unwrap();
    assert_eq!(m1.config.feature_mode, OmniRlFeatureMode::LegacyPool);
    let p1 = pollster::block_on(rt.plan(plan_opts.clone())).unwrap();
    assert!(matches!(p1.best_action(), Action::Discrete(i) if (i as usize) < space.size()));

    // Hot-swap to v2 GeoSpatial + Q-Critic policy while `inner.planner` is cached.
    let m2 = rt.load_policy_from_bytes(&v2_bytes).unwrap();
    assert_eq!(m2.config.feature_mode, OmniRlFeatureMode::GeoSpatial);
    assert!(m2.config.use_q_critic);
    let p2 = pollster::block_on(rt.plan(plan_opts.clone())).unwrap();
    assert!(matches!(p2.best_action(), Action::Discrete(i) if (i as usize) < space.size()));

    // Detach policy while `inner.planner` is cached: `has_policy` is false, `select_policy_action`
    // errors cleanly, and `plan` continues working without a policy.
    rt.clear_policy();
    assert!(!rt.has_policy());
    assert!(rt.select_policy_action(true, 7).is_err());
    let p3 = pollster::block_on(rt.plan(plan_opts)).unwrap();
    assert!(matches!(p3.best_action(), Action::Discrete(i) if (i as usize) < space.size()));
}

#[test]
fn omni_plan_options_deserializes_wave2_camelcase_fields() {
    let parsed: OmniPlanOptions = serde_json::from_str(
        r#"{
            "strategy": "beam",
            "horizon": 3,
            "beamWidth": 2,
            "valueWeight": 0.75,
            "policyPriorFraction": 0.35,
            "policyPriorWeight": 0.2,
            "fastFuturePrior": true,
            "fastFutureRlFeatures": true
        }"#,
    )
    .unwrap();
    assert_eq!(parsed.value_weight, Some(0.75));
    assert_eq!(parsed.policy_prior_fraction, Some(0.35));
    assert_eq!(parsed.policy_prior_weight, Some(0.2));
    assert_eq!(parsed.fast_future_prior, Some(true));
    assert_eq!(parsed.fast_future_rl_features, Some(true));
}

#[test]
fn omni_continuous_policy_bounds_preserved_when_model_omits_action_space_and_rejected_when_named_mismatches()
{
    let mcfg =
        OmniModelConfig::new(OmniScale::TinyTest, [32, 32], 3, 2, WorldActionConfig::Continuous { dim: 2 })
            .with_class_names(class_names())
            .with_reward_done(true)
            .with_object_prior(true);
    let model = FoloOmniModel::new(mcfg.clone(), &mut Rng::seed(920)).unwrap();
    perturb_omni_zero_inits(&model, 921);

    // 1. Model saved WITHOUT named `action_space` metadata (`has_named_action_space == false`).
    let unnamed_meta = OmniWeightsMeta::new(mcfg.clone(), OdeSolver::Euler, 1, None).unwrap();
    let unnamed_model_bytes = write_omni_weights_to_bytes(&model, &unnamed_meta, None).unwrap();

    // Policy trained on non-unit continuous bounds `[2.0, 4.0] x [-5.0, -2.0]`.
    let custom_space = ActionSpace::Continuous {
        dim: 2,
        names: vec!["steer".into(), "throttle".into()],
        low: vec![2.0, -5.0],
        high: vec![4.0, -2.0],
    };
    let ac_cfg = OmniActorCriticConfig::for_model_geospatial(&mcfg)
        .with_simnorm_groups(8)
        .with_hidden_dim(32)
        .with_num_layers(2);
    let ac = OmniActorCritic::new(ac_cfg, &mut Rng::seed(922)).unwrap();
    let policy_bytes = write_omni_actor_critic_to_bytes(&ac, &custom_space, None).unwrap();

    let rt = pollster::block_on(OmniRuntime::load_from_bytes(
        &unnamed_model_bytes,
        OmniLoadOptions { backend: BackendChoice::Cpu, ..Default::default() },
    ))
    .unwrap();
    rt.reset_rgba(&pattern_rgba(32, 32, 3), 32, 32, 11).unwrap();

    // Before attaching policy, runtime defaults to synthetic `[-1, 1]` bounds; also prime cached planner.
    let pre_plan = pollster::block_on(rt.plan(OmniPlanOptions {
        strategy: Some(WorldPlanStrategy::Cem),
        horizon: Some(2),
        branches: Some(4),
        iterations: Some(1),
        elites: Some(2),
        ..Default::default()
    }))
    .unwrap();
    if let Action::Continuous(vals) = pre_plan.best_action() {
        assert!(vals.iter().all(|&v| (-1.0..=1.0).contains(&v)), "pre_plan={vals:?}");
    } else {
        panic!("expected continuous action");
    }

    // Load custom-bounds policy: runtime adopts `[2.0, 4.0] x [-5.0, -2.0]` for info, direct sampling, and MPC!
    rt.load_policy_from_bytes(&policy_bytes).unwrap();
    assert_eq!(rt.info().action_space, custom_space);

    for (greedy, seed) in [(true, 7), (false, 19)] {
        match rt.select_policy_action(greedy, seed).unwrap() {
            Action::Continuous(vals) => {
                assert_eq!(vals.len(), 2);
                assert!(
                    (2.0..=4.0).contains(&vals[0]) && (-5.0..=-2.0).contains(&vals[1]),
                    "policy action {vals:?} was silently rescaled outside custom bounds {custom_space:?}"
                );
            }
            other => panic!("expected continuous action, got {other:?}"),
        }
    }

    let post_plan = pollster::block_on(rt.plan(OmniPlanOptions {
        strategy: Some(WorldPlanStrategy::Cem),
        horizon: Some(2),
        branches: Some(4),
        iterations: Some(1),
        elites: Some(2),
        policy_prior_fraction: Some(0.5),
        fast_future_prior: Some(true),
        fast_future_rl_features: Some(true),
        ..Default::default()
    }))
    .unwrap();
    match post_plan.best_action() {
        Action::Continuous(vals) => {
            assert_eq!(vals.len(), 2);
            assert!(
                (2.0..=4.0).contains(&vals[0]) && (-5.0..=-2.0).contains(&vals[1]),
                "planned action {vals:?} escaped custom policy bounds {custom_space:?}"
            );
        }
        other => panic!("expected continuous action, got {other:?}"),
    }

    // Clearing the policy restores default `[-1, 1]` bounds and invalidates the cached custom-bounds planner.
    rt.clear_policy();
    assert_eq!(
        rt.info().action_space,
        ActionSpace::Continuous {
            dim: 2,
            names: vec!["dim_0".into(), "dim_1".into()],
            low: vec![-1.0, -1.0],
            high: vec![1.0, 1.0],
        }
    );
    let after_clear = pollster::block_on(rt.plan(OmniPlanOptions {
        strategy: Some(WorldPlanStrategy::Cem),
        horizon: Some(2),
        branches: Some(4),
        iterations: Some(1),
        elites: Some(2),
        ..Default::default()
    }))
    .unwrap();
    match after_clear.best_action() {
        Action::Continuous(vals) => {
            assert!(vals.iter().all(|&v| (-1.0..=1.0).contains(&v)), "after_clear={vals:?}");
        }
        other => panic!("expected continuous action, got {other:?}"),
    }

    // 2. Model saved WITH explicit named `action_space` (`[-1, 1]`) must reject mismatched bounds (`[2, 4]`).
    let unit_space = ActionSpace::Continuous {
        dim: 2,
        names: vec!["steer".into(), "throttle".into()],
        low: vec![-1.0, -1.0],
        high: vec![1.0, 1.0],
    };
    let named_meta = OmniWeightsMeta::new(mcfg, OdeSolver::Euler, 1, Some(unit_space)).unwrap();
    let named_model_bytes = write_omni_weights_to_bytes(&model, &named_meta, None).unwrap();
    let named_rt = pollster::block_on(OmniRuntime::load_from_bytes(
        &named_model_bytes,
        OmniLoadOptions { backend: BackendChoice::Cpu, ..Default::default() },
    ))
    .unwrap();
    let err = named_rt.load_policy_from_bytes(&policy_bytes).unwrap_err();
    assert!(err.contains("action space"), "{err}");
    assert!(!named_rt.has_policy());

    // 3. `restore_snapshot` must reject restoring a snapshot whose `shadow_env` action space
    //    contradicts the currently loaded policy's custom bounds, leaving runtime state intact.
    rt.reset_env("drive", 7).unwrap();
    let drive_snap = rt.fork_snapshot().unwrap();
    rt.reset_rgba(&vec![96u8; 32 * 32 * 4], 32, 32, 9).unwrap();
    assert!(rt.info().shadow_env.is_none());
    rt.load_policy_from_bytes(&policy_bytes).unwrap();
    let restore_err = rt.restore_snapshot(drive_snap).unwrap_err();
    assert!(
        restore_err.contains("restore_snapshot") && restore_err.contains("action space"),
        "{restore_err}"
    );
    // Atomicity: shadow_env stays None and custom-bounds policy remains active and usable.
    assert!(rt.info().shadow_env.is_none());
    assert!(rt.has_policy());
    match rt.select_policy_action(true, 11).unwrap() {
        Action::Continuous(vals) => {
            assert!((2.0..=4.0).contains(&vals[0]), "vals={vals:?}");
            assert!((-5.0..=-2.0).contains(&vals[1]), "vals={vals:?}");
        }
        other => panic!("expected continuous action after failed restore, got {other:?}"),
    }
    // After clearing the conflicting policy, restoring the drive snapshot succeeds cleanly.
    rt.clear_policy();
    rt.restore_snapshot(drive_snap).unwrap();
    assert_eq!(rt.info().shadow_env.as_deref(), Some("drive"));
}
