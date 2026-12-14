//! v1/v2 `omni-rl` policy lifecycle, error isolation, hot-swap/detach, and continuous custom bounds
//! preservation tests for [`folo_wasm::OmniRuntime`].

use folo_core::rng::Rng;
use folo_data::world::{Action, ActionSpace};
use folo_omni::{
    FoloOmniModel, OmniModelConfig, OmniRlFeatureMode, OmniScale, OmniWeightsMeta,
    write_omni_weights_to_bytes,
};
use folo_wasm::OmniPolicyInfo;
use folo_world::{OdeSolver, WorldActionConfig};

use crate::{
    arena_cfg, arena_omni_bytes, arena_space, build_policy_bytes, cem_plan_opts, class_names,
    detector_only_bytes, load_cpu, pattern_rgba, perturb_zero_inits,
};

#[test]
fn omni_v1_v2_policy_lifecycle_isolation_and_continuous_bounds() {
    let bytes = arena_omni_bytes();
    let space = arena_space();
    let mcfg = arena_cfg(space.size());
    let v1_bytes = build_policy_bytes(&mcfg, &space, false, 901);
    let v2_bytes = build_policy_bytes(&mcfg, &space, true, 902);

    let rt = load_cpu(&bytes);
    rt.reset_env("arena", 42).unwrap();
    assert!(rt.select_policy_action(true, 7).unwrap_err().contains("no omni-rl policy"));

    // Prime cached planner before policy attach, then attach v1, verify JSON + plan_and_step, hot-swap v2, detach.
    assert!(
        matches!(pollster::block_on(rt.plan(cem_plan_opts(true))).unwrap().best_action(), Action::Discrete(i) if (i as usize) < space.size())
    );
    let m1 = rt.load_policy_from_bytes(&v1_bytes).unwrap();
    assert_eq!(
        (m1.spec, m1.config.feature_mode, m1.config.use_q_critic, m1.config.twohot.num_bins),
        (1, OmniRlFeatureMode::LegacyPool, false, 255)
    );
    let j1 = serde_json::to_value(OmniPolicyInfo::from(&m1)).unwrap();
    assert_eq!(
        (&j1["family"], &j1["featureMode"], &j1["useQCritic"], &j1["twohotBins"]),
        (
            &serde_json::json!("folo-omni-rl"),
            &serde_json::json!("legacy_pool"),
            &serde_json::json!(false),
            &serde_json::json!(255)
        )
    );
    assert!(
        matches!(rt.select_policy_action(true, 7).unwrap(), Action::Discrete(i) if (i as usize) < space.size())
    );
    assert!(
        matches!(rt.select_policy_action(false, 13).unwrap(), Action::Discrete(i) if (i as usize) < space.size())
    );
    assert_eq!(pollster::block_on(rt.plan_and_step(cem_plan_opts(true))).unwrap().step.step, 1);

    let m2 = rt.load_policy_from_bytes(&v2_bytes).unwrap();
    assert_eq!(
        (m2.config.feature_mode, m2.config.simnorm_groups, m2.config.use_q_critic, m2.config.twohot.num_bins),
        (OmniRlFeatureMode::GeoSpatial, 8, true, 65)
    );
    let baseline_act = rt.select_policy_action(true, 7).unwrap();

    // Policy load errors never clobber active policy.
    let mut wrong_feat_cfg = mcfg.clone();
    wrong_feat_cfg.memory_channels = 0;
    let renamed = ActionSpace::Discrete { names: (0..space.size()).map(|i| format!("r{i}")).collect() };
    let wrong_cnt_space = ActionSpace::Discrete { names: vec!["x0".into(), "x1".into()] };
    for bad in [
        Vec::new(),
        b"not a folo file".to_vec(),
        v2_bytes[..32.min(v2_bytes.len())].to_vec(),
        detector_only_bytes(),
        bytes,
        build_policy_bytes(&wrong_feat_cfg, &space, true, 903),
        build_policy_bytes(&mcfg, &renamed, true, 904),
        build_policy_bytes(&arena_cfg(2), &wrong_cnt_space, true, 905),
    ] {
        assert!(rt.load_policy_from_bytes(&bad).is_err());
        assert!(rt.has_policy() && rt.select_policy_action(true, 7).unwrap() == baseline_act);
    }

    assert!(
        matches!(pollster::block_on(rt.plan(cem_plan_opts(true))).unwrap().best_action(), Action::Discrete(i) if (i as usize) < space.size())
    );
    rt.clear_policy();
    assert!(!rt.has_policy() && rt.select_policy_action(true, 7).is_err());
    assert!(
        matches!(pollster::block_on(rt.plan(cem_plan_opts(true))).unwrap().best_action(), Action::Discrete(i) if (i as usize) < space.size())
    );

    // Continuous custom bounds preservation when model omits action_space, rejection when named mismatches,
    // and atomic snapshot restore rejection on shadow_env conflict.
    let cmcfg =
        OmniModelConfig::new(OmniScale::TinyTest, [32, 32], 3, 2, WorldActionConfig::Continuous { dim: 2 })
            .with_class_names(class_names())
            .with_reward_done(true)
            .with_object_prior(true);
    let cmodel = FoloOmniModel::new(cmcfg.clone(), &mut Rng::seed(920)).unwrap();
    perturb_zero_inits(&cmodel, 921);
    let unnamed_bytes = write_omni_weights_to_bytes(
        &cmodel,
        &OmniWeightsMeta::new(cmcfg.clone(), OdeSolver::Euler, 1, None).unwrap(),
        None,
    )
    .unwrap();
    let custom_space = ActionSpace::Continuous {
        dim: 2,
        names: vec!["steer".into(), "throttle".into()],
        low: vec![2.0, -5.0],
        high: vec![4.0, -2.0],
    };
    let policy_bytes = build_policy_bytes(&cmcfg, &custom_space, true, 922);

    let crt = load_cpu(&unnamed_bytes);
    crt.reset_rgba(&pattern_rgba(32, 32, 3), 32, 32, 11).unwrap();
    assert!(
        matches!(pollster::block_on(crt.plan(cem_plan_opts(false))).unwrap().best_action(), Action::Continuous(v) if v.iter().all(|x| (-1.0..=1.0).contains(x)))
    );
    crt.load_policy_from_bytes(&policy_bytes).unwrap();
    assert_eq!(crt.info().action_space, custom_space);
    let in_custom = |a: Action| matches!(a, Action::Continuous(v) if (2.0..=4.0).contains(&v[0]) && (-5.0..=-2.0).contains(&v[1]));
    assert!(
        in_custom(crt.select_policy_action(true, 7).unwrap())
            && in_custom(crt.select_policy_action(false, 19).unwrap())
    );
    assert!(in_custom(pollster::block_on(crt.plan(cem_plan_opts(true))).unwrap().best_action()));
    crt.clear_policy();
    assert!(
        matches!(pollster::block_on(crt.plan(cem_plan_opts(false))).unwrap().best_action(), Action::Continuous(v) if v.iter().all(|x| (-1.0..=1.0).contains(x)))
    );

    let unit_space = ActionSpace::Continuous {
        dim: 2,
        names: vec!["steer".into(), "throttle".into()],
        low: vec![-1.0, -1.0],
        high: vec![1.0, 1.0],
    };
    let named_rt = load_cpu(
        &write_omni_weights_to_bytes(
            &cmodel,
            &OmniWeightsMeta::new(cmcfg, OdeSolver::Euler, 1, Some(unit_space)).unwrap(),
            None,
        )
        .unwrap(),
    );
    assert!(
        named_rt.load_policy_from_bytes(&policy_bytes).unwrap_err().contains("action space")
            && !named_rt.has_policy()
    );

    crt.reset_env("drive", 7).unwrap();
    let drive_snap = crt.fork_snapshot().unwrap();
    crt.reset_rgba(&vec![96u8; 32 * 32 * 4], 32, 32, 9).unwrap();
    crt.load_policy_from_bytes(&policy_bytes).unwrap();
    assert!(crt.restore_snapshot(drive_snap).unwrap_err().contains("action space"));
    assert!(
        crt.info().shadow_env.is_none()
            && crt.has_policy()
            && in_custom(crt.select_policy_action(true, 11).unwrap())
    );
    crt.clear_policy();
    crt.restore_snapshot(drive_snap).unwrap();
    assert_eq!(crt.info().shadow_env.as_deref(), Some("drive"));
}
