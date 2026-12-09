//! Regression tests for PR #1005 Round 2 dual-review findings:
//! 1. Chunked `BeamSearch` chunks parent perception by `engine.batch_size()` and matches in-place.
//! 2. `OmniRlTrainer::with_actor_critic` rejects action space mismatches vs `dataset.action_space()`.
//! 3. `OmniPolicyDist::log_prob_continuous` / `log_prob_actions` preserve full `f64` interior
//!    precision near bounds, handle exact endpoints monotonically, and reject out-of-range values.
//! 4. `OmniActorCriticMeta::validate` rejects degenerate `low == high` continuous bounds.

use folo_api::OmniPlanObjective;
use folo_core::rng::Rng;
use folo_core::{Device, Tensor};
use folo_data::world::{Action, ActionSpace, DoneFlag};
use folo_nn::Module;
use folo_omni::{
    BatchedOmniRolloutEngine, OMNI_RL_FAMILY, OMNI_RL_FORMAT_SPEC, OmniActorCritic, OmniActorCriticConfig,
    OmniActorCriticMeta, OmniPlanner, OmniPlannerConfig, OmniPolicyDist, OmniRlTrainConfig, OmniRlTrainer,
    ReturnNormalizer,
};
use folo_test_support::TestDir;
use folo_world::{BatchedNoiseMode, OdeSolver, PlannerConfig, PlannerKind, SampleConfig, WorldActionConfig};

use crate::{make_arena_world_ds, make_test_image, make_tiny_model};

#[test]
fn chunked_beam_search_with_more_parents_than_batch_size_matches_in_place() {
    let act_cfg = WorldActionConfig::Continuous { dim: 2 };
    let action_space = ActionSpace::Continuous {
        dim: 2,
        low: vec![-1.0, -1.0],
        high: vec![1.0, 1.0],
        names: vec!["x".into(), "y".into()],
    };
    let model = make_tiny_model(act_cfg, 2, 4, 8101);
    let ac_cfg = OmniActorCriticConfig::for_model(model.config()).with_hidden_dim(16).with_num_layers(1);
    let ac = OmniActorCritic::new(ac_cfg, &mut Rng::seed(8102)).unwrap();
    ac.eval();

    let sample_1 = SampleConfig {
        solver: OdeSolver::Euler,
        num_steps: 1,
        cfg_scale: 1.0,
        deterministic_init: true,
        ..SampleConfig::default()
    };
    let frames = vec![make_test_image(32, 32, 0), make_test_image(32, 32, 1)];
    let beam_cfg = OmniPlannerConfig::new(
        PlannerConfig {
            kind: PlannerKind::BeamSearch,
            horizon: 3,
            beam_width: 5, // Strictly larger than chunked engine batch_size = 2!
            continuous_branch_factor: 3,
            init_std: 0.4,
            discount: 0.95,
            survival_weighting: true,
            noise_mode: BatchedNoiseMode::Shared,
            seed: 8103,
            ..PlannerConfig::default()
        },
        vec![OmniPlanObjective::NeuralReward { weight: 1.0 }],
    )
    .with_policy_prior_weight(0.2)
    .with_value_weight(1.0);

    // In-place engine (`batch_size = 15 >= beam_width * branch_factor`).
    let eng_full = BatchedOmniRolloutEngine::new(model.clone_weights().unwrap(), sample_1, 15, 8104).unwrap();
    let mut planner_full = OmniPlanner::from_engine(eng_full, action_space.clone(), beam_cfg.clone())
        .unwrap()
        .with_actor_critic(ac.clone_weights().unwrap())
        .unwrap();
    let res_full = planner_full.plan_from_context_frames(&frames).unwrap();

    // Chunked engine (`batch_size = 2 < beam_width = 5`) exercises multi-chunk parent perception!
    let eng_small = BatchedOmniRolloutEngine::new(model, sample_1, 2, 8104).unwrap();
    let mut planner_small =
        OmniPlanner::from_engine(eng_small, action_space, beam_cfg).unwrap().with_actor_critic(ac).unwrap();
    let res_small = planner_small.plan_from_context_frames(&frames).unwrap();

    assert_eq!(res_full.action_sequence, res_small.action_sequence);
    assert!(
        (res_full.expected_return - res_small.expected_return).abs() < 1e-4,
        "chunked ({}) vs full ({}) beam return drifted",
        res_small.expected_return,
        res_full.expected_return
    );
}

#[test]
fn with_actor_critic_rejects_mismatched_dataset_action_space() {
    let dir = TestDir::new("omni-rl-r2-action-space");
    let ds = make_arena_world_ds(&dir, 2, 5, false, 8201);
    let orig_space = ds.action_space().clone();
    let ActionSpace::Discrete { mut names } = orig_space else {
        panic!("expected discrete arena action space");
    };
    names.swap(0, 1);
    let swapped_space = ActionSpace::Discrete { names };

    let model = make_tiny_model(WorldActionConfig::Discrete { num_actions: 9 }, 2, 4, 8202);
    let ac_cfg = OmniActorCriticConfig::for_model(model.config()).with_hidden_dim(16).with_num_layers(1);
    let ac = OmniActorCritic::new(ac_cfg, &mut Rng::seed(8203)).unwrap();
    let tcfg = OmniRlTrainConfig {
        iterations: 1,
        batch_size: 2,
        imagination_horizon: 2,
        device: Device::Cpu,
        ..OmniRlTrainConfig::default()
    };

    let err = match OmniRlTrainer::with_actor_critic(model, ac, swapped_space, tcfg, ds.as_ref()) {
        Ok(_) => panic!("with_actor_critic must reject action space with swapped names vs dataset"),
        Err(e) => e.to_string(),
    };
    assert!(
        err.contains("dataset.action_space()"),
        "expected dataset.action_space() mismatch error, got: {err}"
    );
}

#[test]
fn log_prob_continuous_preserves_interior_precision_handles_endpoints_and_rejects_oob() {
    let space = ActionSpace::Continuous { dim: 1, low: vec![-1.0], high: vec![1.0], names: vec!["x".into()] };
    let dist = OmniPolicyDist::Continuous {
        mean: Tensor::zeros([1, 1]),
        log_std: Tensor::full([1, 1], -2.0),
        log_std_min: -5.0,
        log_std_max: 2.0,
    };

    // 1. Interior point very close to upper bound: `0.999_999_5f32` must invert accurately (~7.6246),
    //    matching `log_prob_continuous_raw` without the ~152-nat bias from clamping at 0.999999.
    let near_hi: f32 = 0.999_999_5;
    let exact_u = (0.5 * ((f64::from(near_hi) + 1.0) / (1.0 - f64::from(near_hi))).ln()) as f32;
    assert!((exact_u - 7.624_619).abs() < 1e-4, "expected exact u ~7.6246, got {exact_u}");

    let lp_tensor =
        dist.log_prob_continuous(&Tensor::from_slice(&[near_hi], [1, 1]).unwrap(), &space).unwrap();
    let lp_actions = dist.log_prob_actions(&[Action::Continuous(vec![near_hi])], &space).unwrap();
    let lp_raw =
        dist.log_prob_continuous_raw(&Tensor::from_slice(&[exact_u], [1, 1]).unwrap(), &space).unwrap();
    let v_tensor = lp_tensor.to_vec::<f32>().unwrap()[0];
    let v_actions = lp_actions.to_vec::<f32>().unwrap()[0];
    let v_raw = lp_raw.to_vec::<f32>().unwrap()[0];
    assert!((v_tensor - v_raw).abs() < 1e-3, "log_prob_continuous ({v_tensor}) != raw ({v_raw})");
    assert!((v_actions - v_raw).abs() < 1e-3, "log_prob_actions ({v_actions}) != raw ({v_raw})");

    // 2. Exact endpoints `[-1.0]` and `[1.0]` produce finite, symmetric log-probs strictly below
    //    the nearest representable interior value.
    let lp_lo = dist.log_prob_continuous(&Tensor::from_slice(&[-1.0f32], [1, 1]).unwrap(), &space).unwrap();
    let lp_hi = dist.log_prob_continuous(&Tensor::from_slice(&[1.0f32], [1, 1]).unwrap(), &space).unwrap();
    let v_lo = lp_lo.to_vec::<f32>().unwrap()[0];
    let v_hi = lp_hi.to_vec::<f32>().unwrap()[0];
    assert!(v_lo.is_finite() && v_hi.is_finite());
    assert!((v_lo - v_hi).abs() < 1e-3, "symmetric endpoints should match: lo={v_lo}, hi={v_hi}");
    assert!(v_hi < v_tensor, "exact endpoint ({v_hi}) should be lower density than interior ({v_tensor})");

    // 3. Asymmetric `[0, 1]` action space must score exact endpoints `0.0` and `1.0` symmetrically
    //    under a zero-mean Gaussian policy (no subnormal `0.0.next_up()` asymmetry bias!).
    let unit_space =
        ActionSpace::Continuous { dim: 1, low: vec![0.0], high: vec![1.0], names: vec!["throttle".into()] };
    let std_dist = OmniPolicyDist::Continuous {
        mean: Tensor::zeros([1, 1]),
        log_std: Tensor::zeros([1, 1]),
        log_std_min: -5.0,
        log_std_max: 2.0,
    };
    let lp_zero =
        std_dist.log_prob_continuous(&Tensor::from_slice(&[0.0f32], [1, 1]).unwrap(), &unit_space).unwrap();
    let lp_one =
        std_dist.log_prob_continuous(&Tensor::from_slice(&[1.0f32], [1, 1]).unwrap(), &unit_space).unwrap();
    let v_zero = lp_zero.to_vec::<f32>().unwrap()[0];
    let v_one = lp_one.to_vec::<f32>().unwrap()[0];
    assert!(
        (v_zero - v_one).abs() < 1e-4,
        "[0, 1] endpoint scores must be symmetric for N(0, 1): at 0.0 = {v_zero}, at 1.0 = {v_one}"
    );

    // 4. Out-of-range and NaN actions must return Err.
    assert!(dist.log_prob_continuous(&Tensor::from_slice(&[1.0001f32], [1, 1]).unwrap(), &space).is_err());
    assert!(dist.log_prob_continuous(&Tensor::from_slice(&[-1.0001f32], [1, 1]).unwrap(), &space).is_err());
    assert!(dist.log_prob_continuous(&Tensor::from_slice(&[f32::NAN], [1, 1]).unwrap(), &space).is_err());
    assert!(dist.log_prob_actions(&[Action::Continuous(vec![1.5])], &space).is_err());
}

#[test]
fn from_episodes_rejects_out_of_bounds_recorded_continuous_action() {
    let model = make_tiny_model(WorldActionConfig::Continuous { dim: 1 }, 2, 0, 8401);
    let ac_cfg = OmniActorCriticConfig::for_model(model.config()).with_hidden_dim(16).with_num_layers(1);
    let ac = OmniActorCritic::new(ac_cfg, &mut Rng::seed(8402)).unwrap();
    let space =
        ActionSpace::Continuous { dim: 1, low: vec![-1.0], high: vec![1.0], names: vec!["steer".into()] };
    let ep = folo_omni::OmniRlEpisode {
        num_frames: 3,
        frame_shape: [3, 32, 32],
        frames: vec![0.0f32; 3 * 3 * 32 * 32],
        actions_discrete: Vec::new(),
        actions_continuous: vec![0.25, 1.5], // Transition 1 out of [-1, 1] bounds!
        rewards: Some(vec![0.0, 0.0]),
        dones: vec![DoneFlag::Running, DoneFlag::Terminated],
    };
    let tcfg = OmniRlTrainConfig {
        iterations: 1,
        batch_size: 2,
        imagination_horizon: 2,
        bc_weight: 0.5,
        device: Device::Cpu,
        ..OmniRlTrainConfig::default()
    };
    let err = match OmniRlTrainer::from_episodes(model, ac, space, tcfg, vec![ep]) {
        Ok(_) => panic!("from_episodes must reject recorded continuous action outside ActionSpace bounds"),
        Err(e) => e.to_string(),
    };
    assert!(
        err.contains("transition 1") && err.contains("out of bounds"),
        "expected transition 1 out-of-bounds error, got: {err}"
    );
}

#[test]
fn actor_critic_meta_validate_rejects_degenerate_zero_width_bounds() {
    let model = make_tiny_model(WorldActionConfig::Continuous { dim: 1 }, 2, 0, 8301);
    let cfg = OmniActorCriticConfig::for_model(model.config());
    let degenerate_space =
        ActionSpace::Continuous { dim: 1, low: vec![0.5], high: vec![0.5], names: vec!["x".into()] };
    let meta = OmniActorCriticMeta {
        family: OMNI_RL_FAMILY.into(),
        spec: OMNI_RL_FORMAT_SPEC,
        config: cfg,
        action_space: degenerate_space,
        return_normalizer: ReturnNormalizer::default(),
    };
    assert!(
        meta.validate().is_err(),
        "OmniActorCriticMeta::validate must reject low == high continuous bounds"
    );
}
