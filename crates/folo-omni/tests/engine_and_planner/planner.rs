//! Tests for `ObjectAwareBranchScorer` (analytical formulas + validation), zero-shot goal
//! switching (`Approach` <-> `Avoid` flipping the chosen action on the exact same model), and
//! `OmniPlanner` across all 4 strategies (`Exhaustive`, `BeamSearch`, `Cem`, `Mppi`) + optional
//! `WorldValueHead` terminal bootstrapping on CPU and GPU.

use folo_api::{OmniAxis, OmniPlanObjective};
use folo_core::rng::Rng;
use folo_core::{Tensor, no_grad};
use folo_data::world::ActionSpace;
use folo_nn::Module;
use folo_vision::boxes::Xyxy;
use folo_vision::nms::{Detection, NmsConfig};
use folo_world::{
    OdeSolver, PlannerConfig, SampleConfig, WorldActionConfig, WorldValueHead, WorldValueHeadConfig,
};

use folo_omni::{
    BatchedOmniRolloutEngine, FoloOmniModel, ObjectAwareBranchScorer, OmniModelConfig, OmniPlanner,
    OmniPlannerConfig, OmniRolloutEngine, OmniScale,
};

use super::{gpu, make_test_image, make_tiny_model, perturb_zero_inits};

fn det(class: u32, score: f32, cx: f32, cy: f32, half: f32) -> Detection {
    Detection { bbox: Xyxy { x1: cx - half, y1: cy - half, x2: cx + half, y2: cy + half }, score, class }
}

#[test]
fn object_aware_branch_scorer_analytical_and_validation() {
    let classes = vec!["actor".to_string(), "target".to_string(), "hazard".to_string()];
    let hw = [100usize, 100usize];

    // 1. NeuralReward
    let s_nr =
        ObjectAwareBranchScorer::new(vec![OmniPlanObjective::NeuralReward { weight: 2.5 }], &classes, 3)
            .unwrap();
    assert!(!s_nr.needs_detections());
    assert!(s_nr.uses_neural_reward());
    assert!((s_nr.score_branch(&[], hw, 3.0).unwrap() - 7.5).abs() < 1e-12);

    // 2. Approach: picks highest-score actor (0.2, 0.2) and nearest target (0.5, 0.6) -> dist = 0.5
    let dets = vec![
        det(0, 0.4, 90.0, 90.0, 2.0), // lower-score actor (ignored)
        det(0, 0.9, 20.0, 20.0, 2.0), // highest-score actor -> (0.2, 0.2)
        det(1, 0.8, 80.0, 80.0, 2.0), // farther target
        det(1, 0.7, 50.0, 60.0, 2.0), // nearest target -> (0.5, 0.6), dist = 0.5
    ];
    let s_app = ObjectAwareBranchScorer::new(
        vec![OmniPlanObjective::Approach {
            actor_class: "actor".into(),
            target_class: "target".into(),
            weight: 4.0,
        }],
        &classes,
        3,
    )
    .unwrap();
    assert!(s_app.needs_detections());
    assert!(!s_app.uses_neural_reward());
    let want_app = 4.0 * (1.0 - 0.5 / std::f64::consts::SQRT_2);
    assert!((s_app.score_branch(&dets, hw, 0.0).unwrap() - want_app).abs() < 1e-12);
    // Missing target -> 0.0
    assert_eq!(s_app.score_branch(&[det(0, 0.9, 20.0, 20.0, 2.0)], hw, 0.0).unwrap(), 0.0);

    // 3. Avoid: sums smooth barrier across ALL hazards within min_dist_norm
    let dets_avoid = vec![
        det(0, 0.9, 50.0, 50.0, 2.0), // actor at (0.5, 0.5)
        det(2, 0.8, 60.0, 50.0, 2.0), // hazard 1 at dist = 0.1 (< 0.5) -> -5 * (0.4 / 0.5) = -4.0
        det(2, 0.7, 50.0, 75.0, 2.0), // hazard 2 at dist = 0.25 (< 0.5) -> -5 * (0.25 / 0.5) = -2.5
        det(2, 0.9, 95.0, 95.0, 2.0), // hazard 3 outside margin -> 0.0
    ];
    let s_avoid = ObjectAwareBranchScorer::new(
        vec![OmniPlanObjective::Avoid {
            actor_class: "actor".into(),
            hazard_class: "hazard".into(),
            min_dist_norm: 0.5,
            penalty: -5.0, // penalty.abs() guarantees repulsive barrier regardless of sign
        }],
        &classes,
        3,
    )
    .unwrap();
    assert!((s_avoid.score_branch(&dets_avoid, hw, 0.0).unwrap() - (-6.5)).abs() < 1e-12);

    // 4. AlignAxis X and Y
    let dets_align = vec![
        det(0, 0.9, 20.0, 80.0, 2.0), // actor (0.2, 0.8)
        det(1, 0.9, 50.0, 70.0, 2.0), // target (0.5, 0.7) -> |dx|=0.3, |dy|=0.1
    ];
    let s_ax = ObjectAwareBranchScorer::new(
        vec![
            OmniPlanObjective::AlignAxis {
                actor_class: "actor".into(),
                target_class: "target".into(),
                axis: OmniAxis::X,
                weight: 2.0,
            },
            OmniPlanObjective::AlignAxis {
                actor_class: "actor".into(),
                target_class: "target".into(),
                axis: OmniAxis::Y,
                weight: 3.0,
            },
        ],
        &classes,
        3,
    )
    .unwrap();
    let want_align = 2.0 * (1.0 - 0.3) + 3.0 * (1.0 - 0.1);
    assert!((s_ax.score_branch(&dets_align, hw, 0.0).unwrap() - want_align).abs() < 1e-12);

    // 5. KeepVisible
    let s_vis = ObjectAwareBranchScorer::new(
        vec![OmniPlanObjective::KeepVisible { class_name: "target".into(), bonus: 1.75 }],
        &classes,
        3,
    )
    .unwrap();
    assert!((s_vis.score_branch(&dets_align, hw, 0.0).unwrap() - 1.75).abs() < 1e-12);
    assert_eq!(s_vis.score_branch(&[det(0, 0.9, 20.0, 20.0, 2.0)], hw, 0.0).unwrap(), 0.0);

    // 6. Validation errors
    assert!(
        ObjectAwareBranchScorer::new(
            vec![OmniPlanObjective::KeepVisible { class_name: "unknown".into(), bonus: 1.0 }],
            &classes,
            3,
        )
        .is_err()
    );
    assert!(
        ObjectAwareBranchScorer::new(
            vec![OmniPlanObjective::Avoid {
                actor_class: "actor".into(),
                hazard_class: "hazard".into(),
                min_dist_norm: 0.0,
                penalty: 1.0,
            }],
            &classes,
            3,
        )
        .is_err()
    );
    assert!(
        ObjectAwareBranchScorer::new(
            vec![OmniPlanObjective::NeuralReward { weight: f32::NAN }],
            &classes,
            3,
        )
        .is_err()
    );
}

#[test]
fn omni_planner_zero_shot_goal_switching_flips_action() {
    // Build a deterministic tiny model whose imagined FuturePyramid detections for different
    // actions have genuinely different actor-to-target distances, then prove switching `Approach`
    // -> `Avoid` on the EXACT SAME model flips the optimal chosen action!
    let mut rng = Rng::seed(701);
    let cfg = OmniModelConfig::new(
        OmniScale::TinyTest,
        [32, 32],
        2,
        2,
        WorldActionConfig::Discrete { num_actions: 4 },
    )
    .with_class_names(vec!["actor".into(), "target".into()])
    .with_reward_done(true)
    .with_object_prior(true);
    let model = FoloOmniModel::new(cfg, &mut rng).unwrap();
    perturb_zero_inits(&model, &mut rng);

    // Boost classification biases & amplify action conditioning so different discrete actions produce
    // crisp, distinct imagined actor/target boxes on P3 (4x4 grid).
    {
        let _g = no_grad();
        for (name, p) in model.named_parameters() {
            if name.contains("detect_head.cls.p3.out.bias") {
                p.copy_from(&Tensor::from_slice(&[0.9f32, 0.9], [2]).unwrap()).unwrap();
            } else if name.contains("cond_embed.") && name.ends_with(".weight") {
                p.copy_from(&p.mul_scalar(4.0).unwrap()).unwrap();
            } else if name.contains("future_adapter.film.proj.") {
                p.copy_from(&Tensor::randn(p.dims(), 0.0, 0.8, &mut rng)).unwrap();
            }
        }
    }
    model.eval();

    let frames = [make_test_image(32, 32, 1), make_test_image(32, 32, 2)];
    let sample_cfg = SampleConfig::new(OdeSolver::Euler, 1).with_deterministic_init(true);
    let action_space =
        ActionSpace::Discrete { names: vec!["a0".into(), "a1".into(), "a2".into(), "a3".into()] };
    let nms = NmsConfig { conf: 0.15, iou: 0.5, ..NmsConfig::default() };

    let planner_cfg = OmniPlannerConfig::new(
        PlannerConfig::exhaustive(1).with_survival_weighting(false),
        vec![OmniPlanObjective::Approach {
            actor_class: "actor".into(),
            target_class: "target".into(),
            weight: 10.0,
        }],
    )
    .with_nms(nms);

    let mut planner = OmniPlanner::new(model, sample_cfg, action_space, planner_cfg).unwrap();
    let plan_approach = planner.plan_from_context_frames(&frames).unwrap();
    assert_eq!(plan_approach.branches_evaluated, 4);
    assert!(plan_approach.expected_return > 0.0, "expected detected actor+target for Approach");

    // Zero-shot goal switch on the EXACT SAME model: replace `Approach` with `Avoid` (`min_dist_norm = 1.5`
    // covers the whole [0, sqrt(2)] frame diagonal so strictly farther = strictly higher return!).
    planner
        .set_objectives(vec![OmniPlanObjective::Avoid {
            actor_class: "actor".into(),
            hazard_class: "target".into(),
            min_dist_norm: 1.5,
            penalty: 10.0,
        }])
        .unwrap();
    let plan_avoid = planner.plan_from_context_frames(&frames).unwrap();
    assert_ne!(
        plan_approach.best_action, plan_avoid.best_action,
        "zero-shot switching Approach -> Avoid on the same model must flip the chosen action (both chose {:?})",
        plan_approach.best_action
    );
}

#[test]
fn omni_planner_all_four_strategies_and_value_head_cpu_and_gpu() {
    let model = make_tiny_model(WorldActionConfig::Discrete { num_actions: 3 }, 2, 8, false, 801);
    let frames = [make_test_image(32, 32, 21), make_test_image(32, 32, 22)];
    let sample_cfg = SampleConfig::new(OdeSolver::Euler, 1).with_deterministic_init(true);
    let action_space = ActionSpace::Discrete { names: vec!["left".into(), "stay".into(), "right".into()] };
    let nms = NmsConfig { conf: 0.05, ..NmsConfig::default() };

    let objectives = vec![
        OmniPlanObjective::NeuralReward { weight: 1.0 },
        OmniPlanObjective::Approach {
            actor_class: "actor".into(),
            target_class: "target".into(),
            weight: 1.0,
        },
        OmniPlanObjective::KeepVisible { class_name: "actor".into(), bonus: 0.25 },
    ];

    // 1. All 4 strategies on discrete actions (including warm-start shift on BeamSearch, Cem, Mppi).
    let strategies = [
        PlannerConfig::exhaustive(2).with_seed(11),
        PlannerConfig::beam_search(2, 2).with_seed(11),
        PlannerConfig::cem(2, 6, 3, 2).with_seed(11),
        PlannerConfig::mppi(2, 6, 0.8).with_iterations(2).with_seed(11),
    ];

    let mut exhaustive_ret = 0.0f32;
    for (idx, pcfg) in strategies.into_iter().enumerate() {
        let mut planner = OmniPlanner::new(
            model.clone_weights().unwrap(),
            sample_cfg,
            action_space.clone(),
            OmniPlannerConfig::new(pcfg, objectives.clone()).with_nms(nms.clone()),
        )
        .unwrap();
        let res1 = planner.plan_from_context_frames(&frames).unwrap();
        assert_eq!(res1.action_sequence.len(), 2);
        assert_eq!(res1.best_action, res1.action_sequence[0]);
        assert!(res1.expected_return.is_finite());
        assert!((0.0..=1.0).contains(&res1.survival_prob));
        assert!(res1.imagined_steps >= 2);
        if idx == 0 {
            exhaustive_ret = res1.expected_return;
        } else {
            // Warm-start sequence is populated and consecutive replan succeeds cleanly.
            assert!(planner.warm_start_sequence().is_some());
            let res2 = planner.plan_from_context_frames(&frames).unwrap();
            assert_eq!(res2.action_sequence.len(), 2);
            assert!(res2.expected_return <= exhaustive_ret + 1e-4);
        }
    }

    // 2. Chunked BeamSearch fallback matches in-place BeamSearch exactly under Shared CRN!
    let beam_cfg = OmniPlannerConfig::new(PlannerConfig::beam_search(2, 2).with_seed(19), objectives.clone())
        .with_nms(nms.clone());
    let mut beam_fast =
        OmniPlanner::new(model.clone_weights().unwrap(), sample_cfg, action_space.clone(), beam_cfg.clone())
            .unwrap();
    let tiny_eng = BatchedOmniRolloutEngine::new(model.clone_weights().unwrap(), sample_cfg, 2, 19).unwrap();
    let mut beam_chunked = OmniPlanner::from_engine(tiny_eng, action_space.clone(), beam_cfg).unwrap();
    let r_fast = beam_fast.plan_from_context_frames(&frames).unwrap();
    let r_chunked = beam_chunked.plan_from_context_frames(&frames).unwrap();
    assert_eq!(r_fast.action_sequence, r_chunked.action_sequence);
    assert!((r_fast.expected_return - r_chunked.expected_return).abs() < 1e-5);

    // 3. Pure NeuralReward fast path + Continuous CEM & MPPI.
    let cont_model = make_tiny_model(WorldActionConfig::Continuous { dim: 2 }, 2, 0, false, 805);
    let cont_space = ActionSpace::Continuous {
        dim: 2,
        low: vec![-1.0, -1.0],
        high: vec![1.0, 1.0],
        names: vec!["vx".into(), "vy".into()],
    };
    for pcfg in [PlannerConfig::cem(2, 6, 3, 2).with_seed(23), PlannerConfig::mppi(2, 6, 1.0).with_seed(23)] {
        let mut planner = OmniPlanner::new(
            cont_model.clone_weights().unwrap(),
            sample_cfg,
            cont_space.clone(),
            OmniPlannerConfig::new(pcfg, vec![OmniPlanObjective::NeuralReward { weight: 1.0 }]),
        )
        .unwrap();
        assert!(!planner.scorer().needs_detections());
        let res = planner.plan_from_context_frames(&frames).unwrap();
        assert_eq!(res.action_sequence.len(), 2);
        assert!(res.expected_return.is_finite());
    }

    // 4. Analytical verification of WorldValueHead terminal bootstrapping (`gamma^H * S_H * w * V(s_H)`).
    let vh_cfg = WorldValueHeadConfig::new(3);
    let vh = WorldValueHead::new(vh_cfg, &mut Rng::seed(811)).unwrap();
    vh.eval();
    let gamma = 0.9f32;
    let vw = 0.75f32;
    let base_cfg = OmniPlannerConfig::new(
        PlannerConfig::exhaustive(1).with_discount(gamma).with_survival_weighting(true),
        vec![OmniPlanObjective::NeuralReward { weight: 1.0 }],
    )
    .with_value_weight(vw);
    let mut single = OmniRolloutEngine::new(model.clone_weights().unwrap(), sample_cfg, 41).unwrap();
    single.reset_frames(&frames, Some(41)).unwrap();
    let root_state = single.fork_state();

    let mut p_plain =
        OmniPlanner::new(model.clone_weights().unwrap(), sample_cfg, action_space.clone(), base_cfg.clone())
            .unwrap();
    let res_plain = p_plain.plan_from_state(&root_state).unwrap();

    let mut p_vh =
        OmniPlanner::new(model.clone_weights().unwrap(), sample_cfg, action_space.clone(), base_cfg).unwrap();
    let res_vh = p_vh.plan_from_state_with_value_head(&root_state, &vh).unwrap();

    // Independently compute expected return of `res_vh.best_action` with analytical bootstrap term.
    single.restore_state(&root_state).unwrap();
    let step = single.step(&res_vh.best_action).unwrap();
    let r0 = f64::from(step.reward().unwrap().unwrap());
    let d0 = f64::from(step.done_prob().unwrap().unwrap());
    let s1 = 1.0 - d0;
    let last_frame = single.state().context.narrow(1, 3, 3).unwrap();
    let v_h = {
        let _ng = no_grad();
        f64::from(vh.predict_value(&last_frame).unwrap().to_vec::<f32>().unwrap()[0])
    };
    let expected_bootstrapped = r0 + f64::from(gamma) * s1 * f64::from(vw) * v_h;
    assert!(
        (f64::from(res_vh.expected_return) - expected_bootstrapped).abs() < 1e-4,
        "value bootstrap mismatch: got {}, expected {expected_bootstrapped}",
        res_vh.expected_return
    );
    // And verify `res_plain` differs when V(s_H) != 0 (or matches when V(s_H) == 0).
    if v_h.abs() > 1e-4 && res_plain.best_action == res_vh.best_action {
        assert!((res_vh.expected_return - res_plain.expected_return).abs() > 1e-5);
    }

    // 5. GPU MPC planning across strategies + WorldValueHead + ForwardPlans replays!
    let Some(dev) = gpu() else { return };
    let _gpu_guard = crate::gpu_plan_lock();
    let mut gpu_model = model.clone_weights().unwrap();
    gpu_model.to_device(dev).unwrap();
    gpu_model.eval();

    let mut gpu_vh = WorldValueHead::new(WorldValueHeadConfig::new(3), &mut Rng::seed(811)).unwrap();
    gpu_vh.to_device(dev).unwrap();
    gpu_vh.eval();

    let gpu_cfg = OmniPlannerConfig::new(PlannerConfig::beam_search(2, 2).with_seed(11), objectives)
        .with_nms(nms)
        .with_value_weight(0.5);

    let mut cpu_beam =
        OmniPlanner::new(model.clone_weights().unwrap(), sample_cfg, action_space.clone(), gpu_cfg.clone())
            .unwrap();
    let mut gpu_beam = OmniPlanner::new(gpu_model, sample_cfg, action_space, gpu_cfg)
        .unwrap()
        .with_value_head(gpu_vh)
        .unwrap();

    let c_res = cpu_beam.plan_from_context_frames_with_value_head(&frames, &[], &vh).unwrap();
    let g_res = gpu_beam.plan_from_context_frames(&frames).unwrap();
    assert_eq!(g_res.action_sequence.len(), 2);
    assert!(
        (g_res.expected_return - c_res.expected_return).abs() < 5e-2,
        "GPU vs CPU BeamSearch+ValueHead mismatch: gpu={} cpu={}",
        g_res.expected_return,
        c_res.expected_return
    );
    // Second closed-loop planning tick replays the cached GPU ForwardPlans command list!
    let _g_res2 = gpu_beam.plan_from_context_frames(&frames).unwrap();
    assert_eq!(
        gpu_beam.engine().plan_replays(),
        2,
        "expected 100% GPU OmniPlanner ForwardPlans replays on replanning tick, refusal={:?}",
        gpu_beam.engine().plan_refusal()
    );
}

#[test]
fn omni_planner_object_only_skips_unused_extreme_reward_logit() {
    let model = make_tiny_model(WorldActionConfig::Discrete { num_actions: 3 }, 2, 0, false, 840);
    // Force the neural reward head to output `100.0` (whose `symexp_f32(100.0)` overflows to `inf`).
    {
        let _g = no_grad();
        let mut set_w = false;
        let mut set_b = false;
        for (name, p) in model.named_parameters() {
            if name.ends_with("reward_done_head.reward_out.weight") {
                p.copy_from(&Tensor::zeros_like(&p).unwrap()).unwrap();
                set_w = true;
            } else if name.ends_with("reward_done_head.reward_out.bias") {
                p.copy_from(&Tensor::from_slice(&[100.0f32], [1]).unwrap()).unwrap();
                set_b = true;
            }
        }
        assert!(set_w && set_b, "expected reward_done_head.reward_out weight and bias");
    }
    model.eval();

    let frames = [make_test_image(32, 32, 31), make_test_image(32, 32, 32)];
    let sample_cfg = SampleConfig::new(OdeSolver::Euler, 1).with_deterministic_init(true);
    let action_space = ActionSpace::Discrete { names: vec!["left".into(), "stay".into(), "right".into()] };
    let nms = NmsConfig { conf: 0.05, ..NmsConfig::default() };

    let cfg = OmniPlannerConfig::new(
        PlannerConfig::exhaustive(1).with_survival_weighting(true),
        vec![OmniPlanObjective::Approach {
            actor_class: "actor".into(),
            target_class: "target".into(),
            weight: 5.0,
        }],
    )
    .with_nms(nms);

    let mut planner = OmniPlanner::new(model, sample_cfg, action_space, cfg).unwrap();
    assert!(!planner.scorer().uses_neural_reward());
    assert!(planner.scorer().needs_detections());

    // Object-only `Approach` skips neural reward decoding while still decoding `done_probs` for survival!
    let res = planner.plan_from_context_frames(&frames).unwrap();
    assert!(res.expected_return.is_finite());
    assert!((0.0..=1.0).contains(&res.survival_prob));

    // Enabling `NeuralReward` must now decode the extreme `100.0` reward logit and fail cleanly.
    planner.set_objectives(vec![OmniPlanObjective::NeuralReward { weight: 1.0 }]).unwrap();
    assert!(planner.scorer().uses_neural_reward());
    assert!(planner.plan_from_context_frames(&frames).is_err());
}

#[test]
fn gpu_omni_planner_alternating_emit_future_plan_key_isolation_and_eager_parity() {
    let Some(dev) = gpu() else { return };
    let _gpu_guard = crate::gpu_plan_lock();
    let model = make_tiny_model(WorldActionConfig::Discrete { num_actions: 3 }, 2, 8, false, 860);
    {
        let _g = no_grad();
        for (name, p) in model.named_parameters() {
            if name.contains("detect_head.cls.p3.out.bias") && p.dims() == [3] {
                p.copy_from(&Tensor::from_slice(&[0.8f32, 0.8, 0.2], [3]).unwrap()).unwrap();
            }
        }
    }
    model.eval();

    let mut gpu_model_planned = model.clone_weights().unwrap();
    gpu_model_planned.to_device(dev).unwrap();
    gpu_model_planned.eval();

    let mut gpu_model_eager = model.clone_weights().unwrap();
    gpu_model_eager.to_device(dev).unwrap();
    gpu_model_eager.eval();

    let frames = [make_test_image(32, 32, 41), make_test_image(32, 32, 42)];
    let sample_cfg = SampleConfig::new(OdeSolver::Euler, 1).with_deterministic_init(true);
    let action_space = ActionSpace::Discrete { names: vec!["left".into(), "stay".into(), "right".into()] };
    let nms = NmsConfig { conf: 0.1, ..NmsConfig::default() };

    let neural_objs = vec![OmniPlanObjective::NeuralReward { weight: 1.0 }];
    let approach_objs = vec![OmniPlanObjective::Approach {
        actor_class: "actor".into(),
        target_class: "target".into(),
        weight: 5.0,
    }];

    // BeamSearch(horizon=2, beam_width=2) executes 2 batched steps per planning call so warmup +
    // record happen on the first call and every subsequent call under the same `emit_future` key
    // replays 100% (2 of 2 steps).
    let cfg = OmniPlannerConfig::new(
        PlannerConfig::beam_search(2, 2).with_seed(71).with_warm_start(false),
        neural_objs.clone(),
    )
    .with_nms(nms);

    let mut planned =
        OmniPlanner::new(gpu_model_planned, sample_cfg, action_space.clone(), cfg.clone()).unwrap();
    let mut eager = OmniPlanner::new(gpu_model_eager, sample_cfg, action_space, cfg).unwrap();
    eager.engine().set_plans_enabled(false);

    // Phase 1: `NeuralReward` (`emit_future = false`) — warmup+record on tick 1, 2 replays on tick 2.
    let p1a = planned.plan_from_context_frames(&frames).unwrap();
    let e1a = eager.plan_from_context_frames(&frames).unwrap();
    assert!(planned.engine().state().last_future.is_none());
    assert_eq!(p1a.action_sequence, e1a.action_sequence);
    assert!((p1a.expected_return - e1a.expected_return).abs() < 1e-4);

    let p1b = planned.plan_from_context_frames(&frames).unwrap();
    let e1b = eager.plan_from_context_frames(&frames).unwrap();
    assert!(planned.engine().state().last_future.is_none());
    assert_eq!(p1b.action_sequence, e1b.action_sequence);
    assert!((p1b.expected_return - e1b.expected_return).abs() < 1e-4);
    assert_eq!(
        planned.engine().plan_replays(),
        2,
        "phase 1 (emit_future=false) should replay 2/2 steps, refusal={:?}",
        planned.engine().plan_refusal()
    );

    // Phase 2: switch to `Approach` (`emit_future = true`) on the SAME GPU engine.
    planned.set_objectives(approach_objs.clone()).unwrap();
    eager.set_objectives(approach_objs.clone()).unwrap();
    let p2a = planned.plan_from_context_frames(&frames).unwrap();
    let e2a = eager.plan_from_context_frames(&frames).unwrap();
    assert!(planned.engine().state().last_future.is_some());
    assert_eq!(p2a.action_sequence, e2a.action_sequence);
    assert!((p2a.expected_return - e2a.expected_return).abs() < 1e-4);

    let p2b = planned.plan_from_context_frames(&frames).unwrap();
    let e2b = eager.plan_from_context_frames(&frames).unwrap();
    assert!(planned.engine().state().last_future.is_some());
    assert_eq!(p2b.action_sequence, e2b.action_sequence);
    assert!((p2b.expected_return - e2b.expected_return).abs() < 1e-4);
    assert_eq!(
        planned.engine().plan_replays(),
        4,
        "phase 2 (emit_future=true) should record under its own key and replay 2/2 steps, refusal={:?}",
        planned.engine().plan_refusal()
    );

    // Phase 3: switch BACK to `NeuralReward` (`emit_future = false`) — immediate cached replay!
    planned.set_objectives(neural_objs).unwrap();
    eager.set_objectives(vec![OmniPlanObjective::NeuralReward { weight: 1.0 }]).unwrap();
    let p3 = planned.plan_from_context_frames(&frames).unwrap();
    let e3 = eager.plan_from_context_frames(&frames).unwrap();
    assert!(planned.engine().state().last_future.is_none());
    assert_eq!(p3.action_sequence, e3.action_sequence);
    assert!((p3.expected_return - e3.expected_return).abs() < 1e-4);
    assert_eq!(
        planned.engine().plan_replays(),
        6,
        "phase 3 switching back to emit_future=false must immediately replay cached plan"
    );

    // Phase 4: switch BACK to `Approach` (`emit_future = true`) — immediate cached replay!
    planned.set_objectives(approach_objs).unwrap();
    eager
        .set_objectives(vec![OmniPlanObjective::Approach {
            actor_class: "actor".into(),
            target_class: "target".into(),
            weight: 5.0,
        }])
        .unwrap();
    let p4 = planned.plan_from_context_frames(&frames).unwrap();
    let e4 = eager.plan_from_context_frames(&frames).unwrap();
    assert!(planned.engine().state().last_future.is_some());
    assert_eq!(p4.action_sequence, e4.action_sequence);
    assert!((p4.expected_return - e4.expected_return).abs() < 1e-4);
    assert_eq!(
        planned.engine().plan_replays(),
        8,
        "phase 4 switching back to emit_future=true must immediately replay cached plan"
    );
    assert_eq!(eager.engine().plan_replays(), 0);
}
