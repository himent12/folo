//! Tests for `ObjectAwareBranchScorer`, zero-shot goal switching, all 4 `OmniPlanner` strategies
//! + `WorldValueHead` bootstrapping, object-only reward skipping, and GPU `emit_future` key isolation.

use folo_api::{OmniAxis, OmniPlanObjective};
use folo_core::rng::Rng;
use folo_core::{DType, Tensor, no_grad};
use folo_data::world::ActionSpace;
use folo_nn::Module;
use folo_world::{PlannerConfig, WorldActionConfig, WorldValueHead, WorldValueHeadConfig};

use folo_omni::{ObjectAwareBranchScorer, OmniPlanner, OmniPlannerConfig};

use super::*;

#[test]
fn object_aware_branch_scorer_analytical_and_validation() {
    let classes: Vec<String> = ["actor", "target", "hazard"].iter().map(|s| (*s).into()).collect();
    let hw = [100usize, 100usize];

    let s_nr =
        ObjectAwareBranchScorer::new(vec![OmniPlanObjective::NeuralReward { weight: 2.5 }], &classes, 3)
            .unwrap();
    assert!(
        !s_nr.needs_detections()
            && s_nr.uses_neural_reward()
            && (s_nr.score_branch(&[], hw, 3.0).unwrap() - 7.5).abs() < 1e-12
    );

    let dets = vec![
        det_center(0, 0.4, 90.0, 90.0, 2.0),
        det_center(0, 0.9, 20.0, 20.0, 2.0),
        det_center(1, 0.8, 80.0, 80.0, 2.0),
        det_center(1, 0.7, 50.0, 60.0, 2.0),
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
    assert!(s_app.needs_detections() && !s_app.uses_neural_reward());
    assert!(
        (s_app.score_branch(&dets, hw, 0.0).unwrap() - 4.0 * (1.0 - 0.5 / std::f64::consts::SQRT_2)).abs()
            < 1e-12
    );
    assert_eq!(s_app.score_branch(&[det_center(0, 0.9, 20.0, 20.0, 2.0)], hw, 0.0).unwrap(), 0.0);

    let dets_avoid = vec![
        det_center(0, 0.9, 50.0, 50.0, 2.0),
        det_center(2, 0.8, 60.0, 50.0, 2.0),
        det_center(2, 0.7, 50.0, 75.0, 2.0),
        det_center(2, 0.9, 95.0, 95.0, 2.0),
    ];
    let s_avoid = ObjectAwareBranchScorer::new(
        vec![OmniPlanObjective::Avoid {
            actor_class: "actor".into(),
            hazard_class: "hazard".into(),
            min_dist_norm: 0.5,
            penalty: -5.0,
        }],
        &classes,
        3,
    )
    .unwrap();
    assert!((s_avoid.score_branch(&dets_avoid, hw, 0.0).unwrap() - (-6.5)).abs() < 1e-12);

    let dets_align = vec![det_center(0, 0.9, 20.0, 80.0, 2.0), det_center(1, 0.9, 50.0, 70.0, 2.0)];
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
    assert!((s_ax.score_branch(&dets_align, hw, 0.0).unwrap() - (2.0 * 0.7 + 3.0 * 0.9)).abs() < 1e-12);

    let s_vis = ObjectAwareBranchScorer::new(
        vec![OmniPlanObjective::KeepVisible { class_name: "target".into(), bonus: 1.75 }],
        &classes,
        3,
    )
    .unwrap();
    assert!((s_vis.score_branch(&dets_align, hw, 0.0).unwrap() - 1.75).abs() < 1e-12);
    assert_eq!(s_vis.score_branch(&[det_center(0, 0.9, 20.0, 20.0, 2.0)], hw, 0.0).unwrap(), 0.0);

    for bad in [
        OmniPlanObjective::KeepVisible { class_name: "unknown".into(), bonus: 1.0 },
        OmniPlanObjective::Avoid {
            actor_class: "actor".into(),
            hazard_class: "hazard".into(),
            min_dist_norm: 0.0,
            penalty: 1.0,
        },
        OmniPlanObjective::NeuralReward { weight: f32::NAN },
    ] {
        assert!(ObjectAwareBranchScorer::new(vec![bad], &classes, 3).is_err());
    }
}

#[test]
fn omni_planner_zero_shot_goal_switching_and_object_only_skip() {
    let mut rng = Rng::seed(701);
    let cfg = tiny_disc_cfg([32, 32], 2, 2, 4)
        .with_class_names(vec!["actor".into(), "target".into()])
        .with_reward_done(true)
        .with_object_prior(true);
    let model = perturbed_model(cfg, &mut rng);
    with_named_params(&model, |name, p| {
        if name.contains("detect_head.cls.p3.out.bias") {
            p.copy_from(&Tensor::from_slice(&[0.9f32, 0.9], [2]).unwrap()).unwrap();
        } else if name.contains("cond_embed.") && name.ends_with(".weight") {
            p.copy_from(&p.mul_scalar(4.0).unwrap()).unwrap();
        } else if name.contains("future_adapter.film.proj.") {
            p.copy_from(&Tensor::randn(p.dims(), 0.0, 0.8, &mut rng)).unwrap();
        }
    });
    model.eval();
    let frames = test_images(32, 32, &[1, 2]);
    let sample_cfg = sample_euler(1, true);
    let mut planner = OmniPlanner::new(
        model,
        sample_cfg,
        disc_space(4),
        OmniPlannerConfig::new(
            PlannerConfig::exhaustive(1).with_survival_weighting(false),
            vec![OmniPlanObjective::Approach {
                actor_class: "actor".into(),
                target_class: "target".into(),
                weight: 10.0,
            }],
        )
        .with_nms(nms_conf_iou(0.15, 0.5)),
    )
    .unwrap();
    let plan_app = planner.plan_from_context_frames(&frames).unwrap();
    assert!(plan_app.branches_evaluated == 4 && plan_app.expected_return > 0.0);
    planner
        .set_objectives(vec![OmniPlanObjective::Avoid {
            actor_class: "actor".into(),
            hazard_class: "target".into(),
            min_dist_norm: 1.5,
            penalty: 10.0,
        }])
        .unwrap();
    assert_ne!(plan_app.best_action, planner.plan_from_context_frames(&frames).unwrap().best_action);

    let m2 = make_tiny_model(WorldActionConfig::Discrete { num_actions: 3 }, 2, 0, false, 840);
    with_named_params(&m2, |name, p| {
        if name.ends_with("reward_done_head.reward_out.weight") {
            p.copy_from(&Tensor::zeros_like(p).unwrap()).unwrap();
        } else if name.ends_with("reward_done_head.reward_out.bias") {
            p.copy_from(&Tensor::from_slice(&[100.0f32], [1]).unwrap()).unwrap();
        }
    });
    m2.eval();
    let mut pl2 = OmniPlanner::new(
        m2,
        sample_cfg,
        ActionSpace::Discrete { names: vec!["left".into(), "stay".into(), "right".into()] },
        OmniPlannerConfig::new(
            PlannerConfig::exhaustive(1).with_survival_weighting(true),
            vec![OmniPlanObjective::Approach {
                actor_class: "actor".into(),
                target_class: "target".into(),
                weight: 5.0,
            }],
        )
        .with_nms(nms_conf(0.05)),
    )
    .unwrap();
    let r = pl2.plan_from_context_frames(&frames).unwrap();
    assert!(r.expected_return.is_finite() && (0.0..=1.0).contains(&r.survival_prob));
    pl2.set_objectives(neural_obj()).unwrap();
    assert!(pl2.plan_from_context_frames(&frames).is_err());
}

#[test]
fn omni_planner_all_four_strategies_value_head_and_gpu_key_isolation() {
    let model = make_tiny_model(WorldActionConfig::Discrete { num_actions: 3 }, 2, 8, false, 801);
    let frames = test_images(32, 32, &[21, 22]);
    let sample_cfg = sample_euler(1, true);
    let space = ActionSpace::Discrete { names: vec!["left".into(), "stay".into(), "right".into()] };
    let nms = nms_conf(0.05);
    let objectives = vec![
        OmniPlanObjective::NeuralReward { weight: 1.0 },
        OmniPlanObjective::Approach {
            actor_class: "actor".into(),
            target_class: "target".into(),
            weight: 1.0,
        },
        OmniPlanObjective::KeepVisible { class_name: "actor".into(), bonus: 0.25 },
    ];

    let mut exhaustive_ret = 0.0f32;
    for (idx, pcfg) in [
        PlannerConfig::exhaustive(2).with_seed(11),
        PlannerConfig::beam_search(2, 2).with_seed(11),
        PlannerConfig::cem(2, 6, 3, 2).with_seed(11),
        PlannerConfig::mppi(2, 6, 0.8).with_iterations(2).with_seed(11),
    ]
    .into_iter()
    .enumerate()
    {
        let mut pl = OmniPlanner::new(
            model.clone_weights().unwrap(),
            sample_cfg,
            space.clone(),
            OmniPlannerConfig::new(pcfg, objectives.clone()).with_nms(nms.clone()),
        )
        .unwrap();
        let res1 = pl.plan_from_context_frames(&frames).unwrap();
        assert!(
            res1.action_sequence.len() == 2
                && res1.best_action == res1.action_sequence[0]
                && res1.expected_return.is_finite()
                && (0.0..=1.0).contains(&res1.survival_prob)
        );
        if idx == 0 {
            exhaustive_ret = res1.expected_return;
        } else {
            assert!(
                pl.warm_start_sequence().is_some()
                    && pl.plan_from_context_frames(&frames).unwrap().expected_return <= exhaustive_ret + 1e-4
            );
        }
    }

    let beam_cfg = OmniPlannerConfig::new(PlannerConfig::beam_search(2, 2).with_seed(19), objectives.clone())
        .with_nms(nms.clone());
    let rf = OmniPlanner::new(model.clone_weights().unwrap(), sample_cfg, space.clone(), beam_cfg.clone())
        .unwrap()
        .plan_from_context_frames(&frames)
        .unwrap();
    let rc = planner_eng(model.clone_weights().unwrap(), 2, 1, true, 19, space.clone(), beam_cfg)
        .plan_from_context_frames(&frames)
        .unwrap();
    assert!(
        rf.action_sequence == rc.action_sequence && (rf.expected_return - rc.expected_return).abs() < 1e-5
    );

    let cont_model = make_tiny_model(WorldActionConfig::Continuous { dim: 2 }, 2, 0, false, 805);
    let cont_sp = cont_space(2, -1.0, 1.0);
    for pcfg in [PlannerConfig::cem(2, 6, 3, 2).with_seed(23), PlannerConfig::mppi(2, 6, 1.0).with_seed(23)] {
        let mut pl = OmniPlanner::new(
            cont_model.clone_weights().unwrap(),
            sample_cfg,
            cont_sp.clone(),
            OmniPlannerConfig::new(pcfg, neural_obj()),
        )
        .unwrap();
        assert!(
            !pl.scorer().needs_detections()
                && pl.plan_from_context_frames(&frames).unwrap().expected_return.is_finite()
        );
    }

    let vh = WorldValueHead::new(WorldValueHeadConfig::new(3), &mut Rng::seed(811)).unwrap();
    vh.eval();
    let (gamma, vw) = (0.9f32, 0.75f32);
    let base_cfg = OmniPlannerConfig::new(
        PlannerConfig::exhaustive(1).with_discount(gamma).with_survival_weighting(true),
        neural_obj(),
    )
    .with_value_weight(vw);
    let mut single = rollout_reset(model.clone_weights().unwrap(), &frames, 1, true, 41);
    let root_state = single.fork_state();
    let res_plain =
        OmniPlanner::new(model.clone_weights().unwrap(), sample_cfg, space.clone(), base_cfg.clone())
            .unwrap()
            .plan_from_state(&root_state)
            .unwrap();
    let res_vh = OmniPlanner::new(model.clone_weights().unwrap(), sample_cfg, space.clone(), base_cfg)
        .unwrap()
        .plan_from_state_with_value_head(&root_state, &vh)
        .unwrap();
    single.restore_state(&root_state).unwrap();
    let st = single.step(&res_vh.best_action).unwrap();
    let v_h = {
        let _ng = no_grad();
        f64::from(
            vh.predict_value(&single.state().context.narrow(1, 3, 3).unwrap())
                .unwrap()
                .to_vec::<f32>()
                .unwrap()[0],
        )
    };
    let want = f64::from(st.reward().unwrap().unwrap())
        + f64::from(gamma) * (1.0 - f64::from(st.done_prob().unwrap().unwrap())) * f64::from(vw) * v_h;
    assert!((f64::from(res_vh.expected_return) - want).abs() < 1e-4);
    if v_h.abs() > 1e-4 && res_plain.best_action == res_vh.best_action {
        assert!((res_vh.expected_return - res_plain.expected_return).abs() > 1e-5);
    }

    let Some(dev) = gpu() else { return };
    let _gpu_guard = gpu_plan_lock();
    let mut gpu_vh = WorldValueHead::new(WorldValueHeadConfig::new(3), &mut Rng::seed(811)).unwrap();
    gpu_vh.to_device(dev).unwrap();
    gpu_vh.eval();
    let gpu_cfg = OmniPlannerConfig::new(PlannerConfig::beam_search(2, 2).with_seed(11), objectives)
        .with_nms(nms.clone())
        .with_value_weight(0.5);
    let c_res = OmniPlanner::new(model.clone_weights().unwrap(), sample_cfg, space.clone(), gpu_cfg.clone())
        .unwrap()
        .plan_from_context_frames_with_value_head(&frames, &[], &vh)
        .unwrap();
    let mut g_beam =
        OmniPlanner::new(clone_eval_on(&model, dev, DType::F32), sample_cfg, space.clone(), gpu_cfg)
            .unwrap()
            .with_value_head(gpu_vh)
            .unwrap();
    assert!(
        (g_beam.plan_from_context_frames(&frames).unwrap().expected_return - c_res.expected_return).abs()
            < 5e-2
    );
    let _ = g_beam.plan_from_context_frames(&frames).unwrap();
    assert_eq!(g_beam.engine().plan_replays(), 2, "refusal={:?}", g_beam.engine().plan_refusal());

    let neural = neural_obj();
    let approach = vec![OmniPlanObjective::Approach {
        actor_class: "actor".into(),
        target_class: "target".into(),
        weight: 5.0,
    }];
    let iso_cfg = OmniPlannerConfig::new(
        PlannerConfig::beam_search(2, 2).with_seed(71).with_warm_start(false),
        neural.clone(),
    )
    .with_nms(nms);
    let mut planned =
        OmniPlanner::new(clone_eval_on(&model, dev, DType::F32), sample_cfg, space.clone(), iso_cfg.clone())
            .unwrap();
    let mut eager =
        OmniPlanner::new(clone_eval_on(&model, dev, DType::F32), sample_cfg, space, iso_cfg).unwrap();
    eager.engine().set_plans_enabled(false);
    for (objs, want_fp, ticks, want_replays) in [
        (&neural, false, 2usize, 2u64),
        (&approach, true, 2, 4),
        (&neural, false, 1, 6),
        (&approach, true, 1, 8),
    ] {
        planned.set_objectives(objs.clone()).unwrap();
        eager.set_objectives(objs.clone()).unwrap();
        for _ in 0..ticks {
            let (p, e) = (
                planned.plan_from_context_frames(&frames).unwrap(),
                eager.plan_from_context_frames(&frames).unwrap(),
            );
            assert!(
                planned.engine().state().last_future.is_some() == want_fp
                    && p.action_sequence == e.action_sequence
                    && (p.expected_return - e.expected_return).abs() < 1e-4
            );
        }
        assert_eq!(planned.engine().plan_replays(), want_replays);
    }
    assert_eq!(eager.engine().plan_replays(), 0);
}
