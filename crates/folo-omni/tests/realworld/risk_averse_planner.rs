//! Deterministic tests for risk-averse uncertainty-penalized [`OmniPlanner`]:
//! 2-critic ensemble disagreement LCB penalty & reliability gating, conservative safety asymmetry,
//! multi-replica flow uncertainty LCB, and serde/validation backward compatibility.

use crate::common::*;
use folo_api::{OmniAxis, OmniPlanObjective};
use folo_core::rng::Rng;
use folo_core::{Tensor, no_grad};
use folo_data::world::{Action, ActionSpace};
use folo_nn::Module;
use folo_nn::optim::{AdamW, GradAccumulator, Optimizer, StandardGroups};
use folo_omni::{
    FoloOmniModel, ObjectAwareBranchScorer, OmniActorCriticConfig, OmniCriticAgg, OmniPlanner,
    OmniPlannerConfig, OmniRlFeatureMode, OmniRolloutEngine,
};
use folo_world::{BatchedNoiseMode, PlannerConfig, SymlogTwoHot};

fn make_risk_model(num_actions: usize, seed: u64) -> FoloOmniModel {
    let mut rng = Rng::seed(seed);
    let cfg = tiny_disc_cfg([32, 32], 3, 2, num_actions)
        .with_class_names(vec!["actor".into(), "target".into(), "hazard".into()])
        .with_memory_channels(8)
        .with_reward_done(true)
        .with_object_prior(true);
    let model = FoloOmniModel::new(cfg, &mut rng).unwrap();
    with_named_params(&model, |name, p| {
        if ["spatial_proj.", "cond_fc2.", "out_conv.", "film.proj.", "fuse_out."]
            .iter()
            .any(|k| name.contains(k))
            || name.ends_with(".gamma")
        {
            p.copy_from(&Tensor::randn(p.dims(), 0.0, 0.25, &mut rng)).unwrap();
        } else if name.contains("cond_embed.") && name.ends_with(".weight") {
            p.copy_from(&p.mul_scalar(3.0).unwrap()).unwrap();
        } else if name.contains("reward_done_head.") {
            p.copy_from(&Tensor::zeros_like(p).unwrap()).unwrap();
        }
    });
    model.eval();
    model
}

#[test]
fn critic_ensemble_disagreement_lcb_and_reliability_gate() {
    let model = make_risk_model(2, 4101);
    let sample_cfg = sample_euler(1, true);
    let frames = test_images(32, 32, &[3, 19]);
    let space = ActionSpace::Discrete { names: vec!["risky_a".into(), "safe_b".into()] };

    let mut rollout = rollout_reset(model.clone_weights().unwrap(), &frames, 1, true, 17);
    let root_state = rollout.fork_state();

    let ac = new_ac(
        OmniActorCriticConfig::for_model(model.config())
            .with_feature_mode(OmniRlFeatureMode::LegacyPool)
            .with_hidden_dim(24)
            .with_num_layers(1)
            .with_num_critics(2)
            .with_critic_agg(OmniCriticAgg::Mean)
            .with_twohot(SymlogTwoHot::new(21, 5.0).unwrap()),
        4102,
    );

    let extract = |r: &mut OmniRolloutEngine<FoloOmniModel>, a: u32| {
        r.restore_state(&root_state).unwrap();
        let _ = r.step(&Action::Discrete(a)).unwrap();
        let _ng = no_grad();
        ac.extract_features_from_state(&model, r.state()).unwrap().as_tensor().clone()
    };
    let feats_ab = Tensor::cat(&[extract(&mut rollout, 0), extract(&mut rollout, 1)], 0).unwrap().detach();

    let targets_c0 = Tensor::from_slice(&[4.0f32, 1.5], [2]).unwrap();
    let targets_c1 = Tensor::from_slice(&[-0.5f32, 1.5], [2]).unwrap();
    let mut opt =
        AdamW::new(StandardGroups::from_module(ac.active_critics_module()).into_groups(0.08, 0.9, 0.0))
            .unwrap();
    let mut acc = GradAccumulator::new(&ac.critic_parameters());
    for _ in 0..80 {
        let logits = ac.forward_critic_logits(&feats_ab).unwrap();
        let loss = ac
            .twohot_loss_from_logits(&logits[0], &targets_c0, None)
            .unwrap()
            .add(&ac.twohot_loss_from_logits(&logits[1], &targets_c1, None).unwrap())
            .unwrap();
        acc.add(&loss.backward().unwrap()).unwrap();
        opt.step(&acc).unwrap();
        acc.zero();
    }
    ac.eval();

    let (mean_a, std_a, mean_b, std_b) = {
        let _ng = no_grad();
        let members = ac.predict_critic_values_per_member(&feats_ab).unwrap();
        let (v0, v1) = (members[0].to_vec::<f32>().unwrap(), members[1].to_vec::<f32>().unwrap());
        (
            0.5 * (v0[0] + v1[0]),
            0.5 * (v0[0] - v1[0]).abs(),
            0.5 * (v0[1] + v1[1]),
            0.5 * (v0[1] - v1[1]).abs(),
        )
    };
    assert!(mean_a > mean_b + 0.1 && std_a > 1.5 && std_b < 0.15);

    let cfg_neutral = OmniPlannerConfig::new(
        PlannerConfig::exhaustive(1).with_discount(1.0).with_survival_weighting(false),
        neural_obj(),
    )
    .with_value_weight(1.0)
    .with_critic_uncertainty_beta(0.0)
    .with_max_plan_uncertainty(Some(0.5));

    let mut planner = OmniPlanner::new(model, sample_cfg, space, cfg_neutral.clone())
        .unwrap()
        .with_actor_critic(ac)
        .unwrap();
    let rep_neutral = planner.plan_from_state_report(&root_state).unwrap();
    assert!(
        rep_neutral.plan.best_action == Action::Discrete(0)
            && rep_neutral.flow_return_std.is_none()
            && (rep_neutral.mean_horizon_reliability - 1.0).abs() < 1e-6
            && (rep_neutral.critic_std.unwrap() - std_a).abs() < 1e-4
            && !rep_neutral.reliable
    );
    assert_eq!(planner.plan_from_state(&root_state).unwrap(), rep_neutral.plan);

    planner.set_config(cfg_neutral.with_critic_uncertainty_beta(0.5)).unwrap();
    let rep_averse = planner.plan_from_state_report(&root_state).unwrap();
    assert!(
        rep_averse.plan.best_action == Action::Discrete(1)
            && (rep_averse.critic_std.unwrap() - std_b).abs() < 1e-4
            && rep_averse.reliable
    );
}

#[test]
fn conservative_safety_asymmetry_horizon_decay_and_confidence_weighting() {
    let classes: Vec<String> = ["actor", "target", "hazard"].iter().map(|s| (*s).into()).collect();
    let hw = [100usize, 100usize];
    let dets = vec![
        det_center(0, 0.8, 50.0, 50.0, 4.0),
        det_center(1, 0.5, 60.0, 50.0, 4.0),
        det_center(2, 0.4, 55.0, 50.0, 4.0),
    ];
    let mk_scorer = |obj| ObjectAwareBranchScorer::new(vec![obj], &classes, 3).unwrap();

    let approach_s = mk_scorer(OmniPlanObjective::Approach {
        actor_class: "actor".into(),
        target_class: "target".into(),
        weight: 4.0,
    });
    let align_s = mk_scorer(OmniPlanObjective::AlignAxis {
        actor_class: "actor".into(),
        target_class: "target".into(),
        axis: OmniAxis::X,
        weight: 2.0,
    });
    let visible_s = mk_scorer(OmniPlanObjective::KeepVisible { class_name: "target".into(), bonus: 3.0 });
    let avoid_s = mk_scorer(OmniPlanObjective::Avoid {
        actor_class: "actor".into(),
        hazard_class: "hazard".into(),
        min_dist_norm: 0.25,
        penalty: 5.0,
    });

    let (base_app, base_align, base_vis, base_avoid) = (
        approach_s.score_branch(&dets, hw, 0.0).unwrap(),
        align_s.score_branch(&dets, hw, 0.0).unwrap(),
        visible_s.score_branch(&dets, hw, 0.0).unwrap(),
        avoid_s.score_branch(&dets, hw, 0.0).unwrap(),
    );
    assert_eq!(base_app, approach_s.score_branch_with_reliability(&dets, hw, 0.0, 1.0, false).unwrap());
    assert_eq!(base_avoid, avoid_s.score_branch_with_reliability(&dets, hw, 0.0, 1.0, false).unwrap());

    let rel = (-0.5f64 * 4.0).exp();
    for (s, base, cw_scale, keep_full) in [
        (&approach_s, base_app, 0.4, false),
        (&align_s, base_align, 0.4, false),
        (&visible_s, base_vis, 0.5, false),
        (&avoid_s, base_avoid, 1.0, true),
    ] {
        let dec = s.score_branch_with_reliability(&dets, hw, 0.0, rel, false).unwrap();
        let cw = s.score_branch_with_reliability(&dets, hw, 0.0, 1.0, true).unwrap();
        if keep_full {
            assert!(dec == base && cw == base);
        } else {
            assert!((dec - base * rel).abs() < 1e-12 && dec < base && (cw - base * cw_scale).abs() < 1e-6);
        }
    }

    let model = make_risk_model(2, 4201);
    with_named_params(&model, |name, p| {
        if name.contains("detect_head.cls.p3.out.bias") {
            p.copy_from(&Tensor::from_slice(&[0.6f32, 0.6, 0.6], [3]).unwrap()).unwrap();
        }
    });
    let sample_cfg = sample_euler(1, true);
    let frames = test_images(32, 32, &[5, 11]);
    let space = ActionSpace::Discrete { names: vec!["left".into(), "right".into()] };
    let nms = nms_conf_iou(0.05, 0.5);
    let base_pcfg = PlannerConfig::exhaustive(2).with_discount(1.0).with_survival_weighting(false);

    let run_pair = |obj: Vec<OmniPlanObjective>| {
        let c_base = OmniPlannerConfig::new(base_pcfg.clone(), obj).with_nms(nms.clone());
        let c_dec =
            c_base.clone().with_horizon_reliability_decay(0.5).with_confidence_weighted_objectives(true);
        (
            OmniPlanner::new(model.clone_weights().unwrap(), sample_cfg, space.clone(), c_base)
                .unwrap()
                .plan_from_context_frames_report(&frames)
                .unwrap(),
            OmniPlanner::new(model.clone_weights().unwrap(), sample_cfg, space.clone(), c_dec)
                .unwrap()
                .plan_from_context_frames_report(&frames)
                .unwrap(),
        )
    };
    let (r_app_base, r_app_dec) = run_pair(vec![OmniPlanObjective::Approach {
        actor_class: "actor".into(),
        target_class: "target".into(),
        weight: 5.0,
    }]);
    let expected_mean_rel = (0.5 * ((-0.5f64).exp() + (-1.0f64).exp())) as f32;
    assert!(
        (r_app_dec.mean_horizon_reliability - expected_mean_rel).abs() < 1e-6
            && r_app_dec.plan.expected_return < r_app_base.plan.expected_return
    );

    let (r_av_base, r_av_dec) = run_pair(vec![OmniPlanObjective::Avoid {
        actor_class: "actor".into(),
        hazard_class: "hazard".into(),
        min_dist_norm: 1.5,
        penalty: 5.0,
    }]);
    assert!((r_av_dec.plan.expected_return - r_av_base.plan.expected_return).abs() < 1e-6);
}

#[test]
fn multi_replica_flow_uncertainty_lcb_and_deterministic_parity() {
    let model = make_risk_model(3, 4301);
    let mut rng = Rng::seed(4302);
    with_named_params(&model, |name, p| {
        if name.contains("reward_done_head.") && name.ends_with(".weight") {
            p.copy_from(&Tensor::randn(p.dims(), 0.0, 0.05, &mut rng)).unwrap();
        }
    });
    let frames = test_images(32, 32, &[7, 23]);
    let space = disc_space(3);
    let obj = neural_obj();

    let det_sample = sample_euler(1, true);
    for pcfg in [
        PlannerConfig::exhaustive(2).with_seed(13),
        PlannerConfig::beam_search(2, 2).with_seed(13),
        PlannerConfig::cem(2, 6, 3, 1).with_seed(13),
        PlannerConfig::mppi(2, 6, 1.0).with_iterations(1).with_seed(13),
    ] {
        let cfg_r1 = OmniPlannerConfig::new(pcfg.clone(), obj.clone()).with_uncertainty_replicas(1);
        let cfg_r2 = OmniPlannerConfig::new(pcfg, obj.clone())
            .with_uncertainty_replicas(2)
            .with_flow_uncertainty_beta(0.0);
        let r1 = OmniPlanner::new(model.clone_weights().unwrap(), det_sample, space.clone(), cfg_r1)
            .unwrap()
            .plan_from_context_frames_report(&frames)
            .unwrap();
        let r2 = OmniPlanner::new(model.clone_weights().unwrap(), det_sample, space.clone(), cfg_r2)
            .unwrap()
            .plan_from_context_frames_report(&frames)
            .unwrap();
        let fstd = r2.flow_return_std.unwrap();
        assert!(r1.flow_return_std.is_none() && fstd.is_finite() && fstd.abs() < 1e-6);
        assert!(
            r1.plan.action_sequence == r2.plan.action_sequence
                && (r1.plan.expected_return - r2.plan.expected_return).abs() < 1e-5
        );
    }

    let stoch_sample = sample_euler(1, false);
    let base_pcfg = PlannerConfig::exhaustive(1).with_seed(29).with_survival_weighting(false);
    let rb0 = OmniPlanner::new(
        model.clone_weights().unwrap(),
        stoch_sample,
        space.clone(),
        OmniPlannerConfig::new(base_pcfg.clone(), obj.clone())
            .with_uncertainty_replicas(3)
            .with_flow_uncertainty_beta(0.0),
    )
    .unwrap()
    .plan_from_context_frames_report(&frames)
    .unwrap();
    let rb2 = OmniPlanner::new(
        model,
        stoch_sample,
        space.clone(),
        OmniPlannerConfig::new(base_pcfg, obj.clone())
            .with_uncertainty_replicas(3)
            .with_flow_uncertainty_beta(2.0)
            .with_max_plan_uncertainty(Some(0.0)),
    )
    .unwrap()
    .plan_from_context_frames_report(&frames)
    .unwrap();
    let (s0, s2) = (rb0.flow_return_std.unwrap(), rb2.flow_return_std.unwrap());
    assert!(
        s0.is_finite()
            && s0 > 0.0
            && s2.is_finite()
            && s2 > 0.0
            && rb2.plan.expected_return < rb0.plan.expected_return
            && !rb2.reliable
    );

    let mut p_indep = OmniPlanner::new(
        make_risk_model(3, 4301),
        stoch_sample,
        space.clone(),
        OmniPlannerConfig::new(PlannerConfig::exhaustive(1).with_seed(29), obj.clone())
            .with_uncertainty_replicas(2),
    )
    .unwrap();
    p_indep.engine_mut().set_noise_mode(BatchedNoiseMode::Independent);
    assert!(p_indep.plan_from_context_frames_report(&frames).is_err());

    let m_beam = make_risk_model(3, 4301);
    let mut rng_b = Rng::seed(4302);
    with_named_params(&m_beam, |name, p| {
        if name.contains("reward_done_head.") && name.ends_with(".weight") {
            p.copy_from(&Tensor::randn(p.dims(), 0.0, 0.25, &mut rng_b)).unwrap();
        }
    });
    let exh_cfg = OmniPlannerConfig::new(
        PlannerConfig::exhaustive(1).with_seed(77).with_survival_weighting(false),
        obj.clone(),
    )
    .with_uncertainty_replicas(3)
    .with_flow_uncertainty_beta(4.0);
    let beam_cfg = OmniPlannerConfig::new(
        PlannerConfig::beam_search(1, 1).with_seed(77).with_survival_weighting(false),
        obj.clone(),
    )
    .with_uncertainty_replicas(3)
    .with_flow_uncertainty_beta(4.0);
    let r_exh = OmniPlanner::new(m_beam.clone_weights().unwrap(), stoch_sample, space.clone(), exh_cfg)
        .unwrap()
        .plan_from_context_frames_report(&frames)
        .unwrap();
    for bs in [4usize, 2] {
        let rb =
            planner_eng(m_beam.clone_weights().unwrap(), bs, 1, false, 77, space.clone(), beam_cfg.clone())
                .plan_from_context_frames_report(&frames)
                .unwrap();
        assert!(
            rb.plan.action_sequence == r_exh.plan.action_sequence
                && (rb.plan.expected_return - r_exh.plan.expected_return).abs() < 1e-5
        );
    }

    let r_49 = OmniPlanner::new(
        m_beam.clone_weights().unwrap(),
        det_sample,
        space.clone(),
        OmniPlannerConfig::new(
            PlannerConfig::exhaustive(1).with_seed(5).with_survival_weighting(false),
            obj.clone(),
        )
        .with_uncertainty_replicas(49)
        .with_max_plan_uncertainty(Some(0.0)),
    )
    .unwrap()
    .plan_from_context_frames_report(&frames)
    .unwrap();
    assert!(r_49.flow_return_std == Some(0.0) && r_49.reliable);

    let ac_q = new_ac(
        OmniActorCriticConfig::sota_for_model(m_beam.config())
            .with_hidden_dim(16)
            .with_num_layers(1)
            .with_num_critics(3),
        4399,
    );
    for pcfg in [
        PlannerConfig::cem(2, 4, 2, 2).with_seed(19),
        PlannerConfig::mppi(2, 4, 1.0).with_iterations(2).with_seed(19),
    ] {
        let mcfg = OmniPlannerConfig::new(pcfg, obj.clone())
            .with_uncertainty_replicas(2)
            .with_flow_uncertainty_beta(1.0)
            .with_critic_uncertainty_beta(1.0)
            .with_value_weight(0.0);
        let rep = OmniPlanner::new(m_beam.clone_weights().unwrap(), stoch_sample, space.clone(), mcfg)
            .unwrap()
            .plan_from_context_frames_with_actor_critic_report(&frames, &[], &ac_q)
            .unwrap();
        assert!(
            rep.plan.expected_return.is_finite()
                && rep.flow_return_std.is_some_and(|v| v.is_finite() && v >= 0.0)
                && rep.critic_std.is_some_and(|v| v.is_finite() && v >= 0.0)
        );
    }
}

#[test]
fn config_serde_backward_compat_and_validation() {
    let legacy_json = r#"{
        "planner": { "kind": "cem", "horizon": 4 },
        "objectives": [{ "kind": "neural_reward", "weight": 1.0 }],
        "value_weight": 0.5
    }"#;
    let cfg: OmniPlannerConfig = serde_json::from_str(legacy_json).unwrap();
    assert_eq!(
        (
            cfg.critic_uncertainty_beta,
            cfg.flow_uncertainty_beta,
            cfg.uncertainty_replicas,
            cfg.horizon_reliability_decay,
            cfg.confidence_weighted_objectives,
            cfg.max_plan_uncertainty
        ),
        (0.0, 0.0, 1, 0.0, false, None)
    );

    let space = disc_space(2);
    let classes = vec!["actor".into()];
    for bad in [
        OmniPlannerConfig::default().with_critic_uncertainty_beta(-0.1),
        OmniPlannerConfig::default().with_flow_uncertainty_beta(f32::NAN),
        OmniPlannerConfig::default().with_uncertainty_replicas(0),
        OmniPlannerConfig::default().with_horizon_reliability_decay(-1.0),
        OmniPlannerConfig::default().with_max_plan_uncertainty(Some(-0.01)),
        OmniPlannerConfig::default().with_max_plan_uncertainty(Some(f32::INFINITY)),
    ] {
        assert!(bad.validate(&space, &classes, 1).is_err());
    }
}
