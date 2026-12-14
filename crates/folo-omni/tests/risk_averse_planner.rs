//! Deterministic tests for risk-averse uncertainty-penalized [`OmniPlanner`]:
//! - 2-critic ensemble disagreement LCB penalty (`critic_uncertainty_beta`) & reliability gating
//!   (`max_plan_uncertainty` / `OmniPlanReport::reliable`)
//! - Conservative safety asymmetry (`horizon_reliability_decay` & `confidence_weighted_objectives`
//!   attenuate optimistic `Approach`/`AlignAxis`/`KeepVisible` while keeping `Avoid` full strength)
//! - Multi-replica flow uncertainty LCB (`uncertainty_replicas > 1`, `flow_uncertainty_beta`) and
//!   exact parity with `uncertainty_replicas = 1` under deterministic noise
//! - Backward-compatible serde defaults & config validation.

use folo_api::{OmniAxis, OmniPlanObjective};
use folo_core::rng::Rng;
use folo_core::{Tensor, no_grad};
use folo_data::Image;
use folo_data::world::{Action, ActionSpace};
use folo_nn::Module;
use folo_nn::optim::{AdamW, GradAccumulator, Optimizer, StandardGroups};
use folo_omni::{
    FoloOmniModel, ObjectAwareBranchScorer, OmniActorCritic, OmniActorCriticConfig, OmniCriticAgg,
    OmniModelConfig, OmniPlanner, OmniPlannerConfig, OmniRlFeatureMode, OmniRolloutEngine, OmniScale,
};
use folo_vision::boxes::Xyxy;
use folo_vision::nms::{Detection, NmsConfig};
use folo_world::{OdeSolver, PlannerConfig, SampleConfig, SymlogTwoHot, WorldActionConfig};

fn make_img(phase: u8) -> Image {
    let mut data = Vec::with_capacity(32 * 32 * 3);
    for y in 0..32u32 {
        for x in 0..32u32 {
            data.extend_from_slice(&[
                ((x * 7 + phase as u32 * 19) & 0xFF) as u8,
                ((y * 11 + phase as u32 * 31) & 0xFF) as u8,
                (((x + y) * 5 + phase as u32 * 13) & 0xFF) as u8,
            ]);
        }
    }
    Image { width: 32, height: 32, data }
}

fn make_tiny_model(num_actions: usize, seed: u64) -> FoloOmniModel {
    let mut rng = Rng::seed(seed);
    let cfg = OmniModelConfig::new(
        OmniScale::TinyTest,
        [32, 32],
        3,
        2,
        WorldActionConfig::Discrete { num_actions },
    )
    .with_class_names(vec!["actor".into(), "target".into(), "hazard".into()])
    .with_memory_channels(8)
    .with_reward_done(true)
    .with_object_prior(true);
    let model = FoloOmniModel::new(cfg, &mut rng).unwrap();
    {
        let _ng = no_grad();
        for (name, p) in model.named_parameters() {
            if ["spatial_proj.", "cond_fc2.", "out_conv.", "film.proj.", "fuse_out."]
                .iter()
                .any(|k| name.contains(k))
                || name.ends_with(".gamma")
            {
                p.copy_from(&Tensor::randn(p.dims(), 0.0, 0.25, &mut rng)).unwrap();
            } else if name.contains("cond_embed.") && name.ends_with(".weight") {
                p.copy_from(&p.mul_scalar(3.0).unwrap()).unwrap();
            } else if name.contains("reward_done_head.") {
                p.copy_from(&Tensor::zeros_like(&p).unwrap()).unwrap();
            }
        }
    }
    model.eval();
    model
}

fn det(class: u32, score: f32, cx: f32, cy: f32, half: f32) -> Detection {
    Detection { bbox: Xyxy { x1: cx - half, y1: cy - half, x2: cx + half, y2: cy + half }, score, class }
}

#[test]
fn critic_ensemble_disagreement_lcb_and_reliability_gate() {
    let model = make_tiny_model(2, 4101);
    let sample_cfg = SampleConfig::new(OdeSolver::Euler, 1).with_deterministic_init(true);
    let frames = [make_img(3), make_img(19)];
    let space = ActionSpace::Discrete { names: vec!["risky_a".into(), "safe_b".into()] };

    // Extract the exact terminal RL feature vectors for Action::Discrete(0) (A) and Action::Discrete(1) (B).
    let mut rollout = OmniRolloutEngine::new(model.clone_weights().unwrap(), sample_cfg, 17).unwrap();
    rollout.reset_frames(&frames, Some(17)).unwrap();
    let root_state = rollout.fork_state();

    let ac_cfg = OmniActorCriticConfig::for_model(model.config())
        .with_feature_mode(OmniRlFeatureMode::LegacyPool)
        .with_hidden_dim(24)
        .with_num_layers(1)
        .with_num_critics(2)
        .with_critic_agg(OmniCriticAgg::Mean)
        .with_twohot(SymlogTwoHot::new(21, 5.0).unwrap());
    let ac = OmniActorCritic::new(ac_cfg, &mut Rng::seed(4102)).unwrap();

    let feat_a = {
        rollout.restore_state(&root_state).unwrap();
        let _ = rollout.step(&Action::Discrete(0)).unwrap();
        let _ng = no_grad();
        ac.extract_features_from_state(&model, rollout.state()).unwrap().as_tensor().clone()
    };
    let feat_b = {
        rollout.restore_state(&root_state).unwrap();
        let _ = rollout.step(&Action::Discrete(1)).unwrap();
        let _ng = no_grad();
        ac.extract_features_from_state(&model, rollout.state()).unwrap().as_tensor().clone()
    };
    let feats_ab = Tensor::cat(&[feat_a, feat_b], 0).unwrap().detach();

    // Fit critic 0 -> [4.0, 1.5] and critic 1 -> [-0.5, 1.5]:
    // Action A has higher mean (~1.75) AND high epistemic disagreement (std ~2.25);
    // Action B has slightly lower mean (~1.50) AND near-zero disagreement (std ~0.0).
    let targets_c0 = Tensor::from_slice(&[4.0f32, 1.5], [2]).unwrap();
    let targets_c1 = Tensor::from_slice(&[-0.5f32, 1.5], [2]).unwrap();
    let mut opt =
        AdamW::new(StandardGroups::from_module(ac.active_critics_module()).into_groups(0.08, 0.9, 0.0))
            .unwrap();
    let mut acc = GradAccumulator::new(&ac.critic_parameters());
    for _ in 0..80 {
        let logits = ac.forward_critic_logits(&feats_ab).unwrap();
        let l0 = ac.twohot_loss_from_logits(&logits[0], &targets_c0, None).unwrap();
        let l1 = ac.twohot_loss_from_logits(&logits[1], &targets_c1, None).unwrap();
        let loss = l0.add(&l1).unwrap();
        acc.add(&loss.backward().unwrap()).unwrap();
        opt.step(&acc).unwrap();
        acc.zero();
    }
    ac.eval();

    // Verify fitted critic values directly before planning.
    let (mean_a, std_a, mean_b, std_b) = {
        let _ng = no_grad();
        let members = ac.predict_critic_values_per_member(&feats_ab).unwrap();
        let v0 = members[0].to_vec::<f32>().unwrap();
        let v1 = members[1].to_vec::<f32>().unwrap();
        let ma = 0.5 * (v0[0] + v1[0]);
        let mb = 0.5 * (v0[1] + v1[1]);
        let sa = 0.5 * (v0[0] - v1[0]).abs();
        let sb = 0.5 * (v0[1] - v1[1]).abs();
        (ma, sa, mb, sb)
    };
    assert!(mean_a > mean_b + 0.1, "expected mean_a ({mean_a}) > mean_b ({mean_b})");
    assert!(std_a > 1.5 && std_b < 0.15, "expected std_a ({std_a}) >> std_b ({std_b})");

    // 1. beta = 0.0 chooses high-mean risky Action A, and report.reliable flips false when std > threshold.
    let cfg_risk_neutral = OmniPlannerConfig::new(
        PlannerConfig::exhaustive(1).with_discount(1.0).with_survival_weighting(false),
        vec![OmniPlanObjective::NeuralReward { weight: 1.0 }],
    )
    .with_value_weight(1.0)
    .with_critic_uncertainty_beta(0.0)
    .with_max_plan_uncertainty(Some(0.5));

    let mut planner = OmniPlanner::new(model, sample_cfg, space, cfg_risk_neutral.clone())
        .unwrap()
        .with_actor_critic(ac)
        .unwrap();
    let rep_neutral = planner.plan_from_state_report(&root_state).unwrap();
    assert_eq!(rep_neutral.plan.best_action, Action::Discrete(0));
    assert_eq!(rep_neutral.flow_return_std, None);
    assert!((rep_neutral.mean_horizon_reliability - 1.0).abs() < 1e-6);
    let std_neutral = rep_neutral.critic_std.expect("critic_std reported");
    assert!((std_neutral - std_a).abs() < 1e-4, "std_neutral={std_neutral} vs std_a={std_a}");
    assert!(!rep_neutral.reliable, "expected unreliable when critic_std ({std_neutral}) > 0.5");

    // Verify plan_from_state matches plan_from_state_report().plan exactly.
    let legacy_plan = planner.plan_from_state(&root_state).unwrap();
    assert_eq!(legacy_plan, rep_neutral.plan);

    // 2. beta > 0.0 penalizes Action A's epistemic disagreement and switches to safe Action B,
    //    flipping report.reliable back to true!
    let cfg_risk_averse = cfg_risk_neutral.with_critic_uncertainty_beta(0.5);
    planner.set_config(cfg_risk_averse).unwrap();
    let rep_averse = planner.plan_from_state_report(&root_state).unwrap();
    assert_eq!(rep_averse.plan.best_action, Action::Discrete(1));
    let std_averse = rep_averse.critic_std.expect("critic_std reported");
    assert!((std_averse - std_b).abs() < 1e-4, "std_averse={std_averse} vs std_b={std_b}");
    assert!(rep_averse.reliable, "expected reliable when critic_std ({std_averse}) <= 0.5");
}

#[test]
fn conservative_safety_asymmetry_horizon_decay_and_confidence_weighting() {
    let classes: Vec<String> = ["actor", "target", "hazard"].iter().map(|s| (*s).into()).collect();
    let hw = [100usize, 100usize];
    let dets = vec![
        det(0, 0.8, 50.0, 50.0, 4.0), // actor (score 0.8)
        det(1, 0.5, 60.0, 50.0, 4.0), // target (score 0.5)
        det(2, 0.4, 55.0, 50.0, 4.0), // hazard (score 0.4, dist 0.05 < min_dist 0.25)
    ];

    let approach_scorer = ObjectAwareBranchScorer::new(
        vec![OmniPlanObjective::Approach {
            actor_class: "actor".into(),
            target_class: "target".into(),
            weight: 4.0,
        }],
        &classes,
        3,
    )
    .unwrap();
    let align_scorer = ObjectAwareBranchScorer::new(
        vec![OmniPlanObjective::AlignAxis {
            actor_class: "actor".into(),
            target_class: "target".into(),
            axis: OmniAxis::X,
            weight: 2.0,
        }],
        &classes,
        3,
    )
    .unwrap();
    let visible_scorer = ObjectAwareBranchScorer::new(
        vec![OmniPlanObjective::KeepVisible { class_name: "target".into(), bonus: 3.0 }],
        &classes,
        3,
    )
    .unwrap();
    let avoid_scorer = ObjectAwareBranchScorer::new(
        vec![OmniPlanObjective::Avoid {
            actor_class: "actor".into(),
            hazard_class: "hazard".into(),
            min_dist_norm: 0.25,
            penalty: 5.0,
        }],
        &classes,
        3,
    )
    .unwrap();

    // Baseline (reliability = 1.0, confidence_weighted = false) matches legacy score_branch exactly.
    let base_app = approach_scorer.score_branch(&dets, hw, 0.0).unwrap();
    let base_align = align_scorer.score_branch(&dets, hw, 0.0).unwrap();
    let base_vis = visible_scorer.score_branch(&dets, hw, 0.0).unwrap();
    let base_avoid = avoid_scorer.score_branch(&dets, hw, 0.0).unwrap();
    assert_eq!(base_app, approach_scorer.score_branch_with_reliability(&dets, hw, 0.0, 1.0, false).unwrap());
    assert_eq!(base_avoid, avoid_scorer.score_branch_with_reliability(&dets, hw, 0.0, 1.0, false).unwrap());

    // Horizon reliability decay (e.g. exp(-0.5 * 4) ~ 0.1353) discounts Approach/AlignAxis/KeepVisible
    // while keeping Avoid penalty at 100% full conservative strength!
    let rel = (-0.5f64 * 4.0).exp();
    let dec_app = approach_scorer.score_branch_with_reliability(&dets, hw, 0.0, rel, false).unwrap();
    let dec_align = align_scorer.score_branch_with_reliability(&dets, hw, 0.0, rel, false).unwrap();
    let dec_vis = visible_scorer.score_branch_with_reliability(&dets, hw, 0.0, rel, false).unwrap();
    let dec_avoid = avoid_scorer.score_branch_with_reliability(&dets, hw, 0.0, rel, false).unwrap();
    assert!((dec_app - base_app * rel).abs() < 1e-12 && dec_app < base_app);
    assert!((dec_align - base_align * rel).abs() < 1e-12 && dec_align < base_align);
    assert!((dec_vis - base_vis * rel).abs() < 1e-12 && dec_vis < base_vis);
    assert_eq!(dec_avoid, base_avoid, "Avoid hazard penalty must NOT be attenuated by reliability decay");

    // Confidence-weighted objectives scale Approach/AlignAxis by actor_conf * target_conf (0.8 * 0.5 = 0.4)
    // and KeepVisible by target_conf (0.5), while keeping Avoid penalty at 100% full conservative strength!
    let cw_app = approach_scorer.score_branch_with_reliability(&dets, hw, 0.0, 1.0, true).unwrap();
    let cw_align = align_scorer.score_branch_with_reliability(&dets, hw, 0.0, 1.0, true).unwrap();
    let cw_vis = visible_scorer.score_branch_with_reliability(&dets, hw, 0.0, 1.0, true).unwrap();
    let cw_avoid = avoid_scorer.score_branch_with_reliability(&dets, hw, 0.0, 1.0, true).unwrap();
    assert!((cw_app - base_app * 0.4).abs() < 1e-6);
    assert!((cw_align - base_align * 0.4).abs() < 1e-6);
    assert!((cw_vis - base_vis * 0.5).abs() < 1e-6);
    assert_eq!(cw_avoid, base_avoid, "Avoid hazard penalty must NOT be attenuated by confidence weighting");

    // End-to-end OmniPlanner multi-step check: Approach return shrinks with decay & confidence weighting,
    // Avoid return stays bit-identical, and mean_horizon_reliability matches exp(-lambda * h) average.
    let model = make_tiny_model(2, 4201);
    {
        let _ng = no_grad();
        for (name, p) in model.named_parameters() {
            if name.contains("detect_head.cls.p3.out.bias") {
                p.copy_from(&Tensor::from_slice(&[0.6f32, 0.6, 0.6], [3]).unwrap()).unwrap();
            }
        }
    }
    let sample_cfg = SampleConfig::new(OdeSolver::Euler, 1).with_deterministic_init(true);
    let frames = [make_img(5), make_img(11)];
    let space = ActionSpace::Discrete { names: vec!["left".into(), "right".into()] };
    let nms = NmsConfig { conf: 0.05, iou: 0.5, ..NmsConfig::default() };

    let app_obj = vec![OmniPlanObjective::Approach {
        actor_class: "actor".into(),
        target_class: "target".into(),
        weight: 5.0,
    }];
    let avoid_obj = vec![OmniPlanObjective::Avoid {
        actor_class: "actor".into(),
        hazard_class: "hazard".into(),
        min_dist_norm: 1.5,
        penalty: 5.0,
    }];
    let base_pcfg = PlannerConfig::exhaustive(2).with_discount(1.0).with_survival_weighting(false);

    let cfg_app_base = OmniPlannerConfig::new(base_pcfg.clone(), app_obj.clone()).with_nms(nms.clone());
    let cfg_app_dec =
        cfg_app_base.clone().with_horizon_reliability_decay(0.5).with_confidence_weighted_objectives(true);

    let mut p_app_base =
        OmniPlanner::new(model.clone_weights().unwrap(), sample_cfg, space.clone(), cfg_app_base).unwrap();
    let mut p_app_dec =
        OmniPlanner::new(model.clone_weights().unwrap(), sample_cfg, space.clone(), cfg_app_dec).unwrap();
    let r_app_base = p_app_base.plan_from_context_frames_report(&frames).unwrap();
    let r_app_dec = p_app_dec.plan_from_context_frames_report(&frames).unwrap();
    let expected_mean_rel = (0.5 * ((-0.5f64).exp() + (-1.0f64).exp())) as f32;
    assert!((r_app_dec.mean_horizon_reliability - expected_mean_rel).abs() < 1e-6);
    assert!(
        r_app_dec.plan.expected_return < r_app_base.plan.expected_return,
        "expected decayed+conf-weighted Approach return ({}) < base ({})",
        r_app_dec.plan.expected_return,
        r_app_base.plan.expected_return
    );

    let cfg_av_base = OmniPlannerConfig::new(base_pcfg, avoid_obj).with_nms(nms);
    let cfg_av_dec =
        cfg_av_base.clone().with_horizon_reliability_decay(0.5).with_confidence_weighted_objectives(true);
    let mut p_av_base =
        OmniPlanner::new(model.clone_weights().unwrap(), sample_cfg, space.clone(), cfg_av_base).unwrap();
    let mut p_av_dec = OmniPlanner::new(model, sample_cfg, space, cfg_av_dec).unwrap();
    let r_av_base = p_av_base.plan_from_context_frames_report(&frames).unwrap();
    let r_av_dec = p_av_dec.plan_from_context_frames_report(&frames).unwrap();
    assert!(
        (r_av_dec.plan.expected_return - r_av_base.plan.expected_return).abs() < 1e-6,
        "Avoid return should stay full conservative strength: {} vs {}",
        r_av_dec.plan.expected_return,
        r_av_base.plan.expected_return
    );
}

#[test]
fn multi_replica_flow_uncertainty_lcb_and_deterministic_parity() {
    let model = make_tiny_model(3, 4301);
    // Give reward head small non-zero weights so trajectories have non-trivial finite symlog rewards.
    {
        let mut rng = Rng::seed(4302);
        let _ng = no_grad();
        for (name, p) in model.named_parameters() {
            if name.contains("reward_done_head.") && name.ends_with(".weight") {
                p.copy_from(&Tensor::randn(p.dims(), 0.0, 0.05, &mut rng)).unwrap();
            }
        }
    }
    let frames = [make_img(7), make_img(23)];
    let space = ActionSpace::Discrete { names: vec!["a0".into(), "a1".into(), "a2".into()] };
    let obj = vec![OmniPlanObjective::NeuralReward { weight: 1.0 }];

    // 1. Deterministic flow noise: replicas = 2 with beta = 0.0 matches replicas = 1 across all 4 strategies!
    let det_sample = SampleConfig::new(OdeSolver::Euler, 1).with_deterministic_init(true);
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
        let mut p1 =
            OmniPlanner::new(model.clone_weights().unwrap(), det_sample, space.clone(), cfg_r1).unwrap();
        let mut p2 =
            OmniPlanner::new(model.clone_weights().unwrap(), det_sample, space.clone(), cfg_r2).unwrap();
        let r1 = p1.plan_from_context_frames_report(&frames).unwrap();
        let r2 = p2.plan_from_context_frames_report(&frames).unwrap();
        assert_eq!(r1.flow_return_std, None);
        let fstd = r2.flow_return_std.expect("replicas = 2 must report flow_return_std");
        assert!(fstd.is_finite() && fstd.abs() < 1e-6, "deterministic noise flow_return_std={fstd}");
        assert_eq!(r1.plan.action_sequence, r2.plan.action_sequence);
        assert!((r1.plan.expected_return - r2.plan.expected_return).abs() < 1e-5);
    }

    // 2. Stochastic flow noise: replicas = 3 produces finite flow_return_std and LCB reduces expected_return.
    let stoch_sample = SampleConfig::new(OdeSolver::Euler, 1).with_deterministic_init(false);
    let base_pcfg = PlannerConfig::exhaustive(1).with_seed(29).with_survival_weighting(false);
    let cfg_b0 = OmniPlannerConfig::new(base_pcfg.clone(), obj.clone())
        .with_uncertainty_replicas(3)
        .with_flow_uncertainty_beta(0.0);
    let cfg_b2 = OmniPlannerConfig::new(base_pcfg, obj)
        .with_uncertainty_replicas(3)
        .with_flow_uncertainty_beta(2.0)
        .with_max_plan_uncertainty(Some(0.0));
    let mut pb0 =
        OmniPlanner::new(model.clone_weights().unwrap(), stoch_sample, space.clone(), cfg_b0).unwrap();
    let mut pb2 = OmniPlanner::new(model, stoch_sample, space, cfg_b2).unwrap();
    let rb0 = pb0.plan_from_context_frames_report(&frames).unwrap();
    let rb2 = pb2.plan_from_context_frames_report(&frames).unwrap();
    let s0 = rb0.flow_return_std.expect("flow_return_std");
    let s2 = rb2.flow_return_std.expect("flow_return_std");
    assert!(
        s0.is_finite() && s0 > 0.0 && s2.is_finite() && s2 > 0.0,
        "stochastic replicas must vary: s0={s0}, s2={s2}"
    );
    assert!(
        rb2.plan.expected_return < rb0.plan.expected_return,
        "positive flow_uncertainty_beta must strictly lower LCB expected_return: {} vs {}",
        rb2.plan.expected_return,
        rb0.plan.expected_return
    );
    assert!(!rb2.reliable, "flow_return_std ({s2}) > 0.0 must flip reliable=false");

    // 3. uncertainty_replicas > 1 must reject BatchedNoiseMode::Independent (which breaks CRN).
    let mut p_indep = OmniPlanner::new(
        make_tiny_model(3, 4301),
        stoch_sample,
        ActionSpace::Discrete { names: vec!["a0".into(), "a1".into(), "a2".into()] },
        OmniPlannerConfig::new(
            PlannerConfig::exhaustive(1).with_seed(29),
            vec![OmniPlanObjective::NeuralReward { weight: 1.0 }],
        )
        .with_uncertainty_replicas(2),
    )
    .unwrap();
    p_indep.engine_mut().set_noise_mode(folo_world::BatchedNoiseMode::Independent);
    assert!(
        p_indep.plan_from_context_frames_report(&frames).is_err(),
        "uncertainty_replicas > 1 must reject BatchedNoiseMode::Independent"
    );

    // 4. BeamSearch (both in-place AND chunked with beam_width=1) applies flow LCB BEFORE pruning,
    //    matching exhaustive search at horizon=1 on the same stochastic replicas!
    let space3 = ActionSpace::Discrete { names: vec!["a0".into(), "a1".into(), "a2".into()] };
    let obj_rew = vec![OmniPlanObjective::NeuralReward { weight: 1.0 }];
    let m_beam = make_tiny_model(3, 4301);
    {
        let mut rng = Rng::seed(4302);
        let _ng = no_grad();
        for (name, p) in m_beam.named_parameters() {
            if name.contains("reward_done_head.") && name.ends_with(".weight") {
                p.copy_from(&Tensor::randn(p.dims(), 0.0, 0.25, &mut rng)).unwrap();
            }
        }
    }
    let exh_cfg = OmniPlannerConfig::new(
        PlannerConfig::exhaustive(1).with_seed(77).with_survival_weighting(false),
        obj_rew.clone(),
    )
    .with_uncertainty_replicas(3)
    .with_flow_uncertainty_beta(4.0);
    let beam_cfg = OmniPlannerConfig::new(
        PlannerConfig::beam_search(1, 1).with_seed(77).with_survival_weighting(false),
        obj_rew.clone(),
    )
    .with_uncertainty_replicas(3)
    .with_flow_uncertainty_beta(4.0);

    let mut p_exh =
        OmniPlanner::new(m_beam.clone_weights().unwrap(), stoch_sample, space3.clone(), exh_cfg).unwrap();
    let eng_bip =
        folo_omni::BatchedOmniRolloutEngine::new(m_beam.clone_weights().unwrap(), stoch_sample, 4, 77)
            .unwrap();
    let mut p_bip = OmniPlanner::from_engine(eng_bip, space3.clone(), beam_cfg.clone()).unwrap();
    let eng_bch =
        folo_omni::BatchedOmniRolloutEngine::new(m_beam.clone_weights().unwrap(), stoch_sample, 2, 77)
            .unwrap();
    let mut p_bch = OmniPlanner::from_engine(eng_bch, space3.clone(), beam_cfg).unwrap();
    let r_exh = p_exh.plan_from_context_frames_report(&frames).unwrap();
    let r_bip = p_bip.plan_from_context_frames_report(&frames).unwrap();
    let r_bch = p_bch.plan_from_context_frames_report(&frames).unwrap();
    assert_eq!(
        r_bip.plan.action_sequence, r_exh.plan.action_sequence,
        "in-place beam must match exhaustive LCB"
    );
    assert_eq!(
        r_bch.plan.action_sequence, r_exh.plan.action_sequence,
        "chunked beam must match exhaustive LCB"
    );
    assert!((r_bip.plan.expected_return - r_exh.plan.expected_return).abs() < 1e-5);
    assert!((r_bch.plan.expected_return - r_exh.plan.expected_return).abs() < 1e-5);

    // 5. Constant returns across 49 replicas must yield exact 0.0 variance and remain reliable with limit 0.0!
    let cfg_49 = OmniPlannerConfig::new(
        PlannerConfig::exhaustive(1).with_seed(5).with_survival_weighting(false),
        obj_rew.clone(),
    )
    .with_uncertainty_replicas(49)
    .with_max_plan_uncertainty(Some(0.0));
    let mut p_49 =
        OmniPlanner::new(m_beam.clone_weights().unwrap(), det_sample, space3.clone(), cfg_49).unwrap();
    let r_49 = p_49.plan_from_context_frames_report(&frames).unwrap();
    assert_eq!(
        r_49.flow_return_std,
        Some(0.0),
        "49 identical deterministic replicas must have exact 0.0 std"
    );
    assert!(r_49.reliable, "exact 0.0 std with max_plan_uncertainty=Some(0.0) must remain reliable");

    // 6. Mixed Actor-Critic + multi-replica CEM & MPPI (2 iterations) with use_q_critic=true and value_weight=0.0.
    let ac_q = OmniActorCritic::new(
        OmniActorCriticConfig::sota_for_model(m_beam.config())
            .with_hidden_dim(16)
            .with_num_layers(1)
            .with_num_critics(3),
        &mut Rng::seed(4399),
    )
    .unwrap();
    for pcfg in [
        PlannerConfig::cem(2, 4, 2, 2).with_seed(19),
        PlannerConfig::mppi(2, 4, 1.0).with_iterations(2).with_seed(19),
    ] {
        let mcfg = OmniPlannerConfig::new(pcfg, obj_rew.clone())
            .with_uncertainty_replicas(2)
            .with_flow_uncertainty_beta(1.0)
            .with_critic_uncertainty_beta(1.0)
            .with_value_weight(0.0);
        let mut mp =
            OmniPlanner::new(m_beam.clone_weights().unwrap(), stoch_sample, space3.clone(), mcfg).unwrap();
        let rep = mp.plan_from_context_frames_with_actor_critic_report(&frames, &[], &ac_q).unwrap();
        assert!(rep.plan.expected_return.is_finite());
        assert!(rep.flow_return_std.is_some_and(|v| v.is_finite() && v >= 0.0));
        assert!(rep.critic_std.is_some_and(|v| v.is_finite() && v >= 0.0));
    }
}

#[test]
fn config_serde_backward_compat_and_validation() {
    // Legacy JSON omitting all new uncertainty fields must deserialize cleanly to no-op defaults.
    let legacy_json = r#"{
        "planner": { "kind": "cem", "horizon": 4 },
        "objectives": [{ "kind": "neural_reward", "weight": 1.0 }],
        "value_weight": 0.5
    }"#;
    let cfg: OmniPlannerConfig = serde_json::from_str(legacy_json).unwrap();
    assert_eq!(cfg.critic_uncertainty_beta, 0.0);
    assert_eq!(cfg.flow_uncertainty_beta, 0.0);
    assert_eq!(cfg.uncertainty_replicas, 1);
    assert_eq!(cfg.horizon_reliability_decay, 0.0);
    assert!(!cfg.confidence_weighted_objectives);
    assert_eq!(cfg.max_plan_uncertainty, None);

    // Invalid uncertainty hyperparameters fail validation cleanly.
    let space = ActionSpace::Discrete { names: vec!["a".into(), "b".into()] };
    let classes = vec!["actor".into()];
    for bad in [
        OmniPlannerConfig::default().with_critic_uncertainty_beta(-0.1),
        OmniPlannerConfig::default().with_flow_uncertainty_beta(f32::NAN),
        OmniPlannerConfig::default().with_uncertainty_replicas(0),
        OmniPlannerConfig::default().with_horizon_reliability_decay(-1.0),
        OmniPlannerConfig::default().with_max_plan_uncertainty(Some(-0.01)),
        OmniPlannerConfig::default().with_max_plan_uncertainty(Some(f32::INFINITY)),
    ] {
        assert!(bad.validate(&space, &classes, 1).is_err(), "expected validation failure for {bad:?}");
    }
}
