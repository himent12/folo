//! Deterministic tests for risk-averse uncertainty-penalized [`OmniPlanner`]:
//! 2-critic ensemble disagreement LCB penalty & reliability gating, conservative safety asymmetry,
//! multi-replica flow uncertainty LCB, and serde/validation backward compatibility.

use crate::common::{prelude::*, *};
use folo_nn::optim::{AdamW, GradAccumulator, Optimizer, StandardGroups};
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
            p.copy_from(&randn(p.dims(), 0.25, &mut rng)).unwrap();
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
fn critic_disagreement_lcb_and_conservative_safety_asymmetry() {
    // 1. 2-critic ensemble disagreement LCB switches from risky action 0 to safe action 1 & toggles reliable flag.
    let model = make_risk_model(2, 4101);
    let frames = test_images(32, 32, &[3, 19]);
    let space = ActionSpace::Discrete { names: vec!["risky_a".into(), "safe_b".into()] };
    let mut rollout = rollout_reset(clone_w(&model), &frames, 1, true, 17);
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
        let _ = r.step(&act_d(a)).unwrap();
        folo_core::with_no_grad(|| {
            ac.extract_features_from_state(&model, r.state()).unwrap().as_tensor().clone()
        })
    };
    let feats_ab = Tensor::cat(&[extract(&mut rollout, 0), extract(&mut rollout, 1)], 0).unwrap().detach();
    let (tc0, tc1) = (t_f32(&[4.0, 1.5], [2]), t_f32(&[-0.5, 1.5], [2]));
    let mut opt =
        AdamW::new(StandardGroups::from_module(ac.active_critics_module()).into_groups(0.08, 0.9, 0.0))
            .unwrap();
    let mut acc = GradAccumulator::new(&ac.critic_parameters());
    for _ in 0..80 {
        let ls = ac.forward_critic_logits(&feats_ab).unwrap();
        let loss = ac
            .twohot_loss_from_logits(&ls[0], &tc0, None)
            .unwrap()
            .add(&ac.twohot_loss_from_logits(&ls[1], &tc1, None).unwrap())
            .unwrap();
        acc.add(&loss.backward().unwrap()).unwrap();
        opt.step(&acc).unwrap();
        acc.zero();
    }
    ac.eval();

    let cfg_n = plan_cfg(
        PlannerConfig::exhaustive(1).with_discount(1.0).with_survival_weighting(false),
        neural_obj(),
    )
    .with_value_weight(1.0)
    .with_critic_uncertainty_beta(0.0)
    .with_max_plan_uncertainty(Some(0.5));
    let mut pl = mk_planner(model, 1, true, space, cfg_n.clone()).with_actor_critic(ac).unwrap();
    let rep_n = pl.plan_from_state_report(&root_state).unwrap();
    assert!(rep_n.plan.best_action == act_d(0) && !rep_n.reliable && rep_n.critic_std.unwrap() > 1.5);
    pl.set_config(cfg_n.with_critic_uncertainty_beta(0.5)).unwrap();
    let rep_a = pl.plan_from_state_report(&root_state).unwrap();
    assert!(rep_a.plan.best_action == act_d(1) && rep_a.reliable && rep_a.critic_std.unwrap() < 0.15);

    // 2. Conservative safety asymmetry: Approach/AlignAxis/KeepVisible attenuate under decay/confidence; Avoid stays full strength.
    let classes: Vec<String> = ["actor", "target", "hazard"].iter().map(|s| (*s).into()).collect();
    let (hw, rel) = ([100usize, 100usize], (-0.5f64 * 4.0).exp());
    let dets = vec![
        det_center(0, 0.8, 50.0, 50.0, 4.0),
        det_center(1, 0.5, 60.0, 50.0, 4.0),
        det_center(2, 0.4, 55.0, 50.0, 4.0),
    ];
    for (obj, cw_scale, keep_full) in [
        (
            OmniPlanObjective::Approach {
                actor_class: "actor".into(),
                target_class: "target".into(),
                weight: 4.0,
            },
            0.4,
            false,
        ),
        (
            OmniPlanObjective::AlignAxis {
                actor_class: "actor".into(),
                target_class: "target".into(),
                axis: OmniAxis::X,
                weight: 2.0,
            },
            0.4,
            false,
        ),
        (OmniPlanObjective::KeepVisible { class_name: "target".into(), bonus: 3.0 }, 0.5, false),
        (
            OmniPlanObjective::Avoid {
                actor_class: "actor".into(),
                hazard_class: "hazard".into(),
                min_dist_norm: 0.25,
                penalty: 5.0,
            },
            1.0,
            true,
        ),
    ] {
        let s = ObjectAwareBranchScorer::new(vec![obj], &classes, 3).unwrap();
        let (base, dec, cw) = (
            s.score_branch(&dets, hw, 0.0).unwrap(),
            s.score_branch_with_reliability(&dets, hw, 0.0, rel, false).unwrap(),
            s.score_branch_with_reliability(&dets, hw, 0.0, 1.0, true).unwrap(),
        );
        if keep_full {
            assert!(dec == base && cw == base);
        } else {
            assert!((dec - base * rel).abs() < 1e-12 && (cw - base * cw_scale).abs() < 1e-6);
        }
    }
}

#[test]
fn multi_replica_flow_uncertainty_lcb_and_validation() {
    let model = make_risk_model(3, 4301);
    let mut rng = Rng::seed(4302);
    with_named_params(&model, |name, p| {
        if name.contains("reward_done_head.") && name.ends_with(".weight") {
            p.copy_from(&randn(p.dims(), 0.25, &mut rng)).unwrap();
        }
    });
    let (frames, space, obj) = (test_images(32, 32, &[7, 23]), disc_space(3), neural_obj());
    let run_rep = |det: bool, cfg: OmniPlannerConfig| {
        mk_planner(clone_w(&model), 1, det, space.clone(), cfg)
            .plan_from_context_frames_report(&frames)
            .unwrap()
    };

    // 1. Deterministic parity across Exhaustive, Beam, CEM, MPPI with replicas=2 vs 1.
    for pcfg in [
        PlannerConfig::exhaustive(2).with_seed(13),
        PlannerConfig::beam_search(2, 2).with_seed(13),
        PlannerConfig::cem(2, 6, 3, 1).with_seed(13),
        PlannerConfig::mppi(2, 6, 1.0).with_iterations(1).with_seed(13),
    ] {
        let (r1, r2) = (
            run_rep(true, plan_cfg(pcfg.clone(), obj.clone()).with_uncertainty_replicas(1)),
            run_rep(
                true,
                plan_cfg(pcfg, obj.clone()).with_uncertainty_replicas(2).with_flow_uncertainty_beta(0.0),
            ),
        );
        assert!(
            r1.flow_return_std.is_none()
                && r2.flow_return_std.unwrap().abs() < 1e-6
                && (r1.plan.expected_return - r2.plan.expected_return).abs() < 1e-5
        );
    }

    // 2. Stochastic LCB lowers expected_return, Beam matches Exhaustive, and Independent noise rejected.
    let base_p = PlannerConfig::exhaustive(1).with_seed(29).with_survival_weighting(false);
    let rb0 = run_rep(
        false,
        plan_cfg(base_p.clone(), obj.clone()).with_uncertainty_replicas(3).with_flow_uncertainty_beta(0.0),
    );
    let rb2 = run_rep(
        false,
        plan_cfg(base_p, obj.clone())
            .with_uncertainty_replicas(3)
            .with_flow_uncertainty_beta(2.0)
            .with_max_plan_uncertainty(Some(0.0)),
    );
    assert!(
        rb0.flow_return_std.unwrap() > 0.0
            && rb2.plan.expected_return < rb0.plan.expected_return
            && !rb2.reliable
    );

    let mut p_indep = mk_planner(
        clone_w(&model),
        1,
        false,
        space.clone(),
        plan_cfg(PlannerConfig::exhaustive(1).with_seed(29), obj.clone()).with_uncertainty_replicas(2),
    );
    p_indep.engine_mut().set_noise_mode(BatchedNoiseMode::Independent);
    assert!(p_indep.plan_from_context_frames_report(&frames).is_err());

    let mk_u = |p: PlannerConfig| {
        plan_cfg(p.with_seed(77).with_survival_weighting(false), obj.clone())
            .with_uncertainty_replicas(3)
            .with_flow_uncertainty_beta(4.0)
    };
    let r_exh = run_rep(false, mk_u(PlannerConfig::exhaustive(1)));
    let rb =
        planner_eng(clone_w(&model), 2, 1, false, 77, space.clone(), mk_u(PlannerConfig::beam_search(1, 1)))
            .plan_from_context_frames_report(&frames)
            .unwrap();
    assert!(
        rb.plan.action_sequence == r_exh.plan.action_sequence
            && (rb.plan.expected_return - r_exh.plan.expected_return).abs() < 1e-5
    );

    // 3. Legacy JSON backward compat & invalid risk-averse knob validation.
    let cfg: OmniPlannerConfig = serde_json::from_str(r#"{"planner":{"kind":"cem","horizon":4},"objectives":[{"kind":"neural_reward","weight":1.0}],"value_weight":0.5}"#).unwrap();
    assert_eq!(
        (
            cfg.critic_uncertainty_beta,
            cfg.flow_uncertainty_beta,
            cfg.uncertainty_replicas,
            cfg.max_plan_uncertainty
        ),
        (0.0, 0.0, 1, None)
    );
    let d = OmniPlannerConfig::default();
    check_bad_cases(
        [
            d.clone().with_critic_uncertainty_beta(-0.1),
            d.clone().with_uncertainty_replicas(0),
            d.clone().with_horizon_reliability_decay(-1.0),
            d.with_max_plan_uncertainty(Some(f32::INFINITY)),
        ],
        |c| c.validate(&disc_space(2), &["actor".into()], 1),
    );
}
