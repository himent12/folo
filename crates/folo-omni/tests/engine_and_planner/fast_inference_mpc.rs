//! Tests for unified single-batch mixed Policy + Exploratory MPC, `BatchedPriorMode::FuturePyramidReuse`,
//! and `TemporalDetectEngine::with_emit_reward_done(false)` parity & GPU replays.

use folo_omni::engine::BatchedPriorMode;
use folo_world::{BatchedNoiseMode, PlannerConfig, PlannerKind};

use super::*;

#[test]
fn unified_mixed_policy_mpc_parity_chunks_fast_rl_and_gpu_replays() {
    let model = make_tiny_model(disc_act(4), 2, 8, false, 1021);
    let ac = make_perturbed_actor_critic(&model, 1022, 2.5);
    let (space, frames, nms) = (disc_space(4), test_images(32, 32, &[1, 5]), nms_conf_iou(0.05, 0.45));
    let objectives = vec![
        OmniPlanObjective::NeuralReward { weight: 1.0 },
        OmniPlanObjective::Approach {
            actor_class: "actor".into(),
            target_class: "target".into(),
            weight: 1.5,
        },
        OmniPlanObjective::Avoid {
            actor_class: "actor".into(),
            hazard_class: "hazard".into(),
            min_dist_norm: 0.4,
            penalty: 1.0,
        },
    ];
    let scorer = ObjectAwareBranchScorer::new(
        objectives.clone(),
        &model.config().class_names,
        model.config().num_classes,
    )
    .unwrap();

    // 1. CEM & MPPI mixed policy+exploratory return matches exact step-by-step rollout reference.
    for kind in [PlannerKind::Cem, PlannerKind::Mppi] {
        let pcfg = plan_cfg(set_fields!(PlannerConfig::default(); kind = kind, horizon = 3, num_samples = 8, num_elites = 2, iterations = 2, discount = 0.9, survival_weighting = true, noise_mode = BatchedNoiseMode::Shared, seed = 31), objectives.clone()).with_nms(nms.clone()).with_policy_prior_fraction(0.25).with_value_weight(0.8);
        let r1 = mk_planner(clone_w(&model), 1, true, space.clone(), pcfg.clone())
            .with_actor_critic(ac.clone_weights().unwrap())
            .unwrap()
            .plan_from_context_frames(&frames)
            .unwrap();
        let mut single = rollout_reset(clone_w(&model), &frames, 1, true, 0);
        let (mut ret, mut surv, gamma) = (0.0f64, 1.0f64, f64::from(pcfg.planner.discount));
        for (h, act) in r1.action_sequence.iter().enumerate() {
            let st = single.step(act).unwrap();
            let dets = st.anticipated_detections(single.omni_model(), &nms, pcfg.iou_alpha).unwrap();
            let dp = f64::from(st.done_prob().unwrap().unwrap());
            let r_obj = scorer.score_branch(&dets, [32, 32], st.reward().unwrap().unwrap()).unwrap();
            ret +=
                gamma.powf(h as f64) * (surv * r_obj - f64::from(pcfg.planner.terminal_penalty) * surv * dp);
            surv = (surv * (1.0 - dp)).clamp(0.0, 1.0);
        }
        let v_term = folo_core::with_no_grad(|| {
            f64::from(
                f32_vec(
                    &ac.predict_value(
                        extract_rl_features_from_state(single.omni_model(), single.state())
                            .unwrap()
                            .as_tensor(),
                    )
                    .unwrap(),
                )[0],
            )
        });
        ret += gamma.powf(3.0) * surv * f64::from(pcfg.value_weight) * v_term;
        assert!((f64::from(r1.expected_return) - ret).abs() < 1e-3);
    }

    // 2. Chunked vs in-place continuous BeamSearch parity + fast_future_rl_features parity when object_prior=false.
    let cont_m = make_tiny_model(cont_act(2), 2, 4, false, 1025);
    let cont_ac = make_perturbed_actor_critic(&cont_m, 1026, 2.5);
    let beam_cfg = plan_cfg(set_fields!(PlannerConfig::default(); kind = PlannerKind::BeamSearch, horizon = 3, beam_width = 2, continuous_branch_factor = 3, noise_mode = BatchedNoiseMode::Shared, seed = 55), objectives.clone()).with_nms(nms.clone()).with_policy_prior_weight(0.25).with_value_weight(1.0).with_fast_future_rl_features(true);
    let mk_cont = |bs| {
        planner_eng(clone_w(&cont_m), bs, 1, true, 55, cont_space(2, -1.0, 1.0), beam_cfg.clone())
            .with_actor_critic(cont_ac.clone_weights().unwrap())
            .unwrap()
            .plan_from_context_frames(&frames)
            .unwrap()
    };
    let (ri, rc) = (mk_cont(6), mk_cont(2));
    assert!(
        ri.action_sequence == rc.action_sequence && (ri.expected_return - rc.expected_return).abs() < 1e-4
    );

    let Some(dev) = gpu() else { return };
    let _gpu_guard = gpu_plan_lock();
    let cem_cfg = plan_cfg(PlannerConfig::cem(3, 8, 2, 2).with_seed(71), objectives)
        .with_nms(nms)
        .with_policy_prior_fraction(0.25)
        .with_fast_future_prior(true)
        .with_fast_future_rl_features(true);
    let mut gpu_cem = mk_planner(clone_eval_on(&model, dev, DType::F32), 1, true, space, cem_cfg)
        .with_actor_critic(to_dev_eval(ac, dev))
        .unwrap();
    let _ = gpu_cem.plan_from_context_frames(&frames).unwrap();
    let (r0, p0) = (gpu_cem.engine().plan_replays(), gpu_cem.engine().perception_plan_replays());
    assert!(gpu_cem.plan_from_context_frames(&frames).unwrap().expected_return.is_finite());
    assert_eq!(
        (
            gpu_cem.engine().plan_replays() - r0,
            gpu_cem.engine().perception_plan_replays() - p0,
            gpu_cem.engine().plan_refusal()
        ),
        (6, 6, None)
    );
}

#[test]
fn future_pyramid_reuse_provenance_and_emit_reward_done_false_parity() {
    const B: usize = 4;
    let model = make_tiny_model(disc_act(4), 2, 8, false, 2101);
    let frames = test_images(32, 32, &[5, 17]);
    let acts = [disc_acts(&[0, 1, 2, 3]), disc_acts(&[3, 2, 1, 0]), disc_acts(&[1, 3, 0, 2])];
    let mk_bat = |mode| {
        let mut e = batched_eng(clone_w(&model), B, 1, true, 41).with_prior_mode(mode);
        e.reset_broadcast(&frames, &[], Some(41)).unwrap();
        e
    };

    // 1. FuturePyramidReuse step0 parity + tamper invalidation (replace_f3, inplace_f4, inplace_ctx).
    let (mut eng_sw, mut eng_full) =
        (mk_bat(BatchedPriorMode::FuturePyramidReuse), mk_bat(BatchedPriorMode::FullEncode));
    close(
        &eng_sw.step_batch_latents(&acts[0]).unwrap().raw_latents,
        &eng_full.step_batch_latents(&acts[0]).unwrap().raw_latents,
        1e-6,
        "step0",
    );
    let s1_full = eng_full.step_batch_latents(&acts[1]).unwrap();
    assert!(
        tensor_max_abs(&eng_sw.step_batch_latents(&acts[1]).unwrap().raw_latents, &s1_full.raw_latents)
            > 1e-5
    );

    for inplace_f4 in [false, true] {
        let mut e = mk_bat(BatchedPriorMode::FuturePyramidReuse);
        let _ = e.step_batch_latents(&acts[0]).unwrap();
        let mut rng = Rng::seed(2202);
        if inplace_f4 {
            let fp = e.state().last_future.as_ref().unwrap();
            copy_no_grad(&fp.f4, &randn(fp.f4.dims(), 3.0, &mut rng));
        } else {
            let mut sn = e.fork_state();
            let mut fp = sn.last_future.unwrap();
            fp.f3 = randn(fp.f3.dims(), 2.0, &mut rng);
            sn.last_future = Some(fp);
            e.restore_state(&sn).unwrap();
        }
        close(&e.step_batch_latents(&acts[1]).unwrap().raw_latents, &s1_full.raw_latents, 1e-5, "tamper");
    }

    // 2. TemporalDetectEngine with_emit_reward_done(false) bit-exact parity + GPU replays.
    let base = make_tiny_model(disc_act(4), 2, 8, false, 1041);
    boost_cls_bias(&base, 1.2);
    base.eval();
    let (nms, tframes) = (nms_conf_iou(0.25, 0.45), test_frames(32, 32, 6));
    let (mut on, mut off) =
        (td_default(clone_w(&base), &nms), td_default(clone_w(&base), &nms).with_emit_reward_done(false));
    let _ = (on.reset(&tframes[0], 17).unwrap(), off.reset(&tframes[0], 17).unwrap());
    for (i, a) in [Some(act_d(0)), None, Some(act_d(2))].iter().enumerate() {
        let (oo, of) = (
            on.detect_next(&tframes[i + 1], a.as_ref()).unwrap(),
            off.detect_next(&tframes[i + 1], a.as_ref()).unwrap(),
        );
        assert!(oo.reward.is_some() && of.reward.is_none() && of.done_prob.is_none());
        assert_temporal_dets(&of, &oo, 0.0, 0.0, "rd=off");
    }

    let Some(dev) = gpu() else { return };
    let _gpu_guard = gpu_plan_lock();
    for dt in gpu_dtypes(dev) {
        let (stol, btol) = if dt == DType::F32 { (1e-4f32, 1e-3f32) } else { (1e-2, 5e-2) };
        let mut g_fp = batched_eng(clone_eval_on(&model, dev, dt), B, 1, true, 99)
            .with_prior_mode(BatchedPriorMode::FuturePyramidReuse);
        g_fp.reset_broadcast(&frames, &[], Some(99)).unwrap();
        for a in &acts {
            let _ = g_fp.step_batch_latents(a).unwrap();
        }
        let (p0, d0) = (g_fp.perception_plan_replays(), g_fp.plan_replays());
        g_fp.select_branches(&[2, 0, 3, 1]).unwrap();
        assert_all_finite(&g_fp.step_batch_latents(&acts[0]).unwrap().raw_latents, "gpu fp sel");
        assert!(g_fp.plan_replays() > d0 && g_fp.perception_plan_replays() > p0);

        let (mut gd_on, mut gd_off) = (
            td_default(clone_eval_on(&base, dev, dt), &nms),
            td_default(clone_eval_on(&base, dev, dt), &nms).with_emit_reward_done(false),
        );
        let _ = (gd_on.reset(&tframes[0], 17).unwrap(), gd_off.reset(&tframes[0], 17).unwrap());
        for (i, a) in disc_acts(&[0, 2, 1, 3, 0]).iter().enumerate() {
            let (oo, of) = (
                gd_on.detect_next(&tframes[i + 1], Some(a)).unwrap(),
                gd_off.detect_next(&tframes[i + 1], Some(a)).unwrap(),
            );
            assert!(oo.reward.is_some() && of.reward.is_none());
            assert_temporal_dets(&of, &oo, stol, btol, "gpu rd=off");
        }
        assert_eq!((gd_off.plan_replays(), gd_off.plan_refusal()), (3, None));
    }
}
