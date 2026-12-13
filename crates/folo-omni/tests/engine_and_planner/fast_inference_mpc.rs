//! Tests for unified single-batch mixed Policy + Exploratory MPC, `BatchedPriorMode::FuturePyramidReuse`
//! (provenance/tamper authentication, `FullEncode <-> FuturePyramidReuse` `prev_n3` separation,
//! `object_prior=false` `fast_future_rl_features` parity, `select_branches`, GPU F32/F16 replays),
//! and `TemporalDetectEngine::with_emit_reward_done(false)` parity & GPU replays.

use folo_api::OmniPlanObjective;
use folo_core::rng::Rng;
use folo_core::{DType, Tensor, no_grad};
use folo_data::world::{Action, ActionSpace};
use folo_nn::Module;
use folo_vision::model::v2::DEFAULT_IOU_FUSION_ALPHA;
use folo_vision::nms::NmsConfig;
use folo_world::{BatchedNoiseMode, OdeSolver, PlannerConfig, PlannerKind, SampleConfig, WorldActionConfig};

use folo_omni::engine::BatchedPriorMode;
use folo_omni::{
    BatchedOmniRolloutEngine, FoloOmniModel, ObjectAwareBranchScorer, OmniModelConfig, OmniPlanner,
    OmniPlannerConfig, OmniRolloutEngine, OmniScale, TemporalDetectEngine,
    extract_rl_features_from_batched_state, extract_rl_features_from_future, extract_rl_features_from_state,
};

use super::{
    assert_all_finite, assert_close, assert_dets_close, boost_cls_bias, clone_eval_on, gpu, gpu_plan_lock,
    gpu_supports_f16, make_perturbed_actor_critic, make_test_image, make_tiny_model, perturb_zero_inits,
    tensor_max_abs,
};

#[test]
fn unified_mixed_policy_mpc_parity_chunks_fast_rl_and_gpu_replays() {
    let model = make_tiny_model(WorldActionConfig::Discrete { num_actions: 4 }, 2, 8, false, 1021);
    let ac = make_perturbed_actor_critic(&model, 1022, 2.5);
    let space = ActionSpace::Discrete { names: vec!["a0".into(), "a1".into(), "a2".into(), "a3".into()] };
    let frames = [make_test_image(32, 32, 1), make_test_image(32, 32, 5)];
    let sample_cfg = SampleConfig::new(OdeSolver::Euler, 1).with_deterministic_init(true);
    let nms = NmsConfig { conf: 0.05, iou: 0.45, ..NmsConfig::default() };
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

    // 1. Legacy serde defaults for OmniPlannerConfig.
    let parsed: OmniPlannerConfig = serde_json::from_str(r#"{"value_weight": 0.75}"#).unwrap();
    assert!(
        !parsed.fast_future_prior
            && !parsed.fast_future_rl_features
            && (parsed.value_weight - 0.75).abs() < 1e-6
    );

    // 2. Determinism + independent single-stream analytical return parity for CEM & MPPI.
    let scorer = ObjectAwareBranchScorer::new(
        objectives.clone(),
        &model.config().class_names,
        model.config().num_classes,
    )
    .unwrap();
    for kind in [PlannerKind::Cem, PlannerKind::Mppi] {
        let pcfg = OmniPlannerConfig::new(
            PlannerConfig {
                kind,
                horizon: 3,
                num_samples: 8,
                num_elites: 2,
                iterations: 2,
                discount: 0.9,
                survival_weighting: true,
                noise_mode: BatchedNoiseMode::Shared,
                seed: 31,
                ..PlannerConfig::default()
            },
            objectives.clone(),
        )
        .with_nms(nms.clone())
        .with_policy_prior_fraction(0.25)
        .with_value_weight(0.8);
        let mk = || {
            OmniPlanner::new(model.clone_weights().unwrap(), sample_cfg, space.clone(), pcfg.clone())
                .unwrap()
                .with_actor_critic(ac.clone_weights().unwrap())
                .unwrap()
        };
        let (r1, r2) = (
            mk().plan_from_context_frames(&frames).unwrap(),
            mk().plan_from_context_frames(&frames).unwrap(),
        );
        assert_eq!(
            (&r1.action_sequence, r1.expected_return, r1.branches_evaluated),
            (&r2.action_sequence, r2.expected_return, r2.branches_evaluated)
        );

        let mut single = OmniRolloutEngine::new(model.clone_weights().unwrap(), sample_cfg, 0).unwrap();
        single.reset_frames(&frames, Some(0)).unwrap();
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
        let v_term = {
            let _ng = no_grad();
            f64::from(
                ac.predict_value(
                    extract_rl_features_from_state(single.omni_model(), single.state()).unwrap().as_tensor(),
                )
                .unwrap()
                .to_vec::<f32>()
                .unwrap()[0],
            )
        };
        ret += gamma.powf(3.0) * surv * f64::from(pcfg.value_weight) * v_term;
        assert!(
            (f64::from(r1.expected_return) - ret).abs() < 1e-3,
            "{kind:?}: {} vs {ret}",
            r1.expected_return
        );
    }

    // 3. Multi-chunk boundary splits + fast_future_prior / fast_future_rl_features.
    for (bs, pol_frac) in [(3usize, 0.25f32), (2, 0.5), (4, 1.0)] {
        let pcfg = OmniPlannerConfig::new(PlannerConfig::cem(3, 8, 2, 2).with_seed(43), objectives.clone())
            .with_nms(nms.clone())
            .with_policy_prior_fraction(pol_frac)
            .with_fast_future_prior(true)
            .with_fast_future_rl_features(true);
        let mut pl = OmniPlanner::from_engine(
            BatchedOmniRolloutEngine::new(model.clone_weights().unwrap(), sample_cfg, bs, 43).unwrap(),
            space.clone(),
            pcfg,
        )
        .unwrap()
        .with_actor_critic(ac.clone_weights().unwrap())
        .unwrap();
        assert_eq!(pl.engine().prior_mode(), BatchedPriorMode::FuturePyramidReuse);
        let res = pl.plan_from_context_frames(&frames).unwrap();
        assert!(
            res.action_sequence.len() == 3 && res.expected_return.is_finite() && res.branches_evaluated == 16
        );
    }

    // 4. Continuous BeamSearch in-place vs chunked with fast_future_rl_features + unconditional prior_mode sync.
    let cont_m = make_tiny_model(WorldActionConfig::Continuous { dim: 2 }, 2, 4, false, 1025);
    let cont_ac = make_perturbed_actor_critic(&cont_m, 1026, 2.5);
    let cont_space = ActionSpace::Continuous {
        dim: 2,
        low: vec![-1.0, -1.0],
        high: vec![1.0, 1.0],
        names: vec!["x".into(), "y".into()],
    };
    let beam_cfg = OmniPlannerConfig::new(
        PlannerConfig {
            kind: PlannerKind::BeamSearch,
            horizon: 3,
            beam_width: 2,
            continuous_branch_factor: 3,
            noise_mode: BatchedNoiseMode::Shared,
            seed: 55,
            ..PlannerConfig::default()
        },
        objectives.clone(),
    )
    .with_nms(nms.clone())
    .with_policy_prior_weight(0.25)
    .with_value_weight(1.0)
    .with_fast_future_rl_features(true);
    let mut pl_in = OmniPlanner::from_engine(
        BatchedOmniRolloutEngine::new(cont_m.clone_weights().unwrap(), sample_cfg, 6, 55).unwrap(),
        cont_space.clone(),
        beam_cfg.clone(),
    )
    .unwrap()
    .with_actor_critic(cont_ac.clone_weights().unwrap())
    .unwrap();
    let mut pl_ch = OmniPlanner::from_engine(
        BatchedOmniRolloutEngine::new(cont_m, sample_cfg, 2, 55).unwrap(),
        cont_space,
        beam_cfg,
    )
    .unwrap()
    .with_actor_critic(cont_ac)
    .unwrap();
    let (ri, rc) =
        (pl_in.plan_from_context_frames(&frames).unwrap(), pl_ch.plan_from_context_frames(&frames).unwrap());
    assert!(
        ri.action_sequence == rc.action_sequence && (ri.expected_return - rc.expected_return).abs() < 1e-4
    );
    pl_in.engine_mut().set_prior_mode(BatchedPriorMode::FuturePyramidReuse);
    pl_in.set_config(pl_in.config().clone()).unwrap();
    assert_eq!(pl_in.engine().prior_mode(), BatchedPriorMode::FullEncode);

    // 5. object_prior=false, context_len=2: fast_future_rl_features=true matches false across CEM/MPPI/Beam.
    let mut rng = Rng::seed(2301);
    let np_m = FoloOmniModel::new(
        OmniModelConfig::new(
            OmniScale::TinyTest,
            [32, 32],
            3,
            2,
            WorldActionConfig::Discrete { num_actions: 4 },
        )
        .with_class_names(vec!["actor".into(), "target".into(), "hazard".into()])
        .with_memory_channels(8)
        .with_object_prior(false),
        &mut rng,
    )
    .unwrap();
    perturb_zero_inits(&np_m, &mut rng);
    np_m.eval();
    let np_ac = make_perturbed_actor_critic(&np_m, 2302, 2.0);
    for (pbase, bs) in [
        (PlannerConfig::cem(3, 6, 2, 2).with_seed(71), 6usize),
        (PlannerConfig::mppi(3, 6, 1.0).with_seed(71), 6),
        (
            PlannerConfig {
                kind: PlannerKind::BeamSearch,
                horizon: 3,
                beam_width: 2,
                noise_mode: BatchedNoiseMode::Shared,
                seed: 71,
                ..PlannerConfig::default()
            },
            2,
        ),
    ] {
        let ce = OmniPlannerConfig::new(pbase, vec![OmniPlanObjective::NeuralReward { weight: 1.0 }])
            .with_policy_prior_fraction(0.5)
            .with_policy_prior_weight(0.25)
            .with_value_weight(1.0);
        let cf = ce.clone().with_fast_future_rl_features(true);
        let run = |c| {
            OmniPlanner::from_engine(
                BatchedOmniRolloutEngine::new(np_m.clone_weights().unwrap(), sample_cfg, bs, 71).unwrap(),
                space.clone(),
                c,
            )
            .unwrap()
            .with_actor_critic(np_ac.clone_weights().unwrap())
            .unwrap()
            .plan_from_context_frames(&frames)
            .unwrap()
        };
        let (re, rf) = (run(ce), run(cf));
        assert!(
            re.action_sequence == rf.action_sequence
                && (re.expected_return - rf.expected_return).abs() < 1e-5
        );
    }

    // 6. GPU single-batch mixed CEM replay count (exact 6 dynamics + 6 perception replays for H=3, iters=2).
    let Some(dev) = gpu() else { return };
    let _gpu_guard = gpu_plan_lock();
    let mut gac = ac.clone_weights().unwrap();
    gac.to_device(dev).unwrap();
    gac.eval();
    let cem_cfg = OmniPlannerConfig::new(
        PlannerConfig {
            kind: PlannerKind::Cem,
            horizon: 3,
            num_samples: 8,
            num_elites: 2,
            iterations: 2,
            seed: 71,
            ..PlannerConfig::default()
        },
        objectives,
    )
    .with_nms(nms)
    .with_policy_prior_fraction(0.25)
    .with_fast_future_prior(true)
    .with_fast_future_rl_features(true);
    let mut gpu_cem = OmniPlanner::new(clone_eval_on(&model, dev, DType::F32), sample_cfg, space, cem_cfg)
        .unwrap()
        .with_actor_critic(gac)
        .unwrap();
    let _ = gpu_cem.plan_from_context_frames(&frames).unwrap();
    let (r0, p0) = (gpu_cem.engine().plan_replays(), gpu_cem.engine().perception_plan_replays());
    assert!(gpu_cem.plan_from_context_frames(&frames).unwrap().expected_return.is_finite());
    assert_eq!(
        (gpu_cem.engine().plan_replays() - r0, gpu_cem.engine().perception_plan_replays() - p0),
        (6, 6)
    );
    assert_eq!((gpu_cem.engine().plan_refusal(), gpu_cem.engine().perception_plan_refusal()), (None, None));
}

#[test]
fn future_pyramid_reuse_prev_n3_separation_tag_auth_and_gpu_replays() {
    const B: usize = 4;
    let model = make_tiny_model(WorldActionConfig::Discrete { num_actions: 4 }, 2, 8, false, 2101);
    let scfg = SampleConfig::new(OdeSolver::Euler, 1).with_deterministic_init(true);
    let frames = [make_test_image(32, 32, 5), make_test_image(32, 32, 17)];
    let acts = [
        [Action::Discrete(0), Action::Discrete(1), Action::Discrete(2), Action::Discrete(3)],
        [Action::Discrete(3), Action::Discrete(2), Action::Discrete(1), Action::Discrete(0)],
        [Action::Discrete(1), Action::Discrete(3), Action::Discrete(0), Action::Discrete(2)],
    ];

    // 1. Step 0 matches FullEncode; switching FuturePyramidReuse -> FullEncode at h=2 matches clean FullEncode;
    //    exact RL features after FuturePyramidReuse never read approximate f3.
    let mut eng_sw = BatchedOmniRolloutEngine::new(model.clone_weights().unwrap(), scfg, B, 41)
        .unwrap()
        .with_prior_mode(BatchedPriorMode::FuturePyramidReuse);
    let mut eng_full = BatchedOmniRolloutEngine::new(model.clone_weights().unwrap(), scfg, B, 41).unwrap();
    eng_sw.reset_broadcast(&frames, &[], Some(41)).unwrap();
    eng_full.reset_broadcast(&frames, &[], Some(41)).unwrap();
    let s0_fp = eng_sw.step_batch_latents(&acts[0]).unwrap();
    let s0_full = eng_full.step_batch_latents(&acts[0]).unwrap();
    assert_close(&s0_fp.raw_latents, &s0_full.raw_latents, 1e-6, 1e-6, "step0 parity");

    let s1_fp = eng_sw.step_batch_latents(&acts[1]).unwrap();
    let s1_full = eng_full.step_batch_latents(&acts[1]).unwrap();
    assert!(tensor_max_abs(&s1_fp.raw_latents, &s1_full.raw_latents) > 1e-5, "non-vacuity");
    let snap_h1 = eng_sw.fork_state();
    let mut eng_clean = BatchedOmniRolloutEngine::new(model.clone_weights().unwrap(), scfg, B, 41).unwrap();
    eng_clean.restore_state(&snap_h1).unwrap();
    {
        let _ng = no_grad();
        let rl_sw =
            extract_rl_features_from_batched_state(eng_sw.omni_model(), eng_sw.state(), None).unwrap();
        let rl_cl =
            extract_rl_features_from_batched_state(eng_clean.omni_model(), eng_clean.state(), None).unwrap();
        assert_close(rl_sw.as_tensor(), rl_cl.as_tensor(), 1e-5, 1e-5, "exact rl after fp");
        let rl_fp = extract_rl_features_from_future(
            eng_sw.omni_model(),
            snap_h1.last_future.as_ref().unwrap(),
            None,
            snap_h1.memory.as_ref(),
        )
        .unwrap();
        assert!(tensor_max_abs(rl_cl.as_tensor(), rl_fp.as_tensor()) > 1e-4);
    }
    eng_sw.set_prior_mode(BatchedPriorMode::FullEncode);
    assert_close(
        &eng_sw.step_batch_latents(&acts[2]).unwrap().raw_latents,
        &eng_clean.step_batch_latents(&acts[2]).unwrap().raw_latents,
        1e-5,
        1e-5,
        "h2 switch",
    );

    // 2. Tag authentication: replacing/mutating last_future.{f3,f4,f5}, aliased prev_future_f3,
    //    or context or future_adapter weight at context_len=1 all fall back cleanly to FullEncode.
    for (kind, mode) in [("replace_f3", 0), ("replace_f5", 1), ("inplace_f4", 2), ("inplace_ctx", 3)] {
        let mut e = BatchedOmniRolloutEngine::new(model.clone_weights().unwrap(), scfg, B, 41)
            .unwrap()
            .with_prior_mode(BatchedPriorMode::FuturePyramidReuse);
        e.reset_broadcast(&frames, &[], Some(41)).unwrap();
        let _ = e.step_batch_latents(&acts[0]).unwrap();
        let mut rng = Rng::seed(2202);
        let mut expected = s1_full.raw_latents.clone();
        match mode {
            0 | 1 => {
                let mut sn = e.fork_state();
                let mut fp = sn.last_future.unwrap();
                if mode == 0 {
                    fp.f3 = Tensor::randn(fp.f3.dims(), 0.0, 2.0, &mut rng);
                } else {
                    fp.f5 = Tensor::randn(fp.f5.dims(), 0.0, 2.0, &mut rng);
                }
                sn.last_future = Some(fp);
                e.restore_state(&sn).unwrap();
            }
            2 => {
                let _ng = no_grad();
                let fp = e.state().last_future.as_ref().unwrap();
                fp.f4.copy_from(&Tensor::randn(fp.f4.dims(), 0.0, 3.0, &mut rng)).unwrap();
            }
            _ => {
                let mut ref_e =
                    BatchedOmniRolloutEngine::new(model.clone_weights().unwrap(), scfg, B, 41).unwrap();
                ref_e.restore_state(&e.fork_state()).unwrap();
                let alt = Tensor::randn([B, 6, 32, 32], -0.2, 0.5, &mut rng);
                {
                    let _ng = no_grad();
                    e.fork_state().context.copy_from(&alt).unwrap();
                    ref_e.fork_state().context.copy_from(&alt).unwrap();
                }
                expected = ref_e.step_batch_latents(&acts[1]).unwrap().raw_latents;
            }
        }
        assert_close(&e.step_batch_latents(&acts[1]).unwrap().raw_latents, &expected, 1e-5, 1e-5, kind);
    }

    // Mutating future_adapter weight at context_len=1 invalidates last_future_tag.
    let m_c1 = make_tiny_model(WorldActionConfig::Discrete { num_actions: 4 }, 1, 0, false, 2205);
    let mut e1_fp = BatchedOmniRolloutEngine::new(m_c1.clone_weights().unwrap(), scfg, B, 61)
        .unwrap()
        .with_prior_mode(BatchedPriorMode::FuturePyramidReuse);
    let mut e1_full = BatchedOmniRolloutEngine::new(m_c1, scfg, B, 61).unwrap();
    e1_fp.reset_broadcast(&[frames[0].clone()], &[], Some(61)).unwrap();
    e1_full.reset_broadcast(&[frames[0].clone()], &[], Some(61)).unwrap();
    let _ = e1_fp.step_batch_latents(&acts[0]).unwrap();
    let _ = e1_full.step_batch_latents(&acts[0]).unwrap();
    {
        let _ng = no_grad();
        let w_fp = &e1_fp.omni_model().future_adapter.named_tensors()[0].tensor;
        let d = Tensor::randn(w_fp.dims(), 0.0, 0.5, &mut Rng::seed(2206));
        w_fp.copy_from(&d).unwrap();
        e1_full.omni_model().future_adapter.named_tensors()[0].tensor.copy_from(&d).unwrap();
    }
    assert_close(
        &e1_fp.step_batch_latents(&acts[1]).unwrap().raw_latents,
        &e1_full.step_batch_latents(&acts[1]).unwrap().raw_latents,
        1e-5,
        1e-5,
        "c1 weight mut",
    );

    // 3. GPU F32 & F16 100% dynamics + perception replays across steps & select_branches.
    let Some(dev) = gpu() else { return };
    let _gpu_guard = gpu_plan_lock();
    for dt in [DType::F32, DType::F16] {
        if dt == DType::F16 && !gpu_supports_f16(dev) {
            continue;
        }
        let mut g_fp = BatchedOmniRolloutEngine::new(clone_eval_on(&model, dev, dt), scfg, B, 99)
            .unwrap()
            .with_prior_mode(BatchedPriorMode::FuturePyramidReuse);
        g_fp.reset_broadcast(&frames, &[], Some(99)).unwrap();
        for a in &acts {
            let _ = g_fp.step_batch_latents(a).unwrap();
        }
        let (p0, d0) = (g_fp.perception_plan_replays(), g_fp.plan_replays());
        for a in &acts {
            assert_all_finite(&g_fp.step_batch_latents(a).unwrap().raw_latents, "gpu fp");
        }
        g_fp.select_branches(&[2, 0, 3, 1]).unwrap();
        assert_all_finite(&g_fp.step_batch_latents(&acts[0]).unwrap().raw_latents, "gpu fp sel");
        assert_eq!((g_fp.plan_replays() - d0, g_fp.perception_plan_replays() - p0), (4, 4));
        assert_eq!((g_fp.plan_refusal(), g_fp.perception_plan_refusal()), (None, None));
    }
}

#[test]
fn temporal_detect_emit_reward_done_false_parity_and_gpu_f32_f16_replays() {
    let base = make_tiny_model(WorldActionConfig::Discrete { num_actions: 4 }, 2, 8, false, 1041);
    boost_cls_bias(&base, 1.2);
    base.eval();
    let nms = NmsConfig { conf: 0.25, iou: 0.45, ..NmsConfig::default() };
    let frames: Vec<_> = (0..6).map(|i| make_test_image(32, 32, 40 + i as u8)).collect();
    let actions = [
        Some(Action::Discrete(0)),
        Some(Action::Discrete(2)),
        None,
        Some(Action::Discrete(1)),
        Some(Action::Discrete(3)),
    ];

    for scfg in [
        SampleConfig::new(OdeSolver::Euler, 1).with_deterministic_init(true),
        SampleConfig::new(OdeSolver::Midpoint, 1).with_deterministic_init(true),
    ] {
        for fusion in [true, false] {
            let mut on = TemporalDetectEngine::with_sample_config(
                base.clone_weights().unwrap(),
                scfg,
                nms.clone(),
                DEFAULT_IOU_FUSION_ALPHA,
            )
            .unwrap()
            .with_predictive_fusion(fusion);
            let mut off = TemporalDetectEngine::with_sample_config(
                base.clone_weights().unwrap(),
                scfg,
                nms.clone(),
                DEFAULT_IOU_FUSION_ALPHA,
            )
            .unwrap()
            .with_predictive_fusion(fusion)
            .with_emit_reward_done(false);
            let (ro, rf) = (on.reset(&frames[0], 17).unwrap(), off.reset(&frames[0], 17).unwrap());
            assert!(ro.reward.is_some() && rf.reward.is_none() && rf.done_prob.is_none());
            assert_dets_close(&rf.detections, &ro.detections, 0.0, 0.0, "reset dets");
            for (i, a) in actions.iter().enumerate() {
                let (oo, of) = (
                    on.detect_next(&frames[i + 1], a.as_ref()).unwrap(),
                    off.detect_next(&frames[i + 1], a.as_ref()).unwrap(),
                );
                assert!(
                    oo.reward.is_some()
                        && of.reward.is_none()
                        && of.done_prob.is_none()
                        && of.used_prior == oo.used_prior
                );
                assert_dets_close(&of.detections, &oo.detections, 0.0, 0.0, "step dets");
                assert_dets_close(
                    &of.anticipated_detections,
                    &oo.anticipated_detections,
                    0.0,
                    0.0,
                    "step ant",
                );
                assert_close(
                    &off.pending_prior().unwrap().f3,
                    &on.pending_prior().unwrap().f3,
                    0.0,
                    0.0,
                    "prior",
                );
                assert_close(
                    off.rollout_state().memory.as_ref().unwrap(),
                    on.rollout_state().memory.as_ref().unwrap(),
                    0.0,
                    0.0,
                    "mem",
                );
            }
        }
    }

    let Some(dev) = gpu() else { return };
    let _gpu_guard = gpu_plan_lock();
    let known = [
        Action::Discrete(0),
        Action::Discrete(2),
        Action::Discrete(1),
        Action::Discrete(3),
        Action::Discrete(0),
    ];
    for (dt, stol, btol) in [(DType::F32, 1e-4f32, 1e-3f32), (DType::F16, 1e-2, 5e-2)] {
        if dt == DType::F16 && !gpu_supports_f16(dev) {
            continue;
        }
        let m_on = clone_eval_on(&base, dev, dt);
        m_on.set_vision_plans_enabled(false);
        let det_e = m_on.detect_image(&frames[0], &nms, DEFAULT_IOU_FUSION_ALPHA).unwrap();
        m_on.set_vision_plans_enabled(true);
        for _ in 0..2 {
            let _ = m_on.detect_image(&frames[0], &nms, DEFAULT_IOU_FUSION_ALPHA).unwrap();
        }
        assert_dets_close(
            &m_on.detect_image(&frames[0], &nms, DEFAULT_IOU_FUSION_ALPHA).unwrap(),
            &det_e,
            stol,
            btol,
            "detect_image",
        );
        assert!(m_on.vision_plan_replays() >= 1);

        let mut gd_on = TemporalDetectEngine::new(m_on, nms.clone(), DEFAULT_IOU_FUSION_ALPHA).unwrap();
        let mut gd_off =
            TemporalDetectEngine::new(clone_eval_on(&base, dev, dt), nms.clone(), DEFAULT_IOU_FUSION_ALPHA)
                .unwrap()
                .with_emit_reward_done(false);
        let _ = gd_on.reset(&frames[0], 17).unwrap();
        let _ = gd_off.reset(&frames[0], 17).unwrap();
        for (i, a) in known.iter().enumerate() {
            let (oo, of) = (
                gd_on.detect_next(&frames[i + 1], Some(a)).unwrap(),
                gd_off.detect_next(&frames[i + 1], Some(a)).unwrap(),
            );
            assert!(oo.reward.is_some() && of.reward.is_none() && of.used_prior == oo.used_prior);
            assert_dets_close(&of.detections, &oo.detections, stol, btol, "gpu rd=off dets");
            assert_dets_close(
                &of.anticipated_detections,
                &oo.anticipated_detections,
                stol,
                btol,
                "gpu rd=off ant",
            );
        }
        assert_eq!((gd_off.plan_replays(), gd_off.plan_refusal()), (3, None));
        gd_off.set_emit_reward_done(true);
        assert!(gd_off.detect_next(&frames[1], Some(&known[0])).unwrap().reward.is_some());
    }
}
