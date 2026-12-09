//! Tests for `OmniRolloutEngine` (CPU parity vs `folo_world::RolloutEngine`, fork/restore
//! determinism + validation, `anticipated_detections`, latent mode, GPU `ForwardPlans` replays)
//! and `TemporalDetectEngine` (streaming prior fusion toggle, O2O eval semantics, `anticipate`).

use folo_core::rng::Rng;
use folo_core::{DType, Tensor, no_grad, with_autocast};
use folo_data::world::Action;
use folo_nn::Module;
use folo_vision::model::v2::DEFAULT_IOU_FUSION_ALPHA;
use folo_vision::nms::NmsConfig;
use folo_world::{OdeSolver, RolloutEngine, SampleConfig, TimeSchedule, WorldActionConfig};

use folo_omni::{
    BatchedOmniRolloutEngine, FoloOmniModel, FuturePyramid, OmniModelConfig, OmniRolloutEngine, OmniScale,
    TemporalDetectEngine,
};

use super::{
    assert_close, gpu, make_test_image, make_tiny_latent_model, make_tiny_model, perturb_zero_inits,
};

#[test]
fn omni_rollout_parity_vs_world_rollout_engine() {
    // 1. Discrete + stateless + 1-step Euler & 3-step Euler (Cosine) & 2-step Midpoint + CFG + rescale.
    let configs: Vec<(WorldActionConfig, usize, SampleConfig, Vec<Action>)> = vec![
        (
            WorldActionConfig::Discrete { num_actions: 4 },
            0,
            SampleConfig::new(OdeSolver::Euler, 1),
            vec![Action::Discrete(1), Action::Discrete(3), Action::Discrete(0)],
        ),
        (
            WorldActionConfig::Discrete { num_actions: 4 },
            8,
            SampleConfig::new(OdeSolver::Euler, 3)
                .with_schedule(TimeSchedule::Cosine)
                .with_cfg_scale(1.8)
                .with_cfg_rescale(0.5),
            vec![Action::Discrete(2), Action::Discrete(0)],
        ),
        (
            WorldActionConfig::Continuous { dim: 2 },
            8,
            SampleConfig::new(OdeSolver::Midpoint, 2)
                .with_schedule(TimeSchedule::Shifted(1.5))
                .with_cfg_scale(1.5),
            vec![Action::Continuous(vec![0.4, -0.7]), Action::Continuous(vec![-0.2, 0.9])],
        ),
        (
            WorldActionConfig::Discrete { num_actions: 4 },
            8,
            SampleConfig::new(OdeSolver::Heun, 1),
            vec![Action::Discrete(1), Action::Discrete(2)],
        ),
        (
            WorldActionConfig::Discrete { num_actions: 4 },
            8,
            SampleConfig::new(OdeSolver::Heun, 2).with_cfg_scale(1.6),
            vec![Action::Discrete(3), Action::Discrete(0)],
        ),
    ];

    for (case_idx, (act_cfg, mem_ch, sample_cfg, actions)) in configs.into_iter().enumerate() {
        let model_a = make_tiny_model(act_cfg.clone(), 2, mem_ch, false, 100 + case_idx as u64);
        let model_b = model_a.clone_weights().unwrap();

        let frames = [make_test_image(32, 32, 1), make_test_image(32, 32, 2)];
        let init_action = match &act_cfg {
            WorldActionConfig::Discrete { .. } => vec![Action::Discrete(0)],
            WorldActionConfig::Continuous { .. } => vec![Action::Continuous(vec![0.1, -0.1])],
        };

        let mut world_eng = RolloutEngine::new(model_a, sample_cfg, 777).unwrap();
        let mut omni_eng = OmniRolloutEngine::new(model_b, sample_cfg, 777).unwrap();
        world_eng.reset_frames_with_actions(&frames, &init_action, Some(777)).unwrap();
        omni_eng.reset_frames_with_actions(&frames, &init_action, Some(777)).unwrap();

        for (step_idx, act) in actions.iter().enumerate() {
            let sw = world_eng.step(act).unwrap();
            let so = omni_eng.step(act).unwrap();
            assert_eq!(so.step, sw.step);
            assert_close(&so.frame, &sw.frame, 1e-5, 1e-5, &format!("case {case_idx} step {step_idx} frame"));
            assert_close(
                &so.raw_latent,
                &sw.raw_latent,
                1e-5,
                1e-5,
                &format!("case {case_idx} step {step_idx} raw_latent"),
            );
            let rw = sw.reward().unwrap().unwrap();
            let ro = so.reward().unwrap().unwrap();
            assert!((ro - rw).abs() < 1e-5, "case {case_idx} reward mismatch: {ro} vs {rw}");
            let dw = sw.done_prob().unwrap().unwrap();
            let do_ = so.done_prob().unwrap().unwrap();
            assert!((do_ - dw).abs() < 1e-5, "case {case_idx} done_prob mismatch: {do_} vs {dw}");
            assert_eq!(so.done().unwrap(), sw.done().unwrap());
            assert!(so.future_pyramid.is_some(), "OmniRolloutStep must emit FuturePyramid");
            assert!(so.frame_image_checked().unwrap().is_some());
        }
    }
}

#[test]
fn omni_rollout_fork_restore_validation_anticipated_and_latent() {
    let model = make_tiny_model(WorldActionConfig::Discrete { num_actions: 4 }, 2, 8, true, 202);
    let mut eng = OmniRolloutEngine::new(model, SampleConfig::new(OdeSolver::Euler, 2), 99).unwrap();
    let frames = [make_test_image(32, 32, 3), make_test_image(32, 32, 4)];
    eng.reset_frames(&frames, Some(99)).unwrap();

    // Advance one step, snapshot, roll out two steps, restore, and replay identically.
    let s1 = eng.step(&Action::Discrete(1)).unwrap();
    let nms = NmsConfig { conf: 0.01, ..NmsConfig::default() };
    let dets = s1.anticipated_detections(eng.omni_model(), &nms, DEFAULT_IOU_FUSION_ALPHA).unwrap();
    for d in &dets {
        assert!(d.score.is_finite() && d.class < 3);
    }

    let snap = eng.fork_state();
    assert_eq!(snap.step, 1);
    assert_eq!(snap.philox_counter, 1);
    assert!(snap.last_future.is_some());

    let run_a = eng.rollout(&[Action::Discrete(2), Action::Discrete(3)]).unwrap();
    eng.restore_state(&snap).unwrap();
    let run_b = eng.rollout(&[Action::Discrete(2), Action::Discrete(3)]).unwrap();
    for (a, b) in run_a.iter().zip(&run_b) {
        assert_close(&a.frame, &b.frame, 0.0, 0.0, "fork/restore exact frame parity");
        assert_close(
            &a.future_pyramid.as_ref().unwrap().f3,
            &b.future_pyramid.as_ref().unwrap().f3,
            0.0,
            0.0,
            "fork/restore exact future f3",
        );
    }

    // Strict restore_state validation checks.
    let mut bad_ctx = snap.clone();
    bad_ctx.context = Tensor::zeros([1, 3, 32, 32]);
    assert!(eng.restore_state(&bad_ctx).is_err());

    let mut bad_dtype = snap.clone();
    bad_dtype.context = snap.context.to_dtype(DType::F16).unwrap();
    assert!(eng.restore_state(&bad_dtype).is_err());

    let mut bad_mem = snap.clone();
    bad_mem.memory = None;
    assert!(eng.restore_state(&bad_mem).is_err());

    let mut bad_future = snap.clone();
    let fp = snap.last_future.as_ref().unwrap();
    bad_future.last_future =
        Some(FuturePyramid { f3: Tensor::zeros([1, 1, 4, 4]), f4: fp.f4.clone(), f5: fp.f5.clone() });
    assert!(eng.restore_state(&bad_future).is_err());

    // LatentOmniModel works seamlessly through OmniRolloutEngine!
    let latent = make_tiny_latent_model(205);
    let mut lat_eng = OmniRolloutEngine::new(latent, SampleConfig::new(OdeSolver::Euler, 1), 17).unwrap();
    let lat_frames = [make_test_image(128, 128, 1), make_test_image(128, 128, 2)];
    lat_eng.reset_frames(&lat_frames, Some(17)).unwrap();
    let ls = lat_eng.step(&Action::Discrete(2)).unwrap();
    assert_eq!(ls.frame.dims(), [1, 3, 128, 128]);
    assert_eq!(ls.raw_latent.dims(), [1, 4, 32, 32]);
    assert!(ls.future_pyramid.is_some());
    let lat_dets = ls.anticipated_detections(lat_eng.omni_model(), &nms, DEFAULT_IOU_FUSION_ALPHA).unwrap();
    for d in &lat_dets {
        assert!(d.score.is_finite() && d.class < 3);
    }
}

#[test]
fn temporal_detect_stream_fusion_toggle_o2o_and_anticipate() {
    let model_a = make_tiny_model(WorldActionConfig::Discrete { num_actions: 4 }, 2, 8, true, 303);
    // Raise cls bias slightly so boxes pass conf threshold clearly.
    {
        let _g = no_grad();
        for (name, p) in model_a.named_parameters() {
            if name.contains("detect_head.") && name.ends_with(".out.bias") && p.dims() == [3] {
                p.copy_from(&Tensor::from_slice(&[0.6f32, 0.4, 0.2], [3]).unwrap()).unwrap();
            }
        }
    }
    let model_b = model_a.clone_weights().unwrap();
    let model_c = model_a.clone_weights().unwrap();

    let nms = NmsConfig { conf: 0.2, ..NmsConfig::default() };
    let mut eng_fused = TemporalDetectEngine::new(model_a, nms.clone(), DEFAULT_IOU_FUSION_ALPHA).unwrap();
    let mut eng_unfused = TemporalDetectEngine::new(model_b, nms.clone(), DEFAULT_IOU_FUSION_ALPHA)
        .unwrap()
        .with_predictive_fusion(false);
    let mut eng_twin = TemporalDetectEngine::new(model_c, nms.clone(), DEFAULT_IOU_FUSION_ALPHA).unwrap();

    let f0 = make_test_image(32, 32, 10);
    let f1 = make_test_image(32, 32, 20);
    let f2 = make_test_image(32, 32, 30);

    // Calling detect_next or anticipate before reset fails cleanly.
    assert!(eng_fused.detect_next(&f0, None).is_err());
    assert!(eng_fused.anticipate(&[Action::Discrete(0)]).is_err());

    let out0 = eng_fused.reset(&f0, 42).unwrap();
    let out0_unfused = eng_unfused.reset(&f0, 42).unwrap();
    let out0_twin = eng_twin.reset(&f0, 42).unwrap();
    assert_eq!(out0.frame_index, 0);
    assert!(!out0.used_prior);
    assert!(eng_fused.pending_prior().is_some());
    assert!(out0.reward.is_some());
    assert!(out0.done_prob.is_some());
    // Frame 0 matches single-frame O2O `detect_image` identically.
    let single0 = eng_fused.model().detect_image(&f0, &nms, DEFAULT_IOU_FUSION_ALPHA).unwrap();
    assert_eq!(out0.detections, single0);
    assert_eq!(out0.detections, out0_unfused.detections);
    assert_eq!(out0.detections, out0_twin.detections);

    // Frame 1: `eng_fused` uses `pending_prior` (perturbed gamma != 0), while `eng_unfused` skips it.
    let out1 = eng_fused.detect_next(&f1, Some(&Action::Discrete(1))).unwrap();
    let out1_unfused = eng_unfused.detect_next(&f1, Some(&Action::Discrete(1))).unwrap();
    let out1_twin = eng_twin.detect_next(&f1, Some(&Action::Discrete(1))).unwrap();
    assert_eq!(out1.frame_index, 1);
    assert!(out1.used_prior);
    assert!(!out1_unfused.used_prior);
    let single1 = eng_unfused.model().detect_image(&f1, &nms, DEFAULT_IOU_FUSION_ALPHA).unwrap();
    assert_eq!(out1_unfused.detections, single1);
    assert_eq!(out1.detections, out1_twin.detections);
    assert_ne!(
        out1.detections, out1_unfused.detections,
        "non-zero PredictiveFusionGate gamma should visibly modulate fused detections"
    );

    // Anticipate horizon=4 on `eng_fused` must leave live state completely untouched!
    let pre_state = eng_fused.rollout_state().clone();
    let forecast = eng_fused
        .anticipate(&[Action::Discrete(0), Action::Discrete(1), Action::Discrete(2), Action::Discrete(3)])
        .unwrap();
    assert_eq!(forecast.len(), 4);
    for (i, step) in forecast.iter().enumerate() {
        assert_eq!(step.horizon, i + 1);
        assert!(step.reward.is_some());
        assert!(step.done_prob.is_some());
    }
    let post_state = eng_fused.rollout_state();
    assert_eq!(post_state.step, pre_state.step);
    assert_eq!(post_state.philox_counter, pre_state.philox_counter);
    assert_close(&post_state.context, &pre_state.context, 0.0, 0.0, "anticipate preserves context");
    assert_close(
        post_state.memory.as_ref().unwrap(),
        pre_state.memory.as_ref().unwrap(),
        0.0,
        0.0,
        "anticipate preserves memory",
    );

    // Next real frame after `anticipate` matches the un-anticipated twin bit-identically!
    let out2 = eng_fused.detect_next(&f2, None).unwrap();
    let out2_twin = eng_twin.detect_next(&f2, None).unwrap();
    assert_eq!(out2.detections, out2_twin.detections);
    assert_eq!(out2.anticipated_detections, out2_twin.anticipated_detections);
    assert_eq!(out2.reward, out2_twin.reward);
    assert_eq!(out2.done_prob, out2_twin.done_prob);
}

#[test]
fn temporal_detect_causal_memory_no_double_ingest_and_action_conditioning() {
    // Test both `context_len == 1` (where `action_history` is unused, so `prev_action` can ONLY
    // enter via `SpatialMemoryCell`) and `context_len == 2`.
    for context_len in [1usize, 2usize] {
        let model = make_tiny_model(
            WorldActionConfig::Discrete { num_actions: 4 },
            context_len,
            8,
            false,
            350 + context_len as u64,
        );
        // Amplify action embeddings so distinct actions produce unmistakable memory divergence.
        {
            let _g = no_grad();
            let mut rng = Rng::seed(360 + context_len as u64);
            for (name, p) in model.named_parameters() {
                if name.contains("cond_embed.") && name.ends_with(".weight") {
                    p.copy_from(&p.mul_scalar(3.0).unwrap()).unwrap();
                } else if name.contains("memory.") && name.ends_with(".weight") {
                    p.copy_from(&Tensor::randn(p.dims(), 0.0, 0.25, &mut rng)).unwrap();
                }
            }
        }
        model.eval();

        let nms = NmsConfig { conf: 0.1, ..NmsConfig::default() };
        let mut eng_a =
            TemporalDetectEngine::new(model.clone_weights().unwrap(), nms.clone(), DEFAULT_IOU_FUSION_ALPHA)
                .unwrap();
        let mut eng_b =
            TemporalDetectEngine::new(model.clone_weights().unwrap(), nms.clone(), DEFAULT_IOU_FUSION_ALPHA)
                .unwrap();
        let mut eng_none =
            TemporalDetectEngine::new(model.clone_weights().unwrap(), nms.clone(), DEFAULT_IOU_FUSION_ALPHA)
                .unwrap();

        let f0 = make_test_image(32, 32, 11);
        let f1 = make_test_image(32, 32, 22);
        let a0 = Action::Discrete(1);
        let a0_alt = Action::Discrete(3);
        let a1 = Action::Discrete(2);

        // 1. After `reset(f0)`, live rollout memory MUST remain `h_0 = 0` (speculative prior does
        //    not overwrite live memory).
        let _ = eng_a.reset(&f0, 77).unwrap();
        let _ = eng_b.reset(&f0, 77).unwrap();
        let _ = eng_none.reset(&f0, 77).unwrap();
        let h0 = eng_a.rollout_state().memory.as_ref().unwrap();
        let zeros = Tensor::zeros_like(h0).unwrap();
        assert_close(h0, &zeros, 0.0, 0.0, &format!("ctx_len={context_len} reset keeps h_0 = 0"));

        // 2. Advance to `f1` with `Some(a0)` vs `Some(a0_alt)` vs `None`.
        let _ = eng_a.detect_next(&f1, Some(&a0)).unwrap();
        let _ = eng_b.detect_next(&f1, Some(&a0_alt)).unwrap();
        let _ = eng_none.detect_next(&f1, None).unwrap();

        let h1_a = eng_a.rollout_state().memory.as_ref().unwrap();
        let h1_b = eng_b.rollout_state().memory.as_ref().unwrap();
        let h1_none = eng_none.rollout_state().memory.as_ref().unwrap();

        // `prev_action` MUST enter `SpatialMemoryCell` even when `context_len == 1`!
        let max_diff = |x: &Tensor, y: &Tensor| -> f32 {
            let xv = x.to_vec::<f32>().unwrap();
            let yv = y.to_vec::<f32>().unwrap();
            xv.iter().zip(&yv).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max)
        };
        assert!(
            max_diff(h1_a, h1_b) > 1e-4,
            "ctx_len={context_len}: distinct prev_actions must produce distinct live memory h_1"
        );
        assert!(
            max_diff(h1_a, h1_none) > 1e-4,
            "ctx_len={context_len}: Some(a0) must differ from None (null action) in live memory h_1"
        );

        // 3. Exact causal parity: `h_1` on `eng_a` MUST equal ONE step of `OmniRolloutEngine` from
        //    `(context=[f0..f0], memory=h_0)` with `a0` — proving `f1` was NOT double-ingested!
        let det_cfg = TemporalDetectEngine::<FoloOmniModel>::default_sample_config();
        let mut ref_rollout = OmniRolloutEngine::new(model.clone_weights().unwrap(), det_cfg, 77).unwrap();
        ref_rollout.reset_frames(std::slice::from_ref(&f0), Some(77)).unwrap();
        let _ = ref_rollout.step(&a0).unwrap();
        let h1_ref = ref_rollout.state().memory.as_ref().unwrap().clone();
        assert_close(
            h1_a,
            &h1_ref,
            1e-5,
            1e-5,
            &format!("ctx_len={context_len}: detect_next(f1, Some(a0)) memory must equal Cell(f0, a0, h0)"),
        );

        // 4. `anticipate([a1])` from `eng_a` must match `OmniRolloutEngine::step(a1)` starting from
        //    the exact causal state `(context=[..., f1], action_history=[..., a0], memory=h_1_ref)`.
        let forecast = eng_a.anticipate(std::slice::from_ref(&a1)).unwrap();
        assert_eq!(forecast.len(), 1);
        let mut causal_state = eng_a.rollout_state().clone();
        causal_state.memory = Some(h1_ref);
        ref_rollout.restore_state(&causal_state).unwrap();
        let ref_step = ref_rollout.step(&a1).unwrap();
        let ref_dets = ref_step
            .anticipated_detections(ref_rollout.omni_model(), &nms, DEFAULT_IOU_FUSION_ALPHA)
            .unwrap();
        assert_eq!(forecast[0].detections, ref_dets);
        assert!((forecast[0].reward.unwrap() - ref_step.reward().unwrap().unwrap()).abs() < 1e-5);
        assert!((forecast[0].done_prob.unwrap() - ref_step.done_prob().unwrap().unwrap()).abs() < 1e-5);
    }
}

#[test]
fn temporal_detect_transactional_rollback_and_rollout_done_nan_guard() {
    let model = make_tiny_model(WorldActionConfig::Discrete { num_actions: 4 }, 2, 8, false, 380);
    let nms = NmsConfig { conf: 0.1, ..NmsConfig::default() };

    let mut eng =
        TemporalDetectEngine::new(model.clone_weights().unwrap(), nms.clone(), DEFAULT_IOU_FUSION_ALPHA)
            .unwrap();
    let mut clean_twin =
        TemporalDetectEngine::new(model.clone_weights().unwrap(), nms, DEFAULT_IOU_FUSION_ALPHA).unwrap();

    let f0 = make_test_image(32, 32, 1);
    let f1 = make_test_image(32, 32, 2);
    let f2 = make_test_image(32, 32, 3);
    let bad_frame = make_test_image(16, 16, 4);

    let out0 = eng.reset(&f0, 55).unwrap();
    let twin0 = clean_twin.reset(&f0, 55).unwrap();
    assert_eq!(out0.detections, twin0.detections);
    let state_after_reset = eng.rollout_state().clone();

    // Helper to save/overwrite `done_out.bias` in-place to force a LATE error inside `compute_next_prior`.
    let set_done_bias = |m: &FoloOmniModel, vals: [f32; 2]| -> [f32; 2] {
        let _g = no_grad();
        let (_, p) = m
            .named_parameters()
            .into_iter()
            .find(|(name, _)| name.ends_with("reward_done_head.done_out.bias"))
            .expect("done_out.bias parameter");
        let saved = p.to_vec::<f32>().unwrap();
        p.copy_from(&Tensor::from_slice(&vals, [2]).unwrap()).unwrap();
        [saved[0], saved[1]]
    };

    // 1. Force a late NaN done-logit error during `detect_next`: must fail and leave engine untouched!
    let saved_bias = set_done_bias(eng.model(), [f32::NAN, 0.0]);
    assert!(eng.detect_next(&f1, Some(&Action::Discrete(2))).is_err());
    assert_eq!(eng.rollout_state().step, state_after_reset.step);
    assert_eq!(eng.rollout_state().philox_counter, state_after_reset.philox_counter);
    assert_close(&eng.rollout_state().context, &state_after_reset.context, 0.0, 0.0, "rollback context");
    assert_close(
        eng.rollout_state().memory.as_ref().unwrap(),
        state_after_reset.memory.as_ref().unwrap(),
        0.0,
        0.0,
        "rollback memory",
    );

    // 2. Also verify a late error during `reset` on an already-initialized engine leaves it untouched!
    assert!(eng.reset(&f2, 999).is_err());
    assert_eq!(eng.rollout_state().seed, 55);
    assert_eq!(eng.rollout_state().step, state_after_reset.step);
    assert_close(&eng.rollout_state().context, &state_after_reset.context, 0.0, 0.0, "reset rollback ctx");

    // Restore clean bias and also test an invalid-resolution frame error.
    set_done_bias(eng.model(), saved_bias);
    assert!(eng.detect_next(&bad_frame, Some(&Action::Discrete(2))).is_err());

    // 3. Retrying `f1` and continuing to `f2` MUST match `clean_twin` bit-identically!
    let out1 = eng.detect_next(&f1, Some(&Action::Discrete(2))).unwrap();
    let twin1 = clean_twin.detect_next(&f1, Some(&Action::Discrete(2))).unwrap();
    assert_eq!(out1.frame_index, twin1.frame_index);
    assert_eq!(out1.used_prior, twin1.used_prior);
    assert_eq!(out1.detections, twin1.detections);
    assert_eq!(out1.anticipated_detections, twin1.anticipated_detections);
    assert_eq!(out1.reward, twin1.reward);
    assert_eq!(out1.done_prob, twin1.done_prob);

    let out2 = eng.detect_next(&f2, None).unwrap();
    let twin2 = clean_twin.detect_next(&f2, None).unwrap();
    assert_eq!(out2.detections, twin2.detections);
    assert_eq!(out2.anticipated_detections, twin2.anticipated_detections);
    assert_eq!(out2.reward, twin2.reward);
    assert_eq!(out2.done_prob, twin2.done_prob);

    // 4. `OmniRolloutStep::done()` rejects non-finite done logits cleanly.
    let mut r_eng = OmniRolloutEngine::new(model, SampleConfig::new(OdeSolver::Euler, 1), 13).unwrap();
    r_eng.reset_frames(&[f0, f1], Some(13)).unwrap();
    let mut step = r_eng.step(&Action::Discrete(0)).unwrap();
    step.done_logits = Some(Tensor::from_slice(&[f32::NAN, 0.0f32], [1, 2]).unwrap());
    assert!(step.done().is_err());
    step.done_logits = Some(Tensor::from_slice(&[0.0f32, f32::INFINITY], [1, 2]).unwrap());
    assert!(step.done().is_err());
}

#[test]
fn gpu_omni_rollout_parity_and_plan_replays() {
    let Some(dev) = gpu() else { return };
    let _gpu_guard = crate::gpu_plan_lock();
    let mut rng = Rng::seed(404);
    let cfg = OmniModelConfig::new(
        OmniScale::TinyTest,
        [32, 32],
        3,
        2,
        WorldActionConfig::Discrete { num_actions: 4 },
    )
    .with_memory_channels(8)
    .with_reward_done(true)
    .with_object_prior(true);
    let cpu_model = FoloOmniModel::new(cfg, &mut Rng::seed(405)).unwrap();
    perturb_zero_inits(&cpu_model, &mut rng);
    cpu_model.eval();

    let mut gpu_model = cpu_model.clone_weights().unwrap();
    gpu_model.to_device(dev).unwrap();
    gpu_model.eval();

    let sample_cfg = SampleConfig::new(OdeSolver::Midpoint, 2).with_cfg_scale(1.5);
    let mut cpu_eng = OmniRolloutEngine::new(cpu_model, sample_cfg, 555).unwrap();
    let mut gpu_eng = OmniRolloutEngine::new(gpu_model, sample_cfg, 555).unwrap();

    let frames = [make_test_image(32, 32, 5), make_test_image(32, 32, 6)];
    cpu_eng.reset_frames(&frames, Some(555)).unwrap();
    gpu_eng.reset_frames(&frames, Some(555)).unwrap();

    let actions = [Action::Discrete(0), Action::Discrete(2), Action::Discrete(1), Action::Discrete(3)];
    for (i, act) in actions.iter().enumerate() {
        let sc = cpu_eng.step(act).unwrap();
        let sg = gpu_eng.step(act).unwrap();
        assert_close(&sg.frame, &sc.frame, 6e-3, 6e-3, &format!("gpu omni rollout step {i} frame"));
        let fp_c = sc.future_pyramid.as_ref().unwrap();
        let fp_g = sg.future_pyramid.as_ref().unwrap();
        assert_close(&fp_g.f3, &fp_c.f3, 6e-3, 6e-3, &format!("gpu omni rollout step {i} f3"));
        assert_close(&fp_g.f4, &fp_c.f4, 6e-3, 6e-3, &format!("gpu omni rollout step {i} f4"));
        assert_close(&fp_g.f5, &fp_c.f5, 6e-3, 6e-3, &format!("gpu omni rollout step {i} f5"));
        let rc = sc.reward().unwrap().unwrap();
        let rg = sg.reward().unwrap().unwrap();
        assert!((rg - rc).abs() < 2e-2, "step {i} reward gpu={rg} cpu={rc}");
    }

    // ForwardPlans warms up on step 0, records on step 1, and replays 100% on steps 2 & 3!
    assert_eq!(
        gpu_eng.plan_replays(),
        2,
        "expected 100% ForwardPlans replays after warmup+record (2 of 2), refusal={:?}",
        gpu_eng.plan_refusal()
    );
    // One more step replays immediately too (3 of 3 post-record steps).
    let _ = gpu_eng.step(&Action::Discrete(1)).unwrap();
    assert_eq!(gpu_eng.plan_replays(), 3);
}

#[test]
fn prev_n3_perception_parity_and_gpu_vision_plan_replays() {
    let model = make_tiny_model(WorldActionConfig::Discrete { num_actions: 4 }, 2, 0, false, 601);
    let mut rng = Rng::seed(602);
    let ctx = Tensor::randn([2, 6, 32, 32], 0.0, 0.5, &mut rng);

    let full = model.extract_perception_context(&ctx).unwrap();
    let c_prev = ctx.narrow(1, 0, 3).unwrap();
    let prev_pyr = model.encoder.forward(&c_prev).unwrap();
    let prev_n3 = model.neck.forward(&prev_pyr).unwrap().n3;
    let cached = model.extract_perception_context_with_prev_n3(&ctx, Some(&prev_n3)).unwrap();

    assert_close(&cached.n3, &full.n3, 1e-5, 1e-5, "prev_n3 cached n3 parity");
    assert_close(&cached.delta_n3, &full.delta_n3, 1e-5, 1e-5, "prev_n3 cached delta_n3 parity");
    assert_close(&cached.s3, &full.s3, 1e-5, 1e-5, "prev_n3 cached s3 parity");

    let Ok(dev) = folo_gpu::init() else {
        return;
    };
    let _gpu_guard = crate::gpu_plan_lock();
    let mut gpu_model = model.clone_weights().unwrap();
    gpu_model.to_device(dev).unwrap();
    gpu_model.eval();

    let img = make_test_image(32, 32, 9);
    let nms = NmsConfig { conf: 0.01, ..NmsConfig::default() };

    gpu_model.set_vision_plans_enabled(false);
    let eager_dets = gpu_model.detect_image(&img, &nms, DEFAULT_IOU_FUSION_ALPHA).unwrap();

    gpu_model.set_vision_plans_enabled(true);
    let _ = gpu_model.detect_image(&img, &nms, DEFAULT_IOU_FUSION_ALPHA).unwrap(); // warmup
    let _ = gpu_model.detect_image(&img, &nms, DEFAULT_IOU_FUSION_ALPHA).unwrap(); // record
    let replay_dets = gpu_model.detect_image(&img, &nms, DEFAULT_IOU_FUSION_ALPHA).unwrap(); // replay 1
    assert_eq!(gpu_model.vision_plan_replays(), 1);
    assert_eq!(replay_dets.len(), eager_dets.len());
    for (a, b) in replay_dets.iter().zip(&eager_dets) {
        assert_eq!(a.class, b.class);
        assert!((a.score - b.score).abs() < 1e-4, "score mismatch: {} vs {}", a.score, b.score);
    }
}

#[test]
fn prev_n3_provenance_rejects_mutated_context_cross_engine_and_autocast_reset() {
    let sample_cfg = SampleConfig::new(OdeSolver::Euler, 1).with_deterministic_init(true);
    let model_a = make_tiny_model(WorldActionConfig::Discrete { num_actions: 4 }, 2, 0, false, 710);
    let model_b = make_tiny_model(WorldActionConfig::Discrete { num_actions: 4 }, 2, 0, false, 711);

    let mut rng = Rng::seed(712);
    let ctx_orig = Tensor::randn([1, 6, 32, 32], 0.0, 0.5, &mut rng);
    let ctx_alt = Tensor::randn([1, 6, 32, 32], 0.5, 0.8, &mut rng);

    // 1. Fork a state, replace `state.context` with a different same-shaped tensor, restore,
    //    and verify step output matches a fresh uncached reset_tensor step (no stale `prev_n3`).
    let mut eng_a = OmniRolloutEngine::new(model_a.clone_weights().unwrap(), sample_cfg, 19).unwrap();
    eng_a.reset_tensor(ctx_orig.clone(), Some(19)).unwrap();
    let mut mutated_snap = eng_a.fork_state();
    mutated_snap.context = ctx_alt.clone();
    eng_a.restore_state(&mutated_snap).unwrap();
    let step_mutated = eng_a.step(&Action::Discrete(2)).unwrap();

    let mut fresh_a = OmniRolloutEngine::new(model_a.clone_weights().unwrap(), sample_cfg, 19).unwrap();
    fresh_a.reset_tensor(ctx_alt.clone(), Some(19)).unwrap();
    let step_fresh_a = fresh_a.step(&Action::Discrete(2)).unwrap();
    assert_close(
        &step_mutated.frame,
        &step_fresh_a.frame,
        1e-6,
        1e-6,
        "mutated context ignores stale prev_n3",
    );

    // Also verify in-place mutation of `state.context` via `copy_from` invalidates `prev_n3_tag`.
    eng_a.reset_tensor(ctx_orig.clone(), Some(19)).unwrap();
    let inplace_snap = eng_a.fork_state();
    {
        let _ng = no_grad();
        inplace_snap.context.copy_from(&ctx_alt).unwrap();
    }
    eng_a.restore_state(&inplace_snap).unwrap();
    let step_inplace = eng_a.step(&Action::Discrete(2)).unwrap();
    assert_close(
        &step_inplace.frame,
        &step_fresh_a.frame,
        1e-6,
        1e-6,
        "in-place mutated context ignores stale prev_n3",
    );

    // 2. Restore a state forked from Engine A into a second same-shaped Engine B with different
    //    weights (both single-stream `restore_state` and batched `reset_from_rollout_state`).
    eng_a.reset_tensor(ctx_orig.clone(), Some(19)).unwrap();
    let snap_from_a = eng_a.fork_state();

    let mut eng_b = OmniRolloutEngine::new(model_b.clone_weights().unwrap(), sample_cfg, 19).unwrap();
    eng_b.restore_state(&snap_from_a).unwrap();
    let step_b_restored = eng_b.step(&Action::Discrete(1)).unwrap();

    let mut fresh_b = OmniRolloutEngine::new(model_b.clone_weights().unwrap(), sample_cfg, 19).unwrap();
    fresh_b.reset_tensor(ctx_orig.clone(), Some(19)).unwrap();
    let step_b_fresh = fresh_b.step(&Action::Discrete(1)).unwrap();
    assert_close(
        &step_b_restored.frame,
        &step_b_fresh.frame,
        1e-6,
        1e-6,
        "cross-engine restore ignores Engine A's prev_n3",
    );

    let mut batched_b =
        BatchedOmniRolloutEngine::new(model_b.clone_weights().unwrap(), sample_cfg, 2, 19).unwrap();
    batched_b.reset_from_rollout_state(&snap_from_a).unwrap();
    let bstep = batched_b.step_batch(&[Action::Discrete(1), Action::Discrete(1)]).unwrap();
    let b_frame0 = bstep.frames.as_ref().unwrap().narrow(0, 0, 1).unwrap();
    assert_close(
        &b_frame0,
        &step_b_fresh.frame,
        1e-6,
        1e-6,
        "cross-engine broadcast_rollout_state ignores Engine A's prev_n3",
    );

    // 3. Reset an F32 engine inside `with_autocast(true, ...)` and assert `prev_n3` stays F32
    //    and matches a non-autocast reset identically.
    let mut eng_ac = OmniRolloutEngine::new(model_a.clone_weights().unwrap(), sample_cfg, 19).unwrap();
    with_autocast(true, || eng_ac.reset_tensor(ctx_orig.clone(), Some(19))).unwrap();
    assert_eq!(eng_ac.dtype(), DType::F32);
    let step_ac = eng_ac.step(&Action::Discrete(3)).unwrap();
    assert_eq!(step_ac.frame.dtype(), DType::F32);

    let mut eng_no_ac = OmniRolloutEngine::new(model_a.clone_weights().unwrap(), sample_cfg, 19).unwrap();
    eng_no_ac.reset_tensor(ctx_orig.clone(), Some(19)).unwrap();
    let step_no_ac = eng_no_ac.step(&Action::Discrete(3)).unwrap();
    assert_close(&step_ac.frame, &step_no_ac.frame, 0.0, 0.0, "autocast(true) reset preserves F32 prev_n3");

    let mut bat_ac =
        BatchedOmniRolloutEngine::new(model_a.clone_weights().unwrap(), sample_cfg, 2, 19).unwrap();
    with_autocast(true, || bat_ac.reset_tensor_broadcast(ctx_orig.clone(), Some(19))).unwrap();
    let bat_step = bat_ac.step_batch(&[Action::Discrete(3), Action::Discrete(3)]).unwrap();
    assert_eq!(bat_step.raw_latents.dtype(), DType::F32);
    assert_close(
        &bat_step.frames.as_ref().unwrap().narrow(0, 0, 1).unwrap(),
        &step_no_ac.frame,
        1e-5,
        1e-5,
        "batched autocast(true) reset preserves F32 prev_n3",
    );

    // 4. TemporalDetectEngine with `object_prior = false` never passes unused `prev_n3` into rollout.
    let no_prior_cfg = OmniModelConfig::new(
        OmniScale::TinyTest,
        [32, 32],
        3,
        2,
        WorldActionConfig::Discrete { num_actions: 4 },
    )
    .with_object_prior(false);
    let no_prior_model = FoloOmniModel::new(no_prior_cfg, &mut Rng::seed(715)).unwrap();
    let mut td =
        TemporalDetectEngine::new(no_prior_model, NmsConfig::default(), DEFAULT_IOU_FUSION_ALPHA).unwrap();
    let f0 = make_test_image(32, 32, 1);
    let f1 = make_test_image(32, 32, 2);
    let _ = td.reset(&f0, 7).unwrap();
    let _ = td.detect_next(&f1, Some(&Action::Discrete(1))).unwrap();
    let ant = td.anticipate(&[Action::Discrete(0), Action::Discrete(2)]).unwrap();
    assert_eq!(ant.len(), 2);
}

#[test]
fn detect_image_respects_live_detect_head_has_iou_head_toggle() {
    let mut rng = Rng::seed(720);
    let cfg = OmniModelConfig::new(
        OmniScale::TinyTest,
        [32, 32],
        3,
        2,
        WorldActionConfig::Discrete { num_actions: 4 },
    )
    .with_iou_head(true)
    .with_o2o_head(false);
    let cpu_model = FoloOmniModel::new(cfg, &mut rng).unwrap();
    // Push cls bias strongly positive (+3.0) and iou bias strongly negative (-12.0) so
    // `iou_alpha = 1.0` suppresses scores near 0 when `has_iou_head == true`, whereas toggling
    // `has_iou_head = false` drops `iou_raw` and restores high cls-only scores (> 0.8).
    {
        let _ng = no_grad();
        for l in &cpu_model.detect_head.levels {
            folo_nn::init::constant_(l.cls_branch.out.bias.as_ref().unwrap(), 3.0).unwrap();
            folo_nn::init::constant_(l.box_branch.iou_out.as_ref().unwrap().bias.as_ref().unwrap(), -12.0)
                .unwrap();
        }
    }
    cpu_model.eval();

    let img = make_test_image(32, 32, 15);
    let nms = NmsConfig { conf: 0.25, ..NmsConfig::default() };

    let cpu_with_iou = cpu_model.detect_image(&img, &nms, 1.0).unwrap();
    assert!(
        cpu_with_iou.is_empty(),
        "strong negative iou bias should suppress detections when has_iou_head=true"
    );

    let mut cpu_toggled = cpu_model.clone_weights().unwrap();
    cpu_toggled.detect_head.has_iou_head = false;
    let cpu_no_iou = cpu_toggled.detect_image(&img, &nms, 1.0).unwrap();
    assert!(!cpu_no_iou.is_empty(), "toggling has_iou_head=false must emit non-IoU detections");

    let Some(dev) = gpu() else { return };
    let _gpu_guard = crate::gpu_plan_lock();

    // Case A: Toggle `has_iou_head = false` BEFORE warming `vision_plans`.
    let mut gpu_pre = cpu_model.clone_weights().unwrap();
    gpu_pre.to_device(dev).unwrap();
    gpu_pre.eval();
    gpu_pre.detect_head.has_iou_head = false;

    gpu_pre.set_vision_plans_enabled(false);
    let eager_pre = gpu_pre.detect_image(&img, &nms, 1.0).unwrap();
    assert!(!eager_pre.is_empty());

    gpu_pre.set_vision_plans_enabled(true);
    let _ = gpu_pre.detect_image(&img, &nms, 1.0).unwrap(); // warmup
    let _ = gpu_pre.detect_image(&img, &nms, 1.0).unwrap(); // record
    let replay_pre = gpu_pre.detect_image(&img, &nms, 1.0).unwrap(); // replay
    assert_eq!(gpu_pre.vision_plan_replays(), 1);
    assert_eq!(replay_pre.len(), eager_pre.len());
    for (a, b) in replay_pre.iter().zip(&eager_pre) {
        assert_eq!(a.class, b.class);
        assert!((a.score - b.score).abs() < 1e-4);
    }

    // Case B: Warm & replay `vision_plans` WITH `has_iou_head = true`, THEN toggle `has_iou_head = false`.
    let mut gpu_post = cpu_model.clone_weights().unwrap();
    gpu_post.to_device(dev).unwrap();
    gpu_post.eval();
    gpu_post.set_vision_plans_enabled(true);
    let _ = gpu_post.detect_image(&img, &nms, 1.0).unwrap(); // warmup (iou=true)
    let _ = gpu_post.detect_image(&img, &nms, 1.0).unwrap(); // record (iou=true)
    let with_iou = gpu_post.detect_image(&img, &nms, 1.0).unwrap(); // replay (iou=true)
    assert!(with_iou.is_empty());
    assert_eq!(gpu_post.vision_plan_replays(), 1);

    gpu_post.detect_head.has_iou_head = false;
    let _ = gpu_post.detect_image(&img, &nms, 1.0).unwrap(); // warmup (iou=false)
    let _ = gpu_post.detect_image(&img, &nms, 1.0).unwrap(); // record (iou=false)
    let after_toggle = gpu_post.detect_image(&img, &nms, 1.0).unwrap(); // replay (iou=false)
    assert_eq!(gpu_post.vision_plan_replays(), 2);
    assert!(!after_toggle.is_empty(), "after toggling has_iou_head=false must not reuse stale IoU plan");
    assert_eq!(after_toggle.len(), eager_pre.len());
    for (a, b) in after_toggle.iter().zip(&eager_pre) {
        assert_eq!(a.class, b.class);
        assert!((a.score - b.score).abs() < 1e-4);
    }
}
