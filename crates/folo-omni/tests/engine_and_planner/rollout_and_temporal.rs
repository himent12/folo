//! Tests for `OmniRolloutEngine` (CPU parity vs `folo_world::RolloutEngine`, fork/restore
//! determinism + validation, `anticipated_detections`, latent mode, GPU `ForwardPlans` replays)
//! and `TemporalDetectEngine` (streaming prior fusion toggle, O2O eval semantics, `anticipate`).

use folo_core::rng::Rng;
use folo_core::{DType, Tensor, no_grad};
use folo_data::world::Action;
use folo_nn::Module;
use folo_vision::model::v2::DEFAULT_IOU_FUSION_ALPHA;
use folo_vision::nms::NmsConfig;
use folo_world::{OdeSolver, RolloutEngine, SampleConfig, TimeSchedule, WorldActionConfig};

use folo_omni::{
    FoloOmniModel, FuturePyramid, OmniModelConfig, OmniRolloutEngine, OmniScale, TemporalDetectEngine,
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
fn gpu_omni_rollout_parity_and_plan_replays() {
    let Some(dev) = gpu() else { return };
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
