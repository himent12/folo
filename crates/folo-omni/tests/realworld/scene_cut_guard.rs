//! Integration tests for the opt-in streaming scene-cut auto-reset guard
//! (`SceneCutGuardConfig`, `SceneCutEvent`, `StreamCutGuard`) wired into
//! `TemporalDetectEngine` and `OmniReflexRunner` across pixel, latent, CPU, and GPU paths.

use crate::common;

use folo_core::rng::Rng;
use folo_core::{DType, Tensor};
use folo_data::Image;
use folo_data::world::Action;
use folo_nn::Module;
use folo_vision::model::v2::DEFAULT_IOU_FUSION_ALPHA;
use folo_vision::nms::{Detection, NmsConfig};
use folo_world::WorldActionConfig;

use folo_omni::{
    FoloOmniModel, OmniActorCritic, OmniModelConfig, OmniReflexRunner, OmniScale, SceneCutGuardConfig,
    StreamCutGuard, TemporalDetectEngine,
};

use common::{
    assert_bits_eq, clone_eval_on, gpu, gpu_plan_lock, make_future_pyramid, make_tiny_latent_model,
    make_tiny_model, perturb_zero_inits, small_sota_ac_cfg,
};

/// Build a smooth dark-blue moving-box scene (Scene A) at `(w, h)` for step `step`.
fn scene_a_frame(w: u32, h: u32, step: u32) -> Image {
    let mut img = Image::new(w, h, [14, 24, 52]);
    let bx = ((step * 2) % w.saturating_sub(8).max(1)) as i64;
    img.fill_rect(bx, 6, bx + 8, 14, [30, 80, 140]);
    img
}

/// Build a visually distinct bright-warm scene (Scene B) at `(w, h)` for step `step`.
fn scene_b_frame(w: u32, h: u32, step: u32) -> Image {
    let mut img = Image::new(w, h, [238, 210, 168]);
    let bx = (w.saturating_sub(10) as i64 - (step as i64) * 2).max(0);
    img.fill_rect(bx, (h as i64 / 2).saturating_sub(4), bx + 8, (h as i64 / 2) + 4, [250, 95, 45]);
    img
}

/// Build a third high-contrast bright-white-tinted scene (Scene C) at `(w, h)`.
fn scene_c_frame(w: u32, h: u32) -> Image {
    let mut img = Image::new(w, h, [235, 245, 235]);
    img.fill_rect(4, 4, (w as i64) - 4, (h as i64) - 4, [225, 250, 230]);
    img
}

fn assert_detections_bit_identical(a: &[Detection], b: &[Detection], label: &str) {
    assert_eq!(a.len(), b.len(), "{label}: detection count mismatch ({} vs {})", a.len(), b.len());
    for (i, (da, db)) in a.iter().zip(b).enumerate() {
        assert_eq!(da.class, db.class, "{label}[{i}]: class mismatch");
        assert_eq!(da.score.to_bits(), db.score.to_bits(), "{label}[{i}]: score bits mismatch");
        assert_eq!(da.bbox.x1.to_bits(), db.bbox.x1.to_bits(), "{label}[{i}]: x1 bits mismatch");
        assert_eq!(da.bbox.y1.to_bits(), db.bbox.y1.to_bits(), "{label}[{i}]: y1 bits mismatch");
        assert_eq!(da.bbox.x2.to_bits(), db.bbox.x2.to_bits(), "{label}[{i}]: x2 bits mismatch");
        assert_eq!(da.bbox.y2.to_bits(), db.bbox.y2.to_bits(), "{label}[{i}]: y2 bits mismatch");
    }
}

fn test_nms() -> NmsConfig {
    NmsConfig { conf: 0.01, iou: 0.5, max_det: 32, ..NmsConfig::default() }
}

#[test]
fn config_validation_rejects_invalid_and_engine_setters_are_transactional() {
    let bad_cfgs = [
        SceneCutGuardConfig::recommended().with_l1_threshold(f32::NAN),
        SceneCutGuardConfig::recommended().with_l1_threshold(f32::INFINITY),
        SceneCutGuardConfig::recommended().with_l1_threshold(0.0),
        SceneCutGuardConfig::recommended().with_l1_threshold(-0.2),
        SceneCutGuardConfig::recommended().with_l1_threshold(1.1),
        SceneCutGuardConfig::recommended().with_hist_threshold(f32::NAN),
        SceneCutGuardConfig::recommended().with_hist_threshold(f32::NEG_INFINITY),
        SceneCutGuardConfig::recommended().with_hist_threshold(0.0),
        SceneCutGuardConfig::recommended().with_hist_threshold(1.2),
        SceneCutGuardConfig::recommended().with_adaptive_ratio(0.5),
        SceneCutGuardConfig::recommended().with_adaptive_ratio(f32::NAN),
        SceneCutGuardConfig::recommended().with_adaptive_ratio(f32::INFINITY),
        SceneCutGuardConfig::recommended().with_min_shot_len(0),
    ];

    let model = make_tiny_model(WorldActionConfig::Discrete { num_actions: 4 }, 2, 8, false, 11);
    let mut engine = TemporalDetectEngine::new(model, test_nms(), DEFAULT_IOU_FUSION_ALPHA)
        .unwrap()
        .with_scene_cut_guard(SceneCutGuardConfig::recommended())
        .unwrap();
    let mut runner = OmniReflexRunner::new(test_nms(), DEFAULT_IOU_FUSION_ALPHA)
        .unwrap()
        .with_scene_cut_guard(SceneCutGuardConfig::recommended())
        .unwrap();

    for bad in &bad_cfgs {
        assert!(bad.validate().is_err(), "expected invalid: {bad:?}");
        assert!(engine.set_scene_cut_guard(bad.clone()).is_err());
        assert_eq!(engine.scene_cut_guard_config(), &SceneCutGuardConfig::recommended());
        assert!(runner.set_scene_cut_guard(bad.clone()).is_err());
        assert_eq!(runner.scene_cut_guard_config(), &SceneCutGuardConfig::recommended());
    }
}

#[test]
fn temporal_detect_disabled_default_and_enabled_cut_matches_fresh_reset() {
    let model = make_tiny_model(WorldActionConfig::Discrete { num_actions: 4 }, 2, 8, false, 23);
    let nms = test_nms();
    let mut eng_default =
        TemporalDetectEngine::new(model.clone_weights().unwrap(), nms.clone(), DEFAULT_IOU_FUSION_ALPHA)
            .unwrap();
    let mut eng_disabled =
        TemporalDetectEngine::new(model.clone_weights().unwrap(), nms.clone(), DEFAULT_IOU_FUSION_ALPHA)
            .unwrap()
            .with_scene_cut_guard(SceneCutGuardConfig::default())
            .unwrap();
    let mut eng_guarded =
        TemporalDetectEngine::new(model.clone_weights().unwrap(), nms.clone(), DEFAULT_IOU_FUSION_ALPHA)
            .unwrap()
            .with_scene_cut_guard(SceneCutGuardConfig::recommended())
            .unwrap();
    let mut eng_fresh = TemporalDetectEngine::new(model, nms, DEFAULT_IOU_FUSION_ALPHA).unwrap();

    assert!(!eng_default.scene_cut_guard_config().enabled);
    assert!(eng_guarded.scene_cut_guard_config().enabled);

    // 4 smooth frames of Scene A (indices 0..=3) -> 0 cuts on all engines.
    let f0 = scene_a_frame(32, 32, 0);
    let o_def0 = eng_default.reset(&f0, 77).unwrap();
    let o_dis0 = eng_disabled.reset(&f0, 77).unwrap();
    let o_grd0 = eng_guarded.reset(&f0, 77).unwrap();
    assert_detections_bit_identical(&o_def0.detections, &o_dis0.detections, "frame0 disabled");
    assert_detections_bit_identical(&o_def0.detections, &o_grd0.detections, "frame0 guarded");
    assert_eq!(eng_guarded.scene_cut_count(), 0);
    assert!(eng_guarded.last_scene_cut().is_none());

    for step in 1..4u32 {
        let f = scene_a_frame(32, 32, step);
        let a = Action::Discrete(step % 4);
        let od = eng_default.detect_next(&f, Some(&a)).unwrap();
        let ox = eng_disabled.detect_next(&f, Some(&a)).unwrap();
        let og = eng_guarded.detect_next(&f, Some(&a)).unwrap();
        assert!(og.used_prior);
        assert_detections_bit_identical(&od.detections, &ox.detections, "smooth disabled");
        assert_detections_bit_identical(&od.detections, &og.detections, "smooth guarded");
        assert_eq!(eng_guarded.scene_cut_count(), 0);
        assert!(eng_guarded.last_scene_cut().is_none());
    }

    // Sudden scene cut at frame index 4 -> Scene B!
    let cut_frame = scene_b_frame(32, 32, 0);
    let od_cut = eng_default.detect_next(&cut_frame, Some(&Action::Discrete(1))).unwrap();
    let ox_cut = eng_disabled.detect_next(&cut_frame, Some(&Action::Discrete(1))).unwrap();
    let og_cut = eng_guarded.detect_next(&cut_frame, Some(&Action::Discrete(1))).unwrap();
    let of_cut = eng_fresh.reset(&cut_frame, 77).unwrap();

    // Disabled guard matches default bit-identically and records zero cuts.
    assert_detections_bit_identical(&od_cut.detections, &ox_cut.detections, "cut disabled vs default");
    assert_eq!(eng_disabled.scene_cut_count(), 0);
    assert!(eng_disabled.last_scene_cut().is_none());
    assert!(od_cut.used_prior);

    // Guarded engine triggered exactly 1 cut and matches freshly reset engine bit-identically!
    assert!(!og_cut.used_prior);
    assert_eq!(og_cut.frame_index, 4);
    assert_eq!(eng_guarded.scene_cut_count(), 1);
    let ev = eng_guarded.last_scene_cut().expect("expected SceneCutEvent on cut frame");
    assert_eq!(ev.frame_index, 4);
    assert!(!ev.resolution_changed);
    assert!(ev.l1_delta >= 0.35 && ev.hist_delta >= 0.45);
    assert_detections_bit_identical(&og_cut.detections, &of_cut.detections, "post-cut vs fresh reset");
    assert_detections_bit_identical(
        &og_cut.anticipated_detections,
        &of_cut.anticipated_detections,
        "post-cut anticipated vs fresh reset",
    );
    assert_bits_eq(&eng_guarded.rollout_state().context, &eng_fresh.rollout_state().context, "ctx");
    assert_bits_eq(eng_guarded.latest_memory().unwrap(), eng_fresh.latest_memory().unwrap(), "memory");
    assert_bits_eq(eng_guarded.latest_prev_n3().unwrap(), eng_fresh.latest_prev_n3().unwrap(), "prev_n3");
    assert_eq!(og_cut.reward, of_cut.reward);
    assert_eq!(og_cut.done_prob, of_cut.done_prob);
    let ant_guarded = eng_guarded.anticipate(&[Action::Discrete(2)]).unwrap();
    let ant_fresh = eng_fresh.anticipate(&[Action::Discrete(2)]).unwrap();
    assert_eq!(ant_guarded.len(), ant_fresh.len());
    assert_detections_bit_identical(
        &ant_guarded[0].detections,
        &ant_fresh[0].detections,
        "post-cut anticipate vs fresh",
    );

    // Next smooth frame in Scene B (frame index 5) clears `last_scene_cut`, keeps `scene_cut_count == 1`,
    // and continues matching the freshly reset engine bit-identically!
    let b1 = scene_b_frame(32, 32, 1);
    let og_next = eng_guarded.detect_next(&b1, None).unwrap();
    let of_next = eng_fresh.detect_next(&b1, None).unwrap();
    assert!(og_next.used_prior);
    assert_eq!(og_next.frame_index, 5);
    assert!(eng_guarded.last_scene_cut().is_none());
    assert_eq!(eng_guarded.scene_cut_count(), 1);
    assert_detections_bit_identical(&og_next.detections, &of_next.detections, "shot2 frame1 vs fresh");

    // Manual reset clears cut counters and last_scene_cut.
    let reset_out = eng_guarded.reset(&f0, 77).unwrap();
    assert_eq!(reset_out.frame_index, 0);
    assert_eq!(eng_guarded.scene_cut_count(), 0);
    assert!(eng_guarded.last_scene_cut().is_none());
}

#[test]
fn cooldown_prevents_double_reset_on_single_frame_flash_and_back_to_back_cuts() {
    let cfg = SceneCutGuardConfig::recommended().with_min_shot_len(4);

    // 1. Standalone StreamCutGuard: single-frame white flash then return to Scene A.
    let mut guard = StreamCutGuard::new(cfg.clone()).unwrap();
    let a = scene_a_frame(32, 32, 0);
    let flash = Image::new(32, 32, [255, 255, 255]);
    let b = scene_b_frame(32, 32, 0);
    let c = scene_c_frame(32, 32);

    for _ in 0..4 {
        assert!(guard.observe(&a).unwrap().is_none());
    }
    // Frame 4: white flash triggers cut #1.
    let ev1 = guard.observe(&flash).unwrap().expect("flash triggers cut");
    assert_eq!(ev1.frame_index, 4);
    assert_eq!(guard.cut_count(), 1);
    // Frame 5 (return to Scene A), Frame 6 (Scene B), Frame 7 (Scene C): all blocked by cooldown!
    assert!(guard.observe(&a).unwrap().is_none());
    assert!(guard.observe(&b).unwrap().is_none());
    assert!(guard.observe(&c).unwrap().is_none());
    assert_eq!(guard.cut_count(), 1);
    assert!(guard.last_cut().is_none());
    // Frame 8 (4 frames after frame 4 -> cooldown elapsed!): cutting back to Scene A triggers cut #2.
    let ev2 = guard.observe(&a).unwrap().expect("post-cooldown cut triggers");
    assert_eq!(ev2.frame_index, 8);
    assert_eq!(guard.cut_count(), 2);

    // Also verify single-frame flash recovery (A..A -> flash [cut #1] -> A [blocked] -> A -> A -> B [cut #2]).
    let mut flash_guard = StreamCutGuard::new(cfg.clone()).unwrap();
    for _ in 0..4 {
        assert!(flash_guard.observe(&a).unwrap().is_none());
    }
    assert!(flash_guard.observe(&flash).unwrap().is_some());
    assert!(flash_guard.observe(&a).unwrap().is_none());
    assert!(flash_guard.observe(&a).unwrap().is_none());
    assert!(flash_guard.observe(&a).unwrap().is_none());
    assert_eq!(flash_guard.cut_count(), 1);
    let ev_after = flash_guard.observe(&b).unwrap().expect("cut after cooldown after flash");
    assert_eq!(ev_after.frame_index, 8);
    assert_eq!(flash_guard.cut_count(), 2);

    // 2. Verify identical cooldown enforcement inside TemporalDetectEngine.
    let model = make_tiny_model(WorldActionConfig::Discrete { num_actions: 4 }, 2, 4, false, 31);
    let mut engine = TemporalDetectEngine::new(model, test_nms(), DEFAULT_IOU_FUSION_ALPHA)
        .unwrap()
        .with_scene_cut_guard(cfg)
        .unwrap();
    engine.reset(&a, 1).unwrap();
    for _ in 1..4 {
        engine.detect_next(&a, None).unwrap();
    }
    let o_flash = engine.detect_next(&flash, None).unwrap();
    assert!(!o_flash.used_prior);
    assert_eq!(engine.scene_cut_count(), 1);
    // Immediate return to Scene A is within cooldown -> no second reset.
    let o_back = engine.detect_next(&a, None).unwrap();
    assert!(o_back.used_prior);
    assert_eq!(engine.scene_cut_count(), 1);
    assert!(engine.last_scene_cut().is_none());
}

#[test]
fn resolution_change_handling_and_transactional_error_safety() {
    // 1. Standalone StreamCutGuard: 48x32 -> 64x32 with reset_on_resolution_change = true vs false.
    let f48 = scene_a_frame(48, 32, 0);
    let f64 = scene_a_frame(64, 32, 0);

    let mut g_on = StreamCutGuard::new(SceneCutGuardConfig::recommended()).unwrap();
    assert!(g_on.observe(&f48).unwrap().is_none());
    let ev = g_on.observe(&f64).unwrap().expect("resolution change should trigger reset");
    assert_eq!(ev.frame_index, 1);
    assert!(ev.resolution_changed);
    assert_eq!(ev.l1_delta, 1.0);
    assert_eq!(g_on.cut_count(), 1);

    let mut g_off =
        StreamCutGuard::new(SceneCutGuardConfig::recommended().with_reset_on_resolution_change(false))
            .unwrap();
    assert!(g_off.observe(&f48).unwrap().is_none());
    assert!(g_off.observe(&f64).unwrap().is_none());
    assert_eq!(g_off.cut_count(), 0);
    assert!(g_off.last_cut().is_none());

    // 2. OmniReflexRunner switching from a 32x32 model+frame (with cached 32x32 prior & memory)
    //    to a 64x32 model+frame: resets cleanly when reset_on_resolution_change = true!
    let mut rng = Rng::seed(41);
    let m32 = make_tiny_model(WorldActionConfig::Discrete { num_actions: 4 }, 2, 4, false, 42);
    let cfg64 = OmniModelConfig::new(
        OmniScale::TinyTest,
        [64, 32],
        3,
        2,
        WorldActionConfig::Discrete { num_actions: 4 },
    )
    .with_memory_channels(4)
    .with_predictive_fusion(true);
    let m64 = FoloOmniModel::new(cfg64, &mut rng).unwrap();
    perturb_zero_inits(&m64, &mut rng);
    m64.eval();

    let prior32 = make_future_pyramid(1, 32, 32, 0.25, &mut rng);
    let mem32 = Tensor::full([1, 4, 4, 4], 0.5);
    let img32 = scene_a_frame(32, 32, 0);
    let img64 = scene_a_frame(64, 32, 0);

    let mut runner_on = OmniReflexRunner::new(test_nms(), DEFAULT_IOU_FUSION_ALPHA)
        .unwrap()
        .with_scene_cut_guard(SceneCutGuardConfig::recommended())
        .unwrap();
    runner_on.set_world_prior(Some(prior32.clone()), Some(mem32.clone()));
    let r0 = runner_on.step(&m32, None, &img32).unwrap();
    assert!(r0.used_prior);
    assert_eq!(runner_on.scene_cut_count(), 0);

    // Switch to 64x32 model+frame: cut guard detects resolution change and clears stale 32x32 prior!
    let r1 = runner_on.step(&m64, None, &img64).unwrap();
    assert!(!r1.used_prior);
    let rev = runner_on.last_scene_cut().expect("expected resolution_changed event");
    assert!(rev.resolution_changed);
    assert_eq!(rev.frame_index, 1);
    assert_eq!(runner_on.scene_cut_count(), 1);

    let mut runner_fresh = OmniReflexRunner::new(test_nms(), DEFAULT_IOU_FUSION_ALPHA).unwrap();
    let r_fresh = runner_fresh.step(&m64, None, &img64).unwrap();
    assert_detections_bit_identical(&r1.detections, &r_fresh.detections, "res-change reflex vs fresh");

    // With reset_on_resolution_change = false, stale 32x32 prior causes shape error and preserves
    // transactional integrity (runner & guard state remain untouched).
    let mut runner_off = OmniReflexRunner::new(test_nms(), DEFAULT_IOU_FUSION_ALPHA)
        .unwrap()
        .with_scene_cut_guard(SceneCutGuardConfig::recommended().with_reset_on_resolution_change(false))
        .unwrap();
    runner_off.set_world_prior(Some(prior32), Some(mem32));
    runner_off.step(&m32, None, &img32).unwrap();
    assert!(runner_off.step(&m64, None, &img64).is_err());
    assert_eq!(runner_off.scene_cut_count(), 0);
    assert!(runner_off.last_scene_cut().is_none());
    // Subsequent valid 32x32 frame still succeeds cleanly!
    assert!(runner_off.step(&m32, None, &scene_a_frame(32, 32, 1)).is_ok());

    // 3. TemporalDetectEngine transactional safety on invalid resolution, invalid action, and truncated buffer.
    let mut eng = TemporalDetectEngine::new(m32, test_nms(), DEFAULT_IOU_FUSION_ALPHA)
        .unwrap()
        .with_scene_cut_guard(SceneCutGuardConfig::recommended().with_min_shot_len(1))
        .unwrap();
    eng.reset(&img32, 5).unwrap();
    let snap_ctx = eng.rollout_state().context.clone();
    assert!(eng.detect_next(&img64, None).is_err());
    assert!(eng.detect_next(&scene_b_frame(32, 32, 0), Some(&Action::Discrete(99))).is_err());
    let truncated = Image { width: 32, height: 32, data: vec![0u8; 16] };
    assert!(eng.detect_next(&truncated, None).is_err());
    assert_eq!(eng.scene_cut_count(), 0);
    assert!(eng.last_scene_cut().is_none());
    assert_bits_eq(&eng.rollout_state().context, &snap_ctx, "transactional context");
    // Valid cut frame afterwards still triggers cleanly at frame_index 1.
    let ok_cut = eng.detect_next(&scene_b_frame(32, 32, 0), None).unwrap();
    assert_eq!(ok_cut.frame_index, 1);
    assert_eq!(eng.scene_cut_count(), 1);
}

#[test]
fn reflex_runner_cut_guard_with_actor_critic_and_latent_model() {
    // 1. Pixel model + OmniActorCritic + cached prior & memory on OmniReflexRunner.
    let model = make_tiny_model(WorldActionConfig::Discrete { num_actions: 4 }, 2, 4, false, 53);
    let ac =
        OmniActorCritic::new(small_sota_ac_cfg(model.config(), 16, 1, 2, 17), &mut Rng::seed(59)).unwrap();
    let mut rng = Rng::seed(61);
    let prior = make_future_pyramid(1, 32, 32, 0.3, &mut rng);
    let mem = Tensor::full([1, 4, 4, 4], 0.4);

    let mut runner = OmniReflexRunner::new(test_nms(), DEFAULT_IOU_FUSION_ALPHA)
        .unwrap()
        .with_scene_cut_guard(SceneCutGuardConfig::recommended())
        .unwrap();
    let mut fresh = OmniReflexRunner::new(test_nms(), DEFAULT_IOU_FUSION_ALPHA).unwrap();

    runner.set_world_prior(Some(prior), Some(mem));
    for step in 0..4u32 {
        let out = runner.step(&model, Some(&ac), &scene_a_frame(32, 32, step)).unwrap();
        assert!(out.used_prior);
        assert_eq!(runner.scene_cut_count(), 0);
    }

    let b0 = scene_b_frame(32, 32, 0);
    let out_cut = runner.step(&model, Some(&ac), &b0).unwrap();
    let out_fresh = fresh.step(&model, Some(&ac), &b0).unwrap();
    assert!(!out_cut.used_prior);
    assert_eq!(out_cut.frame_index, 4);
    assert_eq!(runner.scene_cut_count(), 1);
    assert_eq!(runner.last_scene_cut().unwrap().frame_index, 4);
    assert_detections_bit_identical(&out_cut.detections, &out_fresh.detections, "reflex cut dets");
    assert_eq!(out_cut.policy_scores, out_fresh.policy_scores);
    assert_eq!(out_cut.state_value, out_fresh.state_value);

    // Subsequent Scene B frame stays clean (stale Scene A prior & memory stay cleared).
    let b1 = scene_b_frame(32, 32, 1);
    let out_b1 = runner.step(&model, Some(&ac), &b1).unwrap();
    let out_fresh_b1 = fresh.step(&model, Some(&ac), &b1).unwrap();
    assert!(!out_b1.used_prior);
    assert!(runner.last_scene_cut().is_none());
    assert_eq!(runner.scene_cut_count(), 1);
    assert_detections_bit_identical(&out_b1.detections, &out_fresh_b1.detections, "reflex b1 dets");
    assert_eq!(out_b1.policy_scores, out_fresh_b1.policy_scores);

    runner.reset();
    assert_eq!(runner.scene_cut_count(), 0);
    assert!(runner.last_scene_cut().is_none());

    // 1b. Dual-rate System-2 -> System-1 handoff via `observe_external_frame`:
    //     System-2 handles the cut frame `b0`, installs fresh Scene B prior + prev_n3, and the
    //     next smooth Scene B reflex frame `b1` MUST NOT trigger a spurious second cut or wipe priors!
    let mut rng_h = Rng::seed(67);
    let prior_a = make_future_pyramid(1, 32, 32, 0.2, &mut rng_h);
    let mem_a = Tensor::full([1, 4, 4, 4], 0.25);
    let prior_b = make_future_pyramid(1, 32, 32, 0.7, &mut rng_h);
    let mem_b = Tensor::full([1, 4, 4, 4], 0.75);
    let mut dual = OmniReflexRunner::new(test_nms(), DEFAULT_IOU_FUSION_ALPHA)
        .unwrap()
        .with_scene_cut_guard(SceneCutGuardConfig::recommended())
        .unwrap();
    dual.set_world_prior(Some(prior_a), Some(mem_a));
    for step in 0..4u32 {
        assert!(dual.step(&model, Some(&ac), &scene_a_frame(32, 32, step)).unwrap().used_prior);
    }
    let ext_ev = dual.observe_external_frame(&b0).unwrap().expect("external cut frame triggers guard");
    assert_eq!(ext_ev.frame_index, 4);
    assert_eq!(dual.scene_cut_count(), 1);
    // System-2 now hands off fresh Scene B prior + memory + prev_n3.
    dual.set_world_prior(Some(prior_b), Some(mem_b));
    dual.seed_prev_n3_from_frame(&model, &b0).unwrap();
    let out_after_handoff = dual.step(&model, Some(&ac), &b1).unwrap();
    assert!(
        out_after_handoff.used_prior,
        "fresh Scene B System-2 prior must NOT be discarded on the next smooth Scene B tick"
    );
    assert_eq!(dual.scene_cut_count(), 1);
    assert!(dual.last_scene_cut().is_none());

    // 1c. Transactional rollback on a confirmed cut forward failure (stochastic init exercises Philox):
    let m_fail = make_tiny_model(WorldActionConfig::Discrete { num_actions: 4 }, 2, 4, false, 73);
    let m_clean = make_tiny_model(WorldActionConfig::Discrete { num_actions: 4 }, 2, 4, false, 73);
    let mut eng_fail = TemporalDetectEngine::new(m_fail, test_nms(), DEFAULT_IOU_FUSION_ALPHA)
        .unwrap()
        .with_scene_cut_guard(SceneCutGuardConfig::recommended().with_min_shot_len(1))
        .unwrap();
    let mut eng_clean = TemporalDetectEngine::new(m_clean, test_nms(), DEFAULT_IOU_FUSION_ALPHA)
        .unwrap()
        .with_scene_cut_guard(SceneCutGuardConfig::recommended().with_min_shot_len(1))
        .unwrap();
    let stoch_cfg =
        folo_world::SampleConfig { deterministic_init: false, ..folo_world::SampleConfig::default() };
    eng_fail.set_sample_config(stoch_cfg).unwrap();
    eng_clean.set_sample_config(stoch_cfg).unwrap();
    let a0 = scene_a_frame(32, 32, 0);
    eng_fail.reset(&a0, 123).unwrap();
    eng_clean.reset(&a0, 123).unwrap();

    // Poison reward head bias to NaN so cold-start forward fails AFTER cut_eval.is_cut() == true.
    let saved_bias: Vec<(String, Vec<f32>, Vec<usize>)> = {
        let _ng = folo_core::no_grad();
        eng_fail
            .model()
            .named_parameters()
            .into_iter()
            .filter(|(n, _)| n.contains("reward_done") && n.ends_with(".bias"))
            .map(|(n, p)| {
                let copy = p.to_vec::<f32>().unwrap();
                let dims = p.dims().to_vec();
                p.copy_from(&Tensor::full(p.dims(), f32::NAN)).unwrap();
                (n, copy, dims)
            })
            .collect()
    };
    assert!(!saved_bias.is_empty(), "expected reward_done bias parameters");
    assert!(eng_fail.detect_next(&b0, None).is_err(), "poisoned reward bias must fail cut forward");
    assert_eq!(eng_fail.scene_cut_count(), 0);
    assert!(eng_fail.last_scene_cut().is_none());
    assert_eq!(eng_fail.rollout_state().step, 0);

    // Restore bias and retry the exact same cut frame: must match clean engine bit-identically!
    {
        let _ng = folo_core::no_grad();
        for (name, orig, dims) in saved_bias {
            for (n, p) in eng_fail.model().named_parameters() {
                if n == name {
                    p.copy_from(&Tensor::from_slice(&orig, dims.as_slice()).unwrap()).unwrap();
                }
            }
        }
    }
    let retry_out = eng_fail.detect_next(&b0, None).unwrap();
    let clean_out = eng_clean.detect_next(&b0, None).unwrap();
    assert_eq!(retry_out.frame_index, clean_out.frame_index);
    assert_eq!(eng_fail.scene_cut_count(), 1);
    assert_detections_bit_identical(&retry_out.detections, &clean_out.detections, "retry cut dets");
    assert_detections_bit_identical(
        &retry_out.anticipated_detections,
        &clean_out.anticipated_detections,
        "retry cut anticipated",
    );
    assert_bits_eq(&eng_fail.rollout_state().context, &eng_clean.rollout_state().context, "retry ctx");
    assert_bits_eq(eng_fail.latest_memory().unwrap(), eng_clean.latest_memory().unwrap(), "retry mem");

    // 2. LatentOmniModel through TemporalDetectEngine.
    let latent_a = make_tiny_latent_model(71);
    let latent_b = make_tiny_latent_model(71);
    let mut eng_lat = TemporalDetectEngine::new(latent_a, test_nms(), DEFAULT_IOU_FUSION_ALPHA)
        .unwrap()
        .with_scene_cut_guard(SceneCutGuardConfig::recommended().with_min_shot_len(2))
        .unwrap();
    let mut eng_lat_fresh =
        TemporalDetectEngine::new(latent_b, test_nms(), DEFAULT_IOU_FUSION_ALPHA).unwrap();

    eng_lat.reset(&scene_a_frame(128, 128, 0), 9).unwrap();
    eng_lat.detect_next(&scene_a_frame(128, 128, 1), None).unwrap();
    assert_eq!(eng_lat.scene_cut_count(), 0);

    let lat_b0 = scene_b_frame(128, 128, 0);
    let o_lat_cut = eng_lat.detect_next(&lat_b0, None).unwrap();
    let o_lat_fresh = eng_lat_fresh.reset(&lat_b0, 9).unwrap();
    assert!(!o_lat_cut.used_prior);
    assert_eq!(eng_lat.scene_cut_count(), 1);
    assert_eq!(eng_lat.last_scene_cut().unwrap().frame_index, 2);
    assert_detections_bit_identical(&o_lat_cut.detections, &o_lat_fresh.detections, "latent post-cut");
}

#[test]
fn gpu_planned_temporal_and_reflex_honor_scene_cut_guard() {
    let Some(dev) = gpu() else {
        return;
    };
    let _lock = gpu_plan_lock();

    let base = make_tiny_model(WorldActionConfig::Discrete { num_actions: 4 }, 2, 4, false, 83);
    let m_guard = clone_eval_on(&base, dev, DType::F32);
    let m_fresh = clone_eval_on(&base, dev, DType::F32);
    let m_reflex = clone_eval_on(&base, dev, DType::F32);
    let mut ac =
        OmniActorCritic::new(small_sota_ac_cfg(base.config(), 16, 1, 2, 17), &mut Rng::seed(89)).unwrap();
    ac.to_device(dev).unwrap();
    ac.eval();

    let cfg = SceneCutGuardConfig::recommended();
    let gpu_nms = NmsConfig { conf: 0.25, iou: 0.5, max_det: 32, ..NmsConfig::default() };

    // 1. GPU TemporalDetectEngine with ForwardPlans enabled.
    let mut eng = TemporalDetectEngine::new(m_guard, gpu_nms.clone(), DEFAULT_IOU_FUSION_ALPHA)
        .unwrap()
        .with_scene_cut_guard(cfg.clone())
        .unwrap();
    let mut eng_fresh =
        TemporalDetectEngine::new(m_fresh, gpu_nms.clone(), DEFAULT_IOU_FUSION_ALPHA).unwrap();
    eng.set_plans_enabled(true);
    eng_fresh.set_plans_enabled(true);

    eng.reset(&scene_a_frame(32, 32, 0), 17).unwrap();
    eng.detect_next(&scene_a_frame(32, 32, 1), None).unwrap();
    eng.detect_next(&scene_a_frame(32, 32, 2), None).unwrap();
    eng.detect_next(&scene_a_frame(32, 32, 3), None).unwrap();
    assert_eq!(eng.scene_cut_count(), 0);
    assert!(
        eng.plan_replays() >= 1,
        "expected GPU ForwardPlans replay before cut (refusal={:?})",
        eng.plan_refusal()
    );

    let b0 = scene_b_frame(32, 32, 0);
    let o_cut = eng.detect_next(&b0, None).unwrap();
    let o_fresh = eng_fresh.reset(&b0, 17).unwrap();
    assert!(!o_cut.used_prior);
    assert_eq!(eng.scene_cut_count(), 1);
    assert_eq!(eng.last_scene_cut().unwrap().frame_index, 4);
    assert_detections_bit_identical(&o_cut.detections, &o_fresh.detections, "gpu temporal post-cut");

    // Subsequent post-cut frames resume GPU plan replays and stay bit-identical.
    let replays_before = eng.plan_replays();
    let o_b1 = eng.detect_next(&scene_b_frame(32, 32, 1), None).unwrap();
    let o_fresh_b1 = eng_fresh.detect_next(&scene_b_frame(32, 32, 1), None).unwrap();
    assert!(o_b1.used_prior);
    assert!(eng.plan_replays() > replays_before, "expected GPU plan replay after cut");
    assert_detections_bit_identical(&o_b1.detections, &o_fresh_b1.detections, "gpu temporal b1");

    // 2. GPU OmniReflexRunner with ForwardPlans enabled + cached prior & memory.
    let mut rng = Rng::seed(97);
    let prior_cpu = make_future_pyramid(1, 32, 32, 0.3, &mut rng);
    let prior_gpu = folo_omni::FuturePyramid {
        f3: prior_cpu.f3.to_device(dev).unwrap(),
        f4: prior_cpu.f4.to_device(dev).unwrap(),
        f5: prior_cpu.f5.to_device(dev).unwrap(),
    };
    let mem_gpu = Tensor::full([1, 4, 4, 4], 0.4).to_device(dev).unwrap();

    let mut runner = OmniReflexRunner::new(gpu_nms.clone(), DEFAULT_IOU_FUSION_ALPHA)
        .unwrap()
        .with_scene_cut_guard(cfg)
        .unwrap();
    let mut runner_fresh = OmniReflexRunner::new(gpu_nms, DEFAULT_IOU_FUSION_ALPHA).unwrap();
    runner.set_plans_enabled(true);
    runner_fresh.set_plans_enabled(true);
    runner.set_world_prior(Some(prior_gpu), Some(mem_gpu));

    for step in 0..4u32 {
        let out = runner.step(&m_reflex, Some(&ac), &scene_a_frame(32, 32, step)).unwrap();
        assert!(out.used_prior);
    }
    assert!(
        runner.plan_replays() >= 1,
        "expected GPU reflex plan replay before cut (refusal={:?})",
        runner.plan_refusal()
    );
    let r_cut = runner.step(&m_reflex, Some(&ac), &b0).unwrap();
    let r_fresh = runner_fresh.step(&m_reflex, Some(&ac), &b0).unwrap();
    assert!(!r_cut.used_prior);
    assert_eq!(runner.scene_cut_count(), 1);
    assert_detections_bit_identical(&r_cut.detections, &r_fresh.detections, "gpu reflex post-cut");
    assert_eq!(r_cut.policy_scores, r_fresh.policy_scores);
}
