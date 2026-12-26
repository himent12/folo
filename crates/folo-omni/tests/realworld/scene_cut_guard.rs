//! Integration tests for the opt-in streaming scene-cut auto-reset guard
//! (`SceneCutGuardConfig`, `SceneCutEvent`, `StreamCutGuard`) wired into
//! `TemporalDetectEngine` and `OmniReflexRunner` across pixel, latent, CPU, and GPU paths.

use crate::common::*;
use folo_core::rng::Rng;
use folo_core::{DType, Tensor, no_grad};
use folo_data::Image;
use folo_data::world::Action;
use folo_nn::Module;
use folo_vision::model::v2::DEFAULT_IOU_FUSION_ALPHA;
use folo_vision::nms::NmsConfig;
use folo_world::WorldActionConfig;

use folo_omni::{OmniReflexRunner, SceneCutGuardConfig, StreamCutGuard};

fn scene_a_frame(w: u32, h: u32, step: u32) -> Image {
    let mut img = Image::new(w, h, [14, 24, 52]);
    let bx = ((step * 2) % w.saturating_sub(8).max(1)) as i64;
    img.fill_rect(bx, 6, bx + 8, 14, [30, 80, 140]);
    img
}

fn scene_b_frame(w: u32, h: u32, step: u32) -> Image {
    let mut img = Image::new(w, h, [238, 210, 168]);
    let bx = (w.saturating_sub(10) as i64 - (step as i64) * 2).max(0);
    img.fill_rect(bx, (h as i64 / 2).saturating_sub(4), bx + 8, (h as i64 / 2) + 4, [250, 95, 45]);
    img
}

fn scene_c_frame(w: u32, h: u32) -> Image {
    let mut img = Image::new(w, h, [235, 245, 235]);
    img.fill_rect(4, 4, (w as i64) - 4, (h as i64) - 4, [225, 250, 230]);
    img
}

#[test]
fn config_validation_rejects_invalid_and_engine_setters_are_transactional() {
    let rec = SceneCutGuardConfig::recommended();
    let bad_cfgs = [
        rec.clone().with_l1_threshold(f32::NAN),
        rec.clone().with_l1_threshold(f32::INFINITY),
        rec.clone().with_l1_threshold(0.0),
        rec.clone().with_l1_threshold(-0.2),
        rec.clone().with_l1_threshold(1.1),
        rec.clone().with_hist_threshold(f32::NAN),
        rec.clone().with_hist_threshold(f32::NEG_INFINITY),
        rec.clone().with_hist_threshold(0.0),
        rec.clone().with_hist_threshold(1.2),
        rec.clone().with_adaptive_ratio(0.5),
        rec.clone().with_adaptive_ratio(f32::NAN),
        rec.clone().with_adaptive_ratio(f32::INFINITY),
        rec.clone().with_min_shot_len(0),
    ];

    let model = make_tiny_model(WorldActionConfig::Discrete { num_actions: 4 }, 2, 8, false, 11);
    let mut engine =
        td_eng(model, &permissive_nms(), DEFAULT_IOU_FUSION_ALPHA).with_scene_cut_guard(rec.clone()).unwrap();
    let mut runner = OmniReflexRunner::new(permissive_nms(), DEFAULT_IOU_FUSION_ALPHA)
        .unwrap()
        .with_scene_cut_guard(rec.clone())
        .unwrap();

    for bad in &bad_cfgs {
        assert!(bad.validate().is_err());
        assert!(engine.set_scene_cut_guard(bad.clone()).is_err() && engine.scene_cut_guard_config() == &rec);
        assert!(runner.set_scene_cut_guard(bad.clone()).is_err() && runner.scene_cut_guard_config() == &rec);
    }
}

#[test]
fn temporal_detect_disabled_default_and_enabled_cut_matches_fresh_reset() {
    let model = make_tiny_model(WorldActionConfig::Discrete { num_actions: 4 }, 2, 8, false, 23);
    let nms = permissive_nms();
    let mut eng_default = td_eng(model.clone_weights().unwrap(), &nms, DEFAULT_IOU_FUSION_ALPHA);
    let mut eng_disabled = td_eng(model.clone_weights().unwrap(), &nms, DEFAULT_IOU_FUSION_ALPHA)
        .with_scene_cut_guard(SceneCutGuardConfig::default())
        .unwrap();
    let mut eng_guarded = td_eng(model.clone_weights().unwrap(), &nms, DEFAULT_IOU_FUSION_ALPHA)
        .with_scene_cut_guard(SceneCutGuardConfig::recommended())
        .unwrap();
    let mut eng_fresh = td_eng(model, &nms, DEFAULT_IOU_FUSION_ALPHA);
    assert!(!eng_default.scene_cut_guard_config().enabled && eng_guarded.scene_cut_guard_config().enabled);

    let f0 = scene_a_frame(32, 32, 0);
    let (o_def0, o_dis0, o_grd0) = (
        eng_default.reset(&f0, 77).unwrap(),
        eng_disabled.reset(&f0, 77).unwrap(),
        eng_guarded.reset(&f0, 77).unwrap(),
    );
    assert_detections_bits_eq(&o_def0.detections, &o_dis0.detections, "frame0 disabled");
    assert_detections_bits_eq(&o_def0.detections, &o_grd0.detections, "frame0 guarded");
    assert!(eng_guarded.scene_cut_count() == 0 && eng_guarded.last_scene_cut().is_none());

    for step in 1..4u32 {
        let (f, a) = (scene_a_frame(32, 32, step), Action::Discrete(step % 4));
        let (od, ox, og) = (
            eng_default.detect_next(&f, Some(&a)).unwrap(),
            eng_disabled.detect_next(&f, Some(&a)).unwrap(),
            eng_guarded.detect_next(&f, Some(&a)).unwrap(),
        );
        assert!(
            og.used_prior && eng_guarded.scene_cut_count() == 0 && eng_guarded.last_scene_cut().is_none()
        );
        assert_detections_bits_eq(&od.detections, &ox.detections, "smooth disabled");
        assert_detections_bits_eq(&od.detections, &og.detections, "smooth guarded");
    }

    let cut_frame = scene_b_frame(32, 32, 0);
    let od_cut = eng_default.detect_next(&cut_frame, Some(&Action::Discrete(1))).unwrap();
    let ox_cut = eng_disabled.detect_next(&cut_frame, Some(&Action::Discrete(1))).unwrap();
    let og_cut = eng_guarded.detect_next(&cut_frame, Some(&Action::Discrete(1))).unwrap();
    let of_cut = eng_fresh.reset(&cut_frame, 77).unwrap();

    assert_detections_bits_eq(&od_cut.detections, &ox_cut.detections, "cut disabled vs default");
    assert!(
        eng_disabled.scene_cut_count() == 0 && eng_disabled.last_scene_cut().is_none() && od_cut.used_prior
    );

    assert!(!og_cut.used_prior && og_cut.frame_index == 4 && eng_guarded.scene_cut_count() == 1);
    let ev = eng_guarded.last_scene_cut().unwrap();
    assert!(ev.frame_index == 4 && !ev.resolution_changed && ev.l1_delta >= 0.35 && ev.hist_delta >= 0.45);
    assert_detections_bits_eq(&og_cut.detections, &of_cut.detections, "post-cut vs fresh");
    assert_detections_bits_eq(&og_cut.anticipated_detections, &of_cut.anticipated_detections, "post-cut ant");
    assert_bits_eq(&eng_guarded.rollout_state().context, &eng_fresh.rollout_state().context, "ctx");
    assert_bits_eq(eng_guarded.latest_memory().unwrap(), eng_fresh.latest_memory().unwrap(), "memory");
    assert_bits_eq(eng_guarded.latest_prev_n3().unwrap(), eng_fresh.latest_prev_n3().unwrap(), "prev_n3");
    assert_eq!((og_cut.reward, og_cut.done_prob), (of_cut.reward, of_cut.done_prob));
    let (ant_g, ant_f) = (
        eng_guarded.anticipate(&[Action::Discrete(2)]).unwrap(),
        eng_fresh.anticipate(&[Action::Discrete(2)]).unwrap(),
    );
    assert_eq!(ant_g.len(), ant_f.len());
    assert_detections_bits_eq(&ant_g[0].detections, &ant_f[0].detections, "post-cut anticipate");

    let b1 = scene_b_frame(32, 32, 1);
    let (og_next, of_next) =
        (eng_guarded.detect_next(&b1, None).unwrap(), eng_fresh.detect_next(&b1, None).unwrap());
    assert!(
        og_next.used_prior
            && og_next.frame_index == 5
            && eng_guarded.last_scene_cut().is_none()
            && eng_guarded.scene_cut_count() == 1
    );
    assert_detections_bits_eq(&og_next.detections, &of_next.detections, "shot2 frame1");

    assert_eq!(eng_guarded.reset(&f0, 77).unwrap().frame_index, 0);
    assert!(eng_guarded.scene_cut_count() == 0 && eng_guarded.last_scene_cut().is_none());
}

#[test]
fn cooldown_prevents_double_reset_on_single_frame_flash_and_back_to_back_cuts() {
    let cfg = SceneCutGuardConfig::recommended().with_min_shot_len(4);
    let (a, flash, b, c) = (
        scene_a_frame(32, 32, 0),
        Image::new(32, 32, [255, 255, 255]),
        scene_b_frame(32, 32, 0),
        scene_c_frame(32, 32),
    );

    let mut guard = StreamCutGuard::new(cfg.clone()).unwrap();
    for _ in 0..4 {
        assert!(guard.observe(&a).unwrap().is_none());
    }
    assert_eq!(guard.observe(&flash).unwrap().unwrap().frame_index, 4);
    assert_eq!(guard.cut_count(), 1);
    for f in [&a, &b, &c] {
        assert!(guard.observe(f).unwrap().is_none());
    }
    assert!(guard.cut_count() == 1 && guard.last_cut().is_none());
    assert_eq!(guard.observe(&a).unwrap().unwrap().frame_index, 8);
    assert_eq!(guard.cut_count(), 2);

    let mut flash_guard = StreamCutGuard::new(cfg.clone()).unwrap();
    for _ in 0..4 {
        assert!(flash_guard.observe(&a).unwrap().is_none());
    }
    assert!(flash_guard.observe(&flash).unwrap().is_some());
    for _ in 0..3 {
        assert!(flash_guard.observe(&a).unwrap().is_none());
    }
    assert_eq!(flash_guard.cut_count(), 1);
    assert_eq!(flash_guard.observe(&b).unwrap().unwrap().frame_index, 8);
    assert_eq!(flash_guard.cut_count(), 2);

    let model = make_tiny_model(WorldActionConfig::Discrete { num_actions: 4 }, 2, 4, false, 31);
    let mut engine =
        td_eng(model, &permissive_nms(), DEFAULT_IOU_FUSION_ALPHA).with_scene_cut_guard(cfg).unwrap();
    engine.reset(&a, 1).unwrap();
    for _ in 1..4 {
        engine.detect_next(&a, None).unwrap();
    }
    assert!(!engine.detect_next(&flash, None).unwrap().used_prior && engine.scene_cut_count() == 1);
    assert!(
        engine.detect_next(&a, None).unwrap().used_prior
            && engine.scene_cut_count() == 1
            && engine.last_scene_cut().is_none()
    );
}

#[test]
fn resolution_change_handling_and_transactional_error_safety() {
    let (f48, f64) = (scene_a_frame(48, 32, 0), scene_a_frame(64, 32, 0));
    let mut g_on = StreamCutGuard::new(SceneCutGuardConfig::recommended()).unwrap();
    assert!(g_on.observe(&f48).unwrap().is_none());
    let ev = g_on.observe(&f64).unwrap().unwrap();
    assert!(ev.frame_index == 1 && ev.resolution_changed && ev.l1_delta == 1.0 && g_on.cut_count() == 1);

    let mut g_off =
        StreamCutGuard::new(SceneCutGuardConfig::recommended().with_reset_on_resolution_change(false))
            .unwrap();
    assert!(g_off.observe(&f48).unwrap().is_none() && g_off.observe(&f64).unwrap().is_none());
    assert!(g_off.cut_count() == 0 && g_off.last_cut().is_none());

    let mut rng = Rng::seed(41);
    let m32 = make_tiny_model(WorldActionConfig::Discrete { num_actions: 4 }, 2, 4, false, 42);
    let m64 = perturbed_model(
        tiny_disc_cfg([64, 32], 3, 2, 4).with_memory_channels(4).with_predictive_fusion(true),
        &mut rng,
    );
    m64.eval();
    let prior32 = make_future_pyramid(1, 32, 32, 0.25, &mut rng);
    let mem32 = Tensor::full([1, 4, 4, 4], 0.5);
    let (img32, img64) = (scene_a_frame(32, 32, 0), scene_a_frame(64, 32, 0));

    let mut runner_on = OmniReflexRunner::new(permissive_nms(), DEFAULT_IOU_FUSION_ALPHA)
        .unwrap()
        .with_scene_cut_guard(SceneCutGuardConfig::recommended())
        .unwrap();
    runner_on.set_world_prior(Some(prior32.clone()), Some(mem32.clone()));
    assert!(runner_on.step(&m32, None, &img32).unwrap().used_prior && runner_on.scene_cut_count() == 0);
    let r1 = runner_on.step(&m64, None, &img64).unwrap();
    let rev = runner_on.last_scene_cut().unwrap();
    assert!(
        !r1.used_prior && rev.resolution_changed && rev.frame_index == 1 && runner_on.scene_cut_count() == 1
    );
    let mut runner_fresh = OmniReflexRunner::new(permissive_nms(), DEFAULT_IOU_FUSION_ALPHA).unwrap();
    assert_detections_bits_eq(
        &r1.detections,
        &runner_fresh.step(&m64, None, &img64).unwrap().detections,
        "res-change reflex",
    );

    let mut runner_off = OmniReflexRunner::new(permissive_nms(), DEFAULT_IOU_FUSION_ALPHA)
        .unwrap()
        .with_scene_cut_guard(SceneCutGuardConfig::recommended().with_reset_on_resolution_change(false))
        .unwrap();
    runner_off.set_world_prior(Some(prior32), Some(mem32));
    runner_off.step(&m32, None, &img32).unwrap();
    assert!(
        runner_off.step(&m64, None, &img64).is_err()
            && runner_off.scene_cut_count() == 0
            && runner_off.last_scene_cut().is_none()
    );
    assert!(runner_off.step(&m32, None, &scene_a_frame(32, 32, 1)).is_ok());

    let mut eng = td_eng(m32, &permissive_nms(), DEFAULT_IOU_FUSION_ALPHA)
        .with_scene_cut_guard(SceneCutGuardConfig::recommended().with_min_shot_len(1))
        .unwrap();
    eng.reset(&img32, 5).unwrap();
    let snap_ctx = eng.rollout_state().context.clone();
    assert!(eng.detect_next(&img64, None).is_err());
    assert!(eng.detect_next(&scene_b_frame(32, 32, 0), Some(&Action::Discrete(99))).is_err());
    assert!(eng.detect_next(&Image { width: 32, height: 32, data: vec![0u8; 16] }, None).is_err());
    assert!(eng.scene_cut_count() == 0 && eng.last_scene_cut().is_none());
    assert_bits_eq(&eng.rollout_state().context, &snap_ctx, "transactional context");
    assert_eq!(eng.detect_next(&scene_b_frame(32, 32, 0), None).unwrap().frame_index, 1);
    assert_eq!(eng.scene_cut_count(), 1);
}

#[test]
fn reflex_runner_cut_guard_with_actor_critic_and_latent_model() {
    let model = make_tiny_model(WorldActionConfig::Discrete { num_actions: 4 }, 2, 4, false, 53);
    let ac = new_ac(small_sota_ac_cfg(model.config(), 16, 1, 2, 17), 59);
    let mut rng = Rng::seed(61);
    let prior = make_future_pyramid(1, 32, 32, 0.3, &mut rng);
    let mem = Tensor::full([1, 4, 4, 4], 0.4);

    let mut runner = OmniReflexRunner::new(permissive_nms(), DEFAULT_IOU_FUSION_ALPHA)
        .unwrap()
        .with_scene_cut_guard(SceneCutGuardConfig::recommended())
        .unwrap();
    let mut fresh = OmniReflexRunner::new(permissive_nms(), DEFAULT_IOU_FUSION_ALPHA).unwrap();
    runner.set_world_prior(Some(prior), Some(mem));
    for step in 0..4u32 {
        assert!(
            runner.step(&model, Some(&ac), &scene_a_frame(32, 32, step)).unwrap().used_prior
                && runner.scene_cut_count() == 0
        );
    }

    let (b0, b1) = (scene_b_frame(32, 32, 0), scene_b_frame(32, 32, 1));
    let (out_cut, out_fresh) =
        (runner.step(&model, Some(&ac), &b0).unwrap(), fresh.step(&model, Some(&ac), &b0).unwrap());
    assert!(
        !out_cut.used_prior
            && out_cut.frame_index == 4
            && runner.scene_cut_count() == 1
            && runner.last_scene_cut().unwrap().frame_index == 4
    );
    assert_detections_bits_eq(&out_cut.detections, &out_fresh.detections, "reflex cut dets");
    assert_eq!(
        (out_cut.policy_scores, out_cut.state_value),
        (out_fresh.policy_scores, out_fresh.state_value)
    );

    let (out_b1, out_fb1) =
        (runner.step(&model, Some(&ac), &b1).unwrap(), fresh.step(&model, Some(&ac), &b1).unwrap());
    assert!(!out_b1.used_prior && runner.last_scene_cut().is_none() && runner.scene_cut_count() == 1);
    assert_detections_bits_eq(&out_b1.detections, &out_fb1.detections, "reflex b1 dets");
    assert_eq!(out_b1.policy_scores, out_fb1.policy_scores);

    runner.reset();
    assert!(runner.scene_cut_count() == 0 && runner.last_scene_cut().is_none());

    // Dual-rate System-2 -> System-1 handoff via `observe_external_frame`.
    let mut rng_h = Rng::seed(67);
    let mut dual = OmniReflexRunner::new(permissive_nms(), DEFAULT_IOU_FUSION_ALPHA)
        .unwrap()
        .with_scene_cut_guard(SceneCutGuardConfig::recommended())
        .unwrap();
    dual.set_world_prior(
        Some(make_future_pyramid(1, 32, 32, 0.2, &mut rng_h)),
        Some(Tensor::full([1, 4, 4, 4], 0.25)),
    );
    for step in 0..4u32 {
        assert!(dual.step(&model, Some(&ac), &scene_a_frame(32, 32, step)).unwrap().used_prior);
    }
    assert_eq!(dual.observe_external_frame(&b0).unwrap().unwrap().frame_index, 4);
    assert_eq!(dual.scene_cut_count(), 1);
    dual.set_world_prior(
        Some(make_future_pyramid(1, 32, 32, 0.7, &mut rng_h)),
        Some(Tensor::full([1, 4, 4, 4], 0.75)),
    );
    dual.seed_prev_n3_from_frame(&model, &b0).unwrap();
    assert!(
        dual.step(&model, Some(&ac), &b1).unwrap().used_prior
            && dual.scene_cut_count() == 1
            && dual.last_scene_cut().is_none()
    );

    // Transactional rollback on confirmed cut forward failure.
    let stoch_cfg = folo_world::SampleConfig { deterministic_init: false, ..Default::default() };
    let mk_eng = || {
        let mut e = td_eng(
            make_tiny_model(WorldActionConfig::Discrete { num_actions: 4 }, 2, 4, false, 73),
            &permissive_nms(),
            DEFAULT_IOU_FUSION_ALPHA,
        )
        .with_scene_cut_guard(SceneCutGuardConfig::recommended().with_min_shot_len(1))
        .unwrap();
        e.set_sample_config(stoch_cfg).unwrap();
        e.reset(&scene_a_frame(32, 32, 0), 123).unwrap();
        e
    };
    let (mut eng_fail, mut eng_clean) = (mk_eng(), mk_eng());
    let saved_bias: Vec<(String, Vec<f32>, Vec<usize>)> = {
        let _ng = no_grad();
        eng_fail
            .model()
            .named_parameters()
            .into_iter()
            .filter(|(n, _)| n.contains("reward_done") && n.ends_with(".bias"))
            .map(|(n, p)| {
                let (copy, dims) = (p.to_vec::<f32>().unwrap(), p.dims().to_vec());
                p.copy_from(&Tensor::full(p.dims(), f32::NAN)).unwrap();
                (n, copy, dims)
            })
            .collect()
    };
    assert!(!saved_bias.is_empty());
    assert!(eng_fail.detect_next(&b0, None).is_err());
    assert!(
        eng_fail.scene_cut_count() == 0
            && eng_fail.last_scene_cut().is_none()
            && eng_fail.rollout_state().step == 0
    );

    {
        let _ng = no_grad();
        for (name, orig, dims) in saved_bias {
            find_param(eng_fail.model(), &name)
                .copy_from(&Tensor::from_slice(&orig, dims.as_slice()).unwrap())
                .unwrap();
        }
    }
    let (retry_out, clean_out) =
        (eng_fail.detect_next(&b0, None).unwrap(), eng_clean.detect_next(&b0, None).unwrap());
    assert_eq!((retry_out.frame_index, eng_fail.scene_cut_count()), (clean_out.frame_index, 1));
    assert_detections_bits_eq(&retry_out.detections, &clean_out.detections, "retry cut dets");
    assert_detections_bits_eq(
        &retry_out.anticipated_detections,
        &clean_out.anticipated_detections,
        "retry cut ant",
    );
    assert_bits_eq(&eng_fail.rollout_state().context, &eng_clean.rollout_state().context, "retry ctx");
    assert_bits_eq(eng_fail.latest_memory().unwrap(), eng_clean.latest_memory().unwrap(), "retry mem");

    // LatentOmniModel through TemporalDetectEngine.
    let mut eng_lat = td_eng(make_tiny_latent_model(71), &permissive_nms(), DEFAULT_IOU_FUSION_ALPHA)
        .with_scene_cut_guard(SceneCutGuardConfig::recommended().with_min_shot_len(2))
        .unwrap();
    let mut eng_lat_fresh = td_eng(make_tiny_latent_model(71), &permissive_nms(), DEFAULT_IOU_FUSION_ALPHA);
    eng_lat.reset(&scene_a_frame(128, 128, 0), 9).unwrap();
    eng_lat.detect_next(&scene_a_frame(128, 128, 1), None).unwrap();
    assert_eq!(eng_lat.scene_cut_count(), 0);
    let lat_b0 = scene_b_frame(128, 128, 0);
    let (o_lat_cut, o_lat_fresh) =
        (eng_lat.detect_next(&lat_b0, None).unwrap(), eng_lat_fresh.reset(&lat_b0, 9).unwrap());
    assert!(
        !o_lat_cut.used_prior
            && eng_lat.scene_cut_count() == 1
            && eng_lat.last_scene_cut().unwrap().frame_index == 2
    );
    assert_detections_bits_eq(&o_lat_cut.detections, &o_lat_fresh.detections, "latent post-cut");
}

#[test]
fn gpu_planned_temporal_and_reflex_honor_scene_cut_guard() {
    let Some(dev) = gpu() else { return };
    let _lock = gpu_plan_lock();

    let base = make_tiny_model(WorldActionConfig::Discrete { num_actions: 4 }, 2, 4, false, 83);
    let mut ac = new_ac(small_sota_ac_cfg(base.config(), 16, 1, 2, 17), 89);
    ac.to_device(dev).unwrap();
    ac.eval();

    let cfg = SceneCutGuardConfig::recommended();
    let gpu_nms = NmsConfig { conf: 0.25, iou: 0.5, max_det: 32, ..NmsConfig::default() };

    let mut eng = td_eng(clone_eval_on(&base, dev, DType::F32), &gpu_nms, DEFAULT_IOU_FUSION_ALPHA)
        .with_scene_cut_guard(cfg.clone())
        .unwrap();
    let mut eng_fresh = td_eng(clone_eval_on(&base, dev, DType::F32), &gpu_nms, DEFAULT_IOU_FUSION_ALPHA);
    eng.set_plans_enabled(true);
    eng_fresh.set_plans_enabled(true);

    eng.reset(&scene_a_frame(32, 32, 0), 17).unwrap();
    for s in 1..4u32 {
        eng.detect_next(&scene_a_frame(32, 32, s), None).unwrap();
    }
    assert!(eng.scene_cut_count() == 0 && eng.plan_replays() >= 1);

    let b0 = scene_b_frame(32, 32, 0);
    let (o_cut, o_fresh) = (eng.detect_next(&b0, None).unwrap(), eng_fresh.reset(&b0, 17).unwrap());
    assert!(
        !o_cut.used_prior && eng.scene_cut_count() == 1 && eng.last_scene_cut().unwrap().frame_index == 4
    );
    assert_detections_bits_eq(&o_cut.detections, &o_fresh.detections, "gpu temporal post-cut");

    let replays_before = eng.plan_replays();
    let (o_b1, o_fb1) = (
        eng.detect_next(&scene_b_frame(32, 32, 1), None).unwrap(),
        eng_fresh.detect_next(&scene_b_frame(32, 32, 1), None).unwrap(),
    );
    assert!(o_b1.used_prior && eng.plan_replays() > replays_before);
    assert_detections_bits_eq(&o_b1.detections, &o_fb1.detections, "gpu temporal b1");

    let m_reflex = clone_eval_on(&base, dev, DType::F32);
    let prior_gpu = fp_to_device(&make_future_pyramid(1, 32, 32, 0.3, &mut Rng::seed(97)), dev, DType::F32);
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
        assert!(runner.step(&m_reflex, Some(&ac), &scene_a_frame(32, 32, step)).unwrap().used_prior);
    }
    assert!(runner.plan_replays() >= 1);
    let (r_cut, r_fresh) = (
        runner.step(&m_reflex, Some(&ac), &b0).unwrap(),
        runner_fresh.step(&m_reflex, Some(&ac), &b0).unwrap(),
    );
    assert!(!r_cut.used_prior && runner.scene_cut_count() == 1);
    assert_detections_bits_eq(&r_cut.detections, &r_fresh.detections, "gpu reflex post-cut");
    assert_eq!(r_cut.policy_scores, r_fresh.policy_scores);
}
