//! Integration tests for the opt-in streaming scene-cut auto-reset guard
//! (`SceneCutGuardConfig`, `SceneCutEvent`, `StreamCutGuard`) wired into
//! `TemporalDetectEngine` and `OmniReflexRunner` across pixel, latent, CPU, and GPU paths.

use crate::common::{prelude::*, *};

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

fn mk_td<M: OmniModel>(m: M, nms: &NmsConfig, guard: Option<SceneCutGuardConfig>) -> TemporalDetectEngine<M> {
    let e = td_eng(m, nms, DEFAULT_IOU_FUSION_ALPHA);
    if let Some(g) = guard { e.with_scene_cut_guard(g).unwrap() } else { e }
}

fn mk_reflex(nms: NmsConfig, guard: Option<SceneCutGuardConfig>) -> OmniReflexRunner {
    let r = OmniReflexRunner::new(nms, DEFAULT_IOU_FUSION_ALPHA).unwrap();
    if let Some(g) = guard { r.with_scene_cut_guard(g).unwrap() } else { r }
}

fn set_prior32(r: &mut OmniReflexRunner, p_std: f32, m_val: f32, rng: &mut Rng) {
    r.set_world_prior(
        Some(make_future_pyramid(1, 32, 32, p_std, rng)),
        Some(Tensor::full([1, 4, 4, 4], m_val)),
    );
}

#[test]
fn config_validation_rejects_invalid_and_engine_setters_are_transactional() {
    let rec = SceneCutGuardConfig::recommended();
    let mut engine =
        mk_td(make_tiny_model(disc_act(4), 2, 8, false, 11), &permissive_nms(), Some(rec.clone()));
    let mut runner = mk_reflex(permissive_nms(), Some(rec.clone()));
    let mut check_bad = |bad: SceneCutGuardConfig| {
        assert!(bad.validate().is_err());
        assert!(engine.set_scene_cut_guard(bad.clone()).is_err() && engine.scene_cut_guard_config() == &rec);
        assert!(runner.set_scene_cut_guard(bad).is_err() && runner.scene_cut_guard_config() == &rec);
    };
    type SetF32 = fn(SceneCutGuardConfig, f32) -> SceneCutGuardConfig;
    for (set, vals) in [
        (SceneCutGuardConfig::with_l1_threshold as SetF32, &[f32::NAN, f32::INFINITY, 0.0, -0.2, 1.1][..]),
        (SceneCutGuardConfig::with_hist_threshold as SetF32, &[f32::NAN, f32::NEG_INFINITY, 0.0, 1.2]),
        (SceneCutGuardConfig::with_adaptive_ratio as SetF32, &[0.5, f32::NAN, f32::INFINITY]),
    ] {
        vals.iter().for_each(|&v| check_bad(set(rec.clone(), v)));
    }
    check_bad(rec.clone().with_min_shot_len(0));
}

#[test]
fn temporal_detect_disabled_default_and_enabled_cut_matches_fresh_reset() {
    let model = make_tiny_model(disc_act(4), 2, 8, false, 23);
    let nms = permissive_nms();
    let mut eng_def = mk_td(model.clone_weights().unwrap(), &nms, None);
    let mut eng_dis = mk_td(model.clone_weights().unwrap(), &nms, Some(SceneCutGuardConfig::default()));
    let mut eng_grd = mk_td(model.clone_weights().unwrap(), &nms, Some(SceneCutGuardConfig::recommended()));
    let mut eng_fresh = mk_td(model, &nms, None);
    assert!(!eng_def.scene_cut_guard_config().enabled && eng_grd.scene_cut_guard_config().enabled);

    let f0 = scene_a_frame(32, 32, 0);
    let (o_def0, o_dis0, o_grd0) =
        (eng_def.reset(&f0, 77).unwrap(), eng_dis.reset(&f0, 77).unwrap(), eng_grd.reset(&f0, 77).unwrap());
    assert_detections_bits_eq(&o_def0.detections, &o_dis0.detections, "f0 dis");
    assert_detections_bits_eq(&o_def0.detections, &o_grd0.detections, "f0 grd");
    assert!(eng_grd.scene_cut_count() == 0 && eng_grd.last_scene_cut().is_none());

    for step in 1..4u32 {
        let (f, a) = (scene_a_frame(32, 32, step), Action::Discrete(step % 4));
        let (od, ox, og) = (
            eng_def.detect_next(&f, Some(&a)).unwrap(),
            eng_dis.detect_next(&f, Some(&a)).unwrap(),
            eng_grd.detect_next(&f, Some(&a)).unwrap(),
        );
        assert!(og.used_prior && eng_grd.scene_cut_count() == 0 && eng_grd.last_scene_cut().is_none());
        assert_detections_bits_eq(&od.detections, &ox.detections, "smooth dis");
        assert_detections_bits_eq(&od.detections, &og.detections, "smooth grd");
    }

    let (b0, a1) = (scene_b_frame(32, 32, 0), Action::Discrete(1));
    let (od_c, ox_c, og_c, of_c) = (
        eng_def.detect_next(&b0, Some(&a1)).unwrap(),
        eng_dis.detect_next(&b0, Some(&a1)).unwrap(),
        eng_grd.detect_next(&b0, Some(&a1)).unwrap(),
        eng_fresh.reset(&b0, 77).unwrap(),
    );
    assert_detections_bits_eq(&od_c.detections, &ox_c.detections, "cut dis");
    assert!(eng_dis.scene_cut_count() == 0 && eng_dis.last_scene_cut().is_none() && od_c.used_prior);

    let ev = eng_grd.last_scene_cut().unwrap();
    assert!(!og_c.used_prior && og_c.frame_index == 4 && eng_grd.scene_cut_count() == 1);
    assert!(ev.frame_index == 4 && !ev.resolution_changed && ev.l1_delta >= 0.35 && ev.hist_delta >= 0.45);
    assert_detections_bits_eq(&og_c.detections, &of_c.detections, "post-cut");
    assert_detections_bits_eq(&og_c.anticipated_detections, &of_c.anticipated_detections, "post-cut ant");
    assert_pairs_bits_eq(&[
        (&eng_grd.rollout_state().context, &eng_fresh.rollout_state().context, "ctx"),
        (eng_grd.latest_memory().unwrap(), eng_fresh.latest_memory().unwrap(), "mem"),
        (eng_grd.latest_prev_n3().unwrap(), eng_fresh.latest_prev_n3().unwrap(), "prev_n3"),
    ]);
    assert_eq!((og_c.reward, og_c.done_prob), (of_c.reward, of_c.done_prob));
    let (ag, af) = (
        eng_grd.anticipate(&[Action::Discrete(2)]).unwrap(),
        eng_fresh.anticipate(&[Action::Discrete(2)]).unwrap(),
    );
    assert_eq!(ag.len(), af.len());
    assert_detections_bits_eq(&ag[0].detections, &af[0].detections, "post-cut anticipate");

    let b1 = scene_b_frame(32, 32, 1);
    let (og_n, of_n) = (eng_grd.detect_next(&b1, None).unwrap(), eng_fresh.detect_next(&b1, None).unwrap());
    assert!(
        og_n.used_prior
            && og_n.frame_index == 5
            && eng_grd.last_scene_cut().is_none()
            && eng_grd.scene_cut_count() == 1
    );
    assert_detections_bits_eq(&og_n.detections, &of_n.detections, "shot2 frame1");

    assert_eq!(eng_grd.reset(&f0, 77).unwrap().frame_index, 0);
    assert!(eng_grd.scene_cut_count() == 0 && eng_grd.last_scene_cut().is_none());
}

#[test]
fn cooldown_prevents_double_reset_on_single_frame_flash_and_back_to_back_cuts() {
    let cfg = SceneCutGuardConfig::recommended().with_min_shot_len(4);
    let (a, flash, b, c) = (
        scene_a_frame(32, 32, 0),
        Image::new(32, 32, [255; 3]),
        scene_b_frame(32, 32, 0),
        scene_c_frame(32, 32),
    );
    for (mid, final_f) in [([&a, &b, &c], &a), ([&a, &a, &a], &b)] {
        let mut g = StreamCutGuard::new(cfg.clone()).unwrap();
        for f in [&a, &a, &a, &a] {
            assert!(g.observe(f).unwrap().is_none());
        }
        assert_eq!((g.observe(&flash).unwrap().unwrap().frame_index, g.cut_count()), (4, 1));
        for f in mid {
            assert!(g.observe(f).unwrap().is_none());
        }
        assert!(g.cut_count() == 1 && g.last_cut().is_none());
        assert_eq!((g.observe(final_f).unwrap().unwrap().frame_index, g.cut_count()), (8, 2));
    }

    let mut eng = mk_td(make_tiny_model(disc_act(4), 2, 4, false, 31), &permissive_nms(), Some(cfg));
    eng.reset(&a, 1).unwrap();
    for _ in 1..4 {
        eng.detect_next(&a, None).unwrap();
    }
    assert!(!eng.detect_next(&flash, None).unwrap().used_prior && eng.scene_cut_count() == 1);
    assert!(
        eng.detect_next(&a, None).unwrap().used_prior
            && eng.scene_cut_count() == 1
            && eng.last_scene_cut().is_none()
    );
}

#[test]
fn resolution_change_handling_and_transactional_error_safety() {
    let (f48, f64) = (scene_a_frame(48, 32, 0), scene_a_frame(64, 32, 0));
    let mut g_on = StreamCutGuard::new(SceneCutGuardConfig::recommended()).unwrap();
    assert!(g_on.observe(&f48).unwrap().is_none());
    let ev = g_on.observe(&f64).unwrap().unwrap();
    assert!(ev.frame_index == 1 && ev.resolution_changed && ev.l1_delta == 1.0 && g_on.cut_count() == 1);

    let no_res = SceneCutGuardConfig::recommended().with_reset_on_resolution_change(false);
    let mut g_off = StreamCutGuard::new(no_res.clone()).unwrap();
    assert!(g_off.observe(&f48).unwrap().is_none() && g_off.observe(&f64).unwrap().is_none());
    assert!(g_off.cut_count() == 0 && g_off.last_cut().is_none());

    let mut rng = Rng::seed(41);
    let m32 = make_tiny_model(disc_act(4), 2, 4, false, 42);
    let m64 = perturbed_model(
        tiny_disc_cfg([64, 32], 3, 2, 4).with_memory_channels(4).with_predictive_fusion(true),
        &mut rng,
    );
    m64.eval();
    let (img32, img64) = (scene_a_frame(32, 32, 0), scene_a_frame(64, 32, 0));

    let mut r_on = mk_reflex(permissive_nms(), Some(SceneCutGuardConfig::recommended()));
    set_prior32(&mut r_on, 0.25, 0.5, &mut rng);
    assert!(r_on.step(&m32, None, &img32).unwrap().used_prior && r_on.scene_cut_count() == 0);
    let r1 = r_on.step(&m64, None, &img64).unwrap();
    let rev = r_on.last_scene_cut().unwrap();
    assert!(!r1.used_prior && rev.resolution_changed && rev.frame_index == 1 && r_on.scene_cut_count() == 1);
    let mut r_fresh = mk_reflex(permissive_nms(), None);
    assert_detections_bits_eq(
        &r1.detections,
        &r_fresh.step(&m64, None, &img64).unwrap().detections,
        "res-change",
    );

    let mut r_off = mk_reflex(permissive_nms(), Some(no_res));
    set_prior32(&mut r_off, 0.25, 0.5, &mut rng);
    r_off.step(&m32, None, &img32).unwrap();
    assert!(
        r_off.step(&m64, None, &img64).is_err()
            && r_off.scene_cut_count() == 0
            && r_off.last_scene_cut().is_none()
    );
    assert!(r_off.step(&m32, None, &scene_a_frame(32, 32, 1)).is_ok());

    let mut eng =
        mk_td(m32, &permissive_nms(), Some(SceneCutGuardConfig::recommended().with_min_shot_len(1)));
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
    let model = make_tiny_model(disc_act(4), 2, 4, false, 53);
    let ac = new_ac(small_sota_ac_cfg(model.config(), 16, 1, 2, 17), 59);
    let mut rng = Rng::seed(61);
    let (mut runner, mut fresh) = (
        mk_reflex(permissive_nms(), Some(SceneCutGuardConfig::recommended())),
        mk_reflex(permissive_nms(), None),
    );
    set_prior32(&mut runner, 0.3, 0.4, &mut rng);
    for step in 0..4u32 {
        assert!(
            runner.step(&model, Some(&ac), &scene_a_frame(32, 32, step)).unwrap().used_prior
                && runner.scene_cut_count() == 0
        );
    }

    let (b0, b1) = (scene_b_frame(32, 32, 0), scene_b_frame(32, 32, 1));
    let (oc, of) =
        (runner.step(&model, Some(&ac), &b0).unwrap(), fresh.step(&model, Some(&ac), &b0).unwrap());
    assert!(
        !oc.used_prior
            && oc.frame_index == 4
            && runner.scene_cut_count() == 1
            && runner.last_scene_cut().unwrap().frame_index == 4
    );
    assert_detections_bits_eq(&oc.detections, &of.detections, "reflex cut dets");
    assert_eq!((oc.policy_scores, oc.state_value), (of.policy_scores, of.state_value));

    let (ob1, ofb1) =
        (runner.step(&model, Some(&ac), &b1).unwrap(), fresh.step(&model, Some(&ac), &b1).unwrap());
    assert!(!ob1.used_prior && runner.last_scene_cut().is_none() && runner.scene_cut_count() == 1);
    assert_detections_bits_eq(&ob1.detections, &ofb1.detections, "reflex b1 dets");
    assert_eq!(ob1.policy_scores, ofb1.policy_scores);
    runner.reset();
    assert!(runner.scene_cut_count() == 0 && runner.last_scene_cut().is_none());

    // Dual-rate System-2 -> System-1 handoff via `observe_external_frame`.
    let mut rng_h = Rng::seed(67);
    let mut dual = mk_reflex(permissive_nms(), Some(SceneCutGuardConfig::recommended()));
    set_prior32(&mut dual, 0.2, 0.25, &mut rng_h);
    for step in 0..4u32 {
        assert!(dual.step(&model, Some(&ac), &scene_a_frame(32, 32, step)).unwrap().used_prior);
    }
    assert_eq!(
        (dual.observe_external_frame(&b0).unwrap().unwrap().frame_index, dual.scene_cut_count()),
        (4, 1)
    );
    set_prior32(&mut dual, 0.7, 0.75, &mut rng_h);
    dual.seed_prev_n3_from_frame(&model, &b0).unwrap();
    assert!(
        dual.step(&model, Some(&ac), &b1).unwrap().used_prior
            && dual.scene_cut_count() == 1
            && dual.last_scene_cut().is_none()
    );

    // Transactional rollback on confirmed cut forward failure.
    let stoch = folo_world::SampleConfig { deterministic_init: false, ..Default::default() };
    let mk_eng = || {
        let mut e = mk_td(
            make_tiny_model(disc_act(4), 2, 4, false, 73),
            &permissive_nms(),
            Some(SceneCutGuardConfig::recommended().with_min_shot_len(1)),
        );
        e.set_sample_config(stoch).unwrap();
        e.reset(&scene_a_frame(32, 32, 0), 123).unwrap();
        e
    };
    let (mut eng_fail, mut eng_clean) = (mk_eng(), mk_eng());
    let mut saved_bias = Vec::new();
    with_named_params(eng_fail.model(), |n, p| {
        if n.contains("reward_done") && n.ends_with(".bias") {
            saved_bias.push((n.to_string(), p.to_vec::<f32>().unwrap(), p.dims().to_vec()));
            p.copy_from(&Tensor::full(p.dims(), f32::NAN)).unwrap();
        }
    });
    assert!(!saved_bias.is_empty() && eng_fail.detect_next(&b0, None).is_err());
    assert!(
        eng_fail.scene_cut_count() == 0
            && eng_fail.last_scene_cut().is_none()
            && eng_fail.rollout_state().step == 0
    );
    for (name, orig, dims) in saved_bias {
        copy_no_grad(
            &find_param(eng_fail.model(), &name),
            &Tensor::from_slice(&orig, dims.as_slice()).unwrap(),
        );
    }
    let (ro, co) = (eng_fail.detect_next(&b0, None).unwrap(), eng_clean.detect_next(&b0, None).unwrap());
    assert_eq!((ro.frame_index, eng_fail.scene_cut_count()), (co.frame_index, 1));
    assert_detections_bits_eq(&ro.detections, &co.detections, "retry cut dets");
    assert_detections_bits_eq(&ro.anticipated_detections, &co.anticipated_detections, "retry cut ant");
    assert_pairs_bits_eq(&[
        (&eng_fail.rollout_state().context, &eng_clean.rollout_state().context, "retry ctx"),
        (eng_fail.latest_memory().unwrap(), eng_clean.latest_memory().unwrap(), "retry mem"),
    ]);

    // LatentOmniModel through TemporalDetectEngine.
    let mut eng_lat = mk_td(
        make_tiny_latent_model(71),
        &permissive_nms(),
        Some(SceneCutGuardConfig::recommended().with_min_shot_len(2)),
    );
    let mut eng_lf = mk_td(make_tiny_latent_model(71), &permissive_nms(), None);
    eng_lat.reset(&scene_a_frame(128, 128, 0), 9).unwrap();
    eng_lat.detect_next(&scene_a_frame(128, 128, 1), None).unwrap();
    assert_eq!(eng_lat.scene_cut_count(), 0);
    let lb0 = scene_b_frame(128, 128, 0);
    let (olc, olf) = (eng_lat.detect_next(&lb0, None).unwrap(), eng_lf.reset(&lb0, 9).unwrap());
    assert!(
        !olc.used_prior
            && eng_lat.scene_cut_count() == 1
            && eng_lat.last_scene_cut().unwrap().frame_index == 2
    );
    assert_detections_bits_eq(&olc.detections, &olf.detections, "latent post-cut");
}

#[test]
fn gpu_planned_temporal_and_reflex_honor_scene_cut_guard() {
    let Some(dev) = gpu() else { return };
    let _lock = gpu_plan_lock();
    let base = make_tiny_model(disc_act(4), 2, 4, false, 83);
    let ac = to_dev_eval(new_ac(small_sota_ac_cfg(base.config(), 16, 1, 2, 17), 89), dev);
    let cfg = SceneCutGuardConfig::recommended();
    let gpu_nms = NmsConfig { conf: 0.25, iou: 0.5, max_det: 32, ..NmsConfig::default() };

    let gm = || clone_eval_on(&base, dev, DType::F32);
    let (mut eng, mut eng_f) = (mk_td(gm(), &gpu_nms, Some(cfg.clone())), mk_td(gm(), &gpu_nms, None));
    eng.set_plans_enabled(true);
    eng_f.set_plans_enabled(true);
    eng.reset(&scene_a_frame(32, 32, 0), 17).unwrap();
    for s in 1..4u32 {
        eng.detect_next(&scene_a_frame(32, 32, s), None).unwrap();
    }
    assert!(eng.scene_cut_count() == 0 && eng.plan_replays() >= 1);
    let (b0, b1) = (scene_b_frame(32, 32, 0), scene_b_frame(32, 32, 1));
    let (oc, of) = (eng.detect_next(&b0, None).unwrap(), eng_f.reset(&b0, 17).unwrap());
    assert!(!oc.used_prior && eng.scene_cut_count() == 1 && eng.last_scene_cut().unwrap().frame_index == 4);
    assert_detections_bits_eq(&oc.detections, &of.detections, "gpu temporal post-cut");

    let r_before = eng.plan_replays();
    let (ob1, ofb1) = (eng.detect_next(&b1, None).unwrap(), eng_f.detect_next(&b1, None).unwrap());
    assert!(ob1.used_prior && eng.plan_replays() > r_before);
    assert_detections_bits_eq(&ob1.detections, &ofb1.detections, "gpu temporal b1");

    let m_ref = gm();
    let prior_gpu = fp_to_device(&make_future_pyramid(1, 32, 32, 0.3, &mut Rng::seed(97)), dev, DType::F32);
    let mem_gpu = Tensor::full([1, 4, 4, 4], 0.4).to_device(dev).unwrap();
    let (mut r, mut rf) = (mk_reflex(gpu_nms.clone(), Some(cfg)), mk_reflex(gpu_nms, None));
    r.set_plans_enabled(true);
    rf.set_plans_enabled(true);
    r.set_world_prior(Some(prior_gpu), Some(mem_gpu));
    for step in 0..4u32 {
        assert!(r.step(&m_ref, Some(&ac), &scene_a_frame(32, 32, step)).unwrap().used_prior);
    }
    assert!(r.plan_replays() >= 1);
    let (rc, r_fr) = (r.step(&m_ref, Some(&ac), &b0).unwrap(), rf.step(&m_ref, Some(&ac), &b0).unwrap());
    assert!(!rc.used_prior && r.scene_cut_count() == 1 && rc.policy_scores == r_fr.policy_scores);
    assert_detections_bits_eq(&rc.detections, &r_fr.detections, "gpu reflex post-cut");
}
