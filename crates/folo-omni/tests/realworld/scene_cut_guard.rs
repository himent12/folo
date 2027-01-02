//! Integration tests for the opt-in streaming scene-cut auto-reset guard
//! (`SceneCutGuardConfig`, `SceneCutEvent`, `StreamCutGuard`) wired into
//! `TemporalDetectEngine` and `OmniReflexRunner` across pixel, latent, CPU, and GPU paths.

use crate::common::{prelude::*, *};

fn scene_a(w: u32, h: u32, step: u32) -> Image {
    let mut img = Image::new(w, h, [14, 24, 52]);
    let bx = ((step * 2) % w.saturating_sub(8).max(1)) as i64;
    img.fill_rect(bx, 6, bx + 8, 14, [30, 80, 140]);
    img
}

fn scene_b(w: u32, h: u32, step: u32) -> Image {
    let mut img = Image::new(w, h, [238, 210, 168]);
    let bx = (w.saturating_sub(10) as i64 - (step as i64) * 2).max(0);
    img.fill_rect(bx, (h as i64 / 2).saturating_sub(4), bx + 8, (h as i64 / 2) + 4, [250, 95, 45]);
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

#[test]
fn scene_cut_guard_temporal_cooldown_resolution_and_transactional_safety() {
    let rec = SceneCutGuardConfig::recommended();
    let model = make_tiny_model(disc_act(4), 2, 8, false, 23);
    let nms = permissive_nms();

    // 1. Transactional invalid setter + disabled parity + post-cut matches fresh reset bit-identically.
    let mut eng_def = mk_td(clone_w(&model), &nms, None);
    let mut eng_grd = mk_td(clone_w(&model), &nms, Some(rec.clone()));
    let mut eng_fresh = mk_td(clone_w(&model), &nms, None);
    assert!(
        eng_grd.set_scene_cut_guard(rec.clone().with_min_shot_len(0)).is_err()
            && eng_grd.scene_cut_guard_config() == &rec
    );

    let f0 = scene_a(32, 32, 0);
    assert_detections_bits_eq(
        &eng_def.reset(&f0, 77).unwrap().detections,
        &eng_grd.reset(&f0, 77).unwrap().detections,
        "f0",
    );
    for step in 1..4u32 {
        let (f, a) = (scene_a(32, 32, step), act_d(step % 4));
        assert_detections_bits_eq(
            &eng_def.detect_next(&f, Some(&a)).unwrap().detections,
            &eng_grd.detect_next(&f, Some(&a)).unwrap().detections,
            "smooth",
        );
    }
    let b0 = scene_b(32, 32, 0);
    let (og_c, of_c) =
        (eng_grd.detect_next(&b0, Some(&act_d(1))).unwrap(), eng_fresh.reset(&b0, 77).unwrap());
    assert!(
        !og_c.used_prior
            && eng_grd.scene_cut_count() == 1
            && eng_grd.last_scene_cut().unwrap().frame_index == 4
    );
    assert_detections_bits_eq(&og_c.detections, &of_c.detections, "post-cut");
    assert_pairs_bits_eq(&[
        (&eng_grd.rollout_state().context, &eng_fresh.rollout_state().context, "ctx"),
        (eng_grd.latest_memory().unwrap(), eng_fresh.latest_memory().unwrap(), "mem"),
    ]);
    assert!(
        eng_grd.detect_next(&scene_b(32, 32, 1), None).unwrap().used_prior
            && eng_grd.last_scene_cut().is_none()
    );

    // 2. Resolution change resets ReflexRunner.
    let mut rng = Rng::seed(41);
    let m64 = to_dev_eval(
        perturbed_model(tiny_disc_cfg([64, 32], 3, 2, 4).with_memory_channels(4), &mut rng),
        Device::Cpu,
    );
    let mut r_on = mk_reflex(nms.clone(), Some(rec.clone()));
    r_on.set_world_prior(Some(make_future_pyramid(1, 32, 32, 0.25, &mut rng)), None);
    assert!(r_on.step(&model, None, &f0).unwrap().used_prior);
    let r1 = r_on.step(&m64, None, &scene_a(64, 32, 0)).unwrap();
    assert!(!r1.used_prior && r_on.last_scene_cut().unwrap().resolution_changed);

    // 3. Transactional error safety on bad action/size + NaN forward rollback.
    let mut eng_rb = mk_td(clone_w(&model), &nms, Some(rec.with_min_shot_len(1)));
    eng_rb.reset(&f0, 5).unwrap();
    let snap_ctx = eng_rb.rollout_state().context.clone();
    assert!(eng_rb.detect_next(&b0, Some(&act_d(99))).is_err() && eng_rb.scene_cut_count() == 0);
    assert_bits_eq(&eng_rb.rollout_state().context, &snap_ctx, "rb ctx");
    let bp = find_param(eng_rb.model(), "dynamics.reward_done_head.done_out.bias");
    let old_b = f32_vec(&bp);
    copy_no_grad(&bp, &Tensor::full(bp.dims(), f32::NAN));
    assert!(eng_rb.detect_next(&b0, None).is_err() && eng_rb.scene_cut_count() == 0);
    copy_no_grad(&bp, &t_f32(&old_b, bp.dims()));
    assert_eq!(eng_rb.detect_next(&b0, None).unwrap().frame_index, 1);
    assert_eq!(eng_rb.scene_cut_count(), 1);
}

#[test]
fn reflex_runner_latent_and_gpu_planned_scene_cut_guard() {
    let model = make_tiny_model(disc_act(4), 2, 4, false, 53);
    let ac = new_ac(small_sota_ac_cfg(model.config(), 16, 1, 2, 17), 59);
    let mut rng = Rng::seed(61);
    let rec = SceneCutGuardConfig::recommended();
    let nms = permissive_nms();

    // 1. ReflexRunner with ActorCritic + external handoff + LatentOmniModel.
    let (mut runner, mut fresh) = (mk_reflex(nms.clone(), Some(rec.clone())), mk_reflex(nms.clone(), None));
    runner.set_world_prior(
        Some(make_future_pyramid(1, 32, 32, 0.3, &mut rng)),
        Some(Tensor::full([1, 4, 4, 4], 0.4)),
    );
    for s in 0..4u32 {
        assert!(runner.step(&model, Some(&ac), &scene_a(32, 32, s)).unwrap().used_prior);
    }
    let b0 = scene_b(32, 32, 0);
    let (oc, of) =
        (runner.step(&model, Some(&ac), &b0).unwrap(), fresh.step(&model, Some(&ac), &b0).unwrap());
    assert!(!oc.used_prior && runner.scene_cut_count() == 1 && oc.policy_scores == of.policy_scores);
    assert_detections_bits_eq(&oc.detections, &of.detections, "reflex cut");

    let mut eng_lat = mk_td(make_tiny_latent_model(71), &nms, Some(rec.clone().with_min_shot_len(2)));
    let mut eng_lf = mk_td(make_tiny_latent_model(71), &nms, None);
    eng_lat.reset(&scene_a(128, 128, 0), 9).unwrap();
    eng_lat.detect_next(&scene_a(128, 128, 1), None).unwrap();
    let lb0 = scene_b(128, 128, 0);
    let (olc, olf) = (eng_lat.detect_next(&lb0, None).unwrap(), eng_lf.reset(&lb0, 9).unwrap());
    assert!(!olc.used_prior && eng_lat.scene_cut_count() == 1);
    assert_detections_bits_eq(&olc.detections, &olf.detections, "latent cut");

    // 2. GPU planned TemporalDetectEngine + OmniReflexRunner honor scene-cut guard.
    let Some(dev) = gpu() else { return };
    let _lock = gpu_plan_lock();
    let gm = || clone_eval_on(&model, dev, DType::F32);
    let gpu_nms = nms_conf_iou_max(0.25, 0.5, 32);
    let (mut eng, mut eng_f) = (mk_td(gm(), &gpu_nms, Some(rec.clone())), mk_td(gm(), &gpu_nms, None));
    eng.reset(&scene_a(32, 32, 0), 17).unwrap();
    for s in 1..4u32 {
        eng.detect_next(&scene_a(32, 32, s), None).unwrap();
    }
    assert!(eng.plan_replays() >= 1);
    let (goc, gof) = (eng.detect_next(&b0, None).unwrap(), eng_f.reset(&b0, 17).unwrap());
    assert!(!goc.used_prior && eng.scene_cut_count() == 1);
    assert_detections_bits_eq(&goc.detections, &gof.detections, "gpu temporal cut");

    let gac = to_dev_eval(ac, dev);
    let m_ref = gm();
    let (mut gr, mut grf) = (mk_reflex(gpu_nms.clone(), Some(rec)), mk_reflex(gpu_nms, None));
    gr.set_world_prior(
        Some(fp_to_device(&make_future_pyramid(1, 32, 32, 0.3, &mut Rng::seed(97)), dev, DType::F32)),
        Some(Tensor::full([1, 4, 4, 4], 0.4).to_device(dev).unwrap()),
    );
    for s in 0..4u32 {
        assert!(gr.step(&m_ref, Some(&gac), &scene_a(32, 32, s)).unwrap().used_prior);
    }
    let (rc, rfr) = (gr.step(&m_ref, Some(&gac), &b0).unwrap(), grf.step(&m_ref, Some(&gac), &b0).unwrap());
    assert!(
        gr.plan_replays() >= 1
            && !rc.used_prior
            && gr.scene_cut_count() == 1
            && rc.policy_scores == rfr.policy_scores
    );
}
