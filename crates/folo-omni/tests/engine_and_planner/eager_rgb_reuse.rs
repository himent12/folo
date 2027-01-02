//! Parity, aliasing, autograd/autocast, temporal cache invalidation, and GPU F32/F16
//! tests for normalized RGB tensor sharing in [`TemporalDetectEngine`]'s eager execution paths.

use folo_world::{SpatialCodec, WorldVae, image_to_neg_one_tensor};

use super::*;

fn dark_scene_frame(w: u32, h: u32, step: u32) -> Image {
    let mut img = Image::new(w, h, [14, 24, 52]);
    let bx = ((step * 4) % w.saturating_sub(10).max(1)) as i64;
    img.fill_rect(bx, 6, bx + 10, 16, [30, 80, 140]);
    img
}

fn assert_td_state_spec<M: OmniModel>(eng: &TemporalDetectEngine<M>, dev: Device, dt: DType, label: &str) {
    let s = eng.rollout_state();
    let mem_dt = if eng.model().omni_model().config().memory_horizon_steps > 0 { DType::F32 } else { dt };
    for (name, t, exp_dt) in [
        ("context", Some(&s.context), dt),
        ("memory", s.memory.as_ref(), mem_dt),
        ("prev_n3", eng.latest_prev_n3(), dt),
        ("f3", s.last_future.as_ref().map(|f| &f.f3), dt),
        ("f4", s.last_future.as_ref().map(|f| &f.f4), dt),
        ("f5", s.last_future.as_ref().map(|f| &f.f5), dt),
    ] {
        if let Some(t) = t {
            assert_eq!((t.device(), t.dtype(), t.requires_grad()), (dev, exp_dt, false), "{label} {name}");
        }
    }
}

fn assert_td_eq<M1: OmniModel, M2: OmniModel>(
    a: &TemporalDetectOutput,
    b: &TemporalDetectOutput,
    ea: &TemporalDetectEngine<M1>,
    eb: &TemporalDetectEngine<M2>,
    label: &str,
) {
    assert_eq!(
        (
            &a.detections,
            &a.anticipated_detections,
            a.frame_index,
            a.used_prior,
            a.reward.map(f32::to_bits),
            a.done_prob.map(f32::to_bits)
        ),
        (
            &b.detections,
            &b.anticipated_detections,
            b.frame_index,
            b.used_prior,
            b.reward.map(f32::to_bits),
            b.done_prob.map(f32::to_bits)
        ),
        "{label}"
    );
    let (sa, sb) = (ea.rollout_state(), eb.rollout_state());
    assert_eq!((sa.step, sa.philox_counter), (sb.step, sb.philox_counter), "{label} counters");
    assert_bits_eq(&sa.context, &sb.context, label);
    assert_eq!(
        sa.action_history.to_device(Device::Cpu).unwrap().to_vec::<u32>().unwrap(),
        sb.action_history.to_device(Device::Cpu).unwrap().to_vec::<u32>().unwrap(),
        "{label} actions"
    );
    assert_opt_bits_eq(sa.memory.as_ref(), sb.memory.as_ref(), label);
    assert_opt_bits_eq(ea.latest_prev_n3(), eb.latest_prev_n3(), label);
    assert_eq!(sa.last_future.is_some(), sb.last_future.is_some());
    if let (Some(fa), Some(fb)) = (&sa.last_future, &sb.last_future) {
        assert_fp_bits_eq(fa, fb, label);
    }
}

fn build_pixel_percept_base(
    size: [usize; 2],
    context_len: usize,
    mem_horizon: usize,
    seed: u64,
) -> (FoloOmniModel, WorldVae) {
    let cfg = tiny_disc_cfg(size, 3, context_len, 4)
        .with_latent(4, 4)
        .with_pixel_perception(true)
        .with_spd_stem(true)
        .with_memory_channels(8)
        .with_memory_horizon_steps(mem_horizon);
    let omni = new_perturbed_model(cfg, seed);
    boost_cls_bias(&omni, 1.2);
    (omni, tiny_d4_vae(seed + 1))
}

fn step_td<M: OmniModel>(
    eng: &mut TemporalDetectEngine<M>,
    i: usize,
    frame: &Image,
    act: Option<&Action>,
) -> TemporalDetectOutput {
    if i == 0 { eng.reset(frame, 19) } else { eng.detect_next(frame, act) }.unwrap()
}

#[test]
fn eager_temporal_detection_uses_rgb_for_vision_and_latents_for_history() {
    let nms = nms_conf_iou(0.25, 0.45);
    let frames = test_frames(64, 32, 4);
    let (dark, bright) = (dark_scene_frame(64, 32, 0), Image::new(64, 32, [235, 220, 40]));
    let (base_l2, vae_l2) = build_pixel_percept_base([64, 32], 2, 0, 91);
    let mk_cpu =
        |o: &FoloOmniModel, v: &WorldVae| td_default(clone_latent_on(o, v, Device::Cpu, DType::F32), &nms);

    {
        let _ng = no_grad();
        let mut eng = mk_cpu(&base_l2, &vae_l2);
        eng.set_use_predictive_fusion(false);
        eng.set_emit_anticipated(false);
        for (i, frame) in frames.iter().take(2).enumerate() {
            let expected = eng.model().detect_image(frame, &nms, DEFAULT_IOU_FUSION_ALPHA).unwrap();
            let z = eng
                .model()
                .vae()
                .encode_neg_one(&image_to_neg_one_tensor(frame, Device::Cpu, DType::F32).unwrap())
                .unwrap();
            let out = step_td(&mut eng, i, frame, None);
            assert!(!expected.is_empty() && out.detections == expected);
            assert_bits_eq(&eng.rollout_state().context.narrow(1, 4, 4).unwrap(), &z, "latent tail");
            assert_td_state_spec(&eng, Device::Cpu, DType::F32, "split cpu");
        }
    }

    let (mut ref_eng, mut grad_eng, mut unmutated_eng) =
        (mk_cpu(&base_l2, &vae_l2), mk_cpu(&base_l2, &vae_l2), mk_cpu(&base_l2, &vae_l2));
    for (i, (frame, act)) in frames.iter().take(3).zip([None, Some(act_d(1)), None]).enumerate() {
        let out_ref = {
            let _ng = no_grad();
            with_autocast(false, || step_td(&mut ref_eng, i, frame, act.as_ref()))
        };
        let out_grad = with_autocast(true, || step_td(&mut grad_eng, i, frame, act.as_ref()));
        step_td(&mut unmutated_eng, i, frame, act.as_ref());
        assert_td_eq(&out_ref, &out_grad, &ref_eng, &grad_eng, "grad+autocast");
        assert_td_state_spec(&grad_eng, Device::Cpu, DType::F32, "grad+autocast");
    }

    let mut cut_eng = mk_cpu(&base_l2, &vae_l2)
        .with_scene_cut_guard(SceneCutGuardConfig::recommended().with_min_shot_len(1))
        .unwrap();
    let mut fresh_eng = mk_cpu(&base_l2, &vae_l2);
    cut_eng.reset(&dark, 19).unwrap();
    let (cut_out, fresh_out) =
        (cut_eng.detect_next(&bright, None).unwrap(), fresh_eng.reset(&bright, 19).unwrap());
    assert_eq!((cut_eng.scene_cut_count(), cut_out.used_prior), (1, false));
    assert_eq!(
        (&cut_out.detections, &cut_out.anticipated_detections),
        (&fresh_out.detections, &fresh_out.anticipated_detections)
    );
    assert_bits_eq(&cut_eng.rollout_state().context, &fresh_eng.rollout_state().context, "scene cut context");
    assert_bits_eq(
        cut_eng.latest_prev_n3().unwrap(),
        fresh_eng.latest_prev_n3().unwrap(),
        "scene cut prev_n3",
    );

    let w = find_param(ref_eng.model().omni(), "encoder.stem_spd.conv.weight");
    copy_no_grad(&w, &w.mul_scalar(1.35).unwrap());
    ref_eng.set_pending_prior(None);
    unmutated_eng.set_pending_prior(None);
    let (post_ref, post_unmut) = (
        ref_eng.detect_next(&frames[3], Some(&act_d(2))).unwrap(),
        unmutated_eng.detect_next(&frames[3], Some(&act_d(2))).unwrap(),
    );
    assert!(
        post_ref.used_prior
            && (tensor_max_abs(
                &ref_eng.rollout_state().last_future.as_ref().unwrap().f3,
                &unmutated_eng.rollout_state().last_future.as_ref().unwrap().f3
            ) > 1e-4
                || post_ref.detections != post_unmut.detections)
    );

    let mut pix_eng = td_default(make_tiny_model(disc_act(4), 2, 0, false, 95), &nms);
    let pix_frames = test_frames(32, 32, 2);
    pix_eng.reset(&pix_frames[0], 7).unwrap();
    pix_eng.detect_next(&pix_frames[1], Some(&act_d(0))).unwrap();
    assert_eq!(pix_eng.rollout_state().context.dims(), &[1, 6, 32, 32]);
    assert_td_state_spec(&pix_eng, Device::Cpu, DType::F32, "pixel-identity");

    let mut lat_eng = td_default(make_tiny_latent_model(96), &nms);
    let lat_frames = test_frames(128, 128, 2);
    lat_eng.reset(&lat_frames[0], 7).unwrap();
    lat_eng.detect_next(&lat_frames[1], None).unwrap();
    assert_eq!(lat_eng.rollout_state().context.dims(), &[1, 8, 32, 32]);
    assert_td_state_spec(&lat_eng, Device::Cpu, DType::F32, "coupled-latent");
}

#[test]
fn temporal_pixel_perception_eager_gpu_f32_and_f16_parity() {
    let Some(dev) = gpu() else { return };
    let _guard = gpu_plan_lock();
    let can_decode = folo_gpu::context_for(dev).unwrap().caps().max_storage_buffers >= 5;
    let nms = nms_conf_iou(0.25, 0.45);
    let scene: Vec<Image> = (0..4).map(|s| dark_scene_frame(64, 32, s)).collect();
    let bright = Image::new(64, 32, [235, 220, 40]);
    let (base_l2, vae_l2) = build_pixel_percept_base([64, 32], 2, 0, 987);

    for dt in gpu_dtypes(dev) {
        let cut_cfg = SceneCutGuardConfig::recommended().with_min_shot_len(1);
        let mk_gpu = |omni: &FoloOmniModel, vae: &WorldVae, plans: bool, with_cut: bool| {
            let mut e = td_default(clone_latent_on(omni, vae, dev, dt), &nms);
            if with_cut {
                e = e.with_scene_cut_guard(cut_cfg.clone()).unwrap();
            }
            e.set_plans_enabled(plans);
            e
        };
        let label = format!("gpu {dt:?}");
        let (mut planned, mut eager, mut grad_eager) = (
            mk_gpu(&base_l2, &vae_l2, true, true),
            mk_gpu(&base_l2, &vae_l2, false, true),
            mk_gpu(&base_l2, &vae_l2, false, true),
        );
        let steps: [(&Image, Option<Action>, bool, bool); 5] = [
            (&scene[0], None, false, false),
            (&scene[1], Some(act_d(1)), false, true),
            (&scene[2], None, false, true),
            (&scene[3], None, true, true),
            (&bright, None, false, false),
        ];
        for (i, (frame, act, clear_prior, expect_prior)) in steps.iter().enumerate() {
            if *clear_prior {
                for eng in [&mut planned, &mut eager, &mut grad_eager] {
                    eng.set_pending_prior(None);
                }
            }
            let (op, oe, og) = (
                step_td(&mut planned, i, frame, act.as_ref()),
                step_td(&mut eager, i, frame, act.as_ref()),
                with_autocast(true, || step_td(&mut grad_eager, i, frame, act.as_ref())),
            );
            assert_eq!(op.used_prior, *expect_prior, "{label} step {i}");
            assert_td_eq(&op, &oe, &planned, &eager, &format!("{label} {i}"));
            assert_td_eq(&oe, &og, &eager, &grad_eager, &format!("{label} grad {i}"));
            assert_td_state_spec(&eager, dev, dt, &label);
            assert_td_state_spec(&grad_eager, dev, dt, &label);
        }
        assert_eq!((planned.scene_cut_count(), eager.scene_cut_count()), (1, 1));
        if can_decode {
            assert!(
                planned.plan_replays() >= 1 && eager.plan_replays() == 0,
                "{label} refusal={:?}",
                planned.plan_refusal()
            );
        }

        if dt == DType::F16 {
            let (omni, _) = build_pixel_percept_base([64, 32], 2, 8, 991);
            let (mut hp, mut he) =
                (mk_gpu(&omni, &vae_l2, true, false), mk_gpu(&omni, &vae_l2, false, false));
            for (i, (f, a)) in [(&scene[0], None), (&scene[1], Some(act_d(1)))].into_iter().enumerate() {
                let (x, y) = (step_td(&mut hp, i, f, a.as_ref()), step_td(&mut he, i, f, a.as_ref()));
                assert_td_eq(&x, &y, &hp, &he, "gpu F16 slow-lane mem");
                assert_td_state_spec(&he, dev, dt, "gpu F16 slow-lane mem");
            }
        }

        let mut rel = td_default(clone_latent_on(&base_l2, &vae_l2, dev, dt), &nms)
            .with_reliability_policy(FusionReliabilityPolicy { enabled: true, ..Default::default() });
        for (step, (f, a)) in
            [(&scene[0], None), (&scene[1], Some(act_d(1))), (&scene[2], None)].into_iter().enumerate()
        {
            let unc = step_td(&mut rel, step, f, a.as_ref()).uncertainty.expect("reliability");
            assert!(unc.reliability.is_finite() && unc.surprise_l1.is_finite());
        }
        assert_eq!((rel.plan_replays(), rel.dynamics_plan_replays()), (0, 0));
        assert_td_state_spec(&rel, dev, dt, "gpu reliability");
    }
}
