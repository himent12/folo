//! Parity, aliasing, autograd/autocast, temporal cache invalidation, and GPU F32/F16
//! tests for normalized RGB tensor sharing in [`TemporalDetectEngine`]'s eager execution paths.

use std::sync::atomic::{AtomicUsize, Ordering};

use folo_world::{
    SpatialCodec, VelocityOutput, WorldModel, WorldModelConfig, WorldVae, WorldVaeConfig,
    image_to_neg_one_tensor,
};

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
        ("last_future.f3", s.last_future.as_ref().map(|f| &f.f3), dt),
        ("last_future.f4", s.last_future.as_ref().map(|f| &f.f4), dt),
        ("last_future.f5", s.last_future.as_ref().map(|f| &f.f5), dt),
    ] {
        if let Some(t) = t {
            assert_eq!((t.device(), t.dtype(), t.requires_grad()), (dev, exp_dt, false), "{label} {name}");
        }
    }
}

fn assert_td_out_and_state_bits_eq<M1: OmniModel, M2: OmniModel>(
    a: &TemporalDetectOutput,
    b: &TemporalDetectOutput,
    ea: &TemporalDetectEngine<M1>,
    eb: &TemporalDetectEngine<M2>,
    label: &str,
) {
    assert_eq!(a.detections, b.detections, "{label} detections");
    assert_eq!(a.anticipated_detections, b.anticipated_detections, "{label} anticipated");
    assert_eq!(
        (a.frame_index, a.used_prior, a.reward.map(f32::to_bits), a.done_prob.map(f32::to_bits)),
        (b.frame_index, b.used_prior, b.reward.map(f32::to_bits), b.done_prob.map(f32::to_bits)),
        "{label} scalars"
    );
    let (sa, sb) = (ea.rollout_state(), eb.rollout_state());
    assert_eq!((sa.step, sa.philox_counter), (sb.step, sb.philox_counter), "{label} counters");
    assert_bits_eq(&sa.context, &sb.context, &format!("{label} context"));
    assert_eq!(
        sa.action_history.to_device(Device::Cpu).unwrap().to_vec::<u32>().unwrap(),
        sb.action_history.to_device(Device::Cpu).unwrap().to_vec::<u32>().unwrap(),
        "{label} action_history"
    );
    assert_eq!(sa.memory.is_some(), sb.memory.is_some(), "{label} memory presence");
    if let (Some(ma), Some(mb)) = (&sa.memory, &sb.memory) {
        assert_bits_eq(ma, mb, &format!("{label} memory"));
    }
    assert_eq!(ea.latest_prev_n3().is_some(), eb.latest_prev_n3().is_some(), "{label} prev_n3 presence");
    if let (Some(na), Some(nb)) = (ea.latest_prev_n3(), eb.latest_prev_n3()) {
        assert_bits_eq(na, nb, &format!("{label} prev_n3"));
    }
    assert_eq!(sa.last_future.is_some(), sb.last_future.is_some(), "{label} last_future presence");
    if let (Some(fa), Some(fb)) = (&sa.last_future, &sb.last_future) {
        assert_fp_bits_eq(fa, fb, &format!("{label} last_future"));
    }
}

fn build_pixel_percept_base(size: [usize; 2], context_len: usize, seed: u64) -> (FoloOmniModel, WorldVae) {
    let cfg = tiny_disc_cfg(size, 3, context_len, 4)
        .with_latent(4, 4)
        .with_pixel_perception(true)
        .with_spd_stem(true)
        .with_memory_channels(8);
    let omni = new_perturbed_model(cfg, seed);
    boost_cls_bias(&omni, 1.2);
    let vae = WorldVae::new(
        WorldVaeConfig::new(4, 4).with_base_channels(8).with_groups(4),
        &mut Rng::seed(seed + 1),
    )
    .unwrap();
    (omni, vae)
}

fn clone_latent_on(omni: &FoloOmniModel, vae: &WorldVae, dev: Device, dt: DType) -> LatentOmniModel {
    let mut v = vae.clone_weights().unwrap();
    if dt != DType::F32 {
        v.to_dtype(dt).unwrap();
    }
    LatentOmniModel::new(clone_eval_on(omni, dev, dt), to_dev_eval(v, dev)).unwrap()
}

struct ClobberCodec {
    vae: WorldVae,
    encode_calls: Arc<AtomicUsize>,
    decode_calls: Arc<AtomicUsize>,
}

impl SpatialCodec for ClobberCodec {
    fn latent_channels(&self) -> usize {
        self.vae.latent_channels()
    }
    fn spatial_downsample(&self) -> usize {
        self.vae.spatial_downsample()
    }
    fn encode(&self, pixels: &Tensor) -> folo_world::Result<Tensor> {
        self.encode_calls.fetch_add(1, Ordering::Relaxed);
        let z = self.vae.encode(pixels)?;
        // Mutate the codec's [0, 1] input in place to prove it never aliases the shared RGB tensor.
        let zeros = Tensor::zeros_like(pixels)?;
        pixels.copy_from(&zeros)?;
        Ok(z)
    }
    fn decode(&self, latents: &Tensor) -> folo_world::Result<Tensor> {
        self.decode_calls.fetch_add(1, Ordering::Relaxed);
        self.vae.decode(latents)
    }
    fn decode_neg_one(&self, latents: &Tensor) -> folo_world::Result<Tensor> {
        self.decode_calls.fetch_add(1, Ordering::Relaxed);
        self.vae.decode_neg_one(latents)
    }
}

struct ClobberOmni {
    inner: LatentOmniModel,
    codec: ClobberCodec,
}

impl Module for ClobberOmni {
    fn named_tensors(&self) -> Vec<folo_nn::NamedTensor> {
        self.inner.named_tensors()
    }
}

impl WorldModel for ClobberOmni {
    fn config(&self) -> &WorldModelConfig {
        self.inner.config()
    }
    fn codec(&self) -> &dyn SpatialCodec {
        &self.codec
    }
    fn supports_action_history(&self) -> bool {
        self.inner.supports_action_history()
    }
    fn memory_shape(&self, batch: usize, latent_hw: [usize; 2]) -> Option<[usize; 4]> {
        self.inner.memory_shape(batch, latent_hw)
    }
    fn predict_velocity(
        &self,
        x_t: &Tensor,
        context: &Tensor,
        t: &Tensor,
        tau: &Tensor,
        action: &Tensor,
    ) -> folo_world::Result<VelocityOutput> {
        self.inner.predict_velocity(x_t, context, t, tau, action)
    }
    fn predict_velocity_with_memory(
        &self,
        x_t: &Tensor,
        context: &Tensor,
        t: &Tensor,
        tau: &Tensor,
        action: &Tensor,
        memory: Option<&Tensor>,
    ) -> folo_world::Result<VelocityOutput> {
        self.inner.predict_velocity_with_memory(x_t, context, t, tau, action, memory)
    }
}

impl OmniModel for ClobberOmni {
    fn omni_model(&self) -> &FoloOmniModel {
        self.inner.omni()
    }
}

#[test]
fn eager_temporal_detection_uses_rgb_for_vision_and_latents_for_history() {
    let nms = nms_conf_iou(0.25, 0.45);
    let frames = test_frames(64, 32, 4);
    let dark = dark_scene_frame(64, 32, 0);
    let bright = Image::new(64, 32, [235, 220, 40]);
    let (base_l2, vae_l2) = build_pixel_percept_base([64, 32], 2, 91);
    let (base_l1, vae_l1) = build_pixel_percept_base([64, 32], 1, 93);

    // 1. Exact RGB perception vs VAE latent history across context_len = 2 and 1.
    for (context_len, omni, vae) in [(2, &base_l2, &vae_l2), (1, &base_l1, &vae_l1)] {
        let _ng = no_grad();
        let mut engine =
            td_eng(clone_latent_on(omni, vae, Device::Cpu, DType::F32), &nms, DEFAULT_IOU_FUSION_ALPHA);
        engine.set_use_predictive_fusion(false);
        engine.set_emit_anticipated(false);
        for (i, frame) in frames.iter().take(2).enumerate() {
            let expected = engine.model().detect_image(frame, &nms, DEFAULT_IOU_FUSION_ALPHA).unwrap();
            assert!(!expected.is_empty());
            let rgb = image_to_neg_one_tensor(frame, Device::Cpu, DType::F32).unwrap();
            let z = engine.model().vae().encode_neg_one(&rgb).unwrap();
            let out = if i == 0 { engine.reset(frame, 19) } else { engine.detect_next(frame, None) }.unwrap();
            assert_eq!(out.detections, expected);
            let latest = engine.rollout_state().context.narrow(1, 4 * (context_len - 1), 4).unwrap();
            assert_bits_eq(&latest, &z, "latent context tail");
            assert_td_state_spec(&engine, Device::Cpu, DType::F32, "split cpu");
        }
    }

    // 2. Non-aliasing & single codec encode per frame, plus grad-mode + autocast(true) parity.
    let mut ref_eng =
        td_eng(clone_latent_on(&base_l2, &vae_l2, Device::Cpu, DType::F32), &nms, DEFAULT_IOU_FUSION_ALPHA);
    let encode_calls = Arc::new(AtomicUsize::new(0));
    let decode_calls = Arc::new(AtomicUsize::new(0));
    let clobber_model = ClobberOmni {
        inner: clone_latent_on(&base_l2, &vae_l2, Device::Cpu, DType::F32),
        codec: ClobberCodec {
            vae: to_dev_eval(vae_l2.clone_weights().unwrap(), Device::Cpu),
            encode_calls: Arc::clone(&encode_calls),
            decode_calls: Arc::clone(&decode_calls),
        },
    };
    let mut clobber_eng = td_eng(clobber_model, &nms, DEFAULT_IOU_FUSION_ALPHA);
    let mut grad_eng =
        td_eng(clone_latent_on(&base_l2, &vae_l2, Device::Cpu, DType::F32), &nms, DEFAULT_IOU_FUSION_ALPHA);
    assert!(grad_eng.model().omni().parameters().iter().any(|p| p.requires_grad()));
    assert!(grad_eng.model().vae().parameters().iter().any(|p| p.requires_grad()));

    let acts = [None, Some(Action::Discrete(1)), None];
    for (i, (frame, act)) in frames.iter().take(3).zip(acts.iter()).enumerate() {
        let out_ref = {
            let _ng = no_grad();
            with_autocast(false, || {
                if i == 0 { ref_eng.reset(frame, 19) } else { ref_eng.detect_next(frame, act.as_ref()) }
            })
            .unwrap()
        };
        let out_clob =
            if i == 0 { clobber_eng.reset(frame, 19) } else { clobber_eng.detect_next(frame, act.as_ref()) }
                .unwrap();
        let out_grad = with_autocast(true, || {
            if i == 0 { grad_eng.reset(frame, 19) } else { grad_eng.detect_next(frame, act.as_ref()) }
        })
        .unwrap();
        assert_eq!(encode_calls.load(Ordering::Relaxed), i + 1, "one codec encode per frame");
        assert_eq!(decode_calls.load(Ordering::Relaxed), 0, "steady-state caches hit without VAE decode");
        assert_td_out_and_state_bits_eq(&out_ref, &out_clob, &ref_eng, &clobber_eng, "non-aliasing");
        assert_td_out_and_state_bits_eq(&out_ref, &out_grad, &ref_eng, &grad_eng, "grad+autocast");
        assert_td_state_spec(&grad_eng, Device::Cpu, DType::F32, "grad+autocast detached");
    }

    // 3. Scene-cut cold-start parity and weight-mutation temporal cache invalidation.
    let guard_cfg = SceneCutGuardConfig::recommended().with_min_shot_len(1);
    let mut cut_eng =
        td_eng(clone_latent_on(&base_l2, &vae_l2, Device::Cpu, DType::F32), &nms, DEFAULT_IOU_FUSION_ALPHA)
            .with_scene_cut_guard(guard_cfg)
            .unwrap();
    let mut fresh_eng =
        td_eng(clone_latent_on(&base_l2, &vae_l2, Device::Cpu, DType::F32), &nms, DEFAULT_IOU_FUSION_ALPHA);
    cut_eng.reset(&dark, 19).unwrap();
    let cut_out = cut_eng.detect_next(&bright, None).unwrap();
    let fresh_out = fresh_eng.reset(&bright, 19).unwrap();
    assert_eq!((cut_eng.scene_cut_count(), cut_out.used_prior), (1, false));
    assert_eq!(cut_out.detections, fresh_out.detections);
    assert_eq!(cut_out.anticipated_detections, fresh_out.anticipated_detections);
    assert_bits_eq(&cut_eng.rollout_state().context, &fresh_eng.rollout_state().context, "scene cut context");
    assert_bits_eq(
        cut_eng.latest_prev_n3().unwrap(),
        fresh_eng.latest_prev_n3().unwrap(),
        "scene cut prev_n3",
    );

    // Mutate encoder weights on both `ref_eng` and `clobber_eng`: steady-state `prev_n3` and
    // `prev_prepared_prior` caches must invalidate and recompute via `codec.decode` of latent history.
    let mut unmutated_eng =
        td_eng(clone_latent_on(&base_l2, &vae_l2, Device::Cpu, DType::F32), &nms, DEFAULT_IOU_FUSION_ALPHA);
    for (i, (frame, act)) in frames.iter().take(3).zip(acts.iter()).enumerate() {
        if i == 0 {
            unmutated_eng.reset(frame, 19).unwrap();
        } else {
            unmutated_eng.detect_next(frame, act.as_ref()).unwrap();
        }
    }
    for omni in [ref_eng.model().omni(), clobber_eng.model().omni_model()] {
        let w = find_param(omni, "encoder.stem_spd.conv.weight");
        copy_no_grad(&w, &w.mul_scalar(1.35).unwrap());
    }
    ref_eng.set_pending_prior(None);
    clobber_eng.set_pending_prior(None);
    unmutated_eng.set_pending_prior(None);
    let post_ref = ref_eng.detect_next(&frames[3], Some(&Action::Discrete(2))).unwrap();
    let post_clob = clobber_eng.detect_next(&frames[3], Some(&Action::Discrete(2))).unwrap();
    let post_unmut = unmutated_eng.detect_next(&frames[3], Some(&Action::Discrete(2))).unwrap();
    assert!(post_ref.used_prior);
    assert!(
        decode_calls.load(Ordering::Relaxed) >= 2,
        "expected invalidated prev_prepared_prior + prev_n3 caches to trigger codec.decode, got {}",
        decode_calls.load(Ordering::Relaxed)
    );
    assert_td_out_and_state_bits_eq(&post_ref, &post_clob, &ref_eng, &clobber_eng, "post-mutation");
    assert!(
        tensor_max_abs(
            &ref_eng.rollout_state().last_future.as_ref().unwrap().f3,
            &unmutated_eng.rollout_state().last_future.as_ref().unwrap().f3,
        ) > 1e-4
            || post_ref.detections != post_unmut.detections
    );

    // 4. Non-split eager branches: pixel-identity FoloOmniModel and coupled LatentOmniModel.
    let mut pix_eng = td_eng(make_tiny_model(disc_act(4), 2, 0, false, 95), &nms, DEFAULT_IOU_FUSION_ALPHA);
    let pix_frames = test_frames(32, 32, 2);
    pix_eng.reset(&pix_frames[0], 7).unwrap();
    pix_eng.detect_next(&pix_frames[1], Some(&Action::Discrete(0))).unwrap();
    assert_eq!(pix_eng.rollout_state().context.dims(), &[1, 6, 32, 32]);
    assert_td_state_spec(&pix_eng, Device::Cpu, DType::F32, "pixel-identity");

    let mut lat_eng = td_eng(make_tiny_latent_model(96), &nms, DEFAULT_IOU_FUSION_ALPHA);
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
    let (base_l2, vae_l2) = build_pixel_percept_base([64, 32], 2, 987);
    let (base_l1, vae_l1) = build_pixel_percept_base([64, 32], 1, 989);

    for dt in gpu_dtypes(dev) {
        let cut_cfg = SceneCutGuardConfig::recommended().with_min_shot_len(1);
        for (context_len, omni, vae, full_seq) in
            [(2, &base_l2, &vae_l2, true), (1, &base_l1, &vae_l1, false)]
        {
            let label = format!("gpu {dt:?} L={context_len}");
            let mk = |plans: bool| {
                let e = td_eng(clone_latent_on(omni, vae, dev, dt), &nms, DEFAULT_IOU_FUSION_ALPHA)
                    .with_scene_cut_guard(cut_cfg.clone())
                    .unwrap();
                e.set_plans_enabled(plans);
                e
            };
            let (mut planned, mut eager, mut grad_eager) = (mk(true), mk(false), mk(false));
            let (p0, e0) = (planned.reset(&scene[0], 19).unwrap(), eager.reset(&scene[0], 19).unwrap());
            let g0 = with_autocast(true, || grad_eager.reset(&scene[0], 19)).unwrap();
            assert_td_out_and_state_bits_eq(&p0, &e0, &planned, &eager, &format!("{label} reset"));
            assert_td_out_and_state_bits_eq(&e0, &g0, &eager, &grad_eager, &format!("{label} reset grad"));
            assert_td_state_spec(&eager, dev, dt, &format!("{label} reset"));
            assert_td_state_spec(&grad_eager, dev, dt, &format!("{label} reset grad"));

            let all_steps: [(&Image, Option<Action>, bool, bool); 4] = [
                (&scene[1], Some(Action::Discrete(1)), false, true),
                (&scene[2], None, false, true),
                (&scene[3], None, true, true),
                (&bright, None, false, false),
            ];
            let count = if full_seq { all_steps.len() } else { 2 };
            for (i, (frame, act, clear_prior, expect_prior)) in all_steps.iter().take(count).enumerate() {
                if *clear_prior {
                    for eng in [&mut planned, &mut eager, &mut grad_eager] {
                        eng.set_pending_prior(None);
                    }
                }
                let op = planned.detect_next(frame, act.as_ref()).unwrap();
                let oe = eager.detect_next(frame, act.as_ref()).unwrap();
                let og = with_autocast(true, || grad_eager.detect_next(frame, act.as_ref())).unwrap();
                assert_eq!(op.used_prior, *expect_prior, "{label} step {i} used_prior");
                assert_td_out_and_state_bits_eq(&op, &oe, &planned, &eager, &format!("{label} step {i}"));
                assert_td_out_and_state_bits_eq(&oe, &og, &eager, &grad_eager, &format!("{label} grad {i}"));
                assert_td_state_spec(&eager, dev, dt, &format!("{label} step {i}"));
                assert_td_state_spec(&grad_eager, dev, dt, &format!("{label} grad {i}"));
            }
            assert_eq!(
                (planned.scene_cut_count(), eager.scene_cut_count()),
                (usize::from(full_seq), usize::from(full_seq))
            );
            if full_seq && can_decode {
                assert!(
                    planned.plan_replays() >= 1 && eager.plan_replays() == 0,
                    "{label}: expected GPU plan replay on planned vs 0 on eager, refusal={:?}",
                    planned.plan_refusal()
                );
            }
        }

        // Mixed-precision F32 slow-lane memory carry (`memory_horizon_steps > 0`) under F16 inference.
        if dt == DType::F16 {
            let cfg = tiny_disc_cfg([64, 32], 3, 2, 4)
                .with_latent(4, 4)
                .with_pixel_perception(true)
                .with_spd_stem(true)
                .with_memory_channels(8)
                .with_memory_horizon_steps(8);
            let omni = new_perturbed_model(cfg, 991);
            boost_cls_bias(&omni, 1.2);
            let mk_h = |plans: bool| {
                let e = td_eng(clone_latent_on(&omni, &vae_l2, dev, dt), &nms, DEFAULT_IOU_FUSION_ALPHA);
                e.set_plans_enabled(plans);
                e
            };
            let (mut hp, mut he) = (mk_h(true), mk_h(false));
            let (a0, b0) = (hp.reset(&scene[0], 19).unwrap(), he.reset(&scene[0], 19).unwrap());
            assert_td_out_and_state_bits_eq(&a0, &b0, &hp, &he, "gpu F16 slow-lane mem reset");
            assert_td_state_spec(&he, dev, dt, "gpu F16 slow-lane mem reset");
            let (a1, b1) = (
                hp.detect_next(&scene[1], Some(&Action::Discrete(1))).unwrap(),
                he.detect_next(&scene[1], Some(&Action::Discrete(1))).unwrap(),
            );
            assert_td_out_and_state_bits_eq(&a1, &b1, &hp, &he, "gpu F16 slow-lane mem step");
            assert_td_state_spec(&he, dev, dt, "gpu F16 slow-lane mem step");
        }

        // Reliability gating forces eager execution on pixel_perception even with plans enabled.
        let mut rel = td_eng(clone_latent_on(&base_l2, &vae_l2, dev, dt), &nms, DEFAULT_IOU_FUSION_ALPHA)
            .with_reliability_policy(FusionReliabilityPolicy { enabled: true, ..Default::default() });
        let r0 = rel.reset(&scene[0], 19).unwrap();
        let r1 = rel.detect_next(&scene[1], Some(&Action::Discrete(1))).unwrap();
        let r2 = rel.detect_next(&scene[2], None).unwrap();
        assert_eq!((rel.plan_replays(), rel.dynamics_plan_replays()), (0, 0));
        for (step, out) in [r0, r1, r2].iter().enumerate() {
            let unc = out.uncertainty.as_ref().expect("reliability telemetry");
            assert!(unc.reliability.is_finite() && unc.surprise_l1.is_finite(), "gpu {dt:?} rel {step}");
        }
        assert_td_state_spec(&rel, dev, dt, &format!("gpu {dt:?} reliability"));
    }
}
