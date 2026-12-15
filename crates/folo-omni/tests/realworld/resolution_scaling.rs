//! Integration tests for practical resolution scaling in `folo-omni`:
//! - SPD perception stem (`spd_stem = true`) + windowed 2-D RoPE attention (`attn_window > 0`):
//!   finite-difference `grad_check`, `.folo` byte round-trip, decoupled `max_grid_hw`, and
//!   non-square `128x96` inference.
//! - Decoupled pixel-perception + d4 latent-dynamics (`pixel_perception = true`): config
//!   validation at `512x288`, `640x384`, `640x640`, `1280x736`, `[8, 16, 32]` detection strides,
//!   step-0 zero-init invariant, `detect_image` / `forward_vision`, `TemporalDetectEngine`,
//!   `OmniReflexRunner`, and `.folo` byte round-trip.
//! - Arbitrary-resolution `1920x1080` & `1280x720` letterbox/unletterbox streaming in
//!   `FoloOmniModel::detect_image_letterboxed`, `TemporalDetectEngine::with_resize_policy`, and
//!   `OmniReflexRunner::with_resize_policy`.

use crate::common;

use common::{assert_bits_eq, assert_close, map_err, tiny_cfg};
use folo_core::rng::Rng;
use folo_core::testing::{GradCheck, grad_check_with};
use folo_core::{Tensor, no_grad};
use folo_data::world::Action;
use folo_data::{Image, Letterbox, LetterboxOptions, letterbox};
use folo_nn::Module;
use folo_omni::{
    BatchedOmniRolloutEngine, FoloOmniModel, LatentOmniModel, OmniModelConfig, OmniReflexRunner,
    OmniResizePolicy, OmniRolloutEngine, OmniScale, OmniTrainConfig, OmniTrainer, OmniWeightsMeta,
    TemporalDetectEngine, load_omni_weights_from_bytes, write_omni_weights_to_bytes,
};
use folo_vision::nms::{Detection, NmsConfig};
use folo_world::{OdeSolver, SampleConfig, WorldActionConfig, WorldModel, WorldVae, WorldVaeConfig};

fn make_rgb_image(w: u32, h: u32, phase: u32) -> Image {
    let mut data = Vec::with_capacity((w as usize) * (h as usize) * 3);
    for y in 0..h {
        for x in 0..w {
            data.push(((x * 3 + phase * 17) & 0xFF) as u8);
            data.push(((y * 5 + phase * 29) & 0xFF) as u8);
            data.push((((x + y) * 7 + phase * 11) & 0xFF) as u8);
        }
    }
    Image { width: w, height: h, data }
}

fn boost_cls_bias(model: &FoloOmniModel) {
    let _ng = no_grad();
    for nt in model.named_tensors() {
        if nt.name.starts_with("detect_head.cls.") && nt.name.ends_with(".out.bias") {
            let b = Tensor::full(nt.tensor.dims(), 1.5);
            nt.tensor.copy_from(&b).unwrap();
        }
    }
}

fn assert_dets_match_unmapped(
    got: &[Detection],
    raw_on_letterboxed: &[Detection],
    lb: &Letterbox,
    label: &str,
) {
    assert_eq!(got.len(), raw_on_letterboxed.len(), "{label}: detection count mismatch");
    assert!(!got.is_empty(), "{label}: expected non-empty detections to verify coordinate unmapping");
    for (i, (g, r)) in got.iter().zip(raw_on_letterboxed).enumerate() {
        assert_eq!(g.class, r.class, "{label}[{i}]: class mismatch");
        assert!((g.score - r.score).abs() < 1e-6, "{label}[{i}]: score mismatch");
        let want = lb.unmap_xyxy(r.bbox.to_array());
        let actual = g.bbox.to_array();
        for c in 0..4 {
            assert!(
                (actual[c] - want[c]).abs() <= 1e-4,
                "{label}[{i}] coord {c}: got {} != want {} (raw={:?}, lb={lb:?})",
                actual[c],
                want[c],
                r.bbox
            );
        }
        assert!(
            actual[0] >= 0.0
                && actual[1] >= 0.0
                && actual[2] <= lb.orig[0] as f32
                && actual[3] <= lb.orig[1] as f32,
            "{label}[{i}]: unmapped box {actual:?} outside orig {:?}",
            lb.orig
        );
    }
}

#[test]
fn spd_stem_and_windowed_attn_grad_check_roundtrip_and_non_square() {
    // 1. Default config serialization omits the 3 new knobs and legacy JSON deserializes cleanly.
    let legacy_cfg = tiny_cfg(64, 64, 2, 2);
    let legacy_json = serde_json::to_string(&legacy_cfg).unwrap();
    assert!(!legacy_json.contains("spd_stem"));
    assert!(!legacy_json.contains("attn_window"));
    assert!(!legacy_json.contains("pixel_perception"));
    let parsed_legacy: OmniModelConfig = serde_json::from_str(&legacy_json).unwrap();
    assert_eq!(parsed_legacy, legacy_cfg);
    assert!(!parsed_legacy.spd_stem && parsed_legacy.attn_window == 0 && !parsed_legacy.pixel_perception);

    // 2. SPD stem + attn_window=4 decouples max_grid_hw=4 even for 128x96 (128/8=16 > 4!).
    let cfg = tiny_cfg(128, 96, 3, 2).with_spd_stem(true).with_attn_window(4).with_max_grid_hw(4);
    cfg.validate().unwrap();
    assert_eq!(cfg.detection_strides(), [8, 16, 32]);
    assert!(!cfg.same_architecture(&tiny_cfg(128, 96, 3, 2)));

    let model = FoloOmniModel::new(cfg.clone(), &mut Rng::seed(901)).unwrap();
    let names: Vec<String> = model.named_tensors().into_iter().map(|t| t.name).collect();
    assert!(names.iter().any(|n| n == "encoder.stem_spd.conv.weight"));
    assert!(!names.iter().any(|n| n == "encoder.stem_conv.conv.weight"));

    // 3. Non-square 128x96 vision + dynamics inference.
    let mut rng = Rng::seed(902);
    let img_t = Tensor::randn([1, 3, 96, 128], 0.0, 0.5, &mut rng);
    let (head, neck, _) = model.forward_vision(&img_t).unwrap();
    assert_eq!(neck.n3.dims(), &[1, OmniScale::TinyTest.spec().neck[0], 12, 16]);
    assert_eq!(neck.n4.dims(), &[1, OmniScale::TinyTest.spec().neck[1], 6, 8]);
    assert_eq!(neck.n5.dims(), &[1, OmniScale::TinyTest.spec().neck[2], 3, 4]);
    assert_eq!(head.box_raw.dims()[2], 12 * 16 + 6 * 8 + 3 * 4);

    let x_t = Tensor::randn([1, 3, 96, 128], 0.0, 0.5, &mut rng);
    let ctx = Tensor::randn([1, 6, 96, 128], 0.0, 0.5, &mut rng);
    let t = Tensor::from_slice(&[0.25f32], [1]).unwrap();
    let tau = Tensor::zeros([1]);
    let act = Tensor::from_slice(&[1u32, 2], [1, 2]).unwrap();
    let out = model.predict_velocity_omni(&x_t, &ctx, &t, &tau, &act, None, None, true).unwrap();
    assert_eq!(out.velocity.dims(), &[1, 3, 96, 128]);
    let fp = out.future_pyramid.as_ref().unwrap();
    assert_eq!(fp.f3.dims(), neck.n3.dims());
    assert_eq!(fp.f4.dims(), neck.n4.dims());
    assert_eq!(fp.f5.dims(), neck.n5.dims());

    let img_128x96 = make_rgb_image(128, 96, 1);
    let _ = model.detect_image(&img_128x96, &NmsConfig::default(), 0.25).unwrap();

    // 4. `.folo` byte round-trip preserves exact weights and config knobs.
    let meta = OmniWeightsMeta::new(cfg.clone(), OdeSolver::Euler, 2, None).unwrap();
    let bytes = write_omni_weights_to_bytes(&model, &meta, None).unwrap();
    let (loaded, loaded_meta) = load_omni_weights_from_bytes(bytes).unwrap();
    assert_eq!(loaded_meta.model, cfg);
    let (head_a, _, _) = {
        let _ng = no_grad();
        model.forward_vision(&img_t).unwrap()
    };
    let (head_b, _, _) = {
        let _ng = no_grad();
        loaded.forward_vision(&img_t).unwrap()
    };
    assert_bits_eq(&head_a.cls_raw, &head_b.cls_raw, "spd+window roundtrip cls_raw");

    // 5. Finite-difference gradient check on compact 64x32 model with spd_stem + attn_window=4
    // (dynamics bottleneck is 4x8 -> 2 windows horizontally with non-trivial windowing!).
    let gc_cfg = tiny_cfg(64, 32, 2, 1).with_spd_stem(true).with_attn_window(4).with_max_grid_hw(4);
    let gc_model = FoloOmniModel::new(gc_cfg, &mut Rng::seed(903)).unwrap();
    let gx = Tensor::randn([1, 3, 32, 64], 0.0, 0.3, &mut rng);
    let opts = GradCheck { eps: 1e-3, atol: 3e-3, rtol: 3e-2, max_checks: 16, seed: 903 };
    grad_check_with(
        |vs| {
            let (h, _, _) = gc_model.forward_vision(&vs[0]).map_err(|e| map_err("forward_vision", e))?;
            h.cls_raw.square()?.mean_all()
        },
        std::slice::from_ref(&gx),
        &opts,
    )
    .unwrap();

    // 5b. Finite-difference gradient check on `predict_velocity_omni` for 64x32 (`attn_window=4`,
    //     dynamics mid grid is 4x8 -> 2 horizontal windows with both unshifted and shifted layers!).
    let x_t_gc = Tensor::randn([1, 3, 32, 64], 0.0, 0.3, &mut rng);
    let ctx_gc = Tensor::randn([1, 3, 32, 64], 0.0, 0.3, &mut rng);
    let t_gc = Tensor::from_slice(&[0.35f32], [1]).unwrap();
    let tau_gc = Tensor::from_slice(&[0.0f32], [1]).unwrap();
    let act_gc = Tensor::from_slice(&[1u32], [1]).unwrap();
    grad_check_with(
        |vs| {
            let out = gc_model
                .predict_velocity_omni(&vs[0], &ctx_gc, &t_gc, &tau_gc, &act_gc, None, None, true)
                .map_err(|e| map_err("predict_velocity_omni", e))?;
            let fp = out.future_pyramid.as_ref().expect("emit_future");
            out.velocity.square()?.mean_all()?.add(&fp.f3.square()?.mean_all()?)
        },
        std::slice::from_ref(&x_t_gc),
        &opts,
    )
    .unwrap();

    // 5c. `context_len == 1` ignores a caller-supplied `prev_n3` (zero `delta_n3`, matching legacy).
    let bogus_prev = Tensor::ones([1, 1, 1, 1]);
    let pctx_c1 = gc_model.extract_perception_context_with_prev_n3(&ctx_gc, Some(&bogus_prev)).unwrap();
    assert!(pctx_c1.delta_n3.to_vec::<f32>().unwrap().iter().all(|&v| v == 0.0));
}

#[test]
fn latent_d4_pixel_perception_validation_zero_init_detect_and_roundtrip() {
    // 1. Validate practical video resolutions (divisible by 32, NOT requiring % 128!).
    for [w, h] in [[128, 96], [512, 288], [640, 384], [640, 640], [1280, 736]] {
        let cfg = OmniModelConfig::new(
            OmniScale::Nano,
            [w, h],
            4,
            2,
            WorldActionConfig::Discrete { num_actions: 5 },
        )
        .with_latent(4, 4)
        .with_pixel_perception(true)
        .with_spd_stem(true)
        .with_attn_window(8)
        .with_max_grid_hw(8);
        cfg.validate().unwrap_or_else(|e| panic!("expected {w}x{h} to validate, got {e}"));
        assert_eq!(cfg.detection_strides(), [8, 16, 32]);
        assert_eq!(cfg.operating_size(), [w / 4, h / 4]);
        assert_eq!(cfg.perception_in_channels(), 3);
    }

    // Reject invalid combinations.
    assert!(tiny_cfg(128, 96, 2, 2).with_pixel_perception(true).validate().is_err());
    assert!(tiny_cfg(128, 96, 2, 2).with_latent(4, 8).with_pixel_perception(true).validate().is_err());
    assert!(tiny_cfg(100, 96, 2, 2).with_latent(4, 4).with_pixel_perception(true).validate().is_err());

    // 2. Build LatentOmniModel at 128x96 (latent 32x24 -> NOT divisible by 32, unlocked by pixel_perception!).
    let cfg = tiny_cfg(128, 96, 3, 2)
        .with_latent(4, 4)
        .with_pixel_perception(true)
        .with_spd_stem(true)
        .with_attn_window(4)
        .with_max_grid_hw(4)
        .with_memory_channels(4);
    let omni = FoloOmniModel::new(cfg.clone(), &mut Rng::seed(911)).unwrap();
    let vae =
        WorldVae::new(WorldVaeConfig::new(4, 4).with_base_channels(16).with_groups(8), &mut Rng::seed(912))
            .unwrap();
    let latent_model = LatentOmniModel::new(omni, vae).unwrap();
    assert_eq!(latent_model.omni().detect_head.strides, [8, 16, 32]);

    // 3. Step-0 zero-init invariant: spatial_delta == 0, cond_delta == 0, and x1_hat == (1 - tau) * c_last.
    let mut rng = Rng::seed(913);
    let rgb_ctx = Tensor::randn([1, 6, 96, 128], 0.0, 0.5, &mut rng);
    let pctx = latent_model.omni().extract_perception_context(&rgb_ctx).unwrap();
    let (sp_delta, cd_delta) = latent_model.omni().object_prior.as_ref().unwrap().forward(&pctx).unwrap();
    assert_eq!(sp_delta.dims(), &[1, OmniScale::TinyTest.spec().dynamics[3], 3, 4]); // H/32 x W/32
    assert!(sp_delta.to_vec::<f32>().unwrap().iter().all(|&v| v == 0.0));
    assert!(cd_delta.to_vec::<f32>().unwrap().iter().all(|&v| v == 0.0));

    let z_t = Tensor::randn([1, 4, 24, 32], 0.0, 0.5, &mut rng);
    let z_ctx = Tensor::randn([1, 8, 24, 32], 0.0, 0.5, &mut rng);
    let t_val = 0.3f32;
    let tau_val = 0.1f32;
    let t = Tensor::from_slice(&[t_val], [1]).unwrap();
    let tau = Tensor::from_slice(&[tau_val], [1]).unwrap();
    let act = Tensor::from_slice(&[0u32, 1], [1, 2]).unwrap();
    let vel_out = latent_model
        .omni()
        .predict_velocity_omni(&z_t, &z_ctx, &t, &tau, &act, None, Some(&pctx), true)
        .unwrap();
    let c_last = z_ctx.narrow(1, 4, 4).unwrap();
    let x1_hat = z_t.add(&vel_out.velocity.mul_scalar(1.0 - t_val).unwrap()).unwrap();
    let expected_x1 = c_last.mul_scalar(1.0 - tau_val).unwrap();
    assert_close(&x1_hat, &expected_x1, 1e-5, 1e-5, "step-0 zero-init x1_hat");

    // FuturePyramid from d3 (3x4) upsamples to pixel-space {f3: 12x16, f4: 6x8, f5: 3x4}.
    let fp = vel_out.future_pyramid.as_ref().unwrap();
    let spec = OmniScale::TinyTest.spec();
    assert_eq!(fp.f3.dims(), &[1, spec.neck[0], 12, 16]);
    assert_eq!(fp.f4.dims(), &[1, spec.neck[1], 6, 8]);
    assert_eq!(fp.f5.dims(), &[1, spec.neck[2], 3, 4]);

    // 4. LatentOmniModel::forward_vision, detect_image, WorldModel::predict_velocity, engines.
    let rgb = Tensor::randn([1, 3, 96, 128], 0.0, 0.5, &mut rng);
    let (vh, vneck, _) = latent_model.forward_vision(&rgb).unwrap();
    assert_eq!(vneck.n3.dims(), &[1, spec.neck[0], 12, 16]);
    assert_eq!(vh.box_raw.dims()[2], 12 * 16 + 6 * 8 + 3 * 4);

    let img = make_rgb_image(128, 96, 2);
    let nms = NmsConfig { conf: 0.05, iou: 0.5, max_det: 16, ..NmsConfig::default() };
    let dets_l = latent_model.detect_image(&img, &nms, 0.25).unwrap();
    let dets_p = latent_model.omni().detect_image(&img, &nms, 0.25).unwrap();
    assert_eq!(dets_l.len(), dets_p.len());

    let wm_out = latent_model.predict_velocity(&z_t, &z_ctx, &t, &tau, &act).unwrap();
    assert_eq!(wm_out.velocity.dims(), &[1, 4, 24, 32]);

    // 5. `.folo` byte round-trip of pixel_perception FoloOmniModel.
    let meta = OmniWeightsMeta::new(cfg.clone(), OdeSolver::Euler, 2, None).unwrap();
    let bytes = write_omni_weights_to_bytes(latent_model.omni(), &meta, None).unwrap();
    let (reloaded, reloaded_meta) = load_omni_weights_from_bytes(bytes).unwrap();
    assert_eq!(reloaded_meta.model, cfg);
    assert!(reloaded.config().pixel_perception);
    let (rh, _, _) = {
        let _ng = no_grad();
        reloaded.forward_vision(&rgb).unwrap()
    };
    let (oh, _, _) = {
        let _ng = no_grad();
        latent_model.omni().forward_vision(&rgb).unwrap()
    };
    assert_bits_eq(&oh.cls_raw, &rh.cls_raw, "pixel_perception roundtrip cls_raw");

    // 6. Engines over decoupled `pixel_perception = true` `LatentOmniModel`:
    //    `detect_image_letterboxed`, `OmniReflexRunner`, `OmniRolloutEngine::step`,
    //    `BatchedOmniRolloutEngine::step_batch` (both broadcast_root and non-broadcast paths!),
    //    and `TemporalDetectEngine` (`reset`, `detect_next`, `anticipate`).
    let img_1080 = make_rgb_image(320, 180, 5);
    let _ = latent_model.detect_image_letterboxed(&img_1080, &nms, 0.25).unwrap();

    // Direct `FoloOmniModel::predict_velocity_omni(..., cached_ctx=None)` must fail with a clear guard.
    assert!(
        latent_model.omni().predict_velocity_omni(&z_t, &z_ctx, &t, &tau, &act, None, None, false).is_err()
    );

    let mut reflex = OmniReflexRunner::new(nms.clone(), 0.25).unwrap();
    let rout = reflex.step(&latent_model, None, &img).unwrap();
    assert_eq!(rout.frame_index, 0);

    let scfg = SampleConfig::new(OdeSolver::Euler, 1).with_deterministic_init(true);
    let img2 = make_rgb_image(128, 96, 3);
    let mut r_eng = OmniRolloutEngine::new(
        LatentOmniModel::new(
            latent_model.omni().clone_weights().unwrap(),
            WorldVae::new(
                WorldVaeConfig::new(4, 4).with_base_channels(16).with_groups(8),
                &mut Rng::seed(912),
            )
            .unwrap(),
        )
        .unwrap(),
        scfg,
        42,
    )
    .unwrap();
    r_eng.reset_frames(&[img.clone(), img2.clone()], Some(42)).unwrap();
    let r_step = r_eng.step(&Action::Discrete(1)).unwrap();
    assert_eq!(r_step.frame.dims(), &[1, 3, 96, 128]);
    assert!(r_step.future_pyramid.is_some());

    // Batched rollout: both `broadcast_root` (step 0) and non-broadcast (step 1) must decode
    // perception through RGB (`extract_perception_context_for_model`) without channel mismatch!
    let mut b_eng = BatchedOmniRolloutEngine::new(
        LatentOmniModel::new(
            latent_model.omni().clone_weights().unwrap(),
            WorldVae::new(
                WorldVaeConfig::new(4, 4).with_base_channels(16).with_groups(8),
                &mut Rng::seed(912),
            )
            .unwrap(),
        )
        .unwrap(),
        scfg,
        2,
        42,
    )
    .unwrap();
    b_eng.reset_from_rollout_state(r_eng.state()).unwrap();
    let bs0 = b_eng.step_batch(&[Action::Discrete(0), Action::Discrete(1)]).unwrap();
    assert_eq!(bs0.step, 2);
    let bs1 = b_eng.step_batch(&[Action::Discrete(1), Action::Discrete(0)]).unwrap();
    assert_eq!(bs1.step, 3);

    let mut tde = TemporalDetectEngine::new(latent_model, nms, 0.25).unwrap();
    let out0 = tde.reset(&img, 42).unwrap();
    assert_eq!(out0.frame_index, 0);
    let out1 = tde.detect_next(&img2, Some(&Action::Discrete(1))).unwrap();
    assert_eq!(out1.frame_index, 1);
    assert!(out1.used_prior);
    let ant = tde.anticipate(&[Action::Discrete(0), Action::Discrete(1)]).unwrap();
    assert_eq!(ant.len(), 2);

    // 7. Latent trainer guards for `pixel_perception = true`: rejects `obj_flow_weight > 0` /
    //    `future_feat_weight > 0` and succeeds cleanly for `WorldSelfSupervised` with
    //    `object_prior = false, obj_flow_weight = 0, future_feat_weight = 0`.
    let ds_dir = folo_test_support::TestDir::new("res-scaling-latent-pp");
    folo_data::world::write_world_synth(
        &folo_data::world::WorldSynthConfig {
            environment: "arena".into(),
            episodes: 1,
            val_fraction: 0.0,
            resolution: [128, 96],
            max_steps: 3,
            seed: 915,
            include_boxes: false,
            ..folo_data::world::WorldSynthConfig::default()
        },
        ds_dir.path(),
    )
    .unwrap();
    let train_ds: std::sync::Arc<dyn folo_data::world::WorldDataset> =
        std::sync::Arc::new(folo_data::world::open_world(ds_dir.path()).unwrap().train);
    let pp_ws_cfg = OmniModelConfig::new(
        OmniScale::TinyTest,
        [128, 96],
        4,
        2,
        WorldActionConfig::Discrete { num_actions: 9 },
    )
    .with_latent(4, 4)
    .with_pixel_perception(true)
    .with_object_prior(false)
    .with_spd_stem(true)
    .with_attn_window(4)
    .with_max_grid_hw(4);
    let vae_cfg = WorldVaeConfig::new(4, 4).with_base_channels(16).with_groups(8);
    let vae_tr = WorldVae::new(vae_cfg.clone(), &mut Rng::seed(916)).unwrap();
    let bad_tcfg = OmniTrainConfig {
        mode: folo_api::OmniTrainMode::WorldSelfSupervised,
        epochs: 1,
        batch_size: 1,
        use_ema: false,
        val_every: 0,
        terminal_oversample: 1,
        sample: scfg,
        ..OmniTrainConfig::default()
    };
    // Default objective has obj_flow_weight > 0 and future_feat_weight > 0 -> must reject cleanly.
    assert!(
        OmniTrainer::new_latent(
            FoloOmniModel::new(pp_ws_cfg.clone(), &mut Rng::seed(917)).unwrap(),
            WorldVae::new(vae_cfg, &mut Rng::seed(916)).unwrap(),
            train_ds.clone(),
            None,
            bad_tcfg.clone(),
            None,
        )
        .is_err()
    );
    let mut ok_tcfg = bad_tcfg;
    ok_tcfg.objective.obj_flow_weight = 0.0;
    ok_tcfg.objective.future_feat_weight = 0.0;
    ok_tcfg.objective.perceptual_loss_weight = 0.0;
    let mut tr = OmniTrainer::new_latent(
        FoloOmniModel::new(pp_ws_cfg, &mut Rng::seed(917)).unwrap(),
        vae_tr,
        train_ds,
        None,
        ok_tcfg,
        None,
    )
    .unwrap();
    let step_sum = tr.run_steps(1, None, None).unwrap();
    assert_eq!(step_sum.steps_completed, 1);
    assert!(step_sum.final_train_loss.total.is_finite());
}

#[test]
fn letterbox_unletterbox_streaming_1080p_and_720p_coordinate_roundtrip() {
    // Use compact 128x96 model with SPD stem + boosted class bias so detections are guaranteed non-empty.
    let cfg = tiny_cfg(128, 96, 2, 2).with_spd_stem(true).with_attn_window(4).with_max_grid_hw(4);
    let model = FoloOmniModel::new(cfg.clone(), &mut Rng::seed(921)).unwrap();
    boost_cls_bias(&model);
    let nms = NmsConfig { conf: 0.1, iou: 0.5, max_det: 12, ..NmsConfig::default() };

    let img_1080 = make_rgb_image(1920, 1080, 1);
    let img_720 = make_rgb_image(1280, 720, 2);
    let (lb_img_1080, lb_1080) = letterbox(&img_1080, 128, 96, &LetterboxOptions::default());
    let (lb_img_720, lb_720) = letterbox(&img_720, 128, 96, &LetterboxOptions::default());
    // 16:9 inside 128x96 (4:3) -> resized to 128x72 with pad_y = 12 (no aspect distortion!).
    assert_eq!(lb_1080.resized, [128, 72]);
    assert_eq!(lb_1080.pad, [0.0, 12.0]);
    assert_eq!(lb_720.resized, [128, 72]);
    assert_eq!(lb_720.pad, [0.0, 12.0]);

    // 1. Direct FoloOmniModel::detect_image_letterboxed matches manual letterbox + unmap_xyxy.
    let raw_1080 = model.detect_image(&lb_img_1080, &nms, 0.25).unwrap();
    let mapped_1080 = model.detect_image_letterboxed(&img_1080, &nms, 0.25).unwrap();
    assert_dets_match_unmapped(&mapped_1080, &raw_1080, &lb_1080, "detect_image_letterboxed 1080p");

    // 2. OmniReflexRunner: Strict rejects 1080p/720p; Letterbox accepts both and unmaps accurately;
    // Stretch also accepts and stays within source bounds.
    let mut reflex_strict = OmniReflexRunner::new(nms.clone(), 0.25).unwrap();
    assert_eq!(reflex_strict.resize_policy(), OmniResizePolicy::Strict);
    assert!(reflex_strict.step(&model, None, &img_1080).is_err());

    let mut reflex_lb =
        OmniReflexRunner::new(nms.clone(), 0.25).unwrap().with_resize_policy(OmniResizePolicy::Letterbox);
    let r_out0 = reflex_lb.step(&model, None, &img_1080).unwrap();
    assert_dets_match_unmapped(&r_out0.detections, &raw_1080, &lb_1080, "reflex 1080p");

    let raw_720 = model.detect_image(&lb_img_720, &nms, 0.25).unwrap();
    let r_out1 = reflex_lb.step(&model, None, &img_720).unwrap();
    assert_dets_match_unmapped(&r_out1.detections, &raw_720, &lb_720, "reflex 720p");

    let mut reflex_stretch =
        OmniReflexRunner::new(nms.clone(), 0.25).unwrap().with_resize_policy(OmniResizePolicy::Stretch);
    let r_str = reflex_stretch.step(&model, None, &img_720).unwrap();
    let raw_str_720 = model.detect_image(&folo_data::resize::resize(&img_720, 128, 96), &nms, 0.25).unwrap();
    let lb_str_720 = Letterbox {
        orig: [1280, 720],
        resized: [128, 96],
        out: [128, 96],
        ratio: [128.0 / 1280.0, 96.0 / 720.0],
        pad: [0.0, 0.0],
    };
    assert_dets_match_unmapped(&r_str.detections, &raw_str_720, &lb_str_720, "reflex stretch 720p exact");

    // 3. TemporalDetectEngine: Strict rejects 1080p; Letterbox accepts 1080p + 720p and unmaps
    // BOTH `detections` and `anticipated_detections` (plus `anticipate()`) exactly!
    let model_ref = model.clone_weights().unwrap();
    let mut tde_strict =
        TemporalDetectEngine::new(model.clone_weights().unwrap(), nms.clone(), 0.25).unwrap();
    assert!(tde_strict.reset(&img_1080, 77).is_err());

    let mut tde_raw = TemporalDetectEngine::new(model_ref, nms.clone(), 0.25).unwrap();
    let raw_t0 = tde_raw.reset(&lb_img_1080, 77).unwrap();
    let raw_t1 = tde_raw.detect_next(&lb_img_720, Some(&Action::Discrete(1))).unwrap();
    let raw_ant = tde_raw.anticipate(&[Action::Discrete(2)]).unwrap();

    let mut tde_lb =
        TemporalDetectEngine::new(model, nms, 0.25).unwrap().with_resize_policy(OmniResizePolicy::Letterbox);
    let lb_t0 = tde_lb.reset(&img_1080, 77).unwrap();
    assert_dets_match_unmapped(&lb_t0.detections, &raw_t0.detections, &lb_1080, "tde reset dets 1080p");
    assert_dets_match_unmapped(
        &lb_t0.anticipated_detections,
        &raw_t0.anticipated_detections,
        &lb_1080,
        "tde reset anticipated 1080p",
    );

    let lb_t1 = tde_lb.detect_next(&img_720, Some(&Action::Discrete(1))).unwrap();
    assert_dets_match_unmapped(&lb_t1.detections, &raw_t1.detections, &lb_720, "tde next dets 720p");
    assert_dets_match_unmapped(
        &lb_t1.anticipated_detections,
        &raw_t1.anticipated_detections,
        &lb_720,
        "tde next anticipated 720p",
    );

    let lb_ant = tde_lb.anticipate(&[Action::Discrete(2)]).unwrap();
    assert_dets_match_unmapped(&lb_ant[0].detections, &raw_ant[0].detections, &lb_720, "tde anticipate 720p");

    // Mid-stream transition back to native model resolution (128x96) must clear `last_letterbox` (`None`).
    let native_img = make_rgb_image(128, 96, 9);
    let raw_t2 = tde_raw.detect_next(&native_img, Some(&Action::Discrete(0))).unwrap();
    let lb_t2 = tde_lb.detect_next(&native_img, Some(&Action::Discrete(0))).unwrap();
    assert_eq!(lb_t2.detections.len(), raw_t2.detections.len());
    for (g, r) in lb_t2.detections.iter().zip(&raw_t2.detections) {
        assert!((g.bbox.x1 - r.bbox.x1).abs() < 1e-4 && (g.bbox.y2 - r.bbox.y2).abs() < 1e-4);
    }
    let raw_ant2 = tde_raw.anticipate(&[Action::Discrete(1)]).unwrap();
    let lb_ant2 = tde_lb.anticipate(&[Action::Discrete(1)]).unwrap();
    assert_eq!(lb_ant2[0].detections.len(), raw_ant2[0].detections.len());
}
