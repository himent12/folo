//! Integration tests for practical resolution scaling in `folo-omni`:
//! SPD perception stem + windowed 2-D RoPE attention, decoupled pixel-perception + d4 latent
//! dynamics, and 1080p/720p letterbox/unletterbox streaming.

use std::sync::Arc;

use crate::common::*;
use folo_core::rng::Rng;
use folo_core::testing::{GradCheck, grad_check_with};
use folo_core::{Tensor, no_grad};
use folo_data::world::{Action, WorldDataset};
use folo_data::{Image, Letterbox, LetterboxOptions, letterbox};
use folo_nn::Module;
use folo_omni::{
    LatentOmniModel, OmniModelConfig, OmniReflexRunner, OmniResizePolicy, OmniScale, OmniTrainConfig,
    OmniTrainer,
};
use folo_test_support::TestDir;
use folo_vision::nms::{Detection, NmsConfig};
use folo_world::{OdeSolver, WorldActionConfig, WorldModel, WorldVae, WorldVaeConfig};

fn make_rgb_image(w: u32, h: u32, phase: u32) -> Image {
    let mut data = Vec::with_capacity((w as usize) * (h as usize) * 3);
    for y in 0..h {
        for x in 0..w {
            data.extend_from_slice(&[
                ((x * 3 + phase * 17) & 0xFF) as u8,
                ((y * 5 + phase * 29) & 0xFF) as u8,
                (((x + y) * 7 + phase * 11) & 0xFF) as u8,
            ]);
        }
    }
    Image { width: w, height: h, data }
}

fn assert_dets_match_unmapped(got: &[Detection], raw: &[Detection], lb: &Letterbox, label: &str) {
    assert_eq!(got.len(), raw.len(), "{label}: count mismatch");
    assert!(!got.is_empty(), "{label}: expected non-empty detections");
    for (i, (g, r)) in got.iter().zip(raw).enumerate() {
        assert!(g.class == r.class && (g.score - r.score).abs() < 1e-6);
        let (want, actual) = (lb.unmap_xyxy(r.bbox.to_array()), g.bbox.to_array());
        assert!(
            actual.iter().zip(&want).all(|(a, b)| (a - b).abs() <= 1e-4),
            "{label}[{i}]: {actual:?} vs {want:?}"
        );
        assert!(
            actual[0] >= 0.0
                && actual[1] >= 0.0
                && actual[2] <= lb.orig[0] as f32
                && actual[3] <= lb.orig[1] as f32
        );
    }
}

#[test]
fn spd_stem_and_windowed_attn_grad_check_roundtrip_and_non_square() {
    let legacy_cfg = tiny_cfg(64, 64, 2, 2);
    assert_json_omits_and_roundtrips(&legacy_cfg, &["spd_stem", "attn_window", "pixel_perception"]);
    assert!(!legacy_cfg.spd_stem && legacy_cfg.attn_window == 0 && !legacy_cfg.pixel_perception);

    let cfg = tiny_cfg(128, 96, 3, 2).with_spd_stem(true).with_attn_window(4).with_max_grid_hw(4);
    cfg.validate().unwrap();
    assert!(cfg.detection_strides() == [8, 16, 32] && !cfg.same_architecture(&tiny_cfg(128, 96, 3, 2)));

    let model = new_model(cfg.clone(), 901);
    let names: Vec<String> = model.named_tensors().into_iter().map(|t| t.name).collect();
    assert!(
        names.iter().any(|n| n == "encoder.stem_spd.conv.weight")
            && !names.iter().any(|n| n == "encoder.stem_conv.conv.weight")
    );

    let mut rng = Rng::seed(902);
    let img_t = Tensor::randn([1, 3, 96, 128], 0.0, 0.5, &mut rng);
    let (head, neck, _) = model.forward_vision(&img_t).unwrap();
    let spec = OmniScale::TinyTest.spec();
    assert_eq!(
        (neck.n3.dims(), neck.n4.dims(), neck.n5.dims()),
        (&[1, spec.neck[0], 12, 16][..], &[1, spec.neck[1], 6, 8][..], &[1, spec.neck[2], 3, 4][..])
    );
    assert_eq!(head.box_raw.dims()[2], 12 * 16 + 6 * 8 + 3 * 4);

    let (x_t, ctx) = (
        Tensor::randn([1, 3, 96, 128], 0.0, 0.5, &mut rng),
        Tensor::randn([1, 6, 96, 128], 0.0, 0.5, &mut rng),
    );
    let out = model
        .predict_velocity_omni(
            &x_t,
            &ctx,
            &Tensor::from_slice(&[0.25f32], [1]).unwrap(),
            &Tensor::zeros([1]),
            &Tensor::from_slice(&[1u32, 2], [1, 2]).unwrap(),
            None,
            None,
            true,
        )
        .unwrap();
    let fp = out.future_pyramid.as_ref().unwrap();
    assert_eq!(
        (out.velocity.dims(), fp.f3.dims(), fp.f4.dims(), fp.f5.dims()),
        (&[1, 3, 96, 128][..], neck.n3.dims(), neck.n4.dims(), neck.n5.dims())
    );
    let _ = model.detect_image(&make_rgb_image(128, 96, 1), &NmsConfig::default(), 0.25).unwrap();

    let (loaded, loaded_meta) = roundtrip_omni_bytes(&model, OdeSolver::Euler, 2, None);
    assert_eq!(loaded_meta.model, cfg);
    {
        let _ng = no_grad();
        assert_bits_eq(
            &model.forward_vision(&img_t).unwrap().0.cls_raw,
            &loaded.forward_vision(&img_t).unwrap().0.cls_raw,
            "spd+window roundtrip",
        );
    }

    let gc_model =
        new_model(tiny_cfg(64, 32, 2, 1).with_spd_stem(true).with_attn_window(4).with_max_grid_hw(4), 903);
    let opts = GradCheck { eps: 1e-3, atol: 3e-3, rtol: 3e-2, max_checks: 16, seed: 903 };
    let gx = Tensor::randn([1, 3, 32, 64], 0.0, 0.3, &mut rng);
    grad_check_with(
        |vs| {
            gc_model
                .forward_vision(&vs[0])
                .map_err(|e| map_err("forward_vision", e))?
                .0
                .cls_raw
                .square()?
                .mean_all()
        },
        std::slice::from_ref(&gx),
        &opts,
    )
    .unwrap();

    let (x_t_gc, ctx_gc) = (
        Tensor::randn([1, 3, 32, 64], 0.0, 0.3, &mut rng),
        Tensor::randn([1, 3, 32, 64], 0.0, 0.3, &mut rng),
    );
    let (t_gc, tau_gc, act_gc) = (
        Tensor::from_slice(&[0.35f32], [1]).unwrap(),
        Tensor::zeros([1]),
        Tensor::from_slice(&[1u32], [1]).unwrap(),
    );
    grad_check_with(
        |vs| {
            let out = gc_model
                .predict_velocity_omni(&vs[0], &ctx_gc, &t_gc, &tau_gc, &act_gc, None, None, true)
                .map_err(|e| map_err("predict_velocity_omni", e))?;
            out.velocity
                .square()?
                .mean_all()?
                .add(&out.future_pyramid.as_ref().unwrap().f3.square()?.mean_all()?)
        },
        std::slice::from_ref(&x_t_gc),
        &opts,
    )
    .unwrap();

    let pctx_c1 =
        gc_model.extract_perception_context_with_prev_n3(&ctx_gc, Some(&Tensor::ones([1, 1, 1, 1]))).unwrap();
    assert!(to_cpu_f32(&pctx_c1.delta_n3).iter().all(|&v| v == 0.0));
}

#[test]
fn latent_d4_pixel_perception_validation_zero_init_detect_and_roundtrip() {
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
        cfg.validate().unwrap();
        assert_eq!(
            (cfg.detection_strides(), cfg.operating_size(), cfg.perception_in_channels()),
            ([8, 16, 32], [w / 4, h / 4], 3)
        );
    }
    for bad in [
        tiny_cfg(128, 96, 2, 2).with_pixel_perception(true),
        tiny_cfg(128, 96, 2, 2).with_latent(4, 8).with_pixel_perception(true),
        tiny_cfg(100, 96, 2, 2).with_latent(4, 4).with_pixel_perception(true),
    ] {
        assert!(bad.validate().is_err());
    }

    let cfg = tiny_cfg(128, 96, 3, 2)
        .with_latent(4, 4)
        .with_pixel_perception(true)
        .with_spd_stem(true)
        .with_attn_window(4)
        .with_max_grid_hw(4)
        .with_memory_channels(4);
    let make_vae = || {
        WorldVae::new(WorldVaeConfig::new(4, 4).with_base_channels(16).with_groups(8), &mut Rng::seed(912))
            .unwrap()
    };
    let latent_model = LatentOmniModel::new(new_model(cfg.clone(), 911), make_vae()).unwrap();
    assert_eq!(latent_model.omni().detect_head.strides, [8, 16, 32]);

    let mut rng = Rng::seed(913);
    let pctx = latent_model
        .omni()
        .extract_perception_context(&Tensor::randn([1, 6, 96, 128], 0.0, 0.5, &mut rng))
        .unwrap();
    let (sp_delta, cd_delta) = latent_model.omni().object_prior.as_ref().unwrap().forward(&pctx).unwrap();
    let spec = OmniScale::TinyTest.spec();
    assert!(
        sp_delta.dims() == [1, spec.dynamics[3], 3, 4]
            && to_cpu_f32(&sp_delta).iter().all(|&v| v == 0.0)
            && to_cpu_f32(&cd_delta).iter().all(|&v| v == 0.0)
    );

    let (z_t, z_ctx) = (
        Tensor::randn([1, 4, 24, 32], 0.0, 0.5, &mut rng),
        Tensor::randn([1, 8, 24, 32], 0.0, 0.5, &mut rng),
    );
    let (t, tau, act) = (
        Tensor::from_slice(&[0.3f32], [1]).unwrap(),
        Tensor::from_slice(&[0.1f32], [1]).unwrap(),
        Tensor::from_slice(&[0u32, 1], [1, 2]).unwrap(),
    );
    let vel_out = latent_model
        .omni()
        .predict_velocity_omni(&z_t, &z_ctx, &t, &tau, &act, None, Some(&pctx), true)
        .unwrap();
    let x1_hat = z_t.add(&vel_out.velocity.mul_scalar(0.7).unwrap()).unwrap();
    assert_close(
        &x1_hat,
        &z_ctx.narrow(1, 4, 4).unwrap().mul_scalar(0.9).unwrap(),
        1e-5,
        1e-5,
        "step-0 zero-init",
    );
    let fp = vel_out.future_pyramid.as_ref().unwrap();
    assert_eq!(
        (fp.f3.dims(), fp.f4.dims(), fp.f5.dims()),
        (&[1, spec.neck[0], 12, 16][..], &[1, spec.neck[1], 6, 8][..], &[1, spec.neck[2], 3, 4][..])
    );

    let rgb = Tensor::randn([1, 3, 96, 128], 0.0, 0.5, &mut rng);
    let (vh, vneck, _) = latent_model.forward_vision(&rgb).unwrap();
    assert_eq!(
        (vneck.n3.dims(), vh.box_raw.dims()[2]),
        (&[1, spec.neck[0], 12, 16][..], 12 * 16 + 6 * 8 + 3 * 4)
    );

    let (img, img2) = (make_rgb_image(128, 96, 2), make_rgb_image(128, 96, 3));
    let nms = NmsConfig { conf: 0.05, iou: 0.5, max_det: 16, ..NmsConfig::default() };
    assert_eq!(
        latent_model.detect_image(&img, &nms, 0.25).unwrap().len(),
        latent_model.omni().detect_image(&img, &nms, 0.25).unwrap().len()
    );
    assert_eq!(
        latent_model.predict_velocity(&z_t, &z_ctx, &t, &tau, &act).unwrap().velocity.dims(),
        &[1, 4, 24, 32]
    );

    let (reloaded, reloaded_meta) = roundtrip_omni_bytes(latent_model.omni(), OdeSolver::Euler, 2, None);
    assert!(reloaded_meta.model == cfg && reloaded.config().pixel_perception);
    {
        let _ng = no_grad();
        assert_bits_eq(
            &latent_model.omni().forward_vision(&rgb).unwrap().0.cls_raw,
            &reloaded.forward_vision(&rgb).unwrap().0.cls_raw,
            "pp roundtrip",
        );
    }

    let _ = latent_model.detect_image_letterboxed(&make_rgb_image(320, 180, 5), &nms, 0.25).unwrap();
    assert!(
        latent_model.omni().predict_velocity_omni(&z_t, &z_ctx, &t, &tau, &act, None, None, false).is_err()
    );

    let mut reflex = OmniReflexRunner::new(nms.clone(), 0.25).unwrap();
    assert_eq!(reflex.step(&latent_model, None, &img).unwrap().frame_index, 0);

    let scfg = sample_euler(1, true);
    let clone_latent =
        || LatentOmniModel::new(latent_model.omni().clone_weights().unwrap(), make_vae()).unwrap();
    let mut r_eng = rollout_reset(clone_latent(), &[img.clone(), img2.clone()], 1, true, 42);
    let r_step = r_eng.step(&Action::Discrete(1)).unwrap();
    assert!(r_step.frame.dims() == [1, 3, 96, 128] && r_step.future_pyramid.is_some());

    let mut b_eng = batched_eng(clone_latent(), 2, 1, true, 42);
    b_eng.reset_from_rollout_state(r_eng.state()).unwrap();
    assert_eq!(b_eng.step_batch(&disc_acts(&[0, 1])).unwrap().step, 2);
    assert_eq!(b_eng.step_batch(&disc_acts(&[1, 0])).unwrap().step, 3);

    let mut tde = td_eng(latent_model, &nms, 0.25);
    assert_eq!(tde.reset(&img, 42).unwrap().frame_index, 0);
    let out1 = tde.detect_next(&img2, Some(&Action::Discrete(1))).unwrap();
    assert!(out1.frame_index == 1 && out1.used_prior);
    assert_eq!(tde.anticipate(&disc_acts(&[0, 1])).unwrap().len(), 2);

    let ds_dir = TestDir::new("res-scaling-latent-pp");
    let train_ds: Arc<dyn WorldDataset> =
        Arc::new(write_arena(&ds_dir, 1, 0.0, [128, 96], 3, false, 915).train);
    let pp_ws_cfg = tiny_disc_cfg([128, 96], 4, 2, 9)
        .with_latent(4, 4)
        .with_pixel_perception(true)
        .with_object_prior(false)
        .with_spd_stem(true)
        .with_attn_window(4)
        .with_max_grid_hw(4);
    let vae_cfg = WorldVaeConfig::new(4, 4).with_base_channels(16).with_groups(8);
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
    assert!(
        OmniTrainer::new_latent(
            new_model(pp_ws_cfg.clone(), 917),
            WorldVae::new(vae_cfg.clone(), &mut Rng::seed(916)).unwrap(),
            train_ds.clone(),
            None,
            bad_tcfg.clone(),
            None
        )
        .is_err()
    );
    let mut ok_tcfg = bad_tcfg;
    (
        ok_tcfg.objective.obj_flow_weight,
        ok_tcfg.objective.future_feat_weight,
        ok_tcfg.objective.perceptual_loss_weight,
    ) = (0.0, 0.0, 0.0);
    let mut tr = OmniTrainer::new_latent(
        new_model(pp_ws_cfg, 917),
        WorldVae::new(vae_cfg, &mut Rng::seed(916)).unwrap(),
        train_ds,
        None,
        ok_tcfg,
        None,
    )
    .unwrap();
    let step_sum = tr.run_steps(1, None, None).unwrap();
    assert!(step_sum.steps_completed == 1 && step_sum.final_train_loss.total.is_finite());
}

#[test]
fn letterbox_unletterbox_streaming_1080p_and_720p_coordinate_roundtrip() {
    let model =
        new_model(tiny_cfg(128, 96, 2, 2).with_spd_stem(true).with_attn_window(4).with_max_grid_hw(4), 921);
    boost_cls_bias(&model, 1.5);
    let nms = NmsConfig { conf: 0.1, iou: 0.5, max_det: 12, ..NmsConfig::default() };

    let (img_1080, img_720) = (make_rgb_image(1920, 1080, 1), make_rgb_image(1280, 720, 2));
    let (lb_img_1080, lb_1080) = letterbox(&img_1080, 128, 96, &LetterboxOptions::default());
    let (lb_img_720, lb_720) = letterbox(&img_720, 128, 96, &LetterboxOptions::default());
    assert_eq!(
        (lb_1080.resized, lb_1080.pad, lb_720.resized, lb_720.pad),
        ([128, 72], [0.0, 12.0], [128, 72], [0.0, 12.0])
    );

    let raw_1080 = model.detect_image(&lb_img_1080, &nms, 0.25).unwrap();
    assert_dets_match_unmapped(
        &model.detect_image_letterboxed(&img_1080, &nms, 0.25).unwrap(),
        &raw_1080,
        &lb_1080,
        "detect_image_letterboxed",
    );

    let mut reflex_strict = OmniReflexRunner::new(nms.clone(), 0.25).unwrap();
    assert!(
        reflex_strict.resize_policy() == OmniResizePolicy::Strict
            && reflex_strict.step(&model, None, &img_1080).is_err()
    );

    let mut reflex_lb =
        OmniReflexRunner::new(nms.clone(), 0.25).unwrap().with_resize_policy(OmniResizePolicy::Letterbox);
    assert_dets_match_unmapped(
        &reflex_lb.step(&model, None, &img_1080).unwrap().detections,
        &raw_1080,
        &lb_1080,
        "reflex 1080p",
    );
    let raw_720 = model.detect_image(&lb_img_720, &nms, 0.25).unwrap();
    assert_dets_match_unmapped(
        &reflex_lb.step(&model, None, &img_720).unwrap().detections,
        &raw_720,
        &lb_720,
        "reflex 720p",
    );

    let mut reflex_str =
        OmniReflexRunner::new(nms.clone(), 0.25).unwrap().with_resize_policy(OmniResizePolicy::Stretch);
    let raw_str_720 = model.detect_image(&folo_data::resize::resize(&img_720, 128, 96), &nms, 0.25).unwrap();
    let lb_str_720 = Letterbox {
        orig: [1280, 720],
        resized: [128, 96],
        out: [128, 96],
        ratio: [128.0 / 1280.0, 96.0 / 720.0],
        pad: [0.0, 0.0],
    };
    assert_dets_match_unmapped(
        &reflex_str.step(&model, None, &img_720).unwrap().detections,
        &raw_str_720,
        &lb_str_720,
        "reflex stretch 720p",
    );

    let mut tde_strict = td_eng(model.clone_weights().unwrap(), &nms, 0.25);
    assert!(tde_strict.reset(&img_1080, 77).is_err());

    let mut tde_raw = td_eng(model.clone_weights().unwrap(), &nms, 0.25);
    let (raw_t0, raw_t1, raw_ant) = (
        tde_raw.reset(&lb_img_1080, 77).unwrap(),
        tde_raw.detect_next(&lb_img_720, Some(&Action::Discrete(1))).unwrap(),
        tde_raw.anticipate(&[Action::Discrete(2)]).unwrap(),
    );
    let mut tde_lb = td_eng(model, &nms, 0.25).with_resize_policy(OmniResizePolicy::Letterbox);
    let lb_t0 = tde_lb.reset(&img_1080, 77).unwrap();
    assert_dets_match_unmapped(&lb_t0.detections, &raw_t0.detections, &lb_1080, "tde reset dets");
    assert_dets_match_unmapped(
        &lb_t0.anticipated_detections,
        &raw_t0.anticipated_detections,
        &lb_1080,
        "tde reset ant",
    );
    let lb_t1 = tde_lb.detect_next(&img_720, Some(&Action::Discrete(1))).unwrap();
    assert_dets_match_unmapped(&lb_t1.detections, &raw_t1.detections, &lb_720, "tde next dets");
    assert_dets_match_unmapped(
        &lb_t1.anticipated_detections,
        &raw_t1.anticipated_detections,
        &lb_720,
        "tde next ant",
    );
    assert_dets_match_unmapped(
        &tde_lb.anticipate(&[Action::Discrete(2)]).unwrap()[0].detections,
        &raw_ant[0].detections,
        &lb_720,
        "tde ant",
    );

    let native_img = make_rgb_image(128, 96, 9);
    let (raw_t2, lb_t2) = (
        tde_raw.detect_next(&native_img, Some(&Action::Discrete(0))).unwrap(),
        tde_lb.detect_next(&native_img, Some(&Action::Discrete(0))).unwrap(),
    );
    assert_dets_close(&lb_t2.detections, &raw_t2.detections, 1e-6, 1e-4, "native recovery");
    assert_eq!(
        tde_lb.anticipate(&[Action::Discrete(1)]).unwrap()[0].detections.len(),
        tde_raw.anticipate(&[Action::Discrete(1)]).unwrap()[0].detections.len()
    );
}
