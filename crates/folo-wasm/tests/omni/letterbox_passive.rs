//! Aspect-preserving [`FrameFitMode::Letterbox`] vs [`FrameFitMode::Stretch`] tests on non-square
//! RGBA frames (`64x32` and `32x64`), action-free passive multi-step anticipation
//! (`anticipate_passive_async`) non-destructive live-state preservation & bounds tests, and CPU/WebGPU
//! parity checks for [`folo_wasm::OmniRuntime`].

use std::pin::Pin;
use std::task::{Context, Poll, Waker};

use folo_api::ScoredBox;
use folo_core::{Tensor, no_grad, rng::Rng};
use folo_data::world::{EnvConfig, ResizeMode, create_env, resize_frame};
use folo_data::{Letterbox, LetterboxOptions, letterbox};
use folo_nn::Module;
use folo_omni::{
    FoloOmniModel, OmniModelConfig, OmniScale, OmniWeightsMeta, TemporalDetectEngine,
    load_omni_weights_from_bytes, write_omni_weights_to_bytes,
};
use folo_vision::boxes::Xyxy;
use folo_vision::model::v2::DEFAULT_IOU_FUSION_ALPHA;
use folo_vision::nms::{Detection, NmsConfig};
use folo_wasm::detector::rgba_to_image;
use folo_wasm::{
    BackendChoice, DetectOptions, FrameFitMode, MAX_OMNI_ANTICIPATE_EVALS, MAX_OMNI_ANTICIPATE_HORIZON,
    OmniAnticipateOptions, OmniLoadOptions, OmniStepOptions, OmniTemporalOptions, WorldActionValue,
};
use folo_world::{OdeSolver, WorldActionConfig};

use crate::{
    arena_omni_bytes, class_names, has_gpu, latent_omni_and_vae_bytes, load_cpu, load_omni, pattern_rgba,
    perturb_zero_inits,
};

fn assert_boxes_valid_in_bounds(boxes: &[ScoredBox], w: u32, h: u32) {
    let (wf, hf) = (w as f32, h as f32);
    for b in boxes {
        assert!(
            b.score.is_finite()
                && b.x1.is_finite()
                && b.y1.is_finite()
                && b.x2.is_finite()
                && b.y2.is_finite(),
            "non-finite box emitted: {b:?}"
        );
        assert!(
            b.x1 >= 0.0 && b.y1 >= 0.0 && b.x2 <= wf && b.y2 <= hf && b.x1 <= b.x2 && b.y1 <= b.y2,
            "box out of [0..{w}, 0..{h}] bounds: {b:?}"
        );
    }
}

fn assert_matches_unmapped_letterbox(got: &[ScoredBox], ref_dets: &[Detection], lb: &Letterbox) {
    assert_eq!(got.len(), ref_dets.len());
    for (g, w) in got.iter().zip(ref_dets) {
        let [u1, v1, u2, v2] = lb.unmap_xyxy([w.bbox.x1, w.bbox.y1, w.bbox.x2, w.bbox.y2]);
        let exp = Xyxy::new(u1, v1, u2, v2);
        assert_eq!(g.class, w.class);
        assert!(
            (g.score - w.score).abs() < 1e-6
                && (g.x1 - exp.x1).abs() < 1e-5
                && (g.y1 - exp.y1).abs() < 1e-5
                && (g.x2 - exp.x2).abs() < 1e-5
                && (g.y2 - exp.y2).abs() < 1e-5,
            "letterbox mismatch: got {g:?}, expected {exp:?} (score {})",
            w.score
        );
    }
}

#[test]
fn omni_letterbox_vs_stretch_on_nonsquare_frames_cpu_and_gpu() {
    // Serde camelCase deserialization of `fitMode` (including null/default & invalid rejection).
    let d_default: DetectOptions = serde_json::from_str("{}").unwrap();
    let d_null: DetectOptions = serde_json::from_str(r#"{"fitMode":null}"#).unwrap();
    let d_lb: DetectOptions = serde_json::from_str(r#"{"fitMode":"letterbox"}"#).unwrap();
    assert_eq!(
        (d_default.fit_mode, d_null.fit_mode, d_lb.fit_mode),
        (FrameFitMode::Stretch, FrameFitMode::Stretch, FrameFitMode::Letterbox)
    );
    assert!(serde_json::from_str::<DetectOptions>(r#"{"fitMode":"crop"}"#).is_err());

    let t_default: OmniTemporalOptions = serde_json::from_str("{}").unwrap();
    let t_null: OmniTemporalOptions = serde_json::from_str(r#"{"fitMode":null}"#).unwrap();
    let t_lb: OmniTemporalOptions = serde_json::from_str(r#"{"fitMode":"letterbox"}"#).unwrap();
    assert_eq!(
        (t_default.fit_mode, t_null.fit_mode, t_lb.fit_mode),
        (FrameFitMode::Stretch, FrameFitMode::Stretch, FrameFitMode::Letterbox)
    );
    assert!(serde_json::from_str::<OmniTemporalOptions>(r#"{"fitMode":"invalid"}"#).is_err());

    let bytes = arena_omni_bytes();
    let rt = load_cpu(&bytes);
    let (ref_model, _) = load_omni_weights_from_bytes(bytes.clone()).unwrap();
    let nms = NmsConfig { conf: 0.01, iou: 0.7, max_det: 100, ..Default::default() };

    for (w, h, offset) in [(64u32, 32u32, 17u32), (32u32, 64u32, 29u32)] {
        let rgba = pattern_rgba(w, h, offset);
        let rgb = rgba_to_image(&rgba, w, h).unwrap();

        // Default Stretch backward compatibility vs explicit Stretch.
        let det_default = pollster::block_on(rt.detect_rgba(
            &rgba,
            w,
            h,
            DetectOptions { conf: 0.01, iou: 0.7, max_det: 100, ..Default::default() },
        ))
        .unwrap();
        let det_stretch = pollster::block_on(rt.detect_rgba(
            &rgba,
            w,
            h,
            DetectOptions {
                conf: 0.01,
                iou: 0.7,
                max_det: 100,
                fit_mode: FrameFitMode::Stretch,
                ..Default::default()
            },
        ))
        .unwrap();
        assert_eq!(det_default.boxes, det_stretch.boxes);
        assert_boxes_valid_in_bounds(&det_stretch.boxes, w, h);

        // Stretch matches linear scaling of `resize_frame(..., Stretch)`.
        let stretched_img = resize_frame(&rgb, [32, 32], ResizeMode::Stretch);
        let ref_stretch = ref_model.detect_image(&stretched_img, &nms, DEFAULT_IOU_FUSION_ALPHA).unwrap();
        assert_eq!(det_stretch.boxes.len(), ref_stretch.len());

        // Letterbox matches exact `folo_data::letterbox` + `Letterbox::unmap_xyxy` (zero distortion).
        let det_lb = pollster::block_on(rt.detect_rgba(
            &rgba,
            w,
            h,
            DetectOptions {
                conf: 0.01,
                iou: 0.7,
                max_det: 100,
                fit_mode: FrameFitMode::Letterbox,
                ..Default::default()
            },
        ))
        .unwrap();
        assert_eq!((det_lb.width, det_lb.height), (w, h));
        assert_boxes_valid_in_bounds(&det_lb.boxes, w, h);
        let (lb_img, lb) = letterbox(&rgb, 32, 32, &LetterboxOptions::default());
        assert_eq!(lb.out, [32, 32]);
        assert!((lb.ratio[0] - lb.ratio[1]).abs() < 1e-6, "letterbox must preserve 1:1 aspect ratio");
        let ref_lb = ref_model.detect_image(&lb_img, &nms, DEFAULT_IOU_FUSION_ALPHA).unwrap();
        assert!(!ref_lb.is_empty(), "expected non-empty detections at conf=0.01 for {w}x{h}");
        assert_matches_unmapped_letterbox(&det_lb.boxes, &ref_lb, &lb);
        assert_ne!(det_lb.boxes, det_stretch.boxes);

        // Streaming `detect_next_rgba` with `FrameFitMode::Letterbox` unmaps BOTH detections and anticipated_detections.
        let r0 = rt.reset_env("arena", 42).unwrap();
        let tout = pollster::block_on(rt.detect_next_rgba(
            &rgba,
            w,
            h,
            Some(WorldActionValue::Discrete(1)),
            OmniTemporalOptions {
                conf: Some(0.01),
                iou: Some(0.7),
                max_det: Some(100),
                use_predictive_fusion: Some(true),
                fit_mode: FrameFitMode::Letterbox,
                ..Default::default()
            },
        ))
        .unwrap();
        assert_eq!((tout.width, tout.height, tout.frame_index, tout.used_prior), (w, h, 1, true));
        assert_boxes_valid_in_bounds(&tout.detections, w, h);
        assert_boxes_valid_in_bounds(&tout.anticipated_detections, w, h);

        let mut ref_temp = TemporalDetectEngine::new(
            load_omni_weights_from_bytes(bytes.clone()).unwrap().0,
            nms.clone(),
            DEFAULT_IOU_FUSION_ALPHA,
        )
        .unwrap();
        ref_temp.reset(&rgba_to_image(&r0.rgba, 32, 32).unwrap(), 42).unwrap();
        let ref_t1 = ref_temp.detect_next(&lb_img, Some(&folo_data::world::Action::Discrete(1))).unwrap();
        assert_matches_unmapped_letterbox(&tout.detections, &ref_t1.detections, &lb);
        assert_matches_unmapped_letterbox(&tout.anticipated_detections, &ref_t1.anticipated_detections, &lb);
    }

    if !has_gpu() {
        return;
    }
    let gpu = load_omni(&bytes, OmniLoadOptions { backend: BackendChoice::Webgpu, ..Default::default() });
    for (w, h, offset) in [(64u32, 32u32, 17u32), (32u32, 64u32, 29u32)] {
        let rgba = pattern_rgba(w, h, offset);
        let d_cpu = pollster::block_on(rt.detect_rgba(
            &rgba,
            w,
            h,
            DetectOptions { conf: 0.01, fit_mode: FrameFitMode::Letterbox, ..Default::default() },
        ))
        .unwrap();
        let d_gpu = pollster::block_on(gpu.detect_rgba(
            &rgba,
            w,
            h,
            DetectOptions { conf: 0.01, fit_mode: FrameFitMode::Letterbox, ..Default::default() },
        ))
        .unwrap();
        assert_boxes_valid_in_bounds(&d_gpu.boxes, w, h);
        assert_eq!(d_gpu.boxes.len(), d_cpu.boxes.len());
        for (g, c) in d_gpu.boxes.iter().zip(&d_cpu.boxes) {
            assert_eq!(g.class, c.class);
            assert!(
                (g.score - c.score).abs() < 1e-2
                    && (g.x1 - c.x1).abs() < 1.0
                    && (g.y1 - c.y1).abs() < 1.0
                    && (g.x2 - c.x2).abs() < 1.0
                    && (g.y2 - c.y2).abs() < 1.0
            );
        }

        rt.reset_env("arena", 42).unwrap();
        gpu.reset_env("arena", 42).unwrap();
        let to = OmniTemporalOptions {
            conf: Some(0.01),
            use_predictive_fusion: Some(true),
            fit_mode: FrameFitMode::Letterbox,
            ..Default::default()
        };
        let t_cpu = pollster::block_on(rt.detect_next_rgba(&rgba, w, h, None, to.clone())).unwrap();
        let t_gpu = pollster::block_on(gpu.detect_next_rgba(&rgba, w, h, None, to)).unwrap();
        assert_boxes_valid_in_bounds(&t_gpu.detections, w, h);
        assert_boxes_valid_in_bounds(&t_gpu.anticipated_detections, w, h);
        assert_eq!(
            (t_gpu.used_prior, t_gpu.detections.len(), t_gpu.anticipated_detections.len()),
            (t_cpu.used_prior, t_cpu.detections.len(), t_cpu.anticipated_detections.len())
        );
        for (g, c) in t_gpu.detections.iter().zip(&t_cpu.detections) {
            assert_eq!(g.class, c.class);
            assert!(
                (g.score - c.score).abs() < 1e-2
                    && (g.x1 - c.x1).abs() < 1.5
                    && (g.y1 - c.y1).abs() < 1.5
                    && (g.x2 - c.x2).abs() < 1.5
                    && (g.y2 - c.y2).abs() < 1.5
            );
        }
        for (g, c) in t_gpu.anticipated_detections.iter().zip(&t_cpu.anticipated_detections) {
            assert_eq!(g.class, c.class);
            assert!(
                (g.score - c.score).abs() < 1e-2
                    && (g.x1 - c.x1).abs() < 1.5
                    && (g.y1 - c.y1).abs() < 1.5
                    && (g.x2 - c.x2).abs() < 1.5
                    && (g.y2 - c.y2).abs() < 1.5
            );
        }
    }
}

#[test]
fn omni_anticipate_passive_preserves_live_state_and_validates_bounds() {
    let bytes = arena_omni_bytes();
    let rt_a = load_cpu(&bytes);
    let rt_b = load_cpu(&bytes);

    // Reject before reset.
    assert!(pollster::block_on(rt_a.anticipate_passive_async(1, OmniAnticipateOptions::default())).is_err());

    rt_a.reset_env("arena", 42).unwrap();
    rt_b.reset_env("arena", 42).unwrap();

    // Horizon bounds, ODE eval cap, and option validation.
    assert_eq!(MAX_OMNI_ANTICIPATE_HORIZON, 64);
    assert_eq!(MAX_OMNI_ANTICIPATE_EVALS, 256);
    assert!(pollster::block_on(rt_a.anticipate_passive_async(0, OmniAnticipateOptions::default())).is_err());
    assert!(
        pollster::block_on(
            rt_a.anticipate_passive_async(MAX_OMNI_ANTICIPATE_HORIZON + 1, OmniAnticipateOptions::default())
        )
        .is_err()
    );
    assert!(
        pollster::block_on(rt_a.anticipate_passive_async(
            16,
            OmniAnticipateOptions { denoise_steps: Some(17), ..Default::default() }
        ))
        .is_err(),
        "horizon * denoise_steps > MAX_OMNI_ANTICIPATE_EVALS must be rejected"
    );
    for bad_opts in [
        OmniAnticipateOptions { conf: Some(1.5), ..Default::default() },
        OmniAnticipateOptions { conf: Some(f32::NAN), ..Default::default() },
        OmniAnticipateOptions { iou: Some(-0.1), ..Default::default() },
        OmniAnticipateOptions { max_det: Some(0), ..Default::default() },
        OmniAnticipateOptions { denoise_steps: Some(0), ..Default::default() },
    ] {
        assert!(pollster::block_on(rt_a.anticipate_passive_async(2, bad_opts)).is_err());
    }

    // Advance both twins by one observed frame.
    let f1 = pattern_rgba(32, 32, 13);
    let f2 = pattern_rgba(32, 32, 29);
    let to =
        OmniTemporalOptions { conf: Some(0.01), use_predictive_fusion: Some(true), ..Default::default() };
    let t1_a = pollster::block_on(rt_a.detect_next_rgba(
        &f1,
        32,
        32,
        Some(WorldActionValue::Discrete(1)),
        to.clone(),
    ))
    .unwrap();
    let t1_b = pollster::block_on(rt_b.detect_next_rgba(
        &f1,
        32,
        32,
        Some(WorldActionValue::Discrete(1)),
        to.clone(),
    ))
    .unwrap();
    assert_eq!(
        (t1_a.detections, t1_a.anticipated_detections),
        (t1_b.detections, t1_b.anticipated_detections)
    );

    // Run passive anticipation twice on rt_a + trigger an invalid call; results must be identical and non-destructive.
    let p_opts = OmniAnticipateOptions { conf: Some(0.01), ..Default::default() };
    let p1 = pollster::block_on(rt_a.anticipate_passive_async(3, p_opts.clone())).unwrap();
    let p2 = pollster::block_on(rt_a.anticipate_passive_async(3, p_opts.clone())).unwrap();
    assert_eq!((p1.width, p1.height, p1.steps.len()), (32, 32, 3));
    assert_eq!(p1.steps, p2.steps);
    for (idx, step) in p1.steps.iter().enumerate() {
        assert_eq!(step.horizon, idx + 1);
        assert!(step.detections.iter().all(|b| {
            b.score.is_finite()
                && b.x1.is_finite()
                && b.y1.is_finite()
                && b.x2.is_finite()
                && b.y2.is_finite()
        }));
        assert!(step.reward.is_some_and(f32::is_finite));
        assert!(step.done_prob.is_some_and(|p| p.is_finite() && (0.0..=1.0).contains(&p)));
    }
    assert!(
        pollster::block_on(rt_a.anticipate_passive_async(
            2,
            OmniAnticipateOptions { denoise_steps: Some(0), ..Default::default() }
        ))
        .is_err()
    );

    // Next `detect_next_rgba` AND `step_async` on `rt_a` must match untouched twin `rt_b` bit-for-bit!
    let t2_a = pollster::block_on(rt_a.detect_next_rgba(&f2, 32, 32, None, to.clone())).unwrap();
    let t2_b = pollster::block_on(rt_b.detect_next_rgba(&f2, 32, 32, None, to)).unwrap();
    assert_eq!(
        (
            t2_a.frame_index,
            t2_a.used_prior,
            &t2_a.detections,
            &t2_a.anticipated_detections,
            t2_a.reward,
            t2_a.done_prob,
        ),
        (
            t2_b.frame_index,
            t2_b.used_prior,
            &t2_b.detections,
            &t2_b.anticipated_detections,
            t2_b.reward,
            t2_b.done_prob,
        )
    );
    let s_a = pollster::block_on(rt_a.step_async(WorldActionValue::Discrete(1), OmniStepOptions::default()))
        .unwrap();
    let s_b = pollster::block_on(rt_b.step_async(WorldActionValue::Discrete(1), OmniStepOptions::default()))
        .unwrap();
    assert_eq!(
        (&s_a.rgba, s_a.reward, s_a.done, s_a.done_prob, &s_a.anticipated_detections),
        (&s_b.rgba, s_b.reward, s_b.done, s_b.done_prob, &s_b.anticipated_detections)
    );

    // Continuous-action model and VAE latent-space model both support passive multi-step anticipation.
    let dspace =
        create_env("drive", EnvConfig { resolution: [32, 32], continuous: Some(true), ..Default::default() })
            .unwrap()
            .action_space();
    let dcfg = OmniModelConfig::new(
        OmniScale::TinyTest,
        [32, 32],
        3,
        2,
        WorldActionConfig::Continuous { dim: dspace.size() },
    )
    .with_class_names(class_names())
    .with_reward_done(true)
    .with_predictive_fusion(true);
    let dmodel = FoloOmniModel::new(dcfg.clone(), &mut Rng::seed(71)).unwrap();
    perturb_zero_inits(&dmodel, 73);
    let crt = load_cpu(
        &write_omni_weights_to_bytes(
            &dmodel,
            &OmniWeightsMeta::new(dcfg, OdeSolver::Euler, 1, Some(dspace)).unwrap(),
            None,
        )
        .unwrap(),
    );
    crt.reset_env("drive", 7).unwrap();
    let cp = pollster::block_on(crt.anticipate_passive_async(2, p_opts.clone())).unwrap();
    assert_eq!((cp.width, cp.height, cp.steps.len()), (32, 32, 2));

    let (lat_bytes, vae_bytes) = latent_omni_and_vae_bytes();
    let rt_lat = load_omni(
        &lat_bytes,
        OmniLoadOptions { backend: BackendChoice::Cpu, vae_bytes: Some(vae_bytes), ..Default::default() },
    );
    rt_lat.reset_rgba(&pattern_rgba(128, 128, 3), 128, 128, 9).unwrap();
    let lp = pollster::block_on(rt_lat.anticipate_passive_async(2, p_opts.clone())).unwrap();
    assert_eq!((lp.width, lp.height, lp.steps.len()), (128, 128, 2));

    if !has_gpu() {
        return;
    }
    let gpu_a = load_omni(&bytes, OmniLoadOptions { backend: BackendChoice::Webgpu, ..Default::default() });
    let gpu_b = load_omni(&bytes, OmniLoadOptions { backend: BackendChoice::Webgpu, ..Default::default() });
    let cpu_ref = load_cpu(&bytes);
    gpu_a.reset_env("arena", 42).unwrap();
    gpu_b.reset_env("arena", 42).unwrap();
    cpu_ref.reset_env("arena", 42).unwrap();

    let gp = pollster::block_on(gpu_a.anticipate_passive_async(3, p_opts.clone())).unwrap();
    let cp_ref = pollster::block_on(cpu_ref.anticipate_passive_async(3, p_opts)).unwrap();
    assert_eq!((gp.width, gp.height, gp.steps.len()), (32, 32, 3));
    for (g, c) in gp.steps.iter().zip(&cp_ref.steps) {
        assert_eq!((g.horizon, g.detections.len()), (c.horizon, c.detections.len()));
        assert!(
            (g.reward.unwrap() - c.reward.unwrap()).abs() < 2e-2
                && (g.done_prob.unwrap() - c.done_prob.unwrap()).abs() < 2e-2
        );
    }

    // GPU twin live-state preservation after `anticipate_passive_async`.
    let g_next_a = pollster::block_on(gpu_a.detect_next_rgba(
        &f1,
        32,
        32,
        None,
        OmniTemporalOptions { conf: Some(0.01), ..Default::default() },
    ))
    .unwrap();
    let g_next_b = pollster::block_on(gpu_b.detect_next_rgba(
        &f1,
        32,
        32,
        None,
        OmniTemporalOptions { conf: Some(0.01), ..Default::default() },
    ))
    .unwrap();
    assert_eq!(
        (&g_next_a.detections, &g_next_a.anticipated_detections, g_next_a.reward, g_next_a.done_prob),
        (&g_next_b.detections, &g_next_b.anticipated_detections, g_next_b.reward, g_next_b.done_prob)
    );
}

#[test]
fn omni_anticipate_passive_preserves_letterbox_geometry_and_concurrency_cpu_and_gpu() {
    let bytes = arena_omni_bytes();
    let rt = load_cpu(&bytes);
    let _r0 = rt.reset_env("arena", 42).unwrap();

    // Asymmetric 64x32 frame letterboxed into 32x32 adds horizontal padding (ratio = 0.5, pad_y = 8).
    let (w, h) = (64u32, 32u32);
    let rgba = pattern_rgba(w, h, 17);
    let rgb = rgba_to_image(&rgba, w, h).unwrap();
    let (lb_img, lb) = letterbox(&rgb, 32, 32, &LetterboxOptions::default());

    let to = OmniTemporalOptions {
        conf: Some(0.01),
        iou: Some(0.7),
        max_det: Some(100),
        use_predictive_fusion: Some(true),
        fit_mode: FrameFitMode::Letterbox,
        ..Default::default()
    };
    let _t1 = pollster::block_on(rt.detect_next_rgba(&rgba, w, h, Some(WorldActionValue::Discrete(1)), to))
        .unwrap();

    // A failing `detect_next_rgba` must NOT overwrite the stored letterbox fit geometry.
    assert!(
        pollster::block_on(rt.detect_next_rgba(
            &pattern_rgba(32, 32, 5),
            32,
            32,
            Some(WorldActionValue::Discrete(999)),
            OmniTemporalOptions::default(),
        ))
        .is_err()
    );

    // Passive anticipation inherits the last committed `FrameFit` (64x32 letterboxed) and unmaps every horizon.
    let p_opts =
        OmniAnticipateOptions { conf: Some(0.01), iou: Some(0.7), max_det: Some(100), ..Default::default() };
    let p_lb = pollster::block_on(rt.anticipate_passive_async(2, p_opts.clone())).unwrap();
    assert_eq!((p_lb.width, p_lb.height, p_lb.steps.len()), (w, h, 2));

    // Compare directly against a fresh CPU runtime running `detect_next_rgba` on the raw 32x32 letterboxed image.
    let rt_raw = load_cpu(&bytes);
    rt_raw.reset_env("arena", 42).unwrap();
    let lb_rgba: Vec<u8> =
        lb_img.data.as_chunks::<3>().0.iter().flat_map(|p| [p[0], p[1], p[2], 255]).collect();
    pollster::block_on(rt_raw.detect_next_rgba(
        &lb_rgba,
        32,
        32,
        Some(WorldActionValue::Discrete(1)),
        OmniTemporalOptions {
            conf: Some(0.01),
            iou: Some(0.7),
            max_det: Some(100),
            use_predictive_fusion: Some(true),
            ..Default::default()
        },
    ))
    .unwrap();
    let p_raw = pollster::block_on(rt_raw.anticipate_passive_async(2, p_opts.clone())).unwrap();
    assert_eq!((p_raw.width, p_raw.height), (32, 32));
    for (got_step, raw_step) in p_lb.steps.iter().zip(&p_raw.steps) {
        assert_boxes_valid_in_bounds(&got_step.detections, w, h);
        let raw_dets: Vec<Detection> = raw_step
            .detections
            .iter()
            .map(|b| Detection { bbox: Xyxy::new(b.x1, b.y1, b.x2, b.y2), score: b.score, class: b.class })
            .collect();
        assert_matches_unmapped_letterbox(&got_step.detections, &raw_dets, &lb);
    }

    // `reset_env` clears stored letterbox geometry back to model operating dimensions (32x32).
    rt.reset_env("arena", 42).unwrap();
    let p_reset = pollster::block_on(rt.anticipate_passive_async(1, p_opts.clone())).unwrap();
    assert_eq!((p_reset.width, p_reset.height), (32, 32));

    // Non-finite symlog reward overflow rejects transactionally on reset without committing state.
    let (overflow_model, overflow_meta) = load_omni_weights_from_bytes(bytes.clone()).unwrap();
    {
        let _g = no_grad();
        let mut found = false;
        for (name, p) in overflow_model.named_parameters() {
            if name.contains("reward_done_head.reward_out") && name.ends_with(".bias") {
                p.copy_from(&Tensor::full(p.dims(), 120.0)).unwrap();
                found = true;
            }
        }
        assert!(found, "expected reward_done_head.reward_out bias parameter");
    }
    let overflow_bytes = write_omni_weights_to_bytes(&overflow_model, &overflow_meta, None).unwrap();
    let rt_ov = load_cpu(&overflow_bytes);
    let err = rt_ov.reset_env("arena", 42).unwrap_err();
    assert!(
        err.to_string().contains("non-finite") || err.to_string().contains("overflow"),
        "expected non-finite/overflow reward error, got: {err}"
    );
    // Failed overflow reset must not leave temporal state committed for passive anticipation.
    assert!(
        pollster::block_on(rt_ov.anticipate_passive_async(1, p_opts.clone())).is_err(),
        "failed overflow reset must not commit temporal state"
    );

    if !has_gpu() {
        return;
    }
    let gpu_ov =
        load_omni(&overflow_bytes, OmniLoadOptions { backend: BackendChoice::Webgpu, ..Default::default() });
    let gpu_err = gpu_ov.reset_env("arena", 42).unwrap_err();
    assert!(
        gpu_err.to_string().contains("non-finite") || gpu_err.to_string().contains("overflow"),
        "expected WebGPU non-finite/overflow reward error, got: {gpu_err}"
    );
    let gpu = load_omni(&bytes, OmniLoadOptions { backend: BackendChoice::Webgpu, ..Default::default() });
    gpu.reset_env("arena", 42).unwrap();
    pollster::block_on(gpu.detect_next_rgba(
        &rgba,
        w,
        h,
        Some(WorldActionValue::Discrete(1)),
        OmniTemporalOptions {
            conf: Some(0.01),
            iou: Some(0.7),
            max_det: Some(100),
            use_predictive_fusion: Some(true),
            fit_mode: FrameFitMode::Letterbox,
            ..Default::default()
        },
    ))
    .unwrap();
    let gp_lb = pollster::block_on(gpu.anticipate_passive_async(2, p_opts.clone())).unwrap();
    assert_eq!((gp_lb.width, gp_lb.height, gp_lb.steps.len()), (w, h, 2));
    for (g_step, c_step) in gp_lb.steps.iter().zip(&p_lb.steps) {
        assert_boxes_valid_in_bounds(&g_step.detections, w, h);
        assert_eq!(g_step.detections.len(), c_step.detections.len());
        for (g, c) in g_step.detections.iter().zip(&c_step.detections) {
            assert_eq!(g.class, c.class);
            assert!(
                (g.score - c.score).abs() < 2e-2
                    && (g.x1 - c.x1).abs() < 1.5
                    && (g.y1 - c.y1).abs() < 1.5
                    && (g.x2 - c.x2).abs() < 1.5
                    && (g.y2 - c.y2).abs() < 1.5
            );
        }
    }

    // Passive WebGPU anticipation must not block a concurrent live `detect_next_rgba` if suspended,
    // and `reset_env` must cancel a suspended passive future cleanly.
    let waker = Waker::noop();
    let mut cx = Context::from_waker(waker);
    let mut fut_live = Box::pin(gpu.anticipate_passive_async(2, p_opts.clone()));
    let first_poll = Pin::as_mut(&mut fut_live).poll(&mut cx);
    let live_step = pollster::block_on(gpu.detect_next_rgba(
        &pattern_rgba(32, 32, 19),
        32,
        32,
        None,
        OmniTemporalOptions { conf: Some(0.01), ..Default::default() },
    ))
    .expect("live detect_next_rgba must not conflict with passive anticipation");
    assert_eq!(live_step.frame_index, 2);
    let finished_live = match first_poll {
        Poll::Ready(res) => res,
        Poll::Pending => pollster::block_on(fut_live),
    };
    let finished_live = finished_live.expect("passive anticipation should still finish after live step");
    assert_eq!((finished_live.width, finished_live.height), (w, h));

    let mut fut_cancel = Box::pin(gpu.anticipate_passive_async(2, p_opts));
    if Pin::as_mut(&mut fut_cancel).poll(&mut cx).is_pending() {
        gpu.reset_env("arena", 42).unwrap();
        let err = pollster::block_on(fut_cancel).unwrap_err();
        assert!(err.to_string().contains("reset"), "expected reset cancellation error, got: {err}");
    }
}
