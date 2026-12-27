//! Aspect-preserving [`FrameFitMode::Letterbox`] vs [`FrameFitMode::Stretch`] tests on non-square
//! RGBA frames (`64x32` and `32x64`), action-free passive multi-step anticipation
//! (`anticipate_passive_async`) non-destructive live-state preservation & bounds tests, and CPU/WebGPU
//! parity checks for [`folo_wasm::OmniRuntime`].

use std::pin::Pin;
use std::task::{Context, Poll, Waker};

use folo_api::ScoredBox;
use folo_core::{Tensor, no_grad};
use folo_data::world::{ResizeMode, resize_frame};
use folo_data::{Letterbox, LetterboxOptions, letterbox};
use folo_nn::Module;
use folo_omni::{load_omni_weights_from_bytes, write_omni_weights_to_bytes};
use folo_vision::boxes::Xyxy;
use folo_vision::model::v2::DEFAULT_IOU_FUSION_ALPHA;
use folo_vision::nms::{Detection, NmsConfig};
use folo_wasm::detector::rgba_to_image;
use folo_wasm::{
    BackendChoice, DetectOptions, FrameFitMode, MAX_OMNI_ANTICIPATE_EVALS, MAX_OMNI_ANTICIPATE_HORIZON,
    OmniAnticipateOptions, OmniLoadOptions, OmniStepOptions, OmniTemporalOptions, WorldActionValue,
};
use serde::de::DeserializeOwned;

use crate::{
    anticipate_rt, arena_omni_bytes, assert_boxes_close_ordered, assert_boxes_valid_in_bounds,
    assert_opt_f32_close, detect_next_rt, detect_rt, drive_omni_bytes, from_json, has_gpu,
    latent_omni_and_vae_bytes, load_cpu, load_gpu, load_omni, pattern_rgba, ref_temporal, rgb_to_rgba,
    step_rt, temporal_opts,
};

#[track_caller]
fn assert_matches_unmapped_letterbox(got: &[ScoredBox], ref_dets: &[Detection], lb: &Letterbox) {
    assert_eq!(got.len(), ref_dets.len());
    for (g, w) in got.iter().zip(ref_dets) {
        let [u1, v1, u2, v2] = lb.unmap_xyxy([w.bbox.x1, w.bbox.y1, w.bbox.x2, w.bbox.y2]);
        let exp = Xyxy::new(u1, v1, u2, v2);
        assert_eq!(g.class, w.class);
        assert!(
            g.score.is_finite()
                && (g.score - w.score).abs() < 1e-6
                && [g.x1 - exp.x1, g.y1 - exp.y1, g.x2 - exp.x2, g.y2 - exp.y2]
                    .iter()
                    .all(|d| d.is_finite() && d.abs() < 1e-5),
            "letterbox mismatch: got {g:?}, expected {exp:?} (score {})",
            w.score
        );
    }
}

#[track_caller]
fn assert_fit_mode_serde<T: DeserializeOwned>(get: fn(&T) -> FrameFitMode, bad_mode: &str) {
    let def: T = serde_json::from_str("{}").unwrap();
    let null: T = serde_json::from_str(r#"{"fitMode":null}"#).unwrap();
    let lb: T = serde_json::from_str(r#"{"fitMode":"letterbox"}"#).unwrap();
    assert_eq!(
        (get(&def), get(&null), get(&lb)),
        (FrameFitMode::Stretch, FrameFitMode::Stretch, FrameFitMode::Letterbox)
    );
    assert!(serde_json::from_str::<T>(&format!(r#"{{"fitMode":"{bad_mode}"}}"#)).is_err());
}

#[test]
fn omni_letterbox_vs_stretch_on_nonsquare_frames_cpu_and_gpu() {
    assert_fit_mode_serde::<DetectOptions>(|o| o.fit_mode, "crop");
    assert_fit_mode_serde::<OmniTemporalOptions>(|o| o.fit_mode, "invalid");

    let bytes = arena_omni_bytes();
    let rt = load_cpu(&bytes);
    let (ref_model, _) = load_omni_weights_from_bytes(bytes.clone()).unwrap();
    let nms = NmsConfig { conf: 0.01, iou: 0.7, max_det: 100, ..Default::default() };

    for (w, h, offset) in [(64u32, 32u32, 17u32), (32u32, 64u32, 29u32)] {
        let rgba = pattern_rgba(w, h, offset);
        let rgb = rgba_to_image(&rgba, w, h).unwrap();

        let det_default = detect_rt(&rt, &rgba, w, h, from_json(r#"{"conf":0.01,"iou":0.7,"maxDet":100}"#));
        let det_stretch = detect_rt(
            &rt,
            &rgba,
            w,
            h,
            from_json(r#"{"conf":0.01,"iou":0.7,"maxDet":100,"fitMode":"stretch"}"#),
        );
        assert_eq!(det_default.boxes, det_stretch.boxes);
        assert_boxes_valid_in_bounds(&det_stretch.boxes, w, h);

        let stretched_img = resize_frame(&rgb, [32, 32], ResizeMode::Stretch);
        assert_eq!(
            det_stretch.boxes.len(),
            ref_model.detect_image(&stretched_img, &nms, DEFAULT_IOU_FUSION_ALPHA).unwrap().len()
        );

        let det_lb = detect_rt(
            &rt,
            &rgba,
            w,
            h,
            from_json(r#"{"conf":0.01,"iou":0.7,"maxDet":100,"fitMode":"letterbox"}"#),
        );
        assert_eq!((det_lb.width, det_lb.height), (w, h));
        assert_boxes_valid_in_bounds(&det_lb.boxes, w, h);
        let (lb_img, lb) = letterbox(&rgb, 32, 32, &LetterboxOptions::default());
        assert!(lb.out == [32, 32] && (lb.ratio[0] - lb.ratio[1]).abs() < 1e-6);
        let ref_lb = ref_model.detect_image(&lb_img, &nms, DEFAULT_IOU_FUSION_ALPHA).unwrap();
        assert!(!ref_lb.is_empty(), "expected non-empty detections at conf=0.01 for {w}x{h}");
        assert_matches_unmapped_letterbox(&det_lb.boxes, &ref_lb, &lb);
        assert_ne!(det_lb.boxes, det_stretch.boxes);

        let r0 = rt.reset_env("arena", 42).unwrap();
        let tout = detect_next_rt(
            &rt,
            &rgba,
            w,
            h,
            Some(WorldActionValue::Discrete(1)),
            from_json(
                r#"{"conf":0.01,"iou":0.7,"maxDet":100,"usePredictiveFusion":true,"fitMode":"letterbox"}"#,
            ),
        );
        assert_eq!((tout.width, tout.height, tout.frame_index, tout.used_prior), (w, h, 1, true));
        assert_boxes_valid_in_bounds(&tout.detections, w, h);
        assert_boxes_valid_in_bounds(&tout.anticipated_detections, w, h);

        let mut ref_temp = ref_temporal(&bytes, &r0.rgba, nms.clone(), 42);
        let ref_t1 = ref_temp.detect_next(&lb_img, Some(&folo_data::world::Action::Discrete(1))).unwrap();
        assert_matches_unmapped_letterbox(&tout.detections, &ref_t1.detections, &lb);
        assert_matches_unmapped_letterbox(&tout.anticipated_detections, &ref_t1.anticipated_detections, &lb);
    }

    if !has_gpu() {
        return;
    }
    let gpu = load_gpu(&bytes);
    let lb_det: DetectOptions = from_json(r#"{"conf":0.01,"fitMode":"letterbox"}"#);
    let lb_temp = temporal_opts(0.01, true, FrameFitMode::Letterbox);
    for (w, h, offset) in [(64u32, 32u32, 17u32), (32u32, 64u32, 29u32)] {
        let rgba = pattern_rgba(w, h, offset);
        let (d_cpu, d_gpu) =
            (detect_rt(&rt, &rgba, w, h, lb_det.clone()), detect_rt(&gpu, &rgba, w, h, lb_det.clone()));
        assert_boxes_valid_in_bounds(&d_gpu.boxes, w, h);
        assert_boxes_close_ordered(&d_gpu.boxes, &d_cpu.boxes, 1e-2, 1.0, "letterbox gpu detect");

        rt.reset_env("arena", 42).unwrap();
        gpu.reset_env("arena", 42).unwrap();
        let (t_cpu, t_gpu) = (
            detect_next_rt(&rt, &rgba, w, h, None, lb_temp.clone()),
            detect_next_rt(&gpu, &rgba, w, h, None, lb_temp.clone()),
        );
        assert_boxes_valid_in_bounds(&t_gpu.detections, w, h);
        assert_boxes_valid_in_bounds(&t_gpu.anticipated_detections, w, h);
        assert_eq!(t_gpu.used_prior, t_cpu.used_prior);
        assert_boxes_close_ordered(&t_gpu.detections, &t_cpu.detections, 1e-2, 1.5, "letterbox gpu cur");
        assert_boxes_close_ordered(
            &t_gpu.anticipated_detections,
            &t_cpu.anticipated_detections,
            1e-2,
            1.5,
            "letterbox gpu ant",
        );
    }
}

#[test]
fn omni_anticipate_passive_preserves_live_state_and_validates_bounds() {
    let bytes = arena_omni_bytes();
    let (rt_a, rt_b) = (load_cpu(&bytes), load_cpu(&bytes));

    // Reject before reset.
    assert!(pollster::block_on(rt_a.anticipate_passive_async(1, OmniAnticipateOptions::default())).is_err());

    rt_a.reset_env("arena", 42).unwrap();
    rt_b.reset_env("arena", 42).unwrap();

    // Horizon bounds, ODE eval cap, and option validation.
    assert_eq!((MAX_OMNI_ANTICIPATE_HORIZON, MAX_OMNI_ANTICIPATE_EVALS), (64, 256));
    for (h, j) in [
        (0, "{}"),
        (MAX_OMNI_ANTICIPATE_HORIZON + 1, "{}"),
        (16, r#"{"denoiseSteps":17}"#),
        (2, r#"{"conf":1.5}"#),
        (2, r#"{"iou":-0.1}"#),
        (2, r#"{"maxDet":0}"#),
        (2, r#"{"denoiseSteps":0}"#),
    ] {
        assert!(pollster::block_on(rt_a.anticipate_passive_async(h, from_json(j))).is_err());
    }
    assert!(
        pollster::block_on(rt_a.anticipate_passive_async(
            2,
            OmniAnticipateOptions { conf: Some(f32::NAN), ..Default::default() }
        ))
        .is_err()
    );

    // Advance both twins by one observed frame.
    let (f1, f2) = (pattern_rgba(32, 32, 13), pattern_rgba(32, 32, 29));
    let to = temporal_opts(0.01, true, FrameFitMode::Stretch);
    let t1_a = detect_next_rt(&rt_a, &f1, 32, 32, Some(WorldActionValue::Discrete(1)), to.clone());
    let t1_b = detect_next_rt(&rt_b, &f1, 32, 32, Some(WorldActionValue::Discrete(1)), to.clone());
    assert_eq!(
        (t1_a.detections, t1_a.anticipated_detections),
        (t1_b.detections, t1_b.anticipated_detections)
    );

    // Passive anticipation is deterministic and non-destructive across calls and errors.
    let p_opts: OmniAnticipateOptions = from_json(r#"{"conf":0.01}"#);
    let (p1, p2) = (anticipate_rt(&rt_a, 3, p_opts.clone()), anticipate_rt(&rt_a, 3, p_opts.clone()));
    assert_eq!((p1.width, p1.height, p1.steps.len()), (32, 32, 3));
    assert_eq!(p1.steps, p2.steps);
    for (idx, step) in p1.steps.iter().enumerate() {
        assert_eq!(step.horizon, idx + 1);
        // Passive predictions in model coordinates can extend beyond the frame.
        assert!(step.detections.iter().all(crate::common::box_is_finite));
        assert!(
            step.reward.is_some_and(f32::is_finite)
                && step.done_prob.is_some_and(|p| p.is_finite() && (0.0..=1.0).contains(&p))
        );
    }
    assert!(
        pollster::block_on(rt_a.anticipate_passive_async(2, from_json(r#"{"denoiseSteps":0}"#))).is_err()
    );

    // Next `detect_next_rgba` AND `step_async` on `rt_a` must match untouched twin `rt_b` bit-for-bit!
    let (t2_a, t2_b) =
        (detect_next_rt(&rt_a, &f2, 32, 32, None, to.clone()), detect_next_rt(&rt_b, &f2, 32, 32, None, to));
    assert_eq!(
        (t2_a.frame_index, t2_a.used_prior, t2_a.reward, t2_a.done_prob),
        (t2_b.frame_index, t2_b.used_prior, t2_b.reward, t2_b.done_prob)
    );
    assert_eq!(
        (t2_a.detections, t2_a.anticipated_detections),
        (t2_b.detections, t2_b.anticipated_detections)
    );
    let (s_a, s_b) = (
        step_rt(&rt_a, WorldActionValue::Discrete(1), OmniStepOptions::default()),
        step_rt(&rt_b, WorldActionValue::Discrete(1), OmniStepOptions::default()),
    );
    assert_eq!(
        (s_a.rgba, s_a.reward, s_a.done, s_a.done_prob),
        (s_b.rgba, s_b.reward, s_b.done, s_b.done_prob)
    );
    assert_eq!(s_a.anticipated_detections, s_b.anticipated_detections);

    // Continuous-action model and VAE latent-space model both support passive multi-step anticipation.
    let crt = load_cpu(&drive_omni_bytes());
    crt.reset_env("drive", 7).unwrap();
    let cp = anticipate_rt(&crt, 2, p_opts.clone());
    assert_eq!((cp.width, cp.height, cp.steps.len()), (32, 32, 2));

    let (lat_bytes, vae_bytes) = latent_omni_and_vae_bytes();
    let rt_lat = load_omni(
        &lat_bytes,
        OmniLoadOptions { backend: BackendChoice::Cpu, vae_bytes: Some(vae_bytes), ..Default::default() },
    );
    rt_lat.reset_rgba(&pattern_rgba(128, 128, 3), 128, 128, 9).unwrap();
    let lp = anticipate_rt(&rt_lat, 2, p_opts.clone());
    assert_eq!((lp.width, lp.height, lp.steps.len()), (128, 128, 2));

    if !has_gpu() {
        return;
    }
    let (gpu_a, gpu_b, cpu_ref) = (load_gpu(&bytes), load_gpu(&bytes), load_cpu(&bytes));
    for r in [&gpu_a, &gpu_b, &cpu_ref] {
        r.reset_env("arena", 42).unwrap();
    }
    let (gp, cp_ref) = (anticipate_rt(&gpu_a, 3, p_opts.clone()), anticipate_rt(&cpu_ref, 3, p_opts));
    assert_eq!((gp.width, gp.height, gp.steps.len()), (32, 32, 3));
    for (g, c) in gp.steps.iter().zip(&cp_ref.steps) {
        assert_eq!((g.horizon, g.detections.len()), (c.horizon, c.detections.len()));
        assert_opt_f32_close(g.reward, c.reward, 2e-2, "passive gpu reward");
        assert_opt_f32_close(g.done_prob, c.done_prob, 2e-2, "passive gpu done_prob");
    }

    let g_to: OmniTemporalOptions = from_json(r#"{"conf":0.01}"#);
    let (g_next_a, g_next_b) = (
        detect_next_rt(&gpu_a, &f1, 32, 32, None, g_to.clone()),
        detect_next_rt(&gpu_b, &f1, 32, 32, None, g_to),
    );
    assert_eq!((g_next_a.reward, g_next_a.done_prob), (g_next_b.reward, g_next_b.done_prob));
    assert_eq!(
        (g_next_a.detections, g_next_a.anticipated_detections),
        (g_next_b.detections, g_next_b.anticipated_detections)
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
    let (lb_img, lb) = letterbox(&rgba_to_image(&rgba, w, h).unwrap(), 32, 32, &LetterboxOptions::default());

    let to: OmniTemporalOptions =
        from_json(r#"{"conf":0.01,"iou":0.7,"maxDet":100,"usePredictiveFusion":true,"fitMode":"letterbox"}"#);
    detect_next_rt(&rt, &rgba, w, h, Some(WorldActionValue::Discrete(1)), to.clone());

    assert!(
        pollster::block_on(rt.detect_next_rgba(
            &pattern_rgba(32, 32, 5),
            32,
            32,
            Some(WorldActionValue::Discrete(999)),
            OmniTemporalOptions::default()
        ))
        .is_err()
    );

    let p_opts: OmniAnticipateOptions = from_json(r#"{"conf":0.01,"iou":0.7,"maxDet":100}"#);
    let p_lb = anticipate_rt(&rt, 2, p_opts.clone());
    assert_eq!((p_lb.width, p_lb.height, p_lb.steps.len()), (w, h, 2));

    let rt_raw = load_cpu(&bytes);
    rt_raw.reset_env("arena", 42).unwrap();
    detect_next_rt(
        &rt_raw,
        &rgb_to_rgba(&lb_img.data),
        32,
        32,
        Some(WorldActionValue::Discrete(1)),
        OmniTemporalOptions { fit_mode: FrameFitMode::Stretch, ..to.clone() },
    );
    let p_raw = anticipate_rt(&rt_raw, 2, p_opts.clone());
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

    rt.reset_env("arena", 42).unwrap();
    let p_reset = anticipate_rt(&rt, 1, p_opts.clone());
    assert_eq!((p_reset.width, p_reset.height), (32, 32));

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
    assert!(err.contains("non-finite") || err.contains("overflow"), "got: {err}");
    assert!(pollster::block_on(rt_ov.anticipate_passive_async(1, p_opts.clone())).is_err());

    if !has_gpu() {
        return;
    }
    let gpu_err = load_gpu(&overflow_bytes).reset_env("arena", 42).unwrap_err();
    assert!(gpu_err.contains("non-finite") || gpu_err.contains("overflow"), "got: {gpu_err}");

    let gpu = load_gpu(&bytes);
    gpu.reset_env("arena", 42).unwrap();
    detect_next_rt(&gpu, &rgba, w, h, Some(WorldActionValue::Discrete(1)), to);
    let gp_lb = anticipate_rt(&gpu, 2, p_opts.clone());
    assert_eq!((gp_lb.width, gp_lb.height, gp_lb.steps.len()), (w, h, 2));
    for (g_step, c_step) in gp_lb.steps.iter().zip(&p_lb.steps) {
        assert_boxes_valid_in_bounds(&g_step.detections, w, h);
        assert_boxes_close_ordered(
            &g_step.detections,
            &c_step.detections,
            2e-2,
            1.5,
            "passive gpu letterbox",
        );
    }

    let mut cx = Context::from_waker(Waker::noop());
    let mut fut_live = Box::pin(gpu.anticipate_passive_async(2, p_opts.clone()));
    let first_poll = Pin::as_mut(&mut fut_live).poll(&mut cx);
    assert_eq!(
        detect_next_rt(&gpu, &pattern_rgba(32, 32, 19), 32, 32, None, from_json(r#"{"conf":0.01}"#))
            .frame_index,
        2
    );
    let finished_live = match first_poll {
        Poll::Ready(res) => res,
        Poll::Pending => pollster::block_on(fut_live),
    }
    .expect("passive anticipation should still finish after live step");
    assert_eq!((finished_live.width, finished_live.height), (w, h));

    let mut fut_cancel = Box::pin(gpu.anticipate_passive_async(2, p_opts));
    if Pin::as_mut(&mut fut_cancel).poll(&mut cx).is_pending() {
        gpu.reset_env("arena", 42).unwrap();
        let err = pollster::block_on(fut_cancel).unwrap_err();
        assert!(err.contains("reset"), "expected reset cancellation error, got: {err}");
    }
}
