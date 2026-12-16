//! `folo omni rollout`: action-conditioned unified rollout via `OmniRolloutEngine`, emitting
//! predicted frames (optional `--out-dir`), anticipated future detections per step, predicted
//! rewards, done flags, and FPS.

use std::io::Cursor;
use std::path::Path;
use std::time::Instant;

use folo_api::json;
use folo_core::Device;
use folo_data::world::{Action, psnr};
use folo_data::{Image, mix_seed};
use folo_omni::{ForecastBoxFilter, OmniModel, OmniRolloutEngine, OmniWeightsMeta};
use folo_vision::model::v2::DEFAULT_IOU_FUSION_ALPHA;
use folo_vision::nms::{Detection, NmsConfig};
use folo_world::SampleConfig;
use image::{ImageFormat, RgbImage};
use serde_json::json;

use crate::bench::{io_err, rt_err};
use crate::cli::OmniRolloutArgs;
use crate::output::{CliError, Out};
use crate::world::rollout::{
    RolloutInputs, done_label, fit_frame, parse_actions, prepare_dataset_rollout, prepare_env_rollout,
    write_png_bytes_atomic,
};
use crate::world::{
    check_non_empty_path, check_non_neg_f32, check_pos, check_unit_f32, device_label, normalize_zero,
    resolve_world_device, solver_name, validate_env_name,
};

use super::{
    LoadedOmniModel, default_action, describe_action, detections_to_scored_boxes, load_omni_model_checked,
    load_rgb_image, model_size_u32, omni_error, resolve_omni_action_space,
};

const DEFAULT_ROLLOUT_HORIZON: usize = 8;

pub(super) fn rollout(args: OmniRolloutArgs, out: Out) -> Result<(), CliError> {
    if let Some(ref vae) = args.vae {
        check_non_empty_path("--vae", vae)?;
    }
    if let Some(h) = args.horizon {
        check_pos("--horizon", h as u64)?;
    }
    if let Some(steps) = args.denoise_steps {
        check_pos("--denoise-steps", steps as u64)?;
    }
    check_non_neg_f32("--cfg", args.cfg)?;
    check_unit_f32("--conf", args.conf)?;
    check_unit_f32("--iou", args.iou)?;
    if let Some(ref out_dir) = args.out_dir {
        check_non_empty_path("--out-dir", out_dir)?;
        if out_dir.exists() && !out_dir.is_dir() {
            return Err(rt_err(
                "output_exists",
                format!("--out-dir {} exists and is not a directory", json::path(out_dir)),
            )
            .hint("pass a folder path for `--out-dir`"));
        }
    }
    let env_name = args.env.as_deref().map(validate_env_name).transpose()?;
    if args.tensor_cores {
        folo_gpu::context::request_tensor_cores();
    }
    let device = resolve_world_device("omni rollout", &args.device)?;
    let (loaded, meta) =
        load_omni_model_checked(&args.model, args.vae.as_deref(), device, "omni rollout", |meta| {
            if (args.color_feedback || args.motion_feedback)
                && (meta.model.latent_space || meta.model.latent_channels != 3)
            {
                return Err(crate::world::invalid_config(if args.motion_feedback {
                    "--motion-feedback requires an RGB pixel model"
                } else {
                    "--color-feedback requires an RGB pixel model"
                }));
            }
            Ok(())
        })?;
    match loaded {
        LoadedOmniModel::Pixel(model) => rollout_with_model(model, meta, args, env_name, device, out),
        LoadedOmniModel::Latent(model) => rollout_with_model(model, meta, args, env_name, device, out),
    }
}

fn rollout_with_model<M: OmniModel>(
    model: M,
    meta: OmniWeightsMeta,
    args: OmniRolloutArgs,
    env_name: Option<String>,
    device: Device,
    out: Out,
) -> Result<(), CliError> {
    let (ctx_len, target_size) = (meta.model.context_len, model_size_u32(&meta));
    let class_names = meta.model.class_names.clone();
    let solver = args.solver.map_or(meta.default_solver, |s| s.to_solver());
    let denoise_steps = args.denoise_steps.unwrap_or(meta.default_denoise_steps);
    let sample = args
        .forecast_noise
        .apply(SampleConfig::new(solver, denoise_steps))
        .with_color_feedback(args.color_feedback)
        .with_motion_feedback(args.motion_feedback)
        .with_cfg_scale(normalize_zero(args.cfg));
    let nms = NmsConfig { conf: args.conf, iou: args.iou, ..NmsConfig::default() };

    let (inputs, source_kind) = if let Some(ref env_id) = env_name {
        let inp = prepare_env_rollout(
            env_id,
            target_size,
            ctx_len,
            &meta.model.action,
            meta.action_space.as_ref(),
            args.actions.as_deref(),
            args.horizon,
            args.policy,
            args.seed,
            0x0A11_2011,
        )?;
        (inp, "env")
    } else if let Some(ref img_path) = args.image {
        let space = resolve_omni_action_space(&meta);
        let img = fit_frame(load_rgb_image(img_path)?, target_size);
        let explicit = args
            .actions
            .as_deref()
            .map(|spec| parse_actions(spec, &meta.model.action, Some(&space)))
            .transpose()?;
        let horizon =
            args.horizon.or_else(|| explicit.as_ref().map(Vec::len)).unwrap_or(DEFAULT_ROLLOUT_HORIZON);
        let def_act = default_action(&meta.model.action);
        let actions: Vec<Action> = (0..horizon)
            .map(|i| explicit.as_ref().map_or_else(|| def_act.clone(), |l| l[i % l.len()].clone()))
            .collect();
        (
            RolloutInputs {
                ctx_frames: vec![img],
                ctx_actions: Vec::new(),
                actions,
                gt_frames: None,
                action_space: space,
            },
            "image",
        )
    } else {
        let data_path = args.dataset.as_deref().expect("clap group requires source");
        let inp = prepare_dataset_rollout(
            data_path,
            args.split,
            args.episode,
            target_size,
            ctx_len,
            &meta.model.action,
            meta.action_space.as_ref(),
            args.actions.as_deref(),
            args.horizon,
        )?;
        (inp, "dataset")
    };

    if let Some(ref out_dir) = args.out_dir {
        if out_dir.exists() {
            for step_num in 1..=inputs.actions.len() {
                let p = out_dir.join(format!("step_{step_num:04}.png"));
                if std::fs::symlink_metadata(&p).is_ok() {
                    return Err(rt_err(
                        "output_exists",
                        format!("{} already exists; omni rollout never overwrites", json::path(&p)),
                    )
                    .hint("pick a new --out-dir or delete existing step PNGs first"));
                }
            }
        }
        std::fs::create_dir_all(out_dir)
            .map_err(|e| io_err(format!("cannot create {}: {e}", json::path(out_dir))))?;
    }

    let t_all = Instant::now();
    let mut engine =
        OmniRolloutEngine::new(model, sample, args.seed).map_err(|e| omni_error("omni rollout", e))?;
    engine
        .reset_frames_with_actions(
            &inputs.ctx_frames,
            &inputs.ctx_actions,
            Some(mix_seed(&[args.seed, 0x0A11_2012])),
        )
        .map_err(|e| omni_error("omni rollout", e))?;

    let (mut total_step_ms, mut saved_frames) = (0.0f64, Vec::new());
    let mut filter = args.refine_forecast_boxes.then(ForecastBoxFilter::default);
    for (i, act) in inputs.actions.iter().enumerate() {
        let t0 = Instant::now();
        let step = engine.step(act).map_err(|e| omni_error("omni rollout", e))?;
        let frame = step.frame_image().map_err(|e| omni_error("omni rollout", e))?;
        let mut anticipated_raw = step
            .anticipated_detections(engine.omni_model(), &nms, DEFAULT_IOU_FUSION_ALPHA)
            .map_err(|e| omni_error("omni rollout", e))?;
        if let Some(filter) = &mut filter {
            refine_decoded(filter, &mut anticipated_raw, args.conf)?;
        }
        let reward = step.reward().map_err(|e| omni_error("omni rollout", e))?;
        let done = step.done().map_err(|e| omni_error("omni rollout", e))?;
        let done_prob = step.done_prob().map_err(|e| omni_error("omni rollout", e))?;
        let step_ms = t0.elapsed().as_secs_f64() * 1000.0;
        total_step_ms += step_ms;

        let anticipated =
            detections_to_scored_boxes(&anticipated_raw, &class_names, target_size, target_size);
        let step_psnr = inputs.gt_frames.as_deref().and_then(|gts| {
            psnr(&frame, &gts[i]).ok().map(|p| if p.is_finite() { p.clamp(0.0, 100.0) } else { 100.0 })
        });
        let done_str = done.map(done_label);
        let action_desc = describe_action(act, Some(&inputs.action_space));
        let frame_path = if let Some(ref out_dir) = args.out_dir {
            let p = out_dir.join(format!("step_{:04}.png", step.step));
            write_frame_png(&p, &frame)?;
            saved_frames.push(json::path(&p));
            Some(p)
        } else {
            None
        };

        out.record(&json!({
            "event": "step",
            "step": step.step,
            "action": act,
            "action_desc": action_desc,
            "anticipated_detections": anticipated,
            "reward": reward,
            "done": done_str,
            "done_prob": done_prob,
            "psnr": step_psnr,
            "frame_path": frame_path.as_deref().map(json::path),
            "step_ms": step_ms,
        }));
        let rew_s = reward.map_or_else(String::new, |r| format!("  rew={r:+.3}"));
        let done_s = done_str.map_or_else(String::new, |d| format!("  done={d}"));
        let psnr_s = step_psnr.map_or_else(String::new, |p| format!("  psnr={p:.2}dB"));
        out.human(format!(
            "  step {:>3}  action={action_desc}  dets={:<3}{rew_s}{done_s}{psnr_s}  {step_ms:.2} ms",
            step.step,
            anticipated.len(),
        ));
    }

    let n = inputs.actions.len().max(1) as f64;
    let mean_step_ms = total_step_ms / n;
    let fps = if mean_step_ms > 0.0 { 1000.0 / mean_step_ms } else { 0.0 };
    let secs = t_all.elapsed().as_secs_f64();
    out.record(&json!({
        "event": "done",
        "model": json::path(&args.model),
        "vae": args.vae.as_deref().map(json::path),
        "latent_space": meta.model.latent_space,
        "scale": meta.model.scale.as_str(),
        "source": source_kind,
        "env": env_name,
        "image": args.image.as_deref().map(json::path),
        "dataset": args.dataset.as_deref().map(json::path),
        "device": device_label(device),
        "tensor_cores": args.tensor_cores,
        "solver": solver_name(solver),
        "denoise_steps": denoise_steps,
        "color_feedback": sample.color_feedback,
            "motion_feedback": sample.motion_feedback,
        "forecast_noise": args.forecast_noise,
        "refine_forecast_boxes": args.refine_forecast_boxes,
        "horizon": inputs.actions.len(),
        "steps": inputs.actions.len(),
        "mean_step_ms": mean_step_ms,
        "fps": fps,
        "has_ground_truth": inputs.gt_frames.is_some(),
        "out_dir": args.out_dir.as_deref().map(json::path),
        "saved_frames": saved_frames,
        "seconds": secs,
    }));
    out.human(format!(
        "omni rollout ({source_kind}, {} {} steps)  {} step(s)  {mean_step_ms:.2} ms/step ({fps:.1} FPS) in {secs:.2}s",
        solver_name(solver),
        denoise_steps,
        inputs.actions.len(),
    ));
    Ok(())
}

fn refine_decoded(
    filter: &mut ForecastBoxFilter,
    detections: &mut Vec<Detection>,
    conf: f32,
) -> Result<(), CliError> {
    // A DFL prediction concentrated at distance zero can round both edges
    // to the anchor. Omit these boxes just as the output conversion does.
    // Still advance the trajectory when no valid candidates remain.
    detections.retain(|d| d.bbox.x1 < d.bbox.x2 && d.bbox.y1 < d.bbox.y2);
    filter.update(detections).map_err(|e| omni_error("omni rollout", e))?;
    detections.retain(|d| d.score > conf);
    Ok(())
}

fn write_frame_png(path: &Path, img: &Image) -> Result<(), CliError> {
    let rgb = RgbImage::from_raw(img.width, img.height, img.data.clone())
        .ok_or_else(|| rt_err("internal", "predicted frame buffer size mismatch"))?;
    let mut buf = Cursor::new(Vec::new());
    rgb.write_to(&mut buf, ImageFormat::Png)
        .map_err(|e| io_err(format!("failed to encode PNG {}: {e}", json::path(path))))?;
    write_png_bytes_atomic("omni rollout", path, &buf.into_inner())
}

#[cfg(test)]
mod tests {
    use super::*;
    use folo_vision::boxes::Xyxy;

    #[test]
    fn collapsed_dfl_boxes_do_not_abort_or_skip_a_forecast_step() {
        let valid = Detection { bbox: Xyxy::new(4., 5., 12., 15.), class: 0, score: 0.8 };
        let collapsed = Detection { bbox: Xyxy::new(8., 4., 8., 12.), score: 0.95, ..valid };
        let mut filter = ForecastBoxFilter::default();
        let mut boxes = vec![collapsed, valid];
        refine_decoded(&mut filter, &mut boxes, 0.25).unwrap();
        assert_eq!(boxes, [valid]);

        // Empty steps break support without resetting the horizon discount.
        let mut empty = vec![collapsed];
        refine_decoded(&mut filter, &mut empty, 0.25).unwrap();
        assert!(empty.is_empty());
        refine_decoded(&mut filter, &mut boxes, 0.25).unwrap();
        assert_eq!(boxes.len(), 1);
        let expected = valid.score * 0.75 * (26. / 30.);
        assert!((boxes[0].score - expected).abs() < 1e-6);
    }
}
