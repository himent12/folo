//! `folo omni detect`: single-image detection (`FoloOmniModel::detect_image`) or streaming
//! temporal predictive detection (`TemporalDetectEngine`) over frame sequences or world dataset
//! episodes, with `--predictive-fusion on|off` and optional multi-step `--anticipate <H>`.

use std::time::Instant;

use folo_api::{OmniForecastStep, ScoredBox, json};
use folo_data::Split;
use folo_data::world::{Action, ActionSpace, WorldDataset};
use folo_omni::TemporalDetectEngine;
use folo_vision::model::v2::DEFAULT_IOU_FUSION_ALPHA;
use folo_vision::nms::NmsConfig;
use serde_json::json;

use crate::bench::{not_found_err, rt_err};
use crate::cli::{OmniDetectArgs, SplitArg, bounds};
use crate::output::{CliError, Out};
use crate::world::rollout::{fit_frame, parse_actions};
use crate::world::{
    device_label, invalid_config, open_world_dataset, resolve_world_device, world_data_error,
};

use super::{
    check_omni_action_space_compat, default_action, detections_to_scored_boxes, list_frame_files,
    load_omni_model, load_rgb_image, model_size_u32, omni_error, resolve_omni_action_space,
};

pub(super) fn detect(args: OmniDetectArgs, out: Out) -> Result<(), CliError> {
    if let Some(mf) = args.max_frames
        && !bounds::POSITIVE_INT.contains_u64(mf as u64)
    {
        return Err(invalid_config("--max-frames must be at least 1"));
    }
    if !bounds::UNIT_INTERVAL.contains_f64(f64::from(args.conf)) {
        return Err(invalid_config(format!("--conf must be finite in 0..=1, got {}", args.conf)));
    }
    if !bounds::UNIT_INTERVAL.contains_f64(f64::from(args.iou)) {
        return Err(invalid_config(format!("--iou must be finite in 0..=1, got {}", args.iou)));
    }
    if !bounds::POSITIVE_INT.contains_u64(args.max_det as u64) {
        return Err(invalid_config("--max-det must be at least 1"));
    }

    let device = resolve_world_device("omni detect", &args.device)?;
    let (model, meta) = load_omni_model(&args.model, device)?;
    let target_size = model_size_u32(&meta);
    let class_names = meta.model.class_names.clone();
    let nms = NmsConfig { conf: args.conf, iou: args.iou, max_det: args.max_det, ..NmsConfig::default() };
    let iou_alpha = DEFAULT_IOU_FUSION_ALPHA;
    let action_space = resolve_omni_action_space(&meta);
    let explicit_actions = args
        .actions
        .as_deref()
        .map(|spec| parse_actions(spec, &meta.model.action, Some(&action_space)))
        .transpose()?;

    let t0 = Instant::now();
    if let Some(ref img_path) = args.image
        && args.anticipate == 0
    {
        let img = load_rgb_image(img_path)?;
        let (orig_w, orig_h) = (img.width, img.height);
        let resized = fit_frame(img, target_size);
        let scale_xy = (orig_w != target_size[0] || orig_h != target_size[1])
            .then_some([orig_w as f32 / target_size[0] as f32, orig_h as f32 / target_size[1] as f32]);

        let tf = Instant::now();
        let dets = model.detect_image(&resized, &nms, iou_alpha).map_err(|e| omni_error("omni detect", e))?;
        let step_ms = tf.elapsed().as_secs_f64() * 1000.0;
        let boxes = detections_to_scored_boxes(&dets, &class_names, scale_xy);
        let secs = t0.elapsed().as_secs_f64();

        out.record(&json!({
            "event": "frame",
            "frame_index": 0,
            "file": json::path(img_path),
            "image": [orig_w, orig_h],
            "used_prior": false,
            "detections": boxes,
            "step_ms": step_ms,
        }));
        out.record(&json!({
            "event": "done",
            "mode": "single",
            "model": json::path(&args.model),
            "scale": meta.model.scale.as_str(),
            "device": device_label(device),
            "predictive_fusion": args.predictive_fusion.is_on(),
            "frames": 1,
            "total_detections": boxes.len(),
            "anticipate_horizon": 0,
            "mean_ms": step_ms,
            "detections": boxes,
            "anticipated": Vec::<OmniForecastStep>::new(),
            "seconds": secs,
        }));
        out.human(format!(
            "omni detect (single)  {}  {} box(es)  {step_ms:.2} ms",
            json::path(img_path),
            boxes.len(),
        ));
        return Ok(());
    }

    // Temporal mode: single image + --anticipate, --frames DIR, or --dataset DIR.
    let (frames, prev_actions, tail_actions, source_kind) = if let Some(ref img_path) = args.image {
        let img = fit_frame(load_rgb_image(img_path)?, target_size);
        (vec![img], vec![None], Vec::new(), "image")
    } else if let Some(ref dir) = args.frames {
        let paths = list_frame_files(dir)?;
        let limit = args.max_frames.unwrap_or(paths.len()).min(paths.len());
        let mut imgs = Vec::with_capacity(limit);
        for p in &paths[..limit] {
            imgs.push(fit_frame(load_rgb_image(p)?, target_size));
        }
        let acts = vec![None; imgs.len()];
        (imgs, acts, Vec::new(), "frames")
    } else {
        let data_path = args.dataset.as_deref().expect("clap group requires input");
        let loaded = open_world_dataset(data_path)?;
        let split_arg = args.split.unwrap_or(SplitArg::Val);
        let split: Split = split_arg.into();
        let split_ds = loaded.split(split);
        if split_ds.is_empty() {
            return Err(rt_err(
                "invalid_dataset",
                format!("split `{split}` in {} has no episodes", json::path(data_path)),
            )
            .hint("pass `--split train` or generate a dataset with a non-empty validation split"));
        }
        let ep_idx = args.episode.unwrap_or(0);
        if ep_idx >= split_ds.len() {
            return Err(not_found_err(
                "world_episode_not_found",
                format!(
                    "episode index {ep_idx} is out of range for split `{split}` (has {} episode(s))",
                    split_ds.len()
                ),
            )
            .hint(format!("pass `--episode` in 0..{}", split_ds.len())));
        }
        check_omni_action_space_compat(&meta, split_ds.action_space(), "dataset")?;
        let ep_len = split_ds.episode_len(ep_idx);
        if ep_len == 0 {
            return Err(rt_err("invalid_dataset", format!("episode {ep_idx} has zero frames")));
        }
        let limit = args.max_frames.unwrap_or(ep_len).min(ep_len);
        let trans = split_ds.get_transitions(ep_idx).map_err(|e| world_data_error(e, data_path))?;
        let ds_space = split_ds.action_space();
        let mut imgs = Vec::with_capacity(limit);
        let mut prev_acts = Vec::with_capacity(limit);
        for k in 0..limit {
            let f = split_ds.get_frame(ep_idx, k).map_err(|e| world_data_error(e, data_path))?;
            imgs.push(fit_frame(f, target_size));
            if k == 0 {
                prev_acts.push(None);
            } else {
                prev_acts.push(extract_transition_action(ds_space, &trans, k - 1));
            }
        }
        let mut tail = Vec::new();
        for k in limit..ep_len {
            if let Some(a) = extract_transition_action(ds_space, &trans, k - 1) {
                tail.push(a);
            }
        }
        (imgs, prev_acts, tail, "dataset")
    };

    let mut engine = TemporalDetectEngine::new(model, nms, iou_alpha)
        .map_err(|e| omni_error("omni detect", e))?
        .with_predictive_fusion(args.predictive_fusion.is_on());

    let mut total_detections = 0usize;
    let mut total_ms = 0.0f64;
    let mut last_detections: Vec<ScoredBox> = Vec::new();

    for (idx, frame) in frames.iter().enumerate() {
        let tf = Instant::now();
        let step_out = if idx == 0 {
            engine.reset(frame, args.seed).map_err(|e| omni_error("omni detect", e))?
        } else {
            engine.detect_next(frame, prev_actions[idx].as_ref()).map_err(|e| omni_error("omni detect", e))?
        };
        let step_ms = tf.elapsed().as_secs_f64() * 1000.0;
        total_ms += step_ms;

        let boxes = detections_to_scored_boxes(&step_out.detections, &class_names, None);
        let anticipated = detections_to_scored_boxes(&step_out.anticipated_detections, &class_names, None);
        total_detections += boxes.len();
        last_detections = boxes.clone();

        out.record(&json!({
            "event": "frame",
            "frame_index": step_out.frame_index,
            "used_prior": step_out.used_prior,
            "detections": boxes,
            "anticipated_detections": anticipated,
            "reward": step_out.reward,
            "done_prob": step_out.done_prob,
            "step_ms": step_ms,
        }));
        out.human(format!(
            "  frame {:>4}  dets={:<3}  next_dets={:<3}  prior={}  {step_ms:.2} ms",
            step_out.frame_index,
            boxes.len(),
            anticipated.len(),
            if step_out.used_prior { "on" } else { "off" },
        ));
    }

    let mut anticipated_steps: Vec<OmniForecastStep> = Vec::new();
    if args.anticipate > 0 {
        let def_act = default_action(&meta.model.action);
        let plan_actions: Vec<Action> = (0..args.anticipate)
            .map(|i| {
                if let Some(ref list) = explicit_actions {
                    list[i % list.len()].clone()
                } else if let Some(act) = tail_actions.get(i) {
                    act.clone()
                } else {
                    def_act.clone()
                }
            })
            .collect();
        let forecast = engine.anticipate(&plan_actions).map_err(|e| omni_error("omni detect", e))?;
        for step in forecast {
            let boxes = detections_to_scored_boxes(&step.detections, &class_names, None);
            let wire = OmniForecastStep {
                horizon: step.horizon as u32,
                detections: boxes,
                reward: step.reward,
                done_prob: step.done_prob,
            };
            out.record(&json!({
                "event": "anticipate",
                "horizon": wire.horizon,
                "detections": wire.detections,
                "reward": wire.reward,
                "done_prob": wire.done_prob,
            }));
            out.human(format!("  anticipate +{:<2}  dets={:<3}", wire.horizon, wire.detections.len(),));
            anticipated_steps.push(wire);
        }
    }

    let mean_ms = total_ms / frames.len().max(1) as f64;
    let secs = t0.elapsed().as_secs_f64();
    out.record(&json!({
        "event": "done",
        "mode": "temporal",
        "source": source_kind,
        "model": json::path(&args.model),
        "scale": meta.model.scale.as_str(),
        "device": device_label(device),
        "predictive_fusion": args.predictive_fusion.is_on(),
        "frames": frames.len(),
        "total_detections": total_detections,
        "anticipate_horizon": args.anticipate,
        "mean_ms": mean_ms,
        "detections": last_detections,
        "anticipated": anticipated_steps,
        "seconds": secs,
    }));
    out.human(format!(
        "omni detect (temporal, {source_kind}, fusion={})  {} frame(s), {} total box(es), {mean_ms:.2} ms/frame in {secs:.2}s",
        if args.predictive_fusion.is_on() { "on" } else { "off" },
        frames.len(),
        total_detections,
    ));
    Ok(())
}

fn extract_transition_action(
    space: &ActionSpace,
    trans: &folo_data::world::EpisodeTransitions,
    idx: usize,
) -> Option<Action> {
    match space {
        ActionSpace::Discrete { .. } => trans.actions_discrete.get(idx).copied().map(Action::Discrete),
        ActionSpace::Continuous { dim, .. } => {
            let start = idx.checked_mul(*dim)?;
            let end = start.checked_add(*dim)?;
            trans.actions_continuous.get(start..end).map(|s| Action::Continuous(s.to_vec()))
        }
    }
}
