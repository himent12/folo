//! `folo omni detect`: single-image detection (`FoloOmniModel::detect_image`) or streaming
//! temporal predictive detection (`TemporalDetectEngine`) over frame sequences or world dataset
//! episodes, with `--predictive-fusion on|off` and optional multi-step `--anticipate <H>`.

use std::path::PathBuf;
use std::time::Instant;

use folo_api::{OmniForecastStep, ScoredBox, json};
use folo_data::world::{Action, ActionSpace, EpisodeTransitions, LoadedWorldDataset, WorldDataset};
use folo_data::{Image, Split};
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
    if args.no_anticipate && args.anticipate > 0 {
        return Err(invalid_config(format!(
            "--no-anticipate cannot be combined with --anticipate {} (> 0)",
            args.anticipate
        )));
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

    if args.tensor_cores {
        folo_gpu::context::request_tensor_cores();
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

        let tf = Instant::now();
        let dets = model.detect_image(&resized, &nms, iou_alpha).map_err(|e| omni_error("omni detect", e))?;
        let step_ms = tf.elapsed().as_secs_f64() * 1000.0;
        let boxes = detections_to_scored_boxes(&dets, &class_names, target_size, [orig_w, orig_h]);
        let secs = t0.elapsed().as_secs_f64();

        let mut frame_rec = json!({
            "event": "frame",
            "frame_index": 0,
            "file": json::path(img_path),
            "image": [orig_w, orig_h],
            "used_prior": false,
            "detections": boxes,
            "step_ms": step_ms,
        });
        folo_api::json::clean_floats(&mut frame_rec);
        out.record(&frame_rec);
        let mut done_rec = json!({
            "event": "done",
            "mode": "single",
            "model": json::path(&args.model),
            "scale": meta.model.scale.as_str(),
            "device": device_label(device),
            "predictive_fusion": args.predictive_fusion.is_on(),
            "emit_anticipated": !args.no_anticipate,
            "emit_reward_done": !args.no_reward_done,
            "tensor_cores": args.tensor_cores,
            "frames": 1,
            "total_detections": boxes.len(),
            "anticipate_horizon": 0,
            "mean_ms": step_ms,
            "detections": boxes,
            "anticipated": Vec::<OmniForecastStep>::new(),
            "seconds": secs,
        });
        folo_api::json::clean_floats(&mut done_rec);
        out.record(&done_rec);
        out.human(format!(
            "omni detect (single)  {}  {} box(es)  {step_ms:.2} ms",
            json::path(img_path),
            boxes.len(),
        ));
        return Ok(());
    }

    // Temporal mode: stream frames one-at-a-time from `--image` (+ `--anticipate`), `--frames DIR`,
    // or `--dataset DIR`, keeping each frame's original `[orig_w, orig_h]` for box coordinate scaling.
    let (mut stream, tail_actions, source_kind) = if let Some(ref img_path) = args.image {
        (FrameStream::SingleImage { path: img_path.clone(), yielded: false }, Vec::new(), "image")
    } else if let Some(ref dir) = args.frames {
        let paths = list_frame_files(dir)?;
        let limit = args.max_frames.unwrap_or(paths.len()).min(paths.len());
        (FrameStream::FramesDir { paths, limit, idx: 0 }, Vec::new(), "frames")
    } else {
        let data_path = args.dataset.as_deref().expect("clap group requires input");
        let loaded = open_world_dataset(data_path)?;
        let split_arg = args.split.unwrap_or(SplitArg::Val);
        let split: Split = split_arg.into();
        let (ep_idx, ep_len, limit, trans, ds_space) = {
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
            let ds_space = split_ds.action_space().clone();
            (ep_idx, ep_len, limit, trans, ds_space)
        };
        let mut tail = Vec::new();
        for k in limit..ep_len {
            if let Some(a) = extract_transition_action(&ds_space, &trans, k - 1) {
                tail.push(a);
            }
        }
        (
            FrameStream::Dataset(Box::new(DatasetFrameStream {
                data_path: data_path.to_path_buf(),
                loaded,
                split,
                ep_idx,
                limit,
                idx: 0,
                trans,
                ds_space,
            })),
            tail,
            "dataset",
        )
    };

    let mut engine = TemporalDetectEngine::new(model, nms, iou_alpha)
        .map_err(|e| omni_error("omni detect", e))?
        .with_predictive_fusion(args.predictive_fusion.is_on())
        .with_emit_anticipated(!args.no_anticipate)
        .with_emit_reward_done(!args.no_reward_done);

    let mut frames_processed = 0usize;
    let mut total_detections = 0usize;
    let mut total_ms = 0.0f64;
    let mut last_detections: Vec<ScoredBox> = Vec::new();
    let mut last_orig_size = target_size;

    while let Some(item) = stream.next_frame(target_size)? {
        let idx = frames_processed;
        let [orig_w, orig_h] = item.orig_size;
        last_orig_size = item.orig_size;

        let tf = Instant::now();
        let step_out = if idx == 0 {
            engine.reset(&item.resized, args.seed).map_err(|e| omni_error("omni detect", e))?
        } else {
            engine
                .detect_next(&item.resized, item.prev_action.as_ref())
                .map_err(|e| omni_error("omni detect", e))?
        };
        let step_ms = tf.elapsed().as_secs_f64() * 1000.0;
        total_ms += step_ms;
        frames_processed += 1;

        let boxes =
            detections_to_scored_boxes(&step_out.detections, &class_names, target_size, item.orig_size);
        let anticipated = detections_to_scored_boxes(
            &step_out.anticipated_detections,
            &class_names,
            target_size,
            item.orig_size,
        );
        total_detections += boxes.len();
        last_detections = boxes.clone();

        let mut frame_rec = json!({
            "event": "frame",
            "frame_index": step_out.frame_index,
            "image": [orig_w, orig_h],
            "used_prior": step_out.used_prior,
            "detections": boxes,
            "anticipated_detections": anticipated,
            "reward": step_out.reward,
            "done_prob": step_out.done_prob,
            "step_ms": step_ms,
        });
        folo_api::json::clean_floats(&mut frame_rec);
        out.record(&frame_rec);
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
        let [last_w, last_h] = last_orig_size;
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
            let boxes =
                detections_to_scored_boxes(&step.detections, &class_names, target_size, last_orig_size);
            let wire = OmniForecastStep {
                horizon: step.horizon as u32,
                detections: boxes,
                reward: step.reward,
                done_prob: step.done_prob,
            };
            let mut ant_rec = json!({
                "event": "anticipate",
                "horizon": wire.horizon,
                "image": [last_w, last_h],
                "detections": wire.detections,
                "reward": wire.reward,
                "done_prob": wire.done_prob,
            });
            folo_api::json::clean_floats(&mut ant_rec);
            out.record(&ant_rec);
            out.human(format!("  anticipate +{:<2}  dets={:<3}", wire.horizon, wire.detections.len()));
            anticipated_steps.push(wire);
        }
    }

    let mean_ms = total_ms / frames_processed.max(1) as f64;
    let secs = t0.elapsed().as_secs_f64();
    let mut done_rec = json!({
        "event": "done",
        "mode": "temporal",
        "source": source_kind,
        "model": json::path(&args.model),
        "scale": meta.model.scale.as_str(),
        "device": device_label(device),
        "predictive_fusion": args.predictive_fusion.is_on(),
        "emit_anticipated": !args.no_anticipate,
        "emit_reward_done": !args.no_reward_done,
        "tensor_cores": args.tensor_cores,
        "frames": frames_processed,
        "total_detections": total_detections,
        "anticipate_horizon": args.anticipate,
        "mean_ms": mean_ms,
        "detections": last_detections,
        "anticipated": anticipated_steps,
        "seconds": secs,
    });
    folo_api::json::clean_floats(&mut done_rec);
    out.record(&done_rec);
    out.human(format!(
        "omni detect (temporal, {source_kind}, fusion={})  {} frame(s), {} total box(es), {mean_ms:.2} ms/frame in {secs:.2}s",
        if args.predictive_fusion.is_on() { "on" } else { "off" },
        frames_processed,
        total_detections,
    ));
    Ok(())
}

struct StreamedFrame {
    resized: Image,
    orig_size: [u32; 2],
    prev_action: Option<Action>,
}

struct DatasetFrameStream {
    data_path: PathBuf,
    loaded: LoadedWorldDataset,
    split: Split,
    ep_idx: usize,
    limit: usize,
    idx: usize,
    trans: EpisodeTransitions,
    ds_space: ActionSpace,
}

enum FrameStream {
    SingleImage { path: PathBuf, yielded: bool },
    FramesDir { paths: Vec<PathBuf>, limit: usize, idx: usize },
    Dataset(Box<DatasetFrameStream>),
}

impl FrameStream {
    fn next_frame(&mut self, target_size: [u32; 2]) -> Result<Option<StreamedFrame>, CliError> {
        match self {
            Self::SingleImage { path, yielded } => {
                if *yielded {
                    return Ok(None);
                }
                *yielded = true;
                let img = load_rgb_image(path)?;
                let orig_size = [img.width, img.height];
                Ok(Some(StreamedFrame { resized: fit_frame(img, target_size), orig_size, prev_action: None }))
            }
            Self::FramesDir { paths, limit, idx } => {
                if *idx >= *limit {
                    return Ok(None);
                }
                let p = &paths[*idx];
                *idx += 1;
                let img = load_rgb_image(p)?;
                let orig_size = [img.width, img.height];
                Ok(Some(StreamedFrame { resized: fit_frame(img, target_size), orig_size, prev_action: None }))
            }
            Self::Dataset(ds) => {
                if ds.idx >= ds.limit {
                    return Ok(None);
                }
                let k = ds.idx;
                ds.idx += 1;
                let f = ds
                    .loaded
                    .split(ds.split)
                    .get_frame(ds.ep_idx, k)
                    .map_err(|e| world_data_error(e, &ds.data_path))?;
                let orig_size = [f.width, f.height];
                let prev_action =
                    if k == 0 { None } else { extract_transition_action(&ds.ds_space, &ds.trans, k - 1) };
                Ok(Some(StreamedFrame { resized: fit_frame(f, target_size), orig_size, prev_action }))
            }
        }
    }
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
