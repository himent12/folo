//! `folo omni detect`: single-image detection (`OmniModel::detect_image`, pixel or `--vae` latent)
//! or streaming temporal predictive detection (`TemporalDetectEngine`) over RGB24 stdin, frame sequences
//! or world dataset episodes, with `--predictive-fusion on|off`, optional multi-step `--anticipate <H>`,
//! and opt-in motion-guided adaptive high-resolution crops (`--adaptive-crops <K>`).

mod adaptive;

use std::borrow::Cow;
use std::collections::BTreeSet;
use std::io;
use std::path::PathBuf;
use std::time::Instant;

use folo_api::{OmniForecastStep, ScoredBox, json};
use folo_core::Device;
use folo_data::world::{
    Action, ActionSpace, EpisodeTransitions, LoadedWorldDataset, WorldDataset, resize_frame,
};
use folo_data::{Image, Split};
use folo_omni::{
    OmniModel, OmniTrackConfig, OmniWeightsMeta, TemporalConfidenceConfig, TemporalDetectEngine,
};
use folo_vision::model::v2::DEFAULT_IOU_FUSION_ALPHA;
use folo_vision::nms::NmsConfig;
use folo_vision::track::{TrackConfig, TrackedDetection};
use serde_json::json;

use crate::bench::rt_err;
use crate::cli::{OmniDetectArgs, SplitArg};
use crate::output::{CliError, Out};
use crate::world::rollout::{check_opt_paths, check_pos_opt, check_unit_all, parse_actions};
use crate::world::{
    check_pos, device_label, extract_transition_action, invalid_config, list_frame_files, open_world_dataset,
    open_world_episode, world_data_error,
};

use super::{
    check_omni_action_space_compat, default_action, detections_to_scored_boxes, load_omni_model,
    load_rgb_image, model_size_u32, omni_error, request_tc_and_device, resolve_omni_action_space,
    with_omni_model,
};
use adaptive::{
    AdaptiveCropState, RoiProjector, crop_overview_image, parse_overview_roi, project_detections_to_orig,
    proposals_to_json, stats_to_json, validate_adaptive_args,
};

pub(super) fn detect(args: OmniDetectArgs, out: Out) -> Result<(), CliError> {
    check_opt_paths(&[("--vae", args.vae.as_deref())])?;
    check_pos_opt(&[("--max-frames", args.max_frames)])?;
    if args.no_anticipate && args.anticipate > 0 {
        return Err(invalid_config(format!(
            "--no-anticipate cannot be combined with --anticipate {} (> 0)",
            args.anticipate
        )));
    }
    check_unit_all(&[("--conf", args.conf), ("--iou", args.iou)])?;
    check_pos("--max-det", args.max_det as u64)?;
    validate_adaptive_args(&args)?;

    let device = request_tc_and_device("omni detect", args.tensor_cores, &args.device)?;
    let (loaded, meta) = load_omni_model(&args.model, args.vae.as_deref(), device, "omni detect")?;
    with_omni_model!(loaded, |model| detect_with_model(model, meta, args, device, out))
}

fn attach_adaptive_json(rec: &mut serde_json::Value, crop_out: Option<&folo_omni::AdaptiveCropOutput>) {
    if let Some(co) = crop_out {
        rec["adaptive_crops"] = json!(proposals_to_json(&co.proposals));
        rec["crop_stats"] = stats_to_json(&co.stats);
    }
}

fn filter_and_project(
    dets: &[folo_vision::nms::Detection],
    conf: f32,
    max_det: usize,
    from_size: [u32; 2],
    overview_roi: Option<[u32; 4]>,
    orig_size: [u32; 2],
) -> Vec<folo_vision::nms::Detection> {
    let mut filtered: Vec<_> = dets.iter().filter(|d| d.score >= conf).cloned().collect();
    filtered.truncate(max_det);
    project_detections_to_orig(&filtered, from_size, overview_roi, orig_size)
}

fn detect_with_model<M: OmniModel>(
    model: M,
    meta: OmniWeightsMeta,
    args: OmniDetectArgs,
    device: Device,
    out: Out,
) -> Result<(), CliError> {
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
    let overview_roi = args.overview_roi.as_deref().map(parse_overview_roi).transpose()?;
    let mut adaptive = AdaptiveCropState::maybe_new(&args, &meta, device, iou_alpha)?;

    let t0 = Instant::now();
    if let Some(ref img_path) = args.image
        && args.anticipate == 0
        && !args.track
        && !args.temporal_confidence
    {
        let img = load_rgb_image(img_path)?;
        let orig_size = [img.width, img.height];
        let [orig_w, orig_h] = orig_size;
        let overview_src: Cow<'_, Image> = match overview_roi {
            Some(roi) => Cow::Owned(crop_overview_image(&img, roi)?),
            None => Cow::Borrowed(&img),
        };
        let resized: Cow<'_, Image> = if [overview_src.width, overview_src.height] == target_size {
            overview_src
        } else {
            Cow::Owned(resize_frame(&overview_src, target_size, Default::default()))
        };

        let tf = Instant::now();
        let dets = model.detect_image(&resized, &nms, iou_alpha).map_err(|e| omni_error("omni detect", e))?;
        let full_orig = project_detections_to_orig(&dets, target_size, overview_roi, orig_size);
        let (boxes, crop_out) = if let Some(ref mut ad) = adaptive {
            let co = ad.run_frame(&model, &img, &full_orig)?;
            let boxes = detections_to_scored_boxes(&co.detections, &class_names, orig_size, orig_size);
            (boxes, Some(co))
        } else {
            (detections_to_scored_boxes(&full_orig, &class_names, orig_size, orig_size), None)
        };
        let step_ms = tf.elapsed().as_secs_f64() * 1000.0;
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
        attach_adaptive_json(&mut frame_rec, crop_out.as_ref());
        out.record(&frame_rec);

        let done_rec = build_detect_done_record(
            &args,
            &meta,
            device,
            "single",
            None,
            1,
            boxes.len(),
            0,
            step_ms,
            &boxes,
            &[],
            secs,
            adaptive.as_ref(),
        );
        out.record(&done_rec);
        let crop_note = adaptive.as_ref().map_or(String::new(), |ad| format!("  crops={}", ad.total_crops()));
        out.human(format!(
            "omni detect (single)  {}  {} box(es){crop_note}  {step_ms:.2} ms",
            json::path(img_path),
            boxes.len(),
        ));
        return Ok(());
    }

    // Keep each temporal frame's original dimensions for box coordinate scaling.
    let (mut stream, tail_actions, source_kind) = if let Some(ref img_path) = args.image {
        (FrameStream::Files(vec![img_path.clone()]), Vec::new(), "image")
    } else if let Some(ref dir) = args.frames {
        let paths = list_frame_files(dir, "add at least one PNG/JPEG frame to the directory")?;
        (FrameStream::Files(paths), Vec::new(), "frames")
    } else if let Some([width, height]) = args.stdin_rgb24 {
        let image = Image::new(width, height, [0; 3]);
        (FrameStream::Stdin { image, tagged: args.reset_tags }, Vec::new(), "stdin")
    } else {
        let data_path = args.dataset.as_deref().expect("clap group requires input");
        let loaded = open_world_dataset(data_path)?;
        let split: Split = args.split.unwrap_or(SplitArg::Val).into();
        let (ep_idx, ep_len, limit, trans, ds_space) = {
            let (split_ds, ep_idx) = open_world_episode(&loaded, data_path, split, args.episode)?;
            check_omni_action_space_compat(&meta, split_ds.action_space(), "dataset")?;
            let ep_len = split_ds.episode_len(ep_idx);
            if ep_len == 0 {
                return Err(rt_err("invalid_dataset", format!("episode {ep_idx} has zero frames")));
            }
            let limit = args.max_frames.unwrap_or(ep_len).min(ep_len);
            let trans = split_ds.get_transitions(ep_idx).map_err(|e| world_data_error(e, data_path))?;
            (ep_idx, ep_len, limit, trans, split_ds.action_space().clone())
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
                trans,
                ds_space,
            })),
            tail,
            "dataset",
        )
    };

    let track_cfg = args.track.then(|| {
        let mut tcfg = TrackConfig::default();
        // `folo omni detect --track` uses `--conf` as its single confidence control: align ByteTrack's
        // stage-1/creation thresholds to `args.conf` while keeping stage-2 recovery below it.
        tcfg.high_thresh = args.conf;
        tcfg.new_track_thresh = args.conf;
        tcfg.low_thresh = (args.conf * 0.4).min(tcfg.low_thresh);
        if let Some(buf) = args.track_buffer {
            tcfg.track_buffer = buf;
        }
        tcfg
    });
    // Keep low-confidence candidates reachable when ByteTrack (`--track`) or causal temporal
    // confidence accumulation (`--temporal-confidence`) is enabled; reported `detections` are still
    // filtered at `args.conf` after host-side temporal filtering.
    let mut engine_nms = nms;
    if let Some(ref tcfg) = track_cfg {
        engine_nms.conf = engine_nms.conf.min(tcfg.low_thresh);
    }
    // Only lower `engine_nms.conf` and raise `engine_nms.max_det` for standalone
    // `--temporal-confidence`; when `--adaptive-crops` is active, overview detections stay gated at
    // `--conf` (preventing sub-threshold overview boxes from suppressing strong crops during Step-3
    // full-frame protection) while crop detections use the internal `0.05` floor in `AdaptiveCropState`.
    if args.temporal_confidence && adaptive.is_none() {
        engine_nms.conf = engine_nms.conf.min(0.05);
        engine_nms.max_det = engine_nms.max_det.max(NmsConfig::default().max_det);
    }
    let mut engine = TemporalDetectEngine::new(model, engine_nms, iou_alpha)
        .map_err(|e| omni_error("omni detect", e))?
        .with_predictive_fusion(args.predictive_fusion.is_on())
        .with_emit_anticipated(!args.no_anticipate)
        .with_emit_reward_done(!args.no_reward_done);
    // When `--adaptive-crops` is active, temporal confidence filtering runs post-merge in full
    // source-frame coordinates inside `AdaptiveCropState` (and feeds confirmed moving predictions
    // back into next-frame crop hints) rather than pre-crop on the downscaled overview alone.
    if args.temporal_confidence && adaptive.is_none() {
        engine = engine
            .with_temporal_confidence(TemporalConfidenceConfig::recommended())
            .map_err(|e| omni_error("omni detect", e))?;
    }
    if let Some(tcfg) = track_cfg {
        engine = engine
            .with_tracker(OmniTrackConfig { track: tcfg, ..OmniTrackConfig::default() })
            .map_err(|e| omni_error("omni detect", e))?;
    }
    let has_calibration = meta.calibration.is_some();
    if let Some(cal) = meta.calibration {
        engine = engine.with_calibration(cal);
    }

    let mut frames_processed = 0usize;
    let mut total_detections = 0usize;
    let mut total_ms = 0.0f64;
    let mut last_detections: Vec<ScoredBox> = Vec::new();
    let mut last_tracks: Vec<serde_json::Value> = Vec::new();
    let mut clip_index: u64 = 0;
    let mut unique_tracks: BTreeSet<(u64, u64)> = BTreeSet::new();
    let mut last_orig_size = target_size;
    let keep_orig = adaptive.is_some();

    // A pipe client may read only stdout. Stop producing as soon as its reader closes.
    let stream_json = out.json && args.stdin_rgb24.is_some();
    let emit = |value: &serde_json::Value| -> Result<(), CliError> {
        if stream_json {
            out.try_record(value).map_err(|e| rt_err("io_error", format!("writing RGB24 output: {e}")))
        } else {
            out.record(value);
            Ok(())
        }
    };

    for idx in 0..args.max_frames.unwrap_or(usize::MAX) {
        let Some(item) = stream.next_frame(target_size, overview_roi, idx, keep_orig)? else { break };
        let [orig_w, orig_h] = item.orig_size;
        let orig_size_changed = idx > 0 && item.orig_size != last_orig_size;
        last_orig_size = item.orig_size;

        let tf = Instant::now();
        let orig_frame: &Image = item.orig.as_deref().unwrap_or(&item.resized);
        let is_clip_start = idx == 0 || item.reset;
        let cut_check = match adaptive.as_mut() {
            Some(ad) => Some(ad.evaluate_source_cut(orig_frame, is_clip_start)?),
            None => None,
        };
        let reset_engine = is_clip_start || cut_check.as_ref().is_some_and(|c| c.triggered);
        if idx > 0 && reset_engine {
            clip_index += 1;
        }
        let step_out = if reset_engine {
            if let Some(ref mut ad) = adaptive
                && !is_clip_start
            {
                ad.reset_for_cut();
            }
            engine.reset(&item.resized, args.seed).map_err(|e| omni_error("omni detect", e))?
        } else {
            if args.temporal_confidence && adaptive.is_none() && orig_size_changed {
                engine.reset_temporal_confidence();
            }
            engine
                .detect_next(&item.resized, item.prev_action.as_ref())
                .map_err(|e| omni_error("omni detect", e))?
        };

        let full_orig = filter_and_project(
            &step_out.detections,
            args.conf,
            args.max_det,
            target_size,
            overview_roi,
            item.orig_size,
        );
        let ant_orig = filter_and_project(
            &step_out.anticipated_detections,
            args.conf,
            args.max_det,
            target_size,
            overview_roi,
            item.orig_size,
        );

        let (boxes, crop_out) = if let Some(ref mut ad) = adaptive {
            let co = ad.run_frame(engine.model(), orig_frame, &full_orig)?;
            ad.update_causal_hints(
                &step_out.tracks,
                &co.detections,
                target_size,
                overview_roi,
                item.orig_size,
                args.track,
            );
            if let Some(check) = cut_check {
                ad.commit_source_cut(orig_frame, check);
            }
            let boxes =
                detections_to_scored_boxes(&co.detections, &class_names, item.orig_size, item.orig_size);
            (boxes, Some(co))
        } else {
            (detections_to_scored_boxes(&full_orig, &class_names, item.orig_size, item.orig_size), None)
        };
        let step_ms = tf.elapsed().as_secs_f64() * 1000.0;
        total_ms += step_ms;
        frames_processed += 1;

        let anticipated = detections_to_scored_boxes(&ant_orig, &class_names, item.orig_size, item.orig_size);
        total_detections += boxes.len();
        let tracks_json = if args.track {
            for tr in &step_out.tracks {
                unique_tracks.insert((clip_index, tr.track_id));
            }
            Some(tracks_to_json(&step_out.tracks, &class_names, target_size, overview_roi, item.orig_size))
        } else {
            None
        };

        let mut frame_rec = json!({
            "event": "frame",
            "frame_index": idx,
            "image": [orig_w, orig_h],
            "used_prior": step_out.used_prior,
            "detections": boxes,
            "anticipated_detections": anticipated,
            "reward": step_out.reward,
            "done_prob": step_out.done_prob,
            "step_ms": step_ms,
        });
        if let Some(ref trs) = tracks_json {
            frame_rec["clip_index"] = json!(clip_index);
            frame_rec["tracks"] = json!(trs);
        }
        attach_adaptive_json(&mut frame_rec, crop_out.as_ref());
        emit(&frame_rec)?;
        if !stream_json {
            let track_col =
                tracks_json.as_ref().map_or(String::new(), |t| format!("  tracks={:<3}", t.len()));
            let crop_col = crop_out
                .as_ref()
                .map_or(String::new(), |co| format!("  crops={:<2}", co.stats.crops_executed));
            out.human(format!(
                "  frame {idx:>4}  dets={:<3}  next_dets={:<3}{track_col}{crop_col}  prior={}  {step_ms:.2} ms",
                boxes.len(),
                anticipated.len(),
                if step_out.used_prior { "on" } else { "off" },
            ));
        }
        last_detections = boxes;
        if let Some(trs) = tracks_json {
            last_tracks = trs;
        }
    }

    let mut anticipated_steps: Vec<OmniForecastStep> = Vec::new();
    if args.anticipate > 0 && frames_processed > 0 {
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
        let forecast = if has_calibration {
            engine.anticipate_calibrated(&plan_actions)
        } else {
            engine.anticipate(&plan_actions)
        }
        .map_err(|e| omni_error("omni detect", e))?;
        for step in forecast {
            let step_orig = filter_and_project(
                &step.detections,
                args.conf,
                args.max_det,
                target_size,
                overview_roi,
                last_orig_size,
            );
            let boxes = detections_to_scored_boxes(&step_orig, &class_names, last_orig_size, last_orig_size);
            let wire = OmniForecastStep {
                horizon: step.horizon as u32,
                detections: boxes,
                reward: step.reward,
                done_prob: step.done_prob,
                uncertainty: step.uncertainty.as_ref().map(|u| u.to_api_summary()),
            };
            let mut rec = json!({
                "event": "anticipate",
                "horizon": wire.horizon,
                "image": [last_w, last_h],
                "detections": wire.detections,
                "reward": wire.reward,
                "done_prob": wire.done_prob,
            });
            if let Some(ref unc) = wire.uncertainty {
                rec["uncertainty"] = json!(unc);
            }
            emit(&rec)?;
            if !stream_json {
                out.human(format!("  anticipate +{:<2}  dets={:<3}", wire.horizon, wire.detections.len()));
            }
            anticipated_steps.push(wire);
        }
    }

    let mean_ms = total_ms / frames_processed.max(1) as f64;
    let secs = t0.elapsed().as_secs_f64();
    let mut done_rec = build_detect_done_record(
        &args,
        &meta,
        device,
        "temporal",
        Some(source_kind),
        frames_processed,
        total_detections,
        anticipated_steps.len(),
        mean_ms,
        &last_detections,
        &anticipated_steps,
        secs,
        adaptive.as_ref(),
    );
    if args.track {
        done_rec["tracked"] = json!(true);
        done_rec["unique_tracks"] = json!(unique_tracks.len());
        done_rec["tracks"] = json!(last_tracks);
    }
    if args.temporal_confidence {
        done_rec["temporal_confidence"] = json!(true);
    }
    emit(&done_rec)?;
    if !stream_json {
        let track_note =
            if args.track { format!(", {} unique track(s)", unique_tracks.len()) } else { String::new() };
        let crop_note =
            adaptive.as_ref().map_or(String::new(), |ad| format!(", {} crop(s)", ad.total_crops()));
        let tc_note = if args.temporal_confidence { ", temporal-confidence=on" } else { "" };
        out.human(format!(
            "omni detect (temporal, {source_kind}, fusion={}{tc_note})  {frames_processed} frame(s), \
             {total_detections} total box(es){track_note}{crop_note}, {mean_ms:.2} ms/frame in {secs:.2}s",
            if args.predictive_fusion.is_on() { "on" } else { "off" },
        ));
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn build_detect_done_record(
    args: &OmniDetectArgs,
    meta: &OmniWeightsMeta,
    device: Device,
    mode: &str,
    source: Option<&str>,
    frames: usize,
    total_detections: usize,
    anticipate_horizon: usize,
    mean_ms: f64,
    detections: &[ScoredBox],
    anticipated: &[OmniForecastStep],
    seconds: f64,
    adaptive: Option<&AdaptiveCropState>,
) -> serde_json::Value {
    let mut rec = json!({
        "event": "done",
        "mode": mode,
        "model": json::path(&args.model),
        "vae": args.vae.as_deref().map(json::path),
        "latent_space": meta.model.latent_space,
        "scale": meta.model.scale.as_str(),
        "device": device_label(device),
        "predictive_fusion": args.predictive_fusion.is_on(),
        "emit_anticipated": !args.no_anticipate,
        "emit_reward_done": !args.no_reward_done,
        "tensor_cores": args.tensor_cores,
        "frames": frames,
        "total_detections": total_detections,
        "anticipate_horizon": anticipate_horizon,
        "mean_ms": mean_ms,
        "detections": detections,
        "anticipated": anticipated,
        "seconds": seconds,
    });
    if let Some(src) = source {
        rec["source"] = json!(src);
    }
    if let Some(ad) = adaptive {
        let mean_crops = if frames == 0 { 0.0 } else { ad.total_crops() as f64 / frames as f64 };
        rec["adaptive_crops_budget"] = json!(ad.budget());
        rec["total_crops"] = json!(ad.total_crops());
        rec["mean_crops_per_frame"] = json!(mean_crops);
    }
    rec
}

fn tracks_to_json(
    tracks: &[TrackedDetection],
    class_names: &[String],
    from_size: [u32; 2],
    overview_roi: Option<[u32; 4]>,
    to_size: [u32; 2],
) -> Vec<serde_json::Value> {
    let proj = RoiProjector::new(from_size, overview_roi, to_size);
    tracks
        .iter()
        .filter_map(|tr| {
            let b = proj.project_box(tr.bbox, tr.score)?;
            let name = class_names
                .get(tr.class_id as usize)
                .cloned()
                .unwrap_or_else(|| format!("class_{}", tr.class_id));
            Some(json!({
                "track_id": tr.track_id, "age": tr.age, "hits": tr.hits,
                "class": tr.class_id, "name": name, "score": tr.score,
                "x1": b.x1, "y1": b.y1, "x2": b.x2, "y2": b.y2,
            }))
        })
        .collect()
}

struct StreamedFrame<'a> {
    resized: Cow<'a, Image>,
    orig: Option<Cow<'a, Image>>,
    orig_size: [u32; 2],
    prev_action: Option<Action>,
    reset: bool,
}

struct DatasetFrameStream {
    data_path: PathBuf,
    loaded: LoadedWorldDataset,
    split: Split,
    ep_idx: usize,
    limit: usize,
    trans: EpisodeTransitions,
    ds_space: ActionSpace,
}

enum FrameStream {
    Files(Vec<PathBuf>),
    Stdin { image: Image, tagged: bool },
    Dataset(Box<DatasetFrameStream>),
}

impl FrameStream {
    fn next_frame(
        &mut self,
        target_size: [u32; 2],
        overview_roi: Option<[u32; 4]>,
        idx: usize,
        keep_orig: bool,
    ) -> Result<Option<StreamedFrame<'_>>, CliError> {
        let (image, prev_action, reset) = match self {
            Self::Files(paths) => {
                let Some(path) = paths.get(idx) else { return Ok(None) };
                (Cow::Owned(load_rgb_image(path)?), None, false)
            }
            Self::Stdin { image, tagged } => {
                let Some(reset) =
                    crate::infer::read_rgb24_record(&mut io::stdin().lock(), &mut image.data, *tagged, idx)?
                else {
                    return Ok(None);
                };
                (Cow::Borrowed(&*image), None, reset)
            }
            Self::Dataset(ds) => {
                if idx >= ds.limit {
                    return Ok(None);
                }
                let f = ds
                    .loaded
                    .split(ds.split)
                    .get_frame(ds.ep_idx, idx)
                    .map_err(|e| world_data_error(e, &ds.data_path))?;
                let prev_action =
                    idx.checked_sub(1).and_then(|k| extract_transition_action(&ds.ds_space, &ds.trans, k));
                (Cow::Owned(f), prev_action, false)
            }
        };
        let orig_size = [image.width, image.height];
        let (resized, orig) = if let Some(roi) = overview_roi {
            let cropped = crop_overview_image(&image, roi)?;
            let r = if [cropped.width, cropped.height] == target_size {
                Cow::Owned(cropped)
            } else {
                Cow::Owned(resize_frame(&cropped, target_size, Default::default()))
            };
            (r, keep_orig.then_some(image))
        } else if orig_size == target_size {
            (image, None)
        } else {
            let r = Cow::Owned(resize_frame(&image, target_size, Default::default()));
            (r, keep_orig.then_some(image))
        };
        Ok(Some(StreamedFrame { resized, orig, orig_size, prev_action, reset }))
    }
}
