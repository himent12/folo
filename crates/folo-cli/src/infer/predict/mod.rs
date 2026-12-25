//! `folo predict`: static image/folder inference, direct video files and `rtsp(s)://` / HTTP video streams
//! via `ffmpeg`, live `--stdin-rgb24` / `--reset-tags` streams, pure-Rust HTTP/HTTPS MJPEG streams,
//! ByteTrack `--track`, and atomic annotated image / video (`--save`, `--save-video`) saving.

mod images;
mod mjpeg;
mod rgb24;
mod stream;
mod track;
mod video;
mod video_writer;

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use folo_api::{EffectiveInference, json};
use folo_data::ImageFormat;
use folo_vision::preset::{
    FAST_IOU, MultiViewMode, PresetOverrides, ProfileConfig, ResolvedInference, profile_predictor,
    resolve_inference,
};
use folo_vision::tta::DEFAULT_TTA_SCALES;
use folo_vision::{
    ByteTracker, Detection, PredictConfig, PredictOptions, Predictor, TileConfig, TileMergeMetric,
    TrackedDetection, TtaConfig,
};
use serde_json::{Value, json};

use crate::bench::{io_err, not_found_err, usage_err};
use crate::cli::{PredictArgs, bounds};
use crate::draw::{annotate, annotate_tracked};
use crate::engine::engine_error;
use crate::output::{CliError, Out, record_path};

use super::profile::{check_budget_ms, print_profile_human};
use super::thresholds::LoadedThresholds;
use super::{
    check_edge_max_area_frac, check_fusion_iou, check_infer_args, check_iou_args, check_pos, class_name,
    ensure_parent, has_explicit, invalid_config, load_edge_table, load_rank_table, open_model, precision_of,
    write_atomic,
};
use images::{collect_images, run_images};
use mjpeg::{HttpConnect, MjpegSource};
use rgb24::Rgb24StdinSource;
use stream::{StreamOpenFn, StreamOpener, run_stream};
use track::{build_track_config, track_det_conf};
use video::{FfmpegVideoSource, probe_ffmpeg, resolve_ffmpeg_bin};
use video_writer::check_save_video_path;

/// Shared initialized predictor, preset, threshold, and tracker state used by both image and stream runs.
pub(super) struct PredictSession {
    pub(super) predictor: Predictor,
    pub(super) resolved: ResolvedInference,
    pub(super) effective: EffectiveInference,
    pub(super) tracker: Option<ByteTracker>,
    pub(super) cal: Option<(PathBuf, LoadedThresholds)>,
    pub(super) cal_gate: Option<(f32, BTreeMap<u32, f32>)>,
    pub(super) threshold_mismatch: Option<String>,
    pub(super) track_det_floor: Option<f32>,
    pub(super) rank_table: Option<Arc<folo_vision::LoadedRankTable>>,
    pub(super) edge_table: Option<Arc<folo_vision::LoadedEdgeTable>>,
    pub(super) predict_opts: PredictOptions,
    pub(super) pyramid: Option<[u32; 4]>,
    pub(super) imgsz: u32,
    pub(super) classes: Vec<String>,
    pub(super) device: String,
    pub(super) precision: &'static str,
}

impl PredictSession {
    pub(super) fn thresholds_human_note(&self) -> String {
        self.cal.as_ref().map_or(String::new(), |(_, loaded)| {
            let c = &loaded.calibration;
            if c.is_empty() {
                "; thresholds file empty (default conf)".into()
            } else {
                format!(
                    "; calibrated thresholds ({} classes, global {:.3})",
                    c.per_class.len(),
                    c.global.best_conf
                )
            }
        })
    }
}

pub(super) struct BatchOutput {
    pub(super) preds: Vec<folo_vision::Prediction>,
    pub(super) seconds: Vec<Option<u32>>,
    pub(super) canvases: Vec<Option<[u32; 2]>>,
}

enum StreamTarget {
    Http(String),
    Rtsp(String),
    VideoFile(PathBuf),
}

enum PredictInput {
    Images(Vec<PathBuf>),
    StdinRgb24 { width: u32, height: u32, reset_tags: bool },
    Streams(Vec<StreamTarget>),
}

fn url_scheme(s: &str) -> Option<&str> {
    let idx = s.find("://")?;
    let scheme = &s[..idx];
    if !scheme.is_empty()
        && scheme.as_bytes()[0].is_ascii_alphabetic()
        && scheme.bytes().all(|b| b.is_ascii_alphanumeric() || matches!(b, b'+' | b'-' | b'.'))
    {
        Some(scheme)
    } else {
        None
    }
}

fn classify_input(args: &PredictArgs) -> Result<PredictInput, CliError> {
    if let Some([width, height]) = args.stdin_rgb24 {
        return Ok(PredictInput::StdinRgb24 { width, height, reset_tags: args.reset_tags });
    }
    let (mut paths, mut streams) = (Vec::new(), Vec::new());
    for raw in &args.sources {
        if raw.as_os_str().is_empty() || raw.to_str().is_some_and(|s| s.trim().is_empty()) {
            return Err(usage_err("prediction source must not be empty"));
        }
        if let Some(text) = raw.to_str()
            && let Some(scheme) = url_scheme(text)
        {
            if scheme.eq_ignore_ascii_case("http") || scheme.eq_ignore_ascii_case("https") {
                streams.push(StreamTarget::Http(text.to_string()));
            } else if video::is_rtsp_scheme(scheme) {
                streams.push(StreamTarget::Rtsp(text.to_string()));
            } else {
                return Err(usage_err(format!("unsupported URL scheme `{scheme}://` in source"))
                    .hint("pass image paths/folders, video files, `http(s)://` or `rtsp(s)://` URLs, or `--stdin-rgb24 WxH`"));
            }
        } else if !raw.is_dir() && video::is_video_path(raw) {
            streams.push(StreamTarget::VideoFile(raw.clone()));
        } else {
            paths.push(raw.clone());
        }
    }
    if !paths.is_empty() && !streams.is_empty() {
        return Err(usage_err(
            "cannot mix static image paths/folders with video files or stream URLs in one `folo predict` command",
        )
        .hint("run image paths and video/live stream sources in separate `folo predict` calls"));
    }
    if !streams.is_empty() { Ok(PredictInput::Streams(streams)) } else { Ok(PredictInput::Images(paths)) }
}

fn check_save_dir(save: Option<&Path>) -> Result<(), CliError> {
    const HINT: &str = "pass a folder path to --save; each annotated image is written inside it";
    let Some(save) = save else { return Ok(()) };
    if save.as_os_str().is_empty() {
        return Err(usage_err("--save folder path must not be empty").hint(HINT));
    }
    if std::fs::metadata(save).is_ok_and(|m| !m.is_dir()) {
        return Err(usage_err(format!("--save {} is a file, not a folder", json::path(save))).hint(HINT));
    }
    Ok(())
}

/// Ensures `predict --save DIR` lies outside every source folder and holds no source.
fn check_save_outside(save: Option<&Path>, sources: &[PathBuf]) -> Result<(), CliError> {
    let Some(save) = save else { return Ok(()) };
    if sources.iter().any(|s| !s.exists()) {
        return Ok(());
    }
    let Some(dir) = crate::dataset::canonical_target(save) else { return Ok(()) };
    let sv = json::path(save);
    for s in sources {
        let Ok(src) = std::fs::canonicalize(s) else { continue };
        let sp = json::path(s);
        let msg = if src.is_dir() && dir.starts_with(&src) {
            let rel = if dir == src { "is" } else { "is inside" };
            format!("--save {sv} {rel} the input folder {sp}: the next run would read the copies as images")
        } else if src.starts_with(&dir) {
            format!("the input {sp} is inside the --save folder {sv}: the copies could replace it")
        } else {
            continue;
        };
        return Err(usage_err(msg).hint("save to a folder outside the inputs"));
    }
    Ok(())
}

/// Builds and validates SAHI tiled inference or TTA options upfront.
fn build_predict_options(args: &PredictArgs) -> Result<PredictOptions, CliError> {
    let eng = |e| engine_error("predict", e);
    if args.tile.is_some() && args.tta {
        return Err(invalid_config(
            "predict",
            "--tile and --tta cannot be combined in the same prediction call",
        ));
    }
    let tile = args
        .tile
        .map(|sz| -> Result<TileConfig, CliError> {
            check_pos("predict", "--tile", u64::from(sz))?;
            let overlap = args.tile_overlap.unwrap_or(0.2);
            if !bounds::TILE_OVERLAP.contains_f64(f64::from(overlap)) {
                return Err(invalid_config(
                    "predict",
                    format!("--tile-overlap must be in [0, 1), got {overlap}"),
                ));
            }
            let tile_batch = args.tile_batch.unwrap_or(8);
            check_pos("predict", "--tile-batch", tile_batch as u64)?;
            let cfg = TileConfig {
                tile_width: sz,
                tile_height: sz,
                overlap_x: overlap,
                overlap_y: overlap,
                full_image: !args.no_tile_full_image,
                tile_batch,
                merge_metric: args.tile_merge.map_or(TileMergeMetric::Ios, Into::into),
                max_det: args.max_det as usize,
                ..TileConfig::default()
            };
            cfg.validate().map_err(eng)?;
            Ok(cfg)
        })
        .transpose()?;
    let tta = args
        .tta
        .then(|| -> Result<TtaConfig, CliError> {
            let scales = args.tta_scales.clone().unwrap_or_else(|| DEFAULT_TTA_SCALES.to_vec());
            let cfg = TtaConfig { hflip: !args.no_tta_hflip, scales, ..TtaConfig::default() };
            cfg.validate().map_err(eng)?;
            if let Some(imgsz) = args.imgsz {
                cfg.resolve_imgszs(imgsz).map_err(eng)?;
            }
            Ok(cfg)
        })
        .transpose()?;
    Ok(PredictOptions { tta, tile })
}

pub(super) fn annotate_frame(
    canvas: &mut folo_data::Image,
    tracks: Option<&[TrackedDetection]>,
    detections: &[Detection],
) {
    match tracks {
        Some(active) => annotate_tracked(canvas, active),
        None => annotate(canvas, detections),
    }
}

pub(super) fn save_annotated_image(
    canvas: &folo_data::Image,
    dst: &Path,
    fmt: ImageFormat,
) -> Result<PathBuf, CliError> {
    let io = |e: String| io_err(format!("cannot write {}: {e}", json::path(dst)));
    ensure_parent(dst).map_err(|e| io(e.to_string()))?;
    let encoded = folo_data::encode(canvas, fmt).map_err(|e| io(e.to_string()))?;
    write_atomic(dst, &encoded).map_err(|e| io(e.to_string()))?;
    Ok(dst.to_path_buf())
}

#[allow(clippy::too_many_arguments)]
pub(super) fn run_batch(
    predictor: &Predictor,
    imgs: &[folo_data::Image],
    args: &PredictArgs,
    refine_edges: bool,
    pyramid: Option<[u32; 4]>,
    predict_opts: &PredictOptions,
    fourth: &mut usize,
    chosen: &mut [usize; 3],
    canvases: &mut folo_vision::val::CanvasCounts,
) -> Result<BatchOutput, folo_vision::Error> {
    let n = imgs.len();
    let mut seconds = vec![None; n];
    let mut canvas_out = vec![None; n];
    let preds = if let Some(sides) = pyramid {
        if args.adaptive_pair {
            let (preds, picked) = predictor.predict_batch_adaptive_pair(imgs, sides)?;
            for (slot, side) in seconds.iter_mut().zip(picked) {
                *slot = Some(side);
                let index = sides[1..].iter().position(|&s| s == side).expect("second view in schedule");
                chosen[index] += 1;
            }
            preds
        } else if args.adaptive_pyramid {
            let (preds, used) = predictor.predict_batch_adaptive_pyramid(imgs, sides)?;
            *fourth += used.into_iter().filter(|&u| u).count();
            preds
        } else if args.refine_pyramid {
            predictor.predict_batch_refined_pyramid(imgs, sides)?
        } else {
            predictor.predict_batch_pyramid(imgs, sides)?
        }
    } else if let Some(side) = args.paired_imgsz {
        predictor.predict_batch_paired(imgs, side)?
    } else if args.auto_size {
        let mut preds = Vec::with_capacity(n);
        for (idx, img) in imgs.iter().enumerate() {
            let (p, size) = predictor.predict_auto_size(img, refine_edges)?;
            canvas_out[idx] = Some(size);
            *canvases.entry(size).or_default() += 1;
            preds.push(p);
        }
        preds
    } else if args.fit_area {
        predictor.predict_batch_fit_area(imgs, refine_edges)?
    } else if refine_edges {
        predictor.predict_batch_with_edges(imgs, true)?
    } else {
        predictor.predict_batch_with_options(imgs, predict_opts)?
    };
    Ok(BatchOutput { preds, seconds, canvases: canvas_out })
}

pub(super) fn format_boxes_json(
    p: &folo_vision::Prediction,
    tracks: Option<&[TrackedDetection]>,
    classes: &[String],
) -> (Value, usize, Vec<String>) {
    if let Some(active) = tracks {
        let summary = active
            .iter()
            .take(6)
            .map(|tr| format!("#{} {} {:.2}", tr.track_id, class_name(classes, tr.class_id), tr.score))
            .collect::<Vec<_>>();
        let arr: Vec<_> = active
            .iter()
            .map(|tr| {
                json!({
                    "x1": tr.bbox.x1, "y1": tr.bbox.y1, "x2": tr.bbox.x2, "y2": tr.bbox.y2,
                    "score": tr.score, "class": tr.class_id, "name": class_name(classes, tr.class_id),
                    "track_id": tr.track_id, "age": tr.age, "hits": tr.hits,
                })
            })
            .collect();
        (json!(arr), active.len(), summary)
    } else {
        let scored = p.scored_boxes(classes);
        let summary = scored.iter().take(6).map(|b| format!("{} {:.2}", b.name, b.score)).collect();
        (json!(scored), p.detections.len(), summary)
    }
}

pub(super) fn timing_obj(v: [f64; 4]) -> Value {
    json!({
        "preprocess_ms": json::round_ms(v[0]), "inference_ms": json::round_ms(v[1]),
        "postprocess_ms": json::round_ms(v[2]), "total_ms": json::round_ms(v[3]),
    })
}

pub(super) fn image_line(path: &str, boxes: usize, shown: &[String], ms: f64) -> String {
    let noun = if boxes == 1 { "box" } else { "boxes" };
    let list = match boxes {
        0 => String::new(),
        n if n > shown.len() => format!(" ({}, +{} more)", shown.join(", "), n - shown.len()),
        _ => format!(" ({})", shown.join(", ")),
    };
    format!("{path}: {boxes} {noun}{list} {ms:.1} ms")
}

#[allow(clippy::too_many_arguments)]
pub(super) fn finalize_done_record(
    session: &PredictSession,
    args: &PredictArgs,
    human: Option<Out>,
    done_rec: &mut Value,
    canvases: &folo_vision::val::CanvasCounts,
    fourth: usize,
    chosen: [usize; 3],
    unique_track_count: usize,
) {
    if args.batch > 1 {
        done_rec["batch"] = json!(args.batch);
    }
    if args.iou_rank_blend > 0.0 {
        done_rec["iou_rank_blend"] = json!(args.iou_rank_blend);
    }
    if let (Some(path), Some(table)) = (args.rank_table.as_deref(), session.rank_table.as_deref()) {
        done_rec["rank_table"] = json!(record_path(path));
        done_rec["rank_table_features"] = json!(table.num_features());
    }
    if let Some(max_frac) = session.resolved.edge_max_area_frac {
        done_rec["edge_max_area_frac"] = json!(max_frac);
    }
    if let (Some(path), Some(table)) = (args.edge_table.as_deref(), session.edge_table.as_deref()) {
        done_rec["edge_table"] = json!(record_path(path));
        done_rec["edge_table_fingerprint"] = json!(table.fingerprint());
    }
    if args.auto_size {
        super::report_auto_size(human, done_rec, canvases);
    } else if args.fit_area {
        done_rec["fit_area"] = json!(true);
        if let Some(out) = human {
            out.human(format!(
                "fit one view to a {}×{} pixel budget per image",
                session.imgsz, session.imgsz
            ));
        }
    }
    if session.resolved.refine_edges {
        done_rec["refine_edges"] = json!(true);
        if let Some(out) = human {
            out.human("refined box edges from RGB pixels");
        }
    } else if let Some(side) = args.paired_imgsz {
        done_rec["paired_imgsz"] = json!(side);
        if let Some(out) = human {
            out.human(format!("paired square views at {}px and {side}px mirrored", session.imgsz));
        }
    } else if let Some(sides) = session.pyramid {
        super::report_pyramid(
            human,
            done_rec,
            sides,
            args.refine_pyramid,
            args.adaptive_pyramid.then_some(fourth),
            args.adaptive_pair.then_some(chosen),
        );
    }
    if args.tta_hflip {
        done_rec["tta_hflip"] = json!(true);
        let note = if session.pyramid.is_some() {
            if args.adaptive_pair {
                "horizontal-flip TTA enabled (4 views: adaptive 2 scales × 2 flips)"
            } else if args.adaptive_pyramid {
                "horizontal-flip TTA enabled (6–8 views: adaptive 3–4 scales × 2 flips)"
            } else {
                "horizontal-flip TTA enabled (8 views: 4 scales × 2 flips)"
            }
        } else if args.paired_imgsz.is_some() {
            "horizontal-flip TTA enabled (4 views: 2 scales × 2 flips)"
        } else {
            "horizontal-flip TTA enabled (2 views: original + mirrored)"
        };
        if let Some(out) = human {
            out.human(note);
        }
    }
    if session.tracker.is_some() {
        done_rec["tracked"] = json!(true);
        done_rec["unique_tracks"] = json!(unique_track_count);
        if let Some(floor) = session.track_det_floor {
            done_rec["track_det_conf"] = json!(floor);
        }
    }
    if let Some((path, loaded)) = &session.cal {
        done_rec["thresholds"] =
            super::thresholds::predict_thresholds_json(path, loaded, session.threshold_mismatch.as_deref());
    }
}

#[derive(Default)]
pub(super) struct LoadedTables {
    rank: Option<Arc<folo_vision::LoadedRankTable>>,
    edge: Option<Arc<folo_vision::LoadedEdgeTable>>,
}

fn validate_upfront(args: &PredictArgs) -> Result<(PredictInput, LoadedTables), CliError> {
    check_fusion_iou(args.fusion.fusion_iou.unwrap_or(folo_vision::fusion::FUSION_IOU))?;
    check_iou_args("predict", args.iou_alpha, args.iou_rank_blend)?;
    check_edge_max_area_frac("predict", args.edge_max_area_frac)?;
    let rank_table = load_rank_table("predict", args.rank_table.as_deref(), args.score, args.iou_alpha)?;
    let edge_table = load_edge_table("predict", args.edge_table.as_deref(), args.refine_edges)?;
    check_infer_args(
        "predict",
        args.conf,
        args.iou.unwrap_or(FAST_IOU),
        args.max_det,
        args.imgsz,
        bounds::INFER_IMGSZ,
        Some(args.batch),
    )?;
    check_pos("predict", "--vid-stride", args.vid_stride as u64)?;
    if let Some(limit) = args.max_frames {
        check_pos("predict", "--max-frames", limit as u64)?;
    }
    if args.auto_size && args.batch != 1 {
        return Err(invalid_config("predict", "--auto-size requires --batch 1"));
    }
    if let Some(budget_ms) = args.budget_ms {
        check_budget_ms("predict", budget_ms)?;
    }
    super::check_paired_size("predict", args.imgsz, args.paired_imgsz)?;
    let _ = super::pyramid_sizes("predict", &args.pyramid_sizes, args.adaptive_pyramid, args.adaptive_pair)?;
    let _ = build_predict_options(args)?;
    let _ = build_track_config(args)?;
    if let Some(ffmpeg) = args.ffmpeg.as_deref()
        && (ffmpeg.as_os_str().is_empty() || ffmpeg.to_str().is_some_and(|s| s.trim().is_empty()))
    {
        return Err(usage_err("--ffmpeg path must not be empty")
            .hint("pass a path to an ffmpeg executable or omit `--ffmpeg` to use PATH"));
    }
    check_save_dir(args.save.as_deref())?;
    check_save_video_path(
        args.save_video.as_deref(),
        &args.model,
        args.thresholds.as_deref(),
        args.rank_table.as_deref(),
        args.edge_table.as_deref(),
        args.save.as_deref(),
        &args.sources,
    )?;
    let input = classify_input(args)?;
    if let PredictInput::Images(paths) = &input {
        check_save_outside(args.save.as_deref(), paths)?;
    }
    Ok((input, LoadedTables { rank: rank_table, edge: edge_table }))
}

pub(super) fn setup_session(
    args: &PredictArgs,
    tables: LoadedTables,
    probe: Option<folo_data::Image>,
    out: Out,
) -> Result<PredictSession, CliError> {
    let eng = |e| engine_error("predict", e);
    let pyramid =
        super::pyramid_sizes("predict", &args.pyramid_sizes, args.adaptive_pyramid, args.adaptive_pair)?;
    let (predict_opts, track_cfg) = (build_predict_options(args)?, build_track_config(args)?);
    let cal = args
        .thresholds
        .as_deref()
        .map(|p| super::thresholds::load_thresholds(p).map(|c| (p.to_path_buf(), c)))
        .transpose()?;
    let mut shape = format!(
        "imgsz {:?} batch {} head {:?} tile {:?} tta {}",
        args.imgsz, args.batch, args.head, args.tile, args.tta
    );
    if args.auto_size {
        shape.push_str(" auto-size");
    } else if args.fit_area {
        shape.push_str(" fit-area");
    } else if let Some(side) = args.paired_imgsz {
        shape.push_str(&format!(" paired {side}"));
    } else if let Some(sides) = pyramid {
        shape.push_str(&format!(" pyramid {sides:?}"));
    }
    if args.tta_hflip {
        shape.push_str(" tta-hflip");
    }
    let model = open_model("predict", &args.model, &args.runtime, &shape)?;
    if let Some((path, loaded)) = &cal {
        super::thresholds::check_thresholds_for_model(path, &loaded.calibration, model.classes().len())?;
    }
    let replaced_imgsz =
        if args.auto_size { Some(model.max_auto_size().map_err(eng)?) } else { pyramid.map(|s| s[0]) };
    let pre_imgsz = replaced_imgsz.or(args.imgsz).unwrap_or(model.imgsz());
    predict_opts.validate(pre_imgsz).map_err(eng)?;

    let multi_view = if pyramid.is_some() {
        MultiViewMode::Pyramid
    } else if args.paired_imgsz.is_some() {
        MultiViewMode::Paired
    } else if args.tile.is_some() {
        MultiViewMode::Tile
    } else if args.tta {
        MultiViewMode::Tta
    } else {
        MultiViewMode::SinglePass
    };
    let refine_edges_ov = if args.refine_edges {
        Some(true)
    } else if args.no_refine_edges {
        Some(false)
    } else {
        None
    };
    let ov = PresetOverrides {
        imgsz: args.imgsz,
        rect: args.square.then_some(false),
        conf: has_explicit(&args.explicit, "conf").then_some(args.conf),
        iou: args.iou,
        max_det: has_explicit(&args.explicit, "max_det").then_some(args.max_det as usize),
        head: args.head.map(Into::into),
        fusion: args.fusion.fusion.map(Into::into),
        fusion_iou: args.fusion.fusion_iou,
        score: args.score.map(Into::into),
        iou_alpha: has_explicit(&args.explicit, "iou_alpha").then_some(args.iou_alpha),
        iou_rank_blend: has_explicit(&args.explicit, "iou_rank_blend").then_some(args.iou_rank_blend),
        rank_table: tables.rank.clone(),
        refine_edges: refine_edges_ov,
        edge_max_area_frac: args.edge_max_area_frac,
        edge_table: tables.edge.clone(),
        multi_view,
        ..PresetOverrides::default()
    };
    let mut checkpoint = model.checkpoint_profile();
    if let Some(sz) = replaced_imgsz {
        checkpoint.imgsz = sz;
    }
    let (resolved, mut predictor) = if let Some(budget_ms) = args.budget_ms {
        let base_imgsz = args.imgsz.unwrap_or(checkpoint.imgsz);
        let mut predictor =
            Predictor::from_detector(model, PredictConfig { imgsz: base_imgsz, ..PredictConfig::default() })
                .map_err(eng)?;
        let pcfg = ProfileConfig {
            budget_ms: Some(budget_ms),
            override_preset: has_explicit(&args.explicit, "preset").then_some(args.preset.into()),
            task: folo_api::InferenceTask::Predict,
            overrides: ov.clone(),
            ..ProfileConfig::default()
        };
        let report = profile_predictor(&mut predictor, probe.as_ref().map(std::slice::from_ref), &pcfg)
            .map_err(eng)?;
        out.record(&json!({ "event": "profile", "profile": &report }));
        print_profile_human(out, &report);
        let resolved =
            resolve_inference(&checkpoint, Some(report.selected), folo_api::InferenceTask::Predict, &ov)
                .map_err(eng)?;
        predictor.apply_resolved(&resolved).map_err(eng)?;
        (resolved, predictor)
    } else {
        let resolved =
            resolve_inference(&checkpoint, Some(args.preset.into()), folo_api::InferenceTask::Predict, &ov)
                .map_err(eng)?;
        let predictor = Predictor::from_resolved(model, &resolved).map_err(eng)?;
        (resolved, predictor)
    };
    let imgsz = predictor.config().imgsz;
    if args.tta_hflip {
        let mut pcfg = predictor.config().clone();
        pcfg.tta_hflip = true;
        predictor.set_config(pcfg).map_err(eng)?;
    }
    predict_opts.validate(imgsz).map_err(eng)?;
    let (score_rule, head_mode) = (resolved.score, resolved.head);
    if let Some((_, loaded)) = &cal {
        predictor = predictor.with_calibrated_thresholds(&loaded.calibration).map_err(eng)?;
    }
    let cal_gate = cal
        .as_ref()
        .filter(|(_, l)| !l.calibration.is_empty())
        .map(|(_, l)| (l.calibration.global.best_conf, l.calibration.per_class_map()));
    if let Some(tc) = &track_cfg {
        let floor = |c| track_det_conf(c, tc.low_thresh, score_rule, head_mode);
        let mut pcfg = predictor.config().clone();
        pcfg.conf = floor(pcfg.conf);
        predictor.set_config(pcfg).map_err(eng)?;
        if let Some(map) = predictor.per_class_conf() {
            let lowered = map.iter().map(|(&k, &v)| (k, floor(v))).collect();
            predictor.set_per_class_conf(Some(lowered)).map_err(eng)?;
            predictor.set_conf_inclusive(tc.low_thresh == 0.0);
        }
    }
    let tracker = track_cfg.as_ref().map(|tc| ByteTracker::new(tc.clone()).map_err(eng)).transpose()?;
    let (classes, device, precision) =
        (predictor.classes().to_vec(), predictor.device().to_string(), precision_of(predictor.detector()));

    let mut effective = resolved.to_api();
    if pyramid.is_some() || args.paired_imgsz.is_some() {
        effective.rect = false;
    }
    let threshold_mismatch = cal.as_ref().and_then(|(_, loaded)| {
        if !loaded.calibration.is_empty() {
            effective.conf = loaded.calibration.global.best_conf;
        }
        super::thresholds::threshold_mismatch_note(loaded, &resolved)
    });
    if let Some(note) = &threshold_mismatch {
        effective.notes.push(note.clone());
    }
    let track_det_floor = track_cfg.as_ref().map(|_| predictor.config().conf);
    if let Some(floor) = track_det_floor
        && (floor - effective.conf).abs() > 1e-7
    {
        effective.notes.push(format!(
            "tracking gathers candidates down to conf {floor:.3} before ByteTrack association"
        ));
    }
    Ok(PredictSession {
        predictor,
        resolved,
        effective,
        tracker,
        cal,
        cal_gate,
        threshold_mismatch,
        track_det_floor,
        rank_table: tables.rank,
        edge_table: tables.edge,
        predict_opts,
        pyramid,
        imgsz,
        classes,
        device,
        precision,
    })
}

pub fn predict(args: PredictArgs, out: Out) -> Result<(), CliError> {
    let (input, tables) = validate_upfront(&args)?;
    let ffmpeg_bin = resolve_ffmpeg_bin(args.ffmpeg.as_deref());
    match input {
        PredictInput::Images(paths) => {
            let (session, images) = setup_images_session(&args, tables, &paths, out)?;
            if args.save_video.is_some() {
                probe_ffmpeg(&ffmpeg_bin)?;
            }
            run_images(session, images, &args, out)
        }
        PredictInput::StdinRgb24 { width, height, reset_tags } => {
            let session = setup_session(&args, tables, None, out)?;
            if args.save_video.is_some() {
                probe_ffmpeg(&ffmpeg_bin)?;
            }
            let opener: StreamOpenFn =
                Box::new(move |_| Ok(Box::new(Rgb24StdinSource::new(width, height, reset_tags))));
            run_stream(session, vec![("stdin".into(), opener)], &args, out)
        }
        PredictInput::Streams(targets) => {
            let session = setup_session(&args, tables, None, out)?;
            for target in &targets {
                if let StreamTarget::VideoFile(path) = target
                    && !path.exists()
                {
                    return Err(not_found_err(
                        "path_not_found",
                        format!("video file not found: {}", json::path(path)),
                    ));
                }
            }
            let needs_ffmpeg = args.save_video.is_some()
                || targets.iter().any(|t| matches!(t, StreamTarget::Rtsp(_) | StreamTarget::VideoFile(_)));
            if needs_ffmpeg {
                probe_ffmpeg(&ffmpeg_bin)?;
            }
            let openers: Vec<StreamOpener> = targets
                .into_iter()
                .map(|target| -> StreamOpener {
                    let bin = ffmpeg_bin.clone();
                    match target {
                        StreamTarget::Http(url) => {
                            let label = mjpeg::redact_url(&url);
                            let open: StreamOpenFn =
                                Box::new(move |cancel| match MjpegSource::connect_http(&url)? {
                                    HttpConnect::Mjpeg(src) => Ok(src),
                                    HttpConnect::Video => Ok(Box::new(FfmpegVideoSource::open_url(
                                        &url,
                                        &bin,
                                        false,
                                        Some(cancel),
                                    )?)),
                                });
                            (label, open)
                        }
                        StreamTarget::Rtsp(url) => {
                            let label = mjpeg::redact_url(&url);
                            let open: StreamOpenFn = Box::new(move |cancel| {
                                Ok(Box::new(FfmpegVideoSource::open_url(&url, &bin, true, Some(cancel))?))
                            });
                            (label, open)
                        }
                        StreamTarget::VideoFile(path) => {
                            let label = record_path(&path);
                            let open: StreamOpenFn = Box::new(move |cancel| {
                                Ok(Box::new(FfmpegVideoSource::open_file(&path, &bin, Some(cancel))?))
                            });
                            (label, open)
                        }
                    }
                })
                .collect();
            run_stream(session, openers, &args, out)
        }
    }
}

/// Preserves exact upfront error precedence for static image sources: `--thresholds` and `--model` are validated
/// before `collect_images` checks whether image paths exist, while `--budget-ms` probes the first readable image.
fn setup_images_session(
    args: &PredictArgs,
    tables: LoadedTables,
    paths: &[PathBuf],
    out: Out,
) -> Result<(PredictSession, Vec<(PathBuf, PathBuf)>), CliError> {
    if args.budget_ms.is_none() {
        let session = setup_session(args, tables, None, out)?;
        let images = collect_images(paths)?;
        return Ok((session, images));
    }
    // Check thresholds & model path exist before collecting images, then probe the first readable image.
    if let Some(p) = args.thresholds.as_deref() {
        let _ = super::thresholds::load_thresholds(p)?;
    }
    let _ = crate::weights::resolve(&args.model)?;
    let images = collect_images(paths)?;
    let probe = images.iter().find_map(|(p, _)| folo_data::read_image(p).ok());
    let session = setup_session(args, tables, probe, out)?;
    Ok((session, images))
}

#[cfg(test)]
mod tests {
    use folo_test_support::TestDir;

    use super::*;
    use crate::output::ExitCode;

    fn dir_names(dir: &Path) -> Vec<String> {
        let mut names: Vec<_> = std::fs::read_dir(dir)
            .unwrap()
            .map(|e| e.unwrap().file_name().to_string_lossy().into_owned())
            .collect();
        names.sort();
        names
    }

    #[test]
    fn an_image_line_counts_its_boxes_and_lists_none_for_none() {
        let two = ["cat 0.91".to_string(), "dog 0.40".to_string()];
        assert_eq!(image_line("a.jpg", 2, &two, 9.24), "a.jpg: 2 boxes (cat 0.91, dog 0.40) 9.2 ms");
        assert_eq!(image_line("a.jpg", 1, &two[..1], 9.0), "a.jpg: 1 box (cat 0.91) 9.0 ms");
        assert_eq!(image_line("a.jpg", 0, &[], 14.7), "a.jpg: 0 boxes 14.7 ms");
        assert_eq!(image_line("a.jpg", 9, &two, 1.0), "a.jpg: 9 boxes (cat 0.91, dog 0.40, +7 more) 1.0 ms");
    }

    #[test]
    fn url_scheme_distinguishes_urls_from_windows_paths() {
        assert_eq!(url_scheme("http://127.0.0.1:8080/mjpeg"), Some("http"));
        assert_eq!(url_scheme("HTTPS://example.com/cam"), Some("HTTPS"));
        assert_eq!(url_scheme("rtsp://cam/stream"), Some("rtsp"));
        assert_eq!(url_scheme(r"C:\images\a.jpg"), None);
        assert_eq!(url_scheme("/tmp/a.jpg"), None);
        assert_eq!(url_scheme("relative/a.jpg"), None);
    }

    #[test]
    fn check_save_dir_rejects_empty_and_existing_file() {
        let dir = TestDir::new("infer-save-dir");
        let file = dir.join("not-a-dir.png");
        std::fs::write(&file, b"png").unwrap();

        for ok in [None, Some(dir.path()), Some(&dir.join("new-folder"))] {
            check_save_dir(ok).unwrap();
        }
        for (bad, needle) in [(Path::new(""), "--save"), (file.as_path(), "not a folder")] {
            let e = check_save_dir(Some(bad)).unwrap_err();
            assert_eq!((e.exit, e.code.as_str()), (ExitCode::Usage, "usage"));
            assert!(e.message.contains(needle), "{}", e.message);
        }
    }

    #[test]
    fn write_new_replaces_atomically_handles_long_names_and_cleans_up_on_error() {
        let dir = TestDir::new("infer-write-new");
        let dst = dir.join("out.png");
        write_atomic(&dst, b"first").unwrap();
        assert_eq!(std::fs::read(&dst).unwrap(), b"first");
        write_atomic(&dst, b"second").unwrap();
        assert_eq!(
            (std::fs::read(&dst).unwrap(), dir_names(dir.path())),
            (b"second".to_vec(), vec!["out.png".into()])
        );

        let (src, linked) = (dir.join("source.png"), dir.join("linked.png"));
        std::fs::write(&src, b"original").unwrap();
        std::fs::hard_link(&src, &linked).unwrap();
        write_atomic(&linked, b"annotated").unwrap();
        assert_eq!(
            (std::fs::read(&src).unwrap(), std::fs::read(&linked).unwrap()),
            (b"original".to_vec(), b"annotated".to_vec())
        );

        let long_dst = dir.join(format!("{}.png", "a".repeat(246)));
        write_atomic(&long_dst, b"long").unwrap();
        assert_eq!(std::fs::read(&long_dst).unwrap(), b"long");

        let colliding_name = format!("{}{}-0.tmp", folo_nn::io::TEMP_PREFIX, std::process::id());
        let colliding = dir.join(&colliding_name);
        let counter = std::sync::atomic::AtomicU64::new(0);
        super::super::write_atomic_with(&colliding, b"exact", &counter).unwrap();
        assert_eq!(
            (counter.load(std::sync::atomic::Ordering::Relaxed), std::fs::read(&colliding).unwrap()),
            (2, b"exact".to_vec())
        );

        let existing_dir = dir.join("taken");
        std::fs::create_dir(&existing_dir).unwrap();
        assert!(write_atomic(&existing_dir, b"nope").is_err() && existing_dir.is_dir());
        assert!(dir_names(dir.path()).iter().all(|n| n == &colliding_name || !n.ends_with(".tmp")));
    }
}
