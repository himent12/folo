//! `folo predict`: static image/folder inference, direct video files and `rtsp(s)://` / HTTP video streams
//! via `ffmpeg`, live `--stdin-rgb24` / `--reset-tags` streams, pure-Rust HTTP/HTTPS MJPEG streams,
//! ByteTrack `--track`, and atomic annotated image / video (`--save`, `--save-video`) saving.

mod images;
mod mjpeg;
mod rgb24;
mod save;
mod stream;
mod track;
mod video;
mod video_writer;

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::time::Instant;

use folo_api::{EffectiveInference, json};
use folo_data::ImageFormat;
use folo_vision::preset::{
    MultiViewMode, PresetOverrides, ProfileConfig, ResolvedInference, resolve_inference,
};
use folo_vision::tta::DEFAULT_TTA_SCALES;
use folo_vision::{
    ByteTracker, Detection, PredictOptions, Predictor, TileConfig, TileMergeMetric, TrackedDetection,
    TtaConfig,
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
    ViewCounts, Views, check_pos, class_name, ensure_parent, has_explicit, invalid_config, open_model,
    precision_of, prepare_common_infer, write_atomic,
};
use images::{collect_images, run_images};
use mjpeg::{HttpConnect, MjpegSource};
use rgb24::Rgb24StdinSource;
pub(crate) use rgb24::read_rgb24_record;
use stream::{StreamOpenFn, StreamOpener, run_stream};
use track::{build_track_config, track_det_conf};
use video::{FfmpegVideoSource, probe_ffmpeg, resolve_ffmpeg_bin};
use video_writer::{VideoWriter, check_save_video_path};

/// Shared initialized predictor, preset, threshold, and tracker state used by both image and stream runs.
struct PredictSession {
    predictor: Predictor,
    resolved: ResolvedInference,
    effective: EffectiveInference,
    tracker: Option<ByteTracker>,
    cal: Option<(PathBuf, LoadedThresholds)>,
    cal_gate: Option<(f32, BTreeMap<u32, f32>)>,
    threshold_mismatch: Option<String>,
    track_det_floor: Option<f32>,
    predict_opts: PredictOptions,
    views: Views,
    counts: ViewCounts,
    timing: RunTiming,
    device: String,
    precision: &'static str,
}

impl PredictSession {
    fn thresholds_human_note(&self) -> String {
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

    fn footer_notes(
        &self,
        args: &PredictArgs,
        unique_tracks: usize,
        saved_label: &str,
        saved_video: Option<&Path>,
    ) -> (String, String) {
        let track_note =
            if self.tracker.is_some() { format!(", {unique_tracks} unique track(s)") } else { String::new() };
        let saved_note = args
            .save
            .as_ref()
            .map_or(String::new(), |d| format!("; annotated {saved_label} in {}", json::path(d)));
        let video_note =
            saved_video.map_or(String::new(), |p| format!("; annotated video in {}", json::path(p)));
        (track_note, format!("{}{saved_note}{video_note}", self.thresholds_human_note()))
    }

    #[allow(clippy::too_many_arguments)]
    fn build_done_record(
        &self,
        args: &PredictArgs,
        mean: [f64; 4],
        elapsed_secs: f64,
        saved_video: Option<&Path>,
        extra: Value,
        human: Option<Out>,
        unique_tracks: usize,
    ) -> Value {
        let mut done_rec = crate::world::rollout::merge_json(
            extra,
            json!({
                "event": "done", "preset": self.effective.preset, "effective": self.effective,
                "iou_alpha": self.resolved.iou_alpha, "mean_timing": timing_obj(mean),
                "first_timing": self.timing.first.map(timing_obj), "seconds": elapsed_secs,
                "saved_to": args.save.as_ref().map(record_path),
            }),
        );
        if args.save_video.is_some() {
            done_rec["saved_video"] = json!(saved_video.map(record_path));
        }
        finalize_done_record(self, args, human, &mut done_rec, unique_tracks);
        done_rec
    }
}

/// The warm-up prediction only contributes to the mean for a single image.
#[derive(Default)]
struct RunTiming {
    first: Option<[f64; 4]>,
    sum: [f64; 4],
}

impl RunTiming {
    fn add(&mut self, parts: [f64; 4]) {
        if self.first.is_none() {
            self.first = Some(parts);
        } else {
            for (sum, v) in self.sum.iter_mut().zip(parts) {
                *sum += v;
            }
        }
    }

    fn mean(&self, n: usize) -> [f64; 4] {
        if n == 1 {
            self.first.unwrap_or_default()
        } else {
            self.sum.map(|v| v / n.saturating_sub(1).max(1) as f64)
        }
    }
}

enum FrameView {
    Fixed,
    Second(u32),
    Canvas([u32; 2]),
}

impl FrameView {
    fn record(self, rec: &mut Value) {
        match self {
            Self::Fixed => (),
            Self::Second(side) => rec["second_imgsz"] = json!(side),
            Self::Canvas(size) => rec["selected_canvas"] = json!(size),
        }
    }
}

enum StreamTarget {
    Http(String),
    Rtsp(String),
    VideoFile(PathBuf),
}

enum PredictInput {
    Images,
    StdinRgb24 { width: u32, height: u32, reset_tags: bool },
    Streams(Vec<StreamTarget>),
}

impl StreamTarget {
    pub(super) fn raw_url(&self) -> Option<&str> {
        match self {
            Self::VideoFile(_) => None,
            Self::Http(u) | Self::Rtsp(u) => Some(u.as_str()),
        }
    }

    fn check_path(&self) -> Result<(), CliError> {
        if let Self::VideoFile(path) = self
            && !path.exists()
        {
            return Err(not_found_err(
                "path_not_found",
                format!("video file not found: {}", json::path(path)),
            ));
        }
        Ok(())
    }

    fn label(&self) -> String {
        match self {
            Self::VideoFile(path) => record_path(path),
            Self::Http(url) | Self::Rtsp(url) => mjpeg::redact_url(url),
        }
    }

    fn opener(self, ffmpeg: &Path) -> StreamOpener {
        let label = self.label();
        let bin = ffmpeg.to_owned();
        let open: StreamOpenFn = Box::new(move |cancel| {
            if let Self::Http(url) = &self
                && let HttpConnect::Mjpeg(source) = MjpegSource::connect_http(url)?
            {
                return Ok(source);
            }
            Ok(Box::new(FfmpegVideoSource::open(self, &bin, cancel)?))
        });
        (label, open)
    }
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
    let mut streams = Vec::new();
    for raw in &args.sources {
        usage_if!(
            raw.as_os_str().is_empty() || raw.to_str().is_some_and(|s| s.trim().is_empty()),
            "prediction source must not be empty"
        );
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
        }
    }
    if !streams.is_empty() && streams.len() != args.sources.len() {
        return Err(usage_err(
            "cannot mix static image paths/folders with video files or stream URLs in one `folo predict` command",
        )
        .hint("run image paths and video/live stream sources in separate `folo predict` calls"));
    }
    if !streams.is_empty() { Ok(PredictInput::Streams(streams)) } else { Ok(PredictInput::Images) }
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

fn save_frame<'a>(
    canvas: &mut folo_data::Image,
    tracks: Option<&[TrackedDetection]>,
    detections: &[Detection],
    destination: Option<(&'a Path, ImageFormat)>,
    video: Option<&mut VideoWriter>,
) -> Result<Option<&'a Path>, CliError> {
    if destination.is_none() && video.is_none() {
        return Ok(None);
    }
    match tracks {
        Some(active) => annotate_tracked(canvas, active),
        None => annotate(canvas, detections),
    }
    if let Some((dst, fmt)) = destination {
        let io = |e: String| io_err(format!("cannot write {}: {e}", json::path(dst)));
        ensure_parent(dst).map_err(|e| io(e.to_string()))?;
        let encoded = folo_data::encode(canvas, fmt).map_err(|e| io(e.to_string()))?;
        write_atomic(dst, &encoded).map_err(|e| io(e.to_string()))?;
    }
    if let Some(writer) = video {
        writer.write_frame(canvas)?;
    }
    Ok(destination.map(|(path, _)| path))
}

impl PredictSession {
    // Return owned results so the tracker can advance as callers drain the batch.
    fn run_batch(
        &mut self,
        imgs: &[folo_data::Image],
    ) -> Result<impl Iterator<Item = (folo_vision::Prediction, FrameView)> + use<>, folo_vision::Error> {
        let predictor = &self.predictor;
        let views = self.views;
        let refine_edges = self.resolved.refine_edges;
        let mut selections = Vec::new();
        let preds = if imgs.is_empty() {
            Vec::new()
        } else if let Some(sides) = views.pyramid {
            if views.adaptive_pair {
                let (preds, picked) = predictor.predict_batch_adaptive_pair(imgs, sides)?;
                selections = picked
                    .into_iter()
                    .map(|side| {
                        let index =
                            sides[1..].iter().position(|&s| s == side).expect("second view in schedule");
                        self.counts.chosen[index] += 1;
                        FrameView::Second(side)
                    })
                    .collect();
                preds
            } else if views.adaptive_pyramid {
                let (preds, used) = predictor.predict_batch_adaptive_pyramid(imgs, sides)?;
                self.counts.fourth += used.into_iter().filter(|&u| u).count();
                preds
            } else if views.refine_pyramid {
                predictor.predict_batch_refined_pyramid(imgs, sides)?
            } else {
                predictor.predict_batch_pyramid(imgs, sides)?
            }
        } else if let Some(side) = views.paired {
            predictor.predict_batch_paired(imgs, side)?
        } else if views.auto_size {
            let mut preds = Vec::with_capacity(imgs.len());
            selections = Vec::with_capacity(imgs.len());
            for img in imgs {
                let (p, size) = predictor.predict_auto_size(img, refine_edges)?;
                selections.push(FrameView::Canvas(size));
                *self.counts.canvases.entry(size).or_default() += 1;
                preds.push(p);
            }
            preds
        } else if views.fit_area {
            predictor.predict_batch_fit_area(imgs, refine_edges)?
        } else if refine_edges {
            predictor.predict_batch_with_edges(imgs, true)?
        } else {
            predictor.predict_batch_with_options(imgs, &self.predict_opts)?
        };
        let mut selections = selections.into_iter();
        Ok(preds.into_iter().map(move |p| (p, selections.next().unwrap_or(FrameView::Fixed))))
    }

    fn track_frame(
        &mut self,
        p: &mut folo_vision::Prediction,
        decode_ms: f64,
        count: impl FnOnce(&ByteTracker, &[TrackedDetection]),
    ) -> Option<Vec<TrackedDetection>> {
        let ti = &mut p.timing;
        ti.preprocess_ms += decode_ms;
        ti.total_ms += decode_ms;
        let tracks = self.tracker.as_mut().map(|trk| {
            let start = Instant::now();
            let active = track::step_tracker(trk, &p.detections, self.cal_gate.as_ref());
            let ms = start.elapsed().as_secs_f64() * 1e3;
            ti.postprocess_ms += ms;
            ti.total_ms += ms;
            count(trk, &active);
            active
        });
        self.timing.add([ti.preprocess_ms, ti.inference_ms, ti.postprocess_ms, ti.total_ms]);
        tracks
    }
}

fn box_summary(
    p: &folo_vision::Prediction,
    tracks: Option<&[TrackedDetection]>,
    classes: &[String],
) -> Vec<String> {
    if let Some(active) = tracks {
        active
            .iter()
            .take(6)
            .map(|tr| format!("#{} {} {:.2}", tr.track_id, class_name(classes, tr.class_id), tr.score))
            .collect()
    } else {
        p.detections
            .iter()
            .take(6)
            .map(|d| match classes.get(d.class as usize) {
                Some(name) => format!("{name} {:.2}", d.score),
                None => format!("class{} {:.2}", d.class, d.score),
            })
            .collect()
    }
}

fn boxes_json(p: &folo_vision::Prediction, tracks: Option<&[TrackedDetection]>, classes: &[String]) -> Value {
    if let Some(active) = tracks {
        let arr = active
            .iter()
            .map(|tr| {
                json!({
                    "x1": tr.bbox.x1, "y1": tr.bbox.y1, "x2": tr.bbox.x2, "y2": tr.bbox.y2,
                    "score": tr.score, "class": tr.class_id, "name": class_name(classes, tr.class_id),
                    "track_id": tr.track_id, "age": tr.age, "hits": tr.hits,
                })
            })
            .collect();
        Value::Array(arr)
    } else {
        json!(p.scored_boxes(classes))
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

fn finalize_done_record(
    session: &PredictSession,
    args: &PredictArgs,
    human: Option<Out>,
    done_rec: &mut Value,
    unique_track_count: usize,
) {
    if args.batch > 1 {
        done_rec["batch"] = json!(args.batch);
    }
    if args.iou_rank_blend > 0.0 {
        done_rec["iou_rank_blend"] = json!(args.iou_rank_blend);
    }
    super::thresholds::report_tables(
        done_rec,
        &session.resolved,
        args.rank_table.as_deref(),
        args.edge_table.as_deref(),
    );
    session.views.report(human, done_rec, &session.counts, &session.resolved);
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

/// Configuration validated before model loading or any input probe.
struct Prepared {
    views: Views,
    overrides: PresetOverrides,
    options: PredictOptions,
    tracking: Option<folo_vision::TrackConfig>,
}

fn check_predict_views(args: &PredictArgs) -> Result<(), CliError> {
    check_pos("predict", "--vid-stride", args.vid_stride as u64)?;
    if let Some(limit) = args.max_frames {
        check_pos("predict", "--max-frames", limit as u64)?;
    }
    super::check_auto_batch("predict", args.auto_size, args.batch)?;
    if let Some(budget_ms) = args.budget_ms {
        check_budget_ms("predict", budget_ms)?;
    }
    super::check_paired_size("predict", args.imgsz, args.paired_imgsz)
}

fn validate_upfront(args: &PredictArgs) -> Result<(PredictInput, Prepared), CliError> {
    let (views, mut overrides) = prepare_common_infer!(
        "predict",
        *args,
        bounds::INFER_IMGSZ,
        args.square.then_some(false),
        check_predict_views
    )?;
    let options = build_predict_options(args)?;
    let tracking = build_track_config(args)?;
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
    if let PredictInput::Images = &input {
        check_save_outside(args.save.as_deref(), &args.sources)?;
    }
    let standard = if options.tile.is_some() {
        MultiViewMode::Tile
    } else if options.tta.is_some() {
        MultiViewMode::Tta
    } else {
        MultiViewMode::SinglePass
    };
    overrides.multi_view = views.mode(standard);
    overrides.multi_label = args.multi_label.then_some(true);
    Ok((input, Prepared { views, overrides, options, tracking }))
}

fn setup_session(
    args: &PredictArgs,
    prepared: Prepared,
    probe: Option<folo_data::Image>,
    out: Out,
) -> Result<PredictSession, CliError> {
    let eng = |e| engine_error("predict", e);
    let Prepared { views, overrides: ov, options: predict_opts, tracking: track_cfg } = prepared;
    let cal = args
        .thresholds
        .as_deref()
        .map(|p| super::thresholds::load_thresholds(p).map(|c| (p.to_path_buf(), c)))
        .transpose()?;
    let shape = views.shape(
        format!(
            "imgsz {:?} batch {} head {:?} tile {:?} tta {}",
            args.imgsz, args.batch, args.head, args.tile, args.tta
        ),
        false,
    );
    let model = open_model("predict", &args.model, &args.runtime, &shape)?;
    if let Some((path, loaded)) = &cal {
        super::thresholds::check_thresholds_for_model(path, &loaded.calibration, model.classes().len())?;
    }
    let replaced_imgsz = views.override_size(&model).map_err(eng)?;
    let pre_imgsz = replaced_imgsz.or(args.imgsz).unwrap_or(model.imgsz());
    predict_opts.validate(pre_imgsz).map_err(eng)?;

    let mut checkpoint = model.checkpoint_profile();
    if let Some(sz) = replaced_imgsz {
        checkpoint.imgsz = sz;
    }
    let resolve = |preset, overrides: &PresetOverrides, detector: &folo_vision::Detector| {
        resolve_inference(&checkpoint, Some(preset), folo_api::InferenceTask::Predict, overrides)
            .and_then(|r| r.with_model_tables(detector))
            .map_err(eng)
    };
    let (resolved, mut predictor) = if let Some(budget_ms) = args.budget_ms {
        let pcfg = ProfileConfig {
            budget_ms: Some(budget_ms),
            override_preset: has_explicit(&args.explicit, "preset").then_some(args.preset.into()),
            task: folo_api::InferenceTask::Predict,
            overrides: ov,
            ..ProfileConfig::default()
        };
        let (mut predictor, report) =
            super::profile::profile_model(model, &pcfg, probe.as_ref().map(std::slice::from_ref))
                .map_err(eng)?;
        out.record(&json!({ "event": "profile", "profile": &report }));
        print_profile_human(out, &report);
        let resolved = resolve(report.selected, &pcfg.overrides, predictor.detector())?;
        predictor.apply_resolved(&resolved).map_err(eng)?;
        (resolved, predictor)
    } else {
        let resolved = resolve(args.preset.into(), &ov, &model)?;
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
    let tracker = track_cfg.map(ByteTracker::new).transpose().map_err(eng)?;
    let device = predictor.device().to_string();
    let precision = precision_of(predictor.detector());

    let mut effective = resolved.to_api();
    if views.pyramid.is_some() || views.paired.is_some() {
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
    let track_det_floor = tracker.as_ref().map(|_| predictor.config().conf);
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
        predict_opts,
        views,
        counts: ViewCounts::default(),
        timing: RunTiming::default(),
        device,
        precision,
    })
}

pub fn predict(args: PredictArgs, out: Out) -> Result<(), CliError> {
    let (input, prepared) = validate_upfront(&args)?;
    let ffmpeg_bin = resolve_ffmpeg_bin(args.ffmpeg.as_deref());
    match input {
        PredictInput::Images => {
            let (session, images) = setup_images_session(&args, prepared, out)?;
            if args.save_video.is_some() {
                probe_ffmpeg(&ffmpeg_bin)?;
            }
            run_images(session, images, &args, out)
        }
        PredictInput::StdinRgb24 { width, height, reset_tags } => {
            let session = setup_session(&args, prepared, None, out)?;
            if args.save_video.is_some() {
                probe_ffmpeg(&ffmpeg_bin)?;
            }
            let opener: StreamOpenFn =
                Box::new(move |_| Ok(Box::new(Rgb24StdinSource::new(width, height, reset_tags))));
            run_stream(session, vec![("stdin".into(), opener)], &args, out)
        }
        PredictInput::Streams(targets) => {
            let session = setup_session(&args, prepared, None, out)?;
            for target in &targets {
                target.check_path()?;
            }
            let needs_ffmpeg = args.save_video.is_some()
                || targets.iter().any(|t| matches!(t, StreamTarget::Rtsp(_) | StreamTarget::VideoFile(_)));
            if needs_ffmpeg {
                probe_ffmpeg(&ffmpeg_bin)?;
            }
            let openers = targets.into_iter().map(|target| target.opener(&ffmpeg_bin)).collect();
            run_stream(session, openers, &args, out)
        }
    }
}

/// Preserves exact upfront error precedence for static image sources: `--thresholds` and `--model` are validated
/// before `collect_images` checks whether image paths exist, while `--budget-ms` probes the first readable image.
fn setup_images_session(
    args: &PredictArgs,
    prepared: Prepared,
    out: Out,
) -> Result<(PredictSession, Vec<(PathBuf, PathBuf)>), CliError> {
    if args.budget_ms.is_none() {
        let session = setup_session(args, prepared, None, out)?;
        let images = collect_images(&args.sources)?;
        return Ok((session, images));
    }
    // Check thresholds & model path exist before collecting images, then probe the first readable image.
    if let Some(p) = args.thresholds.as_deref() {
        let _ = super::thresholds::load_thresholds(p)?;
    }
    let _ = crate::weights::resolve(&args.model)?;
    let images = collect_images(&args.sources)?;
    let probe = images.iter().find_map(|(p, _)| folo_data::read_image(p).ok());
    let session = setup_session(args, prepared, probe, out)?;
    Ok((session, images))
}

#[cfg(test)]
mod tests {
    use folo_test_support::TestDir;

    use super::*;
    use crate::output::ExitCode;
    use crate::output_file::dir_names;

    #[test]
    fn an_image_line_counts_its_boxes_and_lists_none_for_none() {
        let two = ["cat 0.91".to_string(), "dog 0.40".to_string()];
        assert_eq!(image_line("a.jpg", 2, &two, 9.24), "a.jpg: 2 boxes (cat 0.91, dog 0.40) 9.2 ms");
        assert_eq!(image_line("a.jpg", 1, &two[..1], 9.0), "a.jpg: 1 box (cat 0.91) 9.0 ms");
        assert_eq!(image_line("a.jpg", 0, &[], 14.7), "a.jpg: 0 boxes 14.7 ms");
        assert_eq!(image_line("a.jpg", 9, &two, 1.0), "a.jpg: 9 boxes (cat 0.91, dog 0.40, +7 more) 1.0 ms");
    }

    #[test]
    fn summaries_stop_at_six_while_records_keep_every_detection_or_active_track() {
        let classes = ["cat".to_string()];
        let bbox = folo_vision::Xyxy { x1: 1., y1: 2., x2: 4., y2: 8. };
        let p = folo_vision::Prediction {
            width: 32,
            height: 32,
            detections: (0..8).map(|class| Detection { bbox, class, score: 0.75 }).collect(),
            timing: folo_vision::Timing::new(1., 2., 3.),
        };
        let summary = box_summary(&p, None, &classes);
        assert_eq!(summary.len(), 6);
        assert_eq!(summary[0], "cat 0.75");
        assert_eq!(summary[5], "class5 0.75");
        assert_eq!(boxes_json(&p, None, &classes), json!(p.scored_boxes(&classes)));

        let tracks = [TrackedDetection { track_id: 9, age: 4, hits: 3, class_id: 2, score: 0.5, bbox }];
        assert_eq!(box_summary(&p, Some(&tracks), &classes), ["#9 2 0.50"]);
        assert_eq!(
            boxes_json(&p, Some(&tracks), &classes),
            json!([{"x1":1.0,"y1":2.0,"x2":4.0,"y2":8.0,"score":0.5,"class":2,"name":"2",
                    "track_id":9,"age":4,"hits":3}])
        );
        assert!(box_summary(&p, Some(&[]), &classes).is_empty());
        assert_eq!(boxes_json(&p, Some(&[]), &classes), json!([]));
    }

    #[test]
    fn url_scheme_distinguishes_urls_from_windows_paths() {
        for (raw, want) in [
            ("http://127.0.0.1:8080/mjpeg", Some("http")),
            ("HTTPS://example.com/cam", Some("HTTPS")),
            ("rtsp://cam/stream", Some("rtsp")),
            (r"C:\images\a.jpg", None),
            ("/tmp/a.jpg", None),
            ("relative/a.jpg", None),
        ] {
            assert_eq!(url_scheme(raw), want, "{raw}");
        }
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
