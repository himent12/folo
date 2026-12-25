//! `folo predict`: recursive image walking, `--save` confinement / collision avoidance, and atomic annotated image
//! writing.

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::time::Instant;

use folo_api::json;
use folo_data::ImageFormat;
use folo_vision::fusion::ScoreRule;
use folo_vision::model::HeadMode;
use folo_vision::preset::{
    FAST_IOU, MultiViewMode, PresetOverrides, ProfileConfig, profile_predictor, resolve_inference,
};
use folo_vision::tta::DEFAULT_TTA_SCALES;
use folo_vision::{
    ByteTracker, Detection, PredictConfig, PredictOptions, Predictor, TileConfig, TileMergeMetric,
    TrackConfig, TrackedDetection, TtaConfig,
};
use serde_json::json;

use crate::bench::{io_err, not_found_err, rt_err, usage_err};
use crate::cli::{PredictArgs, bounds};
use crate::draw::{annotate, annotate_tracked};
use crate::engine::engine_error;
use crate::output::{CliError, Out, record_path};

use super::profile::{check_budget_ms, print_effective_human, print_profile_human};
use super::{
    check_edge_max_area_frac, check_fusion_iou, check_infer_args, check_iou_args, check_pos, check_unit,
    class_name, ensure_parent, has_explicit, invalid_config, load_rank_table, open_model, precision_of,
    write_atomic,
};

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

/// Collects every image under `sources` (recursively in name order), paired with its relative path.
fn collect_images(sources: &[PathBuf]) -> Result<Vec<(PathBuf, PathBuf)>, CliError> {
    fn walk(dir: &Path, ancestors: &mut Vec<PathBuf>, out: &mut Vec<PathBuf>) -> std::io::Result<()> {
        let mut entries: Vec<PathBuf> =
            std::fs::read_dir(dir)?.filter_map(|e| Some(e.ok()?.path())).collect();
        entries.sort();
        for p in entries {
            if p.is_dir() {
                match std::fs::canonicalize(&p) {
                    Ok(canon) if !ancestors.contains(&canon) => {
                        ancestors.push(canon);
                        let res = walk(&p, ancestors, out);
                        ancestors.pop();
                        res?;
                    }
                    Ok(_) => {}
                    Err(_) => walk(&p, ancestors, out)?,
                }
            } else if folo_data::is_image_path(&p) {
                out.push(p);
            }
        }
        Ok(())
    }
    let mut out = Vec::new();
    for s in sources {
        if s.is_dir() {
            let (mut ancestors, mut found) = (std::fs::canonicalize(s).into_iter().collect(), Vec::new());
            walk(s, &mut ancestors, &mut found)
                .map_err(|e| io_err(format!("cannot read {}: {e}", json::path(s))))?;
            out.extend(found.into_iter().map(|p| {
                let rel = p.strip_prefix(s).map(Path::to_path_buf).unwrap_or_else(|_| p.clone());
                (p, rel)
            }));
        } else if s.is_file() {
            out.push((s.clone(), s.file_name().map_or_else(|| PathBuf::from("image"), PathBuf::from)));
        } else {
            return Err(not_found_err("path_not_found", format!("{} does not exist", json::path(s))));
        }
    }
    if out.is_empty() {
        return Err(not_found_err("path_not_found", "no images found in the given sources")
            .hint(format!("supported extensions: {}", folo_data::IMAGE_EXTENSIONS.join(", "))));
    }
    Ok(out)
}

/// Computes `--save` destinations (`_2`, `_3`, … on case-insensitive collisions), refusing to overwrite inputs.
fn save_paths(dir: &Path, images: &[(PathBuf, PathBuf)]) -> Result<Vec<(PathBuf, ImageFormat)>, CliError> {
    let inputs: HashSet<PathBuf> = images.iter().filter_map(|(p, _)| std::fs::canonicalize(p).ok()).collect();
    let (mut used, mut out) = (HashSet::new(), Vec::with_capacity(images.len()));
    for (path, rel) in images {
        let (fmt, ext) = if path.extension().is_some_and(|e| e.eq_ignore_ascii_case("png")) {
            (ImageFormat::Png, "png")
        } else {
            (ImageFormat::Jpeg(92), "jpg")
        };
        let base = dir.join(rel).with_extension("");
        let mut dst = PathBuf::from(format!("{}.{ext}", base.display()));
        for i in 2u32.. {
            if used.insert(dst.to_string_lossy().to_lowercase()) {
                break;
            }
            dst = PathBuf::from(format!("{}_{i}.{ext}", base.display()));
        }
        if std::fs::canonicalize(&dst).ok().is_some_and(|c| inputs.contains(&c)) {
            return Err(usage_err(format!("--save would overwrite the input image {}", json::path(path)))
                .hint("pass a --save folder outside the source folders"));
        }
        out.push((dst, fmt));
    }
    Ok(out)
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

/// Builds and validates [`TrackConfig`] when `--track` is enabled.
fn build_track_config(args: &PredictArgs) -> Result<Option<TrackConfig>, CliError> {
    if !args.track {
        return Ok(None);
    }
    let d = TrackConfig::default();
    let high_thresh = args.track_high_thresh.unwrap_or(d.high_thresh);
    let low_thresh = args.track_low_thresh.unwrap_or_else(|| d.low_thresh.min(high_thresh));
    let new_track_thresh = args.track_new_thresh.unwrap_or_else(|| d.new_track_thresh.max(high_thresh));
    let match_iou = args.track_match_iou.unwrap_or(d.match_iou);
    for (flag, v) in [
        ("--track-high-thresh", high_thresh),
        ("--track-low-thresh", low_thresh),
        ("--track-new-thresh", new_track_thresh),
        ("--track-match-iou", match_iou),
    ] {
        check_unit("predict", flag, v)?;
    }
    let min_hits = args.track_min_hits.unwrap_or(d.min_hits);
    check_pos("predict", "--track-min-hits", u64::from(min_hits))?;
    let cfg = TrackConfig {
        high_thresh,
        low_thresh,
        new_track_thresh,
        match_iou,
        track_buffer: args.track_buffer.unwrap_or(d.track_buffer),
        min_hits,
        class_aware: !args.track_class_agnostic,
        ..d
    };
    cfg.validate().map_err(|e| invalid_config("predict", e.to_string()))?;
    Ok(Some(cfg))
}

/// Detector confidence floor when ByteTrack is active so stage-2 detections down to `low_thresh` survive pre-NMS.
fn track_det_conf(pred_conf: f32, low_thresh: f32, score_rule: ScoreRule, head_mode: HeadMode) -> f32 {
    let target = pred_conf.min(low_thresh);
    if target <= 0.0 {
        return 0.0;
    }
    let strict_floor = target.next_down().max(0.0);
    if head_mode == HeadMode::O2m && score_rule.is_calibrated() {
        let p = (target as f64).clamp(1e-6, 1.0 - 1e-6);
        let logit = (p / (1.0 - p)).ln() - 1.5;
        ((1.0 / (1.0 + (-logit).exp())) as f32).min(strict_floor).max(0.0)
    } else {
        strict_floor
    }
}

/// Filters and stages detections before [`ByteTracker::update`] when calibrated per-class thresholds are active.
fn filter_detections_for_tracker(
    detections: &[Detection],
    tc: &TrackConfig,
    has_active_tracks: bool,
    global_conf: f32,
    per_class: &BTreeMap<u32, f32>,
) -> (Vec<Detection>, HashMap<u32, f32>) {
    let (mut kept, mut demoted, mut used_low_bits) =
        (Vec::with_capacity(detections.len()), Vec::new(), HashSet::new());
    let allow_stage2 = has_active_tracks && tc.low_thresh < tc.high_thresh;

    for &d in detections {
        if !d.score.is_finite() {
            continue;
        }
        let cls_thresh = per_class.get(&d.class).copied().unwrap_or(global_conf);
        if d.score >= cls_thresh {
            if d.score >= tc.low_thresh && d.score < tc.high_thresh {
                used_low_bits.insert(d.score.to_bits());
            }
            kept.push(d);
        } else if allow_stage2 && d.score >= tc.low_thresh {
            if d.score < tc.high_thresh {
                used_low_bits.insert(d.score.to_bits());
                kept.push(d);
            } else {
                demoted.push(d);
            }
        }
    }

    let mut restore_scores = HashMap::new();
    if !demoted.is_empty() {
        demoted.sort_unstable_by(|a, b| b.score.total_cmp(&a.score));
        let mut cursor = tc.high_thresh.next_down();
        for mut d in demoted {
            while cursor >= tc.low_thresh && used_low_bits.contains(&cursor.to_bits()) {
                cursor = cursor.next_down();
            }
            if cursor < tc.low_thresh || !cursor.is_finite() {
                break;
            }
            let (real, bits) = (d.score, cursor.to_bits());
            d.score = cursor;
            used_low_bits.insert(bits);
            restore_scores.insert(bits, real);
            kept.push(d);
            cursor = cursor.next_down();
        }
    }
    (kept, restore_scores)
}

fn step_tracker(
    trk: &mut ByteTracker,
    detections: &[Detection],
    calibrated_gate: Option<&(f32, BTreeMap<u32, f32>)>,
) -> Vec<TrackedDetection> {
    let Some((global_conf, per_class)) = calibrated_gate else {
        return trk.update(detections);
    };
    let (filtered, restore) = filter_detections_for_tracker(
        detections,
        trk.config(),
        trk.active_count() > 0,
        *global_conf,
        per_class,
    );
    let mut active = trk.update(&filtered);
    if !restore.is_empty() {
        for tr in &mut active {
            if let Some(&real) = restore.get(&tr.score.to_bits()) {
                tr.score = real;
            }
        }
    }
    active
}

fn save_annotated(
    mut canvas: folo_data::Image,
    tracks: Option<&[TrackedDetection]>,
    detections: &[Detection],
    dst: &Path,
    fmt: ImageFormat,
) -> Result<PathBuf, CliError> {
    match tracks {
        Some(active) => annotate_tracked(&mut canvas, active),
        None => annotate(&mut canvas, detections),
    }
    let io = |e: String| io_err(format!("cannot write {}: {e}", json::path(dst)));
    ensure_parent(dst).map_err(|e| io(e.to_string()))?;
    let encoded = folo_data::encode(&canvas, fmt).map_err(|e| io(e.to_string()))?;
    write_atomic(dst, &encoded).map_err(|e| io(e.to_string()))?;
    Ok(dst.to_path_buf())
}

/// Decodes a chunk of image paths in parallel (capped at 8 threads) while preserving input order.
fn decode_chunk(chunk: &[(PathBuf, PathBuf)]) -> (Vec<Result<folo_data::Image, String>>, f64) {
    let t = Instant::now();
    let decode = |(p, _): &(PathBuf, PathBuf)| folo_data::read_image(p).map_err(|e| e.to_string());
    if chunk.len() <= 1 {
        let out = chunk.iter().map(decode).collect();
        return (out, t.elapsed().as_secs_f64() * 1e3);
    }
    let workers = std::thread::available_parallelism().map_or(4, usize::from).min(8).min(chunk.len());
    let slot_len = chunk.len().div_ceil(workers);
    let mut parts: Vec<Vec<Result<folo_data::Image, String>>> = Vec::new();
    std::thread::scope(|scope| {
        let handles: Vec<_> = chunk
            .chunks(slot_len)
            .map(|slice| scope.spawn(move || slice.iter().map(decode).collect()))
            .collect();
        for h in handles {
            parts.push(h.join().expect("image decode worker panicked"));
        }
    });
    let out = parts.into_iter().flatten().collect();
    (out, t.elapsed().as_secs_f64() * 1e3)
}

struct BatchOutput {
    preds: Vec<folo_vision::Prediction>,
    seconds: Vec<Option<u32>>,
    canvases: Vec<Option<[u32; 2]>>,
}

#[allow(clippy::too_many_arguments)]
fn run_batch(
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

pub fn predict(args: PredictArgs, out: Out) -> Result<(), CliError> {
    let eng = |e| engine_error("predict", e);
    check_fusion_iou(args.fusion.fusion_iou.unwrap_or(folo_vision::fusion::FUSION_IOU))?;
    check_iou_args("predict", args.iou_alpha, args.iou_rank_blend)?;
    check_edge_max_area_frac("predict", args.edge_max_area_frac)?;
    let rank_table = load_rank_table("predict", args.rank_table.as_deref(), args.score, args.iou_alpha)?;
    check_infer_args(
        "predict",
        args.conf,
        args.iou.unwrap_or(FAST_IOU),
        args.max_det,
        args.imgsz,
        bounds::INFER_IMGSZ,
        Some(args.batch),
    )?;
    if args.auto_size && args.batch != 1 {
        return Err(invalid_config("predict", "--auto-size requires --batch 1"));
    }
    if let Some(budget_ms) = args.budget_ms {
        check_budget_ms("predict", budget_ms)?;
    }
    super::check_paired_size("predict", args.imgsz, args.paired_imgsz)?;
    let pyramid =
        super::pyramid_sizes("predict", &args.pyramid_sizes, args.adaptive_pyramid, args.adaptive_pair)?;
    let (predict_opts, track_cfg) = (build_predict_options(&args)?, build_track_config(&args)?);
    let cal = args
        .thresholds
        .as_deref()
        .map(|p| super::thresholds::load_thresholds(p).map(|c| (p, c)))
        .transpose()?;
    check_save_dir(args.save.as_deref())?;
    check_save_outside(args.save.as_deref(), &args.sources)?;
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
    let images = collect_images(&args.sources)?;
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
        rank_table: rank_table.clone(),
        refine_edges: refine_edges_ov,
        edge_max_area_frac: args.edge_max_area_frac,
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
        let probe = images.iter().find_map(|(p, _)| folo_data::read_image(p).ok());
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
    let mut tracker = track_cfg.as_ref().map(|tc| ByteTracker::new(tc.clone()).map_err(eng)).transpose()?;
    let dests = args.save.as_deref().map(|dir| save_paths(dir, &images)).transpose()?;
    let (classes, device, precision) =
        (predictor.classes().to_vec(), predictor.device().to_string(), precision_of(predictor.detector()));
    let (mut boxes, mut failed, mut frame_index) = (0usize, 0usize, 0usize);
    let mut fourth = 0usize;
    let mut chosen = [0usize; 3];
    let mut canvases = folo_vision::val::CanvasCounts::new();
    let mut unique_tracks: BTreeSet<u64> = BTreeSet::new();
    let (mut first, mut sum, t_all) = (None::<[f64; 4]>, [0f64; 4], Instant::now());
    let batch_size = args.batch as usize;

    for (chunk_idx, chunk) in images.chunks(batch_size).enumerate() {
        let base_i = chunk_idx * batch_size;
        let (decoded, chunk_decode_ms) = decode_chunk(chunk);
        let mut ok_imgs = Vec::with_capacity(chunk.len());
        let mut slot_map: Vec<Result<usize, String>> = Vec::with_capacity(chunk.len());
        for res in decoded {
            match res {
                Ok(img) => {
                    slot_map.push(Ok(ok_imgs.len()));
                    ok_imgs.push(img);
                }
                Err(msg) => slot_map.push(Err(msg)),
            }
        }
        let decode_ms = if ok_imgs.is_empty() { 0.0 } else { chunk_decode_ms / ok_imgs.len() as f64 };
        let mut batch_out = if ok_imgs.is_empty() {
            BatchOutput { preds: Vec::new(), seconds: Vec::new(), canvases: Vec::new() }
        } else {
            run_batch(
                &predictor,
                &ok_imgs,
                &args,
                resolved.refine_edges,
                pyramid,
                &predict_opts,
                &mut fourth,
                &mut chosen,
                &mut canvases,
            )
            .map_err(eng)?
        };
        let mut ok_iter = ok_imgs
            .into_iter()
            .zip(batch_out.preds.drain(..))
            .zip(batch_out.seconds.drain(..))
            .zip(batch_out.canvases.drain(..));

        for (offset, slot) in slot_map.into_iter().enumerate() {
            let i = base_i + offset;
            let (path, _) = &images[i];
            if let Err(msg) = slot {
                failed += 1;
                out.record(&json!({ "event": "error", "file": json::path(path), "error": { "code": "image_decode_failed", "message": msg } }));
                out.human(format!("{}: {msg}", json::path(path)));
                continue;
            }
            let (((img, mut p), second), canvas) = ok_iter.next().expect("decoded image matches prediction");
            p.timing.preprocess_ms += decode_ms;
            p.timing.total_ms += decode_ms;
            let tracks = tracker.as_mut().map(|trk| {
                let t_trk = Instant::now();
                let active = step_tracker(trk, &p.detections, cal_gate.as_ref());
                let trk_ms = t_trk.elapsed().as_secs_f64() * 1e3;
                p.timing.postprocess_ms += trk_ms;
                p.timing.total_ms += trk_ms;
                unique_tracks.extend(active.iter().map(|tr| tr.track_id));
                active
            });
            let ti = p.timing;
            let parts = [ti.preprocess_ms, ti.inference_ms, ti.postprocess_ms, ti.total_ms];
            if first.is_none() {
                first = Some(parts);
            } else {
                for (s, v) in sum.iter_mut().zip(parts) {
                    *s += v;
                }
            }
            boxes += tracks.as_ref().map_or(p.detections.len(), Vec::len);
            let saved = dests
                .as_ref()
                .map(|d| save_annotated(img, tracks.as_deref(), &p.detections, &d[i].0, d[i].1))
                .transpose()?;
            let (boxes_json, count, summary) = if let Some(active) = &tracks {
                let summary = active
                    .iter()
                    .take(6)
                    .map(|tr| {
                        format!("#{} {} {:.2}", tr.track_id, class_name(&classes, tr.class_id), tr.score)
                    })
                    .collect::<Vec<_>>();
                let arr: Vec<_> = active
                    .iter()
                    .map(|tr| {
                        json!({
                            "x1": tr.bbox.x1, "y1": tr.bbox.y1, "x2": tr.bbox.x2, "y2": tr.bbox.y2,
                            "score": tr.score, "class": tr.class_id, "name": class_name(&classes, tr.class_id),
                            "track_id": tr.track_id, "age": tr.age, "hits": tr.hits,
                        })
                    })
                    .collect();
                (json!(arr), active.len(), summary)
            } else {
                let scored = p.scored_boxes(&classes);
                let summary = scored.iter().take(6).map(|b| format!("{} {:.2}", b.name, b.score)).collect();
                (json!(scored), p.detections.len(), summary)
            };
            let mut rec = json!({
                "event": "prediction", "file": record_path(path), "image": { "width": p.width, "height": p.height },
                "boxes": boxes_json, "timing": ti.to_api(), "device": device, "dtype": precision,
                "saved": saved.as_ref().map(record_path),
            });
            if let Some(side) = second {
                rec["second_imgsz"] = json!(side);
            }
            if let Some(size) = canvas {
                rec["selected_canvas"] = json!(size);
            }
            if tracks.is_some() {
                rec["frame_index"] = json!(frame_index);
                frame_index += 1;
            }
            out.record(&rec);
            out.human(image_line(&json::path(path), count, &summary, ti.total_ms));
        }
    }

    let done = images.len() - failed;
    if done == 1 {
        sum = first.unwrap_or_default();
    }
    let n = done.saturating_sub(1).max(1) as f64;
    let timing_obj = |v: [f64; 4]| {
        json!({
            "preprocess_ms": json::round_ms(v[0]), "inference_ms": json::round_ms(v[1]),
            "postprocess_ms": json::round_ms(v[2]), "total_ms": json::round_ms(v[3]),
        })
    };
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
    let mut done_rec = json!({
        "event": "done", "images": done, "failed": failed, "boxes": boxes,
        "preset": effective.preset, "effective": effective, "iou_alpha": resolved.iou_alpha,
        "mean_timing": timing_obj(sum.map(|v| v / n)), "first_timing": first.map(timing_obj),
        "seconds": t_all.elapsed().as_secs_f64(), "saved_to": args.save.as_ref().map(record_path),
    });
    if args.batch > 1 {
        done_rec["batch"] = json!(args.batch);
    }
    if args.iou_rank_blend > 0.0 {
        done_rec["iou_rank_blend"] = json!(args.iou_rank_blend);
    }
    if let (Some(path), Some(table)) = (args.rank_table.as_deref(), rank_table.as_deref()) {
        done_rec["rank_table"] = json!(record_path(path));
        done_rec["rank_table_features"] = json!(table.num_features());
    }
    if let Some(max_frac) = resolved.edge_max_area_frac {
        done_rec["edge_max_area_frac"] = json!(max_frac);
    }
    if args.auto_size {
        super::report_auto_size(out, &mut done_rec, &canvases);
    } else if args.fit_area {
        done_rec["fit_area"] = json!(true);
        out.human(format!("fit one view to a {imgsz}×{imgsz} pixel budget per image"));
    }
    if resolved.refine_edges {
        done_rec["refine_edges"] = json!(true);
        out.human("refined box edges from RGB pixels");
    } else if let Some(side) = args.paired_imgsz {
        done_rec["paired_imgsz"] = json!(side);
        out.human(format!("paired square views at {imgsz}px and {side}px mirrored"));
    } else if let Some(sides) = pyramid {
        super::report_pyramid(
            out,
            &mut done_rec,
            sides,
            args.refine_pyramid,
            args.adaptive_pyramid.then_some(fourth),
            args.adaptive_pair.then_some(chosen),
        );
    }
    if args.tta_hflip {
        done_rec["tta_hflip"] = json!(true);
        let note = if pyramid.is_some() {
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
        out.human(note);
    }
    if tracker.is_some() {
        done_rec["tracked"] = json!(true);
        done_rec["unique_tracks"] = json!(unique_tracks.len());
        if let Some(floor) = track_det_floor {
            done_rec["track_det_conf"] = json!(floor);
        }
    }
    if let Some((path, loaded)) = &cal {
        done_rec["thresholds"] =
            super::thresholds::predict_thresholds_json(path, loaded, threshold_mismatch.as_deref());
    }
    out.record(&done_rec);
    print_effective_human(out, &effective);
    let track_note =
        if tracker.is_some() { format!(", {} unique track(s)", unique_tracks.len()) } else { String::new() };
    let thresh_note = cal.as_ref().map_or(String::new(), |(_, loaded)| {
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
    });
    let warm = if done > 1 { "; the first image, with warm-up, left out" } else { "" };
    let saved_note =
        args.save.as_ref().map_or(String::new(), |d| format!("; annotated images in {}", json::path(d)));
    out.human(format!(
        "{done} images, {boxes} boxes{track_note}; mean {:.1} ms (pre {:.1}, inference {:.1}, post {:.1}{warm}){thresh_note}{saved_note}",
        sum[3] / n, sum[0] / n, sum[1] / n, sum[2] / n
    ));
    if failed == images.len() {
        return Err(rt_err("image_decode_failed", "no image could be decoded"));
    }
    Ok(())
}

fn image_line(path: &str, boxes: usize, shown: &[String], ms: f64) -> String {
    let noun = if boxes == 1 { "box" } else { "boxes" };
    let list = match boxes {
        0 => String::new(),
        n if n > shown.len() => format!(" ({}, +{} more)", shown.join(", "), n - shown.len()),
        _ => format!(" ({})", shown.join(", ")),
    };
    format!("{path}: {boxes} {noun}{list} {ms:.1} ms")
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

    #[test]
    fn calibrated_thresholds_gate_track_admission_and_preserve_stage2_recovery() {
        let det = |class, score, x1, y1, x2, y2| Detection {
            bbox: folo_vision::Xyxy { x1, y1, x2, y2 },
            score,
            class,
        };
        let mk = |high_thresh, low_thresh, new_track_thresh| {
            ByteTracker::new(TrackConfig { high_thresh, low_thresh, new_track_thresh, ..Default::default() })
                .unwrap()
        };
        let frame0 = [det(0, 0.002, 10.0, 10.0, 30.0, 30.0), det(1, 0.006, 40.0, 40.0, 60.0, 60.0)];

        let mut trk = mk(0.001, 0.0, 0.001);
        assert!(
            step_tracker(&mut trk, &frame0, Some(&(1.0, BTreeMap::from([(0, 1.0), (1, 1.0)])))).is_empty()
        );

        let mut trk = mk(0.001, 0.0, 0.001);
        let mixed = (0.0, BTreeMap::from([(0, 0.0), (1, 1.0)]));
        for _ in 0..2 {
            let out = step_tracker(&mut trk, &frame0, Some(&mixed));
            assert_eq!((out.len(), out[0].class_id), (1, 0));
        }

        let mut trk = mk(0.5, 0.1, 0.6);
        let cal = (0.8, BTreeMap::from([(0, 0.8)]));
        let t0 = step_tracker(&mut trk, &[det(0, 0.85, 10.0, 10.0, 50.0, 50.0)], Some(&cal));
        assert_eq!(t0.len(), 1);
        let id = t0[0].track_id;

        let t1 = step_tracker(
            &mut trk,
            &[det(0, 0.65, 11.0, 10.0, 51.0, 50.0), det(0, 0.72, 120.0, 120.0, 160.0, 160.0)],
            Some(&cal),
        );
        assert_eq!((t1.len(), t1[0].track_id, t1[0].score), (1, id, 0.65));

        let t2 = step_tracker(&mut trk, &[det(0, 0.25, 12.0, 10.0, 52.0, 50.0)], Some(&cal));
        assert_eq!((t2.len(), t2[0].track_id, t2[0].score), (1, id, 0.25));

        let mut trk = mk(0.5, 0.5, 0.5);
        assert_eq!(step_tracker(&mut trk, &[det(0, 0.9, 10.0, 10.0, 50.0, 50.0)], Some(&cal)).len(), 1);
        assert!(step_tracker(&mut trk, &[det(0, 0.6, 10.0, 10.0, 50.0, 50.0)], Some(&cal)).is_empty());
    }
}
