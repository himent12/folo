//! Shared validation diagnostics, threshold calibration, prediction guards, and ONNX dynamic-axis helpers.

use std::collections::BTreeMap;

use axum::http::StatusCode;
use folo_api::{
    ExportFormat, ExportSpec, InferencePreset, InferenceProfileRequest, InferenceTask, ValReport, ValRequest,
};

use crate::error::{Error, Result};

pub use folo_api::{FEATURE_INFERENCE_PRESETS, FEATURE_INFERENCE_PROFILE};
pub use folo_vision::eval::{
    ClassThreshold, ImageDiagnostics, OperatingPoint, ThresholdCalibration, validate_per_class_conf,
};
pub use folo_vision::export::onnx::DynamicAxes;
pub use folo_vision::fusion::{BoxFusion, FUSION_IOU, ScoreRule};
pub use folo_vision::model::v2::DEFAULT_IOU_FUSION_ALPHA;
pub use folo_vision::nms::NmsKind;
pub use folo_vision::preset::{MAX_PROFILE_REPEATS, MAX_PROFILE_WARMUP, MultiViewMode, PresetOverrides};
pub use folo_vision::tta::DEFAULT_TTA_SCALES;
pub use folo_vision::{PredictOptions, TileConfig, TileMergeMetric, TtaConfig};

/// Capability flag: `POST /api/predict` supports SAHI `tile` and `tta`.
pub const FEATURE_PREDICT_OPTIONS: &str = "predict_options";
/// Capability flag: `/api/bench` supports `?entry_id` and `?only_if_open`.
pub const FEATURE_BENCH_UPLOAD_SAFE: &str = "bench_upload_safe";
/// Capability flag: `POST /api/val` supports per-image error diagnostics.
pub const FEATURE_VAL_DIAGNOSTICS: &str = "val_diagnostics";
/// Capability flag: `POST /api/models/{id}/export` supports independent ONNX dynamic axes.
pub const FEATURE_EXPORT_DYNAMIC_AXES: &str = "export_dynamic_axes";
/// Capability flag: `POST /api/runs` supports GPU VRAM-budget auto-batch sizing.
pub const FEATURE_TRAIN_AUTO_BATCH: &str = "train_auto_batch";
/// Capability flag: `POST /api/bench/benchmarks` supports deterministic generated-image sources.
pub const FEATURE_BENCH_GENERATED_SOURCE: &str = "bench_generated_source";
/// Capability flag: runs and estimates accept `folo2-*` architectures.
pub const FEATURE_FOLO2_ARCH: &str = "folo2_arch";
/// Capability flag: validation calibrates per-class F1 thresholds and predict honours `per_class_conf`.
pub const FEATURE_THRESHOLD_CALIBRATION: &str = "threshold_calibration";
/// Capability flag: cloud runs support per-run spot preemption retry limits and status reporting.
pub const FEATURE_CLOUD_SPOT_RESUME: &str = "cloud_spot_resume";
/// Capability flag: `POST /api/runs` honours schedule/early-stopping overrides on `TrainConfig`.
pub const FEATURE_TRAIN_SCHEDULE_OVERRIDES: &str = "train_schedule_overrides";

/// Default maximum automatic spot preemption recovery attempts per cloud run.
pub const DEFAULT_MAX_PREEMPT_RETRIES: u32 = 3;
/// Upper bound on per-run `max_preempt_retries` (`0..=20`).
pub const MAX_PREEMPT_RETRIES: u32 = 20;

/// Maximum SAHI tiles permitted in a single predict call.
pub const MAX_PREDICT_TILES: usize = 256;
/// Maximum cropped tiles predicted in a single batch.
pub const MAX_PREDICT_TILE_BATCH: usize = 32;
/// Maximum peak RGB crop bytes allocated per tiled batch chunk (256 MiB).
pub const MAX_PREDICT_CROP_BYTES: u64 = 256 * 1024 * 1024;
/// Maximum TTA views permitted in a single predict call.
pub const MAX_PREDICT_TTA_VIEWS: usize = 16;
/// Pre-NMS candidate cap for O(N^2) Matrix-NMS in HTTP `POST /api/predict` and `POST /api/val`.
pub const MAX_PREDICT_MATRIX_NMS_CANDIDATES: usize = 1024;
/// Maximum retained detections per image allowed on HTTP/MCP `POST /api/val` and `POST /api/models/{id}/profile`.
pub const MAX_VAL_MAX_DET: u32 = 3_000;
/// Maximum input resolution allowed on HTTP/MCP `POST /api/models/{id}/profile`.
pub const MAX_API_PROFILE_IMGSZ: u32 = 2048;
/// Maximum warmup passes per distinct preset allowed on HTTP/MCP `POST /api/models/{id}/profile`.
pub const MAX_API_PROFILE_WARMUP: u32 = 20;
/// Maximum timed repeats per preset allowed on HTTP/MCP `POST /api/models/{id}/profile`.
pub const MAX_API_PROFILE_REPEATS: u32 = 100;
/// Maximum `imgsz² × (warmup + repeats)` pixel-passes per distinct preset on HTTP/MCP `POST /api/models/{id}/profile`.
pub const MAX_API_PROFILE_PIXEL_PASSES: u64 = 640 * 640 * 256;
/// Server-side wall-clock deadline (in seconds) for HTTP/MCP `POST /api/models/{id}/profile`.
pub const MAX_API_PROFILE_WALL_SECS: u64 = 30;

fn bad_body(msg: impl Into<String>) -> Error {
    Error::new(StatusCode::BAD_REQUEST, "invalid_body", msg)
}

fn bad_field(field: &str, msg: impl std::fmt::Display) -> Error {
    bad_body(format!("field `{field}`: {msg}"))
}

fn bad_config(msg: impl Into<String>) -> Error {
    Error::new(StatusCode::BAD_REQUEST, "invalid_config", msg)
}

/// Optional post-processing overrides for `POST /api/predict`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PredictPostproc {
    /// Box fusion rule.
    pub fusion: BoxFusion,
    /// Cluster IoU threshold for box fusion.
    pub fusion_iou: f32,
    /// Score recalibration rule.
    pub score: ScoreRule,
    /// NMS suppression rule.
    pub nms_kind: NmsKind,
    /// FOLO v2 localization-quality fusion exponent `alpha` in `[0, 1)`.
    pub iou_alpha: f32,
}

impl Default for PredictPostproc {
    fn default() -> Self {
        Self {
            fusion: BoxFusion::None,
            fusion_iou: FUSION_IOU,
            score: ScoreRule::None,
            nms_kind: NmsKind::Standard,
            iou_alpha: DEFAULT_IOU_FUSION_ALPHA,
        }
    }
}

impl PredictPostproc {
    /// True when every setting matches the default.
    pub fn is_default(&self) -> bool {
        *self == Self::default()
    }
}

/// Validates [`PredictPostproc`].
pub fn check_predict_postproc(p: &PredictPostproc) -> Result<()> {
    if !(0.0..=1.0).contains(&p.fusion_iou) {
        return Err(bad_field("fusion_iou", format!("must be in 0..=1, got {}", p.fusion_iou)));
    }
    if !(0.0..1.0).contains(&p.iou_alpha) {
        return Err(bad_field("iou_alpha", format!("must be in [0, 1), got {}", p.iou_alpha)));
    }
    if let NmsKind::SoftGaussian { sigma } | NmsKind::MatrixGaussian { sigma } = p.nms_kind
        && (!sigma.is_finite() || sigma <= 0.0)
    {
        return Err(bad_field("nms_kind", format!("Gaussian NMS sigma must be finite and > 0, got {sigma}")));
    }
    if p.nms_kind.is_soft() && (p.score != ScoreRule::None || p.fusion.wants_owner()) {
        return Err(bad_field(
            "nms_kind",
            "cannot combine Soft-NMS or Matrix-NMS with score rescoring or `sebf`/`w2` box fusion",
        ));
    }
    Ok(())
}

/// Optional preset and explicit post-processing overrides shared by `POST /api/predict` and `POST /api/val`.
///
/// Resolution follows the unified backward-compatible rule:
/// - Explicit `preset: Some(p)` resolves `p` via `folo_vision::preset::resolve_inference` with every
///   `Some(...)` field in this spec applied as an explicit override.
/// - Omitted `preset: None` with any explicit post-processing field (`iou`, `fusion`, `fusion_iou`,
///   `score`, `nms_kind`, `iou_alpha`, `refine_edges`) preserves raw legacy behavior (`preset = None`) so
///   older clients (e.g. `iou: 1.0` client-side NMS) and explicit-only callers keep exact legacy behavior.
/// - Omitted `preset: None` with no post-processing overrides defaults to [`InferencePreset::Balanced`].
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct InferenceSpec {
    /// Requested preset (`fast`, `balanced`, `accurate`), or `None` for the backward-compatible default rule.
    pub preset: Option<InferencePreset>,
    /// Explicit confidence threshold override.
    pub conf: Option<f32>,
    /// Explicit NMS IoU threshold override.
    pub iou: Option<f32>,
    /// Explicit maximum detections override.
    pub max_det: Option<u32>,
    /// Explicit rectangular letterbox override (`true` trims padding; `false` square).
    pub rect: Option<bool>,
    /// Explicit box fusion rule override.
    pub fusion: Option<BoxFusion>,
    /// Explicit cluster IoU threshold override.
    pub fusion_iou: Option<f32>,
    /// Explicit score recalibration rule override.
    pub score: Option<ScoreRule>,
    /// Explicit NMS suppression rule override.
    pub nms_kind: Option<NmsKind>,
    /// Explicit FOLO v2 localization-quality fusion exponent override.
    pub iou_alpha: Option<f32>,
    /// Explicit single-pass RGB edge refinement override.
    pub refine_edges: Option<bool>,
}

impl InferenceSpec {
    /// True when any legacy post-processing field was explicitly supplied.
    pub fn has_legacy_postproc_override(&self) -> bool {
        self.iou.is_some()
            || self.fusion.is_some()
            || self.fusion_iou.is_some()
            || self.score.is_some()
            || self.nms_kind.is_some()
            || self.iou_alpha.is_some()
            || self.refine_edges.is_some()
    }

    /// Preset passed to `folo_vision::preset::resolve_inference` under the backward-compatible rule.
    pub fn effective_preset(&self) -> Option<InferencePreset> {
        match self.preset {
            Some(p) => Some(p),
            None if self.has_legacy_postproc_override() => None,
            None => Some(InferencePreset::Balanced),
        }
    }

    /// True when forwarding this spec over HTTP/MCP requires `FEATURE_INFERENCE_PRESETS` on a remote server.
    pub fn needs_preset_feature(&self) -> bool {
        self.preset.is_some()
            || self.rect.is_some()
            || self.refine_edges.is_some()
            || self.fusion.is_some()
            || self.fusion_iou.is_some()
            || self.score.is_some()
            || self.nms_kind.is_some()
            || self.iou_alpha.is_some()
    }

    /// True when forwarding this spec to `POST /api/val` requires `FEATURE_INFERENCE_PRESETS` on a remote server.
    pub fn needs_val_preset_feature(&self) -> bool {
        self.needs_preset_feature() || self.max_det.is_some()
    }

    /// Builds a legacy-raw spec from `PredictInput` and `PredictPostproc` (for older Rust `Store::predict` callers).
    pub fn legacy_predict(input: &crate::store::PredictInput, postproc: PredictPostproc) -> Self {
        Self {
            preset: None,
            conf: Some(input.conf),
            iou: Some(input.iou),
            max_det: Some(input.max_det),
            rect: None,
            fusion: (postproc.fusion != BoxFusion::None).then_some(postproc.fusion),
            fusion_iou: (postproc.fusion_iou != FUSION_IOU).then_some(postproc.fusion_iou),
            score: (postproc.score != ScoreRule::None).then_some(postproc.score),
            nms_kind: (postproc.nms_kind != NmsKind::Standard).then_some(postproc.nms_kind),
            iou_alpha: (postproc.iou_alpha != DEFAULT_IOU_FUSION_ALPHA).then_some(postproc.iou_alpha),
            refine_edges: None,
        }
    }

    /// Builds a legacy-raw spec from `ValRequest` (for older Rust `Store::val` callers).
    pub fn legacy_val(req: &ValRequest) -> Self {
        Self { conf: Some(req.conf), iou: Some(req.iou), ..Self::default() }
    }

    /// Extracts legacy [`PredictPostproc`] fields for fallback forwarding.
    pub fn to_legacy_postproc(&self) -> PredictPostproc {
        PredictPostproc {
            fusion: self.fusion.unwrap_or_default(),
            fusion_iou: self.fusion_iou.unwrap_or(FUSION_IOU),
            score: self.score.unwrap_or_default(),
            nms_kind: self.nms_kind.unwrap_or(NmsKind::Standard),
            iou_alpha: self.iou_alpha.unwrap_or(DEFAULT_IOU_FUSION_ALPHA),
        }
    }

    /// Converts explicit fields into [`PresetOverrides`] for centralized resolution.
    pub fn to_preset_overrides(&self, imgsz: Option<u32>, multi_view: MultiViewMode) -> PresetOverrides {
        PresetOverrides {
            imgsz,
            rect: self.rect,
            conf: self.conf,
            iou: self.iou,
            max_det: self.max_det.map(|m| m as usize),
            multi_label: None,
            head: None,
            fusion: self.fusion,
            fusion_iou: self.fusion_iou,
            score: self.score,
            nms_kind: self.nms_kind,
            iou_alpha: self.iou_alpha,
            iou_rank_blend: None,
            refine_edges: self.refine_edges,
            multi_view,
            ..PresetOverrides::default()
        }
    }
}

/// Multi-view inference mode implied by `options`.
pub(crate) fn multi_view_mode(options: &PredictOptions) -> MultiViewMode {
    if options.tile.is_some() {
        MultiViewMode::Tile
    } else if options.tta.is_some() {
        MultiViewMode::Tta
    } else {
        MultiViewMode::SinglePass
    }
}

/// Clamps tile/TTA `max_det` overrides against `resolved_max_det` and returns the effective `max_det`.
pub(crate) fn clamp_predict_max_det(options: &mut PredictOptions, resolved_max_det: usize) -> usize {
    if let Some(tile) = &mut options.tile {
        tile.max_det = tile.max_det.min(resolved_max_det);
        return tile.max_det;
    }
    if let Some(tta) = &mut options.tta {
        let cap = tta.max_det.map_or(resolved_max_det, |n| n.min(resolved_max_det));
        tta.max_det = Some(cap);
        return cap;
    }
    resolved_max_det
}

/// Runs model-independent validation shared by real and mock `predict_with_spec`.
pub(crate) fn prevalidate_predict(input: &crate::store::PredictInput, spec: &InferenceSpec) -> Result<()> {
    check_predict_options(&input.options)?;
    check_inference_spec(spec, &input.options)?;
    if let Some(map) = &input.per_class_conf {
        check_per_class_conf(map, None)?;
    }
    Ok(())
}

/// Parses a string or JSON object form of [`NmsKind`] for HTTP multipart and MCP inputs.
pub fn parse_nms_kind_str(s: &str) -> Result<NmsKind> {
    let trimmed = s.trim();
    if trimmed.starts_with('{') {
        return serde_json::from_str(trimmed).map_err(|e| bad_field("nms_kind", e));
    }
    let sigma = folo_vision::nms::DEFAULT_SOFT_NMS_SIGMA;
    match trimmed.to_ascii_lowercase().as_str() {
        "standard" => Ok(NmsKind::Standard),
        "diou" => Ok(NmsKind::Diou),
        "soft_linear" | "soft-linear" => Ok(NmsKind::SoftLinear),
        "soft_gaussian" | "soft-gaussian" => Ok(NmsKind::SoftGaussian { sigma }),
        "matrix_linear" | "matrix-linear" => Ok(NmsKind::MatrixLinear),
        "matrix_gaussian" | "matrix-gaussian" => Ok(NmsKind::MatrixGaussian { sigma }),
        other => Err(bad_field(
            "nms_kind",
            format!(
                "expected standard, diou, soft_linear, soft_gaussian, matrix_linear, matrix_gaussian, or a \
                 tagged JSON object, got `{other}`"
            ),
        )),
    }
}

/// Parses an optional JSON value into [`Option<NmsKind>`] (`null` / absent returns `None`).
pub fn parse_nms_kind_value(raw: Option<serde_json::Value>) -> Result<Option<NmsKind>> {
    match raw {
        None | Some(serde_json::Value::Null) => Ok(None),
        Some(serde_json::Value::String(s)) => parse_nms_kind_str(&s).map(Some),
        Some(v) => serde_json::from_value(v).map(Some).map_err(|e| bad_field("nms_kind", e)),
    }
}

/// Validates [`InferenceSpec`] and its compatibility with `options` before touching models or proxies.
pub fn check_inference_spec(spec: &InferenceSpec, options: &PredictOptions) -> Result<()> {
    if spec.preset == Some(InferencePreset::Unknown) {
        return Err(bad_field("preset", "expected fast, balanced, or accurate"));
    }
    if let Some(conf) = spec.conf
        && !(0.0..=1.0).contains(&conf)
    {
        return Err(bad_field("conf", format!("must be in 0..=1, got {conf}")));
    }
    if let Some(iou) = spec.iou
        && !(0.0..=1.0).contains(&iou)
    {
        return Err(bad_field("iou", format!("must be in 0..=1, got {iou}")));
    }
    if let Some(max_det) = spec.max_det
        && max_det == 0
    {
        return Err(bad_field("max_det", "must be at least 1"));
    }
    check_predict_postproc(&spec.to_legacy_postproc())?;
    if spec.refine_edges == Some(true) && (options.tile.is_some() || options.tta.is_some()) {
        return Err(bad_field(
            "refine_edges",
            "cannot be combined with tile or tta; RGB edge refinement only applies to single-pass inference",
        ));
    }
    Ok(())
}

/// Validates [`InferenceSpec`] for `POST /api/val`.
pub fn check_val_inference_spec(spec: &InferenceSpec) -> Result<()> {
    check_inference_spec(spec, &PredictOptions::default())?;
    if let Some(max_det) = spec.max_det
        && max_det > MAX_VAL_MAX_DET
    {
        return Err(bad_field("max_det", format!("must be in 1..={MAX_VAL_MAX_DET}, got {max_det}")));
    }
    Ok(())
}

/// Validates [`InferenceProfileRequest`] upfront (`400 invalid_body`) before acquiring the GPU or proxying.
pub fn check_profile_request(req: &InferenceProfileRequest) -> Result<()> {
    if let Some(b) = req.budget_ms
        && (!b.is_finite() || b <= 0.0)
    {
        return Err(bad_field("budget_ms", format!("must be finite and > 0, got {b}")));
    }
    if req.override_preset == Some(InferencePreset::Unknown) {
        return Err(bad_field("override_preset", "expected fast, balanced, or accurate"));
    }
    if req.task == Some(InferenceTask::Unknown) {
        return Err(bad_field("task", "expected predict or val"));
    }
    if let Some(s) = req.imgsz
        && (!s.is_multiple_of(32) || !(32..=MAX_API_PROFILE_IMGSZ).contains(&s))
    {
        return Err(bad_field(
            "imgsz",
            format!("must be a multiple of 32 in 32..={MAX_API_PROFILE_IMGSZ}, got {s}"),
        ));
    }
    if let Some(c) = req.conf
        && !(0.0..=1.0).contains(&c)
    {
        return Err(bad_field("conf", format!("must be in 0..=1, got {c}")));
    }
    if let Some(m) = req.max_det
        && (m == 0 || m > MAX_VAL_MAX_DET)
    {
        return Err(bad_field("max_det", format!("must be in 1..={MAX_VAL_MAX_DET}, got {m}")));
    }
    if let Some(w) = req.warmup
        && w > MAX_API_PROFILE_WARMUP
    {
        return Err(bad_field("warmup", format!("must be at most {MAX_API_PROFILE_WARMUP}, got {w}")));
    }
    if let Some(r) = req.repeats
        && (r == 0 || r > MAX_API_PROFILE_REPEATS)
    {
        return Err(bad_field("repeats", format!("must be in 1..={MAX_API_PROFILE_REPEATS}, got {r}")));
    }
    if let Some(s) = req.imgsz {
        check_profile_workload(s, false, req)?;
    }
    match (&req.dataset_id, &req.image_id) {
        (None, None) => {}
        (Some(ds), Some(im)) if !ds.trim().is_empty() && !im.trim().is_empty() => {}
        _ => {
            return Err(bad_field(
                "dataset_id",
                "dataset_id and image_id must both be non-empty when profiling on a dataset image",
            ));
        }
    }
    Ok(())
}

/// Validates combined profiling resolution and pass budget (`imgsz² × (warmup + repeats)`) against
/// server limits before acquiring the training gate or predictor lock.
pub fn check_profile_workload(model_imgsz: u32, is_gpu: bool, req: &InferenceProfileRequest) -> Result<()> {
    let imgsz = req.imgsz.unwrap_or(model_imgsz);
    if !imgsz.is_multiple_of(32) || !(32..=MAX_API_PROFILE_IMGSZ).contains(&imgsz) {
        return Err(bad_field(
            "imgsz",
            format!("effective imgsz must be a multiple of 32 in 32..={MAX_API_PROFILE_IMGSZ}, got {imgsz}"),
        ));
    }
    let warmup = req.warmup.unwrap_or(if is_gpu {
        folo_vision::preset::DEFAULT_GPU_WARMUP as u32
    } else {
        folo_vision::preset::DEFAULT_CPU_WARMUP as u32
    });
    let repeats = req.repeats.unwrap_or(if is_gpu {
        folo_vision::preset::DEFAULT_GPU_REPEATS as u32
    } else {
        folo_vision::preset::DEFAULT_CPU_REPEATS as u32
    });
    let passes = warmup as u64 + repeats as u64;
    let pixel_passes = (imgsz as u64).saturating_mul(imgsz as u64).saturating_mul(passes);
    if pixel_passes > MAX_API_PROFILE_PIXEL_PASSES {
        return Err(bad_field(
            "repeats",
            format!(
                "combined profiling workload ({imgsz}x{imgsz} x {passes} passes) exceeds the server limit \
                 ({MAX_API_PROFILE_PIXEL_PASSES} pixel-passes); reduce imgsz, warmup, or repeats"
            ),
        ));
    }
    Ok(())
}

/// Validates `options` independent of model `imgsz` or image dimensions.
pub fn check_predict_options(options: &PredictOptions) -> Result<()> {
    if options.tile.is_some() && options.tta.is_some() {
        return Err(bad_field("tile", "cannot be combined with tta"));
    }
    if let Some(tile) = &options.tile {
        tile.validate().map_err(|e| bad_field("tile", e))?;
        if tile.tile_batch > MAX_PREDICT_TILE_BATCH {
            return Err(bad_field(
                "tile",
                format!("tile_batch must be at most {MAX_PREDICT_TILE_BATCH}, got {}", tile.tile_batch),
            ));
        }
    }
    if let Some(tta) = &options.tta {
        tta.validate().map_err(|e| bad_field("tta", e))?;
        if tta.scales.len() > MAX_PREDICT_TTA_VIEWS {
            return Err(bad_field(
                "tta",
                format!("at most {MAX_PREDICT_TTA_VIEWS} scales are allowed, got {}", tta.scales.len()),
            ));
        }
    }
    Ok(())
}

fn axis_tile_count(img_len: u32, tile_len: u32, overlap: f32) -> usize {
    let tw = tile_len.min(img_len);
    if tw == img_len || tw == 0 {
        return 1;
    }
    let overlap_px = ((tw as f64) * (overlap as f64)).round() as u32;
    let stride = tw.saturating_sub(overlap_px.min(tw - 1)).max(1);
    ((img_len - tw) as usize).div_ceil(stride as usize) + 1
}

/// Validates `options` against `model_imgsz` and optional image `(width, height)`.
pub fn check_predict_workload(
    options: &PredictOptions,
    model_imgsz: u32,
    image_size: Option<(u32, u32)>,
) -> Result<()> {
    options.validate(model_imgsz).map_err(|e| {
        bad_config(e.to_string())
            .hint("check `tile` / `tta` settings against the model's input size (32..=8192)")
    })?;
    if let (Some(tile), Some((w, h))) = (&options.tile, image_size) {
        let tiles = axis_tile_count(w, tile.tile_width, tile.overlap_x).saturating_mul(axis_tile_count(
            h,
            tile.tile_height,
            tile.overlap_y,
        ));
        if tiles > MAX_PREDICT_TILES {
            return Err(bad_config(format!(
                "tiled prediction on {w}x{h} with {}x{} tiles produces {tiles} tiles, exceeding the server limit of {MAX_PREDICT_TILES}",
                tile.tile_width, tile.tile_height
            ))
            .hint("use a larger tile size or lower overlap"));
        }
        let crop_bytes = (tiles.min(tile.tile_batch) as u64)
            .saturating_mul(tile.tile_width.min(w) as u64)
            .saturating_mul(tile.tile_height.min(h) as u64)
            .saturating_mul(3);
        if crop_bytes > MAX_PREDICT_CROP_BYTES {
            return Err(bad_config(format!(
                "tiled prediction on {w}x{h} with {}x{} tiles and tile_batch {} needs {:.1} MiB of crop buffers per batch chunk, exceeding the server limit of {} MiB",
                tile.tile_width,
                tile.tile_height,
                tile.tile_batch,
                crop_bytes as f64 / (1024.0 * 1024.0),
                MAX_PREDICT_CROP_BYTES / (1024 * 1024),
            ))
            .hint("reduce `tile_batch` or use a smaller tile size"));
        }
    }
    if let Some(tta) = &options.tta {
        let sizes = tta.resolve_imgszs(model_imgsz).map_err(|e| {
            bad_config(e.to_string()).hint("check `tta.scales` against the model's input size (32..=8192)")
        })?;
        let views = sizes.len().saturating_mul(if tta.hflip { 2 } else { 1 });
        if views > MAX_PREDICT_TTA_VIEWS {
            return Err(bad_config(format!(
                "TTA produces {views} views, exceeding the server limit of {MAX_PREDICT_TTA_VIEWS}"
            ))
            .hint("pass fewer scales or set `hflip: false`"));
        }
    }
    Ok(())
}

/// Validates optional per-class confidence thresholds.
pub fn check_per_class_conf(map: &BTreeMap<u32, f32>, num_classes: Option<usize>) -> Result<()> {
    validate_per_class_conf(map).map_err(|e| bad_field("per_class_conf", e))?;
    if let Some(nc) = num_classes
        && let Some(&class) = map.keys().find(|&&c| (c as usize) >= nc)
    {
        return Err(bad_config(format!(
            "per_class_conf: class {class} is out of range for model with {nc} classes (0..{nc})"
        )));
    }
    Ok(())
}

/// Extended validation output returned by [`crate::Store::val_extended`].
#[derive(Clone, Debug)]
pub struct ValExtended {
    /// Core validation report.
    pub report: ValReport,
    /// Optional per-image error diagnostics.
    pub diagnostics: Option<ValDiagnostics>,
    /// Optional calibrated global and per-class F1 thresholds.
    pub thresholds: Option<ThresholdCalibration>,
}

/// Extra run options carried alongside [`folo_api::TrainConfig`].
#[derive(Clone, Debug, Default, PartialEq)]
pub struct RunOptions {
    /// Opt-in GPU VRAM-budget auto-batch settings.
    pub auto_batch: AutoBatchOptions,
    /// Optional `folo2-*` architecture override.
    pub arch: Option<String>,
    /// Optional per-run cloud spot preemption retry override (`0..=20`).
    pub max_preempt_retries: Option<u32>,
}

impl RunOptions {
    /// True when no extra run options are set.
    pub fn is_default(&self) -> bool {
        self.auto_batch.is_default() && self.arch.is_none() && self.max_preempt_retries.is_none()
    }
}

/// Spot preemption auto-resume status of a cloud training run.
#[derive(Clone, Debug, Default, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct CloudPreemptionStatus {
    /// Automatic preemption recovery attempts already started.
    pub retries: u32,
    /// Configured maximum automatic preemption recovery attempts (`0` disables auto-resume).
    pub max_retries: u32,
    /// True while waiting to provision a replacement worker after preemption.
    pub recovering: bool,
    /// Ledger ids of earlier instances replaced after preemption, oldest first.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub preempted_instances: Vec<String>,
}

/// Validates `max_preempt_retries` (`0..=20`, cloud compute only).
pub fn check_max_preempt_retries(retries: Option<u32>, has_compute: bool) -> Result<()> {
    let Some(n) = retries else { return Ok(()) };
    if !has_compute {
        return Err(bad_config(
            "max_preempt_retries is only valid for cloud runs (set `compute` alongside it)",
        )
        .hint("omit `max_preempt_retries` for local training, or pass `compute` to train on cloud"));
    }
    if n > MAX_PREEMPT_RETRIES {
        return Err(bad_config(format!("max_preempt_retries must be in 0..={MAX_PREEMPT_RETRIES}, got {n}"))
            .hint("pick a value in 0..=20 (0 disables automatic preemption recovery)"));
    }
    Ok(())
}

/// Parses `folo-{n..x}` or `folo2-{n..x}` into `(Arch, Option<override>)`.
pub fn parse_arch_override(raw: &str) -> Result<(folo_api::Arch, Option<String>)> {
    if let Some(arch) = folo_api::Arch::parse(raw) {
        return Ok((arch, None));
    }
    if let Some(scale) = raw.strip_prefix("folo2-")
        && let Some(arch) = folo_api::Arch::parse(&format!("folo-{scale}"))
    {
        return Ok((arch, Some(raw.to_string())));
    }
    Err(Error::new(
        StatusCode::UNPROCESSABLE_ENTITY,
        "invalid_body",
        format!(
            "arch: expected one of folo-n, folo-s, folo-m, folo-l, folo-x, folo2-n, folo2-s, folo2-m, folo2-l, \
             folo2-x, got {raw:?}"
        ),
    ))
}

/// Validates an optional architecture override and returns its scale [`folo_api::Arch`].
pub fn check_arch_override(arch: Option<&str>) -> Result<Option<folo_api::Arch>> {
    let Some(raw) = arch else { return Ok(None) };
    parse_arch_override(raw).map(|(a, _)| Some(a)).map_err(|_| {
        bad_config(format!(
            "arch: unknown architecture {raw:?} (expected folo-n..folo-x or folo2-n..folo2-x)"
        ))
    })
}

/// Returns `arch_override` when set, else `arch.as_str()`.
pub fn effective_arch(arch: folo_api::Arch, arch_override: Option<&str>) -> &str {
    arch_override.unwrap_or_else(|| arch.as_str())
}

/// Default run name for an explicit architecture string, truncated to [`crate::store::MAX_RUN_NAME_CHARS`].
pub fn default_run_name_for_arch(dataset: &str, arch: &str) -> String {
    let size = arch.strip_prefix("folo-").unwrap_or(arch);
    let room = crate::store::MAX_RUN_NAME_CHARS.saturating_sub(size.chars().count() + 1);
    let base: String = dataset.chars().take(room).collect();
    format!("{}-{size}", base.trim_end())
}

/// Opt-in GPU VRAM-budget auto-batch settings.
#[derive(Clone, Copy, Debug, Default, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct AutoBatchOptions {
    /// Whether GPU VRAM-budget auto-batch sizing is enabled.
    #[serde(default)]
    pub enabled: bool,
    /// Optional target VRAM utilization fraction in `0.25..=0.95`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub target_utilization: Option<f64>,
}

impl AutoBatchOptions {
    /// True when auto-batch is disabled and no target utilization is set.
    pub fn is_default(&self) -> bool {
        !self.enabled && self.target_utilization.is_none()
    }
}

/// Validates [`AutoBatchOptions`].
pub fn check_auto_batch_options(opts: &AutoBatchOptions) -> Result<()> {
    if let Some(target) = opts.target_utilization {
        let (min, max) =
            (folo_vision::train::MIN_AUTO_BATCH_UTILIZATION, folo_vision::train::MAX_AUTO_BATCH_UTILIZATION);
        if !(target.is_finite() && (min..=max).contains(&target)) {
            return Err(bad_config(format!(
                "auto_batch_target must be finite in {min}..={max}, got {target}"
            )));
        }
        if !opts.enabled {
            return Err(bad_config(
                "auto_batch_target requires auto-batch sizing (`batch: \"auto\"` or `auto_batch: true`)",
            ));
        }
    }
    Ok(())
}

/// Default number of worst failing images returned for validation diagnostics.
pub const DEFAULT_VAL_DIAG_WORST: usize = 10;
/// Maximum `worst` images returned in a validation diagnostics response.
pub const MAX_VAL_DIAG_WORST: usize = 50;
/// Default confidence threshold for per-image error diagnosis.
pub const DEFAULT_VAL_DIAG_CONF: f32 = 0.25;
/// Default TP IoU threshold for per-image error diagnosis.
pub const DEFAULT_VAL_DIAG_TP_IOU: f32 = 0.50;
/// Default background IoU threshold for per-image error diagnosis.
pub const DEFAULT_VAL_DIAG_BG_IOU: f32 = 0.10;

/// Settings for optional per-image detection error diagnosis during validation.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ValDiagConfig {
    /// Maximum worst failing images to return (`1..=50`).
    pub worst: usize,
    /// Confidence threshold (`0..=1`).
    pub conf: f32,
    /// True-positive IoU threshold (`0..=1`).
    pub tp_iou: f32,
    /// Background IoU threshold (`0..=tp_iou`).
    pub bg_iou: f32,
}

impl Default for ValDiagConfig {
    fn default() -> Self {
        Self {
            worst: DEFAULT_VAL_DIAG_WORST,
            conf: DEFAULT_VAL_DIAG_CONF,
            tp_iou: DEFAULT_VAL_DIAG_TP_IOU,
            bg_iou: DEFAULT_VAL_DIAG_BG_IOU,
        }
    }
}

/// Aggregated error breakdown across all diagnosed validation images.
#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct ValDiagnosticsSummary {
    /// Total ground-truth boxes.
    pub num_truths: u64,
    /// Total detections above `conf`.
    pub num_preds: u64,
    /// Total true positives.
    pub tp: u64,
    /// Total false positives.
    pub fp: u64,
    /// Total missed ground-truth objects (false negatives).
    pub fn_count: u64,
    /// Correct-class detections with `bg_iou <= IoU < tp_iou`.
    pub localization_errors: u64,
    /// Wrong-class detections overlapping ground truth at `IoU >= bg_iou`.
    pub class_confusions: u64,
    /// Duplicate correct-class detections overlapping an already-matched ground truth.
    pub duplicate_errors: u64,
    /// False positives with `IoU < bg_iou` against every ground-truth box.
    pub background_fp: u64,
    /// Mean per-image F1.
    pub mean_f1: f32,
    /// Mean IoU over true positives.
    pub mean_tp_iou: f32,
}

/// Optional per-image error diagnosis payload returned alongside [`ValReport`].
#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct ValDiagnostics {
    /// Confidence threshold used.
    pub conf: f32,
    /// TP IoU threshold used.
    pub tp_iou: f32,
    /// Background IoU threshold used.
    pub bg_iou: f32,
    /// Number of images diagnosed.
    pub images_diagnosed: u64,
    /// Number of images with at least one FP or FN error.
    pub failing_images: u64,
    /// Aggregated counts and averages.
    pub summary: ValDiagnosticsSummary,
    /// Worst failing images ranked by total errors descending.
    pub worst_images: Vec<ImageDiagnostics>,
}

/// Validates [`ValDiagConfig`].
pub fn check_val_diag_config(cfg: &ValDiagConfig) -> Result<()> {
    if !(1..=MAX_VAL_DIAG_WORST).contains(&cfg.worst) {
        return Err(bad_body(format!("worst must be in 1..={MAX_VAL_DIAG_WORST}, got {}", cfg.worst)));
    }
    let unit = |x: f32| (0.0..=1.0).contains(&x);
    if !unit(cfg.conf) || !unit(cfg.tp_iou) || !unit(cfg.bg_iou) {
        return Err(bad_body(format!(
            "diag_conf, diag_tp_iou and diag_bg_iou must be in 0..=1, got conf {} tp_iou {} bg_iou {}",
            cfg.conf, cfg.tp_iou, cfg.bg_iou
        )));
    }
    if cfg.bg_iou > cfg.tp_iou {
        return Err(bad_body(format!(
            "diag_bg_iou ({}) must not exceed diag_tp_iou ({})",
            cfg.bg_iou, cfg.tp_iou
        )));
    }
    Ok(())
}

/// Validates an export request with independent ONNX dynamic axes.
pub fn check_export_axes(spec: &ExportSpec, axes: DynamicAxes) -> Result<()> {
    crate::store::check_export(spec)?;
    if spec.format != ExportFormat::Onnx && axes.is_any() {
        return Err(bad_body("dynamic_batch and dynamic_hw only apply to format `onnx`"));
    }
    Ok(())
}
