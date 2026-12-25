//! Configuration, preset resolution, and result types for [`super::Detector`].

use std::collections::BTreeMap;
use std::fmt;

use folo_api::{InferencePreset, InferenceProfileReport, InferenceTask};
use folo_vision::eval::validate_per_class_conf;
use folo_vision::fusion::{BoxFusion, ScoreRule};
use folo_vision::model::HeadMode;
use folo_vision::nms::{NmsConfig, NmsKind};
use folo_vision::preset::{
    CheckpointProfile, MultiViewMode, PresetOverrides, ResolvedInference, resolve_inference,
};
use serde::de::{self, MapAccess, Visitor};
use serde::{Deserialize, Deserializer, Serialize};

use super::err;

/// Default prediction confidence threshold (`folo_vision::preset::PREDICT_CONF`).
pub(super) const DEFAULT_CONF: f32 = 0.25;
/// Default legacy/fast NMS IoU threshold (`folo_vision::preset::FAST_IOU`).
pub(super) const DEFAULT_IOU: f32 = 0.7;
/// Default maximum detections kept per image (`folo_vision::preset::DEFAULT_MAX_DET`).
pub(super) const DEFAULT_MAX_DET: usize = 300;

/// Numeric precision for browser inference (`FoloLoadOptions.precision` and `FoloDetectorInfo.precision`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Precision {
    /// `f32` weights and activations (every backend).
    #[default]
    F32,
    /// `f16` weights and activations with `f32` accumulation (WebGPU with `shader-f16`; falls back to `f32`
    /// elsewhere).
    F16,
    /// Post-training `int8` quantized backbone & neck on the CPU (WASM SIMD128 / native SIMD) using the `.folo`
    /// file's `folo.quant` calibration metadata (`folo-*` and `folo2-*`).
    Int8,
}

impl Precision {
    /// `"f32"`, `"f16"`, or `"int8"`.
    pub fn as_str(self) -> &'static str {
        match self {
            Precision::F32 => "f32",
            Precision::F16 => "f16",
            Precision::Int8 => "int8",
        }
    }
}

impl fmt::Display for Precision {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// How an arbitrary-aspect RGBA input frame is fitted into a fixed-size model's `[width, height]`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum FrameFitMode {
    /// Stretch width and height independently to `[model_w, model_h]` (default for backward compatibility).
    #[default]
    Stretch,
    /// Preserve aspect ratio via centered grey-padded [`folo_data::Letterbox`] and unmap predicted boxes
    /// back into original pixel coordinates with [`folo_data::Letterbox::unmap_xyxy`].
    Letterbox,
}

impl FrameFitMode {
    /// `"stretch"` or `"letterbox"`.
    pub fn as_str(self) -> &'static str {
        match self {
            FrameFitMode::Stretch => "stretch",
            FrameFitMode::Letterbox => "letterbox",
        }
    }
}

impl fmt::Display for FrameFitMode {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Deserialize [`FrameFitMode`], accepting `null` as [`FrameFitMode::Stretch`].
pub(crate) fn deserialize_fit_mode<'de, D>(deserializer: D) -> Result<FrameFitMode, D::Error>
where
    D: Deserializer<'de>,
{
    Ok(Option::<FrameFitMode>::deserialize(deserializer)?.unwrap_or_default())
}

/// Parse a canonical base-10 non-negative `u32` class ID string (`"0"` or `[1-9][0-9]*` fitting in `u32`).
/// Rejects signs (`"+0"`, `"-1"`), leading zeros (`"00"`, `"01"`), whitespace, decimals, and overflows.
pub(crate) fn parse_class_id_key(key: &str) -> Option<u32> {
    if key.is_empty() || !key.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    if key.len() > 1 && key.starts_with('0') {
        return None;
    }
    key.parse::<u32>().ok()
}

/// Parse a wire `nmsKind` string into [`NmsKind`], matching `folo-server` and `folo-cli`.
pub(crate) fn parse_nms_kind(s: &str) -> Result<NmsKind, String> {
    let sigma = folo_vision::nms::DEFAULT_SOFT_NMS_SIGMA;
    match s.trim().to_ascii_lowercase().as_str() {
        "standard" | "hard" | "nms" => Ok(NmsKind::Standard),
        "diou" => Ok(NmsKind::Diou),
        "soft_linear" | "soft-linear" | "softlinear" => Ok(NmsKind::SoftLinear),
        "soft_gaussian" | "soft-gaussian" | "softgaussian" => Ok(NmsKind::SoftGaussian { sigma }),
        "matrix_linear" | "matrix-linear" | "matrixlinear" => Ok(NmsKind::MatrixLinear),
        "matrix_gaussian" | "matrix-gaussian" | "matrixgaussian" => Ok(NmsKind::MatrixGaussian { sigma }),
        other => Err(format!(
            "unknown nmsKind `{other}` (expected standard, diou, soft_linear, soft_gaussian, matrix_linear, or matrix_gaussian)"
        )),
    }
}

/// Deserialize an optional [`InferencePreset`], rejecting unknown spellings explicitly so JS typos fail fast.
pub(super) fn deserialize_opt_preset<'de, D>(deserializer: D) -> Result<Option<InferencePreset>, D::Error>
where
    D: Deserializer<'de>,
{
    let Some(s) = Option::<String>::deserialize(deserializer)? else { return Ok(None) };
    match s.parse::<InferencePreset>() {
        Ok(p) => Ok(Some(p)),
        Err(e) => Err(de::Error::custom(e)),
    }
}

/// Deserialize an optional [`InferenceTask`], rejecting unknown spellings explicitly.
fn deserialize_opt_task<'de, D>(deserializer: D) -> Result<Option<InferenceTask>, D::Error>
where
    D: Deserializer<'de>,
{
    let Some(s) = Option::<String>::deserialize(deserializer)? else { return Ok(None) };
    match s.parse::<InferenceTask>() {
        Ok(t) => Ok(Some(t)),
        Err(e) => Err(de::Error::custom(e)),
    }
}

/// Pre-NMS candidate cap for O(m²) Matrix-NMS in browser inference (matching `folo-server`).
pub const MAX_MATRIX_NMS_CANDIDATES: usize = 1024;

/// Deserialize an optional [`NmsKind`] from its wire name (`standard`, `diou`, `soft_linear`, ...)
/// or tagged object (`{ kind: "soft_gaussian" | "matrix_gaussian", sigma?: number }`).
pub(super) fn deserialize_opt_nms_kind<'de, D>(deserializer: D) -> Result<Option<NmsKind>, D::Error>
where
    D: Deserializer<'de>,
{
    let Some(val) = Option::<serde_json::Value>::deserialize(deserializer)? else { return Ok(None) };
    let kind = match val {
        serde_json::Value::Null => return Ok(None),
        serde_json::Value::String(s) => parse_nms_kind(&s).map_err(de::Error::custom)?,
        other => serde_json::from_value::<NmsKind>(other).map_err(de::Error::custom)?,
    };
    if let NmsKind::SoftGaussian { sigma } | NmsKind::MatrixGaussian { sigma } = kind
        && (!sigma.is_finite() || sigma <= 0.0)
    {
        return Err(de::Error::custom(format!("nmsKind sigma must be finite and > 0, got {sigma}")));
    }
    Ok(Some(kind))
}

/// Deserialize an optional [`HeadMode`], accepting `"o2m"`, `"o2o"`, or `"end2end"`.
pub(super) fn deserialize_opt_head<'de, D>(deserializer: D) -> Result<Option<HeadMode>, D::Error>
where
    D: Deserializer<'de>,
{
    let Some(s) = Option::<String>::deserialize(deserializer)? else { return Ok(None) };
    s.parse::<HeadMode>().map(Some).map_err(de::Error::custom)
}

/// Strict `serde` deserializer for `per_class_conf`: accepts `null` as `None`, and validates every entry's
/// canonical `u32` key and finite `[0, 1]` `f64` value as it is read (before insertion into the `BTreeMap`, so
/// duplicate keys cannot hide an earlier invalid value) before narrowing to `f32`.
pub(super) fn deserialize_per_class_conf<'de, D>(
    deserializer: D,
) -> Result<Option<BTreeMap<u32, f32>>, D::Error>
where
    D: Deserializer<'de>,
{
    struct PerClassConfMap(BTreeMap<u32, f32>);

    impl<'de> Deserialize<'de> for PerClassConfMap {
        fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
            struct MapVisitor;

            impl<'de> Visitor<'de> for MapVisitor {
                type Value = PerClassConfMap;

                fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                    f.write_str("an object mapping non-negative integer class IDs to thresholds in [0, 1]")
                }

                fn visit_map<A: MapAccess<'de>>(self, mut access: A) -> Result<Self::Value, A::Error> {
                    let mut map = BTreeMap::new();
                    while let Some((k, v)) = access.next_entry::<String, f64>()? {
                        let id = parse_class_id_key(&k).ok_or_else(|| {
                            de::Error::custom(format!(
                                "perClassConf key `{k}` must be a non-negative integer class ID"
                            ))
                        })?;
                        if !v.is_finite() || !(0.0..=1.0).contains(&v) {
                            return Err(de::Error::custom(format!(
                                "perClassConf[{k}] must be finite and in [0, 1], got {v}"
                            )));
                        }
                        map.insert(id, v as f32);
                    }
                    Ok(PerClassConfMap(map))
                }
            }

            deserializer.deserialize_map(MapVisitor)
        }
    }

    Ok(Option::<PerClassConfMap>::deserialize(deserializer)?.map(|m| m.0))
}

/// Attach optional `per_class_conf` and `conf_inclusive` to a resolved [`NmsConfig`].
pub(crate) fn nms_from_resolved(
    resolved: &ResolvedInference,
    per_class_conf: Option<BTreeMap<u32, f32>>,
    conf_inclusive: bool,
) -> Result<NmsConfig, String> {
    let per_class_conf = match per_class_conf {
        Some(map) => {
            validate_per_class_conf(&map).map_err(err)?;
            (!map.is_empty()).then_some(map)
        }
        None => None,
    };
    let mut nms = resolved.nms_config();
    if nms.nms_kind.is_matrix() {
        nms.max_candidates = nms.max_candidates.min(MAX_MATRIX_NMS_CANDIDATES);
    }
    nms.per_class_conf = per_class_conf;
    nms.conf_inclusive = conf_inclusive;
    Ok(nms)
}

/// Which backend [`super::Detector::load`] should use.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum BackendChoice {
    /// WebGPU when it initialises and runs, otherwise the CPU.
    #[default]
    Auto,
    /// WebGPU or an error.
    Webgpu,
    /// The wasm CPU backend.
    Cpu,
}

/// The backend a [`super::Detector`] runs on.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum Backend {
    /// folo-gpu on WebGPU (natively: Vulkan / DX12 / Metal).
    Webgpu,
    /// folo-core's CPU kernels (vectorised to wasm SIMD128 in browser builds).
    Cpu,
}

impl Backend {
    /// `"webgpu"` or `"cpu"`.
    pub fn as_str(self) -> &'static str {
        match self {
            Backend::Webgpu => "webgpu",
            Backend::Cpu => "cpu",
        }
    }
}

/// [`super::Detector::load`] options (the JS `load` options object; unknown fields are ignored).
#[derive(Clone, Debug, Default, Deserialize)]
#[serde(default, rename_all = "camelCase")]
pub struct LoadOptions {
    /// `auto` (default), `webgpu` or `cpu`.
    pub backend: BackendChoice,
    /// Echoed as `model_id` in every result (docs/API.md); empty by default.
    pub model_id: Option<String>,
    /// Letterbox size; defaults to the file's `folo.imgsz`.
    pub imgsz: Option<u32>,
    /// Optional precision override (`f32`, `f16`, or `int8`). When omitted (`None`): runs `f32` on WebGPU, or
    /// `int8` on the CPU when the `.folo` file carries `folo.quant` calibration metadata (`f32` otherwise).
    /// Requesting `f16` uses half precision on WebGPU with `shader-f16` and falls back to `f32` elsewhere;
    /// requesting `int8` runs the quantized CPU backend (or falls back to `f32` when `backend` is explicitly
    /// `webgpu`), with any fallback reason in [`DetectorInfo::precision_fallback`].
    pub precision: Option<Precision>,
}

/// Shared preset & post-processing resolution logic for [`DetectOptions`], [`TileDetectOptions`], and
/// [`TtaDetectOptions`].
#[allow(clippy::too_many_arguments)]
pub(crate) fn resolve_call_inference(
    profile: &CheckpointProfile,
    loaded_imgsz: u32,
    preset: Option<InferencePreset>,
    conf: f32,
    conf_explicit: bool,
    iou: f32,
    iou_explicit: bool,
    max_det: usize,
    max_det_explicit: bool,
    rect: Option<bool>,
    head: Option<HeadMode>,
    fusion: Option<BoxFusion>,
    fusion_iou: Option<f32>,
    score: Option<ScoreRule>,
    nms_kind: Option<NmsKind>,
    iou_alpha: Option<f32>,
    iou_rank_blend: Option<f32>,
    refine_edges: Option<bool>,
    multi_view: MultiViewMode,
) -> Result<ResolvedInference, String> {
    let conf_ov = (conf_explicit || !conf.is_finite() || (conf - DEFAULT_CONF).abs() > 1e-6).then_some(conf);
    let iou_ov = (iou_explicit || !iou.is_finite() || (iou - DEFAULT_IOU).abs() > 1e-6).then_some(iou);
    let max_det_ov = (max_det_explicit || max_det != DEFAULT_MAX_DET).then_some(max_det);
    let has_explicit_postproc = iou_ov.is_some()
        || fusion.is_some()
        || fusion_iou.is_some()
        || score.is_some()
        || nms_kind.is_some()
        || iou_alpha.is_some()
        || iou_rank_blend.is_some()
        || refine_edges.is_some();

    let effective_preset = match preset {
        Some(p) => Some(p),
        None if has_explicit_postproc => None,
        None => Some(InferencePreset::Balanced),
    };

    let ov = PresetOverrides {
        imgsz: (loaded_imgsz != profile.imgsz).then_some(loaded_imgsz),
        rect,
        conf: conf_ov,
        iou: iou_ov,
        max_det: max_det_ov,
        head,
        fusion,
        fusion_iou,
        score,
        nms_kind,
        iou_alpha,
        iou_rank_blend,
        refine_edges,
        multi_view,
        ..PresetOverrides::default()
    };
    resolve_inference(profile, effective_preset, InferenceTask::Predict, &ov).map_err(err)
}

/// Per-call options (the JS `detect` options object), with docs/API.md's `/api/predict` defaults.
///
/// When `preset` is omitted and no explicit post-processing override (`iou`, `fusion`, `fusion_iou`,
/// `score`, `nms_kind`, `iou_alpha`, `iou_rank_blend`, `refine_edges`) is passed, [`super::Detector::detect`] defaults
/// to [`InferencePreset::Balanced`]. Supplying an explicit post-processing override without `preset`
/// preserves legacy plain post-processing for backward compatibility.
#[derive(Clone, Debug, PartialEq)]
pub struct DetectOptions {
    /// Score threshold in `0..=1` (fallback for classes absent from `per_class_conf`).
    pub conf: f32,
    /// NMS IoU threshold in `0..=1`.
    pub iou: f32,
    /// Detections kept, at least 1.
    pub max_det: usize,
    /// Optional per-class confidence thresholds (`class_id -> conf`, each finite in `0..=1`).
    pub per_class_conf: Option<BTreeMap<u32, f32>>,
    /// Use inclusive (`score >= conf`) thresholding matching `folo val`'s calibrated F1 operating points
    /// (default `false`: strict `score > conf`).
    pub conf_inclusive: bool,
    /// How non-matching RGBA frames are fitted to the model's `[width, height]` in
    /// [`crate::omni::OmniRuntime::detect_rgba`] (`"stretch"` default, or `"letterbox"` for
    /// aspect-preserving webcam/video inputs). Ignored by [`super::Detector`], which always uses native
    /// stride-32 letterboxing.
    pub fit_mode: FrameFitMode,
    /// Inference preset (`fast`, `balanced`, or `accurate`).
    pub preset: Option<InferencePreset>,
    /// Rectangular stride-32 letterboxing (`Some(false)` forces square; default `true`).
    pub rect: Option<bool>,
    /// Optional evaluation head branch override (`o2m` or `o2o`).
    pub head: Option<HeadMode>,
    /// Optional post-NMS box fusion override (`none`, `vote`, `dfl`, `sebf`, `w2`).
    pub fusion: Option<BoxFusion>,
    /// Optional box fusion cluster IoU threshold in `0..=1`.
    pub fusion_iou: Option<f32>,
    /// Optional post-NMS score rescoring rule override (`none`, `dfl-loop`, `dfl-rank`, ...).
    pub score: Option<ScoreRule>,
    /// Optional NMS suppression rule override (`standard`, `diou`, `soft_linear`, ...).
    pub nms_kind: Option<NmsKind>,
    /// Optional FOLO v2 localization-quality fusion exponent in `[0, 1)`.
    pub iou_alpha: Option<f32>,
    /// Optional post-rank IoU logit calibration blend weight in `0..=1` (requires `iou_alpha == 0.0`).
    pub iou_rank_blend: Option<f32>,
    /// Optional single-pass RGB edge refinement override.
    pub refine_edges: Option<bool>,
    /// True when `conf` was supplied explicitly (even if equal to `0.25`).
    pub conf_explicit: bool,
    /// True when `iou` was supplied explicitly (even if equal to `0.70`), preventing preset IoU defaults.
    pub iou_explicit: bool,
    /// True when `max_det` was supplied explicitly (even if equal to `300`).
    pub max_det_explicit: bool,
}

impl Default for DetectOptions {
    fn default() -> Self {
        DetectOptions {
            conf: DEFAULT_CONF,
            iou: DEFAULT_IOU,
            max_det: DEFAULT_MAX_DET,
            per_class_conf: None,
            conf_inclusive: false,
            fit_mode: FrameFitMode::Stretch,
            preset: None,
            rect: None,
            head: None,
            fusion: None,
            fusion_iou: None,
            score: None,
            nms_kind: None,
            iou_alpha: None,
            iou_rank_blend: None,
            refine_edges: None,
            conf_explicit: false,
            iou_explicit: false,
            max_det_explicit: false,
        }
    }
}

impl DetectOptions {
    /// Select an inference preset (`fast`, `balanced`, or `accurate`).
    pub fn with_preset(mut self, preset: InferencePreset) -> Self {
        self.preset = Some(preset);
        self
    }

    /// Explicitly override the confidence threshold (even when matching the default `0.25`).
    pub fn with_conf(mut self, conf: f32) -> Self {
        self.conf = conf;
        self.conf_explicit = true;
        self
    }

    /// Explicitly override the NMS IoU threshold (even when matching the legacy default `0.70`).
    pub fn with_iou(mut self, iou: f32) -> Self {
        self.iou = iou;
        self.iou_explicit = true;
        self
    }

    /// Explicitly override the maximum detections per image (even when matching the default `300`).
    pub fn with_max_det(mut self, max_det: usize) -> Self {
        self.max_det = max_det;
        self.max_det_explicit = true;
        self
    }

    /// Resolve these options against `profile` and the detector's loaded `imgsz`.
    pub(crate) fn resolve(
        &self,
        profile: &CheckpointProfile,
        loaded_imgsz: u32,
    ) -> Result<ResolvedInference, String> {
        resolve_call_inference(
            profile,
            loaded_imgsz,
            self.preset,
            self.conf,
            self.conf_explicit,
            self.iou,
            self.iou_explicit,
            self.max_det,
            self.max_det_explicit,
            self.rect,
            self.head,
            self.fusion,
            self.fusion_iou,
            self.score,
            self.nms_kind,
            self.iou_alpha,
            self.iou_rank_blend,
            self.refine_edges,
            MultiViewMode::SinglePass,
        )
    }
}

#[derive(Default, Deserialize)]
#[serde(default, rename_all = "camelCase")]
struct DetectOptionsRaw {
    conf: Option<f32>,
    iou: Option<f32>,
    max_det: Option<usize>,
    #[serde(default, deserialize_with = "deserialize_per_class_conf")]
    per_class_conf: Option<BTreeMap<u32, f32>>,
    conf_inclusive: bool,
    #[serde(default, deserialize_with = "deserialize_fit_mode")]
    fit_mode: FrameFitMode,
    #[serde(default, deserialize_with = "deserialize_opt_preset")]
    preset: Option<InferencePreset>,
    rect: Option<bool>,
    #[serde(default, deserialize_with = "deserialize_opt_head")]
    head: Option<HeadMode>,
    fusion: Option<BoxFusion>,
    fusion_iou: Option<f32>,
    score: Option<ScoreRule>,
    #[serde(default, deserialize_with = "deserialize_opt_nms_kind")]
    nms_kind: Option<NmsKind>,
    iou_alpha: Option<f32>,
    iou_rank_blend: Option<f32>,
    refine_edges: Option<bool>,
}

impl<'de> Deserialize<'de> for DetectOptions {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let raw = DetectOptionsRaw::deserialize(deserializer)?;
        Ok(DetectOptions {
            conf: raw.conf.unwrap_or(DEFAULT_CONF),
            iou: raw.iou.unwrap_or(DEFAULT_IOU),
            max_det: raw.max_det.unwrap_or(DEFAULT_MAX_DET),
            per_class_conf: raw.per_class_conf,
            conf_inclusive: raw.conf_inclusive,
            fit_mode: raw.fit_mode,
            preset: raw.preset,
            rect: raw.rect,
            head: raw.head,
            fusion: raw.fusion,
            fusion_iou: raw.fusion_iou,
            score: raw.score,
            nms_kind: raw.nms_kind,
            iou_alpha: raw.iou_alpha,
            iou_rank_blend: raw.iou_rank_blend,
            refine_edges: raw.refine_edges,
            conf_explicit: raw.conf.is_some(),
            iou_explicit: raw.iou.is_some(),
            max_det_explicit: raw.max_det.is_some(),
        })
    }
}

/// Options for automatic device/model latency-budget preset profiling ([`super::Detector::profile`]).
#[derive(Clone, Debug, Default, PartialEq, Deserialize)]
#[serde(default, rename_all = "camelCase")]
pub struct ProfileOptions {
    /// Optional target per-image latency budget in milliseconds (finite, > 0).
    pub budget_ms: Option<f64>,
    /// Optional explicit preset override (`selected` honors this while `recommended` reflects the profile).
    #[serde(default, deserialize_with = "deserialize_opt_preset")]
    pub override_preset: Option<InferencePreset>,
    /// Task defaults to profile (`predict` by default, or `val`).
    #[serde(default, deserialize_with = "deserialize_opt_task")]
    pub task: Option<InferenceTask>,
    /// Optional input size override (multiple of 32 in `32..=8192`).
    pub imgsz: Option<u32>,
    /// Optional rectangular letterbox policy override.
    pub rect: Option<bool>,
    /// Optional confidence threshold override in `0..=1`.
    pub conf: Option<f32>,
    /// Optional maximum detections per image override (`>= 1`).
    pub max_det: Option<usize>,
    /// Optional head branch override (`o2m` or `o2o`).
    #[serde(default, deserialize_with = "deserialize_opt_head")]
    pub head: Option<HeadMode>,
    /// Warmup passes per distinct preset (`0..=100`; defaults: 3 CPU / 5 WebGPU).
    pub warmup: Option<usize>,
    /// Timed repeats per preset (`1..=500`; defaults: 10 CPU / 20 WebGPU).
    pub repeats: Option<usize>,
}

/// What [`super::Detector::info`] reports.
#[derive(Clone, Debug, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct DetectorInfo {
    /// `webgpu` or `cpu`.
    pub backend: Backend,
    /// docs/API.md's device string: `gpu:0` or `cpu`.
    pub device: String,
    /// The GPU adapter's name (WebGPU only; `None` when the browser does not disclose it, as Chrome does).
    pub adapter: Option<String>,
    /// Why `auto` fell back to the CPU, if it did.
    pub fallback: Option<String>,
    /// The precision the model runs in: `f32`, `f16`, or `int8`.
    pub precision: Precision,
    /// Why a requested or embedded precision runs in `f32`, if it does.
    pub precision_fallback: Option<String>,
    /// Whether the CPU kernels were built with wasm SIMD128.
    pub simd128: bool,
    /// CPU threads (1: the wasm build is single-threaded).
    pub threads: usize,
    /// Model family: `"folo"` (v1) or `"folo2"` (v2-Iso).
    pub family: String,
    /// Model family and scale, e.g. `folo-n` or `folo2-n`.
    pub arch: String,
    /// Active evaluation head mode: `"o2m"` (NMS) or `"o2o"` (NMS-free top-k).
    pub head_mode: String,
    /// Whether the loaded model includes a one-to-one (`o2o`) head branch.
    pub has_o2o: bool,
    /// Whether the loaded FOLO v2 model includes the `iou_head` localization-quality branch.
    pub has_iou_head: bool,
    /// Checkpoint capability tier guiding preset selection (`coco_o2m`, `custom_o2m`, `iou_head`, `o2o`, `non_standard`).
    pub checkpoint_profile: String,
    /// Letterbox size.
    pub imgsz: u32,
    /// Class names, indexed by class id.
    pub classes: Vec<String>,
    /// The `model_id` echoed in results.
    pub model_id: String,
}

/// A detection result: docs/API.md's `/api/predict` response plus the backend that produced it.
#[derive(Clone, Debug, Serialize)]
pub struct DetectResult {
    /// The `/api/predict` fields.
    #[serde(flatten)]
    pub response: folo_api::PredictResponse,
    /// `webgpu` or `cpu`.
    pub backend: Backend,
}

/// A device/model profiling result: docs/API.md's `InferenceProfileReport` plus the browser backend.
#[derive(Clone, Debug, Serialize)]
pub struct ProfileResult {
    /// The `/api/models/{id}/profile` report fields.
    #[serde(flatten)]
    pub report: InferenceProfileReport,
    /// `webgpu` or `cpu`.
    pub backend: Backend,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn nms_from_resolved_caps_matrix_nms_and_parses_tagged_sigma() {
        let cp = CheckpointProfile {
            arch: "folo-n".into(),
            family: "folo".into(),
            scale: "n".into(),
            default_head: HeadMode::O2m,
            has_o2o: false,
            has_iou_head: false,
            reg_max: 16,
            in_channels: 3,
            strides: [8, 16, 32],
            imgsz: 640,
            is_coco_classes: false,
            coco_fit: false,
            is_int8: false,
        };
        let std_opts: DetectOptions = serde_json::from_str(r#"{"nmsKind":"standard"}"#).unwrap();
        let std_nms = nms_from_resolved(&std_opts.resolve(&cp, 640).unwrap(), None, false).unwrap();
        assert_eq!(std_nms.max_candidates, 30_000);

        let mat_lin: DetectOptions = serde_json::from_str(r#"{"nmsKind":"matrix_linear"}"#).unwrap();
        let mat_lin_nms = nms_from_resolved(&mat_lin.resolve(&cp, 640).unwrap(), None, false).unwrap();
        assert_eq!(mat_lin_nms.max_candidates, MAX_MATRIX_NMS_CANDIDATES);

        let mat_gau: DetectOptions =
            serde_json::from_str(r#"{"nmsKind":{"kind":"matrix_gaussian","sigma":0.4}}"#).unwrap();
        let mat_gau_res = mat_gau.resolve(&cp, 640).unwrap();
        assert_eq!(mat_gau_res.to_api().nms_sigma, Some(0.4));
        let mat_gau_nms = nms_from_resolved(&mat_gau_res, None, false).unwrap();
        assert_eq!(mat_gau_nms.max_candidates, MAX_MATRIX_NMS_CANDIDATES);

        assert!(
            serde_json::from_str::<DetectOptions>(r#"{"nmsKind":{"kind":"soft_gaussian","sigma":0.0}}"#)
                .is_err()
        );
        assert!(
            serde_json::from_str::<DetectOptions>(r#"{"nmsKind":{"kind":"matrix_gaussian","sigma":-0.2}}"#)
                .is_err()
        );
    }
}
