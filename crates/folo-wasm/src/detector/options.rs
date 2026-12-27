//! Configuration, preset resolution, and result types for [`super::Detector`].

use std::collections::BTreeMap;
use std::fmt;

use folo_api::{InferencePreset, InferenceProfileReport, InferenceTask};
use folo_vision::eval::validate_per_class_conf;
use folo_vision::model::HeadMode;
use folo_vision::nms::{NmsConfig, NmsKind};
use folo_vision::preset::{
    CheckpointProfile, DEFAULT_MAX_DET, FAST_IOU, MultiViewMode, PREDICT_CONF, PresetOverrides,
    ResolvedInference, resolve_inference,
};
use serde::de::{self, MapAccess, Visitor};
use serde::{Deserialize, Deserializer, Serialize};

use super::err;
use crate::runtime::impl_display_as_str;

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

impl_display_as_str!(Precision);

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

impl_display_as_str!(FrameFitMode);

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

/// Use the strict wire-name parser for optional presets, tasks and heads (including aliases).
pub(super) fn deserialize_name<'de, D, T>(deserializer: D) -> Result<Option<T>, D::Error>
where
    D: Deserializer<'de>,
    T: std::str::FromStr,
    T::Err: fmt::Display,
{
    Option::<String>::deserialize(deserializer)?.map(|s| s.parse()).transpose().map_err(de::Error::custom)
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
            struct V;
            impl<'de> Visitor<'de> for V {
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
            deserializer.deserialize_map(V)
        }
    }
    Ok(Option::<PerClassConfMap>::deserialize(deserializer)?.map(|m| m.0))
}

/// Attach optional `per_class_conf` and `conf_inclusive` to a resolved [`NmsConfig`].
fn nms_from_resolved(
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

// Rust callers construct all three option types with flat struct literals. Keep the wire structs flat too:
// serde then checks fields in input order, including duplicate keys, without buffering a flattened map.
// This macro generates the shared fields, flat raw serde struct, Default/Deserialize impls, and builders.
macro_rules! define_detect_options {
    (
        $(#[$meta:meta])*
        pub struct $options:ident($raw:ident) {
            $(let $binding:ident = $source:expr;)?
            $(
                $(#[$doc:meta])*
                $(@raw($raw_attr:meta))*
                pub $field:ident : $ty:ty = $default:expr,
            )+
        }
    ) => {
        $(#[$meta])*
        #[derive(Clone, Debug, PartialEq)]
        pub struct $options {
            /// Score threshold in `0..=1` (fallback for classes absent from `per_class_conf`).
            pub conf: f32,
            /// NMS IoU threshold in `0..=1`.
            pub iou: f32,
            /// Detections kept, at least 1.
            pub max_det: usize,
            /// Optional per-class confidence thresholds (`class_id -> conf`, each finite in `0..=1`).
            pub per_class_conf: Option<::std::collections::BTreeMap<u32, f32>>,
            /// Use inclusive (`score >= conf`) thresholding matching `folo val`'s calibrated F1 operating points
            /// (default `false`: strict `score > conf`).
            pub conf_inclusive: bool,
            /// Inference preset (`fast`, `balanced`, or `accurate`).
            pub preset: Option<::folo_api::InferencePreset>,
            /// Rectangular stride-32 letterboxing (`Some(false)` forces square; default `true`).
            pub rect: Option<bool>,
            /// Optional evaluation head branch override (`o2m` or `o2o`).
            pub head: Option<::folo_vision::model::HeadMode>,
            /// Optional post-NMS box fusion override (`none`, `vote`, `dfl`, `sebf`, `w2`).
            pub fusion: Option<::folo_vision::fusion::BoxFusion>,
            /// Optional box fusion cluster IoU threshold in `0..=1`.
            pub fusion_iou: Option<f32>,
            /// Optional post-NMS score rescoring rule override (`none`, `dfl-loop`, `dfl-rank`, ...).
            pub score: Option<::folo_vision::fusion::ScoreRule>,
            /// Optional NMS suppression rule override (`standard`, `diou`, `soft_linear`, ...).
            pub nms_kind: Option<::folo_vision::nms::NmsKind>,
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
            $(
                $(#[$doc])*
                pub $field: $ty,
            )+
        }

        #[derive(::serde::Deserialize)]
        #[serde(default, rename_all = "camelCase")]
        struct $raw {
            conf: Option<f32>,
            iou: Option<f32>,
            max_det: Option<usize>,
            #[serde(default, deserialize_with = "crate::detector::options::deserialize_per_class_conf")]
            per_class_conf: Option<::std::collections::BTreeMap<u32, f32>>,
            conf_inclusive: bool,
            #[serde(default, deserialize_with = "crate::detector::options::deserialize_name")]
            preset: Option<::folo_api::InferencePreset>,
            rect: Option<bool>,
            #[serde(default, deserialize_with = "crate::detector::options::deserialize_name")]
            head: Option<::folo_vision::model::HeadMode>,
            fusion: Option<::folo_vision::fusion::BoxFusion>,
            fusion_iou: Option<f32>,
            score: Option<::folo_vision::fusion::ScoreRule>,
            #[serde(default, deserialize_with = "crate::detector::options::deserialize_opt_nms_kind")]
            nms_kind: Option<::folo_vision::nms::NmsKind>,
            iou_alpha: Option<f32>,
            iou_rank_blend: Option<f32>,
            refine_edges: Option<bool>,
            $(
                $(#[$raw_attr])*
                $field: $ty,
            )+
        }

        impl Default for $raw {
            fn default() -> Self {
                $(let $binding = $source;)?
                Self {
                    conf: None,
                    iou: None,
                    max_det: None,
                    per_class_conf: None,
                    conf_inclusive: false,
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
                    $($field: $default,)+
                }
            }
        }

        impl Default for $options {
            fn default() -> Self {
                Self::from_raw($raw::default())
            }
        }

        impl<'de> ::serde::Deserialize<'de> for $options {
            fn deserialize<D: ::serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
                $raw::deserialize(deserializer).map(Self::from_raw)
            }
        }

        impl $options {
            fn from_raw(raw: $raw) -> Self {
                use ::folo_vision::preset::{DEFAULT_MAX_DET, FAST_IOU, PREDICT_CONF};
                Self {
                    conf: raw.conf.unwrap_or(PREDICT_CONF),
                    iou: raw.iou.unwrap_or(FAST_IOU),
                    max_det: raw.max_det.unwrap_or(DEFAULT_MAX_DET),
                    conf_explicit: raw.conf.is_some(),
                    iou_explicit: raw.iou.is_some(),
                    max_det_explicit: raw.max_det.is_some(),
                    per_class_conf: raw.per_class_conf,
                    conf_inclusive: raw.conf_inclusive,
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
                    $($field: raw.$field,)+
                }
            }

            /// Select an inference preset (`fast`, `balanced`, or `accurate`).
            pub fn with_preset(mut self, preset: ::folo_api::InferencePreset) -> Self {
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

            /// Explicitly override the maximum detections (even when matching the default `300`).
            pub fn with_max_det(mut self, max_det: usize) -> Self {
                self.max_det = max_det;
                self.max_det_explicit = true;
                self
            }
        }
    };
}
pub(super) use define_detect_options;

define_detect_options! {
    /// Per-call options (the JS `detect` options object), with docs/API.md's `/api/predict` defaults.
    ///
    /// When `preset` is omitted and no explicit post-processing override (`iou`, `fusion`, `fusion_iou`,
    /// `score`, `nms_kind`, `iou_alpha`, `iou_rank_blend`, `refine_edges`) is passed, [`super::Detector::detect`] defaults
    /// to [`InferencePreset::Balanced`]. Supplying an explicit post-processing override without `preset`
    /// preserves legacy plain post-processing for backward compatibility.
    pub struct DetectOptions(DetectOptionsRaw) {
        /// How non-matching RGBA frames are fitted to the model's `[width, height]` in
        /// [`crate::omni::OmniRuntime::detect_rgba`] (`"stretch"` default, or `"letterbox"` for
        /// aspect-preserving webcam/video inputs). Ignored by [`super::Detector`], which always uses native
        /// stride-32 letterboxing.
        @raw(serde(default, deserialize_with = "crate::detector::options::deserialize_fit_mode"))
        pub fit_mode: FrameFitMode = FrameFitMode::Stretch,
    }
}

// Multi-view calls use the same inference options after extracting their view-specific config.
macro_rules! impl_into_call {
    ($($ty:ty),+) => {
        $(
        impl $ty {
            pub(super) fn into_call(self) -> DetectOptions {
                let Self {
                    conf, iou, max_det, conf_explicit, iou_explicit, max_det_explicit, per_class_conf,
                    conf_inclusive, preset, rect, head, fusion, fusion_iou, score, nms_kind, iou_alpha,
                    iou_rank_blend, refine_edges, ..
                } = self;
                DetectOptions {
                    conf, iou, max_det, conf_explicit, iou_explicit, max_det_explicit, per_class_conf,
                    conf_inclusive, preset, rect, head, fusion, fusion_iou, score, nms_kind, iou_alpha,
                    iou_rank_blend, refine_edges, fit_mode: Default::default(),
                }
            }
        }
        )+
    };
}
impl_into_call!(super::TileDetectOptions, super::TtaDetectOptions);

fn threshold(value: f32, explicit: bool, default: f32) -> Option<f32> {
    (explicit || !value.is_finite() || (value - default).abs() > 1e-6).then_some(value)
}

impl DetectOptions {
    fn resolve(
        &self,
        profile: &CheckpointProfile,
        loaded_imgsz: u32,
        multi_view: MultiViewMode,
    ) -> Result<ResolvedInference, String> {
        let ov = PresetOverrides {
            imgsz: (loaded_imgsz != profile.imgsz).then_some(loaded_imgsz),
            conf: threshold(self.conf, self.conf_explicit, PREDICT_CONF),
            iou: threshold(self.iou, self.iou_explicit, FAST_IOU),
            max_det: (self.max_det_explicit || self.max_det != DEFAULT_MAX_DET).then_some(self.max_det),
            rect: self.rect,
            head: self.head,
            fusion: self.fusion,
            fusion_iou: self.fusion_iou,
            score: self.score,
            nms_kind: self.nms_kind,
            iou_alpha: self.iou_alpha,
            iou_rank_blend: self.iou_rank_blend,
            refine_edges: self.refine_edges,
            multi_view,
            ..PresetOverrides::default()
        };
        let legacy = ov.iou.is_some()
            || ov.fusion.is_some()
            || ov.fusion_iou.is_some()
            || ov.score.is_some()
            || ov.nms_kind.is_some()
            || ov.iou_alpha.is_some()
            || ov.iou_rank_blend.is_some()
            || ov.refine_edges.is_some();
        let preset = self.preset.or((!legacy).then_some(InferencePreset::Balanced));
        resolve_inference(profile, preset, InferenceTask::Predict, &ov).map_err(err)
    }

    pub(super) fn prepare(
        self,
        detector: &super::Detector,
        mode: MultiViewMode,
    ) -> Result<(ResolvedInference, NmsConfig), String> {
        let resolved = self.resolve(&detector.checkpoint_profile(), detector.base_cfg.imgsz, mode)?;
        let nms = nms_from_resolved(&resolved, self.per_class_conf, self.conf_inclusive)?;
        Ok((resolved, nms))
    }
}

/// Options for automatic device/model latency-budget preset profiling ([`super::Detector::profile`]).
#[derive(Clone, Debug, Default, PartialEq, Deserialize)]
#[serde(default, rename_all = "camelCase")]
pub struct ProfileOptions {
    /// Optional target per-image latency budget in milliseconds (finite, > 0).
    pub budget_ms: Option<f64>,
    /// Optional explicit preset override (`selected` honors this while `recommended` reflects the profile).
    #[serde(default, deserialize_with = "deserialize_name")]
    pub override_preset: Option<InferencePreset>,
    /// Task defaults to profile (`predict` by default, or `val`).
    #[serde(default, deserialize_with = "deserialize_name")]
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
    #[serde(default, deserialize_with = "deserialize_name")]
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
    fn multi_view_options_preserve_shared_fields_and_explicit_defaults() {
        use super::super::{TileDetectOptions, TtaDetectOptions};

        for json in [
            "{}",
            r#"{"conf":null,"iou":null,"maxDet":null,"fitMode":null}"#,
            r#"{"conf":0.25,"iou":0.7,"maxDet":300,"perClassConf":{"2":0.6},"confInclusive":true,
                "preset":"accurate","head":"end2end","rect":false,"fusion":"vote","fusionIou":0.4,
                "score":"dfl-loop","nmsKind":{"kind":"soft_gaussian","sigma":0.4},
                "iouAlpha":0.0,"iouRankBlend":0.3,"refineEdges":false}"#,
        ] {
            let single: DetectOptions = serde_json::from_str(json).unwrap();
            let tile: TileDetectOptions = serde_json::from_str(json).unwrap();
            let tta: TtaDetectOptions = serde_json::from_str(json).unwrap();
            assert_eq!(tile.into_call(), single);
            assert_eq!(tta.into_call(), single);
        }

        let explicit = r#"{"conf":0.25,"iou":0.7,"maxDet":300}"#;
        let opts: DetectOptions = serde_json::from_str(explicit).unwrap();
        assert_eq!(opts, DetectOptions::default().with_conf(0.25).with_iou(0.7).with_max_det(300));
        assert_ne!(opts, DetectOptions::default());
    }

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
        let resolve = |j: &str| {
            let o: DetectOptions = serde_json::from_str(j).unwrap();
            let r = o.resolve(&cp, 640, MultiViewMode::SinglePass).unwrap();
            let nms = nms_from_resolved(&r, None, false).unwrap();
            (r, nms)
        };
        assert_eq!(resolve(r#"{"nmsKind":"standard"}"#).1.max_candidates, 30_000);
        assert_eq!(resolve(r#"{"nmsKind":"matrix_linear"}"#).1.max_candidates, MAX_MATRIX_NMS_CANDIDATES);
        let (mat_gau_res, mat_gau_nms) = resolve(r#"{"nmsKind":{"kind":"matrix_gaussian","sigma":0.4}}"#);
        assert_eq!(
            (mat_gau_res.to_api().nms_sigma, mat_gau_nms.max_candidates),
            (Some(0.4), MAX_MATRIX_NMS_CANDIDATES)
        );
        for bad in [
            r#"{"nmsKind":{"kind":"soft_gaussian","sigma":0.0}}"#,
            r#"{"nmsKind":{"kind":"matrix_gaussian","sigma":-0.2}}"#,
        ] {
            assert!(serde_json::from_str::<DetectOptions>(bad).is_err(), "{bad}");
        }
    }
}
