//! Inference presets, resolved effective settings, and automatic device/model profiling types.
//!
//! Shared across `folo-vision`, `folo-cli`, `folo-server`, `folo-client`, `folo-mcp`, `folo-wasm`,
//! and FOLO Desktop (`apps/desktop`). Keep field names and enum spellings in sync with `docs/API.md`
//! and `web/src/lib/api/types.ts`.

use std::fmt;
use std::str::FromStr;

use serde::{Deserialize, Serialize};

use crate::ImageSize;

/// [`crate::SystemResponse::features`]: `POST /api/predict` and `POST /api/val` accept `preset`,
/// `refine_edges`, and return `effective` inference settings.
pub const FEATURE_INFERENCE_PRESETS: &str = "inference_presets";

/// [`crate::SystemResponse::features`]: `POST /api/models/{id}/profile` measures `fast`, `balanced`,
/// and `accurate` presets on the target device and recommends the best feasible preset for a latency budget.
pub const FEATURE_INFERENCE_PROFILE: &str = "inference_profile";

defaults! {
    fn default_nms_kind_str() -> String = "standard".into();
    fn default_iou_alpha() -> f32 = 0.5;
    fn default_fusion_iou() -> f32 = 0.75;
}

api_enums! {
    /// High-level inference quality/latency preset shared across CLI, HTTP, MCP, Studio, Desktop, and WASM.
    #[serde(rename_all = "lowercase")]
    [Default, Hash]
    InferencePreset {
        Fast => "Prioritizes latency: single-pass plain NMS (`iou = 0.70`, no fusion, rescoring, or edge refinement) or NMS-free `o2o` top-k. Reproduces legacy plain post-processing.",
        #[default]
        Balanced => "Checkpoint-aware recommendation: SEBF + DFL-Rank (`iou = 0.78`) on compatible COCO `o2m` checkpoints, model-free SEBF on custom `o2m` / `iou_head` checkpoints, and NMS-free top-k on `o2o` checkpoints.",
        Accurate => "Advanced scoring, fusion, and edge refinement when supported: adds single-pass RGB edge refinement on compatible COCO `o2m` checkpoints and analytical DFL-Loop rescoring on custom `o2m` checkpoints without blindly applying COCO fits.",
        #[serde(other)] #[cfg_attr(feature = "schema", schemars(skip))] Unknown =>
            "A preset this build does not know (from a newer server or client): decodes instead of failing the whole record, and is refused when executing inference (`invalid_config`). Never sent; not in the schema.",
    }
    /// Inference task whose baseline confidence, canvas, and multi-label defaults apply.
    #[serde(rename_all = "lowercase")]
    [Default, Hash]
    InferenceTask {
        #[default]
        Predict => "Prediction defaults (`conf = 0.25`, rectangular letterbox `rect = true`, single-label).",
        Val => "Validation defaults (`conf = 0.001`, square letterbox `rect = false`, multi-label).",
        #[serde(other)] #[cfg_attr(feature = "schema", schemars(skip))] Unknown =>
            "A task this build does not know. Never sent; not in the schema.",
    }
}

enum_str!(InferencePreset [ALL, parse] {
    Fast => "fast",
    Balanced => "balanced",
    Accurate => "accurate",
} extra {
    Unknown => "unknown",
});

enum_str!(InferenceTask [ALL, parse] {
    Predict => "predict",
    Val => "val",
} extra {
    Unknown => "unknown",
});

impl fmt::Display for InferencePreset {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for InferencePreset {
    type Err = String;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        let norm = s.trim().to_ascii_lowercase();
        Self::parse(&norm)
            .ok_or_else(|| format!("unknown inference preset `{s}` (expected fast, balanced, or accurate)"))
    }
}

impl fmt::Display for InferenceTask {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for InferenceTask {
    type Err = String;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        let norm = s.trim().to_ascii_lowercase();
        Self::parse(&norm).ok_or_else(|| format!("unknown inference task `{s}` (expected predict or val)"))
    }
}

api_structs! {
    /// Effective inference settings resolved from a preset, checkpoint capabilities, task defaults, and explicit overrides.
    EffectiveInference {
        #[serde(default, skip_serializing_if = "Option::is_none")]
        pub preset: Option<InferencePreset> =>
            "Requested preset (`fast`, `balanced`, or `accurate`), or `null` when running raw legacy / explicit-only settings.",
        #[serde(default)]
        pub task: InferenceTask => "Task whose baseline defaults (`conf`, `rect`, `multi_label`) applied (`predict` or `val`).",
        pub imgsz: u32 => "Effective letterbox input size in pixels.",
        pub rect: bool => "Rectangular padding trim (`true` by default for `predict`, `false` square for `val`).",
        pub conf: f32 => "Confidence threshold.",
        pub iou: f32 => "NMS IoU threshold (unused by `o2o` heads).",
        pub max_det: u32 => "Maximum detections kept per image.",
        #[serde(default)]
        pub multi_label: bool => "Multi-label candidate extraction (`false` for `predict`, `true` for `val`).",
        pub head: String => "Active detection head branch (`o2m` or `o2o`).",
        pub fusion: String => "Active post-NMS box fusion (`none`, `vote`, `dfl`, `sebf`, `w2`).",
        #[serde(default = "default_fusion_iou")]
        pub fusion_iou: f32 => "Cluster IoU threshold for box fusion.",
        pub score: String => "Active post-NMS score rule (`none`, `dfl-loop`, `dfl-rank`, ...).",
        #[serde(default = "default_nms_kind_str")]
        pub nms_kind: String => "Active NMS suppression rule (`standard`, `diou`, `soft_linear`, `soft_gaussian`, `matrix_linear`, `matrix_gaussian`).",
        #[serde(default, skip_serializing_if = "Option::is_none")]
        pub nms_sigma: Option<f32> => "Gaussian decay sigma when `nms_kind` is `soft_gaussian` or `matrix_gaussian` (`null` / omitted otherwise).",
        #[serde(default = "default_iou_alpha")]
        pub iou_alpha: f32 => "FOLO v2 localization-quality fusion exponent.",
        #[serde(default)]
        pub refine_edges: bool => "Whether single-pass RGB edge refinement (`--refine-edges`) is active.",
        #[serde(default)]
        pub checkpoint_profile: String => "Checkpoint capability tier that guided resolution (`coco_o2m`, `custom_o2m`, `iou_head`, `o2o`, `non_standard`).",
        #[serde(default, skip_serializing_if = "Vec::is_empty")]
        pub overrides: Vec<String> => "Explicit caller overrides that superseded preset or task defaults.",
        #[serde(default, skip_serializing_if = "Vec::is_empty")]
        pub notes: Vec<String> => "Human-readable notes explaining checkpoint-aware adaptations, skipped features, or compatibility fallbacks.",
    }
    /// Measured latency and effective settings for one inference preset on the active device and model.
    PresetProfileEntry {
        pub preset: InferencePreset => "The profiled preset (`fast`, `balanced`, or `accurate`).",
        pub effective: EffectiveInference => "Effective inference settings executed for this preset on this checkpoint.",
        pub median_ms: f64 => "Median end-to-end latency per image in milliseconds (unrounded to preserve exact `meets_budget` comparison precision).",
        pub p90_ms: f64 => "90th-percentile end-to-end latency per image in milliseconds.",
        pub p95_ms: f64 => "95th-percentile end-to-end latency per image in milliseconds.",
        pub min_ms: f64 => "Minimum observed latency per image in milliseconds.",
        pub max_ms: f64 => "Maximum observed latency per image in milliseconds.",
        pub preprocess_ms: f64 => "Median preprocess stage latency in milliseconds (measured without extra mid-pass GPU sync barriers).",
        pub inference_ms: f64 => "Median forward/inference stage latency in milliseconds (on unsynchronized GPU paths, queued device work may surface in `postprocess_ms` readback).",
        pub postprocess_ms: f64 => "Median postprocess stage latency (including GPU readback and optional edge refinement) in milliseconds.",
        #[serde(default)]
        pub mean_detections: f64 => "Mean detections emitted per profiled image.",
        #[serde(default, skip_serializing_if = "Option::is_none")]
        pub meets_budget: Option<bool> => "Whether `median_ms <= budget_ms`, or `null` when no latency budget was specified.",
    }
    /// Request body of `POST /api/models/{id}/profile` (also shared with MCP and browser WASM profiling).
    [Default]
    InferenceProfileRequest {
        #[serde(default, skip_serializing_if = "Option::is_none")]
        pub budget_ms: Option<f64> => "Target per-image latency budget in milliseconds (`null` measures all presets and recommends the checkpoint default).",
        #[serde(default, skip_serializing_if = "Option::is_none")]
        pub override_preset: Option<InferencePreset> => "Optional explicit preset override (`selected` honors this while still reporting `recommended`).",
        #[serde(default, skip_serializing_if = "Option::is_none")]
        pub task: Option<InferenceTask> => "Optional task defaults to profile (`predict` or `val`; `null` profiles `predict`).",
        #[serde(default, skip_serializing_if = "Option::is_none")]
        pub imgsz: Option<u32> => "Optional input size override (multiple of 32 in `32..=8192`; `null` uses the model's training size).",
        #[serde(default, skip_serializing_if = "Option::is_none")]
        pub rect: Option<bool> => "Optional rectangular letterbox override (`null` uses task default).",
        #[serde(default, skip_serializing_if = "Option::is_none")]
        pub conf: Option<f32> => "Optional confidence threshold override (`null` uses task default).",
        #[serde(default, skip_serializing_if = "Option::is_none")]
        pub max_det: Option<u32> => "Optional maximum detections override (`null` uses `300`).",
        #[serde(default, skip_serializing_if = "Option::is_none")]
        pub warmup: Option<u32> => "Optional warmup passes per distinct preset (`null` uses device default).",
        #[serde(default, skip_serializing_if = "Option::is_none")]
        pub repeats: Option<u32> => "Optional timed repeats per preset (`null` uses device default).",
        #[serde(default, skip_serializing_if = "Option::is_none")]
        pub dataset_id: Option<String> => "Optional dataset id supplying a real probe image (`image_id` required when set).",
        #[serde(default, skip_serializing_if = "Option::is_none")]
        pub image_id: Option<String> => "Optional image id within `dataset_id` used as the profiling probe.",
    }
    /// Result of profiling `fast`, `balanced`, and `accurate` presets on a concrete model and device.
    InferenceProfileReport {
        #[serde(default, skip_serializing_if = "Option::is_none")]
        pub model_id: Option<String> => "Model identifier when invoked through a store/API (`null` for standalone local/CLI profiling).",
        pub arch: String => "Model architecture name (e.g. `folo-n`, `folo2-s`).",
        pub device: String => "Device that ran the profile (e.g. `gpu:0`, `cpu`, `webgpu`, `local:RTX 4080 SUPER`).",
        pub precision: String => "Active numeric precision (`f32`, `f16`, `int8`).",
        #[serde(default)]
        pub task: InferenceTask => "Task whose defaults were profiled (`predict` or `val`).",
        pub probe_size: ImageSize => "Probe image dimensions in pixels.",
        pub probe_source: String => "Probe image origin (`image` when user-supplied, `synthetic` when deterministic synthetic).",
        pub warmup: u32 => "Warmup passes executed per distinct preset before timing.",
        pub repeats: u32 => "Timed passes executed per preset (interleaved across presets).",
        #[serde(default, skip_serializing_if = "Option::is_none")]
        pub budget_ms: Option<f64> => "Requested per-image latency budget in milliseconds, if any.",
        pub presets: Vec<PresetProfileEntry> => "Measurements for `fast`, `balanced`, and `accurate` in preset order.",
        pub recommended: InferencePreset => "Preset recommended by the profiler for this device, checkpoint, and latency budget.",
        pub selected: InferencePreset => "Active preset after applying any explicit override (`override_preset.unwrap_or(recommended)`).",
        #[serde(default)]
        pub overridden: bool => "True when an explicit preset override was supplied.",
        #[serde(default, skip_serializing_if = "Option::is_none")]
        pub meets_budget: Option<bool> => "Whether `recommended` satisfies `budget_ms`, or `null` when no budget was supplied.",
        pub reason: String => "Concise explanation of the recommendation and any budget or compatibility caveats.",
    }
}
