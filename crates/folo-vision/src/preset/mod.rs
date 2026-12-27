//! Centralized inference presets (`fast`, `balanced`, `accurate`), checkpoint capability analysis,
//! and automatic device/model latency-budget profiling.
//!
//! - `bindings`: strict detector options shared by the native and browser bindings.
//! - [`coco`]: canonical 80-class MS COCO label table and [`is_coco_classes`] check.
//! - [`resolve`]: [`CheckpointProfile`], [`CheckpointTier`], [`PresetOverrides`], [`ResolvedInference`],
//!   and [`resolve_inference`].
//! - [`profile`]: [`ProfileConfig`], [`profile_predictor`], [`profile_detector`], [`recommend_profile`],
//!   and [`synthetic_probe_image`].

#[doc(hidden)]
pub mod bindings;
pub mod coco;
pub mod profile;
pub mod resolve;

pub use folo_api::{
    EffectiveInference, FEATURE_INFERENCE_PRESETS, FEATURE_INFERENCE_PROFILE, InferencePreset,
    InferenceProfileReport, InferenceProfileRequest, InferenceTask, PresetProfileEntry,
};

pub use coco::{
    COCO_CLASSES, COCO_FIT_META_KEY, PUBLISHED_COCO_SHA256, file_has_coco_fit, is_coco_classes,
    is_published_coco_sha256, metadata_coco_fit, propagate_coco_fit,
};
pub use profile::{
    DEFAULT_CPU_REPEATS, DEFAULT_CPU_WARMUP, DEFAULT_GPU_REPEATS, DEFAULT_GPU_WARMUP, DEFAULT_PROBE_SIZE,
    MAX_PROFILE_REPEATS, MAX_PROFILE_WARMUP, PresetTimingSamples, ProfileConfig, ProfileMeta, percentile,
    profile_detector, profile_predictor, profile_predictor_while, recommend_profile, resolve_all_presets,
    summarize_samples, synthetic_probe_image,
};
pub use resolve::{
    CheckpointProfile, CheckpointTier, DEFAULT_MAX_DET, FAST_IOU, MultiViewMode, PREDICT_CONF,
    PresetOverrides, RANK_IOU, ResolvedInference, VAL_CONF, nms_kind_as_str, resolve_inference,
};
