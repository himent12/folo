//! Validation (docs/API.md, *Validation*): `POST /api/val`.

use serde::{Deserialize, Serialize};

use crate::{Split, ValMetrics, default_iou, json};

defaults! {
    fn default_val_split() -> Split = Split::Val;
    /// Default confidence threshold of validation.
    pub fn default_val_conf() -> f32 = 0.001;
}

api_structs! {
    /// `POST /api/val`: evaluate a model on a split of a dataset.
    ValRequest {
        pub model_id: String => "Model to evaluate.",
        pub dataset_id: String => "Dataset to evaluate on.",
        #[serde(default = "default_val_split")] pub split: Split => "Split to evaluate.",
        #[serde(default)] pub imgsz: Option<u32> => "Square input size; `null` uses the model's training size.",
        #[serde(default = "default_val_conf")] pub conf: f32 => "Confidence threshold (low, for mAP).",
        #[serde(default = "default_iou")] pub iou: f32 => "NMS IoU threshold.",
    }
    /// Response of `POST /api/val`.
    ValReport {
        pub model_id: String => "Model that was evaluated.",
        pub dataset_id: String => "Dataset it was evaluated on.",
        #[serde(default)] pub dataset_name: Option<String> =>
            "That dataset's name. Additive: missing (older servers) reads as `null`.",
        #[serde(default, skip_serializing_if = "Option::is_none")] pub dataset_revision: Option<String> =>
            "Revision digest of the exact split images and ground-truth labels evaluated (`null`/omitted if unverified or on older servers).",
        pub split: Split =>
            "Split (the requested one: `POST /api/val` never falls back, an empty split is `invalid_dataset`).",
        pub imgsz: u32 => "Input size used.",
        pub images: u64 => "Images evaluated.",
        pub val: ValMetrics => "Metrics, as in `Epoch.val`.",
        pub timing: ValTiming => "How long it took.",
        #[serde(default, skip_serializing_if = "Option::is_none")] pub effective: Option<crate::EffectiveInference> =>
            "Effective validation inference settings resolved from `preset`, checkpoint capabilities, task \
             defaults, and explicit overrides. Left out by older servers.",
    }
    /// Wall time of a validation.
    [Copy]
    ValTiming {
        pub total_s: f64 => "Whole validation, seconds.",
        #[serde(serialize_with = "json::serialize_ms")] pub per_image_ms: f64 =>
            "Mean per image (preprocess + inference + postprocess), milliseconds.",
    }
}
