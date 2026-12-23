//! Inference (docs/API.md, *Inference*): `POST /api/predict`.

use serde::{Deserialize, Serialize};

use crate::{ScoredBox, json};

defaults! {
    /// Default confidence threshold.
    pub fn default_conf() -> f32 = 0.25;
    /// Default NMS IoU threshold.
    pub fn default_iou() -> f32 = 0.7;
    /// Default maximum detections.
    pub fn default_max_det() -> u32 = 300;
}

api_structs! {
    /// JSON body of `POST /api/predict` for an image already in a dataset. (Uploads use `multipart/form-data`
    /// with the same field names plus an `image` file part.)
    PredictRequest {
        pub model_id: String => "Model to run.",
        pub dataset_id: String => "Dataset holding the image.",
        pub image_id: String => "Image id within the dataset.",
        #[serde(default = "default_conf")] pub conf: f32 => "Confidence threshold.",
        #[serde(default = "default_iou")] pub iou: f32 => "NMS IoU threshold.",
        #[serde(default = "default_max_det")] pub max_det: u32 => "Maximum detections.",
    }
    /// Response of `POST /api/predict`.
    PredictResponse {
        pub model_id: String => "Model that ran.",
        pub image: ImageSize => "Input image size.",
        pub boxes: Vec<ScoredBox> => "Detections, highest score first.",
        pub timing: Timing => "Timings.",
        pub device: String => "Device it ran on, e.g. `gpu:0`.",
        #[serde(default, skip_serializing_if = "std::ops::Not::not")] pub cold: bool =>
            "The model's first prediction since it was loaded: `timing` includes its warm-up (GPU kernels \
             compiled, buffers allocated), so it is not what the next call takes. Left out when false (older \
             servers never send it).",
        #[serde(default, skip_serializing_if = "Option::is_none")] pub effective: Option<Box<crate::EffectiveInference>> =>
            "Effective inference settings resolved from `preset`, checkpoint capabilities, task defaults, and \
             explicit overrides. Left out by older servers.",
    }
    /// Image dimensions.
    [Copy, Eq]
    ImageSize { pub width: u32 => "Width in pixels.", pub height: u32 => "Height in pixels." }
    /// Inference timings in milliseconds.
    [Copy]
    Timing {
        #[serde(serialize_with = "json::serialize_ms")] pub preprocess_ms: f64 => "Decode + letterbox.",
        #[serde(serialize_with = "json::serialize_ms")] pub inference_ms: f64 => "Forward pass.",
        #[serde(serialize_with = "json::serialize_ms")] pub postprocess_ms: f64 => "Decode + NMS + rescale.",
        #[serde(serialize_with = "json::serialize_ms")] pub total_ms: f64 => "Sum of the above.",
    }
}
