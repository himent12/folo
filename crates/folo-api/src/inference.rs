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

api_enums! {
    /// How `POST /api/predict` returns the masks of a segmentation model.
    [Default] MaskFormat (ALL, parse) {
        #[default] Rle = "rle" => "Run lengths, exact to the pixel ([`Mask::counts`]).",
        Polygons = "polygons" => "Outlines ([`Mask::polygons`]).",
    }
}

/// A class of a model in the `classes` of `POST /api/predict`: its id or its name.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(untagged)]
pub enum ClassRef {
    /// Class id.
    Id(u32),
    /// Class name, in any letter case.
    Name(String),
}

api_structs! {
    /// JSON body of `POST /api/predict` for an image already in a dataset. (Uploads use `multipart/form-data`
    /// with the same field names plus an `image` file part.)
    PredictRequest {
        pub model_id: String => "Model to run.", pub dataset_id: String => "Dataset holding the image.", pub image_id: String => "Image id within the dataset.",
        @def("default_conf") pub conf: f32 => "Confidence threshold.", @def("default_iou") pub iou: f32 => "NMS IoU threshold.",
        @def("default_max_det") pub max_det: u32 => "Maximum detections.",
    }
    /// Response of `POST /api/predict`. `masks`, `keypoints` and `obb` hold one entry per entry of `boxes`, in the same
    /// order. Each of them, and `task` and `probs`, is there only for models of its task.
    [Default] PredictResponse {
        pub model_id: String => "Model that ran.", pub image: ImageSize => "Input image size.",
        pub boxes: Vec<ScoredBox> => "Detections, highest score first.", pub timing: Timing => "Timings.",
        pub device: String => "Device it ran on, e.g. `gpu:0`.",
        @flag pub cold: bool => "The model's first prediction since it was loaded: `timing` includes its warm-up (GPU kernels compiled, buffers allocated), so it is not what the next call takes. Left out when false (older servers never send it).",
        @opt pub effective: Option<Box<crate::EffectiveInference>> => "Effective inference settings resolved from `preset`, checkpoint capabilities, task defaults, and explicit overrides. Left out by older servers, and for a model with a `task`.",
        @opt pub task: Option<String> => "The task of a model that is not a plain object detector: `segment`, `pose`, `obb` or `classify`. Left out for detectors.",
        @vec pub masks: Vec<Mask> => "Segmentation: the pixels of each object.",
        @vec pub keypoints: Vec<Vec<[f32; 3]>> => "Pose: the keypoints of each object as `[x, y, confidence]`, in pixels of the image. The confidence is 1 for models that do not predict it.",
        @vec pub obb: Vec<OrientedBox> => "Oriented boxes: the turned box of each object. Its entry in `boxes` is the upright rectangle around it, cut at the edges of the image.",
        @vec pub probs: Vec<ClassScore> => "Classification: the `top_k` most likely classes of the image, best first. `boxes` is empty.",
    }
    /// The pixels of an object, as run lengths (`size` and `counts`) or as outlines (`polygons`).
    [Default] Mask {
        pub area: f64 => "Area in pixels of the image.",
        @opt pub size: Option<[u32; 2]> => "`[height, width]` of the grid that `counts` describes: the size of the image, or less for an image larger than `mask_size`.",
        @opt pub counts: Option<Vec<u32>> => "COCO's uncompressed run lengths: the grid column by column, as alternating counts of cells outside and inside the object, outside first.",
        @opt pub polygons: Option<Vec<Vec<f32>>> => "Outlines in pixels of the image, largest first, each as `[x0, y0, x1, y1, …]`. A hole is an outline of its own: filling all with the even-odd rule gives the mask.",
    }
    /// A box that is turned with its object.
    [Copy, Default] OrientedBox {
        pub cx: f32 => "Centre x in pixels.", pub cy: f32 => "Centre y in pixels.",
        pub w: f32 => "Side along the angle, in pixels.", pub h: f32 => "The other side, in pixels.",
        pub angle: f32 => "Turn from the x axis in radians, clockwise in the image, in `[0, π/2)`.",
        pub corners: [[f32; 2]; 4] => "`[x, y]` of the four corners, in order around the box. They can lie outside the image.",
    }
    /// A class and its probability.
    [Default] ClassScore {
        pub class: u32 => "Class id.", pub name: String => "Class name.",
        pub score: f32 => "Probability in `0..=1`. Those of all the model's classes add up to 1.",
    }
    /// Image dimensions.
    [Copy, Eq, Default] ImageSize { pub width: u32 => "Width in pixels.", pub height: u32 => "Height in pixels." }
    /// Inference timings in milliseconds.
    [Copy, Default] Timing {
        #[serde(serialize_with = "json::serialize_ms")] pub preprocess_ms: f64 => "Decode + letterbox.",
        #[serde(serialize_with = "json::serialize_ms")] pub inference_ms: f64 => "Forward pass.",
        #[serde(serialize_with = "json::serialize_ms")] pub postprocess_ms: f64 => "Decode + NMS + rescale.",
        #[serde(serialize_with = "json::serialize_ms")] pub total_ms: f64 => "Sum of the above.",
    }
}
