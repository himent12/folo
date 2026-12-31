//! Instance segmentation ([`Segmenter`]), pose estimation ([`PoseEstimator`]), oriented boxes ([`ObbDetector`]), image
//! classification ([`Classifier`]), semantic segmentation ([`SemSegmenter`]) and monocular depth ([`DepthEstimator`])
//! behind the JS classes `FoloSegmenter`, `FoloPoseEstimator`, `FoloObbDetector`, `FoloClassifier`, `FoloSemSeg` and
//! `FoloDepth`, and [`inspect_model_task`], which tells what a `.folo` file holds. Free of `wasm-bindgen` types, so
//! native tests run the same code.
//!
//! All load like a [`crate::detector::Detector`]: on WebGPU or the CPU, where `auto` checks WebGPU with one test pass
//! and falls back to the CPU. A call fits the RGBA pixels straight into the network's input, runs the network, awaits
//! its outputs and leaves the rest to `folo-vision`'s own post-processing on the host. The result is that of the
//! model's own `predict` on the same image, for all but classification with `rect: false`.

mod classify;
mod depth;
mod inspect;
mod obb;
mod paint;
mod pose;
mod runtime;
mod segment;
mod semseg;

use std::collections::BTreeMap;

use folo_vision::nms::NmsConfig;
use folo_vision::{Prediction, Timing};
use serde::{Deserialize, Serialize};

use crate::detector::{Backend, CamelCase, ClassRef, PlainNms, Precision};

pub use classify::{ClassScore, Classifier, ClassifyOptions, ClassifyResult};
pub use depth::{DepthEstimator, DepthOptions, DepthPaintOptions, DepthPrediction, DepthResult};
pub(crate) use inspect::{check_task, header_len};
pub use inspect::{inspect_model_task, loader_of};
pub use obb::{ObbDetector, ObbResult, OrientedBox};
pub use paint::PaintOptions;
pub use pose::{PoseBox, PoseEstimator, PoseResult};
pub use segment::{MaskFormat, MaskRle, SegmentBox, SegmentOptions, SegmentResult, Segmenter};
pub use semseg::{ClassShare, SemSegOptions, SemSegResult, SemSegmenter};

/// Options of a call that finds objects: all that [`PoseEstimator::predict`] and [`ObbDetector::predict`] take. `None`
/// stands for the default. (JS: `FoloPoseOptions`, `FoloObbOptions`; camelCase, unknown fields ignored.)
#[derive(Clone, Debug, Default, PartialEq, Deserialize)]
#[serde(default, rename_all = "camelCase")]
pub struct TaskOptions {
    /// Score threshold in `0..=1` (default 0.25), for classes that `per_class_conf` does not list.
    pub conf: Option<f32>,
    /// NMS IoU threshold in `0..=1` (default 0.7, for oriented boxes 0.45).
    pub iou: Option<f32>,
    /// Objects kept, at least 1 (default 300).
    pub max_det: Option<usize>,
    /// Score thresholds of single classes, by id.
    #[serde(deserialize_with = "CamelCase::per_class_conf")]
    pub per_class_conf: Option<BTreeMap<u32, f32>>,
    /// Keep a score equal to its threshold too (default `false`, for oriented boxes `true`).
    pub conf_inclusive: Option<bool>,
    /// Keep only these classes, by id or name (`None` keeps every class, an empty list none).
    pub classes: Option<Vec<ClassRef>>,
    /// Let boxes of different classes suppress each other (default `false`).
    pub agnostic_nms: Option<bool>,
    /// Pad the image only to the next multiple of 32 (default `true`), which is faster than to a square.
    pub rect: Option<bool>,
}

impl TaskOptions {
    /// The settings for a model with the classes `names`, where `def` gives the task's defaults.
    fn nms(&self, names: &[String], def: &NmsConfig) -> Result<NmsConfig, String> {
        PlainNms {
            conf: self.conf.unwrap_or(def.conf),
            iou: self.iou.unwrap_or(def.iou),
            max_det: self.max_det.unwrap_or(def.max_det),
            per_class_conf: self.per_class_conf.as_ref(),
            conf_inclusive: self.conf_inclusive.unwrap_or(def.conf_inclusive),
            classes: self.classes.as_deref(),
            agnostic: self.agnostic_nms.unwrap_or(def.agnostic),
        }
        .config(names)
    }

    fn rect(&self) -> bool {
        self.rect.unwrap_or(true)
    }
}

/// What a prediction returns: docs/API.md's `/api/predict` response with boxes of type `B`, plus the backend.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct TaskResult<B> {
    /// [`crate::detector::LoadOptions::model_id`].
    pub model_id: String,
    /// Size of the image.
    pub image: folo_api::ImageSize,
    /// The objects, highest score first.
    pub boxes: Vec<B>,
    /// Time taken by the stages.
    pub timing: folo_api::Timing,
    /// Device of the model.
    pub device: String,
    /// Backend of the model.
    pub backend: Backend,
}

impl<B> TaskResult<B> {
    /// Turns each detection of `found` and what belongs to it into a `B`.
    fn new<T>(
        info: &TaskInfo,
        found: Prediction,
        extras: Vec<T>,
        join: impl Fn(folo_api::ScoredBox, T) -> B,
    ) -> Self {
        let Prediction { width, height, timing, .. } = found;
        TaskResult {
            model_id: info.model_id.clone(),
            image: folo_api::ImageSize { width, height },
            boxes: found
                .scored_boxes(&info.classes)
                .into_iter()
                .zip(extras)
                .map(|(b, t)| join(b, t))
                .collect(),
            timing: Timing::to_api(timing),
            device: info.device.clone(),
            backend: info.backend,
        }
    }
}

/// A loaded task model. (JS: `FoloTaskInfo`, and with a field of their own `FoloSegmenterInfo`,
/// `FoloPoseEstimatorInfo`, `FoloSemSegInfo` and `FoloDepthInfo`.)
#[derive(Clone, Debug, PartialEq, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct TaskInfo {
    /// `folo.task` of the file: `segment`, `pose`, `obb`, `classify`, `semseg` or `depth`.
    pub task: String,
    /// The backend in use.
    pub backend: Backend,
    /// Device of the model.
    pub device: String,
    /// Name of the WebGPU adapter.
    pub adapter: Option<String>,
    /// Why `auto` did not take WebGPU.
    pub fallback: Option<String>,
    /// Precision the model runs in, `f32` or `f16`.
    pub precision: Precision,
    /// Why that is not the requested one.
    pub precision_fallback: Option<String>,
    /// Whether the CPU kernels use wasm SIMD128.
    pub simd128: bool,
    /// Threads of the CPU backend.
    pub threads: usize,
    /// Generation of the detector that the model is built on: `folo` or `folo2`.
    pub family: String,
    /// Architecture of that detector.
    pub arch: String,
    /// Longest side of the network's input.
    pub imgsz: u32,
    /// Class names by id. Empty for depth.
    pub classes: Vec<String>,
    /// [`crate::detector::LoadOptions::model_id`].
    pub model_id: String,
    /// Segmentation: number of mask prototypes.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub num_protos: Option<usize>,
    /// Pose: number of keypoints, and of values that the network predicts for each (3 with a visibility, else 2).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub kpt_shape: Option<[usize; 2]>,
    /// Semantic segmentation: the colour of each class in [`SemSegmenter::colorize`] and [`SemSegmenter::overlay`], as
    /// `#rrggbb`.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub colors: Option<Vec<String>>,
    /// Depth: the smallest and the largest depth that the model can predict.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub depth_range: Option<[f32; 2]>,
}
