//! Pose estimation: a FOLO detector that also places keypoints on each object (YOLO-pose's design).
//!
//! [`FoloPoseModel`] adds an [`AnchorBranch`] to any FOLO detector. It predicts, for each anchor, the position and the
//! visibility of every keypoint of a [`KeypointLayout`].
//!
//! - Data: [`folo_data::dataset::pose`] reads YOLO keypoint labels and draws synthetic stick figures.
//! - Training: [`TaskTrainer`] adds [`keypoint_loss`] on the anchors the detection loss assigned.
//! - Prediction: [`FoloPoseModel::predict`] returns a [`PoseDetection`] per object.
//! - Evaluation: [`PoseEvaluator`] measures box mAP and COCO's OKS mAP.
//! - Files: `.folo` with `folo.task = "pose"`, and ONNX with [`FoloPoseModel::to_onnx`].
//!
//! ```
//! use folo_core::rng::Rng;
//! use folo_data::{Image, Split};
//! use folo_data::dataset::pose::{StickConfig, SyntheticPoseDataset, stick_layout};
//! use folo_data::dataset::task::TaskDataset;
//! use folo_vision::ModelConfig;
//! use folo_vision::pose::{FoloPoseModel, PoseLossConfig, TaskTrainConfig, TaskTrainer};
//!
//! let data = SyntheticPoseDataset::new(StickConfig { images: 4, imgsz: 64, ..Default::default() }, Split::Train)?;
//! let model = FoloPoseModel::new(&ModelConfig::new("n", 1)?, stick_layout(), &mut Rng::seed(0))?;
//! let cfg = TaskTrainConfig { epochs: 1, batch: 2, nbs: 2, imgsz: 64, ..Default::default() };
//! let mut trainer = TaskTrainer::new(model, PoseLossConfig::default(), cfg, data.len())?;
//! trainer.fit(&data, None, |epoch, _, _| {
//!     println!("epoch {}: loss {:.3}", epoch.epoch, epoch.items.total());
//!     Ok(true)
//! })?;
//! let model = trainer.into_model()?;
//! let found = model.predict(&[Image::new(80, 60, [90; 3])], 64, &Default::default())?;
//! assert_eq!(found.len(), 1);
//! # Ok::<(), Box<dyn std::error::Error>>(())
//! ```

mod eval;
mod loss;
mod model;
#[cfg(test)]
mod tests;

use folo_core::{Tensor, no_grad};
use folo_data::dataset::pose::{KeypointLabel, KeypointLayout, PoseLabel};
use folo_data::dataset::task::{TaskDataset, TaskLabel};
use folo_data::{Image, Letterbox};
use serde::{Deserialize, Serialize};

use crate::error::Result;
use crate::loss::LossConfig;
use crate::model::Detector;
use crate::nms::{Detection, NmsConfig};
use crate::predict::InputSize;
use crate::task_head::{
    batch_size, check_dataset, detection_loss_with_positives, for_each_batch, gather_anchors, host_f32,
    image_targets, join_loss, network_input, pixel_box, select, to_image,
};

pub use crate::task_head::{
    AnchorBranch, AnchorLevel, ApReport, ClassAp, EpochLoss, TaskLoss, TaskLossItems, TaskModel,
    TaskTrainConfig, TaskTrainer,
};
pub use eval::{COCO_SIGMAS, PoseEvaluator, PoseReport, PoseTruth, default_sigmas, oks};
pub use loss::{KeypointLossConfig, KeypointLossItems, KeypointTarget, keypoint_loss};
pub use model::{FoloPoseModel, PoseOutput, TASK, decode_point};

/// Loss settings of a pose model.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct PoseLossConfig {
    /// The detection loss. `reg_max` is taken from the model.
    pub detect: LossConfig,
    /// Gain of the loss of a v2 detector's IoU head. Detectors without one do not use it.
    pub iou_loss_gain: f32,
    /// The keypoint loss.
    pub keypoints: KeypointLossConfig,
    /// One sigma per keypoint. `None` uses [`default_sigmas`]. Validation always uses those, so that its scores can be
    /// compared; [`FoloPoseModel::validate_with`] takes others.
    pub sigmas: Option<Vec<f32>>,
}

impl Default for PoseLossConfig {
    fn default() -> Self {
        PoseLossConfig {
            detect: LossConfig::default(),
            iou_loss_gain: 1.0,
            keypoints: KeypointLossConfig::default(),
            sigmas: None,
        }
    }
}

/// A predicted keypoint in pixels of the original image.
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct Keypoint {
    /// Horizontal position.
    pub x: f32,
    /// Vertical position.
    pub y: f32,
    /// Probability that the keypoint is there, visible or hidden. 1 for layouts without visibility.
    pub score: f32,
}

/// A detected object with its keypoints, in pixels of the original image.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct PoseDetection {
    /// Box, score and class.
    #[serde(flatten)]
    pub detection: Detection,
    /// The keypoints in the order of the layout, moved into the image where they fall outside.
    pub keypoints: Vec<Keypoint>,
}

/// The objects in each image of a batch, best first. `letterboxes` tells how each image was fitted into the input.
pub fn postprocess(
    out: &PoseOutput,
    layout: &KeypointLayout,
    letterboxes: &[Letterbox],
    nms: &NmsConfig,
) -> Result<Vec<Vec<PoseDetection>>> {
    let _g = no_grad();
    let (batch, anchors) = (out.detect.head.batch(), &out.detect.head.anchors);
    let [k, d] = layout.kpt_shape;
    config_error_if!(letterboxes.len() != batch, "{} letterboxes for {batch} images", letterboxes.len());
    config_error_if!(
        out.kpt_raw.dims().get(1) != Some(&(k * d)),
        "keypoint output {} for kpt_shape [{k}, {d}]",
        out.kpt_raw.shape()
    );
    let selected = select(&out.detect, nms)?;
    let (image, anchor): (Vec<u32>, Vec<u32>) =
        selected.iter().enumerate().flat_map(|(i, s)| s.iter().map(move |s| (i as u32, s.anchor))).unzip();
    if image.is_empty() {
        return Ok(vec![Vec::new(); batch]);
    }
    let raw = host_f32(&gather_anchors(&out.kpt_raw, &image, &anchor, anchors.len())?)?;
    let mut rows = raw.chunks_exact(k * d);
    let mut of = |s: &crate::task_head::Selected, lb: &Letterbox| {
        let a = s.anchor as usize;
        let place = |v: &[f32]| {
            let [x, y] = decode_point([v[0], v[1]], anchors.point_px(a), anchors.strides[a]);
            let [x, y, ..] = lb.unmap_xyxy([x, y, x, y]);
            Keypoint { x, y, score: v.get(2).map_or(1.0, |z| 1.0 / (1.0 + (-z).exp())) }
        };
        let keypoints = rows.next().expect("one row per detection").chunks_exact(d).map(place).collect();
        PoseDetection { detection: to_image(&s.detection, lb), keypoints }
    };
    Ok(selected.iter().zip(letterboxes).map(|(s, lb)| s.iter().map(|s| of(s, lb)).collect()).collect())
}

impl FoloPoseModel {
    /// Finds objects and their keypoints in `images`, letterboxed to `size`: a number for the square, or an
    /// [`InputSize`]. The model must be in evaluation mode. Box fusion, score rules and soft NMS are not supported.
    pub fn predict(
        &self,
        images: &[Image],
        size: impl Into<InputSize>,
        nms: &NmsConfig,
    ) -> Result<Vec<Vec<PoseDetection>>> {
        if images.is_empty() {
            return Ok(Vec::new());
        }
        let _g = no_grad();
        let (input, letterboxes) = network_input(images, size.into(), &self.detector)?;
        postprocess(&self.forward(&input)?, self.layout(), &letterboxes, nms)
    }
}

impl TaskModel for FoloPoseModel {
    type Label = PoseLabel;
    type LossConfig = PoseLossConfig;
    type Report = PoseReport;

    fn detector(&self) -> &Detector {
        &self.detector
    }

    fn detector_mut(&mut self) -> &mut Detector {
        &mut self.detector
    }

    fn check_layout(&self, layout: &KeypointLayout) -> Result<()> {
        if layout.kpt_shape != self.layout().kpt_shape {
            return Err(crate::Error::Dataset(format!(
                "the dataset has kpt_shape {:?}, the model {:?}",
                layout.kpt_shape,
                self.layout().kpt_shape
            )));
        }
        Ok(())
    }

    fn same_shape(&self) -> Result<Self> {
        FoloPoseModel::same_shape(self)
    }

    fn loss(&self, images: &Tensor, labels: &[Vec<PoseLabel>], cfg: &PoseLossConfig) -> Result<TaskLoss> {
        let [b, h, w] = batch_size(images, labels)?;
        let (h, w) = (h as f32, w as f32);
        let out = self.forward(images)?;
        let targets: Vec<_> =
            labels.iter().map(|l| image_targets(l.iter().map(TaskLabel::bbox), w, h)).collect();
        let detect = detection_loss_with_positives(&out.detect, targets, &cfg.detect, cfg.iou_loss_gain)?;
        let named = |i: KeypointLossItems| [("keypoint", i.keypoint), ("visibility", i.visibility)];
        let Some(positives) = &detect.positives else {
            let nan = KeypointLossItems { keypoint: f32::NAN, visibility: f32::NAN };
            return join_loss(detect, None, named(nan), b);
        };
        let object = |l: &PoseLabel| {
            let place = |k: &KeypointLabel| k.is_labeled().then_some([k.x * w, k.y * h]);
            (pixel_box(&l.bbox, w, h).area(), l.keypoints.iter().map(place).collect::<Vec<_>>())
        };
        let objects: Vec<Vec<_>> = labels.iter().map(|l| l.iter().map(object).collect()).collect();
        let anchors = &out.detect.head.anchors;
        let targets: Vec<_> = (0..positives.len())
            .map(|i| {
                let a = positives.anchor[i] as usize;
                let (area, keypoints) = &objects[positives.image[i] as usize][positives.object[i] as usize];
                KeypointTarget {
                    anchor: anchors.point_px(a),
                    stride: anchors.strides[a],
                    area: *area,
                    keypoints,
                }
            })
            .collect();
        let sigmas = cfg.sigmas.clone().unwrap_or_else(|| default_sigmas(self.layout()));
        let (loss, items) =
            keypoint_loss(&positives.gather(&out.kpt_raw)?, &targets, &sigmas, &cfg.keypoints)?;
        join_loss(detect, Some((loss, items.total())), named(items), b)
    }

    fn validate(&self, data: &dyn TaskDataset<PoseLabel>, imgsz: u32, batch: usize) -> Result<PoseReport> {
        self.validate_with(data, imgsz, batch, &default_sigmas(self.layout()))
    }
}

impl FoloPoseModel {
    /// [`TaskModel::validate`] with one sigma per keypoint in place of [`default_sigmas`].
    pub fn validate_with(
        &self,
        data: &dyn TaskDataset<PoseLabel>,
        imgsz: u32,
        batch: usize,
        sigmas: &[f32],
    ) -> Result<PoseReport> {
        check_dataset(self, data)?;
        let k = self.layout().num_keypoints();
        config_error_if!(sigmas.len() != k, "{} keypoint sigmas for {k} keypoints", sigmas.len());
        let mut eval = PoseEvaluator::new(self.detector.num_classes(), sigmas.to_vec())?;
        let unreadable = for_each_batch(data, batch, |images, labels| {
            let found = self.predict(images, imgsz, &NmsConfig::val())?;
            for ((image, labels), found) in images.iter().zip(labels).zip(found) {
                let truth = |l| PoseTruth::from_label(l, image.width, image.height);
                eval.add_image(&found, &labels.iter().map(truth).collect::<Vec<_>>());
            }
            Ok(())
        })?;
        Ok(PoseReport { unreadable, ..eval.compute() })
    }
}
