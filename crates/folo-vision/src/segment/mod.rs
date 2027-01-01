//! Instance segmentation: a FOLO detector that also outlines each object (YOLO-seg's design).
//!
//! [`FoloSegmentModel`] adds two branches to any FOLO detector: [`ProtoNet`] draws 32 mask prototypes for the whole
//! image, and an [`AnchorBranch`] predicts 32 coefficients per anchor. The sigmoid of their product is the object's
//! mask, cut to its box.
//!
//! - Data: [`folo_data::dataset::seg`] reads YOLO polygon labels and draws synthetic ones.
//! - Training: [`TaskTrainer`] adds [`mask_loss`] on the anchors the detection loss assigned.
//! - Prediction: [`FoloSegmentModel::predict`] returns a [`SegDetection`] per object.
//! - Evaluation: [`SegEvaluator`] measures box and mask mAP.
//! - Files: `.folo` with `folo.task = "segment"`, and ONNX with [`FoloSegmentModel::to_onnx`].
//!
//! ```
//! use folo_core::rng::Rng;
//! use folo_data::{Image, Split, synthetic::SyntheticConfig};
//! use folo_data::dataset::{seg::SyntheticSegDataset, task::TaskDataset};
//! use folo_vision::ModelConfig;
//! use folo_vision::segment::{FoloSegmentModel, SegLossConfig, SegPredictConfig, TaskTrainConfig, TaskTrainer};
//!
//! let data = SyntheticSegDataset::new(SyntheticConfig { images: 4, imgsz: 64, ..Default::default() }, Split::Train)?;
//! let model = FoloSegmentModel::new(&ModelConfig::new("n", data.class_names().len())?, &mut Rng::seed(0))?;
//! let cfg = TaskTrainConfig { epochs: 1, batch: 2, nbs: 2, imgsz: 64, ..Default::default() };
//! let mut trainer = TaskTrainer::new(model, SegLossConfig::default(), cfg, data.len())?;
//! trainer.fit(&data, None, |epoch, _, _| {
//!     println!("epoch {}: loss {:.3}", epoch.epoch, epoch.items.total());
//!     Ok(true)
//! })?;
//! let model = trainer.into_model()?;
//! let found = model.predict(&[Image::new(80, 60, [90; 3])], 64, &SegPredictConfig::default())?;
//! assert_eq!(found.len(), 1);
//! # Ok::<(), Box<dyn std::error::Error>>(())
//! ```

mod eval;
mod loss;
mod model;
mod outline;
mod post;
#[cfg(test)]
pub(crate) mod tests;

use folo_core::{Tensor, no_grad};
use folo_data::Image;
use folo_data::dataset::seg::{BitMask, SegLabel};
use folo_data::dataset::task::{TaskDataset, TaskLabel};
use serde::{Deserialize, Serialize};

use crate::boxes::Xyxy;
use crate::error::Result;
use crate::loss::LossConfig;
use crate::model::Detector;
use crate::nms::NmsConfig;
use crate::predict::InputSize;
use crate::task_head::{
    batch_size, check_dataset, detection_loss_with_positives, for_each_batch, image_targets, join_loss,
    network_input, pixel_box,
};

pub use crate::task_head::{
    AnchorBranch, AnchorLevel, ApReport, ClassAp, EpochLoss, TaskLoss, TaskLossItems, TaskModel,
    TaskTrainConfig, TaskTrainer,
};
pub use eval::{SegEvaluator, SegReport, SegTruth};
pub use loss::{MaskLossConfig, MaskLossItems, MaskTarget, mask_loss};
pub use model::{FoloSegmentModel, NUM_PROTOS, ProtoNet, SegOutput, TASK};
pub use outline::mask_polygons;
use post::postprocess_each;
pub use post::{SegDetection, SegPredictConfig, postprocess};

/// Loss settings of a segmentation model.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct SegLossConfig {
    /// The detection loss. `reg_max` is taken from the model.
    pub detect: LossConfig,
    /// Gain of the loss of a v2 detector's IoU head. Detectors without one do not use it.
    pub iou_loss_gain: f32,
    /// The mask loss.
    pub mask: MaskLossConfig,
}

impl Default for SegLossConfig {
    fn default() -> Self {
        SegLossConfig { detect: LossConfig::default(), iou_loss_gain: 1.0, mask: MaskLossConfig::default() }
    }
}

impl FoloSegmentModel {
    /// Finds and outlines objects in `images`, letterboxed to `size`: a number for the square, or an [`InputSize`]. The
    /// model must be in evaluation mode.
    pub fn predict(
        &self,
        images: &[Image],
        size: impl Into<InputSize>,
        cfg: &SegPredictConfig,
    ) -> Result<Vec<Vec<SegDetection>>> {
        if images.is_empty() {
            return Ok(Vec::new());
        }
        let _g = no_grad();
        let (input, letterboxes) = network_input(images, size.into(), &self.detector)?;
        postprocess(&self.forward(&input)?, &letterboxes, cfg)
    }
}

impl TaskModel for FoloSegmentModel {
    type Label = SegLabel;
    type LossConfig = SegLossConfig;
    type Report = SegReport;

    fn detector(&self) -> &Detector {
        &self.detector
    }

    fn detector_mut(&mut self) -> &mut Detector {
        &mut self.detector
    }

    fn check_layout(&self, (): &()) -> Result<()> {
        Ok(())
    }

    fn same_shape(&self) -> Result<Self> {
        FoloSegmentModel::same_shape(self)
    }

    fn loss(&self, images: &Tensor, labels: &[Vec<SegLabel>], cfg: &SegLossConfig) -> Result<TaskLoss> {
        let [b, h, w] = batch_size(images, labels)?;
        let out = self.forward(images)?;
        let targets: Vec<_> =
            labels.iter().map(|l| image_targets(l.iter().map(TaskLabel::bbox), w as f32, h as f32)).collect();
        let detect = detection_loss_with_positives(&out.detect, targets, &cfg.detect, cfg.iou_loss_gain)?;
        let named = |i: MaskLossItems| [("mask_bce", i.bce), ("mask_dice", i.dice)];
        let Some(positives) = &detect.positives else {
            return join_loss(detect, None, named(MaskLossItems { bce: f32::NAN, dice: f32::NAN }), b);
        };
        let [ph, pw] = [2, 3].map(|i| out.protos.dims()[i]);
        let object = |l: &SegLabel| (pixel_box(&l.bbox(), pw as f32, ph as f32), l.mask(pw, ph));
        let objects: Vec<Vec<(Xyxy, BitMask)>> =
            labels.iter().map(|l| l.iter().map(object).collect()).collect();
        let target = |(&image, &object): (&u32, &u32)| {
            let (crop, mask) = &objects[image as usize][object as usize];
            MaskTarget { image: image as usize, crop: *crop, mask }
        };
        let targets: Vec<_> = positives.image.iter().zip(&positives.object).map(target).collect();
        let (mask, items) = mask_loss(&positives.gather(&out.coef_raw)?, &out.protos, &targets, &cfg.mask)?;
        join_loss(detect, Some((mask, items.total())), named(items), b)
    }

    fn validate(&self, data: &dyn TaskDataset<SegLabel>, imgsz: u32, batch: usize) -> Result<SegReport> {
        check_dataset(self, data)?;
        let mut eval = SegEvaluator::new(self.detector.num_classes());
        let cfg = SegPredictConfig { nms: NmsConfig::val(), ..Default::default() };
        let _g = no_grad();
        let unreadable = for_each_batch(data, batch, |images, labels| {
            let (input, letterboxes) = network_input(images, imgsz.into(), &self.detector)?;
            postprocess_each(&self.forward(&input)?, &letterboxes, &cfg, |i, found| {
                let truth = |l| SegTruth::from_label(l, images[i].width, images[i].height);
                eval.add_image(&found, &labels[i].iter().map(truth).collect::<Vec<_>>());
            })
        })?;
        Ok(SegReport { unreadable, ..eval.compute() })
    }
}
