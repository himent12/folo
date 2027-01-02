//! Semantic segmentation: the class of every pixel of an image.
//!
//! [`FoloSemSegModel`] keeps the backbone and neck of any FOLO detector and replaces the head by a [`SemSegDecoder`],
//! which adds up all levels of the feature pyramid and scores each pixel for each class.
//!
//! - Data: [`folo_data::dataset::semseg`] reads images with one PNG of class IDs each and draws synthetic ones.
//! - Training: [`SemSegTrainer`] with [`semseg_loss`], cross-entropy and soft Dice at the size of the masks.
//! - Prediction: [`FoloSemSegModel::predict`] returns a [`ClassMask`] as large as the image.
//! - Evaluation: [`SemSegEvaluator`] measures mean IoU, IoU per class and pixel accuracy.
//! - Files: `.folo` with `folo.task = "semseg"`, and ONNX with [`FoloSemSegModel::to_onnx`].
//!
//! ```
//! use folo_core::rng::Rng;
//! use folo_data::dataset::semseg::{SemSegDataset, SyntheticSemSeg};
//! use folo_data::{Image, Split, synthetic::SyntheticConfig};
//! use folo_vision::ModelConfig;
//! use folo_vision::semseg::{FoloSemSegModel, SemSegLossConfig, SemSegTrainer, TaskTrainConfig};
//!
//! let data = SyntheticSemSeg::new(SyntheticConfig { images: 4, imgsz: 64, ..Default::default() }, Split::Train)?;
//! let model = FoloSemSegModel::new(&ModelConfig::new("n", data.class_names().len())?, &mut Rng::seed(0))?;
//! let cfg = TaskTrainConfig { epochs: 1, batch: 2, nbs: 2, imgsz: 64, ..Default::default() };
//! let mut trainer = SemSegTrainer::new(model, SemSegLossConfig::default(), cfg, data.len())?;
//! trainer.fit(&data, None, |epoch, _, _| {
//!     println!("epoch {}: loss {:.3}", epoch.epoch, epoch.loss.total());
//!     Ok(true)
//! })?;
//! let model = trainer.into_model()?;
//! let masks = model.predict(&[Image::new(80, 60, [90; 3])], 64)?;
//! assert_eq!((masks[0].width(), masks[0].height()), (80, 60));
//! # Ok::<(), Box<dyn std::error::Error>>(())
//! ```

mod eval;
mod loss;
mod model;
mod post;
#[cfg(test)]
mod tests;
mod train;

use folo_data::Image;
use folo_data::dataset::semseg::SemSegDataset;

use crate::error::{Error, Result};
use crate::predict::InputSize;
use crate::task_head::{check_dataset_classes, predict_batch, read_batches};

pub use crate::task_head::TaskTrainConfig;
pub use eval::{ClassIou, SemSegEvaluator, SemSegReport};
pub use folo_data::dataset::semseg::{ClassMask, IGNORE_INDEX};
pub use loss::{SemSegLossConfig, SemSegLossItems, semseg_loss};
pub use model::{FoloSemSegModel, SemSegDecoder, TASK, upsample_bilinear2x};
pub use post::class_masks;
pub use train::{SemSegEpoch, SemSegTrainer};

impl FoloSemSegModel {
    /// The class of every pixel of `images`, at their own sizes. The network sees them letterboxed to `size`: a number
    /// for the square, or an [`InputSize`]. The model must be in evaluation mode.
    pub fn predict(&self, images: &[Image], size: impl Into<InputSize>) -> Result<Vec<ClassMask>> {
        predict_batch(images, size.into(), &self.detector, |input, letterboxes| {
            class_masks(&self.forward(&input)?, &letterboxes)
        })
    }

    /// Measures the model on a dataset with its classes, at the size of each image. The model must be in evaluation
    /// mode. Images that cannot be read are left out and listed in the report.
    pub fn validate(&self, data: &dyn SemSegDataset, imgsz: u32, batch: usize) -> Result<SemSegReport> {
        self.check_dataset(data)?;
        let mut eval = SemSegEvaluator::new(self.num_classes(), self.ignore_index())?;
        let unreadable = read_batches(
            data.len(),
            |i| data.get(i),
            batch,
            |samples| {
                let (images, truths): (Vec<_>, Vec<_>) =
                    samples.into_iter().map(|s| (s.image, s.mask)).unzip();
                let found = self.predict(&images, imgsz)?;
                found.iter().zip(&truths).try_for_each(|(found, truth)| eval.add_image(found, truth))
            },
        )?;
        Ok(SemSegReport { unreadable, ..eval.compute() })
    }

    /// Checks that a dataset has images and the classes and ignore index of this model.
    fn check_dataset(&self, data: &dyn SemSegDataset) -> Result<()> {
        check_dataset_classes(data.is_empty(), data.class_names().len(), self.num_classes())?;
        let (have, want) = (data.ignore_index(), self.ignore_index());
        if have != want {
            return Err(Error::Dataset(format!("the dataset ignores the value {have}, the model {want}")));
        }
        Ok(())
    }
}
