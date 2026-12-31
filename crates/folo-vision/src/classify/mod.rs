//! Image classification: one class for a whole image.
//!
//! [`FoloClassifier`] is the backbone of any FOLO detector (`folo-n..x`, `folo2-n..x`) with a pooled linear head, so
//! detection weights start it off ([`FoloClassifier::transfer_from`]). This module has the rest of the task: a
//! label-smoothed cross-entropy ([`classification_loss`]), the metrics ([`ClassifyEvaluator`]: top-1, top-5, per class,
//! confusion matrix) and training ([`ClassifyTrainer`]). ONNX export is [`FoloClassifier::to_onnx`]. The datasets are
//! in `folo_data::dataset::classify`.
//!
//! ```no_run
//! use folo_vision::classify::FoloClassifier;
//!
//! # fn main() -> Result<(), Box<dyn std::error::Error>> {
//! let model = FoloClassifier::open("flowers.folo")?;
//! let image = folo_data::read_image("rose.jpg".as_ref())?;
//! let result = model.predict(&image)?;
//! println!("{} ({:.1}%)", result.top1_name(), 100.0 * result.top1_prob());
//! # Ok(())
//! # }
//! ```

mod eval;
mod loss;
mod model;
mod result;
mod train;

#[cfg(test)]
mod tests;

pub use crate::tasks::fit::FitConfig;
pub use eval::{ClassifyClassReport, ClassifyEvaluator, ClassifyReport};
pub use loss::classification_loss;
pub use model::{ClassifierBackbone, ClassifyHead, ClassifyHeadConfig, FoloClassifier};
pub use result::ClassificationResult;
pub use train::{ClassifyEpochReport, ClassifyTrainConfig, ClassifyTrainer, evaluate_classifier};
