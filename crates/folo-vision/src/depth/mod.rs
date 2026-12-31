//! Monocular depth estimation: how far away each pixel of a single image is.
//!
//! [`FoloDepthModel`] takes the backbone and the neck of any FOLO detector and adds a [`DepthDecoder`], a light version
//! of the decoder of DPT. It predicts one depth per 4x4 input pixels, always inside its [`DepthRange`].
//!
//! - Data: [`folo_data::dataset::depth`] reads images with 16-bit or 8-bit depth PNGs and renders synthetic rooms.
//! - Training: [`DepthTrainer`] with [`depth_loss`], a scale-invariant log loss and gradient matching.
//! - Prediction: [`FoloDepthModel::predict`] returns a depth map per image, at its size. [`colorize`] paints it.
//! - Evaluation: [`DepthEvaluator`] measures AbsRel, SqRel, RMSE, log errors and the δ accuracies.
//! - Files: `.folo` with `folo.task = "depth"`, and ONNX with [`FoloDepthModel::to_onnx`].
//!
//! ```
//! use folo_core::rng::Rng;
//! use folo_data::dataset::depth::{DepthDataset, SyntheticDepth, SyntheticDepthConfig};
//! use folo_data::{Image, Split};
//! use folo_vision::ModelConfig;
//! use folo_vision::depth::{
//!     Colormap, DepthLossConfig, DepthRange, DepthTrainConfig, DepthTrainer, FoloDepthModel, colorize,
//! };
//!
//! let rooms = SyntheticDepthConfig { images: 5, width: 64, height: 48, ..Default::default() };
//! let train = SyntheticDepth::new(rooms.clone(), Split::Train)?;
//! let val = SyntheticDepth::new(rooms, Split::Val)?;
//! let range = DepthRange { min_depth: 0.5, max_depth: 12.0 };
//! let model = FoloDepthModel::new(&ModelConfig::new("n", 1)?, range, &mut Rng::seed(0))?;
//! let cfg = DepthTrainConfig { epochs: 1, batch: 2, nbs: 2, imgsz: 64, ..Default::default() };
//! let mut trainer = DepthTrainer::new(model, DepthLossConfig::default(), cfg, train.len())?;
//! trainer.fit(&train, Some(&val), |epoch, _, report| {
//!     let metrics = report.expect("a validation split").metrics;
//!     println!("epoch {}: loss {:.3}, AbsRel {:.3}", epoch.epoch, epoch.items.total(), metrics.abs_rel);
//!     Ok(true)
//! })?;
//! let model = trainer.into_model()?;
//! let depth = model.predict(&[Image::new(80, 60, [90; 3])], 64)?.remove(0);
//! assert_eq!((depth.width, depth.height), (80, 60));
//! let picture = colorize(&depth, Colormap::Turbo, None);
//! assert_eq!(picture.width, 80);
//! # Ok::<(), Box<dyn std::error::Error>>(())
//! ```

mod colormap;
mod eval;
mod io;
mod loss;
mod model;
#[cfg(test)]
mod tests;
mod train;

use folo_core::no_grad;
use folo_data::Image;
use folo_data::dataset::depth::{DepthDataset, DepthMap};
use folo_data::dataset::task::Unreadable;
use rayon::prelude::*;

use crate::error::{Error, Result};
use crate::task_head::{host_f32, network_input};

pub use colormap::{Colormap, colorize};
use eval::unletterbox;
pub use eval::{DepthEvalConfig, DepthEvaluator, DepthMetrics, DepthReport};
pub use io::TASK;
pub use loss::{DepthLoss, DepthLossConfig, DepthLossItems, depth_loss};
pub use model::{DEPTH_STRIDE, DepthDecoder, DepthRange, FoloDepthModel, FusionStage};
pub use train::{DepthEpoch, DepthTrainConfig, DepthTrainer};

/// The error of a split where no depth can be used, for example because of a wrong `depth_scale`.
fn no_depth(split: &str, range: DepthRange) -> Error {
    let DepthRange { min_depth, max_depth } = range;
    Error::Dataset(format!("no {split} image has a measured depth between {min_depth} and {max_depth}"))
}

impl FoloDepthModel {
    /// The depth of every pixel of `images`, letterboxed to `imgsz` for the network. The model must be in evaluation
    /// mode.
    pub fn predict(&self, images: &[Image], imgsz: u32) -> Result<Vec<DepthMap>> {
        self.predict_at(images, &images.iter().map(|i| [i.width, i.height]).collect::<Vec<_>>(), imgsz)
    }

    /// [`FoloDepthModel::predict`] with depth maps of the given `[width, height]`.
    fn predict_at(&self, images: &[Image], sizes: &[[u32; 2]], imgsz: u32) -> Result<Vec<DepthMap>> {
        if images.is_empty() {
            return Ok(Vec::new());
        }
        let _g = no_grad();
        let (input, letterboxes) = network_input(images, imgsz, self.detector())?;
        let out = self.forward(&input)?;
        let [rows, cols] = [2, 3].map(|i| out.dims()[i]);
        let depths = host_f32(&out)?;
        let maps = depths.chunks_exact(rows * cols).zip(&letterboxes).zip(sizes);
        Ok(maps.map(|((d, lb), &size)| unletterbox(d, [cols, rows], lb, size)).collect())
    }

    /// Measures the model on a dataset, at the resolution of its depth maps. The model must be in evaluation mode.
    /// Images that cannot be read are left out and listed in the report, but it fails when that is all of them, or when
    /// none of the images has a measured depth in the range.
    pub fn validate(
        &self,
        data: &dyn DepthDataset,
        imgsz: u32,
        batch: usize,
        cfg: &DepthEvalConfig,
    ) -> Result<DepthReport> {
        if data.is_empty() {
            return Err(Error::Dataset("the dataset has no images".into()));
        }
        let mut eval = DepthEvaluator::new(*cfg)?;
        let batch = batch.max(1);
        let mut unreadable = Vec::new();
        for start in (0..data.len()).step_by(batch) {
            let range = start..(start + batch).min(data.len());
            let samples: Vec<_> = range.into_par_iter().map(|i| (i, data.get(i))).collect();
            let (mut images, mut truths) = (Vec::with_capacity(batch), Vec::with_capacity(batch));
            for (index, sample) in samples {
                match sample {
                    Ok(s) => {
                        images.push(s.image);
                        truths.push(s.depth);
                    }
                    Err(e) if unreadable.len() + 1 == data.len() => return Err(e.into()),
                    Err(e) => unreadable.push(Unreadable { index, reason: e.to_string() }),
                }
            }
            let sizes: Vec<_> = truths.iter().map(|t| [t.width, t.height]).collect();
            for (pred, truth) in self.predict_at(&images, &sizes, imgsz)?.iter().zip(&truths) {
                eval.add_image(pred, truth)?;
            }
        }
        let report = eval.compute();
        if report.images == 0 {
            return Err(no_depth("validation", cfg.range));
        }
        Ok(DepthReport { unreadable, ..report })
    }
}
