//! Training and validation of a [`FoloObbModel`].

use folo_core::{Device, Tensor, no_grad};
use folo_data::dataset::obb::{ObbBatch, ObbLoader};
use folo_nn::Module;
use serde::{Deserialize, Serialize};

use super::{
    FoloObbModel, ObbEvaluator, ObbLossConfig, ObbLossItems, ObbNmsConfig, ObbReport, obb_training_loss,
};
use crate::error::Result;
use crate::task_head::BatchLoss;
use crate::tasks::fit::{FitConfig, Fitter, check_class_count, fitter_accessors};

pub_structs! {
    /// Settings of an OBB training run.
    #[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
    #[serde(default)]
    pub struct ObbTrainConfig {
        pub fit: FitConfig => "Epochs, optimizer and schedule.",
        pub loss: ObbLossConfig => "Loss weights and assigner.",
    }

    /// What one epoch of [`ObbTrainer::fit`] gave.
    #[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
    pub struct ObbEpochReport {
        pub epoch: u32 => "Epoch number, from 0.",
        pub loss: ObbLossItems => "Mean training loss terms.",
        pub val: Option<ObbReport> => "Validation metrics, when there is a validation set.",
    }
}

/// Trains an OBB model on the CPU or a GPU: the model's device when the trainer is built.
///
/// ```no_run
/// use folo_data::dataset::obb::{ObbLoader, ObbLoaderConfig, aerial_augment, open_obb};
/// use folo_vision::ModelConfig;
/// use folo_vision::obb::{FoloObbModel, ObbTrainConfig, ObbTrainer};
/// use std::sync::Arc;
///
/// # fn main() -> Result<(), Box<dyn std::error::Error>> {
/// let data = open_obb("DOTAv1/data.yaml")?;
/// let augment = Some(aerial_augment());
/// let cfg = ObbLoaderConfig { epochs: 100, augment, ..Default::default() };
/// let train = ObbLoader::new(Arc::new(data.train), cfg)?;
/// let val = ObbLoader::new(Arc::new(data.val), ObbLoaderConfig::val(16, 640))?;
///
/// let mut model = FoloObbModel::new(&ModelConfig::new("n", data.classes.len())?)?;
/// model.set_classes(data.classes)?;
/// let mut trainer = ObbTrainer::new(model, ObbTrainConfig::default(), &train)?;
/// trainer.fit(&train, Some(&val), |r| println!("{r:?}"))?;
/// trainer.into_model()?.save("dota-n-obb.folo")?;
/// # Ok(())
/// # }
/// ```
pub struct ObbTrainer {
    fitter: Fitter<FoloObbModel>,
    loss: ObbLossConfig,
    device: Device,
}

impl ObbTrainer {
    /// A trainer for batches like `loader`'s.
    pub fn new(model: FoloObbModel, cfg: ObbTrainConfig, loader: &ObbLoader) -> Result<Self> {
        cfg.loss.validate()?;
        config_error_if!(model.is_fused(), "a fused OBB model cannot be trained; load the unfused weights");
        check_class_count(model.num_classes(), loader.source().class_names().len())?;
        let device = model.device();
        let batch = loader.config().batch_size.min(loader.source().len());
        let mut fitter = Fitter::new(model, FoloObbModel::twin, cfg.fit, batch, loader.num_batches())?;
        fitter.set_imgsz(loader.config().imgsz, FoloObbModel::set_imgsz)?;
        Ok(ObbTrainer { fitter, loss: cfg.loss, device })
    }

    fitter_accessors!("ObbTrainer", FoloObbModel, ObbLoader, ObbEpochReport);

    /// Learns from one batch and returns its loss terms. The weights change once enough batches have been seen
    /// ([`FitConfig::nominal_batch`]). Call [`ObbTrainer::end_epoch`] after the last batch of an epoch.
    ///
    /// Fails when the loss, a gradient or a running statistic of a norm is not finite. After that, or any other error
    /// before the update itself, the batches that wait for it are dropped, and the model is what it was after the last
    /// update, with its running statistics. A gradient that is not finite shows only at the update.
    pub fn train_step(&mut self, batch: &ObbBatch) -> Result<ObbLossItems> {
        let (done, epochs) = (self.fitter.epoch(), self.fitter.cfg.epochs);
        self.fitter.step(|model| {
            let x = Tensor::from_slice(&batch.images, batch.shape)?.to_device(self.device)?;
            let loss = obb_training_loss(&model.forward(&x)?, &batch.targets, &self.loss, done, epochs)?;
            let value = loss.items.total();
            Ok(BatchLoss { loss: loss.total, value, mean_of: None, terms: loss.items })
        })
    }

    /// Trains on every batch of the next epoch and returns the mean loss terms.
    pub fn train_epoch(&mut self, loader: &ObbLoader) -> Result<ObbLossItems> {
        let (mut sum, mut n) = (ObbLossItems::default(), 0u32);
        for batch in loader.epoch(self.fitter.epoch()) {
            sum = sum.zip(self.train_step(&batch?)?, |a, b| a + b);
            n += 1;
        }
        self.end_epoch()?;
        Ok(sum.zip(sum, |a, _| a / n.max(1) as f32))
    }

    /// Rotated mAP of the averaged weights (or of the model itself without averaging).
    pub fn validate(&self, loader: &ObbLoader) -> Result<ObbReport> {
        self.with_averaged(|m| evaluate_obb(m, loader, &ObbNmsConfig::eval()))
    }
}

/// Rotated mAP of `model` on every batch of `loader`, measured in input pixels. The model must be in evaluation mode.
pub fn evaluate_obb(model: &FoloObbModel, loader: &ObbLoader, nms: &ObbNmsConfig) -> Result<ObbReport> {
    config_error_if!(
        model.mode().is_some_and(|m| m.is_training()),
        "put the model in evaluation mode before validating it"
    );
    check_class_count(model.num_classes(), loader.source().class_names().len())?;
    let _g = no_grad();
    let mut eval = ObbEvaluator::new(model.num_classes());
    for batch in loader.epoch(0) {
        let batch = batch?;
        let x = Tensor::from_vec(batch.images, batch.shape)?.to_device(model.device())?;
        for (dets, truths) in model.detect(&x, nms)?.iter().zip(&batch.targets) {
            eval.add_image(dets, truths);
        }
    }
    Ok(eval.compute())
}
