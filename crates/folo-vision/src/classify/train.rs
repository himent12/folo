//! Training and validation of a [`FoloClassifier`].

use folo_core::{Device, Tensor, no_grad};
use folo_data::dataset::classify::{ClassifyBatch, ClassifyLoader};
use folo_nn::Module;
use serde::{Deserialize, Serialize};

use super::{ClassifyEvaluator, ClassifyReport, FoloClassifier, classification_loss};
use crate::error::{Error, Result};
use crate::task_head::BatchLoss;
use crate::tasks::fit::{FitConfig, Fitter};
use crate::tasks::host_f32;

/// Settings of a classification training run.
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct ClassifyTrainConfig {
    /// Epochs, optimizer and schedule.
    pub fit: FitConfig,
    /// Share of each target spread over all classes, in `[0, 1)` ([`classification_loss`]).
    pub label_smoothing: f32,
}

/// What one epoch of [`ClassifyTrainer::fit`] gave.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ClassifyEpochReport {
    /// Epoch number, from 0.
    pub epoch: u32,
    /// Mean training loss.
    pub loss: f32,
    /// Validation metrics, when there is a validation set.
    pub val: Option<ClassifyReport>,
}

/// Trains a classifier on the CPU or a GPU: the model's device when the trainer is built.
///
/// ```no_run
/// use folo_data::dataset::classify::{ClassifyLoader, ClassifyLoaderConfig, open_image_folder};
/// use folo_vision::ModelConfig;
/// use folo_vision::classify::{ClassifyTrainConfig, ClassifyTrainer, FoloClassifier};
/// use std::sync::Arc;
///
/// # fn main() -> Result<(), Box<dyn std::error::Error>> {
/// let data = open_image_folder("flowers")?;
/// let train = ClassifyLoader::new(Arc::new(data.train), ClassifyLoaderConfig::default())?;
/// let val = ClassifyLoader::new(Arc::new(data.val), ClassifyLoaderConfig::val(16, 224))?;
///
/// let mut model = FoloClassifier::new(&ModelConfig::new("n", data.classes.len())?)?;
/// model.set_classes(data.classes)?;
/// let mut trainer = ClassifyTrainer::new(model, ClassifyTrainConfig::default(), &train)?;
/// trainer.fit(&train, Some(&val), |r| println!("{r:?}"))?;
/// trainer.into_model()?.save("flowers.folo")?;
/// # Ok(())
/// # }
/// ```
pub struct ClassifyTrainer {
    fitter: Fitter<FoloClassifier>,
    label_smoothing: f32,
    device: Device,
}

impl ClassifyTrainer {
    /// A trainer for batches like `loader`'s.
    pub fn new(model: FoloClassifier, cfg: ClassifyTrainConfig, loader: &ClassifyLoader) -> Result<Self> {
        config_error_if!(
            !(0.0..1.0).contains(&cfg.label_smoothing),
            "label_smoothing must be in [0, 1), got {}",
            cfg.label_smoothing
        );
        config_error_if!(model.is_fused(), "a fused classifier cannot be trained; load the unfused weights");
        check_class_count(&model, loader)?;
        let device = model.device();
        let batch = loader.config().batch_size.min(loader.source().len());
        let mut fitter = Fitter::new(model, FoloClassifier::twin, cfg.fit, batch, loader.num_batches())?;
        fitter.set_imgsz(loader.config().imgsz, FoloClassifier::set_imgsz)?;
        Ok(ClassifyTrainer { fitter, label_smoothing: cfg.label_smoothing, device })
    }

    /// The model being trained.
    pub fn model(&self) -> &FoloClassifier {
        self.fitter.model()
    }

    /// Learns from one batch and returns its loss. The weights change once enough batches have been seen
    /// ([`FitConfig::nominal_batch`]). Call [`ClassifyTrainer::end_epoch`] after the last batch of an epoch.
    ///
    /// Fails when the loss, a gradient or a running statistic of a norm is not finite. After that, or any other error
    /// before the update itself, the batches that wait for it are dropped, and the model is what it was after the last
    /// update, with its running statistics. A gradient that is not finite shows only at the update.
    ///
    /// The random numbers of the dropout ([`FoloClassifier::set_dropout`]) do not go back. Later batches thus get other
    /// masks than in a run without the refused batch, while a run with the same batches still repeats exactly.
    pub fn train_step(&mut self, batch: &ClassifyBatch) -> Result<f32> {
        self.fitter.step(|model| {
            let x = Tensor::from_slice(&batch.images, batch.shape)?.to_device(self.device)?;
            let loss = classification_loss(&model.forward(&x)?, &batch.labels, self.label_smoothing)?;
            let value = host_f32(&loss)?[0];
            Ok(BatchLoss { loss, value, mean_of: Some(batch.labels.len()), terms: value })
        })
    }

    /// Ends an epoch of [`ClassifyTrainer::train_step`]s: learns from the batches that still wait for more, and counts
    /// the epoch. [`ClassifyTrainer::train_epoch`] and [`ClassifyTrainer::fit`] do this themselves.
    pub fn end_epoch(&mut self) -> Result<()> {
        self.fitter.end_epoch()
    }

    /// Trains on every batch of the next epoch and returns the mean loss.
    pub fn train_epoch(&mut self, loader: &ClassifyLoader) -> Result<f32> {
        let (mut sum, mut n) = (0.0f64, 0usize);
        for batch in loader.epoch(self.fitter.epoch()) {
            let batch = batch?;
            sum += self.train_step(&batch)? as f64 * batch.labels.len() as f64;
            n += batch.labels.len();
        }
        self.end_epoch()?;
        Ok((sum / n.max(1) as f64) as f32)
    }

    /// Runs `f` on the model that [`ClassifyTrainer::into_model`] would give now, in evaluation mode: the averaged
    /// weights, or the trained ones without averaging. To save or test it during a run.
    pub fn with_averaged<R>(&self, f: impl FnOnce(&FoloClassifier) -> Result<R>) -> Result<R> {
        self.fitter.evaluate(f)
    }

    /// Metrics of the averaged weights (or of the model itself without averaging).
    pub fn validate(&self, loader: &ClassifyLoader) -> Result<ClassifyReport> {
        self.with_averaged(|m| evaluate_classifier(m, loader))
    }

    /// Trains the remaining epochs, validating after each when `val` is given, and calls `on_epoch` with the results.
    pub fn fit(
        &mut self,
        train: &ClassifyLoader,
        val: Option<&ClassifyLoader>,
        mut on_epoch: impl FnMut(&ClassifyEpochReport),
    ) -> Result<()> {
        while self.fitter.epoch() < self.fitter.cfg.epochs {
            let epoch = self.fitter.epoch();
            let loss = self.train_epoch(train)?;
            let val = val.map(|v| self.validate(v)).transpose()?;
            on_epoch(&ClassifyEpochReport { epoch, loss, val });
        }
        Ok(())
    }

    /// The trained model in evaluation mode, with the averaged weights when averaging was on.
    pub fn into_model(self) -> Result<FoloClassifier> {
        self.fitter.into_model()
    }
}

/// Metrics of `model` on every batch of `loader`. The model must be in evaluation mode.
pub fn evaluate_classifier(model: &FoloClassifier, loader: &ClassifyLoader) -> Result<ClassifyReport> {
    config_error_if!(model.is_training(), "put the model in evaluation mode before validating it");
    check_class_count(model, loader)?;
    let _g = no_grad();
    let mut eval = ClassifyEvaluator::new(model.num_classes());
    for batch in loader.epoch(0) {
        let batch = batch?;
        let x = Tensor::from_vec(batch.images, batch.shape)?.to_device(model.device())?;
        let logits = host_f32(&model.forward(&x)?)?;
        for (scores, &label) in logits.chunks_exact(model.num_classes()).zip(&batch.labels) {
            eval.add_image(scores, label);
        }
    }
    Ok(eval.compute())
}

fn check_class_count(model: &FoloClassifier, loader: &ClassifyLoader) -> Result<()> {
    let (ours, theirs) = (model.num_classes(), loader.source().class_names().len());
    if ours != theirs {
        return Err(Error::Dataset(format!("the model has {ours} classes and the dataset {theirs}")));
    }
    Ok(())
}
