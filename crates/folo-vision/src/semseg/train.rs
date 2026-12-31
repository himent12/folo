//! The training loop of semantic segmentation.

use std::collections::BTreeMap;

use folo_core::Tensor;
use folo_data::dataset::semseg::{SemSegBatch, SemSegDataset, epoch_batches};
use folo_data::dataset::task::TaskLoaderConfig;
use folo_nn::Module;
use serde::Serialize;

use super::{FoloSemSegModel, SemSegLossConfig, SemSegLossItems, SemSegReport, semseg_loss};
use crate::error::{Error, Result};
use crate::task_head::{BatchLoss, Stepper, TaskTrainConfig};

/// Means over one epoch.
#[derive(Clone, Copy, Debug, PartialEq, Serialize)]
pub struct SemSegEpoch {
    /// The epoch, from 0.
    pub epoch: usize,
    /// Each loss term, averaged over the images.
    pub loss: SemSegLossItems,
    /// Learning rate of the weights in the last step.
    pub lr: f64,
}

/// Trains a semantic segmentation model. It runs in `F32` on the model's device.
///
/// Each optimizer step follows the mean gradient of its images, so the learning rate does not depend on the batch
/// size. [`TaskTrainConfig::nbs`] images make a step when a batch is smaller.
pub struct SemSegTrainer {
    stepper: Stepper<FoloSemSegModel>,
    loss: SemSegLossConfig,
    cfg: TaskTrainConfig,
    num_images: usize,
    unreadable: BTreeMap<usize, String>,
}

impl SemSegTrainer {
    /// A trainer for `num_images` training images per epoch. The model takes over `cfg.imgsz` as its image size.
    pub fn new(
        mut model: FoloSemSegModel,
        loss: SemSegLossConfig,
        cfg: TaskTrainConfig,
        num_images: usize,
    ) -> Result<Self> {
        cfg.check(*model.detector.strides().iter().max().expect("three strides"))?;
        loss.check()?;
        config_error_if!(model.is_fused(), "a fused model cannot be trained");
        model.detector.set_imgsz(cfg.imgsz);
        let stepper = Stepper::new(model, FoloSemSegModel::same_shape, &cfg.recipe(num_images, true)?)?;
        Ok(SemSegTrainer { stepper, loss, cfg, num_images, unreadable: BTreeMap::new() })
    }

    /// The weights to use: the average when `ema` is on, else the model being trained. Both are in evaluation mode
    /// during and after [`SemSegTrainer::fit`]. The model being trained is in training mode after a
    /// [`SemSegTrainer::step`].
    pub fn model(&self) -> &FoloSemSegModel {
        self.stepper.best()
    }

    /// Ends the training and returns the weights of [`SemSegTrainer::model`], in evaluation mode.
    pub fn into_model(self) -> Result<FoloSemSegModel> {
        self.stepper.into_model()
    }

    /// Optimizer steps so far.
    pub fn steps(&self) -> u64 {
        self.stepper.steps()
    }

    /// Training images that could not be read so far, by index, with the reason. Others took their places.
    pub fn unreadable(&self) -> &BTreeMap<usize, String> {
        &self.unreadable
    }

    /// One forward and backward pass. The optimizer steps once enough batches are summed.
    ///
    /// Fails when the loss, a gradient or a running statistic of a norm is not finite. After that, or any other error
    /// before the optimizer runs, the gradients summed so far are dropped, and the model is what it was after the last
    /// step of the optimizer, with its running statistics. A gradient that is not finite shows only when the optimizer
    /// steps.
    pub fn step(&mut self, batch: SemSegBatch) -> Result<SemSegLossItems> {
        self.unreadable.extend(batch.unreadable.into_iter().map(|u| (u.index, u.reason)));
        self.stepper.step(|model| {
            let images = Tensor::from_vec(batch.images, batch.shape)?.to_device(model.device())?;
            let logits = model.forward(&images)?;
            let (loss, items) = semseg_loss(&logits, &batch.masks, batch.ignore_index, &self.loss)?;
            Ok(BatchLoss { loss, value: items.total(), mean_of: Some(batch.shape[0]), terms: items })
        })
    }

    /// Steps the optimizer with the gradients summed so far, if any. Fails when one is not finite. The gradients are then
    /// dropped, and the model is what it was after the last step.
    pub fn update(&mut self) -> Result<()> {
        self.stepper.update()
    }

    /// Trains for all epochs, and gives the model the class names of the training split. That split must have the
    /// number of images the trainer was made for, which sets the length of the schedule.
    ///
    /// After each epoch, `on_epoch` gets the mean losses, the current weights, and the validation result when `val` is
    /// given. The model it gets is in evaluation mode. It can save the weights, and stops the run by returning `false`.
    pub fn fit(
        &mut self,
        train: &dyn SemSegDataset,
        val: Option<&dyn SemSegDataset>,
        mut on_epoch: impl FnMut(&SemSegEpoch, &FoloSemSegModel, Option<&SemSegReport>) -> Result<bool>,
    ) -> Result<()> {
        for data in [Some(train), val].into_iter().flatten() {
            self.stepper.model.check_dataset(data)?;
        }
        if train.len() != self.num_images {
            let (have, want) = (train.len(), self.num_images);
            return Err(Error::Dataset(format!("the trainer was made for {want} images, not {have}")));
        }
        let classes = train.class_names();
        if val.is_some_and(|val| val.class_names() != classes) {
            return Err(Error::Dataset(
                "the training and validation splits have different class names".into(),
            ));
        }
        self.stepper.configure(|m| Ok(m.detector.set_classes(classes.to_vec())?))?;
        let loader = TaskLoaderConfig {
            batch_size: self.cfg.batch,
            imgsz: self.cfg.imgsz,
            seed: self.cfg.seed,
            shuffle: true,
            flip_lr: self.cfg.flip_lr,
        };
        for epoch in 0..self.cfg.epochs {
            let mut loss = SemSegLossItems::default();
            for batch in epoch_batches(train, &loader, epoch)? {
                let batch = batch?;
                let share = batch.shape[0] as f32 / train.len() as f32;
                let items = self.step(batch)?;
                loss.ce += share * items.ce;
                loss.dice += share * items.dice;
            }
            self.update()?;
            // The next step switches back.
            self.stepper.model.eval();
            let report =
                val.map(|val| self.model().validate(val, self.cfg.imgsz, self.cfg.batch)).transpose()?;
            let lr = self.stepper.lr();
            if !on_epoch(&SemSegEpoch { epoch, loss, lr }, self.model(), report.as_ref())? {
                break;
            }
        }
        Ok(())
    }
}
