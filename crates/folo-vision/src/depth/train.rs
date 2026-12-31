//! The training loop of depth models.

use std::collections::BTreeMap;

use folo_core::{DType, Tensor, no_grad};
use folo_data::dataset::depth::{DepthBatch, DepthDataset, DepthLoaderConfig, epoch_batches};
use folo_nn::optim::{AdamW, GradAccumulator, Optimizer, Sgd, StandardGroups, accumulate_steps};
use folo_nn::{DecayKind, LrSchedule, ModelEma, Module, RunningStats, ema_for_run};
use serde::{Deserialize, Serialize};

use super::eval::{DepthEvalConfig, DepthReport};
use super::loss::{DepthLoss, DepthLossConfig, DepthLossItems, depth_loss};
use super::model::{DEPTH_STRIDE, FoloDepthModel};
use crate::error::{Error, Result};

/// Part of the run that the weight average spans, as in the detection trainer.
const EMA_FRACTION: f64 = 0.25;

/// Training settings. The defaults are for AdamW, as usual for dense prediction.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct DepthTrainConfig {
    /// Passes over the training split.
    pub epochs: usize,
    /// Images per batch.
    pub batch: usize,
    /// Images per optimizer step: gradients of `max(round(nbs / batch), 1)` batches are averaged.
    pub nbs: usize,
    /// Square input size, a multiple of the largest stride.
    pub imgsz: u32,
    /// `true` for AdamW, `false` for SGD with Nesterov momentum.
    pub adamw: bool,
    /// Learning rate after warmup.
    pub lr0: f64,
    /// Last learning rate as a fraction of `lr0`. The decay is linear.
    pub lrf: f64,
    /// SGD momentum, or AdamW's β1.
    pub momentum: f64,
    /// Weight decay of the weights that are not norms or biases. It does not depend on `batch` or `nbs`, because a step
    /// uses the mean gradient of its images.
    pub weight_decay: f64,
    /// Length of the warmup in epochs.
    pub warmup_epochs: f64,
    /// Learning rate of the biases at the start of the warmup.
    pub warmup_bias_lr: f64,
    /// Momentum at the start of the warmup.
    pub warmup_momentum: f64,
    /// Largest norm of all gradients together. 0 turns clipping off.
    pub clip_grad_norm: f64,
    /// Probability of mirroring an image.
    pub flip_lr: f32,
    /// Averages the weights over the run and uses the average for validation and for the result.
    pub ema: bool,
    /// Seed of the shuffle and the mirroring.
    pub seed: u64,
    /// Whether validation scales each prediction to the median depth of its image.
    pub median_scaling: bool,
}

impl Default for DepthTrainConfig {
    fn default() -> Self {
        DepthTrainConfig {
            epochs: 50,
            batch: 16,
            nbs: 16,
            imgsz: 640,
            adamw: true,
            lr0: 5e-4,
            lrf: 0.01,
            momentum: 0.9,
            weight_decay: 0.01,
            warmup_epochs: 1.0,
            warmup_bias_lr: 0.0,
            warmup_momentum: 0.8,
            clip_grad_norm: 10.0,
            flip_lr: 0.5,
            ema: true,
            seed: 0,
            median_scaling: false,
        }
    }
}

impl DepthTrainConfig {
    fn check(&self, stride: u32) -> Result<()> {
        config_error_if!(
            self.epochs == 0 || self.batch == 0 || self.nbs == 0,
            "epochs, batch and nbs must be positive"
        );
        config_error_if!(
            self.imgsz == 0 || !self.imgsz.is_multiple_of(stride),
            "imgsz {} must be a positive multiple of {stride}",
            self.imgsz
        );
        config_error_if!(
            !(self.clip_grad_norm.is_finite() && self.clip_grad_norm >= 0.0),
            "clip_grad_norm must be finite and 0 or more, got {}",
            self.clip_grad_norm
        );
        config_error_if!(
            !(0.0..=1.0).contains(&self.flip_lr),
            "flip_lr must be in [0, 1], got {}",
            self.flip_lr
        );
        Ok(())
    }
}

/// Means over one epoch.
#[derive(Clone, Copy, Debug, PartialEq, Serialize)]
pub struct DepthEpoch {
    /// The epoch, from 0.
    pub epoch: usize,
    /// Each loss term, averaged over the images with measured depth.
    pub items: DepthLossItems,
    /// Images with measured depth.
    pub images: usize,
    /// Learning rate of the weights in the last step.
    pub lr: f64,
}

/// Trains a depth model. It runs in `F32` on the model's device.
///
/// Every image has the same weight in a step, whatever the batches it was split into.
pub struct DepthTrainer {
    model: FoloDepthModel,
    loss: DepthLossConfig,
    cfg: DepthTrainConfig,
    ema: Option<ModelEma<FoloDepthModel>>,
    opt: Box<dyn Optimizer>,
    sched: LrSchedule,
    acc: GradAccumulator,
    accumulate: usize,
    /// Images with measured depth in the gradients summed so far.
    summed: usize,
    /// The running statistics of the model from before the gradients summed so far.
    stats: RunningStats,
    num_images: usize,
    unreadable: BTreeMap<usize, String>,
}

impl DepthTrainer {
    /// A trainer for `num_images` training images per epoch. The model takes over `cfg.imgsz` as its image size.
    pub fn new(
        mut model: FoloDepthModel,
        loss: DepthLossConfig,
        cfg: DepthTrainConfig,
        num_images: usize,
    ) -> Result<Self> {
        cfg.check(model.stride())?;
        loss.check()?;
        config_error_if!(num_images == 0, "the training split has no images");
        config_error_if!(model.is_fused(), "a fused model cannot be trained");
        config_error_if!(
            model.parameters().iter().any(|p| p.dtype() != DType::F32),
            "training needs an F32 model: convert it with to_dtype first"
        );
        model.set_imgsz(cfg.imgsz);
        let accumulate = accumulate_steps(cfg.nbs, cfg.batch);
        let steps = num_images.div_ceil(cfg.batch).div_ceil(accumulate) as u64;
        let groups = StandardGroups::from_module(&model).into_groups(cfg.lr0, cfg.momentum, cfg.weight_decay);
        let opt: Box<dyn Optimizer> =
            if cfg.adamw { Box::new(AdamW::new(groups)?) } else { Box::new(Sgd::new(groups)?) };
        let sched = LrSchedule::new(
            DecayKind::Linear,
            cfg.epochs as u64,
            steps,
            cfg.lrf,
            cfg.warmup_epochs,
            cfg.warmup_bias_lr,
            cfg.warmup_momentum,
        )?;
        let ema = if cfg.ema {
            let (decay, tau) = ema_for_run(cfg.epochs as u64 * steps, EMA_FRACTION);
            Some(ModelEma::with_params(model.same_shape()?, &model, decay, tau)?)
        } else {
            None
        };
        let acc = GradAccumulator::new(&model.parameters());
        let stats = RunningStats::capture(&model)?;
        let unreadable = BTreeMap::new();
        Ok(DepthTrainer {
            model,
            loss,
            cfg,
            ema,
            opt,
            sched,
            acc,
            accumulate,
            summed: 0,
            stats,
            num_images,
            unreadable,
        })
    }

    /// The weights to use: the average when `ema` is on, else the model being trained. Both are in evaluation mode
    /// during and after [`DepthTrainer::fit`]; the model being trained is in training mode after a
    /// [`DepthTrainer::step`].
    pub fn model(&self) -> &FoloDepthModel {
        self.ema.as_ref().map_or(&self.model, ModelEma::module)
    }

    /// Ends the training and returns the weights of [`DepthTrainer::model`], in evaluation mode.
    pub fn into_model(self) -> Result<FoloDepthModel> {
        if let Some(ema) = &self.ema {
            let _g = no_grad();
            for (to, from) in self.model.named_tensors().iter().zip(ema.module().named_tensors()) {
                to.tensor.copy_from(&from.tensor)?;
            }
        }
        self.model.eval();
        Ok(self.model)
    }

    /// Optimizer steps so far.
    pub fn steps(&self) -> u64 {
        self.opt.step_count()
    }

    /// Training images that could not be read so far, by index, with the reason. Others took their places.
    pub fn unreadable(&self) -> &BTreeMap<usize, String> {
        &self.unreadable
    }

    /// One forward and backward pass. The optimizer steps once enough batches are summed.
    ///
    /// Fails when the loss, a gradient or a running statistic of a norm is not finite. After that, or any other error
    /// before the optimizer runs, the gradients summed so far are dropped, and the model is as it was before the first of
    /// their batches, with its running statistics.
    pub fn step(&mut self, batch: DepthBatch) -> Result<DepthLoss> {
        self.unreadable.extend(batch.unreadable.into_iter().map(|u| (u.index, u.reason)));
        if self.acc.passes() == 0 {
            // A forward pass in training mode changes the running statistics before the loss is known.
            self.stats.recapture()?;
        }
        let batch = DepthBatch { unreadable: Vec::new(), ..batch };
        let loss = self.add(batch).or_else(|e| self.roll_back(e))?;
        if self.acc.passes() >= self.accumulate {
            self.update()?;
        }
        Ok(loss)
    }

    /// Adds the gradients of a batch.
    fn add(&mut self, batch: DepthBatch) -> Result<DepthLoss> {
        self.model.train();
        let images = Tensor::from_vec(batch.images, batch.shape)?.to_device(self.model.device())?;
        let truth = Tensor::from_vec(batch.depths, batch.depth_shape)?;
        let pred = self.model.forward(&images)?;
        let loss = depth_loss(&pred, &truth, &self.model.range(), &self.loss)?;
        if !loss.items.total().is_finite() {
            return Err(self.diverged(&format!("the loss is not finite ({:?})", loss.items)));
        }
        // The loss does not show this when no pixel counts, or when only the variance of a batch overflows.
        if !self.stats.all_finite_live()? {
            return Err(self.diverged("the running statistics of a norm are not finite"));
        }
        self.acc.add_owned(loss.total.mul_scalar(loss.images as f32)?.backward()?)?;
        self.summed += loss.images;
        Ok(DepthLoss { total: loss.total.detach(), ..loss })
    }

    fn drop_gradients(&mut self) {
        self.acc.zero();
        self.summed = 0;
    }

    /// Forgets the batches since the last update and passes on the error.
    fn roll_back<T>(&mut self, e: Error) -> Result<T> {
        self.drop_gradients();
        self.stats.restore()?;
        Err(e)
    }

    fn diverged(&self, what: &str) -> Error {
        Error::Failed(format!("{what} after {} optimizer steps: lower lr0", self.steps()))
    }

    /// Steps the optimizer with the gradients summed so far, if any. Fails like [`DepthTrainer::step`]. Without a
    /// measured depth in any of the batches, only the schedule moves on.
    pub fn update(&mut self) -> Result<()> {
        if self.acc.passes() == 0 {
            return Ok(());
        }
        if self.summed > 0 {
            match self.acc.unscale_clip(1.0 / self.summed as f32, self.cfg.clip_grad_norm) {
                Ok(true) => {}
                Ok(false) => return self.roll_back(self.diverged("a gradient is not finite")),
                Err(e) => return self.roll_back(e.into()),
            }
            self.sched.apply(self.opt.as_mut());
            self.opt.step(&self.acc)?;
            if let Some(ema) = &mut self.ema {
                ema.update(&self.model)?;
            }
        }
        self.drop_gradients();
        self.sched.advance();
        Ok(())
    }

    /// Trains for all epochs. The training split must have the number of images the trainer was made for, which sets the
    /// length of the schedule.
    ///
    /// After each epoch, `on_epoch` gets the mean losses, the current weights, and the validation result when `val` is
    /// given. The model it gets is in evaluation mode. It can save the weights, and stops the run by returning `false`.
    ///
    /// Gradients that wait for an update, from [`DepthTrainer::step`] or from a run that failed, are dropped first.
    pub fn fit(
        &mut self,
        train: &dyn DepthDataset,
        val: Option<&dyn DepthDataset>,
        mut on_epoch: impl FnMut(&DepthEpoch, &FoloDepthModel, Option<&DepthReport>) -> Result<bool>,
    ) -> Result<()> {
        if train.len() != self.num_images {
            let (have, want) = (train.len(), self.num_images);
            return Err(Error::Dataset(format!("the trainer was made for {want} images, not {have}")));
        }
        if val.is_some_and(DepthDataset::is_empty) {
            return Err(Error::Dataset("the validation split has no images".into()));
        }
        let loader = DepthLoaderConfig {
            batch_size: self.cfg.batch,
            imgsz: self.cfg.imgsz,
            stride: DEPTH_STRIDE,
            seed: self.cfg.seed,
            shuffle: true,
            flip_lr: self.cfg.flip_lr,
        };
        let eval = DepthEvalConfig { range: self.model.range(), median_scaling: self.cfg.median_scaling };
        self.drop_gradients();
        for epoch in 0..self.cfg.epochs {
            let (mut sums, mut images) = ([0.0; 2], 0);
            for batch in epoch_batches(train, &loader, epoch)? {
                let loss = self.step(batch?)?;
                images += loss.images;
                let terms = [loss.items.silog, loss.items.grad];
                sums.iter_mut().zip(terms).for_each(|(s, v)| *s += v * loss.images as f32);
            }
            if images == 0 {
                return Err(super::no_depth("training", self.model.range()));
            }
            self.update()?;
            // The next step switches back.
            self.model.eval();
            let report = val
                .map(|val| self.model().validate(val, self.cfg.imgsz, self.cfg.batch, &eval))
                .transpose()?;
            let [silog, grad] = sums.map(|s| s / images as f32);
            let items = DepthLossItems { silog, grad };
            let lr = self.opt.groups()[0].lr;
            if !on_epoch(&DepthEpoch { epoch, items, images, lr }, self.model(), report.as_ref())? {
                break;
            }
        }
        Ok(())
    }
}
