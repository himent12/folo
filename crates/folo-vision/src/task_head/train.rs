//! One training loop for the models that predict more than boxes.

use std::collections::BTreeMap;

use folo_core::{DType, Tensor, no_grad};
use folo_data::Image;
use folo_data::dataset::task::{
    TaskBatch, TaskDataset, TaskLabel, TaskLoaderConfig, Unreadable, epoch_batches,
};
use folo_nn::optim::{
    AdamW, GradAccumulator, OptimKind, Optimizer, Sgd, StandardGroups, accumulate_steps,
    effective_weight_decay,
};
use folo_nn::{DecayKind, LrSchedule, ModelEma, Module, ema_for_run};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use crate::error::{Error, Result};
use crate::loss::LossItems;
use crate::model::{Detector, HeadMode};
use crate::task_head::{DetectLoss, host_f32};

/// Part of the run that the weight average spans, as in the detection trainer.
const EMA_FRACTION: f64 = 0.25;

/// Loss terms after their gains, not multiplied by the batch size.
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize)]
pub struct TaskLossItems {
    /// The detection terms.
    pub detect: LossItems,
    /// The detector's own extra terms: the loss of a v2 IoU head, and GO-LSD when `LossConfig::golsd_weight` is set.
    pub aux: f32,
    /// The task's own two terms with their names.
    pub task: [(&'static str, f32); 2],
}

impl TaskLossItems {
    /// The sum of all terms.
    pub fn total(&self) -> f32 {
        self.detect.total() + self.aux + self.task[0].1 + self.task[1].1
    }

    fn add_scaled(&mut self, other: &Self, k: f32) {
        self.detect.box_ += k * other.detect.box_;
        self.detect.cls += k * other.detect.cls;
        self.detect.dfl += k * other.detect.dfl;
        self.aux += k * other.aux;
        for (a, b) in self.task.iter_mut().zip(other.task) {
            *a = (b.0, a.1 + k * b.1);
        }
    }
}

/// The loss of one batch.
#[derive(Clone, Debug)]
pub struct TaskLoss {
    /// Batch size times the sum of the terms, as a rank-0 tensor to call `backward` on.
    pub total: Tensor,
    /// The value of `total`. Not finite when a network output is not.
    pub total_value: f32,
    /// The terms.
    pub items: TaskLossItems,
    /// Anchors assigned to objects.
    pub num_fg: usize,
}

/// A detector with an extra head that [`TaskTrainer`] can train.
pub trait TaskModel: Module + Sized {
    /// The labels it learns from.
    type Label: TaskLabel;
    /// Loss gains and settings.
    type LossConfig: Clone;
    /// What [`TaskModel::validate`] measures.
    type Report;

    /// The detector inside.
    fn detector(&self) -> &Detector;
    /// The detector inside, to change its class names and image size.
    fn detector_mut(&mut self) -> &mut Detector;
    /// Checks that a dataset's labels fit the model.
    fn check_layout(&self, layout: &<Self::Label as TaskLabel>::Layout) -> Result<()>;
    /// A model of the same shape, on the CPU. Its weights do not matter.
    fn same_shape(&self) -> Result<Self>;
    /// Forward pass and loss of a batch `[B, 3, H, W]` with labels normalised to the network input.
    fn loss(&self, images: &Tensor, labels: &[Vec<Self::Label>], cfg: &Self::LossConfig) -> Result<TaskLoss>;
    /// Measures the model on a dataset with its number of classes and its label layout. The model must be in evaluation
    /// mode. Images that cannot be read are left out and listed in the report.
    fn validate(&self, data: &dyn TaskDataset<Self::Label>, imgsz: u32, batch: usize)
    -> Result<Self::Report>;
}

/// Training settings. The defaults are YOLO's recipe for SGD. The detection trainer has other defaults for the
/// optimizer and the warmup.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct TaskTrainConfig {
    /// Passes over the training split.
    pub epochs: usize,
    /// Images per batch.
    pub batch: usize,
    /// Images per optimizer step: gradients of `max(round(nbs / batch), 1)` batches are summed.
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
    /// Weight decay of the weights that are not norms or biases.
    pub weight_decay: f64,
    /// Length of the warmup in epochs.
    pub warmup_epochs: f64,
    /// Learning rate of the biases at the start of the warmup.
    pub warmup_bias_lr: f64,
    /// Momentum at the start of the warmup.
    pub warmup_momentum: f64,
    /// Largest norm of all gradients together. 0 turns clipping off.
    pub clip_grad_norm: f64,
    /// Probability of mirroring an image, when its labels can be mirrored.
    pub flip_lr: f32,
    /// Averages the weights over the run and uses the average for validation and for the result.
    pub ema: bool,
    /// Seed of the shuffle and the mirroring.
    pub seed: u64,
}

impl Default for TaskTrainConfig {
    fn default() -> Self {
        TaskTrainConfig {
            epochs: 100,
            batch: 16,
            nbs: 64,
            imgsz: 640,
            adamw: false,
            lr0: 0.01,
            lrf: 0.01,
            momentum: 0.937,
            weight_decay: 5e-4,
            warmup_epochs: 3.0,
            warmup_bias_lr: 0.1,
            warmup_momentum: 0.8,
            clip_grad_norm: 10.0,
            flip_lr: 0.5,
            ema: true,
            seed: 0,
        }
    }
}

impl TaskTrainConfig {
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
            self.clip_grad_norm.is_nan() || self.clip_grad_norm < 0.0,
            "clip_grad_norm must be 0 or more, got {}",
            self.clip_grad_norm
        );
        Ok(())
    }
}

/// Means over one epoch.
#[derive(Clone, Copy, Debug, PartialEq, Serialize)]
pub struct EpochLoss {
    /// The epoch, from 0.
    pub epoch: usize,
    /// Each loss term, averaged over the images.
    pub items: TaskLossItems,
    /// Learning rate of the weights in the last step.
    pub lr: f64,
}

/// Trains a segmentation or pose model. It runs in `F32` on the model's device.
///
/// Extras of the detection trainer, such as mosaic, distillation or mixed precision, are not part of it.
pub struct TaskTrainer<M: TaskModel> {
    model: M,
    loss: M::LossConfig,
    cfg: TaskTrainConfig,
    ema: Option<ModelEma<M>>,
    opt: Box<dyn Optimizer>,
    sched: LrSchedule,
    acc: GradAccumulator,
    accumulate: usize,
    num_images: usize,
    unreadable: BTreeMap<usize, String>,
}

impl<M: TaskModel> TaskTrainer<M> {
    /// A trainer for `num_images` training images per epoch. The model takes over `cfg.imgsz` as its image size.
    pub fn new(mut model: M, loss: M::LossConfig, cfg: TaskTrainConfig, num_images: usize) -> Result<Self> {
        check_detector(model.detector())?;
        cfg.check(*model.detector().strides().iter().max().expect("three strides"))?;
        config_error_if!(num_images == 0, "the training split has no images");
        config_error_if!(model.detector().is_fused(), "a fused model cannot be trained");
        config_error_if!(
            model.parameters().iter().any(|p| p.dtype() != DType::F32),
            "training needs an F32 model: convert it with to_dtype first"
        );
        model.detector_mut().set_imgsz(cfg.imgsz);
        let accumulate = accumulate_steps(cfg.nbs, cfg.batch);
        let steps = num_images.div_ceil(cfg.batch).div_ceil(accumulate) as u64;
        let wd = effective_weight_decay(cfg.weight_decay, cfg.batch, accumulate, cfg.nbs);
        let groups = StandardGroups::from_module(&model).into_groups(cfg.lr0, cfg.momentum, wd);
        let opt: Box<dyn Optimizer> =
            if cfg.adamw { Box::new(AdamW::new(groups)?) } else { Box::new(Sgd::new(groups)?) };
        debug_assert!(matches!(opt.kind(), OptimKind::Sgd | OptimKind::AdamW));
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
        let unreadable = BTreeMap::new();
        Ok(TaskTrainer { model, loss, cfg, ema, opt, sched, acc, accumulate, num_images, unreadable })
    }

    /// The weights to use: the average when `ema` is on, else the model being trained. Both are in evaluation mode
    /// during and after [`TaskTrainer::fit`]; the model being trained is in training mode after a [`TaskTrainer::step`].
    pub fn model(&self) -> &M {
        self.ema.as_ref().map_or(&self.model, ModelEma::module)
    }

    /// Ends the training and returns the weights of [`TaskTrainer::model`], in evaluation mode.
    pub fn into_model(self) -> Result<M> {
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

    /// One forward and backward pass. The optimizer steps once enough batches are summed. Fails when the loss or a
    /// gradient is not finite, without changing the weights and dropping the gradients summed so far.
    pub fn step(&mut self, batch: TaskBatch<M::Label>) -> Result<TaskLoss> {
        self.unreadable.extend(batch.unreadable.into_iter().map(|u| (u.index, u.reason)));
        self.model.train();
        let device = self.model.detector().device();
        let images = Tensor::from_vec(batch.images, batch.shape)?.to_device(device)?;
        let loss = self.model.loss(&images, &batch.labels, &self.loss)?;
        if !loss.total_value.is_finite() {
            return Err(self.diverged(&format!("the loss is not finite ({:?})", loss.items)));
        }
        self.acc.add_owned(loss.total.backward()?)?;
        if self.acc.passes() >= self.accumulate {
            self.update()?;
        }
        Ok(TaskLoss { total: loss.total.detach(), ..loss })
    }

    fn diverged(&mut self, what: &str) -> Error {
        self.acc.zero();
        Error::Failed(format!("{what} after {} optimizer steps: lower lr0", self.steps()))
    }

    /// Steps the optimizer with the gradients summed so far, if any. Fails like [`TaskTrainer::step`].
    pub fn update(&mut self) -> Result<()> {
        if self.acc.passes() == 0 {
            return Ok(());
        }
        if !self.acc.unscale_clip(1.0, self.cfg.clip_grad_norm)? {
            return Err(self.diverged("a gradient is not finite"));
        }
        self.sched.apply(self.opt.as_mut());
        self.opt.step(&self.acc)?;
        self.acc.zero();
        self.sched.advance();
        if let Some(ema) = &mut self.ema {
            ema.update(&self.model)?;
        }
        Ok(())
    }

    /// Trains for all epochs, and gives the model the class names of the training split. That split must have the
    /// number of images the trainer was made for, which sets the length of the schedule.
    ///
    /// After each epoch, `on_epoch` gets the mean losses, the current weights, and the validation result when `val` is
    /// given. The model it gets is in evaluation mode. It can save the weights, and stops the run by returning `false`.
    pub fn fit(
        &mut self,
        train: &dyn TaskDataset<M::Label>,
        val: Option<&dyn TaskDataset<M::Label>>,
        mut on_epoch: impl FnMut(&EpochLoss, &M, Option<&M::Report>) -> Result<bool>,
    ) -> Result<()> {
        for data in [Some(train), val].into_iter().flatten() {
            check_dataset(&self.model, data)?;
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
        self.model.detector_mut().set_classes(classes.to_vec())?;
        if let Some(ema) = &mut self.ema {
            ema.with_module_mut(|m| m.detector_mut().set_classes(classes.to_vec()))?;
        }
        let loader = TaskLoaderConfig {
            batch_size: self.cfg.batch,
            imgsz: self.cfg.imgsz,
            seed: self.cfg.seed,
            shuffle: true,
            flip_lr: self.cfg.flip_lr,
        };
        for epoch in 0..self.cfg.epochs {
            let mut items = TaskLossItems::default();
            for batch in epoch_batches(train, &loader, epoch)? {
                let batch = batch?;
                let share = batch.shape[0] as f32 / train.len() as f32;
                items.add_scaled(&self.step(batch)?.items, share);
            }
            self.update()?;
            // The next step switches back.
            self.model.eval();
            let report =
                val.map(|val| self.model().validate(val, self.cfg.imgsz, self.cfg.batch)).transpose()?;
            let lr = self.opt.groups()[0].lr;
            if !on_epoch(&EpochLoss { epoch, items, lr }, self.model(), report.as_ref())? {
                break;
            }
        }
        Ok(())
    }
}

/// Checks that a dataset has images, and the classes and labels of a model.
pub(crate) fn check_dataset<M: TaskModel>(model: &M, data: &dyn TaskDataset<M::Label>) -> Result<()> {
    model.check_layout(data.layout())?;
    if data.is_empty() {
        return Err(Error::Dataset("the dataset has no images".into()));
    }
    let (have, want) = (data.class_names().len(), model.detector().num_classes());
    if have != want {
        return Err(Error::Dataset(format!("the dataset has {have} classes, the model {want}")));
    }
    Ok(())
}

/// Decodes a dataset batch by batch, in order. Leaves out images that cannot be read and returns them, but fails when
/// that is all of them.
pub(crate) fn for_each_batch<L: TaskLabel>(
    data: &dyn TaskDataset<L>,
    batch: usize,
    mut f: impl FnMut(&[Image], &[Vec<L>]) -> Result<()>,
) -> Result<Vec<Unreadable>> {
    let batch = batch.max(1);
    let mut unreadable = Vec::new();
    for start in (0..data.len()).step_by(batch) {
        let range = start..(start + batch).min(data.len());
        let samples: Vec<_> = range.into_par_iter().map(|i| (i, data.get(i))).collect();
        let (mut images, mut labels) = (Vec::with_capacity(batch), Vec::with_capacity(batch));
        for (index, sample) in samples {
            match sample {
                Ok(s) => {
                    images.push(s.image);
                    labels.push(s.labels);
                }
                Err(e) if unreadable.len() + 1 == data.len() => return Err(e.into()),
                Err(e) => unreadable.push(Unreadable { index, reason: e.to_string() }),
            }
        }
        if !images.is_empty() {
            f(&images, &labels)?;
        }
    }
    Ok(unreadable)
}

/// The sizes `[B, H, W]` of a training batch with labels for each image.
pub(crate) fn batch_size<L>(images: &Tensor, labels: &[Vec<L>]) -> Result<[usize; 3]> {
    let [b, _, h, w] = images.dims()[..] else {
        return Err(Error::Config(format!("images must be [B, 3, H, W], got {}", images.shape())));
    };
    config_error_if!(labels.len() != b, "labels of {} images for a batch of {b}", labels.len());
    Ok([b, h, w])
}

/// Joins the detector's losses and the task's terms, whose sum is `task`. `None` when an output was not finite.
pub(crate) fn join_loss(
    detect: DetectLoss,
    task: Option<(Tensor, f32)>,
    named: [(&'static str, f32); 2],
    batch: usize,
) -> Result<TaskLoss> {
    let DetectLoss { loss: detect, aux, positives } = detect;
    let mut items = TaskLossItems { detect: detect.items, aux: 0.0, task: named };
    let num_fg = positives.map_or(0, |p| p.len());
    let Some((loss, value)) = task else {
        return Ok(TaskLoss { total: detect.total, total_value: f32::NAN, items, num_fg });
    };
    let scale = batch as f32;
    let mut total = detect.total.add(&loss.mul_scalar(scale)?)?;
    let mut total_value = detect.total_value + scale * value;
    for term in &aux {
        let value = host_f32(term)?[0];
        total = total.add(term)?;
        total_value += value;
        items.aux += value / scale;
    }
    Ok(TaskLoss { total, total_value, items, num_fg })
}

/// Refuses detectors whose predictions the extra heads cannot follow.
pub(crate) fn check_detector(det: &Detector) -> Result<()> {
    if det.has_o2o() || det.head_mode() == HeadMode::O2o {
        return Err(Error::Unsupported(
            "segmentation and pose heads need a detector without a one-to-one branch (head = \"o2m\")".into(),
        ));
    }
    Ok(())
}
