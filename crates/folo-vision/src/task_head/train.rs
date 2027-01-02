//! One training loop for the models that predict more than boxes.

use std::collections::BTreeMap;

use folo_core::{Tensor, no_grad};
use folo_data::dataset::task::{
    TaskBatch, TaskDataset, TaskLabel, TaskLoaderConfig, Unreadable, epoch_batches,
};
use folo_data::{Image, Letterbox};
use folo_nn::Module;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use crate::error::{Error, Result};
use crate::loss::LossItems;
use crate::model::{Detector, HeadMode};
use crate::predict::InputSize;
use crate::task_head::{BatchLoss, DetectLoss, Recipe, Stepper, host_f32, network_input};

pub_structs! {
    /// Loss terms after their gains, not multiplied by the batch size.
    #[derive(Clone, Copy, Debug, Default, PartialEq, Serialize)]
    pub struct TaskLossItems {
        pub detect: LossItems => "The detection terms.",
        pub aux: f32 => "The detector's own extra terms: the loss of a v2 IoU head, and GO-LSD when `LossConfig::golsd_weight` is set.",
        pub task: [(&'static str, f32); 2] => "The task's own two terms with their names.",
    }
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

pub_structs! {
    /// The loss of one batch.
    #[derive(Clone, Debug)]
    pub struct TaskLoss {
        pub total: Tensor => "Batch size times the sum of the terms, as a rank-0 tensor to call `backward` on.",
        pub total_value: f32 => "The value of `total`. Not finite when a network output is not.",
        pub items: TaskLossItems => "The terms.", pub num_fg: usize => "Anchors assigned to objects.",
    }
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

pub_structs! {
    /// Training settings. The defaults are YOLO's recipe for SGD. The detection trainer has other defaults for the
    /// optimizer and the warmup.
    #[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
    #[serde(default, deny_unknown_fields)]
    pub struct TaskTrainConfig {
        pub epochs: usize => "Passes over the training split.", pub batch: usize => "Images per batch.",
        pub nbs: usize => "Images per optimizer step: gradients of `max(round(nbs / batch), 1)` batches are summed.",
        pub imgsz: u32 => "Square input size, a multiple of the largest stride.",
        pub adamw: bool => "`true` for AdamW, `false` for SGD with Nesterov momentum.",
        pub lr0: f64 => "Learning rate after warmup.", pub lrf: f64 => "Last learning rate as a fraction of `lr0`. The decay is linear.",
        pub momentum: f64 => "SGD momentum, or AdamW's β1.", pub weight_decay: f64 => "Weight decay of the weights that are not norms or biases.",
        pub warmup_epochs: f64 => "Length of the warmup in epochs.", pub warmup_bias_lr: f64 => "Learning rate of the biases at the start of the warmup.",
        pub warmup_momentum: f64 => "Momentum at the start of the warmup.", pub clip_grad_norm: f64 => "Largest norm of all gradients together. 0 turns clipping off.",
        pub flip_lr: f32 => "Probability of mirroring an image, when its labels can be mirrored.",
        pub ema: bool => "Averages the weights and uses the average for validation and for the result. As in the detection trainer, the average of a model with trained weights spans about a quarter of the run. That of a fresh model starts close to the current weights and grows to the last 10,000 steps, because early weights would hold a short run back.",
        pub seed: u64 => "Seed of the shuffle and the mirroring.",
    }
}

impl_default!(TaskTrainConfig {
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
});

impl TaskTrainConfig {
    short_fns! {
        pub(crate) fn check(&self, stride: u32) -> Result<()> => { check_train_grid(self.epochs, self.batch, self.nbs, self.imgsz, stride)?; config_error_if!(self.clip_grad_norm.is_nan() || self.clip_grad_norm < 0.0, "clip_grad_norm must be 0 or more, got {}", self.clip_grad_norm); Ok(()) } => "Checks the settings for a model with this largest stride.";
        pub(crate) fn loader(&self) -> TaskLoaderConfig => TaskLoaderConfig { batch_size: self.batch, imgsz: self.imgsz, seed: self.seed, shuffle: true, flip_lr: self.flip_lr } => "Loader settings for one shuffled training epoch.";
        pub(crate) fn recipe(&self, num_images: usize, mean: bool) -> Result<Recipe> => { config_error_if!(num_images == 0, "the training split has no images"); Ok(train_config_recipe!(self, num_images, mean)) } => "The optimizer and schedule for `num_images` images per epoch. With `mean`, a step follows the mean gradient of its images. Without, it follows their sum, which grows with the number of images, and so does the weight decay that competes with it.";
    }
}

/// Checks positive `epochs`/`batch`/`nbs` and stride-aligned `imgsz` for task/depth training configs.
pub(crate) fn check_train_grid(
    epochs: usize,
    batch: usize,
    nbs: usize,
    imgsz: u32,
    stride: u32,
) -> Result<()> {
    config_checks!(
        epochs == 0 || batch == 0 || nbs == 0 => "epochs, batch and nbs must be positive";
        imgsz == 0 || !imgsz.is_multiple_of(stride) => "imgsz {imgsz} must be a positive multiple of {stride}";
    );
    Ok(())
}

/// Builds a [`Recipe`] from a training config struct carrying the shared optimizer/schedule fields.
macro_rules! train_config_recipe {
    ($cfg:expr, $num_images:expr, $mean:expr) => {{
        let cfg = $cfg;
        let accumulate = folo_nn::optim::accumulate_steps(cfg.nbs, cfg.batch);
        crate::task_head::Recipe {
            optimizer: if cfg.adamw {
                folo_nn::optim::OptimKind::AdamW
            } else {
                folo_nn::optim::OptimKind::Sgd
            },
            lr0: cfg.lr0,
            lrf: cfg.lrf,
            decay: folo_nn::DecayKind::Linear,
            momentum: cfg.momentum,
            weight_decay: if $mean {
                cfg.weight_decay
            } else {
                folo_nn::optim::effective_weight_decay(cfg.weight_decay, cfg.batch, accumulate, cfg.nbs)
            },
            epochs: cfg.epochs as u64,
            batches: ($num_images).div_ceil(cfg.batch),
            accumulate,
            warmup_epochs: cfg.warmup_epochs,
            warmup_bias_lr: cfg.warmup_bias_lr,
            warmup_momentum: cfg.warmup_momentum,
            clip_grad_norm: cfg.clip_grad_norm,
            ema: cfg.ema,
        }
    }};
}
pub(crate) use train_config_recipe;

pub_structs! {
    /// Means over one epoch.
    #[derive(Clone, Copy, Debug, PartialEq, Serialize)]
    pub struct EpochLoss {
        pub epoch: usize => "The epoch, from 0.",
        pub items: TaskLossItems => "Each loss term, averaged over the images.",
        pub lr: f64 => "Learning rate of the weights in the last step.",
    }
}

/// Trains a segmentation or pose model. It runs in `F32` on the model's device.
///
/// Extras of the detection trainer, such as mosaic, distillation or mixed precision, are not part of it.
pub struct TaskTrainer<M: TaskModel> {
    pub(super) stepper: Stepper<M>,
    loss: M::LossConfig,
    cfg: TaskTrainConfig,
    num_images: usize,
    unreadable: BTreeMap<usize, String>,
}

/// Shared [`Stepper`] delegate methods (`model`, `into_model`, `steps`, `unreadable`, `update`) for
/// [`TaskTrainer`], [`crate::semseg::SemSegTrainer`], and [`crate::depth::DepthTrainer`].
macro_rules! stepper_accessors {
    ($model:ty, $trainer:literal) => {
        crate::task_head::stepper_accessors!($model, $trainer, "");
    };
    ($model:ty, $trainer:literal, $update_extra:literal) => {
        #[doc = concat!(
            "The weights to use: the average when `ema` is on, else the model being trained. Both are in evaluation mode during and after [`",
            $trainer,
            "::fit`]; the model being trained is in training mode after a [`",
            $trainer,
            "::step`]."
        )]
        pub fn model(&self) -> &$model {
            self.stepper.best()
        }

        #[doc = concat!("Ends the training and returns the weights of [`", $trainer, "::model`], in evaluation mode.")]
        pub fn into_model(self) -> Result<$model> {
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

        #[doc = concat!(
            "Steps the optimizer with the gradients summed so far, if any. Fails when one is not finite. The gradients are then dropped, and the model is what it was before the first of their batches.",
            $update_extra
        )]
        pub fn update(&mut self) -> Result<()> {
            self.stepper.update()
        }
    };
}
pub(crate) use stepper_accessors;

short_fns! {
    pub(crate) fn check_train_len(have: usize, want: usize) -> Result<()> => if have != want { Err(Error::Dataset(format!("the trainer was made for {want} images, not {have}"))) } else { Ok(()) } => "Checks that a training split has the exact image count the trainer was initialized for.";
    pub(crate) fn check_val_classes(train: &[String], val: Option<&[String]>) -> Result<()> => if val.is_some_and(|v| v != train) { Err(Error::Dataset("the training and validation splits have different class names".into())) } else { Ok(()) } => "Checks that an optional validation split uses the same class names as the training split.";
    pub(crate) fn check_dataset_classes(empty: bool, have: usize, want: usize) -> Result<()> => if empty { Err(Error::Dataset("the dataset has no images".into())) } else if have != want { Err(Error::Dataset(format!("the dataset has {have} classes, the model {want}"))) } else { Ok(()) } => "Checks that a dataset is non-empty and matches `want` classes.";
    pub(crate) fn check_dataset<M: TaskModel>(model: &M, data: &dyn TaskDataset<M::Label>) -> Result<()> => { model.check_layout(data.layout())?; check_dataset_classes(data.is_empty(), data.class_names().len(), model.detector().num_classes()) } => "Checks that a dataset has images, and the classes and labels of a model.";
    pub(crate) fn check_detector(det: &Detector) -> Result<()> => if det.has_o2o() || det.head_mode() == HeadMode::O2o { Err(Error::Unsupported("segmentation and pose heads need a detector without a one-to-one branch (head = \"o2m\")".into())) } else { Ok(()) } => "Refuses detectors whose predictions the extra heads cannot follow.";
}

impl<M: TaskModel> TaskTrainer<M> {
    /// A trainer for `num_images` training images per epoch. The model takes over `cfg.imgsz` as its image size.
    pub fn new(mut model: M, loss: M::LossConfig, cfg: TaskTrainConfig, num_images: usize) -> Result<Self> {
        check_detector(model.detector())?;
        cfg.check(*model.detector().strides().iter().max().expect("three strides"))?;
        config_error_if!(model.detector().is_fused(), "a fused model cannot be trained");
        model.detector_mut().set_imgsz(cfg.imgsz);
        let stepper = Stepper::new(model, M::same_shape, &cfg.recipe(num_images, false)?)?;
        Ok(TaskTrainer { stepper, loss, cfg, num_images, unreadable: BTreeMap::new() })
    }

    stepper_accessors!(M, "TaskTrainer");

    /// One forward and backward pass. The optimizer steps once enough batches are summed.
    ///
    /// Fails when the loss, a gradient or a running statistic of a norm is not finite. After that, or any other error
    /// before the optimizer runs, the gradients summed so far are dropped, and the model is what it was after the last
    /// step of the optimizer, with its running statistics. A gradient that is not finite shows only when the optimizer
    /// steps.
    pub fn step(&mut self, batch: TaskBatch<M::Label>) -> Result<TaskLoss> {
        self.unreadable.extend(batch.unreadable.into_iter().map(|u| (u.index, u.reason)));
        let mut kept = None;
        self.stepper.step(|model| {
            let images = Tensor::from_vec(batch.images, batch.shape)?.to_device(model.detector().device())?;
            let loss = model.loss(&images, &batch.labels, &self.loss)?;
            let (value, terms) = (loss.total_value, loss.items);
            kept = Some(TaskLoss { total: loss.total.detach(), ..loss });
            Ok(BatchLoss { loss: loss.total, value, mean_of: None, terms })
        })?;
        Ok(kept.expect("a finished step had a loss"))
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
            check_dataset(&self.stepper.model, data)?;
        }
        check_train_len(train.len(), self.num_images)?;
        let classes = train.class_names();
        check_val_classes(classes, val.map(TaskDataset::class_names))?;
        self.stepper.configure(|m| Ok(m.detector_mut().set_classes(classes.to_vec())?))?;
        let loader = self.cfg.loader();
        for epoch in 0..self.cfg.epochs {
            let mut items = TaskLossItems::default();
            for batch in epoch_batches(train, &loader, epoch)? {
                let batch = batch?;
                let share = batch.shape[0] as f32 / train.len() as f32;
                items.add_scaled(&self.step(batch)?.items, share);
            }
            self.update()?;
            // The next step switches back.
            self.stepper.model.eval();
            let report =
                val.map(|val| self.model().validate(val, self.cfg.imgsz, self.cfg.batch)).transpose()?;
            let lr = self.stepper.lr();
            if !on_epoch(&EpochLoss { epoch, items, lr }, self.model(), report.as_ref())? {
                break;
            }
        }
        Ok(())
    }
}

/// Prepares `images` under `no_grad` for `detector` and invokes `run(input, letterboxes)`, returning empty on empty input.
pub(crate) fn predict_batch<T>(
    images: &[Image],
    size: InputSize,
    detector: &Detector,
    run: impl FnOnce(Tensor, Vec<Letterbox>) -> Result<Vec<T>>,
) -> Result<Vec<T>> {
    if images.is_empty() {
        return Ok(Vec::new());
    }
    let _g = no_grad();
    let (input, letterboxes) = network_input(images, size, detector)?;
    run(input, letterboxes)
}

/// Decodes `len` samples batch by batch, in order. Leaves out those that cannot be read and returns them, but fails
/// when that is all of them.
pub(crate) fn read_batches<S: Send>(
    len: usize,
    get: impl Fn(usize) -> folo_data::Result<S> + Sync,
    batch: usize,
    mut f: impl FnMut(Vec<S>) -> Result<()>,
) -> Result<Vec<Unreadable>> {
    let batch = batch.max(1);
    let mut unreadable = Vec::new();
    for start in (0..len).step_by(batch) {
        let range = start..(start + batch).min(len);
        let read: Vec<_> = range.into_par_iter().map(|i| (i, get(i))).collect();
        let mut samples = Vec::with_capacity(read.len());
        for (index, sample) in read {
            match sample {
                Ok(s) => samples.push(s),
                Err(e) if unreadable.len() + 1 == len => return Err(e.into()),
                Err(e) => unreadable.push(Unreadable { index, reason: e.to_string() }),
            }
        }
        if !samples.is_empty() {
            f(samples)?;
        }
    }
    Ok(unreadable)
}

/// [`read_batches`] of a dataset, with the images and the labels apart.
pub(crate) fn for_each_batch<L: TaskLabel>(
    data: &dyn TaskDataset<L>,
    batch: usize,
    mut f: impl FnMut(&[Image], &[Vec<L>]) -> Result<()>,
) -> Result<Vec<Unreadable>> {
    let get = |i| data.get(i);
    read_batches(data.len(), get, batch, |samples| {
        let (images, labels): (Vec<_>, Vec<_>) = samples.into_iter().map(|s| (s.image, s.labels)).unzip();
        f(&images, &labels)
    })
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
