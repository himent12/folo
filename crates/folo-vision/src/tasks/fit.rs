//! The training settings of the classification and oriented-box models, and the setup of a run. Their trainers have the
//! loops over epochs and batches, and the optimizer steps are those of [`crate::task_head`].

use std::fmt::Debug;

use folo_nn::optim::OptimKind;
use folo_nn::{DecayKind, Module};
use serde::{Deserialize, Serialize};

use crate::error::Result;
use crate::task_head::{BatchLoss, Recipe, Stepper};

/// Optimizer and schedule settings of a classification or OBB training run. The defaults are the detection trainer's.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct FitConfig {
    /// Passes over the training set.
    pub epochs: u32,
    /// Update rule. AdamW needs a smaller `lr0`, about 0.001.
    pub optimizer: OptimKind,
    /// Learning rate after warmup.
    pub lr0: f64,
    /// Final learning rate as a fraction of `lr0`.
    pub lrf: f64,
    /// Cosine decay instead of linear.
    pub cosine: bool,
    /// Momentum (β₁ of AdamW).
    pub momentum: f64,
    /// Weight decay of the convolution and linear weights, for a batch of `nominal_batch`.
    pub weight_decay: f64,
    /// Length of the warmup, in epochs.
    pub warmup_epochs: f64,
    /// Learning rate of the biases when warmup starts.
    pub warmup_bias_lr: f64,
    /// Gradients of smaller batches are summed until about this many images have been seen (0 = update every batch).
    pub nominal_batch: usize,
    /// Largest global gradient norm (0 = no limit).
    pub clip_grad_norm: f64,
    /// Keep an exponential moving average of the weights, and use it for validation and the result. It spans about a
    /// quarter of the run for a model with trained weights, and stays closer to the current weights for a fresh one, as
    /// in the detection trainer.
    pub ema: bool,
}

impl Default for FitConfig {
    fn default() -> Self {
        FitConfig {
            epochs: 100,
            optimizer: OptimKind::MuSgd,
            lr0: 0.01,
            lrf: 0.01,
            cosine: false,
            momentum: 0.937,
            weight_decay: 5e-4,
            warmup_epochs: 3.0,
            warmup_bias_lr: 0.1,
            nominal_batch: 64,
            clip_grad_norm: 10.0,
            ema: true,
        }
    }
}

impl FitConfig {
    fn validate(&self) -> Result<()> {
        config_error_if!(self.epochs == 0, "epochs must be at least 1");
        for (name, v) in [("lr0", self.lr0), ("lrf", self.lrf)] {
            config_error_if!(!(v.is_finite() && v > 0.0), "{name} must be positive, got {v}");
        }
        for (name, v) in [
            ("weight_decay", self.weight_decay),
            ("warmup_epochs", self.warmup_epochs),
            ("warmup_bias_lr", self.warmup_bias_lr),
            ("clip_grad_norm", self.clip_grad_norm),
        ] {
            config_error_if!(!(v.is_finite() && v >= 0.0), "{name} must not be negative, got {v}");
        }
        config_error_if!(!(0.0..1.0).contains(&self.momentum), "momentum must be in [0, 1)");
        Ok(())
    }
}

/// A model in training.
pub(crate) struct Fitter<M: Module> {
    stepper: Stepper<M>,
    pub(crate) cfg: FitConfig,
    epoch: u32,
}

impl<M: Module> Fitter<M> {
    /// Trains `model` where it is. `shadow` builds a second model of the same shape for the averaged weights.
    /// `batches` is the number of batches of `batch` images in an epoch.
    pub(crate) fn new(
        model: M,
        shadow: impl FnOnce(&M) -> folo_nn::Result<M>,
        cfg: FitConfig,
        batch: usize,
        batches: usize,
    ) -> Result<Self> {
        cfg.validate()?;
        config_error_if!(batch == 0 || batches == 0, "the training set gives no batches");
        let accumulate = ((cfg.nominal_batch as f64 / batch as f64).round() as usize).clamp(1, batches);
        let recipe = Recipe {
            optimizer: cfg.optimizer,
            lr0: cfg.lr0,
            lrf: cfg.lrf,
            decay: if cfg.cosine { DecayKind::Cosine } else { DecayKind::Linear },
            momentum: cfg.momentum,
            weight_decay: cfg.weight_decay * (batch * accumulate) as f64
                / cfg.nominal_batch.max(batch) as f64,
            epochs: cfg.epochs as u64,
            batches,
            accumulate,
            warmup_epochs: cfg.warmup_epochs,
            warmup_bias_lr: if cfg.optimizer == OptimKind::AdamW { 0.0 } else { cfg.warmup_bias_lr },
            warmup_momentum: 0.8,
            clip_grad_norm: cfg.clip_grad_norm,
            ema: cfg.ema,
        };
        let stepper = Stepper::new(model, |m| Ok(shadow(m)?), &recipe)?;
        stepper.model.train();
        Ok(Fitter { stepper, cfg, epoch: 0 })
    }

    /// The model being trained.
    pub(crate) fn model(&self) -> &M {
        &self.stepper.model
    }

    /// Learns from one batch, as [`Stepper::step`] does.
    pub(crate) fn step<T: Debug>(&mut self, forward: impl FnOnce(&M) -> Result<BatchLoss<T>>) -> Result<T> {
        self.stepper.step(forward)
    }

    /// Ends an epoch: applies gradients still waiting, and counts it.
    pub(crate) fn end_epoch(&mut self) -> Result<()> {
        self.stepper.update()?;
        self.epoch += 1;
        Ok(())
    }

    /// Applies `set` with the training image size to the model and its averaged copy, for the saved file.
    pub(crate) fn set_imgsz(&mut self, imgsz: u32, set: fn(&mut M, u32)) -> Result<()> {
        self.stepper.configure(|m| {
            set(m, imgsz);
            Ok(())
        })
    }

    /// Finished epochs.
    pub(crate) fn epoch(&self) -> u32 {
        self.epoch
    }

    /// The model to validate and save: the averaged one, if there is one. Runs `f` on it in evaluation mode and puts
    /// the trained model back in training mode.
    pub(crate) fn evaluate<R>(&self, f: impl FnOnce(&M) -> Result<R>) -> Result<R> {
        self.model().eval();
        let out = f(self.stepper.best());
        self.model().train();
        out
    }

    /// The averaged weights in the trained model, in evaluation mode.
    pub(crate) fn into_model(self) -> Result<M> {
        self.stepper.into_model()
    }
}

/// Checks that a model and dataset agree on class count.
pub(crate) fn check_class_count(ours: usize, theirs: usize) -> Result<()> {
    if ours != theirs {
        return Err(crate::error::Error::Dataset(format!(
            "the model has {ours} classes and the dataset {theirs}"
        )));
    }
    Ok(())
}

/// Shared [`Fitter`] delegate methods (`model`, `end_epoch`, `with_averaged`, `fit`, `into_model`) for
/// [`crate::classify::ClassifyTrainer`] and [`crate::obb::ObbTrainer`].
macro_rules! fitter_accessors {
    ($trainer:literal, $model:ty, $loader:ty, $report:ident) => {
        /// The model being trained.
        pub fn model(&self) -> &$model {
            self.fitter.model()
        }

        #[doc = concat!(
            "Ends an epoch of [`", $trainer, "::train_step`]s: learns from the batches that still wait for more, and counts the epoch. [`",
            $trainer, "::train_epoch`] and [`", $trainer, "::fit`] do this themselves."
        )]
        pub fn end_epoch(&mut self) -> Result<()> {
            self.fitter.end_epoch()
        }

        #[doc = concat!(
            "Runs `f` on the model that [`",
            $trainer,
            "::into_model`] would give now, in evaluation mode: the averaged weights, ",
            "or the trained ones without averaging. To save or test it during a run."
        )]
        pub fn with_averaged<R>(&self, f: impl FnOnce(&$model) -> Result<R>) -> Result<R> {
            self.fitter.evaluate(f)
        }

        /// Trains the remaining epochs, validating after each when `val` is given, and calls `on_epoch` with the results.
        pub fn fit(
            &mut self,
            train: &$loader,
            val: Option<&$loader>,
            mut on_epoch: impl FnMut(&$report),
        ) -> Result<()> {
            while self.fitter.epoch() < self.fitter.cfg.epochs {
                let epoch = self.fitter.epoch();
                let loss = self.train_epoch(train)?;
                let val = val.map(|v| self.validate(v)).transpose()?;
                on_epoch(&$report { epoch, loss, val });
            }
            Ok(())
        }

        /// The trained model in evaluation mode, with the averaged weights when averaging was on.
        pub fn into_model(self) -> Result<$model> {
            self.fitter.into_model()
        }
    };
}
pub(crate) use fitter_accessors;

#[cfg(test)]
mod tests {
    use folo_core::rng::Rng;
    use folo_core::{Device, Tensor};
    use folo_nn::Linear;

    use super::*;
    use crate::test_util::{f32v, test_gpu};

    /// One SGD step of size 0.1 per batch.
    fn fitter(device: Device, clip_grad_norm: f64) -> Fitter<Linear> {
        let mut model = Linear::new(2, 1, true, &mut Rng::seed(0));
        Module::to_device(&mut model, device).unwrap();
        let cfg = FitConfig {
            optimizer: OptimKind::Sgd,
            lr0: 0.1,
            lrf: 1.0,
            momentum: 0.0,
            weight_decay: 0.0,
            warmup_epochs: 0.0,
            nominal_batch: 1,
            clip_grad_norm,
            ema: false,
            ..FitConfig::default()
        };
        Fitter::new(model, |_| unreachable!("no averaging"), cfg, 1, 4).unwrap()
    }

    /// A loss whose gradient by the weights is `g`.
    fn loss(model: &Linear, g: [f32; 2]) -> Tensor {
        let w = &model.weight;
        let g = Tensor::from_vec(g.to_vec(), w.dims()).unwrap().to_device(w.device()).unwrap();
        w.mul(&g).unwrap().sum_all().unwrap()
    }

    /// A step on [`loss`], which is said to be `value`.
    fn step(f: &mut Fitter<Linear>, g: [f32; 2], value: f32, mean_of: Option<usize>) -> Result<()> {
        f.step(|model| Ok(BatchLoss { loss: loss(model, g), value, mean_of, terms: () }))
    }

    fn assert_step(before: &[f32], after: &[f32], want: [f32; 2]) {
        for ((b, a), w) in before.iter().zip(after).zip(want) {
            assert!((b - a - w).abs() < 1e-4, "{before:?} -> {after:?}, not {want:?}");
        }
    }

    #[test]
    fn updates_clip_the_gradient_and_stop_at_a_bad_one() {
        for device in [Some(Device::Cpu), test_gpu()].into_iter().flatten() {
            for (clip_grad_norm, moved) in [(0.0, [3.0, 4.0]), (10.0, [0.6, 0.8])] {
                let mut f = fitter(device, clip_grad_norm);
                let before = f32v(&f.model().weight);
                step(&mut f, [30.0, 40.0], 1.0, None).unwrap();
                let after = f32v(&f.model().weight);
                assert_step(&before, &after, moved);
                // The loss's value looks fine, but its gradient is not.
                assert!(step(&mut f, [f32::INFINITY, 1.0], 1.0, None).is_err(), "{device:?}");
                assert_eq!(f32v(&f.model().weight), after);
            }
        }
    }

    #[test]
    fn a_refused_batch_leaves_no_trace() {
        for device in [Some(Device::Cpu), test_gpu()].into_iter().flatten() {
            let mut f = fitter(device, 0.0);
            let before = f32v(&f.model().weight);
            assert!(step(&mut f, [1.0, 1.0], f32::NAN, Some(5)).is_err(), "{device:?}");
            assert!(step(&mut f, [f32::INFINITY, 1.0], 1.0, Some(5)).is_err(), "{device:?}");
            // A loss without gradients.
            assert!(
                folo_core::with_no_grad(|| step(&mut f, [1.0, 1.0], 1.0, Some(5))).is_err(),
                "{device:?}"
            );
            assert_eq!(f32v(&f.model().weight), before);
            step(&mut f, [30.0, 40.0], 1.0, Some(5)).unwrap();
            assert_step(&before, &f32v(&f.model().weight), [3.0, 4.0]);
        }
    }
}
