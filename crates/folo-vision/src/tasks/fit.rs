//! The training loop the task models share: optimizer, learning-rate schedule, gradient accumulation and clipping, and
//! weight averaging.

use folo_core::{Device, Tensor};
use folo_nn::optim::{AdamW, GradAccumulator, MuSgd, OptimKind, Optimizer, Sgd, StandardGroups};
use folo_nn::{DecayKind, LrSchedule, ModelEma, Module, ema_for_run};
use serde::{Deserialize, Serialize};

use crate::error::{Error, Result};

/// Share of a run's updates the averaged weights remember, as in the detection trainer.
const EMA_RUN_FRACTION: f64 = 0.25;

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
    /// Keep an exponential moving average of the weights, and use it for validation and the result.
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
    pub(crate) model: M,
    pub(crate) cfg: FitConfig,
    ema: Option<ModelEma<M>>,
    opt: Box<dyn Optimizer>,
    acc: GradAccumulator,
    sched: LrSchedule,
    accumulate: usize,
    /// Images of the mean losses since the last update.
    images: usize,
    epoch: u32,
}

impl<M: Module> Fitter<M> {
    /// Trains `model` where it is. `shadow` builds a second model of the same shape for the averaged weights.
    /// `batches` is the number of batches of `batch` images in an epoch.
    pub(crate) fn new(
        model: M,
        device: Device,
        shadow: impl FnOnce(&M) -> folo_nn::Result<M>,
        cfg: FitConfig,
        batch: usize,
        batches: usize,
    ) -> Result<Self> {
        cfg.validate()?;
        config_error_if!(batch == 0 || batches == 0, "the training set gives no batches");
        let accumulate = ((cfg.nominal_batch as f64 / batch as f64).round() as usize).clamp(1, batches);
        let decay = cfg.weight_decay * (batch * accumulate) as f64 / cfg.nominal_batch.max(batch) as f64;
        let groups = StandardGroups::from_module(&model).into_groups(cfg.lr0, cfg.momentum, decay);
        let opt: Box<dyn Optimizer> = match cfg.optimizer {
            OptimKind::Sgd => Box::new(Sgd::new(groups)?),
            OptimKind::AdamW => Box::new(AdamW::new(groups)?),
            OptimKind::MuSgd => Box::new(MuSgd::new(groups)?),
        };
        let (epochs, steps) = (cfg.epochs as u64, batches.div_ceil(accumulate) as u64);
        let kind = if cfg.cosine { DecayKind::Cosine } else { DecayKind::Linear };
        let bias_lr = if cfg.optimizer == OptimKind::AdamW { 0.0 } else { cfg.warmup_bias_lr };
        let sched = LrSchedule::new(kind, epochs, steps, cfg.lrf, cfg.warmup_epochs, bias_lr, 0.8)?;
        let ema = if cfg.ema {
            let mut twin = shadow(&model)?;
            twin.to_device(device)?;
            let (d, tau) = ema_for_run(epochs * steps, EMA_RUN_FRACTION);
            Some(ModelEma::with_params(twin, &model, d, tau)?)
        } else {
            None
        };
        let acc = GradAccumulator::new(&model.parameters());
        model.train();
        Ok(Fitter { model, cfg, ema, opt, acc, sched, accumulate, images: 0, epoch: 0 })
    }

    /// Adds the gradients of `loss`, a sum over images, and updates the weights when enough batches have been summed.
    /// `value` is the loss's value; one that is not finite stops the run before it reaches the weights. A batch that
    /// is refused leaves no trace in later updates.
    pub(crate) fn backward(&mut self, loss: Tensor, value: f32) -> Result<()> {
        self.add(loss, value, 0)
    }

    /// [`Fitter::backward`] for the mean loss of `images` images. The update is the mean gradient of all its images,
    /// however many batches they come in, and also when an epoch ends before the update is full.
    pub(crate) fn backward_mean(&mut self, loss: Tensor, value: f32, images: usize) -> Result<()> {
        self.add(loss.mul_scalar(images as f32)?, value, images)
    }

    fn add(&mut self, loss: Tensor, value: f32, images: usize) -> Result<()> {
        if !value.is_finite() {
            return Err(Error::Failed(format!("the loss became {value}; try a lower learning rate")));
        }
        self.acc.add_owned(loss.backward_consuming()?)?;
        self.images += images;
        if self.acc.passes() >= self.accumulate { self.update() } else { Ok(()) }
    }

    fn update(&mut self) -> Result<()> {
        let share = 1.0 / std::mem::take(&mut self.images).max(1) as f32;
        // Unlike `clip_grad_norm`, this also sees a gradient that is not finite on a GPU.
        if !self.acc.unscale_clip(share, self.cfg.clip_grad_norm)? {
            self.acc.zero();
            return Err(Error::Failed("a gradient is not finite; try a lower learning rate".into()));
        }
        self.sched.apply(&mut *self.opt);
        self.opt.step(&self.acc)?;
        self.sched.advance();
        self.acc.zero();
        if let Some(ema) = &mut self.ema {
            ema.update(&self.model)?;
        }
        Ok(())
    }

    /// Ends an epoch: applies gradients still waiting, and counts it.
    pub(crate) fn end_epoch(&mut self) -> Result<()> {
        if self.acc.passes() > 0 {
            self.update()?;
        }
        self.epoch += 1;
        Ok(())
    }

    /// Applies `set` with the training image size to the model and its averaged copy, for the saved file.
    pub(crate) fn set_imgsz(&mut self, imgsz: u32, set: fn(&mut M, u32)) {
        set(&mut self.model, imgsz);
        if let Some(ema) = &mut self.ema {
            ema.with_module_mut(|m| set(m, imgsz));
        }
    }

    /// Finished epochs.
    pub(crate) fn epoch(&self) -> u32 {
        self.epoch
    }

    /// The model to validate and save: the averaged one, if there is one. Runs `f` on it in evaluation mode and puts
    /// the trained model back in training mode.
    pub(crate) fn evaluate<R>(&self, f: impl FnOnce(&M) -> Result<R>) -> Result<R> {
        if let Some(ema) = &self.ema {
            return f(ema.module());
        }
        self.model.eval();
        let out = f(&self.model);
        self.model.train();
        out
    }

    /// The averaged weights in the trained model, in evaluation mode.
    pub(crate) fn into_model(self) -> Result<M> {
        if let Some(ema) = &self.ema {
            crate::model::copy_named_tensors(ema.module(), &self.model, "Fitter::into_model", false)?;
        }
        self.model.eval();
        Ok(self.model)
    }
}

#[cfg(test)]
mod tests {
    use folo_core::rng::Rng;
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
        Fitter::new(model, device, |_| unreachable!("no averaging"), cfg, 1, 4).unwrap()
    }

    /// A loss whose gradient by the weights is `g`.
    fn loss(f: &Fitter<Linear>, g: [f32; 2]) -> Tensor {
        let w = &f.model.weight;
        let g = Tensor::from_vec(g.to_vec(), w.dims()).unwrap().to_device(w.device()).unwrap();
        w.mul(&g).unwrap().sum_all().unwrap()
    }

    fn assert_step(before: &[f32], after: &[f32], want: [f32; 2]) {
        for ((b, a), w) in before.iter().zip(after).zip(want) {
            assert!((b - a - w).abs() < 1e-4, "{before:?} -> {after:?}, not {want:?}");
        }
    }

    #[test]
    fn updates_clip_the_gradient_and_stop_at_a_bad_one() {
        for device in [Some(Device::Cpu), test_gpu()].into_iter().flatten() {
            for (clip_grad_norm, step) in [(0.0, [3.0, 4.0]), (10.0, [0.6, 0.8])] {
                let mut f = fitter(device, clip_grad_norm);
                let before = f32v(&f.model.weight);
                f.backward(loss(&f, [30.0, 40.0]), 1.0).unwrap();
                let after = f32v(&f.model.weight);
                assert_step(&before, &after, step);
                // The loss's value looks fine, but its gradient is not.
                assert!(f.backward(loss(&f, [f32::INFINITY, 1.0]), 1.0).is_err(), "{device:?}");
                assert_eq!(f32v(&f.model.weight), after);
            }
        }
    }

    #[test]
    fn a_refused_batch_leaves_no_trace() {
        for device in [Some(Device::Cpu), test_gpu()].into_iter().flatten() {
            let mut f = fitter(device, 0.0);
            let before = f32v(&f.model.weight);
            let detached = folo_core::with_no_grad(|| loss(&f, [1.0, 1.0]));
            for (bad, value) in
                [(loss(&f, [1.0, 1.0]), f32::NAN), (detached, 1.0), (loss(&f, [f32::INFINITY, 1.0]), 1.0)]
            {
                assert!(f.backward_mean(bad, value, 5).is_err(), "{device:?}");
                assert_eq!(f32v(&f.model.weight), before);
            }
            f.backward_mean(loss(&f, [30.0, 40.0]), 1.0, 5).unwrap();
            assert_step(&before, &f32v(&f.model.weight), [3.0, 4.0]);
        }
    }
}
