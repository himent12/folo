//! The part of a training loop that does not depend on the task: summed gradients, clipping, the optimizer, its
//! schedule and the weight average.

use folo_core::{DType, Tensor, no_grad};
use folo_nn::optim::{
    AdamW, GradAccumulator, OptimKind, Optimizer, Sgd, StandardGroups, accumulate_steps,
    effective_weight_decay,
};
use folo_nn::{DecayKind, LrSchedule, ModelEma, Module, RunningStats, ema_for_run};

use super::TaskTrainConfig;
use crate::error::{Error, Result};

/// Part of the run that the weight average spans, as in the detection trainer.
const EMA_FRACTION: f64 = 0.25;

/// How the gradients of the images in an optimizer step are combined.
#[derive(Clone, Copy, PartialEq)]
pub(crate) enum Combine {
    /// They grow with the number of images, and so does the weight decay that competes with them.
    Sum,
    Mean,
}

/// A model in training with its optimizer.
pub(crate) struct Stepper<M: Module> {
    /// The model being trained.
    pub model: M,
    ema: Option<ModelEma<M>>,
    opt: Box<dyn Optimizer>,
    sched: LrSchedule,
    acc: GradAccumulator,
    /// A copy of the model's running statistics, from the last [`Stepper::save_stats`].
    stats: RunningStats,
    accumulate: usize,
    clip: f64,
}

impl<M: Module> Stepper<M> {
    /// Optimizes `model` over `num_images` images per epoch. `average` is a model of the same shape, which holds the
    /// weight average when `cfg.ema` is on. `combine` says what the caller passes to [`Stepper::update`].
    pub fn new(
        model: M,
        average: impl FnOnce(&M) -> Result<M>,
        cfg: &TaskTrainConfig,
        num_images: usize,
        combine: Combine,
    ) -> Result<Self> {
        config_error_if!(num_images == 0, "the training split has no images");
        config_error_if!(
            model.parameters().iter().any(|p| p.dtype() != DType::F32),
            "training needs an F32 model: convert it with to_dtype first"
        );
        let accumulate = accumulate_steps(cfg.nbs, cfg.batch);
        let steps = num_images.div_ceil(cfg.batch).div_ceil(accumulate) as u64;
        let wd = match combine {
            Combine::Sum => effective_weight_decay(cfg.weight_decay, cfg.batch, accumulate, cfg.nbs),
            Combine::Mean => cfg.weight_decay,
        };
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
            Some(ModelEma::with_params(average(&model)?, &model, decay, tau)?)
        } else {
            None
        };
        let acc = GradAccumulator::new(&model.parameters());
        let stats = RunningStats::capture(&model)?;
        Ok(Stepper { model, ema, opt, sched, acc, stats, accumulate, clip: cfg.clip_grad_norm })
    }

    /// The weights to use: the average when there is one, else the model being trained.
    pub fn best(&self) -> &M {
        self.ema.as_ref().map_or(&self.model, ModelEma::module)
    }

    /// Ends the training and returns the weights of [`Stepper::best`], in evaluation mode.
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

    /// Changes the settings of both models, not their weights.
    pub fn configure(&mut self, f: impl Fn(&mut M) -> Result<()>) -> Result<()> {
        f(&mut self.model)?;
        self.ema.as_mut().map_or(Ok(()), |ema| ema.with_module_mut(&f))
    }

    /// Optimizer steps so far.
    pub fn steps(&self) -> u64 {
        self.opt.step_count()
    }

    /// Learning rate of the weights in the last step.
    pub fn lr(&self) -> f64 {
        self.opt.groups()[0].lr
    }

    /// Remembers the running statistics of the norms, which a forward pass in training mode changes.
    pub fn save_stats(&mut self) -> Result<()> {
        Ok(self.stats.recapture()?)
    }

    /// Whether the running statistics are finite. A finite loss does not mean that: a norm whose variance overflows
    /// gives zeros.
    pub fn stats_finite(&self) -> Result<bool> {
        Ok(self.stats.all_finite_live()?)
    }

    /// Puts back what the last [`Stepper::save_stats`] saw, for a batch that turned out to be unusable.
    pub fn restore_stats(&self) -> Result<()> {
        Ok(self.stats.restore()?)
    }

    /// Adds the gradients of a loss to those summed so far. Returns whether enough batches are summed for a step.
    pub fn backward(&mut self, loss: &Tensor) -> Result<bool> {
        self.acc.add_owned(loss.backward()?)?;
        Ok(self.acc.passes() >= self.accumulate)
    }

    /// Drops the gradients summed so far, and says what was not finite.
    pub fn diverged(&mut self, what: &str) -> Error {
        self.acc.zero();
        Error::Failed(format!("{what} after {} optimizer steps: lower lr0", self.steps()))
    }

    /// Steps the optimizer with `scale` times the gradients summed so far, if any. Fails when one is not finite,
    /// without changing the weights and dropping the gradients.
    pub fn update(&mut self, scale: f32) -> Result<()> {
        if self.acc.passes() == 0 {
            return Ok(());
        }
        if !self.acc.unscale_clip(scale, self.clip)? {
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
}
