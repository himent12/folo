//! The part of a training loop that does not depend on the task: summed gradients, clipping, the optimizer, its
//! schedule, the weight average, and what a batch that cannot be used leaves behind, which is nothing.

use std::fmt::Debug;

use folo_core::{DType, Tensor};
use folo_nn::optim::{AdamW, GradAccumulator, MuSgd, OptimKind, Optimizer, Sgd, StandardGroups};
use folo_nn::{DecayKind, LrSchedule, ModelEma, Module, RunningStats};

use crate::error::{Error, Result};
use crate::model::copy_named_tensors;
use crate::train::TrainConfig;

/// The optimizer, its schedule and the weight average of a run.
pub(crate) struct Recipe {
    pub optimizer: OptimKind,
    pub lr0: f64,
    /// The last learning rate as a fraction of `lr0`.
    pub lrf: f64,
    pub decay: DecayKind,
    pub momentum: f64,
    /// Weight decay in proportion to the gradients of a step, which may be a sum over images or their mean.
    pub weight_decay: f64,
    pub epochs: u64,
    /// Batches in an epoch.
    pub batches: usize,
    /// Batches whose gradients make a step.
    pub accumulate: usize,
    pub warmup_epochs: f64,
    pub warmup_bias_lr: f64,
    pub warmup_momentum: f64,
    /// Largest norm of all gradients together, or 0 for no limit.
    pub clip_grad_norm: f64,
    /// Whether to average the weights.
    pub ema: bool,
}

/// The loss of a batch.
pub(crate) struct BatchLoss<T> {
    pub loss: Tensor,
    /// The value of `loss`, or a multiple of it. A batch is refused when this is not finite.
    pub value: f32,
    /// The number of images when `loss` is their mean. The step then follows the mean gradient of all its images,
    /// however many batches they come in. `None` when `loss` is a sum over images, and so is the gradient of the step.
    pub mean_of: Option<usize>,
    /// What the caller wants to know about the loss.
    pub terms: T,
}

/// A model in training with its optimizer.
pub(crate) struct Stepper<M: Module> {
    /// The model being trained.
    pub model: M,
    ema: Option<ModelEma<M>>,
    opt: Box<dyn Optimizer>,
    sched: LrSchedule,
    acc: GradAccumulator,
    /// Images of the mean losses since the last step.
    images: usize,
    /// The running statistics of the norms from before the current batch.
    norms: RunningStats,
    accumulate: usize,
    clip: f64,
}

impl<M: Module> Stepper<M> {
    /// `average` makes a model of the same shape, which holds the weight average.
    pub fn new(model: M, average: impl FnOnce(&M) -> Result<M>, recipe: &Recipe) -> Result<Self> {
        config_error_if!(
            model.parameters().iter().any(|p| p.dtype() != DType::F32),
            "training needs an F32 model: convert it with to_dtype first"
        );
        let groups =
            StandardGroups::from_module(&model).into_groups(recipe.lr0, recipe.momentum, recipe.weight_decay);
        let opt: Box<dyn Optimizer> = match recipe.optimizer {
            OptimKind::Sgd => Box::new(Sgd::new(groups)?),
            OptimKind::AdamW => Box::new(AdamW::new(groups)?),
            OptimKind::MuSgd => Box::new(MuSgd::new(groups)?),
        };
        let steps = recipe.batches.div_ceil(recipe.accumulate) as u64;
        let sched = LrSchedule::new(
            recipe.decay,
            recipe.epochs,
            steps,
            recipe.lrf,
            recipe.warmup_epochs,
            recipe.warmup_bias_lr,
            recipe.warmup_momentum,
        )?;
        let ema = if recipe.ema {
            Some(weight_average(&model, average(&model)?, recipe.epochs * steps)?)
        } else {
            None
        };
        Ok(Stepper {
            ema,
            opt,
            sched,
            acc: GradAccumulator::new(&model.parameters()),
            images: 0,
            norms: RunningStats::capture(&model)?,
            accumulate: recipe.accumulate,
            clip: recipe.clip_grad_norm,
            model,
        })
    }

    /// The weights to use: the average when there is one, else the model being trained.
    pub fn best(&self) -> &M {
        self.ema.as_ref().map_or(&self.model, ModelEma::module)
    }

    /// Ends the training and returns the weights of [`Stepper::best`], in evaluation mode.
    pub fn into_model(self) -> Result<M> {
        if let Some(ema) = &self.ema {
            copy_named_tensors(ema.module(), &self.model, "Stepper::into_model", false)?;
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

    /// Learns from one batch: `forward` runs the model in training mode and returns the loss. The optimizer steps once
    /// the gradients of enough batches are summed.
    ///
    /// Fails when the loss, a gradient or a running statistic of a norm is not finite, or when `forward` does. The
    /// weights and the running statistics are then what they were before the batch, and the gradients summed so far are
    /// dropped.
    pub fn step<T: Debug>(&mut self, forward: impl FnOnce(&M) -> Result<BatchLoss<T>>) -> Result<T> {
        self.norms.recapture()?;
        let terms = self.try_step(forward);
        if terms.is_err() {
            self.drop_gradients();
            self.norms.restore()?;
        }
        terms
    }

    fn try_step<T: Debug>(&mut self, forward: impl FnOnce(&M) -> Result<BatchLoss<T>>) -> Result<T> {
        self.model.train();
        let BatchLoss { loss, value, mean_of, terms } = forward(&self.model)?;
        if !value.is_finite() {
            return Err(self.diverged(&format!("the loss is not finite ({terms:?})")));
        }
        // The loss does not show this: a norm whose variance overflows gives zeros.
        if !self.norms.all_finite_live()? {
            return Err(self.diverged("the running statistics of a norm are not finite"));
        }
        let loss = match mean_of {
            Some(images) => loss.mul_scalar(images as f32)?,
            None => loss,
        };
        self.acc.add_owned(loss.backward_consuming()?)?;
        self.images += mean_of.unwrap_or(0);
        if self.acc.passes() >= self.accumulate {
            self.update()?;
        }
        Ok(terms)
    }

    /// Steps the optimizer with the gradients summed so far, if any. Fails when one is not finite. The weights then stay
    /// as they are, and the gradients are dropped.
    pub fn update(&mut self) -> Result<()> {
        if self.acc.passes() == 0 {
            return Ok(());
        }
        let share = 1.0 / self.images.max(1) as f32;
        // Unlike `clip_grad_norm`, this also sees a gradient that is not finite on a GPU.
        let finite = self.acc.unscale_clip(share, self.clip)?;
        if finite {
            self.sched.apply(self.opt.as_mut());
            self.opt.step(&self.acc)?;
            self.sched.advance();
        }
        self.drop_gradients();
        if !finite {
            return Err(self.diverged("a gradient is not finite"));
        }
        if let Some(ema) = &mut self.ema {
            ema.update(&self.model)?;
        }
        Ok(())
    }

    fn drop_gradients(&mut self) {
        self.acc.zero();
        self.images = 0;
    }

    fn diverged(&self, what: &str) -> Error {
        Error::Failed(format!("{what} after {} optimizer steps: lower lr0", self.steps()))
    }
}

/// The average of the weights of `model` over a run of `steps` optimizer steps, in `average`, a model of the same shape.
/// How much of the run it spans depends on where the weights come from, as in the detection trainer.
pub(crate) fn weight_average<M: Module>(model: &M, average: M, steps: u64) -> Result<ModelEma<M>> {
    let rule = TrainConfig { transfer: is_trained(model)?, ..TrainConfig::default() };
    let (decay, tau) = rule.ema_params(steps);
    Ok(ModelEma::with_params(average, model, decay, tau)?)
}

/// Whether a model has been trained before, in whole or in part: the running means of fresh norms are zero.
fn is_trained(model: &dyn Module) -> Result<bool> {
    for t in model.named_tensors().iter().filter(|t| t.name.ends_with("running_mean")) {
        if t.tensor.to_vec::<f32>()?.iter().any(|v| *v != 0.0) {
            return Ok(true);
        }
    }
    Ok(false)
}

#[cfg(test)]
mod tests {
    use folo_nn::{BatchNorm2d, EMA_DECAY, EMA_TAU, Forward};

    use super::*;
    use crate::test_util::f32v;

    /// A norm in training, with a step for every two batches. It comes from a run when its running mean is not zero.
    fn stepper(running_mean: f32, epochs: u64) -> Stepper<BatchNorm2d> {
        let mut model = BatchNorm2d::new(2);
        model.running_mean = Tensor::full([2], running_mean);
        let recipe = Recipe {
            optimizer: OptimKind::Sgd,
            lr0: 0.1,
            lrf: 1.0,
            decay: DecayKind::Linear,
            momentum: 0.0,
            weight_decay: 0.0,
            epochs,
            batches: 8,
            accumulate: 2,
            warmup_epochs: 0.0,
            warmup_bias_lr: 0.0,
            warmup_momentum: 0.0,
            clip_grad_norm: 0.0,
            ema: true,
        };
        Stepper::new(model, |_| Ok(BatchNorm2d::new(2)), &recipe).unwrap()
    }

    #[test]
    fn the_average_spans_a_part_of_the_run_only_for_trained_weights() {
        let window = |s: Stepper<BatchNorm2d>| {
            let c = s.ema.unwrap().contract();
            (c.decay, c.tau)
        };
        // 400 steps from scratch are too few to forget the first weights.
        assert_eq!(window(stepper(0.0, 100)), (EMA_DECAY, EMA_TAU));
        assert_eq!(window(stepper(0.1, 100)), (0.99, 20.0));
        assert_eq!(window(stepper(0.1, 10_000)), (EMA_DECAY, EMA_TAU));
    }

    #[test]
    fn a_batch_that_fails_leaves_no_trace_in_either_model() {
        let state = |m: &BatchNorm2d| m.named_tensors().iter().map(|t| f32v(&t.tensor)).collect::<Vec<_>>();
        // The values of a batch, the value said to be that of its loss, and whether the task itself fails.
        let run = |s: &mut Stepper<BatchNorm2d>, x: [f32; 4], value: f32, fails: bool| {
            s.step(|m| {
                let y = m.forward(&Tensor::from_vec(x.to_vec(), [2, 2, 1, 1])?)?;
                config_error_if!(fails, "the task failed");
                // Not the plain sum, which a norm makes constant.
                let loss = y.mul(&Tensor::from_vec(vec![1.0, 2.0, 3.0, 5.0], [2, 2, 1, 1])?)?.sum_all()?;
                Ok(BatchLoss { loss, value, mean_of: None, terms: value })
            })
        };
        let good = [0.1, 0.2, 0.4, 0.3];
        let mut clean = stepper(0.0, 100);
        run(&mut clean, good, 1.0, false).unwrap();
        run(&mut clean, good, 1.0, false).unwrap();
        for (x, value, fails, why) in [
            (good, f32::INFINITY, false, "the loss is not finite (inf) after 0"),
            ([1e25, 0.2, 0.4, 0.3], 1.0, false, "running statistics of a norm"),
            (good, 1.0, true, "the task failed"),
        ] {
            let mut s = stepper(0.0, 100);
            let start = state(&s.model);
            let e = run(&mut s, x, value, fails).unwrap_err().to_string();
            assert!(e.contains(why), "{e}");
            assert_eq!(state(&s.model), start, "{why}");
            // In the middle of a step, it takes the gradients of the batch before it along.
            run(&mut s, good, 1.0, false).unwrap();
            let before = state(&s.model);
            run(&mut s, x, value, fails).unwrap_err();
            assert_eq!(state(&s.model), before, "{why}");
            s.update().unwrap();
            assert_eq!((s.steps(), state(&s.model)), (0, before), "{why}");
        }
        // After a bad first batch, a run goes on like one that never saw it.
        let mut s = stepper(0.0, 100);
        run(&mut s, [f32::NAN; 4], f32::NAN, false).unwrap_err();
        run(&mut s, good, 1.0, false).unwrap();
        run(&mut s, good, 1.0, false).unwrap();
        assert_eq!((s.steps(), state(&s.model)), (1, state(&clean.model)));
        assert_eq!(state(s.best()), state(clean.best()));
    }
}
