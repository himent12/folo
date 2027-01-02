//! The part of a training loop that does not depend on the task: summed gradients, clipping, the optimizer, its
//! schedule, the weight average, and what a batch that cannot be used leaves behind, which is nothing.

use std::fmt::Debug;

use folo_core::{DType, Tensor};
use folo_nn::optim::{AdamW, GradAccumulator, MuSgd, OptimKind, Optimizer, Sgd, StandardGroups};
use folo_nn::{DecayKind, LrSchedule, ModelEma, Module, RunningStats};

use crate::error::{Error, Result};
use crate::model::copy_named_tensors;
use crate::train::TrainConfig;

pub_structs! {
    /// The optimizer, its schedule and the weight average of a run.
    pub(crate) struct Recipe {
        pub optimizer: OptimKind => "Optimizer update rule.",
        pub lr0: f64 => "Initial learning rate.",
        pub lrf: f64 => "The last learning rate as a fraction of `lr0`.",
        pub decay: DecayKind => "Learning-rate decay curve.",
        pub momentum: f64 => "Momentum (or AdamW beta1).",
        pub weight_decay: f64 => "Weight decay in proportion to the gradients of a step, which may be a sum over images or their mean.",
        pub epochs: u64 => "Total training epochs.",
        pub batches: usize => "Batches in an epoch.",
        pub accumulate: usize => "Batches whose gradients make a step.",
        pub warmup_epochs: f64 => "Warmup duration in epochs.",
        pub warmup_bias_lr: f64 => "Initial bias learning rate during warmup.",
        pub warmup_momentum: f64 => "Initial momentum during warmup.",
        pub clip_grad_norm: f64 => "Largest norm of all gradients together, or 0 for no limit.",
        pub ema: bool => "Whether to average the weights.",
    }
}

crate::pub_structs! {
    /// The loss of a batch.
    pub(crate) struct BatchLoss<T> {
        pub loss: Tensor,
        pub value: f32 => "The value of `loss`, or a multiple of it. A batch is refused when this is not finite.",
        pub mean_of: Option<usize> => "The number of images when `loss` is their mean. The step then follows the mean gradient of all its images,\nhowever many batches they come in. When there are 0 in all of them, only the schedule moves on. `None` when `loss`\nis a sum over images, and so is the gradient of the step.",
        pub terms: T => "What the caller wants to know about the loss.",
    }

    /// A model in training with its optimizer.
    pub(crate) struct Stepper<M: Module> {
        pub model: M => "The model being trained.",
        ema: Option<ModelEma<M>>,
        opt: Box<dyn Optimizer>,
        sched: LrSchedule,
        acc: GradAccumulator,
        images: usize => "Images of the mean losses since the last step.",
        learns: bool => "Whether a batch since the last step had something to learn from.",
        norms: RunningStats => "The running statistics of the norms from before the batches whose gradients are summed.",
        accumulate: usize,
        clip: f64,
    }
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
            learns: false,
            norms: RunningStats::capture(&model)?,
            accumulate: recipe.accumulate,
            clip: recipe.clip_grad_norm,
            model,
        })
    }

    short_fns! {
        pub fn best(&self) -> &M => self.ema.as_ref().map_or(&self.model, ModelEma::module) => "The weights to use: the average when there is one, else the model being trained.";
        pub fn configure(&mut self, f: impl Fn(&mut M) -> Result<()>) -> Result<()> => { f(&mut self.model)?; self.ema.as_mut().map_or(Ok(()), |ema| ema.with_module_mut(&f)) } => "Changes the settings of both models, not their weights.";
        pub fn steps(&self) -> u64 => self.opt.step_count() => "Optimizer steps so far.";
        pub fn lr(&self) -> f64 => self.opt.groups()[0].lr => "Learning rate of the weights in the last step.";
        pub fn drop_gradients(&mut self) => { self.acc.zero(); (self.images, self.learns) = (0, false); } => "Forgets the gradients summed so far. The running statistics stay as they are.";
        fn diverged(&self, what: &str) -> Error => Error::Failed(format!("{what} after {} optimizer steps: lower lr0", self.steps()));
    }

    crate::short_fns!(
        pub fn into_model(self) -> Result<M> => { if let Some(ema) = &self.ema { copy_named_tensors(ema.module(), &self.model, "Stepper::into_model", false)?; } self.model.eval(); Ok(self.model) } => "Ends the training and returns the weights of [`Stepper::best`], in evaluation mode.";
    );

    /// Learns from one batch: `forward` runs the model in training mode and returns the loss. The optimizer steps once
    /// the gradients of enough batches are summed.
    ///
    /// Fails when the loss or a running statistic of a norm is not finite, when `forward` fails, and like
    /// [`Stepper::update`]. The gradients summed so far are then dropped, and the model is what it was before the first of
    /// their batches, with its running statistics.
    pub fn step<T: Debug>(&mut self, forward: impl FnOnce(&M) -> Result<BatchLoss<T>>) -> Result<T> {
        if self.acc.passes() == 0 {
            // A forward pass in training mode changes them before the loss is known.
            self.norms.recapture()?;
        }
        let terms = self.try_step(forward);
        self.or_roll_back(terms)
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
        self.learns |= mean_of != Some(0);
        if self.acc.passes() >= self.accumulate {
            self.try_update()?;
        }
        Ok(terms)
    }

    crate::short_fns!(
        pub fn update(&mut self) -> Result<()> => { if self.acc.passes() == 0 { return Ok(()); } let done = self.try_update(); self.or_roll_back(done) } => "Steps the optimizer with the gradients summed so far, if any. Fails when one is not finite, from whichever batch\nit came. The gradients are then dropped, and the model is what it was before the first of their batches.";
    );

    fn try_update(&mut self) -> Result<()> {
        let learns = self.learns;
        if learns {
            let share = 1.0 / self.images.max(1) as f32;
            // Unlike `clip_grad_norm`, this also sees a gradient that is not finite on a GPU.
            if !self.acc.unscale_clip(share, self.clip)? {
                return Err(self.diverged("a gradient is not finite"));
            }
            self.sched.apply(self.opt.as_mut());
            self.opt.step(&self.acc)?;
        }
        self.sched.advance();
        self.drop_gradients();
        if learns && let Some(ema) = &mut self.ema {
            ema.update(&self.model)?;
        }
        Ok(())
    }

    crate::short_fns!(
        fn or_roll_back<T>(&mut self, result: Result<T>) -> Result<T> => { if result.is_err() { self.drop_gradients(); self.norms.restore()?; } result } => "Passes on `result`. When it is an error, forgets the batches whose gradients are summed.";
    );
}

crate::short_fns!(
    fn weight_average<M: Module>(model: &M, average: M, steps: u64) -> Result<ModelEma<M>> => { let rule = TrainConfig { transfer: is_trained(model)?, ..TrainConfig::default() }; let (decay, tau) = rule.ema_params(steps); Ok(ModelEma::with_params(average, model, decay, tau)?) } => "The average of the weights of `model` over a run of `steps` optimizer steps, in `average`, a model of the same shape.\nHow much of the run it spans depends on where the weights come from, as in the detection trainer.";
    fn is_trained(model: &dyn Module) -> Result<bool> => { for t in model.named_tensors().iter().filter(|t| t.name.ends_with("running_mean")) { if t.tensor.to_vec::<f32>()?.iter().any(|v| *v != 0.0) { return Ok(true); } } Ok(false) } => "Whether a model has been trained before, in whole or in part: the running means of fresh norms are zero.";
);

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
            momentum: 0.9,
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
    fn batches_with_nothing_to_learn_from_move_only_the_schedule() {
        let run = |s: &mut Stepper<BatchNorm2d>, images: usize| {
            s.step(|m| {
                let y = m.forward(&Tensor::from_vec(vec![0.1, 0.2, 0.4, 0.3], [2, 2, 1, 1])?)?;
                let gain = if images > 0 { 1.0 } else { 0.0 };
                let loss = y.mul(&Tensor::from_vec(vec![1.0, 2.0, 3.0, 5.0], [2, 2, 1, 1])?)?.sum_all()?;
                Ok(BatchLoss { loss: loss.mul_scalar(gain)?, value: gain, mean_of: Some(images), terms: () })
            })
            .unwrap();
        };
        let weights =
            |s: &Stepper<BatchNorm2d>| [&s.model, s.best()].map(|m| [f32v(&m.weight), f32v(&m.bias)]);
        let mut s = stepper(0.0, 100);
        let mut seen = vec![weights(&s)];
        // A step of the optimizer would follow the momentum of the first one.
        for (images, steps, moved) in [([2, 2], 1, true), ([0, 0], 1, false), ([0, 2], 2, true)] {
            images.into_iter().for_each(|n| run(&mut s, n));
            assert_eq!(s.steps(), steps, "{images:?}");
            let now = weights(&s);
            assert_eq!(now != seen[seen.len() - 1], moved, "{images:?}");
            seen.push(now);
            assert_eq!(s.sched.step(), seen.len() as u64 - 1);
        }
        // The last batches of an epoch may be too few for a step.
        run(&mut s, 0);
        s.update().unwrap();
        assert_eq!((s.steps(), s.sched.step()), (2, 4));
    }

    #[test]
    fn a_batch_that_fails_leaves_no_trace_in_either_model() {
        let state = |m: &BatchNorm2d| m.named_tensors().iter().map(|t| f32v(&t.tensor)).collect::<Vec<_>>();
        #[derive(Clone, Copy, PartialEq)]
        enum Bad {
            No,
            /// The task itself fails.
            Task,
            /// The loss is 0, but its gradient is not finite.
            Gradient,
        }
        // The values of a batch, the value said to be that of its loss, and what else is wrong.
        let run = |s: &mut Stepper<BatchNorm2d>, x: [f32; 4], value: f32, bad: Bad| {
            s.step(|m| {
                let y = m.forward(&Tensor::from_vec(x.to_vec(), [2, 2, 1, 1])?)?;
                config_error_if!(bad == Bad::Task, "the task failed");
                if bad == Bad::Gradient {
                    let loss = y.sub(&y.detach())?.sqrt()?.sum_all()?;
                    return Ok(BatchLoss { loss, value, mean_of: None, terms: value });
                }
                // Not the plain sum, which a norm makes constant.
                let loss = y.mul(&Tensor::from_vec(vec![1.0, 2.0, 3.0, 5.0], [2, 2, 1, 1])?)?.sum_all()?;
                Ok(BatchLoss { loss, value, mean_of: None, terms: value })
            })
        };
        let good = [0.1, 0.2, 0.4, 0.3];
        let mut clean = stepper(0.0, 100);
        run(&mut clean, good, 1.0, Bad::No).unwrap();
        run(&mut clean, good, 1.0, Bad::No).unwrap();
        for (x, value, bad, why) in [
            (good, f32::INFINITY, Bad::No, "the loss is not finite (inf) after 0"),
            ([1e25, 0.2, 0.4, 0.3], 1.0, Bad::No, "running statistics of a norm"),
            (good, 1.0, Bad::Task, "the task failed"),
        ] {
            let mut s = stepper(0.0, 100);
            let start = state(&s.model);
            let e = run(&mut s, x, value, bad).unwrap_err().to_string();
            assert!(e.contains(why), "{e}");
            assert_eq!(state(&s.model), start, "{why}");
            // In the middle of a step, it takes the batch before it along.
            run(&mut s, good, 1.0, Bad::No).unwrap();
            assert_ne!(state(&s.model), start, "the forward pass moves the running statistics");
            run(&mut s, x, value, bad).unwrap_err();
            assert_eq!(state(&s.model), start, "{why}");
            s.update().unwrap();
            assert_eq!((s.steps(), state(&s.model)), (0, start), "{why}");
        }
        // A bad gradient shows when the optimizer steps, whether it came from the first batch or the last.
        for order in [&[Bad::Gradient][..], &[Bad::Gradient, Bad::No], &[Bad::No, Bad::Gradient]] {
            let mut s = stepper(0.0, 100);
            let start = state(&s.model);
            let steps: Vec<_> = order.iter().map(|bad| run(&mut s, good, 1.0, *bad).err()).collect();
            let e = steps.into_iter().flatten().next().or_else(|| s.update().err()).unwrap().to_string();
            assert!(e.contains("a gradient is not finite"), "{e}");
            assert_eq!((s.steps(), state(&s.model)), (0, start));
            run(&mut s, good, 1.0, Bad::No).unwrap();
            run(&mut s, good, 1.0, Bad::No).unwrap();
            assert_eq!((s.steps(), state(&s.model)), (1, state(&clean.model)));
        }
        // After a bad first batch, a run goes on like one that never saw it.
        let mut s = stepper(0.0, 100);
        run(&mut s, [f32::NAN; 4], f32::NAN, Bad::No).unwrap_err();
        run(&mut s, good, 1.0, Bad::No).unwrap();
        run(&mut s, good, 1.0, Bad::No).unwrap();
        assert_eq!((s.steps(), state(&s.model)), (1, state(&clean.model)));
        assert_eq!(state(s.best()), state(clean.best()));
    }
}
