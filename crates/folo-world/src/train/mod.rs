//! World-model training configuration and trainer ([`WorldTrainConfig`], [`WorldTrainer`]).
//!
//! Native-only (`#[cfg(not(target_arch = "wasm32"))]`) because training uses multi-threaded
//! [`folo_data::world::SequenceLoader`], filesystem checkpoints, and wall-clock timing.

mod batch;
mod config;
mod latent;
mod memory;
mod source;
mod trainer;
pub mod value;

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use folo_core::rng::Rng;
use folo_core::{Device, Tensor};
use folo_nn::amp::GradScaler;
use folo_nn::optim::{AdamW, GradAccumulator, Optimizer, StandardGroups};
use folo_nn::{LrSchedule, Module};

use crate::error::{
    Result, check_finite_nonneg_f32, check_finite_nonneg_f64, check_finite_pos_f64, check_half_open_01_f64,
};

// Both native trainers consume the same padded sequence format.
#[doc(hidden)]
pub use batch::{SelfForcingChain, TrainingWindow};
pub use config::{WorldOptimizerChoice, WorldTrainConfig};
pub use latent::{CachedLatentEpisode, DEFAULT_LATENT_ENCODE_BATCH, LatentEpisodeCache};
// Shared with folo-omni's native trainer.
#[doc(hidden)]
pub use latent::{
    LatentEpochIter, LatentLoaderConfig, LatentSequenceLoader, auto_latent_encode_batch,
    vae_fingerprint_with, validate_sidecar_episodes,
};
#[doc(hidden)]
pub use source::prepare_frozen_vae;
pub use trainer::{WorldTrainSummary, WorldTrainer};
pub use value::{
    DEFAULT_VALUE_TARGET_EMA_DECAY, ValueEpisode, ValueHeadLrSchedule, ValueHeadTrainConfig,
    ValueHeadTrainReport, ValueHeadTrainer, compute_lambda_returns,
};

/// Validate shared optimizer, learning rate schedule and clipping parameters.
pub(crate) fn validate_wsd_optim_params(
    lr0: f64,
    lrf: f64,
    weight_decay: f64,
    wsd_decay_fraction: f64,
    grad_clip: f32,
) -> Result<()> {
    check_finite_pos_f64(lr0, "lr0")?;
    check_half_open_01_f64(lrf, "lrf")?;
    check_finite_nonneg_f64(weight_decay, "weight_decay")?;
    check_half_open_01_f64(wsd_decay_fraction, "wsd_decay_fraction")?;
    check_finite_nonneg_f32(grad_clip, "grad_clip")
}

/// Build AdamW with the standard parameter groups and configured weight decay.
pub(crate) fn init_adamw(model: &dyn Module, lr: f64, weight_decay: f64) -> Result<AdamW> {
    let groups = StandardGroups::from_module(model).into_groups(lr, 0.9, weight_decay);
    Ok(AdamW::new(groups)?)
}

/// Move the model to the requested training device and enable training mode.
pub(crate) fn prepare_train_model<M: Module>(model: &mut M, device: Device) -> Result<()> {
    if !device.is_cpu() {
        model.to_device(device)?;
    }
    model.train();
    Ok(())
}

/// Run enabled validation at the configured interval and after the last epoch.
#[inline]
pub(crate) fn should_run_eval(has_val: bool, eval_every: u32, epochs_done: u32, total_epochs: u32) -> bool {
    has_val && eval_every > 0 && (epochs_done.is_multiple_of(eval_every) || epochs_done == total_epochs)
}

/// Check the optional cancellation flag before starting more training work.
#[inline]
pub(crate) fn is_stop_requested(stop: &Option<Arc<AtomicBool>>) -> bool {
    stop.as_ref().is_some_and(|f| f.load(Ordering::Acquire))
}

/// Compute the effective Self-Forcing probability for the current optimizer `step`.
///
/// - Returns `0.0` while `target_prob <= 0.0` or during linear warmup (`step < warmup_iters`).
/// - Returns `target_prob` immediately after warmup when `ramp_epochs == 0` (preserving bit-exact
///   existing behavior).
/// - When `ramp_epochs > 0`, linearly ramps from `0.0` at `step == warmup_iters` to `target_prob`
///   over `ramp_epochs * steps_per_epoch.max(1)` optimizer steps.
#[doc(hidden)]
pub fn effective_self_forcing_prob(
    step: u64,
    warmup_iters: u64,
    target_prob: f32,
    ramp_epochs: u32,
    steps_per_epoch: u64,
) -> f32 {
    if target_prob <= 0.0 || step < warmup_iters {
        return 0.0;
    }
    if ramp_epochs == 0 {
        return target_prob;
    }
    let ramp_steps = (ramp_epochs as u64).saturating_mul(steps_per_epoch.max(1));
    let post_warmup = step.saturating_sub(warmup_iters);
    if post_warmup >= ramp_steps {
        return target_prob;
    }
    let frac = (post_warmup as f64) / (ramp_steps as f64);
    ((target_prob as f64) * frac) as f32
}

/// Build the shared warmup, stable and decay schedule with a bounded warmup.
#[doc(hidden)]
pub fn build_wsd_schedule(
    epochs: u32,
    steps_per_epoch: u64,
    lrf: f64,
    warmup_iters: u64,
    wsd_decay_fraction: f64,
    wsd_tail: folo_nn::WsdTail,
) -> folo_nn::Result<LrSchedule> {
    let spe = steps_per_epoch.max(1);
    let total = (epochs as u64).saturating_mul(spe);
    let warmup = warmup_iters.min(total);
    LrSchedule::with_warmup_iters(folo_nn::DecayKind::Wsd, epochs as u64, spe, lrf, warmup, 0.0, 0.9)?
        .with_wsd(wsd_decay_fraction, wsd_tail)
}

pub(crate) fn shuffle_slice<T>(slice: &mut [T], rng: &mut Rng) {
    for i in (1..slice.len()).rev() {
        let j = (rng.next_u64() as usize) % (i + 1);
        slice.swap(i, j);
    }
}

pub(crate) fn is_better_fitness(
    best_from_val: bool,
    from_val: bool,
    best_fitness: Option<f64>,
    fitness: f64,
) -> bool {
    fitness.is_finite()
        && match (best_from_val, from_val, best_fitness) {
            (true, false, _) => false,
            (false, true, _) | (_, _, None) => true,
            (_, _, Some(prev)) => !prev.is_finite() || fitness > prev,
        }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn unscale_and_step(
    acc: &mut GradAccumulator,
    scaler: Option<&mut GradScaler>,
    optimizer: &mut dyn Optimizer,
    schedule: &mut LrSchedule,
    finite_loss: bool,
    inv_samples: f32,
    grad_clip: f64,
    on_step: impl FnOnce(f64) -> Result<()>,
) -> Result<bool> {
    let res = (|| -> Result<bool> {
        let finite = if let Some(sc) = scaler {
            let ok = finite_loss && acc.unscale_clip(sc.inv_scale() * inv_samples, grad_clip)?;
            sc.update(!ok);
            ok
        } else {
            finite_loss && acc.unscale_clip(inv_samples, grad_clip)?
        };
        if finite {
            schedule.apply(optimizer);
            optimizer.step(acc)?;
            let lf = schedule.effective_lf(schedule.step());
            on_step(lf)?;
            schedule.advance();
        }
        Ok(finite)
    })();
    acc.zero();
    res
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn backward_and_step(
    loss: &Tensor,
    finite_loss: bool,
    acc: &mut GradAccumulator,
    scaler: Option<&mut GradScaler>,
    optimizer: &mut dyn Optimizer,
    schedule: &mut LrSchedule,
    grad_clip: f64,
    on_step: impl FnOnce(f64) -> Result<()>,
) -> Result<bool> {
    if finite_loss {
        let bwd = (|| -> Result<()> {
            let scaled = match scaler.as_deref() {
                Some(sc) => loss.mul_scalar(sc.scale() as f32)?,
                None => loss.clone(),
            };
            acc.add(&scaled.backward()?)?;
            Ok(())
        })();
        if let Err(e) = bwd {
            acc.zero();
            return Err(e);
        }
    }
    unscale_and_step(acc, scaler, optimizer, schedule, finite_loss, 1.0, grad_clip, on_step)
}

#[cfg(test)]
pub(super) mod test_helpers {
    use folo_data::world::SequenceBatch;

    /// Assemble frames and transitions into a sequence batch for training.
    pub(super) fn mk_seq_batch(
        shape: [usize; 5],
        frames: Vec<f32>,
        actions_discrete: Vec<u32>,
        actions_continuous: Vec<f32>,
        action_dim: usize,
        dones: Vec<u8>,
        step_mask: Vec<u8>,
    ) -> SequenceBatch {
        let [b, t, _, _, _] = shape;
        SequenceBatch {
            frames,
            frames_u8: Vec::new(),
            shape,
            actions_discrete,
            actions_continuous,
            action_dim,
            rewards: vec![0.0; b * (t - 1)],
            dones,
            frame_mask: vec![1; b * t],
            step_mask,
            meta: Vec::new(),
            frame_boxes: None,
        }
    }
}
