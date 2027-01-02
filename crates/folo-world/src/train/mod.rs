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
mod window;

use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use folo_core::rng::Rng;
use folo_core::{Device, Tensor};
use folo_nn::amp::GradScaler;
use folo_nn::optim::{AdamW, GradAccumulator, Optimizer, StandardGroups};
use folo_nn::{EmaPowerConfig, LrSchedule, ModelEma, Module};

use crate::codec::PackedScalars;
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
    LatentEpochIter, LatentLoaderConfig, LatentSequenceLoader, auto_latent_encode_batch, vae_fingerprint,
    validate_sidecar_episodes,
};
#[doc(hidden)]
pub use memory::mask_boundary_lanes;
#[doc(hidden)]
pub use source::prepare_frozen_vae;
pub use trainer::{WorldTrainSummary, WorldTrainer};
pub use value::{
    DEFAULT_VALUE_TARGET_EMA_DECAY, ValueEpisode, ValueHeadLrSchedule, ValueHeadTrainConfig,
    ValueHeadTrainReport, ValueHeadTrainer, compute_lambda_returns,
};
pub(crate) use window::{accumulate_loss, finish_window};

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

/// Build an optional power-law EMA shadow copy of `model`.
pub(crate) fn init_model_ema<M: Module>(
    use_ema: bool,
    ema_power: EmaPowerConfig,
    model: &M,
    clone_shadow: impl FnOnce() -> Result<M>,
) -> Result<Option<ModelEma<M>>> {
    use_ema.then(|| Ok(ModelEma::with_power(clone_shadow()?, model, ema_power)?)).transpose()
}

/// Ensure `<save_dir>/weights` exists when checkpoint saving is enabled.
pub(crate) fn ensure_weights_dir(save_dir: &Option<PathBuf>) -> Result<()> {
    if let Some(dir) = save_dir {
        std::fs::create_dir_all(dir.join("weights"))?;
    }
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

/// Validate that a resumed checkpoint schedule matches the active dataset/config and extend
/// the epoch budget when `want` requests additional epochs.
#[doc(hidden)]
pub fn validate_resume_schedule_and_extend(want: &LrSchedule, got: LrSchedule) -> Result<LrSchedule> {
    let want_sched = want.contract();
    let got_sched = got.contract();
    invalid_if!(
        want_sched.steps_per_epoch != got_sched.steps_per_epoch || want_sched.kind != got_sched.kind,
        "cannot resume: checkpoint schedule ({} epochs x {} steps, {:?}) does not match dataset/config ({} epochs x {} steps, {:?})",
        got_sched.epochs,
        got_sched.steps_per_epoch,
        got_sched.kind,
        want_sched.epochs,
        want_sched.steps_per_epoch,
        want_sched.kind
    );
    invalid_if!(
        want_sched.epochs < got_sched.epochs,
        "cannot resume: requested epochs ({}) is smaller than checkpoint schedule epochs ({})",
        want_sched.epochs,
        got_sched.epochs
    );
    if want_sched.epochs > got_sched.epochs {
        let mut extended = got_sched.clone();
        extended.epochs = want_sched.epochs;
        Ok(LrSchedule::from_contract(extended)?)
    } else {
        Ok(got)
    }
}

/// Validate that the restored AMP [`GradScaler`] matches the requested `amp` flag.
#[doc(hidden)]
pub fn resolve_resume_amp_scaler(amp: bool, saved: Option<GradScaler>) -> Result<Option<GradScaler>> {
    match (amp, saved) {
        (true, Some(sc)) => Ok(Some(sc)),
        (false, None) => Ok(None),
        (true, None) => Err(crate::error::WorldError::Invalid(
            "checkpoint was saved with amp=true but is missing folo.amp scaler state".into(),
        )),
        (false, Some(_)) => Err(crate::error::WorldError::Invalid(
            "checkpoint contains folo.amp scaler state and cannot be resumed with amp=false".into(),
        )),
    }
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

/// Read the losses of a finished gradient window and take one optimizer step, or back off the loss
/// scale when a loss or gradient is not finite. Clears the gradients either way. Returns the losses in
/// order and whether the step was taken.
#[allow(clippy::too_many_arguments)]
pub(crate) fn unscale_and_step<const N: usize>(
    acc: &mut GradAccumulator,
    scaler: Option<&mut GradScaler>,
    optimizer: &mut dyn Optimizer,
    schedule: &mut LrSchedule,
    losses: Vec<PackedScalars<N>>,
    inv_samples: f32,
    grad_clip: f64,
    on_step: impl FnOnce(f64) -> Result<()>,
) -> Result<(Vec<[f32; N]>, bool)> {
    let res = (|| {
        let inv_scale = scaler.as_ref().map_or(inv_samples, |sc| sc.inv_scale() * inv_samples);
        let (losses, finite) = finish_window(acc, losses, inv_scale, grad_clip)?;
        if let Some(sc) = scaler {
            sc.update(!finite);
        }
        if finite {
            schedule.apply(optimizer);
            optimizer.step(acc)?;
            let lf = schedule.effective_lf(schedule.step());
            on_step(lf)?;
            schedule.advance();
        }
        Ok((losses, finite))
    })();
    acc.zero();
    res
}

/// Train on one microbatch: backward pass and [`unscale_and_step`]. Returns the reported losses.
#[allow(clippy::too_many_arguments)]
pub(crate) fn backward_and_step<const N: usize>(
    loss: Tensor,
    scalars: PackedScalars<N>,
    acc: &mut GradAccumulator,
    scaler: Option<&mut GradScaler>,
    optimizer: &mut dyn Optimizer,
    schedule: &mut LrSchedule,
    grad_clip: f64,
    on_step: impl FnOnce(f64) -> Result<()>,
) -> Result<[f32; N]> {
    let scale = scaler.as_ref().map_or(1.0, |sc| sc.scale() as f32);
    if let Err(e) = accumulate_loss(acc, loss, &scalars, &[scale]) {
        acc.zero();
        return Err(e);
    }
    let losses = vec![scalars];
    let (losses, _) = unscale_and_step(acc, scaler, optimizer, schedule, losses, 1.0, grad_clip, on_step)?;
    Ok(losses[0])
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
