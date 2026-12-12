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

use folo_core::Tensor;
use folo_core::rng::Rng;
use folo_nn::LrSchedule;
use folo_nn::amp::GradScaler;
use folo_nn::optim::{GradAccumulator, Optimizer};

use crate::error::Result;

pub use config::{WorldOptimizerChoice, WorldTrainConfig};
pub use latent::{CachedLatentEpisode, DEFAULT_LATENT_ENCODE_BATCH, LatentEpisodeCache};
pub use trainer::{WorldTrainSummary, WorldTrainer};
pub use value::{
    DEFAULT_VALUE_TARGET_EMA_DECAY, ValueEpisode, ValueHeadLrSchedule, ValueHeadTrainConfig,
    ValueHeadTrainReport, ValueHeadTrainer, compute_lambda_returns,
};

pub(crate) fn build_wsd_schedule(
    epochs: u32,
    steps_per_epoch: u64,
    lrf: f64,
    warmup_iters: u64,
    wsd_decay_fraction: f64,
    wsd_tail: folo_nn::WsdTail,
) -> Result<LrSchedule> {
    let spe = steps_per_epoch.max(1);
    let total = (epochs as u64).saturating_mul(spe);
    let warmup = warmup_iters.min(total);
    Ok(LrSchedule::with_warmup_iters(folo_nn::DecayKind::Wsd, epochs as u64, spe, lrf, warmup, 0.0, 0.9)?
        .with_wsd(wsd_decay_fraction, wsd_tail)?)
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
