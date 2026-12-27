//! Training batch sources abstracting pixel-space [`SequenceLoader`] (with optional
//! [`folo_data::world::WorldRamCache`] and sequence augmentation) and pre-encoded latent-space
//! [`LatentSequenceLoader`] behind a single deterministic epoch iterator.

use std::sync::Arc;

use folo_core::{DType, Device};
use folo_data::CacheMode;
use folo_data::world::{
    ActionSpace, FrameNormalize, SequenceBatch, SequenceEpochIter, SequenceLoader, SequenceLoaderConfig,
    StartPadding, WindowSampling, WorldDataset,
};
use folo_nn::Module;

use super::config::{WorldTrainConfig, is_augment_active, validate_dataset_action_compat};
use super::latent::{LatentEpisodeCache, LatentEpochIter, LatentLoaderConfig, LatentSequenceLoader};
use crate::error::{Result, WorldError};
use crate::vae::WorldVae;

pub(super) enum TrainBatchSource {
    Pixel(SequenceLoader),
    Latent(LatentSequenceLoader),
}

impl TrainBatchSource {
    pub(super) fn batches_per_epoch(&self) -> usize {
        match self {
            Self::Pixel(l) => l.batches_per_epoch(),
            Self::Latent(l) => l.batches_per_epoch(),
        }
    }

    pub(super) fn epoch(&self, epoch: u32) -> TrainEpochIter {
        match self {
            Self::Pixel(l) => TrainEpochIter::Pixel(l.epoch(epoch)),
            Self::Latent(l) => TrainEpochIter::Latent(l.epoch(epoch)),
        }
    }

    pub(super) fn latent_cache(&self) -> Option<&Arc<LatentEpisodeCache>> {
        match self {
            Self::Pixel(_) => None,
            Self::Latent(l) => Some(l.cache()),
        }
    }
}

pub(super) enum TrainEpochIter {
    Pixel(SequenceEpochIter),
    Latent(LatentEpochIter),
}

impl Iterator for TrainEpochIter {
    type Item = Result<SequenceBatch>;

    fn next(&mut self) -> Option<Self::Item> {
        match self {
            Self::Pixel(it) => it.next().map(|r| r.map_err(WorldError::from)),
            Self::Latent(it) => it.next(),
        }
    }
}

/// Normalize a frozen [`WorldVae`] onto `device` in `F32` eval mode for latent encoding and validation.
pub(super) fn prepare_frozen_vae(mut vae: WorldVae, device: Device) -> Result<WorldVae> {
    if vae.weight_dtype() != DType::F32 {
        vae.to_dtype(DType::F32)?;
    }
    if vae.device() != device {
        vae.to_device(device)?;
    }
    vae.eval();
    Ok(vae)
}

pub(super) fn validate_val_dataset(
    cfg: &WorldTrainConfig,
    train_space: &ActionSpace,
    val_ds: Option<&dyn WorldDataset>,
) -> Result<()> {
    if let Some(vds) = val_ds {
        validate_dataset_action_compat(&cfg.model.action, vds.action_space())?;
        invalid_if!(
            vds.action_space() != train_space,
            "validation dataset action space {:?} does not match training dataset action space {:?}",
            vds.action_space(),
            train_space
        );
    }
    Ok(())
}

fn loader_window_params(cfg: &WorldTrainConfig, has_dones: bool) -> Result<(usize, usize, usize)> {
    let effective_oversample =
        if cfg.model.predict_reward_done && has_dones { cfg.terminal_oversample } else { 1 };
    // Request `self_forcing_steps` extra preceding context frames when single-step Self-Forcing is
    // enabled (`T = L + self_forcing_steps + 1`) while keeping `rollout_len = 1` so 100% of
    // episode-final terminal transitions (`c_last = n - 2`) remain included. Multi-step BPTT
    // (`bptt_steps > 1`) uses `rollout_len = bptt_steps`.
    let prefix_offset =
        if cfg.bptt_steps == 1 && cfg.self_forcing_prob > 0.0 { cfg.self_forcing_steps } else { 0 };
    let loader_context_len = cfg.model.context_len.checked_add(prefix_offset).ok_or_else(|| {
        WorldError::Invalid(format!(
            "context_len ({}) + self_forcing_steps ({prefix_offset}) overflows usize",
            cfg.model.context_len
        ))
    })?;
    Ok((effective_oversample, prefix_offset, loader_context_len))
}

pub(super) fn build_sequence_loader(
    ds: Arc<dyn WorldDataset>,
    cfg: &WorldTrainConfig,
) -> Result<(SequenceLoader, usize)> {
    let (effective_oversample, prefix_offset, loader_context_len) =
        loader_window_params(cfg, ds.has_dones())?;
    let augment = is_augment_active(&cfg.augment).then(|| cfg.augment.clone());
    let cache = if cfg.cache_ram { CacheMode::Ram } else { CacheMode::None };
    let lcfg = SequenceLoaderConfig {
        batch_size: cfg.batch_size,
        context_len: loader_context_len,
        rollout_len: cfg.bptt_steps,
        frame_stride: 1,
        size: cfg.model.image_size,
        start_padding: StartPadding::RepeatFirst,
        sampling: WindowSampling::AllWindows,
        augment,
        u8_frames: false,
        normalize: FrameNormalize::NegOneToOne,
        workers: cfg.loader_workers,
        shuffle: true,
        drop_last: false,
        seed: cfg.seed,
        terminal_oversample: effective_oversample,
        cache,
        ..SequenceLoaderConfig::default()
    };
    Ok((SequenceLoader::new(ds, lcfg)?, prefix_offset))
}

pub(super) fn build_latent_loader(
    cache: Arc<LatentEpisodeCache>,
    cfg: &WorldTrainConfig,
) -> Result<(LatentSequenceLoader, usize)> {
    let (effective_oversample, prefix_offset, loader_context_len) =
        loader_window_params(cfg, cache.has_dones())?;
    let params = LatentLoaderConfig {
        batch_size: cfg.batch_size,
        context_len: loader_context_len,
        rollout_len: cfg.bptt_steps,
        terminal_oversample: effective_oversample,
        rare_class_oversample: 1,
        augment: cfg.augment.clone(),
        seed: cfg.seed,
    };
    let loader = LatentSequenceLoader::new(cache, params, None, "LatentSequenceLoader")?;
    Ok((loader, prefix_offset))
}
