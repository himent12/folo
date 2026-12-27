//! First-class latent-space [`super::OmniTrainer`] support (`new_latent`, `new_latent_from_cache`,
//! `resume_latent`, `into_best_latent_model`) reusing [`folo_world::LatentEpisodeCache`] paired
//! with optional [`folo_data::world::WorldBoxSidecar`] bounding boxes.
//!
//! Pre-encodes training episodes once through a frozen [`WorldVae`] so every training epoch slices
//! compact host `f32` latent tensors + synchronized per-frame `FrameBox`es directly without
//! re-running the VAE encoder.

use std::path::{Path, PathBuf};
use std::sync::Arc;

use folo_api::OmniTrainMode;
use folo_core::rng::Rng;
use folo_core::{DType, Device};
use folo_data::world::{WorldBoxSidecar, WorldDataset};
pub(super) use folo_world::train::auto_latent_encode_batch;
use folo_world::train::{
    LatentLoaderConfig, LatentSequenceLoader, prepare_frozen_vae, validate_sidecar_episodes,
};
use folo_world::{LatentEpisodeCache, SpatialCodec, WorldError, WorldVae};

use super::checkpoint::{
    inspect_omni_checkpoint, inspect_omni_checkpoint_vae_meta, validate_resume_vae_meta,
};
use super::config::OmniTrainConfig;
use super::trainer::{
    OmniTrainer, TrainDataSource, WorldLoader, WorldWindows, validate_dataset_classes, validate_val_boxes,
    validate_world_actions,
};
use crate::config::OmniModelConfig;
use crate::error::{OmniError, Result, ensure_omni};
use crate::model::{FoloOmniModel, LatentOmniModel, validate_latent_omni_vae_compat};

// Keep loader validation errors local to Omni, including their original messages.
pub(super) fn loader_error(error: WorldError) -> OmniError {
    match error {
        WorldError::Invalid(message) => OmniError::Invalid(message),
        other => other.into(),
    }
}

/// Compute the exact 64-bit FNV-1a fingerprint covering a [`WorldVae`]'s configuration
/// (including `latent_scale`, `downsample`, `latent_channels`, `base_channels`, `groups`) and all
/// parameter values — byte-identical to [`folo_world::LatentEpisodeCache::vae_fingerprint`].
pub fn vae_fingerprint(vae: &WorldVae) -> Result<u64> {
    folo_world::train::vae_fingerprint_with(vae, |t| {
        let t = t.to_dtype(DType::F32)?;
        let cpu = if t.device().is_cpu() { t } else { t.to_device(Device::Cpu)? };
        Ok(cpu.to_vec::<f32>()?)
    })
}

fn validate_latent_cache_compat(
    mcfg: &OmniModelConfig,
    vae: &WorldVae,
    cache: &LatentEpisodeCache,
    need_flipped: bool,
) -> Result<()> {
    ensure_omni!(!cache.is_empty(), "LatentEpisodeCache has zero episodes");
    let expected_size = [mcfg.image_size[0] as u32, mcfg.image_size[1] as u32];
    ensure_omni!(
        cache.image_size() == expected_size,
        "LatentEpisodeCache image_size {:?} != model.image_size {expected_size:?}",
        cache.image_size()
    );
    ensure_omni!(
        cache.latent_channels() == vae.latent_channels(),
        "LatentEpisodeCache latent_channels {} != WorldVae latent_channels {}",
        cache.latent_channels(),
        vae.latent_channels()
    );
    ensure_omni!(
        cache.downsample() == vae.spatial_downsample(),
        "LatentEpisodeCache downsample {} != WorldVae downsample {}",
        cache.downsample(),
        vae.spatial_downsample()
    );
    ensure_omni!(
        cache.latent_scale().to_bits() == vae.config().latent_scale.to_bits(),
        "LatentEpisodeCache latent_scale {} != WorldVae latent_scale {}",
        cache.latent_scale(),
        vae.config().latent_scale
    );
    ensure_omni!(
        cache.vae_dtype() == DType::F32,
        "LatentEpisodeCache was encoded with {:?} WorldVae weights, but OmniTrainer requires an F32-encoded cache so training, validation, and resume share identical latent coordinates (convert WorldVae to DType::F32 before building LatentEpisodeCache)",
        cache.vae_dtype()
    );
    ensure_omni!(
        cache.vae_fingerprint() == vae_fingerprint(vae)?,
        "LatentEpisodeCache was built with a different WorldVae (config or weights fingerprint mismatch)"
    );
    ensure_omni!(
        !need_flipped || cache.has_flipped(),
        "LatentEpisodeCache was built without flipped latents, but augment.flip_lr > 0"
    );
    Ok(())
}

fn validate_latent_train_common(
    caller: &str,
    mcfg: &OmniModelConfig,
    vae: &WorldVae,
    cfg: &OmniTrainConfig,
    train_space: &folo_data::world::ActionSpace,
    val_ds: Option<&dyn WorldDataset>,
) -> Result<()> {
    ensure_omni!(
        matches!(cfg.mode, OmniTrainMode::Joint | OmniTrainMode::WorldSelfSupervised),
        "{caller} requires Joint or WorldSelfSupervised mode, got {:?}",
        cfg.mode
    );
    cfg.validate(mcfg)?;
    validate_latent_omni_vae_compat(mcfg, vae, caller)?;
    ensure_omni!(
        !(mcfg.pixel_perception
            && (cfg.mode == OmniTrainMode::Joint
                || mcfg.object_prior
                || cfg.objective.obj_flow_weight > 0.0
                || cfg.objective.future_feat_weight > 0.0
                || cfg.objective.perceptual_loss_weight > 0.0)),
        "{caller}: pixel_perception=true requires full-res RGB frames for perception/object_prior/pseudo-saliency/JEPA/perceptual losses; pre-encoded latent-only training only supports WorldSelfSupervised with object_prior=false, obj_flow_weight=0, future_feat_weight=0, and perceptual_loss_weight=0"
    );
    ensure_omni!(
        !cfg.augment.has_pixel_augment(),
        "latent pre-encoded training does not support pixel-space augmentation (disable hsv, photometric, noise, crop, and translate)"
    );
    validate_world_actions(mcfg, cfg, train_space, val_ds)
}

impl OmniTrainer {
    /// Construct a fresh latent-space [`OmniTrainer`] for `Joint` (with box sidecars) or
    /// `WorldSelfSupervised` training, pre-encoding `train_ds` once through the frozen `vae`
    /// into a [`LatentEpisodeCache`].
    pub fn new_latent(
        model: FoloOmniModel,
        vae: WorldVae,
        train_ds: Arc<dyn WorldDataset>,
        val_ds: Option<Arc<dyn WorldDataset>>,
        cfg: OmniTrainConfig,
        run_dir: Option<PathBuf>,
    ) -> Result<Self> {
        let mcfg = model.config().clone();
        validate_latent_train_common(
            "OmniTrainer::new_latent",
            &mcfg,
            &vae,
            &cfg,
            train_ds.action_space(),
            val_ds.as_deref(),
        )?;

        let train_boxes = if cfg.mode == OmniTrainMode::Joint {
            let Some(sidecar) = train_ds.load_boxes()? else {
                return Err(OmniError::Invalid(
                    "OmniTrainer::new_latent in Joint mode requires a bounding-box sidecar (`*_boxes.json`); use WorldSelfSupervised for unboxed datasets"
                        .into(),
                ));
            };
            sidecar.validate()?;
            validate_dataset_classes("training world dataset", &sidecar.classes, &mcfg)?;
            validate_sidecar_episodes(
                &sidecar,
                (0..train_ds.len()).map(|ep| (train_ds.episode_id(ep), train_ds.episode_len(ep))),
                "training world dataset",
            )
            .map_err(loader_error)?;
            Some(sidecar)
        } else {
            None
        };

        if cfg.mode == OmniTrainMode::Joint
            && let Some(ref vds) = val_ds
        {
            let _ =
                validate_val_boxes(vds.as_ref(), &mcfg, train_boxes.as_ref().map(|s| s.classes.as_slice()))?;
        }

        let vae = prepare_frozen_vae(vae, DType::F32, cfg.device)?;
        let img_size = [mcfg.image_size[0] as u32, mcfg.image_size[1] as u32];
        let encode_batch = auto_latent_encode_batch(&vae, img_size);
        let cache = Arc::new(LatentEpisodeCache::build_with_flip(
            train_ds.as_ref(),
            &vae,
            img_size,
            encode_batch,
            cfg.augment.flip_lr > 0.0,
        )?);
        Self::new_latent_from_cache(model, vae, cache, train_boxes, val_ds, cfg, run_dir)
    }

    /// Construct a fresh latent-space [`OmniTrainer`] directly from a pre-built
    /// [`LatentEpisodeCache`] and optional [`WorldBoxSidecar`] (required in `Joint` mode).
    #[allow(clippy::too_many_arguments)]
    pub fn new_latent_from_cache(
        model: FoloOmniModel,
        vae: WorldVae,
        cache: Arc<LatentEpisodeCache>,
        train_boxes: Option<WorldBoxSidecar>,
        val_ds: Option<Arc<dyn WorldDataset>>,
        cfg: OmniTrainConfig,
        run_dir: Option<PathBuf>,
    ) -> Result<Self> {
        let mcfg = model.config().clone();
        validate_latent_train_common(
            "OmniTrainer::new_latent_from_cache",
            &mcfg,
            &vae,
            &cfg,
            cache.action_space(),
            val_ds.as_deref(),
        )?;
        validate_latent_cache_compat(&mcfg, &vae, &cache, cfg.augment.flip_lr > 0.0)?;

        let train_boxes = if cfg.mode == OmniTrainMode::Joint {
            let Some(sidecar) = train_boxes else {
                return Err(OmniError::Invalid(
                    "OmniTrainer::new_latent_from_cache in Joint mode requires a WorldBoxSidecar".into(),
                ));
            };
            sidecar.validate()?;
            validate_dataset_classes("training world dataset", &sidecar.classes, &mcfg)?;
            Some(sidecar)
        } else {
            None
        };

        let val_boxes = if cfg.mode == OmniTrainMode::Joint
            && let Some(ref vds) = val_ds
        {
            validate_val_boxes(vds.as_ref(), &mcfg, train_boxes.as_ref().map(|s| s.classes.as_slice()))?
        } else {
            None
        };

        let vae = prepare_frozen_vae(vae, DType::F32, cfg.device)?;
        let has_rewards = cache.has_rewards();
        let has_dones = cache.has_dones();
        let action_space = cache.action_space().clone();

        let windows = WorldWindows::new(&cfg, &mcfg, has_dones)?;
        let params = LatentLoaderConfig {
            batch_size: cfg.batch_size,
            context_len: windows.context_len,
            rollout_len: cfg.bptt_steps,
            terminal_oversample: windows.terminal_oversample,
            rare_class_oversample: windows.rare_class_oversample,
            augment: cfg.augment.clone(),
            seed: cfg.seed,
        };
        let loader =
            LatentSequenceLoader::new(cache, params, train_boxes.as_ref(), "OmniLatentSequenceLoader")
                .map_err(loader_error)?;
        let source = TrainDataSource::World {
            loader: WorldLoader::Latent(Box::new(loader)),
            loader_prefix_offset: windows.prefix,
            has_rewards,
            has_dones,
            val_ds,
            val_boxes,
        };
        Self::finish_construct(model, Some(vae), cfg, Some(action_space), source, run_dir)
    }

    /// Resume a saved latent-space `Joint` or `WorldSelfSupervised` checkpoint using the
    /// [`OmniTrainConfig`] embedded inside the checkpoint.
    pub fn resume_latent(
        checkpoint_path: impl AsRef<Path>,
        vae: WorldVae,
        train_ds: Arc<dyn WorldDataset>,
        val_ds: Option<Arc<dyn WorldDataset>>,
        run_dir: Option<PathBuf>,
    ) -> Result<Self> {
        let (_meta, saved_cfg) = inspect_omni_checkpoint(&checkpoint_path)?;
        Self::resume_latent_with_config(checkpoint_path, vae, saved_cfg, train_ds, val_ds, run_dir)
    }

    /// Resume a saved latent-space `Joint` or `WorldSelfSupervised` checkpoint with an explicit
    /// [`OmniTrainConfig`] override.
    pub fn resume_latent_with_config(
        checkpoint_path: impl AsRef<Path>,
        vae: WorldVae,
        cfg: OmniTrainConfig,
        train_ds: Arc<dyn WorldDataset>,
        val_ds: Option<Arc<dyn WorldDataset>>,
        run_dir: Option<PathBuf>,
    ) -> Result<Self> {
        let (ckpt_meta, _saved_cfg, saved_vae_fp, saved_vae_scale) =
            inspect_omni_checkpoint_vae_meta(&checkpoint_path)?;
        ensure_omni!(
            ckpt_meta.model.latent_space,
            "checkpoint is a pixel-space omni model; use OmniTrainer::resume instead of resume_latent"
        );
        validate_resume_vae_meta(&vae, saved_vae_fp, saved_vae_scale)?;
        let model = FoloOmniModel::new(ckpt_meta.model.clone(), &mut Rng::seed(0))?;
        let train_space = train_ds.action_space().clone();
        let mut trainer = Self::new_latent(model, vae, train_ds, val_ds, cfg, run_dir)?;
        trainer.restore_from_checkpoint(&checkpoint_path, Some(&train_space))?;
        Ok(trainer)
    }

    /// Consume this latent-space trainer and return an eval-mode [`LatentOmniModel`] carrying the
    /// best-epoch weights paired with the owned frozen [`WorldVae`].
    pub fn into_best_latent_model(mut self) -> Result<LatentOmniModel> {
        let Some(vae) = self.vae.take() else {
            return Err(OmniError::Invalid(
                "into_best_latent_model requires a latent-space OmniTrainer constructed via OmniTrainer::new_latent"
                    .into(),
            ));
        };
        let best_omni = self.into_best_model()?;
        let vae = prepare_frozen_vae(vae, best_omni.weight_dtype(), best_omni.device())?;
        LatentOmniModel::new(best_omni, vae)
    }

    /// Borrow the pre-encoded [`LatentEpisodeCache`] when training in latent space.
    pub fn latent_cache(&self) -> Option<&Arc<LatentEpisodeCache>> {
        match &self.source {
            TrainDataSource::World { loader: WorldLoader::Latent(loader), .. } => Some(loader.cache()),
            _ => None,
        }
    }

    /// Borrow the frozen [`WorldVae`] codec when training in latent space.
    pub fn vae(&self) -> Option<&WorldVae> {
        self.vae.as_ref()
    }
}
