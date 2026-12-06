//! Rectified Flow world-model trainer with WSD schedule, `PC-PEMA`, AMP + `GradScaler`,
//! latent-space pre-encoded episode training, RAM frame caching, sequence augmentation,
//! `WorldEvent` streaming, cancellation, and bit-exact `.folo` checkpoint resume.

mod checkpoint;
mod loop_exec;

use std::collections::BTreeMap;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use folo_api::{WorldEvent, WorldLoss};
use folo_core::rng::Rng;
use folo_data::world::{ActionSpace, WorldDataset};
use folo_nn::amp::GradScaler;
use folo_nn::io::{BestState, RngState};
use folo_nn::optim::{GradAccumulator, Optimizer};
use folo_nn::{LrSchedule, ModelEma, Module};

use super::config::{WorldTrainConfig, validate_dataset_action_compat};
use super::latent::{
    LatentEpisodeCache, auto_latent_encode_batch, validate_latent_cache_compat, validate_latent_vae_compat,
};
use super::source::{
    TrainBatchSource, build_latent_loader, build_sequence_loader, prepare_frozen_vae, validate_val_dataset,
};
use crate::error::{Result, WorldError};
use crate::flow::FlowObjective;
use crate::io::{WORLD_FORMAT_SPEC, WorldWeightsMeta};
use crate::model::{FlowWorldModel, LatentFlowWorldModel};
use crate::vae::WorldVae;

/// Summary returned when [`WorldTrainer::train`] finishes or is stopped cleanly.
#[derive(Debug, Clone)]
pub struct WorldTrainSummary {
    /// Total epochs completed (including prior epochs when resumed).
    pub epochs_completed: u32,
    /// Total optimizer steps completed.
    pub steps_completed: u64,
    /// Mean training loss of the final completed epoch.
    pub final_train_loss: WorldLoss,
    /// Best 1-step validation PSNR observed, if validation ran.
    pub best_val_psnr: Option<f32>,
    /// 1-based epoch number achieving `best_val_psnr`.
    pub best_epoch: Option<u32>,
    /// True if training terminated early via the stop flag.
    pub stopped: bool,
}

type EventCallback = Box<dyn FnMut(WorldEvent) + Send>;

/// Deterministic Rectified Flow trainer for pixel-space and latent-space [`FlowWorldModel`]s.
pub struct WorldTrainer {
    cfg: WorldTrainConfig,
    meta: WorldWeightsMeta,
    model: FlowWorldModel,
    ema: Option<ModelEma<FlowWorldModel>>,
    vae: Option<WorldVae>,
    optimizer: Box<dyn Optimizer>,
    schedule: LrSchedule,
    acc: GradAccumulator,
    scaler: Option<GradScaler>,
    objective: FlowObjective,
    source: TrainBatchSource,
    loader_prefix_offset: usize,
    bptt_self_forcing: bool,
    train_has_rewards: bool,
    train_has_dones: bool,
    val_ds: Option<Arc<dyn WorldDataset>>,
    rng: RngState,
    start_epoch: u32,
    best: BestState,
    best_from_val: bool,
    stop: Option<Arc<AtomicBool>>,
    on_event: Option<EventCallback>,
}

impl WorldTrainer {
    /// Create a fresh pixel-space [`WorldTrainer`] over `train_ds` (and optional `val_ds`).
    pub fn new(
        cfg: WorldTrainConfig,
        train_ds: Arc<dyn WorldDataset>,
        val_ds: Option<Arc<dyn WorldDataset>>,
    ) -> Result<Self> {
        Self::new_with_spec(cfg, WORLD_FORMAT_SPEC, train_ds, val_ds)
    }

    /// Create a fresh latent-space [`WorldTrainer`] pairing a latent [`FlowWorldModel`]
    /// (`cfg.model.latent_space == true`) with a frozen [`WorldVae`].
    ///
    /// Pre-encodes all training episodes once up front into a [`LatentEpisodeCache`] via batched
    /// `no_grad` passes on `cfg.device`, so training epochs run directly on cached latents without
    /// re-running `WorldVae::encode`. During in-loop validation (`eval_every > 0`), wraps the eval
    /// model with a cloned `WorldVae` inside [`LatentFlowWorldModel`] to compute pixel-space PSNR/SSIM/ACS.
    pub fn new_latent(
        cfg: WorldTrainConfig,
        vae: WorldVae,
        train_ds: Arc<dyn WorldDataset>,
        val_ds: Option<Arc<dyn WorldDataset>>,
    ) -> Result<Self> {
        Self::new_latent_with_spec(cfg, WORLD_FORMAT_SPEC, vae, train_ds, val_ds)
    }

    /// Create a fresh latent-space [`WorldTrainer`] reusing an already-built [`LatentEpisodeCache`].
    pub fn new_latent_from_cache(
        cfg: WorldTrainConfig,
        vae: WorldVae,
        cache: Arc<LatentEpisodeCache>,
        val_ds: Option<Arc<dyn WorldDataset>>,
    ) -> Result<Self> {
        Self::new_latent_from_cache_with_spec(cfg, WORLD_FORMAT_SPEC, vae, cache, val_ds)
    }

    fn new_with_spec(
        cfg: WorldTrainConfig,
        format_spec: u32,
        train_ds: Arc<dyn WorldDataset>,
        val_ds: Option<Arc<dyn WorldDataset>>,
    ) -> Result<Self> {
        cfg.validate()?;
        if cfg.model.latent_space || cfg.model.latent_channels != 3 {
            return Err(WorldError::Invalid(format!(
                "WorldTrainer::new trains pixel-space RGB models only (got latent_space={}, latent_channels={}); use WorldTrainer::new_latent with a WorldVae",
                cfg.model.latent_space, cfg.model.latent_channels
            )));
        }
        validate_dataset_action_compat(&cfg.model.action, train_ds.action_space())?;
        cfg.augment.validate(train_ds.action_space())?;
        validate_val_dataset(&cfg, train_ds.action_space(), val_ds.as_deref())?;

        let train_has_rewards = train_ds.has_rewards();
        let train_has_dones = train_ds.has_dones();
        let action_space = train_ds.action_space().clone();
        let (loader, loader_prefix_offset) = build_sequence_loader(train_ds, &cfg)?;
        Self::finish_construct(
            cfg,
            format_spec,
            None,
            TrainBatchSource::Pixel(loader),
            loader_prefix_offset,
            action_space,
            train_has_rewards,
            train_has_dones,
            val_ds,
        )
    }

    fn new_latent_with_spec(
        cfg: WorldTrainConfig,
        format_spec: u32,
        vae: WorldVae,
        train_ds: Arc<dyn WorldDataset>,
        val_ds: Option<Arc<dyn WorldDataset>>,
    ) -> Result<Self> {
        cfg.validate()?;
        validate_latent_vae_compat(&cfg.model, &vae)?;
        if cfg.augment.hsv.iter().any(|&g| g > 0.0) {
            return Err(WorldError::Invalid(
                "latent pre-encoded training does not support pixel-space HSV augmentation (set augment.hsv = [0.0, 0.0, 0.0])"
                    .into(),
            ));
        }
        validate_dataset_action_compat(&cfg.model.action, train_ds.action_space())?;
        cfg.augment.validate(train_ds.action_space())?;
        validate_val_dataset(&cfg, train_ds.action_space(), val_ds.as_deref())?;

        let vae = prepare_frozen_vae(vae, cfg.device)?;
        let include_flipped = cfg.augment.flip_lr > 0.0;
        let encode_batch = auto_latent_encode_batch(&vae, cfg.model.image_size);
        let cache = Arc::new(LatentEpisodeCache::build_with_flip(
            train_ds.as_ref(),
            &vae,
            cfg.model.image_size,
            encode_batch,
            include_flipped,
        )?);
        Self::new_latent_from_cache_with_spec(cfg, format_spec, vae, cache, val_ds)
    }

    fn new_latent_from_cache_with_spec(
        cfg: WorldTrainConfig,
        format_spec: u32,
        vae: WorldVae,
        cache: Arc<LatentEpisodeCache>,
        val_ds: Option<Arc<dyn WorldDataset>>,
    ) -> Result<Self> {
        cfg.validate()?;
        validate_latent_vae_compat(&cfg.model, &vae)?;
        if cfg.augment.hsv.iter().any(|&g| g > 0.0) {
            return Err(WorldError::Invalid(
                "latent pre-encoded training does not support pixel-space HSV augmentation (set augment.hsv = [0.0, 0.0, 0.0])"
                    .into(),
            ));
        }
        validate_dataset_action_compat(&cfg.model.action, cache.action_space())?;
        cfg.augment.validate(cache.action_space())?;
        validate_val_dataset(&cfg, cache.action_space(), val_ds.as_deref())?;
        validate_latent_cache_compat(&cfg.model, &vae, &cache, cfg.augment.flip_lr > 0.0)?;

        let vae = prepare_frozen_vae(vae, cfg.device)?;
        let train_has_rewards = cache.has_rewards();
        let train_has_dones = cache.has_dones();
        let action_space = cache.action_space().clone();
        let (loader, loader_prefix_offset) = build_latent_loader(cache, &cfg)?;
        Self::finish_construct(
            cfg,
            format_spec,
            Some(vae),
            TrainBatchSource::Latent(loader),
            loader_prefix_offset,
            action_space,
            train_has_rewards,
            train_has_dones,
            val_ds,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn finish_construct(
        cfg: WorldTrainConfig,
        format_spec: u32,
        vae: Option<WorldVae>,
        source: TrainBatchSource,
        loader_prefix_offset: usize,
        action_space: ActionSpace,
        train_has_rewards: bool,
        train_has_dones: bool,
        val_ds: Option<Arc<dyn WorldDataset>>,
    ) -> Result<Self> {
        let batches_per_epoch = source.batches_per_epoch();
        let steps_per_epoch = batches_per_epoch.div_ceil(cfg.grad_accum_steps) as u64;

        let mut init_rng = Rng::seed(folo_data::mix_seed(&[cfg.seed, 0x1717_0001]));
        let mut model = FlowWorldModel::new_for_spec(cfg.model.clone(), format_spec, &mut init_rng)?;
        if !cfg.device.is_cpu() {
            model.to_device(cfg.device)?;
        }
        model.train();

        let ema = if cfg.use_ema {
            let shadow = model.clone_structure(cfg.seed.wrapping_add(1))?;
            Some(ModelEma::with_power(shadow, &model, cfg.ema_power)?)
        } else {
            None
        };

        let optimizer = cfg.build_optimizer(&model)?;
        let schedule = cfg.build_schedule(steps_per_epoch)?;
        let acc = GradAccumulator::new(&model.parameters());
        let scaler = cfg.amp.then(GradScaler::new);
        let objective = FlowObjective::new(cfg.flow.clone())?;
        let meta = WorldWeightsMeta::new_with_spec(
            cfg.model.clone(),
            format_spec,
            cfg.sample.solver,
            cfg.sample.num_steps,
            Some(action_space),
        )?;
        let rng = RngState {
            seed: cfg.seed,
            streams: BTreeMap::from([(
                "flow".to_string(),
                Rng::seed(folo_data::mix_seed(&[cfg.seed, 0xF100_0001])),
            )]),
        };

        Ok(Self {
            cfg,
            meta,
            model,
            ema,
            vae,
            optimizer,
            schedule,
            acc,
            scaler,
            objective,
            source,
            loader_prefix_offset,
            bptt_self_forcing: true,
            train_has_rewards,
            train_has_dones,
            val_ds,
            rng,
            start_epoch: 0,
            best: BestState::default(),
            best_from_val: false,
            stop: None,
            on_event: None,
        })
    }

    /// Attach an event listener receiving [`WorldEvent::Step`] and [`WorldEvent::Epoch`].
    pub fn with_event_callback(mut self, cb: impl FnMut(WorldEvent) + Send + 'static) -> Self {
        self.on_event = Some(Box::new(cb));
        self
    }

    /// Attach a cooperative cancellation flag checked before each batch and epoch.
    pub fn with_stop_flag(mut self, stop: Arc<AtomicBool>) -> Self {
        self.stop = Some(stop);
        self
    }

    /// Borrow the live training model.
    pub fn model(&self) -> &FlowWorldModel {
        &self.model
    }

    /// Borrow the EMA shadow model, if enabled.
    pub fn ema_model(&self) -> Option<&FlowWorldModel> {
        self.ema.as_ref().map(ModelEma::module)
    }

    /// Borrow the frozen [`WorldVae`] paired with this trainer, if training in latent space.
    pub fn vae(&self) -> Option<&WorldVae> {
        self.vae.as_ref()
    }

    /// Borrow the pre-encoded [`LatentEpisodeCache`], if training in latent space.
    pub fn latent_cache(&self) -> Option<&Arc<LatentEpisodeCache>> {
        self.source.latent_cache()
    }

    /// Optimizer steps completed so far.
    pub fn step_count(&self) -> u64 {
        self.optimizer.step_count()
    }

    /// Current training metadata stored in saved `.folo` files.
    pub fn weights_meta(&self) -> &WorldWeightsMeta {
        &self.meta
    }

    /// Consume the trainer and return the live training model.
    pub fn into_model(self) -> FlowWorldModel {
        self.model
    }

    /// Consume the trainer and return the EMA model if enabled, otherwise the live model.
    pub fn into_best_model(self) -> FlowWorldModel {
        match self.ema {
            Some(ema) => {
                let shadow = self.model.clone_structure(self.cfg.seed).expect("matching structure");
                let _g = folo_core::no_grad();
                for (dst, src) in shadow.named_tensors().iter().zip(ema.module().named_tensors()) {
                    dst.tensor.copy_from(&src.tensor).expect("copy ema tensor");
                }
                shadow.eval();
                shadow
            }
            None => {
                self.model.eval();
                self.model
            }
        }
    }

    /// Consume a latent-space trainer and pair its best (EMA or live) [`FlowWorldModel`] with its
    /// owned frozen [`WorldVae`] in a ready-to-rollout [`LatentFlowWorldModel`].
    pub fn into_latent_model(mut self) -> Result<LatentFlowWorldModel> {
        let vae = self.vae.take().ok_or_else(|| {
            WorldError::Invalid("into_latent_model called on a pixel-space WorldTrainer".into())
        })?;
        let flow = self.into_best_model();
        LatentFlowWorldModel::new(flow, vae)
    }

    fn clone_eval_model(&self) -> Result<FlowWorldModel> {
        let src = self.ema_model().unwrap_or(&self.model);
        let dst = src.clone_structure(self.cfg.seed)?;
        let _g = folo_core::no_grad();
        for (d, s) in dst.named_tensors().iter().zip(src.named_tensors()) {
            d.tensor.copy_from(&s.tensor)?;
        }
        dst.eval();
        Ok(dst)
    }

    fn is_stopped(&self) -> bool {
        self.stop.as_ref().is_some_and(|f| f.load(Ordering::Acquire))
    }

    fn emit(&mut self, event: WorldEvent) {
        if let Some(ref mut cb) = self.on_event {
            cb(event);
        }
    }
}
