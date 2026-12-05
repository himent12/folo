//! Rectified Flow world-model trainer with WSD schedule, `PC-PEMA`, AMP + `GradScaler`,
//! latent-space pre-encoded episode training, RAM frame caching, sequence augmentation,
//! `WorldEvent` streaming, cancellation, and bit-exact `.folo` checkpoint resume.

use std::collections::BTreeMap;
use std::path::Path;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Instant;

use folo_api::{WorldEpoch, WorldEvent, WorldLoss, WorldStep};
use folo_core::rng::Rng;
use folo_data::world::{ActionSpace, SequenceBatch, WorldDataset};
use folo_nn::amp::GradScaler;
use folo_nn::io::{BestState, RngState};
use folo_nn::optim::{GradAccumulator, Optimizer};
use folo_nn::{EmaState, LrSchedule, ModelEma, Module};

use super::batch::{apply_self_forcing, unpack_batch};
use super::config::{WorldTrainConfig, validate_dataset_action_compat, validate_resume_config_compat};
use super::latent::{
    LatentEpisodeCache, auto_latent_encode_batch, vae_fingerprint, validate_latent_cache_compat,
    validate_latent_vae_compat,
};
use super::source::{
    TrainBatchSource, build_latent_loader, build_sequence_loader, prepare_frozen_vae, validate_val_dataset,
};
use crate::codec::SpatialCodec;
use crate::error::{Result, WorldError};
use crate::eval::{WorldEvalConfig, WorldEvaluator};
use crate::flow::FlowObjective;
use crate::io::{
    WORLD_FORMAT_SPEC, WorldCheckpointParts, WorldWeightsMeta, inspect_world_meta, resume_world_checkpoint,
    save_world_checkpoint, save_world_weights,
};
use crate::model::{FlowWorldModel, LatentFlowWorldModel};
use crate::rollout::RolloutEngine;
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

    /// Resume pixel-space training bit-exactly from a saved `.folo` world checkpoint.
    ///
    /// Trajectory-defining settings (`model` architecture/action/size, `flow`, `augment`, `optimizer`,
    /// `batch_size`, `grad_accum_steps`, `bptt_steps`, `terminal_oversample`, `self_forcing_prob`,
    /// `lr0`, `lrf`, `weight_decay`, `warmup_iters`, `wsd_*`, `grad_clip`, `use_ema`, `ema_power`,
    /// `amp`, `seed`) must match the saved checkpoint; runtime/output overrides (`epochs`, `device`,
    /// `save_dir`, `eval_every`, `eval_episodes`, `eval_horizon`, `sample`, `loader_workers`,
    /// `cache_ram`, `model.grad_checkpoint`) are permitted.
    pub fn resume(
        ckpt_path: impl AsRef<Path>,
        cfg: WorldTrainConfig,
        train_ds: Arc<dyn WorldDataset>,
        val_ds: Option<Arc<dyn WorldDataset>>,
    ) -> Result<Self> {
        let ckpt_meta = inspect_world_meta(&ckpt_path)?;
        if ckpt_meta.model.latent_space {
            return Err(WorldError::Invalid(
                "checkpoint is a latent-space world model; use WorldTrainer::resume_latent with a WorldVae"
                    .into(),
            ));
        }
        let train_space = train_ds.action_space().clone();
        let mut trainer = Self::new_with_spec(cfg, ckpt_meta.spec, train_ds, val_ds)?;
        trainer.restore_from_checkpoint(&ckpt_path, &train_space)?;
        Ok(trainer)
    }

    /// Resume latent-space training bit-exactly from a saved latent `.folo` world checkpoint paired
    /// with the same frozen [`WorldVae`].
    pub fn resume_latent(
        ckpt_path: impl AsRef<Path>,
        cfg: WorldTrainConfig,
        vae: WorldVae,
        train_ds: Arc<dyn WorldDataset>,
        val_ds: Option<Arc<dyn WorldDataset>>,
    ) -> Result<Self> {
        let ckpt_meta = inspect_world_meta(&ckpt_path)?;
        if !ckpt_meta.model.latent_space {
            return Err(WorldError::Invalid(
                "checkpoint is a pixel-space world model; use WorldTrainer::resume instead of resume_latent"
                    .into(),
            ));
        }
        if !ckpt_meta.model.same_architecture(&cfg.model) {
            return Err(WorldError::Invalid(
                "cannot resume: model architecture/config does not match checkpoint".into(),
            ));
        }
        let train_space = train_ds.action_space().clone();
        if let Some(ref saved_space) = ckpt_meta.action_space
            && saved_space != &train_space
        {
            return Err(WorldError::Invalid(format!(
                "cannot resume: dataset action space {train_space:?} does not match checkpoint action space {saved_space:?}"
            )));
        }
        let mut trainer = Self::new_latent_with_spec(cfg, ckpt_meta.spec, vae, train_ds, val_ds)?;
        trainer.restore_from_checkpoint(&ckpt_path, &train_space)?;
        Ok(trainer)
    }

    fn restore_from_checkpoint(
        &mut self,
        ckpt_path: impl AsRef<Path>,
        train_space: &ActionSpace,
    ) -> Result<()> {
        let ema_ref: Option<&mut dyn EmaState> = match self.ema.as_mut() {
            Some(e) => Some(e),
            None => None,
        };
        let resumed = resume_world_checkpoint(&ckpt_path, &self.model, self.optimizer.as_mut(), ema_ref)?;

        let saved_cfg: WorldTrainConfig = serde_json::from_value(resumed.resumed.train_config.clone())
            .map_err(|e| WorldError::Invalid(format!("checkpoint folo.train config is invalid: {e}")))?;
        validate_resume_config_compat(&saved_cfg, &self.cfg)?;

        if let Some(ref vae) = self.vae
            && let Some(saved_fp) =
                resumed.resumed.train_config.get("vae_fingerprint").and_then(|v| v.as_u64())
        {
            let cur_fp = vae_fingerprint(vae)?;
            if saved_fp != cur_fp {
                return Err(WorldError::Invalid(
                    "cannot resume: WorldVae config (including latent_scale) or weights do not match checkpoint"
                        .into(),
                ));
            }
        }

        if let Some(ref saved_space) = resumed.meta.action_space
            && saved_space != train_space
        {
            return Err(WorldError::Invalid(format!(
                "cannot resume: dataset action space {train_space:?} does not match checkpoint action space {saved_space:?}"
            )));
        }

        let want_sched = self.schedule.contract();
        let got_sched = resumed.resumed.schedule.contract();
        if want_sched.steps_per_epoch != got_sched.steps_per_epoch || want_sched.kind != got_sched.kind {
            return Err(WorldError::Invalid(format!(
                "cannot resume: checkpoint schedule ({} epochs x {} steps, {:?}) does not match dataset/config ({} epochs x {} steps, {:?})",
                got_sched.epochs,
                got_sched.steps_per_epoch,
                got_sched.kind,
                want_sched.epochs,
                want_sched.steps_per_epoch,
                want_sched.kind
            )));
        }
        if want_sched.epochs < got_sched.epochs {
            return Err(WorldError::Invalid(format!(
                "cannot resume: requested epochs ({}) is smaller than checkpoint schedule epochs ({})",
                want_sched.epochs, got_sched.epochs
            )));
        }

        match (self.cfg.amp, resumed.scaler) {
            (true, Some(sc)) => self.scaler = Some(sc),
            (true, None) => {
                return Err(WorldError::Invalid(
                    "checkpoint was saved with amp=true but is missing folo.amp scaler state".into(),
                ));
            }
            (false, Some(_)) => {
                return Err(WorldError::Invalid(
                    "checkpoint contains folo.amp scaler state and cannot be resumed with amp=false".into(),
                ));
            }
            (false, None) => self.scaler = None,
        }
        if !resumed.resumed.rng.streams.contains_key("flow") {
            return Err(WorldError::Invalid("checkpoint folo.rng is missing required `flow` stream".into()));
        }

        self.schedule = if want_sched.epochs > got_sched.epochs {
            let mut extended = got_sched.clone();
            extended.epochs = want_sched.epochs;
            LrSchedule::from_contract(extended)?
        } else {
            resumed.resumed.schedule
        };
        self.meta = resumed.meta;
        self.meta.model.grad_checkpoint = self.cfg.model.grad_checkpoint;
        self.meta.default_solver = self.cfg.sample.solver;
        self.meta.default_denoise_steps = self.cfg.sample.num_steps;
        // Pre-BPTT-Self-Forcing checkpoints omit `"bptt_self_forcing"` and were trained purely
        // teacher-forced; default missing markers to `false` so resume stays bit-exact.
        self.bptt_self_forcing =
            resumed.resumed.train_config.get("bptt_self_forcing").and_then(|v| v.as_bool()).unwrap_or(false);
        self.rng = resumed.resumed.rng;
        self.start_epoch = resumed.resumed.epoch as u32;
        self.best = resumed.resumed.best;
        self.best_from_val = resumed.best_from_val.unwrap_or_else(|| match self.best.fitness {
            Some(v) if v > 0.0 => true,
            Some(v) if v < 0.0 => false,
            _ => self.val_ds.is_some() && self.cfg.eval_every > 0,
        });

        // If resuming into a different save directory, carry over the matching `best.folo` artifact
        // when present so the new directory is not left without a best checkpoint if later epochs do
        // not surpass the restored best metric.
        if let Some(ref save_dir) = self.cfg.save_dir {
            let dst_best = save_dir.join("weights").join("best.folo");
            if !dst_best.exists()
                && let Some(src_best) = ckpt_path.as_ref().parent().map(|p| p.join("best.folo"))
                && src_best.is_file()
            {
                if let Some(parent) = dst_best.parent() {
                    std::fs::create_dir_all(parent)?;
                }
                std::fs::copy(&src_best, &dst_best)?;
            }
        }

        self.model.train();
        Ok(())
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

    /// Save a resumable `.folo` world checkpoint at `epoch` completed epochs.
    pub fn save_checkpoint(&self, path: impl AsRef<Path>, epoch: u64) -> Result<()> {
        let mut train_json = serde_json::to_value(&self.cfg)
            .map_err(|e| WorldError::Invalid(format!("serialising train config: {e}")))?;
        if let Some(obj) = train_json.as_object_mut() {
            obj.insert("bptt_self_forcing".into(), serde_json::Value::from(self.bptt_self_forcing));
            if let Some(ref vae) = self.vae {
                let fp = vae_fingerprint(vae)?;
                obj.insert("vae_fingerprint".into(), serde_json::Value::from(fp));
            }
        }
        let ema_ref: Option<&dyn EmaState> = match self.ema.as_ref() {
            Some(e) => Some(e),
            None => None,
        };
        let parts = WorldCheckpointParts {
            model: &self.model,
            meta: &self.meta,
            ema: ema_ref,
            optimizer: self.optimizer.as_ref(),
            schedule: &self.schedule,
            scaler: self.scaler.as_ref(),
            rng: &self.rng,
            epoch,
            best: self.best,
            best_from_val: self.best_from_val,
            train_config: &train_json,
            metrics: None,
        };
        save_world_checkpoint(path, &parts)
    }

    /// Save inference weights (`folo.kind = "weights"`) from either EMA (if enabled and requested) or live.
    pub fn save_weights(&self, path: impl AsRef<Path>, use_ema: bool) -> Result<()> {
        let m = if use_ema { self.ema_model().unwrap_or(&self.model) } else { &self.model };
        save_world_weights(path, m, &self.meta, None)
    }

    /// Run one full training micro-batch + optimizer step directly (useful for tests & custom loops).
    ///
    /// For latent-space trainers (`self.vae().is_some()`), `batch.frames` must already be in the
    /// paired [`WorldVae`]'s latent space with spatial dimensions `[H / downsample, W / downsample]`.
    pub fn step_batch(&mut self, batch: &SequenceBatch) -> Result<WorldLoss> {
        if let Some(ref vae) = self.vae {
            let ds = vae.spatial_downsample();
            let [w, h] = self.cfg.model.image_size;
            let (exp_h, exp_w) = ((h as usize) / ds, (w as usize) / ds);
            if batch.shape[2] != self.cfg.model.latent_channels
                || batch.shape[3] != exp_h
                || batch.shape[4] != exp_w
            {
                return Err(WorldError::Invalid(format!(
                    "step_batch: latent trainer expects [B, T, {}, {exp_h}, {exp_w}], got {:?}",
                    self.cfg.model.latent_channels, batch.shape
                )));
            }
        }
        let n = batch.len().max(1);
        let (loss, finite) = self.forward_backward_microbatch(batch, n as f32, 0)?;
        self.apply_optimizer_step(n, finite)?;
        Ok(loss)
    }

    /// Run all remaining epochs (`start_epoch..cfg.epochs`).
    pub fn train(&mut self) -> Result<WorldTrainSummary> {
        let total_epochs = self.cfg.epochs;
        let batches_per_epoch = self.source.batches_per_epoch();
        let steps_per_epoch = batches_per_epoch.div_ceil(self.cfg.grad_accum_steps) as u64;
        let total_steps = (total_epochs as u64).saturating_mul(steps_per_epoch);

        let mut final_loss = WorldLoss { flow: 0.0, reward: 0.0, done: 0.0, total: 0.0 };
        let mut epochs_done = self.start_epoch;
        let mut stopped = false;

        if let Some(ref dir) = self.cfg.save_dir {
            std::fs::create_dir_all(dir.join("weights"))?;
        }

        for epoch in self.start_epoch..total_epochs {
            if self.is_stopped() {
                stopped = true;
                break;
            }
            let epoch_start = Instant::now();
            self.model.train();

            let mut sum_flow = 0.0f64;
            let mut sum_rew = 0.0f64;
            let mut sum_done = 0.0f64;
            let mut sum_total = 0.0f64;
            let mut epoch_samples = 0u64;

            let mut accum_in_window = 0usize;
            let mut window_samples = 0usize;
            let mut window_flow = 0.0f64;
            let mut window_rew = 0.0f64;
            let mut window_done = 0.0f64;
            let mut window_total = 0.0f64;
            let mut window_finite = true;
            let mut window_t0 = Instant::now();

            let iter = self.source.epoch(epoch);
            for (batch_idx, batch_res) in iter.enumerate() {
                if self.is_stopped() {
                    stopped = true;
                    break;
                }
                let batch = batch_res?;
                let b_n = batch.len();
                if b_n == 0 {
                    continue;
                }
                if accum_in_window == 0 {
                    window_t0 = Instant::now();
                }
                // Weight each microbatch by its sample count so short tail batches never overweight the window.
                let (bl, mb_finite) =
                    self.forward_backward_microbatch(&batch, b_n as f32, self.loader_prefix_offset)?;
                let w = b_n as f64;
                sum_flow += bl.flow as f64 * w;
                sum_rew += bl.reward as f64 * w;
                sum_done += bl.done as f64 * w;
                sum_total += bl.total as f64 * w;
                epoch_samples += b_n as u64;

                window_flow += bl.flow as f64 * w;
                window_rew += bl.reward as f64 * w;
                window_done += bl.done as f64 * w;
                window_total += bl.total as f64 * w;
                window_samples += b_n;
                window_finite &= mb_finite;
                accum_in_window += 1;

                let is_last_batch = batch_idx + 1 == batches_per_epoch;
                if accum_in_window >= self.cfg.grad_accum_steps || is_last_batch {
                    let stepped = self.apply_optimizer_step(window_samples, window_finite)?;
                    let win_n = window_samples.max(1) as f64;
                    let win_loss = WorldLoss {
                        flow: (window_flow / win_n) as f32,
                        reward: (window_rew / win_n) as f32,
                        done: (window_done / win_n) as f32,
                        total: (window_total / win_n) as f32,
                    };
                    let elapsed_s = window_t0.elapsed().as_secs_f64().max(1e-6);

                    accum_in_window = 0;
                    window_samples = 0;
                    window_flow = 0.0;
                    window_rew = 0.0;
                    window_done = 0.0;
                    window_total = 0.0;
                    window_finite = true;

                    if stepped {
                        let step = self.optimizer.step_count();
                        let samples_per_s = (win_n / elapsed_s) as f32;
                        let rem_steps = total_steps.saturating_sub(step);
                        let eta_s = rem_steps as f64 * elapsed_s;
                        let lr = self.optimizer.groups().first().map_or(self.cfg.lr0, |g| g.lr) as f32;

                        self.emit(WorldEvent::Step(WorldStep {
                            epoch: epoch + 1,
                            step,
                            lr,
                            loss: win_loss,
                            samples_per_s,
                            eta_s,
                            steps_per_epoch,
                            epochs: total_epochs,
                        }));
                    }
                }
            }

            if stopped {
                self.acc.zero();
                break;
            }

            let denom = epoch_samples.max(1) as f64;
            final_loss = WorldLoss {
                flow: (sum_flow / denom) as f32,
                reward: (sum_rew / denom) as f32,
                done: (sum_done / denom) as f32,
                total: (sum_total / denom) as f32,
            };
            epochs_done = epoch + 1;

            // Optional validation pass (always on raw un-augmented RGB `val_ds`).
            let should_eval = self.val_ds.is_some()
                && self.cfg.eval_every > 0
                && (epochs_done.is_multiple_of(self.cfg.eval_every) || epochs_done == total_epochs);

            let (val_psnr, val_ssim, copy_last_delta, acs_acc, acs_div, rollout_metrics) = if should_eval {
                let eval_res = self.run_validation()?;
                let r = eval_res.report;
                (r.psnr_1step, r.ssim_1step, r.copy_last_delta_psnr, r.acs_acc, r.acs_div, r.rollout)
            } else {
                (None, 0.0, None, 0.0, 0.0, Vec::new())
            };

            // Track best epoch (higher finite 1-step PSNR if validation ran, otherwise lower finite train loss).
            // Validation PSNR is capped at `MAX_EVAL_PSNR_DB` (100 dB) so exact matches rank highest.
            let (fitness, from_val) = match val_psnr {
                Some(p) if p.is_finite() => (p as f64, true),
                _ => (-(final_loss.total as f64), false),
            };
            let is_best = fitness.is_finite()
                && if from_val && !self.best_from_val {
                    true
                } else if !from_val && self.best_from_val {
                    false
                } else {
                    self.best.fitness.is_none_or(|prev| !prev.is_finite() || fitness > prev)
                };
            if is_best {
                self.best = BestState { epoch: epochs_done as i64, fitness: Some(fitness) };
                self.best_from_val = from_val;
            }

            if let Some(ref dir) = self.cfg.save_dir {
                let wdir = dir.join("weights");
                self.save_checkpoint(wdir.join("last.folo"), epochs_done as u64)?;
                if is_best {
                    self.save_weights(wdir.join("best.folo"), true)?;
                }
            }

            self.emit(WorldEvent::Epoch(WorldEpoch {
                epoch: epochs_done,
                train_loss: final_loss,
                val_psnr_1step: val_psnr,
                val_ssim_1step: val_ssim,
                copy_last_delta_psnr: copy_last_delta,
                acs_acc,
                acs_div,
                rollout: rollout_metrics,
                duration_s: epoch_start.elapsed().as_secs_f64(),
            }));
        }

        let (best_epoch, best_val_psnr) = if self.best.epoch > 0 {
            let bp = self.best_from_val.then(|| self.best.fitness.map(|v| v as f32)).flatten();
            (Some(self.best.epoch as u32), bp)
        } else {
            (None, None)
        };

        Ok(WorldTrainSummary {
            epochs_completed: epochs_done,
            steps_completed: self.optimizer.step_count(),
            final_train_loss: final_loss,
            best_val_psnr,
            best_epoch,
            stopped,
        })
    }

    fn forward_backward_microbatch(
        &mut self,
        batch: &SequenceBatch,
        loss_scale_factor: f32,
        prefix_offset: usize,
    ) -> Result<(WorldLoss, bool)> {
        let step_count = self.optimizer.step_count();
        let can_self_force = self.cfg.bptt_steps == 1
            && prefix_offset > 0
            && self.cfg.self_forcing_prob > 0.0
            && batch.shape[1] > prefix_offset + self.cfg.model.context_len
            && step_count >= self.cfg.warmup_iters;
        let bptt_self_forcing_prob = if self.cfg.bptt_steps > 1
            && self.bptt_self_forcing
            && self.cfg.self_forcing_prob > 0.0
            && step_count >= self.cfg.warmup_iters
        {
            self.cfg.self_forcing_prob
        } else {
            0.0
        };
        let flow_rng = self
            .rng
            .streams
            .get_mut("flow")
            .ok_or_else(|| WorldError::Invalid("missing `flow` RNG stream".into()))?;

        let (total_opt, loss, finite) = if self.cfg.bptt_steps > 1 {
            let _amp = self.cfg.amp.then(folo_core::autocast);
            super::memory::compute_bptt_microbatch(
                &self.objective,
                &self.model,
                batch,
                &self.cfg.model,
                super::memory::BpttOptions {
                    bptt_steps: self.cfg.bptt_steps,
                    has_rewards: self.train_has_rewards,
                    has_dones: self.train_has_dones,
                    self_forcing_prob: bptt_self_forcing_prob,
                    device: self.cfg.device,
                },
                flow_rng,
            )?
        } else {
            let do_self_force = can_self_force && flow_rng.next_f32() < self.cfg.self_forcing_prob;
            let ((x1, mut ctx, act, rew, done), sf_prev) = unpack_batch(
                batch,
                &self.cfg.model,
                prefix_offset,
                self.train_has_rewards,
                self.train_has_dones,
                do_self_force,
                self.cfg.device,
            )?;
            if let Some(ref prev) = sf_prev {
                ctx = apply_self_forcing(&self.model, &ctx, prev, self.cfg.amp, flow_rng)?;
            }
            let fl = {
                let _amp = self.cfg.amp.then(folo_core::autocast);
                self.objective.compute_loss(
                    &self.model,
                    &x1,
                    &ctx,
                    &act,
                    rew.as_ref(),
                    done.as_ref(),
                    flow_rng,
                )?
            };
            let loss =
                WorldLoss { flow: fl.velocity, reward: fl.reward, done: fl.done, total: fl.total_value };
            let ok = fl.total_value.is_finite();
            (ok.then_some(fl.total), loss, ok)
        };

        let Some(total) = total_opt.filter(|_| finite) else {
            return Ok((loss, false));
        };

        let mut scaled =
            if (loss_scale_factor - 1.0).abs() > 1e-7 { total.mul_scalar(loss_scale_factor)? } else { total };
        if let Some(ref sc) = self.scaler {
            scaled = scaled.mul_scalar(sc.scale() as f32)?;
        }
        let grads = scaled.backward()?;
        self.acc.add(&grads)?;

        Ok((loss, true))
    }

    fn apply_optimizer_step(&mut self, window_samples: usize, window_finite: bool) -> Result<bool> {
        let clip = self.cfg.grad_clip as f64;
        let inv_samples = 1.0f32 / (window_samples.max(1) as f32);
        let finite = if let Some(ref mut sc) = self.scaler {
            let ok = window_finite && self.acc.unscale_clip(sc.inv_scale() * inv_samples, clip)?;
            sc.update(!ok);
            ok
        } else {
            // Gate F32 updates on the exact same gradient finiteness check as AMP (with scale = 1.0).
            window_finite && self.acc.unscale_clip(inv_samples, clip)?
        };

        if finite {
            self.schedule.apply(self.optimizer.as_mut());
            self.optimizer.step(&self.acc)?;
            let lf = self.schedule.effective_lf(self.schedule.step());
            if let Some(ref mut ema) = self.ema {
                ema.update_with_lf(&self.model, lf)?;
            }
            self.schedule.advance();
        }
        self.acc.zero();
        Ok(finite)
    }

    fn run_validation(&self) -> Result<crate::eval::WorldEvalResult> {
        let val_ds = self.val_ds.as_ref().expect("checked");
        let eval_model = self.clone_eval_model()?;
        let eval_cfg = WorldEvalConfig {
            sample: self.cfg.sample,
            horizon: self.cfg.eval_horizon,
            max_episodes: self.cfg.eval_episodes,
            counterfactual_pairs: self.cfg.eval_episodes.min(4),
            counterfactual_horizon: self.cfg.eval_horizon.min(4),
            entity_color_tol: 36,
            seed: self.cfg.seed ^ 0xE7A2,
        };
        if let Some(ref vae) = self.vae {
            let eval_vae = vae.clone_weights()?;
            eval_vae.eval();
            let latent_model = LatentFlowWorldModel::new(eval_model, eval_vae)?;
            let mut engine = RolloutEngine::new(latent_model, self.cfg.sample, self.cfg.seed ^ 0xE7A1)?;
            WorldEvaluator::evaluate_dataset(&mut engine, val_ds.as_ref(), &eval_cfg)
        } else {
            let mut engine = RolloutEngine::new(eval_model, self.cfg.sample, self.cfg.seed ^ 0xE7A1)?;
            WorldEvaluator::evaluate_dataset(&mut engine, val_ds.as_ref(), &eval_cfg)
        }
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
