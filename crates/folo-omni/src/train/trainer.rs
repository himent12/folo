//! Unified Vision-World trainer ([`OmniTrainer`]) supporting `Joint`, `VisionOnly`, and
//! `WorldSelfSupervised` modes with WSD schedule, `PC-PEMA`, AMP + `GradScaler`, truncated BPTT
//! through `SpatialMemoryCell`, Self-Forcing, Diffusion Forcing, RAM caching, and bit-exact `.folo`
//! checkpoint resume.

use std::collections::BTreeMap;
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Instant;

use folo_api::OmniTrainMode;
use folo_core::rng::Rng;
use folo_core::{Device, Tensor, no_grad};
use folo_data::world::{
    ActionSpace, FrameNormalize, SequenceBatch, SequenceLoader, SequenceLoaderConfig, StartPadding,
    WindowSampling, WorldDataset,
};
use folo_data::{Batch, CacheMode, DataLoader, Dataset, LoaderConfig};
use folo_nn::amp::GradScaler;
use folo_nn::io::{BestState, RngState};
use folo_nn::optim::{GradAccumulator, Optimizer};
use folo_nn::{LrSchedule, ModelEma, Module};
use folo_vision::loss::o2m_weight;
use folo_world::{RolloutEngine, WorldEvalConfig, WorldEvaluator, apply_context_noise};

use super::batch::{
    OmniBpttOptions, apply_self_forcing, compute_omni_bptt_microbatch, effective_self_forcing_prob,
    unpack_omni_batch,
};
use super::config::{
    OmniEpochReport, OmniTrainConfig, OmniTrainSummary, is_augment_active, validate_dataset_action_compat,
};
use crate::config::OmniModelConfig;
use crate::error::{OmniError, Result};
use crate::io::OmniWeightsMeta;
use crate::model::FoloOmniModel;
use crate::objective::{OmniLossValues, OmniObjective};

enum TrainDataSource {
    World {
        loader: SequenceLoader,
        loader_prefix_offset: usize,
        has_rewards: bool,
        has_dones: bool,
        val_ds: Option<Arc<dyn WorldDataset>>,
    },
    Vision {
        loader: DataLoader,
        val_loader: Option<DataLoader>,
    },
}

impl TrainDataSource {
    fn batches_per_epoch(&self) -> usize {
        match self {
            Self::World { loader, .. } => loader.batches_per_epoch(),
            Self::Vision { loader, .. } => loader.batches_per_epoch(),
        }
    }
}

/// Deterministic multi-task trainer for [`FoloOmniModel`] supporting `Joint`, `VisionOnly`, and
/// `WorldSelfSupervised` training modes.
pub struct OmniTrainer {
    pub(super) cfg: OmniTrainConfig,
    pub(super) meta: OmniWeightsMeta,
    pub(super) model: FoloOmniModel,
    pub(super) ema: Option<ModelEma<FoloOmniModel>>,
    pub(super) optimizer: Box<dyn Optimizer>,
    pub(super) schedule: LrSchedule,
    acc: GradAccumulator,
    pub(super) scaler: Option<GradScaler>,
    objective: OmniObjective,
    source: TrainDataSource,
    pub(super) run_dir: Option<PathBuf>,
    pub(super) rng: RngState,
    pub(super) start_epoch: u32,
    pub(super) best: BestState,
    pub(super) best_from_val: bool,
    pub(super) best_val_psnr: Option<f32>,
    pub(super) best_val_det_loss: Option<f32>,
}

impl OmniTrainer {
    /// Construct a fresh [`OmniTrainer`] for `Joint` (with `load_boxes: true`) or
    /// `WorldSelfSupervised` training on a [`WorldDataset`].
    pub fn new_world(
        model: FoloOmniModel,
        train_ds: Arc<dyn WorldDataset>,
        val_ds: Option<Arc<dyn WorldDataset>>,
        cfg: OmniTrainConfig,
        run_dir: Option<PathBuf>,
    ) -> Result<Self> {
        if !matches!(cfg.mode, OmniTrainMode::Joint | OmniTrainMode::WorldSelfSupervised) {
            return Err(OmniError::Invalid(format!(
                "OmniTrainer::new_world requires Joint or WorldSelfSupervised mode, got {:?} (use OmniTrainer::new_vision for VisionOnly)",
                cfg.mode
            )));
        }
        let mcfg = model.config().clone();
        cfg.validate(&mcfg)?;
        if mcfg.latent_space || mcfg.latent_channels != 3 {
            return Err(OmniError::Invalid(format!(
                "OmniTrainer::new_world currently trains pixel-space RGB models only (got latent_space={}, latent_channels={})",
                mcfg.latent_space, mcfg.latent_channels
            )));
        }
        validate_dataset_action_compat(&mcfg.action, train_ds.action_space())?;
        cfg.augment.validate(train_ds.action_space())?;
        if let Some(ref vds) = val_ds {
            validate_dataset_action_compat(&mcfg.action, vds.action_space())?;
            if vds.action_space() != train_ds.action_space() {
                return Err(OmniError::Invalid(format!(
                    "validation action space {:?} does not match training action space {:?}",
                    vds.action_space(),
                    train_ds.action_space()
                )));
            }
        }

        let has_rewards = train_ds.has_rewards();
        let has_dones = train_ds.has_dones();
        let action_space = train_ds.action_space().clone();

        let effective_oversample =
            if mcfg.predict_reward_done && has_dones { cfg.terminal_oversample } else { 1 };
        let prefix_offset =
            if cfg.bptt_steps == 1 && cfg.self_forcing_prob > 0.0 { cfg.self_forcing_steps } else { 0 };
        let loader_context_len = mcfg.context_len.checked_add(prefix_offset).ok_or_else(|| {
            OmniError::Invalid(format!(
                "context_len ({}) + self_forcing_steps ({prefix_offset}) overflows usize",
                mcfg.context_len
            ))
        })?;
        let augment = is_augment_active(&cfg.augment).then(|| cfg.augment.clone());
        let cache = if cfg.cache_ram { CacheMode::Ram } else { CacheMode::None };
        let lcfg = SequenceLoaderConfig {
            batch_size: cfg.batch_size,
            context_len: loader_context_len,
            rollout_len: cfg.bptt_steps,
            frame_stride: 1,
            size: [mcfg.image_size[0] as u32, mcfg.image_size[1] as u32],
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
            load_boxes: cfg.mode == OmniTrainMode::Joint,
            cache,
            ..SequenceLoaderConfig::default()
        };
        let loader = SequenceLoader::new(train_ds, lcfg)?;
        if cfg.mode == OmniTrainMode::Joint {
            let Some(train_classes) = loader.box_classes() else {
                return Err(OmniError::Invalid(
                    "OmniTrainer::new_world in Joint mode requires a bounding-box sidecar (`*_boxes.json`); use WorldSelfSupervised for unboxed datasets"
                        .into(),
                ));
            };
            validate_dataset_classes("training world dataset", train_classes, &mcfg)?;
            if let Some(ref vds) = val_ds
                && let Some(val_sidecar) = vds.load_boxes()?
            {
                val_sidecar.validate()?;
                validate_dataset_classes("validation world dataset", &val_sidecar.classes, &mcfg)?;
                if val_sidecar.classes.as_slice() != train_classes {
                    return Err(OmniError::Invalid(format!(
                        "validation world dataset classes {:?} do not match training world dataset classes {train_classes:?}",
                        val_sidecar.classes
                    )));
                }
            }
        }
        let source = TrainDataSource::World {
            loader,
            loader_prefix_offset: prefix_offset,
            has_rewards,
            has_dones,
            val_ds,
        };
        Self::finish_construct(model, cfg, Some(action_space), source, run_dir)
    }

    /// Construct a fresh [`OmniTrainer`] for `VisionOnly` training on any standard YOLO/COCO/VOC or
    /// synthetic [`folo_data::Dataset`].
    pub fn new_vision(
        model: FoloOmniModel,
        train_ds: Arc<dyn Dataset>,
        val_ds: Option<Arc<dyn Dataset>>,
        cfg: OmniTrainConfig,
        run_dir: Option<PathBuf>,
    ) -> Result<Self> {
        if cfg.mode != OmniTrainMode::VisionOnly {
            return Err(OmniError::Invalid(format!(
                "OmniTrainer::new_vision requires OmniTrainMode::VisionOnly, got {:?}",
                cfg.mode
            )));
        }
        let mcfg = model.config().clone();
        cfg.validate(&mcfg)?;
        if mcfg.latent_space || mcfg.latent_channels != 3 {
            return Err(OmniError::Invalid(format!(
                "OmniTrainer::new_vision trains pixel-space RGB models only (got latent_space={}, latent_channels={})",
                mcfg.latent_space, mcfg.latent_channels
            )));
        }
        if mcfg.image_size[0] != mcfg.image_size[1] {
            return Err(OmniError::Invalid(format!(
                "OmniTrainer::new_vision requires square model image_size for DataLoader, got {:?}",
                mcfg.image_size
            )));
        }
        let imgsz = mcfg.image_size[0] as u32;
        let train_classes = train_ds.class_names();
        validate_dataset_classes("training vision dataset", train_classes, &mcfg)?;
        if let Some(ref vds) = val_ds {
            let val_classes = vds.class_names();
            validate_dataset_classes("validation vision dataset", val_classes, &mcfg)?;
            if val_classes != train_classes {
                return Err(OmniError::Invalid(format!(
                    "validation vision dataset classes {val_classes:?} do not match training vision dataset classes {train_classes:?}"
                )));
            }
        }
        let cache = if cfg.cache_ram { CacheMode::Ram } else { CacheMode::None };
        let loader = DataLoader::new(
            train_ds,
            LoaderConfig {
                batch_size: cfg.batch_size,
                imgsz,
                workers: cfg.loader_workers,
                shuffle: true,
                drop_last: false,
                seed: cfg.seed,
                augment: cfg.vision_augment,
                epochs: cfg.epochs,
                u8_images: false,
                cache,
                ..LoaderConfig::default()
            },
        )?;
        let val_loader = val_ds
            .map(|vds| {
                let mut vcfg = LoaderConfig::val(cfg.batch_size, imgsz);
                vcfg.workers = cfg.loader_workers;
                vcfg.seed = cfg.seed ^ 0xA11A;
                DataLoader::new(vds, vcfg)
            })
            .transpose()?;

        let source = TrainDataSource::Vision { loader, val_loader };
        Self::finish_construct(model, cfg, None, source, run_dir)
    }

    fn finish_construct(
        mut model: FoloOmniModel,
        cfg: OmniTrainConfig,
        action_space: Option<ActionSpace>,
        source: TrainDataSource,
        run_dir: Option<PathBuf>,
    ) -> Result<Self> {
        let batches_per_epoch = source.batches_per_epoch();
        let steps_per_epoch = batches_per_epoch.div_ceil(cfg.grad_accum_steps).max(1) as u64;

        if model.device() != cfg.device {
            model.to_device(cfg.device)?;
        }
        model.train();

        let ema = if cfg.use_ema {
            let shadow = model.clone_weights()?;
            Some(ModelEma::with_power(shadow, &model, cfg.ema_power)?)
        } else {
            None
        };

        let optimizer = cfg.build_optimizer(&model)?;
        let schedule = cfg.build_schedule(steps_per_epoch)?;
        let acc = GradAccumulator::new(&model.parameters());
        let scaler = cfg.amp.then(GradScaler::new);
        let objective = OmniObjective::new(cfg.objective.clone())?;
        let meta = OmniWeightsMeta::new(
            model.config().clone(),
            cfg.sample.solver,
            cfg.sample.num_steps,
            action_space,
        )?;
        let rng = RngState {
            seed: cfg.seed,
            streams: BTreeMap::from([(
                "omni".to_string(),
                Rng::seed(folo_data::mix_seed(&[cfg.seed, 0x0A11_0001])),
            )]),
        };

        Ok(Self {
            cfg,
            meta,
            model,
            ema,
            optimizer,
            schedule,
            acc,
            scaler,
            objective,
            source,
            run_dir,
            rng,
            start_epoch: 0,
            best: BestState::default(),
            best_from_val: false,
            best_val_psnr: None,
            best_val_det_loss: None,
        })
    }

    /// Borrow the live training model.
    pub fn model(&self) -> &FoloOmniModel {
        &self.model
    }

    /// Borrow the EMA shadow model, if enabled.
    pub fn ema_model(&self) -> Option<&FoloOmniModel> {
        self.ema.as_ref().map(ModelEma::module)
    }

    /// Borrow the active training configuration.
    pub fn config(&self) -> &OmniTrainConfig {
        &self.cfg
    }

    /// Borrow the weights metadata stored in saved `.folo` containers.
    pub fn weights_meta(&self) -> &OmniWeightsMeta {
        &self.meta
    }

    /// Total optimizer steps completed so far.
    pub fn step_count(&self) -> u64 {
        self.optimizer.step_count()
    }

    /// Number of completed epochs so far.
    pub fn epochs_completed(&self) -> u32 {
        self.start_epoch
    }

    /// Consume the trainer and return the live training model.
    pub fn into_model(self) -> FoloOmniModel {
        self.model
    }

    /// Consume the trainer and return an eval-mode copy of the EMA model (if enabled) or the live model.
    pub fn into_best_model(self) -> Result<FoloOmniModel> {
        match self.ema {
            Some(ema) => {
                let best = ema.module().clone_weights()?;
                best.eval();
                Ok(best)
            }
            None => {
                self.model.eval();
                Ok(self.model)
            }
        }
    }

    /// Run one standalone world microbatch + optimizer step directly (useful for tests/custom loops).
    pub fn step_world_batch(&mut self, batch: &SequenceBatch) -> Result<OmniLossValues> {
        let n = batch.len().max(1);
        let steps_per_epoch =
            self.source.batches_per_epoch().div_ceil(self.cfg.grad_accum_steps).max(1) as u64;
        let (has_rewards, has_dones) = match &self.source {
            TrainDataSource::World { has_rewards, has_dones, .. } => (*has_rewards, *has_dones),
            TrainDataSource::Vision { .. } => {
                return Err(OmniError::Invalid("step_world_batch called on a VisionOnly OmniTrainer".into()));
            }
        };
        let o2m_w = o2m_weight(self.start_epoch, self.cfg.epochs);
        let (vals, finite) = self.forward_backward_world_microbatch(
            batch,
            n as f32,
            0,
            steps_per_epoch,
            has_rewards,
            has_dones,
            o2m_w,
        )?;
        self.apply_optimizer_step(n, finite)?;
        Ok(vals)
    }

    /// Run one standalone static-image vision microbatch + optimizer step directly.
    pub fn step_vision_batch(&mut self, batch: &Batch) -> Result<OmniLossValues> {
        let n = batch.len().max(1);
        let o2m_w = o2m_weight(self.start_epoch, self.cfg.epochs);
        let (vals, finite) = self.forward_backward_vision_microbatch(batch, n as f32, o2m_w)?;
        self.apply_optimizer_step(n, finite)?;
        Ok(vals)
    }

    /// Execute one full training epoch `epoch` (`0`-based), optional validation, and checkpoint writes.
    ///
    /// Returns `Ok(None)` if `stop_flag` was triggered before the epoch completed.
    pub fn train_epoch(
        &mut self,
        epoch: u32,
        stop_flag: Option<&AtomicBool>,
    ) -> Result<Option<OmniEpochReport>> {
        if stop_flag.is_some_and(|f| f.load(Ordering::Acquire)) {
            return Ok(None);
        }
        let epoch_start = Instant::now();
        self.model.train();

        let batches_per_epoch = self.source.batches_per_epoch();
        let steps_per_epoch = batches_per_epoch.div_ceil(self.cfg.grad_accum_steps).max(1) as u64;
        let o2m_w = o2m_weight(epoch, self.cfg.epochs);

        let mut sums = [0.0f64; 10];
        let mut epoch_samples = 0u64;
        let mut finite_samples = 0u64;
        let mut accum_in_window = 0usize;
        let mut window_samples = 0usize;
        let mut window_finite = true;

        enum ActiveEpochIter {
            World {
                iter: folo_data::world::SequenceEpochIter,
                prefix_offset: usize,
                has_rewards: bool,
                has_dones: bool,
            },
            Vision {
                iter: folo_data::EpochIter,
            },
        }
        let active = match &self.source {
            TrainDataSource::World { loader, loader_prefix_offset, has_rewards, has_dones, .. } => {
                ActiveEpochIter::World {
                    iter: loader.epoch(epoch),
                    prefix_offset: *loader_prefix_offset,
                    has_rewards: *has_rewards,
                    has_dones: *has_dones,
                }
            }
            TrainDataSource::Vision { loader, .. } => ActiveEpochIter::Vision { iter: loader.epoch(epoch) },
        };

        match active {
            ActiveEpochIter::World { iter, prefix_offset, has_rewards, has_dones } => {
                for (batch_idx, batch_res) in iter.enumerate() {
                    if stop_flag.is_some_and(|f| f.load(Ordering::Acquire)) {
                        self.acc.zero();
                        return Ok(None);
                    }
                    let batch = batch_res?;
                    let b_n = batch.len();
                    if b_n == 0 {
                        continue;
                    }
                    let (bl, mb_finite) = self.forward_backward_world_microbatch(
                        &batch,
                        b_n as f32,
                        prefix_offset,
                        steps_per_epoch,
                        has_rewards,
                        has_dones,
                        o2m_w,
                    )?;
                    if mb_finite {
                        accumulate_loss_sums(&mut sums, &bl, b_n as f64);
                        finite_samples += b_n as u64;
                    }
                    epoch_samples += b_n as u64;
                    window_samples += b_n;
                    window_finite &= mb_finite;
                    accum_in_window += 1;

                    let is_last = batch_idx + 1 == batches_per_epoch;
                    if accum_in_window >= self.cfg.grad_accum_steps || is_last {
                        self.apply_optimizer_step(window_samples, window_finite)?;
                        accum_in_window = 0;
                        window_samples = 0;
                        window_finite = true;
                    }
                }
            }
            ActiveEpochIter::Vision { iter } => {
                for (batch_idx, batch_res) in iter.enumerate() {
                    if stop_flag.is_some_and(|f| f.load(Ordering::Acquire)) {
                        self.acc.zero();
                        return Ok(None);
                    }
                    let batch = batch_res?;
                    let b_n = batch.len();
                    if b_n == 0 {
                        continue;
                    }
                    let (bl, mb_finite) =
                        self.forward_backward_vision_microbatch(&batch, b_n as f32, o2m_w)?;
                    if mb_finite {
                        accumulate_loss_sums(&mut sums, &bl, b_n as f64);
                        finite_samples += b_n as u64;
                    }
                    epoch_samples += b_n as u64;
                    window_samples += b_n;
                    window_finite &= mb_finite;
                    accum_in_window += 1;

                    let is_last = batch_idx + 1 == batches_per_epoch;
                    if accum_in_window >= self.cfg.grad_accum_steps || is_last {
                        self.apply_optimizer_step(window_samples, window_finite)?;
                        accum_in_window = 0;
                        window_samples = 0;
                        window_finite = true;
                    }
                }
            }
        }

        let train_loss = if finite_samples > 0 {
            let denom = finite_samples as f64;
            OmniLossValues {
                total: (sums[0] / denom) as f32,
                flow: (sums[1] / denom) as f32,
                perceptual: (sums[2] / denom) as f32,
                det: (sums[3] / denom) as f32,
                future_feat: (sums[4] / denom) as f32,
                future_det: (sums[5] / denom) as f32,
                temporal_det: (sums[6] / denom) as f32,
                shortcut: (sums[7] / denom) as f32,
                reward: (sums[8] / denom) as f32,
                done: (sums[9] / denom) as f32,
            }
        } else if epoch_samples > 0 {
            OmniLossValues {
                total: f32::NAN,
                flow: f32::NAN,
                perceptual: f32::NAN,
                det: f32::NAN,
                future_feat: f32::NAN,
                future_det: f32::NAN,
                temporal_det: f32::NAN,
                shortcut: f32::NAN,
                reward: f32::NAN,
                done: f32::NAN,
            }
        } else {
            OmniLossValues::default()
        };
        let epochs_done = epoch + 1;
        self.start_epoch = epochs_done;

        let should_val = self.cfg.val_every > 0
            && (epochs_done.is_multiple_of(self.cfg.val_every) || epochs_done == self.cfg.epochs);

        let (val_psnr_1step, val_det_loss) = if should_val { self.run_validation()? } else { (None, None) };

        let (fitness, from_val) = match (val_psnr_1step, val_det_loss) {
            (Some(p), _) if p.is_finite() => (p as f64, true),
            (_, Some(dl)) if dl.is_finite() => (-(dl as f64), true),
            _ => (-(train_loss.total as f64), false),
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
            if let Some(p) = val_psnr_1step
                && p.is_finite()
            {
                self.best_val_psnr = Some(p);
            }
            if let Some(dl) = val_det_loss
                && dl.is_finite()
            {
                self.best_val_det_loss = Some(dl);
            }
        }

        if let Some(ref dir) = self.run_dir {
            let wdir = dir.join("weights");
            std::fs::create_dir_all(&wdir)?;
            // Persist best.folo BEFORE updating last.folo so a crash mid-save never leaves
            // last.folo recording a newer best threshold than best.folo on disk.
            if is_best {
                self.save_weights(wdir.join("best.folo"), true)?;
            }
            self.save_checkpoint(wdir.join("last.folo"), epochs_done as u64)?;
        }

        let lr = self.optimizer.groups().first().map_or(self.cfg.lr0, |g| g.lr) as f32;
        Ok(Some(OmniEpochReport {
            epoch: epochs_done,
            steps_completed: self.optimizer.step_count(),
            train_loss,
            val_psnr_1step,
            val_det_loss,
            lr,
            duration_s: epoch_start.elapsed().as_secs_f64(),
            is_best,
        }))
    }

    /// Run all remaining epochs (`start_epoch..cfg.epochs`), invoking optional `on_epoch` callback
    /// after every completed epoch and honoring `stop_flag` cooperatively.
    pub fn run(
        &mut self,
        stop_flag: Option<Arc<AtomicBool>>,
        mut on_epoch: Option<&mut (dyn FnMut(&OmniEpochReport) + Send)>,
    ) -> Result<OmniTrainSummary> {
        let mut reports = Vec::new();
        let mut final_loss = OmniLossValues::default();
        let mut stopped = false;

        if let Some(ref dir) = self.run_dir {
            std::fs::create_dir_all(dir.join("weights"))?;
        }

        for epoch in self.start_epoch..self.cfg.epochs {
            match self.train_epoch(epoch, stop_flag.as_deref())? {
                Some(report) => {
                    final_loss = report.train_loss;
                    if let Some(ref mut cb) = on_epoch {
                        cb(&report);
                    }
                    reports.push(report);
                }
                None => {
                    stopped = true;
                    break;
                }
            }
        }

        let best_epoch = (self.best.epoch > 0).then_some(self.best.epoch as u32);
        Ok(OmniTrainSummary {
            mode: self.cfg.mode,
            epochs_completed: self.start_epoch,
            steps_completed: self.optimizer.step_count(),
            final_train_loss: final_loss,
            best_val_psnr: self.best_val_psnr,
            best_val_det_loss: self.best_val_det_loss,
            best_epoch,
            stopped,
            epoch_reports: reports,
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn forward_backward_world_microbatch(
        &mut self,
        batch: &SequenceBatch,
        loss_scale_factor: f32,
        prefix_offset: usize,
        steps_per_epoch: u64,
        has_rewards: bool,
        has_dones: bool,
        o2m_w: f32,
    ) -> Result<(OmniLossValues, bool)> {
        let step_count = self.optimizer.step_count();
        let warmup_iters = self.cfg.warmup_iters(steps_per_epoch);
        let eff_sf_prob = effective_self_forcing_prob(
            step_count,
            warmup_iters,
            self.cfg.self_forcing_prob,
            self.cfg.self_forcing_ramp_epochs,
            steps_per_epoch,
        );
        let use_boxes = self.cfg.mode == OmniTrainMode::Joint;
        let can_self_force = self.cfg.bptt_steps == 1
            && prefix_offset > 0
            && eff_sf_prob > 0.0
            && batch.shape[1] > prefix_offset + self.model.config().context_len;
        let bptt_sf_prob = if self.cfg.bptt_steps > 1 { eff_sf_prob } else { 0.0 };

        let rng = self
            .rng
            .streams
            .get_mut("omni")
            .ok_or_else(|| OmniError::Invalid("missing `omni` RNG stream".into()))?;
        let teacher = self.ema.as_ref().map(ModelEma::module);

        let (total_opt, vals, finite) = if self.cfg.bptt_steps > 1 {
            let _amp = self.cfg.amp.then(folo_core::autocast);
            compute_omni_bptt_microbatch(
                &self.objective,
                &self.model,
                teacher,
                batch,
                OmniBpttOptions {
                    bptt_steps: self.cfg.bptt_steps,
                    has_rewards,
                    has_dones,
                    use_boxes,
                    self_forcing_prob: bptt_sf_prob,
                    context_noise_std: self.cfg.context_noise_std,
                    o2m_w,
                    device: self.cfg.device,
                },
                rng,
            )?
        } else {
            let do_sf = can_self_force && rng.next_f32() < eff_sf_prob;
            let (mut unpacked, sf_chain) = unpack_omni_batch(
                batch,
                self.model.config(),
                prefix_offset,
                has_rewards,
                has_dones,
                use_boxes,
                do_sf,
                self.cfg.device,
            )?;
            if let Some(ref chain) = sf_chain {
                unpacked.ctx = apply_self_forcing(&self.model, &unpacked.ctx, chain, self.cfg.amp, rng)?;
            }
            if self.cfg.context_noise_std > 0.0 {
                unpacked.ctx = apply_context_noise(
                    &unpacked.ctx,
                    self.model.config().context_len,
                    self.model.config().latent_channels,
                    self.cfg.context_noise_std,
                    self.model.config().latent_space,
                    rng,
                )?;
            }
            let (tensors, _mem) = {
                let _amp = self.cfg.amp.then(folo_core::autocast);
                self.objective.compute_joint_step_tensors(
                    &self.model,
                    teacher,
                    &unpacked.x1,
                    &unpacked.ctx,
                    &unpacked.act,
                    unpacked.rew.as_ref(),
                    unpacked.done.as_ref(),
                    unpacked.cur_boxes.as_deref(),
                    unpacked.next_boxes.as_deref(),
                    None,
                    o2m_w,
                    rng,
                )?
            };
            let vals = tensors.download_values(self.cfg.device)?;
            let ok = vals.is_finite();
            (ok.then_some(tensors.total), vals, ok)
        };

        let Some(total) = total_opt.filter(|_| finite) else {
            return Ok((vals, false));
        };
        self.backward_and_accumulate(total, loss_scale_factor)?;
        Ok((vals, true))
    }

    fn forward_backward_vision_microbatch(
        &mut self,
        batch: &Batch,
        loss_scale_factor: f32,
        o2m_w: f32,
    ) -> Result<(OmniLossValues, bool)> {
        let images = vision_batch_to_neg_one_tensor(batch, self.cfg.device)?;
        let loss = {
            let _amp = self.cfg.amp.then(folo_core::autocast);
            self.objective.compute_vision_only_step_with_o2m(&self.model, &images, &batch.targets, o2m_w)?
        };
        let vals = loss.values();
        let ok = vals.is_finite();
        if !ok {
            return Ok((vals, false));
        }
        self.backward_and_accumulate(loss.total, loss_scale_factor)?;
        Ok((vals, true))
    }

    fn backward_and_accumulate(&mut self, total: Tensor, loss_scale_factor: f32) -> Result<()> {
        let mut scaled =
            if (loss_scale_factor - 1.0).abs() > 1e-7 { total.mul_scalar(loss_scale_factor)? } else { total };
        if let Some(ref sc) = self.scaler {
            scaled = scaled.mul_scalar(sc.scale() as f32)?;
        }
        let grads = scaled.backward()?;
        self.acc.add(&grads)?;
        Ok(())
    }

    fn apply_optimizer_step(&mut self, window_samples: usize, window_finite: bool) -> Result<bool> {
        let clip = self.cfg.grad_clip as f64;
        let inv_samples = 1.0f32 / (window_samples.max(1) as f32);
        let finite = if let Some(ref mut sc) = self.scaler {
            let ok = window_finite && self.acc.unscale_clip(sc.inv_scale() * inv_samples, clip)?;
            sc.update(!ok);
            ok
        } else {
            window_finite && self.acc.unscale_clip(inv_samples, clip)?
        };

        if finite {
            self.schedule.apply(self.optimizer.as_mut());
            self.optimizer.step(&self.acc)?;
            // Keep `PredictiveFusionGate` scales in `[0.0, 1.0]` so fusion is always a convex
            // interpolation `(1 - w) * n + w * f` and never repels the prior during early noisy
            // warmup steps.
            if let Some(ref gate) = self.model.predictive_gate {
                let _ng = no_grad();
                for g in [&gate.p3.gamma, &gate.p4.gamma, &gate.p5.gamma] {
                    let clamped = g.clamp(0.0, 1.0)?;
                    g.copy_from(&clamped)?;
                }
            }
            let lf = self.schedule.effective_lf(self.schedule.step());
            if let Some(ref mut ema) = self.ema {
                ema.update_with_lf(&self.model, lf)?;
            }
            self.schedule.advance();
        }
        self.acc.zero();
        Ok(finite)
    }

    fn run_validation(&self) -> Result<(Option<f32>, Option<f32>)> {
        match &self.source {
            TrainDataSource::World { val_ds: Some(vds), .. } => {
                let eval_model = self.ema_model().unwrap_or(&self.model).clone_weights()?;
                eval_model.eval();
                let eval_cfg = WorldEvalConfig {
                    sample: self.cfg.sample,
                    horizon: self.cfg.val_horizon,
                    max_episodes: self.cfg.val_episodes,
                    counterfactual_pairs: self.cfg.val_episodes.min(4),
                    counterfactual_horizon: self.cfg.val_horizon.min(4),
                    entity_color_tol: 36,
                    seed: self.cfg.seed ^ 0xE7A2,
                    ..WorldEvalConfig::default()
                };
                let mut engine = RolloutEngine::new(eval_model, self.cfg.sample, self.cfg.seed ^ 0xE7A1)?;
                let res = WorldEvaluator::evaluate_dataset(&mut engine, vds.as_ref(), &eval_cfg)?;
                Ok((res.report.psnr_1step, None))
            }
            TrainDataSource::Vision { val_loader: Some(vloader), .. } => {
                let eval_model = self.ema_model().unwrap_or(&self.model).clone_weights()?;
                eval_model.eval();
                let _ng = no_grad();
                let mut sum_det = 0.0f64;
                let mut total_n = 0u64;
                for batch_res in vloader.epoch(0) {
                    let batch = batch_res?;
                    let b_n = batch.len();
                    if b_n == 0 {
                        continue;
                    }
                    let imgs = vision_batch_to_neg_one_tensor(&batch, self.cfg.device)?;
                    let loss = self.objective.compute_vision_only_step(&eval_model, &imgs, &batch.targets)?;
                    if loss.det.is_finite() {
                        sum_det += loss.det as f64 * b_n as f64;
                        total_n += b_n as u64;
                    }
                }
                let mean_det = (total_n > 0).then_some((sum_det / total_n as f64) as f32);
                Ok((None, mean_det))
            }
            _ => Ok((None, None)),
        }
    }
}

fn vision_batch_to_neg_one_tensor(batch: &Batch, device: Device) -> Result<Tensor> {
    if batch.images.is_empty() {
        return Err(OmniError::Invalid(
            "OmniTrainer VisionOnly requires float images (`u8_images = false`)".into(),
        ));
    }
    let scaled: Vec<f32> = batch.images.iter().map(|&v| v * 2.0 - 1.0).collect();
    let t = Tensor::from_vec(scaled, batch.shape)?;
    Ok(if device.is_cpu() { t } else { t.to_device(device)? })
}

fn validate_dataset_classes(label: &str, ds_classes: &[String], mcfg: &OmniModelConfig) -> Result<()> {
    if ds_classes.len() != mcfg.num_classes {
        return Err(OmniError::Invalid(format!(
            "{label} has {} classes ({ds_classes:?}), but model expects num_classes={}",
            ds_classes.len(),
            mcfg.num_classes
        )));
    }
    if !mcfg.class_names.is_empty() && ds_classes != mcfg.class_names.as_slice() {
        return Err(OmniError::Invalid(format!(
            "{label} class order {ds_classes:?} does not match model class_names {:?}",
            mcfg.class_names
        )));
    }
    Ok(())
}

fn accumulate_loss_sums(sums: &mut [f64; 10], v: &OmniLossValues, weight: f64) {
    sums[0] += v.total as f64 * weight;
    sums[1] += v.flow as f64 * weight;
    sums[2] += v.perceptual as f64 * weight;
    sums[3] += v.det as f64 * weight;
    sums[4] += v.future_feat as f64 * weight;
    sums[5] += v.future_det as f64 * weight;
    sums[6] += v.temporal_det as f64 * weight;
    sums[7] += v.shortcut as f64 * weight;
    sums[8] += v.reward as f64 * weight;
    sums[9] += v.done as f64 * weight;
}
