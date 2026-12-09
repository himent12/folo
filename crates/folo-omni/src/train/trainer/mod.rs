//! Unified Vision-World trainer ([`OmniTrainer`]) supporting `Joint`, `VisionOnly`, and
//! `WorldSelfSupervised` modes with WSD schedule, `PC-PEMA`, AMP + `GradScaler`, truncated BPTT
//! through `SpatialMemoryCell`, Self-Forcing, Diffusion Forcing, RAM caching, and bit-exact `.folo`
//! checkpoint resume.

mod step;

use std::collections::BTreeMap;
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Instant;

use folo_api::OmniTrainMode;
use folo_core::Tensor;
use folo_core::rng::Rng;
use folo_data::world::{
    ActionSpace, FrameNormalize, SequenceLoader, SequenceLoaderConfig, StartPadding, WindowSampling,
    WorldBoxSidecar, WorldDataset,
};
use folo_data::{CacheMode, DataLoader, Dataset, LoaderConfig};
use folo_nn::amp::GradScaler;
use folo_nn::io::{BestState, RngState};
use folo_nn::optim::{GradAccumulator, Optimizer};
use folo_nn::{LrSchedule, ModelEma, Module};
use folo_vision::loss::o2m_weight;

use super::checkpoint::{BEST_STAGING_FILENAME, hash_bytes_128, hash_file_128};
use super::config::{
    OmniEpochReport, OmniTrainConfig, OmniTrainSummary, is_augment_active, validate_dataset_action_compat,
};
use crate::error::{OmniError, Result};
use crate::io::{OmniWeightsMeta, load_omni_weights_from_bytes};
use crate::model::FoloOmniModel;
use crate::objective::{OmniLossValues, OmniObjective};
use step::{accumulate_loss_sums, average_loss_sums, validate_dataset_classes};
pub(super) use step::{restore_model_from_cpu_snapshot, snapshot_model_cpu};

/// Backing storage for the best-epoch weights captured by [`OmniTrainer`].
///
/// Always keeps zero extra GPU VRAM during training: either references a validated weights file on
/// disk (when `run_dir` is set) or holds detached CPU-resident tensor copies (when `run_dir` is
/// `None`, or deferred on resume until the next checkpoint write so `resume*` stays read-only).
pub(super) enum BestWeights {
    None,
    CpuSnapshot { tensors: Vec<(String, Tensor)>, persist_on_checkpoint: bool },
    DiskFile { path: PathBuf, is_staging: bool },
}

pub(super) enum TrainDataSource {
    World {
        loader: SequenceLoader,
        loader_prefix_offset: usize,
        has_rewards: bool,
        has_dones: bool,
        val_ds: Option<Arc<dyn WorldDataset>>,
        val_boxes: Option<WorldBoxSidecar>,
    },
    Vision {
        loader: DataLoader,
        val_loader: Option<DataLoader>,
    },
}

impl TrainDataSource {
    pub(super) fn batches_per_epoch(&self) -> usize {
        match self {
            Self::World { loader, .. } => loader.batches_per_epoch(),
            Self::Vision { loader, .. } => loader.batches_per_epoch(),
        }
    }
}

/// Outcome of executing a step-capped training budget via [`OmniTrainer::run_steps`].
#[derive(Debug, Clone)]
pub struct OmniStepBudgetOutcome {
    /// Completed full epochs (`start_epoch` plus any full epochs finished during this call).
    pub epochs_completed: u32,
    /// Attempted optimizer step windows executed during this call (`<= max_steps`).
    pub steps_taken: u64,
    /// Number of attempted step windows skipped due to non-finite loss or gradient overflow (e.g. AMP).
    pub steps_skipped: u64,
    /// Cumulative applied optimizer steps completed across the trainer's lifetime (`step_count()`).
    pub steps_completed: u64,
    /// Sample-weighted loss values of the most recently completed optimizer step window.
    pub final_train_loss: OmniLossValues,
    /// `true` if `stop_flag` interrupted execution before `max_steps` was reached.
    pub stopped: bool,
}

type StepCallback<'a> = dyn FnMut(u64, u64, bool, &OmniLossValues) + Send + 'a;

struct EpochBatchStats {
    train_loss: OmniLossValues,
    last_step_loss: OmniLossValues,
    steps_taken: u64,
    steps_skipped: u64,
    finished_epoch: bool,
    stopped: bool,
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
    pub(self) acc: GradAccumulator,
    pub(super) scaler: Option<GradScaler>,
    pub(self) objective: OmniObjective,
    pub(self) source: TrainDataSource,
    pub(super) run_dir: Option<PathBuf>,
    pub(super) rng: RngState,
    pub(super) start_epoch: u32,
    pub(super) best: BestState,
    pub(super) best_from_val: bool,
    pub(super) best_val_psnr: Option<f32>,
    pub(super) best_val_det_loss: Option<f32>,
    pub(super) best_step: Option<u64>,
    pub(super) best_hash: Option<String>,
    pub(super) best_weights: BestWeights,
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
        let effective_rare_oversample =
            if cfg.mode == OmniTrainMode::Joint { cfg.rare_class_oversample } else { 1 };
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
            rare_class_oversample: effective_rare_oversample,
            load_boxes: cfg.mode == OmniTrainMode::Joint,
            cache,
            ..SequenceLoaderConfig::default()
        };
        let loader = SequenceLoader::new(train_ds, lcfg)?;
        let mut val_boxes = None;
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
                for ep in 0..vds.len() {
                    let ep_id = vds.episode_id(ep);
                    if let Some(frames) = val_sidecar.episodes.get(ep_id) {
                        let ep_len = vds.episode_len(ep);
                        if frames.len() != ep_len {
                            return Err(OmniError::Invalid(format!(
                                "validation world box sidecar for episode {ep_id:?} has {} frames, expected {ep_len}",
                                frames.len()
                            )));
                        }
                    }
                }
                val_boxes = Some(val_sidecar);
            }
        }
        let source = TrainDataSource::World {
            loader,
            loader_prefix_offset: prefix_offset,
            has_rewards,
            has_dones,
            val_ds,
            val_boxes,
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
            best_step: None,
            best_hash: None,
            best_weights: BestWeights::None,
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

    /// 1-based epoch number of the best recorded epoch, if any.
    pub fn best_epoch(&self) -> Option<u32> {
        (self.best.epoch > 0).then_some(self.best.epoch as u32)
    }

    /// Number of training minibatches yielded per epoch.
    pub fn batches_per_epoch(&self) -> usize {
        self.source.batches_per_epoch()
    }

    /// Consume the trainer and return the live training model.
    pub fn into_model(self) -> FoloOmniModel {
        self.model
    }

    /// Consume the trainer and return an eval-mode [`FoloOmniModel`] on the trainer's configured
    /// device carrying the best-epoch weights recorded during training.
    ///
    /// - When at least one epoch recorded a best state (`best.epoch > 0`) and its weights were
    ///   captured (persisted in `run_dir/weights/best.folo` when `run_dir` is set, or snapshotted
    ///   in CPU RAM when `run_dir` is `None`), returns those best-epoch weights rather than the
    ///   final epoch's weights, releasing training buffers before moving to GPU so VRAM does not
    ///   spike.
    /// - If no epoch has recorded a best state yet (for example after [`Self::run_steps`] without
    ///   [`Self::train_epoch`]) or no pre-resume best weights artifact was recoverable, falls back
    ///   to an eval-mode copy of the EMA model (if enabled) or the live model.
    pub fn into_best_model(self) -> Result<FoloOmniModel> {
        let Self { cfg, model, ema, optimizer, acc, best, best_hash, best_weights, .. } = self;

        if best.epoch > 0 {
            match best_weights {
                BestWeights::DiskFile { path, .. } => {
                    let src = ema.as_ref().map_or(&model, ModelEma::module);
                    let target_dtype = src.weight_dtype();
                    let head_mode = src.detect_head.head_mode();
                    let o2o_detach = src.detect_head.o2o_detach;
                    let expected_cfg = model.config().clone();

                    // Read bytes once, verify digest before decoding (zero TOCTOU between hash
                    // check and weight load).
                    let bytes = std::fs::read(&path)?;
                    if let Some(ref want_hash) = best_hash {
                        let got_hash = hash_bytes_128(&bytes);
                        if got_hash != *want_hash {
                            return Err(OmniError::Invalid(format!(
                                "into_best_model: {} digest {got_hash} does not match expected {want_hash}",
                                path.display()
                            )));
                        }
                    }
                    let (mut best_model, meta) = load_omni_weights_from_bytes(bytes)?;
                    if !meta.model.same_architecture(&expected_cfg) {
                        return Err(OmniError::Invalid(format!(
                            "into_best_model: best.folo architecture {:?} does not match trainer model {:?}",
                            meta.model, expected_cfg
                        )));
                    }
                    best_model.detect_head.set_head_mode(head_mode)?;
                    best_model.detect_head.o2o_detach = o2o_detach;
                    best_model.set_grad_checkpoint(expected_cfg.grad_checkpoint);
                    if best_model.weight_dtype() != target_dtype {
                        best_model.to_dtype(target_dtype)?;
                    }
                    // Drop training allocations before uploading the restored checkpoint to GPU so
                    // peak VRAM stays bounded to a single model instance.
                    drop(optimizer);
                    drop(acc);
                    drop(ema);
                    drop(model);
                    if best_model.device() != cfg.device {
                        best_model.to_device(cfg.device)?;
                    }
                    best_model.eval();
                    return Ok(best_model);
                }
                BestWeights::CpuSnapshot { tensors, .. } => {
                    drop(optimizer);
                    drop(acc);
                    drop(ema);
                    let mut best_model = model;
                    if best_model.device() != cfg.device {
                        best_model.to_device(cfg.device)?;
                    }
                    restore_model_from_cpu_snapshot(&best_model, tensors)?;
                    best_model.eval();
                    return Ok(best_model);
                }
                BestWeights::None => {}
            }
        }

        drop(optimizer);
        drop(acc);
        let mut best_model = model;
        if best_model.device() != cfg.device {
            best_model.to_device(cfg.device)?;
        }
        if let Some(ema) = ema {
            let _ng = folo_core::no_grad();
            for (dst, src) in best_model.named_tensors().iter().zip(ema.module().named_tensors()) {
                debug_assert_eq!(dst.name, src.name);
                let src_dev = if src.tensor.device() == dst.tensor.device() {
                    src.tensor
                } else {
                    src.tensor.to_device(dst.tensor.device())?
                };
                dst.tensor.copy_from(&src_dev)?;
            }
            drop(ema);
        }
        best_model.eval();
        Ok(best_model)
    }

    /// Shared batch/accumulation loop powering both [`Self::train_epoch`] and [`Self::run_steps`].
    fn run_epoch_batches(
        &mut self,
        epoch: u32,
        step_limit: Option<u64>,
        stop_flag: Option<&AtomicBool>,
        mut on_step: Option<&mut StepCallback<'_>>,
    ) -> Result<EpochBatchStats> {
        if stop_flag.is_some_and(|f| f.load(Ordering::Acquire)) {
            return Ok(EpochBatchStats {
                train_loss: OmniLossValues::default(),
                last_step_loss: OmniLossValues::default(),
                steps_taken: 0,
                steps_skipped: 0,
                finished_epoch: false,
                stopped: true,
            });
        }
        self.model.train();

        let batches_per_epoch = self.source.batches_per_epoch();
        let steps_per_epoch = batches_per_epoch.div_ceil(self.cfg.grad_accum_steps).max(1) as u64;
        let o2m_w = o2m_weight(epoch, self.cfg.epochs);

        let mut sums = [0.0f64; 10];
        let mut epoch_samples = 0u64;
        let mut finite_samples = 0u64;
        let mut win_sums = [0.0f64; 10];
        let mut win_finite_samples = 0u64;
        let mut accum_in_window = 0usize;
        let mut window_samples = 0usize;
        let mut window_finite = true;
        let mut steps_taken = 0u64;
        let mut steps_skipped = 0u64;
        let mut last_step_loss = OmniLossValues::default();
        let mut finished_epoch = true;
        let mut stopped = false;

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
                        stopped = true;
                        finished_epoch = false;
                        break;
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
                        accumulate_loss_sums(&mut win_sums, &bl, b_n as f64);
                        win_finite_samples += b_n as u64;
                    }
                    epoch_samples += b_n as u64;
                    window_samples += b_n;
                    window_finite &= mb_finite;
                    accum_in_window += 1;

                    let is_last = batch_idx + 1 == batches_per_epoch;
                    if accum_in_window >= self.cfg.grad_accum_steps || is_last {
                        let applied = self.apply_optimizer_step(window_samples, window_finite)?;
                        let step_loss =
                            average_loss_sums(&win_sums, win_finite_samples, window_samples as u64);
                        last_step_loss = step_loss;
                        steps_taken += 1;
                        if !applied {
                            steps_skipped += 1;
                        }
                        accum_in_window = 0;
                        window_samples = 0;
                        window_finite = true;
                        win_sums = [0.0f64; 10];
                        win_finite_samples = 0;
                        if let Some(ref mut cb) = on_step {
                            cb(steps_taken, self.optimizer.step_count(), applied, &step_loss);
                        }
                        if step_limit.is_some_and(|limit| steps_taken >= limit) {
                            if !is_last {
                                finished_epoch = false;
                            }
                            break;
                        }
                    }
                }
            }
            ActiveEpochIter::Vision { iter } => {
                for (batch_idx, batch_res) in iter.enumerate() {
                    if stop_flag.is_some_and(|f| f.load(Ordering::Acquire)) {
                        self.acc.zero();
                        stopped = true;
                        finished_epoch = false;
                        break;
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
                        accumulate_loss_sums(&mut win_sums, &bl, b_n as f64);
                        win_finite_samples += b_n as u64;
                    }
                    epoch_samples += b_n as u64;
                    window_samples += b_n;
                    window_finite &= mb_finite;
                    accum_in_window += 1;

                    let is_last = batch_idx + 1 == batches_per_epoch;
                    if accum_in_window >= self.cfg.grad_accum_steps || is_last {
                        let applied = self.apply_optimizer_step(window_samples, window_finite)?;
                        let step_loss =
                            average_loss_sums(&win_sums, win_finite_samples, window_samples as u64);
                        last_step_loss = step_loss;
                        steps_taken += 1;
                        if !applied {
                            steps_skipped += 1;
                        }
                        accum_in_window = 0;
                        window_samples = 0;
                        window_finite = true;
                        win_sums = [0.0f64; 10];
                        win_finite_samples = 0;
                        if let Some(ref mut cb) = on_step {
                            cb(steps_taken, self.optimizer.step_count(), applied, &step_loss);
                        }
                        if step_limit.is_some_and(|limit| steps_taken >= limit) {
                            if !is_last {
                                finished_epoch = false;
                            }
                            break;
                        }
                    }
                }
            }
        }

        if !stopped && accum_in_window > 0 {
            let applied = self.apply_optimizer_step(window_samples, window_finite)?;
            let step_loss = average_loss_sums(&win_sums, win_finite_samples, window_samples as u64);
            last_step_loss = step_loss;
            steps_taken += 1;
            if !applied {
                steps_skipped += 1;
            }
            if let Some(ref mut cb) = on_step {
                cb(steps_taken, self.optimizer.step_count(), applied, &step_loss);
            }
        }

        Ok(EpochBatchStats {
            train_loss: average_loss_sums(&sums, finite_samples, epoch_samples),
            last_step_loss,
            steps_taken,
            steps_skipped,
            finished_epoch,
            stopped,
        })
    }

    /// Execute one full training epoch `epoch` (`0`-based), optional validation, and checkpoint writes.
    ///
    /// Returns `Ok(None)` if `stop_flag` was triggered before the epoch completed.
    pub fn train_epoch(
        &mut self,
        epoch: u32,
        stop_flag: Option<&AtomicBool>,
    ) -> Result<Option<OmniEpochReport>> {
        let epoch_start = Instant::now();
        let stats = self.run_epoch_batches(epoch, None, stop_flag, None)?;
        if stats.stopped {
            return Ok(None);
        }
        let train_loss = stats.train_loss;
        let epochs_done = epoch + 1;
        self.start_epoch = epochs_done;

        let should_val = self.cfg.val_every > 0
            && (epochs_done.is_multiple_of(self.cfg.val_every) || epochs_done == self.cfg.epochs);

        let (val_psnr_1step, val_det_loss) = if should_val { self.run_validation()? } else { (None, None) };

        // Gate validation fitness strictly by training mode so Joint `val_det_loss` remains purely
        // diagnostic and never mixes detection-loss units with PSNR dB when rollouts are non-finite.
        let (fitness, from_val) = match self.cfg.mode {
            OmniTrainMode::VisionOnly => match val_det_loss {
                Some(dl) if dl.is_finite() => (-(dl as f64), true),
                _ => (-(train_loss.total as f64), false),
            },
            _ => match val_psnr_1step {
                Some(p) if p.is_finite() => (p as f64, true),
                _ => (-(train_loss.total as f64), false),
            },
        };
        let is_best = fitness.is_finite()
            && if from_val && !self.best_from_val {
                true
            } else if !from_val && self.best_from_val {
                false
            } else {
                self.best.fitness.is_none_or(|prev| !prev.is_finite() || fitness > prev)
            };
        let new_best_psnr = if from_val { val_psnr_1step.filter(|v| v.is_finite()) } else { None };
        let new_best_det = val_det_loss.filter(|v| v.is_finite());

        if let Some(ref dir) = self.run_dir {
            let wdir = dir.join("weights");
            std::fs::create_dir_all(&wdir)?;
            let last_path = wdir.join("last.folo");
            if is_best {
                // Promote any crash-recovered `best.staging.folo` BEFORE reusing that staging path
                // so a failure/crash during the new commit never loses the previous committed peak.
                if matches!(self.best_weights, BestWeights::DiskFile { is_staging: true, .. }) {
                    let _ = self.materialize_best_weights()?;
                }
                // Two-phase crash-safe commit:
                // 1. Write new best weights atomically to `best.staging.folo` and hash its bytes
                //    (leaving the previous `best.folo` untouched if a crash occurs before `last.folo`).
                // 2. Commit `last.folo` recording the new `best.epoch`, `best_step`, and `best_hash`.
                // 3. Atomically promote `best.staging.folo` -> `best.folo`.
                let staging_path = wdir.join(BEST_STAGING_FILENAME);
                let best_path = wdir.join("best.folo");
                self.save_weights(&staging_path, true)?;
                let new_hash = hash_file_128(&staging_path)?;

                let prev_best = self.best;
                let prev_from_val = self.best_from_val;
                let prev_psnr = self.best_val_psnr;
                let prev_det = self.best_val_det_loss;
                let prev_step = self.best_step;
                let prev_hash = self.best_hash.clone();

                self.best = BestState { epoch: epochs_done as i64, fitness: Some(fitness) };
                self.best_from_val = from_val;
                self.best_val_psnr = new_best_psnr;
                self.best_val_det_loss = new_best_det;
                self.best_step = Some(self.optimizer.step_count());
                self.best_hash = Some(new_hash);

                if let Err(err) = self.save_checkpoint(&last_path, epochs_done as u64) {
                    self.best = prev_best;
                    self.best_from_val = prev_from_val;
                    self.best_val_psnr = prev_psnr;
                    self.best_val_det_loss = prev_det;
                    self.best_step = prev_step;
                    self.best_hash = prev_hash;
                    let _ = std::fs::remove_file(&staging_path);
                    return Err(err);
                }

                if let Err(err) = folo_nn::io::rename_over(&staging_path, &best_path) {
                    self.best_weights = BestWeights::DiskFile { path: staging_path, is_staging: true };
                    return Err(err.into());
                }
                self.best_weights = BestWeights::DiskFile { path: best_path, is_staging: false };
            } else {
                // Materialize any deferred pre-resume best (staging promotion, cross-dir carry-over,
                // or standalone exact-peak recovery) BEFORE writing `last.folo`.
                let _ = self.materialize_best_weights()?;
                self.save_checkpoint(&last_path, epochs_done as u64)?;
            }
        } else if is_best {
            let best_src = self.ema_model().unwrap_or(&self.model);
            self.best_weights = BestWeights::CpuSnapshot {
                tensors: snapshot_model_cpu(best_src)?,
                persist_on_checkpoint: false,
            };
            self.best = BestState { epoch: epochs_done as i64, fitness: Some(fitness) };
            self.best_from_val = from_val;
            self.best_val_psnr = new_best_psnr;
            self.best_val_det_loss = new_best_det;
            self.best_step = Some(self.optimizer.step_count());
            self.best_hash = None;
        }

        let lr = self.optimizer.groups().first().map_or(self.cfg.lr0, |g| g.lr) as f32;
        Ok(Some(OmniEpochReport {
            epoch: epochs_done,
            steps_completed: self.optimizer.step_count(),
            steps_skipped: stats.steps_skipped,
            train_loss,
            val_psnr_1step,
            val_det_loss,
            lr,
            duration_s: epoch_start.elapsed().as_secs_f64(),
            is_best,
        }))
    }

    /// Execute up to `max_steps` attempted optimizer step windows across epochs using this trainer's
    /// exact loader geometry (Self-Forcing prefix, terminal & rare-class oversampling),
    /// `grad_accum_steps`, AMP scaler, and optimizer accounting.
    ///
    /// Invokes `on_step(step_in_run, total_optimizer_steps, applied, &step_loss)` after each
    /// attempted optimizer step window (`applied == false` indicates an AMP/non-finite skipped
    /// update). Does not run validation or write checkpoints (callers persist `best.folo`/`last.folo`
    /// according to their budget policy).
    pub fn run_steps(
        &mut self,
        max_steps: u64,
        stop_flag: Option<&AtomicBool>,
        mut on_step: Option<&mut StepCallback<'_>>,
    ) -> Result<OmniStepBudgetOutcome> {
        let mut total_steps_taken = 0u64;
        let mut total_steps_skipped = 0u64;
        let mut final_loss = OmniLossValues::default();
        let mut stopped = false;
        let mut epoch_cursor = self.start_epoch;

        while total_steps_taken < max_steps {
            let rem = max_steps - total_steps_taken;
            let base_steps = total_steps_taken;
            let mut forward_step =
                |local_step: u64, total_opt_step: u64, applied: bool, loss: &OmniLossValues| {
                    if let Some(ref mut cb) = on_step {
                        cb(base_steps + local_step, total_opt_step, applied, loss);
                    }
                };
            let stats =
                self.run_epoch_batches(epoch_cursor, Some(rem), stop_flag, Some(&mut forward_step))?;
            total_steps_taken += stats.steps_taken;
            total_steps_skipped += stats.steps_skipped;
            if stats.steps_taken > 0 {
                final_loss = stats.last_step_loss;
            }
            if stats.finished_epoch && !stats.stopped && stats.steps_taken > 0 {
                epoch_cursor = epoch_cursor.saturating_add(1);
                self.start_epoch = epoch_cursor;
            }
            if stats.stopped {
                stopped = true;
                break;
            }
            if stats.steps_taken == 0 {
                break;
            }
        }

        Ok(OmniStepBudgetOutcome {
            epochs_completed: self.start_epoch,
            steps_taken: total_steps_taken,
            steps_skipped: total_steps_skipped,
            steps_completed: self.optimizer.step_count(),
            final_train_loss: final_loss,
            stopped,
        })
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
        let mut total_steps_skipped = 0u64;
        let mut stopped = false;

        if let Some(ref dir) = self.run_dir {
            std::fs::create_dir_all(dir.join("weights"))?;
        }

        for epoch in self.start_epoch..self.cfg.epochs {
            match self.train_epoch(epoch, stop_flag.as_deref())? {
                Some(report) => {
                    final_loss = report.train_loss;
                    total_steps_skipped += report.steps_skipped;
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
            steps_skipped: total_steps_skipped,
            final_train_loss: final_loss,
            best_val_psnr: self.best_val_psnr,
            best_val_det_loss: self.best_val_det_loss,
            best_epoch,
            stopped,
            epoch_reports: reports,
        })
    }
}
