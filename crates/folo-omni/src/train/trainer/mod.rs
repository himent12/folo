//! Unified Vision-World trainer ([`OmniTrainer`]) supporting pixel-space and latent-space
//! `Joint`, `VisionOnly`, and `WorldSelfSupervised` modes with WSD schedule, differential LRs,
//! `freeze_encoder_epochs`, interleaved auxiliary vision co-training, `PC-PEMA`, AMP +
//! `GradScaler`, truncated BPTT through `SpatialMemoryCell`, Self-Forcing, Diffusion Forcing,
//! composite `val_psnr_1step + val_map50` checkpoint selection, RAM caching, and bit-exact `.folo`
//! checkpoint resume.

mod balance;
mod loop_exec;
mod step;
#[cfg(test)]
mod step_tests;
mod val;

use std::collections::BTreeMap;
use std::path::PathBuf;
use std::sync::Arc;

use folo_api::OmniTrainMode;
use folo_core::Tensor;
use folo_core::rng::Rng;
use folo_data::world::{
    ActionSpace, FrameNormalize, SequenceLoader, SequenceLoaderConfig, StartPadding, WindowSampling,
    WorldBoxSidecar, WorldDataset,
};
use folo_data::{AugmentConfig, CacheMode, DataLoader, Dataset, LoaderConfig};
use folo_nn::amp::GradScaler;
use folo_nn::io::{BestState, RngState};
use folo_nn::optim::{GradAccumulator, Optimizer};
use folo_nn::{LrSchedule, ModelEma, Module};
use folo_world::WorldVae;

use super::co_train::{AuxVisionResumeState, AuxVisionState};
use super::config::{OmniTrainConfig, is_augment_active, validate_dataset_action_compat};
use super::latent::OmniLatentSequenceLoader;
use crate::error::{OmniError, Result};
use crate::io::OmniWeightsMeta;
use crate::model::FoloOmniModel;
use crate::objective::OmniObjective;

pub(super) use balance::TaskBalanceState;
pub use loop_exec::OmniStepBudgetOutcome;
pub(crate) use step::{restore_model_from_cpu_snapshot, snapshot_model_cpu, validate_dataset_classes};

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
    LatentWorld {
        loader: OmniLatentSequenceLoader,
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
            Self::LatentWorld { loader, .. } => loader.batches_per_epoch(),
            Self::Vision { loader, .. } => loader.batches_per_epoch(),
        }
    }

    pub(super) fn world_box_classes(&self) -> Option<&[String]> {
        match self {
            Self::World { loader, .. } => loader.box_classes(),
            Self::LatentWorld { loader, .. } => loader.box_classes(),
            Self::Vision { .. } => None,
        }
    }
}

/// Deterministic multi-task trainer for [`FoloOmniModel`] supporting pixel-space and latent-space
/// `Joint`, `VisionOnly`, and `WorldSelfSupervised` training modes.
pub struct OmniTrainer {
    pub(super) cfg: OmniTrainConfig,
    pub(super) meta: OmniWeightsMeta,
    pub(super) model: FoloOmniModel,
    pub(super) ema: Option<ModelEma<FoloOmniModel>>,
    pub(super) vae: Option<WorldVae>,
    pub(super) optimizer: Box<dyn Optimizer>,
    pub(super) schedule: LrSchedule,
    pub(super) acc: GradAccumulator,
    pub(super) scaler: Option<GradScaler>,
    pub(self) objective: OmniObjective,
    pub(super) source: TrainDataSource,
    pub(super) aux_vision: Option<AuxVisionState>,
    pub(super) pending_aux_resume: Option<AuxVisionResumeState>,
    pub(super) task_balance: TaskBalanceState,
    pub(super) run_dir: Option<PathBuf>,
    pub(super) rng: RngState,
    pub(super) start_epoch: u32,
    pub(super) best: BestState,
    pub(super) best_from_val: bool,
    pub(super) best_val_psnr: Option<f32>,
    pub(super) best_val_det_loss: Option<f32>,
    pub(super) best_val_map50: Option<f32>,
    pub(super) best_step: Option<u64>,
    pub(super) best_hash: Option<String>,
    pub(super) best_weights: BestWeights,
}

impl OmniTrainer {
    /// Construct a fresh pixel-space [`OmniTrainer`] for `Joint` (with `load_boxes: true`) or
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
                "OmniTrainer::new_world trains pixel-space RGB models only (got latent_space={}, latent_channels={}; use OmniTrainer::new_latent with a WorldVae)",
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
            u8_frames: !cfg.device.is_cpu() && cfg.bptt_steps == 1,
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
        Self::finish_construct(model, None, cfg, Some(action_space), source, run_dir)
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
                u8_images: !cfg.device.is_cpu(),
                cache,
                ..LoaderConfig::default()
            },
        )?;
        let val_loader = val_ds
            .map(|vds| {
                let mut vcfg = LoaderConfig::val(cfg.batch_size, imgsz);
                vcfg.workers = cfg.loader_workers;
                vcfg.seed = cfg.seed ^ 0xA11A;
                vcfg.u8_images = !cfg.device.is_cpu();
                DataLoader::new(vds, vcfg)
            })
            .transpose()?;

        let source = TrainDataSource::Vision { loader, val_loader };
        Self::finish_construct(model, None, cfg, None, source, run_dir)
    }

    /// Attach an auxiliary static-image [`folo_data::Dataset`] (with full YOLO augmentation such
    /// as mosaic, affine, HSV, flip, mixup, and copy-paste) for interleaved Vision + World
    /// co-training in `Joint` or `WorldSelfSupervised` mode.
    ///
    /// Every `cfg.aux_vision_every` committed world optimizer steps (when `> 0`), pulls 1
    /// deterministic cycling batch from `ds`, computes `compute_vision_only_step_with_o2m` scaled
    /// by `cfg.aux_vision_weight`, and co-accumulates its gradients into shared
    /// `encoder + neck + detect_head` parameters cleanly alongside the world step. When called on
    /// a resumed co-training checkpoint, validates that `augment` matches the checkpoint and
    /// restores the saved auxiliary epoch cursor, batch offset, and world-step cadence counter;
    /// callers must reattach the same dataset (same samples and sample order) for exact trajectory
    /// continuity.
    pub fn with_aux_vision_dataset(
        mut self,
        ds: Arc<dyn Dataset>,
        augment: Option<AugmentConfig>,
    ) -> Result<Self> {
        let mut state = AuxVisionState::new(
            ds,
            augment,
            self.model.config(),
            &self.cfg,
            self.source.world_box_classes(),
        )?;
        if let Some(resume_state) = self.pending_aux_resume.take()
            && resume_state.used_aux_vision
        {
            state.restore(resume_state)?;
        }
        self.aux_vision = Some(state);
        Ok(self)
    }

    pub(super) fn aux_vision_resume_state(&self) -> Option<AuxVisionResumeState> {
        if let Some(ref aux) = self.aux_vision { Some(aux.resume_state()) } else { self.pending_aux_resume }
    }

    pub(super) fn finish_construct(
        mut model: FoloOmniModel,
        vae: Option<WorldVae>,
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
            vae,
            optimizer,
            schedule,
            acc,
            scaler,
            objective,
            source,
            aux_vision: None,
            pending_aux_resume: None,
            task_balance: TaskBalanceState::default(),
            run_dir,
            rng,
            start_epoch: 0,
            best: BestState::default(),
            best_from_val: false,
            best_val_psnr: None,
            best_val_det_loss: None,
            best_val_map50: None,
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

    /// Active adaptive detection loss weight multiplier (`1.0` when `adaptive_task_balance` is
    /// disabled; clamped to `[0.5, 2.5]` when enabled).
    pub fn task_balance_det_scale(&self) -> f32 {
        if self.cfg.adaptive_task_balance { self.task_balance.det_scale } else { 1.0 }
    }

    /// Consume the trainer and return the live training model.
    pub fn into_model(self) -> FoloOmniModel {
        self.model
    }
}
