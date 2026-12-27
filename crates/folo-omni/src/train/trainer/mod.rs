//! Unified Vision-World trainer ([`OmniTrainer`]).

mod balance;
mod loop_exec;
pub(crate) mod step;
#[cfg(test)]
mod step_tests;
pub(crate) mod val;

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
use folo_world::train::LatentSequenceLoader;

use super::co_train::{AuxVisionResumeState, AuxVisionState};
use super::config::{OmniTrainConfig, is_augment_active, validate_dataset_action_compat};
use super::teacher::FrozenVisionTeacher;
use crate::config::OmniModelConfig;
use crate::error::{OmniError, Result, ensure_omni};
use crate::io::OmniWeightsMeta;
use crate::model::FoloOmniModel;
use crate::objective::OmniObjective;

pub(super) use balance::TaskBalanceState;
pub use loop_exec::OmniStepBudgetOutcome;
pub(crate) use step::{restore_model_from_cpu_snapshot, snapshot_model_cpu, validate_dataset_classes};
pub use val::{
    OcclusionHorizonScore, OcclusionPersistenceConfig, OcclusionPersistenceReport,
    evaluate_occlusion_persistence,
};

pub(super) enum BestWeights {
    None,
    CpuSnapshot { tensors: Vec<(String, Tensor)>, persist_on_checkpoint: bool },
    DiskFile { path: PathBuf, is_staging: bool },
}

pub(super) enum WorldLoader {
    Pixel(Box<SequenceLoader>),
    Latent(Box<LatentSequenceLoader>),
}

impl WorldLoader {
    fn batches_per_epoch(&self) -> usize {
        match self {
            Self::Pixel(l) => l.batches_per_epoch(),
            Self::Latent(l) => l.batches_per_epoch(),
        }
    }

    fn box_classes(&self) -> Option<&[String]> {
        match self {
            Self::Pixel(l) => l.box_classes(),
            Self::Latent(l) => l.box_classes(),
        }
    }
}

pub(super) enum TrainDataSource {
    World {
        loader: WorldLoader,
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

    pub(super) fn world_box_classes(&self) -> Option<&[String]> {
        match self {
            Self::World { loader, .. } => loader.box_classes(),
            Self::Vision { .. } => None,
        }
    }

    pub(super) fn world_val_box_classes(&self) -> Option<&[String]> {
        match self {
            Self::World { val_boxes, .. } => val_boxes.as_ref().map(|v| v.classes.as_slice()),
            Self::Vision { .. } => None,
        }
    }
}

fn check_pixel_rgb_model(mcfg: &OmniModelConfig, caller: &str) -> Result<()> {
    ensure_omni!(
        !mcfg.latent_space && mcfg.latent_channels == 3,
        "{caller} trains pixel-space RGB models only (got latent_space={}, latent_channels={})",
        mcfg.latent_space,
        mcfg.latent_channels
    );
    Ok(())
}

pub(super) fn validate_world_actions(
    mcfg: &OmniModelConfig,
    cfg: &OmniTrainConfig,
    train_space: &ActionSpace,
    val_ds: Option<&dyn WorldDataset>,
) -> Result<()> {
    validate_dataset_action_compat(&mcfg.action, train_space)?;
    cfg.augment.validate(train_space)?;
    if let Some(vds) = val_ds {
        validate_dataset_action_compat(&mcfg.action, vds.action_space())?;
        ensure_omni!(
            vds.action_space() == train_space,
            "validation action space {:?} does not match training action space {train_space:?}",
            vds.action_space()
        );
    }
    Ok(())
}

pub(super) fn validate_val_boxes(
    vds: &dyn WorldDataset,
    mcfg: &OmniModelConfig,
    train_classes: Option<&[String]>,
) -> Result<Option<WorldBoxSidecar>> {
    let Some(val_sidecar) = vds.load_boxes()? else {
        return Ok(None);
    };
    val_sidecar.validate()?;
    validate_dataset_classes("validation world dataset", &val_sidecar.classes, mcfg)?;
    if let Some(tc) = train_classes {
        ensure_omni!(
            val_sidecar.classes.as_slice() == tc,
            "validation world dataset classes {:?} do not match training world dataset classes {tc:?}",
            val_sidecar.classes
        );
    }
    for ep in 0..vds.len() {
        let ep_id = vds.episode_id(ep);
        if let Some(frames) = val_sidecar.episodes.get(ep_id) {
            let ep_len = vds.episode_len(ep);
            ensure_omni!(
                frames.len() == ep_len,
                "validation world box sidecar for episode {ep_id:?} has {} frames, expected {ep_len}",
                frames.len()
            );
        }
    }
    Ok(Some(val_sidecar))
}

/// Both loaders must use the same Self-Forcing prefix and episode repeat counts.
pub(super) struct WorldWindows {
    pub prefix: usize,
    pub context_len: usize,
    pub terminal_oversample: usize,
    pub rare_class_oversample: usize,
}

impl WorldWindows {
    pub(super) fn new(cfg: &OmniTrainConfig, model: &OmniModelConfig, has_dones: bool) -> Result<Self> {
        let prefix =
            if cfg.bptt_steps == 1 && cfg.self_forcing_prob > 0.0 { cfg.self_forcing_steps } else { 0 };
        let context_len = model.context_len.checked_add(prefix).ok_or_else(|| {
            OmniError::Invalid(format!(
                "context_len ({}) + self_forcing_steps ({prefix}) overflows usize",
                model.context_len
            ))
        })?;
        Ok(Self {
            prefix,
            context_len,
            terminal_oversample: if model.predict_reward_done && has_dones {
                cfg.terminal_oversample
            } else {
                1
            },
            rare_class_oversample: if cfg.mode == OmniTrainMode::Joint {
                cfg.rare_class_oversample
            } else {
                1
            },
        })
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
    pub(super) vision_teacher: Option<FrozenVisionTeacher>,
    pub(super) pending_teacher_resume: bool,
    pub(super) pending_teacher_fingerprint: Option<u64>,
    pub(super) teacher_pseudo_boxes_generated: u64,
    pub(super) self_forcing_replacements: u64,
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
    /// Construct a fresh pixel-space [`OmniTrainer`] for `Joint` or `WorldSelfSupervised` training.
    pub fn new_world(
        model: FoloOmniModel,
        train_ds: Arc<dyn WorldDataset>,
        val_ds: Option<Arc<dyn WorldDataset>>,
        cfg: OmniTrainConfig,
        run_dir: Option<PathBuf>,
    ) -> Result<Self> {
        ensure_omni!(
            matches!(cfg.mode, OmniTrainMode::Joint | OmniTrainMode::WorldSelfSupervised),
            "OmniTrainer::new_world requires Joint or WorldSelfSupervised mode, got {:?} (use OmniTrainer::new_vision for VisionOnly)",
            cfg.mode
        );
        let mcfg = model.config().clone();
        cfg.validate(&mcfg)?;
        check_pixel_rgb_model(&mcfg, "OmniTrainer::new_world")?;
        validate_world_actions(&mcfg, &cfg, train_ds.action_space(), val_ds.as_deref())?;

        let (has_rewards, has_dones, action_space) =
            (train_ds.has_rewards(), train_ds.has_dones(), train_ds.action_space().clone());
        let windows = WorldWindows::new(&cfg, &mcfg, has_dones)?;
        let loader = SequenceLoader::new(
            train_ds,
            SequenceLoaderConfig {
                batch_size: cfg.batch_size,
                context_len: windows.context_len,
                rollout_len: cfg.bptt_steps,
                frame_stride: 1,
                size: [mcfg.image_size[0] as u32, mcfg.image_size[1] as u32],
                start_padding: StartPadding::RepeatFirst,
                sampling: WindowSampling::AllWindows,
                augment: is_augment_active(&cfg.augment).then(|| cfg.augment.clone()),
                u8_frames: !cfg.device.is_cpu() && cfg.bptt_steps == 1,
                normalize: FrameNormalize::NegOneToOne,
                workers: cfg.loader_workers,
                shuffle: true,
                drop_last: false,
                seed: cfg.seed,
                terminal_oversample: windows.terminal_oversample,
                rare_class_oversample: windows.rare_class_oversample,
                load_boxes: cfg.mode == OmniTrainMode::Joint,
                cache: if cfg.cache_ram { CacheMode::Ram } else { CacheMode::None },
                ..SequenceLoaderConfig::default()
            },
        )?;
        let mut val_boxes = None;
        if cfg.mode == OmniTrainMode::Joint {
            let train_classes = loader.box_classes();
            if let Some(train_classes) = train_classes {
                validate_dataset_classes("training world dataset", train_classes, &mcfg)?;
            } else if !cfg.vision_teacher.enabled {
                return Err(OmniError::Invalid(
                    "OmniTrainer::new_world in Joint mode requires a bounding-box sidecar (`*_boxes.json`); use WorldSelfSupervised for unboxed datasets"
                        .into(),
                ));
            }
            if let Some(vds) = val_ds.as_deref() {
                val_boxes = validate_val_boxes(vds, &mcfg, train_classes)?;
            }
        }
        let source = TrainDataSource::World {
            loader: WorldLoader::Pixel(Box::new(loader)),
            loader_prefix_offset: windows.prefix,
            has_rewards,
            has_dones,
            val_ds,
            val_boxes,
        };
        Self::finish_construct(model, None, cfg, Some(action_space), source, run_dir)
    }

    /// Construct a fresh [`OmniTrainer`] for `VisionOnly` training on any static-image [`Dataset`].
    pub fn new_vision(
        model: FoloOmniModel,
        train_ds: Arc<dyn Dataset>,
        val_ds: Option<Arc<dyn Dataset>>,
        cfg: OmniTrainConfig,
        run_dir: Option<PathBuf>,
    ) -> Result<Self> {
        ensure_omni!(
            cfg.mode == OmniTrainMode::VisionOnly,
            "OmniTrainer::new_vision requires OmniTrainMode::VisionOnly, got {:?}",
            cfg.mode
        );
        let mcfg = model.config().clone();
        cfg.validate(&mcfg)?;
        check_pixel_rgb_model(&mcfg, "OmniTrainer::new_vision")?;
        let size = [mcfg.image_size[0] as u32, mcfg.image_size[1] as u32];
        let imgsz = size[0].max(size[1]);
        let train_classes = train_ds.class_names();
        validate_dataset_classes("training vision dataset", train_classes, &mcfg)?;
        if let Some(ref vds) = val_ds {
            let val_classes = vds.class_names();
            validate_dataset_classes("validation vision dataset", val_classes, &mcfg)?;
            ensure_omni!(
                val_classes == train_classes,
                "validation vision dataset classes {val_classes:?} do not match training vision dataset classes {train_classes:?}"
            );
        }
        let loader = DataLoader::new_rect(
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
                cache: if cfg.cache_ram { CacheMode::Ram } else { CacheMode::None },
                ..LoaderConfig::default()
            },
            size,
        )?;
        let val_loader = val_ds
            .map(|vds| {
                let mut vcfg = LoaderConfig::val(cfg.batch_size, imgsz);
                vcfg.workers = cfg.loader_workers;
                vcfg.seed = cfg.seed ^ 0xA11A;
                vcfg.u8_images = !cfg.device.is_cpu();
                DataLoader::new_rect(vds, vcfg, size)
            })
            .transpose()?;
        Self::finish_construct(
            model,
            None,
            cfg,
            None,
            TrainDataSource::Vision { loader, val_loader },
            run_dir,
        )
    }

    /// Attach an auxiliary static-image [`Dataset`] for interleaved Vision + World co-training.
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

    /// Attach a strictly frozen [`FrozenVisionTeacher`] (`FoloV2Model`) for zero-manual-label
    /// pseudo-labeling during pixel-space `Joint` world training (supports both box-free and
    /// partially-labeled `.fep` datasets).
    ///
    /// Rejects latent pre-encoded training sources (where RGB frames are unavailable),
    /// `VisionOnly` / `WorldSelfSupervised` trainers when enabled, device mismatches, config
    /// mismatches against an explicit enabled `OmniTrainConfig::vision_teacher`, incompatible
    /// class orders (against both `model.class_names` and dataset box sidecars), and teacher
    /// fingerprint mismatches on checkpoint resume.
    pub fn with_vision_teacher(mut self, teacher: FrozenVisionTeacher) -> Result<Self> {
        match &self.source {
            TrainDataSource::World { loader: WorldLoader::Pixel(_), .. } => {}
            TrainDataSource::World { loader: WorldLoader::Latent(_), .. } => {
                return Err(OmniError::Invalid(
                    "OmniTrainer::with_vision_teacher is incompatible with latent pre-encoded batches (RGB pixel frames are not available for the vision teacher)"
                        .into(),
                ));
            }
            TrainDataSource::Vision { .. } => {
                return Err(OmniError::Invalid(
                    "OmniTrainer::with_vision_teacher is only supported for pixel-space Joint world training, not VisionOnly"
                        .into(),
                ));
            }
        }
        if teacher.config().enabled {
            ensure_omni!(
                self.cfg.mode == OmniTrainMode::Joint,
                "OmniTrainer::with_vision_teacher: enabled vision teacher requires OmniTrainMode::Joint (got {:?})",
                self.cfg.mode
            );
        }
        let ds_classes = self.source.world_box_classes().or_else(|| self.source.world_val_box_classes());
        teacher.validate_for_student_classes(self.model.config(), ds_classes)?;
        ensure_omni!(
            teacher.device() == self.cfg.device,
            "OmniTrainer::with_vision_teacher: teacher device ({:?}) does not match trainer device ({:?})",
            teacher.device(),
            self.cfg.device
        );
        if self.pending_teacher_resume {
            ensure_omni!(
                self.cfg.vision_teacher.eq_exact(teacher.config()),
                "OmniTrainer::with_vision_teacher: resumed teacher config does not match checkpoint vision_teacher config"
            );
            let saved_fp = self.pending_teacher_fingerprint.ok_or_else(|| {
                OmniError::Invalid(
                    "OmniTrainer::with_vision_teacher: missing checkpoint folo.omni.teacher_fingerprint"
                        .into(),
                )
            })?;
            let got_fp = teacher.fingerprint()?;
            ensure_omni!(
                got_fp == saved_fp,
                "OmniTrainer::with_vision_teacher: resumed teacher fingerprint ({got_fp:#018x}) does not match checkpoint teacher fingerprint ({saved_fp:#018x}); attach the exact same frozen detector weights, head mode, and class order"
            );
            self.pending_teacher_resume = false;
            self.pending_teacher_fingerprint = None;
        } else {
            if self.cfg.vision_teacher.enabled {
                ensure_omni!(
                    self.cfg.vision_teacher.eq_exact(teacher.config()),
                    "OmniTrainer::with_vision_teacher: attached teacher config does not match already-enabled OmniTrainConfig::vision_teacher"
                );
            }
            if self.cfg.mode == OmniTrainMode::Joint && self.source.world_box_classes().is_none() {
                ensure_omni!(
                    teacher.config().enabled,
                    "OmniTrainer::with_vision_teacher: Joint training on a box-free dataset requires VisionTeacherConfig::enabled = true"
                );
            }
            self.cfg.vision_teacher = teacher.config().clone();
        }
        self.vision_teacher = Some(teacher);
        Ok(self)
    }

    pub(super) fn aux_vision_resume_state(&self) -> Option<AuxVisionResumeState> {
        self.aux_vision.as_ref().map(AuxVisionState::resume_state).or(self.pending_aux_resume)
    }

    pub(super) fn finish_construct(
        mut model: FoloOmniModel,
        vae: Option<WorldVae>,
        cfg: OmniTrainConfig,
        action_space: Option<ActionSpace>,
        source: TrainDataSource,
        run_dir: Option<PathBuf>,
    ) -> Result<Self> {
        let steps_per_epoch = source.batches_per_epoch().div_ceil(cfg.grad_accum_steps).max(1) as u64;
        if model.device() != cfg.device {
            model.to_device(cfg.device)?;
        }
        model.train();

        let ema = cfg
            .use_ema
            .then(|| {
                ModelEma::with_power(model.clone_weights()?, &model, cfg.ema_power).map_err(OmniError::from)
            })
            .transpose()?;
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
            vision_teacher: None,
            pending_teacher_resume: false,
            pending_teacher_fingerprint: None,
            teacher_pseudo_boxes_generated: 0,
            self_forcing_replacements: 0,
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

    /// Active adaptive detection loss weight multiplier (`1.0` when disabled; clamped to `[0.5, 2.5]`).
    pub fn task_balance_det_scale(&self) -> f32 {
        if self.cfg.adaptive_task_balance { self.task_balance.det_scale } else { 1.0 }
    }

    /// Borrow the attached frozen vision teacher, if any.
    pub fn vision_teacher(&self) -> Option<&FrozenVisionTeacher> {
        self.vision_teacher.as_ref()
    }

    /// Cumulative number of teacher pseudo-label bounding boxes generated by this trainer so far.
    pub fn teacher_pseudo_boxes_generated(&self) -> u64 {
        self.teacher_pseudo_boxes_generated
    }

    /// Cumulative number of Self-Forcing context-frame lane replacements applied by this trainer instance.
    pub fn self_forcing_replacements(&self) -> u64 {
        self.self_forcing_replacements
    }

    /// Consume the trainer and return the live training model.
    pub fn into_model(self) -> FoloOmniModel {
        self.model
    }
}
