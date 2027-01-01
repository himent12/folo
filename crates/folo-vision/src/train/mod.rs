//! The trainer: docs/MODEL.md §8 end to end.
//!
//! [`Trainer`] wires folo-data's [`DataLoader`] to the model, loss, optimizer, LR schedule, EMA, mixed precision,
//! distillation, validation, and atomic epoch-boundary checkpoints.

pub mod auto_batch;
pub mod aux_head;
mod backbone_lr;
pub mod bn_recal;
mod checkpoint;
mod checksum;
mod class_weights;
mod config;
mod device;
mod distill_step;
mod epoch;
mod events;
pub(crate) mod feed;
pub mod gauge;
mod image_cache;
pub mod local_swarm;
mod lora;
mod object_size;
mod optim;
mod plots;
mod run;
mod setup;
mod sources;
mod start_record;
pub mod swarm;
mod teacher;
#[cfg(test)]
mod tests;
mod time_limit;
pub mod trackers;
mod transfer;
mod view;
mod writer;

pub use auto_batch::{
    AutoBatchPlan, AutoBatchRequest, BatchLimitFactor, DEFAULT_AUTO_BATCH_UTILIZATION, HeadroomSummary,
    MAX_AUTO_BATCH, MAX_AUTO_BATCH_CLASSES, MAX_AUTO_BATCH_UTILIZATION, MIN_AUTO_BATCH_UTILIZATION,
    MemoryFootprint, auto_batch_plan, estimate_training_footprint, forward_gflops, probe_batch_size,
};
pub use aux_head::{AuxBackboneHead, AuxBackboneLevel, AuxBranch};
pub use bn_recal::{BnRecalReport, recalibrate_bn_stats};
pub use checkpoint::open_checkpoint;
pub(crate) use checkpoint::{DOWNLOAD_CHUNK, download_all};
pub use checksum::{Reads, check_start, check_weights};
pub use config::{
    DEFAULT_DFL_OT_WEIGHT, FOLO2_CAUTIOUS_WEIGHT_DECAY, FOLO2_RPIOU_BOX_GAIN, LrScheduleKind, MuSgdConfig,
    OptimizerChoice, ResolvedOptim, TrainConfig, TrainRecipe, WsdTailKind, default_workers, f32_decimal,
    resolve_device,
};
pub use device::{
    amp_available, amp_not_supported, amp_support, can_place, discover_all_hardware_adapters,
    discover_hardware_adapters, format_device_list, is_all_gpus_spec, parse_device_list,
    parse_device_list_for, place_model, resolve_devices, select_all_hardware_adapters,
    select_hardware_adapters,
};
pub use events::{EventSink, channel_sink, event_record, rfc3339_now};
pub use gauge::{GAUGE_TARGET_NORM, GaugeNormReport, apply_floor_gauge_norm};
pub use local_swarm::{LocalExchange, LocalSwarmTrainer, resume_local_swarm, train_local_swarm};
pub use run::{early_stopped_at, update_best};
pub use setup::{resumed_close_mosaic, schedule_warnings};
pub use sources::SourceFiles;
pub use start_record::{START_RECORD_DIR, check_start_record_cache};
pub use teacher::{resolve_teacher, resolve_teachers};
pub use trackers::{TrackerConfig, TrainTracker};

use std::collections::BTreeMap;
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;

use folo_api::{LogLevel, RunStatus};
use folo_core::{Device, Tensor};
use folo_data::{Batch, DataLoader, Dataset};
use folo_nn::io::BestState;
use folo_nn::optim::{GradAccumulator, Optimizer};
use folo_nn::{GradScaler, LrSchedule, ModelEma, Module};

use crate::error::Result;
use crate::loss::LossConfig;
use crate::model::v2::FoloV2Model;
use crate::model::{Detector, FoloModel};
use device::{device_not_found, place_detector};
use events::Emitter;

/// MuSGD's LR factor for the head's class branches (docs/MODEL.md §8.2).
pub const MUSGD_CLS_LR_FACTOR: f64 = 3.0;
/// Consecutive non-finite batches that fail the run (§8.3).
pub const MAX_NONFINITE_BATCHES: usize = 10;
/// Extra `folo.train` key holding the number of training images, checked on resume.
pub const TRAIN_IMAGES_KEY: &str = "train_images";
/// Extra `folo.train` and `config.json` key holding the run's [`SourceFiles`].
pub const SOURCES_KEY: &str = "source_sha256";
/// Present only for runs that exclude pseudo-label ignore regions from repeat-factor sampling.
const RFS_POSITIVE_EPOCH_LEN: &str = "rfs_positive_epoch_len";
/// Extra `folo.train` key holding the epochs at the end of the run with mosaic off.
pub const CLOSE_MOSAIC_KEY: &str = "close_mosaic_epochs";
/// Checkpoint metadata key holding the run of non-finite batches at the end of the checkpoint's epoch.
pub const NONFINITE_STREAK_KEY: &str = "folo.nonfinite_streak";
/// Runs from scratch with fewer optimizer steps than this get a warning ([`schedule_warnings`]).
pub const SHORT_RUN_STEPS: u64 = 200;
/// Checkpoint metadata key of a mixed-precision run's loss scaler.
pub const AMP_KEY: &str = "folo.amp";
/// Checkpoint metadata key holding the WIoU v3 running EMA `L_IoU_bar`.
pub const WIOU_IOU_MEAN_KEY: &str = "folo.wiou_iou_mean";
/// Checkpoint metadata key holding the WIoU v3 running EMA `L_IoU_bar` of the `o2o` branch.
pub const WIOU_IOU_MEAN_O2O_KEY: &str = "folo.wiou_iou_mean_o2o";
/// Metadata key holding the global optimizer step in a mid-epoch `weights/step.folo` snapshot.
pub const STEP_KEY: &str = "folo.step";
/// Consecutive optimizer steps skipped for non-finite gradients that fail a mixed-precision run (§8.8).
pub const MAX_AMP_SKIPS: usize = 50;

/// The data of a run.
#[derive(Clone)]
pub struct TrainData {
    /// Training split.
    pub train: Arc<dyn Dataset>,
    /// Validation split; when empty, the training split is validated instead.
    pub val: Arc<dyn Dataset>,
    /// Class names, index = class id.
    pub classes: Vec<String>,
}

/// How a run is observed and controlled, including optional distributed training.
pub struct TrainOptions {
    /// Data-parallel local SGD on an explicitly configured group of workers.
    pub swarm: Option<swarm::Swarm>,
    /// Write `config.json`, `metrics.jsonl`, checkpoints, samples and the plots of [`TrainConfig::plots`] here.
    pub run_dir: Option<PathBuf>,
    /// Event consumer.
    pub events: Option<EventSink>,
    /// Minimum interval between `step` events sent to `events`.
    pub step_interval: Duration,
    /// Set to stop the run at the end of the current batch.
    pub stop: Arc<AtomicBool>,
    /// Start from these weights (transfer learning; ignored by [`Trainer::resume`]).
    pub weights: Option<PathBuf>,
    /// How the training loader keeps images between epochs. It does not change what is trained.
    pub cache: folo_data::CacheMode,
    /// The folder of [`folo_data::CacheMode::Disk`], which needs it. Runs and datasets can share it.
    pub cache_dir: Option<PathBuf>,
    /// Warnings of the caller for the log of the run, such as
    /// [`LoadReport::left_out_warning`](folo_data::LoadReport::left_out_warning).
    pub warnings: Vec<String>,
    /// The version of the program, such as `folo --version` prints, for the record of [`TrainConfig::start_record`].
    /// `None` names the version of this crate.
    pub program: Option<String>,
    /// Test support: pauses the run at chosen epoch boundaries.
    #[doc(hidden)]
    pub after_epoch: Option<Box<dyn EpochHook>>,
}

/// [`TrainOptions::after_epoch`]: test support, called on the training thread at every epoch boundary.
#[doc(hidden)]
pub trait EpochHook: Send {
    /// Whether the run pauses after 1-based `epoch`.
    fn pauses(&mut self, epoch: u32) -> bool;
    /// Called once the epoch's files are written and its `epoch` event delivered.
    fn pause(&mut self, epoch: u32, stop: &AtomicBool);
}

impl Default for TrainOptions {
    fn default() -> Self {
        Self {
            swarm: None,
            run_dir: None,
            events: None,
            step_interval: Duration::from_millis(100),
            stop: Arc::new(AtomicBool::new(false)),
            weights: None,
            cache: folo_data::CacheMode::None,
            cache_dir: None,
            warnings: Vec::new(),
            program: None,
            after_epoch: None,
        }
    }
}

/// Settings a resume may change (they do not affect the numbers).
#[derive(Clone, Debug, Default)]
pub struct ResumeOverrides {
    /// Loader worker threads.
    pub workers: Option<usize>,
    /// Device.
    pub device: Option<String>,
    /// How the dataset is read ([`TrainConfig::data_format`]).
    pub data_format: Option<folo_data::Format>,
    /// Distillation from the resumed epoch on (`None` keeps what the run stored).
    pub distill: Option<crate::loss::DistillConfig>,
    /// The teacher was named for this resume, so a teacher file with other content than before is intended. Without it,
    /// such a file fails the resume, unless [`Self::distill`] names another teacher than the run stored.
    pub new_teacher: bool,
    /// Another [`TrainConfig::max_time_secs`] (`None` keeps the stored one). The time counts again from the resume.
    pub max_time_secs: Option<f64>,
}

/// How a run ended.
#[derive(Clone, Debug)]
pub struct TrainSummary {
    /// `completed` (all epochs, or early stopping) or `stopped`.
    pub status: RunStatus,
    /// Epochs completed over the whole run (including those before a resume).
    pub epochs_completed: u32,
    /// True if patience ended the run before `epochs`.
    pub early_stopped: bool,
    /// True if [`TrainConfig::max_time_secs`] ended the run before `epochs`. Its status is then `stopped`, and it can be
    /// resumed.
    pub time_limit: bool,
    /// Best epoch (1-based) and its fitness (mAP@0.5:0.95), if any epoch was validated.
    pub best: Option<(u32, f64)>,
    /// The best epoch's metrics.
    pub best_metrics: Option<folo_api::ValMetrics>,
    /// Every epoch validated by this process, in order.
    pub epochs: Vec<folo_api::Epoch>,
    /// `weights/last.folo`, if written.
    pub last: Option<PathBuf>,
    /// `weights/best.folo`, if written.
    pub best_weights: Option<PathBuf>,
}

/// The training loop of docs/MODEL.md §8.
pub struct Trainer {
    swarm: Option<swarm::Swarm>,
    cfg: TrainConfig,
    data: TrainData,
    device: Device,
    model: Detector,
    ema: Option<ModelEma<Detector>>,
    teacher: Option<teacher::Teacher>,
    distill_adapters: Option<crate::loss::distill::DistillAdapters>,
    aux_head: Option<AuxBackboneHead>,
    lora: Option<lora::LoraRun>,
    opt: Box<dyn Optimizer>,
    sched: LrSchedule,
    acc: GradAccumulator,
    loader: DataLoader,
    rfs_positives_only: bool,
    loss_cfg: LossConfig,
    class_weights: Option<Tensor>,
    resolved: ResolvedOptim,
    nb: usize,
    accumulate: usize,
    epoch: u32,
    best: BestState,
    best_metrics: Option<folo_api::ValMetrics>,
    emitter: Emitter,
    opts_dir: Option<PathBuf>,
    stop: Arc<AtomicBool>,
    pending_logs: Vec<(LogLevel, String)>,
    disk_cache_warned: image_cache::Warned,
    warnings: Vec<String>,
    at_boundary: bool,
    consecutive_bad: usize,
    wiou_iou_mean: f32,
    wiou_iou_mean_o2o: f32,
    extra_meta: BTreeMap<String, String>,
    sources: Option<SourceFiles>,
    /// Where the start weights of a new run came from.
    weights_file: Option<PathBuf>,
    program: Option<String>,
    last_saved: Option<(PathBuf, u32)>,
    scaler: Option<GradScaler>,
    prefetched: Option<(u32, feed::TrainSource)>,
    pending_write: Option<writer::PendingWrite>,
    after_epoch: Option<Box<dyn EpochHook>>,
    auto_batch_plan: Option<AutoBatchPlan>,
    time: time_limit::TimeLimit,
}

type BatchSource = Box<dyn Iterator<Item = Result<(Batch, Option<folo_gpu::Staged>)>> + Send>;

impl Trainer {
    /// The resolved configuration (`folo.train`).
    pub fn config(&self) -> &TrainConfig {
        &self.cfg
    }
    /// The device the run trains on.
    pub fn device(&self) -> Device {
        self.device
    }
    /// The live training model (v1 `folo-*`; panics on `folo2-*`).
    pub fn model(&self) -> &FoloModel {
        self.model
            .as_v1()
            .expect("Trainer::model() requires a FOLO v1 model; use Trainer::detector() or Trainer::model_v2() for folo2-*")
    }
    /// The live training detector (`folo-*` or `folo2-*`).
    pub fn detector(&self) -> &Detector {
        &self.model
    }
    /// The live FOLO v2 training model, if training `folo2-*`.
    pub fn model_v2(&self) -> Option<&FoloV2Model> {
        self.model.as_v2()
    }
    /// The EMA model (eval mode, v1 `folo-*`), if the run keeps one.
    pub fn ema_model(&self) -> Option<&FoloModel> {
        self.ema.as_ref().and_then(|e| e.module().as_v1())
    }
    /// The EMA detector (`folo-*` or `folo2-*`, eval mode), if the run keeps one.
    pub fn ema_detector(&self) -> Option<&Detector> {
        self.ema.as_ref().map(|e| e.module())
    }
    /// The EMA FOLO v2 model (eval mode), if training `folo2-*` with EMA enabled.
    pub fn ema_model_v2(&self) -> Option<&FoloV2Model> {
        self.ema.as_ref().and_then(|e| e.module().as_v2())
    }
    /// The optimizer the config resolved to.
    pub fn optimizer(&self) -> ResolvedOptim {
        self.resolved
    }
    /// The optimizer's parameter groups.
    pub fn param_groups(&self) -> &[folo_nn::optim::ParamGroup] {
        self.opt.groups()
    }
    /// Training-only distillation projection adapters (`distill_adapter.*`), if CWD, cross-scale
    /// CrossKD, or VFM P5/P4/P3 adapters are active.
    pub fn distill_adapters(&self) -> Option<&crate::loss::distill::DistillAdapters> {
        self.distill_adapters.as_ref()
    }
    /// Training-only auxiliary backbone supervision head (`aux_head.*`), if `aux_head_gain > 0`.
    pub fn aux_head(&self) -> Option<&AuxBackboneHead> {
        self.aux_head.as_ref()
    }
    /// The low-rank adapters (`lora.*`), if `lora_rank > 0`.
    pub fn lora_adapters(&self) -> Option<&folo_nn::lora::LoraAdapters> {
        self.lora.as_ref().map(lora::LoraRun::adapters)
    }
    /// Training batches per epoch, `nb`.
    pub fn batches_per_epoch(&self) -> usize {
        self.nb
    }
    /// Batches per accumulation window.
    pub fn accumulate(&self) -> usize {
        self.accumulate
    }
    /// The LR schedule.
    pub fn schedule(&self) -> &LrSchedule {
        &self.sched
    }
    /// Epochs completed so far.
    pub fn epochs_completed(&self) -> u32 {
        self.epoch
    }
    /// The early-stopping state.
    pub fn best(&self) -> BestState {
        self.best
    }
    /// Non-finite batches in a row so far.
    pub fn nonfinite_streak(&self) -> usize {
        self.consecutive_bad
    }
    /// The [`schedule_warnings`] of this run.
    pub fn warnings(&self) -> &[String] {
        &self.warnings
    }
    /// The loss scaler of a mixed-precision run (`amp`).
    pub fn loss_scaler(&self) -> Option<&GradScaler> {
        self.scaler.as_ref()
    }
    /// The flag [`TrainOptions::stop`] that stops this run.
    pub fn stop_flag(&self) -> Arc<AtomicBool> {
        self.stop.clone()
    }
    /// The GPU auto-batch sizing plan, when [`TrainConfig::auto_batch`] ran on a GPU.
    pub fn auto_batch_plan(&self) -> Option<&AutoBatchPlan> {
        self.auto_batch_plan.as_ref()
    }

    /// The files the run took weights from, `None` when it was resumed from a checkpoint that does not say.
    pub fn sources(&self) -> Option<&SourceFiles> {
        self.sources.as_ref()
    }

    fn stopping(&self) -> bool {
        self.stop.load(Ordering::Relaxed)
    }

    /// docs/API.md's `Run.resolved` for this run.
    pub fn resolved_train(&self) -> folo_api::ResolvedTrain {
        let mut r = self.resolved.to_api(&self.cfg, self.accumulate, self.sched.contract().steps_per_epoch);
        if let Some(e) = &self.ema {
            let c = e.contract();
            (r.ema_decay, r.ema_tau) =
                if c.power.is_some() { (None, None) } else { (Some(c.decay), Some(c.tau)) };
        }
        if let Some(m) = &mut r.musgd {
            *m = config::musgd_in_use(&self.opt.contract(), m.cls_lr);
        }
        r
    }

    /// The `config.json` of the run: the resolved config plus derived numbers.
    pub fn run_config(&self) -> serde_json::Value {
        let c = self.sched.contract();
        let mut obj = serde_json::json!({
            "train": self.cfg,
            "arch": self.model.arch(),
            "classes": self.data.classes,
            "params": self.model.num_parameters(),
            "device": self.device.to_string(),
            "train_images": self.data.train.len(),
            "val_images": self.data.val.len(),
            "optimizer": {
                "type": self.resolved.kind.as_str(),
                "lr0": self.resolved.lr0,
                "momentum": self.resolved.momentum,
                "warmup_bias_lr": self.resolved.warmup_bias_lr,
                "weight_decay": self.cfg.resolved_wd_mode(self.resolved.kind, self.accumulate).2,
            },
            "batches_per_epoch": self.nb,
            "accumulate": self.accumulate,
            "steps_per_epoch": c.steps_per_epoch,
            "total_iters": self.sched.total_iters(),
            "warmup_iters": c.warmup_iters,
            "close_mosaic_epochs": self.cfg.augment.close_mosaic_epochs(self.cfg.epochs),
            "warnings": self.warnings,
            "resolved": self.resolved_train(),
        });
        if let (Some(plan), Some(map)) = (&self.auto_batch_plan, obj.as_object_mut()) {
            map.insert("auto_batch".into(), serde_json::json!(plan));
        }
        if let Some(s) = &self.sources {
            obj[SOURCES_KEY] = serde_json::json!(s);
        }
        if let Some(s) = &self.swarm {
            obj["swarm"] = serde_json::json!({"rank": s.rank(), "size": s.size(), "local_images": s.images(self.loader.epoch_len())});
        }
        obj
    }
}
