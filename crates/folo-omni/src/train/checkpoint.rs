//! Full resumable `.folo` (`folo.task = "omni"`) checkpoint IO and partial transfer/upgrade
//! loading from standalone `folo-world` or `folo-vision` / `folo-omni` checkpoints.

use std::path::{Path, PathBuf};
use std::sync::Arc;

use folo_api::OmniTrainMode;
use folo_core::rng::Rng;
use folo_core::{Tensor, no_grad};
use folo_data::Dataset;
use folo_data::world::{ActionSpace, WorldDataset};
use folo_nn::amp::GradScaler;
use folo_nn::io::{
    BestState, CheckpointParts, FileKind, FileMetadata, FoloFile, Resumed, RngState, save_checkpoint_any,
};
use folo_nn::optim::Optimizer;
use folo_nn::{EmaState, LrSchedule, Module};

use super::config::{OmniTrainConfig, validate_resume_config_compat};
use super::trainer::{BestWeights, OmniTrainer, restore_model_from_cpu_snapshot, snapshot_model_cpu};
use super::vision_transfer::{commit_staged_tensors, transfer_from_vision_detector};
use crate::config::OmniModelConfig;
use crate::error::{OmniError, Result};
use crate::io::{
    OMNI_TASK, OmniWeightsMeta, load_omni_weights_from_bytes, omni_task_kind, save_omni_weights,
};
use crate::model::FoloOmniModel;

/// Filename used for the two-phase crash-safe staging write before promoting to `weights/best.folo`.
pub(super) const BEST_STAGING_FILENAME: &str = "best.staging.folo";

/// Revision of [`crate::OmniObjective`] loss/validation scaling stored in checkpoint metadata
/// (`folo.omni.objective_rev`).
///
/// - Rev 1 -> 2: high-`t` (`t > 0.5`) causal `FuturePyramid` calibration changed `train_loss.total`
///   scale on high-`t` batches (`!best_from_val`).
/// - Rev 2 -> 3: eval-mode `o2o_head = true` detection validation switched from one-to-many to
///   matching one-to-one assignment (`o2o_branch(true)`), changing `VisionOnly` `val_det_loss`
///   scale when `o2o_head = true`.
const OMNI_OBJECTIVE_REV: u32 = 3;

/// Everything needed to write a full resumable `folo.task = "omni"` training checkpoint.
pub struct OmniCheckpointParts<'a> {
    /// Live training model.
    pub model: &'a FoloOmniModel,
    /// Model metadata stored in `folo.config`.
    pub meta: &'a OmniWeightsMeta,
    /// Optional EMA shadow model.
    pub ema: Option<&'a dyn EmaState>,
    /// Active optimizer (`AdamW` or `MuSgd`).
    pub optimizer: &'a dyn Optimizer,
    /// Active LR schedule.
    pub schedule: &'a LrSchedule,
    /// Optional AMP gradient scaler (`folo.amp`).
    pub scaler: Option<&'a GradScaler>,
    /// Deterministic RNG streams (`folo.rng`).
    pub rng: &'a RngState,
    /// Completed epochs (`folo.epoch`).
    pub epoch: u64,
    /// Best-epoch tracking (`folo.best`).
    pub best: BestState,
    /// Whether `best.fitness` came from validation (`true`) rather than negative train loss (`false`).
    pub best_from_val: bool,
    /// Serialised training config (`folo.train`).
    pub train_config: &'a serde_json::Value,
    /// Optional latest metrics (`folo.metrics`).
    pub metrics: Option<serde_json::Value>,
}

/// Restored training state returned by [`resume_omni_checkpoint`].
pub struct OmniResumed {
    /// Parsed [`OmniWeightsMeta`] from `folo.config`.
    pub meta: OmniWeightsMeta,
    /// Core resumed state (schedule, RNG streams, epoch, best, train config, load report).
    pub resumed: Resumed,
    /// Optional restored [`GradScaler`] if `folo.amp` was present in the checkpoint.
    pub scaler: Option<GradScaler>,
    /// Saved provenance of `resumed.best.fitness`.
    pub best_from_val: Option<bool>,
    /// Saved `folo.omni.objective_rev` (`1` for legacy pre-calibration checkpoints without the key).
    pub objective_rev: u32,
    /// Optional saved checkpoint metrics (`folo.metrics`, e.g. `best_val_psnr` / `best_val_det_loss`).
    pub metrics: Option<serde_json::Value>,
    /// Optional optimizer step count when `resumed.best` was recorded (`folo.omni.best_step`).
    pub best_step: Option<u64>,
    /// Optional 128-bit content digest of the matching `best.folo` weights file (`folo.omni.best_hash`).
    pub best_hash: Option<String>,
}

/// Write a full resumable `folo.task = "omni"` checkpoint (`folo.kind = "checkpoint"`) atomically.
pub fn save_omni_checkpoint(path: impl AsRef<Path>, parts: &OmniCheckpointParts<'_>) -> Result<()> {
    save_omni_checkpoint_with_best_id(path, parts, None, None)
}

fn save_omni_checkpoint_with_best_id(
    path: impl AsRef<Path>,
    parts: &OmniCheckpointParts<'_>,
    best_step: Option<u64>,
    best_hash: Option<&str>,
) -> Result<()> {
    parts.meta.validate()?;
    if !parts.meta.model.same_architecture(parts.model.config()) {
        return Err(OmniError::Invalid(
            "save_omni_checkpoint: OmniWeightsMeta model config does not match actual FoloOmniModel".into(),
        ));
    }
    let mut cm = parts.meta.to_custom_metadata(FileKind::Checkpoint, parts.metrics.clone())?;
    if let Some(scaler) = parts.scaler {
        cm.extra.insert("folo.amp".into(), scaler.to_json());
    }
    cm.extra
        .insert("folo.omni.best_from_val".into(), if parts.best_from_val { "true" } else { "false" }.into());
    cm.extra.insert("folo.omni.objective_rev".into(), OMNI_OBJECTIVE_REV.to_string());
    if let Some(step) = best_step {
        cm.extra.insert("folo.omni.best_step".into(), step.to_string());
    }
    if let Some(hash) = best_hash {
        cm.extra.insert("folo.omni.best_hash".into(), hash.to_string());
    }
    let nn_parts = CheckpointParts {
        model: parts.model,
        ema: parts.ema,
        optimizer: parts.optimizer,
        schedule: parts.schedule,
        rng: parts.rng,
        epoch: parts.epoch,
        best: parts.best,
        train_config: parts.train_config,
    };
    save_checkpoint_any(path, &FileMetadata::from(cm), &nn_parts)?;
    Ok(())
}

/// Inspect both [`OmniWeightsMeta`] and the embedded [`OmniTrainConfig`] from a saved omni checkpoint
/// without allocating model or optimizer tensors.
pub fn inspect_omni_checkpoint(path: impl AsRef<Path>) -> Result<(OmniWeightsMeta, OmniTrainConfig)> {
    let file = FoloFile::open(path)?;
    if file.task() != omni_task_kind() {
        return Err(OmniError::Invalid(format!(
            "expected omni checkpoint (folo.task = `{OMNI_TASK}`), found `{}`",
            file.task()
        )));
    }
    let cm = file
        .as_custom_metadata()
        .ok_or_else(|| OmniError::Invalid("omni checkpoint is missing CustomMetadata".into()))?;
    let meta: OmniWeightsMeta = cm.parse_config()?;
    meta.validate()?;
    let ckpt = file
        .checkpoint()
        .ok_or_else(|| OmniError::Invalid("omni file is weights-only (not a checkpoint)".into()))?;
    let train_cfg: OmniTrainConfig = serde_json::from_value(ckpt.train.clone())
        .map_err(|e| OmniError::Invalid(format!("invalid `folo.train` config in omni checkpoint: {e}")))?;
    Ok((meta, train_cfg))
}

/// Open an omni checkpoint and restore `model`, `optimizer`, optional `ema`, `schedule`, `rng`, and
/// optional `GradScaler` in place for bit-exact continuation.
pub fn resume_omni_checkpoint(
    path: impl AsRef<Path>,
    model: &FoloOmniModel,
    optimizer: &mut dyn Optimizer,
    ema: Option<&mut dyn EmaState>,
) -> Result<OmniResumed> {
    let file = FoloFile::open(path)?;
    if file.task() != omni_task_kind() {
        return Err(OmniError::Invalid(format!(
            "expected omni checkpoint (folo.task = `{OMNI_TASK}`), found `{}`",
            file.task()
        )));
    }
    let cm = file
        .as_custom_metadata()
        .ok_or_else(|| OmniError::Invalid("omni checkpoint is missing CustomMetadata".into()))?;
    let meta: OmniWeightsMeta = cm.parse_config()?;
    meta.validate()?;
    if !meta.model.same_architecture(model.config()) {
        return Err(OmniError::Invalid(format!(
            "checkpoint model config {:?} does not match target model config {:?}",
            meta.model,
            model.config()
        )));
    }
    let scaler = cm.extra.get("folo.amp").map(|s| GradScaler::from_json(s)).transpose()?;
    let best_from_val = match cm.extra.get("folo.omni.best_from_val").map(String::as_str) {
        Some("true") => Some(true),
        Some("false") => Some(false),
        Some(other) => {
            return Err(OmniError::Invalid(format!(
                "invalid folo.omni.best_from_val metadata value {other:?}"
            )));
        }
        None => None,
    };
    let objective_rev = match cm.extra.get("folo.omni.objective_rev").map(String::as_str) {
        Some(raw) => raw.parse::<u32>().map_err(|_| {
            OmniError::Invalid(format!("invalid folo.omni.objective_rev metadata value {raw:?}"))
        })?,
        None => 1,
    };
    let best_step = cm
        .extra
        .get("folo.omni.best_step")
        .map(|raw| {
            raw.parse::<u64>().map_err(|_| {
                OmniError::Invalid(format!("invalid folo.omni.best_step metadata value {raw:?}"))
            })
        })
        .transpose()?;
    let best_hash = cm.extra.get("folo.omni.best_hash").cloned();
    let metrics = cm.metrics.clone();
    let resumed = file.resume(model, optimizer, ema)?;
    Ok(OmniResumed { meta, resumed, scaler, best_from_val, objective_rev, metrics, best_step, best_hash })
}

/// Summary of a partial transfer/upgrade weight load into [`FoloOmniModel`].
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct TransferReport {
    /// Source `.folo` file task (`"world"`, `"detect"`, `"omni"`, ...).
    pub source_task: String,
    /// Number of destination tensors copied from the source checkpoint.
    pub loaded: usize,
    /// Destination tensor names copied from the source checkpoint.
    pub loaded_names: Vec<String>,
    /// Destination tensor names skipped (absent or shape mismatch).
    pub skipped_names: Vec<String>,
}

/// Verified top-level child module prefixes shared identically between standalone
/// `folo_world::FlowWorldModel` (or `LatentFlowWorldModel`'s `flow.*` child) and
/// `FoloOmniModel::dynamics.*`.
const FLOW_WORLD_DYNAMICS_PREFIXES: &[&str] = &[
    "in_conv.",
    "cond_embed.",
    "down.",
    "mid.",
    "up.",
    "out_norm.",
    "out_film.",
    "out_conv.",
    "reward_done_head.",
];

/// Build prioritized source tensor key candidates in `file` for a destination `FoloOmniModel`
/// tensor `dst_name`.
fn transfer_source_candidates(dst_name: &str) -> Vec<String> {
    let mut candidates = vec![format!("ema.{dst_name}"), dst_name.to_string()];
    if let Some(stripped) = dst_name.strip_prefix("dynamics.")
        && FLOW_WORLD_DYNAMICS_PREFIXES.iter().any(|prefix| stripped.starts_with(prefix))
    {
        // Standalone `FlowWorldModel` keys (and `LatentFlowWorldModel` `flow.*` keys).
        candidates.push(format!("ema.{stripped}"));
        candidates.push(stripped.to_string());
        candidates.push(format!("ema.flow.{stripped}"));
        candidates.push(format!("flow.{stripped}"));
    }
    candidates
}

/// Atomically transfer shape-compatible weights from a standalone `folo-world` (`FlowWorldModel` /
/// `LatentFlowWorldModel`), standalone `folo-vision` detector (`FoloModel` / `FoloV2Model`, unfused
/// `Conv2d + BatchNorm2d` or already-fused `Conv2d`), or `folo-omni` `.folo` weights/checkpoint
/// file into `model`.
///
/// - Prefers `ema.*` tensors when present in a checkpoint.
/// - For `folo-omni` files, matches exact `FoloOmniModel` keys (supporting `omni -> omni` upgrades
///   when changing `num_classes`, `action`, or `memory_channels`).
/// - For `folo-world` files, explicitly maps verified `FlowWorldModel` keys (`in_conv.*`,
///   `cond_embed.*`, `down.*`, `mid.*`, `up.*`, `out_norm.*`, `out_film.*`, `out_conv.*`,
///   `reward_done_head.*`) and `LatentFlowWorldModel` `flow.*` keys into `model.dynamics.*`.
/// - For `folo-vision` (`folo.task = "detect"`) files, folds any `BatchNorm2d` (and unfused v2
///   `WsQARepConv3x3` multi-branch kernels) into effective `Conv2d` weights (`w_eff = w * gamma /
///   sqrt(var + eps)`) and maps shape-compatible backbone/neck convolutions into `model.encoder.*`
///   and `model.neck.*` while leaving `GroupNorm`, attention/RoPE, head, bridge, and dynamics
///   layers untouched.
/// - Stages and converts every matched tensor BEFORE mutating `model`, and returns
///   [`OmniError::Invalid`] if zero compatible tensors match, guaranteeing zero partial updates.
pub fn transfer_from_world_or_vision(
    model: &FoloOmniModel,
    path: impl AsRef<Path>,
) -> Result<TransferReport> {
    let file = FoloFile::open(path)?;
    if file.task().is_detect() {
        return transfer_from_vision_detector(model, &file);
    }
    let source_task = file.task().to_string();
    let mut staged: Vec<(String, Tensor, Tensor)> = Vec::new();
    let mut skipped_names = Vec::new();

    let _ng = no_grad();
    for nt in model.named_tensors() {
        let dst_shape = nt.tensor.dims();
        let candidates = transfer_source_candidates(&nt.name);
        let matched = candidates
            .into_iter()
            .find(|cand| file.info(cand).is_some_and(|info| info.shape.as_slice() == dst_shape));

        if let Some(src_name) = matched {
            let mut src = file.tensor(&src_name)?;
            if src.dtype() != nt.tensor.dtype() {
                src = src.to_dtype(nt.tensor.dtype())?;
            }
            if src.device() != nt.tensor.device() {
                src = src.to_device(nt.tensor.device())?;
            }
            staged.push((nt.name, nt.tensor, src));
        } else {
            skipped_names.push(nt.name);
        }
    }

    if staged.is_empty() {
        return Err(OmniError::Invalid(format!(
            "transfer_from_world_or_vision: zero compatible tensors matched from `.folo` file (source task `{source_task}`)"
        )));
    }

    let loaded_names = commit_staged_tensors(staged)?;
    let loaded = loaded_names.len();
    Ok(TransferReport { source_task, loaded, loaded_names, skipped_names })
}

impl OmniTrainer {
    /// Resume a saved `Joint` or `WorldSelfSupervised` checkpoint bit-exactly on CPU using the
    /// [`OmniTrainConfig`] embedded inside the checkpoint.
    pub fn resume(
        checkpoint_path: impl AsRef<Path>,
        train_ds: Arc<dyn WorldDataset>,
        val_ds: Option<Arc<dyn WorldDataset>>,
        run_dir: Option<PathBuf>,
    ) -> Result<Self> {
        let (_meta, saved_cfg) = inspect_omni_checkpoint(&checkpoint_path)?;
        Self::resume_with_config(checkpoint_path, saved_cfg, train_ds, val_ds, run_dir)
    }

    /// Resume a saved `Joint` or `WorldSelfSupervised` checkpoint with an explicit [`OmniTrainConfig`]
    /// (allowing runtime overrides such as extending `epochs`, switching `device`, `val_every`,
    /// `loader_workers`, or `cache_ram` while validating all trajectory-defining settings match).
    pub fn resume_with_config(
        checkpoint_path: impl AsRef<Path>,
        cfg: OmniTrainConfig,
        train_ds: Arc<dyn WorldDataset>,
        val_ds: Option<Arc<dyn WorldDataset>>,
        run_dir: Option<PathBuf>,
    ) -> Result<Self> {
        let (ckpt_meta, _saved_cfg) = inspect_omni_checkpoint(&checkpoint_path)?;
        let model = FoloOmniModel::new(ckpt_meta.model.clone(), &mut Rng::seed(0))?;
        let train_space = train_ds.action_space().clone();
        let mut trainer = Self::new_world(model, train_ds, val_ds, cfg, run_dir)?;
        trainer.restore_from_checkpoint(&checkpoint_path, Some(&train_space))?;
        Ok(trainer)
    }

    /// Resume a saved `VisionOnly` checkpoint bit-exactly on CPU using the embedded [`OmniTrainConfig`].
    pub fn resume_vision(
        checkpoint_path: impl AsRef<Path>,
        train_ds: Arc<dyn Dataset>,
        val_ds: Option<Arc<dyn Dataset>>,
        run_dir: Option<PathBuf>,
    ) -> Result<Self> {
        let (_ckpt_meta, saved_cfg) = inspect_omni_checkpoint(&checkpoint_path)?;
        Self::resume_vision_with_config(checkpoint_path, saved_cfg, train_ds, val_ds, run_dir)
    }

    /// Resume a saved `VisionOnly` checkpoint with an explicit [`OmniTrainConfig`] (allowing runtime
    /// overrides such as extending `epochs`, switching `device`, `val_every`, `loader_workers`, or
    /// `cache_ram` while validating all trajectory-defining settings match).
    pub fn resume_vision_with_config(
        checkpoint_path: impl AsRef<Path>,
        cfg: OmniTrainConfig,
        train_ds: Arc<dyn Dataset>,
        val_ds: Option<Arc<dyn Dataset>>,
        run_dir: Option<PathBuf>,
    ) -> Result<Self> {
        let (ckpt_meta, _saved_cfg) = inspect_omni_checkpoint(&checkpoint_path)?;
        let model = FoloOmniModel::new(ckpt_meta.model.clone(), &mut Rng::seed(0))?;
        let mut trainer = Self::new_vision(model, train_ds, val_ds, cfg, run_dir)?;
        trainer.restore_from_checkpoint(&checkpoint_path, None)?;
        Ok(trainer)
    }

    fn restore_from_checkpoint(
        &mut self,
        ckpt_path: impl AsRef<Path>,
        train_space: Option<&ActionSpace>,
    ) -> Result<()> {
        let ema_ref: Option<&mut dyn EmaState> = match self.ema.as_mut() {
            Some(e) => Some(e),
            None => None,
        };
        let resumed = resume_omni_checkpoint(&ckpt_path, &self.model, self.optimizer.as_mut(), ema_ref)?;

        let saved_cfg: OmniTrainConfig = serde_json::from_value(resumed.resumed.train_config.clone())
            .map_err(|e| OmniError::Invalid(format!("checkpoint folo.train config is invalid: {e}")))?;
        validate_resume_config_compat(&saved_cfg, &self.cfg)?;

        if let (Some(saved_space), Some(cur_space)) = (&resumed.meta.action_space, train_space)
            && saved_space != cur_space
        {
            return Err(OmniError::Invalid(format!(
                "cannot resume: dataset action space {cur_space:?} does not match checkpoint action space {saved_space:?}"
            )));
        }

        let want_sched = self.schedule.contract();
        let got_sched = resumed.resumed.schedule.contract();
        if want_sched.steps_per_epoch != got_sched.steps_per_epoch || want_sched.kind != got_sched.kind {
            return Err(OmniError::Invalid(format!(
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
            return Err(OmniError::Invalid(format!(
                "cannot resume: requested epochs ({}) < checkpoint epochs ({})",
                want_sched.epochs, got_sched.epochs
            )));
        }

        match (self.cfg.amp, resumed.scaler) {
            (true, Some(sc)) => self.scaler = Some(sc),
            (true, None) => {
                return Err(OmniError::Invalid(
                    "checkpoint was saved with amp=true but is missing folo.amp scaler state".into(),
                ));
            }
            (false, Some(_)) => {
                return Err(OmniError::Invalid(
                    "checkpoint contains folo.amp scaler state and cannot be resumed with amp=false".into(),
                ));
            }
            (false, None) => self.scaler = None,
        }
        if !resumed.resumed.rng.streams.contains_key("omni") {
            return Err(OmniError::Invalid("checkpoint folo.rng is missing required `omni` stream".into()));
        }

        self.schedule = if want_sched.epochs > got_sched.epochs {
            let mut extended = got_sched.clone();
            extended.epochs = want_sched.epochs;
            LrSchedule::from_contract(extended)?
        } else {
            resumed.resumed.schedule
        };
        self.meta = resumed.meta;
        self.meta.default_solver = self.cfg.sample.solver;
        self.meta.default_denoise_steps = self.cfg.sample.num_steps;
        self.rng = resumed.resumed.rng;
        self.start_epoch = resumed.resumed.epoch as u32;
        self.best_from_val = resumed.best_from_val.unwrap_or(false);
        self.best = resolve_resumed_best(
            resumed.resumed.best,
            self.best_from_val,
            resumed.objective_rev,
            &self.cfg,
            self.model.config(),
        );
        self.best_val_psnr = None;
        self.best_val_det_loss = None;
        self.best_step = None;
        self.best_hash = None;

        if self.best.epoch > 0 {
            self.best_step = resumed.best_step;
            self.best_hash = resumed.best_hash;
            if let Some(ref metrics) = resumed.metrics {
                if self.best_from_val {
                    self.best_val_psnr = metrics
                        .get("best_val_psnr")
                        .and_then(serde_json::Value::as_f64)
                        .map(|v| v as f32)
                        .filter(|v| v.is_finite());
                }
                self.best_val_det_loss = metrics
                    .get("best_val_det_loss")
                    .and_then(serde_json::Value::as_f64)
                    .map(|v| v as f32)
                    .filter(|v| v.is_finite());
            } else if self.best_from_val
                && let Some(fit) = self.best.fitness
                && fit.is_finite()
            {
                // Legacy pre-metrics checkpoint fallback: derive the mode's primary val metric
                // from `best.fitness`.
                if self.cfg.mode == OmniTrainMode::VisionOnly {
                    self.best_val_det_loss = Some((-fit) as f32);
                } else {
                    self.best_val_psnr = Some(fit as f32);
                }
            }
            self.restore_resumed_best_weights(ckpt_path.as_ref())?;
        } else {
            self.best_from_val = false;
            self.best_weights = BestWeights::None;
        }

        self.model.train();
        Ok(())
    }

    /// Save a full resumable `.folo` (`folo.task = "omni"`) checkpoint at `epoch` completed epochs.
    pub fn save_checkpoint(&self, path: impl AsRef<Path>, epoch: u64) -> Result<()> {
        let train_json = serde_json::to_value(&self.cfg)
            .map_err(|e| OmniError::Invalid(format!("serialising OmniTrainConfig: {e}")))?;
        let ema_ref: Option<&dyn EmaState> = match self.ema.as_ref() {
            Some(e) => Some(e),
            None => None,
        };
        let metrics = (self.best_val_psnr.is_some() || self.best_val_det_loss.is_some()).then(|| {
            let mut m = serde_json::Map::new();
            if let Some(p) = self.best_val_psnr
                && p.is_finite()
            {
                m.insert("best_val_psnr".into(), serde_json::json!(f64::from(p)));
            }
            if let Some(dl) = self.best_val_det_loss
                && dl.is_finite()
            {
                m.insert("best_val_det_loss".into(), serde_json::json!(f64::from(dl)));
            }
            serde_json::Value::Object(m)
        });
        let parts = OmniCheckpointParts {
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
            metrics,
        };
        save_omni_checkpoint_with_best_id(path, &parts, self.best_step, self.best_hash.as_deref())
    }

    /// True if this trainer currently holds verified best-epoch weights (on disk or in a CPU
    /// snapshot) matching `self.best.epoch > 0`.
    pub fn has_best_weights(&self) -> bool {
        self.best.epoch > 0 && !matches!(self.best_weights, BestWeights::None)
    }

    /// Path to `run_dir/weights/best.folo` if and only if verified best-epoch weights have already
    /// been materialized there on disk (never returns a stale, unpromoted staging, or corrupt path).
    pub fn materialized_best_path(&self) -> Option<&Path> {
        let dir = self.run_dir.as_ref()?;
        if self.best.epoch <= 0 {
            return None;
        }
        match &self.best_weights {
            BestWeights::DiskFile { path, is_staging: false } => {
                let expected = dir.join("weights").join("best.folo");
                same_existing_file(path, &expected).then_some(path.as_path())
            }
            _ => None,
        }
    }

    /// Atomically publish any deferred pre-resume best weights (crash-recovery staging promotion,
    /// cross-directory carry-over, or standalone exact-peak CPU snapshot) into
    /// `run_dir/weights/best.folo`.
    ///
    /// Called automatically before checkpoint writes in [`Self::train_epoch`] and by CLI callers
    /// after acquiring a run-directory lock so [`Self::resume`] itself stays strictly read-only.
    pub fn materialize_best_weights(&mut self) -> Result<Option<PathBuf>> {
        let Some(ref dir) = self.run_dir else {
            return Ok(None);
        };
        if self.best.epoch <= 0 {
            return Ok(None);
        }
        let wdir = dir.join("weights");
        let dst_best = wdir.join("best.folo");
        match &self.best_weights {
            BestWeights::None => Ok(None),
            BestWeights::DiskFile { path, is_staging } => {
                if !same_existing_file(path, &dst_best) {
                    std::fs::create_dir_all(&wdir)?;
                    if *is_staging && same_parent_dir(path, &dst_best) {
                        folo_nn::io::rename_over(path, &dst_best)?;
                    } else {
                        atomic_copy_file(path, &dst_best)?;
                    }
                    self.best_weights = BestWeights::DiskFile { path: dst_best.clone(), is_staging: false };
                }
                Ok(Some(dst_best))
            }
            BestWeights::CpuSnapshot { tensors, persist_on_checkpoint } => {
                if !*persist_on_checkpoint {
                    return Ok(None);
                }
                std::fs::create_dir_all(&wdir)?;
                let mut cpu_model = FoloOmniModel::new(self.model.config().clone(), &mut Rng::seed(0))?;
                let target_dt = self.ema_model().unwrap_or(&self.model).weight_dtype();
                if cpu_model.weight_dtype() != target_dt {
                    cpu_model.to_dtype(target_dt)?;
                }
                let snap_clone: Vec<(String, Tensor)> =
                    tensors.iter().map(|(n, t)| (n.clone(), t.clone())).collect();
                restore_model_from_cpu_snapshot(&cpu_model, snap_clone)?;
                save_omni_weights(&dst_best, &cpu_model, &self.meta, None)?;
                self.best_hash = Some(hash_file_128(&dst_best)?);
                self.best_weights = BestWeights::DiskFile { path: dst_best.clone(), is_staging: false };
                Ok(Some(dst_best))
            }
        }
    }

    /// Resolve and validate pre-resume best weights for `ckpt_path` strictly READ-ONLY (zero
    /// filesystem writes or renames during trainer construction so callers can safely acquire
    /// output-directory locks before any mutation occurs).
    fn restore_resumed_best_weights(&mut self, ckpt_path: &Path) -> Result<()> {
        let expected_cfg = self.model.config().clone();
        let expected_hash = self.best_hash.as_deref();

        // Candidate provenance rules:
        // - `expected_hash.is_some()`: check `ckpt_dir/{best.folo, best.staging.folo}` and (when
        //   different) `run_dir/weights/{best.folo, best.staging.folo}`; every candidate MUST match
        //   the 128-bit digest.
        // - `expected_hash.is_none() && best_step.is_none()` (legacy pre-PR checkpoint): check ONLY
        //   `ckpt_dir/best.folo` (never `best.staging.folo` and never another `run_dir`).
        // - `expected_hash.is_none() && best_step.is_some()` (new checkpoint saved without a disk
        //   `best.folo`): never adopt an unverified sibling file; use exact-peak proof or fallback.
        let mut candidates: Vec<(PathBuf, bool)> = Vec::with_capacity(4);
        let ckpt_dir = ckpt_path.parent();
        if let Some(dir) = ckpt_dir {
            if expected_hash.is_some() {
                candidates.push((dir.join("best.folo"), false));
                candidates.push((dir.join(BEST_STAGING_FILENAME), true));
            } else if self.best_step.is_none() {
                candidates.push((dir.join("best.folo"), false));
            }
        }
        if let Some(ref run_dir) = self.run_dir
            && expected_hash.is_some()
        {
            let wdir = run_dir.join("weights");
            if !ckpt_dir.is_some_and(|cd| same_dir_path(cd, &wdir)) {
                candidates.push((wdir.join("best.folo"), false));
                candidates.push((wdir.join(BEST_STAGING_FILENAME), true));
            }
        }

        let mut matched: Option<(PathBuf, bool, FoloOmniModel, String)> = None;
        for (cand, is_staging) in candidates {
            if let Some((loaded_m, actual_hash)) =
                validate_best_candidate(&cand, &expected_cfg, expected_hash)
            {
                matched = Some((cand, is_staging, loaded_m, actual_hash));
                break;
            }
        }

        if let Some((cand_path, is_staging, loaded_m, actual_hash)) = matched {
            self.best_hash = Some(actual_hash);
            let same_output_dir = self
                .run_dir
                .as_ref()
                .is_some_and(|dir| same_parent_dir(&cand_path, &dir.join("weights").join("best.folo")));
            if same_output_dir {
                self.best_weights = BestWeights::DiskFile { path: cand_path, is_staging };
            } else {
                // Either `run_dir` is `None` or resuming into a DIFFERENT output directory: retain
                // the already-loaded verified CPU tensors directly (zero duplicate allocation and
                // immune to concurrent mutation of the source directory before materialization).
                let tensors = loaded_m.named_tensors().into_iter().map(|nt| (nt.name, nt.tensor)).collect();
                self.best_weights =
                    BestWeights::CpuSnapshot { tensors, persist_on_checkpoint: self.run_dir.is_some() };
            }
            return Ok(());
        }

        // No valid on-disk best artifact matched. Recover from the resumed checkpoint itself ONLY
        // when we have explicit proof (`best.epoch == start_epoch && best_step == step_count`) that
        // the checkpoint weights have not been mutated past the recorded peak (e.g. by `run_steps`).
        if self.best.epoch == self.start_epoch as i64 && self.best_step == Some(self.optimizer.step_count()) {
            let best_src = self.ema_model().unwrap_or(&self.model);
            self.best_weights = BestWeights::CpuSnapshot {
                tensors: snapshot_model_cpu(best_src)?,
                persist_on_checkpoint: self.run_dir.is_some(),
            };
        } else {
            // Identical documented fallback for both `run_dir = Some` and `run_dir = None`: do not
            // fail resuming an otherwise valid `last.folo`, and fall back to eval-mode EMA/live on
            // `into_best_model()` if no later epoch improves.
            self.best_weights = BestWeights::None;
        }
        Ok(())
    }

    /// Save inference weights (`folo.kind = "weights"`, `folo.task = "omni"`) from EMA (if enabled
    /// and requested) or the live model.
    pub fn save_weights(&self, path: impl AsRef<Path>, use_ema: bool) -> Result<()> {
        let m = if use_ema { self.ema_model().unwrap_or(&self.model) } else { &self.model };
        save_omni_weights(path, m, &self.meta, None)
    }
}

/// Compute a deterministic 128-bit hex content digest over `bytes`.
pub(super) fn hash_bytes_128(bytes: &[u8]) -> String {
    let mut h1: u64 = 0xcbf2_9ce4_8422_2325;
    let mut h2: u64 = 0x8422_2325_cbf2_9ce4;
    for &b in bytes {
        h1 ^= u64::from(b);
        h1 = h1.wrapping_mul(0x0000_0100_0000_01b3);
        h2 = h2.rotate_left(7) ^ u64::from(b);
        h2 = h2.wrapping_mul(0x9e37_79b9_7f4a_7c15);
    }
    for b in (bytes.len() as u64).to_le_bytes() {
        h1 ^= u64::from(b);
        h1 = h1.wrapping_mul(0x0000_0100_0000_01b3);
        h2 = h2.rotate_left(7) ^ u64::from(b);
        h2 = h2.wrapping_mul(0x9e37_79b9_7f4a_7c15);
    }
    format!("{h1:016x}{h2:016x}")
}

/// Compute a deterministic 128-bit hex content digest over `path` by streaming in 64 KiB chunks.
pub(super) fn hash_file_128(path: &Path) -> Result<String> {
    use std::io::Read;
    let mut f = std::fs::File::open(path)?;
    let mut h1: u64 = 0xcbf2_9ce4_8422_2325;
    let mut h2: u64 = 0x8422_2325_cbf2_9ce4;
    let mut len: u64 = 0;
    let mut buf = [0u8; 64 * 1024];
    loop {
        let n = f.read(&mut buf)?;
        if n == 0 {
            break;
        }
        len = len.wrapping_add(n as u64);
        for &b in &buf[..n] {
            h1 ^= u64::from(b);
            h1 = h1.wrapping_mul(0x0000_0100_0000_01b3);
            h2 = h2.rotate_left(7) ^ u64::from(b);
            h2 = h2.wrapping_mul(0x9e37_79b9_7f4a_7c15);
        }
    }
    for b in len.to_le_bytes() {
        h1 ^= u64::from(b);
        h1 = h1.wrapping_mul(0x0000_0100_0000_01b3);
        h2 = h2.rotate_left(7) ^ u64::from(b);
        h2 = h2.wrapping_mul(0x9e37_79b9_7f4a_7c15);
    }
    Ok(format!("{h1:016x}{h2:016x}"))
}

fn validate_best_candidate(
    path: &Path,
    expected_cfg: &OmniModelConfig,
    expected_hash: Option<&str>,
) -> Option<(FoloOmniModel, String)> {
    if !path.is_file() {
        return None;
    }
    // Read once so digest verification and model deserialization inspect the exact same bytes.
    let bytes = std::fs::read(path).ok()?;
    let actual_hash = hash_bytes_128(&bytes);
    if let Some(want) = expected_hash
        && actual_hash != want
    {
        return None;
    }
    let (model, meta) = load_omni_weights_from_bytes(bytes).ok()?;
    if !meta.model.same_architecture(expected_cfg) {
        return None;
    }
    Some((model, actual_hash))
}

fn same_existing_file(a: &Path, b: &Path) -> bool {
    std::fs::canonicalize(a).ok().zip(std::fs::canonicalize(b).ok()).is_some_and(|(ca, cb)| ca == cb)
}

fn normalize_dir(p: &Path) -> &Path {
    if p.as_os_str().is_empty() { Path::new(".") } else { p }
}

fn same_dir_path(a: &Path, b: &Path) -> bool {
    std::fs::canonicalize(normalize_dir(a))
        .ok()
        .zip(std::fs::canonicalize(normalize_dir(b)).ok())
        .is_some_and(|(ca, cb)| ca == cb)
}

fn same_parent_dir(a: &Path, b: &Path) -> bool {
    a.parent().zip(b.parent()).is_some_and(|(pa, pb)| same_dir_path(pa, pb))
}

fn atomic_copy_file(src: &Path, dst: &Path) -> Result<()> {
    let parent = dst
        .parent()
        .ok_or_else(|| OmniError::Invalid(format!("destination path has no parent: {}", dst.display())))?;
    std::fs::create_dir_all(parent)?;
    let tmp = folo_nn::io::temp_path(parent)?;
    let copy_res = std::fs::copy(src, &tmp).and_then(|_| folo_nn::io::rename_over(&tmp, dst));
    if let Err(err) = copy_res {
        let _ = std::fs::remove_file(&tmp);
        return Err(err.into());
    }
    Ok(())
}

/// True if `cfg`'s active training objective had its loss scale changed by rev-2 high-`t` (`t > 0.5`)
/// causal `FuturePyramid` calibration (`VisionOnly`, `t_zero_prob == 1.0`, and runs with inactive
/// future losses are unaffected).
fn objective_scale_changed_since_rev1(cfg: &OmniTrainConfig) -> bool {
    if cfg.objective.t_zero_prob >= 1.0 {
        return false;
    }
    match cfg.mode {
        OmniTrainMode::VisionOnly | OmniTrainMode::Unknown => false,
        OmniTrainMode::WorldSelfSupervised => cfg.objective.future_feat_weight > 0.0,
        OmniTrainMode::Joint => {
            cfg.objective.future_feat_weight > 0.0 || cfg.objective.future_det_weight > 0.0
        }
    }
}

/// Preserve `best` on resume except when loading a legacy checkpoint whose fitness scale changed:
/// - Rev < 2: `-train_loss.total` (`!best_from_val`) under an objective changed by high-`t` calibration.
/// - Rev < 3: `VisionOnly` validation (`best_from_val`) on `o2o_head = true` models whose eval loss
///   switched from one-to-many to matching one-to-one (`o2o_branch(true)`) assignment.
fn resolve_resumed_best(
    best: BestState,
    best_from_val: bool,
    objective_rev: u32,
    cfg: &OmniTrainConfig,
    model_cfg: &OmniModelConfig,
) -> BestState {
    let rev2_train_reset = !best_from_val && objective_rev < 2 && objective_scale_changed_since_rev1(cfg);
    let rev3_o2o_val_reset =
        best_from_val && objective_rev < 3 && cfg.mode == OmniTrainMode::VisionOnly && model_cfg.o2o_head;
    if rev2_train_reset || rev3_o2o_val_reset { BestState::default() } else { best }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use folo_api::OmniTrainMode;
    use folo_core::Device;
    use folo_core::rng::Rng;
    use folo_data::synthetic::{SyntheticConfig, write_yolo};
    use folo_data::{ImageFormat, Split, open};
    use folo_nn::io::{BestState, CheckpointParts, FileKind, FileMetadata, save_checkpoint_any};
    use folo_test_support::TestDir;
    use folo_world::{OdeSolver, WorldActionConfig};

    use crate::config::{OmniModelConfig, OmniScale};
    use crate::io::OmniWeightsMeta;
    use crate::model::FoloOmniModel;
    use crate::objective::OmniObjectiveConfig;
    use crate::train::{OmniTrainConfig, OmniTrainer};

    use super::{OMNI_OBJECTIVE_REV, resolve_resumed_best};

    #[test]
    fn resolve_resumed_best_scopes_legacy_reset_to_affected_objectives() {
        let saved = BestState { epoch: 5, fitness: Some(-0.42) };
        let val_saved = BestState { epoch: 5, fitness: Some(32.5) };

        let joint = OmniTrainConfig { mode: OmniTrainMode::Joint, ..OmniTrainConfig::default() };
        let vision = OmniTrainConfig { mode: OmniTrainMode::VisionOnly, ..OmniTrainConfig::default() };
        let self_sup_no_ff = OmniTrainConfig {
            mode: OmniTrainMode::WorldSelfSupervised,
            objective: OmniObjectiveConfig { future_feat_weight: 0.0, ..OmniObjectiveConfig::default() },
            ..OmniTrainConfig::default()
        };
        let joint_t0_only = OmniTrainConfig {
            mode: OmniTrainMode::Joint,
            objective: OmniObjectiveConfig { t_zero_prob: 1.0, ..OmniObjectiveConfig::default() },
            ..OmniTrainConfig::default()
        };

        let base_mcfg = OmniModelConfig::default();
        let o2o_mcfg = OmniModelConfig { o2o_head: true, ..OmniModelConfig::default() };

        assert_eq!(resolve_resumed_best(saved, false, 1, &joint, &base_mcfg), BestState::default());
        assert_eq!(resolve_resumed_best(val_saved, true, 1, &joint, &base_mcfg), val_saved);
        assert_eq!(resolve_resumed_best(saved, false, 1, &vision, &base_mcfg), saved);
        assert_eq!(resolve_resumed_best(saved, false, 1, &self_sup_no_ff, &base_mcfg), saved);
        assert_eq!(resolve_resumed_best(saved, false, 1, &joint_t0_only, &base_mcfg), saved);
        assert_eq!(resolve_resumed_best(saved, false, OMNI_OBJECTIVE_REV, &joint, &base_mcfg), saved);
        // Rev 2 -> 3: VisionOnly + o2o_head validation fitness resets cleanly; non-o2o & rev 3 stay.
        assert_eq!(resolve_resumed_best(val_saved, true, 2, &vision, &o2o_mcfg), BestState::default());
        assert_eq!(resolve_resumed_best(val_saved, true, 2, &vision, &base_mcfg), val_saved);
        assert_eq!(resolve_resumed_best(val_saved, true, 3, &vision, &o2o_mcfg), val_saved);
        assert_eq!(resolve_resumed_best(saved, false, 2, &vision, &o2o_mcfg), saved);
    }

    #[test]
    fn legacy_vision_only_resume_without_val_preserves_original_best_on_worse_epoch() {
        let ds_dir = TestDir::new("omni-legacy-vis-ds");
        let run_dir = TestDir::new("omni-legacy-vis-run");
        let synth_cfg = SyntheticConfig { images: 4, imgsz: 32, seed: 801, ..Default::default() };
        write_yolo(&synth_cfg, ds_dir.path(), ImageFormat::Png).unwrap();
        let loaded = open(ds_dir.path()).unwrap();
        let train_ds: Arc<dyn folo_data::Dataset> = Arc::new(loaded.split(Split::Train).clone());

        let mcfg = OmniModelConfig::new(
            OmniScale::TinyTest,
            [32, 32],
            loaded.classes.len(),
            2,
            WorldActionConfig::Discrete { num_actions: 4 },
        )
        .with_class_names(loaded.classes.clone());
        let model = FoloOmniModel::new(mcfg.clone(), &mut Rng::seed(802)).unwrap();

        let cfg = OmniTrainConfig {
            mode: OmniTrainMode::VisionOnly,
            epochs: 2,
            batch_size: 4,
            lr0: 1e-3,
            weight_decay: 0.0,
            warmup_epochs: 0.0,
            use_ema: false,
            val_every: 0,
            seed: 803,
            device: Device::Cpu,
            ..OmniTrainConfig::default()
        };

        // Run epoch 1 to create a valid VisionOnly trainer state, then write a legacy rev-1
        // checkpoint (omitting `folo.omni.objective_rev`) with a very strong saved train-loss best
        // (`fitness = -1e-6`) and sentinel bytes at `weights/best.folo`.
        let mut trainer = OmniTrainer::new_vision(model, train_ds.clone(), None, cfg.clone(), None).unwrap();
        let rep1 = trainer.train_epoch(0, None).unwrap().expect("epoch 1 completed");
        assert!(rep1.train_loss.total > 1e-3, "expected positive det loss, got {}", rep1.train_loss.total);

        let wdir = run_dir.path().join("weights");
        std::fs::create_dir_all(&wdir).unwrap();
        let best_path = wdir.join("best.folo");
        let sentinel = b"LEGACY_BEST_SENTINEL";
        std::fs::write(&best_path, sentinel).unwrap();

        let ckpt_path = wdir.join("last.folo");
        let meta = OmniWeightsMeta::new(mcfg, OdeSolver::Euler, 4, None).unwrap();
        let mut cm = meta.to_custom_metadata(FileKind::Checkpoint, None).unwrap();
        cm.extra.insert("folo.omni.best_from_val".into(), "false".into());
        // Intentionally omit `folo.omni.objective_rev` to simulate a pre-PR rev-1 checkpoint.
        let train_json = serde_json::to_value(&cfg).unwrap();
        let legacy_best = BestState { epoch: 1, fitness: Some(-1e-6) };
        let nn_parts = CheckpointParts {
            model: &trainer.model,
            ema: None,
            optimizer: trainer.optimizer.as_ref(),
            schedule: &trainer.schedule,
            rng: &trainer.rng,
            epoch: 1,
            best: legacy_best,
            train_config: &train_json,
        };
        save_checkpoint_any(&ckpt_path, &FileMetadata::from(cm), &nn_parts).unwrap();
        drop(trainer);

        // Resume in the same run_dir: epoch 2 has worse loss than 1e-6, so it must NOT be marked
        // best and must NOT overwrite `weights/best.folo`!
        let mut resumed =
            OmniTrainer::resume_vision(&ckpt_path, train_ds, None, Some(run_dir.path().to_path_buf()))
                .unwrap();
        let sum = resumed.run(None, None).unwrap();
        assert_eq!(sum.epoch_reports.len(), 1);
        assert!(
            !sum.epoch_reports[0].is_best,
            "worse resumed epoch on legacy VisionOnly checkpoint must not become best"
        );
        assert_eq!(sum.best_epoch, Some(1));
        assert_eq!(
            std::fs::read(&best_path).unwrap().as_slice(),
            sentinel,
            "legacy VisionOnly weights/best.folo must not be overwritten by a worse epoch"
        );
    }
}
