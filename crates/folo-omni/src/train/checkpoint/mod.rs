//! Full resumable `.folo` (`folo.task = "omni"`) checkpoint IO and partial transfer/upgrade
//! loading from standalone `folo-world` or `folo-vision` / `folo-omni` checkpoints.

mod best;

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

pub(crate) use best::hash_file_128;

use super::co_train::AuxVisionResumeState;
use super::config::{OmniTrainConfig, validate_resume_config_compat};
use super::latent::vae_fingerprint;
use super::trainer::{BestWeights, OmniTrainer};
use super::vision_transfer::{commit_staged_tensors, transfer_from_vision_detector};
use crate::config::OmniModelConfig;
use crate::error::{OmniError, Result};
use crate::io::{OMNI_TASK, OmniWeightsMeta, omni_task_kind, save_omni_weights_with_extra};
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
    /// Optional saved checkpoint metrics (`folo.metrics`, e.g. `best_val_psnr` / `best_val_det_loss` / `best_val_map50`).
    pub metrics: Option<serde_json::Value>,
    /// Optional optimizer step count when `resumed.best` was recorded (`folo.omni.best_step`).
    pub best_step: Option<u64>,
    /// Optional 128-bit content digest of the matching `best.folo` weights file (`folo.omni.best_hash`).
    pub best_hash: Option<String>,
    /// Optional 64-bit `WorldVae` config+weights fingerprint (`folo.omni.vae_fingerprint`) for
    /// latent-space checkpoints.
    pub vae_fingerprint: Option<u64>,
    /// Optional `WorldVae` `latent_scale` (`folo.omni.vae_latent_scale`) for latent-space checkpoints.
    pub vae_latent_scale: Option<f32>,
    /// Optional serialized auxiliary vision co-training state (`folo.omni.aux_vision_state`).
    pub(super) aux_vision_state: Option<AuxVisionResumeState>,
}

#[derive(Default)]
struct OmniCheckpointExtra<'a> {
    best_step: Option<u64>,
    best_hash: Option<&'a str>,
    vae_fingerprint: Option<u64>,
    vae_latent_scale: Option<f32>,
    aux_vision_state: Option<AuxVisionResumeState>,
}

/// Write a full resumable `folo.task = "omni"` checkpoint (`folo.kind = "checkpoint"`) atomically.
pub fn save_omni_checkpoint(path: impl AsRef<Path>, parts: &OmniCheckpointParts<'_>) -> Result<()> {
    save_omni_checkpoint_with_extra(path, parts, OmniCheckpointExtra::default())
}

fn save_omni_checkpoint_with_extra(
    path: impl AsRef<Path>,
    parts: &OmniCheckpointParts<'_>,
    extra: OmniCheckpointExtra<'_>,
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
    if let Some(step) = extra.best_step {
        cm.extra.insert("folo.omni.best_step".into(), step.to_string());
    }
    if let Some(hash) = extra.best_hash {
        cm.extra.insert("folo.omni.best_hash".into(), hash.to_string());
    }
    if let Some(fp) = extra.vae_fingerprint {
        cm.extra.insert("folo.omni.vae_fingerprint".into(), fp.to_string());
    }
    if let Some(scale) = extra.vae_latent_scale {
        cm.extra.insert("folo.omni.vae_latent_scale".into(), scale.to_string());
    }
    if let Some(aux_state) = extra.aux_vision_state {
        let json = serde_json::to_string(&aux_state)
            .map_err(|e| OmniError::Invalid(format!("serialising folo.omni.aux_vision_state: {e}")))?;
        cm.extra.insert("folo.omni.aux_vision_state".into(), json);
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

/// Inspect [`OmniWeightsMeta`], embedded [`OmniTrainConfig`], and optional latent `WorldVae`
/// fingerprint/scale metadata without allocating model or optimizer tensors.
pub(super) fn inspect_omni_checkpoint_vae_meta(
    path: impl AsRef<Path>,
) -> Result<(OmniWeightsMeta, OmniTrainConfig, Option<u64>, Option<f32>)> {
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
    let vae_fp = parse_opt_u64(&cm.extra, "folo.omni.vae_fingerprint")?;
    let vae_scale = parse_opt_finite_f32(&cm.extra, "folo.omni.vae_latent_scale")?;
    Ok((meta, train_cfg, vae_fp, vae_scale))
}

fn parse_opt_u64(extra: &std::collections::BTreeMap<String, String>, key: &str) -> Result<Option<u64>> {
    extra
        .get(key)
        .map(|raw| {
            raw.parse::<u64>()
                .map_err(|_| OmniError::Invalid(format!("invalid {key} metadata value {raw:?}")))
        })
        .transpose()
}

fn parse_opt_finite_f32(
    extra: &std::collections::BTreeMap<String, String>,
    key: &str,
) -> Result<Option<f32>> {
    extra
        .get(key)
        .map(|raw| {
            let v = raw
                .parse::<f32>()
                .map_err(|_| OmniError::Invalid(format!("invalid {key} metadata value {raw:?}")))?;
            if !v.is_finite() {
                return Err(OmniError::Invalid(format!("non-finite {key} metadata value {raw:?}")));
            }
            Ok(v)
        })
        .transpose()
}

/// Inspect both [`OmniWeightsMeta`] and the embedded [`OmniTrainConfig`] from a saved omni checkpoint
/// without allocating model or optimizer tensors.
pub fn inspect_omni_checkpoint(path: impl AsRef<Path>) -> Result<(OmniWeightsMeta, OmniTrainConfig)> {
    let (meta, train_cfg, _, _) = inspect_omni_checkpoint_vae_meta(path)?;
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
    let best_step = parse_opt_u64(&cm.extra, "folo.omni.best_step")?;
    let best_hash = cm.extra.get("folo.omni.best_hash").cloned();
    let vae_fingerprint = parse_opt_u64(&cm.extra, "folo.omni.vae_fingerprint")?;
    let vae_latent_scale = parse_opt_finite_f32(&cm.extra, "folo.omni.vae_latent_scale")?;
    let aux_vision_state = cm
        .extra
        .get("folo.omni.aux_vision_state")
        .map(|raw| {
            serde_json::from_str::<AuxVisionResumeState>(raw).map_err(|e| {
                OmniError::Invalid(format!("invalid folo.omni.aux_vision_state metadata value: {e}"))
            })
        })
        .transpose()?;
    let metrics = cm.metrics.clone();
    let resumed = file.resume(model, optimizer, ema)?;
    Ok(OmniResumed {
        meta,
        resumed,
        scaler,
        best_from_val,
        objective_rev,
        metrics,
        best_step,
        best_hash,
        vae_fingerprint,
        vae_latent_scale,
        aux_vision_state,
    })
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
        if ckpt_meta.model.latent_space {
            return Err(OmniError::Invalid(
                "checkpoint is a latent-space omni model; use OmniTrainer::resume_latent with a WorldVae"
                    .into(),
            ));
        }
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
        if ckpt_meta.model.latent_space {
            return Err(OmniError::Invalid(
                "checkpoint is a latent-space omni model; use OmniTrainer::resume_latent with a WorldVae"
                    .into(),
            ));
        }
        let model = FoloOmniModel::new(ckpt_meta.model.clone(), &mut Rng::seed(0))?;
        let mut trainer = Self::new_vision(model, train_ds, val_ds, cfg, run_dir)?;
        trainer.restore_from_checkpoint(&checkpoint_path, None)?;
        Ok(trainer)
    }

    pub(super) fn restore_from_checkpoint(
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

        if let Some(ref vae) = self.vae {
            let Some(saved_fp) = resumed.vae_fingerprint else {
                return Err(OmniError::Invalid(
                    "cannot resume_latent: checkpoint is missing folo.omni.vae_fingerprint metadata".into(),
                ));
            };
            if let Some(saved_scale) = resumed.vae_latent_scale
                && vae.config().latent_scale.to_bits() != saved_scale.to_bits()
            {
                return Err(OmniError::Invalid(format!(
                    "cannot resume_latent: WorldVae latent_scale {} does not match checkpoint latent_scale {saved_scale}",
                    vae.config().latent_scale
                )));
            }
            let cur_fp = vae_fingerprint(vae)?;
            if cur_fp != saved_fp {
                return Err(OmniError::Invalid(
                    "cannot resume_latent: WorldVae config (including latent_scale) or weights do not match checkpoint"
                        .into(),
                ));
            }
        } else if resumed.vae_fingerprint.is_some() || resumed.vae_latent_scale.is_some() {
            return Err(OmniError::Invalid(
                "checkpoint was trained in latent space with a WorldVae; use OmniTrainer::resume_latent"
                    .into(),
            ));
        }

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
        self.pending_aux_resume = resumed.aux_vision_state;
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
        self.best_val_map50 = None;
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
                self.best_val_map50 = metrics
                    .get("best_val_map50")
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
        let metrics = (self.best_val_psnr.is_some()
            || self.best_val_det_loss.is_some()
            || self.best_val_map50.is_some())
        .then(|| {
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
            if let Some(m50) = self.best_val_map50
                && m50.is_finite()
            {
                m.insert("best_val_map50".into(), serde_json::json!(f64::from(m50)));
            }
            serde_json::Value::Object(m)
        });
        let (vae_fingerprint, vae_latent_scale) = match self.vae.as_ref() {
            Some(vae) => (Some(vae_fingerprint(vae)?), Some(vae.config().latent_scale)),
            None => (None, None),
        };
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
        save_omni_checkpoint_with_extra(
            path,
            &parts,
            OmniCheckpointExtra {
                best_step: self.best_step,
                best_hash: self.best_hash.as_deref(),
                vae_fingerprint,
                vae_latent_scale,
                aux_vision_state: self.aux_vision_resume_state(),
            },
        )
    }

    /// Build the extra `.folo` metadata keys (`folo.omni.vae_fingerprint` and
    /// `folo.omni.vae_latent_scale`) for latent-space weight files so downstream tools (such as
    /// `folo omni rl-train --vae`) can verify `WorldVae` compatibility on `weights/best.folo` as
    /// well as on resumable checkpoints.
    pub(super) fn latent_vae_extra_meta(&self) -> Result<Vec<(&'static str, String)>> {
        match self.vae.as_ref() {
            Some(vae) => Ok(vec![
                ("folo.omni.vae_fingerprint", vae_fingerprint(vae)?.to_string()),
                ("folo.omni.vae_latent_scale", format!("{:.9}", vae.config().latent_scale)),
            ]),
            None => Ok(Vec::new()),
        }
    }

    /// Save inference weights (`folo.kind = "weights"`, `folo.task = "omni"`) from EMA (if enabled
    /// and requested) or the live model.
    pub fn save_weights(&self, path: impl AsRef<Path>, use_ema: bool) -> Result<()> {
        let m = if use_ema { self.ema_model().unwrap_or(&self.model) } else { &self.model };
        let extra = self.latent_vae_extra_meta()?;
        save_omni_weights_with_extra(path, m, &self.meta, None, &extra)
    }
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
