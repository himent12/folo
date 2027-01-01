//! `.folo` (`TaskKind::World`) weights, F16 export, and full training checkpoint IO.
//!
//! Byte-based loading ([`load_world_weights_from_bytes`]) and writing ([`write_world_weights_to_bytes`])
//! are 100% `wasm32-unknown-unknown`-compatible; filesystem helpers are gated behind
//! `#[cfg(not(target_arch = "wasm32"))]`.

use folo_core::rng::Rng;
use folo_data::world::ActionSpace;
use folo_nn::Module;
use folo_nn::io::{CustomMetadata, FileKind, FileMetadata, FoloFile, TaskKind, write_weights_any};
use serde::{Deserialize, Serialize};

use crate::config::WorldModelConfig;
use crate::error::{Result, WorldError, check_pos_usize};
use crate::model::{FlowWorldModel, WorldModel};
use crate::sampler::OdeSolver;

/// Canonical `folo.config.family` string for FOLO world models.
pub const WORLD_FAMILY: &str = "folo-world";

/// Legacy `folo.config.spec` schema revision supported for loading and resuming pre-v2 `.folo` world files
/// (single-action `ActionEncoder`, GAP-only `RewardDoneHead`, `[32, 64, 128, 256]` Nano widths).
pub const WORLD_FORMAT_SPEC_V1: u32 = 1;

/// Legacy `folo.config.spec` schema revision supported for loading and resuming v2 `.folo` world files
/// (`context_len`-step action-history `ActionEncoder`, bottleneck GAP+GMP `RewardDoneHead`,
/// `[64, 96, 128, 192]` Nano widths).
pub const WORLD_FORMAT_SPEC_V2: u32 = 2;

/// Current `folo.config.spec` schema revision for [`FlowWorldModel`] `.folo` files
/// (`context_len`-step action-history `ActionEncoder`, multi-scale bottleneck + full-res decoder
/// GAP+GMP `RewardDoneHead`, `[64, 96, 128, 192]` Nano widths).
pub const WORLD_FORMAT_SPEC: u32 = 3;

/// Metadata stored inside `folo.config` of a `folo.task = "world"` `.folo` file.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct WorldWeightsMeta {
    /// Always [`WORLD_FAMILY`] (`"folo-world"`).
    pub family: String,
    /// Schema revision ([`WORLD_FORMAT_SPEC`] = `3` for new files; `1` and `2` supported for legacy files).
    pub spec: u32,
    /// Complete [`FlowWorldModel`] architecture configuration.
    pub model: WorldModelConfig,
    /// Default ODE solver used for inference & evaluation.
    #[serde(default)]
    pub default_solver: OdeSolver,
    /// Default ODE denoising steps per frame.
    #[serde(default = "default_denoise_steps")]
    pub default_denoise_steps: usize,
    /// Optional human-readable action space (names / continuous bounds).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub action_space: Option<ActionSpace>,
}

fn default_denoise_steps() -> usize {
    4
}

impl WorldWeightsMeta {
    /// Construct validated weights metadata for `model` using the current [`WORLD_FORMAT_SPEC`].
    pub fn new(
        model: WorldModelConfig,
        default_solver: OdeSolver,
        default_denoise_steps: usize,
        action_space: Option<ActionSpace>,
    ) -> Result<Self> {
        Self::new_with_spec(model, WORLD_FORMAT_SPEC, default_solver, default_denoise_steps, action_space)
    }

    /// Construct validated weights metadata for `model` at an explicit format `spec` (`1`, `2`, or `3`).
    pub fn new_with_spec(
        model: WorldModelConfig,
        spec: u32,
        default_solver: OdeSolver,
        default_denoise_steps: usize,
        action_space: Option<ActionSpace>,
    ) -> Result<Self> {
        let meta = Self {
            family: WORLD_FAMILY.to_string(),
            spec,
            model,
            default_solver,
            default_denoise_steps,
            action_space,
        };
        meta.validate()?;
        Ok(meta)
    }

    /// Validate family, spec version, model config, and default sampling settings.
    pub fn validate(&self) -> Result<()> {
        invalid_if!(
            self.family != WORLD_FAMILY,
            "unsupported world model family `{}` (expected `{WORLD_FAMILY}`)",
            self.family
        );
        invalid_if!(
            !matches!(self.spec, WORLD_FORMAT_SPEC_V1 | WORLD_FORMAT_SPEC_V2 | WORLD_FORMAT_SPEC),
            "unsupported world format spec {} (this build supports spec {WORLD_FORMAT_SPEC_V1}, {WORLD_FORMAT_SPEC_V2}, and {WORLD_FORMAT_SPEC})",
            self.spec
        );
        check_pos_usize(self.default_denoise_steps, "default_denoise_steps")?;
        self.model.validate()?;
        if let Some(ref space) = self.action_space {
            space.validate()?;
            let space_cfg = crate::config::WorldActionConfig::from_action_space(space)?;
            invalid_if!(
                space_cfg != self.model.action,
                "WorldWeightsMeta action_space ({space_cfg:?}) does not match model.action ({:?})",
                self.model.action
            );
        }
        Ok(())
    }

    /// Build a validated `folo-nn` [`CustomMetadata`] header for `kind`.
    pub fn to_custom_metadata(
        &self,
        kind: FileKind,
        metrics: Option<serde_json::Value>,
    ) -> Result<CustomMetadata> {
        self.validate()?;
        build_custom_metadata(TaskKind::World, kind, self.model.scale.as_str(), self, metrics)
    }
}

macro_rules! impl_simple_folo_meta {
    (
        $meta:ty,
        $model:ty,
        $cfg:ty,
        $field:ident,
        $family:ident,
        $spec:ident,
        $task_kind:ident,
        $label:literal
    ) => {
        impl $meta {
            /// Construct validated metadata.
            pub fn new($field: $cfg) -> crate::error::Result<Self> {
                let meta = Self { family: $family.to_string(), spec: $spec, $field };
                meta.validate()?;
                Ok(meta)
            }

            /// Construct validated metadata directly from a live model instance.
            pub fn from_model(model: &$model) -> crate::error::Result<Self> {
                Self::new(model.config().clone())
            }

            /// Validate family, spec version, and model configuration.
            pub fn validate(&self) -> crate::error::Result<()> {
                crate::io::validate_family_and_spec(&self.family, $family, self.spec, $spec, $label)?;
                self.$field.validate()
            }

            /// Build a validated `folo-nn` [`folo_nn::io::CustomMetadata`] header for `kind`.
            pub fn to_custom_metadata(
                &self,
                kind: folo_nn::io::FileKind,
                metrics: Option<serde_json::Value>,
            ) -> crate::error::Result<folo_nn::io::CustomMetadata> {
                self.validate()?;
                crate::io::build_custom_metadata($task_kind(), kind, self.$field.arch_name(), self, metrics)
            }
        }
    };
}
pub(crate) use impl_simple_folo_meta;

pub(crate) fn validate_family_and_spec(
    family: &str,
    expected_family: &str,
    spec: u32,
    expected_spec: u32,
    label: &str,
) -> Result<()> {
    invalid_if!(
        family != expected_family,
        "unsupported {label} family `{family}` (expected `{expected_family}`)"
    );
    invalid_if!(spec != expected_spec, "unsupported {label} format spec {spec} (expected {expected_spec})");
    Ok(())
}

pub(crate) fn build_custom_metadata<T: Serialize>(
    task: TaskKind,
    kind: FileKind,
    arch: impl Into<String>,
    cfg: &T,
    metrics: Option<serde_json::Value>,
) -> Result<CustomMetadata> {
    let mut cm = CustomMetadata::new(task, kind, arch, cfg)?;
    cm.metrics = metrics;
    Ok(cm)
}

pub(crate) fn write_module_to_bytes(fm: &FileMetadata, module: &dyn Module) -> Result<Vec<u8>> {
    let mut buf = Vec::new();
    write_weights_any(&mut buf, fm, module)?;
    Ok(buf)
}

/// Build a module from validated checkpoint metadata and restore its weights.
pub(crate) fn load_folo_module<M: Module, Meta>(
    file: &FoloFile,
    parse: impl FnOnce(&FoloFile) -> Result<Meta>,
    validate_and_build: impl FnOnce(&FoloFile, &Meta) -> Result<M>,
) -> Result<(M, Meta)> {
    let meta = parse(file)?;
    let model = validate_and_build(file, &meta)?;
    file.load_for_inference(&model)?;
    model.eval();
    Ok((model, meta))
}

pub(crate) fn parse_folo_meta<'a, M: serde::de::DeserializeOwned>(
    file: &'a FoloFile,
    expected_task: TaskKind,
    task_label: &str,
    validate: impl FnOnce(&M) -> Result<()>,
) -> Result<(&'a CustomMetadata, M)> {
    invalid_if!(file.task() != expected_task, "expected folo.task = `{task_label}`, found `{}`", file.task());
    let cm = file
        .as_custom_metadata()
        .ok_or_else(|| WorldError::Invalid(format!("{task_label} .folo file is missing CustomMetadata")))?;
    let meta: M = cm.parse_config()?;
    validate(&meta)?;
    Ok((cm, meta))
}

pub(crate) fn check_required_folo_tensor(
    file: &FoloFile,
    use_ema: bool,
    name: &str,
    want: &[usize],
    label: &str,
    ctx: &dyn std::fmt::Debug,
) -> Result<()> {
    let key = if use_ema { format!("ema.{name}") } else { name.to_string() };
    let info = file.info(&key).ok_or_else(|| {
        WorldError::Invalid(format!("{label} .folo file is missing required tensor `{key}`"))
    })?;
    invalid_if!(
        info.shape != want,
        "{label} tensor `{key}` has shape {:?}, expected {want:?} for {ctx:?}",
        info.shape
    );
    Ok(())
}

fn check_meta_matches_model(model: &FlowWorldModel, meta: &WorldWeightsMeta) -> Result<()> {
    meta.validate()?;
    invalid_if!(
        meta.spec != model.format_spec(),
        "WorldWeightsMeta format spec {} does not match model format spec {}",
        meta.spec,
        model.format_spec()
    );
    invalid_if!(
        !meta.model.same_architecture(model.config()),
        "WorldWeightsMeta model config {:?} does not match actual model config {:?}",
        meta.model,
        model.config()
    );
    Ok(())
}

fn checked_weights_metadata(
    model: &FlowWorldModel,
    meta: &WorldWeightsMeta,
    metrics: Option<serde_json::Value>,
) -> Result<FileMetadata> {
    check_meta_matches_model(model, meta)?;
    Ok(FileMetadata::from(meta.to_custom_metadata(FileKind::Weights, metrics)?))
}

/// Serialise `model` and `meta` into an in-memory `.folo` (`TaskKind::World`) byte buffer (`wasm32`-safe).
pub fn write_world_weights_to_bytes(
    model: &FlowWorldModel,
    meta: &WorldWeightsMeta,
    metrics: Option<serde_json::Value>,
) -> Result<Vec<u8>> {
    write_module_to_bytes(&checked_weights_metadata(model, meta, metrics)?, model)
}

/// Parse an in-memory `.folo` (`TaskKind::World`) weights or checkpoint buffer into an eval-mode
/// [`FlowWorldModel`] (`wasm32`-safe).
///
/// Automatically loads EMA weights when present in a checkpoint file, matching `docs/FORMAT.md` rules.
pub fn load_world_weights_from_bytes(bytes: Vec<u8>) -> Result<(FlowWorldModel, WorldWeightsMeta)> {
    load_world_weights_from_file(&FoloFile::from_bytes(bytes)?)
}

fn parse_world_meta(file: &FoloFile) -> Result<(&CustomMetadata, WorldWeightsMeta)> {
    parse_folo_meta(file, TaskKind::World, "world", WorldWeightsMeta::validate)
}

/// As [`load_world_weights_from_bytes`], from a file that is already open. So a caller can compare its checksum
/// first and load the same bytes.
pub fn load_world_weights_from_file(file: &FoloFile) -> Result<(FlowWorldModel, WorldWeightsMeta)> {
    load_folo_module(
        file,
        |f| Ok(parse_world_meta(f)?.1),
        |f, meta| {
            let c0 = meta.model.scale.spec_for_format(meta.spec).channels[0];
            for (name, want_shape) in [
                ("in_conv.weight", [c0, meta.model.in_channels(), 3, 3]),
                ("out_conv.weight", [meta.model.latent_channels, c0, 3, 3]),
            ] {
                let ema_name = format!("ema.{name}");
                if let Some(info) = f.info(&ema_name).or_else(|| f.info(name))
                    && info.shape.as_slice() != want_shape
                {
                    return Err(WorldError::Invalid(format!(
                        "world tensor `{name}` has shape {:?}, expected {want_shape:?} for {:?}",
                        info.shape, meta.model
                    )));
                }
            }
            FlowWorldModel::new_for_spec(meta.model.clone(), meta.spec, &mut Rng::seed(0))
        },
    )
}

#[cfg(not(target_arch = "wasm32"))]
mod native {
    use std::path::Path;

    use folo_core::rng::Rng;
    use folo_nn::amp::GradScaler;
    use folo_nn::io::{
        BestState, CheckpointParts, FileKind, FileMetadata, FloatDType, FoloFile, Resumed, RngState,
        check_checkpoint, export_module_any, save_checkpoint_any, save_weights_any,
    };
    use folo_nn::optim::Optimizer;
    use folo_nn::{EmaState, LrSchedule};

    use super::{
        WorldWeightsMeta, check_meta_matches_model, checked_weights_metadata, load_world_weights_from_file,
        parse_world_meta,
    };
    use crate::error::{Result, WorldError};
    use crate::model::FlowWorldModel;

    /// Save inference weights (`folo.kind = "weights"`, `folo.task = "world"`) atomically to `path`.
    pub fn save_world_weights(
        path: impl AsRef<Path>,
        model: &FlowWorldModel,
        meta: &WorldWeightsMeta,
        metrics: Option<serde_json::Value>,
    ) -> Result<()> {
        save_weights_any(path, &checked_weights_metadata(model, meta, metrics)?, model)?;
        Ok(())
    }

    /// Open a `.folo` (`TaskKind::World`) weights or checkpoint file from disk into an eval-mode
    /// [`FlowWorldModel`].
    pub fn load_world_weights(path: impl AsRef<Path>) -> Result<(FlowWorldModel, WorldWeightsMeta)> {
        load_world_weights_from_file(&FoloFile::open(path)?)
    }

    /// Export unfused `F16` inference weights (`folo.dtype = "F16"`, `folo.task = "world"`) atomically to `path`.
    ///
    /// [`FlowWorldModel`] uses `GroupNorm` (no `BatchNorm`), so `fuse` is `false` and `folo.fused` stays unset.
    pub fn export_world_f16(
        path: impl AsRef<Path>,
        model: &FlowWorldModel,
        meta: &WorldWeightsMeta,
        metrics: Option<serde_json::Value>,
    ) -> Result<()> {
        export_module_any(
            path,
            &checked_weights_metadata(model, meta, metrics)?,
            model,
            FloatDType::F16,
            false,
        )?;
        Ok(())
    }

    /// Everything needed to write a resumable world-model training checkpoint.
    pub struct WorldCheckpointParts<'a> {
        /// Live training model.
        pub model: &'a FlowWorldModel,
        /// Model metadata stored in `folo.config`.
        pub meta: &'a WorldWeightsMeta,
        /// Optional EMA shadow model.
        pub ema: Option<&'a dyn EmaState>,
        /// Active optimizer.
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
        /// Whether `best.fitness` came from validation PSNR (`true`) rather than negative train loss (`false`).
        pub best_from_val: bool,
        /// Serialised training config (`folo.train`).
        pub train_config: &'a serde_json::Value,
        /// Optional latest metrics (`folo.metrics`).
        pub metrics: Option<serde_json::Value>,
    }

    /// Write a full resumable world-model checkpoint (`folo.kind = "checkpoint"`, `folo.task = "world"`).
    pub fn save_world_checkpoint(path: impl AsRef<Path>, parts: &WorldCheckpointParts<'_>) -> Result<()> {
        check_meta_matches_model(parts.model, parts.meta)?;
        let mut cm = parts.meta.to_custom_metadata(FileKind::Checkpoint, parts.metrics.clone())?;
        if let Some(scaler) = parts.scaler {
            cm.extra.insert("folo.amp".into(), scaler.to_json());
        }
        cm.extra.insert(
            "folo.world.best_from_val".into(),
            if parts.best_from_val { "true" } else { "false" }.into(),
        );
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

    /// Restored training state returned by [`resume_world_checkpoint`].
    pub struct WorldResumed {
        /// Parsed [`WorldWeightsMeta`] from `folo.config`.
        pub meta: WorldWeightsMeta,
        /// Core resumed state (schedule, RNG streams, epoch, best, train config, load report).
        pub resumed: Resumed,
        /// Optional restored [`GradScaler`] if `folo.amp` was present in the checkpoint.
        pub scaler: Option<GradScaler>,
        /// Saved provenance of `resumed.best.fitness` (`Some(true)` = validation PSNR, `Some(false)` = train loss).
        pub best_from_val: Option<bool>,
    }

    /// Open a world checkpoint and restore `model`, `optimizer`, optional `ema`, `schedule`, `rng`, and
    /// optional `GradScaler` in place for bit-exact continuation. A file that does not match its checksum is refused.
    pub fn resume_world_checkpoint(
        path: impl AsRef<Path>,
        model: &FlowWorldModel,
        optimizer: &mut dyn Optimizer,
        ema: Option<&mut dyn EmaState>,
    ) -> Result<WorldResumed> {
        let path = path.as_ref();
        let file = FoloFile::open(path)?;
        let (cm, meta) = parse_world_meta(&file)?;
        check_checkpoint(&file, path, &folo_api::json::path(path))?;
        check_meta_matches_model(model, &meta)?;
        let scaler = cm.extra.get("folo.amp").map(|s| GradScaler::from_json(s)).transpose()?;
        let best_from_val = match cm.extra.get("folo.world.best_from_val").map(String::as_str) {
            Some("true") => Some(true),
            Some("false") => Some(false),
            Some(other) => {
                return Err(WorldError::Invalid(format!(
                    "invalid folo.world.best_from_val metadata value {other:?}"
                )));
            }
            None => None,
        };
        let resumed = file.resume(model, optimizer, ema)?;
        Ok(WorldResumed { meta, resumed, scaler, best_from_val })
    }

    /// Inspect only the [`WorldWeightsMeta`] of a world `.folo` file without building or loading weights.
    pub fn inspect_world_meta(path: impl AsRef<Path>) -> Result<WorldWeightsMeta> {
        let file = FoloFile::open(path)?;
        Ok(parse_world_meta(&file)?.1)
    }

    /// Helper to reconstruct an empty [`FlowWorldModel`] matching a checkpoint on disk before calling
    /// [`resume_world_checkpoint`].
    pub fn new_model_from_checkpoint_meta(
        path: impl AsRef<Path>,
    ) -> Result<(FlowWorldModel, WorldWeightsMeta)> {
        let meta = inspect_world_meta(path)?;
        let model = FlowWorldModel::new_for_spec(meta.model.clone(), meta.spec, &mut Rng::seed(0))?;
        Ok((model, meta))
    }
}

#[cfg(not(target_arch = "wasm32"))]
pub use native::{
    WorldCheckpointParts, WorldResumed, export_world_f16, inspect_world_meta, load_world_weights,
    new_model_from_checkpoint_meta, resume_world_checkpoint, save_world_checkpoint, save_world_weights,
};
