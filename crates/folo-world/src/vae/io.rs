//! `.folo` (`folo.task = "world-vae"`) persistence for [`super::WorldVae`].
//!
//! Byte-based loading ([`load_world_vae_from_bytes`]) and writing ([`write_world_vae_to_bytes`]) are
//! 100% `wasm32-unknown-unknown`-compatible; filesystem helpers are gated behind
//! `#[cfg(not(target_arch = "wasm32"))]`.

use folo_core::rng::Rng;
use folo_nn::Module;
use folo_nn::io::{CustomMetadata, FileKind, FileMetadata, FoloFile, TaskKind, write_weights_any};
use serde::{Deserialize, Serialize};

use super::config::WorldVaeConfig;
use super::model::WorldVae;
use crate::error::{Result, WorldError};

/// Canonical `folo.task` string for FOLO world VAE `.folo` files.
pub const WORLD_VAE_TASK: &str = "world-vae";

/// Canonical `folo.config.family` string for FOLO world VAEs.
pub const WORLD_VAE_FAMILY: &str = "folo-world-vae";

/// Current `folo.config.spec` schema revision for [`WorldVae`] `.folo` files.
pub const WORLD_VAE_FORMAT_SPEC: u32 = 1;

/// Canonical [`TaskKind`] for `folo.task = "world-vae"`.
pub fn world_vae_task_kind() -> TaskKind {
    TaskKind::Other(WORLD_VAE_TASK.to_string())
}

/// Metadata stored inside `folo.config` of a `folo.task = "world-vae"` `.folo` file.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct WorldVaeMeta {
    /// Always [`WORLD_VAE_FAMILY`] (`"folo-world-vae"`).
    pub family: String,
    /// Schema revision (always [`WORLD_VAE_FORMAT_SPEC`] = `1`).
    pub spec: u32,
    /// Complete [`WorldVae`] architecture & latent-scale configuration.
    pub vae: WorldVaeConfig,
}

impl WorldVaeMeta {
    /// Construct validated metadata for `vae`.
    pub fn new(vae: WorldVaeConfig) -> Result<Self> {
        let meta = Self { family: WORLD_VAE_FAMILY.to_string(), spec: WORLD_VAE_FORMAT_SPEC, vae };
        meta.validate()?;
        Ok(meta)
    }

    /// Construct validated metadata directly from a live [`WorldVae`] instance (preserving its current
    /// runtime `latent_scale`).
    pub fn from_model(model: &WorldVae) -> Result<Self> {
        Self::new(model.config().clone())
    }

    /// Validate family, spec version, and VAE configuration.
    pub fn validate(&self) -> Result<()> {
        if self.family != WORLD_VAE_FAMILY {
            return Err(WorldError::Invalid(format!(
                "unsupported world VAE family `{}` (expected `{WORLD_VAE_FAMILY}`)",
                self.family
            )));
        }
        if self.spec != WORLD_VAE_FORMAT_SPEC {
            return Err(WorldError::Invalid(format!(
                "unsupported world VAE format spec {} (expected {WORLD_VAE_FORMAT_SPEC})",
                self.spec
            )));
        }
        self.vae.validate()?;
        Ok(())
    }

    /// Build a validated `folo-nn` [`CustomMetadata`] header for `kind`.
    pub fn to_custom_metadata(
        &self,
        kind: FileKind,
        metrics: Option<serde_json::Value>,
    ) -> Result<CustomMetadata> {
        self.validate()?;
        let mut cm = CustomMetadata::new(world_vae_task_kind(), kind, self.vae.arch_name(), self)?;
        cm.metrics = metrics;
        Ok(cm)
    }
}

fn check_meta_matches_vae(model: &WorldVae, meta: &WorldVaeMeta) -> Result<()> {
    meta.validate()?;
    if !meta.vae.same_architecture(model.config())
        || meta.vae.latent_scale.to_bits() != model.config().latent_scale.to_bits()
    {
        return Err(WorldError::Invalid(format!(
            "WorldVaeMeta config {:?} does not match actual WorldVae config {:?} (check latent_scale as well as architecture)",
            meta.vae,
            model.config()
        )));
    }
    Ok(())
}

fn validate_vae_header_shapes(file: &FoloFile, cfg: &WorldVaeConfig) -> Result<()> {
    let stages = cfg.stage_channels();
    let last_ch = *stages
        .last()
        .ok_or_else(|| WorldError::Invalid("WorldVaeConfig produced empty stage schedule".into()))?;
    let expected: [(&str, [usize; 4]); 4] = [
        ("enc.stem.weight", [cfg.base_channels, 3, 3, 3]),
        ("enc.out.weight", [2 * cfg.latent_channels, last_ch, 3, 3]),
        ("dec.stem.weight", [last_ch, cfg.latent_channels, 3, 3]),
        ("dec.out.weight", [3, cfg.base_channels, 3, 3]),
    ];
    for (name, want_shape) in expected {
        let ema_name = format!("ema.{name}");
        let info = file.info(&ema_name).or_else(|| file.info(name)).ok_or_else(|| {
            WorldError::Invalid(format!("world-vae .folo file is missing required tensor `{name}`"))
        })?;
        if info.shape.as_slice() != want_shape {
            return Err(WorldError::Invalid(format!(
                "world-vae tensor `{name}` has shape {:?}, expected {want_shape:?} for {:?}",
                info.shape, cfg
            )));
        }
    }
    Ok(())
}

/// Serialise `model` and `meta` into an in-memory `.folo` (`folo.task = "world-vae"`) buffer (`wasm32`-safe).
pub fn write_world_vae_to_bytes(
    model: &WorldVae,
    meta: &WorldVaeMeta,
    metrics: Option<serde_json::Value>,
) -> Result<Vec<u8>> {
    check_meta_matches_vae(model, meta)?;
    let cm = meta.to_custom_metadata(FileKind::Weights, metrics)?;
    let fm = FileMetadata::from(cm);
    let mut buf = Vec::new();
    write_weights_any(&mut buf, &fm, model)?;
    Ok(buf)
}

/// Parse an in-memory `.folo` (`folo.task = "world-vae"`) buffer into an eval-mode [`WorldVae`]
/// (`wasm32`-safe).
pub fn load_world_vae_from_bytes(bytes: Vec<u8>) -> Result<(WorldVae, WorldVaeMeta)> {
    let file = FoloFile::from_bytes(bytes)?;
    load_vae_from_opened_file(&file)
}

fn load_vae_from_opened_file(file: &FoloFile) -> Result<(WorldVae, WorldVaeMeta)> {
    if file.task() != world_vae_task_kind() {
        return Err(WorldError::Invalid(format!(
            "expected folo.task = `{WORLD_VAE_TASK}`, found `{}`",
            file.task()
        )));
    }
    let cm = file
        .as_custom_metadata()
        .ok_or_else(|| WorldError::Invalid("world-vae .folo file is missing CustomMetadata".into()))?;
    let meta: WorldVaeMeta = cm.parse_config()?;
    meta.validate()?;
    validate_vae_header_shapes(file, &meta.vae)?;

    let model = WorldVae::new(meta.vae.clone(), &mut Rng::seed(0))?;
    file.load_for_inference(&model)?;
    model.eval();
    Ok((model, meta))
}

#[cfg(not(target_arch = "wasm32"))]
mod native {
    use std::path::Path;

    use folo_nn::io::{FileKind, FileMetadata, FloatDType, FoloFile, export_module_any, save_weights_any};

    use super::{
        WORLD_VAE_TASK, WorldVaeMeta, check_meta_matches_vae, load_vae_from_opened_file, world_vae_task_kind,
    };
    use crate::error::{Result, WorldError};
    use crate::vae::WorldVae;

    /// Save [`WorldVae`] inference weights (`folo.kind = "weights"`, `folo.task = "world-vae"`) atomically
    /// to `path`.
    pub fn save_world_vae(
        path: impl AsRef<Path>,
        model: &WorldVae,
        meta: &WorldVaeMeta,
        metrics: Option<serde_json::Value>,
    ) -> Result<()> {
        check_meta_matches_vae(model, meta)?;
        let cm = meta.to_custom_metadata(FileKind::Weights, metrics)?;
        save_weights_any(path, &FileMetadata::from(cm), model)?;
        Ok(())
    }

    /// Open a `.folo` (`folo.task = "world-vae"`) weights file from disk into an eval-mode [`WorldVae`].
    pub fn load_world_vae(path: impl AsRef<Path>) -> Result<(WorldVae, WorldVaeMeta)> {
        let file = FoloFile::open(path)?;
        load_vae_from_opened_file(&file)
    }

    /// Export unfused `F16` [`WorldVae`] inference weights (`folo.dtype = "F16"`, `folo.task = "world-vae"`)
    /// atomically to `path`.
    pub fn export_world_vae_f16(
        path: impl AsRef<Path>,
        model: &WorldVae,
        meta: &WorldVaeMeta,
        metrics: Option<serde_json::Value>,
    ) -> Result<()> {
        check_meta_matches_vae(model, meta)?;
        let cm = meta.to_custom_metadata(FileKind::Weights, metrics)?;
        export_module_any(path, &FileMetadata::from(cm), model, FloatDType::F16, false)?;
        Ok(())
    }

    /// Inspect only the [`WorldVaeMeta`] of a `world-vae` `.folo` file without allocating weights.
    pub fn inspect_world_vae_meta(path: impl AsRef<Path>) -> Result<WorldVaeMeta> {
        let file = FoloFile::open(path)?;
        if file.task() != world_vae_task_kind() {
            return Err(WorldError::Invalid(format!(
                "expected folo.task = `{WORLD_VAE_TASK}`, found `{}`",
                file.task()
            )));
        }
        let cm = file
            .as_custom_metadata()
            .ok_or_else(|| WorldError::Invalid("world-vae .folo file is missing CustomMetadata".into()))?;
        let meta: WorldVaeMeta = cm.parse_config()?;
        meta.validate()?;
        Ok(meta)
    }
}

#[cfg(not(target_arch = "wasm32"))]
pub use native::{export_world_vae_f16, inspect_world_vae_meta, load_world_vae, save_world_vae};
