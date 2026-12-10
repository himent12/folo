//! Unified `.folo` container IO (`folo.task = "omni"`) for [`FoloOmniModel`].
//!
//! Byte-based [`write_omni_weights_to_bytes`] and [`load_omni_weights_from_bytes`] are 100%
//! `wasm32-unknown-unknown`-compatible; filesystem helpers (`save_omni_weights`, `load_omni_weights`,
//! `inspect_omni_meta`, `export_omni_f16`) are gated behind `#[cfg(not(target_arch = "wasm32"))]`.

use folo_core::rng::Rng;
use folo_data::world::ActionSpace;
use folo_nn::Module;
use folo_nn::io::{CustomMetadata, FileKind, FileMetadata, FoloFile, TaskKind, write_weights_any};
use folo_world::{OdeSolver, WorldActionConfig};
use serde::{Deserialize, Serialize};

use crate::config::OmniModelConfig;
use crate::error::{OmniError, Result};
use crate::model::FoloOmniModel;

/// Canonical `folo.task` string for unified Vision-World `.folo` containers.
pub const OMNI_TASK: &str = "omni";

/// Canonical `folo.config.family` string for [`FoloOmniModel`] `.folo` containers.
pub const OMNI_FAMILY: &str = "folo-omni";

/// Current `folo.config.spec` schema revision for [`FoloOmniModel`] `.folo` containers.
pub const OMNI_FORMAT_SPEC: u32 = 1;

/// [`TaskKind`] tag for unified FOLO-Omni `.folo` files (`TaskKind::Other("omni")`).
pub fn omni_task_kind() -> TaskKind {
    TaskKind::Other(OMNI_TASK.to_string())
}

const fn default_denoise_steps() -> usize {
    4
}

/// Metadata stored inside `folo.config` of a `folo.task = "omni"` `.folo` file.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct OmniWeightsMeta {
    /// Always [`OMNI_FAMILY`] (`"folo-omni"`).
    pub family: String,
    /// Schema revision ([`OMNI_FORMAT_SPEC`] = `1`).
    pub spec: u32,
    /// Complete [`FoloOmniModel`] architecture configuration.
    pub model: OmniModelConfig,
    /// Default ODE solver used for world rollouts and forecasting.
    #[serde(default)]
    pub default_solver: OdeSolver,
    /// Default ODE denoising steps per frame.
    #[serde(default = "default_denoise_steps")]
    pub default_denoise_steps: usize,
    /// Optional human-readable action space (discrete names / continuous bounds).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub action_space: Option<ActionSpace>,
}

impl OmniWeightsMeta {
    /// Construct validated weights metadata for `model` using [`OMNI_FORMAT_SPEC`].
    pub fn new(
        model: OmniModelConfig,
        default_solver: OdeSolver,
        default_denoise_steps: usize,
        action_space: Option<ActionSpace>,
    ) -> Result<Self> {
        let meta = Self {
            family: OMNI_FAMILY.to_string(),
            spec: OMNI_FORMAT_SPEC,
            model,
            default_solver,
            default_denoise_steps,
            action_space,
        };
        meta.validate()?;
        Ok(meta)
    }

    /// Validate family, spec version, model config, default sampling settings, and optional action space.
    pub fn validate(&self) -> Result<()> {
        if self.family != OMNI_FAMILY {
            return Err(OmniError::Invalid(format!(
                "unsupported omni model family `{}` (expected `{OMNI_FAMILY}`)",
                self.family
            )));
        }
        if self.spec != OMNI_FORMAT_SPEC {
            return Err(OmniError::Invalid(format!(
                "unsupported omni format spec {} (this build supports spec {OMNI_FORMAT_SPEC})",
                self.spec
            )));
        }
        if self.default_denoise_steps == 0 {
            return Err(OmniError::Invalid("OmniWeightsMeta: default_denoise_steps must be >= 1".into()));
        }
        self.model.validate()?;
        if let Some(ref space) = self.action_space {
            space.validate()?;
            let space_cfg = WorldActionConfig::from_action_space(space)?;
            if space_cfg != self.model.action {
                return Err(OmniError::Invalid(format!(
                    "OmniWeightsMeta: action_space ({space_cfg:?}) does not match model.action ({:?})",
                    self.model.action
                )));
            }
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
        let mut cm = CustomMetadata::new(omni_task_kind(), kind, self.model.scale.as_str(), self)?;
        cm.metrics = metrics;
        Ok(cm)
    }
}

fn check_meta_matches_model(model: &FoloOmniModel, meta: &OmniWeightsMeta) -> Result<()> {
    meta.validate()?;
    if !meta.model.same_architecture(model.config()) {
        return Err(OmniError::Invalid(format!(
            "OmniWeightsMeta model config {:?} does not match actual model config {:?}",
            meta.model,
            model.config()
        )));
    }
    Ok(())
}

/// Serialise `model` and `meta` into an in-memory `.folo` (`folo.task = "omni"`) buffer (`wasm32`-safe).
pub fn write_omni_weights_to_bytes(
    model: &FoloOmniModel,
    meta: &OmniWeightsMeta,
    metrics: Option<serde_json::Value>,
) -> Result<Vec<u8>> {
    check_meta_matches_model(model, meta)?;
    let cm = meta.to_custom_metadata(FileKind::Weights, metrics)?;
    let fm = FileMetadata::from(cm);
    let mut buf = Vec::new();
    write_weights_any(&mut buf, &fm, model)?;
    Ok(buf)
}

/// Parse an in-memory `.folo` (`folo.task = "omni"`) weights or checkpoint buffer into an eval-mode
/// [`FoloOmniModel`] (`wasm32`-safe).
pub fn load_omni_weights_from_bytes(bytes: Vec<u8>) -> Result<(FoloOmniModel, OmniWeightsMeta)> {
    let file = FoloFile::from_bytes(bytes)?;
    load_from_opened_file(&file)
}

fn parse_meta_from_file(file: &FoloFile) -> Result<OmniWeightsMeta> {
    if file.task() != omni_task_kind() {
        return Err(OmniError::Invalid(format!(
            "expected folo.task = `{OMNI_TASK}`, found `{}`",
            file.task()
        )));
    }
    let cm = file
        .as_custom_metadata()
        .ok_or_else(|| OmniError::Invalid("omni .folo file is missing CustomMetadata".into()))?;
    let meta: OmniWeightsMeta = cm.parse_config()?;
    meta.validate()?;
    Ok(meta)
}

fn load_from_opened_file(file: &FoloFile) -> Result<(FoloOmniModel, OmniWeightsMeta)> {
    let meta = parse_meta_from_file(file)?;
    let spec = meta.model.scale.spec();
    let p5_rope_cols = (spec.encoder[5] / spec.attn_heads) / 4;
    let sentinels: [(&str, &[usize]); 6] = [
        ("encoder.stem_conv.conv.weight", &[spec.encoder[0], meta.model.latent_channels, 3, 3]),
        ("encoder.p5_rope.cos_h", &[meta.model.max_grid_hw, p5_rope_cols]),
        ("detect_head.cls.p3.out.weight", &[meta.model.num_classes, spec.c_cls, 1, 1]),
        ("detect_head.box.p3.out.weight", &[4 * meta.model.reg_max, spec.c_box, 1, 1]),
        ("dynamics.in_conv.weight", &[spec.dynamics[0], meta.model.dynamics_in_channels(), 3, 3]),
        ("dynamics.out_conv.weight", &[meta.model.latent_channels, spec.dynamics[0], 3, 3]),
    ];
    for (name, want_shape) in sentinels {
        let ema_name = format!("ema.{name}");
        let info = file.info(&ema_name).or_else(|| file.info(name)).ok_or_else(|| {
            OmniError::Invalid(format!(
                "omni .folo file is missing required sentinel tensor `{name}` (expected shape {want_shape:?})"
            ))
        })?;
        if info.shape.as_slice() != want_shape {
            return Err(OmniError::Invalid(format!(
                "omni tensor `{name}` has shape {:?}, expected {want_shape:?} for {:?}",
                info.shape, meta.model
            )));
        }
    }

    let model = FoloOmniModel::new(meta.model.clone(), &mut Rng::seed(0))?;
    file.load_for_inference(&model)?;
    model.eval();
    Ok((model, meta))
}

#[cfg(not(target_arch = "wasm32"))]
mod native {
    use std::path::Path;

    use folo_nn::io::{FileKind, FileMetadata, FloatDType, FoloFile, export_module_any, save_weights_any};

    use super::{OmniWeightsMeta, check_meta_matches_model, load_from_opened_file, parse_meta_from_file};
    use crate::error::Result;
    use crate::model::FoloOmniModel;

    /// Save inference weights (`folo.kind = "weights"`, `folo.task = "omni"`) atomically to `path`.
    pub fn save_omni_weights(
        path: impl AsRef<Path>,
        model: &FoloOmniModel,
        meta: &OmniWeightsMeta,
        metrics: Option<serde_json::Value>,
    ) -> Result<()> {
        save_omni_weights_with_extra(path, model, meta, metrics, &[])
    }

    /// Save inference weights with optional extra `folo.*` metadata entries (e.g. latent VAE
    /// pairing metadata `folo.omni.vae_fingerprint` / `folo.omni.vae_latent_scale`).
    pub(crate) fn save_omni_weights_with_extra(
        path: impl AsRef<Path>,
        model: &FoloOmniModel,
        meta: &OmniWeightsMeta,
        metrics: Option<serde_json::Value>,
        extra: &[(&str, String)],
    ) -> Result<()> {
        check_meta_matches_model(model, meta)?;
        let mut cm = meta.to_custom_metadata(FileKind::Weights, metrics)?;
        for (k, v) in extra {
            cm.extra.insert((*k).to_string(), v.clone());
        }
        save_weights_any(path, &FileMetadata::from(cm), model)?;
        Ok(())
    }

    /// Open a `.folo` (`folo.task = "omni"`) weights or checkpoint file from disk into an eval-mode
    /// [`FoloOmniModel`].
    pub fn load_omni_weights(path: impl AsRef<Path>) -> Result<(FoloOmniModel, OmniWeightsMeta)> {
        let file = FoloFile::open(path)?;
        load_from_opened_file(&file)
    }

    /// Inspect only the [`OmniWeightsMeta`] of an omni `.folo` file without allocating weights.
    pub fn inspect_omni_meta(path: impl AsRef<Path>) -> Result<OmniWeightsMeta> {
        let file = FoloFile::open(path)?;
        parse_meta_from_file(&file)
    }

    /// Export unfused `F16` inference weights (`folo.dtype = "F16"`, `folo.task = "omni"`) atomically to `path`.
    ///
    /// [`FoloOmniModel`] uses `GroupNorm` throughout (zero `BatchNorm`), so `fuse` is `false`.
    pub fn export_omni_f16(
        path: impl AsRef<Path>,
        model: &FoloOmniModel,
        meta: &OmniWeightsMeta,
        metrics: Option<serde_json::Value>,
    ) -> Result<()> {
        check_meta_matches_model(model, meta)?;
        let cm = meta.to_custom_metadata(FileKind::Weights, metrics)?;
        export_module_any(path, &FileMetadata::from(cm), model, FloatDType::F16, false)?;
        Ok(())
    }
}

#[cfg(not(target_arch = "wasm32"))]
pub(crate) use native::save_omni_weights_with_extra;
#[cfg(not(target_arch = "wasm32"))]
pub use native::{export_omni_f16, inspect_omni_meta, load_omni_weights, save_omni_weights};
