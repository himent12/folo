//! Unified `.folo` container IO (`folo.task = "omni"`) for [`FoloOmniModel`].
//!
//! Byte-based [`write_omni_weights_to_bytes`] and [`load_omni_weights_from_bytes`] are 100%
//! `wasm32-unknown-unknown`-compatible; filesystem helpers (`save_omni_weights`, `load_omni_weights`,
//! `inspect_omni_meta`, `export_omni_f16`) are gated behind `#[cfg(not(target_arch = "wasm32"))]`.

use folo_core::rng::Rng;
use folo_data::world::ActionSpace;
use folo_nn::Module;
use folo_nn::io::safetensors::{Container, TensorInfo};
use folo_nn::io::{CustomMetadata, FileKind, FileMetadata, FoloFile, TaskKind, write_weights_any};
use folo_world::{OdeSolver, WorldActionConfig};
use serde::{Deserialize, Serialize};

use crate::config::{MAX_BRIDGE_LOOPS, OmniModelConfig};
use crate::error::{OmniError, Result, ensure_omni};
use crate::model::{ActionPriorHead, FoloOmniModel, bridge_step_mod_dim};
use crate::uncertainty::OmniCalibration;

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
    /// Optional post-hoc confidence, horizon-decay, conformal, and OOD calibration parameters.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub calibration: Option<OmniCalibration>,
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
            calibration: None,
        };
        meta.validate()?;
        Ok(meta)
    }

    /// Attach validated post-hoc [`OmniCalibration`] parameters to this weights metadata.
    pub fn with_calibration(mut self, calibration: OmniCalibration) -> Result<Self> {
        calibration.validate()?;
        self.calibration = Some(calibration);
        Ok(self)
    }

    /// Validate family, spec version, model config, default sampling settings, and optional action space.
    pub fn validate(&self) -> Result<()> {
        ensure_omni!(
            self.family == OMNI_FAMILY,
            "unsupported omni model family `{}` (expected `{OMNI_FAMILY}`)",
            self.family
        );
        ensure_omni!(
            self.spec == OMNI_FORMAT_SPEC,
            "unsupported omni format spec {} (this build supports spec {OMNI_FORMAT_SPEC})",
            self.spec
        );
        ensure_omni!(self.default_denoise_steps >= 1, "OmniWeightsMeta: default_denoise_steps must be >= 1");
        self.model.validate()?;
        if let Some(ref space) = self.action_space {
            space.validate()?;
            let space_cfg = WorldActionConfig::from_action_space(space)?;
            ensure_omni!(
                space_cfg == self.model.action,
                "OmniWeightsMeta: action_space ({space_cfg:?}) does not match model.action ({:?})",
                self.model.action
            );
        }
        if let Some(ref cal) = self.calibration {
            cal.validate()?;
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
    ensure_omni!(
        meta.model.same_architecture(model.config()),
        "OmniWeightsMeta model config {:?} does not match actual model config {:?}",
        meta.model,
        model.config()
    );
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

pub(crate) fn parse_folo_meta<T: serde::de::DeserializeOwned>(
    file: &FoloFile,
    expected_task: &str,
    label: &str,
) -> Result<T> {
    ensure_omni!(
        file.task() == TaskKind::Other(expected_task.to_string()),
        "expected {label} (folo.task = `{expected_task}`), found `{}`",
        file.task()
    );
    let cm = file
        .as_custom_metadata()
        .ok_or_else(|| OmniError::Invalid(format!("{label} is missing CustomMetadata")))?;
    Ok(cm.parse_config()?)
}

fn parse_meta_from_file(file: &FoloFile) -> Result<OmniWeightsMeta> {
    let meta: OmniWeightsMeta = parse_folo_meta(file, OMNI_TASK, "omni .folo file")?;
    meta.validate()?;
    Ok(meta)
}

fn validate_omni_sentinels<'a>(
    meta: &OmniWeightsMeta,
    mut lookup: impl FnMut(&str) -> Option<&'a TensorInfo>,
) -> Result<()> {
    let spec = meta.model.scale.spec();
    let p5_rope_cols = (spec.encoder[5] / spec.attn_heads) / 4;
    let enc_in_ch = meta.model.perception_in_channels();
    let (stem_name, stem_shape): (&str, [usize; 4]) = if meta.model.spd_stem {
        ("encoder.stem_spd.conv.weight", [spec.encoder[1], 4 * enc_in_ch, 1, 1])
    } else {
        ("encoder.stem_conv.conv.weight", [spec.encoder[0], enc_in_ch, 3, 3])
    };
    let sentinels: [(&str, &[usize]); 6] = [
        (stem_name, &stem_shape),
        ("encoder.p5_rope.cos_h", &[meta.model.max_grid_hw, p5_rope_cols]),
        ("detect_head.cls.p3.out.weight", &[meta.model.num_classes, spec.c_cls, 1, 1]),
        ("detect_head.box.p3.out.weight", &[4 * meta.model.reg_max, spec.c_box, 1, 1]),
        ("dynamics.in_conv.weight", &[spec.dynamics[0], meta.model.dynamics_in_channels(), 3, 3]),
        ("dynamics.out_conv.weight", &[meta.model.latent_channels, spec.dynamics[0], 3, 3]),
    ];
    let mut check_sentinel = |name: &str, want_shape: &[usize]| -> Result<()> {
        let ema_name = format!("ema.{name}");
        let info = lookup(&ema_name).or_else(|| lookup(name)).ok_or_else(|| {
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
        Ok(())
    };
    for (name, want_shape) in sentinels {
        check_sentinel(name, want_shape)?;
    }
    if meta.model.p2_head {
        let c2 = spec.encoder[2];
        let nc3 = spec.neck[0];
        check_sentinel("neck.out2_proj.conv.weight", &[c2, nc3 + c2, 1, 1])?;
        check_sentinel("detect_head.cls.p2.out.weight", &[meta.model.num_classes, spec.c_cls, 1, 1])?;
        check_sentinel("detect_head.box.p2.out.weight", &[4 * meta.model.reg_max, spec.c_box, 1, 1])?;
        if meta.model.o2o_head {
            check_sentinel("detect_head.o2o.p2.cls.out.weight", &[meta.model.num_classes, spec.c_cls, 1, 1])?;
        }
    }
    if meta.model.bridge_step_mod {
        let step_dim = bridge_step_mod_dim(spec.cond_dim);
        check_sentinel("bridge_step_mod.n3.step_embed.weight", &[MAX_BRIDGE_LOOPS, step_dim])?;
        check_sentinel("bridge_step_mod.n3.proj.weight", &[2 * spec.neck[0], step_dim])?;
    }
    if meta.model.diff_attn {
        let qk_hd = spec.dynamics[3] / (2 * spec.attn_heads);
        check_sentinel("dynamics.mid.rope2d.cos_h", &[meta.model.max_grid_hw, qk_hd / 4])?;
        check_sentinel("dynamics.mid.attn.0.attn.lambda_q1", &[qk_hd])?;
    }
    if meta.model.action_prior_head {
        check_sentinel("action_prior.fc1.weight", &[spec.cond_dim, ActionPriorHead::input_dim(&meta.model)])?;
        match meta.model.action {
            WorldActionConfig::Discrete { num_actions } => {
                check_sentinel("action_prior.logits_out.weight", &[num_actions, spec.cond_dim])?;
            }
            WorldActionConfig::Continuous { dim } => {
                check_sentinel("action_prior.mean_out.weight", &[dim, spec.cond_dim])?;
            }
        }
    }
    Ok(())
}

/// Validate that a parsed safetensors header contains the required FOLO-Omni sentinel tensors with
/// shapes matching `meta.model` (header-only, zero tensor allocation).
pub fn validate_omni_header_tensors(container: &Container, meta: &OmniWeightsMeta) -> Result<()> {
    meta.validate()?;
    validate_omni_sentinels(meta, |name| container.tensors.iter().find(|t| t.name == name))
}

fn load_from_opened_file(file: &FoloFile) -> Result<(FoloOmniModel, OmniWeightsMeta)> {
    let meta = parse_meta_from_file(file)?;
    validate_omni_sentinels(&meta, |name| file.info(name))?;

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
        let (model, meta, _) = load_omni_weights_with_extra(path)?;
        Ok((model, meta))
    }

    /// Open a `.folo` (`folo.task = "omni"`) weights or checkpoint file once and return the loaded
    /// eval-mode [`FoloOmniModel`], parsed [`OmniWeightsMeta`], and raw custom `folo.*` metadata
    /// entries read from the exact same opened [`FoloFile`] handle (preventing TOCTOU drift).
    pub fn load_omni_weights_with_extra(
        path: impl AsRef<Path>,
    ) -> Result<(FoloOmniModel, OmniWeightsMeta, std::collections::BTreeMap<String, String>)> {
        let file = FoloFile::open(path)?;
        let extra = file.as_custom_metadata().map(|cm| cm.extra.clone()).unwrap_or_default();
        let (model, meta) = load_from_opened_file(&file)?;
        Ok((model, meta, extra))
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
pub use native::{
    export_omni_f16, inspect_omni_meta, load_omni_weights, load_omni_weights_with_extra, save_omni_weights,
};
