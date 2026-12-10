//! Unified `.folo` container IO (`folo.task = "omni-rl"`) for [`OmniActorCritic`].
//!
//! Persists live Actor weights, live Critic ensemble weights, slow-EMA target Critic weights,
//! [`OmniActorCriticConfig`], [`ActionSpace`], and [`ReturnNormalizer`] state inside a single
//! `.folo` file. Byte-based [`write_omni_actor_critic_to_bytes`] and
//! [`load_omni_actor_critic_from_bytes`] are 100% `wasm32-unknown-unknown`-clean; native file
//! helpers are gated behind `#[cfg(not(target_arch = "wasm32"))]`.

use folo_core::rng::Rng;
use folo_core::{DType, Device};
use folo_data::world::ActionSpace;
use folo_nn::Module;
use folo_nn::io::{CustomMetadata, FileKind, FileMetadata, FoloFile, TaskKind, write_weights_any};
use folo_world::WorldActionConfig;
use serde::{Deserialize, Serialize};

use crate::error::{OmniError, Result};

use super::config::{OmniActorCriticConfig, OmniRlFeatureMode};
use super::model::{OmniActorCritic, validate_action_space_compat};
use super::returns::ReturnNormalizer;

/// Canonical `folo.task` string for [`OmniActorCritic`] `.folo` files.
pub const OMNI_RL_TASK: &str = "omni-rl";

/// Canonical `folo.config.family` string for [`OmniActorCritic`] `.folo` files.
pub const OMNI_RL_FAMILY: &str = "folo-omni-rl";

/// Legacy `folo.config.spec` schema revision (`1`: `LegacyPool`, no `SimNorm`, `V(s)` critics).
const OMNI_RL_FORMAT_SPEC_V1: u32 = 1;

/// Current `folo.config.spec` schema revision for [`OmniActorCritic`] `.folo` files (`2`: supports
/// `GeoSpatial`, `SimNorm`, and `Q(s, a)` critics while retaining full v1 backward compatibility).
pub const OMNI_RL_FORMAT_SPEC: u32 = 2;

/// Returns `true` when `cfg` activates any v2 schema feature that older v1 binaries would ignore.
fn requires_v2_spec(cfg: &OmniActorCriticConfig) -> bool {
    cfg.feature_mode != OmniRlFeatureMode::LegacyPool || cfg.simnorm_groups > 0 || cfg.use_q_critic
}

/// Canonical [`TaskKind`] for `folo.task = "omni-rl"`.
pub fn omni_rl_task_kind() -> TaskKind {
    TaskKind::Other(OMNI_RL_TASK.to_string())
}

/// Metadata stored inside `folo.config` of a `folo.task = "omni-rl"` `.folo` file.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct OmniActorCriticMeta {
    /// Always [`OMNI_RL_FAMILY`] (`"folo-omni-rl"`).
    pub family: String,
    /// Schema revision (`1` for legacy `LegacyPool` / `V(s)` models; [`OMNI_RL_FORMAT_SPEC`] = `2`
    /// when `GeoSpatial`, `SimNorm`, or `Q(s, a)` critics are active).
    pub spec: u32,
    /// Complete [`OmniActorCriticConfig`].
    pub config: OmniActorCriticConfig,
    /// Environment [`ActionSpace`] (discrete names or continuous bounds).
    pub action_space: ActionSpace,
    /// DreamerV3 percentile [`ReturnNormalizer`] state.
    #[serde(default)]
    pub return_normalizer: ReturnNormalizer,
}

impl OmniActorCriticMeta {
    /// Construct validated metadata from a live [`OmniActorCritic`] and its [`ActionSpace`].
    ///
    /// Emits `spec = 1` for pure v1 configs (`LegacyPool`, `simnorm_groups == 0`, `!use_q_critic`)
    /// and `spec = 2` (`OMNI_RL_FORMAT_SPEC`) whenever any v2 field is active so older v1 binaries
    /// reject v2 files cleanly instead of silently ignoring `simnorm_groups` or `feature_mode`.
    pub fn from_model(model: &OmniActorCritic, action_space: &ActionSpace) -> Result<Self> {
        let spec =
            if requires_v2_spec(model.config()) { OMNI_RL_FORMAT_SPEC } else { OMNI_RL_FORMAT_SPEC_V1 };
        let meta = Self {
            family: OMNI_RL_FAMILY.to_string(),
            spec,
            config: model.config().clone(),
            action_space: action_space.clone(),
            return_normalizer: model.return_normalizer.clone(),
        };
        meta.validate()?;
        Ok(meta)
    }

    /// Validate family, spec version (`1` or `2`), actor-critic config, action space compatibility,
    /// and normalizer.
    pub fn validate(&self) -> Result<()> {
        if self.family != OMNI_RL_FAMILY {
            return Err(OmniError::Invalid(format!(
                "unsupported omni-rl family `{}` (expected `{OMNI_RL_FAMILY}`)",
                self.family
            )));
        }
        if self.spec != OMNI_RL_FORMAT_SPEC_V1 && self.spec != OMNI_RL_FORMAT_SPEC {
            return Err(OmniError::Invalid(format!(
                "unsupported omni-rl format spec {} (expected {OMNI_RL_FORMAT_SPEC_V1} or {OMNI_RL_FORMAT_SPEC})",
                self.spec
            )));
        }
        if self.spec == OMNI_RL_FORMAT_SPEC_V1 && requires_v2_spec(&self.config) {
            return Err(OmniError::Invalid(
                "omni-rl format spec 1 cannot enable v2 fields (feature_mode != legacy_pool, simnorm_groups > 0, or use_q_critic); use spec 2"
                    .into(),
            ));
        }
        self.config.validate()?;
        validate_action_space_compat(&self.config.action, &self.action_space, "OmniActorCriticMeta")?;
        self.return_normalizer.validate()?;
        Ok(())
    }

    /// Build a validated `folo-nn` [`CustomMetadata`] header.
    pub fn to_custom_metadata(
        &self,
        kind: FileKind,
        metrics: Option<serde_json::Value>,
    ) -> Result<CustomMetadata> {
        self.validate()?;
        let mut cm = CustomMetadata::new(omni_rl_task_kind(), kind, self.config.arch_name(), self)?;
        cm.metrics = metrics;
        Ok(cm)
    }
}

/// Serialise `model` (live actor, live critics, target critics, config, action space, and
/// [`ReturnNormalizer`] state) into an in-memory `.folo` (`folo.task = "omni-rl"`) buffer (`wasm32`-safe).
pub fn write_omni_actor_critic_to_bytes(
    model: &OmniActorCritic,
    action_space: &ActionSpace,
    metrics: Option<serde_json::Value>,
) -> Result<Vec<u8>> {
    validate_action_space_compat(&model.config().action, action_space, "write_omni_actor_critic_to_bytes")?;
    let meta = OmniActorCriticMeta::from_model(model, action_space)?;
    let cm = meta.to_custom_metadata(FileKind::Weights, metrics)?;
    let fm = FileMetadata::from(cm);
    let mut buf = Vec::new();
    write_weights_any(&mut buf, &fm, model)?;
    Ok(buf)
}

/// Load an eval-mode [`OmniActorCritic`] and [`OmniActorCriticMeta`] from an in-memory `.folo`
/// (`folo.task = "omni-rl"`) buffer onto `device` (`wasm32`-safe).
pub fn load_omni_actor_critic_from_bytes(
    bytes: Vec<u8>,
    device: Device,
) -> Result<(OmniActorCritic, OmniActorCriticMeta)> {
    let file = FoloFile::from_bytes(bytes)?;
    load_from_opened_file(&file, device)
}

fn parse_meta_from_file(file: &FoloFile) -> Result<OmniActorCriticMeta> {
    if file.task() != omni_rl_task_kind() {
        return Err(OmniError::Invalid(format!(
            "expected folo.task = `{OMNI_RL_TASK}`, found `{}`",
            file.task()
        )));
    }
    let cm = file
        .as_custom_metadata()
        .ok_or_else(|| OmniError::Invalid("omni-rl .folo file is missing CustomMetadata".into()))?;
    let meta: OmniActorCriticMeta = cm.parse_config()?;
    meta.validate()?;
    Ok(meta)
}

fn validate_header_shapes(file: &FoloFile, cfg: &OmniActorCriticConfig) -> Result<()> {
    cfg.validate()?;
    let mut expected: Vec<(String, Vec<usize>)> = Vec::new();
    let push_mlp = |out: &mut Vec<(String, Vec<usize>)>, prefix: &str| {
        let mut in_dim = cfg.feature_dim;
        for i in 0..cfg.num_layers {
            out.push((format!("{prefix}.layers.{i}.linear.weight"), vec![cfg.hidden_dim, in_dim]));
            out.push((format!("{prefix}.layers.{i}.linear.bias"), vec![cfg.hidden_dim]));
            out.push((format!("{prefix}.layers.{i}.norm.weight"), vec![cfg.hidden_dim]));
            out.push((format!("{prefix}.layers.{i}.norm.bias"), vec![cfg.hidden_dim]));
            in_dim = cfg.hidden_dim;
        }
    };

    push_mlp(&mut expected, "actor");
    match cfg.action {
        WorldActionConfig::Discrete { num_actions } => {
            expected.push(("actor.out.weight".into(), vec![num_actions, cfg.hidden_dim]));
            expected.push(("actor.out.bias".into(), vec![num_actions]));
        }
        WorldActionConfig::Continuous { dim } => {
            expected.push(("actor.mean_out.weight".into(), vec![dim, cfg.hidden_dim]));
            expected.push(("actor.mean_out.bias".into(), vec![dim]));
            expected.push(("actor.log_std_out.weight".into(), vec![dim, cfg.hidden_dim]));
            expected.push(("actor.log_std_out.bias".into(), vec![dim]));
        }
    }
    if cfg.use_q_critic {
        let WorldActionConfig::Discrete { num_actions } = cfg.action else {
            return Err(OmniError::Invalid("omni-rl: use_q_critic = true requires discrete actions".into()));
        };
        let q_out = num_actions * cfg.twohot.num_bins;
        for prefix in ["q_critics", "target_q_critics"] {
            for k in 0..cfg.num_critics {
                let p = format!("{prefix}.{k}");
                push_mlp(&mut expected, &p);
                expected.push((format!("{p}.out.weight"), vec![q_out, cfg.hidden_dim]));
                expected.push((format!("{p}.out.bias"), vec![q_out]));
            }
        }
    } else {
        for prefix in ["critics", "target_critics"] {
            for k in 0..cfg.num_critics {
                let p = format!("{prefix}.{k}");
                push_mlp(&mut expected, &p);
                expected.push((format!("{p}.out.weight"), vec![cfg.twohot.num_bins, cfg.hidden_dim]));
                expected.push((format!("{p}.out.bias"), vec![cfg.twohot.num_bins]));
            }
        }
    }

    let use_ema = file.has_ema();
    for (name, want_shape) in expected {
        let key = if use_ema { format!("ema.{name}") } else { name };
        let info = file.info(&key).ok_or_else(|| {
            OmniError::Invalid(format!("omni-rl .folo file is missing required tensor `{key}`"))
        })?;
        if info.shape != want_shape {
            return Err(OmniError::Invalid(format!(
                "omni-rl tensor `{key}` has shape {:?}, expected {want_shape:?}",
                info.shape
            )));
        }
    }
    Ok(())
}

fn validate_model_tensors_finite(model: &OmniActorCritic) -> Result<()> {
    for nt in model.named_tensors() {
        if !nt.tensor.dtype().is_float() {
            continue;
        }
        let t = if nt.tensor.dtype() == DType::F32 {
            nt.tensor.clone()
        } else {
            nt.tensor.to_dtype(DType::F32)?
        };
        let vals = t.to_vec::<f32>()?;
        if !vals.iter().all(|v| v.is_finite()) {
            return Err(OmniError::Invalid(format!(
                "omni-rl tensor `{}` contains non-finite value (NaN or Inf)",
                nt.name
            )));
        }
    }
    Ok(())
}

fn load_from_opened_file(file: &FoloFile, device: Device) -> Result<(OmniActorCritic, OmniActorCriticMeta)> {
    let meta = parse_meta_from_file(file)?;
    validate_header_shapes(file, &meta.config)?;

    let mut model = OmniActorCritic::new(meta.config.clone(), &mut Rng::seed(0))?;
    file.load_for_inference(&model)?;
    validate_model_tensors_finite(&model)?;
    model.return_normalizer = meta.return_normalizer.clone();
    if !device.is_cpu() {
        model.to_device(device)?;
    }
    model.freeze_target_critics();
    model.eval();
    Ok((model, meta))
}

#[cfg(not(target_arch = "wasm32"))]
mod native {
    use std::path::Path;

    use folo_core::Device;
    use folo_data::world::ActionSpace;
    use folo_nn::io::{FileKind, FileMetadata, FoloFile, save_weights_any};

    use super::{OmniActorCriticMeta, load_from_opened_file, parse_meta_from_file};
    use crate::error::Result;
    use crate::rl::model::{OmniActorCritic, validate_action_space_compat};

    /// Save an [`OmniActorCritic`] atomically to a `.folo` (`folo.task = "omni-rl"`) file.
    pub fn save_omni_actor_critic(
        path: impl AsRef<Path>,
        model: &OmniActorCritic,
        action_space: &ActionSpace,
        metrics: Option<serde_json::Value>,
    ) -> Result<()> {
        validate_action_space_compat(&model.config().action, action_space, "save_omni_actor_critic")?;
        let meta = OmniActorCriticMeta::from_model(model, action_space)?;
        let cm = meta.to_custom_metadata(FileKind::Weights, metrics)?;
        save_weights_any(path, &FileMetadata::from(cm), model)?;
        Ok(())
    }

    /// Load an eval-mode [`OmniActorCritic`] and [`OmniActorCriticMeta`] from disk onto `device`.
    pub fn load_omni_actor_critic(
        path: impl AsRef<Path>,
        device: Device,
    ) -> Result<(OmniActorCritic, OmniActorCriticMeta)> {
        let file = FoloFile::open(path)?;
        load_from_opened_file(&file, device)
    }

    /// Inspect only the [`OmniActorCriticMeta`] of an `omni-rl` `.folo` file without allocating weights.
    pub fn inspect_omni_actor_critic_meta(path: impl AsRef<Path>) -> Result<OmniActorCriticMeta> {
        let file = FoloFile::open(path)?;
        parse_meta_from_file(&file)
    }
}

#[cfg(not(target_arch = "wasm32"))]
pub use native::{inspect_omni_actor_critic_meta, load_omni_actor_critic, save_omni_actor_critic};
