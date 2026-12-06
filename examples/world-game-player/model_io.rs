//! Unified `.folo` world-model persistence, device selection, and runtime wrapper across all four
//! model combinations: Pixel UNet, Latent UNet, Pixel DiT, and Latent DiT.

use std::path::{Path, PathBuf};

use folo_core::rng::Rng;
use folo_core::{DType, Device, Tensor};
use folo_data::world::ActionSpace;
use folo_nn::Module;
use folo_nn::io::{CustomMetadata, FileKind, FileMetadata, FoloFile, TaskKind, save_weights_any};
use folo_world::{
    DiTWorldConfig, DiTWorldModel, FlowWorldModel, LatentDiTWorldModel, LatentFlowWorldModel, OdeSolver,
    Result, SpatialCodec, VelocityOutput, WORLD_FAMILY, WorldError, WorldModel, WorldModelConfig, WorldVae,
    load_world_vae, load_world_weights,
};
use serde::{Deserialize, Serialize};

use crate::args::{Backbone, DeviceChoice, ModelMode};

/// Canonical `folo.config.family` string for DiT world models saved by this runner.
pub const DIT_WORLD_FAMILY: &str = "folo-world-dit";

/// Format revision for [`DiTWeightsMeta`].
pub const DIT_WORLD_FORMAT_SPEC: u32 = 1;

/// Metadata stored inside `folo.config` when saving a [`DiTWorldModel`] `.folo` file.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DiTWeightsMeta {
    pub family: String,
    pub spec: u32,
    pub dit: DiTWorldConfig,
    #[serde(default)]
    pub default_solver: OdeSolver,
    #[serde(default = "default_denoise_steps")]
    pub default_denoise_steps: usize,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub action_space: Option<ActionSpace>,
}

fn default_denoise_steps() -> usize {
    4
}

impl DiTWeightsMeta {
    pub fn new(
        dit: DiTWorldConfig,
        default_solver: OdeSolver,
        default_denoise_steps: usize,
        action_space: Option<ActionSpace>,
    ) -> Result<Self> {
        dit.validate()?;
        if default_denoise_steps == 0 {
            return Err(WorldError::Invalid("default_denoise_steps must be >= 1".into()));
        }
        Ok(Self {
            family: DIT_WORLD_FAMILY.into(),
            spec: DIT_WORLD_FORMAT_SPEC,
            dit,
            default_solver,
            default_denoise_steps,
            action_space,
        })
    }
}

/// Save a [`DiTWorldModel`] to an atomic `.folo` weights file.
pub fn save_dit_weights(
    path: impl AsRef<Path>,
    model: &DiTWorldModel,
    meta: &DiTWeightsMeta,
    metrics: Option<serde_json::Value>,
) -> Result<()> {
    meta.dit.validate()?;
    let mut cm = CustomMetadata::new(TaskKind::World, FileKind::Weights, meta.dit.scale.as_str(), meta)?;
    cm.metrics = metrics;
    save_weights_any(path, &FileMetadata::from(cm), model)?;
    Ok(())
}

/// Load a [`DiTWorldModel`] from a `.folo` weights file into eval mode.
pub fn load_dit_weights(path: impl AsRef<Path>) -> Result<(DiTWorldModel, DiTWeightsMeta)> {
    let file = FoloFile::open(path)?;
    if file.task() != TaskKind::World {
        return Err(WorldError::Invalid(format!("expected folo.task = `world`, found `{}`", file.task())));
    }
    let cm = file
        .as_custom_metadata()
        .ok_or_else(|| WorldError::Invalid("DiT world .folo file is missing CustomMetadata".into()))?;
    let meta: DiTWeightsMeta = cm.parse_config()?;
    if meta.family != DIT_WORLD_FAMILY {
        return Err(WorldError::Invalid(format!(
            "unexpected DiT family `{}` (expected `{DIT_WORLD_FAMILY}`)",
            meta.family
        )));
    }
    meta.dit.validate()?;
    let model = DiTWorldModel::new(meta.dit.clone(), &mut Rng::seed(0))?;
    file.load_for_inference(&model)?;
    model.eval();
    Ok((model, meta))
}

/// Unified [`WorldModel`] enum enabling one shared `RolloutEngine` / `WorldPlanner` path across
/// pixel UNet, latent UNet, pixel DiT, and latent DiT models.
pub enum LoadedWorldModel {
    PixelUnet(FlowWorldModel),
    LatentUnet(LatentFlowWorldModel),
    PixelDit(DiTWorldModel),
    LatentDit(LatentDiTWorldModel),
}

impl Module for LoadedWorldModel {
    fn visit_children(&self, f: &mut dyn FnMut(&str, &dyn Module)) {
        match self {
            Self::PixelUnet(m) => f("unet", m),
            Self::LatentUnet(m) => f("latent_unet", m),
            Self::PixelDit(m) => f("dit", m),
            Self::LatentDit(m) => f("latent_dit", m),
        }
    }
}

impl WorldModel for LoadedWorldModel {
    fn config(&self) -> &WorldModelConfig {
        match self {
            Self::PixelUnet(m) => m.config(),
            Self::LatentUnet(m) => m.config(),
            Self::PixelDit(m) => m.config(),
            Self::LatentDit(m) => m.config(),
        }
    }

    fn codec(&self) -> &dyn SpatialCodec {
        match self {
            Self::PixelUnet(m) => m.codec(),
            Self::LatentUnet(m) => m.codec(),
            Self::PixelDit(m) => m.codec(),
            Self::LatentDit(m) => m.codec(),
        }
    }

    fn supports_action_history(&self) -> bool {
        match self {
            Self::PixelUnet(m) => m.supports_action_history(),
            Self::LatentUnet(m) => m.supports_action_history(),
            Self::PixelDit(m) => m.supports_action_history(),
            Self::LatentDit(m) => m.supports_action_history(),
        }
    }

    fn memory_shape(&self, batch: usize, latent_hw: [usize; 2]) -> Option<[usize; 4]> {
        match self {
            Self::PixelUnet(m) => m.memory_shape(batch, latent_hw),
            Self::LatentUnet(m) => m.memory_shape(batch, latent_hw),
            Self::PixelDit(m) => m.memory_shape(batch, latent_hw),
            Self::LatentDit(m) => m.memory_shape(batch, latent_hw),
        }
    }

    fn predict_velocity(
        &self,
        x_t: &Tensor,
        context: &Tensor,
        t: &Tensor,
        tau: &Tensor,
        action: &Tensor,
    ) -> Result<VelocityOutput> {
        match self {
            Self::PixelUnet(m) => m.predict_velocity(x_t, context, t, tau, action),
            Self::LatentUnet(m) => m.predict_velocity(x_t, context, t, tau, action),
            Self::PixelDit(m) => m.predict_velocity(x_t, context, t, tau, action),
            Self::LatentDit(m) => m.predict_velocity(x_t, context, t, tau, action),
        }
    }

    fn predict_velocity_with_memory(
        &self,
        x_t: &Tensor,
        context: &Tensor,
        t: &Tensor,
        tau: &Tensor,
        action: &Tensor,
        memory: Option<&Tensor>,
    ) -> Result<VelocityOutput> {
        match self {
            Self::PixelUnet(m) => m.predict_velocity_with_memory(x_t, context, t, tau, action, memory),
            Self::LatentUnet(m) => m.predict_velocity_with_memory(x_t, context, t, tau, action, memory),
            Self::PixelDit(m) => m.predict_velocity_with_memory(x_t, context, t, tau, action, memory),
            Self::LatentDit(m) => m.predict_velocity_with_memory(x_t, context, t, tau, action, memory),
        }
    }
}

/// Metadata summary returned alongside a loaded [`LoadedWorldModel`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LoadedModelInfo {
    pub backbone: Backbone,
    pub mode: ModelMode,
    pub arch: String,
    pub image_size: [u32; 2],
    pub context_len: usize,
    pub memory_channels: usize,
    pub predict_reward_done: bool,
    pub num_parameters: usize,
    pub action_space: Option<ActionSpace>,
}

/// Resolve [`DeviceChoice`] to a concrete [`Device`] (`Auto` prefers GPU and falls back to CPU).
pub fn resolve_device(choice: DeviceChoice) -> Result<Device> {
    match choice {
        DeviceChoice::Cpu => Ok(Device::Cpu),
        DeviceChoice::Gpu => {
            folo_gpu::init().map_err(|e| WorldError::Invalid(format!("GPU initialization failed: {e}")))
        }
        DeviceChoice::Auto => Ok(folo_gpu::init().unwrap_or(Device::Cpu)),
    }
}

fn discover_vae_path(model_path: &Path, explicit_vae: Option<&Path>) -> Result<PathBuf> {
    if let Some(p) = explicit_vae {
        return Ok(p.to_path_buf());
    }
    let parent = model_path.parent().unwrap_or_else(|| Path::new("."));
    let candidates = [
        parent.join("vae.folo"),
        parent.join("vae_best.folo"),
        parent.join("weights").join("vae_best.folo"),
        parent.join("weights").join("vae_last.folo"),
    ];
    for c in &candidates {
        if c.exists() {
            return Ok(c.clone());
        }
    }
    if let Some(grand) = parent.parent() {
        for c in [grand.join("vae.folo"), grand.join("weights").join("vae_best.folo")] {
            if c.exists() {
                return Ok(c);
            }
        }
    }
    Err(WorldError::Invalid(format!(
        "latent world model `{}` requires a WorldVae file (pass --vae <path> or place vae.folo alongside model.folo)",
        model_path.display()
    )))
}

fn load_and_align_vae(vae_path: &Path, device: Device, dtype: DType) -> Result<WorldVae> {
    let (mut vae, _) = load_world_vae(vae_path)?;
    if vae.weight_dtype() != dtype {
        vae.to_dtype(dtype)?;
    }
    if vae.device() != device {
        vae.to_device(device)?;
    }
    vae.eval();
    Ok(vae)
}

#[derive(Deserialize)]
struct FamilyProbe {
    family: String,
}

/// Load any UNet or DiT world model `.folo` file (pixel or latent), auto-discovering its paired
/// `WorldVae` when `latent_space == true`, and move it onto `device` in eval mode.
pub fn load_any_world_model(
    model_path: &Path,
    vae_path: Option<&Path>,
    device: Device,
) -> Result<(LoadedWorldModel, LoadedModelInfo)> {
    let file = FoloFile::open(model_path)?;
    if file.task() != TaskKind::World {
        return Err(WorldError::Invalid(format!(
            "expected folo.task = `world` in `{}`, found `{}`",
            model_path.display(),
            file.task()
        )));
    }
    let cm = file
        .as_custom_metadata()
        .ok_or_else(|| WorldError::Invalid("world .folo file is missing CustomMetadata".into()))?;
    let probe: FamilyProbe = cm.parse_config()?;

    match probe.family.as_str() {
        WORLD_FAMILY => {
            let (mut unet, meta) = load_world_weights(model_path)?;
            if unet.device() != device {
                unet.to_device(device)?;
            }
            unet.eval();
            let cfg = unet.config().clone();
            let mode = if cfg.latent_space { ModelMode::Latent } else { ModelMode::Pixel };
            let loaded = if cfg.latent_space {
                let vp = discover_vae_path(model_path, vae_path)?;
                let vae = load_and_align_vae(&vp, device, unet.weight_dtype())?;
                LoadedWorldModel::LatentUnet(LatentFlowWorldModel::new(unet, vae)?)
            } else {
                LoadedWorldModel::PixelUnet(unet)
            };
            let info = LoadedModelInfo {
                backbone: Backbone::Unet,
                mode,
                arch: cfg.scale.as_str().into(),
                image_size: cfg.image_size,
                context_len: cfg.context_len,
                memory_channels: cfg.memory_channels,
                predict_reward_done: cfg.predict_reward_done,
                num_parameters: loaded.num_parameters(),
                action_space: meta.action_space,
            };
            Ok((loaded, info))
        }
        DIT_WORLD_FAMILY => {
            let (mut dit, meta) = load_dit_weights(model_path)?;
            if dit.device() != device {
                dit.to_device(device)?;
            }
            dit.eval();
            let cfg = dit.config().clone();
            let mode = if cfg.latent_space { ModelMode::Latent } else { ModelMode::Pixel };
            let loaded = if cfg.latent_space {
                let vp = discover_vae_path(model_path, vae_path)?;
                let vae = load_and_align_vae(&vp, device, dit.weight_dtype())?;
                LoadedWorldModel::LatentDit(LatentDiTWorldModel::new(dit, vae)?)
            } else {
                LoadedWorldModel::PixelDit(dit)
            };
            let info = LoadedModelInfo {
                backbone: Backbone::Dit,
                mode,
                arch: meta.dit.scale.as_str().into(),
                image_size: cfg.image_size,
                context_len: cfg.context_len,
                memory_channels: cfg.memory_channels,
                predict_reward_done: cfg.predict_reward_done,
                num_parameters: loaded.num_parameters(),
                action_space: meta.action_space,
            };
            Ok((loaded, info))
        }
        other => Err(WorldError::Invalid(format!(
            "unsupported world model family `{other}` (expected `{WORLD_FAMILY}` or `{DIT_WORLD_FAMILY}`)"
        ))),
    }
}
