//! Unified `.folo` world-model persistence, VAE fingerprinting, game/action compatibility checks,
//! device selection, and runtime wrapper across Pixel UNet, Latent UNet, Pixel DiT, and Latent DiT.

use std::path::{Path, PathBuf};

use folo_core::rng::Rng;
use folo_core::{DType, Device, Tensor, no_grad};
use folo_data::world::ActionSpace;
use folo_nn::Module;
use folo_nn::io::{CustomMetadata, FileKind, FileMetadata, FoloFile, TaskKind, save_weights_any};
use folo_world::{
    DiTWorldConfig, DiTWorldModel, FlowWorldModel, LatentDiTWorldModel, LatentFlowWorldModel, OdeSolver,
    Result, SpatialCodec, VelocityOutput, WORLD_FAMILY, WorldActionConfig, WorldError, WorldModel,
    WorldModelConfig, WorldVae, load_world_vae, load_world_weights_from_bytes,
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
        let meta = Self {
            family: DIT_WORLD_FAMILY.into(),
            spec: DIT_WORLD_FORMAT_SPEC,
            dit,
            default_solver,
            default_denoise_steps,
            action_space,
        };
        meta.validate()?;
        Ok(meta)
    }

    /// Strictly validate family, format spec revision, sampling defaults, DiT config, and action space.
    pub fn validate(&self) -> Result<()> {
        if self.family != DIT_WORLD_FAMILY {
            return Err(WorldError::Invalid(format!(
                "unsupported DiT family `{}` (expected `{DIT_WORLD_FAMILY}`)",
                self.family
            )));
        }
        if self.spec != DIT_WORLD_FORMAT_SPEC {
            return Err(WorldError::Invalid(format!(
                "unsupported DiT format spec {} (expected {DIT_WORLD_FORMAT_SPEC})",
                self.spec
            )));
        }
        if self.default_denoise_steps == 0 {
            return Err(WorldError::Invalid("DiT default_denoise_steps must be >= 1".into()));
        }
        self.dit.validate()?;
        if let Some(ref space) = self.action_space {
            space.validate()?;
            let space_cfg = WorldActionConfig::from_action_space(space)?;
            if space_cfg != self.dit.base.action {
                return Err(WorldError::Invalid(format!(
                    "DiTWeightsMeta action_space ({space_cfg:?}) does not match dit.base.action ({:?})",
                    self.dit.base.action
                )));
            }
        }
        Ok(())
    }
}

/// Deterministic 64-bit FNV-1a hex fingerprint of a [`WorldVae`] (architecture, `latent_scale`,
/// and tensor weights) used to bind a latent world model to its exact paired VAE.
pub fn compute_vae_fingerprint(vae: &WorldVae) -> Result<String> {
    const FNV_OFFSET: u64 = 0xcbf2_9ce4_8422_2325;
    const FNV_PRIME: u64 = 0x0000_0100_0000_01b3;
    let mut h = FNV_OFFSET;
    let mut feed = |bytes: &[u8]| {
        for &b in bytes {
            h ^= u64::from(b);
            h = h.wrapping_mul(FNV_PRIME);
        }
    };
    let cfg = vae.config();
    feed(&(cfg.downsample as u64).to_le_bytes());
    feed(&(cfg.latent_channels as u64).to_le_bytes());
    feed(&(cfg.base_channels as u64).to_le_bytes());
    feed(&(cfg.groups as u64).to_le_bytes());
    feed(&cfg.latent_scale.to_bits().to_le_bytes());
    feed(&[u8::from(!cfg.upsample.is_nearest())]);

    let _ng = no_grad();
    for nt in vae.named_tensors() {
        feed(nt.name.as_bytes());
        feed(&[0xff]);
        let t = if nt.tensor.dtype() == DType::F32 {
            nt.tensor.clone()
        } else {
            nt.tensor.to_dtype(DType::F32)?
        };
        let cpu = if t.device().is_cpu() { t } else { t.to_device(Device::Cpu)? };
        let vals = cpu.to_vec::<f32>()?;
        feed(&(vals.len() as u64).to_le_bytes());
        for v in vals {
            feed(&v.to_bits().to_le_bytes());
        }
    }
    Ok(format!("{h:016x}"))
}

/// Save a [`DiTWorldModel`] to an atomic `.folo` weights file after verifying metadata compatibility.
pub fn save_dit_weights(
    path: impl AsRef<Path>,
    model: &DiTWorldModel,
    meta: &DiTWeightsMeta,
    metrics: Option<serde_json::Value>,
) -> Result<()> {
    meta.validate()?;
    if !meta.dit.same_architecture(model.dit_config()) {
        return Err(WorldError::Invalid(format!(
            "DiTWeightsMeta config {:?} does not match model config {:?}",
            meta.dit,
            model.dit_config()
        )));
    }
    let mut cm = CustomMetadata::new(TaskKind::World, FileKind::Weights, meta.dit.scale.as_str(), meta)?;
    cm.metrics = metrics;
    save_weights_any(path, &FileMetadata::from(cm), model)?;
    Ok(())
}

/// Load a [`DiTWorldModel`] from an already-opened [`FoloFile`] into eval mode.
fn load_dit_weights_from_file(file: &FoloFile) -> Result<(DiTWorldModel, DiTWeightsMeta)> {
    if file.task() != TaskKind::World {
        return Err(WorldError::Invalid(format!("expected folo.task = `world`, found `{}`", file.task())));
    }
    let cm = file
        .as_custom_metadata()
        .ok_or_else(|| WorldError::Invalid("DiT world .folo file is missing CustomMetadata".into()))?;
    let meta: DiTWeightsMeta = cm.parse_config()?;
    meta.validate()?;
    let model = DiTWorldModel::new(meta.dit.clone(), &mut Rng::seed(0))?;
    file.load_for_inference(&model)?;
    model.eval();
    Ok((model, meta))
}

/// Load a [`DiTWorldModel`] from a `.folo` weights file into eval mode with strict metadata validation.
#[cfg(test)]
pub fn load_dit_weights(path: impl AsRef<Path>) -> Result<(DiTWorldModel, DiTWeightsMeta)> {
    let file = FoloFile::open(path)?;
    load_dit_weights_from_file(&file)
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
    pub trained_game: Option<String>,
    pub vae_fingerprint: Option<String>,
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

/// Verify that a loaded checkpoint matches the requested game name and full [`ActionSpace`].
pub fn validate_model_matches_game(
    game_name: &str,
    env_space: &ActionSpace,
    model: &impl WorldModel,
    info: &LoadedModelInfo,
) -> Result<()> {
    if let Some(ref trained) = info.trained_game
        && !trained.eq_ignore_ascii_case(game_name)
    {
        return Err(WorldError::Invalid(format!(
            "loaded model was trained on game `{trained}`, not `{game_name}` (pass `--game {trained}`)"
        )));
    }
    if let Some(ref saved_space) = info.action_space
        && saved_space != env_space
    {
        return Err(WorldError::Invalid(format!(
            "game `{game_name}` action space {env_space:?} does not match saved model action space {saved_space:?}"
        )));
    }
    let env_cfg = WorldActionConfig::from_action_space(env_space)?;
    if env_cfg != model.config().action {
        return Err(WorldError::Invalid(format!(
            "game `{game_name}` action config {env_cfg:?} does not match loaded model action config {:?}",
            model.config().action
        )));
    }
    Ok(())
}

fn discover_vae_path(
    model_path: &Path,
    explicit_vae: Option<&Path>,
    hinted_filename: Option<&str>,
) -> Result<PathBuf> {
    if let Some(p) = explicit_vae {
        return Ok(p.to_path_buf());
    }
    let parent = model_path.parent().unwrap_or_else(|| Path::new("."));
    if let Some(name) = hinted_filename
        && !name.is_empty()
        && !name.contains('/')
        && !name.contains('\\')
        && !name.contains("..")
    {
        let hinted = parent.join(name);
        if hinted.exists() {
            return Ok(hinted);
        }
    }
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

fn load_and_verify_vae(
    vae_path: &Path,
    expected_fp: Option<&str>,
    device: Device,
    dtype: DType,
) -> Result<(WorldVae, String)> {
    let (mut vae, _) = load_world_vae(vae_path)?;
    let actual_fp = compute_vae_fingerprint(&vae)?;
    if let Some(want) = expected_fp
        && actual_fp != want
    {
        return Err(WorldError::Invalid(format!(
            "WorldVae `{}` fingerprint `{actual_fp}` does not match model's paired VAE fingerprint `{want}`",
            vae_path.display()
        )));
    }
    if vae.weight_dtype() != dtype {
        vae.to_dtype(dtype)?;
    }
    if vae.device() != device {
        vae.to_device(device)?;
    }
    vae.eval();
    Ok((vae, actual_fp))
}

#[derive(Deserialize)]
struct FamilyProbe {
    family: String,
}

/// Load any UNet or DiT world model `.folo` file (pixel or latent), auto-discovering and verifying
/// its paired `WorldVae` when `latent_space == true`, and move it onto `device` in eval mode.
pub fn load_any_world_model(
    model_path: &Path,
    vae_path: Option<&Path>,
    device: Device,
) -> Result<(LoadedWorldModel, LoadedModelInfo)> {
    // Read the `.folo` file once so metadata and tensor weights always come from the same snapshot.
    let bytes = std::fs::read(model_path)?;
    let file = FoloFile::from_bytes(bytes.clone())?;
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
    let trained_game =
        cm.metrics.as_ref().and_then(|m| m.get("game")).and_then(|v| v.as_str()).map(String::from);
    let expected_vae_fp =
        cm.metrics.as_ref().and_then(|m| m.get("vae_fingerprint")).and_then(|v| v.as_str()).map(String::from);
    let hinted_vae_file =
        cm.metrics.as_ref().and_then(|m| m.get("vae_file")).and_then(|v| v.as_str()).map(String::from);
    let probe: FamilyProbe = cm.parse_config()?;

    match probe.family.as_str() {
        WORLD_FAMILY => {
            let (mut unet, meta) = load_world_weights_from_bytes(bytes)?;
            if unet.device() != device {
                unet.to_device(device)?;
            }
            unet.eval();
            let cfg = unet.config().clone();
            let mode = if cfg.latent_space { ModelMode::Latent } else { ModelMode::Pixel };
            let (loaded, loaded_vae_fp) = if cfg.latent_space {
                let vp = discover_vae_path(model_path, vae_path, hinted_vae_file.as_deref())?;
                let (vae, actual_fp) =
                    load_and_verify_vae(&vp, expected_vae_fp.as_deref(), device, unet.weight_dtype())?;
                (LoadedWorldModel::LatentUnet(LatentFlowWorldModel::new(unet, vae)?), Some(actual_fp))
            } else {
                (LoadedWorldModel::PixelUnet(unet), None)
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
                trained_game,
                vae_fingerprint: loaded_vae_fp,
            };
            Ok((loaded, info))
        }
        DIT_WORLD_FAMILY => {
            let (mut dit, meta) = load_dit_weights_from_file(&file)?;
            if dit.device() != device {
                dit.to_device(device)?;
            }
            dit.eval();
            let cfg = dit.config().clone();
            let mode = if cfg.latent_space { ModelMode::Latent } else { ModelMode::Pixel };
            let (loaded, loaded_vae_fp) = if cfg.latent_space {
                let vp = discover_vae_path(model_path, vae_path, hinted_vae_file.as_deref())?;
                let (vae, actual_fp) =
                    load_and_verify_vae(&vp, expected_vae_fp.as_deref(), device, dit.weight_dtype())?;
                (LoadedWorldModel::LatentDit(LatentDiTWorldModel::new(dit, vae)?), Some(actual_fp))
            } else {
                (LoadedWorldModel::PixelDit(dit), None)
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
                trained_game,
                vae_fingerprint: loaded_vae_fp,
            };
            Ok((loaded, info))
        }
        other => Err(WorldError::Invalid(format!(
            "unsupported world model family `{other}` (expected `{WORLD_FAMILY}` or `{DIT_WORLD_FAMILY}`)"
        ))),
    }
}
