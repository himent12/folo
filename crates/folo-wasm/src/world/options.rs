//! Configuration, metadata, and step-output types for [`super::WorldRuntime`].

use std::fmt;

use folo_data::world::ActionSpace;
use folo_world::{OdeSolver, SampleConfig};
use serde::{Deserialize, Serialize};

use crate::detector::{Backend, BackendChoice};

/// Requested precision for [`super::WorldRuntime::load`] (`WorldLoadOptions.precision`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum WorldPrecisionChoice {
    /// Automatic precision (`f32` default across CPU and WebGPU).
    #[default]
    Auto,
    /// `f16` weights and activations on WebGPU when `shader-f16` is available (falls back to `f32` elsewhere).
    F16,
    /// `f32` weights and activations on every backend.
    F32,
}

impl WorldPrecisionChoice {
    /// `"auto"`, `"f16"`, or `"f32"`.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::F16 => "f16",
            Self::F32 => "f32",
        }
    }
}

impl fmt::Display for WorldPrecisionChoice {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Active numeric precision reported by [`WorldInfo::precision`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum WorldPrecision {
    /// `f32` weights and activations.
    #[default]
    F32,
    /// `f16` weights and activations on WebGPU (`shader-f16`).
    F16,
}

impl WorldPrecision {
    /// `"f32"` or `"f16"`.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::F32 => "f32",
            Self::F16 => "f16",
        }
    }
}

impl fmt::Display for WorldPrecision {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Options of [`super::WorldRuntime::load`] (JS: `WorldLoadOptions`; camelCase, unknown fields ignored).
#[derive(Clone, Debug, Default, PartialEq, Eq, Deserialize)]
#[serde(default, rename_all = "camelCase")]
pub struct WorldLoadOptions {
    /// `auto` (default), `webgpu`, or `cpu`.
    pub backend: BackendChoice,
    /// `auto` (default), `f16`, or `f32`. Requesting `f16` casts model weights and rollout tensors to `f16`
    /// on WebGPU when `shader-f16` is available, falling back to `f32` otherwise.
    pub precision: WorldPrecisionChoice,
    /// Optional default ODE solver override (`"euler"`, `"midpoint"`, or `"heun"`).
    pub solver: Option<OdeSolver>,
    /// Optional default ODE denoising step count override (`>= 1`).
    pub denoise_steps: Option<u32>,
    /// Optional initial Philox RNG seed (defaults to `0`).
    pub seed: Option<u64>,
}

impl WorldLoadOptions {
    /// Validate load options before touching the model or GPU.
    pub fn validate(&self) -> Result<(), String> {
        if let Some(0) = self.denoise_steps {
            return Err("denoiseSteps must be >= 1, got 0".into());
        }
        Ok(())
    }
}

/// Per-step or configuration override options (JS: `WorldStepOptions`; camelCase, unknown fields ignored).
#[derive(Clone, Debug, Default, PartialEq, Deserialize)]
#[serde(default, rename_all = "camelCase")]
pub struct WorldStepOptions {
    /// Optional ODE solver override (`"euler"`, `"midpoint"`, or `"heun"`).
    pub solver: Option<OdeSolver>,
    /// Optional denoising step count override (`>= 1`).
    pub denoise_steps: Option<u32>,
    /// Optional classifier-free guidance scale override (finite, `>= 0.0`; `1.0` disables CFG).
    pub cfg_scale: Option<f32>,
}

impl WorldStepOptions {
    /// Validate explicit option overrides.
    pub fn validate(&self) -> Result<(), String> {
        if let Some(0) = self.denoise_steps {
            return Err("denoiseSteps must be >= 1, got 0".into());
        }
        if let Some(scale) = self.cfg_scale
            && (!scale.is_finite() || scale < 0.0)
        {
            return Err(format!("cfgScale must be finite and >= 0, got {scale}"));
        }
        Ok(())
    }

    /// Overlay `self` onto `base` and validate the resulting [`SampleConfig`].
    pub fn apply_to(&self, base: &SampleConfig) -> Result<SampleConfig, String> {
        self.validate()?;
        let mut cfg = *base;
        if let Some(solver) = self.solver {
            cfg.solver = solver;
        }
        if let Some(steps) = self.denoise_steps {
            cfg.num_steps = steps as usize;
        }
        if let Some(scale) = self.cfg_scale {
            cfg.cfg_scale = scale;
        }
        cfg.validate().map_err(|e| e.to_string())?;
        Ok(cfg)
    }
}

/// Metadata and runtime diagnostics reported by [`super::WorldRuntime::info`] (JS: `WorldInfo`).
#[derive(Clone, Debug, PartialEq, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct WorldInfo {
    /// Model architecture scale, e.g. `"folo-world-n"` or `"folo-world-tiny"`.
    pub arch: String,
    /// Frame width in pixels.
    pub width: u32,
    /// Frame height in pixels.
    pub height: u32,
    /// Number of past context frames concatenated along channels.
    pub context_frames: usize,
    /// Whether the flow backbone operates in a paired `WorldVae` latent space (`false` for pixel-space models).
    pub latent_space: bool,
    /// Recurrent `SpatialMemoryCell` bottleneck memory channel width (`0` for stateless Markov models).
    pub memory_channels: usize,
    /// Active default ODE solver (`"euler"`, `"midpoint"`, or `"heun"`).
    pub default_solver: OdeSolver,
    /// Active default ODE denoising step count.
    pub default_denoise_steps: u32,
    /// Action space accepted by the model.
    pub action_space: ActionSpace,
    /// Whether the model predicts scalar step rewards.
    pub predict_reward: bool,
    /// Whether the model predicts episode termination (`done`).
    pub predict_done: bool,
    /// Total learnable parameter count (including paired `WorldVae` parameters when `latent_space` is `true`).
    pub params: usize,
    /// Backend in use (`"webgpu"` or `"cpu"`).
    pub backend: Backend,
    /// Active floating precision (`"f32"` or `"f16"`).
    pub precision: WorldPrecision,
    /// Device string (`"gpu:0"` or `"cpu"`).
    pub device: String,
    /// GPU adapter name when disclosed on WebGPU (`None` on CPU or when hidden by the browser).
    pub adapter: Option<String>,
    /// Reason `backend: "auto"` fell back to the CPU, if it did.
    pub fallback: Option<String>,
    /// Reason `precision: "f16"` fell back to `f32`, if it did.
    pub precision_fallback: Option<String>,
    /// Whether CPU kernels were compiled with wasm SIMD128.
    pub simd128: bool,
    /// CPU thread count (`1` on wasm32).
    pub threads: usize,
    /// Active built-in shadow environment name when seeded via `reset_env`, if any.
    pub shadow_env: Option<String>,
}

/// Output of one autoregressive world-model step ([`super::WorldRuntime::step_discrete`] /
/// [`super::WorldRuntime::step_continuous`]).
#[derive(Clone, Debug, PartialEq, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct WorldStepOutput {
    /// 1-based step index since the last reset.
    pub step: u64,
    /// Output frame width in pixels.
    pub width: u32,
    /// Output frame height in pixels.
    pub height: u32,
    /// Tight RGBA bytes (`width * height * 4`, alpha = 255), ready for HTML5 `<canvas>` `ImageData`.
    pub rgba: Vec<u8>,
    /// Predicted scalar reward (inverted from symlog), if the model has a reward head.
    pub reward: Option<f32>,
    /// Predicted episode termination flag, if the model has a done head.
    pub done: Option<bool>,
    /// End-to-end step wall time in milliseconds (including async GPU readback and RGBA packing).
    pub latency_ms: f64,
    /// Optional ground-truth RGBA frame from the shadow built-in environment (for Real vs Model split-screen).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub real_rgba: Option<Vec<u8>>,
    /// Optional ground-truth scalar reward from the shadow built-in environment.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub real_reward: Option<f32>,
    /// Optional ground-truth episode termination flag from the shadow built-in environment.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub real_done: Option<bool>,
}
