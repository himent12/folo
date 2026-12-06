//! CLI enum choices and shared sampling/planner option structs for `world-game-player`.

use folo_world::{DiTScale, OdeSolver, Result, SampleConfig, TimeSchedule, WorldError, WorldScale};
use serde::{Deserialize, Serialize};

/// Spatial representation mode.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ModelMode {
    #[default]
    Pixel,
    Latent,
}

impl ModelMode {
    pub fn parse(s: &str) -> Result<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "pixel" | "rgb" => Ok(Self::Pixel),
            "latent" | "vae" => Ok(Self::Latent),
            other => Err(WorldError::Invalid(format!("unknown --mode `{other}` (expected pixel or latent)"))),
        }
    }

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Pixel => "pixel",
            Self::Latent => "latent",
        }
    }
}

/// Flow-matching world model backbone architecture.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Backbone {
    #[default]
    Unet,
    Dit,
}

impl Backbone {
    pub fn parse(s: &str) -> Result<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "unet" | "flow" => Ok(Self::Unet),
            "dit" | "transformer" => Ok(Self::Dit),
            other => Err(WorldError::Invalid(format!("unknown --backbone `{other}` (expected unet or dit)"))),
        }
    }

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Unet => "unet",
            Self::Dit => "dit",
        }
    }
}

/// Capacity scale preset shared across UNet and DiT backbones.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ModelSize {
    Tiny,
    #[default]
    Nano,
    Small,
    Medium,
}

impl ModelSize {
    pub fn parse(s: &str) -> Result<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "tiny" | "tiny-test" | "tiny_test" | "t" => Ok(Self::Tiny),
            "n" | "nano" => Ok(Self::Nano),
            "s" | "small" => Ok(Self::Small),
            "m" | "medium" => Ok(Self::Medium),
            other => {
                Err(WorldError::Invalid(format!("unknown --size `{other}` (expected tiny, n, s, or m)")))
            }
        }
    }

    pub const fn to_world_scale(self) -> WorldScale {
        match self {
            Self::Tiny => WorldScale::TinyTest,
            Self::Nano => WorldScale::Nano,
            Self::Small => WorldScale::Small,
            Self::Medium => WorldScale::Medium,
        }
    }

    pub const fn to_dit_scale(self) -> DiTScale {
        match self {
            Self::Tiny => DiTScale::TinyTest,
            Self::Nano => DiTScale::Nano,
            Self::Small => DiTScale::Small,
            Self::Medium => DiTScale::Medium,
        }
    }

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Tiny => "tiny",
            Self::Nano => "n",
            Self::Small => "s",
            Self::Medium => "m",
        }
    }
}

/// Execution device selector.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum DeviceChoice {
    #[default]
    Auto,
    Cpu,
    Gpu,
}

impl DeviceChoice {
    pub fn parse(s: &str) -> Result<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "auto" => Ok(Self::Auto),
            "cpu" => Ok(Self::Cpu),
            "gpu" | "wgpu" => Ok(Self::Gpu),
            other => {
                Err(WorldError::Invalid(format!("unknown --device `{other}` (expected auto, cpu, or gpu)")))
            }
        }
    }
}

/// MPC planner selector.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PlannerChoice {
    #[default]
    Auto,
    Exhaustive,
    BeamSearch,
    Cem,
    Mppi,
}

impl PlannerChoice {
    pub fn parse(s: &str) -> Result<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "auto" => Ok(Self::Auto),
            "exhaustive" => Ok(Self::Exhaustive),
            "beam" | "beam_search" | "beam-search" => Ok(Self::BeamSearch),
            "cem" => Ok(Self::Cem),
            "mppi" => Ok(Self::Mppi),
            other => Err(WorldError::Invalid(format!(
                "unknown --planner `{other}` (expected auto, exhaustive, beam, cem, or mppi)"
            ))),
        }
    }
}

/// Action source during pure neural `dream` mode.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum DreamControl {
    #[default]
    Mpc,
    Scripted,
    Random,
}

impl DreamControl {
    pub fn parse(s: &str) -> Result<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "mpc" | "planner" => Ok(Self::Mpc),
            "scripted" | "pattern" => Ok(Self::Scripted),
            "random" => Ok(Self::Random),
            other => Err(WorldError::Invalid(format!(
                "unknown --control `{other}` (expected mpc, scripted, or random)"
            ))),
        }
    }

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Mpc => "mpc",
            Self::Scripted => "scripted",
            Self::Random => "random",
        }
    }
}

/// Shared ODE sampling overrides for `play`, `dream`, and `demo`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SamplingArgs {
    pub solver: OdeSolver,
    pub ode_steps: usize,
    pub cfg_scale: f32,
    pub cfg_rescale: f32,
    pub deterministic_init: bool,
    pub schedule: TimeSchedule,
}

impl Default for SamplingArgs {
    fn default() -> Self {
        Self {
            solver: OdeSolver::Euler,
            ode_steps: 2,
            cfg_scale: 1.0,
            cfg_rescale: 0.0,
            deterministic_init: false,
            schedule: TimeSchedule::Uniform,
        }
    }
}

impl SamplingArgs {
    pub fn to_sample_config(self) -> Result<SampleConfig> {
        let cfg = SampleConfig::new(self.solver, self.ode_steps)
            .with_cfg_scale(self.cfg_scale)
            .with_cfg_rescale(self.cfg_rescale)
            .with_deterministic_init(self.deterministic_init)
            .with_schedule(self.schedule);
        cfg.validate()?;
        Ok(cfg)
    }
}

/// Shared MPC planner overrides for `play`, `dream`, and `demo`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PlannerArgs {
    pub planner: PlannerChoice,
    pub horizon: Option<usize>,
    pub branches: Option<usize>,
    pub beam_width: Option<usize>,
    pub iterations: Option<usize>,
    pub discount: f32,
    pub terminal_penalty: Option<f32>,
}

impl Default for PlannerArgs {
    fn default() -> Self {
        Self {
            planner: PlannerChoice::Auto,
            horizon: None,
            branches: None,
            beam_width: None,
            iterations: None,
            discount: 0.99,
            terminal_penalty: None,
        }
    }
}
