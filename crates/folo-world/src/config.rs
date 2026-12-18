//! World-model scale presets, action-space descriptors, and validated model configuration.

use std::fmt;
use std::str::FromStr;

use folo_api::{WorldActionSpace, WorldArch};
use folo_data::world::ActionSpace;
use serde::{Deserialize, Serialize};

use crate::error::{
    Result, WorldError, check_divisible_hw, check_pos_usize, check_range_usize, check_unit_f32,
};

/// Architecture hyperparameters for one [`WorldScale`] preset.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct WorldScaleSpec {
    /// Channel widths across the 4 UNet levels (`H`, `H/2`, `H/4`, `H/8`).
    pub channels: [usize; 4],
    /// Residual blocks per UNet level (encoder and decoder).
    pub blocks_per_level: usize,
    /// Number of 2-D spatial self-attention blocks in the bottleneck (`H/8`).
    pub attn_layers: usize,
    /// Number of attention heads in bottleneck self-attention.
    pub attn_heads: usize,
    /// Sinusoidal embedding width for flow time `t` and context noise `tau`.
    pub time_dim: usize,
    /// Conditioning vector dimension passed to AdaGN (`FiLM`) and optional reward/done head.
    pub cond_dim: usize,
    /// Number of groups in [`folo_nn::GroupNorm`].
    pub groups: usize,
}

/// Named capacity scales for [`crate::FlowWorldModel`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum WorldScale {
    /// Compact deterministic scale for unit tests and fast CPU CI convergence checks.
    #[serde(rename = "folo-world-tiny")]
    TinyTest,
    /// Nano interactive world model (`folo-world-n`).
    #[default]
    #[serde(rename = "folo-world-n")]
    Nano,
    /// Small world model (`folo-world-s`).
    #[serde(rename = "folo-world-s")]
    Small,
    /// Medium world model (`folo-world-m`).
    #[serde(rename = "folo-world-m")]
    Medium,
}

impl WorldScale {
    /// Canonical architecture name (also used in `.folo` `folo.arch`).
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::TinyTest => "folo-world-tiny",
            Self::Nano => "folo-world-n",
            Self::Small => "folo-world-s",
            Self::Medium => "folo-world-m",
        }
    }

    /// Parse a scale name (`"tiny"`, `"folo-world-tiny"`, `"n"`, `"folo-world-n"`, etc.).
    pub fn parse(s: &str) -> Result<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "tiny" | "tiny_test" | "tiny-test" | "folo-world-tiny" => Ok(Self::TinyTest),
            "n" | "nano" | "folo-world-n" => Ok(Self::Nano),
            "s" | "small" | "folo-world-s" => Ok(Self::Small),
            "m" | "medium" | "folo-world-m" => Ok(Self::Medium),
            other => Err(WorldError::Invalid(format!(
                "unknown world scale `{other}` (expected folo-world-tiny, folo-world-n, folo-world-s, or folo-world-m)"
            ))),
        }
    }

    /// Convert from the wire [`WorldArch`] enum.
    pub fn from_arch(arch: WorldArch) -> Result<Self> {
        match arch {
            WorldArch::FoloWorldN => Ok(Self::Nano),
            WorldArch::FoloWorldS => Ok(Self::Small),
            WorldArch::FoloWorldM => Ok(Self::Medium),
            WorldArch::Unknown => Err(WorldError::Invalid("unsupported WorldArch::Unknown".into())),
        }
    }

    /// Convert to the wire [`WorldArch`] enum (`None` for [`WorldScale::TinyTest`]).
    pub const fn to_arch(self) -> Option<WorldArch> {
        match self {
            Self::TinyTest => None,
            Self::Nano => Some(WorldArch::FoloWorldN),
            Self::Small => Some(WorldArch::FoloWorldS),
            Self::Medium => Some(WorldArch::FoloWorldM),
        }
    }

    /// Exact architectural hyperparameters for this scale (current [`crate::WORLD_FORMAT_SPEC`]).
    pub const fn spec(self) -> WorldScaleSpec {
        self.spec_for_format(crate::io::WORLD_FORMAT_SPEC)
    }

    /// Exact architectural hyperparameters for this scale at a given `.folo` world format `spec`
    /// (`1` = legacy `[32, 64, 128, 256]` Nano channels; `2`/`3` = `[64, 96, 128, 192]` Nano channels).
    pub const fn spec_for_format(self, format_spec: u32) -> WorldScaleSpec {
        match self {
            Self::TinyTest => WorldScaleSpec {
                channels: [16, 32, 64, 64],
                blocks_per_level: 1,
                attn_layers: 1,
                attn_heads: 2,
                time_dim: 32,
                cond_dim: 64,
                groups: 4,
            },
            Self::Nano => WorldScaleSpec {
                channels: if format_spec == crate::io::WORLD_FORMAT_SPEC_V1 {
                    [32, 64, 128, 256]
                } else {
                    [64, 96, 128, 192]
                },
                blocks_per_level: 1,
                attn_layers: 1,
                attn_heads: 4,
                time_dim: 64,
                cond_dim: 128,
                groups: 8,
            },
            Self::Small => WorldScaleSpec {
                channels: [64, 128, 192, 256],
                blocks_per_level: 2,
                attn_layers: 1,
                attn_heads: 4,
                time_dim: 128,
                cond_dim: 256,
                groups: 8,
            },
            Self::Medium => WorldScaleSpec {
                channels: [96, 192, 256, 384],
                blocks_per_level: 2,
                attn_layers: 2,
                attn_heads: 6,
                time_dim: 128,
                cond_dim: 384,
                groups: 8,
            },
        }
    }
}

impl fmt::Display for WorldScale {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for WorldScale {
    type Err = WorldError;

    fn from_str(s: &str) -> Result<Self> {
        Self::parse(s)
    }
}

/// Action conditioning interface of a world model.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum WorldActionConfig {
    /// Discrete actions in `0..num_actions` (an extra null token at index `num_actions` supports CFG).
    Discrete {
        /// Number of valid discrete actions (`>= 1`).
        num_actions: usize,
    },
    /// Continuous action vectors of fixed dimension `dim` (an extra trailing conditioning flag `1.0` real /
    /// `0.0` null keeps genuine zero actions distinct from CFG dropout).
    Continuous {
        /// Continuous action dimension (`>= 1`).
        dim: usize,
    },
}

impl WorldActionConfig {
    /// Build a [`WorldActionConfig`] from a `folo-data` [`ActionSpace`].
    pub fn from_action_space(space: &ActionSpace) -> Result<Self> {
        space.validate()?;
        Ok(match space {
            ActionSpace::Discrete { names } => Self::Discrete { num_actions: names.len() },
            ActionSpace::Continuous { dim, .. } => Self::Continuous { dim: *dim },
        })
    }

    /// Build a [`WorldActionConfig`] from a `folo-api` [`WorldActionSpace`].
    pub fn from_api_action_space(space: &WorldActionSpace) -> Result<Self> {
        match space {
            WorldActionSpace::Discrete { names } if !names.is_empty() => {
                Ok(Self::Discrete { num_actions: names.len() })
            }
            WorldActionSpace::Continuous { dim, .. } if *dim > 0 => {
                Ok(Self::Continuous { dim: *dim as usize })
            }
            _ => Err(WorldError::Invalid(format!("invalid or unknown WorldActionSpace: {space:?}"))),
        }
    }

    /// Validate that the action cardinality / dimension is positive.
    pub fn validate(&self) -> Result<()> {
        match self {
            Self::Discrete { num_actions } if *num_actions > 0 => Ok(()),
            Self::Continuous { dim } if *dim > 0 => Ok(()),
            Self::Discrete { .. } => {
                Err(WorldError::Invalid("Discrete action config requires num_actions >= 1".into()))
            }
            Self::Continuous { .. } => {
                Err(WorldError::Invalid("Continuous action config requires dim >= 1".into()))
            }
        }
    }

    /// True if discrete actions are configured.
    pub const fn is_discrete(&self) -> bool {
        matches!(self, Self::Discrete { .. })
    }

    /// True if continuous actions are configured.
    pub const fn is_continuous(&self) -> bool {
        matches!(self, Self::Continuous { .. })
    }

    /// Number of discrete actions, or dimension of continuous action vectors.
    pub const fn size(&self) -> usize {
        match self {
            Self::Discrete { num_actions } => *num_actions,
            Self::Continuous { dim } => *dim,
        }
    }
}

/// Default per-frame channel count (`3` RGB channels for pixel-space world models).
const fn default_latent_channels() -> usize {
    3
}

fn is_default_latent_channels(c: &usize) -> bool {
    *c == 3
}

pub(crate) fn is_false(b: &bool) -> bool {
    !*b
}

fn is_zero_usize(v: &usize) -> bool {
    *v == 0
}

/// Upper bound on opt-in recurrent spatial memory width (`WorldModelConfig::memory_channels`).
///
/// Caps the memory cell parameter budget so malformed `.folo` metadata cannot overflow allocation
/// arithmetic or exhaust memory before weight validation.
pub(crate) const MAX_MEMORY_CHANNELS: usize = 512;

/// Recurrent bottleneck memory architecture when [`WorldModelConfig::memory_channels`] `> 0`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MemoryKind {
    /// 2-D convolutional GRU ([`crate::SpatialMemoryCell`], default).
    #[default]
    ConvGru,
    /// Matrix-valued Gated DeltaNet + Titans/MIRAS associative spatial memory
    /// ([`crate::DeltaMemoryCell`]).
    DeltaNet,
}

impl MemoryKind {
    /// True if `self` is the default [`Self::ConvGru`] mode (used to omit the field on serde).
    pub const fn is_default(&self) -> bool {
        matches!(self, Self::ConvGru)
    }
}

/// Complete serialisable configuration of [`crate::FlowWorldModel`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct WorldModelConfig {
    /// Capacity preset (`TinyTest`, `Nano`, `Small`, `Medium`).
    pub scale: WorldScale,
    /// Number of past context frames `L >= 1` concatenated along channels.
    pub context_len: usize,
    /// Nominal frame `[width, height]` in pixels (each `>= 8` and divisible by 8).
    pub image_size: [u32; 2],
    /// Action conditioning specification.
    pub action: WorldActionConfig,
    /// Enable the auxiliary symlog reward and 2-class terminal (`done`) head on the bottleneck.
    pub predict_reward_done: bool,
    /// Maximum context noise level `tau_max` in `[0.0, 1.0]` used during training.
    pub max_context_noise: f32,
    /// Maximum spatial bottleneck grid size (`max(H/8, W/8)`) precomputed in [`folo_nn::RoPE2d`].
    pub max_grid_hw: usize,
    /// Enable activation checkpointing across UNet residual & bottleneck attention blocks during training.
    pub grad_checkpoint: bool,
    /// Channels per frame in the model's operating space (`3` for pixel-space RGB models; `C_z >= 1`
    /// for latent-space models paired with a [`crate::SpatialCodec`]).
    #[serde(default = "default_latent_channels", skip_serializing_if = "is_default_latent_channels")]
    pub latent_channels: usize,
    /// Explicit marker indicating this backbone operates in a [`crate::SpatialCodec`] latent space
    /// rather than RGB pixel space (`false` for legacy / pixel-space models; must be `true` whenever
    /// paired with [`crate::LatentFlowWorldModel`] or when `latent_channels != 3`).
    #[serde(default, skip_serializing_if = "is_false")]
    pub latent_space: bool,
    /// Recurrent spatial bottleneck memory channels (`0` = stateless Markov; e.g. `16`, `32`, or `64`
    /// enables a recurrent bottleneck memory cell selected by [`Self::memory_kind`]).
    #[serde(default, skip_serializing_if = "is_zero_usize")]
    pub memory_channels: usize,
    /// Recurrent bottleneck memory architecture used when [`Self::memory_channels`] `> 0`
    /// (`ConvGru` default; omitted on serialisation when default for full `.folo` compatibility).
    #[serde(default, skip_serializing_if = "MemoryKind::is_default")]
    pub memory_kind: MemoryKind,
}

impl Default for WorldModelConfig {
    fn default() -> Self {
        Self {
            scale: WorldScale::Nano,
            context_len: 4,
            image_size: [64, 64],
            action: WorldActionConfig::Discrete { num_actions: 9 },
            predict_reward_done: false,
            max_context_noise: 0.7,
            max_grid_hw: 32,
            grad_checkpoint: false,
            latent_channels: default_latent_channels(),
            latent_space: false,
            memory_channels: 0,
            memory_kind: MemoryKind::ConvGru,
        }
    }
}

impl WorldModelConfig {
    /// Construct a configuration for `scale`, `image_size`, `context_len`, and `action`.
    pub fn new(
        scale: WorldScale,
        image_size: [u32; 2],
        context_len: usize,
        action: WorldActionConfig,
    ) -> Self {
        let min_grid = ((image_size[0].max(image_size[1]) as usize) / 8).max(8);
        Self { scale, context_len, image_size, action, max_grid_hw: min_grid.max(32), ..Self::default() }
    }

    /// Enable or disable the auxiliary symlog reward & done head.
    pub fn with_reward_done(mut self, on: bool) -> Self {
        self.predict_reward_done = on;
        self
    }

    /// Enable or disable activation checkpointing during training.
    pub fn with_grad_checkpoint(mut self, on: bool) -> Self {
        self.grad_checkpoint = on;
        self
    }

    /// Set the recurrent spatial bottleneck memory channel count (`0` disables recurrent memory).
    pub fn with_memory_channels(mut self, channels: usize) -> Self {
        self.memory_channels = channels;
        self
    }

    /// Select the recurrent bottleneck memory architecture ([`MemoryKind::ConvGru`] or
    /// [`MemoryKind::DeltaNet`]). Requires `memory_channels > 0` when non-default.
    pub fn with_memory_kind(mut self, kind: MemoryKind) -> Self {
        self.memory_kind = kind;
        self
    }

    /// Set the maximum context noise level `tau_max` in `[0.0, 1.0]`.
    pub fn with_max_context_noise(mut self, tau_max: f32) -> Self {
        self.max_context_noise = tau_max;
        self
    }

    /// Set the precomputed 2-D RoPE maximum bottleneck grid side.
    pub fn with_max_grid_hw(mut self, max_grid_hw: usize) -> Self {
        self.max_grid_hw = max_grid_hw;
        self
    }

    /// Configure this model to operate in a [`crate::SpatialCodec`] latent space with `latent_channels`
    /// channels per frame (`sets latent_space = true` so rollout engines require a paired codec even when
    /// `latent_channels == 3`).
    pub fn with_latent_channels(mut self, latent_channels: usize) -> Self {
        self.latent_channels = latent_channels;
        self.latent_space = true;
        self
    }

    /// Explicitly mark whether this model operates in a [`crate::SpatialCodec`] latent space.
    pub fn with_latent_space(mut self, on: bool) -> Self {
        self.latent_space = on;
        self
    }

    /// True if `self` and `other` define identical architecture, tensors, and conditioning (ignoring the
    /// runtime-only `grad_checkpoint` toggle).
    pub fn same_architecture(&self, other: &Self) -> bool {
        self.scale == other.scale
            && self.context_len == other.context_len
            && self.image_size == other.image_size
            && self.action == other.action
            && self.predict_reward_done == other.predict_reward_done
            && self.max_context_noise.to_bits() == other.max_context_noise.to_bits()
            && self.max_grid_hw == other.max_grid_hw
            && self.latent_channels == other.latent_channels
            && self.latent_space == other.latent_space
            && self.memory_channels == other.memory_channels
            && self.memory_kind == other.memory_kind
    }

    /// Validate all configuration invariants.
    pub fn validate(&self) -> Result<()> {
        const MAX_LATENT_CHANNELS: usize = 512;
        check_pos_usize(self.context_len, "context_len")?;
        check_range_usize(self.latent_channels, 1, MAX_LATENT_CHANNELS, "latent_channels")?;
        if self.context_len.checked_add(1).and_then(|n| n.checked_mul(self.latent_channels)).is_none() {
            return Err(WorldError::Invalid("WorldModelConfig: in_channels overflows usize".into()));
        }
        if self.latent_channels != 3 && !self.latent_space {
            return Err(WorldError::Invalid(format!(
                "WorldModelConfig: latent_channels={} != 3 requires latent_space=true",
                self.latent_channels
            )));
        }
        check_divisible_hw(self.image_size, 8, "image_size")?;
        self.action.validate()?;
        check_unit_f32(self.max_context_noise, "max_context_noise")?;
        let [w, h] = self.image_size;
        let need_grid = (w.max(h) as usize) / 8;
        if self.max_grid_hw < need_grid {
            return Err(WorldError::Invalid(format!(
                "max_grid_hw ({}) must be >= max(W, H) / 8 ({need_grid})",
                self.max_grid_hw
            )));
        }
        let spec = self.scale.spec();
        if spec.channels[3] == 0
            || spec.attn_heads == 0
            || !spec.channels[3].is_multiple_of(spec.attn_heads)
            || !(spec.channels[3] / spec.attn_heads).is_multiple_of(4)
        {
            return Err(WorldError::Invalid(format!(
                "scale {:?} bottleneck head_dim must be divisible by 4 for RoPE2d",
                self.scale
            )));
        }
        if self.memory_channels > 0 {
            let group_align = spec.groups.min(self.memory_channels);
            if self.memory_channels < 4
                || self.memory_channels > MAX_MEMORY_CHANNELS
                || !self.memory_channels.is_multiple_of(4)
                || !self.memory_channels.is_multiple_of(group_align)
            {
                let rule = if spec.groups <= 4 {
                    "0 or a multiple of 4".into()
                } else {
                    format!("0, 4, or a multiple of {}", spec.groups)
                };
                return Err(WorldError::Invalid(format!(
                    "memory_channels must be {rule} in 4..={MAX_MEMORY_CHANNELS} for scale {:?}, got {}",
                    self.scale, self.memory_channels
                )));
            }
        } else if self.memory_kind != MemoryKind::ConvGru {
            return Err(WorldError::Invalid(format!(
                "WorldModelConfig: memory_kind={:?} requires memory_channels > 0 (got 0)",
                self.memory_kind
            )));
        }
        Ok(())
    }

    /// Total input channels fed into the UNet stem (`latent_channels * (1 + context_len)`).
    pub const fn in_channels(&self) -> usize {
        self.latent_channels * (1 + self.context_len)
    }

    /// Context tensor channel count (`latent_channels * context_len`).
    pub const fn context_channels(&self) -> usize {
        self.latent_channels * self.context_len
    }
}
