//! Scale presets (`OmniScale`, `OmniScaleSpec`) and validated model configuration (`OmniModelConfig`)
//! for `FoloOmniModel`.

use std::fmt;
use std::str::FromStr;

use folo_api::{OmniModelSummary, OmniScale as ApiOmniScale};
use folo_world::{WorldActionConfig, WorldModelConfig, WorldScale};
use serde::{Deserialize, Serialize};

use crate::error::{OmniError, Result};

/// Maximum recurrent spatial memory width (`memory_channels`), matching `folo-world`.
const MAX_MEMORY_CHANNELS: usize = 512;

/// Maximum per-frame latent channels (`latent_channels`), matching `folo-world`.
const MAX_LATENT_CHANNELS: usize = 512;

/// Maximum supported number of detection classes (`num_classes`).
pub const MAX_NUM_CLASSES: usize = 65_536;

/// Maximum supported DFL bins per box side (`reg_max`).
pub const MAX_REG_MAX: usize = 64;

/// Maximum supported temporal context length (`context_len`).
pub const MAX_CONTEXT_LEN: usize = 64;

/// Maximum precomputed 2-D RoPE bottleneck grid side (`max_grid_hw`).
pub const MAX_GRID_HW: usize = 4096;

/// Maximum discrete action count or continuous action dimension (`action.size()`).
pub const MAX_ACTION_SIZE: usize = 65_536;

/// Architecture hyperparameters for one [`OmniScale`] preset.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct OmniScaleSpec {
    /// Perception encoder pyramid widths `[s0, s1, s2, p3, p4, p5]` (strides `1, 2, 4, 8, 16, 32`).
    pub encoder: [usize; 6],
    /// PAN-FPN neck widths `[n3, n4, n5]` (strides `8, 16, 32`).
    pub neck: [usize; 3],
    /// Detection head box regression branch hidden width.
    pub c_box: usize,
    /// Detection head classification branch hidden width.
    pub c_cls: usize,
    /// 4-level dynamics UNet widths `[H, H/2, H/4, H/8]`.
    pub dynamics: [usize; 4],
    /// Residual blocks per stage / dynamics UNet level.
    pub blocks_per_level: usize,
    /// Number of 2-D RoPE self-attention blocks in the dynamics bottleneck (`H/8`).
    pub attn_layers: usize,
    /// Number of attention heads in `p5` and dynamics bottleneck self-attention.
    pub attn_heads: usize,
    /// Sinusoidal embedding width for flow time `t` and context noise `tau`.
    pub time_dim: usize,
    /// Conditioning vector width passed to AdaGN (`FiLM`), `ObjectPriorInjector`, and `OmniRewardDoneHead`.
    pub cond_dim: usize,
    /// Nominal group count for [`folo_nn::GroupNorm`].
    pub groups: usize,
}

/// Named capacity scales for [`crate::FoloOmniModel`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum OmniScale {
    /// Compact deterministic scale (< 1M params) for fast unit tests and CPU CI checks.
    #[serde(rename = "folo-omni-tiny")]
    TinyTest,
    /// Nano unified Vision-World model (`folo-omni-n`), tuned for high-FPS real-time execution.
    #[default]
    #[serde(rename = "folo-omni-n")]
    Nano,
    /// Small unified Vision-World model (`folo-omni-s`).
    #[serde(rename = "folo-omni-s")]
    Small,
    /// Medium unified Vision-World model (`folo-omni-m`).
    #[serde(rename = "folo-omni-m")]
    Medium,
}

impl OmniScale {
    /// All supported [`OmniScale`] variants in ascending capacity order.
    pub const ALL: [Self; 4] = [Self::TinyTest, Self::Nano, Self::Small, Self::Medium];

    /// Canonical architecture identifier (also written to `.folo` `folo.arch`).
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::TinyTest => "folo-omni-tiny",
            Self::Nano => "folo-omni-n",
            Self::Small => "folo-omni-s",
            Self::Medium => "folo-omni-m",
        }
    }

    /// Parse a scale string (`"tiny"`, `"folo-omni-tiny"`, `"n"`, `"nano"`, `"folo-omni-n"`, etc.).
    pub fn parse(s: &str) -> Result<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "tiny" | "tiny_test" | "tiny-test" | "folo-omni-tiny" => Ok(Self::TinyTest),
            "n" | "nano" | "folo-omni-n" => Ok(Self::Nano),
            "s" | "small" | "folo-omni-s" => Ok(Self::Small),
            "m" | "medium" | "folo-omni-m" => Ok(Self::Medium),
            other => Err(OmniError::Invalid(format!(
                "unknown omni scale `{other}` (expected folo-omni-tiny, folo-omni-n, folo-omni-s, or folo-omni-m)"
            ))),
        }
    }

    /// Convert from the wire [`folo_api::OmniScale`] enum.
    pub fn from_api_scale(scale: ApiOmniScale) -> Result<Self> {
        match scale {
            ApiOmniScale::Tiny => Ok(Self::TinyTest),
            ApiOmniScale::N => Ok(Self::Nano),
            ApiOmniScale::S => Ok(Self::Small),
            ApiOmniScale::M => Ok(Self::Medium),
            ApiOmniScale::Unknown => {
                Err(OmniError::Invalid("unsupported folo_api::OmniScale::Unknown".into()))
            }
        }
    }

    /// Convert to the wire [`folo_api::OmniScale`] enum.
    pub const fn to_api_scale(self) -> ApiOmniScale {
        match self {
            Self::TinyTest => ApiOmniScale::Tiny,
            Self::Nano => ApiOmniScale::N,
            Self::Small => ApiOmniScale::S,
            Self::Medium => ApiOmniScale::M,
        }
    }

    /// Matching [`WorldScale`] preset for [`folo_world::WorldModelConfig`] interop.
    pub const fn to_world_scale(self) -> WorldScale {
        match self {
            Self::TinyTest => WorldScale::TinyTest,
            Self::Nano => WorldScale::Nano,
            Self::Small => WorldScale::Small,
            Self::Medium => WorldScale::Medium,
        }
    }

    /// Exact architectural hyperparameters for this scale.
    pub const fn spec(self) -> OmniScaleSpec {
        match self {
            Self::TinyTest => OmniScaleSpec {
                encoder: [16, 24, 32, 48, 64, 64],
                neck: [48, 64, 64],
                c_box: 16,
                c_cls: 24,
                dynamics: [16, 32, 48, 64],
                blocks_per_level: 1,
                attn_layers: 1,
                attn_heads: 2,
                time_dim: 32,
                cond_dim: 64,
                groups: 4,
            },
            Self::Nano => OmniScaleSpec {
                encoder: [32, 48, 64, 96, 128, 192],
                neck: [96, 128, 192],
                c_box: 32,
                c_cls: 64,
                dynamics: [64, 96, 128, 192],
                blocks_per_level: 1,
                attn_layers: 1,
                attn_heads: 4,
                time_dim: 64,
                cond_dim: 128,
                groups: 8,
            },
            Self::Small => OmniScaleSpec {
                encoder: [48, 64, 96, 128, 192, 256],
                neck: [128, 192, 256],
                c_box: 32,
                c_cls: 64,
                dynamics: [64, 128, 192, 256],
                blocks_per_level: 2,
                attn_layers: 1,
                attn_heads: 4,
                time_dim: 128,
                cond_dim: 256,
                groups: 8,
            },
            Self::Medium => OmniScaleSpec {
                encoder: [64, 96, 128, 192, 256, 384],
                neck: [192, 256, 384],
                c_box: 48,
                c_cls: 96,
                dynamics: [96, 192, 256, 384],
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

impl fmt::Display for OmniScale {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for OmniScale {
    type Err = OmniError;

    fn from_str(s: &str) -> Result<Self> {
        Self::parse(s)
    }
}

const fn default_context_len() -> usize {
    4
}

const fn default_true() -> bool {
    true
}

const fn default_reg_max() -> usize {
    16
}

const fn default_latent_channels() -> usize {
    3
}

const fn default_latent_downsample() -> usize {
    1
}

const fn default_max_context_noise() -> f32 {
    0.15
}

const fn default_max_grid_hw() -> usize {
    64
}

fn is_default_latent_channels(v: &usize) -> bool {
    *v == 3
}

fn is_default_latent_downsample(v: &usize) -> bool {
    *v == 1
}

fn is_false(v: &bool) -> bool {
    !*v
}

fn is_zero_usize(v: &usize) -> bool {
    *v == 0
}

/// Complete serialisable configuration of [`crate::FoloOmniModel`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct OmniModelConfig {
    /// Model capacity preset (`TinyTest`, `Nano`, `Small`, `Medium`).
    pub scale: OmniScale,
    /// Nominal input/output frame resolution `[width, height]` in pixels.
    ///
    /// - Pixel mode (`latent_space = false`): both `width` and `height` must be `>= 32` and divisible by `32`.
    /// - Latent mode (`latent_space = true`): both must be divisible by `latent_downsample`, with latent
    ///   `width / latent_downsample` and `height / latent_downsample` each `>= 32` and divisible by `32`.
    pub image_size: [usize; 2],
    /// Number of object detection classes (`>= 1`).
    pub num_classes: usize,
    /// Optional human-readable class names (either empty or length `== num_classes`).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub class_names: Vec<String>,
    /// Number of past context frames `L >= 1` concatenated along channels.
    #[serde(default = "default_context_len")]
    pub context_len: usize,
    /// Action conditioning interface (discrete or continuous).
    pub action: WorldActionConfig,
    /// Recurrent spatial bottleneck memory channels (`0` disables `SpatialMemoryCell`).
    #[serde(default, skip_serializing_if = "is_zero_usize")]
    pub memory_channels: usize,
    /// Enable the auxiliary symlog reward and 2-class terminal (`done`) head.
    #[serde(default = "default_true")]
    pub predict_reward_done: bool,
    /// DFL bins per box side (`>= 2`, default `16`).
    #[serde(default = "default_reg_max")]
    pub reg_max: usize,
    /// Enable the separate geometric IoU localization-quality head branch (`Conv1x1: c_box -> 1`).
    #[serde(default = "default_true")]
    pub iou_head: bool,
    /// Enable the NMS-free one-to-one (`PeakSuppress`) classification head branch.
    #[serde(default, skip_serializing_if = "is_false")]
    pub o2o_head: bool,
    /// Enable Vision → World `ObjectPriorInjector` conditioning into the dynamics core.
    #[serde(default = "default_true")]
    pub object_prior: bool,
    /// Enable World → Vision `PredictiveFusionGate` blending world priors into neck features.
    #[serde(default = "default_true")]
    pub predictive_fusion: bool,
    /// Channels per frame in the model's operating space (`3` for RGB pixel mode, `C_z` in latent mode).
    #[serde(default = "default_latent_channels", skip_serializing_if = "is_default_latent_channels")]
    pub latent_channels: usize,
    /// Whether the model operates in a [`folo_world::SpatialCodec`] latent space (`true`) or pixel space (`false`).
    #[serde(default, skip_serializing_if = "is_false")]
    pub latent_space: bool,
    /// Spatial downsampling factor of the paired [`folo_world::SpatialCodec`] (`1` in pixel mode; e.g. `4` or `8` in latent mode).
    #[serde(default = "default_latent_downsample", skip_serializing_if = "is_default_latent_downsample")]
    pub latent_downsample: usize,
    /// Maximum context noise level `tau_max` in `[0.0, 1.0]` used during training.
    #[serde(default = "default_max_context_noise")]
    pub max_context_noise: f32,
    /// Enable activation checkpointing across residual and attention blocks during training.
    #[serde(default, skip_serializing_if = "is_false")]
    pub grad_checkpoint: bool,
    /// Maximum spatial bottleneck grid size (`max(H_op/8, W_op/8)`) precomputed in [`folo_nn::RoPE2d`].
    #[serde(default = "default_max_grid_hw")]
    pub max_grid_hw: usize,
}

impl Default for OmniModelConfig {
    fn default() -> Self {
        Self {
            scale: OmniScale::Nano,
            image_size: [64, 64],
            num_classes: 1,
            class_names: Vec::new(),
            context_len: default_context_len(),
            action: WorldActionConfig::Discrete { num_actions: 9 },
            memory_channels: 0,
            predict_reward_done: true,
            reg_max: default_reg_max(),
            iou_head: true,
            o2o_head: false,
            object_prior: true,
            predictive_fusion: true,
            latent_channels: default_latent_channels(),
            latent_space: false,
            latent_downsample: default_latent_downsample(),
            max_context_noise: default_max_context_noise(),
            grad_checkpoint: false,
            max_grid_hw: default_max_grid_hw(),
        }
    }
}

impl OmniModelConfig {
    /// Construct a pixel-space [`OmniModelConfig`] with sensible defaults.
    pub fn new(
        scale: OmniScale,
        image_size: [usize; 2],
        num_classes: usize,
        context_len: usize,
        action: WorldActionConfig,
    ) -> Self {
        let min_grid = (image_size[0].max(image_size[1]) / 8).max(8);
        Self {
            scale,
            image_size,
            num_classes,
            context_len,
            action,
            max_grid_hw: min_grid.max(default_max_grid_hw()),
            ..Self::default()
        }
    }

    /// Set class names (must match `num_classes` when non-empty).
    pub fn with_class_names(mut self, names: Vec<String>) -> Self {
        self.class_names = names;
        self
    }

    /// Set recurrent spatial bottleneck memory channels (`0` disables `SpatialMemoryCell`).
    pub fn with_memory_channels(mut self, channels: usize) -> Self {
        self.memory_channels = channels;
        self
    }

    /// Enable or disable the auxiliary symlog reward and 2-class done head.
    pub fn with_reward_done(mut self, on: bool) -> Self {
        self.predict_reward_done = on;
        self
    }

    /// Set DFL bins per side (`reg_max >= 2`).
    pub fn with_reg_max(mut self, reg_max: usize) -> Self {
        self.reg_max = reg_max;
        self
    }

    /// Enable or disable the separate geometric IoU quality head branch.
    pub fn with_iou_head(mut self, on: bool) -> Self {
        self.iou_head = on;
        self
    }

    /// Enable or disable the NMS-free `PeakSuppress` O2O classification branch.
    pub fn with_o2o_head(mut self, on: bool) -> Self {
        self.o2o_head = on;
        self
    }

    /// Enable or disable Vision → World `ObjectPriorInjector`.
    pub fn with_object_prior(mut self, on: bool) -> Self {
        self.object_prior = on;
        self
    }

    /// Enable or disable World → Vision `PredictiveFusionGate`.
    pub fn with_predictive_fusion(mut self, on: bool) -> Self {
        self.predictive_fusion = on;
        self
    }

    /// Configure latent-space operation paired with a [`folo_world::SpatialCodec`] of
    /// `(latent_channels, latent_downsample)`.
    pub fn with_latent(mut self, latent_channels: usize, latent_downsample: usize) -> Self {
        self.latent_space = true;
        self.latent_channels = latent_channels;
        self.latent_downsample = latent_downsample;
        self
    }

    /// Set maximum training context noise `tau_max` in `[0.0, 1.0]`.
    pub fn with_max_context_noise(mut self, tau_max: f32) -> Self {
        self.max_context_noise = tau_max;
        self
    }

    /// Enable or disable activation checkpointing.
    pub fn with_grad_checkpoint(mut self, on: bool) -> Self {
        self.grad_checkpoint = on;
        self
    }

    /// Set maximum precomputed 2-D RoPE bottleneck grid side.
    pub fn with_max_grid_hw(mut self, max_grid_hw: usize) -> Self {
        self.max_grid_hw = max_grid_hw;
        self
    }

    /// Effective spatial downsampling factor (`1` in pixel mode, `latent_downsample` in latent mode).
    pub const fn effective_downsample(&self) -> usize {
        if self.latent_space { self.latent_downsample } else { 1 }
    }

    /// Operating spatial resolution `[width, height]` fed into the encoder and dynamics core
    /// (`image_size` in pixel mode; `[w / latent_downsample, h / latent_downsample]` in latent mode).
    pub const fn operating_size(&self) -> [usize; 2] {
        let ds = self.effective_downsample();
        let w = match self.image_size[0].checked_div(ds) {
            Some(v) => v,
            None => 0,
        };
        let h = match self.image_size[1].checked_div(ds) {
            Some(v) => v,
            None => 0,
        };
        [w, h]
    }

    /// Effective detection head strides in input pixels (`[8 * ds, 16 * ds, 32 * ds]`).
    pub const fn detection_strides(&self) -> [u32; 3] {
        let ds = self.effective_downsample() as u32;
        [8 * ds, 16 * ds, 32 * ds]
    }

    /// Total input channels fed into the dynamics UNet stem (`latent_channels * (1 + context_len)`).
    pub const fn dynamics_in_channels(&self) -> usize {
        self.latent_channels * (1 + self.context_len)
    }

    /// Context tensor channel count (`latent_channels * context_len`).
    pub const fn context_channels(&self) -> usize {
        self.latent_channels * self.context_len
    }

    /// True if `self` and `other` define identical model weights and architecture (ignoring the
    /// runtime-only `grad_checkpoint` flag).
    pub fn same_architecture(&self, other: &Self) -> bool {
        self.scale == other.scale
            && self.image_size == other.image_size
            && self.num_classes == other.num_classes
            && self.class_names == other.class_names
            && self.context_len == other.context_len
            && self.action == other.action
            && self.memory_channels == other.memory_channels
            && self.predict_reward_done == other.predict_reward_done
            && self.reg_max == other.reg_max
            && self.iou_head == other.iou_head
            && self.o2o_head == other.o2o_head
            && self.object_prior == other.object_prior
            && self.predictive_fusion == other.predictive_fusion
            && self.latent_channels == other.latent_channels
            && self.latent_space == other.latent_space
            && self.latent_downsample == other.latent_downsample
            && self.max_context_noise.to_bits() == other.max_context_noise.to_bits()
            && self.max_grid_hw == other.max_grid_hw
    }

    /// Validate every architectural and numeric invariant.
    pub fn validate(&self) -> Result<()> {
        if self.num_classes == 0 || self.num_classes > MAX_NUM_CLASSES {
            return Err(OmniError::Invalid(format!(
                "OmniModelConfig: num_classes must be in 1..={MAX_NUM_CLASSES}, got {}",
                self.num_classes
            )));
        }
        if !self.class_names.is_empty() && self.class_names.len() != self.num_classes {
            return Err(OmniError::Invalid(format!(
                "OmniModelConfig: class_names length ({}) must be empty or match num_classes ({})",
                self.class_names.len(),
                self.num_classes
            )));
        }
        if self.context_len == 0 || self.context_len > MAX_CONTEXT_LEN {
            return Err(OmniError::Invalid(format!(
                "OmniModelConfig: context_len must be in 1..={MAX_CONTEXT_LEN}, got {}",
                self.context_len
            )));
        }
        if self.reg_max < 2 || self.reg_max > MAX_REG_MAX {
            return Err(OmniError::Invalid(format!(
                "OmniModelConfig: reg_max must be in 2..={MAX_REG_MAX}, got {}",
                self.reg_max
            )));
        }
        if self.latent_channels == 0 || self.latent_channels > MAX_LATENT_CHANNELS {
            return Err(OmniError::Invalid(format!(
                "OmniModelConfig: latent_channels must be in 1..={MAX_LATENT_CHANNELS}, got {}",
                self.latent_channels
            )));
        }
        if 4usize.checked_mul(self.reg_max).is_none() {
            return Err(OmniError::Invalid("OmniModelConfig: 4 * reg_max overflows usize".into()));
        }
        if self.context_len.checked_mul(self.latent_channels).is_none()
            || self.context_len.checked_add(1).and_then(|n| n.checked_mul(self.latent_channels)).is_none()
        {
            return Err(OmniError::Invalid("OmniModelConfig: dynamics_in_channels overflows usize".into()));
        }

        let [w, h] = self.image_size;
        if u32::try_from(w).is_err() || u32::try_from(h).is_err() {
            return Err(OmniError::Invalid(format!(
                "OmniModelConfig: image_size [{w}, {h}] exceeds u32::MAX"
            )));
        }
        if self.latent_space {
            if self.latent_downsample == 0 || u32::try_from(self.latent_downsample).is_err() {
                return Err(OmniError::Invalid(format!(
                    "OmniModelConfig: latent_downsample must be in 1..={}, got {}",
                    u32::MAX / 32,
                    self.latent_downsample
                )));
            }
            if 32usize.checked_mul(self.latent_downsample).and_then(|v| u32::try_from(v).ok()).is_none() {
                return Err(OmniError::Invalid(format!(
                    "OmniModelConfig: 32 * latent_downsample ({}) overflows u32",
                    self.latent_downsample
                )));
            }
            if !w.is_multiple_of(self.latent_downsample) || !h.is_multiple_of(self.latent_downsample) {
                return Err(OmniError::Invalid(format!(
                    "OmniModelConfig: image_size [{w}, {h}] must be divisible by latent_downsample {}",
                    self.latent_downsample
                )));
            }
            let (lw, lh) = (w / self.latent_downsample, h / self.latent_downsample);
            if lw < 32 || lh < 32 || !lw.is_multiple_of(32) || !lh.is_multiple_of(32) {
                return Err(OmniError::Invalid(format!(
                    "OmniModelConfig: latent size {lw}x{lh} (from {w}x{h} / {}) must be >= 32 and divisible by 32",
                    self.latent_downsample
                )));
            }
        } else {
            if self.latent_channels != 3 {
                return Err(OmniError::Invalid(format!(
                    "OmniModelConfig: pixel mode requires latent_channels=3, got {} (set latent_space=true for latent models)",
                    self.latent_channels
                )));
            }
            if self.latent_downsample != 1 {
                return Err(OmniError::Invalid(format!(
                    "OmniModelConfig: pixel mode requires latent_downsample=1, got {}",
                    self.latent_downsample
                )));
            }
            if w < 32 || h < 32 || !w.is_multiple_of(32) || !h.is_multiple_of(32) {
                return Err(OmniError::Invalid(format!(
                    "OmniModelConfig: pixel image_size must be >= 32 and divisible by 32 in both dimensions, got {w}x{h}"
                )));
            }
        }

        self.action.validate()?;
        if self.action.size() > MAX_ACTION_SIZE {
            return Err(OmniError::Invalid(format!(
                "OmniModelConfig: action size ({}) exceeds MAX_ACTION_SIZE ({MAX_ACTION_SIZE})",
                self.action.size()
            )));
        }
        if !self.max_context_noise.is_finite() || !(0.0..=1.0).contains(&self.max_context_noise) {
            return Err(OmniError::Invalid(format!(
                "OmniModelConfig: max_context_noise must be finite and in [0.0, 1.0], got {}",
                self.max_context_noise
            )));
        }

        if self.max_grid_hw == 0 || self.max_grid_hw > MAX_GRID_HW {
            return Err(OmniError::Invalid(format!(
                "OmniModelConfig: max_grid_hw must be in 1..={MAX_GRID_HW}, got {}",
                self.max_grid_hw
            )));
        }
        let [op_w, op_h] = self.operating_size();
        let need_grid = op_w.max(op_h) / 8;
        if self.max_grid_hw < need_grid {
            return Err(OmniError::Invalid(format!(
                "OmniModelConfig: max_grid_hw ({}) must be >= max(op_W, op_H) / 8 ({need_grid})",
                self.max_grid_hw
            )));
        }

        let spec = self.scale.spec();
        // Checked arithmetic for derived bridge and reward/done head input widths.
        let bridge_spatial_ok =
            2usize.checked_mul(spec.neck[0]).and_then(|v| v.checked_add(self.num_classes)).is_some();
        let bridge_global_ok = spec.neck[1]
            .checked_add(self.num_classes)
            .and_then(|v| v.checked_add(spec.neck[2]))
            .and_then(|v| v.checked_add(self.num_classes))
            .and_then(|v| v.checked_add(2usize.checked_mul(spec.encoder[5])?))
            .is_some();
        let reward_head_ok = 2usize
            .checked_mul(spec.dynamics[3])
            .and_then(|v| v.checked_add(2usize.checked_mul(spec.dynamics[0])?))
            .and_then(|v| v.checked_add(spec.cond_dim))
            .and_then(|v| {
                if self.object_prior {
                    v.checked_add(2usize.checked_mul(self.num_classes)?)
                        .and_then(|u| u.checked_add(spec.neck[0]))
                } else {
                    Some(v)
                }
            })
            .is_some();
        if !bridge_spatial_ok || !bridge_global_ok || !reward_head_ok {
            return Err(OmniError::Invalid(
                "OmniModelConfig: derived bridge or reward/done channel count overflows usize".into(),
            ));
        }
        for &c in spec
            .encoder
            .iter()
            .chain(spec.neck.iter())
            .chain(spec.dynamics.iter())
            .chain([spec.c_box, spec.c_cls].iter())
        {
            if c == 0 || !c.is_multiple_of(spec.groups) {
                return Err(OmniError::Invalid(format!(
                    "OmniModelConfig: scale {:?} width {c} is not divisible by groups {}",
                    self.scale, spec.groups
                )));
            }
        }
        for (label, c) in [("encoder.p5", spec.encoder[5]), ("dynamics.mid", spec.dynamics[3])] {
            if spec.attn_heads == 0
                || !c.is_multiple_of(spec.attn_heads)
                || !(c / spec.attn_heads).is_multiple_of(4)
            {
                return Err(OmniError::Invalid(format!(
                    "OmniModelConfig: scale {:?} {label} head_dim must be divisible by 4 for RoPE2d",
                    self.scale
                )));
            }
        }

        if self.memory_channels > 0 {
            let group_align = spec.groups.min(self.memory_channels);
            if self.memory_channels < 4
                || self.memory_channels > MAX_MEMORY_CHANNELS
                || !self.memory_channels.is_multiple_of(4)
                || !self.memory_channels.is_multiple_of(group_align)
            {
                return Err(OmniError::Invalid(format!(
                    "OmniModelConfig: memory_channels must be 0 or a multiple of 4 and {group_align} in 4..={MAX_MEMORY_CHANNELS}, got {}",
                    self.memory_channels
                )));
            }
        }
        Ok(())
    }

    /// Build the corresponding [`WorldModelConfig`] for [`folo_world::WorldModel`] trait interop.
    pub fn to_world_model_config(&self) -> WorldModelConfig {
        let [w, h] = self.image_size;
        let pixel_grid = (w.max(h) / 8).max(self.max_grid_hw);
        WorldModelConfig {
            scale: self.scale.to_world_scale(),
            context_len: self.context_len,
            image_size: [w as u32, h as u32],
            action: self.action.clone(),
            predict_reward_done: self.predict_reward_done,
            max_context_noise: self.max_context_noise,
            max_grid_hw: pixel_grid,
            grad_checkpoint: self.grad_checkpoint,
            latent_channels: self.latent_channels,
            latent_space: self.latent_space,
            memory_channels: self.memory_channels,
        }
    }

    /// Build the wire [`folo_api::OmniModelSummary`] for API / CLI / Studio reporting.
    pub fn to_api_summary(&self, params: u64) -> OmniModelSummary {
        OmniModelSummary {
            arch: self.scale.as_str().to_string(),
            scale: self.scale.to_api_scale(),
            image_size: [self.image_size[0] as u32, self.image_size[1] as u32],
            num_classes: self.num_classes as u32,
            class_names: self.class_names.clone(),
            context_len: self.context_len as u32,
            memory_channels: self.memory_channels as u32,
            has_reward_done: self.predict_reward_done,
            has_iou_head: self.iou_head,
            has_o2o: self.o2o_head,
            latent_space: self.latent_space,
            object_prior_enabled: self.object_prior,
            predictive_fusion_enabled: self.predictive_fusion,
            params,
        }
    }
}
