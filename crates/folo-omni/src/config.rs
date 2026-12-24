//! Scale presets (`OmniScale`, `OmniScaleSpec`) and validated model configuration (`OmniModelConfig`)
//! for `FoloOmniModel`.

use std::fmt;
use std::str::FromStr;

use folo_api::{OmniModelSummary, OmniScale as ApiOmniScale};
use folo_world::{WorldActionConfig, WorldModelConfig, WorldScale};
use serde::{Deserialize, Serialize};

use crate::error::{
    OmniError, Result, builder_setters, check_mul_usize, check_prob_f32, check_range_usize, ensure_omni,
};

/// Maximum recurrent spatial memory width (`memory_channels`), matching `folo-world`.
const MAX_MEMORY_CHANNELS: usize = 512;

/// Minimum non-zero multi-timescale chrono horizon (`memory_horizon_steps`).
pub const MIN_MEMORY_HORIZON_STEPS: usize = 4;

/// Maximum multi-timescale chrono horizon (`memory_horizon_steps`).
pub const MAX_MEMORY_HORIZON_STEPS: usize = 10_000;

/// Maximum per-frame latent channels (`latent_channels`), matching `folo-world`.
const MAX_LATENT_CHANNELS: usize = 512;

/// Maximum supported number of detection classes (`num_classes`).
pub const MAX_NUM_CLASSES: usize = 65_536;

/// Maximum supported DFL bins per box side (`reg_max`).
pub const MAX_REG_MAX: usize = 64;

/// Maximum symmetric DFL box-boundary margin in pixels (`dfl_margin`).
pub const MAX_DFL_MARGIN: u32 = 4;

/// Maximum supported temporal context length (`context_len`).
pub const MAX_CONTEXT_LEN: usize = 64;

/// Maximum precomputed 2-D RoPE bottleneck grid side (`max_grid_hw`).
pub const MAX_GRID_HW: usize = 4096;

/// Maximum discrete action count or continuous action dimension (`action.size()`).
pub const MAX_ACTION_SIZE: usize = 65_536;

/// Maximum bidirectional perception ↔ causal-dynamics equilibrium bridge iterations (`bridge_loops`).
pub const MAX_BRIDGE_LOOPS: usize = 8;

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
fn is_zero_u32(v: &u32) -> bool {
    *v == 0
}
fn default_bridge_loops() -> usize {
    1
}
fn is_default_bridge_loops(v: &usize) -> bool {
    *v == 1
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
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub class_names: Vec<String>,
    /// Number of past context frames `L >= 1` concatenated along channels.
    pub context_len: usize,
    /// Action conditioning interface (discrete or continuous).
    pub action: WorldActionConfig,
    /// Recurrent spatial bottleneck memory channels (`0` disables `SpatialMemoryCell`).
    #[serde(skip_serializing_if = "is_zero_usize")]
    pub memory_channels: usize,
    /// Multi-timescale chrono-initialization horizon for `SpatialMemoryCell` (`0` = legacy uniform
    /// `-1.5` bias; `4..=10_000` enables log-uniform fast/slow lanes and strict `F32` state carry).
    #[serde(default, skip_serializing_if = "is_zero_usize")]
    pub memory_horizon_steps: usize,
    /// Enable object-grounded `MemoryWriteGate` before `SpatialMemoryCell` (requires
    /// `memory_channels > 0 && object_prior`).
    #[serde(default, skip_serializing_if = "is_false")]
    pub memory_object_gating: bool,
    /// Enable the auxiliary symlog reward and 2-class terminal (`done`) head.
    pub predict_reward_done: bool,
    /// DFL bins per box side (`>= 2`, default `16`).
    pub reg_max: usize,
    /// Symmetric DFL box-boundary margin in pixels (`0..=MAX_DFL_MARGIN`, default `0`; omitted on
    /// serialization when `0`). When `> 0`, GT boxes are expanded symmetrically by `dfl_margin` px
    /// during detection loss assignment/regression (unclipped at canvas borders) and shrunk back on
    /// decode, giving sub-stride objects extra grid-cell support without changing tensor shapes.
    #[serde(default, skip_serializing_if = "is_zero_u32")]
    pub dfl_margin: u32,
    /// Enable the separate geometric IoU localization-quality head branch (`Conv1x1: c_box -> 1`).
    pub iou_head: bool,
    /// Enable the NMS-free one-to-one (`PeakSuppress`) classification head branch.
    #[serde(skip_serializing_if = "is_false")]
    pub o2o_head: bool,
    /// Enable the opt-in stride-4 (`P2`) high-resolution detection branch (`OmniNeck` top-down
    /// `out2_proj`/`out2_res` + `OmniDetectHead` `p2_level`/`o2o_p2`), emitting 4-level
    /// `[4*ds, 8*ds, 16*ds, 32*ds]` detections while keeping dynamics and `FuturePyramid` at `H/8`
    /// (`false` by default; omitted on serialization when `false`).
    #[serde(default, skip_serializing_if = "is_false")]
    pub p2_head: bool,
    /// Enable Vision → World `ObjectPriorInjector` conditioning into the dynamics core.
    pub object_prior: bool,
    /// Apply parameter-free RMS normalization (`x / sqrt(mean(x^2, dim=-1) + 1e-6)`) independently
    /// to `GAP(n4)`, `GAP(n5)`, and `scene_vec` inside `ObjectPriorInjector` before concatenating
    /// into `cond_fc1`, removing global illumination/energy scale drift with zero new parameters.
    #[serde(default, skip_serializing_if = "is_false")]
    pub normalize_scene_prior: bool,
    /// Enable World → Vision `PredictiveFusionGate` blending world priors into neck features.
    pub predictive_fusion: bool,
    /// Number of damped bidirectional perception ↔ causal-dynamics equilibrium bridge iterations
    /// (`1` = bit-exact single-pass legacy behavior; `2..=MAX_BRIDGE_LOOPS` refines neck features
    /// iteratively via `ObjectPriorInjector -> causal dynamics bottleneck -> FuturePyramidAdapter ->
    /// PredictiveFusionGate` with zero extra parameters). Omitted on serialization when `== 1`.
    #[serde(default = "default_bridge_loops", skip_serializing_if = "is_default_bridge_loops")]
    pub bridge_loops: usize,
    /// Enable learned per-step FiLM modulation ([`crate::BridgeStepModulator`] built on
    /// [`folo_nn::LoopedStepModulator`]) across looped bidirectional equilibrium bridge iterations
    /// (`false` by default; omitted on serde when `false`). Requires `bridge_loops > 1`.
    #[serde(default, skip_serializing_if = "is_false")]
    pub bridge_step_mod: bool,
    /// Replace standard dynamics bottleneck 2-D attention with [`folo_nn::DiffMultiHeadAttention`]
    /// ([`crate::DiffBottleneckAttnBlock`], `false` by default; omitted on serde when `false`).
    #[serde(default, skip_serializing_if = "is_false")]
    pub diff_attn: bool,
    /// Enable the optional causal `ActionPriorHead` predicting the next action distribution from
    /// shared perception features, optional spatial memory, and past-only action history (`0..L-1`).
    #[serde(default, skip_serializing_if = "is_false")]
    pub action_prior_head: bool,
    /// Channels per frame in the model's operating space (`3` for RGB pixel mode, `C_z` in latent mode).
    #[serde(skip_serializing_if = "is_default_latent_channels")]
    pub latent_channels: usize,
    /// Whether the model operates in a [`folo_world::SpatialCodec`] latent space (`true`) or pixel space (`false`).
    #[serde(skip_serializing_if = "is_false")]
    pub latent_space: bool,
    /// Spatial downsampling factor of the paired [`folo_world::SpatialCodec`] (`1` in pixel mode; e.g. `4` or `8` in latent mode).
    #[serde(skip_serializing_if = "is_default_latent_downsample")]
    pub latent_downsample: usize,
    /// Replace stride-1 `stem_conv + stem_res + down1` in [`crate::OmniPerceptionEncoder`] with
    /// lossless 2×2 space-to-depth + `ConvGnSilu(4 * in_ch -> c1, k=1)` (default `false`).
    #[serde(default, skip_serializing_if = "is_false")]
    pub spd_stem: bool,
    /// Window size for 2-D RoPE attention in `OmniDynamicsCore` and `encoder.p5_attn`
    /// (`0` = global attention, default `0`).
    #[serde(default, skip_serializing_if = "is_zero_usize")]
    pub attn_window: usize,
    /// Decoupled pixel-perception / latent-dynamics mode (`false` by default): runs
    /// `OmniPerceptionEncoder + OmniNeck + OmniDetectHead` on full-res RGB `[B, 3, H, W]` with
    /// native `[8, 16, 32]` strides while `OmniDynamicsCore` runs on `WorldVae(d4)` latents
    /// `[B, C_z, H/4, W/4]`. Requires `latent_space = true` and `latent_downsample == 4`.
    #[serde(default, skip_serializing_if = "is_false")]
    pub pixel_perception: bool,
    /// Maximum context noise level `tau_max` in `[0.0, 1.0]` used during training.
    pub max_context_noise: f32,
    /// Enable activation checkpointing across residual and attention blocks during training.
    #[serde(skip_serializing_if = "is_false")]
    pub grad_checkpoint: bool,
    /// Maximum spatial bottleneck grid size (`max(H_op/8, W_op/8)`) precomputed in [`folo_nn::RoPE2d`].
    pub max_grid_hw: usize,
}

impl Default for OmniModelConfig {
    fn default() -> Self {
        Self {
            scale: OmniScale::Nano,
            image_size: [64, 64],
            num_classes: 1,
            class_names: Vec::new(),
            context_len: 4,
            action: WorldActionConfig::Discrete { num_actions: 9 },
            memory_channels: 0,
            memory_horizon_steps: 0,
            memory_object_gating: false,
            predict_reward_done: true,
            reg_max: 16,
            dfl_margin: 0,
            iou_head: true,
            o2o_head: false,
            p2_head: false,
            object_prior: true,
            normalize_scene_prior: false,
            predictive_fusion: true,
            bridge_loops: 1,
            bridge_step_mod: false,
            diff_attn: false,
            action_prior_head: false,
            latent_channels: 3,
            latent_space: false,
            latent_downsample: 1,
            spd_stem: false,
            attn_window: 0,
            pixel_perception: false,
            max_context_noise: 0.15,
            grad_checkpoint: false,
            max_grid_hw: 64,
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
            max_grid_hw: min_grid.max(64),
            ..Self::default()
        }
    }

    builder_setters! {
        /// Set class names (must match `num_classes` when non-empty).
        with_class_names(class_names: Vec<String>);
        /// Set recurrent spatial bottleneck memory channels (`0` disables `SpatialMemoryCell`).
        with_memory_channels(memory_channels: usize);
        /// Set multi-timescale chrono-initialization horizon for `SpatialMemoryCell` (`0` or `4..=10_000`).
        with_memory_horizon_steps(memory_horizon_steps: usize);
        /// Enable or disable object-grounded `MemoryWriteGate` before `SpatialMemoryCell`.
        with_memory_object_gating(memory_object_gating: bool);
        /// Enable or disable the auxiliary symlog reward and 2-class done head.
        with_reward_done(predict_reward_done: bool);
        /// Set DFL bins per side (`reg_max >= 2`).
        with_reg_max(reg_max: usize);
        /// Set symmetric DFL box-boundary margin in pixels (`0..=MAX_DFL_MARGIN`, `0` = disabled).
        with_dfl_margin(dfl_margin: u32);
        /// Enable or disable the separate geometric IoU quality head branch.
        with_iou_head(iou_head: bool);
        /// Enable or disable the NMS-free `PeakSuppress` O2O classification branch.
        with_o2o_head(o2o_head: bool);
        /// Enable or disable the opt-in stride-4 (`P2`) high-resolution detection branch.
        with_p2_head(p2_head: bool);
        /// Enable or disable Vision → World `ObjectPriorInjector`.
        with_object_prior(object_prior: bool);
        /// Enable or disable parameter-free RMS scene/neck normalization in `ObjectPriorInjector`.
        with_normalize_scene_prior(normalize_scene_prior: bool);
        /// Enable or disable World → Vision `PredictiveFusionGate`.
        with_predictive_fusion(predictive_fusion: bool);
        /// Set bidirectional perception ↔ causal-dynamics equilibrium bridge loops (`1` = legacy, `2..=8` = looped).
        with_bridge_loops(bridge_loops: usize);
        /// Enable or disable learned per-step FiLM modulation (`BridgeStepModulator`) across equilibrium loops.
        with_bridge_step_mod(bridge_step_mod: bool);
        /// Enable or disable Differential Multi-Head Attention (`DiffMultiHeadAttention`) in the dynamics bottleneck.
        with_diff_attn(diff_attn: bool);
        /// Enable or disable the optional causal `ActionPriorHead`.
        with_action_prior_head(action_prior_head: bool);
        /// Set maximum training context noise `tau_max` in `[0.0, 1.0]`.
        with_max_context_noise(max_context_noise: f32);
        /// Enable or disable activation checkpointing.
        with_grad_checkpoint(grad_checkpoint: bool);
        /// Set maximum precomputed 2-D RoPE bottleneck grid side.
        with_max_grid_hw(max_grid_hw: usize);
        /// Enable or disable the lossless 2×2 space-to-depth perception stem (`spd_stem`).
        with_spd_stem(spd_stem: bool);
        /// Set 2-D RoPE attention window size (`0` = global attention).
        with_attn_window(attn_window: usize);
        /// Enable or disable decoupled full-resolution pixel perception with d4 latent dynamics.
        with_pixel_perception(pixel_perception: bool);
    }

    /// Configure latent-space operation paired with a [`folo_world::SpatialCodec`] of
    /// `(latent_channels, latent_downsample)`.
    pub fn with_latent(mut self, latent_channels: usize, latent_downsample: usize) -> Self {
        self.latent_space = true;
        self.latent_channels = latent_channels;
        self.latent_downsample = latent_downsample;
        self
    }

    /// Effective spatial downsampling factor of the dynamics core (`1` in pixel mode,
    /// `latent_downsample` in latent mode).
    pub const fn effective_downsample(&self) -> usize {
        if self.latent_space { self.latent_downsample } else { 1 }
    }

    /// Input channels fed into [`crate::OmniPerceptionEncoder`] (`3` in pixel mode or when
    /// `pixel_perception == true`, else `latent_channels`).
    pub const fn perception_in_channels(&self) -> usize {
        if !self.latent_space || self.pixel_perception { 3 } else { self.latent_channels }
    }

    /// Spatial downsampling factor of [`crate::OmniPerceptionEncoder`] relative to input pixels
    /// (`1` in pixel mode or when `pixel_perception == true`, else `latent_downsample`).
    pub const fn perception_downsample(&self) -> usize {
        if self.latent_space && !self.pixel_perception { self.latent_downsample } else { 1 }
    }

    /// Operating spatial resolution `[width, height]` fed into the dynamics core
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

    /// Effective P3–P5 detection head strides in input pixels (`[8, 16, 32]` in pixel or
    /// `pixel_perception` mode, `[8 * ds, 16 * ds, 32 * ds]` in coupled latent mode).
    ///
    /// Matches [`crate::FuturePyramid`] strides even when `p2_head = true`.
    pub const fn p3_to_p5_strides(&self) -> [u32; 3] {
        let ds = self.perception_downsample() as u32;
        [8 * ds, 16 * ds, 32 * ds]
    }

    /// Effective P3–P5 detection head strides in input pixels (`[8, 16, 32]` in pixel or
    /// `pixel_perception` mode, `[8 * ds, 16 * ds, 32 * ds]` in coupled latent mode).
    pub const fn detection_strides(&self) -> [u32; 3] {
        self.p3_to_p5_strides()
    }

    /// All active detection head strides in input pixels (`[4 * ds, 8 * ds, 16 * ds, 32 * ds]`
    /// when `p2_head = true`, else `[8 * ds, 16 * ds, 32 * ds]`).
    pub fn all_detection_strides(&self) -> Vec<u32> {
        let ds = self.perception_downsample() as u32;
        if self.p2_head { vec![4 * ds, 8 * ds, 16 * ds, 32 * ds] } else { vec![8 * ds, 16 * ds, 32 * ds] }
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
            && self.memory_horizon_steps == other.memory_horizon_steps
            && self.memory_object_gating == other.memory_object_gating
            && self.predict_reward_done == other.predict_reward_done
            && self.reg_max == other.reg_max
            && self.dfl_margin == other.dfl_margin
            && self.iou_head == other.iou_head
            && self.o2o_head == other.o2o_head
            && self.p2_head == other.p2_head
            && self.object_prior == other.object_prior
            && self.normalize_scene_prior == other.normalize_scene_prior
            && self.predictive_fusion == other.predictive_fusion
            && self.bridge_loops == other.bridge_loops
            && self.bridge_step_mod == other.bridge_step_mod
            && self.diff_attn == other.diff_attn
            && self.action_prior_head == other.action_prior_head
            && self.latent_channels == other.latent_channels
            && self.latent_space == other.latent_space
            && self.latent_downsample == other.latent_downsample
            && self.spd_stem == other.spd_stem
            && self.attn_window == other.attn_window
            && self.pixel_perception == other.pixel_perception
            && self.max_context_noise.to_bits() == other.max_context_noise.to_bits()
            && self.max_grid_hw == other.max_grid_hw
    }

    /// Validate every architectural and numeric invariant.
    pub fn validate(&self) -> Result<()> {
        const C: &str = "OmniModelConfig";
        check_range_usize(C, "num_classes", self.num_classes, 1, MAX_NUM_CLASSES)?;
        ensure_omni!(
            self.class_names.is_empty() || self.class_names.len() == self.num_classes,
            "{C}: class_names length ({}) must be empty or match num_classes ({})",
            self.class_names.len(),
            self.num_classes
        );
        check_range_usize(C, "context_len", self.context_len, 1, MAX_CONTEXT_LEN)?;
        check_range_usize(C, "reg_max", self.reg_max, 2, MAX_REG_MAX)?;
        ensure_omni!(
            self.dfl_margin <= MAX_DFL_MARGIN,
            "{C}: dfl_margin ({}) exceeds MAX_DFL_MARGIN ({MAX_DFL_MARGIN})",
            self.dfl_margin
        );
        check_range_usize(C, "latent_channels", self.latent_channels, 1, MAX_LATENT_CHANNELS)?;
        check_mul_usize(C, "4 * reg_max", 4, self.reg_max)?;
        let ctx_plus_1 = self
            .context_len
            .checked_add(1)
            .ok_or_else(|| OmniError::Invalid(format!("{C}: dynamics_in_channels overflows usize")))?;
        check_mul_usize(C, "dynamics_in_channels", ctx_plus_1, self.latent_channels)?;

        let [w, h] = self.image_size;
        ensure_omni!(
            u32::try_from(w).is_ok() && u32::try_from(h).is_ok(),
            "{C}: image_size [{w}, {h}] exceeds u32::MAX"
        );
        if self.latent_space {
            ensure_omni!(
                self.latent_downsample > 0
                    && 32usize
                        .checked_mul(self.latent_downsample)
                        .and_then(|v| u32::try_from(v).ok())
                        .is_some(),
                "{C}: latent_downsample must be in 1..={}, got {}",
                u32::MAX / 32,
                self.latent_downsample
            );
            ensure_omni!(
                w.is_multiple_of(self.latent_downsample) && h.is_multiple_of(self.latent_downsample),
                "{C}: image_size [{w}, {h}] must be divisible by latent_downsample {}",
                self.latent_downsample
            );
        } else {
            ensure_omni!(
                self.latent_channels == 3,
                "{C}: pixel mode requires latent_channels=3, got {} (set latent_space=true for latent models)",
                self.latent_channels
            );
            ensure_omni!(
                self.latent_downsample == 1,
                "{C}: pixel mode requires latent_downsample=1, got {}",
                self.latent_downsample
            );
        }
        if self.pixel_perception {
            ensure_omni!(
                self.latent_space && self.latent_downsample == 4,
                "{C}: pixel_perception=true requires latent_space=true and latent_downsample=4 (got latent_space={}, latent_downsample={})",
                self.latent_space,
                self.latent_downsample
            );
        }
        ensure_omni!(
            self.attn_window <= MAX_GRID_HW,
            "{C}: attn_window ({}) exceeds MAX_GRID_HW ({MAX_GRID_HW})",
            self.attn_window
        );
        let [op_w, op_h] = self.operating_size();
        if self.pixel_perception {
            ensure_omni!(
                w >= 32 && h >= 32 && w.is_multiple_of(32) && h.is_multiple_of(32),
                "{C}: pixel_perception image_size {w}x{h} must be >= 32 and divisible by 32 (latent {op_w}x{op_h} >= 8 and divisible by 8)"
            );
        } else {
            ensure_omni!(
                op_w >= 32 && op_h >= 32 && op_w.is_multiple_of(32) && op_h.is_multiple_of(32),
                "{C}: operating size {op_w}x{op_h} (from {w}x{h} / {}) must be >= 32 and divisible by 32",
                self.effective_downsample()
            );
        }

        self.action.validate()?;
        ensure_omni!(
            self.action.size() <= MAX_ACTION_SIZE,
            "{C}: action size ({}) exceeds MAX_ACTION_SIZE ({MAX_ACTION_SIZE})",
            self.action.size()
        );
        check_prob_f32(C, "max_context_noise", self.max_context_noise)?;
        check_range_usize(C, "max_grid_hw", self.max_grid_hw, 1, MAX_GRID_HW)?;
        let need_grid = if self.attn_window > 0 { self.attn_window } else { op_w.max(op_h) / 8 };
        ensure_omni!(
            self.max_grid_hw >= need_grid,
            "{C}: max_grid_hw ({}) must be >= {need_grid}",
            self.max_grid_hw
        );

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
        let action_prior_ok = if self.action_prior_head {
            let past_len = self.context_len.saturating_sub(1);
            let slot_dim = (spec.cond_dim / self.context_len).max(16);
            let past_out_dim = if past_len > 0 { (spec.cond_dim / 2).max(16) } else { 0 };
            let past_flat_ok = past_len.checked_mul(slot_dim).is_some();
            let in_dim_ok = 3usize
                .checked_mul(spec.neck[0])
                .and_then(|v| v.checked_add(2usize.checked_mul(self.num_classes)?))
                .and_then(|v| v.checked_add(2usize.checked_mul(spec.encoder[5])?))
                .and_then(|v| v.checked_add(self.memory_channels))
                .and_then(|v| v.checked_add(past_out_dim))
                .is_some();
            past_flat_ok && in_dim_ok
        } else {
            true
        };
        ensure_omni!(
            bridge_spatial_ok && bridge_global_ok && reward_head_ok && action_prior_ok,
            "{C}: derived bridge, reward/done, or action_prior channel count overflows usize"
        );
        for &c in spec
            .encoder
            .iter()
            .chain(spec.neck.iter())
            .chain(spec.dynamics.iter())
            .chain([spec.c_box, spec.c_cls].iter())
        {
            ensure_omni!(
                c > 0 && c.is_multiple_of(spec.groups),
                "{C}: scale {:?} width {c} is not divisible by groups {}",
                self.scale,
                spec.groups
            );
        }
        for (label, c) in [("encoder.p5", spec.encoder[5]), ("dynamics.mid", spec.dynamics[3])] {
            ensure_omni!(
                spec.attn_heads > 0
                    && c.is_multiple_of(spec.attn_heads)
                    && (c / spec.attn_heads).is_multiple_of(4),
                "{C}: scale {:?} {label} head_dim must be divisible by 4 for RoPE2d",
                self.scale
            );
        }
        if self.memory_channels > 0 {
            let group_align = spec.groups.min(self.memory_channels);
            ensure_omni!(
                (4..=MAX_MEMORY_CHANNELS).contains(&self.memory_channels)
                    && self.memory_channels.is_multiple_of(4)
                    && self.memory_channels.is_multiple_of(group_align),
                "{C}: memory_channels must be 0 or a multiple of 4 and {group_align} in 4..={MAX_MEMORY_CHANNELS}, got {}",
                self.memory_channels
            );
        }
        if self.memory_horizon_steps > 0 {
            ensure_omni!(
                self.memory_channels > 0,
                "{C}: memory_horizon_steps ({}) requires memory_channels > 0",
                self.memory_horizon_steps
            );
            check_range_usize(
                C,
                "memory_horizon_steps",
                self.memory_horizon_steps,
                MIN_MEMORY_HORIZON_STEPS,
                MAX_MEMORY_HORIZON_STEPS,
            )?;
        }
        if self.memory_object_gating {
            ensure_omni!(
                self.memory_channels > 0 && self.object_prior,
                "{C}: memory_object_gating requires memory_channels > 0 and object_prior = true"
            );
        }
        check_range_usize(C, "bridge_loops", self.bridge_loops, 1, MAX_BRIDGE_LOOPS)?;
        if self.bridge_loops > 1 {
            ensure_omni!(
                self.object_prior && self.predictive_fusion,
                "{C}: bridge_loops ({}) > 1 requires both object_prior = true and predictive_fusion = true",
                self.bridge_loops
            );
        }
        if self.bridge_step_mod {
            ensure_omni!(
                self.bridge_loops > 1,
                "{C}: bridge_step_mod = true requires bridge_loops > 1 (got {})",
                self.bridge_loops
            );
        }
        if self.diff_attn {
            let two_h = spec.attn_heads.saturating_mul(2);
            ensure_omni!(
                two_h > 0
                    && spec.dynamics[3].is_multiple_of(two_h)
                    && (spec.dynamics[3] / two_h) >= 4
                    && (spec.dynamics[3] / two_h).is_multiple_of(4),
                "{C}: diff_attn requires dynamics.mid ({}) divisible by 2 * attn_heads ({two_h}) with qk_head_dim divisible by 4",
                spec.dynamics[3]
            );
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
            memory_kind: folo_world::MemoryKind::ConvGru,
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
