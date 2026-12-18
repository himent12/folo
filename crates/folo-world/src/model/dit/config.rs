//! Scale presets ([`DiTScale`]) and validated configuration ([`DiTWorldConfig`]) for
//! [`super::DiTWorldModel`].

use std::fmt;
use std::str::FromStr;

use serde::{Deserialize, Serialize};

use crate::config::{MemoryKind, WorldActionConfig, WorldModelConfig, WorldScale};
use crate::error::{Result, WorldError, check_divisible_hw, check_half_open_f32, check_range_usize};

/// Default SwiGLU FFN expansion ratio (`8 / 3 ≈ 2.6667`, rounded to a multiple of 8), matching a
/// standard `4×` 2-matrix MLP's parameter budget across SwiGLU's three projections.
pub const DEFAULT_DIT_MLP_RATIO: f32 = 8.0 / 3.0;

/// Maximum `max_grid_hw` permitted for `RoPE2d` tables in [`DiTWorldConfig`] to prevent runaway
/// allocations on malformed configs.
const MAX_DIT_GRID_HW: usize = 4096;

/// Maximum `patch_size` permitted in [`DiTWorldConfig`].
const MAX_DIT_PATCH_SIZE: usize = 64;

/// Maximum `mlp_ratio` permitted in [`DiTWorldConfig`].
const MAX_DIT_MLP_RATIO: f32 = 32.0;

/// Maximum transformer `depth` permitted in [`DiTWorldConfig`].
const MAX_DIT_DEPTH: usize = 128;

/// Maximum token `embed_dim` permitted in [`DiTWorldConfig`].
const MAX_DIT_EMBED_DIM: usize = 8192;

/// Maximum `context_len` permitted in [`DiTWorldConfig`].
const MAX_DIT_CONTEXT_LEN: usize = 256;

/// Maximum action cardinality or continuous action dimension permitted in [`DiTWorldConfig`].
const MAX_DIT_ACTION_SIZE: usize = 65_536;

/// Maximum `mhc_streams` permitted for [`folo_nn::ManifoldHyperConnect`] in [`DiTWorldConfig`].
const MAX_DIT_MHC_STREAMS: usize = 8;

/// Maximum `loop_steps` permitted for [`folo_nn::LoopedStepModulator`] in [`DiTWorldConfig`].
const MAX_DIT_LOOP_STEPS: usize = 8;

fn is_false(v: &bool) -> bool {
    !*v
}

fn is_zero_usize(v: &usize) -> bool {
    *v == 0
}

fn default_loop_steps() -> usize {
    1
}

fn is_one_usize(v: &usize) -> bool {
    *v == 1
}

/// Maximum total parameter elements permitted for a single [`super::DiTWorldModel`] instance so
/// untrusted configs cannot trigger OOM or allocation-arithmetic panics during construction.
#[cfg(target_arch = "wasm32")]
const MAX_DIT_PARAM_ELEMS: usize = 256_000_000;
#[cfg(not(target_arch = "wasm32"))]
const MAX_DIT_PARAM_ELEMS: usize = 2_000_000_000;

/// Maximum F32 attention-score tensor size (`B * num_heads * N * N * 4` bytes) permitted per block.
///
/// Caps dense quadratic self-attention allocations well inside `wasm32`'s 4 GiB address space and
/// prevents unchecked `B * H * N * N` multiplication overflows on oversized spatial grids.
#[cfg(target_arch = "wasm32")]
pub(crate) const MAX_DIT_ATTN_SCORE_BYTES: usize = 256 * 1024 * 1024;
#[cfg(not(target_arch = "wasm32"))]
pub(crate) const MAX_DIT_ATTN_SCORE_BYTES: usize = 512 * 1024 * 1024;

/// Validate that the F32 self-attention score matrix `[batch, num_heads, n_tokens, n_tokens]`
/// does not overflow `usize` arithmetic or exceed [`MAX_DIT_ATTN_SCORE_BYTES`].
pub(crate) fn validate_attention_score_budget(batch: usize, num_heads: usize, n_tokens: usize) -> Result<()> {
    let bytes = batch
        .checked_mul(num_heads)
        .and_then(|bh| bh.checked_mul(n_tokens))
        .and_then(|bhn| bhn.checked_mul(n_tokens))
        .and_then(|elems| elems.checked_mul(std::mem::size_of::<f32>()));
    match bytes {
        Some(b) if b <= MAX_DIT_ATTN_SCORE_BYTES => Ok(()),
        Some(b) => Err(WorldError::Invalid(format!(
            "DiTWorldModel: attention score tensor [{batch}, {num_heads}, {n_tokens}, {n_tokens}] ({} MiB) exceeds limit ({} MiB); increase patch_size or use a latent WorldVae",
            b.div_ceil(1024 * 1024),
            MAX_DIT_ATTN_SCORE_BYTES / (1024 * 1024)
        ))),
        None => Err(WorldError::Invalid(format!(
            "DiTWorldModel: attention score tensor [{batch}, {num_heads}, {n_tokens}, {n_tokens}] overflows usize"
        ))),
    }
}

/// Named capacity presets for [`super::DiTWorldModel`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum DiTScale {
    /// Compact deterministic scale for unit tests and fast CPU CI convergence checks
    /// (`dim = 128, depth = 2, heads = 4, patch = 2`).
    #[serde(rename = "folo-dit-tiny")]
    TinyTest,
    /// Nano interactive DiT world model (`dim = 256, depth = 6, heads = 4, patch = 2`).
    #[default]
    #[serde(rename = "folo-dit-n")]
    Nano,
    /// Small DiT world model (`dim = 384, depth = 8, heads = 6, patch = 2`).
    #[serde(rename = "folo-dit-s")]
    Small,
    /// Medium DiT world model (`dim = 512, depth = 12, heads = 8, patch = 2`).
    #[serde(rename = "folo-dit-m")]
    Medium,
}

impl DiTScale {
    const fn spec_tuple(self) -> (&'static str, WorldScale, usize, usize, usize) {
        match self {
            Self::TinyTest => ("folo-dit-tiny", WorldScale::TinyTest, 128, 2, 4),
            Self::Nano => ("folo-dit-n", WorldScale::Nano, 256, 6, 4),
            Self::Small => ("folo-dit-s", WorldScale::Small, 384, 8, 6),
            Self::Medium => ("folo-dit-m", WorldScale::Medium, 512, 12, 8),
        }
    }

    /// Canonical architecture identifier.
    pub const fn as_str(self) -> &'static str {
        self.spec_tuple().0
    }

    /// Parse a scale name (`"tiny"`, `"folo-dit-tiny"`, `"n"`, `"folo-dit-n"`, etc.).
    pub fn parse(s: &str) -> Result<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "tiny" | "tiny_test" | "tiny-test" | "folo-dit-tiny" => Ok(Self::TinyTest),
            "n" | "nano" | "folo-dit-n" => Ok(Self::Nano),
            "s" | "small" | "folo-dit-s" => Ok(Self::Small),
            "m" | "medium" | "folo-dit-m" => Ok(Self::Medium),
            other => Err(WorldError::Invalid(format!(
                "unknown DiT scale `{other}` (expected folo-dit-tiny, folo-dit-n, folo-dit-s, or folo-dit-m)"
            ))),
        }
    }

    /// Corresponding [`WorldScale`] stored inside [`DiTWorldConfig::base`].
    pub const fn to_world_scale(self) -> WorldScale {
        self.spec_tuple().1
    }

    /// Token embedding width `D` for this preset.
    pub const fn embed_dim(self) -> usize {
        self.spec_tuple().2
    }

    /// Number of [`super::DiTBlock`] layers for this preset.
    pub const fn depth(self) -> usize {
        self.spec_tuple().3
    }

    /// Number of attention heads for this preset (`embed_dim / num_heads` is divisible by 4).
    pub const fn num_heads(self) -> usize {
        self.spec_tuple().4
    }

    /// Default spatial patch size (`2` for all presets).
    pub const fn default_patch_size(self) -> usize {
        2
    }
}

impl fmt::Display for DiTScale {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for DiTScale {
    type Err = WorldError;

    fn from_str(s: &str) -> Result<Self> {
        Self::parse(s)
    }
}

/// Complete serialisable configuration of [`super::DiTWorldModel`].
///
/// Wraps [`WorldModelConfig`] (`base`) so [`crate::WorldModel::config`] exposes all shared
/// world-model contract fields (`context_len`, `image_size`, `action`, `predict_reward_done`,
/// `max_context_noise`, `max_grid_hw`, `grad_checkpoint`, `latent_channels`, `latent_space`,
/// `memory_channels`) alongside the DiT-specific transformer hyperparameters.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct DiTWorldConfig {
    /// Shared world-model contract configuration returned by [`crate::WorldModel::config`].
    pub base: WorldModelConfig,
    /// Named DiT preset used to initialize dimensions.
    pub scale: DiTScale,
    /// Spatial patch size `p >= 1` (must divide operating spatial height `H` and width `W`).
    pub patch_size: usize,
    /// Transformer token embedding width `D` (`> 0`, divisible by `num_heads`, with `D / num_heads`
    /// divisible by 4 for 2-D RoPE).
    pub embed_dim: usize,
    /// Number of stacked [`super::DiTBlock`] layers (`>= 1`).
    pub depth: usize,
    /// Number of attention heads per block (`>= 1`).
    pub num_heads: usize,
    /// SwiGLU hidden expansion ratio relative to `embed_dim` (default [`DEFAULT_DIT_MLP_RATIO`] =
    /// `8 / 3`, rounded to a multiple of 8).
    pub mlp_ratio: f32,
    /// Opt-in Differential Multi-Head Attention ([`folo_nn::DiffMultiHeadAttention`]) replacing
    /// standard self-attention (default `false`; omitted on serialisation when `false`).
    #[serde(default, skip_serializing_if = "is_false")]
    pub diff_attn: bool,
    /// Opt-in Manifold-Constrained Hyper-Connections ([`folo_nn::ManifoldHyperConnect`]) stream
    /// count (`0` disables mHC; valid values: `0` or `2..=8`; omitted on serialisation when `0`).
    #[serde(default, skip_serializing_if = "is_zero_usize")]
    pub mhc_streams: usize,
    /// Opt-in weight-shared recurrent loop depth over the DiT transformer stack modulated by
    /// [`folo_nn::LoopedStepModulator`] (`1` disables looping with zero extra parameters; valid
    /// values: `1..=8`; omitted on serialisation when `1`).
    #[serde(default = "default_loop_steps", skip_serializing_if = "is_one_usize")]
    pub loop_steps: usize,
}

impl Default for DiTWorldConfig {
    fn default() -> Self {
        Self::from_scale(DiTScale::Nano, [64, 64], 4, WorldActionConfig::Discrete { num_actions: 9 })
    }
}

impl DiTWorldConfig {
    /// Construct a [`DiTWorldConfig`] from a named [`DiTScale`] preset, nominal RGB `image_size`,
    /// past frame `context_len`, and `action` conditioning config.
    pub fn from_scale(
        scale: DiTScale,
        image_size: [u32; 2],
        context_len: usize,
        action: WorldActionConfig,
    ) -> Self {
        let patch_size = scale.default_patch_size();
        let base = WorldModelConfig::new(scale.to_world_scale(), image_size, context_len, action);
        Self {
            base,
            scale,
            patch_size,
            embed_dim: scale.embed_dim(),
            depth: scale.depth(),
            num_heads: scale.num_heads(),
            mlp_ratio: DEFAULT_DIT_MLP_RATIO,
            diff_attn: false,
            mhc_streams: 0,
            loop_steps: 1,
        }
        .with_patch_size(patch_size)
    }

    /// Set the spatial patch size `patch_size >= 1` and grow `base.max_grid_hw` if needed so the
    /// nominal `image_size` patch grid fits inside the precomputed `RoPE2d` table.
    pub fn with_patch_size(mut self, patch_size: usize) -> Self {
        self.patch_size = patch_size;
        if patch_size > 0 {
            let need_patch_grid =
                (self.base.image_size[0].max(self.base.image_size[1]) as usize).div_ceil(patch_size);
            self.base.max_grid_hw = self.base.max_grid_hw.max(need_patch_grid);
        }
        self
    }

    /// Configure this model to operate in a [`crate::SpatialCodec`] latent space with
    /// `latent_channels` channels per frame (sets `base.latent_space = true`).
    pub fn with_latent_channels(mut self, latent_channels: usize) -> Self {
        self.base = self.base.with_latent_channels(latent_channels);
        self
    }

    /// Explicitly mark whether this model operates in a [`crate::SpatialCodec`] latent space.
    pub fn with_latent_space(mut self, on: bool) -> Self {
        self.base = self.base.with_latent_space(on);
        self
    }

    /// Enable or disable the auxiliary token-pooled symlog reward & done head.
    pub fn with_reward_done(mut self, on: bool) -> Self {
        self.base = self.base.with_reward_done(on);
        self
    }

    /// Enable or disable activation checkpointing across [`super::DiTBlock`] layers during training.
    pub fn with_grad_checkpoint(mut self, on: bool) -> Self {
        self.base = self.base.with_grad_checkpoint(on);
        self
    }

    /// Set the recurrent spatial memory channel count on the patch grid (`0` disables memory).
    pub fn with_memory_channels(mut self, channels: usize) -> Self {
        self.base = self.base.with_memory_channels(channels);
        self
    }

    /// Select the recurrent memory architecture ([`MemoryKind::ConvGru`] or [`MemoryKind::DeltaNet`]).
    pub fn with_memory_kind(mut self, kind: MemoryKind) -> Self {
        self.base = self.base.with_memory_kind(kind);
        self
    }

    /// Set the maximum context noise level `tau_max` in `[0.0, 1.0]`.
    pub fn with_max_context_noise(mut self, tau_max: f32) -> Self {
        self.base = self.base.with_max_context_noise(tau_max);
        self
    }

    /// Set the precomputed 2-D RoPE maximum patch-grid side (must also satisfy
    /// [`WorldModelConfig`]'s `>= max(W, H) / 8` invariant).
    pub fn with_max_grid_hw(mut self, max_grid_hw: usize) -> Self {
        self.base = self.base.with_max_grid_hw(max_grid_hw);
        self
    }

    /// Set the SwiGLU FFN expansion ratio relative to `embed_dim`.
    pub fn with_mlp_ratio(mut self, mlp_ratio: f32) -> Self {
        self.mlp_ratio = mlp_ratio;
        self
    }

    /// Override transformer dimensions (`embed_dim`, `depth`, `num_heads`).
    pub fn with_dims(mut self, embed_dim: usize, depth: usize, num_heads: usize) -> Self {
        self.embed_dim = embed_dim;
        self.depth = depth;
        self.num_heads = num_heads;
        self
    }

    /// Enable or disable Differential Multi-Head Attention ([`folo_nn::DiffMultiHeadAttention`]).
    pub fn with_diff_attn(mut self, on: bool) -> Self {
        self.diff_attn = on;
        self
    }

    /// Set the number of Birkhoff-constrained [`folo_nn::ManifoldHyperConnect`] residual streams
    /// (`0` disables mHC; valid values: `0` or `2..=8`).
    pub fn with_mhc_streams(mut self, streams: usize) -> Self {
        self.mhc_streams = streams;
        self
    }

    /// Set the weight-shared recurrent loop depth over the DiT transformer stack (`1..=8`,
    /// `1` disables looping and adds zero extra parameters).
    pub fn with_loop_steps(mut self, steps: usize) -> Self {
        self.loop_steps = steps;
        self
    }

    /// Computed SwiGLU inner hidden width (`round_multiple_of_8(embed_dim * mlp_ratio)`, min `8`).
    pub fn ffn_hidden_dim(&self) -> usize {
        let raw = ((self.embed_dim as f64) * (self.mlp_ratio as f64)).round();
        let rounded = (((raw.max(8.0) as usize).saturating_add(4)) / 8) * 8;
        rounded.max(8)
    }

    /// Sinusoidal embedding width fed into [`crate::CondEmbed`] (always even and `>= 2`).
    pub const fn time_dim(&self) -> usize {
        let half = self.embed_dim / 2;
        let clamped = if half < 16 {
            if self.embed_dim < 16 { self.embed_dim } else { 16 }
        } else if half > 128 {
            128
        } else {
            half
        };
        let even = clamped & !1;
        if even < 2 { 2 } else { even }
    }

    /// True if `self` and `other` define identical architecture, tensors, and conditioning
    /// (ignoring the runtime-only `base.grad_checkpoint` toggle).
    pub fn same_architecture(&self, other: &Self) -> bool {
        self.base.same_architecture(&other.base)
            && self.scale == other.scale
            && self.patch_size == other.patch_size
            && self.embed_dim == other.embed_dim
            && self.depth == other.depth
            && self.num_heads == other.num_heads
            && self.mlp_ratio.to_bits() == other.mlp_ratio.to_bits()
            && self.diff_attn == other.diff_attn
            && self.mhc_streams == other.mhc_streams
            && self.loop_steps == other.loop_steps
    }

    /// Validate all shared and DiT-specific configuration invariants, including checked
    /// parameter-budget and dense self-attention allocation limits.
    pub fn validate(&self) -> Result<()> {
        self.base.validate()?;
        if self.base.scale != self.scale.to_world_scale() {
            return Err(WorldError::Invalid(format!(
                "DiTWorldConfig: base.scale ({}) does not match DiT scale {} (expected {})",
                self.base.scale,
                self.scale,
                self.scale.to_world_scale()
            )));
        }
        check_range_usize(self.base.context_len, 1, MAX_DIT_CONTEXT_LEN, "DiTWorldConfig: context_len")?;
        let action_size = self.base.action.size();
        check_range_usize(action_size, 1, MAX_DIT_ACTION_SIZE, "DiTWorldConfig: action size")?;
        check_range_usize(self.patch_size, 1, MAX_DIT_PATCH_SIZE, "DiTWorldConfig: patch_size")?;
        check_range_usize(self.embed_dim, 1, MAX_DIT_EMBED_DIM, "DiTWorldConfig: embed_dim")?;
        check_range_usize(self.depth, 1, MAX_DIT_DEPTH, "DiTWorldConfig: depth")?;
        if self.num_heads == 0 || !self.embed_dim.is_multiple_of(self.num_heads) {
            return Err(WorldError::Invalid(format!(
                "DiTWorldConfig: embed_dim ({}) must be divisible by num_heads ({})",
                self.embed_dim, self.num_heads
            )));
        }
        let head_dim = self.embed_dim / self.num_heads;
        if head_dim < 4 || !head_dim.is_multiple_of(4) {
            return Err(WorldError::Invalid(format!(
                "DiTWorldConfig: head_dim ({head_dim} = {} / {}) must be >= 4 and divisible by 4 for RoPE2d",
                self.embed_dim, self.num_heads
            )));
        }
        if self.diff_attn && (head_dim < 8 || !head_dim.is_multiple_of(8)) {
            return Err(WorldError::Invalid(format!(
                "DiTWorldConfig: diff_attn requires head_dim ({head_dim} = {} / {}) >= 8 and divisible by 8 (so qk_head_dim = {} is divisible by 4 for RoPE2d)",
                self.embed_dim,
                self.num_heads,
                head_dim / 2
            )));
        }
        if self.mhc_streams != 0 && !(2..=MAX_DIT_MHC_STREAMS).contains(&self.mhc_streams) {
            return Err(WorldError::Invalid(format!(
                "DiTWorldConfig: mhc_streams must be 0 (disabled) or in 2..={MAX_DIT_MHC_STREAMS}, got {}",
                self.mhc_streams
            )));
        }
        check_range_usize(self.loop_steps, 1, MAX_DIT_LOOP_STEPS, "DiTWorldConfig: loop_steps")?;
        check_half_open_f32(self.mlp_ratio, MAX_DIT_MLP_RATIO, "DiTWorldConfig: mlp_ratio")?;
        check_range_usize(self.base.max_grid_hw, 1, MAX_DIT_GRID_HW, "DiTWorldConfig: max_grid_hw")?;

        match self.estimate_param_elems(action_size) {
            Some(total) if total <= MAX_DIT_PARAM_ELEMS => {}
            Some(total) => {
                return Err(WorldError::Invalid(format!(
                    "DiTWorldConfig: estimated parameter count ({total}) exceeds maximum {MAX_DIT_PARAM_ELEMS}"
                )));
            }
            None => {
                return Err(WorldError::Invalid(
                    "DiTWorldConfig: estimated parameter count overflows usize".into(),
                ));
            }
        }
        if !self.base.latent_space {
            check_divisible_hw(self.base.image_size, self.patch_size, "DiTWorldConfig: image_size")?;
            let [w, h] = self.base.image_size;
            let (w_p, h_p) = ((w as usize) / self.patch_size, (h as usize) / self.patch_size);
            let need_grid = w_p.max(h_p);
            if self.base.max_grid_hw < need_grid {
                return Err(WorldError::Invalid(format!(
                    "DiTWorldConfig: max_grid_hw ({}) must be >= max(W, H) / patch_size ({need_grid})",
                    self.base.max_grid_hw
                )));
            }
            let n_tokens = h_p
                .checked_mul(w_p)
                .ok_or_else(|| WorldError::Invalid("DiTWorldConfig: token count overflows usize".into()))?;
            let attn_heads = if self.diff_attn {
                self.num_heads.checked_mul(2).ok_or_else(|| {
                    WorldError::Invalid("DiTWorldConfig: 2 * num_heads overflows usize".into())
                })?
            } else {
                self.num_heads
            };
            validate_attention_score_budget(1, attn_heads, n_tokens)?;
        }
        Ok(())
    }

    fn estimate_param_elems(&self, action_size: usize) -> Option<usize> {
        let d = self.embed_dim;
        let d2 = d.checked_mul(d)?;
        let p2 = self.patch_size.checked_mul(self.patch_size)?;
        let patch_out = p2.checked_mul(self.base.latent_channels)?;
        let patch_in_elems = self.base.in_channels().checked_mul(p2)?.checked_mul(d)?.checked_add(d)?;
        let ffn_hidden = self.ffn_hidden_dim();
        let diff_extra = if self.diff_attn {
            let hd = d / self.num_heads;
            // `subln.weight` (`hd`) + 4 × `lambda_*` (`hd / 2` each = `2 * hd`).
            hd.checked_mul(3)?
        } else {
            0
        };
        let mhc_extra = if self.mhc_streams >= 2 {
            let s = self.mhc_streams;
            let s2 = s.checked_mul(s)?;
            let out_r = s2.checked_add(s.checked_mul(2)?)?;
            let in_r = s.checked_mul(d)?;
            // Two routers per block (`mhc_attn`, `mhc_mlp`): static biases + dyn norm + dyn proj + 3 alphas.
            let one_router =
                out_r.checked_add(in_r)?.checked_add(out_r.checked_mul(in_r)?)?.checked_add(3)?;
            one_router.checked_mul(2)?
        } else {
            0
        };
        let per_block = d2
            .checked_mul(10)?
            .checked_add(d.checked_mul(6)?)?
            .checked_add(ffn_hidden.checked_mul(3)?.checked_mul(d)?)?
            .checked_add(diff_extra)?
            .checked_add(mhc_extra)?;
        let blocks_elems = per_block.checked_mul(self.depth)?;
        let loop_elems = if self.loop_steps > 1 {
            let sd = self.time_dim();
            let two_d = d.checked_mul(2)?;
            self.loop_steps.checked_mul(sd)?.checked_add(two_d.checked_mul(sd)?)?.checked_add(two_d)?
        } else {
            0
        };
        let slot_dim = (d / self.base.context_len).max(16);
        let action_elems = action_size
            .checked_add(1)?
            .checked_mul(slot_dim)?
            .checked_add(self.base.context_len.checked_mul(slot_dim)?.checked_mul(d)?)?;
        let cond_elems = action_elems
            .checked_add(self.time_dim().checked_mul(d)?.checked_mul(2)?)?
            .checked_add(d2.checked_mul(4)?)?;
        let head_elems = patch_out
            .checked_mul(d)?
            .checked_add(patch_out)?
            .checked_add(d2.checked_mul(if self.base.predict_reward_done { 5 } else { 2 })?)?;
        let mem_elems = if self.base.memory_channels > 0 {
            let m = self.base.memory_channels;
            match self.base.memory_kind {
                MemoryKind::ConvGru => {
                    let two_m = m.checked_mul(2)?;
                    d.checked_mul(m)?
                        .checked_mul(2)?
                        .checked_add(two_m.checked_mul(two_m)?.checked_mul(9)?)?
                        .checked_add(m.checked_mul(two_m)?.checked_mul(9)?)?
                        .checked_add(d.checked_mul(3)?)?
                        .checked_add(m.checked_mul(6)?)?
                }
                MemoryKind::DeltaNet => {
                    let h = crate::model::default_delta_heads(m);
                    d.checked_mul(m)?
                        .checked_mul(4)?
                        .checked_add(d.checked_mul(h)?.checked_mul(3)?)?
                        .checked_add(d.checked_mul(3)?)?
                        .checked_add(m.checked_mul(5)?)?
                        .checked_add(h.checked_mul(2)?)?
                }
            }
        } else {
            0
        };
        patch_in_elems
            .checked_add(blocks_elems)?
            .checked_add(loop_elems)?
            .checked_add(cond_elems)?
            .checked_add(head_elems)?
            .checked_add(mem_elems)
    }
}
