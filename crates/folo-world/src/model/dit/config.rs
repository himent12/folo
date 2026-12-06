//! Scale presets ([`DiTScale`]) and validated configuration ([`DiTWorldConfig`]) for
//! [`super::DiTWorldModel`].

use std::fmt;
use std::str::FromStr;

use serde::{Deserialize, Serialize};

use crate::config::{WorldActionConfig, WorldModelConfig, WorldScale};
use crate::error::{Result, WorldError};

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
    /// Canonical architecture identifier.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::TinyTest => "folo-dit-tiny",
            Self::Nano => "folo-dit-n",
            Self::Small => "folo-dit-s",
            Self::Medium => "folo-dit-m",
        }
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
        match self {
            Self::TinyTest => WorldScale::TinyTest,
            Self::Nano => WorldScale::Nano,
            Self::Small => WorldScale::Small,
            Self::Medium => WorldScale::Medium,
        }
    }

    /// Token embedding width `D` for this preset.
    pub const fn embed_dim(self) -> usize {
        match self {
            Self::TinyTest => 128,
            Self::Nano => 256,
            Self::Small => 384,
            Self::Medium => 512,
        }
    }

    /// Number of [`super::DiTBlock`] layers for this preset.
    pub const fn depth(self) -> usize {
        match self {
            Self::TinyTest => 2,
            Self::Nano => 6,
            Self::Small => 8,
            Self::Medium => 12,
        }
    }

    /// Number of attention heads for this preset (`embed_dim / num_heads` is divisible by 4).
    pub const fn num_heads(self) -> usize {
        match self {
            Self::TinyTest => 4,
            Self::Nano => 4,
            Self::Small => 6,
            Self::Medium => 8,
        }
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
        let mut base = WorldModelConfig::new(scale.to_world_scale(), image_size, context_len, action);
        let need_patch_grid = (image_size[0].max(image_size[1]) as usize).div_ceil(patch_size);
        base.max_grid_hw = base.max_grid_hw.max(need_patch_grid);
        Self {
            base,
            scale,
            patch_size,
            embed_dim: scale.embed_dim(),
            depth: scale.depth(),
            num_heads: scale.num_heads(),
            mlp_ratio: DEFAULT_DIT_MLP_RATIO,
        }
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
        if self.base.context_len > MAX_DIT_CONTEXT_LEN {
            return Err(WorldError::Invalid(format!(
                "DiTWorldConfig: context_len must be in 1..={MAX_DIT_CONTEXT_LEN}, got {}",
                self.base.context_len
            )));
        }
        let action_size = self.base.action.size();
        if action_size > MAX_DIT_ACTION_SIZE || action_size.checked_add(1).is_none() {
            return Err(WorldError::Invalid(format!(
                "DiTWorldConfig: action size must be in 1..={MAX_DIT_ACTION_SIZE}, got {action_size}"
            )));
        }
        if self.patch_size == 0 || self.patch_size > MAX_DIT_PATCH_SIZE {
            return Err(WorldError::Invalid(format!(
                "DiTWorldConfig: patch_size must be in 1..={MAX_DIT_PATCH_SIZE}, got {}",
                self.patch_size
            )));
        }
        if self.embed_dim == 0 || self.embed_dim > MAX_DIT_EMBED_DIM {
            return Err(WorldError::Invalid(format!(
                "DiTWorldConfig: embed_dim must be in 1..={MAX_DIT_EMBED_DIM}, got {}",
                self.embed_dim
            )));
        }
        if self.depth == 0 || self.depth > MAX_DIT_DEPTH {
            return Err(WorldError::Invalid(format!(
                "DiTWorldConfig: depth must be in 1..={MAX_DIT_DEPTH}, got {}",
                self.depth
            )));
        }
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
        if !self.mlp_ratio.is_finite() || self.mlp_ratio <= 0.0 || self.mlp_ratio > MAX_DIT_MLP_RATIO {
            return Err(WorldError::Invalid(format!(
                "DiTWorldConfig: mlp_ratio must be finite and in (0.0, {MAX_DIT_MLP_RATIO}], got {}",
                self.mlp_ratio
            )));
        }
        if self.base.max_grid_hw == 0 || self.base.max_grid_hw > MAX_DIT_GRID_HW {
            return Err(WorldError::Invalid(format!(
                "DiTWorldConfig: max_grid_hw must be in 1..={MAX_DIT_GRID_HW}, got {}",
                self.base.max_grid_hw
            )));
        }
        // Checked total parameter element count across every submodule so construction cannot
        // panic or OOM on validated configs.
        let d = self.embed_dim;
        let p2 = self
            .patch_size
            .checked_mul(self.patch_size)
            .ok_or_else(|| WorldError::Invalid("DiTWorldConfig: patch_size^2 overflows usize".into()))?;
        let patch_out = p2.checked_mul(self.base.latent_channels).ok_or_else(|| {
            WorldError::Invalid("DiTWorldConfig: unpatchify output dim overflows usize".into())
        })?;
        let patch_in_elems = self
            .base
            .in_channels()
            .checked_mul(p2)
            .and_then(|v| v.checked_mul(d))
            .and_then(|v| v.checked_add(d));
        let ffn_hidden = self.ffn_hidden_dim();
        let per_block_elems = d
            .checked_mul(6)
            .and_then(|d6| d6.checked_mul(d))
            .and_then(|adaln| adaln.checked_add(d.checked_mul(6)?))
            .and_then(|acc| acc.checked_add(d.checked_mul(3)?.checked_mul(d)?))
            .and_then(|acc| acc.checked_add(d.checked_mul(d)?))
            .and_then(|acc| acc.checked_add(ffn_hidden.checked_mul(3)?.checked_mul(d)?));
        let blocks_elems = per_block_elems.and_then(|per| per.checked_mul(self.depth));
        let slot_dim = (d / self.base.context_len).max(16);
        let action_elems = action_size
            .checked_add(1)
            .and_then(|rows| rows.checked_mul(slot_dim))
            .and_then(|e| e.checked_add(self.base.context_len.checked_mul(slot_dim)?.checked_mul(d)?));
        let cond_elems = action_elems.and_then(|ae| {
            let td = self.time_dim();
            let mlp = td.checked_mul(d)?.checked_mul(2)?.checked_add(d.checked_mul(d)?.checked_mul(4)?)?;
            ae.checked_add(mlp)
        });
        let head_elems = patch_out
            .checked_mul(d)
            .and_then(|fp| fp.checked_add(patch_out))
            .and_then(|acc| acc.checked_add(d.checked_mul(2)?.checked_mul(d)?))
            .and_then(|acc| {
                if self.base.predict_reward_done {
                    acc.checked_add(d.checked_mul(3)?.checked_mul(d)?)
                } else {
                    Some(acc)
                }
            });
        let mem_elems = if self.base.memory_channels > 0 {
            let m = self.base.memory_channels;
            let m2 = m.checked_mul(2);
            m2.and_then(|two_m| {
                let io_proj = d.checked_mul(m)?.checked_mul(2)?;
                let gates = two_m.checked_mul(two_m)?.checked_mul(9)?;
                let cand = m.checked_mul(two_m)?.checked_mul(9)?;
                let norms_and_biases = d.checked_mul(3)?.checked_add(m.checked_mul(6)?)?;
                io_proj.checked_add(gates)?.checked_add(cand)?.checked_add(norms_and_biases)
            })
        } else {
            Some(0)
        };
        let total_elems = patch_in_elems
            .and_then(|a| a.checked_add(blocks_elems?))
            .and_then(|a| a.checked_add(cond_elems?))
            .and_then(|a| a.checked_add(head_elems?))
            .and_then(|a| a.checked_add(mem_elems?));
        match total_elems {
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
        let [w, h] = self.base.image_size;
        if !self.base.latent_space {
            let (wu, hu) = (w as usize, h as usize);
            if wu < self.patch_size
                || hu < self.patch_size
                || !wu.is_multiple_of(self.patch_size)
                || !hu.is_multiple_of(self.patch_size)
            {
                return Err(WorldError::Invalid(format!(
                    "DiTWorldConfig: image_size {w}x{h} must be >= patch_size ({}) and divisible by it",
                    self.patch_size
                )));
            }
            let (w_p, h_p) = (wu / self.patch_size, hu / self.patch_size);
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
            validate_attention_score_budget(1, self.num_heads, n_tokens)?;
        }
        Ok(())
    }
}
