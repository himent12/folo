//! Building blocks for [`crate::FlowWorldModel`]: conditioning embedding ([`CondEmbed`]), AdaGN residual
//! block ([`AdaGnResBlock`]), 2-D RoPE bottleneck attention ([`BottleneckAttnBlock`]), and auxiliary
//! symlog reward & done head ([`RewardDoneHead`]).

use folo_core::rng::Rng;
use folo_core::{DType, NormAct, Tensor};
use folo_nn::{
    Conv2d, Conv2dConfig, Embedding, FiLM, Forward, GroupNorm, Linear, Module, MultiHeadAttention,
    MultiHeadAttentionConfig, RoPE2d, SinusoidalTimeEmbedding,
};

use super::match_dtype;
use crate::config::WorldActionConfig;
use crate::error::{Result, WorldError};

/// Scale factor mapping unit flow/noise scalars `[0, 1]` to `[0, 1000]` before sinusoidal encoding.
const TIME_SCALE: f32 = 1000.0;

/// Action encoder branch inside [`CondEmbed`], supporting full `context_len`-step action history
/// (`[B, L]` discrete or `[B, L, dim]` / `[B, L, dim + 1]` continuous) as well as single-action
/// inputs (`[B]` or `[B, dim]` / `[B, dim + 1]`, left-padded with null tokens on-device).
pub enum ActionEncoder {
    /// Discrete action lookup table `[num_actions + 1, slot_dim]` + projection `Linear(L * slot_dim, cond_dim)`
    /// (index `num_actions` is the CFG / missing-history null token).
    Discrete {
        /// Per-step token embedding table.
        emb: Embedding,
        /// Temporal concatenation projection (`context_len * slot_dim -> cond_dim`).
        proj: Linear,
        /// Number of valid discrete actions (null token index).
        num_actions: usize,
        /// Number of action history slots `L == context_len`.
        context_len: usize,
        /// Embedding width per action slot.
        slot_dim: usize,
    },
    /// Legacy `spec = 1` discrete action lookup table `[num_actions + 1, cond_dim]` (single current action).
    DiscreteV1 {
        /// Token embedding table directly in `cond_dim`.
        emb: Embedding,
        /// Number of valid discrete actions (null token index).
        num_actions: usize,
        /// Model context length `L` (for validating optional `[B, L]` inputs).
        context_len: usize,
    },
    /// Continuous action encoder `Linear(dim + 1, slot_dim) -> GELU -> flatten(L * slot_dim) -> Linear(L * slot_dim, cond_dim)`.
    ///
    /// The extra trailing feature per step is a conditioning-present flag (`1.0` for real actions, `0.0` for
    /// CFG dropout or absent pre-reset history), keeping genuine zero actions distinct from dropped conditioning.
    Continuous {
        /// Per-step projection (`dim + 1 -> slot_dim`).
        fc1: Linear,
        /// Temporal fusion projection (`context_len * slot_dim -> cond_dim`).
        fc2: Linear,
        /// Expected continuous action dimension (without the trailing conditioning flag).
        dim: usize,
        /// Number of action history slots `L == context_len`.
        context_len: usize,
        /// Per-step hidden width.
        slot_dim: usize,
    },
    /// Legacy `spec = 1` continuous action MLP `Linear(dim + 1, cond_dim) -> GELU -> Linear(cond_dim, cond_dim)`
    /// (single current action).
    ContinuousV1 {
        /// First projection (`dim + 1 -> cond_dim`).
        fc1: Linear,
        /// Second projection (`cond_dim -> cond_dim`).
        fc2: Linear,
        /// Expected continuous action dimension (without the trailing conditioning flag).
        dim: usize,
        /// Model context length `L` (for validating optional `[B, L, dim(+1)]` inputs).
        context_len: usize,
    },
}

impl ActionEncoder {
    /// Construct an action encoder matching `cfg` across `context_len` temporal action slots
    /// (current [`crate::WORLD_FORMAT_SPEC`]).
    pub fn new(cfg: &WorldActionConfig, cond_dim: usize, context_len: usize, rng: &mut Rng) -> Result<Self> {
        Self::new_with_spec(cfg, cond_dim, context_len, crate::io::WORLD_FORMAT_SPEC, rng)
    }

    /// Construct an action encoder for a specific `.folo` world format `format_spec` (`1`, `2`, or `3`).
    pub(crate) fn new_with_spec(
        cfg: &WorldActionConfig,
        cond_dim: usize,
        context_len: usize,
        format_spec: u32,
        rng: &mut Rng,
    ) -> Result<Self> {
        cfg.validate()?;
        if context_len == 0 {
            return Err(WorldError::Invalid("ActionEncoder: context_len must be >= 1".into()));
        }
        if format_spec == crate::io::WORLD_FORMAT_SPEC_V1 {
            return Ok(match *cfg {
                WorldActionConfig::Discrete { num_actions } => {
                    let weight =
                        folo_nn::init::normal([num_actions + 1, cond_dim], 0.5, rng).requires_grad_();
                    let emb = Embedding::from_tensor(weight)?;
                    Self::DiscreteV1 { emb, num_actions, context_len }
                }
                WorldActionConfig::Continuous { dim } => {
                    let fc1 = Linear::new(dim + 1, cond_dim, true, rng);
                    let fc2 = Linear::new(cond_dim, cond_dim, true, rng);
                    Self::ContinuousV1 { fc1, fc2, dim, context_len }
                }
            });
        }
        let slot_dim = (cond_dim / context_len).max(16);
        let flat_dim = context_len * slot_dim;
        Ok(match *cfg {
            WorldActionConfig::Discrete { num_actions } => {
                // Match the O(1) scale of the sinusoidal time/tau MLP outputs so action conditioning
                // receives immediate, balanced gradients alongside flow time `t`.
                let weight = folo_nn::init::normal([num_actions + 1, slot_dim], 0.5, rng).requires_grad_();
                let emb = Embedding::from_tensor(weight)?;
                let proj = Linear::new(flat_dim, cond_dim, true, rng);
                Self::Discrete { emb, proj, num_actions, context_len, slot_dim }
            }
            WorldActionConfig::Continuous { dim } => {
                let fc1 = Linear::new(dim + 1, slot_dim, true, rng);
                let fc2 = Linear::new(flat_dim, cond_dim, true, rng);
                Self::Continuous { fc1, fc2, dim, context_len, slot_dim }
            }
        })
    }

    /// Encode `action` into `[B, cond_dim]`.
    ///
    /// - Discrete: accepts `[B, L]` (full action history ending with the current action) or `[B]` / `[B, 1]`
    ///   (single current action, left-padded on-device with `L - 1` null tokens `num_actions`).
    /// - Continuous: accepts `[B, L, dim]`, `[B, L, dim + 1]`, `[B, dim]`, or `[B, dim + 1]` (single-step
    ///   inputs are left-padded on-device with `L - 1` unconditioned `[0..0, 0.0]` slots).
    pub fn forward(&self, action: &Tensor, batch: usize) -> Result<Tensor> {
        match self {
            Self::DiscreteV1 { emb, num_actions, context_len } => {
                if !matches!(action.dtype(), DType::U32 | DType::I64) {
                    return Err(WorldError::Invalid(format!(
                        "discrete action must have dtype U32 or I64, got {}",
                        action.dtype()
                    )));
                }
                let ids = match action.dims() {
                    [b] if *b == batch => action.clone(),
                    [b, 1] if *b == batch => action.reshape([batch])?,
                    [b, l] if *b == batch && *l == *context_len => {
                        action.narrow(1, context_len - 1, 1)?.reshape([batch])?
                    }
                    dims => {
                        return Err(WorldError::Invalid(format!(
                            "discrete action must have shape [{batch}], [{batch}, 1], or [{batch}, {context_len}], got {dims:?} (num_actions={num_actions})"
                        )));
                    }
                };
                Ok(emb.forward(&ids)?)
            }
            Self::Discrete { emb, proj, num_actions, context_len, slot_dim } => {
                if !matches!(action.dtype(), DType::U32 | DType::I64) {
                    return Err(WorldError::Invalid(format!(
                        "discrete action must have dtype U32 or I64, got {}",
                        action.dtype()
                    )));
                }
                let seq = match action.dims() {
                    [b, l] if *b == batch && *l == *context_len => action.clone(),
                    [b] if *b == batch => {
                        let cur = action.reshape([batch, 1])?;
                        if *context_len == 1 {
                            cur
                        } else {
                            let pad = Tensor::full_with(
                                [batch, context_len - 1],
                                *num_actions as f64,
                                cur.dtype(),
                                cur.device(),
                            )?;
                            Tensor::cat(&[pad, cur], 1)?
                        }
                    }
                    [b, 1] if *b == batch => {
                        if *context_len == 1 {
                            action.clone()
                        } else {
                            let pad = Tensor::full_with(
                                [batch, context_len - 1],
                                *num_actions as f64,
                                action.dtype(),
                                action.device(),
                            )?;
                            Tensor::cat(&[pad, action.clone()], 1)?
                        }
                    }
                    dims => {
                        return Err(WorldError::Invalid(format!(
                            "discrete action must have shape [{batch}, {context_len}], [{batch}], or [{batch}, 1], got {dims:?} (num_actions={num_actions})"
                        )));
                    }
                };
                let flat_ids = seq.reshape([batch * context_len])?;
                let embedded = emb.forward(&flat_ids)?.reshape([batch, context_len * slot_dim])?;
                Ok(proj.forward(&embedded)?)
            }
            Self::Continuous { fc1, fc2, dim, context_len, slot_dim } => {
                let dt = fc1.weight.dtype();
                let a = match_dtype(action, dt)?;
                let seq_with_flag = match a.dims() {
                    [b, l, d] if *b == batch && *l == *context_len && *d == *dim => {
                        let flag = Tensor::full_with([batch, *context_len, 1], 1.0, dt, a.device())?;
                        Tensor::cat(&[a, flag], 2)?
                    }
                    [b, l, d] if *b == batch && *l == *context_len && *d == *dim + 1 => a,
                    [b, d] if *b == batch && (*d == *dim || *d == *dim + 1) => {
                        let cur = if *d == *dim {
                            let flag = Tensor::full_with([batch, 1], 1.0, dt, a.device())?;
                            Tensor::cat(&[a, flag], 1)?
                        } else {
                            a
                        };
                        let cur_3d = cur.reshape([batch, 1, dim + 1])?;
                        if *context_len == 1 {
                            cur_3d
                        } else {
                            let pad =
                                Tensor::zeros_with([batch, context_len - 1, dim + 1], dt, cur_3d.device())?;
                            Tensor::cat(&[pad, cur_3d], 1)?
                        }
                    }
                    dims => {
                        return Err(WorldError::Invalid(format!(
                            "continuous action must have shape [{batch}, {context_len}, {dim}|{}] or [{batch}, {dim}|{}], got {dims:?}",
                            dim + 1,
                            dim + 1
                        )));
                    }
                };
                let flat = seq_with_flag.reshape([batch * context_len, dim + 1])?;
                let h = fc1.forward(&flat)?.gelu()?.reshape([batch, context_len * slot_dim])?;
                Ok(fc2.forward(&h)?)
            }
            Self::ContinuousV1 { fc1, fc2, dim, context_len } => {
                let dt = fc1.weight.dtype();
                let a = match_dtype(action, dt)?;
                let with_flag = match a.dims() {
                    [b, d] if *b == batch && *d == *dim => {
                        let flag = Tensor::full_with([batch, 1], 1.0, dt, a.device())?;
                        Tensor::cat(&[a, flag], 1)?
                    }
                    [b, d] if *b == batch && *d == *dim + 1 => a,
                    [b, l, d] if *b == batch && *l == *context_len && (*d == *dim || *d == *dim + 1) => {
                        let last = a.narrow(1, context_len - 1, 1)?.reshape([batch, *d])?;
                        if *d == *dim {
                            let flag = Tensor::full_with([batch, 1], 1.0, dt, last.device())?;
                            Tensor::cat(&[last, flag], 1)?
                        } else {
                            last
                        }
                    }
                    dims => {
                        return Err(WorldError::Invalid(format!(
                            "continuous action must have shape [{batch}, {dim}|{}] or [{batch}, {context_len}, {dim}|{}], got {dims:?}",
                            dim + 1,
                            dim + 1
                        )));
                    }
                };
                let h = fc1.forward(&with_flag)?.gelu()?;
                Ok(fc2.forward(&h)?)
            }
        }
    }
}

impl Module for ActionEncoder {
    fn visit_children(&self, f: &mut dyn FnMut(&str, &dyn Module)) {
        match self {
            Self::Discrete { emb, proj, .. } => {
                f("emb", emb);
                f("proj", proj);
            }
            Self::DiscreteV1 { emb, .. } => {
                f("emb", emb);
            }
            Self::Continuous { fc1, fc2, .. } | Self::ContinuousV1 { fc1, fc2, .. } => {
                f("fc1", fc1);
                f("fc2", fc2);
            }
        }
    }
}

/// Joint conditioning module encoding flow time `t`, context noise `tau`, and `action` into `[B, cond_dim]`.
pub struct CondEmbed {
    /// Sinusoidal encoder for flow time `t`.
    pub time_emb: SinusoidalTimeEmbedding,
    /// First projection for `t`.
    pub time_fc1: Linear,
    /// Second projection for `t`.
    pub time_fc2: Linear,
    /// Sinusoidal encoder for context noise level `tau`.
    pub tau_emb: SinusoidalTimeEmbedding,
    /// First projection for `tau`.
    pub tau_fc1: Linear,
    /// Second projection for `tau`.
    pub tau_fc2: Linear,
    /// Discrete or continuous action encoder.
    pub action: ActionEncoder,
    /// Joint fusion MLP layer 1.
    pub out_fc1: Linear,
    /// Joint fusion MLP layer 2.
    pub out_fc2: Linear,
}

impl CondEmbed {
    /// Create a [`CondEmbed`] module with sinusoidal width `time_dim`, output width `cond_dim`, and
    /// `context_len` temporal action history slots (current [`crate::WORLD_FORMAT_SPEC`]).
    pub fn new(
        time_dim: usize,
        cond_dim: usize,
        context_len: usize,
        action_cfg: &WorldActionConfig,
        rng: &mut Rng,
    ) -> Result<Self> {
        Self::new_with_spec(time_dim, cond_dim, context_len, action_cfg, crate::io::WORLD_FORMAT_SPEC, rng)
    }

    /// Create a [`CondEmbed`] module matching `.folo` world format `format_spec` (`1`, `2`, or `3`).
    pub(crate) fn new_with_spec(
        time_dim: usize,
        cond_dim: usize,
        context_len: usize,
        action_cfg: &WorldActionConfig,
        format_spec: u32,
        rng: &mut Rng,
    ) -> Result<Self> {
        let time_emb = SinusoidalTimeEmbedding::new(time_dim)?;
        let time_fc1 = Linear::new(time_dim, cond_dim, true, rng);
        let time_fc2 = Linear::new(cond_dim, cond_dim, true, rng);
        let tau_emb = SinusoidalTimeEmbedding::new(time_dim)?;
        let tau_fc1 = Linear::new(time_dim, cond_dim, true, rng);
        let tau_fc2 = Linear::new(cond_dim, cond_dim, true, rng);
        let action = ActionEncoder::new_with_spec(action_cfg, cond_dim, context_len, format_spec, rng)?;
        let out_fc1 = Linear::new(cond_dim, cond_dim, true, rng);
        let out_fc2 = Linear::new(cond_dim, cond_dim, true, rng);
        Ok(Self { time_emb, time_fc1, time_fc2, tau_emb, tau_fc1, tau_fc2, action, out_fc1, out_fc2 })
    }

    /// Encode `(t, tau, action)` into a `[B, cond_dim]` conditioning vector.
    pub fn forward(&self, t: &Tensor, tau: &Tensor, action: &Tensor, batch: usize) -> Result<Tensor> {
        let t_scaled = t.mul_scalar(TIME_SCALE)?;
        let te = self.time_emb.forward(&t_scaled)?;
        let te = match_dtype(&te, self.time_fc1.weight.dtype())?;
        let ht = self.time_fc2.forward(&self.time_fc1.forward(&te)?.gelu()?)?;

        let tau_scaled = tau.mul_scalar(TIME_SCALE)?;
        let ue = self.tau_emb.forward(&tau_scaled)?;
        let ue = match_dtype(&ue, self.tau_fc1.weight.dtype())?;
        let hu = self.tau_fc2.forward(&self.tau_fc1.forward(&ue)?.gelu()?)?;

        let ha = self.action.forward(action, batch)?;
        let target_dt = ht.dtype();
        let sum = ht.add(&match_dtype(&hu, target_dt)?)?.add(&match_dtype(&ha, target_dt)?)?;
        let h = self.out_fc1.forward(&sum)?.gelu()?;
        Ok(self.out_fc2.forward(&h)?)
    }
}

impl Module for CondEmbed {
    fn visit_children(&self, f: &mut dyn FnMut(&str, &dyn Module)) {
        f("time_emb", &self.time_emb);
        f("time_fc1", &self.time_fc1);
        f("time_fc2", &self.time_fc2);
        f("tau_emb", &self.tau_emb);
        f("tau_fc1", &self.tau_fc1);
        f("tau_fc2", &self.tau_fc2);
        f("action", &self.action);
        f("out_fc1", &self.out_fc1);
        f("out_fc2", &self.out_fc2);
    }
}

/// AdaGN residual block: `GroupNorm -> GELU -> Conv3x3 -> GroupNorm -> FiLM(AdaGN) -> GELU -> Conv3x3 + skip`.
pub struct AdaGnResBlock {
    /// Input group normalisation.
    pub norm1: GroupNorm,
    /// First 3×3 convolution (`in_ch -> out_ch`).
    pub conv1: Conv2d,
    /// Post-conv group normalisation (before FiLM).
    pub norm2: GroupNorm,
    /// Zero-initialised AdaGN FiLM modulation (`cond_dim -> 2 * out_ch`).
    pub film: FiLM,
    /// Second 3×3 convolution (`out_ch -> out_ch`).
    pub conv2: Conv2d,
    /// Optional 1×1 skip projection when `in_ch != out_ch`.
    pub skip: Option<Conv2d>,
}

impl AdaGnResBlock {
    /// Construct an [`AdaGnResBlock`] with `groups` GroupNorm groups and `cond_dim` FiLM conditioning.
    pub fn new(in_ch: usize, out_ch: usize, cond_dim: usize, groups: usize, rng: &mut Rng) -> Result<Self> {
        let g1 = groups.min(in_ch);
        let g2 = groups.min(out_ch);
        let norm1 = GroupNorm::new(g1, in_ch)?;
        let conv1 = Conv2d::try_new(Conv2dConfig::new(in_ch, out_ch, 3).padding(1), rng)?;
        let norm2 = GroupNorm::new(g2, out_ch)?;
        let film = FiLM::new(cond_dim, out_ch)?;
        let conv2 = Conv2d::try_new(Conv2dConfig::new(out_ch, out_ch, 3).padding(1), rng)?;
        let skip = if in_ch != out_ch {
            Some(Conv2d::try_new(Conv2dConfig::new(in_ch, out_ch, 1).padding(0), rng)?)
        } else {
            None
        };
        Ok(Self { norm1, conv1, norm2, film, conv2, skip })
    }

    /// Run forward pass on `x` (`[B, in_ch, H, W]`) conditioned on `cond` (`[B, cond_dim]`).
    pub fn forward(&self, x: &Tensor, cond: &Tensor) -> Result<Tensor> {
        let h = self.norm1.forward_act(x, NormAct::Gelu)?;
        let h = self.conv1.forward(&h)?;
        let (scale, shift) = self.film.project(cond)?;
        let h = self.norm2.forward_film_act(&h, Some(&scale), Some(&shift), NormAct::Gelu)?;
        let res = match &self.skip {
            Some(proj) => proj.forward(x)?,
            None => x.clone(),
        };
        let res = match_dtype(&res, h.dtype())?;
        let p = self.conv2.config().params();
        Ok(h.conv2d_add(&self.conv2.weight, self.conv2.bias.as_ref(), &res, &p)?)
    }
}

impl Module for AdaGnResBlock {
    fn visit_children(&self, f: &mut dyn FnMut(&str, &dyn Module)) {
        f("norm1", &self.norm1);
        f("conv1", &self.conv1);
        f("norm2", &self.norm2);
        f("film", &self.film);
        f("conv2", &self.conv2);
        if let Some(skip) = &self.skip {
            f("skip", skip);
        }
    }
}

/// Bottleneck 2-D spatial self-attention block with QK-RMSNorm and 2-D RoPE.
pub struct BottleneckAttnBlock {
    /// Pre-attention group normalisation.
    pub norm: GroupNorm,
    /// Multi-head spatial self-attention (`qk_norm = true`).
    pub attn: MultiHeadAttention,
}

impl BottleneckAttnBlock {
    /// Construct a bottleneck attention block for `channels`, `num_heads`, and `groups`.
    pub fn new(channels: usize, num_heads: usize, groups: usize, rng: &mut Rng) -> Result<Self> {
        let norm = GroupNorm::new(groups.min(channels), channels)?;
        let attn = MultiHeadAttention::try_new(
            MultiHeadAttentionConfig::new(channels, num_heads).qk_norm(true),
            rng,
        )?;
        Ok(Self { norm, attn })
    }

    /// Run `x + attn(norm(x), rope2d)` on `[B, C, H, W]`.
    pub fn forward(&self, x: &Tensor, rope2d: &RoPE2d) -> Result<Tensor> {
        let h = self.norm.forward(x)?;
        let out = self.attn.forward_2d(&h, Some(rope2d))?;
        let x_cast = match_dtype(x, out.dtype())?;
        Ok(x_cast.add(&out)?)
    }
}

impl Module for BottleneckAttnBlock {
    fn visit_children(&self, f: &mut dyn FnMut(&str, &dyn Module)) {
        f("norm", &self.norm);
        f("attn", &self.attn);
    }
}

/// Pooling & feature-tap layout for [`RewardDoneHead`] across `.folo` world format specs.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum RewardDoneMode {
    /// Legacy spec 1: GAP over `mid.res1` + `cond` (`c3 + cond_dim`).
    MidMeanV1,
    /// Legacy spec 2: GAP + GMP over `mid.res1` + `cond` (`2 * c3 + cond_dim`).
    MidMeanMaxV2,
    /// Current spec 3: GAP + GMP over `mid.res1` (`H/8`) AND GAP + GMP over full-res decoder output
    /// (`H×W`) + `cond` (`2 * c3 + 2 * c0 + cond_dim`).
    MultiScaleV3,
}

/// Auxiliary symlog reward and 2-class terminal (`done`) head tapping bottleneck features `mid.res1`
/// (and, in spec 3, the full-resolution decoder output feature map right before `out_conv`) + `cond`.
pub struct RewardDoneHead {
    /// Hidden projection:
    /// - spec 3: `Linear(2 * c3 + 2 * c0 + cond_dim, cond_dim)`
    /// - spec 2: `Linear(2 * c3 + cond_dim, cond_dim)`
    /// - spec 1: `Linear(c3 + cond_dim, cond_dim)`
    pub fc1: Linear,
    /// Scalar symlog reward output `Linear(cond_dim, 1)`.
    pub reward_out: Linear,
    /// 2-class done logits output `Linear(cond_dim, 2)` (`[running, done]`).
    pub done_out: Linear,
    mode: RewardDoneMode,
}

impl RewardDoneHead {
    /// Construct a multi-scale spec-3 [`RewardDoneHead`] consuming bottleneck (`mid_dim`), full-res
    /// decoder (`out_dim`), and conditioning (`cond_dim`) features.
    pub fn new(mid_dim: usize, out_dim: usize, cond_dim: usize, rng: &mut Rng) -> Result<Self> {
        Self::new_for_spec(mid_dim, out_dim, cond_dim, crate::io::WORLD_FORMAT_SPEC, rng)
    }

    /// Construct a [`RewardDoneHead`] matching `.folo` world format `format_spec` (`1`, `2`, or `3`).
    pub(crate) fn new_for_spec(
        mid_dim: usize,
        out_dim: usize,
        cond_dim: usize,
        format_spec: u32,
        rng: &mut Rng,
    ) -> Result<Self> {
        if mid_dim == 0 || cond_dim == 0 {
            return Err(WorldError::Invalid(format!(
                "RewardDoneHead: mid_dim ({mid_dim}) and cond_dim ({cond_dim}) must be > 0"
            )));
        }
        let (mode, in_dim) = match format_spec {
            crate::io::WORLD_FORMAT_SPEC_V1 => (RewardDoneMode::MidMeanV1, mid_dim + cond_dim),
            crate::io::WORLD_FORMAT_SPEC_V2 => (RewardDoneMode::MidMeanMaxV2, 2 * mid_dim + cond_dim),
            crate::io::WORLD_FORMAT_SPEC => {
                if out_dim == 0 {
                    return Err(WorldError::Invalid("RewardDoneHead (spec 3): out_dim must be > 0".into()));
                }
                (RewardDoneMode::MultiScaleV3, 2 * mid_dim + 2 * out_dim + cond_dim)
            }
            other => {
                return Err(WorldError::Invalid(format!("unsupported RewardDoneHead format spec {other}")));
            }
        };
        let fc1 = Linear::new(in_dim, cond_dim, true, rng);
        let reward_out = Linear::new(cond_dim, 1, true, rng);
        let done_out = Linear::new(cond_dim, 2, true, rng);
        Ok(Self { fc1, reward_out, done_out, mode })
    }

    /// Predict `(reward_symlog [B, 1], done_logits [B, 2])` from `mid_feat [B, c3, H/8, W/8]`,
    /// optional full-resolution decoder feature map `out_feat [B, c0, H, W]` (required for spec 3),
    /// and `cond [B, cond_dim]`.
    pub fn forward(
        &self,
        mid_feat: &Tensor,
        out_feat: Option<&Tensor>,
        cond: &Tensor,
    ) -> Result<(Tensor, Tensor)> {
        let mid_mean = mid_feat.mean([2, 3], false)?;
        let target_dt = mid_mean.dtype();
        let cond_c = match_dtype(cond, target_dt)?;
        let joined = match self.mode {
            RewardDoneMode::MidMeanV1 => Tensor::cat(&[mid_mean, cond_c], 1)?,
            RewardDoneMode::MidMeanMaxV2 => {
                let mid_max = spatial_max_safe(mid_feat, target_dt)?;
                Tensor::cat(&[mid_mean, mid_max, cond_c], 1)?
            }
            RewardDoneMode::MultiScaleV3 => {
                let out = out_feat.ok_or_else(|| {
                    WorldError::Invalid(
                        "RewardDoneHead (spec 3): full-resolution decoder feature map is required".into(),
                    )
                })?;
                let mid_max = spatial_max_safe(mid_feat, target_dt)?;
                let out_mean = match_dtype(&out.mean([2, 3], false)?, target_dt)?;
                let out_max = spatial_max_safe(out, target_dt)?;
                Tensor::cat(&[mid_mean, mid_max, out_mean, out_max, cond_c], 1)?
            }
        };
        let h = self.fc1.forward(&joined)?.gelu()?;
        let reward = self.reward_out.forward(&h)?;
        let done_logits = self.done_out.forward(&h)?;
        Ok((reward, done_logits))
    }
}

/// Global spatial max pooling over `[H, W]`, promoting F16 training activations to F32 so large
/// tied-maximum regions (e.g. `256×256` constant channels = 65,536 ties > F16 max 65,504) never
/// overflow the tie-count denominator in `max` backward under AMP.
fn spatial_max_safe(x: &Tensor, target_dt: DType) -> Result<Tensor> {
    let raw = if x.dtype() == DType::F16 && x.requires_grad() {
        x.to_dtype(DType::F32)?.max([2, 3], false)?
    } else {
        x.max([2, 3], false)?
    };
    match_dtype(&raw, target_dt)
}

impl Module for RewardDoneHead {
    fn visit_children(&self, f: &mut dyn FnMut(&str, &dyn Module)) {
        f("fc1", &self.fc1);
        f("reward_out", &self.reward_out);
        f("done_out", &self.done_out);
    }
}
