//! Building blocks for [`crate::FlowWorldModel`]: conditioning embedding ([`CondEmbed`]), AdaGN residual
//! block ([`AdaGnResBlock`]), 2-D RoPE bottleneck attention ([`BottleneckAttnBlock`]), and auxiliary
//! symlog reward & done head ([`RewardDoneHead`]).

use folo_core::rng::Rng;
use folo_core::{DType, NormAct, Tensor};
use folo_nn::{
    Conv2d, Conv2dConfig, Embedding, FiLM, Forward, GroupNorm, Linear, Module, MultiHeadAttention,
    MultiHeadAttentionConfig, RoPE2d, SinusoidalTimeEmbedding,
};

use super::{fused_ops, match_dtype, match_dtype_into, project_reward_done};
use crate::config::WorldActionConfig;
use crate::error::{Result, WorldError, check_pos_usize};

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
        check_pos_usize(context_len, "ActionEncoder: context_len")?;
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
                let ids = prepare_discrete_action(action, batch, *num_actions, *context_len, false)?;
                Ok(emb.forward(&ids)?)
            }
            Self::Discrete { emb, proj, num_actions, context_len, slot_dim } => {
                let seq = prepare_discrete_action(action, batch, *num_actions, *context_len, true)?;
                let embedded = emb
                    .forward(&seq.reshape([batch * context_len])?)?
                    .reshape([batch, context_len * slot_dim])?;
                Ok(proj.forward(&embedded)?)
            }
            Self::Continuous { fc1, fc2, dim, context_len, slot_dim } => {
                let (dt, a) = (fc1.weight.dtype(), match_dtype(action, fc1.weight.dtype())?);
                let seq = prepare_cont_action(a, batch, *dim, *context_len, true, dt)?;
                let h = fc1
                    .forward(&seq.reshape([batch * context_len, dim + 1])?)?
                    .gelu()?
                    .reshape([batch, context_len * slot_dim])?;
                Ok(fc2.forward(&h)?)
            }
            Self::ContinuousV1 { fc1, fc2, dim, context_len } => {
                let (dt, a) = (fc1.weight.dtype(), match_dtype(action, fc1.weight.dtype())?);
                let with_flag = prepare_cont_action(a, batch, *dim, *context_len, false, dt)?;
                Ok(fc2.forward(&fc1.forward(&with_flag)?.gelu()?)?)
            }
        }
    }
}

fn prepare_discrete_action(
    action: &Tensor,
    batch: usize,
    num_actions: usize,
    context_len: usize,
    want_seq: bool,
) -> Result<Tensor> {
    check_discrete_dtype(action)?;
    match action.dims() {
        [b, l] if *b == batch && *l == context_len => {
            if want_seq {
                Ok(action.clone())
            } else {
                Ok(action.narrow(1, context_len - 1, 1)?.reshape([batch])?)
            }
        }
        [b] | [b, 1] if *b == batch => {
            if !want_seq {
                return Ok(if action.rank() == 1 { action.clone() } else { action.reshape([batch])? });
            }
            let cur = if action.rank() == 1 { action.reshape([batch, 1])? } else { action.clone() };
            if context_len == 1 {
                Ok(cur)
            } else {
                let pad = Tensor::full_with(
                    [batch, context_len - 1],
                    num_actions as f64,
                    cur.dtype(),
                    cur.device(),
                )?;
                Ok(Tensor::cat(&[pad, cur], 1)?)
            }
        }
        dims => {
            let shape = if want_seq {
                format!("[{batch}, {context_len}], [{batch}], or [{batch}, 1]")
            } else {
                format!("[{batch}], [{batch}, 1], or [{batch}, {context_len}]")
            };
            Err(WorldError::Invalid(format!(
                "discrete action must have shape {shape}, got {dims:?} (num_actions={num_actions})"
            )))
        }
    }
}

fn prepare_cont_action(
    a: Tensor,
    batch: usize,
    dim: usize,
    context_len: usize,
    want_seq: bool,
    dt: DType,
) -> Result<Tensor> {
    match a.dims() {
        [b, l, d] if *b == batch && *l == context_len && (*d == dim || *d == dim + 1) => {
            let (d, needs_flag) = (*d, *d == dim);
            if want_seq {
                append_cond_flag(a, needs_flag, 2, [batch, context_len, 1], dt)
            } else {
                let last = a.narrow(1, context_len - 1, 1)?.reshape([batch, d])?;
                append_cond_flag(last, needs_flag, 1, [batch, 1], dt)
            }
        }
        [b, d] if *b == batch && (*d == dim || *d == dim + 1) => {
            let needs_flag = *d == dim;
            let cur = append_cond_flag(a, needs_flag, 1, [batch, 1], dt)?;
            if !want_seq {
                return Ok(cur);
            }
            let cur = cur.reshape([batch, 1, dim + 1])?;
            if context_len == 1 {
                Ok(cur)
            } else {
                let pad = Tensor::zeros_with([batch, context_len - 1, dim + 1], dt, cur.device())?;
                Ok(Tensor::cat(&[pad, cur], 1)?)
            }
        }
        dims => Err(WorldError::Invalid(format!(
            "continuous action must have shape [{batch}, {context_len}, {dim}|{}] or [{batch}, {dim}|{}], got {dims:?}",
            dim + 1,
            dim + 1
        ))),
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
        let mlp = |in_d, rng: &mut Rng| {
            (Linear::new(in_d, cond_dim, true, rng), Linear::new(cond_dim, cond_dim, true, rng))
        };
        let (time_emb, (time_fc1, time_fc2)) = (SinusoidalTimeEmbedding::new(time_dim)?, mlp(time_dim, rng));
        let (tau_emb, (tau_fc1, tau_fc2)) = (SinusoidalTimeEmbedding::new(time_dim)?, mlp(time_dim, rng));
        let action = ActionEncoder::new_with_spec(action_cfg, cond_dim, context_len, format_spec, rng)?;
        let (out_fc1, out_fc2) = mlp(cond_dim, rng);
        Ok(Self { time_emb, time_fc1, time_fc2, tau_emb, tau_fc1, tau_fc2, action, out_fc1, out_fc2 })
    }

    /// Encode `(t, tau, action)` into a `[B, cond_dim]` conditioning vector.
    pub fn forward(&self, t: &Tensor, tau: &Tensor, action: &Tensor, batch: usize) -> Result<Tensor> {
        let ht = self.encode_time(t)?;
        let hu = self.encode_tau(tau)?;
        let ha = self.action.forward(action, batch)?;
        self.fuse(&ht.add(&match_dtype(&hu, ht.dtype())?)?, &ha)
    }

    pub(super) fn encode_time(&self, t: &Tensor) -> Result<Tensor> {
        encode_scalar_cond(t, &self.time_emb, &self.time_fc1, &self.time_fc2)
    }

    pub(super) fn encode_tau(&self, tau: &Tensor) -> Result<Tensor> {
        encode_scalar_cond(tau, &self.tau_emb, &self.tau_fc1, &self.tau_fc2)
    }

    pub(super) fn fuse(&self, time_noise: &Tensor, action: &Tensor) -> Result<Tensor> {
        let sum = time_noise.add(&match_dtype(action, time_noise.dtype())?)?;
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

// Check the actual layer and activation because callers can replace
// individual public layers. A standard padded 3x3 convolution preserves
// the spatial dimensions. Only an exact-shape residual can be added in place.
#[cfg(not(target_arch = "wasm32"))]
fn cpu_residual_eligible(conv: &Conv2d, x: &Tensor, skip: Option<&Tensor>) -> bool {
    let [n, c, h, w] = x.dims() else { return false };
    let cfg = conv.config();
    let native = |t: &Tensor| t.device().is_cpu() && t.dtype() == DType::F32;
    !folo_core::is_grad_enabled()
        && native(x)
        && (cfg.kernel, cfg.stride, cfg.padding, cfg.dilation, cfg.groups) == (3, 1, 1, 1, 1)
        && native(&conv.weight)
        && conv.weight.dims() == [cfg.out_channels, *c, 3, 3]
        && conv.bias.as_ref().is_none_or(|b| native(b) && b.dims() == [cfg.out_channels])
        && skip.is_none_or(|s| native(s) && s.dims() == [*n, cfg.out_channels, *h, *w])
}

fn residual_conv(conv: &Conv2d, x: &Tensor, skip: Option<&Tensor>) -> Result<Tensor> {
    let bias = conv.bias.as_ref();
    let p = conv.config().params();
    #[cfg(not(target_arch = "wasm32"))]
    if cpu_residual_eligible(conv, x, skip) {
        let (_, c, h, w) = x.dims4()?;
        // Use only the 4x4 Winograd geometry with checked filter transforms.
        // Narrower grids keep direct convolution. Both outputs are fresh.
        let y = if h >= 24
            && w >= 24
            && h.saturating_mul(w) >= 1024
            && (32..=1024).contains(&c)
            && (64..=1024).contains(&conv.config().out_channels)
        {
            x.conv2d_act(&conv.weight, bias, &p, None)?
        } else {
            conv.forward(x)?
        };
        return Ok(match skip {
            Some(skip) => y.add_into_unique(skip)?,
            None => y,
        });
    }
    match skip {
        Some(r) => Ok(x.conv2d_add(&conv.weight, bias, r, &p)?),
        None => Ok(conv.forward(x)?),
    }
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
        self.forward_with_film(x, || Ok(self.film.project(cond)?))
    }

    /// Run forward pass consuming `x` (`[B, in_ch, H, W]`) conditioned on `cond` (`[B, cond_dim]`),
    /// releasing `x` before `conv1` when a `skip` projection is present so the CPU/GPU buffer
    /// pool can reuse `x` immediately during inference.
    pub fn forward_owned(&self, x: Tensor, cond: &Tensor) -> Result<Tensor> {
        self.forward_with_film_owned(x, || Ok(self.film.project(cond)?))
    }

    pub(super) fn forward_with_film(
        &self,
        x: &Tensor,
        project: impl FnOnce() -> Result<(Tensor, Tensor)>,
    ) -> Result<Tensor> {
        let mut h = fused_ops::group_norm_film_act(&self.norm1, x, None, None, NormAct::Gelu)?;
        h = residual_conv(&self.conv1, &h, None)?;
        {
            let (scale, shift) = project()?;
            h = fused_ops::group_norm_film_act(&self.norm2, &h, Some(&scale), Some(&shift), NormAct::Gelu)?;
        }
        let res = match &self.skip {
            Some(proj) => match_dtype_into(proj.forward(x)?, h.dtype())?,
            None => match_dtype(x, h.dtype())?,
        };
        residual_conv(&self.conv2, &h, Some(&res))
    }

    pub(super) fn forward_with_film_owned(
        &self,
        x: Tensor,
        project: impl FnOnce() -> Result<(Tensor, Tensor)>,
    ) -> Result<Tensor> {
        // When `skip` projects `x` (e.g. decoder `2*C -> C`), project `res` and run `norm1` before
        // dropping `x` so `conv1` (and its Winograd/im2col scratch), `norm2`, and `conv2` never
        // overlap with the full `2*C` input buffer.
        let (mut h, res) = match &self.skip {
            Some(proj) => {
                let res = proj.forward(&x)?;
                let h = fused_ops::group_norm_film_act(&self.norm1, &x, None, None, NormAct::Gelu)?;
                drop(x);
                (h, res)
            }
            None => {
                let h = fused_ops::group_norm_film_act(&self.norm1, &x, None, None, NormAct::Gelu)?;
                (h, x)
            }
        };
        h = residual_conv(&self.conv1, &h, None)?;
        {
            let (scale, shift) = project()?;
            h = fused_ops::group_norm_film_act(&self.norm2, &h, Some(&scale), Some(&shift), NormAct::Gelu)?;
        }
        let res = match_dtype_into(res, h.dtype())?;
        residual_conv(&self.conv2, &h, Some(&res))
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
        let (mut out, b, c, gh, gw) = {
            let h = fused_ops::group_norm_film_act(&self.norm, x, None, None, NormAct::None)?;
            let (b, c, gh, gw) = h.dims4()?;
            let tokens = h.reshape([b, c, gh * gw])?.transpose(1, 2)?;
            drop(h);
            let out = fused_ops::mha_rope2d_tokens(&self.attn, &tokens, rope2d, gh, gw)?;
            (out, b, c, gh, gw)
        };
        out = out.transpose(1, 2)?.contiguous()?.reshape([b, c, gh, gw])?;
        let x_cast = match_dtype(x, out.dtype())?;
        Ok(out.add_into_unique(&x_cast)?)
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
        invalid_if!(
            mid_dim == 0 || cond_dim == 0,
            "RewardDoneHead: mid_dim ({mid_dim}) and cond_dim ({cond_dim}) must be > 0"
        );
        let (mode, in_dim) = match format_spec {
            crate::io::WORLD_FORMAT_SPEC_V1 => (RewardDoneMode::MidMeanV1, mid_dim + cond_dim),
            crate::io::WORLD_FORMAT_SPEC_V2 => (RewardDoneMode::MidMeanMaxV2, 2 * mid_dim + cond_dim),
            crate::io::WORLD_FORMAT_SPEC => {
                invalid_if!(out_dim == 0, "RewardDoneHead (spec 3): out_dim must be > 0");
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
                let mid_max = max_reduce_safe(mid_feat, [2, 3], target_dt)?;
                Tensor::cat(&[mid_mean, mid_max, cond_c], 1)?
            }
            RewardDoneMode::MultiScaleV3 => {
                let out = out_feat.ok_or_else(|| {
                    WorldError::Invalid(
                        "RewardDoneHead (spec 3): full-resolution decoder feature map is required".into(),
                    )
                })?;
                let mid_max = max_reduce_safe(mid_feat, [2, 3], target_dt)?;
                let out_mean = match_dtype(&out.mean([2, 3], false)?, target_dt)?;
                let out_max = max_reduce_safe(out, [2, 3], target_dt)?;
                Tensor::cat(&[mid_mean, mid_max, out_mean, out_max, cond_c], 1)?
            }
        };
        project_reward_done(&self.fc1, &self.reward_out, &self.done_out, &joined)
    }
}

fn check_discrete_dtype(action: &Tensor) -> Result<()> {
    invalid_if!(
        !matches!(action.dtype(), DType::U32 | DType::I64),
        "discrete action must have dtype U32 or I64, got {}",
        action.dtype()
    );
    Ok(())
}

fn append_cond_flag<const N: usize>(
    a: Tensor,
    needs_flag: bool,
    axis: usize,
    flag_shape: [usize; N],
    dt: DType,
) -> Result<Tensor> {
    if !needs_flag {
        return Ok(a);
    }
    let flag = Tensor::full_with(flag_shape, 1.0, dt, a.device())?;
    Ok(Tensor::cat(&[a, flag], axis)?)
}

fn encode_scalar_cond(
    x: &Tensor,
    emb: &SinusoidalTimeEmbedding,
    fc1: &Linear,
    fc2: &Linear,
) -> Result<Tensor> {
    let e = match_dtype_into(emb.forward(&x.mul_scalar(TIME_SCALE)?)?, fc1.weight.dtype())?;
    let h = fc1.forward(&e)?.gelu()?;
    drop(e);
    Ok(fc2.forward(&h)?)
}

/// Max-reduction over `axes`, promoting F16 training activations to F32 so tied maxima across large
/// spatial/token regions never overflow the tie-count denominator in `max` backward under AMP.
pub(crate) fn max_reduce_safe<const N: usize>(
    x: &Tensor,
    axes: [usize; N],
    target_dt: DType,
) -> Result<Tensor> {
    let raw = if x.dtype() == DType::F16 && x.requires_grad() {
        x.to_dtype(DType::F32)?.max(axes, false)?
    } else {
        x.max(axes, false)?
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

#[cfg(test)]
mod tests {
    use super::*;
    use folo_core::no_grad;

    #[test]
    fn adagn_res_block_inplace_residual_bit_exact_and_non_mutating() -> Result<()> {
        let mut rng = Rng::seed(9013);
        for (in_ch, out_ch) in [(16, 16), (16, 24)] {
            let blk = AdaGnResBlock::new(in_ch, out_ch, 32, 8, &mut rng)?;
            let x = Tensor::randn([2, in_ch, 8, 8], 0.0, 1.0, &mut rng);
            let cond = Tensor::randn([2, 32], 0.0, 1.0, &mut rng);
            let x_orig = x.to_vec::<f32>()?;

            let ref_out = blk.forward(&x, &cond)?;
            let infer_out = {
                let _ng = no_grad();
                blk.forward(&x, &cond)?
            };
            let (g, w) = (infer_out.to_vec::<f32>()?, ref_out.to_vec::<f32>()?);
            assert_eq!(g.len(), w.len());
            for (i, (&a, &b)) in g.iter().zip(&w).enumerate() {
                assert_eq!(a.to_bits(), b.to_bits(), "AdaGnResBlock({in_ch}->{out_ch})[{i}]: {a:?} vs {b:?}");
            }
            assert_eq!(x.to_vec::<f32>()?, x_orig);

            let xl = x.detach().requires_grad_();
            let gs = blk.forward(&xl, &cond)?.sum_all()?.backward()?;
            assert!(gs.get(&xl).is_some());
        }
        Ok(())
    }
}
