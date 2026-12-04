//! Building blocks for [`crate::FlowWorldModel`]: conditioning embedding ([`CondEmbed`]), AdaGN residual
//! block ([`AdaGnResBlock`]), 2-D RoPE bottleneck attention ([`BottleneckAttnBlock`]), and auxiliary
//! symlog reward & done head ([`RewardDoneHead`]).

use folo_core::rng::Rng;
use folo_core::{DType, Tensor};
use folo_nn::{
    Conv2d, Conv2dConfig, Embedding, FiLM, Forward, GroupNorm, Linear, Module, MultiHeadAttention,
    MultiHeadAttentionConfig, RoPE2d, SinusoidalTimeEmbedding,
};

use super::match_dtype;
use crate::config::WorldActionConfig;
use crate::error::{Result, WorldError};

/// Scale factor mapping unit flow/noise scalars `[0, 1]` to `[0, 1000]` before sinusoidal encoding.
const TIME_SCALE: f32 = 1000.0;

/// Action encoder branch inside [`CondEmbed`].
pub enum ActionEncoder {
    /// Discrete action lookup table `[num_actions + 1, cond_dim]` (index `num_actions` is the CFG null token).
    Discrete {
        /// Token embedding table.
        emb: Embedding,
        /// Number of valid discrete actions (null token index).
        num_actions: usize,
    },
    /// Continuous action MLP `Linear(dim + 1, cond_dim) -> GELU -> Linear(cond_dim, cond_dim)`.
    ///
    /// The extra trailing feature is a conditioning-present flag (`1.0` for real actions, `0.0` for
    /// classifier-free guidance null conditioning), keeping genuine zero actions distinct from dropped CFG.
    Continuous {
        /// First linear projection (`dim + 1 -> cond_dim`).
        fc1: Linear,
        /// Second linear projection (`cond_dim -> cond_dim`).
        fc2: Linear,
        /// Expected continuous action dimension (without the trailing CFG flag).
        dim: usize,
    },
}

impl ActionEncoder {
    /// Construct an action encoder matching `cfg`.
    pub fn new(cfg: &WorldActionConfig, cond_dim: usize, rng: &mut Rng) -> Result<Self> {
        cfg.validate()?;
        Ok(match *cfg {
            WorldActionConfig::Discrete { num_actions } => {
                // Match the O(1) scale of the sinusoidal time/tau MLP outputs so action conditioning
                // receives immediate, balanced gradients alongside flow time `t`.
                let weight = folo_nn::init::normal([num_actions + 1, cond_dim], 0.5, rng).requires_grad_();
                let emb = Embedding::from_tensor(weight)?;
                Self::Discrete { emb, num_actions }
            }
            WorldActionConfig::Continuous { dim } => {
                let fc1 = Linear::new(dim + 1, cond_dim, true, rng);
                let fc2 = Linear::new(cond_dim, cond_dim, true, rng);
                Self::Continuous { fc1, fc2, dim }
            }
        })
    }

    /// Encode `action` into `[B, cond_dim]`.
    ///
    /// For continuous action spaces, accepts either `[B, dim]` (implicitly conditioned, appending a `1.0`
    /// flag on-device) or `[B, dim + 1]` (explicit `[action, cond_flag]` for CFG dropout/unconditional eval).
    pub fn forward(&self, action: &Tensor, batch: usize) -> Result<Tensor> {
        match self {
            Self::Discrete { emb, num_actions } => {
                if !matches!(action.dtype(), DType::U32 | DType::I64) {
                    return Err(WorldError::Invalid(format!(
                        "discrete action must have dtype U32 or I64, got {}",
                        action.dtype()
                    )));
                }
                let flat = match action.dims() {
                    [b] if *b == batch => action.clone(),
                    [b, 1] if *b == batch => action.reshape([batch])?,
                    dims => {
                        return Err(WorldError::Invalid(format!(
                            "discrete action must have shape [{batch}] or [{batch}, 1], got {dims:?} (num_actions={num_actions})"
                        )));
                    }
                };
                Ok(emb.forward(&flat)?)
            }
            Self::Continuous { fc1, fc2, dim } => {
                let (b, d) = action.dims2().map_err(|_| {
                    WorldError::Invalid(format!(
                        "continuous action must have shape [{batch}, {dim}] or [{batch}, {}], got {:?}",
                        dim + 1,
                        action.dims()
                    ))
                })?;
                if b != batch || (d != *dim && d != *dim + 1) {
                    return Err(WorldError::Invalid(format!(
                        "continuous action shape [{b}, {d}] does not match expected [{batch}, {dim}] or [{batch}, {}]",
                        dim + 1
                    )));
                }
                let dt = fc1.weight.dtype();
                let a = match_dtype(action, dt)?;
                let a_with_flag = if d == *dim {
                    let flag = Tensor::full_with([batch, 1], 1.0, dt, a.device())?;
                    Tensor::cat(&[a, flag], 1)?
                } else {
                    a
                };
                let h = fc1.forward(&a_with_flag)?.gelu()?;
                Ok(fc2.forward(&h)?)
            }
        }
    }
}

impl Module for ActionEncoder {
    fn visit_children(&self, f: &mut dyn FnMut(&str, &dyn Module)) {
        match self {
            Self::Discrete { emb, .. } => f("emb", emb),
            Self::Continuous { fc1, fc2, .. } => {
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
    /// Create a [`CondEmbed`] module with sinusoidal width `time_dim` and output width `cond_dim`.
    pub fn new(
        time_dim: usize,
        cond_dim: usize,
        action_cfg: &WorldActionConfig,
        rng: &mut Rng,
    ) -> Result<Self> {
        let time_emb = SinusoidalTimeEmbedding::new(time_dim)?;
        let time_fc1 = Linear::new(time_dim, cond_dim, true, rng);
        let time_fc2 = Linear::new(cond_dim, cond_dim, true, rng);
        let tau_emb = SinusoidalTimeEmbedding::new(time_dim)?;
        let tau_fc1 = Linear::new(time_dim, cond_dim, true, rng);
        let tau_fc2 = Linear::new(cond_dim, cond_dim, true, rng);
        let action = ActionEncoder::new(action_cfg, cond_dim, rng)?;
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
        let h = self.norm1.forward(x)?.gelu()?;
        let h = self.conv1.forward(&h)?;
        let h = self.norm2.forward(&h)?;
        let h = self.film.modulate_4d(&h, cond)?;
        let h = self.conv2.forward(&h.gelu()?)?;
        let res = match &self.skip {
            Some(proj) => proj.forward(x)?,
            None => x.clone(),
        };
        let res = match_dtype(&res, h.dtype())?;
        Ok(h.add(&res)?)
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

/// Auxiliary symlog reward and 2-class terminal (`done`) head tapping `mid.res1` + `cond`.
pub struct RewardDoneHead {
    /// Hidden projection `Linear(c3 + cond_dim, cond_dim)`.
    pub fc1: Linear,
    /// Scalar symlog reward output `Linear(cond_dim, 1)`.
    pub reward_out: Linear,
    /// 2-class done logits output `Linear(cond_dim, 2)` (`[running, done]`).
    pub done_out: Linear,
}

impl RewardDoneHead {
    /// Construct a [`RewardDoneHead`] consuming pooled bottleneck features `feat_dim` and `cond_dim`.
    pub fn new(feat_dim: usize, cond_dim: usize, rng: &mut Rng) -> Result<Self> {
        if feat_dim == 0 || cond_dim == 0 {
            return Err(WorldError::Invalid(format!(
                "RewardDoneHead: feat_dim ({feat_dim}) and cond_dim ({cond_dim}) must be > 0"
            )));
        }
        let fc1 = Linear::new(feat_dim + cond_dim, cond_dim, true, rng);
        let reward_out = Linear::new(cond_dim, 1, true, rng);
        let done_out = Linear::new(cond_dim, 2, true, rng);
        Ok(Self { fc1, reward_out, done_out })
    }

    /// Predict `(reward_symlog [B, 1], done_logits [B, 2])` from `mid_feat [B, C, H, W]` and `cond [B, cond_dim]`.
    pub fn forward(&self, mid_feat: &Tensor, cond: &Tensor) -> Result<(Tensor, Tensor)> {
        let pooled = mid_feat.mean([2, 3], false)?;
        let target_dt = pooled.dtype();
        let cond_c = match_dtype(cond, target_dt)?;
        let joined = Tensor::cat(&[pooled, cond_c], 1)?;
        let h = self.fc1.forward(&joined)?.gelu()?;
        let reward = self.reward_out.forward(&h)?;
        let done_logits = self.done_out.forward(&h)?;
        Ok((reward, done_logits))
    }
}

impl Module for RewardDoneHead {
    fn visit_children(&self, f: &mut dyn FnMut(&str, &dyn Module)) {
        f("fc1", &self.fc1);
        f("reward_out", &self.reward_out);
        f("done_out", &self.done_out);
    }
}
