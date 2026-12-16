//! Building blocks for [`super::DiTWorldModel`]: SwiGLU feed-forward network ([`SwiGluFfn`]),
//! AdaLN-Zero + 2-D RoPE Transformer block ([`DiTBlock`]), and token-pooled auxiliary symlog reward
//! & terminal (`done`) head ([`DiTRewardDoneHead`]).

use folo_core::Tensor;
use folo_core::rng::Rng;
use folo_nn::{
    AdaLNZero, Forward, LayerNorm, Linear, Module, MultiHeadAttention, MultiHeadAttentionConfig, RoPE2d,
};

use super::super::blocks::max_reduce_safe;
use super::super::match_dtype;
use crate::error::{Result, WorldError};

/// Bias-free SwiGLU feed-forward network (`w_down(silu(gate) * up)` with fused `w_gate_up`).
///
/// Tensor names: `w_gate_up.weight`, `w_down.weight`.
pub struct SwiGluFfn {
    /// Fused gate and value projection `Linear(dim, 2 * hidden_dim, bias = false)`.
    pub w_gate_up: Linear,
    /// Output projection `Linear(hidden_dim, dim, bias = false)`.
    pub w_down: Linear,
    dim: usize,
    hidden_dim: usize,
}

impl SwiGluFfn {
    /// Construct a [`SwiGluFfn`] with embedding width `dim` and SwiGLU inner width `hidden_dim`.
    pub fn new(dim: usize, hidden_dim: usize, rng: &mut Rng) -> Result<Self> {
        if dim == 0 || hidden_dim == 0 {
            return Err(WorldError::Invalid(format!(
                "SwiGluFfn: dim ({dim}) and hidden_dim ({hidden_dim}) must be > 0"
            )));
        }
        let two_hidden = hidden_dim
            .checked_mul(2)
            .ok_or_else(|| WorldError::Invalid("SwiGluFfn: 2 * hidden_dim overflow".into()))?;
        let w_gate_up = Linear::new(dim, two_hidden, false, rng);
        let w_down = Linear::new(hidden_dim, dim, false, rng);
        Ok(Self { w_gate_up, w_down, dim, hidden_dim })
    }

    /// Embedding width `D`.
    pub const fn dim(&self) -> usize {
        self.dim
    }

    /// Inner SwiGLU width `H`.
    pub const fn hidden_dim(&self) -> usize {
        self.hidden_dim
    }

    /// Apply SwiGLU to `x` (`[..., dim] -> [..., dim]`).
    pub fn forward(&self, x: &Tensor) -> Result<Tensor> {
        if x.rank() < 2 {
            return Err(WorldError::Invalid(format!(
                "SwiGluFfn: expected rank >= 2 input, got {:?}",
                x.dims()
            )));
        }
        #[cfg(not(target_arch = "wasm32"))]
        if self.w_gate_up.bias.is_none()
            && self.w_down.bias.is_none()
            && let Some(out) = folo_core::cpu::try_swiglu_ffn(x, &self.w_gate_up.weight, &self.w_down.weight)?
        {
            return Ok(out);
        }
        let proj = self.w_gate_up.forward(x)?;
        let h = proj.swiglu_split()?;
        Ok(self.w_down.forward(&h)?)
    }
}

impl Module for SwiGluFfn {
    fn visit_children(&self, f: &mut dyn FnMut(&str, &dyn Module)) {
        f("w_gate_up", &self.w_gate_up);
        f("w_down", &self.w_down);
    }
}

/// Diffusion Transformer block with zero-initialised AdaLN-Zero conditioning, QK-RMSNorm 2-D RoPE
/// multi-head self-attention, and a SwiGLU feed-forward network.
///
/// Forward pass on token sequence `x: [B, H_p * W_p, D]` and conditioning `cond: [B, cond_dim]`:
/// 1. `(shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp) = adaln(cond)`
/// 2. `x = x + gate_msa * attn(modulate(norm1(x), shift_msa, scale_msa), rope2d)`
/// 3. `x = x + gate_mlp * ffn(modulate(norm2(x), shift_mlp, scale_mlp))`
///
/// Tensor names: `adaln.*`, `attn.*`, `ffn.*` (`norm1` and `norm2` have `affine = false`).
pub struct DiTBlock {
    /// Zero-initialised AdaLN-Zero projection (`cond_dim -> 6 * embed_dim`).
    pub adaln: AdaLNZero,
    /// Pre-attention non-affine layer normalisation.
    pub norm1: LayerNorm,
    /// Multi-head self-attention with per-head QK-RMSNorm (`qk_norm = true`).
    pub attn: MultiHeadAttention,
    /// Pre-FFN non-affine layer normalisation.
    pub norm2: LayerNorm,
    /// SwiGLU feed-forward network.
    pub ffn: SwiGluFfn,
}

impl DiTBlock {
    /// Construct a [`DiTBlock`] with embedding width `embed_dim`, conditioning width `cond_dim`,
    /// `num_heads` attention heads, and SwiGLU hidden width `ffn_hidden_dim`.
    pub fn new(
        embed_dim: usize,
        cond_dim: usize,
        num_heads: usize,
        ffn_hidden_dim: usize,
        rng: &mut Rng,
    ) -> Result<Self> {
        let adaln = AdaLNZero::new(cond_dim, embed_dim)?;
        let norm1 = LayerNorm::new(embed_dim)?.affine(false);
        let attn = MultiHeadAttention::try_new(
            MultiHeadAttentionConfig::new(embed_dim, num_heads).qk_norm(true),
            rng,
        )?;
        let norm2 = LayerNorm::new(embed_dim)?.affine(false);
        let ffn = SwiGluFfn::new(embed_dim, ffn_hidden_dim, rng)?;
        Ok(Self { adaln, norm1, attn, norm2, ffn })
    }

    /// Run one DiT block on `x: [B, grid_h * grid_w, D]` conditioned on `cond: [B, cond_dim]`
    /// with 2-D rotary embeddings `rope2d` over spatial grid `(grid_h, grid_w)`.
    pub fn forward(
        &self,
        x: &Tensor,
        cond: &Tensor,
        rope2d: &RoPE2d,
        grid_h: usize,
        grid_w: usize,
    ) -> Result<Tensor> {
        validate_tokens_cond(x, cond, "DiTBlock")?;
        self.forward_projected(x, self.adaln.forward(cond)?, rope2d, grid_h, grid_w)
    }

    pub(super) fn forward_projected(
        &self,
        x: &Tensor,
        m: folo_nn::AdaLNZeroMod,
        rope2d: &RoPE2d,
        grid_h: usize,
        grid_w: usize,
    ) -> Result<Tensor> {
        let h_msa = self.norm1.forward_adaln(x, Some(&m.scale_msa), Some(&m.shift_msa))?;
        let attn_out = self.attn.forward_with(&h_msa, None, Some((rope2d, grid_h, grid_w)), None, None)?;
        let attn_gated = AdaLNZero::gate(&attn_out, &m.gate_msa)?;
        let x = match_dtype(x, attn_gated.dtype())?.add(&attn_gated)?;

        let h_mlp = self.norm2.forward_adaln(&x, Some(&m.scale_mlp), Some(&m.shift_mlp))?;
        let ffn_out = self.ffn.forward(&h_mlp)?;
        let ffn_gated = AdaLNZero::gate(&ffn_out, &m.gate_mlp)?;
        let x = match_dtype(&x, ffn_gated.dtype())?.add(&ffn_gated)?;

        Ok(x)
    }
}

impl Module for DiTBlock {
    fn visit_children(&self, f: &mut dyn FnMut(&str, &dyn Module)) {
        f("adaln", &self.adaln);
        f("norm1", &self.norm1);
        f("attn", &self.attn);
        f("norm2", &self.norm2);
        f("ffn", &self.ffn);
    }
}

/// Auxiliary symlog reward and 2-class terminal (`done`) head over DiT token representations.
///
/// Pools token features (`mean` + `max` over token dimension `N`, yielding `[B, 2 * embed_dim]`),
/// concatenates conditioning `cond` (`[B, cond_dim]`), and projects through
/// `Linear(2 * embed_dim + cond_dim -> embed_dim) -> GELU` into separate contiguous `reward_out`
/// (`[B, 1]`) and `done_out` (`[B, 2]`) linear heads so [`folo_gpu::ForwardPlans::run_many`]
/// records distinct output buffers.
pub struct DiTRewardDoneHead {
    /// Fusion hidden projection `Linear(2 * embed_dim + cond_dim, embed_dim)`.
    pub fc1: Linear,
    /// Scalar symlog reward output `Linear(embed_dim, 1)`.
    pub reward_out: Linear,
    /// 2-class termination logits output `Linear(embed_dim, 2)` (`[running, done]`).
    pub done_out: Linear,
}

impl DiTRewardDoneHead {
    /// Construct a [`DiTRewardDoneHead`] consuming `[B, N, embed_dim]` tokens and `[B, cond_dim]`
    /// conditioning vectors.
    pub fn new(embed_dim: usize, cond_dim: usize, rng: &mut Rng) -> Result<Self> {
        if embed_dim == 0 || cond_dim == 0 {
            return Err(WorldError::Invalid(format!(
                "DiTRewardDoneHead: embed_dim ({embed_dim}) and cond_dim ({cond_dim}) must be > 0"
            )));
        }
        let in_dim = embed_dim
            .checked_mul(2)
            .and_then(|d2| d2.checked_add(cond_dim))
            .ok_or_else(|| WorldError::Invalid("DiTRewardDoneHead: input dimension overflow".into()))?;
        let fc1 = Linear::new(in_dim, embed_dim, true, rng);
        let reward_out = Linear::new(embed_dim, 1, true, rng);
        let done_out = Linear::new(embed_dim, 2, true, rng);
        Ok(Self { fc1, reward_out, done_out })
    }

    /// Predict `(reward_symlog [B, 1], done_logits [B, 2])` from `tokens [B, N, D]` and `cond [B, cond_dim]`.
    pub fn forward(&self, tokens: &Tensor, cond: &Tensor) -> Result<(Tensor, Tensor)> {
        validate_tokens_cond(tokens, cond, "DiTRewardDoneHead")?;
        let tok_mean = tokens.mean([1], false)?;
        let target_dt = tok_mean.dtype();
        let tok_max = max_reduce_safe(tokens, [1], target_dt)?;
        let cond_c = match_dtype(cond, target_dt)?;
        let joined = Tensor::cat(&[tok_mean, tok_max, cond_c], 1)?;
        let h = self.fc1.forward(&joined)?.gelu()?;
        let reward = self.reward_out.forward(&h)?;
        let done_logits = self.done_out.forward(&h)?;
        Ok((reward, done_logits))
    }
}

fn validate_tokens_cond(tokens: &Tensor, cond: &Tensor, op: &str) -> Result<()> {
    let (bt, _, _) = tokens.dims3().map_err(|_| {
        WorldError::Invalid(format!("{op}: expected [B, N, D] tokens, got {:?}", tokens.dims()))
    })?;
    let (bc, _) = cond.dims2().map_err(|_| {
        WorldError::Invalid(format!("{op}: expected [B, cond_dim] cond, got {:?}", cond.dims()))
    })?;
    if bt != bc {
        return Err(WorldError::Invalid(format!("{op}: batch mismatch (tokens {bt}, cond {bc})")));
    }
    Ok(())
}

impl Module for DiTRewardDoneHead {
    fn visit_children(&self, f: &mut dyn FnMut(&str, &dyn Module)) {
        f("fc1", &self.fc1);
        f("reward_out", &self.reward_out);
        f("done_out", &self.done_out);
    }
}

#[cfg(all(test, not(target_arch = "wasm32")))]
mod tests {
    use super::*;

    #[test]
    fn swiglu_uses_the_full_graph_for_gradients_and_replaced_biased_layers() -> Result<()> {
        let mut rng = Rng::seed(6902);
        let mut ffn = SwiGluFfn::new(128, 344, &mut rng)?;
        let x = Tensor::randn([1, 64, 128], 0., 0.5, &mut rng).requires_grad_();
        let out = ffn.forward(&x)?;
        assert!(out.requires_grad());
        let gradients = out.sum_all()?.backward()?;
        assert!(gradients.get(&x).is_some());
        assert!(gradients.get(&ffn.w_gate_up.weight).is_some());
        assert!(gradients.get(&ffn.w_down.weight).is_some());

        let _ng = folo_core::no_grad();
        let eval = |f: &SwiGluFfn| -> Result<Vec<f32>> {
            let gate = f.w_gate_up.forward(&x)?.swiglu_split()?;
            let reference = f.w_down.forward(&gate)?;
            let got = f.forward(&x)?;
            assert_eq!(got.dims(), x.dims());
            assert!(!got.requires_grad());
            let y = got.to_vec::<f32>()?;
            assert_eq!(y, reference.to_vec::<f32>()?);
            Ok(y)
        };
        let plain = eval(&ffn)?;
        ffn.w_gate_up.bias = Some(Tensor::full([688], 0.25));
        assert_ne!(plain, eval(&ffn)?);
        ffn.w_gate_up.bias = None;
        ffn.w_down.bias = Some(Tensor::full([128], 0.125));
        assert_ne!(plain, eval(&ffn)?);
        Ok(())
    }
}
