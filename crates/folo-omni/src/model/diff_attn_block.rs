//! Differential 2-D spatial bottleneck attention block ([`DiffBottleneckAttnBlock`]) built on
//! [`folo_nn::DiffMultiHeadAttention`], with fused GPU inference via [`folo_gpu::group_norm_film_act`]
//! and [`folo_gpu::qk_rmsnorm_rope2d`].

use std::sync::Arc;

use folo_core::rng::Rng;
use folo_core::{NormAct, Tensor, is_grad_enabled};
use folo_nn::{
    DiffMultiHeadAttention, DiffMultiHeadAttentionConfig, Forward, GroupNorm, RoPE2d, checkpoint_module,
};

use super::fused_gpu::{can_fuse_qk_rmsnorm_rope2d, group_norm_film_act_infer, qk_rmsnorm_rope2d_infer};
use super::ops::{match_dtype, safe_groups};
use crate::error::{OmniError, Result, ensure_omni, omni_to_nn_err};

/// Bottleneck 2-D spatial self-attention block using [`DiffMultiHeadAttention`] with QK-RMSNorm,
/// 2-D RoPE over paired subspaces `(Q1, K1)` / `(Q2, K2)`, and per-head `RmsNorm` stabilisation.
///
/// Tensor names: `norm.{weight,bias}`, `attn.{lambda_q1,lambda_k1,lambda_q2,lambda_k2,qkv.*,q_norm.*,k_norm.*,subln.*,out_proj.*}`.
pub struct DiffBottleneckAttnBlock {
    /// Pre-attention GroupNorm.
    pub norm: GroupNorm,
    /// Differential multi-head self-attention (`qk_norm = true`).
    pub attn: DiffMultiHeadAttention,
}

impl DiffBottleneckAttnBlock {
    /// Construct a [`DiffBottleneckAttnBlock`] for `channels`, `num_heads`, `groups`, and 0-based
    /// `layer_idx` (setting the depth-scheduled `lambda_init`).
    pub fn new(
        channels: usize,
        num_heads: usize,
        groups: usize,
        layer_idx: usize,
        rng: &mut Rng,
    ) -> Result<Self> {
        let norm = GroupNorm::new(safe_groups(groups, channels), channels)?;
        let attn = DiffMultiHeadAttention::try_new(
            DiffMultiHeadAttentionConfig::new(channels, num_heads).qk_norm(true).layer_index(layer_idx),
            rng,
        )?;
        Ok(Self { norm, attn })
    }

    fn forward_residual(&self, x: &Tensor, run: impl FnOnce(&Tensor) -> Result<Tensor>) -> Result<Tensor> {
        let out = {
            let h = group_norm_film_act_infer(&self.norm, x, None, None, NormAct::None)?;
            run(&h)?
        };
        Ok(match_dtype(x, out.dtype())?.add(&out)?)
    }

    /// Run `x + diff_attn(norm(x), rope2d)` on `[B, C, H, W]`.
    pub fn forward(&self, x: &Tensor, rope2d: &RoPE2d) -> Result<Tensor> {
        self.forward_residual(x, |h| self.forward_attn_2d(h, rope2d))
    }

    /// Run `x + diff_attn_windowed(norm(x), rope2d, window, shift)` on `[B, C, H, W]`.
    pub fn forward_windowed(
        &self,
        x: &Tensor,
        rope2d: &RoPE2d,
        window: usize,
        shift: usize,
    ) -> Result<Tensor> {
        if window == 0 {
            return self.forward(x, rope2d);
        }
        let (_, _, h_in, w_in) = x.dims4()?;
        ensure_omni!(
            h_in > 0 && w_in > 0 && shift < window,
            "DiffBottleneckAttnBlock: invalid h={h_in}, w={w_in}, window={window}, shift={shift}"
        );
        if h_in <= window && w_in <= window {
            return self.forward(x, rope2d);
        }
        self.forward_residual(x, |h| self.forward_attn_2d_windowed(h, rope2d, window, shift))
    }

    fn forward_attn_2d(&self, x: &Tensor, rope2d: &RoPE2d) -> Result<Tensor> {
        let (b, c, h, w) = x.dims4().map_err(|_| {
            OmniError::Invalid(format!("DiffBottleneckAttnBlock: expected NCHW, got {:?}", x.dims()))
        })?;
        let out = {
            let tokens = x.reshape([b, c, h * w])?.transpose(1, 2)?;
            self.forward_tokens(&tokens, rope2d, h, w, None)?
        };
        Ok(out.transpose(1, 2)?.contiguous()?.reshape([b, c, h, w])?)
    }

    fn forward_attn_2d_windowed(
        &self,
        x: &Tensor,
        rope2d: &RoPE2d,
        window: usize,
        shift: usize,
    ) -> Result<Tensor> {
        let (b, c, h, w) = x.dims4()?;
        ensure_omni!(
            window > 0 && shift < window,
            "DiffBottleneckAttnBlock: invalid window={window}, shift={shift}"
        );
        folo_nn::WindowAttention::Differential.map(x, [b, c, h, w], window, shift, |tokens, mask| {
            self.forward_tokens(tokens, rope2d, window, window, mask)
        })
    }

    /// Run `DiffMultiHeadAttention` on `[B, N, D]` (`N = gh * gw`), using fused
    /// [`folo_gpu::qk_rmsnorm_rope2d`] on GPU inference and delegating directly to
    /// [`DiffMultiHeadAttention::forward_with`] during training/CPU or when `FOLO_NO_FUSED_OMNI_OPS=1`.
    fn forward_tokens(
        &self,
        tokens: &Tensor,
        rope2d: &RoPE2d,
        gh: usize,
        gw: usize,
        attn_mask: Option<&Tensor>,
    ) -> Result<Tensor> {
        let (b, n, d) = tokens.dims3()?;
        let cfg = self.attn.config();
        let h = cfg.num_heads;
        let dk = self.attn.qk_head_dim();
        let vd = self.attn.v_head_dim();
        if b == 0
            || n == 0
            || d != cfg.dim
            || gh.checked_mul(gw) != Some(n)
            || (cfg.causal && !self.attn.uses_flash(attn_mask))
            || !can_fuse_qk_rmsnorm_rope2d(
                tokens,
                &self.attn.qkv.weight,
                self.attn.q_norm.as_ref(),
                self.attn.k_norm.as_ref(),
                rope2d,
                dk,
                gh,
                gw,
            )
        {
            return Ok(self.attn.forward_with(tokens, None, Some((rope2d, gh, gw)), attn_mask)?);
        }
        let qd = 2 * h * dk;

        let (q, k, v) = {
            let qkv = self.attn.qkv.forward(tokens)?;
            let q_raw = qkv.narrow(2, 0, qd)?.reshape([b, n, 2 * h, dk])?.transpose(1, 2)?;
            let k_raw = qkv.narrow(2, qd, qd)?.reshape([b, n, 2 * h, dk])?.transpose(1, 2)?;
            let v = qkv.narrow(2, 2 * qd, d)?.reshape([b, n, h, vd])?.transpose(1, 2)?;
            let q = qk_rmsnorm_rope2d_infer(&q_raw, self.attn.q_norm.as_ref(), rope2d, gh, gw)?;
            drop(q_raw);
            let k = qk_rmsnorm_rope2d_infer(&k_raw, self.attn.k_norm.as_ref(), rope2d, gh, gw)?;
            drop((k_raw, qkv));
            (q, k, v)
        };

        let lam = self.attn.lambda()?.reshape([1, 1, 1, 1])?;
        let merged = self.attn.merge_projected(q, k, v, lam, attn_mask).map_err(|e| match e {
            // The unfactored fused inference path propagated tensor errors directly.
            folo_nn::Error::Core(err) => OmniError::Core(err),
            other => OmniError::Nn(other),
        })?;
        Ok(self.attn.out_proj.forward(&merged)?)
    }
}

folo_nn::impl_module_children!(DiffBottleneckAttnBlock => norm, attn);

struct DiffAttnCheckpointPair {
    block: Arc<DiffBottleneckAttnBlock>,
    rope: Arc<RoPE2d>,
}

folo_nn::impl_module_children!(DiffAttnCheckpointPair => (deref "block": block), (deref "rope": rope));

/// Run a [`DiffBottleneckAttnBlock`] with optional windowed 2-D RoPE attention and activation checkpointing.
pub(crate) fn run_diff_attn_block_windowed(
    block: &Arc<DiffBottleneckAttnBlock>,
    rope: &Arc<RoPE2d>,
    x: &Tensor,
    window: usize,
    shift: usize,
    ckpt: bool,
) -> Result<Tensor> {
    if ckpt && is_grad_enabled() {
        let pair = DiffAttnCheckpointPair { block: Arc::clone(block), rope: Arc::clone(rope) };
        let b = Arc::clone(block);
        let r = Arc::clone(rope);
        Ok(checkpoint_module(&pair, &[x], move |xs| {
            b.forward_windowed(&xs[0], r.as_ref(), window, shift).map_err(omni_to_nn_err)
        })?)
    } else {
        block.forward_windowed(x, rope.as_ref(), window, shift)
    }
}
