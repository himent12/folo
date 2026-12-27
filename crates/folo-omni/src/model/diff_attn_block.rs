//! Differential 2-D spatial bottleneck attention block ([`DiffBottleneckAttnBlock`]) built on
//! [`folo_nn::DiffMultiHeadAttention`], with fused GPU inference via [`folo_gpu::group_norm_film_act`]
//! and [`folo_gpu::qk_rmsnorm_rope2d`].

use std::sync::Arc;

use folo_core::rng::Rng;
use folo_core::{DType, NormAct, Tensor, is_grad_enabled};
use folo_nn::{
    DiffMultiHeadAttention, DiffMultiHeadAttentionConfig, Forward, GroupNorm, Module, RoPE2d,
    checkpoint_module,
};

use super::fused_gpu::{can_fuse_qk_rmsnorm_rope2d, group_norm_film_act_infer, qk_rmsnorm_rope2d_infer};
use super::ops::{match_dtype, safe_groups};
use crate::error::{OmniError, Result, ensure_omni, omni_to_nn_err};

/// Maximum per-subspace head dimension supported natively by `Tensor::flash_attn`.
const FLASH_ATTN_MAX_HEAD_DIM: usize = 1024;
/// Query tile size matching `DiffMultiHeadAttention` under `no_grad` on the masked/dense fallback.
const DIFF_ATTN_QUERY_CHUNK: usize = 256;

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
        let pad_h = (window - (h % window)) % window;
        let pad_w = (window - (w % window)) % window;
        let hp = h + pad_h;
        let wp = w + pad_w;
        let nh = hp / window;
        let nw = wp / window;

        let mut cur = if pad_h > 0 || pad_w > 0 { x.pad(&[(0, pad_h), (0, pad_w)], 0.0)? } else { x.clone() };
        let shift_h = if nh > 1 { shift } else { 0 };
        let shift_w = if nw > 1 { shift } else { 0 };
        cur = cyclic_roll(&cur, 2, shift_h, hp, false)?;
        cur = cyclic_roll(&cur, 3, shift_w, wp, false)?;

        let n_win = b * nh * nw;
        let win_tokens = window * window;
        let attn_out = {
            let tokens = cur
                .reshape([b, c, nh, window, nw, window])?
                .permute([0, 2, 4, 3, 5, 1])?
                .reshape([n_win, win_tokens, c])?;
            drop(cur);

            let win_mask = if pad_h > 0 || pad_w > 0 || shift_h > 0 || shift_w > 0 {
                Some(build_window_attn_mask(b, h, w, hp, wp, nh, nw, window, shift_h, shift_w, x.device())?)
            } else {
                None
            };
            self.forward_tokens(&tokens, rope2d, window, window, win_mask.as_ref())?
        };
        let mut out = attn_out
            .reshape([b, nh, nw, window, window, c])?
            .permute([0, 5, 1, 3, 2, 4])?
            .reshape([b, c, hp, wp])?;
        drop(attn_out);
        out = cyclic_roll(&out, 2, shift_h, hp, true)?;
        out = cyclic_roll(&out, 3, shift_w, wp, true)?;
        if pad_h > 0 {
            out = out.narrow(2, 0, h)?;
        }
        if pad_w > 0 {
            out = out.narrow(3, 0, w)?;
        }
        Ok(out.contiguous()?)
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
        let can_flash = attn_mask.is_none() && vd.is_multiple_of(dk) && dk <= FLASH_ATTN_MAX_HEAD_DIM;
        if b == 0
            || n == 0
            || d != cfg.dim
            || gh.checked_mul(gw) != Some(n)
            || (cfg.causal && !can_flash)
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

        let scale = (dk as f64).powf(-0.5) as f32;
        let v_dt = v.dtype();
        let lam = self.attn.lambda()?.reshape([1, 1, 1, 1])?;

        let ctx_f32 = if can_flash {
            folo_core::with_autocast(false, || -> Result<Tensor> {
                let q_c = match_dtype(&q, DType::F32)?.contiguous()?;
                let k_c = match_dtype(&k, DType::F32)?.contiguous()?;
                let v_f32 = match_dtype(&v, DType::F32)?;
                drop((q, k, v));
                let n_chunks = vd / dk;
                let mut chunks = Vec::with_capacity(n_chunks);
                for c_idx in 0..n_chunks {
                    let vc = if n_chunks == 1 { v_f32.clone() } else { v_f32.narrow(3, c_idx * dk, dk)? };
                    let vc2 = vc.unsqueeze(2)?.broadcast_to([b, h, 2, n, dk])?.contiguous()?.reshape([
                        b,
                        2 * h,
                        n,
                        dk,
                    ])?;
                    drop(vc);
                    let o_pair =
                        Tensor::flash_attn(&q_c, &k_c, &vc2, scale, cfg.causal)?.reshape([b, h, 2, n, dk])?;
                    drop(vc2);
                    let o1 = o_pair.narrow(2, 0, 1)?.squeeze(2)?;
                    let o2 = o_pair.narrow(2, 1, 1)?.squeeze(2)?;
                    chunks.push(o1.sub(&o2.mul(&lam)?)?);
                }
                if chunks.len() == 1 {
                    Ok(chunks.into_iter().next().unwrap())
                } else {
                    Ok(Tensor::cat(&chunks, 3)?)
                }
            })?
        } else {
            let k_t = k.transpose(-2, -1)?;
            drop(k);
            let v_f32 = folo_core::with_autocast(false, || match_dtype(&v, DType::F32))?;
            drop(v);
            if n > DIFF_ATTN_QUERY_CHUNK {
                let mut outs = Vec::with_capacity(n.div_ceil(DIFF_ATTN_QUERY_CHUNK));
                let mut qs = 0usize;
                while qs < n {
                    let qlen = (n - qs).min(DIFF_ATTN_QUERY_CHUNK);
                    let q_blk = q.narrow(2, qs, qlen)?;
                    let m_blk = match attn_mask {
                        Some(m4) if m4.dims()[2] > 1 => Some(m4.narrow(2, qs, qlen)?),
                        Some(m4) => Some(m4.clone()),
                        None => None,
                    };
                    outs.push(diff_attn_scores_infer(
                        &q_blk,
                        &k_t,
                        &v_f32,
                        b,
                        h,
                        qlen,
                        n,
                        scale,
                        cfg.qk_norm,
                        m_blk.as_ref(),
                        &lam,
                    )?);
                    qs += qlen;
                }
                drop((q, k_t, v_f32));
                Tensor::cat(&outs, 2)?
            } else {
                diff_attn_scores_infer(&q, &k_t, &v_f32, b, h, n, n, scale, cfg.qk_norm, attn_mask, &lam)?
            }
        };
        drop(lam);

        let merged = {
            let normed = folo_core::with_autocast(false, || -> Result<Tensor> {
                let subln_w =
                    self.attn.subln.weight.as_ref().map(|w| match_dtype(w, DType::F32)).transpose()?;
                let s = ctx_f32
                    .rms_norm(subln_w.as_ref(), self.attn.subln.epsilon() as f32)?
                    .mul_scalar(1.0 - cfg.lambda_init)?;
                match_dtype(&s, v_dt)
            })?;
            drop(ctx_f32);
            normed.transpose(1, 2)?.reshape([b, n, d])?
        };
        Ok(self.attn.out_proj.forward(&merged)?)
    }
}

#[allow(clippy::too_many_arguments)]
fn diff_attn_scores_infer(
    q: &Tensor,
    k_t: &Tensor,
    v_f32: &Tensor,
    b: usize,
    h: usize,
    nq: usize,
    nk: usize,
    scale: f32,
    qk_norm: bool,
    mask_4d: Option<&Tensor>,
    lam: &Tensor,
) -> Result<Tensor> {
    let scores = if qk_norm
        && q.dtype() == DType::F16
        && k_t.dtype() == DType::F16
        && folo_core::backend::computes_f16(q.device())
    {
        q.matmul_scaled_as(k_t, scale, DType::F32)?
    } else {
        folo_core::with_autocast(false, || -> Result<Tensor> {
            Ok(match_dtype(q, DType::F32)?.mul_scalar(scale)?.matmul(&match_dtype(k_t, DType::F32)?)?)
        })?
    };
    folo_core::with_autocast(false, || -> Result<Tensor> {
        let probs = if let Some(m4) = mask_4d {
            let s5 = scores.reshape([b, h, 2, nq, nk])?;
            let m5 = match_dtype(m4, DType::F32)?.unsqueeze(2)?;
            safe_softmax_last(&s5.add(&m5)?)?
        } else {
            scores.softmax(-1)?.reshape([b, h, 2, nq, nk])?
        };
        let a1 = probs.narrow(2, 0, 1)?.squeeze(2)?;
        let a2 = probs.narrow(2, 1, 1)?.squeeze(2)?;
        let diff_w = a1.sub(&a2.mul(lam)?)?;
        Ok(diff_w.matmul(v_f32)?)
    })
}

fn safe_softmax_last(scores: &Tensor) -> Result<Tensor> {
    let valid = scores.gt_scalar(f32::NEG_INFINITY)?;
    let has_valid = valid.sum(-1, true)?.gt_scalar(0.0)?;
    let zero = Tensor::zeros_with([1], DType::F32, scores.device())?;
    let safe = has_valid.where_cond(scores, &zero)?;
    Ok(has_valid.where_cond(&safe.softmax(-1)?, &zero)?)
}

fn cyclic_roll(x: &Tensor, dim: usize, shift: usize, len: usize, positive: bool) -> Result<Tensor> {
    if shift == 0 {
        return Ok(x.clone());
    }
    let split = if positive { len - shift } else { shift };
    Ok(Tensor::cat(&[x.narrow(dim, split, len - split)?, x.narrow(dim, 0, split)?], dim)?)
}

fn arange_f32(len: usize, device: folo_core::Device) -> Result<Tensor> {
    let mut pos = Tensor::zeros_with([1], DType::F32, device)?;
    let mut cur = 1usize;
    while cur < len {
        let take = cur.min(len - cur);
        let next = pos.narrow(0, 0, take)?.add_scalar(cur as f32)?;
        pos = Tensor::cat(&[pos, next], 0)?;
        cur += take;
    }
    Ok(pos)
}

#[allow(clippy::too_many_arguments)]
fn build_window_attn_mask(
    b: usize,
    h: usize,
    w: usize,
    hp: usize,
    wp: usize,
    nh: usize,
    nw: usize,
    window: usize,
    shift_h: usize,
    shift_w: usize,
    device: folo_core::Device,
) -> Result<Tensor> {
    folo_core::with_no_grad(|| -> Result<Tensor> {
        let win_tokens = window * window;
        let num_win = nh * nw;
        let r_idx = arange_f32(hp, device)?;
        let c_idx = arange_f32(wp, device)?;
        let real_h = cyclic_roll(&r_idx.neg()?.gt_scalar(-(h as f32))?, 0, shift_h, hp, false)?;
        let real_w = cyclic_roll(&c_idx.neg()?.gt_scalar(-(w as f32))?, 0, shift_w, wp, false)?;
        let real_2d = real_h.reshape([hp, 1])?.mul(&real_w.reshape([1, wp])?)?;
        let wrap_h = r_idx.gt_scalar((hp - shift_h) as f32 - 0.5)?;
        let wrap_w = c_idx.gt_scalar((wp - shift_w) as f32 - 0.5)?;
        let reg_raw = wrap_h.reshape([hp, 1])?.mul_scalar(2.0)?.add(&wrap_w.reshape([1, wp])?)?;
        let neg_one = Tensor::full_with([1], -1.0, DType::F32, device)?;
        let reg_2d = real_2d.where_cond(&reg_raw, &neg_one)?;
        let to_win = |t: &Tensor| -> Result<Tensor> {
            Ok(t.reshape([nh, window, nw, window])?.permute([0, 2, 1, 3])?.reshape([num_win, win_tokens])?)
        };
        let win_reg = to_win(&reg_2d)?;
        let win_real = to_win(&real_2d)?;
        let q_reg = win_reg.reshape([num_win, 1, win_tokens, 1])?;
        let k_reg = win_reg.reshape([num_win, 1, 1, win_tokens])?;
        let same_reg = q_reg.sub(&k_reg)?.abs()?.neg()?.gt_scalar(-0.5)?;
        let both_real = win_real
            .reshape([num_win, 1, win_tokens, 1])?
            .mul(&win_real.reshape([num_win, 1, 1, win_tokens])?)?;
        let zero = Tensor::zeros_with([1], DType::F32, device)?;
        let neg_inf = Tensor::full_with([1], f32::NEG_INFINITY as f64, DType::F32, device)?;
        let mask_1 = same_reg.mul(&both_real)?.where_cond(&zero, &neg_inf)?;
        if b == 1 { Ok(mask_1) } else { Ok(Tensor::cat(&vec![mask_1; b], 0)?) }
    })
}

impl Module for DiffBottleneckAttnBlock {
    fn visit_children(&self, f: &mut dyn FnMut(&str, &dyn Module)) {
        f("norm", &self.norm);
        f("attn", &self.attn);
    }
}

struct DiffAttnCheckpointPair {
    block: Arc<DiffBottleneckAttnBlock>,
    rope: Arc<RoPE2d>,
}

impl Module for DiffAttnCheckpointPair {
    fn visit_children(&self, f: &mut dyn FnMut(&str, &dyn Module)) {
        f("block", self.block.as_ref());
        f("rope", self.rope.as_ref());
    }
}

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
