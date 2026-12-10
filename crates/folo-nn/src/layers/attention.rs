//! Multi-head self-attention ([`MultiHeadAttention`]) with QK-RMSNorm, 1-D/2-D RoPE, causal masking,
//! 2-D spatial attention, and branching [`KvCache`].

use folo_core::rng::Rng;
use folo_core::{DType, Tensor};

use crate::layers::norm::RmsNorm;
use crate::layers::rope::{RoPE, RoPE2d};
use crate::layers::simple::Linear;
use crate::module::{Forward, Module};
use crate::{Error, Result};

/// Key-value cache for autoregressive decoding and branching rollouts.
///
/// Stores cached `(k, v)` tensors of shape `[B, H, seq_len, head_dim]`.
#[derive(Debug, Clone, Default)]
pub struct KvCache {
    k: Option<Tensor>,
    v: Option<Tensor>,
}

impl KvCache {
    /// An empty cache (`len() == 0`).
    pub fn new() -> Self {
        Self { k: None, v: None }
    }

    /// Number of cached time steps along dimension 2.
    pub fn len(&self) -> usize {
        self.k.as_ref().map_or(0, |k| k.dims()[2])
    }

    /// True if no keys/values are cached.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Drop all cached keys and values.
    pub fn clear(&mut self) {
        self.k = None;
        self.v = None;
    }

    /// Cached keys `[B, H, seq_len, head_dim]`, if non-empty.
    pub fn keys(&self) -> Option<&Tensor> {
        self.k.as_ref()
    }

    /// Cached values `[B, H, seq_len, head_dim]`, if non-empty.
    pub fn values(&self) -> Option<&Tensor> {
        self.v.as_ref()
    }

    /// Truncate the cache to `new_len <= self.len()` (useful for branching rollouts).
    pub fn truncate(&mut self, new_len: usize) -> Result<()> {
        let cur = self.len();
        if new_len > cur {
            return Err(Error::Invalid(format!(
                "KvCache::truncate: new_len ({new_len}) exceeds current len ({cur})"
            )));
        }
        if new_len == 0 {
            self.clear();
        } else if new_len < cur {
            self.k = Some(self.k.as_ref().unwrap().narrow(2, 0, new_len)?);
            self.v = Some(self.v.as_ref().unwrap().narrow(2, 0, new_len)?);
        }
        Ok(())
    }

    /// Validate and build the concatenated `(K, V)` tensors without mutating `self`.
    fn preview_append(&self, k: Tensor, v: Tensor) -> Result<(Tensor, Tensor)> {
        let (bk, hk, _, dk) = k.dims4().map_err(|_| {
            Error::Invalid(format!("KvCache::append: k must be [B, H, T, D], got {:?}", k.dims()))
        })?;
        let (bv, hv, _, dv) = v.dims4().map_err(|_| {
            Error::Invalid(format!("KvCache::append: v must be [B, H, T, D], got {:?}", v.dims()))
        })?;
        if k.dims() != v.dims() {
            return Err(Error::Invalid(format!(
                "KvCache::append: k shape {:?} != v shape {:?}",
                k.dims(),
                v.dims()
            )));
        }
        if k.dtype() != v.dtype() || k.device() != v.device() {
            return Err(Error::Invalid(format!(
                "KvCache::append: k ({}, {:?}) and v ({}, {:?}) must match dtype and device",
                k.dtype(),
                k.device(),
                v.dtype(),
                v.device()
            )));
        }
        match (&self.k, &self.v) {
            (Some(pk), Some(pv)) => {
                let (bp, hp, _, dp) = pk.dims4()?;
                if (bp, hp, dp) != (bk, hk, dk) || (bp, hp, dp) != (bv, hv, dv) {
                    return Err(Error::Invalid(format!(
                        "KvCache::append: incoming [{bk}, {hk}, _, {dk}] incompatible with cached [{bp}, {hp}, _, {dp}]"
                    )));
                }
                if pk.dtype() != k.dtype() || pk.device() != k.device() {
                    return Err(Error::Invalid(format!(
                        "KvCache::append: incoming ({}, {:?}) does not match cached ({}, {:?})",
                        k.dtype(),
                        k.device(),
                        pk.dtype(),
                        pk.device()
                    )));
                }
                if k.dims()[2] == 0 {
                    Ok((pk.clone(), pv.clone()))
                } else {
                    Ok((Tensor::cat(&[pk, &k], 2)?, Tensor::cat(&[pv, &v], 2)?))
                }
            }
            _ => Ok((k, v)),
        }
    }

    fn commit(&mut self, full_k: Tensor, full_v: Tensor) {
        if full_k.dims()[2] == 0 {
            self.clear();
        } else {
            self.k = Some(full_k);
            self.v = Some(full_v);
        }
    }

    /// Append new `(k, v)` tensors (`[B, H, T_new, head_dim]`) and return the full concatenated `(K, V)`.
    pub fn append(&mut self, k: Tensor, v: Tensor) -> Result<(Tensor, Tensor)> {
        let (full_k, full_v) = self.preview_append(k, v)?;
        self.commit(full_k.clone(), full_v.clone());
        Ok((full_k, full_v))
    }
}

/// Configuration for [`MultiHeadAttention`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MultiHeadAttentionConfig {
    /// Total model/embedding dimension `D`.
    pub dim: usize,
    /// Number of attention heads `H` (`dim % num_heads == 0`).
    pub num_heads: usize,
    /// Apply per-head [`RmsNorm`] to Q and K before RoPE / dot-product (default `true`).
    pub qk_norm: bool,
    /// Include bias terms in `qkv` and `out_proj` projections (default `true`).
    pub bias: bool,
    /// Apply causal lower-triangular masking (default `false`).
    pub causal: bool,
    /// Zero-initialise `out_proj` weight (and bias) for residual branches (default `false`).
    pub out_zero_init: bool,
}

impl MultiHeadAttentionConfig {
    /// Default config: `qk_norm = true`, `bias = true`, `causal = false`, `out_zero_init = false`.
    pub fn new(dim: usize, num_heads: usize) -> Self {
        Self { dim, num_heads, qk_norm: true, bias: true, causal: false, out_zero_init: false }
    }

    /// Enable or disable per-head Q/K [`RmsNorm`].
    pub fn qk_norm(mut self, on: bool) -> Self {
        self.qk_norm = on;
        self
    }

    /// Enable or disable linear projection biases.
    pub fn bias(mut self, on: bool) -> Self {
        self.bias = on;
        self
    }

    /// Enable or disable causal attention masking.
    pub fn causal(mut self, on: bool) -> Self {
        self.causal = on;
        self
    }

    /// Enable or disable zero-initialisation of `out_proj`.
    pub fn out_zero_init(mut self, on: bool) -> Self {
        self.out_zero_init = on;
        self
    }

    fn validate(&self) -> Result<()> {
        if self.dim == 0 || self.num_heads == 0 || !self.dim.is_multiple_of(self.num_heads) {
            return Err(Error::Invalid(format!(
                "MultiHeadAttention: dim ({}) must be positive and divisible by num_heads ({})",
                self.dim, self.num_heads
            )));
        }
        Ok(())
    }
}

/// Multi-head self-attention with optional QK-RMSNorm, 1-D/2-D RoPE, causal masking, and KV caching.
///
/// Tensor names: `qkv.*`, optional `q_norm.weight`, optional `k_norm.weight`, `out_proj.*`.
pub struct MultiHeadAttention {
    /// Fused query/key/value projection `dim -> 3 * dim`.
    pub qkv: Linear,
    /// Optional per-head RMSNorm on queries (`[head_dim]`).
    pub q_norm: Option<RmsNorm>,
    /// Optional per-head RMSNorm on keys (`[head_dim]`).
    pub k_norm: Option<RmsNorm>,
    /// Output projection `dim -> dim`.
    pub out_proj: Linear,
    config: MultiHeadAttentionConfig,
}

impl MultiHeadAttention {
    /// Initialise a [`MultiHeadAttention`] layer. Panics on invalid config.
    pub fn new(config: MultiHeadAttentionConfig, rng: &mut Rng) -> Self {
        Self::try_new(config, rng).expect("MultiHeadAttention::new")
    }

    /// Fallible constructor validating `config`.
    pub fn try_new(config: MultiHeadAttentionConfig, rng: &mut Rng) -> Result<Self> {
        config.validate()?;
        let d = config.dim;
        let qkv_out =
            d.checked_mul(3).ok_or_else(|| Error::Invalid("MultiHeadAttention: 3 * dim overflow".into()))?;
        let _ = qkv_out
            .checked_mul(d)
            .ok_or_else(|| Error::Invalid("MultiHeadAttention: projection weight size overflow".into()))?;
        let hd = d / config.num_heads;
        let qkv = Linear::new(d, qkv_out, config.bias, rng);
        let q_norm = config.qk_norm.then(|| RmsNorm::new(hd)).transpose()?;
        let k_norm = config.qk_norm.then(|| RmsNorm::new(hd)).transpose()?;
        let out_proj = if config.out_zero_init {
            Linear::from_tensors(
                Tensor::zeros([d, d]).requires_grad_(),
                config.bias.then(|| Tensor::zeros([d]).requires_grad_()),
            )?
        } else {
            Linear::new(d, d, config.bias, rng)
        };
        Ok(Self { qkv, q_norm, k_norm, out_proj, config })
    }

    /// Assemble from explicit sub-layers (useful for tests and custom loading).
    pub fn from_parts(
        config: MultiHeadAttentionConfig,
        qkv: Linear,
        q_norm: Option<RmsNorm>,
        k_norm: Option<RmsNorm>,
        out_proj: Linear,
    ) -> Result<Self> {
        config.validate()?;
        let d = config.dim;
        let qkv_out =
            d.checked_mul(3).ok_or_else(|| Error::Invalid("MultiHeadAttention: 3 * dim overflow".into()))?;
        let hd = d / config.num_heads;
        if qkv.weight.dims() != [qkv_out, d] {
            return Err(Error::Invalid(format!(
                "MultiHeadAttention: qkv weight {:?} does not match [{qkv_out}, {d}]",
                qkv.weight.dims()
            )));
        }
        if out_proj.weight.dims() != [d, d] {
            return Err(Error::Invalid(format!(
                "MultiHeadAttention: out_proj weight {:?} does not match [{d}, {d}]",
                out_proj.weight.dims()
            )));
        }
        if qkv.bias.is_some() != config.bias || out_proj.bias.is_some() != config.bias {
            return Err(Error::Invalid(
                "MultiHeadAttention: qkv/out_proj bias presence must match config.bias".into(),
            ));
        }
        if q_norm.is_some() != config.qk_norm || k_norm.is_some() != config.qk_norm {
            return Err(Error::Invalid(
                "MultiHeadAttention: q_norm/k_norm presence must match config.qk_norm".into(),
            ));
        }
        if let Some(qn) = &q_norm
            && qn.dim() != hd
        {
            return Err(Error::Invalid(format!(
                "MultiHeadAttention: q_norm dim {} != head_dim {hd}",
                qn.dim()
            )));
        }
        if let Some(kn) = &k_norm
            && kn.dim() != hd
        {
            return Err(Error::Invalid(format!(
                "MultiHeadAttention: k_norm dim {} != head_dim {hd}",
                kn.dim()
            )));
        }
        Ok(Self { qkv, q_norm, k_norm, out_proj, config })
    }

    /// Layer configuration.
    pub fn config(&self) -> &MultiHeadAttentionConfig {
        &self.config
    }

    /// Dimension per attention head (`dim / num_heads`).
    pub fn head_dim(&self) -> usize {
        self.config.dim / self.config.num_heads
    }

    /// Run attention on `x` (`[B, N, D]`) with optional 1-D `rope`, 2-D `rope2d` `(table, h, w)`,
    /// incremental `kv_cache`, and additive `attn_mask` (e.g. `0.0` / `-inf`) that broadcasts *into*
    /// `[B, H, N, kv_len]` (rank `<= 4`).
    ///
    /// - When `attn_mask` is `None`, QKV split + optional QK-RMSNorm + optional 2-D RoPE run in a single fused
    ///   `qkv_qk_norm_rope2d` dispatch and scaled dot-product attention runs via fused online-softmax
    ///   `flash_attn` (in `F32` accumulators without materialising `[B, H, N, kv_len]`, writing `[B, N, D]`
    ///   directly).
    /// - When `attn_mask` is `Some`, scores, masking, and softmax run in `F32` and fully `-inf` query rows
    ///   output zero attention weights (and zero score gradients) rather than `NaN`.
    /// - `kv_cache` is updated transactionally only after the forward pass succeeds; on error it is unchanged.
    /// - With 1-D `rope`, positions start at `kv_cache.len()`. With `rope2d`, every chunk uses local
    ///   `(0..h, 0..w)` spatial grid coordinates (for per-frame temporal KV caching, not partial spatial tiles).
    pub fn forward_with(
        &self,
        x: &Tensor,
        rope: Option<&RoPE>,
        rope2d: Option<(&RoPE2d, usize, usize)>,
        kv_cache: Option<&mut KvCache>,
        attn_mask: Option<&Tensor>,
    ) -> Result<Tensor> {
        if rope.is_some() && rope2d.is_some() {
            return Err(Error::Invalid(
                "MultiHeadAttention::forward_with: cannot supply both rope and rope2d".into(),
            ));
        }
        let (b, n, d) = x.dims3().map_err(|_| {
            Error::Invalid(format!("MultiHeadAttention: expected [B, N, D], got {:?}", x.dims()))
        })?;
        if d != self.config.dim {
            return Err(Error::Invalid(format!(
                "MultiHeadAttention: input dim {d} does not match layer dim {}",
                self.config.dim
            )));
        }
        let h = self.config.num_heads;
        let hd = d / h;

        let past_len = kv_cache.as_deref().map_or(0, KvCache::len);
        let kv_len = past_len + n;
        if let Some(mask) = attn_mask {
            validate_attn_mask(mask, [b, h, n, kv_len])?;
        }
        let rope2d_tabs = match rope2d {
            Some((r2, gh, gw)) => {
                if hd != r2.head_dim() {
                    return Err(Error::Invalid(format!(
                        "RoPE2d::apply: head_dim mismatch (input {hd}, table {})",
                        r2.head_dim()
                    )));
                }
                if gh > r2.max_h() || gw > r2.max_w() {
                    return Err(Error::Invalid(format!(
                        "RoPE2d::apply: spatial grid {gh}x{gw} exceeds max {}x{}",
                        r2.max_h(),
                        r2.max_w()
                    )));
                }
                if gh.checked_mul(gw) != Some(n) {
                    return Err(Error::Invalid(format!(
                        "RoPE2d::apply: sequence length {n} != h * w ({gh} * {gw})"
                    )));
                }
                Some((
                    r2.cos_h.narrow(0, 0, gh)?,
                    r2.sin_h.narrow(0, 0, gh)?,
                    r2.cos_w.narrow(0, 0, gw)?,
                    r2.sin_w.narrow(0, 0, gw)?,
                    gh,
                    gw,
                ))
            }
            None => None,
        };
        let rope2d_arg = rope2d_tabs.as_ref().map(|(ch, sh, cw, sw, gh, gw)| (ch, sh, cw, sw, *gh, *gw));
        let (qk_norm, w_q, w_k, eps_q, eps_k) = match (&self.q_norm, &self.k_norm) {
            (Some(qn), Some(kn)) => {
                (true, qn.weight.as_ref(), kn.weight.as_ref(), qn.epsilon() as f32, kn.epsilon() as f32)
            }
            _ => (false, None, None, 1e-6f32, 1e-6f32),
        };
        let scale = (hd as f64).powf(-0.5) as f32;
        let qkv = self.qkv.forward(x)?;

        // Fast path: fused QKV + QK-RMSNorm + RoPE2d + FlashAttention (2 dispatches total, zero transpose copies).
        if rope.is_none() && kv_cache.is_none() && attn_mask.is_none() {
            let out = qkv.fused_qkv_flash_attn(
                h,
                qk_norm,
                w_q,
                w_k,
                eps_q,
                eps_k,
                rope2d_arg,
                scale,
                self.config.causal,
                true,
            )?;
            return self.out_proj.forward(&out);
        }

        let (q, k, v) = qkv.qkv_qk_norm_rope2d(h, qk_norm, w_q, w_k, eps_q, eps_k, rope2d_arg)?;
        let (q, k) = match rope {
            Some(r) => (r.apply(&q, past_len)?, r.apply(&k, past_len)?),
            None => (q, k),
        };
        let (k_full, v_full) = match kv_cache.as_deref() {
            Some(cache) => cache.preview_append(k, v)?,
            None => (k, v),
        };

        let out = if let Some(mask) = attn_mask {
            let mut scores = if self.config.qk_norm
                && q.dtype() == DType::F16
                && k_full.dtype() == DType::F16
                && folo_core::backend::computes_f16(q.device())
            {
                q.matmul_scaled_as(&k_full.transpose(-2, -1)?, scale, DType::F32)?
            } else {
                folo_core::with_autocast(false, || -> folo_core::Result<Tensor> {
                    let q32 = if q.dtype() == DType::F32 { q.clone() } else { q.to_dtype(DType::F32)? };
                    let k32 = if k_full.dtype() == DType::F32 {
                        k_full.clone()
                    } else {
                        k_full.to_dtype(DType::F32)?
                    };
                    q32.mul_scalar(scale)?.matmul(&k32.transpose(-2, -1)?)
                })?
            };
            if self.config.causal && n > 1 {
                let future = build_causal_future_mask(n, kv_len, past_len, scores.device())?;
                let neg_inf = Tensor::full_with([1], f32::NEG_INFINITY as f64, DType::F32, scores.device())?;
                scores = future.where_cond(&neg_inf, &scores)?;
            }
            let mask32 = if mask.dtype() == DType::F32 { mask.clone() } else { mask.to_dtype(DType::F32)? };
            scores = scores.add(&mask32)?;
            // Protect fully `-inf` query rows (e.g. padded queries) from producing NaN in softmax.
            let valid = scores.gt_scalar(f32::NEG_INFINITY)?;
            let has_valid = valid.sum(-1, true)?.gt_scalar(0.0)?;
            let zero = Tensor::zeros_with([1], DType::F32, scores.device())?;
            let safe_scores = has_valid.where_cond(&scores, &zero)?;
            let attn = has_valid.where_cond(&safe_scores.softmax(-1)?, &zero)?;
            let attn = if attn.dtype() == v_full.dtype() { attn } else { attn.to_dtype(v_full.dtype())? };
            attn.matmul(&v_full)?.transpose(1, 2)?.reshape([b, n, d])?
        } else {
            Tensor::flash_attn_with(&q, &k_full, &v_full, scale, self.config.causal, past_len, true)?
                .reshape([b, n, d])?
        };
        let projected = self.out_proj.forward(&out)?;

        if let Some(cache) = kv_cache {
            cache.commit(k_full, v_full);
        }
        Ok(projected)
    }

    /// Run spatial self-attention over an `NCHW` feature map `[B, C, H, W] -> [B, C, H, W]`.
    ///
    /// Always returns a contiguous NCHW tensor so it can sit directly at a `ForwardPlans` boundary.
    pub fn forward_2d(&self, x: &Tensor, rope2d: Option<&RoPE2d>) -> Result<Tensor> {
        let (b, c, h, w) = x.dims4().map_err(|_| {
            Error::Invalid(format!("MultiHeadAttention::forward_2d: expected NCHW, got {:?}", x.dims()))
        })?;
        if c != self.config.dim {
            return Err(Error::Invalid(format!(
                "MultiHeadAttention::forward_2d: input channels {c} != layer dim {}",
                self.config.dim
            )));
        }
        let tokens = x.reshape([b, c, h * w])?.transpose(1, 2)?;
        let out = self.forward_with(&tokens, None, rope2d.map(|r| (r, h, w)), None, None)?;
        Ok(out.transpose(1, 2)?.contiguous()?.reshape([b, c, h, w])?)
    }
}

fn validate_attn_mask(mask: &Tensor, target: [usize; 4]) -> Result<()> {
    let dims = mask.dims();
    if dims.len() > 4 {
        return Err(Error::Invalid(format!(
            "MultiHeadAttention: attn_mask rank {} exceeds 4 (target scores shape {target:?})",
            dims.len()
        )));
    }
    let offset = 4 - dims.len();
    for (i, &md) in dims.iter().enumerate() {
        let td = target[offset + i];
        if md != 1 && md != td {
            return Err(Error::Invalid(format!(
                "MultiHeadAttention: attn_mask shape {dims:?} does not broadcast into scores shape {target:?}"
            )));
        }
    }
    Ok(())
}

/// Build a `[1, 1, q_len, kv_len]` `0.0 / 1.0` mask (`1.0` where `k_pos > past_len + q_pos`) purely on
/// `device` via `O(log2(kv_len))` doubling `cat` ops (zero host-to-device uploads, `ForwardPlans`-safe).
fn build_causal_future_mask(
    q_len: usize,
    kv_len: usize,
    past_len: usize,
    device: folo_core::Device,
) -> Result<Tensor> {
    folo_core::with_no_grad(|| -> Result<Tensor> {
        let mut pos = Tensor::zeros_with([1], DType::F32, device)?;
        let mut len = 1usize;
        while len < kv_len {
            let take = len.min(kv_len - len);
            let next = pos.narrow(0, 0, take)?.add_scalar(len as f32)?;
            pos = Tensor::cat(&[pos, next], 0)?;
            len += take;
        }
        let q_pos = pos.narrow(0, 0, q_len)?.add_scalar(past_len as f32)?.reshape([1, 1, q_len, 1])?;
        let k_pos = pos.reshape([1, 1, 1, kv_len])?;
        Ok(k_pos.gt(&q_pos)?)
    })
}

impl Module for MultiHeadAttention {
    fn visit_children(&self, f: &mut dyn FnMut(&str, &dyn Module)) {
        f("qkv", &self.qkv);
        if let Some(qn) = &self.q_norm {
            f("q_norm", qn);
        }
        if let Some(kn) = &self.k_norm {
            f("k_norm", kn);
        }
        f("out_proj", &self.out_proj);
    }
}

impl Forward for MultiHeadAttention {
    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        self.forward_with(x, None, None, None, None)
    }
}
