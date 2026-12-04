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

    /// Append new `(k, v)` tensors (`[B, H, T_new, head_dim]`) and return the full concatenated `(K, V)`.
    pub fn append(&mut self, k: Tensor, v: Tensor) -> Result<(Tensor, Tensor)> {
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
        let (full_k, full_v) = match (&self.k, &self.v) {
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
                (Tensor::cat(&[pk, &k], 2)?, Tensor::cat(&[pv, &v], 2)?)
            }
            _ => (k, v),
        };
        self.k = Some(full_k.clone());
        self.v = Some(full_v.clone());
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
        let hd = d / config.num_heads;
        let qkv = Linear::new(d, 3 * d, config.bias, rng);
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
        let (d, hd) = (config.dim, config.dim / config.num_heads);
        if qkv.weight.dims() != [3 * d, d] {
            return Err(Error::Invalid(format!(
                "MultiHeadAttention: qkv weight {:?} does not match [{}, {d}]",
                qkv.weight.dims(),
                3 * d
            )));
        }
        if out_proj.weight.dims() != [d, d] {
            return Err(Error::Invalid(format!(
                "MultiHeadAttention: out_proj weight {:?} does not match [{d}, {d}]",
                out_proj.weight.dims()
            )));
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
    /// incremental `kv_cache`, and broadcastable additive `attn_mask` (e.g. `0.0` / `-inf`).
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

        let qkv = self.qkv.forward(x)?;
        let q = qkv.narrow(2, 0, d)?.reshape([b, n, h, hd])?.transpose(1, 2)?;
        let k = qkv.narrow(2, d, d)?.reshape([b, n, h, hd])?.transpose(1, 2)?;
        let v = qkv.narrow(2, 2 * d, d)?.reshape([b, n, h, hd])?.transpose(1, 2)?;

        let q = match &self.q_norm {
            Some(qn) => qn.forward(&q)?,
            None => q,
        };
        let k = match &self.k_norm {
            Some(kn) => kn.forward(&k)?,
            None => k,
        };

        let past_len = kv_cache.as_deref().map_or(0, KvCache::len);
        let (q, k) = if let Some(r) = rope {
            (r.apply(&q, past_len)?, r.apply(&k, past_len)?)
        } else if let Some((r2, gh, gw)) = rope2d {
            (r2.apply(&q, gh, gw)?, r2.apply(&k, gh, gw)?)
        } else {
            (q, k)
        };

        let (k, v) = match kv_cache {
            Some(cache) => cache.append(k, v)?,
            None => (k, v),
        };
        let kv_len = k.dims()[2];

        let scale = (hd as f64).powf(-0.5) as f32;
        let mut scores = q.matmul(&k.transpose(-2, -1)?)?.mul_scalar(scale)?;

        if self.config.causal && n > 1 {
            let mask = causal_mask(n, kv_len, past_len, scores.dtype(), scores.device())?;
            scores = scores.add(&mask)?;
        }
        if let Some(mask) = attn_mask {
            let mask =
                if mask.dtype() == scores.dtype() { mask.clone() } else { mask.to_dtype(scores.dtype())? };
            scores = scores.add(&mask)?;
        }

        let attn = scores.softmax(-1)?;
        let out = attn.matmul(&v)?;
        let out = out.transpose(1, 2)?.reshape([b, n, d])?;
        self.out_proj.forward(&out)
    }

    /// Run spatial self-attention over an `NCHW` feature map `[B, C, H, W] -> [B, C, H, W]`.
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
        Ok(out.transpose(1, 2)?.reshape([b, c, h, w])?)
    }
}

fn causal_mask(
    q_len: usize,
    kv_len: usize,
    past_len: usize,
    dtype: DType,
    device: folo_core::Device,
) -> Result<Tensor> {
    let mut vals = vec![0.0f32; q_len * kv_len];
    for i in 0..q_len {
        let max_key = past_len + i;
        let row = &mut vals[i * kv_len..(i + 1) * kv_len];
        for (j, cell) in row.iter_mut().enumerate() {
            if j > max_key {
                *cell = f32::NEG_INFINITY;
            }
        }
    }
    let mut mask = Tensor::from_vec(vals, [1, 1, q_len, kv_len])?;
    if !device.is_cpu() {
        mask = mask.to_device(device)?;
    }
    if dtype != DType::F32 {
        mask = mask.to_dtype(dtype)?;
    }
    Ok(mask)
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
