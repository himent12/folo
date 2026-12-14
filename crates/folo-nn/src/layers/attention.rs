//! Multi-head self-attention ([`MultiHeadAttention`]) with QK-RMSNorm, 1-D/2-D RoPE, causal masking,
//! 2-D spatial attention, and branching [`KvCache`].

use folo_core::rng::Rng;
use folo_core::{DType, Tensor};

use crate::layers::match_dtype;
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
                let (ch, sh, cw, sw) = r2.slice_tables(hd, n, gh, gw)?;
                Some((ch, sh, cw, sw, gh, gw))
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
                folo_core::with_autocast(false, || -> Result<Tensor> {
                    Ok(match_dtype(&q, DType::F32)?
                        .mul_scalar(scale)?
                        .matmul(&match_dtype(&k_full, DType::F32)?.transpose(-2, -1)?)?)
                })?
            };
            if self.config.causal && n > 1 {
                let future = build_causal_future_mask(n, kv_len, past_len, scores.device())?;
                let neg_inf = Tensor::full_with([1], f32::NEG_INFINITY as f64, DType::F32, scores.device())?;
                scores = future.where_cond(&neg_inf, &scores)?;
            }
            scores = scores.add(&match_dtype(mask, DType::F32)?)?;
            // Protect fully `-inf` query rows (e.g. padded queries) from producing NaN in softmax.
            let valid = scores.gt_scalar(f32::NEG_INFINITY)?;
            let has_valid = valid.sum(-1, true)?.gt_scalar(0.0)?;
            let zero = Tensor::zeros_with([1], DType::F32, scores.device())?;
            let safe_scores = has_valid.where_cond(&scores, &zero)?;
            let attn = match_dtype(&has_valid.where_cond(&safe_scores.softmax(-1)?, &zero)?, v_full.dtype())?;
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

    /// Run windowed 2-D spatial self-attention (`O(H * W * window² * C)`) over an `NCHW` feature
    /// map `[B, C, H, W] -> [B, C, H, W]` with local `[0..window, 0..window]` 2-D RoPE and an
    /// optional Swin-style cyclic `shift` (`0 <= shift < window`).
    ///
    /// - When `h <= window && w <= window`, the entire feature map fits in a single window so this
    ///   delegates directly to [`Self::forward_2d`], preserving exact parity with global attention.
    /// - Otherwise pads `(h, w)` on the bottom/right to multiples of `window`, applies cyclic
    ///   shift along axes with `> 1` window, partitions into `[B * nH * nW, window * window, C]`,
    ///   runs [`Self::forward_with`] with local `(window, window)` 2-D RoPE (so `rope2d` only needs
    ///   `max_h, max_w >= window`), unpartitions, reverses the shift, and unpads via `narrow`.
    /// - Always returns a contiguous NCHW tensor.
    pub fn forward_2d_windowed(
        &self,
        x: &Tensor,
        rope2d: &RoPE2d,
        window: usize,
        shift: usize,
    ) -> Result<Tensor> {
        let (b, c, h, w) = x.dims4().map_err(|_| {
            Error::Invalid(format!(
                "MultiHeadAttention::forward_2d_windowed: expected NCHW, got {:?}",
                x.dims()
            ))
        })?;
        if c != self.config.dim {
            return Err(Error::Invalid(format!(
                "MultiHeadAttention::forward_2d_windowed: input channels {c} != layer dim {}",
                self.config.dim
            )));
        }
        if h == 0 || w == 0 {
            return Err(Error::Invalid(format!(
                "MultiHeadAttention::forward_2d_windowed: spatial dims {h}x{w} must be >= 1"
            )));
        }
        if window == 0 {
            return Err(Error::Invalid(
                "MultiHeadAttention::forward_2d_windowed: window must be >= 1".into(),
            ));
        }
        if shift >= window {
            return Err(Error::Invalid(format!(
                "MultiHeadAttention::forward_2d_windowed: shift ({shift}) must be < window ({window})"
            )));
        }
        if h <= window && w <= window {
            return self.forward_2d(x, Some(rope2d));
        }

        let pad_h = (window - (h % window)) % window;
        let pad_w = (window - (w % window)) % window;
        let hp = h + pad_h;
        let wp = w + pad_w;
        let nh = hp / window;
        let nw = wp / window;

        let mut cur = if pad_h > 0 || pad_w > 0 { x.pad(&[(0, pad_h), (0, pad_w)], 0.0)? } else { x.clone() };
        let shift_h = if nh > 1 { shift } else { 0 };
        let shift_w = if nw > 1 { shift } else { 0 };
        cur = cyclic_roll_neg(&cur, 2, shift_h, hp)?;
        cur = cyclic_roll_neg(&cur, 3, shift_w, wp)?;

        // Partition [B, C, nh * W, nw * W] -> [B * nh * nw, W * W, C].
        let n_win = b.checked_mul(nh).and_then(|v| v.checked_mul(nw)).ok_or_else(|| {
            Error::Invalid("MultiHeadAttention::forward_2d_windowed: window count overflow".into())
        })?;
        let win_tokens = window.checked_mul(window).ok_or_else(|| {
            Error::Invalid("MultiHeadAttention::forward_2d_windowed: window² overflow".into())
        })?;
        let tokens = cur
            .reshape([b, c, nh, window, nw, window])?
            .permute([0, 2, 4, 3, 5, 1])?
            .reshape([n_win, win_tokens, c])?;

        // Build an on-device Swin attention mask whenever padding or cyclic shifting is active so
        // real tokens never attend to zero-padded keys and wrapped opposite borders stay isolated.
        let win_mask = if pad_h > 0 || pad_w > 0 || shift_h > 0 || shift_w > 0 {
            Some(build_window_attn_mask(b, h, w, hp, wp, nh, nw, window, shift_h, shift_w, x.device())?)
        } else {
            None
        };
        let attn_out =
            self.forward_with(&tokens, None, Some((rope2d, window, window)), None, win_mask.as_ref())?;

        // Unpartition [B * nh * nw, W * W, C] -> [B, C, hp, wp].
        let mut out = attn_out
            .reshape([b, nh, nw, window, window, c])?
            .permute([0, 5, 1, 3, 2, 4])?
            .reshape([b, c, hp, wp])?;

        out = cyclic_roll_pos(&out, 2, shift_h, hp)?;
        out = cyclic_roll_pos(&out, 3, shift_w, wp)?;
        if pad_h > 0 {
            out = out.narrow(2, 0, h)?;
        }
        if pad_w > 0 {
            out = out.narrow(3, 0, w)?;
        }
        Ok(out.contiguous()?)
    }
}

fn cyclic_roll_neg(x: &Tensor, dim: usize, shift: usize, len: usize) -> Result<Tensor> {
    if shift == 0 {
        return Ok(x.clone());
    }
    let tail = x.narrow(dim, shift, len - shift)?;
    let head = x.narrow(dim, 0, shift)?;
    Ok(Tensor::cat(&[tail, head], dim)?)
}

fn cyclic_roll_pos(x: &Tensor, dim: usize, shift: usize, len: usize) -> Result<Tensor> {
    if shift == 0 {
        return Ok(x.clone());
    }
    let tail = x.narrow(dim, len - shift, shift)?;
    let head = x.narrow(dim, 0, len - shift)?;
    Ok(Tensor::cat(&[tail, head], dim)?)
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

/// Build `[0, 1, ..., len - 1]` in `F32` purely on `device` via `O(log2(len))` doubling `cat`
/// ops (zero host-to-device uploads, `ForwardPlans`-safe).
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

/// Build an additive `[B * nh * nw, 1, W*W, W*W]` `F32` Swin window attention mask (`0.0` allowed,
/// `-inf` blocked) purely on `device` (zero host uploads, `ForwardPlans`-safe):
/// - Padded positions (`orig_r >= h || orig_c >= w`) cannot be attended to or attend to real tokens.
/// - Under cyclic shifting, tokens from opposite wrapped edges belong to distinct region IDs and
///   never attend across the wrap boundary.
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
        // `orig_r < h` <=> `-orig_r > -h`.
        let real_h = cyclic_roll_neg(&r_idx.neg()?.gt_scalar(-(h as f32))?, 0, shift_h, hp)?;
        let real_w = cyclic_roll_neg(&c_idx.neg()?.gt_scalar(-(w as f32))?, 0, shift_w, wp)?;
        let real_2d = real_h.reshape([hp, 1])?.mul(&real_w.reshape([1, wp])?)?;

        // After `cyclic_roll_neg(shift)`, indices `>= len - shift` wrapped from the opposite border.
        let wrap_h = r_idx.gt_scalar((hp - shift_h) as f32 - 0.5)?;
        let wrap_w = c_idx.gt_scalar((wp - shift_w) as f32 - 0.5)?;
        let reg_raw = wrap_h.reshape([hp, 1])?.mul_scalar(2.0)?.add(&wrap_w.reshape([1, wp])?)?;
        let neg_one = Tensor::full_with([1], -1.0, DType::F32, device)?;
        let reg_2d = real_2d.where_cond(&reg_raw, &neg_one)?;

        let win_reg = reg_2d
            .reshape([nh, window, nw, window])?
            .permute([0, 2, 1, 3])?
            .reshape([num_win, win_tokens])?;
        let win_real = real_2d
            .reshape([nh, window, nw, window])?
            .permute([0, 2, 1, 3])?
            .reshape([num_win, win_tokens])?;

        let q_reg = win_reg.reshape([num_win, 1, win_tokens, 1])?;
        let k_reg = win_reg.reshape([num_win, 1, 1, win_tokens])?;
        // Same integer region ID iff `|q_reg - k_reg| < 0.5`.
        let same_reg = q_reg.sub(&k_reg)?.abs()?.neg()?.gt_scalar(-0.5)?;
        let both_real = win_real
            .reshape([num_win, 1, win_tokens, 1])?
            .mul(&win_real.reshape([num_win, 1, 1, win_tokens])?)?;
        let allowed = same_reg.mul(&both_real)?;

        let zero = Tensor::zeros_with([1], DType::F32, device)?;
        let neg_inf = Tensor::full_with([1], f32::NEG_INFINITY as f64, DType::F32, device)?;
        let mask_1 = allowed.where_cond(&zero, &neg_inf)?;
        if b == 1 {
            Ok(mask_1)
        } else {
            let copies = vec![mask_1; b];
            Ok(Tensor::cat(&copies, 0)?)
        }
    })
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
        let pos = arange_f32(kv_len, device)?;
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

#[cfg(test)]
mod tests {
    use folo_core::Tensor;
    use folo_core::rng::Rng;
    use folo_core::testing::{GradCheck, grad_check_with};

    use super::{MultiHeadAttention, MultiHeadAttentionConfig};
    use crate::Error;
    use crate::layers::rope::RoPE2d;

    fn core_err(e: Error) -> folo_core::Error {
        match e {
            Error::Core(c) => c,
            other => folo_core::Error::InvalidArgument { op: "test", msg: other.to_string() },
        }
    }

    #[test]
    fn windowed_2d_attention_matches_global_when_window_covers_grid() {
        let mut rng = Rng::seed(701);
        let mha = MultiHeadAttention::new(MultiHeadAttentionConfig::new(8, 2), &mut rng);
        let rope = RoPE2d::new(4, 8, 8).unwrap();
        let x = Tensor::randn([2, 8, 4, 6], 0.0, 0.5, &mut rng);

        let global = mha.forward_2d(&x, Some(&rope)).unwrap();
        for (window, shift) in [(6, 0), (8, 0), (8, 4)] {
            let win = mha.forward_2d_windowed(&x, &rope, window, shift).unwrap();
            assert!(win.is_contiguous());
            assert_eq!(win.dims(), global.dims());
            let gv = global.to_vec::<f32>().unwrap();
            let wv = win.to_vec::<f32>().unwrap();
            assert_eq!(
                gv.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                wv.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                "window={window}, shift={shift} should match global attention bit-identically"
            );
        }
    }

    #[test]
    fn windowed_2d_attention_decouples_rope_table_and_validates_args() {
        let mut rng = Rng::seed(702);
        let mha = MultiHeadAttention::new(MultiHeadAttentionConfig::new(8, 2), &mut rng);
        // RoPE2d only sized for window=4, while input grid is 9x11 (> 4)!
        let rope_w4 = RoPE2d::new(4, 4, 4).unwrap();
        let x = Tensor::randn([1, 8, 9, 11], 0.0, 0.5, &mut rng);

        let y0 = mha.forward_2d_windowed(&x, &rope_w4, 4, 0).unwrap();
        let y2 = mha.forward_2d_windowed(&x, &rope_w4, 4, 2).unwrap();
        assert_eq!(y0.dims(), &[1, 8, 9, 11]);
        assert_eq!(y2.dims(), &[1, 8, 9, 11]);
        assert!(y0.is_contiguous() && y2.is_contiguous());
        assert!(y0.to_vec::<f32>().unwrap().iter().all(|v| v.is_finite()));
        assert!(y2.to_vec::<f32>().unwrap().iter().all(|v| v.is_finite()));
        // Shifted window must actually cross-mix windows and differ from unshifted output.
        let diff: f32 = y0
            .to_vec::<f32>()
            .unwrap()
            .iter()
            .zip(y2.to_vec::<f32>().unwrap())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0, f32::max);
        assert!(diff > 1e-4, "shifted windowed attention should differ from unshifted (diff={diff})");

        assert!(mha.forward_2d_windowed(&x, &rope_w4, 0, 0).is_err());
        assert!(mha.forward_2d_windowed(&x, &rope_w4, 4, 4).is_err());
        assert!(mha.forward_2d_windowed(&Tensor::zeros([1, 4, 4, 4]), &rope_w4, 4, 0).is_err());
    }

    #[test]
    fn windowed_2d_attention_odd_grid_finite_diff_grad_check() {
        let mut rng = Rng::seed(703);
        let mha = MultiHeadAttention::new(MultiHeadAttentionConfig::new(8, 2), &mut rng);
        let rope = RoPE2d::new(4, 4, 4).unwrap();
        let x = Tensor::randn([1, 8, 5, 7], 0.0, 0.4, &mut rng);
        let opts = GradCheck { eps: 1e-3, atol: 2e-3, rtol: 2e-2, max_checks: 20, seed: 703 };

        for shift in [0usize, 2] {
            grad_check_with(
                |vs| mha.forward_2d_windowed(&vs[0], &rope, 4, shift).map_err(core_err),
                std::slice::from_ref(&x),
                &opts,
            )
            .unwrap_or_else(|e| panic!("grad_check failed for shift={shift}: {e}"));
        }

        // Single-axis windowing (`nh == 1, nw == 2`, asymmetric shift_h=0, shift_w=2).
        let x_1ax = Tensor::randn([1, 8, 3, 7], 0.0, 0.4, &mut rng);
        grad_check_with(
            |vs| mha.forward_2d_windowed(&vs[0], &rope, 4, 2).map_err(core_err),
            std::slice::from_ref(&x_1ax),
            &opts,
        )
        .unwrap();
    }

    #[test]
    fn windowed_2d_attention_masks_wrapped_edges_and_padded_keys() {
        let mut rng = Rng::seed(704);
        let mha = MultiHeadAttention::new(MultiHeadAttentionConfig::new(8, 2), &mut rng);
        let rope = RoPE2d::new(4, 4, 4).unwrap();

        // 1. 8x8 grid, window=4, shift=2: perturbing row 0 (top edge) must NOT affect row 7 (bottom edge)
        //    even though cyclic shifting places rows [6, 7, 0, 1] into the same window.
        let base = Tensor::randn([2, 8, 8, 8], 0.0, 0.5, &mut rng);
        let mut perturbed_v = base.to_vec::<f32>().unwrap();
        for b_idx in 0..2 {
            for ch in 0..8 {
                for col in 0..8 {
                    perturbed_v[((b_idx * 8 + ch) * 8) * 8 + col] += 5.0; // row 0 only
                }
            }
        }
        let x_top = Tensor::from_vec(perturbed_v, [2, 8, 8, 8]).unwrap();
        let y_base = mha.forward_2d_windowed(&base, &rope, 4, 2).unwrap();
        let y_top = mha.forward_2d_windowed(&x_top, &rope, 4, 2).unwrap();
        let row7_base = y_base.narrow(2, 7, 1).unwrap().to_vec::<f32>().unwrap();
        let row7_top = y_top.narrow(2, 7, 1).unwrap().to_vec::<f32>().unwrap();
        let max_row7_diff: f32 =
            row7_base.iter().zip(&row7_top).map(|(a, b)| (a - b).abs()).fold(0.0, f32::max);
        assert_eq!(
            max_row7_diff, 0.0,
            "shifted window leaked row 0 perturbation into opposite bottom edge row 7 (diff={max_row7_diff})"
        );
        // Same check horizontally: perturbing col 0 must NOT affect col 7.
        let mut perturbed_h = base.to_vec::<f32>().unwrap();
        for b_idx in 0..2 {
            for ch in 0..8 {
                for row in 0..8 {
                    perturbed_h[((b_idx * 8 + ch) * 8 + row) * 8] += 5.0; // col 0 only
                }
            }
        }
        let x_left = Tensor::from_vec(perturbed_h, [2, 8, 8, 8]).unwrap();
        let y_left = mha.forward_2d_windowed(&x_left, &rope, 4, 2).unwrap();
        let col7_base = y_base.narrow(3, 7, 1).unwrap().to_vec::<f32>().unwrap();
        let col7_left = y_left.narrow(3, 7, 1).unwrap().to_vec::<f32>().unwrap();
        let max_col7_diff: f32 =
            col7_base.iter().zip(&col7_left).map(|(a, b)| (a - b).abs()).fold(0.0, f32::max);
        assert_eq!(
            max_col7_diff, 0.0,
            "shifted window leaked col 0 perturbation into opposite right edge col 7 (diff={max_col7_diff})"
        );

        // 2. Non-divisible grid (5x5, window=4 -> 1 real row/col + 3 padded rows/cols in border windows):
        //    changing bias on V or padding length must NOT let padded keys dilute the single real corner pixel.
        //    Specifically, on a 5x5 grid with shift=0, the bottom-right window contains ONLY real pixel (4, 4)
        //    plus 15 padded pixels; with padded keys masked out, (4, 4) must attend 100% to itself!
        let x5 = Tensor::randn([1, 8, 5, 5], 0.0, 0.5, &mut rng);
        let y5 = mha.forward_2d_windowed(&x5, &rope, 4, 0).unwrap();
        let corner_in = x5.narrow(2, 4, 1).unwrap().narrow(3, 4, 1).unwrap();
        let corner_ref = mha.forward_2d(&corner_in, Some(&rope)).unwrap();
        let corner_got = y5.narrow(2, 4, 1).unwrap().narrow(3, 4, 1).unwrap();
        let max_pad_diff: f32 = corner_ref
            .to_vec::<f32>()
            .unwrap()
            .iter()
            .zip(corner_got.to_vec::<f32>().unwrap())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0, f32::max);
        assert!(
            max_pad_diff < 1e-5,
            "padded keys leaked into isolated corner pixel (4,4) on 5x5 grid (diff={max_pad_diff})"
        );
    }
}
