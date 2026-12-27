//! Multi-head self-attention ([`MultiHeadAttention`]) with QK-RMSNorm, 1-D/2-D RoPE, causal masking,
//! 2-D spatial attention, and branching [`KvCache`].

use folo_core::rng::Rng;
use folo_core::{DType, Result as CoreResult, Tensor};

use super::config_setters;
use crate::layers::match_dtype;
use crate::layers::norm::RmsNorm;
use crate::layers::rope::{RoPE, RoPE2d};
use crate::layers::simple::Linear;
use crate::module::{Forward, Module};
use crate::{Error, Result};

const OP: &str = "MultiHeadAttention";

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
        invalid_if!(new_len > cur, "KvCache::truncate: new_len ({new_len}) exceeds current len ({cur})");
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
        invalid_if!(
            k.dims() != v.dims(),
            "KvCache::append: k shape {:?} != v shape {:?}",
            k.dims(),
            v.dims()
        );
        invalid_if!(
            k.dtype() != v.dtype() || k.device() != v.device(),
            "KvCache::append: k ({}, {:?}) and v ({}, {:?}) must match dtype and device",
            k.dtype(),
            k.device(),
            v.dtype(),
            v.device()
        );
        match (&self.k, &self.v) {
            (Some(pk), Some(pv)) => {
                let (bp, hp, _, dp) = pk.dims4()?;
                invalid_if!(
                    (bp, hp, dp) != (bk, hk, dk) || (bp, hp, dp) != (bv, hv, dv),
                    "KvCache::append: incoming [{bk}, {hk}, _, {dk}] incompatible with cached [{bp}, {hp}, _, {dp}]"
                );
                invalid_if!(
                    pk.dtype() != k.dtype() || pk.device() != k.device(),
                    "KvCache::append: incoming ({}, {:?}) does not match cached ({}, {:?})",
                    k.dtype(),
                    k.device(),
                    pk.dtype(),
                    pk.device()
                );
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

    config_setters! {
        /// Enable or disable per-head Q/K [`RmsNorm`].
        qk_norm: bool;
        /// Enable or disable linear projection biases.
        bias: bool;
        /// Enable or disable causal attention masking.
        causal: bool;
        /// Enable or disable zero-initialisation of `out_proj`.
        out_zero_init: bool;
    }

    fn resolved_dims(&self) -> Result<(usize, usize)> {
        let hd = check_heads(OP, self.dim, self.num_heads)?;
        let qkv_out = self
            .dim
            .checked_mul(3)
            .ok_or_else(|| Error::Invalid("MultiHeadAttention: 3 * dim overflow".into()))?;
        Ok((hd, qkv_out))
    }
}

pub(super) fn check_heads(op: &str, dim: usize, num_heads: usize) -> Result<usize> {
    invalid_if!(
        dim == 0 || num_heads == 0 || !dim.is_multiple_of(num_heads),
        "{op}: dim ({dim}) must be positive and divisible by num_heads ({num_heads})"
    );
    Ok(dim / num_heads)
}

pub(super) fn check_projections(
    op: &str,
    dim: usize,
    qkv_out: usize,
    bias: bool,
    qkv: &Linear,
    out_proj: &Linear,
) -> Result<()> {
    for (name, layer, rows) in [("qkv", qkv, qkv_out), ("out_proj", out_proj, dim)] {
        invalid_if!(
            layer.weight.dims() != [rows, dim],
            "{op}: {name} weight {:?} does not match [{rows}, {dim}]",
            layer.weight.dims()
        );
    }
    invalid_if!(
        qkv.bias.is_some() != bias || out_proj.bias.is_some() != bias,
        "{op}: qkv/out_proj bias presence must match config.bias"
    );
    Ok(())
}

pub(super) fn check_norms(
    op: &str,
    width_name: &str,
    width: usize,
    enabled: bool,
    q: &Option<RmsNorm>,
    k: &Option<RmsNorm>,
) -> Result<()> {
    invalid_if!(
        q.is_some() != enabled || k.is_some() != enabled,
        "{op}: q_norm/k_norm presence must match config.qk_norm"
    );
    for (name, norm) in [("q_norm", q), ("k_norm", k)] {
        if let Some(norm) = norm
            && norm.dim() != width
        {
            return Err(Error::Invalid(format!("{op}: {name} dim {} != {width_name} {width}", norm.dim())));
        }
    }
    Ok(())
}

pub(super) fn token_dims(
    op: &str,
    x: &Tensor,
    dim: usize,
    rope: Option<&RoPE>,
    rope2d: Option<(&RoPE2d, usize, usize)>,
) -> Result<(usize, usize, usize)> {
    invalid_if!(rope.is_some() && rope2d.is_some(), "{op}::forward_with: cannot supply both rope and rope2d");
    let (b, n, d) =
        x.dims3().map_err(|_| Error::Invalid(format!("{op}: expected [B, N, D], got {:?}", x.dims())))?;
    invalid_if!(d != dim, "{op}: input dim {d} does not match layer dim {dim}");
    Ok((b, n, d))
}

pub(super) fn spatial_dims(op: &str, x: &Tensor, dim: usize) -> Result<(usize, usize, usize, usize)> {
    let (b, c, h, w) =
        x.dims4().map_err(|_| Error::Invalid(format!("{op}: expected NCHW, got {:?}", x.dims())))?;
    invalid_if!(c != dim, "{op}: input channels {c} != layer dim {dim}");
    Ok((b, c, h, w))
}

pub(super) fn init_qkv_and_norms(
    dim: usize,
    qkv_out: usize,
    qk_norm: bool,
    norm_dim: usize,
    bias: bool,
    out_zero_init: bool,
    rng: &mut Rng,
) -> Result<(Linear, Option<RmsNorm>, Option<RmsNorm>, Linear)> {
    let qkv = Linear::new(dim, qkv_out, bias, rng);
    let q_norm = qk_norm.then(|| RmsNorm::new(norm_dim)).transpose()?;
    let k_norm = qk_norm.then(|| RmsNorm::new(norm_dim)).transpose()?;
    let out_proj =
        if out_zero_init { Linear::zeros(dim, dim, bias)? } else { Linear::new(dim, dim, bias, rng) };
    Ok((qkv, q_norm, k_norm, out_proj))
}

pub(super) fn scaled_qk_scores(q: &Tensor, k_t: &Tensor, scale: f32, qk_norm: bool) -> Result<Tensor> {
    if qk_norm
        && q.dtype() == DType::F16
        && k_t.dtype() == DType::F16
        && folo_core::backend::computes_f16(q.device())
    {
        Ok(q.matmul_scaled_as(k_t, scale, DType::F32)?)
    } else {
        folo_core::with_autocast(false, || -> Result<Tensor> {
            Ok(match_dtype(q, DType::F32)?.mul_scalar(scale)?.matmul(&match_dtype(k_t, DType::F32)?)?)
        })
    }
}

pub(super) fn apply_causal_mask(scores: Tensor, nq: usize, nk: usize, q_offset: usize) -> Result<Tensor> {
    let future = folo_core::with_no_grad(|| -> Result<Tensor> {
        let pos = arange_f32(nk, scores.device())?;
        let q_pos = pos.narrow(0, 0, nq)?.add_scalar(q_offset as f32)?.reshape([1, 1, nq, 1])?;
        Ok(pos.reshape([1, 1, 1, nk])?.gt(&q_pos)?)
    })?;
    let neg_inf = Tensor::full_with([1], f32::NEG_INFINITY as f64, DType::F32, scores.device())?;
    Ok(future.where_cond(&neg_inf, &scores)?)
}

pub(super) fn forward_2d_spatial(
    op: &str,
    dim: usize,
    x: &Tensor,
    f: impl FnOnce(&Tensor, usize, usize) -> Result<Tensor>,
) -> Result<Tensor> {
    let (b, c, h, w) = spatial_dims(op, x, dim)?;
    let tokens = x.reshape([b, c, h * w])?.transpose(1, 2)?;
    let out = f(&tokens, h, w)?;
    Ok(out.transpose(1, 2)?.contiguous()?.reshape([b, c, h, w])?)
}

pub(super) fn visit_attn_children(
    qkv: &Linear,
    q_norm: Option<&RmsNorm>,
    k_norm: Option<&RmsNorm>,
    subln: Option<&RmsNorm>,
    out_proj: &Linear,
    f: &mut dyn FnMut(&str, &dyn Module),
) {
    f("qkv", qkv);
    if let Some(qn) = q_norm {
        f("q_norm", qn);
    }
    if let Some(kn) = k_norm {
        f("k_norm", kn);
    }
    if let Some(sl) = subln {
        f("subln", sl);
    }
    f("out_proj", out_proj);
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
        let (hd, qkv_out) = config.resolved_dims()?;
        let _ = qkv_out
            .checked_mul(config.dim)
            .ok_or_else(|| Error::Invalid("MultiHeadAttention: projection weight size overflow".into()))?;
        let (qkv, q_norm, k_norm, out_proj) = init_qkv_and_norms(
            config.dim,
            qkv_out,
            config.qk_norm,
            hd,
            config.bias,
            config.out_zero_init,
            rng,
        )?;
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
        let (hd, qkv_out) = config.resolved_dims()?;
        check_projections(OP, config.dim, qkv_out, config.bias, &qkv, &out_proj)?;
        check_norms(OP, "head_dim", hd, config.qk_norm, &q_norm, &k_norm)?;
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
        let (b, n, d) = token_dims(OP, x, self.config.dim, rope, rope2d)?;
        let h = self.config.num_heads;
        let hd = d / h;

        let past_len = kv_cache.as_deref().map_or(0, KvCache::len);
        let kv_len = past_len + n;
        if let Some(mask) = attn_mask {
            validate_attn_mask(OP, mask, [b, h, n, kv_len])?;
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
            let mut scores = scaled_qk_scores(&q, &k_full.transpose(-2, -1)?, scale, self.config.qk_norm)?;
            if self.config.causal && n > 1 {
                scores = apply_causal_mask(scores, n, kv_len, past_len)?;
            }
            scores = scores.add(&match_dtype(mask, DType::F32)?)?;
            let attn = match_dtype(&safe_softmax_last(&scores)?, v_full.dtype())?;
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
        forward_2d_spatial("MultiHeadAttention::forward_2d", self.config.dim, x, |tokens, h, w| {
            self.forward_with(tokens, None, rope2d.map(|r| (r, h, w)), None, None)
        })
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
        let (b, c, h, w) = spatial_dims("MultiHeadAttention::forward_2d_windowed", x, self.config.dim)?;
        invalid_if!(
            h == 0 || w == 0,
            "MultiHeadAttention::forward_2d_windowed: spatial dims {h}x{w} must be >= 1"
        );
        if window == 0 {
            return Err(Error::Invalid(
                "MultiHeadAttention::forward_2d_windowed: window must be >= 1".into(),
            ));
        }
        invalid_if!(
            shift >= window,
            "MultiHeadAttention::forward_2d_windowed: shift ({shift}) must be < window ({window})"
        );
        if h <= window && w <= window {
            return self.forward_2d(x, Some(rope2d));
        }

        WindowAttention::MultiHead.map(x, [b, c, h, w], window, shift, |tokens, mask| {
            self.forward_with(tokens, None, Some((rope2d, window, window)), None, mask)
        })
    }
}

/// Spatial attention paths sharing the same coordinate transform.
#[derive(Clone, Copy)]
pub enum WindowAttention {
    /// Multi-head layer with checked window counts.
    MultiHead,
    /// Omni differential block with its original mask dispatch order.
    Differential,
}

impl WindowAttention {
    /// Map a validated NCHW grid to local attention windows and restore its original extent.
    pub fn map<E: From<folo_core::Error> + From<Error>>(
        self,
        x: &Tensor,
        [b, c, h, w]: [usize; 4],
        window: usize,
        shift: usize,
        attend: impl FnOnce(&Tensor, Option<&Tensor>) -> std::result::Result<Tensor, E>,
    ) -> std::result::Result<Tensor, E> {
        let pad_h = (window - (h % window)) % window;
        let pad_w = (window - (w % window)) % window;
        let hp = h + pad_h;
        let wp = w + pad_w;
        let nh = hp / window;
        let nw = wp / window;

        let mut cur = if pad_h > 0 || pad_w > 0 { x.pad(&[(0, pad_h), (0, pad_w)], 0.0)? } else { x.clone() };
        let shift_h = if nh > 1 { shift } else { 0 };
        let shift_w = if nw > 1 { shift } else { 0 };
        cur = cyclic_roll(&cur, 2, shift_h, hp, true)?;
        cur = cyclic_roll(&cur, 3, shift_w, wp, true)?;

        // Partition [B, C, nh * W, nw * W] -> [B * nh * nw, W * W, C].
        let (n_win, win_tokens) = match self {
            Self::MultiHead => {
                let n_win = b.checked_mul(nh).and_then(|v| v.checked_mul(nw)).ok_or_else(|| {
                    Error::Invalid("MultiHeadAttention::forward_2d_windowed: window count overflow".into())
                })?;
                let win_tokens = window.checked_mul(window).ok_or_else(|| {
                    Error::Invalid("MultiHeadAttention::forward_2d_windowed: window² overflow".into())
                })?;
                (n_win, win_tokens)
            }
            Self::Differential => (b * nh * nw, window * window),
        };
        let tokens = cur
            .reshape([b, c, nh, window, nw, window])?
            .permute([0, 2, 4, 3, 5, 1])?
            .reshape([n_win, win_tokens, c])?;

        drop(cur);
        // Build an on-device Swin attention mask whenever padding or cyclic shifting is active so
        // real tokens never attend to zero-padded keys and wrapped opposite borders stay isolated.
        let win_mask = if pad_h > 0 || pad_w > 0 || shift_h > 0 || shift_w > 0 {
            Some(build_window_attn_mask(self, b, h, w, hp, wp, nh, nw, window, shift_h, shift_w, x.device())?)
        } else {
            None
        };
        let attn_out = attend(&tokens, win_mask.as_ref())?;
        drop((tokens, win_mask));

        // Unpartition [B * nh * nw, W * W, C] -> [B, C, hp, wp].
        let mut out = attn_out
            .reshape([b, nh, nw, window, window, c])?
            .permute([0, 5, 1, 3, 2, 4])?
            .reshape([b, c, hp, wp])?;

        drop(attn_out);
        out = cyclic_roll(&out, 2, shift_h, hp, false)?;
        out = cyclic_roll(&out, 3, shift_w, wp, false)?;
        if pad_h > 0 {
            out = out.narrow(2, 0, h)?;
        }
        if pad_w > 0 {
            out = out.narrow(3, 0, w)?;
        }
        Ok(out.contiguous()?)
    }
}

fn cyclic_roll(x: &Tensor, dim: usize, shift: usize, len: usize, neg: bool) -> CoreResult<Tensor> {
    if shift == 0 {
        return Ok(x.clone());
    }
    let split = if neg { shift } else { len - shift };
    Tensor::cat(&[x.narrow(dim, split, len - split)?, x.narrow(dim, 0, split)?], dim)
}

pub(super) fn validate_attn_mask(op: &str, mask: &Tensor, target: [usize; 4]) -> Result<()> {
    let dims = mask.dims();
    invalid_if!(
        dims.len() > 4,
        "{op}: attn_mask rank {} exceeds 4 (target scores shape {target:?})",
        dims.len()
    );
    let offset = 4 - dims.len();
    for (i, &md) in dims.iter().enumerate() {
        let td = target[offset + i];
        invalid_if!(
            md != 1 && md != td,
            "{op}: attn_mask shape {dims:?} does not broadcast into scores shape {target:?}"
        );
    }
    Ok(())
}

/// Fully masked query rows must yield zero weights and gradients instead of NaNs.
pub(super) fn safe_softmax_last(scores: &Tensor) -> Result<Tensor> {
    let valid = scores.gt_scalar(f32::NEG_INFINITY)?;
    let has_valid = valid.sum(-1, true)?.gt_scalar(0.0)?;
    let zero = Tensor::zeros_with([1], DType::F32, scores.device())?;
    let safe = has_valid.where_cond(scores, &zero)?;
    Ok(has_valid.where_cond(&safe.softmax(-1)?, &zero)?)
}

/// Build `[0, 1, ..., len - 1]` in `F32` purely on `device` via `O(log2(len))` doubling `cat`
/// ops (zero host-to-device uploads, `ForwardPlans`-safe).
pub(super) fn arange_f32(len: usize, device: folo_core::Device) -> CoreResult<Tensor> {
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
    kind: WindowAttention,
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
) -> CoreResult<Tensor> {
    folo_core::with_no_grad(|| -> CoreResult<Tensor> {
        let win_tokens = window * window;
        let num_win = nh * nw;

        let r_idx = arange_f32(hp, device)?;
        let c_idx = arange_f32(wp, device)?;
        // `orig_r < h` <=> `-orig_r > -h`.
        let real_h = cyclic_roll(&r_idx.neg()?.gt_scalar(-(h as f32))?, 0, shift_h, hp, true)?;
        let real_w = cyclic_roll(&c_idx.neg()?.gt_scalar(-(w as f32))?, 0, shift_w, wp, true)?;
        let real_2d = real_h.reshape([hp, 1])?.mul(&real_w.reshape([1, wp])?)?;

        // After `cyclic_roll_neg(shift)`, indices `>= len - shift` wrapped from the opposite border.
        let wrap_h = r_idx.gt_scalar((hp - shift_h) as f32 - 0.5)?;
        let wrap_w = c_idx.gt_scalar((wp - shift_w) as f32 - 0.5)?;
        let reg_raw = wrap_h.reshape([hp, 1])?.mul_scalar(2.0)?.add(&wrap_w.reshape([1, wp])?)?;
        let neg_one = Tensor::full_with([1], -1.0, DType::F32, device)?;
        let reg_2d = real_2d.where_cond(&reg_raw, &neg_one)?;

        let win_flat = |t: &Tensor| -> CoreResult<Tensor> {
            t.reshape([nh, window, nw, window])?.permute([0, 2, 1, 3])?.reshape([num_win, win_tokens])
        };
        let (win_reg, win_real) = (win_flat(&reg_2d)?, win_flat(&real_2d)?);

        let q_reg = win_reg.reshape([num_win, 1, win_tokens, 1])?;
        let k_reg = win_reg.reshape([num_win, 1, 1, win_tokens])?;
        // Same integer region ID iff `|q_reg - k_reg| < 0.5`.
        let same_reg = q_reg.sub(&k_reg)?.abs()?.neg()?.gt_scalar(-0.5)?;
        let both_real = win_real
            .reshape([num_win, 1, win_tokens, 1])?
            .mul(&win_real.reshape([num_win, 1, 1, win_tokens])?)?;
        // GPU plans record clears and fills as well as arithmetic. Keep their order per path.
        let fills = || -> CoreResult<_> {
            Ok((
                Tensor::zeros_with([1], DType::F32, device)?,
                Tensor::full_with([1], f32::NEG_INFINITY as f64, DType::F32, device)?,
            ))
        };
        let (allowed, (zero, neg_inf)) = match kind {
            WindowAttention::MultiHead => (same_reg.mul(&both_real)?, fills()?),
            WindowAttention::Differential => {
                let constants = fills()?;
                (same_reg.mul(&both_real)?, constants)
            }
        };
        let mask_1 = allowed.where_cond(&zero, &neg_inf)?;
        // Release the three window-sized masks before allocating the batched result.
        drop((allowed, same_reg, both_real));
        if b == 1 {
            Ok(mask_1)
        } else {
            let copies = vec![mask_1; b];
            Tensor::cat(&copies, 0)
        }
    })
}

impl Module for MultiHeadAttention {
    fn visit_children(&self, f: &mut dyn FnMut(&str, &dyn Module)) {
        visit_attn_children(&self.qkv, self.q_norm.as_ref(), self.k_norm.as_ref(), None, &self.out_proj, f);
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

    fn f32s(t: &Tensor) -> Vec<f32> {
        t.to_vec::<f32>().unwrap()
    }

    fn max_diff(a: &Tensor, b: &Tensor) -> f32 {
        let (av, bv) = (f32s(a), f32s(b));
        assert_eq!(av.len(), bv.len());
        av.iter()
            .zip(bv)
            .map(|(x, y)| (x - y).abs())
            .fold(0.0, |acc, d| if d.is_nan() || acc.is_nan() { f32::NAN } else { acc.max(d) })
    }

    fn setup(seed: u64, rope_hw: usize) -> (Rng, MultiHeadAttention, RoPE2d) {
        let mut rng = Rng::seed(seed);
        let mha = MultiHeadAttention::new(MultiHeadAttentionConfig::new(8, 2), &mut rng);
        let rope = RoPE2d::new(4, rope_hw, rope_hw).unwrap();
        (rng, mha, rope)
    }

    #[test]
    fn windowed_2d_attention_matches_global_when_window_covers_grid() {
        let (mut rng, mha, rope) = setup(701, 8);
        let x = Tensor::randn([2, 8, 4, 6], 0.0, 0.5, &mut rng);
        let global = mha.forward_2d(&x, Some(&rope)).unwrap();
        let gbits: Vec<u32> = f32s(&global).into_iter().map(f32::to_bits).collect();
        for (window, shift) in [(6, 0), (8, 0), (8, 4)] {
            let win = mha.forward_2d_windowed(&x, &rope, window, shift).unwrap();
            assert!(win.is_contiguous() && win.dims() == global.dims());
            let wbits: Vec<u32> = f32s(&win).into_iter().map(f32::to_bits).collect();
            assert_eq!(gbits, wbits, "window={window}, shift={shift}");
        }
    }

    #[test]
    fn windowed_2d_attention_decouples_rope_table_and_validates_args() {
        let (mut rng, mha, rope_w4) = setup(702, 4);
        let x = Tensor::randn([1, 8, 9, 11], 0.0, 0.5, &mut rng);
        let y0 = mha.forward_2d_windowed(&x, &rope_w4, 4, 0).unwrap();
        let y2 = mha.forward_2d_windowed(&x, &rope_w4, 4, 2).unwrap();
        assert_eq!((y0.dims(), y2.dims()), (&[1, 8, 9, 11][..], &[1, 8, 9, 11][..]));
        assert!(y0.is_contiguous() && y2.is_contiguous());
        assert!(f32s(&y0).iter().chain(&f32s(&y2)).all(|v| v.is_finite()));
        assert!(max_diff(&y0, &y2) > 1e-4, "shifted windowed attention should differ from unshifted");

        assert!(mha.forward_2d_windowed(&x, &rope_w4, 0, 0).is_err());
        assert!(mha.forward_2d_windowed(&x, &rope_w4, 4, 4).is_err());
        assert!(mha.forward_2d_windowed(&Tensor::zeros([1, 4, 4, 4]), &rope_w4, 4, 0).is_err());
    }

    #[test]
    fn windowed_2d_attention_odd_grid_finite_diff_grad_check() {
        let (mut rng, mha, rope) = setup(703, 4);
        let opts = GradCheck { eps: 1e-3, atol: 2e-3, rtol: 2e-2, max_checks: 20, seed: 703 };
        let x = Tensor::randn([1, 8, 5, 7], 0.0, 0.4, &mut rng);
        let x_1ax = Tensor::randn([1, 8, 3, 7], 0.0, 0.4, &mut rng);
        for (inp, shift) in [(&x, 0usize), (&x, 2), (&x_1ax, 2)] {
            grad_check_with(
                |vs| mha.forward_2d_windowed(&vs[0], &rope, 4, shift).map_err(core_err),
                std::slice::from_ref(inp),
                &opts,
            )
            .unwrap_or_else(|e| panic!("grad_check failed for shift={shift}: {e}"));
        }
    }

    #[test]
    fn windowed_2d_attention_masks_wrapped_edges_and_padded_keys() {
        let (mut rng, mha, rope) = setup(704, 4);
        let base = Tensor::randn([2, 8, 8, 8], 0.0, 0.5, &mut rng);
        let y_base = mha.forward_2d_windowed(&base, &rope, 4, 2).unwrap();

        for (dim, label, bump_col) in [(2usize, "row", false), (3, "col", true)] {
            let mut pv = f32s(&base);
            for b in 0..2 {
                for c in 0..8 {
                    for k in 0..8 {
                        let (r, col) = if bump_col { (k, 0) } else { (0, k) };
                        pv[((b * 8 + c) * 8 + r) * 8 + col] += 5.0;
                    }
                }
            }
            let y_p =
                mha.forward_2d_windowed(&Tensor::from_vec(pv, [2, 8, 8, 8]).unwrap(), &rope, 4, 2).unwrap();
            let diff = max_diff(&y_base.narrow(dim, 7, 1).unwrap(), &y_p.narrow(dim, 7, 1).unwrap());
            assert_eq!(diff, 0.0, "shifted window leaked {label} 0 into opposite edge (diff={diff})");
        }

        let x5 = Tensor::randn([1, 8, 5, 5], 0.0, 0.5, &mut rng);
        let y5 = mha.forward_2d_windowed(&x5, &rope, 4, 0).unwrap();
        let corner = |t: &Tensor| t.narrow(2, 4, 1).unwrap().narrow(3, 4, 1).unwrap();
        let diff = max_diff(&mha.forward_2d(&corner(&x5), Some(&rope)).unwrap(), &corner(&y5));
        assert!(diff < 1e-5, "padded keys leaked into isolated corner pixel (diff={diff})");
    }
}
