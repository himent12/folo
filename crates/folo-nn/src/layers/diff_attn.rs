//! Differential Multi-Head Attention ([`DiffMultiHeadAttention`]) with QK-RMSNorm, optional 1-D/2-D
//! RoPE, causal/additive masking, and per-head [`RmsNorm`] output scaling.
//!
//! Splits queries and keys into paired subspaces `(Q1, K1)` and `(Q2, K2)` per head and computes
//! `(softmax(Q1 K1ᵀ / √d_k) - λ · softmax(Q2 K2ᵀ / √d_k)) V`, cancelling common-mode background
//! attention noise (Ye et al., Differential Transformer, arXiv:2410.05258).

use folo_core::rng::Rng;
use folo_core::{DType, Tensor};

use crate::init;
use crate::layers::match_dtype;
use crate::layers::norm::RmsNorm;
use crate::layers::rope::{RoPE, RoPE2d};
use crate::layers::simple::Linear;
use crate::module::{Forward, Module, TensorKind};
use crate::{Error, Result};

/// Standard deviation used to initialise differential lambda vectors (`0.1`).
pub const DIFF_ATTN_LAMBDA_STD: f64 = 0.1;
/// Exponent clamp applied to `λ_q · λ_k` in [`DiffMultiHeadAttention::lambda`] so `exp(d1)` and
/// `exp(d2)` stay finite (`<= 5.54e34`) and avoid `inf - inf = NaN` in forward.
const LAMBDA_EXP_CLAMP: f32 = 80.0;
/// Maximum per-subspace head dimension supported natively by the GPU `Tensor::flash_attn` kernel.
const FLASH_ATTN_MAX_HEAD_DIM: usize = 1024;
/// Query tile size used under `no_grad` on the dense/masked fallback path to keep peak memory bounded
/// at `O(B * H * Q_CHUNK * N)` instead of `O(B * H * N²)`.
const DIFF_ATTN_QUERY_CHUNK: usize = 256;

/// Depth-scheduled initial differential weight `λ_init(layer_idx) = 0.8 - 0.6 · exp(-0.3 · layer_idx)`
/// (0-based layer index: `0.2` at layer 0, approaching `0.8` in deep layers).
pub fn diff_attn_lambda_init(layer_idx: usize) -> f32 {
    (0.8 - 0.6 * (-0.3 * layer_idx as f64).exp()) as f32
}

/// Configuration for [`DiffMultiHeadAttention`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DiffMultiHeadAttentionConfig {
    /// Total model/embedding dimension `D`.
    pub dim: usize,
    /// Number of differential attention heads `H` (`dim % num_heads == 0`).
    pub num_heads: usize,
    /// Optional per-subspace query/key head dimension `d_k`.
    /// When `None`, defaults to `dim / (2 * num_heads)` (requires `dim % (2 * num_heads) == 0`).
    pub qk_head_dim: Option<usize>,
    /// Apply per-subspace [`RmsNorm`] to Q and K before RoPE / dot-product (default `true`).
    pub qk_norm: bool,
    /// Include bias terms in `qkv` and `out_proj` projections (default `true`).
    pub bias: bool,
    /// Apply causal lower-triangular masking (default `false`).
    pub causal: bool,
    /// Zero-initialise `out_proj` weight (and bias) for residual branches (default `false`).
    pub out_zero_init: bool,
    /// Initial scalar offset `λ_init ∈ [0, 1)` (default `diff_attn_lambda_init(0) = 0.2`).
    pub lambda_init: f32,
}

impl DiffMultiHeadAttentionConfig {
    /// Default config: `qk_head_dim = None` (`dim / (2 * num_heads)`), `qk_norm = true`, `bias = true`,
    /// `causal = false`, `out_zero_init = false`, `lambda_init = diff_attn_lambda_init(0)`.
    pub fn new(dim: usize, num_heads: usize) -> Self {
        Self {
            dim,
            num_heads,
            qk_head_dim: None,
            qk_norm: true,
            bias: true,
            causal: false,
            out_zero_init: false,
            lambda_init: diff_attn_lambda_init(0),
        }
    }

    /// Override the per-subspace query/key head dimension `d_k` (`>= 1`).
    pub fn qk_head_dim(mut self, head_dim: usize) -> Self {
        self.qk_head_dim = Some(head_dim);
        self
    }

    /// Enable or disable per-subspace Q/K [`RmsNorm`].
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

    /// Set `λ_init` explicitly (`0.0 <= lambda_init < 1.0`).
    pub fn lambda_init(mut self, lambda_init: f32) -> Self {
        self.lambda_init = lambda_init;
        self
    }

    /// Set `λ_init` from a 0-based transformer layer index via [`diff_attn_lambda_init`].
    pub fn layer_index(mut self, layer_idx: usize) -> Self {
        self.lambda_init = diff_attn_lambda_init(layer_idx);
        self
    }

    fn resolved_dims(&self) -> Result<(usize, usize, usize, usize)> {
        if self.dim == 0 || self.num_heads == 0 || !self.dim.is_multiple_of(self.num_heads) {
            return Err(Error::Invalid(format!(
                "DiffMultiHeadAttention: dim ({}) must be positive and divisible by num_heads ({})",
                self.dim, self.num_heads
            )));
        }
        if !self.lambda_init.is_finite() || !(0.0..1.0).contains(&self.lambda_init) {
            return Err(Error::Invalid(format!(
                "DiffMultiHeadAttention: lambda_init must be finite and in [0, 1), got {}",
                self.lambda_init
            )));
        }
        let v_head_dim = self.dim / self.num_heads;
        let qk_head_dim = match self.qk_head_dim {
            Some(dk) => {
                if dk == 0 {
                    return Err(Error::Invalid("DiffMultiHeadAttention: qk_head_dim must be >= 1".into()));
                }
                dk
            }
            None => {
                let two_h = self
                    .num_heads
                    .checked_mul(2)
                    .ok_or_else(|| Error::Invalid("DiffMultiHeadAttention: 2 * num_heads overflow".into()))?;
                if !self.dim.is_multiple_of(two_h) {
                    return Err(Error::Invalid(format!(
                        "DiffMultiHeadAttention: dim ({}) must be divisible by 2 * num_heads ({two_h}) when qk_head_dim is unset",
                        self.dim
                    )));
                }
                self.dim / two_h
            }
        };
        let two_h = self
            .num_heads
            .checked_mul(2)
            .ok_or_else(|| Error::Invalid("DiffMultiHeadAttention: 2 * num_heads overflow".into()))?;
        let q_dim = two_h
            .checked_mul(qk_head_dim)
            .ok_or_else(|| Error::Invalid("DiffMultiHeadAttention: q_dim overflow".into()))?;
        let qkv_out = q_dim
            .checked_mul(2)
            .and_then(|v| v.checked_add(self.dim))
            .ok_or_else(|| Error::Invalid("DiffMultiHeadAttention: qkv projection size overflow".into()))?;
        let _ = qkv_out
            .checked_mul(self.dim)
            .and_then(|elems| elems.checked_mul(std::mem::size_of::<f32>()))
            .filter(|&bytes| bytes <= isize::MAX as usize)
            .ok_or_else(|| Error::Invalid("DiffMultiHeadAttention: qkv weight size overflow".into()))?;
        Ok((qk_head_dim, v_head_dim, q_dim, qkv_out))
    }
}

/// Differential Multi-Head Attention with paired Q/K subspaces, QK-RMSNorm, optional 1-D/2-D RoPE,
/// and per-head [`RmsNorm`] output stabilisation.
///
/// Tensor names: `lambda_q1`, `lambda_k1`, `lambda_q2`, `lambda_k2`, `qkv.*`, optional `q_norm.weight`,
/// optional `k_norm.weight`, `subln.weight`, `out_proj.*`.
pub struct DiffMultiHeadAttention {
    /// Fused query/key/value projection `dim -> 2 * (2 * num_heads * qk_head_dim) + dim`.
    pub qkv: Linear,
    /// Optional per-subspace RMSNorm on queries (`[qk_head_dim]`).
    pub q_norm: Option<RmsNorm>,
    /// Optional per-subspace RMSNorm on keys (`[qk_head_dim]`).
    pub k_norm: Option<RmsNorm>,
    /// Per-head output RMSNorm (`[v_head_dim]`, shared across heads).
    pub subln: RmsNorm,
    /// Output projection `dim -> dim`.
    pub out_proj: Linear,
    /// Learnable reparameterisation vector `λ_{q1}` (`[qk_head_dim]`).
    pub lambda_q1: Tensor,
    /// Learnable reparameterisation vector `λ_{k1}` (`[qk_head_dim]`).
    pub lambda_k1: Tensor,
    /// Learnable reparameterisation vector `λ_{q2}` (`[qk_head_dim]`).
    pub lambda_q2: Tensor,
    /// Learnable reparameterisation vector `λ_{k2}` (`[qk_head_dim]`).
    pub lambda_k2: Tensor,
    config: DiffMultiHeadAttentionConfig,
    qk_head_dim: usize,
    v_head_dim: usize,
    q_dim: usize,
}

impl DiffMultiHeadAttention {
    /// Initialise a [`DiffMultiHeadAttention`] layer. Panics on invalid `config`.
    pub fn new(config: DiffMultiHeadAttentionConfig, rng: &mut Rng) -> Self {
        Self::try_new(config, rng).expect("DiffMultiHeadAttention::new")
    }

    /// Fallible constructor validating `config`.
    pub fn try_new(config: DiffMultiHeadAttentionConfig, rng: &mut Rng) -> Result<Self> {
        let (qk_head_dim, v_head_dim, q_dim, qkv_out) = config.resolved_dims()?;
        let d = config.dim;
        let qkv = Linear::new(d, qkv_out, config.bias, rng);
        let q_norm = config.qk_norm.then(|| RmsNorm::new(qk_head_dim)).transpose()?;
        let k_norm = config.qk_norm.then(|| RmsNorm::new(qk_head_dim)).transpose()?;
        let subln = RmsNorm::new(v_head_dim)?;
        let out_proj = if config.out_zero_init {
            Linear::from_tensors(
                Tensor::zeros([d, d]).requires_grad_(),
                config.bias.then(|| Tensor::zeros([d]).requires_grad_()),
            )?
        } else {
            Linear::new(d, d, config.bias, rng)
        };
        let lambda_q1 = init::normal([qk_head_dim], DIFF_ATTN_LAMBDA_STD, rng).requires_grad_();
        let lambda_k1 = init::normal([qk_head_dim], DIFF_ATTN_LAMBDA_STD, rng).requires_grad_();
        let lambda_q2 = init::normal([qk_head_dim], DIFF_ATTN_LAMBDA_STD, rng).requires_grad_();
        let lambda_k2 = init::normal([qk_head_dim], DIFF_ATTN_LAMBDA_STD, rng).requires_grad_();
        Ok(Self {
            qkv,
            q_norm,
            k_norm,
            subln,
            out_proj,
            lambda_q1,
            lambda_k1,
            lambda_q2,
            lambda_k2,
            config,
            qk_head_dim,
            v_head_dim,
            q_dim,
        })
    }

    /// Assemble from explicit sub-layers and lambda vectors (useful for tests and custom loading).
    #[allow(clippy::too_many_arguments)]
    pub fn from_parts(
        config: DiffMultiHeadAttentionConfig,
        qkv: Linear,
        q_norm: Option<RmsNorm>,
        k_norm: Option<RmsNorm>,
        subln: RmsNorm,
        out_proj: Linear,
        lambda_q1: Tensor,
        lambda_k1: Tensor,
        lambda_q2: Tensor,
        lambda_k2: Tensor,
    ) -> Result<Self> {
        let (qk_head_dim, v_head_dim, q_dim, qkv_out) = config.resolved_dims()?;
        let d = config.dim;
        if qkv.weight.dims() != [qkv_out, d] {
            return Err(Error::Invalid(format!(
                "DiffMultiHeadAttention: qkv weight {:?} does not match [{qkv_out}, {d}]",
                qkv.weight.dims()
            )));
        }
        if out_proj.weight.dims() != [d, d] {
            return Err(Error::Invalid(format!(
                "DiffMultiHeadAttention: out_proj weight {:?} does not match [{d}, {d}]",
                out_proj.weight.dims()
            )));
        }
        if qkv.bias.is_some() != config.bias || out_proj.bias.is_some() != config.bias {
            return Err(Error::Invalid(
                "DiffMultiHeadAttention: qkv/out_proj bias presence must match config.bias".into(),
            ));
        }
        if q_norm.is_some() != config.qk_norm || k_norm.is_some() != config.qk_norm {
            return Err(Error::Invalid(
                "DiffMultiHeadAttention: q_norm/k_norm presence must match config.qk_norm".into(),
            ));
        }
        if let Some(qn) = &q_norm
            && qn.dim() != qk_head_dim
        {
            return Err(Error::Invalid(format!(
                "DiffMultiHeadAttention: q_norm dim {} != qk_head_dim {qk_head_dim}",
                qn.dim()
            )));
        }
        if let Some(kn) = &k_norm
            && kn.dim() != qk_head_dim
        {
            return Err(Error::Invalid(format!(
                "DiffMultiHeadAttention: k_norm dim {} != qk_head_dim {qk_head_dim}",
                kn.dim()
            )));
        }
        if subln.dim() != v_head_dim {
            return Err(Error::Invalid(format!(
                "DiffMultiHeadAttention: subln dim {} != v_head_dim {v_head_dim}",
                subln.dim()
            )));
        }
        for (name, t) in [
            ("lambda_q1", &lambda_q1),
            ("lambda_k1", &lambda_k1),
            ("lambda_q2", &lambda_q2),
            ("lambda_k2", &lambda_k2),
        ] {
            if !t.dtype().is_float() || t.dims() != [qk_head_dim] {
                return Err(Error::Invalid(format!(
                    "DiffMultiHeadAttention: {name} must be float [{qk_head_dim}], got {:?} {}",
                    t.dims(),
                    t.dtype()
                )));
            }
        }
        Ok(Self {
            qkv,
            q_norm,
            k_norm,
            subln,
            out_proj,
            lambda_q1,
            lambda_k1,
            lambda_q2,
            lambda_k2,
            config,
            qk_head_dim,
            v_head_dim,
            q_dim,
        })
    }

    /// Layer configuration.
    pub fn config(&self) -> &DiffMultiHeadAttentionConfig {
        &self.config
    }

    /// Dimension `d_k` of each paired query/key subspace (`Q1`, `Q2`, `K1`, `K2`).
    pub fn qk_head_dim(&self) -> usize {
        self.qk_head_dim
    }

    /// Value head dimension (`dim / num_heads`).
    pub fn v_head_dim(&self) -> usize {
        self.v_head_dim
    }

    /// Differentiable reparameterised scalar `λ = exp(clamp(λ_q1 · λ_k1)) - exp(clamp(λ_q2 · λ_k2)) + λ_init`
    /// in `F32`.
    ///
    /// Each dot product is clamped to `[-80, 80]` before exponentiation so `exp(d1)` and `exp(d2)` stay
    /// finite (`<= 5.54e34`) and equal large dots evaluate cleanly to `λ_init` without `inf - inf = NaN`.
    /// Note that extreme individual vector entries multiplying `exp(±80)` in the backward pass can still
    /// exceed `F32` range.
    pub fn lambda(&self) -> Result<Tensor> {
        folo_core::with_autocast(false, || -> Result<Tensor> {
            let q1 = match_dtype(&self.lambda_q1, DType::F32)?;
            let k1 = match_dtype(&self.lambda_k1, DType::F32)?;
            let q2 = match_dtype(&self.lambda_q2, DType::F32)?;
            let k2 = match_dtype(&self.lambda_k2, DType::F32)?;
            let d1 = q1.mul(&k1)?.sum(-1, false)?.clamp(-LAMBDA_EXP_CLAMP, LAMBDA_EXP_CLAMP)?;
            let d2 = q2.mul(&k2)?.sum(-1, false)?.clamp(-LAMBDA_EXP_CLAMP, LAMBDA_EXP_CLAMP)?;
            let e1 = d1.exp()?;
            let e2 = d2.exp()?;
            Ok(e1.sub(&e2)?.add_scalar(self.config.lambda_init)?)
        })
    }

    /// Run differential self-attention on `x` (`[B, N, D]`) with optional 1-D `rope`, 2-D `rope2d`
    /// `(table, h, w)`, and additive `attn_mask` (broadcastable into `[B, H, N, N]`, rank `<= 4`).
    ///
    /// Note that `rope` / `rope2d` tables must be sized for [`Self::qk_head_dim`].
    ///
    /// **Memory & execution paths:**
    /// - Under `no_grad` with `attn_mask == None`, `v_head_dim % qk_head_dim == 0`, and
    ///   `qk_head_dim <= 1024`, runs linearly in `O(N)` memory via strict-`F32` [`Tensor::flash_attn`]
    ///   batched across `[B, 2·H, N, d_k]` (preventing `F16` branch rounding prior to subtraction and
    ///   avoiding host fallback on unsupported GPU head widths).
    /// - Under `no_grad` otherwise (custom `attn_mask`, non-multiple `v_head_dim`, or `qk_head_dim > 1024`),
    ///   tiles queries in blocks of `256` (`O(B·H·256·N)` peak memory).
    /// - During training (`is_grad_enabled()`), batches paired `(Q1, Q2)` and `(K1, K2)` in a single
    ///   `[B, 2·H, N, N]` matmul/softmax (`O(B·H·N²)` memory) so large-offset gradients stay exact even
    ///   when `qk_norm` is disabled. Output contexts stay in `F32` through `subln` before casting back
    ///   to the input dtype so large asymmetric `λ` values cannot overflow `F16` prior to normalisation.
    pub fn forward_with(
        &self,
        x: &Tensor,
        rope: Option<&RoPE>,
        rope2d: Option<(&RoPE2d, usize, usize)>,
        attn_mask: Option<&Tensor>,
    ) -> Result<Tensor> {
        if rope.is_some() && rope2d.is_some() {
            return Err(Error::Invalid(
                "DiffMultiHeadAttention::forward_with: cannot supply both rope and rope2d".into(),
            ));
        }
        let (b, n, d) = x.dims3().map_err(|_| {
            Error::Invalid(format!("DiffMultiHeadAttention: expected [B, N, D], got {:?}", x.dims()))
        })?;
        if d != self.config.dim {
            return Err(Error::Invalid(format!(
                "DiffMultiHeadAttention: input dim {d} does not match layer dim {}",
                self.config.dim
            )));
        }
        if b == 0 || n == 0 {
            return Err(Error::Invalid(format!(
                "DiffMultiHeadAttention: batch ({b}) and sequence length ({n}) must be >= 1"
            )));
        }
        let h = self.config.num_heads;
        let dk = self.qk_head_dim;
        let vd = self.v_head_dim;
        let qd = self.q_dim;
        if let Some(mask) = attn_mask {
            validate_diff_mask(mask, [b, h, n, n])?;
        }

        let qkv = self.qkv.forward(x)?;
        let mut q = qkv.narrow(2, 0, qd)?.reshape([b, n, 2 * h, dk])?.transpose(1, 2)?;
        let mut k = qkv.narrow(2, qd, qd)?.reshape([b, n, 2 * h, dk])?.transpose(1, 2)?;
        let v = qkv.narrow(2, 2 * qd, d)?.reshape([b, n, h, vd])?.transpose(1, 2)?;

        if let Some(qn) = &self.q_norm {
            q = qn.forward(&q)?;
        }
        if let Some(kn) = &self.k_norm {
            k = kn.forward(&k)?;
        }
        if let Some(r) = rope {
            q = r.apply(&q, 0)?;
            k = r.apply(&k, 0)?;
        } else if let Some((r2, gh, gw)) = rope2d {
            q = r2.apply(&q, gh, gw)?;
            k = r2.apply(&k, gh, gw)?;
        }

        let scale = (dk as f64).powf(-0.5) as f32;
        let v_dt = v.dtype();
        let lam = self.lambda()?.reshape([1, 1, 1, 1])?;

        // Keep differential context in F32 through `subln` before casting back to `v_dt` so neither
        // branch rounds to F16 prior to subtraction and large asymmetric `λ` cannot overflow F16
        // before RMSNorm rescales the context.
        let ctx_f32 = if !folo_core::is_grad_enabled()
            && attn_mask.is_none()
            && vd.is_multiple_of(dk)
            && dk <= FLASH_ATTN_MAX_HEAD_DIM
        {
            // O(N)-memory strict-F32 FlashAttention inference path: (A1 - λ A2) V = A1 V - λ (A2 V).
            folo_core::with_autocast(false, || -> Result<Tensor> {
                let q_c = match_dtype(&q, DType::F32)?.contiguous()?;
                let k_c = match_dtype(&k, DType::F32)?.contiguous()?;
                let v_f32 = match_dtype(&v, DType::F32)?;
                let n_chunks = vd / dk;
                let mut chunks = Vec::with_capacity(n_chunks);
                for c in 0..n_chunks {
                    let vc = if n_chunks == 1 { v_f32.clone() } else { v_f32.narrow(3, c * dk, dk)? };
                    let vc2 = vc.unsqueeze(2)?.broadcast_to([b, h, 2, n, dk])?.contiguous()?.reshape([
                        b,
                        2 * h,
                        n,
                        dk,
                    ])?;
                    let o_pair = Tensor::flash_attn(&q_c, &k_c, &vc2, scale, self.config.causal)?
                        .reshape([b, h, 2, n, dk])?;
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
            let v_f32 = folo_core::with_autocast(false, || match_dtype(&v, DType::F32))?;
            let mask_4d = attn_mask.map(pad_mask_to_4d).transpose()?;
            let use_chunked = !folo_core::is_grad_enabled() && n > DIFF_ATTN_QUERY_CHUNK;
            if use_chunked {
                let mut outs = Vec::with_capacity(n.div_ceil(DIFF_ATTN_QUERY_CHUNK));
                let mut qs = 0usize;
                while qs < n {
                    let qlen = (n - qs).min(DIFF_ATTN_QUERY_CHUNK);
                    let q_blk = q.narrow(2, qs, qlen)?;
                    let m_blk = match &mask_4d {
                        Some(m4) if m4.dims()[2] > 1 => Some(m4.narrow(2, qs, qlen)?),
                        Some(m4) => Some(m4.clone()),
                        None => None,
                    };
                    outs.push(self.diff_attn_batched(
                        &q_blk,
                        &k_t,
                        &v_f32,
                        b,
                        h,
                        qlen,
                        n,
                        qs,
                        scale,
                        m_blk.as_ref(),
                        &lam,
                    )?);
                    qs += qlen;
                }
                Tensor::cat(&outs, 2)?
            } else {
                self.diff_attn_batched(&q, &k_t, &v_f32, b, h, n, n, 0, scale, mask_4d.as_ref(), &lam)?
            }
        };

        let normed = folo_core::with_autocast(false, || -> Result<Tensor> {
            let subln_w = self.subln.weight.as_ref().map(|w| match_dtype(w, DType::F32)).transpose()?;
            let s = ctx_f32
                .rms_norm(subln_w.as_ref(), self.subln.epsilon() as f32)?
                .mul_scalar(1.0 - self.config.lambda_init)?;
            match_dtype(&s, v_dt)
        })?;
        let merged = normed.transpose(1, 2)?.reshape([b, n, d])?;
        self.out_proj.forward(&merged)
    }

    #[allow(clippy::too_many_arguments)]
    fn diff_attn_batched(
        &self,
        q: &Tensor,
        k_t: &Tensor,
        v_f32: &Tensor,
        b: usize,
        h: usize,
        nq: usize,
        nk: usize,
        q_offset: usize,
        scale: f32,
        mask_4d: Option<&Tensor>,
        lam: &Tensor,
    ) -> Result<Tensor> {
        let mut scores = if self.config.qk_norm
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
            if self.config.causal && nk > 1 {
                let future = build_causal_future_mask_window(nq, nk, q_offset, scores.device())?;
                let neg_inf = Tensor::full_with([1], f32::NEG_INFINITY as f64, DType::F32, scores.device())?;
                scores = future.where_cond(&neg_inf, &scores)?;
            }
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

    /// Run spatial differential self-attention over an `NCHW` feature map `[B, C, H, W] -> [B, C, H, W]`.
    ///
    /// Always returns a contiguous `NCHW` tensor.
    pub fn forward_2d(&self, x: &Tensor, rope2d: Option<&RoPE2d>) -> Result<Tensor> {
        let (b, c, h, w) = x.dims4().map_err(|_| {
            Error::Invalid(format!("DiffMultiHeadAttention::forward_2d: expected NCHW, got {:?}", x.dims()))
        })?;
        if c != self.config.dim {
            return Err(Error::Invalid(format!(
                "DiffMultiHeadAttention::forward_2d: input channels {c} != layer dim {}",
                self.config.dim
            )));
        }
        let tokens = x.reshape([b, c, h * w])?.transpose(1, 2)?;
        let out = self.forward_with(&tokens, None, rope2d.map(|r| (r, h, w)), None)?;
        Ok(out.transpose(1, 2)?.contiguous()?.reshape([b, c, h, w])?)
    }
}

fn validate_diff_mask(mask: &Tensor, target: [usize; 4]) -> Result<()> {
    let dims = mask.dims();
    if dims.len() > 4 {
        return Err(Error::Invalid(format!(
            "DiffMultiHeadAttention: attn_mask rank {} exceeds 4 (target scores shape {target:?})",
            dims.len()
        )));
    }
    let offset = 4 - dims.len();
    for (i, &md) in dims.iter().enumerate() {
        let td = target[offset + i];
        if md != 1 && md != td {
            return Err(Error::Invalid(format!(
                "DiffMultiHeadAttention: attn_mask shape {dims:?} does not broadcast into scores shape {target:?}"
            )));
        }
    }
    Ok(())
}

fn safe_softmax_last(scores: &Tensor) -> Result<Tensor> {
    let valid = scores.gt_scalar(f32::NEG_INFINITY)?;
    let has_valid = valid.sum(-1, true)?.gt_scalar(0.0)?;
    let zero = Tensor::zeros_with([1], DType::F32, scores.device())?;
    let safe = has_valid.where_cond(scores, &zero)?;
    Ok(has_valid.where_cond(&safe.softmax(-1)?, &zero)?)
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

fn pad_mask_to_4d(mask: &Tensor) -> Result<Tensor> {
    let dims = mask.dims();
    if dims.len() == 4 {
        return Ok(mask.clone());
    }
    let mut target = [1usize; 4];
    let offset = 4 - dims.len();
    target[offset..].copy_from_slice(dims);
    Ok(mask.reshape(target)?)
}

fn build_causal_future_mask_window(
    nq: usize,
    nk: usize,
    q_offset: usize,
    device: folo_core::Device,
) -> Result<Tensor> {
    folo_core::with_no_grad(|| -> Result<Tensor> {
        let q_pos = arange_f32(nq, device)?.add_scalar(q_offset as f32)?.reshape([1, 1, nq, 1])?;
        let k_pos = arange_f32(nk, device)?.reshape([1, 1, 1, nk])?;
        Ok(k_pos.gt(&q_pos)?)
    })
}

impl Module for DiffMultiHeadAttention {
    fn visit_tensors(&self, f: &mut dyn FnMut(&str, &Tensor, TensorKind)) {
        f("lambda_q1", &self.lambda_q1, TensorKind::Parameter);
        f("lambda_k1", &self.lambda_k1, TensorKind::Parameter);
        f("lambda_q2", &self.lambda_q2, TensorKind::Parameter);
        f("lambda_k2", &self.lambda_k2, TensorKind::Parameter);
    }

    fn visit_children(&self, f: &mut dyn FnMut(&str, &dyn Module)) {
        f("qkv", &self.qkv);
        if let Some(qn) = &self.q_norm {
            f("q_norm", qn);
        }
        if let Some(kn) = &self.k_norm {
            f("k_norm", kn);
        }
        f("subln", &self.subln);
        f("out_proj", &self.out_proj);
    }
}

impl Forward for DiffMultiHeadAttention {
    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        self.forward_with(x, None, None, None)
    }
}
