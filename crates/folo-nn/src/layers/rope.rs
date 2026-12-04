//! 1-D and 2-D rotary positional embeddings ([`RoPE`], [`RoPE2d`]).
//!
//! Precomputed cosine and sine tables are registered as [`TensorKind::Buffer`]s so calling
//! [`Module::to_device`] transfers them once and [`RoPE::apply`] / [`RoPE2d::apply`] run purely via tensor
//! ops with zero host-to-device uploads.

use folo_core::{DType, Tensor};

use crate::module::{Module, TensorKind};
use crate::{Error, Result};

/// Default rotary frequency base (`10_000.0`).
pub const ROPE_DEFAULT_BASE: f32 = 10_000.0;

fn validate_base(op: &str, base: f32) -> Result<()> {
    if !base.is_finite() || base <= 0.0 {
        return Err(Error::Invalid(format!("{op}: base must be finite and > 0, got {base}")));
    }
    Ok(())
}

fn match_dtype(t: &Tensor, target: DType) -> Result<Tensor> {
    if t.dtype() == target { Ok(t.clone()) } else { Ok(t.to_dtype(target)?) }
}

fn build_cos_sin_table(max_len: usize, rot_dim: usize, base: f32) -> Result<(Tensor, Tensor)> {
    debug_assert!(rot_dim >= 2 && rot_dim.is_multiple_of(2));
    let half = rot_dim / 2;
    let base_f64 = base as f64;
    let inv_freqs: Vec<f64> =
        (0..half).map(|i| 1.0 / base_f64.powf((2 * i) as f64 / (rot_dim as f64))).collect();
    let total =
        max_len.checked_mul(half).ok_or_else(|| Error::Invalid("RoPE: table size overflow".into()))?;
    let mut cos_v = Vec::with_capacity(total);
    let mut sin_v = Vec::with_capacity(total);
    for pos in 0..max_len {
        let p = pos as f64;
        for &inv in &inv_freqs {
            let angle = p * inv;
            cos_v.push(angle.cos() as f32);
            sin_v.push(angle.sin() as f32);
        }
    }
    Ok((Tensor::from_vec(cos_v, [max_len, half])?, Tensor::from_vec(sin_v, [max_len, half])?))
}

/// 1-D rotary positional embeddings operating on `[B, H, N, D]` tensors.
///
/// Tensor names (buffers): `cos`, `sin` (`[max_seq_len, head_dim / 2]`).
pub struct RoPE {
    /// Precomputed cosines `[max_seq_len, head_dim / 2]`.
    pub cos: Tensor,
    /// Precomputed sines `[max_seq_len, head_dim / 2]`.
    pub sin: Tensor,
    head_dim: usize,
    max_seq_len: usize,
    base: f32,
}

impl RoPE {
    /// Create 1-D `RoPE` with `base = 10_000.0` (requires even `head_dim >= 2` and `max_seq_len >= 1`).
    pub fn new(head_dim: usize, max_seq_len: usize) -> Result<Self> {
        Self::with_base(head_dim, max_seq_len, ROPE_DEFAULT_BASE)
    }

    /// Create 1-D `RoPE` with an explicit frequency `base > 0`.
    pub fn with_base(head_dim: usize, max_seq_len: usize, base: f32) -> Result<Self> {
        if head_dim < 2 || !head_dim.is_multiple_of(2) {
            return Err(Error::Invalid(format!("RoPE: head_dim must be even and >= 2, got {head_dim}")));
        }
        if max_seq_len == 0 {
            return Err(Error::Invalid("RoPE: max_seq_len must be >= 1".into()));
        }
        validate_base("RoPE", base)?;
        let (cos, sin) = build_cos_sin_table(max_seq_len, head_dim, base)?;
        Ok(Self { cos, sin, head_dim, max_seq_len, base })
    }

    /// Head dimension `D`.
    pub fn head_dim(&self) -> usize {
        self.head_dim
    }

    /// Maximum supported sequence length.
    pub fn max_seq_len(&self) -> usize {
        self.max_seq_len
    }

    /// Frequency base.
    pub fn base(&self) -> f32 {
        self.base
    }

    /// Apply rotary embeddings to `x` (`[B, H, N, D]`) at positions `offset..offset + N`.
    pub fn apply(&self, x: &Tensor, offset: usize) -> Result<Tensor> {
        let (_, _, n, d) = x
            .dims4()
            .map_err(|_| Error::Invalid(format!("RoPE::apply: expected [B, H, N, D], got {:?}", x.dims())))?;
        if d != self.head_dim {
            return Err(Error::Invalid(format!(
                "RoPE::apply: head_dim mismatch (input {d}, table {})",
                self.head_dim
            )));
        }
        if offset.checked_add(n).is_none_or(|end| end > self.max_seq_len) {
            return Err(Error::Invalid(format!(
                "RoPE::apply: positions {offset}..{} exceed max_seq_len {}",
                offset.saturating_add(n),
                self.max_seq_len
            )));
        }
        let half = d / 2;
        let dt = x.dtype();
        let x_in = match_dtype(x, DType::F32)?;
        let c = match_dtype(&self.cos.narrow(0, offset, n)?, DType::F32)?.reshape([1, 1, n, half])?;
        let s = match_dtype(&self.sin.narrow(0, offset, n)?, DType::F32)?.reshape([1, 1, n, half])?;
        let x1 = x_in.narrow(3, 0, half)?;
        let x2 = x_in.narrow(3, half, half)?;
        let y1 = x1.mul(&c)?.sub(&x2.mul(&s)?)?;
        let y2 = x1.mul(&s)?.add(&x2.mul(&c)?)?;
        let y = Tensor::cat(&[y1, y2], 3)?;
        match_dtype(&y, dt)
    }
}

impl Module for RoPE {
    fn visit_tensors(&self, f: &mut dyn FnMut(&str, &Tensor, TensorKind)) {
        f("cos", &self.cos, TensorKind::Buffer);
        f("sin", &self.sin, TensorKind::Buffer);
    }
}

/// 2-D spatial rotary positional embeddings operating on `[B, H, h * w, D]` tensors.
///
/// Applies independent Y-axis rotation to the first `D / 2` channels and X-axis rotation to the second
/// `D / 2` channels.
///
/// Tensor names (buffers): `cos_h`, `sin_h` (`[max_h, D / 4]`), `cos_w`, `sin_w` (`[max_w, D / 4]`).
pub struct RoPE2d {
    /// Precomputed Y-axis cosines `[max_h, head_dim / 4]`.
    pub cos_h: Tensor,
    /// Precomputed Y-axis sines `[max_h, head_dim / 4]`.
    pub sin_h: Tensor,
    /// Precomputed X-axis cosines `[max_w, head_dim / 4]`.
    pub cos_w: Tensor,
    /// Precomputed X-axis sines `[max_w, head_dim / 4]`.
    pub sin_w: Tensor,
    head_dim: usize,
    max_h: usize,
    max_w: usize,
    base: f32,
}

impl RoPE2d {
    /// Create 2-D `RoPE2d` with `base = 10_000.0` (requires `head_dim` divisible by 4, `max_h >= 1`, `max_w >= 1`).
    pub fn new(head_dim: usize, max_h: usize, max_w: usize) -> Result<Self> {
        Self::with_base(head_dim, max_h, max_w, ROPE_DEFAULT_BASE)
    }

    /// Create 2-D `RoPE2d` with an explicit frequency `base > 0`.
    pub fn with_base(head_dim: usize, max_h: usize, max_w: usize, base: f32) -> Result<Self> {
        if head_dim < 4 || !head_dim.is_multiple_of(4) {
            return Err(Error::Invalid(format!(
                "RoPE2d: head_dim must be >= 4 and divisible by 4, got {head_dim}"
            )));
        }
        if max_h == 0 || max_w == 0 {
            return Err(Error::Invalid(format!("RoPE2d: max_h ({max_h}) and max_w ({max_w}) must be >= 1")));
        }
        validate_base("RoPE2d", base)?;
        let axis_dim = head_dim / 2;
        let (cos_h, sin_h) = build_cos_sin_table(max_h, axis_dim, base)?;
        let (cos_w, sin_w) = build_cos_sin_table(max_w, axis_dim, base)?;
        Ok(Self { cos_h, sin_h, cos_w, sin_w, head_dim, max_h, max_w, base })
    }

    /// Head dimension `D`.
    pub fn head_dim(&self) -> usize {
        self.head_dim
    }

    /// Maximum supported grid height.
    pub fn max_h(&self) -> usize {
        self.max_h
    }

    /// Maximum supported grid width.
    pub fn max_w(&self) -> usize {
        self.max_w
    }

    /// Frequency base.
    pub fn base(&self) -> f32 {
        self.base
    }

    /// Apply 2-D spatial rotary embeddings to `x` (`[B, H, h * w, D]`).
    pub fn apply(&self, x: &Tensor, h: usize, w: usize) -> Result<Tensor> {
        let (b, heads, n, d) = x.dims4().map_err(|_| {
            Error::Invalid(format!("RoPE2d::apply: expected [B, H, h * w, D], got {:?}", x.dims()))
        })?;
        if d != self.head_dim {
            return Err(Error::Invalid(format!(
                "RoPE2d::apply: head_dim mismatch (input {d}, table {})",
                self.head_dim
            )));
        }
        if h > self.max_h || w > self.max_w {
            return Err(Error::Invalid(format!(
                "RoPE2d::apply: spatial grid {h}x{w} exceeds max {}x{}",
                self.max_h, self.max_w
            )));
        }
        if h.checked_mul(w) != Some(n) {
            return Err(Error::Invalid(format!("RoPE2d::apply: sequence length {n} != h * w ({h} * {w})")));
        }
        let axis_dim = d / 2;
        let q = d / 4;
        let dt = x.dtype();
        let x5 = match_dtype(x, DType::F32)?.reshape([b, heads, h, w, d])?;

        let ch = match_dtype(&self.cos_h.narrow(0, 0, h)?, DType::F32)?.reshape([1, 1, h, 1, q])?;
        let sh = match_dtype(&self.sin_h.narrow(0, 0, h)?, DType::F32)?.reshape([1, 1, h, 1, q])?;
        let xy1 = x5.narrow(4, 0, q)?;
        let xy2 = x5.narrow(4, q, q)?;
        let ry1 = xy1.mul(&ch)?.sub(&xy2.mul(&sh)?)?;
        let ry2 = xy1.mul(&sh)?.add(&xy2.mul(&ch)?)?;

        let cw = match_dtype(&self.cos_w.narrow(0, 0, w)?, DType::F32)?.reshape([1, 1, 1, w, q])?;
        let sw = match_dtype(&self.sin_w.narrow(0, 0, w)?, DType::F32)?.reshape([1, 1, 1, w, q])?;
        let xx1 = x5.narrow(4, axis_dim, q)?;
        let xx2 = x5.narrow(4, axis_dim + q, q)?;
        let rx1 = xx1.mul(&cw)?.sub(&xx2.mul(&sw)?)?;
        let rx2 = xx1.mul(&sw)?.add(&xx2.mul(&cw)?)?;

        let y = Tensor::cat(&[ry1, ry2, rx1, rx2], 4)?.reshape([b, heads, n, d])?;
        match_dtype(&y, dt)
    }
}

impl Module for RoPE2d {
    fn visit_tensors(&self, f: &mut dyn FnMut(&str, &Tensor, TensorKind)) {
        f("cos_h", &self.cos_h, TensorKind::Buffer);
        f("sin_h", &self.sin_h, TensorKind::Buffer);
        f("cos_w", &self.cos_w, TensorKind::Buffer);
        f("sin_w", &self.sin_w, TensorKind::Buffer);
    }
}
