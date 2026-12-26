//! Conditioning layers for diffusion, flow-matching, and world-model blocks ([`FiLM`], [`AdaLNZero`]).

use folo_core::{Shape, Tensor};

use crate::layers::match_dtype;
use crate::layers::simple::Linear;
use crate::module::{Forward, Module};
use crate::{Error, Result};

fn zero_cond_linear(op: &str, cond_dim: usize, dim: usize, mult: usize) -> Result<Linear> {
    if cond_dim == 0 || dim == 0 {
        return Err(Error::Invalid(format!("{op}: cond_dim ({cond_dim}) and dim ({dim}) must be > 0")));
    }
    let out_f =
        dim.checked_mul(mult).ok_or_else(|| Error::Invalid(format!("{op}: {mult} * dim overflow")))?;
    Linear::zeros(cond_dim, out_f, true)
}

fn validate_cond_linear(op: &str, proj: &Linear, mult: usize) -> Result<usize> {
    let (out_f, in_f) = proj.weight.dims2()?;
    if in_f == 0 || out_f == 0 || !out_f.is_multiple_of(mult) {
        return Err(Error::Invalid(format!(
            "{op}: proj weight {:?} must have positive dims and out_features divisible by {mult}",
            proj.weight.dims()
        )));
    }
    Ok(out_f / mult)
}

fn check_cond_2d(op: &str, cond: &Tensor, expected: usize) -> Result<usize> {
    let (b, cd) = cond
        .dims2()
        .map_err(|_| Error::Invalid(format!("{op}: cond must be [B, cond_dim], got {:?}", cond.dims())))?;
    if cd != expected {
        return Err(Error::Invalid(format!("{op}: cond has dim {cd}, expected {expected}")));
    }
    Ok(b)
}

pub(super) fn apply_affine(x: &Tensor, scale: &Tensor, shift: &Tensor, shape: Shape) -> Result<Tensor> {
    let dt = x.dtype();
    let scale = match_dtype(scale, dt)?.reshape(shape.clone())?.add_scalar(1.0)?;
    let shift = match_dtype(shift, dt)?.reshape(shape)?;
    Ok(x.mul(&scale)?.add(&shift)?)
}

/// Feature-wise Linear Modulation (AdaGN conditioning): `y = x * (1 + scale) + shift`.
///
/// The internal projection `Linear(cond_dim, 2 * channels)` is zero-initialised (`weight = 0, bias = 0`) so
/// at initialisation [`FiLM::modulate_4d`] and [`FiLM::modulate_3d`] are exact identity functions.
///
/// Tensor names: `proj.weight`, `proj.bias`.
pub struct FiLM {
    /// Zero-initialised linear projection `cond_dim -> 2 * channels`.
    pub proj: Linear,
    channels: usize,
}

impl FiLM {
    /// Zero-initialised `FiLM` mapping `[B, cond_dim]` to `(scale, shift)` for `channels`.
    pub fn new(cond_dim: usize, channels: usize) -> Result<Self> {
        Ok(Self { proj: zero_cond_linear("FiLM", cond_dim, channels, 2)?, channels })
    }

    /// Wrap an existing `Linear(cond_dim, 2 * channels)` projection.
    pub fn from_linear(proj: Linear) -> Result<Self> {
        let channels = validate_cond_linear("FiLM", &proj, 2)?;
        Ok(Self { proj, channels })
    }

    /// Conditioning input dimension.
    pub fn cond_dim(&self) -> usize {
        self.proj.weight.dims()[1]
    }

    /// Number of modulated channels.
    pub fn channels(&self) -> usize {
        self.channels
    }

    /// Project `cond` (`[B, cond_dim]`) into `(scale, shift)`, each of shape `[B, channels]`.
    pub fn project(&self, cond: &Tensor) -> Result<(Tensor, Tensor)> {
        check_cond_2d("FiLM::project", cond, self.cond_dim())?;
        let p = self.proj.forward(cond)?;
        Ok((p.narrow(1, 0, self.channels)?, p.narrow(1, self.channels, self.channels)?))
    }

    fn modulate_with(
        &self,
        op: &str,
        x: &Tensor,
        b: usize,
        c: usize,
        shape: impl Into<Shape>,
        cond: &Tensor,
    ) -> Result<Tensor> {
        if c != self.channels {
            return Err(Error::Invalid(format!("{op}: input has {c} channels, expected {}", self.channels)));
        }
        let (scale, shift) = self.project(cond)?;
        if scale.dims()[0] != b {
            return Err(Error::Invalid(format!(
                "{op}: batch mismatch (input {b}, cond {})",
                scale.dims()[0]
            )));
        }
        apply_affine(x, &scale, &shift, shape.into())
    }

    /// Modulate a 4-D `NCHW` tensor `[B, C, H, W]` with `cond` (`[B, cond_dim]`):
    /// `normed_4d * (1 + scale.reshape([B, C, 1, 1])) + shift.reshape([B, C, 1, 1])`.
    pub fn modulate_4d(&self, normed_4d: &Tensor, cond: &Tensor) -> Result<Tensor> {
        let (b, c, _, _) = normed_4d.dims4().map_err(|_| {
            Error::Invalid(format!(
                "FiLM::modulate_4d: input must be [B, C, H, W], got {:?}",
                normed_4d.dims()
            ))
        })?;
        self.modulate_with("FiLM::modulate_4d", normed_4d, b, c, [b, c, 1, 1], cond)
    }

    /// Modulate a 3-D token tensor `[B, N, C]` with `cond` (`[B, cond_dim]`):
    /// `normed_3d * (1 + scale.reshape([B, 1, C])) + shift.reshape([B, 1, C])`.
    pub fn modulate_3d(&self, normed_3d: &Tensor, cond: &Tensor) -> Result<Tensor> {
        let (b, _, c) = normed_3d.dims3().map_err(|_| {
            Error::Invalid(format!("FiLM::modulate_3d: input must be [B, N, C], got {:?}", normed_3d.dims()))
        })?;
        self.modulate_with("FiLM::modulate_3d", normed_3d, b, c, [b, 1, c], cond)
    }
}

impl Module for FiLM {
    fn visit_children(&self, f: &mut dyn FnMut(&str, &dyn Module)) {
        f("proj", &self.proj);
    }
}

/// Six per-token modulation tensors returned by [`AdaLNZero::forward`], each of shape `[B, 1, D]`.
#[derive(Debug, Clone)]
pub struct AdaLNZeroMod {
    /// Additive shift before multi-head self-attention.
    pub shift_msa: Tensor,
    /// Scale offset (`1 + scale_msa`) before multi-head self-attention.
    pub scale_msa: Tensor,
    /// Residual gate applied to the attention branch output.
    pub gate_msa: Tensor,
    /// Additive shift before the feed-forward MLP.
    pub shift_mlp: Tensor,
    /// Scale offset (`1 + scale_mlp`) before the feed-forward MLP.
    pub scale_mlp: Tensor,
    /// Residual gate applied to the MLP branch output.
    pub gate_mlp: Tensor,
}

/// DiT-style Adaptive LayerNorm-Zero projection (`cond_dim -> 6 * dim`, zero-initialised).
///
/// At initialisation all six outputs are zero, so [`AdaLNZero::modulate`] is an exact identity and
/// [`AdaLNZero::gate`] zeroes both residual branches.
///
/// Tensor names: `proj.weight`, `proj.bias`.
pub struct AdaLNZero {
    /// Zero-initialised linear projection `cond_dim -> 6 * dim`.
    pub proj: Linear,
    dim: usize,
}

impl AdaLNZero {
    /// Zero-initialised `AdaLNZero` mapping `[B, cond_dim]` to six `[B, 1, dim]` modulation tensors.
    pub fn new(cond_dim: usize, dim: usize) -> Result<Self> {
        Ok(Self { proj: zero_cond_linear("AdaLNZero", cond_dim, dim, 6)?, dim })
    }

    /// Wrap an existing `Linear(cond_dim, 6 * dim)` projection.
    pub fn from_linear(proj: Linear) -> Result<Self> {
        let dim = validate_cond_linear("AdaLNZero", &proj, 6)?;
        Ok(Self { proj, dim })
    }

    /// Conditioning input dimension.
    pub fn cond_dim(&self) -> usize {
        self.proj.weight.dims()[1]
    }

    /// Token hidden dimension `D`.
    pub fn dim(&self) -> usize {
        self.dim
    }

    /// Project `cond` (`[B, cond_dim]`) into [`AdaLNZeroMod`] (six `[B, 1, D]` tensors).
    pub fn forward(&self, cond: &Tensor) -> Result<AdaLNZeroMod> {
        let b = check_cond_2d("AdaLNZero::forward", cond, self.cond_dim())?;
        let (d, p) = (self.dim, self.proj.forward(cond)?);
        let part = |idx: usize| -> Result<Tensor> { Ok(p.narrow(1, idx * d, d)?.reshape([b, 1, d])?) };
        Ok(AdaLNZeroMod {
            shift_msa: part(0)?,
            scale_msa: part(1)?,
            gate_msa: part(2)?,
            shift_mlp: part(3)?,
            scale_mlp: part(4)?,
            gate_mlp: part(5)?,
        })
    }

    /// Apply affine modulation `x * (1 + scale) + shift`, casting `scale`/`shift` to `x`'s dtype if needed.
    pub fn modulate(x: &Tensor, shift: &Tensor, scale: &Tensor) -> Result<Tensor> {
        let dt = x.dtype();
        Ok(x.mul(&match_dtype(scale, dt)?.add_scalar(1.0)?)?.add(&match_dtype(shift, dt)?)?)
    }

    /// Apply residual gating `residual * gate`, casting `gate` to `residual`'s dtype if needed.
    pub fn gate(residual: &Tensor, gate: &Tensor) -> Result<Tensor> {
        Ok(residual.mul(&match_dtype(gate, residual.dtype())?)?)
    }
}

impl Module for AdaLNZero {
    fn visit_children(&self, f: &mut dyn FnMut(&str, &dyn Module)) {
        f("proj", &self.proj);
    }
}
