//! Conditioning layers for diffusion, flow-matching, and world-model blocks ([`FiLM`], [`AdaLNZero`]).

use folo_core::{DType, Tensor};

use crate::layers::simple::Linear;
use crate::module::{Forward, Module};
use crate::{Error, Result};

fn match_dtype(t: &Tensor, target: DType) -> Result<Tensor> {
    if t.dtype() == target { Ok(t.clone()) } else { Ok(t.to_dtype(target)?) }
}

fn zero_linear(in_features: usize, out_features: usize) -> Result<Linear> {
    Linear::from_tensors(
        Tensor::zeros([out_features, in_features]).requires_grad_(),
        Some(Tensor::zeros([out_features]).requires_grad_()),
    )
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
        if cond_dim == 0 || channels == 0 {
            return Err(Error::Invalid(format!(
                "FiLM: cond_dim ({cond_dim}) and channels ({channels}) must be > 0"
            )));
        }
        let out_features =
            channels.checked_mul(2).ok_or_else(|| Error::Invalid("FiLM: 2 * channels overflow".into()))?;
        Ok(Self { proj: zero_linear(cond_dim, out_features)?, channels })
    }

    /// Wrap an existing `Linear(cond_dim, 2 * channels)` projection.
    pub fn from_linear(proj: Linear) -> Result<Self> {
        let (out_f, in_f) = proj.weight.dims2()?;
        if in_f == 0 || out_f == 0 || !out_f.is_multiple_of(2) {
            return Err(Error::Invalid(format!(
                "FiLM: proj weight {:?} must have positive dims and even out_features",
                proj.weight.dims()
            )));
        }
        Ok(Self { proj, channels: out_f / 2 })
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
        let (_, cd) = cond.dims2().map_err(|_| {
            Error::Invalid(format!("FiLM::project: cond must be [B, cond_dim], got {:?}", cond.dims()))
        })?;
        if cd != self.cond_dim() {
            return Err(Error::Invalid(format!(
                "FiLM::project: cond has dim {cd}, expected {}",
                self.cond_dim()
            )));
        }
        let projected = self.proj.forward(cond)?;
        let scale = projected.narrow(1, 0, self.channels)?;
        let shift = projected.narrow(1, self.channels, self.channels)?;
        Ok((scale, shift))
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
        if c != self.channels {
            return Err(Error::Invalid(format!(
                "FiLM::modulate_4d: input has {c} channels, expected {}",
                self.channels
            )));
        }
        let (scale, shift) = self.project(cond)?;
        if scale.dims()[0] != b {
            return Err(Error::Invalid(format!(
                "FiLM::modulate_4d: batch mismatch (input {b}, cond {})",
                scale.dims()[0]
            )));
        }
        let dt = normed_4d.dtype();
        let scale = match_dtype(&scale, dt)?.reshape([b, c, 1, 1])?.add_scalar(1.0)?;
        let shift = match_dtype(&shift, dt)?.reshape([b, c, 1, 1])?;
        Ok(normed_4d.mul(&scale)?.add(&shift)?)
    }

    /// Modulate a 3-D token tensor `[B, N, C]` with `cond` (`[B, cond_dim]`):
    /// `normed_3d * (1 + scale.reshape([B, 1, C])) + shift.reshape([B, 1, C])`.
    pub fn modulate_3d(&self, normed_3d: &Tensor, cond: &Tensor) -> Result<Tensor> {
        let (b, _, c) = normed_3d.dims3().map_err(|_| {
            Error::Invalid(format!("FiLM::modulate_3d: input must be [B, N, C], got {:?}", normed_3d.dims()))
        })?;
        if c != self.channels {
            return Err(Error::Invalid(format!(
                "FiLM::modulate_3d: input has {c} channels, expected {}",
                self.channels
            )));
        }
        let (scale, shift) = self.project(cond)?;
        if scale.dims()[0] != b {
            return Err(Error::Invalid(format!(
                "FiLM::modulate_3d: batch mismatch (input {b}, cond {})",
                scale.dims()[0]
            )));
        }
        let dt = normed_3d.dtype();
        let scale = match_dtype(&scale, dt)?.reshape([b, 1, c])?.add_scalar(1.0)?;
        let shift = match_dtype(&shift, dt)?.reshape([b, 1, c])?;
        Ok(normed_3d.mul(&scale)?.add(&shift)?)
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
        if cond_dim == 0 || dim == 0 {
            return Err(Error::Invalid(format!(
                "AdaLNZero: cond_dim ({cond_dim}) and dim ({dim}) must be > 0"
            )));
        }
        let out_features =
            dim.checked_mul(6).ok_or_else(|| Error::Invalid("AdaLNZero: 6 * dim overflow".into()))?;
        Ok(Self { proj: zero_linear(cond_dim, out_features)?, dim })
    }

    /// Wrap an existing `Linear(cond_dim, 6 * dim)` projection.
    pub fn from_linear(proj: Linear) -> Result<Self> {
        let (out_f, in_f) = proj.weight.dims2()?;
        if in_f == 0 || out_f == 0 || !out_f.is_multiple_of(6) {
            return Err(Error::Invalid(format!(
                "AdaLNZero: proj weight {:?} must have positive dims and out_features divisible by 6",
                proj.weight.dims()
            )));
        }
        Ok(Self { proj, dim: out_f / 6 })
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
        let (b, cd) = cond.dims2().map_err(|_| {
            Error::Invalid(format!("AdaLNZero::forward: cond must be [B, cond_dim], got {:?}", cond.dims()))
        })?;
        if cd != self.cond_dim() {
            return Err(Error::Invalid(format!(
                "AdaLNZero::forward: cond has dim {cd}, expected {}",
                self.cond_dim()
            )));
        }
        let d = self.dim;
        let p = self.proj.forward(cond)?;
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
        let scale = match_dtype(scale, dt)?.add_scalar(1.0)?;
        let shift = match_dtype(shift, dt)?;
        Ok(x.mul(&scale)?.add(&shift)?)
    }

    /// Apply residual gating `residual * gate`, casting `gate` to `residual`'s dtype if needed.
    pub fn gate(residual: &Tensor, gate: &Tensor) -> Result<Tensor> {
        let gate = match_dtype(gate, residual.dtype())?;
        Ok(residual.mul(&gate)?)
    }
}

impl Module for AdaLNZero {
    fn visit_children(&self, f: &mut dyn FnMut(&str, &dyn Module)) {
        f("proj", &self.proj);
    }
}
