//! Group, layer, and RMS normalisation modules ([`GroupNorm`], [`LayerNorm`], [`RmsNorm`]).

use folo_core::{DType, NormAct, Tensor};

use crate::module::{Forward, Module, TensorKind};
use crate::{Error, Result};

/// Default epsilon for [`GroupNorm`] (`1e-5`).
pub const GROUP_NORM_EPS: f64 = 1e-5;
/// Default epsilon for [`LayerNorm`] (`1e-5`).
pub const LAYER_NORM_EPS: f64 = 1e-5;
/// Default epsilon for [`RmsNorm`] (`1e-6`).
pub const RMS_NORM_EPS: f64 = 1e-6;

fn validate_eps(op: &str, eps: f64) -> Result<()> {
    if !eps.is_finite() || eps < 0.0 || !(eps as f32).is_finite() {
        return Err(Error::Invalid(format!("{op}: eps must be finite and >= 0, got {eps}")));
    }
    Ok(())
}

fn validate_param_1d(op: &str, name: &str, t: &Tensor, len: usize) -> Result<()> {
    if !t.dtype().is_float() {
        return Err(Error::Invalid(format!("{op}: {name} must be floating-point, got {}", t.dtype())));
    }
    if t.dims() != [len] {
        return Err(Error::Invalid(format!("{op}: {name} shape {:?} does not match [{len}]", t.dims())));
    }
    Ok(())
}

/// Group normalisation over `NCHW` tensors (`[N, C, H, W]`).
///
/// Tensor names (when affine): `weight`, `bias`.
pub struct GroupNorm {
    /// Per-channel scale γ (`[C]`), initialised to 1 when affine.
    pub weight: Option<Tensor>,
    /// Per-channel shift β (`[C]`), initialised to 0 when affine.
    pub bias: Option<Tensor>,
    num_groups: usize,
    num_channels: usize,
    eps: f64,
}

impl GroupNorm {
    /// `GroupNorm(num_groups, num_channels)` with `eps = 1e-5` and `affine = true`.
    pub fn new(num_groups: usize, num_channels: usize) -> Result<Self> {
        if num_groups == 0 {
            return Err(Error::Invalid("GroupNorm: num_groups must be > 0".into()));
        }
        if num_channels == 0 {
            return Err(Error::Invalid("GroupNorm: num_channels must be > 0".into()));
        }
        if !num_channels.is_multiple_of(num_groups) {
            return Err(Error::Invalid(format!(
                "GroupNorm: num_channels ({num_channels}) must be divisible by num_groups ({num_groups})"
            )));
        }
        Ok(Self {
            weight: Some(Tensor::ones([num_channels]).requires_grad_()),
            bias: Some(Tensor::zeros([num_channels]).requires_grad_()),
            num_groups,
            num_channels,
            eps: GROUP_NORM_EPS,
        })
    }

    /// Set the numerical stability epsilon (`eps >= 0` and finite).
    pub fn eps(mut self, eps: f64) -> Result<Self> {
        validate_eps("GroupNorm", eps)?;
        self.eps = eps;
        Ok(self)
    }

    /// Enable or disable learnable per-channel `weight` and `bias`.
    pub fn affine(mut self, on: bool) -> Self {
        if on {
            if self.weight.is_none() {
                self.weight = Some(Tensor::ones([self.num_channels]).requires_grad_());
            }
            if self.bias.is_none() {
                self.bias = Some(Tensor::zeros([self.num_channels]).requires_grad_());
            }
        } else {
            self.weight = None;
            self.bias = None;
        }
        self
    }

    /// Construct from existing optional `[num_channels]` affine tensors.
    pub fn from_tensors(
        num_groups: usize,
        num_channels: usize,
        weight: Option<Tensor>,
        bias: Option<Tensor>,
        eps: f64,
    ) -> Result<Self> {
        if num_groups == 0 {
            return Err(Error::Invalid("GroupNorm: num_groups must be > 0".into()));
        }
        if num_channels == 0 {
            return Err(Error::Invalid("GroupNorm: num_channels must be > 0".into()));
        }
        if !num_channels.is_multiple_of(num_groups) {
            return Err(Error::Invalid(format!(
                "GroupNorm: num_channels ({num_channels}) must be divisible by num_groups ({num_groups})"
            )));
        }
        validate_eps("GroupNorm", eps)?;
        if let Some(w) = &weight {
            validate_param_1d("GroupNorm", "weight", w, num_channels)?;
        }
        if let Some(b) = &bias {
            validate_param_1d("GroupNorm", "bias", b, num_channels)?;
        }
        Ok(Self { weight, bias, num_groups, num_channels, eps })
    }

    /// Number of channel groups.
    pub fn num_groups(&self) -> usize {
        self.num_groups
    }

    /// Expected channel count `C`.
    pub fn num_channels(&self) -> usize {
        self.num_channels
    }

    /// Configured epsilon.
    pub fn epsilon(&self) -> f64 {
        self.eps
    }

    /// True if learnable affine parameters are present.
    pub fn is_affine(&self) -> bool {
        self.weight.is_some() || self.bias.is_some()
    }

    /// Run GroupNorm followed by fused activation (`None`, `Gelu`, or `Silu`).
    pub fn forward_act(&self, x: &Tensor, act: NormAct) -> Result<Tensor> {
        self.forward_film_act(x, None, None, act)
    }

    /// Run GroupNorm followed by fused FiLM modulation `(1 + scale) * y + shift` and activation
    /// (`None`, `Gelu`, or `Silu`) in a single GPU dispatch.
    pub fn forward_film_act(
        &self,
        x: &Tensor,
        film_scale: Option<&Tensor>,
        film_shift: Option<&Tensor>,
        act: NormAct,
    ) -> Result<Tensor> {
        let (_, c, _, _) = x
            .dims4()
            .map_err(|_| Error::Invalid(format!("GroupNorm: expected NCHW input, got {:?}", x.dims())))?;
        if c != self.num_channels {
            return Err(Error::Invalid(format!(
                "GroupNorm: input has {c} channels, expected {}",
                self.num_channels
            )));
        }
        let align_film = |p: Option<&Tensor>| -> Result<Option<Tensor>> {
            let Some(t) = p else { return Ok(None) };
            if x.dtype() == DType::F32 && t.dtype() == DType::F16 {
                Ok(Some(t.to_dtype(DType::F32)?))
            } else {
                Ok(Some(t.clone()))
            }
        };
        let fs = align_film(film_scale)?;
        let fb = align_film(film_shift)?;
        Ok(x.group_norm_film_act(
            self.num_groups,
            self.weight.as_ref(),
            self.bias.as_ref(),
            fs.as_ref(),
            fb.as_ref(),
            self.eps as f32,
            act,
        )?)
    }
}

impl Module for GroupNorm {
    fn visit_tensors(&self, f: &mut dyn FnMut(&str, &Tensor, TensorKind)) {
        if let Some(w) = &self.weight {
            f("weight", w, TensorKind::Parameter);
        }
        if let Some(b) = &self.bias {
            f("bias", b, TensorKind::Parameter);
        }
    }
}

impl Forward for GroupNorm {
    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let (_, c, _, _) = x
            .dims4()
            .map_err(|_| Error::Invalid(format!("GroupNorm: expected NCHW input, got {:?}", x.dims())))?;
        if c != self.num_channels {
            return Err(Error::Invalid(format!(
                "GroupNorm: input has {c} channels, expected {}",
                self.num_channels
            )));
        }
        Ok(x.group_norm(self.num_groups, self.weight.as_ref(), self.bias.as_ref(), self.eps as f32)?)
    }
}

/// Layer normalisation over the last dimension `[..., dim]`.
///
/// Tensor names (when affine): `weight`, `bias`.
pub struct LayerNorm {
    /// Scale γ (`[dim]`), initialised to 1 when affine.
    pub weight: Option<Tensor>,
    /// Shift β (`[dim]`), initialised to 0 when affine.
    pub bias: Option<Tensor>,
    dim: usize,
    eps: f64,
}

impl LayerNorm {
    /// `LayerNorm(dim)` with `eps = 1e-5` and `affine = true`.
    pub fn new(dim: usize) -> Result<Self> {
        if dim == 0 {
            return Err(Error::Invalid("LayerNorm: dim must be > 0".into()));
        }
        Ok(Self {
            weight: Some(Tensor::ones([dim]).requires_grad_()),
            bias: Some(Tensor::zeros([dim]).requires_grad_()),
            dim,
            eps: LAYER_NORM_EPS,
        })
    }

    /// Set the numerical stability epsilon (`eps >= 0` and finite).
    pub fn eps(mut self, eps: f64) -> Result<Self> {
        validate_eps("LayerNorm", eps)?;
        self.eps = eps;
        Ok(self)
    }

    /// Enable or disable learnable `weight` and `bias`.
    pub fn affine(mut self, on: bool) -> Self {
        if on {
            if self.weight.is_none() {
                self.weight = Some(Tensor::ones([self.dim]).requires_grad_());
            }
            if self.bias.is_none() {
                self.bias = Some(Tensor::zeros([self.dim]).requires_grad_());
            }
        } else {
            self.weight = None;
            self.bias = None;
        }
        self
    }

    /// Construct from existing optional `[dim]` affine tensors.
    pub fn from_tensors(dim: usize, weight: Option<Tensor>, bias: Option<Tensor>, eps: f64) -> Result<Self> {
        if dim == 0 {
            return Err(Error::Invalid("LayerNorm: dim must be > 0".into()));
        }
        validate_eps("LayerNorm", eps)?;
        if let Some(w) = &weight {
            validate_param_1d("LayerNorm", "weight", w, dim)?;
        }
        if let Some(b) = &bias {
            validate_param_1d("LayerNorm", "bias", b, dim)?;
        }
        Ok(Self { weight, bias, dim, eps })
    }

    /// Normalised feature dimension.
    pub fn dim(&self) -> usize {
        self.dim
    }

    /// Configured epsilon.
    pub fn epsilon(&self) -> f64 {
        self.eps
    }

    /// True if learnable affine parameters are present.
    pub fn is_affine(&self) -> bool {
        self.weight.is_some() || self.bias.is_some()
    }

    /// Run LayerNorm followed by fused per-batch AdaLN modulation `(1 + scale) * y + shift` over
    /// `[B, ..., dim]` in a single GPU dispatch.
    pub fn forward_adaln(
        &self,
        x: &Tensor,
        scale: Option<&Tensor>,
        shift: Option<&Tensor>,
    ) -> Result<Tensor> {
        if x.rank() < 2 {
            return Err(Error::Invalid(format!(
                "LayerNorm::forward_adaln: expected rank >= 2 input, got {:?}",
                x.dims()
            )));
        }
        let last = *x.dims().last().expect("rank >= 2");
        if last != self.dim {
            return Err(Error::Invalid(format!(
                "LayerNorm::forward_adaln: input {:?} has last dim {last}, expected {}",
                x.dims(),
                self.dim
            )));
        }
        let align_mod = |p: Option<&Tensor>| -> Result<Option<Tensor>> {
            let Some(t) = p else { return Ok(None) };
            if x.dtype() == DType::F32 && t.dtype() == DType::F16 {
                Ok(Some(t.to_dtype(DType::F32)?))
            } else {
                Ok(Some(t.clone()))
            }
        };
        let sc = align_mod(scale)?;
        let sh = align_mod(shift)?;
        Ok(x.layer_norm_adaln(
            self.weight.as_ref(),
            self.bias.as_ref(),
            sc.as_ref(),
            sh.as_ref(),
            self.eps as f32,
        )?)
    }
}

impl Module for LayerNorm {
    fn visit_tensors(&self, f: &mut dyn FnMut(&str, &Tensor, TensorKind)) {
        if let Some(w) = &self.weight {
            f("weight", w, TensorKind::Parameter);
        }
        if let Some(b) = &self.bias {
            f("bias", b, TensorKind::Parameter);
        }
    }
}

impl Forward for LayerNorm {
    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let last = *x.dims().last().ok_or_else(|| Error::Invalid("LayerNorm: scalar input".into()))?;
        if last != self.dim {
            return Err(Error::Invalid(format!(
                "LayerNorm: input {:?} has last dim {last}, expected {}",
                x.dims(),
                self.dim
            )));
        }
        Ok(x.layer_norm(self.weight.as_ref(), self.bias.as_ref(), self.eps as f32)?)
    }
}

/// Root-mean-square normalisation over the last dimension `[..., dim]`.
///
/// Tensor name (when affine): `weight`.
pub struct RmsNorm {
    /// Scale γ (`[dim]`), initialised to 1 when affine.
    pub weight: Option<Tensor>,
    dim: usize,
    eps: f64,
}

impl RmsNorm {
    /// `RmsNorm(dim)` with `eps = 1e-6` and `affine = true`.
    pub fn new(dim: usize) -> Result<Self> {
        if dim == 0 {
            return Err(Error::Invalid("RmsNorm: dim must be > 0".into()));
        }
        Ok(Self { weight: Some(Tensor::ones([dim]).requires_grad_()), dim, eps: RMS_NORM_EPS })
    }

    /// Set the numerical stability epsilon (`eps >= 0` and finite).
    pub fn eps(mut self, eps: f64) -> Result<Self> {
        validate_eps("RmsNorm", eps)?;
        self.eps = eps;
        Ok(self)
    }

    /// Enable or disable the learnable `weight` parameter.
    pub fn affine(mut self, on: bool) -> Self {
        if on {
            if self.weight.is_none() {
                self.weight = Some(Tensor::ones([self.dim]).requires_grad_());
            }
        } else {
            self.weight = None;
        }
        self
    }

    /// Construct from an existing optional `[dim]` scale tensor.
    pub fn from_tensors(dim: usize, weight: Option<Tensor>, eps: f64) -> Result<Self> {
        if dim == 0 {
            return Err(Error::Invalid("RmsNorm: dim must be > 0".into()));
        }
        validate_eps("RmsNorm", eps)?;
        if let Some(w) = &weight {
            validate_param_1d("RmsNorm", "weight", w, dim)?;
        }
        Ok(Self { weight, dim, eps })
    }

    /// Normalised feature dimension.
    pub fn dim(&self) -> usize {
        self.dim
    }

    /// Configured epsilon.
    pub fn epsilon(&self) -> f64 {
        self.eps
    }

    /// True if a learnable scale parameter is present.
    pub fn is_affine(&self) -> bool {
        self.weight.is_some()
    }
}

impl Module for RmsNorm {
    fn visit_tensors(&self, f: &mut dyn FnMut(&str, &Tensor, TensorKind)) {
        if let Some(w) = &self.weight {
            f("weight", w, TensorKind::Parameter);
        }
    }
}

impl Forward for RmsNorm {
    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let last = *x.dims().last().ok_or_else(|| Error::Invalid("RmsNorm: scalar input".into()))?;
        if last != self.dim {
            return Err(Error::Invalid(format!(
                "RmsNorm: input {:?} has last dim {last}, expected {}",
                x.dims(),
                self.dim
            )));
        }
        Ok(x.rms_norm(self.weight.as_ref(), self.eps as f32)?)
    }
}
