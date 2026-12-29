//! Linear, activations, pooling, upsampling, concatenation and identity.

use std::borrow::Borrow;

use folo_core::cpu::gemm::{Strided, gemm};
use folo_core::rng::Rng;
use folo_core::{DType, Tensor, UnaryOp, is_grad_enabled};

use crate::init;
use crate::module::{Forward, Module, TensorKind};
use crate::{Error, Result};

/// Fully connected layer `y = x · Wᵀ + b` over the last dimension. Tensor names: `weight`, `bias`.
pub struct Linear {
    /// `[out, in]`.
    pub weight: Tensor,
    /// `[out]`, if enabled.
    pub bias: Option<Tensor>,
}

impl Linear {
    /// Zero-initialised projection for residual and conditioning branches. Consumes no RNG draws.
    pub(super) fn zeros(input: usize, output: usize, bias: bool) -> Result<Self> {
        Self::from_tensors(
            Tensor::zeros([output, input]).requires_grad_(),
            bias.then(|| Tensor::zeros([output]).requires_grad_()),
        )
    }

    /// PyTorch's default init: weight then bias, `U(−b, b)` with `b = 1 / sqrt(in)`.
    pub fn new(in_features: usize, out_features: usize, bias: bool, rng: &mut Rng) -> Self {
        let b = init::default_conv_bound(in_features);
        Self {
            weight: init::uniform([out_features, in_features], b, rng).requires_grad_(),
            bias: bias.then(|| init::uniform([out_features], b, rng).requires_grad_()),
        }
    }

    /// A layer over existing tensors.
    pub fn from_tensors(weight: Tensor, bias: Option<Tensor>) -> Result<Self> {
        let (o, _) = weight.dims2().map_err(|_| {
            Error::Invalid(format!("Linear: weight must be [out, in], got {:?}", weight.dims()))
        })?;
        if let Some(b) = &bias
            && b.dims() != [o]
        {
            return Err(Error::Invalid(format!("Linear: bias {:?} does not match [{o}]", b.dims())));
        }
        Ok(Self { weight, bias })
    }
}

impl Module for Linear {
    fn visit_tensors(&self, f: &mut dyn FnMut(&str, &Tensor, TensorKind)) {
        f("weight", &self.weight, TensorKind::Parameter);
        if let Some(b) = &self.bias {
            f("bias", b, TensorKind::Parameter);
        }
    }
}

impl Forward for Linear {
    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let (o, i) = self.weight.dims2()?;
        let last = *x.dims().last().ok_or_else(|| Error::Invalid("Linear: scalar input".into()))?;
        invalid_if!(last != i, "Linear: input {:?} has {last} features, layer expects {i}", x.dims());
        let rows = x.numel() / i.max(1);
        let mut out_shape = x.dims().to_vec();
        *out_shape.last_mut().expect("rank >= 1") = o;
        if !is_grad_enabled()
            && rows > 0
            && i > 0
            && o > 0
            && [x, &self.weight].iter().all(|t| t.device().is_cpu() && t.dtype() == DType::F32)
            && !x.same_storage(&self.weight)
            && self.bias.as_ref().is_none_or(|b| {
                b.device().is_cpu()
                    && b.dtype() == DType::F32
                    && b.dims() == [o]
                    && !b.same_storage(x)
                    && !b.same_storage(&self.weight)
            })
        {
            let mut out = folo_core::cpu::take_buffer(rows * o);
            #[cfg(not(target_arch = "wasm32"))]
            let packed = rows <= 2 && folo_core::cpu::try_linear_rows(x, &self.weight, &mut out)?;
            #[cfg(target_arch = "wasm32")]
            let packed = false;
            if !packed {
                x.with_f32_slice(|xs| {
                    self.weight.with_f32_slice(|ws| {
                        gemm(
                            rows,
                            o,
                            i,
                            &Strided::lhs(xs, 0, i, 1),
                            &Strided::rhs(ws, 0, 1, i),
                            &mut out,
                            o,
                            false,
                            true,
                        );
                    })
                })??;
            }
            if let Some(b) = &self.bias {
                b.with_f32_slice(|bs| {
                    for row in out.chunks_exact_mut(o) {
                        for (dst, &bv) in row.iter_mut().zip(bs) {
                            *dst += bv;
                        }
                    }
                })?;
            }
            return Ok(Tensor::from_vec(out, out_shape)?);
        }
        let mut y = x.reshape([rows, i])?.matmul(&self.weight.t()?)?;
        if let Some(b) = &self.bias {
            if b.dtype() == DType::F32
                && y.dtype() == DType::F16
                && folo_core::autocast_dtype() == Some(DType::F16)
            {
                let cache_bias = !is_grad_enabled() || b.is_leaf();
                let out = {
                    let _g = folo_core::no_grad();
                    let b16 = if cache_bias { b.to_f16_cached()? } else { b.to_dtype(DType::F16)? };
                    y.add(&b16)?
                };
                let (y_req, b_req) = (y.requires_grad(), b.requires_grad());
                y = Tensor::custom_op("linear_bias_autocast", &[&y, b], out, move |g| {
                    let gy = y_req.then(|| g.clone());
                    let gb = b_req.then(|| g.reduce_sum_as([0], false, DType::F32)).transpose()?;
                    Ok(vec![gy, gb])
                })?;
            } else {
                y = y.add(b)?;
            }
        }
        Ok(y.reshape(out_shape)?)
    }
}

/// Elementwise activation (no tensors).
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Activation {
    /// `x`.
    Identity,
    /// `x · sigmoid(x)` (FOLO default).
    Silu,
    /// `max(x, 0)`.
    Relu,
    /// `x` if `x > 0`, else `slope · x`.
    LeakyRelu(f32),
    /// `1 / (1 + e^−x)`.
    Sigmoid,
    /// `tanh(x)`.
    Tanh,
    /// `x · relu6(x + 3) / 6`.
    Hardswish,
    /// Gaussian error linear unit (tanh approximation).
    Gelu,
}

impl Activation {
    /// The folo-core op this activation applies (`None` for identity), for fused kernels.
    pub fn unary_op(self) -> Option<UnaryOp> {
        Some(match self {
            Self::Identity => return None,
            Self::Silu => UnaryOp::Silu,
            Self::Relu => UnaryOp::Relu,
            Self::LeakyRelu(s) => UnaryOp::LeakyRelu(s),
            Self::Sigmoid => UnaryOp::Sigmoid,
            Self::Tanh => UnaryOp::Tanh,
            Self::Hardswish => UnaryOp::Hardswish,
            Self::Gelu => UnaryOp::Gelu,
        })
    }
}

impl Module for Activation {}

impl Forward for Activation {
    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        Ok(match *self {
            Self::Identity => x.clone(),
            Self::Silu => x.silu()?,
            Self::Relu => x.relu()?,
            Self::LeakyRelu(s) => x.leaky_relu(s)?,
            Self::Sigmoid => x.sigmoid()?,
            Self::Tanh => x.tanh()?,
            Self::Hardswish => x.hardswish()?,
            Self::Gelu => x.gelu()?,
        })
    }
}

/// Returns its input.
#[derive(Debug, Clone, Copy, Default)]
pub struct Identity;
impl Module for Identity {}
impl Forward for Identity {
    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        Ok(x.clone())
    }
}

/// Max pooling with a square window (padded positions are −∞, docs/MODEL.md §2.5).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MaxPool2d {
    /// Window size.
    pub kernel: usize,
    /// Stride.
    pub stride: usize,
    /// Padding on every side.
    pub padding: usize,
}

impl MaxPool2d {
    /// A `kernel × kernel` max pool.
    pub fn new(kernel: usize, stride: usize, padding: usize) -> Self {
        Self { kernel, stride, padding }
    }
}

impl Module for MaxPool2d {}
impl Forward for MaxPool2d {
    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        Ok(x.max_pool2d(self.kernel, self.stride, self.padding)?)
    }
}

/// Nearest-neighbour upsampling by an integer factor (docs/MODEL.md §2.8).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Upsample {
    /// Scale factor on both axes.
    pub scale: usize,
}

impl Upsample {
    /// Nearest upsampling by `scale`.
    pub fn nearest(scale: usize) -> Self {
        Self { scale }
    }
}

impl Module for Upsample {}
impl Forward for Upsample {
    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        Ok(x.upsample_nearest2d(self.scale)?)
    }
}

macro_rules! define_pixel_shuffle {
    ($(#[$doc:meta])* $name:ident, $(#[$fdoc:meta])* $field:ident, $(#[$ndoc:meta])* $op:ident) => {
        $(#[$doc])*
        #[derive(Debug, Clone, Copy, PartialEq, Eq)]
        pub struct $name {
            $(#[$fdoc])*
            pub $field: usize,
        }
        impl $name {
            $(#[$ndoc])*
            pub fn new($field: usize) -> Result<Self> {
                if $field == 0 {
                    return Err(Error::Invalid(concat!(stringify!($name), ": ", stringify!($field), " must be >= 1").into()));
                }
                Ok(Self { $field })
            }
        }
        impl Module for $name {}
        impl Forward for $name {
            fn forward(&self, x: &Tensor) -> Result<Tensor> {
                Ok(x.$op(self.$field)?)
            }
        }
    };
}

define_pixel_shuffle!(
    /// Rearranges `[N, C * r * r, H, W]` into `[N, C, H * r, W * r]` (no tensors).
    PixelShuffle,
    /// Spatial upscaling factor `r >= 1`.
    upscale_factor,
    /// PixelShuffle with spatial upscaling factor `upscale_factor >= 1`.
    pixel_shuffle
);

define_pixel_shuffle!(
    /// Rearranges `[N, C, H * r, W * r]` into `[N, C * r * r, H, W]` (no tensors).
    PixelUnshuffle,
    /// Spatial downscaling factor `r >= 1`.
    downscale_factor,
    /// PixelUnshuffle with spatial downscaling factor `downscale_factor >= 1`.
    pixel_unshuffle
);

/// Concatenation along `dim` (channels = 1 in FOLO). Multi-input, so not [`Forward`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Concat {
    /// Dimension to concatenate along.
    pub dim: usize,
}

impl Concat {
    /// Concatenate along channels (`dim = 1` of `NCHW`).
    pub fn channels() -> Self {
        Self { dim: 1 }
    }

    /// Concatenate `xs` in order.
    pub fn forward<T: Borrow<Tensor>>(&self, xs: &[T]) -> Result<Tensor> {
        Ok(Tensor::cat(xs, self.dim)?)
    }
}

impl Module for Concat {}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn linear_bias_scaled_grad_exact_f32_on_cpu() {
        let lin = Linear::from_tensors(
            Tensor::full([4, 4], 0.25f32).requires_grad_(),
            Some(Tensor::zeros([4]).requires_grad_()),
        )
        .unwrap();
        let x = Tensor::ones([16, 4]).requires_grad_();
        let g_up = Tensor::full([16, 4], 8192.0f32);
        for amp in [false, true] {
            let _a = amp.then(folo_core::autocast);
            let y = lin.forward(&x).unwrap();
            assert_eq!(y.dtype(), DType::F32);
            let grads = y.backward_with(&g_up).unwrap();
            let (gb, gw) = (grads.get(lin.bias.as_ref().unwrap()).unwrap(), grads.get(&lin.weight).unwrap());
            assert_eq!((gb.dtype(), gw.dtype()), (DType::F32, DType::F32));
            assert_eq!(gb.to_vec::<f32>().unwrap(), vec![131_072.0; 4]);
            assert_eq!(gw.to_vec::<f32>().unwrap(), vec![131_072.0; 16]);
        }
    }
}
