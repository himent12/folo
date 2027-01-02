//! The ConvNeXt residual block ([`ConvNeXtBlock`]) and the LayerNorm + strided-conv pair ([`PatchConv`]).

use folo_core::{DType, Tensor};
use folo_nn::{Conv2d, Conv2dConfig, Error, Forward, LayerNorm, Linear, Module, Result, TensorKind};

use super::super::to_dtype_if_needed;
use super::super::token_ops::{TokenFusion, compute_dtype, gelu_mlp_residual, layer_norm_f32};
use super::{CONVNEXT_LAYERSCALE_INIT, CONVNEXT_NORM_EPS};
use crate::model::blocks::{Fuse, Init, impl_module_children};
use crate::model::init::LayerInit;

/// `t.transpose(1, 2)` as a dense tensor of `dt`.
///
/// The GPU casts a transposed view in one pass. This is one operation, so that its gradient is one pass as well.
pub(super) fn transpose_to(t: &Tensor, dt: DType) -> folo_core::Result<Tensor> {
    let from = t.dtype();
    if t.device().is_cpu() || from == dt {
        return to_dtype_if_needed(t.transpose(1, 2)?.contiguous()?, dt);
    }
    let swap = |t: &Tensor, dt| {
        let _g = folo_core::no_grad();
        t.transpose(1, 2)?.to_dtype(dt)
    };
    let out = swap(t, dt)?;
    Tensor::custom_op_only_saved("transpose_cast", &[t], &[], out, move |g| Ok(vec![Some(swap(g, from)?)]))
}

/// `[B, H·W, C]` tokens as a dense `[B, C, H, W]` map in `dt`.
pub(super) fn tokens_to_nchw(t: &Tensor, (h, w): (usize, usize), dt: DType) -> Result<Tensor> {
    let (b, _, c) = t.dims3()?;
    Ok(transpose_to(t, dt)?.reshape([b, c, h, w])?)
}

/// A `[B, C, H, W]` map as dense `[B, H·W, C]` tokens in `F32`.
pub(super) fn nchw_to_tokens(x: &Tensor) -> Result<Tensor> {
    let (b, c, h, w) = x.dims4()?;
    Ok(transpose_to(&x.reshape([b, c, h * w])?, DType::F32)?)
}

/// The LayerNorm over the channels of a `[B, C, H, W]` map, as `[B, H·W, C]` tokens in `dt`. The GPU does it in one
/// pass for F16 maps if `fuse` is set.
pub(super) fn norm_to_tokens(norm: &LayerNorm, x: &Tensor, dt: DType, fuse: bool) -> Result<Tensor> {
    if fuse && x.dtype() == DType::F16 {
        let (w, b, eps) = (norm.weight.as_ref(), norm.bias.as_ref(), norm.epsilon() as f32);
        if let Some(y) = folo_gpu::try_layer_norm_planes(x, w, b, eps, dt)? {
            return Ok(y);
        }
    }
    Ok(to_dtype_if_needed(layer_norm_f32(norm, &nchw_to_tokens(x)?)?, dt)?)
}

crate::pub_structs! {
    /// A strided convolution without overlap and its LayerNorm: the `4×4` stem (conv first) or a `2×2` downsampler
    /// (norm first).
    ///
    /// Child names: `conv`, `norm`.
    pub struct PatchConv {
        pub conv: Conv2d => "`Conv2d(c_in → c_out, k = s, bias)` without padding.",
        pub norm: LayerNorm => "`LayerNorm(eps = 1e-6)` over the channels of the stem output or of the downsampler input.",
    }
    /// `x + gamma ⊙ pwconv2(GELU(pwconv1(LN(dwconv(x)))))` on a channels-last `F32` token stream.
    ///
    /// The residual stream, the LayerNorm and the LayerScale stay in `F32`. Only the convolution and the two linear
    /// layers run in `F16` under autocast. GELU is the tanh approximation that every FOLO kernel uses.
    ///
    /// Tensor / child names: `gamma`, `dwconv`, `norm`, `pwconv1`, `pwconv2`.
    pub struct ConvNeXtBlock {
        pub dwconv: Conv2d => "Depthwise `Conv2d(dim → dim, 7×7, padding = 3, groups = dim, bias)`.",
        pub norm: LayerNorm => "Channels-last `LayerNorm(dim, eps = 1e-6)`.",
        pub pwconv1: Linear => "`Linear(dim → 4·dim)`, the `1×1` expansion.",
        pub pwconv2: Linear => "`Linear(4·dim → dim)`, the `1×1` projection.",
        pub gamma: Tensor => "1-D LayerScale `[dim]` (no weight decay).",
        pub dim: usize => "Channels of the block.",
    }
}

impl_module_children!(PatchConv => conv, norm);

impl PatchConv {
    pub(super) fn build(
        c_in: usize,
        c_out: usize,
        stride: usize,
        norm_dim: usize,
        i: &mut LayerInit,
    ) -> Result<Self> {
        let cfg = Conv2dConfig::new(c_in, c_out, stride).stride(stride).padding(0).bias(true);
        Ok(Self { conv: i.conv2d(cfg), norm: LayerNorm::new(norm_dim)?.eps(CONVNEXT_NORM_EPS)? })
    }
}

impl ConvNeXtBlock {
    crate::short_fns! {
        pub fn new(dim: usize, init: &mut Init) -> Result<Self> => Self::build(dim, &mut init.layers()) => "Build a block of `dim` channels with `gamma` set to [`CONVNEXT_LAYERSCALE_INIT`].";
        pub fn forward_tokens(&self, x: &Tensor, (h, w): (usize, usize), mlp_dt: DType) -> Result<Tensor> => self.forward_impl(x, (h, w), mlp_dt, false) => "Forward pass on `F32` tokens `[B, h·w, dim]`; `mlp_dt` is the dtype of the GELU.";
        pub(super) fn forward_tokens_checkpointed(&self, x: &Tensor, hw: (usize, usize), mlp_dt: DType) -> Result<Tensor> => { let blk = self.shallow_clone(); folo_nn::checkpoint_module(self, &[x], move |xs| blk.forward_impl(&xs[0], hw, mlp_dt, true)) } => "[`Self::forward_tokens`] that keeps only its input for backward and recomputes the rest.";
    }

    pub(super) fn build(dim: usize, i: &mut LayerInit) -> Result<Self> {
        if dim == 0 {
            return Err(Error::Invalid("ConvNeXtBlock: dim must be positive".into()));
        }
        Ok(Self {
            dwconv: i.conv2d(Conv2dConfig::new(dim, dim, 7).padding(3).groups(dim).bias(true)),
            norm: LayerNorm::new(dim)?.eps(CONVNEXT_NORM_EPS)?,
            pwconv1: i.linear(dim, 4 * dim),
            pwconv2: i.linear(4 * dim, dim),
            gamma: Tensor::full([dim], CONVNEXT_LAYERSCALE_INIT).requires_grad_(),
            dim,
        })
    }

    fn shallow_clone(&self) -> Self {
        let lin = |l: &Linear| Linear { weight: l.weight.clone(), bias: l.bias.clone() };
        let (n, dw) = (&self.norm, &self.dwconv);
        Self {
            dwconv: Conv2d::from_tensors(*dw.config(), dw.weight.clone(), dw.bias.clone())
                .expect("valid depthwise convolution"),
            norm: LayerNorm::from_tensors(n.dim(), n.weight.clone(), n.bias.clone(), n.epsilon())
                .expect("valid LayerNorm"),
            pwconv1: lin(&self.pwconv1),
            pwconv2: lin(&self.pwconv2),
            gamma: self.gamma.clone(),
            dim: self.dim,
        }
    }

    fn forward_impl(
        &self,
        x: &Tensor,
        (h, w): (usize, usize),
        mlp_dt: DType,
        in_checkpoint: bool,
    ) -> Result<Tensor> {
        if !matches!(x.dims3(), Ok((_, n, c)) if n > 0 && h.checked_mul(w) == Some(n) && c == self.dim) {
            return Err(Error::Invalid(format!(
                "ConvNeXtBlock: expected [B, {h}·{w}, {}], got {:?}",
                self.dim,
                x.dims()
            )));
        }
        let conv_dt = compute_dtype(x.device(), self.dwconv.weight.dtype());
        let mixed = self.dwconv.forward(&tokens_to_nchw(x, (h, w), conv_dt)?)?;
        let fuse = TokenFusion::of(x.device(), in_checkpoint);
        let linear_dt = compute_dtype(x.device(), self.pwconv1.weight.dtype());
        let y = norm_to_tokens(&self.norm, &mixed, linear_dt, fuse.norm_planes)?;
        drop(mixed);
        gelu_mlp_residual(x, &y, (&self.pwconv1, &self.pwconv2, &self.gamma), mlp_dt, fuse)
    }
}

impl Module for ConvNeXtBlock {
    fn visit_tensors(&self, f: &mut dyn FnMut(&str, &Tensor, TensorKind)) {
        f("gamma", &self.gamma, TensorKind::Parameter);
    }

    fn visit_children(&self, f: &mut dyn FnMut(&str, &dyn Module)) {
        f("dwconv", &self.dwconv);
        f("norm", &self.norm);
        f("pwconv1", &self.pwconv1);
        f("pwconv2", &self.pwconv2);
    }
}

impl Fuse for ConvNeXtBlock {
    fn fuse_(&mut self) -> Result<()> {
        Ok(())
    }
}
