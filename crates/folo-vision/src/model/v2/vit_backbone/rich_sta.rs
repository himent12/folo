//! Rich-STA: opt-in refinement of the [`super::VitStaBackbone`] detail stream (`sta_rich`).
//!
//! The plain detail stream has one strided convolution per level. Rich-STA adds a residual inverted block at
//! strides 4, 8 and 16 ([`RichStaBlock`]) and a gated, lossless path from the stride-4 to the stride-8 detail
//! ([`RichStaInject`]). Every residual starts at zero, so enabling it on trained weights does not change the model
//! until training moves the scales.

use folo_core::Tensor;
use folo_nn::{Activation, Conv2d, Conv2dConfig, ConvBnAct, Error, Forward, Module, Result, TensorKind};

use super::super::space_to_depth_2x2;
use super::super::token_ops::align_input_dtype;
use super::super::{to_dtype_if_needed, to_f32};
use crate::model::blocks::{Fuse, Init, impl_module_children};
use crate::model::init::LayerInit;

/// `x + gamma ⊙ delta` on NCHW maps, or `x + delta` once `gamma` is folded away. The scaling and the sum run in
/// `F32` and the result returns to the dtype of `x`.
fn scaled_residual(x: &Tensor, delta: Tensor, gamma: Option<&Tensor>) -> Result<Tensor> {
    let Some(gamma) = gamma else { return Ok(x.add(&delta)?) };
    Ok(folo_core::with_autocast(false, || -> folo_core::Result<Tensor> {
        let g = to_f32(gamma.clone())?.reshape([1, gamma.numel(), 1, 1])?;
        let y = to_f32(x.clone())?.add(&to_f32(delta)?.mul(&g)?)?;
        to_dtype_if_needed(y, x.dtype())
    })?)
}

/// Fold `gamma` into the output channels of the fused projection `proj`.
fn fold_gamma(proj: &mut ConvBnAct, gamma: &mut Option<Tensor>) -> Result<()> {
    proj.fuse_()?;
    let Some(g) = gamma.clone() else { return Ok(()) };
    let _g = folo_core::no_grad();
    let (conv, dt) = (&proj.conv, proj.conv.weight.dtype());
    let bias = conv.bias.as_ref().ok_or_else(|| Error::Invalid("Rich-STA: fused conv has no bias".into()))?;
    let g = to_f32(g)?;
    let w = to_f32(conv.weight.clone())?.mul(&g.reshape([g.numel(), 1, 1, 1])?)?;
    let b = to_f32(bias.clone())?.mul(&g)?;
    proj.conv = Conv2d::from_tensors(*conv.config(), w.to_dtype(dt)?, Some(b.to_dtype(dt)?))?;
    *gamma = None;
    Ok(())
}

/// Zero LayerScale of `c` channels, or `None` when a fused file already holds it inside its projection.
fn zero_gamma(c: usize, i: &LayerInit) -> Option<Tensor> {
    (!i.is_fused_load()).then(|| Tensor::zeros([c]).requires_grad_())
}

crate::pub_structs! {
    /// Residual inverted block: depthwise `5×5`, `1×1` to `2·c` with SiLU, `1×1` back to `c`, scaled by `gamma`.
    ///
    /// Tensor / child names: `gamma`, `dw`, `expand`, `project`. [`Fuse::fuse_`] folds the BatchNorms and `gamma`.
    pub struct RichStaBlock {
        pub dw: ConvBnAct => "Depthwise `Conv(c → c, 5×5, g = c)` without activation.",
        pub expand: ConvBnAct => "`Conv(c → 2·c, 1×1)` with SiLU.",
        pub project: ConvBnAct => "`Conv(2·c → c, 1×1)` without activation.",
        pub gamma: Option<Tensor> => "Zero-initialised 1-D LayerScale `[c]`; `None` once fused.",
    }
    /// Gated P2 → P3 injection: `x8 + gamma ⊙ sigmoid(gate(x8)) ⊙ proj(SPD(x4))`.
    ///
    /// `SPD` rearranges the stride-4 map to stride 8 without dropping a pixel. The gate reads the stride-8 map, so each
    /// position decides how much fine detail it takes.
    ///
    /// Tensor / child names: `gamma`, `proj`, `gate`.
    pub struct RichStaInject {
        pub proj: ConvBnAct => "`Conv(4·c4 → c8, 1×1)` on the space-to-depth map, without activation.",
        pub gate: Conv2d => "`Conv2d(c8 → c8, 1×1, bias)` before the sigmoid.",
        pub gamma: Option<Tensor> => "Zero-initialised 1-D LayerScale `[c8]`; `None` once fused.",
    }
    /// The Rich-STA modules of a [`super::VitStaBackbone`]. Child names: `s4`, `inject`, `s8`, `s16`.
    pub struct RichSta {
        pub s4: RichStaBlock => "Refinement of the stride-4 detail.",
        pub inject: RichStaInject => "Injection of the refined stride-4 detail into stride 8.",
        pub s8: RichStaBlock => "Refinement of the stride-8 detail, after the injection.",
        pub s16: RichStaBlock => "Refinement of the stride-16 detail.",
    }
}

impl RichStaBlock {
    crate::short_fns!(pub fn new(c: usize, init: &mut Init) -> Self => Self::build(c, &mut init.layers()) => "Build a block of `c` channels.";);

    pub(super) fn build(c: usize, i: &mut LayerInit) -> Self {
        Self {
            dw: i.conv_with(c, c, 5, 1, c, Activation::Identity),
            expand: i.conv(c, 2 * c, 1, 1),
            project: i.conv_with(2 * c, c, 1, 1, 1, Activation::Identity),
            gamma: zero_gamma(c, i),
        }
    }
}

impl Forward for RichStaBlock {
    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let delta = self.project.forward(&self.expand.forward(&self.dw.forward(x)?)?)?;
        scaled_residual(x, delta, self.gamma.as_ref())
    }
}

impl Module for RichStaBlock {
    fn visit_tensors(&self, f: &mut dyn FnMut(&str, &Tensor, TensorKind)) {
        self.gamma.iter().for_each(|g| f("gamma", g, TensorKind::Parameter));
    }

    fn visit_children(&self, f: &mut dyn FnMut(&str, &dyn Module)) {
        f("dw", &self.dw);
        f("expand", &self.expand);
        f("project", &self.project);
    }
}

impl Fuse for RichStaBlock {
    fn fuse_(&mut self) -> Result<()> {
        self.dw.fuse_()?;
        self.expand.fuse_()?;
        fold_gamma(&mut self.project, &mut self.gamma)
    }
}

impl RichStaInject {
    /// Build an injection from `c4` stride-4 channels into `c8` stride-8 channels.
    pub fn new(c4: usize, c8: usize, init: &mut Init) -> Self {
        Self::build(c4, c8, &mut init.layers())
    }

    pub(super) fn build(c4: usize, c8: usize, i: &mut LayerInit) -> Self {
        Self {
            proj: i.conv_with(4 * c4, c8, 1, 1, 1, Activation::Identity),
            gate: i.conv2d(Conv2dConfig::new(c8, c8, 1).padding(0).bias(true)),
            gamma: zero_gamma(c8, i),
        }
    }

    /// Add the gated detail of `x4` (`[B, c4, 2H, 2W]`) to `x8` (`[B, c8, H, W]`).
    pub fn forward(&self, x4: &Tensor, x8: &Tensor) -> Result<Tensor> {
        let detail = self.proj.forward(&space_to_depth_2x2(x4)?)?;
        let gate = self.gate.forward(&align_input_dtype(x8, self.gate.weight.dtype())?)?.sigmoid()?;
        scaled_residual(x8, detail.mul(&gate)?, self.gamma.as_ref())
    }
}

impl Module for RichStaInject {
    fn visit_tensors(&self, f: &mut dyn FnMut(&str, &Tensor, TensorKind)) {
        self.gamma.iter().for_each(|g| f("gamma", g, TensorKind::Parameter));
    }

    fn visit_children(&self, f: &mut dyn FnMut(&str, &dyn Module)) {
        f("proj", &self.proj);
        f("gate", &self.gate);
    }
}

impl Fuse for RichStaInject {
    fn fuse_(&mut self) -> Result<()> {
        fold_gamma(&mut self.proj, &mut self.gamma)
    }
}

impl_module_children!(RichSta => s4, inject, s8, s16);
crate::model::blocks::impl_fuse!(RichSta => s4, inject, s8, s16);

impl RichSta {
    pub(super) fn build([c4, c8, c16]: [usize; 3], i: &mut LayerInit) -> Self {
        Self {
            s4: RichStaBlock::build(c4, i),
            inject: RichStaInject::build(c4, c8, i),
            s8: RichStaBlock::build(c8, i),
            s16: RichStaBlock::build(c16, i),
        }
    }
}

#[cfg(test)]
mod tests;
