//! Shared GroupNorm + SiLU building blocks, dtype alignment, and activation-checkpoint helpers
//! for `folo-omni`.

use std::sync::Arc;

use folo_core::rng::Rng;
use folo_core::{DType, NormAct, Tensor, is_grad_enabled};
use folo_nn::{Conv2d, Conv2dConfig, Forward, GroupNorm, Module, RoPE2d, checkpoint_module};
use folo_world::{AdaGnResBlock, BottleneckAttnBlock};

#[cfg(test)]
use super::fused_gpu::adagn_res_block_infer;
use super::fused_gpu::{adagn_res_block_infer_owned, group_norm_film_act_infer, try_mha_2d_portable_fused};
use crate::error::{OmniError, Result, omni_to_nn_err};

/// Cast `t` to `target` dtype if it differs (zero-cost clone when matching).
#[inline]
pub(crate) fn match_dtype(t: &Tensor, target: DType) -> Result<Tensor> {
    if t.dtype() == target { Ok(t.clone()) } else { Ok(t.to_dtype(target)?) }
}

/// Cast owned `t` to `target` dtype if it differs, moving `t` directly when matching so any
/// temporary input tensor drops immediately on cast.
#[inline]
pub(crate) fn match_dtype_into(t: Tensor, target: DType) -> Result<Tensor> {
    if t.dtype() == target { Ok(t) } else { Ok(t.to_dtype(target)?) }
}

/// Choose the largest valid GroupNorm group count `g <= groups.min(channels)` dividing `channels`.
#[inline]
pub(crate) fn safe_groups(groups: usize, channels: usize) -> usize {
    let cap = groups.min(channels).max(1);
    (1..=cap).rev().find(|&g| channels.is_multiple_of(g)).unwrap_or(1)
}

/// Global spatial max pooling over `[H, W]`, promoting F16 training activations to F32 so large
/// tied-maximum regions never overflow the tie-count denominator in `max` backward under AMP.
pub(crate) fn spatial_max_safe(x: &Tensor, target_dt: DType) -> Result<Tensor> {
    let raw = if x.dtype() == DType::F16 && x.requires_grad() {
        x.to_dtype(DType::F32)?.max([2, 3], false)?
    } else {
        x.max([2, 3], false)?
    };
    match_dtype(&raw, target_dt)
}

/// Nearest-neighbor upsample `x` (`[B, C, H, W]`) to match target spatial dims `[th, tw]`.
///
/// Uses a direct `upsample_nearest2d(2)` in the standard 2× case (zero extra ops), clones when
/// `th == h && tw == w` (1×1 latent levels), or narrows after 2× upsampling for odd/tiny grids.
pub(crate) fn upsample_to(x: &Tensor, target_hw: [usize; 2]) -> Result<Tensor> {
    let (_, _, h, w) = x.dims4()?;
    let [th, tw] = target_hw;
    if th == 2 * h && tw == 2 * w {
        Ok(x.upsample_nearest2d(2)?)
    } else if th == h && tw == w {
        Ok(x.clone())
    } else if th > 0 && tw > 0 && th <= 2 * h && tw <= 2 * w {
        let up = x.upsample_nearest2d(2)?;
        Ok(up.narrow(2, 0, th)?.narrow(3, 0, tw)?)
    } else {
        Err(OmniError::Invalid(format!(
            "upsample_to: cannot upsample [{h}, {w}] to [{th}, {tw}] within factor 2"
        )))
    }
}

/// Fused `Conv2d(bias = false) -> GroupNorm -> SiLU` building block.
///
/// Zero BatchNorm state guarantees identical `B = 1` autoregressive rollout and training behavior,
/// and dispatches a single fused GPU `GroupNorm + SiLU` kernel.
pub struct ConvGnSilu {
    /// Bias-free spatial convolution.
    pub conv: Conv2d,
    /// Affine GroupNorm fused with SiLU in `forward`.
    pub norm: GroupNorm,
}

impl ConvGnSilu {
    /// Construct `Conv2d(in_ch -> out_ch, k, stride, padding, bias=false) -> GroupNorm(groups) -> SiLU`.
    pub fn new(
        in_ch: usize,
        out_ch: usize,
        kernel: usize,
        stride: usize,
        padding: usize,
        groups: usize,
        rng: &mut Rng,
    ) -> Result<Self> {
        let conv = Conv2d::try_new(
            Conv2dConfig::new(in_ch, out_ch, kernel).stride(stride).padding(padding).bias(false),
            rng,
        )?;
        let norm = GroupNorm::new(safe_groups(groups, out_ch), out_ch)?;
        Ok(Self { conv, norm })
    }

    /// Run `SiLU(GroupNorm(Conv2d(x)))`.
    pub fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let h = self.conv.forward(x)?;
        group_norm_film_act_infer(&self.norm, &h, None, None, NormAct::Silu)
    }
}

impl Module for ConvGnSilu {
    fn visit_children(&self, f: &mut dyn FnMut(&str, &dyn Module)) {
        f("conv", &self.conv);
        f("norm", &self.norm);
    }
}

/// Pre-activation GroupNorm + SiLU residual block:
/// `GroupNorm -> SiLU -> Conv3x3 -> GroupNorm -> SiLU -> Conv3x3 + skip`.
pub struct GnResBlock {
    /// First GroupNorm.
    pub norm1: GroupNorm,
    /// First 3×3 convolution (`in_ch -> out_ch`).
    pub conv1: Conv2d,
    /// Second GroupNorm.
    pub norm2: GroupNorm,
    /// Second 3×3 convolution (`out_ch -> out_ch`).
    pub conv2: Conv2d,
    /// Optional 1×1 skip projection when `in_ch != out_ch`.
    pub skip: Option<Conv2d>,
}

impl GnResBlock {
    /// Construct a [`GnResBlock`] bridging `in_ch -> out_ch`.
    pub fn new(in_ch: usize, out_ch: usize, groups: usize, rng: &mut Rng) -> Result<Self> {
        let norm1 = GroupNorm::new(safe_groups(groups, in_ch), in_ch)?;
        let conv1 = Conv2d::try_new(Conv2dConfig::new(in_ch, out_ch, 3).padding(1), rng)?;
        let norm2 = GroupNorm::new(safe_groups(groups, out_ch), out_ch)?;
        let conv2 = Conv2d::try_new(Conv2dConfig::new(out_ch, out_ch, 3).padding(1), rng)?;
        let skip = if in_ch != out_ch {
            Some(Conv2d::try_new(Conv2dConfig::new(in_ch, out_ch, 1).padding(0), rng)?)
        } else {
            None
        };
        Ok(Self { norm1, conv1, norm2, conv2, skip })
    }

    /// Run forward pass on `[B, in_ch, H, W]`.
    pub fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let mut h = group_norm_film_act_infer(&self.norm1, x, None, None, NormAct::Silu)?;
        h = self.conv1.forward(&h)?;
        h = group_norm_film_act_infer(&self.norm2, &h, None, None, NormAct::Silu)?;
        let res = match &self.skip {
            Some(proj) => match_dtype_into(proj.forward(x)?, h.dtype())?,
            None => match_dtype(x, h.dtype())?,
        };
        let p = self.conv2.config().params();
        Ok(h.conv2d_add(&self.conv2.weight, self.conv2.bias.as_ref(), &res, &p)?)
    }

    /// Run forward pass consuming `x` (`[B, in_ch, H, W]`), releasing `x` before `conv1` when a
    /// `skip` projection is present so the CPU/GPU buffer pool can reuse `x` immediately.
    pub(crate) fn forward_owned(&self, x: Tensor) -> Result<Tensor> {
        let (mut h, res) = match &self.skip {
            Some(proj) => {
                let res = proj.forward(&x)?;
                let h = group_norm_film_act_infer(&self.norm1, &x, None, None, NormAct::Silu)?;
                drop(x);
                (h, res)
            }
            None => {
                let h = group_norm_film_act_infer(&self.norm1, &x, None, None, NormAct::Silu)?;
                (h, x)
            }
        };
        h = self.conv1.forward(&h)?;
        h = group_norm_film_act_infer(&self.norm2, &h, None, None, NormAct::Silu)?;
        let res = match_dtype_into(res, h.dtype())?;
        let p = self.conv2.config().params();
        Ok(h.conv2d_add(&self.conv2.weight, self.conv2.bias.as_ref(), &res, &p)?)
    }
}

impl Module for GnResBlock {
    fn visit_children(&self, f: &mut dyn FnMut(&str, &dyn Module)) {
        f("norm1", &self.norm1);
        f("conv1", &self.conv1);
        f("norm2", &self.norm2);
        f("conv2", &self.conv2);
        if let Some(skip) = &self.skip {
            f("skip", skip);
        }
    }
}

/// Helper module pairing a [`BottleneckAttnBlock`] and its shared [`RoPE2d`] tables for
/// [`checkpoint_module`] version tracking.
struct AttnCheckpointPair {
    block: Arc<BottleneckAttnBlock>,
    rope: Arc<RoPE2d>,
}

impl Module for AttnCheckpointPair {
    fn visit_children(&self, f: &mut dyn FnMut(&str, &dyn Module)) {
        f("block", self.block.as_ref());
        f("rope", self.rope.as_ref());
    }
}

/// Run a [`GnResBlock`], optionally wrapping in [`checkpoint_module`] during training.
pub(crate) fn run_gn_res_block(block: &Arc<GnResBlock>, x: &Tensor, ckpt: bool) -> Result<Tensor> {
    if ckpt && is_grad_enabled() {
        let b = Arc::clone(block);
        Ok(checkpoint_module(block.as_ref(), &[x], move |xs| b.forward(&xs[0]).map_err(omni_to_nn_err))?)
    } else {
        block.forward(x)
    }
}

/// Run a [`GnResBlock`] consuming `x`, releasing `x` immediately after its last use.
pub(crate) fn run_gn_res_block_owned(block: &Arc<GnResBlock>, x: Tensor, ckpt: bool) -> Result<Tensor> {
    if ckpt && is_grad_enabled() {
        let b = Arc::clone(block);
        Ok(checkpoint_module(block.as_ref(), &[&x], move |xs| b.forward(&xs[0]).map_err(omni_to_nn_err))?)
    } else {
        block.forward_owned(x)
    }
}

/// Run a [`folo_world::AdaGnResBlock`], optionally wrapping in [`checkpoint_module`] during training.
#[cfg(test)]
pub(crate) fn run_adagn_res_block(
    block: &Arc<AdaGnResBlock>,
    x: &Tensor,
    cond: &Tensor,
    ckpt: bool,
) -> Result<Tensor> {
    if ckpt && is_grad_enabled() {
        let b = Arc::clone(block);
        Ok(checkpoint_module(block.as_ref(), &[x, cond], move |xs| {
            b.forward(&xs[0], &xs[1]).map_err(|e| omni_to_nn_err(OmniError::World(e)))
        })?)
    } else {
        adagn_res_block_infer(block.as_ref(), x, cond)
    }
}

/// Run a [`folo_world::AdaGnResBlock`] consuming `x`, releasing `x` immediately after its last use.
pub(crate) fn run_adagn_res_block_owned(
    block: &Arc<AdaGnResBlock>,
    x: Tensor,
    cond: &Tensor,
    ckpt: bool,
) -> Result<Tensor> {
    if ckpt && is_grad_enabled() {
        let b = Arc::clone(block);
        Ok(checkpoint_module(block.as_ref(), &[&x, cond], move |xs| {
            b.forward(&xs[0], &xs[1]).map_err(|e| omni_to_nn_err(OmniError::World(e)))
        })?)
    } else {
        adagn_res_block_infer_owned(block.as_ref(), x, cond)
    }
}

/// Run a [`folo_world::BottleneckAttnBlock`] with optional windowed 2-D RoPE attention
/// (`window == 0` uses global attention) and optional [`checkpoint_module`] during training.
pub(crate) fn run_attn_block_windowed(
    block: &Arc<BottleneckAttnBlock>,
    rope: &Arc<RoPE2d>,
    x: &Tensor,
    window: usize,
    shift: usize,
    ckpt: bool,
) -> Result<Tensor> {
    let eval = move |b: &BottleneckAttnBlock, r: &RoPE2d, inp: &Tensor| -> Result<Tensor> {
        let out = {
            let h = group_norm_film_act_infer(&b.norm, inp, None, None, NormAct::None)?;
            if window == 0 {
                if let Some(y) = try_mha_2d_portable_fused(&b.attn, &h, r)? {
                    y
                } else {
                    b.attn.forward_2d(&h, Some(r))?
                }
            } else {
                b.attn.forward_2d_windowed(&h, r, window, shift)?
            }
        };
        let x_cast = match_dtype(inp, out.dtype())?;
        Ok(x_cast.add(&out)?)
    };
    if ckpt && is_grad_enabled() {
        let pair = AttnCheckpointPair { block: Arc::clone(block), rope: Arc::clone(rope) };
        let b = Arc::clone(block);
        let r = Arc::clone(rope);
        Ok(checkpoint_module(&pair, &[x], move |xs| {
            eval(b.as_ref(), r.as_ref(), &xs[0]).map_err(omni_to_nn_err)
        })?)
    } else {
        eval(block.as_ref(), rope.as_ref(), x)
    }
}
