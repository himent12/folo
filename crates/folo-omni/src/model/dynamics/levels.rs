//! Structural UNet level containers ([`DownLevel`], [`UpStage`], [`UpLevel`]) and bottleneck
//! attention dispatch ([`MidAttnBlock`]) for [`super::OmniDynamicsCore`].

use std::sync::Arc;

use folo_core::Tensor;
use folo_core::rng::Rng;
use folo_nn::{Conv2d, Conv2dConfig, Module, RoPE2d};
use folo_world::{AdaGnResBlock, BottleneckAttnBlock};

use super::super::diff_attn_block::{DiffBottleneckAttnBlock, run_diff_attn_block_windowed};
use super::super::ops::run_attn_block_windowed;
use crate::error::Result;

pub(super) struct DownLevel {
    pub(super) blocks: Vec<Arc<AdaGnResBlock>>,
    pub(super) downsample: Option<Conv2d>,
}

folo_nn::impl_module_children!(DownLevel => (each deref "b": blocks), (opt "down": downsample));

pub(super) struct UpStage {
    pub(super) conv: Conv2d,
}

impl UpStage {
    pub(super) fn new(in_ch: usize, out_ch: usize, rng: &mut Rng) -> Result<Self> {
        Ok(Self { conv: Conv2d::try_new(Conv2dConfig::new(in_ch, out_ch, 3).padding(1), rng)? })
    }

    pub(super) fn forward(&self, x: &Tensor) -> Result<Tensor> {
        #[cfg(not(target_arch = "wasm32"))]
        if let Some(y) = super::super::upsample::coarse_projection(x, &self.conv)? {
            return Ok(y);
        }
        Ok(x.conv2d_up2x(&self.conv.weight, self.conv.bias.as_ref())?)
    }
}

folo_nn::impl_module_children!(UpStage => conv);

pub(super) struct UpLevel {
    pub(super) blocks: Vec<Arc<AdaGnResBlock>>,
    pub(super) upsample: Option<UpStage>,
}

folo_nn::impl_module_children!(UpLevel => (each deref "b": blocks), (opt "up": upsample));

/// Bottleneck 2-D attention block variant inside [`super::OmniDynamicsCore`]: standard
/// [`BottleneckAttnBlock`] (`diff_attn = false`) or differential [`DiffBottleneckAttnBlock`]
/// (`diff_attn = true`).
pub(super) enum MidAttnBlock {
    Standard(Arc<BottleneckAttnBlock>),
    Diff(Arc<DiffBottleneckAttnBlock>),
}

impl MidAttnBlock {
    pub(super) fn forward_windowed(
        &self,
        rope: &Arc<RoPE2d>,
        x: &Tensor,
        window: usize,
        shift: usize,
        ckpt: bool,
    ) -> Result<Tensor> {
        match self {
            Self::Standard(blk) => run_attn_block_windowed(blk, rope, x, window, shift, ckpt),
            Self::Diff(blk) => run_diff_attn_block_windowed(blk, rope, x, window, shift, ckpt),
        }
    }
}

impl Module for MidAttnBlock {
    fn visit_children(&self, f: &mut dyn FnMut(&str, &dyn Module)) {
        match self {
            Self::Standard(blk) => blk.visit_children(f),
            Self::Diff(blk) => blk.visit_children(f),
        }
    }
}
