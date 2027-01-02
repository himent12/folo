//! Hierarchical ConvNeXt backbone (`ConvNeXtBackbone`) for FOLO v2 (`folo2-*` with
//! `convnext_backbone = Some("convnext_t" | "convnext_s" | "convnext_b")`).
//!
//! The four stages run at the native strides 4, 8, 16 and 32, so P2 and P3 come from pretrained features and not
//! from an upsampled stride-16 token grid. A `1×1` lateral per stage maps them to the widths of [`super::NeckV2`].
//! The layout and the parameter shapes match the published ConvNeXt checkpoints; `scripts/convert_backbone.py`
//! turns one into a `.folo` file for `--weights`.

use folo_core::{DType, Tensor};
use folo_nn::{ConvBnAct, Error, Forward, LayerNorm, Module, ModuleList, Result, TensorKind};

mod block;
mod spec;

pub use block::{ConvNeXtBlock, PatchConv};
use block::{nchw_to_tokens, norm_to_tokens, tokens_to_nchw};
pub use spec::ConvNeXtSpec;

use super::active_attn_dtype;
use super::token_ops::{align_input_dtype, compute_dtype, layer_norm_f32, scene_vector};
use crate::model::blocks::{Fuse, Init};
use crate::model::init::LayerInit;

/// LayerNorm epsilon of the published ConvNeXt checkpoints (`1e-6`).
pub const CONVNEXT_NORM_EPS: f64 = 1e-6;

/// Initial value of the LayerScale vectors (`gamma`) when built from scratch.
pub const CONVNEXT_LAYERSCALE_INIT: f32 = 1e-6;

const STAGE_NAMES: [&str; 4] = ["cnx_stage0", "cnx_stage1", "cnx_stage2", "cnx_stage3"];
const DOWN_NAMES: [&str; 3] = ["cnx_down1", "cnx_down2", "cnx_down3"];
const LATERAL_NAMES: [&str; 4] = ["cnx_p2", "cnx_p3", "cnx_p4", "cnx_p5"];

crate::pub_structs! {
    /// Hierarchical ConvNeXt backbone with one `1×1` lateral per pyramid level.
    ///
    /// The stage outputs pass through the LayerNorm that the pretrained network already applies to them (the one of the
    /// next downsampler, or the final norm) before they reach the laterals.
    ///
    /// Child names under `backbone.`: `cnx_stem`, `cnx_down1..3`, `cnx_stage0..3.block{j}`, `cnx_norm`, `cnx_p2..5`.
    pub struct ConvNeXtBackbone {
        pub spec: ConvNeXtSpec => "Active widths and depths.",
        pub stem: PatchConv => "`Conv(in_channels → dims[0], 4×4, s = 4)` followed by LayerNorm.",
        pub downs: [PatchConv; 3] => "LayerNorm followed by `Conv(dims[k] → dims[k + 1], 2×2, s = 2)`.",
        pub stages: [ModuleList<ConvNeXtBlock>; 4] => "The blocks of the four stages.",
        pub norm: LayerNorm => "Final `LayerNorm(dims[3], eps = 1e-6)` on the stride-32 features.",
        pub laterals: [ConvBnAct; 4] => "`Conv(dims[k] → out_channels[k], 1×1)` for P2, P3, P4 and P5.",
        pub out_channels: [usize; 4] => "Output pyramid channels `[c_p2, c_p3, c_p4, c_p5]`.",
        grad_checkpoint: bool,
    }
}

impl ConvNeXtBackbone {
    crate::short_fns!(
        pub fn new(spec: ConvNeXtSpec, in_channels: usize, out_channels: [usize; 4], init: &mut Init,) -> Result<Self> => Self::build(spec, in_channels, out_channels, &mut init.layers()) => "Build a backbone from `spec` for `in_channels` image channels and the pyramid widths\n`[c_p2, c_p3, c_p4, c_p5]`.";
    );

    pub(super) fn build(
        spec: ConvNeXtSpec,
        in_channels: usize,
        out_channels: [usize; 4],
        i: &mut LayerInit,
    ) -> Result<Self> {
        spec.validate()?;
        if in_channels == 0 || out_channels.contains(&0) || !out_channels[3].is_multiple_of(2) {
            return Err(Error::Invalid(format!(
                "ConvNeXtBackbone: invalid in_channels={in_channels}, out_channels={out_channels:?} (c_p5 must be even)"
            )));
        }
        let d = spec.dims;
        let stem = PatchConv::build(in_channels, d[0], 4, d[0], i)?;
        let mut down = |k: usize| PatchConv::build(d[k], d[k + 1], 2, d[k], i);
        let downs = [down(0)?, down(1)?, down(2)?];
        let mut stage = |k: usize| -> Result<_> {
            let blocks = (0..spec.depths[k]).map(|_| ConvNeXtBlock::build(d[k], i)).collect::<Result<_>>()?;
            Ok(ModuleList::with_prefix("block", blocks))
        };
        let stages = [stage(0)?, stage(1)?, stage(2)?, stage(3)?];
        Ok(Self {
            spec,
            stem,
            downs,
            stages,
            norm: LayerNorm::new(d[3])?.eps(CONVNEXT_NORM_EPS)?,
            laterals: std::array::from_fn(|k| i.conv(d[k], out_channels[k], 1, 1)),
            out_channels,
            grad_checkpoint: false,
        })
    }

    crate::short_fns!(
        pub fn set_grad_checkpoint(&mut self, on: bool) => { self.grad_checkpoint = on; } => "Enable or disable per-block activation (gradient) checkpointing during training.";
        pub fn grad_checkpoint(&self) -> bool => self.grad_checkpoint => "Whether per-block gradient checkpointing is enabled for training forwards.";
    );

    /// Forward pass returning `(P2, P3, P4, P5, g_scene)` like [`super::BackboneV2`].
    pub fn forward_pyramid(&self, x: &Tensor) -> Result<(Tensor, Tensor, Tensor, Tensor, Tensor)> {
        let (_, c_in, h, w) = x
            .dims4()
            .map_err(|_| Error::Invalid(format!("ConvNeXtBackbone: expected NCHW, got {:?}", x.dims())))?;
        let expect_in = self.stem.conv.config().in_channels;
        if c_in != expect_in {
            return Err(Error::Invalid(format!(
                "ConvNeXtBackbone: expected {expect_in} input channels, got {c_in}"
            )));
        }
        if h == 0 || w == 0 || !h.is_multiple_of(32) || !w.is_multiple_of(32) {
            return Err(Error::Invalid(format!(
                "ConvNeXtBackbone: spatial dims ({h}, {w}) must be positive multiples of 32"
            )));
        }
        let mlp_dt = active_attn_dtype(x.device(), x.dtype());
        let conv_dt = compute_dtype(x.device(), self.stem.conv.weight.dtype());
        let ckpt = self.grad_checkpoint && folo_core::is_grad_enabled();

        let patches = self.stem.conv.forward(&align_input_dtype(x, self.stem.conv.weight.dtype())?)?;
        let mut t = norm_to_tokens(&self.stem.norm, &patches, DType::F32, true)?;
        drop(patches);
        let mut hw = (h / 4, w / 4);
        let mut pyramid = Vec::with_capacity(4);
        for (k, stage) in self.stages.iter().enumerate() {
            for blk in stage.items() {
                t = if ckpt {
                    blk.forward_tokens_checkpointed(&t, hw, mlp_dt)?
                } else {
                    blk.forward_tokens(&t, hw, mlp_dt)?
                };
            }
            let down = self.downs.get(k);
            let map =
                tokens_to_nchw(&layer_norm_f32(down.map_or(&self.norm, |d| &d.norm), &t)?, hw, conv_dt)?;
            pyramid.push(self.laterals[k].forward(&map)?);
            if let Some(d) = down {
                t = nchw_to_tokens(&d.conv.forward(&map)?)?;
                hw = (hw.0 / 2, hw.1 / 2);
            }
        }
        let [p2, p3, p4, p5] = <[Tensor; 4]>::try_from(pyramid).expect("one map per stage");
        let g_scene = scene_vector(&p5)?;
        Ok((p2, p3, p4, p5, g_scene))
    }
}

impl Module for ConvNeXtBackbone {
    fn visit_tensors(&self, _: &mut dyn FnMut(&str, &Tensor, TensorKind)) {}

    crate::short_fns!(
        fn visit_children(&self, f: &mut dyn FnMut(&str, &dyn Module)) => { f("cnx_stem", &self.stem); DOWN_NAMES.iter().zip(&self.downs).for_each(|(n, m)| f(n, m)); STAGE_NAMES.iter().zip(&self.stages).for_each(|(n, m)| f(n, m)); f("cnx_norm", &self.norm); LATERAL_NAMES.iter().zip(&self.laterals).for_each(|(n, m)| f(n, m)); };
    );
}

impl Fuse for ConvNeXtBackbone {
    fn fuse_(&mut self) -> Result<()> {
        self.laterals.iter_mut().try_for_each(ConvBnAct::fuse_)
    }
}

#[cfg(test)]
mod tests;
