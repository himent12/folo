//! The backbones of [`super::FoloV2Model`]: the default CNN [`BackboneV2`] and the [`V2Backbone`] choice between
//! it, [`VitStaBackbone`] and [`ConvNeXtBackbone`].

use folo_core::Tensor;
use folo_nn::{ConvBnAct, Module, ModuleList, Result, TensorKind};

use super::{
    AifiBlock, AreaAttentionBlock, ConvNeXtBackbone, FoloBlock, HyperContext, Stage2V2, StemV2,
    VitStaBackbone,
};
use crate::model::blocks::{Fuse, Sppf, impl_fuse, impl_module_children};

/// FOLO v2 backbone: `StemV2`, `stage2` (P2 tap), `FoloBlock` stages 3–5 (P3–P4 taps), `SPPF`, and
/// `HyperContext` (`HyperACE-Lite` at P5).
pub struct BackboneV2 {
    /// Layer 0: `SPD(2×2) + Conv1×1(12 → c0)` (or `Conv3×3 s=2` when `spd_stem == false`), P1/2.
    pub stem: StemV2,
    /// Layer 1: `Conv(c0 → c1, 3×3, s=2)`, P2/4.
    pub down2: ConvBnAct,
    /// Layer 2: `FoloBlock(c1 → c1, stage2_m, c_mid = c1 / 2)` on spec 3 (or legacy `RepList` on spec 2).
    pub stage2: Stage2V2,
    /// Layer 3: `Conv(c1 → c3, 3×3, s=2)`, P3/8.
    pub down3: ConvBnAct,
    /// Layer 4: `FoloBlock(c3 → c4, bb_m, c_mid = c3 / 2)` (P3 tap).
    pub stage3: FoloBlock,
    /// Layer 5: `Conv(c4 → c5, 3×3, s=2)`, P4/16.
    pub down4: ConvBnAct,
    /// Layer 6: `FoloBlock(c5 → c6, bb_m, c_mid = c6 / 2)` (P4 tap).
    pub stage4: FoloBlock,
    /// Optional P4 Area Self-Attention (`A2`) with `DWConv7×7` PE applied after `stage4` (`area_attn`).
    pub area_attn: Option<AreaAttentionBlock>,
    /// Layer 7: `Conv(c6 → c7, 3×3, s=2)`, P5/32.
    pub down5: ConvBnAct,
    /// Layer 8: `FoloBlock(c7 → c8, stage5_m, c_mid = c8 / 2)`.
    pub stage5: FoloBlock,
    /// Layer 9: `SPPF(c8 → c9, k=5)`.
    pub sppf: Sppf,
    /// Layer 10: `HyperContext(c9, M)` at P5, returning `(P5, g_scene)`.
    pub hyper: HyperContext,
    /// Optional P5 AIFI 2-D sinusoidal-PE transformer encoder layers (`aifi0..aifi{k-1}`, `aifi_layers`).
    pub aifi: ModuleList<AifiBlock>,
}

impl_module_children!(
    BackboneV2 => stem, down2, stage2, down3, stage3, down4, stage4,
        (opt "area_attn": area_attn), down5, stage5, sppf, hyper, (flat aifi)
);
impl_fuse!(BackboneV2 => stem, down2, stage2, down3, stage3, down4, stage4, area_attn, down5, stage5, sppf, hyper, aifi);

/// Backbone of [`super::FoloV2Model`]: the default CNN [`BackboneV2`], the opt-in [`VitStaBackbone`]
/// (`vit_backbone = Some(...)`) or the opt-in [`ConvNeXtBackbone`] (`convnext_backbone = Some(...)`).
pub enum V2Backbone {
    /// Default FOLO v2 CNN backbone (`StemV2`, `FoloBlock` stages 2–5, `SPPF`, `HyperContext`).
    Cnn(Box<BackboneV2>),
    /// Windowed+Global ViT + Spatial Tuning Adapter (STA) hybrid backbone.
    Vit(Box<VitStaBackbone>),
    /// Hierarchical ConvNeXt backbone with native strides 4, 8, 16 and 32.
    ConvNeXt(Box<ConvNeXtBackbone>),
}

impl V2Backbone {
    /// Borrow the CNN backbone if this model uses `BackboneV2`.
    pub fn as_cnn(&self) -> Option<&BackboneV2> {
        if let Self::Cnn(b) = self { Some(b) } else { None }
    }

    /// Mutably borrow the CNN backbone if this model uses `BackboneV2`.
    pub fn as_cnn_mut(&mut self) -> Option<&mut BackboneV2> {
        if let Self::Cnn(b) = self { Some(b) } else { None }
    }

    /// Borrow the CNN backbone (panics on a ViT-STA or ConvNeXt model).
    pub fn cnn(&self) -> &BackboneV2 {
        self.as_cnn().expect("expected CNN BackboneV2 (model uses vit_backbone or convnext_backbone)")
    }

    /// Mutably borrow the CNN backbone (panics on a ViT-STA or ConvNeXt model).
    pub fn cnn_mut(&mut self) -> &mut BackboneV2 {
        self.as_cnn_mut().expect("expected CNN BackboneV2 (model uses vit_backbone or convnext_backbone)")
    }

    /// Borrow the ViT + STA backbone if this model uses `vit_backbone`.
    pub fn as_vit(&self) -> Option<&VitStaBackbone> {
        if let Self::Vit(v) = self { Some(v) } else { None }
    }

    /// Mutably borrow the ViT + STA backbone if this model uses `vit_backbone`.
    pub fn as_vit_mut(&mut self) -> Option<&mut VitStaBackbone> {
        if let Self::Vit(v) = self { Some(v) } else { None }
    }

    /// Borrow the ConvNeXt backbone if this model uses `convnext_backbone`.
    pub fn as_convnext(&self) -> Option<&ConvNeXtBackbone> {
        if let Self::ConvNeXt(c) = self { Some(c) } else { None }
    }

    /// Mutably borrow the ConvNeXt backbone if this model uses `convnext_backbone`.
    pub fn as_convnext_mut(&mut self) -> Option<&mut ConvNeXtBackbone> {
        if let Self::ConvNeXt(c) = self { Some(c) } else { None }
    }

    /// Enable or disable per-block gradient checkpointing (no effect on the CNN backbone).
    pub fn set_grad_checkpoint(&mut self, on: bool) {
        match self {
            Self::Cnn(_) => {}
            Self::Vit(v) => v.set_grad_checkpoint(on),
            Self::ConvNeXt(c) => c.set_grad_checkpoint(on),
        }
    }

    /// Whether per-block gradient checkpointing is on (always `false` on the CNN backbone).
    pub fn grad_checkpoint(&self) -> bool {
        match self {
            Self::Cnn(_) => false,
            Self::Vit(v) => v.grad_checkpoint(),
            Self::ConvNeXt(c) => c.grad_checkpoint(),
        }
    }

    /// Representative first backbone weight tensor (used to query the model's active device and dtype).
    pub fn first_weight(&self) -> &Tensor {
        match self {
            Self::Cnn(b) => &b.stem.conv.conv.weight,
            Self::Vit(v) => &v.patch_embed.weight,
            Self::ConvNeXt(c) => &c.stem.conv.weight,
        }
    }

    fn as_module(&self) -> &dyn Module {
        match self {
            Self::Cnn(b) => b.as_ref(),
            Self::Vit(v) => v.as_ref(),
            Self::ConvNeXt(c) => c.as_ref(),
        }
    }
}

impl Module for V2Backbone {
    fn visit_tensors(&self, f: &mut dyn FnMut(&str, &Tensor, TensorKind)) {
        self.as_module().visit_tensors(f);
    }

    fn visit_children(&self, f: &mut dyn FnMut(&str, &dyn Module)) {
        self.as_module().visit_children(f);
    }
}

impl Fuse for V2Backbone {
    fn fuse_(&mut self) -> Result<()> {
        match self {
            Self::Cnn(b) => b.fuse_(),
            Self::Vit(v) => v.fuse_(),
            Self::ConvNeXt(c) => c.fuse_(),
        }
    }
}
