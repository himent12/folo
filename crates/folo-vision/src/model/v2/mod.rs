//! Clean-sheet **FOLO v2** detector family (`folo2-n/s/m/l/x`).
//!
//! Co-designed for FOLO's custom Rust/WGSL/AVX-VNNI kernels while keeping 100% standard CPU+GPU autograd
//! and ONNX opset-17 compatibility:
//! - [`config`]: [`FoloV2Config`] and `ceil16`-aligned [`ScalingV2`] (shared `c_box=32, c_cls=64` on `n/s`).
//! - [`blocks`]: [`StemV2`], [`WsQARepConv3x3`], [`FoloBlock`], [`space_to_depth_2x2`], [`HyperContext`],
//!   and relocated [`FullPadGate`].
//! - [`head`]: [`LazyAlignHead`] with DW-free dense `cls`, aligned `box.out = 64`, separate opt-in
//!   `iou_out`, and `PeakSuppress` `o2o` spatial competition.

pub mod aifi;
pub mod area_attn;
pub mod blocks;
pub mod config;
pub mod fdr;
pub mod head;
mod io;
pub mod iou;
mod lazy;
mod lazy_gpu;
pub mod mhc;
mod output;
pub mod sparse_refine;
mod stage2;
pub mod vit_backbone;

use std::sync::Arc;
use std::sync::atomic::AtomicBool;

use folo_core::rng::Rng;
use folo_core::{DType, Device, Tensor};
use folo_nn::{ConvBnAct, Error, Forward, Mode, Module, ModuleList, Result};

use crate::decode::Anchors;
use crate::model::blocks::{C2Psa, Init, Sppf, impl_fuse, impl_module_children};
use crate::model::init::LayerInit;
use crate::model::{
    HeadMode, clone_active_int8, copy_named_tensors, finalize_eval_clone, impl_detector_common, quant,
    validate_set_int8,
};

pub use aifi::{AifiBlock, build_2d_sincos_pe_vec, default_aifi_heads};
pub use area_attn::{AreaAttentionBlock, DEFAULT_AREA_ATTN_AREAS, default_area_heads, effective_areas};
pub use blocks::{
    FoloBlock, FullPadGate, HyperContext, QARepBranches, StemV2, WsQARepConv3x3, space_to_depth_2x2,
};
pub use config::{FoloV2Config, MAL_CLS_BIAS_PRIOR, ScalingV2};
pub use fdr::{FdrStepFilm, LoopedFdrHead, fdr_edge_sample, fdr_summary};
pub use head::{
    BoxBranchV2, ClsBranchV2, CrossKdFeatures, HeadLevelV2, LazyAlignHead, O2oClsLevel, PeakSuppress,
};
pub(crate) use iou::fuse_one_cls_iou;
pub use iou::{DEFAULT_IOU_FUSION_ALPHA, blend_rank_iou_score, fuse_cls_iou_scores, iou_quality_loss};
pub use mhc::{BirkhoffNeckMix, SINKHORN_STEPS, sinkhorn_knopp_3x3};
pub use output::HeadOutputV2;
pub use sparse_refine::{
    CDN_ATTN_MASK_VALUE, CdnConfig, DEFAULT_CDN_BOX_NOISE_SCALE, DEFAULT_CDN_CLS_NOISE_PROB,
    DEFAULT_SPARSE_CDN_GROUPS, SPARSE_CDN_MAX_GROUPS, SPARSE_CDN_MAX_QUERIES, SPARSE_REFINE_MAX_K,
    SPARSE_REFINE_MAX_LAYERS, SPARSE_REFINE_MIN_K, SparseCdnInput, SparseQueryRefiner, SparseRefineLayer,
    SparseRefineOutput, SparseTrainContext, SparseTrainOutputs, SparseTrainingPassV2, default_sparse_dim,
    default_sparse_heads, sparse_cdn_seed,
};
pub use stage2::Stage2V2;
pub use vit_backbone::{
    V2Backbone, VIT_LAYERSCALE_INIT, VIT_NORM_EPS, VitBackboneSpec, VitBlock, VitStaBackbone,
    build_bilinear_matrix_1d, build_window_attn_mask, resolve_window_grid,
};

pub(super) fn to_dtype_if_needed(t: Tensor, dt: DType) -> folo_core::Result<Tensor> {
    if t.dtype() == dt { Ok(t) } else { t.to_dtype(dt) }
}

pub(super) fn to_f32(t: Tensor) -> folo_core::Result<Tensor> {
    to_dtype_if_needed(t, DType::F32)
}

pub(super) fn cast_if_no_autocast(t: &Tensor, target: DType) -> folo_core::Result<Tensor> {
    if t.dtype() != target && folo_core::autocast_dtype().is_none() {
        t.to_dtype(target)
    } else {
        Ok(t.clone())
    }
}

/// GPU helper for `Linear`: when `inp` is on a GPU, `bias` is present, `inp`'s trailing dimension
/// equals `in_features`, and either dtypes match or `F16` autocast is active, computes
/// `inp @ weight^T` without the bias add and returns `(delta, Some(bias))` so the caller can fuse
/// `bias` into a subsequent `norm_res_fwd` / `norm_res_train_fwd` or `gated_res_add` dispatch.
pub(super) fn linear_no_bias_gpu<'a>(
    layer: &'a folo_nn::Linear,
    inp: &Tensor,
) -> Result<(Tensor, Option<&'a Tensor>)> {
    let active_ac = folo_core::autocast_dtype().is_some() && folo_core::backend::computes_f16(inp.device());
    if inp.device().is_gpu()
        && (inp.dtype() == layer.weight.dtype() || active_ac)
        && let Some(bias) = layer.bias.as_ref()
        && inp.rank() >= 2
    {
        let (o, i) = layer.weight.dims2()?;
        if inp.dims().last() == Some(&i) {
            let rows = inp.numel() / i.max(1);
            let mut out_shape = inp.dims().to_vec();
            *out_shape.last_mut().expect("rank >= 2") = o;
            let y = inp.reshape([rows, i])?.matmul(&layer.weight.t()?)?.reshape(out_shape)?;
            return Ok((y, Some(bias)));
        }
    }
    Ok((layer.forward(inp)?, None))
}

/// Choose a compatible number of attention heads for the channel count.
pub(super) fn default_heads(channels: usize, target_hd: usize, min_heads: usize) -> usize {
    let desired = (channels / target_hd).max(min_heads).min(channels.max(1));
    if let Some(h) =
        (1..=desired).rev().find(|&h| channels.is_multiple_of(h) && (channels / h).is_multiple_of(16))
    {
        return h;
    }
    (1..=desired).rev().find(|&h| channels.is_multiple_of(h)).unwrap_or(1)
}

/// Validate an NCHW input and the channel count expected by the block.
pub(super) fn validate_nchw_channels(
    name: &str,
    x: &Tensor,
    expected: usize,
) -> Result<(usize, usize, usize, usize)> {
    let (b, c, h, w) =
        x.dims4().map_err(|_| Error::Invalid(format!("{name}: expected NCHW, got {:?}", x.dims())))?;
    if c != expected {
        return Err(Error::Invalid(format!("{name}: expected {expected} channels, got {c}")));
    }
    Ok((b, c, h, w))
}

/// Check whether a convolution is an ungrouped pointwise projection with matching channels.
pub(super) fn is_plain_1x1(c: &folo_nn::Conv2d, want_in: Option<usize>, want_out: usize) -> bool {
    let g = c.config();
    want_in.is_none_or(|i| g.in_channels == i)
        && g.out_channels == want_out
        && g.kernel == 1
        && g.stride == 1
        && g.padding == 0
        && g.dilation == 1
        && g.groups == 1
}

/// Active compute dtype for `AreaAttentionBlock` and `AifiBlock`: uses autocast or `out_dtype` on
/// `F16`-capable backends, and falls back to `F32` on backends where `computes_f16(dev)` is false.
pub(super) fn active_attn_dtype(dev: Device, out_dtype: DType) -> DType {
    if folo_core::backend::computes_f16(dev) {
        folo_core::autocast_dtype().unwrap_or(out_dtype)
    } else {
        DType::F32
    }
}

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
    /// Layer 6: `FoloBlock(c5 → c6, bb_m, c_mid = c6 / 2)` (P4 tap), with nested `C3k` blocks for `deep_stages`.
    pub stage4: FoloBlock,
    /// Optional P4 Area Self-Attention (`A2`) with `DWConv7×7` PE applied after `stage4` (`area_attn`).
    pub area_attn: Option<AreaAttentionBlock>,
    /// Layer 7: `Conv(c6 → c7, 3×3, s=2)`, P5/32.
    pub down5: ConvBnAct,
    /// Layer 8: `FoloBlock(c7 → c8, stage5_m, c_mid = c8 / 2)`, with nested `C3k` blocks for `deep_stages`.
    pub stage5: FoloBlock,
    /// Layer 9: `SPPF(c8 → c9, k=5)`.
    pub sppf: Sppf,
    /// Layer 10: `HyperContext(c9, M)` at P5, returning `(P5, g_scene)` (`None` with `psa_p5`).
    pub hyper: Option<HyperContext>,
    /// Layer 10 with `psa_p5`: V1's `C2PSA(c9, n=1)`, whose attended half gives `g_scene`.
    pub psa: Option<C2Psa>,
    /// Optional P5 AIFI 2-D sinusoidal-PE transformer encoder layers (`aifi0..aifi{k-1}`, `aifi_layers`).
    pub aifi: ModuleList<AifiBlock>,
}

impl_module_children!(
    BackboneV2 => stem, down2, stage2, down3, stage3, down4, stage4,
        (opt "area_attn": area_attn), down5, stage5, sppf, (opt "hyper": hyper), (opt "psa": psa), (flat aifi)
);
impl_fuse!(BackboneV2 => stem, down2, stage2, down3, stage3, down4, stage4, area_attn, down5, stage5, sppf, hyper, psa, aifi);

impl BackboneV2 {
    /// The global stage at P5 (`hyper` or `psa`) on `SPPF`'s output: `(P5 [B, C5, H, W], g_scene [B, C5 / 2])`.
    pub fn context(&self, x: &Tensor) -> Result<(Tensor, Tensor)> {
        match (&self.hyper, &self.psa) {
            (Some(h), None) => h.forward_with_scene(x),
            (None, Some(p)) => p.forward_with_scene(x),
            _ => Err(Error::Invalid("BackboneV2 needs exactly one of `hyper` and `psa`".into())),
        }
    }
}

/// FOLO v2 SPD-PAN neck with lossless `SPD-P2→P3` cross-scale injection and relocated `FullPAD-Lite`
/// FiLM gates applied strictly to `f32` head inputs (`P3_head`, `P4_head`) AFTER `down3`/`down4` taps.
pub struct NeckV2 {
    /// Top-down P4 fusion: `FoloBlock(cat[up(P5), P4] → c13)`.
    pub td4: FoloBlock,
    /// Lossless `SPD(2×2)(P2)` channel projection `Conv(4·c1 → c_p2, 1×1)`.
    pub p2_proj: ConvBnAct,
    /// P3 output fusion: `FoloBlock(cat[up(td4), P3, p2_spd] → c16)` (3 zero-copy parts, 8,400 anchors kept).
    pub out3: FoloBlock,
    /// Bottom-up stride-2 `Conv(c16 → c16, 3×3, s=2)` reading un-modulated `out3` (contiguous int8!).
    pub down3: ConvBnAct,
    /// P4 output fusion: `FoloBlock(cat[down3, td4] → c19)`.
    pub out4: FoloBlock,
    /// Bottom-up stride-2 `Conv(c19 → c19, 3×3, s=2)` reading un-modulated `out4` (contiguous int8!).
    pub down4: ConvBnAct,
    /// P5 output fusion: `FoloBlock(cat[down4, P5] → c22)`.
    pub out5: FoloBlock,
    /// Relocated `FullPAD-Lite` FiLM gate applied to `P3` head input only (after `down3` tap!).
    pub pad_p3: Option<FullPadGate>,
    /// Relocated `FullPAD-Lite` FiLM gate applied to `P4` head input only (after `down4` tap!).
    pub pad_p4: Option<FullPadGate>,
    /// Opt-in Birkhoff doubly-stochastic multi-scale context mixer over `{P3_head, P4_head, P5_head}`.
    pub mhc_mix: Option<BirkhoffNeckMix>,
}

impl_module_children!(NeckV2 => td4, p2_proj, out3, down3, out4, down4, out5, (opt "pad_p3": pad_p3), (opt "pad_p4": pad_p4), (opt "mhc_mix": mhc_mix));
impl_fuse!(NeckV2 => td4, p2_proj, out3, down3, out4, down4, out5);

/// Combined training-mode forward outputs returned by [`FoloV2Model::forward_training_taps`].
pub struct TrainingTapsV2 {
    /// Main head outputs (`o2m`, optional `o2o`, optional `iou_raw`, optional FDR `aux_box_raw`).
    pub output: HeadOutputV2,
    /// Neck feature pyramid `[P3_head, P4_head, P5_head]` entering the main head.
    pub neck_pyramid: [Tensor; 3],
    /// Backbone feature taps `[P3, P4, P5]` (`stage3`, `stage4`/`area_attn`, `stage5`/`sppf`/`hyper`/`aifi`).
    pub backbone_taps: [Tensor; 3],
    /// Optional intermediate `LazyAlignHead` features for CrossKD.
    pub cross_features: Option<CrossKdFeatures>,
}

/// A FOLO v2 detector (`folo2-<scale>`).
pub struct FoloV2Model {
    config: FoloV2Config,
    classes: Vec<String>,
    imgsz: u32,
    coco_fit: AtomicBool,
    tables: std::sync::RwLock<crate::readout::EmbeddedTables>,
    mode: Mode,
    fused: bool,
    head_mode: HeadMode,
    /// Recorded GPU forward plans (dense eval forwards and candidate-first site passes; off until
    /// [`FoloV2Model::set_forward_plans`] enables them).
    plans: folo_gpu::ForwardPlans,
    /// The int8 plan of the backbone and neck on the CPU ([`FoloV2Model::set_int8`]; off until set).
    int8: Option<Arc<quant::Int8Plan>>,
    /// Backbone (`backbone.*`): default CNN [`BackboneV2`] or opt-in [`VitStaBackbone`].
    pub backbone: V2Backbone,
    /// SPD-PAN neck + relocated head-input FiLM gates (`neck.*`).
    pub neck: NeckV2,
    /// Decoupled `LazyAlignHead` (`head.*`).
    pub head: LazyAlignHead,
}

impl FoloV2Model {
    /// Build a FOLO v2 model from `config` using seed `0`.
    pub fn new(config: FoloV2Config) -> Result<Self> {
        Self::with_rng(config, &mut Rng::seed(0))
    }

    /// Build a FOLO v2 model from `config`, drawing initial weights deterministically from `rng`.
    pub fn with_rng(config: FoloV2Config, rng: &mut Rng) -> Result<Self> {
        let init = Init { rng, bn_eps: config.bn_eps, bn_momentum: config.bn_momentum };
        Self::build(config, &mut LayerInit::Seeded(init))
    }

    pub(super) fn build(config: FoloV2Config, i: &mut LayerInit) -> Result<Self> {
        config.validate()?;
        let s = ScalingV2::of(&config);

        let (c0, c1, c3, c4) = (s.ch(64), s.ch(128), s.ch(256), s.ch(512));
        let (c5, c6, c7, c8) = (s.ch(512), s.ch(512), s.ch(1024), s.ch(1024));
        let c9 = c8;
        let (c13, c16, c19, c22) = (s.ch(512), s.ch(256), s.ch(512), s.ch(1024));
        let c_p2 = c1;
        let c_g = c9 / 2;
        let mut backbone = if let Some(vit_name) = &config.vit_backbone {
            let spec = VitBackboneSpec::from_name(vit_name)
                .ok_or_else(|| Error::Invalid(format!("FoloV2Model: unknown vit_backbone `{vit_name}`")))?;
            V2Backbone::Vit(Box::new(VitStaBackbone::build(spec, config.in_channels, [c1, c4, c6, c9], i)?))
        } else {
            let stage = |c1, c2, m, i: &mut LayerInit| match config.deep_stages {
                0 => FoloBlock::build(c1, c2, m, c2 / 2, i),
                n => FoloBlock::build_deep(c1, c2, n, c2 / 2, i),
            };
            let stage2 = if config.is_legacy_spec() {
                Stage2V2::RepList(ModuleList::with_prefix(
                    "rep",
                    (0..s.stage2_m).map(|_| WsQARepConv3x3::build(c1, c1, i)).collect(),
                ))
            } else {
                Stage2V2::Folo(Box::new(FoloBlock::build(c1, c1, s.stage2_m, c1 / 2, i)))
            };
            V2Backbone::Cnn(Box::new(BackboneV2 {
                stem: StemV2::build(config.in_channels, c0, config.spd_stem, i),
                down2: i.conv(c0, c1, 3, 2),
                stage2,
                down3: i.conv(c1, c3, 3, 2),
                stage3: FoloBlock::build(c3, c4, s.bb_m, c3 / 2, i),
                down4: i.conv(c4, c5, 3, 2),
                stage4: stage(c5, c6, s.bb_m, i),
                area_attn: None,
                down5: i.conv(c6, c7, 3, 2),
                stage5: stage(c7, c8, s.stage5_m, i),
                sppf: Sppf::build(c8, c9, 5, i),
                hyper: (!config.psa_p5).then(|| HyperContext::build(c9, s.hyper_edges, config.spatial_pe, i)),
                psa: config.psa_p5.then(|| C2Psa::build(c9, 1, i)).transpose()?,
                aifi: ModuleList::with_prefix("aifi", Vec::new()),
            }))
        };

        let pad_p3 = config.fullpad.then(|| FullPadGate::build(c_g, c16, i)).transpose()?;
        let pad_p4 = config.fullpad.then(|| FullPadGate::build(c_g, c19, i)).transpose()?;
        let mut neck = NeckV2 {
            td4: FoloBlock::build(c9 + c6, c13, s.neck_m, c13 / 2, i),
            p2_proj: i.conv(4 * c1, c_p2, 1, 1),
            out3: FoloBlock::build(c13 + c4 + c_p2, c16, s.out3_m, c16 / 2, i),
            down3: i.conv(c16, c16, 3, 2),
            out4: FoloBlock::build(c16 + c13, c19, s.neck_m, c19 / 2, i),
            down4: i.conv(c19, c19, 3, 2),
            out5: FoloBlock::build(c19 + c9, c22, s.out5_m, c22 / 2, i),
            pad_p3,
            pad_p4,
            mhc_mix: None,
        };

        let head = LazyAlignHead::build(
            [c16, c19, c22],
            config.strides,
            s.c_box,
            s.c_cls,
            config.num_classes,
            config.reg_max,
            config.has_o2o(),
            config.iou_head,
            config.mal_bias_prior,
            config.light_cls > 0,
            i,
        )?;
        // Initialize opt-in zero-init residual wrappers after the base backbone/neck/head so enabling
        // `mhc_neck`, `fdr_loops`, `fdr_cls_ctx`, `fdr_edge_sample`, `area_attn`, `aifi_layers`, or `sparse_refine_k` leaves
        // same-seed base weights and step-0 outputs unchanged.
        neck.mhc_mix = config
            .mhc_neck
            .then(|| {
                BirkhoffNeckMix::build([c16, c19, c22], BirkhoffNeckMix::default_d_ctx([c16, c19, c22]), i)
            })
            .transpose()?;
        let head = head.build_fdr(config.fdr_loops, config.fdr_cls_ctx, config.fdr_edge_sample, i)?;
        if let V2Backbone::Cnn(bb) = &mut backbone {
            bb.area_attn = config
                .area_attn
                .then(|| AreaAttentionBlock::build(c6, default_area_heads(c6), DEFAULT_AREA_ATTN_AREAS, i))
                .transpose()?;
            if config.aifi_layers > 0 {
                let aifi_heads = default_aifi_heads(c9);
                let blocks = (0..config.aifi_layers)
                    .map(|_| AifiBlock::build(c9, aifi_heads, i))
                    .collect::<Result<Vec<_>>>()?;
                bb.aifi = ModuleList::with_prefix("aifi", blocks);
            }
        }
        let head = head.build_sparse(
            [c16, c19, c22],
            config.strides,
            config.sparse_refine_k,
            config.sparse_refine_layers,
            config.sparse_refine_iter,
            default_sparse_dim(&config.scale),
            config.dfl_margin,
            i,
        )?;
        let head_mode = config.head;
        let classes = (0..config.num_classes).map(|k| format!("class{k}")).collect();
        Ok(FoloV2Model {
            config,
            classes,
            imgsz: 640,
            coco_fit: AtomicBool::new(false),
            tables: Default::default(),
            mode: Mode::new(),
            fused: false,
            head_mode,
            plans: folo_gpu::ForwardPlans::with_enabled(false),
            int8: None,
            backbone,
            neck,
            head,
        })
    }

    /// Detection head strides `[8, 16, 32]`.
    pub fn strides(&self) -> [u32; 3] {
        self.config.strides
    }

    /// Channel widths `[C_P3, C_P4, C_P5]` of the three neck feature maps entering the detection head.
    pub fn neck_channels(&self) -> [usize; 3] {
        let s = ScalingV2::of(&self.config);
        [s.ch(256), s.ch(512), s.ch(1024)]
    }

    /// Channel widths `[C_P3, C_P4, C_P5]` of the three backbone feature maps (`stage3`,
    /// `stage4`/`area_attn`, `stage5`/`sppf`/`hyper`/`aifi`) entering the neck.
    pub fn backbone_channels(&self) -> [usize; 3] {
        let s = ScalingV2::of(&self.config);
        [s.ch(512), s.ch(512), s.ch(1024)]
    }

    /// Whether the model has the one-to-one (`PeakSuppress`) head branch.
    pub fn has_o2o(&self) -> bool {
        self.head.o2o_cls.is_some()
    }

    /// Select evaluation head mode (`O2o` requires a model built with `HeadMode::O2o`).
    pub fn set_head_mode(&mut self, mode: HeadMode) -> Result<()> {
        if mode == HeadMode::O2o && !self.has_o2o() {
            return Err(Error::Invalid(format!("{} has no one-to-one head branch", self.arch())));
        }
        self.head_mode = mode;
        Ok(())
    }

    /// Enable or disable per-block gradient checkpointing on `VitStaBackbone` (no-op on CNN models).
    pub fn set_grad_checkpoint(&mut self, on: bool) {
        if let Some(vit) = self.backbone.as_vit_mut() {
            vit.set_grad_checkpoint(on);
        }
    }

    /// Whether per-block gradient checkpointing is active on `VitStaBackbone` (`false` on CNN models).
    pub fn grad_checkpoint(&self) -> bool {
        self.backbone.as_vit().is_some_and(VitStaBackbone::grad_checkpoint)
    }

    fn clone_fused_eval(&self, to_cpu_f32: bool, ctx: &str) -> Result<Self> {
        let mut clone = FoloV2Model::new(self.config.clone())?;
        clone.classes = self.classes.clone();
        clone.imgsz = self.imgsz;
        clone.set_coco_fit(self.coco_fit());
        *clone.tables.get_mut().unwrap() = self.embedded_tables();
        clone.head_mode = self.head_mode;
        clone.head.o2o_detach = self.head.o2o_detach;
        if self.fused {
            clone.fuse()?;
        }
        let dtype = self.dtype();
        if !to_cpu_f32 {
            clone.to_dtype(dtype)?;
            clone.to_device(self.device())?;
        }
        copy_named_tensors(self, &clone, ctx, to_cpu_f32)?;
        if !self.fused {
            if !to_cpu_f32 && dtype != DType::F32 {
                clone.to_dtype(DType::F32)?;
            }
            clone.fuse()?;
            if !to_cpu_f32 && dtype != DType::F32 {
                clone.to_dtype(dtype)?;
            }
        }
        clone.int8 = clone_active_int8(&clone, self.active_int8());
        finalize_eval_clone(&clone);
        Ok(clone)
    }

    /// Return a detached, eval-mode, fused clone on the same device and dtype without mutating `self`.
    pub fn fused_eval_clone(&self) -> Result<Self> {
        self.clone_fused_eval(false, "FoloV2Model::fused_eval_clone")
    }

    /// Return a detached, eval-mode, fused CPU `F32` clone without mutating `self`.
    pub(crate) fn fused_cpu_f32_clone(&self) -> Result<Self> {
        self.clone_fused_eval(true, "FoloV2Model::fused_cpu_f32_clone")
    }

    /// Run the backbone and SPD-PAN neck in int8 on the CPU with the ranges of `cal`, or in `f32` with `None`.
    pub fn set_int8(&mut self, cal: Option<quant::Calibration>) -> Result<()> {
        if cal.is_some() && self.backbone.as_vit().is_some() {
            return Err(Error::Invalid("CPU int8 quantization is not supported for ViT backbones".into()));
        }
        self.int8 = validate_set_int8(
            self,
            self.fused,
            self.dtype(),
            self.device(),
            self.config.in_channels,
            cal,
            "FoloV2Model::fuse",
            "the int8 calibration was measured on other weights: re-calibrate on these",
            |c, x| quant::FakeQuant::new(c).features_v2(self, x).map(|_| ()),
        )?;
        Ok(())
    }

    /// Forward pass reading a pre-packed `[b, h, w]` `u32` `[R, G, B, 0]` canvas straight into the direct `u8`
    /// int8 stem using an already-validated [`quant::Int8Plan`].
    pub(crate) fn forward_rgb0_u8_with_plan(
        &self,
        plan: &quant::Int8Plan,
        rgb0: &[u32],
        b: usize,
        h: usize,
        w: usize,
    ) -> Result<HeadOutputV2> {
        self.check_hw(b, h, w)?;
        folo_core::cpu::in_pool(|| {
            let feats = quant::exec::features_v2_rgb0_u8(self, plan, rgb0, b, h, w)?;
            self.head_from_features([&feats[0], &feats[1], &feats[2]], h, w, self.head_mode)
        })
    }

    /// Compute the three head-input feature maps `[P3_head, P4_head, P5_head]`.
    ///
    /// Note that `neck.down3` and `neck.down4` read the raw `out3`/`out4` tensors *before* relocated
    /// `FullPAD-Lite` FiLM gates modulate `P3_head`/`P4_head`, keeping the bottom-up neck free of
    /// float barriers in CPU int8 mode.
    pub fn forward_features(&self, x: &Tensor) -> Result<[Tensor; 3]> {
        Ok(self.forward_features_inner(x, false)?.0)
    }

    fn project_p2(&self, p2: Tensor) -> Result<Tensor> {
        let layer = &self.neck.p2_proj;
        let conv = &layer.conv;
        if self.fused
            && self.config.scale == "s"
            && p2.device().is_cpu()
            && !self.is_training()
            && layer.is_fused()
            && layer.act == folo_nn::Activation::Silu
            && conv.config().params() == folo_core::Conv2dParams::default()
            && let Some(bias) = &conv.bias
            && let Some(y) = folo_core::cpu::try_project_spd2x_silu(&p2, &conv.weight, bias)?
        {
            return Ok(y);
        }
        let patches = space_to_depth_2x2(&p2)?;
        drop(p2);
        layer.forward(&patches)
    }

    pub(super) fn forward_features_inner(
        &self,
        x: &Tensor,
        keep_backbone: bool,
    ) -> Result<([Tensor; 3], Option<[Tensor; 3]>)> {
        self.check_input(x)?;
        if !keep_backbone
            && x.device().is_cpu()
            && !self.is_training()
            && let Some(plan) = self.active_int8()
        {
            return Ok((quant::exec::features_v2(self, plan, x)?, None));
        }
        let n = &self.neck;

        // In inference, let the pool reuse each transient after its last consumer.
        // Only the feature taps need to stay live through the backbone.
        let (p2, p3, p4, p5, g_scene) = match &self.backbone {
            V2Backbone::Cnn(b) => {
                let p2 = {
                    let down = b.down2.forward(&b.stem.forward(x)?)?;
                    b.stage2.forward(&down)?
                };
                let p3 = b.stage3.forward(&b.down3.forward(&p2)?)?;
                let mut p4 = b.stage4.forward(&b.down4.forward(&p3)?)?;
                if let Some(a) = &b.area_attn {
                    p4 = a.forward(&p4)?;
                }
                let (mut p5, g_scene) = {
                    let mut y = b.stage5.forward(&b.down5.forward(&p4)?)?;
                    y = b.sppf.forward(&y)?;
                    b.context(&y)?
                };
                for blk in b.aifi.items() {
                    p5 = blk.forward(&p5)?;
                }
                (p2, p3, p4, p5, g_scene)
            }
            V2Backbone::Vit(vit) => vit.forward_pyramid(x)?,
        };
        let bb_taps = keep_backbone.then(|| [p3.clone(), p4.clone(), p5.clone()]);

        let reuse = self.fused
            && ((x.device().is_gpu() && matches!(self.config.scale.as_str(), "n" | "s"))
                || (x.device().is_cpu() && !cfg!(target_arch = "wasm32")))
            && !folo_core::is_grad_enabled()
            && !self.is_training();
        let td4 = if reuse {
            n.td4.forward_upcat(&p5, &p4, None)?
        } else {
            n.td4.forward_cat(&[&p5.upsample_nearest2d(2)?, &p4])?
        };
        drop(p4);

        // Preserve the order of the unfused graph during training.
        let up14 = (!reuse).then(|| td4.upsample_nearest2d(2)).transpose()?;
        let p2_spd = self.project_p2(p2)?;
        let out3_raw = if let Some(up) = up14 {
            n.out3.forward_cat(&[&up, &p3, &p2_spd])?
        } else {
            n.out3.forward_upcat(&td4, &p3, Some(&p2_spd))?
        };
        drop(p3);
        drop(p2_spd);

        // Bottom-up down3/down4 tap raw neck outputs BEFORE head-only FullPAD FiLM modulation.
        let out4_raw = n.out4.forward_cat(&[&n.down3.forward(&out3_raw)?, &td4])?;
        drop(td4);
        let out5 = n.out5.forward_cat(&[&n.down4.forward(&out4_raw)?, &p5])?;
        drop(p5);

        let neck_out = match &n.mhc_mix {
            Some(mix) => mix.forward_with_fullpad(
                [out3_raw, out4_raw, out5],
                [n.pad_p3.as_ref(), n.pad_p4.as_ref()],
                &g_scene,
            )?,
            None => {
                let apply = |g: Option<&FullPadGate>, x: Tensor| match g {
                    Some(g) => g.forward(&x, &g_scene),
                    None => Ok(x),
                };
                [apply(n.pad_p3.as_ref(), out3_raw)?, apply(n.pad_p4.as_ref(), out4_raw)?, out5]
            }
        };
        Ok((neck_out, bb_taps))
    }

    /// Run the detector forward pass and also return the intermediate `o2m` [`CrossKdFeatures`]
    /// (`box.conv0` and `cls.align` outputs at `[P3, P4, P5]`) for CrossKD.
    pub fn forward_with_cross_features(&self, x: &Tensor) -> Result<(HeadOutputV2, CrossKdFeatures)> {
        let (out, _, cross) = self.forward_with_pyramid_and_cross_features(x)?;
        Ok((out, cross))
    }

    pub(super) fn cross_head_from_features_with_sparse(
        &self,
        feats: [&Tensor; 3],
        h: usize,
        w: usize,
        sparse_ctx: Option<&SparseTrainContext<'_>>,
    ) -> Result<(HeadOutputV2, CrossKdFeatures, SparseTrainOutputs)> {
        let ((b_raw, c_raw, i_raw, mut aux_box_raw, cross), o2o) = if self.is_training() {
            self.head.forward_train_with_cross_features(feats, true)?
        } else {
            (self.head.forward_with_cross_features_and_aux(feats, false)?, None)
        };
        let mut sparse_out = SparseTrainOutputs::default();
        let (active_mode, box_raw, cls_raw, iou_raw, o2o) = if self.is_training() {
            let (b_ref, c_ref, i_ref, o2o_ref, sp_out) = self.apply_sparse_train_with_ctx(
                feats,
                b_raw,
                c_raw,
                i_raw,
                &mut aux_box_raw,
                o2o,
                h,
                w,
                sparse_ctx,
            )?;
            sparse_out = sp_out;
            (HeadMode::O2m, b_ref, c_ref, i_ref, o2o_ref)
        } else if self.head_mode == HeadMode::O2o {
            let shared = (!self.head.fdr.as_ref().is_some_and(|f| f.cls_proj.is_some())).then_some(&b_raw);
            if let Some((ob, oc, oi)) = self.head.forward_o2o(feats, shared)? {
                let (ob, oc, oi) = self.apply_sparse_eval(feats, ob, oc, oi.or(i_raw), h, w)?;
                (HeadMode::O2o, ob, oc, oi, None)
            } else {
                let (b_raw, c_raw, i_raw) = self.apply_sparse_eval(feats, b_raw, c_raw, i_raw, h, w)?;
                (HeadMode::O2m, b_raw, c_raw, i_raw, None)
            }
        } else {
            let (b_raw, c_raw, i_raw) = self.apply_sparse_eval(feats, b_raw, c_raw, i_raw, h, w)?;
            (HeadMode::O2m, b_raw, c_raw, i_raw, None)
        };
        Ok((
            self.make_head_output_with_aux(
                box_raw,
                cls_raw,
                iou_raw,
                aux_box_raw,
                active_mode,
                o2o,
                self.anchors(h, w),
            ),
            cross,
            sparse_out,
        ))
    }

    fn cross_head_from_features(
        &self,
        feats: [&Tensor; 3],
        h: usize,
        w: usize,
    ) -> Result<(HeadOutputV2, CrossKdFeatures)> {
        let (out, cross, _) = self.cross_head_from_features_with_sparse(feats, h, w, None)?;
        Ok((out, cross))
    }

    /// Run the detector forward pass once, returning `(output, [P3, P4, P5], CrossKdFeatures)` with
    /// zero redundant compute when combining CWD neck feature distillation and CrossKD.
    pub fn forward_with_pyramid_and_cross_features(
        &self,
        x: &Tensor,
    ) -> Result<(HeadOutputV2, [Tensor; 3], CrossKdFeatures)> {
        let run = || -> Result<(HeadOutputV2, [Tensor; 3], CrossKdFeatures)> {
            let (h, w) = self.check_input(x)?;
            let pyramid = self.forward_features(x)?;
            let (out, cross) =
                self.cross_head_from_features([&pyramid[0], &pyramid[1], &pyramid[2]], h, w)?;
            Ok((out, pyramid, cross))
        };
        if x.device().is_cpu() { folo_core::cpu::in_pool(run) } else { run() }
    }

    /// Run the detector forward pass in one pass, returning [`TrainingTapsV2`] with backbone `[P3, P4, P5]`
    /// taps (`stage3`, `stage4`/`area_attn`, `stage5`/`sppf`/`hyper`/`aifi`) for training-only auxiliary
    /// backbone supervision, plus the `[P3, P4, P5]` neck pyramid and optional [`CrossKdFeatures`].
    pub fn forward_training_taps(&self, x: &Tensor, want_cross_features: bool) -> Result<TrainingTapsV2> {
        let run = || -> Result<TrainingTapsV2> {
            let (h, w) = self.check_input(x)?;
            let (neck_pyramid, bb) = self.forward_features_inner(x, true)?;
            let backbone_taps = bb.expect("keep_backbone = true");
            let feats = [&neck_pyramid[0], &neck_pyramid[1], &neck_pyramid[2]];
            let (output, cross_features) = if want_cross_features {
                let (o, c) = self.cross_head_from_features(feats, h, w)?;
                (o, Some(c))
            } else {
                (self.head_from_features(feats, h, w, self.head_mode)?, None)
            };
            Ok(TrainingTapsV2 { output, neck_pyramid, backbone_taps, cross_features })
        };
        if x.device().is_cpu() { folo_core::cpu::in_pool(run) } else { run() }
    }

    /// Run this frozen teacher model's `o2m` head tail (`box.conv1 -> box.out` and `cls.conv0 -> cls.out`)
    /// on a student's [`CrossKdFeatures`].
    ///
    /// Teacher weights are strictly detached (zero parameter gradients, no BN stat updates) while autograd
    /// gradients flow back into `feats` so the student backbone, neck, `box.conv0`, and `cls.align` receive
    /// CrossKD gradients.
    pub fn forward_cross_tail(&self, feats: &CrossKdFeatures, anchors: Anchors) -> Result<HeadOutputV2> {
        let run = || -> Result<HeadOutputV2> {
            let (box_raw, cls_raw) = self.head.forward_cross_tail(feats)?;
            let a = box_raw.dims()[2];
            if anchors.len() != a {
                return Err(Error::Invalid(format!(
                    "FoloV2Model::forward_cross_tail: anchors len {} != feature anchors {a}",
                    anchors.len()
                )));
            }
            Ok(self.make_head_output(box_raw, cls_raw, None, HeadMode::O2m, None, anchors))
        };
        if feats.box_feats[0].device().is_cpu() { folo_core::cpu::in_pool(run) } else { run() }
    }

    /// Run the full detector forward pass on `[B, in_channels, H, W]` (`H, W` positive multiples of 32).
    pub fn forward(&self, x: &Tensor) -> Result<HeadOutputV2> {
        self.forward_head(x, self.head_mode)
    }

    /// Run the detector forward pass selecting `mode` in eval mode (in training mode, `o2m` and optional
    /// `o2o` both run). A fused eval-mode model on a GPU goes through its recorded plans
    /// ([`FoloV2Model::set_forward_plans`]).
    pub fn forward_head(&self, x: &Tensor, mode: HeadMode) -> Result<HeadOutputV2> {
        Ok(self.forward_head_inner(x, mode, false)?.0)
    }

    /// [`FoloV2Model::forward_head`], also returning the three neck feature maps `[P3, P4, P5]` entering the head.
    pub fn forward_head_with_pyramid(
        &self,
        x: &Tensor,
        mode: HeadMode,
    ) -> Result<(HeadOutputV2, [Tensor; 3])> {
        let (out, pyr) = self.forward_head_inner(x, mode, true)?;
        Ok((out, pyr.expect("pyramid requested")))
    }

    fn forward_head_inner(
        &self,
        x: &Tensor,
        mode: HeadMode,
        with_pyramid: bool,
    ) -> Result<(HeadOutputV2, Option<[Tensor; 3]>)> {
        if mode == HeadMode::O2o && !self.has_o2o() {
            return Err(Error::Invalid(format!("{} has no one-to-one head branch", self.arch())));
        }
        if !x.device().is_cpu() && self.fused && !self.is_training() {
            return self.forward_planned_inner(x, mode, with_pyramid);
        }
        let run = || {
            let (h, w) = self.check_input(x)?;
            let feats = self.forward_features(x)?;
            let out = self.head_from_features([&feats[0], &feats[1], &feats[2]], h, w, mode)?;
            Ok((out, with_pyramid.then_some(feats)))
        };
        if x.device().is_cpu() { folo_core::cpu::in_pool(run) } else { run() }
    }

    /// Pre-populate and collect every inference-only cached tensor (`AifiBlock` 2-D sinusoidal PE,
    /// `BirkhoffNeckMix` Sinkhorn `H`, `LoopedFdrHead` normalized bins and folded or fused step weights) so GPU
    /// [`folo_gpu::ForwardPlans`] tracks them as known external inputs and automatically invalidates plans
    /// whenever any underlying weight changes.
    pub(super) fn extra_plan_tensors(
        &self,
        dev: Device,
        dt: DType,
        h: usize,
        w: usize,
    ) -> Result<Vec<Tensor>> {
        if folo_core::is_grad_enabled() || folo_core::autocast_dtype().is_some() || !self.plans.is_enabled() {
            return Ok(Vec::new());
        }
        let mut extra = Vec::new();
        let pe_dt = active_attn_dtype(dev, dt);
        match &self.backbone {
            V2Backbone::Cnn(b) => {
                for blk in b.aifi.items() {
                    extra.push(blk.cached_pe(dev, pe_dt, h / 32, w / 32)?);
                }
            }
            V2Backbone::Vit(vit) => {
                extra.extend(vit.extra_plan_tensors(dev, h, w)?);
            }
        }
        if let Some(mhc) = &self.neck.mhc_mix {
            extra.push(mhc.cached_mixing_matrix()?);
        }
        if let Some(fdr) = &self.head.fdr {
            extra.extend(fdr.plan_tensors(dev, dt)?);
        }
        if let Some(sparse) = &self.head.sparse {
            extra.push(sparse.bins_on(dev)?);
            let level_hw = [(h / 8, w / 8), (h / 16, w / 16), (h / 32, w / 32)];
            extra.push(sparse.cached_anchors(dev, level_hw)?);
        }
        Ok(extra)
    }

    /// Eval forward through [`folo_gpu::ForwardPlans`]: with plans enabled ([`FoloV2Model::set_forward_plans`])
    /// and under `no_grad`, the second call per input shape, dtype, and head mode records the forward's GPU
    /// dispatches and later calls replay them bit for bit until any model tensor changes.
    fn forward_planned_inner(
        &self,
        x: &Tensor,
        mode: HeadMode,
        with_pyramid: bool,
    ) -> Result<(HeadOutputV2, Option<[Tensor; 3]>)> {
        let (h, w) = self.check_input(x)?;
        let o2o = mode == HeadMode::O2o && self.has_o2o();
        let has_iou = self.head.has_iou_head;
        let extra = self.extra_plan_tensors(x.device(), x.dtype(), h, w)?;
        let tensors = |f: &mut dyn FnMut(&Tensor)| {
            crate::model::each_tensor(self, f);
            extra.iter().for_each(&mut *f);
        };
        let key = [if with_pyramid { 2 } else { 0 }, o2o as u64, has_iou as u64, self.plan_signature()];
        let mut out = self.plans.run(&key, x, &tensors, |x| {
            let [p3, p4, p5] = self.forward_features(x)?;
            let o = self.head_from_features([&p3, &p4, &p5], h, w, mode)?;
            let mut ts =
                Vec::with_capacity(2 + 3 * usize::from(with_pyramid) + usize::from(o.iou_raw.is_some()));
            ts.extend([o.box_raw, o.cls_raw]);
            if with_pyramid {
                ts.extend([p3, p4, p5]);
            }
            if let Some(iou) = o.iou_raw {
                ts.push(iou);
            }
            Ok::<_, Error>(ts)
        })?;
        let (box_raw, cls_raw, iou_raw, pyramid) =
            crate::model::unpack_planned_head(&mut out, with_pyramid, has_iou);
        let head = self.make_head_output(
            box_raw,
            cls_raw,
            iou_raw,
            if o2o { HeadMode::O2o } else { HeadMode::O2m },
            None,
            self.anchors(h, w),
        );
        Ok((head, pyramid))
    }

    pub(super) fn make_head_output(
        &self,
        box_raw: Tensor,
        cls_raw: Tensor,
        iou_raw: Option<Tensor>,
        mode: HeadMode,
        o2o: Option<(Tensor, Tensor)>,
        anchors: Anchors,
    ) -> HeadOutputV2 {
        self.make_head_output_with_aux(box_raw, cls_raw, iou_raw, Vec::new(), mode, o2o, anchors)
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn make_head_output_with_aux(
        &self,
        box_raw: Tensor,
        cls_raw: Tensor,
        iou_raw: Option<Tensor>,
        aux_box_raw: Vec<Tensor>,
        mode: HeadMode,
        o2o: Option<(Tensor, Tensor)>,
        anchors: Anchors,
    ) -> HeadOutputV2 {
        HeadOutputV2 {
            box_raw,
            cls_raw,
            iou_raw,
            aux_box_raw,
            mode,
            o2o,
            anchors,
            reg_max: self.head.reg_max,
            num_classes: self.head.num_classes,
        }
    }

    pub(super) fn head_from_features_with_sparse(
        &self,
        feats: [&Tensor; 3],
        h: usize,
        w: usize,
        mode: HeadMode,
        sparse_ctx: Option<&SparseTrainContext<'_>>,
    ) -> Result<(HeadOutputV2, SparseTrainOutputs)> {
        let mut sparse_out = SparseTrainOutputs::default();
        let (active_mode, box_raw, cls_raw, iou_raw, aux_box_raw, o2o) = if self.is_training() {
            let ((b_raw, c_raw, i_raw, mut aux), o2o) =
                self.head.forward_train(feats, self.head.fdr.is_some())?;
            let (b_ref, c_ref, i_ref, o2o_ref, sp_out) = self
                .apply_sparse_train_with_ctx(feats, b_raw, c_raw, i_raw, &mut aux, o2o, h, w, sparse_ctx)?;
            sparse_out = sp_out;
            (HeadMode::O2m, b_ref, c_ref, i_ref, aux, o2o_ref)
        } else if mode == HeadMode::O2o
            && let Some((b_raw, c_raw, i_raw)) = self.head.forward_o2o(feats, None)?
        {
            let (b_raw, c_raw, i_raw) = self.apply_sparse_eval(feats, b_raw, c_raw, i_raw, h, w)?;
            (HeadMode::O2o, b_raw, c_raw, i_raw, Vec::new(), None)
        } else {
            let (b_raw, c_raw, i_raw) = self.head.forward(feats)?;
            let (b_raw, c_raw, i_raw) = self.apply_sparse_eval(feats, b_raw, c_raw, i_raw, h, w)?;
            (HeadMode::O2m, b_raw, c_raw, i_raw, Vec::new(), None)
        };
        Ok((
            self.make_head_output_with_aux(
                box_raw,
                cls_raw,
                iou_raw,
                aux_box_raw,
                active_mode,
                o2o,
                self.anchors(h, w),
            ),
            sparse_out,
        ))
    }

    fn head_from_features(
        &self,
        feats: [&Tensor; 3],
        h: usize,
        w: usize,
        mode: HeadMode,
    ) -> Result<HeadOutputV2> {
        Ok(self.head_from_features_with_sparse(feats, h, w, mode, None)?.0)
    }
}

impl_detector_common!(
    FoloV2Model,
    cfg: FoloV2Config,
    out: HeadOutputV2,
    prefix: "folo2",
    stem_name: "backbone.stem.conv",
    fwd_label: "FoloV2Model::forward",
    candidate_requirements: ("eval-mode model (CPU F32 or GPU)", "CPU F32 eval-mode model"),
    weight: |s| s.backbone.first_weight(),
    features_fn: |s, x| s.forward_features(x),
    rgb0_features_fn: |s, plan, rgb0, b, h, w| crate::model::quant::exec::features_v2_rgb0_u8(s, plan, rgb0, b, h, w)
);
