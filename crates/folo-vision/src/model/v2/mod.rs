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
mod stage2;

use std::sync::Arc;
use std::sync::atomic::AtomicBool;

use folo_core::rng::Rng;
use folo_core::{DType, Device, Tensor, no_grad};
use folo_nn::{ConvBnAct, Error, Forward, Mode, Module, ModuleList, Result};
use rayon::prelude::*;

use crate::boxes::Xyxy;
use crate::decode::Anchors;
use crate::model::blocks::{Init, Sppf, impl_fuse, impl_module_children};
use crate::model::{
    HeadMode, HeadOutput, check_model_hw, check_model_input, clone_active_int8, copy_named_tensors,
    finalize_eval_clone, impl_detector_common, quant, validate_set_int8,
};
use crate::nms::{Detection, NmsConfig, postprocess_with_inputs};

pub use aifi::{AifiBlock, build_2d_sincos_pe_vec, default_aifi_heads};
pub use area_attn::{AreaAttentionBlock, DEFAULT_AREA_ATTN_AREAS, default_area_heads, effective_areas};
pub use blocks::{
    FoloBlock, FullPadGate, HyperContext, QARepBranches, StemV2, WsQARepConv3x3, space_to_depth_2x2,
};
pub use config::{FoloV2Config, MAL_CLS_BIAS_PRIOR, ScalingV2};
pub use fdr::{FdrStepFilm, LoopedFdrHead, fdr_summary};
pub use head::{
    BoxBranchV2, ClsBranchV2, CrossKdFeatures, HeadLevelV2, LazyAlignHead, O2oClsLevel, PeakSuppress,
};
pub(crate) use iou::fuse_one_cls_iou;
pub use iou::{DEFAULT_IOU_FUSION_ALPHA, blend_rank_iou_score, fuse_cls_iou_scores, iou_quality_loss};
pub use mhc::{BirkhoffNeckMix, SINKHORN_STEPS, sinkhorn_knopp_3x3};
pub use stage2::Stage2V2;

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

/// Raw forward output of [`FoloV2Model`].
///
/// Mirrors [`HeadOutput`] with the opt-in [`HeadOutputV2::iou_raw`] localization-quality logit tensor
/// (`[B, 1, A]`), and converts cleanly into [`HeadOutput`] via [`HeadOutputV2::into_head_output`].
#[derive(Clone)]
pub struct HeadOutputV2 {
    /// `[B, 4·reg_max, A]`: DFL logits (strictly `64` channels for `reg_max = 16`).
    pub box_raw: Tensor,
    /// `[B, nc, A]`: class logits of [`HeadOutputV2::mode`].
    pub cls_raw: Tensor,
    /// Optional `[B, 1, A]` geometric localization-quality logits (when `config.iou_head == true`).
    pub iou_raw: Option<Tensor>,
    /// Intermediate Looped-FDR box logits `[L^(0), ..., L^(K-1)]` (each `[B, 4·reg_max, A]`) emitted
    /// during training when `config.fdr_loops >= 1` for GO-LSD self-distillation; empty otherwise.
    pub aux_box_raw: Vec<Tensor>,
    /// Branch producing `box_raw` and `cls_raw`.
    pub mode: HeadMode,
    /// In training mode on an `o2o` model, the one-to-one `(box_raw, cls_raw)` outputs.
    pub o2o: Option<(Tensor, Tensor)>,
    /// Anchors for this input spatial size (8,400 at 640×640).
    pub anchors: Anchors,
    /// DFL bins per side.
    pub reg_max: usize,
    /// Number of classes.
    pub num_classes: usize,
}

type DecodedBatch = Vec<(Vec<Xyxy>, Vec<f32>)>;

impl HeadOutputV2 {
    /// Whether compact GPU quality fusion preserves the requested selection semantics.
    ///
    /// Soft and Matrix NMS skip non-finite classes before selecting an O2m winner. A
    /// GPU can also flush a tiny sigmoid/product before the square root lifts it
    /// above a very small cutoff. Inclusive thresholds can be the exact scores
    /// returned by validation. Preserve reference arithmetic in all three cases.
    pub fn gpu_iou_candidates_apply(mode: HeadMode, nms: &NmsConfig, alpha: f32) -> bool {
        alpha == DEFAULT_IOU_FUSION_ALPHA
            && !nms.multi_label
            && !nms.conf_inclusive
            && !(mode == HeadMode::O2m && nms.nms_kind.is_soft())
            && nms.candidate_conf_for(mode) > f32::MIN_POSITIVE.sqrt()
    }

    /// Batch size `B`.
    pub fn batch(&self) -> usize {
        self.box_raw.dims()[0]
    }

    /// Anchors per image `A`.
    pub fn num_anchors(&self) -> usize {
        self.anchors.len()
    }

    /// Convert into v1's [`HeadOutput`] for compatibility with existing decode/NMS/loss utilities.
    pub fn into_head_output(self) -> HeadOutput {
        HeadOutput {
            box_raw: self.box_raw,
            cls_raw: self.cls_raw,
            mode: self.mode,
            o2o: self.o2o,
            anchors: self.anchors,
            reg_max: self.reg_max,
            num_classes: self.num_classes,
        }
    }

    /// Validate `box_raw`, `cls_raw`, `anchors`, and optional `iou_raw` shapes before decoding.
    fn check_decode_shapes(&self, check_iou: bool) -> Result<(usize, usize, usize)> {
        let (b, a, nc, rm) = (self.batch(), self.num_anchors(), self.num_classes, self.reg_max);
        if nc == 0 || rm < 2 {
            return Err(Error::Invalid(format!("HeadOutputV2: invalid num_classes={nc} or reg_max={rm}")));
        }
        if self.anchors.strides.len() != a
            || self.box_raw.dims() != [b, 4 * rm, a]
            || self.cls_raw.dims() != [b, nc, a]
        {
            return Err(Error::Invalid(format!(
                "HeadOutputV2: box_raw {:?} / cls_raw {:?} do not match {a} anchors (nc={nc}, reg_max={rm})",
                self.box_raw.dims(),
                self.cls_raw.dims()
            )));
        }
        if check_iou
            && let Some(iou_raw) = &self.iou_raw
            && iou_raw.dims() != [b, 1, a]
        {
            return Err(Error::Invalid(format!(
                "HeadOutputV2: iou_raw {:?} does not match [{b}, 1, {a}]",
                iou_raw.dims()
            )));
        }
        Ok((b, a, nc))
    }

    fn check_iou_alpha(ctx: &str, iou_alpha: f32) -> Result<()> {
        if !iou_alpha.is_finite() || !(0.0..=1.0).contains(&iou_alpha) {
            return Err(Error::Invalid(format!("{ctx}: iou_alpha must be in 0..=1, got {iou_alpha}")));
        }
        Ok(())
    }

    fn fuse_iou_batch(
        decoded: &mut [(Vec<Xyxy>, Vec<f32>)],
        iou_vals: &[f32],
        a: usize,
        nc: usize,
        iou_alpha: f32,
    ) {
        for ((_, scores), iou_img) in decoded.iter_mut().zip(iou_vals.chunks_exact(a)) {
            fuse_cls_iou_scores(scores, iou_img, nc, iou_alpha);
        }
    }
}

pub(super) type DecodedWithIou = (DecodedBatch, Vec<f32>, Option<Vec<f32>>);

impl HeadOutputV2 {
    pub(super) fn download_decoded_with_iou(
        head: &HeadOutput,
        iou_raw: &Tensor,
        extra: Option<&Tensor>,
        a: usize,
        nc: usize,
        iou_alpha: f32,
    ) -> Result<Option<DecodedWithIou>> {
        let dev = head.box_raw.device();
        let Some(ctx) =
            (!dev.is_cpu() && iou_raw.device() == dev).then(|| folo_gpu::context_for(dev)).flatten()
        else {
            return Ok(None);
        };
        let _g = no_grad();
        let dec_t = head.decoded_on_device()?;
        let iou_f32 = iou_raw.to_dtype(DType::F32)?;
        let mut dl: Vec<&Tensor> = Vec::with_capacity(3);
        dl.push(&dec_t);
        dl.push(&iou_f32);
        if let Some(s) = extra {
            dl.push(s);
        }
        let mut host = folo_gpu::download_many(&ctx, &dl)?;
        let extra_raw = extra.map(|_| host.pop().expect("aux stats").to_vec::<f32>()).transpose()?;
        let iou_vals = host.pop().expect("iou_raw").to_vec::<f32>()?;
        let all = host.pop().expect("decoded").to_vec::<f32>()?;
        let mut decoded = HeadOutput::split_decoded(&all, a, nc);
        if iou_alpha > 0.0 {
            Self::fuse_iou_batch(&mut decoded, &iou_vals, a, nc, iou_alpha);
        }
        Ok(Some((decoded, iou_vals, extra_raw)))
    }

    /// Decode every image's `(boxes [A], scores [A, nc])` in input pixels, fusing `iou_raw` with exponent
    /// `iou_alpha` in `0..=1` (`p_cls^(1 - alpha) * sigmoid(iou_raw)^alpha`) when `iou_raw` is present and
    /// `iou_alpha > 0`.
    pub fn decode_images(&self, iou_alpha: f32) -> Result<Vec<(Vec<Xyxy>, Vec<f32>)>> {
        Self::check_iou_alpha("HeadOutputV2::decode_images", iou_alpha)?;
        let (b, a, nc) = self.check_decode_shapes(iou_alpha > 0.0)?;
        if a == 0 {
            return Ok(vec![(Vec::new(), Vec::new()); b]);
        }
        let head = self.clone().into_head_output();
        let Some(iou_raw) = self.iou_raw.as_ref().filter(|_| iou_alpha > 0.0) else {
            return head.decode_images();
        };
        if let Some((decoded, _, _)) =
            Self::download_decoded_with_iou(&head, iou_raw, None, a, nc, iou_alpha)?
        {
            return Ok(decoded);
        }
        let _g = no_grad();
        let mut decoded = head.decode_images()?;
        let iou_host = if iou_raw.device().is_cpu() {
            iou_raw.to_dtype(DType::F32)?
        } else {
            iou_raw.to_device(Device::Cpu)?.to_dtype(DType::F32)?
        };
        Self::fuse_iou_batch(&mut decoded, &iou_host.to_vec::<f32>()?, a, nc, iou_alpha);
        Ok(decoded)
    }

    /// Decode and post-process every image into detections, fusing `iou_raw` with exponent `iou_alpha` in
    /// `0..=1` when `iou_raw` is present and `iou_alpha > 0`, and forwarding raw `iou_raw` logits into
    /// post-rescoring calibration when `nms.iou_rank_blend > 0`. When `iou_raw` is `None` or both
    /// `iou_alpha == 0.0` and `nms.iou_rank_blend == 0.0`, delegates straight to [`HeadOutput::detections`].
    pub fn detections(&self, nms: &NmsConfig, iou_alpha: f32) -> Result<Vec<Vec<Detection>>> {
        Self::check_iou_alpha("HeadOutputV2::detections", iou_alpha)?;
        if !nms.iou_rank_blend.is_finite() || !(0.0..=1.0).contains(&nms.iou_rank_blend) {
            return Err(Error::Invalid(format!(
                "HeadOutputV2::detections: iou_rank_blend must be in 0..=1, got {}",
                nms.iou_rank_blend
            )));
        }
        if nms.iou_rank_blend > 0.0 && iou_alpha > 0.0 {
            return Err(Error::Invalid(format!(
                "HeadOutputV2::detections: iou_rank_blend ({}) requires iou_alpha == 0.0, got iou_alpha = {iou_alpha}",
                nms.iou_rank_blend
            )));
        }
        let want_iou_logits = nms.wants_iou_logits();
        let need_iou = iou_alpha > 0.0 || want_iou_logits;
        let (b, a, nc) = self.check_decode_shapes(need_iou)?;
        if a == 0 {
            return Ok(vec![Vec::new(); b]);
        }
        let head = self.clone().into_head_output();
        let Some(iou_raw) = self.iou_raw.as_ref().filter(|_| need_iou) else {
            return head.detections(nms);
        };
        let (mode, dev) = (self.mode, self.box_raw.device());
        let _g = no_grad();
        if !dev.is_cpu()
            && !want_iou_logits
            && Self::gpu_iou_candidates_apply(mode, nms, iou_alpha)
            && let Some(imgs) = head.candidates_on_device_with_iou(nms, Some(iou_raw), iou_alpha)?
        {
            return Ok(imgs.into_par_iter().map(|c| c.finish(mode, nms)).collect());
        }
        let aux_out = head.dfl_aux_outputs(nms)?;
        let stats_t = aux_out.device_stats_tensor().filter(|s| s.device() == dev);
        let (aux, decoded, iou_vals) = if let Some((decoded, iou_vals, stats_raw)) =
            Self::download_decoded_with_iou(&head, iou_raw, stats_t, a, nc, iou_alpha)?
        {
            (aux_out.finish_with_stats(stats_raw)?, decoded, want_iou_logits.then_some(iou_vals))
        } else {
            let aux = aux_out.download()?;
            let mut decoded = head.decode_images()?;
            let iou_host = if iou_raw.device().is_cpu() {
                iou_raw.to_dtype(DType::F32)?
            } else {
                iou_raw.to_device(Device::Cpu)?.to_dtype(DType::F32)?
            };
            let iou_vals = iou_host.to_vec::<f32>()?;
            if iou_alpha > 0.0 {
                Self::fuse_iou_batch(&mut decoded, &iou_vals, a, nc, iou_alpha);
            }
            (aux, decoded, want_iou_logits.then_some(iou_vals))
        };
        Ok(decoded
            .into_par_iter()
            .enumerate()
            .map(|(i, (b, s))| {
                let mut dfl = aux.inputs(i);
                dfl.iou_logits = iou_vals.as_deref().map(|v| &v[i * a..(i + 1) * a]);
                postprocess_with_inputs(&b, &s, dfl, nc, nms, mode)
            })
            .collect())
    }
}

/// A FOLO v2 detector (`folo2-<scale>`).
pub struct FoloV2Model {
    config: FoloV2Config,
    classes: Vec<String>,
    imgsz: u32,
    coco_fit: AtomicBool,
    mode: Mode,
    fused: bool,
    head_mode: HeadMode,
    /// Recorded GPU forward plans (dense eval forwards and candidate-first site passes; off until
    /// [`FoloV2Model::set_forward_plans`] enables them).
    plans: folo_gpu::ForwardPlans,
    /// The int8 plan of the backbone and neck on the CPU ([`FoloV2Model::set_int8`]; off until set).
    int8: Option<Arc<quant::Int8Plan>>,
    /// Backbone (`backbone.*`).
    pub backbone: BackboneV2,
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
        config.validate()?;
        let s = ScalingV2::of(&config);
        let mut init_ctx = Init { rng, bn_eps: config.bn_eps, bn_momentum: config.bn_momentum };
        let i = &mut init_ctx;

        let (c0, c1, c3, c4) = (s.ch(64), s.ch(128), s.ch(256), s.ch(512));
        let (c5, c6, c7, c8) = (s.ch(512), s.ch(512), s.ch(1024), s.ch(1024));
        let c9 = c8;
        let (c13, c16, c19, c22) = (s.ch(512), s.ch(256), s.ch(512), s.ch(1024));
        let c_p2 = c1;
        let c_g = c9 / 2;
        let stage2 = if config.is_legacy_spec() {
            Stage2V2::RepList(ModuleList::with_prefix(
                "rep",
                (0..s.stage2_m).map(|_| WsQARepConv3x3::new(c1, c1, i)).collect(),
            ))
        } else {
            Stage2V2::Folo(Box::new(FoloBlock::new(c1, c1, s.stage2_m, c1 / 2, i)))
        };
        let mut backbone = BackboneV2 {
            stem: StemV2::new(config.in_channels, c0, config.spd_stem, i),
            down2: i.conv(c0, c1, 3, 2),
            stage2,
            down3: i.conv(c1, c3, 3, 2),
            stage3: FoloBlock::new(c3, c4, s.bb_m, c3 / 2, i),
            down4: i.conv(c4, c5, 3, 2),
            stage4: FoloBlock::new(c5, c6, s.bb_m, c6 / 2, i),
            area_attn: None,
            down5: i.conv(c6, c7, 3, 2),
            stage5: FoloBlock::new(c7, c8, s.stage5_m, c8 / 2, i),
            sppf: Sppf::new(c8, c9, 5, i),
            hyper: HyperContext::new_with_pe(c9, s.hyper_edges, config.spatial_pe, i),
            aifi: ModuleList::with_prefix("aifi", Vec::new()),
        };

        let pad_p3 = config.fullpad.then(|| FullPadGate::new(c_g, c16, i)).transpose()?;
        let pad_p4 = config.fullpad.then(|| FullPadGate::new(c_g, c19, i)).transpose()?;
        let mut neck = NeckV2 {
            td4: FoloBlock::new(c9 + c6, c13, s.neck_m, c13 / 2, i),
            p2_proj: i.conv(4 * c1, c_p2, 1, 1),
            out3: FoloBlock::new(c13 + c4 + c_p2, c16, s.out3_m, c16 / 2, i),
            down3: i.conv(c16, c16, 3, 2),
            out4: FoloBlock::new(c16 + c13, c19, s.neck_m, c19 / 2, i),
            down4: i.conv(c19, c19, 3, 2),
            out5: FoloBlock::new(c19 + c9, c22, s.out5_m, c22 / 2, i),
            pad_p3,
            pad_p4,
            mhc_mix: None,
        };

        let head = LazyAlignHead::new(
            [c16, c19, c22],
            config.strides,
            s.c_box,
            s.c_cls,
            config.num_classes,
            config.reg_max,
            config.has_o2o(),
            config.iou_head,
            config.mal_bias_prior,
            i,
        )?;
        // Initialize opt-in zero-init residual wrappers after the base backbone/neck/head so enabling
        // `mhc_neck`, `fdr_loops`, `fdr_cls_ctx`, `area_attn`, or `aifi_layers` leaves same-seed base
        // weights and step-0 outputs unchanged.
        neck.mhc_mix = config
            .mhc_neck
            .then(|| {
                BirkhoffNeckMix::new([c16, c19, c22], BirkhoffNeckMix::default_d_ctx([c16, c19, c22]), i)
            })
            .transpose()?;
        let head = head.with_fdr_cls_ctx(config.fdr_loops, config.fdr_cls_ctx, i)?;
        backbone.area_attn = config
            .area_attn
            .then(|| AreaAttentionBlock::new(c6, default_area_heads(c6), DEFAULT_AREA_ATTN_AREAS, i))
            .transpose()?;
        if config.aifi_layers > 0 {
            let aifi_heads = default_aifi_heads(c9);
            let blocks = (0..config.aifi_layers)
                .map(|_| AifiBlock::new(c9, aifi_heads, i))
                .collect::<Result<Vec<_>>>()?;
            backbone.aifi = ModuleList::with_prefix("aifi", blocks);
        }
        let head_mode = config.head;
        let classes = (0..config.num_classes).map(|k| format!("class{k}")).collect();
        Ok(FoloV2Model {
            config,
            classes,
            imgsz: 640,
            coco_fit: AtomicBool::new(false),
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

    fn clone_fused_eval(&self, to_cpu_f32: bool, ctx: &str) -> Result<Self> {
        let mut clone = FoloV2Model::new(self.config.clone())?;
        clone.classes = self.classes.clone();
        clone.imgsz = self.imgsz;
        clone.set_coco_fit(self.coco_fit());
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
        self.check_input(x)?;
        if x.device().is_cpu()
            && !self.is_training()
            && let Some(plan) = self.active_int8()
        {
            return quant::exec::features_v2(self, plan, x);
        }
        let b = &self.backbone;
        let n = &self.neck;

        let y = b.stem.forward(x)?;
        let y = b.down2.forward(&y)?;
        let p2 = b.stage2.forward(&y)?;
        let y = b.down3.forward(&p2)?;
        let p3 = b.stage3.forward(&y)?;
        let y = b.down4.forward(&p3)?;
        let p4 = b.stage4.forward(&y)?;
        let p4 = match &b.area_attn {
            Some(a) => a.forward(&p4)?,
            None => p4,
        };
        let y = b.down5.forward(&p4)?;
        let y = b.stage5.forward(&y)?;
        let y = b.sppf.forward(&y)?;
        let (mut p5, g_scene) = b.hyper.forward_with_scene(&y)?;
        for blk in b.aifi.items() {
            p5 = blk.forward(&p5)?;
        }

        let reuse = self.fused
            && ((self.config.scale == "s"
                && (x.device().is_gpu() || (x.device().is_cpu() && !cfg!(target_arch = "wasm32"))))
                || (self.config.scale == "n" && x.device().is_gpu()))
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
        let p2_spd = n.p2_proj.forward(&space_to_depth_2x2(&p2)?)?;
        drop(p2);
        let out3_raw = if let Some(up) = up14 {
            n.out3.forward_cat(&[&up, &p3, &p2_spd])?
        } else {
            n.out3.forward_upcat(&td4, &p3, Some(&p2_spd))?
        };
        drop(p3);
        drop(p2_spd);

        // Bottom-up down3/down4 tap raw neck outputs BEFORE head-only FullPAD FiLM modulation.
        let nd3 = n.down3.forward(&out3_raw)?;
        let out4_raw = n.out4.forward_cat(&[&nd3, &td4])?;
        drop(td4);
        let nd4 = n.down4.forward(&out4_raw)?;
        let out5 = n.out5.forward_cat(&[&nd4, &p5])?;
        drop(p5);

        match &n.mhc_mix {
            Some(mix) => mix.forward_with_fullpad(
                [out3_raw, out4_raw, out5],
                [n.pad_p3.as_ref(), n.pad_p4.as_ref()],
                &g_scene,
            ),
            None => {
                let p3_head = match &n.pad_p3 {
                    Some(gate) => gate.forward(&out3_raw, &g_scene)?,
                    None => out3_raw,
                };
                let p4_head = match &n.pad_p4 {
                    Some(gate) => gate.forward(&out4_raw, &g_scene)?,
                    None => out4_raw,
                };
                Ok([p3_head, p4_head, out5])
            }
        }
    }

    /// Run the full detector forward pass on `[B, in_channels, H, W]` (`H, W` positive multiples of 32).
    pub fn forward(&self, x: &Tensor) -> Result<HeadOutputV2> {
        self.forward_head(x, self.head_mode)
    }

    /// [`FoloV2Model::forward`], also returning the three neck feature maps `[P3, P4, P5]` entering the head.
    pub fn forward_with_pyramid(&self, x: &Tensor) -> Result<(HeadOutputV2, [Tensor; 3])> {
        self.forward_head_with_pyramid(x, self.head_mode)
    }

    /// Run the detector forward pass and also return the intermediate `o2m` [`CrossKdFeatures`]
    /// (`box.conv0` and `cls.align` outputs at `[P3, P4, P5]`) for CrossKD.
    pub fn forward_with_cross_features(&self, x: &Tensor) -> Result<(HeadOutputV2, CrossKdFeatures)> {
        let (out, _, cross) = self.forward_with_pyramid_and_cross_features(x)?;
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
            let feats = [&pyramid[0], &pyramid[1], &pyramid[2]];
            let (b_raw, c_raw, i_raw, aux_box_raw, cross) =
                self.head.forward_with_cross_features_and_aux(feats, self.is_training())?;
            let (active_mode, box_raw, cls_raw, iou_raw, o2o) = if self.is_training() {
                let o2o = self.head.forward_o2o(feats, Some(&b_raw))?.map(|(b, c, _)| (b, c));
                (HeadMode::O2m, b_raw, c_raw, i_raw, o2o)
            } else if self.head_mode == HeadMode::O2o {
                let shared =
                    (!self.head.fdr.as_ref().is_some_and(|f| f.cls_proj.is_some())).then_some(&b_raw);
                if let Some((ob, oc, oi)) = self.head.forward_o2o(feats, shared)? {
                    (HeadMode::O2o, ob, oc, oi.or(i_raw), None)
                } else {
                    (HeadMode::O2m, b_raw, c_raw, i_raw, None)
                }
            } else {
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
                pyramid,
                cross,
            ))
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

    /// Run the detector forward pass selecting `mode` in eval mode (in training mode, `o2m` and optional
    /// `o2o` both run). A fused eval-mode model on a GPU goes through its recorded plans
    /// ([`FoloV2Model::set_forward_plans`]).
    pub fn forward_head(&self, x: &Tensor, mode: HeadMode) -> Result<HeadOutputV2> {
        if mode == HeadMode::O2o && !self.has_o2o() {
            return Err(Error::Invalid(format!("{} has no one-to-one head branch", self.arch())));
        }
        if !x.device().is_cpu() && self.fused && !self.is_training() {
            return self.forward_planned(x, mode);
        }
        let run = || -> Result<HeadOutputV2> {
            let (h, w) = self.check_input(x)?;
            let feats = self.forward_features(x)?;
            self.head_from_features([&feats[0], &feats[1], &feats[2]], h, w, mode)
        };
        if x.device().is_cpu() { folo_core::cpu::in_pool(run) } else { run() }
    }

    /// [`FoloV2Model::forward_head`], also returning the three neck feature maps `[P3, P4, P5]` entering the head.
    pub fn forward_head_with_pyramid(
        &self,
        x: &Tensor,
        mode: HeadMode,
    ) -> Result<(HeadOutputV2, [Tensor; 3])> {
        if mode == HeadMode::O2o && !self.has_o2o() {
            return Err(Error::Invalid(format!("{} has no one-to-one head branch", self.arch())));
        }
        if !x.device().is_cpu() && self.fused && !self.is_training() {
            return self.forward_planned_with_pyramid(x, mode);
        }
        let run = || -> Result<(HeadOutputV2, [Tensor; 3])> {
            let (h, w) = self.check_input(x)?;
            let feats = self.forward_features(x)?;
            let out = self.head_from_features([&feats[0], &feats[1], &feats[2]], h, w, mode)?;
            Ok((out, feats))
        };
        if x.device().is_cpu() { folo_core::cpu::in_pool(run) } else { run() }
    }

    /// Pre-populate and collect every inference-only cached tensor (`AifiBlock` 2-D sinusoidal PE,
    /// `BirkhoffNeckMix` Sinkhorn `H`, `LoopedFdrHead` normalized bins and per-step folded
    /// `dw_conv + FdrStepFilm` weights) so GPU [`folo_gpu::ForwardPlans`] tracks them as known external
    /// inputs and automatically invalidates plans whenever any underlying weight changes.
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
        for blk in self.backbone.aifi.items() {
            extra.push(blk.cached_pe(dev, h / 32, w / 32)?);
        }
        if let Some(mhc) = &self.neck.mhc_mix {
            extra.push(mhc.cached_mixing_matrix()?);
        }
        if let Some(fdr) = &self.head.fdr {
            extra.push(fdr.bins_on(dev)?);
            for k in 0..fdr.loops {
                if let Some((w_eff, b_eff)) = fdr.folded_dw(k, dev, dt)? {
                    extra.push(w_eff);
                    extra.push(b_eff);
                }
            }
        }
        Ok(extra)
    }

    /// Eval forward through [`folo_gpu::ForwardPlans`]: with plans enabled ([`FoloV2Model::set_forward_plans`])
    /// and under `no_grad`, the second call per input shape, dtype, and head mode records the forward's GPU
    /// dispatches and later calls replay them bit for bit until any model tensor changes.
    fn forward_planned(&self, x: &Tensor, mode: HeadMode) -> Result<HeadOutputV2> {
        let (h, w) = self.check_input(x)?;
        let o2o = mode == HeadMode::O2o && self.has_o2o();
        let has_iou = self.head.has_iou_head;
        let extra = self.extra_plan_tensors(x.device(), x.dtype(), h, w)?;
        let tensors = |f: &mut dyn FnMut(&Tensor)| {
            crate::model::each_tensor(self, f);
            extra.iter().for_each(&mut *f);
        };
        let sig = self.plan_signature();
        let mut out = self.plans.run(&[0, o2o as u64, has_iou as u64, sig], x, &tensors, |x| {
            let feats = self.forward_features(x)?;
            let o = self.head_from_features([&feats[0], &feats[1], &feats[2]], h, w, mode)?;
            let mut tensors = Vec::with_capacity(2 + usize::from(o.iou_raw.is_some()));
            tensors.extend([o.box_raw, o.cls_raw]);
            if let Some(iou) = o.iou_raw {
                tensors.push(iou);
            }
            Ok::<_, Error>(tensors)
        })?;
        let iou_raw = if has_iou { out.pop() } else { None };
        let (Some(cls_raw), Some(box_raw)) = (out.pop(), out.pop()) else {
            unreachable!("dense forward_planned returns box_raw and cls_raw");
        };
        Ok(self.make_head_output(
            box_raw,
            cls_raw,
            iou_raw,
            if o2o { HeadMode::O2o } else { HeadMode::O2m },
            None,
            self.anchors(h, w),
        ))
    }

    fn forward_planned_with_pyramid(
        &self,
        x: &Tensor,
        mode: HeadMode,
    ) -> Result<(HeadOutputV2, [Tensor; 3])> {
        let (h, w) = self.check_input(x)?;
        let o2o = mode == HeadMode::O2o && self.has_o2o();
        let has_iou = self.head.has_iou_head;
        let extra = self.extra_plan_tensors(x.device(), x.dtype())?;
        let tensors = |f: &mut dyn FnMut(&Tensor)| {
            crate::model::each_tensor(self, f);
            extra.iter().for_each(&mut *f);
        };
        let sig = self.plan_signature();
        let mut out = self.plans.run(&[2, o2o as u64, has_iou as u64, sig], x, &tensors, |x| {
            let [p3, p4, p5] = self.forward_features(x)?;
            let o = self.head_from_features([&p3, &p4, &p5], h, w, mode)?;
            let mut tensors = Vec::with_capacity(5 + usize::from(o.iou_raw.is_some()));
            tensors.extend([o.box_raw, o.cls_raw, p3, p4, p5]);
            if let Some(iou) = o.iou_raw {
                tensors.push(iou);
            }
            Ok::<_, Error>(tensors)
        })?;
        let iou_raw = if has_iou { out.pop() } else { None };
        let (Some(p5), Some(p4), Some(p3), Some(cls_raw), Some(box_raw)) =
            (out.pop(), out.pop(), out.pop(), out.pop(), out.pop())
        else {
            unreachable!("forward_planned_with_pyramid returns box_raw, cls_raw, and 3 pyramid levels");
        };
        Ok((
            self.make_head_output(
                box_raw,
                cls_raw,
                iou_raw,
                if o2o { HeadMode::O2o } else { HeadMode::O2m },
                None,
                self.anchors(h, w),
            ),
            [p3, p4, p5],
        ))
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

    fn head_from_features(
        &self,
        feats: [&Tensor; 3],
        h: usize,
        w: usize,
        mode: HeadMode,
    ) -> Result<HeadOutputV2> {
        let (active_mode, box_raw, cls_raw, iou_raw, aux_box_raw, o2o) = if self.is_training() {
            let (b_raw, c_raw, i_raw, aux) = self.head.forward_with_aux(feats, self.head.fdr.is_some())?;
            let o2o = self.head.forward_o2o(feats, Some(&b_raw))?.map(|(b, c, _)| (b, c));
            (HeadMode::O2m, b_raw, c_raw, i_raw, aux, o2o)
        } else if mode == HeadMode::O2o
            && let Some((b_raw, c_raw, i_raw)) = self.head.forward_o2o(feats, None)?
        {
            (HeadMode::O2o, b_raw, c_raw, i_raw, Vec::new(), None)
        } else {
            let (b_raw, c_raw, i_raw) = self.head.forward(feats)?;
            (HeadMode::O2m, b_raw, c_raw, i_raw, Vec::new(), None)
        };
        Ok(self.make_head_output_with_aux(
            box_raw,
            cls_raw,
            iou_raw,
            aux_box_raw,
            active_mode,
            o2o,
            self.anchors(h, w),
        ))
    }

    fn check_hw(&self, b: usize, h: usize, w: usize) -> Result<()> {
        check_model_hw(
            "FoloV2Model::forward",
            self.config.in_channels,
            self.config.strides[2] as usize,
            b,
            h,
            w,
        )
    }

    fn check_input(&self, x: &Tensor) -> Result<(usize, usize)> {
        check_model_input("FoloV2Model::forward", self.config.in_channels, self.config.strides[2] as usize, x)
    }
}

impl_detector_common!(
    FoloV2Model,
    cfg: FoloV2Config,
    prefix: "folo2",
    stem_name: "backbone.stem.conv",
    weight: |s| &s.backbone.stem.conv.conv.weight
);
