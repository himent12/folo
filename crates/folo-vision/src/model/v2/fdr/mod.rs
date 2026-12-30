//! Weight-shared Looped Fine-Grained Distribution Refinement Head ([`LoopedFdrHead`]).
//!
//! Inspired by D-FINE (ICLR 2025) Fine-Grained Distribution Refinement and weight-shared looped depth:
//! given coarse step-0 box DFL logits `L^(0) [B, 4·reg_max, H, W]`, class logits `C^(0) [B, nc, H, W]`,
//! optional IoU quality logits `I^(0) [B, 1, H, W]`, the pre-output box feature map `feat_box [B, c_box, H, W]`,
//! optional classification feature context `feat_cls [B, c_cls, H, W]` (when `fdr_cls_ctx == true`),
//! and optional compressed edge features `edge_feat = edge_in(feat_box) [B, c_edge, H, W]`
//! (when `fdr_edge_sample == true`), each refinement iteration `k = 0..loops`:
//! 1. Extracts an 8-channel scale-invariant localization summary `[B, 8, H, W]` from `P^(k) = softmax(L^(k))`:
//!    4 normalized expected edge distances in `[0, 1]` and 4 normalized edge Shannon entropies in `[0, 1]`.
//! 2. When `fdr_edge_sample == true`, samples `edge_feat` at the 4 predicted boundary midpoints using
//!    `F32` raw pre-margin distances `d = summary[:, 0..4] · (reg_max − 1)` via [`fdr_edge_sample`]
//!    and projects the `[B, 4·c_edge, H, W]` boundary tensor through zero-initialized `edge_proj`.
//! 3. Runs a compact weight-shared residual adapter across all pyramid levels and loop steps:
//!    `SiLU(Conv1×1(c_box + 8 → c_box) [+ cls_proj(feat_cls)] [+ edge_proj(sampled_edge)]) → Conv3×3_dw(c_box) → per-step FiLM → SiLU`,
//!    followed by zero-initialized `1×1` output heads predicting residual logit refinements `ΔL`, `ΔC`,
//!    and optional `ΔI`.
//!
//! Because output deltas (and optional bias-free `cls_proj` / `edge_proj`) are zero-initialized and weights
//! are shared across pyramid levels and iterations, step 0 reproduces standard FOLO v2 identically. During
//! training, intermediate loop box logits (`L^(0)..L^(K-1)`) are returned for GO-LSD self-distillation
//! ([`crate::loss::go_lsd_loss`]).

mod edge_sample;
mod fused;
pub(super) mod multi_out;
mod summary;

use std::sync::{Arc, RwLock};

use folo_core::{DType, Device, Tensor, TensorId, UnaryOp, is_grad_enabled, no_grad};
use folo_nn::{Conv2d, Conv2dConfig, Error, Forward, Module, ModuleList, Result, TensorKind, init};

use crate::model::blocks::Init;
use crate::model::init::LayerInit;
use edge_sample::fdr_edge_sample_scaled;
use fused::{FusedWeights, StepFeats, StepLogits};
use summary::{fdr_summary_canonical, fdr_summary_ref};

pub use edge_sample::fdr_edge_sample;
pub use summary::fdr_summary;

/// Per-iteration FiLM modulation parameters for [`LoopedFdrHead`].
///
/// Applies `h * (1 + tanh(step_gamma)) + bias` in `F32`, starting at exact identity (`step_gamma = 0`,
/// `bias = 0`). Both tensors are 1-D so `StandardGroups` excludes them from weight decay and Muon.
pub struct FdrStepFilm {
    /// Unconstrained per-channel scale `[c_box]`, mapped via `1 + tanh(step_gamma)`.
    pub step_gamma: Tensor,
    /// Per-channel additive shift `[c_box]`.
    pub bias: Tensor,
}

impl FdrStepFilm {
    /// Construct an identity-initialized FiLM step module for `c_box` channels.
    pub fn new(c_box: usize) -> Self {
        Self {
            step_gamma: Tensor::zeros([c_box]).requires_grad_(),
            bias: Tensor::zeros([c_box]).requires_grad_(),
        }
    }

    /// Apply `silu(h * (1 + tanh(step_gamma)) + bias)` with `F32` modulation for AMP/`F16` stability.
    pub fn apply(&self, h: &Tensor) -> Result<Tensor> {
        if let Some(out) = folo_gpu::try_fdr_film_silu(h, &self.step_gamma, &self.bias)? {
            return Ok(out);
        }
        self.apply_ref(h)
    }

    pub(crate) fn apply_ref(&self, h: &Tensor) -> Result<Tensor> {
        let (dt, c) = (h.dtype(), self.step_gamma.numel());
        let (h_f32, g_f32, b_f32) = (
            super::to_f32(h.clone())?,
            super::to_f32(self.step_gamma.clone())?,
            super::to_f32(self.bias.clone())?,
        );
        let scale = g_f32.tanh()?.add_scalar(1.0)?.reshape([1, c, 1, 1])?;
        let out = h_f32.mul(&scale)?.add(&b_f32.reshape([1, c, 1, 1])?)?.silu()?;
        if dt == DType::F32 { Ok(out) } else { Ok(out.to_dtype(dt)?) }
    }
}

impl Module for FdrStepFilm {
    fn visit_tensors(&self, f: &mut dyn FnMut(&str, &Tensor, TensorKind)) {
        f("step_gamma", &self.step_gamma, TensorKind::Parameter);
        f("bias", &self.bias, TensorKind::Parameter);
    }
}

fn normalized_bins(reg_max: usize) -> Result<Tensor> {
    let data: Vec<f32> = (0..reg_max).map(|r| r as f32 / (reg_max - 1) as f32).collect();
    Ok(Tensor::from_vec(data, [1, 1, reg_max, 1, 1])?)
}

fn zero_conv1x1(c_in: usize, c_out: usize, bias: bool, init_ctx: &mut LayerInit) -> Result<Conv2d> {
    let conv = init_ctx.conv2d(Conv2dConfig::new(c_in, c_out, 1).bias(bias));
    init::constant_(&conv.weight, 0.0)?;
    if let Some(b) = &conv.bias {
        init::constant_(b, 0.0)?;
    }
    Ok(conv)
}

#[derive(Clone, Copy, PartialEq, Eq)]
struct FoldedDwKey {
    device: Device,
    dtype: DType,
    w_id: TensorId,
    w_ver: u64,
    b_key: Option<(TensorId, u64)>,
    g_id: TensorId,
    g_ver: u64,
    s_id: TensorId,
    s_ver: u64,
}

type FoldedDwEntry = (FoldedDwKey, Option<(Tensor, Tensor)>);
// Box, optional class and IoU logits, and the intermediate boxes for auxiliary loss.
type RefinedLogits = (Tensor, Option<Tensor>, Option<Tensor>, Vec<Tensor>);

/// Weight-shared Looped Fine-Grained Distribution Refinement adapter attached to [`super::LazyAlignHead`].
///
/// Tensor names under `head.fdr.*`:
/// `in_proj.{weight,bias}`, optional `cls_proj.weight`, optional `edge_in.weight`, optional `edge_proj.weight`,
/// `dw_conv.{weight,bias}`, `step{k}.{step_gamma,bias}`, `box_delta.{weight,bias}`, `cls_delta.{weight,bias}`,
/// optional `iou_delta.{weight,bias}`.
pub struct LoopedFdrHead {
    /// Feature + localization-summary projection `Conv1×1(c_box + 8 → c_box)`.
    pub in_proj: Conv2d,
    /// Optional zero-initialized bias-free classification-context projection `Conv1×1(c_cls → c_box)`.
    pub cls_proj: Option<Conv2d>,
    /// Optional bias-free box-feature compression `Conv1×1(c_box → c_edge)` for 4-edge bilinear sampling.
    pub edge_in: Option<Conv2d>,
    /// Optional zero-initialized bias-free 4-edge sampled feature projection `Conv1×1(4·c_edge → c_box)`.
    pub edge_proj: Option<Conv2d>,
    /// Local spatial context `Conv3×3_dw(c_box → c_box, groups = c_box)`.
    pub dw_conv: Conv2d,
    /// Per-iteration learned FiLM modulation (`loops` entries).
    pub steps: ModuleList<FdrStepFilm>,
    /// Zero-initialized residual DFL logit refinement `Conv1×1(c_box → 4·reg_max)`.
    pub box_delta: Conv2d,
    /// Zero-initialized residual class calibration delta `Conv1×1(c_box → num_classes)`.
    pub cls_delta: Conv2d,
    /// Optional zero-initialized residual IoU calibration delta `Conv1×1(c_box → 1)`.
    pub iou_delta: Option<Conv2d>,
    /// Box branch hidden width.
    pub c_box: usize,
    /// Classification branch hidden width (`0` when `cls_proj` is `None`).
    pub c_cls: usize,
    /// Compressed edge feature width (`(c_box / 4).max(8)` when `edge_in` is `Some`, else `0`).
    pub c_edge: usize,
    /// DFL bins per side.
    pub reg_max: usize,
    /// Number of detection classes.
    pub num_classes: usize,
    /// Number of refinement iterations (`>= 1`).
    pub loops: usize,
    /// Cached `[1, 1, reg_max, 1, 1]` normalized bin coordinates on the active device (not a saved buffer).
    bins_cache: RwLock<Tensor>,
    /// Inference-only cache of `Option<(w_eff, b_eff)>` folding `steps[k]` FiLM into `dw_conv` (`None` when
    /// folding into `F16` would overflow `f16::MAX` on finite source weights; not saved).
    dw_folded_cache: RwLock<Vec<Option<FoldedDwEntry>>>,
    /// Weights of the fused GPU step in the layouts its convolutions read (not saved).
    fused_cache: RwLock<Option<Arc<FusedWeights>>>,
}

impl LoopedFdrHead {
    /// Compressed edge-feature width for `fdr_edge_sample` (`(c_box / 4).max(8)` → `8` on n/s, `16` on l/x).
    #[inline]
    pub const fn edge_channels(c_box: usize) -> usize {
        let q = c_box / 4;
        if q > 8 { q } else { 8 }
    }

    /// Build a zero-output-initialized weight-shared `LoopedFdrHead` (without `cls_proj` or `edge_sample`).
    pub fn new(
        c_box: usize,
        reg_max: usize,
        num_classes: usize,
        loops: usize,
        iou_head: bool,
        init_ctx: &mut Init,
    ) -> Result<Self> {
        Self::new_with_options(c_box, 0, reg_max, num_classes, loops, iou_head, false, false, init_ctx)
    }

    /// Build a zero-output-initialized weight-shared `LoopedFdrHead`, optionally attaching zero-initialized
    /// bias-free `cls_proj: Conv1×1(c_cls → c_box)` when `fdr_cls_ctx == true`.
    #[allow(clippy::too_many_arguments)]
    pub fn new_with_cls_ctx(
        c_box: usize,
        c_cls: usize,
        reg_max: usize,
        num_classes: usize,
        loops: usize,
        iou_head: bool,
        fdr_cls_ctx: bool,
        init_ctx: &mut Init,
    ) -> Result<Self> {
        Self::new_with_options(
            c_box,
            c_cls,
            reg_max,
            num_classes,
            loops,
            iou_head,
            fdr_cls_ctx,
            false,
            init_ctx,
        )
    }

    /// Build a zero-output-initialized weight-shared `LoopedFdrHead` with optional classification-feature
    /// context (`fdr_cls_ctx`) and differentiable 4-edge bilinear feature sampling (`fdr_edge_sample`).
    #[allow(clippy::too_many_arguments)]
    pub fn new_with_options(
        c_box: usize,
        c_cls: usize,
        reg_max: usize,
        num_classes: usize,
        loops: usize,
        iou_head: bool,
        fdr_cls_ctx: bool,
        fdr_edge_sample: bool,
        init_ctx: &mut Init,
    ) -> Result<Self> {
        Self::build(
            c_box,
            c_cls,
            reg_max,
            num_classes,
            loops,
            iou_head,
            fdr_cls_ctx,
            fdr_edge_sample,
            &mut init_ctx.layers(),
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn build(
        c_box: usize,
        c_cls: usize,
        reg_max: usize,
        num_classes: usize,
        loops: usize,
        iou_head: bool,
        fdr_cls_ctx: bool,
        fdr_edge_sample: bool,
        init_ctx: &mut LayerInit,
    ) -> Result<Self> {
        if loops == 0 {
            return Err(Error::Invalid("LoopedFdrHead::new: loops must be >= 1".into()));
        }
        if reg_max < 2 {
            return Err(Error::Invalid(format!("LoopedFdrHead::new: reg_max must be >= 2, got {reg_max}")));
        }
        if fdr_cls_ctx && c_cls == 0 {
            return Err(Error::Invalid("LoopedFdrHead::new_with_cls_ctx: c_cls must be > 0".into()));
        }
        let in_proj = init_ctx.conv2d(Conv2dConfig::new(c_box + 8, c_box, 1));
        let dw_conv = init_ctx.conv2d(Conv2dConfig::new(c_box, c_box, 3).groups(c_box));
        let steps = ModuleList::with_prefix("step", (0..loops).map(|_| FdrStepFilm::new(c_box)).collect());
        let box_delta = zero_conv1x1(c_box, 4 * reg_max, true, init_ctx)?;
        let cls_delta = zero_conv1x1(c_box, num_classes, true, init_ctx)?;
        let iou_delta = iou_head.then(|| zero_conv1x1(c_box, 1, true, init_ctx)).transpose()?;
        // Allocate optional `cls_proj` after base FDR weights so enabling `fdr_cls_ctx` leaves base RNG identical.
        let cls_proj = fdr_cls_ctx.then(|| zero_conv1x1(c_cls, c_box, false, init_ctx)).transpose()?;
        // Allocate optional `edge_in` / `edge_proj` after `cls_proj` so enabling `fdr_edge_sample` leaves
        // base + `cls_proj` RNG identical, with zero-initialized `edge_proj` for exact step-0 identity.
        let c_edge = if fdr_edge_sample { Self::edge_channels(c_box) } else { 0 };
        let edge_in =
            fdr_edge_sample.then(|| init_ctx.conv2d(Conv2dConfig::new(c_box, c_edge, 1).bias(false)));
        let edge_proj =
            fdr_edge_sample.then(|| zero_conv1x1(4 * c_edge, c_box, false, init_ctx)).transpose()?;
        let bins_cache = RwLock::new(normalized_bins(reg_max)?);
        let dw_folded_cache = RwLock::new(vec![None; loops]);
        Ok(Self {
            in_proj,
            cls_proj,
            edge_in,
            edge_proj,
            dw_conv,
            steps,
            box_delta,
            cls_delta,
            iou_delta,
            c_box,
            c_cls: if fdr_cls_ctx { c_cls } else { 0 },
            c_edge,
            reg_max,
            num_classes,
            loops,
            bins_cache,
            dw_folded_cache,
            fused_cache: RwLock::new(None),
        })
    }

    /// Pre-project `feat_cls [B, c_cls, H, W]` once per pyramid level via `cls_proj` when enabled.
    pub(crate) fn project_cls_ctx(&self, feat_cls: Option<&Tensor>) -> Result<Option<Tensor>> {
        match (&self.cls_proj, feat_cls) {
            (Some(cp), Some(fc)) => Ok(Some(cp.forward(fc)?)),
            _ => Ok(None),
        }
    }

    /// Pre-compress `feat_box [B, c_box, H, W]` once per pyramid level via `edge_in` when enabled.
    pub(crate) fn project_edge_feat(&self, feat_box: &Tensor) -> Result<Option<Tensor>> {
        match &self.edge_in {
            Some(ei) => Ok(Some(ei.forward(feat_box)?)),
            None => Ok(None),
        }
    }

    pub(crate) fn bins_on(&self, dev: Device) -> Result<Tensor> {
        {
            let guard = self.bins_cache.read().expect("bins_cache lock");
            if guard.device() == dev {
                return Ok(guard.clone());
            }
        }
        let _g = no_grad();
        let fresh = normalized_bins(self.reg_max)?.to_device(dev)?;
        let mut guard = self.bins_cache.write().expect("bins_cache lock");
        *guard = fresh.clone();
        Ok(fresh)
    }

    /// Return cached `Some((w_eff, b_eff))` folding `steps[k]` (`1 + tanh(step_gamma)` scale + `bias` shift)
    /// into `dw_conv` on `(dev, dt)` for inference (`!is_grad_enabled()`), recomputing automatically
    /// whenever any underlying parameter tensor or its storage version changes.
    ///
    /// Returns `Ok(None)` when `dt == DType::F16` and folding would overflow finite source weights/biases
    /// past `f16::MAX` (65504.0), so callers fall back cleanly to unfused `dw_conv` + `F32` FiLM.
    pub(crate) fn folded_dw(&self, k: usize, dev: Device, dt: DType) -> Result<Option<(Tensor, Tensor)>> {
        let step = &self.steps.items()[k];
        let key = FoldedDwKey {
            device: dev,
            dtype: dt,
            w_id: self.dw_conv.weight.id(),
            w_ver: self.dw_conv.weight.storage_version(),
            b_key: self.dw_conv.bias.as_ref().map(|b| (b.id(), b.storage_version())),
            g_id: step.step_gamma.id(),
            g_ver: step.step_gamma.storage_version(),
            s_id: step.bias.id(),
            s_ver: step.bias.storage_version(),
        };
        {
            let guard = self.dw_folded_cache.read().expect("dw_folded_cache lock");
            if let Some(Some((cached_key, val))) = guard.get(k)
                && *cached_key == key
            {
                return Ok(val.clone());
            }
        }
        let folded: Option<(Tensor, Tensor)> = {
            let _g = no_grad();
            folo_core::with_autocast(false, || -> Result<Option<(Tensor, Tensor)>> {
                if cfg!(target_arch = "wasm32") && !dev.is_cpu() && dt == DType::F16 {
                    return Ok(None);
                }
                let to_dev_f32 = |t: &Tensor| -> Result<Tensor> {
                    let t = if t.device() == dev { t.clone() } else { t.to_device(dev)? };
                    if t.dtype() == DType::F32 { Ok(t) } else { Ok(t.to_dtype(DType::F32)?) }
                };
                let w_f32 = to_dev_f32(&self.dw_conv.weight)?;
                let g_f32 = to_dev_f32(&step.step_gamma)?;
                let s_f32 = to_dev_f32(&step.bias)?;
                let c = self.c_box;
                let scale = g_f32.tanh()?.add_scalar(1.0)?;
                let w_scaled = w_f32.mul(&scale.reshape([c, 1, 1, 1])?)?;
                let b_src_f32 = self.dw_conv.bias.as_ref().map(to_dev_f32).transpose()?;
                let b_scaled = match &b_src_f32 {
                    Some(b) => b.mul(&scale)?.add(&s_f32)?,
                    None => s_f32.clone(),
                };
                if dt == DType::F32 {
                    return Ok(Some((w_scaled, b_scaled)));
                }
                if dt == DType::F16 {
                    const F16_MAX: f32 = 65_504.0;
                    let host_f32 = |t: &Tensor| -> Result<Vec<f32>> {
                        let c = if t.device().is_cpu() { t.clone() } else { t.to_device(Device::Cpu)? };
                        Ok(c.to_vec::<f32>()?)
                    };
                    let (ws, wf) = (host_f32(&w_f32)?, host_f32(&w_scaled)?);
                    let w_over = ws
                        .iter()
                        .zip(&wf)
                        .any(|(&s, &f)| s.is_finite() && (!f.is_finite() || f.abs() > F16_MAX));
                    if w_over {
                        return Ok(None);
                    }
                    let (ss, bf) = (host_f32(&s_f32)?, host_f32(&b_scaled)?);
                    let bs = b_src_f32.as_ref().map(host_f32).transpose()?;
                    let b_over = bf.iter().enumerate().any(|(i, &f)| {
                        let src_fin = ss[i].is_finite() && bs.as_ref().is_none_or(|v| v[i].is_finite());
                        src_fin && (!f.is_finite() || f.abs() > F16_MAX)
                    });
                    if b_over {
                        return Ok(None);
                    }
                }
                Ok(Some((w_scaled.to_dtype(dt)?, b_scaled.to_dtype(dt)?)))
            })?
        };
        let mut guard = self.dw_folded_cache.write().expect("dw_folded_cache lock");
        if let Some(Some((cached_key, existing))) = guard.get(k)
            && *cached_key == key
        {
            return Ok(existing.clone());
        }
        if guard.len() <= k {
            guard.resize(k + 1, None);
        }
        guard[k] = Some((key, folded.clone()));
        Ok(folded)
    }

    /// Compute step `k`'s post-FiLM/SiLU hidden state `[B, c_box, H, W]` with optional pre-projected
    /// `cls_ctx = cls_proj(feat_cls)` (`[B, c_box, H, W]`) and optional pre-compressed
    /// `edge_feat = edge_in(feat_box)` (`[B, c_edge, H, W]`).
    pub(crate) fn step_hidden_with_ctx(
        &self,
        k: usize,
        feat_box: &Tensor,
        box_logits: &Tensor,
        cls_ctx: Option<&Tensor>,
        edge_feat: Option<&Tensor>,
    ) -> Result<Tensor> {
        if let (Some(edge), false) = (edge_feat, is_grad_enabled())
            && let Some(h) = self.fused_hidden(k, StepFeats { feat_box, edge, cls_ctx }, box_logits)?
        {
            return Ok(h);
        }
        self.step_hidden_separate(k, feat_box, box_logits, cls_ctx, edge_feat)
    }

    /// [`Self::step_hidden_with_ctx`] op by op: the CPU path, and the reference for the fused GPU step.
    fn step_hidden_separate(
        &self,
        k: usize,
        feat_box: &Tensor,
        box_logits: &Tensor,
        cls_ctx: Option<&Tensor>,
        edge_feat: Option<&Tensor>,
    ) -> Result<Tensor> {
        let feat_dt = feat_box.dtype();
        // Keep sampling distances in F32 so F16 native inference/AMP matches ONNX F16 coordinates exactly
        // without pre-rounding normalized offsets before scaling by `(reg_max - 1)`.
        let need_f32_off = edge_feat.is_some() && self.edge_proj.is_some() && feat_dt != DType::F32;
        let sum_dt = if need_f32_off { DType::F32 } else { feat_dt };
        let summary_raw = if let Some(s) = fdr_summary_canonical(box_logits, self.reg_max, sum_dt)? {
            s
        } else {
            let bins = self.bins_on(box_logits.device())?;
            let s = fdr_summary_ref(box_logits, self.reg_max, &bins)?;
            if s.dtype() == sum_dt { s } else { s.to_dtype(sum_dt)? }
        };
        let sampled_edge = match (edge_feat, &self.edge_proj) {
            (Some(ef), Some(_)) => Some(fdr_edge_sample_scaled(ef, &summary_raw, (self.reg_max - 1) as f32)?),
            _ => None,
        };
        let summary =
            if summary_raw.dtype() == feat_dt { summary_raw } else { summary_raw.to_dtype(feat_dt)? };
        let has_extra = cls_ctx.is_some() || sampled_edge.is_some();
        let finish_pre_silu = |mut pre: Tensor| -> Result<Tensor> {
            if let Some(cc) = cls_ctx {
                let cc = super::to_dtype_if_needed(cc.clone(), pre.dtype())?;
                pre = pre.add(&cc)?;
            }
            if let (Some(se), Some(ep)) = (&sampled_edge, &self.edge_proj) {
                pre = Self::apply_delta(ep, se, &pre)?;
            }
            Ok(pre.silu()?)
        };
        if !is_grad_enabled() && folo_core::autocast_dtype().is_none() {
            let p_in = self.in_proj.config().params();
            let h = if feat_box.dtype() == self.in_proj.weight.dtype() && summary.dtype() == feat_dt {
                let pre = Tensor::conv2d_act_cat(
                    &[feat_box, &summary],
                    &self.in_proj.weight,
                    self.in_proj.bias.as_ref(),
                    &p_in,
                    (!has_extra).then_some(UnaryOp::Silu),
                )?;
                if has_extra { finish_pre_silu(pre)? } else { pre }
            } else {
                let inp = Tensor::cat(&[feat_box, &summary], 1)?;
                finish_pre_silu(self.in_proj.forward(&inp)?)?
            };
            if let Some((w_eff, b_eff)) = self.folded_dw(k, h.device(), h.dtype())? {
                let p_dw = self.dw_conv.config().params();
                return Ok(h.conv2d_act(&w_eff, Some(&b_eff), &p_dw, Some(UnaryOp::Silu))?);
            }
            let h = self.dw_conv.forward(&h)?;
            return self.steps.items()[k].apply(&h);
        }
        let inp = Tensor::cat(&[feat_box, &summary], 1)?;
        let h = finish_pre_silu(self.in_proj.forward(&inp)?)?;
        let h = self.dw_conv.forward(&h)?;
        self.steps.items()[k].apply(&h)
    }

    /// Compute step `k`'s post-FiLM/SiLU hidden state `[B, c_box, H, W]` without classification or edge context.
    #[cfg(test)]
    pub(crate) fn step_hidden(&self, k: usize, feat_box: &Tensor, box_logits: &Tensor) -> Result<Tensor> {
        self.step_hidden_with_ctx(k, feat_box, box_logits, None, None)
    }

    fn add_delta(base: &Tensor, delta: Tensor) -> Result<Tensor> {
        let d = if delta.dtype() == base.dtype() { delta } else { delta.to_dtype(base.dtype())? };
        Ok(base.add(&d)?)
    }

    /// Compute `base + conv(h)`, fusing the residual add into `conv2d_add` during non-autocast inference.
    pub(crate) fn apply_delta(conv: &Conv2d, h: &Tensor, base: &Tensor) -> Result<Tensor> {
        if !is_grad_enabled()
            && folo_core::autocast_dtype().is_none()
            && h.dtype() == conv.weight.dtype()
            && base.dtype() == h.dtype()
            && base.is_contiguous()
            && base.layout().offset() == 0
        {
            return Ok(h.conv2d_add(&conv.weight, conv.bias.as_ref(), base, &conv.config().params())?);
        }
        Self::add_delta(base, conv.forward(h)?)
    }

    /// Refine one pyramid level's `(box_logits, cls_logits, iou_logits)` across `self.loops` weight-shared
    /// iterations without classification-branch feature injection.
    pub fn refine_level(
        &self,
        feat_box: &Tensor,
        box_logits: Tensor,
        cls_logits: Tensor,
        iou_logits: Option<Tensor>,
        record_aux: bool,
    ) -> Result<(Tensor, Tensor, Option<Tensor>, Vec<Tensor>)> {
        self.refine_level_with_cls_feat(feat_box, None, box_logits, cls_logits, iou_logits, record_aux)
    }

    fn refine_loop(
        &self,
        feat_box: &Tensor,
        feat_cls: Option<&Tensor>,
        box_logits: Tensor,
        cls_logits: Option<Tensor>,
        iou_logits: Option<Tensor>,
        record_aux: bool,
    ) -> Result<RefinedLogits> {
        let edge_feat = self.project_edge_feat(feat_box)?;
        let logits = (box_logits, cls_logits, iou_logits);
        self.refine_from_edges(feat_box, edge_feat.as_ref(), feat_cls, logits, record_aux)
    }

    /// The refinement loop on `(box, class, IoU)` logits with `edge_feat = edge_in(feat_box)` already computed.
    pub(super) fn refine_from_edges(
        &self,
        feat_box: &Tensor,
        edge_feat: Option<&Tensor>,
        feat_cls: Option<&Tensor>,
        (mut box_logits, mut cls_logits, mut iou_logits): (Tensor, Option<Tensor>, Option<Tensor>),
        record_aux: bool,
    ) -> Result<RefinedLogits> {
        let cls_ctx = self.project_cls_ctx(feat_cls)?;
        let mut aux = Vec::with_capacity(if record_aux { self.loops } else { 0 });
        for k in 0..self.loops {
            if record_aux {
                aux.push(box_logits.clone());
            }
            if let Some(edge) = edge_feat {
                let feats = StepFeats { feat_box, edge, cls_ctx: cls_ctx.as_ref() };
                let logits = StepLogits { boxes: box_logits, cls: cls_logits, iou: iou_logits };
                let (fused, StepLogits { boxes, cls, iou }) = match self.fused_step(k, feats, logits)? {
                    Ok(refined) => (true, refined),
                    Err(unchanged) => (false, unchanged),
                };
                (box_logits, cls_logits, iou_logits) = (boxes, cls, iou);
                if fused {
                    continue;
                }
            }
            let h = self.step_hidden_separate(k, feat_box, &box_logits, cls_ctx.as_ref(), edge_feat)?;
            box_logits = Self::apply_delta(&self.box_delta, &h, &box_logits)?;
            if let Some(cls_cur) = cls_logits.take() {
                cls_logits = Some(Self::apply_delta(&self.cls_delta, &h, &cls_cur)?);
            }
            if let Some(iou_m) = &self.iou_delta
                && let Some(iou_cur) = iou_logits.take()
            {
                iou_logits = Some(Self::apply_delta(iou_m, &h, &iou_cur)?);
            }
        }
        Ok((box_logits, cls_logits, iou_logits, aux))
    }

    /// Refine one pyramid level's `(box_logits, cls_logits, iou_logits)` across `self.loops` weight-shared
    /// iterations, optionally injecting `cls_proj(feat_cls)` into `step_hidden`.
    pub fn refine_level_with_cls_feat(
        &self,
        feat_box: &Tensor,
        feat_cls: Option<&Tensor>,
        box_logits: Tensor,
        cls_logits: Tensor,
        iou_logits: Option<Tensor>,
        record_aux: bool,
    ) -> Result<(Tensor, Tensor, Option<Tensor>, Vec<Tensor>)> {
        let (b, c, i, aux) =
            self.refine_loop(feat_box, feat_cls, box_logits, Some(cls_logits), iou_logits, record_aux)?;
        Ok((b, c.expect("cls_logits supplied"), i, aux))
    }

    /// Refine only `(box_logits, iou_logits)` without classification-branch feature injection.
    pub fn refine_box_only(
        &self,
        feat_box: &Tensor,
        box_logits: Tensor,
        iou_logits: Option<Tensor>,
    ) -> Result<(Tensor, Option<Tensor>)> {
        self.refine_box_only_with_cls_feat(feat_box, None, box_logits, iou_logits)
    }

    /// Refine only `(box_logits, iou_logits)` (used by the `o2o` branch), optionally injecting
    /// `cls_proj(feat_cls)` into `step_hidden`.
    pub fn refine_box_only_with_cls_feat(
        &self,
        feat_box: &Tensor,
        feat_cls: Option<&Tensor>,
        box_logits: Tensor,
        iou_logits: Option<Tensor>,
    ) -> Result<(Tensor, Option<Tensor>)> {
        let (b, _, i, _) = self.refine_loop(feat_box, feat_cls, box_logits, None, iou_logits, false)?;
        Ok((b, i))
    }
}

folo_nn::impl_module_children!(LoopedFdrHead =>
    in_proj, (opt cls_proj), (opt edge_in), (opt edge_proj), dw_conv, (flat steps), box_delta, cls_delta, (opt iou_delta),
);

/// Seed the FDR head with nontrivial test weights.
#[cfg(test)]
pub(super) fn randomize_fdr(
    fdr: &LoopedFdrHead,
    delta_hi: f32,
    gamma_hi: f32,
    bias_hi: f32,
    rng: &mut folo_core::rng::Rng,
) {
    use crate::test_util::copy_uniform;
    if let Some(cp) = &fdr.cls_proj {
        copy_uniform(&cp.weight, -delta_hi, delta_hi, rng);
    }
    for conv in [Some(&fdr.box_delta), Some(&fdr.cls_delta), fdr.iou_delta.as_ref()].into_iter().flatten() {
        copy_uniform(&conv.weight, -delta_hi, delta_hi, rng);
        if let Some(b) = &conv.bias {
            copy_uniform(b, -delta_hi, delta_hi, rng);
        }
    }
    for s in fdr.steps.items() {
        copy_uniform(&s.step_gamma, -gamma_hi, gamma_hi, rng);
        copy_uniform(&s.bias, -bias_hi, bias_hi, rng);
    }
    if let Some(ep) = &fdr.edge_proj {
        copy_uniform(&ep.weight, -delta_hi, delta_hi, rng);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_util::{
        assert_all_params_finite_nonzero, assert_tensors_close, copy_uniform, f32v, hardware_gpu,
    };
    use folo_core::rng::Rng;
    use folo_core::testing::{GradCheck, grad_check_with};

    fn weighted_mean3(
        bx: &Tensor,
        cx: &Tensor,
        ix: &Tensor,
        wb: &Tensor,
        wc: &Tensor,
        wi: &Tensor,
    ) -> folo_core::Result<Tensor> {
        bx.mul(wb)?.mean_all()?.add(&cx.mul(wc)?.mean_all()?)?.add(&ix.mul(wi)?.mean_all()?)
    }

    #[test]
    fn looped_fdr_zero_init_identity_and_param_budget() {
        let mut rng = Rng::seed(17);
        let fdr = LoopedFdrHead::new(32, 16, 80, 1, true, &mut Init::new(&mut rng)).unwrap();
        assert!(fdr.num_parameters() < 18_000, "fdr params = {}", fdr.num_parameters());
        assert_eq!(fdr.num_parameters(), 6_481);

        let fdr_ctx =
            LoopedFdrHead::new_with_cls_ctx(32, 64, 16, 80, 1, true, true, &mut Init::new(&mut rng)).unwrap();
        assert_eq!(fdr_ctx.num_parameters(), 6_481 + 64 * 32);

        let feat = Tensor::rand_uniform([2, 32, 4, 4], -1.0, 1.0, &mut rng);
        let feat_cls = Tensor::rand_uniform([2, 64, 4, 4], -1.0, 1.0, &mut rng);
        let bx0 = Tensor::rand_uniform([2, 64, 4, 4], -2.0, 2.0, &mut rng);
        let cx0 = Tensor::rand_uniform([2, 80, 4, 4], -2.0, 2.0, &mut rng);
        let ix0 = Tensor::rand_uniform([2, 1, 4, 4], -1.0, 1.0, &mut rng);
        let (bx0_v, cx0_v, ix0_v) = (f32v(&bx0), f32v(&cx0), f32v(&ix0));

        let (bx1, cx1, ix1, aux) =
            fdr.refine_level(&feat, bx0.clone(), cx0.clone(), Some(ix0.clone()), true).unwrap();
        assert_eq!(aux.len(), 1);
        assert_eq!(
            (f32v(&bx1), f32v(&cx1), f32v(&ix1.unwrap()), f32v(&aux[0])),
            (bx0_v.clone(), cx0_v.clone(), ix0_v.clone(), bx0_v.clone())
        );

        let (bx2, cx2, ix2, _) =
            fdr_ctx.refine_level_with_cls_feat(&feat, Some(&feat_cls), bx0, cx0, Some(ix0), false).unwrap();
        assert_eq!((f32v(&bx2), f32v(&cx2), f32v(&ix2.unwrap())), (bx0_v, cx0_v, ix0_v));
    }

    #[test]
    fn looped_fdr_finite_difference_grad_check() {
        let mut rng = Rng::seed(29);
        let fdr =
            LoopedFdrHead::new_with_cls_ctx(4, 6, 4, 3, 2, true, true, &mut Init::new(&mut rng)).unwrap();
        randomize_fdr(&fdr, 0.35, 0.4, 0.2, &mut rng);

        let feat = Tensor::rand_uniform([1, 4, 3, 3], -0.8, 0.8, &mut rng);
        let feat_cls = Tensor::rand_uniform([1, 6, 3, 3], -0.8, 0.8, &mut rng);
        let bx0 = Tensor::rand_uniform([1, 16, 3, 3], -1.2, 1.2, &mut rng);
        let cx0 = Tensor::rand_uniform([1, 3, 3, 3], -1.0, 1.0, &mut rng);
        let ix0 = Tensor::rand_uniform([1, 1, 3, 3], -0.8, 0.8, &mut rng);
        let (wb, wc, wi) = (
            Tensor::randn([1, 16, 3, 3], 0.0, 0.3, &mut rng),
            Tensor::randn([1, 3, 3, 3], 0.0, 0.3, &mut rng),
            Tensor::randn([1, 1, 3, 3], 0.0, 0.3, &mut rng),
        );
        let opts = GradCheck { eps: 5e-3, atol: 3e-3, rtol: 2e-2, max_checks: 32, seed: 31 };
        grad_check_with(
            |v| {
                let (bx, cx, ix, _) = fdr
                    .refine_level_with_cls_feat(
                        &v[0],
                        Some(&v[4]),
                        v[1].clone(),
                        v[2].clone(),
                        Some(v[3].clone()),
                        false,
                    )
                    .map_err(|e| folo_core::Error::Autograd(e.to_string()))?;
                weighted_mean3(&bx, &cx, &ix.unwrap(), &wb, &wc, &wi)
            },
            &[feat.clone(), bx0.clone(), cx0.clone(), ix0.clone(), feat_cls.clone()],
            &opts,
        )
        .unwrap();

        let (bx, cx, ix, aux) =
            fdr.refine_level_with_cls_feat(&feat, Some(&feat_cls), bx0, cx0, Some(ix0), true).unwrap();
        assert_eq!(aux.len(), 2);
        let loss = weighted_mean3(&bx, &cx, &ix.unwrap(), &wb, &wc, &wi).unwrap();
        assert_all_params_finite_nonzero(&fdr, &loss.backward().unwrap(), 1e-7);
    }

    #[test]
    fn fdr_summary_cpu_gpu_parity_and_folded_dw_cache_invalidation() {
        let mut rng = Rng::seed(3031);
        for &(b, rm, h, w) in &[(2usize, 16usize, 5usize, 7usize), (1, 4, 3, 4), (1, 36, 2, 5)] {
            let mut data: Vec<f32> = (0..b * 4 * rm * h * w).map(|_| rng.uniform(-7.0, 7.0)).collect();
            let hw = h * w;
            if rm == 4 {
                (data[hw], data[4 * hw], data[5 * hw], data[8 * hw + 2]) =
                    (f32::NEG_INFINITY, 500.0, -500.0, f32::NAN);
            }
            let x = Tensor::from_vec(data, [b, 4 * rm, h, w]).unwrap();
            let bins =
                Tensor::from_vec((0..rm).map(|r| r as f32 / (rm - 1) as f32).collect(), [1, 1, rm, 1, 1])
                    .unwrap();
            let want = f32v(&fdr_summary_ref(&x, rm, &bins).unwrap());
            let got = {
                let _g = no_grad();
                f32v(&fdr_summary(&x, rm, &bins).unwrap())
            };
            for (i, (&g, &w)) in got.iter().zip(&want).enumerate() {
                assert!(
                    (g.is_nan() && w.is_nan()) || (g - w).abs() <= 1e-5,
                    "cpu fdr_summary rm={rm} i={i}: got {g} want {w}"
                );
            }
        }

        let mut fdr = LoopedFdrHead::new(16, 16, 5, 2, true, &mut Init::new(&mut rng)).unwrap();
        randomize_fdr(&fdr, 0.25, 0.5, 0.2, &mut rng);
        let feat = Tensor::rand_uniform([2, 16, 4, 5], -1.0, 1.0, &mut rng);
        let bx0 = Tensor::rand_uniform([2, 64, 4, 5], -2.0, 2.0, &mut rng);
        let cx0 = Tensor::rand_uniform([2, 5, 4, 5], -1.0, 1.0, &mut rng);
        let ix0 = Tensor::rand_uniform([2, 1, 4, 5], -1.0, 1.0, &mut rng);
        let (bx_ref, cx_ref, ix_ref, _) =
            fdr.refine_level(&feat, bx0.clone(), cx0.clone(), Some(ix0.clone()), false).unwrap();
        let refine_inf = |fdr: &LoopedFdrHead, f: &Tensor, b: &Tensor, c: &Tensor, i: &Tensor| {
            let _g = no_grad();
            fdr.refine_level(f, b.clone(), c.clone(), Some(i.clone()), false).unwrap()
        };
        let (bx_inf, cx_inf, ix_inf, _) = refine_inf(&fdr, &feat, &bx0, &cx0, &ix0);
        for (tag, a, b) in [
            ("box", &bx_inf, &bx_ref),
            ("cls", &cx_inf, &cx_ref),
            ("iou", ix_inf.as_ref().unwrap(), ix_ref.as_ref().unwrap()),
        ] {
            assert_tensors_close(a, b, 1e-4, &format!("fdr folded {tag}"));
        }
        let (w0, b0) = fdr.folded_dw(0, Device::Cpu, DType::F32).unwrap().unwrap();
        let (w1, b1) = fdr.folded_dw(0, Device::Cpu, DType::F32).unwrap().unwrap();
        assert_eq!((w0.id(), b0.id()), (w1.id(), b1.id()));
        copy_uniform(&fdr.steps.items()[0].step_gamma, -0.6, 0.6, &mut rng);
        let (w2, _) = fdr.folded_dw(0, Device::Cpu, DType::F32).unwrap().unwrap();
        assert_ne!(w0.id(), w2.id(), "step_gamma mutation must invalidate folded_dw cache");
        copy_uniform(&fdr.dw_conv.weight, -0.4, 0.4, &mut rng);
        let (w3, _) = fdr.folded_dw(0, Device::Cpu, DType::F32).unwrap().unwrap();
        assert_ne!(w2.id(), w3.id(), "dw_conv.weight mutation must invalidate folded_dw cache");
        copy_uniform(&fdr.steps.items()[0].bias, -0.3, 0.3, &mut rng);
        let (_, b4) = fdr.folded_dw(0, Device::Cpu, DType::F32).unwrap().unwrap();
        assert_ne!(b0.id(), b4.id(), "step.bias mutation must invalidate folded_dw cache");

        {
            let _g = no_grad();
            let zero_bins = Tensor::zeros([1, 1, 16, 1, 1]);
            let s_zero = f32v(&fdr_summary(&bx0, 16, &zero_bins).unwrap());
            for bi in 0..2 {
                assert!(s_zero[bi * 160..bi * 160 + 80].iter().all(|&v| v == 0.0));
            }
            let bad_box = Tensor::zeros([1, 63, 1, 1]);
            assert!(fdr_summary(&bad_box, 16, &zero_bins).is_err());
            assert!(
                fdr.refine_level(
                    &Tensor::zeros([1, 16, 1, 1]),
                    bad_box,
                    Tensor::zeros([1, 5, 1, 1]),
                    None,
                    false
                )
                .is_err()
            );
        }

        let mut fdr_ov = LoopedFdrHead::new(4, 4, 2, 1, false, &mut Init::new(&mut rng)).unwrap();
        for (t, v) in [
            (&fdr_ov.in_proj.weight, 0.0),
            (fdr_ov.in_proj.bias.as_ref().unwrap(), 0.001),
            (&fdr_ov.dw_conv.weight, 40_000.0),
            (fdr_ov.dw_conv.bias.as_ref().unwrap(), 0.0),
            (&fdr_ov.steps.items()[0].step_gamma, 1.0),
            (&fdr_ov.steps.items()[0].bias, 0.0),
        ] {
            init::constant_(t, v).unwrap();
        }
        assert!(fdr_ov.folded_dw(0, Device::Cpu, DType::F16).unwrap().is_none());
        if let Some((dev, ctx)) = hardware_gpu()
            && ctx.caps().shader_f16
        {
            fdr_ov.to_device(dev).unwrap();
            fdr_ov.to_dtype(DType::F16).unwrap();
            assert!(fdr_ov.folded_dw(0, dev, DType::F16).unwrap().is_none());
            let f_in =
                Tensor::full([1, 4, 3, 3], 0.001).to_device(dev).unwrap().to_dtype(DType::F16).unwrap();
            let b_in = Tensor::zeros([1, 16, 3, 3]).to_device(dev).unwrap().to_dtype(DType::F16).unwrap();
            let got_h = {
                let _g = no_grad();
                fdr_ov.step_hidden(0, &f_in, &b_in).unwrap()
            };
            let ref_h = fdr_ov.step_hidden(0, &f_in, &b_in).unwrap();
            assert!(f32v(&got_h).iter().all(|v| v.is_finite()));
            assert_tensors_close(&got_h, &ref_h, 1e-2, "F16 overflow fallback");
        }

        let (bx_m_ref, _, _, _) =
            fdr.refine_level(&feat, bx0.clone(), cx0.clone(), Some(ix0.clone()), false).unwrap();
        let (bx_m_inf, _, _, _) = refine_inf(&fdr, &feat, &bx0, &cx0, &ix0);
        assert_tensors_close(&bx_m_inf, &bx_m_ref, 1e-4, "post-mutation folded");

        let Some((dev, ctx)) = hardware_gpu() else { return };
        fdr.to_device(dev).unwrap();
        let [fg, bg, cg, ig] = [&feat, &bx0, &cx0, &ix0].map(|t| t.to_device(dev).unwrap());
        let (bx_g, _, _, _) = refine_inf(&fdr, &fg, &bg, &cg, &ig);
        assert_tensors_close(&bx_g, &bx_m_ref, 2e-4, "gpu f32 fdr box");
        if ctx.caps().shader_f16 {
            fdr.to_dtype(DType::F16).unwrap();
            let [fg, bg, cg, ig] = [&fg, &bg, &cg, &ig].map(|t| t.to_dtype(DType::F16).unwrap());
            let (bx_g16, _, _, _) = refine_inf(&fdr, &fg, &bg, &cg, &ig);
            assert_eq!(bx_g16.dtype(), DType::F16);
            assert_tensors_close(&bx_g16, &bx_m_ref, 1e-2, "gpu f16 fdr box");
        }
    }
}
