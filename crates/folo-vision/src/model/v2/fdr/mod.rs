//! Weight-shared Looped Fine-Grained Distribution Refinement Head ([`LoopedFdrHead`]).
//!
//! Inspired by D-FINE (ICLR 2025) Fine-Grained Distribution Refinement and weight-shared looped depth:
//! given coarse step-0 box DFL logits `L^(0) [B, 4·reg_max, H, W]`, class logits `C^(0) [B, nc, H, W]`,
//! optional IoU quality logits `I^(0) [B, 1, H, W]`, the pre-output box feature map `feat_box [B, c_box, H, W]`,
//! and optional classification feature context `feat_cls [B, c_cls, H, W]` (when `fdr_cls_ctx == true`),
//! each refinement iteration `k = 0..loops`:
//! 1. Extracts an 8-channel scale-invariant localization summary `[B, 8, H, W]` from `P^(k) = softmax(L^(k))`:
//!    4 normalized expected edge distances in `[0, 1]` and 4 normalized edge Shannon entropies in `[0, 1]`.
//! 2. Runs a compact weight-shared residual adapter across all pyramid levels and loop steps:
//!    `SiLU(Conv1×1(c_box + 8 → c_box) [+ cls_proj(feat_cls)]) → Conv3×3_dw(c_box) → per-step FiLM → SiLU`,
//!    followed by zero-initialized `1×1` output heads predicting residual logit refinements `ΔL`, `ΔC`,
//!    and optional `ΔI`.
//!
//! Because output deltas (and optional bias-free `cls_proj`) are zero-initialized and weights are shared
//! across pyramid levels and iterations, step 0 reproduces standard FOLO v2 identically. During training,
//! intermediate loop box logits (`L^(0)..L^(K-1)`) are returned for GO-LSD self-distillation
//! ([`crate::loss::go_lsd_loss`]).

mod summary;

use std::sync::RwLock;

use folo_core::{DType, Device, Tensor, TensorId, UnaryOp, is_grad_enabled, no_grad};
use folo_nn::{Conv2d, Conv2dConfig, Error, Forward, Module, ModuleList, Result, TensorKind, init};

use crate::model::blocks::Init;
use summary::{fdr_summary_canonical, fdr_summary_ref};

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
        let dt = h.dtype();
        let c = self.step_gamma.numel();
        let h_f32 = if dt == DType::F32 { h.clone() } else { h.to_dtype(DType::F32)? };
        let g_f32 = if self.step_gamma.dtype() == DType::F32 {
            self.step_gamma.clone()
        } else {
            self.step_gamma.to_dtype(DType::F32)?
        };
        let b_f32 = if self.bias.dtype() == DType::F32 {
            self.bias.clone()
        } else {
            self.bias.to_dtype(DType::F32)?
        };
        let scale = g_f32.tanh()?.add_scalar(1.0)?.reshape([1, c, 1, 1])?;
        let shift = b_f32.reshape([1, c, 1, 1])?;
        let out = h_f32.mul(&scale)?.add(&shift)?.silu()?;
        if dt == DType::F32 { Ok(out) } else { Ok(out.to_dtype(dt)?) }
    }
}

impl Module for FdrStepFilm {
    fn visit_tensors(&self, f: &mut dyn FnMut(&str, &Tensor, TensorKind)) {
        f("step_gamma", &self.step_gamma, TensorKind::Parameter);
        f("bias", &self.bias, TensorKind::Parameter);
    }
}

fn zero_conv1x1(c_in: usize, c_out: usize, bias: bool, rng: &mut folo_core::rng::Rng) -> Result<Conv2d> {
    let conv = Conv2d::new(Conv2dConfig::new(c_in, c_out, 1).bias(bias), rng);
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

/// Weight-shared Looped Fine-Grained Distribution Refinement adapter attached to [`super::LazyAlignHead`].
///
/// Tensor names under `head.fdr.*`:
/// `in_proj.{weight,bias}`, optional `cls_proj.weight`, `dw_conv.{weight,bias}`,
/// `step{k}.{step_gamma,bias}`, `box_delta.{weight,bias}`, `cls_delta.{weight,bias}`,
/// optional `iou_delta.{weight,bias}`.
pub struct LoopedFdrHead {
    /// Feature + localization-summary projection `Conv1×1(c_box + 8 → c_box)`.
    pub in_proj: Conv2d,
    /// Optional zero-initialized bias-free classification-context projection `Conv1×1(c_cls → c_box)`.
    pub cls_proj: Option<Conv2d>,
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
}

impl LoopedFdrHead {
    /// Build a zero-output-initialized weight-shared `LoopedFdrHead` (without `cls_proj`).
    pub fn new(
        c_box: usize,
        reg_max: usize,
        num_classes: usize,
        loops: usize,
        iou_head: bool,
        init_ctx: &mut Init,
    ) -> Result<Self> {
        Self::new_with_cls_ctx(c_box, 0, reg_max, num_classes, loops, iou_head, false, init_ctx)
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
        if loops == 0 {
            return Err(Error::Invalid("LoopedFdrHead::new: loops must be >= 1".into()));
        }
        if reg_max < 2 {
            return Err(Error::Invalid(format!("LoopedFdrHead::new: reg_max must be >= 2, got {reg_max}")));
        }
        if fdr_cls_ctx && c_cls == 0 {
            return Err(Error::Invalid("LoopedFdrHead::new_with_cls_ctx: c_cls must be > 0".into()));
        }
        let in_proj = Conv2d::new(Conv2dConfig::new(c_box + 8, c_box, 1), init_ctx.rng);
        let dw_conv = Conv2d::new(Conv2dConfig::new(c_box, c_box, 3).groups(c_box), init_ctx.rng);
        let steps = ModuleList::with_prefix("step", (0..loops).map(|_| FdrStepFilm::new(c_box)).collect());
        let box_delta = zero_conv1x1(c_box, 4 * reg_max, true, init_ctx.rng)?;
        let cls_delta = zero_conv1x1(c_box, num_classes, true, init_ctx.rng)?;
        let iou_delta = iou_head.then(|| zero_conv1x1(c_box, 1, true, init_ctx.rng)).transpose()?;
        // Allocate optional `cls_proj` after base FDR weights so enabling `fdr_cls_ctx` leaves base RNG identical.
        let cls_proj = fdr_cls_ctx.then(|| zero_conv1x1(c_cls, c_box, false, init_ctx.rng)).transpose()?;
        let bins_data: Vec<f32> = (0..reg_max).map(|r| r as f32 / (reg_max - 1) as f32).collect();
        let bins_cache = RwLock::new(Tensor::from_vec(bins_data, [1, 1, reg_max, 1, 1])?);
        let dw_folded_cache = RwLock::new(vec![None; loops]);
        Ok(Self {
            in_proj,
            cls_proj,
            dw_conv,
            steps,
            box_delta,
            cls_delta,
            iou_delta,
            c_box,
            c_cls: if fdr_cls_ctx { c_cls } else { 0 },
            reg_max,
            num_classes,
            loops,
            bins_cache,
            dw_folded_cache,
        })
    }

    /// Pre-project `feat_cls [B, c_cls, H, W]` once per pyramid level via `cls_proj` when enabled.
    pub(crate) fn project_cls_ctx(&self, feat_cls: Option<&Tensor>) -> Result<Option<Tensor>> {
        match (&self.cls_proj, feat_cls) {
            (Some(cp), Some(fc)) => Ok(Some(cp.forward(fc)?)),
            _ => Ok(None),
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
        let bins_data: Vec<f32> = (0..self.reg_max).map(|r| r as f32 / (self.reg_max - 1) as f32).collect();
        let fresh = Tensor::from_vec(bins_data, [1, 1, self.reg_max, 1, 1])?.to_device(dev)?;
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
    /// `cls_ctx = cls_proj(feat_cls)` (`[B, c_box, H, W]`).
    pub(crate) fn step_hidden_with_cls(
        &self,
        k: usize,
        feat_box: &Tensor,
        box_logits: &Tensor,
        cls_ctx: Option<&Tensor>,
    ) -> Result<Tensor> {
        let feat_dt = feat_box.dtype();
        let add_cls_silu = |pre: Tensor| -> Result<Tensor> {
            match cls_ctx {
                Some(cc) => {
                    let cc = if cc.dtype() == pre.dtype() { cc.clone() } else { cc.to_dtype(pre.dtype())? };
                    Ok(pre.add(&cc)?.silu()?)
                }
                None => Ok(pre.silu()?),
            }
        };
        if !is_grad_enabled() && folo_core::autocast_dtype().is_none() {
            let summary = if let Some(s) = fdr_summary_canonical(box_logits, self.reg_max, feat_dt)? {
                s
            } else {
                let bins = self.bins_on(box_logits.device())?;
                let s = fdr_summary_ref(box_logits, self.reg_max, &bins)?;
                if s.dtype() == feat_dt { s } else { s.to_dtype(feat_dt)? }
            };
            let p_in = self.in_proj.config().params();
            let h = if feat_box.dtype() == self.in_proj.weight.dtype() && summary.dtype() == feat_dt {
                if cls_ctx.is_none() {
                    Tensor::conv2d_act_cat(
                        &[feat_box, &summary],
                        &self.in_proj.weight,
                        self.in_proj.bias.as_ref(),
                        &p_in,
                        Some(UnaryOp::Silu),
                    )?
                } else {
                    let pre = Tensor::conv2d_act_cat(
                        &[feat_box, &summary],
                        &self.in_proj.weight,
                        self.in_proj.bias.as_ref(),
                        &p_in,
                        None,
                    )?;
                    add_cls_silu(pre)?
                }
            } else {
                let inp = Tensor::cat(&[feat_box, &summary], 1)?;
                add_cls_silu(self.in_proj.forward(&inp)?)?
            };
            if let Some((w_eff, b_eff)) = self.folded_dw(k, h.device(), h.dtype())? {
                let p_dw = self.dw_conv.config().params();
                return Ok(h.conv2d_act(&w_eff, Some(&b_eff), &p_dw, Some(UnaryOp::Silu))?);
            }
            let h = self.dw_conv.forward(&h)?;
            return self.steps.items()[k].apply(&h);
        }
        let summary = if let Some(s) = fdr_summary_canonical(box_logits, self.reg_max, feat_dt)? {
            s
        } else {
            let bins = self.bins_on(box_logits.device())?;
            let summary_f32 = fdr_summary_ref(box_logits, self.reg_max, &bins)?;
            if summary_f32.dtype() == feat_dt { summary_f32 } else { summary_f32.to_dtype(feat_dt)? }
        };
        let inp = Tensor::cat(&[feat_box, &summary], 1)?;
        let h = add_cls_silu(self.in_proj.forward(&inp)?)?;
        let h = self.dw_conv.forward(&h)?;
        self.steps.items()[k].apply(&h)
    }

    /// Compute step `k`'s post-FiLM/SiLU hidden state `[B, c_box, H, W]` without classification context.
    #[cfg(test)]
    pub(crate) fn step_hidden(&self, k: usize, feat_box: &Tensor, box_logits: &Tensor) -> Result<Tensor> {
        self.step_hidden_with_cls(k, feat_box, box_logits, None)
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

    /// Refine one pyramid level's `(box_logits, cls_logits, iou_logits)` across `self.loops` weight-shared
    /// iterations, optionally injecting `cls_proj(feat_cls)` into `step_hidden`.
    pub fn refine_level_with_cls_feat(
        &self,
        feat_box: &Tensor,
        feat_cls: Option<&Tensor>,
        mut box_logits: Tensor,
        mut cls_logits: Tensor,
        mut iou_logits: Option<Tensor>,
        record_aux: bool,
    ) -> Result<(Tensor, Tensor, Option<Tensor>, Vec<Tensor>)> {
        let cls_ctx = self.project_cls_ctx(feat_cls)?;
        let mut aux = Vec::with_capacity(if record_aux { self.loops } else { 0 });
        for k in 0..self.loops {
            if record_aux {
                aux.push(box_logits.clone());
            }
            let h = self.step_hidden_with_cls(k, feat_box, &box_logits, cls_ctx.as_ref())?;
            box_logits = Self::apply_delta(&self.box_delta, &h, &box_logits)?;
            cls_logits = Self::apply_delta(&self.cls_delta, &h, &cls_logits)?;
            if let Some(iou_m) = &self.iou_delta
                && let Some(iou_cur) = iou_logits.take()
            {
                iou_logits = Some(Self::apply_delta(iou_m, &h, &iou_cur)?);
            }
        }
        Ok((box_logits, cls_logits, iou_logits, aux))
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
        mut box_logits: Tensor,
        mut iou_logits: Option<Tensor>,
    ) -> Result<(Tensor, Option<Tensor>)> {
        let cls_ctx = self.project_cls_ctx(feat_cls)?;
        for k in 0..self.loops {
            let h = self.step_hidden_with_cls(k, feat_box, &box_logits, cls_ctx.as_ref())?;
            box_logits = Self::apply_delta(&self.box_delta, &h, &box_logits)?;
            if let Some(iou_m) = &self.iou_delta
                && let Some(iou_cur) = iou_logits.take()
            {
                iou_logits = Some(Self::apply_delta(iou_m, &h, &iou_cur)?);
            }
        }
        Ok((box_logits, iou_logits))
    }
}

impl Module for LoopedFdrHead {
    fn visit_children(&self, f: &mut dyn FnMut(&str, &dyn Module)) {
        f("in_proj", &self.in_proj);
        if let Some(cp) = &self.cls_proj {
            f("cls_proj", cp);
        }
        f("dw_conv", &self.dw_conv);
        self.steps.visit_children(f);
        f("box_delta", &self.box_delta);
        f("cls_delta", &self.cls_delta);
        if let Some(iou) = &self.iou_delta {
            f("iou_delta", iou);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use folo_core::rng::Rng;
    use folo_core::testing::{GradCheck, grad_check_with};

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

        let (bx1, cx1, ix1, aux) =
            fdr.refine_level(&feat, bx0.clone(), cx0.clone(), Some(ix0.clone()), true).unwrap();
        assert_eq!(aux.len(), 1);
        assert_eq!(bx1.to_vec::<f32>().unwrap(), bx0.to_vec::<f32>().unwrap());
        assert_eq!(cx1.to_vec::<f32>().unwrap(), cx0.to_vec::<f32>().unwrap());
        assert_eq!(ix1.unwrap().to_vec::<f32>().unwrap(), ix0.to_vec::<f32>().unwrap());
        assert_eq!(aux[0].to_vec::<f32>().unwrap(), bx0.to_vec::<f32>().unwrap());

        let (bx2, cx2, ix2, _) = fdr_ctx
            .refine_level_with_cls_feat(
                &feat,
                Some(&feat_cls),
                bx0.clone(),
                cx0.clone(),
                Some(ix0.clone()),
                false,
            )
            .unwrap();
        assert_eq!(bx2.to_vec::<f32>().unwrap(), bx0.to_vec::<f32>().unwrap());
        assert_eq!(cx2.to_vec::<f32>().unwrap(), cx0.to_vec::<f32>().unwrap());
        assert_eq!(ix2.unwrap().to_vec::<f32>().unwrap(), ix0.to_vec::<f32>().unwrap());
    }

    #[test]
    fn looped_fdr_finite_difference_grad_check() {
        let mut rng = Rng::seed(29);
        let fdr =
            LoopedFdrHead::new_with_cls_ctx(4, 6, 4, 3, 2, true, true, &mut Init::new(&mut rng)).unwrap();
        for t in [
            &fdr.cls_proj.as_ref().unwrap().weight,
            &fdr.box_delta.weight,
            fdr.box_delta.bias.as_ref().unwrap(),
            &fdr.cls_delta.weight,
            fdr.cls_delta.bias.as_ref().unwrap(),
            &fdr.iou_delta.as_ref().unwrap().weight,
            fdr.iou_delta.as_ref().unwrap().bias.as_ref().unwrap(),
        ] {
            init::copy_(t, &Tensor::rand_uniform(t.shape().clone(), -0.35, 0.35, &mut rng)).unwrap();
        }
        for s in fdr.steps.items() {
            init::copy_(&s.step_gamma, &Tensor::rand_uniform([4], -0.4, 0.4, &mut rng)).unwrap();
            init::copy_(&s.bias, &Tensor::rand_uniform([4], -0.2, 0.2, &mut rng)).unwrap();
        }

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
                bx.mul(&wb)?
                    .mean_all()?
                    .add(&cx.mul(&wc)?.mean_all()?)?
                    .add(&ix.unwrap().mul(&wi)?.mean_all()?)
            },
            &[feat.clone(), bx0.clone(), cx0.clone(), ix0.clone(), feat_cls.clone()],
            &opts,
        )
        .unwrap();

        let (bx, cx, ix, aux) =
            fdr.refine_level_with_cls_feat(&feat, Some(&feat_cls), bx0, cx0, Some(ix0), true).unwrap();
        assert_eq!(aux.len(), 2);
        let loss = bx
            .mul(&wb)
            .unwrap()
            .mean_all()
            .unwrap()
            .add(&cx.mul(&wc).unwrap().mean_all().unwrap())
            .unwrap()
            .add(&ix.unwrap().mul(&wi).unwrap().mean_all().unwrap())
            .unwrap();
        let grads = loss.backward().unwrap();
        for (name, p) in fdr.named_parameters() {
            let g = grads.get(&p).unwrap_or_else(|| panic!("missing grad for {name}"));
            let vals = g.to_vec::<f32>().unwrap();
            assert!(
                vals.iter().all(|v| v.is_finite()) && vals.iter().any(|v| v.abs() > 1e-7),
                "non-finite or zero grad on {name}"
            );
        }
    }

    #[test]
    fn fdr_summary_cpu_gpu_parity_and_folded_dw_cache_invalidation() {
        let mut rng = Rng::seed(3031);
        for &(b, rm, h, w) in &[(2usize, 16usize, 5usize, 7usize), (1, 4, 3, 4), (1, 36, 2, 5)] {
            let mut data: Vec<f32> = (0..b * 4 * rm * h * w).map(|_| rng.uniform(-7.0, 7.0)).collect();
            let hw = h * w;
            if rm == 4 {
                data[hw] = f32::NEG_INFINITY;
                data[4 * hw] = 500.0;
                data[5 * hw] = -500.0;
                data[8 * hw + 2] = f32::NAN;
            }
            let x = Tensor::from_vec(data, [b, 4 * rm, h, w]).unwrap();
            let bins =
                Tensor::from_vec((0..rm).map(|r| r as f32 / (rm - 1) as f32).collect(), [1, 1, rm, 1, 1])
                    .unwrap();
            let want = fdr_summary_ref(&x, rm, &bins).unwrap().to_vec::<f32>().unwrap();
            let got = {
                let _g = no_grad();
                fdr_summary(&x, rm, &bins).unwrap().to_vec::<f32>().unwrap()
            };
            for (i, (&g, &w)) in got.iter().zip(&want).enumerate() {
                assert!(
                    (g.is_nan() && w.is_nan()) || (g - w).abs() <= 1e-5,
                    "cpu fdr_summary rm={rm} i={i}: got {g} want {w}"
                );
            }
        }

        let mut fdr = LoopedFdrHead::new(16, 16, 5, 2, true, &mut Init::new(&mut rng)).unwrap();
        for t in [
            &fdr.box_delta.weight,
            fdr.box_delta.bias.as_ref().unwrap(),
            &fdr.cls_delta.weight,
            fdr.cls_delta.bias.as_ref().unwrap(),
            &fdr.iou_delta.as_ref().unwrap().weight,
            fdr.iou_delta.as_ref().unwrap().bias.as_ref().unwrap(),
        ] {
            init::copy_(t, &Tensor::rand_uniform(t.shape().clone(), -0.25, 0.25, &mut rng)).unwrap();
        }
        for s in fdr.steps.items() {
            init::copy_(&s.step_gamma, &Tensor::rand_uniform([16], -0.5, 0.5, &mut rng)).unwrap();
            init::copy_(&s.bias, &Tensor::rand_uniform([16], -0.2, 0.2, &mut rng)).unwrap();
        }
        let feat = Tensor::rand_uniform([2, 16, 4, 5], -1.0, 1.0, &mut rng);
        let bx0 = Tensor::rand_uniform([2, 64, 4, 5], -2.0, 2.0, &mut rng);
        let cx0 = Tensor::rand_uniform([2, 5, 4, 5], -1.0, 1.0, &mut rng);
        let ix0 = Tensor::rand_uniform([2, 1, 4, 5], -1.0, 1.0, &mut rng);
        let (bx_ref, cx_ref, ix_ref, _) =
            fdr.refine_level(&feat, bx0.clone(), cx0.clone(), Some(ix0.clone()), false).unwrap();
        let (bx_inf, cx_inf, ix_inf, _) = {
            let _g = no_grad();
            fdr.refine_level(&feat, bx0.clone(), cx0.clone(), Some(ix0.clone()), false).unwrap()
        };
        for (tag, a, b) in [
            ("box", &bx_inf, &bx_ref),
            ("cls", &cx_inf, &cx_ref),
            ("iou", ix_inf.as_ref().unwrap(), ix_ref.as_ref().unwrap()),
        ] {
            for (av, bv) in a.to_vec::<f32>().unwrap().iter().zip(b.to_vec::<f32>().unwrap()) {
                assert!((av - bv).abs() < 1e-4, "fdr folded {tag}: {av} vs {bv}");
            }
        }
        let (w0, b0) = fdr.folded_dw(0, Device::Cpu, DType::F32).unwrap().unwrap();
        let (w1, b1) = fdr.folded_dw(0, Device::Cpu, DType::F32).unwrap().unwrap();
        assert_eq!((w0.id(), b0.id()), (w1.id(), b1.id()));
        init::copy_(&fdr.steps.items()[0].step_gamma, &Tensor::rand_uniform([16], -0.6, 0.6, &mut rng))
            .unwrap();
        let (w2, _) = fdr.folded_dw(0, Device::Cpu, DType::F32).unwrap().unwrap();
        assert_ne!(w0.id(), w2.id(), "step_gamma mutation must invalidate folded_dw cache");
        init::copy_(&fdr.dw_conv.weight, &Tensor::rand_uniform([16, 1, 3, 3], -0.4, 0.4, &mut rng)).unwrap();
        let (w3, _) = fdr.folded_dw(0, Device::Cpu, DType::F32).unwrap().unwrap();
        assert_ne!(w2.id(), w3.id(), "dw_conv.weight mutation must invalidate folded_dw cache");
        init::copy_(&fdr.steps.items()[0].bias, &Tensor::rand_uniform([16], -0.3, 0.3, &mut rng)).unwrap();
        let (_, b4) = fdr.folded_dw(0, Device::Cpu, DType::F32).unwrap().unwrap();
        assert_ne!(b0.id(), b4.id(), "step.bias mutation must invalidate folded_dw cache");

        {
            let _g = no_grad();
            let zero_bins = Tensor::zeros([1, 1, 16, 1, 1]);
            let s_zero = fdr_summary(&bx0, 16, &zero_bins).unwrap().to_vec::<f32>().unwrap();
            let hw = 4 * 5;
            for bi in 0..2 {
                for ch in 0..4 {
                    let slice = &s_zero[(bi * 8 + ch) * hw..(bi * 8 + ch + 1) * hw];
                    assert!(slice.iter().all(|&v| v == 0.0), "custom zero bins_norm must yield 0 distance");
                }
            }
            let bad_box = Tensor::zeros([1, 63, 1, 1]);
            let bad_feat = Tensor::zeros([1, 16, 1, 1]);
            let bad_cls = Tensor::zeros([1, 5, 1, 1]);
            assert!(fdr_summary(&bad_box, 16, &zero_bins).is_err());
            assert!(fdr.refine_level(&bad_feat, bad_box, bad_cls, None, false).is_err());
        }

        {
            let fdr_ov = LoopedFdrHead::new(4, 4, 2, 1, false, &mut Init::new(&mut rng)).unwrap();
            init::constant_(&fdr_ov.dw_conv.weight, 40_000.0).unwrap();
            init::constant_(fdr_ov.dw_conv.bias.as_ref().unwrap(), 0.0).unwrap();
            init::constant_(&fdr_ov.steps.items()[0].step_gamma, 1.0).unwrap();
            init::constant_(&fdr_ov.steps.items()[0].bias, 0.0).unwrap();
            assert!(fdr_ov.folded_dw(0, Device::Cpu, DType::F16).unwrap().is_none());
            if let Ok(ctx) = folo_gpu::GpuContext::shared()
                && ctx.summary().device_type != "Cpu"
                && ctx.caps().shader_f16
                && let Ok(dev) = folo_gpu::init()
            {
                let mut fdr_g = LoopedFdrHead::new(4, 4, 2, 1, false, &mut Init::new(&mut rng)).unwrap();
                init::constant_(&fdr_g.in_proj.weight, 0.0).unwrap();
                init::constant_(fdr_g.in_proj.bias.as_ref().unwrap(), 0.001).unwrap();
                init::constant_(&fdr_g.dw_conv.weight, 40_000.0).unwrap();
                init::constant_(fdr_g.dw_conv.bias.as_ref().unwrap(), 0.0).unwrap();
                init::constant_(&fdr_g.steps.items()[0].step_gamma, 1.0).unwrap();
                init::constant_(&fdr_g.steps.items()[0].bias, 0.0).unwrap();
                fdr_g.to_device(dev).unwrap();
                fdr_g.to_dtype(DType::F16).unwrap();
                assert!(fdr_g.folded_dw(0, dev, DType::F16).unwrap().is_none());
                let f_in =
                    Tensor::full([1, 4, 3, 3], 0.001).to_device(dev).unwrap().to_dtype(DType::F16).unwrap();
                let b_in = Tensor::zeros([1, 16, 3, 3]).to_device(dev).unwrap().to_dtype(DType::F16).unwrap();
                let got_h = {
                    let _g = no_grad();
                    fdr_g.step_hidden(0, &f_in, &b_in).unwrap()
                };
                let ref_h = fdr_g.step_hidden(0, &f_in, &b_in).unwrap();
                let gv = got_h
                    .to_dtype(DType::F32)
                    .unwrap()
                    .to_device(Device::Cpu)
                    .unwrap()
                    .to_vec::<f32>()
                    .unwrap();
                let rv = ref_h
                    .to_dtype(DType::F32)
                    .unwrap()
                    .to_device(Device::Cpu)
                    .unwrap()
                    .to_vec::<f32>()
                    .unwrap();
                assert!(gv.iter().all(|v| v.is_finite()));
                for (a, b) in gv.iter().zip(&rv) {
                    assert!((a - b).abs() < 1e-2, "F16 overflow fallback mismatch: {a} vs {b}");
                }
            }
        }

        let (bx_m_ref, _, _, _) =
            fdr.refine_level(&feat, bx0.clone(), cx0.clone(), Some(ix0.clone()), false).unwrap();
        let (bx_m_inf, _, _, _) = {
            let _g = no_grad();
            fdr.refine_level(&feat, bx0.clone(), cx0.clone(), Some(ix0.clone()), false).unwrap()
        };
        for (av, bv) in bx_m_inf.to_vec::<f32>().unwrap().iter().zip(bx_m_ref.to_vec::<f32>().unwrap()) {
            assert!((av - bv).abs() < 1e-4, "post-mutation folded mismatch: {av} vs {bv}");
        }

        let Ok(ctx) = folo_gpu::GpuContext::shared() else { return };
        if ctx.summary().device_type == "Cpu" {
            return;
        }
        let Ok(dev) = folo_gpu::init() else { return };
        fdr.to_device(dev).unwrap();
        let (fg, bg, cg, ig) = (
            feat.to_device(dev).unwrap(),
            bx0.to_device(dev).unwrap(),
            cx0.to_device(dev).unwrap(),
            ix0.to_device(dev).unwrap(),
        );
        let (bx_g, cx_g, _, _) = {
            let _g = no_grad();
            fdr.refine_level(&fg, bg.clone(), cg.clone(), Some(ig.clone()), false).unwrap()
        };
        for (av, bv) in bx_g
            .to_device(Device::Cpu)
            .unwrap()
            .to_vec::<f32>()
            .unwrap()
            .iter()
            .zip(bx_m_ref.to_vec::<f32>().unwrap())
        {
            assert!((av - bv).abs() < 2e-4, "gpu f32 fdr box mismatch: {av} vs {bv}");
        }
        let _ = cx_g;
        if ctx.caps().shader_f16 {
            fdr.to_dtype(DType::F16).unwrap();
            let (bx_g16, _, _, _) = {
                let _g = no_grad();
                fdr.refine_level(
                    &fg.to_dtype(DType::F16).unwrap(),
                    bg.to_dtype(DType::F16).unwrap(),
                    cg.to_dtype(DType::F16).unwrap(),
                    Some(ig.to_dtype(DType::F16).unwrap()),
                    false,
                )
                .unwrap()
            };
            assert_eq!(bx_g16.dtype(), DType::F16);
            let got16 =
                bx_g16.to_dtype(DType::F32).unwrap().to_device(Device::Cpu).unwrap().to_vec::<f32>().unwrap();
            for (av, bv) in got16.iter().zip(bx_m_ref.to_vec::<f32>().unwrap()) {
                assert!((av - bv).abs() < 1e-2, "gpu f16 fdr box mismatch: {av} vs {bv}");
            }
        }
    }
}
