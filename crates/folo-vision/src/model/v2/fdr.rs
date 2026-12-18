//! Weight-shared Looped Fine-Grained Distribution Refinement Head ([`LoopedFdrHead`]).
//!
//! Inspired by D-FINE (ICLR 2025) Fine-Grained Distribution Refinement and weight-shared looped depth:
//! given coarse step-0 box DFL logits `L^(0) [B, 4·reg_max, H, W]`, class logits `C^(0) [B, nc, H, W]`,
//! optional IoU quality logits `I^(0) [B, 1, H, W]`, and the pre-output box feature map `feat_box
//! [B, c_box, H, W]`, each refinement iteration `k = 0..loops`:
//! 1. Extracts an 8-channel scale-invariant localization summary `[B, 8, H, W]` from `P^(k) = softmax(L^(k))`:
//!    4 normalized expected edge distances in `[0, 1]` and 4 normalized edge Shannon entropies in `[0, 1]`.
//! 2. Runs a compact weight-shared residual adapter across all pyramid levels and loop steps:
//!    `Conv1×1(c_box + 8 → c_box) → SiLU → Conv3×3_dw(c_box) → per-step FiLM → SiLU`,
//!    followed by zero-initialized `1×1` output heads predicting residual logit refinements `ΔL`, `ΔC`,
//!    and optional `ΔI`.
//!
//! Because output deltas are zero-initialized and weights are shared across pyramid levels and iterations,
//! step 0 reproduces standard FOLO v2 identically while adding `< 18,000` fused parameters even on 80-class
//! models. During training, intermediate loop box logits (`L^(0)..L^(K-1)`) are returned for GO-LSD
//! self-distillation ([`crate::loss::go_lsd_loss`]).

use std::sync::RwLock;

use folo_core::{DType, Device, Tensor, no_grad};
use folo_nn::{Conv2d, Conv2dConfig, Error, Forward, Module, ModuleList, Result, TensorKind, init};

use crate::model::blocks::Init;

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

fn zero_conv1x1(c_in: usize, c_out: usize, rng: &mut folo_core::rng::Rng) -> Result<Conv2d> {
    let conv = Conv2d::new(Conv2dConfig::new(c_in, c_out, 1), rng);
    init::constant_(&conv.weight, 0.0)?;
    if let Some(b) = &conv.bias {
        init::constant_(b, 0.0)?;
    }
    Ok(conv)
}

/// Extract the 8-channel scale-invariant localization summary `[B, 8, H, W]` (`F32`) from DFL box logits
/// `box_logits [B, 4·reg_max, H, W]`:
/// - channels `0..4`: normalized expected edge distance `E[r] / (reg_max - 1) ∈ [0, 1]` per side,
/// - channels `4..8`: normalized Shannon entropy `H(P) / ln(reg_max) ∈ [0, 1]` per side.
pub fn fdr_summary(box_logits: &Tensor, reg_max: usize, bins_norm: &Tensor) -> Result<Tensor> {
    if reg_max < 2 {
        return Err(Error::Invalid(format!("fdr_summary: reg_max must be >= 2, got {reg_max}")));
    }
    let (b, c, h, w) = box_logits.dims4().map_err(|_| {
        Error::Invalid(format!("fdr_summary: expected [B, 4*reg_max, H, W], got {:?}", box_logits.dims()))
    })?;
    if c != 4 * reg_max {
        return Err(Error::Invalid(format!(
            "fdr_summary: expected {} channels for reg_max={reg_max}, got {c}",
            4 * reg_max
        )));
    }
    let l_f32 = if box_logits.dtype() == DType::F32 {
        box_logits.clone()
    } else {
        box_logits.to_dtype(DType::F32)?
    };
    let l5 = l_f32.reshape([b, 4, reg_max, h, w])?;
    let p = l5.softmax(2)?;
    let log_p = l5.log_softmax(2)?;
    let dist_norm = p.mul(bins_norm)?.sum(2, false)?;
    let inv_log_r = -1.0f32 / (reg_max as f32).ln();
    let zeros = Tensor::zeros_like(&p)?;
    let safe_log_p = p.gt_scalar(0.0)?.where_cond(&log_p, &zeros)?;
    let ent_norm = p.mul(&safe_log_p)?.sum(2, false)?.mul_scalar(inv_log_r)?;
    Ok(Tensor::cat(&[&dist_norm, &ent_norm], 1)?)
}

/// Weight-shared Looped Fine-Grained Distribution Refinement adapter attached to [`super::LazyAlignHead`].
///
/// Tensor names under `head.fdr.*`:
/// `in_proj.{weight,bias}`, `dw_conv.{weight,bias}`, `step{k}.{step_gamma,bias}`,
/// `box_delta.{weight,bias}`, `cls_delta.{weight,bias}`, optional `iou_delta.{weight,bias}`.
pub struct LoopedFdrHead {
    /// Feature + localization-summary projection `Conv1×1(c_box + 8 → c_box)`.
    pub in_proj: Conv2d,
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
    /// DFL bins per side.
    pub reg_max: usize,
    /// Number of detection classes.
    pub num_classes: usize,
    /// Number of refinement iterations (`>= 1`).
    pub loops: usize,
    /// Cached `[1, 1, reg_max, 1, 1]` normalized bin coordinates on the active device (not a saved buffer).
    bins_cache: RwLock<Tensor>,
}

impl LoopedFdrHead {
    /// Build a zero-output-initialized weight-shared `LoopedFdrHead`.
    pub fn new(
        c_box: usize,
        reg_max: usize,
        num_classes: usize,
        loops: usize,
        iou_head: bool,
        init_ctx: &mut Init,
    ) -> Result<Self> {
        if loops == 0 {
            return Err(Error::Invalid("LoopedFdrHead::new: loops must be >= 1".into()));
        }
        if reg_max < 2 {
            return Err(Error::Invalid(format!("LoopedFdrHead::new: reg_max must be >= 2, got {reg_max}")));
        }
        let in_proj = Conv2d::new(Conv2dConfig::new(c_box + 8, c_box, 1), init_ctx.rng);
        let dw_conv = Conv2d::new(Conv2dConfig::new(c_box, c_box, 3).groups(c_box), init_ctx.rng);
        let steps = ModuleList::with_prefix("step", (0..loops).map(|_| FdrStepFilm::new(c_box)).collect());
        let box_delta = zero_conv1x1(c_box, 4 * reg_max, init_ctx.rng)?;
        let cls_delta = zero_conv1x1(c_box, num_classes, init_ctx.rng)?;
        let iou_delta = iou_head.then(|| zero_conv1x1(c_box, 1, init_ctx.rng)).transpose()?;
        let bins_data: Vec<f32> = (0..reg_max).map(|r| r as f32 / (reg_max - 1) as f32).collect();
        let bins_cache = RwLock::new(Tensor::from_vec(bins_data, [1, 1, reg_max, 1, 1])?);
        Ok(Self {
            in_proj,
            dw_conv,
            steps,
            box_delta,
            cls_delta,
            iou_delta,
            c_box,
            reg_max,
            num_classes,
            loops,
            bins_cache,
        })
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

    fn step_hidden(&self, k: usize, feat_box: &Tensor, box_logits: &Tensor) -> Result<Tensor> {
        let bins = self.bins_on(box_logits.device())?;
        let summary_f32 = fdr_summary(box_logits, self.reg_max, &bins)?;
        let feat_dt = feat_box.dtype();
        let summary =
            if summary_f32.dtype() == feat_dt { summary_f32 } else { summary_f32.to_dtype(feat_dt)? };
        let inp = Tensor::cat(&[feat_box, &summary], 1)?;
        let h = self.in_proj.forward(&inp)?.silu()?;
        let h = self.dw_conv.forward(&h)?;
        self.steps.items()[k].apply(&h)
    }

    fn add_delta(base: &Tensor, delta: Tensor) -> Result<Tensor> {
        let d = if delta.dtype() == base.dtype() { delta } else { delta.to_dtype(base.dtype())? };
        Ok(base.add(&d)?)
    }

    /// Refine one pyramid level's `(box_logits, cls_logits, iou_logits)` across `self.loops` weight-shared
    /// iterations.
    ///
    /// When `record_aux` is `true`, returns the `self.loops` pre-refinement intermediate box logits
    /// `[L^(0), ..., L^(K-1)]` (each `[B, 4·reg_max, H, W]`) for GO-LSD self-distillation.
    pub fn refine_level(
        &self,
        feat_box: &Tensor,
        mut box_logits: Tensor,
        mut cls_logits: Tensor,
        mut iou_logits: Option<Tensor>,
        record_aux: bool,
    ) -> Result<(Tensor, Tensor, Option<Tensor>, Vec<Tensor>)> {
        let mut aux = Vec::with_capacity(if record_aux { self.loops } else { 0 });
        for k in 0..self.loops {
            if record_aux {
                aux.push(box_logits.clone());
            }
            let h = self.step_hidden(k, feat_box, &box_logits)?;
            let d_box = self.box_delta.forward(&h)?;
            let d_cls = self.cls_delta.forward(&h)?;
            box_logits = Self::add_delta(&box_logits, d_box)?;
            cls_logits = Self::add_delta(&cls_logits, d_cls)?;
            if let Some(iou_m) = &self.iou_delta
                && let Some(iou_cur) = iou_logits.take()
            {
                let d_iou = iou_m.forward(&h)?;
                iou_logits = Some(Self::add_delta(&iou_cur, d_iou)?);
            }
        }
        Ok((box_logits, cls_logits, iou_logits, aux))
    }

    /// Refine only `(box_logits, iou_logits)` (used by the `o2o` branch which shares `BoxBranchV2` and keeps
    /// its own `PeakSuppress` classification head).
    pub fn refine_box_only(
        &self,
        feat_box: &Tensor,
        mut box_logits: Tensor,
        mut iou_logits: Option<Tensor>,
    ) -> Result<(Tensor, Option<Tensor>)> {
        for k in 0..self.loops {
            let h = self.step_hidden(k, feat_box, &box_logits)?;
            let d_box = self.box_delta.forward(&h)?;
            box_logits = Self::add_delta(&box_logits, d_box)?;
            if let Some(iou_m) = &self.iou_delta
                && let Some(iou_cur) = iou_logits.take()
            {
                let d_iou = iou_m.forward(&h)?;
                iou_logits = Some(Self::add_delta(&iou_cur, d_iou)?);
            }
        }
        Ok((box_logits, iou_logits))
    }
}

impl Module for LoopedFdrHead {
    fn visit_children(&self, f: &mut dyn FnMut(&str, &dyn Module)) {
        f("in_proj", &self.in_proj);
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

        let feat = Tensor::rand_uniform([2, 32, 4, 4], -1.0, 1.0, &mut rng);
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
    }

    #[test]
    fn looped_fdr_finite_difference_grad_check() {
        let mut rng = Rng::seed(29);
        let fdr = LoopedFdrHead::new(4, 4, 3, 2, true, &mut Init::new(&mut rng)).unwrap();
        // Activate output heads and per-step FiLM so every branch carries non-zero gradients.
        for t in [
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
                    .refine_level(&v[0], v[1].clone(), v[2].clone(), Some(v[3].clone()), false)
                    .map_err(|e| folo_core::Error::Autograd(e.to_string()))?;
                bx.mul(&wb)?
                    .mean_all()?
                    .add(&cx.mul(&wc)?.mean_all()?)?
                    .add(&ix.unwrap().mul(&wi)?.mean_all()?)
            },
            &[feat.clone(), bx0.clone(), cx0.clone(), ix0.clone()],
            &opts,
        )
        .unwrap();

        // Parameter gradient check on every learnable parameter in LoopedFdrHead.
        let (bx, cx, ix, aux) = fdr.refine_level(&feat, bx0, cx0, Some(ix0), true).unwrap();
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
}
