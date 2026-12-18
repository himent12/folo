//! Global Optimal Localization Self-Distillation (`GO-LSD`, inspired by D-FINE ICLR 2025).
//!
//! Distills the sharp final-iteration DFL box probability distribution `P^(K)` from
//! [`crate::model::v2::LoopedFdrHead`] back into earlier refinement steps `P^(k)` (`k < K`) on
//! foreground anchors via temperature-scaled KL divergence:
//!
//! ```text
//! L_go_lsd = (T² / (4 · W)) · Σ_{b, a} w_{b, a} · Σ_{s=0..3} KL(softmax(detach(L_final) / T) || softmax(L_early / T))
//! ```
//!
//! where `W = max(Σ w_{b, a}, 1.0)`. The final-loop teacher logits are always detached so gradients
//! flow strictly into earlier iterations, accelerating coarse-stage convergence and tightening
//! multi-step distribution alignment.

use folo_core::{DType, Error, Result, Tensor, no_grad};

use crate::loss::BatchAssignment;

const OP: &str = "go_lsd_loss";

/// Maximum supported GO-LSD distillation temperature (`T² <= 1e12` stays strictly finite in `f32`).
pub const GOLSD_MAX_TEMP: f32 = 1e6;

/// Shared temperature validity check for [`crate::loss::LossConfig::validate_params`], [`go_lsd_loss`],
/// and [`go_lsd_loss_for_assignment`].
#[inline]
pub(crate) fn is_valid_golsd_temp(temp: f32) -> bool {
    temp.is_finite() && temp > 0.0 && temp <= GOLSD_MAX_TEMP && (1.0 / temp).is_finite()
}

fn invalid(msg: impl Into<String>) -> Error {
    Error::InvalidArgument { op: OP, msg: msg.into() }
}

fn as_f32(t: &Tensor) -> Result<Tensor> {
    if t.dtype() == DType::F32 { Ok(t.clone()) } else { t.to_dtype(DType::F32) }
}

fn zero_connected(early: &Tensor) -> Result<Tensor> {
    let dev = early.device();
    let out = Tensor::zeros_with([], DType::F32, dev)?;
    let shape = early.shape().clone();
    Tensor::custom_op("go_lsd_zero", &[early], out, move |_| {
        Ok(vec![Some(Tensor::zeros_with(&shape, DType::F32, dev)?)])
    })
}

/// Temperature-scaled KL self-distillation loss from detached final-loop DFL box logits
/// `final_box_logits_detached` back into earlier-loop `early_box_logits` on foreground anchors.
///
/// - `early_box_logits`: `[B, 4·reg_max, A]` (differentiable student logits).
/// - `final_box_logits_detached`: `[B, 4·reg_max, A]` (detached internally so teacher receives zero gradient).
/// - `fg_mask`: `[B, A]` or `[B, 1, A]` non-negative foreground weights (e.g. `0/1` mask or TAL soft weights).
/// - `temp`: temperature `T > 0` (finite).
///
/// Returns a rank-0 `F32` tensor on `early_box_logits.device()`. When all foreground weights are zero,
/// returns a graph-connected `0.0` scalar whose backward yields zero gradients.
pub fn go_lsd_loss(
    early_box_logits: &Tensor,
    final_box_logits_detached: &Tensor,
    fg_mask: &Tensor,
    temp: f32,
) -> Result<Tensor> {
    if !is_valid_golsd_temp(temp) {
        return Err(invalid(format!("temp must be finite in (0, {GOLSD_MAX_TEMP}], got {temp}")));
    }
    let (b, ch, a) = early_box_logits.dims3().map_err(|_| {
        invalid(format!("early_box_logits {:?} must be [B, 4*reg_max, A]", early_box_logits.dims()))
    })?;
    if !ch.is_multiple_of(4) || ch < 8 {
        return Err(invalid(format!("early_box_logits channels {ch} must be 4 * reg_max with reg_max >= 2")));
    }
    if final_box_logits_detached.dims() != [b, ch, a] {
        return Err(invalid(format!(
            "final_box_logits_detached {:?} does not match early_box_logits [{b}, {ch}, {a}]",
            final_box_logits_detached.dims()
        )));
    }
    let dev = early_box_logits.device();
    if final_box_logits_detached.device() != dev || fg_mask.device() != dev {
        return Err(invalid(
            "early_box_logits, final_box_logits_detached, and fg_mask must share one device",
        ));
    }
    let mask_2d = match fg_mask.dims() {
        [mb, ma] if *mb == b && *ma == a => as_f32(fg_mask)?,
        [mb, 1, ma] if *mb == b && *ma == a => as_f32(fg_mask)?.reshape([b, a])?,
        other => {
            return Err(invalid(format!("fg_mask {other:?} must be [{b}, {a}] or [{b}, 1, {a}]")));
        }
    };
    let early = as_f32(early_box_logits)?;
    if a == 0 || b == 0 {
        return zero_connected(&early);
    }

    let reg_max = ch / 4;
    let inv_t = 1.0 / temp;
    let mask_w = mask_2d.detach().relu()?;
    let w_sum = {
        let _g = no_grad();
        mask_w.sum_all()?.item::<f32>()?
    };
    if !w_sum.is_finite() {
        return Err(invalid("fg_mask contains non-finite values"));
    }
    if w_sum <= 0.0 {
        return zero_connected(&early);
    }

    let early_5 = early.reshape([b, 4, reg_max, a])?.mul_scalar(inv_t)?;
    let log_ps = early_5.log_softmax(2)?;
    let (pt, log_pt) = {
        let _g = no_grad();
        let final_5 =
            as_f32(final_box_logits_detached)?.detach().reshape([b, 4, reg_max, a])?.mul_scalar(inv_t)?;
        (final_5.softmax(2)?, final_5.log_softmax(2)?)
    };

    // Per-anchor mean across 4 sides of KL(p_T || p_S) = sum_r p_T * (log p_T - log p_S)
    let kl_per_anchor = pt.mul(&log_pt.sub(&log_ps)?)?.sum(2, false)?.sum(1, false)?; // [B, A]
    let denom = w_sum.max(1.0);
    let scale = (temp * temp) / (4.0 * denom);
    kl_per_anchor.mul(&mask_w)?.sum_all()?.mul_scalar(scale)
}

/// Sparse foreground-indexed GO-LSD self-distillation loss over [`BatchAssignment`] foreground anchors,
/// scaled by `B * weight` to match [`crate::loss::detection_loss`] and [`crate::model::v2::iou_quality_loss`].
///
/// Gathers only the `N_fg` foreground anchors so training avoids full-grid softmax/KL work on background
/// anchors. Returns a graph-connected scalar zero when `asg.num_fg() == 0` or `weight == 0.0`.
pub fn go_lsd_loss_for_assignment(
    early_box_logits: &Tensor,
    final_box_logits_detached: &Tensor,
    asg: &BatchAssignment,
    reg_max: usize,
    temp: f32,
    weight: f32,
) -> Result<Tensor> {
    if !weight.is_finite() || weight < 0.0 {
        return Err(invalid(format!("weight must be finite and >= 0, got {weight}")));
    }
    if !is_valid_golsd_temp(temp) {
        return Err(invalid(format!("temp must be finite in (0, {GOLSD_MAX_TEMP}], got {temp}")));
    }
    if reg_max < 2 {
        return Err(invalid(format!("reg_max must be >= 2, got {reg_max}")));
    }
    let (b, ch, a) = early_box_logits.dims3().map_err(|_| {
        invalid(format!("early_box_logits {:?} must be [B, 4*reg_max, A]", early_box_logits.dims()))
    })?;
    if ch != 4 * reg_max || final_box_logits_detached.dims() != [b, ch, a] {
        return Err(invalid(format!(
            "box logits shapes ({:?}, {:?}) mismatch [B, {}, A]",
            early_box_logits.dims(),
            final_box_logits_detached.dims(),
            4 * reg_max
        )));
    }
    if (asg.batch, asg.num_anchors) != (b, a) {
        return Err(invalid(format!(
            "assignment ({}, {}) mismatches outputs ({b}, {a})",
            asg.batch, asg.num_anchors
        )));
    }
    let n_fg = asg.num_fg();
    if asg.image.len() != n_fg || asg.score.len() != n_fg {
        return Err(invalid(format!(
            "assignment slice lengths (anchor={}, image={}, score={}) mismatch",
            n_fg,
            asg.image.len(),
            asg.score.len()
        )));
    }
    if final_box_logits_detached.device() != early_box_logits.device() {
        return Err(invalid(format!(
            "early_box_logits ({:?}) and final_box_logits_detached ({:?}) are on different devices",
            early_box_logits.device(),
            final_box_logits_detached.device()
        )));
    }
    let early = as_f32(early_box_logits)?;
    if n_fg == 0 || weight == 0.0 {
        return zero_connected(&early);
    }

    let dev = early.device();
    let mut idx_box = Vec::with_capacity(n_fg * ch);
    for k in 0..n_fg {
        let (img, an) = (asg.image[k] as usize, asg.anchor[k] as usize);
        if img >= b || an >= a {
            return Err(invalid(format!("assignment entry {k}: ({img}, {an}) out of bounds ({b}, {a})")));
        }
        let base = img * ch * a + an;
        for c in 0..ch {
            idx_box.push((base + c * a) as u32);
        }
    }
    let idx_t = Tensor::from_vec(idx_box, [n_fg * ch])?.to_device(dev)?;
    let w_t = Tensor::from_slice(&asg.score, [n_fg])?.to_device(dev)?;
    let inv_t = 1.0 / temp;

    let early_fg = early
        .contiguous()?
        .reshape([b * ch * a])?
        .index_select(0, &idx_t)?
        .reshape([n_fg, 4, reg_max])?
        .mul_scalar(inv_t)?;
    let log_ps = early_fg.log_softmax(2)?;

    let (pt, log_pt) = {
        let _g = no_grad();
        let final_fg = as_f32(final_box_logits_detached)?
            .detach()
            .contiguous()?
            .reshape([b * ch * a])?
            .index_select(0, &idx_t)?
            .reshape([n_fg, 4, reg_max])?
            .mul_scalar(inv_t)?;
        (final_fg.softmax(2)?, final_fg.log_softmax(2)?)
    };

    let kl_fg = pt.mul(&log_pt.sub(&log_ps)?)?.sum(2, false)?.sum(1, false)?; // [n_fg]
    let tss = asg.target_score_sum().max(1.0) as f32;
    let scale = (b as f32) * weight * (temp * temp) / (4.0 * tss);
    kl_fg.mul(&w_t)?.sum_all()?.mul_scalar(scale)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::boxes::Xyxy;
    use folo_core::rng::Rng;
    use folo_core::testing::{GradCheck, grad_check_with};

    #[test]
    fn go_lsd_properties_detach_and_grad_check() {
        let mut rng = Rng::seed(701);
        let (b, rm, a) = (2usize, 8usize, 6usize);
        let early = Tensor::randn([b, 4 * rm, a], 0.0, 1.1, &mut rng);
        let final_t = Tensor::randn([b, 4 * rm, a], 0.0, 1.3, &mut rng);
        let fg_mask =
            Tensor::from_slice(&[1.0f32, 0.0, 0.75, 0.0, 0.5, 0.0, 0.0, 1.0, 0.0, 0.25, 0.0, 0.9], [b, a])
                .unwrap();

        // Identical logits -> exact 0 loss
        let zero_l = go_lsd_loss(&early, &early, &fg_mask, 2.0).unwrap().item::<f32>().unwrap();
        assert!(zero_l.abs() < 1e-6, "identical logits should give 0 KL, got {zero_l}");

        // Distinct logits -> strictly positive loss; final teacher receives NO gradient
        let e_leaf = early.detach().requires_grad_();
        let f_leaf = final_t.detach().requires_grad_();
        let loss = go_lsd_loss(&e_leaf, &f_leaf, &fg_mask, 2.5).unwrap();
        assert!(loss.item::<f32>().unwrap() > 0.0);
        let grads = loss.backward().unwrap();
        assert!(grads.get(&f_leaf).is_none(), "final_box_logits must be detached");
        let ge = grads.get(&e_leaf).unwrap().to_vec::<f32>().unwrap();
        assert!(ge.iter().all(|v| v.is_finite()) && ge.iter().any(|v| v.abs() > 1e-5));

        // Background anchors (mask == 0) receive exact zero gradient
        for img in 0..b {
            for an in 0..a {
                let m = fg_mask.to_vec::<f32>().unwrap()[img * a + an];
                if m == 0.0 {
                    for c in 0..4 * rm {
                        assert_eq!(ge[(img * 4 * rm + c) * a + an], 0.0);
                    }
                }
            }
        }

        // Finite-difference gradient check
        grad_check_with(
            |v| go_lsd_loss(&v[0], &final_t, &fg_mask, 2.0),
            std::slice::from_ref(&early),
            &GradCheck { eps: 2e-3, atol: 2e-3, rtol: 2e-2, max_checks: 32, seed: 703 },
        )
        .unwrap();

        // Sparse assignment helper matches dense go_lsd_loss scaled by B * weight
        let asg = BatchAssignment {
            batch: b,
            num_anchors: a,
            num_classes: 2,
            image: vec![0, 0, 0, 1, 1, 1],
            anchor: vec![0, 2, 4, 1, 3, 5],
            label: vec![0; 6],
            score: vec![1.0, 0.75, 0.5, 1.0, 0.25, 0.9],
            target: vec![Xyxy::new(0., 0., 10., 10.); 6],
            inputs_finite: true,
        };
        let dense_val = go_lsd_loss(&early, &final_t, &fg_mask, 2.0).unwrap().item::<f32>().unwrap();
        let sparse_val =
            go_lsd_loss_for_assignment(&early, &final_t, &asg, rm, 2.0, 0.5).unwrap().item::<f32>().unwrap();
        assert!((sparse_val - (b as f32) * 0.5 * dense_val).abs() < 1e-5, "{sparse_val} vs {dense_val}");

        // Empty mask -> connected zero with zero gradients
        let z_mask = Tensor::zeros([b, a]);
        let e2 = early.detach().requires_grad_();
        let l0 = go_lsd_loss(&e2, &final_t, &z_mask, 2.0).unwrap();
        assert_eq!(l0.item::<f32>().unwrap(), 0.0);
        assert!(l0.backward().unwrap().get(&e2).unwrap().to_vec::<f32>().unwrap().iter().all(|&v| v == 0.0));
    }
}
