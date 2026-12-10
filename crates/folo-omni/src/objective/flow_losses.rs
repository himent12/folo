//! Differentiable flow-space, perceptual, JEPA, trajectory-rectification, and gradient-scaling
//! math kernels for [`super::OmniObjective`]:
//! - [`weighted_charbonnier_mean`]: object-weighted zero-anchored smooth Charbonnier L1 loss,
//! - [`weighted_spatial_gradient_mse`]: object-weighted horizontal/vertical finite-diff edge MSE,
//! - [`laplacian_pyramid_flow_loss`]: 2-octave multi-scale spectral Laplacian pyramid Charbonnier
//!   loss weighted by matching downsampled importance maps (`mean_all(W_l) == 1.0`),
//! - [`compute_straight_flow_reference`] & [`straight_flow_loss`]: two-point Straight-Flow
//!   trajectory rectification along the same `(z0, x1)` interpolant ray using ONE detached teacher
//!   forward while reusing the student's main-pass `x1_pred` and `OmniPerceptionContext`,
//! - [`scale_grad`] & [`scale_perception_ctx_grad`]: exact straight-through soft gradient scaling
//!   with bit-identical forward identity and exact `alpha`-scaled backward gradients,
//! - [`self_perceptual_feature_loss`]: multi-scale (`P3 + P4 + P5`) EMA teacher-encoder matching,
//! - [`jepa_future_feat_loss`]: calibrated V-JEPA Pseudo-Huber + cosine feature alignment,
//! - [`compute_omni_shortcut_predictions`]: two-half-step shortcut self-consistency distillation.

use folo_core::rng::Rng;
use folo_core::{DType, Device, Tensor, no_grad, with_autocast};

use super::loss_helpers::{match_dtype, to_device_f32};
use super::temporal::detach_perception_ctx;
use crate::error::{OmniError, Result};
use crate::model::{FoloOmniModel, FuturePyramid, OmniNeckFeatures, OmniPerceptionContext, OmniVelocityOpts};

/// Object-weighted zero-anchored smooth Charbonnier L1 loss:
/// `mean(W * (sqrt(err^2 + 1e-4) - 1e-2))`.
pub(super) fn weighted_charbonnier_mean(err: &Tensor, weight_map: &Tensor) -> Result<Tensor> {
    Ok(err.square()?.add_scalar(1e-4)?.sqrt()?.sub_scalar(1e-2)?.mul(weight_map)?.mean_all()?)
}

/// Object-weighted edge-preserving spatial-gradient MSE loss on horizontal & vertical finite diffs.
pub(super) fn weighted_spatial_gradient_mse(
    x1_err: &Tensor,
    weight_map: &Tensor,
    h: usize,
    w: usize,
) -> Result<Tensor> {
    let mut sum: Option<Tensor> = None;
    let mut count = 0.0f32;
    if w > 1 {
        let dx = x1_err.narrow(3, 1, w - 1)?.sub(&x1_err.narrow(3, 0, w - 1)?)?;
        let wx = weight_map.narrow(3, 1, w - 1)?.add(&weight_map.narrow(3, 0, w - 1)?)?.mul_scalar(0.5)?;
        let lx = dx.square()?.mul(&wx)?.mean_all()?;
        sum = Some(lx);
        count += 1.0;
    }
    if h > 1 {
        let dy = x1_err.narrow(2, 1, h - 1)?.sub(&x1_err.narrow(2, 0, h - 1)?)?;
        let wy = weight_map.narrow(2, 1, h - 1)?.add(&weight_map.narrow(2, 0, h - 1)?)?.mul_scalar(0.5)?;
        let ly = dy.square()?.mul(&wy)?.mean_all()?;
        sum = Some(match sum {
            Some(prev) => prev.add(&ly)?,
            None => ly,
        });
        count += 1.0;
    }
    let total = sum.expect("checked h > 1 || w > 1");
    Ok(if count > 1.0 { total.mul_scalar(1.0 / count)? } else { total })
}

/// Normalize a detached `F32` spatial importance weight map on-device so `mean_all(W) == 1.0`
/// (with zero-sync all-zero safety, returning uniform `1.0` if `mean == 0.0`).
pub(super) fn normalize_weight_map_f32(w: &Tensor) -> Result<Tensor> {
    let _ng = no_grad();
    with_autocast(false, || -> Result<Tensor> {
        let wf = match_dtype(&w.detach(), DType::F32)?;
        let mean = wf.mean_all()?;
        let zero = Tensor::zeros_with(mean.dims(), DType::F32, mean.device())?;
        let is_zero = mean.eq(&zero)?;
        let safe_denom = mean.add(&is_zero)?;
        Ok(wf.div(&safe_denom)?.add(&is_zero)?)
    })
}

/// Multi-scale 2-octave spectral Laplacian pyramid flow loss strictly in `F32`:
///
/// - **Octave 0 (fine detail, `H >= 2, W >= 2`)**: `d0 = e0 - up(avg_pool2d(e0, 2))`, weighted by `W_0`,
/// - **Octave 1 (mid-scale detail, `H/2 >= 2, W/2 >= 2`)**: `e1 = avg_pool2d(e0, 2)`,
///   `d1 = e1 - up(avg_pool2d(e1, 2))`, weighted by downsampled `W_1 = avg_pool2d(W_0, 2)`
///   (`mean_all(W_l) == 1.0`),
///
/// evaluated with zero-anchored smooth Charbonnier L1 (`sqrt(d^2 + 1e-4) - 1e-2`), guaranteeing
/// exact `0.0` loss and `0.0` gradient at zero residual and strictly `C^infty` derivatives everywhere.
pub fn laplacian_pyramid_flow_loss(x1_err: &Tensor, weight_map: &Tensor) -> Result<Tensor> {
    let (b, _, h, w) = x1_err.dims4().map_err(|_| {
        OmniError::Invalid(format!(
            "laplacian_pyramid_flow_loss: expected 4-D x1_err [B, C, H, W], got {:?}",
            x1_err.dims()
        ))
    })?;
    let (wb, _, wh, ww) = weight_map.dims4().map_err(|_| {
        OmniError::Invalid(format!(
            "laplacian_pyramid_flow_loss: expected 4-D weight_map [B, 1, H, W], got {:?}",
            weight_map.dims()
        ))
    })?;
    if wb != b || wh != h || ww != w {
        return Err(OmniError::Invalid(format!(
            "laplacian_pyramid_flow_loss: x1_err {:?} spatial/batch mismatch with weight_map {:?}",
            x1_err.dims(),
            weight_map.dims()
        )));
    }
    with_autocast(false, || -> Result<Tensor> {
        let err_f32 = match_dtype(x1_err, DType::F32)?;
        if h < 2 || w < 2 {
            return Ok(err_f32.mul_scalar(0.0)?.mean_all()?);
        }
        let w_f32 = match_dtype(&weight_map.detach(), DType::F32)?;

        let (h0, w0) = ((h / 2) * 2, (w / 2) * 2);
        let trimmed0 = h0 != h || w0 != w;
        let e0 = if trimmed0 { err_f32.narrow(2, 0, h0)?.narrow(3, 0, w0)? } else { err_f32 };
        let wm0 = if trimmed0 {
            normalize_weight_map_f32(&w_f32.narrow(2, 0, h0)?.narrow(3, 0, w0)?)?
        } else {
            w_f32
        };

        let e1 = e0.avg_pool2d(2, 2, 0)?;
        let d0 = e0.sub(&e1.upsample_nearest2d(2)?)?;
        let l0 = weighted_charbonnier_mean(&d0, &wm0)?;

        let (h1, w1) = (h0 / 2, w0 / 2);
        if h1 < 2 || w1 < 2 {
            return Ok(l0);
        }

        let (h1_e, w1_e) = ((h1 / 2) * 2, (w1 / 2) * 2);
        let trimmed1 = h1_e != h1 || w1_e != w1;
        let e1_use = if trimmed1 { e1.narrow(2, 0, h1_e)?.narrow(3, 0, w1_e)? } else { e1 };
        let wm1_raw = {
            let _ng = no_grad();
            wm0.avg_pool2d(2, 2, 0)?
        };
        let wm1 = if trimmed1 {
            normalize_weight_map_f32(&wm1_raw.narrow(2, 0, h1_e)?.narrow(3, 0, w1_e)?)?
        } else {
            wm1_raw
        };

        let e2 = e1_use.avg_pool2d(2, 2, 0)?;
        let d1 = e1_use.sub(&e2.upsample_nearest2d(2)?)?;
        let l1 = weighted_charbonnier_mean(&d1, &wm1)?;
        Ok(l0.add(&l1)?.mul_scalar(0.5)?)
    })
}

/// Exact straight-through soft gradient scaling:
///
/// ```text
/// y = x.detach() + (x - x.detach()) * alpha
/// ```
///
/// Forward output is **bit-identical** to `x` for every finite element in both `F32` and `F16`
/// (`x - x == 0.0`, `0.0 * alpha == 0.0`, `x + 0.0 == x`), while backward gradients with respect to
/// `x` are scaled by exact `alpha in [0.0, 1.0]`.
pub fn scale_grad(x: &Tensor, alpha: f32) -> Result<Tensor> {
    if !alpha.is_finite() || !(0.0..=1.0).contains(&alpha) {
        return Err(OmniError::Invalid(format!(
            "scale_grad: alpha must be finite and in [0.0, 1.0], got {alpha}"
        )));
    }
    if alpha == 1.0 || !x.requires_grad() {
        return Ok(x.clone());
    }
    if alpha == 0.0 {
        return Ok(x.detach());
    }
    let detached = x.detach();
    Ok(detached.add(&x.sub(&detached)?.mul_scalar(alpha)?)?)
}

/// Apply [`scale_grad`] to every tensor in an [`OmniPerceptionContext`] entering dynamics /
/// `ObjectPriorInjector` so Vision → World forward priors remain bit-identical while flow/dynamics
/// gradients back into `encoder + neck` are scaled by `alpha in [0.0, 1.0]`.
pub fn scale_perception_ctx_grad(ctx: &OmniPerceptionContext, alpha: f32) -> Result<OmniPerceptionContext> {
    if !alpha.is_finite() || !(0.0..=1.0).contains(&alpha) {
        return Err(OmniError::Invalid(format!(
            "scale_perception_ctx_grad: alpha must be finite and in [0.0, 1.0], got {alpha}"
        )));
    }
    if alpha == 1.0 {
        return Ok(ctx.clone());
    }
    if alpha == 0.0 {
        return Ok(detach_perception_ctx(ctx));
    }
    Ok(OmniPerceptionContext {
        n3: scale_grad(&ctx.n3, alpha)?,
        n4: scale_grad(&ctx.n4, alpha)?,
        n5: scale_grad(&ctx.n5, alpha)?,
        s3: scale_grad(&ctx.s3, alpha)?,
        s4: scale_grad(&ctx.s4, alpha)?,
        s5: scale_grad(&ctx.s5, alpha)?,
        delta_n3: scale_grad(&ctx.delta_n3, alpha)?,
        scene_vec: scale_grad(&ctx.scene_vec, alpha)?,
    })
}

/// Slice the leading `k` rows of an [`OmniPerceptionContext`] (zero-copy when `k == batch`).
fn slice_perception_ctx(
    ctx: &OmniPerceptionContext,
    k: usize,
    batch: usize,
) -> Result<OmniPerceptionContext> {
    if k == batch {
        return Ok(ctx.clone());
    }
    Ok(OmniPerceptionContext {
        n3: ctx.n3.narrow(0, 0, k)?.contiguous()?,
        n4: ctx.n4.narrow(0, 0, k)?.contiguous()?,
        n5: ctx.n5.narrow(0, 0, k)?.contiguous()?,
        s3: ctx.s3.narrow(0, 0, k)?.contiguous()?,
        s4: ctx.s4.narrow(0, 0, k)?.contiguous()?,
        s5: ctx.s5.narrow(0, 0, k)?.contiguous()?,
        delta_n3: ctx.delta_n3.narrow(0, 0, k)?.contiguous()?,
        scene_vec: ctx.scene_vec.narrow(0, 0, k)?.contiguous()?,
    })
}

/// Evaluate the detached higher-time Straight-Flow endpoint target
/// `x1_ref = x_{t_hi} + (1 - t_hi) * v_teacher(x_{t_hi}, t_hi)` along the SAME `(z0, x1)`
/// interpolant ray on the leading `[0..k]` rows (`t_hi = clamp(t + 0.25, 0.25, 0.90)`), reusing
/// detached `cached_ctx` with ZERO extra encoder/neck passes and ZERO gradient flow into `teacher`.
#[allow(clippy::too_many_arguments)]
pub(super) fn compute_straight_flow_reference(
    teacher: &FoloOmniModel,
    cached_ctx: Option<&OmniPerceptionContext>,
    x1_f32: &Tensor,
    z0: &Tensor,
    ctx_noisy: &Tensor,
    t_vals: &[f32],
    tau_dev: &Tensor,
    action_in: &Tensor,
    memory: Option<&Tensor>,
    k: usize,
    batch: usize,
    latent_space: bool,
    device: Device,
) -> Result<Tensor> {
    let _ng = no_grad();
    let slice_b = |t: &Tensor| -> Result<Tensor> {
        if k == batch { Ok(t.detach()) } else { Ok(t.detach().narrow(0, 0, k)?.contiguous()?) }
    };
    let x1_sub = slice_b(x1_f32)?;
    let z0_sub = slice_b(z0)?;
    let ctx_sub = slice_b(ctx_noisy)?;
    let tau_sub = slice_b(tau_dev)?;
    let act_sub = slice_b(action_in)?;
    let mem_sub = memory.map(&slice_b).transpose()?;
    let pctx_sub = cached_ctx
        .map(|c| {
            let det = detach_perception_ctx(c);
            slice_perception_ctx(&det, k, batch)
        })
        .transpose()?;

    let (t_hi_dev, one_minus_t_hi, x_t_hi) = with_autocast(false, || -> Result<(Tensor, Tensor, Tensor)> {
        let t_hi_vals: Vec<f32> = t_vals[..k].iter().map(|&tv| (tv + 0.25).clamp(0.25, 0.90)).collect();
        let t_hi_dev = to_device_f32(&t_hi_vals, [k], device)?;
        let t_hi_4d = t_hi_dev.reshape([k, 1, 1, 1])?;
        let one_minus_hi = t_hi_4d.rsub_scalar(1.0)?;
        let x_t_hi = one_minus_hi.mul(&z0_sub)?.add(&t_hi_4d.mul(&x1_sub)?)?;
        Ok((t_hi_dev, one_minus_hi, x_t_hi))
    })?;

    let pred_ref = teacher.predict_velocity_omni_opts(
        &x_t_hi,
        &ctx_sub,
        &t_hi_dev,
        &tau_sub,
        &act_sub,
        mem_sub.as_ref(),
        pctx_sub.as_ref(),
        OmniVelocityOpts { emit_future: false, compute_reward_done: false },
    )?;

    with_autocast(false, || -> Result<Tensor> {
        let v_ref_f32 = match_dtype(&pred_ref.velocity, DType::F32)?;
        let x1_ref = x_t_hi.add(&one_minus_t_hi.mul(&v_ref_f32)?)?;
        Ok(if latent_space { x1_ref } else { x1_ref.clamp(-1.0, 1.0)? }.detach())
    })
}

/// Weighted two-point Straight-Flow trajectory rectification loss strictly in `F32`:
/// `mean(W * (x1_pred - x1_ref.detach())^2)`.
pub fn straight_flow_loss(x1_pred: &Tensor, x1_ref: &Tensor, weight_map: &Tensor) -> Result<Tensor> {
    with_autocast(false, || -> Result<Tensor> {
        let p = match_dtype(x1_pred, DType::F32)?;
        let r = match_dtype(&x1_ref.detach(), DType::F32)?;
        let w = match_dtype(&weight_map.detach(), DType::F32)?;
        Ok(p.sub(&r)?.square()?.mul(&w)?.mean_all()?)
    })
}

/// Multi-scale (`P3 + P4 + P5`) self-perceptual feature matching loss combining zero-anchored
/// smooth Charbonnier L1 and epsilon-normalized feature-direction distance
/// `0.5 * ||p / sqrt(||p||^2 + eps) - q / sqrt(||q||^2 + eps)||^2`, weighted by per-sample
/// `t_weight` (`[B, 1, 1, 1]`) strictly in `F32`.
///
/// Matches `1 - cos(p, q)` at ordinary feature norms while guaranteeing exact `0.0` loss and
/// `0.0` gradient for identical vectors `p == q` at any norm (including near-zero and exact zero),
/// with strictly finite `C^infty` derivatives everywhere.
pub(super) fn self_perceptual_feature_loss(
    pred_p345: [&Tensor; 3],
    target_p345: [&Tensor; 3],
    t_weight: &Tensor,
) -> Result<Tensor> {
    const CHARB_EPS_SQ: f32 = 1e-4;
    const CHARB_EPS: f32 = 1e-2;
    const COS_EPS: f32 = 1e-6;

    let scale_loss = |p: &Tensor, q: &Tensor| -> Result<Tensor> {
        let p_f32 = match_dtype(p, DType::F32)?;
        let q_f32 = match_dtype(&q.detach(), DType::F32)?;

        let diff = p_f32.sub(&q_f32)?;
        let charb = diff.square()?.add_scalar(CHARB_EPS_SQ)?.sqrt()?.sub_scalar(CHARB_EPS)?;
        let l_charb = charb.mul(t_weight)?.mean_all()?;

        let norm_p = p_f32.square()?.sum([1], true)?.add_scalar(COS_EPS)?.sqrt()?;
        let norm_q = q_f32.square()?.sum([1], true)?.add_scalar(COS_EPS)?.sqrt()?;
        let p_hat = p_f32.div(&norm_p)?;
        let q_hat = q_f32.div(&norm_q)?;
        let cos_dist = p_hat.sub(&q_hat)?.square()?.sum([1], true)?.mul_scalar(0.5)?;
        let l_cos = cos_dist.mul(t_weight)?.mean_all()?;

        Ok(l_charb.add(&l_cos)?.mul_scalar(0.5)?)
    };

    let l3 = scale_loss(pred_p345[0], target_p345[0])?;
    let l4 = scale_loss(pred_p345[1], target_p345[1])?;
    let l5 = scale_loss(pred_p345[2], target_p345[2])?;
    Ok(l3.add(&l4)?.add(&l5)?.mul_scalar(1.0 / 3.0)?)
}

/// Calibrated V-JEPA future feature pyramid loss aligning `(f3, f4, f5)` with detached clean
/// next-frame `(n3_{t+1}, n4_{t+1}, n5_{t+1})` via Smooth-L1 (Pseudo-Huber) magnitude loss plus
/// optional epsilon-normalized channel cosine direction distance `0.5 * ||p_hat - q_hat||^2`.
///
/// Guarantees exact `0.0` loss and `0.0` gradient when `pred == target` (at any norm, including
/// exact zero), and strictly finite `C^infty` derivatives everywhere.
pub fn jepa_future_feat_loss(
    pred: &FuturePyramid,
    target: &OmniNeckFeatures,
    weight_4d: &Tensor,
    cosine_weight: f32,
) -> Result<Tensor> {
    if !cosine_weight.is_finite() || cosine_weight < 0.0 {
        return Err(OmniError::Invalid(format!(
            "jepa_future_feat_loss: cosine_weight must be finite and >= 0.0, got {cosine_weight}"
        )));
    }
    const COS_EPS: f32 = 1e-6;
    with_autocast(false, || -> Result<Tensor> {
        let weight_f32 = match_dtype(weight_4d, DType::F32)?;
        let scale_loss = |p: &Tensor, t: &Tensor| -> Result<Tensor> {
            let p_f32 = match_dtype(p, DType::F32)?;
            let t_f32 = match_dtype(&t.detach(), DType::F32)?;
            let diff = p_f32.sub(&t_f32)?;
            // Smooth C-infinity Pseudo-Huber (delta = 1.0): ~0.5 * diff^2 near 0, linear |diff| - 1 at infinity.
            let huber = diff.square()?.add_scalar(1.0)?.sqrt()?.sub_scalar(1.0)?;
            let l_huber = huber.mul(&weight_f32)?.mean_all()?;
            if cosine_weight == 0.0 {
                return Ok(l_huber);
            }
            let norm_p = p_f32.square()?.sum([1], true)?.add_scalar(COS_EPS)?.sqrt()?;
            let norm_t = t_f32.square()?.sum([1], true)?.add_scalar(COS_EPS)?.sqrt()?;
            let p_hat = p_f32.div(&norm_p)?;
            let t_hat = t_f32.div(&norm_t)?;
            let cos_dist = p_hat.sub(&t_hat)?.square()?.sum([1], true)?.mul_scalar(0.5)?;
            let l_cos = cos_dist.mul(&weight_f32)?.mean_all()?;
            Ok(l_huber.add(&l_cos.mul_scalar(cosine_weight)?)?)
        };
        let l3 = scale_loss(&pred.f3, &target.n3)?;
        let l4 = scale_loss(&pred.f4, &target.n4)?;
        let l5 = scale_loss(&pred.f5, &target.n5)?;
        Ok(l3.add(&l4)?.add(&l5)?.mul_scalar(1.0 / 3.0)?)
    })
}

/// Evaluate detached 2-half-step shortcut teacher target `0.5 * (v_1 + v_2)` and differentiable
/// student velocity on a deterministic leading `[0..k]` sub-batch, reusing `cached_student_ctx` to
/// avoid redundant encoder/neck passes.
#[allow(clippy::too_many_arguments)]
pub(super) fn compute_omni_shortcut_predictions(
    student: &FoloOmniModel,
    teacher: &FoloOmniModel,
    cached_student_ctx: Option<&OmniPerceptionContext>,
    x1_f32: &Tensor,
    z0: &Tensor,
    ctx_noisy: &Tensor,
    tau_dev: &Tensor,
    action_in: &Tensor,
    memory: Option<&Tensor>,
    batch: usize,
    dt: f32,
    batch_fraction: f32,
    device: Device,
    rng: &mut Rng,
) -> Result<(Tensor, Tensor)> {
    let k = ((batch as f64) * (batch_fraction as f64)).ceil().clamp(1.0, batch as f64) as usize;
    let slice_b = |t: &Tensor| -> Result<Tensor> {
        if k == batch { Ok(t.clone()) } else { Ok(t.narrow(0, 0, k)?.contiguous()?) }
    };

    let x1_sc = slice_b(x1_f32)?;
    let z0_sc = slice_b(z0)?;
    let ctx_sc = slice_b(ctx_noisy)?;
    let tau_sc = slice_b(tau_dev)?;
    let act_sc = slice_b(action_in)?;

    let (t_sc, x_t_sc) = with_autocast(false, || -> Result<(Tensor, Tensor)> {
        let max_t = (1.0f32 - 2.0 * dt).min(0.95 - dt).max(0.0);
        let t_sc = if max_t == 0.0 {
            Tensor::zeros_with([k], DType::F32, device)?
        } else {
            Tensor::rand_uniform_on([k], 0.0, max_t, DType::F32, device, rng)?
        };
        let t_4d = t_sc.reshape([k, 1, 1, 1])?;
        let one_minus = t_4d.rsub_scalar(1.0)?;
        let x_t_sc = one_minus.mul(&z0_sc)?.add(&t_4d.mul(&x1_sc)?)?;
        Ok((t_sc, x_t_sc))
    })?;

    let v_target = {
        let _ng = no_grad();
        let mem_sc_det = memory.map(|m| slice_b(&m.detach())).transpose()?;
        let teacher_ctx = if teacher.config().object_prior {
            Some(teacher.extract_perception_context(&ctx_sc)?)
        } else {
            None
        };
        let no_aux = OmniVelocityOpts { emit_future: false, compute_reward_done: false };
        let out1 = teacher.predict_velocity_omni_opts(
            &x_t_sc,
            &ctx_sc,
            &t_sc,
            &tau_sc,
            &act_sc,
            mem_sc_det.as_ref(),
            teacher_ctx.as_ref(),
            no_aux,
        )?;
        let (v1_f32, x_mid, t_mid) = with_autocast(false, || -> Result<(Tensor, Tensor, Tensor)> {
            let v1 = match_dtype(&out1.velocity, DType::F32)?;
            let x_mid = x_t_sc.add(&v1.mul_scalar(dt)?)?;
            let t_mid = t_sc.add_scalar(dt)?;
            Ok((v1, x_mid, t_mid))
        })?;
        let out2 = teacher.predict_velocity_omni_opts(
            &x_mid,
            &ctx_sc,
            &t_mid,
            &tau_sc,
            &act_sc,
            mem_sc_det.as_ref(),
            teacher_ctx.as_ref(),
            no_aux,
        )?;
        with_autocast(false, || -> Result<Tensor> {
            let v2 = match_dtype(&out2.velocity, DType::F32)?;
            Ok(v1_f32.add(&v2)?.mul_scalar(0.5)?.detach())
        })?
    };

    let mem_sc = memory.map(&slice_b).transpose()?;
    let student_ctx_sc = cached_student_ctx.map(|c| slice_perception_ctx(c, k, batch)).transpose()?;
    let sc_pred = student.predict_velocity_omni_opts(
        &x_t_sc,
        &ctx_sc,
        &t_sc,
        &tau_sc,
        &act_sc,
        mem_sc.as_ref(),
        student_ctx_sc.as_ref(),
        OmniVelocityOpts { emit_future: false, compute_reward_done: false },
    )?;
    Ok((sc_pred.velocity, v_target))
}

#[cfg(test)]
mod tests {
    use folo_core::Tensor;
    use folo_core::rng::Rng;
    use folo_core::testing::{GradCheck, grad_check_with};

    use super::{laplacian_pyramid_flow_loss, scale_grad, self_perceptual_feature_loss, straight_flow_loss};

    #[test]
    fn self_perceptual_feature_loss_grad_check_identity_and_zero_safety() {
        let mut rng = Rng::seed(2026);
        let p3 = Tensor::randn([2, 6, 4, 4], 0.0, 0.5, &mut rng);
        let p4 = Tensor::randn([2, 8, 2, 2], 0.0, 0.5, &mut rng);
        let p5 = Tensor::randn([2, 8, 1, 1], 0.0, 0.5, &mut rng);
        let q3 = Tensor::randn([2, 6, 4, 4], 0.0, 0.5, &mut rng);
        let q4 = Tensor::randn([2, 8, 2, 2], 0.0, 0.5, &mut rng);
        let q5 = Tensor::randn([2, 8, 1, 1], 0.0, 0.5, &mut rng);
        let t_weight = Tensor::from_slice(&[0.25f32, 0.90], [2, 1, 1, 1]).unwrap();

        grad_check_with(
            |xs| {
                Ok(self_perceptual_feature_loss([&xs[0], &xs[1], &xs[2]], [&q3, &q4, &q5], &t_weight)
                    .unwrap())
            },
            &[p3.clone(), p4.clone(), p5.clone()],
            &GradCheck { eps: 1e-3, atol: 2e-3, rtol: 2e-2, max_checks: 24, seed: 17 },
        )
        .unwrap();

        let identical = self_perceptual_feature_loss([&q3, &q4, &q5], [&q3, &q4, &q5], &t_weight)
            .unwrap()
            .item::<f32>()
            .unwrap();
        assert_eq!(identical, 0.0, "ordinary identical vectors must have exact 0.0 loss, got {identical}");

        for scale in [1e-3f32, 0.0f32] {
            let l3 = p3.mul_scalar(scale).unwrap().detach().requires_grad_();
            let l4 = p4.mul_scalar(scale).unwrap().detach().requires_grad_();
            let l5 = p5.mul_scalar(scale).unwrap().detach().requires_grad_();
            let t3 = l3.detach();
            let t4 = l4.detach();
            let t5 = l5.detach();
            let loss = self_perceptual_feature_loss([&l3, &l4, &l5], [&t3, &t4, &t5], &t_weight).unwrap();
            let val = loss.item::<f32>().unwrap();
            assert_eq!(val, 0.0, "scale={scale}: identical vectors must have exact 0.0 loss, got {val}");
            let grads = loss.backward().unwrap();
            for (name, leaf) in [("p3", &l3), ("p4", &l4), ("p5", &l5)] {
                let g = grads.get(leaf).expect("grad present").to_vec::<f32>().unwrap();
                assert!(
                    g.iter().all(|&v| v.is_finite() && v == 0.0),
                    "scale={scale}: identical {name} must have exact 0.0 finite grad"
                );
            }
        }

        let z3 = Tensor::zeros([2, 6, 4, 4]).requires_grad_();
        let z4 = Tensor::zeros([2, 8, 2, 2]).requires_grad_();
        let z5 = Tensor::zeros([2, 8, 1, 1]).requires_grad_();
        let z_loss = self_perceptual_feature_loss([&z3, &z4, &z5], [&q3, &q4, &q5], &t_weight).unwrap();
        let z_val = z_loss.item::<f32>().unwrap();
        assert!(z_val.is_finite() && z_val > 0.0);
        let grads = z_loss.backward().unwrap();
        for (name, leaf) in [("p3", &z3), ("p4", &z4), ("p5", &z5)] {
            let g = grads.get(leaf).expect("grad present").to_vec::<f32>().unwrap();
            assert!(g.iter().all(|v| v.is_finite()), "non-finite zero-pred grad on {name}");
        }
    }

    #[test]
    fn laplacian_pyramid_and_straight_flow_and_scale_grad_unit_grad_checks() {
        let mut rng = Rng::seed(2027);
        let err = Tensor::randn([2, 3, 8, 8], 0.0, 0.5, &mut rng);
        let w_raw = Tensor::rand_uniform([2, 1, 8, 8], 0.5, 2.5, &mut rng);
        let w_mean = w_raw.mean_all().unwrap();
        let w = w_raw.div(&w_mean).unwrap().detach();

        // 1. Laplacian pyramid flow loss finite-diff grad check (even 8x8 and odd 7x7).
        grad_check_with(
            |xs| Ok(laplacian_pyramid_flow_loss(&xs[0], &w).unwrap()),
            std::slice::from_ref(&err),
            &GradCheck { eps: 1e-3, atol: 2e-3, rtol: 2e-2, max_checks: 24, seed: 31 },
        )
        .unwrap();

        let err_odd = Tensor::randn([1, 2, 7, 7], 0.0, 0.5, &mut rng);
        let w_odd = Tensor::ones([1, 1, 7, 7]);
        grad_check_with(
            |xs| Ok(laplacian_pyramid_flow_loss(&xs[0], &w_odd).unwrap()),
            std::slice::from_ref(&err_odd),
            &GradCheck { eps: 1e-3, atol: 2e-3, rtol: 2e-2, max_checks: 16, seed: 32 },
        )
        .unwrap();

        // Exact zero residual -> exact 0.0 loss and 0.0 grad.
        let zero_leaf = Tensor::zeros([1, 3, 8, 8]).requires_grad_();
        let z_lap = laplacian_pyramid_flow_loss(&zero_leaf, &Tensor::ones([1, 1, 8, 8])).unwrap();
        assert_eq!(z_lap.item::<f32>().unwrap(), 0.0);
        let zg = z_lap.backward().unwrap().get(&zero_leaf).unwrap().to_vec::<f32>().unwrap();
        assert!(zg.iter().all(|&v| v == 0.0));

        // 2. Straight-Flow loss finite-diff grad check.
        let x1_ref = Tensor::randn([2, 3, 8, 8], 0.0, 0.5, &mut rng);
        grad_check_with(
            |xs| Ok(straight_flow_loss(&xs[0], &x1_ref, &w).unwrap()),
            std::slice::from_ref(&err),
            &GradCheck { eps: 1e-3, atol: 2e-3, rtol: 2e-2, max_checks: 20, seed: 33 },
        )
        .unwrap();

        // 3. scale_grad bit-identical forward + exact alpha-scaled backward.
        let x = Tensor::randn([2, 4, 4, 4], 0.0, 0.7, &mut rng);
        let x_bits: Vec<u32> = x.to_vec::<f32>().unwrap().into_iter().map(f32::to_bits).collect();
        for alpha in [0.0f32, 0.25, 0.3, 1.0] {
            let leaf = x.detach().requires_grad_();
            let y = scale_grad(&leaf, alpha).unwrap();
            let y_bits: Vec<u32> = y.to_vec::<f32>().unwrap().into_iter().map(f32::to_bits).collect();
            assert_eq!(x_bits, y_bits, "alpha={alpha}: forward must be bit-identical");

            let coef = Tensor::randn(x.dims(), 0.0, 1.0, &mut rng);
            let loss = y.mul(&coef).unwrap().sum_all().unwrap();
            if alpha == 0.0 {
                assert!(!y.requires_grad(), "alpha=0 must detach cleanly with zero tape overhead");
                assert!(!loss.requires_grad(), "alpha=0 loss must not require grad");
            } else {
                let grads = loss.backward().unwrap();
                let c_vals = coef.to_vec::<f32>().unwrap();
                let g_vals = grads.get(&leaf).unwrap().to_vec::<f32>().unwrap();
                for (&g, &c) in g_vals.iter().zip(&c_vals) {
                    assert!((g - c * alpha).abs() < 1e-5, "alpha={alpha}: got {g}, want {}", c * alpha);
                }
            }
        }
    }
}
