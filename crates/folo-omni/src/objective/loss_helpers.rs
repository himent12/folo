//! Internal tensor-math helpers for [`super::OmniObjective`]: shared perception extraction,
//! detection + IoU quality loss, object-weighted flow losses, JEPA feature alignment, shortcut
//! self-consistency distillation, CFG action dropout, and weighted binary CE.

use folo_core::rng::Rng;
use folo_core::{DType, Device, Tensor, no_grad, with_autocast};
use folo_data::world::FrameBox;
use folo_vision::boxes::Xyxy;
use folo_vision::loss::ImageTargets;
use folo_vision::model::v2::HeadOutputV2;
use folo_world::WorldActionConfig;

use crate::error::{OmniError, Result};
use crate::model::{
    FoloOmniModel, FuturePyramid, OmniNeckFeatures, OmniPerceptionContext, OmniVelocityOpts,
    PerceptionPyramid,
};

/// Cast `t` to `target` dtype if it differs (zero-cost clone when matching).
#[inline]
pub(super) fn match_dtype(t: &Tensor, target: DType) -> Result<Tensor> {
    if t.dtype() == target { Ok(t.clone()) } else { Ok(t.to_dtype(target)?) }
}

/// Upload an `f32` host slice to `device` as a tensor of shape `shape`.
pub(super) fn to_device_f32(
    vals: &[f32],
    shape: impl Into<folo_core::Shape>,
    device: Device,
) -> Result<Tensor> {
    let t = Tensor::from_slice(vals, shape)?;
    Ok(if device.is_cpu() { t } else { t.to_device(device)? })
}

/// Convert per-sample normalized [`FrameBox`]es to pixel-space [`ImageTargets`].
pub(crate) fn frame_boxes_to_image_targets(
    boxes_per_sample: &[Vec<FrameBox>],
    pixel_h: u32,
    pixel_w: u32,
    num_classes: usize,
) -> Result<Vec<ImageTargets>> {
    let (fw, fh) = (pixel_w as f32, pixel_h as f32);
    let mut out = Vec::with_capacity(boxes_per_sample.len());
    for (bi, sample) in boxes_per_sample.iter().enumerate() {
        let mut tgt = ImageTargets::default();
        for (k, b) in sample.iter().enumerate() {
            if (b.class_id as usize) >= num_classes {
                return Err(OmniError::Invalid(format!(
                    "sample {bi} box {k}: class_id {} out of range for num_classes={num_classes}",
                    b.class_id
                )));
            }
            if !(b.cx.is_finite() && b.cy.is_finite() && b.w.is_finite() && b.h.is_finite())
                || b.w <= 0.0
                || b.h <= 0.0
            {
                continue;
            }
            let x1 = ((b.cx - b.w * 0.5) * fw).clamp(0.0, fw);
            let y1 = ((b.cy - b.h * 0.5) * fh).clamp(0.0, fh);
            let x2 = ((b.cx + b.w * 0.5) * fw).clamp(0.0, fw);
            let y2 = ((b.cy + b.h * 0.5) * fh).clamp(0.0, fh);
            if x2 > x1 && y2 > y1 {
                tgt.boxes.push(Xyxy::new(x1, y1, x2, y2));
                tgt.labels.push(b.class_id);
            }
        }
        out.push(tgt);
    }
    Ok(out)
}

/// Extract [`OmniPerceptionContext`] AND optionally the full [`HeadOutputV2`] for `c_last` in a
/// single batched pass through `OmniPerceptionEncoder` + `OmniNeck` + `OmniDetectHead`, guaranteeing
/// zero duplicate encoder/neck forward passes during joint training.
///
/// When `prev_n3_reuse` supplies `(live_prev_n3, can_reuse_lane)` from the preceding BPTT step
/// (where `c_prev[bi] == c_last_{k-1}[bi]` on clean non-boundary lanes), skips re-encoding those
/// `c_prev` rows altogether while preserving exact forward values and autograd gradients.
pub(super) fn extract_perception_and_optional_head(
    model: &FoloOmniModel,
    context: &Tensor,
    need_det_head: bool,
    pixel_hw: [usize; 2],
    prev_n3_reuse: Option<(&Tensor, &[bool])>,
) -> Result<(OmniPerceptionContext, Option<HeadOutputV2>)> {
    let cfg = model.config();
    let c_z = cfg.latent_channels;
    let l = cfg.context_len;
    let (b, _, _, _) = context.dims4()?;
    let ctx_cast = match_dtype(context, model.weight_dtype())?;

    let (neck_last, delta_n3, scene_vec) = if l >= 2 {
        let c_last = ctx_cast.narrow(1, c_z * (l - 1), c_z)?;
        let reuse_plan = prev_n3_reuse.and_then(|(prev_n3, mask)| {
            (mask.len() == b).then(|| {
                let dirty: Vec<u32> =
                    mask.iter().enumerate().filter_map(|(bi, &ok)| (!ok).then_some(bi as u32)).collect();
                (prev_n3, dirty)
            })
        });
        match reuse_plan {
            Some((prev_n3, dirty_idx)) if dirty_idx.is_empty() => {
                let pyr_last = model.encoder.forward(&c_last)?;
                let neck_last = model.neck.forward(&pyr_last)?;
                let prev_c = match_dtype(prev_n3, neck_last.n3.dtype())?;
                let delta_n3 = neck_last.n3.sub(&prev_c)?;
                (neck_last, delta_n3, pyr_last.scene_vec)
            }
            Some((prev_n3, dirty_idx)) if dirty_idx.len() < b => {
                let dev = context.device();
                let k_dirty = dirty_idx.len();
                let d_cpu = Tensor::from_slice(&dirty_idx, [k_dirty])?;
                let d_idx = if dev.is_cpu() { d_cpu } else { d_cpu.to_device(dev)? };
                let c_prev = ctx_cast.narrow(1, c_z * (l - 2), c_z)?;
                let c_prev_dirty =
                    match_dtype(&index_select_batch_amp_safe(&c_prev, &d_idx)?, c_last.dtype())?;
                let stacked = Tensor::cat(&[c_prev_dirty, c_last], 0)?;
                let pyr_s = model.encoder.forward(&stacked)?;
                let (neck_last, n3_dirty) =
                    model.neck.forward_pair_offset_last_with_prev_n3(&pyr_s, k_dirty, b)?;
                let scene_vec = pyr_s.scene_vec.narrow(0, k_dirty, b)?;

                let mut merge: Vec<u32> = (0..b as u32).collect();
                for (pos, &lane) in dirty_idx.iter().enumerate() {
                    merge[lane as usize] = (b + pos) as u32;
                }
                let m_cpu = Tensor::from_slice(&merge, [b])?;
                let m_idx = if dev.is_cpu() { m_cpu } else { m_cpu.to_device(dev)? };
                let merged_n3_prev = if prev_n3.dtype() == DType::F16 || n3_dirty.dtype() == DType::F16 {
                    let a = match_dtype(prev_n3, DType::F32)?;
                    let c = match_dtype(&n3_dirty, DType::F32)?;
                    let m = Tensor::cat(&[a, c], 0)?.index_select(0, &m_idx)?;
                    match_dtype(&m, neck_last.n3.dtype())?
                } else {
                    let c = match_dtype(&n3_dirty, prev_n3.dtype())?;
                    let m = Tensor::cat(&[prev_n3.clone(), c], 0)?.index_select(0, &m_idx)?;
                    match_dtype(&m, neck_last.n3.dtype())?
                };
                let delta_n3 = neck_last.n3.sub(&merged_n3_prev)?;
                (neck_last, delta_n3, scene_vec)
            }
            _ => {
                let c_prev = ctx_cast.narrow(1, c_z * (l - 2), c_z)?;
                let pair = Tensor::cat(&[c_prev, c_last], 0)?;
                let pyr_pair = model.encoder.forward(&pair)?;
                let (neck_last, n3_prev) = model.neck.forward_pair_last_with_prev_n3(&pyr_pair, b)?;
                let scene_vec = pyr_pair.scene_vec.narrow(0, b, b)?;
                let delta_n3 = neck_last.n3.sub(&n3_prev)?;
                (neck_last, delta_n3, scene_vec)
            }
        }
    } else {
        let pyr = model.encoder.forward(&ctx_cast)?;
        let neck = model.neck.forward(&pyr)?;
        let delta_n3 = Tensor::zeros_with(neck.n3.dims(), neck.n3.dtype(), neck.n3.device())?;
        (neck, delta_n3, pyr.scene_vec)
    };

    let (head_opt, [cls3, cls4, cls5]) = if need_det_head {
        let (head, cls_maps) = model.detect_head.forward_with_cls_maps(&neck_last, pixel_hw)?;
        (Some(head), cls_maps)
    } else {
        let cls_maps = model.detect_head.forward_cls_maps_only(&neck_last)?;
        (None, cls_maps)
    };

    let s3 = cls3.sigmoid()?;
    let s4 = cls4.sigmoid()?;
    let s5 = cls5.sigmoid()?;
    let ctx = OmniPerceptionContext {
        n3: neck_last.n3,
        n4: neck_last.n4,
        n5: neck_last.n5,
        s3,
        s4,
        s5,
        delta_n3,
        scene_vec,
    };
    Ok((ctx, head_opt))
}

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

/// Multi-scale (`P3 + P4 + P5`) self-perceptual feature matching loss combining zero-anchored
/// smooth Charbonnier L1 and epsilon-normalized feature-direction distance
/// `0.5 * ||p / sqrt(||p||^2 + eps) - q / sqrt(||q||^2 + eps)||^2`, weighted by per-sample
/// `t_weight` (`[B, 1, 1, 1]`) strictly in `F32`.
///
/// Matches `1 - cos(p, q)` at ordinary feature norms while guaranteeing exact `0.0` loss and
/// `0.0` gradient for identical vectors `p == q` at any norm (including near-zero and exact zero),
/// with strictly finite `C^infty` derivatives everywhere.
pub(super) fn self_perceptual_feature_loss(
    pred: &PerceptionPyramid,
    target: &PerceptionPyramid,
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

    let l3 = scale_loss(&pred.p3, &target.p3)?;
    let l4 = scale_loss(&pred.p4, &target.p4)?;
    let l5 = scale_loss(&pred.p5, &target.p5)?;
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

/// Gather batch rows `idx` while promoting `F16` tensors to `F32` first so GPU AMP backward
/// (`index_select_backward`) runs in `F32` cleanly without hitting unsupported `F16` scatter kernels.
fn index_select_batch_amp_safe(t: &Tensor, idx: &Tensor) -> Result<Tensor> {
    if t.dtype() == DType::F16 {
        Ok(t.to_dtype(DType::F32)?.index_select(0, idx)?)
    } else {
        Ok(t.index_select(0, idx)?)
    }
}

/// Select a subset of batch rows from an [`OmniPerceptionContext`] (zero-copy when all rows selected).
fn select_perception_ctx(
    ctx: &OmniPerceptionContext,
    idx: &Tensor,
    selected_len: usize,
    batch: usize,
) -> Result<OmniPerceptionContext> {
    if selected_len == batch {
        return Ok(ctx.clone());
    }
    Ok(OmniPerceptionContext {
        n3: index_select_batch_amp_safe(&ctx.n3, idx)?,
        n4: index_select_batch_amp_safe(&ctx.n4, idx)?,
        n5: index_select_batch_amp_safe(&ctx.n5, idx)?,
        s3: index_select_batch_amp_safe(&ctx.s3, idx)?,
        s4: index_select_batch_amp_safe(&ctx.s4, idx)?,
        s5: index_select_batch_amp_safe(&ctx.s5, idx)?,
        delta_n3: index_select_batch_amp_safe(&ctx.delta_n3, idx)?,
        scene_vec: index_select_batch_amp_safe(&ctx.scene_vec, idx)?,
    })
}

/// Replace `high_indices` rows of `base` with `high`, promoting `F16` tensors to `F32` before
/// `cat + index_select` so GPU AMP backward stays strictly in `F32` and zero gradients flow into
/// the replaced `high_indices` rows of `base`.
pub(super) fn merge_future_pyramids(
    base: &FuturePyramid,
    high: &FuturePyramid,
    high_indices: &[u32],
    batch: usize,
) -> Result<FuturePyramid> {
    if high_indices.is_empty() {
        return Ok(base.clone());
    }
    if high_indices.len() == batch {
        return Ok(high.clone());
    }
    let dev = base.f3.device();
    let mut merge: Vec<u32> = (0..batch as u32).collect();
    for (pos, &lane) in high_indices.iter().enumerate() {
        merge[lane as usize] = (batch + pos) as u32;
    }
    let merge_cpu = Tensor::from_slice(&merge, [batch])?;
    let merge_idx = if dev.is_cpu() { merge_cpu } else { merge_cpu.to_device(dev)? };
    let merge_lvl = |b_lvl: &Tensor, h_lvl: &Tensor| -> Result<Tensor> {
        let b_f32 = match_dtype(b_lvl, DType::F32)?;
        let h_f32 = match_dtype(h_lvl, DType::F32)?;
        Ok(Tensor::cat(&[b_f32, h_f32], 0)?.index_select(0, &merge_idx)?)
    };
    Ok(FuturePyramid {
        f3: merge_lvl(&base.f3, &high.f3)?,
        f4: merge_lvl(&base.f4, &high.f4)?,
        f5: merge_lvl(&base.f5, &high.f5)?,
    })
}

/// Assemble detached clean next-frame neck features (`target_neck`) for JEPA `future_feat` by
/// reusing uncorrupted (`!corrupted_mask[bi]`) rows of `raw_corrupt_neck` (already computed during
/// `TemporalOcclusionTraining` before `PredictiveFusionGate`) and running `no_grad` `encoder +
/// neck` ONLY on the corrupted subset rows.
pub(super) fn build_target_neck_reusing_clean_rows(
    model: &FoloOmniModel,
    x1_f32: &Tensor,
    raw_corrupt_neck: &OmniNeckFeatures,
    corrupted_mask: &[bool],
) -> Result<OmniNeckFeatures> {
    let _ng = no_grad();
    let b = corrupted_mask.len();
    let corr_idx: Vec<u32> =
        corrupted_mask.iter().enumerate().filter_map(|(bi, &c)| c.then_some(bi as u32)).collect();
    if corr_idx.is_empty() {
        return Ok(OmniNeckFeatures {
            n3: raw_corrupt_neck.n3.detach(),
            n4: raw_corrupt_neck.n4.detach(),
            n5: raw_corrupt_neck.n5.detach(),
        });
    }
    if corr_idx.len() == b {
        let x1_cast = match_dtype(x1_f32, model.weight_dtype())?;
        let pyr_next = model.encoder.forward(&x1_cast)?;
        return model.neck.forward(&pyr_next);
    }

    let dev = x1_f32.device();
    let k = corr_idx.len();
    let idx_cpu = Tensor::from_slice(&corr_idx, [k])?;
    let idx_dev = if dev.is_cpu() { idx_cpu } else { idx_cpu.to_device(dev)? };
    let x1_sub = x1_f32.index_select(0, &idx_dev)?;
    let x1_sub_cast = match_dtype(&x1_sub, model.weight_dtype())?;
    let corr_pyr = model.encoder.forward(&x1_sub_cast)?;
    let corr_neck = model.neck.forward(&corr_pyr)?;

    let mut merge: Vec<u32> = (0..b as u32).collect();
    for (pos, &lane) in corr_idx.iter().enumerate() {
        merge[lane as usize] = (b + pos) as u32;
    }
    let merge_cpu = Tensor::from_slice(&merge, [b])?;
    let merge_idx = if dev.is_cpu() { merge_cpu } else { merge_cpu.to_device(dev)? };

    let merge_lvl = |raw_lvl: &Tensor, corr_lvl: &Tensor| -> Result<Tensor> {
        let r_det = raw_lvl.detach();
        let c_det = match_dtype(&corr_lvl.detach(), r_det.dtype())?;
        Ok(Tensor::cat(&[r_det, c_det], 0)?.index_select(0, &merge_idx)?)
    };
    Ok(OmniNeckFeatures {
        n3: merge_lvl(&raw_corrupt_neck.n3, &corr_neck.n3)?,
        n4: merge_lvl(&raw_corrupt_neck.n4, &corr_neck.n4)?,
        n5: merge_lvl(&raw_corrupt_neck.n5, &corr_neck.n5)?,
    })
}

/// Compute a strictly causal high-`t` (`t > 0.5`) [`FuturePyramid`] on `high_t_idx` with ZERO
/// ground-truth `x1` leakage by synthesizing `x_t_hat = (1 - t) * z0 + t * x1_hat_causal.detach()`
/// from a `no_grad` `t = 0, z0 = 0` self-prediction (reusing `x1_hat_causal_hi` already sliced to
/// `high_t_idx` from `TemporalOcclusionTraining` when available) and running only the dynamics
/// encoder + bottleneck (`predict_future_pyramid_only`).
#[allow(clippy::too_many_arguments)]
pub(super) fn compute_causal_high_t_future_pyramid(
    model: &FoloOmniModel,
    x1_hat_causal_hi: Option<&Tensor>,
    z0: &Tensor,
    ctx_noisy: &Tensor,
    t_vals: &[f32],
    tau_dev: &Tensor,
    action_in: &Tensor,
    memory: Option<&Tensor>,
    perception_ctx: Option<&OmniPerceptionContext>,
    high_t_idx: &[u32],
    batch: usize,
    device: Device,
) -> Result<FuturePyramid> {
    let k = high_t_idx.len();
    debug_assert!(k > 0 && k <= batch);
    let all_high = k == batch;

    let idx_dev = if all_high {
        None
    } else {
        let idx_cpu = Tensor::from_slice(high_t_idx, [k])?;
        Some(if device.is_cpu() { idx_cpu } else { idx_cpu.to_device(device)? })
    };
    let pick = |t: &Tensor| -> Result<Tensor> {
        match &idx_dev {
            Some(idx) => index_select_batch_amp_safe(t, idx),
            None => Ok(t.clone()),
        }
    };

    let z0_hi = pick(z0)?;
    let ctx_hi = pick(ctx_noisy)?;
    let tau_hi = pick(tau_dev)?;
    let act_hi = pick(action_in)?;
    let mem_hi = memory.map(&pick).transpose()?;
    let pctx_hi = match (perception_ctx, &idx_dev) {
        (Some(p), Some(idx)) => Some(select_perception_ctx(p, idx, k, batch)?),
        (Some(p), None) => Some(p.clone()),
        (None, _) => None,
    };

    let x1_hat_hi = if let Some(hi) = x1_hat_causal_hi {
        hi.detach()
    } else {
        let _ng = no_grad();
        let z0_det = Tensor::zeros_with(z0_hi.dims(), DType::F32, device)?;
        let t_zero = Tensor::zeros_with([k], DType::F32, device)?;
        let mem_hi_det = mem_hi.as_ref().map(Tensor::detach);
        let pctx_hi_det = pctx_hi.as_ref().map(detach_perception_ctx);
        let prior_sub = model.predict_velocity_omni_opts(
            &z0_det,
            &ctx_hi,
            &t_zero,
            &tau_hi,
            &act_hi,
            mem_hi_det.as_ref(),
            pctx_hi_det.as_ref(),
            OmniVelocityOpts { emit_future: false, compute_reward_done: false },
        )?;
        with_autocast(false, || -> Result<Tensor> {
            let v_f32 = match_dtype(&prior_sub.velocity, DType::F32)?;
            let clamped = if model.config().latent_space { v_f32 } else { v_f32.clamp(-1.0, 1.0)? };
            Ok(clamped.detach())
        })?
    };

    let (t_hi_dev, x_t_hat) = with_autocast(false, || -> Result<(Tensor, Tensor)> {
        let t_hi_vals: Vec<f32> = high_t_idx.iter().map(|&i| t_vals[i as usize]).collect();
        let t_hi_dev = to_device_f32(&t_hi_vals, [k], device)?;
        let t_hi_4d = t_hi_dev.reshape([k, 1, 1, 1])?;
        let one_minus_hi = t_hi_4d.rsub_scalar(1.0)?;
        let x_t_hat = one_minus_hi.mul(&z0_hi)?.add(&t_hi_4d.mul(&x1_hat_hi)?)?.detach();
        Ok((t_hi_dev, x_t_hat))
    })?;

    model.predict_future_pyramid_only(
        &x_t_hat,
        &ctx_hi,
        &t_hi_dev,
        &tau_hi,
        &act_hi,
        mem_hi.as_ref(),
        pctx_hi.as_ref(),
    )
}

/// Detach every tensor in an [`OmniPerceptionContext`] for `no_grad` causal prior reuse.
pub(super) fn detach_perception_ctx(ctx: &OmniPerceptionContext) -> OmniPerceptionContext {
    OmniPerceptionContext {
        n3: ctx.n3.detach(),
        n4: ctx.n4.detach(),
        n5: ctx.n5.detach(),
        s3: ctx.s3.detach(),
        s4: ctx.s4.detach(),
        s5: ctx.s5.detach(),
        delta_n3: ctx.delta_n3.detach(),
        scene_vec: ctx.scene_vec.detach(),
    }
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

/// Apply classifier-free guidance (CFG) action dropout to discrete or continuous action tensors.
pub(super) fn apply_cfg_dropout(
    action: &Tensor,
    cfg: &WorldActionConfig,
    batch: usize,
    context_len: usize,
    drop_prob: f32,
    device: Device,
    rng: &mut Rng,
) -> Result<Tensor> {
    if drop_prob <= 0.0 {
        return Ok(if action.device() == device { action.clone() } else { action.to_device(device)? });
    }
    let mut dropped = vec![false; batch];
    let mut any = false;
    for flag in &mut dropped {
        if rng.next_f32() < drop_prob {
            *flag = true;
            any = true;
        }
    }
    let action_dev = if action.device() == device { action.clone() } else { action.to_device(device)? };
    if !any {
        return Ok(action_dev);
    }
    match *cfg {
        WorldActionConfig::Discrete { num_actions } => {
            if !matches!(action_dev.dtype(), DType::U32 | DType::I64) {
                return Err(OmniError::Invalid(format!(
                    "discrete action must be U32 or I64, got {}",
                    action_dev.dtype()
                )));
            }
            let drop_u32: Vec<u32> = dropped.iter().map(|&d| u32::from(d)).collect();
            let drop_idx = match action_dev.dims() {
                [b] if *b == batch => {
                    let t = Tensor::from_vec(drop_u32, [1, batch])?;
                    if device.is_cpu() { t } else { t.to_device(device)? }
                }
                [b, l] if *b == batch && (*l == context_len || *l == 1) => {
                    let t = Tensor::from_vec(drop_u32, [1, batch, 1])?;
                    let t = if device.is_cpu() { t } else { t.to_device(device)? };
                    t.broadcast_to([1, batch, *l])?
                }
                dims => {
                    return Err(OmniError::Invalid(format!(
                        "discrete action shape {dims:?} incompatible with batch={batch}, context_len={context_len}"
                    )));
                }
            };
            let null_act =
                Tensor::full_with(action_dev.dims(), num_actions as f64, action_dev.dtype(), device)?;
            let stacked = Tensor::stack(&[action_dev, null_act], 0)?;
            Ok(stacked.gather(0, &drop_idx)?.squeeze(0)?)
        }
        WorldActionConfig::Continuous { dim } => {
            let keep: Vec<f32> = dropped.iter().map(|&d| if d { 0.0 } else { 1.0 }).collect();
            match action_dev.dims() {
                [b, d] if *b == batch && *d == dim => {
                    let flag = match_dtype(&to_device_f32(&keep, [batch, 1], device)?, action_dev.dtype())?;
                    let masked = action_dev.mul(&flag)?;
                    Ok(Tensor::cat(&[masked, flag], 1)?)
                }
                [b, d] if *b == batch && *d == dim + 1 => {
                    let mask = match_dtype(&to_device_f32(&keep, [batch, 1], device)?, action_dev.dtype())?;
                    Ok(action_dev.mul(&mask)?)
                }
                [b, l, d] if *b == batch && *l == context_len && *d == dim => {
                    let flag = to_device_f32(&keep, [batch, 1, 1], device)?
                        .broadcast_to([batch, *l, 1])?
                        .contiguous()?;
                    let flag = match_dtype(&flag, action_dev.dtype())?;
                    let masked = action_dev.mul(&flag)?;
                    Ok(Tensor::cat(&[masked, flag], 2)?)
                }
                [b, l, d] if *b == batch && *l == context_len && *d == dim + 1 => {
                    let mask =
                        match_dtype(&to_device_f32(&keep, [batch, 1, 1], device)?, action_dev.dtype())?;
                    Ok(action_dev.mul(&mask)?)
                }
                dims => Err(OmniError::Invalid(format!(
                    "continuous action shape {dims:?} != [{batch}, {dim}|{}] or [{batch}, {context_len}, {dim}|{}]",
                    dim + 1,
                    dim + 1
                ))),
            }
        }
    }
}

/// Build `[B, 2]` weighted one-hot targets for 2-class termination (`done`) cross-entropy.
pub(super) fn build_binary_one_hot_weighted(
    done_target: &Tensor,
    batch: usize,
    pos_weight: f32,
    device: Device,
) -> Result<Tensor> {
    if !matches!(done_target.dtype(), DType::U8 | DType::U32 | DType::I64) {
        return Err(OmniError::Invalid(format!(
            "done_target must be U8/U32/I64, got {}",
            done_target.dtype()
        )));
    }
    if done_target.numel() != batch {
        return Err(OmniError::Invalid(format!(
            "done_target length {} does not match batch size {batch}",
            done_target.numel()
        )));
    }
    let on_dev =
        if done_target.device() == device { done_target.clone() } else { done_target.to_device(device)? };
    let flat = on_dev.contiguous()?.reshape([batch, 1])?.to_dtype(DType::F32)?;
    let zero = Tensor::zeros_with([1, 1], DType::F32, device)?;
    let is_done = flat.ne(&zero)?;
    let col0 = is_done.rsub_scalar(1.0)?;
    let col1 = if pos_weight == 1.0 { is_done } else { is_done.mul_scalar(pos_weight)? };
    Ok(Tensor::cat(&[col0, col1], 1)?)
}

#[cfg(test)]
mod tests {
    use folo_core::Tensor;
    use folo_core::rng::Rng;
    use folo_core::testing::{GradCheck, grad_check_with};

    use crate::model::PerceptionPyramid;

    use super::self_perceptual_feature_loss;

    fn make_pyr(p3: Tensor, p4: Tensor, p5: Tensor) -> PerceptionPyramid {
        let b = p3.dims()[0];
        let dummy = Tensor::zeros([b, 1, 1, 1]);
        PerceptionPyramid {
            s0: dummy.clone(),
            s1: dummy.clone(),
            s2: dummy,
            p3,
            p4,
            p5,
            scene_vec: Tensor::zeros([b, 2]),
        }
    }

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

        // 1. Finite-difference gradient check across all three scales (P3, P4, P5).
        let target = make_pyr(q3.clone(), q4.clone(), q5.clone());
        grad_check_with(
            |xs| {
                let pred = make_pyr(xs[0].clone(), xs[1].clone(), xs[2].clone());
                Ok(self_perceptual_feature_loss(&pred, &target, &t_weight).unwrap())
            },
            &[p3.clone(), p4.clone(), p5.clone()],
            &GradCheck { eps: 1e-3, atol: 2e-3, rtol: 2e-2, max_checks: 24, seed: 17 },
        )
        .unwrap();

        // 2. Exact reconstruction identity at ordinary, near-zero (1e-3), and exact-zero norms:
        //    identical vectors must yield exact 0.0 loss AND exact 0.0 gradient everywhere.
        let identical =
            self_perceptual_feature_loss(&target, &target, &t_weight).unwrap().item::<f32>().unwrap();
        assert_eq!(identical, 0.0, "ordinary identical vectors must have exact 0.0 loss, got {identical}");

        for scale in [1e-3f32, 0.0f32] {
            let l3 = p3.mul_scalar(scale).unwrap().detach().requires_grad_();
            let l4 = p4.mul_scalar(scale).unwrap().detach().requires_grad_();
            let l5 = p5.mul_scalar(scale).unwrap().detach().requires_grad_();
            let pred_pyr = make_pyr(l3.clone(), l4.clone(), l5.clone());
            let tgt_pyr = make_pyr(l3.detach(), l4.detach(), l5.detach());
            let loss = self_perceptual_feature_loss(&pred_pyr, &tgt_pyr, &t_weight).unwrap();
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

        // 3. Zero-prediction vs non-zero target: strictly finite loss and gradients (no NaN/Inf).
        let z3 = Tensor::zeros([2, 6, 4, 4]).requires_grad_();
        let z4 = Tensor::zeros([2, 8, 2, 2]).requires_grad_();
        let z5 = Tensor::zeros([2, 8, 1, 1]).requires_grad_();
        let zero_pyr = make_pyr(z3.clone(), z4.clone(), z5.clone());
        let z_loss = self_perceptual_feature_loss(&zero_pyr, &target, &t_weight).unwrap();
        let z_val = z_loss.item::<f32>().unwrap();
        assert!(
            z_val.is_finite() && z_val > 0.0,
            "zero-pred perceptual loss must be positive finite, got {z_val}"
        );
        let grads = z_loss.backward().unwrap();
        for (name, leaf) in [("p3", &z3), ("p4", &z4), ("p5", &z5)] {
            let g = grads.get(leaf).expect("grad present").to_vec::<f32>().unwrap();
            assert!(g.iter().all(|v| v.is_finite()), "non-finite zero-pred grad on {name}");
        }
    }
}
