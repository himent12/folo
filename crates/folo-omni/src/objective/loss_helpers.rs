//! Internal tensor-math helpers for [`super::OmniObjective`]: shared perception extraction,
//! detection + IoU quality loss, object-weighted flow losses, JEPA feature alignment, shortcut
//! self-consistency distillation, CFG action dropout, and weighted binary CE.

use folo_core::rng::Rng;
use folo_core::{DType, Device, Tensor, no_grad, with_autocast};
use folo_data::world::FrameBox;
use folo_vision::boxes::Xyxy;
use folo_vision::loss::{
    ImageTargets, LossConfig, assign_batch, detection_loss, dual_loss, loss_with_assignment,
};
use folo_vision::model::v2::{HeadOutputV2, iou_quality_loss};
use folo_world::WorldActionConfig;

use crate::error::{OmniError, Result};
use crate::model::{FoloOmniModel, FuturePyramid, OmniNeckFeatures, OmniPerceptionContext};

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
pub(super) fn frame_boxes_to_image_targets(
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
pub(super) fn extract_perception_and_optional_head(
    model: &FoloOmniModel,
    context: &Tensor,
    need_det_head: bool,
    pixel_hw: [usize; 2],
) -> Result<(OmniPerceptionContext, Option<HeadOutputV2>)> {
    let cfg = model.config();
    let c_z = cfg.latent_channels;
    let l = cfg.context_len;
    let (b, _, _, _) = context.dims4()?;
    let ctx_cast = match_dtype(context, model.weight_dtype())?;

    let (neck_last, delta_n3, scene_vec) = if l >= 2 {
        let c_prev = ctx_cast.narrow(1, c_z * (l - 2), c_z)?;
        let c_last = ctx_cast.narrow(1, c_z * (l - 1), c_z)?;
        let pair = Tensor::cat(&[c_prev, c_last], 0)?;
        let pyr_pair = model.encoder.forward(&pair)?;
        let neck_pair = model.neck.forward(&pyr_pair)?;
        let n3_prev = neck_pair.n3.narrow(0, 0, b)?;
        let n3_last = neck_pair.n3.narrow(0, b, b)?;
        let n4_last = neck_pair.n4.narrow(0, b, b)?;
        let n5_last = neck_pair.n5.narrow(0, b, b)?;
        let scene_vec = pyr_pair.scene_vec.narrow(0, b, b)?;
        let delta_n3 = n3_last.sub(&n3_prev)?;
        (OmniNeckFeatures { n3: n3_last, n4: n4_last, n5: n5_last }, delta_n3, scene_vec)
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

/// Compute per-sample mean F32 detection loss (`(o2m_or_dual + iou_quality) / B`) from `head`.
///
/// Always runs in `F32` with autocast disabled for AMP invariance and handles empty-GT batches
/// cleanly without producing `NaN`.
pub(super) fn compute_head_detection_loss(
    head: &HeadOutputV2,
    targets: &[ImageTargets],
    loss_cfg: &LossConfig,
    iou_loss_weight: f32,
    o2m_w: f32,
) -> Result<Tensor> {
    let b = targets.len();
    if b == 0 {
        return Err(OmniError::Invalid("compute_head_detection_loss: empty batch".into()));
    }
    let eff_cfg = LossConfig { reg_max: head.reg_max, ..*loss_cfg };
    with_autocast(false, || -> Result<Tensor> {
        let box_f32 = match_dtype(&head.box_raw, DType::F32)?;
        let cls_f32 = match_dtype(&head.cls_raw, DType::F32)?;
        let want_iou = head.iou_raw.is_some() && iou_loss_weight > 0.0;

        let (o2m, iou_t) = if want_iou {
            let asg = assign_batch(&box_f32, &cls_f32, &head.anchors, targets, &eff_cfg)?;
            if !asg.inputs_finite {
                return Ok(Tensor::scalar(f32::NAN).to_device(cls_f32.device())?);
            }
            let o2m = loss_with_assignment(&box_f32, &cls_f32, &head.anchors, &asg, &eff_cfg)?;
            let iou_raw_f32 = match_dtype(head.iou_raw.as_ref().expect("checked"), DType::F32)?;
            let iou_l =
                iou_quality_loss(&iou_raw_f32, &box_f32, &head.anchors, &asg, head.reg_max, iou_loss_weight)?;
            (o2m, Some(iou_l))
        } else {
            let o2m = detection_loss(&box_f32, &cls_f32, &head.anchors, targets, &eff_cfg)?;
            (o2m, None)
        };

        if !o2m.is_finite() {
            return Ok(o2m.total);
        }

        let mut total = if let Some((o2o_box, o2o_cls)) = &head.o2o {
            let o2o_cfg = eff_cfg.o2o_branch(true);
            let o2o_box_f32 = match_dtype(o2o_box, DType::F32)?;
            let o2o_cls_f32 = match_dtype(o2o_cls, DType::F32)?;
            let o2o = detection_loss(&o2o_box_f32, &o2o_cls_f32, &head.anchors, targets, &o2o_cfg)?;
            if !o2o.is_finite() {
                return Ok(o2o.total);
            }
            dual_loss(&o2m, &o2o, o2m_w)?.total
        } else {
            o2m.total
        };

        if let Some(iou_l) = iou_t {
            total = total.add(&iou_l)?;
        }

        // Convert batch-summed detection loss `B * mean` into batch-size-invariant per-sample mean.
        Ok(if b > 1 { total.mul_scalar(1.0 / (b as f32))? } else { total })
    })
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

/// Low-`t`-weighted `(1 - t)` JEPA future feature pyramid Smooth-L1 (Pseudo-Huber) loss aligning
/// `(f3, f4, f5)` with detached clean next-frame `(n3_{t+1}, n4_{t+1}, n5_{t+1})`.
pub(super) fn jepa_future_feat_loss(
    pred: &FuturePyramid,
    target: &OmniNeckFeatures,
    one_minus_t: &Tensor,
) -> Result<Tensor> {
    let scale_loss = |p: &Tensor, t: &Tensor| -> Result<Tensor> {
        let p_f32 = match_dtype(p, DType::F32)?;
        let t_f32 = match_dtype(&t.detach(), DType::F32)?;
        let diff = p_f32.sub(&t_f32)?;
        // Smooth C-infinity Pseudo-Huber (delta = 1.0): ~0.5 * diff^2 near 0, linear |diff| - 1 at infinity.
        let huber = diff.square()?.add_scalar(1.0)?.sqrt()?.sub_scalar(1.0)?;
        Ok(huber.mul(one_minus_t)?.mean_all()?)
    };
    let l3 = scale_loss(&pred.f3, &target.n3)?;
    let l4 = scale_loss(&pred.f4, &target.n4)?;
    let l5 = scale_loss(&pred.f5, &target.n5)?;
    Ok(l3.add(&l4)?.add(&l5)?.mul_scalar(1.0 / 3.0)?)
}

/// Select a subset of batch rows from a [`FuturePyramid`] (zero-copy clone when all rows selected).
///
/// Promotes `F16` tensors to `F32` before `index_select` so GPU AMP backward (`index_select_backward`)
/// runs in `F32` cleanly without hitting unsupported `F16` scatter kernels.
pub(super) fn select_future_pyramid(
    fp: &FuturePyramid,
    indices: &[u32],
    batch: usize,
) -> Result<FuturePyramid> {
    if indices.len() == batch {
        return Ok(fp.clone());
    }
    let dev = fp.f3.device();
    let idx_cpu = Tensor::from_slice(indices, [indices.len()])?;
    let idx = if dev.is_cpu() { idx_cpu } else { idx_cpu.to_device(dev)? };
    let pick = |t: &Tensor| -> Result<Tensor> {
        let t_f32 = match_dtype(t, DType::F32)?;
        Ok(t_f32.index_select(0, &idx)?)
    };
    Ok(FuturePyramid { f3: pick(&fp.f3)?, f4: pick(&fp.f4)?, f5: pick(&fp.f5)? })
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
        let out1 = teacher.predict_velocity_omni(
            &x_t_sc,
            &ctx_sc,
            &t_sc,
            &tau_sc,
            &act_sc,
            mem_sc_det.as_ref(),
            teacher_ctx.as_ref(),
            false,
        )?;
        let (v1_f32, x_mid, t_mid) = with_autocast(false, || -> Result<(Tensor, Tensor, Tensor)> {
            let v1 = match_dtype(&out1.velocity, DType::F32)?;
            let x_mid = x_t_sc.add(&v1.mul_scalar(dt)?)?;
            let t_mid = t_sc.add_scalar(dt)?;
            Ok((v1, x_mid, t_mid))
        })?;
        let out2 = teacher.predict_velocity_omni(
            &x_mid,
            &ctx_sc,
            &t_mid,
            &tau_sc,
            &act_sc,
            mem_sc_det.as_ref(),
            teacher_ctx.as_ref(),
            false,
        )?;
        with_autocast(false, || -> Result<Tensor> {
            let v2 = match_dtype(&out2.velocity, DType::F32)?;
            Ok(v1_f32.add(&v2)?.mul_scalar(0.5)?.detach())
        })?
    };

    let mem_sc = memory.map(&slice_b).transpose()?;
    let student_ctx_sc = cached_student_ctx.map(|c| slice_perception_ctx(c, k, batch)).transpose()?;
    let sc_pred = student.predict_velocity_omni(
        &x_t_sc,
        &ctx_sc,
        &t_sc,
        &tau_sc,
        &act_sc,
        mem_sc.as_ref(),
        student_ctx_sc.as_ref(),
        false,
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
