//! Lightweight tensor conversion, target parsing, CFG action dropout, and binary target helpers
//! shared across [`super::OmniObjective`] submodules.

use folo_core::rng::Rng;
use folo_core::{DType, Device, Tensor, no_grad};
use folo_data::world::FrameBox;
use folo_vision::boxes::Xyxy;
use folo_vision::loss::{ImageTargets, targets_from_normalized_with_weights};
use folo_vision::model::v2::HeadOutputV2;
use folo_world::WorldActionConfig;

use super::temporal::index_select_batch_amp_safe;
use crate::error::{OmniError, Result, bail_omni, ensure_omni};
use crate::model::action_prior::{ACTION_PRIOR_LOG_STD_MAX, ACTION_PRIOR_LOG_STD_MIN, ActionPriorOutput};
use crate::model::{FoloOmniModel, OmniNeckFeatures};

const HALF_LN_TWO_PI: f32 = 0.918_938_5;

/// Cast `t` to `target` dtype if it differs (zero-cost clone when matching).
#[inline]
pub(super) fn match_dtype(t: &Tensor, target: DType) -> Result<Tensor> {
    if t.dtype() == target { Ok(t.clone()) } else { Ok(t.to_dtype(target)?) }
}

/// Detach `t` and promote to `DType::F32` if needed.
#[inline]
pub(super) fn detach_f32(t: &Tensor) -> Result<Tensor> {
    let d = t.detach();
    if d.dtype() == DType::F32 { Ok(d) } else { Ok(d.to_dtype(DType::F32)?) }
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
    ensure_omni!(context_len >= 1, "apply_current_action_dropout: context_len must be >= 1");
    if drop_prob <= 0.0 {
        return Ok(if action.device() == device { action.clone() } else { action.to_device(device)? });
    }
    let dropped: Vec<bool> = (0..batch).map(|_| rng.next_f32() < drop_prob).collect();
    let action_dev = if action.device() == device { action.clone() } else { action.to_device(device)? };
    if !dropped.iter().any(|&d| d) {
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
            let to_dev =
                |t: Tensor| -> Result<Tensor> { Ok(if device.is_cpu() { t } else { t.to_device(device)? }) };
            let drop_idx = match action_dev.dims() {
                [b] if *b == batch => to_dev(Tensor::from_vec(drop_u32, [1, batch])?)?,
                [b, l] if *b == batch && (*l == context_len || *l == 1) => {
                    to_dev(Tensor::from_vec(drop_u32, [1, batch, 1])?)?.broadcast_to([1, batch, *l])?
                }
                dims => {
                    return Err(OmniError::Invalid(format!(
                        "discrete action shape {dims:?} incompatible with batch={batch}, context_len={context_len}"
                    )));
                }
            };
            let null_act =
                Tensor::full_with(action_dev.dims(), num_actions as f64, action_dev.dtype(), device)?;
            Ok(Tensor::stack(&[action_dev, null_act], 0)?.gather(0, &drop_idx)?.squeeze(0)?)
        }
        WorldActionConfig::Continuous { dim } => {
            let keep: Vec<f32> = dropped.iter().map(|&d| if d { 0.0 } else { 1.0 }).collect();
            let dt = action_dev.dtype();
            match *action_dev.dims() {
                [b, d] if b == batch && (d == dim || d == dim + 1) => {
                    let mask = match_dtype(&to_device_f32(&keep, [batch, 1], device)?, dt)?;
                    let masked = action_dev.mul(&mask)?;
                    Ok(if d == dim { Tensor::cat(&[masked, mask], 1)? } else { masked })
                }
                [b, l, d] if b == batch && l == context_len && (d == dim || d == dim + 1) => {
                    let base = to_device_f32(&keep, [batch, 1, 1], device)?;
                    let mask = if d == dim {
                        match_dtype(&base.broadcast_to([batch, l, 1])?.contiguous()?, dt)?
                    } else {
                        match_dtype(&base, dt)?
                    };
                    let masked = action_dev.mul(&mask)?;
                    Ok(if d == dim { Tensor::cat(&[masked, mask], 2)? } else { masked })
                }
                ref dims => Err(OmniError::Invalid(format!(
                    "continuous action shape {dims:?} != [{batch}, {dim}|{}] or [{batch}, {context_len}, {dim}|{}]",
                    dim + 1,
                    dim + 1
                ))),
            }
        }
    }
}

/// Apply suffix-only action dropout to discrete or continuous action tensors: drops ONLY the
/// current/future action slot `L - 1` to the CFG null token while keeping past slots `0..L-1`
/// intact, directly matching `TemporalDetectEngine`'s `[a_{t-L+2}, ..., a_t, NULL]` inference
/// distribution.
///
/// Consumes zero RNG draws when `drop_prob <= 0.0`.
pub fn apply_current_action_dropout(
    action: &Tensor,
    cfg: &WorldActionConfig,
    batch: usize,
    context_len: usize,
    drop_prob: f32,
    device: Device,
    rng: &mut Rng,
) -> Result<Tensor> {
    ensure_omni!(context_len >= 1, "apply_current_action_dropout: context_len must be >= 1");
    if drop_prob <= 0.0 {
        return Ok(if action.device() == device { action.clone() } else { action.to_device(device)? });
    }
    let dropped: Vec<bool> = (0..batch).map(|_| rng.next_f32() < drop_prob).collect();
    let action_dev = if action.device() == device { action.clone() } else { action.to_device(device)? };
    if !dropped.iter().any(|&d| d) {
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
            let to_dev =
                |t: Tensor| -> Result<Tensor> { Ok(if device.is_cpu() { t } else { t.to_device(device)? }) };
            match action_dev.dims() {
                [b] if *b == batch => {
                    let drop_idx = to_dev(Tensor::from_vec(drop_u32, [1, batch])?)?;
                    let null_act =
                        Tensor::full_with([batch], num_actions as f64, action_dev.dtype(), device)?;
                    Ok(Tensor::stack(&[action_dev, null_act], 0)?.gather(0, &drop_idx)?.squeeze(0)?)
                }
                [b, l] if *b == batch && *l >= 1 && (*l == context_len || *l == 1) => {
                    let drop_idx = to_dev(Tensor::from_vec(drop_u32, [1, batch, 1])?)?;
                    let last = action_dev.narrow(1, l - 1, 1)?;
                    let null_last =
                        Tensor::full_with([batch, 1], num_actions as f64, action_dev.dtype(), device)?;
                    let masked_last =
                        Tensor::stack(&[last, null_last], 0)?.gather(0, &drop_idx)?.squeeze(0)?;
                    if *l == 1 {
                        Ok(masked_last)
                    } else {
                        Ok(Tensor::cat(&[action_dev.narrow(1, 0, l - 1)?, masked_last], 1)?)
                    }
                }
                dims => Err(OmniError::Invalid(format!(
                    "discrete action shape {dims:?} incompatible with batch={batch}, context_len={context_len}"
                ))),
            }
        }
        WorldActionConfig::Continuous { dim } => {
            let dt = action_dev.dtype();
            let drop_u32: Vec<u32> = dropped.iter().map(|&d| u32::from(d)).collect();
            let to_dev_u32 =
                |t: Tensor| -> Result<Tensor> { Ok(if device.is_cpu() { t } else { t.to_device(device)? }) };
            match *action_dev.dims() {
                [b, d] if b == batch && (d == dim || d == dim + 1) => {
                    let full = if d == dim {
                        let ones = Tensor::full_with([batch, 1], 1.0, dt, device)?;
                        Tensor::cat(&[action_dev, ones], 1)?
                    } else {
                        action_dev
                    };
                    let zeros = Tensor::zeros_with([batch, dim + 1], dt, device)?;
                    let drop_idx = to_dev_u32(Tensor::from_vec(drop_u32, [1, batch, 1])?)?.broadcast_to([
                        1,
                        batch,
                        dim + 1,
                    ])?;
                    Ok(Tensor::stack(&[full, zeros], 0)?.gather(0, &drop_idx)?.squeeze(0)?)
                }
                [b, l, d]
                    if b == batch && l >= 1 && (l == context_len || l == 1) && (d == dim || d == dim + 1) =>
                {
                    let full = if d == dim {
                        let ones = Tensor::full_with([batch, l, 1], 1.0, dt, device)?;
                        Tensor::cat(&[action_dev, ones], 2)?
                    } else {
                        action_dev
                    };
                    let last = full.narrow(1, l - 1, 1)?;
                    let zeros = Tensor::zeros_with([batch, 1, dim + 1], dt, device)?;
                    let drop_idx = to_dev_u32(Tensor::from_vec(drop_u32, [1, batch, 1, 1])?)?
                        .broadcast_to([1, batch, 1, dim + 1])?;
                    let masked_last = Tensor::stack(&[last, zeros], 0)?.gather(0, &drop_idx)?.squeeze(0)?;
                    if l == 1 {
                        Ok(masked_last)
                    } else {
                        Ok(Tensor::cat(&[full.narrow(1, 0, l - 1)?, masked_last], 1)?)
                    }
                }
                ref dims => Err(OmniError::Invalid(format!(
                    "continuous action shape {dims:?} != [{batch}, {dim}|{}] or [{batch}, {context_len}, {dim}|{}]",
                    dim + 1,
                    dim + 1
                ))),
            }
        }
    }
}

/// Extract past-only action slice `0..L-1` from a training `action` tensor (returning `None` when
/// `context_len == 1` or when `action` carries only a single current step with no past history).
pub(super) fn extract_past_actions_for_prior(
    action: &Tensor,
    cfg: &WorldActionConfig,
    context_len: usize,
) -> Result<Option<Tensor>> {
    if context_len <= 1 {
        return Ok(None);
    }
    let past_len = context_len - 1;
    match cfg {
        WorldActionConfig::Discrete { .. } => match action.dims() {
            [_, l] if *l == context_len => Ok(Some(action.narrow(1, 0, past_len)?)),
            [_] | [_, 1] => Ok(None),
            dims => bail_omni!(
                "ActionPriorHead training: discrete action shape {dims:?} incompatible with context_len={context_len}"
            ),
        },
        WorldActionConfig::Continuous { dim } => match *action.dims() {
            [_, l, d] if l == context_len && (d == *dim || d == dim + 1) => {
                Ok(Some(action.narrow(1, 0, past_len)?))
            }
            [_, d] if d == *dim || d == dim + 1 => Ok(None),
            [_, 1, d] if d == *dim || d == dim + 1 => Ok(None),
            ref dims => bail_omni!(
                "ActionPriorHead training: continuous action shape {dims:?} incompatible with context_len={context_len}, dim={dim}"
            ),
        },
    }
}

/// Supervise [`ActionPriorOutput`] strictly in `F32` against the un-dropped current action slot
/// `L - 1` (masked cross-entropy for discrete, masked diagonal Gaussian NLL for continuous).
pub(super) fn compute_action_prior_loss(
    pred: &ActionPriorOutput,
    action: &Tensor,
    action_cfg: &WorldActionConfig,
    batch: usize,
    context_len: usize,
    device: Device,
) -> Result<Tensor> {
    let act_dev = if action.device() == device { action.clone() } else { action.to_device(device)? };
    match (pred, action_cfg) {
        (ActionPriorOutput::Discrete { logits }, WorldActionConfig::Discrete { num_actions }) => {
            if !matches!(act_dev.dtype(), DType::U32 | DType::I64) {
                bail_omni!("action_prior loss: discrete action must be U32 or I64, got {}", act_dev.dtype());
            }
            let cur = match act_dev.dims() {
                [b] if *b == batch => act_dev,
                [b, l] if *b == batch && (*l == context_len || *l == 1) => {
                    act_dev.narrow(1, l - 1, 1)?.reshape([batch])?
                }
                dims => bail_omni!(
                    "action_prior loss: discrete action shape {dims:?} incompatible with batch={batch}, context_len={context_len}"
                ),
            };
            let cur_f32 = cur.to_dtype(DType::F32)?;
            let ge_zero = cur_f32.ge(&Tensor::zeros_with([batch], DType::F32, device)?)?;
            let lt_num = cur_f32.lt(&Tensor::full_with([batch], *num_actions as f64, DType::F32, device)?)?;
            let valid_f = ge_zero.mul(&lt_num)?;
            let safe_idx = cur_f32
                .clamp(0.0, num_actions.saturating_sub(1) as f32)?
                .to_dtype(DType::U32)?
                .reshape([batch, 1])?;
            let log_probs = match_dtype(logits, DType::F32)?.log_softmax(-1)?;
            let nll = log_probs.gather(1, &safe_idx)?.reshape([batch])?.neg()?;
            let denom = valid_f.sum_all()?.maximum_scalar(1.0)?;
            Ok(nll.mul(&valid_f)?.sum_all()?.div(&denom)?)
        }
        (ActionPriorOutput::Continuous { mean, log_std }, WorldActionConfig::Continuous { dim }) => {
            let act_f32 = match_dtype(&act_dev, DType::F32)?;
            let (target, valid_opt) = match *act_f32.dims() {
                [b, d] if b == batch && d == *dim => (act_f32, None),
                [b, d] if b == batch && d == dim + 1 => {
                    let tgt = act_f32.narrow(1, 0, *dim)?;
                    let flag = act_f32.narrow(1, *dim, 1)?.reshape([batch])?;
                    let valid = flag.gt(&Tensor::zeros_with([batch], DType::F32, device)?)?;
                    (tgt, Some(valid))
                }
                [b, l, d] if b == batch && (l == context_len || l == 1) && d == *dim => {
                    (act_f32.narrow(1, l - 1, 1)?.reshape([batch, *dim])?, None)
                }
                [b, l, d] if b == batch && (l == context_len || l == 1) && d == dim + 1 => {
                    let last = act_f32.narrow(1, l - 1, 1)?.reshape([batch, dim + 1])?;
                    let tgt = last.narrow(1, 0, *dim)?;
                    let flag = last.narrow(1, *dim, 1)?.reshape([batch])?;
                    let valid = flag.gt(&Tensor::zeros_with([batch], DType::F32, device)?)?;
                    (tgt, Some(valid))
                }
                ref dims => bail_omni!(
                    "action_prior loss: continuous action shape {dims:?} incompatible with batch={batch}, context_len={context_len}, dim={dim}"
                ),
            };
            let mean_f32 = match_dtype(mean, DType::F32)?;
            let log_std_c = match_dtype(log_std, DType::F32)?
                .clamp(ACTION_PRIOR_LOG_STD_MIN, ACTION_PRIOR_LOG_STD_MAX)?;
            let inv_std = log_std_c.neg()?.exp()?;
            // Replace masked rows (`flag <= 0`) with detached `mean_f32` BEFORE residual subtraction
            // so non-finite or overflow-prone masked payloads can never poison loss or gradients.
            let safe_target = match &valid_opt {
                Some(valid_f) => {
                    let sel = valid_f
                        .to_dtype(DType::U32)?
                        .reshape([1, batch, 1])?
                        .broadcast_to([1, batch, *dim])?;
                    Tensor::stack(&[mean_f32.detach(), target], 0)?.gather(0, &sel)?.squeeze(0)?
                }
                None => target,
            };
            let z = safe_target.sub(&mean_f32)?.mul(&inv_std)?;
            let per_dim_nll = z.square()?.mul_scalar(0.5)?.add(&log_std_c)?.add_scalar(HALF_LN_TWO_PI)?;
            let per_sample = per_dim_nll.mean([1], false)?;
            match valid_opt {
                Some(valid_f) => {
                    let denom = valid_f.sum_all()?.maximum_scalar(1.0)?;
                    Ok(per_sample.mul(&valid_f)?.sum_all()?.div(&denom)?)
                }
                None => Ok(per_sample.mean_all()?),
            }
        }
        _ => bail_omni!("action_prior loss: ActionPriorOutput kind does not match WorldActionConfig"),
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
    let is_done = flat.ne(&Tensor::zeros_with([1, 1], DType::F32, device)?)?;
    let col0 = is_done.rsub_scalar(1.0)?;
    let col1 = if pos_weight == 1.0 { is_done } else { is_done.mul_scalar(pos_weight)? };
    Ok(Tensor::cat(&[col0, col1], 1)?)
}

pub(super) fn slice_head_output_v2(
    head: &HeadOutputV2,
    lanes: &[u32],
    device: Device,
) -> Result<HeadOutputV2> {
    let idx_cpu = Tensor::from_slice(lanes, [lanes.len()])?;
    let idx = if device.is_cpu() { idx_cpu } else { idx_cpu.to_device(device)? };
    let o2o = head
        .o2o
        .as_ref()
        .map(|(box_raw, cls_raw)| -> Result<(Tensor, Tensor)> {
            Ok((index_select_batch_amp_safe(box_raw, &idx)?, index_select_batch_amp_safe(cls_raw, &idx)?))
        })
        .transpose()?;
    let aux_box_raw =
        head.aux_box_raw.iter().map(|t| index_select_batch_amp_safe(t, &idx)).collect::<Result<Vec<_>>>()?;
    Ok(HeadOutputV2 {
        box_raw: index_select_batch_amp_safe(&head.box_raw, &idx)?,
        cls_raw: index_select_batch_amp_safe(&head.cls_raw, &idx)?,
        iou_raw: head.iou_raw.as_ref().map(|t| index_select_batch_amp_safe(t, &idx)).transpose()?,
        aux_box_raw,
        mode: head.mode,
        o2o,
        anchors: head.anchors.clone(),
        reg_max: head.reg_max,
        num_classes: head.num_classes,
    })
}

pub(super) fn parse_vision_targets(
    model: &FoloOmniModel,
    images_neg1_to_1: &Tensor,
    targets: &[[f32; 6]],
    target_weights: Option<&[f32]>,
) -> Result<Vec<ImageTargets>> {
    let (b, _, h, w) = images_neg1_to_1.dims4().map_err(|_| {
        OmniError::Invalid(format!(
            "OmniObjective::compute_vision_only_step: expected 4-D [B, C, H, W], got {:?}",
            images_neg1_to_1.dims()
        ))
    })?;
    let ds = model.config().perception_downsample();
    Ok(targets_from_normalized_with_weights(targets, target_weights, b, (h * ds) as u32, (w * ds) as u32)?)
}

pub(super) fn validate_teacher_arch(
    teacher: &FoloOmniModel,
    student: &FoloOmniModel,
    device: Device,
    label: &str,
) -> Result<()> {
    ensure_omni!(
        teacher.device() == device,
        "OmniObjective: {label} teacher device ({:?}) != input device ({device:?})",
        teacher.device()
    );
    ensure_omni!(
        teacher.config().same_architecture(student.config()),
        "OmniObjective: {label} teacher architecture does not match student model"
    );
    Ok(())
}

pub(super) fn encode_clean_neck(model: &FoloOmniModel, x1_f32: &Tensor) -> Result<OmniNeckFeatures> {
    let _ng = no_grad();
    let x1_cast = match_dtype(x1_f32, model.weight_dtype())?;
    let pyr_next = model.encoder.forward_neck_inputs_opt(&x1_cast, false)?;
    model.neck.forward_from_inputs_opt(&pyr_next, false)
}

#[cfg(test)]
mod tests {
    use super::*;
    use folo_core::testing::{GradCheck, grad_check_with};

    #[test]
    fn action_prior_loss_discrete_masked_negative_and_all_null_hand_checked() {
        let cfg = WorldActionConfig::Discrete { num_actions: 3 };
        let logits = Tensor::from_slice(&[1.0f32, 2.0, 0.0, 3.0, -1.0, 0.5, 0.2, 0.4, 0.6], [3, 3]).unwrap();
        // Row 0: valid (1), Row 1: negative I64 (-1 -> masked), Row 2: null token (3 -> masked).
        let act_i64 = Tensor::from_vec(vec![1i64, -1i64, 3i64], [3]).unwrap();
        let pred = ActionPriorOutput::Discrete { logits: logits.clone() };
        let loss = compute_action_prior_loss(&pred, &act_i64, &cfg, 3, 1, Device::Cpu).unwrap();
        let got = loss.to_vec::<f32>().unwrap()[0];
        let lse = (1.0f32.exp() + 2.0f32.exp() + 0.0f32.exp()).ln();
        let want = lse - 2.0;
        assert!((got - want).abs() < 1e-5, "discrete masked loss: got {got}, want {want}");

        // All-null batch must yield exact finite 0.0 (zero NaN).
        let all_null = Tensor::from_vec(vec![-2i64, 3i64, 99i64], [3]).unwrap();
        let zero_loss = compute_action_prior_loss(&pred, &all_null, &cfg, 3, 1, Device::Cpu).unwrap();
        assert_eq!(zero_loss.to_vec::<f32>().unwrap()[0], 0.0);

        // Gradient check verifies masked rows have exact zero gradient while valid row matches finite diff.
        let logits_rg = logits.requires_grad_();
        let gc = GradCheck { eps: 5e-3, rtol: 2e-2, atol: 2e-3, max_checks: 9, seed: 8801 };
        grad_check_with(
            |ins| {
                let p = ActionPriorOutput::Discrete { logits: ins[0].clone() };
                Ok(compute_action_prior_loss(&p, &act_i64, &cfg, 3, 1, Device::Cpu).unwrap())
            },
            &[logits_rg],
            &gc,
        )
        .expect("discrete masked action_prior loss grad_check");
    }

    #[test]
    fn action_prior_loss_continuous_masked_nan_and_huge_payload_safe_and_hand_checked() {
        let cfg = WorldActionConfig::Continuous { dim: 2 };
        let mean = Tensor::from_slice(&[0.5f32, -0.25, 0.1, 0.2, -0.3, 0.4], [3, 2]).unwrap();
        let log_std = Tensor::from_slice(&[0.0f32, 0.0, 0.2, -0.1, 0.3, -0.4], [3, 2]).unwrap();
        // Row 0 valid (flag=1.0), Row 1 masked with NaN payload (flag=0.0), Row 2 masked with 1e30 payload (flag=0.0).
        let act =
            Tensor::from_slice(&[1.5f32, 0.75, 1.0, f32::NAN, f32::INFINITY, 0.0, 1e30, -1e30, 0.0], [3, 3])
                .unwrap();
        let pred = ActionPriorOutput::Continuous { mean: mean.clone(), log_std: log_std.clone() };
        let loss = compute_action_prior_loss(&pred, &act, &cfg, 3, 1, Device::Cpu).unwrap();
        let got = loss.to_vec::<f32>().unwrap()[0];
        // Row 0: z = [(1.5 - 0.5)/1, (0.75 - (-0.25))/1] = [1.0, 1.0]; per_dim = 0.5 + 0 + HALF_LN_TWO_PI.
        let want = 0.5 + HALF_LN_TWO_PI;
        assert!(got.is_finite() && (got - want).abs() < 1e-5, "cont masked loss: got {got}, want {want}");

        // Backward through masked NaN/1e30 rows must produce finite zero grads on rows 1 & 2 and exact grads on row 0.
        let mean_rg = mean.clone().requires_grad_();
        let ls_rg = log_std.clone().requires_grad_();
        let p_rg = ActionPriorOutput::Continuous { mean: mean_rg.clone(), log_std: ls_rg.clone() };
        let l_rg = compute_action_prior_loss(&p_rg, &act, &cfg, 3, 1, Device::Cpu).unwrap();
        let grads = l_rg.backward().unwrap();
        let gm = grads.get(&mean_rg).unwrap().to_vec::<f32>().unwrap();
        let gl = grads.get(&ls_rg).unwrap().to_vec::<f32>().unwrap();
        assert!(gm.iter().all(|v| v.is_finite()), "mean grad has non-finite: {gm:?}");
        assert!(gl.iter().all(|v| v.is_finite()), "log_std grad has non-finite: {gl:?}");
        assert!((gm[0] - (-0.5)).abs() < 1e-5 && (gm[1] - (-0.5)).abs() < 1e-5);
        assert!(gm[2..].iter().all(|&v| v == 0.0), "masked mean grads must be zero: {gm:?}");
        assert!(gl[2..].iter().all(|&v| v == 0.0), "masked log_std grads must be zero: {gl:?}");

        // All-null continuous batch with NaN/Inf payloads must yield exact finite 0.0.
        let all_null =
            Tensor::from_slice(&[f32::NAN, 1e30, 0.0, f32::NEG_INFINITY, -1e30, 0.0, 0.0, 0.0, 0.0], [3, 3])
                .unwrap();
        let zero_loss = compute_action_prior_loss(&pred, &all_null, &cfg, 3, 1, Device::Cpu).unwrap();
        assert_eq!(zero_loss.to_vec::<f32>().unwrap()[0], 0.0);
    }

    #[test]
    fn current_action_dropout_rejects_zero_context_len() {
        let cfg = WorldActionConfig::Discrete { num_actions: 4 };
        let act = Tensor::from_vec(vec![0u32, 1], [2]).unwrap();
        assert!(
            apply_current_action_dropout(&act, &cfg, 2, 0, 0.0, Device::Cpu, &mut Rng::seed(1)).is_err(),
            "context_len == 0 must fail even when drop_prob == 0.0"
        );
    }
}
