//! Lightweight tensor conversion, target parsing, CFG action dropout, and binary target helpers
//! shared across [`super::OmniObjective`] submodules.

use folo_core::rng::Rng;
use folo_core::{DType, Device, Tensor};
use folo_data::world::FrameBox;
use folo_vision::boxes::Xyxy;
use folo_vision::loss::ImageTargets;
use folo_world::WorldActionConfig;

use crate::error::{OmniError, Result};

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
