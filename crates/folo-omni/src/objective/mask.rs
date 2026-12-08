//! Spatial object importance weight-map builders for Object-Aware Rectified Flow (`ObjectAwareFlowLoss`).
//!
//! - [`build_object_weight_map`]: renders exact feathered entity masks from ground-truth [`FrameBox`]es
//!   (combining current + target frames) into a batch-mean-normalized `[B, 1, H, W]` `F32` weight map.
//! - [`build_pseudo_saliency_weight_map`]: derives a detached, on-device, batch-mean-normalized
//!   `[B, 1, H, W]` `F32` weight map from the detector's own P3 class saliency `s3` for
//!   `WorldSelfSupervised` training on unlabeled world videos.

use folo_core::{DType, Device, Tensor, no_grad, with_autocast};
use folo_data::world::{FrameBox, render_object_mask};

use crate::error::{OmniError, Result};

/// Combine per-sample current-frame and target-frame [`FrameBox`] slices into a single unified list
/// per batch sample so moving objects receive spatial boost at both their `t` and `t+1` positions.
pub fn combine_frame_boxes(
    cur_boxes: Option<&[Vec<FrameBox>]>,
    next_boxes: Option<&[Vec<FrameBox>]>,
    batch: usize,
) -> Result<Vec<Vec<FrameBox>>> {
    if let Some(cb) = cur_boxes
        && cb.len() != batch
    {
        return Err(OmniError::Invalid(format!(
            "cur_boxes length {} does not match batch size {batch}",
            cb.len()
        )));
    }
    if let Some(nb) = next_boxes
        && nb.len() != batch
    {
        return Err(OmniError::Invalid(format!(
            "next_boxes length {} does not match batch size {batch}",
            nb.len()
        )));
    }
    let mut out = Vec::with_capacity(batch);
    for bi in 0..batch {
        let c_len = cur_boxes.map_or(0, |v| v[bi].len());
        let n_len = next_boxes.map_or(0, |v| v[bi].len());
        let mut merged = Vec::with_capacity(c_len + n_len);
        if let Some(cb) = cur_boxes {
            merged.extend_from_slice(&cb[bi]);
        }
        if let Some(nb) = next_boxes {
            merged.extend_from_slice(&nb[bi]);
        }
        out.push(merged);
    }
    Ok(out)
}

/// Build a batch-mean-normalized `[B, 1, H, W]` `F32` spatial importance weight map from per-sample
/// [`FrameBox`]es:
///
/// ```text
/// W(b, y, x) = (1.0 + obj_flow_weight * M_obj(b, y, x)) / max(mean(1.0 + obj_flow_weight * M_obj), 1e-6)
/// ```
///
/// so `mean_all(W) == 1.0` (preserving learning-rate scale) while object pixels receive up to
/// `(1 + obj_flow_weight)x` gradient focus relative to unmasked background pixels.
pub fn build_object_weight_map(
    boxes_per_sample: &[Vec<FrameBox>],
    h: usize,
    w: usize,
    feather_px: f32,
    obj_flow_weight: f32,
    device: Device,
) -> Result<Tensor> {
    let b = boxes_per_sample.len();
    if b == 0 || h == 0 || w == 0 {
        return Err(OmniError::Invalid(format!(
            "build_object_weight_map: batch ({b}), height ({h}), and width ({w}) must be > 0"
        )));
    }
    if !obj_flow_weight.is_finite() || obj_flow_weight < 0.0 {
        return Err(OmniError::Invalid(format!(
            "build_object_weight_map: obj_flow_weight must be finite and >= 0.0, got {obj_flow_weight}"
        )));
    }
    if !feather_px.is_finite() || feather_px < 0.0 {
        return Err(OmniError::Invalid(format!(
            "build_object_weight_map: feather_px must be finite and >= 0.0, got {feather_px}"
        )));
    }

    let any_boxes = boxes_per_sample.iter().any(|v| !v.is_empty());
    if obj_flow_weight == 0.0 || !any_boxes {
        return Ok(Tensor::full_with([b, 1, h, w], 1.0, DType::F32, device)?);
    }

    let plane = h.checked_mul(w).ok_or_else(|| {
        OmniError::Invalid(format!("build_object_weight_map: spatial size {h}x{w} overflows usize"))
    })?;
    let total = b.checked_mul(plane).ok_or_else(|| {
        OmniError::Invalid(format!("build_object_weight_map: batch size {b} * {plane} overflows usize"))
    })?;

    let mut weights = Vec::with_capacity(total);
    let mut sum = 0.0f64;
    for sample_boxes in boxes_per_sample {
        if sample_boxes.is_empty() {
            weights.extend(std::iter::repeat_n(1.0f32, plane));
            sum += plane as f64;
        } else {
            let mask = render_object_mask(sample_boxes, w, h, feather_px);
            for &m in &mask {
                let v = 1.0 + obj_flow_weight * m.clamp(0.0, 1.0);
                weights.push(v);
                sum += v as f64;
            }
        }
    }

    let inv_mean = (1.0 / (sum / total as f64).max(1e-6)) as f32;
    for v in &mut weights {
        *v *= inv_mean;
    }

    let t = Tensor::from_vec(weights, [b, 1, h, w])?;
    Ok(if device.is_cpu() { t } else { t.to_device(device)? })
}

/// Build an on-device, detached, batch-mean-normalized `[B, 1, target_h, target_w]` `F32` spatial
/// importance weight map from the detector's P3 class saliency map `s3_detached` (`[B, C, H3, W3]`,
/// values in `[0, 1]`) for `WorldSelfSupervised` training without ground-truth boxes.
pub fn build_pseudo_saliency_weight_map(
    s3_detached: &Tensor,
    target_hw: [usize; 2],
    obj_flow_weight: f32,
) -> Result<Tensor> {
    let (b, c, h3, w3) = s3_detached.dims4().map_err(|_| {
        OmniError::Invalid(format!(
            "build_pseudo_saliency_weight_map: expected 4-D [B, C, H3, W3], got {:?}",
            s3_detached.dims()
        ))
    })?;
    let [th, tw] = target_hw;
    if b == 0 || c == 0 || h3 == 0 || w3 == 0 || th == 0 || tw == 0 {
        return Err(OmniError::Invalid(format!(
            "build_pseudo_saliency_weight_map: non-positive dimensions s3={:?}, target_hw={target_hw:?}",
            s3_detached.dims()
        )));
    }
    if !obj_flow_weight.is_finite() || obj_flow_weight < 0.0 {
        return Err(OmniError::Invalid(format!(
            "build_pseudo_saliency_weight_map: obj_flow_weight must be finite and >= 0.0, got {obj_flow_weight}"
        )));
    }

    let device = s3_detached.device();
    if obj_flow_weight == 0.0 {
        return Ok(Tensor::full_with([b, 1, th, tw], 1.0, DType::F32, device)?);
    }

    let _ng = no_grad();
    with_autocast(false, || -> Result<Tensor> {
        let s3_f32 = if s3_detached.dtype() == DType::F32 {
            s3_detached.detach()
        } else {
            s3_detached.detach().to_dtype(DType::F32)?
        };
        let sal = if c == 1 { s3_f32 } else { s3_f32.max(1, true)? }.clamp(0.0, 1.0)?;

        let sal_up = if h3 == th && w3 == tw {
            sal
        } else if th.is_multiple_of(h3) && tw.is_multiple_of(w3) {
            sal.upsample_nearest2d_hw([th / h3, tw / w3])?
        } else {
            // Exact nearest-neighbor mapping covering the full `[0..h3)` x `[0..w3)` domain
            // without cropping right/bottom edges on non-divisible target sizes.
            let mut resized = sal;
            if h3 != th {
                let y_map: Vec<u32> = (0..th).map(|y| ((y * h3) / th) as u32).collect();
                let y_cpu = Tensor::from_vec(y_map, [th])?;
                let y_idx = if device.is_cpu() { y_cpu } else { y_cpu.to_device(device)? };
                resized = resized.index_select(2, &y_idx)?;
            }
            if w3 != tw {
                let x_map: Vec<u32> = (0..tw).map(|x| ((x * w3) / tw) as u32).collect();
                let x_cpu = Tensor::from_vec(x_map, [tw])?;
                let x_idx = if device.is_cpu() { x_cpu } else { x_cpu.to_device(device)? };
                resized = resized.index_select(3, &x_idx)?;
            }
            resized
        };

        let raw = sal_up.mul_scalar(obj_flow_weight)?.add_scalar(1.0)?;
        let mean = raw.mean_all()?.maximum_scalar(1e-6)?;
        Ok(raw.div(&mean)?)
    })
}
