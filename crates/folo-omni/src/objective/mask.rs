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

/// Build an on-device, detached, per-sample normalized `[B, 1, H, W]` `F32` motion salience map in
/// `[0.0, 1.0]` from consecutive clean frames `x1` and `c_last` (`[B, C, H, W]`):
///
/// ```text
/// m(b, y, x)   = mean_c |x1(b, c, y, x) - c_last(b, c, y, x)|
/// sal(b, y, x) = clamp(m(b, y, x) / (mean_{y, x}(m(b)) + 1e-4), 0.0, 3.0) / 3.0
/// ```
///
/// Static frames yield exact `0.0`, while small high-motion entities (e.g. a `4×4` Breakout ball
/// or moving road users in dashcam video) saturate cleanly to `1.0` even when global background
/// motion is non-zero.
pub fn build_motion_salience_map(x1: &Tensor, c_last: &Tensor) -> Result<Tensor> {
    let (b, c, h, w) = x1.dims4().map_err(|_| {
        OmniError::Invalid(format!(
            "build_motion_salience_map: expected 4-D x1 [B, C, H, W], got {:?}",
            x1.dims()
        ))
    })?;
    let c_dims = c_last.dims4().map_err(|_| {
        OmniError::Invalid(format!(
            "build_motion_salience_map: expected 4-D c_last [B, C, H, W], got {:?}",
            c_last.dims()
        ))
    })?;
    if c_dims != (b, c, h, w) {
        return Err(OmniError::Invalid(format!(
            "build_motion_salience_map: x1 shape {:?} != c_last shape {:?}",
            x1.dims(),
            c_last.dims()
        )));
    }
    if b == 0 || c == 0 || h == 0 || w == 0 {
        return Err(OmniError::Invalid(format!(
            "build_motion_salience_map: non-positive dimensions {:?}",
            x1.dims()
        )));
    }
    let _ng = no_grad();
    with_autocast(false, || -> Result<Tensor> {
        let x1_f32 = if x1.dtype() == DType::F32 { x1.detach() } else { x1.detach().to_dtype(DType::F32)? };
        let cl_f32 = if c_last.dtype() == DType::F32 {
            c_last.detach()
        } else {
            c_last.detach().to_dtype(DType::F32)?
        };
        let abs_diff = x1_f32.sub(&cl_f32)?.abs()?;
        let m = if c == 1 { abs_diff } else { abs_diff.sum([1], true)?.mul_scalar(1.0 / (c as f32))? };
        let mean_m = m.sum([2, 3], true)?.mul_scalar(1.0 / ((h * w) as f32))?;
        let norm_m = m.div(&mean_m.add_scalar(1e-4)?)?;
        Ok(norm_m.clamp(0.0, 3.0)?.mul_scalar(1.0 / 3.0)?)
    })
}

/// Additively combine a base spatial flow weight map (`[B, 1, H, W]`, e.g. from GT boxes, P3
/// pseudo-saliency, or uniform ones) with a detached `[B, 1, H, W]` motion salience map and
/// re-normalize per batch so `mean_all(W) == 1.0` strictly:
///
/// ```text
/// s = 1 / (1 + motion_flow_weight)
/// raw = s * base_weight_map + (motion_flow_weight * s) * motion_sal
/// W = raw / mean_all(raw)   (or uniform 1.0 if mean_all(raw) == 0.0)
/// ```
///
/// Always returns a detached `F32` tensor (including when `motion_flow_weight == 0.0`), prevents
/// `f32` overflow for arbitrarily large finite `motion_flow_weight`, and preserves non-finite
/// values cleanly without clamping `NaN`/`Inf`.
pub fn combine_object_and_motion_weight_map(
    base_weight_map: &Tensor,
    motion_sal: &Tensor,
    motion_flow_weight: f32,
) -> Result<Tensor> {
    if !motion_flow_weight.is_finite() || motion_flow_weight < 0.0 {
        return Err(OmniError::Invalid(format!(
            "combine_object_and_motion_weight_map: motion_flow_weight must be finite and >= 0.0, got {motion_flow_weight}"
        )));
    }
    let (b, c, h, w) = base_weight_map.dims4().map_err(|_| {
        OmniError::Invalid(format!(
            "combine_object_and_motion_weight_map: expected 4-D base_weight_map, got {:?}",
            base_weight_map.dims()
        ))
    })?;
    if motion_sal.dims() != base_weight_map.dims() {
        return Err(OmniError::Invalid(format!(
            "combine_object_and_motion_weight_map: expected matching 4-D shapes, got {:?} vs {:?}",
            base_weight_map.dims(),
            motion_sal.dims()
        )));
    }
    if b == 0 || c == 0 || h == 0 || w == 0 {
        return Err(OmniError::Invalid(format!(
            "combine_object_and_motion_weight_map: non-positive dimensions {:?}",
            base_weight_map.dims()
        )));
    }
    let _ng = no_grad();
    with_autocast(false, || -> Result<Tensor> {
        let base_f32 = if base_weight_map.dtype() == DType::F32 {
            base_weight_map.detach()
        } else {
            base_weight_map.detach().to_dtype(DType::F32)?
        };
        if motion_flow_weight == 0.0 {
            return Ok(base_f32);
        }
        let sal_f32 = if motion_sal.dtype() == DType::F32 {
            motion_sal.detach()
        } else {
            motion_sal.detach().to_dtype(DType::F32)?
        };
        // Scale both terms by `1 / (1 + motion_flow_weight)` in `f64` before adding so arbitrarily
        // large finite `motion_flow_weight` (e.g. `1e37`) never overflows `f32`, while preserving
        // exact scale-invariant mean-normalized ratios.
        let inv_scale = 1.0f64 / (1.0f64 + f64::from(motion_flow_weight));
        let base_coeff = inv_scale as f32;
        let motion_coeff = (f64::from(motion_flow_weight) * inv_scale) as f32;
        let raw = base_f32.mul_scalar(base_coeff)?.add(&sal_f32.mul_scalar(motion_coeff)?)?;
        let mean = raw.mean_all()?;
        // Pure on-device zero-mean guard (zero GPU-to-CPU sync): `mean == 0.0` evaluates to `1.0`
        // strictly for exact zero (never for positive, `NaN`, or `Inf`), returning uniform `1.0`
        // for all-zero maps while propagating non-finite inputs cleanly.
        let zero = Tensor::zeros_with(mean.dims(), DType::F32, mean.device())?;
        let is_zero = mean.eq(&zero)?;
        let safe_denom = mean.add(&is_zero)?;
        Ok(raw.div(&safe_denom)?.add(&is_zero)?)
    })
}
