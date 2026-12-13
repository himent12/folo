//! Spatial object importance weight-map builders for Object-Aware Rectified Flow (`ObjectAwareFlowLoss`).

use folo_core::{DType, Device, Tensor, no_grad, with_autocast};
use folo_data::world::FrameBox;
#[cfg(not(target_arch = "wasm32"))]
use rayon::prelude::*;

use super::loss_helpers::detach_f32;
use crate::error::{OmniError, Result};

/// Combine per-sample current-frame and target-frame [`FrameBox`] slices into a single unified list
/// per batch sample so moving objects receive spatial boost at both their `t` and `t+1` positions.
pub fn combine_frame_boxes(
    cur_boxes: Option<&[Vec<FrameBox>]>,
    next_boxes: Option<&[Vec<FrameBox>]>,
    batch: usize,
) -> Result<Vec<Vec<FrameBox>>> {
    for (name, boxes) in [("cur_boxes", cur_boxes), ("next_boxes", next_boxes)] {
        if let Some(bs) = boxes
            && bs.len() != batch
        {
            return Err(OmniError::Invalid(format!(
                "{name} length {} does not match batch size {batch}",
                bs.len()
            )));
        }
    }
    Ok((0..batch)
        .map(|bi| {
            let mut merged = Vec::with_capacity(
                cur_boxes.map_or(0, |v| v[bi].len()) + next_boxes.map_or(0, |v| v[bi].len()),
            );
            if let Some(cb) = cur_boxes {
                merged.extend_from_slice(&cb[bi]);
            }
            if let Some(nb) = next_boxes {
                merged.extend_from_slice(&nb[bi]);
            }
            merged
        })
        .collect())
}

#[inline]
fn axis_dist(pos: f32, lo: f32, hi: f32) -> f32 {
    if pos < lo {
        lo - pos
    } else if pos > hi {
        pos - hi
    } else {
        0.0
    }
}

fn rasterize_sample_weights_roi(
    dst: &mut [f32],
    boxes: &[FrameBox],
    h: usize,
    w: usize,
    feather: f32,
    obj_flow_weight: f32,
) -> f64 {
    if boxes.is_empty() {
        return dst.len() as f64;
    }
    let feather2 = feather * feather;
    let inv_feather = if feather > 0.0 { 1.0 / feather } else { 0.0 };
    let (wf, hf) = (w as f32, h as f32);
    let max_weight = 1.0 + obj_flow_weight;

    for b in boxes {
        if !(b.cx.is_finite() && b.cy.is_finite() && b.w.is_finite() && b.h.is_finite())
            || b.w <= 0.0
            || b.h <= 0.0
        {
            continue;
        }
        let x0 = ((b.cx - b.w * 0.5) * wf).clamp(0.0, wf);
        let x1 = ((b.cx + b.w * 0.5) * wf).clamp(0.0, wf);
        let y0 = ((b.cy - b.h * 0.5) * hf).clamp(0.0, hf);
        let y1 = ((b.cy + b.h * 0.5) * hf).clamp(0.0, hf);
        if x1 <= x0 || y1 <= y0 {
            continue;
        }
        let px0 = ((x0 - feather).floor().max(0.0) as usize).min(w);
        let px1 = ((x1 + feather).ceil().clamp(0.0, wf) as usize).min(w);
        let py0 = ((y0 - feather).floor().max(0.0) as usize).min(h);
        let py1 = ((y1 + feather).ceil().clamp(0.0, hf) as usize).min(h);

        for py in py0..py1 {
            let dy = axis_dist(py as f32 + 0.5, y0, y1);
            let dy2 = dy * dy;
            if dy > 0.0 && dy2 >= feather2 {
                continue;
            }
            let row = &mut dst[py * w..py * w + w];
            for (px, slot) in row.iter_mut().enumerate().take(px1).skip(px0) {
                if *slot >= max_weight {
                    continue;
                }
                let dx = axis_dist(px as f32 + 0.5, x0, x1);
                let mask_val = if dx == 0.0 && dy == 0.0 {
                    1.0
                } else if feather > 0.0 {
                    let d2 = dx * dx + dy2;
                    if d2 < feather2 {
                        let t = (1.0 - d2.sqrt() * inv_feather).clamp(0.0, 1.0);
                        t * t
                    } else {
                        0.0
                    }
                } else {
                    0.0
                };
                if mask_val > 0.0 {
                    let w_val = 1.0 + obj_flow_weight * mask_val;
                    if w_val > *slot {
                        *slot = w_val;
                    }
                }
            }
        }
    }
    dst.iter().map(|&v| f64::from(v)).sum()
}

fn check_nonneg_finite(val: f32, name: &str, caller: &str) -> Result<()> {
    if !val.is_finite() || val < 0.0 {
        return Err(OmniError::Invalid(format!("{caller}: {name} must be finite and >= 0.0, got {val}")));
    }
    Ok(())
}

/// Build a batch-mean-normalized `[B, 1, H, W]` `F32` spatial importance weight map from per-sample
/// [`FrameBox`]es.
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
    check_nonneg_finite(obj_flow_weight, "obj_flow_weight", "build_object_weight_map")?;
    check_nonneg_finite(feather_px, "feather_px", "build_object_weight_map")?;

    if obj_flow_weight == 0.0 || !boxes_per_sample.iter().any(|v| !v.is_empty()) {
        return Ok(Tensor::full_with([b, 1, h, w], 1.0, DType::F32, device)?);
    }

    let plane = h.checked_mul(w).ok_or_else(|| {
        OmniError::Invalid(format!("build_object_weight_map: spatial size {h}x{w} overflows usize"))
    })?;
    let total = b.checked_mul(plane).ok_or_else(|| {
        OmniError::Invalid(format!("build_object_weight_map: batch size {b} * {plane} overflows usize"))
    })?;

    let feather = feather_px.max(0.0);
    let mut weights = vec![1.0f32; total];
    #[cfg(not(target_arch = "wasm32"))]
    let use_par = b >= 2 && total >= 65_536;
    #[cfg(not(target_arch = "wasm32"))]
    let sum: f64 = if use_par {
        let sample_sums: Vec<f64> = weights
            .par_chunks_mut(plane)
            .zip(boxes_per_sample.par_iter())
            .map(|(slice, sb)| rasterize_sample_weights_roi(slice, sb, h, w, feather, obj_flow_weight))
            .collect();
        sample_sums.into_iter().sum()
    } else {
        weights
            .chunks_mut(plane)
            .zip(boxes_per_sample.iter())
            .map(|(slice, sb)| rasterize_sample_weights_roi(slice, sb, h, w, feather, obj_flow_weight))
            .sum()
    };
    #[cfg(target_arch = "wasm32")]
    let sum: f64 = weights
        .chunks_mut(plane)
        .zip(boxes_per_sample.iter())
        .map(|(slice, sb)| rasterize_sample_weights_roi(slice, sb, h, w, feather, obj_flow_weight))
        .sum();

    let inv_mean = (1.0 / (sum / total as f64).max(1e-6)) as f32;
    #[cfg(not(target_arch = "wasm32"))]
    if use_par {
        weights.par_chunks_mut(plane).for_each(|slice| slice.iter_mut().for_each(|v| *v *= inv_mean));
    } else {
        weights.iter_mut().for_each(|v| *v *= inv_mean);
    }
    #[cfg(target_arch = "wasm32")]
    weights.iter_mut().for_each(|v| *v *= inv_mean);

    let t = Tensor::from_vec(weights, [b, 1, h, w])?;
    Ok(if device.is_cpu() { t } else { t.to_device(device)? })
}

fn resize_nn_axis(t: Tensor, dim: usize, src: usize, dst: usize, device: Device) -> Result<Tensor> {
    if src == dst {
        return Ok(t);
    }
    let idx_vec: Vec<u32> = (0..dst).map(|i| ((i * src) / dst) as u32).collect();
    let idx_cpu = Tensor::from_vec(idx_vec, [dst])?;
    let idx = if device.is_cpu() { idx_cpu } else { idx_cpu.to_device(device)? };
    Ok(t.index_select(dim, &idx)?)
}

/// Build an on-device, detached, batch-mean-normalized `[B, 1, target_h, target_w]` `F32` spatial
/// importance weight map from the detector's P3 class saliency map `s3_detached`.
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
    check_nonneg_finite(obj_flow_weight, "obj_flow_weight", "build_pseudo_saliency_weight_map")?;

    let device = s3_detached.device();
    if obj_flow_weight == 0.0 {
        return Ok(Tensor::full_with([b, 1, th, tw], 1.0, DType::F32, device)?);
    }

    let _ng = no_grad();
    with_autocast(false, || -> Result<Tensor> {
        let s3_f32 = detach_f32(s3_detached)?;
        let sal = if c == 1 { s3_f32 } else { s3_f32.max(1, true)? }.clamp(0.0, 1.0)?;
        let sal_up = if h3 == th && w3 == tw {
            sal
        } else if th.is_multiple_of(h3) && tw.is_multiple_of(w3) {
            sal.upsample_nearest2d_hw([th / h3, tw / w3])?
        } else {
            let resized = resize_nn_axis(sal, 2, h3, th, device)?;
            resize_nn_axis(resized, 3, w3, tw, device)?
        };
        let raw = sal_up.mul_scalar(obj_flow_weight)?.add_scalar(1.0)?;
        let mean = raw.mean_all()?.maximum_scalar(1e-6)?;
        Ok(raw.div(&mean)?)
    })
}

/// Build an on-device, detached, per-sample normalized `[B, 1, H, W]` `F32` motion salience map in
/// `[0.0, 1.0]` from consecutive clean frames `x1` and `c_last` (`[B, C, H, W]`).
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
        let abs_diff = detach_f32(x1)?.sub(&detach_f32(c_last)?)?.abs()?;
        let m = if c == 1 { abs_diff } else { abs_diff.sum([1], true)?.mul_scalar(1.0 / (c as f32))? };
        let mean_m = m.sum([2, 3], true)?.mul_scalar(1.0 / ((h * w) as f32))?;
        Ok(m.div(&mean_m.add_scalar(1e-4)?)?.clamp(0.0, 3.0)?.mul_scalar(1.0 / 3.0)?)
    })
}

/// Additively combine a base spatial flow weight map (`[B, 1, H, W]`) with a detached `[B, 1, H, W]`
/// motion salience map and re-normalize per batch so `mean_all(W) == 1.0`.
pub fn combine_object_and_motion_weight_map(
    base_weight_map: &Tensor,
    motion_sal: &Tensor,
    motion_flow_weight: f32,
) -> Result<Tensor> {
    check_nonneg_finite(motion_flow_weight, "motion_flow_weight", "combine_object_and_motion_weight_map")?;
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
        let base_f32 = detach_f32(base_weight_map)?;
        if motion_flow_weight == 0.0 {
            return Ok(base_f32);
        }
        let sal_f32 = detach_f32(motion_sal)?;
        let inv_scale = 1.0f64 / (1.0f64 + f64::from(motion_flow_weight));
        let raw = base_f32
            .mul_scalar(inv_scale as f32)?
            .add(&sal_f32.mul_scalar((f64::from(motion_flow_weight) * inv_scale) as f32)?)?;
        let mean = raw.mean_all()?;
        let is_zero = mean.eq(&Tensor::zeros_with(mean.dims(), DType::F32, mean.device())?)?;
        Ok(raw.div(&mean.add(&is_zero)?)?.add(&is_zero)?)
    })
}
