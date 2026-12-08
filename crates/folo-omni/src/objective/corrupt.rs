//! Deterministic on-device temporal frame corruption (`TemporalOcclusionTraining`) that trains
//! [`crate::PredictiveFusionGate`] to recover detections on occluded, noisy, or dimmed frames.

use folo_core::rng::Rng;
use folo_core::{DType, Device, Tensor, no_grad, with_autocast};

use crate::error::{OmniError, Result};

/// Deterministically corrupt a random subset of target frames `x1` (`[B, C, H, W]`, `[-1, 1]` pixels
/// or latents) with probability `prob` per sample, returning `(corrupted, any_corrupted)`.
///
/// Each corrupted sample deterministically receives one of three degradations:
/// 1. **Random blackout occlusion rectangle**: `20–45%` of width and height filled with `0.0`.
/// 2. **Gaussian sensor noise**: additive zero-mean Gaussian noise with `sigma in [0.15, 0.35]`.
/// 3. **Low-light contrast dimming**: brightness/contrast attenuation with `scale in [0.20, 0.45]`.
///
/// Runs cleanly on both CPU and GPU without mutating `x1`. When `prob == 0.0`, returns
/// `(x1.clone(), false)` with zero tensor ops or RNG draws.
pub fn corrupt_target_frames(x1: &Tensor, prob: f32, rng: &mut Rng) -> Result<(Tensor, bool)> {
    let (b, c, h, w) = x1.dims4().map_err(|_| {
        OmniError::Invalid(format!("corrupt_target_frames: expected 4-D [B, C, H, W], got {:?}", x1.dims()))
    })?;
    if !prob.is_finite() || !(0.0..=1.0).contains(&prob) {
        return Err(OmniError::Invalid(format!(
            "corrupt_target_frames: prob must be finite and in [0.0, 1.0], got {prob}"
        )));
    }
    if prob == 0.0 || b == 0 || h == 0 || w == 0 {
        return Ok((x1.clone(), false));
    }

    let mut any_corrupted = false;
    let mut any_occ = false;
    let mut any_noise = false;
    let mut any_dim = false;

    let mut occ_rects: Vec<Option<(usize, usize, usize, usize)>> = vec![None; b];
    let mut noise_stds = vec![0.0f32; b];
    let mut dim_scales = vec![1.0f32; b];
    let mut dim_shifts = vec![0.0f32; b];

    for bi in 0..b {
        if rng.next_f32() >= prob {
            continue;
        }
        any_corrupted = true;
        match rng.next_u64() % 3 {
            0 => {
                // Random blackout occlusion rectangle covering 20–45% of frame width & height.
                let frac_w = rng.uniform(0.20, 0.45);
                let frac_h = rng.uniform(0.20, 0.45);
                let rw = ((w as f32 * frac_w).round() as usize).clamp(1, w);
                let rh = ((h as f32 * frac_h).round() as usize).clamp(1, h);
                let x0 = if w > rw { (rng.next_u64() as usize) % (w - rw + 1) } else { 0 };
                let y0 = if h > rh { (rng.next_u64() as usize) % (h - rh + 1) } else { 0 };
                occ_rects[bi] = Some((x0, y0, x0 + rw, y0 + rh));
                any_occ = true;
            }
            1 => {
                // Additive Gaussian sensor noise: sigma in [0.15, 0.35].
                noise_stds[bi] = rng.uniform(0.15, 0.35);
                any_noise = true;
            }
            _ => {
                // Low-light contrast dimming: (x + 1.0) * scale - 1.0 == x * scale - (1.0 - scale).
                let scale = rng.uniform(0.20, 0.45);
                dim_scales[bi] = scale;
                dim_shifts[bi] = -(1.0 - scale);
                any_dim = true;
            }
        }
    }

    if !any_corrupted {
        return Ok((x1.clone(), false));
    }

    let device = x1.device();
    let orig_dt = x1.dtype();
    let _ng = no_grad();
    let out = with_autocast(false, || -> Result<Tensor> {
        let mut y = if orig_dt == DType::F32 { x1.detach() } else { x1.detach().to_dtype(DType::F32)? };

        if any_dim {
            let s_t = to_device_f32(&dim_scales, [b, 1, 1, 1], device)?;
            let b_t = to_device_f32(&dim_shifts, [b, 1, 1, 1], device)?;
            y = y.mul(&s_t)?.add(&b_t)?;
        }

        if any_noise {
            let std_t = to_device_f32(&noise_stds, [b, 1, 1, 1], device)?;
            let eps = Tensor::randn_on([b, c, h, w], 0.0, 1.0, DType::F32, device, rng)?;
            y = y.add(&eps.mul(&std_t)?)?;
        }

        if any_occ {
            let plane = h * w;
            let mut mask = vec![1.0f32; b * plane];
            for (bi, rect) in occ_rects.into_iter().enumerate() {
                if let Some((x0, y0, x1_r, y1_r)) = rect {
                    let base = bi * plane;
                    for py in y0..y1_r {
                        let row = &mut mask[base + py * w + x0..base + py * w + x1_r];
                        row.fill(0.0);
                    }
                }
            }
            let m_t = to_device_f32(&mask, [b, 1, h, w], device)?;
            y = y.mul(&m_t)?;
        }

        Ok(if orig_dt == DType::F32 { y } else { y.to_dtype(orig_dt)? })
    })?;

    Ok((out, true))
}

fn to_device_f32(vals: &[f32], shape: impl Into<folo_core::Shape>, device: Device) -> Result<Tensor> {
    let t = Tensor::from_slice(vals, shape)?;
    Ok(if device.is_cpu() { t } else { t.to_device(device)? })
}
