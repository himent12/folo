//! IEEE-exact (zero-`libm`) video/frame quality and entity-tracking metrics for world model evaluation.
//!
//! Every function here uses only IEEE 754 basic operations (`+ - * / sqrt floor ceil round rem_euclid`)
//! and [`crate::synthetic::math::ln`], so outputs are bit-identical across OS, CPU, and build profiles.

use crate::error::{DataError, Result};
use crate::image::Image;
use crate::synthetic::math;
use crate::world::types::EntityState;
use serde::{Deserialize, Serialize};

fn check_same_dims(a: &Image, b: &Image) -> Result<()> {
    if a.width != b.width || a.height != b.height {
        return Err(DataError::Config(format!(
            "metric image size mismatch: {}x{} vs {}x{}",
            a.width, a.height, b.width, b.height
        )));
    }
    let need = a.width as usize * a.height as usize * 3;
    if a.data.len() != need || b.data.len() != need {
        return Err(DataError::Config("image buffer length does not match dimensions".into()));
    }
    Ok(())
}

/// Mean Squared Error in `[0.0, 1.0]` over normalised `[0, 1]` RGB channels.
pub fn mse(a: &Image, b: &Image) -> Result<f64> {
    check_same_dims(a, b)?;
    if a.data.is_empty() {
        return Ok(0.0);
    }
    let sum_sq: u64 = a
        .data
        .iter()
        .zip(&b.data)
        .map(|(&x, &y)| {
            let d = x as i64 - y as i64;
            (d * d) as u64
        })
        .sum();
    Ok(sum_sq as f64 / (a.data.len() as f64 * 65025.0))
}

/// Mean Absolute Error (L1) in `[0.0, 1.0]` over normalised `[0, 1]` RGB channels.
pub fn l1(a: &Image, b: &Image) -> Result<f64> {
    check_same_dims(a, b)?;
    if a.data.is_empty() {
        return Ok(0.0);
    }
    let sum_abs: u64 = a.data.iter().zip(&b.data).map(|(&x, &y)| (x as i64 - y as i64).unsigned_abs()).sum();
    Ok(sum_abs as f64 / (a.data.len() as f64 * 255.0))
}

/// Peak Signal-to-Noise Ratio in dB using IEEE-exact `synthetic::math::ln`.
pub fn psnr(a: &Image, b: &Image) -> Result<f64> {
    let m = mse(a, b)?;
    Ok(if m == 0.0 { f64::INFINITY } else { -10.0 * math::ln(m) / std::f64::consts::LN_10 })
}

/// Windowed 7×7 Structural Similarity Index (`SSIM`) averaged across valid windows and all 3 RGB channels.
pub fn ssim(a: &Image, b: &Image) -> Result<f64> {
    check_same_dims(a, b)?;
    let (w, h) = (a.width as usize, a.height as usize);
    if w == 0 || h == 0 {
        return Ok(1.0);
    }
    const C1: f64 = 0.01 * 0.01;
    const C2: f64 = 0.03 * 0.03;
    const INV255: f64 = 1.0 / 255.0;

    let (win_w, win_h) = (7usize.min(w), 7usize.min(h));
    let inv_n = 1.0 / (win_w * win_h) as f64;
    let sw = w + 1;
    let mut sat = vec![[0.0f64; 5]; sw * (h + 1)];
    let mut total_ssim = 0.0f64;

    for ch in 0..3 {
        sat.fill([0.0; 5]);
        for y in 0..h {
            let mut r = [0.0f64; 5];
            let (prev, cur) = (y * sw, (y + 1) * sw);
            for x in 0..w {
                let idx = (y * w + x) * 3 + ch;
                let (va, vb) = (a.data[idx] as f64 * INV255, b.data[idx] as f64 * INV255);
                let vals = [va, vb, va * va, vb * vb, va * vb];
                let col = x + 1;
                for k in 0..5 {
                    r[k] += vals[k];
                    sat[cur + col][k] = sat[prev + col][k] + r[k];
                }
            }
        }
        let (ny, nx) = (h - win_h + 1, w - win_w + 1);
        let mut ch_sum = 0.0f64;
        for y in 0..ny {
            let (y0, y1) = (y * sw, (y + win_h) * sw);
            for x in 0..nx {
                let (x0, x1) = (x, x + win_w);
                let s = |k: usize| {
                    (sat[y1 + x1][k] - sat[y0 + x1][k] - sat[y1 + x0][k] + sat[y0 + x0][k]) * inv_n
                };
                let (mu_a, mu_b) = (s(0), s(1));
                let var_a = (s(2) - mu_a * mu_a).max(0.0);
                let var_b = (s(3) - mu_b * mu_b).max(0.0);
                let cov_ab = s(4) - mu_a * mu_b;
                ch_sum += ((2.0 * mu_a * mu_b + C1) * (2.0 * cov_ab + C2))
                    / ((mu_a * mu_a + mu_b * mu_b + C1) * (var_a + var_b + C2));
            }
        }
        total_ssim += ch_sum / (nx * ny) as f64;
    }
    Ok(total_ssim / 3.0)
}

/// Mean absolute pixel delta in `[0.0, 1.0]` between consecutive frames (`prev` -> `next`).
pub fn motion_delta_l1(prev: &Image, next: &Image) -> Result<f64> {
    l1(prev, next)
}

/// Mean absolute difference in `[0.0, 2.0]` between predicted temporal delta `(pred_next - pred_prev)`
/// and ground-truth temporal delta `(gt_next - gt_prev)`, normalised to `[0, 1]` channel units.
pub fn motion_delta_error(
    pred_prev: &Image,
    pred_next: &Image,
    gt_prev: &Image,
    gt_next: &Image,
) -> Result<f64> {
    check_same_dims(pred_prev, pred_next)?;
    check_same_dims(pred_prev, gt_prev)?;
    check_same_dims(pred_prev, gt_next)?;
    if pred_prev.data.is_empty() {
        return Ok(0.0);
    }
    let mut sum_abs: u64 = 0;
    for i in 0..pred_prev.data.len() {
        let dp = pred_next.data[i] as i64 - pred_prev.data[i] as i64;
        let dg = gt_next.data[i] as i64 - gt_prev.data[i] as i64;
        sum_abs += (dp - dg).unsigned_abs();
    }
    Ok(sum_abs as f64 / (pred_prev.data.len() as f64 * 255.0))
}

/// Result of tracking one ground-truth [`EntityState`] in a rendered or predicted frame by colour signature.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct EntityTrack {
    /// Ground-truth entity id.
    pub entity_id: u32,
    /// Ground-truth entity kind.
    pub kind: String,
    /// Ground-truth centre x (pixels).
    pub gt_x: f32,
    /// Ground-truth centre y (pixels).
    pub gt_y: f32,
    /// Detected centroid x (`None` if entity is not visible).
    pub pred_x: Option<f32>,
    /// Detected centroid y (`None` if entity is not visible).
    pub pred_y: Option<f32>,
    /// Number of pixels matched to this entity.
    pub pixel_count: usize,
    /// Euclidean centroid error in pixels (`None` if not visible).
    pub centroid_error_px: Option<f32>,
    /// True if enough signature pixels were detected (`pixel_count >= 3`).
    pub visible: bool,
}

/// Tracks active entities in `frame` by matching each pixel against active [`EntityState::color_rgb`]
/// within per-channel tolerance `color_tol` (`|c - target| <= color_tol`).
///
/// When multiple active entities match a pixel's colour, the pixel is assigned deterministically to the closest
/// colour match, breaking ties by Euclidean distance to `(entity.x, entity.y)` and then lowest `entity.id`.
pub fn track_entities_by_color(frame: &Image, entities: &[EntityState], color_tol: u8) -> Vec<EntityTrack> {
    let active: Vec<&EntityState> = entities.iter().filter(|e| e.active).collect();
    if active.is_empty() {
        return Vec::new();
    }
    let (w, h) = (frame.width as usize, frame.height as usize);
    let tol = color_tol as i32;
    let mut sum_x = vec![0.0f64; active.len()];
    let mut sum_y = vec![0.0f64; active.len()];
    let mut counts = vec![0usize; active.len()];

    for y in 0..h {
        let fy = y as f32 + 0.5;
        let row = &frame.data[y * w * 3..(y + 1) * w * 3];
        for (x, px) in row.as_chunks::<3>().0.iter().enumerate() {
            let fx = x as f32 + 0.5;
            let (pr, pg, pb) = (px[0] as i32, px[1] as i32, px[2] as i32);
            let mut best: Option<(usize, i32, f32)> = None;
            for (ei, e) in active.iter().enumerate() {
                let dr = (pr - e.color_rgb[0] as i32).abs();
                let dg = (pg - e.color_rgb[1] as i32).abs();
                let db = (pb - e.color_rgb[2] as i32).abs();
                if dr <= tol && dg <= tol && db <= tol {
                    let cdist = dr + dg + db;
                    let dx = fx - e.x;
                    let dy = fy - e.y;
                    let d2 = dx * dx + dy * dy;
                    let better = match best {
                        None => true,
                        Some((bi, bc, bd2)) => {
                            cdist < bc || (cdist == bc && (d2 < bd2 || (d2 == bd2 && e.id < active[bi].id)))
                        }
                    };
                    if better {
                        best = Some((ei, cdist, d2));
                    }
                }
            }
            if let Some((ei, _, _)) = best {
                sum_x[ei] += fx as f64;
                sum_y[ei] += fy as f64;
                counts[ei] += 1;
            }
        }
    }

    active
        .iter()
        .enumerate()
        .map(|(i, e)| {
            let c = counts[i];
            let visible = c >= 3;
            let (pred_x, pred_y, centroid_error_px) = if visible {
                let px = (sum_x[i] / c as f64) as f32;
                let py = (sum_y[i] / c as f64) as f32;
                let dx = px - e.x;
                let dy = py - e.y;
                (Some(px), Some(py), Some((dx * dx + dy * dy).sqrt()))
            } else {
                (None, None, None)
            };
            EntityTrack {
                entity_id: e.id,
                kind: e.kind.clone(),
                gt_x: e.x,
                gt_y: e.y,
                pred_x,
                pred_y,
                pixel_count: c,
                centroid_error_px,
                visible,
            }
        })
        .collect()
}

/// Mean centroid error in pixels across all visible tracked entities (`None` if none visible).
pub fn mean_tracking_error(tracks: &[EntityTrack]) -> Option<f32> {
    let (sum, n) = tracks
        .iter()
        .filter_map(|t| t.centroid_error_px)
        .fold((0.0f64, 0usize), |(s, n), e| (s + e as f64, n + 1));
    if n > 0 { Some((sum / n as f64) as f32) } else { None }
}

/// Fraction of active tracked entities detected as visible (`1.0` if `tracks` is empty).
pub fn visibility_recall(tracks: &[EntityTrack]) -> f32 {
    if tracks.is_empty() {
        1.0
    } else {
        tracks.iter().filter(|t| t.visible).count() as f32 / tracks.len() as f32
    }
}
