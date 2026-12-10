//! Pure metric, image corruption, and offline branch-scoring helpers for Stage 3 (`eval`).

use std::path::Path;

use folo_data::Image;
use folo_data::world::boxes::FrameBox;
use folo_vision::boxes::Xyxy;
use folo_vision::metrics::Truth;
use folo_vision::nms::Detection;
use image::{ImageBuffer, Rgb, imageops::FilterType};

use crate::{NUM_ACTIONS, argmax_finite, finite_f64, tactical_threat_risk};

pub(super) fn fbs_to_truths(fbs: &[FrameBox], w: f32, h: f32) -> Vec<Truth> {
    fbs.iter()
        .map(|b| Truth {
            bbox: Xyxy::new(
                (b.cx - 0.5 * b.w) * w,
                (b.cy - 0.5 * b.h) * h,
                (b.cx + 0.5 * b.w) * w,
                (b.cy + 0.5 * b.h) * h,
            ),
            class: b.class_id,
        })
        .collect()
}

pub(super) fn iou_xyxy(a: Xyxy, b: Xyxy) -> f32 {
    let ix1 = a.x1.max(b.x1);
    let iy1 = a.y1.max(b.y1);
    let ix2 = a.x2.min(b.x2);
    let iy2 = a.y2.min(b.y2);
    let inter = (ix2 - ix1).max(0.0) * (iy2 - iy1).max(0.0);
    let ua = (a.x2 - a.x1).max(0.0) * (a.y2 - a.y1).max(0.0);
    let ub = (b.x2 - b.x1).max(0.0) * (b.y2 - b.y1).max(0.0);
    inter / (ua + ub - inter).max(1e-6)
}

pub(super) fn psnr_u8(a: &[u8], b: &[u8]) -> f64 {
    let mse: f64 = a
        .iter()
        .zip(b.iter())
        .map(|(&x, &y)| {
            let d = f64::from(x) - f64::from(y);
            d * d
        })
        .sum::<f64>()
        / a.len().max(1) as f64;
    if mse <= 1e-10 { 60.0 } else { 10.0 * (255.0f64 * 255.0 / mse).log10() }
}

pub(super) fn ssim_u8(a: &[u8], b: &[u8]) -> f64 {
    let n = a.len().max(1) as f64;
    let ma = a.iter().map(|&v| f64::from(v)).sum::<f64>() / n;
    let mb = b.iter().map(|&v| f64::from(v)).sum::<f64>() / n;
    let (mut va, mut vb, mut cov) = (0.0, 0.0, 0.0);
    for (&x, &y) in a.iter().zip(b.iter()) {
        let dx = f64::from(x) - ma;
        let dy = f64::from(y) - mb;
        va += dx * dx;
        vb += dy * dy;
        cov += dx * dy;
    }
    va /= n;
    vb /= n;
    cov /= n;
    let (c1, c2) = ((0.01 * 255.0f64).powi(2), (0.03 * 255.0f64).powi(2));
    ((2.0 * ma * mb + c1) * (2.0 * cov + c2)) / ((ma * ma + mb * mb + c1) * (va + vb + c2))
}

pub(super) fn l1_u8(a: &[u8], b: &[u8]) -> f64 {
    a.iter().zip(b.iter()).map(|(&u, &v)| (f64::from(u) - f64::from(v)).abs() / 255.0).sum::<f64>()
        / a.len().max(1) as f64
}

pub(super) fn extrapolate_linear(
    prev: &[Detection],
    cur: &[Detection],
    step: usize,
    w: f32,
    h: f32,
) -> Vec<Detection> {
    let k = step as f32;
    let mut out = Vec::with_capacity(cur.len());
    for d in cur {
        let cx = 0.5 * (d.bbox.x1 + d.bbox.x2);
        let cy = 0.5 * (d.bbox.y1 + d.bbox.y2);
        let bw = d.bbox.x2 - d.bbox.x1;
        let bh = d.bbox.y2 - d.bbox.y1;
        let mut best_dx = 0.0f32;
        let mut best_dy = 0.0f32;
        let mut best_dist = w * 0.20;
        for p in prev {
            if p.class == d.class {
                let pcx = 0.5 * (p.bbox.x1 + p.bbox.x2);
                let pcy = 0.5 * (p.bbox.y1 + p.bbox.y2);
                let dist = (cx - pcx).hypot(cy - pcy);
                if dist < best_dist {
                    best_dist = dist;
                    best_dx = cx - pcx;
                    best_dy = cy - pcy;
                }
            }
        }
        let ncx = (cx + best_dx * k).clamp(0.0, w);
        let ncy = (cy + best_dy * k).clamp(0.0, h);
        out.push(Detection {
            bbox: Xyxy::new(
                (ncx - 0.5 * bw).clamp(0.0, w),
                (ncy - 0.5 * bh).clamp(0.0, h),
                (ncx + 0.5 * bw).clamp(0.0, w),
                (ncy + 0.5 * bh).clamp(0.0, h),
            ),
            score: d.score,
            class: d.class,
        });
    }
    out
}

pub(super) fn darken_image(img: &Image, factor: f32) -> Image {
    let data = img.data.iter().map(|&v| (f32::from(v) * factor).round().clamp(0.0, 255.0) as u8).collect();
    Image::from_raw(img.width, img.height, data).expect("valid darkened image")
}

pub(super) fn blackout_image(img: &Image) -> Image {
    Image::from_raw(img.width, img.height, vec![0u8; img.data.len()]).expect("valid blackout image")
}

pub(super) fn save_upscaled_png(img: &Image, path: &Path, sz: u32) -> Result<(), Box<dyn std::error::Error>> {
    let buf: ImageBuffer<Rgb<u8>, Vec<u8>> =
        ImageBuffer::from_raw(img.width, img.height, img.data.clone()).ok_or("bad rgb buffer")?;
    let up = image::imageops::resize(&buf, sz, sz, FilterType::CatmullRom);
    up.save(path)?;
    Ok(())
}

pub(super) fn dets_threat_risk(dets: &[Detection], w: f32, h: f32, hp_pct: f32) -> f64 {
    if !w.is_finite() || !h.is_finite() || w <= 0.0 || h <= 0.0 {
        return 0.0;
    }
    let tuples: Vec<(u32, f32, f32, f32, f32)> = dets
        .iter()
        .filter(|d| {
            d.bbox.x1.is_finite()
                && d.bbox.y1.is_finite()
                && d.bbox.x2.is_finite()
                && d.bbox.y2.is_finite()
                && d.score.is_finite()
        })
        .map(|d| {
            (
                d.class,
                0.5 * (d.bbox.x1 + d.bbox.x2) / w,
                0.5 * (d.bbox.y1 + d.bbox.y2) / h,
                (d.bbox.x2 - d.bbox.x1) / w,
                (d.bbox.y2 - d.bbox.y1) / h,
            )
        })
        .collect();
    finite_f64(f64::from(tactical_threat_risk(&tuples, hp_pct)))
}

pub(super) fn score_eval_branches(
    cum_r: &[f64; NUM_ACTIONS],
    max_d: &[f64; NUM_ACTIONS],
    mean_risk: &[f64; NUM_ACTIONS],
    term_vals: &[f64],
    rew_ok: &[bool; NUM_ACTIONS],
    rl_ok: &[bool; NUM_ACTIONS],
    disc: f64,
) -> (usize, usize, [f64; NUM_ACTIONS]) {
    let mut rl_scores = [f64::NEG_INFINITY; NUM_ACTIONS];
    let mut rew_scores = [f64::NEG_INFINITY; NUM_ACTIONS];
    let mut clean_term_vals = [0.0f64; NUM_ACTIONS];
    for a in 0..NUM_ACTIONS {
        let tv = term_vals.get(a).copied().unwrap_or(0.0);
        clean_term_vals[a] = finite_f64(tv);
        if rew_ok[a] && cum_r[a].is_finite() {
            rew_scores[a] = cum_r[a];
        }
        if rl_ok[a] && tv.is_finite() {
            let s = cum_r[a] + disc * tv - 0.55 * mean_risk[a] - 1.5 * max_d[a];
            if s.is_finite() {
                rl_scores[a] = s;
            }
        }
    }
    (argmax_finite(&rl_scores), argmax_finite(&rew_scores), clean_term_vals)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn eval_branch_scoring_ignores_nan_and_inf_branches() {
        let cum_r = [0.2, 0.5, 0.1, 0.3, 0.0, 0.8, 0.4, 0.2];
        let max_d = [0.0; NUM_ACTIONS];
        let mean_risk = [0.2; NUM_ACTIONS];
        let term_vals = [0.1, f64::NAN, 0.1, 0.1, f64::INFINITY, 0.4, 0.1, 0.1];
        let mut rew_ok = [true; NUM_ACTIONS];
        rew_ok[5] = false; // simulate NaN reward on branch 5
        let mut rl_ok = [true; NUM_ACTIONS];
        rl_ok[5] = false;
        let (a_rl, a_rew, clean_tv) =
            score_eval_branches(&cum_r, &max_d, &mean_risk, &term_vals, &rew_ok, &rl_ok, 0.8);
        assert_eq!(a_rl, 6, "finite branch 6 must beat NaN/Inf branches 1, 4, and invalid branch 5");
        assert_eq!(a_rew, 1, "finite reward branch 1 (0.5) must beat invalid branch 5");
        assert!(clean_tv.iter().all(|v| v.is_finite()));
    }

    #[test]
    fn dets_threat_risk_filters_non_finite_detections() {
        let dets = vec![
            Detection { bbox: Xyxy::new(f32::NAN, 10.0, 20.0, 20.0), score: 0.9, class: 2 },
            Detection { bbox: Xyxy::new(80.0, 80.0, 110.0, 110.0), score: f32::INFINITY, class: 2 },
        ];
        assert_eq!(dets_threat_risk(&dets, 192.0, 192.0, 0.5), 0.0);
    }
}
