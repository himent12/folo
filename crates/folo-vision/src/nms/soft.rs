//! Soft-NMS (Linear and Gaussian, Bodla et al. 2017) and shared class-aware bucketing dispatch
//! for score-decaying NMS variants (Soft-NMS and Matrix-NMS).

use crate::boxes::Xyxy;
use rayon::prelude::*;

use super::NmsKind;
use super::kernel::{PAR_BUCKETS, bucket_by_class, validate_batched};

#[derive(Clone, Copy)]
struct SoftBox {
    x1: f64,
    y1: f64,
    x2: f64,
    y2: f64,
    score: f32,
    thr: f32,
    idx: usize,
    valid: bool,
}

/// Soft-NMS (Bodla et al. 2017) over `boxes` and `scores` (not required to be pre-sorted).
///
/// - `sigma == None`: Linear Soft-NMS (`score *= 1 - IoU` when `IoU > iou_thr` and `score > 0`).
/// - `sigma == Some(s)`: Gaussian Soft-NMS (`score *= exp(-IoU² / s)` when `IoU > 0` and `score > 0`).
///
/// # Panics
/// If `boxes.len() != scores.len()`, or `sigma` is `Some(s)` with `!s.is_finite() || s <= 0.0`.
pub fn soft_nms_sorted(
    boxes: &[Xyxy],
    scores: &[f32],
    iou_thr: f32,
    score_thr: f32,
    sigma: Option<f32>,
    limit: usize,
) -> Vec<(usize, f32)> {
    soft_nms_sorted_inner(boxes, scores, iou_thr, |_| score_thr, false, sigma, limit)
}

fn soft_nms_sorted_inner(
    boxes: &[Xyxy],
    scores: &[f32],
    iou_thr: f32,
    score_thr_of: impl Fn(usize) -> f32,
    inclusive: bool,
    sigma: Option<f32>,
    limit: usize,
) -> Vec<(usize, f32)> {
    assert_eq!(boxes.len(), scores.len(), "soft_nms_sorted: boxes/scores length mismatch");
    if let Some(s) = sigma {
        assert!(s.is_finite() && s > 0.0, "soft_nms_sorted: sigma must be finite and > 0, got {s}");
    }
    if boxes.is_empty() || limit == 0 {
        return Vec::new();
    }
    let passes = |s: f32, thr: f32| if inclusive { s >= thr } else { s > thr };
    let (iou_thr64, sigma64) = (iou_thr as f64, sigma.map(|s| s as f64));
    let mut active: Vec<SoftBox> = Vec::with_capacity(boxes.len());
    for (i, (&b, &s)) in boxes.iter().zip(scores).enumerate() {
        if !s.is_finite() {
            continue;
        }
        let thr = score_thr_of(i);
        if !passes(s, thr) {
            continue;
        }
        let (x1, y1, x2, y2) = b.collapsed_f64();
        let valid = b.is_finite() && x2 > x1 && y2 > y1;
        active.push(SoftBox { x1, y1, x2, y2, score: s, thr, idx: i, valid });
    }
    let mut kept = Vec::with_capacity(active.len().min(limit));

    while kept.len() < limit && !active.is_empty() {
        let mut best_pos = 0usize;
        let mut best_idx = active[0].idx;
        let mut best_score = active[0].score;
        for (pos, e) in active.iter().enumerate().skip(1) {
            if e.score > best_score || (e.score == best_score && e.idx < best_idx) {
                (best_pos, best_idx, best_score) = (pos, e.idx, e.score);
            }
        }
        let best = active.swap_remove(best_pos);
        kept.push((best.idx, best.score));
        if kept.len() == limit || !best.valid {
            continue;
        }
        let (ax1, ay1, ax2, ay2) = (best.x1, best.y1, best.x2, best.y2);
        let mut pos = active.len();
        while pos > 0 {
            pos -= 1;
            let cur = active[pos];
            if cur.score <= 0.0 || !cur.valid {
                continue;
            }
            if ax2 <= cur.x1 || cur.x2 <= ax1 || ay2 <= cur.y1 || cur.y2 <= ay1 {
                continue;
            }
            let (ix1, iy1, ix2, iy2) = (ax1.max(cur.x1), ay1.max(cur.y1), ax2.min(cur.x2), ay2.min(cur.y2));
            let (iw, ih) = (ix2 - ix1, iy2 - iy1);
            if iw <= 0.0 || ih <= 0.0 {
                continue;
            }
            // Non-overlap deficit as a sum of non-negative products avoids `1 - IoU` cancellation.
            let inter = iw * ih;
            let (dw_a, dh_a) = ((ix1 - ax1) + (ax2 - ix2), (iy1 - ay1) + (ay2 - iy2));
            let (dw_b, dh_b) = ((ix1 - cur.x1) + (cur.x2 - ix2), (iy1 - cur.y1) + (cur.y2 - iy2));
            let deficit = (dw_a * ih + iw * dh_a + dw_a * dh_a) + (dw_b * ih + iw * dh_b + dw_b * dh_b);
            let union = inter + deficit;
            let ov = if union > 0.0 { (inter / union).clamp(0.0, 1.0) } else { 0.0 };
            let decayed = match sigma64 {
                Some(s) if ov > 0.0 => (cur.score as f64 * (-(ov * ov) / s).exp()) as f32,
                None if ov > iou_thr64 => (cur.score as f64 * (deficit / union)) as f32,
                _ => continue,
            };
            if !decayed.is_finite() || !passes(decayed, cur.thr) {
                active.swap_remove(pos);
            } else {
                active[pos].score = decayed;
            }
        }
    }
    kept
}

/// Shared class-aware bucketing driver for score-decaying NMS variants (Soft-NMS and Matrix-NMS).
#[allow(clippy::too_many_arguments)]
pub(super) fn batched_soft_dispatch(
    boxes: &[Xyxy],
    scores: &[f32],
    classes: &[u32],
    iou_thr: f32,
    score_thr_for: &(dyn Fn(u32) -> f32 + Sync),
    inclusive: bool,
    max_det: usize,
    agnostic: bool,
    kind: NmsKind,
) -> Vec<(usize, f32)> {
    let (ctx, sigma) =
        (if kind.is_matrix() { "batched_matrix_nms" } else { "batched_soft_nms" }, kind.gaussian_sigma());
    validate_batched(ctx, boxes, scores, classes);
    if let Some(s) = sigma {
        assert!(s.is_finite() && s > 0.0, "{ctx}: sigma must be finite and > 0, got {s}");
    }
    let n = boxes.len();
    if n == 0 || max_det == 0 {
        return Vec::new();
    }
    let run_one = |b: &[Xyxy], s: &[f32], thr_of: &dyn Fn(usize) -> f32| {
        if kind.is_matrix() {
            super::matrix::matrix_nms_sorted_inner(b, s, thr_of, inclusive, sigma, max_det)
        } else {
            soft_nms_sorted_inner(b, s, iou_thr, thr_of, inclusive, sigma, max_det)
        }
    };
    if agnostic {
        return run_one(boxes, scores, &|i| score_thr_for(classes[i]));
    }
    let order: Vec<u32> = (0..n as u32).collect();
    let (bucketed, ranges) = bucket_by_class(&order, classes);
    let run_bucket = |&(lo, hi): &(usize, usize)| -> Vec<(usize, f32)> {
        let ids = &bucketed[lo..hi];
        let thr = score_thr_for(classes[ids[0] as usize]);
        let b: Vec<Xyxy> = ids.iter().map(|&i| boxes[i as usize]).collect();
        let s: Vec<f32> = ids.iter().map(|&i| scores[i as usize]).collect();
        run_one(&b, &s, &|_| thr).into_iter().map(|(k, sc)| (ids[k] as usize, sc)).collect()
    };
    let mut kept: Vec<(usize, f32)> = if n >= PAR_BUCKETS {
        ranges.par_iter().flat_map_iter(run_bucket).collect()
    } else {
        ranges.iter().flat_map(run_bucket).collect()
    };
    kept.sort_unstable_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
    kept.truncate(max_det);
    kept
}
