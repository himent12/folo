//! NMS suppression kernels: standard IoU NMS, DIoU-NMS, Soft-NMS (Linear / Gaussian), and batched
//! class-aware bucketing, with AVX2-vectorised SoA suppression loops on x86-64.

use crate::boxes::{IouKind, Xyxy, iou};
use rayon::prelude::*;

use super::NmsKind;

/// Remaining-box count above which one suppression pass is split across threads.
const PAR_SUPPRESS: usize = 1 << 14;
/// Total candidate count above which class buckets are processed in parallel.
const PAR_BUCKETS: usize = 2048;

/// Greedy NMS over `boxes` sorted by descending score. Returns the kept positions in order, stopping after `limit`
/// survivors. A box is suppressed when its IoU with a kept box is `> iou_thr`.
pub fn nms_sorted(boxes: &[Xyxy], iou_thr: f32, limit: usize) -> Vec<usize> {
    nms_sorted_inner(boxes, iou_thr, limit, false, false).0
}

/// [`nms_sorted`] also returning, for every input position `i`, the position in `keep` of the kept box that first
/// suppressed `i` (or `i`'s own position in `keep` when kept; `u32::MAX` if unsuppressed past `limit`).
pub fn nms_sorted_with_owner(boxes: &[Xyxy], iou_thr: f32, limit: usize) -> (Vec<usize>, Vec<u32>) {
    nms_sorted_inner(boxes, iou_thr, limit, true, false)
}

/// Greedy DIoU-NMS (Zheng et al. 2020) over `boxes` sorted by descending score.
///
/// Suppresses a box when `IoU - rho² / c² > iou_thr`, preserving overlapping objects whose centres are distinct.
pub fn diou_nms_sorted(boxes: &[Xyxy], iou_thr: f32, limit: usize) -> Vec<usize> {
    nms_sorted_inner(boxes, iou_thr, limit, false, true).0
}

/// [`diou_nms_sorted`] with per-input owner tracking (same convention as [`nms_sorted_with_owner`]).
pub fn diou_nms_sorted_with_owner(boxes: &[Xyxy], iou_thr: f32, limit: usize) -> (Vec<usize>, Vec<u32>) {
    nms_sorted_inner(boxes, iou_thr, limit, true, true)
}

/// Soft-NMS (Bodla et al. 2017) over `boxes` and `scores` (not required to be pre-sorted).
///
/// Decays overlapping boxes' positive scores instead of hard-dropping them using exact `f64` IoU and decay:
/// - `sigma == None`: Linear Soft-NMS — when `IoU > iou_thr` and `score > 0`, `score *= 1 - IoU`.
/// - `sigma == Some(s)`: Gaussian Soft-NMS — when `IoU > 0` and `score > 0`, `score *= exp(-IoU² / s)`.
///
/// Non-finite scores (`NaN`, `±Inf`) are dropped before selection so malformed entries can never survive or
/// suppress valid detections. Non-positive scores are never multiplied (so decay can never increase a score),
/// preserving descending output order for every finite `score_thr`.
///
/// Returns `(input_index, decayed_score)` pairs sorted by descending decayed score (ties: lower input index),
/// keeping only boxes whose final score is `> score_thr` and stopping at `limit`.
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
    let n = boxes.len();
    if n == 0 || limit == 0 {
        return Vec::new();
    }
    let passes = |s: f32, thr: f32| if inclusive { s >= thr } else { s > thr };
    let iou_thr64 = iou_thr as f64;
    let sigma64 = sigma.map(|s| s as f64);
    let mut work_scores = scores.to_vec();
    let mut active: Vec<usize> =
        (0..n).filter(|&i| work_scores[i].is_finite() && passes(work_scores[i], score_thr_of(i))).collect();
    let mut kept: Vec<(usize, f32)> = Vec::with_capacity(active.len().min(limit));

    while kept.len() < limit && !active.is_empty() {
        // Select highest-scoring active box (ties: smaller input index).
        let mut best_pos = 0usize;
        let mut best_idx = active[0];
        let mut best_score = work_scores[best_idx];
        for (pos, &idx) in active.iter().enumerate().skip(1) {
            let s = work_scores[idx];
            if s > best_score || (s == best_score && idx < best_idx) {
                best_pos = pos;
                best_idx = idx;
                best_score = s;
            }
        }
        active.swap_remove(best_pos);
        if !best_score.is_finite() || !passes(best_score, score_thr_of(best_idx)) {
            continue;
        }
        kept.push((best_idx, best_score));
        if kept.len() == limit {
            break;
        }
        let best_box = &boxes[best_idx];
        if !(best_box.x1.is_finite()
            && best_box.y1.is_finite()
            && best_box.x2.is_finite()
            && best_box.y2.is_finite())
        {
            continue;
        }
        let (ax1, ay1) = (best_box.x1 as f64, best_box.y1 as f64);
        let (ax2, ay2) = (best_box.x2.max(best_box.x1) as f64, best_box.y2.max(best_box.y1) as f64);
        let mut pos = active.len();
        while pos > 0 {
            pos -= 1;
            let idx = active[pos];
            let cur = work_scores[idx];
            if cur <= 0.0 {
                continue;
            }
            let b = &boxes[idx];
            if !(b.x1.is_finite() && b.y1.is_finite() && b.x2.is_finite() && b.y2.is_finite()) {
                continue;
            }
            let (bx1, by1) = (b.x1 as f64, b.y1 as f64);
            let (bx2, by2) = (b.x2.max(b.x1) as f64, b.y2.max(b.y1) as f64);
            let ix1 = ax1.max(bx1);
            let iy1 = ay1.max(by1);
            let ix2 = ax2.min(bx2);
            let iy2 = ay2.min(by2);
            let iw = (ix2 - ix1).max(0.0);
            let ih = (iy2 - iy1).max(0.0);
            let decayed = if iw == 0.0 || ih == 0.0 {
                cur
            } else {
                // Compute non-overlap deficit directly as a sum of non-negative products so near-identical
                // boxes (e.g. shifted by 1e-20) preserve their exact `1 - IoU` fraction without cancellation.
                let inter = iw * ih;
                let dw_a = (ix1 - ax1) + (ax2 - ix2);
                let dh_a = (iy1 - ay1) + (ay2 - iy2);
                let dw_b = (ix1 - bx1) + (bx2 - ix2);
                let dh_b = (iy1 - by1) + (by2 - iy2);
                let deficit = (dw_a * ih + iw * dh_a + dw_a * dh_a) + (dw_b * ih + iw * dh_b + dw_b * dh_b);
                let union = inter + deficit;
                let ov = if union > 0.0 { (inter / union).clamp(0.0, 1.0) } else { 0.0 };
                match sigma64 {
                    Some(s) => {
                        if ov > 0.0 {
                            (cur as f64 * (-(ov * ov) / s).exp()) as f32
                        } else {
                            cur
                        }
                    }
                    None => {
                        if ov > iou_thr64 {
                            (cur as f64 * (deficit / union)) as f32
                        } else {
                            cur
                        }
                    }
                }
            };
            work_scores[idx] = decayed;
            if !decayed.is_finite() || !passes(decayed, score_thr_of(idx)) {
                active.swap_remove(pos);
            }
        }
    }
    kept
}

#[allow(clippy::too_many_arguments)]
fn suppress_iou_scalar(
    bx1: f32,
    by1: f32,
    bx2: f32,
    by2: f32,
    ba: f32,
    cx1: &[f32],
    cy1: &[f32],
    cx2: &[f32],
    cy2: &[f32],
    ca: &[f32],
    iou_thr: f32,
    kp: u32,
    sup: &mut [bool],
    own: Option<&mut [u32]>,
) {
    if !(bx1.is_finite() && by1.is_finite() && bx2.is_finite() && by2.is_finite()) {
        return;
    }
    if let Some(own) = own {
        for k in 0..sup.len() {
            if sup[k] {
                continue;
            }
            if !(cx1[k].is_finite() && cy1[k].is_finite() && cx2[k].is_finite() && cy2[k].is_finite()) {
                continue;
            }
            let w = (bx2.min(cx2[k]) - bx1.max(cx1[k])).max(0.0);
            let h = (by2.min(cy2[k]) - by1.max(cy1[k])).max(0.0);
            let inter = w * h;
            let union = ba + ca[k] - inter;
            let ov = if union > 0.0 { inter / union } else { 0.0 };
            if ov > iou_thr {
                sup[k] = true;
                own[k] = kp;
            }
        }
    } else {
        for k in 0..sup.len() {
            if !(cx1[k].is_finite() && cy1[k].is_finite() && cx2[k].is_finite() && cy2[k].is_finite()) {
                continue;
            }
            // Same arithmetic as `box_iou`, so results match it bit for bit.
            let w = (bx2.min(cx2[k]) - bx1.max(cx1[k])).max(0.0);
            let h = (by2.min(cy2[k]) - by1.max(cy1[k])).max(0.0);
            let inter = w * h;
            let union = ba + ca[k] - inter;
            let ov = if union > 0.0 { inter / union } else { 0.0 };
            if ov > iou_thr {
                sup[k] = true;
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[allow(clippy::too_many_arguments)]
unsafe fn suppress_iou_avx2(
    bx1: f32,
    by1: f32,
    bx2: f32,
    by2: f32,
    ba: f32,
    cx1: &[f32],
    cy1: &[f32],
    cx2: &[f32],
    cy2: &[f32],
    ca: &[f32],
    iou_thr: f32,
    kp: u32,
    sup: &mut [bool],
    mut own: Option<&mut [u32]>,
) {
    use std::arch::x86_64::*;

    if !(bx1.is_finite() && by1.is_finite() && bx2.is_finite() && by2.is_finite()) {
        return;
    }

    let n = sup.len();
    debug_assert_eq!(cx1.len(), n);
    debug_assert_eq!(cy1.len(), n);
    debug_assert_eq!(cx2.len(), n);
    debug_assert_eq!(cy2.len(), n);
    debug_assert_eq!(ca.len(), n);
    if let Some(ref o) = own {
        debug_assert_eq!(o.len(), n);
    }

    let vbx1 = _mm256_set1_ps(bx1);
    let vby1 = _mm256_set1_ps(by1);
    let vbx2 = _mm256_set1_ps(bx2);
    let vby2 = _mm256_set1_ps(by2);
    let vba = _mm256_set1_ps(ba);
    let vzero = _mm256_setzero_ps();
    let vthr = _mm256_set1_ps(iou_thr);

    // Branch-free 8-lane IoU hit mask (exact `vdivps`, bit-identical to `box_iou` on finite inputs; non-finite
    // candidate coordinates zero out their hit bit via `x - x == 0.0` iff `x.is_finite()`).
    macro_rules! iou_hits_8 {
        ($off:expr) => {{
            let vx1 = unsafe { _mm256_loadu_ps(cx1.as_ptr().add($off)) };
            let vy1 = unsafe { _mm256_loadu_ps(cy1.as_ptr().add($off)) };
            let vx2 = unsafe { _mm256_loadu_ps(cx2.as_ptr().add($off)) };
            let vy2 = unsafe { _mm256_loadu_ps(cy2.as_ptr().add($off)) };
            let va = unsafe { _mm256_loadu_ps(ca.as_ptr().add($off)) };
            let fin_chk = _mm256_add_ps(
                _mm256_add_ps(_mm256_sub_ps(vx1, vx1), _mm256_sub_ps(vy1, vy1)),
                _mm256_add_ps(_mm256_sub_ps(vx2, vx2), _mm256_sub_ps(vy2, vy2)),
            );
            let c_fin = _mm256_cmp_ps::<_CMP_EQ_OQ>(fin_chk, vzero);
            let iw = _mm256_max_ps(_mm256_sub_ps(_mm256_min_ps(vbx2, vx2), _mm256_max_ps(vbx1, vx1)), vzero);
            let ih = _mm256_max_ps(_mm256_sub_ps(_mm256_min_ps(vby2, vy2), _mm256_max_ps(vby1, vy1)), vzero);
            let inter = _mm256_mul_ps(iw, ih);
            let union = _mm256_sub_ps(_mm256_add_ps(vba, va), inter);
            let pos_u = _mm256_cmp_ps::<_CMP_GT_OQ>(union, vzero);
            let ov = _mm256_and_ps(_mm256_div_ps(inter, union), pos_u);
            let hit = _mm256_and_ps(_mm256_cmp_ps::<_CMP_GT_OQ>(ov, vthr), c_fin);
            _mm256_movemask_ps(hit) as u32
        }};
    }

    let mut k = 0usize;
    while k + 16 <= n {
        let hits = iou_hits_8!(k) | (iou_hits_8!(k + 8) << 8);
        if hits != 0 {
            let mut m = hits;
            if let Some(ref mut o) = own {
                while m != 0 {
                    let idx = k + m.trailing_zeros() as usize;
                    if !sup[idx] {
                        sup[idx] = true;
                        o[idx] = kp;
                    }
                    m &= m - 1;
                }
            } else {
                while m != 0 {
                    sup[k + m.trailing_zeros() as usize] = true;
                    m &= m - 1;
                }
            }
        }
        k += 16;
    }
    while k + 8 <= n {
        let mut hits = iou_hits_8!(k);
        if hits != 0 {
            if let Some(ref mut o) = own {
                while hits != 0 {
                    let idx = k + hits.trailing_zeros() as usize;
                    if !sup[idx] {
                        sup[idx] = true;
                        o[idx] = kp;
                    }
                    hits &= hits - 1;
                }
            } else {
                while hits != 0 {
                    sup[k + hits.trailing_zeros() as usize] = true;
                    hits &= hits - 1;
                }
            }
        }
        k += 8;
    }
    if k < n {
        suppress_iou_scalar(
            bx1,
            by1,
            bx2,
            by2,
            ba,
            &cx1[k..],
            &cy1[k..],
            &cx2[k..],
            &cy2[k..],
            &ca[k..],
            iou_thr,
            kp,
            &mut sup[k..],
            own.map(|o| &mut o[k..]),
        );
    }
}

#[allow(clippy::too_many_arguments)]
fn suppress_diou_scalar(
    a: &Xyxy,
    cx1: &[f32],
    cy1: &[f32],
    cx2: &[f32],
    cy2: &[f32],
    iou_thr: f32,
    kp: u32,
    sup: &mut [bool],
    mut own: Option<&mut [u32]>,
) {
    let a_finite = a.x1.is_finite() && a.y1.is_finite() && a.x2.is_finite() && a.y2.is_finite();
    if !a_finite {
        for k in 0..sup.len() {
            if sup[k] {
                continue;
            }
            let b = Xyxy::new(cx1[k], cy1[k], cx2[k], cy2[k]);
            if iou(a, &b, IouKind::Diou) > iou_thr {
                sup[k] = true;
                if let Some(ref mut o) = own {
                    o[k] = kp;
                }
            }
        }
        return;
    }
    let ax1 = a.x1 as f64;
    let ay1 = a.y1 as f64;
    let ax2 = a.x2.max(a.x1) as f64;
    let ay2 = a.y2.max(a.y1) as f64;
    let area_a = (ax2 - ax1) * (ay2 - ay1);
    let nonneg_thr = iou_thr >= 0.0;
    for k in 0..sup.len() {
        if sup[k] {
            continue;
        }
        let (x1, y1, x2, y2) = (cx1[k], cy1[k], cx2[k], cy2[k]);
        let hit = if x1.is_finite() && y1.is_finite() && x2.is_finite() && y2.is_finite() {
            let bx1 = x1 as f64;
            let by1 = y1 as f64;
            let bx2 = x2.max(x1) as f64;
            let by2 = y2.max(y1) as f64;
            let iw = (ax2.min(bx2) - ax1.max(bx1)).max(0.0);
            let ih = (ay2.min(by2) - ay1.max(by1)).max(0.0);
            if nonneg_thr && (iw == 0.0 || ih == 0.0) {
                // Disjoint finite boxes have IoU == 0 and rho²/c² >= 0, so DIoU <= 0 <= iou_thr.
                false
            } else {
                let inter = iw * ih;
                let union = area_a + (bx2 - bx1) * (by2 - by1) - inter;
                let iou_val = if union > 0.0 { (inter / union) as f32 } else { 0.0 };
                let cw = (ax2.max(bx2) - ax1.min(bx1)).max(0.0);
                let ch = (ay2.max(by2) - ay1.min(by1)).max(0.0);
                let c2 = cw * cw + ch * ch;
                let dx = ((bx1 - ax1) + (bx2 - ax2)) * 0.5;
                let dy = ((by1 - ay1) + (by2 - ay2)) * 0.5;
                let dist = if c2 > 0.0 { ((dx * dx + dy * dy) / c2).min(1.0) as f32 } else { 0.0 };
                iou_val - dist > iou_thr
            }
        } else {
            iou(a, &Xyxy::new(x1, y1, x2, y2), IouKind::Diou) > iou_thr
        };
        if hit {
            sup[k] = true;
            if let Some(ref mut o) = own {
                o[k] = kp;
            }
        }
    }
}

fn nms_sorted_inner(
    boxes: &[Xyxy],
    iou_thr: f32,
    limit: usize,
    track_owner: bool,
    diou: bool,
) -> (Vec<usize>, Vec<u32>) {
    let n = boxes.len();
    let mut keep = Vec::new();
    let mut owner = if track_owner { vec![u32::MAX; n] } else { Vec::new() };
    if n == 0 || limit == 0 {
        return (keep, owner);
    }
    // Structure-of-arrays so the suppression pass vectorises cleanly.
    let mut x1 = Vec::with_capacity(n);
    let mut y1 = Vec::with_capacity(n);
    let mut x2 = Vec::with_capacity(n);
    let mut y2 = Vec::with_capacity(n);
    let mut area = Vec::with_capacity(n);
    let mut all_finite = iou_thr.is_finite();
    for b in boxes {
        all_finite &= b.x1.is_finite() && b.y1.is_finite() && b.x2.is_finite() && b.y2.is_finite();
        x1.push(b.x1);
        y1.push(b.y1);
        x2.push(b.x2);
        y2.push(b.y2);
        area.push(b.area());
    }
    let mut suppressed = vec![false; n];
    #[cfg(target_arch = "x86_64")]
    let use_avx2 = !diou && all_finite && std::is_x86_feature_detected!("avx2");
    #[cfg(not(target_arch = "x86_64"))]
    let _ = all_finite;

    for i in 0..n {
        if suppressed[i] {
            continue;
        }
        let kp = keep.len() as u32;
        keep.push(i);
        if track_owner {
            owner[i] = kp;
        } else if keep.len() == limit {
            break;
        }
        let (bx1, by1, bx2, by2, ba) = (x1[i], y1[i], x2[i], y2[i], area[i]);
        let bi = boxes[i];
        let start = i + 1;
        let pass = |off: usize, sup: &mut [bool], own: Option<&mut [u32]>| {
            let lo = start + off;
            let hi = lo + sup.len();
            let (cx1, cy1, cx2, cy2, ca) =
                (&x1[lo..hi], &y1[lo..hi], &x2[lo..hi], &y2[lo..hi], &area[lo..hi]);
            if diou {
                suppress_diou_scalar(&bi, cx1, cy1, cx2, cy2, iou_thr, kp, sup, own);
            } else {
                #[cfg(target_arch = "x86_64")]
                if use_avx2 {
                    // SAFETY: AVX2 support detected above, and all inputs are finite.
                    unsafe {
                        suppress_iou_avx2(
                            bx1, by1, bx2, by2, ba, cx1, cy1, cx2, cy2, ca, iou_thr, kp, sup, own,
                        );
                    }
                    return;
                }
                suppress_iou_scalar(bx1, by1, bx2, by2, ba, cx1, cy1, cx2, cy2, ca, iou_thr, kp, sup, own);
            }
        };
        let rest_sup = &mut suppressed[start..];
        if track_owner {
            let rest_own = &mut owner[start..];
            if rest_sup.len() >= PAR_SUPPRESS {
                const CHUNK: usize = 4096;
                rest_sup
                    .par_chunks_mut(CHUNK)
                    .zip(rest_own.par_chunks_mut(CHUNK))
                    .enumerate()
                    .for_each(|(c, (sup, own))| pass(c * CHUNK, sup, Some(own)));
            } else {
                pass(0, rest_sup, Some(rest_own));
            }
            if keep.len() == limit {
                break;
            }
        } else if rest_sup.len() >= PAR_SUPPRESS {
            const CHUNK: usize = 4096;
            rest_sup.par_chunks_mut(CHUNK).enumerate().for_each(|(c, sup)| pass(c * CHUNK, sup, None));
        } else {
            pass(0, rest_sup, None);
        }
    }
    (keep, owner)
}

/// Order of indices by descending score, ties by ascending index. NaN scores sort last.
fn score_order(scores: &[f32], idx: &mut [u32]) {
    let key = |i: &u32| {
        let s = scores[*i as usize];
        if s.is_nan() { f32::NEG_INFINITY } else { s }
    };
    idx.sort_unstable_by(|a, b| key(b).total_cmp(&key(a)).then(a.cmp(b)));
}

/// Group `order` (already sorted by descending score) into per-class buckets preserving score order inside each
/// bucket. Uses counting sort for dense class ids and stable sort for sparse ids.
pub(super) fn bucket_by_class(order: &[u32], classes: &[u32]) -> (Vec<u32>, Vec<(usize, usize)>) {
    let n = order.len();
    let max_class = classes.iter().copied().max().unwrap_or(0) as usize;
    if max_class <= n.max(1024) {
        let mut starts = vec![0usize; max_class + 2];
        for &c in classes {
            starts[c as usize + 1] += 1;
        }
        for c in 0..=max_class {
            starts[c + 1] += starts[c];
        }
        let mut fill = starts.clone();
        let mut bucketed = vec![0u32; n];
        for &i in order {
            let c = classes[i as usize] as usize;
            bucketed[fill[c]] = i;
            fill[c] += 1;
        }
        let ranges = starts.windows(2).map(|w| (w[0], w[1])).filter(|r| r.0 < r.1).collect();
        (bucketed, ranges)
    } else {
        let mut bucketed = order.to_vec();
        bucketed.sort_by_key(|&i| classes[i as usize]);
        let mut ranges = Vec::new();
        let mut lo = 0;
        for hi in 1..=n {
            if hi == n || classes[bucketed[hi] as usize] != classes[bucketed[lo] as usize] {
                ranges.push((lo, hi));
                lo = hi;
            }
        }
        (bucketed, ranges)
    }
}

/// Class-aware NMS. Returns indices into the inputs of the kept boxes, sorted by descending score (ties: lower
/// index first), at most `max_det` of them. No confidence filter is applied here.
///
/// # Panics
/// If the three slices differ in length.
pub fn batched_nms(
    boxes: &[Xyxy],
    scores: &[f32],
    classes: &[u32],
    iou_thr: f32,
    max_det: usize,
    agnostic: bool,
) -> Vec<usize> {
    batched_nms_inner(boxes, scores, classes, iou_thr, max_det, agnostic, false, false).0
}

/// Class-aware NMS supporting [`NmsKind::Standard`], [`NmsKind::Diou`], [`NmsKind::SoftLinear`],
/// [`NmsKind::SoftGaussian`], [`NmsKind::MatrixLinear`], and [`NmsKind::MatrixGaussian`]. Returns
/// `(input_index, final_score)` pairs sorted by descending score, at most `max_det` of them. `iou_thr` is
/// ignored by `SoftGaussian`, `MatrixLinear`, and `MatrixGaussian`; `score_thr` is used by Soft-NMS and
/// Matrix-NMS to drop boxes whose decayed score falls to or below it.
///
/// # Panics
/// If the three slices differ in length, or if `SoftGaussian` / `MatrixGaussian` has
/// `!sigma.is_finite() || sigma <= 0.0`.
#[allow(clippy::too_many_arguments)]
pub fn batched_nms_with_kind(
    boxes: &[Xyxy],
    scores: &[f32],
    classes: &[u32],
    iou_thr: f32,
    score_thr: f32,
    max_det: usize,
    agnostic: bool,
    kind: NmsKind,
) -> Vec<(usize, f32)> {
    match kind {
        NmsKind::Standard => {
            batched_nms_inner(boxes, scores, classes, iou_thr, max_det, agnostic, false, false)
                .0
                .into_iter()
                .map(|i| (i, scores[i]))
                .collect()
        }
        NmsKind::Diou => batched_nms_inner(boxes, scores, classes, iou_thr, max_det, agnostic, false, true)
            .0
            .into_iter()
            .map(|i| (i, scores[i]))
            .collect(),
        NmsKind::SoftLinear => {
            batched_soft_nms(boxes, scores, classes, iou_thr, score_thr, None, max_det, agnostic)
        }
        NmsKind::SoftGaussian { sigma } => {
            batched_soft_nms(boxes, scores, classes, iou_thr, score_thr, Some(sigma), max_det, agnostic)
        }
        NmsKind::MatrixLinear => {
            super::matrix::batched_matrix_nms(boxes, scores, classes, score_thr, None, max_det, agnostic)
        }
        NmsKind::MatrixGaussian { sigma } => super::matrix::batched_matrix_nms(
            boxes,
            scores,
            classes,
            score_thr,
            Some(sigma),
            max_det,
            agnostic,
        ),
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn batched_nms_inner(
    boxes: &[Xyxy],
    scores: &[f32],
    classes: &[u32],
    iou_thr: f32,
    max_det: usize,
    agnostic: bool,
    track_owner: bool,
    diou: bool,
) -> (Vec<usize>, Option<Vec<u32>>) {
    assert_eq!(boxes.len(), scores.len(), "batched_nms: boxes/scores length mismatch");
    assert_eq!(boxes.len(), classes.len(), "batched_nms: boxes/classes length mismatch");
    let n = boxes.len();
    if n == 0 || max_det == 0 {
        return (Vec::new(), None);
    }
    assert!(n <= u32::MAX as usize, "batched_nms: too many boxes");
    let mut order: Vec<u32> = (0..n as u32).collect();
    score_order(scores, &mut order);

    if agnostic {
        let sorted: Vec<Xyxy> = order.iter().map(|&i| boxes[i as usize]).collect();
        if track_owner {
            let (kept_s, own_s) = nms_sorted_inner(&sorted, iou_thr, max_det, true, diou);
            let kept: Vec<usize> = kept_s.into_iter().map(|k| order[k] as usize).collect();
            let mut own = vec![u32::MAX; n];
            for (pos, &o) in own_s.iter().enumerate() {
                if o != u32::MAX {
                    own[order[pos] as usize] = o;
                }
            }
            return (kept, Some(own));
        }
        let kept = nms_sorted_inner(&sorted, iou_thr, max_det, false, diou)
            .0
            .into_iter()
            .map(|k| order[k] as usize)
            .collect();
        return (kept, None);
    }

    let (bucketed, ranges) = bucket_by_class(&order, classes);
    if !track_owner {
        let run_bucket = |&(lo, hi): &(usize, usize)| -> Vec<u32> {
            let ids = &bucketed[lo..hi];
            let sorted: Vec<Xyxy> = ids.iter().map(|&i| boxes[i as usize]).collect();
            nms_sorted_inner(&sorted, iou_thr, max_det, false, diou).0.into_iter().map(|k| ids[k]).collect()
        };
        let mut kept: Vec<u32> = if n >= PAR_BUCKETS {
            ranges.par_iter().flat_map_iter(run_bucket).collect()
        } else {
            ranges.iter().flat_map(run_bucket).collect()
        };
        score_order(scores, &mut kept);
        kept.truncate(max_det);
        return (kept.into_iter().map(|i| i as usize).collect(), None);
    }
    let run_bucket = |&(lo, hi): &(usize, usize)| -> (Vec<u32>, Vec<u32>) {
        let ids = &bucketed[lo..hi];
        let sorted: Vec<Xyxy> = ids.iter().map(|&i| boxes[i as usize]).collect();
        let (k, own) = nms_sorted_inner(&sorted, iou_thr, max_det, true, diou);
        (k.into_iter().map(|m| ids[m]).collect(), own)
    };
    let parts: Vec<(Vec<u32>, Vec<u32>)> = if n >= PAR_BUCKETS {
        ranges.par_iter().map(run_bucket).collect()
    } else {
        ranges.iter().map(run_bucket).collect()
    };
    let mut kept: Vec<u32> = parts.iter().flat_map(|(k, _)| k.iter().copied()).collect();
    score_order(scores, &mut kept);
    kept.truncate(max_det);
    let mut global_pos = vec![u32::MAX; n];
    for (kp, &cand_id) in kept.iter().enumerate() {
        global_pos[cand_id as usize] = kp as u32;
    }
    let mut owner = vec![u32::MAX; n];
    for (&(lo, hi), (bk_kept, bk_own)) in ranges.iter().zip(&parts) {
        let ids = &bucketed[lo..hi];
        for (&cand_id, &loc_kp) in ids.iter().zip(bk_own) {
            if loc_kp != u32::MAX {
                let win = bk_kept[loc_kp as usize] as usize;
                owner[cand_id as usize] = global_pos[win];
            }
        }
    }
    (kept.into_iter().map(|i| i as usize).collect(), Some(owner))
}

#[allow(clippy::too_many_arguments)]
pub(super) fn batched_soft_nms(
    boxes: &[Xyxy],
    scores: &[f32],
    classes: &[u32],
    iou_thr: f32,
    score_thr: f32,
    sigma: Option<f32>,
    max_det: usize,
    agnostic: bool,
) -> Vec<(usize, f32)> {
    batched_soft_nms_with_thr(
        boxes,
        scores,
        classes,
        iou_thr,
        &|_| score_thr,
        false,
        sigma,
        max_det,
        agnostic,
    )
}

#[allow(clippy::too_many_arguments)]
pub(super) fn batched_soft_nms_with_thr(
    boxes: &[Xyxy],
    scores: &[f32],
    classes: &[u32],
    iou_thr: f32,
    score_thr_for: &(dyn Fn(u32) -> f32 + Sync),
    inclusive: bool,
    sigma: Option<f32>,
    max_det: usize,
    agnostic: bool,
) -> Vec<(usize, f32)> {
    assert_eq!(boxes.len(), scores.len(), "batched_soft_nms: boxes/scores length mismatch");
    assert_eq!(boxes.len(), classes.len(), "batched_soft_nms: boxes/classes length mismatch");
    if let Some(s) = sigma {
        assert!(s.is_finite() && s > 0.0, "batched_soft_nms: sigma must be finite and > 0, got {s}");
    }
    let n = boxes.len();
    if n == 0 || max_det == 0 {
        return Vec::new();
    }
    assert!(n <= u32::MAX as usize, "batched_soft_nms: too many boxes");
    if agnostic {
        return soft_nms_sorted_inner(
            boxes,
            scores,
            iou_thr,
            |i| score_thr_for(classes[i]),
            inclusive,
            sigma,
            max_det,
        );
    }
    let order: Vec<u32> = (0..n as u32).collect();
    let (bucketed, ranges) = bucket_by_class(&order, classes);
    let run_bucket = |&(lo, hi): &(usize, usize)| -> Vec<(usize, f32)> {
        let ids = &bucketed[lo..hi];
        let cls = classes[ids[0] as usize];
        let thr = score_thr_for(cls);
        let b: Vec<Xyxy> = ids.iter().map(|&i| boxes[i as usize]).collect();
        let s: Vec<f32> = ids.iter().map(|&i| scores[i as usize]).collect();
        soft_nms_sorted_inner(&b, &s, iou_thr, |_| thr, inclusive, sigma, max_det)
            .into_iter()
            .map(|(k, sc)| (ids[k] as usize, sc))
            .collect()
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn partial_nan_boxes_never_falsely_suppress_and_match_avx2() {
        // Box 0 is partial-NaN overlapping [0, 0, 10, 10] if NaN were dropped by min/max (would yield IoU > 1.0!).
        let mut boxes = vec![
            Xyxy::new(1.0, 1.0, 9.0, f32::NAN),
            Xyxy::new(0.0, 0.0, 10.0, 10.0),
            Xyxy::new(0.5, 0.5, 10.5, 10.5), // real overlap with box 1 -> suppressed by box 1
            Xyxy::new(f32::NAN, 0.0, 10.0, 10.0),
            Xyxy::new(0.0, f32::INFINITY, 10.0, 10.0),
            Xyxy::new(50.0, 50.0, 60.0, 60.0),
        ];
        // Pad to > 20 boxes so AVX2 16-lane, 8-lane, and scalar tail paths are all exercised.
        for i in 0..18 {
            let x = 100.0 + (i as f32) * 20.0;
            if i % 5 == 0 {
                boxes.push(Xyxy::new(1.0, 1.0, 9.0, f32::NAN));
            } else if i % 7 == 0 {
                boxes.push(Xyxy::new(0.0, 0.0, 9.8, 9.8)); // overlaps box 1
            } else {
                boxes.push(Xyxy::new(x, 0.0, x + 10.0, 10.0));
            }
        }
        // Box 0 (partial-NaN) must NOT suppress box 1 (valid), and box 1 must suppress box 2 + overlapping boxes,
        // NOT any partial-NaN boxes.
        let keep = nms_sorted(&boxes, 0.5, 100);
        assert!(keep.contains(&1), "partial-NaN box 0 must not suppress valid box 1: {keep:?}");
        assert!(!keep.contains(&2), "valid box 1 must still suppress overlapping box 2: {keep:?}");
        assert!(keep.contains(&3), "valid box 1 must not falsely suppress partial-NaN box 3: {keep:?}");
        assert!(keep.contains(&5), "disjoint valid box 5 must survive: {keep:?}");

        // Direct scalar vs AVX2 kernel parity for both a finite pivot and a partial-NaN pivot.
        #[cfg(target_arch = "x86_64")]
        if std::is_x86_feature_detected!("avx2") {
            let x1: Vec<f32> = boxes.iter().map(|b| b.x1).collect();
            let y1: Vec<f32> = boxes.iter().map(|b| b.y1).collect();
            let x2: Vec<f32> = boxes.iter().map(|b| b.x2).collect();
            let y2: Vec<f32> = boxes.iter().map(|b| b.y2).collect();
            let area: Vec<f32> = boxes.iter().map(Xyxy::area).collect();
            for pivot in [boxes[0], boxes[1]] {
                for track_own in [false, true] {
                    let mut sup_s = vec![false; boxes.len()];
                    let mut sup_a = vec![false; boxes.len()];
                    let mut own_s = vec![u32::MAX; boxes.len()];
                    let mut own_a = vec![u32::MAX; boxes.len()];
                    suppress_iou_scalar(
                        pivot.x1,
                        pivot.y1,
                        pivot.x2,
                        pivot.y2,
                        pivot.area(),
                        &x1,
                        &y1,
                        &x2,
                        &y2,
                        &area,
                        0.5,
                        7,
                        &mut sup_s,
                        track_own.then_some(&mut own_s[..]),
                    );
                    unsafe {
                        suppress_iou_avx2(
                            pivot.x1,
                            pivot.y1,
                            pivot.x2,
                            pivot.y2,
                            pivot.area(),
                            &x1,
                            &y1,
                            &x2,
                            &y2,
                            &area,
                            0.5,
                            7,
                            &mut sup_a,
                            track_own.then_some(&mut own_a[..]),
                        );
                    }
                    assert_eq!(sup_s, sup_a, "scalar vs AVX2 sup mismatch for pivot {pivot:?}");
                    assert_eq!(own_s, own_a, "scalar vs AVX2 own mismatch for pivot {pivot:?}");
                }
            }
        }
    }
}
