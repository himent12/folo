//! NMS suppression kernels: standard IoU NMS, DIoU-NMS, Soft-NMS (Linear / Gaussian), and batched
//! class-aware bucketing, with AVX2-vectorised SoA suppression loops on x86-64.

use crate::boxes::{IouKind, Xyxy, iou};
use rayon::prelude::*;

use super::NmsKind;

/// Remaining-box count above which one suppression pass is split across threads.
const PAR_SUPPRESS: usize = 1 << 14;
/// Total candidate count above which class buckets are processed in parallel.
const PAR_BUCKETS: usize = 2048;

#[derive(Clone, Copy)]
struct Soa<'a> {
    x1: &'a [f32],
    y1: &'a [f32],
    x2: &'a [f32],
    y2: &'a [f32],
    area: &'a [f32],
}

impl<'a> Soa<'a> {
    fn slice(self, lo: usize, hi: usize) -> Self {
        Self {
            x1: &self.x1[lo..hi],
            y1: &self.y1[lo..hi],
            x2: &self.x2[lo..hi],
            y2: &self.y2[lo..hi],
            area: &self.area[lo..hi],
        }
    }
}

/// Greedy NMS over `boxes` sorted by descending score; stops after `limit` survivors.
pub fn nms_sorted(boxes: &[Xyxy], iou_thr: f32, limit: usize) -> Vec<usize> {
    nms_sorted_inner(boxes, iou_thr, limit, false, false).0
}

/// [`nms_sorted`] also returning each input position's first suppressor index in `keep` (`u32::MAX` if none).
pub fn nms_sorted_with_owner(boxes: &[Xyxy], iou_thr: f32, limit: usize) -> (Vec<usize>, Vec<u32>) {
    nms_sorted_inner(boxes, iou_thr, limit, true, false)
}

/// Greedy DIoU-NMS (Zheng et al. 2020) over `boxes` sorted by descending score.
pub fn diou_nms_sorted(boxes: &[Xyxy], iou_thr: f32, limit: usize) -> Vec<usize> {
    nms_sorted_inner(boxes, iou_thr, limit, false, true).0
}

/// [`diou_nms_sorted`] with per-input owner tracking (same convention as [`nms_sorted_with_owner`]).
pub fn diou_nms_sorted_with_owner(boxes: &[Xyxy], iou_thr: f32, limit: usize) -> (Vec<usize>, Vec<u32>) {
    nms_sorted_inner(boxes, iou_thr, limit, true, true)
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
    let mut work_scores = scores.to_vec();
    let mut active: Vec<usize> = (0..boxes.len())
        .filter(|&i| work_scores[i].is_finite() && passes(work_scores[i], score_thr_of(i)))
        .collect();
    let mut kept = Vec::with_capacity(active.len().min(limit));

    while kept.len() < limit && !active.is_empty() {
        let (mut best_pos, mut best_idx) = (0usize, active[0]);
        let mut best_score = work_scores[best_idx];
        for (pos, &idx) in active.iter().enumerate().skip(1) {
            let s = work_scores[idx];
            if s > best_score || (s == best_score && idx < best_idx) {
                (best_pos, best_idx, best_score) = (pos, idx, s);
            }
        }
        active.swap_remove(best_pos);
        if !best_score.is_finite() || !passes(best_score, score_thr_of(best_idx)) {
            continue;
        }
        kept.push((best_idx, best_score));
        if kept.len() == limit || !boxes[best_idx].is_finite() {
            continue;
        }
        let (ax1, ay1, ax2, ay2) = boxes[best_idx].collapsed_f64();
        let mut pos = active.len();
        while pos > 0 {
            pos -= 1;
            let idx = active[pos];
            let cur = work_scores[idx];
            if cur <= 0.0 || !boxes[idx].is_finite() {
                continue;
            }
            let (bx1, by1, bx2, by2) = boxes[idx].collapsed_f64();
            let (ix1, iy1, ix2, iy2) = (ax1.max(bx1), ay1.max(by1), ax2.min(bx2), ay2.min(by2));
            let (iw, ih) = ((ix2 - ix1).max(0.0), (iy2 - iy1).max(0.0));
            let decayed = if iw == 0.0 || ih == 0.0 {
                cur
            } else {
                // Non-overlap deficit as a sum of non-negative products avoids `1 - IoU` cancellation.
                let inter = iw * ih;
                let (dw_a, dh_a) = ((ix1 - ax1) + (ax2 - ix2), (iy1 - ay1) + (ay2 - iy2));
                let (dw_b, dh_b) = ((ix1 - bx1) + (bx2 - ix2), (iy1 - by1) + (by2 - iy2));
                let deficit = (dw_a * ih + iw * dh_a + dw_a * dh_a) + (dw_b * ih + iw * dh_b + dw_b * dh_b);
                let union = inter + deficit;
                let ov = if union > 0.0 { (inter / union).clamp(0.0, 1.0) } else { 0.0 };
                match sigma64 {
                    Some(s) if ov > 0.0 => (cur as f64 * (-(ov * ov) / s).exp()) as f32,
                    None if ov > iou_thr64 => (cur as f64 * (deficit / union)) as f32,
                    _ => cur,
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

fn suppress_iou_scalar(
    b: Xyxy,
    ba: f32,
    soa: Soa<'_>,
    iou_thr: f32,
    kp: u32,
    sup: &mut [bool],
    mut own: Option<&mut [u32]>,
) {
    if !b.is_finite() {
        return;
    }
    for k in 0..sup.len() {
        if own.is_some() && sup[k] {
            continue;
        }
        let (x1, y1, x2, y2) = (soa.x1[k], soa.y1[k], soa.x2[k], soa.y2[k]);
        if !(x1.is_finite() && y1.is_finite() && x2.is_finite() && y2.is_finite()) {
            continue;
        }
        let inter = (b.x2.min(x2) - b.x1.max(x1)).max(0.0) * (b.y2.min(y2) - b.y1.max(y1)).max(0.0);
        let union = ba + soa.area[k] - inter;
        let ov = if union > 0.0 { inter / union } else { 0.0 };
        if ov > iou_thr {
            sup[k] = true;
            if let Some(ref mut o) = own {
                o[k] = kp;
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[inline(always)]
fn mark_hits(k: usize, mut hits: u32, kp: u32, sup: &mut [bool], own: &mut Option<&mut [u32]>) {
    if let Some(o) = own {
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

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn suppress_iou_avx2(
    b: Xyxy,
    ba: f32,
    soa: Soa<'_>,
    iou_thr: f32,
    kp: u32,
    sup: &mut [bool],
    mut own: Option<&mut [u32]>,
) {
    use std::arch::x86_64::*;

    if !b.is_finite() {
        return;
    }
    let n = sup.len();
    let (vbx1, vby1, vbx2, vby2, vba) = (
        _mm256_set1_ps(b.x1),
        _mm256_set1_ps(b.y1),
        _mm256_set1_ps(b.x2),
        _mm256_set1_ps(b.y2),
        _mm256_set1_ps(ba),
    );
    let (vzero, vthr) = (_mm256_setzero_ps(), _mm256_set1_ps(iou_thr));

    macro_rules! iou_hits_8 {
        ($off:expr) => {{
            let (vx1, vy1, vx2, vy2, va) = unsafe {
                (
                    _mm256_loadu_ps(soa.x1.as_ptr().add($off)),
                    _mm256_loadu_ps(soa.y1.as_ptr().add($off)),
                    _mm256_loadu_ps(soa.x2.as_ptr().add($off)),
                    _mm256_loadu_ps(soa.y2.as_ptr().add($off)),
                    _mm256_loadu_ps(soa.area.as_ptr().add($off)),
                )
            };
            let fin_chk = _mm256_add_ps(
                _mm256_add_ps(_mm256_sub_ps(vx1, vx1), _mm256_sub_ps(vy1, vy1)),
                _mm256_add_ps(_mm256_sub_ps(vx2, vx2), _mm256_sub_ps(vy2, vy2)),
            );
            let c_fin = _mm256_cmp_ps::<_CMP_EQ_OQ>(fin_chk, vzero);
            let iw = _mm256_max_ps(_mm256_sub_ps(_mm256_min_ps(vbx2, vx2), _mm256_max_ps(vbx1, vx1)), vzero);
            let ih = _mm256_max_ps(_mm256_sub_ps(_mm256_min_ps(vby2, vy2), _mm256_max_ps(vby1, vy1)), vzero);
            let inter = _mm256_mul_ps(iw, ih);
            let union = _mm256_sub_ps(_mm256_add_ps(vba, va), inter);
            let ov = _mm256_and_ps(_mm256_div_ps(inter, union), _mm256_cmp_ps::<_CMP_GT_OQ>(union, vzero));
            _mm256_movemask_ps(_mm256_and_ps(_mm256_cmp_ps::<_CMP_GT_OQ>(ov, vthr), c_fin)) as u32
        }};
    }

    let mut k = 0usize;
    while k + 16 <= n {
        let hits = iou_hits_8!(k) | (iou_hits_8!(k + 8) << 8);
        if hits != 0 {
            mark_hits(k, hits, kp, sup, &mut own);
        }
        k += 16;
    }
    while k + 8 <= n {
        let hits = iou_hits_8!(k);
        if hits != 0 {
            mark_hits(k, hits, kp, sup, &mut own);
        }
        k += 8;
    }
    if k < n {
        suppress_iou_scalar(b, ba, soa.slice(k, n), iou_thr, kp, &mut sup[k..], own.map(|o| &mut o[k..]));
    }
}

fn suppress_diou_scalar(
    a: &Xyxy,
    soa: Soa<'_>,
    iou_thr: f32,
    kp: u32,
    sup: &mut [bool],
    mut own: Option<&mut [u32]>,
) {
    let (a_finite, (ax1, ay1, ax2, ay2)) = (a.is_finite(), a.collapsed_f64());
    let (area_a, nonneg_thr) = ((ax2 - ax1) * (ay2 - ay1), iou_thr >= 0.0);
    for k in 0..sup.len() {
        if sup[k] {
            continue;
        }
        let b = Xyxy::new(soa.x1[k], soa.y1[k], soa.x2[k], soa.y2[k]);
        let hit = if a_finite && b.is_finite() {
            let (bx1, by1, bx2, by2) = b.collapsed_f64();
            let (iw, ih) = ((ax2.min(bx2) - ax1.max(bx1)).max(0.0), (ay2.min(by2) - ay1.max(by1)).max(0.0));
            if nonneg_thr && (iw == 0.0 || ih == 0.0) {
                false
            } else {
                let inter = iw * ih;
                let union = area_a + (bx2 - bx1) * (by2 - by1) - inter;
                let iou_val = if union > 0.0 { (inter / union) as f32 } else { 0.0 };
                let (cw, ch) =
                    ((ax2.max(bx2) - ax1.min(bx1)).max(0.0), (ay2.max(by2) - ay1.min(by1)).max(0.0));
                let c2 = cw * cw + ch * ch;
                let (dx, dy) = (((bx1 - ax1) + (bx2 - ax2)) * 0.5, ((by1 - ay1) + (by2 - ay2)) * 0.5);
                let dist = if c2 > 0.0 { ((dx * dx + dy * dy) / c2).min(1.0) as f32 } else { 0.0 };
                iou_val - dist > iou_thr
            }
        } else {
            iou(a, &b, IouKind::Diou) > iou_thr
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
    suppress_prefix(boxes, boxes.len(), iou_thr, limit, track_owner, diou)
}

// Only the score-ordered prefix may win. Every winner still suppresses
// matching boxes in the entire suffix, including the unsorted tail.
fn suppress_prefix(
    boxes: &[Xyxy],
    prefix: usize,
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
    let (mut x1, mut y1, mut x2, mut y2, mut area) =
        (vec![0.0; n], vec![0.0; n], vec![0.0; n], vec![0.0; n], vec![0.0; n]);
    let mut all_finite = iou_thr.is_finite();
    for (i, b) in boxes.iter().enumerate() {
        all_finite &= b.is_finite();
        (x1[i], y1[i], x2[i], y2[i], area[i]) = (b.x1, b.y1, b.x2, b.y2, b.area());
    }
    let soa_all = Soa { x1: &x1, y1: &y1, x2: &x2, y2: &y2, area: &area };
    let mut suppressed = vec![false; n];
    #[cfg(target_arch = "x86_64")]
    let use_avx2 = !diou && all_finite && std::is_x86_feature_detected!("avx2");
    #[cfg(not(target_arch = "x86_64"))]
    let _ = all_finite;

    for i in 0..prefix {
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
        let (bi, ba, start) = (boxes[i], area[i], i + 1);
        let pass = |off: usize, sup: &mut [bool], own: Option<&mut [u32]>| {
            let soa = soa_all.slice(start + off, start + off + sup.len());
            if diou {
                suppress_diou_scalar(&bi, soa, iou_thr, kp, sup, own);
            } else {
                #[cfg(target_arch = "x86_64")]
                if use_avx2 {
                    // SAFETY: AVX2 support detected above, and all inputs are finite.
                    unsafe { suppress_iou_avx2(bi, ba, soa, iou_thr, kp, sup, own) };
                    return;
                }
                suppress_iou_scalar(bi, ba, soa, iou_thr, kp, sup, own);
            }
        };
        let rest_sup = &mut suppressed[start..];
        const CHUNK: usize = 4096;
        if track_owner {
            let rest_own = &mut owner[start..];
            if rest_sup.len() >= PAR_SUPPRESS {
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
            rest_sup.par_chunks_mut(CHUNK).enumerate().for_each(|(c, sup)| pass(c * CHUNK, sup, None));
        } else {
            pass(0, rest_sup, None);
        }
    }
    (keep, owner)
}

#[inline]
pub(super) fn nan_last(s: f32) -> f32 {
    if s.is_nan() { f32::NEG_INFINITY } else { s }
}

/// Order of indices by descending score, ties by ascending index. NaN scores sort last.
fn score_order(scores: &[f32], idx: &mut [u32]) {
    idx.sort_unstable_by(|a, b| {
        nan_last(scores[*b as usize]).total_cmp(&nan_last(scores[*a as usize])).then(a.cmp(b))
    });
}

// Unsigned ascending key for the same order as score_order. Negative
// floats already have descending magnitude order. Reverse the low 31
// bits for nonnegative values, leaving +0 just before -0. The index
// breaks ties, including between NaNs and negative infinity.
fn score_key(score: f32, index: u32) -> u64 {
    let bits = nan_last(score).to_bits();
    let rank = if bits >> 31 == 0 { bits ^ 0x7fff_ffff } else { bits };
    (u64::from(rank) << 32) | u64::from(index)
}

fn validate_batched(ctx: &str, boxes: &[Xyxy], scores: &[f32], classes: &[u32]) {
    assert_eq!(boxes.len(), scores.len(), "{ctx}: boxes/scores length mismatch");
    assert_eq!(boxes.len(), classes.len(), "{ctx}: boxes/classes length mismatch");
    assert!(boxes.len() <= u32::MAX as usize, "{ctx}: too many boxes");
}

/// Group `order` into per-class buckets preserving order inside each bucket.
pub(super) fn bucket_by_class(order: &[u32], classes: &[u32]) -> (Vec<u32>, Vec<(usize, usize)>) {
    let n = order.len();
    let max_class = classes.iter().copied().max().unwrap_or(0) as usize;
    if max_class <= n.max(1024) {
        let mut starts = vec![0usize; max_class + 2];
        // A capped pass can supply only the highest-scoring indices.
        for &id in order {
            starts[classes[id as usize] as usize + 1] += 1;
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
        let mut lo = 0;
        let ranges = bucketed
            .chunk_by(|&a, &b| classes[a as usize] == classes[b as usize])
            .map(|c| {
                let r = (lo, lo + c.len());
                lo = r.1;
                r
            })
            .collect();
        (bucketed, ranges)
    }
}

/// Class-aware NMS. Returns kept input indices sorted by descending score, at most `max_det`.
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

/// Class-aware NMS supporting every [`NmsKind`], returning `(input_index, final_score)` pairs.
///
/// # Panics
/// If slice lengths differ, or if a Gaussian kind has `!sigma.is_finite() || sigma <= 0.0`.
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
    if !kind.is_soft() {
        return batched_nms_inner(
            boxes,
            scores,
            classes,
            iou_thr,
            max_det,
            agnostic,
            false,
            kind == NmsKind::Diou,
        )
        .0
        .into_iter()
        .map(|i| (i, scores[i]))
        .collect();
    }
    batched_soft_dispatch(boxes, scores, classes, iou_thr, &|_| score_thr, false, max_det, agnostic, kind)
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
    validate_batched("batched_nms", boxes, scores, classes);
    let n = boxes.len();
    if n == 0 || max_det == 0 {
        return (Vec::new(), None);
    }
    let run = |indices: &[u32], prefix: usize| {
        suppress_ordered(boxes, classes, indices, prefix, iou_thr, max_det, agnostic, track_owner, diou)
    };
    // Greedy suppression never changes an earlier winner. A prefix that
    // yields the global limit is therefore conclusive. Leave room for some
    // overlaps and only pay for selection when most of the sort can go away.
    if n < 128 || max_det > n / 4 {
        let mut order: Vec<u32> = (0..n as u32).collect();
        score_order(scores, &mut order);
        return run(&order, n);
    }
    let end = 2 * max_det;
    let mut keys: Vec<_> = scores.iter().enumerate().map(|(i, &s)| score_key(s, i as u32)).collect();
    keys.select_nth_unstable(end);
    keys[..end].sort_unstable();
    // Fusion still needs each winner to suppress lower-ranked boxes.
    // Their order doesn't matter unless we need more winners.
    let len = if track_owner { n } else { end };
    let mut order: Vec<u32> = keys[..len].iter().map(|&k| k as u32).collect();
    let partial = run(&order, end);
    // If every tail candidate has an owner, there are no more winners.
    if partial.0.len() == max_det || partial.1.as_ref().is_some_and(|own| !own.contains(&u32::MAX)) {
        return partial;
    }
    drop(partial);
    keys[end..].sort_unstable();
    order.truncate(end);
    order.extend(keys[end..].iter().map(|&k| k as u32));
    drop(keys);
    run(&order, n)
}

#[allow(clippy::too_many_arguments)]
fn suppress_ordered(
    boxes: &[Xyxy],
    classes: &[u32],
    order: &[u32],
    prefix: usize,
    iou_thr: f32,
    max_det: usize,
    agnostic: bool,
    track_owner: bool,
    diou: bool,
) -> (Vec<usize>, Option<Vec<u32>>) {
    let n = boxes.len();
    debug_assert!(!track_owner || order.len() == n);
    if agnostic {
        let sorted: Vec<Xyxy> = order.iter().map(|&i| boxes[i as usize]).collect();
        let (kept_s, own_s) = suppress_prefix(&sorted, prefix, iou_thr, max_det, track_owner, diou);
        let kept = kept_s.into_iter().map(|k| order[k] as usize).collect();
        let own = track_owner.then(|| {
            let mut own = vec![u32::MAX; n];
            for (pos, &o) in own_s.iter().enumerate() {
                if o != u32::MAX {
                    own[order[pos] as usize] = o;
                }
            }
            own
        });
        return (kept, own);
    }

    let (bucketed, ranges) = bucket_by_class(order, classes);
    // Before suppression the mask marks the sorted prefix. Afterwards
    // reuse the same allocation to mark survivors.
    let mut marked = vec![false; n];
    let has_tail = prefix < order.len();
    if has_tail {
        for &id in &order[..prefix] {
            marked[id as usize] = true;
        }
    }
    let run_bucket = |&(lo, hi): &(usize, usize)| -> (Vec<u32>, Vec<u32>) {
        let ids = &bucketed[lo..hi];
        // Stable bucketing keeps potential winners before the unsorted tail.
        let scan = if has_tail { ids.partition_point(|&id| marked[id as usize]) } else { ids.len() };
        if scan == 0 {
            return (Vec::new(), Vec::new());
        }
        let sorted: Vec<Xyxy> = ids.iter().map(|&i| boxes[i as usize]).collect();
        let (k, own) = suppress_prefix(&sorted, scan, iou_thr, max_det, track_owner, diou);
        (k.into_iter().map(|m| ids[m]).collect(), own)
    };
    let parts: Vec<(Vec<u32>, Vec<u32>)> = if order.len() >= PAR_BUCKETS {
        ranges.par_iter().map(run_bucket).collect()
    } else {
        ranges.iter().map(run_bucket).collect()
    };
    // Recover global order directly from the sorted indices. No second sort
    // is needed and the original index still breaks score ties.
    if has_tail {
        marked.fill(false);
    }
    for &id in parts.iter().flat_map(|(k, _)| k) {
        marked[id as usize] = true;
    }
    let kept: Vec<usize> =
        order[..prefix].iter().map(|&id| id as usize).filter(|&id| marked[id]).take(max_det).collect();
    let owner = track_owner.then(|| {
        let mut global_pos = vec![u32::MAX; n];
        for (kp, &cand_id) in kept.iter().enumerate() {
            global_pos[cand_id] = kp as u32;
        }
        let mut owner = vec![u32::MAX; n];
        for (&(lo, hi), (bk_kept, bk_own)) in ranges.iter().zip(&parts) {
            for (&cand_id, &loc_kp) in bucketed[lo..hi].iter().zip(bk_own) {
                if loc_kp != u32::MAX {
                    owner[cand_id as usize] = global_pos[bk_kept[loc_kp as usize] as usize];
                }
            }
        }
        owner
    });
    (kept, owner)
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn packed_ranks_follow_score_order() {
        let scores = [
            f32::NEG_INFINITY,
            f32::NAN,
            -1.,
            -0.,
            0.,
            -0.,
            1.,
            1.,
            f32::INFINITY,
            -f32::NAN,
            f32::from_bits(1),
            -f32::from_bits(1),
            f32::MAX,
            f32::MIN,
        ];
        let mut expected: Vec<u32> = (0..scores.len() as u32).collect();
        let mut keys: Vec<_> = expected.iter().map(|&i| score_key(scores[i as usize], i)).collect();
        score_order(&scores, &mut expected);
        keys.sort_unstable();
        assert!(keys.into_iter().map(|k| k as u32).eq(expected));
    }

    #[test]
    fn capped_suppression_matches_full_order_including_tail_owners() {
        // Equal scores straddle the cut. Sparse class IDs also exercise the
        // stable-sort branch of bucketing. Each repeated box is owned by the
        // first winner of its class at that location.
        let n = 384;
        let limit = 19;
        let mut scores: Vec<_> = (0..n).map(|i| (i % 7) as f32).collect();
        scores[1] = f32::NAN;
        scores[101] = f32::NEG_INFINITY;
        scores[66] = -0.;
        let boxes: Vec<_> = (0..n)
            .map(|i| {
                let x = (i % 47) as f32 * 8.;
                Xyxy::new(x, 0., x + 4., 4.)
            })
            .collect();
        for agnostic in [false, true] {
            for diou in [false, true] {
                for cls in [1, u32::MAX] {
                    let classes: Vec<_> = (0..n).map(|i| if i % 3 == 0 { cls } else { 0 }).collect();
                    let run = |cap, owners| {
                        batched_nms_inner(&boxes, &scores, &classes, 0.5, cap, agnostic, owners, diou)
                    };
                    let (mut expected, owner) = run(n, true);
                    expected.truncate(limit);
                    let mut owner = owner.unwrap();
                    for o in &mut owner {
                        if *o >= limit as u32 {
                            *o = u32::MAX;
                        }
                    }
                    assert!(owner.contains(&u32::MAX));
                    assert!(owner.iter().filter(|&&o| o == (limit - 1) as u32).count() > 1);
                    assert_eq!(run(limit, false), (expected.clone(), None));
                    assert_eq!(run(limit, true), (expected, Some(owner)));
                }
            }
        }
    }

    #[test]
    fn crowded_prefix_continues_to_lower_scores() {
        let n = 256;
        let mut boxes = vec![Xyxy::new(0., 0., 2., 2.); n];
        let classes = vec![1; n];
        let scores = vec![0.5; n];
        for i in [220, 229, 240] {
            let x = i as f32;
            boxes[i] = Xyxy::new(x, 0., x + 4., 4.);
        }
        for agnostic in [false, true] {
            let run = |owners| batched_nms_inner(&boxes, &scores, &classes, 0.5, 3, agnostic, owners, false);
            assert_eq!(run(false), (vec![0, 220, 229], None));
            let mut expected = vec![0; n];
            expected[220] = 1;
            expected[229] = 2;
            expected[240] = u32::MAX;
            assert_eq!(run(true), (vec![0, 220, 229], Some(expected)));
        }
    }

    #[test]
    fn tail_owners_use_first_match_and_respect_absent_classes() {
        // The first two boxes survive each other. Every other box would
        // match both, but class 7 has no winner before the global cap.
        let mut boxes = vec![Xyxy::new(1., 0., 5., 4.); 128];
        boxes[8] = Xyxy::new(0., 0., 4., 4.);
        boxes[9] = Xyxy::new(2., 0., 6., 4.);
        let mut classes = vec![2; boxes.len()];
        classes[127] = 7;
        let mut scores = vec![0.1; boxes.len()];
        scores[8] = 0.8;
        scores[9] = 0.9;
        let (kept, owners) = batched_nms_inner(&boxes, &scores, &classes, 0.5, 2, false, true, false);
        assert_eq!(kept, [9, 8]);
        let mut expected = vec![0; boxes.len()];
        expected[8] = 1;
        expected[127] = u32::MAX;
        assert_eq!(owners.unwrap(), expected);
    }

    #[test]
    fn partial_nan_boxes_never_falsely_suppress_and_match_avx2() {
        let mut boxes = vec![
            Xyxy::new(1., 1., 9., f32::NAN),
            Xyxy::new(0., 0., 10., 10.),
            Xyxy::new(0.5, 0.5, 10.5, 10.5),
            Xyxy::new(f32::NAN, 0., 10., 10.),
            Xyxy::new(0., f32::INFINITY, 10., 10.),
            Xyxy::new(50., 50., 60., 60.),
        ];
        boxes.extend((0..18).map(|i| {
            let x = 100.0 + i as f32 * 20.0;
            if i % 5 == 0 {
                Xyxy::new(1., 1., 9., f32::NAN)
            } else if i % 7 == 0 {
                Xyxy::new(0., 0., 9.8, 9.8)
            } else {
                Xyxy::new(x, 0., x + 10., 10.)
            }
        }));
        let keep = nms_sorted(&boxes, 0.5, 100);
        assert!(keep.contains(&1) && !keep.contains(&2) && keep.contains(&3) && keep.contains(&5));

        #[cfg(target_arch = "x86_64")]
        if std::is_x86_feature_detected!("avx2") {
            let (x1, y1, x2, y2, area): (Vec<_>, Vec<_>, Vec<_>, Vec<_>, Vec<_>) = (
                boxes.iter().map(|b| b.x1).collect(),
                boxes.iter().map(|b| b.y1).collect(),
                boxes.iter().map(|b| b.x2).collect(),
                boxes.iter().map(|b| b.y2).collect(),
                boxes.iter().map(Xyxy::area).collect(),
            );
            let soa = Soa { x1: &x1, y1: &y1, x2: &x2, y2: &y2, area: &area };
            for (pivot, track_own) in
                [(boxes[0], false), (boxes[0], true), (boxes[1], false), (boxes[1], true)]
            {
                let (mut sup_s, mut sup_a) = (vec![false; boxes.len()], vec![false; boxes.len()]);
                let (mut own_s, mut own_a) = (vec![u32::MAX; boxes.len()], vec![u32::MAX; boxes.len()]);
                suppress_iou_scalar(
                    pivot,
                    pivot.area(),
                    soa,
                    0.5,
                    7,
                    &mut sup_s,
                    track_own.then_some(&mut own_s[..]),
                );
                unsafe {
                    suppress_iou_avx2(
                        pivot,
                        pivot.area(),
                        soa,
                        0.5,
                        7,
                        &mut sup_a,
                        track_own.then_some(&mut own_a[..]),
                    );
                }
                assert_eq!((sup_s, own_s), (sup_a, own_a));
            }
        }
    }
}
