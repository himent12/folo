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

/// Order of indices by descending score, ties by ascending index. NaN scores sort last.
fn score_order(scores: &[f32], idx: &mut [u32]) {
    let key = |i: &u32| {
        let s = scores[*i as usize];
        if s.is_nan() { f32::NEG_INFINITY } else { s }
    };
    idx.sort_unstable_by(|a, b| key(b).total_cmp(&key(a)).then(a.cmp(b)));
}

/// Group `order` into per-class buckets preserving order inside each bucket.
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
    let (sigma, thr) = (kind.gaussian_sigma(), |_: u32| score_thr);
    if kind.is_matrix() {
        super::matrix::batched_matrix_nms_with_thr(
            boxes, scores, classes, &thr, false, sigma, max_det, agnostic,
        )
    } else {
        batched_soft_nms_with_thr(boxes, scores, classes, iou_thr, &thr, false, sigma, max_det, agnostic)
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
        let (kept_s, own_s) = nms_sorted_inner(&sorted, iou_thr, max_det, track_owner, diou);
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

    let (bucketed, ranges) = bucket_by_class(&order, classes);
    let run_bucket = |&(lo, hi): &(usize, usize)| -> (Vec<u32>, Vec<u32>) {
        let ids = &bucketed[lo..hi];
        let sorted: Vec<Xyxy> = ids.iter().map(|&i| boxes[i as usize]).collect();
        let (k, own) = nms_sorted_inner(&sorted, iou_thr, max_det, track_owner, diou);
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
    let owner = track_owner.then(|| {
        let mut global_pos = vec![u32::MAX; n];
        for (kp, &cand_id) in kept.iter().enumerate() {
            global_pos[cand_id as usize] = kp as u32;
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
    (kept.into_iter().map(|i| i as usize).collect(), owner)
}

/// Shared class-aware bucketing driver for score-decaying NMS variants (Soft-NMS and Matrix-NMS).
#[allow(clippy::too_many_arguments)]
pub(super) fn batched_decay_nms<F>(
    ctx: &str,
    boxes: &[Xyxy],
    scores: &[f32],
    classes: &[u32],
    score_thr_for: &(dyn Fn(u32) -> f32 + Sync),
    sigma: Option<f32>,
    max_det: usize,
    agnostic: bool,
    run_one: F,
) -> Vec<(usize, f32)>
where
    F: Fn(&[Xyxy], &[f32], &dyn Fn(usize) -> f32) -> Vec<(usize, f32)> + Sync,
{
    assert_eq!(boxes.len(), scores.len(), "{ctx}: boxes/scores length mismatch");
    assert_eq!(boxes.len(), classes.len(), "{ctx}: boxes/classes length mismatch");
    if let Some(s) = sigma {
        assert!(s.is_finite() && s > 0.0, "{ctx}: sigma must be finite and > 0, got {s}");
    }
    let n = boxes.len();
    if n == 0 || max_det == 0 {
        return Vec::new();
    }
    assert!(n <= u32::MAX as usize, "{ctx}: too many boxes");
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
    batched_decay_nms(
        "batched_soft_nms",
        boxes,
        scores,
        classes,
        score_thr_for,
        sigma,
        max_det,
        agnostic,
        |b, s, thr_of| soft_nms_sorted_inner(b, s, iou_thr, thr_of, inclusive, sigma, max_det),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn partial_nan_boxes_never_falsely_suppress_and_match_avx2() {
        let mut boxes = vec![
            Xyxy::new(1.0, 1.0, 9.0, f32::NAN),
            Xyxy::new(0.0, 0.0, 10.0, 10.0),
            Xyxy::new(0.5, 0.5, 10.5, 10.5),
            Xyxy::new(f32::NAN, 0.0, 10.0, 10.0),
            Xyxy::new(0.0, f32::INFINITY, 10.0, 10.0),
            Xyxy::new(50.0, 50.0, 60.0, 60.0),
        ];
        for i in 0..18 {
            let x = 100.0 + (i as f32) * 20.0;
            boxes.push(if i % 5 == 0 {
                Xyxy::new(1.0, 1.0, 9.0, f32::NAN)
            } else if i % 7 == 0 {
                Xyxy::new(0.0, 0.0, 9.8, 9.8)
            } else {
                Xyxy::new(x, 0.0, x + 10.0, 10.0)
            });
        }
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
            for pivot in [boxes[0], boxes[1]] {
                for track_own in [false, true] {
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
                        )
                    };
                    assert_eq!((sup_s, own_s), (sup_a, own_a));
                }
            }
        }
    }
}
