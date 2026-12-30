//! NMS suppression kernels: standard IoU NMS, DIoU-NMS, and batched class-aware bucketing,
//! with AVX2-vectorised SoA suppression loops on x86-64.

use crate::boxes::{IouKind, Xyxy, iou};
use rayon::prelude::*;

use super::NmsKind;

/// Remaining-box count above which one suppression pass is split across threads.
const PAR_SUPPRESS: usize = 1 << 14;
/// Total candidate count above which score-decaying class buckets are processed in parallel.
pub(super) const PAR_BUCKETS: usize = 2048;
/// Upper bound on the pairs of a hard NMS call (winners times boxes, summed over the class buckets) above which its
/// buckets are processed in parallel. Fewer take less time than waking the pool.
const PAR_PAIRS: usize = 1 << 19;
/// Boxes in one vector of the AVX2 passes.
const LANES: usize = 8;

/// Boxes in suppression order, one array per field. Each array is padded by [`LANES`] zeros, so a vector load that
/// starts at any box stays in bounds.
struct BoxArena {
    fields: Vec<f32>,
    stride: usize,
    finite: bool,
}

impl BoxArena {
    fn new(boxes: impl ExactSizeIterator<Item = Xyxy>) -> Self {
        let stride = boxes.len() + LANES;
        let (mut fields, mut finite) = (vec![0.0; 5 * stride], true);
        let (x1, rest) = fields.split_at_mut(stride);
        let (y1, rest) = rest.split_at_mut(stride);
        let (x2, rest) = rest.split_at_mut(stride);
        let (y2, area) = rest.split_at_mut(stride);
        for (i, b) in boxes.enumerate() {
            finite &= b.is_finite();
            (x1[i], y1[i], x2[i], y2[i], area[i]) = (b.x1, b.y1, b.x2, b.y2, b.area());
        }
        Self { fields, stride, finite }
    }

    fn view(&self) -> Soa<'_> {
        let field = |i: usize| &self.fields[i * self.stride..(i + 1) * self.stride];
        Soa { x1: field(0), y1: field(1), x2: field(2), y2: field(3), area: field(4) }
    }
}

#[derive(Clone, Copy)]
struct Soa<'a> {
    x1: &'a [f32],
    y1: &'a [f32],
    x2: &'a [f32],
    y2: &'a [f32],
    area: &'a [f32],
}

impl<'a> Soa<'a> {
    /// The boxes from `lo` on, with the padding after the last one.
    fn starting_at(self, lo: usize) -> Self {
        Self {
            x1: &self.x1[lo..],
            y1: &self.y1[lo..],
            x2: &self.x2[lo..],
            y2: &self.y2[lo..],
            area: &self.area[lo..],
        }
    }

    fn get(self, i: usize) -> Xyxy {
        Xyxy::new(self.x1[i], self.y1[i], self.x2[i], self.y2[i])
    }

    /// Whether a vector load at any multiple of [`LANES`] below `n` is in bounds.
    #[cfg(target_arch = "x86_64")]
    fn covers(self, n: usize) -> bool {
        let need = n.next_multiple_of(LANES);
        [self.x1, self.y1, self.x2, self.y2, self.area].iter().all(|f| f.len() >= need)
    }
}

/// Greedy NMS over `boxes` sorted by descending score; stops after `limit` survivors.
pub fn nms_sorted(boxes: &[Xyxy], iou_thr: f32, limit: usize) -> Vec<usize> {
    suppress_sorted(boxes, iou_thr, limit, false, false).0
}

/// [`nms_sorted`] also returning each input position's first suppressor index in `keep` (`u32::MAX` if none).
///
/// # Panics
/// With more than `u32::MAX` boxes, whose positions would not fit below that marker.
pub fn nms_sorted_with_owner(boxes: &[Xyxy], iou_thr: f32, limit: usize) -> (Vec<usize>, Vec<u32>) {
    suppress_sorted(boxes, iou_thr, limit, true, false)
}

/// Greedy DIoU-NMS (Zheng et al. 2020) over `boxes` sorted by descending score.
pub fn diou_nms_sorted(boxes: &[Xyxy], iou_thr: f32, limit: usize) -> Vec<usize> {
    suppress_sorted(boxes, iou_thr, limit, false, true).0
}

/// [`diou_nms_sorted`] with per-input owner tracking (same convention as [`nms_sorted_with_owner`]).
///
/// # Panics
/// As [`nms_sorted_with_owner`].
pub fn diou_nms_sorted_with_owner(boxes: &[Xyxy], iou_thr: f32, limit: usize) -> (Vec<usize>, Vec<u32>) {
    suppress_sorted(boxes, iou_thr, limit, true, true)
}

fn suppress_sorted(
    boxes: &[Xyxy],
    iou_thr: f32,
    limit: usize,
    track_owner: bool,
    diou: bool,
) -> (Vec<usize>, Vec<u32>) {
    let n = boxes.len();
    assert!(!track_owner || n <= u32::MAX as usize, "nms: too many boxes to track owners");
    let mut owner = if track_owner { vec![u32::MAX; n] } else { Vec::new() };
    if n == 0 || limit == 0 {
        return (Vec::new(), owner);
    }
    let arena = BoxArena::new(boxes.iter().copied());
    let rule = Rule::new(iou_thr, diou, arena.finite);
    let mut suppressed = vec![false; n];
    let decided =
        suppress_prefix(arena.view(), n, limit, rule, &mut suppressed, track_owner.then_some(&mut owner[..]));
    let kept: Vec<usize> = (0..decided).filter(|&i| !suppressed[i]).collect();
    if track_owner {
        // From the winner's position to its rank among the kept boxes.
        let mut rank = vec![u32::MAX; decided];
        for (kp, &i) in kept.iter().enumerate() {
            rank[i] = kp as u32;
        }
        for o in owner.iter_mut().filter(|o| **o != u32::MAX) {
            *o = rank[*o as usize];
        }
    }
    (kept, owner)
}

fn suppress_iou_scalar(
    b: Xyxy,
    ba: f32,
    soa: Soa<'_>,
    iou_thr: f32,
    winner: u32,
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
                o[k] = winner;
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[inline(always)]
fn mark_hits(k: usize, mut hits: u32, winner: u32, sup: &mut [bool], own: &mut Option<&mut [u32]>) {
    if let Some(o) = own {
        while hits != 0 {
            let idx = k + hits.trailing_zeros() as usize;
            if !sup[idx] {
                sup[idx] = true;
                o[idx] = winner;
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

/// AVX2 form of [`suppress_iou_scalar`], with the same result.
///
/// # Safety
/// - The CPU must support AVX2.
/// - `soa` must cover `sup.len()` boxes ([`Soa::covers`]), because the vector loads are unchecked.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn suppress_iou_avx2(
    b: Xyxy,
    ba: f32,
    soa: Soa<'_>,
    iou_thr: f32,
    winner: u32,
    sup: &mut [bool],
    mut own: Option<&mut [u32]>,
) {
    use std::arch::x86_64::*;

    if !b.is_finite() {
        return;
    }
    let n = sup.len();
    debug_assert!(soa.covers(n), "SoA shorter than the vector loads");
    let (vbx1, vby1, vbx2, vby2, vba) = (
        _mm256_set1_ps(b.x1),
        _mm256_set1_ps(b.y1),
        _mm256_set1_ps(b.x2),
        _mm256_set1_ps(b.y2),
        _mm256_set1_ps(ba),
    );
    let (vzero, vthr) = (_mm256_setzero_ps(), _mm256_set1_ps(iou_thr));

    let mut k = 0usize;
    while k < n {
        // SAFETY: `k` is a multiple of LANES below `n`, which the caller's `soa` covers.
        let (vx1, vy1, vx2, vy2, va) = unsafe {
            (
                _mm256_loadu_ps(soa.x1.as_ptr().add(k)),
                _mm256_loadu_ps(soa.y1.as_ptr().add(k)),
                _mm256_loadu_ps(soa.x2.as_ptr().add(k)),
                _mm256_loadu_ps(soa.y2.as_ptr().add(k)),
                _mm256_loadu_ps(soa.area.as_ptr().add(k)),
            )
        };
        let iw = _mm256_max_ps(_mm256_sub_ps(_mm256_min_ps(vbx2, vx2), _mm256_max_ps(vbx1, vx1)), vzero);
        let ih = _mm256_max_ps(_mm256_sub_ps(_mm256_min_ps(vby2, vy2), _mm256_max_ps(vby1, vy1)), vzero);
        let inter = _mm256_mul_ps(iw, ih);
        let union = _mm256_sub_ps(_mm256_add_ps(vba, va), inter);
        // A rounded quotient above the threshold means the exact one is above it too, so `inter` exceeds the exact
        // product and is at least the rounded one. Blocks without such a box, nearly all of them, skip the division.
        // Not-less-than also lets the NaN of an overflowed area through.
        let near = _mm256_cmp_ps::<_CMP_NLT_UQ>(inter, _mm256_mul_ps(vthr, union));
        if _mm256_movemask_ps(near) != 0 {
            let fin_chk = _mm256_add_ps(
                _mm256_add_ps(_mm256_sub_ps(vx1, vx1), _mm256_sub_ps(vy1, vy1)),
                _mm256_add_ps(_mm256_sub_ps(vx2, vx2), _mm256_sub_ps(vy2, vy2)),
            );
            let c_fin = _mm256_cmp_ps::<_CMP_EQ_OQ>(fin_chk, vzero);
            let ov = _mm256_and_ps(_mm256_div_ps(inter, union), _mm256_cmp_ps::<_CMP_GT_OQ>(union, vzero));
            let hits = _mm256_and_ps(_mm256_cmp_ps::<_CMP_GT_OQ>(ov, vthr), c_fin);
            mark_hits(k, _mm256_movemask_ps(hits) as u32 & lanes_below(n - k), winner, sup, &mut own);
        }
        k += LANES;
    }
}

/// Mask of the lanes that hold one of the `left` remaining boxes.
#[cfg(target_arch = "x86_64")]
#[inline(always)]
fn lanes_below(left: usize) -> u32 {
    if left >= LANES { (1 << LANES) - 1 } else { (1 << left) - 1 }
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn diou_hit_f64(
    ax1: f64,
    ay1: f64,
    ax2: f64,
    ay2: f64,
    area_a: f64,
    b: &Xyxy,
    iou_thr: f32,
    nonneg_thr: bool,
) -> bool {
    let (bx1, by1, bx2, by2) = b.collapsed_f64();
    if nonneg_thr && (ax2 <= bx1 || bx2 <= ax1 || ay2 <= by1 || by2 <= ay1) {
        return false;
    }
    let (iw, ih) = ((ax2.min(bx2) - ax1.max(bx1)).max(0.0), (ay2.min(by2) - ay1.max(by1)).max(0.0));
    if nonneg_thr && (iw == 0.0 || ih == 0.0) {
        return false;
    }
    let inter = iw * ih;
    let union = area_a + (bx2 - bx1) * (by2 - by1) - inter;
    let iou_val = if union > 0.0 { (inter / union) as f32 } else { 0.0 };
    if nonneg_thr && iou_val <= iou_thr {
        return false;
    }
    let (cw, ch) = ((ax2.max(bx2) - ax1.min(bx1)).max(0.0), (ay2.max(by2) - ay1.min(by1)).max(0.0));
    let c2 = cw * cw + ch * ch;
    let (dx, dy) = (((bx1 - ax1) + (bx2 - ax2)) * 0.5, ((by1 - ay1) + (by2 - ay2)) * 0.5);
    let dist = if c2 > 0.0 { ((dx * dx + dy * dy) / c2).min(1.0) as f32 } else { 0.0 };
    iou_val - dist > iou_thr
}

fn suppress_diou_scalar(
    a: &Xyxy,
    soa: Soa<'_>,
    iou_thr: f32,
    winner: u32,
    sup: &mut [bool],
    mut own: Option<&mut [u32]>,
) {
    let (a_finite, (ax1, ay1, ax2, ay2)) = (a.is_finite(), a.collapsed_f64());
    let (area_a, nonneg_thr) = ((ax2 - ax1) * (ay2 - ay1), iou_thr >= 0.0);
    if a_finite && nonneg_thr && (ax2 <= ax1 || ay2 <= ay1) {
        return;
    }
    let (ax1_f, ay1_f, ax2_f, ay2_f) = (a.x1, a.y1, a.x2.max(a.x1), a.y2.max(a.y1));
    for k in 0..sup.len() {
        if sup[k] {
            continue;
        }
        let b = soa.get(k);
        if a_finite && nonneg_thr && (ax2_f <= b.x1 || b.x2 <= ax1_f || ay2_f <= b.y1 || b.y2 <= ay1_f) {
            continue;
        }
        let hit = if a_finite && b.is_finite() {
            diou_hit_f64(ax1, ay1, ax2, ay2, area_a, &b, iou_thr, nonneg_thr)
        } else {
            iou(a, &b, IouKind::Diou) > iou_thr
        };
        if hit {
            sup[k] = true;
            if let Some(ref mut o) = own {
                o[k] = winner;
            }
        }
    }
}

/// AVX2 form of [`suppress_diou_scalar`]: a vector `f32` IoU picks the boxes that reach the exact `f64` DIoU check.
///
/// # Safety
/// - The CPU must support AVX2.
/// - `soa` must cover `sup.len()` boxes ([`Soa::covers`]), because the vector loads are unchecked.
///
/// The result matches the scalar form only for finite boxes and a finite `iou_thr >= 0`, and `own`,
/// when given, must be as long as `sup`. Breaking either rule gives wrong output or a panic, not
/// undefined behaviour.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn suppress_diou_avx2(
    a: &Xyxy,
    soa: Soa<'_>,
    iou_thr: f32,
    winner: u32,
    sup: &mut [bool],
    mut own: Option<&mut [u32]>,
) {
    use std::arch::x86_64::*;

    let (ax1, ay1, ax2, ay2) = a.collapsed_f64();
    if ax2 <= ax1 || ay2 <= ay1 {
        return;
    }
    let area_a = (ax2 - ax1) * (ay2 - ay1);
    let n = sup.len();
    debug_assert!(soa.covers(n), "SoA shorter than the vector loads");
    debug_assert!(own.as_ref().is_none_or(|o| o.len() == n), "own and sup lengths differ");
    let (vax1, vay1, vax2, vay2, va) = (
        _mm256_set1_ps(a.x1),
        _mm256_set1_ps(a.y1),
        _mm256_set1_ps(a.x2.max(a.x1)),
        _mm256_set1_ps(a.y2.max(a.y1)),
        _mm256_set1_ps(a.area()),
    );
    // DIoU never exceeds IoU, so a box to suppress has IoU above the threshold. While nothing over- or underflows,
    // the `f32` union is at most 12 units of roundoff above the exact one and the intersection 3 below, together
    // under 1e-6: the slack is four times that. Unions outside the safe range, and thresholds too small for a
    // relative bound, always go to the exact check.
    let floor = _mm256_set1_ps(if iou_thr >= 1e-6 { iou_thr * (1.0 - 4e-6) } else { 0.0 });
    let (vzero, tiny, huge) = (_mm256_setzero_ps(), _mm256_set1_ps(1e-30), _mm256_set1_ps(1e38));

    let mut k = 0usize;
    while k < n {
        // SAFETY: `k` is a multiple of LANES below `n`, which the caller's `soa` covers.
        let (vx1, vy1, vx2, vy2, vb) = unsafe {
            (
                _mm256_loadu_ps(soa.x1.as_ptr().add(k)),
                _mm256_loadu_ps(soa.y1.as_ptr().add(k)),
                _mm256_loadu_ps(soa.x2.as_ptr().add(k)),
                _mm256_loadu_ps(soa.y2.as_ptr().add(k)),
                _mm256_loadu_ps(soa.area.as_ptr().add(k)),
            )
        };
        let iw = _mm256_sub_ps(_mm256_min_ps(vax2, vx2), _mm256_max_ps(vax1, vx1));
        let ih = _mm256_sub_ps(_mm256_min_ps(vay2, vy2), _mm256_max_ps(vay1, vy1));
        let overlap =
            _mm256_and_ps(_mm256_cmp_ps::<_CMP_GT_OQ>(iw, vzero), _mm256_cmp_ps::<_CMP_GT_OQ>(ih, vzero));
        let inter = _mm256_mul_ps(iw, ih);
        let union = _mm256_sub_ps(_mm256_add_ps(va, vb), inter);
        let near = _mm256_cmp_ps::<_CMP_NLT_UQ>(inter, _mm256_mul_ps(floor, union));
        let unsafe_range = _mm256_or_ps(
            _mm256_cmp_ps::<_CMP_NGE_UQ>(union, tiny),
            _mm256_cmp_ps::<_CMP_NLE_UQ>(union, huge),
        );
        let check = _mm256_and_ps(overlap, _mm256_or_ps(near, unsafe_range));
        let mut hits = _mm256_movemask_ps(check) as u32 & lanes_below(n - k);
        while hits != 0 {
            let idx = k + hits.trailing_zeros() as usize;
            hits &= hits - 1;
            if !sup[idx] && diou_hit_f64(ax1, ay1, ax2, ay2, area_a, &soa.get(idx), iou_thr, true) {
                sup[idx] = true;
                if let Some(ref mut o) = own {
                    o[idx] = winner;
                }
            }
        }
        k += LANES;
    }
}

/// How a winner suppresses: the threshold, IoU or DIoU, and whether the AVX2 pass gives the scalar one's result.
#[derive(Clone, Copy)]
struct Rule {
    iou_thr: f32,
    diou: bool,
    #[cfg(target_arch = "x86_64")]
    avx2: bool,
}

impl Rule {
    fn new(iou_thr: f32, diou: bool, finite: bool) -> Self {
        #[cfg(not(target_arch = "x86_64"))]
        let _ = finite;
        Self {
            iou_thr,
            diou,
            #[cfg(target_arch = "x86_64")]
            avx2: finite
                && iou_thr.is_finite()
                && (!diou || iou_thr >= 0.0)
                && std::is_x86_feature_detected!("avx2"),
        }
    }

    /// Suppress the boxes of `soa` (as many as `sup` has entries) that `b` removes, for the winner at `winner`.
    fn pass(self, b: Xyxy, ba: f32, soa: Soa<'_>, winner: u32, sup: &mut [bool], own: Option<&mut [u32]>) {
        #[cfg(target_arch = "x86_64")]
        if self.avx2 {
            assert!(soa.covers(sup.len()), "NMS arena shorter than its boxes");
            // SAFETY: `avx2` is only set after detecting AVX2, and `soa` covers every load. It also requires finite
            // boxes and a finite threshold (non-negative for DIoU), so the result matches the scalar form.
            unsafe {
                if self.diou {
                    suppress_diou_avx2(&b, soa, self.iou_thr, winner, sup, own);
                } else {
                    suppress_iou_avx2(b, ba, soa, self.iou_thr, winner, sup, own);
                }
            }
            return;
        }
        if self.diou {
            suppress_diou_scalar(&b, soa, self.iou_thr, winner, sup, own);
        } else {
            suppress_iou_scalar(b, ba, soa, self.iou_thr, winner, sup, own);
        }
    }
}

/// Greedy suppression over the boxes of `soa`, one per entry of `suppressed`. Only the score-ordered `prefix` may
/// win. Every winner still suppresses matching boxes in the entire suffix, including the unsorted tail.
///
/// Returns how many leading boxes were decided, which is less than `prefix` once `limit` boxes won: the kept boxes
/// are the ones before it that are not `suppressed`. `own` receives the position of each box's first suppressor, for
/// a winner its own.
fn suppress_prefix(
    soa: Soa<'_>,
    prefix: usize,
    limit: usize,
    rule: Rule,
    suppressed: &mut [bool],
    mut own: Option<&mut [u32]>,
) -> usize {
    let mut kept = 0;
    for i in 0..prefix {
        if suppressed[i] {
            continue;
        }
        kept += 1;
        if let Some(own) = &mut own {
            own[i] = i as u32;
        } else if kept == limit {
            return i + 1;
        }
        let (b, ba, start) = (soa.get(i), soa.area[i], i + 1);
        let rest = &mut suppressed[start..];
        let pass = |off: usize, sup: &mut [bool], own: Option<&mut [u32]>| {
            rule.pass(b, ba, soa.starting_at(start + off), i as u32, sup, own);
        };
        const CHUNK: usize = 4096;
        match (own.as_deref_mut(), rest.len() >= PAR_SUPPRESS) {
            (Some(own), true) => rest
                .par_chunks_mut(CHUNK)
                .zip(own[start..].par_chunks_mut(CHUNK))
                .enumerate()
                .for_each(|(c, (sup, own))| pass(c * CHUNK, sup, Some(own))),
            (Some(own), false) => pass(0, rest, Some(&mut own[start..])),
            (None, true) => {
                rest.par_chunks_mut(CHUNK).enumerate().for_each(|(c, sup)| pass(c * CHUNK, sup, None))
            }
            (None, false) => pass(0, rest, None),
        }
        if kept == limit {
            return i + 1;
        }
    }
    prefix
}

#[inline]
pub(super) fn nan_last(s: f32) -> f32 {
    if s.is_nan() { f32::NEG_INFINITY } else { s }
}

// Unsigned rank of a score, ascending for descending scores with NaN last.
// Negative floats already have descending magnitude order. Reverse the low
// 31 bits for nonnegative values, leaving +0 just before -0.
pub(super) fn score_rank(score: f32) -> u32 {
    let bits = nan_last(score).to_bits();
    if bits >> 31 == 0 { bits ^ 0x7fff_ffff } else { bits }
}

// The index breaks ties, including between NaNs and negative infinity.
fn score_key(score: f32, index: u32) -> u64 {
    (u64::from(score_rank(score)) << 32) | u64::from(index)
}

pub(super) fn validate_batched(ctx: &str, boxes: &[Xyxy], scores: &[f32], classes: &[u32]) {
    assert_eq!(boxes.len(), scores.len(), "{ctx}: boxes/scores length mismatch");
    assert_eq!(boxes.len(), classes.len(), "{ctx}: boxes/classes length mismatch");
    assert!(boxes.len() <= u32::MAX as usize, "{ctx}: too many boxes");
}

/// Group the positions `0..n` into per-class buckets, ascending inside each bucket. `class_of` gives a position's
/// class. Returns the grouped positions and each bucket's range in them.
pub(super) fn bucket_by_class(n: usize, class_of: impl Fn(usize) -> u32) -> (Vec<u32>, Vec<(usize, usize)>) {
    let max_class = (0..n).map(&class_of).max().unwrap_or(0) as usize;
    if max_class <= n.max(1024) {
        let mut starts = vec![0u32; max_class + 2];
        for p in 0..n {
            starts[class_of(p) as usize + 1] += 1;
        }
        let mut ranges = Vec::with_capacity(n.min(max_class + 1));
        for c in 0..=max_class {
            let lo = starts[c];
            starts[c + 1] += lo;
            if starts[c + 1] > lo {
                ranges.push((lo as usize, starts[c + 1] as usize));
            }
        }
        let mut bucketed = vec![0u32; n];
        for p in 0..n {
            let fill = &mut starts[class_of(p) as usize];
            bucketed[*fill as usize] = p as u32;
            *fill += 1;
        }
        (bucketed, ranges)
    } else {
        let mut bucketed: Vec<u32> = (0..n as u32).collect();
        bucketed.sort_by_key(|&p| class_of(p as usize));
        let mut lo = 0;
        let ranges = bucketed
            .chunk_by(|&a, &b| class_of(a as usize) == class_of(b as usize))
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
    super::soft::batched_soft_dispatch(
        boxes,
        scores,
        classes,
        iou_thr,
        &|_| score_thr,
        false,
        max_det,
        agnostic,
        kind,
    )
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
    let mut keys: Vec<_> = scores.iter().enumerate().map(|(i, &s)| score_key(s, i as u32)).collect();
    // Greedy suppression never changes an earlier winner. A prefix that
    // yields the global limit is therefore conclusive. Leave room for some
    // overlaps, only pay for selection when most of the sort can go away, and
    // extend the prefix while heavy overlap leaves it short of winners.
    let mut sorted = 0;
    let mut end = if n < 128 || max_det > n / 4 { n } else { 2 * max_det };
    loop {
        if end < n {
            keys[sorted..].select_nth_unstable(end - sorted);
        }
        keys[sorted..end].sort_unstable();
        // Fusion still needs each winner to suppress lower-ranked boxes.
        // Their order doesn't matter unless we need more winners.
        let len = if track_owner { n } else { end };
        let order: Vec<u32> = keys[..len].iter().map(|&k| k as u32).collect();
        let (kept, owner) =
            suppress_ordered(boxes, classes, &order, end, iou_thr, max_det, agnostic, track_owner, diou);
        // If every tail candidate has an owner, there are no more winners.
        if end == n || kept.len() == max_det || owner.as_ref().is_some_and(|own| !own.contains(&u32::MAX)) {
            return (kept, owner);
        }
        sorted = end;
        // Owner tracking scans every box whatever the prefix, so more steps would only repeat that scan.
        end = if track_owner || end > n / 8 { n } else { 4 * end };
    }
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
    let n = order.len();
    debug_assert!(!track_owner || n == boxes.len());
    // Positions in `order` grouped by class. Inside a bucket they ascend, so
    // potential winners come before the unsorted tail.
    let (bucketed, ranges) = if agnostic {
        ((0..n as u32).collect(), vec![(0, n)])
    } else {
        bucket_by_class(n, |p| classes[order[p] as usize])
    };
    let arena = BoxArena::new(bucketed.iter().map(|&p| boxes[order[p as usize] as usize]));
    let (soa, rule) = (arena.view(), Rule::new(iou_thr, diou, arena.finite));
    let mut suppressed = vec![false; n];
    let mut own = if track_owner { vec![u32::MAX; n] } else { Vec::new() };
    let (mut buckets, mut pairs) = (Vec::with_capacity(ranges.len()), 0usize);
    let (mut sup_rest, mut own_rest) = (&mut suppressed[..], &mut own[..]);
    for &(lo, hi) in &ranges {
        let sup = sup_rest.split_off_mut(..hi - lo).expect("bucket in range");
        let own = track_owner.then(|| own_rest.split_off_mut(..hi - lo).expect("bucket in range"));
        let scan = bucketed[lo..hi].partition_point(|&p| (p as usize) < prefix);
        pairs = pairs.saturating_add(scan.min(max_det).saturating_mul(hi - lo));
        buckets.push((lo, scan, sup, own));
    }
    let run = |(lo, scan, sup, own): (usize, usize, &mut [bool], Option<&mut [u32]>)| {
        suppress_prefix(soa.starting_at(lo), scan, max_det, rule, sup, own);
    };
    if buckets.len() > 1 && pairs >= PAR_PAIRS {
        buckets.into_par_iter().for_each(run);
    } else {
        buckets.into_iter().for_each(run);
    }

    // Recover global order directly from the sorted positions. No second sort is needed and the original index
    // still breaks score ties. A bucket that reached `max_det` leaves its later boxes undecided and unsuppressed,
    // but they come after `max_det` winners of their own class, so the cut never reaches them.
    let mut alive = vec![false; prefix];
    for (&p, &sup) in bucketed.iter().zip(&suppressed) {
        if let Some(a) = alive.get_mut(p as usize) {
            *a = !sup;
        }
    }
    let (mut kept, mut rank) =
        (Vec::with_capacity(max_det.min(prefix)), if track_owner { vec![u32::MAX; n] } else { Vec::new() });
    for (p, _) in alive.iter().enumerate().filter(|&(_, &a)| a).take(max_det) {
        if track_owner {
            rank[p] = kept.len() as u32;
        }
        kept.push(order[p] as usize);
    }
    let owner = track_owner.then(|| {
        let mut owner = vec![u32::MAX; n];
        for &(lo, hi) in &ranges {
            for (&p, &winner) in bucketed[lo..hi].iter().zip(&own[lo..hi]) {
                if winner != u32::MAX {
                    owner[order[p as usize] as usize] = rank[bucketed[lo + winner as usize] as usize];
                }
            }
        }
        owner
    });
    (kept, owner)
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
        expected.sort_by(|&a, &b| {
            nan_last(scores[b as usize]).total_cmp(&nan_last(scores[a as usize])).then(a.cmp(&b))
        });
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
            let arena = BoxArena::new(boxes.iter().copied());
            let soa = arena.view();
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
