//! Forward pass of one tile: up to eight queries of one head against all their visible keys.
//!
//! A tile packs its queries into a `D x 8` panel and computes `scores[key][lane]`, so every dot product adds
//! features in increasing order whatever the tile holds. Exponentials are summed in eight interleaved partial
//! sums (key index modulo eight) that are combined pairwise, and values are accumulated in key order. A causal
//! tile sees keys `0..common` in full and the triangle `common..limit` per lane.

use crate::cpu::elementwise::{fast_exp, ln_scalar};
use crate::cpu::gemm::madd;

/// Queries per tile, one per lane.
pub(super) const QUERIES: usize = 8;
/// Keys per portable score panel.
const KEYS: usize = 4;

/// One lane per query.
pub(super) type Lanes = [f32; QUERIES];

#[derive(Clone, Copy)]
pub(super) struct Tile<'a> {
    /// `[m, d]` queries.
    pub(super) q: &'a [f32],
    /// `[limit, d]` keys.
    pub(super) k: &'a [f32],
    /// `[limit, d]` values.
    pub(super) v: &'a [f32],
    /// `1..=QUERIES`.
    pub(super) m: usize,
    pub(super) d: usize,
    /// Keys visible to query 0, and so to all of them. At least 1.
    pub(super) common: usize,
    /// Keys visible to query `m - 1`. Query `j` sees `common + j` of them if any is hidden from query 0.
    pub(super) limit: usize,
    pub(super) scale: f32,
}

/// Scratch floats [`run_tile`] needs for up to `keys` visible keys, unless that overflows.
pub(super) fn tile_scratch(keys: usize, d: usize) -> Option<usize> {
    keys.checked_add(d)?.checked_mul(QUERIES)
}

/// Keys per `P @ V` pass: keeps the value tile within 16 KiB for `d <= 256` and the scores within 4 KiB.
#[inline]
pub(super) fn value_tile(d: usize) -> usize {
    (4096 / d).clamp(16, 128)
}

/// Write the `m` output rows of `t` (`stride` floats apart from `out`) and its log sums.
///
/// # Safety
/// `out` must be valid for writes of `d` floats at each of `m` rows, exclusively owned by the caller, and `simd`
/// requires AVX2 and FMA. `t` must hold the lengths its fields describe.
pub(super) unsafe fn run_tile(
    t: &Tile<'_>,
    out: *mut f32,
    stride: usize,
    lse: Option<&mut [f32]>,
    scratch: &mut [f32],
    simd: bool,
) {
    assert!(tile_scratch(t.limit, t.d).is_some_and(|n| n <= scratch.len()) && t.q.len() == t.m * t.d);
    assert!(t.k.len() == t.limit * t.d && t.v.len() == t.limit * t.d && (1..=QUERIES).contains(&t.m));
    #[cfg(target_arch = "x86_64")]
    if simd {
        // SAFETY: the caller vouches for AVX2+FMA and the output rows. Lengths were asserted above.
        unsafe { super::avx2::run_tile(t, out, stride, lse, scratch) };
        return;
    }
    debug_assert!(!simd);
    // SAFETY: as above.
    unsafe { run_portable(t, out, stride, lse, scratch) };
}

/// Pack `m` query rows (`[m, d]`) into `packed` (`[d, QUERIES]`), with zeros in unused lanes.
pub(super) fn pack_queries(q: &[f32], d: usize, packed: &mut [Lanes]) {
    if q.len() < d * QUERIES {
        packed.fill([0.0; QUERIES]);
    }
    for (lane, row) in q.chunks_exact(d).enumerate() {
        for (p, &x) in packed.iter_mut().zip(row) {
            p[lane] = x;
        }
    }
}

/// Give the scores of keys a lane cannot see zero weight, whatever the key holds.
#[inline]
pub(super) fn hide_future_keys(scores: &mut [Lanes], common: usize) {
    for (i, row) in scores[common..].iter_mut().enumerate() {
        row[..=i].fill(f32::NEG_INFINITY);
    }
}

/// Combine the eight interleaved partial sums.
#[inline]
pub(super) fn sum8(a: Lanes) -> f32 {
    ((a[0] + a[1]) + (a[2] + a[3])) + ((a[4] + a[5]) + (a[6] + a[7]))
}

/// Store the log sums and return the reciprocal sums that normalise each lane.
#[inline]
pub(super) fn normalise(peak: &Lanes, sum: &Lanes, lse: Option<&mut [f32]>) -> Lanes {
    if let Some(lse) = lse {
        for (l, (&peak, &sum)) in lse.iter_mut().zip(peak.iter().zip(sum)) {
            *l = peak + ln_scalar(sum);
        }
    }
    sum.map(|sum| 1.0 / sum)
}

/// `scores[key] = Q k * scale` for `K` consecutive keys, rounded like the GEMM: the gradient recomputes them with it.
#[inline]
fn score_panel<const K: usize>(packed: &[Lanes], k: &[f32], scale: f32, scores: &mut [Lanes]) {
    let d = packed.len();
    let mut acc = [[-0.0f32; QUERIES]; K];
    for (i, q) in packed.iter().enumerate() {
        for (r, acc) in acc.iter_mut().enumerate() {
            let x = k[r * d + i];
            for (a, &q) in acc.iter_mut().zip(q) {
                *a = madd(q, x, *a);
            }
        }
    }
    for (row, acc) in scores.iter_mut().zip(acc) {
        *row = acc.map(|a| a * scale);
    }
}

/// Largest score (NaN if any is) and sum of `exp(score - peak)` per lane, leaving the exponentials in `scores`.
fn exponentiate(scores: &mut [Lanes]) -> (Lanes, Lanes) {
    let mut peak = [f32::NEG_INFINITY; QUERIES];
    for row in scores.iter() {
        for (peak, &z) in peak.iter_mut().zip(row) {
            *peak = if z > *peak || z.is_nan() { z } else { *peak };
        }
    }
    let mut parts = [[0.0f32; QUERIES]; 8];
    for (key, row) in scores.iter_mut().enumerate() {
        for ((z, &peak), part) in row.iter_mut().zip(&peak).zip(&mut parts[key % 8]) {
            *z = fast_exp(*z - peak);
            *part += *z;
        }
    }
    (peak, std::array::from_fn(|lane| sum8(parts.map(|part| part[lane]))))
}

/// # Safety
/// See [`run_tile`].
unsafe fn run_portable(
    t: &Tile<'_>,
    out: *mut f32,
    stride: usize,
    lse: Option<&mut [f32]>,
    scratch: &mut [f32],
) {
    let Tile { q, k, v, m, d, common, limit, scale } = *t;
    let (scores, packed) = scratch.as_chunks_mut::<QUERIES>().0.split_at_mut(limit);
    let packed = &mut packed[..d];
    pack_queries(q, d, packed);
    let ((panels, tail), full) = (scores.as_chunks_mut::<KEYS>(), limit - limit % KEYS);
    for (panel, k) in panels.iter_mut().zip(k.chunks_exact(KEYS * d)) {
        score_panel::<KEYS>(packed, k, scale, panel);
    }
    for (row, k) in tail.as_chunks_mut::<1>().0.iter_mut().zip(k[full * d..].chunks_exact(d)) {
        score_panel::<1>(packed, k, scale, row);
    }
    hide_future_keys(scores, common);
    let (peak, sum) = exponentiate(scores);
    let inv = normalise(&peak, &sum, lse);
    let axpy = |lane: usize, keys: std::ops::Range<usize>, first: bool| {
        // SAFETY: the caller owns `d` floats at each of the `m` rows, and only one row is borrowed at a time.
        let y = unsafe { std::slice::from_raw_parts_mut(out.add(lane * stride), d) };
        if first {
            y.fill(0.0);
        }
        for (row, v) in scores[keys.clone()].iter().zip(v[keys.start * d..].chunks_exact(d)) {
            let w = row[lane] * inv[lane];
            for (y, &v) in y.iter_mut().zip(v) {
                *y += w * v;
            }
        }
    };
    for start in (0..common).step_by(value_tile(d)) {
        let end = common.min(start + value_tile(d));
        (0..m).for_each(|lane| axpy(lane, start..end, start == 0));
    }
    (1..m).for_each(|lane| axpy(lane, common..limit.min(common + lane), false));
}
