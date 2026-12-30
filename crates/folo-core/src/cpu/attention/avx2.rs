//! AVX2+FMA kernels of the forward tile (see [`tile`](super::tile) for the order of every reduction).
//!
//! Scores use twelve keys by eight lanes, so that one load of the queries serves twelve sums, more than the FMA
//! latency needs. `P @ V` keeps as many output vectors in registers as fit. A lone query (KV-cache decode, or
//! `N_q % 8 == 1`) has no lanes to share, so its kernels put eight keys in a vector instead. Both visit features
//! and keys in the same order and give the same bits, except those of a NaN.

use std::arch::x86_64::*;
use std::ops::Range;

use super::tile::{Lanes, QUERIES, Tile, hide_future_keys, normalise, pack_queries, sum8, value_tile};

/// `e^x` for `x <= 0`, within 1 ulp down to the smallest subnormal. `-inf` gives 0 and NaN stays NaN.
#[target_feature(enable = "avx2,fma")]
#[inline]
pub(super) fn exp8(x: __m256) -> __m256 {
    let splat = |x: f32| _mm256_set1_ps(x);
    // The second operand of `max` survives if either is NaN. `e^-104` already rounds to zero.
    let x = _mm256_max_ps(splat(-104.0), x);
    // Adding 1.5 * 2^23 rounds to an integer `n` and leaves it in the low mantissa bits. The extra 127 + 64 turns
    // those into the exponent field of `2^(n + 64)`, which is normal for every `n` in `-150..=0`.
    const SHIFT: f32 = 12_582_912.0 + 191.0;
    let shifted = _mm256_fmadd_ps(x, splat(std::f32::consts::LOG2_E), splat(SHIFT));
    let n = _mm256_sub_ps(shifted, splat(SHIFT));
    let power = _mm256_castsi256_ps(_mm256_slli_epi32::<23>(_mm256_castps_si256(shifted)));
    // ln 2 in two parts, then the polynomial of `fast_exp`.
    let r = _mm256_fnmadd_ps(n, splat(0.693_359_4), x);
    let r = _mm256_fnmadd_ps(n, splat(-2.121_944_4e-4), r);
    let mut p = splat(1.987_569_1e-4);
    for c in [1.398_199_9e-3, 8.333_452e-3, 4.166_579_6e-2, 1.666_666_5e-1, 0.5] {
        p = _mm256_fmadd_ps(p, r, splat(c));
    }
    let y = _mm256_add_ps(_mm256_fmadd_ps(_mm256_mul_ps(p, r), r, r), splat(1.0));
    // Only the last product can round, once, into the subnormals.
    _mm256_mul_ps(_mm256_mul_ps(y, power), splat(1.0 / (1u64 << 32) as f32 / (1u64 << 32) as f32))
}

/// All-ones in the first `n < 8` lanes.
#[target_feature(enable = "avx2,fma")]
#[inline]
fn first_lanes(n: usize) -> __m256i {
    _mm256_cmpgt_epi32(_mm256_set1_epi32(n as i32), _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7))
}

/// Columns `i..i + 4` of eight rows `d` floats apart, one vector per column.
///
/// # Safety
/// `p` must be readable at `r * d + i..r * d + i + 4` for `r < 8`.
#[target_feature(enable = "avx2,fma")]
#[inline]
unsafe fn columns4(p: *const f32, d: usize, i: usize) -> [__m256; 4] {
    // Rows `r` and `r + 4` share a vector, so the transpose never crosses a 128-bit lane.
    let pair = |r: usize| {
        // SAFETY: guaranteed by the caller.
        let (low, high) = unsafe { (_mm_loadu_ps(p.add(r * d + i)), _mm_loadu_ps(p.add((r + 4) * d + i))) };
        _mm256_insertf128_ps::<1>(_mm256_castps128_ps256(low), high)
    };
    let (a, b, c, e) = (pair(0), pair(1), pair(2), pair(3));
    let (ab, ce) = (_mm256_unpacklo_ps(a, b), _mm256_unpacklo_ps(c, e));
    let (ab_high, ce_high) = (_mm256_unpackhi_ps(a, b), _mm256_unpackhi_ps(c, e));
    [
        _mm256_shuffle_ps::<0x44>(ab, ce),
        _mm256_shuffle_ps::<0xEE>(ab, ce),
        _mm256_shuffle_ps::<0x44>(ab_high, ce_high),
        _mm256_shuffle_ps::<0xEE>(ab_high, ce_high),
    ]
}

#[target_feature(enable = "avx2,fma")]
fn pack8(q: &[f32], d: usize, packed: &mut [Lanes]) {
    assert!(q.len() == 8 * d && packed.len() == d);
    let full = d & !3;
    for i in (0..full).step_by(4) {
        // SAFETY: `i + 4 <= d`, so the eight rows and the four packed columns are in bounds.
        unsafe {
            for (c, col) in columns4(q.as_ptr(), d, i).into_iter().enumerate() {
                _mm256_storeu_ps(packed.as_mut_ptr().add(i + c).cast(), col);
            }
        }
    }
    for (i, p) in packed.iter_mut().enumerate().skip(full) {
        *p = std::array::from_fn(|lane| q[lane * d + i]);
    }
}

/// `scores[key] = Q k * scale` for `K` consecutive keys.
///
/// # Safety
/// `k` must hold `K` rows of `packed.len()` floats and `scores` `K` rows.
#[target_feature(enable = "avx2,fma")]
#[inline]
unsafe fn score_panel<const K: usize>(packed: &[Lanes], k: *const f32, scale: __m256, scores: *mut Lanes) {
    let d = packed.len();
    let mut acc = [_mm256_set1_ps(-0.0); K];
    // SAFETY: guaranteed by the caller.
    unsafe {
        let rows: [*const f32; K] = std::array::from_fn(|r| k.add(r * d));
        for (i, q) in packed.iter().enumerate() {
            let q = _mm256_loadu_ps(q.as_ptr());
            for (acc, row) in acc.iter_mut().zip(rows) {
                *acc = _mm256_fmadd_ps(q, _mm256_broadcast_ss(&*row.add(i)), *acc);
            }
        }
        for (r, acc) in acc.into_iter().enumerate() {
            _mm256_storeu_ps(scores.add(r).cast(), _mm256_mul_ps(acc, scale));
        }
    }
}

#[target_feature(enable = "avx2,fma")]
fn score_tile(packed: &[Lanes], k: &[f32], scale: f32, scores: &mut [Lanes]) {
    let (d, n, scale) = (packed.len(), scores.len(), _mm256_set1_ps(scale));
    assert!(k.len() == n * d);
    let mut key = 0;
    while key < n {
        // SAFETY: each panel covers at most the `n - key` remaining rows of `k` and `scores`.
        unsafe {
            let (k, s) = (k.as_ptr().add(key * d), scores.as_mut_ptr().add(key));
            key += match n - key {
                12.. => {
                    score_panel::<12>(packed, k, scale, s);
                    12
                }
                8.. => {
                    score_panel::<8>(packed, k, scale, s);
                    8
                }
                4.. => {
                    score_panel::<4>(packed, k, scale, s);
                    4
                }
                _ => {
                    score_panel::<1>(packed, k, scale, s);
                    1
                }
            };
        }
    }
}

/// Running maximum in `$peak` that ignores NaN, which `$nan` remembers.
macro_rules! track_peak {
    ($peak:expr, $nan:expr, $z:expr) => {{
        let z = $z;
        $peak = _mm256_max_ps(z, $peak);
        $nan = _mm256_or_ps($nan, _mm256_cmp_ps::<_CMP_UNORD_Q>(z, z));
    }};
}

/// Largest score (NaN if any is) and sum of `exp(score - peak)` per lane, leaving the exponentials in `scores`.
#[target_feature(enable = "avx2,fma")]
fn exponentiate_tile(scores: &mut [Lanes]) -> (Lanes, Lanes) {
    let load = |row: &Lanes| {
        // SAFETY: a row is eight floats.
        unsafe { _mm256_loadu_ps(row.as_ptr()) }
    };
    let (mut peak, mut nan) = ([_mm256_set1_ps(f32::NEG_INFINITY); 4], _mm256_setzero_ps());
    let (quads, rest) = scores.as_chunks::<4>();
    for quad in quads {
        for (peak, row) in peak.iter_mut().zip(quad) {
            track_peak!(*peak, nan, load(row));
        }
    }
    for row in rest {
        track_peak!(peak[0], nan, load(row));
    }
    let peak = _mm256_max_ps(_mm256_max_ps(peak[0], peak[1]), _mm256_max_ps(peak[2], peak[3]));
    let peak = _mm256_blendv_ps(peak, _mm256_set1_ps(f32::NAN), nan);
    let mut parts = [_mm256_setzero_ps(); 8];
    for block in scores.chunks_mut(8) {
        for (part, row) in parts.iter_mut().zip(block) {
            let e = exp8(_mm256_sub_ps(load(row), peak));
            // SAFETY: a row is eight floats.
            unsafe { _mm256_storeu_ps(row.as_mut_ptr(), e) };
            *part = _mm256_add_ps(*part, e);
        }
    }
    let add = |a, b| _mm256_add_ps(a, b);
    let (low, high) = (
        add(add(parts[0], parts[1]), add(parts[2], parts[3])),
        add(add(parts[4], parts[5]), add(parts[6], parts[7])),
    );
    (to_lanes(peak), to_lanes(add(low, high)))
}

#[target_feature(enable = "avx2,fma")]
#[inline]
fn to_lanes(v: __m256) -> Lanes {
    let mut lanes = [0.0; QUERIES];
    // SAFETY: `lanes` holds eight floats.
    unsafe { _mm256_storeu_ps(lanes.as_mut_ptr(), v) };
    lanes
}

/// `scores[key] = q k * scale` for `8 * B` keys of a lone query. One block alone would wait on its FMA chain.
#[target_feature(enable = "avx2,fma")]
#[inline]
fn score_blocks<const B: usize>(q: &[f32], k: &[f32], scale: f32, scores: &mut [Lanes; B]) {
    let (d, full) = (q.len(), q.len() & !3);
    assert!(k.len() == 8 * B * d);
    let mut acc = [_mm256_set1_ps(-0.0); B];
    for i in (0..full).step_by(4) {
        for (b, acc) in acc.iter_mut().enumerate() {
            // SAFETY: `i + 4 <= d` and `k` holds eight rows of `d` per block.
            let cols = unsafe { columns4(k.as_ptr().add(8 * b * d), d, i) };
            for (&q, col) in q[i..i + 4].iter().zip(cols) {
                *acc = _mm256_fmadd_ps(_mm256_set1_ps(q), col, *acc);
            }
        }
    }
    for (i, &q) in q.iter().enumerate().skip(full) {
        for (b, acc) in acc.iter_mut().enumerate() {
            let col: Lanes = std::array::from_fn(|r| k[(8 * b + r) * d + i]);
            // SAFETY: `col` holds eight floats.
            *acc = _mm256_fmadd_ps(_mm256_set1_ps(q), unsafe { _mm256_loadu_ps(col.as_ptr()) }, *acc);
        }
    }
    *scores = acc.map(|acc| to_lanes(_mm256_mul_ps(acc, _mm256_set1_ps(scale))));
}

/// [`score_tile`] for a lone query, eight keys to a vector.
#[target_feature(enable = "avx2,fma")]
fn score_single(q: &[f32], k: &[f32], scale: f32, scores: &mut [f32]) {
    let d = q.len();
    let (blocks, rest) = scores.as_chunks_mut::<8>();
    let (k_blocks, k_rest) = k.split_at(blocks.len() * 8 * d);
    let (quads, blocks) = blocks.as_chunks_mut::<4>();
    let (k_quads, k_blocks) = k_blocks.split_at(quads.len() * 32 * d);
    for (quad, k) in quads.iter_mut().zip(k_quads.chunks_exact(32 * d)) {
        score_blocks::<4>(q, k, scale, quad);
    }
    for (block, k) in blocks.as_chunks_mut::<1>().0.iter_mut().zip(k_blocks.chunks_exact(8 * d)) {
        score_blocks::<1>(q, k, scale, block);
    }
    for (score, k) in rest.iter_mut().zip(k_rest.chunks_exact(d)) {
        *score = q.iter().zip(k).fold(-0.0f32, |acc, (&q, &k)| q.mul_add(k, acc)) * scale;
    }
}

/// [`exponentiate_tile`] for a lone query. The lanes are its eight interleaved partial sums. `scores` is padded to
/// whole vectors, and what lies past `keys` gets zero weight.
#[target_feature(enable = "avx2,fma")]
fn exponentiate_single(scores: &mut [f32], keys: usize) -> (f32, f32) {
    scores[keys..].fill(f32::NEG_INFINITY);
    let (blocks, rest) = scores.as_chunks_mut::<8>();
    assert!(rest.is_empty());
    let (mut peak, mut nan) = (_mm256_set1_ps(f32::NEG_INFINITY), _mm256_setzero_ps());
    for block in blocks.iter() {
        // SAFETY: a block is eight floats.
        track_peak!(peak, nan, unsafe { _mm256_loadu_ps(block.as_ptr()) });
    }
    let peak = to_lanes(_mm256_blendv_ps(peak, _mm256_set1_ps(f32::NAN), nan))
        .into_iter()
        .fold(f32::NEG_INFINITY, |peak, z| if z > peak || z.is_nan() { z } else { peak });
    let (vpeak, mut parts) = (_mm256_set1_ps(peak), _mm256_setzero_ps());
    for block in blocks {
        // SAFETY: a block is eight floats.
        unsafe {
            let e = exp8(_mm256_sub_ps(_mm256_loadu_ps(block.as_ptr()), vpeak));
            _mm256_storeu_ps(block.as_mut_ptr(), e);
            parts = _mm256_add_ps(parts, e);
        }
    }
    (peak, sum8(to_lanes(parts)))
}

/// `y[r] (+)= sum over keys of w[key * lanes + r] * v[key]`.
#[derive(Clone, Copy)]
struct Values {
    w: *const f32,
    /// Distance between the weights of consecutive keys.
    lanes: usize,
    v: *const f32,
    keys: usize,
    d: usize,
    y: *mut f32,
    /// Distance between output rows.
    stride: usize,
    /// Overwrite `y`, which may be uninitialised.
    first: bool,
}

/// [`Values`] for `M` rows and the `N` vectors from column `x`, the last one through `mask` if `MASKED`.
///
/// # Safety
/// Every pointer of `a` must cover its `M` rows, `a.keys` keys and `a.d` columns, and `x + 8 * N` may exceed
/// `a.d` only by lanes that `mask` disables.
#[target_feature(enable = "avx2,fma")]
#[inline]
unsafe fn value_strip<const M: usize, const N: usize, const MASKED: bool>(
    a: &Values,
    x: usize,
    mask: __m256i,
) {
    // SAFETY: guaranteed by the caller.
    unsafe {
        let load = |p: *const f32| {
            if MASKED { _mm256_maskload_ps(p, mask) } else { _mm256_loadu_ps(p) }
        };
        let mut acc = [[_mm256_setzero_ps(); N]; M];
        if !a.first {
            for (r, acc) in acc.iter_mut().enumerate() {
                for (n, acc) in acc.iter_mut().enumerate() {
                    *acc = load(a.y.add(r * a.stride + x + n * 8));
                }
            }
        }
        for key in 0..a.keys {
            let (w, v) = (a.w.add(key * a.lanes), a.v.add(key * a.d + x));
            let v: [__m256; N] = std::array::from_fn(|n| load(v.add(n * 8)));
            for (r, acc) in acc.iter_mut().enumerate() {
                let w = _mm256_broadcast_ss(&*w.add(r));
                for (acc, v) in acc.iter_mut().zip(v) {
                    *acc = _mm256_fmadd_ps(w, v, *acc);
                }
            }
        }
        for (r, acc) in acc.iter().enumerate() {
            for (n, &acc) in acc.iter().enumerate() {
                let y = a.y.add(r * a.stride + x + n * 8);
                if MASKED { _mm256_maskstore_ps(y, mask, acc) } else { _mm256_storeu_ps(y, acc) }
            }
        }
    }
}

/// [`Values`] for `M` rows of the columns `cols`, as wide as the registers allow.
///
/// # Safety
/// Every pointer of `a` must cover its `M` rows, `a.keys` keys and `a.d >= cols.end` columns.
#[target_feature(enable = "avx2,fma")]
unsafe fn value_rows<const M: usize>(a: &Values, cols: Range<usize>) {
    let (mut x, d, all) = (cols.start, cols.end, _mm256_set1_epi32(-1));
    // SAFETY: every unmasked strip ends at or before `d`, and the mask covers the `d - x < 8` columns left.
    unsafe {
        while M == 1 && x + 64 <= d {
            value_strip::<M, 8, false>(a, x, all);
            x += 64;
        }
        while M <= 2 && x + 32 <= d {
            value_strip::<M, 4, false>(a, x, all);
            x += 32;
        }
        while M <= 6 && x + 16 <= d {
            value_strip::<M, 2, false>(a, x, all);
            x += 16;
        }
        while x + 8 <= d {
            value_strip::<M, 1, false>(a, x, all);
            x += 8;
        }
        if x < d {
            value_strip::<M, 1, true>(a, x, first_lanes(d - x));
        }
    }
}

/// Multiply rows of eight weights by the reciprocal sums. A lone query has eight copies of its own.
#[target_feature(enable = "avx2,fma")]
fn scale_weights(w: &mut [f32], inv: &Lanes) {
    // SAFETY: `inv` and every block hold eight floats.
    unsafe {
        let v = _mm256_loadu_ps(inv.as_ptr());
        let (blocks, rest) = w.as_chunks_mut::<8>();
        for block in blocks {
            _mm256_storeu_ps(block.as_mut_ptr(), _mm256_mul_ps(_mm256_loadu_ps(block.as_ptr()), v));
        }
        rest.iter_mut().zip(inv).for_each(|(w, inv)| *w *= inv);
    }
}

/// # Safety
/// See [`run_tile`](super::tile::run_tile), which also checked every length.
#[target_feature(enable = "avx2,fma")]
pub(super) unsafe fn run_tile(
    t: &Tile<'_>,
    out: *mut f32,
    stride: usize,
    lse: Option<&mut [f32]>,
    scratch: &mut [f32],
) {
    let Tile { q, k, v, m, d, common, limit, scale } = *t;
    let lanes = if m == 1 { 1 } else { QUERIES };
    let (weights, packed) = scratch.split_at_mut((limit * lanes).next_multiple_of(8));
    let inv = if m == 1 {
        score_single(q, k, scale, &mut weights[..limit]);
        let (peak, sum) = exponentiate_single(weights, limit);
        normalise(&[peak; QUERIES], &[sum; QUERIES], lse)
    } else {
        let (packed, scores) =
            (&mut packed.as_chunks_mut::<QUERIES>().0[..d], weights.as_chunks_mut::<QUERIES>().0);
        if m == QUERIES {
            pack8(q, d, packed)
        } else {
            pack_queries(q, d, packed)
        }
        score_tile(packed, k, scale, scores);
        hide_future_keys(scores, common);
        let (peak, sum) = exponentiate_tile(scores);
        normalise(&peak, &sum, lse)
    };
    for start in (0..common).step_by(value_tile(d)) {
        let end = common.min(start + value_tile(d));
        scale_weights(&mut weights[start * lanes..end * lanes], &inv);
        let a = Values {
            w: weights[start * lanes..].as_ptr(),
            lanes,
            v: v[start * d..].as_ptr(),
            keys: end - start,
            d,
            y: out,
            stride,
            first: start == 0,
        };
        // SAFETY: weights and values cover keys `start..end`, and the caller owns the `m` output rows, which the
        // first pass initialises.
        unsafe {
            match m {
                1 => value_rows::<1>(&a, 0..d),
                2 => value_rows::<2>(&a, 0..d),
                3 => value_rows::<3>(&a, 0..d),
                4 => value_rows::<4>(&a, 0..d),
                5 => value_rows::<5>(&a, 0..d),
                6 => value_rows::<6>(&a, 0..d),
                7 => value_rows::<7>(&a, 0..d),
                // Eight rows leave registers for one vector, so every product broadcasts its own weight. Six rows by
                // two vectors and two rows by four share them, but fewer than 16 columns have no second vector.
                _ => {
                    let wide = d & !15;
                    value_rows::<6>(&a, 0..wide);
                    value_rows::<2>(&Values { w: a.w.add(6), y: a.y.add(6 * a.stride), ..a }, 0..wide);
                    value_rows::<8>(&a, wide..d);
                }
            }
        }
    }
    if common == limit {
        return;
    }
    // Row `lane` also sees the first `lane` keys of the triangle.
    scale_weights(&mut weights[common * lanes..], &inv);
    for lane in 1..m {
        let a = Values {
            w: weights[common * lanes + lane..].as_ptr(),
            lanes,
            v: v[common * d..].as_ptr(),
            keys: lane.min(limit - common),
            d,
            // SAFETY: the caller owns row `lane < m`.
            y: unsafe { out.add(lane * stride) },
            stride,
            first: false,
        };
        // SAFETY: as above for one row, over keys below `limit`.
        unsafe { value_rows::<1>(&a, 0..d) };
    }
}
