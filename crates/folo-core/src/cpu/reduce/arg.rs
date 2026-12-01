//! AVX2 row and column-tiled `ArgMax` / `ArgMin` reductions over `[outer, d, inner]`, bitwise identical to
//! the scalar reference on all inputs (first-maximum/minimum tie-breaking, `-0.0 == +0.0`, `±∞`, and
//! first-NaN precedence).

#[cfg(target_arch = "x86_64")]
use super::{avx2_col16_8, has_avx2};
use super::{run_col_tiles, run_rows};
use crate::cpu::PAR_MIN;

/// Column strip width for `inner > 1` arg-reductions (`256 * (4 + 4) = 2 KiB` in L1, zero heap allocs).
pub(super) const ARG_COL_TILE: usize = 256;

#[inline(always)]
pub(super) fn better<const MAX: bool>(v: f32, best: f32) -> bool {
    !best.is_nan() && (v.is_nan() || if MAX { v > best } else { v < best })
}

/// Merge 16 lane-local `(best_val, best_idx)` results plus the remaining scalar `tail` starting at `base`.
#[cfg(any(target_arch = "x86_64", all(target_arch = "wasm32", target_feature = "simd128")))]
#[inline]
pub(super) fn merge_arg_lanes<const MAX: bool>(
    best_vals: &[f32; 16],
    best_idxs: &[i32; 16],
    tail: &[f32],
    base: usize,
) -> i64 {
    let (mut best, mut bi) = (best_vals[0], best_idxs[0] as usize);
    for k in 1..16 {
        let (v, idx) = (best_vals[k], best_idxs[k] as usize);
        let wins = if best.is_nan() {
            v.is_nan() && idx < bi
        } else {
            v.is_nan() || if MAX { v > best } else { v < best } || (v == best && idx < bi)
        };
        if wins {
            (best, bi) = (v, idx);
        }
    }
    for (off, &v) in tail.iter().enumerate() {
        if better::<MAX>(v, best) {
            (best, bi) = (v, base + off);
        }
    }
    bi as i64
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
fn arg_take8<const MAX: bool>(
    v: std::arch::x86_64::__m256,
    b: std::arch::x86_64::__m256,
) -> std::arch::x86_64::__m256 {
    use std::arch::x86_64::*;
    let cmp = if MAX { _mm256_cmp_ps::<_CMP_GT_OQ>(v, b) } else { _mm256_cmp_ps::<_CMP_LT_OQ>(v, b) };
    _mm256_and_ps(_mm256_cmp_ps::<_CMP_ORD_Q>(b, b), _mm256_or_ps(cmp, _mm256_cmp_ps::<_CMP_UNORD_Q>(v, v)))
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn arg_row_avx2<const MAX: bool>(row: &[f32]) -> i64 {
    use std::arch::x86_64::*;
    debug_assert!(row.len() >= 16 && row.len() <= i32::MAX as usize);
    let ((chunks, tail), (mut best_vals, mut best_idxs)) = (row.as_chunks::<16>(), ([0f32; 16], [0i32; 16]));
    // SAFETY: `chunks` is non-empty (`row.len() >= 16`), each chunk is `[f32; 16]`, and AVX2 is enabled.
    unsafe {
        let first = chunks[0].as_ptr();
        let (mut b0, mut b1) = (_mm256_loadu_ps(first), _mm256_loadu_ps(first.add(8)));
        let (mut i0, mut i1) =
            (_mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7), _mm256_setr_epi32(8, 9, 10, 11, 12, 13, 14, 15));
        let step = _mm256_set1_epi32(16);
        let (mut cur0, mut cur1) = (_mm256_add_epi32(i0, step), _mm256_add_epi32(i1, step));
        for c in &chunks[1..] {
            let (v0, v1) = (_mm256_loadu_ps(c.as_ptr()), _mm256_loadu_ps(c.as_ptr().add(8)));
            let (t0, t1) = (arg_take8::<MAX>(v0, b0), arg_take8::<MAX>(v1, b1));
            (b0, b1) = (_mm256_blendv_ps(b0, v0, t0), _mm256_blendv_ps(b1, v1, t1));
            i0 =
                _mm256_castps_si256(_mm256_blendv_ps(_mm256_castsi256_ps(i0), _mm256_castsi256_ps(cur0), t0));
            i1 =
                _mm256_castps_si256(_mm256_blendv_ps(_mm256_castsi256_ps(i1), _mm256_castsi256_ps(cur1), t1));
            (cur0, cur1) = (_mm256_add_epi32(cur0, step), _mm256_add_epi32(cur1, step));
        }
        _mm256_storeu_ps(best_vals.as_mut_ptr(), b0);
        _mm256_storeu_ps(best_vals.as_mut_ptr().add(8), b1);
        _mm256_storeu_si256(best_idxs.as_mut_ptr() as *mut __m256i, i0);
        _mm256_storeu_si256(best_idxs.as_mut_ptr().add(8) as *mut __m256i, i1);
    }
    merge_arg_lanes::<MAX>(&best_vals, &best_idxs, tail, chunks.len() * 16)
}

#[inline]
fn arg_row<const MAX: bool>(row: &[f32]) -> i64 {
    #[cfg(target_arch = "x86_64")]
    if row.len() >= 16 && row.len() <= i32::MAX as usize && has_avx2() {
        // SAFETY: AVX2 detected and `16 <= row.len() <= i32::MAX`.
        return unsafe { arg_row_avx2::<MAX>(row) };
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    if row.len() >= 16 && row.len() <= i32::MAX as usize {
        return super::wasm_simd::arg_row_wasm::<MAX>(row);
    }
    let (mut bi, mut best) = (0usize, row[0]);
    for (r, &v) in row.iter().enumerate().skip(1) {
        if better::<MAX>(v, best) {
            (best, bi) = (v, r);
        }
    }
    bi as i64
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn arg_col_tile_avx2<const MAX: bool>(
    src: &[f32],
    dst: &mut [i64],
    d: usize,
    inner: usize,
    c0: usize,
) {
    use std::arch::x86_64::*;
    let tw = dst.len();
    debug_assert!(tw <= ARG_COL_TILE && d <= i32::MAX as usize);
    let (mut best_v, mut best_i) = ([0f32; ARG_COL_TILE], [0i32; ARG_COL_TILE]);
    best_v[..tw].copy_from_slice(&src[c0..c0 + tw]);
    let v8 = tw / 8 * 8;
    for r in 1..d {
        let row = &src[r * inner + c0..r * inner + c0 + tw];
        let vr_ps = _mm256_castsi256_ps(_mm256_set1_epi32(r as i32));
        // SAFETY: `j + 8 <= v8 <= tw <= ARG_COL_TILE` and AVX2 is enabled.
        unsafe {
            avx2_col16_8!(tw, |j| {
                let (rp, bp, ip) =
                    (row.as_ptr().add(j), best_v.as_mut_ptr().add(j), best_i.as_mut_ptr().add(j));
                let (v, b) = (_mm256_loadu_ps(rp), _mm256_loadu_ps(bp));
                let t = arg_take8::<MAX>(v, b);
                _mm256_storeu_ps(bp, _mm256_blendv_ps(b, v, t));
                let bi = _mm256_castsi256_ps(_mm256_loadu_si256(ip as *const __m256i));
                _mm256_storeu_si256(ip as *mut __m256i, _mm256_castps_si256(_mm256_blendv_ps(bi, vr_ps, t)));
            });
        }
        for jj in v8..tw {
            if better::<MAX>(row[jj], best_v[jj]) {
                (best_v[jj], best_i[jj]) = (row[jj], r as i32);
            }
        }
    }
    // SAFETY: `j + 8 <= v8 <= tw == dst.len()`.
    unsafe {
        for j in (0..v8).step_by(8) {
            let idx8 = _mm256_loadu_si256(best_i.as_ptr().add(j) as *const __m256i);
            _mm256_storeu_si256(
                dst.as_mut_ptr().add(j) as *mut __m256i,
                _mm256_cvtepi32_epi64(_mm256_castsi256_si128(idx8)),
            );
            _mm256_storeu_si256(
                dst.as_mut_ptr().add(j + 4) as *mut __m256i,
                _mm256_cvtepi32_epi64(_mm256_extracti128_si256::<1>(idx8)),
            );
        }
    }
    for jj in v8..tw {
        dst[jj] = best_i[jj] as i64;
    }
}

fn arg_col_tile<const MAX: bool>(src: &[f32], dst: &mut [i64], d: usize, inner: usize, c0: usize) {
    #[cfg(target_arch = "x86_64")]
    if dst.len() >= 8 && d <= i32::MAX as usize && has_avx2() {
        // SAFETY: AVX2 detected, `dst.len() <= ARG_COL_TILE`, and `d <= i32::MAX`.
        return unsafe { arg_col_tile_avx2::<MAX>(src, dst, d, inner, c0) };
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    if dst.len() >= 4 && d <= i32::MAX as usize {
        return super::wasm_simd::arg_col_tile_wasm::<MAX>(src, dst, d, inner, c0);
    }
    let (tw, mut best) = (dst.len(), [0f32; ARG_COL_TILE]);
    best[..tw].copy_from_slice(&src[c0..c0 + tw]);
    dst.fill(0);
    for r in 1..d {
        let row = &src[r * inner + c0..r * inner + c0 + tw];
        for j in 0..tw {
            if better::<MAX>(row[j], best[j]) {
                (best[j], dst[j]) = (row[j], r as i64);
            }
        }
    }
}

fn reduce_arg_impl<const MAX: bool>(x: &[f32], (outer, d, inner): (usize, usize, usize)) -> Vec<i64> {
    let mut out = vec![0i64; outer * inner];
    if out.is_empty() || d <= 1 {
        return out;
    }
    let par = outer * d * inner >= PAR_MIN;
    if inner == 1 {
        run_rows(&mut out, d, par, |o, slot| *slot = arg_row::<MAX>(&x[o * d..(o + 1) * d]));
    } else {
        run_col_tiles(&mut out, (outer, inner), ARG_COL_TILE, par, |o, c0, dst| {
            arg_col_tile::<MAX>(&x[o * d * inner..(o + 1) * d * inner], dst, d, inner, c0);
        });
    }
    out
}

/// `ArgMax` (`max == true`) or `ArgMin` (`max == false`) over the middle dim of `[outer, d, inner]`.
pub(crate) fn reduce_arg(max: bool, x: &[f32], dims: (usize, usize, usize)) -> Vec<i64> {
    if max { reduce_arg_impl::<true>(x, dims) } else { reduce_arg_impl::<false>(x, dims) }
}
