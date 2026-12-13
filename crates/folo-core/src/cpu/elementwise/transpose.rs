//! Cache-blocked 2D & 4D AVX2 transpose (8x8, C=3 RGB, C=4 RGBA, block-element swaps) and fast `f32` strided
//! copy helpers.

use super::super::pool_alloc::alloc_uninit;
use super::super::{CHUNK, PAR_MIN, par_chunks, par_for};
use super::{SendPtr, copy_strided_into_slice, copy_strided_with_plan};
use crate::Layout;
use crate::layout::RowPlan;

/// Cache tile side (multiple of 8): a 32×32 `f32` block is 4 KiB and fits comfortably in L1d.
pub(super) const TILE: usize = 32;

#[inline]
fn check_2d_bounds(
    src_len: usize,
    src_rs: usize,
    dst_len: usize,
    dst_rs: usize,
    src_rows: usize,
    src_cols: usize,
    label: &str,
) -> usize {
    let src_need = (src_rows - 1)
        .checked_mul(src_rs)
        .and_then(|v| v.checked_add(src_cols))
        .unwrap_or_else(|| panic!("{label}: source extent overflow"));
    let dst_need = (src_cols - 1)
        .checked_mul(dst_rs)
        .and_then(|v| v.checked_add(src_rows))
        .unwrap_or_else(|| panic!("{label}: destination extent overflow"));
    assert!(dst_rs >= src_rows, "{label}: dst_rs ({dst_rs}) < src_rows ({src_rows})");
    assert!(src_len >= src_need, "{label}: src too short ({src_len} < {src_need})");
    assert!(dst_len >= dst_need, "{label}: dst too short ({dst_len} < {dst_need})");
    dst_need
}

/// Transpose a `src_rows × src_cols` matrix in `src` (row stride `src_rs`) into a `src_cols × src_rows` matrix
/// in `dst` (row stride `dst_rs`): `dst[j * dst_rs + i] = src[i * src_rs + j]`.
///
/// Parallelises across `TILE`-row destination bands or `src_rows` strips when `src_rows * src_cols >= PAR_MIN`.
pub(crate) fn transpose_f32_2d(
    src: &[f32],
    src_rs: usize,
    dst: &mut [f32],
    dst_rs: usize,
    src_rows: usize,
    src_cols: usize,
) {
    if src_rows == 0 || src_cols == 0 {
        return;
    }
    let dst_need =
        check_2d_bounds(src.len(), src_rs, dst.len(), dst_rs, src_rows, src_cols, "transpose_f32_2d");
    let dst = &mut dst[..dst_need];
    if src_rows.saturating_mul(src_cols) < PAR_MIN {
        transpose_f32_2d_serial(src, src_rs, dst, dst_rs, src_rows, src_cols);
        return;
    }
    let (col_bands, row_bands) = (src_cols.div_ceil(TILE), src_rows.div_ceil(TILE));
    if src_cols > TILE && (col_bands >= 8 || col_bands >= row_bands) {
        par_chunks(dst, TILE * dst_rs, &|b, band_dst| {
            let j0 = b * TILE;
            let bh = (src_cols - j0).min(TILE);
            // SAFETY: `band_dst` holds rows `j0..j0 + bh` exclusively, and `src` bounds were checked above.
            unsafe { transpose_band_ptr(src, src_rs, band_dst.as_mut_ptr(), dst_rs, src_rows, j0, bh) };
        });
    } else if src_rows >= 2 * TILE {
        // Tall-skinny matrix (e.g. NHWC -> NCHW): split `src_rows` into cache-line-aligned strips.
        let strip = ((CHUNK / src_cols).max(TILE)).div_ceil(TILE) * TILE;
        let dst_ptr = SendPtr(dst.as_mut_ptr());
        par_for(src_rows.div_ceil(strip), &|t| {
            let i0 = t * strip;
            let rows_t = (src_rows - i0).min(strip);
            let src_sub = &src[i0 * src_rs..(i0 + rows_t - 1) * src_rs + src_cols];
            for j0 in (0..src_cols).step_by(TILE) {
                let bh = (src_cols - j0).min(TILE);
                // SAFETY: each task owns disjoint column range `i0..i0 + rows_t` of every destination row.
                unsafe {
                    transpose_band_ptr(
                        src_sub,
                        src_rs,
                        dst_ptr.ptr().add(j0 * dst_rs + i0),
                        dst_rs,
                        rows_t,
                        j0,
                        bh,
                    );
                }
            }
        });
    } else {
        transpose_f32_2d_serial(src, src_rs, dst, dst_rs, src_rows, src_cols);
    }
}

/// Serial variant of [`transpose_f32_2d`], used inside outer batch parallelism.
pub(crate) fn transpose_f32_2d_serial(
    src: &[f32],
    src_rs: usize,
    dst: &mut [f32],
    dst_rs: usize,
    src_rows: usize,
    src_cols: usize,
) {
    if src_rows == 0 || src_cols == 0 {
        return;
    }
    let dst_need =
        check_2d_bounds(src.len(), src_rs, dst.len(), dst_rs, src_rows, src_cols, "transpose_f32_2d_serial");
    let dst = &mut dst[..dst_need];
    if src_cols <= TILE {
        // SAFETY: `dst` covers all `src_cols` rows of stride `dst_rs >= src_rows`, and `src` bounds were checked.
        unsafe { transpose_band_ptr(src, src_rs, dst.as_mut_ptr(), dst_rs, src_rows, 0, src_cols) };
        return;
    }
    for (b, band_dst) in dst.chunks_mut(TILE * dst_rs).enumerate() {
        let j0 = b * TILE;
        let bh = (src_cols - j0).min(TILE);
        // SAFETY: `band_dst` holds rows `j0..j0 + bh` exclusively, and `src` bounds were checked above.
        unsafe { transpose_band_ptr(src, src_rs, band_dst.as_mut_ptr(), dst_rs, src_rows, j0, bh) };
    }
}

/// Transpose destination rows `j0..j0 + bh` (across `src_rows` columns) into raw `dst_ptr` (row stride `dst_rs`).
///
/// # Safety
/// - `dst_ptr` must be valid for exclusive writes at `dst_ptr.add(j * dst_rs + i)` for all `0 <= j < bh` and
///   `0 <= i < src_rows`, with `dst_rs >= src_rows`.
/// - `src` must contain at least `(src_rows - 1) * src_rs + j0 + bh` elements.
#[inline]
unsafe fn transpose_band_ptr(
    src: &[f32],
    src_rs: usize,
    dst_ptr: *mut f32,
    dst_rs: usize,
    src_rows: usize,
    j0: usize,
    bh: usize,
) {
    #[cfg(target_arch = "x86_64")]
    if std::is_x86_feature_detected!("avx2") {
        // SAFETY: AVX2 was detected above, and the caller guarantees `src` and `dst_ptr` bounds.
        if bh == 3 && j0 == 0 && src_rs == 3 && src_rows >= 8 {
            return unsafe { transpose_c3_deinterleave_avx2(src, dst_ptr, dst_rs, src_rows) };
        }
        if src_rows == 3 && dst_rs == 3 && bh >= 8 {
            return unsafe { transpose_c3_interleave_avx2(src, src_rs, dst_ptr, j0, bh) };
        }
        if bh == 4 && src_rows >= 8 {
            return unsafe { transpose_c4_deinterleave_avx2(src, src_rs, dst_ptr, dst_rs, src_rows, j0) };
        }
        if src_rows == 4 && bh >= 8 {
            return unsafe { transpose_c4_interleave_avx2(src, src_rs, dst_ptr, dst_rs, j0, bh) };
        }
        if bh >= 8 && src_rows >= 8 {
            return unsafe { transpose_band_avx2(src, src_rs, dst_ptr, dst_rs, src_rows, j0, bh) };
        }
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        // SAFETY: caller guarantees `src` and `dst_ptr` bounds.
        if bh == 4 && src_rows >= 4 {
            return unsafe {
                super::transpose_wasm::transpose_c4_deinterleave_wasm(
                    src, src_rs, dst_ptr, dst_rs, src_rows, j0,
                )
            };
        }
        if src_rows == 4 && bh >= 4 {
            return unsafe {
                super::transpose_wasm::transpose_c4_interleave_wasm(src, src_rs, dst_ptr, dst_rs, j0, bh)
            };
        }
        if bh >= 4 && src_rows >= 4 {
            return unsafe {
                super::transpose_wasm::transpose_band_wasm(src, src_rs, dst_ptr, dst_rs, src_rows, j0, bh)
            };
        }
    }
    // SAFETY: forwarded from caller.
    unsafe { transpose_band_scalar_ptr(src, src_rs, dst_ptr, dst_rs, src_rows, j0, bh) };
}

/// Copy transposed rectangle `rows = j_start..j_end`, `cols = i_start..i_end` from `src` to `dst_ptr`.
///
/// # Safety
/// Every `(j, i)` in `(j_start..j_end, i_start..i_end)` must satisfy `j * dst_rs + i` valid in `dst_ptr` and
/// `i * src_rs + j0 + j < src.len()`.
#[inline(always)]
unsafe fn copy_rect_scalar(
    src: &[f32],
    src_rs: usize,
    dst_ptr: *mut f32,
    dst_rs: usize,
    j0: usize,
    j_range: std::ops::Range<usize>,
    i_range: std::ops::Range<usize>,
) {
    let i_start = i_range.start;
    let len = i_range.end - i_start;
    for j in j_range {
        // SAFETY: guaranteed by caller.
        let d = unsafe { std::slice::from_raw_parts_mut(dst_ptr.add(j * dst_rs + i_start), len) };
        for (k, v) in d.iter_mut().enumerate() {
            *v = src[(i_start + k) * src_rs + j0 + j];
        }
    }
}

#[inline]
fn assert_src_extent(src_len: usize, rows_m1: usize, src_rs: usize, col_start: usize, col_count: usize) {
    assert!(
        rows_m1
            .checked_mul(src_rs)
            .and_then(|v| v.checked_add(col_start))
            .and_then(|v| v.checked_add(col_count))
            .is_some_and(|need| src_len >= need)
    );
}

/// Scalar cache-tiled transpose into raw `dst_ptr`.
///
/// # Safety
/// Same invariants as [`transpose_band_ptr`].
#[inline]
unsafe fn transpose_band_scalar_ptr(
    src: &[f32],
    src_rs: usize,
    dst_ptr: *mut f32,
    dst_rs: usize,
    src_rows: usize,
    j0: usize,
    bh: usize,
) {
    assert!(bh > 0 && src_rows > 0 && dst_rs >= src_rows);
    assert_src_extent(src.len(), src_rows - 1, src_rs, j0, bh);
    for i0 in (0..src_rows).step_by(TILE) {
        let i1 = (i0 + TILE).min(src_rows);
        // SAFETY: bounds checked above and `dst_ptr` invariants guaranteed by caller.
        unsafe { copy_rect_scalar(src, src_rs, dst_ptr, dst_rs, j0, 0..bh, i0..i1) };
    }
}

/// AVX2 deinterleave for contiguous 3-channel inputs (`[N, 3] -> [3, N]`, e.g. RGB `NHWC -> NCHW`).
///
/// # Safety
/// The CPU supports AVX2, and `dst_ptr` is valid for writes at `c * dst_rs + i` (`c < 3`, `i < src_rows`).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn transpose_c3_deinterleave_avx2(src: &[f32], dst_ptr: *mut f32, dst_rs: usize, src_rows: usize) {
    use std::arch::x86_64::*;

    assert!(src_rows > 0 && dst_rs >= src_rows);
    assert!(src_rows.checked_mul(3).is_some_and(|need| src.len() >= need));

    let idx_r = _mm256_setr_epi32(0, 3, 6, 1, 4, 7, 2, 5);
    let idx_g = _mm256_setr_epi32(1, 4, 7, 2, 5, 0, 3, 6);
    let idx_b = _mm256_setr_epi32(2, 5, 0, 3, 6, 1, 4, 7);
    let i_vec = src_rows / 8 * 8;
    // SAFETY: `dst_rs >= src_rows` and caller guarantees 3 rows of `dst_rs`.
    let (d0, d1, d2) = unsafe { (dst_ptr, dst_ptr.add(dst_rs), dst_ptr.add(2 * dst_rs)) };
    for i in (0..i_vec).step_by(8) {
        // SAFETY: `i * 3 + 24 <= src_rows * 3 <= src.len()` and `i + 8 <= src_rows`.
        unsafe {
            let sptr = src.as_ptr().add(i * 3);
            let (v0, v1, v2) =
                (_mm256_loadu_ps(sptr), _mm256_loadu_ps(sptr.add(8)), _mm256_loadu_ps(sptr.add(16)));
            let r_mix = _mm256_blend_ps::<0x24>(_mm256_blend_ps::<0x92>(v0, v1), v2);
            let g_mix = _mm256_blend_ps::<0x24>(_mm256_blend_ps::<0x92>(v2, v0), v1);
            let b_mix = _mm256_blend_ps::<0x24>(_mm256_blend_ps::<0x92>(v1, v2), v0);
            _mm256_storeu_ps(d0.add(i), _mm256_permutevar8x32_ps(r_mix, idx_r));
            _mm256_storeu_ps(d1.add(i), _mm256_permutevar8x32_ps(g_mix, idx_g));
            _mm256_storeu_ps(d2.add(i), _mm256_permutevar8x32_ps(b_mix, idx_b));
        }
    }
    for i in i_vec..src_rows {
        let base = i * 3;
        // SAFETY: `i < src_rows`, exclusively owned.
        unsafe {
            *d0.add(i) = src[base];
            *d1.add(i) = src[base + 1];
            *d2.add(i) = src[base + 2];
        }
    }
}

/// AVX2 interleave for 3-row sources into contiguous 3-channel outputs (`[3, N] -> [N, 3]`, e.g. RGB `NCHW -> NHWC`).
///
/// # Safety
/// The CPU supports AVX2, and `dst_ptr` is valid for writes of `bh * 3` contiguous floats.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn transpose_c3_interleave_avx2(src: &[f32], src_rs: usize, dst_ptr: *mut f32, j0: usize, bh: usize) {
    use std::arch::x86_64::*;

    assert!(bh > 0);
    assert_src_extent(src.len(), 2, src_rs, j0, bh);

    let idx_r = _mm256_setr_epi32(0, 3, 6, 1, 4, 7, 2, 5);
    let idx_g = _mm256_setr_epi32(5, 0, 3, 6, 1, 4, 7, 2);
    let idx_b = _mm256_setr_epi32(2, 5, 0, 3, 6, 1, 4, 7);
    let j_vec = bh / 8 * 8;
    for j in (0..j_vec).step_by(8) {
        // SAFETY: `2 * src_rs + j0 + j + 8 <= src.len()` and `j * 3 + 24 <= bh * 3`.
        unsafe {
            let sptr = src.as_ptr().add(j0 + j);
            let r_mix = _mm256_permutevar8x32_ps(_mm256_loadu_ps(sptr), idx_r);
            let g_mix = _mm256_permutevar8x32_ps(_mm256_loadu_ps(sptr.add(src_rs)), idx_g);
            let b_mix = _mm256_permutevar8x32_ps(_mm256_loadu_ps(sptr.add(2 * src_rs)), idx_b);
            let dptr = dst_ptr.add(j * 3);
            _mm256_storeu_ps(dptr, _mm256_blend_ps::<0x24>(_mm256_blend_ps::<0x92>(r_mix, g_mix), b_mix));
            _mm256_storeu_ps(
                dptr.add(8),
                _mm256_blend_ps::<0x24>(_mm256_blend_ps::<0x92>(b_mix, r_mix), g_mix),
            );
            _mm256_storeu_ps(
                dptr.add(16),
                _mm256_blend_ps::<0x24>(_mm256_blend_ps::<0x92>(g_mix, b_mix), r_mix),
            );
        }
    }
    for j in j_vec..bh {
        let col = j0 + j;
        // SAFETY: `j * 3 + 2 < bh * 3`, exclusively owned.
        unsafe {
            let d = dst_ptr.add(j * 3);
            *d = src[col];
            *d.add(1) = src[src_rs + col];
            *d.add(2) = src[2 * src_rs + col];
        }
    }
}

/// AVX2 4-column deinterleave (`[N, 4] -> [4, N]`, e.g. RGBA / 4-box `NHWC -> NCHW`).
///
/// # Safety
/// The CPU supports AVX2, and `dst_ptr` is valid for writes at `c * dst_rs + i` (`c < 4`, `i < src_rows`).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn transpose_c4_deinterleave_avx2(
    src: &[f32],
    src_rs: usize,
    dst_ptr: *mut f32,
    dst_rs: usize,
    src_rows: usize,
    j0: usize,
) {
    use std::arch::x86_64::*;

    assert!(src_rows > 0 && dst_rs >= src_rows);
    assert_src_extent(src.len(), src_rows - 1, src_rs, j0, 4);

    let i_vec = src_rows / 8 * 8;
    // SAFETY: caller guarantees 4 destination rows spaced by `dst_rs >= src_rows`.
    let (d0, d1, d2, d3) =
        unsafe { (dst_ptr, dst_ptr.add(dst_rs), dst_ptr.add(2 * dst_rs), dst_ptr.add(3 * dst_rs)) };
    for i in (0..i_vec).step_by(8) {
        // SAFETY: `(i + 7) * src_rs + j0 + 4 <= src.len()` and `i + 8 <= src_rows`.
        unsafe {
            let sptr = src.as_ptr().add(i * src_rs + j0);
            let (p0, p1, p2, p3) = if src_rs == 4 && j0 == 0 {
                let (v0, v1, v2, v3) = (
                    _mm256_loadu_ps(sptr),
                    _mm256_loadu_ps(sptr.add(8)),
                    _mm256_loadu_ps(sptr.add(16)),
                    _mm256_loadu_ps(sptr.add(24)),
                );
                (
                    _mm256_permute2f128_ps::<0x20>(v0, v2),
                    _mm256_permute2f128_ps::<0x31>(v0, v2),
                    _mm256_permute2f128_ps::<0x20>(v1, v3),
                    _mm256_permute2f128_ps::<0x31>(v1, v3),
                )
            } else {
                let pair = |a: *const f32, b: *const f32| {
                    _mm256_insertf128_ps::<1>(_mm256_castps128_ps256(_mm_loadu_ps(a)), _mm_loadu_ps(b))
                };
                (
                    pair(sptr, sptr.add(4 * src_rs)),
                    pair(sptr.add(src_rs), sptr.add(5 * src_rs)),
                    pair(sptr.add(2 * src_rs), sptr.add(6 * src_rs)),
                    pair(sptr.add(3 * src_rs), sptr.add(7 * src_rs)),
                )
            };
            let (t0, t1, t2, t3) = (
                _mm256_unpacklo_ps(p0, p1),
                _mm256_unpackhi_ps(p0, p1),
                _mm256_unpacklo_ps(p2, p3),
                _mm256_unpackhi_ps(p2, p3),
            );
            _mm256_storeu_ps(d0.add(i), _mm256_shuffle_ps::<0x44>(t0, t2));
            _mm256_storeu_ps(d1.add(i), _mm256_shuffle_ps::<0xEE>(t0, t2));
            _mm256_storeu_ps(d2.add(i), _mm256_shuffle_ps::<0x44>(t1, t3));
            _mm256_storeu_ps(d3.add(i), _mm256_shuffle_ps::<0xEE>(t1, t3));
        }
    }
    for i in i_vec..src_rows {
        let base = i * src_rs + j0;
        // SAFETY: `i < src_rows`, exclusively owned.
        unsafe {
            *d0.add(i) = src[base];
            *d1.add(i) = src[base + 1];
            *d2.add(i) = src[base + 2];
            *d3.add(i) = src[base + 3];
        }
    }
}

/// AVX2 4-row interleave (`[4, N] -> [N, 4]`, e.g. RGBA / 4-box `NCHW -> NHWC`).
///
/// # Safety
/// The CPU supports AVX2, and `dst_ptr` is valid for writes at `j * dst_rs + c` (`j < bh`, `c < 4`).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn transpose_c4_interleave_avx2(
    src: &[f32],
    src_rs: usize,
    dst_ptr: *mut f32,
    dst_rs: usize,
    j0: usize,
    bh: usize,
) {
    use std::arch::x86_64::*;

    assert!(bh > 0 && dst_rs >= 4);
    assert_src_extent(src.len(), 3, src_rs, j0, bh);

    let j_vec = bh / 8 * 8;
    for j in (0..j_vec).step_by(8) {
        // SAFETY: `3 * src_rs + j0 + j + 8 <= src.len()` and `(j + 7) * dst_rs + 4` is owned by caller.
        unsafe {
            let sptr = src.as_ptr().add(j0 + j);
            let (r, g, b, a) = (
                _mm256_loadu_ps(sptr),
                _mm256_loadu_ps(sptr.add(src_rs)),
                _mm256_loadu_ps(sptr.add(2 * src_rs)),
                _mm256_loadu_ps(sptr.add(3 * src_rs)),
            );
            let (t0, t1, t2, t3) = (
                _mm256_unpacklo_ps(r, g),
                _mm256_unpackhi_ps(r, g),
                _mm256_unpacklo_ps(b, a),
                _mm256_unpackhi_ps(b, a),
            );
            let (p0, p1, p2, p3) = (
                _mm256_shuffle_ps::<0x44>(t0, t2),
                _mm256_shuffle_ps::<0xEE>(t0, t2),
                _mm256_shuffle_ps::<0x44>(t1, t3),
                _mm256_shuffle_ps::<0xEE>(t1, t3),
            );
            let dptr = dst_ptr.add(j * dst_rs);
            if dst_rs == 4 {
                _mm256_storeu_ps(dptr, _mm256_permute2f128_ps::<0x20>(p0, p1));
                _mm256_storeu_ps(dptr.add(8), _mm256_permute2f128_ps::<0x20>(p2, p3));
                _mm256_storeu_ps(dptr.add(16), _mm256_permute2f128_ps::<0x31>(p0, p1));
                _mm256_storeu_ps(dptr.add(24), _mm256_permute2f128_ps::<0x31>(p2, p3));
            } else {
                for (k, p) in [p0, p1, p2, p3].into_iter().enumerate() {
                    _mm_storeu_ps(dptr.add(k * dst_rs), _mm256_castps256_ps128(p));
                    _mm_storeu_ps(dptr.add((k + 4) * dst_rs), _mm256_extractf128_ps::<1>(p));
                }
            }
        }
    }
    for j in j_vec..bh {
        let col = j0 + j;
        // SAFETY: `j < bh`, `dst_rs >= 4`, exclusively owned.
        unsafe {
            let d = dst_ptr.add(j * dst_rs);
            for c in 0..4 {
                *d.add(c) = src[c * src_rs + col];
            }
        }
    }
}

/// AVX2 8x8 register-blocked transpose for destination rows `j0..j0 + bh`.
///
/// # Safety
/// The CPU supports AVX2, and `dst_ptr` satisfies the invariants of [`transpose_band_ptr`].
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn transpose_band_avx2(
    src: &[f32],
    src_rs: usize,
    dst_ptr: *mut f32,
    dst_rs: usize,
    src_rows: usize,
    j0: usize,
    bh: usize,
) {
    use std::arch::x86_64::*;

    assert!(bh > 0 && src_rows > 0 && dst_rs >= src_rows);
    assert_src_extent(src.len(), src_rows - 1, src_rs, j0, bh);

    let j_vec = bh / 8 * 8;
    for i0 in (0..src_rows).step_by(TILE) {
        let i1 = (i0 + TILE).min(src_rows);
        let i_vec = i0 + (i1 - i0) / 8 * 8;

        for j in (0..j_vec).step_by(8) {
            for i in (i0..i_vec).step_by(8) {
                // SAFETY: `i + 7 < src_rows`, `j0 + j + 7 < j0 + bh`, and `j + 7 < bh`.
                unsafe {
                    let sptr = src.as_ptr().add(i * src_rs + j0 + j);
                    let r0 = _mm256_loadu_ps(sptr);
                    let r1 = _mm256_loadu_ps(sptr.add(src_rs));
                    let r2 = _mm256_loadu_ps(sptr.add(2 * src_rs));
                    let r3 = _mm256_loadu_ps(sptr.add(3 * src_rs));
                    let r4 = _mm256_loadu_ps(sptr.add(4 * src_rs));
                    let r5 = _mm256_loadu_ps(sptr.add(5 * src_rs));
                    let r6 = _mm256_loadu_ps(sptr.add(6 * src_rs));
                    let r7 = _mm256_loadu_ps(sptr.add(7 * src_rs));

                    let (t0, t1) = (_mm256_unpacklo_ps(r0, r1), _mm256_unpackhi_ps(r0, r1));
                    let (t2, t3) = (_mm256_unpacklo_ps(r2, r3), _mm256_unpackhi_ps(r2, r3));
                    let (t4, t5) = (_mm256_unpacklo_ps(r4, r5), _mm256_unpackhi_ps(r4, r5));
                    let (t6, t7) = (_mm256_unpacklo_ps(r6, r7), _mm256_unpackhi_ps(r6, r7));

                    let (u0, u1) = (_mm256_shuffle_ps::<0x44>(t0, t2), _mm256_shuffle_ps::<0xEE>(t0, t2));
                    let (u2, u3) = (_mm256_shuffle_ps::<0x44>(t1, t3), _mm256_shuffle_ps::<0xEE>(t1, t3));
                    let (u4, u5) = (_mm256_shuffle_ps::<0x44>(t4, t6), _mm256_shuffle_ps::<0xEE>(t4, t6));
                    let (u6, u7) = (_mm256_shuffle_ps::<0x44>(t5, t7), _mm256_shuffle_ps::<0xEE>(t5, t7));

                    let dptr = dst_ptr.add(j * dst_rs + i);
                    _mm256_storeu_ps(dptr, _mm256_permute2f128_ps::<0x20>(u0, u4));
                    _mm256_storeu_ps(dptr.add(dst_rs), _mm256_permute2f128_ps::<0x20>(u1, u5));
                    _mm256_storeu_ps(dptr.add(2 * dst_rs), _mm256_permute2f128_ps::<0x20>(u2, u6));
                    _mm256_storeu_ps(dptr.add(3 * dst_rs), _mm256_permute2f128_ps::<0x20>(u3, u7));
                    _mm256_storeu_ps(dptr.add(4 * dst_rs), _mm256_permute2f128_ps::<0x31>(u0, u4));
                    _mm256_storeu_ps(dptr.add(5 * dst_rs), _mm256_permute2f128_ps::<0x31>(u1, u5));
                    _mm256_storeu_ps(dptr.add(6 * dst_rs), _mm256_permute2f128_ps::<0x31>(u2, u6));
                    _mm256_storeu_ps(dptr.add(7 * dst_rs), _mm256_permute2f128_ps::<0x31>(u3, u7));
                }
            }
            if i_vec < i1 {
                // SAFETY: `j..j + 8 <= bh`, `i_vec..i1 <= src_rows <= dst_rs`.
                unsafe { copy_rect_scalar(src, src_rs, dst_ptr, dst_rs, j0, j..j + 8, i_vec..i1) };
            }
        }
        if j_vec < bh {
            // SAFETY: `j_vec..bh <= bh`, `i0..i1 <= src_rows <= dst_rs`.
            unsafe { copy_rect_scalar(src, src_rs, dst_ptr, dst_rs, j0, j_vec..bh, i0..i1) };
        }
    }
}

/// Choose `(tc, tr)` tile counts for a `rows × cols` block-element transpose with `block`-float elements.
#[inline]
fn block_tile_dims(block: usize) -> (usize, usize) {
    let tc = match block {
        0..=16 => 16,
        17..=64 => 8,
        65..=256 => 4,
        _ => 2,
    };
    let tr = (2048 / (tc * block).max(1)).clamp(4, 32);
    (tc, tr)
}

#[inline]
fn check_blocks_bounds(
    src_len: usize,
    src_rs: usize,
    dst_len: usize,
    rows: usize,
    cols: usize,
    block: usize,
    label: &str,
) -> usize {
    let src_need = (rows - 1)
        .checked_mul(src_rs)
        .and_then(|v| v.checked_add(cols.checked_mul(block)?))
        .unwrap_or_else(|| panic!("{label}: source extent overflow"));
    let dst_need = cols
        .checked_mul(rows)
        .and_then(|v| v.checked_mul(block))
        .unwrap_or_else(|| panic!("{label}: size overflow"));
    assert!(src_len >= src_need, "{label}: src too short ({src_len} < {src_need})");
    assert_eq!(dst_len, dst_need, "{label}: dst length mismatch");
    dst_need
}

/// Copy cache-blocked sub-rectangle `(c0..c1, r_start..r_end)` into raw `dst_ptr` (`rows` blocks per column,
/// with `dst_ptr` starting at column `col_base`).
///
/// # Safety
/// Every `(c, r)` in `(c0..c1, r_start..r_end)` must satisfy `c >= col_base`, own exclusive destination slice
/// `dst_ptr.add(((c - col_base) * rows + r) * block .. + block)`, and read valid source
/// `r * src_rs + c0 * block .. + (c1 - c0) * block`.
#[allow(clippy::too_many_arguments)]
#[inline]
unsafe fn copy_block_strip(
    src: &[f32],
    src_rs: usize,
    dst_ptr: *mut f32,
    rows: usize,
    col_base: usize,
    c0: usize,
    c1: usize,
    r_start: usize,
    r_end: usize,
    tr: usize,
    block: usize,
) {
    for r0 in (r_start..r_end).step_by(tr) {
        let r1 = (r0 + tr).min(r_end);
        for r in r0..r1 {
            let srow = &src[r * src_rs + c0 * block..r * src_rs + c1 * block];
            for c in c0..c1 {
                let d0 = ((c - col_base) * rows + r) * block;
                // SAFETY: guaranteed by caller.
                let d = unsafe { std::slice::from_raw_parts_mut(dst_ptr.add(d0), block) };
                let sc = (c - c0) * block;
                d.copy_from_slice(&srow[sc..sc + block]);
            }
        }
    }
}

/// Cache-blocked transpose of a `rows × cols` grid of `block`-float contiguous strips:
/// `dst[(c * rows + r) * block .. + block] = src[r * src_rs + c * block .. + block]`.
fn transpose_blocks_f32(src: &[f32], src_rs: usize, dst: &mut [f32], rows: usize, cols: usize, block: usize) {
    if rows == 0 || cols == 0 || block == 0 {
        return;
    }
    let dst_need =
        check_blocks_bounds(src.len(), src_rs, dst.len(), rows, cols, block, "transpose_blocks_f32");
    let (tc, tr) = block_tile_dims(block);
    if dst_need < PAR_MIN {
        transpose_blocks_f32_serial(src, src_rs, dst, rows, cols, block);
        return;
    }
    let (col_bands, row_bands) = (cols.div_ceil(tc), rows.div_ceil(tr));
    if cols > tc && (col_bands >= 8 || col_bands >= row_bands) {
        par_chunks(dst, tc * rows * block, &|b, band_dst| {
            let c0 = b * tc;
            let c1 = (c0 + tc).min(cols);
            // SAFETY: `band_dst` exclusively holds columns `c0..c1`, starting at `col_base = c0`.
            unsafe {
                copy_block_strip(src, src_rs, band_dst.as_mut_ptr(), rows, c0, c0, c1, 0, rows, tr, block)
            };
        });
    } else if rows >= 2 * tr {
        let strip = ((CHUNK / (cols * block).max(1)).max(tr)).div_ceil(tr) * tr;
        let dst_ptr = SendPtr(dst.as_mut_ptr());
        par_for(rows.div_ceil(strip), &|t| {
            let r_start = t * strip;
            let r_end = (r_start + strip).min(rows);
            for c0 in (0..cols).step_by(tc) {
                let c1 = (c0 + tc).min(cols);
                // SAFETY: each task owns disjoint `r in r_start..r_end` across all `c`.
                unsafe {
                    copy_block_strip(src, src_rs, dst_ptr.ptr(), rows, 0, c0, c1, r_start, r_end, tr, block)
                };
            }
        });
    } else {
        transpose_blocks_f32_serial(src, src_rs, dst, rows, cols, block);
    }
}

/// Serial variant of [`transpose_blocks_f32`], used inside outer batch parallelism.
fn transpose_blocks_f32_serial(
    src: &[f32],
    src_rs: usize,
    dst: &mut [f32],
    rows: usize,
    cols: usize,
    block: usize,
) {
    if rows == 0 || cols == 0 || block == 0 {
        return;
    }
    check_blocks_bounds(src.len(), src_rs, dst.len(), rows, cols, block, "transpose_blocks_f32_serial");
    let (tc, tr) = block_tile_dims(block);
    let dst_ptr = dst.as_mut_ptr();
    for c0 in (0..cols).step_by(tc) {
        let c1 = (c0 + tc).min(cols);
        // SAFETY: exclusive mutable access to `dst`, bounds checked above.
        unsafe { copy_block_strip(src, src_rs, dst_ptr, rows, 0, c0, c1, 0, rows, tr, block) };
    }
}

/// Dispatch batched plane transposes (`batches` planes of `plane` elements) serially or in parallel.
#[inline]
fn dispatch_batched_planes(
    out: &mut [f32],
    batches: usize,
    plane: usize,
    run_par: impl Fn(usize, &mut [f32]) + Sync,
    run_ser: impl Fn(usize, &mut [f32]) + Sync,
) {
    if batches == 1 {
        run_par(0, out);
    } else if out.len() < PAR_MIN {
        for b in 0..batches {
            run_ser(b, &mut out[b * plane..(b + 1) * plane]);
        }
    } else if batches >= 4 || plane < PAR_MIN {
        par_chunks(out, plane, &run_ser);
    } else {
        for b in 0..batches {
            run_par(b, &mut out[b * plane..(b + 1) * plane]);
        }
    }
}

/// Contiguous copy of `src` through `layout` into an existing `f32` slice, using the cache-blocked AVX2
/// transpose whenever the layout's innermost dimensions form a 2D transpose (`.t()`, batched transpose,
/// `NCHW <-> NHWC`) or a 4D block-element transpose (`[B, S, H, D] <-> [B, H, S, D]`, `[N, C, H, W] <-> [N, H, C, W]`).
pub(crate) fn copy_strided_f32_into_slice(src: &[f32], layout: &Layout, out: &mut [f32]) {
    assert_eq!(out.len(), layout.numel(), "copy_strided_f32_into_slice: length mismatch");
    if out.is_empty() || layout.contiguous_range().is_some() {
        copy_strided_into_slice(src, layout, out);
        return;
    }
    let plan = RowPlan::<1>::new(layout.dims(), [layout.strides()], [layout.offset()]);
    if let Some((batches, cols)) = plan.transpose_plane() {
        let (rows, src_rs) = (plan.len, plan.inner[0]);
        dispatch_batched_planes(
            out,
            batches,
            cols * rows,
            |b, dst| transpose_f32_2d(&src[plan.start_offset(b * cols)[0]..], src_rs, dst, rows, rows, cols),
            |b, dst| {
                transpose_f32_2d_serial(&src[plan.start_offset(b * cols)[0]..], src_rs, dst, rows, rows, cols)
            },
        );
        return;
    }
    if let Some((batches, cols, rows, src_rs)) = plan.block_transpose_plane() {
        let block = plan.len;
        dispatch_batched_planes(
            out,
            batches,
            cols * rows * block,
            |b, dst| {
                transpose_blocks_f32(
                    &src[plan.start_offset(b * cols * rows)[0]..],
                    src_rs,
                    dst,
                    rows,
                    cols,
                    block,
                )
            },
            |b, dst| {
                transpose_blocks_f32_serial(
                    &src[plan.start_offset(b * cols * rows)[0]..],
                    src_rs,
                    dst,
                    rows,
                    cols,
                    block,
                )
            },
        );
        return;
    }
    copy_strided_with_plan(src, &plan, out);
}

/// [`copy_strided_f32_into_slice`] into a caller-provided `Vec<f32>` of `layout.numel()` elements.
pub(crate) fn copy_strided_f32_into(src: &[f32], layout: &Layout, mut out: Vec<f32>) -> Vec<f32> {
    copy_strided_f32_into_slice(src, layout, &mut out);
    out
}

/// A contiguous `Vec<f32>` copy of `src` through `layout` (allocated from the CPU buffer cache).
pub(crate) fn copy_strided_f32(src: &[f32], layout: &Layout) -> Vec<f32> {
    copy_strided_f32_into(src, layout, alloc_uninit(layout.numel()))
}

#[cfg(test)]
mod tests {
    use super::super::copy_strided;
    use super::super::tests::assert_bits_eq;
    use super::*;
    use crate::Tensor;

    fn pattern(n: usize) -> Vec<f32> {
        (0..n).map(|i| ((i as u32).wrapping_mul(2654435761) >> 8) as f32 * 0.001 - 500.0).collect()
    }

    #[test]
    fn transpose_2d_c3_c4_and_tall_parallel_bit_exact() {
        for &(r, c) in &[
            (3, 1),
            (3, 7),
            (3, 8),
            (3, 33),
            (3, 64 * 64),
            (1, 3),
            (7, 3),
            (8, 3),
            (33, 3),
            (256 * 256, 3),
            (4, 9),
            (4, 64 * 64),
            (9, 4),
            (256 * 256, 4),
            (16, 4096),
            (4096, 16),
            (48, 2048),
            (2048, 48),
            (13, 37),
            (129, 257),
            (512, 512),
        ] {
            let src = pattern(r * c);
            let mut got = vec![f32::NAN; r * c];
            transpose_f32_2d(&src, c, &mut got, r, r, c);
            for i in 0..r {
                for j in 0..c {
                    assert_eq!(got[j * r + i].to_bits(), src[i * c + j].to_bits(), "({r}x{c}) ({i},{j})");
                }
            }
        }
    }

    #[test]
    fn transpose_2d_strided_c4_bit_exact() {
        let (src_rs, src_rows) = (11, 29);
        let src = pattern(src_rows * src_rs);
        let mut got = vec![f32::NAN; 4 * 35];
        transpose_f32_2d(&src[2..], src_rs, &mut got, 35, src_rows, 4);
        for j in 0..4 {
            for i in 0..src_rows {
                assert_eq!(got[j * 35 + i].to_bits(), src[2 + i * src_rs + j].to_bits());
            }
        }
        let (dst_rs, src_cols) = (7, 27);
        let src2 = pattern(4 * 40);
        let mut got2 = vec![f32::NAN; src_cols * dst_rs];
        transpose_f32_2d(&src2[3..], 40, &mut got2, dst_rs, 4, src_cols);
        for j in 0..src_cols {
            for i in 0..4 {
                assert_eq!(got2[j * dst_rs + i].to_bits(), src2[3 + i * 40 + j].to_bits());
            }
        }
    }

    #[test]
    fn nchw_nhwc_and_4d_block_transposes_bit_exact() {
        let cases: &[(&[usize], &[usize])] = &[
            (&[1, 3, 128, 128], &[0, 2, 3, 1]),
            (&[1, 128, 128, 3], &[0, 3, 1, 2]),
            (&[2, 4, 65, 63], &[0, 2, 3, 1]),
            (&[2, 65, 63, 4], &[0, 3, 1, 2]),
            (&[1, 16, 80, 80], &[0, 2, 3, 1]),
            (&[1, 80, 80, 16], &[0, 3, 1, 2]),
            (&[4, 32, 32, 32], &[0, 2, 3, 1]),
            (&[1, 128, 8, 64], &[0, 2, 1, 3]),
            (&[1, 8, 128, 64], &[0, 2, 1, 3]),
            (&[2, 65, 12, 32], &[0, 2, 1, 3]),
            (&[5, 17, 7, 13], &[0, 2, 1, 3]),
            (&[1, 512, 4, 64], &[0, 2, 1, 3]),
            (&[1, 4, 512, 64], &[0, 2, 1, 3]),
            (&[2, 32, 64, 64], &[0, 2, 1, 3]),
            (&[1, 64, 32, 19], &[0, 2, 1, 3]),
        ];
        for &(shape, perm) in cases {
            let src = pattern(shape.iter().product());
            let layout = Layout::contiguous(shape).permute(perm);
            assert_bits_eq(
                &copy_strided_f32(&src, &layout),
                &copy_strided(&src, &layout),
                &format!("{shape:?} {perm:?}"),
            );
        }
        let x = Tensor::from_vec(pattern(2 * 30 * 12 * 16), [2, 30, 12, 16]).unwrap();
        let view = x.narrow(1, 3, 20).unwrap().narrow(2, 2, 8).unwrap().permute([0, 2, 1, 3]).unwrap();
        assert!(
            RowPlan::<1>::new(view.dims(), [view.layout().strides()], [view.layout().offset()])
                .block_transpose_plane()
                .is_some()
        );
        assert_eq!(
            view.contiguous().unwrap().to_vec::<f32>().unwrap(),
            copy_strided(&x.to_vec::<f32>().unwrap(), view.layout())
        );

        for (rows, cols, sp, dp) in [
            (1, 1, 0, 0),
            (7, 9, 0, 0),
            (8, 8, 0, 0),
            (13, 29, 3, 5),
            (32, 32, 0, 0),
            (37, 41, 7, 2),
            (73, 19, 1, 4),
            (257, 193, 5, 3),
        ] {
            let (srs, drs) = (cols + sp, rows + dp);
            let mut src: Vec<f32> = (0..rows * srs).map(|i| (i as f32) * 0.5 - 10.0).collect();
            if src.len() > 3 {
                (src[0], src[1], src[2]) = (-0.0, f32::from_bits(0x7fc0_1234), f32::NEG_INFINITY);
            }
            let mut dst = vec![-999.0f32; cols * drs];
            transpose_f32_2d(&src, srs, &mut dst, drs, rows, cols);
            for j in 0..cols {
                for i in 0..rows {
                    assert_eq!(dst[j * drs + i].to_bits(), src[i * srs + j].to_bits());
                }
            }
        }
        for (dims, strides, off, blen) in [
            (&[5, 37, 29][..], &[37 * 29, 1, 37][..], 0, 5 * 37 * 29),
            (&[193, 211], &[1, 193], 7, 193 * 211 + 10),
            (&[2, 181, 191], &[181 * 191, 1, 181], 0, 2 * 181 * 191),
            (&[6, 73, 83], &[73 * 83, 1, 73], 0, 6 * 73 * 83),
            (&[2, 17, 13, 19], &[19 * 17 * 13, 13, 1, 17 * 13], 0, 2 * 19 * 17 * 13),
            (&[2, 19, 17, 13], &[17 * 13 * 19, 1, 13 * 19, 19], 0, 2 * 17 * 13 * 19),
            (&[15, 11], &[1, 3], 2, 15 + 10 * 3 + 4),
            (&[4, 17], &[1, 0], 1, 10),
            (&[0, 12], &[12, 1], 5, 0),
        ] {
            let l = Layout::new(crate::Shape::new(dims), strides.into(), off);
            let mut src: Vec<f32> = (0..blen).map(|i| (i as f32) * 0.25 - 3.0).collect();
            if blen > 2 {
                (src[0], src[1]) = (-0.0, f32::from_bits(0x7fc0_beef));
            }
            assert_bits_eq(&copy_strided_f32(&src, &l), &copy_strided(&src, &l), "copy_strided_f32");
        }
    }
}
