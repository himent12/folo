//! WebAssembly SIMD128 (`v128`, 4×4 `f32x4`) cache-tiled 2D transpose and C=4 interleave/deinterleave kernels.

#![cfg(all(target_arch = "wasm32", target_feature = "simd128"))]

use std::arch::wasm32::*;

use super::transpose::TILE;

/// In-register 4×4 transpose from `sptr` (row stride `src_rs`) to `dptr` (row stride `dst_rs`).
///
/// # Safety
/// `sptr` must be valid for 4 rows of 4 floats spaced by `src_rs`, and `dptr` for 4 rows of 4 floats spaced by `dst_rs`.
#[inline(always)]
unsafe fn transpose_4x4_block(sptr: *const f32, src_rs: usize, dptr: *mut f32, dst_rs: usize) {
    // SAFETY: guaranteed by caller.
    unsafe {
        let [r0, r1, r2, r3] = std::array::from_fn(|i| v128_load(sptr.add(i * src_rs) as *const v128));
        let (t0, t1, t2, t3) = (
            u32x4_shuffle::<0, 4, 1, 5>(r0, r1),
            u32x4_shuffle::<2, 6, 3, 7>(r0, r1),
            u32x4_shuffle::<0, 4, 1, 5>(r2, r3),
            u32x4_shuffle::<2, 6, 3, 7>(r2, r3),
        );
        let out = [
            u32x4_shuffle::<0, 1, 4, 5>(t0, t2),
            u32x4_shuffle::<2, 3, 6, 7>(t0, t2),
            u32x4_shuffle::<0, 1, 4, 5>(t1, t3),
            u32x4_shuffle::<2, 3, 6, 7>(t1, t3),
        ];
        for (i, v) in out.into_iter().enumerate() {
            v128_store(dptr.add(i * dst_rs) as *mut v128, v);
        }
    }
}

#[inline]
fn assert_src_bounds(src: &[f32], rows_m1: usize, src_rs: usize, j0: usize, cols: usize) {
    assert!(
        rows_m1
            .checked_mul(src_rs)
            .and_then(|v| v.checked_add(j0))
            .and_then(|v| v.checked_add(cols))
            .is_some_and(|need| src.len() >= need)
    );
}

/// Wasm SIMD128 4-column deinterleave (`[N, 4] -> [4, N]`).
///
/// # Safety
/// `dst_ptr` must be valid for exclusive writes at `c * dst_rs + i` (`c < 4`, `i < src_rows`, `dst_rs >= src_rows`).
pub(super) unsafe fn transpose_c4_deinterleave_wasm(
    src: &[f32],
    src_rs: usize,
    dst_ptr: *mut f32,
    dst_rs: usize,
    src_rows: usize,
    j0: usize,
) {
    assert!(src_rows > 0 && dst_rs >= src_rows);
    assert_src_bounds(src, src_rows - 1, src_rs, j0, 4);
    let i_vec = src_rows / 4 * 4;
    for i in (0..i_vec).step_by(4) {
        // SAFETY: `(i + 3) * src_rs + j0 + 4 <= src.len()` and `i + 4 <= src_rows <= dst_rs`.
        unsafe { transpose_4x4_block(src.as_ptr().add(i * src_rs + j0), src_rs, dst_ptr.add(i), dst_rs) };
    }
    for i in i_vec..src_rows {
        let base = i * src_rs + j0;
        for c in 0..4 {
            // SAFETY: `c < 4`, `i < src_rows`, exclusively owned.
            unsafe { *dst_ptr.add(c * dst_rs + i) = src[base + c] };
        }
    }
}

/// Wasm SIMD128 4-row interleave (`[4, N] -> [N, 4]`).
///
/// # Safety
/// `dst_ptr` must be valid for exclusive writes at `j * dst_rs + c` (`j < bh`, `c < 4`, `dst_rs >= 4`).
pub(super) unsafe fn transpose_c4_interleave_wasm(
    src: &[f32],
    src_rs: usize,
    dst_ptr: *mut f32,
    dst_rs: usize,
    j0: usize,
    bh: usize,
) {
    assert!(bh > 0 && dst_rs >= 4);
    assert_src_bounds(src, 3, src_rs, j0, bh);
    let j_vec = bh / 4 * 4;
    for j in (0..j_vec).step_by(4) {
        // SAFETY: `3 * src_rs + j0 + j + 4 <= src.len()` and `(j + 3) * dst_rs + 4` is owned by caller.
        unsafe { transpose_4x4_block(src.as_ptr().add(j0 + j), src_rs, dst_ptr.add(j * dst_rs), dst_rs) };
    }
    for j in j_vec..bh {
        let col = j0 + j;
        for c in 0..4 {
            // SAFETY: `j < bh`, `c < 4 <= dst_rs`, exclusively owned.
            unsafe { *dst_ptr.add(j * dst_rs + c) = src[c * src_rs + col] };
        }
    }
}

/// Wasm SIMD128 4×4 register-blocked transpose for destination rows `j0..j0 + bh`.
///
/// # Safety
/// `dst_ptr` must be valid for exclusive writes at `j * dst_rs + i` (`j < bh`, `i < src_rows`, `dst_rs >= src_rows`).
pub(super) unsafe fn transpose_band_wasm(
    src: &[f32],
    src_rs: usize,
    dst_ptr: *mut f32,
    dst_rs: usize,
    src_rows: usize,
    j0: usize,
    bh: usize,
) {
    assert!(bh > 0 && src_rows > 0 && dst_rs >= src_rows);
    assert_src_bounds(src, src_rows - 1, src_rs, j0, bh);
    let j_vec = bh / 4 * 4;
    for i0 in (0..src_rows).step_by(TILE) {
        let i1 = (i0 + TILE).min(src_rows);
        let i_vec = i0 + (i1 - i0) / 4 * 4;

        let copy_col = |jc: usize, ia: usize, ib: usize| {
            // SAFETY: `jc < bh`, `ia..ib <= src_rows <= dst_rs`.
            let d = unsafe { std::slice::from_raw_parts_mut(dst_ptr.add(jc * dst_rs + ia), ib - ia) };
            d.iter_mut().enumerate().for_each(|(k, v)| *v = src[(ia + k) * src_rs + j0 + jc]);
        };
        for j in (0..j_vec).step_by(4) {
            for i in (i0..i_vec).step_by(4) {
                // SAFETY: `i + 3 < src_rows`, `j0 + j + 3 < j0 + bh`, and `j + 3 < bh`.
                unsafe {
                    transpose_4x4_block(
                        src.as_ptr().add(i * src_rs + j0 + j),
                        src_rs,
                        dst_ptr.add(j * dst_rs + i),
                        dst_rs,
                    );
                }
            }
            if i_vec < i1 {
                (j..j + 4).for_each(|jc| copy_col(jc, i_vec, i1));
            }
        }
        (j_vec..bh).for_each(|j| copy_col(j, i0, i1));
    }
}
