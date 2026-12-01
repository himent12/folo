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
        let r0 = v128_load(sptr as *const v128);
        let r1 = v128_load(sptr.add(src_rs) as *const v128);
        let r2 = v128_load(sptr.add(2 * src_rs) as *const v128);
        let r3 = v128_load(sptr.add(3 * src_rs) as *const v128);
        let t0 = u32x4_shuffle::<0, 4, 1, 5>(r0, r1);
        let t1 = u32x4_shuffle::<2, 6, 3, 7>(r0, r1);
        let t2 = u32x4_shuffle::<0, 4, 1, 5>(r2, r3);
        let t3 = u32x4_shuffle::<2, 6, 3, 7>(r2, r3);
        v128_store(dptr as *mut v128, u32x4_shuffle::<0, 1, 4, 5>(t0, t2));
        v128_store(dptr.add(dst_rs) as *mut v128, u32x4_shuffle::<2, 3, 6, 7>(t0, t2));
        v128_store(dptr.add(2 * dst_rs) as *mut v128, u32x4_shuffle::<0, 1, 4, 5>(t1, t3));
        v128_store(dptr.add(3 * dst_rs) as *mut v128, u32x4_shuffle::<2, 3, 6, 7>(t1, t3));
    }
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
    assert!(
        (src_rows - 1)
            .checked_mul(src_rs)
            .and_then(|v| v.checked_add(j0))
            .and_then(|v| v.checked_add(4))
            .is_some_and(|need| src.len() >= need)
    );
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
    assert!(
        3usize
            .checked_mul(src_rs)
            .and_then(|v| v.checked_add(j0))
            .and_then(|v| v.checked_add(bh))
            .is_some_and(|need| src.len() >= need)
    );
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
    assert!(
        (src_rows - 1)
            .checked_mul(src_rs)
            .and_then(|v| v.checked_add(j0))
            .and_then(|v| v.checked_add(bh))
            .is_some_and(|need| src.len() >= need)
    );
    let j_vec = bh / 4 * 4;
    for i0 in (0..src_rows).step_by(TILE) {
        let i1 = (i0 + TILE).min(src_rows);
        let i_vec = i0 + (i1 - i0) / 4 * 4;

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
                for jc in j..j + 4 {
                    // SAFETY: `jc < bh`, `i_vec..i1 <= src_rows <= dst_rs`.
                    let d = unsafe {
                        std::slice::from_raw_parts_mut(dst_ptr.add(jc * dst_rs + i_vec), i1 - i_vec)
                    };
                    for (k, v) in d.iter_mut().enumerate() {
                        *v = src[(i_vec + k) * src_rs + j0 + jc];
                    }
                }
            }
        }
        for j in j_vec..bh {
            // SAFETY: `j < bh`, `i0..i1 <= src_rows <= dst_rs`.
            let d = unsafe { std::slice::from_raw_parts_mut(dst_ptr.add(j * dst_rs + i0), i1 - i0) };
            for (k, v) in d.iter_mut().enumerate() {
                *v = src[(i0 + k) * src_rs + j0 + j];
            }
        }
    }
}
