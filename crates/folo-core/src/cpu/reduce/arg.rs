//! AVX2 row and column-tiled `ArgMax` / `ArgMin` reductions over `[outer, d, inner]`, bitwise identical to
//! the scalar reference on all inputs (first-maximum/minimum tie-breaking, `-0.0 == +0.0`, `±∞`, and
//! first-NaN precedence).

use super::{run_col_tiles, run_rows};
use crate::cpu::PAR_MIN;
#[cfg(target_arch = "x86_64")]
use crate::cpu::{has_avx2, simd_avx2};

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

#[cfg(any(target_arch = "x86_64", all(target_arch = "wasm32", target_feature = "simd128")))]
macro_rules! define_arg_simd {
    ($v:ident, lanes: $lanes:literal, k16: $k16:literal, [$(#[$meta:meta])*], row: $arg_row:ident, col: $arg_col:ident) => {
        $(#[$meta])*
        pub(super) unsafe fn $arg_row<const MAX: bool>(row: &[f32]) -> i64 {
            debug_assert!(row.len() >= 16 && row.len() <= i32::MAX as usize);
            let ((chunks, tail), (mut best_vals, mut best_idxs)) = (row.as_chunks::<16>(), ([0f32; 16], [0i32; 16]));
            // SAFETY: `chunks` is non-empty (`row.len() >= 16`) and each chunk is `[f32; 16]`.
            unsafe {
                let first = chunks[0].as_ptr();
                let mut b = std::array::from_fn::<_, $k16, _>(|k| $v!(ld first.add(k * $lanes)));
                let mut ix = $v!(init_ix);
                let step = $v!(isplat 16);
                let mut cur = std::array::from_fn::<_, $k16, _>(|k| $v!(iadd ix[k], step));
                for ch in &chunks[1..] {
                    for k in 0..$k16 {
                        let vv = $v!(ld ch.as_ptr().add(k * $lanes));
                        let t = $v!(arg_take MAX, vv, b[k]);
                        b[k] = $v!(select t, vv, b[k]);
                        ix[k] = $v!(sel_i t, cur[k], ix[k]);
                        cur[k] = $v!(iadd cur[k], step);
                    }
                }
                for k in 0..$k16 {
                    $v!(st best_vals.as_mut_ptr().add(k * $lanes), b[k]);
                    $v!(st_i best_idxs.as_mut_ptr().add(k * $lanes), ix[k]);
                }
            }
            crate::cpu::reduce::arg::merge_arg_lanes::<MAX>(&best_vals, &best_idxs, tail, chunks.len() * 16)
        }

        $(#[$meta])*
        pub(super) unsafe fn $arg_col<const MAX: bool>(src: &[f32], dst: &mut [i64], d: usize, inner: usize, c0: usize) {
            let tw = dst.len();
            debug_assert!(tw <= crate::cpu::reduce::arg::ARG_COL_TILE && d <= i32::MAX as usize);
            let (mut best_v, mut best_i) = ([0f32; crate::cpu::reduce::arg::ARG_COL_TILE], [0i32; crate::cpu::reduce::arg::ARG_COL_TILE]);
            best_v[..tw].copy_from_slice(&src[c0..c0 + tw]);
            let vn = tw / $lanes * $lanes;
            for r in 1..d {
                let (row, vr) = (&src[r * inner + c0..r * inner + c0 + tw], $v!(isplat r as i32));
                // SAFETY: `j + $lanes <= vn <= tw <= ARG_COL_TILE`.
                unsafe {
                    crate::cpu::simd_step_2x!(tw, $lanes, |j| {
                        let (bp, ip) = (best_v.as_mut_ptr().add(j), best_i.as_mut_ptr().add(j));
                        let (vv, b) = ($v!(ld row.as_ptr().add(j)), $v!(ld bp));
                        let t = $v!(arg_take MAX, vv, b);
                        $v!(st bp, $v!(select t, vv, b));
                        $v!(st_i ip, $v!(sel_i t, vr, $v!(ld_i ip)));
                    });
                }
                for jj in vn..tw {
                    if crate::cpu::reduce::arg::better::<MAX>(row[jj], best_v[jj]) {
                        (best_v[jj], best_i[jj]) = (row[jj], r as i32);
                    }
                }
            }
            // SAFETY: `j + $lanes <= vn <= tw == dst.len()`.
            unsafe {
                for j in (0..vn).step_by($lanes) {
                    $v!(st_i64 dst.as_mut_ptr().add(j), $v!(ld_i best_i.as_ptr().add(j)));
                }
            }
            for jj in vn..tw {
                dst[jj] = best_i[jj] as i64;
            }
        }
    };
}
#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
pub(super) use define_arg_simd;

#[cfg(target_arch = "x86_64")]
define_arg_simd!(simd_avx2, lanes: 8, k16: 2, [#[target_feature(enable = "avx2")]], row: arg_row_avx2, col: arg_col_tile_avx2);

#[inline]
fn arg_row<const MAX: bool>(row: &[f32]) -> i64 {
    #[cfg(target_arch = "x86_64")]
    if row.len() >= 16 && row.len() <= i32::MAX as usize && has_avx2() {
        // SAFETY: AVX2 detected and `16 <= row.len() <= i32::MAX`.
        return unsafe { arg_row_avx2::<MAX>(row) };
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    if row.len() >= 16 && row.len() <= i32::MAX as usize {
        // SAFETY: `16 <= row.len() <= i32::MAX`.
        return unsafe { super::wasm_simd::arg_row_wasm::<MAX>(row) };
    }
    let (mut bi, mut best) = (0usize, row[0]);
    for (r, &v) in row.iter().enumerate().skip(1) {
        if better::<MAX>(v, best) {
            (best, bi) = (v, r);
        }
    }
    bi as i64
}

fn arg_col_tile<const MAX: bool>(src: &[f32], dst: &mut [i64], d: usize, inner: usize, c0: usize) {
    #[cfg(target_arch = "x86_64")]
    if dst.len() >= 8 && d <= i32::MAX as usize && has_avx2() {
        // SAFETY: AVX2 detected, `dst.len() <= ARG_COL_TILE`, and `d <= i32::MAX`.
        return unsafe { arg_col_tile_avx2::<MAX>(src, dst, d, inner, c0) };
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    if dst.len() >= 4 && d <= i32::MAX as usize {
        // SAFETY: `dst.len() <= ARG_COL_TILE` and `d <= i32::MAX`.
        return unsafe { super::wasm_simd::arg_col_tile_wasm::<MAX>(src, dst, d, inner, c0) };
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
