//! WebAssembly SIMD128 (`v128`, 4-lane `f32x4`) reductions and `ArgMax`/`ArgMin` kernels, bitwise identical
//! to their scalar twins in `reduce/mod.rs` and `reduce/arg.rs` on all non-NaN inputs (including `±0.0`,
//! subnormals, and `±∞`) while preserving NaN propagation semantics (WebAssembly arithmetic leaves payload
//! selection on `NaN ∘ NaN` implementation-defined).

#![cfg(all(target_arch = "wasm32", target_feature = "simd128"))]

use std::arch::wasm32::*;

use super::arg::{ARG_COL_TILE, better, merge_arg_lanes};
use super::{finish_minmax16, finish_sum16, identity, minmax_slice_scalar};
use crate::backend::ReduceOp;

/// 8-wide + 4-wide Wasm SIMD128 column update loop over `0..n`, returning processed count `v4`.
macro_rules! wasm_col8_4 {
    ($n:expr, |$j:ident| $body:block) => {{
        let (v8, v4, mut $j) = ($n / 8 * 8, $n / 4 * 4, 0usize);
        while $j < v8 {
            $body
            {
                let $j = $j + 4;
                $body
            }
            $j += 8;
        }
        if $j < v4 {
            $body
        }
        v4
    }};
}

/// 16-lane Wasm SIMD128 block sum: `MODE = 0` (`sum(x)`), `1` (`sum(x^2)`), `2` (`sum((x - mean)^2)`).
pub(super) fn sum_block_wasm<const MODE: u8>(x: &[f32], mean: f32) -> f32 {
    let ((chunks, rest), mut acc) = (x.as_chunks::<16>(), [0f32; 16]);
    let (vm, mut a) = (f32x4_splat(mean), [f32x4_splat(0.0); 4]);
    // SAFETY: each chunk is `[f32; 16]` and `acc` is `[f32; 16]`.
    unsafe {
        for c in chunks {
            for (k, ak) in a.iter_mut().enumerate() {
                let v = v128_load(c.as_ptr().add(k * 4) as *const v128);
                let t = match MODE {
                    0 => v,
                    1 => f32x4_mul(v, v),
                    _ => {
                        let d = f32x4_sub(v, vm);
                        f32x4_mul(d, d)
                    }
                };
                *ak = f32x4_add(*ak, t);
            }
        }
        for (k, &ak) in a.iter().enumerate() {
            v128_store(acc.as_mut_ptr().add(k * 4) as *mut v128, ak);
        }
    }
    finish_sum16::<MODE>(acc, rest, mean)
}

/// Wasm SIMD128 column-wise sum `dst[i] += row[i]`, returning count processed.
pub(super) fn col_sum_wasm(dst: &mut [f32], row: &[f32]) -> usize {
    assert_eq!(dst.len(), row.len());
    let (dp, rp) = (dst.as_mut_ptr(), row.as_ptr());
    // SAFETY: `dst.len() == row.len()` asserted above and `j + 4 <= dst.len()`.
    unsafe {
        wasm_col8_4!(dst.len(), |j| {
            let p = dp.add(j) as *mut v128;
            v128_store(p, f32x4_add(v128_load(p as *const v128), v128_load(rp.add(j) as *const v128)));
        })
    }
}

/// Wasm SIMD128 column-wise squared deviation update `dst[i] += (row[i] - mean[i])^2`, returning count processed.
pub(super) fn col_sq_diff_wasm(dst: &mut [f32], row: &[f32], mean: &[f32]) -> usize {
    assert!(dst.len() == row.len() && dst.len() == mean.len());
    let (dp, rp, mp) = (dst.as_mut_ptr(), row.as_ptr(), mean.as_ptr());
    // SAFETY: equal slice lengths asserted above and `j + 4 <= dst.len()`.
    unsafe {
        wasm_col8_4!(dst.len(), |j| {
            let df = f32x4_sub(v128_load(rp.add(j) as *const v128), v128_load(mp.add(j) as *const v128));
            let p = dp.add(j) as *mut v128;
            v128_store(p, f32x4_add(v128_load(p as *const v128), f32x4_mul(df, df)));
        })
    }
}

/// 16-lane Wasm SIMD128 Max/Min over a contiguous slice, bitwise identical to `minmax_slice_scalar`.
pub(super) fn minmax_slice_wasm<const MAX: bool>(x: &[f32]) -> f32 {
    let op = if MAX { ReduceOp::Max } else { ReduceOp::Min };
    let (id, (chunks, rest)) = (identity(op), x.as_chunks::<16>());
    let (mut acc, mut a, mut any_nan) = ([id; 16], [f32x4_splat(id); 4], i32x4_splat(0));
    // SAFETY: each chunk is `[f32; 16]` and `acc` is `[f32; 16]`.
    unsafe {
        for c in chunks {
            for (k, ak) in a.iter_mut().enumerate() {
                let v = v128_load(c.as_ptr().add(k * 4) as *const v128);
                any_nan = v128_or(any_nan, f32x4_ne(v, v));
                *ak = if MAX { f32x4_pmax(*ak, v) } else { f32x4_pmin(*ak, v) };
            }
        }
        if v128_any_true(any_nan) {
            return minmax_slice_scalar(op, x);
        }
        for (k, &ak) in a.iter().enumerate() {
            v128_store(acc.as_mut_ptr().add(k * 4) as *mut v128, ak);
        }
    }
    finish_minmax16(op, acc, rest)
}

/// Branchless Wasm SIMD128 column-wise Max/Min update `dst[i] = combine(op, dst[i], row[i])`.
pub(super) fn col_minmax_wasm<const MAX: bool>(dst: &mut [f32], row: &[f32]) -> usize {
    assert_eq!(dst.len(), row.len());
    let ((dc, _), (rc, _)) = (dst.as_chunks_mut::<4>(), row.as_chunks::<4>());
    for (d, r) in dc.iter_mut().zip(rc) {
        // SAFETY: `d` and `r` are `[f32; 4]`.
        unsafe {
            let (a, v) = (v128_load(d.as_ptr() as *const v128), v128_load(r.as_ptr() as *const v128));
            let m = if MAX { f32x4_pmax(a, v) } else { f32x4_pmin(a, v) };
            v128_store(d.as_mut_ptr() as *mut v128, v128_bitselect(v, m, f32x4_ne(v, v)));
        }
    }
    dc.len() * 4
}

#[inline(always)]
fn arg_take4<const MAX: bool>(v: v128, b: v128) -> v128 {
    let cmp = if MAX { f32x4_gt(v, b) } else { f32x4_lt(v, b) };
    v128_and(f32x4_eq(b, b), v128_or(cmp, f32x4_ne(v, v)))
}

/// 16-lane Wasm SIMD128 row `ArgMax` / `ArgMin` (`inner == 1`), bitwise identical to scalar.
pub(super) fn arg_row_wasm<const MAX: bool>(row: &[f32]) -> i64 {
    assert!(row.len() >= 16 && row.len() <= i32::MAX as usize);
    let ((chunks, tail), (mut best_vals, mut best_idxs)) = (row.as_chunks::<16>(), ([0f32; 16], [0i32; 16]));
    // SAFETY: `chunks` is non-empty (`row.len() >= 16`) and each chunk is `[f32; 16]`.
    unsafe {
        let first = chunks[0].as_ptr();
        let mut b: [v128; 4] = std::array::from_fn(|k| v128_load(first.add(k * 4) as *const v128));
        let mut ix = [i32x4(0, 1, 2, 3), i32x4(4, 5, 6, 7), i32x4(8, 9, 10, 11), i32x4(12, 13, 14, 15)];
        let step = i32x4_splat(16);
        let mut cur: [v128; 4] = std::array::from_fn(|k| i32x4_add(ix[k], step));
        for ch in &chunks[1..] {
            for k in 0..4 {
                let v = v128_load(ch.as_ptr().add(k * 4) as *const v128);
                let t = arg_take4::<MAX>(v, b[k]);
                b[k] = v128_bitselect(v, b[k], t);
                ix[k] = v128_bitselect(cur[k], ix[k], t);
                cur[k] = i32x4_add(cur[k], step);
            }
        }
        for k in 0..4 {
            v128_store(best_vals.as_mut_ptr().add(k * 4) as *mut v128, b[k]);
            v128_store(best_idxs.as_mut_ptr().add(k * 4) as *mut v128, ix[k]);
        }
    }
    merge_arg_lanes::<MAX>(&best_vals, &best_idxs, tail, chunks.len() * 16)
}

/// 8-wide Wasm SIMD128 column-tiled `ArgMax` / `ArgMin` for `tw <= ARG_COL_TILE` columns.
pub(super) fn arg_col_tile_wasm<const MAX: bool>(
    src: &[f32],
    dst: &mut [i64],
    d: usize,
    inner: usize,
    c0: usize,
) {
    let tw = dst.len();
    assert!(tw <= ARG_COL_TILE && d <= i32::MAX as usize);
    let (mut best_v, mut best_i) = ([0f32; ARG_COL_TILE], [0i32; ARG_COL_TILE]);
    best_v[..tw].copy_from_slice(&src[c0..c0 + tw]);
    let v4 = tw / 4 * 4;
    for r in 1..d {
        let (row, vr) = (&src[r * inner + c0..r * inner + c0 + tw], i32x4_splat(r as i32));
        // SAFETY: `j + 4 <= v4 <= tw <= ARG_COL_TILE`.
        unsafe {
            wasm_col8_4!(tw, |j| {
                let (bp, ip) =
                    (best_v.as_mut_ptr().add(j) as *mut v128, best_i.as_mut_ptr().add(j) as *mut v128);
                let (v, b) = (v128_load(row.as_ptr().add(j) as *const v128), v128_load(bp as *const v128));
                let t = arg_take4::<MAX>(v, b);
                v128_store(bp, v128_bitselect(v, b, t));
                v128_store(ip, v128_bitselect(vr, v128_load(ip as *const v128), t));
            });
        }
        for jj in v4..tw {
            if better::<MAX>(row[jj], best_v[jj]) {
                (best_v[jj], best_i[jj]) = (row[jj], r as i32);
            }
        }
    }
    // SAFETY: `j + 4 <= v4 <= tw == dst.len()`.
    unsafe {
        for j in (0..v4).step_by(4) {
            let idx4 = v128_load(best_i.as_ptr().add(j) as *const v128);
            v128_store(dst.as_mut_ptr().add(j) as *mut v128, i64x2_extend_low_i32x4(idx4));
            v128_store(dst.as_mut_ptr().add(j + 2) as *mut v128, i64x2_extend_high_i32x4(idx4));
        }
    }
    for jj in v4..tw {
        dst[jj] = best_i[jj] as i64;
    }
}
