//! Reductions and top-k over one dimension of a contiguous tensor viewed as `[outer, d, inner]`.

mod arg;
#[cfg(test)]
mod tests;
mod topk;
#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
mod wasm_simd;

pub(crate) use arg::reduce_arg;
pub(crate) use topk::topk;

use rayon::prelude::*;

use super::elementwise::SendPtr;
use super::{CHUNK, PAR_MIN, run_par};
#[cfg(target_arch = "x86_64")]
use super::{has_avx2, has_avx2_fma, simd_avx2};
use crate::backend::ReduceOp;

/// Column strip width for `inner > 1` variance reduction (1 KiB per stack accumulator, zero heap allocs).
const VAR_COL_TILE: usize = 256;

/// Rows longer than this are reduced as fixed blocks whose partial results are combined by [`tree_combine`].
pub(crate) const REDUCE_BLOCK: usize = 1 << 13;

#[inline(always)]
fn sum_term<const MODE: u8>(v: f32, mean: f32) -> f32 {
    match MODE {
        0 => v,
        1 => v * v,
        _ => (v - mean) * (v - mean),
    }
}

#[cfg(any(target_arch = "x86_64", all(target_arch = "wasm32", target_feature = "simd128")))]
#[inline]
pub(super) fn finish_sum16<const MODE: u8>(mut acc: [f32; 16], rest: &[f32], mean: f32) -> f32 {
    for (i, &v) in rest.iter().enumerate() {
        acc[i] += sum_term::<MODE>(v, mean);
    }
    acc.into_iter().sum()
}

/// 16-lane scalar block sum: `MODE = 0` (`sum(x)`), `1` (`sum(x^2)`), `2` (`sum((x - mean)^2)`).
#[inline]
fn sum_block_scalar<const MODE: u8>(x: &[f32], mean: f32) -> f32 {
    let mut acc = [0f32; 16];
    for c in x.chunks(16) {
        acc.iter_mut().zip(c).for_each(|(a, &v)| *a += sum_term::<MODE>(v, mean));
    }
    acc.into_iter().sum()
}

#[cfg(any(target_arch = "x86_64", all(target_arch = "wasm32", target_feature = "simd128")))]
macro_rules! define_reduce_simd {
    (
        $v:ident, lanes: $lanes:literal, k16: $k16:literal,
        [$(#[$meta:meta])*], [$(#[$meta_fma:meta])*],
        sum_blk: $sum_blk:ident, sum_sq: $sum_sq:ident, col_sum: $col_sum:ident,
        col_sq: $col_sq:ident, minmax: $minmax:ident, col_mm: $col_mm:ident
    ) => {
        $(#[$meta])*
        pub(super) unsafe fn $sum_blk(x: &[f32]) -> f32 {
            let ((chunks, rest), mut acc) = (x.as_chunks::<16>(), [0f32; 16]);
            // SAFETY: `chunks` yields `&[f32; 16]`, `acc` is `[f32; 16]`.
            unsafe {
                let mut a = [$v!(zero); $k16];
                for c in chunks {
                    for (k, ak) in a.iter_mut().enumerate() {
                        *ak = $v!(add *ak, $v!(ld c.as_ptr().add(k * $lanes)));
                    }
                }
                for (k, &ak) in a.iter().enumerate() {
                    $v!(st acc.as_mut_ptr().add(k * $lanes), ak);
                }
            }
            crate::cpu::reduce::finish_sum16::<0>(acc, rest, 0.0)
        }

        $(#[$meta_fma])*
        pub(super) unsafe fn $sum_sq<const SUB_MEAN: bool>(x: &[f32], mean: f32) -> f32 {
            let ((chunks, rest), mut acc) = (x.as_chunks::<16>(), [0f32; 16]);
            // SAFETY: `chunks` yields `&[f32; 16]`, `acc` is `[f32; 16]`.
            unsafe {
                let (vm, mut a) = ($v!(splat mean), [$v!(zero); $k16]);
                for c in chunks {
                    for (k, ak) in a.iter_mut().enumerate() {
                        let mut d = $v!(ld c.as_ptr().add(k * $lanes));
                        if SUB_MEAN { d = $v!(sub d, vm); }
                        *ak = $v!(fmadd d, d, *ak);
                    }
                }
                for (k, &ak) in a.iter().enumerate() {
                    $v!(st acc.as_mut_ptr().add(k * $lanes), ak);
                }
            }
            if SUB_MEAN { crate::cpu::reduce::finish_sum16::<2>(acc, rest, mean) } else { crate::cpu::reduce::finish_sum16::<1>(acc, rest, 0.0) }
        }

        $(#[$meta])*
        pub(super) unsafe fn $col_sum(dst: &mut [f32], row: &[f32]) -> usize {
            let n = dst.len();
            let (dp, rp) = (dst.as_mut_ptr(), row.as_ptr());
            // SAFETY: caller asserted `dst.len() == row.len()` and `j + $lanes <= n`.
            unsafe {
                crate::cpu::simd_step_2x!(n, $lanes, |j| {
                    $v!(st dp.add(j), $v!(add $v!(ld dp.add(j)), $v!(ld rp.add(j))));
                })
            }
        }

        $(#[$meta_fma])*
        pub(super) unsafe fn $col_sq(dst: &mut [f32], row: &[f32], mean: &[f32]) -> usize {
            let n = dst.len();
            let (dp, rp, mp) = (dst.as_mut_ptr(), row.as_ptr(), mean.as_ptr());
            // SAFETY: caller asserted equal slice lengths and `j + $lanes <= n`.
            unsafe {
                crate::cpu::simd_step_2x!(n, $lanes, |j| {
                    let df = $v!(sub $v!(ld rp.add(j)), $v!(ld mp.add(j)));
                    $v!(st dp.add(j), $v!(fmadd df, df, $v!(ld dp.add(j))));
                })
            }
        }

        $(#[$meta])*
        pub(super) unsafe fn $minmax<const MAX: bool>(x: &[f32]) -> f32 {
            let op = if MAX { crate::backend::ReduceOp::Max } else { crate::backend::ReduceOp::Min };
            let (id, (chunks, rest)) = (crate::cpu::reduce::identity(op), x.as_chunks::<16>());
            let mut acc = [id; 16];
            // SAFETY: `chunks` yields `&[f32; 16]`, `acc` is `[f32; 16]`.
            let found_nan = unsafe {
                let (mut a, mut any_nan) = ([$v!(splat id); $k16], $v!(zero_mask));
                for c in chunks {
                    for (k, ak) in a.iter_mut().enumerate() {
                        let vv = $v!(ld c.as_ptr().add(k * $lanes));
                        any_nan = $v!(or_nan any_nan, vv);
                        *ak = if MAX { $v!(max_acc *ak, vv) } else { $v!(min_acc *ak, vv) };
                    }
                }
                if $v!(any_mask any_nan) {
                    true
                } else {
                    for (k, &ak) in a.iter().enumerate() {
                        $v!(st acc.as_mut_ptr().add(k * $lanes), ak);
                    }
                    false
                }
            };
            if found_nan { crate::cpu::reduce::minmax_slice_scalar(op, x) } else { crate::cpu::reduce::finish_minmax16(op, acc, rest) }
        }

        $(#[$meta])*
        pub(super) unsafe fn $col_mm<const MAX: bool>(dst: &mut [f32], row: &[f32]) -> usize {
            let ((dc, _), (rc, _)) = (dst.as_chunks_mut::<$lanes>(), row.as_chunks::<$lanes>());
            for (d, r) in dc.iter_mut().zip(rc) {
                // SAFETY: `d` and `r` hold `$lanes` floats.
                unsafe {
                    let (a, vv) = ($v!(ld d.as_ptr()), $v!(ld r.as_ptr()));
                    let m = if MAX { $v!(max_acc a, vv) } else { $v!(min_acc a, vv) };
                    $v!(st d.as_mut_ptr(), $v!(select_nan vv, m));
                }
            }
            dc.len() * $lanes
        }
    };
}
#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
pub(super) use define_reduce_simd;

#[cfg(target_arch = "x86_64")]
define_reduce_simd!(
    simd_avx2, lanes: 8, k16: 2,
    [#[target_feature(enable = "avx2")]], [#[target_feature(enable = "avx2,fma")]],
    sum_blk: sum_slice_avx2, sum_sq: sum_sq_avx2_fma, col_sum: col_sum_avx2,
    col_sq: col_sq_diff_avx2_fma, minmax: minmax_slice_avx2, col_mm: col_minmax_avx2
);

#[inline]
fn sum_block<const MODE: u8>(x: &[f32], mean: f32) -> f32 {
    #[cfg(target_arch = "x86_64")]
    if x.len() >= 16 {
        if MODE == 0 && has_avx2() {
            // SAFETY: AVX2 was detected above.
            return unsafe { sum_slice_avx2(x) };
        }
        if MODE != 0 && has_avx2_fma() {
            // SAFETY: AVX2 and FMA were detected above.
            return unsafe {
                if MODE == 1 { sum_sq_avx2_fma::<false>(x, 0.0) } else { sum_sq_avx2_fma::<true>(x, mean) }
            };
        }
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    if x.len() >= 16 {
        // SAFETY: `x.len() >= 16`.
        return unsafe {
            match MODE {
                0 => wasm_simd::sum_slice_wasm(x),
                1 => wasm_simd::sum_sq_wasm::<false>(x, 0.0),
                _ => wasm_simd::sum_sq_wasm::<true>(x, mean),
            }
        };
    }
    sum_block_scalar::<MODE>(x, mean)
}

/// Sum with 16 independent accumulators: AVX2 on x86-64, bitwise identical to the scalar fallback.
#[inline]
pub(crate) fn sum_slice(x: &[f32]) -> f32 {
    sum_block::<0>(x, 0.0)
}

/// Sum of squares over one block (`<= REDUCE_BLOCK`), AVX2+FMA accelerated.
#[inline]
pub(crate) fn sum_sq_slice(x: &[f32]) -> f32 {
    sum_block::<1>(x, 0.0)
}

/// Sum of squared deviations `sum((x[i] - mean)^2)` over one block, AVX2+FMA accelerated.
#[inline]
pub(crate) fn sum_sq_diff_slice(x: &[f32], mean: f32) -> f32 {
    sum_block::<2>(x, mean)
}

/// Elementwise `dst[i] += src[i]`, AVX2-accelerated and bitwise identical to the scalar loop.
#[inline]
pub(crate) fn col_sum_slice(dst: &mut [f32], src: &[f32]) {
    assert_eq!(dst.len(), src.len());
    // SAFETY: AVX2 detected when selected and lengths asserted above.
    let done = super::simd_done!(
        x86: dst.len() >= 8 && has_avx2() => unsafe { col_sum_avx2(dst, src) },
        wasm: dst.len() >= 4 => unsafe { wasm_simd::col_sum_wasm(dst, src) },
    );
    dst[done..].iter_mut().zip(&src[done..]).for_each(|(acc, &v)| *acc += v);
}

#[inline]
fn col_sq_diff_slice(dst: &mut [f32], row: &[f32], mean: &[f32]) {
    assert!(dst.len() == row.len() && dst.len() == mean.len());
    // SAFETY: AVX2+FMA detected when selected and lengths asserted above.
    let done = super::simd_done!(
        x86: dst.len() >= 8 && has_avx2_fma() => unsafe { col_sq_diff_avx2_fma(dst, row, mean) },
        wasm: dst.len() >= 4 => unsafe { wasm_simd::col_sq_diff_wasm(dst, row, mean) },
    );
    for ((acc, &v), &m) in dst[done..].iter_mut().zip(&row[done..]).zip(&mean[done..]) {
        let df = v - m;
        *acc += df * df;
    }
}

/// `(outer, d, inner)` of a shape around `dim`.
pub(crate) fn split3(dims: &[usize], dim: usize) -> (usize, usize, usize) {
    (dims[..dim].iter().product(), dims[dim], dims[dim + 1..].iter().product())
}

/// Combine `v` pairwise in a fixed order: `((v0 ∘ v1) ∘ (v2 ∘ v3)) ∘ ...`, compacting in place.
pub(crate) fn tree_combine<T: Default>(mut v: Vec<T>, comb: impl Fn(T, T) -> T) -> Option<T> {
    let mut n = v.len();
    if n == 0 {
        return None;
    }
    while n > 1 {
        let (mut dst, mut i) = (0, 0);
        while i + 1 < n {
            let a = std::mem::take(&mut v[i]);
            let b = std::mem::take(&mut v[i + 1]);
            v[dst] = comb(a, b);
            dst += 1;
            i += 2;
        }
        if i < n {
            v[dst] = std::mem::take(&mut v[i]);
            dst += 1;
        }
        n = dst;
    }
    Some(std::mem::take(&mut v[0]))
}

pub(super) fn combine(op: ReduceOp, a: f32, b: f32) -> f32 {
    match op {
        ReduceOp::Sum => a + b,
        ReduceOp::Max => {
            if b > a || b.is_nan() {
                b
            } else {
                a
            }
        }
        _ => {
            if b < a || b.is_nan() {
                b
            } else {
                a
            }
        }
    }
}

pub(super) fn identity(op: ReduceOp) -> f32 {
    match op {
        ReduceOp::Sum => 0.0,
        ReduceOp::Max => f32::NEG_INFINITY,
        ReduceOp::Min => f32::INFINITY,
        _ => unreachable!("arg reductions use reduce_arg"),
    }
}

#[inline]
pub(super) fn finish_minmax16(op: ReduceOp, acc: [f32; 16], rest: &[f32]) -> f32 {
    let res = acc.into_iter().fold(identity(op), |r, a| combine(op, r, a));
    rest.iter().copied().fold(res, |r, v| combine(op, r, v))
}

/// 16-lane scalar twin of [`minmax_slice_avx2`]: exact IEEE-754 NaN propagation and signed-zero order.
#[inline]
pub(super) fn minmax_slice_scalar(op: ReduceOp, x: &[f32]) -> f32 {
    let (mut acc, (chunks, rest)) = ([identity(op); 16], x.as_chunks::<16>());
    for c in chunks {
        for i in 0..16 {
            acc[i] = combine(op, acc[i], c[i]);
        }
    }
    finish_minmax16(op, acc, rest)
}

#[cfg(any(target_arch = "x86_64", all(target_arch = "wasm32", target_feature = "simd128")))]
macro_rules! dispatch_minmax {
    ($op:expr, $($f:ident)::+, $($a:expr),+) => {
        if $op == ReduceOp::Max { $($f)::+::<true>($($a),+) } else { $($f)::+::<false>($($a),+) }
    };
}

fn col_minmax_slice(op: ReduceOp, dst: &mut [f32], row: &[f32]) {
    assert_eq!(dst.len(), row.len());
    // SAFETY: AVX2 detected when selected and lengths asserted above.
    let done = super::simd_done!(
        x86: dst.len() >= 8 && has_avx2() => unsafe { dispatch_minmax!(op, col_minmax_avx2, dst, row) },
        wasm: dst.len() >= 4 => unsafe { dispatch_minmax!(op, wasm_simd::col_minmax_wasm, dst, row) },
    );
    dst[done..].iter_mut().zip(&row[done..]).for_each(|(acc, &v)| *acc = combine(op, *acc, v));
}

/// One block (at most [`REDUCE_BLOCK`] long) reduced serially.
fn reduce_block(op: ReduceOp, x: &[f32]) -> f32 {
    if op == ReduceOp::Sum {
        return sum_slice(x);
    }
    #[cfg(target_arch = "x86_64")]
    if x.len() >= 16 && has_avx2() {
        // SAFETY: AVX2 was detected above.
        return unsafe { dispatch_minmax!(op, minmax_slice_avx2, x) };
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    if x.len() >= 16 {
        // SAFETY: `x.len() >= 16`.
        return unsafe { dispatch_minmax!(op, wasm_simd::minmax_slice_wasm, x) };
    }
    minmax_slice_scalar(op, x)
}

/// Deterministic blocked row reduction using [`REDUCE_BLOCK`] chunks and [`tree_combine`].
#[inline]
pub(crate) fn blocked_reduce(
    x: &[f32],
    id: f32,
    block: impl Fn(&[f32]) -> f32 + Sync,
    comb: impl Fn(f32, f32) -> f32,
) -> f32 {
    if x.len() <= REDUCE_BLOCK {
        return block(x);
    }
    let parts: Vec<f32> = if x.len() >= PAR_MIN {
        x.par_chunks(REDUCE_BLOCK).map(&block).collect()
    } else {
        x.chunks(REDUCE_BLOCK).map(&block).collect()
    };
    tree_combine(parts, comb).unwrap_or(id)
}

fn reduce_row(op: ReduceOp, x: &[f32]) -> f32 {
    blocked_reduce(x, identity(op), |c| reduce_block(op, c), |a, b| combine(op, a, b))
}

/// Deterministic sum of a row using fixed [`REDUCE_BLOCK`] chunks and [`tree_combine`].
pub(crate) fn sum_row(x: &[f32]) -> f32 {
    reduce_row(ReduceOp::Sum, x)
}

/// Deterministic sum of squares of a row using fixed [`REDUCE_BLOCK`] chunks and [`tree_combine`].
pub(crate) fn sum_sq_row(x: &[f32]) -> f32 {
    blocked_reduce(x, 0.0, sum_sq_slice, |a, b| a + b)
}

/// Deterministic sum of squared deviations `sum((x[i] - mean)^2)` of a row using fixed [`REDUCE_BLOCK`] chunks.
pub(crate) fn sum_sq_diff_row(x: &[f32], mean: f32) -> f32 {
    blocked_reduce(x, 0.0, |c| sum_sq_diff_slice(c, mean), |a, b| a + b)
}

pub(super) fn run_rows<T: Send>(out: &mut [T], d: usize, par: bool, f: impl Fn(usize, &mut T) + Sync) {
    if par && out.len() > 1 {
        out.par_iter_mut().enumerate().with_min_len((CHUNK / d.max(1)).max(1)).for_each(|(o, s)| f(o, s));
    } else {
        out.iter_mut().enumerate().for_each(|(o, s)| f(o, s));
    }
}

pub(super) fn run_col_tiles<T: Copy + Send>(
    out: &mut [T],
    (outer, inner): (usize, usize),
    tile: usize,
    par: bool,
    f: impl Fn(usize, usize, &mut [T]) + Sync,
) {
    let tiles_per = inner.div_ceil(tile);
    let optr = SendPtr(out.as_mut_ptr());
    run_par(outer * tiles_per, par, |t| {
        let (o, c0) = (t / tiles_per, (t % tiles_per) * tile);
        // SAFETY: each `(o, c0..c0 + len)` owns a disjoint slice of `out[0..outer * inner]`.
        let dst =
            unsafe { std::slice::from_raw_parts_mut(optr.ptr().add(o * inner + c0), (inner - c0).min(tile)) };
        f(o, c0, dst);
    });
}

/// Reduce the middle dimension of `[outer, d, inner]`.
pub(crate) fn reduce_f32(op: ReduceOp, x: &[f32], (outer, d, inner): (usize, usize, usize)) -> Vec<f32> {
    let mut out = super::alloc_uninit(outer * inner);
    if outer * inner == 0 {
        return out;
    }
    let par = outer * d * inner >= PAR_MIN;
    if inner == 1 {
        run_rows(&mut out, d, par, |o, dst| *dst = reduce_row(op, &x[o * d..(o + 1) * d]));
        return out;
    }
    let cols = if par { (CHUNK / d.max(1)).clamp(64.min(inner), inner) } else { inner };
    run_col_tiles(&mut out, (outer, inner), cols, par, |o, c0, dst| {
        let src = &x[o * d * inner..(o + 1) * d * inner];
        dst.fill(identity(op));
        for r in 0..d {
            let row = &src[r * inner + c0..r * inner + c0 + dst.len()];
            if op == ReduceOp::Sum { col_sum_slice(dst, row) } else { col_minmax_slice(op, dst, row) }
        }
    });
    out
}

/// Two-pass variance over the middle dimension of `[outer, d, inner]` (biased or Bessel-corrected).
pub(crate) fn reduce_var_f32(
    x: &[f32],
    (outer, d, inner): (usize, usize, usize),
    unbiased: bool,
) -> Vec<f32> {
    let mut out = super::alloc_uninit(outer * inner);
    if outer * inner == 0 {
        return out;
    }
    let denom = if unbiased { d.saturating_sub(1) } else { d };
    if denom == 0 {
        out.fill(f32::NAN);
        return out;
    }
    let (inv_d, inv_denom, par) = (1.0 / d as f32, 1.0 / denom as f32, outer * d * inner >= PAR_MIN);
    if inner == 1 {
        run_rows(&mut out, d, par, |o, dst| {
            let row = &x[o * d..(o + 1) * d];
            *dst = sum_sq_diff_row(row, sum_row(row) * inv_d) * inv_denom;
        });
        return out;
    }
    run_col_tiles(&mut out, (outer, inner), VAR_COL_TILE, par, |o, c0, dst| {
        let (len, src) = (dst.len(), &x[o * d * inner..(o + 1) * d * inner]);
        let (mut mean, mut sq) = ([0.0f32; VAR_COL_TILE], [0.0f32; VAR_COL_TILE]);
        let (m, s) = (&mut mean[..len], &mut sq[..len]);
        for r in 0..d {
            col_sum_slice(m, &src[r * inner + c0..r * inner + c0 + len]);
        }
        m.iter_mut().for_each(|v| *v *= inv_d);
        for r in 0..d {
            col_sq_diff_slice(s, &src[r * inner + c0..r * inner + c0 + len], m);
        }
        dst.iter_mut().zip(s.iter()).for_each(|(y, &v)| *y = v * inv_denom);
    });
    out
}
