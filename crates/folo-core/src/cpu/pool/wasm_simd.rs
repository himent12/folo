//! WebAssembly SIMD128 (`v128`, 4-lane `f32x4`) pooling and 2x2 nearest-upsampling primitives, bitwise
//! identical to their scalar and AVX2 counterparts (including row-major first-maximum / first-NaN tie rules
//! and `-0.0` vs `+0.0` sign bits).

#![cfg(all(target_arch = "wasm32", target_feature = "simd128"))]

use std::arch::wasm32::*;

use super::max_avx2::IdxDst;

#[inline(always)]
fn max_step4(b: v128, a: v128) -> v128 {
    v128_bitselect(a, b, v128_and(v128_not(f32x4_le(a, b)), f32x4_eq(b, b)))
}

#[inline(always)]
fn beats_indexed4(b: v128, bi: v128, a: v128, ai: v128, neg1: v128, zero: v128) -> (v128, v128) {
    let val_beats = v128_and(v128_not(f32x4_le(a, b)), f32x4_eq(b, b));
    let take_a = v128_and(i32x4_gt(ai, neg1), v128_or(i32x4_gt(zero, bi), val_beats));
    (v128_bitselect(a, b, take_a), v128_bitselect(ai, bi, take_a))
}

pub(super) fn row_ew_wasm<const OP: u8>(dst: &mut [f32], src: &[f32], k: f32) -> usize {
    if OP <= 1 {
        assert_eq!(dst.len(), src.len());
    }
    let (kv, (dc, _)) = (f32x4_splat(k), dst.as_chunks_mut::<4>());
    for (idx, d) in dc.iter_mut().enumerate() {
        // SAFETY: `d` is 4 floats; when `OP <= 1`, `src.len() == dst.len()`.
        unsafe {
            let dv = v128_load(d.as_ptr() as *const v128);
            let out = match OP {
                0 => f32x4_add(dv, v128_load(src.as_ptr().add(idx * 4) as *const v128)),
                1 => f32x4_add(dv, f32x4_mul(v128_load(src.as_ptr().add(idx * 4) as *const v128), kv)),
                2 => f32x4_mul(dv, kv),
                _ => f32x4_add(dv, kv),
            };
            v128_store(d.as_mut_ptr() as *mut v128, out);
        }
    }
    dc.len() * 4
}

#[inline]
fn pairs_wasm<const MAX: bool>(src: &[f32], dst: &mut [f32]) -> usize {
    let n = dst.len();
    let ((dc, _), (sc, _)) = (dst.as_chunks_mut::<4>(), src[..2 * n].as_chunks::<8>());
    for (d, s) in dc.iter_mut().zip(sc) {
        // SAFETY: `s` is 8 floats and `d` is 4 floats.
        unsafe {
            let (v0, v1) =
                (v128_load(s.as_ptr() as *const v128), v128_load(s.as_ptr().add(4) as *const v128));
            let (even, odd) = (u32x4_shuffle::<0, 2, 4, 6>(v0, v1), u32x4_shuffle::<1, 3, 5, 7>(v0, v1));
            v128_store(
                d.as_mut_ptr() as *mut v128,
                if MAX { max_step4(even, odd) } else { f32x4_add(even, odd) },
            );
        }
    }
    dc.len() * 4
}

pub(super) fn sum_pairs_wasm(src: &[f32], dst: &mut [f32]) -> usize {
    pairs_wasm::<false>(src, dst)
}

pub(super) fn max_pairs_wasm(row: &[f32], dst: &mut [f32]) -> usize {
    pairs_wasm::<true>(row, dst)
}

pub(super) fn max_strided_wasm<const UNIT_STRIDE: bool>(
    src: &[f32],
    k: usize,
    stride: usize,
    dst: &mut [f32],
) -> usize {
    let (ow, stride, mut ox) = (dst.len(), if UNIT_STRIDE { 1 } else { stride }, 0);
    let need = k.checked_sub(1).and_then(|km1| km1.checked_mul(stride)).and_then(|s| s.checked_add(ow));
    assert!(need.is_some_and(|n| src.len() >= n));
    // SAFETY: `src.len() >= (k - 1) * stride + ow` asserted above and `ox + 4 <= ow`.
    unsafe {
        while ox + 4 <= ow {
            let base = src.as_ptr().add(ox);
            let mut m = v128_load(base as *const v128);
            for t in 1..k {
                m = max_step4(
                    m,
                    v128_load(base.add(if UNIT_STRIDE { t } else { t * stride }) as *const v128),
                );
            }
            v128_store(dst.as_mut_ptr().add(ox) as *mut v128, m);
            ox += 4;
        }
    }
    ox
}

pub(super) fn max_strided_idx_wasm<const UNIT_STRIDE: bool>(
    vals: &[f32],
    idxs: &[i32],
    k: usize,
    stride: usize,
    row_base: i32,
    dst: &mut IdxDst<'_>,
) -> usize {
    let (ow, stride, mut ox) = (dst.v.len(), if UNIT_STRIDE { 1 } else { stride }, 0);
    let dst_ok = if UNIT_STRIDE { dst.i32.len() == ow } else { dst.i64.len() == ow };
    let need = k.checked_sub(1).and_then(|km1| km1.checked_mul(stride)).and_then(|s| s.checked_add(ow));
    assert!(dst_ok && need.is_some_and(|n| vals.len() >= n && idxs.len() >= n));
    let (neg1, zero, vbase) = (i32x4_splat(-1), i32x4_splat(0), i32x4_splat(row_base));
    // SAFETY: slice bounds asserted above and `ox + 4 <= ow`.
    unsafe {
        while ox + 4 <= ow {
            let (vp, ip) = (vals.as_ptr().add(ox), idxs.as_ptr().add(ox));
            let (mut m, mut mi) = (v128_load(vp as *const v128), v128_load(ip as *const v128));
            for t in 1..k {
                let off = if UNIT_STRIDE { t } else { t * stride };
                (m, mi) = beats_indexed4(
                    m,
                    mi,
                    v128_load(vp.add(off) as *const v128),
                    v128_load(ip.add(off) as *const v128),
                    neg1,
                    zero,
                );
            }
            v128_store(dst.v.as_mut_ptr().add(ox) as *mut v128, m);
            if UNIT_STRIDE {
                let flat = v128_bitselect(i32x4_add(mi, vbase), neg1, i32x4_gt(mi, neg1));
                v128_store(dst.i32.as_mut_ptr().add(ox) as *mut v128, flat);
            } else {
                let clamped = i32x4_max(mi, zero);
                v128_store(dst.i64.as_mut_ptr().add(ox) as *mut v128, i64x2_extend_low_i32x4(clamped));
                v128_store(dst.i64.as_mut_ptr().add(ox + 2) as *mut v128, i64x2_extend_high_i32x4(clamped));
            }
            ox += 4;
        }
    }
    ox
}

pub(super) fn max_pairs_idx_wasm(
    row: &[f32],
    row_idx: &[i32],
    row_base: i32,
    dst_v: &mut [f32],
    dst_i: &mut [i32],
) -> usize {
    let (ow, mut ox) = (dst_v.len(), 0);
    assert!(dst_i.len() == ow && ow.checked_mul(2).is_some_and(|n| row.len() >= n && row_idx.len() >= n));
    let (neg1, zero, vbase) = (i32x4_splat(-1), i32x4_splat(0), i32x4_splat(row_base));
    // SAFETY: `ox + 4 <= ow` implies `2 * ox + 8 <= 2 * ow <= row.len(), row_idx.len()`.
    unsafe {
        while ox + 4 <= ow {
            let (vp, ip) = (row.as_ptr().add(2 * ox), row_idx.as_ptr().add(2 * ox));
            let (v0, v1) = (v128_load(vp as *const v128), v128_load(vp.add(4) as *const v128));
            let (i0, i1) = (v128_load(ip as *const v128), v128_load(ip.add(4) as *const v128));
            let (m, mi) = beats_indexed4(
                u32x4_shuffle::<0, 2, 4, 6>(v0, v1),
                u32x4_shuffle::<0, 2, 4, 6>(i0, i1),
                u32x4_shuffle::<1, 3, 5, 7>(v0, v1),
                u32x4_shuffle::<1, 3, 5, 7>(i0, i1),
                neg1,
                zero,
            );
            v128_store(dst_v.as_mut_ptr().add(ox) as *mut v128, m);
            v128_store(
                dst_i.as_mut_ptr().add(ox) as *mut v128,
                v128_bitselect(i32x4_add(mi, vbase), neg1, i32x4_gt(mi, neg1)),
            );
            ox += 4;
        }
    }
    ox
}

pub(super) fn dup_row2_wasm<const TWO_ROWS: bool>(src: &[f32], d0: &mut [f32], d1: &mut [f32]) -> usize {
    assert!(src.len().checked_mul(2).is_some_and(|n| d0.len() == n && (!TWO_ROWS || d1.len() == n)));
    let (sc, _) = src.as_chunks::<4>();
    for (idx, s) in sc.iter().enumerate() {
        // SAFETY: `s` is 4 floats and `d0` (and `d1` when `TWO_ROWS`) hold `2 * src.len()` floats.
        unsafe {
            let v = v128_load(s.as_ptr() as *const v128);
            let (o0, o1) = (u32x4_shuffle::<0, 0, 1, 1>(v, v), u32x4_shuffle::<2, 2, 3, 3>(v, v));
            let p0 = d0.as_mut_ptr().add(idx * 8);
            v128_store(p0 as *mut v128, o0);
            v128_store(p0.add(4) as *mut v128, o1);
            if TWO_ROWS {
                let p1 = d1.as_mut_ptr().add(idx * 8);
                v128_store(p1 as *mut v128, o0);
                v128_store(p1.add(4) as *mut v128, o1);
            }
        }
    }
    sc.len() * 4
}

pub(super) fn upsample2x2_bwd_row_wasm(r0: &[f32], r1: &[f32], dst: &mut [f32]) -> usize {
    assert!(dst.len().checked_mul(2).is_some_and(|n| r0.len() >= n && r1.len() >= n));
    let ((dc, _), (r0c, _), (r1c, _)) = (dst.as_chunks_mut::<4>(), r0.as_chunks::<8>(), r1.as_chunks::<8>());
    for ((d, p0), p1) in dc.iter_mut().zip(r0c).zip(r1c) {
        // SAFETY: `p0` and `p1` are 8 floats and `d` is 4 floats.
        unsafe {
            let pair = |p: *const f32| {
                let (a, b) = (v128_load(p as *const v128), v128_load(p.add(4) as *const v128));
                f32x4_add(u32x4_shuffle::<0, 2, 4, 6>(a, b), u32x4_shuffle::<1, 3, 5, 7>(a, b))
            };
            v128_store(d.as_mut_ptr() as *mut v128, f32x4_add(pair(p0.as_ptr()), pair(p1.as_ptr())));
        }
    }
    dc.len() * 4
}
