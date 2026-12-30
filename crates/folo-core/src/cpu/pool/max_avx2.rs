//! Bit-exact AVX2, Wasm SIMD128, and portable scalar pooling/upsampling primitives.
//!
//! Every max primitive preserves the exact row-major first-maximum / first-NaN tie-breaking rule of
//! `beats(a, b, bi)`: `a` replaces `b` iff `a > b || bi < 0 || (a.is_nan() && !b.is_nan())`, preserving exact
//! `-0.0` vs `+0.0` sign bits and NaN payloads bit-for-bit across scalar, AVX2, and Wasm SIMD128 paths.

#[cfg(target_arch = "x86_64")]
use crate::cpu::has_avx2;

/// Output buffers for indexed max pooling (`i32` for horizontal `sw == 1`, `i64` for vertical).
pub(super) struct IdxDst<'a> {
    pub(super) v: &'a mut [f32],
    pub(super) i32: &'a mut [i32],
    pub(super) i64: &'a mut [i64],
}

/// One step of value-only max scan: `a` replaces `b` iff `a > b || (a.is_nan() && !b.is_nan())`.
#[inline(always)]
pub(super) fn step_val(b: &mut f32, a: f32) {
    if a > *b || (a.is_nan() && !b.is_nan()) {
        *b = a;
    }
}

/// One step of indexed max scan: valid candidate `(a, ai >= 0)` replaces `(b, bi)` iff `bi < 0` or `a` beats `b`.
#[inline(always)]
pub(super) fn step_idx(b: &mut f32, bi: &mut i32, a: f32, ai: i32) {
    if ai >= 0 && (*bi < 0 || a > *b || (a.is_nan() && !b.is_nan())) {
        (*b, *bi) = (a, ai);
    }
}

/// Generate all SIMD pooling and 2x2 upsampling kernels for AVX2 (`lanes = 8`) or Wasm SIMD128 (`lanes = 4`).
#[cfg(any(target_arch = "x86_64", all(target_arch = "wasm32", target_feature = "simd128")))]
macro_rules! define_pool_simd {
    (
        $v:ident, lanes: $lanes:literal, lanes2: $lanes2:literal, [$(#[$meta:meta])*],
        row_ew: $row_ew:ident, sum_pairs: $sum_pairs:ident, max_pairs: $max_pairs:ident,
        max_strided: $max_strided:ident, max_strided_idx: $max_strided_idx:ident,
        max_pairs_idx: $max_pairs_idx:ident, dup_row2: $dup_row2:ident, up2_bwd: $up2_bwd:ident
    ) => {
        $(#[$meta])*
        pub(super) unsafe fn $row_ew<const OP: u8>(dst: &mut [f32], src: &[f32], k: f32) -> usize {
            let (kv, (dc, _)) = ($v!(splat k), dst.as_chunks_mut::<$lanes>());
            for (idx, d) in dc.iter_mut().enumerate() {
                // SAFETY: `d` holds `$lanes` floats; when `OP <= 1`, `src.len() == dst.len()`.
                unsafe {
                    let dv = $v!(ld d.as_ptr());
                    let out = match OP {
                        0 => $v!(add dv, $v!(ld src.as_ptr().add(idx * $lanes))),
                        1 => $v!(add dv, $v!(mul $v!(ld src.as_ptr().add(idx * $lanes)), kv)),
                        2 => $v!(mul dv, kv),
                        _ => $v!(add dv, kv),
                    };
                    $v!(st d.as_mut_ptr(), out);
                }
            }
            dc.len() * $lanes
        }

        $(#[$meta])*
        pub(super) unsafe fn $sum_pairs(src: &[f32], dst: &mut [f32]) -> usize {
            let n = dst.len();
            let ((dc, _), (sc, _)) = (dst.as_chunks_mut::<$lanes>(), src[..2 * n].as_chunks::<$lanes2>());
            for (d, s) in dc.iter_mut().zip(sc) {
                // SAFETY: `s` holds `2 * $lanes` floats and `d` holds `$lanes` floats.
                unsafe { $v!(st d.as_mut_ptr(), $v!(pair_sum s.as_ptr())) };
            }
            dc.len() * $lanes
        }

        $(#[$meta])*
        pub(super) unsafe fn $max_pairs(row: &[f32], dst: &mut [f32]) -> usize {
            let n = dst.len();
            let ((dc, _), (sc, _)) = (dst.as_chunks_mut::<$lanes>(), row[..2 * n].as_chunks::<$lanes2>());
            for (d, s) in dc.iter_mut().zip(sc) {
                // SAFETY: `s` holds `2 * $lanes` floats and `d` holds `$lanes` floats.
                unsafe {
                    let (v0, v1) = ($v!(ld s.as_ptr()), $v!(ld s.as_ptr().add($lanes)));
                    let m = $v!(max_step $v!(deint_even v0, v1), $v!(deint_odd v0, v1));
                    $v!(st d.as_mut_ptr(), $v!(fix_order_f m));
                }
            }
            dc.len() * $lanes
        }

        /// Strided max over `k >= 1` taps; returns the elements written, which is all of `dst`.
        ///
        /// # Safety
        /// The CPU supports the kernel's instruction set, `dst.len()` is at least the lane count, and `src` holds
        /// `(k - 1) * stride + dst.len()` floats (`stride` counts as 1 if `UNIT_STRIDE`).
        $(#[$meta])*
        pub(super) unsafe fn $max_strided<const UNIT_STRIDE: bool>(
            src: &[f32], k: usize, stride: usize, dst: &mut [f32],
        ) -> usize {
            let (ow, stride) = (dst.len(), if UNIT_STRIDE { 1 } else { stride });
            debug_assert!(ow >= $lanes);
            // SAFETY: the caller guarantees the length of `src` and `ow >= $lanes`, so `ox + $lanes <= ow`.
            unsafe {
                for ox in (0..ow).step_by($lanes) {
                    // The last vector overlaps the one before it instead of leaving a branchy scalar tail.
                    let ox = ox.min(ow - $lanes);
                    let base = src.as_ptr().add(ox);
                    let mut m = $v!(ld base);
                    for t in 1..k {
                        m = $v!(max_step m, $v!(ld base.add(if UNIT_STRIDE { t } else { t * stride })));
                    }
                    $v!(st dst.as_mut_ptr().add(ox), m);
                }
            }
            ow
        }

        /// [`max_strided_idx`] of all of `dst`; returns the elements written.
        ///
        /// # Safety
        /// As for the values-only kernel, with `vals` and `idxs` both as long as its `src`, and `dst.i32` (`dst.i64`
        /// unless `UNIT_STRIDE`) as long as `dst.v`.
        $(#[$meta])*
        pub(super) unsafe fn $max_strided_idx<const UNIT_STRIDE: bool>(
            vals: &[f32], idxs: &[i32], k: usize, stride: usize, row_base: i32, dst: &mut crate::cpu::pool::max_avx2::IdxDst<'_>,
        ) -> usize {
            let (ow, stride) = (dst.v.len(), if UNIT_STRIDE { 1 } else { stride });
            let (neg1, zero, vbase) = ($v!(isplat -1), $v!(izero), $v!(isplat row_base));
            debug_assert!(ow >= $lanes);
            // SAFETY: the caller guarantees every slice length and `ow >= $lanes`, so `ox + $lanes <= ow`.
            unsafe {
                for ox in (0..ow).step_by($lanes) {
                    let ox = ox.min(ow - $lanes);
                    let (vp, ip) = (vals.as_ptr().add(ox), idxs.as_ptr().add(ox));
                    let (mut m, mut mi) = ($v!(ld vp), $v!(ld_i ip));
                    for t in 1..k {
                        let off = if UNIT_STRIDE { t } else { t * stride };
                        (m, mi) = $v!(beats_idx m, mi, $v!(ld vp.add(off)), $v!(ld_i ip.add(off)), neg1, zero);
                    }
                    $v!(st dst.v.as_mut_ptr().add(ox), m);
                    if UNIT_STRIDE {
                        $v!(st_i dst.i32.as_mut_ptr().add(ox), $v!(add_base mi, vbase, neg1));
                    } else {
                        $v!(st_i64_clamped dst.i64.as_mut_ptr().add(ox), mi, zero);
                    }
                }
            }
            ow
        }

        $(#[$meta])*
        pub(super) unsafe fn $max_pairs_idx(
            row: &[f32], row_idx: &[i32], row_base: i32, dst_v: &mut [f32], dst_i: &mut [i32],
        ) -> usize {
            let (ow, mut ox) = (dst_v.len(), 0);
            let (neg1, zero, vbase) = ($v!(isplat -1), $v!(izero), $v!(isplat row_base));
            // SAFETY: `ox + $lanes <= ow` implies `2 * (ox + $lanes) <= row.len(), row_idx.len()`.
            unsafe {
                while ox + $lanes <= ow {
                    let (vp, ip) = (row.as_ptr().add(2 * ox), row_idx.as_ptr().add(2 * ox));
                    let (v0, v1) = ($v!(ld vp), $v!(ld vp.add($lanes)));
                    let (i0, i1) = ($v!(ld_i ip), $v!(ld_i ip.add($lanes)));
                    let (m, mi) = $v!(
                        beats_idx $v!(deint_even v0, v1), $v!(deint_even_i i0, i1),
                        $v!(deint_odd v0, v1), $v!(deint_odd_i i0, i1), neg1, zero
                    );
                    $v!(st dst_v.as_mut_ptr().add(ox), $v!(fix_order_f m));
                    $v!(st_i dst_i.as_mut_ptr().add(ox), $v!(fix_order_i $v!(add_base mi, vbase, neg1)));
                    ox += $lanes;
                }
            }
            ox
        }

        $(#[$meta])*
        pub(super) unsafe fn $dup_row2<const TWO_ROWS: bool>(src: &[f32], d0: &mut [f32], d1: &mut [f32]) -> usize {
            let (sc, _) = src.as_chunks::<$lanes>();
            for (idx, s) in sc.iter().enumerate() {
                // SAFETY: `s` holds `$lanes` floats and `d0` (and `d1` when `TWO_ROWS`) hold `2 * src.len()`.
                unsafe {
                    let (o0, o1) = $v!(dup_pair $v!(ld s.as_ptr()));
                    let p0 = d0.as_mut_ptr().add(idx * $lanes2);
                    $v!(st p0, o0);
                    $v!(st p0.add($lanes), o1);
                    if TWO_ROWS {
                        let p1 = d1.as_mut_ptr().add(idx * $lanes2);
                        $v!(st p1, o0);
                        $v!(st p1.add($lanes), o1);
                    }
                }
            }
            sc.len() * $lanes
        }

        $(#[$meta])*
        pub(super) unsafe fn $up2_bwd(r0: &[f32], r1: &[f32], dst: &mut [f32]) -> usize {
            let ((dc, _), (r0c, _), (r1c, _)) =
                (dst.as_chunks_mut::<$lanes>(), r0.as_chunks::<$lanes2>(), r1.as_chunks::<$lanes2>());
            for ((d, p0), p1) in dc.iter_mut().zip(r0c).zip(r1c) {
                // SAFETY: `p0`, `p1` hold `2 * $lanes` floats and `d` holds `$lanes` floats.
                unsafe { $v!(st d.as_mut_ptr(), $v!(add $v!(pair_sum p0.as_ptr()), $v!(pair_sum p1.as_ptr()))) };
            }
            dc.len() * $lanes
        }
    };
}
#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
pub(super) use define_pool_simd;

#[cfg(target_arch = "x86_64")]
macro_rules! pool_avx2_v {
    (deint_even $a:expr, $b:expr) => (std::arch::x86_64::_mm256_shuffle_ps::<0x88>($a, $b));
    (deint_odd $a:expr, $b:expr) => (std::arch::x86_64::_mm256_shuffle_ps::<0xDD>($a, $b));
    (deint_even_i $a:expr, $b:expr) => (std::arch::x86_64::_mm256_castps_si256(std::arch::x86_64::_mm256_shuffle_ps::<0x88>(std::arch::x86_64::_mm256_castsi256_ps($a), std::arch::x86_64::_mm256_castsi256_ps($b))));
    (deint_odd_i $a:expr, $b:expr) => (std::arch::x86_64::_mm256_castps_si256(std::arch::x86_64::_mm256_shuffle_ps::<0xDD>(std::arch::x86_64::_mm256_castsi256_ps($a), std::arch::x86_64::_mm256_castsi256_ps($b))));
    (fix_order_f $v:expr) => (std::arch::x86_64::_mm256_castsi256_ps(std::arch::x86_64::_mm256_permute4x64_epi64::<0xD8>(std::arch::x86_64::_mm256_castps_si256($v))));
    (fix_order_i $v:expr) => (std::arch::x86_64::_mm256_permute4x64_epi64::<0xD8>($v));
    (pair_sum $p:expr) => {{
        use std::arch::x86_64::*;
        let h = _mm256_hadd_ps(_mm256_loadu_ps($p), _mm256_loadu_ps(($p).add(8)));
        _mm256_castsi256_ps(_mm256_permute4x64_epi64::<0xD8>(_mm256_castps_si256(h)))
    }};
    (max_step $b:expr, $a:expr) => {{
        use std::arch::x86_64::*;
        let (b, a) = ($b, $a);
        _mm256_blendv_ps(b, a, _mm256_and_ps(_mm256_cmp_ps::<_CMP_NLE_UQ>(a, b), _mm256_cmp_ps::<_CMP_ORD_Q>(b, b)))
    }};
    (beats_idx $b:expr, $bi:expr, $a:expr, $ai:expr, $neg1:expr, $zero:expr) => {{
        use std::arch::x86_64::*;
        let (b, bi, a, ai) = ($b, $bi, $a, $ai);
        let vb = _mm256_and_ps(_mm256_cmp_ps::<_CMP_NLE_UQ>(a, b), _mm256_cmp_ps::<_CMP_ORD_Q>(b, b));
        let take_a = _mm256_and_si256(_mm256_cmpgt_epi32(ai, $neg1), _mm256_or_si256(_mm256_cmpgt_epi32($zero, bi), _mm256_castps_si256(vb)));
        (_mm256_blendv_ps(b, a, _mm256_castsi256_ps(take_a)), _mm256_blendv_epi8(bi, ai, take_a))
    }};
    (add_base $mi:expr, $vbase:expr, $neg1:expr) => {{
        use std::arch::x86_64::*;
        let mi = $mi;
        _mm256_blendv_epi8($neg1, _mm256_add_epi32(mi, $vbase), _mm256_cmpgt_epi32(mi, $neg1))
    }};
    (st_i64_clamped $p:expr, $mi:expr, $zero:expr) => (crate::cpu::simd_avx2!(st_i64 $p, std::arch::x86_64::_mm256_max_epi32($mi, $zero)));
    (dup_pair $v:expr) => {{
        use std::arch::x86_64::*;
        let (lo, hi) = (_mm256_unpacklo_ps($v, $v), _mm256_unpackhi_ps($v, $v));
        (_mm256_permute2f128_ps::<0x20>(lo, hi), _mm256_permute2f128_ps::<0x31>(lo, hi))
    }};
    ($($t:tt)*) => (crate::cpu::simd_avx2!($($t)*));
}

#[cfg(target_arch = "x86_64")]
define_pool_simd!(
    pool_avx2_v, lanes: 8, lanes2: 16, [#[target_feature(enable = "avx2")]],
    row_ew: row_ew_avx2, sum_pairs: sum_pairs_avx2, max_pairs: max_pairs_avx2,
    max_strided: max_strided_avx2, max_strided_idx: max_strided_idx_avx2,
    max_pairs_idx: max_pairs_idx_avx2, dup_row2: dup_row2_avx2, up2_bwd: upsample2x2_bwd_row_avx2
);

#[inline]
fn need_strided(k: usize, stride: usize, ow: usize) -> Option<usize> {
    k.checked_sub(1)?.checked_mul(stride)?.checked_add(ow)
}

/// Strided value-only max over `k` taps (`UNIT_STRIDE = true`: horizontal `sw == 1`; `false`: vertical).
#[inline]
pub(super) fn max_strided<const UNIT_STRIDE: bool>(
    src: &[f32],
    k: usize,
    tap_stride: usize,
    dst: &mut [f32],
) {
    let (ow, stride) = (dst.len(), if UNIT_STRIDE { 1 } else { tap_stride });
    assert!(need_strided(k, stride, ow).is_some_and(|n| src.len() >= n));
    // SAFETY: AVX2 detected when selected and bounds asserted above.
    let ox = crate::cpu::simd_done!(
        x86: ow >= 8 && has_avx2() => unsafe { max_strided_avx2::<UNIT_STRIDE>(src, k, stride, dst) },
        wasm: ow >= 4 => unsafe { super::wasm_simd::max_strided_wasm::<UNIT_STRIDE>(src, k, stride, dst) },
    );
    for j in ox..ow {
        let mut m = src[j];
        (1..k).for_each(|t| step_val(&mut m, src[t * stride + j]));
        dst[j] = m;
    }
}

/// Horizontal `sw == 2, kw == 2` max: `dst[ox] = max(row[2*ox], row[2*ox + 1])`.
#[inline]
pub(super) fn max_pairs(row: &[f32], dst: &mut [f32]) {
    assert!(dst.len().checked_mul(2).is_some_and(|n| row.len() >= n));
    // SAFETY: AVX2 detected when selected and bounds asserted above.
    let ox = crate::cpu::simd_done!(
        x86: dst.len() >= 8 && has_avx2() => unsafe { max_pairs_avx2(row, dst) },
        wasm: dst.len() >= 4 => unsafe { super::wasm_simd::max_pairs_wasm(row, dst) },
    );
    for (d, pair) in dst[ox..].iter_mut().zip(row[2 * ox..].as_chunks::<2>().0) {
        let mut m = pair[0];
        step_val(&mut m, pair[1]);
        *d = m;
    }
}

/// Strided indexed max over `k` taps (`UNIT_STRIDE = true`: horizontal `sw == 1`; `false`: vertical `i64`).
#[inline]
pub(super) fn max_strided_idx<const UNIT_STRIDE: bool>(
    vals: &[f32],
    idxs: &[i32],
    k: usize,
    tap_stride: usize,
    row_base: i32,
    dst: &mut IdxDst<'_>,
) {
    let (ow, stride) = (dst.v.len(), if UNIT_STRIDE { 1 } else { tap_stride });
    let dst_ok = if UNIT_STRIDE { dst.i32.len() == ow } else { dst.i64.len() == ow };
    assert!(dst_ok && need_strided(k, stride, ow).is_some_and(|n| vals.len() >= n && idxs.len() >= n));
    // SAFETY: AVX2 detected when selected and bounds asserted above.
    let ox = crate::cpu::simd_done!(
        x86: ow >= 8 && has_avx2() => unsafe { max_strided_idx_avx2::<UNIT_STRIDE>(vals, idxs, k, stride, row_base, dst) },
        wasm: ow >= 4 => unsafe { super::wasm_simd::max_strided_idx_wasm::<UNIT_STRIDE>(vals, idxs, k, stride, row_base, dst) },
    );
    for j in ox..ow {
        let (mut m, mut mi) = (vals[j], idxs[j]);
        (1..k).for_each(|t| step_idx(&mut m, &mut mi, vals[t * stride + j], idxs[t * stride + j]));
        dst.v[j] = m;
        if UNIT_STRIDE {
            dst.i32[j] = if mi >= 0 { row_base + mi } else { -1 };
        } else {
            dst.i64[j] = mi.max(0) as i64;
        }
    }
}

/// Horizontal `sw == 2, kw == 2` indexed max; adds `row_base` (`yy * w`) to every valid (`>= 0`) index.
#[inline]
pub(super) fn max_pairs_idx(
    row: &[f32],
    row_idx: &[i32],
    row_base: i32,
    dst_v: &mut [f32],
    dst_i: &mut [i32],
) {
    let ow = dst_v.len();
    assert!(dst_i.len() == ow && ow.checked_mul(2).is_some_and(|n| row.len() >= n && row_idx.len() >= n));
    // SAFETY: AVX2 detected when selected and bounds asserted above.
    let ox = crate::cpu::simd_done!(
        x86: ow >= 8 && has_avx2() => unsafe { max_pairs_idx_avx2(row, row_idx, row_base, dst_v, dst_i) },
        wasm: ow >= 4 => unsafe { super::wasm_simd::max_pairs_idx_wasm(row, row_idx, row_base, dst_v, dst_i) },
    );
    for j in ox..ow {
        let (mut m, mut mi) = (row[2 * j], row_idx[2 * j]);
        step_idx(&mut m, &mut mi, row[2 * j + 1], row_idx[2 * j + 1]);
        (dst_v[j], dst_i[j]) = (m, if mi >= 0 { row_base + mi } else { -1 });
    }
}
