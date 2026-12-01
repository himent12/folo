//! Bit-exact AVX2 (and portable scalar) separable max-pooling primitives for `max_pool2d_values` and
//! `max_pool2d` (with argmax indices).
//!
//! Every primitive preserves the exact row-major first-maximum / first-NaN tie-breaking rule of
//! `beats(a, b, bi)`: `a` replaces `b` iff `a > b || bi < 0 || (a.is_nan() && !b.is_nan())`, preserving exact
//! `-0.0` vs `+0.0` sign bits and NaN payloads bit-for-bit across scalar and AVX2 paths.

#[cfg(target_arch = "x86_64")]
use super::has_avx2;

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

/// 8-lane AVX2 `step_val`: returns `a` where `a > b || (a.is_nan() && !b.is_nan())`, else `b`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
fn max_step8(b: std::arch::x86_64::__m256, a: std::arch::x86_64::__m256) -> std::arch::x86_64::__m256 {
    use std::arch::x86_64::*;
    _mm256_blendv_ps(
        b,
        a,
        _mm256_and_ps(_mm256_cmp_ps::<_CMP_NLE_UQ>(a, b), _mm256_cmp_ps::<_CMP_ORD_Q>(b, b)),
    )
}

/// 8-lane AVX2 `step_idx`: returns updated `(best, bi)` for valid `ai >= 0`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
fn beats_indexed8(
    b: std::arch::x86_64::__m256,
    bi: std::arch::x86_64::__m256i,
    a: std::arch::x86_64::__m256,
    ai: std::arch::x86_64::__m256i,
    neg1: std::arch::x86_64::__m256i,
    zero: std::arch::x86_64::__m256i,
) -> (std::arch::x86_64::__m256, std::arch::x86_64::__m256i) {
    use std::arch::x86_64::*;
    let val_beats = _mm256_and_ps(_mm256_cmp_ps::<_CMP_NLE_UQ>(a, b), _mm256_cmp_ps::<_CMP_ORD_Q>(b, b));
    let take_a = _mm256_and_si256(
        _mm256_cmpgt_epi32(ai, neg1),
        _mm256_or_si256(_mm256_cmpgt_epi32(zero, bi), _mm256_castps_si256(val_beats)),
    );
    (_mm256_blendv_ps(b, a, _mm256_castsi256_ps(take_a)), _mm256_blendv_epi8(bi, ai, take_a))
}

// ---------- Value-only (`max_pool2d_values`) kernels ----------

/// Strided value-only max over `k` taps (`UNIT_STRIDE = true`: horizontal `sw == 1`; `false`: vertical).
#[inline]
pub(super) fn max_strided<const UNIT_STRIDE: bool>(
    src: &[f32],
    k: usize,
    tap_stride: usize,
    dst: &mut [f32],
) {
    let (ow, stride) = (dst.len(), if UNIT_STRIDE { 1 } else { tap_stride });
    let need = k.checked_sub(1).and_then(|km1| km1.checked_mul(stride)).and_then(|s| s.checked_add(ow));
    assert!(need.is_some_and(|n| src.len() >= n));
    // SAFETY: AVX2 detected when selected and bounds asserted above.
    let ox = crate::cpu::simd_done!(
        x86: ow >= 8 && has_avx2() => unsafe { max_strided_avx2::<UNIT_STRIDE>(src, k, stride, dst) },
        wasm: ow >= 4 => super::wasm_simd::max_strided_wasm::<UNIT_STRIDE>(src, k, stride, dst),
    );
    for j in ox..ow {
        let mut m = src[j];
        for t in 1..k {
            step_val(&mut m, src[t * stride + j]);
        }
        dst[j] = m;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn max_strided_avx2<const UNIT_STRIDE: bool>(
    src: &[f32],
    k: usize,
    stride: usize,
    dst: &mut [f32],
) -> usize {
    use std::arch::x86_64::*;
    let (ow, mut ox) = (dst.len(), 0);
    // SAFETY: caller asserted `src.len() >= (k - 1) * stride + ow` and `ox + 8 <= ow`.
    unsafe {
        while ox + 8 <= ow {
            let base = src.as_ptr().add(ox);
            let mut m = _mm256_loadu_ps(base);
            for t in 1..k {
                m = max_step8(m, _mm256_loadu_ps(base.add(if UNIT_STRIDE { t } else { t * stride })));
            }
            _mm256_storeu_ps(dst.as_mut_ptr().add(ox), m);
            ox += 8;
        }
    }
    ox
}

/// Horizontal `sw == 2, kw == 2` max: `dst[ox] = max(row[2*ox], row[2*ox + 1])`.
#[inline]
pub(super) fn max_pairs(row: &[f32], dst: &mut [f32]) {
    assert!(dst.len().checked_mul(2).is_some_and(|n| row.len() >= n));
    // SAFETY: AVX2 detected when selected and bounds asserted above.
    let ox = crate::cpu::simd_done!(
        x86: dst.len() >= 8 && has_avx2() => unsafe { max_pairs_avx2(row, dst) },
        wasm: dst.len() >= 4 => super::wasm_simd::max_pairs_wasm(row, dst),
    );
    for (d, pair) in dst[ox..].iter_mut().zip(row[2 * ox..].as_chunks::<2>().0) {
        let mut m = pair[0];
        step_val(&mut m, pair[1]);
        *d = m;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn max_pairs_avx2(row: &[f32], dst: &mut [f32]) -> usize {
    use std::arch::x86_64::*;
    let n = dst.len();
    let ((dc, _), (sc, _)) = (dst.as_chunks_mut::<8>(), row[..2 * n].as_chunks::<16>());
    for (d, s) in dc.iter_mut().zip(sc) {
        // SAFETY: `s` is 16 floats and `d` is 8 floats.
        unsafe {
            let (v0, v1) = (_mm256_loadu_ps(s.as_ptr()), _mm256_loadu_ps(s.as_ptr().add(8)));
            let m = max_step8(_mm256_shuffle_ps::<0x88>(v0, v1), _mm256_shuffle_ps::<0xDD>(v0, v1));
            _mm256_storeu_ps(
                d.as_mut_ptr(),
                _mm256_castsi256_ps(_mm256_permute4x64_epi64::<0xD8>(_mm256_castps_si256(m))),
            );
        }
    }
    dc.len() * 8
}

// ---------- Indexed (`max_pool2d` with argmax) kernels ----------

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn max_strided_idx_avx2<const UNIT_STRIDE: bool>(
    vals: &[f32],
    idxs: &[i32],
    k: usize,
    stride: usize,
    row_base: i32,
    dst: &mut IdxDst<'_>,
) -> usize {
    use std::arch::x86_64::*;
    let (ow, mut ox) = (dst.v.len(), 0);
    let (neg1, zero, vbase) = (_mm256_set1_epi32(-1), _mm256_setzero_si256(), _mm256_set1_epi32(row_base));
    // SAFETY: caller asserted all slice bounds and `ox + 8 <= ow`.
    unsafe {
        while ox + 8 <= ow {
            let (vp, ip) = (vals.as_ptr().add(ox), idxs.as_ptr().add(ox));
            let (mut m, mut mi) = (_mm256_loadu_ps(vp), _mm256_loadu_si256(ip as *const __m256i));
            for t in 1..k {
                let off = if UNIT_STRIDE { t } else { t * stride };
                (m, mi) = beats_indexed8(
                    m,
                    mi,
                    _mm256_loadu_ps(vp.add(off)),
                    _mm256_loadu_si256(ip.add(off) as *const __m256i),
                    neg1,
                    zero,
                );
            }
            _mm256_storeu_ps(dst.v.as_mut_ptr().add(ox), m);
            if UNIT_STRIDE {
                let flat =
                    _mm256_blendv_epi8(neg1, _mm256_add_epi32(mi, vbase), _mm256_cmpgt_epi32(mi, neg1));
                _mm256_storeu_si256(dst.i32.as_mut_ptr().add(ox) as *mut __m256i, flat);
            } else {
                let clamped = _mm256_max_epi32(mi, zero);
                _mm256_storeu_si256(
                    dst.i64.as_mut_ptr().add(ox) as *mut __m256i,
                    _mm256_cvtepi32_epi64(_mm256_castsi256_si128(clamped)),
                );
                _mm256_storeu_si256(
                    dst.i64.as_mut_ptr().add(ox + 4) as *mut __m256i,
                    _mm256_cvtepi32_epi64(_mm256_extracti128_si256::<1>(clamped)),
                );
            }
            ox += 8;
        }
    }
    ox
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
    let need = k.checked_sub(1).and_then(|km1| km1.checked_mul(stride)).and_then(|s| s.checked_add(ow));
    assert!(dst_ok && need.is_some_and(|n| vals.len() >= n && idxs.len() >= n));
    // SAFETY: AVX2 detected when selected and bounds asserted above.
    let ox = crate::cpu::simd_done!(
        x86: ow >= 8 && has_avx2() => unsafe { max_strided_idx_avx2::<UNIT_STRIDE>(vals, idxs, k, stride, row_base, dst) },
        wasm: ow >= 4 => super::wasm_simd::max_strided_idx_wasm::<UNIT_STRIDE>(vals, idxs, k, stride, row_base, dst),
    );
    for j in ox..ow {
        let (mut m, mut mi) = (vals[j], idxs[j]);
        for t in 1..k {
            let idx = t * stride + j;
            step_idx(&mut m, &mut mi, vals[idx], idxs[idx]);
        }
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
        wasm: ow >= 4 => super::wasm_simd::max_pairs_idx_wasm(row, row_idx, row_base, dst_v, dst_i),
    );
    for j in ox..ow {
        let (mut m, mut mi) = (row[2 * j], row_idx[2 * j]);
        step_idx(&mut m, &mut mi, row[2 * j + 1], row_idx[2 * j + 1]);
        dst_v[j] = m;
        dst_i[j] = if mi >= 0 { row_base + mi } else { -1 };
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn max_pairs_idx_avx2(
    row: &[f32],
    row_idx: &[i32],
    row_base: i32,
    dst_v: &mut [f32],
    dst_i: &mut [i32],
) -> usize {
    use std::arch::x86_64::*;
    let (ow, mut ox) = (dst_v.len(), 0);
    let (neg1, zero, vbase) = (_mm256_set1_epi32(-1), _mm256_setzero_si256(), _mm256_set1_epi32(row_base));
    // SAFETY: `ox + 8 <= ow` implies `2 * ox + 16 <= 2 * ow <= row.len(), row_idx.len()`.
    unsafe {
        while ox + 8 <= ow {
            let (vp, ip) = (row.as_ptr().add(2 * ox), row_idx.as_ptr().add(2 * ox));
            let (v0, v1) = (_mm256_loadu_ps(vp), _mm256_loadu_ps(vp.add(8)));
            let (i0, i1) = (
                _mm256_castsi256_ps(_mm256_loadu_si256(ip as *const __m256i)),
                _mm256_castsi256_ps(_mm256_loadu_si256(ip.add(8) as *const __m256i)),
            );
            let (m, mi) = beats_indexed8(
                _mm256_shuffle_ps::<0x88>(v0, v1),
                _mm256_castps_si256(_mm256_shuffle_ps::<0x88>(i0, i1)),
                _mm256_shuffle_ps::<0xDD>(v0, v1),
                _mm256_castps_si256(_mm256_shuffle_ps::<0xDD>(i0, i1)),
                neg1,
                zero,
            );
            let flat = _mm256_blendv_epi8(neg1, _mm256_add_epi32(mi, vbase), _mm256_cmpgt_epi32(mi, neg1));
            _mm256_storeu_ps(
                dst_v.as_mut_ptr().add(ox),
                _mm256_castsi256_ps(_mm256_permute4x64_epi64::<0xD8>(_mm256_castps_si256(m))),
            );
            _mm256_storeu_si256(
                dst_i.as_mut_ptr().add(ox) as *mut __m256i,
                _mm256_permute4x64_epi64::<0xD8>(flat),
            );
            ox += 8;
        }
    }
    ox
}
