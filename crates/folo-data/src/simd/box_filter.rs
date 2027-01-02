//! Bit-exact AVX2 vertical row accumulation and horizontal box-filter reduction kernels for `resize/`.
//!
//! For every `n in 2..=4096` and every block sum `x <= 255 * n`, rounded division `(x + n / 2) / n` is computed
//! bit-exact via `((x + (n >> 1)) * ceil(2^32 / n)) >> 32` using `_mm256_mul_epu32`, or a shift for powers of two.

crate::short_fns!(#[inline] pub(crate) fn sum_rows_u8_to_u32(acc: &mut [u32], src_band: &[u8], stride: usize) => { assert!(acc.len() == stride && stride > 0 && src_band.len().is_multiple_of(stride)); sum_rows_u8_to_u32_sub(acc, src_band, stride, 0, stride); } => "Sums `ny` consecutive `stride`-byte rows from `src_band` into `acc` (`stride` `u32`s), overwriting `acc`.";);

/// Sums byte columns `[col_off .. col_off + sub_len)` across all rows in `src_band` (each of `stride` bytes)
/// into `acc` (`sub_len` `u32`s), overwriting `acc`.
#[inline]
pub(crate) fn sum_rows_u8_to_u32_sub(
    acc: &mut [u32],
    src_band: &[u8],
    stride: usize,
    col_off: usize,
    sub_len: usize,
) {
    assert!(
        acc.len() == sub_len
            && stride > 0
            && col_off.checked_add(sub_len).is_some_and(|e| e <= stride)
            && src_band.len().is_multiple_of(stride)
    );
    match src_band.len() / stride {
        0 => acc.fill(0),
        1 => set_u8_to_u32(acc, &src_band[col_off..col_off + sub_len]),
        _ => {
            sum2_u8_to_u32(
                acc,
                &src_band[col_off..col_off + sub_len],
                &src_band[stride + col_off..stride + col_off + sub_len],
            );
            for row in src_band[2 * stride..].chunks_exact(stride) {
                add_u8_to_u32(acc, &row[col_off..col_off + sub_len]);
            }
        }
    }
}

#[inline]
fn set_u8_to_u32(acc: &mut [u32], src: &[u8]) {
    assert_eq!(acc.len(), src.len());
    #[cfg(target_arch = "x86_64")]
    if super::has_avx2() && src.len() >= 16 {
        // SAFETY: CPU supports AVX2 and lengths are asserted equal.
        unsafe { avx2::set_u8_to_u32(acc, src) };
        return;
    }
    for (a, &v) in acc.iter_mut().zip(src) {
        *a = v as u32;
    }
}

#[inline]
fn sum2_u8_to_u32(acc: &mut [u32], a: &[u8], b: &[u8]) {
    assert!(acc.len() == a.len() && acc.len() == b.len());
    #[cfg(target_arch = "x86_64")]
    if super::has_avx2() && a.len() >= 16 {
        // SAFETY: CPU supports AVX2 and lengths are asserted equal.
        unsafe { avx2::sum2_u8_to_u32(acc, a, b) };
        return;
    }
    for ((dst, &va), &vb) in acc.iter_mut().zip(a).zip(b) {
        *dst = va as u32 + vb as u32;
    }
}

/// Adds `src` bytes into `acc` (`u32`s).
#[inline]
pub(crate) fn add_u8_to_u32(acc: &mut [u32], src: &[u8]) {
    assert_eq!(acc.len(), src.len());
    #[cfg(target_arch = "x86_64")]
    if super::has_avx2() && src.len() >= 16 {
        // SAFETY: CPU supports AVX2 and lengths are asserted equal.
        unsafe { avx2::add_u8_to_u32(acc, src) };
        return;
    }
    for (a, &v) in acc.iter_mut().zip(src) {
        *a += v as u32;
    }
}

/// Horizontally reduces `body` (`n_out * fx * 3` `u32`s) by `fx` columns per output pixel and divides by `full_n`
/// with exact rounding `(sum + full_n / 2) / full_n`. Returns `true` if AVX2 handled the full slice.
#[inline]
pub(crate) fn box_hreduce_u32_to_u8(body: &[u32], row_body: &mut [u8], fx: usize, full_n: u32) -> bool {
    let n_out = row_body.len() / 3;
    assert!(
        row_body.len() == n_out * 3
            && row_body.len().checked_mul(fx) == Some(body.len())
            && fx >= 1
            && full_n >= 1
    );
    #[cfg(target_arch = "x86_64")]
    if super::has_avx2() && full_n <= 4096 && ((fx == 1 && body.len() >= 16) || (fx >= 2 && n_out >= 6)) {
        // SAFETY: CPU supports AVX2, `full_n <= 4096`, and slice lengths match `n_out * fx * 3` and `n_out * 3`.
        unsafe { avx2::box_hreduce_u32_to_u8(body, row_body, fx, full_n) };
        return true;
    }
    false
}

/// Scalar reference for [`box_hreduce_u32_to_u8`], used by tests and tail paths.
#[cfg(any(test, target_arch = "x86_64"))]
#[inline]
pub(crate) fn box_hreduce_u32_to_u8_scalar(body: &[u32], row_body: &mut [u8], fx: usize, full_n: u32) {
    let half = full_n / 2;
    for (px, block) in row_body.as_chunks_mut::<3>().0.iter_mut().zip(body.chunks_exact(fx * 3)) {
        let mut s = [0u32; 3];
        for p in block.as_chunks::<3>().0 {
            (s[0], s[1], s[2]) = (s[0] + p[0], s[1] + p[1], s[2] + p[2]);
        }
        *px =
            [((s[0] + half) / full_n) as u8, ((s[1] + half) / full_n) as u8, ((s[2] + half) / full_n) as u8];
    }
}

#[cfg(target_arch = "x86_64")]
mod avx2 {
    use super::box_hreduce_u32_to_u8_scalar;
    use crate::simd::{mask_rgb0_to_rgb, pack_16_i32_to_u8_avx2};
    use std::arch::x86_64::*;

    #[target_feature(enable = "avx2")]
    #[inline]
    unsafe fn load16(sp: *const u8) -> (__m256i, __m256i) {
        let b = unsafe { _mm_loadu_si128(sp as *const __m128i) };
        (_mm256_cvtepu8_epi32(b), _mm256_cvtepu8_epi32(_mm_srli_si128::<8>(b)))
    }

    #[target_feature(enable = "avx2")]
    #[inline]
    unsafe fn store16(dp: *mut u32, lo: __m256i, hi: __m256i) {
        unsafe {
            _mm256_storeu_si256(dp as *mut __m256i, lo);
            _mm256_storeu_si256(dp.add(8) as *mut __m256i, hi);
        }
    }

    #[target_feature(enable = "avx2")]
    pub(super) unsafe fn set_u8_to_u32(acc: &mut [u32], src: &[u8]) {
        let (n, ap, sp, mut i) = (src.len(), acc.as_mut_ptr(), src.as_ptr(), 0);
        while i + 16 <= n {
            // SAFETY: `i + 16 <= n == acc.len() == src.len()`.
            unsafe {
                let (lo, hi) = load16(sp.add(i));
                store16(ap.add(i), lo, hi);
            }
            i += 16;
        }
        for (a, &v) in acc[i..].iter_mut().zip(&src[i..]) {
            *a = v as u32;
        }
    }

    #[target_feature(enable = "avx2")]
    pub(super) unsafe fn sum2_u8_to_u32(acc: &mut [u32], a: &[u8], b: &[u8]) {
        let (n, dp, ap, bp, mut i) = (a.len(), acc.as_mut_ptr(), a.as_ptr(), b.as_ptr(), 0);
        while i + 16 <= n {
            // SAFETY: `i + 16 <= n == acc.len() == a.len() == b.len()`.
            unsafe {
                let ((a0, a1), (b0, b1)) = (load16(ap.add(i)), load16(bp.add(i)));
                store16(dp.add(i), _mm256_add_epi32(a0, b0), _mm256_add_epi32(a1, b1));
            }
            i += 16;
        }
        for ((d, &va), &vb) in acc[i..].iter_mut().zip(&a[i..]).zip(&b[i..]) {
            *d = va as u32 + vb as u32;
        }
    }

    #[target_feature(enable = "avx2")]
    pub(super) unsafe fn add_u8_to_u32(acc: &mut [u32], src: &[u8]) {
        let (n, ap, sp, mut i) = (src.len(), acc.as_mut_ptr(), src.as_ptr(), 0);
        while i + 16 <= n {
            // SAFETY: `i + 16 <= n == acc.len() == src.len()`.
            unsafe {
                let (lo, hi) = load16(sp.add(i));
                let a0 = _mm256_loadu_si256(ap.add(i) as *const __m256i);
                let a1 = _mm256_loadu_si256(ap.add(i + 8) as *const __m256i);
                store16(ap.add(i), _mm256_add_epi32(a0, lo), _mm256_add_epi32(a1, hi));
            }
            i += 16;
        }
        for (a, &v) in acc[i..].iter_mut().zip(&src[i..]) {
            *a += v as u32;
        }
    }

    #[target_feature(enable = "avx2")]
    #[inline]
    unsafe fn round_div(x: __m256i, is_pow2: bool, vhalf: __m256i, vshift: __m128i, vm: __m256i) -> __m256i {
        let q = _mm256_add_epi32(x, vhalf);
        if is_pow2 {
            _mm256_srl_epi32(q, vshift)
        } else {
            let p_even = _mm256_mul_epu32(q, vm);
            let p_odd = _mm256_mul_epu32(_mm256_srli_epi64::<32>(q), vm);
            _mm256_blend_epi32::<0xAA>(_mm256_srli_epi64::<32>(p_even), p_odd)
        }
    }

    #[target_feature(enable = "avx2")]
    #[inline]
    unsafe fn sum4_blocks(p0: *const u32, stride: usize, fx: usize) -> (__m128i, __m128i, __m128i, __m128i) {
        unsafe {
            let (p1, p2, p3) = (p0.add(stride), p0.add(2 * stride), p0.add(3 * stride));
            let mut a0 = _mm_loadu_si128(p0 as *const __m128i);
            let mut a1 = _mm_loadu_si128(p1 as *const __m128i);
            let mut a2 = _mm_loadu_si128(p2 as *const __m128i);
            let mut a3 = _mm_loadu_si128(p3 as *const __m128i);
            for k in 1..fx {
                let off = k * 3;
                a0 = _mm_add_epi32(a0, _mm_loadu_si128(p0.add(off) as *const __m128i));
                a1 = _mm_add_epi32(a1, _mm_loadu_si128(p1.add(off) as *const __m128i));
                a2 = _mm_add_epi32(a2, _mm_loadu_si128(p2.add(off) as *const __m128i));
                a3 = _mm_add_epi32(a3, _mm_loadu_si128(p3.add(off) as *const __m128i));
            }
            (a0, a1, a2, a3)
        }
    }

    #[target_feature(enable = "avx2")]
    pub(super) unsafe fn box_hreduce_u32_to_u8(body: &[u32], row_body: &mut [u8], fx: usize, full_n: u32) {
        let (is_pow2, half) = (full_n.is_power_of_two(), full_n >> 1);
        let m = if is_pow2 { 0u32 } else { (1u64 << 32).div_ceil(full_n as u64) as u32 };
        let vhalf = _mm256_set1_epi32(half as i32);
        let vshift = _mm_cvtsi32_si128(full_n.trailing_zeros() as i32);
        let vm = _mm256_set1_epi32(m as i32);
        let (bp, op) = (body.as_ptr(), row_body.as_mut_ptr());

        if fx == 1 {
            let (n, mut i) = (body.len(), 0);
            while i + 16 <= n {
                // SAFETY: `i + 16 <= n == body.len() == row_body.len()`.
                unsafe {
                    let a = _mm256_loadu_si256(bp.add(i) as *const __m256i);
                    let b = _mm256_loadu_si256(bp.add(i + 8) as *const __m256i);
                    let (qa, qb) = if full_n == 1 {
                        (a, b)
                    } else {
                        (round_div(a, is_pow2, vhalf, vshift, vm), round_div(b, is_pow2, vhalf, vshift, vm))
                    };
                    _mm_storeu_si128(op.add(i) as *mut __m128i, pack_16_i32_to_u8_avx2(qa, qb));
                }
                i += 16;
            }
            for (o, &v) in row_body[i..].iter_mut().zip(&body[i..]) {
                *o = ((v + half) / full_n) as u8;
            }
            return;
        }

        let (n_out, stride) = (row_body.len() / 3, fx * 3);
        let mask_rgb0 = _mm256_setr_epi32(-1, -1, -1, 0, -1, -1, -1, 0);
        let rgb0_to_rgb = unsafe { mask_rgb0_to_rgb() };
        let mut x = 0usize;
        while x + 6 <= n_out {
            // SAFETY: `x + 6 <= n_out`, `fx >= 2`, so every 128-bit source load and 16-byte destination store is in bounds.
            unsafe {
                let p0 = bp.add(x * stride);
                let (s0, s1, s2, s3) = match fx {
                    2 => sum4_blocks(p0, stride, 2),
                    3 => sum4_blocks(p0, stride, 3),
                    4 => sum4_blocks(p0, stride, 4),
                    k => sum4_blocks(p0, stride, k),
                };
                let s01 =
                    _mm256_and_si256(_mm256_inserti128_si256::<1>(_mm256_castsi128_si256(s0), s1), mask_rgb0);
                let s23 =
                    _mm256_and_si256(_mm256_inserti128_si256::<1>(_mm256_castsi128_si256(s2), s3), mask_rgb0);
                let q01 = round_div(s01, is_pow2, vhalf, vshift, vm);
                let q23 = round_div(s23, is_pow2, vhalf, vshift, vm);
                let rgb = _mm_shuffle_epi8(pack_16_i32_to_u8_avx2(q01, q23), rgb0_to_rgb);
                _mm_storeu_si128(op.add(x * 3) as *mut __m128i, rgb);
            }
            x += 4;
        }
        if x < n_out {
            box_hreduce_u32_to_u8_scalar(&body[x * stride..], &mut row_body[x * 3..], fx, full_n);
        }
    }
}
