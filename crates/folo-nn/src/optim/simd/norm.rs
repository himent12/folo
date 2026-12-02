//! 1-pass overflow-safe online-rescaled norm accumulators, scaling, and AMP unscale/finiteness CPU kernels.

use super::avx2_dispatch;
#[cfg(target_arch = "x86_64")]
use super::avx2_unroll32;

/// Overflow- and underflow-safe representation of a sum of squares `Σ xᵢ² = scale² · ssq` with
/// `scale >= 0` and `ssq >= 0` (Hammarling / LAPACK `lassq` online rescaling).
///
/// Non-finite propagation matches IEEE-754 `sqrt(Σ xᵢ²)`:
/// - Any `NaN` yields `NaN`.
/// - Any `±Inf` (with no `NaN`) yields `+Inf`.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(crate) struct ScaledSumSq {
    pub scale: f64,
    pub ssq: f64,
}

impl ScaledSumSq {
    /// Zero accumulator (`norm() == 0.0`).
    pub const ZERO: Self = Self { scale: 0.0, ssq: 0.0 };

    /// Construct from an unscaled `f64` sum of squares (e.g. from an `f32` slice, where every finite `f32`
    /// squares into `[2^-298, 2^256]` with zero overflow or underflow in `f64`).
    #[inline]
    pub fn from_sq_f64(sq: f64) -> Self {
        if sq.is_nan() {
            Self { scale: f64::NAN, ssq: f64::NAN }
        } else if sq.is_infinite() {
            Self { scale: f64::INFINITY, ssq: 1.0 }
        } else if sq <= 0.0 {
            Self::ZERO
        } else {
            Self { scale: sq.sqrt(), ssq: 1.0 }
        }
    }

    /// Combine two rescaled accumulators without overflow or underflow.
    #[inline]
    pub fn merge(self, other: Self) -> Self {
        let vals = [self.scale, other.scale, self.ssq, other.ssq];
        if vals.iter().any(|v| v.is_nan()) {
            return Self { scale: f64::NAN, ssq: f64::NAN };
        }
        if vals.iter().any(|v| v.is_infinite()) {
            return Self { scale: f64::INFINITY, ssq: 1.0 };
        }
        if other.scale == 0.0 || other.ssq == 0.0 {
            return self;
        }
        if self.scale == 0.0 || self.ssq == 0.0 {
            return other;
        }
        let (hi, lo) = if self.scale >= other.scale { (self, other) } else { (other, self) };
        let r = lo.scale / hi.scale;
        Self { scale: hi.scale, ssq: hi.ssq + lo.ssq * (r * r) }
    }

    /// Euclidean norm `scale · sqrt(ssq)`.
    #[inline]
    pub fn norm(self) -> f64 {
        if self.scale.is_nan() || self.ssq.is_nan() {
            f64::NAN
        } else if self.scale.is_infinite() || self.ssq.is_infinite() {
            f64::INFINITY
        } else if self.scale == 0.0 || self.ssq == 0.0 {
            0.0
        } else {
            self.scale * self.ssq.sqrt()
        }
    }
}

/// In-place `buf[i] *= scale` without subnormal `f32` underflow:
/// - For `scale == 0.0`, zeroes `buf` directly (callers only pass `0.0` on finite slices).
/// - For positive subnormal `f32` scales (`0 < scale < f32::MIN_POSITIVE`), splits into two normal `f32`
///   factors `f1 · f2 = scale` via [`scale2_slice`] when both stay normal, falling back to widened `f64`
///   multiplication for tinier positive scales so finite inputs never turn into `NaN` via `0 * Inf`.
/// - Otherwise multiplies by `scale as f32` via [`scale_slice`].
#[inline]
pub(crate) fn scale_slice_f64(buf: &mut [f32], scale: f64) {
    if scale == 0.0 {
        buf.fill(0.0);
    } else if scale > 0.0 && scale < f32::MIN_POSITIVE as f64 {
        let f1 = scale.sqrt() as f32;
        let f2 = if f1 >= f32::MIN_POSITIVE { (scale / f1 as f64) as f32 } else { 0.0 };
        if f1 >= f32::MIN_POSITIVE && f2 >= f32::MIN_POSITIVE && f2.is_finite() {
            scale2_slice(buf, f1, f2);
        } else {
            for v in buf {
                *v = (*v as f64 * scale) as f32;
            }
        }
    } else {
        scale_slice(buf, scale as f32);
    }
}

/// In-place `buf[i] *= factor`.
pub(crate) fn scale_slice(buf: &mut [f32], factor: f32) {
    avx2_dispatch!(scale_avx2::<false>(buf, factor, 1.0));
    scale_scalar(buf, factor);
}

#[inline]
fn scale_scalar(buf: &mut [f32], factor: f32) {
    for v in buf {
        *v *= factor;
    }
}

/// In-place 1-pass two-factor scaling `buf[i] = (buf[i] * f1) * f2`, used when a single `f32` clip factor
/// would be subnormal or underflow to zero on extreme finite gradients (e.g. near `f32::MAX`).
pub(crate) fn scale2_slice(buf: &mut [f32], f1: f32, f2: f32) {
    avx2_dispatch!(scale_avx2::<true>(buf, f1, f2));
    scale2_scalar(buf, f1, f2);
}

#[inline]
pub(super) fn scale2_scalar(buf: &mut [f32], f1: f32, f2: f32) {
    for v in buf {
        *v = (*v * f1) * f2;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn scale_avx2<const TWO: bool>(buf: &mut [f32], f1: f32, f2: f32) {
    use std::arch::x86_64::*;

    let (n, ptr) = (buf.len(), buf.as_mut_ptr());
    let (vf1, vf2) = (_mm256_set1_ps(f1), _mm256_set1_ps(f2));
    let mut i = 0;

    macro_rules! step8 {
        ($off:expr) => {{
            let mut v = _mm256_mul_ps(_mm256_loadu_ps(ptr.add($off)), vf1);
            if TWO {
                v = _mm256_mul_ps(v, vf2);
            }
            _mm256_storeu_ps(ptr.add($off), v);
        }};
    }

    avx2_unroll32!(i, n, step8);
    if TWO {
        scale2_scalar(&mut buf[i..], f1, f2);
    } else {
        scale_scalar(&mut buf[i..], f1);
    }
}

/// Read-only 1-pass finiteness check over an `f32` slice (avoids write traffic when `inv_scale == 1.0`).
pub(crate) fn check_finite_slice(src: &[f32]) -> bool {
    avx2_dispatch!(scan_finite_avx2::<false>(src.as_ptr().cast_mut(), src.len(), 1.0));
    check_finite_scalar(src)
}

#[inline]
pub(super) fn check_finite_scalar(src: &[f32]) -> bool {
    src.iter().fold(true, |ok, &v| ok & v.is_finite())
}

/// Fused in-place AMP unscale + finiteness check: multiplies every element of `buf` by `inv_scale` and
/// returns `true` iff every resulting value is finite.
pub(crate) fn unscale_check_slice(buf: &mut [f32], inv_scale: f32) -> bool {
    avx2_dispatch!(scan_finite_avx2::<true>(buf.as_mut_ptr(), buf.len(), inv_scale));
    unscale_check_scalar(buf, inv_scale)
}

#[inline]
pub(super) fn unscale_check_scalar(buf: &mut [f32], inv_scale: f32) -> bool {
    let mut finite = true;
    for v in buf {
        let nv = *v * inv_scale;
        *v = nv;
        finite &= nv.is_finite();
    }
    finite
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn scan_finite_avx2<const UNSCALE: bool>(ptr: *mut f32, n: usize, inv_scale: f32) -> bool {
    use std::arch::x86_64::*;

    let v_inv = _mm256_set1_ps(inv_scale);
    let exp_mask = _mm256_set1_epi32(0x7f80_0000u32 as i32);
    let (mut bad0, mut bad1) = (_mm256_setzero_si256(), _mm256_setzero_si256());
    let mut i = 0;

    macro_rules! check8 {
        ($off:expr) => {{
            let mut v = _mm256_loadu_ps(ptr.add($off));
            if UNSCALE {
                v = _mm256_mul_ps(v, v_inv);
                _mm256_storeu_ps(ptr.add($off), v);
            }
            _mm256_cmpeq_epi32(_mm256_and_si256(_mm256_castps_si256(v), exp_mask), exp_mask)
        }};
    }

    while i + 32 <= n {
        // SAFETY: `i + 32 <= n`; `ptr` is writable when `UNSCALE` and readable for `n` `f32` elements.
        unsafe {
            let (b0, b1, b2, b3) = (check8!(i), check8!(i + 8), check8!(i + 16), check8!(i + 24));
            bad0 = _mm256_or_si256(bad0, _mm256_or_si256(b0, b1));
            bad1 = _mm256_or_si256(bad1, _mm256_or_si256(b2, b3));
        }
        i += 32;
    }
    let mut bad = _mm256_or_si256(bad0, bad1);
    while i + 8 <= n {
        // SAFETY: `i + 8 <= n`; same pointer preconditions as above.
        unsafe {
            bad = _mm256_or_si256(bad, check8!(i));
        }
        i += 8;
    }
    let vec_finite = _mm256_testz_si256(bad, bad) != 0;
    let tail_finite = if UNSCALE {
        // SAFETY: `UNSCALE` callers pass a valid mutable slice of length `n`.
        unscale_check_scalar(unsafe { std::slice::from_raw_parts_mut(ptr.add(i), n - i) }, inv_scale)
    } else {
        // SAFETY: read-only callers pass a valid slice of length `n`.
        check_finite_scalar(unsafe { std::slice::from_raw_parts(ptr.add(i), n - i) })
    };
    vec_finite & tail_finite
}

/// Read-only 1-pass finiteness check + `f64` sum of squares over an `f32` slice (avoids write traffic when
/// `inv_scale == 1.0`).
pub(crate) fn check_sum_sq_f64_slice(src: &[f32]) -> (bool, f64) {
    avx2_dispatch!(scan_sum_sq_f64_avx2::<false, true>(src.as_ptr().cast_mut(), src.len(), 1.0));
    check_sum_sq_f64_scalar(src)
}

#[inline]
pub(super) fn check_sum_sq_f64_scalar(src: &[f32]) -> (bool, f64) {
    let mut finite = true;
    let mut sq = 0.0f64;
    for &v in src {
        finite &= v.is_finite();
        let d = v as f64;
        sq += d * d;
    }
    (finite, sq)
}

/// Fused in-place AMP unscale + finiteness check + `f64` sum-of-squares over one gradient buffer.
pub(crate) fn unscale_check_sum_sq_slice(buf: &mut [f32], inv_scale: f32) -> (bool, f64) {
    avx2_dispatch!(scan_sum_sq_f64_avx2::<true, true>(buf.as_mut_ptr(), buf.len(), inv_scale));
    unscale_check_sum_sq_scalar(buf, inv_scale)
}

#[inline]
pub(super) fn unscale_check_sum_sq_scalar(buf: &mut [f32], inv_scale: f32) -> (bool, f64) {
    let mut finite = true;
    let mut sq = 0.0f64;
    for v in buf {
        let nv = *v * inv_scale;
        *v = nv;
        finite &= nv.is_finite();
        let d = nv as f64;
        sq += d * d;
    }
    (finite, sq)
}

/// Sum of squares `Σ (v as f64)²` over an `f32` slice, vectorized in `f64` with AVX2.
pub(crate) fn sum_sq_f64_slice(src: &[f32]) -> f64 {
    avx2_dispatch!(scan_sum_sq_f64_avx2::<false, false>(src.as_ptr().cast_mut(), src.len(), 1.0).1);
    sum_sq_f64_scalar(src)
}

#[inline]
fn sum_sq_f64_scalar(src: &[f32]) -> f64 {
    let mut sq = 0.0f64;
    for &v in src {
        let d = v as f64;
        sq += d * d;
    }
    sq
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn scan_sum_sq_f64_avx2<const UNSCALE: bool, const CHECK_FINITE: bool>(
    ptr: *mut f32,
    n: usize,
    inv_scale: f32,
) -> (bool, f64) {
    use std::arch::x86_64::*;

    let v_inv = _mm256_set1_ps(inv_scale);
    let exp_mask = _mm256_set1_epi32(0x7f80_0000u32 as i32);
    let mut bad = _mm256_setzero_si256();
    let (mut acc0, mut acc1, mut acc2, mut acc3) =
        (_mm256_setzero_pd(), _mm256_setzero_pd(), _mm256_setzero_pd(), _mm256_setzero_pd());
    let mut i = 0;

    macro_rules! load8 {
        ($off:expr) => {{
            let mut v = _mm256_loadu_ps(ptr.add($off));
            if UNSCALE {
                v = _mm256_mul_ps(v, v_inv);
                _mm256_storeu_ps(ptr.add($off), v);
            }
            v
        }};
    }

    while i + 16 <= n {
        // SAFETY: `i + 16 <= n`; `ptr` is writable when `UNSCALE` and readable for `n` `f32` elements.
        unsafe {
            let (v0, v1) = (load8!(i), load8!(i + 8));
            if CHECK_FINITE {
                let b0 = _mm256_cmpeq_epi32(_mm256_and_si256(_mm256_castps_si256(v0), exp_mask), exp_mask);
                let b1 = _mm256_cmpeq_epi32(_mm256_and_si256(_mm256_castps_si256(v1), exp_mask), exp_mask);
                bad = _mm256_or_si256(bad, _mm256_or_si256(b0, b1));
            }
            let d0 = _mm256_cvtps_pd(_mm256_castps256_ps128(v0));
            let d1 = _mm256_cvtps_pd(_mm256_extractf128_ps::<1>(v0));
            let d2 = _mm256_cvtps_pd(_mm256_castps256_ps128(v1));
            let d3 = _mm256_cvtps_pd(_mm256_extractf128_ps::<1>(v1));
            acc0 = _mm256_add_pd(acc0, _mm256_mul_pd(d0, d0));
            acc1 = _mm256_add_pd(acc1, _mm256_mul_pd(d1, d1));
            acc2 = _mm256_add_pd(acc2, _mm256_mul_pd(d2, d2));
            acc3 = _mm256_add_pd(acc3, _mm256_mul_pd(d3, d3));
        }
        i += 16;
    }
    while i + 8 <= n {
        // SAFETY: `i + 8 <= n`; same pointer preconditions as above.
        unsafe {
            let v0 = load8!(i);
            if CHECK_FINITE {
                let b0 = _mm256_cmpeq_epi32(_mm256_and_si256(_mm256_castps_si256(v0), exp_mask), exp_mask);
                bad = _mm256_or_si256(bad, b0);
            }
            let d0 = _mm256_cvtps_pd(_mm256_castps256_ps128(v0));
            let d1 = _mm256_cvtps_pd(_mm256_extractf128_ps::<1>(v0));
            acc0 = _mm256_add_pd(acc0, _mm256_mul_pd(d0, d0));
            acc1 = _mm256_add_pd(acc1, _mm256_mul_pd(d1, d1));
        }
        i += 8;
    }

    let sum_v = _mm256_add_pd(_mm256_add_pd(acc0, acc1), _mm256_add_pd(acc2, acc3));
    let mut lanes = [0.0f64; 4];
    // SAFETY: `lanes` has 4 `f64` elements.
    unsafe { _mm256_storeu_pd(lanes.as_mut_ptr(), sum_v) };
    let vec_sq = (lanes[0] + lanes[1]) + (lanes[2] + lanes[3]);
    let vec_finite = !CHECK_FINITE || _mm256_testz_si256(bad, bad) != 0;
    let (tail_finite, tail_sq) = if UNSCALE {
        // SAFETY: `UNSCALE` callers pass a valid mutable slice of length `n`.
        unscale_check_sum_sq_scalar(unsafe { std::slice::from_raw_parts_mut(ptr.add(i), n - i) }, inv_scale)
    } else {
        // SAFETY: read-only callers pass a valid slice of length `n`.
        let tail = unsafe { std::slice::from_raw_parts(ptr.add(i), n - i) };
        if CHECK_FINITE { check_sum_sq_f64_scalar(tail) } else { (true, sum_sq_f64_scalar(tail)) }
    };
    (vec_finite & tail_finite, vec_sq + tail_sq)
}
