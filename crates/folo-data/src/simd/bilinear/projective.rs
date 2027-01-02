//! Bilinear sampling along a line seen in perspective: its source positions are not evenly spaced.

use crate::image::Image;

crate::pub_structs! {
    #[doc = "Source positions `(U / W - 0.5, V / W - 0.5)` of a row's columns `0, 1, ..`, where `[U, V, W]` is\n`start + column * step`. The points of the row with a `W` that is not positive lie behind the viewer."]
    #[derive(Clone, Copy, Debug)]
    pub(crate) struct Curve { pub start: [f64; 3], pub step: [f64; 3], }
}

impl Curve {
    /// The position of `column` in 16.16 fixed point, or `None` behind the viewer.
    #[inline]
    pub(crate) fn at(&self, column: f64) -> Option<[i64; 2]> {
        let [u, v, w] = std::array::from_fn(|i| column * self.step[i] + self.start[i]);
        // With a smaller W, 1 / W is infinite.
        if !(w >= f64::MIN_POSITIVE && u.is_finite() && v.is_finite()) {
            return None;
        }
        let r = 1.0 / w;
        Some([u, v].map(|p| ((p * r - 0.5) * 65536.0).round_ties_even() as i64))
    }
}

crate::pub_structs! {
    #[doc = "The part of an image that a row may show: `img` pixel `(0, 0)` lies at position `at`, and only pixels whose top left\ntap is in `[lo, hi)` are sampled."]
    #[derive(Clone, Copy, Debug)]
    pub(crate) struct Window<'a> { pub img: &'a Image, pub at: [i64; 2], pub lo: [i64; 2], pub hi: [i64; 2], }
}

/// Samples `window` at columns `first`, `first + dir`, .. of `curve` into planar `u8`, eight at a time.
///
/// Returns how many pixels it has done. It stops before a group of eight that has a pixel outside the window, and does
/// none without AVX2.
#[inline]
pub(crate) fn sample_curve(
    window: &Window<'_>,
    curve: &Curve,
    first: f64,
    dir: f64,
    planes: [&mut [u8]; 3],
) -> usize {
    assert!(planes[1].len() == planes[0].len() && planes[2].len() == planes[0].len());
    #[cfg(target_arch = "x86_64")]
    if planes[0].len() >= 8 && crate::simd::has_avx2() && avx2::fits(window) {
        // SAFETY: AVX2 is there, and `fits` has checked the window.
        return unsafe { avx2::sample_curve(window, curve, first, dir, planes) };
    }
    // Only the AVX2 kernel reads these.
    let _ = (window.img, window.at, curve, first, dir);
    0
}

#[cfg(target_arch = "x86_64")]
mod avx2 {
    use super::*;
    use crate::simd::bilinear::general::avx2::eight;
    use std::arch::x86_64::*;

    /// Whether the window's positions fit 32-bit lanes, and every pixel in it can be loaded with 8 bytes from each of
    /// its two rows.
    pub(super) fn fits(w: &Window<'_>) -> bool {
        let size = [w.img.width as i64, w.img.height as i64];
        // The last row an 8-byte load may start in is the last but one.
        let last = [size[0] - 2, size[1] - 3];
        (0..2).all(|i| {
            w.lo[i] >= 0
                && w.lo[i] < w.hi[i]
                && w.hi[i] <= i16::MAX as i64
                && w.lo[i] >= w.at[i]
                && w.hi[i] - 1 - w.at[i] <= last[i].min(i16::MAX as i64)
        }) && w.img.data.len() <= u32::MAX as usize
            && w.img.data.len() >= w.img.stride() * w.img.height as usize
    }

    /// # Safety
    /// Needs AVX2, [`fits`] for this window, and three planes of equal length, at least 8.
    #[target_feature(enable = "avx2")]
    pub(super) unsafe fn sample_curve(
        window: &Window<'_>,
        curve: &Curve,
        first: f64,
        dir: f64,
        planes: [&mut [u8]; 3],
    ) -> usize {
        let (n, out) = (planes[0].len(), planes.map(|p| p.as_mut_ptr()));
        let (start, step) = (curve.start.map(|v| _mm256_set1_pd(v)), curve.step.map(|v| _mm256_set1_pd(v)));
        let lanes = |from: f64| {
            let at = |i: f64| dir * (from + i);
            _mm256_setr_pd(at(0.0), at(1.0), at(2.0), at(3.0))
        };
        let lanes = [lanes(0.0), lanes(4.0)];
        let fixed = |v: i64| _mm256_set1_epi32((v << 16) as i32);
        let (lo, at) = (window.lo.map(fixed), window.at.map(fixed));
        let last: [__m256i; 2] =
            std::array::from_fn(|i| _mm256_set1_epi32((((window.hi[i] - window.lo[i]) << 16) - 1) as i32));
        // The positions of four columns, and whether all lie before the viewer. A position too large for its lane
        // becomes the least number, which is outside of every window.
        let four = |columns: __m256d| {
            let [u, v, w]: [__m256d; 3] =
                std::array::from_fn(|i| _mm256_add_pd(_mm256_mul_pd(columns, step[i]), start[i]));
            let r = _mm256_div_pd(_mm256_set1_pd(1.0), w);
            let position = |p: __m256d| {
                let source = _mm256_sub_pd(_mm256_mul_pd(p, r), _mm256_set1_pd(0.5));
                _mm256_cvtpd_epi32(_mm256_mul_pd(source, _mm256_set1_pd(65536.0)))
            };
            let seen = _mm256_cmp_pd::<_CMP_GE_OQ>(w, _mm256_set1_pd(f64::MIN_POSITIVE));
            let seen = _mm256_movemask_pd(seen) == 0b1111;
            ([position(u), position(v)], seen)
        };
        let mut x = 0;
        loop {
            let columns = _mm256_set1_pd(first + dir * x as f64);
            let (a, seen_a) = four(_mm256_add_pd(columns, lanes[0]));
            let (b, seen_b) = four(_mm256_add_pd(columns, lanes[1]));
            let uv: [__m256i; 2] = std::array::from_fn(|i| _mm256_set_m128i(b[i], a[i]));
            let inside: [__m256i; 2] = std::array::from_fn(|i| {
                let from = _mm256_sub_epi32(uv[i], lo[i]);
                _mm256_cmpeq_epi32(_mm256_min_epu32(from, last[i]), from)
            });
            let inside = _mm256_movemask_epi8(_mm256_and_si256(inside[0], inside[1])) == -1;
            if !(seen_a && seen_b && inside) {
                return x;
            }
            // SAFETY: every position is inside the window, for which `fits` vouches, and `x + 8 <= n`.
            unsafe {
                eight(
                    &window.img.data,
                    window.img.stride(),
                    _mm256_sub_epi32(uv[0], at[0]),
                    _mm256_sub_epi32(uv[1], at[1]),
                    out.map(|p| p.add(x)),
                )
            };
            // The last eight pixels may overlap the ones before.
            if x + 8 == n {
                return n;
            }
            x = (x + 8).min(n - 8);
        }
    }
}
