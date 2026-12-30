//! Bilinear sampling along a line of any direction, for warps with rotation or shear.

use super::{WBITS, WONE, bilerp_px};
use crate::image::Image;

/// Source positions `(u + i * du, v + i * dv)` of pixels `i = 0, 1, ..`, in 16.16 fixed point. A position's whole part
/// is the top left of the four pixels it blends.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Line {
    pub u: i64,
    pub v: i64,
    pub du: i64,
    pub dv: i64,
}

/// Samples `img` along `line` into planar `u8`.
///
/// # Panics
/// If a pixel blends one outside `img`.
#[inline]
pub(crate) fn sample_line(img: &Image, line: Line, [r, g, b]: [&mut [u8]; 3]) {
    let (n, stride) = (r.len(), img.stride());
    assert!(g.len() == n && b.len() == n);
    #[cfg(target_arch = "x86_64")]
    if n >= 8 && crate::simd::has_avx2() && avx2::fits(img, line, n) {
        // SAFETY: AVX2 is there and `fits` has bounded every position.
        unsafe { avx2::sample_line(&img.data, stride, line, [r, g, b]) };
        return;
    }
    for i in 0..n {
        let (u, v) = (line.u + i as i64 * line.du, line.v + i as i64 * line.dv);
        let at = (v >> 16) as usize * stride + (u >> 16) as usize * 3;
        let (top, bot) = (&img.data[at..at + 6], &img.data[at + stride..at + stride + 6]);
        let weight = |f: i64| ((f >> (16 - WBITS)) & (WONE as i64 - 1)) as u32;
        let px = bilerp_px(
            [
                [top[0], top[1], top[2]],
                [top[3], top[4], top[5]],
                [bot[0], bot[1], bot[2]],
                [bot[3], bot[4], bot[5]],
            ],
            weight(u),
            weight(v),
        );
        (r[i], g[i], b[i]) = (px[0], px[1], px[2]);
    }
}

#[cfg(target_arch = "x86_64")]
mod avx2 {
    use super::*;
    use crate::simd::bilinear::{ROUND, SHIFT};
    use std::arch::x86_64::*;

    /// Whether positions fit 32-bit lanes, and every pixel can be loaded with 8 bytes from each of its two rows.
    pub(super) fn fits(img: &Image, line: Line, n: usize) -> bool {
        let end = |f: i64, df: i64| {
            let last = f as i128 + (n - 1) as i128 * df as i128;
            (0 <= f && f <= i32::MAX as i64 && (0..=i32::MAX as i128).contains(&last))
                .then(|| f.max(last as i64))
        };
        let (Some(u), Some(v)) = (end(line.u, line.du), end(line.v, line.dv)) else { return false };
        // Both axes run one way, so no pixel lies past the corner of their largest values.
        let bytes = ((v >> 16) as usize + 1)
            .checked_mul(img.stride())
            .and_then(|rows| rows.checked_add((u >> 16) as usize * 3 + 8));
        img.data.len() <= u32::MAX as usize && bytes.is_some_and(|need| need <= img.data.len())
    }

    /// # Safety
    /// Needs AVX2, [`fits`] for this line, and three planes of equal length, at least 8.
    #[target_feature(enable = "avx2")]
    pub(super) unsafe fn sample_line(data: &[u8], stride: usize, line: Line, planes: [&mut [u8]; 3]) {
        let (n, sp, out) = (planes[0].len(), data.as_ptr(), planes.map(|p| p.as_mut_ptr()));
        let (du, dv) = (line.du as i32, line.dv as i32);
        let index = _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7);
        let steps = |f: i64, df: i32| {
            _mm256_add_epi32(_mm256_set1_epi32(f as i32), _mm256_mullo_epi32(_mm256_set1_epi32(df), index))
        };
        let (u0, v0) = (steps(line.u, du), steps(line.v, dv));
        let weight = |f: __m256i| {
            _mm256_and_si256(
                _mm256_srli_epi32::<{ 16 - WBITS as i32 }>(f),
                _mm256_set1_epi32(WONE as i32 - 1),
            )
        };
        // Per lane, two pixels of eight bytes to `[R pairs, G pairs, B pairs, 0]`.
        let pairs = _mm256_broadcastsi128_si256(_mm_setr_epi8(
            0, 3, 8, 11, 1, 4, 9, 12, 2, 5, 10, 13, -1, -1, -1, -1,
        ));
        let (zero, round) = (_mm256_setzero_si256(), _mm256_set1_epi32(ROUND as i32));
        let order = _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7);
        let mut x = 0;
        loop {
            let (u, v) = (
                _mm256_add_epi32(u0, _mm256_set1_epi32((x as i32).wrapping_mul(du))),
                _mm256_add_epi32(v0, _mm256_set1_epi32((x as i32).wrapping_mul(dv))),
            );
            let (ix, iy) = (_mm256_srli_epi32::<16>(u), _mm256_srli_epi32::<16>(v));
            let offsets = _mm256_add_epi32(
                _mm256_mullo_epi32(iy, _mm256_set1_epi32(stride as i32)),
                _mm256_add_epi32(ix, _mm256_slli_epi32::<1>(ix)),
            );
            let mut at = [0u32; 8];
            // `(2048 - wx) | wx << 16`.
            let wx = weight(u);
            let wx = _mm256_add_epi32(
                _mm256_sub_epi32(_mm256_slli_epi32::<16>(wx), wx),
                _mm256_set1_epi32(WONE as i32),
            );
            let wy = weight(v);
            // SAFETY: `fits` vouches for 8 bytes at every offset and one row below, and `x + 8 <= n`.
            unsafe {
                _mm256_storeu_si256(at.as_mut_ptr() as *mut __m256i, offsets);
                let two = |p: *const u8, i: usize| {
                    let lo = _mm_loadl_epi64(p.add(at[i] as usize) as *const __m128i);
                    _mm_castpd_si128(_mm_loadh_pd(
                        _mm_castsi128_pd(lo),
                        p.add(at[i + 1] as usize) as *const f64,
                    ))
                };
                let sums = |p: *const u8| {
                    let four = |i: usize| {
                        let px =
                            _mm256_inserti128_si256::<1>(_mm256_castsi128_si256(two(p, i)), two(p, i + 4));
                        _mm256_shuffle_epi8(px, pairs)
                    };
                    let (a, b) = (four(0), four(2));
                    let (rg, b) = (_mm256_unpacklo_epi32(a, b), _mm256_unpackhi_epi32(a, b));
                    [
                        _mm256_madd_epi16(_mm256_unpacklo_epi8(rg, zero), wx),
                        _mm256_madd_epi16(_mm256_unpackhi_epi8(rg, zero), wx),
                        _mm256_madd_epi16(_mm256_unpacklo_epi8(b, zero), wx),
                    ]
                };
                let (top, bot) = (sums(sp), sums(sp.add(stride)));
                let blend = |c: usize| {
                    let up = _mm256_add_epi32(_mm256_slli_epi32::<{ WBITS as i32 }>(top[c]), round);
                    let across = _mm256_mullo_epi32(_mm256_sub_epi32(bot[c], top[c]), wy);
                    _mm256_srli_epi32::<{ SHIFT as i32 }>(_mm256_add_epi32(up, across))
                };
                let b = blend(2);
                let bytes =
                    _mm256_packus_epi16(_mm256_packs_epi32(blend(0), blend(1)), _mm256_packs_epi32(b, b));
                let bytes = _mm256_permutevar8x32_epi32(bytes, order);
                let rg = _mm256_castsi256_si128(bytes);
                _mm_storel_epi64(out[0].add(x) as *mut __m128i, rg);
                _mm_storel_epi64(out[1].add(x) as *mut __m128i, _mm_unpackhi_epi64(rg, rg));
                _mm_storel_epi64(out[2].add(x) as *mut __m128i, _mm256_extracti128_si256::<1>(bytes));
            }
            // The last eight pixels may overlap the ones before.
            if x + 8 == n {
                break;
            }
            x = (x + 8).min(n - 8);
        }
    }
}
