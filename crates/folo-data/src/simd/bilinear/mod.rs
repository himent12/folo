//! Bit-exact AVX2 fixed-point bilinear vertical row blend and horizontal interpolation kernels, shared by
//! `warp.rs` and `resize.rs` / `letterbox.rs`.
//!
//! All intermediate sums match the scalar 11-bit fixed-point arithmetic bit for bit:
//! - Vertical blend into padded `[R, G, B, 0]` `u32`s: `v[c*4 + ch] = top * (2048 - wy) + bot * wy`.
//! - Horizontal blend of adjacent columns `k` and `k + 1`:
//!   `((v[k] << 11) + (v[k+1] - v[k]) * wx + (1 << 21)) >> 22`.

mod hinterp;
mod warp;

#[cfg(target_arch = "x86_64")]
pub(crate) use avx2::{interp_pair_avx2, pack_8_i32_to_u64_avx2, transpose_8_rgb0_i32_avx2};
pub(crate) use hinterp::{
    hinterp_taps_to_planar_f32_div255, hinterp_taps_to_planar_f32_scale, hinterp_taps_to_planar_u8,
    hinterp_taps_to_rgb, hinterp_taps_to_rgb0_u32,
};
#[cfg(test)]
pub(crate) use hinterp::{hinterp_taps_to_rgb_scalar, to_rgb0_u32_scalar};
#[cfg(test)]
pub(crate) use warp::warp_hinterp_interior_to_rgb_scalar;
#[cfg(target_arch = "x86_64")]
pub(crate) use warp::warp_interior_fits_avx2;
pub(crate) use warp::{warp_general_interior_to_rgb, warp_hinterp_interior_to_rgb};

pub(crate) const WBITS: u32 = 11;
pub(crate) const WONE: u32 = 1 << WBITS;
pub(crate) const ROUND: u32 = 1 << (2 * WBITS - 1);
pub(crate) const SHIFT: u32 = 2 * WBITS;

/// Vertically blends `top` and `bot` (`cols * 3` bytes each) with weight `wy ∈ 0..=2048` into `dst` (`cols * 4` `u32`s).
#[inline]
pub(crate) fn vblend_rgb_to_rgba32(top: &[u8], bot: &[u8], wy: u32, dst: &mut [u32]) {
    let cols = top.len() / 3;
    assert!(top.len() == cols * 3 && bot.len() == cols * 3 && dst.len() >= cols * 4 && wy <= WONE);
    if wy == 0 {
        return vshift_rgb_to_rgba32(top, dst);
    }
    if wy == WONE {
        return vshift_rgb_to_rgba32(bot, dst);
    }
    #[cfg(target_arch = "x86_64")]
    if super::has_avx2() && cols >= 6 {
        // SAFETY: CPU supports AVX2 and slice lengths are asserted to satisfy `cols`.
        unsafe { avx2::vblend(top, bot, wy, dst, cols) };
        return;
    }
    vblend_rgb_to_rgba32_scalar(top, bot, wy, dst, cols);
}

/// Scales one RGB row `src` (`cols * 3` bytes) by `WONE` (`<< 11`) into `dst` (`cols * 4` `u32`s).
#[inline]
pub(crate) fn vshift_rgb_to_rgba32(src: &[u8], dst: &mut [u32]) {
    let cols = src.len() / 3;
    assert!(src.len() == cols * 3 && dst.len() >= cols * 4);
    #[cfg(target_arch = "x86_64")]
    if super::has_avx2() && cols >= 6 {
        // SAFETY: CPU supports AVX2 and slice lengths are asserted to satisfy `cols`.
        unsafe { avx2::vshift(src, dst, cols) };
        return;
    }
    vshift_rgb_to_rgba32_scalar(src, dst, cols);
}

#[inline]
pub(crate) fn vblend_rgb_to_rgba32_scalar(top: &[u8], bot: &[u8], wy: u32, dst: &mut [u32], cols: usize) {
    let iwy = WONE - wy;
    for c in 0..cols {
        let (s, d) = (c * 3, c * 4);
        dst[d..d + 4].copy_from_slice(&[
            top[s] as u32 * iwy + bot[s] as u32 * wy,
            top[s + 1] as u32 * iwy + bot[s + 1] as u32 * wy,
            top[s + 2] as u32 * iwy + bot[s + 2] as u32 * wy,
            0,
        ]);
    }
}

#[inline]
pub(crate) fn vshift_rgb_to_rgba32_scalar(src: &[u8], dst: &mut [u32], cols: usize) {
    for c in 0..cols {
        let (s, d) = (c * 3, c * 4);
        dst[d..d + 4].copy_from_slice(&[
            (src[s] as u32) << WBITS,
            (src[s + 1] as u32) << WBITS,
            (src[s + 2] as u32) << WBITS,
            0,
        ]);
    }
}

/// Scalar horizontal interpolation of one pixel at padded column index `k = col * 4` with weight `wx ∈ 0..=2048`.
#[inline(always)]
pub(crate) fn hinterp_px_scalar(v: &[u32], k: usize, wx: u32) -> [u8; 3] {
    let iwx = WONE - wx;
    [
        ((v[k] * iwx + v[k + 4] * wx + ROUND) >> SHIFT) as u8,
        ((v[k + 1] * iwx + v[k + 5] * wx + ROUND) >> SHIFT) as u8,
        ((v[k + 2] * iwx + v[k + 6] * wx + ROUND) >> SHIFT) as u8,
    ]
}

#[cfg(target_arch = "x86_64")]
mod avx2 {
    use super::*;
    use crate::simd::mask_rgb_to_rgb0;
    use std::arch::x86_64::*;

    /// Interpolates two pixels `(k0, wx0)` and `(k1, wx1)` from `vp`, returning `[R0, G0, B0, 0 | R1, G1, B1, 0]`.
    /// # Safety
    /// `vp.add(k0 * 4)` and `vp.add(k1 * 4)` must each point to at least 8 readable `u32`s.
    #[target_feature(enable = "avx2")]
    #[inline]
    pub(crate) unsafe fn interp_pair_avx2(
        vp: *const u32,
        k0: usize,
        wx0: i32,
        k1: usize,
        wx1: i32,
        vround: __m256i,
    ) -> __m256i {
        let (a, b) = unsafe {
            (
                _mm256_loadu_si256(vp.add(k0 * 4) as *const __m256i),
                _mm256_loadu_si256(vp.add(k1 * 4) as *const __m256i),
            )
        };
        let (t0, t1) = (_mm256_permute2x128_si256::<0x20>(a, b), _mm256_permute2x128_si256::<0x31>(a, b));
        let w =
            _mm256_inserti128_si256::<1>(_mm256_castsi128_si256(_mm_set1_epi32(wx0)), _mm_set1_epi32(wx1));
        let prod = _mm256_mullo_epi32(_mm256_sub_epi32(t1, t0), w);
        _mm256_srli_epi32::<22>(_mm256_add_epi32(_mm256_add_epi32(_mm256_slli_epi32::<11>(t0), prod), vround))
    }

    /// Transposes 8 pixels held as 4 pairs into three `__m256i` channel vectors `R[0..8], G[0..8], B[0..8]`.
    #[target_feature(enable = "avx2")]
    #[inline]
    pub(crate) unsafe fn transpose_8_rgb0_i32_avx2(
        v0: __m256i,
        v1: __m256i,
        v2: __m256i,
        v3: __m256i,
    ) -> (__m256i, __m256i, __m256i) {
        let (t0, t1) = (_mm256_unpacklo_epi32(v0, v1), _mm256_unpackhi_epi32(v0, v1));
        let (t2, t3) = (_mm256_unpacklo_epi32(v2, v3), _mm256_unpackhi_epi32(v2, v3));
        (_mm256_unpacklo_epi64(t0, t2), _mm256_unpackhi_epi64(t0, t2), _mm256_unpacklo_epi64(t1, t3))
    }

    /// Packs 8 `i32`s in `0..=255` into 8 `u8`s in a `u64` (optionally reversed when `flip_lr`).
    #[target_feature(enable = "avx2")]
    #[inline]
    pub(crate) unsafe fn pack_8_i32_to_u64_avx2(v: __m256i, flip_lr: bool) -> u64 {
        let m = _mm256_broadcastsi128_si256(if flip_lr {
            _mm_setr_epi8(12, 8, 4, 0, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1)
        } else {
            _mm_setr_epi8(0, 4, 8, 12, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1)
        });
        let s = _mm256_shuffle_epi8(v, m);
        let lo = _mm_cvtsi128_si32(_mm256_castsi256_si128(s)) as u32 as u64;
        let hi = _mm_cvtsi128_si32(_mm256_extracti128_si256::<1>(s)) as u32 as u64;
        if flip_lr { hi | (lo << 32) } else { lo | (hi << 32) }
    }

    #[target_feature(enable = "avx2")]
    #[inline]
    unsafe fn vblend_4(tp: *const u8, bp: *const u8, dp: *mut u32, weights: __m256i, mask: __m128i) {
        unsafe {
            let t = _mm_shuffle_epi8(_mm_loadu_si128(tp as *const __m128i), mask);
            let b = _mm_shuffle_epi8(_mm_loadu_si128(bp as *const __m128i), mask);
            _mm256_storeu_si256(
                dp as *mut __m256i,
                _mm256_madd_epi16(_mm256_cvtepu8_epi16(_mm_unpacklo_epi8(t, b)), weights),
            );
            _mm256_storeu_si256(
                dp.add(8) as *mut __m256i,
                _mm256_madd_epi16(_mm256_cvtepu8_epi16(_mm_unpackhi_epi8(t, b)), weights),
            );
        }
    }

    #[target_feature(enable = "avx2")]
    #[inline]
    unsafe fn vshift_4(sp: *const u8, dp: *mut u32, mask: __m128i) {
        unsafe {
            let s = _mm_shuffle_epi8(_mm_loadu_si128(sp as *const __m128i), mask);
            _mm256_storeu_si256(dp as *mut __m256i, _mm256_slli_epi32::<11>(_mm256_cvtepu8_epi32(s)));
            _mm256_storeu_si256(
                dp.add(8) as *mut __m256i,
                _mm256_slli_epi32::<11>(_mm256_cvtepu8_epi32(_mm_srli_si128::<8>(s))),
            );
        }
    }

    #[target_feature(enable = "avx2")]
    pub(super) unsafe fn vblend(top: &[u8], bot: &[u8], wy: u32, dst: &mut [u32], cols: usize) {
        let (tp, bp, dp, mut c) = (top.as_ptr(), bot.as_ptr(), dst.as_mut_ptr(), 0);
        let (weights, mask) =
            (_mm256_set1_epi32(((WONE - wy) | (wy << 16)) as i32), unsafe { mask_rgb_to_rgb0() });
        while c + 10 <= cols {
            // SAFETY: `(c + 4) * 3 + 16 <= top.len()` and `(c + 8) * 4 <= dst.len()`.
            unsafe {
                vblend_4(tp.add(c * 3), bp.add(c * 3), dp.add(c * 4), weights, mask);
                vblend_4(tp.add(c * 3 + 12), bp.add(c * 3 + 12), dp.add(c * 4 + 16), weights, mask);
            }
            c += 8;
        }
        while c + 6 <= cols {
            // SAFETY: `c * 3 + 16 <= top.len()` and `(c + 4) * 4 <= dst.len()`.
            unsafe { vblend_4(tp.add(c * 3), bp.add(c * 3), dp.add(c * 4), weights, mask) };
            c += 4;
        }
        if c < cols {
            vblend_rgb_to_rgba32_scalar(&top[c * 3..], &bot[c * 3..], wy, &mut dst[c * 4..], cols - c);
        }
    }

    #[target_feature(enable = "avx2")]
    pub(super) unsafe fn vshift(src: &[u8], dst: &mut [u32], cols: usize) {
        let (sp, dp, mask, mut c) = (src.as_ptr(), dst.as_mut_ptr(), unsafe { mask_rgb_to_rgb0() }, 0);
        while c + 10 <= cols {
            // SAFETY: `(c + 4) * 3 + 16 <= src.len()` and `(c + 8) * 4 <= dst.len()`.
            unsafe {
                vshift_4(sp.add(c * 3), dp.add(c * 4), mask);
                vshift_4(sp.add(c * 3 + 12), dp.add(c * 4 + 16), mask);
            }
            c += 8;
        }
        while c + 6 <= cols {
            // SAFETY: `c * 3 + 16 <= src.len()` and `(c + 4) * 4 <= dst.len()`.
            unsafe { vshift_4(sp.add(c * 3), dp.add(c * 4), mask) };
            c += 4;
        }
        if c < cols {
            vshift_rgb_to_rgba32_scalar(&src[c * 3..], &mut dst[c * 4..], cols - c);
        }
    }
}
