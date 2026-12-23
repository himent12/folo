//! Tap-based horizontal bilinear interpolation kernels for `resize.rs` and `letterbox.rs`.

use super::hinterp_px_scalar;
use crate::simd::DIV255_LUT;
#[cfg(target_arch = "x86_64")]
use crate::simd::{has_avx2, has_avx2_fma};

#[inline]
fn assert_taps_planar<T>(v: &[u32], x0: &[u32], wx: &[u32], r: &[T], g: &[T], b: &[T]) -> usize {
    let w = x0.len();
    assert!(wx.len() == w && r.len() == w && g.len() == w && b.len() == w);
    debug_assert!(x0.iter().all(|&k| (k as usize + 2) * 4 <= v.len()));
    w
}

/// Horizontal interpolation from `v` using taps `x0`, `wx`, writing interleaved RGB `u8`.
/// # Safety
/// Every `k` in `x0` must satisfy `(k as usize + 2) * 4 <= v.len()`.
#[inline]
pub(crate) unsafe fn hinterp_taps_to_rgb(v: &[u32], x0: &[u32], wx: &[u32], out_rgb: &mut [u8]) {
    let w = x0.len();
    assert!(wx.len() == w && out_rgb.len() == w * 3);
    debug_assert!(x0.iter().all(|&k| (k as usize + 2) * 4 <= v.len()));
    #[cfg(target_arch = "x86_64")]
    if has_avx2() && w >= 6 {
        // SAFETY: CPU supports AVX2; caller guarantees `(x0[x] + 2) * 4 <= v.len()` and lengths are asserted.
        unsafe { avx2::to_rgb(v, x0, wx, out_rgb) };
        return;
    }
    hinterp_taps_to_rgb_scalar(v, x0, wx, out_rgb);
}

#[inline]
pub(crate) fn hinterp_taps_to_rgb_scalar(v: &[u32], x0: &[u32], wx: &[u32], out_rgb: &mut [u8]) {
    for (x, px) in out_rgb.as_chunks_mut::<3>().0.iter_mut().enumerate() {
        *px = hinterp_px_scalar(v, x0[x] as usize * 4, wx[x]);
    }
}

/// Horizontal interpolation from `v` using taps `x0`, `wx` directly into planar `u8`.
/// # Safety
/// Every `k` in `x0` must satisfy `(k as usize + 2) * 4 <= v.len()`.
#[inline]
pub(crate) unsafe fn hinterp_taps_to_planar_u8(
    v: &[u32],
    x0: &[u32],
    wx: &[u32],
    r: &mut [u8],
    g: &mut [u8],
    b: &mut [u8],
) {
    let w = assert_taps_planar(v, x0, wx, r, g, b);
    #[cfg(target_arch = "x86_64")]
    if has_avx2() && w >= 8 {
        // SAFETY: CPU supports AVX2; caller guarantees `(x0[x] + 2) * 4 <= v.len()` and lengths are asserted.
        unsafe { avx2::to_planar_u8(v, x0, wx, r, g, b) };
        return;
    }
    #[cfg(not(target_arch = "x86_64"))]
    let _ = w;
    to_planar_u8_scalar(v, x0, wx, r, g, b);
}

#[inline]
fn to_planar_u8_scalar(v: &[u32], x0: &[u32], wx: &[u32], r: &mut [u8], g: &mut [u8], b: &mut [u8]) {
    for x in 0..x0.len() {
        let px = hinterp_px_scalar(v, x0[x] as usize * 4, wx[x]);
        (r[x], g[x], b[x]) = (px[0], px[1], px[2]);
    }
}

/// Horizontal interpolation from `v` directly into planar `f32` (`val as f32 * scale`).
/// # Safety
/// Every `k` in `x0` must satisfy `(k as usize + 2) * 4 <= v.len()`.
#[inline]
pub(crate) unsafe fn hinterp_taps_to_planar_f32_scale(
    v: &[u32],
    x0: &[u32],
    wx: &[u32],
    scale: f32,
    r: &mut [f32],
    g: &mut [f32],
    b: &mut [f32],
) {
    let w = assert_taps_planar(v, x0, wx, r, g, b);
    #[cfg(target_arch = "x86_64")]
    if has_avx2() && w >= 8 {
        // SAFETY: CPU supports AVX2; caller guarantees `(x0[x] + 2) * 4 <= v.len()` and lengths are asserted.
        unsafe { avx2::to_planar_f32_scale(v, x0, wx, scale, r, g, b) };
        return;
    }
    #[cfg(not(target_arch = "x86_64"))]
    let _ = w;
    to_planar_f32_scalar(v, x0, wx, Some(scale), r, g, b);
}

/// Horizontal interpolation from `v` directly into planar `f32` (`val as f32 / 255.0`).
/// # Safety
/// Every `k` in `x0` must satisfy `(k as usize + 2) * 4 <= v.len()`.
#[inline]
pub(crate) unsafe fn hinterp_taps_to_planar_f32_div255(
    v: &[u32],
    x0: &[u32],
    wx: &[u32],
    r: &mut [f32],
    g: &mut [f32],
    b: &mut [f32],
) {
    let w = assert_taps_planar(v, x0, wx, r, g, b);
    #[cfg(target_arch = "x86_64")]
    if has_avx2_fma() && w >= 8 {
        // SAFETY: CPU supports AVX2+FMA; caller guarantees `(x0[x] + 2) * 4 <= v.len()` and lengths are asserted.
        unsafe { avx2::to_planar_f32_div255_fma(v, x0, wx, r, g, b) };
        return;
    }
    #[cfg(target_arch = "x86_64")]
    if has_avx2() && w >= 8 {
        // SAFETY: CPU supports AVX2; caller guarantees `(x0[x] + 2) * 4 <= v.len()` and lengths are asserted.
        unsafe { avx2::to_planar_f32_div255(v, x0, wx, r, g, b) };
        return;
    }
    #[cfg(not(target_arch = "x86_64"))]
    let _ = w;
    to_planar_f32_scalar(v, x0, wx, None, r, g, b);
}

#[inline]
fn to_planar_f32_scalar(
    v: &[u32],
    x0: &[u32],
    wx: &[u32],
    scale: Option<f32>,
    r: &mut [f32],
    g: &mut [f32],
    b: &mut [f32],
) {
    for x in 0..x0.len() {
        let px = hinterp_px_scalar(v, x0[x] as usize * 4, wx[x]);
        if let Some(s) = scale {
            (r[x], g[x], b[x]) = (px[0] as f32 * s, px[1] as f32 * s, px[2] as f32 * s);
        } else {
            (r[x], g[x], b[x]) =
                (DIV255_LUT[px[0] as usize], DIV255_LUT[px[1] as usize], DIV255_LUT[px[2] as usize]);
        }
    }
}

/// Horizontal interpolation from `v` directly into packed `[R, G, B, 0]` `u32` words.
/// # Safety
/// Every `k` in `x0` must satisfy `(k as usize + 2) * 4 <= v.len()`.
#[inline]
pub(crate) unsafe fn hinterp_taps_to_rgb0_u32(v: &[u32], x0: &[u32], wx: &[u32], dst: &mut [u32]) {
    let w = x0.len();
    assert!(wx.len() == w && dst.len() == w);
    debug_assert!(x0.iter().all(|&k| (k as usize + 2) * 4 <= v.len()));
    #[cfg(target_arch = "x86_64")]
    if has_avx2() && w >= 4 {
        // SAFETY: CPU supports AVX2; caller guarantees `(x0[x] + 2) * 4 <= v.len()` and lengths are asserted.
        unsafe { avx2::to_rgb0_u32(v, x0, wx, dst) };
        return;
    }
    to_rgb0_u32_scalar(v, x0, wx, dst);
}

#[inline]
pub(crate) fn to_rgb0_u32_scalar(v: &[u32], x0: &[u32], wx: &[u32], dst: &mut [u32]) {
    for x in 0..x0.len() {
        let px = hinterp_px_scalar(v, x0[x] as usize * 4, wx[x]);
        dst[x] = u32::from_le_bytes([px[0], px[1], px[2], 0]);
    }
}

#[cfg(target_arch = "x86_64")]
mod avx2 {
    use super::*;
    use crate::simd::bilinear::{ROUND, interp_pair_avx2, pack_8_i32_to_u64_avx2, transpose_8_rgb0_i32_avx2};
    use crate::simd::{INV255_HI, INV255_LO, div255_8_avx2_fma, mask_rgb0_to_rgb, pack_16_i32_to_u8_avx2};
    use std::arch::x86_64::*;

    #[target_feature(enable = "avx2")]
    #[inline]
    unsafe fn pair(vp: *const u32, x0: &[u32], wx: &[u32], i: usize, j: usize, vround: __m256i) -> __m256i {
        unsafe { interp_pair_avx2(vp, x0[i] as usize, wx[i] as i32, x0[j] as usize, wx[j] as i32, vround) }
    }

    #[target_feature(enable = "avx2")]
    #[inline]
    unsafe fn hinterp_4(vp: *const u32, x0: &[u32], wx: &[u32], x: usize, vround: __m256i) -> __m128i {
        unsafe {
            pack_16_i32_to_u8_avx2(pair(vp, x0, wx, x, x + 1, vround), pair(vp, x0, wx, x + 2, x + 3, vround))
        }
    }

    #[target_feature(enable = "avx2")]
    #[inline]
    unsafe fn hinterp_8(vp: *const u32, x0: &[u32], wx: &[u32], x: usize, vround: __m256i) -> [__m256i; 3] {
        unsafe {
            let (r, g, b) = transpose_8_rgb0_i32_avx2(
                pair(vp, x0, wx, x, x + 4, vround),
                pair(vp, x0, wx, x + 1, x + 5, vround),
                pair(vp, x0, wx, x + 2, x + 6, vround),
                pair(vp, x0, wx, x + 3, x + 7, vround),
            );
            [r, g, b]
        }
    }

    #[target_feature(enable = "avx2")]
    pub(super) unsafe fn to_rgb(v: &[u32], x0: &[u32], wx: &[u32], out_rgb: &mut [u8]) {
        let (w, vp, op, mut x) = (x0.len(), v.as_ptr(), out_rgb.as_mut_ptr(), 0);
        let (vround, mask) = (_mm256_set1_epi32(ROUND as i32), unsafe { mask_rgb0_to_rgb() });
        while x + 6 <= w {
            // SAFETY: `x + 4 <= w`, every `x0[x] + 1 < v.len() / 4`, and `x * 3 + 16 <= out_rgb.len()`.
            unsafe {
                _mm_storeu_si128(
                    op.add(x * 3) as *mut __m128i,
                    _mm_shuffle_epi8(hinterp_4(vp, x0, wx, x, vround), mask),
                )
            };
            x += 4;
        }
        hinterp_taps_to_rgb_scalar(v, &x0[x..], &wx[x..], &mut out_rgb[x * 3..]);
    }

    #[target_feature(enable = "avx2")]
    pub(super) unsafe fn to_planar_u8(
        v: &[u32],
        x0: &[u32],
        wx: &[u32],
        r: &mut [u8],
        g: &mut [u8],
        b: &mut [u8],
    ) {
        let (w, vp, ptrs, mut x) =
            (x0.len(), v.as_ptr(), [r.as_mut_ptr(), g.as_mut_ptr(), b.as_mut_ptr()], 0);
        let vround = _mm256_set1_epi32(ROUND as i32);
        while x + 8 <= w {
            // SAFETY: `x + 8 <= w` and every `x0[x] + 1 < v.len() / 4`.
            unsafe {
                for (ch, dp) in hinterp_8(vp, x0, wx, x, vround).into_iter().zip(ptrs) {
                    (dp.add(x) as *mut u64).write_unaligned(pack_8_i32_to_u64_avx2(ch, false));
                }
            }
            x += 8;
        }
        to_planar_u8_scalar(v, &x0[x..], &wx[x..], &mut r[x..], &mut g[x..], &mut b[x..]);
    }

    macro_rules! impl_to_planar_f32 {
        (
            $(#[$meta:meta])*
            pub(super) unsafe fn $name:ident($($arg:ident : $arg_ty:ty),*);
            init: $pat:pat = $init:expr;
            conv: |$f:ident| $conv:expr;
            tail_scale: $tail_scale:expr;
        ) => {
            $(#[$meta])*
            pub(super) unsafe fn $name(
                v: &[u32], x0: &[u32], wx: &[u32], $($arg: $arg_ty,)* r: &mut [f32], g: &mut [f32], b: &mut [f32],
            ) {
                let (w, vp, ptrs, mut x) = (x0.len(), v.as_ptr(), [r.as_mut_ptr(), g.as_mut_ptr(), b.as_mut_ptr()], 0);
                let (vround, $pat) = (_mm256_set1_epi32(ROUND as i32), $init);
                while x + 8 <= w {
                    // SAFETY: `x + 8 <= w` and every `x0[x] + 1 < v.len() / 4`.
                    unsafe {
                        for (ch, dp) in hinterp_8(vp, x0, wx, x, vround).into_iter().zip(ptrs) {
                            let $f = _mm256_cvtepi32_ps(ch);
                            _mm256_storeu_ps(dp.add(x), $conv);
                        }
                    }
                    x += 8;
                }
                to_planar_f32_scalar(v, &x0[x..], &wx[x..], $tail_scale, &mut r[x..], &mut g[x..], &mut b[x..]);
            }
        };
    }

    impl_to_planar_f32! {
        #[target_feature(enable = "avx2")]
        pub(super) unsafe fn to_planar_f32_scale(scale: f32);
        init: vscale = _mm256_set1_ps(scale);
        conv: |f| _mm256_mul_ps(f, vscale);
        tail_scale: Some(scale);
    }

    impl_to_planar_f32! {
        #[target_feature(enable = "avx2")]
        pub(super) unsafe fn to_planar_f32_div255();
        init: v255 = _mm256_set1_ps(255.0);
        conv: |f| _mm256_div_ps(f, v255);
        tail_scale: None;
    }

    impl_to_planar_f32! {
        #[target_feature(enable = "avx2", enable = "fma")]
        pub(super) unsafe fn to_planar_f32_div255_fma();
        init: (vhi, vlo) = (_mm256_set1_ps(INV255_HI), _mm256_set1_ps(INV255_LO));
        conv: |f| div255_8_avx2_fma(f, vhi, vlo);
        tail_scale: None;
    }

    #[target_feature(enable = "avx2")]
    pub(super) unsafe fn to_rgb0_u32(v: &[u32], x0: &[u32], wx: &[u32], dst: &mut [u32]) {
        let (w, vp, dp, vround, mut x) =
            (x0.len(), v.as_ptr(), dst.as_mut_ptr(), _mm256_set1_epi32(ROUND as i32), 0);
        // Process 8 pixels per iteration using in-lane `packus_epi32` + `packus_epi16` (zero cross-lane permutes):
        // p04 = [p0 | p4], p15 = [p1 | p5], p26 = [p2 | p6], p37 = [p3 | p7]
        // -> u16_01 = [p0, p1 | p4, p5], u16_23 = [p2, p3 | p6, p7]
        // -> out    = [p0, p1, p2, p3 | p4, p5, p6, p7].
        while x + 8 <= w {
            // SAFETY: `x + 8 <= w` and every `x0[x] + 1 < v.len() / 4`.
            unsafe {
                let p04 = pair(vp, x0, wx, x, x + 4, vround);
                let p15 = pair(vp, x0, wx, x + 1, x + 5, vround);
                let p26 = pair(vp, x0, wx, x + 2, x + 6, vround);
                let p37 = pair(vp, x0, wx, x + 3, x + 7, vround);
                let u16_01 = _mm256_packus_epi32(p04, p15);
                let u16_23 = _mm256_packus_epi32(p26, p37);
                let out = _mm256_packus_epi16(u16_01, u16_23);
                _mm256_storeu_si256(dp.add(x) as *mut __m256i, out);
            }
            x += 8;
        }
        if x + 4 <= w {
            // SAFETY: `x + 4 <= w` and every `x0[x] + 1 < v.len() / 4`.
            unsafe { _mm_storeu_si128(dp.add(x) as *mut __m128i, hinterp_4(vp, x0, wx, x, vround)) };
            x += 4;
        }
        to_rgb0_u32_scalar(v, &x0[x..], &wx[x..], &mut dst[x..]);
    }
}
