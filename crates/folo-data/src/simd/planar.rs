//! Bit-exact AVX2 RGB deinterleaving (`RGB u8` → planar `u8`, planar `f32`, packed `RGB0 u32`), horizontal row flip,
//! mixup blending, and `RGBA`/`L8` → `RGB` decode conversions.

use super::DIV255_LUT;
#[cfg(target_arch = "x86_64")]
use super::{has_avx2, has_avx2_fma};
#[cfg(all(test, target_arch = "x86_64"))]
pub(crate) use avx2::rgb_to_planar_f32_div255_avx2;

/// Converts interleaved RGB `src` (`width * 3` bytes) into planar `r`, `g`, `b`, optionally mirrored (`flip_lr`).
#[inline]
pub(crate) fn rgb_to_planar_u8(src: &[u8], r: &mut [u8], g: &mut [u8], b: &mut [u8], flip_lr: bool) {
    let w = r.len();
    assert!(src.len() == w * 3 && g.len() == w && b.len() == w);
    #[cfg(target_arch = "x86_64")]
    if has_avx2() && w >= 16 {
        // SAFETY: CPU supports AVX2 and slice lengths are asserted to match `w`.
        unsafe { avx2::rgb_to_planar_u8(src, r, g, b, flip_lr) };
        return;
    }
    rgb_to_planar_u8_scalar(src, r, g, b, flip_lr);
}

#[inline]
pub(crate) fn rgb_to_planar_u8_scalar(src: &[u8], r: &mut [u8], g: &mut [u8], b: &mut [u8], flip_lr: bool) {
    let w = r.len();
    for (x, px) in src.as_chunks::<3>().0.iter().enumerate() {
        let d = if flip_lr { w - 1 - x } else { x };
        (r[d], g[d], b[d]) = (px[0], px[1], px[2]);
    }
}

/// Converts interleaved RGB `src` (`width * 3` bytes) into planar `f32` using `v as f32 * scale` (bit-exact IEEE-754).
#[inline]
pub(crate) fn rgb_to_planar_f32_scale(src: &[u8], r: &mut [f32], g: &mut [f32], b: &mut [f32], scale: f32) {
    let w = r.len();
    assert!(src.len() == w * 3 && g.len() == w && b.len() == w);
    #[cfg(target_arch = "x86_64")]
    if has_avx2() && w >= 16 {
        // SAFETY: CPU supports AVX2 and slice lengths are asserted to match `w`.
        unsafe { avx2::rgb_to_planar_f32_scale(src, r, g, b, scale) };
        return;
    }
    rgb_to_planar_f32_scale_scalar(src, r, g, b, scale);
}

#[inline]
pub(crate) fn rgb_to_planar_f32_scale_scalar(
    src: &[u8],
    r: &mut [f32],
    g: &mut [f32],
    b: &mut [f32],
    scale: f32,
) {
    for (x, px) in src.as_chunks::<3>().0.iter().enumerate() {
        (r[x], g[x], b[x]) = (px[0] as f32 * scale, px[1] as f32 * scale, px[2] as f32 * scale);
    }
}

/// Converts interleaved RGB `src` (`width * 3` bytes) into planar `f32` using `v as f32 / 255.0` (bit-exact IEEE-754),
/// optionally mirrored left-to-right (`flip_lr`).
#[inline]
pub(crate) fn rgb_to_planar_f32_div255(
    src: &[u8],
    r: &mut [f32],
    g: &mut [f32],
    b: &mut [f32],
    flip_lr: bool,
) {
    let w = r.len();
    assert!(src.len() == w * 3 && g.len() == w && b.len() == w);
    #[cfg(target_arch = "x86_64")]
    if has_avx2_fma() && w >= 16 {
        // SAFETY: CPU supports AVX2+FMA and slice lengths are asserted to match `w`.
        unsafe { avx2::rgb_to_planar_f32_div255_fma(src, r, g, b, flip_lr) };
        return;
    }
    #[cfg(target_arch = "x86_64")]
    if has_avx2() && w >= 16 {
        // SAFETY: CPU supports AVX2 and slice lengths are asserted to match `w`.
        unsafe { avx2::rgb_to_planar_f32_div255_avx2(src, r, g, b, flip_lr) };
        return;
    }
    rgb_to_planar_f32_div255_scalar(src, r, g, b, flip_lr);
}

#[inline]
pub(crate) fn rgb_to_planar_f32_div255_scalar(
    src: &[u8],
    r: &mut [f32],
    g: &mut [f32],
    b: &mut [f32],
    flip_lr: bool,
) {
    let w = r.len();
    for (x, px) in src.as_chunks::<3>().0.iter().enumerate() {
        let d = if flip_lr { w - 1 - x } else { x };
        (r[d], g[d], b[d]) =
            (DIV255_LUT[px[0] as usize], DIV255_LUT[px[1] as usize], DIV255_LUT[px[2] as usize]);
    }
}

/// Interleaves planar `r`, `g`, `b` into the RGB row `dst` (`width * 3` bytes).
#[inline]
pub(crate) fn planar_to_rgb(r: &[u8], g: &[u8], b: &[u8], dst: &mut [u8]) {
    let w = r.len();
    assert!(dst.len() == w * 3 && g.len() == w && b.len() == w);
    #[cfg(target_arch = "x86_64")]
    let done = if has_avx2() {
        // SAFETY: CPU supports AVX2 and slice lengths are asserted to match `w`.
        unsafe { avx2::planar_to_rgb(r, g, b, dst) }
    } else {
        0
    };
    #[cfg(not(target_arch = "x86_64"))]
    let done = 0;
    for (x, px) in dst.as_chunks_mut::<3>().0.iter_mut().enumerate().skip(done) {
        *px = [r[x], g[x], b[x]];
    }
}

/// `v as f32 / 255.0` of every byte.
#[inline]
pub(crate) fn u8_to_f32_div255(src: &[u8], dst: &mut [f32]) {
    assert_eq!(src.len(), dst.len());
    #[cfg(target_arch = "x86_64")]
    if has_avx2_fma() {
        // SAFETY: CPU supports AVX2+FMA.
        unsafe { avx2::u8_to_f32_div255(src, dst) };
        return;
    }
    u8_to_f32_div255_scalar(src, dst);
}

#[inline]
pub(crate) fn u8_to_f32_div255_scalar(src: &[u8], dst: &mut [f32]) {
    for (d, &s) in dst.iter_mut().zip(src) {
        *d = DIV255_LUT[s as usize];
    }
}

/// Converts interleaved RGB `src` (`width * 3` bytes) into packed `[R, G, B, 0]` `u32` words.
#[inline]
pub(crate) fn rgb_to_rgb0_u32(src: &[u8], dst: &mut [u32]) {
    let w = dst.len();
    assert_eq!(src.len(), w * 3);
    #[cfg(target_arch = "x86_64")]
    if has_avx2() && w >= 6 {
        // SAFETY: CPU supports AVX2 and slice lengths are asserted to match `w`.
        unsafe { avx2::rgb_to_rgb0_u32(src, dst) };
        return;
    }
    rgb_to_rgb0_u32_scalar(src, dst);
}

#[inline]
pub(crate) fn rgb_to_rgb0_u32_scalar(src: &[u8], dst: &mut [u32]) {
    for (d, p) in dst.iter_mut().zip(src.as_chunks::<3>().0) {
        *d = u32::from_le_bytes([p[0], p[1], p[2], 0]);
    }
}

/// Mirrors one row of interleaved RGB pixels (`width * 3` bytes) in place.
#[inline]
pub(crate) fn flip_lr_row(row: &mut [u8]) {
    let w = row.len() / 3;
    #[cfg(target_arch = "x86_64")]
    if has_avx2() && w >= 12 {
        // SAFETY: CPU supports AVX2 and `row.len() >= w * 3`.
        unsafe { avx2::flip_lr_row(row, w) };
        return;
    }
    flip_lr_row_scalar(row, w);
}

#[inline]
pub(crate) fn flip_lr_row_scalar(row: &mut [u8], w: usize) {
    for x in 0..w / 2 {
        let (a, b) = (x * 3, (w - 1 - x) * 3);
        row.swap(a, b);
        row.swap(a + 1, b + 1);
        row.swap(a + 2, b + 2);
    }
}

/// Copies one interleaved RGB row `src` mirrored left-to-right into `dst`.
#[inline]
pub(crate) fn copy_flip_lr_row(src: &[u8], dst: &mut [u8]) {
    let w = src.len() / 3;
    assert!(src.len() == w * 3 && dst.len() == src.len());
    #[cfg(target_arch = "x86_64")]
    if has_avx2() && w >= 6 {
        // SAFETY: CPU supports AVX2 and both slices hold `w * 3` bytes.
        unsafe { avx2::copy_flip_lr_row(src, dst, w) };
        return;
    }
    copy_flip_lr_row_scalar(src, dst, w);
}

#[inline]
pub(crate) fn copy_flip_lr_row_scalar(src: &[u8], dst: &mut [u8], w: usize) {
    for (x, px) in src.as_chunks::<3>().0[..w].iter().enumerate() {
        dst[(w - 1 - x) * 3..][..3].copy_from_slice(px);
    }
}

/// Blends `other` into `dst` in place: `dst[i] = ((dst[i] * wa + other[i] * (256 - wa) + 128) >> 8) as u8`.
#[inline]
pub(crate) fn mixup_blend_u8(dst: &mut [u8], other: &[u8], wa: u32) {
    assert!(dst.len() == other.len() && wa <= 256);
    if wa == 256 {
        return;
    }
    if wa == 0 {
        dst.copy_from_slice(other);
        return;
    }
    #[cfg(target_arch = "x86_64")]
    let done = if has_avx2() && dst.len() >= 32 {
        let (n, dp) = (dst.len(), dst.as_mut_ptr());
        // SAFETY: CPU supports AVX2, lengths are equal, `dp` is valid for reads & writes over `n` bytes.
        unsafe { avx2::mixup_blend_ptrs(dp as *const u8, other.as_ptr(), dp, n, wa) }
    } else {
        0
    };
    #[cfg(not(target_arch = "x86_64"))]
    let done = 0;
    mixup_blend_u8_scalar(&mut dst[done..], &other[done..], wa);
}

#[inline]
pub(crate) fn mixup_blend_u8_scalar(dst: &mut [u8], other: &[u8], wa: u32) {
    let wb = 256 - wa;
    for (a, &b) in dst.iter_mut().zip(other) {
        *a = ((*a as u32 * wa + b as u32 * wb + 128) >> 8) as u8;
    }
}

/// Blends `a` and `b` into `dst` out of place, bit-exact with [`mixup_blend_u8`].
#[inline]
pub(crate) fn mixup_blend_u8_into(a: &[u8], b: &[u8], wa: u32, dst: &mut [u8]) {
    assert!(a.len() == b.len() && dst.len() == a.len() && wa <= 256);
    if wa == 256 {
        dst.copy_from_slice(a);
        return;
    }
    if wa == 0 {
        dst.copy_from_slice(b);
        return;
    }
    #[cfg(target_arch = "x86_64")]
    let done = if has_avx2() && dst.len() >= 32 {
        let n = dst.len();
        // SAFETY: CPU supports AVX2 and slice lengths are asserted equal.
        unsafe { avx2::mixup_blend_ptrs(a.as_ptr(), b.as_ptr(), dst.as_mut_ptr(), n, wa) }
    } else {
        0
    };
    #[cfg(not(target_arch = "x86_64"))]
    let done = 0;
    let wb = 256 - wa;
    for ((d, &va), &vb) in dst[done..].iter_mut().zip(&a[done..]).zip(&b[done..]) {
        *d = ((va as u32 * wa + vb as u32 * wb + 128) >> 8) as u8;
    }
}

/// Strips alpha from interleaved `RGBA` bytes (`n * 4`) into `RGB` bytes (`n * 3`).
///
/// Panics if the slices do not contain the same number of complete pixels.
#[inline]
pub fn rgba_to_rgb(src: &[u8], dst: &mut [u8]) {
    let n = dst.len() / 3;
    assert!(dst.len() == n * 3 && n.checked_mul(4) == Some(src.len()));
    #[cfg(target_arch = "x86_64")]
    if has_avx2() && n >= 6 {
        // SAFETY: CPU supports AVX2 and `src` holds `n * 4` bytes, `dst` holds `n * 3` bytes.
        unsafe { avx2::rgba_to_rgb(src, dst, n) };
        return;
    }
    rgba_to_rgb_scalar(src, dst);
}

#[inline]
pub(crate) fn rgba_to_rgb_scalar(src: &[u8], dst: &mut [u8]) {
    for (d, s) in dst.as_chunks_mut::<3>().0.iter_mut().zip(src.as_chunks::<4>().0) {
        d.copy_from_slice(&s[..3]);
    }
}

/// Expands 8-bit greyscale `src` (`n` bytes) into interleaved `RGB` `dst` (`n * 3` bytes, `[l, l, l]`).
#[inline]
pub(crate) fn luma_to_rgb(src: &[u8], dst: &mut [u8]) {
    assert!(src.len().checked_mul(3) == Some(dst.len()));
    #[cfg(target_arch = "x86_64")]
    if has_avx2() && src.len() >= 16 {
        // SAFETY: CPU supports AVX2 and `dst.len() == src.len() * 3`.
        unsafe { avx2::luma_to_rgb(src, dst) };
        return;
    }
    luma_to_rgb_scalar(src, dst);
}

#[inline]
pub(crate) fn luma_to_rgb_scalar(src: &[u8], dst: &mut [u8]) {
    for (px, &l) in dst.as_chunks_mut::<3>().0.iter_mut().zip(src) {
        *px = [l; 3];
    }
}

#[cfg(target_arch = "x86_64")]
mod avx2 {
    use super::*;
    use crate::simd::{
        INV255_HI, INV255_LO, div255_8_avx2_fma, mask_rev16, mask_rgb_to_rgb0, mask_rgb0_to_rgb,
        store_luma16_as_rgb_avx2,
    };
    use std::arch::x86_64::*;

    #[target_feature(enable = "avx2")]
    #[inline]
    unsafe fn deint_masks() -> [[__m128i; 3]; 3] {
        [
            [
                _mm_setr_epi8(0, 3, 6, 9, 12, 15, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1),
                _mm_setr_epi8(-1, -1, -1, -1, -1, -1, 2, 5, 8, 11, 14, -1, -1, -1, -1, -1),
                _mm_setr_epi8(-1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, 1, 4, 7, 10, 13),
            ],
            [
                _mm_setr_epi8(1, 4, 7, 10, 13, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1),
                _mm_setr_epi8(-1, -1, -1, -1, -1, 0, 3, 6, 9, 12, 15, -1, -1, -1, -1, -1),
                _mm_setr_epi8(-1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, 2, 5, 8, 11, 14),
            ],
            [
                _mm_setr_epi8(2, 5, 8, 11, 14, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1),
                _mm_setr_epi8(-1, -1, -1, -1, -1, 1, 4, 7, 10, 13, -1, -1, -1, -1, -1, -1),
                _mm_setr_epi8(-1, -1, -1, -1, -1, -1, -1, -1, -1, -1, 0, 3, 6, 9, 12, 15),
            ],
        ]
    }

    /// Deinterleaves 16 RGB pixels (48 bytes at `src`) into `(R, G, B)`.
    /// # Safety
    /// `src` must point to at least 48 readable bytes and CPU must support AVX2.
    #[target_feature(enable = "avx2")]
    #[inline]
    unsafe fn deinterleave_rgb16_avx2(src: *const u8) -> (__m128i, __m128i, __m128i) {
        let (c0, c1, c2) = unsafe {
            (
                _mm_loadu_si128(src as *const __m128i),
                _mm_loadu_si128(src.add(16) as *const __m128i),
                _mm_loadu_si128(src.add(32) as *const __m128i),
            )
        };
        let [mr, mg, mb] = unsafe { deint_masks() };
        macro_rules! ch {
            ($m:expr) => {
                _mm_or_si128(
                    _mm_or_si128(_mm_shuffle_epi8(c0, $m[0]), _mm_shuffle_epi8(c1, $m[1])),
                    _mm_shuffle_epi8(c2, $m[2]),
                )
            };
        }
        (ch!(mr), ch!(mg), ch!(mb))
    }

    /// Interleaves three 16-byte channel vectors `(R, G, B)` into 48 RGB bytes at `dst`.
    /// # Safety
    /// `dst` must point to at least 48 writable bytes and CPU must support AVX2.
    #[target_feature(enable = "avx2")]
    #[inline]
    unsafe fn interleave_rgb16_avx2(r: __m128i, g: __m128i, b: __m128i, dst: *mut u8) {
        let m = [
            [
                _mm_setr_epi8(0, -1, -1, 1, -1, -1, 2, -1, -1, 3, -1, -1, 4, -1, -1, 5),
                _mm_setr_epi8(-1, 0, -1, -1, 1, -1, -1, 2, -1, -1, 3, -1, -1, 4, -1, -1),
                _mm_setr_epi8(-1, -1, 0, -1, -1, 1, -1, -1, 2, -1, -1, 3, -1, -1, 4, -1),
            ],
            [
                _mm_setr_epi8(-1, -1, 6, -1, -1, 7, -1, -1, 8, -1, -1, 9, -1, -1, 10, -1),
                _mm_setr_epi8(5, -1, -1, 6, -1, -1, 7, -1, -1, 8, -1, -1, 9, -1, -1, 10),
                _mm_setr_epi8(-1, 5, -1, -1, 6, -1, -1, 7, -1, -1, 8, -1, -1, 9, -1, -1),
            ],
            [
                _mm_setr_epi8(-1, 11, -1, -1, 12, -1, -1, 13, -1, -1, 14, -1, -1, 15, -1, -1),
                _mm_setr_epi8(-1, -1, 11, -1, -1, 12, -1, -1, 13, -1, -1, 14, -1, -1, 15, -1),
                _mm_setr_epi8(10, -1, -1, 11, -1, -1, 12, -1, -1, 13, -1, -1, 14, -1, -1, 15),
            ],
        ];
        for (i, [mr, mg, mb]) in m.into_iter().enumerate() {
            let o = _mm_or_si128(
                _mm_or_si128(_mm_shuffle_epi8(r, mr), _mm_shuffle_epi8(g, mg)),
                _mm_shuffle_epi8(b, mb),
            );
            unsafe { _mm_storeu_si128(dst.add(i * 16) as *mut __m128i, o) };
        }
    }

    /// Interleaves whole groups of 16 pixels and returns how many pixels that was.
    #[target_feature(enable = "avx2")]
    pub(super) unsafe fn planar_to_rgb(r: &[u8], g: &[u8], b: &[u8], dst: &mut [u8]) -> usize {
        let (w, dp, mut x) = (r.len(), dst.as_mut_ptr(), 0);
        while x + 16 <= w {
            // SAFETY: `x + 16 <= w`, so 16 bytes are readable in each plane and 48 writable at `dp + x * 3`.
            unsafe {
                let load = |p: &[u8]| _mm_loadu_si128(p.as_ptr().add(x) as *const __m128i);
                interleave_rgb16_avx2(load(r), load(g), load(b), dp.add(x * 3));
            }
            x += 16;
        }
        x
    }

    #[target_feature(enable = "avx2", enable = "fma")]
    pub(super) fn u8_to_f32_div255(src: &[u8], dst: &mut [f32]) {
        // Written per element: with these features on, the compiler turns it into 8-wide FMAs.
        for (d, &s) in dst.iter_mut().zip(src) {
            let f = s as f32;
            *d = f.mul_add(INV255_HI, f * INV255_LO);
        }
    }

    #[target_feature(enable = "avx2")]
    #[inline]
    unsafe fn deinterleave_rgb32(src: *const u8) -> (__m256i, __m256i, __m256i) {
        let (a, b, c) = unsafe {
            (
                _mm256_loadu_si256(src as *const __m256i),
                _mm256_loadu_si256(src.add(32) as *const __m256i),
                _mm256_loadu_si256(src.add(64) as *const __m256i),
            )
        };
        let (c0, c1, c2) = (
            _mm256_permute2x128_si256::<0x30>(a, b),
            _mm256_permute2x128_si256::<0x21>(a, c),
            _mm256_permute2x128_si256::<0x30>(b, c),
        );
        let [mr, mg, mb] = unsafe { deint_masks() };
        macro_rules! ch {
            ($m:expr) => {
                _mm256_or_si256(
                    _mm256_or_si256(
                        _mm256_shuffle_epi8(c0, _mm256_broadcastsi128_si256($m[0])),
                        _mm256_shuffle_epi8(c1, _mm256_broadcastsi128_si256($m[1])),
                    ),
                    _mm256_shuffle_epi8(c2, _mm256_broadcastsi128_si256($m[2])),
                )
            };
        }
        (ch!(mr), ch!(mg), ch!(mb))
    }

    #[target_feature(enable = "avx2")]
    #[inline]
    unsafe fn rev32(v: __m256i, rev16_256: __m256i) -> __m256i {
        _mm256_shuffle_epi8(_mm256_permute2x128_si256::<0x01>(v, v), rev16_256)
    }

    macro_rules! impl_rgb_to_planar {
        (
            $(#[$meta:meta])*
            $vis:vis unsafe fn $name:ident($t:ty $(, $arg:ident : $arg_ty:ty)*);
            flip: $flip:expr;
            init: $init_pat:pat = $init:expr;
            store32: |$dp32:ident, $v32:ident| $store32:expr;
            store16: |$dp16:ident, $v16:ident| $store16:expr;
            tail: |$src:ident, $tr:ident, $tg:ident, $tb:ident| $tail:expr;
        ) => {
            $(#[$meta])*
            $vis unsafe fn $name(src: &[u8], r: &mut [$t], g: &mut [$t], b: &mut [$t] $(, $arg: $arg_ty)*) {
                let (w, sp, rp, gp, bp) = (r.len(), src.as_ptr(), r.as_mut_ptr(), g.as_mut_ptr(), b.as_mut_ptr());
                let $init_pat = $init;
                let rev16 = unsafe { mask_rev16() };
                let rev16_256 = _mm256_broadcastsi128_si256(rev16);
                let mut x = 0usize;
                while x + 32 <= w {
                    // SAFETY: `x + 32 <= w`, so 96 bytes readable from `sp` and 32 elements writable at `dst_x`.
                    let (mut vr, mut vg, mut vb) = unsafe { deinterleave_rgb32(sp.add(x * 3)) };
                    let dst_x = if $flip {
                        (vr, vg, vb) = unsafe { (rev32(vr, rev16_256), rev32(vg, rev16_256), rev32(vb, rev16_256)) };
                        w - x - 32
                    } else {
                        x
                    };
                    for ($v32, dp) in [(vr, rp), (vg, gp), (vb, bp)] {
                        let $dp32 = unsafe { dp.add(dst_x) };
                        $store32;
                    }
                    x += 32;
                }
                while x + 16 <= w {
                    // SAFETY: `x + 16 <= w`, so 48 bytes readable from `sp` and 16 elements writable at `dst_x`.
                    let (mut vr, mut vg, mut vb) = unsafe { deinterleave_rgb16_avx2(sp.add(x * 3)) };
                    let dst_x = if $flip {
                        (vr, vg, vb) = (_mm_shuffle_epi8(vr, rev16), _mm_shuffle_epi8(vg, rev16), _mm_shuffle_epi8(vb, rev16));
                        w - x - 16
                    } else {
                        x
                    };
                    for ($v16, dp) in [(vr, rp), (vg, gp), (vb, bp)] {
                        let $dp16 = unsafe { dp.add(dst_x) };
                        $store16;
                    }
                    x += 16;
                }
                if x < w {
                    let rng = if $flip { 0..w - x } else { x..w };
                    let ($src, $tr, $tg, $tb) = (&src[x * 3..], &mut r[rng.clone()], &mut g[rng.clone()], &mut b[rng]);
                    $tail;
                }
            }
        };
    }

    macro_rules! store_f32_16 {
        ($dp:expr, $v:expr, |$f:ident| $conv:expr) => {{
            let $f = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32($v));
            unsafe { _mm256_storeu_ps($dp, $conv) };
            let $f = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128::<8>($v)));
            unsafe { _mm256_storeu_ps($dp.add(8), $conv) };
        }};
    }

    impl_rgb_to_planar! {
        #[target_feature(enable = "avx2")]
        pub(super) unsafe fn rgb_to_planar_u8(u8, flip_lr: bool);
        flip: flip_lr;
        init: () = ();
        store32: |dp, v| unsafe { _mm256_storeu_si256(dp as *mut __m256i, v) };
        store16: |dp, v| unsafe { _mm_storeu_si128(dp as *mut __m128i, v) };
        tail: |s, tr, tg, tb| rgb_to_planar_u8_scalar(s, tr, tg, tb, flip_lr);
    }

    macro_rules! impl_rgb_to_planar_f32 {
        (
            $(#[$meta:meta])*
            $vis:vis unsafe fn $name:ident($($arg:ident : $arg_ty:ty),*);
            flip: $flip:expr;
            init: $init_pat:pat = $init:expr;
            conv: |$f:ident| $conv:expr;
            tail: |$src:ident, $tr:ident, $tg:ident, $tb:ident| $tail:expr;
        ) => {
            impl_rgb_to_planar! {
                $(#[$meta])*
                $vis unsafe fn $name(f32 $(, $arg: $arg_ty)*);
                flip: $flip;
                init: $init_pat = $init;
                store32: |dp, v| {
                    store_f32_16!(dp, _mm256_castsi256_si128(v), |$f| $conv);
                    store_f32_16!(dp.add(16), _mm256_extracti128_si256::<1>(v), |$f| $conv);
                };
                store16: |dp, v| store_f32_16!(dp, v, |$f| $conv);
                tail: |$src, $tr, $tg, $tb| $tail;
            }
        };
    }

    impl_rgb_to_planar_f32! {
        #[target_feature(enable = "avx2")]
        pub(super) unsafe fn rgb_to_planar_f32_scale(scale: f32);
        flip: false;
        init: vscale = _mm256_set1_ps(scale);
        conv: |f| _mm256_mul_ps(f, vscale);
        tail: |s, tr, tg, tb| rgb_to_planar_f32_scale_scalar(s, tr, tg, tb, scale);
    }

    impl_rgb_to_planar_f32! {
        #[target_feature(enable = "avx2", enable = "fma")]
        pub(super) unsafe fn rgb_to_planar_f32_div255_fma(flip_lr: bool);
        flip: flip_lr;
        init: (vhi, vlo) = (_mm256_set1_ps(INV255_HI), _mm256_set1_ps(INV255_LO));
        conv: |f| div255_8_avx2_fma(f, vhi, vlo);
        tail: |s, tr, tg, tb| rgb_to_planar_f32_div255_scalar(s, tr, tg, tb, flip_lr);
    }

    impl_rgb_to_planar_f32! {
        #[target_feature(enable = "avx2")]
        pub(crate) unsafe fn rgb_to_planar_f32_div255_avx2(flip_lr: bool);
        flip: flip_lr;
        init: v255 = _mm256_set1_ps(255.0);
        conv: |f| _mm256_div_ps(f, v255);
        tail: |s, tr, tg, tb| rgb_to_planar_f32_div255_scalar(s, tr, tg, tb, flip_lr);
    }

    #[target_feature(enable = "avx2")]
    pub(super) unsafe fn rgb_to_rgb0_u32(src: &[u8], dst: &mut [u32]) {
        let (w, sp, dp, mask, mut x) =
            (dst.len(), src.as_ptr(), dst.as_mut_ptr(), unsafe { mask_rgb_to_rgb0() }, 0);
        while x + 6 <= w {
            // SAFETY: `x * 3 + 16 <= src.len()` and `x + 4 <= dst.len()`.
            unsafe {
                _mm_storeu_si128(
                    dp.add(x) as *mut __m128i,
                    _mm_shuffle_epi8(_mm_loadu_si128(sp.add(x * 3) as *const __m128i), mask),
                )
            };
            x += 4;
        }
        rgb_to_rgb0_u32_scalar(&src[x * 3..], &mut dst[x..]);
    }

    #[target_feature(enable = "avx2")]
    #[inline]
    unsafe fn load_rev16_rgb(p: *const u8) -> [__m128i; 3] {
        let (v0, v1, v2) = unsafe {
            (
                _mm_loadu_si128(p as *const __m128i),
                _mm_loadu_si128(p.add(16) as *const __m128i),
                _mm_loadu_si128(p.add(32) as *const __m128i),
            )
        };
        let m0_v2 = _mm_setr_epi8(13, 14, 15, 10, 11, 12, 7, 8, 9, 4, 5, 6, 1, 2, 3, -1);
        let m0_v1 = _mm_setr_epi8(-1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, 14);
        let m1_v1 = _mm_setr_epi8(15, -1, 11, 12, 13, 8, 9, 10, 5, 6, 7, 2, 3, 4, -1, 0);
        let m1_v02 = _mm_setr_epi8(-1, 1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, 0, -1);
        let m2_v1 = _mm_setr_epi8(1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1);
        let m2_v0 = _mm_setr_epi8(-1, 12, 13, 14, 9, 10, 11, 6, 7, 8, 3, 4, 5, 0, 1, 2);
        [
            _mm_or_si128(_mm_shuffle_epi8(v2, m0_v2), _mm_shuffle_epi8(v1, m0_v1)),
            _mm_or_si128(
                _mm_shuffle_epi8(v1, m1_v1),
                _mm_shuffle_epi8(_mm_alignr_epi8::<15>(v2, v0), m1_v02),
            ),
            _mm_or_si128(_mm_shuffle_epi8(v1, m2_v1), _mm_shuffle_epi8(v0, m2_v0)),
        ]
    }

    #[target_feature(enable = "avx2")]
    #[inline]
    unsafe fn store_3x16(p: *mut u8, v: [__m128i; 3]) {
        for (i, x) in v.into_iter().enumerate() {
            unsafe { _mm_storeu_si128(p.add(i * 16) as *mut __m128i, x) };
        }
    }

    #[target_feature(enable = "avx2")]
    #[inline]
    unsafe fn store_12(p: *mut u8, v: __m128i) {
        unsafe {
            (p as *mut i64).write_unaligned(_mm_cvtsi128_si64(v));
            (p.add(8) as *mut i32).write_unaligned(_mm_extract_epi32::<2>(v));
        }
    }

    #[target_feature(enable = "avx2")]
    pub(super) unsafe fn flip_lr_row(row: &mut [u8], w: usize) {
        let (p, half, mut x) = (row.as_mut_ptr(), w / 2, 0);
        while x + 16 <= half {
            let (left, right) = (x * 3, (w - 16 - x) * 3);
            // SAFETY: `x + 16 <= half`, so `[left..left+48)` and `[right..right+48)` are disjoint and within `w * 3`.
            unsafe {
                let (rl, rr) = (load_rev16_rgb(p.add(left)), load_rev16_rgb(p.add(right)));
                store_3x16(p.add(left), rr);
                store_3x16(p.add(right), rl);
            }
            x += 16;
        }
        let rev4 = _mm_setr_epi8(9, 10, 11, 6, 7, 8, 3, 4, 5, 0, 1, 2, -1, -1, -1, -1);
        while x < 2.min(half) {
            let (a, b) = (x * 3, (w - 1 - x) * 3);
            for k in 0..3 {
                row.swap(a + k, b + k);
            }
            x += 1;
        }
        let p = row.as_mut_ptr();
        while x + 4 <= half {
            let (left, right) = (x * 3, (w - 4 - x) * 3);
            // SAFETY: `x >= 2` so `right + 16 <= w * 3`; `x + 4 <= half` so 12-byte ranges are disjoint.
            unsafe {
                let vl = _mm_shuffle_epi8(_mm_loadu_si128(p.add(left) as *const __m128i), rev4);
                let vr = _mm_shuffle_epi8(_mm_loadu_si128(p.add(right) as *const __m128i), rev4);
                store_12(p.add(left), vr);
                store_12(p.add(right), vl);
            }
            x += 4;
        }
        if x < half {
            flip_lr_row_scalar(&mut row[x * 3..(w - x) * 3], w - 2 * x);
        }
    }

    #[target_feature(enable = "avx2")]
    pub(super) unsafe fn copy_flip_lr_row(src: &[u8], dst: &mut [u8], w: usize) {
        let (sp, dp, mut x) = (src.as_ptr(), dst.as_mut_ptr(), 0);
        while x + 16 <= w {
            // SAFETY: `x + 16 <= w`, so 48 bytes readable at `sp + x * 3` and writable at `dp + (w - x - 16) * 3`.
            unsafe { store_3x16(dp.add((w - x - 16) * 3), load_rev16_rgb(sp.add(x * 3))) };
            x += 16;
        }
        let rev4 = _mm_setr_epi8(9, 10, 11, 6, 7, 8, 3, 4, 5, 0, 1, 2, -1, -1, -1, -1);
        while x + 6 <= w {
            // SAFETY: `x * 3 + 16 <= src.len()` and `(w - x - 4) * 3 + 12 <= dst.len()`.
            unsafe {
                let v = _mm_shuffle_epi8(_mm_loadu_si128(sp.add(x * 3) as *const __m128i), rev4);
                store_12(dp.add((w - x - 4) * 3), v);
            }
            x += 4;
        }
        if x < w {
            copy_flip_lr_row_scalar(&src[x * 3..], &mut dst[..(w - x) * 3], w - x);
        }
    }

    #[target_feature(enable = "avx2")]
    pub(super) unsafe fn mixup_blend_ptrs(
        ap: *const u8,
        bp: *const u8,
        dp: *mut u8,
        n: usize,
        wa: u32,
    ) -> usize {
        let (vwa, vwb, v128) =
            (_mm256_set1_epi16(wa as i16), _mm256_set1_epi16((256 - wa) as i16), _mm256_set1_epi16(128));
        let mut i = 0usize;
        while i + 32 <= n {
            // SAFETY: `i + 32 <= n`; `a * wa + b * wb + 128 <= 65408 <= u16::MAX`.
            unsafe {
                macro_rules! blend16 {
                    ($off:expr) => {{
                        let va = _mm256_cvtepu8_epi16(_mm_loadu_si128(ap.add($off) as *const __m128i));
                        let vb = _mm256_cvtepu8_epi16(_mm_loadu_si128(bp.add($off) as *const __m128i));
                        _mm256_srli_epi16::<8>(_mm256_add_epi16(
                            _mm256_add_epi16(_mm256_mullo_epi16(va, vwa), _mm256_mullo_epi16(vb, vwb)),
                            v128,
                        ))
                    }};
                }
                let packed =
                    _mm256_permute4x64_epi64::<0xD8>(_mm256_packus_epi16(blend16!(i), blend16!(i + 16)));
                _mm256_storeu_si256(dp.add(i) as *mut __m256i, packed);
            }
            i += 32;
        }
        i
    }

    #[target_feature(enable = "avx2")]
    pub(super) unsafe fn rgba_to_rgb(src: &[u8], dst: &mut [u8], n: usize) {
        let (sp, dp, mask, mut i) = (src.as_ptr(), dst.as_mut_ptr(), unsafe { mask_rgb0_to_rgb() }, 0);
        while i + 6 <= n {
            // SAFETY: `i * 4 + 16 <= src.len()` and `i * 3 + 16 <= dst.len()`.
            unsafe {
                _mm_storeu_si128(
                    dp.add(i * 3) as *mut __m128i,
                    _mm_shuffle_epi8(_mm_loadu_si128(sp.add(i * 4) as *const __m128i), mask),
                )
            };
            i += 4;
        }
        rgba_to_rgb_scalar(&src[i * 4..], &mut dst[i * 3..]);
    }

    #[target_feature(enable = "avx2")]
    pub(super) unsafe fn luma_to_rgb(src: &[u8], dst: &mut [u8]) {
        let (n, sp, dp, mut i) = (src.len(), src.as_ptr(), dst.as_mut_ptr(), 0);
        while i + 16 <= n {
            // SAFETY: `i + 16 <= src.len()` and `(i + 16) * 3 <= dst.len()`.
            unsafe { store_luma16_as_rgb_avx2(_mm_loadu_si128(sp.add(i) as *const __m128i), dp.add(i * 3)) };
            i += 16;
        }
        luma_to_rgb_scalar(&src[i..], &mut dst[i * 3..]);
    }
}
