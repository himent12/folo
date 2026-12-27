//! Pixel blending on 8-bit gamma-space channels (`0x00RRGGBB`, 16-bit fixed-point alpha) and
//! SIMD-accelerated span fills/copies (`fill_span`, `fill_rect`, `copy_rgb_span`).

use super::{Target, items::IRect};
use crate::{Hsla, Rgba};

/// One in the 16-bit fixed point alphas use.
pub(crate) const ONE: u32 = 1 << 16;

#[inline]
pub(crate) fn rgba(color: Hsla) -> [f32; 4] {
    let c = Rgba::from(color);
    [c.r, c.g, c.b, c.a]
}

/// `saturate` (NaN becomes 0, matching UNORM conversion).
#[inline(always)]
pub(crate) fn sat(v: f32) -> f32 {
    if v > 0. { v.min(1.) } else { 0. }
}

#[cfg(test)]
#[inline(always)]
pub(crate) fn unorm(v: f32) -> u32 {
    (sat(v) * 255. + 0.5) as u32
}

#[inline(always)]
pub(crate) fn alpha16(a: f32) -> u32 {
    (sat(a) * ONE as f32 + 0.5) as u32
}

#[inline(always)]
pub(crate) fn pack(r: u32, g: u32, b: u32) -> u32 {
    r << 16 | g << 8 | b
}

/// A constant source colour: premultiplied channels (`c * a * 255`, 16 fractional bits) and `1 - a`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Src {
    pub r: u32,
    pub g: u32,
    pub b: u32,
    pub inv: u32,
    pub packed: u32,
}

impl Src {
    pub const NOOP: Src = Src { r: 0, g: 0, b: 0, inv: ONE, packed: 0 };

    #[inline]
    pub fn new(c: [f32; 4]) -> Self {
        let a = sat(c[3]);
        let k = a * 255. * ONE as f32;
        let (r, g, b) =
            ((sat(c[0]) * k + 0.5) as u32, (sat(c[1]) * k + 0.5) as u32, (sat(c[2]) * k + 0.5) as u32);
        let inv = ONE - alpha16(a);
        let h = ONE / 2;
        Self { r, g, b, inv, packed: pack((r + h) >> 16, (g + h) >> 16, (b + h) >> 16) }
    }

    #[inline]
    pub fn is_noop(&self) -> bool {
        self.inv == ONE
    }

    /// Exact `Src` equivalent of `tint.over(dst, a)` for any `a <= ONE`.
    #[inline(always)]
    pub fn from_tint_alpha(tint: &Tint, a: u32) -> Self {
        debug_assert!(a <= ONE);
        if a >= ONE {
            Self { r: tint.r << 8, g: tint.g << 8, b: tint.b << 8, inv: 0, packed: tint.packed }
        } else if a == 0 {
            Self::NOOP
        } else {
            Self {
                r: (tint.r * a) >> 8,
                g: (tint.g * a) >> 8,
                b: (tint.b * a) >> 8,
                inv: ONE - a,
                packed: tint.packed,
            }
        }
    }

    #[inline(always)]
    pub fn over(&self, dst: u32) -> u32 {
        if self.inv == 0 {
            return self.packed;
        }
        let h = ONE / 2;
        let r = (self.r + ((dst >> 16) & 0xff) * self.inv + h) >> 16;
        let g = (self.g + ((dst >> 8) & 0xff) * self.inv + h) >> 16;
        let b = (self.b + (dst & 0xff) * self.inv + h) >> 16;
        pack(r, g, b)
    }

    #[cfg(any(target_arch = "x86_64", all(target_arch = "aarch64", target_endian = "little")))]
    #[inline(always)]
    fn fits_simd(&self) -> bool {
        self.inv < ONE
            && self.r.max(self.g).max(self.b).saturating_add(255 * self.inv).saturating_add(ONE / 2)
                < (256 << 16)
    }
}

/// Draws `src` over every pixel of `span`.
#[inline]
pub(crate) fn fill_span(span: &mut [u32], src: &Src) {
    if src.inv == 0 {
        span.fill(src.packed);
    } else if !src.is_noop() {
        #[cfg(any(target_arch = "x86_64", all(target_arch = "aarch64", target_endian = "little")))]
        if span.len() >= 4 && src.fits_simd() {
            let (chunks, tail) = span.as_chunks_mut::<4>();
            // SAFETY: SSE2 on x86_64 / NEON on little-endian aarch64 are baseline; `fits_simd`
            // guarantees `src.inv <= u16::MAX` and all channels stay in `0..=255` (bit-exact).
            unsafe {
                #[cfg(target_arch = "x86_64")]
                fill_span_sse2(chunks, src);
                #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
                fill_span_neon(chunks, src);
            }
            for p in tail {
                *p = src.over(*p);
            }
            return;
        }
        for p in span {
            *p = src.over(*p);
        }
    }
}

/// Fills rectangle `r` in `t` with `src`.
pub(crate) fn fill_rect(t: &mut Target, src: &Src, r: IRect) {
    if src.inv == 0 {
        for y in r.y0..r.y1 {
            t.row(y, r.x0, r.x1).fill(src.packed);
        }
    } else if !src.is_noop() {
        for y in r.y0..r.y1 {
            fill_span(t.row(y, r.x0, r.x1), src);
        }
    }
}

#[cfg(all(target_arch = "aarch64", target_endian = "little"))]
#[target_feature(enable = "neon")]
unsafe fn fill_span_neon(chunks: &mut [[u32; 4]], src: &Src) {
    use std::arch::aarch64::*;

    let h = ONE / 2;
    let bias_arr = [src.b + h, src.g + h, src.r + h, 0u32];
    // SAFETY: `bias_arr` holds 4 contiguous `u32` lanes.
    let src_bias = unsafe { vld1q_u32(bias_arr.as_ptr()) };
    let inv16 = vdup_n_u16(src.inv as u16);
    let rgb_mask = vreinterpretq_u8_u32(vdupq_n_u32(0x00ff_ffff));

    for chunk in chunks {
        let ptr = chunk.as_mut_ptr().cast::<u8>();
        // SAFETY: `chunk` is `&mut [u32; 4]` (16 bytes), valid for 128-bit load/store.
        let px = vandq_u8(unsafe { vld1q_u8(ptr) }, rgb_mask);
        let blend_pair = |half| {
            let d = vmovl_u8(half);
            let p0 = vshrn_n_u32::<16>(vmlal_u16(src_bias, vget_low_u16(d), inv16));
            let p1 = vshrn_n_u32::<16>(vmlal_u16(src_bias, vget_high_u16(d), inv16));
            vmovn_u16(vcombine_u16(p0, p1))
        };
        let out = vcombine_u8(blend_pair(vget_low_u8(px)), blend_pair(vget_high_u8(px)));
        // SAFETY: `ptr` points to 16 writable bytes of `chunk`.
        unsafe { vst1q_u8(ptr, out) };
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse2")]
unsafe fn fill_span_sse2(chunks: &mut [[u32; 4]], src: &Src) {
    use std::arch::x86_64::*;

    let h = ONE / 2;
    let (rb, gb, bb) = (src.r + h, src.g + h, src.b + h);
    let zero = _mm_setzero_si128();
    let rgb_mask = _mm_set1_epi32(0x00ff_ffff);
    let inv16 = _mm_set1_epi16(src.inv as i16);
    let sign_bit = _mm_set1_epi16(i16::MIN);
    let src_lo = _mm_setr_epi16(bb as i16, gb as i16, rb as i16, 0, bb as i16, gb as i16, rb as i16, 0);
    let (rh, gh, bh) = ((rb >> 16) as i16, (gb >> 16) as i16, (bb >> 16) as i16);
    let src_hi = _mm_setr_epi16(bh, gh, rh, 0, bh, gh, rh, 0);
    let src_lo_bias = _mm_xor_si128(src_lo, sign_bit);
    let blend_pair = |d| {
        let sum = _mm_add_epi16(_mm_mullo_epi16(d, inv16), src_lo);
        let carry = _mm_cmplt_epi16(_mm_xor_si128(sum, sign_bit), src_lo_bias);
        _mm_sub_epi16(_mm_add_epi16(_mm_mulhi_epu16(d, inv16), src_hi), carry)
    };

    for chunk in chunks {
        let ptr = chunk.as_mut_ptr().cast::<__m128i>();
        // SAFETY: `chunk` is 16 bytes, valid for unaligned 128-bit load/store.
        let px = _mm_and_si128(unsafe { _mm_loadu_si128(ptr) }, rgb_mask);
        let out = _mm_packus_epi16(
            blend_pair(_mm_unpacklo_epi8(px, zero)),
            blend_pair(_mm_unpackhi_epi8(px, zero)),
        );
        // SAFETY: `ptr` points to 16 writable bytes of `chunk`.
        unsafe { _mm_storeu_si128(ptr, out) };
    }
}

/// Copies `0xAARRGGBB` pixels from `src` into `dst` as `0x00RRGGBB`, masking off the alpha byte.
#[inline]
pub(crate) fn copy_rgb_span(dst: &mut [u32], src: &[u32]) {
    debug_assert_eq!(dst.len(), src.len());
    #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
    if dst.len() >= 4 {
        let (dst_chunks, dst_tail) = dst.as_chunks_mut::<4>();
        let (src_chunks, src_tail) = src.as_chunks::<4>();
        // SAFETY: SSE2 on x86_64 / NEON on aarch64 are baseline; chunks have equal length.
        unsafe {
            #[cfg(target_arch = "x86_64")]
            copy_rgb_span_sse2(dst_chunks, src_chunks);
            #[cfg(target_arch = "aarch64")]
            copy_rgb_span_neon(dst_chunks, src_chunks);
        }
        for (p, &s) in dst_tail.iter_mut().zip(src_tail) {
            *p = s & 0x00ff_ffff;
        }
        return;
    }
    for (p, &s) in dst.iter_mut().zip(src) {
        *p = s & 0x00ff_ffff;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse2")]
unsafe fn copy_rgb_span_sse2(dst: &mut [[u32; 4]], src: &[[u32; 4]]) {
    use std::arch::x86_64::*;
    let rgb_mask = _mm_set1_epi32(0x00ff_ffff);
    for (d, s) in dst.iter_mut().zip(src) {
        // SAFETY: `s` and `d` are 16-byte `[u32; 4]` arrays valid for unaligned 128-bit load/store.
        let v = unsafe { _mm_loadu_si128(s.as_ptr().cast::<__m128i>()) };
        unsafe { _mm_storeu_si128(d.as_mut_ptr().cast::<__m128i>(), _mm_and_si128(v, rgb_mask)) };
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn copy_rgb_span_neon(dst: &mut [[u32; 4]], src: &[[u32; 4]]) {
    use std::arch::aarch64::*;
    let rgb_mask = vdupq_n_u32(0x00ff_ffff);
    for (d, s) in dst.iter_mut().zip(src) {
        // SAFETY: `s` and `d` are 16-byte `[u32; 4]` arrays valid for 128-bit load/store.
        let v = unsafe { vld1q_u32(s.as_ptr()) };
        unsafe { vst1q_u32(d.as_mut_ptr(), vandq_u32(v, rgb_mask)) };
    }
}

/// Copies or blends premultiplied `0xAARRGGBB` pixels from `src` over `dst` at full opacity (`ONE`),
/// taking a SIMD RGB copy fast path on 4-pixel all-opaque chunks and skipping all-transparent chunks.
#[inline]
pub(crate) fn blend_pm8_opaque_span(dst: &mut [u32], src: &[u32]) {
    debug_assert_eq!(dst.len(), src.len());
    let (dst_chunks, dst_tail) = dst.as_chunks_mut::<4>();
    let (src_chunks, src_tail) = src.as_chunks::<4>();
    #[cfg(target_arch = "x86_64")]
    if !dst_chunks.is_empty() {
        // SAFETY: SSE2 is baseline on x86_64 and chunk slices have equal length.
        unsafe { blend_pm8_opaque_chunks_sse2(dst_chunks, src_chunks) };
    }
    #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
    if !dst_chunks.is_empty() {
        // SAFETY: NEON is baseline on aarch64 and chunk slices have equal length.
        unsafe { blend_pm8_opaque_chunks_neon(dst_chunks, src_chunks) };
    }
    #[cfg(not(any(target_arch = "x86_64", all(target_arch = "aarch64", target_endian = "little"))))]
    for (d, s) in dst_chunks.iter_mut().zip(src_chunks) {
        if ((s[0] & s[1] & s[2] & s[3]) >> 24) == 255 {
            for i in 0..4 {
                d[i] = s[i] & 0x00ff_ffff;
            }
        } else if ((s[0] | s[1] | s[2] | s[3]) >> 24) != 0 {
            for i in 0..4 {
                let px = s[i];
                let a = px >> 24;
                if a != 0 {
                    d[i] = over_pm8(d[i], a, (px >> 16) & 0xff, (px >> 8) & 0xff, px & 0xff, ONE);
                }
            }
        }
    }
    for (p, &s) in dst_tail.iter_mut().zip(src_tail) {
        let a = s >> 24;
        if a == 255 {
            *p = s & 0x00ff_ffff;
        } else if a != 0 {
            *p = over_pm8(*p, a, (s >> 16) & 0xff, (s >> 8) & 0xff, s & 0xff, ONE);
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse2")]
unsafe fn blend_pm8_opaque_chunks_sse2(dst: &mut [[u32; 4]], src: &[[u32; 4]]) {
    use std::arch::x86_64::*;
    let rgb_mask = _mm_set1_epi32(0x00ff_ffff);
    for (d, s) in dst.iter_mut().zip(src) {
        if ((s[0] & s[1] & s[2] & s[3]) >> 24) == 255 {
            // SAFETY: `s` and `d` are 16-byte `[u32; 4]` arrays valid for unaligned 128-bit load/store.
            let v = unsafe { _mm_loadu_si128(s.as_ptr().cast::<__m128i>()) };
            unsafe { _mm_storeu_si128(d.as_mut_ptr().cast::<__m128i>(), _mm_and_si128(v, rgb_mask)) };
        } else if ((s[0] | s[1] | s[2] | s[3]) >> 24) != 0 {
            for i in 0..4 {
                let px = s[i];
                let a = px >> 24;
                if a == 255 {
                    d[i] = px & 0x00ff_ffff;
                } else if a != 0 {
                    d[i] = over_pm8(d[i], a, (px >> 16) & 0xff, (px >> 8) & 0xff, px & 0xff, ONE);
                }
            }
        }
    }
}

#[cfg(all(target_arch = "aarch64", target_endian = "little"))]
#[target_feature(enable = "neon")]
unsafe fn blend_pm8_opaque_chunks_neon(dst: &mut [[u32; 4]], src: &[[u32; 4]]) {
    use std::arch::aarch64::*;
    let rgb_mask = vdupq_n_u32(0x00ff_ffff);
    for (d, s) in dst.iter_mut().zip(src) {
        if ((s[0] & s[1] & s[2] & s[3]) >> 24) == 255 {
            // SAFETY: `s` and `d` are 16-byte `[u32; 4]` arrays valid for 128-bit load/store.
            let v = unsafe { vld1q_u32(s.as_ptr()) };
            unsafe { vst1q_u32(d.as_mut_ptr(), vandq_u32(v, rgb_mask)) };
        } else if ((s[0] | s[1] | s[2] | s[3]) >> 24) != 0 {
            for i in 0..4 {
                let px = s[i];
                let a = px >> 24;
                if a == 255 {
                    d[i] = px & 0x00ff_ffff;
                } else if a != 0 {
                    d[i] = over_pm8(d[i], a, (px >> 16) & 0xff, (px >> 8) & 0xff, px & 0xff, ONE);
                }
            }
        }
    }
}

/// Blends 4 pixels with per-pixel 16-bit alphas `a` (`0..=ONE`) in `tint`, bit-exact with `Tint::over`.
#[cfg(target_arch = "x86_64")]
#[inline]
pub(crate) fn blend_tint4(dst: &mut [u32; 4], tint: &Tint, a: [u32; 4]) {
    debug_assert!(a.iter().all(|&v| v <= ONE));
    // SAFETY: SSE2 is baseline on x86_64.
    unsafe { blend_tint4_sse2(dst, tint, a) };
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse2")]
unsafe fn blend_tint4_sse2(dst: &mut [u32; 4], tint: &Tint, a: [u32; 4]) {
    use std::arch::x86_64::*;

    let zero = _mm_setzero_si128();
    let sign_bit = _mm_set1_epi16(i16::MIN);
    let rgb_mask = _mm_set1_epi32(0x00ff_ffff);
    let rgb_lanes = _mm_setr_epi16(-1, -1, -1, 0, -1, -1, -1, 0);
    let h = ONE / 2;

    let make_pair = |d: __m128i, a0: u32, a1: u32| {
        let (r0, g0, b0, i0, nz0) = if a0 > 0 {
            let (rb, gb, bb) = (((tint.r * a0) >> 8) + h, ((tint.g * a0) >> 8) + h, ((tint.b * a0) >> 8) + h);
            (rb, gb, bb, (ONE - a0) as i16, -1i16)
        } else {
            (0, 0, 0, 0, 0)
        };
        let (r1, g1, b1, i1, nz1) = if a1 > 0 {
            let (rb, gb, bb) = (((tint.r * a1) >> 8) + h, ((tint.g * a1) >> 8) + h, ((tint.b * a1) >> 8) + h);
            (rb, gb, bb, (ONE - a1) as i16, -1i16)
        } else {
            (0, 0, 0, 0, 0)
        };
        let src_lo = _mm_setr_epi16(b0 as i16, g0 as i16, r0 as i16, 0, b1 as i16, g1 as i16, r1 as i16, 0);
        let src_hi = _mm_setr_epi16(
            (b0 >> 16) as i16,
            (g0 >> 16) as i16,
            (r0 >> 16) as i16,
            0,
            (b1 >> 16) as i16,
            (g1 >> 16) as i16,
            (r1 >> 16) as i16,
            0,
        );
        let inv16 = _mm_setr_epi16(i0, i0, i0, 0, i1, i1, i1, 0);
        let nz = _mm_and_si128(_mm_setr_epi16(nz0, nz0, nz0, 0, nz1, nz1, nz1, 0), rgb_lanes);
        let sum = _mm_add_epi16(_mm_mullo_epi16(d, inv16), src_lo);
        let carry = _mm_cmplt_epi16(_mm_xor_si128(sum, sign_bit), _mm_xor_si128(src_lo, sign_bit));
        let res = _mm_sub_epi16(_mm_add_epi16(_mm_mulhi_epu16(d, inv16), src_hi), carry);
        _mm_or_si128(_mm_and_si128(res, nz), _mm_andnot_si128(nz, d))
    };

    let ptr = dst.as_mut_ptr().cast::<__m128i>();
    // SAFETY: `dst` is a 16-byte `[u32; 4]` array valid for unaligned 128-bit load/store.
    let px = _mm_and_si128(unsafe { _mm_loadu_si128(ptr) }, rgb_mask);
    let out = _mm_packus_epi16(
        make_pair(_mm_unpacklo_epi8(px, zero), a[0], a[1]),
        make_pair(_mm_unpackhi_epi8(px, zero), a[2], a[3]),
    );
    // SAFETY: `ptr` points to 16 writable bytes of `dst`.
    unsafe { _mm_storeu_si128(ptr, out) };
}

/// A colour whose alpha varies per pixel (masks): `c * 255` with 8 fractional bits.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Tint {
    pub r: u32,
    pub g: u32,
    pub b: u32,
    pub packed: u32,
}

impl Tint {
    #[inline]
    pub fn new(c: [f32; 4]) -> Self {
        let q = |v: f32| (sat(v) * 255. * 256. + 0.5) as u32;
        let (r, g, b) = (q(c[0]), q(c[1]), q(c[2]));
        let h = 1 << 7;
        Self { r, g, b, packed: pack((r + h) >> 8, (g + h) >> 8, (b + h) >> 8) }
    }

    #[inline(always)]
    pub fn over(&self, dst: u32, a: u32) -> u32 {
        debug_assert!(a <= ONE);
        let ia = ONE - a;
        let h = 1 << 23;
        let r = (self.r * a + (((dst >> 16) & 0xff) << 8) * ia + h) >> 24;
        let g = (self.g * a + (((dst >> 8) & 0xff) << 8) * ia + h) >> 24;
        let b = (self.b * a + ((dst & 0xff) << 8) * ia + h) >> 24;
        pack(r, g, b)
    }
}

/// Premultiplied 8-bit pixel (`a`, `r`, `g`, `b` with `r, g, b <= a`) at extra alpha `m` (`0..=ONE`).
#[inline(always)]
pub(crate) fn over_pm8(dst: u32, a: u32, r: u32, g: u32, b: u32, m: u32) -> u32 {
    if m >= ONE && a == 255 {
        return pack(r, g, b);
    }
    let inv = ONE - (a * m + 127) / 255;
    let h = ONE / 2;
    let or = (r * m + ((dst >> 16) & 0xff) * inv + h) >> 16;
    let og = (g * m + ((dst >> 8) & 0xff) * inv + h) >> 16;
    let ob = (b * m + (dst & 0xff) * inv + h) >> 16;
    pack(or.min(255), og.min(255), ob.min(255))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn channels(p: u32) -> [u32; 3] {
        [(p >> 16) & 0xff, (p >> 8) & 0xff, p & 0xff]
    }

    #[test]
    fn blends_round_like_a_unorm_target() {
        for c in [[1., 0.5, 0.25, 0.5], [0.2, 0.4, 0.6, 0.1], [0.9, 0.9, 0.9, 0.99], [0.3, 0.7, 0.1, 1.]] {
            let a = sat(c[3]);
            for d in [0x000000, 0xffffff, 0x123456, 0x80ff01] {
                let dc = channels(d);
                let want: [u32; 3] =
                    std::array::from_fn(|i| unorm(sat(c[i]) * a + dc[i] as f32 / 255. * (1. - a)));
                let got = channels(Src::new(c).over(d));
                let tint = channels(Tint::new(c).over(d, alpha16(c[3])));
                for i in 0..3 {
                    assert!(want[i].abs_diff(got[i]) <= 1 && want[i].abs_diff(tint[i]) <= 1, "{c:?} {d:#x}");
                }
            }
        }
        assert_eq!(Src::new([1., 1., 1., 0.5]).over(0), 0x808080);
        assert_eq!(Src::new([200. / 255., 0., 0., 0.25]).over(pack(100, 0, 0)), pack(125, 0, 0));
        assert_eq!(Src::new([0.2, 0.4, 0.6, 1.]).packed, pack(51, 102, 153));
        assert!(Src::new([1., 1., 1., 0.]).is_noop());
    }

    #[test]
    fn simd_spans_match_scalar_bit_for_bit() {
        let mut srcs: Vec<Src> = [
            [0., 0., 0., 0.],
            [1., 1., 1., 1.],
            [0.2, 0.4, 0.6, 1.],
            [1., 0.5, 0.25, 0.5],
            [0., 1., 0.75, 1. / 65536.],
            [1., 1., 1., 65535. / 65536.],
            [0.99, 0.01, 0.5, 0.37],
        ]
        .into_iter()
        .map(Src::new)
        .chain([Src::NOOP])
        .collect();
        for inv in [1u32, 2, 0x7fff, 0x8000, 0x8001, 0xffff] {
            for lo in [0x0000u16, 0x7fff, 0x8000, 0xffff] {
                let (r, g, b) = (
                    (10 << 16) | u32::from(lo),
                    (20 << 16) | u32::from(lo.wrapping_sub(0x8000)),
                    u32::from(lo),
                );
                if r.max(g).max(b) + 255 * inv + (ONE / 2) < (256 << 16) {
                    srcs.push(Src { r, g, b, inv, packed: 0 });
                }
            }
        }
        let pat =
            [0u32, 0x00ff_ffff, 0xff12_3456, 0xab80_7f01, 0x00fe_017f, 0x7f00_ff80, 0x0001_0203, 0xdead_beef];
        for src in srcs {
            for len in 0..=19 {
                let init: Vec<u32> = (0..len)
                    .map(|i| pat[(i + len) % pat.len()].wrapping_add(i as u32 * 0x0003_070b))
                    .collect();
                let (mut got, mut want) = (init.clone(), init);
                fill_span(&mut got, &src);
                if !src.is_noop() {
                    want.iter_mut().for_each(|p| *p = src.over(*p));
                }
                assert_eq!(got, want, "src={src:?} len={len}");
            }
        }
        for len in 0..=19 {
            let src: Vec<u32> = (0..len)
                .map(|i| {
                    0xff00_0000u32.wrapping_sub((i as u32) << 24) | ((i as u32 * 0x0013_579b) & 0x00ff_ffff)
                })
                .collect();
            let mut got = vec![0xdead_beefu32; len];
            copy_rgb_span(&mut got, &src);
            assert_eq!(got, src.iter().map(|&s| s & 0x00ff_ffff).collect::<Vec<_>>(), "len={len}");
        }
    }

    #[test]
    fn tint_helpers_and_pm8_opaque_span_match_scalar_bit_for_bit() {
        let tints = [
            Tint::new([0., 0., 0., 1.]),
            Tint::new([1., 1., 1., 1.]),
            Tint::new([0.93, 0.42, 0.17, 1.]),
            Tint::new([0.11, 0.77, 0.53, 1.]),
        ];
        let alphas = [0u32, 1, 2, 127, 255, 256, 0x4000, 0x7fff, 0x8000, 0x8001, 0xfffe, 0xffff, ONE];
        let dsts = [0x0000_0000u32, 0x00ff_ffff, 0x0012_3456, 0x00fe_017f, 0x0080_7f01, 0x0001_0203];

        for tint in &tints {
            for &a in &alphas {
                let s = Src::from_tint_alpha(tint, a);
                for &d in &dsts {
                    let want = if a == 0 { d } else { tint.over(d, a) };
                    let mut got = [d; 5];
                    fill_span(&mut got, &s);
                    assert_eq!(got, [want; 5], "tint={tint:?} a={a} d={d:#x}");
                }
            }
            #[cfg(target_arch = "x86_64")]
            for w in alphas.windows(4) {
                let a4 = [w[0], w[1], w[2], w[3]];
                let mut got = [dsts[0], dsts[1], dsts[2], dsts[3]];
                let want: [u32; 4] =
                    std::array::from_fn(|i| if a4[i] == 0 { got[i] } else { tint.over(got[i], a4[i]) });
                blend_tint4(&mut got, tint, a4);
                assert_eq!(got, want, "tint={tint:?} a4={a4:?}");
            }
        }

        // Premultiplied 8-bit span: all-opaque, all-transparent, mixed alpha, and tail lengths.
        let src_pat = [
            0x0000_0000u32,
            0xff10_2030,
            0xffab_cd01,
            0xfffe_0280,
            0xff00_ff7f,
            0x8040_2010,
            0x0101_0001,
            0xfe80_4020,
            0x0000_0000,
            0x0000_0000,
            0x0000_0000,
            0x0000_0000,
            0xff11_2233,
            0xff44_5566,
            0xff77_8899,
            0xffaa_bbcc,
            0x7f3f_1f0f,
            0xff01_0203,
            0x0000_0000,
        ];
        for len in 0..=src_pat.len() {
            let init: Vec<u32> = (0..len).map(|i| dsts[i % dsts.len()]).collect();
            let src = &src_pat[..len];
            let (mut got, mut want) = (init.clone(), init);
            blend_pm8_opaque_span(&mut got, src);
            for (p, &s) in want.iter_mut().zip(src) {
                let a = s >> 24;
                if a != 0 {
                    *p = over_pm8(*p, a, (s >> 16) & 0xff, (s >> 8) & 0xff, s & 0xff, ONE);
                }
            }
            assert_eq!(got, want, "pm8 len={len}");
        }
    }
}
