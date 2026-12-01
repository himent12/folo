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
        let mut srcs = vec![
            Src::NOOP,
            Src::new([0., 0., 0., 0.]),
            Src::new([1., 1., 1., 1.]),
            Src::new([0.2, 0.4, 0.6, 1.]),
            Src::new([1., 0.5, 0.25, 0.5]),
            Src::new([0., 1., 0.75, 1. / 65536.]),
            Src::new([1., 1., 1., 65535. / 65536.]),
            Src::new([0.99, 0.01, 0.5, 0.37]),
        ];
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
        let pat = [
            0x0000_0000u32,
            0x00ff_ffff,
            0xff12_3456,
            0xab80_7f01,
            0x00fe_017f,
            0x7f00_ff80,
            0x0001_0203,
            0xdead_beef,
        ];
        for src in srcs {
            for len in 0..=19 {
                let init: Vec<u32> = (0..len)
                    .map(|i| pat[(i + len) % pat.len()].wrapping_add(i as u32 * 0x0003_070b))
                    .collect();
                let mut got = init.clone();
                fill_span(&mut got, &src);
                let mut want = init;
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
}
