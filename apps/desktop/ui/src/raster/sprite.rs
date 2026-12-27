// Adapted from GPUI (Apache-2.0): crates/gpui/src/platform/windows/alpha_correction.hlsl
// (apply_contrast_and_gamma_correction and its helpers)
//! Monochrome sprites (glyphs and SVG icons) and colour sprites (emoji).

use super::{
    Target,
    blend::{ONE, Tint, alpha16, over_pm8, sat},
    items::IRect,
};
use crate::{AlphaMask, ColorMask, DevicePixels, GlyphBlend, Size};

/// `apply_contrast_and_gamma_correction` from GPUI's `alpha_correction.hlsl`.
pub(crate) fn apply_contrast_and_gamma_correction(
    sample: f32,
    c: [f32; 3],
    contrast: f32,
    g: [f32; 4],
) -> f32 {
    let b = c[0] * 0.30 + c[1] * 0.59 + c[2] * 0.11;
    let k = contrast * sat(4.0 * (0.75 - b));
    let a = sample * (k + 1.0) / (sample * k + 1.0);
    a + a * (1.0 - a) * ((g[0] * b + g[1]) * a + (g[2] * b + g[3]))
}

pub(crate) fn glyph_alpha_f32(m: u8, c: [f32; 4], blend: &GlyphBlend) -> f32 {
    let s = m as f32 / 255.;
    let a = if blend.apply {
        apply_contrast_and_gamma_correction(
            s,
            [c[0], c[1], c[2]],
            blend.grayscale_enhanced_contrast,
            blend.gamma_ratios,
        )
    } else {
        s
    };
    sat(c[3] * a)
}

/// Precomputed SSE2 blend parameters for one mask level `m`.
#[cfg(target_arch = "x86_64")]
#[repr(C, align(16))]
#[derive(Clone, Copy)]
struct MaskEntry {
    /// `[b_lo, g_lo, r_lo, inv]` as `i16` (`inv = ONE - a` when `a > 0`, else `0`).
    lo_inv: [i16; 4],
    /// `[b_hi, g_hi, r_hi, nz]` as `i16` (`nz = -1` when `a > 0`, else `0`).
    hi_nz: [i16; 4],
}

#[cfg(target_arch = "x86_64")]
impl MaskEntry {
    #[inline]
    fn new(tint: &Tint, a: u32) -> Self {
        if a == 0 {
            return Self { lo_inv: [0; 4], hi_nz: [0; 4] };
        }
        let h = ONE / 2;
        let (rb, gb, bb) = (((tint.r * a) >> 8) + h, ((tint.g * a) >> 8) + h, ((tint.b * a) >> 8) + h);
        Self {
            lo_inv: [bb as i16, gb as i16, rb as i16, (ONE - a) as i16],
            hi_nz: [(bb >> 16) as i16, (gb >> 16) as i16, (rb >> 16) as i16, -1],
        }
    }
}

/// Alpha (`0..=ONE`) for each mask byte, paired with precomputed SIMD blend entries for its `Tint`.
pub(crate) struct AlphaLut {
    pub alphas: [u32; 256],
    #[cfg(target_arch = "x86_64")]
    simd: [MaskEntry; 256],
    full_opaque: bool,
    #[cfg(debug_assertions)]
    tint: Tint,
}

impl AlphaLut {
    pub fn from_alphas(alphas: [u32; 256], tint: &Tint) -> Self {
        let _ = tint;
        Self {
            #[cfg(target_arch = "x86_64")]
            simd: std::array::from_fn(|m| MaskEntry::new(tint, alphas[m])),
            full_opaque: alphas[255] == ONE,
            alphas,
            #[cfg(debug_assertions)]
            tint: *tint,
        }
    }

    pub fn glyph(c: [f32; 4], blend: &GlyphBlend) -> Self {
        let tint = Tint::new(c);
        let alphas = std::array::from_fn(|m| alpha16(glyph_alpha_f32(m as u8, c, blend)));
        Self::from_alphas(alphas, &tint)
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse2")]
unsafe fn draw_mask_chunks_sse2(
    dst: &mut [[u32; 4]],
    src: &[[u8; 4]],
    table: &[MaskEntry; 256],
    packed: u32,
    full_opaque: bool,
) {
    use std::arch::x86_64::*;

    let zero = _mm_setzero_si128();
    let sign_bit = _mm_set1_epi16(i16::MIN);
    let rgb_lanes = _mm_setr_epi16(-1, -1, -1, 0, -1, -1, -1, 0);
    let rgb_mask = _mm_set1_epi32(0x00ff_ffff);
    let opaque_px = _mm_set1_epi32(packed as i32);
    let tbl_ptr = table.as_ptr();

    let blend_pair = |d: __m128i, m0: usize, m1: usize| {
        // SAFETY: `m0, m1 <= 255` and `table` is 16-byte aligned with 256 `MaskEntry` elements.
        let e0 = unsafe { _mm_load_si128(tbl_ptr.add(m0).cast::<__m128i>()) };
        let e1 = unsafe { _mm_load_si128(tbl_ptr.add(m1).cast::<__m128i>()) };
        let src_lo = _mm_unpacklo_epi64(e0, e1);
        let src_hi = _mm_unpackhi_epi64(e0, e1);
        let inv16 = _mm_shufflehi_epi16::<0xff>(_mm_shufflelo_epi16::<0xff>(src_lo));
        let nz = _mm_and_si128(_mm_shufflehi_epi16::<0xff>(_mm_shufflelo_epi16::<0xff>(src_hi)), rgb_lanes);
        let sum = _mm_add_epi16(_mm_mullo_epi16(d, inv16), src_lo);
        let carry = _mm_cmplt_epi16(_mm_xor_si128(sum, sign_bit), _mm_xor_si128(src_lo, sign_bit));
        let res = _mm_sub_epi16(_mm_add_epi16(_mm_mulhi_epu16(d, inv16), src_hi), carry);
        _mm_or_si128(_mm_and_si128(res, nz), _mm_andnot_si128(nz, d))
    };

    for (dst_chunk, m_chunk) in dst.iter_mut().zip(src) {
        let m4 = u32::from_ne_bytes(*m_chunk);
        if m4 == 0 {
            continue;
        }
        let ptr = dst_chunk.as_mut_ptr().cast::<__m128i>();
        if m4 == 0xffff_ffff && full_opaque {
            // SAFETY: `dst_chunk` is 16 writable bytes.
            unsafe { _mm_storeu_si128(ptr, opaque_px) };
            continue;
        }
        // SAFETY: `dst_chunk` is 16 bytes valid for unaligned 128-bit load/store.
        let px = _mm_and_si128(unsafe { _mm_loadu_si128(ptr) }, rgb_mask);
        let out = _mm_packus_epi16(
            blend_pair(_mm_unpacklo_epi8(px, zero), m_chunk[0] as usize, m_chunk[1] as usize),
            blend_pair(_mm_unpackhi_epi8(px, zero), m_chunk[2] as usize, m_chunk[3] as usize),
        );
        // SAFETY: `ptr` points to 16 writable bytes of `dst_chunk`.
        unsafe { _mm_storeu_si128(ptr, out) };
    }
}

/// Blits the part of `mask` (at `origin`, 1:1) inside `r`.
pub(crate) fn draw_mask(
    t: &mut Target,
    mask: &[u8],
    mask_w: usize,
    origin: (i32, i32),
    lut: &AlphaLut,
    tint: &Tint,
    r: IRect,
) {
    #[cfg(debug_assertions)]
    debug_assert_eq!(lut.tint, *tint);
    let (x0, n) = ((r.x0 - origin.0) as usize, (r.x1 - r.x0) as usize);
    for y in r.y0..r.y1 {
        let start = (y - origin.1) as usize * mask_w + x0;
        let src = &mask[start..start + n];
        let row = t.row(y, r.x0, r.x1);
        #[cfg(target_arch = "x86_64")]
        if n >= 4 {
            let (dst_chunks, dst_tail) = row.as_chunks_mut::<4>();
            let (src_chunks, src_tail) = src.as_chunks::<4>();
            // SAFETY: SSE2 is baseline on x86_64 and chunk slices have equal length.
            unsafe { draw_mask_chunks_sse2(dst_chunks, src_chunks, &lut.simd, tint.packed, lut.full_opaque) };
            for (p, &m) in dst_tail.iter_mut().zip(src_tail) {
                if m != 0 {
                    *p = tint.over(*p, lut.alphas[m as usize]);
                }
            }
            continue;
        }
        let (dst_chunks, dst_tail) = row.as_chunks_mut::<4>();
        let (src_chunks, src_tail) = src.as_chunks::<4>();
        for (dc, sc) in dst_chunks.iter_mut().zip(src_chunks) {
            let m4 = u32::from_ne_bytes(*sc);
            if m4 == 0 {
                continue;
            }
            if m4 == 0xffff_ffff && lut.full_opaque {
                *dc = [tint.packed; 4];
                continue;
            }
            for i in 0..4 {
                let m = sc[i];
                if m != 0 {
                    dc[i] = tint.over(dc[i], lut.alphas[m as usize]);
                }
            }
        }
        for (p, &m) in dst_tail.iter_mut().zip(src_tail) {
            if m != 0 {
                *p = tint.over(*p, lut.alphas[m as usize]);
            }
        }
    }
}

fn holds(len: usize, size: Size<DevicePixels>, bpp: usize) -> bool {
    let (w, h) = (size.width.0.max(0) as usize, size.height.0.max(0) as usize);
    w.checked_mul(h).and_then(|n| n.checked_mul(bpp)).is_some_and(|n| n <= len)
}

fn mask_rect(origin: (i32, i32), w: i32, h: i32) -> IRect {
    IRect::new(origin.0, origin.1, origin.0.saturating_add(w), origin.1.saturating_add(h))
}

/// A 1:1 device-pixel-aligned glyph.
pub(crate) fn draw_glyph(
    t: &mut Target,
    mask: &AlphaMask,
    origin: (i32, i32),
    lut: &AlphaLut,
    tint: &Tint,
    r: IRect,
) {
    let r = r.intersect(&mask_rect(origin, mask.size.width.0, mask.size.height.0));
    if !r.is_empty() && holds(mask.data.len(), mask.size, 1) {
        draw_mask(t, &mask.data, mask.size.width.0 as usize, origin, lut, tint, r);
    }
}

/// Fixed-point linear sampler axis matching GPU texel-centre addressing (8-bit filter weight).
#[derive(Clone, Copy, Debug)]
pub(crate) struct Axis {
    k0: i64,
    k: i64,
    n: i32,
}

impl Axis {
    pub fn new(dst0: f32, dst_len: f32, n: i32) -> Self {
        let scale = n as f64 / dst_len as f64;
        let scale = if scale.is_finite() { scale } else { 0. };
        let one = (1u64 << 32) as f64;
        Self {
            k: (scale * one).round() as i64,
            k0: (((0.5 - dst0 as f64) * scale - 0.5) * one).round() as i64,
            n,
        }
    }

    #[inline(always)]
    pub fn raw(&self, i: i32) -> (i64, u32) {
        self.raw_i64(i as i64)
    }

    #[inline(always)]
    pub fn raw_i64(&self, i: i64) -> (i64, u32) {
        let u = self.k0 + self.k * i;
        (u >> 32, ((u >> 24) & 0xff) as u32)
    }

    #[inline(always)]
    pub fn at(&self, i: i32) -> (usize, usize, u32) {
        let (i0, f) = self.raw(i);
        let last = (self.n - 1).max(0) as i64;
        (i0.clamp(0, last) as usize, (i0 + 1).clamp(0, last) as usize, f)
    }
}

/// Draws a bilinearly filtered SVG icon mask with glyph contrast/gamma correction.
pub(crate) fn draw_svg(
    t: &mut Target,
    mask: &AlphaMask,
    ax: &Axis,
    ay: &Axis,
    lut: &AlphaLut,
    tint: &Tint,
    r: IRect,
) {
    let w = mask.size.width.0 as usize;
    if r.is_empty() || w == 0 || mask.size.height.0 <= 0 || !holds(mask.data.len(), mask.size, 1) {
        return;
    }
    // Process in chunks of at most 64 columns (one chunk for any 64x64 tile) so `ax.at(x)` is
    // precomputed once on the stack for all rows.
    let mut xs = [(0usize, 0usize, 0u32); 64];
    for cx0 in (r.x0..r.x1).step_by(64) {
        let cx1 = (cx0 + 64).min(r.x1);
        let cn = (cx1 - cx0) as usize;
        for (slot, x) in xs[..cn].iter_mut().zip(cx0..cx1) {
            *slot = ax.at(x);
        }
        for y in r.y0..r.y1 {
            let (y0, y1, fy) = ay.at(y);
            let (r0, r1, inv_fy) = (&mask.data[y0 * w..], &mask.data[y1 * w..], 256 - fy);
            for (&(x0, x1, fx), p) in xs[..cn].iter().zip(t.row(y, cx0, cx1).iter_mut()) {
                let inv_fx = 256 - fx;
                let top = r0[x0] as u32 * inv_fx + r0[x1] as u32 * fx;
                let bot = r1[x0] as u32 * inv_fx + r1[x1] as u32 * fx;
                let s = top * inv_fy + bot * fy;
                if s != 0 {
                    let a = svg_alpha(lut, s);
                    if a != 0 {
                        *p = tint.over(*p, a);
                    }
                }
            }
        }
    }
}

#[inline(always)]
fn svg_alpha(lut: &AlphaLut, s: u32) -> u32 {
    let (i, f) = ((s >> 16) as usize, (s & 0xffff) as u64);
    let a0 = lut.alphas[i] as u64;
    if f == 0 {
        return a0 as u32;
    }
    let a1 = lut.alphas[(i + 1).min(255)] as u64;
    ((a0 * (65536 - f) + a1 * f + (1 << 15)) >> 16).min(ONE as u64) as u32
}

/// Premultiplied BGRA emoji, 1:1, scaled by `opacity` (`0..=ONE`).
pub(crate) fn draw_color(t: &mut Target, mask: &ColorMask, origin: (i32, i32), opacity: u32, r: IRect) {
    let r = r.intersect(&mask_rect(origin, mask.size.width.0, mask.size.height.0));
    if r.is_empty() || !holds(mask.data.len(), mask.size, 4) {
        return;
    }
    let (w, x0) = (mask.size.width.0 as usize, (r.x0 - origin.0) as usize);
    for y in r.y0..r.y1 {
        let start = ((y - origin.1) as usize * w + x0) * 4;
        let src = &mask.data[start..start + (r.x1 - r.x0) as usize * 4];
        for (p, s) in t.row(y, r.x0, r.x1).iter_mut().zip(src.as_chunks::<4>().0) {
            if s[3] != 0 {
                *p = over_pm8(*p, s[3] as u32, s[2] as u32, s[1] as u32, s[0] as u32, opacity);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        raster::{FrameMut, blend::unorm},
        size,
    };

    #[test]
    fn short_masks_and_axis_sampling() {
        let px = |w, h| size(DevicePixels(w), DevicePixels(h));
        assert!(holds(6, px(3, 2), 1) && holds(24, px(3, 2), 4) && holds(0, px(0, 5), 4));
        assert!(
            !holds(5, px(3, 2), 1) && !holds(23, px(3, 2), 4) && !holds(1 << 30, px(i32::MAX, i32::MAX), 4)
        );
        let mut pixels = vec![7u32; 64 * 64];
        let fm = FrameMut::new(&mut pixels, 64);
        // SAFETY: sole target covering the frame.
        let mut t = unsafe { fm.target(IRect::new(0, 0, 64, 64)) };
        let lut = AlphaLut::glyph([1.; 4], &GlyphBlend::IDENTITY);
        let tint = Tint::new([1.; 4]);
        let short = AlphaMask { id: 0, size: px(8, 8), data: vec![255u8; 10].into() };
        draw_glyph(&mut t, &short, (0, 0), &lut, &tint, IRect::new(0, 0, 64, 64));
        let ax = Axis::new(0., 8., 8);
        draw_svg(&mut t, &short, &ax, &ax, &lut, &tint, IRect::new(0, 0, 8, 8));
        draw_color(
            &mut t,
            &ColorMask { id: 0, size: px(8, 8), data: vec![255u8; 10].into() },
            (0, 0),
            ONE,
            IRect::new(0, 0, 64, 64),
        );
        assert!(pixels.iter().all(|&p| p == 7));

        let a = Axis::new(10., 8., 16);
        assert_eq!((a.at(10), a.at(13)), ((0, 1, 128), (6, 7, 128)));
        let b = Axis::new(5., 4., 4);
        assert_eq!((b.at(5), b.at(8)), ((0, 1, 0), (3, 3, 0)));
    }

    #[test]
    fn glyph_lut_correction_and_svg_filtering_match_reference() {
        let g = [0.1, -0.1, 0.05, -0.05];
        let e = 2. / 3.;
        assert!(
            (apply_contrast_and_gamma_correction(0.5, [0.; 3], 1.0, g)
                - (e + e * (1. - e) * (-0.1 * e - 0.05)))
                .abs()
                < 1e-6
        );
        assert!((apply_contrast_and_gamma_correction(0.5, [1.; 3], 1.0, g) - 0.5).abs() < 1e-6);

        let dwrite = GlyphBlend::new([0.149_355_4, -0.226_006_7, 0.026_559_83, -0.034_591_47], 1.0);
        for blend in [&dwrite, &GlyphBlend::new(g, 0.5), &GlyphBlend::IDENTITY] {
            for c in [
                [1., 1., 1., 1.],
                [0., 0., 0., 1.],
                [0.9, 0.3, 0.2, 0.8],
                [0.45, 0.5, 0.55, 0.6],
                [0.2, 0.6, 1., 1.],
            ] {
                let (lut, tint) = (AlphaLut::glyph(c, blend), Tint::new(c));
                assert_eq!(lut.alphas[0], 0);
                for m in 0..=255u8 {
                    let a = glyph_alpha_f32(m, c, blend);
                    assert!((lut.alphas[m as usize] as f32 / ONE as f32 - a).abs() <= 1. / 65536.);
                    for d in [0x000000u32, 0xffffff, 0x202428, 0xe0d8d0] {
                        let ch = [(d >> 16) & 0xff, (d >> 8) & 0xff, d & 0xff];
                        let want: [u32; 3] =
                            std::array::from_fn(|i| unorm(c[i] * a + ch[i] as f32 / 255. * (1. - a)));
                        let p = if m == 0 { d } else { tint.over(d, lut.alphas[m as usize]) };
                        let got = [(p >> 16) & 0xff, (p >> 8) & 0xff, p & 0xff];
                        assert!((0..3).all(|i| want[i].abs_diff(got[i]) <= 1));
                    }
                }
            }
        }

        for c in [[0.93, 0.94, 0.95, 1.], [0.1, 0.12, 0.14, 1.], [0.6, 0.62, 0.66, 0.8]] {
            let lut = AlphaLut::glyph(c, &dwrite);
            for s in (0..=255 * 65536u32).step_by(65536 / 4 + 7) {
                let v = s as f32 / (255. * 65536.);
                let want = sat(c[3]
                    * apply_contrast_and_gamma_correction(v, [c[0], c[1], c[2]], 1.0, dwrite.gamma_ratios));
                assert!((svg_alpha(&lut, s) as f32 / ONE as f32 - want).abs() < 0.5 / 255.);
            }
            if c[0] < 0.5 {
                assert!(svg_alpha(&lut, 128 << 16) > 128 * ONE / 255);
            }
        }
        let id_lut = AlphaLut::glyph([1.; 4], &GlyphBlend::IDENTITY);
        assert_eq!(svg_alpha(&id_lut, 255 << 16), ONE);
        assert_eq!(svg_alpha(&id_lut, (51 << 16) + 32768), alpha16(51.5 / 255.));

        // Both tile-sized (<=64) and wide (>64) SVG blits match per-pixel bilinear sampling.
        let color = [0.72, 0.84, 0.96, 0.85];
        let (lut, tint) = (AlphaLut::glyph(color, &dwrite), Tint::new(color));
        let (mw, mh) = (32, 24);
        let mask = AlphaMask {
            id: 1,
            size: size(DevicePixels(mw as i32), DevicePixels(mh as i32)),
            data: (0..mw * mh).map(|i| ((i * 53 + 17) % 256) as u8).collect::<Vec<_>>().into(),
        };
        for (fw, fh, r) in
            [(64u32, 32u32, IRect::new(4, 3, 52, 27)), (96u32, 20u32, IRect::new(2, 1, 90, 17))]
        {
            let ax = Axis::new(r.x0 as f32 - 1.25, (r.x1 - r.x0) as f32 + 2.5, mw as i32);
            let ay = Axis::new(r.y0 as f32 - 0.5, (r.y1 - r.y0) as f32 + 1.0, mh as i32);
            let init: Vec<u32> =
                (0..(fw * fh) as usize).map(|i| (i as u32 * 0x0007_0305) & 0x00ff_ffff).collect();
            let mut got = init.clone();
            let fm = FrameMut::new(&mut got, fw);
            // SAFETY: sole target covering the frame.
            draw_svg(
                &mut unsafe { fm.target(IRect::new(0, 0, fw as i32, fh as i32)) },
                &mask,
                &ax,
                &ay,
                &lut,
                &tint,
                r,
            );
            let mut want = init;
            for y in r.y0..r.y1 {
                let (y0, y1, fy) = ay.at(y);
                for x in r.x0..r.x1 {
                    let (x0, x1, fx) = ax.at(x);
                    let top =
                        mask.data[y0 * mw + x0] as u32 * (256 - fx) + mask.data[y0 * mw + x1] as u32 * fx;
                    let bot =
                        mask.data[y1 * mw + x0] as u32 * (256 - fx) + mask.data[y1 * mw + x1] as u32 * fx;
                    let s = top * (256 - fy) + bot * fy;
                    if s != 0 {
                        let a = svg_alpha(&lut, s);
                        if a != 0 {
                            let idx = y as usize * fw as usize + x as usize;
                            want[idx] = tint.over(want[idx], a);
                        }
                    }
                }
            }
            assert_eq!(got, want, "rect {r:?}");
        }
    }

    #[test]
    fn draw_mask_simd_matches_scalar_bit_for_bit() {
        let dwrite = GlyphBlend::new([0.149_355_4, -0.226_006_7, 0.026_559_83, -0.034_591_47], 1.0);
        let mask_row: [u8; 21] =
            [0, 0, 0, 0, 255, 255, 255, 255, 0, 1, 128, 255, 17, 64, 192, 254, 0, 255, 33, 200, 1];
        for blend in [&dwrite, &GlyphBlend::IDENTITY] {
            for c in [[1., 1., 1., 1.], [0., 0., 0., 1.], [0.85, 0.42, 0.19, 1.], [0.3, 0.7, 0.9, 0.6]] {
                let (lut, tint) = (AlphaLut::glyph(c, blend), Tint::new(c));
                for w in 0..=mask_row.len() {
                    let init: Vec<u32> = (0..w.max(1) * 2)
                        .map(|i| ((i as u32 * 0x0013_3751) ^ 0x005a_a53c) & 0x00ff_ffff)
                        .collect();
                    let (mut got, mut want) = (init.clone(), init);
                    if w > 0 {
                        let mut mask = Vec::with_capacity(w * 2);
                        mask.extend_from_slice(&mask_row[..w]);
                        mask.extend(mask_row[..w].iter().rev().copied());
                        let fm = FrameMut::new(&mut got, w as u32);
                        // SAFETY: sole target covering the frame.
                        draw_mask(
                            &mut unsafe { fm.target(IRect::new(0, 0, w as i32, 2)) },
                            &mask,
                            w,
                            (0, 0),
                            &lut,
                            &tint,
                            IRect::new(0, 0, w as i32, 2),
                        );
                        for (p, &m) in want.iter_mut().zip(&mask) {
                            if m != 0 {
                                *p = tint.over(*p, lut.alphas[m as usize]);
                            }
                        }
                    }
                    assert_eq!(got, want, "c={c:?} w={w}");
                }
            }
        }
    }
}
