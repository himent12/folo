// Adapted from GPUI (Apache-2.0): crates/gpui/src/platform/windows/shaders.hlsl (polychrome_sprite_fragment)
//! Images: resampled once to destination size (linear filtering matching GPUI's atlas sampler,
//! optional luminance grayscale), cached as premultiplied `0xAARRGGBB`, blitted with opacity and
//! rounded-corner SDF coverage.

use super::{
    Target,
    blend::{ONE, alpha16, blend_pm8_opaque_span, copy_rgb_span, over_pm8, sat},
    items::{IRect, ceil_i32, floor_i32},
    quad::quad_sdf,
    sprite::Axis,
    tiles::{Pool, for_each},
};
use crate::RenderImage;
use std::sync::atomic::{AtomicBool, Ordering};

#[derive(Clone, PartialEq, Eq, Hash, Debug)]
pub(crate) struct ImageKey {
    pub id: u64,
    pub frame: usize,
    pub grayscale: bool,
    pub w: i32,
    pub h: i32,
    pub crop: [i64; 2],
    pub bits: [u32; 4],
}

/// An image resampled to destination size: `0xAARRGGBB` premultiplied, rows top-down.
pub(crate) struct ImageCopy {
    pub w: usize,
    pub px: Vec<u32>,
    pub opaque: bool,
}

const PARALLEL_IMAGE_PIXELS: usize = 32_768;

impl ImageCopy {
    /// Shared by scheduling and the copy fast path. A cropped or shifted image needs sampling.
    pub(super) fn exact_copy(source: [usize; 2], size: [usize; 2], dst: [f32; 4], crop: [i64; 2]) -> bool {
        let [iw, ih] = source;
        crop == [0, 0]
            && size == source
            && iw <= (1 << 24)
            && ih <= (1 << 24)
            && dst == [0., 0., iw as f32, ih as f32]
    }

    pub fn bytes(&self) -> usize {
        self.px.len() * 4 + 64
    }

    #[cfg(test)]
    pub fn new(image: &RenderImage, frame: usize, grayscale: bool, w: i32, h: i32, dst: [f32; 4]) -> Self {
        Self::new_with_pool(image, frame, grayscale, w, h, dst, [0, 0], None)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn new_with_pool(
        image: &RenderImage,
        frame: usize,
        grayscale: bool,
        w: i32,
        h: i32,
        dst: [f32; 4],
        crop: [i64; 2],
        pool: Option<&Pool>,
    ) -> Self {
        let (w, h) = (w.max(0) as usize, h.max(0) as usize);
        let Some(bytes) = image.as_bytes(frame) else {
            return Self { w, px: vec![0; w * h], opaque: false };
        };
        let size = image.size(frame);
        let (iw, ih) = (size.width.0.max(0) as usize, size.height.0.max(0) as usize);
        if iw == 0 || ih == 0 || bytes.len() < iw.saturating_mul(ih).saturating_mul(4) {
            return Self { w, px: vec![0; w * h], opaque: false };
        }
        if !grayscale && Self::exact_copy([iw, ih], [w, h], dst, crop) {
            return Self::copy_one_to_one(bytes, w, h);
        }
        if w == 0 || h == 0 {
            return Self { w, px: Vec::new(), opaque: true };
        }
        let ax = Axis::new(dst[0], dst[2], iw as i32);
        let ay = Axis::new(dst[1], dst[3], ih as i32);
        let cols: Vec<_> = (0..w as i64).map(|i| atlas_texels(&ax, i + crop[0], iw)).collect();
        if grayscale {
            return Self::resample_grayscale(bytes, iw, ih, w, h, &ay, crop[1], &cols);
        }
        let (vx0, vx1) = if iw < (1 << 30) { valid_col_span(&cols) } else { (0, 0) };
        let vcols: Vec<(u32, u32, u16)> = cols[vx0..vx1]
            .iter()
            .map(|&(x0, x1, fx)| (x0.unwrap() as u32 * 4, x1.unwrap() as u32 * 4, fx as u16))
            .collect();
        let mut px = vec![0u32; w * h];
        let opaque = if let Some(pool) = pool
            && w * h >= PARALLEL_IMAGE_PIXELS
            && h >= 16
        {
            let stripes = (pool.threads() * 2).min(h / 8).max(1);
            let rows_per = h.div_ceil(stripes);
            let all_opaque = AtomicBool::new(true);
            let tasks: Vec<(usize, &mut [u32])> =
                px.chunks_mut(rows_per * w).enumerate().map(|(k, slice)| (k * rows_per, slice)).collect();
            for_each(Some(pool), tasks, &|(y_start, dst_slice)| {
                let stripe_opaque = resample_color_stripe(
                    bytes, iw, ih, w, &ay, crop[1], &cols, vx0, vx1, &vcols, y_start, dst_slice,
                );
                if !stripe_opaque {
                    all_opaque.store(false, Ordering::Relaxed);
                }
            });
            all_opaque.load(Ordering::Relaxed)
        } else {
            resample_color_stripe(bytes, iw, ih, w, &ay, crop[1], &cols, vx0, vx1, &vcols, 0, &mut px)
        };
        Self { w, px, opaque }
    }

    #[allow(clippy::too_many_arguments)]
    fn resample_grayscale(
        bytes: &[u8],
        iw: usize,
        ih: usize,
        w: usize,
        h: usize,
        ay: &Axis,
        crop_y: i64,
        cols: &[(Option<usize>, Option<usize>, u32)],
    ) -> Self {
        let mut px = Vec::with_capacity(w * h);
        let mut opaque = true;
        let row = |y: Option<usize>| y.map(|y| &bytes[y * iw * 4..(y + 1) * iw * 4]);
        for j in 0..h as i64 {
            let (y0, y1, fy) = atlas_texels(ay, j + crop_y, ih);
            let (r0, r1) = (row(y0), row(y1));
            for &(x0, x1, fx) in cols {
                let (pixel, is_opaque) = sample_general_opt(r0, r1, x0, x1, fx, fy, true);
                opaque &= is_opaque;
                px.push(pixel);
            }
        }
        Self { w, px, opaque }
    }

    fn copy_one_to_one(bytes: &[u8], w: usize, h: usize) -> Self {
        let count = w * h;
        let mut px = Vec::with_capacity(count);
        let mut opaque = true;
        for bgra in bytes[..count * 4].as_chunks::<4>().0 {
            let a = bgra[3] as u32;
            if a == 255 {
                px.push(0xff00_0000 | (bgra[2] as u32) << 16 | (bgra[1] as u32) << 8 | bgra[0] as u32);
            } else if a == 0 {
                opaque = false;
                px.push(0);
            } else {
                opaque = false;
                let pm = |c: u8| (c as u32 * a + 127) / 255;
                px.push(a << 24 | pm(bgra[2]) << 16 | pm(bgra[1]) << 8 | pm(bgra[0]));
            }
        }
        Self { w, px, opaque }
    }
}

fn valid_col_span(cols: &[(Option<usize>, Option<usize>, u32)]) -> (usize, usize) {
    let Some(start) = cols.iter().position(|&(x0, x1, _)| x0.is_some() && x1.is_some()) else {
        return (0, 0);
    };
    let mut end = start;
    while end < cols.len() && cols[end].0.is_some() && cols[end].1.is_some() {
        end += 1;
    }
    (start, end)
}

#[inline]
fn row_is_opaque(row: &[u8]) -> bool {
    let (chunks, tail) = row.as_chunks::<16>();
    #[cfg(target_arch = "x86_64")]
    if !chunks.is_empty() {
        // SAFETY: SSE2 is baseline on x86_64.
        if !unsafe { row_is_opaque_sse2(chunks) } {
            return false;
        }
    }
    #[cfg(not(target_arch = "x86_64"))]
    for c in chunks {
        if (c[3] & c[7] & c[11] & c[15]) != 255 {
            return false;
        }
    }
    tail.as_chunks::<4>().0.iter().all(|p| p[3] == 255)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse2")]
unsafe fn row_is_opaque_sse2(chunks: &[[u8; 16]]) -> bool {
    use std::arch::x86_64::*;
    let mut acc = _mm_set1_epi8(-1);
    for c in chunks {
        // SAFETY: `c` is a 16-byte array valid for unaligned 128-bit load.
        let v = unsafe { _mm_loadu_si128(c.as_ptr().cast::<__m128i>()) };
        acc = _mm_and_si128(acc, v);
    }
    let alpha_mask = _mm_set1_epi32(0xff00_0000u32 as i32);
    let alphas = _mm_and_si128(acc, alpha_mask);
    _mm_movemask_epi8(_mm_cmpeq_epi32(alphas, alpha_mask)) == 0xffff
}

#[inline]
fn horiz_filter_opaque(row: &[u8], vcols: &[(u32, u32, u16)], out: &mut [u16]) {
    assert_eq!(out.len(), vcols.len() * 4);
    #[cfg(target_arch = "x86_64")]
    {
        // SAFETY: SSE2 is baseline on x86_64. The helper checks source indices in all builds.
        unsafe { horiz_filter_opaque_sse2(row, vcols, out) };
    }
    #[cfg(not(target_arch = "x86_64"))]
    for (&(o0, o1, fx), slot) in vcols.iter().zip(out.as_chunks_mut::<4>().0) {
        let (o0, o1, fx) = (o0 as usize, o1 as usize, fx as u32);
        let inv = 256 - fx;
        let (p0, p1) = (&row[o0..o0 + 4], &row[o1..o1 + 4]);
        slot[0] = (p0[0] as u32 * inv + p1[0] as u32 * fx) as u16;
        slot[1] = (p0[1] as u32 * inv + p1[1] as u32 * fx) as u16;
        slot[2] = (p0[2] as u32 * inv + p1[2] as u32 * fx) as u16;
        slot[3] = 0;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse2")]
unsafe fn horiz_filter_opaque_sse2(row: &[u8], vcols: &[(u32, u32, u16)], out: &mut [u16]) {
    use std::arch::x86_64::*;

    let zero = _mm_setzero_si128();
    let pixel = |offset: u32| {
        let start = offset as usize;
        i32::from_ne_bytes(row[start..start + 4].try_into().unwrap())
    };
    for (&(o0, o1, fx), dst) in vcols.iter().zip(out.as_chunks_mut::<4>().0) {
        let inv = 256i16 - fx as i16;
        let v0 = _mm_unpacklo_epi8(_mm_cvtsi32_si128(pixel(o0)), zero);
        let v1 = _mm_unpacklo_epi8(_mm_cvtsi32_si128(pixel(o1)), zero);
        let w0 = _mm_shufflelo_epi16::<0>(_mm_cvtsi32_si128(inv as i32));
        let w1 = _mm_shufflelo_epi16::<0>(_mm_cvtsi32_si128(fx as i32));
        let sum = _mm_add_epi16(_mm_mullo_epi16(v0, w0), _mm_mullo_epi16(v1, w1));
        // SAFETY: each destination is exactly four u16s, and the 8-byte store is unaligned.
        unsafe { _mm_storel_epi64(dst.as_mut_ptr().cast::<__m128i>(), sum) };
    }
}

#[inline]
fn vert_blend_opaque_row(dst: &mut [u32], top: &[u16], bot: &[u16], fy: u32) {
    assert_eq!(top.len(), dst.len() * 4);
    assert_eq!(bot.len(), dst.len() * 4);
    let inv_fy = 256 - fy;
    #[cfg(any(target_arch = "x86_64", all(target_arch = "aarch64", target_endian = "little")))]
    {
        let (chunks, tail) = dst.as_chunks_mut::<4>();
        let n_vec = chunks.len() * 4;
        #[cfg(target_arch = "x86_64")]
        if !chunks.is_empty() {
            // SAFETY: SSE2 is baseline on x86_64; `top` and `bot` have `dst.len() * 4 >= chunks.len() * 16` `u16`s.
            unsafe { vert_blend_opaque_sse2(chunks, top, bot, fy) };
        }
        #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
        if !chunks.is_empty() {
            // SAFETY: NEON is baseline on little-endian aarch64; `top` and `bot` have `dst.len() * 4 >= chunks.len() * 16` `u16`s.
            unsafe { vert_blend_opaque_neon(chunks, top, bot, fy) };
        }
        for (k, p) in tail.iter_mut().enumerate() {
            let o = (n_vec + k) * 4;
            let ch = |c: usize| (top[o + c] as u32 * inv_fy + bot[o + c] as u32 * fy + 32768) >> 16;
            *p = 0xff00_0000 | ch(2) << 16 | ch(1) << 8 | ch(0);
        }
    }
    #[cfg(not(any(target_arch = "x86_64", all(target_arch = "aarch64", target_endian = "little"))))]
    for (k, p) in dst.iter_mut().enumerate() {
        let o = k * 4;
        let ch = |c: usize| (top[o + c] as u32 * inv_fy + bot[o + c] as u32 * fy + 32768) >> 16;
        *p = 0xff00_0000 | ch(2) << 16 | ch(1) << 8 | ch(0);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse2")]
unsafe fn vert_blend_opaque_sse2(dst: &mut [[u32; 4]], top: &[u16], bot: &[u16], fy: u32) {
    use std::arch::x86_64::*;

    let inv_fy = 256 - fy;
    let weights = _mm_set1_epi32(((fy as i32) << 16) | inv_fy as i32);
    let sign_bit = _mm_set1_epi16(i16::MIN);
    let bias = _mm_set1_epi32(32768 * 256 + 32768);
    let alpha_ff = _mm_set1_epi32(0xff00_0000u32 as i32);

    let mut t_ptr = top.as_ptr().cast::<__m128i>();
    let mut b_ptr = bot.as_ptr().cast::<__m128i>();

    let blend2 = |t: __m128i, b: __m128i| {
        let ts = _mm_xor_si128(t, sign_bit);
        let bs = _mm_xor_si128(b, sign_bit);
        let p0 =
            _mm_srli_epi32::<16>(_mm_add_epi32(_mm_madd_epi16(_mm_unpacklo_epi16(ts, bs), weights), bias));
        let p1 =
            _mm_srli_epi32::<16>(_mm_add_epi32(_mm_madd_epi16(_mm_unpackhi_epi16(ts, bs), weights), bias));
        _mm_packs_epi32(p0, p1)
    };

    for chunk in dst {
        // SAFETY: caller ensures `top` and `bot` hold `dst.len() * 16` `u16` values (2 `__m128i` per chunk).
        let (t0, b0) = unsafe { (_mm_loadu_si128(t_ptr), _mm_loadu_si128(b_ptr)) };
        let (t1, b1) = unsafe { (_mm_loadu_si128(t_ptr.add(1)), _mm_loadu_si128(b_ptr.add(1))) };
        t_ptr = unsafe { t_ptr.add(2) };
        b_ptr = unsafe { b_ptr.add(2) };
        let packed = _mm_or_si128(_mm_packus_epi16(blend2(t0, b0), blend2(t1, b1)), alpha_ff);
        // SAFETY: `chunk` is 16 writable bytes.
        unsafe { _mm_storeu_si128(chunk.as_mut_ptr().cast::<__m128i>(), packed) };
    }
}

#[cfg(all(target_arch = "aarch64", target_endian = "little"))]
#[target_feature(enable = "neon")]
unsafe fn vert_blend_opaque_neon(dst: &mut [[u32; 4]], top: &[u16], bot: &[u16], fy: u32) {
    use std::arch::aarch64::*;

    let inv_fy = vdup_n_u16((256 - fy) as u16);
    let fy16 = vdup_n_u16(fy as u16);
    let round = vdupq_n_u32(32768);
    let alpha_ff = vdupq_n_u32(0xff00_0000);

    let mut t_ptr = top.as_ptr();
    let mut b_ptr = bot.as_ptr();
    let blend2 = |t: uint16x8_t, b: uint16x8_t| {
        let p0 =
            vshrn_n_u32::<16>(vmlal_u16(vmlal_u16(round, vget_low_u16(t), inv_fy), vget_low_u16(b), fy16));
        let p1 =
            vshrn_n_u32::<16>(vmlal_u16(vmlal_u16(round, vget_high_u16(t), inv_fy), vget_high_u16(b), fy16));
        vcombine_u16(p0, p1)
    };

    for chunk in dst {
        // SAFETY: caller ensures `top` and `bot` hold `dst.len() * 16` `u16` values.
        let (t0, b0) = unsafe { (vld1q_u16(t_ptr), vld1q_u16(b_ptr)) };
        let (t1, b1) = unsafe { (vld1q_u16(t_ptr.add(8)), vld1q_u16(b_ptr.add(8))) };
        t_ptr = unsafe { t_ptr.add(16) };
        b_ptr = unsafe { b_ptr.add(16) };
        let out = vorrq_u32(
            vreinterpretq_u32_u8(vcombine_u8(vmovn_u16(blend2(t0, b0)), vmovn_u16(blend2(t1, b1)))),
            alpha_ff,
        );
        // SAFETY: `chunk` is 16 writable bytes.
        unsafe { vst1q_u32(chunk.as_mut_ptr(), out) };
    }
}

struct HSlot {
    sy: usize,
    opaque: bool,
    buf: Vec<u16>,
}

impl HSlot {
    fn new() -> Self {
        Self { sy: usize::MAX, opaque: false, buf: Vec::new() }
    }

    fn load(&mut self, sy: usize, bytes: &[u8], iw: usize, vcols: &[(u32, u32, u16)]) {
        if self.sy == sy {
            return;
        }
        let row = &bytes[sy * iw * 4..(sy + 1) * iw * 4];
        self.sy = sy;
        self.opaque = row_is_opaque(row);
        if self.opaque {
            let need = vcols.len() * 4;
            if self.buf.len() != need {
                self.buf.resize(need, 0);
            }
            horiz_filter_opaque(row, vcols, &mut self.buf);
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn resample_color_stripe(
    bytes: &[u8],
    iw: usize,
    ih: usize,
    w: usize,
    ay: &Axis,
    crop_y: i64,
    cols: &[(Option<usize>, Option<usize>, u32)],
    vx0: usize,
    vx1: usize,
    vcols: &[(u32, u32, u16)],
    y_start: usize,
    dst_slice: &mut [u32],
) -> bool {
    let mut opaque = true;
    let mut s0 = HSlot::new();
    let mut s1 = HSlot::new();
    let row_of = |y: Option<usize>| y.map(|y| &bytes[y * iw * 4..(y + 1) * iw * 4]);

    for (dj, dst_row) in dst_slice.chunks_exact_mut(w).enumerate() {
        let j = (y_start + dj) as i64 + crop_y;
        let (y0, y1, fy) = atlas_texels(ay, j, ih);
        if let (Some(sy0), Some(sy1)) = (y0, y1) {
            if vx0 < vx1 {
                let (h0, h1, both_opaque) = if sy0 == sy1 {
                    if s1.sy == sy0 {
                        (s1.buf.as_slice(), s1.buf.as_slice(), s1.opaque)
                    } else {
                        s0.load(sy0, bytes, iw, vcols);
                        (s0.buf.as_slice(), s0.buf.as_slice(), s0.opaque)
                    }
                } else {
                    let swapped = if s0.sy == sy0 {
                        s1.load(sy1, bytes, iw, vcols);
                        false
                    } else if s1.sy == sy0 {
                        s0.load(sy1, bytes, iw, vcols);
                        true
                    } else if s0.sy == sy1 {
                        s1.load(sy0, bytes, iw, vcols);
                        true
                    } else if s1.sy == sy1 {
                        s0.load(sy0, bytes, iw, vcols);
                        false
                    } else {
                        s0.load(sy0, bytes, iw, vcols);
                        s1.load(sy1, bytes, iw, vcols);
                        false
                    };
                    if swapped {
                        (s1.buf.as_slice(), s0.buf.as_slice(), s0.opaque && s1.opaque)
                    } else {
                        (s0.buf.as_slice(), s1.buf.as_slice(), s0.opaque && s1.opaque)
                    }
                };
                if both_opaque {
                    let (r0, r1) = (row_of(y0), row_of(y1));
                    for x in 0..vx0 {
                        let (x0, x1, fx) = cols[x];
                        let (pixel, is_opaque) = sample_general_opt(r0, r1, x0, x1, fx, fy, false);
                        opaque &= is_opaque;
                        dst_row[x] = pixel;
                    }
                    vert_blend_opaque_row(&mut dst_row[vx0..vx1], h0, h1, fy);
                    for x in vx1..w {
                        let (x0, x1, fx) = cols[x];
                        let (pixel, is_opaque) = sample_general_opt(r0, r1, x0, x1, fx, fy, false);
                        opaque &= is_opaque;
                        dst_row[x] = pixel;
                    }
                    continue;
                }
            }
            let (r0, r1) =
                (&bytes[sy0 * iw * 4..(sy0 + 1) * iw * 4], &bytes[sy1 * iw * 4..(sy1 + 1) * iw * 4]);
            let inv_fy = 256 - fy;
            for (dst_px, &(x0, x1, fx)) in dst_row.iter_mut().zip(cols) {
                if let (Some(x0), Some(x1)) = (x0, x1) {
                    let (p00, p01) = (&r0[x0 * 4..x0 * 4 + 4], &r0[x1 * 4..x1 * 4 + 4]);
                    let (p10, p11) = (&r1[x0 * 4..x0 * 4 + 4], &r1[x1 * 4..x1 * 4 + 4]);
                    if (p00[3] & p01[3] & p10[3] & p11[3]) == 255 {
                        let inv_fx = 256 - fx;
                        let (w00, w01, w10, w11) = (inv_fx * inv_fy, fx * inv_fy, inv_fx * fy, fx * fy);
                        let ch = |c: usize| {
                            (p00[c] as u32 * w00
                                + p01[c] as u32 * w01
                                + p10[c] as u32 * w10
                                + p11[c] as u32 * w11
                                + 32768)
                                >> 16
                        };
                        *dst_px = 0xff00_0000 | ch(2) << 16 | ch(1) << 8 | ch(0);
                        continue;
                    }
                }
                let (pixel, is_opaque) = sample_general_opt(Some(r0), Some(r1), x0, x1, fx, fy, false);
                opaque &= is_opaque;
                *dst_px = pixel;
            }
            continue;
        }
        let (r0, r1) = (row_of(y0), row_of(y1));
        for (dst_px, &(x0, x1, fx)) in dst_row.iter_mut().zip(cols) {
            let (pixel, is_opaque) = sample_general_opt(r0, r1, x0, x1, fx, fy, false);
            opaque &= is_opaque;
            *dst_px = pixel;
        }
    }
    opaque
}

const GRAY: [f32; 3] = [0.2126, 0.7152, 0.0722];

#[inline]
fn sample_general_opt(
    r0: Option<&[u8]>,
    r1: Option<&[u8]>,
    x0: Option<usize>,
    x1: Option<usize>,
    fx: u32,
    fy: u32,
    grayscale: bool,
) -> (u32, bool) {
    let texel = |r: Option<&[u8]>, x: Option<usize>, c: usize| match (r, x) {
        (Some(r), Some(x)) => r[x * 4 + c] as u32,
        _ => 0,
    };
    let s: [u32; 4] = std::array::from_fn(|c| {
        let top = texel(r0, x0, c) * (256 - fx) + texel(r0, x1, c) * fx;
        let bot = texel(r1, x0, c) * (256 - fx) + texel(r1, x1, c) * fx;
        top * (256 - fy) + bot * fy
    });
    let k = 1. / (255. * 65536.);
    let (mut r, mut g, mut b, a) = (s[2] as f32 * k, s[1] as f32 * k, s[0] as f32 * k, s[3] as f32 * k);
    if grayscale {
        let l = r * GRAY[0] + g * GRAY[1] + b * GRAY[2];
        (r, g, b) = (l, l, l);
    }
    let q = |v: f32| (sat(v) * 255. + 0.5) as u32;
    let a8 = q(a);
    (a8 << 24 | q(r * a) << 16 | q(g * a) << 8 | q(b * a), a8 == 255)
}

const ATLAS_MIN: usize = 1024;

#[inline]
fn atlas_texels(axis: &Axis, i: i64, n: usize) -> (Option<usize>, Option<usize>, u32) {
    let (t0, f) = axis.raw_i64(i);
    let at = |t: i64| {
        if (0..n as i64).contains(&t) {
            Some(t as usize)
        } else if n >= ATLAS_MIN {
            Some(t.rem_euclid(n as i64) as usize)
        } else {
            None
        }
    };
    (at(t0), at(t0 + 1), f)
}

pub(crate) struct ImageDraw {
    pub copy: std::sync::Arc<ImageCopy>,
    pub origin: (i32, i32),
    pub opacity: u32,
    pub bounds_origin: [f32; 2],
    pub bounds_size: [f32; 2],
    pub radii: [f32; 4],
}

impl ImageDraw {
    pub fn new(copy: std::sync::Arc<ImageCopy>, origin: (i32, i32), img: &crate::Image) -> Self {
        let r = &img.corner_radii;
        Self {
            copy,
            origin,
            opacity: alpha16(img.opacity),
            bounds_origin: [img.bounds.origin.x.0, img.bounds.origin.y.0],
            bounds_size: [img.bounds.size.width.0, img.bounds.size.height.0],
            radii: [r.top_left.0, r.top_right.0, r.bottom_right.0, r.bottom_left.0],
        }
    }

    fn plain_columns(&self, y: i32, r: &IRect) -> (i32, i32) {
        let ([ox, oy], [w, h], py) = (self.bounds_origin, self.bounds_size, y as f32 + 0.5);
        let top = py < oy + h / 2.;
        let (rl, rr) = if top { (self.radii[0], self.radii[1]) } else { (self.radii[3], self.radii[2]) };
        let dy = if top { py - oy } else { oy + h - py };
        let a = if rl > 0. && dy < rl + 1. { ceil_i32(ox + rl + 0.5).clamp(r.x0, r.x1) } else { r.x0 };
        let b =
            if rr > 0. && dy < rr + 1. { (floor_i32(ox + w - rr - 1.5) + 1).clamp(a, r.x1) } else { r.x1 };
        (a, b)
    }

    pub fn draw(&self, t: &mut Target, r: IRect) {
        let rounded = self.radii.iter().any(|&v| v > 0.);
        let (x0, n) = ((r.x0 - self.origin.0) as usize, (r.x1 - r.x0) as usize);
        let copy = self.opacity >= ONE && self.copy.opaque;
        let blend_px =
            |dst: u32, s: u32, m: u32| over_pm8(dst, s >> 24, (s >> 16) & 0xff, (s >> 8) & 0xff, s & 0xff, m);
        for y in r.y0..r.y1 {
            let start = (y - self.origin.1) as usize * self.copy.w + x0;
            let src = &self.copy.px[start..start + n];
            let row = t.row(y, r.x0, r.x1);
            let (a, b) = if rounded { self.plain_columns(y, &r) } else { (r.x0, r.x1) };
            let (ia, ib) = ((a - r.x0) as usize, (b - r.x0) as usize);
            if copy {
                copy_rgb_span(&mut row[ia..ib], &src[ia..ib]);
            } else if self.opacity >= ONE {
                blend_pm8_opaque_span(&mut row[ia..ib], &src[ia..ib]);
            } else {
                for (p, &s) in row[ia..ib].iter_mut().zip(&src[ia..ib]) {
                    if (s >> 24) != 0 {
                        *p = blend_px(*p, s, self.opacity);
                    }
                }
            }
            for i in (0..ia).chain(ib..n) {
                let s = src[i];
                if (s >> 24) == 0 {
                    continue;
                }
                let d = quad_sdf(
                    [(r.x0 + i as i32) as f32 + 0.5, y as f32 + 0.5],
                    self.bounds_origin,
                    self.bounds_size,
                    &self.radii,
                );
                let m = ((self.opacity as f32) * sat(0.5 - d) + 0.5) as u32;
                if m != 0 {
                    row[i] = blend_px(row[i], s, m);
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn atlas_edges_wrap_and_premultiply_match_reference() {
        let solid = RenderImage::new([::image::Frame::new(::image::RgbaImage::from_fn(4, 4, |_, _| {
            ::image::Rgba([200, 100, 50, 255])
        }))]);
        let copy = ImageCopy::new(&solid, 0, false, 8, 8, [0., 0., 8., 8.]);
        assert!(!copy.opaque);
        assert_eq!(copy.px[3 * 8 + 3], 0xff_32_64_c8);
        assert_eq!((copy.px[3] >> 24, copy.px[3] & 0xff), (191, (200. * 0.75 * 0.75 + 0.5) as u32));
        assert_eq!(copy.px[0] >> 24, (255. * 0.5625 + 0.5) as u32);
        assert!(ImageCopy::new(&solid, 0, false, 4, 4, [0., 0., 4., 4.]).opaque);

        assert_eq!(atlas_texels(&Axis::new(0., 2048., 1024), 0, 1024), (Some(1023), Some(0), 192));
        let ax = Axis::new(0., 1000., 500);
        assert_eq!(
            (atlas_texels(&ax, 0, 500), atlas_texels(&ax, 999, 500)),
            ((None, Some(0), 192), (Some(499), None, 64))
        );

        for a in 0..=255u32 {
            for c in 0..=255u32 {
                let want = (sat((c as f32 / 255.) * (a as f32 / 255.)) * 255. + 0.5) as u32;
                let got = match a {
                    0 => 0,
                    255 => c,
                    _ => (c * a + 127) / 255,
                };
                assert_eq!(got, want, "c={c} a={a}");
            }
        }
    }

    #[test]
    fn fast_image_copy_matches_general_sampler_across_modes() {
        let mut buf = ::image::RgbaImage::from_fn(13, 11, |x, y| {
            let a = if (x + y) % 5 == 0 { ((x * 37) % 256) as u8 } else { 255 };
            ::image::Rgba([
                ((x * 23 + y * 7) % 256) as u8,
                ((x * 11 + y * 29) % 256) as u8,
                ((x * 41 + y * 13) % 256) as u8,
                a,
            ])
        });
        let mixed = RenderImage::new([::image::Frame::new(buf.clone())]);
        buf.pixels_mut().for_each(|p| p.0[3] = 255);
        let opaque_img = RenderImage::new([::image::Frame::new(buf)]);

        let reference = |img: &RenderImage, grayscale: bool, w: i32, h: i32, dst: [f32; 4]| {
            let (bytes, sz) = (img.as_bytes(0).unwrap(), img.size(0));
            let (iw, ih) = (sz.width.0 as usize, sz.height.0 as usize);
            let (ax, ay) = (Axis::new(dst[0], dst[2], iw as i32), Axis::new(dst[1], dst[3], ih as i32));
            let cols: Vec<_> = (0..w as i64).map(|i| atlas_texels(&ax, i, iw)).collect();
            let row = |y: Option<usize>| y.map(|y| &bytes[y * iw * 4..(y + 1) * iw * 4]);
            let (mut px, mut opaque) = (Vec::with_capacity((w * h) as usize), true);
            for j in 0..h as i64 {
                let (y0, y1, fy) = atlas_texels(&ay, j, ih);
                let (r0, r1) = (row(y0), row(y1));
                for &(x0, x1, fx) in &cols {
                    let (pixel, is_opaque) = sample_general_opt(r0, r1, x0, x1, fx, fy, grayscale);
                    opaque &= is_opaque;
                    px.push(pixel);
                }
            }
            (px, opaque)
        };

        for img in [&opaque_img, &mixed] {
            for grayscale in [false, true] {
                for (w, h, dst) in [
                    (13, 11, [0., 0., 13., 11.]),
                    (9, 7, [0., 0., 9., 7.]),
                    (21, 17, [0., 0., 21., 17.]),
                    (10, 8, [-1.5, 0.25, 13., 11.]),
                ] {
                    let got = ImageCopy::new(img, 0, grayscale, w, h, dst);
                    let (want_px, want_opaque) = reference(img, grayscale, w, h, dst);
                    assert_eq!((got.opaque, got.px.len()), (want_opaque, want_px.len()));
                    let exact = (w == 13 && h == 11 && dst == [0., 0., 13., 11.]) || grayscale;
                    for (&g, &wn) in got.px.iter().zip(&want_px) {
                        if exact {
                            assert_eq!(g, wn);
                        } else {
                            assert_eq!(g >> 24, wn >> 24);
                            assert!(
                                [16, 8, 0].iter().all(|&s| ((g >> s) & 0xff).abs_diff((wn >> s) & 0xff) <= 1)
                            );
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn parallel_image_copy_matches_single_threaded_bit_for_bit() {
        let mut buf = ::image::RgbaImage::from_fn(97, 73, |x, y| {
            ::image::Rgba([
                ((x * 19 + y * 31) % 256) as u8,
                ((x * 43 + y * 13) % 256) as u8,
                ((x * 7 + y * 53) % 256) as u8,
                255,
            ])
        });
        let opaque_img = RenderImage::new([::image::Frame::new(buf.clone())]);
        // Flip a few pixels in the middle rows to non-opaque so mixed-alpha stripes are also exercised.
        for y in [0u32, 31, 32, 72] {
            for x in (0..97u32).step_by(11) {
                buf.get_pixel_mut(x, y).0[3] = ((x * 29 + y * 17) % 255) as u8;
            }
        }
        let mixed_img = RenderImage::new([::image::Frame::new(buf)]);
        let pool = Pool::new(3);

        for img in [&opaque_img, &mixed_img] {
            for (w, h, dst) in [
                (256, 160, [0., 0., 256., 160.]),
                (211, 173, [-24.5, -18.25, 310., 240.]),
                (192, 192, [0., 0., 192., 192.]),
            ] {
                let single = ImageCopy::new_with_pool(img, 0, false, w, h, dst, [0, 0], None);
                let parallel = ImageCopy::new_with_pool(img, 0, false, w, h, dst, [0, 0], Some(&pool));
                assert_eq!(parallel.opaque, single.opaque);
                assert_eq!(parallel.w, single.w);
                assert_eq!(parallel.px, single.px);
            }
        }
    }

    #[test]
    fn row_opacity_tail_and_separable_simd_match_scalar_bit_for_bit() {
        // Non-opaque pixel strictly in the scalar tail (`x = iw - 1` for `iw in 1..=7`).
        for iw in 1..=7usize {
            let mut row = vec![255u8; iw * 4];
            assert!(row_is_opaque(&row), "iw={iw}");
            row[(iw - 1) * 4 + 3] = 200;
            assert!(!row_is_opaque(&row), "tail non-opaque iw={iw}");

            let mut img = ::image::RgbaImage::from_fn(iw as u32, 2, |x, y| {
                ::image::Rgba([((x * 41 + 10) % 256) as u8, ((y * 73 + 20) % 256) as u8, 120, 255])
            });
            img.get_pixel_mut((iw - 1) as u32, 0).0[3] = 128;
            let rimg = RenderImage::new([::image::Frame::new(img)]);
            let copy = ImageCopy::new(&rimg, 0, false, (iw * 2) as i32, 4, [0., 0., (iw * 2) as f32, 4.]);
            assert!(!copy.opaque, "iw={iw}");
        }

        // Direct bit-exactness of `horiz_filter_opaque` + `vert_blend_opaque_row` vs scalar integer math.
        let src0: Vec<u8> =
            (0..16 * 4).map(|i| if i % 4 == 3 { 255 } else { ((i * 53 + 17) % 256) as u8 }).collect();
        let src1: Vec<u8> =
            (0..16 * 4).map(|i| if i % 4 == 3 { 255 } else { ((i * 97 + 211) % 256) as u8 }).collect();
        for w in 0..=19usize {
            let vcols: Vec<(u32, u32, u16)> = (0..w)
                .map(|i| (((i * 3) % 16) as u32 * 4, ((i * 5 + 1) % 16) as u32 * 4, ((i * 37) % 256) as u16))
                .collect();
            let (mut h0, mut h1) = (vec![0u16; w * 4], vec![0u16; w * 4]);
            horiz_filter_opaque(&src0, &vcols, &mut h0);
            horiz_filter_opaque(&src1, &vcols, &mut h1);
            for fy in 0..=255u32 {
                let mut got = vec![0u32; w];
                vert_blend_opaque_row(&mut got, &h0, &h1, fy);
                let inv_fy = 256 - fy;
                let want: Vec<u32> = vcols
                    .iter()
                    .map(|&(o0, o1, fx)| {
                        let (o0, o1, fx) = (o0 as usize, o1 as usize, fx as u32);
                        let inv_fx = 256 - fx;
                        let ch = |c: usize| {
                            let top = src0[o0 + c] as u32 * inv_fx + src0[o1 + c] as u32 * fx;
                            let bot = src1[o0 + c] as u32 * inv_fx + src1[o1 + c] as u32 * fx;
                            (top * inv_fy + bot * fy + 32768) >> 16
                        };
                        0xff00_0000 | ch(2) << 16 | ch(1) << 8 | ch(0)
                    })
                    .collect();
                assert_eq!(got, want, "w={w} fy={fy}");
            }
        }
    }
}
