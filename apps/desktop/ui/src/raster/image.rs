// Adapted from GPUI (Apache-2.0): crates/gpui/src/platform/windows/shaders.hlsl (polychrome_sprite_fragment)
//! Images: resampled once to destination size (linear filtering matching GPUI's atlas sampler,
//! optional luminance grayscale), cached as premultiplied `0xAARRGGBB`, blitted with opacity and
//! rounded-corner SDF coverage.

use super::{
    Target,
    blend::{ONE, alpha16, copy_rgb_span, over_pm8, sat},
    items::{IRect, ceil_i32, floor_i32},
    quad::quad_sdf,
    sprite::Axis,
};
use crate::RenderImage;

#[derive(Clone, PartialEq, Eq, Hash, Debug)]
pub(crate) struct ImageKey {
    pub id: u64,
    pub frame: usize,
    pub grayscale: bool,
    pub w: i32,
    pub h: i32,
    pub bits: [u32; 4],
}

/// An image resampled to destination size: `0xAARRGGBB` premultiplied, rows top-down.
pub(crate) struct ImageCopy {
    pub w: usize,
    pub px: Vec<u32>,
    pub opaque: bool,
}

impl ImageCopy {
    pub fn bytes(&self) -> usize {
        self.px.len() * 4 + 64
    }

    pub fn new(image: &RenderImage, frame: usize, grayscale: bool, w: i32, h: i32, dst: [f32; 4]) -> Self {
        let (w, h) = (w.max(0) as usize, h.max(0) as usize);
        let Some(bytes) = image.as_bytes(frame) else {
            return Self { w, px: vec![0; w * h], opaque: false };
        };
        let size = image.size(frame);
        let (iw, ih) = (size.width.0.max(0) as usize, size.height.0.max(0) as usize);
        if iw == 0 || ih == 0 || bytes.len() < iw.saturating_mul(ih).saturating_mul(4) {
            return Self { w, px: vec![0; w * h], opaque: false };
        }
        if !grayscale
            && w == iw
            && h == ih
            && iw <= (1 << 24)
            && ih <= (1 << 24)
            && dst == [0., 0., iw as f32, ih as f32]
        {
            return Self::copy_one_to_one(bytes, w, h);
        }
        let ax = Axis::new(dst[0], dst[2], iw as i32);
        let ay = Axis::new(dst[1], dst[3], ih as i32);
        let cols: Vec<_> = (0..w as i32).map(|i| atlas_texels(&ax, i, iw)).collect();
        let mut px = Vec::with_capacity(w * h);
        let mut opaque = true;
        let row = |y: Option<usize>| y.map(|y| &bytes[y * iw * 4..(y + 1) * iw * 4]);
        for j in 0..h as i32 {
            let (y0, y1, fy) = atlas_texels(&ay, j, ih);
            let (r0, r1) = (row(y0), row(y1));
            let inv_fy = 256 - fy;
            if !grayscale && let (Some(r0), Some(r1)) = (r0, r1) {
                for &(x0, x1, fx) in &cols {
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
                            px.push(0xff00_0000 | ch(2) << 16 | ch(1) << 8 | ch(0));
                            continue;
                        }
                    }
                    let (pixel, is_opaque) = sample_general_opt(Some(r0), Some(r1), x0, x1, fx, fy, false);
                    opaque &= is_opaque;
                    px.push(pixel);
                }
                continue;
            }
            for &(x0, x1, fx) in &cols {
                let (pixel, is_opaque) = sample_general_opt(r0, r1, x0, x1, fx, fy, grayscale);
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
fn atlas_texels(axis: &Axis, i: i32, n: usize) -> (Option<usize>, Option<usize>, u32) {
    let (t0, f) = axis.raw(i);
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
    pub fn new(
        copy: std::sync::Arc<ImageCopy>,
        origin: (i32, i32),
        opacity: f32,
        img: &crate::Image,
    ) -> Self {
        let r = &img.corner_radii;
        Self {
            copy,
            origin,
            opacity: alpha16(opacity),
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
        for y in r.y0..r.y1 {
            let start = (y - self.origin.1) as usize * self.copy.w + x0;
            let src = &self.copy.px[start..start + n];
            let row = t.row(y, r.x0, r.x1);
            let (a, b) = if rounded { self.plain_columns(y, &r) } else { (r.x0, r.x1) };
            let (ia, ib) = ((a - r.x0) as usize, (b - r.x0) as usize);
            if copy {
                copy_rgb_span(&mut row[ia..ib], &src[ia..ib]);
            } else {
                for (p, &s) in row[ia..ib].iter_mut().zip(&src[ia..ib]) {
                    let al = s >> 24;
                    if al != 0 {
                        *p = over_pm8(*p, al, (s >> 16) & 0xff, (s >> 8) & 0xff, s & 0xff, self.opacity);
                    }
                }
            }
            for i in (0..ia).chain(ib..n) {
                let s = src[i];
                let al = s >> 24;
                if al == 0 {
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
                    row[i] = over_pm8(row[i], al, (s >> 16) & 0xff, (s >> 8) & 0xff, s & 0xff, m);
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
            let af = a as f32 / 255.;
            for c in 0..=255u32 {
                let want = (sat((c as f32 / 255.) * af) * 255. + 0.5) as u32;
                let got = if a == 255 {
                    c
                } else if a == 0 {
                    0
                } else {
                    (c * a + 127) / 255
                };
                assert_eq!(got, want, "c={c} a={a}");
            }
        }
    }

    #[test]
    fn fast_image_copy_matches_general_sampler_across_modes() {
        let mut buf = ::image::RgbaImage::new(13, 11);
        for (x, y, p) in buf.enumerate_pixels_mut() {
            let a = if (x + y) % 5 == 0 { ((x * 37) % 256) as u8 } else { 255 };
            *p = ::image::Rgba([
                ((x * 23 + y * 7) % 256) as u8,
                ((x * 11 + y * 29) % 256) as u8,
                ((x * 41 + y * 13) % 256) as u8,
                a,
            ]);
        }
        let mixed = RenderImage::new([::image::Frame::new(buf.clone())]);
        buf.pixels_mut().for_each(|p| p.0[3] = 255);
        let opaque_img = RenderImage::new([::image::Frame::new(buf)]);

        let reference = |img: &RenderImage, grayscale: bool, w: i32, h: i32, dst: [f32; 4]| {
            let (bytes, sz) = (img.as_bytes(0).unwrap(), img.size(0));
            let (iw, ih) = (sz.width.0 as usize, sz.height.0 as usize);
            let (ax, ay) = (Axis::new(dst[0], dst[2], iw as i32), Axis::new(dst[1], dst[3], ih as i32));
            let cols: Vec<_> = (0..w).map(|i| atlas_texels(&ax, i, iw)).collect();
            let row = |y: Option<usize>| y.map(|y| &bytes[y * iw * 4..(y + 1) * iw * 4]);
            let (mut px, mut opaque) = (Vec::with_capacity((w * h) as usize), true);
            for j in 0..h {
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
}
