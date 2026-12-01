//! Integer pixel geometry (`IRect`, GPU top-left edge/clip spans), fast non-cryptographic hashing
//! (`mix`, `FastHasher`), and scene primitive resolution (`Item`, `resolve`).

use super::quad::opaque_core;
use super::tiles::TILE;
use crate::{Background, BackgroundTag, Bounds, Corners, Hsla, Primitive, ScaledPixels};
use std::hash::{BuildHasherDefault, Hasher};

// ── Fast hash ───────────────────────────────────────────────────────────────────────────────────────

const K: u64 = 0x9E37_79B9_7F4A_7C15;

#[inline(always)]
pub(crate) fn mix(h: u64, word: u64) -> u64 {
    (h ^ word).wrapping_mul(K).rotate_left(29)
}

#[inline(always)]
pub(crate) fn mix_f2(h: u64, a: f32, b: f32) -> u64 {
    mix(h, (a.to_bits() as u64) << 32 | b.to_bits() as u64)
}

#[inline(always)]
pub(crate) fn mix_f4(h: u64, a: f32, b: f32, c: f32, d: f32) -> u64 {
    mix_f2(mix_f2(h, a, b), c, d)
}

#[inline(always)]
pub(crate) fn finish(mut h: u64) -> u64 {
    h ^= h >> 33;
    h = h.wrapping_mul(0xFF51_AFD7_ED55_8CCD);
    h ^= h >> 33;
    h
}

/// A `Hasher` built on `mix`, for the renderer's hash maps.
#[derive(Default, Clone, Copy)]
pub struct FastHasher(u64);

impl Hasher for FastHasher {
    fn finish(&self) -> u64 {
        finish(self.0)
    }

    fn write(&mut self, bytes: &[u8]) {
        let (chunks, rest) = bytes.as_chunks::<8>();
        for c in chunks {
            self.0 = mix(self.0, u64::from_le_bytes(*c));
        }
        if !rest.is_empty() {
            let mut w = [0u8; 8];
            w[..rest.len()].copy_from_slice(rest);
            self.0 = mix(self.0, u64::from_le_bytes(w) ^ (rest.len() as u64) << 56);
        }
    }

    fn write_u8(&mut self, i: u8) {
        self.0 = mix(self.0, i as u64);
    }
    fn write_u32(&mut self, i: u32) {
        self.0 = mix(self.0, i as u64);
    }
    fn write_u64(&mut self, i: u64) {
        self.0 = mix(self.0, i);
    }
    fn write_usize(&mut self, i: usize) {
        self.0 = mix(self.0, i as u64);
    }
}

pub type FastBuild = BuildHasherDefault<FastHasher>;

// ── Pixel geometry & coverage spans ─────────────────────────────────────────────────────────────────

/// A rectangle of whole device pixels, `x0..x1` by `y0..y1` (exclusive ends).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub(crate) struct IRect {
    pub x0: i32,
    pub y0: i32,
    pub x1: i32,
    pub y1: i32,
}

impl IRect {
    pub const EMPTY: IRect = IRect { x0: 0, y0: 0, x1: 0, y1: 0 };

    pub fn new(x0: i32, y0: i32, x1: i32, y1: i32) -> Self {
        Self { x0, y0, x1, y1 }
    }

    pub fn is_empty(&self) -> bool {
        self.x0 >= self.x1 || self.y0 >= self.y1
    }

    pub fn intersect(&self, o: &IRect) -> IRect {
        IRect { x0: self.x0.max(o.x0), y0: self.y0.max(o.y0), x1: self.x1.min(o.x1), y1: self.y1.min(o.y1) }
    }

    pub fn contains(&self, o: &IRect) -> bool {
        !self.is_empty() && self.x0 <= o.x0 && self.y0 <= o.y0 && self.x1 >= o.x1 && self.y1 >= o.y1
    }

    pub fn width(&self) -> i32 {
        self.x1 - self.x0
    }

    pub fn height(&self) -> i32 {
        self.y1 - self.y0
    }
}

/// `v.ceil() as i32` without a libm call; saturates like `as`.
#[inline(always)]
pub(crate) fn ceil_i32(v: f32) -> i32 {
    let i = v as i32;
    if (i as f32) < v { i.saturating_add(1) } else { i }
}

/// `v.floor() as i32`, likewise.
#[inline(always)]
pub(crate) fn floor_i32(v: f32) -> i32 {
    let i = v as i32;
    if (i as f32) > v { i.saturating_sub(1) } else { i }
}

#[inline(always)]
fn first_centre_at_or_after(v: f32) -> i32 {
    const LIMIT: f32 = (1 << 22) as f32;
    let k = floor_i32(v.clamp(-LIMIT, LIMIT) * 256. + 0.5);
    (k + 127) >> 8
}

/// Pixels whose centre `i + 0.5` lies in `[lo, hi)` (top-left fill rule, 1/256 px fixed-point snap).
#[inline]
pub(crate) fn raster_span(lo: f32, hi: f32) -> (i32, i32) {
    (first_centre_at_or_after(lo), first_centre_at_or_after(hi))
}

/// Pixel rectangle of `b` under the GPU top-left fill rule.
#[inline]
pub(crate) fn bounds_rect(b: &Bounds<ScaledPixels>) -> IRect {
    let (x0, x1) = raster_span(b.origin.x.0, b.origin.x.0 + b.size.width.0);
    let (y0, y1) = raster_span(b.origin.y.0, b.origin.y.0 + b.size.height.0);
    IRect::new(x0, y0, x1, y1)
}

#[cfg(test)]
pub(crate) fn pixel_rect(bounds: &Bounds<ScaledPixels>, clip: &Bounds<ScaledPixels>) -> IRect {
    bounds_rect(bounds).intersect(&bounds_rect(clip))
}

// ── Scene primitive resolution ──────────────────────────────────────────────────────────────────────

/// One primitive resolved for tile binning.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct Item {
    pub rect: IRect,
    pub opaque: IRect,
    pub sig: u64,
    pub tiles: [u16; 4],
}

#[inline]
fn is_pos(v: f32) -> bool {
    v > 0.
}

#[inline]
fn mix_bounds(h: u64, b: &Bounds<ScaledPixels>) -> u64 {
    mix_f4(h, b.origin.x.0, b.origin.y.0, b.size.width.0, b.size.height.0)
}

#[inline]
fn mix_rect(h: u64, r: &IRect) -> u64 {
    let p = |a: i32, b: i32| (a as u32 as u64) << 32 | b as u32 as u64;
    mix(mix(h, p(r.x0, r.y0)), p(r.x1, r.y1))
}

#[inline]
fn mix_hsla(h: u64, c: &Hsla) -> u64 {
    mix_f4(h, c.h, c.s, c.l, c.a)
}

#[inline]
fn mix_corners(h: u64, c: &Corners<ScaledPixels>) -> u64 {
    mix_f4(h, c.top_left.0, c.top_right.0, c.bottom_right.0, c.bottom_left.0)
}

fn mix_background(mut h: u64, b: &Background) -> u64 {
    h = mix_hsla(mix(h, b.tag as u64 | (b.color_space as u64) << 8), &b.solid);
    if b.tag != BackgroundTag::Solid {
        h = mix(h, b.gradient_angle_or_pattern_height.to_bits() as u64);
        for s in &b.colors {
            h = mix(mix_hsla(h, &s.color), s.percentage.to_bits() as u64);
        }
    }
    h
}

/// Shadow bounds expanded by three blur radii (the shader's margin).
pub(crate) fn shadow_bounds(b: &Bounds<ScaledPixels>, blur: f32) -> Bounds<ScaledPixels> {
    let m = 3.0 * blur;
    let mut out = *b;
    out.origin.x.0 -= m;
    out.origin.y.0 -= m;
    out.size.width.0 += 2.0 * m;
    out.size.height.0 += 2.0 * m;
    out
}

struct Clips {
    frame: IRect,
    last: Option<([u32; 4], IRect, IRect)>,
}

impl Clips {
    #[inline]
    fn resolve_clip(&mut self, clip: &Bounds<ScaledPixels>) -> (IRect, IRect) {
        let key = [clip.origin.x.0, clip.origin.y.0, clip.size.width.0, clip.size.height.0].map(f32::to_bits);
        match self.last {
            Some((k, raw, clipped)) if k == key => (raw, clipped),
            _ => {
                let raw = bounds_rect(clip);
                let clipped = raw.intersect(&self.frame);
                self.last = Some((key, raw, clipped));
                (raw, clipped)
            }
        }
    }

    #[inline]
    fn rect(&mut self, bounds: &Bounds<ScaledPixels>, clip: &Bounds<ScaledPixels>) -> IRect {
        self.rect_with_raw(bounds, clip).0
    }

    #[inline]
    fn rect_with_raw(
        &mut self,
        bounds: &Bounds<ScaledPixels>,
        clip: &Bounds<ScaledPixels>,
    ) -> (IRect, IRect) {
        let (raw, clipped) = self.resolve_clip(clip);
        (if clipped.is_empty() { IRect::EMPTY } else { bounds_rect(bounds).intersect(&clipped) }, raw)
    }
}

/// Resolves `prims` into `out`; primitives drawing nothing inside `frame` get `Item::default()`.
pub(crate) fn resolve(prims: &[Primitive], frame: IRect, out: &mut [Item]) {
    debug_assert_eq!(prims.len(), out.len());
    let mut clips = Clips { frame, last: None };
    macro_rules! clip_or_skip {
        ($bounds:expr, $clip:expr) => {{
            let r = clips.rect($bounds, $clip);
            if r.is_empty() {
                continue;
            }
            r
        }};
    }
    for (p, out) in prims.iter().zip(out.iter_mut()) {
        *out = Item::default();
        let (rect, opaque, sig) = match p {
            Primitive::Quad(q) => {
                if q.background.is_transparent()
                    && !(q.border_color.a > 0. && q.border_widths.any(|w| w.0 > 0.))
                {
                    continue;
                }
                let rect = clip_or_skip!(&q.bounds, &q.clip);
                let w = &q.border_widths;
                let h = mix_corners(
                    mix_hsla(
                        mix_background(mix_bounds(mix_rect(1, &rect), &q.bounds), &q.background),
                        &q.border_color,
                    ),
                    &q.corner_radii,
                );
                let h = mix(mix_f4(h, w.top.0, w.right.0, w.bottom.0, w.left.0), q.border_style as u64);
                (rect, opaque_core(q, rect), h)
            }
            Primitive::Shadow(s) => {
                if s.color.a <= 0. || !is_pos(s.blur_radius.0) {
                    continue;
                }
                let rect = clip_or_skip!(&shadow_bounds(&s.bounds, s.blur_radius.0), &s.clip);
                let h = mix_corners(mix_bounds(mix_rect(2, &rect), &s.bounds), &s.corner_radii);
                (rect, IRect::EMPTY, mix(mix_hsla(h, &s.color), s.blur_radius.0.to_bits() as u64))
            }
            Primitive::MonoSprite(s) => {
                if s.color.a <= 0. {
                    continue;
                }
                let rect = clip_or_skip!(&s.bounds, &s.clip);
                let h = mix_hsla(mix_bounds(mix_rect(3, &rect), &s.bounds), &s.color);
                (rect, IRect::EMPTY, mix(h, s.mask.id << 1 | (s.kind == crate::SpriteKind::Svg) as u64))
            }
            Primitive::ColorSprite(s) => {
                if !is_pos(s.opacity) {
                    continue;
                }
                let rect = clip_or_skip!(&s.bounds, &s.clip);
                let h = mix(mix_bounds(mix_rect(4, &rect), &s.bounds), s.mask.id);
                (rect, IRect::EMPTY, mix(h, s.opacity.to_bits() as u64))
            }
            Primitive::Image(m) => {
                if !is_pos(m.opacity) {
                    continue;
                }
                let rect = clip_or_skip!(&m.bounds, &m.clip);
                let h = mix_corners(mix_bounds(mix_rect(5, &rect), &m.bounds), &m.corner_radii);
                let h = mix(mix(h, m.image.id.0), m.frame as u64 | (m.grayscale as u64) << 63);
                (rect, IRect::EMPTY, mix(h, m.opacity.to_bits() as u64))
            }
            Primitive::Path(p) => {
                if p.paint.is_transparent() {
                    continue;
                }
                let (rect, raw_clip) = clips.rect_with_raw(&p.bounds, &p.clip);
                if rect.is_empty() {
                    continue;
                }
                let h = mix_bounds(mix_rect(mix_bounds(mix_rect(6, &rect), &p.bounds), &raw_clip), &p.clip);
                (rect, IRect::EMPTY, mix_background(mix(h, p.path.geometry_hash()), &p.paint))
            }
            Primitive::Underline(u) => {
                if u.color.a <= 0. {
                    continue;
                }
                let rect = clip_or_skip!(&u.bounds, &u.clip);
                let h = mix_hsla(mix_bounds(mix_rect(7, &rect), &u.bounds), &u.color);
                (rect, IRect::EMPTY, mix(h, u.thickness.0.to_bits() as u64 | (u.wavy as u64) << 32))
            }
        };
        let t = TILE - 1;
        let tiles = [rect.x0 >> 6, rect.y0 >> 6, (rect.x1 + t) >> 6, (rect.y1 + t) >> 6].map(|v| v as u16);
        *out = Item { rect, opaque, sig: finish(sig), tiles };
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn spans_follow_pixel_centres() {
        for (lo, hi, want) in [
            (10., 20., (10, 20)),
            (10.5, 20.5, (10, 20)),
            (10.6, 20.4, (11, 20)),
            (384., 385.5, (384, 385)),
            (1702.5, 1704., (1702, 1704)),
            (1553.5001, 1555., (1553, 1555)),
            (10.5 + 1. / 512. + 1e-4, 20.5 - 1. / 600., (11, 20)),
            (284.999_97, 318., (285, 318)),
            (-0.5, -10.5, (-1, -11)),
            (f32::NAN, 1e12, (0, 1 << 22)),
        ] {
            assert_eq!(raster_span(lo, hi), want, "({lo}, {hi})");
        }
        assert!(IRect::new(0, 0, 4, 4).contains(&IRect::new(1, 1, 4, 4)));
        assert!(!IRect::EMPTY.contains(&IRect::EMPTY));
        for v in [0., 0.5, -0.5, 1.0, -1.0, 2.25, -2.25, 1e9, -1e9, 3e10, f32::MIN_POSITIVE, -0.0] {
            assert_eq!(ceil_i32(v), v.ceil() as i32, "{v}");
            assert_eq!(floor_i32(v), v.floor() as i32, "{v}");
        }
    }
}
