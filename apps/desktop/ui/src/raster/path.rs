// Adapted from GPUI (Apache-2.0): crates/gpui/src/platform/windows/shaders.hlsl (underline_fragment)
//! Paths (4x MSAA coverage via tiny-skia aliased fills or GPU-exact 4x MSAA triangle rasterizer),
//! geometry hashing, and underlines (straight and wavy).

use super::{
    Target,
    blend::{ONE, Src, Tint, alpha16, fill_rect, sat},
    gradient::GradientSpan,
    items::{IRect, bounds_rect, finish, mix, mix_f2},
    sprite::{AlphaLut, draw_mask},
};
use crate::{Bounds, FillRule, LineCap, LineJoin, PathData, PathKind, Point, ScaledPixels, Underline};

// ── 4x MSAA triangle rasterizer ─────────────────────────────────────────────────────────────────────

const SAMPLES: [(i64, i64); 4] = [(-32, -96), (96, -32), (-96, 32), (32, 96)];
const COUNT_MAX: u8 = 3;
const LIMIT: f32 = (1 << 22) as f32;

#[inline]
fn fixed(v: f32) -> i64 {
    let s = v.clamp(-LIMIT, LIMIT) * 256. + 0.5;
    let i = s as i64;
    if (i as f32) > s { i - 1 } else { i }
}

#[derive(Clone, Copy)]
struct Edge {
    ax: i64,
    ay: i64,
    dx: i64,
    dy: i64,
    min: i64,
}

impl Edge {
    fn new(a: (i64, i64), b: (i64, i64)) -> Self {
        let (dx, dy) = (b.0 - a.0, b.1 - a.1);
        let top_left = dy < 0 || (dy == 0 && dx > 0);
        Self { ax: a.0, ay: a.1, dx, dy, min: if top_left { 0 } else { 1 } }
    }

    #[inline(always)]
    fn eval(&self, x: i64, y: i64) -> i64 {
        self.dx * (y - self.ay) - self.dy * (x - self.ax) - self.min
    }

    /// How far the edge moves to the right per unit down: `None` for a horizontal edge.
    fn slope(&self) -> Option<f64> {
        (self.dy != 0).then_some(self.dx as f64 / self.dy as f64)
    }
}

type Tri = ([(i64, i64); 3], [Edge; 3]);

fn tri_setup(t: &[Point<ScaledPixels>; 3]) -> Option<Tri> {
    let mut v = t.map(|p| (fixed(p.x.0), fixed(p.y.0)));
    let area = (v[1].0 - v[0].0) * (v[2].1 - v[0].1) - (v[1].1 - v[0].1) * (v[2].0 - v[0].0);
    if area == 0 {
        return None;
    }
    if area < 0 {
        v.swap(1, 2);
    }
    Some((v, [Edge::new(v[0], v[1]), Edge::new(v[1], v[2]), Edge::new(v[2], v[0])]))
}

/// 4x MSAA triangle sample counts (2 bits per sample, saturating at 3), clipped per sample.
fn triangle_coverage(triangles: &[Point<ScaledPixels>], clip: [f32; 4], rect: IRect) -> Vec<u8> {
    let (w, h) = (rect.width().max(0) as usize, rect.height().max(0) as usize);
    let mut bits = vec![0u8; w * h];
    let clip = clip.map(fixed);
    for t in triangles.as_chunks::<3>().0 {
        let Some((v, edges)) = tri_setup(t) else { continue };
        let slopes = edges.map(|e| e.slope());
        let steps = edges.map(|e| -256 * e.dy);
        let ymin = v[0].1.min(v[1].1).min(v[2].1).max(clip[1]);
        let ymax = v[0].1.max(v[1].1).max(v[2].1).min(clip[3]);
        let xmin = v[0].0.min(v[1].0).min(v[2].0).max(clip[0]);
        let xmax = v[0].0.max(v[1].0).max(v[2].0).min(clip[2]);
        if ymin > ymax || xmin > xmax {
            continue;
        }
        let j0 = (((ymin - 128 - 96) >> 8) as i32).max(rect.y0);
        let j1 = ((((ymax - 128 + 96) >> 8) + 1) as i32).min(rect.y1);
        for j in j0..j1 {
            let row = (j - rect.y0) as usize * w;
            for (k, &(ox, oy)) in SAMPLES.iter().enumerate() {
                let sy = j as i64 * 256 + 128 + oy;
                // Above or below the triangle, an almost level edge can meet the row billions of pixels away.
                if sy < ymin || sy > ymax || sy >= clip[3] {
                    continue;
                }
                let (mut lo, mut hi) = (xmin as f64, xmax as f64);
                for (e, slope) in edges.iter().zip(slopes) {
                    if let Some(slope) = slope {
                        let x = e.ax as f64 + (sy - e.ay) as f64 * slope;
                        if e.dy < 0 {
                            if x > lo {
                                lo = x;
                            }
                        } else if x < hi {
                            hi = x;
                        }
                    }
                }
                // Rounding moves `lo` and `hi` by less than two units of 1/256 pixel. Widened by two, they hold every
                // covered sample. The exact edge tests below then drop what is not covered, from both ends.
                let off = 128 + ox;
                let first = |x: i64| ((x - off + 255) >> 8) as i32;
                let i0 = first(lo as i64 - 2).max(first(clip[0])).max(rect.x0);
                let i1 = first(hi as i64 + 2).min(first(clip[2])).min(rect.x1);
                if i0 >= i1 {
                    continue;
                }
                let outside = |e: [i64; 3]| (e[0] | e[1] | e[2]) < 0;
                let span = &mut bits[row + (i0 - rect.x0) as usize..row + (i1 - rect.x0) as usize];
                let (mut a, mut b) = (0, span.len());
                let left = edges.map(|e| e.eval(i0 as i64 * 256 + off, sy));
                let mut e = left;
                while a < b && outside(e) {
                    a += 1;
                    e = std::array::from_fn(|n| e[n] + steps[n]);
                }
                if a == b {
                    continue;
                }
                e = std::array::from_fn(|n| left[n] + steps[n] * (b as i64 - 1));
                while a < b && outside(e) {
                    b -= 1;
                    e = std::array::from_fn(|n| e[n] - steps[n]);
                }
                // A triangle is convex: every sample between two covered ones is covered.
                let (full, one) = (COUNT_MAX << (2 * k), 1u8 << (2 * k));
                for v in &mut span[a..b] {
                    *v += if *v & full == full { 0 } else { one };
                }
            }
        }
    }
    bits
}

// ── Path geometry hash, mask, paint & underlines ────────────────────────────────────────────────────

/// A hash of everything about a path's geometry that affects its coverage.
pub(crate) fn compute_geometry_hash(p: &PathData) -> u64 {
    let mut h = 0x5157_4a5e_u64;
    for c in &p.contours {
        h = mix(h, c.points.len() as u64 | (c.closed as u64) << 63);
        for pt in &c.points {
            h = mix_f2(h, pt.x.0, pt.y.0);
        }
    }
    match &p.kind {
        PathKind::Fill(rule) => h = mix(h, *rule as u64),
        PathKind::Triangles => match &p.outline {
            Some((outline, scale_factor)) => {
                h = mix(mix(h, 0x7e2 | (outline.len() as u64) << 12), scale_factor.to_bits() as u64);
                for pt in outline {
                    h = mix_f2(h, pt.x.0, pt.y.0);
                }
            }
            None => {
                h = mix(h, 0x7e1 | (p.triangles().len() as u64) << 12);
                for pt in p.triangles() {
                    h = mix_f2(h, pt.x.0, pt.y.0);
                }
            }
        },
        PathKind::Stroke(s) => {
            h = mix(mix_f2(h, s.width.0, s.miter_limit), 16 | (s.cap as u64) << 8 | (s.join as u64) << 4);
            if let Some(d) = &s.dash {
                for v in d {
                    h = mix(h, v.0.to_bits() as u64);
                }
            }
        }
    }
    finish(h)
}

/// SVG miter limit matching lyon's `miter_limit` (`2 * lyon_limit`).
pub(crate) fn svg_miter_limit(lyon_limit: f32) -> f32 {
    lyon_limit * 2.
}

/// A path's 4x MSAA coverage over `rect`, one byte per pixel.
pub(crate) struct PathMask {
    pub rect: IRect,
    pub data: Vec<u8>,
    /// The path's own bounds, if they were not known when it went into the scene.
    pub bounds: Option<Bounds<ScaledPixels>>,
}

const MSAA_4X: [(f32, f32); 4] =
    [(-2. / 16., -6. / 16.), (6. / 16., -2. / 16.), (-6. / 16., 2. / 16.), (2. / 16., 6. / 16.)];

impl PathMask {
    pub fn bytes(&self) -> usize {
        self.data.len() + 64
    }

    pub fn new(p: &PathData, rect: IRect, clip: [f32; 4]) -> Self {
        if p.kind == PathKind::Triangles {
            let t = p.tessellation();
            let rect = t.bounds.map_or(rect, |b| rect.intersect(&bounds_rect(&b)));
            return Self { rect, data: triangle_coverage(&t.triangles, clip, rect), bounds: t.bounds };
        }
        let (w, h) = (rect.width().max(0) as u32, rect.height().max(0) as u32);
        let len = w as usize * h as usize;
        let empty = || Self { rect, data: vec![0; len], bounds: None };
        let Some(mut mask) = tiny_skia::Mask::new(w, h) else { return empty() };
        let (ox, oy) = (rect.x0 as f32, rect.y0 as f32);
        let mut b = tiny_skia::PathBuilder::new();
        for c in &p.contours {
            let mut pts = c.points.iter();
            let Some(first) = pts.next() else { continue };
            b.move_to(first.x.0 - ox, first.y.0 - oy);
            for pt in pts {
                b.line_to(pt.x.0 - ox, pt.y.0 - oy);
            }
            if c.closed {
                b.close();
            }
        }
        let Some(path) = b.finish() else { return empty() };
        let (path, rule) = match &p.kind {
            PathKind::Fill(rule) => (
                Some(path),
                match rule {
                    FillRule::NonZero => tiny_skia::FillRule::Winding,
                    FillRule::EvenOdd => tiny_skia::FillRule::EvenOdd,
                },
            ),
            PathKind::Triangles => unreachable!(),
            PathKind::Stroke(s) => {
                let stroke = tiny_skia::Stroke {
                    width: s.width.0,
                    miter_limit: svg_miter_limit(s.miter_limit),
                    line_cap: match s.cap {
                        LineCap::Butt => tiny_skia::LineCap::Butt,
                        LineCap::Square => tiny_skia::LineCap::Square,
                        LineCap::Round => tiny_skia::LineCap::Round,
                    },
                    line_join: match s.join {
                        LineJoin::Miter => tiny_skia::LineJoin::Miter,
                        LineJoin::Bevel => tiny_skia::LineJoin::Bevel,
                        LineJoin::Round => tiny_skia::LineJoin::Round,
                    },
                    dash: s
                        .dash
                        .as_ref()
                        .and_then(|d| tiny_skia::StrokeDash::new(d.iter().map(|v| v.0).collect(), 0.)),
                };
                (path.stroke(&stroke, 1.0), tiny_skia::FillRule::Winding)
            }
        };
        let Some(path) = path else { return empty() };
        let mut samples = vec![0u8; len];
        for (k, (dx, dy)) in MSAA_4X.into_iter().enumerate() {
            mask.clear();
            mask.fill_path(&path, rule, false, tiny_skia::Transform::from_translate(-dx, -dy));
            for (s, &m) in samples.iter_mut().zip(mask.data()) {
                *s |= ((m != 0) as u8) << (2 * k);
            }
        }
        Self { rect, data: samples, bounds: None }
    }
}

fn covered_samples(b: u8) -> usize {
    (0..4).filter(|k| (b >> (2 * k)) & COUNT_MAX != 0).count()
}

pub(crate) fn coverage_of(b: u8) -> u8 {
    [0, 64, 128, 191, 255][covered_samples(b)]
}

pub(crate) fn sample_lut(a: f32, tint: &Tint) -> AlphaLut {
    let a = sat(a);
    let mut level = [0u32; 4];
    for n in 1..4 {
        level[n] = ((a + level[n - 1] as f32 / 255. * (1. - a)) * 255. + 0.5) as u32;
    }
    AlphaLut::from_alphas(
        std::array::from_fn(|b| {
            let sum: u32 = (0..4).map(|k| level[(b >> (2 * k)) & COUNT_MAX as usize]).sum();
            alpha16(((sum + 2) / 4) as f32 / 255.)
        }),
        tint,
    )
}

pub(crate) enum PathPaint {
    Solid(Box<AlphaLut>, Tint),
    Gradient(GradientSpan),
}

pub(crate) fn draw(t: &mut Target, mask: &PathMask, paint: &PathPaint, r: IRect) {
    let (w, origin) = (mask.rect.width() as usize, (mask.rect.x0, mask.rect.y0));
    match paint {
        PathPaint::Solid(lut, tint) => draw_mask(t, &mask.data, w, origin, lut, tint, r),
        PathPaint::Gradient(g) => {
            for y in r.y0..r.y1 {
                let start = (y - origin.1) as usize * w + (r.x0 - origin.0) as usize;
                let src = &mask.data[start..start + (r.x1 - r.x0) as usize];
                for ((x, p), &m) in (r.x0..r.x1).zip(t.row(y, r.x0, r.x1).iter_mut()).zip(src) {
                    if m != 0 {
                        *p = scaled(g.at(x, y), coverage_of(m) as u32).over(*p);
                    }
                }
            }
        }
    }
}

#[inline]
fn scaled(s: &Src, m: u32) -> Src {
    if m == 255 {
        return *s;
    }
    let k = |v: u32| ((v as u64 * m as u64 + 127) / 255) as u32;
    Src { r: k(s.r), g: k(s.g), b: k(s.b), inv: ONE - k(ONE - s.inv), packed: s.packed }
}

pub(crate) fn draw_underline(t: &mut Target, u: &Underline, color: [f32; 4], r: IRect) {
    if !u.wavy {
        fill_rect(t, &Src::new(color), r);
        return;
    }
    let (half_thickness, ox, oy, h) =
        (u.thickness.0 * 0.5, u.bounds.origin.x.0, u.bounds.origin.y.0, u.bounds.size.height.0);
    let frequency = (std::f32::consts::PI * 2.0 * u.thickness.0) / h;
    let amplitude = (u.thickness.0 * 0.8) / h;
    for y in r.y0..r.y1 {
        let st_y = (y as f32 + 0.5 - oy) / h - 0.5;
        for (x, p) in (r.x0..r.x1).zip(t.row(y, r.x0, r.x1).iter_mut()) {
            let st_x = (x as f32 + 0.5 - ox) / h;
            let (sin, cos) = (st_x * frequency).sin_cos();
            let d_sine = cos * amplitude * frequency;
            let px = ((st_y - sin * amplitude) / (1. + d_sine * d_sine).sqrt()) * h;
            let alpha = sat(0.5 - (-(px + half_thickness)).max(px - half_thickness));
            *p = Src::new([color[0], color[1], color[2], color[3] * alpha]).over(*p);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Contour, StrokeStyle, point};

    const OPEN: [f32; 4] = [-1e6, -1e6, 1e6, 1e6];

    crate::impl_fns! {
        fn pt(x: f32, y: f32) -> Point<ScaledPixels> => point(ScaledPixels(x), ScaledPixels(y));
        fn tri(p: [(f32, f32); 3]) -> Vec<Point<ScaledPixels>> => p.into_iter().map(|(x, y)| pt(x, y)).collect();
        fn rect_tris(x0: f32, y0: f32, x1: f32, y1: f32) -> Vec<Point<ScaledPixels>> => [pt(x0, y0), pt(x1, y0), pt(x1, y1), pt(x0, y0), pt(x1, y1), pt(x0, y1)].to_vec();
    }

    #[test]
    fn path_coverage_overlaps_and_miter_limit() {
        for (x1, want) in [(2.1, 0), (2.2, 64), (2.5, 128), (2.7, 191), (2.9, 255)] {
            let c = Contour { points: vec![pt(0., 0.), pt(x1, 0.), pt(x1, 4.), pt(0., 4.)], closed: true };
            let m = PathMask::new(
                &PathData::new(vec![c], PathKind::Fill(FillRule::NonZero)),
                IRect::new(0, 0, 4, 4),
                OPEN,
            );
            assert_eq!((coverage_of(m.data[5]), coverage_of(m.data[6])), (255, want), "{x1}");
        }

        let lut = sample_lut(0.4, &Tint::new([1.; 4]));
        let a = |b: u8| (lut.alphas[b as usize] as f32 / ONE as f32 * 255.).round() as u32;
        assert_eq!((a(0), a(0b01_01_01_01), a(0b10_10_10_10), a(0b10_10_01_01)), (0, 102, 163, 133));
        assert_eq!(sample_lut(1., &Tint::new([1.; 4])).alphas[0b00_01_00_11], alpha16(128. / 255.));

        assert_eq!(svg_miter_limit(4.), 8.);
        let spike = |deg: f32| {
            let h = 20. / (deg.to_radians() / 2.).tan();
            let c = Contour { points: vec![pt(10., 4.), pt(30., 4. + h), pt(50., 4.)], closed: false };
            let kind = PathKind::Stroke(StrokeStyle {
                width: ScaledPixels(2.),
                cap: LineCap::Butt,
                join: LineJoin::Miter,
                miter_limit: 4.,
                dash: None,
            });
            let m = PathMask::new(&PathData::new(vec![c], kind), IRect::new(0, 0, 60, 400), OPEN);
            (0..400).rev().find(|&y| m.data[y * 60 + 30] != 0).unwrap() as f32
        };
        assert!(spike(20.) > 4. + 20. / 10f32.to_radians().tan() + 2.5);
        assert!(spike(10.) < 4. + 20. / 5f32.to_radians().tan() + 1.5);
    }

    #[test]
    fn triangles_top_left_clip_and_incremental_edge_stepping() {
        let c = triangle_coverage(&rect_tris(0., 0., 4., 4.), OPEN, IRect::new(-1, -1, 5, 5));
        for y in 0..6 {
            for x in 0..6 {
                let inside = (1..5).contains(&x) && (1..5).contains(&y);
                assert_eq!(c[y * 6 + x], if inside { 0b01_01_01_01 } else { 0 });
            }
        }
        let r4 = IRect::new(0, 0, 4, 4);
        for (x1, want) in [(2.1, 0), (2.2, 1), (2.5, 2), (2.7, 3), (2.9, 4)] {
            assert_eq!(covered_samples(triangle_coverage(&rect_tris(0., 0., x1, 4.), OPEN, r4)[6]), want);
        }
        let one = tri([(0., 0.), (4., 0.), (0., 4.)]);
        let reversed = tri([(0., 0.), (0., 4.), (4., 0.)]);
        assert_eq!(triangle_coverage(&one, OPEN, r4)[0], 0b01_01_01_01);
        assert_eq!(triangle_coverage(&reversed, OPEN, r4), triangle_coverage(&one, OPEN, r4));
        assert_eq!(triangle_coverage(&one.repeat(4), OPEN, r4)[0], 0xff);
        assert_eq!(triangle_coverage(&one.repeat(2), OPEN, r4)[0], 0b10_10_10_10);

        assert_eq!(covered_samples(triangle_coverage(&rect_tris(0., 0., 2.375, 4.), OPEN, r4)[6]), 1);
        assert_eq!(covered_samples(triangle_coverage(&rect_tris(2.375, 0., 9., 4.), OPEN, r4)[6]), 3);

        let big = rect_tris(0., 0., 8., 8.);
        let r8 = IRect::new(0, 0, 8, 8);
        let c = triangle_coverage(&big, [2.5, 0., 8., 8.], r8);
        assert_eq!(c[8..13].iter().map(|&b| covered_samples(b)).collect::<Vec<_>>(), [0, 0, 2, 4, 4]);
        assert_eq!(covered_samples(triangle_coverage(&big, [2.375, 0., 8., 8.], r8)[10]), 3);

        let mut state = 0x1234_5678_9abc_def0u64;
        let mut next_f = || {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ((state >> 40) as f32 / (1u32 << 24) as f32) * 24. - 4.
        };
        let mut tris: Vec<_> = (0..40)
            .flat_map(|_| tri([(next_f(), next_f()), (next_f(), next_f()), (next_f(), next_f())]))
            .collect();
        for t in [
            [(-LIMIT * 2., -LIMIT * 2.), (LIMIT * 2., -LIMIT), (0., LIMIT * 2.)],
            [(-LIMIT, LIMIT), (LIMIT, -LIMIT), (LIMIT, LIMIT)],
            [(2.375, 1.125), (2.375 + 1. / 256., 1.125), (2.375, 5.875)],
            // Its long side is almost level: a row above the triangle meets that line 2^31 pixels away.
            [(-LIMIT, 224. / 256.), (LIMIT, 223. / 256.), (0., 100.)],
        ] {
            tris.extend(tri(t));
        }

        let reference = |tris: &[Point<ScaledPixels>], clip: [f32; 4], rect: IRect| {
            let (w, h) = (rect.width().max(0) as usize, rect.height().max(0) as usize);
            let (mut bits, clip) = (vec![0u8; w * h], clip.map(fixed));
            for t in tris.as_chunks::<3>().0 {
                let mut v = t.map(|p| (fixed(p.x.0), fixed(p.y.0)));
                let area = (v[1].0 - v[0].0) * (v[2].1 - v[0].1) - (v[1].1 - v[0].1) * (v[2].0 - v[0].0);
                if area == 0 {
                    continue;
                }
                if area < 0 {
                    v.swap(1, 2);
                }
                let edges = [Edge::new(v[0], v[1]), Edge::new(v[1], v[2]), Edge::new(v[2], v[0])];
                for j in rect.y0..rect.y1 {
                    let row = (j - rect.y0) as usize * w;
                    for (k, &(ox, oy)) in SAMPLES.iter().enumerate() {
                        let sy = j as i64 * 256 + 128 + oy;
                        if sy < clip[1] || sy >= clip[3] {
                            continue;
                        }
                        for i in rect.x0..rect.x1 {
                            let sx = i as i64 * 256 + 128 + ox;
                            if sx >= clip[0]
                                && sx < clip[2]
                                && edges.iter().all(|e| e.dx * (sy - e.ay) - e.dy * (sx - e.ax) >= e.min)
                            {
                                let b = &mut bits[row + (i - rect.x0) as usize];
                                if (*b >> (2 * k)) & COUNT_MAX != COUNT_MAX {
                                    *b += 1 << (2 * k);
                                }
                            }
                        }
                    }
                }
            }
            bits
        };

        for rect in [IRect::new(0, 0, 16, 16), IRect::new(-5, -3, 11, 9)] {
            for clip in [
                OPEN,
                [-2.375, -1.625, 7.625, 6.125],
                [2.375, 1.125, 2.375, 8.0],
                [0., 0., 16., 16.],
                [-LIMIT, -LIMIT, LIMIT, LIMIT],
                [f32::NAN, 0., 4., 4.],
            ] {
                assert_eq!(triangle_coverage(&tris, clip, rect), reference(&tris, clip, rect));
            }
        }

        // Chart shapes: thin columns under a noisy curve, its slanted hairlines, and long almost level slivers.
        let curve: Vec<_> = (0..90).map(|i| (i as f32 * 0.77 - 3., next_f() * 1.5 + 8.)).collect();
        let mut tris = Vec::new();
        for w in curve.windows(2) {
            let [(x0, y0), (x1, y1)] = [w[0], w[1]];
            tris.extend(tri([(x0, y0), (x1, y1), (x1, 40.)]));
            tris.extend(tri([(x0, y0), (x1, 40.), (x0, 40.)]));
            tris.extend(tri([(x0, y0), (x1, y1), (x1 + 0.4, y1)]));
        }
        for i in 0..12 {
            let y = i as f32 * 3.1;
            tris.extend(tri([(-900., y), (900., y + 0.02 * i as f32), (900., y + 0.3)]));
        }
        let wide = IRect::new(-2, -1, 62, 38);
        for clip in [OPEN, [7.3, 3.9, 41.6, 30.2]] {
            assert_eq!(triangle_coverage(&tris, clip, wide), reference(&tris, clip, wide));
        }
    }
}
