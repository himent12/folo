//! [`ObbBox`]: rotated boxes, their canonical forms, and exact convex intersection.

use crate::warp::Affine;
use std::f64::consts::{FRAC_PI_2, PI};

/// Sides below this many pixels make a corner quadrilateral degenerate.
const MIN_SIDE: f64 = 1e-4;
/// Room for a quadrilateral clipped by up to eight half-planes: each clip adds one vertex, or a few more when rounding
/// makes a sliver look concave.
const MAX_VERTS: usize = 24;

crate::data_structs! {
    /// A rotated box: centre and size in pixels, angle in radians.
    ///
    /// `w` runs along `(cos angle, sin angle)` and `h` along `(-sin angle, cos angle)`. The y axis points down, so a
    /// positive angle turns the box clockwise on screen, as in OpenCV and Ultralytics. The same rectangle has many
    /// `(w, h, angle)` descriptions; [`ObbBox::canonical`] and [`ObbBox::long_edge`] each pick one.
    [Copy, Default] ObbBox {
        pub cx: f32 => "Centre x.",
        pub cy: f32 => "Centre y.",
        pub w: f32 => "Side along the angle's direction.",
        pub h: f32 => "The other side.",
        pub angle: f32 => "Rotation in radians.",
    }
}

impl ObbBox {
    /// Builds a box from its five numbers, as they are.
    pub const fn new(cx: f32, cy: f32, w: f32, h: f32, angle: f32) -> Self {
        ObbBox { cx, cy, w, h, angle }
    }

    /// `[cx, cy, w, h, angle]`.
    pub const fn to_array(self) -> [f32; 5] {
        [self.cx, self.cy, self.w, self.h, self.angle]
    }

    /// `w * h`.
    pub fn area(&self) -> f32 {
        self.w * self.h
    }

    /// Whether every number is finite and both sides are positive.
    pub fn is_valid(&self) -> bool {
        self.to_array().iter().all(|v| v.is_finite()) && self.w > 0.0 && self.h > 0.0
    }

    /// The same rectangle with `angle` in `[0, π/2)`, swapping `w` and `h` as needed (Ultralytics'
    /// `regularize_rboxes`). Applying it twice changes nothing.
    pub fn canonical(self) -> Self {
        let (mut b, mut t) = (self, (self.angle as f64).rem_euclid(PI));
        if t >= FRAC_PI_2 {
            t -= FRAC_PI_2;
            (b.w, b.h) = (b.h, b.w);
        }
        b.angle = t as f32;
        // Rounding (of the remainder, or to `f32`) can land on π/2 itself, which is angle 0 with the sides swapped.
        if b.angle >= std::f32::consts::FRAC_PI_2 {
            b.angle = 0.0;
            (b.w, b.h) = (b.h, b.w);
        }
        b
    }

    /// The same rectangle with `w >= h` and `angle` in `[-π/4, 3π/4)`, the range of the OBB head. The angle is then
    /// the direction of the long side.
    pub fn long_edge(self) -> Self {
        let mut b = self.canonical();
        if b.w < b.h {
            (b.w, b.h) = (b.h, b.w);
            let t = b.angle as f64 + FRAC_PI_2;
            b.angle = (if t >= 0.75 * PI { t - PI } else { t }) as f32;
            // As in `canonical`: rounding to `f32` can land on the open end of the range.
            if b.angle >= 0.75 * std::f32::consts::PI {
                b.angle = -std::f32::consts::FRAC_PI_4;
            }
        }
        b
    }

    /// The corners in drawing order: `+w+h`, `+w-h`, `-w-h`, `-w+h` from the centre (Ultralytics' `xywhr2xyxyxyxy`).
    pub fn corners(&self) -> [[f32; 2]; 4] {
        self.corners_f64().map(|p| p.map(|v| v as f32))
    }

    /// [`ObbBox::corners`] before rounding to `f32`.
    pub fn corners_f64(&self) -> [[f64; 2]; 4] {
        let [cx, cy, w, h, t] = self.to_array().map(f64::from);
        let (s, c) = t.sin_cos();
        let (ux, uy, vx, vy) = (0.5 * w * c, 0.5 * w * s, -0.5 * h * s, 0.5 * h * c);
        [
            [cx + ux + vx, cy + uy + vy],
            [cx + ux - vx, cy + uy - vy],
            [cx - ux - vx, cy - uy - vy],
            [cx - ux + vx, cy - uy + vy],
        ]
    }

    /// The smallest rotated box around four corners (OpenCV's `minAreaRect`), in [`canonical`](Self::canonical) form.
    /// `None` when they are not finite or nearly on one line. The corners of a rectangle give that rectangle back.
    pub fn from_corners(corners: &[[f32; 2]; 4]) -> Option<Self> {
        Self::from_corners_f64(&corners.map(|p| p.map(f64::from)))
    }

    /// [`ObbBox::from_corners`] in `f64`.
    pub fn from_corners_f64(p: &[[f64; 2]; 4]) -> Option<Self> {
        if p.iter().flatten().any(|v| !v.is_finite()) {
            return None;
        }
        // The smallest enclosing rectangle has a side along an edge of the convex hull, and every hull edge joins two
        // of the four points. Trying all six pairs needs no hull, whatever order the corners come in.
        const PAIRS: [(usize, usize); 6] = [(0, 1), (1, 2), (2, 3), (3, 0), (0, 2), (1, 3)];
        let mut dirs = PAIRS.map(|(i, j)| {
            let d = [p[j][0] - p[i][0], p[j][1] - p[i][1]];
            (d[0].hypot(d[1]), d)
        });
        // All sides of a rectangle give the same area. The longest one has the least rounding error in its direction.
        dirs.sort_by(|a, b| b.0.total_cmp(&a.0));
        let mut best: Option<(f64, [f64; 5])> = None;
        for (len, d) in dirs {
            if len < MIN_SIDE {
                continue;
            }
            let (c, s) = (d[0] / len, d[1] / len);
            let extent = |x: f64, y: f64| {
                p.iter().fold((f64::INFINITY, f64::NEG_INFINITY), |(lo, hi), q| {
                    let v = q[0] * x + q[1] * y;
                    (lo.min(v), hi.max(v))
                })
            };
            let ((u0, u1), (v0, v1)) = (extent(c, s), extent(-s, c));
            let (w, h, u, v) = (u1 - u0, v1 - v0, 0.5 * (u0 + u1), 0.5 * (v0 + v1));
            if best.is_none_or(|(area, _)| w * h < area * (1.0 - 1e-6)) {
                best = Some((w * h, [u * c - v * s, u * s + v * c, w, h, s.atan2(c)]));
            }
        }
        let (_, [cx, cy, w, h, t]) = best?;
        (w > MIN_SIDE && h > MIN_SIDE)
            .then(|| ObbBox::new(cx as f32, cy as f32, w as f32, h as f32, t as f32).canonical())
            .filter(ObbBox::is_valid)
    }

    /// The axis-aligned box around this one, `[x1, y1, x2, y2]`.
    pub fn aabb(&self) -> [f32; 4] {
        let (s, c) = self.angle.sin_cos();
        let (ex, ey) = (
            0.5 * ((self.w * c).abs() + (self.h * s).abs()),
            0.5 * ((self.w * s).abs() + (self.h * c).abs()),
        );
        [self.cx - ex, self.cy - ey, self.cx + ex, self.cy + ey]
    }

    /// Mirrored left to right in an image `width` pixels wide.
    pub fn flip_lr(self, width: f32) -> Self {
        ObbBox { cx: width - self.cx, angle: -self.angle, ..self }.canonical()
    }

    /// Mirrored top to bottom in an image `height` pixels high.
    pub fn flip_ud(self, height: f32) -> Self {
        ObbBox { cy: height - self.cy, angle: -self.angle, ..self }.canonical()
    }

    /// The smallest rotated box around this box's corners after `m`. Exact for shifts, rotations, mirroring and
    /// uniform scaling; shear or unequal scaling turns the rectangle into a parallelogram, which it encloses.
    pub fn transform(&self, m: &Affine) -> Option<Self> {
        Self::from_corners_f64(&self.corners_f64().map(|[x, y]| {
            let (x, y) = m.apply(x, y);
            [x, y]
        }))
    }

    /// The fraction of this box's area inside a `width x height` image.
    pub fn visible_fraction(&self, width: f32, height: f32) -> f32 {
        self.fraction_inside([&frame(width, height)])
    }

    /// The fraction of this box's area inside both the `width x height` output of a warp by `m` and the part of it
    /// that shows the `source` image (width, height). The rest of the output is padding.
    pub(super) fn visible_after_warp(&self, m: &Affine, source: [f32; 2], width: f32, height: f32) -> f32 {
        let shown = frame(source[0], source[1]).map(|[x, y]| {
            let (x, y) = m.apply(x, y);
            [x, y]
        });
        self.fraction_inside([&frame(width, height), &shown])
    }

    fn fraction_inside<const N: usize>(&self, areas: [&Quad; N]) -> f32 {
        let area = self.w as f64 * self.h as f64;
        if area > 0.0 {
            (clipped_area(&self.corners_f64(), areas) / area).clamp(0.0, 1.0) as f32
        } else {
            0.0
        }
    }
}

/// Four corners in order around the shape.
type Quad = [[f64; 2]; 4];

fn frame(width: f32, height: f32) -> Quad {
    let (w, h) = (width as f64, height as f64);
    [[0.0, 0.0], [w, 0.0], [w, h], [0.0, h]]
}

/// Exact area of the intersection of two convex quadrilaterals (Sutherland–Hodgman clipping, then the shoelace
/// formula). Either may run clockwise or counter-clockwise. 0 when one of them has no area. Allocates nothing.
pub fn quad_intersection_area(a: &[[f64; 2]; 4], b: &[[f64; 2]; 4]) -> f64 {
    clipped_area(a, [b])
}

/// The area of `a` inside each of `clips` (one or two), all convex.
fn clipped_area<const N: usize>(a: &Quad, clips: [&Quad; N]) -> f64 {
    const { assert!(N == 1 || N == 2) };
    // Relative to a corner of the first clip, so the products below stay small wherever the boxes are.
    let o = clips[0][0];
    let local = |p: [f64; 2]| [p[0] - o[0], p[1] - o[1]];
    let (mut poly, mut n) = ([[0.0f64; 2]; MAX_VERTS], 4);
    for (dst, &p) in poly.iter_mut().zip(a) {
        *dst = local(p);
    }
    let clips = clips.map(|b| b.map(local));
    let areas = clips.map(|c| shoelace(&c));
    // Every point is on the inner side of all edges of a shape without area.
    if areas.iter().any(|a| *a == 0.0 || !a.is_finite()) {
        return 0.0;
    }
    for i in 0..4 * N {
        let (clip, sign) = (&clips[i / 4], areas[i / 4].signum());
        let (p, q) = (clip[i % 4], clip[(i + 1) % 4]);
        let (ex, ey) = (sign * (q[0] - p[0]), sign * (q[1] - p[1]));
        let side = |v: [f64; 2]| ex * (v[1] - p[1]) - ey * (v[0] - p[0]);
        let (src, len) = (poly, n);
        n = 0;
        let mut push = |v: [f64; 2]| {
            if n < MAX_VERTS {
                poly[n] = v;
                n += 1;
            }
        };
        let mut prev = (src[len - 1], side(src[len - 1]));
        for &v in &src[..len] {
            let d = side(v);
            if (d >= 0.0) != (prev.1 >= 0.0) {
                let t = prev.1 / (prev.1 - d);
                push([prev.0[0] + t * (v[0] - prev.0[0]), prev.0[1] + t * (v[1] - prev.0[1])]);
            }
            if d >= 0.0 {
                push(v);
            }
            prev = (v, d);
        }
        if n < 3 {
            return 0.0;
        }
    }
    shoelace(&poly[..n]).abs()
}

/// Signed area of a polygon.
fn shoelace(p: &[[f64; 2]]) -> f64 {
    let mut prev = p[p.len() - 1];
    let mut twice = 0.0;
    for &v in p {
        twice += prev[0] * v[1] - v[0] * prev[1];
        prev = v;
    }
    0.5 * twice
}
