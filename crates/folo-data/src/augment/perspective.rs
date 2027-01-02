//! Random perspective: the matrix, and boxes seen through it.

use super::AugmentConfig;
use super::geometry::{BoxFilter, random_affine_matrix, transform_boxes_in_place};
use crate::bbox::BBox;
use crate::image::Sample;
use crate::letterbox::PAD_VALUE;
use crate::rng::Rng;
use crate::warp::{Affine, Projective, warp_projective};

/// [`affine_sample`](super::affine_sample) with a projective transform.
///
/// A box becomes the smallest one around the visible part of its four-sided image. `filter` sees which fraction of the
/// box itself is visible, since the image of a box that reaches behind the viewer has no size.
pub fn projective_sample(s: &Sample, m: &Projective, width: u32, height: u32, filter: &BoxFilter) -> Sample {
    let (src_w, src_h) = (s.image.width, s.image.height);
    if m.is_identity() && (src_w, src_h) == (width, height) {
        return s.clone();
    }
    let (mut boxes, mut weights) = (s.boxes.clone(), s.weights.clone());
    transform_boxes_in_place(&mut boxes, weights.as_mut(), None, src_w, src_h, m, width, height, filter);
    Sample { image: warp_projective(&s.image, m, width, height, [PAD_VALUE; 3]), boxes, weights }
}

/// [`random_affine_matrix`] after a random tilt about the centre of the source, as `cfg.perspective` asks for.
pub fn random_projective_matrix(
    src_w: u32,
    src_h: u32,
    out_w: u32,
    out_h: u32,
    cfg: &AugmentConfig,
    rng: &mut Rng,
) -> Projective {
    let affine = random_affine_matrix(src_w, src_h, out_w, out_h, cfg, rng);
    let p = cfg.perspective;
    // The tilt is drawn last and only when it is on, so that turning it off leaves every other draw as it was.
    if p <= 0.0 {
        return affine.into();
    }
    let (px, py) = (rng.uniform(-p, p) as f64, rng.uniform(-p, p) as f64);
    let (cx, cy) = (src_w as f64 / 2.0, src_h as f64 / 2.0);
    Projective::from(Affine::translate(-cx, -cy))
        .then(&Projective::tilt(px, py))
        .then(&Affine::translate(cx, cy).then(&affine).into())
}

crate::pub_structs! {
    /// A convex polygon of at most eight vertices.
    #[derive(Clone, Copy)]
    struct Polygon { vertices: [[f64; 2]; 8], len: usize, }
}

impl Polygon {
    crate::short_fns!(fn iter(&self) -> impl Iterator<Item = [f64; 2]> => self.vertices[..self.len].iter().copied(););

    /// The part where `a x + b y + c >= 0`.
    fn clip(&self, [a, b, c]: [f64; 3]) -> Polygon {
        let mut out = Polygon { vertices: [[0.0; 2]; 8], len: 0 };
        let mut push = |p: [f64; 2]| {
            // Cutting a convex polygon adds one vertex, and rounding cannot make it more than fit.
            if out.len < out.vertices.len() {
                out.vertices[out.len] = p;
                out.len += 1;
            }
        };
        let side = |[x, y]: [f64; 2]| a * x + b * y + c;
        for (i, to) in self.iter().enumerate() {
            let from = self.vertices[(i + self.len - 1) % self.len];
            let (s, e) = (side(from), side(to));
            if (s < 0.0) != (e < 0.0) && s != 0.0 && e != 0.0 {
                let t = s / (s - e);
                push([from[0] + t * (to[0] - from[0]), from[1] + t * (to[1] - from[1])]);
            }
            if e >= 0.0 {
                push(to);
            }
        }
        out
    }

    crate::short_fns!(fn area(&self) -> f64 => { let [ox, oy] = self.vertices[0]; let cross = |[p, q]: [[f64; 2]; 2]| (p[0] - ox) * (q[1] - oy) - (p[1] - oy) * (q[0] - ox); let edges = (1..self.len.max(1) - 1).map(|i| [self.vertices[i], self.vertices[i + 1]]); 0.5 * edges.map(cross).sum::<f64>().abs() };);
}

crate::pub_structs! {
    /// Maps boxes of a `src` image to an `out` image, both `[width, height]`, by a transform with perspective.
    pub(super) struct BoxProjection<'a> {
        src: [u32; 2], out: [u32; 2], m: Projective,
        sides: [[f64; 3]; 4] => "Where each of these is not negative, a source point `(x, y, 1)` is visible.", filter: &'a BoxFilter,
    }
}

impl<'a> BoxProjection<'a> {
    pub(super) fn new(src: [u32; 2], out: [u32; 2], m: &Projective, filter: &'a BoxFilter) -> Option<Self> {
        if out.contains(&0) || m.inverse().is_none() {
            return None;
        }
        // `0 <= u / w <= width` is `u >= 0` and `width * w - u >= 0`, which hold together only where `w > 0`.
        let [a, b, c, d, e, f, g, h, i] = m.0;
        let far = |size: u32, p: [f64; 3]| {
            let size = size as f64;
            [size * g - p[0], size * h - p[1], size * i - p[2]]
        };
        let (u, v) = ([a, b, c], [d, e, f]);
        Some(BoxProjection { src, out, m: *m, sides: [u, far(out[0], u), v, far(out[1], v)], filter })
    }

    pub(super) fn map(&self, bx: &BBox, orig_area: Option<f32>) -> Option<BBox> {
        let corners @ [x1, y1, x2, y2] = bx.pixel_xyxy(self.src[0], self.src[1]);
        if !(x2 > x1 && y2 > y1 && corners.iter().all(|v| v.is_finite())) {
            return None;
        }
        let whole = (x2 - x1) * (y2 - y1);
        let [l, t, r, b] = corners.map(f64::from);
        let quad = [[l, t], [r, t], [r, b], [l, b]];
        let mut shape = Polygon { vertices: [[0.0; 2]; 8], len: 4 };
        shape.vertices[..4].copy_from_slice(&quad);
        let inside = |s: &[f64; 3]| quad.iter().all(|p| s[0] * p[0] + s[1] * p[1] + s[2] >= 0.0);
        let visible = if self.sides.iter().all(inside) {
            whole
        } else {
            for side in self.sides {
                shape = shape.clip(side);
                if shape.len < 3 {
                    return None;
                }
            }
            shape.area() as f32
        };
        let mut rect = [f64::INFINITY, f64::INFINITY, f64::NEG_INFINITY, f64::NEG_INFINITY];
        for [x, y] in shape.iter() {
            let (u, v) = self.m.apply(x, y)?;
            rect = [rect[0].min(u), rect[1].min(v), rect[2].max(u), rect[3].max(v)];
        }
        let [w, h] = self.out.map(|v| v as f32);
        let rect = [
            (rect[0] as f32).clamp(0.0, w),
            (rect[1] as f32).clamp(0.0, h),
            (rect[2] as f32).clamp(0.0, w),
            (rect[3] as f32).clamp(0.0, h),
        ];
        self.filter
            .keep_with_area(rect[2] - rect[0], rect[3] - rect[1], visible, orig_area.unwrap_or(whole))
            .then(|| BBox::from_pixel_xyxy(bx.class, rect, self.out[0], self.out[1]))
    }
}
