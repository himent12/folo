//! Box-aware geometric augmentations: random affine, flips.

use super::AugmentConfig;
use crate::bbox::BBox;
use crate::image::Sample;
use crate::letterbox::PAD_VALUE;
use crate::rng::Rng;
use crate::warp::{Affine, Plane, warp_affine, warp_plane};

/// Rules for dropping boxes that an augmentation made useless.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BoxFilter {
    /// Minimum width and height in output pixels.
    pub min_px: f32,
    /// Minimum ratio of the final area to the area the box would have had if it were not clipped.
    pub min_area_ratio: f32,
    /// Maximum aspect ratio (long side / short side).
    pub max_aspect: f32,
}

impl Default for BoxFilter {
    fn default() -> Self {
        BoxFilter { min_px: 2.0, min_area_ratio: 0.1, max_aspect: 100.0 }
    }
}

impl BoxFilter {
    /// Whether a box of `w x h` pixels survives, given the area it would have had unclipped.
    pub fn keep(&self, w: f32, h: f32, unclipped_area: f32) -> bool {
        self.keep_with_area(w, h, w * h, unclipped_area)
    }

    /// Whether a box with enclosing dimensions `w x h` and visible area `visible_area` survives, given the area it
    /// would have had unclipped.
    pub fn keep_with_area(&self, w: f32, h: f32, visible_area: f32, unclipped_area: f32) -> bool {
        w > 0.0
            && h > 0.0
            && w > self.min_px
            && h > self.min_px
            && visible_area.is_finite()
            && visible_area > 0.0
            && unclipped_area.is_finite()
            && unclipped_area > 0.0
            && visible_area >= self.min_area_ratio * unclipped_area
            && (w / h).max(h / w) < self.max_aspect
    }
}

/// Warps a sample by `m` (source pixels → output pixels) into `width x height`, transforming every box by its four
/// corners, clipping to the output and dropping boxes that fail `filter`.
/// The identity at the same size returns the sample unchanged (no filtering: nothing was transformed).
pub fn affine_sample(s: &Sample, m: &Affine, width: u32, height: u32, filter: &BoxFilter) -> Sample {
    if m.is_identity() && s.image.width == width && s.image.height == height {
        return s.clone();
    }
    let image = warp_affine(&s.image, m, width, height, [PAD_VALUE; 3]);
    Sample {
        image,
        boxes: transform_boxes(&s.boxes, s.image.width, s.image.height, m, width, height, filter),
    }
}

/// Transforms normalised boxes of a `src_w x src_h` image through `m` into normalised boxes of `width x height`.
pub fn transform_boxes(
    boxes: &[BBox],
    src_w: u32,
    src_h: u32,
    m: &Affine,
    width: u32,
    height: u32,
    filter: &BoxFilter,
) -> Vec<BBox> {
    transform_boxes_with_areas(boxes, None, src_w, src_h, m, width, height, filter)
}

#[allow(clippy::too_many_arguments)]
fn transform_boxes_with_areas(
    boxes: &[BBox],
    orig_areas: Option<&[f32]>,
    src_w: u32,
    src_h: u32,
    m: &Affine,
    width: u32,
    height: u32,
    filter: &BoxFilter,
) -> Vec<BBox> {
    if boxes.is_empty() || width == 0 || height == 0 || m.inverse().is_none() {
        return Vec::new();
    }
    let mut out = Vec::with_capacity(boxes.len());
    transform_boxes_into(boxes, orig_areas, src_w, src_h, m, width, height, filter, &mut out);
    out
}

/// Clips a convex polygon (at most 8 vertices) against one axis-aligned half-plane.
///
/// `axis` is `0` for X or `1` for Y; `keep_ge` keeps `p[axis] >= limit` when `true`, else `p[axis] <= limit`.
#[inline]
fn clip_half_plane(
    src: &[[f64; 2]; 8],
    len: usize,
    dst: &mut [[f64; 2]; 8],
    axis: usize,
    limit: f64,
    keep_ge: bool,
) -> usize {
    if len == 0 {
        return 0;
    }
    let other = 1 - axis;
    let dist = |p: [f64; 2]| if keep_ge { p[axis] - limit } else { limit - p[axis] };
    let intersect = |s: [f64; 2], ds: f64, e: [f64; 2], de: f64| {
        let t = (ds / (ds - de)).clamp(0.0, 1.0);
        let mut hit = [0.0; 2];
        hit[axis] = limit;
        hit[other] = if s[other] == e[other] { s[other] } else { (1.0 - t) * s[other] + t * e[other] };
        hit
    };
    let mut out = 0usize;
    let mut s = src[len - 1];
    let mut ds = dist(s);
    for &e in &src[..len] {
        let de = dist(e);
        if de >= 0.0 {
            if ds < 0.0 && de > 0.0 && out < dst.len() {
                dst[out] = intersect(s, ds, e, de);
                out += 1;
            }
            if out < dst.len() {
                dst[out] = e;
                out += 1;
            }
        } else if ds > 0.0 && out < dst.len() {
            dst[out] = intersect(s, ds, e, de);
            out += 1;
        }
        s = e;
        ds = de;
    }
    out
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn transform_box_axis(
    bx: &BBox,
    orig_area: Option<f32>,
    src_w: u32,
    src_h: u32,
    a: f64,
    c: f64,
    e: f64,
    f: f64,
    area_scale: f32,
    width: u32,
    height: u32,
    fw: f32,
    fh: f32,
    filter: &BoxFilter,
) -> Option<BBox> {
    let [x1, y1, x2, y2] = bx.pixel_xyxy(src_w, src_h);
    if !(x2 > x1 && y2 > y1 && x1.is_finite() && y1.is_finite() && x2.is_finite() && y2.is_finite()) {
        return None;
    }
    let u1 = (a * x1 as f64 + c) as f32;
    let u2 = (a * x2 as f64 + c) as f32;
    let v1 = (e * y1 as f64 + f) as f32;
    let v2 = (e * y2 as f64 + f) as f32;
    if !(u1.is_finite() && u2.is_finite() && v1.is_finite() && v2.is_finite()) {
        return None;
    }
    let (lx, hx) = (u1.min(u2), u1.max(u2));
    let (ly, hy) = (v1.min(v2), v1.max(v2));
    let (cx1, cy1, cx2, cy2) = (lx.clamp(0.0, fw), ly.clamp(0.0, fh), hx.clamp(0.0, fw), hy.clamp(0.0, fh));
    let unclipped = orig_area.unwrap_or((x2 - x1) * (y2 - y1)) * area_scale;
    filter
        .keep(cx2 - cx1, cy2 - cy1, unclipped)
        .then(|| BBox::from_pixel_xyxy(bx.class, [cx1, cy1, cx2, cy2], width, height))
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn transform_box_general(
    bx: &BBox,
    orig_area: Option<f32>,
    src_w: u32,
    src_h: u32,
    [a, b, c, d, e, f]: [f64; 6],
    area_scale: f32,
    width: u32,
    height: u32,
    fw: f32,
    fh: f32,
    filter: &BoxFilter,
) -> Option<BBox> {
    let [x1, y1, x2, y2] = bx.pixel_xyxy(src_w, src_h);
    if !(x2 > x1 && y2 > y1 && x1.is_finite() && y1.is_finite() && x2.is_finite() && y2.is_finite()) {
        return None;
    }
    let (x1d, y1d, x2d, y2d) = (x1 as f64, y1 as f64, x2 as f64, y2 as f64);
    let (ax1, ax2, by1, by2) = (a * x1d, a * x2d, b * y1d, b * y2d);
    let (dx1, dx2, ey1, ey2) = (d * x1d, d * x2d, e * y1d, e * y2d);
    // Cyclic order: (x1, y1) -> (x2, y1) -> (x2, y2) -> (x1, y2).
    let p0 = [ax1 + by1 + c, dx1 + ey1 + f];
    let p1 = [ax2 + by1 + c, dx2 + ey1 + f];
    let p2 = [ax2 + by2 + c, dx2 + ey2 + f];
    let p3 = [ax1 + by2 + c, dx1 + ey2 + f];
    if ![p0, p1, p2, p3].iter().all(|&[u, v]| u.is_finite() && v.is_finite()) {
        return None;
    }
    let (fw_d, fh_d) = (width as f64, height as f64);
    let lx = p0[0].min(p1[0]).min(p2[0]).min(p3[0]);
    let hx = p0[0].max(p1[0]).max(p2[0]).max(p3[0]);
    let ly = p0[1].min(p1[1]).min(p2[1]).min(p3[1]);
    let hy = p0[1].max(p1[1]).max(p2[1]).max(p3[1]);
    if hx <= 0.0 || lx >= fw_d || hy <= 0.0 || ly >= fh_d {
        return None;
    }
    let (min_x, min_y, max_x, max_y, visible_area) = if lx >= 0.0 && hx <= fw_d && ly >= 0.0 && hy <= fh_d {
        (lx, ly, hx, hy, (x2 - x1) * (y2 - y1) * area_scale)
    } else {
        let mut buf_a = [p0, p1, p2, p3, [0.0; 2], [0.0; 2], [0.0; 2], [0.0; 2]];
        let mut buf_b = [[0.0; 2]; 8];
        let mut n = clip_half_plane(&buf_a, 4, &mut buf_b, 0, 0.0, true);
        if n < 3 {
            return None;
        }
        n = clip_half_plane(&buf_b, n, &mut buf_a, 0, fw_d, false);
        if n < 3 {
            return None;
        }
        n = clip_half_plane(&buf_a, n, &mut buf_b, 1, 0.0, true);
        if n < 3 {
            return None;
        }
        n = clip_half_plane(&buf_b, n, &mut buf_a, 1, fh_d, false);
        if n < 3 {
            return None;
        }
        let (mut mx0, mut my0, mut mx1, mut my1) = (buf_a[0][0], buf_a[0][1], buf_a[0][0], buf_a[0][1]);
        for &[u, v] in &buf_a[1..n] {
            mx0 = mx0.min(u);
            my0 = my0.min(v);
            mx1 = mx1.max(u);
            my1 = my1.max(v);
        }
        // Shoelace area of the clipped convex polygon in f64 (shifted by the first vertex for precision).
        let (ox, oy) = (buf_a[0][0], buf_a[0][1]);
        let mut twice_area = 0.0f64;
        for i in 1..(n - 1) {
            let (ax, ay) = (buf_a[i][0] - ox, buf_a[i][1] - oy);
            let (bx, by) = (buf_a[i + 1][0] - ox, buf_a[i + 1][1] - oy);
            twice_area += ax * by - ay * bx;
        }
        let poly_area = (0.5 * twice_area.abs()) as f32;
        (mx0, my0, mx1, my1, poly_area)
    };
    let (cx1, cy1, cx2, cy2) = (
        (min_x as f32).clamp(0.0, fw),
        (min_y as f32).clamp(0.0, fh),
        (max_x as f32).clamp(0.0, fw),
        (max_y as f32).clamp(0.0, fh),
    );
    let unclipped = orig_area.unwrap_or((x2 - x1) * (y2 - y1)) * area_scale;
    filter
        .keep_with_area(cx2 - cx1, cy2 - cy1, visible_area, unclipped)
        .then(|| BBox::from_pixel_xyxy(bx.class, [cx1, cy1, cx2, cy2], width, height))
}

#[allow(clippy::too_many_arguments)]
fn transform_boxes_into(
    boxes: &[BBox],
    orig_areas: Option<&[f32]>,
    src_w: u32,
    src_h: u32,
    m: &Affine,
    width: u32,
    height: u32,
    filter: &BoxFilter,
    out: &mut Vec<BBox>,
) {
    if let Some(areas) = orig_areas {
        assert_eq!(areas.len(), boxes.len(), "orig_areas length must match boxes length");
    }
    let [a, b, c, d, e, f] = m.0;
    let area_scale = m.det().abs() as f32;
    let (fw, fh) = (width as f32, height as f32);
    if b == 0.0 && d == 0.0 {
        for (i, bx) in boxes.iter().enumerate() {
            let orig_area = orig_areas.map(|areas| areas[i]);
            if let Some(t) = transform_box_axis(
                bx, orig_area, src_w, src_h, a, c, e, f, area_scale, width, height, fw, fh, filter,
            ) {
                out.push(t);
            }
        }
        return;
    }
    for (i, bx) in boxes.iter().enumerate() {
        let orig_area = orig_areas.map(|areas| areas[i]);
        if let Some(t) =
            transform_box_general(bx, orig_area, src_w, src_h, m.0, area_scale, width, height, fw, fh, filter)
        {
            out.push(t);
        }
    }
}

/// Transforms `boxes` in place without allocating a second `Vec<BBox>`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn transform_boxes_in_place(
    boxes: &mut Vec<BBox>,
    orig_areas: Option<&[f32]>,
    src_w: u32,
    src_h: u32,
    m: &Affine,
    width: u32,
    height: u32,
    filter: &BoxFilter,
) {
    if let Some(areas) = orig_areas {
        assert_eq!(areas.len(), boxes.len(), "orig_areas length must match boxes length");
    }
    if boxes.is_empty() {
        return;
    }
    if width == 0 || height == 0 || m.inverse().is_none() {
        boxes.clear();
        return;
    }
    let [a, b, c, d, e, f] = m.0;
    let area_scale = m.det().abs() as f32;
    let (fw, fh) = (width as f32, height as f32);
    let mut write = 0usize;
    if b == 0.0 && d == 0.0 {
        for read in 0..boxes.len() {
            let orig_area = orig_areas.map(|areas| areas[read]);
            if let Some(t) = transform_box_axis(
                &boxes[read],
                orig_area,
                src_w,
                src_h,
                a,
                c,
                e,
                f,
                area_scale,
                width,
                height,
                fw,
                fh,
                filter,
            ) {
                boxes[write] = t;
                write += 1;
            }
        }
    } else {
        for read in 0..boxes.len() {
            let orig_area = orig_areas.map(|areas| areas[read]);
            if let Some(t) = transform_box_general(
                &boxes[read],
                orig_area,
                src_w,
                src_h,
                m.0,
                area_scale,
                width,
                height,
                fw,
                fh,
                filter,
            ) {
                boxes[write] = t;
                write += 1;
            }
        }
    }
    boxes.truncate(write);
}

/// Builds the YOLO-style random affine for a `src_w x src_h` input rendered into `out_w x out_h`: centre, rotate and
/// scale, shear, then translate so the input centre lands at `(0.5 ± translate) * out`.
pub fn random_affine_matrix(
    src_w: u32,
    src_h: u32,
    out_w: u32,
    out_h: u32,
    cfg: &AugmentConfig,
    rng: &mut Rng,
) -> Affine {
    // Always draw the same numbers so the stream does not depend on which parameters are enabled.
    let angle = rng.uniform(-cfg.degrees, cfg.degrees) as f64;
    let scale = rng.uniform(1.0 - cfg.scale, 1.0 + cfg.scale) as f64;
    let shx = rng.uniform(-cfg.shear, cfg.shear) as f64;
    let shy = rng.uniform(-cfg.shear, cfg.shear) as f64;
    let tx = rng.uniform(0.5 - cfg.translate, 0.5 + cfg.translate) as f64;
    let ty = rng.uniform(0.5 - cfg.translate, 0.5 + cfg.translate) as f64;
    Affine::translate(-(src_w as f64) / 2.0, -(src_h as f64) / 2.0)
        .then(&Affine::rotate(angle))
        .then(&Affine::scale(scale.max(1e-3), scale.max(1e-3)))
        .then(&Affine::shear(shx, shy))
        .then(&Affine::translate(tx * out_w as f64, ty * out_h as f64))
}

/// Random affine (scale, translate, shear, rotation) of a sample into `out_w x out_h`.
pub fn random_affine(s: &Sample, out_w: u32, out_h: u32, cfg: &AugmentConfig, rng: &mut Rng) -> Sample {
    let m = random_affine_matrix(s.image.width, s.image.height, out_w, out_h, cfg, rng);
    affine_sample(s, &m, out_w, out_h, &cfg.box_filter())
}

/// [`random_affine`] of the sample whose image is `plane`'s source image ([`Plane::render`]) and whose boxes are
/// `boxes`, without rendering it (mosaic tiles are warped where they lie). When `orig_areas` is provided, each box's
/// `min_area_ratio` check uses `orig_areas[i] * |det(m)|` as its unclipped area.
pub(crate) fn random_affine_plane(
    plane: &Plane,
    boxes: &[BBox],
    orig_areas: Option<&[f32]>,
    out_w: u32,
    out_h: u32,
    cfg: &AugmentConfig,
    rng: &mut Rng,
) -> Sample {
    let (w, h) = (plane.width, plane.height);
    let m = random_affine_matrix(w, h, out_w, out_h, cfg, rng);
    if m.is_identity() && (w, h) == (out_w, out_h) {
        return Sample { image: plane.render(), boxes: boxes.to_vec() };
    }
    Sample {
        image: warp_plane(plane, &m, out_w, out_h),
        boxes: transform_boxes_with_areas(boxes, orig_areas, w, h, &m, out_w, out_h, &cfg.box_filter()),
    }
}

/// Mirrors a sample left to right in place.
pub fn flip_lr(s: &mut Sample) {
    let stride = s.image.stride();
    let h = s.image.height as usize;
    if stride > 0 && h > 0 {
        crate::simd::assert_image_data(&s.image);
        crate::par::for_rows(&mut s.image.data[..h * stride], stride, |_, row| {
            crate::simd::planar::flip_lr_row(row);
        });
    }
    for b in &mut s.boxes {
        b.cx = 1.0 - b.cx;
    }
}

/// Mirrors a sample top to bottom in place.
pub fn flip_ud(s: &mut Sample) {
    let stride = s.image.stride();
    let h = s.image.height as usize;
    let half = h / 2;
    if stride > 0 && half > 0 {
        let total = h.checked_mul(stride).expect("flip_ud image size overflow");
        let data = &mut s.image.data[..total];
        let (top, bot) = data.split_at_mut((h - half) * stride);
        for (t, b) in top[..half * stride].chunks_exact_mut(stride).zip(bot.chunks_exact_mut(stride).rev()) {
            t.swap_with_slice(b);
        }
    }
    for b in &mut s.boxes {
        b.cy = 1.0 - b.cy;
    }
}

/// Target `(width, height)` after scaling `(w, h)` so its long side is `long` pixels.
pub(crate) fn long_side_dims(w: u32, h: u32, long: u32) -> (u32, u32) {
    let r = long as f64 / w.max(h) as f64;
    let nw = ((w as f64 * r).round() as u32).max(1);
    let nh = ((h as f64 * r).round() as u32).max(1);
    (nw, nh)
}

/// Resizes a sample so its long side is `long` pixels (keeping the aspect ratio). Boxes are normalised, so they do
/// not change.
pub fn resize_long_side(s: Sample, long: u32) -> Sample {
    let (w, h) = (s.image.width, s.image.height);
    let (nw, nh) = long_side_dims(w, h, long);
    if (nw, nh) == (w, h) {
        return s;
    }
    let image = crate::resize::resize(&s.image, nw, nh);
    crate::buffers::recycle(s.image.data);
    Sample { image, boxes: s.boxes }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::image::Image;

    fn transform_boxes_ref(
        boxes: &[BBox],
        src_w: u32,
        src_h: u32,
        m: &Affine,
        width: u32,
        height: u32,
        filter: &BoxFilter,
    ) -> Vec<BBox> {
        let area_scale = m.det().abs() as f32;
        let (fw, fh) = (width as f32, height as f32);
        let mut out = Vec::new();
        for b in boxes {
            let [x1, y1, x2, y2] = b.pixel_xyxy(src_w, src_h);
            let corners = [(x1, y1), (x2, y1), (x1, y2), (x2, y2)];
            let (mut lx, mut ly, mut hx, mut hy) = (f32::MAX, f32::MAX, f32::MIN, f32::MIN);
            for (x, y) in corners {
                let (u, v) = m.apply(x as f64, y as f64);
                let (u, v) = (u as f32, v as f32);
                lx = lx.min(u);
                ly = ly.min(v);
                hx = hx.max(u);
                hy = hy.max(v);
            }
            let (cx1, cy1, cx2, cy2) =
                (lx.clamp(0.0, fw), ly.clamp(0.0, fh), hx.clamp(0.0, fw), hy.clamp(0.0, fh));
            let unclipped = (x2 - x1) * (y2 - y1) * area_scale;
            if filter.keep(cx2 - cx1, cy2 - cy1, unclipped) {
                out.push(BBox::from_pixel_xyxy(b.class, [cx1, cy1, cx2, cy2], width, height));
            }
        }
        out
    }

    #[test]
    fn transform_boxes_fast_and_general_match_reference_bit_exact() {
        let boxes = vec![
            BBox::new(0, 0.25, 0.35, 0.2, 0.3),
            BBox::new(1, 0.92, 0.1, 0.25, 0.2),
            BBox::new(2, 0.5, 0.5, 0.01, 0.01),
            BBox::new(3, 0.1, 0.85, 0.18, 0.4),
        ];
        let filter = BoxFilter::default();
        // Axis-aligned matrices match the 4-corner AABB reference bit for bit (including boundary clipping).
        let axis_matrices =
            [Affine([1.25, 0.0, -30.5, 0.0, 0.85, 14.25]), Affine([-0.9, 0.0, 640.0, 0.0, -1.1, 480.0])];
        for m in &axis_matrices {
            let got = transform_boxes(&boxes, 640, 480, m, 640, 640, &filter);
            let want = transform_boxes_ref(&boxes, 640, 480, m, 640, 640, &filter);
            assert_eq!(got.len(), want.len(), "{m:?}");
            for (g, w) in got.iter().zip(&want) {
                assert_eq!(g.class, w.class);
                assert_eq!(
                    [g.cx.to_bits(), g.cy.to_bits(), g.w.to_bits(), g.h.to_bits()],
                    [w.cx.to_bits(), w.cy.to_bits(), w.w.to_bits(), w.h.to_bits()],
                    "{m:?}"
                );
            }
        }
        // Interior rotated/sheared boxes match the 4-corner AABB reference bit for bit.
        let interior = vec![BBox::new(0, 0.35, 0.4, 0.15, 0.2), BBox::new(2, 0.5, 0.5, 0.1, 0.12)];
        let general = Affine::translate(-320.0, -240.0)
            .then(&Affine::rotate(13.5))
            .then(&Affine::scale(0.92, 1.07))
            .then(&Affine::shear(3.0, -2.5))
            .then(&Affine::translate(310.0, 260.0));
        let got = transform_boxes(&interior, 640, 480, &general, 640, 640, &filter);
        let want = transform_boxes_ref(&interior, 640, 480, &general, 640, 640, &filter);
        assert_eq!(got.len(), want.len());
        for (g, w) in got.iter().zip(&want) {
            assert_eq!(g.class, w.class);
            assert_eq!(
                [g.cx.to_bits(), g.cy.to_bits(), g.w.to_bits(), g.h.to_bits()],
                [w.cx.to_bits(), w.cy.to_bits(), w.w.to_bits(), w.h.to_bits()],
            );
        }
    }

    #[test]
    fn transform_box_general_sutherland_hodgman_clipping() {
        let perm = BoxFilter { min_px: 0.0, min_area_ratio: 0.0, max_aspect: 1e9 };
        let s2 = std::f64::consts::SQRT_2;

        // (a) Rotated box strictly outside a canvas corner whose naive AABB overlaps [0, 100] x [0, 100].
        // A square [0, 25*sqrt(2)]^2 rotated 45° and placed so its diamond vertices are:
        // (5, -20), (-20, 5), (-45, -20), (-20, -45). Edge (5,-20)->(-20,5) is x+y = -15 < 0: zero visible pixels!
        let side = (25.0 * s2) as f32;
        let sq = [BBox::from_pixel_xyxy(0, [0.0, 0.0, side, side], 100, 100)];
        let to_corner = |tx: f64, ty: f64| {
            Affine::translate(-0.5 * side as f64, -0.5 * side as f64)
                .then(&Affine::rotate(45.0))
                .then(&Affine::translate(tx, ty))
        };
        for (tx, ty) in [(-20.0, -20.0), (120.0, -20.0), (-20.0, 120.0), (120.0, 120.0)] {
            let m = to_corner(tx, ty);
            // Confirm naive AABB would have created a ghost box, while exact clipping drops it.
            assert!(!transform_boxes_ref(&sq, 100, 100, &m, 100, 100, &perm).is_empty());
            assert!(
                transform_boxes(&sq, 100, 100, &m, 100, 100, &perm).is_empty(),
                "ghost box at corner ({tx}, {ty})"
            );
        }
        // Also check boundary-only tangency (single vertex touching (0, 0), diamond centered at (-25, 0)):
        // vertex (0, 0) touches x = 0, rest is in x < 0 -> zero area, dropped.
        assert!(transform_boxes(&sq, 100, 100, &to_corner(-25.0, 0.0), 100, 100, &perm).is_empty());

        // (b) Partially clipped rotated box has the exact tight AABB of the visible clipped polygon.
        // Diamond centered at (-10, 50) with half-diagonal 20: vertices (10,50), (-10,70), (-30,50), (-10,30).
        // Visible intersection with [0, 100]^2 is triangle (0, 40), (10, 50), (0, 60) -> AABB [0, 40, 10, 60]
        // (naive AABB-then-clamp would wrongly give [0, 30, 10, 70]).
        let side20 = (20.0 * s2) as f32;
        let sq20 = [BBox::from_pixel_xyxy(3, [0.0, 0.0, side20, side20], 100, 100)];
        let m_partial = Affine::translate(-0.5 * side20 as f64, -0.5 * side20 as f64)
            .then(&Affine::rotate(45.0))
            .then(&Affine::translate(-10.0, 50.0));
        let clipped = transform_boxes(&sq20, 100, 100, &m_partial, 100, 100, &perm);
        assert_eq!(clipped.len(), 1);
        assert_eq!(clipped[0].class, 3);
        let [cx1, cy1, cx2, cy2] = clipped[0].pixel_xyxy(100, 100);
        for (got, want) in [cx1, cy1, cx2, cy2].into_iter().zip([0.0f32, 40.0, 10.0, 60.0]) {
            assert!((got - want).abs() < 1e-4, "got [{cx1}, {cy1}, {cx2}, {cy2}], want [0, 40, 10, 60]");
        }

        // All-4-edges clipped rotated square -> 8-vertex octagon inside [0, 20] x [0, 20].
        let big_side = (25.0 * s2) as f32;
        let big = [BBox::from_pixel_xyxy(1, [0.0, 0.0, big_side, big_side], 100, 100)];
        let m_oct = Affine::translate(-0.5 * big_side as f64, -0.5 * big_side as f64)
            .then(&Affine::rotate(45.0))
            .then(&Affine::translate(10.0, 10.0));
        let oct = transform_boxes(&big, 100, 100, &m_oct, 20, 20, &perm);
        assert_eq!(oct.len(), 1);
        let [ox1, oy1, ox2, oy2] = oct[0].pixel_xyxy(20, 20);
        for (got, want) in [ox1, oy1, ox2, oy2].into_iter().zip([0.0f32, 0.0, 20.0, 20.0]) {
            assert!((got - want).abs() < 1e-4, "octagon AABB [{ox1}, {oy1}, {ox2}, {oy2}]");
        }

        // (c) NaN / Inf coordinates or affine entries are safely rejected.
        let bad_boxes = [BBox::new(0, f32::NAN, 0.5, 0.2, 0.2), BBox::new(1, 0.5, f32::INFINITY, 0.2, 0.2)];
        assert!(transform_boxes(&bad_boxes, 100, 100, &m_partial, 100, 100, &perm).is_empty());
        assert!(transform_boxes(&bad_boxes, 100, 100, &Affine::IDENTITY, 100, 100, &perm).is_empty());

        // (d) `orig_areas` override enforces `min_area_ratio` identically in `transform_boxes_with_areas`
        // and `transform_boxes_in_place` for both axis-aligned and general matrices.
        let bx = [BBox::from_pixel_xyxy(0, [10.0, 10.0, 20.0, 20.0], 100, 100)]; // 10x10 = 100 px^2
        let filter = BoxFilter::default(); // min_area_ratio = 0.1
        for m in [
            Affine::scale(1.0, 1.0),
            Affine::translate(-50.0, -50.0).then(&Affine::rotate(20.0)).then(&Affine::translate(50.0, 50.0)),
        ] {
            // Original pre-clip area 5000 px^2 -> 100 / 5000 = 0.02 < 0.1 => dropped.
            assert!(
                transform_boxes_with_areas(&bx, Some(&[5000.0]), 100, 100, &m, 100, 100, &filter).is_empty()
            );
            let mut in_place = bx.to_vec();
            transform_boxes_in_place(&mut in_place, Some(&[5000.0]), 100, 100, &m, 100, 100, &filter);
            assert!(in_place.is_empty());
            // Original pre-clip area 200 px^2 -> 100 / 200 = 0.5 >= 0.1 => kept.
            let kept = transform_boxes_with_areas(&bx, Some(&[200.0]), 100, 100, &m, 100, 100, &filter);
            let mut kept_ip = bx.to_vec();
            transform_boxes_in_place(&mut kept_ip, Some(&[200.0]), 100, 100, &m, 100, 100, &filter);
            assert_eq!(kept.len(), 1);
            assert_eq!(kept, kept_ip);
        }
    }

    #[test]
    fn flips_match_reference_across_widths_and_heights() {
        for (w, h) in [(1, 1), (3, 2), (16, 3), (31, 4), (32, 5), (33, 6), (48, 7), (67, 8)] {
            let mut data = vec![0u8; (w * h * 3) as usize];
            for (i, b) in data.iter_mut().enumerate() {
                *b = ((i * 37 + 13) % 251) as u8;
            }
            let orig = Sample {
                image: Image { width: w, height: h, data },
                boxes: vec![BBox::new(0, 0.25, 0.3, 0.2, 0.4)],
            };
            let mut lr = orig.clone();
            flip_lr(&mut lr);
            for y in 0..h {
                for x in 0..w {
                    assert_eq!(lr.image.pixel(x, y), orig.image.pixel(w - 1 - x, y), "lr {w}x{h} ({x},{y})");
                }
            }
            assert!((lr.boxes[0].cx - 0.75).abs() < 1e-6);

            let mut ud = orig.clone();
            flip_ud(&mut ud);
            for y in 0..h {
                for x in 0..w {
                    assert_eq!(ud.image.pixel(x, y), orig.image.pixel(x, h - 1 - y), "ud {w}x{h} ({x},{y})");
                }
            }
            assert!((ud.boxes[0].cy - 0.7).abs() < 1e-6);
        }
        // Oversized backing buffer: only the declared `height` rows are flipped; trailing bytes stay untouched.
        let mut oversized = Sample {
            image: Image { width: 1, height: 2, data: vec![1, 2, 3, 4, 5, 6, 7, 8, 9] },
            boxes: vec![BBox::new(0, 0.5, 0.25, 0.2, 0.2)],
        };
        flip_ud(&mut oversized);
        assert_eq!(oversized.image.data, vec![4, 5, 6, 1, 2, 3, 7, 8, 9]);
        // Truncated backing buffer panics before swapping any rows.
        let truncated = std::panic::catch_unwind(|| {
            let mut s = Sample {
                image: Image { width: 1, height: 4, data: vec![1, 2, 3, 4, 5, 6, 7, 8, 9] },
                boxes: vec![],
            };
            flip_ud(&mut s);
        });
        assert!(truncated.is_err());
    }

    #[test]
    fn flip_lr_and_box_filter_edge_cases() {
        // Zero-width/zero-height images do not panic in `flip_lr`.
        for (w, h) in [(0u32, 0u32), (0, 5), (5, 0)] {
            let mut s = Sample {
                image: Image { width: w, height: h, data: Vec::new() },
                boxes: vec![BBox::new(0, 0.25, 0.5, 0.2, 0.2)],
            };
            flip_lr(&mut s);
            assert!((s.boxes[0].cx - 0.75).abs() < 1e-6);
        }
        // Oversized backing buffer leaves trailing bytes untouched; truncated panics.
        let mut oversized = Sample {
            image: Image { width: 2, height: 1, data: vec![1, 2, 3, 4, 5, 6, 9, 9, 9] },
            boxes: vec![],
        };
        flip_lr(&mut oversized);
        assert_eq!(oversized.image.data, vec![4, 5, 6, 1, 2, 3, 9, 9, 9]);
        let truncated = std::panic::catch_unwind(|| {
            let mut s =
                Sample { image: Image { width: 4, height: 2, data: vec![1, 2, 3, 4, 5, 6] }, boxes: vec![] };
            flip_lr(&mut s);
        });
        assert!(truncated.is_err());
        // Permissive BoxFilter (`min_px == 0.0`) still rejects zero-area, negative, and NaN inputs.
        let perm = BoxFilter { min_px: 0.0, min_area_ratio: 0.0, max_aspect: 1e9 };
        assert!(!perm.keep(0.0, 10.0, 100.0));
        assert!(!perm.keep(10.0, 0.0, 100.0));
        assert!(!perm.keep(10.0, 10.0, 0.0));
        assert!(!perm.keep(10.0, 10.0, f32::NAN));
        assert!(!perm.keep(10.0, 10.0, -1.0));
        assert!(perm.keep(1.0, 1.0, 1.0));
        // Invertible shear must not expand a zero-width or inverted annotation into a positive-area box.
        let shear = Affine([1.0, 1.0, -32.0, 0.0, 1.0, 0.0]);
        let degenerate = vec![BBox::new(0, 0.5, 0.5, 0.0, 0.5), BBox::new(1, 0.5, 0.5, -0.2, -0.2)];
        assert!(transform_boxes(&degenerate, 64, 64, &shear, 64, 64, &BoxFilter::default()).is_empty());
        assert!(transform_boxes(&degenerate, 64, 64, &shear, 64, 64, &perm).is_empty());
        let mut degen_in_place = degenerate;
        transform_boxes_in_place(&mut degen_in_place, None, 64, 64, &shear, 64, 64, &BoxFilter::default());
        assert!(degen_in_place.is_empty());
        // `transform_boxes_in_place` matches `transform_boxes` bit for bit and handles zero output size.
        let boxes = vec![BBox::new(0, 0.5, 0.5, 0.3, 0.4), BBox::new(1, 0.99, 0.99, 0.01, 0.01)];
        let m = Affine::rotate(11.0).then(&Affine::translate(20.0, 10.0));
        let want = transform_boxes(&boxes, 100, 100, &m, 64, 64, &BoxFilter::default());
        let mut got = boxes.clone();
        transform_boxes_in_place(&mut got, None, 100, 100, &m, 64, 64, &BoxFilter::default());
        assert_eq!(got, want);
        let mut zero_out = boxes.clone();
        transform_boxes_in_place(&mut zero_out, None, 100, 100, &m, 0, 64, &BoxFilter::default());
        assert!(zero_out.is_empty());
        // Singular affine collapses the image to border padding and must drop all boxes, even when its
        // collapsed diagonal bounding box would otherwise have positive width and height.
        let singular = Affine([0.0, 1.0, 0.0, 0.0, 1.0, 0.0]);
        assert!(singular.inverse().is_none());
        assert!(transform_boxes(&boxes, 100, 100, &singular, 64, 64, &perm).is_empty());
        let mut sing_in_place = boxes.clone();
        transform_boxes_in_place(&mut sing_in_place, None, 100, 100, &singular, 64, 64, &perm);
        assert!(sing_in_place.is_empty());
        let sample = Sample { image: Image::new(32, 32, [200, 10, 20]), boxes };
        let warped = affine_sample(&sample, &singular, 32, 32, &perm);
        assert!(warped.boxes.is_empty());
        assert!(warped.image.data.iter().all(|&b| b == PAD_VALUE));
        // Rotated thin sliver whose clipped polygon has 4.5% visibility (area 9 / 200) must be dropped by
        // `min_area_ratio = 0.1` even though its enclosing AABB has area 30 (15% of 200).
        let sliver = vec![BBox::from_pixel_xyxy(0, [0.0, 0.0, 100.0, 1.0], 100, 100)];
        let m_sliver = Affine([1.0, -1.0, -95.0, 1.0, 1.0, -75.0]);
        assert!(
            transform_boxes(&sliver, 100, 100, &m_sliver, 100, 100, &BoxFilter::default()).is_empty(),
            "4.5%-visible rotated sliver must not survive 10% min_area_ratio via AABB inflation"
        );
    }
}
