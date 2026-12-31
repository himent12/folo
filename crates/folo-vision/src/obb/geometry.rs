//! Rotated boxes and their exact IoU.
//!
//! The box type itself lives in folo-data ([`ObbBox`]), so labels, augmentation, the loss and the metrics share one
//! angle convention.

use rayon::prelude::*;

pub use folo_data::dataset::obb::{ObbBox, quad_intersection_area};

/// Box pairs above which [`rotated_iou_matrix`] runs in parallel.
const PAR_PAIRS: usize = 1 << 12;

/// The four corners of a box in drawing order ([`ObbBox::corners`]).
pub fn xywhr_to_corners(b: &ObbBox) -> [[f32; 2]; 4] {
    b.corners()
}

/// The smallest rotated box around four corners, with its angle in `[0, π/2)` ([`ObbBox::from_corners`]). `None` when
/// the corners are not finite or lie on one line.
pub fn corners_to_xywhr(corners: &[[f32; 2]; 4]) -> Option<ObbBox> {
    ObbBox::from_corners(corners)
}

/// A rotated box prepared for many IoU computations: its corners, area and axis-aligned bounds.
#[derive(Clone, Copy, Debug)]
pub struct RotatedRect {
    corners: [[f64; 2]; 4],
    /// `[x1, y1, x2, y2]`; empty (`inf, inf, -inf, -inf`) for an invalid box, so it overlaps nothing.
    aabb: [f64; 4],
    area: f64,
}

impl RotatedRect {
    /// Prepares `b`. A box with a non-finite number or a side that is not positive overlaps nothing.
    pub fn new(b: &ObbBox) -> Self {
        let corners = b.corners_f64();
        let mut aabb = [f64::INFINITY, f64::INFINITY, f64::NEG_INFINITY, f64::NEG_INFINITY];
        if b.is_valid() {
            for [x, y] in corners {
                aabb = [aabb[0].min(x), aabb[1].min(y), aabb[2].max(x), aabb[3].max(y)];
            }
        }
        RotatedRect { corners, aabb, area: b.w as f64 * b.h as f64 }
    }

    /// Area of the overlap of the two axis-aligned bounds, an upper bound of the overlap of the boxes.
    #[inline]
    fn bounds_overlap(&self, o: &Self) -> f64 {
        let w = self.aabb[2].min(o.aabb[2]) - self.aabb[0].max(o.aabb[0]);
        let h = self.aabb[3].min(o.aabb[3]) - self.aabb[1].max(o.aabb[1]);
        if w > 0.0 && h > 0.0 { w * h } else { 0.0 }
    }

    #[inline]
    fn iou_of(&self, o: &Self, inter: f64) -> f64 {
        let inter = inter.min(self.area.min(o.area));
        inter / (self.area + o.area - inter)
    }

    /// Exact IoU: the shared polygon's area over the union's.
    pub fn iou(&self, o: &Self) -> f64 {
        if self.bounds_overlap(o) <= 0.0 {
            return 0.0;
        }
        self.iou_of(o, quad_intersection_area(&self.corners, &o.corners))
    }

    /// Whether the IoU is greater than `threshold`, which must be 0 or more. The bounds and the areas alone reject most
    /// pairs, so this is much cheaper than [`RotatedRect::iou`] on boxes that are mostly apart.
    #[inline]
    pub fn iou_exceeds(&self, o: &Self, threshold: f64) -> bool {
        let bound = self.bounds_overlap(o);
        // The IoU grows with the overlap, which is at most the overlap of the bounds and the smaller area. The small
        // margin keeps rounding from rejecting a pair that sits exactly on that limit.
        bound > 0.0
            && self.iou_of(o, bound) * (1.0 + 1e-9) > threshold
            && self.iou_of(o, quad_intersection_area(&self.corners, &o.corners)) > threshold
    }
}

/// Exact IoU of two rotated boxes, from the area of the polygon they share (Sutherland–Hodgman clipping and the shoelace
/// formula). 0 when either box is invalid.
pub fn rotated_iou(a: &ObbBox, b: &ObbBox) -> f32 {
    RotatedRect::new(a).iou(&RotatedRect::new(b)) as f32
}

/// [`rotated_iou`] of every pair, row-major `[a.len(), b.len()]`.
pub fn rotated_iou_matrix(a: &[ObbBox], b: &[ObbBox]) -> Vec<f32> {
    let mut out = vec![0.0; a.len() * b.len()];
    if out.is_empty() {
        return out;
    }
    let cols: Vec<RotatedRect> = b.iter().map(RotatedRect::new).collect();
    let row = |(out, a): (&mut [f32], &ObbBox)| {
        let r = RotatedRect::new(a);
        out.iter_mut().zip(&cols).for_each(|(o, c)| *o = r.iou(c) as f32);
    };
    if a.len() * b.len() >= PAR_PAIRS {
        out.par_chunks_mut(b.len()).zip(a).for_each(row);
    } else {
        out.chunks_mut(b.len()).zip(a).for_each(row);
    }
    out
}
