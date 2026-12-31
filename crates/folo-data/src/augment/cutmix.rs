//! CutMix: a rectangle of one sample replaced by the same rectangle of another, with the boxes of both.

use super::geometry::{BoxFilter, compact_boxes_and_weights};
use super::mosaic::extend_boxes_and_weights;
use super::photometric::MIN_VISIBLE_AREA_RATIO;
use crate::bbox::BBox;
use crate::image::Sample;
use crate::rng::Rng;
use crate::simd::assert_image_data;

/// Rectangles drawn for one cut, to find one that hides little.
const CANDIDATES: usize = 3;

fn area([x0, y0, x1, y1]: [f32; 4]) -> f32 {
    (x1 - x0).max(0.0) * (y1 - y0).max(0.0)
}

fn intersect(a: [f32; 4], b: [f32; 4]) -> [f32; 4] {
    [a[0].max(b[0]), a[1].max(b[1]), a[2].min(b[2]), a[3].min(b[3])]
}

/// A rectangle around a random point, of the image's shape and a uniformly random share of its area, less what lies
/// outside the image.
fn random_rect(w: u32, h: u32, rng: &mut Rng) -> [u32; 4] {
    let side = rng.uniform(0.0, 1.0).sqrt();
    let mut span = |n: u32| {
        let (half, centre) = (side * n as f32 / 2.0, rng.uniform(0.0, n as f32));
        [(centre - half).max(0.0).round() as u32, ((centre + half).round() as u32).min(n)]
    };
    let ([x0, x1], [y0, y1]) = (span(w), span(h));
    [x0, y0, x1, y1]
}

/// What is left to see of box `b` under `rect`: the smallest box around it and its area.
fn uncovered(b: [f32; 4], rect: [f32; 4]) -> ([f32; 4], f32) {
    let mut left = b;
    // Only a rectangle that covers a whole side of the box makes it smaller.
    for (near, far) in [(0, 2), (1, 3)] {
        let across = (1 - near, 3 - near);
        if rect[across.0] <= b[across.0] && rect[across.1] >= b[across.1] {
            if rect[near] <= b[near] {
                left[near] = rect[far].clamp(b[near], b[far]);
            }
            if rect[far] >= b[far] {
                left[far] = rect[near].clamp(left[near], b[far]);
            }
        }
    }
    (left, (area(b) - area(intersect(b, rect))).max(0.0))
}

/// Replaces a random rectangle of `s` by that of `other`, an image of the same size, and joins their boxes.
///
/// - Boxes of `other` are clipped to the rectangle and dropped when they fail `filter`, for which a box had its whole
///   area before.
/// - Boxes of `s` shrink to what is still visible, and are dropped when that fails `filter` or is less than
///   [`MIN_VISIBLE_AREA_RATIO`] of them.
/// - Of three random rectangles it takes the one that hides the least of `s`'s boxes, among those that show a box of
///   `other`. If none does, `s` stays as it is.
pub fn cutmix(s: &mut Sample, other: &Sample, filter: &BoxFilter, rng: &mut Rng) {
    cutmix_rect(s, other, filter, rng);
}

/// [`cutmix`], returning the rectangle `[x0, y0, x1, y1)` it has replaced.
pub(crate) fn cutmix_rect(
    s: &mut Sample,
    other: &Sample,
    filter: &BoxFilter,
    rng: &mut Rng,
) -> Option<[u32; 4]> {
    let (w, h) = (s.image.width, s.image.height);
    assert_eq!((w, h), (other.image.width, other.image.height), "cutmix needs images of the same size");
    for sample in [&*s, other] {
        assert_image_data(&sample.image);
        if let Some(weights) = &sample.weights {
            assert_eq!(weights.len(), sample.boxes.len(), "cutmix weights length must match boxes length");
        }
    }
    // Always the same number of draws, whatever the boxes.
    let rects: [[u32; 4]; CANDIDATES] = std::array::from_fn(|_| random_rect(w, h, rng));

    // A box of `other` as the rectangle shows it.
    let shown = |b: &BBox, rect: [f32; 4]| {
        let whole = b.pixel_xyxy(w, h);
        let part = intersect(whole, rect);
        let kept = filter.keep_with_area(part[2] - part[0], part[3] - part[1], area(part), area(whole));
        kept.then(|| if part == whole { *b } else { BBox::from_pixel_xyxy(b.class, part, w, h) })
    };
    let hidden = |rect: [f32; 4]| -> f32 {
        let share = |b: &BBox| {
            let whole = b.pixel_xyxy(w, h);
            area(intersect(whole, rect)) / area(whole).max(f32::MIN_POSITIVE)
        };
        s.boxes.iter().map(share).sum()
    };
    let float = |rect: [u32; 4]| rect.map(|v| v as f32);
    let rect = rects
        .into_iter()
        .filter(|&rect| other.boxes.iter().any(|b| shown(b, float(rect)).is_some()))
        .min_by(|&a, &b| hidden(float(a)).total_cmp(&hidden(float(b))))?;

    let stride = s.image.stride();
    let columns = 3 * rect[0] as usize..3 * rect[2] as usize;
    for y in rect[1] as usize..rect[3] as usize {
        let row = y * stride + columns.start..y * stride + columns.end;
        s.image.data[row.clone()].copy_from_slice(&other.image.data[row]);
    }

    let cut = float(rect);
    compact_boxes_and_weights(&mut s.boxes, s.weights.as_mut(), |_, b| {
        let whole = b.pixel_xyxy(w, h);
        let (left, visible) = uncovered(whole, cut);
        if visible == area(whole) {
            return Some(b);
        }
        let kept = visible >= MIN_VISIBLE_AREA_RATIO * area(whole)
            && filter.keep_with_area(left[2] - left[0], left[3] - left[1], visible, area(whole));
        kept.then(|| if left == whole { b } else { BBox::from_pixel_xyxy(b.class, left, w, h) })
    });
    let (mut boxes, mut weights) = (other.boxes.clone(), other.weights.clone());
    compact_boxes_and_weights(&mut boxes, weights.as_mut(), |_, b| shown(&b, cut));
    extend_boxes_and_weights(&mut s.boxes, &mut s.weights, &boxes, weights.as_deref());
    Some(rect)
}
