//! Lightweight domain-agnostic photometric & occlusion augmentations: separable 3×3 box blur, luminance grayscale,
//! and mild random erasing / cutout.
//!
//! Every operation uses integer / exact IEEE-754 arithmetic with zero per-pixel heap allocations and has a bit-exact
//! counterpart for [`TrainTransform::apply_into_planar`](super::TrainTransform).

use crate::bbox::BBox;
use crate::buffers::scratch_u32;
use crate::image::{Image, Sample};
use crate::letterbox::PAD_VALUE;
use crate::par::for_bands;
use crate::rng::Rng;
use crate::simd::{PlanarDst, assert_image_data};

/// Minimum fraction of a box's area that must remain unoccluded after [`random_erasing`] for the box to be kept.
pub const MIN_VISIBLE_AREA_RATIO: f32 = 0.2;

/// Exact fixed-point multiplier for `((sum + 4) / 9)` over `sum ∈ 0..=2295` (`2299 * 7282 / 65536` matches integer
/// division for every possible 9-pixel `u8` sum).
const DIV9_MUL: u32 = 7282;

#[inline]
fn hsum_row(src: &[u8], dst: &mut [u32], w: usize) {
    debug_assert_eq!(src.len(), w * 3);
    debug_assert_eq!(dst.len(), w * 3);
    if w == 1 {
        dst[0] = src[0] as u32 * 3;
        dst[1] = src[1] as u32 * 3;
        dst[2] = src[2] as u32 * 3;
        return;
    }
    // Left border (x = 0): clamp x - 1 -> 0.
    for c in 0..3 {
        dst[c] = src[c] as u32 * 2 + src[3 + c] as u32;
    }
    // Interior pixels (1..w - 1): contiguous slice zip for auto-vectorisation.
    let mid_len = (w - 2) * 3;
    let left = &src[..mid_len];
    let center = &src[3..3 + mid_len];
    let right = &src[6..6 + mid_len];
    let out = &mut dst[3..3 + mid_len];
    for (((o, &l), &c), &r) in out.iter_mut().zip(left).zip(center).zip(right) {
        *o = l as u32 + c as u32 + r as u32;
    }
    // Right border (x = w - 1): clamp x + 1 -> w - 1.
    let last = (w - 1) * 3;
    for c in 0..3 {
        dst[last + c] = src[last - 3 + c] as u32 + src[last + c] as u32 * 2;
    }
}

#[inline]
fn write_blurred_row(prev: &[u32], curr: &[u32], next: &[u32], dst: &mut [u8]) {
    debug_assert_eq!(prev.len(), dst.len());
    debug_assert_eq!(curr.len(), dst.len());
    debug_assert_eq!(next.len(), dst.len());
    for (((o, &p), &c), &n) in dst.iter_mut().zip(prev).zip(curr).zip(next) {
        *o = (((p + c + n + 4) * DIV9_MUL) >> 16) as u8;
    }
}

/// Applies an in-place separable 3×3 box blur with clamped borders: each output byte is `((sum_9 + 4) / 9)`.
/// Uses a 3-row TLS scratch ring buffer (`3 * width * 3` `u32`s) with zero per-pixel allocations.
pub fn box_blur_3x3(img: &mut Image) {
    let (w, h) = (img.width as usize, img.height as usize);
    if w == 0 || h == 0 || (w == 1 && h == 1) {
        return;
    }
    assert_image_data(img);
    let stride = w * 3;
    let mut ring = scratch_u32(3 * stride);
    let (r0, rest) = ring.split_at_mut(stride);
    let (r1, r2) = rest.split_at_mut(stride);
    let rows = [r0, r1, r2];

    // Prime row 0 (and row 1 when h > 1) before overwriting row 0 in place.
    hsum_row(&img.data[..stride], rows[0], w);
    if h == 1 {
        write_blurred_row(rows[0], rows[0], rows[0], &mut img.data[..stride]);
        return;
    }
    hsum_row(&img.data[stride..2 * stride], rows[1], w);
    write_blurred_row(rows[0], rows[0], rows[1], &mut img.data[..stride]);

    for y in 1..h {
        let prev_i = (y - 1) % 3;
        let curr_i = y % 3;
        let next_i = if y + 1 < h {
            let ni = (y + 1) % 3;
            let src_off = (y + 1) * stride;
            hsum_row(&img.data[src_off..src_off + stride], rows[ni], w);
            ni
        } else {
            curr_i
        };
        let dst_off = y * stride;
        write_blurred_row(rows[prev_i], rows[curr_i], rows[next_i], &mut img.data[dst_off..dst_off + stride]);
    }
}

/// Converts `img` in place to BT.601 integer luminance grayscale: `Y = (77*R + 150*G + 29*B + 128) >> 8`, replicated
/// across all three RGB channels.
pub fn to_grayscale(img: &mut Image) {
    let (stride, h) = (img.stride(), img.height as usize);
    if stride == 0 || h == 0 {
        return;
    }
    assert_image_data(img);
    for_bands(&mut img.data[..h * stride], stride, |_, band| {
        for px in band.as_chunks_mut::<3>().0 {
            let luma = ((77 * px[0] as u32 + 150 * px[1] as u32 + 29 * px[2] as u32 + 128) >> 8) as u8;
            *px = [luma, luma, luma];
        }
    });
}

/// Planned random-erasing cutout rectangles `[x0, y0, x1, y1]` (1–2 rectangles, zero heap allocations).
#[derive(Clone, Copy, Debug)]
pub(crate) struct ErasePlan {
    rects: [[u32; 4]; 2],
    len: usize,
}

impl ErasePlan {
    #[inline]
    pub(crate) fn rects(&self) -> &[[u32; 4]] {
        &self.rects[..self.len]
    }
}

/// Samples 1–2 mild cutout rectangles covering 2–10% of the `w x h` image area in total.
pub(crate) fn plan_erasing(w: u32, h: u32, rng: &mut Rng) -> ErasePlan {
    if w == 0 || h == 0 {
        return ErasePlan { rects: [[0; 4]; 2], len: 0 };
    }
    let count = 1 + rng.below(2); // 1 or 2 rectangles
    let total_frac = rng.uniform(0.02, 0.10);
    let fracs = if count == 1 {
        [total_frac, 0.0]
    } else {
        let split = rng.uniform(0.3, 0.7);
        [total_frac * split, total_frac * (1.0 - split)]
    };
    let img_area = w as f32 * h as f32;
    let mut rects = [[0u32; 4]; 2];
    for i in 0..count {
        let r = rng.uniform(1.0, 3.0);
        let aspect = if rng.below(2) == 0 { r } else { 1.0 / r };
        let target_area = img_area * fracs[i];
        let rw = ((target_area * aspect).sqrt().round() as u32).clamp(1, w);
        let rh = ((target_area / aspect).sqrt().round() as u32).clamp(1, h);
        let x0 = if w == rw { 0 } else { rng.below((w - rw) as usize + 1) as u32 };
        let y0 = if h == rh { 0 } else { rng.below((h - rh) as usize + 1) as u32 };
        rects[i] = [x0, y0, x0 + rw, y0 + rh];
    }
    ErasePlan { rects, len: count }
}

#[inline]
fn intersect_rect(a: [f32; 4], b: [f32; 4]) -> [f32; 4] {
    let x1 = a[0].max(b[0]);
    let y1 = a[1].max(b[1]);
    let x2 = a[2].min(b[2]).max(x1);
    let y2 = a[3].min(b[3]).max(y1);
    [x1, y1, x2, y2]
}

#[inline]
fn rect_area(r: [f32; 4]) -> f32 {
    (r[2] - r[0]).max(0.0) * (r[3] - r[1]).max(0.0)
}

/// Drops any box whose remaining visible area after masking `plan`'s cutout rectangles is `< 20%` of its area.
/// Uses exact inclusion-exclusion when two rectangles overlap the same box.
pub(crate) fn filter_erased_boxes(boxes: &mut Vec<BBox>, w: u32, h: u32, plan: &ErasePlan) {
    let rects = plan.rects();
    if rects.is_empty() || boxes.is_empty() || w == 0 || h == 0 {
        return;
    }
    let rf = |r: [u32; 4]| [r[0] as f32, r[1] as f32, r[2] as f32, r[3] as f32];
    let r0 = rf(rects[0]);
    let r1 = (rects.len() == 2).then(|| rf(rects[1]));
    boxes.retain(|b| {
        let bx = b.pixel_xyxy(w, h);
        let area = rect_area(bx);
        if !(area.is_finite() && area > 0.0) {
            return false;
        }
        let b_r0 = intersect_rect(bx, r0);
        let occluded = match r1 {
            None => rect_area(b_r0),
            Some(r1) => {
                let b_r1 = intersect_rect(bx, r1);
                let b_both = intersect_rect(b_r0, r1);
                rect_area(b_r0) + rect_area(b_r1) - rect_area(b_both)
            }
        };
        let remaining = (area - occluded).max(0.0);
        remaining >= MIN_VISIBLE_AREA_RATIO * area
    });
}

/// Paints `plan`'s gray-114 cutout rectangles onto an interleaved `Image`.
pub(crate) fn apply_erasing_image(img: &mut Image, plan: &ErasePlan) {
    for &[x0, y0, x1, y1] in plan.rects() {
        img.fill_rect(x0 as i64, y0 as i64, x1 as i64, y1 as i64, [PAD_VALUE; 3]);
    }
}

/// Paints `plan`'s gray-114 cutout rectangles directly onto a planar destination buffer (`u8` or `f32 / 255.0`),
/// bit-exact with [`apply_erasing_image`].
pub(crate) fn apply_erasing_planar(dst: &mut PlanarDst<'_>, width: u32, plan: &ErasePlan) {
    let w = width as usize;
    for &[x0, y0, x1, y1] in plan.rects() {
        let (lo, hi) = (x0 as usize, x1 as usize);
        for y in y0 as usize..y1 as usize {
            dst.row_slices(y, w).fill_range(lo, hi, [PAD_VALUE; 3]);
        }
    }
}

/// Applies mild random erasing / cutout: paints 1–2 small gray-114 rectangles covering 2–10% of the image area and
/// drops any box whose remaining visible area falls below 20%.
pub fn random_erasing(sample: &mut Sample, rng: &mut Rng) {
    let (w, h) = (sample.image.width, sample.image.height);
    let plan = plan_erasing(w, h, rng);
    apply_erasing_image(&mut sample.image, &plan);
    filter_erased_boxes(&mut sample.boxes, w, h, &plan);
}

#[cfg(test)]
mod tests {
    use super::*;

    fn box_blur_ref(src: &Image) -> Image {
        let (w, h) = (src.width as i64, src.height as i64);
        let mut out = Image::new(src.width, src.height, [0; 3]);
        for y in 0..h {
            for x in 0..w {
                let mut sum = [0u32; 3];
                for dy in -1..=1 {
                    let sy = (y + dy).clamp(0, h - 1) as u32;
                    for dx in -1..=1 {
                        let sx = (x + dx).clamp(0, w - 1) as u32;
                        let p = src.pixel(sx, sy);
                        for c in 0..3 {
                            sum[c] += p[c] as u32;
                        }
                    }
                }
                out.set_pixel(
                    x as u32,
                    y as u32,
                    [((sum[0] + 4) / 9) as u8, ((sum[1] + 4) / 9) as u8, ((sum[2] + 4) / 9) as u8],
                );
            }
        }
        out
    }

    #[test]
    fn box_blur_matches_naive_reference_bit_exact() {
        let mut rng = Rng::new(123);
        for (w, h) in [(0, 0), (1, 1), (1, 5), (5, 1), (2, 2), (3, 3), (17, 19), (64, 48)] {
            let data: Vec<u8> = (0..(w * h * 3) as usize).map(|_| rng.below(256) as u8).collect();
            let orig = Image { width: w, height: h, data };
            let want = box_blur_ref(&orig);
            let mut got = orig.clone();
            box_blur_3x3(&mut got);
            assert_eq!(got, want, "{w}x{h}");
        }
        // Verify exact division identity for all possible 9-pixel sums.
        for sum in 0..=2295u32 {
            assert_eq!(((sum + 4) * DIV9_MUL) >> 16, (sum + 4) / 9, "sum={sum}");
        }
    }

    #[test]
    fn grayscale_formula_and_fixed_points() {
        let mut img = Image { width: 3, height: 1, data: vec![255, 0, 0, 0, 255, 0, 123, 123, 123] };
        to_grayscale(&mut img);
        assert_eq!(img.pixel(0, 0), [((77 * 255 + 128) >> 8) as u8; 3]);
        assert_eq!(img.pixel(1, 0), [((150 * 255 + 128) >> 8) as u8; 3]);
        assert_eq!(img.pixel(2, 0), [123, 123, 123]);
    }

    #[test]
    fn erasing_drops_heavily_occluded_boxes_with_inclusion_exclusion() {
        let plan = ErasePlan { rects: [[0, 0, 90, 100], [50, 0, 100, 100]], len: 2 };
        // Full box [0, 0, 100, 100]: completely covered (0% visible) -> dropped.
        // Right sliver [85, 0, 100, 100]: covered by both rects -> dropped.
        // Box [0, 0, 200, 100]: half covered (50% visible >= 20%) -> kept.
        let mut boxes = vec![
            BBox::from_pixel_xyxy(0, [0.0, 0.0, 100.0, 100.0], 200, 100),
            BBox::from_pixel_xyxy(1, [85.0, 0.0, 100.0, 100.0], 200, 100),
            BBox::from_pixel_xyxy(2, [0.0, 0.0, 200.0, 100.0], 200, 100),
        ];
        filter_erased_boxes(&mut boxes, 200, 100, &plan);
        assert_eq!(boxes.len(), 1);
        assert_eq!(boxes[0].class, 2);

        // Two overlapping rectangles covering 40% each with 20% overlap = 60% occluded -> 40% visible -> kept!
        let overlap_plan = ErasePlan { rects: [[0, 0, 40, 100], [20, 0, 60, 100]], len: 2 };
        let mut b2 = vec![BBox::from_pixel_xyxy(5, [0.0, 0.0, 100.0, 100.0], 100, 100)];
        filter_erased_boxes(&mut b2, 100, 100, &overlap_plan);
        assert_eq!(b2.len(), 1);
    }
}
