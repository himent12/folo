//! Box-level Copy-Paste augmentation.
//!
//! Draws ground-truth object crops from a donor image, scales them lightly, and pastes up to half of them into the
//! destination canvas while guarding existing boxes against heavy occlusion (IoA > [`MAX_IOA`]).

use super::BoxFilter;
use crate::bbox::BBox;
use crate::buffers::scratch_u32;
use crate::image::{Image, Sample};
use crate::rng::Rng;
use crate::simd::bilinear::{hinterp_taps_to_rgb, vblend_rgb_to_rgba32, vshift_rgb_to_rgba32};
use crate::vfm::PasteOp;

/// Maximum allowed Intersection-over-existing-Area (IoA) between a pasted box and any existing target box.
/// Candidates exceeding this threshold are skipped so existing objects are not obliterated.
pub const MAX_IOA: f32 = 0.5;

const SCALE_MIN: f32 = 0.75;
const SCALE_MAX: f32 = 1.25;
const BILINEAR_BITS: u32 = 11;
const BILINEAR_ONE: u32 = 1 << BILINEAR_BITS;

#[inline]
fn box_valid(b: &BBox) -> bool {
    [b.cx, b.cy, b.w, b.h].iter().all(|v| v.is_finite()) && b.w > 0.0 && b.h > 0.0
}

/// Intersection area of `pasted` and `existing` divided by the area of `existing` (class is ignored).
/// Returns `0.0` when either box has non-finite or non-positive dimensions.
pub fn box_ioa(pasted: &BBox, existing: &BBox) -> f32 {
    if !box_valid(pasted) || !box_valid(existing) {
        return 0.0;
    }
    let ([a1, b1, a2, b2], [c1, d1, c2, d2]) = (pasted.xyxy(), existing.xyxy());
    let area = existing.area();
    if area > 0.0 {
        ((a2.min(c2) - a1.max(c1)).max(0.0) * (b2.min(d2) - b1.max(d1)).max(0.0)) / area
    } else {
        0.0
    }
}

/// Extracts a valid clamped pixel crop `[x0, y0, x1, y1]` for `b` inside a `w x h` image, or `None` if empty.
#[inline]
fn donor_crop_rect(b: &BBox, w: u32, h: u32) -> Option<[u32; 4]> {
    if !box_valid(b) {
        return None;
    }
    let [x1f, y1f, x2f, y2f] = b.pixel_xyxy(w, h);
    let (wi, hi) = (w as i64, h as i64);
    let [x0, y0, x1, y1] = [
        (x1f.floor() as i64).clamp(0, wi) as u32,
        (y1f.floor() as i64).clamp(0, hi) as u32,
        (x2f.ceil() as i64).clamp(0, wi) as u32,
        (y2f.ceil() as i64).clamp(0, hi) as u32,
    ];
    (x1 > x0 && y1 > y0).then_some([x0, y0, x1, y1])
}

#[inline]
fn bilinear_axis(d: usize, src: u32, dst: u32) -> (u32, u32, u32) {
    let f = (((d as f64 + 0.5) * src as f64 / dst as f64) - 0.5).clamp(0.0, (src - 1) as f64);
    let i0 = f.floor() as u32;
    (i0, (i0 + 1).min(src - 1), ((f - i0 as f64) * BILINEAR_ONE as f64).round() as u32)
}

/// Blits crop `[sx0..sx1, sy0..sy1]` from `src` into `dst` at `[dx0..dx0+tw, dy0..dy0+th]`.
/// Uses direct row copies when unscaled and fixed-point 11-bit bilinear sampling when scaled (no per-pixel allocs).
fn blit_crop(
    src: &Image,
    [sx0, sy0, sx1, sy1]: [u32; 4],
    dst: &mut Image,
    dx0: u32,
    dy0: u32,
    tw: u32,
    th: u32,
) {
    let (cw, ch) = (sx1 - sx0, sy1 - sy0);
    let (src_stride, dst_stride) = (src.stride(), dst.stride());
    if tw == cw && th == ch {
        let row_bytes = tw as usize * 3;
        let sx_b = sx0 as usize * 3;
        let dx_b = dx0 as usize * 3;
        for y in 0..th as usize {
            let s_off = (sy0 as usize + y) * src_stride + sx_b;
            let d_off = (dy0 as usize + y) * dst_stride + dx_b;
            dst.data[d_off..d_off + row_bytes].copy_from_slice(&src.data[s_off..s_off + row_bytes]);
        }
        return;
    }

    let (twu, thu, cwu) = (tw as usize, th as usize, cw as usize);
    let mut x_taps = scratch_u32(twu * 2);
    let (x0, wx) = x_taps.split_at_mut(twu);
    for dx in 0..twu {
        let (ix0, _, w) = bilinear_axis(dx, cw, tw);
        x0[dx] = ix0;
        wx[dx] = w;
    }

    let mut v = scratch_u32((cwu + 1) * 4);
    let mut cached: Option<(u32, u32, u32)> = None;
    let (sx_b, dx_b, crop_bytes, row_bytes) = (sx0 as usize * 3, dx0 as usize * 3, cwu * 3, twu * 3);
    for dy in 0..thu {
        let (iy0, iy1, wy) = bilinear_axis(dy, ch, th);
        let key = (iy0, iy1, wy);
        if cached != Some(key) {
            let top_off = (sy0 + iy0) as usize * src_stride + sx_b;
            let top = &src.data[top_off..top_off + crop_bytes];
            if iy0 == iy1 || wy == 0 {
                vshift_rgb_to_rgba32(top, &mut v[..cwu * 4]);
            } else {
                let bot_off = (sy0 + iy1) as usize * src_stride + sx_b;
                let bot = &src.data[bot_off..bot_off + crop_bytes];
                vblend_rgb_to_rgba32(top, bot, wy, &mut v[..cwu * 4]);
            }
            let last = (cwu - 1) * 4;
            v.copy_within(last..last + 4, cwu * 4);
            cached = Some(key);
        }
        let d_off = (dy0 as usize + dy) * dst_stride + dx_b;
        // SAFETY: every `x0[dx] < cw` and `v` has `(cw + 1) * 4` elements with duplicated trailing column.
        unsafe { hinterp_taps_to_rgb(&v, x0, wx, &mut dst.data[d_off..d_off + row_bytes]) };
    }
}

/// Pastes up to half of `donor`'s valid ground-truth box crops into `dst` (at least one candidate when `donor` has
/// any valid box), applying mild random scaling, enforcing `filter`, and skipping any candidate whose [`box_ioa`]
/// with an existing box in `dst` exceeds [`MAX_IOA`] (`0.5`).
pub fn copy_paste(dst: &mut Sample, donor: &Sample, filter: &BoxFilter, rng: &mut Rng) {
    copy_paste_recording(dst, donor, filter, 0.0, rng, None);
}

/// [`copy_paste`], restricting donor candidates to boxes whose soft confidence weight is at least `min_weight`
/// (in `[0, 1]`). Boxes from unweighted donors (`donor.weights.is_none()`) have implicit weight `1.0` and always
/// qualify; `min_weight == 0.0` is bit-identical to [`copy_paste`].
pub fn copy_paste_with_min_weight(
    dst: &mut Sample,
    donor: &Sample,
    filter: &BoxFilter,
    min_weight: f32,
    rng: &mut Rng,
) {
    copy_paste_recording(dst, donor, filter, min_weight, rng, None);
}

/// [`copy_paste_with_min_weight`], optionally recording each accepted paste rectangle for VFM feature alignment.
pub(crate) fn copy_paste_recording(
    dst: &mut Sample,
    donor: &Sample,
    filter: &BoxFilter,
    min_weight: f32,
    rng: &mut Rng,
    mut ops: Option<&mut Vec<PasteOp>>,
) {
    assert!((0.0..=1.0).contains(&min_weight), "copy_paste min_weight must be in [0, 1], got {min_weight}");
    if let Some(dw) = &dst.weights {
        assert_eq!(dw.len(), dst.boxes.len(), "copy_paste dst weights length must match boxes length");
    }
    if let Some(sw) = &donor.weights {
        assert_eq!(sw.len(), donor.boxes.len(), "copy_paste donor weights length must match boxes length");
    }
    let (dw, dh) = (dst.image.width, dst.image.height);
    let (sw, sh) = (donor.image.width, donor.image.height);
    if dw == 0 || dh == 0 || sw == 0 || sh == 0 || donor.boxes.is_empty() {
        return;
    }
    crate::simd::assert_image_data(&dst.image);
    crate::simd::assert_image_data(&donor.image);

    let mut stack_buf = [0usize; 64];
    let mut heap_buf = Vec::new();
    let valid_iter = donor.boxes.iter().enumerate().filter_map(|(i, b)| {
        let weight_ok = min_weight <= 0.0 || donor.weights.as_ref().is_none_or(|ws| ws[i] >= min_weight);
        (weight_ok && donor_crop_rect(b, sw, sh).is_some()).then_some(i)
    });
    let valid: &mut [usize] = if donor.boxes.len() <= stack_buf.len() {
        let mut n = 0;
        for i in valid_iter {
            stack_buf[n] = i;
            n += 1;
        }
        &mut stack_buf[..n]
    } else {
        heap_buf.reserve(donor.boxes.len());
        heap_buf.extend(valid_iter);
        &mut heap_buf
    };
    if valid.is_empty() {
        return;
    }

    rng.shuffle(valid);
    let take_n = valid.len().div_ceil(2);
    for &idx in &valid[..take_n] {
        let b = &donor.boxes[idx];
        let Some(crop) = donor_crop_rect(b, sw, sh) else { continue };
        let (cw, ch) = (crop[2] - crop[0], crop[3] - crop[1]);

        let s_draw = rng.uniform(SCALE_MIN, SCALE_MAX);
        let max_scale = (dw as f32 / cw as f32).min(dh as f32 / ch as f32);
        let scale = (s_draw * max_scale.min(1.0)).min(max_scale);
        let tw = ((cw as f32 * scale).round() as u32).clamp(1, dw);
        let th = ((ch as f32 * scale).round() as u32).clamp(1, dh);
        let (tw_f, th_f) = (tw as f32, th as f32);
        if !filter.keep(tw_f, th_f, tw_f * th_f) {
            continue;
        }

        let dx0 = if dw == tw { 0 } else { rng.below((dw - tw) as usize + 1) as u32 };
        let dy0 = if dh == th { 0 } else { rng.below((dh - th) as usize + 1) as u32 };
        let cand = BBox::from_pixel_xyxy(
            b.class,
            [dx0 as f32, dy0 as f32, (dx0 + tw) as f32, (dy0 + th) as f32],
            dw,
            dh,
        );
        if dst.boxes.iter().any(|eb| box_ioa(&cand, eb) > MAX_IOA) {
            continue;
        }

        blit_crop(&donor.image, crop, &mut dst.image, dx0, dy0, tw, th);
        if let Some(out) = ops.as_deref_mut() {
            out.push(PasteOp { src: crop, dst: [dx0, dy0, dx0 + tw, dy0 + th] });
        }
        let donor_w = donor.weights.as_ref().map(|ws| ws[idx]);
        if donor_w.is_some() && dst.weights.is_none() {
            dst.weights = Some(vec![1.0; dst.boxes.len()]);
        }
        if let Some(dst_w) = dst.weights.as_mut() {
            dst_w.push(donor_w.unwrap_or(1.0));
        }
        dst.boxes.push(cand);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ioa_guards_existing_boxes() {
        let existing = BBox::from_pixel_xyxy(0, [20.0, 20.0, 60.0, 60.0], 100, 100);
        let full_cover = BBox::from_pixel_xyxy(1, [10.0, 10.0, 70.0, 70.0], 100, 100);
        let half_cover = BBox::from_pixel_xyxy(1, [20.0, 20.0, 40.0, 60.0], 100, 100);
        let minor_cover = BBox::from_pixel_xyxy(1, [20.0, 20.0, 30.0, 60.0], 100, 100);
        assert!((box_ioa(&full_cover, &existing) - 1.0).abs() < 1e-6);
        assert!((box_ioa(&half_cover, &existing) - 0.5).abs() < 1e-6);
        assert!((box_ioa(&minor_cover, &existing) - 0.25).abs() < 1e-6);
        assert_eq!(box_ioa(&BBox::new(0, f32::NAN, 0.5, 0.2, 0.2), &existing), 0.0);
    }

    #[test]
    fn skips_obliterating_paste_and_clips_inside_canvas() {
        let mut dst = Sample {
            image: Image::new(64, 64, [10, 10, 10]),
            boxes: vec![BBox::from_pixel_xyxy(0, [0.0, 0.0, 64.0, 64.0], 64, 64)],
            weights: None,
        };
        // Donor has a huge box covering 100% of the canvas -> every placement has IoA > 0.5 and must be skipped.
        let donor = Sample {
            image: Image::new(64, 64, [240, 20, 20]),
            boxes: vec![BBox::from_pixel_xyxy(1, [0.0, 0.0, 64.0, 64.0], 64, 64)],
            weights: None,
        };
        let mut rng = Rng::new(7);
        copy_paste(&mut dst, &donor, &BoxFilter::default(), &mut rng);
        assert_eq!(dst.boxes.len(), 1);
        assert_eq!(dst.image.pixel(32, 32), [10, 10, 10]);

        // Small donor box onto an empty canvas pastes cleanly inside bounds with exact pixels.
        let mut empty_dst = Sample { image: Image::new(100, 100, [5, 5, 5]), boxes: vec![], weights: None };
        let mut small_donor = Sample { image: Image::new(100, 100, [0, 0, 0]), boxes: vec![], weights: None };
        small_donor.image.fill_rect(10, 10, 30, 30, [200, 50, 10]);
        small_donor.boxes.push(BBox::from_pixel_xyxy(3, [10.0, 10.0, 30.0, 30.0], 100, 100));
        copy_paste(&mut empty_dst, &small_donor, &BoxFilter::default(), &mut Rng::new(19));
        assert_eq!(empty_dst.boxes.len(), 1);
        let pb = empty_dst.boxes[0];
        let [x1, y1, x2, y2] = pb.pixel_xyxy(100, 100);
        assert!(x1 >= 0.0 && y1 >= 0.0 && x2 <= 100.0 && y2 <= 100.0 && pb.class == 3);
        let (cx, cy) = (((x1 + x2) * 0.5) as u32, ((y1 + y2) * 0.5) as u32);
        assert_eq!(empty_dst.image.pixel(cx, cy), [200, 50, 10]);
    }

    #[test]
    fn min_weight_filters_low_confidence_donor_boxes() {
        let mut donor = Sample { image: Image::new(100, 100, [0, 0, 0]), boxes: vec![], weights: None };
        let specs = [
            (0u32, [5.0, 5.0, 25.0, 25.0], [200u8, 10, 10], 0.15f32),
            (1, [30.0, 5.0, 50.0, 25.0], [10, 200, 10], 0.29),
            (2, [55.0, 5.0, 75.0, 25.0], [10, 10, 200], 0.70),
            (3, [75.0, 55.0, 95.0, 75.0], [200, 200, 10], 0.95),
        ];
        let mut weights = Vec::new();
        for (cls, [x1, y1, x2, y2], rgb, w) in specs {
            donor.image.fill_rect(x1 as i64, y1 as i64, x2 as i64, y2 as i64, rgb);
            donor.boxes.push(BBox::from_pixel_xyxy(cls, [x1, y1, x2, y2], 100, 100));
            weights.push(w);
        }
        donor.weights = Some(weights);

        // Threshold 0.70 allows only classes 2 (0.70) and 3 (0.95) across many seeds.
        let mut seen = [false; 4];
        for seed in 0..32u64 {
            let mut dst = Sample { image: Image::new(100, 100, [5, 5, 5]), boxes: vec![], weights: None };
            copy_paste_with_min_weight(&mut dst, &donor, &BoxFilter::default(), 0.70, &mut Rng::new(seed));
            assert_eq!(dst.boxes.len(), 1, "seed {seed} should paste div_ceil(2, 2) = 1 high-conf box");
            let class = dst.boxes[0].class as usize;
            assert!(matches!(class, 2 | 3), "seed {seed} pasted low-confidence class {class}");
            assert_eq!(dst.weights.as_deref(), Some(&[specs[class].3][..]), "seed {seed}");
            seen[class] = true;
        }
        assert_eq!(seen, [false, false, true, true]);

        // Threshold 1.0 excludes all < 1.0 pseudo boxes -> no-op with zero PasteOps and untouched dst.
        let mut untouched = Sample { image: Image::new(100, 100, [5, 5, 5]), boxes: vec![], weights: None };
        let mut ops = Vec::new();
        copy_paste_recording(
            &mut untouched,
            &donor,
            &BoxFilter::default(),
            1.0,
            &mut Rng::new(11),
            Some(&mut ops),
        );
        assert!(untouched.boxes.is_empty() && untouched.weights.is_none() && ops.is_empty());
        assert!(untouched.image.data.iter().all(|&b| b == 5));

        // Unweighted donor (`weights: None`) has implicit weight 1.0 -> still pastes when min_weight == 1.0.
        let unweighted_donor = Sample { weights: None, ..donor.clone() };
        let mut from_real = Sample { image: Image::new(100, 100, [5, 5, 5]), boxes: vec![], weights: None };
        copy_paste_with_min_weight(
            &mut from_real,
            &unweighted_donor,
            &BoxFilter::default(),
            1.0,
            &mut Rng::new(11),
        );
        assert!(!from_real.boxes.is_empty());
        assert!(from_real.weights.is_none());

        // min_weight == 0.0 is bit-identical to copy_paste.
        let (mut a, mut b) = (
            Sample { image: Image::new(100, 100, [7, 7, 7]), boxes: vec![], weights: None },
            Sample { image: Image::new(100, 100, [7, 7, 7]), boxes: vec![], weights: None },
        );
        let (mut ra, mut rb) = (Rng::new(99), Rng::new(99));
        copy_paste(&mut a, &donor, &BoxFilter::default(), &mut ra);
        copy_paste_with_min_weight(&mut b, &donor, &BoxFilter::default(), 0.0, &mut rb);
        assert_eq!((a, ra.next_u64()), (b, rb.next_u64()));
    }
}
