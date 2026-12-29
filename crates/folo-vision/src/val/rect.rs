//! Keep the same resized pixels as the chosen canvas but remove whole strides of outer padding
//! before a compatible batch is staged. The crop is centered because both sizes are multiples of 32.

use folo_data::{Batch, ImageMeta, Letterbox, LetterboxOptions};

pub(super) fn trim(batch: &mut Batch) {
    let [_, _, height, width] = batch.shape;
    let source = [width, height];
    let opts = LetterboxOptions { stride: Some(32), ..Default::default() };
    let canvas = |m: &ImageMeta| {
        let [w, h] = m.orig_size;
        Letterbox::compute(w, h, width as u32, height as u32, &opts).out.map(|d| d as usize)
    };
    let Some(size) = batch.meta.first().map(canvas) else { return };
    if size == source || batch.meta.iter().any(|m| canvas(m) != size) {
        return;
    }
    let [w, h] = size;
    let offset = [(width - w) / 2, (height - h) / 2];
    compact(&mut batch.images, source, size, offset);
    compact(&mut batch.images_u8, source, size, offset);
    batch.shape = [batch.len(), 3, h, w];
    for axis in 0..2 {
        let delta = offset[axis] as f32;
        if delta == 0.0 {
            continue;
        }
        for m in &mut batch.meta {
            m.pad[axis] -= delta;
        }
        let len = size[axis] as f32;
        let side = source[axis] as f32;
        for t in &mut batch.targets {
            t[2 + axis] = (t[2 + axis] * side - delta) / len;
            t[4 + axis] *= side / len;
        }
    }
}

fn compact<T: Copy>(
    values: &mut Vec<T>,
    [width, height]: [usize; 2],
    [w, h]: [usize; 2],
    [x, y]: [usize; 2],
) {
    // Walk forward. A destination never starts after its source, so the next source is still intact.
    let mut dst = 0;
    for start in (0..values.len()).step_by(width * height) {
        if w == width {
            let first = start + y * width;
            values.copy_within(first..first + h * w, dst);
            dst += h * w;
        } else {
            for row in y..y + h {
                let first = start + row * width + x;
                values.copy_within(first..first + w, dst);
                dst += w;
            }
        }
    }
    values.truncate(dst);
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::val::{batch_truths, unmap_box};
    use folo_data::{Image, Letterbox, LetterboxOptions};

    fn input(sizes: &[[u32; 2]], [tw, th]: [u32; 2], rect: bool, bytes: bool) -> Batch {
        let mut batch = Batch {
            images: Vec::new(),
            images_u8: Vec::new(),
            shape: [sizes.len(), 3, 96, 96],
            targets: Vec::new(),
            target_weights: None,
            meta: Vec::new(),
            vfm_target: None,
            vfm_mask: None,
            vfm_shape: None,
            vfm_p4_target: None,
            vfm_p4_mask: None,
            vfm_p4_shape: None,
            vfm_p3_target: None,
            vfm_p3_mask: None,
            vfm_p3_shape: None,
        };
        let opts = LetterboxOptions { stride: rect.then_some(32), ..Default::default() };
        for (index, &[w, h]) in sizes.iter().enumerate() {
            let mut image = Image::new(w, h, [0; 3]);
            for (i, v) in image.data.iter_mut().enumerate() {
                *v = ((i + index * 91) % 251) as u8;
            }
            let lb = Letterbox::compute(w, h, tw, th, &opts);
            let [width, height] = lb.out;
            batch.shape[2..].copy_from_slice(&[height as usize, width as usize]);
            batch.meta.push(ImageMeta { index, orig_size: [w, h], ratio: lb.ratio, pad: lb.pad });
            let canvas = lb.apply(&image, 114);
            for c in 0..3 {
                let plane = canvas.data.iter().skip(c).step_by(3).copied();
                if bytes {
                    batch.images_u8.extend(plane);
                } else {
                    batch.images.extend(plane.map(|b| f32::from(b) / 255.0));
                }
            }
            let [l, t, r, b] = lb.map_xyxy([1., 2., w as f32 - 1., h as f32 - 1.]);
            let (x, y) = (width as f32, height as f32);
            let (cx, cy) = ((l + r) / (2. * x), (t + b) / (2. * y));
            batch.targets.push([index as f32, 0., cx, cy, (r - l) / x, (b - t) / y]);
        }
        batch
    }

    #[test]
    fn crops_match_letterboxing_directly_for_both_layouts_and_preserve_truths() {
        for (target, sizes) in [
            ([96, 96], [[96, 31], [97, 28]]),
            ([96, 96], [[31, 96], [28, 97]]),
            ([96, 96], [[91, 57], [88, 47]]),
            ([128, 64], [[129, 31], [131, 30]]),
            ([64, 128], [[31, 129], [30, 131]]),
        ] {
            for bytes in [true, false] {
                let mut got = input(&sizes, target, false, bytes);
                let want = input(&sizes, target, true, bytes);
                trim(&mut got);
                assert_eq!(got.shape, want.shape);
                assert_eq!(got.images, want.images);
                assert_eq!(got.images_u8, want.images_u8);
                assert_eq!(got.meta, want.meta);
                let truths = batch_truths(&got);
                for (i, item) in truths.iter().enumerate() {
                    let bbox = unmap_box(&got.meta[i], &item[0].bbox);
                    let [w, h] = sizes[i].map(|v| v as f32);
                    for (v, expected) in bbox.to_array().into_iter().zip([1., 2., w - 1., h - 1.]) {
                        assert!((v - expected).abs() < 1e-5);
                    }
                }
            }
        }
    }

    #[test]
    fn incompatible_rectangles_and_full_squares_stay_unchanged() {
        for sizes in [[[96, 31], [31, 96]], [[96, 32], [96, 33]], [[96, 96], [96, 95]]] {
            let original = input(&sizes, [96, 96], false, true);
            let mut batch = original.clone();
            trim(&mut batch);
            assert_eq!(batch, original);
        }
    }
}
