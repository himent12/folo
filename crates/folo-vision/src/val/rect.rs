//! Keep the same resized pixels as square validation but remove whole strides of outer padding
//! before a compatible batch is staged. The crop is centered because both sizes are multiples of 32.

use folo_data::{Batch, ImageMeta};

use crate::predict::rect_canvas;

pub(super) fn trim(batch: &mut Batch) {
    let [_, _, side, width] = batch.shape;
    debug_assert_eq!(width, side);
    let canvas = |m: &ImageMeta| {
        let [w, h] = m.orig_size;
        rect_canvas(w, h, side as u32, true).map(|d| d as usize)
    };
    let Some(size) = batch.meta.first().map(canvas) else { return };
    if size == [side, side] || batch.meta.iter().any(|m| canvas(m) != size) {
        return;
    }
    let [w, h] = size;
    let offset = size.map(|d| (side - d) / 2);
    compact(&mut batch.images, side, size, offset);
    compact(&mut batch.images_u8, side, size, offset);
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
        for t in &mut batch.targets {
            t[2 + axis] = (t[2 + axis] * side as f32 - delta) / len;
            t[4 + axis] *= side as f32 / len;
        }
    }
}

fn compact<T: Copy>(values: &mut Vec<T>, side: usize, [w, h]: [usize; 2], [x, y]: [usize; 2]) {
    // Walk forward. A destination never starts after its source, so the next source is still intact.
    let mut dst = 0;
    for start in (0..values.len()).step_by(side * side) {
        if w == side {
            let first = start + y * side;
            values.copy_within(first..first + h * w, dst);
            dst += h * w;
        } else {
            for row in y..y + h {
                let first = start + row * side + x;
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

    fn input(sizes: &[[u32; 2]], rect: bool, bytes: bool) -> Batch {
        let mut batch = Batch {
            images: Vec::new(),
            images_u8: Vec::new(),
            shape: [sizes.len(), 3, 96, 96],
            targets: Vec::new(),
            meta: Vec::new(),
        };
        let opts = LetterboxOptions { stride: rect.then_some(32), ..Default::default() };
        for (index, &[w, h]) in sizes.iter().enumerate() {
            let mut image = Image::new(w, h, [0; 3]);
            for (i, v) in image.data.iter_mut().enumerate() {
                *v = ((i + index * 91) % 251) as u8;
            }
            let lb = Letterbox::compute(w, h, 96, 96, &opts);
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
        for sizes in [[[96, 31], [97, 28]], [[31, 96], [28, 97]], [[91, 57], [88, 47]]] {
            for bytes in [true, false] {
                let mut got = input(&sizes, false, bytes);
                let want = input(&sizes, true, bytes);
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
            let original = input(&sizes, false, true);
            let mut batch = original.clone();
            trim(&mut batch);
            assert_eq!(batch, original);
        }
    }
}
