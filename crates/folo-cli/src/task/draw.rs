//! Masks and skeletons on the images of `folo predict --save`.

use folo_data::Image;
use folo_data::dataset::seg::BitMask;

use crate::draw::class_color;

/// Share of a mask's colour in the pixels inside it, in 256ths.
const MASK_ALPHA: u32 = 115;

/// Tints the pixels of `mask`, which has the size of the image, and draws its outline in the full colour.
pub(super) fn mask(img: &mut Image, mask: &BitMask, color: [u8; 3]) {
    let Some([left, top, right, bottom]) = mask.bounds() else { return };
    let (w, h) = ((img.width as usize).min(mask.width()), (img.height as usize).min(mask.height()));
    let (right, bottom, stride) = (right.min(w), bottom.min(h), img.width as usize * 3);
    for y in top..bottom {
        for x in left..right {
            if !mask.get(x, y) {
                continue;
            }
            let inside = x > 0
                && y > 0
                && x + 1 < w
                && y + 1 < h
                && mask.get(x - 1, y)
                && mask.get(x + 1, y)
                && mask.get(x, y - 1)
                && mask.get(x, y + 1);
            let pixel = &mut img.data[y * stride + x * 3..][..3];
            for (p, c) in pixel.iter_mut().zip(color) {
                let mixed = (u32::from(*p) * (256 - MASK_ALPHA) + u32::from(c) * MASK_ALPHA) >> 8;
                *p = if inside { mixed as u8 } else { c };
            }
        }
    }
}

/// Draws the limbs whose two ends are there, then the points. Each limb and point has its own colour.
pub(super) fn skeleton(img: &mut Image, points: &[Option<[f32; 2]>], limbs: &[[usize; 2]]) {
    let thick = (i64::from(img.width.min(img.height)) / 320).clamp(1, 6) + 1;
    let end = |k: usize| points.get(k).copied().flatten();
    for (i, &[a, b]) in limbs.iter().enumerate() {
        if let (Some(a), Some(b)) = (end(a), end(b)) {
            line(img, a, b, thick, class_color(i as u32));
        }
    }
    for (i, p) in points.iter().enumerate() {
        if let Some(p) = p {
            dot(img, *p, thick + 1, class_color(i as u32));
        }
    }
}

fn line(img: &mut Image, from: [f32; 2], to: [f32; 2], thick: i64, color: [u8; 3]) {
    let [dx, dy] = [to[0] - from[0], to[1] - from[1]];
    let steps = dx.abs().max(dy.abs()).ceil().max(1.0);
    for i in 0..=steps as u32 {
        let t = i as f32 / steps;
        let [x, y] = [from[0] + t * dx, from[1] + t * dy].map(|v| v.round() as i64 - thick / 2);
        img.fill_rect(x, y, x + thick, y + thick, color);
    }
}

fn dot(img: &mut Image, [x, y]: [f32; 2], radius: i64, color: [u8; 3]) {
    let (x, y) = (x.round() as i64, y.round() as i64);
    for dy in -radius..=radius {
        let half = ((radius * radius - dy * dy) as f32).sqrt().round() as i64;
        img.fill_rect(x - half, y + dy, x + half + 1, y + dy + 1, color);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn pixel(img: &Image, x: usize, y: usize) -> [u8; 3] {
        img.data[(y * img.width as usize + x) * 3..][..3].try_into().unwrap()
    }

    #[test]
    fn a_mask_tints_its_inside_and_outlines_its_edge() {
        let mut img = Image::new(8, 6, [100, 100, 100]);
        let mut m = BitMask::new(8, 6);
        (1..5).for_each(|y| m.fill_span(y, 2, 7));
        mask(&mut img, &m, [255, 0, 0]);
        assert_eq!(pixel(&img, 2, 1), [255, 0, 0], "the outline");
        let [r, g, b] = pixel(&img, 4, 3);
        assert!((160..180).contains(&r) && g == b && (50..60).contains(&g), "the tint {r} {g} {b}");
        assert_eq!(pixel(&img, 0, 0), [100; 3], "outside");
        // At the border of the image there is no pixel to look at beyond it.
        (0..6).for_each(|y| m.fill_span(y, 0, 8));
        mask(&mut img, &m, [0, 0, 255]);
        assert_eq!(pixel(&img, 7, 5), [0, 0, 255]);
    }

    #[test]
    fn a_skeleton_skips_limbs_with_a_missing_end() {
        let mut img = Image::new(40, 40, [0; 3]);
        let points = [Some([5.0, 5.0]), Some([35.0, 5.0]), None, Some([20.0, 45.0])];
        skeleton(&mut img, &points, &[[0, 1], [1, 2], [0, 9]]);
        assert_eq!(pixel(&img, 20, 5), class_color(0), "the first limb");
        assert_eq!(pixel(&img, 5, 5), class_color(0), "the first point");
        assert_eq!(pixel(&img, 35, 5), class_color(1), "the second point is drawn over the limb");
        assert_eq!(pixel(&img, 20, 25), [0; 3]);
    }
}
