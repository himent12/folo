//! Masks, skeletons, rotated boxes, maps of classes and lists of them on the images of `folo predict --save`.

use folo_data::Image;
use folo_data::dataset::seg::BitMask;
use folo_data::dataset::semseg::ClassMask;
use folo_vision::plots::{Align, Canvas, Font, Rect, TextStyle};

use crate::draw::{COLORS, class_color};

/// The font of labels, which are enlarged for large images.
const FONT: Font = Font::Small;
/// Pixels around a label's text.
const PAD: i32 = 2;
/// The background of a ranking.
const PANEL: [u8; 3] = [24; 3];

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
    let thick = thickness(img);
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

fn thickness(img: &Image) -> i64 {
    (i64::from(img.width.min(img.height)) / 320).clamp(1, 6) + 1
}

/// Outlines a rotated box and puts `label` at its highest corner.
pub(super) fn rotated_box(img: &mut Image, corners: &[[f32; 2]; 4], label: &str, color: [u8; 3]) {
    let thick = thickness(img);
    for (i, &from) in corners.iter().enumerate() {
        line(img, from, corners[(i + 1) % 4], thick, color);
    }
    let scale = enlarged(img);
    let room = img.width as i32 / scale - 2 * PAD;
    let label = FONT.fit(label, false, room);
    let mut tag = Canvas::new(
        (FONT.width(&label, false) + 2 * PAD).max(1) as u32,
        (FONT.line_height() + 2 * PAD) as u32,
        color,
    );
    // Black or white, whichever is easier to read on the colour.
    let light = u32::from(color[0]) * 299 + u32::from(color[1]) * 587 + u32::from(color[2]) * 114 > 140_000;
    tag.text(PAD, PAD, &label, TextStyle::new(FONT, if light { [0; 3] } else { [255; 3] }));
    let tag = tag.into_image();
    let [x, y] = corners.iter().fold([f32::MAX; 2], |top, &c| if c[1] < top[1] { c } else { top });
    let (w, h) = (i64::from(tag.width) * i64::from(scale), i64::from(tag.height) * i64::from(scale));
    // Above the corner, or as near to it as the image allows.
    let inside = |at: i64, size: i64, side: u32| at.min(i64::from(side) - size).max(0);
    let at = [inside(x as i64, w, img.width), inside(y as i64 - h, h, img.height)];
    stamp(img, at, &tag, scale);
}

/// The colour of a class in a map: that of its boxes, but no two of the 256 classes that a map can hold share one.
pub(super) fn map_color(class: u32) -> [u8; 3] {
    let Some(step) = class.checked_sub(COLORS) else { return class_color(class) };
    // Steps of the golden ratio keep the hues of following classes apart. They start where the first classes are far away.
    let hue = (0.66 + f64::from(step) * 0.618_034) % 1.0 * 6.0;
    let (saturation, value) = [(0.8, 0.95), (0.9, 0.6), (0.45, 1.0)][step as usize % 3];
    [5.0, 3.0, 1.0].map(|shift| {
        let k: f64 = (shift + hue) % 6.0;
        (255.0 * value * (1.0 - saturation * k.min(4.0 - k).clamp(0.0, 1.0))).round() as u8
    })
}

/// Tints every pixel in the colour of its class. `map` has the size of the image.
pub(super) fn classes(img: &mut Image, map: &ClassMask) {
    let colors: Vec<_> = (0..256).map(map_color).collect();
    for (pixel, &class) in img.data.as_chunks_mut::<3>().0.iter_mut().zip(map.data()) {
        for (p, c) in pixel.iter_mut().zip(colors[usize::from(class)]) {
            *p = p.midpoint(c);
        }
    }
}

/// A class in the list of an image.
pub(super) struct Row {
    pub(super) name: String,
    /// What stands at the end of the line.
    pub(super) value: String,
    /// How much of the line has the colour, from 0 to 1.
    pub(super) bar: f32,
    pub(super) color: [u8; 3],
}

/// Lists classes in the top left corner, each with its bar. Rows without room are left out, but not the first.
pub(super) fn list(img: &mut Image, rows: &[Row]) {
    let scale = enlarged(img);
    let (width, height) = (img.width as i32 / scale, img.height as i32 / scale);
    let line = FONT.line_height() + 2 * PAD;
    let rows = &rows[..rows.len().min((height / line).max(1) as usize)];
    // Name, gap and value.
    let wanted =
        rows.iter().map(|r| FONT.width(&r.name, false) + 6 * PAD + FONT.width(&r.value, false)).max();
    let Some(w) = wanted.map(|w| w.min(width).max(1)) else { return };
    let mut panel = Canvas::new(w as u32, line as u32 * rows.len() as u32, PANEL);
    for (row, top) in rows.iter().zip((0..).step_by(line as usize)) {
        let bar = (w as f32 * row.bar.clamp(0.0, 1.0)).round() as i32;
        // Half as bright, so that white text is easy to read on every colour.
        panel.fill_rect(Rect::new(0, top, bar, top + line), row.color.map(|v| v / 2));
        let style = TextStyle::new(FONT, [255; 3]);
        let room = w - 4 * PAD - FONT.width(&row.value, false);
        panel.text(PAD, top + PAD, &FONT.fit(&row.name, false, room), style);
        panel.text(w - PAD, top + PAD, &row.value, style.align(Align::End));
    }
    stamp(img, [0, 0], &panel.into_image(), scale);
}

/// `name` if the font can show it, and otherwise the number of the class: names in another script would all look alike.
pub(super) fn printable(name: &str, class: u32) -> String {
    let shown = |c: char| matches!(c, ' '..='~' | '\u{c0}'..='\u{ff}');
    if !name.trim().is_empty() && name.chars().all(shown) { name.into() } else { format!("class {class}") }
}

/// How many times larger than its font a label is on `img`.
fn enlarged(img: &Image) -> i32 {
    (img.width.min(img.height) / 400).clamp(1, 8) as i32
}

/// Copies `src`, enlarged `scale` times, to `img` with its top left corner at `x, y`.
fn stamp(img: &mut Image, [x, y]: [i64; 2], src: &Image, scale: i32) {
    let scale = i64::from(scale);
    for (row, y) in src.data.chunks_exact(src.width as usize * 3).zip((y..).step_by(scale as usize)) {
        for (p, x) in row.as_chunks::<3>().0.iter().zip((x..).step_by(scale as usize)) {
            img.fill_rect(x, y, x + scale, y + scale, *p);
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
    fn a_rotated_box_has_its_sides_and_a_label() {
        let mut img = Image::new(100, 100, [0; 3]);
        let color = [200, 40, 40];
        rotated_box(&mut img, &[[50.0, 20.0], [80.0, 50.0], [50.0, 80.0], [20.0, 50.0]], "car 0.90", color);
        for [x, y] in [[65, 35], [65, 65], [35, 65], [35, 35]] {
            assert_eq!(pixel(&img, x, y), color, "{x} {y}");
        }
        assert_eq!(pixel(&img, 50, 50), [0; 3], "the inside");
        assert_eq!(pixel(&img, 50, 18), color, "the label's background");
        let tag: Vec<_> = (7..20).flat_map(|y| (50..100).map(move |x| [x, y])).collect();
        assert!(tag.iter().any(|&[x, y]| pixel(&img, x, y) == [255; 3]), "its text");

        // Outside the image, on one of the smallest images, and with a label that has no room.
        let far = [[-900.0, -9.0], [900.0, -8.0], [900.0, 40.0], [-900.0, 39.0]];
        rotated_box(&mut img, &far, "far", color);
        for side in [1, 8] {
            let mut img = Image::new(side, side, [0; 3]);
            rotated_box(&mut img, &far, "a long name 0.90", color);
            list(&mut img, &[row("long name", f32::NAN, color)]);
        }
    }

    fn row(name: &str, bar: f32, color: [u8; 3]) -> Row {
        Row { name: name.into(), value: format!("{bar:.2}"), bar, color }
    }

    #[test]
    fn a_list_has_a_bar_as_long_as_each_score() {
        let mut img = Image::new(60, 30, [9; 3]);
        let row = |bar: f32, color| row("a class with a long name", bar, color);
        list(&mut img, &[row(0.9, [200, 0, 0]), row(0.1, [0, 200, 0]), row(0.0, [0, 0, 200])]);
        assert_eq!(
            [pixel(&img, 0, 0), pixel(&img, 50, 0), pixel(&img, 59, 0)],
            [[100, 0, 0], [100, 0, 0], PANEL]
        );
        assert_eq!([pixel(&img, 0, 13), pixel(&img, 10, 13)], [[0, 100, 0], PANEL]);
        assert_eq!(pixel(&img, 0, 27), [9; 3], "the third row has no room");
        list(&mut img, &[]);

        // Text and bars grow with the image.
        let mut img = Image::new(800, 1000, [9; 3]);
        list(&mut img, &[self::row("x", 1.0, [200, 0, 0])]);
        assert_eq!([pixel(&img, 0, 25), pixel(&img, 0, 26)], [[100, 0, 0], [9; 3]]);
    }

    #[test]
    fn a_map_shows_each_class_in_a_colour_of_its_own() {
        let mut img = Image::new(3, 1, [100, 100, 100]);
        classes(&mut img, &ClassMask::from_raw(3, 1, vec![0, 10, 255]).unwrap());
        // Half of the image and half of the colour.
        let [first, eleventh] = [[255, 56, 56], [48, 56, 242]];
        assert_eq!([map_color(0), map_color(10)], [first, eleventh]);
        for (x, color) in [(0, first), (1, eleventh), (2, map_color(255))] {
            assert_eq!(pixel(&img, x, 0), color.map(|c: u8| 100u8.midpoint(c)), "pixel {x}");
        }
        let all: std::collections::HashSet<_> = (0..256).map(map_color).collect();
        assert_eq!(all.len(), 256);
    }

    #[test]
    fn names_that_the_font_cannot_show_are_numbers() {
        for (name, shown) in
            [("traffic light", "traffic light"), ("Bär", "Bär"), ("猫", "class 3"), (" ", "class 3")]
        {
            assert_eq!(printable(name, 3), shown);
        }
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
