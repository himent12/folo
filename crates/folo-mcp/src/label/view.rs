//! Annotated labeling image view: class-coloured outlines, 1-based number tags, and edge pixel ticks.

use std::io::Cursor;

use image::{Rgb, RgbImage};

use crate::errors::Error;

/// `--class-0` ... `--class-11` of the design system.
const CLASS_COLORS: [[u8; 3]; 12] = [
    [0x4c, 0xc9, 0xf0],
    [0xf7, 0x25, 0x85],
    [0xff, 0xb7, 0x03],
    [0x80, 0xed, 0x99],
    [0x9d, 0x7c, 0xff],
    [0xff, 0x7b, 0x39],
    [0x2e, 0xc4, 0xb6],
    [0xe4, 0x5c, 0xff],
    [0xf2, 0xf2, 0xf2],
    [0x5b, 0x8c, 0xff],
    [0xff, 0xd1, 0x66],
    [0xff, 0x5d, 0x8f],
];

/// 3 × 5 digits, bit 2 = left column.
const DIGITS: [[u8; 5]; 10] = [
    [0b111, 0b101, 0b101, 0b101, 0b111],
    [0b010, 0b110, 0b010, 0b010, 0b111],
    [0b111, 0b001, 0b111, 0b100, 0b111],
    [0b111, 0b001, 0b111, 0b001, 0b111],
    [0b101, 0b101, 0b111, 0b001, 0b001],
    [0b111, 0b100, 0b111, 0b001, 0b111],
    [0b111, 0b100, 0b111, 0b101, 0b111],
    [0b111, 0b001, 0b010, 0b010, 0b010],
    [0b111, 0b101, 0b111, 0b101, 0b111],
    [0b111, 0b101, 0b111, 0b001, 0b111],
];

/// The colour of class `c`.
pub fn class_color(c: u32) -> [u8; 3] {
    CLASS_COLORS[c as usize % CLASS_COLORS.len()]
}

pub(crate) fn fill(img: &mut RgbImage, x1: i64, y1: i64, x2: i64, y2: i64, c: [u8; 3]) {
    let (w, h) = (img.width() as i64, img.height() as i64);
    for y in y1.max(0)..y2.min(h) {
        for x in x1.max(0)..x2.min(w) {
            img.put_pixel(x as u32, y as u32, Rgb(c));
        }
    }
}

pub(crate) fn encode_jpeg(img: &RgbImage, quality: u8, what: &str) -> Result<Vec<u8>, Error> {
    let mut out = Cursor::new(Vec::new());
    image::codecs::jpeg::JpegEncoder::new_with_quality(&mut out, quality)
        .encode_image(img)
        .map_err(|e| Error::internal(format!("encoding {what}: {e}")))?;
    Ok(out.into_inner())
}

/// One box to draw: its class and unrounded corners in view pixels.
pub type DrawBox = (u32, [f32; 4]);

/// Round tick spacing giving at most 12 ticks along a side of length `long`.
pub fn tick_step(long: u32) -> u32 {
    [10, 20, 25, 50, 100, 200, 250, 500, 1000].into_iter().find(|s| long / s <= 12).unwrap_or(1000)
}

/// Decodes `jpeg`, resizes to `frame` if needed, draws `boxes`, and re-encodes as JPEG.
pub fn render(jpeg: &[u8], frame: [u32; 2], boxes: &[DrawBox]) -> Result<Vec<u8>, Error> {
    let mut img = image::load_from_memory(jpeg)
        .map_err(|e| Error::internal(format!("decoding the image to view: {e}")))?
        .to_rgb8();
    if [img.width(), img.height()] != frame {
        img = image::imageops::resize(&img, frame[0], frame[1], image::imageops::FilterType::Triangle);
    }
    draw(&mut img, boxes);
    encode_jpeg(&img, 82, "the view")
}

/// Draws edge pixel ticks and numbered class-coloured boxes.
pub fn draw(img: &mut RgbImage, boxes: &[DrawBox]) {
    let (w, h) = (img.width() as i64, img.height() as i64);
    let long = w.max(h);
    let (step, tick) = (tick_step(long as u32) as i64, (long / 60).max(4));
    for (along, x_axis) in [(w, true), (h, false)] {
        for v in (1..).map(|k| k * step).take_while(|v| *v < along) {
            let marks = if x_axis {
                [(v - 1, 0, v + 2, tick), (v - 1, h - tick, v + 2, h)]
            } else {
                [(0, v - 1, tick, v + 2), (w - tick, v - 1, w, v + 2)]
            };
            for (x1, y1, x2, y2) in marks {
                fill(img, x1 - 1, y1 - 1, x2 + 1, y2 + 1, [0; 3]);
                fill(img, x1, y1, x2, y2, [255; 3]);
            }
        }
    }
    let (t, scale) = ((long / 400).max(2), (long / 256).clamp(2, 6));
    let (gw, gh) = (4 * scale, 5 * scale);
    for (n, (class, corners)) in boxes.iter().enumerate() {
        let c = class_color(*class);
        let [x1, y1, x2, y2] = corners.map(|v| v.round() as i64);
        for (a, b, d, e) in
            [(x1, y1, x2, y1 + t), (x1, y2 - t, x2, y2), (x1, y1, x1 + t, y2), (x2 - t, y1, x2, y2)]
        {
            fill(img, a, b, d, e, c);
        }
        let label = (n + 1).to_string();
        let (tag_w, tag_h) = (label.len() as i64 * gw + scale, gh + 2 * scale);
        let (tx, ty) = (x1.min(w - tag_w).max(0), if y1 - tag_h >= 0 { y1 - tag_h } else { y1 });
        fill(img, tx, ty, tx + tag_w, ty + tag_h, c);
        let ink = if c[0] as u32 * 299 + c[1] as u32 * 587 + c[2] as u32 * 114 > 140_000 {
            [0; 3]
        } else {
            [255; 3]
        };
        for (i, ch) in label.bytes().enumerate() {
            let gx = tx + scale + i as i64 * gw;
            for (row, bits) in DIGITS[(ch - b'0') as usize].iter().enumerate() {
                for col in 0..3 {
                    if bits & (0b100 >> col) != 0 {
                        let (x, y) = (gx + col * scale, ty + scale + row as i64 * scale);
                        fill(img, x, y, x + scale, y + scale, ink);
                    }
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn boxes_are_drawn_where_their_pixels_say() {
        let mut img = RgbImage::from_pixel(400, 200, Rgb([10, 10, 10]));
        draw(&mut img, &[(1, [100.0, 100.0, 300.0, 180.0])]);
        let c = Rgb(class_color(1));
        assert_eq!(
            (*img.get_pixel(100, 140), *img.get_pixel(299, 140), *img.get_pixel(200, 140)),
            (c, c, Rgb([10; 3]))
        );
        assert_eq!((*img.get_pixel(101, 98), *img.get_pixel(50, 1)), (c, Rgb([255; 3])));
        assert_eq!((tick_step(400), tick_step(1024)), (50, 100));
        let jpeg = encode_jpeg(&img, 75, "test").unwrap();
        for w in [400, 401] {
            let drawn = render(&jpeg, [w, 200], &[]).unwrap();
            assert_eq!(
                (&drawn[..2], image::load_from_memory(&drawn).unwrap().width()),
                (&[0xff, 0xd8][..], w)
            );
        }
    }
}
