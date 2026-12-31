//! A batch of images on one sheet, with their boxes.

use folo_data::Image;
use folo_data::resize::resize;
use rayon::prelude::*;

use super::canvas::{Canvas, Rect, TextStyle};
use super::class_name;
use super::font::Font;
use super::palette::{CHIP_TEXT, SURFACE, class_color};
use crate::boxes::Xyxy;
use crate::nms::Detection;

/// Longest side of the sheet in pixels, unless that would make a tile smaller than [`MIN_TILE`].
const MAX_SIDE: u32 = 1920;
const MAX_TILE: u32 = 480;
const MIN_TILE: u32 = 64;
const GAP: u32 = 4;
/// Boxes with both sides shorter than this many pixels on the sheet have no tag; it would hide them.
const MIN_TAGGED: i32 = 20;

/// A box to draw on an image: a label, or a prediction with its confidence.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BoxOverlay {
    /// The box in pixels of its image.
    pub bbox: Xyxy,
    /// Class index.
    pub class: u32,
    /// Confidence shown after the class name.
    pub conf: Option<f32>,
}

impl From<&Detection> for BoxOverlay {
    fn from(d: &Detection) -> Self {
        BoxOverlay { bbox: d.bbox, class: d.class, conf: Some(d.score) }
    }
}

/// The first `max_tiles` images of a batch in a grid as square as possible (`train_batch0.jpg`,
/// `val_batch0_pred.jpg`): 16 images make 4 by 4. `boxes[i]` belongs to `images[i]`, the most confident first, and an
/// image without an entry is drawn without boxes. Images keep their proportions.
pub fn plot_batch_mosaic<S: AsRef<str> + Sync>(
    images: &[Image],
    boxes: &[Vec<BoxOverlay>],
    class_names: &[S],
    max_tiles: usize,
) -> Image {
    let images = &images[..images.len().min(max_tiles)];
    let columns = (images.len() as f64).sqrt().ceil().max(1.0) as u32;
    let rows = (images.len() as u32).div_ceil(columns).max(1);
    let tile = ((MAX_SIDE - GAP) / columns).saturating_sub(GAP).clamp(MIN_TILE, MAX_TILE);
    let mut c = Canvas::new(columns * (tile + GAP) + GAP, rows * (tile + GAP) + GAP, SURFACE);
    let tiles: Vec<Option<Image>> = (0..images.len())
        .into_par_iter()
        .map(|i| draw_tile(&images[i], boxes.get(i).map_or(&[], Vec::as_slice), class_names, tile))
        .collect();
    for (i, image) in (0..).zip(tiles) {
        let Some(image) = image else { continue };
        let at = |n: u32, side: u32| (GAP + n * (tile + GAP) + (tile - side) / 2) as i32;
        c.paste(at(i % columns, image.width), at(i / columns, image.height), &image);
    }
    if images.is_empty() {
        c.text(16, 24, "no images", TextStyle::new(Font::Regular, super::palette::INK_SOFT));
    }
    c.into_image()
}

/// The image scaled to fit a tile with its boxes on it, or `None` when it has no pixels.
fn draw_tile<S: AsRef<str>>(image: &Image, boxes: &[BoxOverlay], names: &[S], tile: u32) -> Option<Image> {
    let (w, h) = (image.width, image.height);
    if w == 0 || h == 0 || image.data.len() != image.stride() * h as usize {
        return None;
    }
    let scale = f64::from(tile) / f64::from(w.max(h));
    let side = |v: u32| ((f64::from(v) * scale).round() as u32).clamp(1, tile);
    let (tw, th) = (side(w), side(h));
    let scaled = if (tw, th) == (w, h) { image.clone() } else { resize(image, tw, th) };
    let mut c = Canvas::from_image(scaled);
    let (sx, sy) = (tw as f32 / w as f32, th as f32 / h as f32);
    // The most confident box is drawn last, on top.
    for b in boxes.iter().rev() {
        let edges = [b.bbox.x1 * sx, b.bbox.y1 * sy, b.bbox.x2 * sx, b.bbox.y2 * sy];
        if edges.iter().any(|v| !v.is_finite()) {
            continue;
        }
        // An edge past the image is drawn just outside it, where it is cut off.
        let clip = |v: f32, max: u32| v.round().clamp(-4.0, max as f32 + 4.0) as i32;
        let r = Rect::new(clip(edges[0], tw), clip(edges[1], th), clip(edges[2], tw), clip(edges[3], th));
        if r.width() > 0 && r.height() > 0 {
            draw_box(&mut c, r, b, names);
        }
    }
    Some(c.into_image())
}

fn draw_box<S: AsRef<str>>(c: &mut Canvas, r: Rect, b: &BoxOverlay, names: &[S]) {
    let (color, canvas) = (class_color(b.class), c.bounds());
    let grown = |by: i32| Rect::new(r.x0 - by, r.y0 - by, r.x1 + by, r.y1 + by);
    // A dark line around the coloured one keeps it visible on any image.
    c.stroke_rect(grown(1), 1, CHIP_TEXT, 0.65);
    c.stroke_rect(r, 2, color, 1.0);
    if r.width().max(r.height()) < MIN_TAGGED {
        return;
    }
    let name = class_name(names, b.class);
    let text = match b.conf {
        Some(conf) => format!("{name} {conf:.2}"),
        None => name.into_owned(),
    };
    let font = Font::Small;
    let text = font.fit(&text, false, canvas.x1 - 6);
    let (w, h) = (font.width(&text, false) + 6, font.line_height() + 4);
    // On the top left corner, moved inside where it would leave the image.
    let x = (r.x0 - 1).min(canvas.x1 - w).max(0);
    let y = if r.y0 - h >= 0 { r.y0 - h } else { r.y0.max(0) };
    c.fill_rect(Rect::new(x, y, x + w, y + h), color);
    c.text(x + 3, y + 3, &text, TextStyle::new(font, CHIP_TEXT));
}
