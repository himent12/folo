//! Contact sheets: the images of a batch in a grid, and [`plot_batch_mosaic`], which draws their boxes.

use folo_data::Image;
use folo_data::resize::resize;
use rayon::prelude::*;

use super::canvas::{Canvas, Rect, TextStyle};
use super::class_name;
use super::font::Font;
use super::palette::{CHIP_TEXT, INK_SOFT, SURFACE, class_color};
use crate::boxes::Xyxy;
use crate::nms::Detection;

/// Longest side of the sheet in pixels, unless that would make its tiles too small.
const MAX_SIDE: u32 = 1920;
/// Shortest and longest side of a tile that shows an image with its objects.
pub(super) const TILE: [u32; 2] = [64, 480];
const GAP: u32 = 4;
/// Boxes with both sides shorter than this many pixels on the sheet have no tag; it would hide them.
pub(super) const MIN_TAGGED: i32 = 20;

pub_structs! {
    /// A box to draw on an image: a label, or a prediction with its confidence.
    #[derive(Clone, Copy, Debug, PartialEq)]
    pub struct BoxOverlay {
        pub bbox: Xyxy => "The box in pixels of its image.",
        pub class: u32 => "Class index.",
        pub conf: Option<f32> => "Confidence shown after the class name.",
    }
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
    sheet(images.len().min(max_tiles), TILE, 0, |i, side| {
        let mut tile = Tile::new(&images[i], side)?;
        // The most confident box is drawn last, on top.
        for b in entry(boxes, i).iter().rev() {
            tile.draw_box(b, class_names);
        }
        Some(tile.canvas.into_image())
    })
}

/// What belongs to image `i`: nothing when there is no entry.
pub(super) fn entry<T>(objects: &[Vec<T>], i: usize) -> &[T] {
    objects.get(i).map_or(&[], Vec::as_slice)
}

/// A grid as square as possible of `count` tiles, `side` pixels wide and `side + below` high, with `side` within
/// `sides`. `draw(i, side)` draws tile `i`, which is centred in its place.
pub(super) fn sheet(
    count: usize,
    [min, max]: [u32; 2],
    below: u32,
    draw: impl Fn(usize, u32) -> Option<Image> + Sync,
) -> Image {
    let columns = (count as f64).sqrt().ceil().max(1.0) as u32;
    let rows = (count as u32).div_ceil(columns).max(1);
    let side = ((MAX_SIDE - GAP) / columns).saturating_sub(GAP).clamp(min, max);
    let place = [side + GAP, side + below + GAP];
    let mut c = Canvas::new(columns * place[0] + GAP, rows * place[1] + GAP, SURFACE);
    let tiles: Vec<Option<Image>> = (0..count).into_par_iter().map(|i| draw(i, side)).collect();
    for (i, image) in (0..).zip(tiles) {
        let Some(image) = image else { continue };
        let at = |n: u32, place: u32, size: u32| (GAP + n * place + (place - GAP - size) / 2) as i32;
        c.paste(at(i % columns, place[0], image.width), at(i / columns, place[1], image.height), &image);
    }
    if count == 0 {
        c.text(16, 24, "no images", TextStyle::new(Font::Regular, INK_SOFT));
    }
    c.into_image()
}

/// The image scaled so its longer side has `side` pixels, or `None` when it has no pixels.
pub(super) fn fit(image: &Image, side: u32) -> Option<Image> {
    let (w, h) = (image.width, image.height);
    // In 128 bits, where the size of no image overflows.
    if w == 0 || h == 0 || image.data.len() as u128 != u128::from(w) * u128::from(h) * 3 {
        return None;
    }
    let scale = f64::from(side) / f64::from(w.max(h));
    let scaled = |v: u32| ((f64::from(v) * scale).round() as u32).clamp(1, side);
    let (tw, th) = (scaled(w), scaled(h));
    Some(if (tw, th) == (w, h) { image.clone() } else { resize(image, tw, th) })
}

/// An image on a sheet, to draw its objects on.
pub(super) struct Tile {
    pub canvas: Canvas,
    /// Width and height of the image. Whether an object is on it is decided in its own pixels: scaled to the tile,
    /// one just outside can be rounded back in.
    pub size: [f32; 2],
    /// Pixels of the tile per pixel of the image.
    pub scale: [f32; 2],
}

impl Tile {
    crate::short_fns!(
        pub fn new(image: &Image, side: u32) -> Option<Self> => { let fitted = fit(image, side)?; let size = [image.width as f32, image.height as f32]; let scale = [fitted.width as f32 / size[0], fitted.height as f32 / size[1]]; Some(Tile { canvas: Canvas::from_image(fitted), size, scale }) };
    );

    /// Draws a box, given in pixels of the image, and its tag. Boxes without a size or outside the image are left out.
    pub fn draw_box<S: AsRef<str>>(&mut self, b: &BoxOverlay, names: &[S]) {
        if let Some(at) = self.outline(b) {
            self.tag(at, b.class, b.conf, names);
        }
    }

    /// Draws a box without its tag. Returns where the tag goes, unless the box has none.
    pub fn outline(&mut self, b: &BoxOverlay) -> Option<(i32, i32)> {
        let ([w, h], [sx, sy], canvas) = (self.size, self.scale, self.canvas.bounds());
        let edges = [b.bbox.x1 * sx, b.bbox.y1 * sy, b.bbox.x2 * sx, b.bbox.y2 * sy];
        let overlaps = |lo: f32, hi: f32, size: f32| lo < hi && hi > 0.0 && lo < size;
        if edges.iter().any(|v| !v.is_finite())
            || !overlaps(b.bbox.x1, b.bbox.x2, w)
            || !overlaps(b.bbox.y1, b.bbox.y2, h)
        {
            return None;
        }
        let [x0, y0, x1, y1] = [0, 1, 2, 3].map(|i| near(edges[i], [canvas.x1, canvas.y1][i % 2]));
        let r = Rect::new(x0, y0, x1, y1);
        if r.width() <= 0 || r.height() <= 0 {
            return None;
        }
        // A dark line around the coloured one keeps it visible on any image.
        self.canvas.stroke_rect(Rect::new(r.x0 - 1, r.y0 - 1, r.x1 + 1, r.y1 + 1), 1, CHIP_TEXT, 0.65);
        self.canvas.stroke_rect(r, 2, class_color(b.class), 1.0);
        (r.width().max(r.height()) >= MIN_TAGGED).then_some((r.x0 - 1, r.y0))
    }

    /// Draws the class name and confidence of an object above `(x, top)`, moved inside where it would leave the image.
    pub fn tag<S: AsRef<str>>(&mut self, (x, top): (i32, i32), class: u32, conf: Option<f32>, names: &[S]) {
        let (font, canvas) = (Font::Small, self.canvas.bounds());
        let name = class_name(names, class);
        let text = match conf {
            Some(conf) => format!("{name} {conf:.2}"),
            None => name.into_owned(),
        };
        let text = font.fit(&text, false, canvas.x1 - 6);
        let (w, h) = (font.width(&text, false) + 6, font.line_height() + 4);
        let x = x.min(canvas.x1 - w).max(0);
        let y = if top - h >= 0 { top - h } else { top.max(0) };
        self.canvas.fill_rect(Rect::new(x, y, x + w, y + h), class_color(class));
        self.canvas.text(x + 3, y + 3, &text, TextStyle::new(font, CHIP_TEXT));
    }
}

/// A coordinate as a pixel of a tile with `size` pixels. One past the tile lands just outside it, where it is cut off.
pub(super) fn near(v: f32, size: i32) -> i32 {
    v.round().clamp(-4.0, size as f32 + 4.0) as i32
}
