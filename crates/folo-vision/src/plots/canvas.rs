//! An RGB canvas with anti-aliased lines and circles, pixel-exact rectangles and bitmap text.
//!
//! Coordinates are pixels from the top left corner. Shapes reaching outside the canvas are clipped. Line and circle
//! coordinates are continuous: pixel `(x, y)` covers `x..x + 1` by `y..y + 1`.

use folo_data::Image;

use super::font::Font;
use super::palette::{Rgb, over};

/// A pixel rectangle, `x0..x1` by `y0..y1`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Rect {
    /// Left edge.
    pub x0: i32,
    /// Top edge.
    pub y0: i32,
    /// Right edge, exclusive.
    pub x1: i32,
    /// Bottom edge, exclusive.
    pub y1: i32,
}

impl Rect {
    /// A rectangle from its edges.
    pub const fn new(x0: i32, y0: i32, x1: i32, y1: i32) -> Self {
        Rect { x0, y0, x1, y1 }
    }

    /// Width in pixels.
    pub fn width(&self) -> i32 {
        self.x1 - self.x0
    }

    /// Height in pixels.
    pub fn height(&self) -> i32 {
        self.y1 - self.y0
    }

    /// The part inside both rectangles. Its width or height is not positive when there is none.
    fn overlap(&self, o: &Rect) -> Rect {
        Rect::new(self.x0.max(o.x0), self.y0.max(o.y0), self.x1.min(o.x1), self.y1.min(o.y1))
    }
}

fn is_finite(p: &(f32, f32)) -> bool {
    p.0.is_finite() && p.1.is_finite()
}

/// The pixels a line through `points` can touch, `half` wide to each side.
fn around<'a>(points: impl IntoIterator<Item = &'a (f32, f32)>, half: f32) -> Rect {
    let (mut lo, mut hi) = ((f32::MAX, f32::MAX), (f32::MIN, f32::MIN));
    for p in points {
        lo = (lo.0.min(p.0), lo.1.min(p.1));
        hi = (hi.0.max(p.0), hi.1.max(p.1));
    }
    let (near, far) = (|v: f32| (v - half - 1.0).floor() as i32, |v: f32| (v + half + 1.0).ceil() as i32);
    Rect::new(near(lo.0), near(lo.1), far(hi.0), far(hi.1))
}

/// How a line is drawn.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Stroke {
    /// Line colour.
    pub color: Rgb,
    /// Line width in pixels.
    pub width: f32,
    /// Lengths of a dash and of the gap after it, in pixels. `None` draws a solid line.
    pub dash: Option<(f32, f32)>,
}

impl Stroke {
    /// A solid line.
    pub const fn solid(color: Rgb, width: f32) -> Self {
        Stroke { color, width, dash: None }
    }

    /// A line of `on` pixels drawn and `off` pixels skipped.
    pub const fn dashed(color: Rgb, width: f32, on: f32, off: f32) -> Self {
        Stroke { color, width, dash: Some((on, off)) }
    }
}

/// Which point of a text its position names.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Align {
    /// The start of the text.
    Start,
    /// Its middle.
    Middle,
    /// Its end.
    End,
}

/// How a text is drawn.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TextStyle {
    /// Font.
    pub font: Font,
    /// Draw thicker strokes.
    pub bold: bool,
    /// Text colour.
    pub color: Rgb,
    /// What the position refers to.
    pub align: Align,
}

impl TextStyle {
    /// Regular-weight text placed by its start.
    pub const fn new(font: Font, color: Rgb) -> Self {
        TextStyle { font, bold: false, color, align: Align::Start }
    }

    /// The same style in bold.
    pub const fn bold(self) -> Self {
        TextStyle { bold: true, ..self }
    }

    /// The same style with another alignment.
    pub const fn align(self, align: Align) -> Self {
        TextStyle { align, ..self }
    }

    fn offset(&self, text: &str) -> i32 {
        match self.align {
            Align::Start => 0,
            Align::Middle => self.font.width(text, self.bold) / 2,
            Align::End => self.font.width(text, self.bold),
        }
    }
}

/// An RGB image to draw on.
#[derive(Clone, Debug)]
pub struct Canvas {
    img: Image,
}

impl Canvas {
    /// A canvas filled with one colour.
    pub fn new(width: u32, height: u32, fill: Rgb) -> Self {
        Canvas { img: Image::new(width, height, fill) }
    }

    /// Draws on an existing image.
    pub fn from_image(img: Image) -> Self {
        Canvas { img }
    }

    /// The finished image.
    pub fn into_image(self) -> Image {
        self.img
    }

    /// The whole canvas as a rectangle.
    pub fn bounds(&self) -> Rect {
        Rect::new(0, 0, self.img.width as i32, self.img.height as i32)
    }

    /// Fills a rectangle.
    pub fn fill_rect(&mut self, r: Rect, color: Rgb) {
        self.img.fill_rect(r.x0.into(), r.y0.into(), r.x1.into(), r.y1.into(), color);
    }

    /// Lays `color` over a rectangle with `alpha` in `0..=1`.
    pub fn blend_rect(&mut self, r: Rect, color: Rgb, alpha: f32) {
        let (b, alpha) = (self.bounds(), (alpha.clamp(0.0, 1.0) * 255.0).round() as u8);
        for y in r.y0.max(0)..r.y1.min(b.y1) {
            for x in r.x0.max(0)..r.x1.min(b.x1) {
                self.blend(x, y, color, alpha);
            }
        }
    }

    /// Draws a border of `width` pixels inside a rectangle with `alpha` in `0..=1`.
    pub fn stroke_rect(&mut self, r: Rect, width: i32, color: Rgb, alpha: f32) {
        // The sides leave out the corners, so no pixel is blended twice.
        let (w, h) = (width.min(r.width()), width.min(r.height()));
        let bottom = (r.y1 - h).max(r.y0 + h);
        self.blend_rect(Rect::new(r.x0, r.y0, r.x1, r.y0 + h), color, alpha);
        self.blend_rect(Rect::new(r.x0, bottom, r.x1, r.y1), color, alpha);
        self.blend_rect(Rect::new(r.x0, r.y0 + h, r.x0 + w, bottom), color, alpha);
        self.blend_rect(Rect::new((r.x1 - w).max(r.x0 + w), r.y0 + h, r.x1, bottom), color, alpha);
    }

    /// Draws anti-aliased polylines inside `clip` as one shape: where they cross, the colour does not build up. A
    /// point that is not finite ends its line, and the next finite point starts another.
    pub fn polylines<L: AsRef<[(f32, f32)]>>(&mut self, clip: Rect, lines: &[L], stroke: Stroke) {
        let half = stroke.width * 0.5;
        let points = lines.iter().flat_map(|l| l.as_ref()).filter(|p| is_finite(p));
        let mut mask = Mask::new(clip.overlap(&around(points, half)), self.bounds());
        for line in lines {
            for part in line.as_ref().split(|p| !is_finite(p)) {
                match (part, stroke.dash) {
                    ([], _) => {}
                    ([p], _) => mask.segment(*p, *p, half),
                    (_, Some((on, off))) if on > 0.0 && off > 0.0 => mask.dashes(part, half, on, off),
                    _ => part.windows(2).for_each(|w| mask.segment(w[0], w[1], half)),
                }
            }
        }
        self.composite(&mask, stroke.color);
    }

    /// Draws one anti-aliased line inside `clip`.
    pub fn line(&mut self, clip: Rect, from: (f32, f32), to: (f32, f32), stroke: Stroke) {
        self.polylines(clip, &[[from, to]], stroke);
    }

    /// Fills an anti-aliased circle.
    pub fn disc(&mut self, center: (f32, f32), radius: f32, color: Rgb) {
        if !is_finite(&center) {
            return;
        }
        let mut mask = Mask::new(around([&center], radius), self.bounds());
        mask.segment(center, center, radius);
        self.composite(&mask, color);
    }

    /// Draws `text` with the top of its capitals at `y`. Returns its width.
    pub fn text(&mut self, x: i32, y: i32, text: &str, style: TextStyle) -> i32 {
        let x = x - style.offset(text);
        self.glyphs(text, style, |along, down| (x + along, y + down))
    }

    /// Draws `text` turned a quarter left, so it reads upwards, with the top of its capitals at `x`. Returns its length.
    pub fn text_up(&mut self, x: i32, y: i32, text: &str, style: TextStyle) -> i32 {
        let y = y + style.offset(text) - 1;
        self.glyphs(text, style, |along, down| (x + down, y - along))
    }

    /// Copies `src` with its top left corner at `(x, y)`.
    pub fn paste(&mut self, x: i32, y: i32, src: &Image) {
        let b = self.bounds();
        let (x0, x1) = (x.max(0), x.saturating_add(src.width as i32).min(b.x1));
        if x0 >= x1 || src.data.len() < src.stride() * src.height as usize {
            return;
        }
        let (stride, n) = (self.img.stride(), (x1 - x0) as usize * 3);
        for row in 0..src.height as i32 {
            let dst_y = y.saturating_add(row);
            if (0..b.y1).contains(&dst_y) {
                let from = row as usize * src.stride() + (x0 - x) as usize * 3;
                let to = dst_y as usize * stride + x0 as usize * 3;
                self.img.data[to..to + n].copy_from_slice(&src.data[from..from + n]);
            }
        }
    }

    fn glyphs(&mut self, text: &str, style: TextStyle, at: impl Fn(i32, i32) -> (i32, i32)) -> i32 {
        let (b, mut along) = (self.bounds(), 0);
        for c in text.chars() {
            let (_, rows) = style.font.glyph(c);
            for (down, &bits) in rows.iter().enumerate() {
                let bits = u16::from(bits) << 1;
                let mut bits = if style.bold { bits | bits >> 1 } else { bits };
                while bits != 0 {
                    // Bit 8 is the glyph's first column.
                    let column = bits.leading_zeros() as i32 - 7;
                    bits &= !(0x100 >> column);
                    let (x, y) = at(along + column, down as i32);
                    if (0..b.x1).contains(&x) && (0..b.y1).contains(&y) {
                        self.img.set_pixel(x as u32, y as u32, style.color);
                    }
                }
            }
            along += style.font.advance(c, style.bold);
        }
        (along - 1).max(0)
    }

    fn composite(&mut self, mask: &Mask, color: Rgb) {
        let r = mask.rect;
        if r.width() <= 0 {
            return;
        }
        for (row, y) in mask.coverage.chunks_exact(r.width() as usize).zip(r.y0..) {
            for (&c, x) in row.iter().zip(r.x0..) {
                if c != 0 {
                    self.blend(x, y, color, c);
                }
            }
        }
    }

    /// `(x, y)` must be on the canvas.
    fn blend(&mut self, x: i32, y: i32, color: Rgb, alpha: u8) {
        let (x, y) = (x as u32, y as u32);
        self.img.set_pixel(x, y, over(self.img.pixel(x, y), color, alpha));
    }
}

/// How much of each pixel a shape covers, 0 to 255. Overlapping parts keep the larger value.
struct Mask {
    rect: Rect,
    coverage: Vec<u8>,
}

impl Mask {
    fn new(clip: Rect, canvas: Rect) -> Self {
        let r = clip.overlap(&canvas);
        let rect = Rect::new(r.x0, r.y0, r.x1.max(r.x0), r.y1.max(r.y0));
        Mask { rect, coverage: vec![0; rect.width() as usize * rect.height() as usize] }
    }

    /// Adds a line with round ends, `half` pixels to each side of `a..b`.
    fn segment(&mut self, a: (f32, f32), b: (f32, f32), half: f32) {
        // Walk along the longer direction and visit only the pixels near the line in the other one.
        let steep = (b.1 - a.1).abs() > (b.0 - a.0).abs();
        let turn = |p: (f32, f32)| if steep { (p.1, p.0) } else { p };
        let r = self.rect;
        let (along, across) = if steep { ((r.y0, r.y1), (r.x0, r.x1)) } else { ((r.x0, r.x1), (r.y0, r.y1)) };
        let (a, b) = (turn(a), turn(b));
        let (du, dv) = (b.0 - a.0, b.1 - a.1);
        let length2 = du * du + dv * dv;
        let reach = half + 1.0;
        let edge2 = (half + 0.5) * (half + 0.5);
        // At most 45 degrees from the walking direction, so the line is at most sqrt(2) times as wide across it.
        let spread = reach * std::f32::consts::SQRT_2;
        let from = ((a.0.min(b.0) - reach).floor() as i32).max(along.0);
        let to = ((a.0.max(b.0) + reach).ceil() as i32).min(along.1);
        for u in from..to {
            let pu = u as f32 + 0.5 - a.0;
            let middle = a.1 + if du == 0.0 { 0.0 } else { (pu / du).clamp(0.0, 1.0) * dv };
            let lo = ((middle - spread).floor() as i32).max(across.0);
            let hi = ((middle + spread).ceil() as i32).min(across.1);
            for v in lo..hi {
                let pv = v as f32 + 0.5 - a.1;
                let t = if length2 > 0.0 { ((pu * du + pv * dv) / length2).clamp(0.0, 1.0) } else { 0.0 };
                let (dx, dy) = (pu - t * du, pv - t * dv);
                let distance2 = dx * dx + dy * dy;
                if distance2 < edge2 {
                    // Not `hypot` and `round`: they are library calls, slower than the rest of the loop.
                    let cover = ((half + 0.5 - distance2.sqrt()).min(1.0) * 255.0 + 0.5) as u8;
                    let (x, y) = if steep { (v, u) } else { (u, v) };
                    let at = (y - r.y0) as usize * r.width() as usize + (x - r.x0) as usize;
                    self.coverage[at] = self.coverage[at].max(cover);
                }
            }
        }
    }

    /// Adds a polyline as dashes. The pattern runs on through its corners.
    fn dashes(&mut self, line: &[(f32, f32)], half: f32, on: f32, off: f32) {
        // Round ends lengthen every dash by `half` on each side; take that from the dash and give it to the gap.
        let on = (on - 2.0 * half).max(0.01);
        let off = off + 2.0 * half;
        let (mut drawing, mut left) = (true, on);
        for w in line.windows(2) {
            let (a, b) = (w[0], w[1]);
            let length = (b.0 - a.0).hypot(b.1 - a.1);
            // A line this long is off every canvas; stepping through its dashes would not end.
            if !length.is_finite() || length > 1e6 {
                continue;
            }
            let at = |d: f32| {
                let t = d / length;
                (a.0 + (b.0 - a.0) * t, a.1 + (b.1 - a.1) * t)
            };
            let mut done = 0.0;
            while length - done > left {
                if drawing {
                    self.segment(at(done), at(done + left), half);
                }
                done += left;
                drawing = !drawing;
                left = if drawing { on } else { off };
            }
            if drawing && length > 0.0 {
                self.segment(at(done), b, half);
            }
            left -= length - done;
        }
    }
}
