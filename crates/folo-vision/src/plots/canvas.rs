//! An RGB canvas with anti-aliased lines and circles, pixel-exact rectangles and bitmap text.
//!
//! Coordinates are pixels from the top left corner. Shapes reaching outside the canvas are clipped. Line and circle
//! coordinates are continuous: pixel `(x, y)` covers `x..x + 1` by `y..y + 1`.

use std::ops::Range;

use folo_data::Image;
use folo_data::dataset::seg::BitMask;

use super::font::Font;
use super::palette::{Rgb, over};

pub_structs! {
    /// A pixel rectangle, `x0..x1` by `y0..y1`.
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub struct Rect {
        pub x0: i32 => "Left edge.",
        pub y0: i32 => "Top edge.",
        pub x1: i32 => "Right edge, exclusive.",
        pub y1: i32 => "Bottom edge, exclusive.",
    }
}

impl Rect {
    short_fns!(
        pub const fn new(x0: i32, y0: i32, x1: i32, y1: i32) -> Self => Rect { x0, y0, x1, y1 } => "A rectangle from its edges.";
    );
    short_fns!(
        pub fn width(&self) -> i32 => self.x1.saturating_sub(self.x0) => "Width in pixels, at most `i32::MAX`.";
        pub fn height(&self) -> i32 => self.y1.saturating_sub(self.y0) => "Height in pixels, at most `i32::MAX`.";
        fn overlap(&self, o: &Rect) -> Rect => Rect::new(self.x0.max(o.x0), self.y0.max(o.y0), self.x1.min(o.x1), self.y1.min(o.y1)) => "The part inside both rectangles. Its width or height is not positive when there is none.";
    );
}

short_fns!(
    fn is_finite(p: &(f32, f32)) -> bool => p.0.is_finite() && p.1.is_finite() => "Whether both coordinates are finite.";
    fn is_size(v: f32) -> bool => v > 0.0 && v.is_finite() => "Whether a line of this width or a circle of this radius shows anything.";
    fn wide(p: (f32, f32)) -> (f64, f64) => (p.0.into(), p.1.into()) => "Promote pixel coordinates to `f64`.";
    fn distance(a: (f64, f64), b: (f64, f64)) -> f64 => (b.0 - a.0).hypot(b.1 - a.1) => "Euclidean distance between two points.";
);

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

pub_structs! {
    /// How a line is drawn.
    #[derive(Clone, Copy, Debug, PartialEq)]
    pub struct Stroke {
        pub color: Rgb => "Line colour.",
        pub width: f32 => "Line width in pixels. Without a positive, finite width nothing is drawn.",
        pub dash: Option<(f32, f32)> => "Lengths of a dash and of the gap after it, in pixels. `None` draws a solid line, and so does a length that is not positive. The pattern starts at the first point of a line; when that is more than 2^53 pixels away, the place of the dashes on the canvas is approximate.",
    }
}

impl Stroke {
    short_fns!(
        pub const fn solid(color: Rgb, width: f32) -> Self => Stroke { color, width, dash: None } => "A solid line.";
        pub const fn dashed(color: Rgb, width: f32, on: f32, off: f32) -> Self => Stroke { color, width, dash: Some((on, off)) } => "A line of `on` pixels drawn and `off` pixels skipped.";
    );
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

pub_structs! {
    /// How a text is drawn.
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub struct TextStyle {
        pub font: Font => "Font.",
        pub bold: bool => "Draw thicker strokes.",
        pub color: Rgb => "Text colour.",
        pub align: Align => "What the position refers to.",
    }
}

impl TextStyle {
    short_fns!(
        pub const fn new(font: Font, color: Rgb) -> Self => TextStyle { font, bold: false, color, align: Align::Start } => "Regular-weight text placed by its start.";
        pub const fn bold(self) -> Self => TextStyle { bold: true, ..self } => "The same style in bold.";
        pub const fn align(self, align: Align) -> Self => TextStyle { align, ..self } => "The same style with another alignment.";
    );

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
    short_fns!(
        pub fn new(width: u32, height: u32, fill: Rgb) -> Self => Canvas { img: Image::new(width, height, fill) } => "A canvas filled with one colour.";
        pub fn from_image(img: Image) -> Self => Canvas { img } => "Draws on an existing image.";
        pub fn into_image(self) -> Image => self.img => "The finished image.";
        pub fn bounds(&self) -> Rect => Rect::new(0, 0, self.img.width as i32, self.img.height as i32) => "The whole canvas as a rectangle.";
        pub fn fill_rect(&mut self, r: Rect, color: Rgb) => self.img.fill_rect(r.x0.into(), r.y0.into(), r.x1.into(), r.y1.into(), color) => "Fills a rectangle.";
    );

    /// Lays `color` over a rectangle with `alpha` in `0..=1`.
    pub fn blend_rect(&mut self, r: Rect, color: Rgb, alpha: f32) {
        let (b, alpha) = (self.bounds(), (alpha.clamp(0.0, 1.0) * 255.0).round() as u8);
        for y in r.y0.max(0)..r.y1.min(b.y1) {
            for x in r.x0.max(0)..r.x1.min(b.x1) {
                self.blend(x, y, color, alpha);
            }
        }
    }

    /// Draws a border of `width` pixels inside a rectangle with `alpha` in `0..=1`. An empty rectangle has none.
    pub fn stroke_rect(&mut self, r: Rect, width: i32, color: Rgb, alpha: f32) {
        let (w, h) = (width.min(r.width()), width.min(r.height()));
        if w <= 0 || h <= 0 {
            return;
        }
        // The sides leave out the corners, so no pixel is blended twice.
        let bottom = (r.y1 - h).max(r.y0 + h);
        self.blend_rect(Rect::new(r.x0, r.y0, r.x1, r.y0 + h), color, alpha);
        self.blend_rect(Rect::new(r.x0, bottom, r.x1, r.y1), color, alpha);
        self.blend_rect(Rect::new(r.x0, r.y0 + h, r.x0 + w, bottom), color, alpha);
        self.blend_rect(Rect::new((r.x1 - w).max(r.x0 + w), r.y0 + h, r.x1, bottom), color, alpha);
    }

    /// Draws anti-aliased polylines inside `clip` as one shape: where they cross, the colour does not build up. A
    /// point that is not finite ends its line, and the next finite point starts another.
    pub fn polylines<L: AsRef<[(f32, f32)]>>(&mut self, clip: Rect, lines: &[L], stroke: Stroke) {
        if !is_size(stroke.width) {
            return;
        }
        // A line thinner than a pixel is a fainter line of one pixel.
        let half = stroke.width.max(1.0) * 0.5;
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
        self.composite(&mask, stroke.color, stroke.width.min(1.0));
    }

    /// Draws one anti-aliased line inside `clip`.
    pub fn line(&mut self, clip: Rect, from: (f32, f32), to: (f32, f32), stroke: Stroke) {
        self.polylines(clip, &[[from, to]], stroke);
    }

    /// Fills an anti-aliased circle.
    pub fn disc(&mut self, center: (f32, f32), radius: f32, color: Rgb) {
        if !is_finite(&center) || !is_size(radius) {
            return;
        }
        // As for thin lines, by area.
        let half = radius.max(0.5);
        let mut mask = Mask::new(around([&center], half), self.bounds());
        mask.segment(center, center, half);
        self.composite(&mask, color, (radius / half).powi(2));
    }

    /// Lays `color` with `alpha` in `0..=1` over the set pixels of `mask` and draws the outermost of them in the full
    /// colour. The mask is stretched over the whole canvas. Where it is shrunk, a pixel with any part of it counts as
    /// set, so thin shapes stay visible.
    pub fn tint(&mut self, mask: &BitMask, color: Rgb, alpha: f32) {
        let Some([left, top, right, bottom]) = mask.bounds() else { return };
        let (w, h) = (self.img.width as usize, self.img.height as usize);
        let alpha = (alpha.clamp(0.0, 1.0) * 255.0).round() as u8;
        // The mask's rows or columns under each pixel of the canvas: all of them when it is shrunk, or else the one under
        // the middle.
        let under = |side: usize, size: usize| -> Vec<Range<usize>> {
            let middle = |i: usize| (2 * i + 1) * size / (2 * side);
            let range = |i| {
                if size > side { i * size / side..(i + 1) * size / side } else { middle(i)..middle(i) + 1 }
            };
            (0..side).map(range).collect()
        };
        let (columns, rows) = (under(w, mask.width()), under(h, mask.height()));
        let within = |at: &[Range<usize>], lo, hi| {
            at.partition_point(|r| r.end <= lo)..at.partition_point(|r| r.start < hi)
        };
        let (xs, ys) = (within(&columns, left, right), within(&rows, top, bottom));
        let mut set = vec![false; w * h];
        for y in ys.clone() {
            for x in xs.clone() {
                set[y * w + x] = rows[y].clone().any(|v| columns[x].clone().any(|u| mask.get(u, v)));
            }
        }
        for y in ys {
            for x in xs.clone() {
                let i = y * w + x;
                if !set[i] {
                    continue;
                }
                let inside = (1..w - 1).contains(&x)
                    && (1..h - 1).contains(&y)
                    && [i - 1, i + 1, i - w, i + w].iter().all(|&n| set[n]);
                self.blend(x as i32, y as i32, color, if inside { alpha } else { 255 });
            }
        }
    }

    /// Draws `text` with the top of its capitals at `y`. Returns its width.
    pub fn text(&mut self, x: i32, y: i32, text: &str, style: TextStyle) -> i32 {
        let x = x.saturating_sub(style.offset(text));
        self.glyphs(text, style, |along, down| (x.saturating_add(along), y.saturating_add(down)))
    }

    /// Draws `text` turned a quarter left, so it reads upwards, with the top of its capitals at `x`. Returns its length.
    pub fn text_up(&mut self, x: i32, y: i32, text: &str, style: TextStyle) -> i32 {
        let y = y.saturating_add(style.offset(text) - 1);
        self.glyphs(text, style, |along, down| (x.saturating_add(down), y.saturating_sub(along)))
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

    /// Lays `color` over the pixels of a mask, with `strength` in `0..=1`.
    fn composite(&mut self, mask: &Mask, color: Rgb, strength: f32) {
        let r = mask.rect;
        if r.width() <= 0 {
            return;
        }
        for (row, y) in mask.coverage.chunks_exact(r.width() as usize).zip(r.y0..) {
            for (&c, x) in row.iter().zip(r.x0..) {
                if c != 0 {
                    self.blend(x, y, color, (f32::from(c) * strength + 0.5) as u8);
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

/// The part of a line that can reach a [`Mask`].
struct Visible {
    from: (f64, f64),
    to: (f64, f64),
    /// Length of the line before `from`.
    before: f64,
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
        if let Some(v) = self.visible(a, b, half) {
            self.stamp(v.from, v.to, half);
        }
    }

    /// Cuts `a..b` to the part near the mask. A cut end is so far outside that its round end does not show.
    fn visible(&self, a: (f32, f32), b: (f32, f32), half: f32) -> Option<Visible> {
        let (a, b) = (wide(a), wide(b));
        let (dx, dy) = (b.0 - a.0, b.1 - a.1);
        let steep = dy.abs() > dx.abs();
        let turn = |p: (f64, f64)| if steep { (p.1, p.0) } else { p };
        let r = self.rect;
        let (lo, hi) = if steep { (r.y0, r.y1) } else { (r.x0, r.x1) };
        let margin = f64::from(half) + 2.0;
        let (lo, hi) = (f64::from(lo) - margin, f64::from(hi) + margin);
        let (p, q) = (turn(a), turn(b));
        if p.0.max(q.0) < lo || p.0.min(q.0) > hi {
            return None;
        }
        // The line is v = (c + u * dv) / du. `f64` holds the products of two `f32` exactly, so near the mask this is
        // right to a small part of a pixel, however far away the ends are.
        let ((du, dv), c) = (turn((dx, dy)), p.1 * q.0 - p.0 * q.1);
        let cut = |end: (f64, f64)| {
            let u = end.0.clamp(lo, hi);
            turn(if u == end.0 { end } else { (u, (c + u * dv) / du) })
        };
        let from = cut(p);
        Some(Visible { from, to: cut(q), before: distance(a, from) })
    }

    /// Adds a line whose ends are on the mask or near it.
    fn stamp(&mut self, a: (f64, f64), b: (f64, f64), half: f32) {
        let [a, b] = [a, b].map(|p| (p.0 as f32, p.1 as f32));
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

    /// Adds a polyline as dashes. The pattern runs on through its corners and through the parts that are not visible.
    fn dashes(&mut self, line: &[(f32, f32)], half: f32, on: f32, off: f32) {
        // Round ends lengthen every dash by `half` on each side; take that from the dash and give it to the gap.
        let ends = 2.0 * f64::from(half);
        let on = (f64::from(on) - ends).max(0.01);
        let period = on + f64::from(off) + ends;
        // How far into the pattern the line is.
        let mut phase = 0.0;
        for w in line.windows(2) {
            if let Some(v) = self.visible(w[0], w[1], half) {
                let (from, to, length) = (v.from, v.to, distance(v.from, v.to));
                let at = |d: f64| {
                    let t = d / length;
                    (from.0 + (to.0 - from.0) * t, from.1 + (to.1 - from.1) * t)
                };
                // Counted from the visible start, distances stay small enough for every step to change them.
                let mut start = -((phase + v.before) % period);
                while start < length {
                    let end = (start + on).min(length);
                    if end > 0.0 {
                        self.stamp(at(start.max(0.0)), at(end), half);
                    }
                    start += period;
                }
            }
            phase = (phase + distance(wide(w[0]), wide(w[1]))) % period;
        }
    }
}
