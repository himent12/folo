//! Axes with round ticks, plot frames, and number formats.

use super::canvas::{Align, Canvas, Rect, Stroke, TextStyle};
use super::font::Font;
use super::palette::{AXIS, GRID, INK, INK_SOFT, LABEL, Rgb, SURFACE};

const TICK: TextStyle = TextStyle::new(Font::Regular, LABEL);
const TITLE: TextStyle = TextStyle::new(Font::Regular, INK).bold();
const NOTE: TextStyle = TextStyle::new(Font::Regular, INK_SOFT);

/// A linear scale with round ticks.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) struct Axis {
    pub lo: f64,
    pub hi: f64,
    step: f64,
    /// Tick labels are counts, short from 10,000.
    counts: bool,
    /// The plot draws no grid lines or tick labels for this axis.
    hidden: bool,
}

impl Axis {
    /// `0..=1` with a tick every 0.2.
    pub fn unit() -> Self {
        Axis { lo: 0.0, hi: 1.0, step: 0.2, counts: false, hidden: false }
    }

    /// Whole numbers from `lo` to `hi`. A single value is in the middle.
    pub fn whole(lo: u32, hi: u32, ticks: u32) -> Self {
        let (lo, hi) = (f64::from(lo), f64::from(hi));
        let (lo, hi) = if lo == hi { (lo - 0.5, hi + 0.5) } else { (lo, hi) };
        Axis { lo, hi, step: round_step((hi - lo) / f64::from(ticks)).max(1.0), counts: false, hidden: false }
    }

    /// Round limits around `lo..=hi`, which must be finite.
    pub fn around(lo: f64, hi: f64, ticks: u32) -> Self {
        let span = hi - lo;
        // Values this close to each other are one value; show it in the middle.
        let (lo, hi) = if span <= lo.abs().max(hi.abs()) * 1e-6 {
            let room = if hi == 0.0 { 1.0 } else { hi.abs() * 0.1 };
            (lo - room, hi + room)
        } else {
            (lo, hi)
        };
        let step = round_step((hi - lo) / f64::from(ticks));
        // Limits already on a tick stay there despite rounding errors.
        let (lo, hi) = ((lo / step + 1e-6).floor() * step, (hi / step - 1e-6).ceil() * step);
        Axis { lo, hi, step, counts: false, hidden: false }
    }

    /// From 0 to above `max`, for shares: never past 1. With nothing above 0 it is [`Axis::unit`].
    pub fn share(max: f64) -> Self {
        if max.is_finite() && max > 0.0 { Self::to_limit(max, 1.0) } else { Self::unit() }
    }

    /// From 0 to at least `max`, for counts.
    pub fn count(max: u64) -> Self {
        let a = Self::around(0.0, max.max(1) as f64, 5);
        Axis { step: a.step.max(1.0), hi: a.hi.max(1.0), counts: true, ..a }
    }

    /// No tick labels and no grid lines.
    pub fn hidden(self) -> Self {
        Axis { hidden: true, ..self }
    }

    fn to_limit(max: f64, limit: f64) -> Self {
        let a = Self::around(0.0, (max * 1.02).min(limit), 5);
        Axis { hi: a.hi.min(limit), ..a }
    }

    /// Where `v` lies between the limits, 0 to 1.
    pub fn share_of(&self, v: f64) -> f64 {
        (v - self.lo) / (self.hi - self.lo)
    }

    /// Tick values from low to high.
    pub fn ticks(&self) -> impl Iterator<Item = f64> + '_ {
        let first = (self.lo / self.step - 1e-6).ceil();
        let n = (self.hi / self.step + 1e-6).floor() - first;
        (0..=n.clamp(0.0, 50.0) as u32).map(move |i| (first + f64::from(i)) * self.step)
    }

    /// The power of ten the tick labels leave out: 0 unless every label would be tiny or huge.
    fn exponent(&self) -> i32 {
        let top = self.lo.abs().max(self.hi.abs());
        if self.counts || (1e-2..1e5).contains(&top) { 0 } else { top.log10().floor() as i32 }
    }

    /// A tick's label, with the decimals its step needs.
    pub fn label(&self, v: f64) -> String {
        if self.counts {
            return short_count(v.max(0.0) as u64);
        }
        let scale = 10f64.powi(-self.exponent());
        let decimals = (-(self.step * scale).log10() - 1e-6).ceil().clamp(0.0, 9.0) as usize;
        let text = format!("{:.*}", decimals, v * scale);
        // Rounding can leave a minus sign on zero.
        if text.trim_start_matches('-').bytes().all(|b| matches!(b, b'0' | b'.')) {
            text.trim_start_matches('-').into()
        } else {
            text
        }
    }
}

/// The smallest of 1, 2 and 5 times a power of ten that is not below `raw`.
fn round_step(raw: f64) -> f64 {
    let power = 10f64.powf(raw.log10().floor());
    [1.0, 2.0, 5.0].map(|m| m * power).into_iter().find(|s| *s >= raw * (1.0 - 1e-9)).unwrap_or(10.0 * power)
}

/// A framed plot: where it is and what its axes show.
pub(super) struct Plot {
    pub area: Rect,
    pub x: Axis,
    pub y: Axis,
    /// Low `y` values are at the top, as in an image.
    pub y_down: bool,
}

impl Plot {
    pub fn new(area: Rect, x: Axis, y: Axis) -> Self {
        Plot { area, x, y, y_down: false }
    }

    /// Canvas position of a value.
    pub fn at(&self, x: f64, y: f64) -> (f32, f32) {
        let (a, v) = (self.area, self.y.share_of(y));
        let v = if self.y_down { v } else { 1.0 - v };
        let px = f64::from(a.x0) + self.x.share_of(x) * f64::from(a.width());
        (px as f32, (f64::from(a.y0) + v * f64::from(a.height())) as f32)
    }

    /// The same plot without grid lines and tick labels.
    pub fn unlabeled(&self) -> Self {
        Plot { x: self.x.hidden(), y: self.y.hidden(), ..*self }
    }

    /// Draws the grid, the axis lines and the tick labels.
    pub fn frame(&self, c: &mut Canvas) {
        let a = self.area;
        if !self.x.hidden {
            for v in self.x.ticks() {
                let x = self.at(v, self.y.lo).0.round() as i32;
                c.fill_rect(Rect::new(x, a.y0, x + 1, a.y1), GRID);
                c.text(x, a.y1 + 8, &self.x.label(v), TICK.align(Align::Middle));
            }
            power_note(c, a.x1, a.y1 + 24, self.x.exponent(), Align::End);
        }
        if !self.y.hidden {
            for v in self.y.ticks() {
                let y = self.at(self.x.lo, v).1.round() as i32;
                c.fill_rect(Rect::new(a.x0, y, a.x1, y + 1), GRID);
                c.text(a.x0 - 8, y - 4, &self.y.label(v), TICK.align(Align::End));
            }
            power_note(c, a.x0, a.y0 - 18, self.y.exponent(), Align::Start);
        }
        c.fill_rect(Rect::new(a.x0, a.y0, a.x0 + 1, a.y1 + 1), AXIS);
        c.fill_rect(Rect::new(a.x0, a.y1, a.x1 + 1, a.y1 + 1), AXIS);
    }

    /// Names the axes.
    pub fn axis_titles(&self, c: &mut Canvas, x: &str, y: &str) {
        let a = self.area;
        c.text((a.x0 + a.x1) / 2, a.y1 + 28, x, NOTE.align(Align::Middle));
        c.text_up(a.x0 - 54, (a.y0 + a.y1) / 2, y, NOTE.align(Align::Middle));
    }

    /// Draws curves given in axis values. Values that are not finite leave a gap.
    pub fn curves(&self, c: &mut Canvas, curves: &[Vec<(f64, f64)>], stroke: Stroke) {
        let lines: Vec<Vec<_>> =
            curves.iter().map(|l| l.iter().map(|&(x, y)| self.at(x, y)).collect()).collect();
        // Room for the full width of a line that runs along the frame.
        let a = self.area;
        c.polylines(Rect::new(a.x0 - 2, a.y0 - 2, a.x1 + 3, a.y1 + 3), &lines, stroke);
    }

    /// Marks a value with a dot. A value the axes do not reach has none, since it would land on another plot.
    pub fn dot(&self, c: &mut Canvas, x: f64, y: f64, radius: f32, color: Rgb) {
        // Limits rounded to a tick can miss the value on them by a hair.
        if [self.x.share_of(x), self.y.share_of(y)].iter().all(|v| (-1e-3..=1.001).contains(v)) {
            c.disc(self.at(x, y), radius, color);
        }
    }

    /// Marks the best value of a curve: a hollow ring in ink.
    pub fn ring(&self, c: &mut Canvas, x: f64, y: f64) {
        self.dot(c, x, y, 5.0, INK);
        self.dot(c, x, y, 3.0, SURFACE);
    }

    /// Says why there is nothing to plot.
    pub fn message(&self, c: &mut Canvas, text: &str) {
        let a = self.area;
        c.text((a.x0 + a.x1) / 2, (a.y0 + a.y1) / 2 - 4, text, NOTE.align(Align::Middle));
    }
}

fn power_note(c: &mut Canvas, x: i32, y: i32, exponent: i32, align: Align) {
    if exponent != 0 {
        c.text(x, y, &format!("x 1e{exponent}"), TICK.align(align));
    }
}

/// A title in bold with a note after it or, when `right` is given, ending there.
pub(super) fn heading(c: &mut Canvas, x: i32, y: i32, title: &str, note: &str, right: Option<i32>) {
    let end = x + c.text(x, y, title, TITLE);
    match right {
        Some(right) => c.text(right, y, note, NOTE.align(Align::End)),
        None => c.text(end + 12, y, note, NOTE),
    };
}

/// A metric or loss with enough digits to compare runs.
pub(super) fn value(v: f32) -> String {
    let size = v.abs();
    if size != 0.0 && !(1e-3..1e5).contains(&size) {
        format!("{v:.2e}")
    } else {
        format!("{v:.*}", if size >= 100.0 { 1 } else { 3 })
    }
}

/// A count in at most four characters from 10,000: `9999`, `12k`, `1.2M`.
pub(super) fn short_count(n: u64) -> String {
    let (unit, suffix) = match n {
        0..10_000 => return n.to_string(),
        10_000..1_000_000 => (1e3, "k"),
        1_000_000..1_000_000_000 => (1e6, "M"),
        _ => (1e9, "G"),
    };
    // Cut, not rounded: 999,999 must not become 1000k.
    let tenths = (n as f64 / unit * 10.0).floor() / 10.0;
    if tenths < 10.0 && tenths.fract() != 0.0 {
        format!("{tenths:.1}{suffix}")
    } else {
        format!("{}{suffix}", tenths.floor())
    }
}

/// A count with thousands separators.
pub(super) fn grouped(n: u64) -> String {
    let digits = n.to_string();
    let mut out = String::with_capacity(digits.len() + digits.len() / 3);
    for (i, d) in digits.chars().enumerate() {
        if i > 0 && (digits.len() - i).is_multiple_of(3) {
            out.push(',');
        }
        out.push(d);
    }
    out
}

/// `1 box`, `2 boxes`.
pub(super) fn counted(n: u64, one: &str, many: &str) -> String {
    format!("{} {}", grouped(n), if n == 1 { one } else { many })
}
