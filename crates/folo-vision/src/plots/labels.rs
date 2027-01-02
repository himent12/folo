//! A dataset's labels on one sheet: classes, box shapes, positions and sizes.

use std::collections::BTreeMap;

use folo_data::{BBox, Image};

use super::axes::{Axis, Plot, counted, grouped, heading, short_count};
use super::canvas::{Align, Canvas, Rect, TextStyle};
use super::class_name;
use super::font::Font;
use super::palette::{AXIS, INK, INK_SOFT, LABEL, SURFACE, class_color, class_stroke, heat};

const PANEL: (i32, i32) = (640, 580);
/// Side of the three square plots.
const SIDE: i32 = 450;
/// Bins along each side of the heatmaps; [`SIDE`] is a multiple.
const BINS: usize = 50;
/// Most classes that get a bar.
const MAX_BARS: usize = 80;
/// Most boxes outlined in the shape preview.
const MAX_OUTLINES: usize = 1500;

/// The labels of a dataset (`labels.png`), from the boxes of each image: boxes per class, box outlines laid over each
/// other with their centres together, a heatmap of where the centres are in the image and one of box width against
/// height. Boxes with a value that is not finite or a size that is not positive are left out and counted in the title.
pub fn plot_label_correlogram<B: AsRef<[BBox]>, S: AsRef<str>>(images: &[B], class_names: &[S]) -> Image {
    let labels = Labels::collect(images, class_names.len());
    let mut c = Canvas::new(2 * PANEL.0 as u32, 2 * PANEL.1 as u32, SURFACE);
    let mut dataset = format!(
        "{} in {}",
        counted(labels.boxes, "box", "boxes"),
        counted(images.len() as u64, "image", "images")
    );
    if labels.invalid > 0 {
        dataset += &format!(", {} invalid left out", grouped(labels.invalid));
    }
    class_bars(&mut c, &labels, class_names, &dataset);
    outlines(&mut c, images, labels.boxes);

    let square = |column: i32, row: i32| {
        let (x, y) = (column * PANEL.0 + 100, row * PANEL.1 + 56);
        Rect::new(x, y, x + SIDE, y + SIDE)
    };
    let mut centers = Plot::new(square(0, 1), Axis::unit(), Axis::unit());
    centers.y_down = true;
    let sizes = Plot::new(square(1, 1), Axis::share(labels.largest.0), Axis::share(labels.largest.1));
    let mut center_bins = Bins::new();
    let mut size_bins = Bins::new();
    for b in valid(images) {
        center_bins.add(b.cx.into(), b.cy.into());
        size_bins.add(sizes.x.share_of(b.w.into()), sizes.y.share_of(b.h.into()));
    }
    center_bins.draw(&mut c, &centers, "Box centers");
    centers.axis_titles(&mut c, "x / image width", "y / image height");
    size_bins.draw(&mut c, &sizes, "Box sizes");
    sizes.axis_titles(&mut c, "width / image width", "height / image height");
    c.into_image()
}

/// The boxes that can be drawn.
fn valid<B: AsRef<[BBox]>>(images: &[B]) -> impl Iterator<Item = &BBox> {
    images.iter().flat_map(|i| i.as_ref()).filter(|b| is_valid(b))
}

fn is_valid(b: &BBox) -> bool {
    [b.cx, b.cy, b.w, b.h].iter().all(|v| v.is_finite()) && b.w > 0.0 && b.h > 0.0
}

/// Totals over all boxes.
struct Labels {
    boxes: u64,
    invalid: u64,
    /// Boxes per class: every named class, and any other class that has boxes.
    classes: Vec<(u32, u64)>,
    /// The largest width and height.
    largest: (f64, f64),
}

impl Labels {
    fn collect<B: AsRef<[BBox]>>(images: &[B], names: usize) -> Self {
        let mut named = vec![0u64; names];
        // Class ids past the names can be any number, so they are not used as an index.
        let mut unnamed = BTreeMap::new();
        let mut l = Labels { boxes: 0, invalid: 0, classes: vec![], largest: (0.0, 0.0) };
        for b in images.iter().flat_map(|i| i.as_ref()) {
            if !is_valid(b) {
                l.invalid += 1;
                continue;
            }
            l.boxes += 1;
            l.largest = (l.largest.0.max(b.w.into()), l.largest.1.max(b.h.into()));
            match named.get_mut(b.class as usize) {
                Some(n) => *n += 1,
                None => *unnamed.entry(b.class).or_default() += 1,
            }
        }
        l.classes = (0..).zip(named).chain(unnamed).collect();
        l
    }
}

fn class_bars<S: AsRef<str>>(c: &mut Canvas, labels: &Labels, names: &[S], dataset: &str) {
    let mut bars = labels.classes.clone();
    let total = bars.len();
    if total > MAX_BARS {
        bars.sort_by_key(|&(class, n)| (std::cmp::Reverse(n), class));
        bars.truncate(MAX_BARS);
        bars.sort_unstable();
    }
    let area = Rect::new(100, 56, PANEL.0 - 24, PANEL.1 - 124);
    let highest = bars.iter().map(|b| b.1).max().unwrap_or(0);
    let plot = Plot::new(area, Axis::unit().hidden(), Axis::count(highest));
    let title = if total > MAX_BARS {
        format!("Boxes in {MAX_BARS} of {total} classes")
    } else {
        "Boxes per class".into()
    };
    heading(c, area.x0, 20, &title, dataset, Some(area.x1));
    plot.frame(c);
    if bars.is_empty() {
        plot.message(c, "no classes");
        return;
    }
    let slot = f64::from(area.width()) / bars.len() as f64;
    let width = ((slot * 0.7) as i32).clamp(2, 48);
    let font = if slot >= 14.0 { Font::Regular } else { Font::Small };
    let label = TextStyle::new(font, LABEL);
    for (i, &(class, n)) in bars.iter().enumerate() {
        let middle = area.x0 + ((i as f64 + 0.5) * slot).round() as i32;
        let top = plot.at(0.0, n as f64).1.round() as i32;
        // A class with few boxes still shows that it has some.
        let top = if n > 0 { top.min(area.y1 - 1) } else { area.y1 };
        let bar = Rect::new(middle - width / 2, top, middle - width / 2 + width, area.y1);
        c.fill_rect(bar, class_color(class));
        c.stroke_rect(bar, 1, INK, 0.22);
        if slot >= 34.0 {
            let style = TextStyle::new(Font::Regular, INK_SOFT).align(Align::Middle);
            c.text(middle, top - 14, &short_count(n), style);
        }
        let name = class_name(names, class);
        if f64::from(font.width(&name, false)) <= slot - 6.0 {
            c.text(middle, area.y1 + 8, &name, label.align(Align::Middle));
        } else {
            let name = font.fit(&name, false, 108);
            c.text_up(middle - font.cap_height() / 2, area.y1 + 8, &name, label.align(Align::End));
        }
    }
}

fn outlines<B: AsRef<[BBox]>>(c: &mut Canvas, images: &[B], boxes: u64) {
    let (x, y) = (PANEL.0 + 100, 56);
    let area = Rect::new(x, y, x + SIDE, y + SIDE);
    let step = (boxes as usize).div_ceil(MAX_OUTLINES).max(1);
    let shown = (boxes as usize).div_ceil(step);
    let note =
        if step > 1 { format!("{} of {}", grouped(shown as u64), grouped(boxes)) } else { grouped(boxes) };
    heading(c, area.x0, y - 36, "Box shapes, centered", &note, Some(area.x1));
    // The square is the whole image.
    c.stroke_rect(area, 1, AXIS, 1.0);
    if boxes == 0 {
        Plot::new(area, Axis::unit(), Axis::unit()).message(c, "no boxes");
        return;
    }
    // Large outlines first, so they do not cover the small ones.
    let mut sample: Vec<&BBox> = valid(images).step_by(step).collect();
    sample.sort_by(|a, b| b.area().total_cmp(&a.area()));
    let alpha = (60.0 / sample.len() as f32).clamp(0.25, 0.9);
    for b in sample {
        let half = |v: f32| (v.min(1.0) * SIDE as f32 * 0.5).round().max(1.0) as i32;
        let (w, h) = (half(b.w), half(b.h));
        let (mx, my) = ((area.x0 + area.x1) / 2, (area.y0 + area.y1) / 2);
        c.stroke_rect(Rect::new(mx - w, my - h, mx + w, my + h), 1, class_stroke(b.class), alpha);
    }
}

/// Box counts on a [`BINS`] by [`BINS`] grid.
struct Bins(Vec<u64>);

impl Bins {
    crate::short_fns!(
        fn new() -> Self => Bins(vec![0; BINS * BINS]);
        fn add(&mut self, x: f64, y: f64) => { let bin = |v: f64| ((v * BINS as f64) as usize).min(BINS - 1); self.0[bin(y) * BINS + bin(x)] += 1; } => "Counts a point in `0..=1` by `0..=1`; one outside goes to the nearest bin.";
    );

    fn draw(&self, c: &mut Canvas, plot: &Plot, title: &str) {
        let (a, highest) = (plot.area, self.0.iter().copied().max().unwrap_or(0));
        let note = match highest {
            0 => String::new(),
            n => format!("darkest: {}", counted(n, "box", "boxes")),
        };
        heading(c, a.x0, a.y0 - 36, title, &note, Some(a.x1));
        plot.frame(c);
        if highest == 0 {
            plot.message(c, "no boxes");
            return;
        }
        let bin = SIDE / BINS as i32;
        for (i, &n) in self.0.iter().enumerate().filter(|b| *b.1 > 0) {
            let (column, row) = ((i % BINS) as i32, (i / BINS) as i32);
            let row = if plot.y_down { row } else { BINS as i32 - 1 - row };
            let (x, y) = (a.x0 + column * bin, a.y0 + row * bin);
            // The square root keeps bins with few boxes apart from empty ones.
            let shade = 0.12 + 0.88 * (n as f64 / highest as f64).sqrt() as f32;
            c.fill_rect(Rect::new(x, y, x + bin, y + bin), heat(shade));
        }
    }
}
