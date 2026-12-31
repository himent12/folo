//! Line charts: losses and metrics per epoch, precision-recall curves and F1 against confidence.

use std::collections::BTreeMap;

use folo_data::Image;

use super::axes::{Axis, Plot, counted, heading, value};
use super::canvas::{Align, Canvas, Rect, Stroke, TextStyle};
use super::font::Font;
use super::palette::{
    AXIS, BOX_LOSS, CLS_LOSS, CONTEXT, DFL_LOSS, INK, INK_SOFT, Rgb, SKY, SURFACE, class_stroke,
};
use super::{EpochRecord, class_name};
use crate::metrics::{ClassReport, CurveSet, EvalReport};

/// Classes named in the legend of a curve plot; the others are thin grey lines.
const NAMED_CLASSES: usize = 10;

const PANEL: (i32, i32) = (420, 340);
/// Up to this many epochs, every epoch gets a dot.
const MAX_DOTS: usize = 30;

/// A panel of the training results.
struct Series {
    title: &'static str,
    color: Rgb,
    width: f32,
    loss: bool,
    get: fn(&EpochRecord) -> f32,
}

const RESULTS: [Series; 8] = {
    const fn loss(title: &'static str, color: Rgb, width: f32, get: fn(&EpochRecord) -> f32) -> Series {
        Series { title, color, width, loss: true, get }
    }
    const fn metric(title: &'static str, get: fn(&EpochRecord) -> f32) -> Series {
        Series { title, color: SKY, width: 2.0, loss: false, get }
    }
    [
        loss("train/box loss", BOX_LOSS, 2.0, |e| e.train_loss.box_),
        loss("train/cls loss", CLS_LOSS, 2.0, |e| e.train_loss.cls),
        loss("train/dfl loss", DFL_LOSS, 2.0, |e| e.train_loss.dfl),
        loss("train/total loss", INK, 2.5, |e| e.train_loss.total),
        metric("val/precision", |e| e.precision),
        metric("val/recall", |e| e.recall),
        metric("val/mAP@50", |e| e.map50),
        metric("val/mAP@50-95", |e| e.map50_95),
    ]
};

/// Training losses and validation metrics over the epochs of a run (`results.png`): four panels of each, with the
/// lowest loss and the highest metric marked. Values that are not finite leave a gap. When an epoch appears more
/// than once, as after a resume, the last record counts.
pub fn plot_training_results(epochs: &[EpochRecord]) -> Image {
    let by_epoch: BTreeMap<u32, &EpochRecord> = epochs.iter().map(|e| (e.epoch, e)).collect();
    let mut c = Canvas::new(4 * PANEL.0 as u32, 2 * PANEL.1 as u32, SURFACE);
    for (i, series) in (0..).zip(&RESULTS) {
        results_panel(&mut c, (i % 4 * PANEL.0, i / 4 * PANEL.1), series, &by_epoch);
    }
    c.into_image()
}

fn results_panel(c: &mut Canvas, (x, y): (i32, i32), series: &Series, epochs: &BTreeMap<u32, &EpochRecord>) {
    let points: Vec<(u32, f32)> = epochs.iter().map(|(&n, e)| (n, (series.get)(e))).collect();
    let finite = || points.iter().filter(|p| p.1.is_finite());
    // The first epoch that reached the best value.
    let best = finite().copied().reduce(|best, p| {
        let better = if series.loss { p.1 < best.1 } else { p.1 > best.1 };
        if better { p } else { best }
    });
    let area = Rect::new(x + 64, y + 52, x + PANEL.0 - 20, y + PANEL.1 - 44);
    let (lo, hi) = finite().fold((f64::INFINITY, f64::NEG_INFINITY), |(lo, hi), p| {
        (lo.min(f64::from(p.1)), hi.max(f64::from(p.1)))
    });
    let y_axis = match (series.loss, lo <= hi) {
        (true, true) => Axis::around(lo, hi, 4),
        (false, true) => Axis::share(hi),
        (_, false) => Axis::unit(),
    };
    let first = points.first().map_or(0, |p| p.0);
    let plot = Plot::new(area, Axis::whole(first, points.last().map_or(first, |p| p.0), 6), y_axis);
    let Some(best) = best else {
        heading(c, x + 20, y + 16, series.title, "", None);
        plot.unlabeled().frame(c);
        plot.message(c, if points.is_empty() { "no epochs yet" } else { "no finite values" });
        return;
    };
    let note = format!("{} {} @ {}", if series.loss { "min" } else { "max" }, value(best.1), best.0);
    heading(c, x + 20, y + 16, series.title, &note, Some(area.x1));
    plot.frame(c);
    c.text(area.x1, area.y1 + 26, "epoch", TextStyle::new(Font::Regular, INK_SOFT).align(Align::End));
    let line: Vec<(f64, f64)> = points.iter().map(|&(n, v)| (f64::from(n), f64::from(v))).collect();
    if points.len() <= MAX_DOTS {
        for &(n, v) in &line {
            plot.dot(c, n, v, 3.0, series.color);
        }
    }
    plot.curves(c, &[line], Stroke::solid(series.color, series.width));
    plot.ring(c, f64::from(best.0), f64::from(best.1));
}

/// Precision against recall at IoU 0.5 (`PR_curve.png`): the mean over classes in ink, the classes with the most
/// ground-truth boxes in their class colour with their AP@50, and every other class as a thin grey line.
pub fn plot_pr_curve<S: AsRef<str>>(report: &EvalReport, class_names: &[S]) -> Image {
    let curves = &report.curves;
    let chart = CurveChart {
        title: "Precision-recall",
        axes: ("Recall", "Precision"),
        value: "AP@50",
        x: &curves.recall,
        y: |set| &set.pr,
        per_class: |class| class.map50,
        all: report.map50,
    };
    let (c, _) = chart.draw(report, class_names, &[]);
    c.into_image()
}

/// F1 against the confidence threshold at IoU 0.5 (`F1_curve.png`), with the threshold that maximises the mean F1
/// marked. Classes are drawn as in [`plot_pr_curve`], with their F1 at that threshold.
pub fn plot_f1_curve<S: AsRef<str>>(report: &EvalReport, class_names: &[S]) -> Image {
    let curves = &report.curves;
    let chart = CurveChart {
        title: "F1 by confidence",
        axes: ("Confidence", "F1"),
        value: "F1",
        x: &curves.confidence,
        y: |set| &set.f1,
        per_class: |class| class.f1,
        all: report.f1,
    };
    let best = (f64::from(report.best_conf), f64::from(report.f1));
    let known = !report.per_class.is_empty() && [best.0, best.1].iter().all(|v| (0.0..=1.0).contains(v));
    // The curve is stored every 0.01 and the best threshold on a finer grid, so the curve gets that point too.
    let extra = known.then_some(best);
    let (mut c, plot) = chart.draw(report, class_names, extra.as_slice());
    if known {
        let (at, a) = (plot.at(best.0, best.1), plot.area);
        let rule = Stroke::dashed(INK_SOFT, 1.5, 6.0, 4.0);
        c.line(a, (at.0, at.1 + 6.0), (at.0, a.y1 as f32), rule);
        plot.ring(&mut c, best.0, best.1);
        let text = format!("best F1 {} at confidence {:.3}", value(report.f1), report.best_conf);
        let style = TextStyle::new(Font::Regular, INK);
        let (w, x, y) = (style.font.width(&text, false), at.0 as i32, a.y1 - 28);
        // Beside the rule, on the side with room.
        let x = if x + 12 + w + 8 <= a.x1 { x + 12 } else { x - 12 - w };
        let tag = Rect::new(x - 6, y - 6, x + w + 6, y + 15);
        c.fill_rect(tag, SURFACE);
        c.stroke_rect(tag, 1, AXIS, 1.0);
        c.text(x, y, &text, style);
    }
    c.into_image()
}

/// One curve per class and their mean, with a legend.
struct CurveChart<'a> {
    title: &'a str,
    axes: (&'a str, &'a str),
    /// What the legend's numbers are.
    value: &'a str,
    x: &'a [f32],
    y: fn(&CurveSet) -> &[f32],
    per_class: fn(&ClassReport) -> f32,
    all: f32,
}

impl CurveChart<'_> {
    /// Draws everything. `extra` points join the mean curve.
    fn draw<S: AsRef<str>>(
        &self,
        report: &EvalReport,
        class_names: &[S],
        extra: &[(f64, f64)],
    ) -> (Canvas, Plot) {
        const SIZE: (i32, i32) = (1160, 720);
        const LEGEND: (i32, i32) = (870, SIZE.0 - 24);
        let mut c = Canvas::new(SIZE.0 as u32, SIZE.1 as u32, SURFACE);
        let area = Rect::new(84, 56, LEGEND.0 - 32, SIZE.1 - 64);
        let plot = Plot::new(area, Axis::unit(), Axis::unit());
        let note = format!(
            "IoU 0.50, {} in {}",
            counted(report.num_truths, "box", "boxes"),
            counted(report.num_images, "image", "images")
        );
        heading(&mut c, area.x0, 20, self.title, &note, None);
        plot.frame(&mut c);
        plot.axis_titles(&mut c, self.axes.0, self.axes.1);
        if report.per_class.is_empty() {
            plot.message(&mut c, "no ground-truth boxes to score");
            return (c, plot);
        }

        let curve = |set: &CurveSet| -> Vec<(f64, f64)> {
            self.x.iter().zip((self.y)(set)).map(|(&x, &y)| (f64::from(x), f64::from(y))).collect()
        };
        let named = named_classes(report);
        let mut sets: BTreeMap<u32, Vec<(f64, f64)>> =
            report.curves.per_class.iter().filter_map(|s| Some((s.class?, curve(s)))).collect();
        let mut keys = vec![];
        for (class, stroke) in named {
            keys.push((class, stroke, sets.remove(&class).unwrap_or_default()));
        }
        let others: Vec<_> = sets.into_values().collect();
        plot.curves(&mut c, &others, Stroke::solid(CONTEXT, 1.0));
        for (_, stroke, line) in &keys {
            plot.curves(&mut c, std::slice::from_ref(line), *stroke);
        }
        let mean_stroke = Stroke::solid(INK, 3.5);
        let mut mean = curve(&report.curves.all);
        mean.extend_from_slice(extra);
        mean.sort_by(|a, b| a.0.total_cmp(&b.0));
        plot.curves(&mut c, &[mean], mean_stroke);

        let mut legend = Legend { y: area.y0, x: LEGEND };
        legend.header(&mut c, "Class", self.value);
        legend.row(&mut c, Some(mean_stroke), "all classes", &value(self.all), true);
        for (class, stroke, _) in &keys {
            let score = report.per_class.iter().find(|p| p.class == *class).map(self.per_class);
            let name = class_name(class_names, *class);
            legend.row(&mut c, Some(*stroke), &name, &score.map(value).unwrap_or_default(), false);
        }
        if !others.is_empty() {
            let text = counted(others.len() as u64, "other class", "other classes");
            legend.row(&mut c, Some(Stroke::solid(CONTEXT, 1.0)), &text, "", false);
            let rule = format!("(top {NAMED_CLASSES} by box count)");
            legend.row(&mut c, None, &rule, "", false);
        }
        (c, plot)
    }
}

/// The classes with the most ground-truth boxes, in class order, and how each is drawn. Classes 0 to 7 of the
/// 16-colour palette are solid and 8 to 15 dashed; a class whose colour is taken is dotted.
fn named_classes(report: &EvalReport) -> Vec<(u32, Stroke)> {
    let mut classes: Vec<_> =
        report.per_class.iter().map(|c| (std::cmp::Reverse(c.truths), c.class)).collect();
    classes.sort_unstable();
    classes.truncate(NAMED_CLASSES);
    let mut classes: Vec<u32> = classes.into_iter().map(|c| c.1).collect();
    classes.sort_unstable();
    let mut taken = [false; 16];
    let stroke = |class: u32| {
        let (color, slot) = (class_stroke(class), class as usize % 16);
        match (std::mem::replace(&mut taken[slot], true), slot) {
            (true, _) => Stroke::dashed(color, 2.0, 2.0, 4.0),
            (false, 8..) => Stroke::dashed(color, 2.0, 9.0, 4.0),
            (false, _) => Stroke::solid(color, 2.0),
        }
    };
    let strokes: Vec<Stroke> = classes.iter().copied().map(stroke).collect();
    classes.into_iter().zip(strokes).collect()
}

/// A column of line samples, names and right-aligned numbers.
struct Legend {
    y: i32,
    x: (i32, i32),
}

impl Legend {
    const NAME: i32 = 40;

    fn header(&mut self, c: &mut Canvas, name: &str, value: &str) {
        let style = TextStyle::new(Font::Regular, INK_SOFT);
        c.text(self.x.0 + Self::NAME, self.y, name, style);
        c.text(self.x.1, self.y, value, style.align(Align::End));
        c.fill_rect(Rect::new(self.x.0, self.y + 16, self.x.1, self.y + 17), AXIS);
        self.y += 28;
    }

    fn row(&mut self, c: &mut Canvas, key: Option<Stroke>, name: &str, value: &str, strong: bool) {
        let (x0, x1) = self.x;
        if let Some(stroke) = key {
            let y = self.y as f32 + 4.5;
            c.line(c.bounds(), (x0 as f32 + 2.0, y), (x0 as f32 + 28.0, y), stroke);
        }
        let style =
            TextStyle { bold: strong, ..TextStyle::new(Font::Regular, if strong { INK } else { INK_SOFT }) };
        let taken = c.text(x1, self.y, value, TextStyle { color: INK, ..style }.align(Align::End));
        let room = x1 - x0 - Self::NAME - taken - 10;
        c.text(x0 + Self::NAME, self.y, &style.font.fit(name, strong, room), style);
        self.y += 24;
    }
}
