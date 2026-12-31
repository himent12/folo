//! The confusion matrix as a heatmap.

use folo_data::Image;

use super::axes::{Axis, grouped, heading, short_count};
use super::canvas::{Align, Canvas, Rect, TextStyle};
use super::class_name;
use super::font::Font;
use super::palette::{INK_SOFT, LABEL, SURFACE, heat, ink_on};
use crate::metrics::{ConfusionMatrix, EvalReport};

/// Most class rows drawn, the one that sums the rest included.
const MAX_CLASSES: usize = 40;
/// Side of the grid the cells share, and the limits of a cell's own side.
const GRID_SIDE: i32 = 1080;
const CELL: (i32, i32) = (26, 96);
/// Longest class label in pixels.
const MAX_LABEL: i32 = 170;

/// Predicted against true classes (`confusion_matrix.png`), with background as the last row and column: detections
/// that match nothing and objects that were missed. `normalized` shows each cell as a share of its true class
/// (its column) instead of a count (`confusion_matrix_normalized.png`).
///
/// With more than 40 classes, the 39 with the most true boxes are shown and the others are summed as `other`. A note
/// then says how much of the diagonal cell of `other` is correct, since it also holds mix-ups between those classes.
///
/// A matrix without a cell for every pair of classes, or with counts whose sum does not fit in 64 bits, comes from a
/// damaged file. It is not drawn: the image says so.
pub fn plot_confusion_matrix<S: AsRef<str>>(
    report: &EvalReport,
    class_names: &[S],
    normalized: bool,
) -> Image {
    let title = if normalized { "Confusion matrix, share of true class" } else { "Confusion matrix, counts" };
    let Some(m) = Grid::new(&report.confusion, class_names) else {
        let mut c = Canvas::new(640, 120, SURFACE);
        heading(&mut c, 24, 18, title, "", None);
        let nc = report.confusion.num_classes;
        let text =
            format!("The matrix of {nc} classes is damaged: it lacks cells, or its counts are too large.");
        c.text(24, 60, &Font::Regular.fit(&text, false, 592), TextStyle::new(Font::Regular, INK_SOFT));
        return c.into_image();
    };
    let n = m.labels.len() as i32;
    let cell = (GRID_SIDE / n).clamp(CELL.0, CELL.1);
    let font = Font::Regular;
    let labels: Vec<_> = m.labels.iter().map(|l| font.fit(l, false, MAX_LABEL)).collect();
    let label_width = labels.iter().map(|l| font.width(l, false)).max().unwrap_or(0);
    let upright = label_width <= cell - 6;

    let (left, top) = (52 + label_width, 64);
    let grid = Rect::new(left, top, left + n * cell, top + n * cell);
    let below = if upright { 30 } else { label_width + 20 };
    let foot = grid.y1 + below + 32;
    let width = (grid.x1 + 96).max(640);
    let mut c = Canvas::new(width as u32, (foot + if m.other.is_some() { 24 } else { 0 }) as u32, SURFACE);
    let scale = if normalized { "" } else { ", square-root color scale" };
    let note = format!("confidence > {:.2}, IoU > {:.2}{scale}", report.confusion.conf, report.confusion.iou);
    heading(&mut c, 24, 18, title, "", None);
    let soft = TextStyle::new(font, INK_SOFT);
    c.text(24, 38, &note, soft);

    let columns: Vec<u64> = (0..m.size()).map(|t| (0..m.size()).map(|p| m.at(p, t)).sum()).collect();
    let highest = m.highest();
    // Counts often span several orders of magnitude. A square root keeps the small ones visible.
    let shade = |v: u64, total: u64| -> f32 {
        let share = v as f64 / total.max(1) as f64;
        (if normalized { share } else { (v as f64 / highest.max(1) as f64).sqrt().min(1.0) }) as f32
    };
    for (p, y) in (0..m.size()).zip((grid.y0..).step_by(cell as usize)) {
        for (t, x) in (0..m.size()).zip((grid.x0..).step_by(cell as usize)) {
            let (v, fill) = (m.at(p, t), heat(shade(m.at(p, t), columns[t])));
            // One pixel of background separates the cells.
            let fill = if v == 0 { heat(0.0) } else { fill };
            c.fill_rect(Rect::new(x, y, x + cell - 1, y + cell - 1), fill);
            let text = if normalized { percent(v, columns[t], cell) } else { count(v, cell) };
            let font = if cell >= 48 { Font::Regular } else { Font::Small };
            let style = TextStyle::new(font, ink_on(fill)).align(Align::Middle);
            c.text(x + cell / 2, y + (cell - font.cap_height()) / 2, &text, style);
        }
    }
    for (i, label) in (0..).zip(&labels) {
        let middle = i * cell + cell / 2;
        let row = TextStyle::new(font, LABEL).align(Align::End);
        c.text(grid.x0 - 8, grid.y0 + middle - 5, label, row);
        if upright {
            c.text(grid.x0 + middle, grid.y1 + 8, label, row.align(Align::Middle));
        } else {
            c.text_up(grid.x0 + middle - 5, grid.y1 + 8, label, row);
        }
    }
    c.text((grid.x0 + grid.x1) / 2, grid.y1 + below, "True class", soft.align(Align::Middle));
    c.text_up(20, (grid.y0 + grid.y1) / 2, "Predicted class", soft.align(Align::Middle));
    if let Some(other) = &m.other {
        let text = format!(
            "\"other\" sums the {} classes with the fewest true boxes. Of its {} diagonal matches, {} are correct.",
            other.classes,
            grouped(other.correct + other.mixed_up),
            grouped(other.correct)
        );
        let text = if normalized { text } else { text + " Its colors stop at the end of the scale." };
        c.text(24, foot, &font.fit(&text, false, width - 48), soft);
    }
    color_scale(&mut c, grid, normalized, highest);
    c.into_image()
}

/// The ramp beside the grid with the values it stands for.
fn color_scale(c: &mut Canvas, grid: Rect, normalized: bool, highest: u64) {
    let height = grid.height().min(320);
    let bar = Rect::new(grid.x1 + 20, grid.y0, grid.x1 + 34, grid.y0 + height);
    for y in bar.y0..bar.y1 {
        let t = (bar.y1 - 1 - y) as f32 / (height - 1).max(1) as f32;
        c.fill_rect(Rect::new(bar.x0, y, bar.x1, y + 1), heat(t));
    }
    let axis = if normalized { Axis::unit() } else { Axis::count(highest) };
    let mut above = i32::MAX;
    for v in axis.ticks() {
        let share = if normalized { v } else { v / highest.max(1) as f64 };
        if share > 1.0 {
            continue;
        }
        let at = if normalized { share } else { share.sqrt() };
        let y = bar.y1 - 1 - (at * f64::from(height - 1)).round() as i32;
        // On a short bar, skip the labels that would touch the one below.
        if above - y < 14 {
            continue;
        }
        above = y;
        let label = if normalized { format!("{:.0}%", v * 100.0) } else { axis.label(v) };
        c.text(bar.x1 + 8, y - 4, &label, TextStyle::new(Font::Regular, LABEL));
    }
}

/// `83%`, with a decimal where there is room. Empty under half a percent, like a cell without boxes.
fn percent(v: u64, total: u64, cell: i32) -> String {
    let share = v as f64 / total.max(1) as f64 * 100.0;
    match share {
        s if s < 0.5 => String::new(),
        s if cell >= 48 && s < 99.95 => format!("{s:.1}%"),
        s => format!("{s:.0}%"),
    }
}

fn count(v: u64, cell: i32) -> String {
    match v {
        0 => String::new(),
        v if cell >= 72 && v < 10_000_000 => grouped(v),
        v => short_count(v),
    }
}

/// The matrix as drawn: at most [`MAX_CLASSES`] classes, then background.
struct Grid {
    labels: Vec<String>,
    /// `size * size` counts, predicted class by true class.
    cells: Vec<u64>,
    other: Option<Other>,
}

/// What the `other` class sums.
struct Other {
    classes: usize,
    correct: u64,
    mixed_up: u64,
}

impl Grid {
    /// `None` when the matrix does not have the size it says or its counts are too large to add up, as a report read
    /// from a file may.
    fn new<S: AsRef<str>>(m: &ConfusionMatrix, names: &[S]) -> Option<Self> {
        let nc = m.num_classes;
        if m.matrix.len().checked_sub(1) != Some(nc) || m.matrix.iter().any(|row| row.len() != nc + 1) {
            return None;
        }
        // Every sum taken later is a part of this one, so none can overflow.
        m.matrix.iter().flatten().try_fold(0u64, |sum, &v| sum.checked_add(v))?;
        let shown = if nc > MAX_CLASSES { MAX_CLASSES - 1 } else { nc };
        let mut classes: Vec<usize> = (0..nc).collect();
        if shown < nc {
            let mut boxes = vec![0u64; nc];
            // The last column, background, has no entry in `boxes`.
            for row in &m.matrix {
                boxes.iter_mut().zip(row).for_each(|(b, v)| *b += v);
            }
            classes.sort_by_key(|&t| std::cmp::Reverse(boxes[t]));
            classes.truncate(shown);
            classes.sort_unstable();
        }
        let mut labels: Vec<String> =
            classes.iter().map(|&i| class_name(names, i as u32).into_owned()).collect();
        // The row of every class: its own, or the one for the rest.
        let mut slot = vec![shown; nc];
        classes.iter().enumerate().for_each(|(row, &class)| slot[class] = row);
        let mut other = (shown < nc).then_some(Other { classes: nc - shown, correct: 0, mixed_up: 0 });
        labels.extend(other.is_some().then(|| "other".to_string()));
        slot.push(labels.len());
        labels.push("background".into());

        let size = labels.len();
        let mut cells = vec![0u64; size * size];
        for (p, &row) in slot.iter().enumerate() {
            for (t, &column) in slot.iter().enumerate() {
                let v = m.matrix[p][t];
                cells[row * size + column] += v;
                if let Some(o) = other.as_mut().filter(|_| row == shown && column == shown) {
                    *(if p == t { &mut o.correct } else { &mut o.mixed_up }) += v;
                }
            }
        }
        Some(Grid { labels, cells, other })
    }

    fn size(&self) -> usize {
        self.labels.len()
    }

    fn at(&self, predicted: usize, truth: usize) -> u64 {
        self.cells[predicted * self.size() + truth]
    }

    /// The largest count, which sets the colours. The sums in `other` would make every single class pale, so they
    /// count only when nothing else does.
    fn highest(&self) -> u64 {
        let n = self.size();
        // `other` is the row and column before the background.
        let summed = |i: usize| self.other.is_some() && (i / n == n - 2 || i % n == n - 2);
        let largest =
            |sums: bool| (0..n * n).filter(|&i| sums || !summed(i)).map(|i| self.cells[i]).max().unwrap_or(0);
        match largest(false) {
            0 => largest(true),
            v => v,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn matrix(nc: usize, at: impl Fn(usize, usize) -> u64) -> ConfusionMatrix {
        let matrix = (0..=nc).map(|p| (0..=nc).map(|t| at(p, t)).collect()).collect();
        ConfusionMatrix { num_classes: nc, conf: 0.25, iou: 0.45, matrix }
    }

    #[test]
    fn many_classes_are_summed_without_losing_a_box() {
        const NC: usize = 80;
        let names: Vec<String> = (0..NC).map(|i| format!("c{i}")).collect();
        // Odd classes have the most true boxes. Every class is sometimes taken for the next one, and missed once.
        let m = matrix(NC, |p, t| match (p, t) {
            (NC, NC) => 0,
            (NC, _) => 1,
            (_, NC) => 2,
            _ if p == t => 10 + 100 * (t as u64 % 2),
            _ if p == t + 1 => 3,
            _ => 0,
        });
        let g = Grid::new(&m, &names).unwrap();
        assert_eq!(g.size(), MAX_CLASSES + 1);
        assert_eq!(&g.labels[..2], ["c1", "c3"]);
        assert_eq!(&g.labels[39..], ["other", "background"]);
        assert_eq!(g.cells.iter().sum::<u64>(), m.matrix.iter().flatten().sum::<u64>());
        // Shown classes keep their own counts.
        assert_eq!((g.at(0, 0), g.at(1, 1), g.at(40, 0), g.at(0, 40)), (110, 110, 1, 2));
        // The rest: 40 even classes and class 79, which has only class 78 before it in the group.
        let other = g.other.as_ref().unwrap();
        assert_eq!((other.classes, other.correct, other.mixed_up), (41, 40 * 10 + 110, 3));
        assert_eq!(g.at(39, 39), other.correct + other.mixed_up);
        assert_eq!((g.at(40, 39), g.at(39, 40)), (41, 82));
        // The colours follow the largest single class, not the sum.
        assert_eq!((g.highest(), g.at(39, 39) > 110), (110, true));
        let rest = matrix(NC, |p, t| if (p, t) == (79, NC) { 7 } else { 0 });
        assert_eq!(Grid::new(&rest, &names).unwrap().highest(), 7);

        let m = matrix(MAX_CLASSES, |_, _| 1);
        assert!(Grid::new(&m, &names).unwrap().other.is_none());
    }

    #[test]
    fn a_damaged_matrix_is_not_drawn() {
        let good = matrix(2, |p, t| (10 * p + t) as u64);
        let g = Grid::new(&good, &["a"]).unwrap();
        assert_eq!(g.labels, ["a", "class 1", "background"]);
        assert_eq!(g.cells, [0, 1, 2, 10, 11, 12, 20, 21, 22]);
        // Fewer or more rows, a short row, no rows, a class count that would not fit in memory, and counts that
        // overflow in one column and only over the whole matrix.
        let damage: [fn(&mut ConfusionMatrix); 8] = [
            |m| m.matrix.truncate(2),
            |m| m.matrix.push(vec![0; 3]),
            |m| m.matrix[1].truncate(2),
            |m| m.matrix.clear(),
            |m| m.num_classes = 1,
            |m| m.num_classes = usize::MAX,
            |m| m.matrix[0][0] = u64::MAX,
            |m| (m.matrix[0][0], m.matrix[1][1]) = (u64::MAX / 2, u64::MAX / 2 + 1),
        ];
        for (i, damage) in damage.iter().enumerate() {
            let mut m = good.clone();
            damage(&mut m);
            assert!(Grid::new(&m, &["a"]).is_none(), "damage {i}");
            let report = EvalReport { confusion: m, ..crate::metrics::Evaluator::new(2).compute() };
            let img = plot_confusion_matrix(&report, &["a"], false);
            assert_eq!((img.width, img.height), (640, 120), "damage {i}");
        }
        // The largest counts that do add up are drawn, also when classes are summed.
        for nc in [1, 80] {
            let most = matrix(nc, |p, t| if p == t && p >= nc - 1 { u64::MAX / 2 } else { 0 });
            let report = EvalReport { confusion: most, ..crate::metrics::Evaluator::new(nc).compute() };
            for normalized in [false, true] {
                assert!(plot_confusion_matrix(&report, &["a"], normalized).height > 120);
            }
        }
    }

    #[test]
    fn cell_texts_fit_their_cell() {
        assert_eq!(
            (percent(0, 0, 96), percent(1, 1000, 26), percent(1, 3, 26)),
            ("".into(), "".into(), "33%".into())
        );
        assert_eq!((percent(1, 3, 96), percent(9, 9, 96)), ("33.3%".into(), "100%".into()));
        for v in [0, 7, 9_999, 10_000, 999_999, 1_234_567, 999_999_999] {
            for cell in [26, 47, 48, 71, 72, 96] {
                let font = if cell >= 48 { Font::Regular } else { Font::Small };
                for text in [count(v, cell), percent(v, v + 1, cell)] {
                    assert!(font.width(&text, false) < cell, "{text} in {cell} pixels");
                }
            }
        }
    }
}
