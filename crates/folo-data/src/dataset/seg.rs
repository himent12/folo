//! Instance segmentation labels: YOLO polygon lines, exact polygon rasterisation and packed binary masks.
//!
//! A label line is `class x1 y1 x2 y2 ... xk yk` with at least three vertices, normalised to the image. An object of
//! several parts is one polygon whose parts are joined by bridges, as YOLO exporters write it.

use super::task::{self, LoadedTask, TaskBatch, TaskEntry, TaskLabel, TaskLine, TaskSample};
use crate::bbox::BBox;
use crate::error::Result;
use crate::letterbox::Letterbox;
use std::fmt::Write as _;
use std::path::Path;

pub use crate::synthetic::polygons::{SyntheticSegDataset, generate_seg, write_seg_yolo};

/// A segmentation image with its polygons.
pub type SegSample = TaskSample<SegLabel>;
/// A batch of segmentation images.
pub type SegBatch = TaskBatch<SegLabel>;
/// One image file with its polygons.
pub type SegEntry = TaskEntry<SegLabel>;
/// An opened segmentation dataset.
pub type LoadedSeg = LoadedTask<SegLabel>;

/// A binary mask, one bit per pixel.
#[derive(Clone, PartialEq, Eq)]
pub struct BitMask {
    width: usize,
    height: usize,
    /// Words per row. The bits past `width` in the last word of a row are zero.
    stride: usize,
    words: Vec<u64>,
}

impl std::fmt::Debug for BitMask {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "BitMask({}x{}, {} set)", self.width, self.height, self.count())
    }
}

impl BitMask {
    /// An empty mask of `width x height`.
    pub fn new(width: usize, height: usize) -> Self {
        let stride = width.div_ceil(64);
        let words = vec![0; stride.checked_mul(height).expect("mask dimensions overflow")];
        BitMask { width, height, stride, words }
    }

    /// The pixels of a row-major `width x height` map that are above `threshold`.
    ///
    /// # Panics
    /// If `values` does not have `width * height` elements.
    pub fn from_values(values: &[f32], width: usize, height: usize, threshold: f32) -> Self {
        assert_eq!(values.len(), width * height, "a {width}x{height} mask needs one value per pixel");
        let mut mask = BitMask::new(width, height);
        if width > 0 {
            for (row, words) in values.chunks_exact(width).zip(mask.words.chunks_exact_mut(mask.stride)) {
                for (group, word) in row.chunks(64).zip(words) {
                    *word = group
                        .iter()
                        .enumerate()
                        .fold(0, |bits, (i, &v)| bits | (u64::from(v > threshold) << i));
                }
            }
        }
        mask
    }

    /// Width in pixels.
    pub fn width(&self) -> usize {
        self.width
    }

    /// Height in pixels.
    pub fn height(&self) -> usize {
        self.height
    }

    /// Whether pixel `(x, y)` is set. False outside the mask.
    pub fn get(&self, x: usize, y: usize) -> bool {
        x < self.width && y < self.height && self.words[y * self.stride + x / 64] >> (x % 64) & 1 == 1
    }

    /// Sets the pixels `x0..x1` of row `y`, as far as they are inside the mask.
    pub fn fill_span(&mut self, y: usize, x0: usize, x1: usize) {
        let x1 = x1.min(self.width);
        if y >= self.height || x0 >= x1 {
            return;
        }
        let row = &mut self.words[y * self.stride..][..self.stride];
        let (first, last) = (x0 / 64, (x1 - 1) / 64);
        let (head, tail) = (!0 << (x0 % 64), !0 >> (63 - (x1 - 1) % 64));
        if first == last {
            row[first] |= head & tail;
        } else {
            row[first] |= head;
            row[first + 1..last].fill(!0);
            row[last] |= tail;
        }
    }

    /// Number of set pixels.
    pub fn count(&self) -> u64 {
        self.words.iter().map(|w| u64::from(w.count_ones())).sum()
    }

    /// Number of pixels set in both masks.
    ///
    /// # Panics
    /// If the sizes differ.
    pub fn intersection(&self, other: &BitMask) -> u64 {
        assert_eq!((self.width, self.height), (other.width, other.height), "masks of different sizes");
        self.words.iter().zip(&other.words).map(|(a, b)| u64::from((a & b).count_ones())).sum()
    }

    /// Intersection over union in pixels, 0 when both masks are empty.
    ///
    /// # Panics
    /// If the sizes differ.
    pub fn iou(&self, other: &BitMask) -> f32 {
        let inter = self.intersection(other);
        let union = self.count() + other.count() - inter;
        if union == 0 { 0.0 } else { (inter as f64 / union as f64) as f32 }
    }

    /// The smallest `[x0, y0, x1, y1]` that holds every set pixel, with exclusive ends. `None` for an empty mask.
    pub fn bounds(&self) -> Option<[usize; 4]> {
        let mut b: Option<[usize; 4]> = None;
        for (y, row) in self.words.chunks_exact(self.stride.max(1)).enumerate() {
            let Some(first) = row.iter().position(|&w| w != 0) else { continue };
            let last = row.iter().rposition(|&w| w != 0).expect("the row has a set bit");
            let x0 = first * 64 + row[first].trailing_zeros() as usize;
            let x1 = (last + 1) * 64 - row[last].leading_zeros() as usize;
            b = Some(b.map_or([x0, y, x1, y + 1], |[a, t, c, _]| [a.min(x0), t, c.max(x1), y + 1]));
        }
        b
    }

    /// The mask as row-major `0.0` and `1.0`, appended to `out`.
    pub fn extend_f32(&self, out: &mut Vec<f32>) {
        out.reserve(self.width * self.height);
        for y in 0..self.height {
            let row = &self.words[y * self.stride..][..self.stride];
            out.extend((0..self.width).map(|x| (row[x / 64] >> (x % 64) & 1) as f32));
        }
    }
}

/// The edges `[x0, y0, x1, y1]` of a closed polygon from top to bottom, so that two polygons with a common edge compute
/// the same crossings.
fn edges(points: &[[f32; 2]]) -> impl Iterator<Item = [f64; 4]> + '_ {
    points.iter().zip(points.iter().cycle().skip(1)).map(|(&a, &b)| {
        let (a, b) = if (a[1], a[0]) <= (b[1], b[0]) { (a, b) } else { (b, a) };
        [a[0], a[1], b[0], b[1]].map(f64::from)
    })
}

/// The mask of a polygon given in pixels, by the even-odd rule.
///
/// A pixel is set when its centre is inside the polygon, with left and top edges inside and right and bottom edges
/// outside. Polygons that share an edge therefore cover each pixel along it exactly once. The polygon is closed
/// implicitly and may reach outside the mask. Polygons with fewer than three vertices or a vertex that is not finite
/// give an empty mask.
pub fn rasterize_polygon(points: &[[f32; 2]], width: usize, height: usize) -> BitMask {
    let mut mask = BitMask::new(width, height);
    if points.len() < 3 || width == 0 || height == 0 || !points.iter().flatten().all(|v| v.is_finite()) {
        return mask;
    }
    // The first pixel at or after `v` whose centre is not before it, within `0..=limit`.
    let first_centre = |v: f64, limit: usize| (v - 0.5).ceil().clamp(0.0, limit as f64) as usize;
    let edges = || {
        edges(points).filter_map(|[x0, y0, x1, y1]| {
            let rows = first_centre(y0, height)..first_centre(y1, height);
            (!rows.is_empty()).then_some((rows, x0, y0, (x1 - x0) / (y1 - y0)))
        })
    };
    // Crossings of all rows in one buffer: `starts[y]..starts[y + 1]` are those of row `y`.
    let mut starts = vec![0usize; height + 1];
    for (rows, ..) in edges() {
        rows.for_each(|y| starts[y + 1] += 1);
    }
    for y in 0..height {
        starts[y + 1] += starts[y];
    }
    let mut next = starts.clone();
    let mut crossings = vec![0.0f64; starts[height]];
    for (rows, x0, y0, slope) in edges() {
        for y in rows {
            crossings[next[y]] = x0 + (y as f64 + 0.5 - y0) * slope;
            next[y] += 1;
        }
    }
    for y in 0..height {
        let row = &mut crossings[starts[y]..starts[y + 1]];
        row.sort_unstable_by(f64::total_cmp);
        for &[from, to] in row.as_chunks().0 {
            mask.fill_span(y, first_centre(from, width), first_centre(to, width));
        }
    }
    mask
}

/// The pixels that the outline of a polygon given in pixels passes through: the mask of an object that is too small or
/// too thin for [`rasterize_polygon`]. Parts outside the mask count for the pixels at its border. Polygons without
/// vertices or with one that is not finite give an empty mask.
pub fn trace_polygon(points: &[[f32; 2]], width: usize, height: usize) -> BitMask {
    let mut mask = BitMask::new(width, height);
    if width == 0 || height == 0 || !points.iter().flatten().all(|v| v.is_finite()) {
        return mask;
    }
    let pixel = |v: f64, size: usize| (v.max(0.0) as usize).min(size - 1);
    for [x0, y0, x1, y1] in edges(points) {
        let x_at = |y: f64| if y1 > y0 { x0 + (y - y0) * (x1 - x0) / (y1 - y0) } else { x1 };
        let (first, last) = (pixel(y0, height), pixel(y1, height));
        for y in first..=last {
            // The part of the edge in this row.
            let from = if y == first { x0 } else { x_at(y as f64) };
            let to = if y == last { x1 } else { x_at(y as f64 + 1.0) };
            mask.fill_span(y, pixel(from.min(to), width), pixel(from.max(to), width) + 1);
        }
    }
    mask
}

/// Whether a normalised polygon encloses anything by the even-odd rule. An outline that runs back along itself does
/// not, whatever its shape. Less than a millionth of the image wide counts as nothing, because coordinates are
/// rounded.
fn has_area(points: &[[f32; 2]]) -> bool {
    let mut ys: Vec<f64> = points.iter().map(|p| f64::from(p[1])).collect();
    ys.sort_unstable_by(f64::total_cmp);
    ys.dedup();
    let b = polygon_bbox(0, points);
    let least = 1e-6 * f64::from(b.w.max(b.h));
    let (mut area, mut xs) = (0.0, Vec::new());
    for (&top, &bottom) in ys.iter().zip(&ys[1.min(ys.len())..]) {
        // Edges can cross between two vertices, but not at each of these heights in turn.
        for at in [0.21, 0.5, 0.83] {
            let y = top + (bottom - top) * at;
            xs.clear();
            xs.extend(
                edges(points)
                    .filter(|&[_, y0, _, y1]| y0 <= y && y < y1)
                    .map(|[x0, y0, x1, y1]| x0 + (y - y0) * (x1 - x0) / (y1 - y0)),
            );
            xs.sort_unstable_by(f64::total_cmp);
            area += xs.as_chunks().0.iter().map(|[from, to]| to - from).sum::<f64>() * (bottom - top) / 3.0;
        }
        if area > least {
            return true;
        }
    }
    false
}

/// The part of a normalised polygon inside the image, by Sutherland and Hodgman's algorithm. The parts of a concave
/// polygon that the border cuts apart stay joined along the border, where they enclose no area.
pub fn clip_polygon(points: &[[f32; 2]]) -> Vec<[f32; 2]> {
    let mut poly = points.to_vec();
    for (axis, limit, keep_above) in [(0, 0.0, true), (0, 1.0, false), (1, 0.0, true), (1, 1.0, false)] {
        let inside = |p: &[f32; 2]| if keep_above { p[axis] >= limit } else { p[axis] <= limit };
        let mut out = Vec::with_capacity(poly.len() + 4);
        for (i, b) in poly.iter().enumerate() {
            let a = &poly[(i + poly.len() - 1) % poly.len()];
            if inside(a) != inside(b) {
                let t = (limit - a[axis]) / (b[axis] - a[axis]);
                let mut p = [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t];
                p[axis] = limit;
                out.push(p);
            }
            if inside(b) {
                out.push(*b);
            }
        }
        poly = out;
    }
    poly
}

/// Area enclosed by a simple polygon.
pub fn polygon_area(points: &[[f32; 2]]) -> f32 {
    let twice: f64 = points
        .iter()
        .zip(points.iter().cycle().skip(1))
        .map(|(a, b)| f64::from(a[0]) * f64::from(b[1]) - f64::from(b[0]) * f64::from(a[1]))
        .sum();
    (twice.abs() * 0.5) as f32
}

/// The smallest box around a normalised polygon. Empty for one without vertices.
pub fn polygon_bbox(class: u32, points: &[[f32; 2]]) -> BBox {
    let Some(&first) = points.first() else { return BBox::new(class, 0.0, 0.0, 0.0, 0.0) };
    let b = points.iter().fold([first[0], first[1], first[0], first[1]], |b, p| {
        [b[0].min(p[0]), b[1].min(p[1]), b[2].max(p[0]), b[3].max(p[1])]
    });
    BBox::from_xyxy(class, b)
}

/// The outline of one object.
#[derive(Clone, Debug, PartialEq)]
pub struct SegLabel {
    /// Class index.
    pub class: u32,
    /// Vertices, normalised to the image. The last one is joined to the first.
    pub polygon: Vec<[f32; 2]>,
}

impl SegLabel {
    /// The object's mask on a `width x height` grid that covers the whole image. An object without a pixel centre
    /// inside gets the pixels that its outline passes through ([`trace_polygon`]).
    pub fn mask(&self, width: usize, height: usize) -> BitMask {
        let scaled: Vec<_> =
            self.polygon.iter().map(|p| [p[0] * width as f32, p[1] * height as f32]).collect();
        let mask = rasterize_polygon(&scaled, width, height);
        if mask.count() == 0 { trace_polygon(&scaled, width, height) } else { mask }
    }
}

impl TaskLabel for SegLabel {
    type Layout = ();

    fn class(&self) -> u32 {
        self.class
    }
    fn bbox(&self) -> BBox {
        polygon_bbox(self.class, &self.polygon)
    }
    fn can_flip((): &()) -> bool {
        true
    }
    fn flip_horizontal(&mut self, (): &()) -> Result<()> {
        self.polygon.iter_mut().for_each(|p| p[0] = 1.0 - p[0]);
        Ok(())
    }
    fn letterbox(&mut self, lb: &Letterbox) {
        for p in &mut self.polygon {
            for axis in 0..2 {
                let px = p[axis] * lb.orig[axis] as f32 * lb.ratio[axis] + lb.pad[axis];
                p[axis] = px / lb.out[axis] as f32;
            }
        }
    }
    fn write_line(&self, out: &mut String) {
        let _ = write!(out, "{}", self.class);
        for [x, y] in &self.polygon {
            let _ = write!(out, " {x} {y}");
        }
    }
}

fn parse_line(line: &str, num_classes: Option<usize>) -> Result<TaskLine<SegLabel>, String> {
    let mut tokens = line.split_ascii_whitespace();
    let class = tokens.next().ok_or("empty line")?;
    let values = tokens.clone().count();
    if values == 4 {
        return Err("a box (class cx cy w h) has no outline: segmentation labels need polygons".into());
    }
    if values < 6 || values % 2 == 1 {
        return Err(format!("expected class x1 y1 x2 y2 x3 y3 ..., got {} values", values + 1));
    }
    let class = task::parse_class(class, num_classes)?;
    let (mut polygon, mut clipped) = (Vec::with_capacity(values / 2), false);
    while let (Some(x), Some(y)) = (tokens.next(), tokens.next()) {
        let ((x, moved_x), (y, moved_y)) = (task::parse_coord(x)?, task::parse_coord(y)?);
        clipped |= moved_x || moved_y;
        polygon.push([x, y]);
    }
    let label = SegLabel { class, polygon };
    Ok(if has_area(&label.polygon) { TaskLine::Label { label, clipped } } else { TaskLine::Empty })
}

/// Parses the text of a YOLO segmentation label file into its labels and warnings. A malformed line fails with its
/// 1-based number and what is wrong with it.
pub fn parse_seg_labels(
    text: &str,
    num_classes: Option<usize>,
) -> Result<(Vec<SegLabel>, Vec<String>), (usize, String)> {
    task::parse_text(text, |line| parse_line(line, num_classes))
}

/// Opens a YOLO segmentation dataset: a `data.yaml` or the folder that holds it.
pub fn open_seg(path: impl AsRef<Path>) -> Result<LoadedSeg> {
    task::open_task(path.as_ref(), |_, _| Ok(()), |line, nc, ()| parse_line(line, nc))
}

#[cfg(test)]
mod tests {
    use super::super::task::{TaskDataset, TaskLoaderConfig, collate, epoch_batches};
    use super::*;
    use crate::image::{Image, ImageFormat, write_image};
    use crate::rng::Rng;
    use folo_test_support::TestDir;

    /// Even-odd test of one point against every edge.
    fn inside(points: &[[f32; 2]], x: f64, y: f64) -> bool {
        let mut odd = false;
        for (a, b) in points.iter().zip(points.iter().cycle().skip(1)) {
            let [ax, ay, bx, by] = [a[0], a[1], b[0], b[1]].map(f64::from);
            if (ay <= y) != (by <= y) && x >= ax + (y - ay) * (bx - ax) / (by - ay) {
                odd = !odd;
            }
        }
        odd
    }

    #[test]
    fn rasterizer_matches_a_point_test_at_every_pixel_centre() {
        let mut rng = Rng::new(3);
        for case in 0..60 {
            let (w, h) = (1 + rng.below(150), 1 + rng.below(40));
            let n = 3 + rng.below(9);
            // Random vertices cross themselves and reach outside the mask.
            let points: Vec<[f32; 2]> = (0..n)
                .map(|_| [rng.uniform(-0.3, 1.3) * w as f32, rng.uniform(-0.3, 1.3) * h as f32])
                .collect();
            let mask = rasterize_polygon(&points, w, h);
            for y in 0..h {
                for x in 0..w {
                    let want = inside(&points, x as f64 + 0.5, y as f64 + 0.5);
                    assert_eq!(mask.get(x, y), want, "case {case}: ({x}, {y}) of {w}x{h}");
                }
            }
        }
    }

    #[test]
    fn rasterized_rectangles_are_pixel_exact_and_shared_edges_do_not_overlap() {
        let rect = rasterize_polygon(&[[2.0, 1.0], [70.0, 1.0], [70.0, 4.0], [2.0, 4.0]], 80, 6);
        assert_eq!((rect.count(), rect.bounds()), (68 * 3, Some([2, 1, 70, 4])));
        // Both windings, and centres exactly on the edges: left and top belong to the shape.
        let on_centres = rasterize_polygon(&[[1.5, 1.5], [1.5, 3.5], [4.5, 3.5], [4.5, 1.5]], 8, 8);
        assert_eq!((on_centres.count(), on_centres.bounds()), (3 * 2, Some([1, 1, 4, 3])));

        // A fan of triangles around one point covers its rectangle exactly once.
        let corners = [[0.0, 0.0], [31.0, 0.0], [31.0, 17.0], [0.0, 17.0]];
        let mut covered = 0;
        for i in 0..4 {
            covered += rasterize_polygon(&[[11.3, 7.7], corners[i], corners[(i + 1) % 4]], 31, 17).count();
        }
        assert_eq!(covered, 31 * 17);

        for bad in [&[[0.0, 0.0], [5.0, 5.0]][..], &[[0.0, 0.0], [5.0, f32::NAN], [5.0, 0.0]][..]] {
            assert_eq!(rasterize_polygon(bad, 8, 8).count(), 0);
        }
        assert_eq!(rasterize_polygon(&corners, 0, 9).bounds(), None);
    }

    #[test]
    fn bitmask_operations_match_plain_pixels() {
        let mut rng = Rng::new(8);
        for (w, h) in [(1, 1), (63, 3), (64, 3), (65, 3), (200, 7)] {
            let maps = [0, 1].map(|_| (0..w * h).map(|_| rng.f32()).collect::<Vec<f32>>());
            let [a, b] = [0, 1].map(|i| BitMask::from_values(&maps[i], w, h, 0.5));
            let on = |i: usize, k: usize| maps[i][k] > 0.5;
            let count = |f: &dyn Fn(usize) -> bool| (0..w * h).filter(|&k| f(k)).count() as u64;
            let (inter, union) = (count(&|k| on(0, k) && on(1, k)), count(&|k| on(0, k) || on(1, k)));
            assert_eq!((a.count(), a.intersection(&b)), (count(&|k| on(0, k)), inter));
            let iou = if union == 0 { 0.0 } else { inter as f32 / union as f32 };
            assert!((a.iou(&b) - iou).abs() < 1e-6);
            let mut dense = Vec::new();
            a.extend_f32(&mut dense);
            assert!((0..w * h).all(|k| (dense[k] == 1.0) == on(0, k)));

            let (y, x0) = (rng.below(h), rng.below(w));
            let x1 = x0 + rng.below(w - x0 + 1);
            let mut span = BitMask::new(w, h);
            span.fill_span(y, x0, x1 + 500 * usize::from(x1 == w));
            assert_eq!(span.count(), (x1 - x0) as u64);
            assert_eq!(span.bounds(), (x1 > x0).then_some([x0, y, x1, y + 1]));
        }
        let empty = BitMask::new(5, 5);
        assert_eq!((empty.iou(&empty), empty.bounds()), (0.0, None));
    }

    #[test]
    fn clipping_keeps_the_part_inside_the_image() {
        let star: Vec<[f32; 2]> = (0..10)
            .map(|i| {
                let (s, c) = (i as f32 * std::f32::consts::PI / 5.0).sin_cos();
                let r = if i % 2 == 0 { 0.6 } else { 0.25 };
                [0.8 + r * c, 0.1 + r * s]
            })
            .collect();
        let clipped = clip_polygon(&star);
        assert!(clipped.iter().flatten().all(|v| (0.0..=1.0).contains(v)));
        let mask = |polygon: &[[f32; 2]]| SegLabel { class: 0, polygon: polygon.to_vec() }.mask(160, 160);
        let (a, b) = (mask(&star), mask(&clipped));
        assert!(a.count() > 1000 && a.iou(&b) > 0.999, "{a:?} {b:?}");
        assert!(clip_polygon(&[[1.2, 0.1], [1.5, 0.1], [1.5, 0.4]]).is_empty());
        let square = [[0.1, 0.1], [0.6, 0.1], [0.6, 0.5], [0.1, 0.5]];
        assert_eq!(clip_polygon(&square), square);
        assert!((polygon_area(&square) - 0.2).abs() < 1e-6);
    }

    #[test]
    fn label_text_parses_and_reports_bad_lines() {
        let text = "\u{feff}1 0.1 0.2 0.5 0.2 0.3 0.6\r\n\n0 0.1 0.1 0.4 0.1 0.4 1.005 0.1 0.9\n\
                    1 0.1 0.2 0.5 0.2 0.3 0.6\n0 0.1 0.1 0.2 0.1 0.3 0.1\n";
        let (labels, warnings) = parse_seg_labels(text, Some(2)).unwrap();
        assert_eq!((labels.len(), warnings.len()), (2, 3), "{warnings:?}");
        assert_eq!(labels[0].polygon, [[0.1, 0.2], [0.5, 0.2], [0.3, 0.6]]);
        let b = labels[0].bbox();
        assert_eq!(b.class, 1);
        let want = [0.1, 0.2, 0.5, 0.6];
        assert!(b.xyxy().iter().zip(want).all(|(a, w)| (a - w).abs() < 1e-6), "{b:?}");
        assert_eq!(labels[1].polygon[2], [0.4, 1.0]);
        for (line, part) in [
            ("0 0.5 0.5 0.2 0.2", "need polygons"),
            ("0 0.1 0.1 0.2 0.2 0.3", "got 6 values"),
            ("0 0.1 0.1 0.2 0.2 0.3 0.3 0.4", "got 8 values"),
            ("2 0.1 0.1 0.2 0.2 0.3 0.3", "out of range"),
            ("0.5 0.1 0.1 0.2 0.2 0.3 0.3", "non-negative integer"),
            ("0 0.1 0.1 0.2 nan 0.3 0.3", "not a finite number"),
            ("0 10 10 20 20 30 30", "normalised"),
        ] {
            let (n, message) = parse_seg_labels(&format!("\n{line}\n"), Some(2)).unwrap_err();
            assert!(n == 2 && message.contains(part), "{line}: {message}");
        }
        let mut line = String::new();
        labels[0].write_line(&mut line);
        assert_eq!(parse_seg_labels(&line, None).unwrap().0, labels[..1]);
    }

    #[test]
    fn outlines_without_area_are_dropped_and_others_kept() {
        let parse = |points: &str| parse_seg_labels(&format!("0 {points}"), Some(1)).unwrap();
        for points in [
            "0.1 0.1 0.5 0.5 0.9 0.9",
            "0.1 0.2 0.5 0.4 0.9 0.6",
            "0.3 0.5 0.7 0.5 0.4 0.5",
            // There and back around a corner, and a triangle drawn twice.
            "0.1 0.1 0.9 0.2 0.8 0.9 0.9 0.2",
            "0.2 0.2 0.8 0.2 0.5 0.8 0.2 0.2 0.8 0.2 0.5 0.8",
        ] {
            let (labels, warnings) = parse(points);
            assert_eq!((labels.len(), warnings.len()), (0, 1), "{points}: {warnings:?}");
        }
        // Two squares drawn in opposite directions and joined by a bridge: their signed areas cancel.
        let bridged = "0.1 0.1 0.3 0.1 0.3 0.3 0.1 0.3 0.1 0.1 0.6 0.6 0.6 0.8 0.8 0.8 0.8 0.6 0.6 0.6";
        let bow_tie = "0.1 0.1 0.9 0.9 0.9 0.1 0.1 0.9";
        let sliver = "0.1 0.1 0.9 0.9 0.90001 0.9 0.10001 0.1";
        for points in [bridged, bow_tie, sliver] {
            let (labels, warnings) = parse(points);
            assert_eq!((labels.len(), warnings.len()), (1, 0), "{points}: {warnings:?}");
        }
        let bridged = &parse(bridged).0[0];
        assert!(polygon_area(&bridged.polygon) < 1e-6);
        assert_eq!(bridged.mask(100, 100).count(), 800);
    }

    #[test]
    fn traced_pixels_are_those_the_outline_passes() {
        let mut rng = Rng::new(5);
        for case in 0..20 {
            let (w, h) = (1 + case % 9, 1 + case * 3 % 11);
            let points: Vec<[f32; 2]> =
                (0..3).map(|_| [rng.uniform(0.0, w as f32), rng.uniform(0.0, h as f32)]).collect();
            let traced = trace_polygon(&points, w, h);
            let mut near = BitMask::new(w, h);
            for (a, b) in points.iter().zip(points.iter().cycle().skip(1)) {
                for t in (0..=2000).map(|i| i as f32 / 2000.0) {
                    let [x, y] = [0, 1].map(|i| a[i] + (b[i] - a[i]) * t);
                    let (x0, y0) = (x as usize, y as usize);
                    assert!(traced.get(x0.min(w - 1), y0.min(h - 1)), "{points:?}: {x},{y}");
                    // The next sample can be in a neighbour.
                    let reach = |v: f32| (v - 0.01).max(0.0) as usize..(v + 0.01) as usize + 1;
                    reach(y).for_each(|y| near.fill_span(y, reach(x).start, reach(x).end));
                }
            }
            assert_eq!(traced.intersection(&near), traced.count(), "{points:?}");
        }
        assert_eq!(trace_polygon(&[[-9.0, 1.5], [-5.0, 1.5]], 4, 4).bounds(), Some([0, 1, 1, 2]));
        assert_eq!(trace_polygon(&[[f32::NAN, 1.0]], 4, 4).count(), 0);

        // A tiny object gets its pixel, and a thin one its line, not its whole box.
        let label = |polygon: Vec<[f32; 2]>| SegLabel { class: 0, polygon };
        let tiny = label(vec![[0.51, 0.51], [0.52, 0.51], [0.52, 0.52]]);
        assert_eq!(tiny.mask(10, 10).bounds(), Some([5, 5, 6, 6]));
        let thin = label(vec![[0.1, 0.1003], [0.9, 0.9003], [0.9, 0.9004], [0.1, 0.1004]]).mask(40, 40);
        assert!((32..=66).contains(&thin.count()) && thin.get(20, 20), "{thin:?}");
    }

    #[test]
    fn flips_and_letterboxing_move_the_mask_with_the_pixels() {
        // A red shape on black: its label must cover the red pixels after every transform.
        let label = SegLabel { class: 0, polygon: vec![[0.1, 0.1], [0.55, 0.2], [0.3, 0.9]] };
        let (w, h) = (192, 96);
        let shape = label.mask(w, h);
        let mut image = Image::new(w as u32, h as u32, [0; 3]);
        for y in 0..h {
            for x in (0..w).filter(|&x| shape.get(x, y)) {
                image.set_pixel(x as u32, y as u32, [255, 0, 0]);
            }
        }
        let mut sample = SegSample { image, labels: vec![label] };
        sample.flip_horizontal(&()).unwrap();
        let red = |v: &[f32], w: usize, h: usize| BitMask::from_values(v, w, h, 0.5);
        let plane: Vec<f32> = sample.image.data.chunks(3).map(|p| f32::from(p[0]) / 255.0).collect();
        assert!(red(&plane, w, h).iou(&sample.labels[0].mask(w, h)) > 0.98);

        let batch = collate(vec![sample], 384).unwrap();
        assert_eq!((batch.shape, batch.letterboxes[0].pad), ([1, 3, 384, 384], [0.0, 96.0]));
        let got = red(&batch.images[..384 * 384], 384, 384);
        let iou = got.iou(&batch.labels[0][0].mask(384, 384));
        assert!(iou > 0.97, "{got:?}: {iou}");
        assert!(collate(Vec::<SegSample>::new(), 0).is_err());
        let empty = SegSample { image: Image::new(0, 4, [0; 3]), labels: Vec::new() };
        assert!(collate(vec![empty], 32).is_err());
    }

    #[test]
    fn unreadable_images_are_replaced_and_reported() {
        let dir = TestDir::new("seg-unreadable");
        for kind in ["images", "labels"] {
            std::fs::create_dir_all(dir.join(kind).join("train")).unwrap();
        }
        for (i, name) in ["a", "b", "c"].into_iter().enumerate() {
            let image = Image::new(16, 16, [40 * i as u8; 3]);
            write_image(&image, &dir.join(format!("images/train/{name}.png")), ImageFormat::Png).unwrap();
            let line = format!("0 0.1 0.1 0.{} 0.1 0.5 0.5\n", i + 5);
            std::fs::write(dir.join(format!("labels/train/{name}.txt")), line).unwrap();
        }
        let yaml = "train: images/train\nval: images/train\nnames: {0: thing}\n";
        std::fs::write(dir.join("data.yaml"), yaml).unwrap();
        let ds = open_seg(dir.path()).unwrap();
        let cfg = TaskLoaderConfig { batch_size: 3, imgsz: 16, seed: 0, shuffle: false, flip_lr: 0.0 };
        let first = || epoch_batches(&ds.train, &cfg, 0).unwrap().next().unwrap();
        assert!(first().unwrap().unreadable.is_empty());
        // The files go bad after the dataset was opened.
        std::fs::write(dir.join("images/train/b.png"), b"not an image").unwrap();
        let batch = first().unwrap();
        assert_eq!((batch.unreadable.len(), batch.unreadable[0].index), (1, 1));
        assert!(batch.labels[1] == batch.labels[2] && batch.labels[1] != batch.labels[0]);
        let plane = 3 * 16 * 16;
        assert_eq!(batch.images[plane..2 * plane], batch.images[2 * plane..]);
        for name in ["a", "c"] {
            std::fs::remove_file(dir.join(format!("images/train/{name}.png"))).unwrap();
        }
        assert!(first().is_err());
    }

    #[test]
    fn a_dataset_folder_opens_with_its_problems_reported() {
        let dir = TestDir::new("seg-open");
        for (name, text) in
            [("a", Some("0 0.1 0.1 0.9 0.1 0.5 0.9\n")), ("b", None), ("c", Some("0 0.5 0.5 0.2 0.2\n"))]
        {
            for kind in ["images", "labels"] {
                std::fs::create_dir_all(dir.join(kind).join("train")).unwrap();
            }
            let image = dir.join("images/train").join(format!("{name}.png"));
            write_image(&Image::new(20, 10, [9; 3]), &image, ImageFormat::Png).unwrap();
            if let Some(text) = text {
                std::fs::write(dir.join("labels/train").join(format!("{name}.txt")), text).unwrap();
            }
        }
        std::fs::write(dir.join("images/train/d.png"), b"not a picture").unwrap();
        std::fs::write(dir.join("data.yaml"), "train: images/train\nnames: [thing]\n").unwrap();
        let ds = open_seg(dir.path()).unwrap();
        assert_eq!((ds.train.len(), ds.val.len(), &ds.classes[..]), (2, 0, &["thing".to_string()][..]));
        assert_eq!((ds.train.labels(0).len(), ds.train.labels(1).len()), (1, 0));
        assert_eq!(ds.train.entries()[0].size, (20, 10));
        let report = &ds.report;
        assert_eq!((report.broken_labels(), report.skipped_images()), (1, 1), "{:?}", report.issues);
        assert!(ds.train.get(2).is_err());

        let cfg = TaskLoaderConfig { batch_size: 8, imgsz: 32, ..TaskLoaderConfig::default() };
        let images = |epoch| {
            let mut batches = epoch_batches(&ds.train, &cfg, epoch).unwrap();
            let batch = batches.next().unwrap().unwrap();
            assert!(batches.next().is_none());
            batch.labels
        };
        assert_eq!(images(1), images(1));
        assert!(epoch_batches(&ds.train, &TaskLoaderConfig { flip_lr: 2.0, ..cfg }, 0).is_err());
    }
}
