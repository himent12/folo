//! Hover cursor snapping, nearest-point lookup, and cursor chip formatting.

use super::ease::Points;
use super::smooth::smoothed;
use super::spec::{LineChart, Series};

pub(super) fn finite_pt(p: &(f32, f32)) -> bool {
    p.0.is_finite() && p.1.is_finite()
}

pub(super) fn series_data(s: &Series) -> Points {
    if s.smooth > 0.0 { smoothed(&s.points, s.smooth) } else { s.points.clone() }
}

/// Y value at `x` when `points` has a finite sample within 6% of `span`.
pub fn value_near(points: &[(f32, f32)], x: f32, span: f32) -> Option<f32> {
    if !x.is_finite() || !span.is_finite() || span < 0.0 {
        return None;
    }
    let (px_, py) = points[nearest(points, x)?];
    (finite_pt(&(px_, py)) && (px_ - x).abs() <= span * 0.06).then_some(py)
}

pub(super) fn chip_label(spec: &LineChart, x: f32) -> String {
    let v = cursor_value(spec, x);
    if spec.x_name.is_empty() { v } else { format!("{} {v}", spec.x_name) }
}

pub(super) fn cursor_value(spec: &LineChart, x: f32) -> String {
    spec.cursor_fmt.as_ref().map_or_else(|| (spec.x_fmt)(x), |f| f(x))
}

/// Legend value: at the cursor fraction when hovered, else the latest finite point.
pub fn value_at(points: &[(f32, f32)], hover: Option<f32>, x0: f32, x1: f32) -> Option<f32> {
    match hover {
        Some(f) if f.is_finite() && x0.is_finite() && x1.is_finite() => {
            nearest(points, x0 + (x1 - x0) * f).map(|i| points[i].1)
        }
        Some(_) => None,
        None => points.iter().rev().find(|p| finite_pt(p)).map(|p| p.1),
    }
}

/// X value the cursor snaps to at `hx` within `[x0, x1]` (first series point within 6% of span).
pub fn cursor_x(series: &[Series], hx: f32, x0: f32, x1: f32) -> Option<f32> {
    let span = x1 - x0;
    if !hx.is_finite() || !x0.is_finite() || !x1.is_finite() || !span.is_finite() || span < 0.0 {
        return None;
    }
    series.iter().find_map(|s| {
        let data = series_data(s);
        let (x, y) = data[nearest_in_range(&data, hx, x0, x1)?];
        (finite_pt(&(x, y)) && ((x - hx).abs() <= span * 0.06 || s.points.len() <= 1)).then_some(x)
    })
}

fn nearest_linear(points: &[(f32, f32)], x: f32, range: Option<(f32, f32)>) -> Option<usize> {
    points
        .iter()
        .enumerate()
        .filter(|(_, p)| finite_pt(p) && range.is_none_or(|(x0, x1)| p.0 >= x0 && p.0 <= x1))
        .min_by(|(_, a), (_, b)| (a.0 - x).abs().total_cmp(&(b.0 - x).abs()))
        .map(|(idx, _)| idx)
}

/// Index of the finite point nearest to `x` with `x0 <= p.0 <= x1`.
pub fn nearest_in_range(points: &[(f32, f32)], x: f32, x0: f32, x1: f32) -> Option<usize> {
    if points.is_empty() || !x.is_finite() || !x0.is_finite() || !x1.is_finite() || x0 > x1 {
        return None;
    }
    let lo = points.partition_point(|p| p.0 < x0);
    let hi = points.partition_point(|p| p.0 <= x1);
    if lo < hi
        && let Some(rel) = nearest(&points[lo..hi], x)
    {
        let p = points[lo + rel];
        if finite_pt(&p) && p.0 >= x0 && p.0 <= x1 {
            return Some(lo + rel);
        }
    }
    nearest_linear(points, x, Some((x0, x1)))
}

/// Index of the finite point nearest to `x` in a sorted series.
pub fn nearest(points: &[(f32, f32)], x: f32) -> Option<usize> {
    if points.is_empty() || !x.is_finite() {
        return None;
    }
    let i = points.partition_point(|p| p.0 < x);
    let idx = if i == 0 {
        0
    } else if i >= points.len() {
        points.len() - 1
    } else if (points[i].0 - x).abs() < (x - points[i - 1].0).abs() {
        i
    } else {
        i - 1
    };
    if finite_pt(&points[idx]) { Some(idx) } else { nearest_linear(points, x, None) }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;

    fn series(name: &'static str, pts: Vec<(f32, f32)>) -> Vec<Series> {
        vec![Series::new(name, folo_ui::hsla(0., 0., 0., 1.), Arc::new(pts))]
    }

    #[test]
    fn cursor_past_the_data_has_no_chip() {
        let s = series("a", (0..=40).map(|i| (i as f32, 0.5)).collect());
        assert_eq!(cursor_x(&s, 100., 0., 120.), None);
        assert_eq!(cursor_x(&s, 39.6, 0., 120.), Some(40.));
    }

    #[test]
    fn cursor_respects_visible_domain_and_ignores_closer_out_of_range_points() {
        let pts = vec![(9.9, 1.0), (10.2, 2.0), (20.1, 3.0)];
        assert_eq!(
            (nearest_in_range(&pts, 10.0, 10.0, 20.0), nearest_in_range(&pts, 20.0, 10.0, 20.0)),
            (Some(1), Some(1))
        );
        assert_eq!(cursor_x(&series("a", pts), 10.0, 10.0, 20.0), Some(10.2));
        assert_eq!(cursor_x(&series("b", vec![(5.0, 1.0)]), 10.0, 10.0, 20.0), None);
    }

    #[test]
    fn no_value_past_a_curves_end() {
        let pts = [(0.0, 1.0), (0.2, 0.9), (0.4, 0.5)];
        assert_eq!((value_near(&pts, 0.41, 1.), value_near(&pts, 0.9, 1.)), (Some(0.5), None));
    }

    #[test]
    fn nearest_point() {
        let pts = vec![(0.0, 0.0), (1.0, 0.0), (2.0, 0.0)];
        assert_eq!(
            (nearest(&pts, 1.4), nearest(&pts, 1.6), nearest(&pts, -3.0)),
            (Some(1), Some(2), Some(0))
        );
        assert_eq!((nearest(&[], 1.0), nearest(&pts, f32::NAN)), (None, None));
        assert_eq!((value_near(&pts, f32::NAN, 2.0), value_at(&pts, Some(f32::NAN), 0.0, 2.0)), (None, None));
        let with_nan = vec![(0.0, 1.0), (1.0, f32::NAN), (2.0, 3.0)];
        assert_eq!((value_near(&with_nan, 1.0, 2.0), value_at(&with_nan, None, 0.0, 2.0)), (None, Some(3.0)));
        assert_eq!(cursor_x(&series("a", pts), f32::NAN, 0.0, 2.0), None);
    }
}
