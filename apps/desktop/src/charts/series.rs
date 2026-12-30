//! Series data processing: comparison colors, cursor snapping, and live-update easing.

use std::collections::HashMap;
use std::sync::{Arc, Weak};
use std::time::Instant;

use folo_ui::{SharedString, Window};

use super::points::{Points, finite_pt, smoothed};
use super::{LineChart, Series};

/// Series identity is independent of the current baseline and the table's
/// display order. Both comparison screens accept up to four items.
#[derive(Clone, Debug, Default)]
pub(crate) struct ComparisonSlots([Option<String>; 4]);

impl ComparisonSlots {
    /// Keep each visible item's color and line pattern. Reuse a slot only
    /// after its owner leaves the selection.
    pub(crate) fn sync(&mut self, ids: &[String]) {
        for slot in &mut self.0 {
            if slot.as_ref().is_some_and(|id| !ids.contains(id)) {
                *slot = None;
            }
        }
        for id in ids {
            if !self.0.iter().flatten().any(|s| s == id)
                && let Some(slot) = self.0.iter_mut().find(|s| s.is_none())
            {
                *slot = Some(id.clone());
            }
        }
    }

    /// Palette slot for an item in the reconciled selection.
    pub(crate) fn slot(&self, id: &str) -> usize {
        self.0.iter().position(|s| s.as_deref() == Some(id)).unwrap_or_default()
    }
}

const EASE_MS: f32 = 240.;
const EASE_MAX_POINTS: usize = 512;

crate::impl_fns! {
    pub(super) fn series_data(s: &Series) -> Points => if s.smooth > 0.0 { smoothed(&s.points, s.smooth) } else { s.points.clone() };
    pub(super) fn chip_label(spec: &LineChart, x: f32) -> String => { let v = cursor_value(spec, x); if spec.x_name.is_empty() { v } else { format!("{} {v}", spec.x_name) } };
    pub(super) fn cursor_value(spec: &LineChart, x: f32) -> String => spec.cursor_fmt.as_ref().map_or_else(|| (spec.x_fmt)(x), |f| f(x));
    /// X value the cursor snaps to at `hx` within `[x0, x1]` (first series point within 6% of span).
    pub(super) fn cursor_x(series: &[Series], hx: f32, x0: f32, x1: f32) -> Option<f32> => series.iter().find_map(|s| snap_series(s, hx, x0, x1).map(|(x, _)| x));
    fn ease_out(p: f32) -> f32 => 1. - (1. - p.clamp(0., 1.)).powi(3);
}

thread_local! {
    static EASES: std::cell::RefCell<HashMap<SharedString, Ease>> = std::cell::RefCell::new(HashMap::new());
}

/// Y value at `x` when `points` has a finite sample within 6% of `span`.
pub fn value_near(points: &[(f32, f32)], x: f32, span: f32) -> Option<f32> {
    if !x.is_finite() || !span.is_finite() || span < 0.0 {
        return None;
    }
    let (px_, py) = points[nearest(points, x)?];
    (finite_pt(&(px_, py)) && (px_ - x).abs() <= span * 0.06).then_some(py)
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

/// Snap `s` to its nearest finite point in `[x0, x1]` within 6% of span (or its lone point).
pub(super) fn snap_series(s: &Series, hx: f32, x0: f32, x1: f32) -> Option<(f32, f32)> {
    let span = x1 - x0;
    if !hx.is_finite() || !x0.is_finite() || !x1.is_finite() || !span.is_finite() || span < 0.0 {
        return None;
    }
    let data = series_data(s);
    let (x, y) = data[nearest_in_range(&data, hx, x0, x1)?];
    (finite_pt(&(x, y)) && (x0..=x1).contains(&x) && ((x - hx).abs() <= span * 0.06 || s.points.len() <= 1))
        .then_some((x, y))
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
pub(super) fn nearest_in_range(points: &[(f32, f32)], x: f32, x0: f32, x1: f32) -> Option<usize> {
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

struct Ease {
    key: (u64, Vec<SharedString>),
    from: Vec<Option<Points>>,
    to: Vec<Shown>,
    start: Option<Instant>,
}

/// A series as the chart last drew it.
enum Shown {
    Points(Points),
    /// The source and length of a growing series that is too long to ease. Its points are not held here, because the
    /// run's next step would then have to copy the whole history. The source is weak, because `memo` keeps a series'
    /// results for as long as its source lives.
    Long(Weak<()>, usize),
}

impl Shown {
    fn new(points: &Points) -> Self {
        match points.source() {
            Some(source) if points.len() > EASE_MAX_POINTS => {
                Self::Long(Arc::downgrade(source), points.len())
            }
            _ => Self::Points(points.clone()),
        }
    }

    fn is(&self, points: &Points) -> bool {
        match self {
            Self::Points(p) => same_points(p, points),
            Self::Long(source, len) => {
                let source = source.upgrade();
                source.is_some_and(|a| points.source().is_some_and(|b| Arc::ptr_eq(&a, b)))
                    && points.len() == *len
            }
        }
    }

    /// Where a series that grew to `new` starts to move from: `None` if it jumps there.
    fn start(&self, from: Option<&Points>, p: f32, new: &Points) -> Option<Points> {
        let Self::Points(old) = self else { return None };
        if new.len() > EASE_MAX_POINTS {
            return None;
        }
        let cur = match from {
            Some(f) if p < 1. => tween(f, old, ease_out(p)).into(),
            _ => old.clone(),
        };
        is_append(&cur, new).then_some(cur)
    }
}

/// Interpolate shared points vertically and slide appended points out from the old tail.
fn tween(from: &[(f32, f32)], to: &[(f32, f32)], e: f32) -> Vec<(f32, f32)> {
    let lerp = |a: f32, b: f32| a + (b - a) * e;
    to.iter()
        .enumerate()
        .map(|(i, &(x, y))| match from.get(i) {
            Some(&(_, fy)) => (x, lerp(fy, y)),
            None => from.last().map_or((x, y), |&(lx, ly)| (lerp(lx, x), lerp(ly, y))),
        })
        .collect()
}

fn is_append(from: &[(f32, f32)], to: &[(f32, f32)]) -> bool {
    !from.is_empty()
        && to.len() >= from.len()
        && to.len() - from.len() <= 8.max(from.len() / 20)
        && to[0].0 == from[0].0
        && to[from.len() - 1].0 == from[from.len() - 1].0
}

fn same_points(a: &Points, b: &Points) -> bool {
    a.ptr_eq(b)
        || (a.len() == b.len()
            && a.iter()
                .zip(b.iter())
                .all(|(p, q)| p.0.to_bits() == q.0.to_bits() && p.1.to_bits() == q.1.to_bits()))
}

/// Stable owner hash key (run or model id) so easing never blends across owners.
pub fn ease_key(id: &str) -> u64 {
    use std::hash::{Hash, Hasher};
    let mut h = std::collections::hash_map::DefaultHasher::new();
    id.hash(&mut h);
    h.finish()
}

fn shown(to: &[Points]) -> Vec<Shown> {
    to.iter().map(Shown::new).collect()
}

impl Ease {
    fn idle(key: (u64, Vec<SharedString>), to: &[Points]) -> Self {
        Self { key, from: vec![None; to.len()], to: shown(to), start: None }
    }
}

fn ease_frame(
    id: &SharedString,
    key: (u64, Vec<SharedString>),
    to: &[Points],
    now: Instant,
    reduce: bool,
) -> Option<Vec<Points>> {
    let progress = |start: Option<Instant>| {
        start.map_or(1., |s| now.saturating_duration_since(s).as_secs_f32() * 1000. / EASE_MS)
    };
    EASES.with(|m| {
        let mut m = m.borrow_mut();
        let e = m.entry(id.clone()).or_insert_with(|| Ease::idle(key.clone(), to));
        if reduce {
            *e = Ease::idle(key, to);
            return None;
        }
        let unchanged = e.key == key && e.to.len() == to.len() && e.to.iter().zip(to).all(|(a, b)| a.is(b));
        if unchanged {
            e.to = shown(to);
        } else {
            let p = progress(e.start).min(1.);
            let related = e.key == key && e.to.len() == to.len() && e.from.len() == to.len();
            let from: Vec<Option<Points>> = if !related {
                vec![None; to.len()]
            } else {
                e.from
                    .iter()
                    .zip(&e.to)
                    .zip(to)
                    .map(|((f, old), new)| if old.is(new) { None } else { old.start(f.as_ref(), p, new) })
                    .collect()
            };
            let moving = from.iter().any(Option::is_some);
            *e = Ease { key, from, to: shown(to), start: moving.then_some(now) };
        }
        let p = progress(e.start);
        if p >= 1. || e.from.iter().all(Option::is_none) {
            e.start = None;
            e.from.fill(None);
            return None;
        }
        let k = ease_out(p);
        Some(
            e.from
                .iter()
                .zip(to)
                .map(|(f, t)| f.as_ref().map_or_else(|| t.clone(), |f| tween(f, t, k).into()))
                .collect(),
        )
    })
}

pub(super) fn ease(spec: &mut LineChart, window: &mut Window, now: Instant) {
    let key = (spec.ease_key, spec.series.iter().map(|s| s.name.clone()).collect());
    let to: Vec<Points> = spec.series.iter().map(|s| s.points.clone()).collect();
    if let Some(pts) = ease_frame(&spec.id, key, &to, now, crate::ui::reduce_motion()) {
        for (s, p) in spec.series.iter_mut().zip(pts) {
            s.points = p;
        }
        window.request_animation_frame();
    }
}

#[cfg(test)]
mod tests {
    use super::super::points::GrowingPoints;
    use super::*;
    use std::time::Duration;

    fn series(name: &'static str, pts: Vec<(f32, f32)>) -> Vec<Series> {
        vec![Series::new(name, folo_ui::hsla(0., 0., 0., 1.), pts)]
    }

    fn pts(n: usize) -> Points {
        (0..n).map(|i| (i as f32, i as f32)).collect::<Vec<_>>().into()
    }

    #[test]
    fn comparison_slots_keep_each_items_color() {
        let mut slots = ComparisonSlots::default();
        for (ids, want) in [
            (&["a", "b", "c", "d"][..], &[0, 1, 2, 3][..]),
            (&["c", "a", "d", "b"], &[2, 0, 3, 1]),
            (&["d", "a", "c", "e"], &[3, 0, 2, 1]),
            (&[], &[]),
            (&["b", "e"], &[0, 1]),
        ] {
            slots.sync(&ids.iter().map(|&s| s.into()).collect::<Vec<_>>());
            assert_eq!(ids.iter().map(|&id| slots.slot(id)).collect::<Vec<_>>(), want);
        }
    }

    /// A chart remembers what it last drew, also of a run that is gone. That must not keep the run's results alive.
    #[test]
    fn a_long_series_that_was_drawn_is_forgotten_with_its_run() {
        let (id, now) = (SharedString::from("test-gone"), Instant::now());
        let mut run = GrowingPoints::default();
        run.extend((0..600).map(|i| (i as f32, 1.)));
        let key = || (1u64, vec![SharedString::from("run")]);
        for _ in 0..2 {
            assert!(ease_frame(&id, key(), &[run.snapshot()], now, false).is_none());
        }
        // Only the kept result holds the source of the smoothed series.
        let kept = Arc::downgrade(smoothed(&run.snapshot(), 0.9).source().unwrap());
        smoothed(&pts(3), 0.9);
        assert!(kept.upgrade().is_some());
        drop(run);
        smoothed(&pts(4), 0.9);
        assert!(kept.upgrade().is_none());
        assert!(ease_frame(&id, key(), &[pts(4)], now, false).is_none());
    }

    #[test]
    fn cursor_snapping_nearest_and_easing() {
        let s = series("a", (0..=40).map(|i| (i as f32, 0.5)).collect());
        assert_eq!((cursor_x(&s, 100., 0., 120.), cursor_x(&s, 39.6, 0., 120.)), (None, Some(40.)));
        let vis = vec![(9.9, 1.), (10.2, 2.), (20.1, 3.)];
        assert_eq!(
            (nearest_in_range(&vis, 10., 10., 20.), nearest_in_range(&vis, 20., 10., 20.)),
            (Some(1), Some(1))
        );
        assert_eq!(cursor_x(&series("a", vis), 10., 10., 20.), Some(10.2));
        assert_eq!(cursor_x(&series("b", vec![(5., 1.)]), 10., 10., 20.), None);
        let curve = [(0., 1.), (0.2, 0.9), (0.4, 0.5)];
        let p = vec![(0., 0.), (1., 0.), (2., 0.)];
        let nan = vec![(0., 1.), (1., f32::NAN), (2., 3.)];
        assert_eq!((value_near(&curve, 0.41, 1.), value_near(&curve, 0.9, 1.)), (Some(0.5), None));
        assert_eq!((nearest(&p, 1.4), nearest(&p, 1.6), nearest(&p, -3.)), (Some(1), Some(2), Some(0)));
        assert_eq!(
            (nearest(&[], 1.), nearest(&p, f32::NAN), value_near(&p, f32::NAN, 2.)),
            (None, None, None)
        );
        assert_eq!(
            (value_at(&p, Some(f32::NAN), 0., 2.), cursor_x(&series("a", p), f32::NAN, 0., 2.)),
            (None, None)
        );
        assert_eq!((value_near(&nan, 1., 2.), value_at(&nan, None, 0., 2.)), (None, Some(3.)));

        let (from, to) = ([(0., 0.), (1., 1.)], [(0., 0.), (1., 3.), (2., 5.)]);
        assert_eq!(tween(&from, &to, 0.), [(0., 0.), (1., 1.), (1., 1.)]);
        assert_eq!(tween(&from, &to, 0.5), [(0., 0.), (1., 2.), (1.5, 3.)]);
        assert_eq!(tween(&from, &to, 1.), to);
        assert!(
            is_append(&from, &to)
                && !is_append(&from, &[(5., 0.), (6., 1.)])
                && !is_append(&from, &[(0., 0.)])
        );

        let (id, t0) = (SharedString::from("test-rebuilt"), Instant::now());
        let key = || (1u64, vec![SharedString::from("a")]);
        for _ in 0..4 {
            assert!(ease_frame(&id, key(), &[pts(10)], t0, false).is_none());
        }
        let later = t0 + Duration::from_millis(300);
        assert!(ease_frame(&id, key(), &[pts(11)], t0, false).is_some());
        assert!(ease_frame(&id, key(), &[pts(11)], later, false).is_none());
        assert!(ease_frame(&id, (2, vec!["a".into()]), &[pts(12)], later, false).is_none());
        let long = SharedString::from("test-long");
        assert!(ease_frame(&long, key(), &[pts(600)], t0, false).is_none());
        assert!(ease_frame(&long, key(), &[pts(601)], t0, false).is_none());

        // A long history is compared by identity, and easing it holds on to none of its points.
        let (grow, mut run) = (SharedString::from("test-grow"), GrowingPoints::default());
        run.extend((0..600).map(|i| (i as f32, 1.)));
        run.extend([(600., 1.)]);
        let at = run.snapshot().as_ptr();
        let both = |run: &GrowingPoints, short: usize| [run.snapshot(), pts(short)];
        let keys = || (1u64, vec![SharedString::from("run"), SharedString::from("short")]);
        assert!(ease_frame(&grow, keys(), &both(&run, 10), t0, false).is_none());
        let moving = ease_frame(&grow, keys(), &both(&run, 11), t0, false).unwrap();
        assert!(moving[0].ptr_eq(&run.snapshot()) && moving[1].len() == 11);
        // Only the short series moves, and it keeps moving while the long one stays as it is.
        let soon = t0 + Duration::from_millis(50);
        assert!(ease_frame(&grow, keys(), &both(&run, 11), soon, false).is_some());
        drop(moving);
        run.extend([(601., 2.)]);
        assert_eq!(run.snapshot().as_ptr(), at);
        assert!(ease_frame(&grow, keys(), &both(&run, 11), soon, false).is_none());

        let (hide, mid) = (SharedString::from("test-hide"), t0 + Duration::from_millis(100));
        let names =
            |n: usize| (7u64, (0..n).map(|i| SharedString::from(format!("s{i}"))).collect::<Vec<_>>());
        for (n, len, at, reduce, want) in [
            (2, 10, t0, false, false),
            (1, 10, t0, false, false),
            (2, 10, t0, false, false),
            (2, 11, t0, false, true),
            (2, 11, mid, true, false),
            (2, 11, mid, false, false),
        ] {
            let v: Vec<_> = (0..n).map(|_| pts(len)).collect();
            assert_eq!(ease_frame(&hide, names(n), &v, at, reduce).is_some(), want);
        }
    }
}
