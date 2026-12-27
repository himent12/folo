//! Series data processing: EMA smoothing, column envelopes, cursor snapping, and live-update easing.

use std::collections::HashMap;
use std::sync::{Arc, Weak};
use std::time::Instant;

use folo_ui::{SharedString, Window};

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

/// Shared series point slice.
pub type Points = Arc<Vec<(f32, f32)>>;

const EASE_MS: f32 = 240.;
const EASE_MAX_POINTS: usize = 512;

crate::impl_fns! {
    pub(super) fn finite_pt(p: &(f32, f32)) -> bool => p.0.is_finite() && p.1.is_finite();
    pub(super) fn series_data(s: &Series) -> Points => if s.smooth > 0.0 { smoothed(&s.points, s.smooth) } else { s.points.clone() };
    /// Memoised EMA of `points` per allocation and smoothing weight.
    pub fn smoothed(points: &Points, w: f32) -> Points => memo(points, [0, w.to_bits(), 0, 0], |p| ema(p, w));
    pub(super) fn cached_envelope(points: &Points, x0: f32, x1: f32, columns: usize) -> Points => memo(points, [1, x0.to_bits(), x1.to_bits(), columns as u32], |p| envelope(p, x0, x1, columns));
    pub(super) fn chip_label(spec: &LineChart, x: f32) -> String => { let v = cursor_value(spec, x); if spec.x_name.is_empty() { v } else { format!("{} {v}", spec.x_name) } };
    pub(super) fn cursor_value(spec: &LineChart, x: f32) -> String => spec.cursor_fmt.as_ref().map_or_else(|| (spec.x_fmt)(x), |f| f(x));
    /// X value the cursor snaps to at `hx` within `[x0, x1]` (first series point within 6% of span).
    pub(super) fn cursor_x(series: &[Series], hx: f32, x0: f32, x1: f32) -> Option<f32> => series.iter().find_map(|s| snap_series(s, hx, x0, x1).map(|(x, _)| x));
    fn ease_out(p: f32) -> f32 => 1. - (1. - p.clamp(0., 1.)).powi(3);
}

/// TensorBoard-style debiased EMA smoothing, skipping non-finite samples.
pub fn ema(points: &[(f32, f32)], w: f32) -> Vec<(f32, f32)> {
    let w = if w.is_finite() { w.clamp(0.0, 0.999_999) } else { 0.0 };
    let (mut last, mut k, mut out) = (0.0, 0i32, Vec::with_capacity(points.len()));
    for &(x, y) in points.iter().filter(|p| finite_pt(p)) {
        k = k.saturating_add(1);
        last = last * w + (1.0 - w) * y;
        let debias = 1.0 - w.powi(k);
        out.push((x, if debias > 0.0 { last / debias } else { y }));
    }
    out
}

/// Downsample to ≤ 2 points per column (column min + max), preserving the final finite point.
fn envelope(points: &[(f32, f32)], x0: f32, x1: f32, columns: usize) -> Vec<(f32, f32)> {
    if columns == 0 || !x0.is_finite() || !x1.is_finite() || x1 <= x0 || points.len() <= columns * 2 {
        return points.iter().copied().filter(finite_pt).collect();
    }
    let (mut out, span, mut i) = (Vec::with_capacity(columns * 2), x1 - x0, 0);
    for c in 0..columns {
        let end = x0 + span * (c + 1) as f32 / columns as f32;
        let (mut seen, mut lo, mut hi) = (false, (0.0, f32::INFINITY), (0.0, f32::NEG_INFINITY));
        while i < points.len() && (!points[i].0.is_finite() || points[i].0 <= end || c == columns - 1) {
            let p = points[i];
            i += 1;
            if !finite_pt(&p) {
                continue;
            }
            seen = true;
            if p.1 < lo.1 {
                lo = p;
            }
            if p.1 > hi.1 {
                hi = p;
            }
        }
        if seen {
            let (first, second) = if lo.0 <= hi.0 { (lo, hi) } else { (hi, lo) };
            out.push(first);
            if second != first {
                out.push(second);
            }
        }
    }
    if let Some(last) = points.iter().rev().copied().find(finite_pt)
        && out.last() != Some(&last)
    {
        out.push(last);
    }
    out
}

type Memo = HashMap<(usize, [u32; 4]), (Weak<Vec<(f32, f32)>>, Points)>;

thread_local! {
    static MEMO: std::cell::RefCell<Memo> = std::cell::RefCell::new(HashMap::new());
    static EASES: std::cell::RefCell<HashMap<SharedString, Ease>> = std::cell::RefCell::new(HashMap::new());
}

pub(super) fn memo(
    src: &Points,
    params: [u32; 4],
    f: impl FnOnce(&[(f32, f32)]) -> Vec<(f32, f32)>,
) -> Points {
    let key = (Arc::as_ptr(src) as usize, params);
    MEMO.with(|m| {
        let mut m = m.borrow_mut();
        if let Some((w, v)) = m.get(&key)
            && w.upgrade().is_some_and(|a| Arc::ptr_eq(&a, src))
        {
            return v.clone();
        }
        // Only sweep on a miss. A replaced training history may own a large EMA,
        // so don't keep its samples until hundreds of other series have loaded.
        m.retain(|_, (w, _)| w.strong_count() > 0);
        if m.len() >= 256 {
            m.clear();
        }
        let v = Arc::new(f(src));
        m.insert(key, (Arc::downgrade(src), v.clone()));
        v
    })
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
    to: Vec<Points>,
    start: Option<Instant>,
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
    Arc::ptr_eq(a, b)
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

impl Ease {
    fn idle(key: (u64, Vec<SharedString>), to: &[Points]) -> Self {
        Self { key, from: vec![None; to.len()], to: to.to_vec(), start: None }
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
        let unchanged =
            e.key == key && e.to.len() == to.len() && e.to.iter().zip(to).all(|(a, b)| same_points(a, b));
        if unchanged {
            e.to = to.to_vec();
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
                    .map(|((f, old), new)| {
                        if same_points(old, new) {
                            return None;
                        }
                        let cur = match f {
                            Some(f) if p < 1. => tween(f, old, ease_out(p)),
                            _ => old.to_vec(),
                        };
                        (new.len() <= EASE_MAX_POINTS && is_append(&cur, new)).then(|| Arc::new(cur))
                    })
                    .collect()
            };
            let moving = from.iter().any(Option::is_some);
            *e = Ease { key, from, to: to.to_vec(), start: moving.then_some(now) };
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
                .zip(&e.to)
                .map(|(f, t)| f.as_ref().map_or(t.clone(), |f| Arc::new(tween(f, t, k))))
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
    use super::*;
    use std::time::Duration;

    fn series(name: &'static str, pts: Vec<(f32, f32)>) -> Vec<Series> {
        vec![Series::new(name, folo_ui::hsla(0., 0., 0., 1.), Arc::new(pts))]
    }

    fn pts(n: usize) -> Points {
        Arc::new((0..n).map(|i| (i as f32, i as f32)).collect())
    }

    #[test]
    fn slots_ema_envelope_and_memo() {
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
        let flat: Vec<_> = (0..10).map(|i| (i as f32, 5.)).collect();
        assert!(ema(&flat, 0.9).iter().all(|p| (p.1 - 5.).abs() < 1e-4));
        let mut spike: Vec<_> = (0..1000).map(|i| (i as f32, 1.)).collect();
        spike[500].1 = 9.;
        let e = envelope(&spike, 0., 999., 50);
        assert!(e.len() <= 100 && e.iter().any(|p| p.1 == 9.));
        let tail: Vec<_> = (0..1000).map(|i| (i as f32, if i < 990 { i as f32 } else { 2. })).collect();
        let te = envelope(&tail, 0., 999., 50);
        assert!(te.last() == Some(&(999., 2.)) && te.windows(2).all(|w| w[0].0 <= w[1].0));
        let (a, b) = (Arc::new(vec![(0., 1.), (1., 3.)]), Arc::new(vec![(0., 1.), (1., 3.)]));
        let s1 = smoothed(&a, 0.5);
        assert!(Arc::ptr_eq(&s1, &smoothed(&a, 0.5)) && !Arc::ptr_eq(&s1, &smoothed(&b, 0.5)));
        assert!(!Arc::ptr_eq(&s1, &smoothed(&a, 0.9)));
        let abandoned = Arc::downgrade(&smoothed(&b, 0.5));
        drop(b);
        let _ = smoothed(&a, 0.8);
        assert!(abandoned.upgrade().is_none());
        let s = ema(&[(0., 2.), (1., f32::NAN), (2., f32::INFINITY), (3., 6.)], 0.5);
        assert!(s.len() == 2 && s.iter().all(finite_pt) && (s[0].1 - 2.).abs() < 1e-4);
        assert!(ema(&[(0., 3.), (1., 5.)], 1.).iter().all(|p| p.1.is_finite()));
        assert!(ema(&[(0., 3.), (1., 5.)], f32::NAN).iter().all(|p| p.1.is_finite()));
        let mut dense: Vec<_> = (0..400).map(|i| (i as f32, 1.)).collect();
        dense[100..200].iter_mut().for_each(|p| p.1 = f32::NAN);
        dense[399].1 = f32::INFINITY;
        let env = envelope(&dense, 0., 399., 20);
        assert!(!env.is_empty() && env.iter().all(finite_pt) && env.last() == Some(&(398., 1.)));
        assert!(envelope(&dense, 0., 399., 0).iter().all(|p| p.1.is_finite()));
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
