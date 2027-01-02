//! Chart series, and the results worked out from them.
//!
//! A live run logs about ten steps a second and keeps every one of them. [`GrowingPoints`] appends to a series without
//! copying it, and [`memo`] adds the appended points to a result it already has, so a new step costs the same at step
//! 100 as at step 100,000.

use std::any::Any;
use std::cell::RefCell;
use std::collections::HashMap;
use std::ops::Deref;
use std::sync::{Arc, Weak};

type Point = (f32, f32);

/// A shared chart series. Give a chart the same value again (not an equal copy) and it reuses what it worked out.
#[derive(Clone, Debug, Default)]
pub struct Points {
    data: Arc<Vec<Point>>,
    /// Identifies the [`GrowingPoints`] this is a snapshot of. `None`: a series that never changes.
    source: Option<Arc<()>>,
}

impl Points {
    crate::impl_fns! {
        /// Whether both hold the same allocation.
        pub fn ptr_eq(&self, other: &Self) -> bool => Arc::ptr_eq(&self.data, &other.data);
        /// The series this is a snapshot of, if it grows.
        pub(super) fn source(&self) -> Option<&Arc<()>> => self.source.as_ref();
        /// The address that stands for the whole series, and a weak reference that keeps it from being reused.
        fn identity(&self) -> (usize, Weak<dyn Any>) => match &self.source {
            Some(s) => (Arc::as_ptr(s) as usize, Arc::downgrade(s) as Weak<dyn Any>),
            None => (Arc::as_ptr(&self.data) as usize, Arc::downgrade(&self.data) as Weak<dyn Any>),
        };
    }
}

impl Deref for Points {
    type Target = [Point];
    fn deref(&self) -> &[Point] {
        &self.data
    }
}
impl From<Arc<Vec<Point>>> for Points {
    fn from(data: Arc<Vec<Point>>) -> Self {
        Self { data, source: None }
    }
}
impl From<Vec<Point>> for Points {
    fn from(data: Vec<Point>) -> Self {
        Arc::new(data).into()
    }
}

/// The one writer of a series that only grows. It is not `Clone`, so each snapshot is the start of every later one.
pub struct GrowingPoints {
    data: Arc<Vec<Point>>,
    source: Arc<()>,
}

impl Default for GrowingPoints {
    fn default() -> Self {
        Self { data: Arc::default(), source: Arc::new(()) }
    }
}

impl GrowingPoints {
    crate::impl_fns! {
        /// Append `new`. This copies the series first if a snapshot of it is still held somewhere.
        pub fn extend(&mut self, new: impl IntoIterator<Item = Point>) => Arc::make_mut(&mut self.data).extend(new);
        /// The series so far.
        pub fn snapshot(&self) -> Points => Points { data: self.data.clone(), source: Some(self.source.clone()) };
    }
}

pub(super) fn finite_pt(p: &Point) -> bool {
    p.0.is_finite() && p.1.is_finite()
}

/// A result worked out point by point, which can therefore take more points later.
trait Fold {
    fn extend(&mut self, new: &[Point]);
    /// The result for every point taken so far.
    fn points(&self) -> Points;
}

struct Entry {
    series: Weak<dyn Any>,
    /// Points of the series already in `fold`.
    taken: usize,
    /// The call that last used this entry.
    used: u64,
    fold: Box<dyn Fold>,
    out: Option<Points>,
}

#[derive(Default)]
struct Memo {
    calls: u64,
    entries: HashMap<(usize, [u32; 4]), Entry>,
}

const MEMO_MAX: usize = 256;

thread_local! {
    static MEMO: RefCell<Memo> = RefCell::default();
}

/// The result of `fold` over `src`, kept per series and `params`. `params` must identify `fold`.
fn memo<F: Fold + 'static>(src: &Points, params: [u32; 4], fold: impl FnOnce() -> F) -> Points {
    let (address, series) = src.identity();
    MEMO.with_borrow_mut(|m| {
        m.calls += 1;
        let calls = m.calls;
        if let Some(e) = m.entries.get_mut(&(address, params))
            && Weak::ptr_eq(&e.series, &series)
            && e.taken <= src.len()
        {
            e.used = calls;
            if e.taken < src.len() {
                // Let go of the last result first, so that the fold can append to it in place.
                e.out = None;
                e.fold.extend(&src[e.taken..]);
                e.taken = src.len();
            }
            return e.out.get_or_insert_with(|| e.fold.points()).clone();
        }
        // A replaced training history may own a large EMA, so drop its results now, not when the memo is full.
        m.entries.retain(|_, e| e.series.strong_count() > 0);
        let mut fold = fold();
        fold.extend(src);
        let out = fold.points();
        if m.entries.contains_key(&(address, params)) {
            // An old snapshot of a series that has grown since: keep the newer result.
            return out;
        }
        if m.entries.len() >= MEMO_MAX {
            m.entries.retain(|_, e| calls - e.used < MEMO_MAX as u64 / 2);
        }
        let entry =
            Entry { series, taken: src.len(), used: calls, fold: Box::new(fold), out: Some(out.clone()) };
        m.entries.insert((address, params), entry);
        out
    })
}

crate::impl_fns! {
    /// Debiased EMA of `points` with weight `w`, as TensorBoard smooths. Skips non-finite samples.
    pub fn smoothed(points: &Points, w: f32) -> Points => memo(points, [0, w.to_bits(), 0, 0], || Ema::new(w));
    /// [`smoothed`] for samples that are not kept.
    pub fn ema(points: &[Point], w: f32) -> Points => { let mut ema = Ema::new(w); ema.extend(points); ema.points() };
    /// At most two points per column between `x0` and `x1` (its lowest and highest), and the last finite point.
    pub(super) fn cached_envelope(points: &Points, x0: f32, x1: f32, columns: usize) -> Points => memo(points, [1, x0.to_bits(), x1.to_bits(), columns as u32], || Envelope::new(x0, x1, columns));
    /// The [`Extents`] of `points`.
    pub fn extents(points: &Points) -> Extents => { let e = memo(points, [2, 0, 0, 0], || Bounds(Extents::NONE)); Extents { x: (e[0].0, e[1].0), y: (e[0].1, e[1].1), positive_y: e[2].1 } };
    /// The finite points of a series at `map(x)`. `key` must identify `map`.
    pub fn map_x(points: &Points, key: [u32; 3], map: impl Fn(f32) -> f32 + 'static) -> Points => memo(points, [3, key[0], key[1], key[2]], || MapX { map, out: GrowingPoints::default() });
}

/// The bounds of the finite points of a series.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Extents {
    /// Smallest and largest x: `(inf, -inf)` without points.
    pub x: (f32, f32),
    /// Smallest and largest y: `(inf, -inf)` without points.
    pub y: (f32, f32),
    /// Smallest y above zero: `inf` if there is none.
    pub positive_y: f32,
}

struct MapX<F> {
    map: F,
    out: GrowingPoints,
}

impl<F: Fn(f32) -> f32> Fold for MapX<F> {
    fn extend(&mut self, new: &[Point]) {
        self.out.extend(new.iter().filter(|p| finite_pt(p)).map(|&(x, y)| ((self.map)(x), y)));
    }

    fn points(&self) -> Points {
        self.out.snapshot()
    }
}

struct Ema {
    w: f32,
    last: f32,
    k: i32,
    /// `w` to the power `k` no longer changes `1 - w^k`, and never will again.
    settled: bool,
    out: GrowingPoints,
}

impl Ema {
    fn new(w: f32) -> Self {
        let w = if w.is_finite() { w.clamp(0.0, 0.999_999) } else { 0.0 };
        Self { w, last: 0., k: 0, settled: false, out: GrowingPoints::default() }
    }
}

impl Fold for Ema {
    fn extend(&mut self, new: &[Point]) {
        let (w, mut last, mut k, mut settled) = (self.w, self.last, self.k, self.settled);
        self.out.extend(new.iter().filter(|p| finite_pt(p)).map(|&(x, y)| {
            last = last * w + (1.0 - w) * y;
            if settled {
                return (x, last);
            }
            k = k.saturating_add(1);
            let left = w.powi(k);
            // An f32 next to 1 cannot hold less than 3e-8. The margin covers the rounding inside `powi`.
            settled = left < 1e-9;
            let debias = 1.0 - left;
            (x, if debias > 0.0 { last / debias } else { y })
        }));
        (self.last, self.k, self.settled) = (last, k, settled);
    }

    fn points(&self) -> Points {
        self.out.snapshot()
    }
}

struct Bounds(Extents);

impl Extents {
    const NONE: Self = Self {
        x: (f32::INFINITY, f32::NEG_INFINITY),
        y: (f32::INFINITY, f32::NEG_INFINITY),
        positive_y: f32::INFINITY,
    };
}

impl Fold for Bounds {
    fn extend(&mut self, new: &[Point]) {
        let mut e = self.0;
        for &(x, y) in new.iter().filter(|p| finite_pt(p)) {
            e.x = (e.x.0.min(x), e.x.1.max(x));
            e.y = (e.y.0.min(y), e.y.1.max(y));
            if y > 0. {
                e.positive_y = e.positive_y.min(y);
            }
        }
        self.0 = e;
    }

    fn points(&self) -> Points {
        let e = self.0;
        vec![(e.x.0, e.y.0), (e.x.1, e.y.1), (0., e.positive_y)].into()
    }
}

struct Envelope {
    x0: f32,
    span: f32,
    columns: usize,
    /// A series of at most this many points is drawn whole.
    whole: usize,
    taken: usize,
    /// The finite points, while the series is still drawn whole.
    all: Vec<Point>,
    /// The points of the finished columns.
    done: Vec<Point>,
    column: usize,
    /// The lowest and highest point of the current column.
    range: Option<(Point, Point)>,
    last: Option<Point>,
}

impl Envelope {
    fn new(x0: f32, x1: f32, columns: usize) -> Self {
        let whole = if columns == 0 || !x0.is_finite() || !x1.is_finite() || x1 <= x0 {
            usize::MAX
        } else {
            columns * 2
        };
        Self {
            x0,
            span: x1 - x0,
            columns,
            whole,
            taken: 0,
            all: Vec::new(),
            done: Vec::new(),
            column: 0,
            range: None,
            last: None,
        }
    }

    fn column_end(&self, column: usize) -> f32 {
        if column + 1 == self.columns {
            f32::INFINITY
        } else {
            self.x0 + self.span * (column + 1) as f32 / self.columns as f32
        }
    }
}

/// Append a column's lowest and highest point, from left to right.
fn push_range(out: &mut Vec<Point>, (lo, hi): (Point, Point)) {
    let (first, second) = if lo.0 <= hi.0 { (lo, hi) } else { (hi, lo) };
    out.push(first);
    if second != first {
        out.push(second);
    }
}

impl Fold for Envelope {
    fn extend(&mut self, new: &[Point]) {
        self.taken += new.len();
        if self.taken <= self.whole {
            self.all.extend(new.iter().copied().filter(finite_pt));
        } else {
            self.all = Vec::new();
        }
        if self.whole == usize::MAX {
            return;
        }
        let (mut end, mut range, mut last) = (self.column_end(self.column), self.range, self.last);
        for p in new {
            while p.0.is_finite() && p.0 > end {
                if let Some(r) = range.take() {
                    push_range(&mut self.done, r);
                }
                self.column += 1;
                end = self.column_end(self.column);
            }
            if !finite_pt(p) {
                continue;
            }
            last = Some(*p);
            match &mut range {
                Some((lo, hi)) => {
                    if p.1 < lo.1 {
                        *lo = *p;
                    }
                    if p.1 > hi.1 {
                        *hi = *p;
                    }
                }
                None => range = Some((*p, *p)),
            }
        }
        (self.range, self.last) = (range, last);
    }

    fn points(&self) -> Points {
        if self.taken <= self.whole {
            return self.all.clone().into();
        }
        let mut out = Vec::with_capacity(self.done.len() + 3);
        out.extend_from_slice(&self.done);
        if let Some(r) = self.range {
            push_range(&mut out, r);
        }
        if let Some(last) = self.last
            && out.last() != Some(&last)
        {
            out.push(last);
        }
        out.into()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The smoothing as it was written before it could take more points.
    fn whole_ema(points: &[Point], w: f32) -> Vec<Point> {
        let w = if w.is_finite() { w.clamp(0.0, 0.999_999) } else { 0.0 };
        let (mut last, mut k, mut out) = (0.0, 0i32, Vec::new());
        for &(x, y) in points.iter().filter(|p| finite_pt(p)) {
            k += 1;
            last = last * w + (1.0 - w) * y;
            let debias = 1.0 - w.powi(k);
            out.push((x, if debias > 0.0 { last / debias } else { y }));
        }
        out
    }

    /// The envelope as it was written before it could take more points.
    fn whole_envelope(points: &[Point], x0: f32, x1: f32, columns: usize) -> Vec<Point> {
        if columns == 0 || !x0.is_finite() || !x1.is_finite() || x1 <= x0 || points.len() <= columns * 2 {
            return points.iter().copied().filter(finite_pt).collect();
        }
        let (mut out, span, mut i) = (Vec::new(), x1 - x0, 0);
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

    fn bits(points: &[Point]) -> Vec<(u32, u32)> {
        points.iter().map(|p| (p.0.to_bits(), p.1.to_bits())).collect()
    }

    struct Rng(u64);

    impl Rng {
        fn below(&mut self, n: u64) -> u64 {
            self.0 = self.0.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
            (self.0 >> 33) % n
        }

        /// The next point of a series: mostly a noisy step to the right, sometimes a gap or a broken value.
        fn point(&mut self, x: &mut f32) -> Point {
            *x += self.below(100) as f32 / if self.below(40) == 0 { 2. } else { 80. };
            let y = self.below(2_000) as f32 / 100. - 4.;
            match self.below(30) {
                0 => (*x, f32::NAN),
                1 => (*x, f32::INFINITY),
                2 => (f32::NAN, y),
                3 => (*x - 1., y),
                _ => (*x, y),
            }
        }
    }

    #[test]
    fn results_of_a_growing_series_match_a_full_pass_bit_for_bit() {
        for seed in 0..24 {
            let (mut rng, mut x) = (Rng(seed), 0.);
            let (mut series, mut all) = (GrowingPoints::default(), Vec::new());
            // The range ends before, near and after the data. A few columns pass the "drawn whole" limit early.
            let ranges = [(0., 200., 40), (3., 90., 7), (-5., 2_000., 90), (0., 200., 0), (9., 9., 40)];
            for _ in 0..40 {
                let n = [0, 1, 1, 1, 2, 9, 60][rng.below(7) as usize];
                let new: Vec<Point> = (0..n).map(|_| rng.point(&mut x)).collect();
                all.extend_from_slice(&new);
                series.extend(new);
                let points = series.snapshot();
                assert_eq!(bits(&points), bits(&all));
                for w in [0.98, 0.5, 0., 1., f32::NAN] {
                    assert_eq!(bits(&smoothed(&points, w)), bits(&whole_ema(&all, w)));
                }
                for (x0, x1, columns) in ranges {
                    let want = bits(&whole_envelope(&all, x0, x1, columns));
                    assert_eq!(bits(&cached_envelope(&points, x0, x1, columns)), want);
                    let want = bits(&whole_envelope(&whole_ema(&all, 0.98), x0, x1, columns));
                    assert_eq!(bits(&cached_envelope(&smoothed(&points, 0.98), x0, x1, columns)), want);
                }
                let finite: Vec<Point> = all.iter().copied().filter(finite_pt).collect();
                let halved: Vec<Point> = finite.iter().map(|&(x, y)| (x / 2., y)).collect();
                assert_eq!(bits(&map_x(&points, [2, 0, 0], |x| x / 2.)), bits(&halved));
                let fold = |start: f32, f: fn(f32, f32) -> f32, of: fn(&Point) -> f32| {
                    finite.iter().map(of).fold(start, f)
                };
                let e = extents(&points);
                assert_eq!(
                    e.x,
                    (fold(f32::INFINITY, f32::min, |p| p.0), fold(-f32::INFINITY, f32::max, |p| p.0))
                );
                assert_eq!(
                    e.y,
                    (fold(f32::INFINITY, f32::min, |p| p.1), fold(-f32::INFINITY, f32::max, |p| p.1))
                );
                let above_zero = finite.iter().map(|p| p.1).filter(|y| *y > 0.).fold(f32::INFINITY, f32::min);
                assert_eq!(e.positive_y, above_zero);
            }
        }
    }

    #[test]
    fn smoothing_stays_exact_when_its_bias_has_worn_off() {
        let points: Vec<Point> = (0..6_000).map(|i| (i as f32, ((i * 37) % 101) as f32 / 9.)).collect();
        for w in [0.2, 0.9, 0.98, 0.997] {
            assert_eq!(bits(&ema(&points, w)), bits(&whole_ema(&points, w)), "weight {w}");
        }
    }

    #[test]
    fn a_new_step_appends_in_place_and_old_snapshots_keep_their_points() {
        let mut series = GrowingPoints::default();
        series.extend((0..5_000).map(|i| (i as f32, 1. + (i % 7) as f32)));
        series.extend((5_000..6_000).map(|i| (i as f32, 2.)));
        let (raw, smooth) = (series.snapshot().as_ptr(), smoothed(&series.snapshot(), 0.98).as_ptr());
        for i in 6_000..6_100 {
            series.extend([(i as f32, 3.)]);
            // Same buffers: neither the history nor its smoothed copy was rebuilt.
            assert_eq!(series.snapshot().as_ptr(), raw);
            assert_eq!(smoothed(&series.snapshot(), 0.98).as_ptr(), smooth);
        }

        let old = series.snapshot();
        let old_smooth = smoothed(&old, 0.98);
        series.extend([(6_100., 50.)]);
        let new = series.snapshot();
        let new_smooth = smoothed(&new, 0.98);
        assert_eq!((old.len(), old_smooth.len(), new.len(), new_smooth.len()), (6_100, 6_100, 6_101, 6_101));
        // The older snapshot is still answered, and does not undo what the newer one worked out.
        assert_eq!(bits(&smoothed(&old, 0.98)), bits(&old_smooth));
        assert!(smoothed(&new, 0.98).ptr_eq(&new_smooth));
        assert_eq!(extents(&old).y.1, 7.);
        assert_eq!(extents(&new).y.1, 50.);
    }

    #[test]
    fn results_are_kept_per_series_and_dropped_with_it() {
        let make = || Points::from(vec![(0., 1.), (1., 3.)]);
        let (a, b) = (make(), make());
        let first = smoothed(&a, 0.5);
        assert!(first.ptr_eq(&smoothed(&a, 0.5)) && !first.ptr_eq(&smoothed(&b, 0.5)));
        assert!(!first.ptr_eq(&smoothed(&a, 0.9)));
        let abandoned = Arc::downgrade(&smoothed(&b, 0.5).data);
        drop(b);
        let _ = smoothed(&a, 0.8);
        assert!(abandoned.upgrade().is_none());

        // A chart that is being resized asks for a new column count in every frame. Its other results stay.
        for columns in 0..2 * MEMO_MAX {
            cached_envelope(&a, 0., 1., columns);
            assert!(first.ptr_eq(&smoothed(&a, 0.5)));
        }
        assert!(MEMO.with_borrow(|m| m.entries.len()) <= MEMO_MAX);
    }

    #[test]
    fn smoothing_and_envelopes_skip_broken_samples() {
        let flat: Vec<Point> = (0..10).map(|i| (i as f32, 5.)).collect();
        assert!(ema(&flat, 0.9).iter().all(|p| (p.1 - 5.).abs() < 1e-4));
        let s = ema(&[(0., 2.), (1., f32::NAN), (2., f32::INFINITY), (3., 6.)], 0.5);
        assert!(s.len() == 2 && s.iter().all(finite_pt) && (s[0].1 - 2.).abs() < 1e-4);
        for w in [1., f32::NAN] {
            assert!(ema(&[(0., 3.), (1., 5.)], w).iter().all(|p| p.1.is_finite()));
        }

        let envelope = |points: Vec<Point>, x1, columns| cached_envelope(&points.into(), 0., x1, columns);
        let mut spike: Vec<Point> = (0..1000).map(|i| (i as f32, 1.)).collect();
        spike[500].1 = 9.;
        let e = envelope(spike, 999., 50);
        assert!(e.len() <= 100 && e.iter().any(|p| p.1 == 9.));
        let tail = (0..1000).map(|i| (i as f32, if i < 990 { i as f32 } else { 2. })).collect();
        let e = envelope(tail, 999., 50);
        assert!(e.last() == Some(&(999., 2.)) && e.windows(2).all(|w| w[0].0 <= w[1].0));
        let mut dense: Vec<Point> = (0..400).map(|i| (i as f32, 1.)).collect();
        dense[100..200].iter_mut().for_each(|p| p.1 = f32::NAN);
        dense[399].1 = f32::INFINITY;
        let e = envelope(dense.clone(), 399., 20);
        assert!(!e.is_empty() && e.iter().all(finite_pt) && e.last() == Some(&(398., 1.)));
        assert!(envelope(dense, 399., 0).iter().all(finite_pt));
        assert_eq!(extents(&Points::default()), Extents::NONE);
    }
}
