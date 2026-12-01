//! Data reduction: debiased EMA smoothing and per-column min/max envelopes, memoised weakly per allocation.

use std::sync::{Arc, Weak};

use super::cursor::finite_pt;
use super::ease::Points;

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

type Memo = Vec<(Weak<Vec<(f32, f32)>>, [u32; 4], Points)>;

thread_local! {
    static MEMO: std::cell::RefCell<Memo> = const { std::cell::RefCell::new(Vec::new()) };
}

pub(super) fn memo(
    src: &Points,
    params: [u32; 4],
    f: impl FnOnce(&[(f32, f32)]) -> Vec<(f32, f32)>,
) -> Points {
    MEMO.with(|m| {
        let mut m = m.borrow_mut();
        m.retain(|(w, _, _)| w.strong_count() > 0);
        if let Some((_, _, v)) =
            m.iter().find(|(w, p, _)| *p == params && w.upgrade().is_some_and(|a| Arc::ptr_eq(&a, src)))
        {
            return v.clone();
        }
        let v = Arc::new(f(src));
        if m.len() > 256 {
            m.remove(0);
        }
        m.push((Arc::downgrade(src), params, v.clone()));
        v
    })
}

/// Memoised EMA of `points` per allocation and smoothing weight.
pub fn smoothed(points: &Points, w: f32) -> Points {
    memo(points, [0, w.to_bits(), 0, 0], |p| ema(p, w))
}

pub(super) fn cached_envelope(points: &Points, x0: f32, x1: f32, columns: usize) -> Points {
    memo(points, [1, x0.to_bits(), x1.to_bits(), columns as u32], |p| envelope(p, x0, x1, columns))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ema_is_debiased() {
        let pts: Vec<(f32, f32)> = (0..10).map(|i| (i as f32, 5.0)).collect();
        assert!(ema(&pts, 0.9).iter().all(|p| (p.1 - 5.0).abs() < 1e-4));
    }

    #[test]
    fn envelope_keeps_extremes() {
        let mut pts: Vec<(f32, f32)> = (0..1000).map(|i| (i as f32, 1.0)).collect();
        pts[500].1 = 9.0;
        let e = envelope(&pts, 0.0, 999.0, 50);
        assert!(e.len() <= 100 && e.iter().any(|p| p.1 == 9.0));
    }

    #[test]
    fn envelope_ends_at_the_last_point() {
        let pts: Vec<(f32, f32)> =
            (0..1000).map(|i| (i as f32, if i < 990 { i as f32 } else { 2.0 })).collect();
        let e = envelope(&pts, 0.0, 999.0, 50);
        assert_eq!(e.last(), Some(&(999.0, 2.0)));
        assert!(e.windows(2).all(|w| w[0].0 <= w[1].0));
    }

    #[test]
    fn memo_follows_the_allocation() {
        let a = Arc::new(vec![(0.0, 1.0), (1.0, 3.0)]);
        let s1 = smoothed(&a, 0.5);
        assert!(Arc::ptr_eq(&s1, &smoothed(&a, 0.5)));
        let b = Arc::new(vec![(0.0, 1.0), (1.0, 3.0)]);
        assert!(!Arc::ptr_eq(&s1, &smoothed(&b, 0.5)) && !Arc::ptr_eq(&s1, &smoothed(&a, 0.9)));
    }

    #[test]
    fn ema_and_envelope_skip_non_finite_values() {
        let s = ema(&[(0.0, 2.0), (1.0, f32::NAN), (2.0, f32::INFINITY), (3.0, 6.0)], 0.5);
        assert!(s.len() == 2 && s.iter().all(finite_pt) && (s[0].1 - 2.0).abs() < 1e-4);
        assert!(ema(&[(0.0, 3.0), (1.0, 5.0)], 1.0).iter().all(|p| p.1.is_finite()));
        assert!(ema(&[(0.0, 3.0), (1.0, 5.0)], f32::NAN).iter().all(|p| p.1.is_finite()));
        let mut dense: Vec<(f32, f32)> = (0..400).map(|i| (i as f32, 1.0)).collect();
        for p in &mut dense[100..200] {
            p.1 = f32::NAN;
        }
        dense[399].1 = f32::INFINITY;
        let env = envelope(&dense, 0.0, 399.0, 20);
        assert!(!env.is_empty() && env.iter().all(finite_pt) && env.last() == Some(&(398.0, 1.0)));
        assert!(envelope(&dense, 0.0, 399.0, 0).iter().all(|p| p.1.is_finite()));
    }
}
