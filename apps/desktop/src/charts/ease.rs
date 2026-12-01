//! Easing live series updates into place over 240 ms between data revisions.

use std::collections::HashMap;
use std::sync::Arc;
use std::time::Instant;

use folo_ui::{SharedString, Window};

use super::spec::LineChart;

const EASE_MS: f32 = 240.;
const EASE_MAX_POINTS: usize = 512;

/// Shared series point slice.
pub type Points = Arc<Vec<(f32, f32)>>;
type Pts = Points;

struct Ease {
    key: (u64, Vec<SharedString>),
    from: Vec<Option<Pts>>,
    to: Vec<Pts>,
    start: Option<Instant>,
}

thread_local! {
    static EASES: std::cell::RefCell<HashMap<SharedString, Ease>> = std::cell::RefCell::new(HashMap::new());
}

/// Interpolate shared points vertically and slide appended points out from the old tail.
pub fn tween(from: &[(f32, f32)], to: &[(f32, f32)], e: f32) -> Vec<(f32, f32)> {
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

fn same_points(a: &Pts, b: &Pts) -> bool {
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

fn ease_frame(
    id: &SharedString,
    key: (u64, Vec<SharedString>),
    to: &[Pts],
    now: Instant,
    reduce: bool,
) -> Option<Vec<Pts>> {
    let progress = |start: Option<Instant>| {
        start.map_or(1., |s| now.saturating_duration_since(s).as_secs_f32() * 1000. / EASE_MS)
    };
    EASES.with(|m| {
        let mut m = m.borrow_mut();
        let e = m.entry(id.clone()).or_insert_with(|| Ease {
            key: key.clone(),
            from: vec![None; to.len()],
            to: to.to_vec(),
            start: None,
        });
        if reduce {
            *e = Ease { key, from: vec![None; to.len()], to: to.to_vec(), start: None };
            return None;
        }
        let unchanged =
            e.key == key && e.to.len() == to.len() && e.to.iter().zip(to).all(|(a, b)| same_points(a, b));
        if unchanged {
            e.to = to.to_vec();
        } else {
            let p = progress(e.start).min(1.);
            let related = e.key == key && e.to.len() == to.len() && e.from.len() == to.len();
            let from: Vec<Option<Pts>> = if !related {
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
    let to: Vec<Pts> = spec.series.iter().map(|s| s.points.clone()).collect();
    if let Some(pts) = ease_frame(&spec.id, key, &to, now, crate::ui::reduce_motion()) {
        for (s, p) in spec.series.iter_mut().zip(pts) {
            s.points = p;
        }
        window.request_animation_frame();
    }
}

fn ease_out(p: f32) -> f32 {
    1. - (1. - p.clamp(0., 1.)).powi(3)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Duration;

    fn pts(n: usize) -> Pts {
        Arc::new((0..n).map(|i| (i as f32, i as f32)).collect())
    }

    #[test]
    fn tween_moves_shared_points_and_slides_new_ones() {
        let from = [(0.0, 0.0), (1.0, 1.0)];
        let to = [(0.0, 0.0), (1.0, 3.0), (2.0, 5.0)];
        assert_eq!(tween(&from, &to, 0.0), vec![(0.0, 0.0), (1.0, 1.0), (1.0, 1.0)]);
        assert_eq!(tween(&from, &to, 0.5), vec![(0.0, 0.0), (1.0, 2.0), (1.5, 3.0)]);
        assert_eq!(tween(&from, &to, 1.0), to.to_vec());
        assert!(is_append(&from, &to));
        assert!(!is_append(&from, &[(5.0, 0.0), (6.0, 1.0)]) && !is_append(&from, &[(0.0, 0.0)]));
    }

    #[test]
    fn rebuilt_identical_data_never_restarts_easing() {
        let id: SharedString = "test-rebuilt".into();
        let key = || (1u64, vec![SharedString::from("a")]);
        let t0 = Instant::now();
        for _ in 0..4 {
            assert!(ease_frame(&id, key(), &[pts(10)], t0, false).is_none());
        }
        assert!(ease_frame(&id, key(), &[pts(11)], t0, false).is_some());
        let later = t0 + Duration::from_millis(300);
        assert!(ease_frame(&id, key(), &[pts(11)], later, false).is_none());
        assert!(ease_frame(&id, (2, vec!["a".into()]), &[pts(12)], later, false).is_none());
        let long = "test-long".into();
        assert!(ease_frame(&long, key(), &[pts(600)], t0, false).is_none());
        assert!(ease_frame(&long, key(), &[pts(601)], t0, false).is_none());
    }

    #[test]
    fn easing_survives_hidden_series_and_stops_under_reduce_motion() {
        let id: SharedString = "test-hide".into();
        let names =
            |n: usize| (7u64, (0..n).map(|i| SharedString::from(format!("s{i}"))).collect::<Vec<_>>());
        let t0 = Instant::now();
        assert!(ease_frame(&id, names(2), &[pts(10), pts(10)], t0, false).is_none());
        assert!(ease_frame(&id, names(1), &[pts(10)], t0, false).is_none());
        assert!(ease_frame(&id, names(2), &[pts(10), pts(10)], t0, false).is_none());
        assert!(ease_frame(&id, names(2), &[pts(11), pts(11)], t0, false).is_some());
        let mid = t0 + Duration::from_millis(100);
        assert!(ease_frame(&id, names(2), &[pts(11), pts(11)], mid, true).is_none());
        assert!(ease_frame(&id, names(2), &[pts(11), pts(11)], mid, false).is_none());
    }
}
