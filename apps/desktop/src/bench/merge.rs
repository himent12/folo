//! Merging a reloaded list with what the stream said since it was asked for, and placing one item.

use std::collections::HashMap;

use crate::api::*;

/// Installs a reloaded list over the one on screen, preserving newer stream updates/removals while
/// letting final end-states win. Returns `(list, differs_in_order)`.
#[allow(clippy::too_many_arguments)]
pub fn merge_snapshot<T: Clone>(
    current: Option<&[T]>,
    fresh: Vec<T>,
    since: u64,
    touched: &HashMap<String, u64>,
    removed: &HashMap<String, u64>,
    id: impl Fn(&T) -> &str,
    ended: impl Fn(&T) -> bool,
    place: impl Fn(&mut Vec<T>, T),
) -> (Vec<T>, bool) {
    let newer = |i: &str| touched.get(i).is_some_and(|&s| s > since);
    let gone = |i: &str| removed.get(i).is_some_and(|&s| s > since);
    let mut differs = false;
    let mut out = Vec::with_capacity(fresh.len());
    for f in fresh {
        if gone(id(&f)) {
            continue;
        }
        match current.and_then(|c| c.iter().find(|x| id(x) == id(&f))) {
            Some(c) if newer(id(&f)) && !(ended(&f) && !ended(c)) => {
                differs |= ended(c) != ended(&f);
                out.push(c.clone());
            }
            _ => out.push(f),
        }
    }
    for c in current.into_iter().flatten() {
        if newer(id(c)) && !gone(id(c)) && !out.iter().any(|o| id(o) == id(c)) {
            differs |= ended(c);
            place(&mut out, c.clone());
        }
    }
    (out, differs)
}

fn upsert_active<T>(
    list: &mut Vec<T>,
    item: T,
    id: impl Fn(&T) -> &str,
    active: impl Fn(&T) -> bool,
    insert_at: impl Fn(&[T]) -> usize,
) {
    if let Some(old) = list.iter_mut().find(|x| id(x) == id(&item)) {
        if !active(old) && active(&item) {
            return;
        }
        *old = item;
    } else {
        let at = insert_at(list);
        list.insert(at, item);
    }
}

/// Inserts `e` first among unfinished entries, or replaces its old version in place.
pub fn upsert_entry(list: &mut Vec<BenchEntry>, e: BenchEntry) {
    upsert_active(
        list,
        e,
        |x| x.id.as_str(),
        |x| x.status.is_active(),
        |l| l.iter().position(|x| x.status != BenchEntryStatus::Done).unwrap_or(l.len()),
    );
}

/// Inserts `l` first (newest first), or replaces its old version in place.
pub fn upsert_loop(list: &mut Vec<BenchLoop>, l: BenchLoop) {
    upsert_active(list, l, |x| x.id.as_str(), |x| x.status.is_active(), |_| 0);
}

#[cfg(test)]
mod tests {
    use super::*;

    fn entry(id: &str, status: BenchEntryStatus) -> BenchEntry {
        BenchEntry {
            id: id.into(),
            bench_id: "bn_1".into(),
            name: id.into(),
            contestant: BenchContestant::External,
            status,
            created: "2026-11-10T00:00:00.000Z".into(),
            finished: None,
            progress: BenchProgress::default(),
            images: 10,
            conditions: true,
            scored: true,
            fingerprint: "f".into(),
            missing_classes: vec![],
            score: None,
            map50_95: None,
            ci95: None,
            conditions_run: 0,
            speed: None,
            usage: None,
            error: None,
            hint: None,
        }
    }

    fn merge(
        current: &[BenchEntry],
        fresh: Vec<BenchEntry>,
        since: u64,
        touched: &[(&str, u64)],
        removed: &[(&str, u64)],
    ) -> (Vec<BenchEntry>, bool) {
        let map = |v: &[(&str, u64)]| v.iter().map(|(k, s)| (k.to_string(), *s)).collect::<HashMap<_, _>>();
        merge_snapshot(
            Some(current),
            fresh,
            since,
            &map(touched),
            &map(removed),
            |e: &BenchEntry| e.id.as_str(),
            |e| !e.status.is_active(),
            upsert_entry,
        )
    }

    #[test]
    fn an_older_snapshot_never_undoes_what_the_stream_said() {
        use BenchEntryStatus::*;
        let current = vec![entry("a", Done), entry("b", Done)];
        let (list, again) = merge(&current, vec![entry("a", Done), entry("b", Running)], 3, &[("b", 4)], &[]);
        assert_eq!((list[1].status, again), (Done, true));
        let mut ahead = entry("c", Running);
        ahead.progress.done = 9;
        let (list, again) = merge(&[ahead], vec![entry("c", Running)], 3, &[("c", 5)], &[]);
        assert_eq!((list[0].progress.done, again), (9, false));
        let (list, _) = merge(&[entry("d", Running)], vec![entry("d", Failed)], 3, &[("d", 4)], &[]);
        assert_eq!(list[0].status, Failed);
        let (list, _) = merge(
            &[entry("e", Queued)],
            vec![entry("a", Done), entry("gone", Done)],
            3,
            &[("e", 6), ("gone", 5)],
            &[("gone", 5)],
        );
        assert_eq!(list.iter().map(|e| e.id.as_str()).collect::<Vec<_>>(), ["a", "e"]);
        let (list, again) = merge(&[entry("x", Running)], vec![entry("y", Done)], 9, &[("x", 4)], &[]);
        assert_eq!((list.len(), list[0].id.as_str(), again), (1, "y", false));
    }

    #[test]
    fn an_ended_entry_or_loop_never_runs_again() {
        let mut list = vec![entry("a", BenchEntryStatus::Done)];
        upsert_entry(&mut list, entry("a", BenchEntryStatus::Running));
        assert_eq!(list[0].status, BenchEntryStatus::Done);
    }

    #[test]
    fn new_entries_go_first_among_the_unfinished() {
        use BenchEntryStatus::*;
        let mut list = vec![entry("a", Done), entry("b", Done), entry("c", Failed)];
        upsert_entry(&mut list, entry("d", Queued));
        assert_eq!(list.iter().map(|e| e.id.as_str()).collect::<Vec<_>>(), ["a", "b", "d", "c"]);
        upsert_entry(&mut list, entry("d", Running));
        assert_eq!((list[2].status, list.len()), (Running, 4));
    }
}
