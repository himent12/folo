//! The demo moving on: entries and loops advance with the clock, and a benchmark's event stream.

use std::collections::HashMap;
use std::sync::Arc;
use std::sync::atomic::Ordering;
use std::sync::mpsc::channel;
use std::time::Duration;

use crate::api::mock::DatasetFixture;
use crate::api::time;
use crate::api::*;

use super::loops::step_loop;
use super::scoring::synthesize_result;
use super::{MockBench, MockBenchData, apply_result, find_bench, snapshot_bench};

fn diff_items<T: Clone + PartialEq>(
    seen: &mut HashMap<String, Option<T>>,
    items: &[T],
    id_of: impl Fn(&T) -> &str,
    wrap: impl Fn(Box<T>) -> BenchEvent,
    updates: &mut Vec<BenchEvent>,
    removed: &mut Vec<BenchEvent>,
) {
    for item in items {
        let id = id_of(item);
        if seen.get(id).and_then(Option::as_ref) != Some(item) {
            seen.insert(id.into(), Some(item.clone()));
            updates.push(wrap(Box::new(item.clone())));
        }
    }
    let gone: Vec<String> = seen
        .iter()
        .filter(|(id, v)| v.is_some() && !items.iter().any(|x| id_of(x) == id.as_str()))
        .map(|(id, _)| id.clone())
        .collect();
    for id in gone {
        seen.insert(id.clone(), None);
        removed.push(BenchEvent::Removed(BenchRemoved { id }));
    }
}

impl MockBench {
    pub fn events(
        this: Arc<Self>,
        id: &str,
        datasets: Vec<DatasetFixture>,
        models: Vec<Model>,
    ) -> ApiResult<BenchSubscription> {
        let initial = this.get(id, (&datasets, &models))?;
        let (tx, rx) = channel();
        let (sub, cancel) = BenchSubscription::new(rx);
        let _ = tx.send(BenchEvent::Bench(Box::new(initial)));
        if this.frozen {
            return Ok(sub);
        }
        let bid = id.to_string();
        let read_snap = move |b: &Self| {
            b.with((&datasets, &models), |d, _, _| {
                let bf = find_bench(&d.benches, &bid)?;
                Ok((
                    snapshot_bench(bf),
                    bf.entries.iter().map(|e| e.entry.clone()).collect::<Vec<_>>(),
                    bf.loops.clone(),
                ))
            })
        };
        let (bench0, entries0, loops0) = read_snap(&this)?;
        let mut seen_bench = Some(bench0);
        let mut seen: HashMap<String, Option<BenchEntry>> =
            entries0.into_iter().map(|e| (e.id.clone(), Some(e))).collect();
        let mut seen_loops: HashMap<String, Option<BenchLoop>> =
            loops0.into_iter().map(|l| (l.id.clone(), Some(l))).collect();
        std::thread::spawn(move || {
            while !cancel.load(Ordering::Relaxed) {
                std::thread::sleep(Duration::from_millis(450));
                if cancel.load(Ordering::Relaxed) {
                    break;
                }
                let Ok((bench_snap, entries, loops)) = read_snap(&this) else { break };
                let (mut out, mut removed) = (Vec::new(), Vec::new());
                diff_items(&mut seen, &entries, |e| &e.id, BenchEvent::Entry, &mut out, &mut removed);
                diff_items(&mut seen_loops, &loops, |l| &l.id, BenchEvent::Loop, &mut out, &mut removed);
                out.extend(removed);
                if seen_bench.as_ref() != Some(&bench_snap) {
                    seen_bench = Some(bench_snap.clone());
                    out.push(BenchEvent::Bench(Box::new(bench_snap)));
                }
                if out.into_iter().any(|ev| tx.send(ev).is_err()) {
                    return;
                }
            }
        });
        Ok(sub)
    }
}

pub(super) fn advance(data: &mut MockBenchData, dt: f64, now: i64) {
    if dt <= 0.0 {
        return;
    }
    for b in &mut data.benches {
        let mut model_slot_busy = false;
        for ef in &mut b.entries {
            let is_model = matches!(ef.entry.contestant, BenchContestant::Model { .. });
            if is_model && ef.entry.status == BenchEntryStatus::Queued && !model_slot_busy {
                ef.entry.status = BenchEntryStatus::Running;
                ef.live = Some((0, dt));
            }
            if let Some((base, t0)) = ef.live
                && ef.entry.status == BenchEntryStatus::Running
            {
                let rate = if is_model { 180.0 } else { 14.0 };
                let done = (base + ((dt - t0).max(0.0) * rate) as u64).min(ef.entry.progress.total);
                ef.entry.progress.done = done;
                if done >= ef.entry.progress.total {
                    ef.entry.status = BenchEntryStatus::Done;
                    ef.entry.finished = Some(time::format(now));
                    ef.live = None;
                    let res = synthesize_result(&b.bench, &b.images, &ef.entry, ef.skill);
                    apply_result(&mut ef.entry, &res);
                    ef.cached_result = Some(res);
                } else {
                    (ef.entry.progress.condition, ef.entry.progress.severity) =
                        pass_at(&b.bench.plan, ef.entry.images, ef.entry.conditions, done);
                }
            }
            model_slot_busy |= is_model && ef.entry.status.is_active();
        }
        for lp in &mut b.loops {
            if let Some(&t0) = b.loop_live.get(&lp.id)
                && lp.status == BenchLoopStatus::Running
            {
                step_loop(lp, dt - t0, now);
            }
        }
    }
}

pub(super) fn pass_at(
    plan: &BenchPlan,
    images: u64,
    conditions: bool,
    done: u64,
) -> (Option<String>, Option<u8>) {
    let pass = (done / images.max(1)) as usize;
    if pass == 0 || !conditions {
        return (None, None);
    }
    plan.conditions
        .iter()
        .flat_map(|c| c.severities.iter().map(move |&s| (c.condition.clone(), s)))
        .nth(pass - 1)
        .map_or((None, None), |(c, s)| (Some(c), Some(s)))
}
