//! Entries: starting (model, agent, external), stopping, reading results, deleting, and shared helpers.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

use folo_api::{
    BenchContestant, BenchContestantSpec, BenchEntry, BenchEntryImage, BenchEntryImagePage, BenchEntryStatus,
    BenchEvent, BenchProgress, BenchRemoved, BenchResult, StartBenchEntry,
};

use crate::error::{Error, Result};
use crate::label::check_name;
use crate::store::Store;
use crate::util::{fnv1a, rfc3339, unique_id, unix_now};

use super::benchmarks::bench_image;
use super::model::{Engine, Job, Resolved};
use super::state::{EntryState, Slot, State, lock, next_created};
use super::{Benches, agent, bad_query, external, invalid, model, state};

pub(super) fn enqueue_model(
    engine: &Engine,
    slot: &Arc<Slot>,
    resolved: Resolved,
    name: Option<String>,
    max_images: Option<u32>,
    conditions: bool,
    requested_id: Option<String>,
) -> Result<BenchEntry> {
    let mut state = slot.live()?;
    let images = entry_images(max_images, state.file.images.len(), state.file.images.len())?;
    let total = (images * model::passes(&state.file.plan, conditions).len()) as u64;
    let mut entry = new_entry(
        &state,
        requested_id,
        name.unwrap_or(resolved.name),
        resolved.contestant,
        BenchEntryStatus::Queued,
        images,
        total,
    )?;
    (entry.conditions, entry.missing_classes) = (conditions, resolved.missing);
    let cancel = Arc::new(AtomicBool::new(false));
    add_entry(slot, &mut state, entry.clone(), cancel.clone(), None, None)?;
    drop(state);
    let job =
        Job { slot: slot.clone(), entry: entry.id.clone(), model: resolved.spec, images, conditions, cancel };
    if let Err(job) = engine.push(job) {
        model::finish_entry(&job.slot, &job.entry, true, Ok(None));
        let cur = slot.live().ok().and_then(|s| s.entry(&entry.id).ok().map(|e| e.entry.clone()));
        return Ok(cur.unwrap_or(entry));
    }
    Ok(entry)
}

pub(super) fn stop_entry_in(engine: &Engine, slot: &Slot, id: &str) -> Result<BenchEntry> {
    let mut state = slot.live()?;
    let e = state.entry(id)?;
    let (mut entry, mut unqueued) = (e.entry.clone(), None);
    let ends = if e.open.is_some() {
        entry.status = BenchEntryStatus::Stopped;
        true
    } else {
        match e.entry.status {
            BenchEntryStatus::Queued => {
                unqueued = engine.unqueue(&slot.id, id);
                let ok = unqueued.is_some();
                entry.status = if ok { BenchEntryStatus::Stopped } else { BenchEntryStatus::Stopping };
                ok
            }
            BenchEntryStatus::Running => {
                entry.status = BenchEntryStatus::Stopping;
                false
            }
            BenchEntryStatus::Stopping => return Ok(entry),
            s => {
                let msg = format!("entry '{id}' has already ended ({})", status_name(s));
                let hint =
                    "nothing to stop; GET /api/bench/benchmarks/{id}/entries/{entry_id} has its result";
                return Err(Error::conflict("bench_entry_not_active", msg).hint(hint));
            }
        }
    };
    if ends {
        entry.finished = Some(rfc3339(unix_now()));
    }
    if let Err(err) = slot.save_entry(&state, &entry, None) {
        if let Some(job) = unqueued
            && let Err(job) = engine.push(job)
        {
            drop(state);
            model::finish_entry(&job.slot, &job.entry, true, Ok(None));
        }
        return Err(err);
    }
    let e = state.entry_mut(id).expect("looked up above");
    e.cancel.store(true, Ordering::SeqCst);
    if let Some(fill) = e.open.take() {
        lock(&fill).closed = true;
    }
    e.entry = entry.clone();
    slot.emit(BenchEvent::Entry(Box::new(entry.clone())));
    if ends {
        slot.emit_bench(&state);
    }
    Ok(entry)
}

fn stop_open_entry_in(slot: &Slot, id: &str, delete: bool) -> Result<BenchEntry> {
    let mut state = slot.live()?;
    let e = state.entry(id)?;
    let Some(fill) = e.open.clone() else { return Err(external::not_open(id, &e.entry)) };
    let mut f = lock(&fill);
    if f.closed {
        return Err(external::not_open(id, &e.entry));
    }
    let mut entry = e.entry.clone();
    (entry.status, entry.finished) = (BenchEntryStatus::Stopped, Some(rfc3339(unix_now())));
    if delete {
        slot.remove_item("entries", id)?;
    } else {
        slot.save_entry(&state, &entry, None)?;
    }
    f.closed = true;
    drop(f);
    let e = state.entry_mut(id).expect("looked up above");
    e.cancel.store(true, Ordering::SeqCst);
    e.open = None;
    if delete {
        remove_in_memory(slot, &mut state, id);
    } else {
        e.entry = entry.clone();
        slot.emit(BenchEvent::Entry(Box::new(entry.clone())));
        slot.emit_bench(&state);
    }
    Ok(entry)
}

fn remove_in_memory(slot: &Slot, state: &mut State, id: &str) {
    state.entries.retain(|e| e.entry.id != id);
    slot.emit(BenchEvent::Removed(BenchRemoved { id: id.to_string() }));
    slot.emit_bench(state);
}

pub(super) fn check_entry_id(id: &str) -> Result<String> {
    let ok = id.strip_prefix("be_").is_some_and(|r| {
        (4..=48).contains(&r.len()) && r.bytes().all(|b| b.is_ascii_lowercase() || b.is_ascii_digit())
    });
    if !ok {
        let msg =
            format!("entry_id '{id}' must start with `be_` followed by 4 to 48 lowercase letters or digits");
        return Err(bad_query(msg));
    }
    Ok(id.to_string())
}

pub(super) fn check_entry_id_free(state: &State, id: &str) -> Result<()> {
    if state.entries.iter().any(|e| e.entry.id == id) {
        let msg = format!("entry_id '{id}' already exists on benchmark '{}'", state.file.id);
        return Err(bad_query(msg).hint("pick a fresh entry_id or omit it to let the server choose one"));
    }
    Ok(())
}

pub(super) fn status_name(s: BenchEntryStatus) -> &'static str {
    match s {
        BenchEntryStatus::Queued => "queued",
        BenchEntryStatus::Running => "running",
        BenchEntryStatus::Stopping => "stopping",
        BenchEntryStatus::Done => "done",
        BenchEntryStatus::Failed => "failed",
        BenchEntryStatus::Stopped => "stopped",
    }
}

pub(super) fn entry_images(max_images: Option<u32>, images: usize, default: usize) -> Result<usize> {
    match max_images {
        Some(0) => Err(invalid("max_images must be at least 1")),
        Some(n) => Ok((n as usize).min(images)),
        None => Ok(default.min(images)),
    }
}

pub(super) fn new_entry(
    state: &State,
    requested_id: Option<String>,
    name: String,
    contestant: BenchContestant,
    status: BenchEntryStatus,
    images: usize,
    total: u64,
) -> Result<BenchEntry> {
    let id = match requested_id {
        Some(id) => {
            check_entry_id_free(state, &id)?;
            id
        }
        None => unique_id("be", fnv1a(name.as_bytes()) ^ unix_now().to_bits(), |id| {
            state.entries.iter().any(|e| e.entry.id == id)
        }),
    };
    let created = next_created(state.entries.iter().map(|e| e.entry.created.as_str()));
    Ok(BenchEntry {
        id,
        bench_id: state.file.id.clone(),
        name,
        contestant,
        status,
        created,
        finished: None,
        progress: BenchProgress { total, ..Default::default() },
        images: images as u64,
        conditions: false,
        scored: true,
        fingerprint: state.fingerprint.clone(),
        missing_classes: Vec::new(),
        score: None,
        map50_95: None,
        ci95: None,
        conditions_run: 0,
        speed: None,
        usage: None,
        error: None,
        hint: None,
    })
}

pub(super) fn add_entry(
    slot: &Slot,
    state: &mut State,
    entry: BenchEntry,
    cancel: Arc<AtomicBool>,
    parts: Option<(&state::ResultParts, &[state::ImageOutcome])>,
    open: Option<Arc<Mutex<external::Filling>>>,
) -> Result<()> {
    slot.save_entry(state, &entry, parts)?;
    state.entries.push(EntryState { entry: entry.clone(), cancel, open });
    slot.emit(BenchEvent::Entry(Box::new(entry)));
    slot.emit_bench(state);
    Ok(())
}

impl Benches {
    /// `GET /api/bench/benchmarks/{id}/entries`.
    pub fn entries(&self, id: &str) -> Result<Vec<BenchEntry>> {
        Ok(self.slot(id)?.live()?.leaderboard())
    }
    /// `GET /api/bench/benchmarks/{id}/entries/{entry_id}`.
    pub fn entry(&self, id: &str, entry_id: &str) -> Result<BenchEntry> {
        Ok(self.slot(id)?.live()?.entry(entry_id)?.entry.clone())
    }
    /// `POST /api/bench/benchmarks/{id}/entries`.
    pub fn start_entry(&self, store: &dyn Store, id: &str, req: StartBenchEntry) -> Result<BenchEntry> {
        self.start_entry_with_id(store, id, req, None)
    }

    /// `POST /api/bench/benchmarks/{id}/entries[?entry_id=<id>]`.
    pub fn start_entry_with_id(
        &self,
        store: &dyn Store,
        id: &str,
        req: StartBenchEntry,
        entry_id: Option<String>,
    ) -> Result<BenchEntry> {
        let req_id = entry_id.as_deref().map(check_entry_id).transpose()?;
        let slot = self.slot(id)?;
        let name =
            req.name.as_deref().map(str::trim).filter(|n| !n.is_empty()).map(check_name).transpose()?;
        match req.contestant {
            BenchContestantSpec::External { scored, open, predictions } => {
                if req.max_images.is_some() || req.conditions.is_some() {
                    return Err(invalid(
                        "max_images and conditions are not for an external contestant: its predictions say what it ran",
                    ));
                }
                let name = name.ok_or_else(|| invalid("name is required for an external contestant"))?;
                external::start(&slot, name, scored, open, predictions, req_id)
            }
            BenchContestantSpec::Model { model_id } => {
                let classes = slot.live()?.file.classes.clone();
                let resolved = model::resolve(&store.get_model(&model_id)?, &classes)?;
                let conds = req.conditions.unwrap_or(true);
                enqueue_model(&self.engine, &slot, resolved, name, req.max_images, conds, req_id)
            }
            BenchContestantSpec::Agent { agent: agent_id, model, effort } => {
                let conds = req.conditions.unwrap_or(false);
                agent::start(self, store, &slot, agent_id, model, effort, name, req.max_images, conds, req_id)
            }
        }
    }

    /// `POST …/entries/{entry_id}/predictions`.
    pub fn add_predictions(
        &self,
        id: &str,
        entry_id: &str,
        predictions: Vec<folo_api::BenchPrediction>,
    ) -> Result<BenchEntry> {
        external::add(&*self.slot(id)?, entry_id, predictions)
    }
    /// `POST …/entries/{entry_id}/finish`.
    pub fn finish_open(&self, id: &str, entry_id: &str) -> Result<BenchEntry> {
        external::finish(&*self.slot(id)?, entry_id)
    }
    /// `POST …/entries/{entry_id}/stop`.
    pub fn stop_entry(&self, id: &str, entry_id: &str) -> Result<BenchEntry> {
        stop_entry_in(&self.engine, &*self.slot(id)?, entry_id)
    }
    /// `POST …/entries/{entry_id}/stop?only_if_open=true`.
    pub fn stop_open_entry(&self, id: &str, entry_id: &str) -> Result<BenchEntry> {
        stop_open_entry_in(&*self.slot(id)?, entry_id, false)
    }
    /// `POST …/entries/{entry_id}/stop?only_if_open=true&delete=true`.
    pub fn discard_open_entry(&self, id: &str, entry_id: &str) -> Result<BenchEntry> {
        stop_open_entry_in(&*self.slot(id)?, entry_id, true)
    }

    /// `GET …/entries/{entry_id}/result`.
    pub fn result(&self, id: &str, entry_id: &str) -> Result<BenchResult> {
        let slot = self.slot(id)?;
        let entry = done_entry(&slot, entry_id)?;
        let r = slot
            .read_entry(entry_id)?
            .result
            .ok_or_else(|| Error::internal(format!("entry '{entry_id}' has no result on disk")))?;
        Ok(BenchResult {
            entry,
            accuracy: r.accuracy,
            robustness: r.robustness,
            calibration: r.calibration,
            localization: r.localization,
            self_labeling: r.self_labeling,
        })
    }

    /// `GET …/entries/{entry_id}/images`.
    pub fn entry_images(
        &self,
        id: &str,
        entry_id: &str,
        worst: bool,
        offset: u64,
        limit: u64,
    ) -> Result<BenchEntryImagePage> {
        let slot = self.slot(id)?;
        done_entry(&slot, entry_id)?;
        let file = slot.read_entry(entry_id)?;
        let conf = file.result.as_ref().map(state::ResultParts::images_conf);
        let mut outcomes = file.images;
        if worst {
            outcomes.sort_by_key(|o| std::cmp::Reverse(o.missed + o.wrong));
        }
        let state = slot.live()?;
        let (skip, take) = (offset.min(usize::MAX as u64) as usize, limit.min(usize::MAX as u64) as usize);
        let images = outcomes
            .into_iter()
            .skip(skip)
            .take(take)
            .filter_map(|o| {
                let im = state.file.image(&o.image)?;
                let image = bench_image(im, None).ok()?;
                Some(BenchEntryImage { image, detections: o.detections, missed: o.missed, wrong: o.wrong })
            })
            .collect();
        Ok(BenchEntryImagePage { total: file.entry.images, conf, images })
    }

    /// `DELETE …/entries/{entry_id}`.
    pub fn delete_entry(&self, id: &str, entry_id: &str) -> Result<()> {
        let slot = self.slot(id)?;
        let mut state = slot.live()?;
        let st = state.entry(entry_id)?.entry.status;
        if st.is_active() {
            let msg = format!("entry '{entry_id}' is still {}", status_name(st));
            let hint = "stop it first: POST /api/bench/benchmarks/{id}/entries/{entry_id}/stop";
            return Err(Error::conflict("bench_entry_active", msg).hint(hint));
        }
        if let Some(l) = state.loops.iter().find(|l| {
            l.lp.status.is_active()
                && l.lp.generations.iter().any(|g| g.entry_id.as_deref() == Some(entry_id))
        }) {
            let msg = format!("loop '{}' is running and uses entry '{entry_id}'", l.lp.id);
            return Err(Error::conflict("bench_entry_in_loop", msg)
                .hint("delete it once the loop has ended, or stop the loop"));
        }
        slot.remove_item("entries", entry_id)?;
        remove_in_memory(&slot, &mut state, entry_id);
        Ok(())
    }
}

fn done_entry(slot: &Slot, entry_id: &str) -> Result<BenchEntry> {
    let state = slot.live()?;
    let e = state.entry(entry_id)?;
    if e.entry.status != BenchEntryStatus::Done {
        let msg =
            format!("entry '{entry_id}' is {}: it has a result once it is done", status_name(e.entry.status));
        return Err(Error::conflict("bench_entry_not_done", msg));
    }
    Ok(e.entry.clone())
}
