//! Benchmark storage (`bench.json`, `entries/<id>.json`, `loops/<id>.json`), in-memory state, and SSE channel.

use std::path::{Path, PathBuf};
use std::sync::atomic::AtomicBool;
use std::sync::{Arc, Mutex, MutexGuard};

use axum::http::StatusCode;
use folo_api::{
    BBox, Bench, BenchAccuracy, BenchBest, BenchCalibration, BenchDetection, BenchEntry, BenchEntryStatus,
    BenchEvent, BenchLocalization, BenchLoop, BenchLoopStatus, BenchPlan, BenchRobustness, BenchSelfLabeling,
    BenchSource,
};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use tokio::sync::broadcast;

use crate::error::{Error, Result};
use crate::index::write_atomic;
use crate::store::SseFrame;
use crate::util::{parse_rfc3339_millis, rfc3339, rfc3339_millis, unix_now};

/// Layout version of benchmark JSON files.
pub const VERSION: u32 = 1;
const EVENT_BUFFER: usize = 1024;
/// Failure message for entries left active across a server restart.
pub const SERVER_STOPPED_ENTRY: &str = "the server stopped before the entry finished";
/// Failure message for loops left active across a server restart.
pub const SERVER_STOPPED_LOOP: &str = "the server stopped";

pub(super) fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(std::sync::PoisonError::into_inner)
}

pub(super) fn next_created<'a>(existing: impl IntoIterator<Item = &'a str>) -> String {
    let last = existing.into_iter().filter_map(parse_rfc3339_millis).max();
    let now = (unix_now() * 1000.0) as i64;
    rfc3339_millis(last.map_or(now, |l| now.max(l + 1)))
}

/// Stored benchmark image metadata (`images/<file>`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ImageRecord {
    pub id: String,
    pub file: String,
    pub width: u32,
    pub height: u32,
    pub bytes: u64,
    pub sha256: String,
    pub boxes: Vec<BBox>,
}

/// Persisted `bench.json`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct BenchFile {
    pub version: u32,
    pub id: String,
    pub name: String,
    pub description: String,
    pub classes: Vec<String>,
    pub created: String,
    pub source: BenchSource,
    pub source_name: String,
    pub seed: u64,
    pub plan: BenchPlan,
    pub images: Vec<ImageRecord>,
}

impl BenchFile {
    /// True boxes per class.
    pub fn class_boxes(&self) -> Vec<u64> {
        let mut counts = vec![0u64; self.classes.len()];
        for b in self.images.iter().flat_map(|i| &i.boxes) {
            if let Some(c) = counts.get_mut(b.class as usize) {
                *c += 1;
            }
        }
        counts
    }

    /// Finds image `id`.
    pub fn image(&self, id: &str) -> Option<&ImageRecord> {
        self.images.iter().find(|i| i.id == id)
    }
}

/// SHA-256 hex fingerprint over engine version, seed, classes, image hashes/dims/boxes, and plan parameters.
pub fn fingerprint(file: &BenchFile) -> String {
    let mut h = Sha256::new();
    let len = |h: &mut Sha256, n: usize| h.update((n as u64).to_le_bytes());
    let feed = |h: &mut Sha256, b: &[u8]| {
        len(h, b.len());
        h.update(b);
    };
    h.update(b"folo-bench-v1\0");
    h.update(folo_bench::ENGINE_VERSION.to_le_bytes());
    h.update(file.seed.to_le_bytes());
    len(&mut h, file.classes.len());
    file.classes.iter().for_each(|c| feed(&mut h, c.as_bytes()));
    len(&mut h, file.images.len());
    for im in &file.images {
        h.update(im.sha256.as_bytes());
        h.update(im.width.to_le_bytes());
        h.update(im.height.to_le_bytes());
        len(&mut h, im.boxes.len());
        for b in &im.boxes {
            h.update(b.class.to_le_bytes());
            [b.x1, b.y1, b.x2, b.y2].iter().for_each(|v| h.update(v.to_bits().to_le_bytes()));
        }
    }
    len(&mut h, file.plan.conditions.len());
    for pc in &file.plan.conditions {
        feed(&mut h, pc.condition.as_bytes());
        feed(&mut h, &pc.severities);
        h.update(pc.weight.to_bits().to_le_bytes());
    }
    hex(&h.finalize())
}

/// Lowercase hex encoding.
pub fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}

/// Persisted result payload for a finished entry.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ResultParts {
    pub accuracy: BenchAccuracy,
    pub robustness: Option<BenchRobustness>,
    pub calibration: Option<BenchCalibration>,
    pub localization: BenchLocalization,
    pub self_labeling: BenchSelfLabeling,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub images_conf: Option<f32>,
}

impl ResultParts {
    /// Confidence threshold at which per-image outcomes were taken.
    pub fn images_conf(&self) -> f32 {
        self.images_conf.unwrap_or(self.accuracy.best_conf)
    }
}

/// Per-image detection outcome for a finished entry.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ImageOutcome {
    pub image: String,
    pub detections: Vec<BenchDetection>,
    pub missed: u32,
    pub wrong: u32,
}

/// Persisted `entries/<id>.json`.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct EntryFile {
    pub version: u32,
    pub entry: BenchEntry,
    #[serde(default)]
    pub result: Option<ResultParts>,
    #[serde(default)]
    pub images: Vec<ImageOutcome>,
}

#[derive(Deserialize)]
struct EntryHead {
    version: u32,
    entry: BenchEntry,
}

/// Persisted `loops/<id>.json`.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct LoopFile {
    pub version: u32,
    #[serde(rename = "loop")]
    pub lp: BenchLoop,
}

/// In-memory entry state.
pub struct EntryState {
    pub entry: BenchEntry,
    pub cancel: Arc<AtomicBool>,
    pub open: Option<Arc<Mutex<super::external::Filling>>>,
}

/// In-memory loop state.
pub struct LoopState {
    pub lp: BenchLoop,
    pub cancel: Arc<AtomicBool>,
}

/// Benchmark state guarded by [`Slot::lock`].
pub struct State {
    pub file: BenchFile,
    pub fingerprint: String,
    pub entries: Vec<EntryState>,
    pub loops: Vec<LoopState>,
    pub deleted: bool,
}

impl State {
    /// API representation of the benchmark.
    pub fn bench(&self) -> Bench {
        let f = &self.file;
        let refs: Vec<&BenchEntry> = self.entries.iter().map(|e| &e.entry).collect();
        let best = ranked(&refs, &self.fingerprint)
            .first()
            .filter(|e| e.status == BenchEntryStatus::Done && e.fingerprint == self.fingerprint)
            .map(|e| BenchBest {
                entry_id: e.id.clone(),
                name: e.name.clone(),
                score: e.score.as_ref().map_or(0.0, |s| s.total),
                partial: e.score.as_ref().is_some_and(|s| s.partial),
            });
        Bench {
            id: f.id.clone(),
            name: f.name.clone(),
            description: f.description.clone(),
            classes: f.classes.clone(),
            created: f.created.clone(),
            source: f.source.clone(),
            source_name: f.source_name.clone(),
            images: f.images.len() as u64,
            boxes: f.images.iter().map(|i| i.boxes.len() as u64).sum(),
            class_boxes: f.class_boxes(),
            plan: f.plan.clone(),
            seed: f.seed,
            fingerprint: self.fingerprint.clone(),
            entries: self.entries.len() as u64,
            best,
            active: self.busy(),
        }
    }

    pub fn entry(&self, id: &str) -> Result<&EntryState> {
        self.entries.iter().find(|e| e.entry.id == id).ok_or_else(|| entry_not_found(&self.file.id, id))
    }
    pub fn entry_mut(&mut self, id: &str) -> Option<&mut EntryState> {
        self.entries.iter_mut().find(|e| e.entry.id == id)
    }
    pub fn lp(&self, id: &str) -> Result<&LoopState> {
        self.loops.iter().find(|l| l.lp.id == id).ok_or_else(|| loop_not_found(&self.file.id, id))
    }
    pub fn lp_mut(&mut self, id: &str) -> Option<&mut LoopState> {
        self.loops.iter_mut().find(|l| l.lp.id == id)
    }
    pub fn leaderboard(&self) -> Vec<BenchEntry> {
        let refs: Vec<&BenchEntry> = self.entries.iter().map(|e| &e.entry).collect();
        ranked(&refs, &self.fingerprint).into_iter().cloned().collect()
    }
    pub fn busy(&self) -> bool {
        self.entries.iter().any(|e| e.entry.status.is_active())
            || self.loops.iter().any(|l| l.lp.status.is_active())
    }
    pub fn frozen_by(&self) -> Option<&BenchEntry> {
        self.entries
            .iter()
            .map(|e| &e.entry)
            .find(|e| e.status == BenchEntryStatus::Done || e.status.is_active())
    }
    pub fn active_loop(&self) -> Option<&BenchLoop> {
        self.loops.iter().map(|l| &l.lp).find(|l| l.status.is_active())
    }
}

/// Leaderboard ranking: complete done, partial done, other-fingerprint done (each score desc, oldest tie-break),
/// then unfinished newest first.
pub fn ranked<'a>(entries: &[&'a BenchEntry], fingerprint: &str) -> Vec<&'a BenchEntry> {
    let group = |e: &BenchEntry| match (&e.score, e.status) {
        (_, BenchEntryStatus::Done) if e.fingerprint != fingerprint => 2,
        (Some(s), BenchEntryStatus::Done) if !s.partial => 0,
        (_, BenchEntryStatus::Done) => 1,
        _ => 3,
    };
    let total = |e: &BenchEntry| e.score.as_ref().map_or(0.0, |s| s.total);
    let age = |a: &BenchEntry, b: &BenchEntry| {
        (parse_rfc3339_millis(&a.created), &a.created, &a.id).cmp(&(
            parse_rfc3339_millis(&b.created),
            &b.created,
            &b.id,
        ))
    };
    let mut order = entries.to_vec();
    order.sort_by(|a, b| {
        group(a).cmp(&group(b)).then_with(|| {
            if group(a) == 3 { age(b, a) } else { total(b).total_cmp(&total(a)).then_with(|| age(a, b)) }
        })
    });
    order
}

/// `404 bench_not_found`.
pub fn bench_not_found(id: &str) -> Error {
    Error::new(StatusCode::NOT_FOUND, "bench_not_found", format!("benchmark '{id}' does not exist"))
        .hint("GET /api/bench/benchmarks lists the benchmarks that exist")
}

fn sub_not_found(code: &str, noun: &str, plural: &str, bench: &str, id: &str) -> Error {
    Error::new(StatusCode::NOT_FOUND, code, format!("benchmark '{bench}' has no {noun} '{id}'"))
        .hint(format!("GET /api/bench/benchmarks/{{id}}/{plural} lists its {plural}"))
}

pub fn entry_not_found(bench: &str, id: &str) -> Error {
    sub_not_found("bench_entry_not_found", "entry", "entries", bench, id)
}
pub fn loop_not_found(bench: &str, id: &str) -> Error {
    sub_not_found("bench_loop_not_found", "loop", "loops", bench, id)
}
pub fn image_not_found(bench: &str, id: &str) -> Error {
    sub_not_found("image_not_found", "image", "images", bench, id)
}

/// A live benchmark slot holding its directory, mutex state, and SSE broadcast channel.
pub struct Slot {
    pub id: String,
    pub dir: PathBuf,
    state: Mutex<State>,
    events: broadcast::Sender<SseFrame>,
}

impl Slot {
    pub fn new(dir: PathBuf, state: State) -> Slot {
        let events = broadcast::channel(EVENT_BUFFER).0;
        Slot { id: state.file.id.clone(), dir, state: Mutex::new(state), events }
    }

    pub fn readable(bytes: &[u8]) -> bool {
        serde_json::from_slice::<BenchFile>(bytes).is_ok_and(|f| f.version == VERSION)
    }

    /// Loads `bench.json`, entries, and loops from `dir`, recovering records left active by a previous process.
    pub fn load(dir: PathBuf) -> Result<Slot> {
        let path = dir.join("bench.json");
        let file: BenchFile = read_json(&path)?;
        if file.version != VERSION {
            let msg =
                format!("reading {}: version {} is not one this server reads", path.display(), file.version);
            return Err(Error::internal(msg));
        }
        let now = rfc3339(unix_now());
        let (entries, closed_e) = load_records(
            "benchmark entry",
            &dir.join("entries"),
            |h: &EntryHead| (h.version, h.entry.id.as_str()),
            |h| {
                let mut e = h.entry;
                let active = e.status.is_active();
                if active {
                    if e.status == BenchEntryStatus::Stopping {
                        e.status = BenchEntryStatus::Stopped;
                    } else {
                        e.status = BenchEntryStatus::Failed;
                        e.error = Some(SERVER_STOPPED_ENTRY.into());
                        e.hint =
                            Some("start the entry again: POST /api/bench/benchmarks/{id}/entries".into());
                    }
                    e.finished = Some(now.clone());
                }
                let id = active.then(|| e.id.clone());
                (EntryState { entry: e, cancel: Arc::new(AtomicBool::new(false)), open: None }, id)
            },
            |e| (parse_rfc3339_millis(&e.entry.created), e.entry.id.clone()),
        );
        let (loops, closed_l) = load_records(
            "benchmark loop",
            &dir.join("loops"),
            |f: &LoopFile| (f.version, f.lp.id.as_str()),
            |f| {
                let mut lp = f.lp;
                let active = lp.status.is_active();
                if active {
                    if lp.status == BenchLoopStatus::Stopping {
                        lp.status = BenchLoopStatus::Stopped;
                    } else {
                        lp.status = BenchLoopStatus::Failed;
                        lp.error = Some(SERVER_STOPPED_LOOP.into());
                        lp.hint = Some("its finished generations are kept; start a new loop to run the rest: POST /api/bench/benchmarks/{id}/loops".into());
                    }
                    (lp.phase, lp.finished) = (None, Some(now.clone()));
                }
                let id = active.then(|| lp.id.clone());
                (LoopState { lp, cancel: Arc::new(AtomicBool::new(false)) }, id)
            },
            |l| (parse_rfc3339_millis(&l.lp.created), l.lp.id.clone()),
        );
        let fp = fingerprint(&file);
        let slot = Slot::new(dir, State { file, fingerprint: fp, entries, loops, deleted: false });
        let st = slot.lock();
        for id in closed_e {
            if let Err(e) = slot.save_entry(&st, &st.entry(&id).expect("loaded").entry, None) {
                tracing::warn!("{e}");
            }
        }
        for id in closed_l {
            if let Err(e) = slot.save_loop(&st, &st.lp(&id).expect("loaded").lp) {
                tracing::warn!("{e}");
            }
        }
        drop(st);
        Ok(slot)
    }

    pub fn lock(&self) -> MutexGuard<'_, State> {
        lock(&self.state)
    }
    pub fn live(&self) -> Result<MutexGuard<'_, State>> {
        let st = self.lock();
        if st.deleted { Err(bench_not_found(&self.id)) } else { Ok(st) }
    }
    pub fn image_path(&self, im: &ImageRecord) -> PathBuf {
        self.dir.join("images").join(&im.file)
    }
    fn item_path(&self, sub: &str, id: &str) -> PathBuf {
        self.dir.join(sub).join(format!("{id}.json"))
    }
    fn save_if_live<T: Serialize>(&self, state: &State, path: &Path, val: &T) -> Result<()> {
        if state.deleted { Ok(()) } else { write_json(path, val) }
    }
    pub fn save_file(&self, state: &State, file: &BenchFile) -> Result<()> {
        self.save_if_live(state, &self.dir.join("bench.json"), file)
    }
    pub fn save_entry(
        &self,
        state: &State,
        entry: &BenchEntry,
        parts: Option<(&ResultParts, &[ImageOutcome])>,
    ) -> Result<()> {
        let ef = EntryFile {
            version: VERSION,
            entry: entry.clone(),
            result: parts.map(|p| p.0.clone()),
            images: parts.map(|p| p.1.to_vec()).unwrap_or_default(),
        };
        self.save_if_live(state, &self.item_path("entries", &entry.id), &ef)
    }
    pub fn read_entry(&self, id: &str) -> Result<EntryFile> {
        read_json(&self.item_path("entries", id))
    }
    pub fn save_loop(&self, state: &State, lp: &BenchLoop) -> Result<()> {
        let lf = LoopFile { version: VERSION, lp: lp.clone() };
        self.save_if_live(state, &self.item_path("loops", &lp.id), &lf)
    }
    pub fn remove_item(&self, sub: &str, id: &str) -> Result<()> {
        let path = self.item_path(sub, id);
        match std::fs::remove_file(&path) {
            Err(e) if e.kind() != std::io::ErrorKind::NotFound => {
                Err(Error::internal(format!("removing {}: {e}", path.display())))
            }
            _ => Ok(()),
        }
    }

    pub fn emit(&self, event: BenchEvent) {
        if self.events.receiver_count() > 0 {
            let _ = self.events.send(SseFrame::bench(&event));
        }
    }
    pub fn emit_bench(&self, state: &State) {
        if self.events.receiver_count() > 0 {
            self.emit(BenchEvent::Bench(Box::new(state.bench())));
        }
    }
    pub fn subscribe(&self) -> broadcast::Receiver<SseFrame> {
        self.events.subscribe()
    }

    fn mutate(&self, bench_changed: bool, op: impl FnOnce(&mut State) -> Option<(Result<()>, BenchEvent)>) {
        let mut st = self.lock();
        let was = st.busy();
        let Some((saved, ev)) = op(&mut st) else { return };
        if let Err(err) = saved {
            tracing::warn!(bench = %self.id, "{err}");
        }
        self.emit(ev);
        if bench_changed || st.busy() != was {
            self.emit_bench(&st);
        }
    }

    pub fn update_entry(&self, id: &str, bench_changed: bool, change: impl FnOnce(&mut BenchEntry)) {
        self.mutate(bench_changed, |st| {
            let e = st.entry_mut(id)?;
            change(&mut e.entry);
            let entry = e.entry.clone();
            Some((self.save_entry(st, &entry, None), BenchEvent::Entry(Box::new(entry))))
        });
    }

    pub fn update_loop(&self, id: &str, change: impl FnOnce(&mut BenchLoop)) {
        self.mutate(false, |st| {
            let l = st.lp_mut(id)?;
            change(&mut l.lp);
            let lp = l.lp.clone();
            Some((self.save_loop(st, &lp), BenchEvent::Loop(Box::new(lp))))
        });
    }
}

pub(super) fn read_json<T: serde::de::DeserializeOwned>(path: &Path) -> Result<T> {
    let err = |e: &dyn std::fmt::Display| Error::internal(format!("reading {}: {e}", path.display()));
    let bytes = std::fs::read(path).map_err(|e| err(&e))?;
    serde_json::from_slice(&bytes).map_err(|e| err(&e))
}

pub(super) fn write_json<T: Serialize>(path: &Path, value: &T) -> Result<()> {
    let bytes = serde_json::to_vec(value).expect("benchmark files serialize");
    write_atomic(path, &bytes).map_err(|e| Error::internal(format!("writing {}: {e}", path.display())))
}

fn load_records<R: serde::de::DeserializeOwned, S, K: Ord>(
    kind: &str,
    dir: &Path,
    meta: impl Fn(&R) -> (u32, &str),
    mut map: impl FnMut(R) -> (S, Option<String>),
    sort_key: impl Fn(&S) -> K,
) -> (Vec<S>, Vec<String>) {
    let (mut items, mut closed) = (Vec::new(), Vec::new());
    for e in std::fs::read_dir(dir).into_iter().flatten().flatten() {
        let path = e.path();
        if path.extension().is_none_or(|x| x != "json") {
            continue;
        }
        let rec: R = match read_json(&path) {
            Ok(v) => v,
            Err(err) => {
                tracing::warn!("skipping {}: {}", path.display(), err.body.message);
                continue;
            }
        };
        let (ver, id) = meta(&rec);
        if path.file_stem().and_then(|s| s.to_str()) != Some(id) {
            tracing::warn!("skipping non-canonical {kind} file {} (id '{id}')", path.display());
            continue;
        }
        if ver != VERSION {
            tracing::warn!("skipping {}: version {ver} is not one this server reads", path.display());
            continue;
        }
        let (state, id) = map(rec);
        items.push(state);
        if let Some(id) = id {
            closed.push(id);
        }
    }
    items.sort_by_cached_key(sort_key);
    (items, closed)
}

#[cfg(test)]
pub(super) mod test_util {
    use folo_api::{BenchContestant, BenchPlanCondition, BenchProgress, BenchScore};

    use super::*;

    pub(in crate::bench) fn plan_cond(c: &str, sevs: &[u8]) -> BenchPlanCondition {
        BenchPlanCondition { condition: c.into(), severities: sevs.to_vec(), weight: 1.0, why: None }
    }

    pub(in crate::bench) fn image_rec(id: &str, side: u32, boxes: Vec<BBox>) -> ImageRecord {
        ImageRecord {
            id: id.into(),
            file: format!("{id}.jpg"),
            width: side,
            height: side,
            bytes: 1,
            sha256: id.into(),
            boxes,
        }
    }

    pub(in crate::bench) fn bench_file(id: &str, classes: &[&str], images: Vec<ImageRecord>) -> BenchFile {
        BenchFile {
            version: VERSION,
            id: id.into(),
            name: "b".into(),
            description: String::new(),
            classes: classes.iter().map(|c| (*c).into()).collect(),
            created: "2026-11-09T00:00:00Z".into(),
            source: BenchSource::LabelJob { job_id: "lb_1".into() },
            source_name: "src".into(),
            seed: 0,
            plan: BenchPlan::default(),
            images,
        }
    }

    pub(in crate::bench) fn bench_entry(
        id: &str,
        status: BenchEntryStatus,
        score: Option<(f32, bool)>,
    ) -> BenchEntry {
        BenchEntry {
            id: id.into(),
            bench_id: "bn_1".into(),
            name: id.into(),
            contestant: BenchContestant::External,
            status,
            created: "2026-11-09T00:00:00Z".into(),
            finished: None,
            progress: BenchProgress::default(),
            images: 1,
            conditions: false,
            scored: true,
            fingerprint: String::new(),
            missing_classes: vec![],
            score: score.map(|(total, partial)| BenchScore { total, partial, axes: vec![] }),
            map50_95: None,
            ci95: None,
            conditions_run: 0,
            speed: None,
            usage: None,
            error: None,
            hint: None,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::test_util::{bench_entry as entry, bench_file, image_rec, plan_cond};
    use super::*;
    use BenchEntryStatus as S;

    fn file() -> BenchFile {
        let bx = vec![BBox { class: 1, x1: 0.0, y1: 0.0, x2: 5.0, y2: 5.0 }];
        let img =
            ImageRecord { file: "a.jpg".into(), bytes: 3, sha256: "ab".into(), ..image_rec("1", 10, bx) };
        BenchFile {
            name: "pond".into(),
            source_name: "pond".into(),
            ..bench_file("bn_1", &["fish", "frog"], vec![img])
        }
    }

    fn ids<'a>(rs: &[&'a BenchEntry]) -> Vec<&'a str> {
        ranked(rs, "").into_iter().map(|e| e.id.as_str()).collect()
    }

    #[test]
    fn the_leaderboard_ranks_complete_then_partial_then_unfinished() {
        let mut es = [
            entry("partial-high", S::Done, Some((90.0, true))),
            entry("complete-a", S::Done, Some((50.0, false))),
            entry("running-old", S::Running, None),
            entry("complete-b", S::Done, Some((70.0, false))),
            entry("complete-tie", S::Done, Some((50.0, false))),
            entry("failed", S::Failed, None),
            entry("partial-low", S::Done, Some((10.0, true))),
            entry("queued-new", S::Queued, None),
            BenchEntry { fingerprint: "older".into(), ..entry("older-engine", S::Done, Some((99.0, false))) },
        ];
        for (i, e) in es.iter_mut().enumerate() {
            e.created = format!("2026-11-09T00:00:{i:02}Z");
        }
        let rev: Vec<&BenchEntry> = es.iter().rev().collect();
        let want = [
            "complete-b",
            "complete-a",
            "complete-tie",
            "partial-high",
            "partial-low",
            "older-engine",
            "queued-new",
            "failed",
            "running-old",
        ];
        assert_eq!(ids(&rev), want);
        let tw = [entry("be_b", S::Done, Some((50.0, false))), entry("be_a", S::Done, Some((50.0, false)))];
        for g in [[&tw[0], &tw[1]], [&tw[1], &tw[0]]] {
            assert_eq!(ids(&g), ["be_a", "be_b"]);
        }
        let st = |list: Vec<BenchEntry>| {
            let entries = list
                .into_iter()
                .map(|entry| EntryState { entry, cancel: Arc::new(AtomicBool::new(false)), open: None })
                .collect();
            State { file: file(), fingerprint: String::new(), entries, loops: vec![], deleted: false }
        };
        let b1 = st(es.to_vec()).bench().best.unwrap();
        assert_eq!((b1.entry_id.as_str(), b1.score, b1.partial), ("complete-b", 70.0, false));
        let b2 = st(vec![es[0].clone(), es[2].clone()]).bench().best.unwrap();
        assert_eq!((b2.entry_id.as_str(), b2.partial), ("partial-high", true));
        assert!(st(vec![es[2].clone(), es[5].clone()]).bench().best.is_none());
        assert!(st(vec![es[8].clone(), es[2].clone()]).bench().best.is_none());
        assert!(st(vec![es[5].clone(), entry("s", S::Stopped, None)]).frozen_by().is_none());
        assert_eq!(st(vec![es[5].clone(), es[2].clone()]).frozen_by().unwrap().id, "running-old");
        assert_eq!(st(vec![es[1].clone()]).frozen_by().unwrap().id, "complete-a");
    }

    #[test]
    fn fingerprints_follow_content_plan_and_seed_not_names() {
        let a = file();
        let fp = fingerprint(&a);
        assert_eq!(fp.len(), 64);
        assert_eq!(
            fingerprint(&BenchFile { name: "other".into(), description: "x".into(), ..a.clone() }),
            fp
        );
        let mut plan = a.clone();
        plan.plan.conditions.push(plan_cond("haze", &[1]));
        assert_ne!(fingerprint(&plan), fp);
        let mut why = plan.clone();
        (why.plan.conditions[0].why, why.plan.rationale) = (Some("murky".into()), Some("a pond".into()));
        assert_eq!(fingerprint(&why), fingerprint(&plan));
        assert_ne!(fingerprint(&BenchFile { seed: 1, ..a.clone() }), fp);
        let mut truth = a.clone();
        truth.images[0].boxes[0].x2 = 6.0;
        assert_ne!(fingerprint(&truth), fp);
        let mut bytes = a.clone();
        bytes.images[0].sha256 = "cd".into();
        assert_ne!(fingerprint(&bytes), fp);
        assert_eq!(a.class_boxes(), [0, 1]);
    }

    #[test]
    fn ranked_compares_mixed_precision_timestamps_and_load_deduplicates_backup_files() {
        let mut a = entry("be_earlier", S::Done, Some((50.0, false)));
        a.created = "2026-11-09T00:00:00Z".into();
        let mut b = entry("be_later", S::Done, Some((50.0, false)));
        b.created = "2026-11-09T00:00:00.500Z".into();
        assert_eq!(ids(&[&b, &a]), ["be_earlier", "be_later"]);

        let dir = folo_test_support::TestDir::new("bench-state-dedup");
        let bdir = dir.join("bn_1");
        std::fs::create_dir_all(bdir.join("entries")).unwrap();
        write_json(&bdir.join("bench.json"), &file()).unwrap();
        for (name, st, sc) in
            [("be_1.json", S::Done, Some((80.0, false))), ("be_1.bak.json", S::Running, None)]
        {
            let ef =
                EntryFile { version: VERSION, entry: entry("be_1", st, sc), result: None, images: vec![] };
            write_json(&bdir.join("entries").join(name), &ef).unwrap();
        }
        let slot = Slot::load(bdir.clone()).unwrap();
        {
            let st = slot.lock();
            assert_eq!((st.entries.len(), st.entries[0].entry.status), (1, S::Done));
        }
        std::fs::remove_file(bdir.join("entries").join("be_1.json")).unwrap();
        assert!(Slot::load(bdir).unwrap().lock().entries.is_empty());
    }
}
