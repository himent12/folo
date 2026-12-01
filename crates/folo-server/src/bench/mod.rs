//! Vision benchmarks (docs/API.md, *Vision benchmarks*; docs/BENCH.md): frozen labeled image sets with stress
//! plans, entries, and self-improvement loops backed by `folo-bench`.
//!
//! Modules: `state`, `benchmarks`, `entries`, `source`, `images`, `model`, `agent`, `external`, `results`,
//! `design`, `loops`.

mod agent;
mod benchmarks;
mod design;
mod entries;
mod external;
mod images;
mod loops;
mod model;
mod results;
mod source;
mod state;

use std::path::{Path, PathBuf};
use std::sync::atomic::Ordering;
use std::sync::{Arc, RwLock, Weak};
use std::time::{Duration, Instant};

use axum::http::StatusCode;
use folo_api::{Bench, BenchCatalog, BenchEvent, BenchLoop, BenchLoopStatus, BenchRemoved, StartBenchLoop};
use sha2::{Digest, Sha256};
use tokio::sync::broadcast;

pub use benchmarks::{CreateGeneratedBench, GENERATED_SOURCE_ID, check_create};
pub use external::{MAX_BOXES, RETRY_PART_HINT};
pub use folo_bench::{
    DEFAULT_CLASSES as GENERATED_DEFAULT_CLASSES, DEFAULT_IMAGES as GENERATED_DEFAULT_IMAGES,
    DEFAULT_IMGSZ as GENERATED_DEFAULT_IMGSZ, GeneratedSourceSpec, MAX_IMGSZ as GENERATED_MAX_IMGSZ,
    MIN_IMGSZ as GENERATED_MIN_IMGSZ,
};
pub use model::InferenceGuard;

use crate::error::{Error, Result};
use crate::store::{SseFrame, Store};
use crate::util::{parse_rfc3339_millis, rfc3339, unix_now};
use entries::{add_entry, enqueue_model, status_name, stop_entry_in};
use model::Engine;
use state::{Slot, bench_not_found, lock};

/// Most images of a benchmark.
pub const MAX_IMAGES: u32 = 5000;
/// Default images of a benchmark made without `max_images`.
pub const DEFAULT_IMAGES: u32 = 500;
/// Most classes of a benchmark.
pub const MAX_CLASSES: usize = 80;
/// Longest description, in characters.
pub const MAX_DESCRIPTION_CHARS: usize = 4000;
/// Longest note of a design request, in characters.
pub const MAX_NOTE_CHARS: usize = 2000;
/// Default images an agent entry runs without `max_images`.
pub const AGENT_IMAGES: u32 = 48;
/// Largest seed (`2^53 - 1`, exact JS integer limit).
pub const MAX_SEED: u64 = (1 << 53) - 1;

fn invalid(message: impl Into<String>) -> Error {
    Error::new(StatusCode::BAD_REQUEST, "invalid_body", message)
}
fn bad_query(message: impl Into<String>) -> Error {
    Error::new(StatusCode::BAD_REQUEST, "invalid_query", message)
}
fn io_error(what: &str, path: &Path, e: std::io::Error) -> Error {
    Error::internal(format!("{what} {}: {e}", path.display()))
}
fn sha256(bytes: &[u8]) -> String {
    state::hex(&Sha256::digest(bytes))
}

/// The benchmarks of a data dir, their entries and loops.
pub struct Benches {
    root: PathBuf,
    thumbs: PathBuf,
    datasets: PathBuf,
    benches: Arc<RwLock<Vec<Arc<Slot>>>>,
    creating_datasets: std::sync::Mutex<std::collections::HashMap<String, usize>>,
    engine: Arc<Engine>,
    worker: std::sync::Mutex<Vec<std::thread::JoinHandle<()>>>,
    threads: std::sync::Mutex<Vec<std::thread::JoinHandle<()>>>,
    renders: images::Renders,
}

impl Benches {
    /// Opens benchmarks under `data_dir`, recovers unfinished active records, and starts background workers.
    pub fn open(data_dir: &Path, guard: Option<InferenceGuard>) -> Benches {
        let root = data_dir.join("bench");
        for e in std::fs::read_dir(&root).into_iter().flatten().flatten() {
            if e.path().is_dir() && !e.path().join("bench.json").exists() {
                tracing::warn!("removing {}: a benchmark that was never finished", e.path().display());
                let _ = std::fs::remove_dir_all(e.path());
            }
        }
        let folders = crate::util::folders_by_id(&root, "bench.json", Slot::readable);
        let mut benches: Vec<Arc<Slot>> = crate::util::load_first("benchmark", folders, |dir| {
            Slot::load(dir.to_path_buf()).map(|slot| {
                let _ = std::fs::remove_dir_all(dir.join("tmp"));
                Arc::new(slot)
            })
        });
        benches.sort_by_cached_key(|b| (parse_rfc3339_millis(&b.lock().file.created), b.id.clone()));
        let (engine, benches) = (Arc::new(Engine::new("auto".into(), guard)), Arc::new(RwLock::new(benches)));
        let (e1, e2, b2) = (engine.clone(), engine.clone(), benches.clone());
        let threads = [
            std::thread::Builder::new().name("folo-bench-models".into()).spawn(move || model::work(e1)),
            std::thread::Builder::new().name("folo-bench-expiry".into()).spawn(move || sweep(&e2, &b2)),
        ]
        .into_iter()
        .filter_map(|t| t.inspect_err(|e| tracing::error!("could not start a benchmark thread: {e}")).ok())
        .collect();
        Benches {
            root,
            thumbs: data_dir.join("cache").join("thumbs"),
            datasets: data_dir.join("datasets"),
            benches,
            creating_datasets: std::sync::Mutex::default(),
            engine,
            worker: std::sync::Mutex::new(threads),
            threads: std::sync::Mutex::default(),
            renders: images::Renders::default(),
        }
    }

    pub fn set_device(&self, device: &str) {
        self.engine.set_device(device.to_string());
    }
    pub fn set_open_timeout(&self, timeout: Duration) {
        self.engine.open_timeout_ms.store(timeout.as_millis() as u64, Ordering::SeqCst);
        self.engine.wake_sweeper();
    }
    #[doc(hidden)]
    pub fn expire_open_entries_at(&self, now: Instant) {
        expire(&self.engine, &self.benches, now);
    }
    #[doc(hidden)]
    pub fn hold_entries(&self, on: bool) {
        self.engine.hold.store(on, Ordering::SeqCst);
    }

    fn slot(&self, id: &str) -> Result<Arc<Slot>> {
        self.benches.read().unwrap().iter().find(|b| b.id == id).cloned().ok_or_else(|| bench_not_found(id))
    }

    fn spawn_tracked(&self, name: String, f: impl FnOnce() + Send + 'static) -> std::io::Result<()> {
        let t = std::thread::Builder::new().name(name).spawn(f)?;
        let mut threads = self.threads.lock().unwrap();
        threads.retain(|t| !t.is_finished());
        threads.push(t);
        Ok(())
    }

    pub fn catalog(&self) -> BenchCatalog {
        folo_bench::catalog()
    }
    pub fn list(&self) -> Vec<Bench> {
        self.benches.read().unwrap().iter().rev().map(|b| b.lock().bench()).collect()
    }
    pub fn get(&self, id: &str) -> Result<Bench> {
        Ok(self.slot(id)?.live()?.bench())
    }
    pub fn loops(&self, id: &str) -> Result<Vec<BenchLoop>> {
        Ok(self.slot(id)?.live()?.loops.iter().rev().map(|l| l.lp.clone()).collect())
    }
    pub fn get_loop(&self, id: &str, loop_id: &str) -> Result<BenchLoop> {
        Ok(self.slot(id)?.live()?.lp(loop_id)?.lp.clone())
    }

    /// `POST /api/bench/benchmarks/{id}/loops`.
    pub fn start_loop(
        &self,
        store: &dyn Store,
        weak: Weak<dyn Store>,
        id: &str,
        req: StartBenchLoop,
    ) -> Result<BenchLoop> {
        let slot = self.slot(id)?;
        let checked = loops::check(store, &slot, req)?;
        let (lp, cancel) = loops::begin(&slot, &checked)?;
        let job = loops::LoopJob {
            slot: slot.clone(),
            id: lp.id.clone(),
            engine: self.engine.clone(),
            store: weak,
            cancel,
            checked,
            datasets: self.datasets.clone(),
        };
        if let Err(e) = self.spawn_tracked(format!("folo-bench-loop-{}", lp.id), move || loops::run(job)) {
            let msg = format!("could not start the loop's thread: {e}");
            slot.update_loop(&lp.id, |l| {
                (l.status, l.phase, l.finished, l.error) =
                    (BenchLoopStatus::Failed, None, Some(rfc3339(unix_now())), Some(msg.clone()));
            });
            return Err(Error::internal(msg));
        }
        Ok(lp)
    }

    /// `POST …/loops/{loop_id}/stop`.
    pub fn stop_loop(&self, id: &str, loop_id: &str) -> Result<BenchLoop> {
        let slot = self.slot(id)?;
        let mut state = slot.live()?;
        let mut lp = state.lp(loop_id)?.lp.clone();
        match lp.status {
            BenchLoopStatus::Running => {
                lp.status = BenchLoopStatus::Stopping;
                slot.save_loop(&state, &lp)?;
                let l = state.lp_mut(loop_id).expect("checked");
                l.lp = lp.clone();
                l.cancel.store(true, Ordering::SeqCst);
                slot.emit(BenchEvent::Loop(Box::new(lp.clone())));
                Ok(lp)
            }
            BenchLoopStatus::Stopping => Ok(lp),
            _ => Err(Error::conflict("bench_loop_not_active", format!("loop '{loop_id}' has already ended"))
                .hint("nothing to stop; GET …/loops/{loop_id} has how it came out")),
        }
    }

    /// `DELETE …/loops/{loop_id}`.
    pub fn delete_loop(&self, id: &str, loop_id: &str) -> Result<()> {
        let slot = self.slot(id)?;
        let mut state = slot.live()?;
        if state.lp(loop_id)?.lp.status.is_active() {
            return Err(Error::conflict("bench_loop_active", format!("loop '{loop_id}' is still running"))
                .hint("stop it first: POST /api/bench/benchmarks/{id}/loops/{loop_id}/stop"));
        }
        slot.remove_item("loops", loop_id)?;
        state.loops.retain(|l| l.lp.id != loop_id);
        slot.emit(BenchEvent::Removed(BenchRemoved { id: loop_id.to_string() }));
        Ok(())
    }

    pub(crate) fn subscribe(
        &self,
        id: &str,
    ) -> Result<(SseFrame, broadcast::Receiver<SseFrame>, Weak<Slot>)> {
        let slot = self.slot(id)?;
        let (bench, rx) = {
            let st = slot.live()?;
            (st.bench(), slot.subscribe())
        };
        Ok((SseFrame::bench(&BenchEvent::Bench(Box::new(bench))), rx, Arc::downgrade(&slot)))
    }

    pub(crate) fn resync(slot: &Weak<Slot>) -> Option<(SseFrame, broadcast::Receiver<SseFrame>)> {
        let slot = slot.upgrade()?;
        let st = slot.lock();
        (!st.deleted).then(|| (SseFrame::bench(&BenchEvent::Bench(Box::new(st.bench()))), slot.subscribe()))
    }

    /// Stops all active entries/loops, drains the model queue, and joins background threads.
    pub fn shutdown(&self) {
        self.engine.closing.store(true, Ordering::SeqCst);
        self.engine.wake();
        self.engine.wake_sweeper();
        let slots = self.benches.read().unwrap().clone();
        for slot in &slots {
            let open: Vec<String> = {
                let mut st = slot.lock();
                st.entries
                    .iter_mut()
                    .filter_map(|e| {
                        let fill = e.open.take()?;
                        lock(&fill).closed = true;
                        Some(e.entry.id.clone())
                    })
                    .collect()
            };
            open.iter().for_each(|id| model::finish_entry(slot, id, true, Ok(None)));
            let st = slot.lock();
            st.entries
                .iter()
                .filter(|e| e.entry.status.is_active())
                .for_each(|e| e.cancel.store(true, Ordering::SeqCst));
            st.loops
                .iter()
                .filter(|l| l.lp.status.is_active())
                .for_each(|l| l.cancel.store(true, Ordering::SeqCst));
        }
        let drain_all = || {
            self.engine
                .drain()
                .into_iter()
                .for_each(|j| model::finish_entry(&j.slot, &j.entry, true, Ok(None)));
        };
        drain_all();
        let me = std::thread::current().id();
        for group in [&self.threads, &self.worker] {
            let handles = std::mem::take(&mut *group.lock().unwrap());
            for t in handles.into_iter().filter(|t| t.thread().id() != me) {
                let _ = t.join();
            }
        }
        drain_all();
    }
}

fn sweep(engine: &Engine, benches: &RwLock<Vec<Arc<Slot>>>) {
    let (mut last, mut state) = (Instant::now(), lock(&engine.sweep_lock));
    while !engine.closing.load(Ordering::SeqCst) {
        let timeout = Duration::from_millis(engine.open_timeout_ms.load(Ordering::SeqCst));
        let tick = (timeout / 10).clamp(Duration::from_millis(50), Duration::from_secs(60));
        let left = tick.saturating_sub(last.elapsed());
        if left.is_zero() {
            drop(state);
            last = Instant::now();
            expire(engine, benches, last);
            state = lock(&engine.sweep_lock);
        } else {
            state = engine.sweep_wake.wait_timeout(state, left).unwrap_or_else(|p| p.into_inner()).0;
        }
    }
}

fn expire(engine: &Engine, benches: &RwLock<Vec<Arc<Slot>>>, now: Instant) {
    let timeout = Duration::from_millis(engine.open_timeout_ms.load(Ordering::SeqCst));
    let slots = benches.read().unwrap_or_else(|p| p.into_inner()).clone();
    for slot in slots {
        external::expire(&slot, timeout, now);
    }
}

#[cfg(test)]
mod tests {
    use super::state::test_util::{bench_file, image_rec};
    use super::*;
    use folo_api::{BenchEntryStatus, BenchPlan, BenchPrediction, BenchSource, StartBenchEntry};
    use folo_test_support::TestDir;

    #[test]
    fn bench_sweeper_shuts_down_promptly() {
        let dir = TestDir::new("bench-sweeper-shutdown");
        let benches = Benches::open(dir.path(), None);
        let t0 = Instant::now();
        benches.shutdown();
        assert!(t0.elapsed() < Duration::from_secs(2) && benches.worker.lock().unwrap().is_empty());
    }

    #[test]
    fn enqueue_model_during_or_after_shutdown_finalizes_entry_instead_of_leaving_it_queued() {
        let dir = TestDir::new("bench-enqueue-after-shutdown");
        let benches = Benches::open(dir.path(), None);
        let bdir = dir.join("bn_1");
        std::fs::create_dir_all(bdir.join("entries")).unwrap();
        let file = bench_file("bn_1", &["cat"], vec![image_rec("1", 32, vec![])]);
        let st = state::State {
            fingerprint: state::fingerprint(&file),
            file,
            entries: vec![],
            loops: vec![],
            deleted: false,
        };
        let slot = Arc::new(Slot::new(bdir.clone(), st));
        benches.shutdown();
        let contestant = folo_api::BenchContestant::Model {
            model_id: "m_1".into(),
            arch: "folo-n".into(),
            params: 1,
            imgsz: 32,
        };
        let resolved = model::Resolved {
            spec: model::ModelSpec { path: dir.join("m.folo"), map: vec![Some(0)] },
            contestant,
            missing: vec![],
            name: "m".into(),
        };
        let entry = enqueue_model(&benches.engine, &slot, resolved, None, None, false, None).unwrap();
        assert!(entry.status == BenchEntryStatus::Failed && benches.engine.drain().is_empty());
        let path = bdir.join("entries").join(format!("{}.json", entry.id));
        let on_disk: state::EntryFile = state::read_json(&path).unwrap();
        assert_eq!(on_disk.entry.status, BenchEntryStatus::Failed);
    }

    #[test]
    fn client_entry_id_and_conditional_stop_protect_scoring_entry() {
        let dir = TestDir::new("bench-upload-safe");
        let store = crate::RealStore::open(dir.path().to_path_buf()).device("cpu");
        let syn = folo_api::SyntheticDataset {
            name: "s".into(),
            images: 10,
            classes: vec!["cat".into()],
            imgsz: 32,
            seed: 1,
        };
        let ds = store.create_synthetic(syn).unwrap();
        let benches = store.benches().unwrap();
        let req = folo_api::CreateBench {
            name: "b".into(),
            description: String::new(),
            source: BenchSource::Dataset { dataset_id: ds.id, split: None },
            max_images: None,
            seed: 0,
            plan: Some(BenchPlan::default()),
        };
        let bench = benches.create(&store, req).unwrap();
        let start = |n: &str, id: &str| {
            let pred = BenchPrediction { image: "1".into(), condition: None, severity: None, boxes: vec![] };
            let contestant =
                folo_api::BenchContestantSpec::External { scored: true, open: true, predictions: vec![pred] };
            let r = StartBenchEntry { contestant, name: Some(n.into()), max_images: None, conditions: None };
            benches.start_entry_with_id(&store, &bench.id, r, Some(id.into()))
        };
        for bad in ["", "be_", "be_123", "be_UPPER12", "be_../x", "xx_12345"] {
            assert_eq!(start("bad", bad).unwrap_err().body.code, "invalid_query");
        }
        let slot = benches.slot(&bench.id).unwrap();
        let set_closed = |eid: &str, v: bool| {
            slot.live().unwrap().entry(eid).unwrap().open.as_ref().unwrap().lock().unwrap().closed = v;
        };
        let (c1, c2) = ("be_a1b2c3d4e5f60718", "be_a1b2c3d4e5f60719");
        assert_eq!(start("ext", c1).unwrap().id, c1);
        assert_eq!(start("ext2", c1).unwrap_err().body.code, "invalid_query");

        set_closed(c1, true);
        assert_eq!(benches.stop_open_entry(&bench.id, c1).unwrap_err().body.code, "bench_entry_not_open");
        assert_eq!(benches.entry(&bench.id, c1).unwrap().status, BenchEntryStatus::Running);
        set_closed(c1, false);
        assert_eq!(benches.stop_open_entry(&bench.id, c1).unwrap().status, BenchEntryStatus::Stopped);
        assert_eq!(benches.stop_open_entry(&bench.id, c1).unwrap_err().body.code, "bench_entry_not_open");

        start("ext3", c2).unwrap();
        set_closed(c2, true);
        assert_eq!(benches.discard_open_entry(&bench.id, c2).unwrap_err().body.code, "bench_entry_not_open");
        set_closed(c2, false);
        assert_eq!(benches.discard_open_entry(&bench.id, c2).unwrap().status, BenchEntryStatus::Stopped);
        assert_eq!(benches.entry(&bench.id, c2).unwrap_err().body.code, "bench_entry_not_found");
        store.shutdown();
    }
}
