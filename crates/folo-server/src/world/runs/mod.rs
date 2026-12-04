//! World training runs (`/api/world/runs`): persisted `<data_dir>/world/runs/<id>/`, FIFO queue,
//! single worker thread running [`folo_world::WorldTrainer`], SSE broadcast with lag resync, and
//! rollout filmstrip sample generation.
//!
//! Files: `mod.rs` ([`WorldRunEntry`], [`WorldRuns`] registry, history, samples, SSE, and deletion),
//! `queue.rs` (FIFO queue, canonical `entry.state -> queue` locking, worker thread, stop, and shutdown),
//! and `exec.rs` (trainer execution, event handling, and epoch sample filmstrips).

mod exec;
mod queue;

use std::collections::{HashMap, VecDeque};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Condvar, Mutex, RwLock};

use axum::http::StatusCode;
use folo_api::{
    LogLevel, LogLine, RunStatus, StatusEvent, WorldEpoch, WorldEvent, WorldRun, WorldRunMetrics,
    WorldRunSamples, WorldStep,
};
use serde::{Deserialize, Serialize};
use tokio::sync::broadcast;

use crate::error::{Error, Result};
use crate::index::write_atomic;
use crate::runs::append_line;
use crate::store::{ImageData, SseFrame};
use crate::util::{one_per_id, rfc3339, unix_now};

use super::datasets::WorldDatasets;
use super::{WorldRunSseResync, WorldRunSseSubscription, err_run_active, err_run_not_found};

use queue::Queue;

pub(super) const EVENT_BUFFER: usize = 1024;
pub(super) const INTERRUPTED: &str = "interrupted";

#[derive(Clone, Debug, Serialize, Deserialize)]
pub(super) struct WorldRunFile {
    pub(super) run: WorldRun,
    #[serde(default)]
    pub(super) dataset_path: String,
}

#[derive(Serialize, Deserialize)]
#[serde(tag = "event", content = "data", rename_all = "lowercase")]
pub(super) enum MetricRecord {
    Step(WorldStep),
    Epoch(WorldEpoch),
}

pub(super) struct RunState {
    pub(super) file: WorldRunFile,
    pub(super) steps: Vec<WorldStep>,
    pub(super) epochs: Vec<WorldEpoch>,
    pub(super) claimed: bool,
    pub(super) deleted: bool,
}

/// One persisted world training run and its live SSE broadcast channel.
pub struct WorldRunEntry {
    id: String,
    dir: PathBuf,
    state: Mutex<RunState>,
    sse_tx: broadcast::Sender<SseFrame>,
    stop: Arc<AtomicBool>,
}

impl WorldRunEntry {
    pub(super) fn new(id: String, dir: PathBuf, file: WorldRunFile) -> Self {
        let (sse_tx, _) = broadcast::channel(EVENT_BUFFER);
        let (steps, epochs) = read_metrics_jsonl(&dir.join("metrics.jsonl"));
        Self {
            id,
            dir,
            state: Mutex::new(RunState { file, steps, epochs, claimed: false, deleted: false }),
            sse_tx,
            stop: Arc::new(AtomicBool::new(false)),
        }
    }

    pub(crate) fn dir(&self) -> &Path {
        &self.dir
    }

    pub(crate) fn run(&self) -> WorldRun {
        self.state.lock().unwrap_or_else(|p| p.into_inner()).file.run.clone()
    }

    pub(crate) fn clear_model_id_if(&self, model_id: &str) {
        let mut st = self.state.lock().unwrap_or_else(|p| p.into_inner());
        if st.file.run.model_id.as_deref() == Some(model_id) {
            st.file.run.model_id = None;
            self.persist(&st);
        }
    }

    pub(super) fn persist_checked(&self, st: &RunState) -> Result<()> {
        let path = self.dir.join("run.json");
        let bytes = serde_json::to_vec_pretty(&st.file)
            .map_err(|e| Error::internal(format!("serializing {}: {e}", path.display())))?;
        write_atomic(&path, &bytes).map_err(|e| Error::io(format!("writing {}: {e}", path.display())))
    }

    pub(super) fn persist(&self, st: &RunState) {
        if let Err(e) = self.persist_checked(st) {
            tracing::warn!("{e}");
        }
    }

    pub(super) fn broadcast(&self, ev: &WorldEvent) {
        if self.sse_tx.receiver_count() > 0 {
            let _ = self.sse_tx.send(SseFrame::world(ev));
        }
    }

    pub(super) fn log(&self, level: LogLevel, message: impl Into<String>) {
        let line = LogLine { t: now(), level, message: message.into() };
        if let Ok(text) = serde_json::to_string(&line) {
            append_line(&self.dir.join("log.jsonl"), &text);
        }
        self.broadcast(&WorldEvent::Log(line));
    }

    pub(super) fn status_event(r: &WorldRun) -> StatusEvent {
        StatusEvent::new(r.status, r.error.clone())
            .with_length(r.epochs, r.steps_per_epoch)
            .with_error_code(r.error_code.clone())
    }

    pub(super) fn finish(
        &self,
        st: &mut RunState,
        status: RunStatus,
        error: Option<String>,
        error_code: Option<String>,
    ) {
        let r = &mut st.file.run;
        r.status = status;
        r.error = error;
        r.error_code = error_code;
        r.eta_s = None;
        r.queue_position = None;
        if r.finished.is_none() {
            r.finished = Some(now());
        }
        if matches!(status, RunStatus::Completed | RunStatus::Stopped) {
            r.model_id = world_run_model_id_on_disk(&self.id, &self.dir).or(r.model_id.take());
        }
        self.persist(st);
        self.broadcast(&WorldEvent::Status(Self::status_event(&st.file.run)));
    }
}

/// Manages world training runs, FIFO execution queue, worker thread, and SSE subscriptions.
///
/// Canonical lock order whenever multiple locks are held at once:
/// `list` -> `WorldRunEntry::state` -> `queue` -> `active`.
pub struct WorldRuns {
    dir: PathBuf,
    datasets: Arc<WorldDatasets>,
    list: RwLock<Vec<Arc<WorldRunEntry>>>,
    queue: Mutex<Queue>,
    wake: Condvar,
    active: Mutex<Option<Arc<WorldRunEntry>>>,
    idle: Condvar,
    worker: Mutex<bool>,
    tiny_scale: AtomicBool,
}

impl WorldRuns {
    /// Opens `<data_dir>/world/runs`, marking stale `queued`/`running` runs as `failed` and
    /// `stopping` runs as `stopped`.
    pub fn open(dir: PathBuf, datasets: Arc<WorldDatasets>) -> Arc<Self> {
        let mut list = Vec::new();
        if let Ok(rd) = std::fs::read_dir(&dir) {
            let mut files = Vec::new();
            for entry in rd.flatten() {
                let d = entry.path();
                if !d.is_dir() {
                    continue;
                }
                let path = d.join("run.json");
                let Ok(bytes) = std::fs::read(&path) else { continue };
                match serde_json::from_slice::<WorldRunFile>(&bytes) {
                    Ok(f) => files.push((d, f.run.id.clone(), f)),
                    Err(e) => tracing::warn!("skipping {}: {e}", path.display()),
                }
            }
            for (d, mut file) in one_per_id("world run", files) {
                file.run.queue_position = None;
                let entry = Arc::new(WorldRunEntry::new(file.run.id.clone(), d, file));
                {
                    let mut st = entry.state.lock().unwrap_or_else(|p| p.into_inner());
                    match st.file.run.status {
                        RunStatus::Queued | RunStatus::Running => {
                            entry.finish(
                                &mut st,
                                RunStatus::Failed,
                                Some("the server stopped while the world run was active".into()),
                                Some(INTERRUPTED.to_string()),
                            );
                        }
                        RunStatus::Stopping => {
                            entry.finish(&mut st, RunStatus::Stopped, None, None);
                        }
                        _ => {}
                    }
                }
                list.push(entry);
            }
        }
        Arc::new(Self {
            dir,
            datasets,
            list: RwLock::new(list),
            queue: Mutex::new(Queue { runs: VecDeque::new(), shutdown: false }),
            wake: Condvar::new(),
            active: Mutex::new(None),
            idle: Condvar::new(),
            worker: Mutex::new(false),
            tiny_scale: AtomicBool::new(false),
        })
    }

    pub(crate) fn set_tiny_scale(&self, on: bool) {
        self.tiny_scale.store(on, Ordering::SeqCst);
    }

    pub(crate) fn entries(&self) -> Vec<Arc<WorldRunEntry>> {
        self.list.read().unwrap_or_else(|p| p.into_inner()).clone()
    }

    pub(crate) fn get_entry(&self, id: &str) -> Result<Arc<WorldRunEntry>> {
        self.list
            .read()
            .unwrap_or_else(|p| p.into_inner())
            .iter()
            .find(|e| e.id == id)
            .cloned()
            .ok_or_else(|| err_run_not_found(id))
    }

    /// Lists all world runs, newest first.
    ///
    /// Snapshots queue positions under `self.queue` and releases it before locking any entry's `state`,
    /// preserving the canonical `entry.state -> queue` lock order.
    pub fn list(&self) -> Vec<WorldRun> {
        let entries = self.entries();
        let positions: HashMap<String, u32> = {
            let q = self.queue.lock().unwrap_or_else(|p| p.into_inner());
            q.runs.iter().enumerate().map(|(i, item)| (item.entry.id.clone(), i as u32 + 1)).collect()
        };
        let mut runs: Vec<WorldRun> = entries
            .into_iter()
            .map(|e| {
                let mut r = e.run();
                r.queue_position = positions.get(&r.id).copied();
                r
            })
            .collect();
        runs.sort_by(|a, b| b.created.cmp(&a.created).then_with(|| b.id.cmp(&a.id)));
        runs
    }

    /// Returns one world run by id.
    pub fn get_run(&self, id: &str) -> Result<WorldRun> {
        let e = self.get_entry(id)?;
        let mut r = e.run();
        r.queue_position = self.queue.lock().unwrap_or_else(|p| p.into_inner()).position(&r.id);
        Ok(r)
    }

    /// Deletes a finished world run and its folder (`409 world_run_active` while queued/running/stopping).
    ///
    /// Disk removal happens before the registry entry is dropped so a failed directory removal keeps the
    /// run visible and returns `500 io_error`.
    pub fn delete(&self, id: &str) -> Result<()> {
        let e = self.get_entry(id)?;
        {
            let mut st = e.state.lock().unwrap_or_else(|p| p.into_inner());
            if st.deleted {
                return Err(err_run_not_found(id));
            }
            if st.file.run.status.is_active() || st.claimed {
                return Err(err_run_active(id));
            }
            if let Err(err) = std::fs::remove_dir_all(&e.dir)
                && err.kind() != std::io::ErrorKind::NotFound
            {
                return Err(Error::io(format!("removing {}: {err}", e.dir.display())));
            }
            st.deleted = true;
        }
        self.list.write().unwrap_or_else(|p| p.into_inner()).retain(|x| x.id != id);
        Ok(())
    }

    /// Returns step and epoch metric history of a world run.
    pub fn metrics(&self, id: &str) -> Result<WorldRunMetrics> {
        let e = self.get_entry(id)?;
        let st = e.state.lock().unwrap_or_else(|p| p.into_inner());
        if st.deleted {
            return Err(err_run_not_found(id));
        }
        Ok(WorldRunMetrics { steps: st.steps.clone(), epochs: st.epochs.clone() })
    }

    /// Returns rollout filmstrip samples for `epoch` (or the latest epoch with samples).
    pub fn samples(&self, id: &str, epoch: Option<u32>) -> Result<WorldRunSamples> {
        let e = self.get_entry(id)?;
        let samples_dir = e.dir.join("samples");
        let target_epoch = match epoch {
            Some(ep) => ep,
            None => latest_sample_epoch(&samples_dir).ok_or_else(|| {
                Error::new(
                    StatusCode::NOT_FOUND,
                    "epoch_not_available",
                    format!("world run '{id}' has no validation samples yet"),
                )
            })?,
        };
        let path = samples_dir.join(format!("epoch_{target_epoch:03}.json"));
        let bytes = std::fs::read(&path).map_err(|_| {
            Error::new(
                StatusCode::NOT_FOUND,
                "epoch_not_available",
                format!("world run '{id}' has no samples for epoch {target_epoch}"),
            )
        })?;
        serde_json::from_slice(&bytes)
            .map_err(|err| Error::internal(format!("reading {}: {err}", path.display())))
    }

    /// Serves a rendered rollout filmstrip PNG (`samples/{sample_id}.png`).
    pub fn sample_png(&self, id: &str, sample_id: &str) -> Result<ImageData> {
        let e = self.get_entry(id)?;
        if sample_id.is_empty()
            || !sample_id.bytes().all(|b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'-'))
        {
            return Err(Error::new(
                StatusCode::NOT_FOUND,
                "epoch_not_available",
                format!("sample '{sample_id}' does not exist"),
            ));
        }
        let path = e.dir.join("samples").join(format!("{sample_id}.png"));
        let bytes = std::fs::read(&path).map_err(|_| {
            Error::new(
                StatusCode::NOT_FOUND,
                "epoch_not_available",
                format!("sample '{sample_id}' does not exist for world run '{id}'"),
            )
        })?;
        Ok(ImageData { content_type: "image/png", bytes, immutable: true })
    }

    /// Subscribes to a world run's live SSE events with an atomic initial `status` snapshot and lag resync.
    pub fn subscribe_sse(&self, id: &str) -> Result<WorldRunSseSubscription> {
        let e = self.get_entry(id)?;
        let (initial, stream) = {
            let st = e.state.lock().unwrap_or_else(|p| p.into_inner());
            if st.deleted {
                return Err(err_run_not_found(id));
            }
            let rx = e.sse_tx.subscribe();
            let snap = SseFrame::world(&WorldEvent::Status(WorldRunEntry::status_event(&st.file.run)));
            (snap, rx)
        };
        let weak = Arc::downgrade(&e);
        let resync: WorldRunSseResync = Arc::new(move || {
            let entry = weak.upgrade()?;
            let st = entry.state.lock().unwrap_or_else(|p| p.into_inner());
            if st.deleted {
                return None;
            }
            Some((WorldRunEntry::status_event(&st.file.run), entry.sse_tx.subscribe()))
        });
        Ok(WorldRunSseSubscription { initial, stream, resync: Some(resync) })
    }
}

pub(super) fn shutting_down() -> Error {
    Error::new(StatusCode::SERVICE_UNAVAILABLE, "shutting_down", "the server is shutting down")
}

fn read_metrics_jsonl(path: &Path) -> (Vec<WorldStep>, Vec<WorldEpoch>) {
    let Ok(text) = std::fs::read_to_string(path) else {
        return (Vec::new(), Vec::new());
    };
    let mut steps = Vec::new();
    let mut epochs = Vec::new();
    for line in text.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        if let Ok(rec) = serde_json::from_str::<MetricRecord>(trimmed) {
            match rec {
                MetricRecord::Step(s) => steps.push(s),
                MetricRecord::Epoch(e) => epochs.push(e),
            }
        }
    }
    (steps, epochs)
}

fn latest_sample_epoch(dir: &Path) -> Option<u32> {
    let rd = std::fs::read_dir(dir).ok()?;
    rd.flatten()
        .filter_map(|e| {
            let name = e.file_name();
            let s = name.to_str()?;
            let num = s.strip_prefix("epoch_")?.strip_suffix(".json")?;
            num.parse::<u32>().ok()
        })
        .max()
}

/// Returns `wm_<suffix>` for a world run's `best.folo`, or `wm_<suffix>-last` for `last.folo`.
pub fn world_run_model_id(run_id: &str, last: bool) -> String {
    let suffix = run_id.strip_prefix("wrun_").unwrap_or(run_id);
    if last { format!("wm_{suffix}-last") } else { format!("wm_{suffix}") }
}

pub(crate) fn world_run_model_id_on_disk(run_id: &str, dir: &Path) -> Option<String> {
    let w = dir.join("weights");
    if w.join("best.folo").is_file() {
        Some(world_run_model_id(run_id, false))
    } else if w.join("last.folo").is_file() {
        Some(world_run_model_id(run_id, true))
    } else {
        None
    }
}

pub(super) fn now() -> String {
    rfc3339(unix_now())
}
