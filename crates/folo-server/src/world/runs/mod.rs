//! World training runs (`/api/world/runs`): persisted runs, FIFO queue, worker, SSE, and samples.

mod exec;
mod queue;

use std::collections::{HashMap, VecDeque};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Condvar, Mutex, MutexGuard, OnceLock, RwLock, Weak};

use axum::http::StatusCode;
use folo_api::{
    LogLevel, LogLine, RunCloud, RunStatus, StatusEvent, WorldBestEpoch, WorldEpoch, WorldEvent, WorldRun,
    WorldRunMetrics, WorldRunSamples, WorldSample, WorldStep,
};
use serde::{Deserialize, Serialize};
use tokio::sync::broadcast;

use crate::error::{Error, Result};
use crate::index::write_atomic;
use crate::runs::append_line;
use crate::store::{ImageData, SseFrame};
use crate::util::{one_per_id, rfc3339, unix_now};

use super::datasets::WorldDatasets;
use super::models::WorldModels;
use super::{WorldRunSseResync, WorldRunSseSubscription, err_run_active, err_run_not_found};

use queue::Queue;

pub(super) const EVENT_BUFFER: usize = 1024;
pub(super) const INTERRUPTED: &str = "interrupted";

fn lock_m<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|p| p.into_inner())
}

fn err_epoch_missing(msg: impl Into<String>) -> Error {
    Error::new(StatusCode::NOT_FOUND, "epoch_not_available", msg)
}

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

    fn lock(&self) -> MutexGuard<'_, RunState> {
        lock_m(&self.state)
    }

    pub(crate) fn id(&self) -> &str {
        &self.id
    }

    pub(crate) fn dir(&self) -> &Path {
        &self.dir
    }

    pub(crate) fn stop_requested(&self) -> bool {
        self.stop.load(Ordering::Acquire)
    }

    pub(crate) fn is_deleted(&self) -> bool {
        self.lock().deleted
    }

    pub(crate) fn run(&self) -> WorldRun {
        let mut r = self.lock().file.run.clone();
        refresh_checkpoint_flags(&self.dir, &mut r);
        r
    }

    pub(crate) fn update_cloud(&self, f: impl FnOnce(&mut RunCloud)) {
        let cloud = {
            let mut st = self.lock();
            let Some(c) = st.file.run.cloud.as_mut() else { return };
            f(c);
            let snap = c.clone();
            self.persist(&st);
            snap
        };
        self.broadcast(&WorldEvent::Cloud(Box::new(cloud)));
    }

    pub(crate) fn mark_running(&self, device: Option<String>, steps_per_epoch: u64) {
        let status_ev = {
            let mut st = self.lock();
            let r = &mut st.file.run;
            if let Some(dev) = device.filter(|d| !d.is_empty()) {
                r.device = dev;
            }
            if steps_per_epoch > 0 {
                r.steps_per_epoch = steps_per_epoch;
            }
            let ev = (r.status == RunStatus::Queued).then(|| {
                r.status = RunStatus::Running;
                r.started.get_or_insert_with(now);
                r.queue_position = None;
                Self::status_event(r)
            });
            self.persist(&st);
            ev
        };
        if let Some(ev) = status_ev {
            self.broadcast(&WorldEvent::Status(ev));
        }
    }

    pub(crate) fn record_step(&self, s: WorldStep) {
        {
            let mut st = self.lock();
            if st.steps.last().is_some_and(|prev| s.step <= prev.step) {
                return;
            }
            let r = &mut st.file.run;
            (r.epoch, r.step, r.eta_s) = (s.epoch, s.step, Some(s.eta_s));
            if s.steps_per_epoch > 0 {
                r.steps_per_epoch = s.steps_per_epoch;
            }
            st.steps.push(s);
            if let Ok(line) = serde_json::to_string(&MetricRecord::Step(s)) {
                append_line(&self.dir.join("metrics.jsonl"), &line);
            }
        }
        self.broadcast(&WorldEvent::Step(s));
    }

    pub(crate) fn record_epoch(&self, e: WorldEpoch) {
        {
            let mut st = self.lock();
            if st.epochs.last().is_some_and(|prev| e.epoch <= prev.epoch) {
                return;
            }
            let r = &mut st.file.run;
            r.epoch = e.epoch;
            let better = match (r.best, e.val_psnr_1step) {
                (None, _) => true,
                (Some(b), Some(p)) => b.val_psnr_1step.is_none_or(|bp| p > bp),
                (Some(_), None) => false,
            };
            if better {
                r.best = Some(WorldBestEpoch {
                    epoch: e.epoch,
                    val_psnr_1step: e.val_psnr_1step,
                    val_ssim_1step: e.val_ssim_1step,
                    acs_acc: e.acs_acc,
                });
            }
            st.epochs.push(e.clone());
            if let Ok(line) = serde_json::to_string(&MetricRecord::Epoch(e.clone())) {
                append_line(&self.dir.join("metrics.jsonl"), &line);
            }
            self.persist(&st);
        }
        self.broadcast(&WorldEvent::Epoch(e));
    }

    fn read_manifest(&self, epoch: u32) -> (PathBuf, Option<WorldRunSamples>) {
        let path = self.dir.join("samples").join(format!("epoch_{epoch:03}.json"));
        let manifest = std::fs::read(&path).ok().and_then(|b| serde_json::from_slice(&b).ok());
        (path, manifest)
    }

    pub(crate) fn has_sample(&self, epoch: u32, sample_id: &str) -> bool {
        is_valid_sample_id(sample_id)
            && self.read_manifest(epoch).1.is_some_and(|m| m.samples.iter().any(|s| s.sample_id == sample_id))
    }

    pub(crate) fn record_sample(&self, mut sample: WorldSample, png: &[u8]) -> Result<()> {
        if !is_valid_sample_id(&sample.sample_id) {
            return Err(Error::new(
                StatusCode::BAD_REQUEST,
                "invalid_body",
                format!("invalid sample_id '{}'", sample.sample_id),
            ));
        }
        let (manifest_path, existing) = self.read_manifest(sample.epoch);
        let mut manifest =
            existing.unwrap_or_else(|| WorldRunSamples { epoch: sample.epoch, samples: vec![] });
        if manifest.samples.iter().any(|s| s.sample_id == sample.sample_id) {
            return Ok(());
        }
        write_atomic(&self.dir.join("samples").join(format!("{}.png", sample.sample_id)), png)
            .map_err(|e| Error::io(format!("writing sample png: {e}")))?;
        sample.filmstrip_url = format!("/api/world/runs/{}/samples/{}.png", self.id, sample.sample_id);
        manifest.samples.push(sample.clone());
        let json_bytes = serde_json::to_vec_pretty(&manifest)
            .map_err(|e| Error::internal(format!("serializing world samples: {e}")))?;
        write_atomic(&manifest_path, &json_bytes)
            .map_err(|e| Error::io(format!("writing sample manifest: {e}")))?;
        self.broadcast(&WorldEvent::Sample(sample));
        Ok(())
    }

    pub(crate) fn record_log(&self, line: LogLine) {
        if let Ok(text) = serde_json::to_string(&line) {
            append_line(&self.dir.join("log.jsonl"), &text);
        }
        self.broadcast(&WorldEvent::Log(line));
    }

    pub(crate) fn finish_outcome(
        &self,
        status: RunStatus,
        error: Option<String>,
        error_code: Option<String>,
    ) {
        let mut st = self.lock();
        st.claimed = false;
        self.finish(&mut st, status, error, error_code);
    }

    pub(crate) fn clear_model_id(&self) {
        let mut st = self.lock();
        if st.file.run.model_id.take().is_some() {
            self.persist(&st);
        }
    }

    pub(crate) fn replace_model_id_if(&self, from: &str, to: Option<String>) {
        let mut st = self.lock();
        if st.file.run.model_id.as_deref() == Some(from) {
            st.file.run.model_id = to;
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

    pub(crate) fn log(&self, level: LogLevel, message: impl Into<String>) {
        self.record_log(LogLine { t: now(), level, message: message.into() });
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
        (r.status, r.error, r.error_code, r.eta_s, r.queue_position) =
            (status, error, error_code, None, None);
        r.finished.get_or_insert_with(now);
        if matches!(status, RunStatus::Completed | RunStatus::Stopped) {
            r.model_id = world_run_model_id_on_disk(&self.id, &self.dir).or(r.model_id.take());
        }
        refresh_checkpoint_flags(&self.dir, r);
        self.persist(st);
        self.broadcast(&WorldEvent::Status(Self::status_event(&st.file.run)));
    }
}

/// Manages world training runs, FIFO queue, worker thread, and SSE subscriptions.
///
/// Canonical lock order: `list` -> `WorldRunEntry::state` -> `queue` -> `active`.
pub struct WorldRuns {
    dir: PathBuf,
    datasets: Arc<WorldDatasets>,
    models: OnceLock<Weak<WorldModels>>,
    cloud: Option<Arc<crate::cloud::Cloud>>,
    list: RwLock<Vec<Arc<WorldRunEntry>>>,
    queue: Mutex<Queue>,
    wake: Condvar,
    active: Mutex<Option<Arc<WorldRunEntry>>>,
    idle: Condvar,
    worker: Mutex<bool>,
    tiny_scale: AtomicBool,
}

impl WorldRuns {
    /// Opens `<data_dir>/world/runs`, recovering any stale active runs.
    pub fn open(dir: PathBuf, datasets: Arc<WorldDatasets>) -> Arc<Self> {
        Self::open_with_cloud(dir, datasets, None)
    }

    /// Opens `<data_dir>/world/runs` with an optional cloud control plane.
    pub fn open_with_cloud(
        dir: PathBuf,
        datasets: Arc<WorldDatasets>,
        cloud: Option<Arc<crate::cloud::Cloud>>,
    ) -> Arc<Self> {
        let mut list = Vec::new();
        if let Ok(rd) = std::fs::read_dir(&dir) {
            let files: Vec<_> = rd
                .flatten()
                .map(|e| e.path())
                .filter(|d| d.is_dir())
                .filter_map(|d| {
                    let path = d.join("run.json");
                    let bytes = std::fs::read(&path).ok()?;
                    match serde_json::from_slice::<WorldRunFile>(&bytes) {
                        Ok(f) => Some((d, f.run.id.clone(), f)),
                        Err(e) => {
                            tracing::warn!("skipping {}: {e}", path.display());
                            None
                        }
                    }
                })
                .collect();
            for (d, mut file) in one_per_id("world run", files) {
                file.run.queue_position = None;
                let entry = Arc::new(WorldRunEntry::new(file.run.id.clone(), d, file));
                {
                    let mut st = entry.lock();
                    match st.file.run.status {
                        RunStatus::Queued | RunStatus::Running => entry.finish(
                            &mut st,
                            RunStatus::Failed,
                            Some("the server stopped while the world run was active".into()),
                            Some(INTERRUPTED.into()),
                        ),
                        RunStatus::Stopping => entry.finish(&mut st, RunStatus::Stopped, None, None),
                        _ => {}
                    }
                }
                list.push(entry);
            }
        }
        Arc::new(Self {
            dir,
            datasets,
            models: OnceLock::new(),
            cloud,
            list: RwLock::new(list),
            queue: Mutex::new(Queue { runs: VecDeque::new(), shutdown: false }),
            wake: Condvar::new(),
            active: Mutex::new(None),
            idle: Condvar::new(),
            worker: Mutex::new(false),
            tiny_scale: AtomicBool::new(false),
        })
    }

    pub(crate) fn attach_models(&self, models: Weak<WorldModels>) {
        let _ = self.models.set(models);
    }

    pub(super) fn resolve_vae(&self, id: &str) -> Result<(PathBuf, folo_world::WorldVaeMeta)> {
        self.models
            .get()
            .and_then(Weak::upgrade)
            .ok_or_else(|| Error::internal("world model registry is not attached to world runs"))?
            .resolve_vae(id)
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
    pub fn list(&self) -> Vec<WorldRun> {
        let entries = self.entries();
        let positions: HashMap<String, u32> = lock_m(&self.queue)
            .runs
            .iter()
            .enumerate()
            .map(|(i, item)| (item.entry.id.clone(), i as u32 + 1))
            .collect();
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
        let mut r = self.get_entry(id)?.run();
        r.queue_position = lock_m(&self.queue).position(&r.id);
        Ok(r)
    }

    /// Deletes a finished world run and its folder (`409 world_run_active` while active).
    pub fn delete(&self, id: &str) -> Result<()> {
        let e = self.get_entry(id)?;
        {
            let mut st = e.lock();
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
        let st = e.lock();
        if st.deleted {
            return Err(err_run_not_found(id));
        }
        Ok(WorldRunMetrics { steps: st.steps.clone(), epochs: st.epochs.clone() })
    }

    /// Returns rollout filmstrip samples for `epoch` (or the latest epoch with samples).
    pub fn samples(&self, id: &str, epoch: Option<u32>) -> Result<WorldRunSamples> {
        let samples_dir = self.get_entry(id)?.dir.join("samples");
        let target_epoch = match epoch {
            Some(ep) => ep,
            None => latest_sample_epoch(&samples_dir).ok_or_else(|| {
                err_epoch_missing(format!("world run '{id}' has no validation samples yet"))
            })?,
        };
        let path = samples_dir.join(format!("epoch_{target_epoch:03}.json"));
        let bytes = std::fs::read(&path).map_err(|_| {
            err_epoch_missing(format!("world run '{id}' has no samples for epoch {target_epoch}"))
        })?;
        serde_json::from_slice(&bytes)
            .map_err(|err| Error::internal(format!("reading {}: {err}", path.display())))
    }

    /// Serves a rendered rollout filmstrip PNG (`samples/{sample_id}.png`).
    pub fn sample_png(&self, id: &str, sample_id: &str) -> Result<ImageData> {
        let e = self.get_entry(id)?;
        if !is_valid_sample_id(sample_id) {
            return Err(err_epoch_missing(format!("sample '{sample_id}' does not exist")));
        }
        let path = e.dir.join("samples").join(format!("{sample_id}.png"));
        let bytes = std::fs::read(&path).map_err(|_| {
            err_epoch_missing(format!("sample '{sample_id}' does not exist for world run '{id}'"))
        })?;
        Ok(ImageData { content_type: "image/png", bytes, immutable: true })
    }

    /// Subscribes to a world run's live SSE events with an initial snapshot and lag resync.
    pub fn subscribe_sse(&self, id: &str) -> Result<WorldRunSseSubscription> {
        let e = self.get_entry(id)?;
        let (initial, stream) = {
            let st = e.lock();
            if st.deleted {
                return Err(err_run_not_found(id));
            }
            let stream = e.sse_tx.subscribe();
            (SseFrame::world(&WorldEvent::Status(WorldRunEntry::status_event(&st.file.run))), stream)
        };
        let weak = Arc::downgrade(&e);
        let resync: WorldRunSseResync = Arc::new(move || {
            let entry = weak.upgrade()?;
            let st = entry.lock();
            (!st.deleted).then(|| {
                let stream = entry.sse_tx.subscribe();
                (WorldRunEntry::status_event(&st.file.run), stream)
            })
        });
        Ok(WorldRunSseSubscription { initial, stream, resync: Some(resync) })
    }
}

pub(super) fn shutting_down() -> Error {
    Error::new(StatusCode::SERVICE_UNAVAILABLE, "shutting_down", "the server is shutting down")
}

fn read_metrics_jsonl(path: &Path) -> (Vec<WorldStep>, Vec<WorldEpoch>) {
    let Ok(text) = std::fs::read_to_string(path) else { return (vec![], vec![]) };
    let (mut steps, mut epochs) = (vec![], vec![]);
    for line in text.lines().map(str::trim).filter(|l| !l.is_empty()) {
        match serde_json::from_str::<MetricRecord>(line) {
            Ok(MetricRecord::Step(s)) => steps.push(s),
            Ok(MetricRecord::Epoch(e)) => epochs.push(e),
            Err(_) => {}
        }
    }
    (steps, epochs)
}

fn latest_sample_epoch(dir: &Path) -> Option<u32> {
    std::fs::read_dir(dir)
        .ok()?
        .flatten()
        .filter_map(|e| e.file_name().to_str()?.strip_prefix("epoch_")?.strip_suffix(".json")?.parse().ok())
        .max()
}

/// Returns `true` when `s` is a safe sample identifier (`1..=128` ASCII alphanumerics, `_`, or `-`).
pub fn is_valid_sample_id(s: &str) -> bool {
    !s.is_empty()
        && s.len() <= 128
        && s.bytes().all(|b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'-'))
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

fn refresh_checkpoint_flags(dir: &Path, run: &mut WorldRun) {
    let wdir = dir.join("weights");
    run.has_best = wdir.join("best.folo").is_file();
    run.has_checkpoint = run.has_best || wdir.join("last.folo").is_file();
}

pub(super) fn now() -> String {
    rfc3339(unix_now())
}

#[cfg(test)]
mod tests {
    use super::*;
    use folo_api::{WorldSample, WorldTrainConfig};

    fn test_entry(dir: &Path) -> WorldRunEntry {
        let config: WorldTrainConfig =
            serde_json::from_value(serde_json::json!({ "dataset_id": "wds_1" })).unwrap();
        let run = WorldRun {
            id: "wrun_test1".into(),
            name: "test".into(),
            status: RunStatus::Running,
            config,
            created: now(),
            started: None,
            finished: None,
            epoch: 1,
            epochs: 1,
            step: 1,
            steps_per_epoch: 1,
            eta_s: None,
            best: None,
            device: "cpu".into(),
            model_id: None,
            error: None,
            error_code: None,
            queue_position: None,
            dataset_name: None,
            cloud: None,
            has_checkpoint: false,
            has_best: false,
        };
        WorldRunEntry::new(
            run.id.clone(),
            dir.to_path_buf(),
            WorldRunFile { run, dataset_path: String::new() },
        )
    }

    fn sample(id: &str, psnr_per_step: Vec<Option<f32>>) -> WorldSample {
        WorldSample {
            epoch: 1,
            sample_id: id.into(),
            episode_id: "ep0".into(),
            start_frame: 0,
            horizon: 1,
            psnr_per_step,
            filmstrip_url: String::new(),
        }
    }

    #[test]
    fn record_sample_rejects_traversal_and_deduplicates_sse() {
        let dir = folo_test_support::TestDir::new("world-record-sample");
        let run_dir = dir.join("wrun_test1");
        std::fs::create_dir_all(&run_dir).unwrap();
        let entry = test_entry(&run_dir);
        let mut rx = entry.sse_tx.subscribe();

        assert!(is_valid_sample_id("ep1_s0-ok"));
        for bad in ["", "../evil", "a/b", &"a".repeat(129)] {
            assert!(!is_valid_sample_id(bad));
        }

        assert!(entry.record_sample(sample("../evil", vec![]), b"not-written").is_err());
        assert!(
            !run_dir.join("evil.png").exists()
                && !dir.join("evil.png").exists()
                && !run_dir.join("samples").exists()
        );
        assert!(rx.try_recv().is_err());

        let ok = sample("ep1_s0", vec![Some(20.0)]);
        entry.record_sample(ok.clone(), b"\x89PNG").unwrap();
        assert!(rx.try_recv().is_ok());
        entry.record_sample(ok, b"ignored").unwrap();
        assert!(rx.try_recv().is_err());
        assert_eq!(std::fs::read(run_dir.join("samples").join("ep1_s0.png")).unwrap(), b"\x89PNG");
    }
}
