//! Training runs of the real store: persisted `<data dir>/runs/<id>/`, FIFO queue, and single worker thread.
//!
//! Files: `queue`, `train`, `entry`, `history`, `logs`, `follow`, `registry`, `resume`, `tests`.

mod entry;
mod follow;
mod history;
mod logs;
mod queue;
pub use queue::CheckpointSnapshot;
pub(crate) use queue::{not_queued_err, queue_move_log};
mod registry;
mod resume;
pub(crate) mod train;

use std::collections::VecDeque;
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex, RwLock};
use std::time::{Duration, Instant};

use folo_api::{BestEpoch, DatasetFormat, ModelMetrics, Run, RunEvent, RunStatus, Step};
use serde::{Deserialize, Serialize};
use tokio::sync::broadcast;

use crate::error::{Error, Result};
use crate::throughput::{Throughput, TrainKey};
use crate::util::{parse_rfc3339, rfc3339, unix_now};

pub(crate) use entry::Ended;
pub use entry::run_model_id;
pub(crate) use queue::followed_elsewhere;
pub(crate) use resume::validate_checkpoint;

/// Events buffered per SSE subscriber before lagging.
pub const EVENT_BUFFER: usize = 1024;
const TAIL_STEPS: usize = 10_000;
const ALIVE_EVERY: Duration = Duration::from_secs(10);

/// Dataset a run trains on, as registered at creation time.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct DatasetRef {
    pub id: String,
    pub name: String,
    pub path: String,
    pub format: DatasetFormat,
    #[serde(default)]
    pub classes: Vec<String>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
struct RunFile {
    run: Run,
    dataset: DatasetRef,
    #[serde(default)]
    weights: Option<PathBuf>,
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    from_checkpoint: bool,
    #[serde(default)]
    val_offset: u64,
    #[serde(default)]
    epochs_done: u32,
    #[serde(default)]
    last_metrics: Option<ModelMetrics>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    resumed_at: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    alive_at: Option<f64>,
    #[serde(default, skip_serializing_if = "crate::store::AutoBatchOptions::is_default")]
    auto_batch: crate::store::AutoBatchOptions,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    arch_override: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    max_preempt_retries: Option<u32>,
    /// Whether the shutdown of the server asked for the stop, not a client. It is saved with the `stopping` status
    /// because the process can end before the run does.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    interrupted: bool,
}

impl RunFile {
    #[allow(clippy::too_many_arguments)]
    pub(super) fn queued(
        id: String,
        config: folo_api::TrainConfig,
        dataset: DatasetRef,
        weights: Option<PathBuf>,
        from_checkpoint: bool,
        epochs: u32,
        best: Option<BestEpoch>,
        val_offset: u64,
        device: String,
        cloud: Option<folo_api::RunCloud>,
        options: crate::store::RunOptions,
    ) -> RunFile {
        RunFile {
            run: Run {
                id,
                name: config.name.clone(),
                status: RunStatus::Queued,
                epochs,
                config,
                created: now(),
                started: None,
                finished: None,
                paused_s: None,
                epoch: 0,
                step: 0,
                steps_per_epoch: 0,
                eta_s: None,
                best,
                device,
                model_id: None,
                error: None,
                error_code: None,
                resolved: None,
                queue_position: None,
                cloud,
                dataset: None,
            },
            dataset,
            weights,
            from_checkpoint,
            val_offset,
            epochs_done: 0,
            last_metrics: None,
            resumed_at: None,
            alive_at: None,
            auto_batch: options.auto_batch,
            arch_override: options.arch,
            max_preempt_retries: options.max_preempt_retries,
            interrupted: false,
        }
    }

    fn shown(&self) -> Run {
        let mut r = self.run.clone();
        if let Some(at) = self.resumed_at {
            let end = r.finished.as_deref().and_then(parse_rfc3339).unwrap_or_else(|| unix_now().floor());
            add_paused(&mut r, end - at);
        }
        r
    }
}

crate::util::delegate_methods! {
    fn add_paused(r: &mut Run, secs: f64) => r.paused_s = Some(r.paused_s.unwrap_or(0.0) + secs.max(0.0).round());
    pub(crate) fn now() -> String => rfc3339(unix_now());
    /// Ensures an existing non-empty JSONL file ends with `\n` so subsequent appends never glue onto a torn line.
    pub(crate) fn ensure_trailing_newline(path: &Path) => append_after_newline(path, "to check trailing newline", None);
    pub(super) fn mark_resume(path: &Path, epoch: u32) => append_after_newline(path, "for resume marker", Some(&format!("{{\"event\":\"resume\",\"epoch\":{epoch}}}\n")));
    pub(crate) fn shutting_down() -> Error => Error::new(axum::http::StatusCode::SERVICE_UNAVAILABLE, "shutting_down", "the server is shutting down");
    /// Converts an API [`DatasetFormat`] to `folo_data::Format`.
    pub fn data_format(f: DatasetFormat) -> folo_data::Format => match f { DatasetFormat::Auto => folo_data::Format::Auto, DatasetFormat::Yolo => folo_data::Format::Yolo, DatasetFormat::Coco => folo_data::Format::Coco };
}

pub(super) fn best_from_ckpt(best: folo_nn::io::BestState, max_epoch: Option<u32>) -> Option<BestEpoch> {
    let f = best.fitness.map(|v| v as f32).filter(|f| f.is_finite())?;
    let ep = u32::try_from(best.epoch.checked_add(1)?).ok().filter(|&e| e > 0)?;
    max_epoch.is_none_or(|max| ep <= max).then_some(BestEpoch { epoch: ep, map50_95: f })
}

pub(super) fn merge_best(
    mut best: Option<BestEpoch>,
    epochs: &[folo_api::Epoch],
    ckpt: Option<BestEpoch>,
) -> Option<BestEpoch> {
    for e in epochs {
        if best.is_none_or(|b| e.val.map50_95 > b.map50_95) {
            best = Some(BestEpoch { epoch: e.epoch, map50_95: e.val.map50_95 });
        }
    }
    if let Some(cb) = ckpt
        && best.is_none_or(|b| cb.map50_95 > b.map50_95)
    {
        best = Some(cb);
    }
    best
}

struct RunState {
    file: RunFile,
    tail: Vec<Step>,
    attempt: u64,
    claimed: bool,
    outcome: Option<(RunStatus, Option<String>, Option<String>)>,
    deleted: bool,
    alive_written: Option<Instant>,
}

/// One persisted run and its live event broadcast channels.
pub struct RunEntry {
    id: String,
    dir: PathBuf,
    state: Mutex<RunState>,
    metrics_cache: Mutex<history::MetricsCache>,
    log_index: Mutex<logs::LogIndex>,
    tx: broadcast::Sender<RunEvent>,
    sse_tx: broadcast::Sender<crate::store::SseFrame>,
    stop: Arc<AtomicBool>,
    measure: Mutex<Option<Measure>>,
}

struct Measure {
    throughput: Arc<Throughput>,
    key: TrainKey,
    train_images: u64,
    val_images: u64,
    epochs: u32,
    mosaic: bool,
    close_mosaic_epochs: u32,
    device: folo_core::Device,
    first: Option<(u32, f64)>,
    last_step: Option<Step>,
}

/// Atomically appends `line\n` to `path`, logging any write failure.
pub(crate) fn append_line(path: &Path, line: &str) {
    let r = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(path)
        .and_then(|mut f| f.write_all(format!("{line}\n").as_bytes()));
    if let Err(e) = r {
        tracing::warn!("writing {}: {e}", path.display());
    }
}

fn append_after_newline(path: &Path, what: &str, record: Option<&str>) {
    let res: std::io::Result<()> = (|| {
        let mut f = match std::fs::OpenOptions::new().read(true).append(true).open(path) {
            Ok(f) => f,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(()),
            Err(e) => return Err(e),
        };
        let len = f.seek(SeekFrom::End(0))?;
        if len == 0 {
            return Ok(());
        }
        let mut last = [0u8; 1];
        f.seek(SeekFrom::Start(len - 1))?;
        f.read_exact(&mut last)?;
        let needs_nl = last[0] != b'\n';
        match (needs_nl, record) {
            (false, None) => Ok(()),
            (true, None) => f.write_all(b"\n"),
            (false, Some(rec)) => f.write_all(rec.as_bytes()),
            (true, Some(rec)) => f.write_all(format!("\n{rec}").as_bytes()),
        }
    })();
    if let Err(e) = res {
        tracing::warn!("updating {} {what}: {e}", path.display());
    }
}

/// Each local world or RL queue has one worker. The worker takes the entry lock
/// after releasing the pending lock. Each trainer owns its claim and stop transitions.
pub(crate) struct TrainingQueue<Job, Entry> {
    pending: Mutex<Pending<Job>>,
    wake: Condvar,
    active: Mutex<Option<Arc<Entry>>>,
    idle: Condvar,
    started: Mutex<bool>,
}

pub(crate) struct Pending<Job> {
    pub(crate) runs: VecDeque<Job>,
    shutdown: bool,
}

impl<Job> Pending<Job> {
    pub(crate) fn check_open(&self) -> Result<()> {
        if self.shutdown {
            return Err(shutting_down());
        }
        Ok(())
    }
}

impl<Job, Entry> TrainingQueue<Job, Entry> {
    pub(crate) fn new() -> Self {
        Self {
            pending: Mutex::new(Pending { runs: VecDeque::new(), shutdown: false }),
            wake: Condvar::new(),
            active: Mutex::new(None),
            idle: Condvar::new(),
            started: Mutex::new(false),
        }
    }

    crate::util::delegate_methods! {
        pub(crate) fn lock(&self) -> std::sync::MutexGuard<'_, Pending<Job>> => crate::util::lock_m(&self.pending);
        pub(crate) fn notify(&self) => self.wake.notify_all();
        pub(crate) fn finish(&self) => { *crate::util::lock_m(&self.active) = None; self.idle.notify_all(); };
    }

    pub(crate) fn ensure_worker<S: Send + Sync + 'static>(
        &self,
        service: &Arc<S>,
        name: &str,
        kind: &str,
        work: fn(Arc<S>),
    ) -> Result<()> {
        let mut started = crate::util::lock_m(&self.started);
        if !*started {
            let me = service.clone();
            std::thread::Builder::new()
                .name(name.into())
                .spawn(move || work(me))
                .map_err(|e| Error::internal(format!("could not start the {kind} training worker: {e}")))?;
            *started = true;
        }
        Ok(())
    }

    pub(crate) fn next(&self, entry: impl FnOnce(&Job) -> &Arc<Entry>) -> Option<Job> {
        let mut q = self.lock();
        while !q.shutdown {
            if let Some(job) = q.runs.pop_front() {
                // Publish the active entry before unlocking so shutdown cannot miss it.
                *crate::util::lock_m(&self.active) = Some(entry(&job).clone());
                return Some(job);
            }
            q = self.wake.wait(q).unwrap_or_else(std::sync::PoisonError::into_inner);
        }
        None
    }

    pub(crate) fn close(&self) -> Vec<Job> {
        let queued = {
            let mut q = self.lock();
            q.shutdown = true;
            q.runs.drain(..).collect()
        };
        self.notify();
        queued
    }

    pub(crate) fn stop_active(&self, stop: impl FnOnce(&Entry)) {
        if let Some(e) = crate::util::lock_m(&self.active).clone() {
            stop(&e);
        }
    }

    pub(crate) fn wait_idle(&self, wait: Option<Duration>) {
        if let Some(wait) = wait {
            let t0 = Instant::now();
            let mut active = crate::util::lock_m(&self.active);
            while active.is_some() && t0.elapsed() < wait {
                active = self
                    .idle
                    .wait_timeout(active, Duration::from_millis(50))
                    .unwrap_or_else(std::sync::PoisonError::into_inner)
                    .0;
            }
        }
    }
}

/// Load persisted world or RL runs, preferring the canonical folder when copies share an id.
pub(crate) fn run_files<T: serde::de::DeserializeOwned>(
    dir: &Path,
    kind: &str,
    id: impl Fn(&T) -> &str,
) -> Vec<(PathBuf, T)> {
    let Ok(rd) = std::fs::read_dir(dir) else { return Vec::new() };
    let files = rd
        .flatten()
        .map(|e| e.path())
        .filter(|d| d.is_dir())
        .filter_map(|d| {
            let path = d.join("run.json");
            let bytes = std::fs::read(&path).ok()?;
            match serde_json::from_slice(&bytes) {
                Ok(file) => Some((d, id(&file).to_owned(), file)),
                Err(e) => {
                    tracing::warn!("skipping {}: {e}", path.display());
                    None
                }
            }
        })
        .collect();
    crate::util::one_per_id(kind, files)
}

struct QueuedRun {
    entry: Arc<RunEntry>,
    attempt: u64,
}

struct Queue {
    runs: VecDeque<QueuedRun>,
    shutdown: bool,
}

impl Queue {
    crate::util::delegate_methods! {
        fn position(&self, id: &str) -> Option<u32> => self.runs.iter().position(|x| x.entry.id == id).map(|i| i as u32 + 1);
        fn remove_id(&mut self, id: &str) -> bool => { let before = self.runs.len(); self.runs.retain(|x| x.entry.id != id); self.runs.len() != before };
    }
}

/// Log line emitted when a stop is accepted for an active run.
pub const STOP_REQUESTED: &str = concat!(
    "stop requested: the run stops after the batch it is on; ",
    "if its last batch is already done, it finishes and ends completed"
);

/// Run registry, FIFO queue, and single worker thread.
pub struct Runs {
    pub(crate) swarm: std::sync::OnceLock<Arc<crate::SwarmWorker>>,
    dir: PathBuf,
    list: RwLock<Vec<Arc<RunEntry>>>,
    queue: Mutex<Queue>,
    wake: Condvar,
    active: Mutex<Option<Arc<RunEntry>>>,
    idle: Condvar,
    worker: Mutex<bool>,
    activity: AtomicU64,
    gate: Mutex<()>,
    throughput: Arc<Throughput>,
    hold: Arc<EpochHold>,
}

#[derive(Default)]
struct EpochHold {
    on: Mutex<bool>,
    lifted: Condvar,
}

impl EpochHold {
    fn wait(&self, stop: &AtomicBool) {
        let mut on = self.on.lock().unwrap_or_else(|p| p.into_inner());
        while *on && !stop.load(Ordering::Relaxed) {
            on = self.lifted.wait_timeout(on, Duration::from_millis(20)).unwrap_or_else(|p| p.into_inner()).0;
        }
    }
}

struct HoldHook(Arc<EpochHold>);
impl folo_vision::train::EpochHook for HoldHook {
    crate::util::delegate_methods! {
        fn pauses(&mut self, _epoch: u32) -> bool => *crate::util::lock_m(&self.0.on);
        fn pause(&mut self, _epoch: u32, stop: &AtomicBool) => self.0.wait(stop);
    }
}

#[cfg(test)]
pub(crate) mod tests;
