//! Training runs of the real store: persisted `<data dir>/runs/<id>/`, FIFO queue, and single worker thread.
//!
//! Files: `queue`, `train`, `entry`, `history`, `registry`, `resume`, `tests`.

mod entry;
mod history;
mod queue;
pub use queue::CheckpointSnapshot;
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
}

impl RunFile {
    fn shown(&self) -> Run {
        let mut r = self.run.clone();
        if let Some(at) = self.resumed_at {
            let end = r.finished.as_deref().and_then(parse_rfc3339).unwrap_or_else(|| unix_now().floor());
            add_paused(&mut r, end - at);
        }
        r
    }
}

fn add_paused(r: &mut Run, secs: f64) {
    r.paused_s = Some(r.paused_s.unwrap_or(0.0) + secs.max(0.0).round());
}

pub(super) fn best_from_ckpt(best: folo_nn::io::BestState, max_epoch: Option<u32>) -> Option<BestEpoch> {
    let f = best.fitness.map(|v| v as f32).filter(|f| f.is_finite())?;
    let ep = best.epoch.saturating_add(1).clamp(1, i64::from(u32::MAX)) as u32;
    max_epoch.is_none_or(|max| ep <= max).then_some(BestEpoch { epoch: ep, map50_95: f })
}

struct RunState {
    file: RunFile,
    tail: Vec<Step>,
    attempt: u64,
    claimed: bool,
    outcome: Option<(RunStatus, Option<String>, Option<String>)>,
    deleted: bool,
    interrupted: bool,
    alive_written: Option<Instant>,
}

/// One persisted run and its live event broadcast channels.
pub struct RunEntry {
    id: String,
    dir: PathBuf,
    state: Mutex<RunState>,
    metrics_cache: Mutex<history::MetricsCache>,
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

fn now() -> String {
    rfc3339(unix_now())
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
    let mut f = match std::fs::OpenOptions::new().read(true).append(true).open(path) {
        Ok(f) => f,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return,
        Err(e) => {
            tracing::warn!("opening {} {what}: {e}", path.display());
            return;
        }
    };
    let len = match f.seek(SeekFrom::End(0)) {
        Ok(0) => return,
        Ok(n) => n,
        Err(e) => {
            tracing::warn!("seeking {} {what}: {e}", path.display());
            return;
        }
    };
    let mut last = [0u8; 1];
    let needs_nl = match f.seek(SeekFrom::Start(len - 1)).and_then(|_| f.read_exact(&mut last)) {
        Ok(()) => last[0] != b'\n',
        Err(e) => {
            tracing::warn!("reading {} tail {what}: {e}", path.display());
            return;
        }
    };
    let bytes = match (needs_nl, record) {
        (false, None) => return,
        (true, None) => "\n".to_string(),
        (false, Some(rec)) => rec.to_string(),
        (true, Some(rec)) => format!("\n{rec}"),
    };
    if let Err(e) = f.write_all(bytes.as_bytes()) {
        tracing::warn!("writing {} {what}: {e}", path.display());
    }
}

/// Ensures an existing non-empty JSONL file ends with `\n` so subsequent appends never glue onto a torn line.
pub(crate) fn ensure_trailing_newline(path: &Path) {
    append_after_newline(path, "to check trailing newline", None);
}

pub(super) fn mark_resume(path: &Path, epoch: u32) {
    append_after_newline(
        path,
        "for resume marker",
        Some(&format!("{{\"event\":\"resume\",\"epoch\":{epoch}}}\n")),
    );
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
    fn position(&self, id: &str) -> Option<u32> {
        self.runs.iter().position(|x| x.entry.id == id).map(|i| i as u32 + 1)
    }

    fn remove_id(&mut self, id: &str) -> bool {
        let before = self.runs.len();
        self.runs.retain(|x| x.entry.id != id);
        self.runs.len() != before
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
    fn pauses(&mut self, _epoch: u32) -> bool {
        *self.0.on.lock().unwrap_or_else(|p| p.into_inner())
    }
    fn pause(&mut self, _epoch: u32, stop: &AtomicBool) {
        self.0.wait(stop);
    }
}

/// Converts an API [`DatasetFormat`] to `folo_data::Format`.
pub fn data_format(f: DatasetFormat) -> folo_data::Format {
    match f {
        DatasetFormat::Auto => folo_data::Format::Auto,
        DatasetFormat::Yolo => folo_data::Format::Yolo,
        DatasetFormat::Coco => folo_data::Format::Coco,
    }
}

#[cfg(test)]
mod tests;
