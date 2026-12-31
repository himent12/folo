//! `tracker.jsonl` and the records it shares with the webhook.

use std::io::Write;
use std::path::PathBuf;

use serde_json::{Value, json};

use super::{EpochInfo, RunEnd, RunInfo, TrainTracker};
use crate::error::{Error, Result};

/// `{"type": "run_started", ...}`. It holds no path, dataset or other setting of the run.
pub(super) fn started(run: &RunInfo) -> Value {
    json!({
        "type": "run_started",
        "name": run.name,
        "arch": run.arch,
        "epochs": run.epochs,
        "completed_epochs": run.completed_epochs,
    })
}

/// `{"type": "epoch", "epoch": 1, "time": 12.5, "train/box_loss": ...}`. A number that is not finite is `null`.
pub(super) fn epoch(e: &EpochInfo<'_>) -> Value {
    let mut v = json!({ "type": "epoch", "epoch": e.epoch, "time": (e.elapsed_s * 1000.0).round() / 1000.0 });
    v.as_object_mut().expect("an object").extend(e.scalars().into_iter().map(|(n, v)| (n, json!(v))));
    v
}

/// `{"type": "run_ended", "status": "completed"}`. An error message can name local paths, so it is left out.
pub(super) fn ended(end: &RunEnd<'_>) -> Value {
    json!({ "type": "run_ended", "status": end.status })
}

/// Appends one JSON object per line: the start of the run, every epoch and the end.
///
/// A resumed run appends to the same file. Its `run_started` record has `completed_epochs`, and earlier records of
/// later epochs are from the abandoned attempt.
pub struct JsonlTracker {
    path: PathBuf,
}

impl JsonlTracker {
    /// Append to `path`.
    pub fn new(path: impl Into<PathBuf>) -> Self {
        Self { path: path.into() }
    }

    fn append(&self, record: &Value) -> Result<()> {
        let mut line = record.to_string();
        line.push('\n');
        let file = std::fs::OpenOptions::new().create(true).append(true).open(&self.path);
        file.and_then(|mut f| f.write_all(line.as_bytes())).map_err(|e| Error::io(&self.path, e))
    }
}

impl TrainTracker for JsonlTracker {
    fn name(&self) -> &str {
        "JSON lines"
    }
    fn run_started(&mut self, run: &RunInfo) -> Result<()> {
        self.append(&started(run))
    }
    fn epoch_ended(&mut self, e: &EpochInfo<'_>) -> Result<()> {
        self.append(&epoch(e))
    }
    fn run_ended(&mut self, end: &RunEnd<'_>) -> Result<()> {
        self.append(&ended(end))
    }
}
