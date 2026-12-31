//! Records of a run for other tools: a YOLO-style `results.csv`, TensorBoard event files, JSON lines and an HTTP
//! webhook. All are off by default ([`TrackerConfig`]).
//!
//! A tracker sees what the run's event stream sees: an epoch reaches it once its checkpoint is on disk. A
//! tracker that fails is reported in the run's log and never stops the training.
//!
//! [`Trainer::add_tracker`](super::Trainer::add_tracker) adds one of your own:
//!
//! ```
//! use folo_vision::train::trackers::{EpochInfo, TrainTracker};
//!
//! struct Best(f32);
//! impl TrainTracker for Best {
//!     fn name(&self) -> &str {
//!         "best"
//!     }
//!     fn epoch_ended(&mut self, epoch: &EpochInfo<'_>) -> folo_vision::Result<()> {
//!         self.0 = self.0.max(epoch.val.map50_95);
//!         Ok(())
//!     }
//! }
//! ```

mod csv;
mod jsonl;
mod tensorboard;
#[cfg(test)]
mod tests;
mod webhook;

use std::path::Path;
use std::time::Instant;

use folo_api::{RunEvent, RunStatus};
use serde::{Deserialize, Serialize};

pub use csv::CsvTracker;
pub use jsonl::JsonlTracker;
pub use tensorboard::TensorBoardTracker;
pub use webhook::WebhookTracker;

use super::Trainer;
use super::config::f32_decimal;
use crate::error::Result;

/// A tracker is dropped after this many failures in a row.
const MAX_FAILURES: usize = 3;

/// Which trackers a run has (`trackers` in the training config).
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct TrackerConfig {
    /// Write `results.csv` with one row per epoch and the columns YOLO tools expect.
    pub csv: bool,
    /// Write a TensorBoard event file (`events.out.tfevents.*`).
    pub tensorboard: bool,
    /// Write `tracker.jsonl`, one flat JSON record per run start, epoch and run end.
    pub jsonl: bool,
    /// Send the records of `tracker.jsonl` to this `http://` address, each as the body of a POST request.
    ///
    /// The address is saved in the run's config and checkpoints, so it must not contain a password, a query or
    /// anything else that is secret. To reach a service that needs an account, point it at a small local bridge that
    /// has the credentials.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub webhook: Option<String>,
}

impl TrackerConfig {
    /// Check the webhook address.
    pub fn validate(&self) -> std::result::Result<(), String> {
        self.webhook.as_deref().map_or(Ok(()), |url| webhook::Address::parse(url).map(drop))
    }
}

/// The run a tracker records.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RunInfo {
    /// `TrainConfig::name`, possibly empty.
    pub name: String,
    /// The model, such as `folo-n`.
    pub arch: String,
    /// Epochs the run is set to train for.
    pub epochs: u32,
    /// Epochs already trained when it started: 0 for a new run, more for a resumed one.
    pub completed_epochs: u32,
}

/// A finished epoch, after its validation.
#[derive(Debug, Clone, Copy)]
pub struct EpochInfo<'a> {
    /// Number of the epoch, from 1.
    pub epoch: u32,
    /// Seconds since this process started the run.
    pub elapsed_s: f64,
    /// Mean training losses.
    pub train: &'a folo_api::Loss,
    /// Validation metrics.
    pub val: &'a folo_api::ValMetrics,
    /// Learning rate of each optimizer parameter group at the last step.
    pub lr: &'a [f64],
}

impl EpochInfo<'_> {
    /// Every number of the epoch under its YOLO name, in the order of the columns of `results.csv`.
    pub fn scalars(&self) -> Vec<(String, f64)> {
        let (t, v) = (self.train, self.val);
        let named = [
            ("train/box_loss", t.box_),
            ("train/cls_loss", t.cls),
            ("train/dfl_loss", t.dfl),
            ("metrics/precision", v.precision),
            ("metrics/recall", v.recall),
            ("metrics/mAP50", v.map50),
            ("metrics/mAP50-95", v.map50_95),
        ];
        let named = named.into_iter().map(|(name, v)| (name.to_string(), f32_decimal(v)));
        named.chain(self.lr.iter().enumerate().map(|(i, lr)| (format!("lr/pg{i}"), *lr))).collect()
    }
}

/// How a run ended.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RunEnd<'a> {
    /// Completed, stopped or failed.
    pub status: RunStatus,
    /// The error of a failed run.
    pub error: Option<&'a str>,
}

/// Something that records a training run.
///
/// The calls come from the training thread, so a slow tracker should do its work elsewhere.
pub trait TrainTracker: Send {
    /// Name for log lines.
    fn name(&self) -> &str;
    /// The run starts or resumes. Records of epochs after `run.completed_epochs` are from an abandoned attempt.
    fn run_started(&mut self, _run: &RunInfo) -> Result<()> {
        Ok(())
    }
    /// An epoch was trained and validated, and its checkpoint is written.
    fn epoch_ended(&mut self, epoch: &EpochInfo<'_>) -> Result<()>;
    /// The run completed, was stopped or failed. No call follows.
    fn run_ended(&mut self, _end: &RunEnd<'_>) -> Result<()> {
        Ok(())
    }
}

struct Entry {
    tracker: Box<dyn TrainTracker>,
    failures: usize,
}

/// The trackers of a run, fed by the trainer's event stream.
pub(crate) struct TrackerSet {
    entries: Vec<Entry>,
    run: Option<RunInfo>,
    started: Instant,
    /// Learning rates and end time of epochs whose event is still held back.
    staged: Vec<(u32, Vec<f64>, f64)>,
}

impl TrackerSet {
    fn new() -> Self {
        Self { entries: Vec::new(), run: None, started: Instant::now(), staged: Vec::new() }
    }

    /// The trackers `cfg` asks for, or `None` if there are none.
    pub(crate) fn build(cfg: &TrackerConfig, run_dir: Option<&Path>) -> Result<Option<Self>> {
        let dir = |key: &str| {
            run_dir.ok_or_else(|| {
                crate::error::Error::Config(format!(
                    "trackers.{key} writes a file, so the run needs a run directory"
                ))
            })
        };
        let mut set = Self::new();
        if cfg.csv {
            set.add(Box::new(CsvTracker::new(dir("csv")?.join("results.csv"))));
        }
        if cfg.tensorboard {
            set.add(Box::new(TensorBoardTracker::new(dir("tensorboard")?)));
        }
        if cfg.jsonl {
            set.add(Box::new(JsonlTracker::new(dir("jsonl")?.join("tracker.jsonl"))));
        }
        if let Some(url) = &cfg.webhook {
            set.add(Box::new(WebhookTracker::new(url)?));
        }
        Ok((!set.entries.is_empty()).then_some(set))
    }

    fn add(&mut self, tracker: Box<dyn TrainTracker>) {
        self.entries.push(Entry { tracker, failures: 0 });
    }

    /// Call `f` on every tracker. Returns a warning for each that failed.
    fn each(&mut self, mut f: impl FnMut(&mut dyn TrainTracker) -> Result<()>) -> Vec<String> {
        let mut warnings = Vec::new();
        self.entries.retain_mut(|e| {
            let Err(err) = f(e.tracker.as_mut()) else {
                e.failures = 0;
                return true;
            };
            e.failures += 1;
            let keep = e.failures < MAX_FAILURES;
            let note = if keep { "" } else { "; it is off for the rest of the run" };
            warnings.push(format!("the {} tracker failed: {}{note}", e.tracker.name(), err.summary()));
            keep
        });
        warnings
    }

    /// Pass an event of the run on. Returns the warnings to log.
    pub(crate) fn observe(&mut self, event: &RunEvent) -> Vec<String> {
        match event {
            RunEvent::Status(s) if s.status == RunStatus::Running => {
                self.started = Instant::now();
                self.staged.clear();
                self.run.take().map_or_else(Vec::new, |run| self.each(|t| t.run_started(&run)))
            }
            RunEvent::Status(s) => {
                let end = RunEnd { status: s.status, error: s.error.as_deref() };
                self.each(|t| t.run_ended(&end))
            }
            RunEvent::Epoch(e) => {
                let staged = self.staged.iter().position(|(n, ..)| *n == e.epoch);
                let (_, lr, elapsed_s) = staged.map(|i| self.staged.swap_remove(i)).unwrap_or_default();
                let info =
                    EpochInfo { epoch: e.epoch, elapsed_s, train: &e.train_loss, val: &e.val, lr: &lr };
                self.each(|t| t.epoch_ended(&info))
            }
            _ => Vec::new(),
        }
    }
}

impl Trainer {
    /// Record the run with `tracker` too. Call it before [`Trainer::run`].
    pub fn add_tracker(&mut self, tracker: Box<dyn TrainTracker>) {
        self.emitter.trackers.get_or_insert_with(TrackerSet::new).add(tracker);
    }

    /// Tell the trackers which run the next `running` status starts.
    pub(super) fn describe_run_to_trackers(&mut self) {
        if let Some(t) = &mut self.emitter.trackers {
            t.run = Some(RunInfo {
                name: self.cfg.name.clone(),
                arch: self.model.arch(),
                epochs: self.cfg.epochs,
                completed_epochs: self.epoch,
            });
        }
    }

    /// Keep what the `epoch` event does not have. The event can reach the trackers after the next epoch has begun.
    pub(super) fn stage_epoch_for_trackers(&mut self) {
        if let Some(t) = &mut self.emitter.trackers {
            let lr = self.opt.groups().iter().map(|g| g.lr).collect();
            t.staged.push((self.epoch, lr, t.started.elapsed().as_secs_f64()));
        }
    }
}
