//! Records of a run for other tools: a YOLO-style `results.csv`, TensorBoard event files, JSON lines and an HTTP
//! webhook. All are off by default ([`TrackerConfig`]).
//!
//! A tracker sees what the run's event stream sees: an epoch reaches it once its checkpoint is on disk. A
//! tracker that fails is reported in the run's log and tried again with the next epoch. One that panics is dropped.
//! Neither stops the training.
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

use std::io::{Read, Seek, SeekFrom, Write};
use std::panic::{AssertUnwindSafe, catch_unwind};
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
use crate::error::{Error, Result};

/// How many failures in a row are reported. A receiver that is gone for good would fill the log.
const MAX_WARNINGS: usize = 3;

crate::pub_structs! {
    /// Which trackers a run has (`trackers` in the training config).
    #[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
    #[serde(default)]
    pub struct TrackerConfig {
        pub csv: bool => "Write `results.csv` with one row per epoch and the columns YOLO tools expect.",
        pub tensorboard: bool => "Write a TensorBoard event file (`events.out.tfevents.*`).",
        pub jsonl: bool => "Write `tracker.jsonl`, one flat JSON record per run start, epoch and run end.",
        #[serde(skip_serializing_if = "Option::is_none")] pub webhook: Option<String> => "Send the records of `tracker.jsonl` to this `http://` address, each as the body of a POST request.\n\nThe address is saved in the run's config and checkpoints, so it must not contain a password, a query or anything else that is secret. To reach a service that needs an account, point it at a small local bridge that has the credentials.",
    }
    /// The run a tracker records.
    #[derive(Debug, Clone, PartialEq, Eq)]
    pub struct RunInfo {
        pub name: String => "`TrainConfig::name`, possibly empty.",
        pub arch: String => "The model, such as `folo-n`.",
        pub epochs: u32 => "Epochs the run is set to train for.",
        pub completed_epochs: u32 => "Epochs already trained when it started: 0 for a new run, more for a resumed one.",
    }
    /// A finished epoch, after its validation.
    #[derive(Debug, Clone, Copy)]
    pub struct EpochInfo<'a> {
        pub epoch: u32 => "Number of the epoch, from 1.",
        pub elapsed_s: f64 => "Seconds since this process started the run.",
        pub train: &'a folo_api::Loss => "Mean training losses.",
        pub val: &'a folo_api::ValMetrics => "Validation metrics.",
        pub lr: &'a [f64] => "Learning rate of each optimizer parameter group at the last step.",
    }
    /// How a run ended.
    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    pub struct RunEnd<'a> {
        pub status: RunStatus => "Completed, stopped or failed.",
        pub error: Option<&'a str> => "The error of a failed run.",
    }
}

impl TrackerConfig {
    /// Check the webhook address.
    pub fn validate(&self) -> std::result::Result<(), String> {
        self.webhook.as_deref().map_or(Ok(()), |url| webhook::Address::parse(url).map(drop))
    }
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

/// Something that records a training run.
///
/// The calls come from the training thread, so a slow tracker should do its work elsewhere.
pub trait TrainTracker: Send {
    /// Name for log lines, asked for once when the tracker is added.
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

/// Append `text` to the file at `path`, all of it or nothing.
fn append(path: &Path, text: &str) -> Result<()> {
    let write = || {
        let mut file =
            std::fs::OpenOptions::new().create(true).read(true).write(true).truncate(false).open(path)?;
        let (end, mut last) = (file.seek(SeekFrom::End(0))?, *b"\n");
        if end > 0 {
            file.seek(SeekFrom::End(-1))?;
            file.read_exact(&mut last)?;
        }
        // A process that was killed can leave half a line. What follows gets a line of its own.
        let gap = if last == *b"\n" { "" } else { "\n" };
        file.write_all(format!("{gap}{text}").as_bytes()).inspect_err(|_| {
            // Half a line, for example on a full disk, would spoil the one that follows.
            let _ = file.set_len(end);
        })
    };
    write().map_err(|e| Error::io(path, e))
}

struct Entry {
    /// Asked for once, because a tracker that has panicked may not be able to tell it.
    name: String,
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
                Error::Config(format!("trackers.{key} writes a file, so the run needs a run directory"))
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
        self.entries.push(Entry { name: tracker.name().to_string(), tracker, failures: 0 });
    }

    /// Call `f` on every tracker. Returns the warnings to log. The `last` call reports every failure.
    fn each(&mut self, last: bool, mut f: impl FnMut(&mut dyn TrainTracker) -> Result<()>) -> Vec<String> {
        let mut warnings = Vec::new();
        for mut e in std::mem::take(&mut self.entries) {
            let Ok(result) = catch_unwind(AssertUnwindSafe(|| f(e.tracker.as_mut()))) else {
                warnings.push(format!("the {} tracker panicked; it is off for the rest of the run", e.name));
                // Its state can be broken, so dropping it can panic as well.
                let _ = catch_unwind(AssertUnwindSafe(move || drop(e)));
                continue;
            };
            match result {
                Ok(()) => e.failures = 0,
                Err(err) => {
                    e.failures += 1;
                    if e.failures <= MAX_WARNINGS || last {
                        let note = match e.failures {
                            MAX_WARNINGS if !last => "; it is tried again every epoch, without more warnings",
                            _ => "",
                        };
                        warnings.push(format!("the {} tracker failed: {}{note}", e.name, err.summary()));
                    }
                }
            }
            self.entries.push(e);
        }
        warnings
    }

    /// Pass an event of the run on. Returns the warnings to log.
    pub(crate) fn observe(&mut self, event: &RunEvent) -> Vec<String> {
        match event {
            RunEvent::Status(s) if s.status == RunStatus::Running => {
                self.started = Instant::now();
                self.staged.clear();
                self.run.take().map_or_else(Vec::new, |run| self.each(false, |t| t.run_started(&run)))
            }
            RunEvent::Status(s) => {
                let end = RunEnd { status: s.status, error: s.error.as_deref() };
                self.each(true, |t| t.run_ended(&end))
            }
            RunEvent::Epoch(e) => {
                let staged = self.staged.iter().position(|(n, ..)| *n == e.epoch);
                let (_, lr, elapsed_s) = staged.map(|i| self.staged.swap_remove(i)).unwrap_or_default();
                let info =
                    EpochInfo { epoch: e.epoch, elapsed_s, train: &e.train_loss, val: &e.val, lr: &lr };
                self.each(false, |t| t.epoch_ended(&info))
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
