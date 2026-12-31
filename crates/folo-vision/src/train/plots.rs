//! The plots of a run ([`TrainConfig::plots`](super::TrainConfig::plots)), drawn with [`crate::plots`].
//!
//! A new run starts with `labels.png` and `train_batch0.jpg`. After each epoch a thread draws `results.png`, and the
//! four plots of the validation if the epoch is the best so far, so the training does not wait for them. A plot that
//! cannot be drawn or written is a warning in the log and never stops the run.

use std::collections::BTreeMap;
use std::io::{BufRead, BufReader};
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::thread::JoinHandle;

use folo_api::LogLevel;
use folo_core::{DType, Device, Tensor};
use folo_data::{BBox, Batch, Image};

use super::Trainer;
use crate::error::Result;
use crate::metrics::EvalReport;
use crate::plots::{self, BoxOverlay, EpochRecord, LABELS_FILE};

pub(super) const TRAIN_BATCH_FILE: &str = "train_batch0.jpg";
/// Most images of the batch in `train_batch0.jpg`.
const MAX_TILES: usize = 16;

/// The plots that change while a run trains.
pub(super) struct RunPlots {
    dir: PathBuf,
    classes: Arc<[String]>,
    epochs: Vec<EpochRecord>,
    /// The evaluation of the best epoch, until its plots are written.
    best: Option<Arc<EvalReport>>,
    /// Whether the files lack an epoch that no thread is drawing.
    behind: bool,
    /// Whether the last attempt failed.
    failing: bool,
    drawing: Option<Drawing>,
}

/// A thread that draws, and what it draws besides the epochs. It returns what went wrong.
struct Drawing {
    thread: JoinHandle<Option<String>>,
    best: Option<Arc<EvalReport>>,
}

impl RunPlots {
    pub(super) fn new(dir: PathBuf, classes: &[String], epochs: Vec<EpochRecord>) -> Self {
        let classes = classes.into();
        Self { dir, classes, epochs, best: None, behind: false, failing: false, drawing: None }
    }

    /// Draws a finished epoch, with its evaluation if no epoch before it was better. If the thread is still busy, the
    /// next call does. Returns a warning to log.
    pub(super) fn add(&mut self, epoch: &folo_api::Epoch, best: Option<EvalReport>) -> Option<String> {
        let warning = self.settle(false);
        self.epochs.push(epoch.into());
        self.best = best.map(Arc::new).or(self.best.take());
        self.behind = true;
        let no_thread = self.start();
        warning.or(no_thread).map(|w| w + "; every epoch tries again, without more warnings")
    }

    /// Waits until all epochs are drawn, or cannot be. Returns a warning to log.
    pub(super) fn finish(mut self) -> Option<String> {
        let warnings = [self.settle(true), self.start(), self.settle(true)];
        warnings.into_iter().flatten().next().filter(|_| self.failing)
    }

    /// Starts a thread if there is something to draw and none is busy. Returns a warning if the system refuses one.
    fn start(&mut self) -> Option<String> {
        if !self.behind || self.drawing.is_some() {
            return None;
        }
        let (dir, classes, epochs) = (self.dir.clone(), self.classes.clone(), self.epochs.clone());
        let (best, report) = (self.best.clone(), self.best.clone());
        let draw = move || draw_all(&dir, &epochs, report.as_deref(), &classes);
        match std::thread::Builder::new().name("folo-plots".into()).spawn(draw) {
            Ok(thread) => {
                self.behind = false;
                self.drawing = Some(Drawing { thread, best });
                None
            }
            Err(e) => self.failed(&format!("no thread to draw them: {e}")),
        }
    }

    /// Takes the result of the thread once it is done, or waits for it. Returns a warning if it failed.
    pub(super) fn settle(&mut self, wait: bool) -> Option<String> {
        let d = self.drawing.take_if(|d| wait || d.thread.is_finished())?;
        if let Some(e) = d.thread.join().unwrap_or_else(|_| Some("the thread panicked".into())) {
            return self.failed(&e);
        }
        self.failing = false;
        // A better epoch can have come since.
        self.best = self.best.take().filter(|b| d.best.as_ref().is_none_or(|drawn| !Arc::ptr_eq(b, drawn)));
        None
    }

    /// Keeps what is missing to be drawn again. Returns a warning for the first failure in a row.
    fn failed(&mut self, e: &str) -> Option<String> {
        self.behind = true;
        let reported = std::mem::replace(&mut self.failing, true);
        (!reported).then(|| format!("the plots of the run could not be drawn: {e}"))
    }
}

impl Drop for RunPlots {
    /// Nothing writes into the folder of a run that has ended.
    fn drop(&mut self) {
        self.settle(true);
    }
}

/// Draws `results.png`, and the plots of the evaluation if there is one. Each is written even if another fails. Returns
/// what went wrong.
///
/// One after another, unlike [`plots::write_run_plots`]: that one needs a free Rayon worker, and the training that waits
/// for this can be running on the last one.
fn draw_all(
    dir: &Path,
    epochs: &[EpochRecord],
    best: Option<&EvalReport>,
    classes: &[String],
) -> Option<String> {
    let mut failed = Vec::new();
    let mut write = |file: &str, draw: &dyn Fn() -> Image| {
        let e = attempt(|| plots::write_plot(&dir.join(file), &draw()));
        failed.extend(e.map(|e| format!("{file} ({e})")));
    };
    write(plots::RESULTS_FILE, &|| plots::plot_training_results(epochs));
    if let Some(report) = best {
        write(plots::PR_CURVE_FILE, &|| plots::plot_pr_curve(report, classes));
        write(plots::F1_CURVE_FILE, &|| plots::plot_f1_curve(report, classes));
        write(plots::CONFUSION_FILE, &|| plots::plot_confusion_matrix(report, classes, false));
        write(plots::CONFUSION_NORMALIZED_FILE, &|| plots::plot_confusion_matrix(report, classes, true));
    }
    (!failed.is_empty()).then(|| failed.join(", "))
}

/// Runs `draw` and returns what went wrong. A mistake in a plot must not cost the run, so a panic is a failure too.
fn attempt(draw: impl FnOnce() -> Result<()>) -> Option<String> {
    match catch_unwind(AssertUnwindSafe(draw)) {
        Ok(result) => result.err().map(|e| e.summary()),
        Err(_) => Some("the drawing panicked".into()),
    }
}

/// The first `completed` epochs from the `metrics.jsonl` of a run that is resumed. An epoch that was trained again
/// counts as it was the last time.
fn recorded_epochs(metrics: &Path, completed: u32) -> Vec<EpochRecord> {
    let Some(file) = (completed > 0).then(|| std::fs::File::open(metrics).ok()).flatten() else {
        return Vec::new();
    };
    let mut epochs = BTreeMap::new();
    for line in BufReader::new(file).split(b'\n').map_while(std::io::Result::ok) {
        // Most lines are steps, and one can be cut off.
        if line.starts_with(br#"{"event":"epoch""#)
            && let Ok(e) = serde_json::from_slice::<folo_api::Epoch>(&line)
            && e.epoch <= completed
        {
            epochs.insert(e.epoch, EpochRecord::from(&e));
        }
    }
    epochs.into_values().collect()
}

/// Image `i` of a training input: `[n, 3, h, w]` in `0..=1`, on any device.
pub(super) fn input_image(x: &Tensor, i: usize) -> Result<Image> {
    let (h, w) = (x.dims()[2], x.dims()[3]);
    let planes = x.narrow(0, i, 1)?.to_device(Device::Cpu)?.to_dtype(DType::F32)?.to_vec::<f32>()?;
    let mut out = Image::new(w as u32, h as u32, [0; 3]);
    for (c, plane) in planes.chunks_exact(h * w).enumerate() {
        for (p, v) in out.data.as_chunks_mut::<3>().0.iter_mut().zip(plane) {
            p[c] = (v * 255.0).round() as u8;
        }
    }
    Ok(out)
}

impl Trainer {
    /// Where this trainer draws plots, if it does. In a swarm that is the leader's job.
    fn plots_dir(&self) -> Option<&Path> {
        let leads = self.swarm.as_ref().is_none_or(|s| s.rank() == 0);
        self.opts_dir.as_deref().filter(|_| self.cfg.plots && leads)
    }

    fn warn_of_plot(&mut self, file: &str, failed: Option<String>) {
        if let Some(e) = failed {
            self.emitter.log(LogLevel::Warn, format!("{file} could not be drawn: {e}"));
        }
    }

    /// Draws the labels of a new run, and returns the plots to keep up to date. A resumed run continues them.
    pub(super) fn start_plots(&mut self) -> Option<RunPlots> {
        let dir = self.plots_dir()?.to_path_buf();
        if self.epoch == 0 {
            let (train, classes) = (&self.data.train, &self.data.classes);
            let failed = attempt(|| {
                let boxes: Vec<&[BBox]> = (0..train.len()).map(|i| train.boxes(i)).collect();
                plots::write_plot(&dir.join(LABELS_FILE), &plots::plot_label_correlogram(&boxes, classes))
            });
            self.warn_of_plot(LABELS_FILE, failed);
        }
        let epochs = recorded_epochs(&dir.join("metrics.jsonl"), self.epoch);
        Some(RunPlots::new(dir, &self.data.classes, epochs))
    }

    /// Draws the first batch of a new run as the model gets it: `x` with the boxes of `batch`.
    pub(super) fn plot_first_batch(&mut self, x: &Tensor, batch: &Batch) {
        let Some(path) = self.plots_dir().map(|d| d.join(TRAIN_BATCH_FILE)) else { return };
        let failed = attempt(|| {
            let shown = batch.len().min(MAX_TILES);
            let images = (0..shown).map(|i| input_image(x, i)).collect::<Result<Vec<_>>>()?;
            let boxes: Vec<Vec<BoxOverlay>> = crate::val::batch_truths(batch)
                .into_iter()
                .map(|t| t.iter().map(|t| BoxOverlay { bbox: t.bbox, class: t.class, conf: None }).collect())
                .collect();
            let sheet = plots::plot_batch_mosaic(&images, &boxes, &self.data.classes, MAX_TILES);
            plots::write_plot(&path, &sheet)
        });
        self.warn_of_plot(TRAIN_BATCH_FILE, failed);
    }
}
