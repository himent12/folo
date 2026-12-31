//! A training run of a task: the run folder that `folo stop` knows, the records and the table of epochs, and
//! `weights/last.folo` and `weights/best.folo`.

use std::fs::File;
use std::io::{IsTerminal, Write};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Instant;

use folo_api::{LogLevel, LogLine, RunEvent, RunStatus, StatusEvent, json};
use folo_nn::io::BestState;
use folo_vision::train::{event_record, rfc3339_now, update_best};
use serde_json::{Value, json};

use super::Measured;
use crate::bench::io_err;
use crate::cli::TrainArgs;
use crate::engine::engine_error;
use crate::output::{CliError, Out};
use crate::train::{
    RunClaim, check_run_name, discard_if_empty, reserve_dir, watch_interrupt, watch_stop_file,
};

pub(super) type LogLines = Vec<(LogLevel, String)>;

/// What a run needs to know besides its flags.
pub(super) struct Plan {
    pub(super) task: &'static str,
    /// Run name without `--name`.
    pub(super) name: String,
    pub(super) epochs: usize,
    /// What `config.json` holds.
    pub(super) config: Value,
    /// Log lines for the start of the run.
    pub(super) log: LogLines,
}

/// The mean losses of one epoch, and what its weights score.
pub(super) struct Epoch {
    /// The weighted terms by name.
    pub(super) loss: Vec<(&'static str, f32)>,
    pub(super) total: f32,
    pub(super) val: Measured,
}

/// Trains one epoch at a time.
pub(super) trait Epochs {
    fn batches(&self) -> usize;
    /// Trains epoch `epoch` (from 0) and evaluates the weights. Calls `go_on` after each batch with the number done, and
    /// returns `None` when it says to stop inside the epoch.
    fn epoch(
        &mut self,
        epoch: usize,
        go_on: &mut dyn FnMut(usize) -> bool,
    ) -> folo_vision::Result<Option<Epoch>>;
    /// Writes the current weights, with `metrics` as what they score.
    fn save(&self, path: &Path, metrics: &Value) -> folo_vision::Result<()>;
}

/// Trains for the epochs of `plan`, or until `--patience` or a stop request ends the run.
pub(super) fn train(args: &TrainArgs, plan: Plan, mut epochs: impl Epochs, out: Out) -> Result<(), CliError> {
    let name = args.name.as_deref().map(check_run_name).transpose()?.unwrap_or_else(|| plan.name.clone());
    let (dir, claim) = reserve_dir(&args.project, &name).map_err(|e| {
        io_err(format!("cannot create a run folder under {}: {e}", json::path(&args.project)))
    })?;
    let stop = Arc::new(AtomicBool::new(false));
    watch_interrupt(stop.clone(), "stopping after the current batch (interrupt again to abort)…");
    watch_stop_file(&dir, stop.clone());
    run(args, &plan, &mut epochs, &dir, &stop, out).inspect_err(|_| {
        let claim: RunClaim = claim;
        drop(claim);
        discard_if_empty(&dir, out);
    })
}

fn run(
    args: &TrainArgs,
    plan: &Plan,
    epochs: &mut impl Epochs,
    dir: &Path,
    stop: &AtomicBool,
    out: Out,
) -> Result<(), CliError> {
    let eng = |e| engine_error("train", e);
    let weights = dir.join("weights");
    let write_error =
        |path: &Path, e: std::io::Error| io_err(format!("cannot write {}: {e}", json::path(path)));
    std::fs::create_dir_all(&weights).map_err(|e| write_error(&weights, e))?;
    let config = dir.join("config.json");
    let text = serde_json::to_string_pretty(&plan.config).expect("a JSON value serializes");
    std::fs::write(&config, text + "\n").map_err(|e| write_error(&config, e))?;
    let mut log = Log::create(dir.join("metrics.jsonl"), out)?;
    if !out.json {
        out.human(format!("Run folder: {}", json::path(dir)));
    }
    let batches = epochs.batches();
    let status = |status| {
        let event = StatusEvent::new(status, None).with_length(plan.epochs as u32, batches as u64);
        event_record(&RunEvent::Status(event))
    };
    log.record(&status(RunStatus::Running))?;
    for (level, message) in &plan.log {
        log.line(*level, message)?;
    }

    let (mut best, mut best_metrics) = (BestState::default(), Value::Null);
    let (mut done, mut early_stopped, mut stopped) = (0, false, false);
    let mut live = Live::new(plan.epochs, batches, out);
    let mut fitness_name = "";
    while done < plan.epochs && !early_stopped {
        let started = Instant::now();
        let mut go_on = |batch: usize| {
            live.batch(done, batch);
            // The last batch completes the epoch, so it is kept.
            batch == batches || !stop.load(Ordering::Relaxed)
        };
        let epoch =
            if stop.load(Ordering::Relaxed) { None } else { epochs.epoch(done, &mut go_on).map_err(eng)? };
        live.clear();
        let Some(epoch) = epoch else {
            stopped = true;
            break;
        };
        let (name, fitness) = epoch.val.fitness;
        let (improved, enough) = update_best(&mut best, done as u32, fitness, args.patience);
        epochs.save(&weights.join("last.folo"), &epoch.val.metrics).map_err(eng)?;
        if improved {
            epochs.save(&weights.join("best.folo"), &epoch.val.metrics).map_err(eng)?;
            best_metrics = epoch.val.metrics.clone();
        }
        (done, early_stopped, fitness_name) = (done + 1, enough, name);
        for warning in &epoch.val.warnings {
            log.line(LogLevel::Warn, warning)?;
        }
        let seconds = started.elapsed().as_secs_f64();
        log.record(&epoch_record(&epoch, done, seconds))?;
        live.epoch(&epoch, done, seconds);
    }
    let ended = if stopped { RunStatus::Stopped } else { RunStatus::Completed };
    log.record(&status(ended))?;

    let file = |name: &str| Some(weights.join(name)).filter(|p| p.is_file()).map(json::path);
    let best_epoch = best.fitness.map(|f| (best.epoch + 1, f));
    out.record(&json!({
        "event": "done", "task": plan.task, "status": ended, "run_dir": json::path(dir),
        "epochs_completed": done, "epochs": plan.epochs, "early_stopped": early_stopped,
        "best": best_epoch.map(|(epoch, f)| json!({ "epoch": epoch, "map50_95": f, "metric": fitness_name })),
        "best_metrics": best_metrics, "weights": { "best": file("best.folo"), "last": file("last.folo") },
    }));
    let verb = if stopped {
        "Stopped"
    } else if early_stopped {
        "Stopped early"
    } else {
        "Finished"
    };
    out.human(format!("{verb} after {done} of {} epochs.", plan.epochs));
    if let Some((epoch, f)) = best_epoch {
        out.human(format!("Best epoch {epoch}: {fitness_name} {f:.3}"));
    }
    if let Some(path) = file("best.folo") {
        out.human(format!("Weights: {path} (and last.folo)"));
    }
    Ok(())
}

/// The `epoch` record of a detector's run, with the extra loss terms in `train_loss` and the task's metrics in `val`.
fn epoch_record(epoch: &Epoch, number: usize, seconds: f64) -> Value {
    let mut loss: serde_json::Map<_, _> =
        epoch.loss.iter().map(|&(name, v)| (name.to_string(), json!(v))).collect();
    loss.insert("total".into(), json!(epoch.total));
    json!({
        "event": "epoch", "epoch": number, "train_loss": loss, "val": epoch.val.metrics, "duration_s": seconds,
    })
}

/// Writes records to `metrics.jsonl`, and to stdout with `--json`.
struct Log {
    path: PathBuf,
    file: File,
    out: Out,
}

impl Log {
    fn create(path: PathBuf, out: Out) -> Result<Log, CliError> {
        let file =
            File::create(&path).map_err(|e| io_err(format!("cannot create {}: {e}", json::path(&path))))?;
        Ok(Log { path, file, out })
    }

    fn record(&mut self, record: &Value) -> Result<(), CliError> {
        self.out.record(record);
        let mut line = record.clone();
        json::clean_floats(&mut line);
        writeln!(self.file, "{line}")
            .map_err(|e| io_err(format!("cannot write {}: {e}", json::path(&self.path))))
    }

    fn line(&mut self, level: LogLevel, message: &str) -> Result<(), CliError> {
        let tag = if level == LogLevel::Warn { "warning: " } else { "" };
        self.out.human(format!("{tag}{message}"));
        let line = LogLine { t: rfc3339_now(), level, message: message.into() };
        self.record(&event_record(&RunEvent::Log(line)))
    }
}

/// The table of epochs. On a terminal, a line below it counts the batches.
struct Live {
    epochs: usize,
    batches: usize,
    out: Out,
    tty: bool,
    header: bool,
    drawn: bool,
}

impl Live {
    fn new(epochs: usize, batches: usize, out: Out) -> Live {
        let tty = !out.json && std::io::stdout().is_terminal();
        Live { epochs, batches, out, tty, header: false, drawn: false }
    }

    fn batch(&mut self, epoch: usize, batch: usize) {
        if self.tty {
            let mut stdout = std::io::stdout().lock();
            let _ = write!(
                stdout,
                "\r\x1b[2Kepoch {}/{}  batch {batch}/{}",
                epoch + 1,
                self.epochs,
                self.batches
            );
            let _ = stdout.flush();
            self.drawn = true;
        }
    }

    fn clear(&mut self) {
        if std::mem::take(&mut self.drawn) {
            print!("\r\x1b[2K");
        }
    }

    fn epoch(&mut self, epoch: &Epoch, number: usize, seconds: f64) {
        let columns = || {
            let measured = epoch.val.columns.iter().copied().zip(epoch.val.overall.iter().copied());
            epoch.loss.iter().copied().chain(measured)
        };
        if !std::mem::replace(&mut self.header, true) {
            let names: String = columns().map(|(name, _)| format!(" {name:>9}")).collect();
            self.out.human(format!("{:>9}{names} {:>8}", "epoch", "time"));
        }
        // A column is as wide as its name, so numbers stay below it.
        let values: String =
            columns().map(|(name, v)| format!(" {v:>width$.3}", width = name.len().max(9))).collect();
        self.out.human(format!("{:>9}{values} {seconds:>7.1}s", format!("{number}/{}", self.epochs)));
    }
}
