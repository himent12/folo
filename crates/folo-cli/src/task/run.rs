//! A training run of a task: the run folder that `folo stop` knows, the records and the table of epochs, and
//! `weights/last.folo` and `weights/best.folo`.

use std::fs::File;
use std::io::{IsTerminal, Write};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Instant;

use folo_api::{LogLevel, LogLine, RunEvent, RunStatus, StatusEvent, json};
use folo_nn::Module;
use folo_nn::io::{BestState, FileMetadata, save_weights_any};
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

/// Writes the weights of `model` with `metrics` as what they score. For [`Epochs::save`].
pub(super) fn save_weights(
    path: &Path,
    mut meta: FileMetadata,
    metrics: &Value,
    model: &dyn Module,
) -> folo_vision::Result<()> {
    if let FileMetadata::Custom(meta) = &mut meta {
        (meta.metrics, meta.created) = (Some(metrics.clone()), Some(rfc3339_now()));
    }
    Ok(save_weights_any(path, &meta, model)?)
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
    let status = |status, error: Option<&CliError>| {
        let event = StatusEvent::new(status, error.map(|e| e.message.clone()))
            .with_error_code(error.map(|e| e.code.clone()))
            .with_length(plan.epochs as u32, batches as u64);
        event_record(&RunEvent::Status(event))
    };
    log.record(&status(RunStatus::Running, None))?;
    let ended = fit(args, plan, epochs, &weights, stop, &mut log).inspect_err(|e| {
        // The records end with the failure, so nobody takes the run for a running one. The caller gets `e` also when
        // they cannot be written.
        let _ = log.line(LogLevel::Error, &format!("run failed ({}): {}", e.code, e.message));
        let _ = log.record(&status(RunStatus::Failed, Some(e)));
    })?;
    let Ended { stopped, early_stopped, done, best, best_metrics, fitness_name } = ended;
    let ended = if stopped { RunStatus::Stopped } else { RunStatus::Completed };
    log.record(&status(ended, None))?;

    let file = |name: &str| Some(weights.join(name)).filter(|p| p.is_file()).map(json::path);
    let best_epoch = best.fitness.map(|f| (best.epoch + 1, f));
    // The value has the metric's own name, without the path to it.
    let best = |(epoch, value)| {
        let key = fitness_name.rsplit('.').next().unwrap_or(fitness_name);
        json!({ "epoch": epoch, "metric": fitness_name, key: value })
    };
    out.record(&json!({
        "event": "done", "task": plan.task, "status": ended, "run_dir": json::path(dir),
        "epochs_completed": done, "epochs": plan.epochs, "early_stopped": early_stopped,
        "best": best_epoch.map(best),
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

/// How the epochs of a run that did not fail ended.
#[derive(Default)]
struct Ended {
    /// By a stop request.
    stopped: bool,
    /// By `--patience`.
    early_stopped: bool,
    /// Finished epochs.
    done: usize,
    best: BestState,
    best_metrics: Value,
    fitness_name: &'static str,
}

fn fit(
    args: &TrainArgs,
    plan: &Plan,
    epochs: &mut impl Epochs,
    weights: &Path,
    stop: &AtomicBool,
    log: &mut Log,
) -> Result<Ended, CliError> {
    let eng = |e| engine_error("train", e);
    for (level, message) in &plan.log {
        log.line(*level, message)?;
    }
    let batches = epochs.batches();
    let mut live = Live::new(plan.epochs, batches, log.out);
    let mut run = Ended::default();
    while run.done < plan.epochs && !run.early_stopped {
        let started = Instant::now();
        let mut go_on = |batch: usize| {
            live.batch(run.done, batch);
            // The last batch completes the epoch, so it is kept.
            batch == batches || !stop.load(Ordering::Relaxed)
        };
        let epoch = if stop.load(Ordering::Relaxed) { Ok(None) } else { epochs.epoch(run.done, &mut go_on) };
        live.clear();
        let Some(epoch) = epoch.map_err(eng)? else {
            run.stopped = true;
            break;
        };
        let (name, fitness) = epoch.val.fitness;
        let (improved, enough) = update_best(&mut run.best, run.done as u32, fitness, args.patience);
        epochs.save(&weights.join("last.folo"), &epoch.val.metrics).map_err(eng)?;
        if improved {
            epochs.save(&weights.join("best.folo"), &epoch.val.metrics).map_err(eng)?;
            run.best_metrics = epoch.val.metrics.clone();
        }
        run.done += 1;
        (run.early_stopped, run.fitness_name) = (enough, name);
        for warning in &epoch.val.warnings {
            log.line(LogLevel::Warn, warning)?;
        }
        let seconds = started.elapsed().as_secs_f64();
        log.record(&epoch_record(&epoch, run.done, seconds))?;
        live.epoch(&epoch, run.done, seconds);
    }
    Ok(run)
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
        let tag = match level {
            LogLevel::Warn => "warning: ",
            LogLevel::Error => "error: ",
            LogLevel::Info | LogLevel::Debug => "",
        };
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

#[cfg(test)]
mod tests {
    use clap::Parser;
    use folo_test_support::TestDir;

    use super::*;
    use crate::cli::{Cli, Command};

    /// Epochs that score less each time. Training fails in epoch `fails`, from 0.
    struct Fake {
        fails: usize,
    }

    impl Epochs for Fake {
        fn batches(&self) -> usize {
            2
        }

        fn epoch(
            &mut self,
            epoch: usize,
            go_on: &mut dyn FnMut(usize) -> bool,
        ) -> folo_vision::Result<Option<Epoch>> {
            if epoch == self.fails {
                return Err(folo_vision::Error::Failed("the loss is not finite".into()));
            }
            if !(go_on(1) && go_on(2)) {
                return Ok(None);
            }
            let val = Measured {
                images: 1,
                objects: Some(1),
                metrics: json!({ "map50": 0.5 }),
                fitness: ("map50", 0.5 / (epoch + 1) as f64),
                columns: vec!["mAP50"],
                overall: vec![0.5],
                per_class: Vec::new(),
                notes: Vec::new(),
                warnings: Vec::new(),
            };
            Ok(Some(Epoch { loss: vec![("box", 1.0)], total: 1.0, val }))
        }

        fn save(&self, path: &Path, _: &Value) -> folo_vision::Result<()> {
            std::fs::write(path, "weights").unwrap();
            Ok(())
        }
    }

    /// Runs four epochs, and returns the result and the records in `metrics.jsonl`.
    fn records(flags: &[&str], fails: usize) -> (Result<(), CliError>, Vec<Value>) {
        let dir = TestDir::new("task-run");
        let cli = Cli::try_parse_from(["folo", "train", "--data", "x"].iter().chain(flags)).unwrap();
        let Command::Train(args) = cli.command else { panic!("not a train command") };
        let plan = Plan { task: "segment", name: "x".into(), epochs: 4, config: json!({}), log: Vec::new() };
        let stop = AtomicBool::new(false);
        let result = run(&args, &plan, &mut Fake { fails }, dir.path(), &stop, Out { json: false });
        let log = std::fs::read_to_string(dir.join("metrics.jsonl")).unwrap();
        (result, log.lines().map(|l| serde_json::from_str(l).unwrap()).collect())
    }

    #[test]
    fn a_failed_run_says_so_in_its_records() {
        let (result, records) = records(&[], 1);
        assert_eq!(result.unwrap_err().code, "training_failed");
        let events: Vec<_> = records.iter().map(|r| r["event"].as_str().unwrap()).collect();
        assert_eq!(events, ["status", "epoch", "log", "status"]);
        assert_eq!(records[2]["level"], "error");
        let end = &records[3];
        assert_eq!((&end["status"], &end["error_code"]), (&json!("failed"), &json!("training_failed")));
        assert!(end["error"].as_str().unwrap().contains("the loss is not finite"), "{end}");
        assert_eq!((&end["epochs"], &end["steps_per_epoch"]), (&json!(4), &json!(2)));
    }

    #[test]
    fn patience_ends_a_run_that_stopped_improving() {
        let (result, records) = records(&["--patience", "2"], usize::MAX);
        result.unwrap();
        assert_eq!(records.iter().filter(|r| r["event"] == "epoch").count(), 3);
        assert_eq!(records.last().unwrap()["status"], "completed");
    }
}
