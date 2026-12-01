//! What a run shows while it trains (a live view or JSON lines) and the summary at its end.

use std::io::{BufRead, IsTerminal, Write};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use folo_api::{RunEvent, RunStatus, json};
use folo_vision::TrainConfig;
use folo_vision::train::{TrainSummary, event_record};
use serde_json::{Value, json};

use crate::cli::JsonEvents;
use crate::output::Out;

/// Event consumer: JSON lines with `--json` (plus one-line epoch summaries on stderr), else a live view.
pub(super) fn progress_sink(
    out: Out,
    records: JsonEvents,
    epochs: u32,
    nb: Arc<AtomicU64>,
) -> folo_vision::train::EventSink {
    let mut view = Progress {
        out,
        records,
        epochs,
        nb,
        tty: std::io::stdout().is_terminal(),
        header: false,
        live: false,
    };
    Box::new(move |e: &RunEvent| view.event(e))
}

struct Progress {
    out: Out,
    records: JsonEvents,
    epochs: u32,
    nb: Arc<AtomicU64>,
    tty: bool,
    header: bool,
    live: bool,
}

const BAR: usize = 24;

impl Progress {
    fn event(&mut self, e: &RunEvent) {
        if self.out.json {
            if !(self.records == JsonEvents::Epoch && matches!(e, RunEvent::Step(_))) {
                self.out.record(&event_record(e));
            }
            if let RunEvent::Epoch(ep) = e {
                eprintln!(
                    "epoch {}/{}  loss {:.3}  mAP50 {:.3}  mAP50-95 {:.3}  {:.1}s",
                    ep.epoch, self.epochs, ep.train_loss.total, ep.val.map50, ep.val.map50_95, ep.duration_s
                );
            }
            return;
        }
        match e {
            RunEvent::Step(s) => {
                let nb = self.nb.load(Ordering::Relaxed).max(1);
                let k = s.step - (s.epoch as u64 - 1) * nb;
                if !self.tty && k != nb {
                    return;
                }
                let filled = (((k as f64 / nb as f64) * BAR as f64).round() as usize).min(BAR);
                let eta = {
                    let secs = s.eta_s.max(0.0).round() as u64;
                    if secs >= 3600 {
                        format!("{}h{:02}m", secs / 3600, (secs / 60) % 60)
                    } else {
                        format!("{}m{:02}s", secs / 60, secs % 60)
                    }
                };
                let line = format!(
                    "epoch {:>3}/{} [{}{}] {:>4}/{nb}  box {:.3}  cls {:.3}  dfl {:.3}  {:>6.1} img/s  ETA {eta}",
                    s.epoch,
                    self.epochs,
                    "#".repeat(filled),
                    "-".repeat(BAR - filled),
                    k,
                    s.loss.box_,
                    s.loss.cls,
                    s.loss.dfl,
                    s.imgs_per_s
                );
                let mut stdout = std::io::stdout().lock();
                if self.tty {
                    let _ = write!(stdout, "\r\x1b[2K{line}");
                    self.live = true;
                } else {
                    let _ = writeln!(stdout, "{line}");
                }
                let _ = stdout.flush();
            }
            RunEvent::Epoch(ep) => {
                self.end_line();
                if !self.header {
                    println!(
                        "{:>7} {:>7} {:>7} {:>7} {:>7} {:>7} {:>7} {:>9} {:>7}",
                        "epoch", "box", "cls", "dfl", "P", "R", "mAP50", "mAP50-95", "time"
                    );
                    self.header = true;
                }
                let (l, v) = (&ep.train_loss, &ep.val);
                println!(
                    "{:>7} {:>7.3} {:>7.3} {:>7.3} {:>7.3} {:>7.3} {:>7.3} {:>9.3} {:>6.1}s",
                    format!("{}/{}", ep.epoch, self.epochs),
                    l.box_,
                    l.cls,
                    l.dfl,
                    v.precision,
                    v.recall,
                    v.map50,
                    v.map50_95,
                    ep.duration_s
                );
            }
            RunEvent::Log(l) => {
                self.end_line();
                let tag = match l.level {
                    folo_api::LogLevel::Warn => "warning: ",
                    folo_api::LogLevel::Error => "error: ",
                    _ => "",
                };
                println!("{tag}{}", l.message);
            }
            RunEvent::Status(_) | RunEvent::Queue(_) | RunEvent::Cloud(_) => {}
        }
    }

    fn end_line(&mut self) {
        if self.live {
            println!();
            self.live = false;
        }
    }
}

/// Structured JSON summary of auto-batch sizing (`Some` whenever `cfg.auto_batch` is enabled).
pub(super) fn auto_batch_json(
    cfg: &TrainConfig,
    plan: Option<&folo_vision::train::AutoBatchPlan>,
    accumulate: usize,
    resumed: bool,
) -> Option<Value> {
    if !cfg.auto_batch {
        return None;
    }
    if let Some(plan) = plan {
        let mut v = serde_json::to_value(plan).expect("AutoBatchPlan serializes");
        if let Some(obj) = v.as_object_mut() {
            obj.insert("probed".into(), json!(true));
        }
        return Some(v);
    }
    let mut v = json!({
        "probed": false,
        "chosen_batch": cfg.batch,
        "grad_accum": accumulate,
        "effective_batch": cfg.batch.saturating_mul(accumulate),
        "target_utilization": cfg.auto_batch_target,
    });
    if resumed {
        v["resumed"] = json!(true);
    } else {
        v["fallback"] = json!("cpu");
    }
    Some(v)
}

pub(super) fn finish(
    s: &TrainSummary,
    run_dir: &Path,
    cfg: &TrainConfig,
    resolved: &folo_api::ResolvedTrain,
    auto_batch: Option<&Value>,
    out: Out,
) {
    let best_metrics = recover_best_metrics(s, run_dir);
    let path = |p: &Option<PathBuf>| p.as_ref().map(json::path);
    let mut done = json!({
        "event": "done",
        "status": s.status,
        "run_dir": json::path(run_dir),
        "epochs_completed": s.epochs_completed,
        "epochs": cfg.epochs,
        "early_stopped": s.early_stopped,
        "best": s.best.map(|(epoch, fitness)| json!({ "epoch": epoch, "map50_95": fitness })),
        "best_metrics": best_metrics,
        "weights": { "best": path(&s.best_weights), "last": path(&s.last) },
        "resolved": resolved,
    });
    if let (Some(ab), Some(obj)) = (auto_batch, done.as_object_mut()) {
        obj.insert("auto_batch".into(), ab.clone());
    }
    out.record(&done);
    let verb = match s.status {
        RunStatus::Stopped => "Stopped",
        _ if s.early_stopped => "Stopped early",
        _ => "Finished",
    };
    out.human(format!("{verb} after {} of {} epochs.", s.epochs_completed, cfg.epochs));
    if let (Some((epoch, _)), Some(m)) = (s.best, &best_metrics) {
        out.human(format!(
            "Best epoch {epoch}: mAP50 {:.3}  mAP50-95 {:.3}  P {:.3}  R {:.3}{}",
            m.map50,
            m.map50_95,
            m.precision,
            m.recall,
            m.best_f1_conf.map_or(String::new(), |c| format!(" (at conf {c:.3})"))
        ));
        if !m.per_class.is_empty() {
            let classes: Vec<String> = std::fs::read_to_string(run_dir.join("config.json"))
                .ok()
                .and_then(|t| serde_json::from_str::<Value>(&t).ok())
                .and_then(|v| serde_json::from_value(v["classes"].clone()).ok())
                .unwrap_or_default();
            crate::infer::print_metrics_table(out, "", None, &m.per_class, &classes);
        }
    }
    if let Some(b) = &s.best_weights {
        out.human(format!("Weights: {} (and last.folo)", json::path(b)));
    }
}

/// Recovers `per_class` rows (and missing `best_f1_conf`) for an unchanged pre-resume best epoch from
/// `run_dir/metrics.jsonl`, preserving checkpoint scalars and rejecting conflicting or ambiguous records.
pub(super) fn recover_best_metrics(s: &TrainSummary, run_dir: &Path) -> Option<folo_api::ValMetrics> {
    #[derive(serde::Deserialize)]
    struct EventTag<'a> {
        #[serde(borrow)]
        event: std::borrow::Cow<'a, str>,
    }
    let cur = s.best_metrics.clone();
    let Some((best_epoch, best_fitness)) = s.best else { return cur };
    if cur.as_ref().is_some_and(|m| !m.per_class.is_empty()) {
        return cur;
    }
    let Ok(file) = std::fs::File::open(run_dir.join("metrics.jsonl")) else { return cur };
    let close = |a: f32, b: f32| (a as f64 - b as f64).abs() <= 1e-5;
    let opt_close = |a: Option<f32>, b: Option<f32>| match (a, b) {
        (Some(x), Some(y)) => close(x, y),
        (None, None) => true,
        _ => false,
    };
    let mut matched: Option<folo_api::ValMetrics> = None;
    for line in std::io::BufReader::new(file).lines().map_while(Result::ok) {
        let trimmed = line.trim();
        if !serde_json::from_str::<EventTag<'_>>(trimmed).is_ok_and(|t| t.event == "epoch") {
            continue;
        }
        let Ok(ep) = serde_json::from_str::<folo_api::Epoch>(trimmed) else { continue };
        if ep.epoch != best_epoch
            || ep.val.per_class.is_empty()
            || ((ep.val.map50_95 as f64) - best_fitness).abs() > 1e-5
        {
            continue;
        }
        if let Some(ref m) = cur
            && (!(close(ep.val.map50, m.map50)
                && close(ep.val.map50_95, m.map50_95)
                && close(ep.val.precision, m.precision)
                && close(ep.val.recall, m.recall))
                || matches!((ep.val.best_f1_conf, m.best_f1_conf), (Some(a), Some(b)) if !close(a, b)))
        {
            continue;
        }
        match &matched {
            None => matched = Some(ep.val),
            Some(prev)
                if prev.per_class != ep.val.per_class
                    || !opt_close(prev.best_f1_conf, ep.val.best_f1_conf) =>
            {
                return cur;
            }
            Some(_) => {}
        }
    }
    match (cur, matched) {
        (Some(mut m), Some(rec)) => {
            m.per_class = rec.per_class;
            m.best_f1_conf = m.best_f1_conf.or(rec.best_f1_conf);
            Some(m)
        }
        (None, Some(rec)) => Some(rec),
        (cur, None) => cur,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use folo_api::{ClassMetrics, Epoch, Loss, ValMetrics};
    use folo_test_support::TestDir;

    fn sample_val(map50_95: f32, per_class: Vec<ClassMetrics>) -> ValMetrics {
        ValMetrics { map50: 0.5, map50_95, precision: 0.6, recall: 0.7, best_f1_conf: Some(0.42), per_class }
    }

    fn sample_summary(best: Option<(u32, f64)>, best_metrics: Option<ValMetrics>) -> TrainSummary {
        TrainSummary {
            status: RunStatus::Completed,
            epochs_completed: 2,
            early_stopped: false,
            best,
            best_metrics,
            epochs: Vec::new(),
            last: None,
            best_weights: None,
        }
    }

    #[test]
    fn recover_best_metrics_restores_per_class_rows_after_resume() {
        let dir = TestDir::new("cli-recover-best-metrics");
        let rows = vec![
            ClassMetrics { class: 0, map50: 0.4, map50_95: 0.25, precision: 0.5, recall: 0.6 },
            ClassMetrics { class: 1, map50: 0.6, map50_95: 0.35, precision: 0.7, recall: 0.8 },
        ];
        let ep1 = Epoch {
            epoch: 1,
            train_loss: Loss { box_: 1.0, cls: 1.0, dfl: 1.0, total: 3.0 },
            val: sample_val(0.30, rows.clone()),
            duration_s: 1.2,
        };
        let ep2 = Epoch { epoch: 2, val: sample_val(0.20, vec![]), ..ep1.clone() };
        let line = |ep: &Epoch| {
            format!("{}\n", serde_json::to_string(&event_record(&RunEvent::Epoch(ep.clone()))).unwrap())
        };
        let content = format!("{}{}", line(&ep1), line(&ep2));
        std::fs::write(dir.join("metrics.jsonl"), &content).unwrap();

        let resumed_scalars = ValMetrics { best_f1_conf: None, ..sample_val(0.30, Vec::new()) };
        let summary = sample_summary(Some((1, 0.30)), Some(resumed_scalars.clone()));
        let recovered = recover_best_metrics(&summary, dir.path()).unwrap();
        assert_eq!((&recovered.per_class, recovered.best_f1_conf), (&rows, Some(0.42)));

        let conflict =
            sample_summary(Some((1, 0.30)), Some(ValMetrics { best_f1_conf: Some(0.88), ..resumed_scalars }));
        let kept = recover_best_metrics(&conflict, dir.path()).unwrap();
        assert!(kept.per_class.is_empty() && kept.best_f1_conf == Some(0.88));

        let mismatch = sample_summary(
            Some((1, 0.99)),
            Some(ValMetrics { map50_95: 0.99, best_f1_conf: None, per_class: Vec::new(), ..recovered }),
        );
        assert!(recover_best_metrics(&mismatch, dir.path()).unwrap().per_class.is_empty());

        let alt_rows = vec![
            ClassMetrics { class: 0, map50: 0.2, map50_95: 0.15, precision: 0.4, recall: 0.5 },
            ClassMetrics { class: 1, map50: 0.8, map50_95: 0.45, precision: 0.8, recall: 0.9 },
        ];
        std::fs::write(
            dir.join("metrics.jsonl"),
            format!("{content}{}", line(&Epoch { val: sample_val(0.30, alt_rows), ..ep1 })),
        )
        .unwrap();
        let ambiguous = recover_best_metrics(&summary, dir.path()).unwrap();
        assert!(ambiguous.per_class.is_empty() && ambiguous.best_f1_conf.is_none());

        let empty = TestDir::new("cli-recover-best-metrics-missing");
        assert!(recover_best_metrics(&summary, empty.path()).unwrap().per_class.is_empty());

        let no_best = sample_summary(None, Some(sample_val(0.30, rows.clone())));
        assert_eq!(recover_best_metrics(&no_best, dir.path()).unwrap().per_class, rows);
    }

    #[test]
    fn auto_batch_json_distinguishes_resume_from_cpu_fallback() {
        let mut cfg = TrainConfig::default();
        assert!(auto_batch_json(&cfg, None, 1, false).is_none());
        (cfg.auto_batch, cfg.batch, cfg.auto_batch_target) = (true, 8, 0.75);

        let cpu = auto_batch_json(&cfg, None, 8, false).unwrap();
        assert_eq!(
            (&cpu["probed"], &cpu["fallback"], cpu.get("resumed")),
            (&json!(false), &json!("cpu"), None)
        );
        assert_eq!(
            (&cpu["chosen_batch"], &cpu["grad_accum"], &cpu["effective_batch"]),
            (&json!(8), &json!(8), &json!(64))
        );

        let resumed = auto_batch_json(&cfg, None, 8, true).unwrap();
        assert_eq!(
            (&resumed["probed"], &resumed["resumed"], resumed.get("fallback")),
            (&json!(false), &json!(true), None)
        );
        assert_eq!(
            (&resumed["chosen_batch"], &resumed["grad_accum"], &resumed["effective_batch"]),
            (&json!(8), &json!(8), &json!(64))
        );
    }
}
