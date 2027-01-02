//! The training-run tools: train (or resume), status, list, stop, reorder and compare.

use std::collections::{BTreeMap, HashSet};
use std::fmt::Write as _;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use folo_api::{LogLevel, LogLine, QueueRequest, Run, RunMetrics};
use folo_server::store::{
    AutoBatchOptions, LogsQuery, MAX_RUN_NAME_CHARS, MetricsQuery, QueueMove, RunOptions,
    check_auto_batch_options, check_max_preempt_retries, parse_arch_override,
};
use rmcp::model::JsonObject;
use serde_json::Value;

use super::arguments::{check_name_at, check_range, ensure_with, parse_args};
use super::results::{
    MAX_NAME_CHARS, MAX_RESULT_BYTES, Output, enum_word, json_len, out, page_of_window, page_window, short,
};
use crate::errors::{Error, invalid_arguments};
use crate::server::Inner;
use crate::types::*;

delegate_methods! {
    fn invalid_config(msg: impl Into<String>) -> Error { Error::new(http::StatusCode::BAD_REQUEST, "invalid_config", msg) }
    /// A run as a list item: names and the error cut so every item is small.
    fn run_summary(mut r: Run) -> Run {
        (r.name, r.config.name, r.error) = (short(&r.name, MAX_NAME_CHARS), short(&r.config.name, MAX_NAME_CHARS), r.error.map(|e| short(&e, 500)));
        r
    }
}

impl Inner {
    delegate_methods! {
        /// Tracks embedded local runs so they are stopped on disconnect; proxied and cloud runs outlive the session.
        fn track_local_run(&self, run: &Run) {
            if self.proxy.is_none() && run.config.compute.is_none() {
                let mut created = self.created_runs.lock().unwrap();
                if !created.contains(&run.id) { created.push(run.id.clone()); }
            }
        }
        async fn resume(&self, id: String, args: JsonObject) -> Result<Output, Error> {
            let rid = id.clone();
            let dataset_id = self.blocking(move |s| Ok(s.get_run(&rid)?.config.dataset_id)).await?;
            self.ensure_dataset(&dataset_id).await?;
            let run = self.blocking(move |s| s.resume_run(&id, &args)).await.map_err(|e| self.amp_hint(e, true))?;
            self.track_local_run(&run);
            let summary = format!("resuming {} ({}) after epoch {} of {}; follow it with run_status or folo://runs/{}", run.id, run.name, run.epoch, run.epochs, run.id);
            out(&TrainResult { run_id: run.id, status: run.status }, summary)
        }
        pub(super) async fn list_runs(&self, a: ListRunsArgs) -> Result<Output, Error> {
            let (offset, limit) = page_window(a.cursor.as_deref(), a.limit)?;
            let mut all = self.blocking(|s| s.list_runs()).await?;
            if let Some(st) = a.status { all.retain(|r| r.status == st); }
            let page = page_of_window(all.into_iter().map(run_summary).collect(), offset, limit);
            out(&page, format!("{} of {} runs", page.items.len(), page.total))
        }
        pub(super) async fn stop_run(&self, a: RunIdArgs) -> Result<Output, Error> {
            let run = self.blocking(move |s| s.stop_run(&a.run_id)).await?;
            out(&run, format!("{}: {}", run.id, enum_word(run.status)))
        }
        pub(super) async fn reorder_run(&self, a: ReorderRunArgs) -> Result<Output, Error> {
            let mv = QueueMove::parse(QueueRequest { action: a.action, position: a.position })?;
            let run = self.blocking(move |s| s.move_run(&a.run_id, mv)).await?;
            let place = run.queue_position.map_or_else(|| enum_word(run.status), |p| format!("queue position {p}"));
            let summary = format!("{}: {place}", run.id);
            out(&crate::map_fields!(run => ReorderResult { status, queue_position; run_id: run.id }), summary)
        }
    }

    pub(crate) async fn train(&self, mut args: JsonObject) -> Result<Output, Error> {
        if let Some(id) = args.get("resume_run_id").filter(|v| !v.is_null()) {
            let id =
                id.as_str().ok_or_else(|| invalid_arguments("resume_run_id must be a string"))?.to_string();
            return self.resume(id, args).await;
        }
        let mut batch_was_auto = false;
        if let Some(Value::String(s)) = args.get("batch") {
            if s != "auto" {
                return Err(invalid_config(format!(
                    "invalid train config: batch must be an integer in 1..=1024 or \"auto\", got \"{s}\""
                )));
            }
            if args.get("auto_batch").and_then(Value::as_bool) == Some(false) {
                return Err(invalid_config("batch: \"auto\" conflicts with auto_batch: false"));
            }
            batch_was_auto = true;
            args.remove("batch");
        }
        let explicit_arch = args.get("arch").and_then(Value::as_str).map(str::to_string);
        let mut arch_override = None;
        if let Some(raw) = &explicit_arch {
            let (api_arch, ov) = parse_arch_override(raw)
                .map_err(|e| invalid_config(format!("invalid train config: {}", e.body.message)))?;
            if ov.is_some() {
                args.insert("arch".into(), Value::String(api_arch.as_str().into()));
                arch_override = ov;
            }
        }
        let a: TrainArgs = parse_args(args).map_err(|mut e| {
            if !e.body.message.contains("missing field") {
                e.body.code = "invalid_config".into();
                if let Some(rest) = e.body.message.strip_prefix("invalid arguments: ") {
                    e.body.message = format!("invalid train config: {rest}");
                }
            }
            e
        })?;
        let auto_batch = AutoBatchOptions {
            enabled: batch_was_auto || a.auto_batch.unwrap_or(false),
            target_utilization: a.auto_batch_target,
        };
        check_auto_batch_options(&auto_batch)?;
        check_max_preempt_retries(a.max_preempt_retries, a.config.compute.is_some())?;
        check_name_at("name", &a.config.name, MAX_RUN_NAME_CHARS)?;
        self.ensure_dataset(&a.config.dataset_id).await?;
        let mut summary_arch = arch_override.clone();
        if let Some(w) = a.config.weights.clone() {
            let w_id = w.clone();
            let model_arch = self.blocking(move |s| s.model_arch(&w_id)).await?;
            if let Some(arch) = explicit_arch
                && model_arch != arch
            {
                return Err(invalid_config(format!(
                    "arch is {arch}, but the weights {w} are {model_arch}: a fine-tune takes the weights' architecture",
                ))
                .hint("leave `arch` out when `weights` is set (or set it to the weights' arch)"));
            }
            if model_arch.starts_with("folo2-") {
                summary_arch = Some(model_arch.clone());
                arch_override = Some(model_arch);
            }
        }
        let auto_note = if auto_batch.enabled { " (auto-batch)" } else { "" };
        let spot_note = a.max_preempt_retries.map_or_else(String::new, |n| format!(" (spot retries: {n})"));
        let options =
            RunOptions { auto_batch, arch: arch_override, max_preempt_retries: a.max_preempt_retries };
        let run = self
            .blocking(move |s| s.create_run_with_options(a.config, options))
            .await
            .map_err(|e| self.amp_hint(e, false))?;
        self.track_local_run(&run);
        let arch_label = summary_arch.as_deref().unwrap_or_else(|| run.config.arch.as_str());
        let summary = format!(
            "started {} ({}): {} on {}, {} epochs{auto_note}{spot_note}; follow it with run_status or folo://runs/{}",
            run.id, run.name, arch_label, run.config.dataset_id, run.epochs, run.id
        );
        out(&TrainResult { run_id: run.id, status: run.status }, summary)
    }

    fn amp_hint(&self, mut e: Error, resume: bool) -> Error {
        if e.body.code != "not_supported" {
            return e;
        }
        let restart = match &self.proxy {
            Some(p) => format!("restart the `folo serve` at {} with `--tensor-cores`", p.base()),
            None if self.mock => "this mock server's tensor cores are off".into(),
            None => {
                "restart this MCP server with tensor cores: add `--tensor-cores` to `folo mcp`'s args (or \
                     FOLO_GPU_TENSOR_CORES=1 to its `env`) in the MCP client's config"
                    .into()
            }
        };
        e.body.hint = Some(if resume {
            format!(
                "the run trained in mixed precision and resumes in it: {restart}; or train further in f32 with a new \
                 `train` whose `weights` is the run's model"
            )
        } else {
            format!(
                "set `amp: false` to train in f32 (or `device: \"auto\"` if the run asked for the CPU), or {restart}; \
                 folo_info's `capabilities.amp` says when amp is available"
            )
        });
        e
    }

    pub(super) async fn run_status(&self, a: RunStatusArgs) -> Result<Output, Error> {
        check_range("log_lines", a.log_lines, 0, 200)?;
        let (id, n) = (a.run_id, a.log_lines as usize);
        let of = id.clone();
        // The run first: metrics read before it could lack the last epoch of a run it calls finished.
        let (run, preemption) = self.blocking(move |s| s.get_run_with_preemption(&of)).await?;
        let of = id.clone();
        let metrics = self.start(move |s| s.run_metrics(&of, &MetricsQuery::every(u64::MAX)));
        let log = self.start(move |s| s.run_logs(&id, &LogsQuery::last(WARNING_SCAN_LINES)));
        let (metrics, mut log) = (metrics.await?, log.await?.lines);
        let cloud_preemption = preemption.map(|p| {
            crate::map_fields!(p => CloudPreemptionSummary {
                retries, max_retries, recovering, preempted_instances
            })
        });
        let warnings = log_warnings(&log);
        log.drain(..log.len().saturating_sub(n));
        let mut r = RunStatusResult {
            run,
            cloud_preemption,
            last_step: metrics.steps.last().copied(),
            last_epoch: metrics.epochs.last().cloned(),
            warnings,
            log,
        };
        let over = json_len(&r).saturating_sub(MAX_RESULT_BYTES);
        drop_oldest(&mut r.log, over);
        if json_len(&r) > MAX_RESULT_BYTES
            && let Some(e) = r.last_epoch.as_mut()
        {
            e.val.per_class.clear();
        }
        let mut line = run_line(&r.run, r.cloud_preemption.as_ref());
        if let Some(w) = r.warnings.first() {
            let _ = write!(line, "; warning: {w}");
            if r.warnings.len() > 1 {
                let _ = write!(line, " (+{} more in `warnings`)", r.warnings.len() - 1);
            }
        }
        out(&r, line)
    }

    /// The runs of `ids` and their metrics, each run read at the same time as the others. Awaited in the order of
    /// `ids`, so the error is the first failing run's, and it does not wait for the runs after it: their requests in
    /// flight finish unseen, and the ones not sent yet never are.
    async fn runs_with_metrics(&self, ids: Vec<String>) -> Result<Vec<(Run, RunMetrics)>, Error> {
        let first_failed = Arc::new(AtomicUsize::new(usize::MAX));
        let reads: Vec<_> = ids
            .into_iter()
            .enumerate()
            .map(|(i, id)| {
                let first_failed = first_failed.clone();
                self.start(move |s| {
                    let given_up = || first_failed.load(Ordering::SeqCst) < i;
                    let read = || {
                        if !given_up() {
                            let run = s.get_run(&id)?;
                            if !given_up() {
                                return Ok(Some((run, s.run_metrics(&id, &MetricsQuery::every(u64::MAX))?)));
                            }
                        }
                        Ok(None)
                    };
                    read().inspect_err(|_| {
                        first_failed.fetch_min(i, Ordering::SeqCst);
                    })
                })
            })
            .collect();
        let mut runs = Vec::with_capacity(reads.len());
        for read in reads {
            // Nothing is left out: only a run after a failed one gives up, and that error has returned by now.
            runs.extend(read.await?);
        }
        Ok(runs)
    }

    pub(super) async fn compare_runs(&self, a: CompareArgs) -> Result<Output, Error> {
        ensure_with((2..=8).contains(&a.run_ids.len()), || {
            format!("run_ids must hold 2 to 8 ids, got {}", a.run_ids.len())
        })?;
        let runs = self.runs_with_metrics(a.run_ids).await?;
        let entries: Vec<_> = runs
            .iter()
            .map(|(run, m)| CompareEntry {
                run_id: run.id.clone(),
                name: run.name.clone(),
                status: run.status,
                arch: run.config.arch,
                epochs_done: m.epochs.len() as u32,
                epochs: run.epochs,
                best: run.best,
                best_metrics: run
                    .best
                    .and_then(|b| m.epochs.iter().find(|e| e.epoch == b.epoch))
                    .map(|e| metrics_of(&e.val)),
                final_train_loss: m.epochs.last().map(|e| e.train_loss),
                duration_s: (m.epochs.iter().map(|e| e.duration_s).sum::<f64>() * 10.0).round() / 10.0,
            })
            .collect();
        let configs: Vec<Value> =
            runs.iter().map(|(r, _)| serde_json::to_value(&r.config).unwrap_or_default()).collect();
        let result = CompareResult { runs: entries, config_diff: config_diff(&configs) };
        let best = result
            .runs
            .iter()
            .filter_map(|e| e.best.map(|b| (e, b)))
            .max_by(|x, y| x.1.map50_95.total_cmp(&y.1.map50_95));
        let summary = match best {
            Some((e, b)) => format!(
                "{} runs; best {} ({}) with mAP50-95 {:.3} at epoch {}; {} config fields differ",
                result.runs.len(),
                e.run_id,
                e.name,
                b.map50_95,
                b.epoch,
                result.config_diff.len()
            ),
            None => format!("{} runs, none validated yet", result.runs.len()),
        };
        out(&result, summary)
    }
}

/// Log lines `run_status` reads for its `warnings` (the server's `/logs` maximum).
const WARNING_SCAN_LINES: usize = 5000;
/// Distinct `warn` lines `run_status` reports.
pub(super) const MAX_WARNINGS: usize = 5;

delegate_methods! {
    /// The distinct `warn`-level messages of a run's log, oldest first, at most [`MAX_WARNINGS`] (each capped at 400 characters).
    pub(super) fn log_warnings(log: &[LogLine]) -> Vec<String> {
        let mut out = Vec::new();
        for l in log.iter().filter(|l| l.level == LogLevel::Warn) {
            let m = folo_api::codes::cap(&l.message, 400);
            if !out.contains(&m) { out.push(m); if out.len() == MAX_WARNINGS { break; } }
        }
        out
    }
    /// Removes the oldest lines until the JSON of `log` is at least `over` bytes shorter, or nothing is left.
    pub(super) fn drop_oldest(log: &mut Vec<LogLine>, over: usize) {
        let (mut freed, mut dropped) = (0, 0);
        while freed < over && dropped < log.len() {
            freed += json_len(&log[dropped]) + usize::from(dropped + 1 < log.len());
            dropped += 1;
        }
        log.drain(..dropped);
    }
}

fn run_line(r: &Run, preemption: Option<&CloudPreemptionSummary>) -> String {
    let mut s = format!(
        "{} ({}): {}, epoch {}/{}, step {}",
        r.id,
        r.name,
        enum_word(r.status),
        r.epoch,
        r.epochs,
        r.step
    );
    if let Some(p) = preemption {
        if p.recovering {
            let _ = write!(s, ", spot recovery in progress (preemptions {}/{})", p.retries, p.max_retries);
        } else if p.retries > 0 {
            let _ = write!(s, ", spot preemptions {}/{}", p.retries, p.max_retries);
        }
    }
    if let Some(b) = r.best {
        let _ = write!(s, ", best mAP50-95 {:.3} at epoch {}", b.map50_95, b.epoch);
    }
    if let Some(eta) = r.eta_s {
        let _ = write!(s, ", ETA {eta:.0} s");
    }
    if let Some(m) = &r.model_id {
        let _ = write!(s, ", model {m}");
    }
    if let Some(e) = &r.error {
        let _ = write!(s, ", error: {e}");
    }
    s
}

/// Dotted-path fields whose values differ between `configs`, with one value per config.
pub(super) fn config_diff(configs: &[Value]) -> BTreeMap<String, Vec<Value>> {
    fn flatten(prefix: &str, v: &Value, out: &mut BTreeMap<String, Value>) {
        match v {
            Value::Object(m) => {
                for (k, v) in m {
                    flatten(&if prefix.is_empty() { k.clone() } else { format!("{prefix}.{k}") }, v, out);
                }
            }
            other => {
                out.insert(prefix.to_string(), other.clone());
            }
        }
    }
    let flat: Vec<BTreeMap<String, Value>> = configs
        .iter()
        .map(|c| {
            let mut m = BTreeMap::new();
            flatten("", c, &mut m);
            m
        })
        .collect();
    flat.iter()
        .flat_map(BTreeMap::keys)
        .collect::<HashSet<_>>()
        .into_iter()
        .filter_map(|k| {
            let values: Vec<Value> = flat.iter().map(|m| m.get(k).cloned().unwrap_or(Value::Null)).collect();
            values.windows(2).any(|w| w[0] != w[1]).then(|| (k.clone(), values))
        })
        .collect()
}
