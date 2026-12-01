//! A run's history: event subscriptions, cached metrics, streaming logs, and crash reconciliation.

use std::borrow::Cow;
use std::collections::VecDeque;
use std::fs::File;
use std::io::{BufRead, BufReader, Read, Seek, SeekFrom};
use std::path::Path;
use std::sync::Arc;
use std::time::SystemTime;

use folo_api::{BestEpoch, Epoch, LogLevel, LogLine, RunEvent, RunLogs, RunMetrics, Step};
use serde::Deserialize;

use crate::error::Result;
use crate::store::{
    LogsQuery, MetricsQuery, RunSseResync, RunSseStream, RunSseSubscription, SseFrame, Subscription,
};
use crate::util::{fnv1a, parse_rfc3339, rfc3339, unix_now};

use super::entry::{model_metrics, status_event};
use super::{RunFile, Runs, best_from_ckpt};

const HASH_WINDOW: u64 = 512;

#[derive(Default)]
pub(super) struct MetricsCache {
    offset: u64,
    file_len: u64,
    modified: Option<SystemTime>,
    prefix_hash: u64,
    tail_hash: u64,
    parsed: ParsedMetrics,
    #[cfg(test)]
    pub(super) full_parses: u64,
}

#[derive(Clone, Default)]
struct ParsedMetrics {
    steps: Vec<Step>,
    epochs: Vec<Epoch>,
    last_status: Option<String>,
    resumed_epoch: Option<u32>,
}

#[derive(Deserialize)]
struct EventTag<'a> {
    #[serde(borrow)]
    event: Cow<'a, str>,
}

#[derive(Deserialize)]
struct StatusTag<'a> {
    #[serde(borrow)]
    status: Cow<'a, str>,
}

#[derive(Deserialize)]
struct ResumeTag {
    #[serde(default)]
    epoch: Option<u32>,
}

struct StrCheck;
impl<'de> Deserialize<'de> for StrCheck {
    fn deserialize<D: serde::Deserializer<'de>>(d: D) -> std::result::Result<Self, D::Error> {
        struct V;
        impl serde::de::Visitor<'_> for V {
            type Value = StrCheck;
            fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                f.write_str("a string")
            }
            fn visit_str<E: serde::de::Error>(self, _: &str) -> std::result::Result<Self::Value, E> {
                Ok(StrCheck)
            }
            fn visit_string<E: serde::de::Error>(self, _: String) -> std::result::Result<Self::Value, E> {
                Ok(StrCheck)
            }
        }
        d.deserialize_str(V)
    }
}

#[derive(Deserialize)]
struct LogLineCheck {
    #[serde(rename = "t")]
    _t: StrCheck,
    #[serde(rename = "level")]
    _level: LogLevel,
    #[serde(rename = "message")]
    _message: StrCheck,
}

impl ParsedMetrics {
    fn apply_line(&mut self, line: &[u8]) {
        if line.is_empty() {
            return;
        }
        let Ok(tag) = serde_json::from_slice::<EventTag<'_>>(line) else { return };
        match tag.event.as_ref() {
            "step" => {
                if let Ok(s) = serde_json::from_slice::<Step>(line) {
                    while self.steps.last().is_some_and(|l| l.step >= s.step) {
                        self.steps.pop();
                    }
                    while self.epochs.last().is_some_and(|e| e.epoch >= s.epoch) {
                        self.epochs.pop();
                    }
                    self.steps.push(s);
                    self.resumed_epoch = None;
                }
            }
            "epoch" => {
                if let Ok(e) = serde_json::from_slice::<Epoch>(line) {
                    while self.epochs.last().is_some_and(|x| x.epoch >= e.epoch) {
                        self.epochs.pop();
                    }
                    self.epochs.push(e);
                    self.resumed_epoch = None;
                }
            }
            "status" => {
                if let Ok(st) = serde_json::from_slice::<StatusTag<'_>>(line) {
                    if st.status == "running" && self.resumed_epoch.is_none() && !self.steps.is_empty() {
                        let keep = self.epochs.last().map_or(0, |e| e.epoch);
                        self.steps.retain(|s| s.epoch <= keep);
                        self.resumed_epoch = Some(keep);
                    }
                    self.last_status = Some(st.status.into_owned());
                }
            }
            "resume" => {
                let keep = serde_json::from_slice::<ResumeTag>(line)
                    .ok()
                    .and_then(|r| r.epoch)
                    .unwrap_or_else(|| self.epochs.last().map_or(0, |e| e.epoch));
                self.epochs.retain(|e| e.epoch <= keep);
                self.steps.retain(|s| s.epoch <= keep);
                self.resumed_epoch = Some(keep);
            }
            _ => {}
        }
    }

    fn select_with_tail(
        &self,
        epochs_done: u32,
        waiting_resume: bool,
        tail: &[Step],
        q: &MetricsQuery,
    ) -> RunMetrics {
        let legacy_hide =
            self.resumed_epoch.is_none() && waiting_resume && self.last_status.as_deref() != Some("running");
        let completed = epochs_done.max(self.epochs.last().map_or(0, |e| e.epoch));
        let mut last = if legacy_hide {
            self.steps.iter().rev().find(|s| s.epoch <= completed).map_or(0, |s| s.step)
        } else {
            self.steps.last().map_or(0, |s| s.step)
        };
        let start = q.after_step.map_or(0, |after| self.steps.partition_point(|s| s.step <= after));
        let mut steps: Vec<Step> = if legacy_hide {
            self.steps[start..].iter().copied().filter(|s| s.epoch <= completed).collect()
        } else {
            self.steps[start..].to_vec()
        };
        for &s in tail {
            if s.step <= last {
                continue;
            }
            if q.after_step.is_some() && s.step != last + 1 {
                break;
            }
            last = s.step;
            if q.after_step.is_none_or(|a| s.step > a) {
                steps.push(s);
            }
        }
        if q.every > 1 {
            let latest = steps.last().map(|s| s.step);
            steps.retain(|s| s.step % q.every == 0 || Some(s.step) == latest);
        }
        let ep_start = q.after_epoch.map_or(0, |after| self.epochs.partition_point(|e| e.epoch <= after));
        RunMetrics { steps, epochs: self.epochs[ep_start..].to_vec() }
    }
}

impl MetricsCache {
    fn reset(&mut self) {
        (self.offset, self.file_len, self.modified, self.prefix_hash, self.tail_hash) = (0, 0, None, 0, 0);
        self.parsed = ParsedMetrics::default();
    }

    fn read_select(
        &mut self,
        path: &Path,
        epochs_done: u32,
        waiting_resume: bool,
        tail: &[Step],
        q: &MetricsQuery,
    ) -> RunMetrics {
        let Ok(mut file) = File::open(path) else {
            self.reset();
            return self.parsed.select_with_tail(epochs_done, waiting_resume, tail, q);
        };
        let Ok(meta) = file.metadata() else {
            self.reset();
            return self.parsed.select_with_tail(epochs_done, waiting_resume, tail, q);
        };
        let (file_len, modified) = (meta.len(), meta.modified().ok());
        let can_reuse = self.offset > 0
            && file_len >= self.offset
            && !(file_len == self.file_len && modified != self.modified)
            && verify_windows(&mut file, self.offset, self.prefix_hash, self.tail_hash);
        if !can_reuse {
            self.reset();
            #[cfg(test)]
            {
                self.full_parses += 1;
            }
        }

        let (mut trailing, old_offset) = (None, self.offset);
        if file_len > self.offset && file.seek(SeekFrom::Start(self.offset)).is_ok() {
            let (mut reader, mut buf) = (BufReader::new(&mut file), Vec::new());
            loop {
                buf.clear();
                match reader.read_until(b'\n', &mut buf) {
                    Ok(0) | Err(_) => break,
                    Ok(n) if buf.ends_with(b"\n") => {
                        self.offset += n as u64;
                        self.parsed.apply_line(trim_line(&buf));
                    }
                    Ok(_) => {
                        trailing = Some(std::mem::take(&mut buf));
                        break;
                    }
                }
            }
        }
        (self.file_len, self.modified) = (file_len, modified);
        if self.offset != old_offset && self.offset > 0 {
            self.prefix_hash = hash_slice(&mut file, 0, self.offset.min(HASH_WINDOW)).unwrap_or(0);
            let tail_start = self.offset.saturating_sub(HASH_WINDOW);
            self.tail_hash = hash_slice(&mut file, tail_start, self.offset - tail_start).unwrap_or(0);
        }

        if let Some(last_line) = trailing {
            let mut snapshot = self.parsed.clone();
            snapshot.apply_line(trim_line(&last_line));
            snapshot.select_with_tail(epochs_done, waiting_resume, tail, q)
        } else {
            self.parsed.select_with_tail(epochs_done, waiting_resume, tail, q)
        }
    }
}

fn trim_line(line: &[u8]) -> &[u8] {
    let line = line.strip_suffix(b"\n").unwrap_or(line);
    line.strip_suffix(b"\r").unwrap_or(line)
}

fn hash_slice(file: &mut File, start: u64, len: u64) -> Option<u64> {
    let mut buf = [0u8; HASH_WINDOW as usize];
    let n = usize::try_from(len).ok()?.min(buf.len());
    file.seek(SeekFrom::Start(start)).ok()?;
    file.read_exact(&mut buf[..n]).ok()?;
    Some(fnv1a(&buf[..n]))
}

fn verify_windows(file: &mut File, offset: u64, prefix_hash: u64, tail_hash: u64) -> bool {
    let tail_start = offset.saturating_sub(HASH_WINDOW);
    hash_slice(file, 0, offset.min(HASH_WINDOW)) == Some(prefix_hash)
        && hash_slice(file, tail_start, offset - tail_start) == Some(tail_hash)
}

impl Runs {
    /// Subscribes to typed live events for run `id`.
    pub fn subscribe(&self, id: &str) -> Result<Subscription> {
        let e = self.get(id)?;
        let st = e.lock_live()?;
        Ok(Subscription { initial: status_event(&st.file.run), events: e.tx.subscribe() })
    }

    /// Subscribes to pre-serialized SSE frames with weak resync recovery for run `id`.
    pub fn subscribe_sse(&self, id: &str) -> Result<RunSseSubscription> {
        let e = self.get(id)?;
        let (initial, frames) = {
            let st = e.lock_live()?;
            (status_event(&st.file.run), e.sse_tx.subscribe())
        };
        let weak = Arc::downgrade(&e);
        let resync: RunSseResync = Arc::new(move || {
            let entry = weak.upgrade()?;
            let st = entry.state.lock().unwrap_or_else(|p| p.into_inner());
            (!st.deleted).then(|| (status_event(&st.file.run), entry.sse_tx.subscribe()))
        });
        Ok(RunSseSubscription {
            initial: SseFrame::run(&RunEvent::Status(initial)),
            stream: RunSseStream::Frames(frames),
            resync: Some(resync),
        })
    }

    /// Returns metric history merged with unflushed live tail steps for run `id`.
    pub fn metrics(&self, id: &str, q: &MetricsQuery) -> Result<RunMetrics> {
        let e = self.get(id)?;
        let path = e.dir.join("metrics.jsonl");
        loop {
            let (attempt, tail, epochs_done, waiting_resume) = {
                let st = e.lock_live()?;
                (st.attempt, st.tail.clone(), st.file.epochs_done, st.file.resumed_at.is_some())
            };
            let m = e.metrics_cache.lock().unwrap().read_select(&path, epochs_done, waiting_resume, &tail, q);
            if e.lock_live()?.attempt == attempt {
                return Ok(m);
            }
        }
    }

    /// Streams log lines selected by `q` for run `id`.
    pub fn logs(&self, id: &str, q: &LogsQuery) -> Result<RunLogs> {
        let e = self.get(id)?;
        drop(e.lock_live()?);
        let logs = read_logs(&e.dir.join("log.jsonl"), q);
        if logs.total == 0 {
            drop(e.lock_live()?);
        }
        Ok(logs)
    }
}

pub(super) fn read_logs(path: &Path, q: &LogsQuery) -> RunLogs {
    let Ok(file) = File::open(path) else { return RunLogs { lines: Vec::new(), total: 0 } };
    let (mut reader, mut buf, mut total) = (BufReader::new(file), Vec::new(), 0u64);
    let mut after_lines = Vec::with_capacity(if q.after.is_some() { q.limit.min(1024) } else { 0 });
    let mut ring: VecDeque<Vec<u8>> =
        VecDeque::with_capacity(if q.after.is_none() { q.limit.min(1024) } else { 0 });

    loop {
        buf.clear();
        if !matches!(reader.read_until(b'\n', &mut buf), Ok(n) if n > 0) {
            break;
        }
        let line = trim_line(&buf);
        if line.is_empty() {
            continue;
        }
        if let Some(after) = q.after {
            if total < after || after_lines.len() >= q.limit {
                if serde_json::from_slice::<LogLineCheck>(line).is_ok() {
                    total += 1;
                }
            } else if let Ok(parsed) = serde_json::from_slice::<LogLine>(line) {
                after_lines.push(parsed);
                total += 1;
            }
        } else if serde_json::from_slice::<LogLineCheck>(line).is_ok() {
            total += 1;
            if q.limit > 0 {
                if ring.len() == q.limit {
                    let mut slot = ring.pop_front().expect("ring non-empty");
                    slot.clear();
                    slot.extend_from_slice(line);
                    ring.push_back(slot);
                } else {
                    ring.push_back(line.to_vec());
                }
            }
        }
    }
    let lines = if q.after.is_some() {
        after_lines
    } else {
        ring.iter().filter_map(|raw| serde_json::from_slice::<LogLine>(raw).ok()).collect()
    };
    RunLogs { lines, total }
}

pub(super) fn reconcile(file: &mut RunFile, dir: &Path) {
    if file.run.started.is_some() {
        file.run.finished = last_trained(file, dir).map(rfc3339);
    }
    let metrics_path = dir.join("metrics.jsonl");
    super::ensure_trailing_newline(&metrics_path);
    super::ensure_trailing_newline(&dir.join("log.jsonl"));
    let m = read_metrics(&metrics_path);
    let ckpt = crate::engine::read_model_file(&dir.join("weights").join("last.folo"))
        .ok()
        .and_then(|f| f.checkpoint().map(|c| (c.epoch, c.best)));
    let from_metrics = m.epochs.last().map_or(0, |e| e.epoch);
    let from_ckpt = ckpt.map_or(0, |(e, _)| e.min(u32::MAX as u64) as u32);
    let done = file.epochs_done.max(from_metrics).max(from_ckpt);
    if done == file.epochs_done {
        return;
    }
    let mut best = file.run.best;
    for e in &m.epochs {
        if best.is_none_or(|b| e.val.map50_95 > b.map50_95) {
            best = Some(BestEpoch { epoch: e.epoch, map50_95: e.val.map50_95 });
        }
    }
    if let Some((_, b)) = ckpt
        && let Some(cb) = best_from_ckpt(b, None)
        && best.is_none_or(|x| cb.map50_95 > x.map50_95)
    {
        best = Some(cb);
    }
    file.run.best = best;
    file.last_metrics = m.epochs.last().filter(|e| e.epoch == done).map(|e| model_metrics(&e.val));
    file.epochs_done = done;
}

fn last_trained(file: &RunFile, dir: &Path) -> Option<f64> {
    let started = file.run.started.as_deref().and_then(parse_rfc3339)?;
    let written = || {
        ["run.json", "metrics.jsonl", "log.jsonl", "weights/last.folo"]
            .iter()
            .filter_map(|f| std::fs::metadata(dir.join(f)).and_then(|m| m.modified()).ok())
            .filter_map(|t| t.duration_since(std::time::UNIX_EPOCH).ok())
            .map(|d| d.as_secs() as f64)
            .reduce(f64::max)
    };
    let at = file.alive_at.or_else(written).into_iter().chain(file.resumed_at).reduce(f64::max)?;
    Some(at.clamp(started, unix_now().floor().max(started)))
}

pub(super) fn read_metrics(path: &Path) -> RunMetrics {
    let mut cache = MetricsCache::default();
    cache.read_select(path, 0, false, &[], &MetricsQuery::default())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::runs::tests::{make_epoch, make_epoch_map, make_step, record_ev, sample_run, test_runs};
    use crate::runs::{RunEntry, Runs, append_line, mark_resume, now};
    use crate::throughput::Throughput;
    use folo_api::{RunStatus, StatusEvent};
    use folo_test_support::TestDir;

    fn write_valid_checkpoint(path: &Path, epoch: u64, best_epoch_zero_based: i64, best_fitness: f64) {
        use folo_core::rng::Rng;
        use folo_nn::io::{
            BestState, CheckpointParts, FileKind, Metadata, ModelConfig, RngState, save_checkpoint,
        };
        use folo_nn::optim::{Sgd, StandardGroups};
        use folo_nn::{DecayKind, Linear, LrSchedule};
        let mut rng = Rng::seed(0);
        let model = Linear::new(2, 2, true, &mut rng);
        let optim = Sgd::new(StandardGroups::from_module(&model).into_groups(0.01, 0.9, 5e-4)).unwrap();
        let sched = LrSchedule::new(DecayKind::Cosine, 5, 2, 0.01, 0.0, 0.1, 0.8).unwrap();
        let meta =
            Metadata::new(FileKind::Checkpoint, ModelConfig::new("n", 1).unwrap(), vec!["box".into()], 64)
                .unwrap();
        let rng_state = RngState { seed: 0, streams: [("data".to_string(), Rng::seed(0))].into() };
        let train_cfg = serde_json::json!({ "epochs": 5 });
        let parts = CheckpointParts {
            model: &model,
            ema: None,
            optimizer: &optim,
            schedule: &sched,
            rng: &rng_state,
            epoch,
            best: BestState { fitness: Some(best_fitness), epoch: best_epoch_zero_based },
            train_config: &train_cfg,
        };
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        save_checkpoint(path, &meta, &parts).unwrap();
    }

    #[test]
    fn resume_boundary_never_leaks_discarded_steps_when_first_resumed_step_is_skipped() {
        let dir = TestDir::new("history-resume-boundary");
        let path = dir.join("metrics.jsonl");
        let lines = [
            record_ev(RunEvent::Status(StatusEvent::new(RunStatus::Running, None))),
            record_ev(RunEvent::Step(make_step(1, 1, 3.0))),
            record_ev(RunEvent::Step(make_step(1, 2, 2.5))),
            record_ev(RunEvent::Epoch(make_epoch(1))),
            record_ev(RunEvent::Step(make_step(2, 3, 9.0))),
            record_ev(RunEvent::Step(make_step(2, 4, 8.0))),
        ];
        std::fs::write(&path, lines.join("\n") + "\n").unwrap();
        mark_resume(&path, 1);

        let m = read_metrics(&path);
        assert_eq!(m.steps.iter().map(|s| s.step).collect::<Vec<_>>(), [1, 2]);
        assert_eq!(m.epochs.iter().map(|e| e.epoch).collect::<Vec<_>>(), [1]);

        append_line(&path, &record_ev(RunEvent::Status(StatusEvent::new(RunStatus::Running, None))));
        append_line(&path, &record_ev(RunEvent::Step(make_step(2, 4, 1.2))));
        append_line(&path, &record_ev(RunEvent::Epoch(make_epoch(2))));
        let after = read_metrics(&path);
        assert_eq!(after.steps.iter().map(|s| s.step).collect::<Vec<_>>(), [1, 2, 4]);
        assert_eq!(after.steps[2].loss.total, 1.2);
        assert_eq!(after.epochs.iter().map(|e| e.epoch).collect::<Vec<_>>(), [1, 2]);
    }

    #[test]
    fn cloud_resume_truncates_metrics_and_rolls_back_best_and_step_to_checkpoint() {
        let (_dir, runs) = test_runs("history-cloud-resume");
        let fail_run = |e: &RunEntry, done: u32, step: u64, spe: u64, best: (u32, f32)| {
            let mut st = e.state.lock().unwrap();
            (st.file.epochs_done, st.file.run.epoch, st.file.run.step, st.file.run.steps_per_epoch) =
                (done, done, step, spe);
            st.file.run.best = Some(BestEpoch { epoch: best.0, map50_95: best.1 });
            st.file.run.started = Some(now());
            e.finish(&mut st, RunStatus::Failed, Some("instance lost".into()));
        };
        let steps_of = |id: &str| {
            runs.metrics(id, &MetricsQuery::default())
                .unwrap()
                .steps
                .into_iter()
                .map(|s| s.step)
                .collect::<Vec<_>>()
        };
        let epochs_of = |id: &str| {
            runs.metrics(id, &MetricsQuery::default())
                .unwrap()
                .epochs
                .into_iter()
                .map(|e| e.epoch)
                .collect::<Vec<_>>()
        };

        let e = sample_run(&runs, "cloud");
        let cfg = e.run().config.clone();
        let lines = [
            record_ev(RunEvent::Step(make_step(1, 1, 3.0))),
            record_ev(RunEvent::Epoch(make_epoch_map(1, 0.40))),
            record_ev(RunEvent::Step(make_step(2, 2, 2.0))),
            record_ev(RunEvent::Epoch(make_epoch_map(2, 0.85))),
            record_ev(RunEvent::Step(make_step(3, 3, 1.5))),
        ];
        std::fs::write(e.metrics_path(), lines.join("\n") + "\n").unwrap();
        fail_run(&e, 2, 3, 0, (2, 0.85));
        let (resumed, _) = runs.restart(&e, cfg.clone(), None, None).unwrap();
        assert_eq!((resumed.epoch, resumed.step, resumed.best), (0, 0, None));
        assert!(steps_of(e.id()).is_empty() && epochs_of(e.id()).is_empty());

        let e2 = sample_run(&runs, "cloud2");
        let lines2 = [
            record_ev(RunEvent::Step(make_step(1, 1, 3.0))),
            record_ev(RunEvent::Step(make_step(1, 2, 2.6))),
            record_ev(RunEvent::Epoch(make_epoch_map(1, 0.40))),
            record_ev(RunEvent::Step(make_step(2, 3, 2.0))),
            record_ev(RunEvent::Step(make_step(2, 4, 1.8))),
            record_ev(RunEvent::Epoch(make_epoch_map(2, 0.85))),
            record_ev(RunEvent::Step(make_step(3, 5, 1.6))),
            record_ev(RunEvent::Step(make_step(3, 6, 1.5))),
            record_ev(RunEvent::Epoch(make_epoch_map(3, 0.60))),
            record_ev(RunEvent::Step(make_step(4, 7, 1.4))),
        ];
        std::fs::write(e2.metrics_path(), lines2.join("\n") + "\n").unwrap();
        write_valid_checkpoint(&e2.dir.join("weights/last.folo"), 1, 0, 0.40);
        fail_run(&e2, 3, 7, 0, (2, 0.85));
        let (resumed2, _) = runs.restart(&e2, cfg.clone(), None, None).unwrap();
        assert_eq!(
            (resumed2.epoch, resumed2.step, resumed2.best),
            (1, 2, Some(BestEpoch { epoch: 1, map50_95: 0.40 }))
        );
        assert_eq!((steps_of(e2.id()), epochs_of(e2.id())), (vec![1, 2], vec![1]));
        e2.on_event(&RunEvent::Epoch(make_epoch_map(2, 0.55)));
        assert_eq!(e2.run().best, Some(BestEpoch { epoch: 2, map50_95: 0.55 }));

        let e3 = sample_run(&runs, "cloud3");
        let lines3 = [
            record_ev(RunEvent::Step(make_step(1, 1, 3.0))),
            record_ev(RunEvent::Step(make_step(1, 10, 2.2))),
            record_ev(RunEvent::Epoch(make_epoch_map(1, 0.40))),
        ];
        std::fs::write(e3.metrics_path(), lines3.join("\n") + "\n").unwrap();
        write_valid_checkpoint(&e3.dir.join("weights/last.folo"), 2, 1, 0.80);
        fail_run(&e3, 1, 10, 10, (1, 0.40));
        let (resumed3, _) = runs.restart(&e3, cfg, None, None).unwrap();
        assert_eq!(
            (resumed3.epoch, resumed3.step, resumed3.best),
            (2, 20, Some(BestEpoch { epoch: 2, map50_95: 0.80 }))
        );
        assert_eq!(e3.state.lock().unwrap().file.epochs_done, 2);
        runs.shutdown(None);
    }

    #[test]
    fn reconcile_and_cloud_recovery_heal_torn_trailing_lines_before_appends() {
        let (dir, runs) = test_runs("history-torn-reconcile");
        let e = sample_run(&runs, "torn");
        let torn = format!(
            "{}\n{}\n{{\"event\":\"step\",\"epoch\":2,\"step\":2",
            record_ev(RunEvent::Step(make_step(1, 1, 3.0))),
            record_ev(RunEvent::Epoch(make_epoch(1))),
        );
        std::fs::write(e.metrics_path(), torn).unwrap();
        std::fs::write(
            e.dir.join("log.jsonl"),
            "{\"t\":\"2026-01-01T00:00:00Z\",\"level\":\"info\",\"message\":\"before-crash\"}\n{\"t\":\"torn",
        )
        .unwrap();
        {
            let mut st = e.state.lock().unwrap();
            (st.file.run.status, st.file.run.started) = (RunStatus::Running, Some(now()));
            e.persist(&st);
        }
        runs.shutdown(None);

        let reopened = Runs::open(dir.to_path_buf(), Arc::new(Throughput::in_memory(Default::default())));
        let e2: Arc<RunEntry> = reopened.get(e.id()).unwrap();
        assert_eq!(e2.run().epoch, 1);
        append_line(&e2.metrics_path(), &record_ev(RunEvent::Step(make_step(2, 2, 1.9))));
        let m = reopened.metrics(e2.id(), &MetricsQuery::default()).unwrap();
        assert_eq!(m.steps.iter().map(|s| s.step).collect::<Vec<_>>(), [1, 2]);
        assert_eq!(m.steps[1].loss.total, 1.9);
        let logs = reopened.logs(e2.id(), &LogsQuery::last(10)).unwrap();
        let msgs: Vec<&str> = logs.lines.iter().map(|l| l.message.as_str()).collect();
        assert!(
            msgs.len() == 2 && msgs[0] == "before-crash" && msgs[1].contains("server stopped"),
            "{msgs:?}"
        );

        let (cloud_metrics, cloud_log) = (dir.join("cloud_metrics.jsonl"), dir.join("cloud_log.jsonl"));
        std::fs::write(
            &cloud_metrics,
            format!("{}\n{{\"event\":\"step\"", record_ev(RunEvent::Step(make_step(1, 1, 3.0)))),
        )
        .unwrap();
        std::fs::write(
            &cloud_log,
            "{\"t\":\"2026-01-01T00:00:00Z\",\"level\":\"info\",\"message\":\"ok\"}\n{\"t\":\"torn",
        )
        .unwrap();
        crate::runs::ensure_trailing_newline(&cloud_metrics);
        crate::runs::ensure_trailing_newline(&cloud_log);
        append_line(&cloud_metrics, &record_ev(RunEvent::Step(make_step(1, 2, 2.2))));
        append_line(&cloud_log, r#"{"t":"2026-01-01T00:00:01Z","level":"info","message":"recovered"}"#);
        assert_eq!(read_metrics(&cloud_metrics).steps.iter().map(|s| s.step).collect::<Vec<_>>(), [1, 2]);
        assert_eq!(
            read_logs(&cloud_log, &LogsQuery::last(10))
                .lines
                .iter()
                .map(|l| l.message.as_str())
                .collect::<Vec<_>>(),
            ["ok", "recovered"]
        );
        reopened.shutdown(None);
    }
}
