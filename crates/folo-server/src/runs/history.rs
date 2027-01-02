//! A run's history: event subscriptions, cached metrics, log pages, and crash reconciliation.

use std::borrow::Cow;
use std::fs::File;
use std::path::Path;

use folo_api::{Epoch, RunEvent, RunLogs, RunMetrics, Step};
use serde::Deserialize;

use crate::error::Result;
use crate::store::{
    LogsQuery, MetricsQuery, RunSseStream, RunSseSubscription, SseFrame, Subscription, weak_status_resync,
};
use crate::util::{delegate_methods, lock_m, parse_rfc3339, rfc3339, unix_now};

use super::entry::{model_metrics, status_event};
use super::follow::{Follow, trim_line};
use super::{RunFile, Runs, best_from_ckpt, logs, merge_best};

#[derive(Default)]
pub(super) struct MetricsCache {
    follow: Follow,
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
        let every = q.every.max(1);
        let (mut steps, mut latest) = (Vec::new(), None);
        if every == 1 && !legacy_hide {
            steps.extend_from_slice(&self.steps[start..]);
        } else {
            for s in self.steps[start..].iter().filter(|s| !legacy_hide || s.epoch <= completed) {
                latest = Some(s);
                if s.step.is_multiple_of(every) {
                    steps.push(*s);
                }
            }
        }
        for s in tail {
            if s.step <= last {
                continue;
            }
            if q.after_step.is_some() && s.step != last + 1 {
                break;
            }
            last = s.step;
            if q.after_step.is_none_or(|a| s.step > a) {
                latest = Some(s);
                if s.step.is_multiple_of(every) {
                    steps.push(*s);
                }
            }
        }
        // The newest step is always part of the answer.
        steps.extend(latest.filter(|s| !s.step.is_multiple_of(every)));
        let ep_start = q.after_epoch.map_or(0, |after| self.epochs.partition_point(|e| e.epoch <= after));
        RunMetrics { steps, epochs: self.epochs[ep_start..].to_vec() }
    }
}

impl MetricsCache {
    fn read_select(
        &mut self,
        path: &Path,
        epochs_done: u32,
        waiting_resume: bool,
        tail: &[Step],
        q: &MetricsQuery,
    ) -> RunMetrics {
        let Ok((mut file, meta)) = File::open(path).and_then(|f| f.metadata().map(|m| (f, m))) else {
            (self.follow, self.parsed) = Default::default();
            return self.parsed.select_with_tail(epochs_done, waiting_resume, tail, q);
        };
        if !self.follow.holds(&mut file, &meta) {
            (self.follow, self.parsed) = Default::default();
            #[cfg(test)]
            {
                self.full_parses += 1;
            }
        }
        let unfinished = self.follow.read_new(&mut file, &meta, |_, line| self.parsed.apply_line(line));
        // Most unfinished lines are half written and say nothing yet: only a complete one is worth the copy.
        match unfinished.as_deref().map(trim_line) {
            Some(line) if serde_json::from_slice::<EventTag<'_>>(line).is_ok() => {
                let mut snapshot = self.parsed.clone();
                snapshot.apply_line(line);
                snapshot.select_with_tail(epochs_done, waiting_resume, tail, q)
            }
            _ => self.parsed.select_with_tail(epochs_done, waiting_resume, tail, q),
        }
    }
}

impl Runs {
    /// Subscribes to typed live events for run `id`.
    pub fn subscribe(&self, id: &str) -> Result<Subscription> {
        let e = self.get(id)?;
        let st = e.lock_live()?;
        Ok(Subscription { initial: status_event(&st.file.run), events: e.tx.subscribe() })
    }

    /// Reads the log lines selected by `q` for run `id`.
    pub fn logs(&self, id: &str, q: &LogsQuery) -> Result<RunLogs> {
        let e = self.get(id)?;
        drop(e.lock_live()?);
        let logs = logs::read_logs(&e.log_index, &e.dir.join("log.jsonl"), q);
        if logs.total == 0 {
            drop(e.lock_live()?);
        }
        Ok(logs)
    }

    /// Subscribes to pre-serialized SSE frames with weak resync recovery for run `id`.
    pub fn subscribe_sse(&self, id: &str) -> Result<RunSseSubscription> {
        let e = self.get(id)?;
        let (initial, frames) = {
            let st = e.lock_live()?;
            (status_event(&st.file.run), e.sse_tx.subscribe())
        };
        let resync = weak_status_resync(&e, |entry| {
            let st = lock_m(&entry.state);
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
    file.run.best = merge_best(file.run.best, &m.epochs, ckpt.and_then(|(_, b)| best_from_ckpt(b, None)));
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

delegate_methods! {
    pub(super) fn read_metrics(path: &Path) -> RunMetrics => MetricsCache::default().read_select(path, 0, false, &[], &MetricsQuery::default());
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::runs::tests::{
        epoch_ev, make_epoch_map, make_step, sample_run, status_ev, step_ev, test_runs,
        write_valid_checkpoint,
    };
    use crate::runs::{RunEntry, Runs, append_line, mark_resume, now};
    use crate::throughput::Throughput;
    use folo_api::{BestEpoch, RunStatus};
    use folo_test_support::TestDir;
    use std::sync::Arc;

    #[test]
    fn resume_boundary_never_leaks_discarded_steps_when_first_resumed_step_is_skipped() {
        let dir = TestDir::new("history-resume-boundary");
        let path = dir.join("metrics.jsonl");
        let lines = [
            status_ev(RunStatus::Running),
            step_ev(1, 1, 3.0),
            step_ev(1, 2, 2.5),
            epoch_ev(1),
            step_ev(2, 3, 9.0),
            step_ev(2, 4, 8.0),
        ];
        std::fs::write(&path, lines.join("\n") + "\n").unwrap();
        mark_resume(&path, 1);

        let m = read_metrics(&path);
        assert_eq!(m.steps.iter().map(|s| s.step).collect::<Vec<_>>(), [1, 2]);
        assert_eq!(m.epochs.iter().map(|e| e.epoch).collect::<Vec<_>>(), [1]);

        for l in [status_ev(RunStatus::Running), step_ev(2, 4, 1.2), epoch_ev(2)] {
            append_line(&path, &l);
        }
        let after = read_metrics(&path);
        assert_eq!(after.steps.iter().map(|s| s.step).collect::<Vec<_>>(), [1, 2, 4]);
        assert_eq!(after.steps[2].loss.total, 1.2);
        assert_eq!(after.epochs.iter().map(|e| e.epoch).collect::<Vec<_>>(), [1, 2]);
    }

    #[test]
    fn thinned_steps_are_every_nth_of_all_steps_and_the_newest() {
        let steps =
            |r: std::ops::Range<u64>| r.map(|s| make_step(s as u32 / 10 + 1, s, 1.0)).collect::<Vec<_>>();
        let parsed = ParsedMetrics { steps: steps(1..48), ..Default::default() };
        // `waiting` hides the steps after the last completed epoch, and `tail` continues, overlaps or leaves a gap.
        for (waiting, tail) in
            [(false, 48..48), (false, 40..53), (false, 50..53), (true, 48..48), (true, 28..53)]
        {
            for after_step in [None, Some(0), Some(29), Some(47), Some(50), Some(99)] {
                let select = |every| {
                    let q = MetricsQuery { every, after_step, after_epoch: None };
                    parsed.select_with_tail(3, waiting, &steps(tail.clone()), &q).steps
                };
                for every in [2, 7, 100] {
                    let mut want = select(1);
                    let newest = want.last().map(|s| s.step);
                    want.retain(|s| s.step % every == 0 || Some(s.step) == newest);
                    assert_eq!(select(every), want, "{waiting} {tail:?} {after_step:?} {every}");
                }
            }
        }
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
        let ids = |id: &str| {
            let m = runs.metrics(id, &MetricsQuery::default()).unwrap();
            (
                m.steps.into_iter().map(|s| s.step).collect::<Vec<_>>(),
                m.epochs.into_iter().map(|e| e.epoch).collect::<Vec<_>>(),
            )
        };
        let ep_ev = |ep, map| crate::runs::tests::record_ev(RunEvent::Epoch(make_epoch_map(ep, map)));

        let e = sample_run(&runs, "cloud");
        let cfg = e.run().config.clone();
        std::fs::write(
            e.metrics_path(),
            [step_ev(1, 1, 3.0), ep_ev(1, 0.40), step_ev(2, 2, 2.0), ep_ev(2, 0.85), step_ev(3, 3, 1.5)]
                .join("\n")
                + "\n",
        )
        .unwrap();
        fail_run(&e, 2, 3, 0, (2, 0.85));
        let (r1, _) = runs.restart(&e, cfg.clone(), None, None).unwrap();
        assert_eq!((r1.epoch, r1.step, r1.best), (0, 0, None));
        assert_eq!(ids(e.id()), (vec![], vec![]));

        let e2 = sample_run(&runs, "cloud2");
        let lines2 = [
            step_ev(1, 1, 3.0),
            step_ev(1, 2, 2.6),
            ep_ev(1, 0.40),
            step_ev(2, 3, 2.0),
            step_ev(2, 4, 1.8),
            ep_ev(2, 0.85),
            step_ev(3, 5, 1.6),
            step_ev(3, 6, 1.5),
            ep_ev(3, 0.60),
            step_ev(4, 7, 1.4),
        ];
        std::fs::write(e2.metrics_path(), lines2.join("\n") + "\n").unwrap();
        write_valid_checkpoint(&e2.dir.join("weights/last.folo"), 1, 0, 0.40);
        fail_run(&e2, 3, 7, 0, (2, 0.85));
        let (r2, _) = runs.restart(&e2, cfg.clone(), None, None).unwrap();
        assert_eq!((r2.epoch, r2.step, r2.best), (1, 2, Some(BestEpoch { epoch: 1, map50_95: 0.40 })));
        assert_eq!(ids(e2.id()), (vec![1, 2], vec![1]));
        e2.on_event(&RunEvent::Epoch(make_epoch_map(2, 0.55)));
        assert_eq!(e2.run().best, Some(BestEpoch { epoch: 2, map50_95: 0.55 }));

        let e3 = sample_run(&runs, "cloud3");
        std::fs::write(
            e3.metrics_path(),
            [step_ev(1, 1, 3.0), step_ev(1, 10, 2.2), ep_ev(1, 0.40)].join("\n") + "\n",
        )
        .unwrap();
        write_valid_checkpoint(&e3.dir.join("weights/last.folo"), 2, 1, 0.80);
        fail_run(&e3, 1, 10, 10, (1, 0.40));
        let (r3, _) = runs.restart(&e3, cfg, None, None).unwrap();
        assert_eq!((r3.epoch, r3.step, r3.best), (2, 20, Some(BestEpoch { epoch: 2, map50_95: 0.80 })));
        assert_eq!(e3.state.lock().unwrap().file.epochs_done, 2);
        runs.shutdown(None);
    }

    #[test]
    fn reconcile_and_cloud_recovery_heal_torn_trailing_lines_before_appends() {
        let (dir, runs) = test_runs("history-torn-reconcile");
        let e = sample_run(&runs, "torn");
        let torn =
            format!("{}\n{}\n{{\"event\":\"step\",\"epoch\":2,\"step\":2", step_ev(1, 1, 3.0), epoch_ev(1));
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
        append_line(&e2.metrics_path(), &step_ev(2, 2, 1.9));
        let m = reopened.metrics(e2.id(), &MetricsQuery::default()).unwrap();
        assert_eq!(
            (m.steps.iter().map(|s| s.step).collect::<Vec<_>>(), m.steps[1].loss.total),
            (vec![1, 2], 1.9)
        );
        let logs = reopened.logs(e2.id(), &LogsQuery::last(10)).unwrap();
        let msgs: Vec<&str> = logs.lines.iter().map(|l| l.message.as_str()).collect();
        assert!(
            msgs.len() == 2 && msgs[0] == "before-crash" && msgs[1].contains("server stopped"),
            "{msgs:?}"
        );

        let (cloud_metrics, cloud_log) = (dir.join("cloud_metrics.jsonl"), dir.join("cloud_log.jsonl"));
        std::fs::write(&cloud_metrics, format!("{}\n{{\"event\":\"step\"", step_ev(1, 1, 3.0))).unwrap();
        std::fs::write(
            &cloud_log,
            "{\"t\":\"2026-01-01T00:00:00Z\",\"level\":\"info\",\"message\":\"ok\"}\n{\"t\":\"torn",
        )
        .unwrap();
        crate::runs::ensure_trailing_newline(&cloud_metrics);
        crate::runs::ensure_trailing_newline(&cloud_log);
        append_line(&cloud_metrics, &step_ev(1, 2, 2.2));
        append_line(&cloud_log, r#"{"t":"2026-01-01T00:00:01Z","level":"info","message":"recovered"}"#);
        assert_eq!(read_metrics(&cloud_metrics).steps.iter().map(|s| s.step).collect::<Vec<_>>(), [1, 2]);
        assert_eq!(
            logs::read_logs(&Default::default(), &cloud_log, &LogsQuery::last(10))
                .lines
                .iter()
                .map(|l| l.message.as_str())
                .collect::<Vec<_>>(),
            ["ok", "recovered"]
        );
        reopened.shutdown(None);
    }
}
