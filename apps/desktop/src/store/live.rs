//! Live run data: metric histories, derived chart series, and SSE event application.

use std::cell::RefCell;
use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use crate::api::*;

use super::{Load, Store};

pub type Pts = Arc<Vec<(f32, f32)>>;

/// Maximum log lines retained in memory per run before older head lines are dropped.
pub const LOG_BUFFER_CAP: usize = 2000;

/// Loaded log lines plus omitted earlier count (`dropped`) and snapshot overlap state.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct LogHistory {
    pub lines: Vec<LogLine>,
    pub dropped: u64,
    snapshot_cutoff: Option<String>,
    snapshot_overlap: HashMap<(String, String), usize>,
}

impl LogHistory {
    fn consume_overlap(&mut self, l: &LogLine) -> bool {
        let key = (l.t.clone(), l.message.clone());
        let Some(count) = self.snapshot_overlap.get_mut(&key) else { return false };
        *count -= 1;
        if *count == 0 {
            self.snapshot_overlap.remove(&key);
            if self.snapshot_overlap.is_empty() {
                self.snapshot_cutoff = None;
            }
        }
        true
    }

    fn trim_to_cap(&mut self) {
        if let Some(cut) = self.lines.len().checked_sub(LOG_BUFFER_CAP).filter(|&n| n > 0) {
            self.lines.drain(..cut);
            self.dropped = self.dropped.saturating_add(cut as u64);
        }
    }

    fn push_live(&mut self, l: LogLine) -> bool {
        if let Some(cutoff) = &self.snapshot_cutoff {
            if l.t.as_str() > cutoff.as_str() {
                self.snapshot_cutoff = None;
                self.snapshot_overlap.clear();
            } else if self.consume_overlap(&l) {
                return false;
            }
        }
        self.lines.push(l);
        self.trim_to_cap();
        true
    }
}

/// Chart-ready series derived from a run's metric history (x = fractional epochs / epoch index).
#[derive(Clone, Default)]
pub struct Derived {
    pub loss: [Pts; 4],
    pub lr: Pts,
    pub ips: Pts,
    pub map50: Pts,
    pub map50_95: Pts,
    pub precision: Pts,
    pub recall: Pts,
    pub lr_max: f32,
    pub ips_max: f32,
    pub loss_max: [f32; 4],
    pub loss_min: [f32; 4],
}

/// Full metric history of a run, extended live by SSE events.
pub struct RunData {
    pub metrics: RunMetrics,
    pub spe: u64,
    derived: RefCell<Option<Derived>>,
}

impl RunData {
    pub fn new(metrics: RunMetrics, spe: u64) -> Self {
        Self { metrics, spe: spe.max(1), derived: RefCell::new(None) }
    }

    pub fn set_spe(&mut self, spe: u64) {
        if spe > 0 && spe != self.spe {
            self.spe = spe;
            self.derived.replace(None);
        }
    }

    pub fn push_step(&mut self, s: Step) {
        if self.metrics.steps.last().is_none_or(|l| s.step > l.step) {
            self.metrics.steps.push(s);
            self.derived.replace(None);
        }
    }

    /// Discard steps past the last finished epoch (stale interrupted tail after resume).
    pub fn cut_to_last_epoch(&mut self) {
        let last = self.metrics.epochs.last().map_or(0, |e| e.epoch);
        self.metrics.steps.retain(|s| s.epoch <= last);
        self.derived.replace(None);
    }

    pub fn push_epoch(&mut self, e: Epoch) {
        if self.metrics.epochs.last().is_none_or(|l| e.epoch > l.epoch) {
            self.metrics.epochs.push(e);
            self.derived.replace(None);
        }
    }

    pub fn derived(&self) -> Derived {
        if let Some(d) = self.derived.borrow().as_ref() {
            return d.clone();
        }
        let spe = self.spe as f32;
        let (steps, eps) = (&self.metrics.steps, &self.metrics.epochs);
        let pts = |f: fn(&Step) -> f32| Arc::new(steps.iter().map(|s| (s.step as f32 / spe, f(s))).collect());
        let epts = |f: fn(&Epoch) -> f32| Arc::new(eps.iter().map(|e| (e.epoch as f32, f(e))).collect());
        let fmax = |f: fn(&Step) -> f32| steps.iter().map(f).filter(|v| v.is_finite()).fold(0f32, f32::max);
        let fmin = |f: fn(&Step) -> f32| {
            steps.iter().map(f).filter(|v| v.is_finite() && *v > 0.).fold(f32::INFINITY, f32::min)
        };
        let loss_fns: [fn(&Step) -> f32; 4] =
            [|s| s.loss.box_, |s| s.loss.cls, |s| s.loss.dfl, |s| s.loss.total];
        let d = Derived {
            loss: loss_fns.map(pts),
            lr: pts(|s| s.lr),
            ips: Arc::new(
                steps
                    .iter()
                    .filter(|s| s.imgs_per_s.is_finite())
                    .map(|s| (s.step as f32 / spe, s.imgs_per_s))
                    .collect(),
            ),
            map50: epts(|e| e.val.map50),
            map50_95: epts(|e| e.val.map50_95),
            precision: epts(|e| e.val.precision),
            recall: epts(|e| e.val.recall),
            lr_max: fmax(|s| s.lr),
            ips_max: fmax(|s| s.imgs_per_s),
            loss_max: loss_fns.map(fmax),
            loss_min: loss_fns.map(fmin),
        };
        self.derived.replace(Some(d.clone()));
        d
    }

    pub fn last_step(&self) -> Option<&Step> {
        self.metrics.steps.last()
    }

    pub fn last_epoch(&self) -> Option<&Epoch> {
        self.metrics.epochs.last()
    }

    /// Recent finite throughput samples (imgs/s), newest last.
    pub fn recent_ips(&self, n: usize) -> Vec<f32> {
        let s = &self.metrics.steps;
        s[s.len().saturating_sub(n)..].iter().map(|s| s.imgs_per_s).filter(|v| v.is_finite()).collect()
    }
}

impl Store {
    fn is_history_loading(&self, run_id: &str) -> bool {
        matches!(self.run_data.get(run_id), Some(Load::Loading))
            || matches!(self.logs.get(run_id), Some(Load::Loading))
    }

    /// Install a run's metric history, merging live events buffered while loading.
    pub fn install_run_data(&mut self, run_id: &str, data: ApiResult<RunData>) {
        let mut load: Load<RunData> = data.into();
        if let Load::Ready(d) = &mut load {
            if self.resumed.contains(run_id) {
                d.cut_to_last_epoch();
            }
            let known = self.lengths.get(run_id).map_or(0, |l| l.0);
            d.set_spe(if known > 0 { known } else { self.run(run_id).map_or(0, |r| r.steps_per_epoch) });
            for ev in self.pending.get(run_id).into_iter().flatten() {
                match ev {
                    RunEvent::Step(s) => d.push_step(*s),
                    RunEvent::Epoch(e) => d.push_epoch(e.clone()),
                    _ => {}
                }
            }
        }
        self.run_data.insert(run_id.to_string(), load);
        self.prune_pending(run_id);
    }

    /// Install a run's log history, reconciling overlapping buffered SSE lines.
    pub fn install_logs(&mut self, run_id: &str, logs: ApiResult<RunLogs>) {
        let mut load: Load<LogHistory> = logs
            .map(|l| {
                let dropped = l.total.saturating_sub(l.lines.len() as u64);
                let snapshot_cutoff = l.lines.iter().map(|x| x.t.as_str()).max().map(str::to_string);
                let mut snapshot_overlap = HashMap::new();
                for x in &l.lines {
                    *snapshot_overlap.entry((x.t.clone(), x.message.clone())).or_insert(0) += 1;
                }
                LogHistory { lines: l.lines, dropped, snapshot_cutoff, snapshot_overlap }
            })
            .into();
        if let Load::Ready(hist) = &mut load {
            for ev in self.pending.get(run_id).into_iter().flatten() {
                if let RunEvent::Log(l) = ev
                    && !hist.consume_overlap(l)
                {
                    hist.lines.push(l.clone());
                }
            }
            hist.lines.sort_by(|a, b| a.t.cmp(&b.t));
            hist.trim_to_cap();
            if hist.snapshot_overlap.is_empty() {
                hist.snapshot_cutoff = None;
            }
        }
        self.logs.insert(run_id.to_string(), load);
        self.log_rev += 1;
        self.prune_pending(run_id);
    }

    /// Drop cached run history/samples/logs and mark as resumed so stale tails are trimmed.
    pub fn reset_for_resume(&mut self, run_id: &str) {
        self.run_data.remove(run_id);
        self.logs.remove(run_id);
        self.samples.remove(run_id);
        self.samples_stale.remove(run_id);
        self.samples_refreshing.remove(run_id);
        self.samples_refresh_error.remove(run_id);
        self.pending.remove(run_id);
        self.resumed.insert(run_id.to_string());
    }

    /// Clear buffered events, resumed markers, and live length overrides (when switching backends).
    pub fn clear_pending(&mut self) {
        self.pending.clear();
        self.resumed.clear();
        self.lengths.clear();
    }

    /// Re-apply streamed lengths and prune finished resumed markers after a run list refresh.
    pub fn sync_run_list(&mut self) {
        self.sync_resumed();
        let Some(runs) = self.runs.ready_mut() else { return };
        for run in runs {
            let length = self.lengths.get(&run.id).copied().unwrap_or_default();
            Self::apply_length(run, length);
            if let Some(Load::Ready(data)) = self.run_data.get_mut(&run.id) {
                data.set_spe(run.steps_per_epoch);
            }
        }
    }

    /// Retain `resumed` markers only for runs the authoritative run list still reports active.
    pub fn sync_resumed(&mut self) {
        if self.resumed.is_empty() {
            return;
        }
        let Some(runs) = self.runs.ready() else { return };
        let active: HashSet<&str> =
            runs.iter().filter(|r| r.status.is_active()).map(|r| r.id.as_str()).collect();
        self.resumed.retain(|id| active.contains(id.as_str()));
    }

    fn prune_pending(&mut self, run_id: &str) {
        if !self.is_history_loading(run_id) {
            self.pending.remove(run_id);
        }
    }

    fn invalidate_samples(&mut self, run_id: &str, finished: bool) {
        if !finished {
            self.samples_refresh_error.remove(run_id);
        }
        match self.samples.get_mut(run_id) {
            Some(s @ Load::Failed(_)) => {
                *s = Load::Idle;
                self.samples_stale.remove(run_id);
                self.samples_refresh_error.remove(run_id);
            }
            Some(Load::Loading) => {
                self.samples_stale.insert(run_id.to_string());
            }
            Some(Load::Ready(_))
                if !finished
                    || self.samples_refresh_error.remove(run_id).is_some()
                    || self.samples_refreshing.contains(run_id) =>
            {
                self.samples_stale.insert(run_id.to_string());
            }
            _ => {}
        }
    }

    /// Apply one live SSE event to the run list, metric history, logs, and sample freshness state.
    pub fn apply(&mut self, run_id: &str, ev: RunEvent) {
        if self.is_history_loading(run_id)
            && matches!(ev, RunEvent::Step(_) | RunEvent::Epoch(_) | RunEvent::Log(_))
        {
            let buf = self.pending.entry(run_id.to_string()).or_default();
            if buf.len() < 20_000 {
                buf.push(ev.clone());
            }
        }
        let (spe, epochs) = match &ev {
            RunEvent::Step(s) => (s.steps_per_epoch, s.epochs),
            RunEvent::Status(s) => (s.steps_per_epoch, s.epochs),
            _ => (0, 0),
        };
        self.set_length(run_id, spe, epochs);
        match ev {
            RunEvent::Step(s) => {
                if let Some(r) = self.run_mut(run_id) {
                    (r.step, r.epoch, r.eta_s) = (s.step, s.epoch.min(r.epochs), Some(s.eta_s));
                }
                if let Some(Load::Ready(d)) = self.run_data.get_mut(run_id) {
                    d.push_step(s);
                }
            }
            RunEvent::Epoch(e) => {
                if let Some(r) = self.run_mut(run_id) {
                    r.epoch = r.epoch.max(e.epoch);
                    if r.best.as_ref().is_none_or(|b| e.val.map50_95 > b.map50_95) {
                        r.best = Some(BestEpoch { epoch: e.epoch, map50_95: e.val.map50_95 });
                    }
                }
                if let Some(Load::Ready(d)) = self.run_data.get_mut(run_id) {
                    d.push_epoch(e);
                }
                self.invalidate_samples(run_id, false);
            }
            RunEvent::Queue(q) => {
                if let Some(r) = self.run_mut(run_id) {
                    r.queue_position = Some(q.position);
                }
            }
            RunEvent::Cloud(c) => {
                if let Some(r) = self.run_mut(run_id) {
                    r.cloud = Some(*c);
                }
            }
            RunEvent::Log(l) => {
                if let Some(Load::Ready(hist)) = self.logs.get_mut(run_id)
                    && hist.push_live(l)
                {
                    self.log_rev += 1;
                }
            }
            RunEvent::Status(st) => {
                if let Some(r) = self.run_mut(run_id) {
                    r.status = st.status;
                    if st.status != RunStatus::Queued {
                        r.queue_position = None;
                    }
                    if st.error.is_some() {
                        r.error = st.error;
                    }
                    if st.error_code.is_some() {
                        r.error_code = st.error_code;
                    }
                    if st.status.is_active() {
                        (r.error, r.error_code) = (None, None);
                    } else {
                        r.eta_s = None;
                    }
                }
                if !st.status.is_active() {
                    self.resumed.remove(run_id);
                    self.invalidate_samples(run_id, true);
                }
            }
        }
    }

    fn set_length(&mut self, run_id: &str, spe: u64, epochs: u32) {
        if spe > 0 || epochs > 0 {
            let l = self.lengths.entry(run_id.to_string()).or_default();
            if spe > 0 {
                l.0 = spe;
            }
            if epochs > 0 {
                l.1 = epochs;
            }
        }
        let length = self.lengths.get(run_id).copied().unwrap_or_default();
        let mut run_spe = 0;
        if let Some(r) = self.run_mut(run_id) {
            Self::apply_length(r, length);
            run_spe = r.steps_per_epoch;
        }
        if let Some(Load::Ready(d)) = self.run_data.get_mut(run_id) {
            d.set_spe(run_spe);
        }
    }

    fn apply_length(run: &mut Run, (spe, epochs): (u64, u32)) {
        if spe > 0 {
            run.steps_per_epoch = spe;
        }
        if epochs > 0 {
            run.epochs = epochs;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::api::mock::MockBackend;

    fn mock_store(step: u32) -> (Arc<MockBackend>, Store) {
        let api = Arc::new(MockBackend::new(step, true));
        (api.clone(), Store::new(api))
    }

    fn mk_step(step: u64, epoch: u32, spe: u64, epochs: u32) -> Step {
        Step {
            epoch,
            step,
            lr: 0.01,
            loss: Loss { box_: 1., cls: 1., dfl: 1., total: 3. },
            imgs_per_s: 1.,
            eta_s: 1.,
            steps_per_epoch: spe,
            epochs,
        }
    }

    fn mk_epoch(epoch: u32) -> Epoch {
        Epoch {
            epoch,
            train_loss: Loss { box_: 1., cls: 1., dfl: 1., total: 3. },
            val: ValMetrics {
                map50: 0.5,
                map50_95: 0.3,
                precision: 0.5,
                recall: 0.5,
                per_class: vec![],
                best_f1_conf: None,
            },
            duration_s: 1.,
        }
    }

    fn mk_log(offset: i64, msg: impl Into<String>) -> LogLine {
        LogLine { t: crate::api::time::format(1_000 + offset), level: LogLevel::Info, message: msg.into() }
    }

    #[test]
    fn live_events_extend_history_cloud_and_derived_series() {
        let (api, mut store) = mock_store(4200);
        store.runs = api.runs().into();
        let id = "run_a19f";
        let m = api.metrics(id).unwrap();
        let expect_max = m.steps.iter().map(|s| s.loss.total).fold(0f32, f32::max);
        store.run_data.insert(id.into(), Load::Ready(RunData::new(m.clone(), 100)));
        assert_eq!(store.run_data[id].ready().unwrap().derived().loss_max[3], expect_max);
        let before = store.run_data[id].ready().unwrap().derived().loss[3].len();
        let mut next = *m.steps.last().unwrap();
        (next.step, next.loss.total) = (next.step + 1, expect_max + 10.0);
        store.apply(id, RunEvent::Step(next));
        assert_eq!(
            (
                store.run_data[id].ready().unwrap().derived().loss[3].len(),
                store.run_data[id].ready().unwrap().derived().loss_max[3],
                store.run(id).unwrap().step,
            ),
            (before + 1, expect_max + 10.0, 4201)
        );
        store.apply(id, RunEvent::Step(Step { step: 5, ..m.steps[10] }));
        assert_eq!(store.run_data[id].ready().unwrap().derived().loss[3].len(), before + 1);
        store.apply(id, RunEvent::Status(StatusEvent::new(RunStatus::Completed, None)));
        assert_eq!(store.run(id).unwrap().status, RunStatus::Completed);

        let mut cstore = Store::new(Arc::new(MockBackend::with_cloud_runs(4200, true)));
        cstore.runs = cstore.api.runs().into();
        let mut cloud = cstore.run("run_c1d0").and_then(|r| r.cloud.clone()).unwrap();
        assert_eq!(cloud.phase, CloudPhase::Syncing);
        (cloud.phase, cloud.progress, cloud.cost_usd) = (CloudPhase::Training, None, Some(0.31));
        cstore.apply("run_c1d0", RunEvent::Cloud(Box::new(cloud.clone())));
        assert_eq!(
            (cstore.run("run_c1d0").unwrap().cloud.as_ref(), cstore.run(id).unwrap().cloud.is_none()),
            (Some(&cloud), true)
        );

        let step = |n, loss, lr, ips| Step { loss, lr, imgs_per_s: ips, eta_s: 0.0, ..mk_step(n, 1, 10, 5) };
        let steps = vec![
            step(1, Loss { box_: 1.2, cls: 0.8, dfl: 0.5, total: 2.5 }, 0.01, 120.0),
            step(
                2,
                Loss { box_: f32::INFINITY, cls: f32::NAN, dfl: 0.4, total: f32::INFINITY },
                f32::NAN,
                f32::NAN,
            ),
            step(3, Loss { box_: 0.9, cls: 0.6, dfl: 0.3, total: 1.8 }, 0.008, 145.0),
        ];
        let d = RunData::new(RunMetrics { steps, epochs: vec![] }, 10).derived();
        assert_eq!((d.ips.len(), d.ips_max, d.lr_max, d.loss_max), (2, 145.0, 0.01, [1.2, 0.8, 0.5, 2.5]));
    }

    #[test]
    fn resume_cut_and_streamed_lengths_survive_stale_snapshots() {
        let step = |n: u64| mk_step(n, ((n - 1) / 10 + 1) as u32, 10, 3);
        let stale_m =
            || RunMetrics { steps: (1..=24).map(step).collect(), epochs: vec![mk_epoch(1), mk_epoch(2)] };
        let (_, mut store) = mock_store(4200);
        let id = "run_r";
        store.reset_for_resume(id);
        store.run_data.insert(id.into(), Load::Loading);
        store.apply(id, RunEvent::Step(step(23)));
        store.install_run_data(id, Ok(RunData::new(stale_m(), 10)));
        let d = store.run_data[id].ready().unwrap();
        assert_eq!((d.metrics.steps.last().map(|s| s.step), d.metrics.steps.len()), (Some(23), 21));
        assert!(!d.metrics.steps.iter().any(|s| s.step == 24));
        for (finish, want_len) in [(false, 20), (true, 24)] {
            if finish {
                store.apply(id, RunEvent::Status(StatusEvent::new(RunStatus::Completed, None)));
            }
            store.run_data.insert(id.into(), Load::Loading);
            store.install_run_data(id, Ok(RunData::new(stale_m(), 10)));
            assert_eq!(store.run_data[id].ready().unwrap().metrics.steps.len(), want_len);
        }

        let mut runs = store.api.runs().unwrap();
        let rid = runs[0].id.clone();
        store.reset_for_resume(&rid);
        (runs[0].status, runs[0].steps_per_epoch) = (RunStatus::Stopped, 0);
        store.runs = Load::Ready(runs);
        store.sync_resumed();
        assert!(!store.resumed.contains(&rid));

        let steps = (1..=10).map(|n| mk_step(n, 1, 0, 0)).collect();
        store.install_run_data(&rid, Ok(RunData::new(RunMetrics { steps, epochs: vec![] }, 0)));
        let last_x = |s: &Store| s.run_data[&rid].ready().unwrap().derived().lr.last().map(|p| p.0);
        assert_eq!((store.run_data[&rid].ready().unwrap().spe, last_x(&store)), (1, Some(10.)));
        store.apply(&rid, RunEvent::Status(StatusEvent::new(RunStatus::Running, None)));
        assert_eq!(store.run(&rid).unwrap().steps_per_epoch, 0);
        store.apply(&rid, RunEvent::Status(StatusEvent::new(RunStatus::Running, None).with_length(7, 25)));
        assert_eq!(
            (
                store.run(&rid).unwrap().steps_per_epoch,
                store.run(&rid).unwrap().epochs,
                store.run_data[&rid].ready().unwrap().spe,
                last_x(&store)
            ),
            (25, 7, 25, Some(10. / 25.))
        );
        store.install_run_data(&rid, Ok(RunData::new(RunMetrics { steps: vec![], epochs: vec![] }, 0)));
        assert_eq!(store.run_data[&rid].ready().unwrap().spe, 25);

        let (_, mut store) = mock_store(4200);
        let mut runs = store.api.runs().unwrap();
        runs[0].steps_per_epoch = 0;
        let (rid, stale_runs) = (runs[0].id.clone(), runs.clone());
        store.runs = Load::Ready(runs);
        store.run_data.insert(rid.clone(), Load::Loading);
        store.apply(&rid, RunEvent::Step(mk_step(5, 1, 25, 4)));
        store.apply(&rid, RunEvent::Status(StatusEvent::new(RunStatus::Completed, None).with_length(4, 25)));
        store.runs = Load::Ready(stale_runs);
        store.sync_run_list();
        assert_eq!(store.run(&rid).unwrap().steps_per_epoch, 25);
        let hist = RunMetrics { steps: (1..=4).map(|n| mk_step(n, 1, 0, 4)).collect(), epochs: vec![] };
        store.install_run_data(&rid, Ok(RunData::new(hist, 0)));
        let d = store.run_data[&rid].ready().unwrap();
        assert_eq!((d.spe, d.derived().loss[3].last().map(|p| p.0)), (25, Some(5. / 25.)));
    }

    #[test]
    fn reordered_snapshot_updates_each_history_with_its_own_length() {
        let (api, mut store) = mock_store(4200);
        let mut rows = api.runs().unwrap();
        rows.truncate(2);
        let [a, b] = [rows[0].id.clone(), rows[1].id.clone()];
        rows[0].steps_per_epoch = 15;
        rows[1].steps_per_epoch = 20;
        store.lengths.insert(b.clone(), (42, 7));
        for id in [&a, &b] {
            let metrics = RunMetrics { steps: vec![], epochs: vec![] };
            store.run_data.insert(id.clone(), Load::Ready(RunData::new(metrics, 1)));
        }
        rows.reverse();
        store.runs = Load::Ready(rows);
        store.sync_run_list();
        assert_eq!(store.run_data[&a].ready().unwrap().spe, 15);
        assert_eq!(store.run_data[&b].ready().unwrap().spe, 42);
        assert_eq!(store.run(&b).unwrap().epochs, 7);
    }

    #[test]
    fn buffered_events_merge_clear_and_dedupe_logs_with_cap() {
        let (api, mut store) = mock_store(4200);
        store.runs = api.runs().into();
        let (id, history) = ("run_a19f", api.metrics("run_a19f").unwrap());
        let late = Step { step: history.steps.last().unwrap().step + 1, ..*history.steps.last().unwrap() };
        let start_loading = |s: &mut Store| {
            s.run_data.insert(id.into(), Load::Loading);
            s.logs.insert(id.into(), Load::Loading);
        };
        let finish_loading = |s: &mut Store| {
            s.install_run_data(id, Ok(RunData::new(history.clone(), 100)));
            s.install_logs(id, Ok(RunLogs { lines: vec![], total: 0 }));
        };

        start_loading(&mut store);
        store.apply(id, RunEvent::Step(late));
        store.apply(id, RunEvent::Log(mk_log(0, "a")));
        store.clear_pending();
        start_loading(&mut store);
        finish_loading(&mut store);
        assert_eq!(
            (
                store.run_data[id].ready().unwrap().last_step().unwrap().step,
                store.logs[id].ready().unwrap().lines.len()
            ),
            (history.steps.last().unwrap().step, 0)
        );

        let line = mk_log(0, "late");
        start_loading(&mut store);
        store.apply(id, RunEvent::Step(late));
        store.apply(id, RunEvent::Log(line.clone()));
        finish_loading(&mut store);
        assert_eq!(
            (
                store.run_data[id].ready().unwrap().last_step().unwrap().step,
                &store.logs[id].ready().unwrap().lines
            ),
            (late.step, &vec![line])
        );
        store.run_data.insert(id.into(), Load::Loading);
        store.apply(id, RunEvent::Step(history.steps[100]));
        store.install_run_data(id, Ok(RunData::new(history.clone(), 100)));
        assert_eq!(store.run_data[id].ready().unwrap().metrics.steps.len(), history.steps.len());

        let (_, mut ls) = mock_store(0);
        ls.logs.insert("run_x".into(), Load::Loading);
        for i in 40..120 {
            ls.apply("run_x", RunEvent::Log(mk_log(i, format!("line {i}"))));
        }
        ls.install_logs(
            "run_x",
            Ok(RunLogs { lines: (0..100).map(|i| mk_log(i, format!("line {i}"))).collect(), total: 100 }),
        );
        let hist = ls.logs["run_x"].ready().unwrap();
        assert_eq!((hist.lines.len(), hist.dropped), (120, 0));
        assert!(hist.lines.windows(2).all(|w| w[0].t <= w[1].t));

        let cap_i = LOG_BUFFER_CAP as i64;
        ls.install_logs(
            "run_cap",
            Ok(RunLogs {
                lines: (0..cap_i).map(|i| mk_log(i, format!("line {i}"))).collect(),
                total: LOG_BUFFER_CAP as u64 + 250,
            }),
        );
        assert_eq!(ls.logs["run_cap"].ready().unwrap().dropped, 250);
        for i in 0..5 {
            ls.apply("run_cap", RunEvent::Log(mk_log(cap_i + i, format!("line {}", cap_i + i))));
        }
        let cap = ls.logs["run_cap"].ready().unwrap();
        assert_eq!((cap.lines.len(), cap.dropped), (LOG_BUFFER_CAP, 255));

        let snap = mk_log(0, "epoch 1");
        ls.install_logs("run_ov", Ok(RunLogs { lines: vec![snap.clone()], total: 1 }));
        for (ev, want_len) in [(snap.clone(), 1), (snap, 2), (mk_log(1, "epoch 2"), 3)] {
            ls.apply("run_ov", RunEvent::Log(ev));
            assert_eq!(ls.logs["run_ov"].ready().unwrap().lines.len(), want_len);
        }
    }
}
