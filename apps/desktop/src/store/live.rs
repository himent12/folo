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
        if *count == 0 {
            return false;
        }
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
        if self.lines.len() > LOG_BUFFER_CAP {
            let cut = self.lines.len() - LOG_BUFFER_CAP;
            self.lines.drain(..cut);
            self.dropped = self.dropped.saturating_add(cut as u64);
        }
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
        let ids: Vec<String> =
            self.runs.ready().map_or(Vec::new(), |r| r.iter().map(|r| r.id.clone()).collect());
        for id in ids {
            self.set_length(&id, 0, 0);
        }
    }

    /// Retain `resumed` markers only for runs the authoritative run list still reports active.
    pub fn sync_resumed(&mut self) {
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
                    r.step = s.step;
                    r.epoch = s.epoch.min(r.epochs);
                    r.eta_s = Some(s.eta_s);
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
                self.samples_refresh_error.remove(run_id);
                match self.samples.get_mut(run_id) {
                    Some(Load::Ready(_)) | Some(Load::Loading) => {
                        self.samples_stale.insert(run_id.to_string());
                    }
                    Some(s @ Load::Failed(_)) => {
                        *s = Load::Idle;
                        self.samples_stale.remove(run_id);
                    }
                    _ => {}
                }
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
                if let Some(Load::Ready(hist)) = self.logs.get_mut(run_id) {
                    if let Some(cutoff) = &hist.snapshot_cutoff {
                        if l.t.as_str() > cutoff.as_str() {
                            hist.snapshot_cutoff = None;
                            hist.snapshot_overlap.clear();
                        } else if hist.consume_overlap(&l) {
                            return;
                        }
                    }
                    hist.lines.push(l);
                    hist.trim_to_cap();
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
                        r.error = None;
                        r.error_code = None;
                    } else {
                        r.eta_s = None;
                    }
                }
                if !st.status.is_active() {
                    self.resumed.remove(run_id);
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
                            if self.samples_refresh_error.remove(run_id).is_some()
                                || self.samples_refreshing.contains(run_id) =>
                        {
                            self.samples_stale.insert(run_id.to_string());
                        }
                        _ => {}
                    }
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
        let (spe, epochs) = self.lengths.get(run_id).copied().unwrap_or_default();
        let mut run_spe = 0;
        if let Some(r) = self.run_mut(run_id) {
            if spe > 0 {
                r.steps_per_epoch = spe;
            }
            if epochs > 0 {
                r.epochs = epochs;
            }
            run_spe = r.steps_per_epoch;
        }
        if let Some(Load::Ready(d)) = self.run_data.get_mut(run_id) {
            d.set_spe(run_spe);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::api::mock::MockBackend;

    fn mock_store(step: u32) -> (Arc<MockBackend>, Store) {
        let api = Arc::new(MockBackend::new(step, true));
        let store = Store::new(api.clone());
        (api, store)
    }

    fn mk_loss() -> Loss {
        Loss { box_: 1., cls: 1., dfl: 1., total: 3. }
    }

    fn mk_step(step: u64, epoch: u32, spe: u64, epochs: u32) -> Step {
        Step {
            epoch,
            step,
            lr: 0.01,
            loss: mk_loss(),
            imgs_per_s: 1.,
            eta_s: 1.,
            steps_per_epoch: spe,
            epochs,
        }
    }

    fn mk_epoch(epoch: u32) -> Epoch {
        Epoch {
            epoch,
            train_loss: mk_loss(),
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
    fn live_events_extend_history() {
        let (api, mut store) = mock_store(4200);
        store.runs = api.runs().into();
        let id = "run_a19f";
        store.run_data.insert(id.into(), Load::Ready(RunData::new(api.metrics(id).unwrap(), 100)));
        let before = store.run_data[id].ready().unwrap().derived().loss[3].len();
        let mut next = *api.metrics(id).unwrap().steps.last().unwrap();
        next.step += 1;
        store.apply(id, RunEvent::Step(next));
        assert_eq!(store.run_data[id].ready().unwrap().derived().loss[3].len(), before + 1);
        assert_eq!(store.run(id).unwrap().step, 4201);
        let mut stale = api.metrics(id).unwrap().steps[10];
        stale.step = 5;
        store.apply(id, RunEvent::Step(stale));
        assert_eq!(store.run_data[id].ready().unwrap().derived().loss[3].len(), before + 1);
        store.apply(id, RunEvent::Status(StatusEvent::new(RunStatus::Completed, None)));
        assert_eq!(store.run(id).unwrap().status, RunStatus::Completed);
    }

    #[test]
    fn resumed_history_is_cut_to_the_last_finished_epoch() {
        let step = |n: u64| mk_step(n, ((n - 1) / 10 + 1) as u32, 10, 3);
        let stale =
            || RunMetrics { steps: (1..=24).map(step).collect(), epochs: vec![mk_epoch(1), mk_epoch(2)] };
        let (_, mut store) = mock_store(4200);
        let id = "run_r";
        store.reset_for_resume(id);
        store.run_data.insert(id.into(), Load::Loading);
        store.apply(id, RunEvent::Step(step(23)));
        store.install_run_data(id, Ok(RunData::new(stale(), 10)));
        let d = store.run_data[id].ready().unwrap();
        assert_eq!(d.metrics.steps.last().map(|s| s.step), Some(23));
        assert!(!d.metrics.steps.iter().any(|s| s.step == 24));
        assert_eq!(d.metrics.steps.len(), 21);
        store.run_data.insert(id.into(), Load::Loading);
        store.install_run_data(id, Ok(RunData::new(stale(), 10)));
        assert_eq!(store.run_data[id].ready().unwrap().metrics.steps.len(), 20);
        store.apply(id, RunEvent::Status(StatusEvent::new(RunStatus::Completed, None)));
        store.run_data.insert(id.into(), Load::Loading);
        store.install_run_data(id, Ok(RunData::new(stale(), 10)));
        assert_eq!(store.run_data[id].ready().unwrap().metrics.steps.len(), 24);
    }

    #[test]
    fn the_run_length_comes_from_the_stream() {
        let (_, mut store) = mock_store(4200);
        let mut runs = store.api.runs().unwrap();
        runs[0].steps_per_epoch = 0;
        let id = runs[0].id.clone();
        store.runs = Load::Ready(runs);
        store.install_run_data(
            &id,
            Ok(RunData::new(
                RunMetrics { steps: (1..=10).map(|n| mk_step(n, 1, 0, 0)).collect(), epochs: vec![] },
                0,
            )),
        );
        assert_eq!(store.run_data[&id].ready().unwrap().spe, 1);
        let last_x = |s: &Store| s.run_data[&id].ready().unwrap().derived().lr.last().map(|p| p.0);
        assert_eq!(last_x(&store), Some(10.));
        store.apply(&id, RunEvent::Status(StatusEvent::new(RunStatus::Running, None)));
        assert_eq!(store.run(&id).unwrap().steps_per_epoch, 0);
        store.apply(&id, RunEvent::Status(StatusEvent::new(RunStatus::Running, None).with_length(7, 25)));
        assert_eq!((store.run(&id).unwrap().steps_per_epoch, store.run(&id).unwrap().epochs), (25, 7));
        assert_eq!(store.run_data[&id].ready().unwrap().spe, 25);
        assert_eq!(last_x(&store), Some(10. / 25.));
        store.install_run_data(&id, Ok(RunData::new(RunMetrics { steps: vec![], epochs: vec![] }, 0)));
        assert_eq!(store.run_data[&id].ready().unwrap().spe, 25);
    }

    #[test]
    fn a_stale_run_list_cannot_undo_the_streamed_length() {
        let (_, mut store) = mock_store(4200);
        let mut runs = store.api.runs().unwrap();
        runs[0].steps_per_epoch = 0;
        let id = runs[0].id.clone();
        let stale = runs.clone();
        store.runs = Load::Ready(runs);
        store.run_data.insert(id.clone(), Load::Loading);
        store.apply(&id, RunEvent::Step(mk_step(5, 1, 25, 4)));
        store.apply(&id, RunEvent::Status(StatusEvent::new(RunStatus::Completed, None).with_length(4, 25)));
        store.runs = Load::Ready(stale);
        store.sync_run_list();
        assert_eq!(store.run(&id).unwrap().steps_per_epoch, 25);
        let hist = RunMetrics { steps: (1..=4).map(|n| mk_step(n, 1, 0, 4)).collect(), epochs: vec![] };
        store.install_run_data(&id, Ok(RunData::new(hist, 0)));
        let d = store.run_data[&id].ready().unwrap();
        assert_eq!(d.spe, 25);
        assert_eq!(d.derived().loss[3].last().map(|p| p.0), Some(5. / 25.));
    }

    #[test]
    fn a_run_list_reporting_the_resumed_run_finished_clears_the_cut() {
        let (_, mut store) = mock_store(4200);
        let mut runs = store.api.runs().unwrap();
        let id = runs[0].id.clone();
        store.reset_for_resume(&id);
        runs[0].status = RunStatus::Stopped;
        store.runs = Load::Ready(runs);
        store.sync_resumed();
        assert!(!store.resumed.contains(&id));
    }

    #[test]
    fn a_cloud_event_replaces_the_runs_cloud_state() {
        let mut store = Store::new(Arc::new(MockBackend::with_cloud_runs(4200, true)));
        store.runs = store.api.runs().into();
        let id = "run_c1d0";
        let mut cloud = store.run(id).and_then(|r| r.cloud.clone()).expect("a cloud run");
        assert_eq!(cloud.phase, CloudPhase::Syncing);
        cloud.phase = CloudPhase::Training;
        cloud.progress = None;
        cloud.cost_usd = Some(0.31);
        store.apply(id, RunEvent::Cloud(Box::new(cloud.clone())));
        assert_eq!(store.run(id).unwrap().cloud.as_ref(), Some(&cloud));
        assert!(store.run("run_a19f").unwrap().cloud.is_none());
    }

    #[test]
    fn derived_loss_maxima_match_the_history_and_follow_new_steps() {
        let api = MockBackend::new(4200, true);
        let m = api.metrics("run_a19f").unwrap();
        let expect = m.steps.iter().map(|s| s.loss.total).fold(0f32, f32::max);
        let mut d = RunData::new(m.clone(), 100);
        assert_eq!(d.derived().loss_max[3], expect);
        let mut big = *m.steps.last().unwrap();
        big.step += 1;
        big.loss.total = expect + 10.0;
        d.push_step(big);
        assert_eq!(d.derived().loss_max[3], expect + 10.0);
    }

    #[test]
    fn buffered_events_do_not_cross_sources() {
        let (api, mut store) = mock_store(4200);
        store.runs = api.runs().into();
        let id = "run_a19f";
        store.run_data.insert(id.into(), Load::Loading);
        store.logs.insert(id.into(), Load::Loading);
        let history = api.metrics(id).unwrap();
        let mut from_a = *history.steps.last().unwrap();
        from_a.step += 1;
        store.apply(id, RunEvent::Step(from_a));
        store.apply(id, RunEvent::Log(mk_log(0, "a")));
        store.clear_pending();
        store.run_data.insert(id.into(), Load::Loading);
        store.logs.insert(id.into(), Load::Loading);
        store.install_run_data(id, Ok(RunData::new(history.clone(), 100)));
        store.install_logs(id, Ok(RunLogs { lines: vec![], total: 0 }));
        assert_eq!(
            store.run_data[id].ready().unwrap().last_step().unwrap().step,
            history.steps.last().unwrap().step
        );
        assert!(store.logs[id].ready().unwrap().lines.is_empty());
    }

    #[test]
    fn events_during_load_are_merged() {
        let (api, mut store) = mock_store(4200);
        store.runs = api.runs().into();
        let id = "run_a19f";
        store.run_data.insert(id.into(), Load::Loading);
        store.logs.insert(id.into(), Load::Loading);
        let history = api.metrics(id).unwrap();
        let mut late = *history.steps.last().unwrap();
        late.step += 1;
        store.apply(id, RunEvent::Step(late));
        let line = mk_log(0, "late");
        store.apply(id, RunEvent::Log(line.clone()));
        store.install_run_data(id, Ok(RunData::new(history.clone(), 100)));
        assert_eq!(store.run_data[id].ready().unwrap().last_step().unwrap().step, late.step);
        store.install_logs(id, Ok(RunLogs { lines: vec![], total: 0 }));
        assert_eq!(store.logs[id].ready().unwrap().lines, vec![line]);
        let (_, mut store2) = mock_store(4200);
        store2.run_data.insert(id.into(), Load::Loading);
        store2.apply(id, RunEvent::Step(history.steps[100]));
        store2.install_run_data(id, Ok(RunData::new(history.clone(), 100)));
        assert_eq!(store2.run_data[id].ready().unwrap().metrics.steps.len(), history.steps.len());
    }

    #[test]
    fn log_merge_dedupes_large_overlaps_in_order() {
        let (_, mut store) = mock_store(0);
        let id = "run_x";
        store.logs.insert(id.into(), Load::Loading);
        for i in 40..120 {
            store.apply(id, RunEvent::Log(mk_log(i, format!("line {i}"))));
        }
        store.install_logs(
            id,
            Ok(RunLogs { lines: (0..100).map(|i| mk_log(i, format!("line {i}"))).collect(), total: 100 }),
        );
        let hist = store.logs[id].ready().unwrap();
        assert_eq!((hist.lines.len(), hist.dropped), (120, 0));
        assert!(hist.lines.windows(2).all(|w| w[0].t <= w[1].t));
    }

    #[test]
    fn log_history_tracks_server_and_ring_buffer_drops() {
        let (_, mut store) = mock_store(0);
        let id = "run_cap";
        let initial = (0..LOG_BUFFER_CAP as i64).map(|i| mk_log(i, format!("line {i}"))).collect();
        store.install_logs(id, Ok(RunLogs { lines: initial, total: LOG_BUFFER_CAP as u64 + 250 }));
        assert_eq!(store.logs[id].ready().unwrap().dropped, 250);
        for i in 0..5 {
            store.apply(
                id,
                RunEvent::Log(mk_log(
                    LOG_BUFFER_CAP as i64 + i,
                    format!("line {}", LOG_BUFFER_CAP as i64 + i),
                )),
            );
        }
        let hist = store.logs[id].ready().unwrap();
        assert_eq!((hist.lines.len(), hist.dropped), (LOG_BUFFER_CAP, 255));
    }

    #[test]
    fn post_install_overlapping_sse_log_is_not_duplicated_while_repeated_lines_are_kept() {
        let (_, mut store) = mock_store(0);
        let id = "run_overlap";
        let snap_line = mk_log(0, "epoch 1");
        store.install_logs(id, Ok(RunLogs { lines: vec![snap_line.clone()], total: 1 }));
        store.apply(id, RunEvent::Log(snap_line.clone()));
        assert_eq!(store.logs[id].ready().unwrap().lines.len(), 1);
        store.apply(id, RunEvent::Log(snap_line));
        assert_eq!(store.logs[id].ready().unwrap().lines.len(), 2);
        store.apply(id, RunEvent::Log(mk_log(1, "epoch 2")));
        assert_eq!(store.logs[id].ready().unwrap().lines.len(), 3);
    }

    #[test]
    fn non_finite_throughput_and_loss_steps_do_not_poison_derived_series() {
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
        assert_eq!(d.ips.len(), 2);
        assert_eq!((d.ips_max, d.lr_max, d.loss_max), (145.0, 0.01, [1.2, 0.8, 0.5, 2.5]));
    }
}
