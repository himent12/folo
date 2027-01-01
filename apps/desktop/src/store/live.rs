//! Live run data: metric histories, derived chart series, and SSE event application.

use std::cell::RefCell;
use std::collections::{HashMap, HashSet};

use crate::api::*;
use crate::charts::{GrowingPoints, Points};

use super::{Load, Store};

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
    pub loss: [Points; 4],
    pub lr: Points,
    pub ips: Points,
    pub map50: Points,
    pub map50_95: Points,
    pub precision: Points,
    pub recall: Points,
    pub lr_max: f32,
    pub ips_max: f32,
    pub loss_max: [f32; 4],
    pub loss_min: [f32; 4],
}

/// Full metric history of a run, extended live by SSE events.
///
/// The records and the epoch length are private: the chart series take in only what was appended, so a change to an
/// older record has to reset them.
pub struct RunData {
    metrics: RunMetrics,
    spe: u64,
    history: RefCell<History>,
}

/// The series behind [`Derived`]. They take only what was logged since they were last read: a run keeps every step, so
/// rebuilding them for each new one would cost more and more as it trains.
struct History {
    /// How many steps and epochs the series hold.
    taken: (usize, usize),
    /// The steps per epoch that their x values were worked out with.
    spe: u64,
    loss: [GrowingPoints; 4],
    lr: GrowingPoints,
    ips: GrowingPoints,
    map50: GrowingPoints,
    map50_95: GrowingPoints,
    precision: GrowingPoints,
    recall: GrowingPoints,
    lr_max: f32,
    ips_max: f32,
    loss_max: [f32; 4],
    loss_min: [f32; 4],
}

impl Default for History {
    fn default() -> Self {
        Self {
            taken: (0, 0),
            spe: 0,
            loss: Default::default(),
            lr: Default::default(),
            ips: Default::default(),
            map50: Default::default(),
            map50_95: Default::default(),
            precision: Default::default(),
            recall: Default::default(),
            lr_max: 0.,
            ips_max: 0.,
            loss_max: [0.; 4],
            loss_min: [f32::INFINITY; 4],
        }
    }
}

const LOSSES: [fn(&Step) -> f32; 4] = [|s| s.loss.box_, |s| s.loss.cls, |s| s.loss.dfl, |s| s.loss.total];

impl History {
    /// Take the steps and epochs that `metrics` gained, or all of them again if it lost some or `spe` changed.
    fn catch_up(&mut self, metrics: &RunMetrics, spe: u64) {
        if self.spe != spe || self.taken.0 > metrics.steps.len() || self.taken.1 > metrics.epochs.len() {
            *self = Self { spe, ..Self::default() };
        }
        let (steps, epochs) = (&metrics.steps[self.taken.0..], &metrics.epochs[self.taken.1..]);
        self.taken = (metrics.steps.len(), metrics.epochs.len());
        if !steps.is_empty() {
            let x = |s: &Step| s.step as f32 / spe as f32;
            let finite = |f: fn(&Step) -> f32| steps.iter().map(f).filter(|v| v.is_finite());
            for (i, f) in LOSSES.into_iter().enumerate() {
                self.loss[i].extend(steps.iter().map(|s| (x(s), f(s))));
                self.loss_max[i] = finite(f).fold(self.loss_max[i], f32::max);
                self.loss_min[i] = finite(f).filter(|v| *v > 0.).fold(self.loss_min[i], f32::min);
            }
            self.lr.extend(steps.iter().map(|s| (x(s), s.lr)));
            self.lr_max = finite(|s| s.lr).fold(self.lr_max, f32::max);
            self.ips.extend(steps.iter().filter(|s| s.imgs_per_s.is_finite()).map(|s| (x(s), s.imgs_per_s)));
            self.ips_max = finite(|s| s.imgs_per_s).fold(self.ips_max, f32::max);
        }
        if !epochs.is_empty() {
            let points = |f: fn(&ValMetrics) -> f32| epochs.iter().map(move |e| (e.epoch as f32, f(&e.val)));
            self.map50.extend(points(|v| v.map50));
            self.map50_95.extend(points(|v| v.map50_95));
            self.precision.extend(points(|v| v.precision));
            self.recall.extend(points(|v| v.recall));
        }
    }

    fn snapshot(&self) -> Derived {
        Derived {
            loss: self.loss.each_ref().map(GrowingPoints::snapshot),
            lr: self.lr.snapshot(),
            ips: self.ips.snapshot(),
            map50: self.map50.snapshot(),
            map50_95: self.map50_95.snapshot(),
            precision: self.precision.snapshot(),
            recall: self.recall.snapshot(),
            lr_max: self.lr_max,
            ips_max: self.ips_max,
            loss_max: self.loss_max,
            loss_min: self.loss_min,
        }
    }
}

impl RunData {
    crate::impl_fns! {
        pub fn new(metrics: RunMetrics, spe: u64) -> Self => Self { metrics, spe: spe.max(1), history: RefCell::default() };
        /// Every step and epoch recorded so far.
        pub fn metrics(&self) -> &RunMetrics => &self.metrics;
        /// Steps per epoch.
        pub fn spe(&self) -> u64 => self.spe;
        /// Change the steps per epoch. Zero (not known yet) is ignored.
        pub fn set_spe(&mut self, spe: u64) => if spe > 0 { self.spe = spe; };
        pub fn push_step(&mut self, s: Step) => if self.metrics.steps.last().is_none_or(|l| s.step > l.step) { self.metrics.steps.push(s); };
        /// Discard steps past the last finished epoch (stale interrupted tail after resume).
        pub fn cut_to_last_epoch(&mut self) => { let last = self.metrics.epochs.last().map_or(0, |e| e.epoch); self.metrics.steps.retain(|s| s.epoch <= last); self.history.take(); };
        pub fn push_epoch(&mut self, e: Epoch) => if self.metrics.epochs.last().is_none_or(|l| e.epoch > l.epoch) { self.metrics.epochs.push(e); };
        pub fn last_step(&self) -> Option<&Step> => self.metrics.steps.last();
        pub fn last_epoch(&self) -> Option<&Epoch> => self.metrics.epochs.last();
        /// Recent finite throughput samples (imgs/s), newest last.
        pub fn recent_ips(&self, n: usize) -> Vec<f32> => { let s = &self.metrics.steps; s[s.len().saturating_sub(n)..].iter().map(|s| s.imgs_per_s).filter(|v| v.is_finite()).collect() };
    }

    /// Change any of the records.
    #[cfg(test)]
    pub fn edit_metrics(&mut self, edit: impl FnOnce(&mut RunMetrics)) {
        edit(&mut self.metrics);
        self.history.take();
    }

    /// The chart series for everything recorded so far.
    pub fn derived(&self) -> Derived {
        let mut history = self.history.borrow_mut();
        history.catch_up(&self.metrics, self.spe);
        history.snapshot()
    }
}

impl Store {
    crate::impl_fns! {
        fn is_history_loading(&self, run_id: &str) -> bool => matches!(self.run_data.get(run_id), Some(Load::Loading)) || matches!(self.logs.get(run_id), Some(Load::Loading));
        /// Drop cached run history/samples/logs and mark as resumed so stale tails are trimmed.
        pub fn reset_for_resume(&mut self, run_id: &str) => { self.run_data.remove(run_id); self.logs.remove(run_id); self.samples.remove(run_id); self.samples_stale.remove(run_id); self.samples_refreshing.remove(run_id); self.samples_refresh_error.remove(run_id); self.pending.remove(run_id); self.resumed.insert(run_id.to_string()); };
        /// Clear buffered events, resumed markers, and live length overrides (when switching backends).
        pub fn clear_pending(&mut self) => { self.pending.clear(); self.resumed.clear(); self.lengths.clear(); };
        /// Forget a run's metric history and what was streamed for it, so that it can load again. False if there was none.
        pub fn forget_run_data(&mut self, run_id: &str) -> bool => { if let Some(p) = self.pending.get_mut(run_id) { p.retain(|ev| matches!(ev, RunEvent::Log(_))); } self.run_data.remove(run_id).is_some() };
        fn prune_pending(&mut self, run_id: &str) => if !self.is_history_loading(run_id) { self.pending.remove(run_id); };
        fn apply_length(run: &mut Run, (spe, epochs): (u64, u32)) => {
            if spe > 0 { run.steps_per_epoch = spe; }
            if epochs > 0 { run.epochs = epochs; }
        };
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
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use super::*;
    use crate::api::mock::MockBackend;

    crate::impl_fns! {
        fn mock_store(step: u32) -> (Arc<MockBackend>, Store) => { let api = Arc::new(MockBackend::new(step, true)); (api.clone(), Store::new(api)) };
        fn mk_step(step: u64, epoch: u32, spe: u64, epochs: u32) -> Step => Step { epoch, step, lr: 0.01, loss: Loss { box_: 1., cls: 1., dfl: 1., total: 3. }, imgs_per_s: 1., eta_s: 1., steps_per_epoch: spe, epochs };
        fn mk_epoch(epoch: u32) -> Epoch => Epoch { epoch, train_loss: Loss { box_: 1., cls: 1., dfl: 1., total: 3. }, val: ValMetrics { map50: 0.5, map50_95: 0.3, precision: 0.5, recall: 0.5, per_class: vec![], best_f1_conf: None }, duration_s: 1. };
        fn mk_log(offset: i64, msg: impl Into<String>) -> LogLine => LogLine { t: crate::api::time::format(1_000 + offset), level: LogLevel::Info, message: msg.into() };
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

    /// The series as they were built before they could take single steps: from the whole history at once.
    fn whole(d: &RunData) -> Derived {
        let (spe, steps, epochs) = (d.spe as f32, &d.metrics.steps, &d.metrics.epochs);
        let pts = |f: fn(&Step) -> f32| -> Points {
            steps.iter().map(|s| (s.step as f32 / spe, f(s))).collect::<Vec<_>>().into()
        };
        let epts = |f: fn(&Epoch) -> f32| -> Points {
            epochs.iter().map(|e| (e.epoch as f32, f(e))).collect::<Vec<_>>().into()
        };
        let finite = |f: fn(&Step) -> f32| steps.iter().map(f).filter(|v| v.is_finite());
        let ips = steps.iter().map(|s| (s.step as f32 / spe, s.imgs_per_s)).filter(|p| p.1.is_finite());
        Derived {
            loss: LOSSES.map(pts),
            lr: pts(|s| s.lr),
            ips: ips.collect::<Vec<_>>().into(),
            map50: epts(|e| e.val.map50),
            map50_95: epts(|e| e.val.map50_95),
            precision: epts(|e| e.val.precision),
            recall: epts(|e| e.val.recall),
            lr_max: finite(|s| s.lr).fold(0f32, f32::max),
            ips_max: finite(|s| s.imgs_per_s).fold(0f32, f32::max),
            loss_max: LOSSES.map(|f| finite(f).fold(0f32, f32::max)),
            loss_min: LOSSES.map(|f| finite(f).filter(|v| *v > 0.).fold(f32::INFINITY, f32::min)),
        }
    }

    /// Everything in `d`, with floats as bits so that broken values compare too.
    fn bits(d: &Derived) -> (Vec<Vec<(u32, u32)>>, Vec<u32>) {
        let series = d.loss.iter().chain([&d.lr, &d.ips, &d.map50, &d.map50_95, &d.precision, &d.recall]);
        let limits = d.loss_max.iter().chain(&d.loss_min).chain([&d.lr_max, &d.ips_max]);
        (
            series.map(|p| p.iter().map(|p| (p.0.to_bits(), p.1.to_bits())).collect()).collect(),
            limits.map(|v| v.to_bits()).collect(),
        )
    }

    #[test]
    fn series_that_grow_by_step_equal_a_full_rebuild() {
        let step = |n: u64| {
            let v = |k: u64| match (n * 7 + k * 5) % 23 {
                0 => f32::NAN,
                1 => f32::INFINITY,
                2 => 0.,
                r => r as f32 / (1. + n as f32),
            };
            let loss = Loss { box_: v(0), cls: v(1), dfl: v(2), total: v(3) };
            Step { loss, lr: v(4), imgs_per_s: v(5), ..mk_step(n, ((n - 1) / 10 + 1) as u32, 10, 9) }
        };
        let mut d = RunData::new(RunMetrics { steps: vec![], epochs: vec![] }, 10);
        assert_eq!(bits(&d.derived()), bits(&whole(&d)));
        for n in 1..=90 {
            d.push_step(step(n));
            // An older or repeated step is not recorded.
            d.push_step(step(n.div_ceil(2)));
            if n % 10 == 0 {
                d.push_epoch(mk_epoch(n as u32 / 10));
            }
            match n {
                37 => d.set_spe(25),
                38 => d.set_spe(10),
                64 => d.cut_to_last_epoch(),
                _ => {}
            }
            // Steps also arrive in batches between two redraws.
            if n % 4 != 1 {
                assert_eq!(bits(&d.derived()), bits(&whole(&d)), "after step {n}");
            }
        }
        assert_eq!(d.metrics.steps.len(), 86);

        // A redraw reads the same series again, and a step appends to them without copying the history.
        let at = |d: &RunData| d.derived().loss.map(|p| p.as_ptr());
        let before = d.derived();
        assert!(before.lr.ptr_eq(&d.derived().lr) && before.map50.ptr_eq(&d.derived().map50));
        drop(before);
        let start = at(&d);
        for n in 91..=100 {
            d.push_step(step(n));
            assert_eq!(at(&d), start);
        }
    }

    #[test]
    fn series_follow_edited_records_and_a_new_epoch_length() {
        let steps = (1..=30).map(|n| mk_step(n, ((n - 1) / 10 + 1) as u32, 10, 3)).collect();
        let mut d = RunData::new(RunMetrics { steps, epochs: (1..=3).map(mk_epoch).collect() }, 10);
        let mut seen = vec![bits(&d.derived())];
        let mut check = |d: &RunData, what: &str| {
            let now = bits(&d.derived());
            assert_eq!(now, bits(&whole(d)), "{what}");
            assert!(!seen.contains(&now), "{what} changes the series");
            seen.push(now);
        };
        // The number of records stays the same.
        d.edit_metrics(|m| m.steps[3].loss.total = 9.);
        check(&d, "an edited step");
        d.edit_metrics(|m| m.epochs[0].val.map50 = 0.9);
        check(&d, "an edited epoch");
        d.set_spe(25);
        check(&d, "a new epoch length");
        // Not through `set_spe`: the series themselves notice it.
        d.spe = 5;
        check(&d, "an epoch length set directly");
        d.set_spe(0);
        assert_eq!(d.spe(), 5);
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

    #[test]
    fn a_forgotten_history_takes_its_streamed_steps_along() {
        let step = |n: u64| mk_step(n, ((n - 1) / 10 + 1) as u32, 10, 5);
        let (_, mut store) = mock_store(4200);
        let id = "run_r";
        assert!(!store.forget_run_data(id));
        store.run_data.insert(id.into(), Load::Loading);
        store.logs.insert(id.into(), Load::Loading);
        (29..=34).for_each(|n| store.apply(id, RunEvent::Step(step(n))));
        store.apply(id, RunEvent::Epoch(mk_epoch(3)));
        store.apply(id, RunEvent::Log(mk_log(0, "worker lost")));

        // The run went back to epoch 2, and its new attempt is at step 22.
        assert!(store.forget_run_data(id) && !store.run_data.contains_key(id));
        store.run_data.insert(id.into(), Load::Loading);
        (21..=22).for_each(|n| store.apply(id, RunEvent::Step(step(n))));
        let history =
            RunMetrics { steps: (1..=21).map(step).collect(), epochs: vec![mk_epoch(1), mk_epoch(2)] };
        store.install_run_data(id, Ok(RunData::new(history, 10)));
        let d = store.run_data[id].ready().unwrap();
        assert_eq!((d.metrics.steps.len(), d.last_step().unwrap().step, d.metrics.epochs.len()), (22, 22, 2));
        store.install_logs(id, Ok(RunLogs { lines: vec![], total: 0 }));
        assert_eq!(store.logs[id].ready().unwrap().lines.len(), 1);
    }
}
