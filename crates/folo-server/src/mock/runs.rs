//! Simulated training runs: wall-clock timeline, shared training queue, logs, and live SSE ticker.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use folo_api::{
    CloudInstance, CloudPhase, Dataset, Epoch, LogLevel, LogLine, Model, ModelMetrics, ModelPrecision,
    ModelSource, QueueEvent, ResolvedTrain, Run, RunCloud, RunEvent, RunMetrics, RunStatus, StatusEvent,
    TrainConfig, TrainedWith,
};
use tokio::sync::broadcast;

use crate::store::{
    AutoBatchOptions, QueueMove, RunOptions, RunSseResync, RunSseStream, RunSseSubscription, SseFrame,
    Subscription,
};
use crate::util::{noise, rfc3339, unix_now};

use super::cloud::{PHASE_S, SimCloud};
use super::curve::{Curve, arch_spec_name};
use super::{model_bytes, r2, steps_per_epoch};

pub(super) const STOP_S: f64 = 1.5;
/// Tick of the live event pump.
pub const TICK: Duration = Duration::from_millis(100);

const LOST: &str = "the instance was terminated by hand before the run ended; the weights copied so far stay \
                    (resume the run to continue from them)";

#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) struct Snap {
    pub(super) status: RunStatus,
    pub(super) step: u64,
    pub(super) created: f64,
    pub(super) started: Option<f64>,
    pub(super) finished: Option<f64>,
    pub(super) eta_s: Option<f64>,
    pub(super) cycle: u64,
    pub(super) stop_requested: Option<f64>,
    pub(super) queue: Option<(u32, u32)>,
    pub(super) at: f64,
}

#[derive(Debug)]
pub(super) struct LiveClock {
    origin: Instant,
    origin_wall: f64,
    pub(super) epoch_s: f64,
    queue_s: f64,
    hold_s: f64,
    looping: bool,
    stop_at: Option<f64>,
    cycle: u64,
    min_start: f64,
    queue: Option<(Vec<Instant>, Vec<Instant>)>,
    tail_s: f64,
    lost_at: Option<f64>,
}

impl LiveClock {
    pub(super) fn new(epoch_s: f64, queue_s: f64, hold_s: f64, looping: bool, offset_s: f64) -> Self {
        let now = Instant::now();
        let origin = now.checked_sub(Duration::from_secs_f64(offset_s)).unwrap_or(now);
        Self {
            origin,
            origin_wall: unix_now() - now.duration_since(origin).as_secs_f64(),
            epoch_s,
            queue_s,
            hold_s,
            looping,
            stop_at: None,
            cycle: 0,
            min_start: queue_s,
            queue: None,
            tail_s: 0.0,
            lost_at: None,
        }
    }

    pub(super) fn with_tail(mut self, tail_s: f64) -> Self {
        self.tail_s = tail_s;
        self
    }

    #[cfg(test)]
    pub(super) fn origin(&self) -> Instant {
        self.origin
    }
    #[cfg(test)]
    pub(super) fn set_stop_at(&mut self, v: Option<f64>) {
        self.stop_at = v;
    }
    #[cfg(test)]
    pub(super) fn set_lost_at(&mut self, v: Option<f64>) {
        self.lost_at = v;
    }

    fn ends_at(&self, curve: &Curve) -> Instant {
        let end = self.stop_at.map_or(self.queue_s + curve.epochs as f64 * self.epoch_s, |sa| sa + STOP_S);
        self.origin + Duration::from_secs_f64(end.max(0.0))
    }

    fn pass(&mut self, d: Duration) {
        self.origin -= d;
        self.origin_wall -= d.as_secs_f64();
        if let Some((ahead, all)) = &mut self.queue {
            for start in ahead.iter_mut().chain(all.iter_mut()) {
                *start -= d;
            }
        }
    }

    fn advance(&mut self, by: f64) {
        self.origin += Duration::from_secs_f64(by);
        self.origin_wall += by;
        self.stop_at = None;
        self.cycle += 1;
    }

    pub(super) fn snap(&mut self, curve: &Curve, now: Instant) -> Snap {
        let (step_s, total, queue_s) = (self.epoch_s / curve.spe as f64, curve.total_steps(), self.queue_s);
        let run_end = queue_s + curve.epochs as f64 * self.epoch_s + self.tail_s;
        let steps_at = |t: f64| (((t - queue_s) / step_s).floor().max(0.0) as u64).min(total);
        loop {
            let t = now.saturating_duration_since(self.origin).as_secs_f64();
            let base = Snap {
                status: RunStatus::Queued,
                step: 0,
                created: self.origin_wall,
                started: None,
                finished: None,
                eta_s: None,
                cycle: self.cycle,
                stop_requested: self.stop_at.map(|sa| self.origin_wall + sa),
                queue: None,
                at: self.origin_wall + t,
            };
            let started_at = |at: f64| (at >= self.queue_s).then_some(self.origin_wall + self.queue_s);
            if let Some(lost) = self.lost_at.filter(|&l| t >= l) {
                let ended = self.stop_at.map_or(lost, |sa| sa.min(lost));
                return Snap {
                    status: RunStatus::Failed,
                    step: steps_at(ended),
                    started: started_at(ended),
                    finished: Some(self.origin_wall + lost),
                    ..base
                };
            }
            if let Some(sa) = self.stop_at {
                let (started, step) = (started_at(sa), steps_at(sa));
                if t < sa + STOP_S {
                    return Snap { status: RunStatus::Stopping, step, started, ..base };
                }
                if self.looping && t >= sa + STOP_S + self.hold_s {
                    self.advance(sa + STOP_S + self.hold_s);
                    continue;
                }
                return Snap {
                    status: RunStatus::Stopped,
                    step,
                    started,
                    finished: Some(self.origin_wall + sa + STOP_S),
                    ..base
                };
            }
            if t < self.queue_s {
                let queue = self.queue.as_ref().map(|(ahead, all)| {
                    let later = |v: &[Instant]| v.iter().filter(|&&s| s > now).count() as u32;
                    (1 + later(ahead), later(all).max(1))
                });
                return Snap { queue, ..base };
            }
            let started = started_at(t);
            if t < run_end {
                return Snap {
                    status: RunStatus::Running,
                    step: steps_at(t),
                    started,
                    eta_s: Some(run_end - t),
                    ..base
                };
            }
            if self.looping && t >= run_end + self.hold_s {
                self.advance(run_end + self.hold_s);
                continue;
            }
            return Snap {
                status: RunStatus::Completed,
                step: total,
                started,
                finished: Some(self.origin_wall + run_end),
                ..base
            };
        }
    }
}

#[derive(Debug)]
pub(super) enum Timeline {
    Static { created: f64, status: RunStatus, last_step: u64, error: Option<String> },
    Live(Mutex<LiveClock>),
}

#[derive(Default)]
struct Hub {
    tx: Option<broadcast::Sender<RunEvent>>,
    sse_tx: Option<broadcast::Sender<SseFrame>>,
    ticking: bool,
}

impl Hub {
    fn receiver_count(&self) -> usize {
        self.tx.as_ref().map_or(0, broadcast::Sender::receiver_count)
            + self.sse_tx.as_ref().map_or(0, broadcast::Sender::receiver_count)
    }

    fn senders(&self) -> (Option<broadcast::Sender<SseFrame>>, Option<broadcast::Sender<RunEvent>>) {
        (
            self.sse_tx.as_ref().filter(|s| s.receiver_count() > 0).cloned(),
            self.tx.as_ref().filter(|s| s.receiver_count() > 0).cloned(),
        )
    }
}

fn send_event(
    sse: Option<&broadcast::Sender<SseFrame>>,
    tx: Option<&broadcast::Sender<RunEvent>>,
    ev: RunEvent,
) {
    if let Some(sse) = sse {
        let _ = sse.send(SseFrame::run(&ev));
    }
    if let Some(tx) = tx {
        let _ = tx.send(ev);
    }
}

pub(super) struct SimRun {
    pub(super) id: String,
    pub(super) config: TrainConfig,
    pub(super) classes: Vec<String>,
    pub(super) spe: u64,
    pub(super) curve: Curve,
    pub(super) device: String,
    pub(super) model_id: Option<String>,
    pub(super) user: bool,
    resolved: Option<ResolvedTrain>,
    timeline: Timeline,
    hub: Mutex<Hub>,
    deleted: AtomicBool,
    notes: Mutex<Vec<LogLine>>,
    cloud: Option<SimCloud>,
    pub(super) auto_batch: AutoBatchOptions,
    pub(super) arch_override: Option<String>,
}

impl SimRun {
    pub(super) fn for_dataset(
        id: String,
        config: TrainConfig,
        meta: &Dataset,
        (seed, quality): (u64, f32),
        device: String,
        model_id: Option<String>,
        (user, timeline, options, cloud): (bool, Timeline, RunOptions, Option<SimCloud>),
    ) -> Self {
        let spe = steps_per_epoch(meta.splits.train, config.batch);
        let curve = Curve::new(seed, quality, meta.classes.len(), &config, spe);
        let mut cfg = folo_vision::TrainConfig::from_api_with_arch(&config, options.arch.as_deref())
            .expect("mock configs are known");
        cfg.transfer = config.weights.is_some();
        let resolved = Some(cfg.resolved_train(meta.splits.train as usize, meta.classes.len()));
        Self {
            id,
            config,
            classes: meta.classes.clone(),
            spe,
            curve,
            device,
            model_id,
            user,
            timeline,
            resolved,
            hub: Mutex::default(),
            deleted: AtomicBool::new(false),
            notes: Mutex::default(),
            cloud,
            auto_batch: options.auto_batch,
            arch_override: options.arch,
        }
    }

    pub(super) fn cloud(&self) -> Option<&SimCloud> {
        self.cloud.as_ref()
    }

    fn epoch_s(&self) -> f64 {
        match &self.timeline {
            Timeline::Static { .. } => self.curve.real_epoch_s(),
            Timeline::Live(c) => c.lock().unwrap().epoch_s,
        }
    }

    pub(super) fn cloud_at(&self, snap: &Snap) -> Option<RunCloud> {
        let c = self.cloud.as_ref()?;
        let epoch_s = self.epoch_s();
        Some(c.at(
            snap,
            snap.started.map(|s| s + self.config.epochs as f64 * epoch_s),
            epoch_s,
            self.epochs_done(snap),
        ))
    }

    pub(super) fn instance(&self) -> Option<CloudInstance> {
        let snap = self.snap();
        let cloud = self.cloud_at(&snap)?;
        self.cloud.as_ref().map(|c| c.instance(&self.id, &snap, &cloud))
    }

    pub(super) fn lose(&self) -> bool {
        let alive = self.instance().is_some_and(|i| i.status.is_alive());
        if alive && let Timeline::Live(c) = &self.timeline {
            let mut c = c.lock().unwrap();
            c.lost_at = Some(Instant::now().saturating_duration_since(c.origin).as_secs_f64());
        }
        alive
    }

    pub(super) fn note(&self, level: LogLevel, message: String) {
        let line = LogLine { t: rfc3339(unix_now()), level, message };
        self.notes.lock().unwrap().push(line.clone());
        let (sse, tx) = self.hub.lock().unwrap().senders();
        send_event(sse.as_ref(), tx.as_ref(), RunEvent::Log(line));
    }

    #[cfg(test)]
    pub(super) fn snap_live_at(&self, now: Instant) -> Snap {
        let Timeline::Live(c) = &self.timeline else { unreachable!() };
        c.lock().unwrap().snap(&self.curve, now)
    }

    pub(super) fn snap(&self) -> Snap {
        match &self.timeline {
            Timeline::Static { created, status, last_step, .. } => {
                let started = created + 40.0;
                let finished = started + *last_step as f64 / self.spe as f64 * self.curve.real_epoch_s();
                Snap {
                    status: *status,
                    step: *last_step,
                    created: *created,
                    started: Some(started),
                    finished: Some(finished),
                    eta_s: None,
                    cycle: 0,
                    stop_requested: None,
                    queue: None,
                    at: unix_now(),
                }
            }
            Timeline::Live(clock) => clock.lock().unwrap().snap(&self.curve, Instant::now()),
        }
    }

    fn status_event(&self, status: RunStatus) -> StatusEvent {
        StatusEvent::new(status, self.error(status)).with_length(self.config.epochs, self.spe)
    }

    fn error(&self, status: RunStatus) -> Option<String> {
        match &self.timeline {
            Timeline::Static { error, .. } if status == RunStatus::Failed => error.clone(),
            Timeline::Live(_) if status == RunStatus::Failed => Some(LOST.into()),
            _ => None,
        }
    }

    fn error_code(&self, status: RunStatus) -> Option<String> {
        self.error(status).map(|_| {
            if matches!(self.timeline, Timeline::Live(_)) { "cloud_instance_lost" } else { "training_failed" }
                .into()
        })
    }

    fn epoch_duration(&self, e: u32) -> f64 {
        r2(self.epoch_s() * (1.0 + 0.02 * noise(&[self.curve.seed, e as u64, 50]) as f64))
    }

    fn eta_at(&self, step: u64) -> f64 {
        (self.curve.total_steps().saturating_sub(step) as f64 / self.spe as f64 * self.epoch_s()).round()
    }

    pub(super) fn epochs_done(&self, snap: &Snap) -> u32 {
        (snap.step / self.spe) as u32
    }

    pub(super) fn current_model(&self, snap: &Snap) -> Option<String> {
        let saved = matches!(snap.status, RunStatus::Completed)
            || (snap.status == RunStatus::Stopped && self.epochs_done(snap) >= 1);
        if self.user && !saved { None } else { self.model_id.clone() }
    }

    pub(super) fn build_model(
        &self,
        id: String,
        name: String,
        classes: Vec<String>,
        snap: &Snap,
    ) -> (Model, String) {
        let val = self.curve.val(self.curve.best(self.epochs_done(snap)).map_or(1, |b| b.epoch));
        let arch_name = self.arch_override.clone().unwrap_or_else(|| self.config.arch.as_str().to_string());
        let (params, flops_640, ..) = arch_spec_name(&arch_name, self.config.arch);
        let model = Model {
            id,
            name,
            arch: self.config.arch,
            imgsz: self.config.imgsz,
            classes,
            params,
            flops_g: r2(flops_640 * (self.config.imgsz as f64 / 640.0).powi(2)),
            bytes: model_bytes(params, false),
            created: rfc3339(snap.finished.unwrap_or(snap.created)),
            run_id: Some(self.id.clone()),
            metrics: Some(ModelMetrics {
                map50: val.map50,
                map50_95: val.map50_95,
                precision: val.precision,
                recall: val.recall,
                best_f1_conf: val.best_f1_conf,
            }),
            head: self.config.head,
            trained_with: Some(TrainedWith {
                amp: self.config.amp,
                imgsz: self.config.imgsz,
                epochs: self.config.epochs,
            }),
            precision: Some(ModelPrecision::F32),
            fused: Some(false),
            source: Some(ModelSource::Run),
            about: None,
            path: None,
        };
        (model, arch_name)
    }

    pub(super) fn to_api(&self) -> Run {
        let snap = self.snap();
        Run {
            id: self.id.clone(),
            name: self.config.name.clone(),
            status: snap.status,
            config: self.config.clone(),
            created: rfc3339(snap.created),
            started: snap.started.map(rfc3339),
            finished: snap.finished.map(rfc3339),
            paused_s: None,
            epoch: snap.step.div_ceil(self.spe) as u32,
            epochs: self.config.epochs,
            step: snap.step,
            steps_per_epoch: self.spe,
            eta_s: snap.eta_s.map(f64::round),
            best: self.curve.best(self.epochs_done(&snap)),
            device: self.device.clone(),
            model_id: self.current_model(&snap),
            error: self.error(snap.status),
            error_code: self.error_code(snap.status),
            resolved: snap.started.and(self.resolved.clone()),
            queue_position: snap.queue.map(|q| q.0),
            cloud: self.cloud_at(&snap),
            dataset: None,
        }
    }

    pub(super) fn metrics(&self) -> RunMetrics {
        let snap = self.snap();
        RunMetrics {
            steps: (1..=snap.step).map(|s| self.curve.step(s, self.eta_at(s))).collect(),
            epochs: (1..=self.epochs_done(&snap))
                .map(|e| self.curve.epoch(e, self.epoch_duration(e)))
                .collect(),
        }
    }

    pub(super) fn is_active(&self) -> bool {
        self.snap().status.is_active()
    }

    pub(super) fn stop(&self) -> bool {
        let Timeline::Live(c) = &self.timeline else { return false };
        let (mut c, now) = (c.lock().unwrap(), Instant::now());
        let snap = c.snap(&self.curve, now);
        if !matches!(snap.status, RunStatus::Queued | RunStatus::Running) {
            return snap.status == RunStatus::Stopping;
        }
        c.stop_at = Some(now.saturating_duration_since(c.origin).as_secs_f64());
        true
    }

    pub(super) fn pass_time(&self, d: Duration) {
        if let Timeline::Live(c) = &self.timeline {
            c.lock().unwrap().pass(d);
        }
    }

    pub(super) fn delete(&self) {
        self.deleted.store(true, Ordering::SeqCst);
        let mut hub = self.hub.lock().unwrap();
        (hub.tx, hub.sse_tx) = (None, None);
    }

    fn ensure_ticker(self: &Arc<Self>, hub: &mut Hub) -> Snap {
        let snap = self.snap();
        if !hub.ticking && matches!(self.timeline, Timeline::Live(_)) && !self.deleted.load(Ordering::SeqCst)
        {
            hub.ticking = true;
            tokio::spawn(ticker(Arc::clone(self), snap));
        }
        snap
    }

    pub(super) fn subscribe(self: &Arc<Self>) -> Subscription {
        let mut hub = self.hub.lock().unwrap();
        let events = hub.tx.get_or_insert_with(|| broadcast::channel(256).0).subscribe();
        let snap = self.ensure_ticker(&mut hub);
        drop(hub);
        Subscription { initial: self.status_event(snap.status), events }
    }

    pub(super) fn subscribe_sse(self: &Arc<Self>) -> RunSseSubscription {
        let mut hub = self.hub.lock().unwrap();
        let rx = hub.sse_tx.get_or_insert_with(|| broadcast::channel(256).0).subscribe();
        let snap = self.ensure_ticker(&mut hub);
        drop(hub);
        let weak = Arc::downgrade(self);
        let resync: RunSseResync = Arc::new(move || {
            let run = weak.upgrade()?;
            let hub = run.hub.lock().unwrap_or_else(|p| p.into_inner());
            (!run.deleted.load(Ordering::SeqCst))
                .then(|| Some((run.status_event(run.snap().status), hub.sse_tx.as_ref()?.subscribe())))
                .flatten()
        });
        RunSseSubscription {
            initial: SseFrame::run(&RunEvent::Status(self.status_event(snap.status))),
            stream: RunSseStream::Frames(rx),
            resync: Some(resync),
        }
    }

    pub(super) fn subscribers(&self) -> usize {
        self.hub.lock().unwrap().receiver_count()
    }
    pub(super) fn ticking(&self) -> bool {
        self.hub.lock().unwrap().ticking
    }

    fn log((level, message): (LogLevel, String)) -> RunEvent {
        RunEvent::Log(LogLine { t: rfc3339(unix_now()), level, message })
    }

    fn msg_start(&self) -> (LogLevel, String) {
        let c = &self.config;
        (
            LogLevel::Info,
            format!(
                "training {} on {}: {} epochs, batch {}, imgsz {}, {} steps/epoch",
                c.arch.as_str(),
                self.device,
                c.epochs,
                c.batch,
                c.imgsz,
                self.spe
            ),
        )
    }

    fn msg_stopping() -> (LogLevel, String) {
        (LogLevel::Warn, "stop requested; finishing the current step".into())
    }

    fn msg_epoch(&self, ep: &Epoch) -> Vec<(LogLevel, String)> {
        let (e, l) = (ep.epoch, &ep.train_loss);
        let mut out = vec![(
            LogLevel::Info,
            format!(
                "epoch {e}/{}  box {:.3}  cls {:.3}  dfl {:.3}  mAP50 {:.3}  mAP50-95 {:.3}",
                self.config.epochs, l.box_, l.cls, l.dfl, ep.val.map50, ep.val.map50_95
            ),
        )];
        if self.curve.best(e).is_some_and(|b| b.epoch == e) {
            out.push((LogLevel::Debug, format!("saved best.folo (mAP50-95 {:.3})", ep.val.map50_95)));
        }
        if e > 0 && e == self.config.epochs.saturating_sub(self.config.augment.close_mosaic) {
            out.push((LogLevel::Info, "closing mosaic augmentation for the final epochs".into()));
        }
        out
    }

    fn msg_end(&self, snap: &Snap) -> Option<(LogLevel, String)> {
        match snap.status {
            RunStatus::Completed => {
                let best = self.curve.best(self.epochs_done(snap));
                Some((
                    LogLevel::Info,
                    format!(
                        "training complete: best epoch {} (mAP50-95 {:.3})",
                        best.map_or(0, |b| b.epoch),
                        best.map_or(0.0, |b| b.map50_95)
                    ),
                ))
            }
            RunStatus::Stopped => {
                Some((LogLevel::Info, format!("stopped at step {}; last checkpoint kept", snap.step)))
            }
            RunStatus::Failed => Some((
                LogLevel::Error,
                format!(
                    "training failed at step {}: {}",
                    snap.step,
                    self.error(snap.status).unwrap_or_default()
                ),
            )),
            _ => None,
        }
    }

    pub(super) fn logs(&self) -> Vec<LogLine> {
        let (snap, per_epoch) = (self.snap(), self.epoch_s());
        let line = |t: f64, (level, message): (LogLevel, String)| LogLine { t: rfc3339(t), level, message };
        let mut out = Vec::new();
        if let Some(started) = snap.started {
            out.push(line(started, self.msg_start()));
            for e in 1..=self.epochs_done(&snap) {
                let ep = self.curve.epoch(e, self.epoch_duration(e));
                out.extend(self.msg_epoch(&ep).into_iter().map(|m| line(started + e as f64 * per_epoch, m)));
            }
        }
        if let Some(t) = snap.stop_requested {
            out.push(line(t, Self::msg_stopping()));
        }
        if let (Some(m), Some(t)) = (self.msg_end(&snap), snap.finished) {
            out.push(line(t, m));
        }
        if let (Some(c), Some(cloud)) = (&self.cloud, self.cloud_at(&snap)) {
            let trained = snap.started.map(|s| s + self.config.epochs as f64 * per_epoch);
            let releasing = snap.stop_requested.or_else(|| trained.map(|t| t + PHASE_S));
            let until = snap.finished.unwrap_or(snap.at);
            for (p, t) in [
                (CloudPhase::Provisioning, Some(snap.created)),
                (CloudPhase::Booting, Some(snap.created + PHASE_S)),
                (CloudPhase::Syncing, Some(snap.created + 2.0 * PHASE_S)),
                (CloudPhase::Training, snap.started),
                (CloudPhase::Collecting, trained.filter(|_| snap.stop_requested.is_none())),
                (CloudPhase::Releasing, releasing),
                (CloudPhase::Released, snap.finished),
            ] {
                if let (Some(t), Some(m)) =
                    (t.filter(|&t| p <= cloud.phase && t <= until), c.phase_line(p, cloud.cost_usd))
                {
                    out.push(line(t, (LogLevel::Info, m)));
                }
            }
        }
        out.extend(self.notes.lock().unwrap().iter().cloned());
        out.sort_by(|a, b| a.t.cmp(&b.t));
        out
    }

    fn diff(&self, prev: &Snap, now: &Snap) -> Vec<RunEvent> {
        let (mut out, mut prev) = (Vec::new(), *prev);
        let status = |s: &Snap| RunEvent::Status(self.status_event(s.status));
        if now.cycle != prev.cycle {
            out.push(Self::log((
                LogLevel::Info,
                "mock run finished its loop; restarting from epoch 1".into(),
            )));
            prev = Snap { status: RunStatus::Queued, step: 0, ..*now };
            out.push(status(&prev));
        }
        let entering =
            now.status != prev.status && !matches!(now.status, RunStatus::Completed | RunStatus::Stopped);
        if now.queue != prev.queue
            && let Some((position, waiting)) = now.queue
        {
            out.push(RunEvent::Queue(QueueEvent { position, waiting }));
        }
        if let (Some(c), Some(before), Some(after)) = (&self.cloud, self.cloud_at(&prev), self.cloud_at(now))
            && before != after
        {
            if before.phase != after.phase
                && let Some(m) = c.phase_line(after.phase, after.cost_usd)
            {
                out.push(Self::log((LogLevel::Info, m)));
            }
            out.push(RunEvent::Cloud(Box::new(after)));
        }
        if entering {
            out.push(status(now));
            match now.status {
                RunStatus::Running => out.push(Self::log(self.msg_start())),
                RunStatus::Stopping => out.push(Self::log(Self::msg_stopping())),
                _ => {}
            }
        }
        if now.step > prev.step {
            out.push(RunEvent::Step(self.curve.step(now.step, now.eta_s.unwrap_or(0.0).round())));
        }
        for e in self.epochs_done(&prev) + 1..=self.epochs_done(now) {
            let ep = self.curve.epoch(e, self.epoch_duration(e));
            out.extend(self.msg_epoch(&ep).into_iter().map(Self::log));
            out.push(RunEvent::Epoch(ep));
        }
        if now.status != prev.status && !entering {
            out.extend(self.msg_end(now).map(Self::log));
            out.push(status(now));
        }
        out
    }
}

async fn ticker(run: Arc<SimRun>, mut last: Snap) {
    let mut interval = tokio::time::interval(TICK);
    interval.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);
    loop {
        interval.tick().await;
        let (sse, tx) = {
            let mut hub = run.hub.lock().unwrap();
            if run.deleted.load(Ordering::SeqCst) || hub.receiver_count() == 0 {
                hub.ticking = false;
                return;
            }
            hub.senders()
        };
        let now = run.snap();
        for ev in run.diff(&last, &now) {
            send_event(sse.as_ref(), tx.as_ref(), ev);
        }
        last = now;
    }
}

pub(super) fn reschedule(queue: &[Arc<SimRun>], now: Instant) {
    let (mut free_at, mut starts) = (now, Vec::new());
    for run in queue {
        let Timeline::Live(c) = &run.timeline else { continue };
        let mut c = c.lock().unwrap();
        let snap = c.snap(&run.curve, now);
        match snap.status {
            RunStatus::Running | RunStatus::Stopping if snap.started.is_some() => {
                free_at = free_at.max(c.ends_at(&run.curve));
                c.queue = None;
            }
            RunStatus::Queued => {
                let start = free_at.max(c.origin + Duration::from_secs_f64(c.min_start.max(0.0)));
                c.queue_s = start.saturating_duration_since(c.origin).as_secs_f64();
                free_at = start + Duration::from_secs_f64(run.curve.epochs as f64 * c.epoch_s);
                starts.push((run.clone(), start));
            }
            _ => c.queue = None,
        }
    }
    let all: Vec<Instant> = starts.iter().map(|s| s.1).collect();
    for (i, (run, _)) in starts.iter().enumerate() {
        if let Timeline::Live(c) = &run.timeline {
            c.lock().unwrap().queue = Some((all[..i].to_vec(), all.clone()));
        }
    }
}

pub(super) fn move_waiting(
    queue: &mut Vec<Arc<SimRun>>,
    id: &str,
    mv: QueueMove,
) -> Option<(usize, usize, usize)> {
    let now = Instant::now();
    reschedule(queue, now);
    let (mut waiting, rest): (Vec<_>, Vec<_>) = queue.drain(..).partition(|r| r.snap().queue.is_some());
    let moved = waiting.iter().position(|r| r.id == id).map(|from| {
        let (to, run) = (mv.target(from, waiting.len()), waiting.remove(from));
        if mv == QueueMove::Start
            && let Timeline::Live(c) = &run.timeline
        {
            let mut c = c.lock().unwrap();
            c.min_start = now.saturating_duration_since(c.origin).as_secs_f64();
        }
        waiting.insert(to, run);
        (from, to, waiting.len())
    });
    queue.extend(rest);
    queue.extend(waiting);
    reschedule(queue, now);
    moved
}
