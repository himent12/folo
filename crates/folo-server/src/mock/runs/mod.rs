//! Simulated training runs: deterministic metric curves, a timeline (fixed for finished runs, wall-clock driven for
//! live ones) and an event ticker that feeds SSE subscribers.
//!
//! Files: `curve` (metric curves by step and epoch), `clock` (wall-clock timeline), `events` (logs, diffs, ticker),
//! `queue` (shared training slot) and `tests`.

mod clock;
mod curve;
mod events;
mod queue;

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use folo_api::{
    Arch, CloudInstance, LogLevel, LogLine, Model, ModelMetrics, ModelPrecision, ModelSource, ResolvedTrain,
    Run, RunCloud, RunEvent, RunMetrics, RunStatus, StatusEvent, Step, TrainConfig, TrainedWith,
};
use tokio::sync::broadcast;

use super::cloud::SimCloud;
use super::{model_bytes, r2};
use crate::store::{
    AutoBatchOptions, RunSseResync, RunSseStream, RunSseSubscription, SseFrame, Subscription,
};
use crate::util::{noise, rfc3339, unix_now};

use events::ticker;
pub use queue::{move_waiting, reschedule};

const STOP_S: f64 = 1.5;
/// Tick of the live event pump.
pub const TICK: Duration = Duration::from_millis(100);

/// Per-architecture constants: (params, GFLOPs, train imgs/s at 640 on the mock GPU, inference ms at 640).
pub fn arch_spec(arch: Arch) -> (u64, f64, f32, f64) {
    match arch {
        Arch::N => (2_620_000, 6.5, 410.0, 3.1),
        Arch::S => (9_410_000, 21.5, 265.0, 5.4),
        Arch::M => (20_050_000, 68.0, 132.0, 10.8),
        Arch::L => (25_310_000, 86.9, 88.0, 16.2),
        Arch::X => (56_870_000, 194.9, 46.0, 26.0),
    }
}

/// Per-architecture constants for a canonical architecture name (`folo-*` or compact `folo2-*`).
pub fn arch_spec_name(arch_name: &str, fallback: Arch) -> (u64, f64, f32, f64) {
    match arch_name {
        "folo2-n" => (1_980_992, 5.43, 440.0, 2.7),
        "folo2-s" => (7_179_024, 18.20, 290.0, 4.7),
        "folo2-m" => (18_159_872, 48.46, 155.0, 8.9),
        "folo2-l" => (25_059_616, 83.32, 92.0, 15.6),
        "folo2-x" => (47_235_760, 135.57, 56.0, 21.5),
        _ => arch_spec(fallback),
    }
}

pub(super) fn r3(v: f32) -> f32 {
    (v * 1000.0).round() / 1000.0
}

pub(super) fn r4(v: f32) -> f32 {
    (v * 10_000.0).round() / 10_000.0
}

/// Deterministic metric curves of one run.
#[derive(Clone, Debug)]
pub struct Curve {
    seed: u64,
    pub quality: f32,
    nc: usize,
    epochs: u32,
    spe: u64,
    lr0: f32,
    ips: f32,
    batch: u32,
    close_mosaic: u32,
}

/// A point-in-time view of a run's timeline.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Snap {
    pub status: RunStatus,
    pub step: u64,
    pub created: f64,
    pub started: Option<f64>,
    pub finished: Option<f64>,
    pub eta_s: Option<f64>,
    pub cycle: u64,
    pub stop_requested: Option<f64>,
    pub queue: Option<(u32, u32)>,
    pub at: f64,
}

/// Wall-clock driven timeline of a live run.
#[derive(Debug)]
pub struct LiveClock {
    origin: Instant,
    origin_wall: f64,
    pub epoch_s: f64,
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

/// How a run's state evolves.
#[derive(Debug)]
pub enum Timeline {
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

    fn broadcast(&self, ev: RunEvent) {
        if let Some(sse) = &self.sse_tx
            && sse.receiver_count() > 0
        {
            let _ = sse.send(SseFrame::run(&ev));
        }
        if let Some(tx) = &self.tx
            && tx.receiver_count() > 0
        {
            let _ = tx.send(ev);
        }
    }
}

/// A simulated run.
pub struct SimRun {
    pub id: String,
    pub config: TrainConfig,
    pub classes: Vec<String>,
    pub spe: u64,
    pub curve: Curve,
    pub device: String,
    pub model_id: Option<String>,
    pub user: bool,
    resolved: Option<ResolvedTrain>,
    timeline: Timeline,
    hub: Mutex<Hub>,
    deleted: AtomicBool,
    notes: Mutex<Vec<LogLine>>,
    cloud: Option<SimCloud>,
    pub auto_batch: AutoBatchOptions,
    pub arch_override: Option<String>,
}

const LOST: &str = "the instance was terminated by hand before the run ended; the weights copied so far stay \
                    (resume the run to continue from them)";

impl SimRun {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        id: String,
        config: TrainConfig,
        classes: Vec<String>,
        spe: u64,
        curve: Curve,
        device: String,
        model_id: Option<String>,
        user: bool,
        timeline: Timeline,
    ) -> SimRun {
        SimRun {
            id,
            config,
            classes,
            spe,
            curve,
            device,
            model_id,
            user,
            resolved: None,
            timeline,
            hub: Mutex::default(),
            deleted: AtomicBool::new(false),
            notes: Mutex::default(),
            cloud: None,
            auto_batch: AutoBatchOptions::default(),
            arch_override: None,
        }
    }

    pub fn with_auto_batch(mut self, auto_batch: AutoBatchOptions) -> SimRun {
        self.auto_batch = auto_batch;
        self
    }

    pub fn with_arch_override(mut self, arch_override: Option<String>) -> SimRun {
        self.arch_override = arch_override;
        self
    }

    pub fn with_cloud(mut self, cloud: SimCloud) -> SimRun {
        self.cloud = Some(cloud);
        self
    }

    pub fn cloud(&self) -> Option<&SimCloud> {
        self.cloud.as_ref()
    }

    pub(super) fn epoch_s(&self) -> f64 {
        match &self.timeline {
            Timeline::Static { .. } => self.curve.real_epoch_s(),
            Timeline::Live(c) => c.lock().unwrap().epoch_s,
        }
    }

    pub fn cloud_at(&self, snap: &Snap) -> Option<RunCloud> {
        let c = self.cloud.as_ref()?;
        let epoch_s = self.epoch_s();
        let trained = snap.started.map(|s| s + self.config.epochs as f64 * epoch_s);
        Some(c.at(snap, trained, epoch_s, self.epochs_done(snap)))
    }

    pub fn instance(&self) -> Option<CloudInstance> {
        let snap = self.snap();
        let cloud = self.cloud_at(&snap)?;
        self.cloud.as_ref().map(|c| c.instance(&self.id, &snap, &cloud))
    }

    pub fn lose(&self) -> bool {
        let alive = self.instance().is_some_and(|i| i.status.is_alive());
        if alive && let Timeline::Live(c) = &self.timeline {
            let mut c = c.lock().unwrap();
            c.lost_at = Some(Instant::now().saturating_duration_since(c.origin).as_secs_f64());
        }
        alive
    }

    pub fn note(&self, level: LogLevel, message: String) {
        let line = LogLine { t: rfc3339(unix_now()), level, message };
        self.notes.lock().unwrap().push(line.clone());
        self.hub.lock().unwrap().broadcast(RunEvent::Log(line));
    }

    pub fn resolved_for(mut self, train_images: u64) -> SimRun {
        let mut cfg =
            folo_vision::TrainConfig::from_api_with_arch(&self.config, self.arch_override.as_deref())
                .expect("mock configs are known");
        cfg.transfer = self.config.weights.is_some();
        self.resolved = Some(cfg.resolved_train(train_images as usize, self.classes.len()));
        self
    }

    pub fn snap(&self) -> Snap {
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
        let lost = matches!(self.timeline, Timeline::Live(_));
        self.error(status).map(|_| if lost { "cloud_instance_lost" } else { "training_failed" }.into())
    }

    fn epoch_duration(&self, e: u32) -> f64 {
        r2(self.epoch_s() * (1.0 + 0.02 * noise(&[self.curve.seed, e as u64, 50]) as f64))
    }

    fn eta_at(&self, step: u64) -> f64 {
        let left = self.curve.total_steps().saturating_sub(step) as f64 / self.spe as f64;
        (left * self.epoch_s()).round()
    }

    pub fn epochs_done(&self, snap: &Snap) -> u32 {
        (snap.step / self.spe) as u32
    }

    pub fn current_model(&self, snap: &Snap) -> Option<String> {
        let saved = match snap.status {
            RunStatus::Completed => true,
            RunStatus::Stopped => self.epochs_done(snap) >= 1,
            _ => false,
        };
        if self.user && !saved { None } else { self.model_id.clone() }
    }

    /// Builds the [`Model`] checkpoint record (and canonical architecture name) for this run at `snap`.
    pub fn build_model(
        &self,
        id: String,
        name: String,
        classes: Vec<String>,
        snap: &Snap,
    ) -> (Model, String) {
        let best = self.curve.best(self.epochs_done(snap)).map_or(1, |b| b.epoch);
        let val = self.curve.val(best);
        let arch_name = self.arch_override.clone().unwrap_or_else(|| self.config.arch.as_str().to_string());
        let (params, flops_640, ..) = arch_spec_name(&arch_name, self.config.arch);
        let flops_g = r2(flops_640 * (self.config.imgsz as f64 / 640.0).powi(2));
        let model = Model {
            id,
            name,
            arch: self.config.arch,
            imgsz: self.config.imgsz,
            classes,
            params,
            flops_g,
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

    pub fn to_api(&self) -> Run {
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

    pub fn metrics(&self) -> RunMetrics {
        let snap = self.snap();
        let steps: Vec<Step> = (1..=snap.step).map(|s| self.curve.step(s, self.eta_at(s))).collect();
        let epochs =
            (1..=self.epochs_done(&snap)).map(|e| self.curve.epoch(e, self.epoch_duration(e))).collect();
        RunMetrics { steps, epochs }
    }

    pub fn is_active(&self) -> bool {
        self.snap().status.is_active()
    }

    pub fn stop(&self) -> bool {
        let Timeline::Live(c) = &self.timeline else { return false };
        let mut c = c.lock().unwrap();
        let now = Instant::now();
        let snap = c.snap(&self.curve, now);
        if !matches!(snap.status, RunStatus::Queued | RunStatus::Running) {
            return snap.status == RunStatus::Stopping;
        }
        c.stop_at = Some(now.saturating_duration_since(c.origin).as_secs_f64());
        true
    }

    pub fn pass_time(&self, d: Duration) {
        if let Timeline::Live(c) = &self.timeline {
            c.lock().unwrap().pass(d);
        }
    }

    pub fn delete(&self) {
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

    pub fn subscribe(self: &Arc<Self>) -> Subscription {
        let mut hub = self.hub.lock().unwrap();
        let events = hub.tx.get_or_insert_with(|| broadcast::channel(256).0).subscribe();
        let snap = self.ensure_ticker(&mut hub);
        drop(hub);
        Subscription { initial: self.status_event(snap.status), events }
    }

    pub fn subscribe_sse(self: &Arc<Self>) -> RunSseSubscription {
        let mut hub = self.hub.lock().unwrap();
        let rx = hub.sse_tx.get_or_insert_with(|| broadcast::channel(256).0).subscribe();
        let snap = self.ensure_ticker(&mut hub);
        drop(hub);
        let weak = Arc::downgrade(self);
        let resync: RunSseResync = Arc::new(move || {
            let run = weak.upgrade()?;
            let hub = run.hub.lock().unwrap_or_else(|p| p.into_inner());
            if run.deleted.load(Ordering::SeqCst) {
                return None;
            }
            Some((run.status_event(run.snap().status), hub.sse_tx.as_ref()?.subscribe()))
        });
        RunSseSubscription {
            initial: SseFrame::run(&RunEvent::Status(self.status_event(snap.status))),
            stream: RunSseStream::Frames(rx),
            resync: Some(resync),
        }
    }

    pub fn subscribers(&self) -> usize {
        self.hub.lock().unwrap().receiver_count()
    }

    pub fn ticking(&self) -> bool {
        self.hub.lock().unwrap().ticking
    }
}

#[cfg(test)]
mod tests;
