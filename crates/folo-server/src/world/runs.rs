//! World training runs (`/api/world/runs`): persisted `<data_dir>/world/runs/<id>/`, FIFO queue,
//! single worker thread running [`folo_world::WorldTrainer`], SSE broadcast with lag resync, and
//! rollout filmstrip sample generation.

use std::collections::VecDeque;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Condvar, Mutex, RwLock};
use std::time::{Duration, Instant};

use axum::http::StatusCode;
use folo_api::{
    LogLevel, LogLine, Optimizer, RunStatus, StatusEvent, WorldBestEpoch, WorldEpoch, WorldEvent, WorldRun,
    WorldRunMetrics, WorldRunSamples, WorldSample, WorldStep, WorldTrainConfig,
};
use folo_data::world::{
    Action, ActionSpace, ResizeMode, WorldDataset as DataWorldDataset, psnr, resize_frame,
};
use folo_nn::Module;
use folo_world::{
    FlowObjectiveConfig, RolloutEngine, SampleConfig, WorldActionConfig, WorldModel, WorldModelConfig,
    WorldOptimizerChoice, WorldScale, WorldTrainConfig as EngineTrainConfig, WorldTrainer,
    load_world_weights_from_bytes,
};
use serde::{Deserialize, Serialize};
use tokio::sync::broadcast;

use crate::engine;
use crate::error::{Error, Result};
use crate::index::write_atomic;
use crate::runs::append_line;
use crate::store::{ImageData, SseFrame};
use crate::util::{fnv1a, one_per_id, rfc3339, unique_id, unix_now};

use super::datasets::WorldDatasets;
use super::{
    WorldRunSseResync, WorldRunSseSubscription, default_world_run_name, err_invalid_dataset, err_run_active,
    err_run_not_active, err_run_not_found, parse_solver, render_filmstrip_png, validate_world_train_config,
    world_error,
};

const EVENT_BUFFER: usize = 1024;
const INTERRUPTED: &str = "interrupted";

#[derive(Clone, Debug, Serialize, Deserialize)]
struct WorldRunFile {
    run: WorldRun,
    #[serde(default)]
    dataset_path: String,
}

#[derive(Serialize, Deserialize)]
#[serde(tag = "event", content = "data", rename_all = "lowercase")]
enum MetricRecord {
    Step(WorldStep),
    Epoch(WorldEpoch),
}

struct RunState {
    file: WorldRunFile,
    steps: Vec<WorldStep>,
    epochs: Vec<WorldEpoch>,
    claimed: bool,
    deleted: bool,
}

/// One persisted world training run and its live SSE broadcast channel.
pub struct WorldRunEntry {
    id: String,
    dir: PathBuf,
    state: Mutex<RunState>,
    sse_tx: broadcast::Sender<SseFrame>,
    stop: Arc<AtomicBool>,
}

impl WorldRunEntry {
    fn new(id: String, dir: PathBuf, file: WorldRunFile) -> Self {
        let (sse_tx, _) = broadcast::channel(EVENT_BUFFER);
        let (steps, epochs) = read_metrics_jsonl(&dir.join("metrics.jsonl"));
        Self {
            id,
            dir,
            state: Mutex::new(RunState { file, steps, epochs, claimed: false, deleted: false }),
            sse_tx,
            stop: Arc::new(AtomicBool::new(false)),
        }
    }

    pub(crate) fn dir(&self) -> &Path {
        &self.dir
    }

    pub(crate) fn run(&self) -> WorldRun {
        self.state.lock().unwrap_or_else(|p| p.into_inner()).file.run.clone()
    }

    pub(crate) fn clear_model_id_if(&self, model_id: &str) {
        let mut st = self.state.lock().unwrap_or_else(|p| p.into_inner());
        if st.file.run.model_id.as_deref() == Some(model_id) {
            st.file.run.model_id = None;
            self.persist(&st);
        }
    }

    fn persist(&self, st: &RunState) {
        let path = self.dir.join("run.json");
        if let Ok(bytes) = serde_json::to_vec_pretty(&st.file)
            && let Err(e) = write_atomic(&path, &bytes)
        {
            tracing::warn!("writing {}: {e}", path.display());
        }
    }

    fn broadcast(&self, ev: &WorldEvent) {
        if self.sse_tx.receiver_count() > 0 {
            let _ = self.sse_tx.send(SseFrame::world(ev));
        }
    }

    fn log(&self, level: LogLevel, message: impl Into<String>) {
        let line = LogLine { t: now(), level, message: message.into() };
        if let Ok(text) = serde_json::to_string(&line) {
            append_line(&self.dir.join("log.jsonl"), &text);
        }
        self.broadcast(&WorldEvent::Log(line));
    }

    fn status_event(r: &WorldRun) -> StatusEvent {
        StatusEvent::new(r.status, r.error.clone())
            .with_length(r.epochs, r.steps_per_epoch)
            .with_error_code(r.error_code.clone())
    }

    fn finish(
        &self,
        st: &mut RunState,
        status: RunStatus,
        error: Option<String>,
        error_code: Option<String>,
    ) {
        let r = &mut st.file.run;
        r.status = status;
        r.error = error;
        r.error_code = error_code;
        r.eta_s = None;
        r.queue_position = None;
        if r.finished.is_none() {
            r.finished = Some(now());
        }
        if matches!(status, RunStatus::Completed | RunStatus::Stopped) {
            r.model_id = world_run_model_id_on_disk(&self.id, &self.dir).or(r.model_id.take());
        }
        self.persist(st);
        self.broadcast(&WorldEvent::Status(Self::status_event(&st.file.run)));
    }
}

struct Queue {
    runs: VecDeque<Arc<WorldRunEntry>>,
    shutdown: bool,
}

impl Queue {
    fn position(&self, id: &str) -> Option<u32> {
        self.runs.iter().position(|e| e.id == id).map(|i| i as u32 + 1)
    }
}

/// Manages world training runs, FIFO execution queue, worker thread, and SSE subscriptions.
pub struct WorldRuns {
    dir: PathBuf,
    datasets: Arc<WorldDatasets>,
    list: RwLock<Vec<Arc<WorldRunEntry>>>,
    queue: Mutex<Queue>,
    wake: Condvar,
    active: Mutex<Option<Arc<WorldRunEntry>>>,
    idle: Condvar,
    worker: Mutex<bool>,
    tiny_scale: AtomicBool,
}

impl WorldRuns {
    /// Opens `<data_dir>/world/runs`, marking stale `queued`/`running` runs as `failed` and
    /// `stopping` runs as `stopped`.
    pub fn open(dir: PathBuf, datasets: Arc<WorldDatasets>) -> Arc<Self> {
        let mut list = Vec::new();
        if let Ok(rd) = std::fs::read_dir(&dir) {
            let mut files = Vec::new();
            for entry in rd.flatten() {
                let d = entry.path();
                if !d.is_dir() {
                    continue;
                }
                let path = d.join("run.json");
                let Ok(bytes) = std::fs::read(&path) else { continue };
                match serde_json::from_slice::<WorldRunFile>(&bytes) {
                    Ok(f) => files.push((d, f.run.id.clone(), f)),
                    Err(e) => tracing::warn!("skipping {}: {e}", path.display()),
                }
            }
            for (d, mut file) in one_per_id("world run", files) {
                file.run.queue_position = None;
                let entry = Arc::new(WorldRunEntry::new(file.run.id.clone(), d, file));
                {
                    let mut st = entry.state.lock().unwrap_or_else(|p| p.into_inner());
                    match st.file.run.status {
                        RunStatus::Queued | RunStatus::Running => {
                            entry.finish(
                                &mut st,
                                RunStatus::Failed,
                                Some("the server stopped while the world run was active".into()),
                                Some(INTERRUPTED.to_string()),
                            );
                        }
                        RunStatus::Stopping => {
                            entry.finish(&mut st, RunStatus::Stopped, None, None);
                        }
                        _ => {}
                    }
                }
                list.push(entry);
            }
        }
        Arc::new(Self {
            dir,
            datasets,
            list: RwLock::new(list),
            queue: Mutex::new(Queue { runs: VecDeque::new(), shutdown: false }),
            wake: Condvar::new(),
            active: Mutex::new(None),
            idle: Condvar::new(),
            worker: Mutex::new(false),
            tiny_scale: AtomicBool::new(false),
        })
    }

    pub(crate) fn set_tiny_scale(&self, on: bool) {
        self.tiny_scale.store(on, Ordering::SeqCst);
    }

    pub(crate) fn entries(&self) -> Vec<Arc<WorldRunEntry>> {
        self.list.read().unwrap_or_else(|p| p.into_inner()).clone()
    }

    pub(crate) fn get_entry(&self, id: &str) -> Result<Arc<WorldRunEntry>> {
        self.list
            .read()
            .unwrap_or_else(|p| p.into_inner())
            .iter()
            .find(|e| e.id == id)
            .cloned()
            .ok_or_else(|| err_run_not_found(id))
    }

    /// Lists all world runs, newest first.
    pub fn list(&self) -> Vec<WorldRun> {
        let entries = self.entries();
        let q = self.queue.lock().unwrap_or_else(|p| p.into_inner());
        let mut runs: Vec<WorldRun> = entries
            .into_iter()
            .map(|e| {
                let mut r = e.run();
                r.queue_position = q.position(&r.id);
                r
            })
            .collect();
        runs.sort_by(|a, b| b.created.cmp(&a.created).then_with(|| b.id.cmp(&a.id)));
        runs
    }

    /// Returns one world run by id.
    pub fn get_run(&self, id: &str) -> Result<WorldRun> {
        let e = self.get_entry(id)?;
        let mut r = e.run();
        r.queue_position = self.queue.lock().unwrap_or_else(|p| p.into_inner()).position(&r.id);
        Ok(r)
    }

    /// Validates, persists, and enqueues a new world training run.
    pub fn create(self: &Arc<Self>, mut config: WorldTrainConfig) -> Result<WorldRun> {
        if self.queue.lock().unwrap_or_else(|p| p.into_inner()).shutdown {
            return Err(Error::new(
                StatusCode::SERVICE_UNAVAILABLE,
                "shutting_down",
                "the server is shutting down",
            ));
        }
        validate_world_train_config(&config)?;
        let (ds, loaded) = self.datasets.open_dataset(&config.dataset_id)?;
        if loaded.train.is_empty() {
            return Err(err_invalid_dataset(format!("world dataset '{}' has no training episodes", ds.id)));
        }
        let device = engine::resolve(&config.device)?;
        if config.amp {
            folo_vision::train::amp_available(device).map_err(engine::engine_error)?;
        }
        if config.name.trim().is_empty() {
            config.name = default_world_run_name(&ds.name, config.arch);
        }
        let dev_desc = engine::describe(device);

        let mut list = self.list.write().unwrap_or_else(|p| p.into_inner());
        let seed = fnv1a(config.name.as_bytes()) ^ unix_now().to_bits();
        let id =
            unique_id("wrun", seed, |cand| list.iter().any(|e| e.id == cand) || self.dir.join(cand).exists());
        let dir = self.dir.join(&id);
        std::fs::create_dir_all(&dir).map_err(|e| Error::io(format!("creating {}: {e}", dir.display())))?;

        let run = WorldRun {
            id: id.clone(),
            name: config.name.clone(),
            status: RunStatus::Queued,
            epochs: config.epochs,
            config,
            created: now(),
            started: None,
            finished: None,
            epoch: 0,
            step: 0,
            steps_per_epoch: 0,
            eta_s: None,
            best: None,
            device: dev_desc,
            model_id: None,
            error: None,
            error_code: None,
            queue_position: None,
            dataset_name: Some(ds.name),
        };
        let file = WorldRunFile { run, dataset_path: ds.path };
        let entry = Arc::new(WorldRunEntry::new(id.clone(), dir, file));
        {
            let st = entry.state.lock().unwrap_or_else(|p| p.into_inner());
            entry.persist(&st);
        }
        list.push(entry.clone());
        drop(list);

        let pos = {
            let mut q = self.queue.lock().unwrap_or_else(|p| p.into_inner());
            if q.shutdown {
                let mut st = entry.state.lock().unwrap_or_else(|p| p.into_inner());
                entry.finish(&mut st, RunStatus::Stopped, None, Some(INTERRUPTED.to_string()));
                return Err(Error::new(
                    StatusCode::SERVICE_UNAVAILABLE,
                    "shutting_down",
                    "the server is shutting down",
                ));
            }
            q.runs.push_back(entry.clone());
            q.runs.len() as u32
        };
        entry.log(LogLevel::Info, format!("queued (position {pos})"));
        self.wake.notify_all();
        self.ensure_worker();

        let mut out = entry.run();
        out.queue_position = Some(pos);
        Ok(out)
    }

    fn ensure_worker(self: &Arc<Self>) {
        let mut started = self.worker.lock().unwrap_or_else(|p| p.into_inner());
        if *started {
            return;
        }
        let me = self.clone();
        match std::thread::Builder::new().name("folo-world-runs".into()).spawn(move || me.work()) {
            Ok(_) => *started = true,
            Err(e) => tracing::error!("could not start the world training worker: {e}"),
        }
    }

    fn work(self: Arc<Self>) {
        loop {
            let entry = {
                let mut q = self.queue.lock().unwrap_or_else(|p| p.into_inner());
                let item = loop {
                    if q.shutdown {
                        return;
                    }
                    if let Some(e) = q.runs.pop_front() {
                        break e;
                    }
                    q = self.wake.wait(q).unwrap_or_else(|p| p.into_inner());
                };
                *self.active.lock().unwrap_or_else(|p| p.into_inner()) = Some(item.clone());
                item
            };
            let claimed = {
                let mut st = entry.state.lock().unwrap_or_else(|p| p.into_inner());
                if st.file.run.status == RunStatus::Queued && !st.deleted && !st.claimed {
                    st.claimed = true;
                    true
                } else {
                    false
                }
            };
            if claimed {
                self.execute_run(&entry);
            }
            *self.active.lock().unwrap_or_else(|p| p.into_inner()) = None;
            self.idle.notify_all();
        }
    }

    fn execute_run(&self, entry: &Arc<WorldRunEntry>) {
        let ran = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| self.train_inner(entry)));
        let mut st = entry.state.lock().unwrap_or_else(|p| p.into_inner());
        st.claimed = false;
        match ran {
            Ok(Ok(stopped)) => {
                let status = if stopped { RunStatus::Stopped } else { RunStatus::Completed };
                entry.finish(&mut st, status, None, None);
            }
            Ok(Err(err)) => {
                let msg = err.body.message.clone();
                let code = Some(err.body.code.clone());
                entry.finish(&mut st, RunStatus::Failed, Some(msg.clone()), code);
                drop(st);
                entry.log(LogLevel::Error, msg);
            }
            Err(_) => {
                let msg = "world trainer panicked (a bug)".to_string();
                entry.finish(&mut st, RunStatus::Failed, Some(msg.clone()), Some("internal".into()));
                drop(st);
                entry.log(LogLevel::Error, msg);
            }
        }
    }

    fn train_inner(&self, entry: &Arc<WorldRunEntry>) -> Result<bool> {
        let cfg = {
            let mut st = entry.state.lock().unwrap_or_else(|p| p.into_inner());
            if entry.stop.load(Ordering::Acquire) {
                return Ok(true);
            }
            st.file.run.status = RunStatus::Running;
            st.file.run.started = Some(now());
            st.file.run.queue_position = None;
            entry.persist(&st);
            entry.broadcast(&WorldEvent::Status(WorldRunEntry::status_event(&st.file.run)));
            st.file.run.config.clone()
        };

        let (_, loaded) = self.datasets.open_dataset(&cfg.dataset_id)?;
        let device = engine::resolve(&cfg.device)?;
        if cfg.amp {
            folo_vision::train::amp_available(device).map_err(engine::engine_error)?;
        }
        let scale = if self.tiny_scale.load(Ordering::Acquire) {
            WorldScale::TinyTest
        } else {
            WorldScale::from_arch(cfg.arch).map_err(world_error)?
        };
        let solver = parse_solver(cfg.solver)?;
        let action_cfg =
            WorldActionConfig::from_action_space(&loaded.manifest.action_space).map_err(world_error)?;
        let ctx_len = cfg.context_frames as usize;
        let model_cfg = WorldModelConfig::new(scale, [cfg.imgsz, cfg.imgsz], ctx_len, action_cfg)
            .with_reward_done(cfg.predict_reward || cfg.predict_done);
        let sample_cfg = SampleConfig::new(solver, cfg.denoise_steps as usize);

        let train_ds: Arc<dyn DataWorldDataset> = Arc::new(loaded.train.clone());
        let max_val_len = (0..loaded.val.len()).map(|i| loaded.val.episode_len(i)).max().unwrap_or(0);
        let val_horizon = (cfg.rollout_horizon as usize).min(max_val_len.saturating_sub(ctx_len));
        let val_split_arc: Option<Arc<folo_data::world::WorldSplitDataset>> =
            (val_horizon >= 1 && !loaded.val.is_empty()).then(|| Arc::new(loaded.val.clone()));
        let val_ds: Option<Arc<dyn DataWorldDataset>> =
            val_split_arc.clone().map(|v| v as Arc<dyn DataWorldDataset>);

        let optimizer = match cfg.optimizer {
            Optimizer::Musgd => WorldOptimizerChoice::MuSgd,
            _ => WorldOptimizerChoice::AdamW,
        };
        let eval_every =
            if val_ds.is_some() { if cfg.epochs <= 10 { 1 } else { (cfg.epochs / 10).max(1) } } else { 0 };
        let engine_cfg = EngineTrainConfig {
            model: model_cfg,
            flow: FlowObjectiveConfig::default(),
            sample: sample_cfg,
            optimizer,
            epochs: cfg.epochs,
            batch_size: cfg.batch as usize,
            lr0: cfg.lr0 as f64,
            amp: cfg.amp,
            seed: cfg.seed,
            device,
            eval_every,
            eval_episodes: loaded.val.len().clamp(1, 2),
            eval_horizon: val_horizon.max(1),
            loader_workers: 0,
            save_dir: Some(entry.dir.clone()),
            ..EngineTrainConfig::default()
        };

        entry.log(
            LogLevel::Info,
            format!(
                "starting world training: {} ({}, {} epochs, batch {}, {}px, {})",
                cfg.name,
                scale.as_str(),
                cfg.epochs,
                cfg.batch,
                cfg.imgsz,
                device
            ),
        );

        let entry_cb = entry.clone();
        let val_for_samples = val_split_arc.clone();
        let total_epochs = cfg.epochs;
        let run_seed = cfg.seed;
        let mut trainer = WorldTrainer::new(engine_cfg, train_ds, val_ds)
            .map_err(world_error)?
            .with_stop_flag(entry.stop.clone())
            .with_event_callback(move |ev| {
                handle_trainer_event(
                    &entry_cb,
                    ev,
                    val_for_samples.as_deref(),
                    sample_cfg,
                    val_horizon,
                    total_epochs,
                    run_seed,
                    device,
                );
            });

        let summary = trainer.train().map_err(world_error)?;
        if !device.is_cpu() {
            engine::release_gpu_memory(device);
        }
        entry.log(
            LogLevel::Info,
            if summary.stopped {
                format!("stopped after {} epoch(s)", summary.epochs_completed)
            } else {
                format!(
                    "completed {} epoch(s) ({} steps, final loss {:.4})",
                    summary.epochs_completed, summary.steps_completed, summary.final_train_loss.total
                )
            },
        );
        Ok(summary.stopped)
    }

    /// Requests a stop on a queued or running world run (`409 world_run_not_active` if finished).
    pub fn stop(&self, id: &str) -> Result<WorldRun> {
        let e = self.get_entry(id)?;
        let mut st = e.state.lock().unwrap_or_else(|p| p.into_inner());
        if st.deleted {
            return Err(err_run_not_found(id));
        }
        match st.file.run.status {
            RunStatus::Queued if !st.claimed => {
                self.queue.lock().unwrap_or_else(|p| p.into_inner()).runs.retain(|x| x.id != id);
                e.finish(&mut st, RunStatus::Stopped, None, None);
                let out = st.file.run.clone();
                drop(st);
                e.log(LogLevel::Info, "stopped before training started");
                Ok(out)
            }
            RunStatus::Queued | RunStatus::Running => {
                e.stop.store(true, Ordering::Release);
                st.file.run.status = RunStatus::Stopping;
                e.persist(&st);
                e.broadcast(&WorldEvent::Status(WorldRunEntry::status_event(&st.file.run)));
                let out = st.file.run.clone();
                drop(st);
                e.log(LogLevel::Info, "stop requested; stopping after current batch");
                Ok(out)
            }
            RunStatus::Stopping => Ok(st.file.run.clone()),
            s => {
                let s_name = serde_json::to_value(s)
                    .ok()
                    .and_then(|v| v.as_str().map(String::from))
                    .unwrap_or_default();
                Err(err_run_not_active(id, &s_name))
            }
        }
    }

    /// Deletes a finished world run and its folder (`409 world_run_active` while queued/running/stopping).
    pub fn delete(&self, id: &str) -> Result<()> {
        let e = self.get_entry(id)?;
        {
            let mut st = e.state.lock().unwrap_or_else(|p| p.into_inner());
            if st.deleted {
                return Err(err_run_not_found(id));
            }
            if st.file.run.status.is_active() || st.claimed {
                return Err(err_run_active(id));
            }
            st.deleted = true;
        }
        self.list.write().unwrap_or_else(|p| p.into_inner()).retain(|x| x.id != id);
        let _ = std::fs::remove_dir_all(&e.dir);
        Ok(())
    }

    /// Returns step and epoch metric history of a world run.
    pub fn metrics(&self, id: &str) -> Result<WorldRunMetrics> {
        let e = self.get_entry(id)?;
        let st = e.state.lock().unwrap_or_else(|p| p.into_inner());
        if st.deleted {
            return Err(err_run_not_found(id));
        }
        Ok(WorldRunMetrics { steps: st.steps.clone(), epochs: st.epochs.clone() })
    }

    /// Returns rollout filmstrip samples for `epoch` (or the latest epoch with samples).
    pub fn samples(&self, id: &str, epoch: Option<u32>) -> Result<WorldRunSamples> {
        let e = self.get_entry(id)?;
        let samples_dir = e.dir.join("samples");
        let target_epoch = match epoch {
            Some(ep) => ep,
            None => latest_sample_epoch(&samples_dir).ok_or_else(|| {
                Error::new(
                    StatusCode::NOT_FOUND,
                    "epoch_not_available",
                    format!("world run '{id}' has no validation samples yet"),
                )
            })?,
        };
        let path = samples_dir.join(format!("epoch_{target_epoch:03}.json"));
        let bytes = std::fs::read(&path).map_err(|_| {
            Error::new(
                StatusCode::NOT_FOUND,
                "epoch_not_available",
                format!("world run '{id}' has no samples for epoch {target_epoch}"),
            )
        })?;
        serde_json::from_slice(&bytes)
            .map_err(|err| Error::internal(format!("reading {}: {err}", path.display())))
    }

    /// Serves a rendered rollout filmstrip PNG (`samples/{sample_id}.png`).
    pub fn sample_png(&self, id: &str, sample_id: &str) -> Result<ImageData> {
        let e = self.get_entry(id)?;
        if sample_id.is_empty()
            || !sample_id.bytes().all(|b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'-'))
        {
            return Err(Error::new(
                StatusCode::NOT_FOUND,
                "epoch_not_available",
                format!("sample '{sample_id}' does not exist"),
            ));
        }
        let path = e.dir.join("samples").join(format!("{sample_id}.png"));
        let bytes = std::fs::read(&path).map_err(|_| {
            Error::new(
                StatusCode::NOT_FOUND,
                "epoch_not_available",
                format!("sample '{sample_id}' does not exist for world run '{id}'"),
            )
        })?;
        Ok(ImageData { content_type: "image/png", bytes, immutable: true })
    }

    /// Subscribes to a world run's live SSE events with an atomic initial `status` snapshot and lag resync.
    pub fn subscribe_sse(&self, id: &str) -> Result<WorldRunSseSubscription> {
        let e = self.get_entry(id)?;
        let (initial, stream) = {
            let st = e.state.lock().unwrap_or_else(|p| p.into_inner());
            if st.deleted {
                return Err(err_run_not_found(id));
            }
            let rx = e.sse_tx.subscribe();
            let snap = SseFrame::world(&WorldEvent::Status(WorldRunEntry::status_event(&st.file.run)));
            (snap, rx)
        };
        let weak = Arc::downgrade(&e);
        let resync: WorldRunSseResync = Arc::new(move || {
            let entry = weak.upgrade()?;
            let st = entry.state.lock().unwrap_or_else(|p| p.into_inner());
            if st.deleted {
                return None;
            }
            Some((WorldRunEntry::status_event(&st.file.run), entry.sse_tx.subscribe()))
        });
        Ok(WorldRunSseSubscription { initial, stream, resync: Some(resync) })
    }

    /// Stops queued and active world runs cleanly on shutdown.
    pub fn shutdown(&self, wait: Option<Duration>) {
        let queued: Vec<_> = {
            let mut q = self.queue.lock().unwrap_or_else(|p| p.into_inner());
            q.shutdown = true;
            q.runs.drain(..).collect()
        };
        self.wake.notify_all();
        for e in queued {
            let mut st = e.state.lock().unwrap_or_else(|p| p.into_inner());
            if st.file.run.status == RunStatus::Queued && !st.deleted {
                e.finish(&mut st, RunStatus::Stopped, None, Some(INTERRUPTED.to_string()));
            }
        }
        let active = self.active.lock().unwrap_or_else(|p| p.into_inner()).clone();
        if let Some(e) = active {
            e.stop.store(true, Ordering::Release);
        }
        if let Some(wait) = wait {
            let t0 = Instant::now();
            let mut a = self.active.lock().unwrap_or_else(|p| p.into_inner());
            while a.is_some() && t0.elapsed() < wait {
                a = self.idle.wait_timeout(a, Duration::from_millis(50)).unwrap_or_else(|p| p.into_inner()).0;
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn handle_trainer_event(
    entry: &Arc<WorldRunEntry>,
    ev: WorldEvent,
    val_ds: Option<&folo_data::world::WorldSplitDataset>,
    sample_cfg: SampleConfig,
    val_horizon: usize,
    total_epochs: u32,
    run_seed: u64,
    device: folo_core::Device,
) {
    let mut epoch_for_sample: Option<u32> = None;
    {
        let mut st = entry.state.lock().unwrap_or_else(|p| p.into_inner());
        match &ev {
            WorldEvent::Step(s) => {
                let r = &mut st.file.run;
                r.epoch = s.epoch;
                r.step = s.step;
                if s.steps_per_epoch > 0 {
                    r.steps_per_epoch = s.steps_per_epoch;
                }
                r.eta_s = Some(s.eta_s);
                st.steps.push(*s);
                if let Ok(line) = serde_json::to_string(&MetricRecord::Step(*s)) {
                    append_line(&entry.dir.join("metrics.jsonl"), &line);
                }
            }
            WorldEvent::Epoch(e) => {
                let r = &mut st.file.run;
                r.epoch = e.epoch;
                let better = match (r.best, e.val_psnr_1step) {
                    (None, _) => true,
                    (Some(b), Some(p)) => b.val_psnr_1step.is_none_or(|bp| p > bp),
                    (Some(_), None) => false,
                };
                if better {
                    r.best = Some(WorldBestEpoch {
                        epoch: e.epoch,
                        val_psnr_1step: e.val_psnr_1step,
                        val_ssim_1step: e.val_ssim_1step,
                        acs_acc: e.acs_acc,
                    });
                }
                st.epochs.push(e.clone());
                if let Ok(line) = serde_json::to_string(&MetricRecord::Epoch(e.clone())) {
                    append_line(&entry.dir.join("metrics.jsonl"), &line);
                }
                entry.persist(&st);
                if val_ds.is_some() && (e.val_psnr_1step.is_some() || e.epoch == total_epochs) {
                    epoch_for_sample = Some(e.epoch);
                }
            }
            _ => {}
        }
    }
    entry.broadcast(&ev);

    if let Some(ep) = epoch_for_sample
        && let Some(vds) = val_ds
        && let Err(err) = generate_epoch_sample(entry, vds, ep, sample_cfg, val_horizon, run_seed, device)
    {
        tracing::warn!("generating world sample for {} epoch {ep}: {err}", entry.id);
    }
}

fn generate_epoch_sample(
    entry: &Arc<WorldRunEntry>,
    val_ds: &folo_data::world::WorldSplitDataset,
    epoch: u32,
    sample_cfg: SampleConfig,
    val_horizon: usize,
    run_seed: u64,
    device: folo_core::Device,
) -> Result<()> {
    let wdir = entry.dir.join("weights");
    let weights_path = if wdir.join("best.folo").is_file() {
        wdir.join("best.folo")
    } else if wdir.join("last.folo").is_file() {
        wdir.join("last.folo")
    } else {
        return Ok(());
    };
    let bytes = std::fs::read(&weights_path)
        .map_err(|e| Error::io(format!("reading {}: {e}", weights_path.display())))?;
    let (mut model, _meta) = load_world_weights_from_bytes(bytes).map_err(world_error)?;
    if !device.is_cpu() {
        model.to_device(device).map_err(engine::nn_error)?;
    }
    let ctx_len = model.config().context_len;
    let target_size = model.config().image_size;
    let horizon = val_horizon.clamp(1, 4);

    let Some(ep_idx) = (0..val_ds.len()).find(|&i| val_ds.episode_len(i) >= ctx_len + horizon) else {
        return Ok(());
    };
    let mut ctx_frames = Vec::with_capacity(ctx_len);
    for k in 0..ctx_len {
        let img = val_ds.get_frame(ep_idx, k).map_err(|e| Error::internal(e.to_string()))?;
        ctx_frames.push(fit_img(img, target_size));
    }
    let trans = val_ds.get_transitions(ep_idx).map_err(|e| Error::internal(e.to_string()))?;
    let space = val_ds.action_space();

    let mut engine = RolloutEngine::new(model, sample_cfg, run_seed ^ epoch as u64).map_err(world_error)?;
    engine.reset_frames(&ctx_frames, Some(run_seed ^ epoch as u64)).map_err(world_error)?;

    let mut gt_frames = Vec::with_capacity(horizon);
    let mut pred_frames = Vec::with_capacity(horizon);
    let mut psnr_per_step = Vec::with_capacity(horizon);
    for step_i in 0..horizon {
        let t_idx = ctx_len - 1 + step_i;
        let act = match space {
            ActionSpace::Discrete { .. } => Action::Discrete(trans.actions_discrete[t_idx]),
            ActionSpace::Continuous { dim, .. } => {
                Action::Continuous(trans.actions_continuous[t_idx * dim..(t_idx + 1) * dim].to_vec())
            }
        };
        let gt = fit_img(
            val_ds.get_frame(ep_idx, ctx_len + step_i).map_err(|e| Error::internal(e.to_string()))?,
            target_size,
        );
        let out = engine.step(&act).map_err(world_error)?;
        let pred = out.frame_image().map_err(world_error)?;
        let p = psnr(&pred, &gt).ok().filter(|v| v.is_finite()).map(|v| v as f32);
        psnr_per_step.push(p);
        gt_frames.push(gt);
        pred_frames.push(pred);
    }

    let png = render_filmstrip_png(&gt_frames, &pred_frames)?;
    let sample_id = format!("ep{epoch}_s0");
    let samples_dir = entry.dir.join("samples");
    write_atomic(&samples_dir.join(format!("{sample_id}.png")), &png)
        .map_err(|e| Error::io(format!("writing sample png: {e}")))?;

    let sample = WorldSample {
        epoch,
        sample_id: sample_id.clone(),
        episode_id: val_ds.episode_id(ep_idx).to_string(),
        start_frame: ctx_len as u32,
        horizon: horizon as u32,
        psnr_per_step,
        filmstrip_url: format!("/api/world/runs/{}/samples/{sample_id}.png", entry.id),
    };
    let manifest = WorldRunSamples { epoch, samples: vec![sample.clone()] };
    let json_bytes = serde_json::to_vec_pretty(&manifest)
        .map_err(|e| Error::internal(format!("serializing world samples: {e}")))?;
    write_atomic(&samples_dir.join(format!("epoch_{epoch:03}.json")), &json_bytes)
        .map_err(|e| Error::io(format!("writing sample manifest: {e}")))?;
    entry.broadcast(&WorldEvent::Sample(sample));
    Ok(())
}

fn fit_img(img: folo_data::Image, size: [u32; 2]) -> folo_data::Image {
    if [img.width, img.height] == size { img } else { resize_frame(&img, size, ResizeMode::default()) }
}

fn read_metrics_jsonl(path: &Path) -> (Vec<WorldStep>, Vec<WorldEpoch>) {
    let Ok(text) = std::fs::read_to_string(path) else {
        return (Vec::new(), Vec::new());
    };
    let mut steps = Vec::new();
    let mut epochs = Vec::new();
    for line in text.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        if let Ok(rec) = serde_json::from_str::<MetricRecord>(trimmed) {
            match rec {
                MetricRecord::Step(s) => steps.push(s),
                MetricRecord::Epoch(e) => epochs.push(e),
            }
        }
    }
    (steps, epochs)
}

fn latest_sample_epoch(dir: &Path) -> Option<u32> {
    let rd = std::fs::read_dir(dir).ok()?;
    rd.flatten()
        .filter_map(|e| {
            let name = e.file_name();
            let s = name.to_str()?;
            let num = s.strip_prefix("epoch_")?.strip_suffix(".json")?;
            num.parse::<u32>().ok()
        })
        .max()
}

/// Returns `wm_<suffix>` for a world run's `best.folo`, or `wm_<suffix>-last` for `last.folo`.
pub fn world_run_model_id(run_id: &str, last: bool) -> String {
    let suffix = run_id.strip_prefix("wrun_").unwrap_or(run_id);
    if last { format!("wm_{suffix}-last") } else { format!("wm_{suffix}") }
}

pub(crate) fn world_run_model_id_on_disk(run_id: &str, dir: &Path) -> Option<String> {
    let w = dir.join("weights");
    if w.join("best.folo").is_file() {
        Some(world_run_model_id(run_id, false))
    } else if w.join("last.folo").is_file() {
        Some(world_run_model_id(run_id, true))
    } else {
        None
    }
}

fn now() -> String {
    rfc3339(unix_now())
}
