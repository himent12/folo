//! Persisted RL training runs (`/api/rl/runs`): FIFO queue, background worker thread, stop handling,
//! metric persistence, and live SSE broadcast with atomic lag resync.

use std::collections::HashSet;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, RwLock};
use std::time::Duration;

use folo_api::{
    RlBaseModelKind, RlEnvEvalEvent, RlEnvScore, RlEvent, RlPhaseEvent, RlRun, RlRunConfig, RlRunDone,
    RlRunIteration, RlRunMetrics, RlRunPhase, RlRunStatus, RlTransferSummary, RunFailed, StatusEvent,
};
use folo_data::world::ActionSpace;
use folo_omni::{inspect_omni_actor_critic_meta, inspect_omni_meta};
use folo_world::inspect_world_meta;
use tokio::sync::broadcast;

use crate::engine;
use crate::error::{Error, Result};
use crate::index::write_atomic;
use crate::runs::{TrainingQueue, now, run_files};
use crate::store::{SseFrame, check_run_name};
use crate::util::{fnv1a, unique_id, unix_now};

use super::base_models::ResolvedBaseModel;
use super::envs::RlEnvs;
use super::policies::{PolicyPin, RlPolicies};
use super::train_exec::{EVAL_EPISODES_PER_ENV, execute_rl_run, round_omni_dim};
use super::{
    RlRunSseResync, RlRunSseSubscription, err_invalid_config, err_run_active, err_run_not_active,
    err_run_not_found, rl_status_to_run_status, to_data_action_space,
};

const EVENT_BUFFER: usize = 1024;
/// Maximum number of environments allowed in a single RL training run.
pub const MAX_RL_RUN_ENVS: usize = 12;
/// Maximum aggregate RGB replay frame bytes preflighted across all environments in one RL run (256 MiB).
pub const MAX_RL_REPLAY_BYTES: u64 = 256 * 1024 * 1024;

struct RunState {
    run: RlRun,
    iterations: Vec<RlRunIteration>,
    claimed: bool,
    deleted: bool,
    pin: Option<PolicyPin>,
}

impl RunState {
    fn update_return(&mut self, mean: f32) {
        if mean.is_finite() {
            self.run.mean_return = Some(mean);
            self.run.best_return = Some(self.run.best_return.map_or(mean, |best| best.max(mean)));
        }
    }

    fn metrics(&self, id: &str) -> RlRunMetrics {
        RlRunMetrics {
            run_id: id.to_string(),
            iterations: self.iterations.clone(),
            env_scores: self.run.env_scores.clone(),
        }
    }
}

/// One persisted RL training run and its live SSE broadcast channel.
pub struct RlRunEntry {
    id: String,
    dir: PathBuf,
    state: Mutex<RunState>,
    sse_tx: broadcast::Sender<SseFrame>,
    stop: Arc<AtomicBool>,
}

impl RlRunEntry {
    fn new(
        id: String,
        dir: PathBuf,
        run: RlRun,
        iterations: Vec<RlRunIteration>,
        pin: Option<PolicyPin>,
    ) -> Self {
        let (sse_tx, _) = broadcast::channel(EVENT_BUFFER);
        Self {
            id,
            dir,
            state: Mutex::new(RunState { run, iterations, claimed: false, deleted: false, pin }),
            sse_tx,
            stop: Arc::new(AtomicBool::new(false)),
        }
    }

    fn lock(&self) -> MutexGuard<'_, RunState> {
        self.state.lock().unwrap_or_else(|p| p.into_inner())
    }

    fn lock_live(&self) -> Result<MutexGuard<'_, RunState>> {
        let st = self.lock();
        if st.deleted { Err(err_run_not_found(&self.id)) } else { Ok(st) }
    }

    pub(crate) fn id(&self) -> &str {
        &self.id
    }

    pub(crate) fn dir(&self) -> &Path {
        &self.dir
    }

    pub(crate) fn stop_flag(&self) -> Arc<AtomicBool> {
        self.stop.clone()
    }

    pub(crate) fn stop_requested(&self) -> bool {
        self.stop.load(Ordering::Acquire)
    }

    pub(crate) fn run(&self) -> RlRun {
        self.lock().run.clone()
    }

    pub(crate) fn mark_running(&self) {
        let ev = {
            let mut st = self.lock();
            st.run.status = RlRunStatus::Running;
            st.run.started.get_or_insert_with(now);
            self.persist_run(&st);
            Self::status_event(&st.run)
        };
        self.broadcast(&RlEvent::Status(ev));
    }

    pub(crate) fn set_phase(
        &self,
        phase: RlRunPhase,
        detail: Option<String>,
        transfer: Option<RlTransferSummary>,
    ) {
        let ev = {
            let mut st = self.lock();
            st.run.phase = phase;
            st.run.phase_detail = detail.clone();
            if let Some(ref t) = transfer {
                st.run.transfer = Some(t.clone());
            }
            self.persist_run(&st);
            RlPhaseEvent { phase, detail, transfer }
        };
        self.broadcast(&RlEvent::Phase(ev));
    }

    pub(crate) fn record_iteration(&self, iter: RlRunIteration) {
        {
            let mut st = self.lock();
            st.run.iteration = iter.iteration;
            st.update_return(iter.mean_return);
            st.iterations.push(iter);
            self.persist_metrics(&st);
            self.persist_run(&st);
        }
        self.broadcast(&RlEvent::Iteration(iter));
    }

    pub(crate) fn record_env_eval(&self, iteration: u32, scores: Vec<RlEnvScore>) {
        {
            let mut st = self.lock();
            if !scores.is_empty() {
                let sum: f64 = scores.iter().map(|s| f64::from(s.mean_return)).sum();
                st.update_return((sum / scores.len() as f64) as f32);
            }
            st.run.env_scores = scores.clone();
            self.persist_metrics(&st);
            self.persist_run(&st);
        }
        self.broadcast(&RlEvent::EnvEval(RlEnvEvalEvent { iteration, scores }));
    }

    pub(crate) fn finish_done(&self, policy_id: Option<String>) {
        let mut st = self.lock();
        st.run.policy_id = policy_id.clone();
        let done = RlRunDone { mean_return: st.run.mean_return, best_return: st.run.best_return, policy_id };
        self.finish(st, RlRunStatus::Done, RlRunPhase::Done, RlEvent::Done(done), |_| ());
    }

    pub(crate) fn finish_failed(&self, error: String) {
        let mut st = self.lock();
        st.run.error = Some(error.clone());
        self.finish(
            st,
            RlRunStatus::Failed,
            RlRunPhase::Failed,
            RlEvent::Failed(RunFailed { error }),
            |_| (),
        );
    }

    pub(crate) fn finish_stopped(&self) {
        self.stop_locked(self.lock(), |_| ());
    }

    fn stop_locked<T>(&self, st: MutexGuard<'_, RunState>, snapshot: impl FnOnce(&RlRun) -> T) -> T {
        self.finish(st, RlRunStatus::Stopped, RlRunPhase::Stopped, RlEvent::Stopped, snapshot)
    }

    /// Persist and snapshot under the run lock, release the policy pin outside it,
    /// then publish the terminal event before the final status.
    fn finish<T>(
        &self,
        mut st: MutexGuard<'_, RunState>,
        status: RlRunStatus,
        phase: RlRunPhase,
        event: RlEvent,
        snapshot: impl FnOnce(&RlRun) -> T,
    ) -> T {
        st.claimed = false;
        st.run.status = status;
        st.run.phase = phase;
        st.run.phase_detail = if status == RlRunStatus::Failed { st.run.error.clone() } else { None };
        st.run.finished.get_or_insert_with(now);
        let pin = st.pin.take();
        self.persist_run(&st);
        let status = Self::status_event(&st.run);
        let out = snapshot(&st.run);
        drop(st);
        drop(pin);
        self.broadcast(&event);
        self.broadcast(&RlEvent::Status(status));
        out
    }

    fn status_event(r: &RlRun) -> StatusEvent {
        StatusEvent::new(rl_status_to_run_status(r.status), r.error.clone())
    }

    fn broadcast(&self, ev: &RlEvent) {
        if self.sse_tx.receiver_count() > 0 {
            let _ = self.sse_tx.send(SseFrame::rl(ev));
        }
    }

    fn persist_run_checked(&self, st: &RunState) -> Result<()> {
        let path = self.dir.join("run.json");
        crate::util::write_pretty(&path, &st.run)
    }

    fn persist_run(&self, st: &RunState) {
        if let Err(e) = self.persist_run_checked(st) {
            tracing::warn!("{e}");
        }
    }

    fn persist_metrics(&self, st: &RunState) {
        let path = self.dir.join("metrics.json");
        let metrics = st.metrics(&self.id);
        if let Ok(bytes) = serde_json::to_vec_pretty(&metrics)
            && let Err(e) = write_atomic(&path, &bytes)
        {
            tracing::warn!("writing {}: {e}", path.display());
        }
    }
}

struct QueuedRlRun {
    entry: Arc<RlRunEntry>,
    base: ResolvedBaseModel,
}

/// Manages RL training runs, FIFO queue, worker thread, and SSE subscriptions.
pub struct RlRuns {
    dir: PathBuf,
    envs: Arc<RlEnvs>,
    policies: Arc<RlPolicies>,
    default_device: RwLock<String>,
    list: RwLock<Vec<Arc<RlRunEntry>>>,
    queue: TrainingQueue<QueuedRlRun, RlRunEntry>,
}

impl RlRuns {
    /// Opens `<data_dir>/rl/runs`, recovering any interrupted runs from a prior process.
    pub fn open(dir: PathBuf, envs: Arc<RlEnvs>, policies: Arc<RlPolicies>) -> Arc<Self> {
        let mut list = Vec::new();
        for (d, mut run) in run_files(&dir, "rl run", |r: &RlRun| &r.id) {
            let metrics: Option<RlRunMetrics> =
                std::fs::read(d.join("metrics.json")).ok().and_then(|b| serde_json::from_slice(&b).ok());
            let iterations = metrics.map(|m| m.iterations).unwrap_or_default();
            let interrupted = !run.status.is_terminal();
            if interrupted {
                run.status = RlRunStatus::Failed;
                run.phase = RlRunPhase::Failed;
                run.error = Some("the server stopped while the RL run was active".into());
                run.finished.get_or_insert_with(now);
            }
            let entry = Arc::new(RlRunEntry::new(run.id.clone(), d, run, iterations, None));
            if interrupted {
                let st = entry.lock();
                entry.persist_run(&st);
            }
            list.push(entry);
        }
        Arc::new(Self {
            dir,
            envs,
            policies,
            default_device: RwLock::new("auto".into()),
            list: RwLock::new(list),
            queue: TrainingQueue::new(),
        })
    }

    pub(crate) fn set_default_device(&self, device: &str) {
        *self.default_device.write().unwrap_or_else(|p| p.into_inner()) = device.to_string();
    }

    /// Lists all RL runs, newest first.
    pub fn list(&self) -> Vec<RlRun> {
        let mut runs: Vec<RlRun> =
            self.list.read().unwrap_or_else(|p| p.into_inner()).iter().map(|e| e.run()).collect();
        runs.sort_by(|a, b| b.created.cmp(&a.created).then_with(|| b.id.cmp(&a.id)));
        runs
    }

    fn get_entry(&self, id: &str) -> Result<Arc<RlRunEntry>> {
        self.list
            .read()
            .unwrap_or_else(|p| p.into_inner())
            .iter()
            .find(|e| e.id == id)
            .cloned()
            .ok_or_else(|| err_run_not_found(id))
    }

    /// Returns one RL run by id.
    pub fn get_run(&self, id: &str) -> Result<RlRun> {
        let e = self.get_entry(id)?;
        let st = e.lock_live()?;
        Ok(st.run.clone())
    }

    /// Validates, persists, and enqueues a new RL training run.
    pub fn create(
        self: &Arc<Self>,
        base: ResolvedBaseModel,
        mut config: RlRunConfig,
        store_default_device: &str,
    ) -> Result<RlRun> {
        self.queue.lock().check_open()?;
        if config.device.trim().is_empty() || config.device == "auto" {
            let def = self.default_device.read().unwrap_or_else(|p| p.into_inner()).clone();
            if def != "auto" {
                config.device = def;
            } else if store_default_device != "auto" {
                config.device = store_default_device.to_string();
            }
        }
        validate_rl_run_config(&config)?;

        let device = engine::resolve(&config.device)?;
        if config.amp {
            folo_vision::train::amp_available(device).map_err(engine::engine_error)?;
        }

        // Validate all selected environments exist and share an identical full ActionSpace.
        let mut envs = Vec::with_capacity(config.env_ids.len());
        let mut shared_space = None;
        for env_id in &config.env_ids {
            let env = self.envs.get(env_id)?;
            let data_space = to_data_action_space(&env.action_space)?;
            if let Some(ref first) = shared_space {
                if first != &data_space {
                    return Err(err_invalid_config(format!(
                        "all selected environments must share the same action space ('{env_id}' differs from '{}')",
                        config.env_ids[0]
                    )));
                }
            } else {
                shared_space = Some(data_space);
            }
            envs.push(env);
        }
        let env_space = shared_space.expect("env_ids validated non-empty");
        if let Some(ref base_sp) = base.model.action_space {
            let base_data_sp = to_data_action_space(base_sp)?;
            if base_data_sp != env_space {
                return Err(err_invalid_config(format!(
                    "base model '{}' action space ({base_data_sp:?}) does not match selected environment action space ({env_space:?})",
                    base.model.id
                )));
            }
        }
        if base.model.kind == RlBaseModelKind::World
            && let Ok(wmeta) = inspect_world_meta(&base.path)
            && wmeta.model.latent_space
        {
            return Err(err_invalid_config(
                "latent world models require an Omni checkpoint + VAE; register a pixel world model or an Omni model + VAE",
            ));
        }

        // Pin server-managed source policies before checking files on disk so a concurrent delete
        // cannot remove the `.folo` policy or its owned `.omni.folo` backbone while queued or running.
        let policy_pin = base.source_policy_id.as_deref().map(|pid| self.policies.pin(pid)).transpose()?;

        if base.model.kind == RlBaseModelKind::OmniRl {
            base.checked_parent_omni()?;
            if config.ranked
                && matches!(env_space, ActionSpace::Discrete { ref names } if names.len() >= 2)
                && let Ok(ac_meta) = inspect_omni_actor_critic_meta(&base.path)
                && !ac_meta.config.use_q_critic
            {
                return Err(err_invalid_config(format!(
                    "RL policy '{}' was trained without a Q critic (use_q_critic=false) and cannot be resumed with ranked=true on a discrete action space",
                    base.model.id
                ))
                .hint("set ranked=false when continuing from this policy, or start a new run with ranked=true"));
            }
        }

        // Preflight aggregate retained replay RAM across initial, Dyna online, and evaluation
        // episodes using the shared collection step limit and actual codec `f32` frame layout.
        let (target_op_res, target_channels) = target_replay_frame_spec(&base, envs[0].resolution);
        let total_eps = planned_episodes_per_env(&config);
        let mut total_replay_bytes: u64 = 0;
        let mut max_budget_res = [0u32; 2];
        for env in &envs {
            let budget_res =
                [env.resolution[0].max(target_op_res[0]), env.resolution[1].max(target_op_res[1])];
            max_budget_res = [max_budget_res[0].max(budget_res[0]), max_budget_res[1].max(budget_res[1])];
            let acc = total_eps
                .and_then(|eps| {
                    env_replay_bytes(eps, env.max_steps, env.resolution, target_op_res, target_channels)
                })
                .and_then(|b| total_replay_bytes.checked_add(b));
            match acc {
                Some(sum) if sum <= MAX_RL_REPLAY_BYTES => total_replay_bytes = sum,
                _ => {
                    return Err(err_invalid_config(format!(
                        "estimated replay frame buffer exceeds the {} MiB limit ({} env(s), {} total episode(s)/env at up to {}x{})",
                        MAX_RL_REPLAY_BYTES / (1024 * 1024),
                        config.env_ids.len(),
                        total_eps.unwrap_or(u32::MAX),
                        max_budget_res[0],
                        max_budget_res[1],
                    ))
                    .hint(
                        "reduce episodes_per_env or dyna_rounds, select fewer environments, or use lower-resolution models/environments",
                    ));
                }
            }
        }
        let env_names: Vec<String> = envs.into_iter().map(|e| e.name).collect();

        let run_name = match config.name.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
            Some(n) => {
                check_run_name(n)?;
                n.to_string()
            }
            None => default_rl_run_name(&base.model.name, config.preset.as_str()),
        };
        config.name = Some(run_name.clone());

        self.queue.ensure_worker(self, "folo-rl-runs", "RL", Self::work)?;

        let out = {
            let mut list = self.list.write().unwrap_or_else(|p| p.into_inner());
            let seed = fnv1a(run_name.as_bytes()) ^ unix_now().to_bits();
            let id = unique_id("rlrun", seed, |cand| {
                list.iter().any(|e| e.id == cand) || self.dir.join(cand).exists()
            });
            let dir = self.dir.join(&id);
            std::fs::create_dir_all(&dir)
                .map_err(|e| Error::io(format!("creating {}: {e}", dir.display())))?;

            let run = RlRun {
                id: id.clone(),
                name: run_name,
                status: RlRunStatus::Queued,
                phase: RlRunPhase::Queued,
                phase_detail: None,
                base_model_id: base.model.id.clone(),
                base_model_kind: base.model.kind,
                base_model_name: base.model.name.clone(),
                env_ids: config.env_ids.clone(),
                env_names,
                total_iterations: config.iterations,
                config,
                transfer: None,
                iteration: 0,
                mean_return: None,
                best_return: None,
                env_scores: Vec::new(),
                policy_id: None,
                error: None,
                created: now(),
                started: None,
                finished: None,
            };
            let entry = Arc::new(RlRunEntry::new(id, dir.clone(), run, Vec::new(), policy_pin));
            let res = (|| -> Result<RlRun> {
                let st = entry.lock();
                entry.persist_run_checked(&st)?;
                let mut q = self.queue.lock();
                q.check_open()?;
                q.runs.push_back(QueuedRlRun { entry: entry.clone(), base });
                Ok(st.run.clone())
            })();
            match res {
                Ok(run) => {
                    list.push(entry);
                    run
                }
                Err(e) => {
                    let _ = std::fs::remove_dir_all(&dir);
                    return Err(e);
                }
            }
        };

        self.queue.notify();
        Ok(out)
    }

    /// Requests a stop on a queued or running RL run.
    pub fn stop(&self, id: &str) -> Result<RlRun> {
        let e = self.get_entry(id)?;
        let st = e.lock_live()?;
        match st.run.status {
            RlRunStatus::Queued if !st.claimed => {
                self.queue.lock().runs.retain(|x| x.entry.id != id);
                Ok(e.stop_locked(st, Clone::clone))
            }
            RlRunStatus::Queued | RlRunStatus::Running => {
                e.stop.store(true, Ordering::Release);
                Ok(st.run.clone())
            }
            s => Err(err_run_not_active(id, s.as_str())),
        }
    }

    /// Deletes a finished RL run (`409 run_active` while active).
    pub fn delete(&self, id: &str) -> Result<()> {
        let e = self.get_entry(id)?;
        {
            let mut st = e.lock_live()?;
            if !st.run.status.is_terminal() || st.claimed {
                return Err(err_run_active(id));
            }
            if let Err(err) = std::fs::remove_dir_all(&e.dir)
                && err.kind() != std::io::ErrorKind::NotFound
            {
                return Err(Error::io(format!("removing {}: {err}", e.dir.display())));
            }
            st.deleted = true;
        }
        self.list.write().unwrap_or_else(|p| p.into_inner()).retain(|x| x.id != id);
        Ok(())
    }

    /// Returns per-iteration metric history and latest per-env evaluation scores.
    pub fn metrics(&self, id: &str) -> Result<RlRunMetrics> {
        let e = self.get_entry(id)?;
        let st = e.lock_live()?;
        Ok(st.metrics(id))
    }

    /// Subscribes to an RL run's live SSE events with an initial status frame and atomic lag resync.
    pub fn subscribe_sse(&self, id: &str) -> Result<RlRunSseSubscription> {
        let e = self.get_entry(id)?;
        let (initial, stream) = {
            let st = e.lock_live()?;
            let stream = e.sse_tx.subscribe();
            (SseFrame::rl(&RlEvent::Status(RlRunEntry::status_event(&st.run))), stream)
        };
        let weak = Arc::downgrade(&e);
        let resync: RlRunSseResync = Arc::new(move || {
            let entry = weak.upgrade()?;
            let st = entry.lock();
            (!st.deleted).then(|| {
                let stream = entry.sse_tx.subscribe();
                (RlRunEntry::status_event(&st.run), stream)
            })
        });
        Ok(RlRunSseSubscription { initial, stream, resync: Some(resync) })
    }

    /// Stops queued and active RL runs cleanly on shutdown.
    pub fn shutdown(&self, wait: Option<Duration>) {
        for item in self.queue.close() {
            let e = item.entry;
            let st = e.lock();
            if st.run.status == RlRunStatus::Queued && !st.deleted {
                e.stop_locked(st, |_| ());
            }
        }
        self.queue.stop_active(|e| e.stop.store(true, Ordering::Release));
        for e in self.list.read().unwrap_or_else(|p| p.into_inner()).iter() {
            if !e.run().status.is_terminal() {
                e.stop.store(true, Ordering::Release);
            }
        }
        self.queue.wait_idle(wait);
    }

    fn work(self: Arc<Self>) {
        while let Some(item) = self.queue.next(|item| &item.entry) {
            let claimed = {
                let mut st = item.entry.lock();
                if st.run.status == RlRunStatus::Queued && !st.deleted && !st.claimed {
                    st.claimed = true;
                    true
                } else {
                    false
                }
            };
            if claimed {
                let ran = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    execute_rl_run(&item.entry, &item.base, &self.envs, &self.policies)
                }));
                match ran {
                    Ok(Ok(Some(policy_id))) => item.entry.finish_done(Some(policy_id)),
                    Ok(Ok(None)) => item.entry.finish_stopped(),
                    Ok(Err(err)) => item.entry.finish_failed(err.body.message),
                    Err(_) => item.entry.finish_failed("RL trainer panicked (internal error)".into()),
                }
            }
            self.queue.finish();
        }
    }
}

/// Target operating frame layout `([op_w, op_h], channels)` that `OmniRlTrainer` retains in `f32`.
pub(crate) fn target_replay_frame_spec(base: &ResolvedBaseModel, first_env_res: [u32; 2]) -> ([u32; 2], u32) {
    let rounded = |size: [u32; 2]| (size.map(|d| round_omni_dim(d) as u32), 3);
    let path = match base.model.kind {
        RlBaseModelKind::Omni => Some(base.path.as_path()),
        RlBaseModelKind::OmniRl => base.parent_omni_path.as_deref(),
        RlBaseModelKind::World => {
            let size = inspect_world_meta(&base.path).map_or(base.model.resolution, |m| m.model.image_size);
            return rounded(size);
        }
        RlBaseModelKind::Detect => return rounded(first_env_res),
    };
    path.and_then(|p| inspect_omni_meta(p).ok())
        .map(|m| (m.model.operating_size().map(|d| d as u32), m.model.latent_channels as u32))
        .unwrap_or((base.model.resolution, 3))
}

/// Total episodes stored per environment across initial collection, Dyna online rounds, and evaluation.
pub(crate) fn planned_episodes_per_env(config: &RlRunConfig) -> Option<u32> {
    let dyna = config.dyna_rounds.min(config.iterations).saturating_sub(1);
    config.episodes_per_env.checked_add(dyna)?.checked_add(EVAL_EPISODES_PER_ENV as u32)
}

/// Computes the worst-case retained replay frame byte footprint for one environment using checked
/// arithmetic: `total_episodes * (effective_collect_steps(max_steps) + 1) * max(f32_codec_bytes, u8_rgb_bytes)`.
pub(crate) fn env_replay_bytes(
    total_episodes: u32,
    max_steps: u32,
    env_resolution: [u32; 2],
    target_op_resolution: [u32; 2],
    target_channels: u32,
) -> Option<u64> {
    let steps = super::train_exec::effective_collect_steps(max_steps);
    let frames = u64::from(steps).checked_add(1)?;
    let retained_frame = u64::from(target_op_resolution[0])
        .checked_mul(u64::from(target_op_resolution[1]))?
        .checked_mul(u64::from(target_channels))?
        .checked_mul(std::mem::size_of::<f32>() as u64)?;
    let capture_frame = u64::from(env_resolution[0].max(target_op_resolution[0]))
        .checked_mul(u64::from(env_resolution[1].max(target_op_resolution[1])))?
        .checked_mul(3)?;
    let frame_bytes = retained_frame.max(capture_frame);
    u64::from(total_episodes).checked_mul(frames)?.checked_mul(frame_bytes)
}

/// Validates static numeric bounds of an [`RlRunConfig`].
pub fn validate_rl_run_config(c: &RlRunConfig) -> Result<()> {
    if c.base_model_id.trim().is_empty() {
        return Err(err_invalid_config("base_model_id: must not be empty"));
    }
    if c.env_ids.is_empty() {
        return Err(err_invalid_config("env_ids: must contain at least one environment id"));
    }
    if c.env_ids.len() > MAX_RL_RUN_ENVS {
        return Err(err_invalid_config(format!(
            "env_ids: at most {MAX_RL_RUN_ENVS} environments allowed per run, got {}",
            c.env_ids.len()
        )));
    }
    let mut seen_envs = HashSet::with_capacity(c.env_ids.len());
    for env_id in &c.env_ids {
        if !seen_envs.insert(env_id.as_str()) {
            return Err(err_invalid_config(format!("duplicate env_id '{env_id}'")));
        }
    }
    let checks = [
        ((1..=10_000).contains(&c.iterations), "iterations", "must be in 1..=10000"),
        ((1..=500).contains(&c.episodes_per_env), "episodes_per_env", "must be in 1..=500"),
        ((1..=100).contains(&c.dyna_rounds), "dyna_rounds", "must be in 1..=100"),
        ((1..=64).contains(&c.horizon), "horizon", "must be in 1..=64"),
        ((1..=512).contains(&c.batch_size), "batch_size", "must be in 1..=512"),
        ((0..=100).contains(&c.adapt_epochs), "adapt_epochs", "must be in 0..=100"),
    ];
    for (ok, field, why) in checks {
        if !ok {
            return Err(err_invalid_config(format!("{field}: {why}")));
        }
    }
    let gpu_ord = c.device.strip_prefix("gpu:").and_then(|n| n.parse::<u32>().ok());
    if !c.device.is_empty() && c.device != "auto" && c.device != "cpu" && gpu_ord.is_none() {
        return Err(err_invalid_config("device: must be `auto`, `cpu`, or `gpu:<n>`"));
    }
    Ok(())
}

fn default_rl_run_name(base_name: &str, preset: &str) -> String {
    let suffix = format!("rl-{preset}");
    let room = crate::store::MAX_RUN_NAME_CHARS.saturating_sub(suffix.chars().count() + 1);
    let base: String = base_name.chars().take(room).collect();
    format!("{}-{suffix}", base.trim_end())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn base_cfg(env_ids: Vec<String>) -> RlRunConfig {
        RlRunConfig {
            name: None,
            base_model_id: "omni:om_1".into(),
            env_ids,
            preset: folo_api::RlPreset::Fast,
            iterations: 2,
            episodes_per_env: 2,
            dyna_rounds: 1,
            horizon: 2,
            batch_size: 4,
            adapt_epochs: 0,
            device: "cpu".into(),
            amp: false,
            ranked: false,
            seed: 42,
            objectives: Vec::new(),
        }
    }

    #[test]
    fn validate_config_rejects_duplicate_and_excess_env_ids() {
        let dup = validate_rl_run_config(&base_cfg(vec!["builtin:arena".into(), "builtin:arena".into()]))
            .unwrap_err();
        assert_eq!(dup.body.code, "invalid_config");
        assert!(dup.body.message.contains("duplicate env_id"), "{}", dup.body.message);

        let too_many =
            validate_rl_run_config(&base_cfg((0..=MAX_RL_RUN_ENVS).map(|i| format!("rlenv_{i}")).collect()))
                .unwrap_err();
        assert_eq!(too_many.body.code, "invalid_config");
        assert!(too_many.body.message.contains("at most 12"), "{}", too_many.body.message);
    }

    #[test]
    fn env_replay_bytes_uses_checked_arithmetic_f32_layout_and_collect_step_cap() {
        // 128-step env is capped at MAX_COLLECT_STEPS (64) -> 65 frames, f32 pixel layout (3 * 4 = 12 B/px).
        assert_eq!(env_replay_bytes(2, 128, [64, 64], [64, 64], 3), Some(2 * 65 * 64 * 64 * 3 * 4));
        // A 2048-step env shares the same 64-step collection cap and is not falsely rejected.
        assert_eq!(env_replay_bytes(2, 2048, [64, 64], [64, 64], 3), Some(2 * 65 * 64 * 64 * 3 * 4));
        assert_eq!(env_replay_bytes(u32::MAX, u32::MAX, [u32::MAX, u32::MAX], [u32::MAX, u32::MAX], 3), None);

        // 128x128 pixel Omni with 1 initial + 77 Dyna + 2 eval = 80 episodes exceeds 256 MiB in f32 (~975 MiB).
        let mut dyna_cfg = base_cfg(vec!["builtin:arena".into()]);
        dyna_cfg.episodes_per_env = 1;
        dyna_cfg.dyna_rounds = 78;
        dyna_cfg.iterations = 78;
        assert_eq!(planned_episodes_per_env(&dyna_cfg), Some(80));
        assert!(env_replay_bytes(80, 64, [128, 128], [128, 128], 3).unwrap() > MAX_RL_REPLAY_BYTES);
    }
}
