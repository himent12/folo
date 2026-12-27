//! Interactive world sessions (`/api/world/sessions`): bounded concurrent session pool with
//! upfront RAII slot reservation, idle TTL eviction, stepping, reset to original initializer,
//! per-session bounded PNG frame cache with live-frame preservation, and non-mutating
//! counterfactual branching rollouts via [`RolloutEngine::fork_state`] / [`RolloutEngine::restore_state`].

use std::collections::{HashMap, VecDeque};
use std::path::PathBuf;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use axum::http::StatusCode;
use base64::Engine as _;
use base64::engine::general_purpose::STANDARD as BASE64;
use folo_api::{
    CreateWorldSession, WorldAction, WorldActionSpace, WorldArch, WorldOdeSolver, WorldResetRequest,
    WorldRolloutBranch, WorldRolloutRequest, WorldRolloutResponse, WorldSession, WorldSessionInit,
    WorldStepFormat, WorldStepFrame, WorldStepRequest, WorldStepResponse,
};
use folo_data::Image;
use folo_data::world::{
    Action, ActionSpace, DoneFlag, EnvConfig, ResizeMode, WorldDataset as DataWorldDataset, create_env,
    resize_frame,
};
use folo_nn::Module;
use folo_world::{
    FlowWorldModel, LatentFlowWorldModel, RolloutEngine, RolloutState, RolloutStep, SampleConfig,
    WORLD_VAE_TASK, WorldModel, WorldModelConfig, load_world_weights_from_bytes,
};
use image::ImageDecoder as _;

use crate::engine;
use crate::error::{Error, Result};
use crate::store::ImageData;
use crate::util::{fnv1a, lock_m, rfc3339, unique_id, unix_now};

use super::datasets::WorldDatasets;
use super::envs::canonical_env;
use super::models::{
    WorldModels, WorldWeightsKind, fallback_action_space, is_regular_file, load_latent_world_model,
    read_model_bytes,
};
use super::runs::{WorldRuns, world_run_model_id};
use super::{
    action_space_to_api, action_space_to_data, encode_png, err_episode_not_found, err_invalid_config,
    err_run_not_found, err_session_limit, err_session_not_found, parse_solver, scale_to_arch,
    validate_action, world_error,
};

/// Maximum concurrent interactive world sessions per server.
pub const MAX_WORLD_SESSIONS: usize = 16;
/// Idle timeout before an unused session is evicted automatically.
pub const SESSION_IDLE_TTL: Duration = Duration::from_secs(30 * 60);
/// Maximum cached PNG frames kept per session (`>= MAX_ROLLOUT_TOTAL_STEPS`).
pub const SESSION_FRAME_CACHE: usize = 320;
/// Maximum decoded byte size for `WorldSessionInit::FrameBase64`.
pub const MAX_FRAME_BASE64_BYTES: usize = 4 * 1024 * 1024;
/// Maximum PNG width or height accepted by `WorldSessionInit::FrameBase64`.
pub const MAX_INIT_PNG_DIM: u32 = 4096;
/// Maximum decompressed decode allocation accepted by `WorldSessionInit::FrameBase64` (32 MiB).
pub const MAX_INIT_PNG_ALLOC: u64 = 32 * 1024 * 1024;
/// Maximum consecutive steps per `POST /api/world/sessions/{id}/step`.
pub const MAX_STEP_REPEAT: u32 = 64;
/// Maximum branches per `POST /api/world/sessions/{id}/rollout`.
pub const MAX_ROLLOUT_BRANCHES: usize = 16;
/// Maximum steps in any single branch of a rollout.
pub const MAX_ROLLOUT_STEPS_PER_BRANCH: usize = 64;
/// Maximum total actions across all branches in a single rollout request.
pub const MAX_ROLLOUT_TOTAL_STEPS: usize = 256;

// --- Shared session pool, frame cache, and rollout helpers (reused by `mock::world::sessions`) ---

pub(crate) trait SessionActivity {
    fn touch(&mut self) -> Instant;
    fn last_used(&self) -> Instant;
}

/// Metadata and frame cache shared by real and mock interactive world sessions.
pub(crate) struct SessionHeader {
    pub id: String,
    pub model_id: String,
    pub arch: WorldArch,
    pub size: [u32; 2],
    pub memory_channels: u32,
    pub latent_space: bool,
    pub action_space: WorldActionSpace,
    pub data_action_space: ActionSpace,
    pub predict_reward: bool,
    pub predict_done: bool,
    pub created: String,
    pub original_init: WorldSessionInit,
    pub original_seed: u64,
    pub frames: SessionFrames,
    pub last_used: Instant,
}

impl SessionHeader {
    /// Build the public session snapshot for this step and sampler.
    pub(crate) fn to_api(
        &self,
        step: u64,
        denoise_steps: u32,
        solver: WorldOdeSolver,
        format: WorldStepFormat,
    ) -> WorldSession {
        WorldSession {
            id: self.id.clone(),
            model_id: self.model_id.clone(),
            arch: self.arch,
            resolution: self.size[0].max(self.size[1]),
            action_space: self.action_space.clone(),
            denoise_steps,
            solver,
            step,
            created: self.created.clone(),
            frame: self.frames.current_frame(&self.id, self.size, step, format),
            width: Some(self.size[0]),
            height: Some(self.size[1]),
            memory_channels: self.memory_channels,
            latent_space: self.latent_space,
        }
    }

    /// Borrow the current session settings for an imagined rollout.
    pub(crate) fn rollout_spec(&self, start_step: u64, format: WorldStepFormat) -> RolloutSpec<'_> {
        RolloutSpec {
            session_id: &self.id,
            size: self.size,
            start_step,
            start_seq: self.frames.seq,
            format,
            predict_reward: self.predict_reward,
            predict_done: self.predict_done,
        }
    }

    /// Record the latest step and format its image for the response.
    pub(crate) fn finish_step(
        &mut self,
        step: u64,
        png: Vec<u8>,
        format: WorldStepFormat,
        reward: Option<f32>,
        done: Option<bool>,
        latency_ms: f64,
    ) -> WorldStepResponse {
        let key = self.frames.push_current(png.clone());
        let frame = format_session_frame(&self.id, self.size, step, &key, &png, format);
        WorldStepResponse { session_id: self.id.clone(), step, frame, reward, done, latency_ms }
    }

    /// Finish a rollout response and publish staged frames for URL output.
    pub(crate) fn finish_rollout(
        &mut self,
        start_step: u64,
        format: WorldStepFormat,
        (branches, next_seq, staged): RolloutBatch,
        started: Instant,
    ) -> WorldRolloutResponse {
        if format == WorldStepFormat::Url {
            self.frames.commit_staged(next_seq, staged);
        }
        WorldRolloutResponse {
            session_id: self.id.clone(),
            start_step,
            branches,
            latency_ms: started.elapsed().as_secs_f64() * 1e3,
        }
    }

    /// Resolve the reset context, seed and output settings.
    pub(crate) fn reset_target(&self, req: WorldResetRequest) -> (WorldSessionInit, u64, WorldStepFormat) {
        (
            req.init.unwrap_or_else(|| self.original_init.clone()),
            req.seed.unwrap_or(self.original_seed),
            req.format,
        )
    }
}

/// Treat termination and truncation as the end of an episode.
pub(crate) fn is_terminal_done(d: DoneFlag) -> bool {
    matches!(d, DoneFlag::Terminated | DoneFlag::Truncated)
}

struct PoolInner<S> {
    sessions: HashMap<String, Arc<Mutex<S>>>,
    reserved: usize,
}

pub(crate) struct SlotGuard<'a, S> {
    pool: &'a Mutex<PoolInner<S>>,
    committed: bool,
}

impl<S> Drop for SlotGuard<'_, S> {
    fn drop(&mut self) {
        if !self.committed {
            let mut p = lock_m(self.pool);
            p.reserved = p.reserved.saturating_sub(1);
        }
    }
}

pub(crate) struct BoundedSessionPool<S> {
    inner: Mutex<PoolInner<S>>,
    max_sessions: usize,
    idle_ttl: Duration,
}

impl<S: SessionActivity> BoundedSessionPool<S> {
    pub(crate) fn new(max_sessions: usize, idle_ttl: Duration) -> Self {
        Self {
            inner: Mutex::new(PoolInner { sessions: HashMap::new(), reserved: 0 }),
            max_sessions,
            idle_ttl,
        }
    }

    pub(crate) fn reserve(&self) -> Result<SlotGuard<'_, S>> {
        let mut pool = lock_m(&self.inner);
        evict_expired(&mut pool.sessions, self.idle_ttl);
        if pool.sessions.len() + pool.reserved >= self.max_sessions {
            return Err(err_session_limit(self.max_sessions));
        }
        pool.reserved += 1;
        Ok(SlotGuard { pool: &self.inner, committed: false })
    }

    pub(crate) fn commit<R>(
        &self,
        mut slot: SlotGuard<'_, S>,
        seed_key: &str,
        build: impl FnOnce(String) -> (S, R),
    ) -> R {
        let mut pool = lock_m(&self.inner);
        let id = unique_id("ws", fnv1a(seed_key.as_bytes()) ^ unix_now().to_bits(), |c| {
            pool.sessions.contains_key(c)
        });
        let (session, out) = build(id.clone());
        pool.sessions.insert(id, Arc::new(Mutex::new(session)));
        pool.reserved = pool.reserved.saturating_sub(1);
        slot.committed = true;
        out
    }

    pub(crate) fn lookup(&self, id: &str) -> Result<Arc<Mutex<S>>> {
        let mut pool = lock_m(&self.inner);
        evict_expired(&mut pool.sessions, self.idle_ttl);
        pool.sessions.get(id).cloned().ok_or_else(|| err_session_not_found(id))
    }

    /// Apply an operation to a live session by identifier.
    pub(crate) fn with<R>(&self, id: &str, f: impl FnOnce(&mut S) -> Result<R>) -> Result<R> {
        let handle = self.lookup(id)?;
        let mut s = lock_m(&handle);
        s.touch();
        f(&mut s)
    }

    pub(crate) fn delete(&self, id: &str) -> Result<()> {
        lock_m(&self.inner).sessions.remove(id).map(|_| ()).ok_or_else(|| err_session_not_found(id))
    }
}

fn evict_expired<S: SessionActivity>(sessions: &mut HashMap<String, Arc<Mutex<S>>>, ttl: Duration) {
    sessions.retain(|_, s| s.try_lock().map_or(true, |g| g.last_used().elapsed() < ttl));
}

pub(crate) struct SessionFrames {
    pub(crate) seq: u64,
    current_key: String,
    current_png: Vec<u8>,
    cache: VecDeque<(String, Vec<u8>)>,
}

impl SessionFrames {
    pub(crate) fn new(initial_png: Vec<u8>) -> Self {
        let mut cache = VecDeque::with_capacity(16);
        cache.push_back(("0".to_string(), initial_png.clone()));
        Self { seq: 0, current_key: "0".to_string(), current_png: initial_png, cache }
    }

    fn cache_frame(&mut self, key: String, png: Vec<u8>) {
        if self.cache.len() >= SESSION_FRAME_CACHE {
            self.cache.pop_front();
        }
        self.cache.push_back((key, png));
    }

    pub(crate) fn push_current(&mut self, png: Vec<u8>) -> String {
        self.seq += 1;
        let key = self.seq.to_string();
        self.cache_frame(key.clone(), png.clone());
        self.current_key = key.clone();
        self.current_png = png;
        key
    }

    pub(crate) fn current_frame(
        &self,
        session_id: &str,
        size: [u32; 2],
        step: u64,
        format: WorldStepFormat,
    ) -> WorldStepFrame {
        format_session_frame(session_id, size, step, &self.current_key, &self.current_png, format)
    }

    pub(crate) fn get(&self, session_id: &str, key: &str) -> Result<ImageData> {
        let bytes = if key == self.current_key {
            self.current_png.clone()
        } else {
            self.cache.iter().rev().find(|(k, _)| k == key).map(|(_, b)| b.clone()).ok_or_else(|| {
                Error::new(
                    StatusCode::NOT_FOUND,
                    "image_not_found",
                    format!("frame '{key}' is not cached in world session '{session_id}'"),
                )
            })?
        };
        Ok(ImageData { content_type: "image/png", bytes, immutable: true })
    }

    pub(crate) fn commit_staged(&mut self, next_seq: u64, staged: Vec<(String, Vec<u8>)>) {
        self.seq = next_seq;
        for (k, png) in staged {
            self.cache_frame(k, png);
        }
    }
}

pub(crate) enum SessionTarget<'a> {
    Model(&'a str),
    Run { id: &'a str, checkpoint: Option<&'a str> },
}

pub(crate) fn parse_session_target(req: &CreateWorldSession) -> Result<SessionTarget<'_>> {
    let bad = |m: &str| Error::new(StatusCode::BAD_REQUEST, "invalid_body", m);
    let model_id = req.model_id.trim();
    let run_id = req.run_id.as_deref().map(str::trim).filter(|s| !s.is_empty());
    match (model_id.is_empty(), run_id) {
        (true, None) => return Err(bad("specify either `model_id` or `run_id`")),
        (false, Some(_)) => return Err(bad("specify either `model_id` or `run_id`, not both")),
        (false, None) if req.checkpoint.is_some() => {
            return Err(bad("`checkpoint` is only valid when `run_id` is specified"));
        }
        _ => {}
    }
    if let Some(ref ckpt) = req.checkpoint
        && !matches!(ckpt.as_str(), "best" | "last")
    {
        return Err(err_invalid_config(format!("checkpoint must be `best` or `last`, got `{ckpt}`")));
    }
    Ok(match run_id {
        Some(id) => SessionTarget::Run { id, checkpoint: req.checkpoint.as_deref() },
        None => SessionTarget::Model(model_id),
    })
}

pub(crate) fn validate_step_repeat(steps: u32) -> Result<()> {
    if !(1..=MAX_STEP_REPEAT).contains(&steps) {
        return Err(Error::new(
            StatusCode::BAD_REQUEST,
            "invalid_body",
            format!("steps must be in 1..={MAX_STEP_REPEAT}"),
        ));
    }
    Ok(())
}

pub(crate) fn validate_rollout_actions(
    space: &ActionSpace,
    branches: &[Vec<WorldAction>],
) -> Result<Vec<Vec<Action>>> {
    branches.iter().map(|b| b.iter().map(|a| validate_action(space, a)).collect::<Result<Vec<_>>>()).collect()
}

pub(crate) struct RolloutSpec<'a> {
    pub session_id: &'a str,
    pub size: [u32; 2],
    pub start_step: u64,
    pub start_seq: u64,
    pub format: WorldStepFormat,
    pub predict_reward: bool,
    pub predict_done: bool,
}

/// Output of [`run_rollout_branches`]: rendered branches, updated frame sequence, and staged PNGs.
pub(crate) type RolloutBatch = (Vec<WorldRolloutBranch>, u64, Vec<(String, Vec<u8>)>);

/// Runs counterfactual rollout branches, formatting frames and staging URL cache entries without
/// mutating the session cache until the caller commits.
pub(crate) fn run_rollout_branches<B>(
    spec: &RolloutSpec<'_>,
    branches: &[Vec<Action>],
    mut run_branch: impl FnMut(&mut B, &[Action], &mut dyn FnMut(usize, Vec<u8>, f32, bool)) -> Result<()>,
    mut make_branch: impl FnMut() -> Result<B>,
) -> Result<RolloutBatch> {
    let mut next_seq = spec.start_seq;
    let mut staged = Vec::new();
    let mut out_branches = Vec::with_capacity(branches.len());
    for (b_idx, acts) in branches.iter().enumerate() {
        let mut branch_ctx = make_branch()?;
        let mut frames = Vec::with_capacity(acts.len());
        let mut rewards = spec.predict_reward.then(|| Vec::with_capacity(acts.len()));
        let mut dones = spec.predict_done.then(|| Vec::with_capacity(acts.len()));
        run_branch(&mut branch_ctx, acts, &mut |offset, png, reward, done| {
            let key = if spec.format == WorldStepFormat::Url {
                next_seq += 1;
                next_seq.to_string()
            } else {
                String::new()
            };
            frames.push(format_session_frame(
                spec.session_id,
                spec.size,
                spec.start_step + offset as u64 + 1,
                &key,
                &png,
                spec.format,
            ));
            if spec.format == WorldStepFormat::Url {
                staged.push((key, png));
            }
            if let Some(ref mut rv) = rewards {
                rv.push(reward);
            }
            if let Some(ref mut dv) = dones {
                dv.push(done);
            }
        })?;
        out_branches.push(WorldRolloutBranch { index: b_idx as u32, frames, rewards, dones });
    }
    Ok((out_branches, next_seq, staged))
}

/// Formats a [`WorldStepFrame`] for `session_id`.
pub(crate) fn format_session_frame(
    session_id: &str,
    size: [u32; 2],
    index: u64,
    key: &str,
    png: &[u8],
    format: WorldStepFormat,
) -> WorldStepFrame {
    let (url, png_base64) = match format {
        WorldStepFormat::Url => (Some(format!("/api/world/sessions/{session_id}/frames/{key}")), None),
        WorldStepFormat::Base64 => (None, Some(BASE64.encode(png))),
        WorldStepFormat::None => (None, None),
    };
    WorldStepFrame { index, width: size[0], height: size[1], url, png_base64 }
}

// --- Real RolloutEngine-backed WorldSessions ---

enum SessionEngine {
    Pixel(Box<RolloutEngine<FlowWorldModel>>),
    Latent(Box<RolloutEngine<LatentFlowWorldModel>>),
}

macro_rules! dispatch_engine {
    ($self:expr, $e:ident => $body:expr) => {
        match $self {
            Self::Pixel($e) => $body,
            Self::Latent($e) => $body,
        }
    };
}

impl SessionEngine {
    fn sample_config(&self) -> &SampleConfig {
        dispatch_engine!(self, e => e.sample_config())
    }
    fn state(&self) -> &RolloutState {
        dispatch_engine!(self, e => e.state())
    }
    fn model_config(&self) -> &WorldModelConfig {
        dispatch_engine!(self, e => e.model().config())
    }
    fn fork_state(&self) -> RolloutState {
        dispatch_engine!(self, e => e.fork_state())
    }
    fn restore_state(&mut self, state: RolloutState) -> folo_world::Result<()> {
        dispatch_engine!(self, e => e.restore_state(state))
    }
    fn reset_frames_with_actions(
        &mut self,
        frames: &[Image],
        actions: &[Action],
        seed: Option<u64>,
    ) -> folo_world::Result<()> {
        dispatch_engine!(self, e => e.reset_frames_with_actions(frames, actions, seed))
    }
    fn step_with_config(&mut self, action: &Action, cfg: &SampleConfig) -> folo_world::Result<RolloutStep> {
        dispatch_engine!(self, e => e.step_with_config(action, cfg))
    }
}

struct LiveSession {
    h: SessionHeader,
    meta_action_space: Option<ActionSpace>,
    engine: SessionEngine,
}

impl SessionActivity for LiveSession {
    fn touch(&mut self) -> Instant {
        self.h.last_used = Instant::now();
        self.h.last_used
    }
    fn last_used(&self) -> Instant {
        self.h.last_used
    }
}

impl LiveSession {
    fn to_api(&self, format: WorldStepFormat) -> WorldSession {
        let sc = self.engine.sample_config();
        self.h.to_api(self.engine.state().step, sc.num_steps as u32, sc.solver.to_api(), format)
    }
}

/// Bounded concurrent pool of interactive [`RolloutEngine`] sessions.
pub struct WorldSessions {
    datasets: Arc<WorldDatasets>,
    models: Arc<WorldModels>,
    runs: Arc<WorldRuns>,
    pool: BoundedSessionPool<LiveSession>,
}

impl WorldSessions {
    /// Creates an empty session pool with default cap (`16`) and idle TTL (`30 min`).
    pub fn new(datasets: Arc<WorldDatasets>, models: Arc<WorldModels>, runs: Arc<WorldRuns>) -> Self {
        Self { datasets, models, runs, pool: BoundedSessionPool::new(MAX_WORLD_SESSIONS, SESSION_IDLE_TTL) }
    }

    /// Creates a new interactive world session backed by `FlowWorldModel` + `RolloutEngine`,
    /// loading either a registered `model_id` or a live/completed training run checkpoint (`run_id`).
    pub fn create(&self, req: CreateWorldSession, device_str: &str) -> Result<WorldSession> {
        let slot = self.pool.reserve()?;
        let loaded = match parse_session_target(&req)? {
            SessionTarget::Run { id: run_id, checkpoint } => {
                let entry = self.runs.get_entry(run_id)?;
                if entry.is_deleted() {
                    return Err(err_run_not_found(run_id));
                }
                let (run, wdir) = (entry.run(), entry.dir().join("weights"));
                let (ckpt_path, is_last, label) = match checkpoint {
                    Some("best") => (wdir.join("best.folo"), false, "best"),
                    Some("last") => (wdir.join("last.folo"), true, "last"),
                    None if wdir.join("best.folo").is_file() => (wdir.join("best.folo"), false, "best"),
                    None => (wdir.join("last.folo"), true, "best/last"),
                    Some(_) => unreachable!("validated above"),
                };
                let bytes = std::fs::read(&ckpt_path).map_err(|e| {
                    if e.kind() == std::io::ErrorKind::NotFound {
                        Error::new(
                            StatusCode::NOT_FOUND,
                            "world_model_not_found",
                            format!("world run '{run_id}' has no {label} checkpoint saved yet"),
                        )
                        .hint("wait for at least one epoch to finish saving weights/last.folo or weights/best.folo")
                    } else {
                        Error::io(format!("reading {}: {e}", ckpt_path.display()))
                    }
                })?;
                let (model, meta) = load_world_weights_from_bytes(bytes).map_err(world_error)?;
                let action_space = meta
                    .action_space
                    .as_ref()
                    .map(action_space_to_api)
                    .unwrap_or_else(|| fallback_action_space(&meta.model.action));
                let vae_snap = wdir.join("vae.folo");
                LoadedSessionModel {
                    model_id: world_run_model_id(run_id, is_last),
                    arch: scale_to_arch(meta.model.scale),
                    action_space,
                    predict_reward: meta.model.predict_reward_done && run.config.predict_reward,
                    predict_done: meta.model.predict_reward_done && run.config.predict_done,
                    model,
                    meta,
                    vae_id: run.config.vae_id,
                    vae_path: is_regular_file(&vae_snap).then_some(vae_snap),
                }
            }
            SessionTarget::Model(model_id_arg) => {
                let mref = self.models.resolve(model_id_arg)?;
                if matches!(mref.kind, WorldWeightsKind::Vae) {
                    return Err(err_invalid_config(format!(
                        "model '{model_id_arg}' is a `{WORLD_VAE_TASK}` spatial VAE, not a runnable world model"
                    )));
                }
                let bytes = read_model_bytes(&mref.path, model_id_arg)?;
                let (model, meta) = load_world_weights_from_bytes(bytes).map_err(world_error)?;
                LoadedSessionModel {
                    model_id: mref.model.id,
                    arch: mref.model.arch,
                    action_space: mref.model.action_space,
                    predict_reward: mref.model.predict_reward,
                    predict_done: mref.model.predict_done,
                    model,
                    meta,
                    vae_id: mref.vae_id,
                    vae_path: mref.vae_path,
                }
            }
        };

        let sample_cfg = override_sample_config(
            SampleConfig::new(loaded.meta.default_solver, loaded.meta.default_denoise_steps),
            req.denoise_steps,
            req.solver,
        )?;
        let (target_size, ctx_len) = (loaded.meta.model.image_size, loaded.meta.model.context_len);
        let (init_frames, init_actions) = resolve_init_frames(
            &self.datasets,
            &req.init,
            target_size,
            ctx_len,
            loaded.meta.action_space.as_ref(),
        )?;
        let initial_png = encode_png(init_frames.last().expect("non-empty init frames"))?;

        let mut model = loaded.model;
        let device = engine::resolve(device_str)?;
        let mut rollout_engine = if loaded.meta.model.latent_space {
            let vae_path = self.models.resolve_vae_for(
                &loaded.model_id,
                loaded.vae_id.as_deref(),
                loaded.vae_path.as_deref(),
            )?;
            let latent = load_latent_world_model(model, &vae_path, device)?;
            SessionEngine::Latent(Box::new(
                RolloutEngine::new(latent, sample_cfg, req.seed).map_err(world_error)?,
            ))
        } else {
            if !device.is_cpu() {
                model.to_device(device).map_err(engine::nn_error)?;
            }
            SessionEngine::Pixel(Box::new(
                RolloutEngine::new(model, sample_cfg, req.seed).map_err(world_error)?,
            ))
        };
        rollout_engine
            .reset_frames_with_actions(&init_frames, &init_actions, Some(req.seed))
            .map_err(world_error)?;

        let data_action_space = action_space_to_data(&loaded.action_space)?;
        let seed_key = loaded.model_id.clone();
        Ok(self.pool.commit(slot, &seed_key, |id| {
            let session = LiveSession {
                h: SessionHeader {
                    id,
                    model_id: loaded.model_id,
                    arch: loaded.arch,
                    size: target_size,
                    memory_channels: loaded.meta.model.memory_channels as u32,
                    latent_space: loaded.meta.model.latent_space,
                    action_space: loaded.action_space,
                    data_action_space,
                    predict_reward: loaded.predict_reward,
                    predict_done: loaded.predict_done,
                    created: rfc3339(unix_now()),
                    original_init: req.init,
                    original_seed: req.seed,
                    frames: SessionFrames::new(initial_png),
                    last_used: Instant::now(),
                },
                meta_action_space: loaded.meta.action_space,
                engine: rollout_engine,
            };
            let api = session.to_api(req.format);
            (session, api)
        }))
    }

    /// Returns the current state of session `id`.
    pub fn get(&self, id: &str) -> Result<WorldSession> {
        self.pool.with(id, |s| Ok(s.to_api(WorldStepFormat::Url)))
    }

    /// Advances session `id` by `req.steps` applications of `req.action`.
    pub fn step(&self, id: &str, req: WorldStepRequest) -> Result<WorldStepResponse> {
        validate_step_repeat(req.steps)?;
        self.pool.with(id, |s| {
            let action = validate_action(&s.h.data_action_space, &req.action)?;
            let sample_cfg =
                override_sample_config(*s.engine.sample_config(), req.denoise_steps, req.solver)?;

            let t0 = Instant::now();
            let mut last = None;
            for _ in 0..req.steps {
                last = Some(s.engine.step_with_config(&action, &sample_cfg).map_err(world_error)?);
            }
            let out = last.expect("steps >= 1");
            let png = encode_png(&out.frame_image().map_err(world_error)?)?;
            let latency_ms = t0.elapsed().as_secs_f64() * 1e3;

            let reward = if s.h.predict_reward { out.reward().map_err(world_error)? } else { None };
            let done =
                if s.h.predict_done { out.done().map_err(world_error)?.map(is_terminal_done) } else { None };
            Ok(s.h.finish_step(s.engine.state().step, png, req.format, reward, done, latency_ms))
        })
    }

    /// Resets session `id` to its original initializer (when `req.init` is `None`) or a new [`WorldSessionInit`].
    pub fn reset(&self, id: &str, req: WorldResetRequest) -> Result<WorldSession> {
        self.pool.with(id, |s| {
            let (init, seed, format) = s.h.reset_target(req);
            let (target_size, ctx_len) =
                (s.engine.model_config().image_size, s.engine.model_config().context_len);
            let (frames, init_actions) = resolve_init_frames(
                &self.datasets,
                &init,
                target_size,
                ctx_len,
                s.meta_action_space.as_ref(),
            )?;
            let png = encode_png(frames.last().expect("non-empty init frames"))?;

            s.engine.reset_frames_with_actions(&frames, &init_actions, Some(seed)).map_err(world_error)?;
            s.h.frames.push_current(png);
            Ok(s.to_api(format))
        })
    }

    /// Runs non-mutating counterfactual branching rollouts from session `id`'s current state.
    pub fn rollout(&self, id: &str, req: WorldRolloutRequest) -> Result<WorldRolloutResponse> {
        validate_rollout_bounds(&req.branches)?;
        self.pool.with(id, |s| {
            let sample_cfg =
                override_sample_config(*s.engine.sample_config(), req.denoise_steps, req.solver)?;
            let validated = validate_rollout_actions(&s.h.data_action_space, &req.branches)?;

            let saved = s.engine.fork_state();
            let (start_step, shared_seed) = (saved.step, req.seed.unwrap_or(saved.seed));
            let spec = s.h.rollout_spec(start_step, req.format);

            let t0 = Instant::now();
            let run_result = run_rollout_branches(
                &spec,
                &validated,
                |(), acts, emit| {
                    let mut branch_state = saved.clone();
                    branch_state.seed = shared_seed;
                    s.engine.restore_state(branch_state).map_err(world_error)?;
                    for (offset, act) in acts.iter().enumerate() {
                        let step_out = s.engine.step_with_config(act, &sample_cfg).map_err(world_error)?;
                        let png = if req.format == WorldStepFormat::None {
                            Vec::new()
                        } else {
                            encode_png(&step_out.frame_image().map_err(world_error)?)?
                        };
                        let reward = if spec.predict_reward {
                            step_out.reward().map_err(world_error)?.unwrap_or(0.0)
                        } else {
                            0.0
                        };
                        let done = if spec.predict_done {
                            step_out.done().map_err(world_error)?.is_some_and(is_terminal_done)
                        } else {
                            false
                        };
                        emit(offset, png, reward, done);
                    }
                    Ok(())
                },
                || Ok(()),
            );

            let restore_res = s.engine.restore_state(saved).map_err(world_error);
            let batch = run_result?;
            restore_res?;

            Ok(s.h.finish_rollout(start_step, req.format, batch, t0))
        })
    }

    /// Serves a cached PNG frame of session `id` by key, always preserving the live current frame.
    pub fn frame(&self, id: &str, key: &str) -> Result<ImageData> {
        self.pool.with(id, |s| s.h.frames.get(id, key))
    }

    /// Closes and removes session `id`.
    pub fn delete(&self, id: &str) -> Result<()> {
        self.pool.delete(id)
    }
}

struct LoadedSessionModel {
    model_id: String,
    arch: WorldArch,
    action_space: WorldActionSpace,
    predict_reward: bool,
    predict_done: bool,
    model: FlowWorldModel,
    meta: folo_world::WorldWeightsMeta,
    vae_id: Option<String>,
    vae_path: Option<PathBuf>,
}

/// Validates rollout branch counts and step budgets (`400 invalid_body`).
pub fn validate_rollout_bounds(branches: &[Vec<WorldAction>]) -> Result<()> {
    let bad = |m: String| Error::new(StatusCode::BAD_REQUEST, "invalid_body", m);
    if branches.is_empty() || branches.len() > MAX_ROLLOUT_BRANCHES {
        return Err(bad(format!("branches count must be in 1..={MAX_ROLLOUT_BRANCHES}")));
    }
    let mut total = 0usize;
    for (i, b) in branches.iter().enumerate() {
        if b.len() > MAX_ROLLOUT_STEPS_PER_BRANCH {
            return Err(bad(format!(
                "branch {i} has {} steps (max {MAX_ROLLOUT_STEPS_PER_BRANCH})",
                b.len()
            )));
        }
        total += b.len();
    }
    if total > MAX_ROLLOUT_TOTAL_STEPS {
        return Err(bad(format!("total rollout steps ({total}) exceeds limit ({MAX_ROLLOUT_TOTAL_STEPS})")));
    }
    Ok(())
}

/// Validates optional `(denoise_steps, solver)` overrides without needing a [`SampleConfig`].
pub(crate) fn validate_sample_overrides(
    denoise_steps: Option<u32>,
    solver: Option<WorldOdeSolver>,
) -> Result<(Option<u32>, Option<folo_world::OdeSolver>)> {
    let parsed_solver = solver.map(parse_solver).transpose()?;
    if let Some(n) = denoise_steps
        && !(1..=128).contains(&n)
    {
        return Err(err_invalid_config("denoise_steps must be in 1..=128"));
    }
    Ok((denoise_steps, parsed_solver))
}

/// Builds an effective [`SampleConfig`] from optional per-request overrides.
pub fn override_sample_config(
    mut cfg: SampleConfig,
    denoise_steps: Option<u32>,
    solver: Option<WorldOdeSolver>,
) -> Result<SampleConfig> {
    let (steps, parsed_solver) = validate_sample_overrides(denoise_steps, solver)?;
    if let Some(s) = parsed_solver {
        cfg.solver = s;
    }
    if let Some(n) = steps {
        cfg.num_steps = n as usize;
    }
    Ok(cfg)
}

/// Decodes and strictly validates a PNG-only base64 frame from [`WorldSessionInit::FrameBase64`].
pub fn decode_init_base64(png_base64: &str, target_size: [u32; 2]) -> Result<Image> {
    let bad = |m: String| Error::new(StatusCode::BAD_REQUEST, "invalid_body", m);
    let too_big = |m: String| Error::new(StatusCode::PAYLOAD_TOO_LARGE, "payload_too_large", m);
    let trimmed = png_base64.trim();
    if trimmed.is_empty() {
        return Err(bad("png_base64 must not be empty".into()));
    }
    if trimmed.len() > MAX_FRAME_BASE64_BYTES.div_ceil(3) * 4 + 4 {
        return Err(too_big(format!(
            "frame_base64 exceeds maximum decoded size of {MAX_FRAME_BASE64_BYTES} bytes"
        )));
    }
    let raw = BASE64.decode(trimmed).map_err(|e| bad(format!("invalid base64: {e}")))?;
    if raw.len() > MAX_FRAME_BASE64_BYTES {
        return Err(too_big(format!("decoded image exceeds maximum size of {MAX_FRAME_BASE64_BYTES} bytes")));
    }

    let mut limits = image::Limits::default();
    limits.max_image_width = Some(MAX_INIT_PNG_DIM);
    limits.max_image_height = Some(MAX_INIT_PNG_DIM);
    limits.max_alloc = Some(MAX_INIT_PNG_ALLOC);

    let bad_png = |e: image::ImageError| bad(format!("invalid PNG image: {e}"));
    let mut dec = image::codecs::png::PngDecoder::with_limits(std::io::Cursor::new(&raw), limits.clone())
        .map_err(bad_png)?;
    let (w, h) = dec.dimensions();
    if w == 0 || h == 0 || w > MAX_INIT_PNG_DIM || h > MAX_INIT_PNG_DIM {
        return Err(bad(format!(
            "PNG dimensions {w}x{h} exceed limit {MAX_INIT_PNG_DIM}x{MAX_INIT_PNG_DIM}"
        )));
    }
    limits.reserve(dec.total_bytes()).map_err(bad_png)?;
    let rgb_bytes = (w as u64)
        .checked_mul(h as u64)
        .and_then(|px| px.checked_mul(3))
        .ok_or_else(|| bad("PNG dimensions overflow".into()))?;
    if rgb_bytes > MAX_INIT_PNG_ALLOC {
        return Err(bad(format!("decoded PNG exceeds maximum allocation of {MAX_INIT_PNG_ALLOC} bytes")));
    }
    dec.set_limits(limits).map_err(bad_png)?;
    let rgb = image::DynamicImage::from_decoder(dec).map_err(bad_png)?.into_rgb8();
    let (width, height) = rgb.dimensions();
    Ok(resize_if_needed(Image { width, height, data: rgb.into_raw() }, target_size))
}

/// Reuse the frame when its dimensions already match the target.
pub(crate) fn resize_if_needed(img: Image, target_size: [u32; 2]) -> Image {
    if [img.width, img.height] == target_size {
        img
    } else {
        resize_frame(&img, target_size, ResizeMode::default())
    }
}

fn resolve_init_frames(
    datasets: &WorldDatasets,
    init: &WorldSessionInit,
    target_size: [u32; 2],
    ctx_len: usize,
    model_action_space: Option<&ActionSpace>,
) -> Result<(Vec<Image>, Vec<Action>)> {
    match init {
        WorldSessionInit::EnvSeed { env, seed } => {
            let env_id = canonical_env(env)?;
            let env_res = [target_size[0].max(32), target_size[1].max(32)];
            let mut sim = create_env(env_id, EnvConfig { resolution: env_res, ..EnvConfig::default() })
                .map_err(|e| Error::internal(e.to_string()))?;
            Ok((vec![resize_if_needed(sim.reset(*seed).frame, target_size)], Vec::new()))
        }
        WorldSessionInit::DatasetFrame { dataset_id, episode_id, frame } => {
            let (_, loaded) = datasets.open_dataset(dataset_id)?;
            let (sp, ep_idx) = [&loaded.train, &loaded.val, &loaded.test]
                .into_iter()
                .find_map(|sp| (0..sp.len()).find(|&i| sp.episode_id(i) == episode_id).map(|i| (sp, i)))
                .ok_or_else(|| err_episode_not_found(dataset_id, episode_id))?;
            let f = *frame as usize;
            if f >= sp.episode_len(ep_idx) {
                return Err(err_episode_not_found(dataset_id, episode_id));
            }
            let start = f.saturating_sub(ctx_len.saturating_sub(1));
            let mut frames = Vec::with_capacity(f - start + 1);
            for idx in start..=f {
                let img = sp.get_frame(ep_idx, idx).map_err(|e| Error::internal(e.to_string()))?;
                frames.push(resize_if_needed(img, target_size));
            }
            let mut actions = Vec::new();
            if f > start
                && model_action_space == Some(sp.action_space())
                && let Ok(trans) = sp.get_transitions(ep_idx)
            {
                let valid = match sp.action_space() {
                    ActionSpace::Discrete { names } if trans.actions_discrete.len() >= f => {
                        let sl = &trans.actions_discrete[start..f];
                        let ok = sl.iter().all(|&a| (a as usize) < names.len());
                        if ok {
                            actions.extend(sl.iter().map(|&a| Action::Discrete(a)));
                        }
                        ok
                    }
                    ActionSpace::Continuous { dim, .. } if trans.actions_continuous.len() >= f * dim => {
                        let sl = &trans.actions_continuous[start * dim..f * dim];
                        let ok = sl.iter().all(|v| v.is_finite());
                        if ok {
                            actions.extend(sl.chunks_exact(*dim).map(|c| Action::Continuous(c.to_vec())));
                        }
                        ok
                    }
                    _ => false,
                };
                if !valid {
                    actions.clear();
                }
            }
            Ok((frames, actions))
        }
        WorldSessionInit::FrameBase64 { png_base64 } => {
            Ok((vec![decode_init_base64(png_base64, target_size)?], Vec::new()))
        }
    }
}
