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
    CreateWorldSession, WorldActionSpace, WorldArch, WorldOdeSolver, WorldResetRequest, WorldRolloutBranch,
    WorldRolloutRequest, WorldRolloutResponse, WorldSession, WorldSessionInit, WorldStepFormat,
    WorldStepFrame, WorldStepRequest, WorldStepResponse,
};
use folo_data::Image;
use folo_data::world::{
    Action, ActionSpace, DoneFlag, EnvConfig, ResizeMode, WorldDataset as DataWorldDataset, create_env,
    resize_frame,
};
use folo_nn::Module;
use folo_world::{
    FlowWorldModel, LatentFlowWorldModel, RolloutEngine, RolloutState, RolloutStep, SampleConfig,
    WORLD_VAE_TASK, WorldModel, WorldModelConfig, load_world_vae, load_world_weights_from_bytes,
};
use image::ImageDecoder as _;

use crate::engine;
use crate::error::{Error, Result};
use crate::store::ImageData;
use crate::util::{fnv1a, rfc3339, unique_id, unix_now};

use super::datasets::WorldDatasets;
use super::envs::canonical_env;
use super::models::{WorldModels, WorldWeightsKind, fallback_action_space};
use super::runs::{WorldRuns, world_run_model_id};
use super::{
    action_space_to_api, action_space_to_data, encode_png, err_episode_not_found, err_invalid_config,
    err_model_not_found, err_run_not_found, err_session_limit, err_session_not_found, parse_solver,
    scale_to_arch, validate_action, world_error,
};

/// Maximum concurrent interactive world sessions per server.
pub const MAX_WORLD_SESSIONS: usize = 16;
/// Idle timeout before an unused session is evicted automatically.
pub const SESSION_IDLE_TTL: Duration = Duration::from_secs(30 * 60);
/// Maximum cached PNG frames kept per session (`>= MAX_ROLLOUT_TOTAL_STEPS` so every URL returned
/// by a max-size rollout remains fetchable).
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

enum SessionEngine {
    Pixel(Box<RolloutEngine<FlowWorldModel>>),
    Latent(Box<RolloutEngine<LatentFlowWorldModel>>),
}

impl SessionEngine {
    fn sample_config(&self) -> &SampleConfig {
        match self {
            Self::Pixel(e) => e.sample_config(),
            Self::Latent(e) => e.sample_config(),
        }
    }

    fn state(&self) -> &RolloutState {
        match self {
            Self::Pixel(e) => e.state(),
            Self::Latent(e) => e.state(),
        }
    }

    fn model_config(&self) -> &WorldModelConfig {
        match self {
            Self::Pixel(e) => e.model().config(),
            Self::Latent(e) => e.model().config(),
        }
    }

    fn reset_frames_with_actions(
        &mut self,
        frames: &[Image],
        actions: &[Action],
        seed: Option<u64>,
    ) -> folo_world::Result<()> {
        match self {
            Self::Pixel(e) => e.reset_frames_with_actions(frames, actions, seed),
            Self::Latent(e) => e.reset_frames_with_actions(frames, actions, seed),
        }
    }

    fn step_with_config(&mut self, action: &Action, cfg: &SampleConfig) -> folo_world::Result<RolloutStep> {
        match self {
            Self::Pixel(e) => e.step_with_config(action, cfg),
            Self::Latent(e) => e.step_with_config(action, cfg),
        }
    }

    fn fork_state(&self) -> RolloutState {
        match self {
            Self::Pixel(e) => e.fork_state(),
            Self::Latent(e) => e.fork_state(),
        }
    }

    fn restore_state(&mut self, state: RolloutState) -> folo_world::Result<()> {
        match self {
            Self::Pixel(e) => e.restore_state(state),
            Self::Latent(e) => e.restore_state(state),
        }
    }
}

struct LiveSession {
    id: String,
    model_id: String,
    arch: WorldArch,
    size: [u32; 2],
    memory_channels: u32,
    latent_space: bool,
    action_space: WorldActionSpace,
    data_action_space: ActionSpace,
    meta_action_space: Option<ActionSpace>,
    predict_reward: bool,
    predict_done: bool,
    created: String,
    original_init: WorldSessionInit,
    original_seed: u64,
    engine: SessionEngine,
    frame_seq: u64,
    current_frame_key: String,
    current_png: Vec<u8>,
    frames: VecDeque<(String, Vec<u8>)>,
    last_used: Instant,
}

impl LiveSession {
    fn cache_frame(&mut self, key: String, png: Vec<u8>) {
        if self.frames.len() >= SESSION_FRAME_CACHE {
            self.frames.pop_front();
        }
        self.frames.push_back((key, png));
    }

    fn next_key(&mut self) -> String {
        self.frame_seq += 1;
        self.frame_seq.to_string()
    }

    fn format_frame(&self, index: u64, key: &str, png: &[u8], format: WorldStepFormat) -> WorldStepFrame {
        format_session_frame(&self.id, self.size, index, key, png, format)
    }

    fn to_api(&self, format: WorldStepFormat) -> WorldSession {
        let sc = self.engine.sample_config();
        WorldSession {
            id: self.id.clone(),
            model_id: self.model_id.clone(),
            arch: self.arch,
            resolution: self.size[0].max(self.size[1]),
            action_space: self.action_space.clone(),
            denoise_steps: sc.num_steps as u32,
            solver: sc.solver.to_api(),
            step: self.engine.state().step,
            created: self.created.clone(),
            frame: self.format_frame(
                self.engine.state().step,
                &self.current_frame_key,
                &self.current_png,
                format,
            ),
            width: Some(self.size[0]),
            height: Some(self.size[1]),
            memory_channels: self.memory_channels,
            latent_space: self.latent_space,
        }
    }
}

/// Formats a [`WorldStepFrame`] for `session_id` without requiring `&LiveSession`.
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

struct SessionPool {
    sessions: HashMap<String, Arc<Mutex<LiveSession>>>,
    reserved: usize,
}

struct SlotGuard<'a> {
    pool: &'a Mutex<SessionPool>,
    committed: bool,
}

impl Drop for SlotGuard<'_> {
    fn drop(&mut self) {
        if !self.committed {
            let mut p = self.pool.lock().unwrap_or_else(|e| e.into_inner());
            p.reserved = p.reserved.saturating_sub(1);
        }
    }
}

/// Bounded concurrent pool of interactive [`RolloutEngine`] sessions.
pub struct WorldSessions {
    datasets: Arc<WorldDatasets>,
    models: Arc<WorldModels>,
    runs: Arc<WorldRuns>,
    pool: Mutex<SessionPool>,
    max_sessions: usize,
    idle_ttl: Duration,
}

impl WorldSessions {
    /// Creates an empty session pool with default cap (`16`) and idle TTL (`30 min`).
    pub fn new(datasets: Arc<WorldDatasets>, models: Arc<WorldModels>, runs: Arc<WorldRuns>) -> Self {
        Self {
            datasets,
            models,
            runs,
            pool: Mutex::new(SessionPool { sessions: HashMap::new(), reserved: 0 }),
            max_sessions: MAX_WORLD_SESSIONS,
            idle_ttl: SESSION_IDLE_TTL,
        }
    }

    /// Creates a new interactive world session backed by `FlowWorldModel` + `RolloutEngine`,
    /// loading either a registered `model_id` or a live/completed training run checkpoint (`run_id`).
    ///
    /// Reserves a slot under the pool mutex before decoding frames or loading model weights so
    /// concurrent requests cannot bypass `MAX_WORLD_SESSIONS`.
    pub fn create(&self, req: CreateWorldSession, device_str: &str) -> Result<WorldSession> {
        let mut slot = {
            let mut pool = self.pool.lock().unwrap_or_else(|p| p.into_inner());
            evict_expired_locked(&mut pool.sessions, self.idle_ttl);
            if pool.sessions.len() + pool.reserved >= self.max_sessions {
                return Err(err_session_limit(self.max_sessions));
            }
            pool.reserved += 1;
            SlotGuard { pool: &self.pool, committed: false }
        };

        let model_id_arg = req.model_id.trim();
        let run_id_arg = req.run_id.as_deref().map(str::trim).filter(|s| !s.is_empty());
        if model_id_arg.is_empty() && run_id_arg.is_none() {
            return Err(Error::new(
                StatusCode::BAD_REQUEST,
                "invalid_body",
                "specify either `model_id` or `run_id`",
            ));
        }
        if !model_id_arg.is_empty() && run_id_arg.is_some() {
            return Err(Error::new(
                StatusCode::BAD_REQUEST,
                "invalid_body",
                "specify either `model_id` or `run_id`, not both",
            ));
        }
        if run_id_arg.is_none() && req.checkpoint.is_some() {
            return Err(Error::new(
                StatusCode::BAD_REQUEST,
                "invalid_body",
                "`checkpoint` is only valid when `run_id` is specified",
            ));
        }
        if let Some(ref ckpt) = req.checkpoint
            && !matches!(ckpt.as_str(), "best" | "last")
        {
            return Err(err_invalid_config(format!("checkpoint must be `best` or `last`, got `{ckpt}`")));
        }

        let loaded = if let Some(run_id) = run_id_arg {
            let entry = self.runs.get_entry(run_id)?;
            if entry.is_deleted() {
                return Err(err_run_not_found(run_id));
            }
            let run = entry.run();
            let wdir = entry.dir().join("weights");
            let (ckpt_path, is_last, label) = match req.checkpoint.as_deref() {
                Some("best") => (wdir.join("best.folo"), false, "best"),
                Some("last") => (wdir.join("last.folo"), true, "last"),
                None => {
                    let best = wdir.join("best.folo");
                    if best.is_file() {
                        (best, false, "best")
                    } else {
                        (wdir.join("last.folo"), true, "best/last")
                    }
                }
                Some(_) => unreachable!("validated above"),
            };
            let bytes = std::fs::read(&ckpt_path).map_err(|e| {
                if e.kind() == std::io::ErrorKind::NotFound {
                    Error::new(
                        StatusCode::NOT_FOUND,
                        "world_model_not_found",
                        format!("world run '{run_id}' has no {label} checkpoint saved yet"),
                    )
                    .hint(
                        "wait for at least one epoch to finish saving weights/last.folo or weights/best.folo",
                    )
                } else {
                    Error::io(format!("reading {}: {e}", ckpt_path.display()))
                }
            })?;
            let (model, meta) = load_world_weights_from_bytes(bytes).map_err(world_error)?;
            let action_space = match &meta.action_space {
                Some(sp) => action_space_to_api(sp),
                None => fallback_action_space(&meta.model.action),
            };
            let predict_reward = meta.model.predict_reward_done && run.config.predict_reward;
            let predict_done = meta.model.predict_reward_done && run.config.predict_done;
            let vae_snap = wdir.join("vae.folo");
            let vae_path = std::fs::symlink_metadata(&vae_snap)
                .is_ok_and(|m| m.file_type().is_file())
                .then_some(vae_snap);
            LoadedSessionModel {
                model_id: world_run_model_id(run_id, is_last),
                arch: scale_to_arch(meta.model.scale),
                action_space,
                predict_reward,
                predict_done,
                model,
                meta,
                vae_id: run.config.vae_id,
                vae_path,
            }
        } else {
            let mref = self.models.resolve(model_id_arg)?;
            if matches!(mref.kind, WorldWeightsKind::Vae) {
                return Err(err_invalid_config(format!(
                    "model '{model_id_arg}' is a `{WORLD_VAE_TASK}` spatial VAE, not a runnable world model"
                )));
            }
            let bytes = std::fs::read(&mref.path).map_err(|e| {
                if e.kind() == std::io::ErrorKind::NotFound {
                    err_model_not_found(model_id_arg)
                } else {
                    Error::io(format!("reading {}: {e}", mref.path.display()))
                }
            })?;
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
        };

        let solver = match req.solver {
            Some(s) => parse_solver(s)?,
            None => loaded.meta.default_solver,
        };
        let denoise_steps = match req.denoise_steps {
            Some(n) if (1..=128).contains(&n) => n as usize,
            Some(_) => return Err(err_invalid_config("denoise_steps must be in 1..=128")),
            None => loaded.meta.default_denoise_steps,
        };

        let target_size = loaded.meta.model.image_size;
        let ctx_len = loaded.meta.model.context_len;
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
        let sample_cfg = SampleConfig::new(solver, denoise_steps);
        let mut rollout_engine = if loaded.meta.model.latent_space {
            let vae_path = match loaded.vae_path {
                Some(p) if std::fs::symlink_metadata(&p).is_ok_and(|m| m.file_type().is_file()) => p,
                _ => {
                    let vae_id = loaded.vae_id.as_deref().ok_or_else(|| {
                        err_invalid_config(format!(
                            "latent world model '{}' has no associated `vae_id`",
                            loaded.model_id
                        ))
                    })?;
                    self.models.resolve_vae_path(vae_id)?
                }
            };
            let (mut vae, _) = load_world_vae(&vae_path).map_err(world_error)?;
            if vae.weight_dtype() != model.weight_dtype() {
                vae.to_dtype(model.weight_dtype()).map_err(engine::nn_error)?;
            }
            if !device.is_cpu() {
                model.to_device(device).map_err(engine::nn_error)?;
                vae.to_device(device).map_err(engine::nn_error)?;
            }
            let latent = LatentFlowWorldModel::new(model, vae).map_err(world_error)?;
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

        let mut pool = self.pool.lock().unwrap_or_else(|p| p.into_inner());
        let seed_hash = fnv1a(loaded.model_id.as_bytes()) ^ unix_now().to_bits();
        let id = unique_id("ws", seed_hash, |cand| pool.sessions.contains_key(cand));

        let mut frames = VecDeque::with_capacity(16);
        frames.push_back(("0".to_string(), initial_png.clone()));
        let session = LiveSession {
            id: id.clone(),
            model_id: loaded.model_id,
            arch: loaded.arch,
            size: target_size,
            memory_channels: loaded.meta.model.memory_channels as u32,
            latent_space: loaded.meta.model.latent_space,
            action_space: loaded.action_space,
            data_action_space,
            meta_action_space: loaded.meta.action_space,
            predict_reward: loaded.predict_reward,
            predict_done: loaded.predict_done,
            created: rfc3339(unix_now()),
            original_init: req.init,
            original_seed: req.seed,
            engine: rollout_engine,
            frame_seq: 0,
            current_frame_key: "0".to_string(),
            current_png: initial_png,
            frames,
            last_used: Instant::now(),
        };
        let api = session.to_api(req.format);
        pool.sessions.insert(id, Arc::new(Mutex::new(session)));
        pool.reserved = pool.reserved.saturating_sub(1);
        slot.committed = true;
        Ok(api)
    }

    /// Returns the current state of session `id`.
    pub fn get(&self, id: &str) -> Result<WorldSession> {
        let handle = self.lookup(id)?;
        let mut s = handle.lock().unwrap_or_else(|p| p.into_inner());
        s.last_used = Instant::now();
        Ok(s.to_api(WorldStepFormat::Url))
    }

    /// Advances session `id` by `req.steps` applications of `req.action`.
    pub fn step(&self, id: &str, req: WorldStepRequest) -> Result<WorldStepResponse> {
        if !(1..=MAX_STEP_REPEAT).contains(&req.steps) {
            return Err(Error::new(
                StatusCode::BAD_REQUEST,
                "invalid_body",
                format!("steps must be in 1..={MAX_STEP_REPEAT}"),
            ));
        }
        let handle = self.lookup(id)?;
        let mut s = handle.lock().unwrap_or_else(|p| p.into_inner());
        s.last_used = Instant::now();

        let action = validate_action(&s.data_action_space, &req.action)?;
        let sample_cfg = override_sample_config(*s.engine.sample_config(), req.denoise_steps, req.solver)?;

        let t0 = Instant::now();
        let mut last = None;
        for _ in 0..req.steps {
            last = Some(s.engine.step_with_config(&action, &sample_cfg).map_err(world_error)?);
        }
        let out = last.expect("steps >= 1");
        let img = out.frame_image().map_err(world_error)?;
        let png = encode_png(&img)?;
        let latency_ms = t0.elapsed().as_secs_f64() * 1e3;

        let reward = if s.predict_reward { out.reward().map_err(world_error)? } else { None };
        let done = if s.predict_done {
            out.done().map_err(world_error)?.map(|d| matches!(d, DoneFlag::Terminated | DoneFlag::Truncated))
        } else {
            None
        };

        let key = s.next_key();
        s.cache_frame(key.clone(), png.clone());
        s.current_frame_key = key.clone();
        s.current_png = png.clone();
        let step = s.engine.state().step;
        let frame = s.format_frame(step, &key, &png, req.format);

        Ok(WorldStepResponse { session_id: s.id.clone(), step, frame, reward, done, latency_ms })
    }

    /// Resets session `id` to its original initializer (when `req.init` is `None`) or a new [`WorldSessionInit`].
    pub fn reset(&self, id: &str, req: WorldResetRequest) -> Result<WorldSession> {
        let handle = self.lookup(id)?;
        let mut s = handle.lock().unwrap_or_else(|p| p.into_inner());
        s.last_used = Instant::now();

        let init = req.init.unwrap_or_else(|| s.original_init.clone());
        let seed = req.seed.unwrap_or(s.original_seed);
        let target_size = s.engine.model_config().image_size;
        let ctx_len = s.engine.model_config().context_len;
        let (frames, init_actions) =
            resolve_init_frames(&self.datasets, &init, target_size, ctx_len, s.meta_action_space.as_ref())?;
        let png = encode_png(frames.last().expect("non-empty init frames"))?;

        s.engine.reset_frames_with_actions(&frames, &init_actions, Some(seed)).map_err(world_error)?;
        let key = s.next_key();
        s.cache_frame(key.clone(), png.clone());
        s.current_frame_key = key;
        s.current_png = png;
        Ok(s.to_api(req.format))
    }

    /// Runs non-mutating counterfactual branching rollouts from session `id`'s current state.
    ///
    /// Staged frames and `frame_seq` are committed to the session only after every branch and
    /// `restore_state` succeed so an error leaves the session cache untouched.
    pub fn rollout(&self, id: &str, req: WorldRolloutRequest) -> Result<WorldRolloutResponse> {
        validate_rollout_bounds(&req.branches)?;
        let handle = self.lookup(id)?;
        let mut s = handle.lock().unwrap_or_else(|p| p.into_inner());
        s.last_used = Instant::now();

        let sample_cfg = override_sample_config(*s.engine.sample_config(), req.denoise_steps, req.solver)?;

        // Validate every action across all branches up front before touching engine state.
        let mut validated_branches = Vec::with_capacity(req.branches.len());
        for branch in &req.branches {
            let mut acts = Vec::with_capacity(branch.len());
            for a in branch {
                acts.push(validate_action(&s.data_action_space, a)?);
            }
            validated_branches.push(acts);
        }

        let saved = s.engine.fork_state();
        let start_step = saved.step;
        let shared_seed = req.seed.unwrap_or(saved.seed);
        let session_id = s.id.clone();
        let size = s.size;
        let predict_reward = s.predict_reward;
        let predict_done = s.predict_done;
        let mut next_seq = s.frame_seq;
        let mut staged_frames: Vec<(String, Vec<u8>)> = Vec::new();

        let t0 = Instant::now();
        let run_result: Result<Vec<WorldRolloutBranch>> = (|| {
            let mut out_branches = Vec::with_capacity(validated_branches.len());
            for (b_idx, acts) in validated_branches.iter().enumerate() {
                let mut branch_state = saved.clone();
                branch_state.seed = shared_seed;
                s.engine.restore_state(branch_state).map_err(world_error)?;

                let mut frames = Vec::with_capacity(acts.len());
                let mut rewards = predict_reward.then(|| Vec::with_capacity(acts.len()));
                let mut dones = predict_done.then(|| Vec::with_capacity(acts.len()));

                for (step_offset, act) in acts.iter().enumerate() {
                    let step_out = s.engine.step_with_config(act, &sample_cfg).map_err(world_error)?;
                    let png = if req.format == WorldStepFormat::None {
                        Vec::new()
                    } else {
                        let img = step_out.frame_image().map_err(world_error)?;
                        encode_png(&img)?
                    };
                    let key = if req.format == WorldStepFormat::Url {
                        next_seq += 1;
                        next_seq.to_string()
                    } else {
                        String::new()
                    };
                    let frame_idx = start_step + (step_offset as u64) + 1;
                    frames.push(format_session_frame(&session_id, size, frame_idx, &key, &png, req.format));
                    if req.format == WorldStepFormat::Url {
                        staged_frames.push((key, png));
                    }
                    if let Some(ref mut rv) = rewards {
                        rv.push(step_out.reward().map_err(world_error)?.unwrap_or(0.0));
                    }
                    if let Some(ref mut dv) = dones {
                        dv.push(
                            step_out
                                .done()
                                .map_err(world_error)?
                                .is_some_and(|d| matches!(d, DoneFlag::Terminated | DoneFlag::Truncated)),
                        );
                    }
                }
                out_branches.push(WorldRolloutBranch { index: b_idx as u32, frames, rewards, dones });
            }
            Ok(out_branches)
        })();

        // Always restore the exact original state, even if a branch errored mid-way.
        let restore_res = s.engine.restore_state(saved).map_err(world_error);
        let branches = run_result?;
        restore_res?;

        if req.format == WorldStepFormat::Url {
            s.frame_seq = next_seq;
            for (k, png) in staged_frames {
                s.cache_frame(k, png);
            }
        }

        Ok(WorldRolloutResponse {
            session_id,
            start_step,
            branches,
            latency_ms: t0.elapsed().as_secs_f64() * 1e3,
        })
    }

    /// Serves a cached PNG frame of session `id` by key, always preserving the live current frame.
    pub fn frame(&self, id: &str, key: &str) -> Result<ImageData> {
        let handle = self.lookup(id)?;
        let mut s = handle.lock().unwrap_or_else(|p| p.into_inner());
        s.last_used = Instant::now();
        if key == s.current_frame_key {
            return Ok(ImageData {
                content_type: "image/png",
                bytes: s.current_png.clone(),
                immutable: true,
            });
        }
        let bytes =
            s.frames.iter().rev().find(|(k, _)| k == key).map(|(_, b)| b.clone()).ok_or_else(|| {
                Error::new(
                    StatusCode::NOT_FOUND,
                    "image_not_found",
                    format!("frame '{key}' is not cached in world session '{id}'"),
                )
            })?;
        Ok(ImageData { content_type: "image/png", bytes, immutable: true })
    }

    /// Closes and removes session `id`.
    pub fn delete(&self, id: &str) -> Result<()> {
        let mut pool = self.pool.lock().unwrap_or_else(|p| p.into_inner());
        pool.sessions.remove(id).map(|_| ()).ok_or_else(|| err_session_not_found(id))
    }

    fn lookup(&self, id: &str) -> Result<Arc<Mutex<LiveSession>>> {
        let mut pool = self.pool.lock().unwrap_or_else(|p| p.into_inner());
        evict_expired_locked(&mut pool.sessions, self.idle_ttl);
        pool.sessions.get(id).cloned().ok_or_else(|| err_session_not_found(id))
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

fn evict_expired_locked(pool: &mut HashMap<String, Arc<Mutex<LiveSession>>>, ttl: Duration) {
    pool.retain(|_, s| s.try_lock().map_or(true, |guard| guard.last_used.elapsed() < ttl));
}

/// Validates rollout branch counts and step budgets (`400 invalid_body`).
pub fn validate_rollout_bounds(branches: &[Vec<folo_api::WorldAction>]) -> Result<()> {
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

/// Builds an effective [`SampleConfig`] from optional per-request overrides.
pub fn override_sample_config(
    mut cfg: SampleConfig,
    denoise_steps: Option<u32>,
    solver: Option<WorldOdeSolver>,
) -> Result<SampleConfig> {
    if let Some(s) = solver {
        cfg.solver = parse_solver(s)?;
    }
    if let Some(n) = denoise_steps {
        if !(1..=128).contains(&n) {
            return Err(err_invalid_config("denoise_steps must be in 1..=128"));
        }
        cfg.num_steps = n as usize;
    }
    Ok(cfg)
}

/// Decodes and strictly validates a PNG-only base64 frame from [`WorldSessionInit::FrameBase64`],
/// enforcing dimension and decompressed allocation limits (`400 invalid_body` on invalid/non-PNG
/// or bomb payloads, `413 payload_too_large` above 4 MiB encoded/decoded bytes).
pub fn decode_init_base64(png_base64: &str, target_size: [u32; 2]) -> Result<Image> {
    let trimmed = png_base64.trim();
    if trimmed.is_empty() {
        return Err(Error::new(StatusCode::BAD_REQUEST, "invalid_body", "png_base64 must not be empty"));
    }
    let max_b64 = MAX_FRAME_BASE64_BYTES.div_ceil(3) * 4 + 4;
    if trimmed.len() > max_b64 {
        return Err(Error::new(
            StatusCode::PAYLOAD_TOO_LARGE,
            "payload_too_large",
            format!("frame_base64 exceeds maximum decoded size of {MAX_FRAME_BASE64_BYTES} bytes"),
        ));
    }
    let raw = BASE64
        .decode(trimmed)
        .map_err(|e| Error::new(StatusCode::BAD_REQUEST, "invalid_body", format!("invalid base64: {e}")))?;
    if raw.len() > MAX_FRAME_BASE64_BYTES {
        return Err(Error::new(
            StatusCode::PAYLOAD_TOO_LARGE,
            "payload_too_large",
            format!("decoded image exceeds maximum size of {MAX_FRAME_BASE64_BYTES} bytes"),
        ));
    }

    let mut limits = image::Limits::default();
    limits.max_image_width = Some(MAX_INIT_PNG_DIM);
    limits.max_image_height = Some(MAX_INIT_PNG_DIM);
    limits.max_alloc = Some(MAX_INIT_PNG_ALLOC);

    let bad_png = |e: image::ImageError| {
        Error::new(StatusCode::BAD_REQUEST, "invalid_body", format!("invalid PNG image: {e}"))
    };
    let mut dec = image::codecs::png::PngDecoder::with_limits(std::io::Cursor::new(&raw), limits.clone())
        .map_err(bad_png)?;
    let (w, h) = dec.dimensions();
    if w == 0 || h == 0 || w > MAX_INIT_PNG_DIM || h > MAX_INIT_PNG_DIM {
        return Err(Error::new(
            StatusCode::BAD_REQUEST,
            "invalid_body",
            format!("PNG dimensions {w}x{h} exceed limit {MAX_INIT_PNG_DIM}x{MAX_INIT_PNG_DIM}"),
        ));
    }
    limits.reserve(dec.total_bytes()).map_err(bad_png)?;
    let rgb_bytes = (w as u64)
        .checked_mul(h as u64)
        .and_then(|px| px.checked_mul(3))
        .ok_or_else(|| Error::new(StatusCode::BAD_REQUEST, "invalid_body", "PNG dimensions overflow"))?;
    if rgb_bytes > MAX_INIT_PNG_ALLOC {
        return Err(Error::new(
            StatusCode::BAD_REQUEST,
            "invalid_body",
            format!("decoded PNG exceeds maximum allocation of {MAX_INIT_PNG_ALLOC} bytes"),
        ));
    }
    dec.set_limits(limits).map_err(bad_png)?;
    let rgb = image::DynamicImage::from_decoder(dec).map_err(bad_png)?.into_rgb8();
    let (width, height) = rgb.dimensions();
    let img = Image { width, height, data: rgb.into_raw() };

    Ok(if [img.width, img.height] == target_size {
        img
    } else {
        resize_frame(&img, target_size, ResizeMode::default())
    })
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
            let first = sim.reset(*seed);
            let img = if [first.frame.width, first.frame.height] == target_size {
                first.frame
            } else {
                resize_frame(&first.frame, target_size, ResizeMode::default())
            };
            Ok((vec![img], Vec::new()))
        }
        WorldSessionInit::DatasetFrame { dataset_id, episode_id, frame } => {
            let (_, loaded) = datasets.open_dataset(dataset_id)?;
            let mut found = None;
            for sp in [&loaded.train, &loaded.val, &loaded.test] {
                for i in 0..sp.len() {
                    if sp.episode_id(i) == episode_id {
                        found = Some((sp, i));
                        break;
                    }
                }
                if found.is_some() {
                    break;
                }
            }
            let Some((sp, ep_idx)) = found else {
                return Err(err_episode_not_found(dataset_id, episode_id));
            };
            let len = sp.episode_len(ep_idx);
            let f = *frame as usize;
            if f >= len {
                return Err(err_episode_not_found(dataset_id, episode_id));
            }
            let start = f.saturating_sub(ctx_len.saturating_sub(1));
            let mut frames = Vec::with_capacity(f - start + 1);
            for idx in start..=f {
                let img = sp.get_frame(ep_idx, idx).map_err(|e| Error::internal(e.to_string()))?;
                frames.push(if [img.width, img.height] == target_size {
                    img
                } else {
                    resize_frame(&img, target_size, ResizeMode::default())
                });
            }
            let mut actions = Vec::new();
            // Seed context actions only when the model's recorded checkpoint `ActionSpace` exactly
            // matches the dataset's `ActionSpace` (same names/bounds, not just cardinality/dim).
            if f > start
                && model_action_space == Some(sp.action_space())
                && let Ok(trans) = sp.get_transitions(ep_idx)
            {
                let valid = match sp.action_space() {
                    ActionSpace::Discrete { names } if trans.actions_discrete.len() >= f => {
                        let slice = &trans.actions_discrete[start..f];
                        if slice.iter().all(|&a| (a as usize) < names.len()) {
                            actions.extend(slice.iter().map(|&a| Action::Discrete(a)));
                            true
                        } else {
                            false
                        }
                    }
                    ActionSpace::Continuous { dim, .. } if trans.actions_continuous.len() >= f * dim => {
                        let slice = &trans.actions_continuous[start * dim..f * dim];
                        if slice.iter().all(|v| v.is_finite()) {
                            for idx in start..f {
                                actions.push(Action::Continuous(
                                    trans.actions_continuous[idx * dim..(idx + 1) * dim].to_vec(),
                                ));
                            }
                            true
                        } else {
                            false
                        }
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
