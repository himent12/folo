//! Live interactive mock world sessions backed by the built-in `arena` / `breakout` / `drive`
//! environments (`Environment::clone_box` for non-mutating counterfactual branching rollouts).

use std::collections::{HashMap, VecDeque};
use std::sync::{Arc, Mutex};
use std::time::Instant;

use axum::http::StatusCode;
use folo_api::{
    CreateWorldSession, WorldActionSpace, WorldArch, WorldOdeSolver, WorldResetRequest, WorldRolloutBranch,
    WorldRolloutRequest, WorldRolloutResponse, WorldSession, WorldSessionInit, WorldStepFormat,
    WorldStepFrame, WorldStepRequest, WorldStepResponse,
};
use folo_data::world::{Action, ActionSpace, DoneFlag, EnvConfig, Environment, create_env};

use crate::error::{Error, Result};
use crate::store::ImageData;
use crate::util::{fnv1a, rfc3339, unique_id, unix_now};
use crate::world::envs::canonical_env;
use crate::world::sessions::{
    MAX_STEP_REPEAT, MAX_WORLD_SESSIONS, SESSION_FRAME_CACHE, SESSION_IDLE_TTL, decode_init_base64,
    format_session_frame, validate_rollout_bounds,
};
use crate::world::{
    action_space_to_data, encode_png, err_episode_not_found, err_invalid_config, err_session_limit,
    err_session_not_found, parse_solver, validate_action,
};

use super::MockWorlds;

#[derive(Default)]
pub(super) struct MockSessionPool {
    pub sessions: HashMap<String, Arc<Mutex<MockSession>>>,
    pub reserved: usize,
}

struct MockSlotGuard<'a> {
    pool: &'a Mutex<MockSessionPool>,
    committed: bool,
}

impl Drop for MockSlotGuard<'_> {
    fn drop(&mut self) {
        if !self.committed {
            let mut p = self.pool.lock().unwrap_or_else(|e| e.into_inner());
            p.reserved = p.reserved.saturating_sub(1);
        }
    }
}

pub(super) struct MockSession {
    pub id: String,
    pub model_id: String,
    pub arch: WorldArch,
    pub resolution: u32,
    pub width: u32,
    pub height: u32,
    pub memory_channels: u32,
    pub latent_space: bool,
    pub action_space: WorldActionSpace,
    pub data_action_space: ActionSpace,
    pub denoise_steps: u32,
    pub solver: WorldOdeSolver,
    pub predict_reward: bool,
    pub predict_done: bool,
    pub created: String,
    pub model_env_name: String,
    pub env: Box<dyn Environment>,
    pub step: u64,
    pub original_init: WorldSessionInit,
    pub original_seed: u64,
    pub frame_seq: u64,
    pub current_frame_key: String,
    pub current_png: Vec<u8>,
    pub frames: VecDeque<(String, Vec<u8>)>,
    pub last_used: Instant,
}

impl MockSession {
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
        format_session_frame(&self.id, [self.width, self.height], index, key, png, format)
    }

    fn to_api(&self, format: WorldStepFormat) -> WorldSession {
        WorldSession {
            id: self.id.clone(),
            model_id: self.model_id.clone(),
            arch: self.arch,
            resolution: self.resolution,
            action_space: self.action_space.clone(),
            denoise_steps: self.denoise_steps,
            solver: self.solver,
            step: self.step,
            created: self.created.clone(),
            frame: self.format_frame(self.step, &self.current_frame_key, &self.current_png, format),
            width: Some(self.width),
            height: Some(self.height),
            memory_channels: self.memory_channels,
            latent_space: self.latent_space,
        }
    }
}

impl MockWorlds {
    fn lookup_session(&self, id: &str) -> Result<Arc<Mutex<MockSession>>> {
        let mut pool = self.sessions.lock().unwrap_or_else(|p| p.into_inner());
        pool.sessions.retain(|_, s| s.try_lock().map_or(true, |g| g.last_used.elapsed() < SESSION_IDLE_TTL));
        pool.sessions.get(id).cloned().ok_or_else(|| err_session_not_found(id))
    }

    fn init_mock_env(
        &self,
        model_env_name: &str,
        model_action_space: &ActionSpace,
        size: [u32; 2],
        init: &WorldSessionInit,
        session_seed: u64,
    ) -> Result<(Box<dyn Environment>, Vec<u8>)> {
        let make_model_env = |seed: u64| -> Result<Box<dyn Environment>> {
            let mut sim = create_env(
                model_env_name,
                EnvConfig { resolution: size, max_steps: 4096, ..EnvConfig::default() },
            )
            .map_err(|e| Error::internal(e.to_string()))?;
            sim.reset(seed);
            Ok(sim)
        };
        match init {
            WorldSessionInit::EnvSeed { env, seed } => {
                let env_id = canonical_env(env)?;
                let mut sim = create_env(
                    env_id,
                    EnvConfig { resolution: size, max_steps: 4096, ..EnvConfig::default() },
                )
                .map_err(|e| Error::internal(e.to_string()))?;
                let first = sim.reset(*seed);
                let png = encode_png(&first.frame)?;
                // Keep stepping environment compatible with the model's action space (matching Real).
                let stepper =
                    if &sim.action_space() == model_action_space { sim } else { make_model_env(*seed)? };
                Ok((stepper, png))
            }
            WorldSessionInit::DatasetFrame { dataset_id, episode_id, frame } => {
                let ds = self.find_dataset(dataset_id)?;
                let ep_idx = ds
                    .parse_episode_idx(episode_id)
                    .ok_or_else(|| err_episode_not_found(dataset_id, episode_id))?;
                let (frames, _, _, _) = ds.rollout_episode(ep_idx)?;
                let img = frames
                    .get(*frame as usize)
                    .ok_or_else(|| err_episode_not_found(dataset_id, episode_id))?;
                let sim_seed = folo_data::mix_seed(&[ds.seed, ep_idx, *frame as u64]);
                let mut sim = create_env(
                    &ds.env_name,
                    EnvConfig { resolution: size, max_steps: 4096, ..EnvConfig::default() },
                )
                .map_err(|e| Error::internal(e.to_string()))?;
                let stepper = if &sim.action_space() == model_action_space {
                    sim.reset(sim_seed);
                    sim
                } else {
                    make_model_env(sim_seed)?
                };
                Ok((stepper, encode_png(img)?))
            }
            WorldSessionInit::FrameBase64 { png_base64 } => {
                let img = decode_init_base64(png_base64, size)?;
                let sim = make_model_env(session_seed)?;
                Ok((sim, encode_png(&img)?))
            }
        }
    }

    pub(super) fn create_session_impl(&self, req: CreateWorldSession) -> Result<WorldSession> {
        let mut slot = {
            let mut pool = self.sessions.lock().unwrap_or_else(|p| p.into_inner());
            pool.sessions
                .retain(|_, s| s.try_lock().map_or(true, |g| g.last_used.elapsed() < SESSION_IDLE_TTL));
            if pool.sessions.len() + pool.reserved >= MAX_WORLD_SESSIONS {
                return Err(err_session_limit(MAX_WORLD_SESSIONS));
            }
            pool.reserved += 1;
            MockSlotGuard { pool: &self.sessions, committed: false }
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

        let entry = if let Some(run_id) = run_id_arg {
            let r = self.find_run(run_id)?;
            let run = r.state.lock().unwrap_or_else(|p| p.into_inner()).run.clone();
            if !run.has_checkpoint {
                return Err(Error::new(
                    StatusCode::NOT_FOUND,
                    "world_model_not_found",
                    format!("world run '{run_id}' has no checkpoint saved yet"),
                ));
            }
            let ds = self.find_dataset(&run.config.dataset_id)?;
            let is_last = req.checkpoint.as_deref() == Some("last");
            let [w, h] = run.config.resolved_size();
            super::MockModelEntry {
                model: folo_api::WorldModel {
                    id: crate::world::runs::world_run_model_id(run_id, is_last),
                    name: run.name,
                    arch: run.config.arch,
                    imgsz: w.max(h),
                    context_frames: run.config.context_frames,
                    denoise_steps: run.config.denoise_steps,
                    solver: run.config.solver,
                    action_space: ds.meta.action_space,
                    predict_reward: run.config.predict_reward,
                    predict_done: run.config.predict_done,
                    params: 3_420_000,
                    bytes: 13_698_432,
                    created: run.created,
                    run_id: Some(run.id),
                    dataset_id: Some(run.config.dataset_id),
                    eval: None,
                    precision: Some(folo_api::ModelPrecision::F32),
                    path: None,
                    width: Some(w),
                    height: Some(h),
                    memory_channels: run.config.memory_channels,
                    latent_space: run.config.vae_id.is_some(),
                },
                env_name: ds.env_name,
                is_vae: false,
                vae_config: None,
            }
        } else {
            let entry = self.find_model(model_id_arg)?;
            if entry.is_vae {
                return Err(err_invalid_config(format!(
                    "model '{model_id_arg}' is a `{}` spatial VAE, not a runnable world model",
                    folo_world::WORLD_VAE_TASK
                )));
            }
            entry
        };
        let solver = match req.solver {
            Some(s) => {
                parse_solver(s)?;
                s
            }
            None => entry.model.solver,
        };
        let denoise_steps = match req.denoise_steps {
            Some(n) if (1..=128).contains(&n) => n,
            Some(_) => return Err(err_invalid_config("denoise_steps must be in 1..=128")),
            None => entry.model.denoise_steps,
        };

        let data_action_space = action_space_to_data(&entry.model.action_space)?;
        let action_space = entry.model.action_space.clone();
        let width = entry.model.width.unwrap_or(entry.model.imgsz).max(32);
        let height = entry.model.height.unwrap_or(entry.model.imgsz).max(32);
        let resolution = width.max(height);
        let (env, initial_png) =
            self.init_mock_env(&entry.env_name, &data_action_space, [width, height], &req.init, req.seed)?;

        let mut pool = self.sessions.lock().unwrap_or_else(|p| p.into_inner());
        let id = unique_id("ws", fnv1a(entry.model.id.as_bytes()) ^ unix_now().to_bits(), |c| {
            pool.sessions.contains_key(c)
        });
        let mut frames = VecDeque::with_capacity(16);
        frames.push_back(("0".to_string(), initial_png.clone()));
        let sess = MockSession {
            id: id.clone(),
            model_id: entry.model.id,
            arch: entry.model.arch,
            resolution,
            width,
            height,
            memory_channels: entry.model.memory_channels,
            latent_space: entry.model.latent_space,
            action_space,
            data_action_space,
            denoise_steps,
            solver,
            predict_reward: entry.model.predict_reward,
            predict_done: entry.model.predict_done,
            created: rfc3339(unix_now()),
            model_env_name: entry.env_name,
            env,
            step: 0,
            original_init: req.init,
            original_seed: req.seed,
            frame_seq: 0,
            current_frame_key: "0".to_string(),
            current_png: initial_png,
            frames,
            last_used: Instant::now(),
        };
        let api = sess.to_api(req.format);
        pool.sessions.insert(id, Arc::new(Mutex::new(sess)));
        pool.reserved = pool.reserved.saturating_sub(1);
        slot.committed = true;
        Ok(api)
    }

    pub(super) fn get_session_impl(&self, id: &str) -> Result<WorldSession> {
        let handle = self.lookup_session(id)?;
        let mut s = handle.lock().unwrap_or_else(|p| p.into_inner());
        s.last_used = Instant::now();
        Ok(s.to_api(WorldStepFormat::Url))
    }

    pub(super) fn step_session_impl(&self, id: &str, req: WorldStepRequest) -> Result<WorldStepResponse> {
        if !(1..=MAX_STEP_REPEAT).contains(&req.steps) {
            return Err(Error::new(
                StatusCode::BAD_REQUEST,
                "invalid_body",
                format!("steps must be in 1..={MAX_STEP_REPEAT}"),
            ));
        }
        if let Some(s) = req.solver {
            parse_solver(s)?;
        }
        if let Some(n) = req.denoise_steps
            && !(1..=128).contains(&n)
        {
            return Err(err_invalid_config("denoise_steps must be in 1..=128"));
        }
        let handle = self.lookup_session(id)?;
        let mut s = handle.lock().unwrap_or_else(|p| p.into_inner());
        s.last_used = Instant::now();
        let action = validate_action(&s.data_action_space, &req.action)?;

        let t0 = Instant::now();
        let mut last = None;
        for _ in 0..req.steps {
            last = Some(s.env.step(&action));
            s.step += 1;
        }
        let out = last.expect("steps >= 1");
        let png = encode_png(&out.frame)?;
        let latency_ms = t0.elapsed().as_secs_f64() * 1e3;

        let key = s.next_key();
        s.cache_frame(key.clone(), png.clone());
        s.current_frame_key = key.clone();
        s.current_png = png.clone();
        let frame = s.format_frame(s.step, &key, &png, req.format);

        Ok(WorldStepResponse {
            session_id: s.id.clone(),
            step: s.step,
            frame,
            reward: s.predict_reward.then_some(out.reward),
            done: s.predict_done.then_some(matches!(out.done, DoneFlag::Terminated | DoneFlag::Truncated)),
            latency_ms,
        })
    }

    pub(super) fn reset_session_impl(&self, id: &str, req: WorldResetRequest) -> Result<WorldSession> {
        let handle = self.lookup_session(id)?;
        let mut s = handle.lock().unwrap_or_else(|p| p.into_inner());
        s.last_used = Instant::now();

        let init = req.init.unwrap_or_else(|| s.original_init.clone());
        let seed = req.seed.unwrap_or(s.original_seed);
        let (env, png) =
            self.init_mock_env(&s.model_env_name, &s.data_action_space, [s.width, s.height], &init, seed)?;
        s.env = env;
        s.step = 0;
        let key = s.next_key();
        s.cache_frame(key.clone(), png.clone());
        s.current_frame_key = key;
        s.current_png = png;
        Ok(s.to_api(req.format))
    }

    pub(super) fn rollout_session_impl(
        &self,
        id: &str,
        req: WorldRolloutRequest,
    ) -> Result<WorldRolloutResponse> {
        validate_rollout_bounds(&req.branches)?;
        if let Some(s) = req.solver {
            parse_solver(s)?;
        }
        if let Some(n) = req.denoise_steps
            && !(1..=128).contains(&n)
        {
            return Err(err_invalid_config("denoise_steps must be in 1..=128"));
        }
        let handle = self.lookup_session(id)?;
        let mut s = handle.lock().unwrap_or_else(|p| p.into_inner());
        s.last_used = Instant::now();

        let mut validated = Vec::with_capacity(req.branches.len());
        for branch in &req.branches {
            let mut acts: Vec<Action> = Vec::with_capacity(branch.len());
            for a in branch {
                acts.push(validate_action(&s.data_action_space, a)?);
            }
            validated.push(acts);
        }

        let start_step = s.step;
        let session_id = s.id.clone();
        let size = [s.width, s.height];
        let predict_reward = s.predict_reward;
        let predict_done = s.predict_done;
        let mut next_seq = s.frame_seq;
        let mut staged_frames: Vec<(String, Vec<u8>)> = Vec::new();

        let t0 = Instant::now();
        let mut out_branches = Vec::with_capacity(validated.len());
        for (b_idx, acts) in validated.iter().enumerate() {
            let mut fork = s.env.clone_box();
            let mut frames = Vec::with_capacity(acts.len());
            let mut rewards = predict_reward.then(|| Vec::with_capacity(acts.len()));
            let mut dones = predict_done.then(|| Vec::with_capacity(acts.len()));
            for (step_offset, act) in acts.iter().enumerate() {
                let step_out = fork.step(act);
                let png = if req.format == WorldStepFormat::None {
                    Vec::new()
                } else {
                    encode_png(&step_out.frame)?
                };
                let key = if req.format == WorldStepFormat::Url {
                    next_seq += 1;
                    next_seq.to_string()
                } else {
                    String::new()
                };
                frames.push(format_session_frame(
                    &session_id,
                    size,
                    start_step + step_offset as u64 + 1,
                    &key,
                    &png,
                    req.format,
                ));
                if req.format == WorldStepFormat::Url {
                    staged_frames.push((key, png));
                }
                if let Some(ref mut rv) = rewards {
                    rv.push(step_out.reward);
                }
                if let Some(ref mut dv) = dones {
                    dv.push(matches!(step_out.done, DoneFlag::Terminated | DoneFlag::Truncated));
                }
            }
            out_branches.push(WorldRolloutBranch { index: b_idx as u32, frames, rewards, dones });
        }

        if req.format == WorldStepFormat::Url {
            s.frame_seq = next_seq;
            for (k, png) in staged_frames {
                s.cache_frame(k, png);
            }
        }

        Ok(WorldRolloutResponse {
            session_id,
            start_step,
            branches: out_branches,
            latency_ms: t0.elapsed().as_secs_f64() * 1e3,
        })
    }

    pub(super) fn session_frame_impl(&self, id: &str, key: &str) -> Result<ImageData> {
        let handle = self.lookup_session(id)?;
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

    pub(super) fn delete_session_impl(&self, id: &str) -> Result<()> {
        let mut pool = self.sessions.lock().unwrap_or_else(|p| p.into_inner());
        pool.sessions.remove(id).map(|_| ()).ok_or_else(|| err_session_not_found(id))
    }
}
