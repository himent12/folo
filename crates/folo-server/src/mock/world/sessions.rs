//! Live interactive mock world sessions backed by the built-in `arena` / `breakout` / `drive`
//! environments (`Environment::clone_box` for non-mutating counterfactual branching rollouts).

use std::collections::VecDeque;
use std::sync::{Arc, Mutex};
use std::time::Instant;

use axum::http::StatusCode;
use base64::Engine as _;
use base64::engine::general_purpose::STANDARD as BASE64;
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
    validate_rollout_bounds,
};
use crate::world::{
    action_space_to_api, encode_png, err_episode_not_found, err_invalid_config, err_session_limit,
    err_session_not_found, parse_solver, validate_action,
};

use super::MockWorlds;

pub(super) struct MockSession {
    pub id: String,
    pub model_id: String,
    pub arch: WorldArch,
    pub resolution: u32,
    pub action_space: WorldActionSpace,
    pub data_action_space: ActionSpace,
    pub denoise_steps: u32,
    pub solver: WorldOdeSolver,
    pub predict_reward: bool,
    pub predict_done: bool,
    pub created: String,
    pub env_name: String,
    pub env: Box<dyn Environment>,
    pub step: u64,
    pub default_init: WorldSessionInit,
    pub default_seed: u64,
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
        let (url, png_base64) = match format {
            WorldStepFormat::Url => (Some(format!("/api/world/sessions/{}/frames/{key}", self.id)), None),
            WorldStepFormat::Base64 => (None, Some(BASE64.encode(png))),
            WorldStepFormat::None => (None, None),
        };
        WorldStepFrame { index, width: self.resolution, height: self.resolution, url, png_base64 }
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
        }
    }
}

impl MockWorlds {
    fn lookup_session(&self, id: &str) -> Result<Arc<Mutex<MockSession>>> {
        let mut pool = self.sessions.lock().unwrap_or_else(|p| p.into_inner());
        pool.retain(|_, s| s.try_lock().map_or(true, |g| g.last_used.elapsed() < SESSION_IDLE_TTL));
        pool.get(id).cloned().ok_or_else(|| err_session_not_found(id))
    }

    fn init_mock_env(
        &self,
        default_env: &str,
        resolution: u32,
        init: &WorldSessionInit,
        session_seed: u64,
    ) -> Result<(Box<dyn Environment>, Vec<u8>)> {
        match init {
            WorldSessionInit::EnvSeed { env, seed } => {
                let env_id = canonical_env(env)?;
                let mut sim = create_env(
                    env_id,
                    EnvConfig {
                        resolution: [resolution, resolution],
                        max_steps: 4096,
                        ..EnvConfig::default()
                    },
                )
                .map_err(|e| Error::internal(e.to_string()))?;
                let first = sim.reset(*seed);
                Ok((sim, encode_png(&first.frame)?))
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
                let mut sim = create_env(
                    &ds.env_name,
                    EnvConfig {
                        resolution: [resolution, resolution],
                        max_steps: 4096,
                        ..EnvConfig::default()
                    },
                )
                .map_err(|e| Error::internal(e.to_string()))?;
                sim.reset(folo_data::mix_seed(&[ds.seed, ep_idx, *frame as u64]));
                Ok((sim, encode_png(img)?))
            }
            WorldSessionInit::FrameBase64 { png_base64 } => {
                let img = decode_init_base64(png_base64, [resolution, resolution])?;
                let mut sim = create_env(
                    default_env,
                    EnvConfig {
                        resolution: [resolution, resolution],
                        max_steps: 4096,
                        ..EnvConfig::default()
                    },
                )
                .map_err(|e| Error::internal(e.to_string()))?;
                sim.reset(session_seed);
                Ok((sim, encode_png(&img)?))
            }
        }
    }

    pub(super) fn create_session_impl(&self, req: CreateWorldSession) -> Result<WorldSession> {
        let entry = self.find_model(&req.model_id)?;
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

        let (env, initial_png) =
            self.init_mock_env(&entry.env_name, entry.model.imgsz.max(32), &req.init, req.seed)?;
        let data_action_space = env.action_space();
        let action_space = action_space_to_api(&data_action_space);
        let env_name = env.name().to_string();

        let mut pool = self.sessions.lock().unwrap_or_else(|p| p.into_inner());
        pool.retain(|_, s| s.try_lock().map_or(true, |g| g.last_used.elapsed() < SESSION_IDLE_TTL));
        if pool.len() >= MAX_WORLD_SESSIONS {
            return Err(err_session_limit(MAX_WORLD_SESSIONS));
        }
        let id =
            unique_id("ws", fnv1a(req.model_id.as_bytes()) ^ unix_now().to_bits(), |c| pool.contains_key(c));
        let mut frames = VecDeque::with_capacity(16);
        frames.push_back(("0".to_string(), initial_png.clone()));
        let sess = MockSession {
            id: id.clone(),
            model_id: entry.model.id,
            arch: entry.model.arch,
            resolution: entry.model.imgsz.max(32),
            action_space,
            data_action_space,
            denoise_steps,
            solver,
            predict_reward: entry.model.predict_reward,
            predict_done: entry.model.predict_done,
            created: rfc3339(unix_now()),
            env_name,
            env,
            step: 0,
            default_init: req.init,
            default_seed: req.seed,
            frame_seq: 0,
            current_frame_key: "0".to_string(),
            current_png: initial_png,
            frames,
            last_used: Instant::now(),
        };
        let api = sess.to_api(req.format);
        pool.insert(id, Arc::new(Mutex::new(sess)));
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

        let init = req.init.unwrap_or_else(|| s.default_init.clone());
        let seed = req.seed.unwrap_or(s.default_seed);
        let (env, png) = self.init_mock_env(&s.env_name, s.resolution, &init, seed)?;
        s.data_action_space = env.action_space();
        s.action_space = action_space_to_api(&s.data_action_space);
        s.env_name = env.name().to_string();
        s.env = env;
        s.step = 0;
        s.default_init = init;
        s.default_seed = seed;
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
        let t0 = Instant::now();
        let mut out_branches = Vec::with_capacity(validated.len());
        for (b_idx, acts) in validated.iter().enumerate() {
            let mut fork = s.env.clone_box();
            let mut frames = Vec::with_capacity(acts.len());
            let mut rewards = s.predict_reward.then(|| Vec::with_capacity(acts.len()));
            let mut dones = s.predict_done.then(|| Vec::with_capacity(acts.len()));
            for (step_offset, act) in acts.iter().enumerate() {
                let step_out = fork.step(act);
                let png = encode_png(&step_out.frame)?;
                let key = s.next_key();
                if req.format == WorldStepFormat::Url {
                    s.cache_frame(key.clone(), png.clone());
                }
                frames.push(s.format_frame(start_step + step_offset as u64 + 1, &key, &png, req.format));
                if let Some(ref mut rv) = rewards {
                    rv.push(step_out.reward);
                }
                if let Some(ref mut dv) = dones {
                    dv.push(matches!(step_out.done, DoneFlag::Terminated | DoneFlag::Truncated));
                }
            }
            out_branches.push(WorldRolloutBranch { index: b_idx as u32, frames, rewards, dones });
        }
        Ok(WorldRolloutResponse {
            session_id: s.id.clone(),
            start_step,
            branches: out_branches,
            latency_ms: t0.elapsed().as_secs_f64() * 1e3,
        })
    }

    pub(super) fn session_frame_impl(&self, id: &str, key: &str) -> Result<ImageData> {
        let handle = self.lookup_session(id)?;
        let mut s = handle.lock().unwrap_or_else(|p| p.into_inner());
        s.last_used = Instant::now();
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
        pool.remove(id).map(|_| ()).ok_or_else(|| err_session_not_found(id))
    }
}
