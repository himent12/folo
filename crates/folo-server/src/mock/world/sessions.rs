//! Live interactive mock world sessions backed by the built-in `arena` / `breakout` / `drive`
//! environments (`Environment::clone_box` for non-mutating counterfactual branching rollouts).

use std::time::Instant;

use axum::http::StatusCode;
use folo_api::{
    CreateWorldSession, WorldActionSpace, WorldArch, WorldOdeSolver, WorldResetRequest, WorldRolloutRequest,
    WorldRolloutResponse, WorldSession, WorldSessionInit, WorldStepFormat, WorldStepRequest,
    WorldStepResponse,
};
use folo_data::world::{ActionSpace, DoneFlag, EnvConfig, Environment, create_env};

use crate::error::{Error, Result};
use crate::store::ImageData;
use crate::util::{rfc3339, unix_now};
use crate::world::envs::canonical_env;
use crate::world::sessions::{
    BoundedSessionPool, MAX_WORLD_SESSIONS, RolloutSpec, SESSION_IDLE_TTL, SessionActivity, SessionFrames,
    SessionTarget, decode_init_base64, format_session_frame, parse_session_target, run_rollout_branches,
    validate_rollout_actions, validate_rollout_bounds, validate_step_repeat,
};
use crate::world::{
    action_space_to_data, encode_png, err_episode_not_found, err_invalid_config, parse_solver,
    validate_action,
};

use super::MockWorlds;

pub(super) struct MockSession {
    id: String,
    model_id: String,
    arch: WorldArch,
    size: [u32; 2],
    memory_channels: u32,
    latent_space: bool,
    action_space: WorldActionSpace,
    data_action_space: ActionSpace,
    denoise_steps: u32,
    solver: WorldOdeSolver,
    predict_reward: bool,
    predict_done: bool,
    created: String,
    model_env_name: String,
    env: Box<dyn Environment>,
    step: u64,
    original_init: WorldSessionInit,
    original_seed: u64,
    frames: SessionFrames,
    last_used: Instant,
}

impl SessionActivity for MockSession {
    fn last_used(&self) -> Instant {
        self.last_used
    }
}

impl MockSession {
    fn to_api(&self, format: WorldStepFormat) -> WorldSession {
        WorldSession {
            id: self.id.clone(),
            model_id: self.model_id.clone(),
            arch: self.arch,
            resolution: self.size[0].max(self.size[1]),
            action_space: self.action_space.clone(),
            denoise_steps: self.denoise_steps,
            solver: self.solver,
            step: self.step,
            created: self.created.clone(),
            frame: self.frames.current_frame(&self.id, self.size, self.step, format),
            width: Some(self.size[0]),
            height: Some(self.size[1]),
            memory_channels: self.memory_channels,
            latent_space: self.latent_space,
        }
    }
}

pub(super) fn new_mock_session_pool() -> BoundedSessionPool<MockSession> {
    BoundedSessionPool::new(MAX_WORLD_SESSIONS, SESSION_IDLE_TTL)
}

impl MockWorlds {
    fn init_mock_env(
        &self,
        model_env_name: &str,
        model_action_space: &ActionSpace,
        size: [u32; 2],
        init: &WorldSessionInit,
        session_seed: u64,
    ) -> Result<(Box<dyn Environment>, Vec<u8>)> {
        let make_env = |name: &str, seed: u64| -> Result<(Box<dyn Environment>, folo_data::Image)> {
            let mut sim =
                create_env(name, EnvConfig { resolution: size, max_steps: 4096, ..EnvConfig::default() })
                    .map_err(|e| Error::internal(e.to_string()))?;
            let first = sim.reset(seed);
            Ok((sim, first.frame))
        };
        let match_stepper = |sim: Box<dyn Environment>, seed: u64| -> Result<Box<dyn Environment>> {
            if &sim.action_space() == model_action_space {
                Ok(sim)
            } else {
                Ok(make_env(model_env_name, seed)?.0)
            }
        };
        match init {
            WorldSessionInit::EnvSeed { env, seed } => {
                let (sim, frame) = make_env(canonical_env(env)?, *seed)?;
                Ok((match_stepper(sim, *seed)?, encode_png(&frame)?))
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
                let (sim, _) = make_env(&ds.env_name, sim_seed)?;
                Ok((match_stepper(sim, sim_seed)?, encode_png(img)?))
            }
            WorldSessionInit::FrameBase64 { png_base64 } => {
                let img = decode_init_base64(png_base64, size)?;
                Ok((make_env(model_env_name, session_seed)?.0, encode_png(&img)?))
            }
        }
    }

    pub(super) fn create_session_impl(&self, req: CreateWorldSession) -> Result<WorldSession> {
        let mut slot = self.sessions.reserve()?;
        let entry = match parse_session_target(&req)? {
            SessionTarget::Run { id: run_id, checkpoint } => {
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
                let model_id = crate::world::runs::world_run_model_id(run_id, checkpoint == Some("last"));
                super::runs::model_entry_from_run(model_id, &run.id, &run.name, &run.config, &ds, run.created)
            }
            SessionTarget::Model(model_id_arg) => {
                let entry = self.find_model(model_id_arg)?;
                if entry.is_vae {
                    return Err(err_invalid_config(format!(
                        "model '{model_id_arg}' is a `{}` spatial VAE, not a runnable world model",
                        folo_world::WORLD_VAE_TASK
                    )));
                }
                entry
            }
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
        let size = [
            entry.model.width.unwrap_or(entry.model.imgsz).max(32),
            entry.model.height.unwrap_or(entry.model.imgsz).max(32),
        ];
        let (env, initial_png) =
            self.init_mock_env(&entry.env_name, &data_action_space, size, &req.init, req.seed)?;
        let seed_key = entry.model.id.clone();
        Ok(self.sessions.commit(&mut slot, &seed_key, |id| {
            let sess = MockSession {
                id,
                model_id: entry.model.id,
                arch: entry.model.arch,
                size,
                memory_channels: entry.model.memory_channels,
                latent_space: entry.model.latent_space,
                action_space: entry.model.action_space,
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
                frames: SessionFrames::new(initial_png),
                last_used: Instant::now(),
            };
            let api = sess.to_api(req.format);
            (sess, api)
        }))
    }

    pub(super) fn get_session_impl(&self, id: &str) -> Result<WorldSession> {
        let handle = self.sessions.lookup(id)?;
        let mut s = handle.lock().unwrap_or_else(|p| p.into_inner());
        s.last_used = Instant::now();
        Ok(s.to_api(WorldStepFormat::Url))
    }

    pub(super) fn step_session_impl(&self, id: &str, req: WorldStepRequest) -> Result<WorldStepResponse> {
        validate_step_repeat(req.steps)?;
        if let Some(s) = req.solver {
            parse_solver(s)?;
        }
        if let Some(n) = req.denoise_steps
            && !(1..=128).contains(&n)
        {
            return Err(err_invalid_config("denoise_steps must be in 1..=128"));
        }
        let handle = self.sessions.lookup(id)?;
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
        let key = s.frames.push_current(png.clone());
        let frame = format_session_frame(&s.id, s.size, s.step, &key, &png, req.format);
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
        let handle = self.sessions.lookup(id)?;
        let mut s = handle.lock().unwrap_or_else(|p| p.into_inner());
        s.last_used = Instant::now();
        let init = req.init.unwrap_or_else(|| s.original_init.clone());
        let seed = req.seed.unwrap_or(s.original_seed);
        let (env, png) = self.init_mock_env(&s.model_env_name, &s.data_action_space, s.size, &init, seed)?;
        (s.env, s.step) = (env, 0);
        s.frames.push_current(png);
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
        let handle = self.sessions.lookup(id)?;
        let mut s = handle.lock().unwrap_or_else(|p| p.into_inner());
        s.last_used = Instant::now();
        let validated = validate_rollout_actions(&s.data_action_space, &req.branches)?;
        let spec = RolloutSpec {
            session_id: &s.id.clone(),
            size: s.size,
            start_step: s.step,
            start_seq: s.frames.seq,
            format: req.format,
            predict_reward: s.predict_reward,
            predict_done: s.predict_done,
        };
        let t0 = Instant::now();
        let (branches, next_seq, staged) = run_rollout_branches(
            &spec,
            &validated,
            |fork: &mut Box<dyn Environment>, acts, emit| {
                for (offset, act) in acts.iter().enumerate() {
                    let out = fork.step(act);
                    let png = if req.format == WorldStepFormat::None {
                        Vec::new()
                    } else {
                        encode_png(&out.frame)?
                    };
                    emit(
                        offset,
                        png,
                        out.reward,
                        matches!(out.done, DoneFlag::Terminated | DoneFlag::Truncated),
                    );
                }
                Ok(())
            },
            || Ok(s.env.clone_box()),
        )?;
        if req.format == WorldStepFormat::Url {
            s.frames.commit_staged(next_seq, staged);
        }
        Ok(WorldRolloutResponse {
            session_id: s.id.clone(),
            start_step: s.step,
            branches,
            latency_ms: t0.elapsed().as_secs_f64() * 1e3,
        })
    }

    pub(super) fn session_frame_impl(&self, id: &str, key: &str) -> Result<ImageData> {
        let handle = self.sessions.lookup(id)?;
        let mut s = handle.lock().unwrap_or_else(|p| p.into_inner());
        s.last_used = Instant::now();
        s.frames.get(id, key)
    }

    pub(super) fn delete_session_impl(&self, id: &str) -> Result<()> {
        self.sessions.delete(id)
    }
}
