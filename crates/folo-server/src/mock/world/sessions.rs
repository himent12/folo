//! Live interactive mock world sessions backed by the built-in `arena` / `breakout` / `drive`
//! environments (`Environment::clone_box` for non-mutating counterfactual branching rollouts).

use std::time::Instant;

use axum::http::StatusCode;
use folo_api::{
    CreateWorldSession, WorldOdeSolver, WorldResetRequest, WorldRolloutRequest, WorldRolloutResponse,
    WorldSession, WorldSessionInit, WorldStepFormat, WorldStepRequest, WorldStepResponse,
};
use folo_data::world::{ActionSpace, EnvConfig, Environment, create_env};

use crate::error::{Error, Result};
use crate::store::ImageData;
use crate::util::{lock_m, rfc3339, unix_now};
use crate::world::envs::canonical_env;
use crate::world::sessions::{
    BoundedSessionPool, MAX_WORLD_SESSIONS, SESSION_IDLE_TTL, SessionActivity, SessionFrames, SessionHeader,
    SessionTarget, decode_init_base64, is_terminal_done, parse_session_target, run_rollout_branches,
    validate_rollout_actions, validate_rollout_bounds, validate_sample_overrides, validate_step_repeat,
};
use crate::world::{
    action_space_to_data, encode_png, err_episode_not_found, err_invalid_config, validate_action,
};

use super::MockWorlds;

pub(super) struct MockSession {
    h: SessionHeader,
    denoise_steps: u32,
    solver: WorldOdeSolver,
    model_env_name: String,
    env: Box<dyn Environment>,
    step: u64,
}

impl SessionActivity for MockSession {
    fn touch(&mut self) -> Instant {
        self.h.last_used = Instant::now();
        self.h.last_used
    }
    fn last_used(&self) -> Instant {
        self.h.last_used
    }
}

impl MockSession {
    fn to_api(&self, format: WorldStepFormat) -> WorldSession {
        self.h.to_api(self.step, self.denoise_steps, self.solver, format)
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
        let slot = self.sessions.reserve()?;
        let entry = match parse_session_target(&req)? {
            SessionTarget::Run { id: run_id, checkpoint } => {
                let r = self.find_run(run_id)?;
                let run = lock_m(&r.state).run.clone();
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
        let (denoise_opt, _) = validate_sample_overrides(req.denoise_steps, req.solver)?;
        let solver = req.solver.unwrap_or(entry.model.solver);
        let denoise_steps = denoise_opt.unwrap_or(entry.model.denoise_steps);

        let data_action_space = action_space_to_data(&entry.model.action_space)?;
        let size = [
            entry.model.width.unwrap_or(entry.model.imgsz).max(32),
            entry.model.height.unwrap_or(entry.model.imgsz).max(32),
        ];
        let (env, initial_png) =
            self.init_mock_env(&entry.env_name, &data_action_space, size, &req.init, req.seed)?;
        let seed_key = entry.model.id.clone();
        Ok(self.sessions.commit(slot, &seed_key, |id| {
            let sess = MockSession {
                h: SessionHeader {
                    id,
                    model_id: entry.model.id,
                    arch: entry.model.arch,
                    size,
                    memory_channels: entry.model.memory_channels,
                    latent_space: entry.model.latent_space,
                    action_space: entry.model.action_space,
                    data_action_space,
                    predict_reward: entry.model.predict_reward,
                    predict_done: entry.model.predict_done,
                    created: rfc3339(unix_now()),
                    original_init: req.init,
                    original_seed: req.seed,
                    frames: SessionFrames::new(initial_png),
                    last_used: Instant::now(),
                },
                denoise_steps,
                solver,
                model_env_name: entry.env_name,
                env,
                step: 0,
            };
            let api = sess.to_api(req.format);
            (sess, api)
        }))
    }

    pub(super) fn get_session_impl(&self, id: &str) -> Result<WorldSession> {
        self.sessions.with(id, |s| Ok(s.to_api(WorldStepFormat::Url)))
    }

    pub(super) fn step_session_impl(&self, id: &str, req: WorldStepRequest) -> Result<WorldStepResponse> {
        validate_step_repeat(req.steps)?;
        validate_sample_overrides(req.denoise_steps, req.solver)?;
        self.sessions.with(id, |s| {
            let action = validate_action(&s.h.data_action_space, &req.action)?;
            let t0 = Instant::now();
            let mut last = None;
            for _ in 0..req.steps {
                last = Some(s.env.step(&action));
                s.step += 1;
            }
            let out = last.expect("steps >= 1");
            let png = encode_png(&out.frame)?;
            let latency_ms = t0.elapsed().as_secs_f64() * 1e3;
            let (reward, done) = (
                s.h.predict_reward.then_some(out.reward),
                s.h.predict_done.then_some(is_terminal_done(out.done)),
            );
            Ok(s.h.finish_step(s.step, png, req.format, reward, done, latency_ms))
        })
    }

    pub(super) fn reset_session_impl(&self, id: &str, req: WorldResetRequest) -> Result<WorldSession> {
        self.sessions.with(id, |s| {
            let (init, seed, format) = s.h.reset_target(req);
            let (env, png) =
                self.init_mock_env(&s.model_env_name, &s.h.data_action_space, s.h.size, &init, seed)?;
            (s.env, s.step) = (env, 0);
            s.h.frames.push_current(png);
            Ok(s.to_api(format))
        })
    }

    pub(super) fn rollout_session_impl(
        &self,
        id: &str,
        req: WorldRolloutRequest,
    ) -> Result<WorldRolloutResponse> {
        validate_rollout_bounds(&req.branches)?;
        validate_sample_overrides(req.denoise_steps, req.solver)?;
        self.sessions.with(id, |s| {
            let validated = validate_rollout_actions(&s.h.data_action_space, &req.branches)?;
            let spec = s.h.rollout_spec(s.step, req.format);
            let t0 = Instant::now();
            let batch = run_rollout_branches(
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
                        emit(offset, png, out.reward, is_terminal_done(out.done));
                    }
                    Ok(())
                },
                || Ok(s.env.clone_box()),
            )?;
            Ok(s.h.finish_rollout(s.step, req.format, batch, t0.elapsed().as_secs_f64() * 1e3))
        })
    }

    pub(super) fn session_frame_impl(&self, id: &str, key: &str) -> Result<ImageData> {
        self.sessions.with(id, |s| s.h.frames.get(id, key))
    }

    pub(super) fn delete_session_impl(&self, id: &str) -> Result<()> {
        self.sessions.delete(id)
    }
}
