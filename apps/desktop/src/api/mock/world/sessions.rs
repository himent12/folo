//! Live interactive mock world sessions backed by `folo_data::world::Environment` (`arena`,
//! `breakout`, `drive`), supporting real PNG rendering, rewards/dones, and non-mutating
//! counterfactual branching rollouts via `clone_box()`.

use std::collections::VecDeque;

use folo_data::world::{ActionSpace, DoneFlag, EnvConfig, Environment, create_env};

use crate::api::time;
use crate::api::*;
use crate::synth::hash;

use super::{
    MockWorldDataset, MockWorlds, action_space_to_data, canonical_env, encode_png, err, validate_action,
};

const MAX_SESSIONS: usize = 32;
const FRAME_CACHE_CAP: usize = 96;

pub(super) struct MockWorldSession {
    id: String,
    model_id: String,
    arch: WorldArch,
    resolution: u32,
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
    frame_seq: u64,
    current_key: String,
    current_png: Vec<u8>,
    frames: VecDeque<(String, Vec<u8>)>,
}

impl MockWorldSession {
    fn next_key(&mut self) -> String {
        self.frame_seq += 1;
        self.frame_seq.to_string()
    }

    fn cache_frame(&mut self, key: String, png: Vec<u8>) {
        if self.frames.len() >= FRAME_CACHE_CAP {
            self.frames.pop_front();
        }
        self.frames.push_back((key, png));
    }

    fn frame_meta(&self, index: u64, key: &str) -> WorldStepFrame {
        WorldStepFrame {
            index,
            width: self.resolution,
            height: self.resolution,
            url: Some(format!("/api/world/sessions/{}/frames/{key}", self.id)),
            png_base64: None,
        }
    }

    fn to_api(&self) -> WorldSession {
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
            frame: self.frame_meta(self.step, &self.current_key),
        }
    }
}

impl MockWorlds {
    fn init_env(
        datasets: &[MockWorldDataset],
        model_env_name: &str,
        model_space: &ActionSpace,
        resolution: u32,
        init: &WorldSessionInit,
        seed: u64,
    ) -> ApiResult<(Box<dyn Environment>, Vec<u8>)> {
        let make_model_env = |s: u64| -> ApiResult<Box<dyn Environment>> {
            let mut sim = create_env(
                model_env_name,
                EnvConfig { resolution: [resolution, resolution], max_steps: 4096, ..EnvConfig::default() },
            )
            .map_err(|e| err("internal", e.to_string()))?;
            sim.reset(s);
            Ok(sim)
        };
        match init {
            WorldSessionInit::EnvSeed { env, seed: env_seed } => {
                let env_id = canonical_env(env)?;
                let mut sim = create_env(
                    env_id,
                    EnvConfig {
                        resolution: [resolution, resolution],
                        max_steps: 4096,
                        ..EnvConfig::default()
                    },
                )
                .map_err(|e| err("internal", e.to_string()))?;
                let first = sim.reset(*env_seed);
                let png = encode_png(&first.frame)?;
                let stepper =
                    if &sim.action_space() == model_space { sim } else { make_model_env(*env_seed)? };
                Ok((stepper, png))
            }
            WorldSessionInit::DatasetFrame { dataset_id, episode_id, frame } => {
                let ds = datasets
                    .iter()
                    .find(|d| d.meta.id == *dataset_id)
                    .ok_or_else(|| err("dataset_not_found", format!("No world dataset '{dataset_id}'")))?;
                let ep_idx = ds
                    .parse_episode_idx(episode_id)
                    .ok_or_else(|| err("episode_not_found", format!("No episode '{episode_id}'")))?;
                let (frames, _, _, _) = ds.rollout_episode(ep_idx)?;
                let img = frames
                    .get(*frame as usize)
                    .ok_or_else(|| err("image_not_found", format!("Frame {frame} out of range")))?;
                let sim_seed = folo_data::mix_seed(&[ds.seed, ep_idx, *frame as u64]);
                Ok((make_model_env(sim_seed)?, encode_png(img)?))
            }
            WorldSessionInit::FrameBase64 { .. } => {
                let mut sim = make_model_env(seed)?;
                let first = sim.reset(seed);
                Ok((sim, encode_png(&first.frame)?))
            }
        }
    }

    pub(in crate::api::mock) fn create_session(
        &self,
        req: &CreateWorldSession,
        now: i64,
    ) -> ApiResult<WorldSession> {
        let mut g = self.inner.lock().unwrap();
        let entry = g
            .models
            .iter()
            .find(|m| m.model.id == req.model_id)
            .cloned()
            .ok_or_else(|| err("model_not_found", format!("No world model '{}'", req.model_id)))?;
        if g.sessions.len() >= MAX_SESSIONS
            && let Some(oldest) = g.sessions.keys().next().cloned()
        {
            g.sessions.remove(&oldest);
        }
        let data_space = action_space_to_data(&entry.model.action_space)?;
        let resolution = entry.model.imgsz.max(32);
        let (env, initial_png) =
            Self::init_env(&g.datasets, &entry.env_name, &data_space, resolution, &req.init, req.seed)?;
        g.seq += 1;
        let id = format!("ws_{:04x}", (hash(&req.model_id) ^ g.seq) & 0xFFFF);
        let mut frames = VecDeque::with_capacity(16);
        frames.push_back(("0".into(), initial_png.clone()));
        let sess = MockWorldSession {
            id: id.clone(),
            model_id: entry.model.id,
            arch: entry.model.arch,
            resolution,
            action_space: entry.model.action_space,
            data_action_space: data_space,
            denoise_steps: req.denoise_steps.unwrap_or(entry.model.denoise_steps).clamp(1, 32),
            solver: req.solver.unwrap_or(entry.model.solver),
            predict_reward: entry.model.predict_reward,
            predict_done: entry.model.predict_done,
            created: time::format(now),
            model_env_name: entry.env_name,
            env,
            step: 0,
            original_init: req.init.clone(),
            original_seed: req.seed,
            frame_seq: 0,
            current_key: "0".into(),
            current_png: initial_png,
            frames,
        };
        let out = sess.to_api();
        g.sessions.insert(id, sess);
        Ok(out)
    }

    pub(in crate::api::mock) fn step_session(
        &self,
        id: &str,
        req: &WorldStepRequest,
    ) -> ApiResult<WorldStepResponse> {
        let mut g = self.inner.lock().unwrap();
        let sess = g
            .sessions
            .get_mut(id)
            .ok_or_else(|| err("session_not_found", format!("No world session '{id}'")))?;
        if let Some(s) = req.solver {
            sess.solver = s;
        }
        if let Some(n) = req.denoise_steps {
            sess.denoise_steps = n.clamp(1, 32);
        }
        let action = validate_action(&sess.data_action_space, &req.action)?;
        let steps = req.steps.clamp(1, 16);
        let mut last = None;
        for _ in 0..steps {
            last = Some(sess.env.step(&action));
            sess.step += 1;
        }
        let out = last.expect("steps >= 1");
        let png = encode_png(&out.frame)?;
        let key = sess.next_key();
        sess.cache_frame(key.clone(), png.clone());
        sess.current_key = key.clone();
        sess.current_png = png;
        let solver_mult = match sess.solver {
            WorldOdeSolver::Euler | WorldOdeSolver::Unknown => 1.0,
            WorldOdeSolver::Midpoint => 1.25,
            WorldOdeSolver::Heun => 1.4,
        };
        let wobble = ((sess.step % 5) as f64 - 2.0) * 0.45;
        let latency_ms = (5.4 + sess.denoise_steps as f64 * 1.6 * solver_mult + wobble).max(2.0);
        let frame = sess.frame_meta(sess.step, &key);
        Ok(WorldStepResponse {
            session_id: sess.id.clone(),
            step: sess.step,
            frame,
            reward: sess.predict_reward.then_some(out.reward),
            done: sess.predict_done.then_some(matches!(out.done, DoneFlag::Terminated | DoneFlag::Truncated)),
            latency_ms,
        })
    }

    pub(in crate::api::mock) fn reset_session(
        &self,
        id: &str,
        req: &WorldResetRequest,
    ) -> ApiResult<WorldSession> {
        let mut g = self.inner.lock().unwrap();
        let datasets = g.datasets.clone();
        let sess = g
            .sessions
            .get_mut(id)
            .ok_or_else(|| err("session_not_found", format!("No world session '{id}'")))?;
        let init = req.init.clone().unwrap_or_else(|| sess.original_init.clone());
        let seed = req.seed.unwrap_or(sess.original_seed);
        let (env, png) = Self::init_env(
            &datasets,
            &sess.model_env_name,
            &sess.data_action_space,
            sess.resolution,
            &init,
            seed,
        )?;
        sess.env = env;
        sess.original_init = init;
        sess.original_seed = seed;
        sess.step = 0;
        let key = sess.next_key();
        sess.cache_frame(key.clone(), png.clone());
        sess.current_key = key;
        sess.current_png = png;
        Ok(sess.to_api())
    }

    pub(in crate::api::mock) fn rollout_session(
        &self,
        id: &str,
        req: &WorldRolloutRequest,
    ) -> ApiResult<WorldRolloutResponse> {
        if req.branches.is_empty() {
            return Err(err("invalid_body", "Rollout requires at least one branch"));
        }
        let mut g = self.inner.lock().unwrap();
        let sess = g
            .sessions
            .get_mut(id)
            .ok_or_else(|| err("session_not_found", format!("No world session '{id}'")))?;
        let mut validated = Vec::with_capacity(req.branches.len());
        for branch in &req.branches {
            let mut acts = Vec::with_capacity(branch.len());
            for a in branch {
                acts.push(validate_action(&sess.data_action_space, a)?);
            }
            validated.push(acts);
        }
        let (start_step, session_id, resolution, predict_reward, predict_done) =
            (sess.step, sess.id.clone(), sess.resolution, sess.predict_reward, sess.predict_done);
        let mut staged: Vec<(String, Vec<u8>)> = Vec::new();
        let mut out_branches = Vec::with_capacity(validated.len());
        let mut total_steps = 0usize;
        for (b_idx, acts) in validated.iter().enumerate() {
            let mut fork = sess.env.clone_box();
            let mut frames = Vec::with_capacity(acts.len());
            let mut rewards = predict_reward.then(|| Vec::with_capacity(acts.len()));
            let mut dones = predict_done.then(|| Vec::with_capacity(acts.len()));
            for (offset, act) in acts.iter().enumerate() {
                let step_out = fork.step(act);
                total_steps += 1;
                let png = encode_png(&step_out.frame)?;
                let key = sess.next_key();
                frames.push(WorldStepFrame {
                    index: start_step + offset as u64 + 1,
                    width: resolution,
                    height: resolution,
                    url: Some(format!("/api/world/sessions/{session_id}/frames/{key}")),
                    png_base64: None,
                });
                staged.push((key, png));
                if let Some(rv) = rewards.as_mut() {
                    rv.push(step_out.reward);
                }
                if let Some(dv) = dones.as_mut() {
                    dv.push(matches!(step_out.done, DoneFlag::Terminated | DoneFlag::Truncated));
                }
            }
            out_branches.push(WorldRolloutBranch { index: b_idx as u32, frames, rewards, dones });
        }
        for (k, png) in staged {
            sess.cache_frame(k, png);
        }
        let latency_ms = (total_steps as f64) * (4.2 + sess.denoise_steps as f64 * 1.1);
        Ok(WorldRolloutResponse { session_id, start_step, branches: out_branches, latency_ms })
    }

    pub(in crate::api::mock) fn session_frame(&self, id: &str, key: &str) -> ApiResult<ImageData> {
        let g = self.inner.lock().unwrap();
        let sess =
            g.sessions.get(id).ok_or_else(|| err("session_not_found", format!("No world session '{id}'")))?;
        if key == sess.current_key {
            return Ok(ImageData::Encoded(sess.current_png.clone()));
        }
        let bytes =
            sess.frames.iter().rev().find(|(k, _)| k == key).map(|(_, b)| b.clone()).ok_or_else(|| {
                err("image_not_found", format!("Frame '{key}' not cached in session '{id}'"))
            })?;
        Ok(ImageData::Encoded(bytes))
    }

    pub(in crate::api::mock) fn delete_session(&self, id: &str) -> ApiResult<()> {
        self.inner
            .lock()
            .unwrap()
            .sessions
            .remove(id)
            .map(|_| ())
            .ok_or_else(|| err("session_not_found", format!("No world session '{id}'")))
    }
}
