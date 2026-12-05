//! Live interactive mock world sessions backed by `folo_data::world::Environment` (`arena`,
//! `breakout`, `drive`), supporting real PNG rendering at rectangular `W×H`, mid-run checkpoint
//! loading (`run_id` + `checkpoint: "best" | "last"`), rewards/dones, and non-mutating
//! counterfactual branching rollouts via `clone_box()`.

use std::collections::VecDeque;

use folo_data::world::{ActionSpace, DoneFlag, EnvConfig, Environment, create_env};

use crate::api::time;
use crate::api::*;
use crate::synth::hash;

use super::datasets::{MockWorldDataset, canonical_env};
use super::{MockWorldModel, MockWorlds, action_space_to_data, encode_png, err, validate_action};

const MAX_SESSIONS: usize = 32;
/// Aligned with `folo-server`'s `SESSION_FRAME_CACHE` so a max-size rollout never evicts its own URLs.
const SESSION_FRAME_CACHE: usize = 320;
const MAX_STEP_REPEAT: u32 = 64;
const MAX_ROLLOUT_BRANCHES: usize = 16;
const MAX_ROLLOUT_STEPS_PER_BRANCH: usize = 64;
const MAX_ROLLOUT_TOTAL_STEPS: usize = 256;

fn encode_base64(bytes: &[u8]) -> String {
    const TABLE: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::with_capacity(bytes.len().div_ceil(3) * 4);
    for chunk in bytes.chunks(3) {
        let b0 = chunk[0] as u32;
        let b1 = chunk.get(1).copied().unwrap_or(0) as u32;
        let b2 = chunk.get(2).copied().unwrap_or(0) as u32;
        let n = (b0 << 16) | (b1 << 8) | b2;
        out.push(TABLE[((n >> 18) & 0x3F) as usize] as char);
        out.push(TABLE[((n >> 12) & 0x3F) as usize] as char);
        out.push(if chunk.len() > 1 { TABLE[((n >> 6) & 0x3F) as usize] as char } else { '=' });
        out.push(if chunk.len() > 2 { TABLE[(n & 0x3F) as usize] as char } else { '=' });
    }
    out
}

fn format_session_frame(
    session_id: &str,
    size: [u32; 2],
    index: u64,
    key: &str,
    png: &[u8],
    format: WorldStepFormat,
) -> WorldStepFrame {
    let (url, png_base64) = match format {
        WorldStepFormat::Url => (Some(format!("/api/world/sessions/{session_id}/frames/{key}")), None),
        WorldStepFormat::Base64 => (None, Some(encode_base64(png))),
        WorldStepFormat::None => (None, None),
    };
    WorldStepFrame { index, width: size[0], height: size[1], url, png_base64 }
}

fn resolve_sample_overrides(
    default_solver: WorldOdeSolver,
    default_steps: u32,
    req_solver: Option<WorldOdeSolver>,
    req_steps: Option<u32>,
) -> ApiResult<(WorldOdeSolver, u32)> {
    let solver = match req_solver {
        Some(WorldOdeSolver::Unknown) => {
            return Err(err("invalid_config", "Unknown ODE solver (expected euler, midpoint, or heun)"));
        }
        Some(s) => s,
        None => default_solver,
    };
    let steps = match req_steps {
        Some(n) if (1..=128).contains(&n) => n,
        Some(_) => return Err(err("invalid_config", "denoise_steps must be in 1..=128")),
        None => default_steps,
    };
    Ok((solver, steps))
}

fn validate_rollout_bounds(branches: &[Vec<WorldAction>]) -> ApiResult<()> {
    if branches.is_empty() || branches.len() > MAX_ROLLOUT_BRANCHES {
        return Err(err("invalid_body", format!("branches count must be in 1..={MAX_ROLLOUT_BRANCHES}")));
    }
    let mut total = 0usize;
    for (i, b) in branches.iter().enumerate() {
        if b.len() > MAX_ROLLOUT_STEPS_PER_BRANCH {
            return Err(err(
                "invalid_body",
                format!("branch {i} has {} steps (max {MAX_ROLLOUT_STEPS_PER_BRANCH})", b.len()),
            ));
        }
        total += b.len();
    }
    if total > MAX_ROLLOUT_TOTAL_STEPS {
        return Err(err(
            "invalid_body",
            format!("total rollout steps ({total}) exceeds limit ({MAX_ROLLOUT_TOTAL_STEPS})"),
        ));
    }
    Ok(())
}

pub(super) struct MockWorldSession {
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
        if self.frames.len() >= SESSION_FRAME_CACHE {
            self.frames.pop_front();
        }
        self.frames.push_back((key, png));
    }

    fn frame_meta(&self, index: u64, key: &str, png: &[u8], format: WorldStepFormat) -> WorldStepFrame {
        format_session_frame(&self.id, self.size, index, key, png, format)
    }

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
            frame: self.frame_meta(self.step, &self.current_key, &self.current_png, format),
            width: Some(self.size[0]),
            height: Some(self.size[1]),
            memory_channels: self.memory_channels,
            latent_space: self.latent_space,
        }
    }
}

impl MockWorlds {
    fn init_env(
        datasets: &[MockWorldDataset],
        model_env_name: &str,
        model_space: &ActionSpace,
        size: [u32; 2],
        init: &WorldSessionInit,
        seed: u64,
    ) -> ApiResult<(Box<dyn Environment>, Vec<u8>)> {
        let make_model_env = |s: u64| -> ApiResult<Box<dyn Environment>> {
            let mut sim = create_env(
                model_env_name,
                EnvConfig { resolution: size, max_steps: 4096, ..EnvConfig::default() },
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
                    EnvConfig { resolution: size, max_steps: 4096, ..EnvConfig::default() },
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
        let model_id_arg = req.model_id.trim();
        let run_id_arg = req.run_id.as_deref().map(str::trim).filter(|s| !s.is_empty());
        if model_id_arg.is_empty() && run_id_arg.is_none() {
            return Err(err("invalid_body", "specify either `model_id` or `run_id`"));
        }
        if !model_id_arg.is_empty() && run_id_arg.is_some() {
            return Err(err("invalid_body", "specify either `model_id` or `run_id`, not both"));
        }
        if run_id_arg.is_none() && req.checkpoint.is_some() {
            return Err(err("invalid_body", "`checkpoint` is only valid when `run_id` is specified"));
        }
        if let Some(ref ckpt) = req.checkpoint
            && !matches!(ckpt.as_str(), "best" | "last")
        {
            return Err(err("invalid_config", format!("checkpoint must be `best` or `last`, got `{ckpt}`")));
        }

        let mut g = self.inner.lock().unwrap();
        let entry = if let Some(run_id) = run_id_arg {
            let r = g
                .runs
                .iter()
                .find(|r| r.run.id == run_id)
                .map(|r| r.run.clone())
                .ok_or_else(|| err("world_run_not_found", format!("No world run '{run_id}'")))?;
            let want_best = req.checkpoint.as_deref() == Some("best");
            if want_best && !r.has_best {
                return Err(err(
                    "world_model_not_found",
                    format!("World run '{run_id}' has no best checkpoint saved yet"),
                ));
            }
            if !r.has_checkpoint && !r.has_best {
                return Err(err(
                    "world_model_not_found",
                    format!("World run '{run_id}' has no checkpoint saved yet"),
                ));
            }
            let ds =
                g.datasets.iter().find(|d| d.meta.id == r.config.dataset_id).cloned().ok_or_else(|| {
                    err("dataset_not_found", format!("No world dataset '{}'", r.config.dataset_id))
                })?;
            let is_last = req.checkpoint.as_deref() == Some("last");
            let [w, h] = r.config.resolved_size();
            let suffix = run_id.strip_prefix("wrun_").unwrap_or(run_id);
            let synth_model_id = if is_last { format!("wm_{suffix}-last") } else { format!("wm_{suffix}") };
            MockWorldModel {
                model: WorldModel {
                    id: synth_model_id,
                    name: r.name,
                    arch: r.config.arch,
                    imgsz: w.max(h),
                    context_frames: r.config.context_frames,
                    denoise_steps: r.config.denoise_steps,
                    solver: r.config.solver,
                    action_space: ds.meta.action_space,
                    predict_reward: r.config.predict_reward,
                    predict_done: r.config.predict_done,
                    params: 3_420_000,
                    bytes: 13_698_432,
                    created: r.created,
                    run_id: Some(run_id.into()),
                    dataset_id: Some(r.config.dataset_id),
                    eval: None,
                    precision: Some(ModelPrecision::F32),
                    path: None,
                    width: Some(w),
                    height: Some(h),
                    memory_channels: r.config.memory_channels,
                    latent_space: r.config.vae_id.is_some(),
                },
                env_name: ds.env_name,
            }
        } else {
            g.models
                .iter()
                .find(|m| m.model.id == model_id_arg)
                .cloned()
                .ok_or_else(|| err("model_not_found", format!("No world model '{model_id_arg}'")))?
        };
        if g.sessions.len() >= MAX_SESSIONS
            && let Some(oldest) = g.sessions.keys().next().cloned()
        {
            g.sessions.remove(&oldest);
        }
        let (solver, denoise_steps) = resolve_sample_overrides(
            entry.model.solver,
            entry.model.denoise_steps,
            req.solver,
            req.denoise_steps,
        )?;
        let data_space = action_space_to_data(&entry.model.action_space)?;
        let w = entry.model.width.unwrap_or(entry.model.imgsz).max(8);
        let h = entry.model.height.unwrap_or(entry.model.imgsz).max(8);
        let size = [w, h];
        let (env, initial_png) =
            Self::init_env(&g.datasets, &entry.env_name, &data_space, size, &req.init, req.seed)?;
        g.seq += 1;
        let id = format!("ws_{:04x}", (hash(&entry.model.id) ^ g.seq) & 0xFFFF);
        let mut frames = VecDeque::with_capacity(16);
        frames.push_back(("0".into(), initial_png.clone()));
        let sess = MockWorldSession {
            id: id.clone(),
            model_id: entry.model.id,
            arch: entry.model.arch,
            size,
            memory_channels: entry.model.memory_channels,
            latent_space: entry.model.latent_space,
            action_space: entry.model.action_space,
            data_action_space: data_space,
            denoise_steps,
            solver,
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
        let out = sess.to_api(req.format);
        g.sessions.insert(id, sess);
        Ok(out)
    }

    pub(in crate::api::mock) fn step_session(
        &self,
        id: &str,
        req: &WorldStepRequest,
    ) -> ApiResult<WorldStepResponse> {
        if !(1..=MAX_STEP_REPEAT).contains(&req.steps) {
            return Err(err("invalid_body", format!("steps must be in 1..={MAX_STEP_REPEAT}")));
        }
        let mut g = self.inner.lock().unwrap();
        let sess = g
            .sessions
            .get_mut(id)
            .ok_or_else(|| err("session_not_found", format!("No world session '{id}'")))?;
        let action = validate_action(&sess.data_action_space, &req.action)?;
        let (effective_solver, effective_denoise) =
            resolve_sample_overrides(sess.solver, sess.denoise_steps, req.solver, req.denoise_steps)?;
        let mut last = None;
        for _ in 0..req.steps {
            last = Some(sess.env.step(&action));
            sess.step += 1;
        }
        let out = last.expect("steps >= 1");
        let png = encode_png(&out.frame)?;
        let key = sess.next_key();
        sess.cache_frame(key.clone(), png.clone());
        sess.current_key = key.clone();
        sess.current_png = png.clone();
        let solver_mult = match effective_solver {
            WorldOdeSolver::Euler | WorldOdeSolver::Unknown => 1.0,
            WorldOdeSolver::Midpoint => 1.25,
            WorldOdeSolver::Heun => 1.4,
        };
        let wobble = ((sess.step % 5) as f64 - 2.0) * 0.45;
        let latency_ms = (5.4 + effective_denoise as f64 * 1.6 * solver_mult + wobble).max(2.0);
        let frame = sess.frame_meta(sess.step, &key, &png, req.format);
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
        let (env, png) =
            Self::init_env(&datasets, &sess.model_env_name, &sess.data_action_space, sess.size, &init, seed)?;
        sess.env = env;
        sess.step = 0;
        let key = sess.next_key();
        sess.cache_frame(key.clone(), png.clone());
        sess.current_key = key;
        sess.current_png = png;
        Ok(sess.to_api(req.format))
    }

    pub(in crate::api::mock) fn rollout_session(
        &self,
        id: &str,
        req: &WorldRolloutRequest,
    ) -> ApiResult<WorldRolloutResponse> {
        validate_rollout_bounds(&req.branches)?;
        let mut g = self.inner.lock().unwrap();
        let sess = g
            .sessions
            .get_mut(id)
            .ok_or_else(|| err("session_not_found", format!("No world session '{id}'")))?;
        let (_effective_solver, effective_denoise) =
            resolve_sample_overrides(sess.solver, sess.denoise_steps, req.solver, req.denoise_steps)?;
        let mut validated = Vec::with_capacity(req.branches.len());
        for branch in &req.branches {
            let mut acts = Vec::with_capacity(branch.len());
            for a in branch {
                acts.push(validate_action(&sess.data_action_space, a)?);
            }
            validated.push(acts);
        }
        let (start_step, session_id, size, predict_reward, predict_done) =
            (sess.step, sess.id.clone(), sess.size, sess.predict_reward, sess.predict_done);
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
                frames.push(format_session_frame(
                    &session_id,
                    size,
                    start_step + offset as u64 + 1,
                    &key,
                    &png,
                    req.format,
                ));
                if req.format == WorldStepFormat::Url {
                    staged.push((key, png));
                }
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
        let latency_ms = (total_steps as f64) * (4.2 + effective_denoise as f64 * 1.1);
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
