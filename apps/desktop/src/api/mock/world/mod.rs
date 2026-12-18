//! Deterministic mock world-model store for `MockBackend`, backed by `folo_data::world::create_env`
//! (`arena`, `breakout`, `drive`).
//!
//! Files: `mod.rs` (store, runs, models), `datasets.rs` (env catalog & episode datasets), and
//! `sessions.rs` (live interactive `Environment` sessions and non-mutating counterfactual branching
//! rollouts via `clone_box()`).

mod datasets;
mod sessions;

use std::collections::HashMap;
use std::sync::{Arc, Mutex};

use folo_data::world::{Action, ActionSpace};

use crate::api::time;
use crate::api::*;
use crate::synth::hash;

use super::{MOCK_NOW, ensure, err};
use datasets::{MockWorldDataset, canonical_env, env_catalog, make_eval_report, make_synth_id};
use sessions::MockWorldSession;

pub(super) type EpisodeRollout = (Vec<folo_data::Image>, Vec<WorldAction>, Vec<f32>, Vec<bool>);

pub(super) fn action_space_to_api(space: &ActionSpace) -> WorldActionSpace {
    match space {
        ActionSpace::Discrete { names } => WorldActionSpace::Discrete { names: names.clone() },
        ActionSpace::Continuous { dim, names, low, high } => WorldActionSpace::Continuous {
            dim: *dim as u32,
            names: names.clone(),
            low: low.clone(),
            high: high.clone(),
        },
    }
}

pub(super) fn action_space_to_data(space: &WorldActionSpace) -> ApiResult<ActionSpace> {
    match space {
        WorldActionSpace::Discrete { names } => Ok(ActionSpace::Discrete { names: names.clone() }),
        WorldActionSpace::Continuous { dim, names, low, high } => Ok(ActionSpace::Continuous {
            dim: *dim as usize,
            names: names.clone(),
            low: low.clone(),
            high: high.clone(),
        }),
        WorldActionSpace::Unknown => Err(err("invalid_config", "Unsupported world action space")),
    }
}

pub(super) fn action_to_api(action: &Action) -> WorldAction {
    match action {
        Action::Discrete(i) => WorldAction::Discrete(*i),
        Action::Continuous(v) => WorldAction::Continuous(v.clone()),
    }
}

pub(super) fn validate_action(space: &ActionSpace, action: &WorldAction) -> ApiResult<Action> {
    let data = match action {
        WorldAction::Discrete(i) => Action::Discrete(*i),
        WorldAction::Continuous(v) => Action::Continuous(v.clone()),
    };
    if !space.contains(&data) {
        return Err(err("invalid_action", "Action does not match the model's action space"));
    }
    Ok(data)
}

pub(super) fn encode_png(frame: &folo_data::Image) -> ApiResult<Vec<u8>> {
    folo_data::encode(frame, folo_data::ImageFormat::Png)
        .map_err(|e| err("internal", format!("Could not encode world frame PNG: {e}")))
}

fn validate_run_config(c: &WorldTrainConfig) -> ApiResult<()> {
    for (name, dim) in [("width", c.width), ("height", c.height)] {
        ensure!(
            !dim.is_some_and(|v| !(8..=512).contains(&v) || !v.is_multiple_of(8)),
            err("invalid_config", format!("{name}: must be a multiple of 8 in 8..=512"))
        );
    }
    ensure!(
        (8..=512).contains(&c.imgsz) && c.imgsz.is_multiple_of(8),
        err("invalid_config", "imgsz: must be a multiple of 8 in 8..=512")
    );
    ensure!(
        c.memory_channels == 0
            || ((4..=512).contains(&c.memory_channels) && c.memory_channels.is_multiple_of(4)),
        err("invalid_config", "memory_channels: must be 0 or a multiple of 4 in 4..=512")
    );
    ensure!((1..=64).contains(&c.bptt_steps), err("invalid_config", "bptt_steps: must be in 1..=64"));
    ensure!(
        !c.self_forcing_prob.is_some_and(|p| !p.is_finite() || !(0.0..=1.0).contains(&p)),
        err("invalid_config", "self_forcing_prob: must be finite and in [0, 1]")
    );
    ensure!(
        !c.terminal_oversample.is_some_and(|t| !(1..=64).contains(&t)),
        err("invalid_config", "terminal_oversample: must be in 1..=64")
    );
    if let Some(ref vae) = c.vae_id {
        ensure!(!vae.trim().is_empty(), err("invalid_config", "vae_id: must not be empty when specified"));
        ensure!(c.compute.is_none(), err("invalid_config", "vae_id is only supported for local world runs"));
    }
    Ok(())
}

#[derive(Clone)]
pub(super) struct MockWorldRun {
    pub(super) run: WorldRun,
    pub(super) metrics: WorldRunMetrics,
}

#[derive(Clone)]
pub(super) struct MockWorldModel {
    pub(super) model: WorldModel,
    pub(super) env_name: String,
}

fn build_run_metrics(epochs_done: u32, spe: u64, base_psnr: f32) -> WorldRunMetrics {
    let (mut steps, mut epochs, mut gstep) = (Vec::new(), Vec::new(), 0u64);
    for ep in 1..=epochs_done {
        let frac = ep as f32 / epochs_done.max(1) as f32;
        let flow = 0.24 * (-1.8 * frac).exp() + 0.032;
        let reward = 0.05 * (-1.5 * frac).exp() + 0.008;
        let done = 0.04 * (-1.6 * frac).exp() + 0.006;
        let loss = WorldLoss { flow, reward, done, total: flow + 0.2 * reward + 0.1 * done };
        for _ in 0..spe {
            gstep += 1;
            steps.push(WorldStep {
                epoch: ep,
                step: gstep,
                lr: 3e-4 * (1.0 - 0.6 * frac),
                loss,
                samples_per_s: 92.0,
                eta_s: ((epochs_done - ep) as f64) * 3.2,
                steps_per_epoch: spe,
                epochs: epochs_done,
            });
        }
        let psnr = base_psnr - 4.5 * (1.0 - frac);
        let ssim = (0.76 + 0.15 * frac).min(0.94);
        let acs_acc = (0.72 + 0.22 * frac).min(0.95);
        epochs.push(WorldEpoch {
            epoch: ep,
            train_loss: loss,
            val_psnr_1step: Some(psnr),
            val_ssim_1step: ssim,
            copy_last_delta_psnr: Some(1.4 + 3.0 * frac),
            acs_acc,
            acs_div: 0.04 + 0.045 * frac,
            rollout: make_eval_report(psnr, ssim, 3.8, acs_acc, 0.08, 8, 12.0).rollout,
            duration_s: 3.1,
        });
    }
    WorldRunMetrics { steps, epochs }
}

struct MockWorldInner {
    datasets: Vec<MockWorldDataset>,
    runs: Vec<MockWorldRun>,
    models: Vec<MockWorldModel>,
    sessions: HashMap<String, MockWorldSession>,
    seq: u64,
}

macro_rules! world_finder {
    ($get:ident; $field:ident, $ty:ty, $($id:ident).+, $code:literal, $noun:literal) => {
        fn $get(&self, id: &str) -> ApiResult<&$ty> {
            self.$field.iter().find(|x| x.$($id).+ == id).ok_or_else(|| err($code, format!("No world {} '{id}'", $noun)))
        }
    };
    ($get:ident, $get_mut:ident; $field:ident, $ty:ty, $($id:ident).+, $code:literal, $noun:literal) => {
        world_finder!($get; $field, $ty, $($id).+, $code, $noun);
        fn $get_mut(&mut self, id: &str) -> ApiResult<&mut $ty> {
            self.$field.iter_mut().find(|x| x.$($id).+ == id).ok_or_else(|| err($code, format!("No world {} '{id}'", $noun)))
        }
    };
}

impl MockWorldInner {
    world_finder!(dataset; datasets, MockWorldDataset, meta.id, "dataset_not_found", "dataset");
    world_finder!(run, run_mut; runs, MockWorldRun, run.id, "run_not_found", "run");
    world_finder!(model, model_mut; models, MockWorldModel, model.id, "model_not_found", "model");
    fn session(&self, id: &str) -> ApiResult<&MockWorldSession> {
        self.sessions.get(id).ok_or_else(|| err("session_not_found", format!("No world session '{id}'")))
    }
    fn session_mut(&mut self, id: &str) -> ApiResult<&mut MockWorldSession> {
        self.sessions.get_mut(id).ok_or_else(|| err("session_not_found", format!("No world session '{id}'")))
    }
}

/// Deterministic in-process mock world-model store backing `MockBackend`.
pub(super) struct MockWorlds {
    inner: Mutex<MockWorldInner>,
}

impl MockWorlds {
    pub(super) fn new() -> Self {
        let h = |hours: f64| time::format(MOCK_NOW - (hours * 3600.0) as i64);
        let datasets: Vec<MockWorldDataset> = [
            ("wds_arena", "arena-64", "arena", 20, 0.2, 101, 48.0),
            ("wds_breakout", "breakout-64", "breakout", 16, 0.25, 202, 32.0),
            ("wds_drive", "drive-64", "drive", 12, 0.25, 303, 18.0),
        ]
        .into_iter()
        .map(|(id, name, env, eps, vf, seed, hrs)| {
            MockWorldDataset::new(id.into(), name.into(), env, eps, 24, 64, vf, seed, h(hrs))
        })
        .collect();

        let mk_cfg = |name: String, ds: String, arch: WorldArch, epochs: u32, solver: WorldOdeSolver| {
            WorldTrainConfig {
                name,
                dataset_id: ds,
                arch,
                epochs,
                batch: 16,
                imgsz: 64,
                context_frames: 4,
                rollout_horizon: 8,
                denoise_steps: 4,
                solver,
                lr0: 3e-4,
                optimizer: Optimizer::Adamw,
                device: "gpu:0".into(),
                amp: true,
                seed: 42,
                predict_reward: true,
                predict_done: true,
                width: None,
                height: None,
                memory_channels: 0,
                bptt_steps: 1,
                self_forcing_prob: None,
                terminal_oversample: None,
                cache_ram: false,
                flip_augment: false,
                vae_id: None,
                compute: None,
            }
        };
        let arch_of = |is_s: bool| {
            if is_s {
                (WorldArch::FoloWorldS, WorldOdeSolver::Midpoint, "s")
            } else {
                (WorldArch::FoloWorldN, WorldOdeSolver::Euler, "n")
            }
        };
        use RunStatus::{Completed, Running};
        let runs = [
            ("wrun_c303", "drive", true, Running, (18, 50), (25.4, 0.861, 0.86), None, 1.5),
            (
                "wrun_b202",
                "breakout",
                false,
                Completed,
                (30, 30),
                (27.1, 0.894, 0.91),
                Some("wm_breakout"),
                22.0,
            ),
            ("wrun_a101", "arena", false, Completed, (30, 30), (28.4, 0.912, 0.94), Some("wm_arena"), 38.0),
        ]
        .into_iter()
        .map(|(id, env, is_s, status, (ep, epochs), (psnr, ssim, acs), model_id, hrs)| {
            let (arch, solver, suf) = arch_of(is_s);
            let (name, done) = (format!("{env}-world-{suf}"), !status.is_active());
            MockWorldRun {
                run: WorldRun {
                    id: id.into(),
                    name: name.clone(),
                    status,
                    config: mk_cfg(name, format!("wds_{env}"), arch, epochs, solver),
                    created: h(hrs),
                    started: Some(h(hrs - 0.05)),
                    finished: done.then(|| h(hrs - 0.8)),
                    epoch: ep,
                    epochs,
                    step: ep as u64 * 4,
                    steps_per_epoch: 4,
                    eta_s: (!done).then_some(104.0),
                    best: Some(WorldBestEpoch {
                        epoch: ep,
                        val_psnr_1step: Some(psnr),
                        val_ssim_1step: ssim,
                        acs_acc: acs,
                    }),
                    device: "NVIDIA GeForce RTX 4080 SUPER (vulkan)".into(),
                    model_id: model_id.map(Into::into),
                    error: None,
                    error_code: None,
                    queue_position: None,
                    dataset_name: Some(format!("{env}-64")),
                    cloud: None,
                    has_checkpoint: ep > 0,
                    has_best: ep > 0,
                },
                metrics: build_run_metrics(ep, 4, psnr),
            }
        })
        .collect();

        let models = [
            (
                "wm_arena",
                "arena",
                false,
                0,
                (3_420_000, 13_698_432),
                Some("wrun_a101"),
                (28.4, 0.912, 4.6, 0.94, 0.085, 11.8),
                37.0,
            ),
            (
                "wm_breakout",
                "breakout",
                false,
                1,
                (3_415_000, 13_678_432),
                Some("wrun_b202"),
                (27.1, 0.894, 3.9, 0.91, 0.072, 12.4),
                21.1,
            ),
            (
                "wm_drive",
                "drive",
                true,
                2,
                (11_240_000, 44_978_432),
                None,
                (26.2, 0.871, 3.4, 0.88, 0.068, 15.6),
                16.0,
            ),
        ]
        .into_iter()
        .map(|(id, env, is_s, ds_idx, (params, bytes), run_id, (p, s, d, aa, ad, ms), hrs)| {
            let (arch, solver, suf) = arch_of(is_s);
            MockWorldModel {
                model: WorldModel {
                    id: id.into(),
                    name: format!("{env}-world-{suf}"),
                    arch,
                    imgsz: 64,
                    context_frames: 4,
                    denoise_steps: 4,
                    solver,
                    action_space: datasets[ds_idx].meta.action_space.clone(),
                    predict_reward: true,
                    predict_done: true,
                    params,
                    bytes,
                    created: h(hrs),
                    run_id: run_id.map(Into::into),
                    dataset_id: Some(format!("wds_{env}")),
                    eval: Some(make_eval_report(p, s, d, aa, ad, 8, ms)),
                    precision: Some(ModelPrecision::F32),
                    path: None,
                    width: Some(64),
                    height: Some(64),
                    memory_channels: 0,
                    latent_space: false,
                },
                env_name: env.into(),
            }
        })
        .collect();

        Self {
            inner: Mutex::new(MockWorldInner { datasets, runs, models, sessions: HashMap::new(), seq: 1 }),
        }
    }

    pub(super) fn envs(&self) -> ApiResult<WorldEnvList> {
        Ok(WorldEnvList { envs: env_catalog() })
    }

    pub(super) fn datasets(&self, empty: bool) -> ApiResult<WorldDatasetList> {
        let datasets = if empty {
            Vec::new()
        } else {
            self.inner.lock().unwrap().datasets.iter().map(|d| d.meta.clone()).collect()
        };
        Ok(WorldDatasetList { datasets })
    }

    #[allow(dead_code)]
    pub(super) fn dataset(&self, id: &str) -> ApiResult<WorldDataset> {
        let g = self.inner.lock().unwrap();
        let ds = g.dataset(id)?;
        Ok(WorldDataset { stats: Some(ds.stats.clone()), ..ds.meta.clone() })
    }

    pub(super) fn create_synthetic_dataset(
        &self,
        req: &SyntheticWorldDataset,
        now: i64,
    ) -> ApiResult<WorldDataset> {
        let env_id = canonical_env(&req.env)?;
        let name = req.name.trim();
        ensure!(!name.is_empty(), err("invalid_body", "Enter a dataset name"));
        ensure!(
            req.episodes > 0 && req.steps > 0 && req.resolution >= 32,
            err("invalid_body", "Episodes, steps, and resolution must be valid")
        );
        let mut g = self.inner.lock().unwrap();
        g.seq += 1;
        let id = make_synth_id(name, g.seq);
        let ds = MockWorldDataset::new(
            id,
            name.into(),
            env_id,
            req.episodes,
            req.steps,
            req.resolution,
            req.val_fraction.clamp(0.0, 0.5),
            req.seed,
            time::format(now),
        );
        let out = WorldDataset { stats: Some(ds.stats.clone()), ..ds.meta.clone() };
        g.datasets.push(ds);
        Ok(out)
    }

    pub(super) fn delete_dataset(&self, id: &str) -> ApiResult<()> {
        let mut g = self.inner.lock().unwrap();
        let before = g.datasets.len();
        g.datasets.retain(|d| d.meta.id != id);
        ensure!(g.datasets.len() != before, err("dataset_not_found", format!("No world dataset '{id}'")));
        Ok(())
    }

    pub(super) fn episodes(
        &self,
        id: &str,
        split: Option<Split>,
        offset: u64,
        limit: u64,
    ) -> ApiResult<WorldEpisodePage> {
        let ds = self.find_dataset(id)?;
        let total = match split {
            None => ds.meta.episodes,
            Some(Split::Train) => ds.meta.splits.train,
            Some(Split::Val) => ds.meta.splits.val,
            Some(Split::Test) => ds.meta.splits.test,
        };
        let base = match split {
            None | Some(Split::Train) => 0u64,
            Some(Split::Val) => ds.meta.splits.train,
            Some(Split::Test) => ds.meta.episodes,
        };
        let limit = if limit == 0 { 24 } else { limit.min(200) };
        let (start, end) = (offset.min(total), offset.saturating_add(limit).min(total));
        let episodes = (start..end)
            .map(|rel| {
                let idx = base + rel;
                let ep_id = ds.episode_id(idx);
                WorldEpisodeSummary {
                    thumb_url: Some(format!("/api/world/datasets/{id}/episodes/{ep_id}/frames/0")),
                    // The simulator computes rewards lazily when the episode is opened.
                    total_reward: None,
                    terminated: idx.is_multiple_of(5),
                    id: ep_id,
                    split: ds.split_of(idx),
                    frames: ds.steps_per_ep + 1,
                }
            })
            .collect();
        Ok(WorldEpisodePage { total, episodes })
    }

    pub(super) fn episode(&self, id: &str, episode_id: &str) -> ApiResult<WorldEpisodeDetail> {
        let ds = self.find_dataset(id)?;
        let idx = ds
            .parse_episode_idx(episode_id)
            .ok_or_else(|| err("episode_not_found", format!("No episode '{episode_id}'")))?;
        let (frames, actions, rewards, dones) = ds.rollout_episode(idx)?;
        let n = frames.len() as u32;
        let frame_urls =
            (0..n).map(|i| format!("/api/world/datasets/{id}/episodes/{episode_id}/frames/{i}")).collect();
        Ok(WorldEpisodeDetail {
            id: episode_id.into(),
            dataset_id: id.into(),
            split: ds.split_of(idx),
            frames: n,
            resolution: ds.meta.resolution,
            actions,
            rewards: Some(rewards),
            dones: Some(dones),
            frame_urls,
        })
    }

    pub(super) fn episode_frame(&self, id: &str, episode_id: &str, frame: u32) -> ApiResult<ImageData> {
        let ds = self.find_dataset(id)?;
        let idx = ds
            .parse_episode_idx(episode_id)
            .ok_or_else(|| err("episode_not_found", format!("No episode '{episode_id}'")))?;
        let (frames, _, _, _) = ds.rollout_episode(idx)?;
        let img = frames
            .get(frame as usize)
            .ok_or_else(|| err("image_not_found", format!("Frame {frame} out of range")))?;
        Ok(ImageData::Encoded(encode_png(img)?))
    }

    fn find_dataset(&self, id: &str) -> ApiResult<MockWorldDataset> {
        self.inner.lock().unwrap().dataset(id).cloned()
    }

    pub(super) fn runs(&self, empty: bool) -> ApiResult<WorldRunList> {
        let runs = if empty {
            Vec::new()
        } else {
            self.inner.lock().unwrap().runs.iter().map(|r| r.run.clone()).collect()
        };
        Ok(WorldRunList { runs })
    }

    #[allow(dead_code)]
    pub(super) fn run(&self, id: &str) -> ApiResult<WorldRun> {
        Ok(self.inner.lock().unwrap().run(id)?.run.clone())
    }

    pub(super) fn create_run(
        &self,
        req: &WorldTrainConfig,
        cloud_target: Option<(CloudConnection, CloudOffer)>,
        now: i64,
    ) -> ApiResult<WorldRun> {
        validate_run_config(req)?;
        let mut g = self.inner.lock().unwrap();
        let ds = g.dataset(&req.dataset_id)?.clone();
        g.seq += 1;
        let id = format!("wrun_{:04x}", (hash(&ds.meta.name) ^ g.seq) & 0xFFFF);
        let mut cfg = req.clone();
        if cfg.name.trim().is_empty() {
            cfg.name = format!("{}-{}", ds.meta.name, cfg.arch.as_str());
        }
        let spe = ds.meta.splits.train.clamp(1, 4);
        let created = time::format(now);
        let (device, cloud) = match (cloud_target, cfg.compute.as_ref()) {
            (Some((conn, offer)), Some(compute)) => {
                let dev = format!("{} at {}", offer.gpu, conn.name);
                let deadline = time::format(now + (compute.max_hours * 3600.0) as i64);
                let run_cloud = RunCloud {
                    connection_id: conn.id,
                    provider: conn.provider,
                    instance_id: Some(format!("inst_{}", id.trim_start_matches("wrun_"))),
                    phase: CloudPhase::Training,
                    ended_in: None,
                    progress: None,
                    synced: None,
                    cost_usd: offer.price_per_hour.map(|p| p * 0.05),
                    max_hours: compute.max_hours,
                    deadline: Some(deadline),
                    unanswered_since: None,
                    offer,
                };
                (dev, Some(run_cloud))
            }
            _ => ("NVIDIA GeForce RTX 4080 SUPER (vulkan)".into(), None),
        };
        let has_ckpt = cloud.is_none();
        let run = WorldRun {
            id,
            name: cfg.name.clone(),
            status: RunStatus::Running,
            epochs: cfg.epochs.max(1),
            config: cfg,
            created: created.clone(),
            started: Some(created),
            finished: None,
            epoch: 1,
            step: spe,
            steps_per_epoch: spe,
            eta_s: Some((req.epochs.saturating_sub(1) as f64) * 3.2),
            best: Some(WorldBestEpoch {
                epoch: 1,
                val_psnr_1step: Some(23.8),
                val_ssim_1step: 0.812,
                acs_acc: 0.78,
            }),
            device,
            model_id: None,
            error: None,
            error_code: None,
            queue_position: None,
            dataset_name: Some(ds.meta.name),
            cloud,
            has_checkpoint: has_ckpt,
            has_best: has_ckpt,
        };
        let metrics = build_run_metrics(1, spe, 23.8);
        g.runs.insert(0, MockWorldRun { run: run.clone(), metrics });
        Ok(run)
    }

    pub(super) fn stop_run(&self, id: &str, now: i64) -> ApiResult<WorldRun> {
        let mut g = self.inner.lock().unwrap();
        let entry = g.run_mut(id)?;
        ensure!(
            entry.run.status.is_active(),
            err("run_not_active", format!("World run '{id}' is not active"))
        );
        (entry.run.status, entry.run.eta_s, entry.run.finished) =
            (RunStatus::Stopped, None, Some(time::format(now)));
        if let Some(c) = entry.run.cloud.as_mut() {
            (c.ended_in, c.phase) = (Some(c.phase), CloudPhase::Released);
            (entry.run.has_checkpoint, entry.run.has_best) = (true, true);
        }
        Ok(entry.run.clone())
    }

    pub(super) fn delete_run(&self, id: &str) -> ApiResult<()> {
        let mut g = self.inner.lock().unwrap();
        let pos = g
            .runs
            .iter()
            .position(|r| r.run.id == id)
            .ok_or_else(|| err("run_not_found", format!("No world run '{id}'")))?;
        ensure!(
            !g.runs[pos].run.status.is_active(),
            err("run_active", format!("World run '{id}' is still active"))
        );
        g.runs.remove(pos);
        Ok(())
    }

    pub(super) fn run_metrics(&self, id: &str) -> ApiResult<WorldRunMetrics> {
        Ok(self.inner.lock().unwrap().run(id)?.metrics.clone())
    }

    pub(super) fn models(&self, empty: bool) -> ApiResult<WorldModelList> {
        let models = if empty {
            Vec::new()
        } else {
            self.inner.lock().unwrap().models.iter().map(|m| m.model.clone()).collect()
        };
        Ok(WorldModelList { models })
    }

    #[allow(dead_code)]
    pub(super) fn model(&self, id: &str) -> ApiResult<WorldModel> {
        Ok(self.inner.lock().unwrap().model(id)?.model.clone())
    }

    pub(super) fn eval_model(&self, id: &str, req: &WorldEvalRequest) -> ApiResult<WorldEvalReport> {
        let mut g = self.inner.lock().unwrap();
        let entry = g.model_mut(id)?;
        let solver_bonus = match req.solver.unwrap_or(entry.model.solver) {
            WorldOdeSolver::Euler | WorldOdeSolver::Unknown => 0.0,
            WorldOdeSolver::Midpoint => 0.35,
            WorldOdeSolver::Heun => 0.50,
            WorldOdeSolver::UniPc2 => 0.30,
        };
        let steps = req.denoise_steps.unwrap_or(entry.model.denoise_steps).clamp(1, 32);
        let step_ms = 6.2 + steps as f64 * 1.45;
        let base_psnr = match entry.env_name.as_str() {
            "arena" => 28.4,
            "breakout" => 27.1,
            _ => 26.2,
        } + solver_bonus;
        let report = make_eval_report(
            base_psnr,
            (0.90 + solver_bonus * 0.02).min(0.97),
            4.2 + solver_bonus,
            (0.92 + solver_bonus * 0.02).min(0.98),
            0.081,
            req.rollout_horizon.unwrap_or(8).clamp(1, 16),
            step_ms,
        );
        entry.model.eval = Some(report.clone());
        Ok(report)
    }

    pub(super) fn export_model(&self, id: &str, req: &WorldExportSpec) -> ApiResult<WorldExportResult> {
        let g = self.inner.lock().unwrap();
        let m = &g.model(id)?.model;
        let (ext, bytes) = match req.format {
            WorldExportFormat::FoloF16 => ("f16.folo", m.bytes / 2),
            WorldExportFormat::FoloF32 => ("f32.folo", m.bytes),
            WorldExportFormat::Onnx => ("onnx", m.bytes + 96_000),
        };
        Ok(WorldExportResult {
            path: format!("D:/folo/world-models/{}.{ext}", m.name),
            bytes,
            format: req.format,
        })
    }
}

pub(super) fn new_mock_worlds() -> Arc<MockWorlds> {
    Arc::new(MockWorlds::new())
}
