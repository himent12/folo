//! Deterministic mock world-model store for `MockBackend`, backed by `folo_data::world::create_env`
//! (`arena`, `breakout`, `drive`).
//!
//! Files: `mod.rs` (envs, datasets, runs, models) and `sessions.rs` (live interactive `Environment`
//! sessions and non-mutating counterfactual branching rollouts via `clone_box()`).

mod sessions;

use std::collections::HashMap;
use std::sync::{Arc, Mutex};

use folo_data::world::{
    Action, ActionSpace, ENV_NAMES, EnvConfig, Policy, PolicyKind, ScriptedPolicy, create_env,
};

use crate::api::time;
use crate::api::*;
use crate::synth::hash;

use super::{MOCK_NOW, err};
use sessions::MockWorldSession;

const DEFAULT_ENV_RES: u32 = 64;
const DEFAULT_ENV_STEPS: u32 = 64;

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

pub(super) fn canonical_env(id: &str) -> ApiResult<&'static str> {
    let lower = id.trim().to_ascii_lowercase();
    ENV_NAMES
        .iter()
        .copied()
        .find(|&n| n == lower)
        .ok_or_else(|| err("world_env_not_found", format!("Unknown world environment '{id}'")))
}

fn env_catalog() -> Vec<WorldEnvInfo> {
    let entries: &[(&str, &str, &str)] = &[
        (
            "arena",
            "Arena",
            "2D physics arena with a controllable player disc, elastic bouncing shapes, static obstacles, and collectible stars.",
        ),
        (
            "breakout",
            "Breakout",
            "Arcade brick-breaker with a controllable paddle, swept ball-brick collisions, and a persistent 4x6 brick grid.",
        ),
        (
            "drive",
            "Drive",
            "Top-down driving on a winding closed track with continuous steering and throttle, checkpoint gates, and a patrolling hazard.",
        ),
    ];
    entries
        .iter()
        .map(|&(id, name, description)| {
            let env = create_env(
                id,
                EnvConfig {
                    resolution: [DEFAULT_ENV_RES, DEFAULT_ENV_RES],
                    max_steps: DEFAULT_ENV_STEPS,
                    ..EnvConfig::default()
                },
            )
            .expect("built-in world env");
            WorldEnvInfo {
                id: id.into(),
                name: name.into(),
                description: description.into(),
                default_resolution: DEFAULT_ENV_RES,
                fps: env.fps(),
                action_space: action_space_to_api(&env.action_space()),
                default_steps: DEFAULT_ENV_STEPS,
            }
        })
        .collect()
}

fn make_eval_report(
    psnr_1: f32,
    ssim_1: f32,
    delta_psnr: f32,
    acs_acc: f32,
    acs_div: f32,
    horizon: u32,
    step_ms: f64,
) -> WorldEvalReport {
    let rollout = [1u32, 2, 4, 8]
        .into_iter()
        .filter(|&h| h <= horizon.max(1))
        .map(|h| {
            let decay = (h - 1) as f32;
            let psnr = (psnr_1 - decay * 1.15).max(16.0);
            let ssim = (ssim_1 - decay * 0.028).clamp(0.45, 0.99);
            let mse = 10.0f32.powf(-psnr / 10.0);
            let delta_l1 = (0.018 + decay * 0.008).min(0.25);
            WorldHorizonMetric { horizon: h, psnr: Some(psnr), ssim, mse, delta_l1 }
        })
        .collect();
    WorldEvalReport {
        psnr_1step: Some(psnr_1),
        ssim_1step: ssim_1,
        copy_last_delta_psnr: Some(delta_psnr),
        acs_acc,
        acs_div,
        rollout,
        step_ms,
        fps: 1000.0 / step_ms.max(0.1),
        reward_mae: Some(0.042),
        done_f1: Some(0.96),
    }
}

#[derive(Clone)]
pub(super) struct MockWorldDataset {
    pub(super) meta: WorldDataset,
    pub(super) stats: WorldDatasetStats,
    pub(super) env_name: String,
    pub(super) steps_per_ep: u32,
    pub(super) seed: u64,
}

impl MockWorldDataset {
    #[allow(clippy::too_many_arguments)]
    fn new(
        id: String,
        name: String,
        env_name: &str,
        episodes: u32,
        steps: u32,
        resolution: u32,
        val_fraction: f32,
        seed: u64,
        created: String,
    ) -> Self {
        let env = create_env(
            env_name,
            EnvConfig { resolution: [resolution, resolution], max_steps: steps, ..EnvConfig::default() },
        )
        .expect("built-in world env");
        let space = env.action_space();
        let val = (((episodes as f64) * (val_fraction as f64)).round() as u32).min(episodes);
        let train = episodes - val;
        let frames_per_ep = steps as u64 + 1;
        let total_frames = episodes as u64 * frames_per_ep;
        let bytes = total_frames * resolution as u64 * resolution as u64 * 3;
        let action_counts = match &space {
            ActionSpace::Discrete { names } => {
                let per = (episodes as u64 * steps as u64) / names.len().max(1) as u64;
                vec![per; names.len()]
            }
            ActionSpace::Continuous { .. } => Vec::new(),
        };
        let stats = WorldDatasetStats {
            episodes: episodes as u64,
            frames: total_frames,
            min_episode_len: frames_per_ep,
            max_episode_len: frames_per_ep,
            mean_episode_len: frames_per_ep as f64,
            action_counts,
            bytes,
        };
        let meta = WorldDataset {
            id,
            name: name.clone(),
            path: format!("mock://{name}"),
            format: WorldDatasetFormat::Packed,
            env: Some(env_name.into()),
            resolution,
            fps: env.fps(),
            action_space: action_space_to_api(&space),
            episodes: episodes as u64,
            frames: total_frames,
            splits: WorldSplits { train: train as u64, val: val as u64, test: 0 },
            has_rewards: true,
            has_dones: true,
            created,
            stats: None,
        };
        Self { meta, stats, env_name: env_name.into(), steps_per_ep: steps, seed }
    }

    pub(super) fn episode_id(&self, idx: u64) -> String {
        format!("{}-ep{idx:04}", self.env_name)
    }

    pub(super) fn split_of(&self, idx: u64) -> Split {
        if idx < self.meta.splits.train { Split::Train } else { Split::Val }
    }

    pub(super) fn parse_episode_idx(&self, episode_id: &str) -> Option<u64> {
        let prefix = format!("{}-ep", self.env_name);
        let idx: u64 = episode_id.strip_prefix(&prefix)?.parse().ok()?;
        (idx < self.meta.episodes).then_some(idx)
    }

    pub(super) fn rollout_episode(&self, ep_idx: u64) -> ApiResult<EpisodeRollout> {
        let ep_seed = folo_data::mix_seed(&[self.seed, ep_idx, 0xE915_0DE5]);
        let mut env = create_env(
            &self.env_name,
            EnvConfig {
                resolution: [self.meta.resolution, self.meta.resolution],
                max_steps: self.steps_per_ep,
                ..EnvConfig::default()
            },
        )
        .map_err(|e| err("internal", e.to_string()))?;
        let space = env.action_space();
        let mut policy = ScriptedPolicy::new(PolicyKind::default());
        policy.reset();
        let mut rng = folo_data::Rng::derive(&[ep_seed, 0xA1C7_1045]);

        let first = env.reset(ep_seed);
        let mut frames = Vec::with_capacity(self.steps_per_ep as usize + 1);
        let mut actions = Vec::with_capacity(self.steps_per_ep as usize);
        let mut rewards = Vec::with_capacity(self.steps_per_ep as usize);
        let mut dones = Vec::with_capacity(self.steps_per_ep as usize);
        frames.push(first.frame);
        let mut info = first.info;
        for _ in 0..self.steps_per_ep {
            let act = policy.act(env.name(), &space, &info, &mut rng);
            let out = env.step(&act);
            actions.push(action_to_api(&act));
            rewards.push(out.reward);
            dones.push(out.done.is_done());
            frames.push(out.frame);
            info = out.info;
            if out.done.is_done() {
                break;
            }
        }
        Ok((frames, actions, rewards, dones))
    }
}

#[derive(Clone)]
struct MockWorldRun {
    run: WorldRun,
    metrics: WorldRunMetrics,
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

/// Deterministic in-process mock world-model store backing `MockBackend`.
pub(super) struct MockWorlds {
    inner: Mutex<MockWorldInner>,
}

impl MockWorlds {
    pub(super) fn new() -> Self {
        let h = |hours: f64| time::format(MOCK_NOW - (hours * 3600.0) as i64);
        let ds_arena = MockWorldDataset::new(
            "wds_arena".into(),
            "arena-64".into(),
            "arena",
            20,
            24,
            64,
            0.2,
            101,
            h(48.0),
        );
        let ds_breakout = MockWorldDataset::new(
            "wds_breakout".into(),
            "breakout-64".into(),
            "breakout",
            16,
            24,
            64,
            0.25,
            202,
            h(32.0),
        );
        let ds_drive = MockWorldDataset::new(
            "wds_drive".into(),
            "drive-64".into(),
            "drive",
            12,
            24,
            64,
            0.25,
            303,
            h(18.0),
        );

        let eval_arena = make_eval_report(28.4, 0.912, 4.6, 0.94, 0.085, 8, 11.8);
        let eval_breakout = make_eval_report(27.1, 0.894, 3.9, 0.91, 0.072, 8, 12.4);
        let eval_drive = make_eval_report(26.2, 0.871, 3.4, 0.88, 0.068, 8, 15.6);

        let mk_cfg =
            |name: &str, ds: &str, arch: WorldArch, epochs: u32, solver: WorldOdeSolver| WorldTrainConfig {
                name: name.into(),
                dataset_id: ds.into(),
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
            };
        let mk_run = |id: &str,
                      name: &str,
                      ds_id: &str,
                      ds_name: &str,
                      arch: WorldArch,
                      solver: WorldOdeSolver,
                      status: RunStatus,
                      (ep, epochs): (u32, u32),
                      (psnr, ssim, acs): (f32, f32, f32),
                      model_id: Option<&str>,
                      created_h: f64| {
            let done = !status.is_active();
            MockWorldRun {
                run: WorldRun {
                    id: id.into(),
                    name: name.into(),
                    status,
                    config: mk_cfg(name, ds_id, arch, epochs, solver),
                    created: h(created_h),
                    started: Some(h(created_h - 0.05)),
                    finished: done.then(|| h(created_h - 0.8)),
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
                    dataset_name: Some(ds_name.into()),
                    cloud: None,
                    has_checkpoint: ep > 0,
                    has_best: ep > 0,
                },
                metrics: build_run_metrics(ep, 4, psnr),
            }
        };
        let runs = vec![
            mk_run(
                "wrun_c303",
                "drive-world-s",
                "wds_drive",
                "drive-64",
                WorldArch::FoloWorldS,
                WorldOdeSolver::Midpoint,
                RunStatus::Running,
                (18, 50),
                (25.4, 0.861, 0.86),
                None,
                1.5,
            ),
            mk_run(
                "wrun_b202",
                "breakout-world-n",
                "wds_breakout",
                "breakout-64",
                WorldArch::FoloWorldN,
                WorldOdeSolver::Euler,
                RunStatus::Completed,
                (30, 30),
                (27.1, 0.894, 0.91),
                Some("wm_breakout"),
                22.0,
            ),
            mk_run(
                "wrun_a101",
                "arena-world-n",
                "wds_arena",
                "arena-64",
                WorldArch::FoloWorldN,
                WorldOdeSolver::Euler,
                RunStatus::Completed,
                (30, 30),
                (28.4, 0.912, 0.94),
                Some("wm_arena"),
                38.0,
            ),
        ];

        let mk_model = |id: &str,
                        name: &str,
                        env_name: &str,
                        arch: WorldArch,
                        solver: WorldOdeSolver,
                        action_space: WorldActionSpace,
                        (params, bytes): (u64, u64),
                        run_id: Option<&str>,
                        ds_id: &str,
                        eval: WorldEvalReport,
                        created_h: f64| MockWorldModel {
            model: WorldModel {
                id: id.into(),
                name: name.into(),
                arch,
                imgsz: 64,
                context_frames: 4,
                denoise_steps: 4,
                solver,
                action_space,
                predict_reward: true,
                predict_done: true,
                params,
                bytes,
                created: h(created_h),
                run_id: run_id.map(Into::into),
                dataset_id: Some(ds_id.into()),
                eval: Some(eval),
                precision: Some(ModelPrecision::F32),
                path: None,
                width: Some(64),
                height: Some(64),
                memory_channels: 0,
                latent_space: false,
            },
            env_name: env_name.into(),
        };
        let models = vec![
            mk_model(
                "wm_arena",
                "arena-world-n",
                "arena",
                WorldArch::FoloWorldN,
                WorldOdeSolver::Euler,
                ds_arena.meta.action_space.clone(),
                (3_420_000, 13_698_432),
                Some("wrun_a101"),
                "wds_arena",
                eval_arena,
                37.0,
            ),
            mk_model(
                "wm_breakout",
                "breakout-world-n",
                "breakout",
                WorldArch::FoloWorldN,
                WorldOdeSolver::Euler,
                ds_breakout.meta.action_space.clone(),
                (3_415_000, 13_678_432),
                Some("wrun_b202"),
                "wds_breakout",
                eval_breakout,
                21.1,
            ),
            mk_model(
                "wm_drive",
                "drive-world-s",
                "drive",
                WorldArch::FoloWorldS,
                WorldOdeSolver::Midpoint,
                ds_drive.meta.action_space.clone(),
                (11_240_000, 44_978_432),
                None,
                "wds_drive",
                eval_drive,
                16.0,
            ),
        ];

        Self {
            inner: Mutex::new(MockWorldInner {
                datasets: vec![ds_arena, ds_breakout, ds_drive],
                runs,
                models,
                sessions: HashMap::new(),
                seq: 1,
            }),
        }
    }

    pub(super) fn envs(&self) -> ApiResult<WorldEnvList> {
        Ok(WorldEnvList { envs: env_catalog() })
    }

    pub(super) fn datasets(&self, empty: bool) -> ApiResult<WorldDatasetList> {
        if empty {
            return Ok(WorldDatasetList { datasets: Vec::new() });
        }
        let g = self.inner.lock().unwrap();
        Ok(WorldDatasetList { datasets: g.datasets.iter().map(|d| d.meta.clone()).collect() })
    }

    #[allow(dead_code)]
    pub(super) fn dataset(&self, id: &str) -> ApiResult<WorldDataset> {
        let g = self.inner.lock().unwrap();
        let ds = g
            .datasets
            .iter()
            .find(|d| d.meta.id == id)
            .ok_or_else(|| err("dataset_not_found", format!("No world dataset '{id}'")))?;
        let mut out = ds.meta.clone();
        out.stats = Some(ds.stats.clone());
        Ok(out)
    }

    pub(super) fn create_synthetic_dataset(
        &self,
        req: &SyntheticWorldDataset,
        now: i64,
    ) -> ApiResult<WorldDataset> {
        let env_id = canonical_env(&req.env)?;
        let name = req.name.trim();
        if name.is_empty() {
            return Err(err("invalid_body", "Enter a dataset name"));
        }
        if req.episodes == 0 || req.steps == 0 || req.resolution < 32 {
            return Err(err("invalid_body", "Episodes, steps, and resolution must be valid"));
        }
        let mut g = self.inner.lock().unwrap();
        g.seq += 1;
        let id = format!("wds_{:04x}", (hash(name) ^ g.seq) & 0xFFFF);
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
        let mut out = ds.meta.clone();
        out.stats = Some(ds.stats.clone());
        g.datasets.push(ds);
        Ok(out)
    }

    pub(super) fn delete_dataset(&self, id: &str) -> ApiResult<()> {
        let mut g = self.inner.lock().unwrap();
        let before = g.datasets.len();
        g.datasets.retain(|d| d.meta.id != id);
        if g.datasets.len() == before {
            return Err(err("dataset_not_found", format!("No world dataset '{id}'")));
        }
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
                    total_reward: Some(((hash(&ep_id) % 36) as f32) * 0.25),
                    terminated: idx.is_multiple_of(5),
                    id: ep_id,
                    split: ds.split_of(idx),
                    frames: ds.steps_per_ep + 1,
                }
            })
            .collect();
        Ok(WorldEpisodePage { total, episodes })
    }

    #[allow(dead_code)]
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

    #[allow(dead_code)]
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
        self.inner
            .lock()
            .unwrap()
            .datasets
            .iter()
            .find(|d| d.meta.id == id)
            .cloned()
            .ok_or_else(|| err("dataset_not_found", format!("No world dataset '{id}'")))
    }

    pub(super) fn runs(&self, empty: bool) -> ApiResult<WorldRunList> {
        if empty {
            return Ok(WorldRunList { runs: Vec::new() });
        }
        let g = self.inner.lock().unwrap();
        Ok(WorldRunList { runs: g.runs.iter().map(|r| r.run.clone()).collect() })
    }

    #[allow(dead_code)]
    pub(super) fn run(&self, id: &str) -> ApiResult<WorldRun> {
        let g = self.inner.lock().unwrap();
        g.runs
            .iter()
            .find(|r| r.run.id == id)
            .map(|r| r.run.clone())
            .ok_or_else(|| err("run_not_found", format!("No world run '{id}'")))
    }

    pub(super) fn create_run(&self, req: &WorldTrainConfig, now: i64) -> ApiResult<WorldRun> {
        let mut g = self.inner.lock().unwrap();
        let ds = g
            .datasets
            .iter()
            .find(|d| d.meta.id == req.dataset_id)
            .cloned()
            .ok_or_else(|| err("dataset_not_found", format!("No world dataset '{}'", req.dataset_id)))?;
        g.seq += 1;
        let id = format!("wrun_{:04x}", (hash(&ds.meta.name) ^ g.seq) & 0xFFFF);
        let mut cfg = req.clone();
        if cfg.name.trim().is_empty() {
            cfg.name = format!("{}-{}", ds.meta.name, cfg.arch.as_str());
        }
        let spe = ds.meta.splits.train.clamp(1, 4);
        let created = time::format(now);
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
            device: "NVIDIA GeForce RTX 4080 SUPER (vulkan)".into(),
            model_id: None,
            error: None,
            error_code: None,
            queue_position: None,
            dataset_name: Some(ds.meta.name),
            cloud: None,
            has_checkpoint: true,
            has_best: true,
        };
        let metrics = build_run_metrics(1, spe, 23.8);
        g.runs.insert(0, MockWorldRun { run: run.clone(), metrics });
        Ok(run)
    }

    pub(super) fn stop_run(&self, id: &str, now: i64) -> ApiResult<WorldRun> {
        let mut g = self.inner.lock().unwrap();
        let entry = g
            .runs
            .iter_mut()
            .find(|r| r.run.id == id)
            .ok_or_else(|| err("run_not_found", format!("No world run '{id}'")))?;
        if !entry.run.status.is_active() {
            return Err(err("run_not_active", format!("World run '{id}' is not active")));
        }
        entry.run.status = RunStatus::Stopped;
        entry.run.eta_s = None;
        entry.run.finished = Some(time::format(now));
        Ok(entry.run.clone())
    }

    pub(super) fn delete_run(&self, id: &str) -> ApiResult<()> {
        let mut g = self.inner.lock().unwrap();
        let pos = g
            .runs
            .iter()
            .position(|r| r.run.id == id)
            .ok_or_else(|| err("run_not_found", format!("No world run '{id}'")))?;
        if g.runs[pos].run.status.is_active() {
            return Err(err("run_active", format!("World run '{id}' is still active")));
        }
        g.runs.remove(pos);
        Ok(())
    }

    pub(super) fn run_metrics(&self, id: &str) -> ApiResult<WorldRunMetrics> {
        let g = self.inner.lock().unwrap();
        g.runs
            .iter()
            .find(|r| r.run.id == id)
            .map(|r| r.metrics.clone())
            .ok_or_else(|| err("run_not_found", format!("No world run '{id}'")))
    }

    pub(super) fn models(&self, empty: bool) -> ApiResult<WorldModelList> {
        if empty {
            return Ok(WorldModelList { models: Vec::new() });
        }
        let g = self.inner.lock().unwrap();
        Ok(WorldModelList { models: g.models.iter().map(|m| m.model.clone()).collect() })
    }

    #[allow(dead_code)]
    pub(super) fn model(&self, id: &str) -> ApiResult<WorldModel> {
        let g = self.inner.lock().unwrap();
        g.models
            .iter()
            .find(|m| m.model.id == id)
            .map(|m| m.model.clone())
            .ok_or_else(|| err("model_not_found", format!("No world model '{id}'")))
    }

    pub(super) fn eval_model(&self, id: &str, req: &WorldEvalRequest) -> ApiResult<WorldEvalReport> {
        let mut g = self.inner.lock().unwrap();
        let entry = g
            .models
            .iter_mut()
            .find(|m| m.model.id == id)
            .ok_or_else(|| err("model_not_found", format!("No world model '{id}'")))?;
        let solver_bonus = match req.solver.unwrap_or(entry.model.solver) {
            WorldOdeSolver::Euler | WorldOdeSolver::Unknown => 0.0,
            WorldOdeSolver::Midpoint => 0.35,
            WorldOdeSolver::Heun => 0.50,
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
        let entry = g
            .models
            .iter()
            .find(|m| m.model.id == id)
            .ok_or_else(|| err("model_not_found", format!("No world model '{id}'")))?;
        let (ext, bytes) = match req.format {
            WorldExportFormat::FoloF16 => ("f16.folo", entry.model.bytes / 2),
            WorldExportFormat::FoloF32 => ("f32.folo", entry.model.bytes),
            WorldExportFormat::Onnx => ("onnx", entry.model.bytes + 96_000),
        };
        Ok(WorldExportResult {
            path: format!("D:/folo/world-models/{}.{ext}", entry.model.name),
            bytes,
            format: req.format,
        })
    }
}

pub(super) fn new_mock_worlds() -> Arc<MockWorlds> {
    Arc::new(MockWorlds::new())
}
