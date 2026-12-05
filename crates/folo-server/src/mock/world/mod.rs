//! Mock world-model store (`MockWorlds`) for `folo serve --mock`: deterministic seeded datasets,
//! simulated runs with live SSE streams, trained mock models, and live interactive sessions backed
//! directly by the real built-in `arena` / `breakout` / `drive` environments.
//!
//! Files: `mod.rs` (`MockWorlds`, datasets, models, `WorldStore` impl), `runs.rs` (simulated runs,
//! SSE broadcast, eval curves), and `sessions.rs` (live interactive `Environment` sessions and
//! non-mutating counterfactual branching rollouts via `clone_box()`).

mod runs;
mod sessions;

use std::collections::HashMap;
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, RwLock};
use std::time::{Duration, SystemTime};

use axum::http::StatusCode;
use folo_api::{
    CreateWorldSession, ModelPrecision, RegisterWorldDataset, RunStatus, Split, SyntheticWorldDataset,
    WorldAction, WorldArch, WorldDataset, WorldDatasetFormat, WorldDatasetStats, WorldEnvInfo,
    WorldEpisodeDetail, WorldEpisodePage, WorldEpisodeSummary, WorldEvalReport, WorldEvalRequest, WorldEvent,
    WorldExportFormat, WorldExportResult, WorldExportSpec, WorldModel, WorldOdeSolver, WorldResetRequest,
    WorldRolloutRequest, WorldRolloutResponse, WorldRun, WorldRunMetrics, WorldRunSamples, WorldSession,
    WorldSplits, WorldStepRequest, WorldStepResponse, WorldTrainConfig,
};
use folo_core::rng::Rng as CoreRng;
use folo_data::world::{ActionSpace, EnvConfig, Policy, PolicyKind, ScriptedPolicy, create_env};
use folo_world::{
    FlowWorldModel, OdeSolver, WorldActionConfig, WorldModelConfig, WorldScale, WorldWeightsMeta,
    write_world_weights_to_bytes,
};
use tokio::sync::broadcast;

use crate::error::{Error, Result};
use crate::index::requested_path;
use crate::store::{ImageData, SseFrame, Weights, WeightsBody, WeightsFormat, weights_file_name};
use crate::util::{fnv1a, mix64, rfc3339, slug, unique_id, unix_now};
use crate::world::datasets::open_world_checked;
use crate::world::envs::{canonical_env, catalog};
use crate::world::runs::world_run_model_id;
use crate::world::{
    WorldEpisodeQuery, WorldRunSseResync, WorldRunSseSubscription, WorldStore, action_space_to_api,
    action_space_to_data, action_to_api, default_world_run_name, encode_png, err_dataset_not_found,
    err_episode_not_found, err_invalid_config, err_invalid_dataset, err_model_not_found, err_run_active,
    err_run_not_active, err_run_not_found, err_unknown_format, parse_solver, validate_synthetic_world_req,
    validate_world_train_config, world_error,
};

use runs::{
    EVENT_BUFFER, MockEvalCurve, MockRun, MockRunState, mock_eval_report, seeded_completed_run,
    simulate_mock_run,
};
use sessions::MockSessionPool;

pub(super) type EpisodeRollout = (Vec<folo_data::Image>, Vec<WorldAction>, Vec<f32>, Vec<bool>);

pub(super) struct MockDatasetSpec<'a> {
    pub id: String,
    pub name: String,
    pub env_name: &'a str,
    pub episodes: u32,
    pub steps: u32,
    pub resolution: u32,
    pub val_fraction: f32,
    pub seed: u64,
    pub created: String,
}

#[derive(Clone)]
pub(super) struct MockDataset {
    pub meta: WorldDataset,
    pub stats: WorldDatasetStats,
    pub env_name: String,
    pub steps_per_ep: u32,
    pub seed: u64,
}

impl MockDataset {
    pub(super) fn from_spec(spec: MockDatasetSpec<'_>) -> Self {
        let env = create_env(
            spec.env_name,
            EnvConfig {
                resolution: [spec.resolution, spec.resolution],
                max_steps: spec.steps,
                ..EnvConfig::default()
            },
        )
        .expect("built-in env");
        let space = env.action_space();
        let val = (((spec.episodes as f64) * (spec.val_fraction as f64)).round() as u32).min(spec.episodes);
        let train = spec.episodes - val;
        let frames_per_ep = spec.steps as u64 + 1;
        let total_frames = (spec.episodes as u64) * frames_per_ep;
        let total_bytes = total_frames * (spec.resolution as u64) * (spec.resolution as u64) * 3;
        let action_counts = match &space {
            ActionSpace::Discrete { names } => {
                let per = ((spec.episodes as u64) * (spec.steps as u64)) / (names.len().max(1) as u64);
                vec![per; names.len()]
            }
            ActionSpace::Continuous { .. } => Vec::new(),
        };
        let stats = WorldDatasetStats {
            episodes: spec.episodes as u64,
            frames: total_frames,
            min_episode_len: frames_per_ep,
            max_episode_len: frames_per_ep,
            mean_episode_len: frames_per_ep as f64,
            action_counts,
            bytes: total_bytes,
        };
        let meta = WorldDataset {
            id: spec.id,
            name: spec.name.clone(),
            path: format!("mock://{}", spec.name),
            format: WorldDatasetFormat::Packed,
            env: Some(spec.env_name.to_string()),
            resolution: spec.resolution,
            fps: env.fps(),
            action_space: action_space_to_api(&space),
            episodes: spec.episodes as u64,
            frames: total_frames,
            splits: WorldSplits { train: train as u64, val: val as u64, test: 0 },
            has_rewards: true,
            has_dones: true,
            created: spec.created,
            stats: None,
        };
        Self { meta, stats, env_name: spec.env_name.to_string(), steps_per_ep: spec.steps, seed: spec.seed }
    }

    pub(super) fn episode_count(&self, split: Option<Split>) -> u64 {
        match split {
            None => self.meta.episodes,
            Some(Split::Train) => self.meta.splits.train,
            Some(Split::Val) => self.meta.splits.val,
            Some(Split::Test) => self.meta.splits.test,
        }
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

    pub(super) fn rollout_episode(&self, ep_idx: u64) -> Result<EpisodeRollout> {
        let ep_seed = folo_data::mix_seed(&[self.seed, ep_idx, 0xE915_0DE5]);
        let mut env = create_env(
            &self.env_name,
            EnvConfig {
                resolution: [self.meta.resolution, self.meta.resolution],
                max_steps: self.steps_per_ep,
                ..EnvConfig::default()
            },
        )
        .map_err(|e| Error::internal(e.to_string()))?;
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
            let a = policy.act(env.name(), &space, &info, &mut rng);
            let out = env.step(&a);
            actions.push(action_to_api(&a));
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
pub(super) struct MockModelEntry {
    pub model: WorldModel,
    pub env_name: String,
}

/// Deterministic mock [`WorldStore`] implementation used by [`crate::MockStore`].
pub struct MockWorlds {
    datasets: RwLock<Vec<MockDataset>>,
    runs: RwLock<Vec<Arc<MockRun>>>,
    models: Arc<RwLock<Vec<MockModelEntry>>>,
    sessions: Mutex<MockSessionPool>,
    weights_cache: Mutex<HashMap<String, axum::body::Bytes>>,
}

impl Default for MockWorlds {
    fn default() -> Self {
        Self::new()
    }
}

impl MockWorlds {
    /// Seeds deterministic mock world datasets, finished runs, and models.
    pub fn new() -> Self {
        let ds_arena = MockDataset::from_spec(MockDatasetSpec {
            id: "wds_arena".into(),
            name: "arena-64".into(),
            env_name: "arena",
            episodes: 20,
            steps: 24,
            resolution: 64,
            val_fraction: 0.2,
            seed: 101,
            created: "2026-11-05T10:00:00Z".into(),
        });
        let ds_breakout = MockDataset::from_spec(MockDatasetSpec {
            id: "wds_breakout".into(),
            name: "breakout-64".into(),
            env_name: "breakout",
            episodes: 16,
            steps: 24,
            resolution: 64,
            val_fraction: 0.25,
            seed: 202,
            created: "2026-11-06T12:00:00Z".into(),
        });
        let ds_drive = MockDataset::from_spec(MockDatasetSpec {
            id: "wds_drive".into(),
            name: "drive-64".into(),
            env_name: "drive",
            episodes: 12,
            steps: 24,
            resolution: 64,
            val_fraction: 0.25,
            seed: 303,
            created: "2026-11-07T14:00:00Z".into(),
        });

        let eval_arena = mock_eval_report(MockEvalCurve {
            psnr_1: 28.4,
            ssim_1: 0.91,
            delta_psnr: 4.6,
            acs_acc: 0.94,
            acs_div: 0.085,
            has_reward: true,
            has_done: true,
            horizon: 4,
        });
        let eval_breakout = mock_eval_report(MockEvalCurve {
            psnr_1: 27.1,
            ssim_1: 0.89,
            delta_psnr: 3.9,
            acs_acc: 0.91,
            acs_div: 0.072,
            has_reward: true,
            has_done: true,
            horizon: 4,
        });
        let eval_drive = mock_eval_report(MockEvalCurve {
            psnr_1: 26.2,
            ssim_1: 0.87,
            delta_psnr: 3.4,
            acs_acc: 0.88,
            acs_div: 0.068,
            has_reward: true,
            has_done: true,
            horizon: 4,
        });

        let run_a =
            seeded_completed_run("wrun_a101", "arena-world-n", &ds_arena, "wm_arena", "2026-11-06T08:00:00Z");
        let run_b = seeded_completed_run(
            "wrun_b202",
            "breakout-world-n",
            &ds_breakout,
            "wm_breakout",
            "2026-11-07T09:00:00Z",
        );

        let models = vec![
            MockModelEntry {
                model: WorldModel {
                    id: "wm_arena".into(),
                    name: "arena-world-n".into(),
                    arch: WorldArch::FoloWorldN,
                    imgsz: 64,
                    context_frames: 4,
                    denoise_steps: 4,
                    solver: WorldOdeSolver::Euler,
                    action_space: ds_arena.meta.action_space.clone(),
                    predict_reward: true,
                    predict_done: true,
                    params: 3_420_000,
                    bytes: 13_698_432,
                    created: "2026-11-06T08:12:00Z".into(),
                    run_id: Some("wrun_a101".into()),
                    dataset_id: Some("wds_arena".into()),
                    eval: Some(eval_arena),
                    precision: Some(ModelPrecision::F32),
                    path: None,
                    width: Some(64),
                    height: Some(64),
                    memory_channels: 0,
                    latent_space: false,
                },
                env_name: "arena".into(),
            },
            MockModelEntry {
                model: WorldModel {
                    id: "wm_breakout".into(),
                    name: "breakout-world-n".into(),
                    arch: WorldArch::FoloWorldN,
                    imgsz: 64,
                    context_frames: 4,
                    denoise_steps: 4,
                    solver: WorldOdeSolver::Euler,
                    action_space: ds_breakout.meta.action_space.clone(),
                    predict_reward: true,
                    predict_done: true,
                    params: 3_415_000,
                    bytes: 13_678_432,
                    created: "2026-11-07T09:15:00Z".into(),
                    run_id: Some("wrun_b202".into()),
                    dataset_id: Some("wds_breakout".into()),
                    eval: Some(eval_breakout),
                    precision: Some(ModelPrecision::F32),
                    path: None,
                    width: Some(64),
                    height: Some(64),
                    memory_channels: 0,
                    latent_space: false,
                },
                env_name: "breakout".into(),
            },
            MockModelEntry {
                model: WorldModel {
                    id: "wm_drive".into(),
                    name: "drive-world-s".into(),
                    arch: WorldArch::FoloWorldS,
                    imgsz: 64,
                    context_frames: 4,
                    denoise_steps: 4,
                    solver: WorldOdeSolver::Midpoint,
                    action_space: ds_drive.meta.action_space.clone(),
                    predict_reward: true,
                    predict_done: true,
                    params: 11_240_000,
                    bytes: 44_978_432,
                    created: "2026-11-07T15:00:00Z".into(),
                    run_id: None,
                    dataset_id: Some("wds_drive".into()),
                    eval: Some(eval_drive),
                    precision: Some(ModelPrecision::F32),
                    path: None,
                    width: Some(64),
                    height: Some(64),
                    memory_channels: 0,
                    latent_space: false,
                },
                env_name: "drive".into(),
            },
        ];

        Self {
            datasets: RwLock::new(vec![ds_arena, ds_breakout, ds_drive]),
            runs: RwLock::new(vec![run_a, run_b]),
            models: Arc::new(RwLock::new(models)),
            sessions: Mutex::new(MockSessionPool::default()),
            weights_cache: Mutex::new(HashMap::new()),
        }
    }

    fn find_dataset(&self, id: &str) -> Result<MockDataset> {
        self.datasets
            .read()
            .unwrap_or_else(|p| p.into_inner())
            .iter()
            .find(|d| d.meta.id == id)
            .cloned()
            .ok_or_else(|| err_dataset_not_found(id))
    }

    fn find_run(&self, id: &str) -> Result<Arc<MockRun>> {
        self.runs
            .read()
            .unwrap_or_else(|p| p.into_inner())
            .iter()
            .find(|r| r.id == id)
            .cloned()
            .ok_or_else(|| err_run_not_found(id))
    }

    fn find_model(&self, id: &str) -> Result<MockModelEntry> {
        self.models
            .read()
            .unwrap_or_else(|p| p.into_inner())
            .iter()
            .find(|m| m.model.id == id)
            .cloned()
            .ok_or_else(|| err_model_not_found(id))
    }
}

impl WorldStore for MockWorlds {
    fn list_envs(&self) -> Result<Vec<WorldEnvInfo>> {
        Ok(catalog())
    }

    fn list_datasets(&self) -> Result<Vec<WorldDataset>> {
        Ok(self.datasets.read().unwrap_or_else(|p| p.into_inner()).iter().map(|d| d.meta.clone()).collect())
    }

    fn register_dataset(&self, req: RegisterWorldDataset) -> Result<WorldDataset> {
        if req.format == WorldDatasetFormat::Unknown {
            return Err(err_unknown_format(
                "unknown world dataset format (expected `auto`, `packed`, or `frames`)",
            ));
        }
        let path_str = requested_path(&req.path)?;
        let loaded = open_world_checked(Path::new(&path_str), req.format)?;
        let env_name = loaded.manifest.environment.as_deref().unwrap_or("arena");
        let name =
            req.name.as_deref().map(str::trim).filter(|s| !s.is_empty()).map(String::from).unwrap_or_else(
                || loaded.root.file_name().and_then(|s| s.to_str()).unwrap_or("world-dataset").to_string(),
            );
        let [tr, va, _] = loaded.split_sizes();
        let total = (tr + va).max(1) as u32;
        let val_frac = if total > 0 { va as f32 / total as f32 } else { 0.2 };
        let res = loaded.manifest.resolution[0].max(loaded.manifest.resolution[1]).max(32);
        let mut list = self.datasets.write().unwrap_or_else(|p| p.into_inner());
        let id = unique_id("wds", fnv1a(path_str.as_bytes()) ^ unix_now().to_bits(), |c| {
            list.iter().any(|d| d.meta.id == c)
        });
        let mut ds = MockDataset::from_spec(MockDatasetSpec {
            id,
            name,
            env_name: canonical_env(env_name).unwrap_or("arena"),
            episodes: total,
            steps: 16,
            resolution: res,
            val_fraction: val_frac,
            seed: loaded.manifest.seed.unwrap_or(0),
            created: rfc3339(unix_now()),
        });
        ds.meta.path = folo_api::json::path(&loaded.root);
        let mut out = ds.meta.clone();
        out.stats = Some(ds.stats.clone());
        list.push(ds);
        Ok(out)
    }

    fn create_synthetic_dataset(&self, req: SyntheticWorldDataset) -> Result<WorldDataset> {
        let env_id = validate_synthetic_world_req(&req)?;
        let mut list = self.datasets.write().unwrap_or_else(|p| p.into_inner());
        let id = unique_id("wds", fnv1a(req.name.as_bytes()) ^ unix_now().to_bits(), |c| {
            list.iter().any(|d| d.meta.id == c)
        });
        let ds = MockDataset::from_spec(MockDatasetSpec {
            id,
            name: req.name.trim().to_string(),
            env_name: env_id,
            episodes: req.episodes,
            steps: req.steps,
            resolution: req.resolution,
            val_fraction: req.val_fraction,
            seed: req.seed,
            created: rfc3339(unix_now()),
        });
        let mut out = ds.meta.clone();
        out.stats = Some(ds.stats.clone());
        list.push(ds);
        Ok(out)
    }

    fn get_dataset(&self, id: &str) -> Result<WorldDataset> {
        let ds = self.find_dataset(id)?;
        let mut out = ds.meta;
        out.stats = Some(ds.stats);
        Ok(out)
    }

    fn delete_dataset(&self, id: &str) -> Result<()> {
        let mut list = self.datasets.write().unwrap_or_else(|p| p.into_inner());
        let before = list.len();
        list.retain(|d| d.meta.id != id);
        if list.len() == before {
            return Err(err_dataset_not_found(id));
        }
        Ok(())
    }

    fn list_episodes(&self, id: &str, q: &WorldEpisodeQuery) -> Result<WorldEpisodePage> {
        let ds = self.find_dataset(id)?;
        let total = ds.episode_count(q.split);
        let base_idx = match q.split {
            None | Some(Split::Train) => 0u64,
            Some(Split::Val) => ds.meta.splits.train,
            Some(Split::Test) => ds.meta.episodes,
        };
        let start = q.offset.min(total);
        let end = q.offset.saturating_add(q.limit).min(total);
        let mut episodes = Vec::with_capacity((end - start) as usize);
        for rel in start..end {
            let idx = base_idx + rel;
            let ep_id = ds.episode_id(idx);
            let enc_ep = folo_client::encode(&ep_id);
            let split = ds.split_of(idx);
            let rew = ((mix64(ds.seed ^ idx) % 40) as f32) * 0.25;
            episodes.push(WorldEpisodeSummary {
                thumb_url: Some(format!("/api/world/datasets/{id}/episodes/{enc_ep}/frames/0")),
                id: ep_id,
                split,
                frames: ds.steps_per_ep + 1,
                total_reward: Some(rew),
                terminated: false,
            });
        }
        Ok(WorldEpisodePage { total, episodes })
    }

    fn get_episode(&self, id: &str, episode_id: &str) -> Result<WorldEpisodeDetail> {
        let ds = self.find_dataset(id)?;
        let idx = ds.parse_episode_idx(episode_id).ok_or_else(|| err_episode_not_found(id, episode_id))?;
        let (frames, actions, rewards, dones) = ds.rollout_episode(idx)?;
        let n = frames.len() as u32;
        let enc_ep = folo_client::encode(episode_id);
        let frame_urls =
            (0..n).map(|i| format!("/api/world/datasets/{id}/episodes/{enc_ep}/frames/{i}")).collect();
        Ok(WorldEpisodeDetail {
            id: episode_id.to_string(),
            dataset_id: id.to_string(),
            split: ds.split_of(idx),
            frames: n,
            resolution: ds.meta.resolution,
            actions,
            rewards: Some(rewards),
            dones: Some(dones),
            frame_urls,
        })
    }

    fn episode_frame(&self, id: &str, episode_id: &str, frame: u32) -> Result<ImageData> {
        let ds = self.find_dataset(id)?;
        let idx = ds.parse_episode_idx(episode_id).ok_or_else(|| err_episode_not_found(id, episode_id))?;
        let (frames, _, _, _) = ds.rollout_episode(idx)?;
        let img = frames.get(frame as usize).ok_or_else(|| err_episode_not_found(id, episode_id))?;
        Ok(ImageData { content_type: "image/png", bytes: encode_png(img)?, immutable: true })
    }

    fn list_runs(&self) -> Result<Vec<WorldRun>> {
        let mut out: Vec<WorldRun> = self
            .runs
            .read()
            .unwrap_or_else(|p| p.into_inner())
            .iter()
            .map(|r| r.state.lock().unwrap_or_else(|p| p.into_inner()).run.clone())
            .collect();
        out.sort_by(|a, b| b.created.cmp(&a.created).then_with(|| b.id.cmp(&a.id)));
        Ok(out)
    }

    fn create_run(&self, mut config: WorldTrainConfig) -> Result<WorldRun> {
        validate_world_train_config(&config)?;
        if let Some(n) = config.device.strip_prefix("gpu:").and_then(|n| n.parse::<u32>().ok())
            && n != 0
        {
            return Err(Error::new(
                StatusCode::NOT_FOUND,
                "device_not_found",
                format!("gpu:{n} does not exist (this mock server has only gpu:0)"),
            )
            .hint("use auto, cpu or gpu:0"));
        }
        if config.amp && config.device == "cpu" {
            return Err(crate::engine::engine_error(folo_vision::train::amp_not_supported(
                "the run is on the CPU",
            )));
        }
        let ds = self.find_dataset(&config.dataset_id)?;
        if ds.meta.splits.train == 0 {
            return Err(err_invalid_dataset(format!(
                "world dataset '{}' has no training episodes",
                ds.meta.id
            )));
        }
        if config.name.trim().is_empty() {
            config.name = default_world_run_name(&ds.meta.name, config.arch);
        }
        let device = if config.device == "cpu" {
            "CPU".to_string()
        } else {
            "NVIDIA GeForce RTX 4080 SUPER (vulkan)".to_string()
        };
        let mut runs = self.runs.write().unwrap_or_else(|p| p.into_inner());
        let id = unique_id("wrun", fnv1a(config.name.as_bytes()) ^ unix_now().to_bits(), |c| {
            runs.iter().any(|r| r.id == c)
        });
        let model_id = format!("wm_{}", id.strip_prefix("wrun_").unwrap_or(&id));
        let steps_per_epoch = ds.meta.splits.train.clamp(1, 4);
        let run = WorldRun {
            id: id.clone(),
            name: config.name.clone(),
            status: RunStatus::Queued,
            epochs: config.epochs,
            config: config.clone(),
            created: rfc3339(unix_now()),
            started: None,
            finished: None,
            epoch: 0,
            step: 0,
            steps_per_epoch,
            eta_s: None,
            best: None,
            device,
            model_id: None,
            error: None,
            error_code: None,
            queue_position: Some(1),
            dataset_name: Some(ds.meta.name.clone()),
            cloud: None,
            has_checkpoint: false,
            has_best: false,
        };
        let (sse_tx, _) = broadcast::channel(EVENT_BUFFER);
        let entry = Arc::new(MockRun {
            id: id.clone(),
            state: Mutex::new(MockRunState {
                run: run.clone(),
                steps: Vec::new(),
                epochs: Vec::new(),
                samples: HashMap::new(),
                sample_pngs: HashMap::new(),
                deleted: false,
            }),
            sse_tx,
            stop: Arc::new(AtomicBool::new(false)),
        });
        runs.push(entry.clone());
        drop(runs);

        let models = self.models.clone();
        let ds_clone = ds.clone();
        let _ = std::thread::Builder::new().name(format!("mock-{id}")).spawn(move || {
            simulate_mock_run(entry, models, ds_clone, model_id, steps_per_epoch);
        });
        Ok(run)
    }

    fn get_run(&self, id: &str) -> Result<WorldRun> {
        let r = self.find_run(id)?;
        let st = r.state.lock().unwrap_or_else(|p| p.into_inner());
        Ok(st.run.clone())
    }

    fn stop_run(&self, id: &str) -> Result<WorldRun> {
        let r = self.find_run(id)?;
        let mut st = r.state.lock().unwrap_or_else(|p| p.into_inner());
        if !st.run.status.is_active() {
            let s = serde_json::to_value(st.run.status)
                .ok()
                .and_then(|v| v.as_str().map(String::from))
                .unwrap_or_default();
            return Err(err_run_not_active(id, &s));
        }
        r.stop.store(true, Ordering::Release);
        st.run.status = RunStatus::Stopping;
        r.broadcast(&WorldEvent::Status(MockRun::status_event(&st.run)));
        Ok(st.run.clone())
    }

    fn delete_run(&self, id: &str) -> Result<()> {
        let r = self.find_run(id)?;
        {
            let mut st = r.state.lock().unwrap_or_else(|p| p.into_inner());
            if st.run.status.is_active() {
                return Err(err_run_active(id));
            }
            st.deleted = true;
        }
        self.runs.write().unwrap_or_else(|p| p.into_inner()).retain(|x| x.id != id);
        Ok(())
    }

    fn run_metrics(&self, id: &str) -> Result<WorldRunMetrics> {
        let r = self.find_run(id)?;
        let st = r.state.lock().unwrap_or_else(|p| p.into_inner());
        Ok(WorldRunMetrics { steps: st.steps.clone(), epochs: st.epochs.clone() })
    }

    fn run_samples(&self, id: &str, epoch: Option<u32>) -> Result<WorldRunSamples> {
        let r = self.find_run(id)?;
        let st = r.state.lock().unwrap_or_else(|p| p.into_inner());
        let ep = match epoch {
            Some(e) => e,
            None => *st.samples.keys().max().ok_or_else(|| {
                Error::new(
                    StatusCode::NOT_FOUND,
                    "epoch_not_available",
                    format!("world run '{id}' has no samples yet"),
                )
            })?,
        };
        st.samples.get(&ep).cloned().ok_or_else(|| {
            Error::new(
                StatusCode::NOT_FOUND,
                "epoch_not_available",
                format!("world run '{id}' has no samples for epoch {ep}"),
            )
        })
    }

    fn run_sample_png(&self, id: &str, sample_id: &str) -> Result<ImageData> {
        let r = self.find_run(id)?;
        let st = r.state.lock().unwrap_or_else(|p| p.into_inner());
        let bytes = st.sample_pngs.get(sample_id).cloned().ok_or_else(|| {
            Error::new(
                StatusCode::NOT_FOUND,
                "epoch_not_available",
                format!("sample '{sample_id}' does not exist for world run '{id}'"),
            )
        })?;
        Ok(ImageData { content_type: "image/png", bytes, immutable: true })
    }

    fn subscribe_run_sse(&self, id: &str) -> Result<WorldRunSseSubscription> {
        let r = self.find_run(id)?;
        let (initial, stream) = {
            let st = r.state.lock().unwrap_or_else(|p| p.into_inner());
            let rx = r.sse_tx.subscribe();
            let snap = SseFrame::world(&WorldEvent::Status(MockRun::status_event(&st.run)));
            (snap, rx)
        };
        let weak = Arc::downgrade(&r);
        let resync: WorldRunSseResync = Arc::new(move || {
            let run = weak.upgrade()?;
            let st = run.state.lock().unwrap_or_else(|p| p.into_inner());
            if st.deleted {
                return None;
            }
            Some((MockRun::status_event(&st.run), run.sse_tx.subscribe()))
        });
        Ok(WorldRunSseSubscription { initial, stream, resync: Some(resync) })
    }

    fn list_models(&self) -> Result<Vec<WorldModel>> {
        let mut out: Vec<WorldModel> =
            self.models.read().unwrap_or_else(|p| p.into_inner()).iter().map(|m| m.model.clone()).collect();
        out.sort_by(|a, b| b.created.cmp(&a.created).then_with(|| a.id.cmp(&b.id)));
        Ok(out)
    }

    fn get_model(&self, id: &str) -> Result<WorldModel> {
        Ok(self.find_model(id)?.model)
    }

    fn eval_model(&self, id: &str, req: WorldEvalRequest) -> Result<WorldEvalReport> {
        if let Some(s) = req.solver {
            parse_solver(s)?;
        }
        if let Some(n) = req.denoise_steps
            && !(1..=128).contains(&n)
        {
            return Err(err_invalid_config("denoise_steps must be in 1..=128"));
        }
        if let Some(h) = req.rollout_horizon
            && !(1..=64).contains(&h)
        {
            return Err(err_invalid_config("rollout_horizon must be in 1..=64"));
        }
        if let Some(ep) = req.episodes
            && !(1..=1000).contains(&ep)
        {
            return Err(err_invalid_config("episodes must be in 1..=1000"));
        }
        let entry = self.find_model(id)?;
        let ds_opt = if let Some(ref ds_id) = req.dataset_id {
            Some(self.find_dataset(ds_id)?)
        } else if let Some(ref ds_id) = entry.model.dataset_id {
            self.find_dataset(ds_id).ok()
        } else {
            None
        };
        if let Some(ref ds) = ds_opt {
            let target_split = req.split.unwrap_or(Split::Val);
            if ds.episode_count(Some(target_split)) == 0 {
                let err = err_invalid_dataset(format!(
                    "split '{}' has no episodes to evaluate",
                    match target_split {
                        Split::Train => "train",
                        Split::Val => "val",
                        Split::Test => "test",
                    }
                ));
                return Err(if target_split == Split::Val && ds.meta.splits.train > 0 {
                    err.hint("pass `\"split\": \"train\"` to evaluate on the training split")
                } else {
                    err
                });
            }
        }
        let horizon = req.rollout_horizon.unwrap_or(4) as usize;
        let report = mock_eval_report(MockEvalCurve {
            psnr_1: 27.8,
            ssim_1: 0.90,
            delta_psnr: 4.2,
            acs_acc: 0.92,
            acs_div: 0.078,
            has_reward: entry.model.predict_reward,
            has_done: entry.model.predict_done,
            horizon,
        });
        let mut models = self.models.write().unwrap_or_else(|p| p.into_inner());
        if let Some(m) = models.iter_mut().find(|m| m.model.id == id) {
            m.model.eval = Some(report.clone());
        }
        Ok(report)
    }

    fn export_model(&self, id: &str, spec: WorldExportSpec) -> Result<WorldExportResult> {
        if spec.format == WorldExportFormat::Onnx {
            return Err(Error::not_implemented("ONNX export for world models")
                .hint("export `folo-f16` or `folo-f32` instead"));
        }
        let entry = self.find_model(id)?;
        let (suffix, precision, factor) = match spec.format {
            WorldExportFormat::FoloF16 => ("f16", ModelPrecision::F16, 2u64),
            WorldExportFormat::FoloF32 => ("f32", ModelPrecision::F32, 4u64),
            WorldExportFormat::Onnx => unreachable!(),
        };
        let bytes = entry.model.params * factor + 18_432;
        let stem = slug(&entry.model.name, "world-model");
        let id_slug = slug(&entry.model.id, "model");
        let path = format!("mock://world/models/{stem}-{id_slug}-{suffix}.folo");
        let mut models = self.models.write().unwrap_or_else(|p| p.into_inner());
        let new_id = unique_id("wm", fnv1a(path.as_bytes()) ^ unix_now().to_bits(), |c| {
            models.iter().any(|m| m.model.id == c)
        });
        let mut exported = entry.model.clone();
        exported.id = new_id;
        exported.name = format!("{}-{suffix}", entry.model.name);
        exported.bytes = bytes;
        exported.precision = Some(precision);
        exported.run_id = None;
        exported.created = rfc3339(unix_now());
        models.push(MockModelEntry { model: exported, env_name: entry.env_name });
        Ok(WorldExportResult { path, bytes, format: spec.format })
    }

    fn model_weights(&self, id: &str) -> Result<Weights> {
        let entry = self.find_model(id)?;
        let bytes = {
            let mut cache = self.weights_cache.lock().unwrap_or_else(|p| p.into_inner());
            if let Some(b) = cache.get(id) {
                b.clone()
            } else {
                let action_space = action_space_to_data(&entry.model.action_space)?;
                let action_cfg = WorldActionConfig::from_action_space(&action_space).map_err(world_error)?;
                let cfg = WorldModelConfig::new(WorldScale::TinyTest, [32, 32], 2, action_cfg)
                    .with_reward_done(entry.model.predict_reward || entry.model.predict_done);
                let model = FlowWorldModel::new(cfg.clone(), &mut CoreRng::seed(0)).map_err(world_error)?;
                let meta = WorldWeightsMeta::new(cfg, OdeSolver::Euler, 2, Some(action_space))
                    .map_err(world_error)?;
                let raw = write_world_weights_to_bytes(&model, &meta, None).map_err(world_error)?;
                let b = axum::body::Bytes::from(raw);
                cache.insert(id.to_string(), b.clone());
                b
            }
        };
        let len = bytes.len() as u64;
        let etag = format!("\"{:016x}-{len:x}\"", fnv1a(&bytes));
        Ok(Weights {
            body: WeightsBody::Bytes(bytes),
            len,
            modified: SystemTime::UNIX_EPOCH + Duration::from_secs(1_762_416_000),
            etag,
            file_name: weights_file_name(&entry.model.name, WeightsFormat::Stored),
        })
    }

    fn delete_model(&self, id: &str) -> Result<()> {
        for r in self.runs.read().unwrap_or_else(|p| p.into_inner()).iter() {
            let st = r.state.lock().unwrap_or_else(|p| p.into_inner());
            if st.run.status.is_active()
                && (world_run_model_id(&st.run.id, false) == id
                    || world_run_model_id(&st.run.id, true) == id
                    || st.run.model_id.as_deref() == Some(id))
            {
                return Err(err_run_active(&st.run.id));
            }
        }
        let entry = self.find_model(id)?;
        if let Some(ref run_id) = entry.model.run_id
            && let Ok(r) = self.find_run(run_id)
        {
            let mut st = r.state.lock().unwrap_or_else(|p| p.into_inner());
            if st.run.status.is_active() {
                return Err(err_run_active(run_id));
            }
            if st.run.model_id.as_deref() == Some(id) {
                st.run.model_id = None;
            }
        }
        self.models.write().unwrap_or_else(|p| p.into_inner()).retain(|m| m.model.id != id);
        self.weights_cache.lock().unwrap_or_else(|p| p.into_inner()).remove(id);
        Ok(())
    }

    fn create_session(&self, req: CreateWorldSession) -> Result<WorldSession> {
        self.create_session_impl(req)
    }

    fn get_session(&self, id: &str) -> Result<WorldSession> {
        self.get_session_impl(id)
    }

    fn step_session(&self, id: &str, req: WorldStepRequest) -> Result<WorldStepResponse> {
        self.step_session_impl(id, req)
    }

    fn reset_session(&self, id: &str, req: WorldResetRequest) -> Result<WorldSession> {
        self.reset_session_impl(id, req)
    }

    fn rollout_session(&self, id: &str, req: WorldRolloutRequest) -> Result<WorldRolloutResponse> {
        self.rollout_session_impl(id, req)
    }

    fn session_frame(&self, id: &str, key: &str) -> Result<ImageData> {
        self.session_frame_impl(id, key)
    }

    fn delete_session(&self, id: &str) -> Result<()> {
        self.delete_session_impl(id)
    }
}
