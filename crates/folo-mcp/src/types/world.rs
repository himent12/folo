//! Arguments and compact results of the nine world-model MCP tools (docs/MCP.md).
//! Output schemas are rendered with `terse_output` (descriptions stripped), so only input `*Args` carry field docs.

use folo_api::{
    Compute, Optimizer, RunStatus, Split, WorldAction, WorldActionSpace, WorldArch, WorldBestEpoch,
    WorldDataset, WorldDatasetFormat, WorldDatasetStats, WorldEnvInfo, WorldEpisodeSummary, WorldEpoch,
    WorldEvalReport, WorldHorizonMetric, WorldModel, WorldOdeSolver, WorldRun, WorldRunSamples, WorldSession,
    WorldSessionInit, WorldSplits, WorldStep, WorldStepFrame,
};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};

args_structs! {
    /// `world_synth`: generate a synthetic episode dataset (`env` + `name`) or register an existing folder (`path`).
    WorldSynthArgs {
        /// Built-in environment id (`arena`, `breakout`, `drive`). Mutually exclusive with `path`.
        #[serde(default)] pub env: Option<String>,
        /// Existing world dataset folder on disk (absolute or relative to `--data-dir`). Mutually exclusive with `env`.
        #[serde(default)] pub path: Option<String>,
        /// Display name (required with `env`; optional with `path`).
        #[serde(default)] pub name: Option<String>,
        /// On-disk format for `path` (`auto`, `packed`, `frames`).
        #[serde(default)] pub format: Option<WorldDatasetFormat>,
        /// Episodes to generate (1..=10000, default 100; `env` only).
        #[serde(default)] #[schemars(range(min = 1, max = 10_000))] pub episodes: Option<u32>,
        /// Steps per episode (2..=4096, default 64; `env` only).
        #[serde(default)] #[schemars(range(min = 2, max = 4096))] pub steps: Option<u32>,
        /// Square frame size in pixels, multiple of 8 in 32..=512 (default 64; `env` only).
        #[serde(default)] #[schemars(range(min = 32, max = 512))] pub resolution: Option<u32>,
        /// Validation split fraction in 0..=1 (default 0.2; `env` only).
        #[serde(default)] #[schemars(range(min = 0.0, max = 1.0))] pub val_fraction: Option<f32>,
        /// RNG seed (`env` only).
        #[serde(default)] pub seed: Option<u64>,
    }
    /// `world_datasets`: list built-in envs, list world datasets, inspect one dataset, or browse its episodes.
    WorldDatasetsArgs {
        /// List built-in simulation environments instead of datasets.
        #[serde(default)] pub envs: bool,
        /// World dataset id to inspect (or browse episodes of when `episodes: true`).
        #[serde(default)] pub dataset_id: Option<String>,
        /// With `dataset_id`, browse episodes instead of returning dataset stats.
        #[serde(default)] pub episodes: bool,
        /// Filter episodes by split (`train`, `val`, `test`; requires `episodes: true`).
        #[serde(default)] pub split: Option<Split>,
        /// Pagination offset (default 0).
        #[serde(default)] pub offset: Option<u64>,
        /// Page size (1..=200, default 50).
        #[serde(default)] #[schemars(range(min = 1, max = 200))] pub limit: Option<u32>,
    }
    /// `world_train`: start a world training run (`dataset_id`), or stop an active one (`stop_run_id`).
    WorldTrainArgs {
        /// World dataset id to train on (required unless `stop_run_id` is set).
        #[serde(default)] pub dataset_id: Option<String>,
        /// Stop this active world training run instead of starting a new one.
        #[serde(default)] pub stop_run_id: Option<String>,
        /// Run name (defaults to `<dataset>-<arch>`).
        #[serde(default)] pub name: Option<String>,
        /// World model architecture (`folo-world-n`, `folo-world-s`, `folo-world-m`).
        #[serde(default)] pub arch: Option<WorldArch>,
        /// Training epochs (1..=10000, default 50).
        #[serde(default)] #[schemars(range(min = 1, max = 10_000))] pub epochs: Option<u32>,
        /// Batch size (1..=1024, default 16).
        #[serde(default)] #[schemars(range(min = 1, max = 1024))] pub batch: Option<u32>,
        /// Square frame size in pixels, multiple of 8 in 8..=512 (default 64).
        #[serde(default)] #[schemars(range(min = 8, max = 512))] pub imgsz: Option<u32>,
        /// Frame width in pixels, multiple of 8 in 8..=512 (defaults to `imgsz`).
        #[serde(default)] #[schemars(range(min = 8, max = 512))] pub width: Option<u32>,
        /// Frame height in pixels, multiple of 8 in 8..=512 (defaults to `imgsz`).
        #[serde(default)] #[schemars(range(min = 8, max = 512))] pub height: Option<u32>,
        /// Past context frames per transition (1..=16, default 4).
        #[serde(default)] #[schemars(range(min = 1, max = 16))] pub context_frames: Option<u32>,
        /// Validation rollout horizon (1..=64, default 8).
        #[serde(default)] #[schemars(range(min = 1, max = 64))] pub rollout_horizon: Option<u32>,
        /// Flow-matching ODE denoising steps (1..=128, default 4).
        #[serde(default)] #[schemars(range(min = 1, max = 128))] pub denoise_steps: Option<u32>,
        /// ODE solver (`euler`, `midpoint`, `heun`).
        #[serde(default)] pub solver: Option<WorldOdeSolver>,
        /// Initial learning rate (default 3e-4).
        #[serde(default)] pub lr0: Option<f32>,
        /// Optimizer (`auto`, `adamw`, `musgd`).
        #[serde(default)] pub optimizer: Option<Optimizer>,
        /// Compute device (`auto`, `cpu`, `gpu:<n>`).
        #[serde(default)] pub device: Option<String>,
        /// Mixed-precision f16 training on GPU tensor cores (default false).
        #[serde(default)] pub amp: Option<bool>,
        /// RNG seed (default 0).
        #[serde(default)] pub seed: Option<u64>,
        /// Train an auxiliary scalar reward head (default false).
        #[serde(default)] pub predict_reward: Option<bool>,
        /// Train an auxiliary terminal (`done`) head (default false).
        #[serde(default)] pub predict_done: Option<bool>,
        /// Recurrent spatial bottleneck memory channels (0 disables; 4 or multiple of scale groups in 4..=512).
        #[serde(default)] #[schemars(range(min = 0, max = 512))] pub memory_channels: Option<u32>,
        /// Truncated BPTT rollout steps per training batch (1..=64, default 1).
        #[serde(default)] #[schemars(range(min = 1, max = 64))] pub bptt_steps: Option<u32>,
        /// Self-Forcing context substitution probability in 0..=1.
        #[serde(default)] #[schemars(range(min = 0.0, max = 1.0))] pub self_forcing_prob: Option<f32>,
        /// Oversampling repeat factor for terminal (`done`) transitions (1..=64).
        #[serde(default)] #[schemars(range(min = 1, max = 64))] pub terminal_oversample: Option<u32>,
        /// Cache resized training episodes in RAM under the 80% memory budget (default false).
        #[serde(default)] pub cache_ram: Option<bool>,
        /// Enable horizontal-flip sequence augmentation when inferable from the action space (default false).
        #[serde(default)] pub flip_augment: Option<bool>,
        /// Optional registered spatial VAE (`world-vae`) model id for latent-space training.
        #[serde(default)] pub vae_id: Option<String>,
        /// Train on a cloud connection instead of this machine; omit to train locally on `device`.
        #[serde(default)] pub compute: Option<Compute>,
        /// Wait for the run to reach a terminal state (up to `wait_seconds`, default 50 s).
        #[serde(default)] pub wait: Option<bool>,
        /// Seconds to wait when `wait: true` (1..=50, default 50).
        #[serde(default)] #[schemars(range(min = 1, max = 50))] pub wait_seconds: Option<u32>,
    }
    /// `world_runs`: list world training runs or inspect one (`run_id`) with optional metrics/samples.
    WorldRunsArgs {
        /// World run id to inspect; omit to list runs.
        #[serde(default)] pub run_id: Option<String>,
        /// Filter runs by status when listing.
        #[serde(default)] pub status: Option<RunStatus>,
        /// With `run_id`, include latest step and epoch metrics history.
        #[serde(default)] pub include_metrics: bool,
        /// With `run_id`, include validation rollout filmstrip samples.
        #[serde(default)] pub include_samples: bool,
        /// With `include_samples: true`, select one epoch (default: latest).
        #[serde(default)] pub epoch: Option<u32>,
        /// Pagination offset when listing (default 0).
        #[serde(default)] pub offset: Option<u64>,
        /// Page size when listing (1..=200, default 50).
        #[serde(default)] #[schemars(range(min = 1, max = 200))] pub limit: Option<u32>,
    }
    /// `world_eval`: evaluate a trained world model on a dataset split.
    WorldEvalArgs {
        /// World model id.
        pub model_id: String,
        /// World dataset id (defaults to the model's training dataset).
        #[serde(default)] pub dataset_id: Option<String>,
        /// Split to evaluate (default `val`).
        #[serde(default)] pub split: Option<Split>,
        /// Maximum episodes to evaluate (1..=1000).
        #[serde(default)] #[schemars(range(min = 1, max = 1000))] pub episodes: Option<u32>,
        /// Autoregressive rollout horizon (1..=64).
        #[serde(default)] #[schemars(range(min = 1, max = 64))] pub rollout_horizon: Option<u32>,
        /// Override ODE denoising steps (1..=128).
        #[serde(default)] #[schemars(range(min = 1, max = 128))] pub denoise_steps: Option<u32>,
        /// Override ODE solver (`euler`, `midpoint`, `heun`).
        #[serde(default)] pub solver: Option<WorldOdeSolver>,
        /// RNG seed (default 0).
        #[serde(default)] pub seed: Option<u64>,
    }
    /// `world_models`: list trained world models or inspect one (`model_id`).
    WorldModelsArgs {
        /// World model id to inspect; omit to list models.
        #[serde(default)] pub model_id: Option<String>,
        /// Pagination offset when listing (default 0).
        #[serde(default)] pub offset: Option<u64>,
        /// Page size when listing (1..=200, default 50).
        #[serde(default)] #[schemars(range(min = 1, max = 200))] pub limit: Option<u32>,
    }
    /// `world_session_open`: open a new interactive world session (`model_id` or `run_id`), reset one (`reset_session_id`), or close one (`close_session_id`).
    WorldSessionOpenArgs {
        /// World model id (required when opening from a model; mutually exclusive with `run_id`).
        #[serde(default)] pub model_id: Option<String>,
        /// World training run id to open directly from a live or completed checkpoint (mutually exclusive with `model_id`).
        #[serde(default)] pub run_id: Option<String>,
        /// Checkpoint of `run_id` to load (`best` or `last`; default `best`; only valid with `run_id`).
        #[serde(default)] pub checkpoint: Option<String>,
        /// Initial context seed (`env_seed`, `dataset_frame`, or `frame_base64`). Required when opening; optional when resetting.
        #[serde(default)] pub init: Option<WorldSessionInit>,
        /// Override ODE denoising steps (1..=128; open only).
        #[serde(default)] #[schemars(range(min = 1, max = 128))] pub denoise_steps: Option<u32>,
        /// Override ODE solver (`euler`, `midpoint`, `heun`; open only).
        #[serde(default)] pub solver: Option<WorldOdeSolver>,
        /// RNG seed for sampling noise.
        #[serde(default)] pub seed: Option<u64>,
        /// Attach the current PNG frame as an MCP `image` content block.
        #[serde(default)] pub include_image: Option<bool>,
        /// Reset this existing session instead of opening a new one.
        #[serde(default)] pub reset_session_id: Option<String>,
        /// Close this existing session instead of opening a new one.
        #[serde(default)] pub close_session_id: Option<String>,
    }
    /// `world_step`: advance an interactive world session with an action.
    WorldStepArgs {
        /// Active world session id.
        pub session_id: String,
        /// Action: 0-based discrete index or continuous float array.
        pub action: WorldAction,
        /// Consecutive steps to apply `action` (1..=64, default 1).
        #[serde(default)] #[schemars(range(min = 1, max = 64))] pub steps: Option<u32>,
        /// Override ODE denoising steps (1..=128).
        #[serde(default)] #[schemars(range(min = 1, max = 128))] pub denoise_steps: Option<u32>,
        /// Override ODE solver (`euler`, `midpoint`, `heun`).
        #[serde(default)] pub solver: Option<WorldOdeSolver>,
        /// Attach the predicted PNG frame as an MCP `image` content block.
        #[serde(default)] pub include_image: bool,
    }
    /// `world_rollout`: non-mutating counterfactual MPC lookahead branching multiple action sequences from a session's current state.
    WorldRolloutArgs {
        /// Active world session id.
        pub session_id: String,
        /// 1 to 16 candidate action sequences (each up to 64 steps, at most 256 total steps).
        pub branches: Vec<Vec<WorldAction>>,
        /// Override ODE denoising steps (1..=128).
        #[serde(default)] #[schemars(range(min = 1, max = 128))] pub denoise_steps: Option<u32>,
        /// Override ODE solver (`euler`, `midpoint`, `heun`).
        #[serde(default)] pub solver: Option<WorldOdeSolver>,
        /// Optional shared RNG seed across branches for paired counterfactual comparisons.
        #[serde(default)] pub seed: Option<u64>,
        /// Attach the final predicted PNG frame of each non-empty branch as MCP `image` content blocks.
        #[serde(default)] pub include_images: bool,
    }
}

dto_structs! {
    /// `world_synth` result.
    WorldSynthResult {
        pub id: String,
        pub name: String,
        pub path: String,
        pub format: WorldDatasetFormat,
        #[serde(skip_serializing_if = "Option::is_none")] pub env: Option<String>,
        pub resolution: u32,
        pub fps: f32,
        #[schemars(with = "Map<String, Value>")] pub action_space: WorldActionSpace,
        pub episodes: u64,
        pub frames: u64,
        pub splits: WorldSplits,
        pub has_rewards: bool,
        pub has_dones: bool,
        pub created: String,
        #[serde(skip_serializing_if = "Option::is_none")]
        #[schemars(with = "Option<Map<String, Value>>")] pub stats: Option<WorldDatasetStats>,
    }
    /// `world_datasets` result.
    WorldDatasetsResult {
        #[serde(skip_serializing_if = "Option::is_none")]
        #[schemars(with = "Option<Vec<Map<String, Value>>>")] pub envs: Option<Vec<WorldEnvInfo>>,
        #[serde(skip_serializing_if = "Option::is_none")]
        #[schemars(with = "Option<Vec<Map<String, Value>>>")] pub datasets: Option<Vec<WorldDataset>>,
        #[serde(skip_serializing_if = "Option::is_none")]
        #[schemars(with = "Option<Map<String, Value>>")] pub dataset: Option<WorldDataset>,
        #[serde(skip_serializing_if = "Option::is_none")]
        #[schemars(with = "Option<Vec<Map<String, Value>>>")] pub episodes: Option<Vec<WorldEpisodeSummary>>,
        #[serde(skip_serializing_if = "Option::is_none")] pub total: Option<u64>,
    }
    /// `world_train` result.
    WorldTrainResult {
        pub run_id: String,
        pub name: String,
        pub status: RunStatus,
        pub epoch: u32,
        pub epochs: u32,
        pub step: u64,
        pub steps_per_epoch: u64,
        #[serde(skip_serializing_if = "Option::is_none")] pub model_id: Option<String>,
        #[serde(skip_serializing_if = "Option::is_none")]
        #[schemars(with = "Option<Map<String, Value>>")] pub best: Option<WorldBestEpoch>,
        #[serde(skip_serializing_if = "Option::is_none")] pub error: Option<String>,
        pub details_uri: String,
    }
    /// `world_runs` result.
    WorldRunsResult {
        #[serde(skip_serializing_if = "Option::is_none")]
        #[schemars(with = "Option<Vec<Map<String, Value>>>")] pub runs: Option<Vec<WorldRun>>,
        #[serde(skip_serializing_if = "Option::is_none")] pub total: Option<u64>,
        #[serde(skip_serializing_if = "Option::is_none")]
        #[schemars(with = "Option<Map<String, Value>>")] pub run: Option<WorldRun>,
        #[serde(skip_serializing_if = "Option::is_none")]
        #[schemars(with = "Option<Map<String, Value>>")] pub last_step: Option<WorldStep>,
        #[serde(skip_serializing_if = "Option::is_none")]
        #[schemars(with = "Option<Vec<Map<String, Value>>>")] pub epochs: Option<Vec<WorldEpoch>>,
        #[serde(skip_serializing_if = "Option::is_none")]
        #[schemars(with = "Option<Map<String, Value>>")] pub samples: Option<WorldRunSamples>,
        #[serde(skip_serializing_if = "Option::is_none")] pub details_uri: Option<String>,
    }
    /// `world_eval` result.
    WorldEvalToolResult {
        pub model_id: String,
        pub psnr_1step: Option<f32>,
        pub ssim_1step: f32,
        pub copy_last_delta_psnr: Option<f32>,
        pub acs_acc: f32,
        pub acs_div: f32,
        #[schemars(with = "Vec<Map<String, Value>>")] pub rollout: Vec<WorldHorizonMetric>,
        pub step_ms: f64,
        pub fps: f64,
        pub reward_mae: Option<f32>,
        pub done_f1: Option<f32>,
    }
    /// `world_models` result.
    WorldModelsResult {
        #[serde(skip_serializing_if = "Option::is_none")]
        #[schemars(with = "Option<Vec<Map<String, Value>>>")] pub models: Option<Vec<WorldModel>>,
        #[serde(skip_serializing_if = "Option::is_none")] pub total: Option<u64>,
        #[serde(skip_serializing_if = "Option::is_none")]
        #[schemars(with = "Option<Map<String, Value>>")] pub model: Option<WorldModel>,
    }
    /// `world_session_open` result.
    WorldSessionOpenResult {
        pub session_id: String,
        #[serde(skip_serializing_if = "Option::is_none")] pub closed: Option<bool>,
        #[serde(skip_serializing_if = "Option::is_none")]
        #[schemars(with = "Option<Map<String, Value>>")] pub session: Option<WorldSession>,
        #[serde(skip_serializing_if = "Option::is_none")] pub frame_uri: Option<String>,
    }
    /// `world_step` result.
    WorldStepToolResult {
        pub session_id: String,
        pub step: u64,
        #[schemars(with = "Map<String, Value>")] pub frame: WorldStepFrame,
        #[serde(skip_serializing_if = "Option::is_none")] pub frame_uri: Option<String>,
        pub reward: Option<f32>,
        pub done: Option<bool>,
        pub latency_ms: f64,
    }
    /// One counterfactual branch summary in `world_rollout`.
    WorldRolloutBranchSummary {
        pub index: u32,
        pub steps: usize,
        pub total_reward: Option<f32>,
        pub terminal_step: Option<u64>,
        #[serde(skip_serializing_if = "Option::is_none")] pub rewards: Option<Vec<f32>>,
        #[serde(skip_serializing_if = "Option::is_none")] pub dones: Option<Vec<bool>>,
        #[serde(skip_serializing_if = "Vec::is_empty")] pub frame_uris: Vec<String>,
        #[serde(skip_serializing_if = "Option::is_none")] pub final_frame_uri: Option<String>,
    }
    /// `world_rollout` result: per-branch predictions plus `best_branch` index by cumulative reward.
    WorldRolloutToolResult {
        pub session_id: String,
        pub start_step: u64,
        pub best_branch: Option<u32>,
        pub branches: Vec<WorldRolloutBranchSummary>,
        pub latency_ms: f64,
    }
}

impl From<WorldDataset> for WorldSynthResult {
    fn from(d: WorldDataset) -> Self {
        Self {
            id: d.id,
            name: d.name,
            path: d.path,
            format: d.format,
            env: d.env,
            resolution: d.resolution,
            fps: d.fps,
            action_space: d.action_space,
            episodes: d.episodes,
            frames: d.frames,
            splits: d.splits,
            has_rewards: d.has_rewards,
            has_dones: d.has_dones,
            created: d.created,
            stats: d.stats,
        }
    }
}

impl WorldEvalToolResult {
    pub fn from_report(model_id: String, r: WorldEvalReport) -> Self {
        Self {
            model_id,
            psnr_1step: r.psnr_1step,
            ssim_1step: r.ssim_1step,
            copy_last_delta_psnr: r.copy_last_delta_psnr,
            acs_acc: r.acs_acc,
            acs_div: r.acs_div,
            rollout: r.rollout,
            step_ms: r.step_ms,
            fps: r.fps,
            reward_mae: r.reward_mae,
            done_f1: r.done_f1,
        }
    }
}
