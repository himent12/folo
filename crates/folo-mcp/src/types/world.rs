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

mcp_args! {
    /// `world_synth`: generate a synthetic episode dataset (`env` + `name`) or register an existing folder (`path`).
    WorldSynthArgs {
        #[serde(default)] env: Option<String> => "Built-in environment id (`arena`, `breakout`, `drive`). Mutually exclusive with `path`.",
        #[serde(default)] path: Option<String> => "Existing world dataset folder on disk (absolute or relative to `--data-dir`). Mutually exclusive with `env`.",
        #[serde(default)] name: Option<String> => "Display name (required with `env`; optional with `path`).",
        #[serde(default)] format: Option<WorldDatasetFormat> => "On-disk format for `path` (`auto`, `packed`, `frames`).",
        #[serde(default)] #[schemars(range(min = 1, max = 10_000))] episodes: Option<u32> => "Episodes to generate (1..=10000, default 100; `env` only).",
        #[serde(default)] #[schemars(range(min = 2, max = 4096))] steps: Option<u32> => "Steps per episode (2..=4096, default 64; `env` only).",
        #[serde(default)] #[schemars(range(min = 32, max = 512))] resolution: Option<u32> => "Square frame size in pixels, multiple of 8 in 32..=512 (default 64; `env` only).",
        #[serde(default)] #[schemars(range(min = 0.0, max = 1.0))] val_fraction: Option<f32> => "Validation split fraction in 0..=1 (default 0.2; `env` only).",
        #[serde(default)] seed: Option<u64> => "RNG seed (`env` only).",
    }
    /// `world_datasets`: list built-in envs, list world datasets, inspect one dataset, or browse its episodes.
    WorldDatasetsArgs {
        #[serde(default)] envs: bool => "List built-in simulation environments instead of datasets.",
        #[serde(default)] dataset_id: Option<String> => "World dataset id to inspect (or browse episodes of when `episodes: true`).",
        #[serde(default)] episodes: bool => "With `dataset_id`, browse episodes instead of returning dataset stats.",
        #[serde(default)] split: Option<Split> => "Filter episodes by split (`train`, `val`, `test`; requires `episodes: true`).",
        #[serde(default)] offset: Option<u64> => "Pagination offset (default 0).",
        #[serde(default)] #[schemars(range(min = 1, max = 200))] limit: Option<u32> => "Page size (1..=200, default 50).",
    }
    /// `world_train`: start a world training run (`dataset_id`), or stop an active one (`stop_run_id`).
    WorldTrainArgs {
        #[serde(default)] dataset_id: Option<String> => "World dataset id (required unless `stop_run_id` is set).",
        #[serde(default)] stop_run_id: Option<String> => "Active run id to stop instead of starting a new run.",
        #[serde(default)] name: Option<String> => "Run name (default `<dataset>-<arch>`).",
        #[serde(default)] arch: Option<WorldArch> => "World arch (`folo-world-n`, `folo-world-s`, `folo-world-m`).",
        #[serde(default)] #[schemars(range(min = 1, max = 10_000))] epochs: Option<u32> => "Epochs (1..=10000, default 50).",
        #[serde(default)] #[schemars(range(min = 1, max = 1024))] batch: Option<u32> => "Batch size (1..=1024, default 16).",
        #[serde(default)] #[schemars(range(min = 8, max = 512))] imgsz: Option<u32> => "Square frame size, multiple of 8 in 8..=512 (default 64).",
        #[serde(default)] #[schemars(range(min = 8, max = 512))] width: Option<u32> => "Frame width, multiple of 8 in 8..=512 (default `imgsz`).",
        #[serde(default)] #[schemars(range(min = 8, max = 512))] height: Option<u32> => "Frame height, multiple of 8 in 8..=512 (default `imgsz`).",
        #[serde(default)] #[schemars(range(min = 1, max = 16))] context_frames: Option<u32> => "Context frames (1..=16, default 4).",
        #[serde(default)] #[schemars(range(min = 1, max = 64))] rollout_horizon: Option<u32> => "Val rollout horizon (1..=64, default 8).",
        #[serde(default)] #[schemars(range(min = 1, max = 128))] denoise_steps: Option<u32> => "ODE denoising steps (1..=128, default 4).",
        #[serde(default)] solver: Option<WorldOdeSolver> => "ODE solver.",
        #[serde(default)] lr0: Option<f32> => "Initial learning rate (default 3e-4).",
        #[serde(default)] optimizer: Option<Optimizer> => "Optimizer (`auto`, `adamw`, `musgd`).",
        #[serde(default)] device: Option<String> => "Device (`auto`, `cpu`, `gpu:<n>`).",
        #[serde(default)] amp: Option<bool> => "GPU f16 AMP training (default false).",
        #[serde(default)] seed: Option<u64> => "RNG seed (default 0).",
        #[serde(default)] predict_reward: Option<bool> => "Train reward head (default false).",
        #[serde(default)] predict_done: Option<bool> => "Train done head (default false).",
        #[serde(default)] #[schemars(range(min = 0, max = 512))] memory_channels: Option<u32> => "Recurrent memory channels (0 off; 4 or multiple of groups in 4..=512).",
        #[serde(default)] #[schemars(range(min = 1, max = 64))] bptt_steps: Option<u32> => "Truncated BPTT steps (1..=64, default 1).",
        #[serde(default)] #[schemars(range(min = 0.0, max = 1.0))] self_forcing_prob: Option<f32> => "Self-Forcing prob in 0..=1.",
        #[serde(default)] #[schemars(range(min = 1, max = 64))] terminal_oversample: Option<u32> => "Terminal transition oversample factor (1..=64).",
        #[serde(default)] cache_ram: Option<bool> => "Cache episodes in RAM (default false).",
        #[serde(default)] flip_augment: Option<bool> => "Horizontal-flip augmentation when inferable (default false).",
        #[serde(default)] vae_id: Option<String> => "Registered `world-vae` id for latent training.",
        #[serde(default)] compute: Option<Compute> => "Cloud compute target; omit to train locally.",
        #[serde(default)] wait: Option<bool> => "Wait until terminal state (up to `wait_seconds`, default 50 s).",
        #[serde(default)] #[schemars(range(min = 1, max = 50))] wait_seconds: Option<u32> => "Seconds to wait when `wait: true` (1..=50, default 50).",
    }
    /// `world_runs`: list world training runs or inspect one (`run_id`) with optional metrics/samples.
    WorldRunsArgs {
        #[serde(default)] run_id: Option<String> => "World run id to inspect; omit to list runs.",
        #[serde(default)] status: Option<RunStatus> => "Filter runs by status when listing.",
        #[serde(default)] include_metrics: bool => "With `run_id`, include latest step and epoch metrics history.",
        #[serde(default)] include_samples: bool => "With `run_id`, include validation rollout filmstrip samples.",
        #[serde(default)] epoch: Option<u32> => "With `include_samples: true`, select one epoch (default: latest).",
        #[serde(default)] offset: Option<u64> => "Pagination offset when listing (default 0).",
        #[serde(default)] #[schemars(range(min = 1, max = 200))] limit: Option<u32> => "Page size when listing (1..=200, default 50).",
    }
    /// `world_eval`: evaluate a trained world model on a dataset split.
    WorldEvalArgs {
        model_id: String => "World model id.",
        #[serde(default)] dataset_id: Option<String> => "World dataset id (defaults to the model's training dataset).",
        #[serde(default)] split: Option<Split> => "Split to evaluate (default `val`).",
        #[serde(default)] #[schemars(range(min = 1, max = 1000))] episodes: Option<u32> => "Maximum episodes to evaluate (1..=1000).",
        #[serde(default)] #[schemars(range(min = 1, max = 64))] rollout_horizon: Option<u32> => "Autoregressive rollout horizon (1..=64).",
        #[serde(default)] #[schemars(range(min = 1, max = 128))] denoise_steps: Option<u32> => "Override ODE denoising steps (1..=128).",
        #[serde(default)] solver: Option<WorldOdeSolver> => "Override ODE solver.",
        #[serde(default)] seed: Option<u64> => "RNG seed (default 0).",
    }
    /// `world_models`: list trained world models or inspect one (`model_id`).
    WorldModelsArgs {
        #[serde(default)] model_id: Option<String> => "World model id to inspect; omit to list models.",
        #[serde(default)] offset: Option<u64> => "Pagination offset when listing (default 0).",
        #[serde(default)] #[schemars(range(min = 1, max = 200))] limit: Option<u32> => "Page size when listing (1..=200, default 50).",
    }
    /// `world_session_open`: open (`model_id` or `run_id`), reset (`reset_session_id`), or close (`close_session_id`) a world session.
    WorldSessionOpenArgs {
        #[serde(default)] model_id: Option<String> => "World model id (exclusive with `run_id`).",
        #[serde(default)] run_id: Option<String> => "World run id to open from a live/completed checkpoint (exclusive with `model_id`).",
        #[serde(default)] checkpoint: Option<String> => "Run checkpoint (`best` or `last`, default `best`; `run_id` only).",
        #[serde(default)] init: Option<WorldSessionInit> => "Initial context seed (`env_seed`, `dataset_frame`, `frame_base64`).",
        #[serde(default)] #[schemars(range(min = 1, max = 128))] denoise_steps: Option<u32> => "Override ODE steps (1..=128; open only).",
        #[serde(default)] solver: Option<WorldOdeSolver> => "Override ODE solver (open only).",
        #[serde(default)] seed: Option<u64> => "Sampling RNG seed.",
        #[serde(default)] include_image: Option<bool> => "Attach PNG frame as MCP image block.",
        #[serde(default)] reset_session_id: Option<String> => "Existing session id to reset.",
        #[serde(default)] close_session_id: Option<String> => "Existing session id to close.",
    }
    /// `world_step`: advance an interactive world session with an action.
    WorldStepArgs {
        session_id: String => "Active session id.",
        action: WorldAction => "Action: discrete index or continuous float array.",
        #[serde(default)] #[schemars(range(min = 1, max = 64))] steps: Option<u32> => "Consecutive steps (1..=64, default 1).",
        #[serde(default)] #[schemars(range(min = 1, max = 128))] denoise_steps: Option<u32> => "Override ODE steps (1..=128).",
        #[serde(default)] solver: Option<WorldOdeSolver> => "Override ODE solver.",
        #[serde(default)] include_image: bool => "Attach PNG frame as MCP image block.",
    }
    /// `world_rollout`: counterfactual MPC lookahead branching multiple action sequences from a session.
    WorldRolloutArgs {
        session_id: String => "Active session id.",
        branches: Vec<Vec<WorldAction>> => "1..16 candidate action sequences (<=64 steps each, <=256 total).",
        #[serde(default)] #[schemars(range(min = 1, max = 128))] denoise_steps: Option<u32> => "Override ODE steps (1..=128).",
        #[serde(default)] solver: Option<WorldOdeSolver> => "Override ODE solver.",
        #[serde(default)] seed: Option<u64> => "Shared RNG seed across branches.",
        #[serde(default)] include_images: bool => "Attach final PNG frame per branch as MCP image blocks.",
    }
}

dto_structs! {
    /// `world_synth` result.
    WorldSynthResult {
        id: String, name: String, path: String, format: WorldDatasetFormat, @opt env: Option<String>,
        resolution: u32, fps: f32, @map action_space: WorldActionSpace, episodes: u64, frames: u64,
        splits: WorldSplits, has_rewards: bool, has_dones: bool, created: String, @opt_map stats: Option<WorldDatasetStats>,
    }
    /// `world_datasets` result.
    #[derive(Default)]
    WorldDatasetsResult {
        @opt_map_vec envs: Option<Vec<WorldEnvInfo>>, @opt_map_vec datasets: Option<Vec<WorldDataset>>,
        @opt_map dataset: Option<WorldDataset>, @opt_map_vec episodes: Option<Vec<WorldEpisodeSummary>>, @opt total: Option<u64>,
    }
    /// `world_train` result.
    WorldTrainResult {
        run_id: String, name: String, status: RunStatus, epoch: u32, epochs: u32, step: u64, steps_per_epoch: u64,
        @opt model_id: Option<String>, @opt_map best: Option<WorldBestEpoch>, @opt error: Option<String>, details_uri: String,
    }
    /// `world_runs` result.
    #[derive(Default)]
    WorldRunsResult {
        @opt_map_vec runs: Option<Vec<WorldRun>>, @opt total: Option<u64>, @opt_map run: Option<WorldRun>,
        @opt_map last_step: Option<WorldStep>, @opt_map_vec epochs: Option<Vec<WorldEpoch>>,
        @opt_map samples: Option<WorldRunSamples>, @opt details_uri: Option<String>,
    }
    /// `world_eval` result.
    WorldEvalToolResult {
        model_id: String, psnr_1step: Option<f32>, ssim_1step: f32, copy_last_delta_psnr: Option<f32>,
        acs_acc: f32, acs_div: f32, @map_vec rollout: Vec<WorldHorizonMetric>, step_ms: f64, fps: f64,
        reward_mae: Option<f32>, done_f1: Option<f32>,
    }
    /// `world_models` result.
    #[derive(Default)]
    WorldModelsResult {
        @opt_map_vec models: Option<Vec<WorldModel>>, @opt total: Option<u64>, @opt_map model: Option<WorldModel>,
    }
    /// `world_session_open` result.
    #[derive(Default)]
    WorldSessionOpenResult {
        session_id: String, @opt closed: Option<bool>, @opt_map session: Option<WorldSession>, @opt frame_uri: Option<String>,
    }
    /// `world_step` result.
    WorldStepToolResult {
        session_id: String, step: u64, @map frame: WorldStepFrame, @opt frame_uri: Option<String>,
        reward: Option<f32>, done: Option<bool>, latency_ms: f64,
    }
    /// One counterfactual branch summary in `world_rollout`.
    WorldRolloutBranchSummary {
        index: u32, steps: usize, total_reward: Option<f32>, terminal_step: Option<u64>,
        @opt rewards: Option<Vec<f32>>, @opt dones: Option<Vec<bool>>, @vec frame_uris: Vec<String>,
        @opt final_frame_uri: Option<String>,
    }
    /// `world_rollout` result: per-branch predictions plus `best_branch` index by cumulative reward.
    WorldRolloutToolResult {
        session_id: String, start_step: u64, best_branch: Option<u32>,
        branches: Vec<WorldRolloutBranchSummary>, latency_ms: f64,
    }
}

impl From<WorldDataset> for WorldSynthResult {
    fn from(d: WorldDataset) -> Self {
        map_fields!(d => Self {
            id, name, path, format, env, resolution, fps, action_space,
            episodes, frames, splits, has_rewards, has_dones, created, stats,
        })
    }
}

impl WorldEvalToolResult {
    pub fn from_report(model_id: String, r: WorldEvalReport) -> Self {
        map_fields!(r => Self {
            psnr_1step, ssim_1step, copy_last_delta_psnr, acs_acc, acs_div,
            rollout, step_ms, fps, reward_mae, done_f1;
            model_id: model_id,
        })
    }
}
