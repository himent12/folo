// Types for FOLO World Models HTTP API under `/api/world/*` (mirrors `folo_api::world` and `docs/API.md`).
import type { Compute, LogLine, Optimizer, RunCloud, RunStatus, Split, Time } from './types';

/** `/api/system` feature flag indicating `/api/world/*` endpoints are enabled. */
export const FEATURE_WORLD_MODELS = 'world_models';
/** `/api/system` feature flag indicating Studio bundles the in-browser `FoloWorld` runtime. */
export const FEATURE_WORLD_WASM = 'world_wasm';

export type WorldArch = 'folo-world-n' | 'folo-world-s' | 'folo-world-m';
export type WorldOdeSolver = 'euler' | 'midpoint' | 'heun';
export type WorldDatasetFormat = 'auto' | 'packed' | 'frames';
export type WorldExportFormat = 'folo-f16' | 'folo-f32' | 'onnx';
export type WorldStepFormat = 'url' | 'base64' | 'none';

export type WorldActionSpace =
  | { kind: 'discrete'; names: string[] }
  | { kind: 'continuous'; dim: number; names?: string[]; low: number[]; high: number[] }
  | { kind: 'unknown' };

/** Untagged on the wire: non-negative discrete action index or finite float vector. */
export type WorldAction = number | number[];

// ---------- Environments ----------

export interface WorldEnvInfo {
  id: string;
  name: string;
  description: string;
  default_resolution: number;
  fps: number;
  action_space: WorldActionSpace;
  default_steps: number;
}

export interface WorldEnvList {
  envs: WorldEnvInfo[];
}

// ---------- Datasets ----------

export type WorldSplits = Record<Split, number>;

export interface WorldDatasetStats {
  episodes: number;
  frames: number;
  min_episode_len: number;
  max_episode_len: number;
  mean_episode_len: number;
  action_counts: number[];
  bytes: number;
}

export interface WorldDataset {
  id: string;
  name: string;
  path: string;
  format: WorldDatasetFormat;
  env?: string | null;
  resolution: number;
  fps: number;
  action_space: WorldActionSpace;
  episodes: number;
  frames: number;
  splits: WorldSplits;
  has_rewards: boolean;
  has_dones: boolean;
  created: Time;
  stats?: WorldDatasetStats | null;
}

export interface WorldDatasetList {
  datasets: WorldDataset[];
}

export interface RegisterWorldDataset {
  name?: string | null;
  path: string;
  format?: WorldDatasetFormat;
}

export interface SyntheticWorldDataset {
  name: string;
  env: string;
  episodes?: number;
  steps?: number;
  resolution?: number;
  val_fraction?: number;
  seed?: number;
}

export interface WorldEpisodesQuery {
  split?: Split;
  offset?: number;
  limit?: number;
}

export interface WorldEpisodeSummary {
  id: string;
  split: Split;
  frames: number;
  total_reward: number | null;
  terminated: boolean;
  thumb_url?: string | null;
}

export interface WorldEpisodePage {
  total: number;
  episodes: WorldEpisodeSummary[];
}

export interface WorldEpisodeDetail {
  id: string;
  dataset_id: string;
  split: Split;
  frames: number;
  resolution: number;
  actions: WorldAction[];
  rewards?: number[] | null;
  dones?: boolean[] | null;
  frame_urls: string[];
}

// ---------- Training runs & events ----------

export interface WorldTrainConfig {
  name: string;
  dataset_id: string;
  arch: WorldArch;
  epochs: number;
  batch: number;
  imgsz: number;
  context_frames: number;
  rollout_horizon: number;
  denoise_steps: number;
  solver: WorldOdeSolver;
  lr0: number;
  optimizer: Optimizer;
  device: string;
  amp: boolean;
  seed: number;
  predict_reward: boolean;
  predict_done: boolean;
  width?: number;
  height?: number;
  memory_channels?: number;
  bptt_steps?: number;
  self_forcing_prob?: number | null;
  terminal_oversample?: number | null;
  cache_ram?: boolean;
  flip_augment?: boolean;
  vae_id?: string | null;
  compute?: Compute | null;
}

export type CreateWorldRun = Partial<Omit<WorldTrainConfig, 'dataset_id'>> & { dataset_id: string };

export interface WorldBestEpoch {
  epoch: number;
  val_psnr_1step: number | null;
  val_ssim_1step: number;
  acs_acc: number;
}

export interface WorldRun {
  id: string;
  name: string;
  status: RunStatus;
  config: WorldTrainConfig;
  created: Time;
  started: Time | null;
  finished: Time | null;
  epoch: number;
  epochs: number;
  step: number;
  steps_per_epoch: number;
  eta_s: number | null;
  best: WorldBestEpoch | null;
  device: string;
  model_id: string | null;
  error: string | null;
  error_code?: string | null;
  queue_position?: number | null;
  dataset_name?: string | null;
  cloud?: RunCloud | null;
  has_checkpoint?: boolean;
  has_best?: boolean;
}

export interface WorldRunList {
  runs: WorldRun[];
}

export interface WorldLoss {
  flow: number;
  reward: number;
  done: number;
  total: number;
}

export interface WorldStep {
  epoch: number;
  step: number;
  lr: number;
  loss: WorldLoss;
  samples_per_s: number;
  eta_s: number;
  steps_per_epoch: number;
  epochs: number;
}

export interface WorldHorizonMetric {
  horizon: number;
  psnr: number | null;
  ssim: number;
  mse: number;
  delta_l1: number;
}

export interface WorldEpoch {
  epoch: number;
  train_loss: WorldLoss;
  val_psnr_1step: number | null;
  val_ssim_1step: number;
  copy_last_delta_psnr: number | null;
  acs_acc: number;
  acs_div: number;
  rollout: WorldHorizonMetric[];
  duration_s: number;
}

export interface WorldSample {
  epoch: number;
  sample_id: string;
  episode_id: string;
  start_frame: number;
  horizon: number;
  psnr_per_step: (number | null)[];
  filmstrip_url: string;
}

export interface WorldRunMetrics {
  steps: WorldStep[];
  epochs: WorldEpoch[];
}

export interface WorldRunSamples {
  epoch: number;
  samples: WorldSample[];
}

export interface WorldStatusEvent {
  status: RunStatus;
  error: string | null;
  steps_per_epoch?: number;
  epochs?: number;
  error_code?: string;
}

export interface WorldEventMap {
  status: WorldStatusEvent;
  step: WorldStep;
  epoch: WorldEpoch;
  sample: WorldSample;
  log: LogLine;
  cloud: RunCloud;
}

export type WorldEvent =
  | { event: 'status'; data: WorldStatusEvent }
  | { event: 'step'; data: WorldStep }
  | { event: 'epoch'; data: WorldEpoch }
  | { event: 'sample'; data: WorldSample }
  | { event: 'log'; data: LogLine }
  | { event: 'cloud'; data: RunCloud };

// ---------- Models ----------

export interface WorldEvalRequest {
  dataset_id?: string | null;
  split?: Split | null;
  episodes?: number | null;
  rollout_horizon?: number | null;
  denoise_steps?: number | null;
  solver?: WorldOdeSolver | null;
  seed?: number;
}

export interface WorldEvalReport {
  psnr_1step: number | null;
  ssim_1step: number;
  copy_last_delta_psnr: number | null;
  acs_acc: number;
  acs_div: number;
  rollout: WorldHorizonMetric[];
  step_ms: number;
  fps: number;
  reward_mae: number | null;
  done_f1: number | null;
}

export interface WorldModel {
  id: string;
  name: string;
  arch: WorldArch;
  imgsz: number;
  context_frames: number;
  denoise_steps: number;
  solver: WorldOdeSolver;
  action_space: WorldActionSpace;
  predict_reward: boolean;
  predict_done: boolean;
  params: number;
  bytes: number;
  created: Time;
  run_id: string | null;
  dataset_id?: string | null;
  eval?: WorldEvalReport | null;
  precision?: 'f32' | 'f16' | null;
  path?: string | null;
  width?: number | null;
  height?: number | null;
  memory_channels?: number;
  latent_space?: boolean;
}

export interface WorldModelList {
  models: WorldModel[];
}

export interface WorldExportSpec {
  format?: WorldExportFormat;
  dynamic?: boolean;
}

export interface WorldExportResult {
  path: string;
  bytes: number;
  format: WorldExportFormat;
}

// ---------- Interactive sessions ----------

export type WorldSessionInit =
  | { kind: 'env_seed'; env: string; seed?: number }
  | { kind: 'dataset_frame'; dataset_id: string; episode_id: string; frame?: number }
  | { kind: 'frame_base64'; png_base64: string };

export type WorldCheckpointKind = 'best' | 'last';

export interface CreateWorldSession {
  model_id?: string;
  run_id?: string | null;
  checkpoint?: WorldCheckpointKind | null;
  init: WorldSessionInit;
  denoise_steps?: number | null;
  solver?: WorldOdeSolver | null;
  seed?: number;
  format?: WorldStepFormat;
}

export interface WorldStepFrame {
  index: number;
  width: number;
  height: number;
  url?: string | null;
  png_base64?: string | null;
}

export interface WorldSession {
  id: string;
  model_id: string;
  arch: WorldArch;
  resolution: number;
  action_space: WorldActionSpace;
  denoise_steps: number;
  solver: WorldOdeSolver;
  step: number;
  created: Time;
  frame: WorldStepFrame;
  width?: number | null;
  height?: number | null;
  memory_channels?: number;
  latent_space?: boolean;
}

export interface WorldStepRequest {
  action: WorldAction;
  steps?: number;
  denoise_steps?: number | null;
  solver?: WorldOdeSolver | null;
  format?: WorldStepFormat;
}

export interface WorldStepResponse {
  session_id: string;
  step: number;
  frame: WorldStepFrame;
  reward: number | null;
  done: boolean | null;
  latency_ms: number;
}

export interface WorldResetRequest {
  init?: WorldSessionInit | null;
  seed?: number | null;
  format?: WorldStepFormat;
}

export interface WorldRolloutRequest {
  branches: WorldAction[][];
  denoise_steps?: number | null;
  solver?: WorldOdeSolver | null;
  seed?: number | null;
  format?: WorldStepFormat;
}

export interface WorldRolloutBranch {
  index: number;
  frames: WorldStepFrame[];
  rewards?: number[] | null;
  dones?: boolean[] | null;
}

export interface WorldRolloutResponse {
  session_id: string;
  start_step: number;
  branches: WorldRolloutBranch[];
  latency_ms: number;
}
