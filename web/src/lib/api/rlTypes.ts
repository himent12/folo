// Types for FOLO Reinforcement Learning & Agent-Generated RL Environments under `/api/rl/*` (mirrors `folo_api::rl`).
import type { LabelAgentId, LabelEffort, LabelUsage, RunStatus, Time } from './types';
import type { WorldActionSpace } from './worldTypes';

/** `/api/system` feature flag indicating `/api/rl/*` endpoints are enabled. */
export const RL_FEATURE = 'rl';

export type OmniAxis = 'x' | 'y';

export type OmniPlanObjective =
  | { kind: 'neural_reward'; weight?: number }
  | { kind: 'approach'; actor_class: string; target_class: string; weight?: number }
  | { kind: 'avoid'; actor_class: string; hazard_class: string; min_dist_norm: number; penalty: number }
  | { kind: 'align_axis'; actor_class: string; target_class: string; axis: OmniAxis; weight?: number }
  | { kind: 'keep_visible'; class_name: string; bonus: number };

export type RlBaseModelKind = 'detect' | 'world' | 'omni' | 'omni-rl';
export type RlEnvSource = 'builtin' | 'agent' | 'custom';
export type RlEnvDifficulty = 'easy' | 'medium' | 'hard' | 'adversarial';
export type RlRunStatus = 'queued' | 'running' | 'done' | 'failed' | 'stopped';
export type RlRunPhase =
  | 'queued'
  | 'preparing_base'
  | 'adapting_dynamics'
  | 'collecting_episodes'
  | 'training_rl'
  | 'evaluating'
  | 'done'
  | 'failed'
  | 'stopped';
export type RlPreset = 'fast' | 'balanced' | 'sota';

export interface RlBaseModel {
  id: string;
  source_id: string;
  kind: RlBaseModelKind;
  name: string;
  arch: string;
  classes: string[];
  resolution: [number, number];
  action_space?: WorldActionSpace | null;
  predict_reward_done: boolean;
  size_bytes: number;
  created: Time;
  path?: string | null;
  ready_for_direct_rl: boolean;
}

export interface RlBaseModelList {
  models: RlBaseModel[];
}

export interface RegisterRlBaseModel {
  name?: string | null;
  path: string;
  vae_path?: string | null;
}

export interface RlEnvGenerator {
  agent: LabelAgentId;
  model?: string | null;
  effort?: LabelEffort | null;
}

export interface RlEnv {
  id: string;
  name: string;
  description: string;
  source: RlEnvSource;
  difficulty: RlEnvDifficulty;
  base_model_id?: string | null;
  base_model_kind?: RlBaseModelKind | null;
  rationale?: string | null;
  goal?: string | null;
  generated_by?: RlEnvGenerator | null;
  resolution: [number, number];
  fps: number;
  max_steps: number;
  action_space: WorldActionSpace;
  classes: string[];
  objectives: OmniPlanObjective[];
  spec?: Record<string, unknown> | null;
  preview_url: string;
  created: Time;
}

export interface RlEnvList {
  envs: RlEnv[];
}

export interface RlEnvsQuery {
  source?: RlEnvSource;
  base_model_id?: string;
  difficulty?: RlEnvDifficulty;
}

export interface GenerateRlEnvsRequest {
  agent: LabelAgentId;
  model?: string | null;
  effort?: LabelEffort | null;
  fast?: boolean | null;
  base_model_id: string;
  goal: string;
  count?: number;
  difficulty_spread?: string | null;
  resolution?: [number, number] | null;
  action_space?: WorldActionSpace | null;
}

export interface GenerateRlEnvsResponse {
  envs: RlEnv[];
  rationale?: string | null;
  usage: LabelUsage;
}

export interface CreateRlEnvRequest {
  name?: string | null;
  difficulty?: RlEnvDifficulty;
  base_model_id?: string | null;
  rationale?: string | null;
  objectives?: OmniPlanObjective[];
  spec: Record<string, unknown>;
}

export interface RlRunConfig {
  name?: string | null;
  base_model_id: string;
  env_ids: string[];
  preset?: RlPreset;
  iterations?: number;
  episodes_per_env?: number;
  dyna_rounds?: number;
  horizon?: number;
  batch_size?: number;
  adapt_epochs?: number;
  device?: string;
  amp?: boolean;
  ranked?: boolean;
  seed?: number;
  objectives?: OmniPlanObjective[];
}

export interface RlTransferSummary {
  source_task: string;
  loaded_tensors: number;
  total_tensors: number;
  note?: string | null;
}

export interface RlEnvScore {
  env_id: string;
  env_name: string;
  mean_return: number;
  episodes: number;
}

export interface RlRunIteration {
  iteration: number;
  total_iterations: number;
  actor_loss: number;
  critic_loss: number;
  entropy: number;
  mean_return: number;
  elapsed_s: number;
}

export interface RlPhaseEvent {
  phase: RlRunPhase;
  detail?: string | null;
  transfer?: RlTransferSummary | null;
}

export interface RlEnvEvalEvent {
  iteration: number;
  scores: RlEnvScore[];
}

export interface RlRunDone {
  mean_return: number | null;
  best_return: number | null;
  policy_id?: string | null;
}

export interface RlRunFailed {
  error: string;
}

export interface RlRun {
  id: string;
  name: string;
  status: RlRunStatus;
  phase: RlRunPhase;
  phase_detail?: string | null;
  base_model_id: string;
  base_model_kind: RlBaseModelKind;
  base_model_name: string;
  env_ids: string[];
  env_names: string[];
  config: RlRunConfig;
  transfer?: RlTransferSummary | null;
  iteration: number;
  total_iterations: number;
  mean_return?: number | null;
  best_return?: number | null;
  env_scores: RlEnvScore[];
  policy_id?: string | null;
  error?: string | null;
  created: Time;
  started?: Time | null;
  finished?: Time | null;
}

export interface RlRunList {
  runs: RlRun[];
}

export interface RlRunMetrics {
  run_id: string;
  iterations: RlRunIteration[];
  env_scores: RlEnvScore[];
}

export interface RlPolicy {
  id: string;
  name: string;
  run_id?: string | null;
  base_model_id: string;
  base_model_kind: RlBaseModelKind;
  base_model_name: string;
  env_ids: string[];
  action_space: WorldActionSpace;
  mean_return?: number | null;
  size_bytes: number;
  created: Time;
}

export interface RlPolicyList {
  policies: RlPolicy[];
}

export interface RlEventMap {
  status: { status: RunStatus | RlRunStatus; error: string | null };
  phase: RlPhaseEvent;
  iteration: RlRunIteration;
  env_eval: RlEnvEvalEvent;
  done: RlRunDone;
  failed: RlRunFailed;
  stopped: Record<string, never>;
}
