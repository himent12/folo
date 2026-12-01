// Training runs: config, metrics, samples, logs, queue, and SSE events (docs/API.md, Training runs).
import type { CloudPreemptionStatus, Compute, RunCloud } from './cloud';
import type { Box, ScoredBox } from './datasets';
import type { Arch, ModelMetrics } from './models';
import type { Time } from './time';

/** Training run lifecycle status. */
export type RunStatus = 'queued' | 'running' | 'stopping' | 'stopped' | 'completed' | 'failed';
/** Compute device selector. */
export type Device = 'auto' | 'cpu' | `gpu:${number}`;
/** Training optimizer choice. */
export type Optimizer = 'auto' | 'sgd' | 'adamw' | 'musgd';
/** Data augmentation hyperparameters for a training run. */
export interface Augment { mosaic: number; mixup: number; hsv: [number, number, number]; fliplr: number; scale: number; translate: number; close_mosaic: number; }

/** Training configuration sent to `POST /api/runs` and `/api/runs/estimate`. */
export interface TrainConfig {
  name: string; dataset_id: string; arch: Arch; epochs: number; batch: number; imgsz: number;
  device: Device; optimizer: Optimizer; lr0: number; weights: string | null; augment: Augment; seed: number;
  amp?: boolean; head?: 'o2m' | 'o2o'; compute?: Compute | null;
}

/** Training run snapshot returned by `/api/runs` and `/api/runs/{id}`. */
export interface Run {
  id: string; name: string; status: RunStatus; config: TrainConfig; created: Time; started: Time | null; finished: Time | null;
  paused_s?: number; epoch: number; epochs: number; step: number; steps_per_epoch: number; eta_s: number | null;
  best: { epoch: number; map50_95: number } | null; device: string; model_id: string | null; error: string | null; error_code?: string;
  resolved?: ResolvedTrain | null; queue_position?: number | null; cloud?: RunCloud;
  cloud_preemption?: CloudPreemptionStatus; dataset?: { name: string; classes: string[] };
}

/** Optional run-creation controls sent alongside `TrainConfig` on `POST /api/runs`. */
export interface CreateRunOptions { max_preempt_retries?: number; }

/** Effective trainer settings resolved from `TrainConfig` once training starts. */
export interface ResolvedTrain {
  optimizer: 'sgd' | 'adamw' | 'musgd'; lr0: number; lrf: number; cos_lr: boolean; momentum: number; betas: [number, number] | null;
  weight_decay: number; batch: number; accumulate: number; nbs: number; optimizer_steps_per_epoch: number;
  warmup_iters: number; warmup_epochs: number; warmup_momentum: number; warmup_bias_lr: number;
  close_mosaic?: number; ema_decay?: number; ema_tau?: number; musgd?: { muon: number; sgd: number; cls_lr: number };
}

/** `GET /api/runs/{id}/cli` (`run_cli`). */
export interface CliCommand { cli: string; argv: string[]; }
/** `POST /api/runs/{id}/queue` (`queue_control`): either an action or a 1-based position. */
export type QueueRequest = { action: 'top' | 'up' | 'down' | 'bottom' | 'start' } | { position: number };
/** SSE `queue` event payload. */
export interface QueueEvent { position: number; waiting: number; }
/** Loss components for a step or epoch. */
export interface Loss { box: number; cls: number; dfl: number; total: number; }
/** Single training step telemetry record. */
export interface Step { epoch: number; step: number; lr: number; loss: Loss; imgs_per_s: number; eta_s: number; steps_per_epoch?: number; epochs?: number; }
/** Per-class validation metrics for an epoch or model eval. */
export interface ClassMetrics { class: number; map50: number; map50_95: number; precision: number; recall: number; }
/** Completed epoch training loss and validation metrics. */
export interface Epoch { epoch: number; train_loss: Loss; val: ModelMetrics & { per_class: ClassMetrics[] }; duration_s: number; }
/** `GET /api/runs/{id}/metrics`. */
export interface RunMetrics { steps: Step[]; epochs: Epoch[]; }
/** Validation sample image with ground truth and predictions. */
export interface Sample { image_id: string; dataset_id: string; width: number; height: number; truth: Box[]; pred: ScoredBox[]; }
/** `GET /api/runs/{id}/samples`. */
export interface RunSamples { epoch: number; samples: Sample[]; }
/** Log severity level. */
export type LogLevel = 'debug' | 'info' | 'warn' | 'error';
/** Single structured log line. */
export interface LogLine { t: Time; level: LogLevel; message: string; }
/** `GET /api/runs/{id}/logs`. */
export interface RunLogs { lines: LogLine[]; total?: number; }
/** SSE events on `GET /api/runs/{id}/events`. */
export interface RunEventMap {
  status: { status: RunStatus; error: string | null; steps_per_epoch?: number; epochs?: number; error_code?: string };
  step: Step; epoch: Epoch; log: LogLine; queue: QueueEvent; cloud: RunCloud;
}
