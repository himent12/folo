// Run progress, ETA settling, early-stop, validated-epoch, and training-duration calculations.
import type { Run, Step } from './types';

type ProgressRun = Pick<Run, 'step' | 'epoch' | 'epochs' | 'steps_per_epoch' | 'status'>;

/** Steps per epoch from the run record, or inferred from the first finished epoch in `steps` (0 if unknown). */
export function stepsPerEpoch(run: Pick<Run, 'steps_per_epoch'>, steps: readonly Step[] = []): number {
  if (run.steps_per_epoch > 0) return run.steps_per_epoch;
  const first = steps[0];
  const next = first && steps.find((s) => s.epoch > first.epoch);
  return next ? next.step - first.step : 0;
}

/** Clamped [0, 1] fraction of planned training done (falls back to finished epochs while `steps_per_epoch === 0`). */
export function runProgress(run: ProgressRun): number {
  const planned = Math.max(1, run.epochs);
  const p = run.steps_per_epoch > 0
    ? run.step / (run.steps_per_epoch * planned)
    : (run.status === 'completed' ? planned : Math.max(0, run.epoch - 1)) / planned;
  return Math.min(1, Math.max(0, p));
}

/** Whole-percent progress string rounded down (e.g. `"37%"`). */
export const progressText = (run: ProgressRun): string => `${Math.floor(runProgress(run) * 100 + 1e-9)}%`;

/** True once the first epoch's steps have completed (or halfway through a 1-epoch run) so ETA has stabilised. */
export function etaSettled(run: ProgressRun): boolean {
  if (run.epoch > 1 || (run.steps_per_epoch > 0 && run.step >= run.steps_per_epoch)) return true;
  return run.epochs === 1 && runProgress(run) >= 0.5;
}

/** True when a run completed before its last planned epoch (early stopping). */
export const stoppedEarly = (run: Pick<Run, 'status' | 'epoch' | 'epochs'>): boolean =>
  run.status === 'completed' && run.epoch > 0 && run.epoch < run.epochs;

/** Settled remaining seconds (`eta_s`), or null until `etaSettled(run)` holds. */
export const settledEta = (run: ProgressRun & Pick<Run, 'eta_s'>): number | null =>
  run.eta_s !== null && etaSettled(run) ? run.eta_s : null;

/** Number of epochs validated per an ended server snapshot, or null while still active. */
export function epochsValidated(run: Pick<Run, 'status' | 'epoch' | 'best'>): number | null {
  if (['queued', 'running', 'stopping'].includes(run.status)) return null;
  return Math.max(run.best?.epoch ?? 0, run.status === 'completed' ? run.epoch : 0);
}

/** Consecutive short history answers after which an ended run's history is treated as all that was recorded. */
export const SHORT_ANSWERS = 3;

/** Status of held validation results for an ended run. */
export interface HeldResults {
  pending: boolean;
  final: boolean;
  short: boolean;
  validated: number | null;
}

/** Computes whether held validation epochs are pending, final, or permanently short of `server`. */
export function heldResults(server: Pick<Run, 'status' | 'epoch' | 'best'>, lastHeld: number, shortAnswers: number): HeldResults {
  const validated = epochsValidated(server);
  if (validated === null) return { pending: lastHeld === 0, final: false, short: false, validated };
  const short = lastHeld < validated && shortAnswers >= SHORT_ANSWERS;
  return { pending: lastHeld < validated && !short, final: lastHeld > 0 && lastHeld >= validated, short, validated };
}

/** Copy shown while a run's ETA has not yet settled. */
export const ETA_PENDING = 'estimating time left…';

/** Effective close-mosaic epochs: `min(closeMosaic, floor(epochs / 2))`. */
export const closeMosaicEpochs = (closeMosaic: number, epochs: number): number =>
  Math.max(0, Math.min(closeMosaic, Math.floor(Math.max(0, epochs) / 2)));

/** Active training duration in seconds (excluding `paused_s`), or null before start. */
export function trainingSeconds(r: Pick<Run, 'started' | 'finished' | 'paused_s'>, now = Date.now()): number | null {
  if (!r.started) return null;
  return Math.max(0, ((r.finished ? Date.parse(r.finished) : now) - Date.parse(r.started)) / 1000 - (r.paused_s ?? 0));
}
