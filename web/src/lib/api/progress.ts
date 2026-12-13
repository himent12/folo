// Run progress, ETA settling, early-stop, validated-epoch, and training-duration calculations.
import type { Run, RunCloud, RunStatus, Step } from './types';

type WorkerStatus = Pick<Run, 'status'> & { cloud?: RunCloud | null };
type ProgressRun = Pick<Run, 'step' | 'epoch' | 'epochs' | 'steps_per_epoch'> & WorkerStatus;

export const isActiveRunStatus = (status: RunStatus): boolean => status === 'queued' || status === 'running' || status === 'stopping';

/** Only active runs can be waiting on a worker. A terminal snapshot may retain the last warning. */
export const workerSilent = (run: WorkerStatus): boolean => isActiveRunStatus(run.status) && !!run.cloud?.unanswered_since;

export function stepsPerEpoch(run: Pick<Run, 'steps_per_epoch'>, steps: readonly Step[] = []): number {
  if (run.steps_per_epoch > 0) return run.steps_per_epoch;
  const first = steps[0];
  const next = first && steps.find((s) => s.epoch > first.epoch);
  return next ? next.step - first.step : 0;
}

export function runProgress(run: ProgressRun): number {
  const planned = Math.max(1, run.epochs);
  const p = run.steps_per_epoch > 0 ? run.step / (run.steps_per_epoch * planned) : (run.status === 'completed' ? planned : Math.max(0, run.epoch - 1)) / planned;
  return Math.min(1, Math.max(0, p));
}

export const progressText = (run: ProgressRun): string => `${Math.floor(runProgress(run) * 100 + 1e-9)}%`;
export const etaSettled = (run: ProgressRun): boolean =>
  !workerSilent(run) && (run.epoch > 1 || (run.steps_per_epoch > 0 && run.step >= run.steps_per_epoch) || (run.epochs === 1 && runProgress(run) >= 0.5));
export const stoppedEarly = (run: Pick<Run, 'status' | 'epoch' | 'epochs'>): boolean => run.status === 'completed' && run.epoch > 0 && run.epoch < run.epochs;
export const settledEta = (run: ProgressRun & Pick<Run, 'eta_s'>): number | null => (run.eta_s !== null && etaSettled(run) ? run.eta_s : null);
export const epochsValidated = (run: Pick<Run, 'status' | 'epoch' | 'best'>): number | null =>
  isActiveRunStatus(run.status) ? null : Math.max(run.best?.epoch ?? 0, run.status === 'completed' ? run.epoch : 0);

export const SHORT_ANSWERS = 3;
export interface HeldResults { pending: boolean; final: boolean; short: boolean; validated: number | null; }

export function heldResults(server: Pick<Run, 'status' | 'epoch' | 'best'>, lastHeld: number, shortAnswers: number): HeldResults {
  const validated = epochsValidated(server);
  if (validated === null) return { pending: lastHeld === 0, final: false, short: false, validated };
  const short = lastHeld < validated && shortAnswers >= SHORT_ANSWERS;
  return { pending: lastHeld < validated && !short, final: lastHeld > 0 && lastHeld >= validated, short, validated };
}

export const ETA_PENDING = 'estimating time left…';
export const closeMosaicEpochs = (closeMosaic: number, epochs: number): number => Math.max(0, Math.min(closeMosaic, Math.floor(Math.max(0, epochs) / 2)));
export const trainingSeconds = (r: Pick<Run, 'started' | 'finished' | 'paused_s'>, now = Date.now()): number | null =>
  r.started ? Math.max(0, ((r.finished ? Date.parse(r.finished) : now) - Date.parse(r.started)) / 1000 - (r.paused_s ?? 0)) : null;
