// Epoch provenance helpers for run-produced models (`-best` and `-last` weights).
import type { Epoch, Model, Run } from '$lib/api/types';

/** True for a run's `last.folo` model. */
export const isLast = (m: Pick<Model, 'id'>) => m.id.endsWith('-last');

/** Epochs a run finished (null when unknown). Completed/stopped runs trust checkpoint-backed `Run.epoch`. */
export function finishedEpochs(run: Pick<Run, 'status' | 'epoch'>, epochs: readonly Pick<Epoch, 'epoch'>[] | null | undefined): number | null {
  if (run.status === 'completed' || run.status === 'stopped') return run.epoch > 0 ? run.epoch : null;
  if (!epochs) return null;
  let n = 0;
  for (const e of epochs) if (e.epoch > n) n = e.epoch;
  return n > 0 && run.epoch <= n ? n : null;
}

/** Details "Trained for" summary: finished epochs vs planned count, or planned when finished count is unknown. */
export function trainedFor(m: Pick<Model, 'run_id' | 'trained_with'>, run: Pick<Run, 'id'> | null | undefined, done: number | null): string | null {
  const t = m.trained_with;
  if (!t) return null;
  const planned = t.epochs;
  const unit = planned === 1 ? 'epoch' : 'epochs';
  const plannedStr = planned.toLocaleString('en-US');
  const ran = run && m.run_id === run.id ? done : null;
  if (ran === null) return `${plannedStr} ${unit} planned at ${t.imgsz} px`;
  if (ran < planned) return `${ran.toLocaleString('en-US')} of ${plannedStr} ${unit} at ${t.imgsz} px`;
  return `${plannedStr} ${unit} at ${t.imgsz} px`;
}

/** Provenance label ("best epoch 1 of 5", "last finished epoch, 2 of 5", etc.), or null when unavailable. */
export function weightsEpoch(
  m: Pick<Model, 'id' | 'run_id'>,
  run: Pick<Run, 'id' | 'epochs' | 'best'> | null | undefined,
  done: number | null,
): string | null {
  if (!run || m.run_id !== run.id) return null;
  const best = run.best?.epoch ?? null;
  if (isLast(m)) {
    if (done === null) return 'last finished epoch';
    const same = best === done ? ', same weights as best' : '';
    return `${done >= run.epochs ? 'last epoch' : 'last finished epoch'}, ${done} of ${run.epochs}${same}`;
  }
  if (best === null) return null;
  return `best epoch ${best} of ${run.epochs}${done !== null && best === done ? ', same weights as last' : ''}`;
}
