// Detects completed/failed/OOM training run transitions between polls and builds toast copy.
import type { Run } from '$lib/api/types';
import { score } from '$lib/format';
import { isOom } from '$lib/oom';

export type RunEndKind = 'completed' | 'failed' | 'oom';
export interface RunEnd { run: Run; kind: RunEndKind }

const ACTIVE = new Set(['running', 'stopping']);

/** Runs that moved from active training in `prev` to completed/failed/oom in `next`. */
export function runEnds(prev: readonly Run[] | undefined, next: readonly Run[]): RunEnd[] {
  if (!prev) return [];
  const was = new Map(prev.map((r) => [r.id, r.status]));
  const out: RunEnd[] = [];
  for (const run of next) {
    const before = was.get(run.id);
    if (!before || !ACTIVE.has(before)) continue;
    if (run.status === 'completed') out.push({ run, kind: 'completed' });
    else if (run.status === 'failed') out.push({ run, kind: isOom(run.error) ? 'oom' : 'failed' });
  }
  return out;
}

/** Builds structured toast title/detail lines for a finished or failed run. */
export function runEndMessage(e: RunEnd): { tone: 'success' | 'error'; title: string; detail: string[] } {
  const { run } = e;
  if (e.kind === 'completed') {
    const best = run.best ? `best mAP50-95 ${score(run.best.map50_95)} at epoch ${run.best.epoch}` : `${run.epochs} epochs`;
    return { tone: 'success', title: run.name, detail: ['Finished training', best] };
  }
  if (e.kind === 'oom') return { tone: 'error', title: run.name, detail: [`Ran out of GPU memory at epoch ${run.epoch}`, 'its page has smaller settings'] };
  return { tone: 'error', title: run.name, detail: [`Failed at epoch ${run.epoch}`, 'its page has the error and the log'] };
}
