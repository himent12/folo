// X-axis helpers for run comparisons: epoch vs % of planned epochs, and line end status.

export interface RunLength {
  status: string;
  epoch: number;
  epochs: number;
}

/** Plan-length ratio above which comparisons default to "By progress". */
export const LENGTH_RATIO = 3;
/** Trained-span ratio above which comparisons default to "By progress". */
export const SPAN_RATIO = 2;
/** Header note explaining why "By progress" was chosen automatically. */
export const AXIS_REASON = { plans: 'plans differ in length', span: 'one run trained far longer' } as const;

/** Planned length in epochs (falling back to completed epochs, at least 1). */
export const runLength = (r: RunLength): number => Math.max(1, r.epochs > 0 ? r.epochs : Math.floor(r.epoch));

/** Longest over shortest planned length, or 1 for fewer than two runs. */
export function lengthRatio(runs: readonly RunLength[]): number {
  if (runs.length < 2) return 1;
  const ls = runs.map(runLength);
  return Math.max(...ls) / Math.min(...ls);
}

/** Why the comparison defaults to "By progress" (`plans` | `span`), or null for "By epoch". */
export function axisReason(runs: readonly RunLength[]): 'plans' | 'span' | null {
  if (lengthRatio(runs) > LENGTH_RATIO) return 'plans';
  if (runs.length < 2) return null;
  const done = runs.map((r) => Math.max(0, r.epoch));
  const top = Math.max(...done);
  const idx = done.indexOf(top);
  const others = runs.filter((_, k) => k !== idx);
  const plan = Math.max(...runs.map(runLength));
  const rest = Math.max(...others.map((r) => Math.max(0, r.epoch)));
  return top > SPAN_RATIO * rest && others.some((r) => runLength(r) < plan) ? 'span' : null;
}

/** Default x axis mode for `runs`. */
export const defaultAxis = (runs: readonly RunLength[]): 'epoch' | 'progress' => (axisReason(runs) ? 'progress' : 'epoch');

/** X position of `epoch` on the chosen axis. */
export const runX = (epoch: number, r: RunLength, axis: 'epoch' | 'progress'): number => (axis === 'epoch' ? epoch : (epoch / runLength(r)) * 100);

/** Line end mark kind for a run status, or null for completed/queued runs. */
export const runEnd = (status: string): 'live' | 'stopped' | 'failed' | null =>
  status === 'running' || status === 'stopping' ? 'live' : status === 'stopped' || status === 'failed' ? status : null;
