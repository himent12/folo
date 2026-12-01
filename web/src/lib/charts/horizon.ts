// X-axis range for run charts: observed history ("So far") or full planned run.

/** Returns `[0, end]` for a run's x axis (`observed` snaps to next whole epoch, capped at `planned`). */
export function runHorizon(observed: number, planned: number, mode: 'observed' | 'full'): [number, number] {
  const plan = planned > 0 ? planned : Math.max(1, Math.ceil(observed));
  return mode === 'full' || observed <= 0 ? [0, plan] : [0, Math.max(1, Math.min(plan, Math.ceil(observed)))];
}
