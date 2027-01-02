// Bounded run list reads, shell snapshot invalidation, and bounded per-API mAP history LRU cache.
import { watched } from '$lib/shell/runList';
import type { Api } from './client';
import { ApiError, hub } from './index';
import { raceAbort } from './share';
import type { Dataset, Run } from './types';

/** Names a run's dataset in lists (never raw `ds_*` id); falls back to `Run.dataset?.name` with "(removed)". */
export function runDatasetLabel(run: Pick<Run, 'config' | 'dataset'>, datasets: ReadonlyMap<string, Pick<Dataset, 'name'>> | undefined, failed: boolean): string | null | undefined {
  const recorded = run.dataset?.name;
  if (!datasets) return failed ? (recorded ?? null) : undefined;
  return datasets.get(run.config.dataset_id)?.name ?? (recorded !== undefined ? `${recorded} (removed)` : 'removed dataset');
}

const FINAL = new Set(['completed', 'stopped', 'failed']);
export const MAX_RUNS = 5000;
const caches = new WeakMap<Api, Map<string, { key: string; p: Promise<number[]> }>>();

/** Bounded per-API LRU cache of per-run mAP@0.5:0.95 epoch histories for list sparklines. */
export function mapHistory(api: Api, run: Run): Promise<number[]> {
  let cache = caches.get(api);
  if (!cache) caches.set(api, (cache = new Map()));
  const key = `${FINAL.has(run.status) ? 'final' : run.status}:${run.epoch}`;
  let entry = cache.get(run.id);
  if (!entry || entry.key !== key) {
    const c = cache, e = { key, p: api.runMetrics(run.id).then((m) => m.epochs.map((ep) => ep.val.map50_95)) };
    e.p.catch(() => { if (c.get(run.id) === e) c.delete(run.id); });
    entry = e;
  }
  cache.delete(run.id); cache.set(run.id, entry);
  while (cache.size > MAX_RUNS) cache.delete(cache.keys().next().value as string);
  return entry.p;
}

/** Bound the shell's wait while allowing a shared read to outlive the pages' ten-second deadlines. */
export async function fetchWatchedRuns(signal: AbortSignal) {
  const deadline = new AbortController(), read = AbortSignal.any([signal, deadline.signal]);
  const timer = setTimeout(() => deadline.abort(), 12_000);
  try { return await raceAbort(hub.api.runs(read), read); }
  catch (error) {
    if (deadline.signal.aborted && !signal.aborted) throw new ApiError(0, 'timeout', 'The run list took too long to load.', null, 'GET /api/runs');
    throw error;
  } finally { clearTimeout(timer); }
}

/** Invalidates the shared run list snapshot and triggers a fresh background read. */
export const runsChanged = (): void => { void watched.source?.invalidate(); };
