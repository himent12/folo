// Bounded per-API LRU cache of per-run mAP@0.5:0.95 epoch histories for list sparklines.
import type { Api } from './client';
import type { Run } from './types';

const FINAL = new Set(['completed', 'stopped', 'failed']);
export const MAX_RUNS = 5000;
const caches = new WeakMap<Api, Map<string, { key: string; p: Promise<number[]> }>>();

export function mapHistory(api: Api, run: Run): Promise<number[]> {
  let cache = caches.get(api);
  if (!cache) caches.set(api, (cache = new Map()));
  const key = `${FINAL.has(run.status) ? 'final' : run.status}:${run.epoch}`;
  let entry = cache.get(run.id);
  if (!entry || entry.key !== key) {
    const c = cache;
    const e = { key, p: api.runMetrics(run.id).then((m) => m.epochs.map((ep) => ep.val.map50_95)) };
    e.p.catch(() => { if (c.get(run.id) === e) c.delete(run.id); });
    entry = e;
  }
  cache.delete(run.id);
  cache.set(run.id, entry);
  while (cache.size > MAX_RUNS) cache.delete(cache.keys().next().value as string);
  return entry.p;
}
