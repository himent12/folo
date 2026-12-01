// Shell-polled run list, epoch isolation, terminal SSE reconciliation, and active-run badge counts.
import { batch, signal, untrack } from 'fw';
import { hub } from '$lib/api/index';
import { streamedStatus } from '$lib/api/live';
import { currentResourceSeq, type Resource } from '$lib/api/resource';
import type { Run } from '$lib/api/types';

const ACTIVE = new Set(['queued', 'running', 'stopping']);
interface EndedOverride { run: Run; epoch: number; minSeq: number }

const runs = signal<{ v: Run[] | undefined; epoch: number }>({ v: undefined, epoch: -1 });
const since = signal<{ v: number | null; epoch: number }>({ v: null, epoch: -1 });
const publishedSeq = signal<{ v: number; epoch: number }>({ v: 0, epoch: -1 });
const ended = signal<ReadonlyMap<string, EndedOverride>>(new Map());

const isRetired = (entry: EndedOverride, epoch: number, source?: Resource<Run[]>): boolean => {
  if (entry.epoch !== epoch) return true;
  if (source) return source.committedSeq >= entry.minSeq;
  const pub = publishedSeq.get();
  return pub.epoch === epoch && pub.v >= entry.minSeq;
};

function pruneEnded(list: readonly Run[] | undefined, epoch: number, pubSeq?: number) {
  const cur = ended.peek();
  if (cur.size === 0) return;
  if (!list) return void ended.set(new Map());
  const byId = new Map(list.map((r) => [r.id, r]));
  const next = new Map<string, EndedOverride>();
  for (const [id, entry] of cur) {
    const listed = byId.get(id);
    if (entry.epoch === epoch && !(pubSeq !== undefined && pubSeq >= entry.minSeq) && listed && ACTIVE.has(listed.status)) next.set(id, entry);
  }
  if (next.size !== cur.size) ended.set(next);
}

/** Epoch-scoped shell run list and staleness timestamp published by `RunWatch`. */
export const watched = {
  source: undefined as Resource<Run[]> | undefined,
  get runs(): Run[] | undefined { const r = runs.get(); return r.epoch === hub.epoch ? r.v : undefined; },
  set runs(v: Run[] | undefined) { const epoch = untrack(() => hub.epoch); runs.set({ v, epoch }); pruneEnded(v, epoch); },
  get since(): number | null { const s = since.get(); return s.epoch === hub.epoch ? s.v : null; },
  set since(v: number | null) { since.set({ v, epoch: untrack(() => hub.epoch) }); },
  publish(v: Run[] | undefined, staleSince: number | null, committedSeq: number) {
    const epoch = untrack(() => hub.epoch);
    batch(() => {
      runs.set({ v, epoch });
      since.set({ v: staleSince, epoch });
      publishedSeq.set({ v: committedSeq, epoch });
      pruneEnded(v, epoch, committedSeq);
    });
  },
};

/** Records a live-stream terminal run transition and immediately triggers an authoritative run-list refresh. */
export function noteRunEnded(run: Run, fallback?: Resource<Run[]>): void {
  if (ACTIVE.has(run.status)) return;
  const epoch = untrack(() => hub.epoch);
  const src = watched.source, target = src ?? fallback;
  let minSeq = currentResourceSeq() + 1;
  if (target) {
    const before = target.requestSeq;
    void (src ? src.invalidate() : target.refresh());
    if (target.requestSeq > before) minSeq = target.requestSeq;
  }
  const pub = publishedSeq.peek();
  const next = new Map<string, EndedOverride>();
  for (const [id, entry] of ended.peek()) {
    if (entry.epoch === epoch && !(pub.epoch === epoch && pub.v >= entry.minSeq)) next.set(id, entry);
  }
  next.set(run.id, { run, epoch, minSeq });
  ended.set(next);
}

/** Reconciles a polled run list with live stream status transitions and recently ended terminal overrides. */
export function effectiveRuns(list: readonly Run[] | undefined, source?: Resource<Run[]>): Run[] | undefined {
  if (!list) return undefined;
  const epoch = hub.epoch, notes = ended.get();
  let changed = false;
  const out = list.map((r) => {
    if (!ACTIVE.has(r.status)) return r;
    const st = streamedStatus(r.id);
    if (st) {
      if (st === r.status) return r;
      changed = true;
      return { ...r, status: st, ...(st !== 'queued' && r.queue_position != null ? { queue_position: null } : {}) };
    }
    const note = notes.get(r.id);
    if (note && !isRetired(note, epoch, source)) return ((changed = true), note.run);
    return r;
  });
  return changed ? out : (list as Run[]);
}

/** True when a run holds the machine's trainer (`running` or `stopping`). */
export const training = (r: { status: string }) => r.status === 'running' || r.status === 'stopping';

const streaming = (r: Run) => { const st = streamedStatus(r.id); return st !== undefined && training({ status: st }); };

/** Counts of active training/queued runs plus `live` and `held` (stale-snapshot) flags for nav badges. */
export function activeRuns(): { training: number; queued: number; live: boolean; held: boolean } {
  const list = effectiveRuns(watched.runs) ?? [];
  const now = list.filter(training);
  const held = watched.since !== null;
  return { training: now.length, queued: list.filter((r) => r.status === 'queued').length, live: held ? now.some(streaming) : now.length > 0, held };
}

/** Human-readable Runs badge summary (`"1 training, 2 queued"` + `"(last known)"` when held). */
export function runsBadgeText(): string {
  const a = activeRuns();
  const parts = [a.training ? `${a.training} training` : '', a.queued ? `${a.queued} queued` : ''].filter(Boolean);
  return parts.length && a.held ? `${parts.join(', ')} (last known)` : parts.join(', ');
}
