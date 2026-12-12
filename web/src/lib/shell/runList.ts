// Shell-polled run list, epoch isolation, terminal SSE reconciliation, and active-run badge counts.
import { batch, signal, untrack } from 'fw';
import { hub } from '$lib/api/index';
import { streamedStatus, streamedWorkerSilent } from '$lib/api/live';
import { workerSilent } from '$lib/api/progress';
import { currentResourceSeq, type Resource } from '$lib/api/resource';
import type { Run } from '$lib/api/types';

const ACTIVE = new Set(['queued', 'running', 'stopping']);
interface EndedOverride { run: Run; epoch: number; minSeq: number }

const epochSig = <T>(v: T) => signal<{ v: T; epoch: number }>({ v, epoch: -1 });
const runs = epochSig<Run[] | undefined>(undefined), since = epochSig<number | null>(null), publishedSeq = epochSig(0);
const ended = signal<ReadonlyMap<string, EndedOverride>>(new Map());

const stillLive = (entry: EndedOverride, epoch: number, seq?: number) =>
  entry.epoch === epoch && !(seq !== undefined && seq >= entry.minSeq);

const isRetired = (entry: EndedOverride, epoch: number, source?: Resource<Run[]>): boolean => {
  if (entry.epoch !== epoch) return true;
  if (source) return source.committedSeq >= entry.minSeq;
  const pub = publishedSeq.get();
  return pub.epoch === epoch && pub.v >= entry.minSeq;
};

function pruneEnded(list: readonly Run[] | undefined, epoch: number, pubSeq?: number) {
  const cur = ended.peek();
  if (!cur.size) return;
  if (!list) return void ended.set(new Map());
  const byId = new Map(list.map((r) => [r.id, r])), next = new Map<string, EndedOverride>();
  for (const [id, entry] of cur) {
    const listed = byId.get(id);
    if (stillLive(entry, epoch, pubSeq) && listed && ACTIVE.has(listed.status)) next.set(id, entry);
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
    batch(() => { runs.set({ v, epoch }); since.set({ v: staleSince, epoch }); publishedSeq.set({ v: committedSeq, epoch }); pruneEnded(v, epoch, committedSeq); });
  },
};

/** Records a live-stream terminal run transition and immediately triggers an authoritative run-list refresh. */
export function noteRunEnded(run: Run, fallback?: Resource<Run[]>): void {
  if (ACTIVE.has(run.status)) return;
  const epoch = untrack(() => hub.epoch), src = watched.source, target = src ?? fallback;
  let minSeq = currentResourceSeq() + 1;
  if (target) {
    const before = target.requestSeq;
    void (src ? src.invalidate() : target.refresh());
    if (target.requestSeq > before) minSeq = target.requestSeq;
  }
  const pub = publishedSeq.peek(), pubSeq = pub.epoch === epoch ? pub.v : undefined, next = new Map<string, EndedOverride>();
  for (const [id, entry] of ended.peek()) if (stillLive(entry, epoch, pubSeq)) next.set(id, entry);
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
    if (st) return st === r.status ? r : ((changed = true), { ...r, status: st, ...(st !== 'queued' && r.queue_position != null ? { queue_position: null } : {}) });
    const note = notes.get(r.id);
    return note && !isRetired(note, epoch, source) ? ((changed = true), note.run) : r;
  });
  return changed ? out : (list as Run[]);
}

export const training = (r: { status: string }) => r.status === 'running' || r.status === 'stopping';

export function activeRuns(): { training: number; queued: number; live: boolean; held: boolean } {
  const list = effectiveRuns(watched.runs) ?? [], now = list.filter(training), held = watched.since !== null;
  const streaming = (r: Run) => { const st = streamedStatus(r.id); return st !== undefined && training({ status: st }); };
  const live = now.some((r) => (!held || streaming(r)) && !(streamedWorkerSilent(r.id) ?? workerSilent(r)));
  return { training: now.length, queued: list.filter((r) => r.status === 'queued').length, live, held: held || (now.length > 0 && !live) };
}

export function runsBadgeText(): string {
  const a = activeRuns();
  const parts = [a.training ? `${a.training} training` : '', a.queued ? `${a.queued} queued` : ''].filter(Boolean);
  return parts.length && a.held ? `${parts.join(', ')} (last known)` : parts.join(', ');
}
