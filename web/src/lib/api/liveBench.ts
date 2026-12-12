// Live benchmark view (`LiveBench`): subscribes to SSE before loading benchmark/entries/loops and keeps leaderboard
// and loop ordering consistent across concurrent events, resyncs, and mutations.
import { signal, untrack } from 'fw';
import { BENCH_FEATURE, rankEntries } from '../bench/rules';
import { hub } from './index';
import { applyById, LiveBase } from './live';
import type { Bench, BenchEntry, BenchLoop } from './types';

export { applyById };
/** Coalescing delay (ms) before resyncing lists after a `bench` event or stream open/drop. */
export const RESYNC_MS = 150;
const byCreatedDesc = (a: BenchLoop, b: BenchLoop) => b.created.localeCompare(a.created) || b.id.localeCompare(a.id);

/** Reactive live view of a vision benchmark, its ranked entries, and its self-improvement loops. */
export class LiveBench extends LiveBase {
  #bench = signal<Bench | undefined>(undefined);
  #entries = signal<BenchEntry[]>([]);
  #loops = signal<BenchLoop[]>([]);
  #resyncError = signal<unknown>(undefined);
  #listed = signal(false);

  get bench(): Bench | undefined { return this.#bench.get(); }
  get entries(): BenchEntry[] { return this.#entries.get(); }
  get loops(): BenchLoop[] { return this.#loops.get(); }
  get resyncError(): unknown { return this.#resyncError.get(); }
  get listed(): boolean { return this.#listed.get(); }

  #seq = 0;
  #heard = new Map<string, number>();
  #loaded = 0;
  #inflight = new Set<{ sent: number; entries: Map<string, BenchEntry | null>; loops: Map<string, BenchLoop | null> }>();

  #resetState(loading: boolean, error?: unknown) {
    this.viewSeq++;
    this.#heard.clear();
    this.#loaded = ++this.#seq;
    untrack(() => {
      this.#bench.set(undefined);
      this.#entries.set([]);
      this.#loops.set([]);
      this.error = error;
      this.#resyncError.set(undefined);
      this.loading = loading;
      this.#listed.set(false);
      this.lost = null;
      this.connection = 'idle';
    });
  }

  constructor(id: () => string | null) {
    super();
    this.watchEntity(id, {
      feature: BENCH_FEATURE,
      hasData: () => this.#bench.peek() !== undefined,
      reset: () => this.#resetState(false),
      mount: (benchId) => {
        this.#resetState(true);
        const api = hub.api;
        let resync: ReturnType<typeof setTimeout> | undefined;
        let [issued, applied] = [0, 0];
        const sess = this.beginSession({
          onGone: (e) => this.#resetState(false, e),
          onStop: () => { clearTimeout(resync); resync = undefined; },
        });

        const load = async () => {
          if (sess.closed) return;
          const [my, seq] = [++issued, this.entitySeq];
          const flight = { sent: ++this.#seq, entries: new Map<string, BenchEntry | null>(), loops: new Map<string, BenchLoop | null>() };
          this.#inflight.add(flight);
          try {
            const [bench, entries, loops] = await Promise.all([api.bench(benchId, sess.signal), api.benchEntries(benchId, sess.signal), api.benchLoops(benchId, sess.signal)]);
            if (sess.closed || my < applied) return;
            applied = my;
            if (this.entitySeq === seq || !this.bench) this.#bench.set(bench);
            this.#entries.set(rankEntries(applyById(entries, flight.entries)));
            this.#loops.set(applyById(loops, flight.loops).sort(byCreatedDesc));
            this.#loaded = flight.sent;
            this.loading = false;
            this.#listed.set(true);
            this.error = undefined;
            this.#resyncError.set(undefined);
            sess.noteLoaded();
          } catch (e) {
            if (sess.closed || my < applied) return;
            throw e;
          } finally { this.#inflight.delete(flight); }
        };

        const sync = (attempt = 0) => {
          if (sess.closed) return;
          sess.clearSync();
          load().catch((e) => {
            if (sess.closed || sess.gone(e)) return;
            if (!this.listed) { this.error = e; this.loading = false; }
            else this.#resyncError.set(e);
            sess.retryBackoff(attempt, () => sync(attempt + 1));
          });
        };
        const soon = () => { if (resync === undefined && !sess.closed) resync = setTimeout(() => { resync = undefined; if (!sess.closed) sync(); }, RESYNC_MS); };
        const alive = () => { sess.touch(); this.#resyncError.set(undefined); };
        const change = <T extends { id: string }>(kind: 'entries' | 'loops', item: T | null, itemId: string) => {
          this.#heard.set(itemId, ++this.#seq);
          for (const f of this.#inflight) (f[kind] as Map<string, T | null>).set(itemId, item);
        };

        sess.setUnsub(untrack(() => api.benchEvents(benchId, {
          connection: (s) => sess.onConnection(s, soon, soon),
          bench: (b) => { if (!sess.closed) { alive(); this.entitySeq++; if (this.#listed.peek() || this.errorSig.peek() === undefined) this.#bench.set(b); soon(); } },
          entry: (e) => { if (!sess.closed) { alive(); change('entries', e, e.id); this.#entries.set(rankEntries(applyById(this.#entries.peek(), [[e.id, e]]))); } },
          loop: (l) => { if (!sess.closed) { alive(); change('loops', l, l.id); this.#loops.set(applyById(this.#loops.peek(), [[l.id, l]]).sort(byCreatedDesc)); } },
          removed: ({ id: rid }) => {
            if (sess.closed) return;
            alive();
            change('entries', null, rid);
            for (const f of this.#inflight) f.loops.set(rid, null);
            this.#entries.set(this.#entries.peek().filter((e) => e.id !== rid));
            this.#loops.set(this.#loops.peek().filter((l) => l.id !== rid));
          },
          reconnect: () => { if (!sess.closed) sync(); },
        })));

        load().catch((e) => { if (!sess.closed && !sess.gone(e)) { this.error = e; this.loading = false; this.#bench.set(undefined); } });
        return () => { this.viewSeq++; sess.stop(); };
      },
    });
  }

  mark = (): number => this.#seq;
  act = (call: () => Promise<Bench>): Promise<Bench> => this.actItem(call, () => this.bench, (b) => this.#bench.set(b));

  #put<T extends { id: string }>(
    getMap: (f: { entries: Map<string, BenchEntry | null>; loops: Map<string, BenchLoop | null> }) => Map<string, T | null>,
    sig: { get(): T[]; set(v: T[]): void },
    sort: (xs: T[]) => T[],
    item: T,
    since: number,
  ) {
    for (const f of this.#inflight) { const m = getMap(f); if (f.sent <= since && !m.has(item.id)) m.set(item.id, item); }
    if ((this.#heard.get(item.id) ?? 0) <= since && this.#loaded <= since) sig.set(sort(applyById(sig.get(), [[item.id, item]])));
  }
  #drop(kind: 'entries' | 'loops', id: string) {
    for (const f of this.#inflight) f[kind].set(id, null);
    if (kind === 'entries') this.#entries.set(this.entries.filter((e) => e.id !== id));
    else this.#loops.set(this.loops.filter((l) => l.id !== id));
  }
  putEntry = (e: BenchEntry, since: number) => this.#put((f) => f.entries, this.#entries, rankEntries, e, since);
  dropEntry = (id: string) => this.#drop('entries', id);
  putLoop = (l: BenchLoop, since: number) => this.#put((f) => f.loops, this.#loops, (xs) => xs.sort(byCreatedDesc), l, since);
  dropLoop = (id: string) => this.#drop('loops', id);
}
