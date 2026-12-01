// Live benchmark view (`LiveBench`): subscribes to SSE before loading benchmark/entries/loops and keeps leaderboard
// and loop ordering consistent across concurrent events, resyncs, and mutations.
import { computed, effect, signal, untrack } from 'fw';
import { BENCH_FEATURE, rankEntries } from '../bench/rules';
import { defaultBackoff } from './client';
import { hub } from './index';
import { applyById, createGraceTimer, isGoneError, LiveBase } from './live';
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
  set bench(v: Bench | undefined) { this.#bench.set(v); }
  get entries(): BenchEntry[] { return this.#entries.get(); }
  set entries(v: BenchEntry[]) { this.#entries.set(v); }
  get loops(): BenchLoop[] { return this.#loops.get(); }
  set loops(v: BenchLoop[]) { this.#loops.set(v); }
  get resyncError(): unknown { return this.#resyncError.get(); }
  set resyncError(v: unknown) { this.#resyncError.set(v); }
  get listed(): boolean { return this.#listed.get(); }
  set listed(v: boolean) { this.#listed.set(v); }

  #benchSeq = 0;
  #viewSeq = 0;
  #seq = 0;
  #heard = new Map<string, number>();
  #loaded = 0;
  #inflight = new Set<{ sent: number; entries: Map<string, BenchEntry | null>; loops: Map<string, BenchLoop | null> }>();

  #resetState(loading: boolean, error?: unknown) {
    this.#viewSeq++;
    this.#heard.clear();
    this.#loaded = ++this.#seq;
    untrack(() => {
      this.bench = undefined;
      this.entries = [];
      this.loops = [];
      this.error = error;
      this.resyncError = undefined;
      this.loading = loading;
      this.listed = false;
      this.lost = null;
      this.connection = 'idle';
    });
  }

  constructor(id: () => string | null) {
    super();
    const lacksBench = computed(() => hub.lacks(BENCH_FEATURE));
    effect(() => {
      const benchId = id();
      if (!benchId) return this.#resetState(false);
      if (this.handleConnecting(this.#bench.peek() !== undefined)) return;
      if (lacksBench.get()) return this.#resetState(false);
      void hub.epoch;
      void this.retrySig.get();
      this.#resetState(true);
      const api = hub.api;
      let closed = false;
      const view = new AbortController();
      let heard = Date.now();
      let syncTimer: ReturnType<typeof setTimeout> | undefined;
      let resync: ReturnType<typeof setTimeout> | undefined;
      let unsub = (): void => {};
      const grace = createGraceTimer((since) => { if (!closed && this.connection === 'reconnecting') this.lost = since; });

      let [issued, applied] = [0, 0];
      const load = async () => {
        if (closed) return;
        const [my, seq] = [++issued, this.#benchSeq];
        const flight = { sent: ++this.#seq, entries: new Map<string, BenchEntry | null>(), loops: new Map<string, BenchLoop | null>() };
        this.#inflight.add(flight);
        try {
          const [bench, entries, loops] = await Promise.all([api.bench(benchId, view.signal), api.benchEntries(benchId, view.signal), api.benchLoops(benchId, view.signal)]);
          if (closed || my < applied) return;
          applied = my;
          if (this.#benchSeq === seq || !this.bench) this.bench = bench;
          this.entries = rankEntries(applyById(entries, flight.entries));
          this.loops = applyById(loops, flight.loops).sort(byCreatedDesc);
          this.#loaded = flight.sent;
          this.loading = false;
          this.listed = true;
          this.error = undefined;
          this.resyncError = undefined;
          heard = Date.now();
          if (this.lost !== null) this.lost = this.connection === 'reconnecting' ? heard : null;
        } catch (e) {
          if (closed || my < applied) return;
          throw e;
        } finally { this.#inflight.delete(flight); }
      };

      const stopAll = () => { closed = true; view.abort(); grace.clear(); clearTimeout(syncTimer); clearTimeout(resync); syncTimer = resync = undefined; unsub(); };
      const gone = (e: unknown): boolean => { if (closed || !isGoneError(e)) return false; stopAll(); this.#resetState(false, e); return true; };

      const sync = (attempt = 0) => {
        if (closed) return;
        clearTimeout(syncTimer);
        load().catch((e) => {
          if (closed || gone(e)) return;
          if (!this.listed) { this.error = e; this.loading = false; }
          else this.resyncError = e;
          clearTimeout(syncTimer);
          syncTimer = setTimeout(() => sync(attempt + 1), defaultBackoff.delay(attempt));
        });
      };
      const soon = () => { if (resync === undefined && !closed) resync = setTimeout(() => { resync = undefined; if (!closed) sync(); }, RESYNC_MS); };
      const alive = () => { heard = Date.now(); this.lost = null; this.resyncError = undefined; };
      const change = <T extends { id: string }>(kind: 'entries' | 'loops', item: T | null, itemId: string) => {
        this.#heard.set(itemId, ++this.#seq);
        for (const f of this.#inflight) (f[kind] as Map<string, T | null>).set(itemId, item);
      };

      unsub = untrack(() => api.benchEvents(benchId, {
        connection: (s) => {
          if (closed) return;
          if (s === 'open' && this.connectionSig.peek() === 'idle') soon();
          this.connection = s;
          if (s === 'reconnecting') soon();
          if (s === 'open') grace.clear();
          else if (this.lostSig.peek() === null) grace.arm(heard);
        },
        bench: (b) => { if (!closed) { alive(); this.#benchSeq++; if (this.#listed.peek() || this.errorSig.peek() === undefined) this.bench = b; soon(); } },
        entry: (e) => { if (!closed) { alive(); change('entries', e, e.id); this.entries = rankEntries(applyById(this.#entries.peek(), [[e.id, e]])); } },
        loop: (l) => { if (!closed) { alive(); change('loops', l, l.id); this.loops = applyById(this.#loops.peek(), [[l.id, l]]).sort(byCreatedDesc); } },
        removed: ({ id: rid }) => {
          if (closed) return;
          alive();
          change('entries', null, rid);
          for (const f of this.#inflight) f.loops.set(rid, null);
          this.entries = this.#entries.peek().filter((e) => e.id !== rid);
          this.loops = this.#loops.peek().filter((l) => l.id !== rid);
        },
        reconnect: () => { if (!closed) sync(); },
      }));

      load().catch((e) => { if (!closed && !gone(e)) { this.error = e; this.loading = false; this.bench = undefined; } });
      return () => { this.#viewSeq++; stopAll(); };
    });
  }

  mark = (): number => this.#seq;
  async act(call: () => Promise<Bench>): Promise<Bench> {
    const [epoch, view, seq] = [hub.epoch, this.#viewSeq, this.#benchSeq];
    const b = await call();
    if (hub.epoch === epoch && hub.mode !== 'connecting' && this.#viewSeq === view && this.#benchSeq === seq && this.bench?.id === b.id) this.bench = b;
    return b;
  }

  #fresh = (id: string, since: number) => (this.#heard.get(id) ?? 0) <= since && this.#loaded <= since;
  putEntry(e: BenchEntry, since: number) {
    for (const f of this.#inflight) if (f.sent <= since && !f.entries.has(e.id)) f.entries.set(e.id, e);
    if (this.#fresh(e.id, since)) this.entries = rankEntries(applyById(this.entries, [[e.id, e]]));
  }
  dropEntry(id: string) { for (const f of this.#inflight) f.entries.set(id, null); this.entries = this.entries.filter((e) => e.id !== id); }
  putLoop(l: BenchLoop, since: number) {
    for (const f of this.#inflight) if (f.sent <= since && !f.loops.has(l.id)) f.loops.set(l.id, l);
    if (this.#fresh(l.id, since)) this.loops = applyById(this.loops, [[l.id, l]]).sort(byCreatedDesc);
  }
  dropLoop(id: string) { for (const f of this.#inflight) f.loops.set(id, null); this.loops = this.loops.filter((l) => l.id !== id); }
}
