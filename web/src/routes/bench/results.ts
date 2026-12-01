// Bounded parallel loader for finished benchmark entry results, scoped to component lifetime and hub epoch.
import { effect, onCleanup, ReactiveMap, signal, untrack } from 'fw';
import { hub } from '$lib/api/index';
import type { BenchEntry, BenchResult } from '$lib/api/types';

const PARALLEL = 4;

export class BenchResults {
  #results = new ReactiveMap<string, BenchResult>();
  #errors = new ReactiveMap<string, unknown>();
  #asked = new Set<string>();
  #again = signal(0);
  #gen = 0;
  #ctx: string | null = null;

  constructor(benchId: () => string | null, entries: () => readonly BenchEntry[]) {
    onCleanup(() => { this.#gen++; });
    effect(() => {
      const id = benchId();
      const ctx = `${hub.epoch}:${id ?? ''}`;
      if (this.#ctx !== null && ctx !== this.#ctx) {
        this.#gen++;
        untrack(() => { this.#asked.clear(); this.#results.clear(); this.#errors.clear(); });
      }
      this.#ctx = ctx;
      const want = entries().filter((e) => e.status === 'done' && e.score);
      if (!id || hub.mode === 'connecting') return;
      void this.#again.get();
      const api = hub.api;
      const myGen = this.#gen;
      untrack(() => {
        const todo = want.filter((e) => !this.#asked.has(e.id));
        for (const e of todo) this.#asked.add(e.id);
        let next = 0;
        const worker = async () => {
          for (let e = todo[next++]; e; e = todo[next++]) {
            try {
              const res = await api.benchResult(id, e.id);
              if (myGen !== this.#gen) return;
              this.#results.set(e.id, res);
              this.#errors.delete(e.id);
            } catch (err) {
              if (myGen !== this.#gen) return;
              this.#errors.set(e.id, err);
            }
          }
        };
        for (let k = 0; k < Math.min(PARALLEL, todo.length); k++) void worker();
      });
    });
  }

  get = (entryId: string): BenchResult | undefined => this.#results.get(entryId);
  error = (entryId: string): unknown => this.#errors.get(entryId);
  retry() {
    for (const id of this.#errors.keys()) this.#asked.delete(id);
    this.#errors.clear();
    this.#again.set((n) => n + 1);
  }
}
