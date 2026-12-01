// Freshness wording (`asOf`, `etaText`, `lastKnown`) and a conditional reactive clock (`Now`).
import { effect, signal } from 'fw';
import { ago, eta } from '$lib/format';

/** Relative age of a stale timestamp (`"seconds ago"` under 45 s, else `ago()`). */
export const asOf = (t: number, now: number): string => (now - t < 45_000 ? 'seconds ago' : ago(new Date(t).toISOString(), now));

/** Remaining-time label, qualified with `~… as of …` when its source went quiet at `since`. */
export function etaText(seconds: number | null, since: number | null, now: number): string {
  if (seconds === null) return '—';
  return since === null ? `${eta(seconds)} left` : `~${eta(seconds)} left, as of ${asOf(since, now)}`;
}

/** Last-known status label (`"Last known: Running · 2m ago"`). */
export const lastKnown = (word: string, since: number, now: number): string => `Last known: ${word} · ${asOf(since, now)}`;

/** Reactive wall-clock timestamp updated every `every` ms only while `active()` is true. */
export class Now {
  #current = signal(Date.now());
  get current(): number { return this.#current.get(); }
  set current(v: number) { this.#current.set(v); }
  constructor(active: () => boolean, every = 15_000) {
    effect(() => {
      if (!active()) return;
      this.current = Date.now();
      const t = setInterval(() => (this.current = Date.now()), every);
      return () => clearInterval(t);
    });
  }
}
