// Freshness wording (`asOf`, `etaText`, `lastKnown`) and a conditional reactive clock (`Now`).
import { effect, signal } from 'fw';
import { ago, eta } from '$lib/format';

export const asOf = (t: number, now: number): string => (now - t < 45_000 ? 'seconds ago' : ago(new Date(t).toISOString(), now));
export const etaText = (seconds: number | null, since: number | null, now: number): string =>
  seconds === null ? '—' : since === null ? `${eta(seconds)} left` : `~${eta(seconds)} left, as of ${asOf(since, now)}`;
export const lastKnown = (word: string, since: number, now: number): string => `Last known: ${word} · ${asOf(since, now)}`;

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
