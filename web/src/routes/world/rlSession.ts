// A single session per connection. Leaving the tab stops reads, never a server-side training job.
import { signal } from 'fw';
import { ApiError, type Api } from '$lib/api/client';
import type { WorldRlConfig, WorldRlExperiment, WorldRlPhase } from '$lib/api/types';

type RlApi = Pick<Api, 'startWorldRl' | 'worldRl' | 'cancelWorldRl'>;
export const DEFAULT_RL: WorldRlConfig = { environment: 'arena', seed: 42, iterations: 8 };
export const phaseNames: Record<WorldRlPhase, string> = {
  collecting: 'Collecting episodes', world_training: 'Training the world model', baseline: 'Measuring baselines',
  actor_training: 'Training the policy', evaluating: 'Testing the policy', cancelling: 'Stopping',
  cancelled: 'Stopped', completed: 'Completed', failed: 'Experiment failed',
};
export const finished = (p: WorldRlPhase) => p === 'completed' || p === 'cancelled' || p === 'failed';
export const validSeed = (s: string): boolean => /^\d{1,10}$/.test(s) && Number(s) <= 0xffff_ffff;
export const signed = (n: number) => (n > 0 ? '+' : '') + n.toFixed(3);
const words = (e: unknown) => e instanceof ApiError && e.code === 'world_rl_busy'
  ? 'Another experiment is running on this server. Try again after it finishes.'
  : e instanceof Error ? e.message : 'Could not reach RL Lab.';

export class RlSession {
  readonly data = signal<WorldRlExperiment | null>(null);
  readonly error = signal<string | null>(null);
  readonly pending = signal<'start' | 'cancel' | null>(null);
  readonly environment = signal(DEFAULT_RL.environment);
  readonly seed = signal(String(DEFAULT_RL.seed));
  readonly iterations = signal(DEFAULT_RL.iterations);
  #alive = false;
  #timer?: ReturnType<typeof setTimeout>;
  #read?: AbortController;
  #api: RlApi;

  constructor(api: RlApi) { this.#api = api; }

  get running() { const r = this.data.get(); return !!r && !finished(r.phase); }

  resume() {
    this.#alive = true;
    if (!this.error.peek()) void this.refresh();
  }

  #pauseRead() {
    clearTimeout(this.#timer);
    this.#read?.abort();
    this.#read = undefined;
  }

  pause() {
    this.#alive = false;
    this.#pauseRead();
  }

  #accept(r: WorldRlExperiment) {
    if (!Object.hasOwn(phaseNames, r.phase)) throw new Error('This server uses a newer RL Lab protocol. Update Studio.');
    this.data.set(r);
    if (this.#alive && !finished(r.phase)) {
      this.#timer = setTimeout(() => { void this.refresh(); }, 500);
    }
  }

  async refresh() {
    const r = this.data.peek();
    if (!this.#alive || !r || finished(r.phase) || this.pending.peek()) return;
    this.#pauseRead();
    const read = new AbortController();
    this.#read = read;
    this.error.set(null);
    try {
      const next = await this.#api.worldRl(r.id, read.signal);
      if (read.signal.aborted) return;
      if (next.id !== r.id) throw new Error('The server returned a different experiment.');
      this.#accept(next);
    } catch (e) {
      if (read.signal.aborted) return;
      if (e instanceof ApiError && e.status === 404) this.data.set(null);
      this.error.set(words(e));
    }
  }

  async start() {
    if (this.running || this.pending.peek() || !validSeed(this.seed.peek())) return;
    this.#pauseRead();
    this.pending.set('start');
    this.error.set(null);
    try {
      this.#accept(await this.#api.startWorldRl({
        environment: this.environment.peek(), seed: Number(this.seed.peek()), iterations: this.iterations.peek(),
      }));
    } catch (e) {
      this.error.set(words(e));
    } finally {
      this.pending.set(null);
    }
  }

  async cancel() {
    const r = this.data.peek();
    if (!r || finished(r.phase) || r.phase === 'cancelling' || this.pending.peek()) return;
    this.#pauseRead();
    this.pending.set('cancel');
    this.error.set(null);
    try {
      const next = await this.#api.cancelWorldRl(r.id);
      if (next.id !== r.id) throw new Error('The server returned a different experiment.');
      this.#accept(next);
    } catch (e) {
      if (e instanceof ApiError && e.status === 404) this.data.set(null);
      this.error.set(words(e));
    } finally {
      this.pending.set(null);
    }
  }
}

const sessions = new WeakMap<RlApi, { epoch: number; session: RlSession }>();

/** Keep a submitted experiment on tab switches while isolating server and credential changes. */
export function sessionFor(api: RlApi, epoch: number): RlSession {
  let entry = sessions.get(api);
  if (!entry || entry.epoch !== epoch) {
    entry = { epoch, session: new RlSession(api) };
    sessions.set(api, entry);
  }
  return entry.session;
}
