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

// Read the PNG dimensions from IHDR before handing a replay to the browser.
function validFrameImage(png: string): boolean {
  if (typeof png !== 'string' || png.length > 64 * 1024 || !png.startsWith('iVBORw0KGgo')) return false;
  try {
    const data = atob(png);
    if (data.length < 33 || data.slice(12, 16) !== 'IHDR') return false;
    const size = new DataView(Uint8Array.from(data.slice(16, 24), (c) => c.charCodeAt(0)).buffer);
    return [size.getUint32(0), size.getUint32(4)].every((d) => d > 0 && d <= 256);
  } catch { return false; }
}

// Only a completed run can own a replay. Refuse mismatched or unbounded series
// before any chart, image or download uses the response.
function validSnapshot(r: WorldRlExperiment): boolean {
  const config = r?.config;
  if (!config || !['arena', 'breakout'].includes(config.environment)
    || !Number.isInteger(config.seed) || config.seed < 0 || config.seed > 0xffff_ffff
    || !Number.isInteger(config.iterations) || config.iterations < 1 || config.iterations > 32
    || typeof r.id !== 'string' || !r.id || !Number.isFinite(r.progress) || r.progress < 0 || r.progress > 1
    || (r.phase === 'failed' ? typeof r.error !== 'string' : r.error != null)
    || !Array.isArray(r.world_losses) || r.world_losses.length > 128 || !r.world_losses.every(Number.isFinite)
    || !Array.isArray(r.curve) || r.curve.length > config.iterations
    || !r.curve.every((p, i) => p?.iteration === i + 1 && [p.actor_loss, p.critic_loss, p.entropy, p.imagined_return].every(Number.isFinite))) return false;
  if (r.phase !== 'completed') return r.report == null;
  const report = r.report;
  return !!report && r.curve.length === config.iterations && r.world_losses.length === report.world_steps
    && [report.actor_steps, report.critic_steps, report.world_steps, report.episodes, report.max_steps].every((n) => Number.isSafeInteger(n) && n > 0)
    && [report.random_return, report.baseline_return, report.trained_return].every(Number.isFinite)
    && Array.isArray(report.replay) && report.replay.length <= Math.min(64, report.max_steps)
    && report.replay.every((f, i) => typeof f?.action === 'string' && typeof f.done === 'boolean'
      && (!f.done || i === report.replay.length - 1) && Number.isFinite(f.reward) && validFrameImage(f.png_base64));
}

export class RlSession {
  readonly data = signal<WorldRlExperiment | null>(null);
  readonly error = signal<string | null>(null);
  readonly pending = signal<'start' | 'cancel' | null>(null);
  readonly environment = signal(DEFAULT_RL.environment);
  readonly seed = signal(String(DEFAULT_RL.seed));
  readonly iterations = signal(DEFAULT_RL.iterations);
  #alive = false;
  #interrupted = false;
  #timer?: ReturnType<typeof setTimeout>;
  #read?: AbortController;
  #api: RlApi;

  constructor(api: RlApi) { this.#api = api; }

  get running() { const r = this.data.get(); return !!r && !finished(r.phase); }

  resume() {
    this.#alive = true;
    if (this.#interrupted || !this.error.peek()) void this.refresh();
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

  #accept(r: WorldRlExperiment, config: WorldRlConfig) {
    if (!r || !Object.hasOwn(phaseNames, r.phase)) throw new Error('This server uses a newer RL Lab protocol. Update Studio.');
    if (!validSnapshot(r)) throw new Error('The server returned an invalid RL Lab experiment.');
    if (r.config.seed !== config.seed || r.config.environment !== config.environment || r.config.iterations !== config.iterations) {
      throw new Error('The server returned different experiment settings.');
    }
    this.#interrupted = false;
    this.data.set(r);
    if (this.#alive && !finished(r.phase)) {
      this.#timer = setTimeout(() => { void this.refresh(); }, 500);
    }
  }

  #readFailed(e: unknown) {
    if (e instanceof ApiError && e.status === 404) this.data.set(null);
    this.#interrupted = e instanceof ApiError && e.code === 'network';
    this.error.set(this.#interrupted ? 'Updates paused. Retrying automatically.' : words(e));
    // The connection monitor can miss a brief outage. Retry only the read for a
    // known experiment, never a start or stop whose response was lost.
    if (this.#alive && this.#interrupted && this.running) {
      this.#timer = setTimeout(() => { void this.refresh(); }, 3000);
    }
  }

  async refresh() {
    const r = this.data.peek();
    if (!this.#alive || !r || finished(r.phase) || this.pending.peek()) return;
    this.#pauseRead();
    const read = new AbortController();
    this.#read = read;
    if (!this.#interrupted) this.error.set(null);
    try {
      const next = await this.#api.worldRl(r.id, read.signal);
      if (read.signal.aborted) return;
      if (next.id !== r.id) throw new Error('The server returned a different experiment.');
      this.#accept(next, r.config);
      this.error.set(null);
    } catch (e) {
      if (read.signal.aborted) return;
      this.#readFailed(e);
    }
  }

  async start() {
    if (this.running || this.pending.peek() || !validSeed(this.seed.peek())) return;
    this.#pauseRead();
    this.#interrupted = false;
    this.pending.set('start');
    this.error.set(null);
    try {
      const config = { environment: this.environment.peek(), seed: Number(this.seed.peek()), iterations: this.iterations.peek() };
      this.#accept(await this.#api.startWorldRl(config), config);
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
      this.#accept(next, r.config);
    } catch (e) {
      this.#readFailed(e);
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
