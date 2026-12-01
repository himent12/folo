// Whether the server in use answers (`hub.offline`), fed by requests/streams and confirmed by health probes.
import { signal } from 'fw';

/** What a request or stream reports about server reachability. */
export interface Reachability {
  ok(): void;
  failed(): void;
}

/** Health probe of the server in use: resolves on any HTTP answer, rejects only when nothing answered. */
export type Probe = (signal: AbortSignal, answered: () => void) => Promise<unknown>;

/** Backoff delays (ms) between probes while offline or connecting. */
export const PROBE_DELAYS = [2000, 3000, 5000];
/** Timeout (ms) after which an unanswered probe counts as failed. */
export const PROBE_TIMEOUT = 2500;
/** Returns the probe backoff delay (ms) for 0-based `attempt`. */
export const probeDelay = (attempt: number) => PROBE_DELAYS[Math.min(attempt, PROBE_DELAYS.length - 1)]!;

/** Tracks server reachability via request/stream feedback and health-probe confirmation. */
export class Reach implements Reachability {
  #offline = signal(false);
  #back = signal(0);
  #probe: Probe | null = null;
  #onBack: (() => void) | null = null;
  #gen = 0;
  #probing = false;
  #attempt = 0;
  #timer: ReturnType<typeof setTimeout> | undefined;
  #ctrl: AbortController | null = null;
  #waiters: ((up: boolean) => void)[] = [];

  /** True while the server in use does not answer (confirmed by a probe). */
  get offline(): boolean { return this.#offline.get(); }
  /** Bumps each time the server answers again after an outage. */
  get back(): number { return this.#back.get(); }

  #cancel(clearTimer = true): void {
    const ctrl = this.#ctrl;
    this.#ctrl = null;
    ctrl?.abort();
    if (clearTimer) { clearTimeout(this.#timer); this.#timer = undefined; }
  }

  /** Switches target server: forgets any outage, cancels any in-flight probe, and installs `probe`. */
  reset(probe: Probe | null, onBack?: () => void): void {
    this.#gen++;
    this.#probe = probe;
    this.#onBack = onBack ?? null;
    this.#probing = false;
    this.#attempt = 0;
    this.#cancel();
    this.#offline.set(false);
    this.#settle(false);
  }

  ok(): void {
    this.#gen++;
    this.#probing = false;
    this.#cancel(false);
    this.#settle(true);
    if (!this.#offline.peek()) return;
    this.#attempt = 0;
    clearTimeout(this.#timer);
    this.#timer = undefined;
    this.#offline.set(false);
    this.#back.set(this.#back.peek() + 1);
    this.#onBack?.();
  }

  failed(): void {
    if (!this.#probe || this.#offline.peek() || this.#probing) return;
    void this.#check();
  }

  async #check(): Promise<void> {
    const probe = this.#probe;
    if (!probe) return;
    const gen = this.#gen;
    const ctrl = new AbortController();
    this.#ctrl = ctrl;
    this.#probing = true;
    const answered = () => {
      if (gen !== this.#gen) return;
      if (this.#ctrl === ctrl) this.#ctrl = null;
      this.ok();
    };
    try {
      await probe(AbortSignal.any([ctrl.signal, AbortSignal.timeout(PROBE_TIMEOUT)]), answered);
      if (this.#ctrl === ctrl) this.#ctrl = null;
      if (gen !== this.#gen) return;
      this.#probing = false;
      this.ok();
    } catch {
      if (this.#ctrl === ctrl) this.#ctrl = null;
      if (gen !== this.#gen) return;
      this.#probing = false;
      this.#offline.set(true);
      this.#settle(false);
      this.#timer = setTimeout(() => { this.#timer = undefined; void this.#check(); }, probeDelay(this.#attempt++));
    }
  }

  /** Confirms a suspicion (e.g. failed `<img>`); resolves true if the server answered, false if offline or mock. */
  suspect(): Promise<boolean> {
    if (!this.#probe || this.#offline.peek()) return Promise.resolve(false);
    const answer = new Promise<boolean>((resolve) => this.#waiters.push(resolve));
    this.failed();
    return answer;
  }

  #settle(up: boolean): void {
    const waiters = this.#waiters;
    this.#waiters = [];
    for (const w of waiters) w(up);
  }
}
