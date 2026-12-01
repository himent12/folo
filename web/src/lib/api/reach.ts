// Server reachability (`Reach`: `hub.offline`) and access refusal (`Access`: `hub.refused`) with shared probe backoff.
import { signal } from 'fw';
import type { AccessAnswer } from './handshake';

/** What a request or stream reports about server reachability. */
export interface Reachability { ok(): void; failed(): void; }
/** Health probe of the server in use: resolves on any HTTP answer, rejects only when nothing answered. */
export type Probe = (signal: AbortSignal, answered: () => void) => Promise<unknown>;
/** Hook for requests/streams to report 401/403 refusals against the check generation active at send time. */
export interface AccessWatch { readonly checks: number; refused(seen: number): void; }
/** Token check bound to the server in use (`accessCheck`). */
export type Check = (signal: AbortSignal) => Promise<AccessAnswer>;

/** Backoff delays (ms) between probes while offline, refused, or connecting. */
export const PROBE_DELAYS = [2000, 3000, 5000];
/** Timeout (ms) after which an unanswered probe counts as failed. */
export const PROBE_TIMEOUT = 2500;
/** Returns the probe backoff delay (ms) for 0-based `attempt`. */
export const probeDelay = (attempt: number) => PROBE_DELAYS[Math.min(attempt, PROBE_DELAYS.length - 1)]!;

/** Shared abort + backoff timer controller for `Reach` and `Access`. */
class ProbeLoop {
  protected attempt = 0;
  protected timer: ReturnType<typeof setTimeout> | undefined;
  protected ctrl: AbortController | null = null;
  protected onBack: (() => void) | null = null;
  protected cancelProbe(clearTimer = true): void {
    const ctrl = this.ctrl;
    this.ctrl = null;
    ctrl?.abort();
    if (clearTimer) { clearTimeout(this.timer); this.timer = undefined; }
  }
  protected scheduleRetry(fn: () => void): void {
    this.timer = setTimeout(() => { this.timer = undefined; fn(); }, probeDelay(this.attempt++));
  }
}

/** Tracks server reachability via request/stream feedback and health-probe confirmation. */
export class Reach extends ProbeLoop implements Reachability {
  #offline = signal(false);
  #back = signal(0);
  #probe: Probe | null = null;
  #gen = 0;
  #probing = false;
  #waiters: ((up: boolean) => void)[] = [];

  get offline(): boolean { return this.#offline.get(); }
  get back(): number { return this.#back.get(); }

  reset(probe: Probe | null, onBack?: () => void): void {
    this.#gen++;
    this.#probe = probe;
    this.onBack = onBack ?? null;
    this.#probing = false;
    this.attempt = 0;
    this.cancelProbe();
    this.#offline.set(false);
    this.#settle(false);
  }

  ok(): void {
    this.#gen++;
    this.#probing = false;
    this.cancelProbe(false);
    this.#settle(true);
    if (!this.#offline.peek()) return;
    this.attempt = 0;
    clearTimeout(this.timer);
    this.timer = undefined;
    this.#offline.set(false);
    this.#back.set(this.#back.peek() + 1);
    this.onBack?.();
  }

  failed(): void {
    if (!this.#probe || this.#offline.peek() || this.#probing) return;
    void this.#check();
  }

  async #check(): Promise<void> {
    const probe = this.#probe;
    if (!probe) return;
    const gen = this.#gen;
    const ctrl = (this.ctrl = new AbortController());
    this.#probing = true;
    const answered = () => {
      if (gen !== this.#gen) return;
      if (this.ctrl === ctrl) this.ctrl = null;
      this.ok();
    };
    try {
      await probe(AbortSignal.any([ctrl.signal, AbortSignal.timeout(PROBE_TIMEOUT)]), answered);
      if (this.ctrl === ctrl) this.ctrl = null;
      if (gen !== this.#gen) return;
      this.#probing = false;
      this.ok();
    } catch {
      if (this.ctrl === ctrl) this.ctrl = null;
      if (gen !== this.#gen) return;
      this.#probing = false;
      this.#offline.set(true);
      this.#settle(false);
      this.scheduleRetry(() => void this.#check());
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

/** Serializes token checks on 401/403 refusals and retries with backoff while refused until Studio is let in. */
export class Access extends ProbeLoop implements AccessWatch {
  #refusal = signal<401 | 403 | null>(null);
  #back = signal(0);
  #check: Check | null = null;
  #checks = 0;
  #out = false;
  #again = false;

  get refusal(): 401 | 403 | null { return this.#refusal.get(); }
  get back(): number { return this.#back.get(); }
  get checks(): number { return this.#checks; }

  reset(check: Check | null, onBack?: () => void): void {
    this.#checks++;
    this.#check = check;
    this.onBack = onBack ?? null;
    this.#out = this.#again = false;
    this.attempt = 0;
    this.cancelProbe();
    this.#refusal.set(null);
  }

  recheck(force = false): void {
    if (!this.#check || (!force && this.#refusal.peek() === null)) return;
    this.cancelProbe();
    this.attempt = 0;
    void this.#run();
  }

  refused(seen: number): void {
    if (!this.#check || this.timer !== undefined) return;
    if (this.#out) this.#again ||= seen >= this.#checks;
    else void this.#run();
  }

  async #run(): Promise<void> {
    const check = this.#check;
    if (!check) return;
    const mine = ++this.#checks;
    const ctrl = (this.ctrl = new AbortController());
    this.#out = true;
    this.#again = false;
    const answer = await check(AbortSignal.any([ctrl.signal, AbortSignal.timeout(PROBE_TIMEOUT)])).catch(() => null);
    if (this.ctrl === ctrl) this.ctrl = null;
    if (mine !== this.#checks) return;
    this.#out = false;
    if (answer === 'in') {
      if (this.#again) return void this.#run();
      this.attempt = 0;
      if (this.#refusal.peek() !== null) {
        this.#refusal.set(null);
        this.#back.set(this.#back.peek() + 1);
        this.onBack?.();
      }
      return;
    }
    if (answer !== null) this.#refusal.set(answer);
    if (this.#again) return void this.#run();
    if (this.#refusal.peek() !== null) this.scheduleRetry(() => void this.#run());
  }
}
