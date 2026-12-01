// Whether the server in use still lets Studio in (`hub.refused`), updated only by token checks (`HEAD /api/runs`).
import { signal } from 'fw';
import type { AccessAnswer } from './handshake';
import { probeDelay, PROBE_TIMEOUT } from './reach';

/** Hook for requests/streams to report 401/403 refusals against the check generation active at send time. */
export interface AccessWatch {
  readonly checks: number;
  refused(seen: number): void;
}

/** Token check bound to the server in use (`accessCheck`). */
export type Check = (signal: AbortSignal) => Promise<AccessAnswer>;

/** Serializes token checks on 401/403 refusals and retries with backoff while refused until Studio is let in. */
export class Access implements AccessWatch {
  #refusal = signal<401 | 403 | null>(null);
  #back = signal(0);
  #check: Check | null = null;
  #checks = 0;
  #out = false;
  #again = false;
  #attempt = 0;
  #timer: ReturnType<typeof setTimeout> | undefined;
  #ctrl: AbortController | null = null;
  #onBack: (() => void) | null = null;

  /** Latest refusal status (401 or 403), or null when let in / unrefused. */
  get refusal(): 401 | 403 | null { return this.#refusal.get(); }
  /** Bumps each time Studio is let in again after a refusal. */
  get back(): number { return this.#back.get(); }
  get checks(): number { return this.#checks; }

  #cancel(): void {
    const ctrl = this.#ctrl;
    this.#ctrl = null;
    ctrl?.abort();
    clearTimeout(this.#timer);
    this.#timer = undefined;
  }

  /** Switches target server: forgets any refusal, cancels in-flight checks, and installs `check`. */
  reset(check: Check | null, onBack?: () => void): void {
    this.#checks++;
    this.#check = check;
    this.#onBack = onBack ?? null;
    this.#out = false;
    this.#again = false;
    this.#attempt = 0;
    this.#cancel();
    this.#refusal.set(null);
  }

  /** Checks access immediately (when refused, or unconditionally with `force: true`), superseding any stale check. */
  recheck(force = false): void {
    if (!this.#check || (!force && this.#refusal.peek() === null)) return;
    this.#cancel();
    this.#attempt = 0;
    void this.#run();
  }

  refused(seen: number): void {
    if (!this.#check || this.#timer !== undefined) return;
    if (this.#out) this.#again ||= seen >= this.#checks;
    else void this.#run();
  }

  async #run(): Promise<void> {
    const check = this.#check;
    if (!check) return;
    const mine = ++this.#checks;
    const ctrl = new AbortController();
    this.#ctrl = ctrl;
    this.#out = true;
    this.#again = false;
    const answer = await check(AbortSignal.any([ctrl.signal, AbortSignal.timeout(PROBE_TIMEOUT)])).catch(() => null);
    if (this.#ctrl === ctrl) this.#ctrl = null;
    if (mine !== this.#checks) return;
    this.#out = false;
    if (answer === 'in') {
      // A newer refusal arrived mid-check: defer clearing refusal / bumping `#back` until the follow-up confirms.
      if (this.#again) return void this.#run();
      this.#attempt = 0;
      if (this.#refusal.peek() !== null) {
        this.#refusal.set(null);
        this.#back.set(this.#back.peek() + 1);
        this.#onBack?.();
      }
      return;
    }
    if (answer !== null) this.#refusal.set(answer);
    if (this.#again) return void this.#run();
    if (this.#refusal.peek() === null) return;
    this.#timer = setTimeout(() => { this.#timer = undefined; void this.#run(); }, probeDelay(this.#attempt++));
  }
}
