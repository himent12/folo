// Reactive async data loader (`Resource`) with same-turn read sharing, shared poll timers, structural reuse,
// `startFrom` lending, hub epoch reset, and automatic outage recovery.
import { batch, effect, onCleanup, signal, untrack } from 'fw';
import { hub } from './index';
import { abortError, copy, pollTogether, reuse, together } from './share';

let nextSeq = 0;
/** Latest fetch sequence number issued by any Resource. */
export const currentResourceSeq = (): number => nextSeq;
/** Max age (ms) of a cached Resource answer eligible for `startFrom` lending. */
export const START_FRESH = 2000;

function untilAborted<T>(read: Promise<T>, signal: AbortSignal): Promise<T> {
  return new Promise<T>((resolve, reject) => {
    let slot: { ok: (v: T) => void; no: (e: unknown) => void } | null = {
      ok: (v) => (signal.removeEventListener('abort', left), resolve(v)),
      no: (e) => (signal.removeEventListener('abort', left), reject(e)),
    };
    const left = () => { slot = null; reject(abortError()); };
    signal.addEventListener('abort', left, { once: true });
    read.then((v) => slot?.ok(v), (e) => slot?.no(e));
  });
}

/** Options for `new Resource(fetcher, opts)`. */
export interface ResourceOptions<T = unknown> {
  /** Quiet background poll interval (ms) while mounted and visible. */
  poll?: number;
  /** Another Resource reading the same data whose in-flight or fresh (< `START_FRESH`) answer seeds the first fetch. */
  startFrom?: () => Resource<T> | null | undefined;
}

/** Reactive async data container tied to the active component's reactive owner. */
export class Resource<T> {
  #data = signal<T | undefined>(undefined);
  #error = signal<unknown>(undefined);
  #loading = signal(true);
  #refreshing = signal(false);
  #stale = signal<unknown>(undefined);
  #updated = signal<number | null>(null);
  #committed = signal(0);

  get data(): T | undefined { return this.#data.get(); }
  set data(v: T | undefined) { this.#data.set(v); }
  get error(): unknown { return this.#error.get(); }
  set error(v: unknown) { this.#error.set(v); }
  get loading(): boolean { return this.#loading.get(); }
  set loading(v: boolean) { this.#loading.set(v); }
  /** True while a quiet refresh/poll is in flight over existing data or error. */
  get refreshing(): boolean { return this.#refreshing.get(); }
  set refreshing(v: boolean) { this.#refreshing.set(v); }
  /** Error from the last failed quiet refresh while keeping previous `data` visible. */
  get stale(): unknown { return this.#stale.get(); }
  set stale(v: unknown) { this.#stale.set(v); }
  /** Epoch ms when `data` last arrived, or null before the first success. */
  get updated(): number | null { return this.#updated.get(); }
  set updated(v: number | null) { this.#updated.set(v); }
  /** Monotonic sequence number of the latest fetch started on this Resource. */
  get requestSeq(): number { return this.#seq; }
  /** Reactive sequence number of the latest fetch that succeeded and committed data. */
  get committedSeq(): number { return this.#committed.get(); }

  #fetcher: (signal: AbortSignal) => Promise<T>;
  #ctrl: AbortController | null = null;
  #seq = 0;
  #epoch: number | null = null;
  #started = false;
  #loadingRead: Promise<T> | null = null;
  #following: AbortController | null = null;
  #invalidated = false;
  #disposed = false;

  constructor(fetcher: (signal: AbortSignal) => Promise<T>, opts: ResourceOptions<T> = {}) {
    this.#fetcher = fetcher;
    effect(() => {
      const epoch = hub.epoch;
      if (this.#epoch !== null && epoch !== this.#epoch) {
        this.#epoch = null;
        this.#invalidated = false;
        untrack(() => batch(() => {
          this.data = undefined;
          this.error = undefined;
          this.stale = undefined;
          this.updated = null;
          this.loading = true;
          this.refreshing = false;
        }));
      }
      if (hub.mode === 'connecting') {
        const err = hub.connectError;
        untrack(() => batch(() => {
          this.refreshing = false;
          if (this.data === undefined) {
            this.error = err ?? undefined;
            this.loading = err === null;
          }
        }));
        return;
      }
      const first = !this.#started;
      this.#started = true;
      this.#epoch = epoch;
      const ctrl = new AbortController();
      const ask = () => this.#ask(ctrl.signal);
      const from = first ? untrack(() => opts.startFrom?.()) : null;
      const start = from ? untrack(() => from.#lend()) : null;
      if (start && 'data' in start) {
        untrack(() => batch(() => {
          this.data = copy(start.data);
          this.error = undefined;
          this.stale = undefined;
          this.updated = start.updated;
          this.loading = false;
          this.refreshing = false;
        }));
      } else {
        const promise = start ? this.#follow(start.read, ctrl, ask) : ask();
        untrack(() => void this.#settle(promise, ctrl, false));
      }
      return () => {
        this.#seq = ++nextSeq;
        this.#ctrl?.abort();
        ctrl.abort();
      };
    });
    if (opts.poll) {
      const every = opts.poll;
      effect(() => pollTogether(every, () => {
        const waiting = () => this.#following !== null && this.#following === this.#ctrl;
        if (hub.mode === 'connecting' || untrack(() => (this.loading && !waiting()) || this.refreshing)) return;
        if (document.visibilityState === 'visible') void this.#poll();
      }));
    }
    let back = untrack(() => hub.back);
    effect(() => {
      const now = hub.back;
      if (now === back) return;
      back = now;
      untrack(() => { if (hub.mode !== 'connecting' && (this.error !== undefined || this.data !== undefined)) void this.refresh(); });
    });
    onCleanup(() => { this.#disposed = true; this.#seq = ++nextSeq; this.#ctrl?.abort(); });
  }

  #ask(signal: AbortSignal): Promise<T> {
    try { return together(() => this.#fetcher(signal)).value; }
    catch (e) { return Promise.reject(e); }
  }

  /** Refetches (keeping existing data visible, or re-triggering `hub.connect()` when connecting with error). */
  refresh(): Promise<void> {
    if (this.#disposed) return Promise.resolve();
    if (hub.mode === 'connecting') return this.#data.peek() === undefined && hub.connectError !== null ? hub.connect() : Promise.resolve();
    const ctrl = new AbortController();
    return untrack(() => this.#settle(this.#ask(ctrl.signal), ctrl, true));
  }

  /** Disables `startFrom` lending until a fresh read settles, and starts a background refresh. */
  invalidate(): Promise<void> { this.#invalidated = true; return this.refresh(); }

  #poll(): Promise<void> {
    if (this.#disposed) return Promise.resolve();
    const ctrl = new AbortController();
    return untrack(() => this.#settle(this.#ask(ctrl.signal), ctrl, true, true));
  }

  /** Optimistically replaces `data` locally. */
  set(v: T) { this.data = v; }

  #lend(): { read: Promise<T> } | { data: T; updated: number } | null {
    if (this.#disposed || this.#epoch !== hub.epoch || this.#invalidated) return null;
    if (this.#loadingRead) return { read: this.#loadingRead };
    const data = this.#data.peek();
    const updated = this.#updated.peek();
    if (data === undefined || updated === null || this.#stale.peek() !== undefined) return null;
    return Date.now() - updated < START_FRESH ? { data, updated } : null;
  }

  async #follow(read: Promise<T>, ctrl: AbortController, ask: () => Promise<T>): Promise<T> {
    this.#following = ctrl;
    try { return copy(await untilAborted(read, ctrl.signal)); }
    catch (e) { if (ctrl.signal.aborted) throw e; }
    finally { if (this.#following === ctrl) this.#following = null; }
    return ask();
  }

  async #settle(promise: Promise<T>, ctrl: AbortController, quiet: boolean, poll = false): Promise<void> {
    if (this.#disposed) { void promise.catch(() => {}); ctrl.abort(); return; }
    this.#ctrl?.abort();
    this.#ctrl = ctrl;
    this.#loadingRead = null;
    const seq = (this.#seq = ++nextSeq);
    if (quiet && (this.data !== undefined || (poll && this.error !== undefined))) this.refreshing = true;
    else { this.loading = true; this.error = undefined; this.#loadingRead = promise; }
    try {
      const v = await promise;
      if (seq !== this.#seq) return;
      batch(() => {
        this.data = reuse(this.#data.peek(), v);
        this.error = undefined;
        this.stale = undefined;
        this.#invalidated = false;
        this.updated = Date.now();
        this.#committed.set(seq);
      });
    } catch (e) {
      if (seq !== this.#seq || (e instanceof DOMException && e.name === 'AbortError')) return;
      if (!quiet || this.data === undefined) this.error = e;
      else this.stale = e;
    } finally {
      if (this.#loadingRead === promise) this.#loadingRead = null;
      if (seq === this.#seq) { this.loading = false; this.refreshing = false; }
    }
  }
}
