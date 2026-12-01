// Module singleton `hub`: manages live server connection, optional `?mock=1` lazy chunk, reachability, and access.
import { computed, signal } from 'fw';
import { isChunkEvalError } from '$lib/chunkError';
import { retryFailedStyles } from '$lib/failedStyles';
import { prefs } from '$lib/prefs';
import { ApiError, HttpApi, type Api } from './client';
import { accessCheck, earlyTokenWall, featuresOf, isHealth, NOT_FOLO, refusal, refusedWords, REFUSES_ACCESS, TOKEN_WALL, tokenWall } from './handshake';
import { Access, probeDelay, PROBE_TIMEOUT, Reach, type Reachability } from './reach';
import { shareApi, unshare } from './share';
import type { Scenario } from './mock';

export type Mode = 'connecting' | 'live' | 'mock';
export const SLOW_CONNECT = 2500;
export const CONNECT_TIMEOUT = 10_000;
export const TOKEN_GRACE = 250;

function within<T>(p: Promise<T>, ms: number): Promise<T | null> {
  let timer: ReturnType<typeof setTimeout> | undefined;
  return Promise.race([p, new Promise<null>((none) => (timer = setTimeout(() => none(null), ms)))]).finally(() => clearTimeout(timer));
}

function pause(ms: number, signal: AbortSignal): Promise<void> {
  return new Promise((next) => {
    if (signal.aborted) return next();
    const done = () => { clearTimeout(timer); signal.removeEventListener('abort', done); next(); };
    const timer = setTimeout(done, ms);
    signal.addEventListener('abort', done);
  });
}

const params = typeof location === 'undefined' ? new URLSearchParams() : new URLSearchParams(location.search);
const forcedMock = params.get('mock') === '1';
const scenario = (params.get('scenario') ?? 'normal') as Scenario;

type MockModule = typeof import('./mock');
let mockModule: MockModule | null = null;
let mockLoad: Promise<MockModule> | null = null;

function loadMock(): Promise<MockModule> {
  if (!mockLoad) {
    void retryFailedStyles();
    // Keep `import()` standalone so the bundler's preload helper cannot prevent clearing `mockLoad` on failure.
    const load = import('./mock');
    mockLoad = load.then((m) => (mockModule = m), (e: unknown) => { mockLoad = null; throw e; });
  }
  return mockLoad;
}
if (forcedMock && typeof window !== 'undefined') void loadMock().catch(() => {});

function placeholder(): Api {
  const http = new HttpApi(prefs.serverUrl);
  return new Proxy(http, {
    get: (t, p) => {
      if (p === 'mock') return true;
      const v = Reflect.get(t, p, t);
      return typeof v === 'function' ? v.bind(t) : v;
    },
  }) as Api;
}

class Hub {
  #mode = signal<Mode>('connecting');
  #reason = signal<'forced' | null>(null);
  #unreachable = signal(false);
  #refused = signal<string | null>(null);
  #demoError = signal<unknown>(null);
  #demoSlow = signal(false);
  #version = signal<string | null>(null);
  #features = signal<readonly string[] | null>(null);
  #serverMock = signal<boolean | null>(null);
  #api = signal<Api>(placeholder());
  #shared = computed(() => shareApi(this.#api.get()));
  #epoch = signal(0);
  #reach = new Reach();
  #access = new Access();
  #asks = 0;
  #attempt = 0;
  #ctrl: AbortController | null = null;
  #target: string | null = null;

  get mode(): Mode { return this.#mode.get(); }
  set mode(v: Mode) { this.#mode.set(v); }
  get reason(): 'forced' | null { return this.#reason.get(); }
  set reason(v: 'forced' | null) { this.#reason.set(v); }
  get version(): string | null { return this.#version.get(); }
  set version(v: string | null) { this.#version.set(v); }
  get features(): readonly string[] | null { return this.#reach.offline ? null : this.#features.get(); }
  set features(v: readonly string[] | null) { this.#features.set(v); }
  get serverMock(): boolean | null { return this.#reach.offline ? null : this.#serverMock.get(); }
  set serverMock(v: boolean | null) { this.#serverMock.set(v); }
  lacks(feature: string): boolean { const f = this.features; return f !== null && !f.includes(feature); }
  get api(): Api { return this.#shared.get(); }
  set api(v: Api) { this.#target = null; this.#api.set(unshare(v)); }
  get offline(): boolean { return scenario === 'error' || this.#unreachable.get() || this.#reach.offline || this.#access.refusal !== null; }
  get refused(): string | null { const r = this.#reach.offline ? null : this.#access.refusal; return this.#refused.get() ?? (r ? refusedWords(r) : null); }
  get demoError(): unknown { return this.#demoError.get(); }
  set demoError(v: unknown) { this.#demoError.set(v); }
  get demoSlow(): boolean { return this.#demoSlow.get(); }
  set demoSlow(v: boolean) { this.#demoSlow.set(v); }
  #connectError = computed<ApiError | null>(() => {
    if (forcedMock || this.#mode.get() !== 'connecting' || !this.#unreachable.get()) return null;
    const refused = this.#refused.get();
    return refused ? new ApiError(0, 'connect_refused', refused) : new ApiError(0, 'network', 'Cannot reach the FOLO server.', 'Is folo serve running? Check the server URL in Settings.');
  });
  get connectError(): ApiError | null { return this.#connectError.get(); }
  get back(): number { return this.#reach.back + this.#access.back; }
  get epoch(): number { return this.#epoch.get(); }
  set epoch(v: number) { this.#epoch.set(v); }
  get serverUrl() { return prefs.serverUrl || (typeof location === 'undefined' ? '' : location.origin); }
  get server(): string { return forcedMock || this.mode === 'mock' ? 'mock' : this.serverUrl; }

  #clearTransient(): void {
    this.#asks++;
    this.#unreachable.set(false);
    this.#refused.set(null);
    this.#demoError.set(null);
    this.#demoSlow.set(false);
    this.#reach.reset(null);
    this.#access.reset(null);
  }

  /** Cancels any active handshake, probes, and feature learning, and clears transient failure state. */
  disconnect(): void {
    this.#attempt++;
    this.#ctrl?.abort();
    this.#ctrl = null;
    this.#target = null;
    this.#clearTransient();
  }

  /** Connects to the configured server (or `?mock=1`), retrying in the background while unreachable. */
  async connect(): Promise<void> {
    const attempt = ++this.#attempt;
    this.#ctrl?.abort();
    const ctrl = (this.#ctrl = new AbortController());
    const target = forcedMock ? 'mock' : this.serverUrl;
    const prevApi = unshare(this.#api.peek());
    const prevLive = prevApi instanceof HttpApi ? prevApi.base || (typeof location === 'undefined' ? '' : location.origin) : 'mock';
    const prevTarget = this.#target ?? (this.#mode.peek() === 'connecting' ? null : prevLive);
    this.#target = target;
    this.mode = 'connecting';
    if (prevTarget !== null && prevTarget !== target) this.epoch++;
    this.#clearTransient();
    this.features = null;
    this.#serverMock.set(null);
    if (forcedMock) return void (await new Promise<void>((settled) => void this.#useMock('forced', attempt, ctrl.signal, settled)));
    const reach: Reachability = {
      ok: () => void (attempt === this.#attempt && this.#reach.ok()),
      failed: () => void (attempt === this.#attempt && this.#reach.failed()),
    };
    const recover = new Set<() => void>();
    const onRecover = (fn: () => void) => (recover.add(fn), () => void recover.delete(fn));
    const fireRecover = () => { if (attempt === this.#attempt) for (const fn of [...recover]) fn(); };
    const http = new HttpApi(prefs.serverUrl, reach, this.#access, onRecover);
    await new Promise<void>((settled) => void this.#reachServer(http, attempt, ctrl.signal, fireRecover, settled));
  }

  async #reachServer(http: HttpApi, attempt: number, abort: AbortSignal, fireRecover: () => void, settled: () => void): Promise<void> {
    const unreachable = (refused?: string | null) => {
      if (attempt !== this.#attempt) return;
      if (refused !== undefined) this.#refused.set(refused);
      this.#unreachable.set(true);
      settled();
    };
    try {
      for (let i = 0; ; i++) {
        const slow = setTimeout(() => unreachable(), SLOW_CONNECT);
        let early: ReturnType<typeof earlyTokenWall> | null = null;
        try {
          const started = performance.now();
          const check = AbortSignal.any([abort, AbortSignal.timeout(CONNECT_TIMEOUT)]);
          early = earlyTokenWall(http.base, check);
          const h: unknown = await http.health(check);
          if (attempt !== this.#attempt) return;
          if (!isHealth(h)) throw new ApiError(200, 'not_folo', NOT_FOLO);
          const left = Math.max(0, CONNECT_TIMEOUT - (performance.now() - started));
          const earlyResult = await within(early.answer, TOKEN_GRACE);
          if (attempt !== this.#attempt) return;
          const wall = earlyResult === null
            ? (early.cancel(), await tokenWall(http.base, AbortSignal.any([abort, AbortSignal.timeout(left)])))
            : earlyResult ? 401 : null;
          if (wall === 401) throw new ApiError(401, 'token_wall', TOKEN_WALL);
          if (wall === 403) throw new ApiError(403, 'forbidden', REFUSES_ACCESS);
          if (attempt !== this.#attempt) return;
          this.api = http;
          this.#reach.reset(
            (s, answered) => new HttpApi(http.base, { ok: answered, failed: () => {} }, this.#access).health(s).catch((e: unknown) => {
              if (!(e instanceof ApiError) || e.status === 0) throw e;
            }),
            () => {
              if (attempt !== this.#attempt) return;
              void this.#learn(http.base, attempt, abort);
              this.#access.recheck(true);
              if (this.#access.refusal === null) fireRecover();
            },
          );
          this.#access.reset(
            (s) => accessCheck(http.base, s),
            () => { if (attempt === this.#attempt && !this.#reach.offline) fireRecover(); },
          );
          this.version = h.version;
          this.features = featuresOf(h);
          this.#serverMock.set(h.mock === true);
          this.reason = null;
          this.#unreachable.set(false);
          this.#refused.set(null);
          this.mode = 'live';
          this.epoch++;
          return;
        } catch (e) { unreachable(refusal(e)); }
        finally { clearTimeout(slow); early?.cancel(); }
        if (attempt !== this.#attempt) return;
        await pause(probeDelay(i), abort);
        if (attempt !== this.#attempt) return;
      }
    } finally { settled(); }
  }

  async #useMock(reason: 'forced', attempt: number, abort: AbortSignal, settled: () => void) {
    let slow: ReturnType<typeof setTimeout> | undefined;
    const clearSlow = () => { clearTimeout(slow); slow = undefined; };
    const onAbort = () => { clearSlow(); settled(); };
    abort.addEventListener('abort', onAbort, { once: true });
    try {
      let m = mockModule;
      for (let i = 0; !m; i++) {
        slow = setTimeout(() => { if (attempt === this.#attempt) { this.#demoSlow.set(true); settled(); } }, SLOW_CONNECT);
        try { m = await loadMock(); }
        catch (e) {
          clearSlow();
          if (attempt !== this.#attempt) return;
          this.#demoSlow.set(false);
          if (isChunkEvalError(e)) {
            this.#unreachable.set(false);
            this.#demoError.set(e == null ? new Error('Built-in demo module failed to evaluate') : e);
            return void settled();
          }
          this.#unreachable.set(true);
          settled();
          await pause(probeDelay(i), abort);
        } finally { clearSlow(); }
        if (attempt !== this.#attempt) return;
      }
      this.#unreachable.set(false);
      this.#demoSlow.set(false);
      this.#demoError.set(null);
      if (!(unshare(this.#api.peek()) instanceof m.MockApi)) this.api = new m.MockApi(scenario);
      this.version = '0.1.0';
      this.reason = reason;
      this.mode = 'mock';
      this.epoch++;
    } finally { abort.removeEventListener('abort', onAbort); clearSlow(); settled(); }
  }

  /** Triggers a reachability check for out-of-band failures (e.g. `<img>` load errors). */
  suspect(): Promise<boolean> { return this.#reach.suspect(); }

  async #learn(base: string, attempt: number, abort: AbortSignal): Promise<void> {
    const mine = ++this.#asks;
    this.features = null;
    this.#serverMock.set(null);
    const http = new HttpApi(base);
    const over = () => mine !== this.#asks || attempt !== this.#attempt || this.#reach.offline;
    for (let i = 0; ; i++) {
      const h: unknown = await http.health(AbortSignal.any([abort, AbortSignal.timeout(PROBE_TIMEOUT)])).catch(() => null);
      if (over()) return;
      if (isHealth(h)) { this.features = featuresOf(h); return void this.#serverMock.set(h.mock === true); }
      await pause(probeDelay(i), abort);
      if (over()) return;
    }
  }
}

export const hub = new Hub();
export { ApiError } from './client';
export type { Api } from './client';
