// Shared throw-safe LIFO test harness, hub/timer/fetch helpers, and fixtures for `src/lib/api/` tests.
import { createRoot, flush } from 'fw';
import { vi } from 'vitest';
import { prefs } from '$lib/prefs';
import { toast } from '$lib/ui/toast';
import { render, type Rendered } from '../../../framework/testing';
import type { Api, RunEventHandlers } from './client';
import { hub } from './index';
import { LiveRun } from './live';
import { MockApi } from './mock';
import type { Epoch, Run, RunLogs, RunMetrics, Step } from './types';

const viewCleanups: (() => void)[] = [];
const stateCleanups: (() => void)[] = [];

/** Registers a view/root/stream cleanup run first (LIFO) by `teardownApi()`. */
export const onTeardown = (fn: () => void) => { viewCleanups.push(fn); };
/** Registers a state/hub cleanup run in LIFO order AFTER mocks, globals, and real timers are restored. */
export const onStateTeardown = (fn: () => void) => { stateCleanups.push(fn); };

/** Throw-safe LIFO teardown: disposes roots/views, restores mocks/globals/real timers, then restores hub/prefs/toasts. */
export function teardownApi() {
  let firstErr: unknown;
  const run = (fn: () => void) => { try { fn(); } catch (err) { firstErr ??= err; } };
  while (viewCleanups.length) run(viewCleanups.pop()!);
  run(() => vi.restoreAllMocks());
  run(() => vi.unstubAllGlobals());
  run(() => vi.useRealTimers());
  while (stateCleanups.length) run(stateCleanups.pop()!);
  run(() => { prefs.serverUrl = ''; });
  run(() => { for (const t of [...toast.items]) toast.dismiss(t.id); });
  if (firstErr !== undefined) throw firstErr;
}

/** Saves current `hub` state and restores it during `teardownApi()` (after mocks/globals/timers are restored). */
export function saveHub() {
  const prev = {
    api: hub.api,
    mode: hub.mode,
    reason: hub.reason,
    version: hub.version,
    features: hub.features,
    serverMock: hub.serverMock,
    demoError: hub.demoError,
    demoSlow: hub.demoSlow,
    epoch: hub.epoch,
  };
  onStateTeardown(() => {
    hub.disconnect();
    hub.api = prev.api;
    hub.mode = prev.mode;
    hub.reason = prev.reason;
    hub.version = prev.version;
    hub.features = prev.features;
    hub.serverMock = prev.serverMock;
    hub.demoError = prev.demoError;
    hub.demoSlow = prev.demoSlow;
    hub.epoch = prev.epoch;
  });
}

/** Runs `fn` inside a reactive root with idempotent manual teardown auto-registered in `onTeardown`. */
export function root(fn: () => void): () => void {
  let alive = true;
  const dispose = createRoot((d) => (fn(), d));
  const stop = () => { if (alive) ((alive = false), dispose()); };
  onTeardown(stop);
  return stop;
}

/** Renders a JSX factory into a detached `<div>` and auto-unmounts it in `onTeardown`. */
export function mountShell(code: () => JSX.Element): { el: HTMLDivElement; view: Rendered; unmount(): void } {
  const el = document.createElement('div');
  let alive = true;
  const view = render(code, el);
  const unmount = () => { if (alive) ((alive = false), view.unmount()); };
  onTeardown(unmount);
  return { el, view, unmount };
}

/** Creates a manually resolvable/rejectable deferred promise. */
export function deferred<T>() {
  let resolve!: (v: T) => void;
  let reject!: (e: unknown) => void;
  const promise = new Promise<T>((res, rej) => ((resolve = res), (reject = rej)));
  return { promise, resolve, reject };
}

/** Advances fake timers by `ms` (default 0) and flushes microtasks. */
export const tick = (ms = 0) => vi.advanceTimersByTimeAsync(ms);

/** Standard FOLO health payload for stubbed fetch servers. */
export const HEALTH = { status: 'ok', version: '0.1.0', api: 'v1', mock: false } as const;
/** Builds a JSON Response. */
export const jsonRes = (v: unknown, status = 200) => Response.json(v, { status });
/** Builds a healthy `/api/health` Response (with optional field overrides). */
export const healthy = (extra?: Record<string, unknown>) => Response.json(extra ? { ...HEALTH, ...extra } : HEALTH);
/** Builds a 401 unauthorized token-wall Response. */
export const unauthorizedRes = () => jsonRes({ error: { code: 'unauthorized', message: 'this server needs a token', hint: null } }, 401);

/** Drives `AbortSignal.timeout` from Vitest fake timers. */
export function stubFakeTimeout() {
  return vi.spyOn(AbortSignal, 'timeout').mockImplementation((ms: number) => {
    const c = new AbortController();
    setTimeout(() => c.abort(new DOMException('The operation timed out.', 'TimeoutError')), ms);
    return c.signal;
  });
}

/** Stubs global `fetch` and records every `{ url, init }` call. */
export function stubFetchCalls(answer: (url: string, init?: RequestInit) => Response | Promise<Response>) {
  const calls: { url: string; init: RequestInit }[] = [];
  vi.stubGlobal('fetch', async (url: string, init: RequestInit = {}) => {
    calls.push({ url, init });
    return answer(url, init);
  });
  return calls;
}

/** Builds a synthetic training `Step` fixture. */
export const makeStep = (n: number, epoch = 0, total = 3): Step =>
  ({ epoch, step: n, lr: 0.01, loss: { box: 1, cls: 1, dfl: 1, total }, imgs_per_s: 100, eta_s: 10 });

/** Builds a synthetic validation `Epoch` fixture. */
export const makeEpoch = (epoch: number): Epoch =>
  ({ epoch, train_loss: { box: 1, cls: 1, dfl: 1, total: 3 }, val: { map50: 0.5, map50_95: 0.3, precision: 0.5, recall: 0.5, per_class: [] }, lr: 0.01, seconds: 1 }) as unknown as Epoch;

/** Builds an ISO timestamp spaced by 1 s per index for log ordering tests. */
export const logTime = (i: number) => `2026-11-12T10:${String(Math.floor(i / 60)).padStart(2, '0')}:${String(i % 60).padStart(2, '0')}Z`;

/** Sets up fake timers + saved `hub` with a customizable `LiveRun` fake `Api` and `mount()` helper. */
export async function setupLiveRun(runId = 'run_7d1e', scenario: 'normal' | 'cloud-upload' = 'normal') {
  saveHub();
  vi.useFakeTimers();
  const snapshot = await new MockApi(scenario, 0).run(runId);
  let handlers: RunEventHandlers = {};
  const setFake = (overrides: Partial<Api> = {}) => {
    const base: Partial<Api> = {
      mock: false,
      run: () => Promise.resolve({ ...snapshot, status: 'running', step: 2 }),
      runMetrics: () => Promise.resolve<RunMetrics>({ steps: [], epochs: [] }),
      runLogs: () => Promise.resolve<RunLogs>({ lines: [] }),
      runEvents: (_id, h) => { handlers = h; return () => {}; },
      ...overrides,
    };
    hub.api = base as Api;
    hub.mode = 'live';
  };
  setFake();
  const mount = (idFn: () => string | null = () => runId, opts?: ConstructorParameters<typeof LiveRun>[1]) => {
    let live!: LiveRun;
    const stop = root(() => { live = new LiveRun(idFn, opts); });
    flush();
    return { live, stop };
  };
  return { snapshot, get handlers() { return handlers; }, setFake, mount };
}
