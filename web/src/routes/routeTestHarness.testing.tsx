// Shared throw-safe LIFO test harness, DOM/router/media/hub stubs, and helpers for top-level `src/routes/*.test.tsx` tests.
/// <reference types="node" />
import { readFileSync } from 'node:fs';
import { resolve } from 'node:path';
import { createRoot, flush, tick } from 'fw';
import { expect, vi } from 'vitest';
import { hub, type Api } from '$lib/api/index';
import { MockApi, type Scenario } from '$lib/api/mock';
import type { Run } from '$lib/api/types';
import { prefs, THEMES_KEY } from '$lib/prefs';
import { parse, router, type Route } from '$lib/router';
import { buildPaletteItems } from '$lib/shell/commandPalette/providers';
import { pageCommandList } from '$lib/shell/pageCommands';
import { watched } from '$lib/shell/runList';
import { gChord } from '$lib/shell/shortcuts';
import { revokePendingBlobUrls } from '$lib/tableExport';
import { forgetRows } from '$lib/ui/rowNav';
import { toast } from '$lib/ui/toast';
import { render, type Rendered } from '../../framework/testing';
import RunNew from './RunNew';

const HUB_KEYS = ['api', 'mode', 'reason', 'version', 'features', 'serverMock', 'demoError', 'demoSlow', 'epoch'] as const;
const PREF_KEYS = ['darkTheme', 'lightTheme', 'theme', 'serverUrl', 'units', 'sidebarCollapsed', 'labelAgent', 'lossSmoothing', 'lossScale'] as const;
type CustomTheme = (typeof prefs.customThemes)[number];

interface SavedState {
  hub: Record<(typeof HUB_KEYS)[number], unknown>;
  prefs: Record<(typeof PREF_KEYS)[number], unknown>;
  customThemes: CustomTheme[];
  hash: string;
  route: Route;
  local: [string, string][];
  session: [string, string][];
}

const cleanups: (() => void)[] = [];
const viewUnmounts: (() => void)[] = [];
let saved: SavedState | null = null;
let baseCssLoaded = false;

const snapStorage = (s: Storage | undefined): [string, string][] =>
  !s ? [] : Array.from({ length: s.length }, (_, i) => s.key(i)).filter((k): k is string => k !== null).map((k) => [k, s.getItem(k)!]);

const restoreStorage = (s: Storage | undefined, entries: [string, string][]) => {
  if (!s) return;
  s.clear();
  for (const [k, v] of entries) s.setItem(k, v);
};

const sameThemes = (cur: readonly CustomTheme[], base: readonly CustomTheme[]): boolean =>
  cur.length === base.length && cur.every((t, i) => t === base[i] || JSON.stringify(t) === JSON.stringify(base[i]));

function restoreCustomThemes(baseline: readonly CustomTheme[]): void {
  if (!prefs.themesUnsaved && sameThemes(prefs.customThemes, baseline)) return;
  const baselineIds = new Set(baseline.map((t) => t.id));
  for (const t of [...prefs.customThemes]) {
    if (!baselineIds.has(t.id)) prefs.removeTheme(t.id);
  }
  if (prefs.themesUnsaved) prefs.removeTheme('\0');
  if (!sameThemes(prefs.customThemes, baseline) && typeof localStorage !== 'undefined') {
    if (baseline.length) localStorage.setItem(THEMES_KEY, JSON.stringify(baseline));
    else localStorage.removeItem(THEMES_KEY);
    window.dispatchEvent(new StorageEvent('storage', { key: THEMES_KEY }));
  }
}

/** Captures mutable singleton state (`hub`, `prefs`, custom themes, `router`, hash, storage) once per test for LIFO restoration. */
export function saveRouteState(): void {
  if (saved) return;
  saved = {
    hub: Object.fromEntries(HUB_KEYS.map((k) => [k, hub[k]])) as SavedState['hub'],
    prefs: Object.fromEntries(PREF_KEYS.map((k) => [k, prefs[k]])) as SavedState['prefs'],
    customThemes: prefs.customThemes.length ? (JSON.parse(JSON.stringify(prefs.customThemes)) as CustomTheme[]) : [],
    hash: location.hash,
    route: router.route,
    local: snapStorage(typeof localStorage !== 'undefined' ? localStorage : undefined),
    session: snapStorage(typeof sessionStorage !== 'undefined' ? sessionStorage : undefined),
  };
}

/** Registers a cleanup callback executed in strict LIFO order during `teardownRoute()`. */
export const onTeardown = (fn: () => void): void => void cleanups.push(fn);

function createRunner() {
  let firstErr: unknown;
  let hasErr = false;
  return {
    run(fn: () => void) {
      try { fn(); } catch (err) { if (!hasErr) { firstErr = err; hasErr = true; } }
    },
    rethrow() {
      if (hasErr) throw firstErr;
    },
  };
}

const cancelHappyDomAsync = () =>
  void (window as unknown as { happyDOM?: { cancelAsync?: () => Promise<void> } }).happyDOM?.cancelAsync?.();

function drainSubcaseCleanup(run: (fn: () => void) => void): void {
  while (viewUnmounts.length) run(viewUnmounts.pop()!);
  run(() => vi.restoreAllMocks());
  run(() => vi.unstubAllGlobals());
  while (cleanups.length) run(cleanups.pop()!);
  run(revokePendingBlobUrls);
  run(() => vi.useRealTimers());
  for (const t of [...toast.items]) run(() => toast.dismiss(t.id));
  run(() => toast.hold(false));
}

/** Unmounts all currently mounted views (and removes harness-created hosts) without resetting timers or mocks. */
export function unmountViews(): void {
  const { run, rethrow } = createRunner();
  while (viewUnmounts.length) run(viewUnmounts.pop()!);
  rethrow();
}

/**
 * Between sub-cases inside one test:
 * 1. Drain `viewUnmounts` while mocks/globals/descriptors/timers are still active.
 * 2. `vi.restoreAllMocks()` -> `vi.unstubAllGlobals()` before descriptor restores.
 * 3. Drain `cleanups` in LIFO order (already-unmounted views are no-ops; `stubDescriptor` restores run cleanly).
 * 4. `revokePendingBlobUrls()` -> `vi.useRealTimers()`.
 * 5. Dismiss all toasts before `toast.hold(false)`.
 * 6. `hub.disconnect()` -> `happyDOM.cancelAsync()`.
 */
export function resetSubcase(): void {
  const { run, rethrow } = createRunner();
  drainSubcaseCleanup(run);
  run(() => hub.disconnect());
  run(cancelHappyDomAsync);
  rethrow();
}

/**
 * Throw-safe LIFO teardown:
 * 1. Drain `viewUnmounts` while mocks/globals/descriptors/timers are still active.
 * 2. `vi.restoreAllMocks()` -> `vi.unstubAllGlobals()` before descriptor restores.
 * 3. Drain `cleanups` in LIFO order (non-owned hosts removed, `stubDescriptor`/listeners restored).
 * 4. `revokePendingBlobUrls()` -> `vi.useRealTimers()`.
 * 5. Dismiss all toasts BEFORE `toast.hold(false)`.
 * 6. `hub.disconnect()` and independently restore saved `hub`, custom themes + `prefs`, storage, `location.hash`, happyDOM async tasks, `router.route`, and shell singletons.
 */
export function teardownRoute(): void {
  const { run, rethrow } = createRunner();
  drainSubcaseCleanup(run);
  const s = saved;
  saved = null;
  run(() => hub.disconnect());
  if (s) {
    run(() => { for (const k of HUB_KEYS) (hub as unknown as Record<string, unknown>)[k] = s.hub[k]; });
    run(() => restoreCustomThemes(s.customThemes));
    run(() => {
      for (const k of PREF_KEYS) {
        if (k === 'darkTheme' || k === 'lightTheme') {
          if (prefs[k] !== s.prefs[k]) prefs.useTheme(s.prefs[k] as string);
        } else {
          (prefs as unknown as Record<string, unknown>)[k] = s.prefs[k];
        }
      }
    });
    run(() => restoreStorage(typeof localStorage !== 'undefined' ? localStorage : undefined, s.local));
    run(() => restoreStorage(typeof sessionStorage !== 'undefined' ? sessionStorage : undefined, s.session));
    run(() => {
      if (location.hash !== s.hash) {
        history.replaceState(history.state, '', s.hash || `${location.pathname}${location.search}`);
      }
    });
  }
  run(cancelHappyDomAsync);
  if (s) {
    run(() => { router.route = s.route; });
  }
  run(() => {
    watched.runs = undefined;
    watched.since = null;
    watched.source = undefined;
  });
  run(() => { pageCommandList.items = []; });
  run(() => { gChord.set(false); });
  run(() => { forgetRows(); });
  rethrow();
}

/** Replaces an own property descriptor on `obj` and restores the exact original descriptor in LIFO teardown. */
export function stubDescriptor<T extends object, K extends keyof T>(obj: T, key: K, desc: PropertyDescriptor): void {
  const prev = Object.getOwnPropertyDescriptor(obj, key);
  Object.defineProperty(obj, key, { ...desc, configurable: true });
  onTeardown(() => (prev ? Object.defineProperty(obj, key, prev) : Reflect.deleteProperty(obj, key)));
}

/** Polyfills `HTMLDialogElement.prototype.{showModal,close}` and `Element.prototype.scrollIntoView` when absent, restored on teardown. */
export function stubDialogEnv(): void {
  if (!HTMLDialogElement.prototype.showModal) stubDescriptor(HTMLDialogElement.prototype, 'showModal', { value(this: HTMLDialogElement) { this.open = true; }, writable: true });
  if (!HTMLDialogElement.prototype.close) stubDescriptor(HTMLDialogElement.prototype, 'close', { value(this: HTMLDialogElement) { this.open = false; this.dispatchEvent(new Event('close')); }, writable: true });
  if (!Element.prototype.scrollIntoView) stubDescriptor(Element.prototype, 'scrollIntoView', { value() {}, writable: true });
}

/** Patches `HTMLSelectElement.prototype.querySelector(':checked')` for happy-dom, restored on teardown. */
function stubSelectChecked(): void {
  const orig = HTMLSelectElement.prototype.querySelector;
  stubDescriptor(HTMLSelectElement.prototype, 'querySelector', {
    value(this: HTMLSelectElement, sel: string) { return sel === ':checked' ? (this.options[this.selectedIndex] ?? null) : orig.call(this, sel); },
    writable: true,
  });
}

/** Stubs `navigator.clipboard.writeText` and restores the exact descriptor on teardown. */
export function stubClipboard(impl: (text: string) => Promise<void> = async () => {}) {
  const writeText = vi.fn(impl);
  stubDescriptor(navigator, 'clipboard', { value: { writeText }, writable: true });
  return writeText;
}

/** Stubs `window.matchMedia` with reactive query matching and change notifications, restored on teardown. */
export function stubMatchMedia(initial: boolean | ((query: string) => boolean) = false) {
  let matcher = typeof initial === 'function' ? initial : (q: string) => (q.includes('max-width: 767px') ? initial : false);
  const listeners = new Set<() => void>();
  stubDescriptor(window, 'matchMedia', {
    value: (query: string) => ({
      get matches() { return matcher(query); },
      media: query,
      addEventListener(_: string, fn: () => void) { listeners.add(fn); },
      removeEventListener(_: string, fn: () => void) { listeners.delete(fn); },
    }) as unknown as MediaQueryList,
    writable: true,
  });
  const notify = () => { for (const fn of [...listeners]) fn(); flush(); };
  return {
    notify,
    setMatcher(next: (query: string) => boolean) { matcher = next; notify(); },
    setPhone(phone: boolean) { matcher = (q) => (q.includes('max-width: 767px') ? phone : false); notify(); },
  };
}

/** Stubs `globalThis.ResizeObserver` with manual callback control, restored on teardown. */
export function stubResizeObserver() {
  const callbacks = new Set<ResizeObserverCallback>();
  const disconnect = vi.fn();
  class FakeRO {
    #cb: ResizeObserverCallback;
    constructor(cb: ResizeObserverCallback) { this.#cb = cb; }
    observe() { callbacks.add(this.#cb); }
    unobserve() {}
    disconnect = () => { callbacks.delete(this.#cb); disconnect(); };
  }
  stubDescriptor(globalThis, 'ResizeObserver', { value: FakeRO, writable: true });
  return { callbacks, disconnect, trigger: () => { for (const cb of [...callbacks]) cb([], {} as ResizeObserver); } };
}

/** Stubs `requestAnimationFrame` and `cancelAnimationFrame` with manual frame stepping. */
export function stubAnimationFrames() {
  let frames = new Map<number, FrameRequestCallback>();
  let nextId = 0;
  const raf = vi.spyOn(globalThis, 'requestAnimationFrame').mockImplementation((cb) => (frames.set(++nextId, cb), nextId));
  const caf = vi.spyOn(globalThis, 'cancelAnimationFrame').mockImplementation((id) => void frames.delete(id));
  onTeardown(() => frames.clear());
  return {
    raf,
    caf,
    size: () => frames.size,
    runFrames(ts = performance.now()) {
      const due = [...frames.values()];
      frames = new Map();
      for (const cb of due) cb(ts);
    },
  };
}

/** Sets happy-dom viewport width (and invalidates style cache) and restores prior width on teardown. */
export function setViewportWidth(width: number, height = 900): void {
  const [prevW, prevH] = [window.innerWidth, window.innerHeight];
  const hd = (window as unknown as { happyDOM: { setViewport(v: { width: number; height?: number }): void } }).happyDOM;
  hd.setViewport({ width, height });
  document.body.dataset.width = String(width);
  onTeardown(() => { hd.setViewport({ width: prevW, height: prevH }); delete document.body.dataset.width; });
}

/** Appends a fresh host element to `parent` and registers removal BEFORE any `render()` call. */
export function hostEl<K extends keyof HTMLElementTagNameMap = 'div'>(tag: K = 'div' as K, parent: Node = document.body): HTMLElementTagNameMap[K] {
  const el = document.createElement(tag);
  parent.appendChild(el);
  onTeardown(() => el.remove());
  return el;
}

/** Mounts a view into a fresh host (host removal registered BEFORE `render()`; view unmounted and owned host removed on unmount/teardown). */
export function mountView(code: () => JSX.Element, opts: { flush?: boolean; target?: HTMLElement } = {}): { target: HTMLElement; view: Rendered; unmount(): void } {
  saveRouteState();
  const owned = !opts.target;
  const host = opts.target ?? hostEl('div');
  const view = render(code, host);
  let alive = true;
  const unmount = () => {
    if (!alive) return;
    alive = false;
    try {
      view.unmount();
    } finally {
      if (owned) host.remove();
    }
  };
  viewUnmounts.push(unmount);
  onTeardown(unmount);
  if (opts.flush !== false) flush();
  return { target: host, view, unmount };
}

/** Runs `fn` inside a reactive root with idempotent dispose auto-registered on teardown. */
export function mountRoot(fn: () => void): () => void {
  saveRouteState();
  let alive = true;
  const dispose = createRoot((d) => (fn(), d));
  const stop = () => { if (alive) { alive = false; dispose(); } };
  viewUnmounts.push(stop);
  onTeardown(stop);
  return stop;
}

/** Installs a `MockApi` (or custom `Api`) onto `hub` with saved state for automatic LIFO restoration. */
export function setupHub(apiOrScenario: Scenario | Api = 'normal', opts: { mode?: 'mock' | 'live'; features?: readonly string[] | null; bumpEpoch?: boolean } = {}): MockApi {
  saveRouteState();
  const api = typeof apiOrScenario === 'string' ? new MockApi(apiOrScenario, 0) : apiOrScenario;
  hub.api = api;
  hub.mode = opts.mode ?? 'mock';
  if (opts.features !== undefined) hub.features = opts.features;
  if (opts.bumpEpoch) hub.epoch++;
  return api as MockApi;
}

/** Syncs URL hash + `router.route` and mounts a route view factory into a throw-safe host. */
export function openRoute(
  path: string,
  code: () => JSX.Element,
  opts: { api?: Scenario | Api; mode?: 'mock' | 'live'; features?: readonly string[] | null; bumpEpoch?: boolean; syncHistory?: boolean; flush?: boolean; replace?: boolean } = {},
) {
  saveRouteState();
  if (opts.replace !== false) unmountViews();
  let api: MockApi;
  if (opts.api !== undefined) {
    api = setupHub(opts.api, { mode: opts.mode, features: opts.features, bumpEpoch: opts.bumpEpoch });
  } else {
    if (opts.mode !== undefined) hub.mode = opts.mode;
    if (opts.features !== undefined) hub.features = opts.features;
    if (opts.bumpEpoch) hub.epoch++;
    api = hub.api as MockApi;
  }
  const hash = path.startsWith('#') ? path : `#${path}`;
  if (opts.syncHistory !== false) history.replaceState(history.state, '', hash);
  router.route = parse(hash);
  return { ...mountView(code, { flush: opts.flush }), api };
}

/** Mounts `<RunNew />` with clean draft storage, `:checked` polyfill, stubbed `imageUrl`, and optional readiness waits. */
export async function openRunNew(opts: { query?: string; scenario?: Scenario; api?: MockApi; waitFor?: 'name' | 'dataset' | 'none'; clearSession?: boolean; stubRouterGo?: boolean } = {}) {
  saveRouteState();
  unmountViews();
  stubSelectChecked();
  stubDialogEnv();
  if (opts.clearSession) sessionStorage.clear();
  const api = opts.api ?? new MockApi(opts.scenario ?? 'normal', 0);
  api.imageUrl = async () => 'data:,';
  setupHub(api);
  if (opts.stubRouterGo) vi.spyOn(router, 'go').mockImplementation(() => {});
  const res = openRoute(`/runs/new${opts.query ?? ''}`, () => <RunNew />, { syncHistory: false, replace: false });
  if (opts.waitFor === 'dataset') {
    await until(() => (res.target.querySelector<HTMLInputElement>('input#name')?.value ? true : null), 'the run name');
    await until(() => res.target.querySelector('input[name="dataset"]:checked'), 'the dataset');
  } else if (opts.waitFor !== 'none') {
    await until(() => res.target.querySelector('select#device option[value="gpu:0"]'), 'the device list');
    await until(() => (res.target.querySelector<HTMLInputElement>('input#name')?.value ? true : null), 'the run name');
  }
  return { ...res, api };
}

/** Polls `get()` while flushing reactive updates until truthy. */
export async function until<T>(get: () => T | null | undefined | false, what = 'condition', timeout = 4000): Promise<T> {
  let v: T | null | undefined | false = undefined;
  await vi.waitFor(() => {
    flush();
    v = get();
    if (!v) throw new Error(`still waiting for ${what}`);
  }, { timeout, interval: 10 });
  return v as T;
}

/** Creates an externally resolvable/rejectable deferred promise. */
export function deferred<T = void>() {
  let resolve!: (v: T) => void;
  let reject!: (e: unknown) => void;
  const promise = new Promise<T>((res, rej) => ((resolve = res), (reject = rej)));
  return { promise, resolve, reject };
}

/** Drains `n` microtask turns and flushes reactive updates synchronously. */
export async function flushMicro(n = 4): Promise<void> { for (let i = 0; i < n; i++) await Promise.resolve(); flush(); }
/** Yields `rounds` macrotasks (`setTimeout(0)`) and flushes reactive updates synchronously. */
export async function settle(rounds = 1): Promise<void> { for (let i = 0; i < rounds; i++) { await new Promise((r) => setTimeout(r, 0)); flush(); } }
/** Advances fake timers by `ms` and drains microtasks + reactive flushes. */
export async function tickFake(ms = 0): Promise<void> {
  await vi.advanceTimersByTimeAsync(ms);
  for (let i = 0; i < 6; i++) {
    await vi.advanceTimersByTimeAsync(0);
    flush();
  }
}
/** Awaits one `requestAnimationFrame` turn and flushes reactive updates synchronously. */
export async function nextFrame(): Promise<void> { await new Promise((r) => requestAnimationFrame(r)); flush(); }

export const textOf = (el: Element | null | undefined): string => el?.textContent?.replace(/\s+/g, ' ').trim() ?? '';
export const q = <T extends Element = HTMLElement>(sel: string, root: ParentNode = document) => root.querySelector<T>(sel);
export const qa = <T extends Element = HTMLElement>(sel: string, root: ParentNode = document) => [...root.querySelectorAll<T>(sel)];
export const findByText = <T extends HTMLElement = HTMLButtonElement>(root: ParentNode, match: string | RegExp, sel = 'button'): T | undefined =>
  qa<T>(sel, root).find((el) => (typeof match === 'string' ? textOf(el) === match : match.test(textOf(el))));
export function btn<T extends HTMLElement = HTMLButtonElement>(root: ParentNode, match: string | RegExp, sel = 'button'): T {
  const found = findByText<T>(root, match, sel);
  if (!found) throw new Error(`Control ${String(match)} not found (${sel}) among [${qa(sel, root).map(textOf).join(', ')}]`);
  return found;
}
export const click = (el: HTMLElement): void => { el.click(); flush(); };
export function typeIn<T extends HTMLInputElement | HTMLTextAreaElement>(el: T, value: string | number): T {
  el.value = String(value);
  el.dispatchEvent(new Event('input', { bubbles: true }));
  flush();
  return el;
}
export function chooseOpt(sel: HTMLSelectElement, value: string): HTMLSelectElement {
  const opt = sel.querySelector<HTMLOptionElement>(`option[value="${CSS.escape(value)}"]`);
  if (opt) opt.selected = true;
  else sel.value = value;
  sel.dispatchEvent(new Event('change', { bubbles: true }));
  flush();
  return sel;
}
export function fireKey(el: EventTarget, key: string, init: KeyboardEventInit = {}): KeyboardEvent {
  const e = new KeyboardEvent('keydown', { key, bubbles: true, cancelable: true, ...init });
  el.dispatchEvent(e);
  return e;
}
export function pressKey(el: EventTarget, key: string, init: KeyboardEventInit = {}): KeyboardEvent {
  const e = fireKey(el, key, init);
  flush();
  return e;
}
export async function submitForm(root: ParentNode): Promise<void> {
  root.querySelector('form')!.dispatchEvent(new Event('submit', { cancelable: true, bubbles: true }));
  await tick();
}

export const readSource = (relPath: string): string => readFileSync(resolve(process.cwd(), relPath), 'utf8');
export function loadBaseCss(): void {
  if (baseCssLoaded) return;
  baseCssLoaded = true;
  const style = document.createElement('style');
  style.textContent = readSource('src/lib/design/base.css');
  document.head.appendChild(style);
}
export const idleRuns = async (api = new MockApi('normal', 0)): Promise<Run[]> =>
  (await api.runs()).map((r) => (r.status === 'running' || r.status === 'stopping' || r.status === 'queued' ? { ...r, status: 'completed', queue_position: null } : r));
export const paletteItems = (over: Partial<Parameters<typeof buildPaletteItems>[0]> = {}) =>
  buildPaletteItems({ pageCommands: [], runs: [], datasets: [], models: [], benches: [], benchesOk: true, labelJobs: [], loops: [], cloud: false, lacksLabel: false, touchOnly: false, onshortcuts: () => {}, ...over });
export const HEALTH = { status: 'ok', version: '0.1.0', api: 'v1', mock: false } as const;

export function expectDisabledToolbar(root: ParentNode): void {
  const bar = root.querySelector('.list-toolbar')!;
  expect(bar.querySelector<HTMLInputElement>('.lt-search input')!.disabled).toBe(true);
  const radios = qa<HTMLButtonElement>('.lt-filter [role=radio]', bar);
  expect(radios.length).toBeGreaterThan(0);
  expect(radios.every((r) => r.disabled)).toBe(true);
  expect(bar.querySelectorAll('.lt-filter .meta').length).toBe(0);
}
export function tableColumns(table: HTMLTableElement) {
  const shown = (el: Element) => getComputedStyle(el).display !== 'none';
  const span = (el: Element) => Number(el.getAttribute('colspan') ?? 1);
  return {
    head: qa('thead th', table).filter(shown).reduce((a, th) => a + span(th), 0),
    rows: qa('tbody tr', table).map((tr) => [...tr.children]).filter((cells) => cells.every((td) => span(td) === 1)).map((cells) => cells.filter(shown).length),
  };
}
export const looseHeaders = (table: HTMLTableElement) =>
  qa<HTMLElement>('thead th', table).filter((th) => !th.classList.contains('check') && !th.classList.contains('rest') && !th.style.width).map((th) => th.textContent?.trim());
