// Shared throw-safe LIFO test harness, DOM/router/media/hub stubs, and helpers for `src/routes/**/*.test.tsx` tests.
/// <reference types="node" />
import { readFileSync } from 'node:fs';
import { resolve } from 'node:path';
import { flush, tick, type Component } from 'fw';
import { createComponent } from 'fw/internal';
import { afterEach, beforeEach, expect, vi } from 'vitest';
import { hub, type Api } from '$lib/api/index';
import { MockApi, type Scenario } from '$lib/api/mock';
import type { Run } from '$lib/api/types';
import { resetWasmProbe } from '$lib/inference/browser';
import { prefs, THEMES_KEY } from '$lib/prefs';
import { parse, router, type Route } from '$lib/router';
import { buildPaletteItems } from '$lib/shell/commandPalette/providers';
import { pageCommandList } from '$lib/shell/pageCommands';
import { watched } from '$lib/shell/runList';
import { gChord } from '$lib/shell/shortcuts';
import { revokePendingBlobUrls } from '$lib/tableExport';
import { forgetRows } from '$lib/ui/rowNav';
import { toast } from '$lib/ui/toast';
import { createTestScope, deferred as makeDeferred, type Rendered } from '../../framework/testing';
import RunNew from './RunNew';

export { fireKey, pressKey } from '../../framework/testing';

const HUB_KEYS = ['api', 'mode', 'reason', 'version', 'features', 'serverMock', 'demoError', 'demoSlow', 'epoch'] as const;
const PREF_KEYS = ['darkTheme', 'lightTheme', 'theme', 'serverUrl', 'units', 'sidebarCollapsed', 'labelAgent', 'lossSmoothing', 'lossScale'] as const;
type CustomTheme = (typeof prefs.customThemes)[number];
interface SavedState {
  hub: Record<(typeof HUB_KEYS)[number], unknown>; prefs: Record<(typeof PREF_KEYS)[number], unknown>;
  customThemes: CustomTheme[]; hash: string; route: Route; local: [string, string][]; session: [string, string][];
}

// A route change disposes views while leaving the current subcase's DOM stubs in place.
const views = createTestScope(), subcase = createTestScope();
let saved: SavedState | null = null, baseCssLoaded = false;

const snapStorage = (s?: Storage): [string, string][] =>
  (!s ? [] : Array.from({ length: s.length }, (_, i) => s.key(i)).filter((k): k is string => k !== null).map((k) => [k, s.getItem(k)!]));
const restoreStorage = (s: Storage | undefined, entries: [string, string][]) => { if (!s) return; s.clear(); for (const [k, v] of entries) s.setItem(k, v); };
const sameThemes = (cur: readonly CustomTheme[], base: readonly CustomTheme[]) =>
  cur.length === base.length && cur.every((t, i) => t === base[i] || JSON.stringify(t) === JSON.stringify(base[i]));

function restoreCustomThemes(baseline: readonly CustomTheme[]): void {
  if (!prefs.themesUnsaved && sameThemes(prefs.customThemes, baseline)) return;
  const ids = new Set(baseline.map((t) => t.id));
  for (const t of [...prefs.customThemes]) if (!ids.has(t.id)) prefs.removeTheme(t.id);
  if (prefs.themesUnsaved) prefs.removeTheme('\0');
  if (!sameThemes(prefs.customThemes, baseline) && typeof localStorage !== 'undefined') {
    if (baseline.length) localStorage.setItem(THEMES_KEY, JSON.stringify(baseline)); else localStorage.removeItem(THEMES_KEY);
    window.dispatchEvent(new StorageEvent('storage', { key: THEMES_KEY }));
  }
}

export function saveRouteState(): void {
  if (saved) return;
  saved = {
    hub: Object.fromEntries(HUB_KEYS.map((k) => [k, hub[k]])) as SavedState['hub'],
    prefs: Object.fromEntries(PREF_KEYS.map((k) => [k, prefs[k]])) as SavedState['prefs'],
    customThemes: prefs.customThemes.length ? (JSON.parse(JSON.stringify(prefs.customThemes)) as CustomTheme[]) : [],
    hash: location.hash, route: router.route,
    local: snapStorage(typeof localStorage !== 'undefined' ? localStorage : undefined),
    session: snapStorage(typeof sessionStorage !== 'undefined' ? sessionStorage : undefined),
  };
}

export const clearToasts = (): void => { for (const t of [...toast.items]) toast.dismiss(t.id); toast.hold(false); };
export const onTeardown = (fn: () => void): void => void subcase.defer(fn);
export const unmountViews = views.reset;
const cancelHappyDomAsync = () => void (window as unknown as { happyDOM?: { cancelAsync?: () => Promise<void> } }).happyDOM?.cancelAsync?.().catch(() => {});

function runCleanup(fn: (run: (step: () => void) => void) => void): void {
  let firstErr: unknown, hasErr = false;
  const run = (step: () => void) => { try { step(); } catch (err) { if (!hasErr) { firstErr = err; hasErr = true; } } };
  run(views.reset); run(() => vi.restoreAllMocks()); run(() => vi.unstubAllGlobals());
  run(() => { activeWasmFallback = null; }); run(resetWasmProbe);
  run(subcase.reset); run(revokePendingBlobUrls); run(() => vi.useRealTimers());
  for (const t of [...toast.items]) run(() => toast.dismiss(t.id));
  run(() => toast.hold(false));
  fn(run);
  if (hasErr) throw firstErr;
}

export const resetSubcase = () => runCleanup((run) => { run(() => hub.disconnect()); run(cancelHappyDomAsync); });

export function teardownRoute(): void {
  runCleanup((run) => {
    const s = saved; saved = null;
    run(() => hub.disconnect());
    if (s) {
      run(() => { for (const k of HUB_KEYS) (hub as unknown as Record<string, unknown>)[k] = s.hub[k]; });
      run(() => restoreCustomThemes(s.customThemes));
      run(() => {
        for (const k of PREF_KEYS) {
          if (k === 'darkTheme' || k === 'lightTheme') { if (prefs[k] !== s.prefs[k]) prefs.useTheme(s.prefs[k] as string); }
          else (prefs as unknown as Record<string, unknown>)[k] = s.prefs[k];
        }
      });
      run(() => restoreStorage(typeof localStorage !== 'undefined' ? localStorage : undefined, s.local));
      run(() => restoreStorage(typeof sessionStorage !== 'undefined' ? sessionStorage : undefined, s.session));
      run(() => { if (location.hash !== s.hash) history.replaceState(history.state, '', s.hash || `${location.pathname}${location.search}`); });
    }
    run(cancelHappyDomAsync);
    if (s) run(() => { router.route = s.route; });
    run(() => { watched.runs = undefined; watched.since = null; watched.source = undefined; });
    run(() => { pageCommandList.items = []; }); run(() => { gChord.set(false); }); run(() => { forgetRows(); });
  });
}

export const stubDescriptor = <T extends object, K extends keyof T>(obj: T, key: K, desc: PropertyDescriptor) =>
  subcase.stubProp(obj, key, { ...desc, configurable: true });
export const stubDialogEnv = () => subcase.stubDialog({ dispatchClose: true, scrollIntoView: true });

function stubSelectChecked(): void {
  const orig = HTMLSelectElement.prototype.querySelector;
  stubDescriptor(HTMLSelectElement.prototype, 'querySelector', {
    value(this: HTMLSelectElement, sel: string) { return sel === ':checked' ? (this.options[this.selectedIndex] ?? null) : orig.call(this, sel); },
    writable: true,
  });
}

export function stubClipboard(impl: (text: string) => Promise<void> = async () => {}) {
  const writeText = vi.fn(impl);
  stubDescriptor(navigator, 'clipboard', { value: { writeText }, writable: true });
  return writeText;
}

export function stubClientSize(w: number, h?: number): void {
  stubDescriptor(HTMLElement.prototype, 'clientWidth', { get: () => w });
  if (h !== undefined) stubDescriptor(HTMLElement.prototype, 'clientHeight', { get: () => h });
}

export async function withClientWidth<T>(width: number, fn: () => T | Promise<T>): Promise<T> {
  const spy = vi.spyOn(HTMLElement.prototype, 'clientWidth', 'get').mockReturnValue(width);
  try { return await fn(); } finally { spy.mockRestore(); }
}

export function captureDownloads(prefix = 'blob:test/', opts: { strictDownload?: boolean; start?: number } = {}) {
  const blobs = new Map<string, Blob>(), createdUrls: string[] = [], revokedUrls: string[] = [];
  const raw: Array<{ filename: string; href: string; type: string; blob: Blob }> = [];
  const createSpy = vi.spyOn(URL, 'createObjectURL').mockImplementation((b) => {
    const url = `${prefix}${createdUrls.length + (opts.start ?? 0)}`;
    createdUrls.push(url); if (b instanceof Blob) blobs.set(url, b); return url;
  });
  const revokeSpy = vi.spyOn(URL, 'revokeObjectURL').mockImplementation((u) => void revokedUrls.push(u));
  const clickSpy = vi.spyOn(HTMLAnchorElement.prototype, 'click').mockImplementation(function (this: HTMLAnchorElement) {
    const href = this.getAttribute('href') ?? this.href ?? '', blob = blobs.get(href);
    if (!blob) { if (opts.strictDownload && this.hasAttribute('download')) throw new Error(`Unexpected <a download> click with uncaptured href: ${href}`); return; }
    raw.push({ filename: this.download, href, type: blob.type, blob });
  });
  const cleanup = () => { try { revokePendingBlobUrls(); } finally { createSpy.mockRestore(); revokeSpy.mockRestore(); clickSpy.mockRestore(); } };
  onTeardown(cleanup);
  return {
    raw, createdUrls, revokedUrls, createSpy, revokeSpy, clickSpy, cleanup,
    read: () => Promise.all(raw.map(async (r) => ({ filename: r.filename, type: r.type, text: await r.blob.text() }))),
    async textOf(filename: string): Promise<string> {
      const c = raw.find((x) => x.filename === filename);
      if (!c) throw new Error(`Download "${filename}" not found among [${raw.map((x) => x.filename).join(', ')}]`);
      return c.blob.text();
    },
  };
}

export function stubMatchMedia(initial: boolean | ((query: string) => boolean) = false) {
  let matcher = typeof initial === 'function' ? initial : (q: string) => (q.includes('max-width: 767px') ? initial : false);
  const listeners = new Set<() => void>();
  stubDescriptor(window, 'matchMedia', {
    value: (query: string) => ({
      get matches() { return matcher(query); }, media: query,
      addEventListener: (_: string, fn: () => void) => listeners.add(fn),
      removeEventListener: (_: string, fn: () => void) => listeners.delete(fn),
    }) as unknown as MediaQueryList, writable: true,
  });
  const notify = () => { for (const fn of [...listeners]) fn(); flush(); };
  return {
    notify,
    setMatcher: (next: (query: string) => boolean) => { matcher = next; notify(); },
    setPhone: (phone: boolean) => { matcher = (q) => (q.includes('max-width: 767px') ? phone : false); notify(); },
  };
}

export function stubResizeObserver() {
  const callbacks = new Set<ResizeObserverCallback>(), disconnect = vi.fn();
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

export function stubAnimationFrames() {
  let frames = new Map<number, FrameRequestCallback>(), nextId = 0;
  const raf = vi.spyOn(globalThis, 'requestAnimationFrame').mockImplementation((cb) => (frames.set(++nextId, cb), nextId));
  const caf = vi.spyOn(globalThis, 'cancelAnimationFrame').mockImplementation((id) => void frames.delete(id));
  onTeardown(() => frames.clear());
  return { raf, caf, size: () => frames.size, runFrames(ts = performance.now()) { const due = [...frames.values()]; frames = new Map(); for (const cb of due) cb(ts); } };
}

export function setViewportWidth(width: number, height = 900): void {
  const [prevW, prevH] = [window.innerWidth, window.innerHeight];
  const hd = (window as unknown as { happyDOM: { setViewport(v: { width: number; height?: number }): void } }).happyDOM;
  hd.setViewport({ width, height }); document.body.dataset.width = String(width);
  onTeardown(() => { hd.setViewport({ width: prevW, height: prevH }); delete document.body.dataset.width; });
}

export const hostEl = <K extends keyof HTMLElementTagNameMap = 'div'>(tag: K = 'div' as K, parent: Node = document.body) => subcase.hostEl(tag, parent);
export function mountView(code: () => JSX.Element, opts: { flush?: boolean; target?: HTMLElement } = {}): { target: HTMLElement; view: Rendered; unmount(): void } {
  saveRouteState();
  const mounted = views.mount(code, opts.target);
  if (opts.flush !== false) flush();
  return mounted;
}
export const mountRoot = (fn: () => void) => (saveRouteState(), views.root(() => fn()));

export function setupHub(apiOrScenario: Scenario | Api = 'normal', opts: { mode?: 'mock' | 'live'; features?: readonly string[] | null; bumpEpoch?: boolean } = {}): MockApi {
  saveRouteState();
  const api = typeof apiOrScenario === 'string' ? new MockApi(apiOrScenario, 0) : apiOrScenario;
  hub.api = api; hub.mode = opts.mode ?? 'mock';
  if (opts.features !== undefined) hub.features = opts.features;
  if (opts.bumpEpoch) hub.epoch++;
  return api as MockApi;
}

type MockOptions = { scenario?: Scenario; latency?: number; bumpEpoch?: boolean };

/** Give each test and reset subcase its own API and host. Remounts reuse the host. */
export function useRouteDom(opts: MockOptions, configure: (api: MockApi) => void) {
  let target: HTMLElement, api: MockApi;
  function init(next: MockOptions = {}) {
    api = setupHub(new MockApi(next.scenario ?? opts.scenario ?? 'normal', next.latency ?? opts.latency ?? 0), { features: null, bumpEpoch: opts.bumpEpoch });
    stubDialogEnv(); configure(api); target = hostEl();
  }
  beforeEach(() => init());
  afterEach(teardownRoute);
  const mount = (fn: () => JSX.Element) => (unmountViews(), mountView(fn, { target }).view);
  return {
    get target() { return target; }, get api() { return api; },
    setApi: (next: MockApi) => (api = next, hub.api = next, next),
    onCleanup: onTeardown, mount, unmount: unmountViews,
    open: <P extends object>(comp: Component<P>, props = {} as P) => mount(() => createComponent(comp, props)),
    resetSubcase: (next?: Scenario | Pick<MockOptions, 'scenario' | 'latency'>) => { resetSubcase(); init(typeof next === 'string' ? { scenario: next } : next); },
  };
}

// Keep the two optional module checks off happy-dom's localhost origin. Any
// fetch supplied by a test takes precedence, including a plain function.
const initialFetch = globalThis.fetch;
let activeWasmFallback: typeof fetch | null = null;
function stubWasmAssetChecks() {
  if (globalThis.fetch !== initialFetch || vi.isMockFunction(initialFetch)) return;
  const prefix = `${import.meta.env.BASE_URL}folo-wasm/folo_wasm`;
  const fallback: typeof fetch = (input, init) => {
    if (init?.method === 'HEAD' && (input === `${prefix}.js` || input === `${prefix}_bg.wasm`))
      return Promise.resolve(new Response(null, { status: 503 }));
    return initialFetch.call(globalThis, input, init);
  };
  activeWasmFallback = fallback;
  vi.stubGlobal('fetch', fallback);
}
function releaseWasmAssetChecks() {
  if (!activeWasmFallback) return;
  if (globalThis.fetch === activeWasmFallback) globalThis.fetch = initialFetch;
  activeWasmFallback = null;
}

export function openRoute(
  path: string, code: () => JSX.Element,
  opts: { api?: Scenario | Api; mode?: 'mock' | 'live'; features?: readonly string[] | null; bumpEpoch?: boolean; syncHistory?: boolean; flush?: boolean; replace?: boolean } = {},
) {
  saveRouteState();
  if (opts.replace !== false) unmountViews();
  const api = opts.api !== undefined
    ? setupHub(opts.api, { mode: opts.mode, features: opts.features, bumpEpoch: opts.bumpEpoch })
    : (opts.mode !== undefined && (hub.mode = opts.mode), opts.features !== undefined && (hub.features = opts.features), opts.bumpEpoch && hub.epoch++, hub.api as MockApi);
  setHashRoute(path, opts.syncHistory !== false);
  if (['playground', 'label-video', 'world'].includes(router.route.name)) stubWasmAssetChecks();
  else if (opts.replace !== false) releaseWasmAssetChecks();
  return { ...mountView(code, { flush: opts.flush }), api };
}

export async function openRunNew(opts: { query?: string; scenario?: Scenario; api?: MockApi; waitFor?: 'name' | 'dataset' | 'none'; clearSession?: boolean; stubRouterGo?: boolean } = {}) {
  saveRouteState(); unmountViews(); stubSelectChecked(); stubDialogEnv();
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

export async function until<T>(get: () => T | null | undefined | false, what = 'condition', timeout = 4000): Promise<T> {
  let v: T | null | undefined | false = undefined;
  await vi.waitFor(() => { flush(); v = get(); if (!v) throw new Error(`still waiting for ${what}`); }, { timeout, interval: 10 });
  return v as T;
}

/** Wait for the first matching button to exist and become enabled. */
export const enabledButton = (root: ParentNode, selector: string, what: string) =>
  until(() => { const b = root.querySelector<HTMLButtonElement>(selector); return b && !b.disabled ? b : null; }, what);
export const deferred = <T = void,>() => makeDeferred<T>();
export async function flushMicro(n = 4): Promise<void> { for (let i = 0; i < n; i++) await Promise.resolve(); flush(); }
export async function settle(rounds = 1): Promise<void> { for (let i = 0; i < rounds; i++) { await new Promise((r) => setTimeout(r, 0)); flush(); } }
export async function tickFake(ms = 0): Promise<void> {
  await vi.advanceTimersByTimeAsync(ms);
  for (let i = 0; i < 6; i++) { await vi.advanceTimersByTimeAsync(0); flush(); }
}
export const nextFrame = async () => { await new Promise((r) => requestAnimationFrame(r)); flush(); };

export const textOf = (el: Element | null | undefined): string => el?.textContent?.replace(/\s+/g, ' ').trim() ?? '';
export const text = (root: ParentNode = document): string => (root === document ? document.body.textContent : root.textContent) ?? '';
export const q = <T extends Element = HTMLElement>(sel: string, root: ParentNode = document) => root.querySelector<T>(sel);
export const qMust = <T extends Element = HTMLElement>(sel: string, root: ParentNode = document): T => root.querySelector<T>(sel)!;
export const qa = <T extends Element = HTMLElement>(sel: string, root: ParentNode = document) => [...root.querySelectorAll<T>(sel)];
export const inp = (sel: string, root: ParentNode = document): HTMLInputElement => qMust<HTMLInputElement>(sel, root);
export const sel = (selector: string, root: ParentNode = document): HTMLSelectElement => qMust<HTMLSelectElement>(selector, root);
export const dlg = (root: ParentNode = document) => root.querySelector<HTMLDialogElement>('dialog[open]')!;
export const submitBtn = (root: ParentNode = document) => root.querySelector<HTMLButtonElement>('dialog[open] button[type="submit"]')!;
export const why = (el: HTMLElement) => document.getElementById(el.getAttribute('aria-describedby') ?? '')?.textContent;
export const findByText = <T extends HTMLElement = HTMLButtonElement>(root: ParentNode, match: string | RegExp, sel = 'button'): T | undefined =>
  qa<T>(sel, root).find((el) => (typeof match === 'string' ? textOf(el) === match : match.test(textOf(el))));
export const button = (match: string | RegExp, root: ParentNode = document) => findByText(root, match, 'button');
export const radio = (match: string | RegExp, root: ParentNode = document) => findByText<HTMLButtonElement>(root, match, '[role="radio"]');
export function btn<T extends HTMLElement = HTMLButtonElement>(root: ParentNode, match: string | RegExp, sel = 'button'): T {
  const found = findByText<T>(root, match, sel);
  if (!found) throw new Error(`Control ${String(match)} not found (${sel}) among [${qa(sel, root).map(textOf).join(', ')}]`);
  return found;
}
export const click = (el: HTMLElement): void => { el.click(); flush(); };
export const clickBtn = (match: string | RegExp, root: ParentNode = document): void => click(button(match, root)!);
/** Update `router.route` (and optionally `location.hash`) to `path`. */
export function setHashRoute(path: string, syncHistory = true): void {
  const hash = path.startsWith('#') ? path : `#${path}`;
  if (syncHistory) history.replaceState(history.state, '', hash);
  router.route = parse(hash);
}
export const goRoute = (path: string): void => { setHashRoute(path, false); flush(); };
export const stubRouterGo = () => vi.spyOn(router, 'go').mockImplementation((path) => void (router.route = parse(`#${path}`)));
export function selectFiles(input: HTMLInputElement, files: File[]): void {
  Object.defineProperty(input, 'files', { value: files, configurable: true });
  input.dispatchEvent(new Event('change', { bubbles: true })); flush();
}
export function typeIn(el: HTMLInputElement | HTMLTextAreaElement, value: string | number): HTMLInputElement | HTMLTextAreaElement {
  el.value = String(value); el.dispatchEvent(new Event('input', { bubbles: true })); flush(); return el;
}
export function chooseOpt(sel: HTMLSelectElement, value: string): HTMLSelectElement {
  const opt = sel.querySelector<HTMLOptionElement>(`option[value="${CSS.escape(value)}"]`);
  if (opt) opt.selected = true; else sel.value = value;
  sel.dispatchEvent(new Event('change', { bubbles: true })); flush(); return sel;
}
export function submitFormSync(target: ParentNode = dlg() ?? document): void {
  (target instanceof HTMLFormElement ? target : qMust<HTMLFormElement>('form', target)).dispatchEvent(new Event('submit', { cancelable: true, bubbles: true }));
  flush();
}
export async function submitForm(root: ParentNode): Promise<void> {
  root.querySelector('form')!.dispatchEvent(new Event('submit', { cancelable: true, bubbles: true })); await tick();
}
export function hoverTooltip(el: Element, useFakeTimers = false): string {
  if (useFakeTimers) vi.useFakeTimers({ toFake: ['setTimeout', 'clearTimeout'] });
  try {
    el.dispatchEvent(new PointerEvent('pointerenter')); vi.advanceTimersByTime(500);
    const tip = document.getElementById('folo-tooltip')?.textContent ?? '';
    el.dispatchEvent(new PointerEvent('pointerleave')); vi.advanceTimersByTime(200);
    return tip;
  } finally { if (useFakeTimers) vi.useRealTimers(); }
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
  expect([radios.length > 0, radios.every((r) => r.disabled), bar.querySelectorAll('.lt-filter .meta').length]).toEqual([true, true, 0]);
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
