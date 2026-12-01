// Shared DOM harness, interaction helpers, and fixture builders for Studio Bench tests.
import { createRoot, flush as flushSync, signal, tick, type Component, type Signal } from 'fw';
import { createComponent } from 'fw/internal';
import { afterEach, beforeEach, expect, vi } from 'vitest';
import { render, type Rendered } from '../../../framework/testing';
import { hub } from '$lib/api/index';
import { MockApi, type Scenario } from '$lib/api/mock';
import type { Bench, BenchAccuracy, BenchEntry, BenchEntryImage, BenchImagePage, BenchResult, Model } from '$lib/api/types';
import { parse, router } from '$lib/router';
import { gChord } from '$lib/shell/shortcuts';
import { revokePendingBlobUrls } from '$lib/tableExport';
import { keyPrefs } from '$lib/ui/keyPrefs';
import { toast } from '$lib/ui/toast';
import { AgentChoice } from '../label/agentChoice';
import AddEntryDialog from './AddEntryDialog';
import NewLoopDialog from './NewLoopDialog';

export interface BenchDomEnv {
  readonly target: HTMLElement;
  onCleanup(fn: () => void): void;
  mount(view: () => JSX.Element): Rendered;
  open<P extends object>(comp: Component<P>, props?: P): Rendered;
  route<P extends object>(comp: Component<P>, path: string, props?: P): Rendered;
  page<P extends object>(comp: Component<P>, path: string, rounds?: number): Promise<Rendered>;
  unmount(): void;
}

function resetGlobals() {
  hub.features = null;
  keyPrefs.singleKeys = true;
  gChord.set(false);
  for (const t of [...toast.items]) toast.dismiss(t.id);
  toast.hold(false);
}

function shimDialogMethod(name: 'showModal' | 'close', impl: (this: HTMLDialogElement) => void): (() => void) | undefined {
  if (HTMLDialogElement.prototype[name] != null) return undefined;
  const prev = Object.getOwnPropertyDescriptor(HTMLDialogElement.prototype, name);
  HTMLDialogElement.prototype[name] = impl;
  return () => {
    if (prev) Object.defineProperty(HTMLDialogElement.prototype, name, prev);
    else Reflect.deleteProperty(HTMLDialogElement.prototype, name);
  };
}

/** Installs per-test MockApi, DOM container, dialog shims, and LIFO teardown hooks. */
export function useBenchDom(opts: { scenario?: Scenario; latency?: number } = {}): BenchDomEnv {
  let target!: HTMLElement;
  let view: Rendered | undefined;
  let cleanups: Array<() => void> = [];
  let dialogRestores: Array<() => void> = [];

  beforeEach(() => {
    hub.api = new MockApi(opts.scenario ?? 'normal', opts.latency ?? 0);
    hub.mode = 'mock';
    resetGlobals();
    cleanups = [];
    dialogRestores = [];
    target = document.createElement('div');
    document.body.appendChild(target);
    const restoreShowModal = shimDialogMethod('showModal', function (this: HTMLDialogElement) { this.open = true; });
    const restoreClose = shimDialogMethod('close', function (this: HTMLDialogElement) { this.open = false; });
    if (restoreShowModal) dialogRestores.push(restoreShowModal);
    if (restoreClose) dialogRestores.push(restoreClose);
  });

  afterEach(() => {
    let firstErr: unknown;
    let hasErr = false;
    const run = (fn: () => void) => {
      try {
        fn();
      } catch (err) {
        if (!hasErr) {
          firstErr = err;
          hasErr = true;
        }
      }
    };

    run(() => {
      const prev = view;
      view = undefined;
      prev?.unmount();
    });
    while (cleanups.length) {
      const fn = cleanups.pop()!;
      run(fn);
    }
    run(() => target?.remove());
    run(resetGlobals);
    run(revokePendingBlobUrls);
    run(() => vi.unstubAllGlobals());
    run(() => vi.restoreAllMocks());
    while (dialogRestores.length) {
      const fn = dialogRestores.pop()!;
      run(fn);
    }
    if (hasErr) throw firstErr;
  });

  const env: BenchDomEnv = {
    get target() { return target; },
    onCleanup: (fn) => void cleanups.push(fn),
    mount(fn) {
      const prev = view;
      view = undefined;
      prev?.unmount();
      view = render(fn, target);
      flushSync();
      return view;
    },
    open: <P extends object>(comp: Component<P>, props = {} as P) => env.mount(() => createComponent(comp, props)),
    route<P extends object>(comp: Component<P>, path: string, props = {} as P) {
      const hash = path.startsWith('#') ? path : `#${path}`;
      history.replaceState(history.state, '', hash);
      router.route = parse(hash);
      return env.open(comp, props);
    },
    async page<P extends object>(comp: Component<P>, path: string, rounds = 20) {
      const r = env.route(comp, path);
      await settle(rounds);
      return r;
    },
    unmount() {
      const prev = view;
      view = undefined;
      prev?.unmount();
    },
  };
  return env;
}

export const q = <T extends Element = HTMLElement>(sel: string, root: ParentNode = document) => root.querySelector<T>(sel)!;
export const qa = <T extends Element = HTMLElement>(sel: string, root: ParentNode = document) => [...root.querySelectorAll<T>(sel)];
export const dlg = (root: ParentNode = document) => root.querySelector<HTMLDialogElement>('dialog[open]')!;
export const text = (root: ParentNode = document) => (root === document ? document.body.textContent : root.textContent) ?? '';
export const why = (el: HTMLElement) => document.getElementById(el.getAttribute('aria-describedby') ?? '')?.textContent;
export const submitBtn = (root: ParentNode = document) => root.querySelector<HTMLButtonElement>('dialog[open] button[type="submit"]')!;

export async function settle(rounds = 12) {
  for (let i = 0; i < rounds; i++) {
    await new Promise((r) => setTimeout(r, 0));
    flushSync();
  }
}

export async function until<T>(get: () => T | null | undefined | false, what: string, timeout = 3000): Promise<T> {
  const end = performance.now() + timeout;
  for (;;) {
    flushSync();
    const v = get();
    if (v) return v;
    if (performance.now() > end) throw new Error(`still waiting for ${what}`);
    await new Promise((r) => setImmediate(r));
  }
}

export const waitUntil = until;

export function deferred<T = void>() {
  let resolve!: (v: T | PromiseLike<T>) => void;
  let reject!: (err: unknown) => void;
  const promise = new Promise<T>((res, rej) => ((resolve = res), (reject = rej)));
  return { promise, resolve, reject };
}

export function click(el: HTMLElement) {
  el.click();
  flushSync();
}

export function typeInput(el: HTMLInputElement | HTMLTextAreaElement, value: string) {
  el.value = value;
  el.dispatchEvent(new Event('input', { bubbles: true }));
  flushSync();
}

export function pickOption(sel: HTMLSelectElement, value: string) {
  const opt = sel.querySelector<HTMLOptionElement>(`option[value="${value}"]`);
  if (opt) opt.selected = true;
  else sel.value = value;
  sel.dispatchEvent(new Event('change', { bubbles: true }));
  flushSync();
}

export function pressKey(target: EventTarget, key: string, opts: KeyboardEventInit = {}) {
  const ev = new KeyboardEvent('keydown', { key, bubbles: true, cancelable: true, ...opts });
  target.dispatchEvent(ev);
  flushSync();
  return ev;
}

export function submitForm(root: ParentNode = dlg() ?? document) {
  q<HTMLFormElement>('form', root).dispatchEvent(new Event('submit', { cancelable: true, bubbles: true }));
  flushSync();
}

export const button = (match: string | RegExp, root: ParentNode = document) =>
  qa<HTMLButtonElement>('button', root).find((b) => {
    const t = b.textContent?.replace(/\s+/g, ' ').trim() ?? '';
    return typeof match === 'string' ? t === match : match.test(t);
  });

export const radio = (match: string | RegExp, root: ParentNode = document) =>
  qa<HTMLButtonElement>('[role="radio"]', root).find((r) => {
    const t = r.textContent?.trim() ?? '';
    return typeof match === 'string' ? t.includes(match) : match.test(t);
  });

export const clickBtn = (match: string | RegExp, root: ParentNode = document) => click(button(match, root)!);
export const clickRadio = (match: string | RegExp, root: ParentNode = document) => click(radio(match, root)!);
export const goRoute = (path: string) => {
  router.route = parse(path.startsWith('#') ? path : `#${path}`);
  flushSync();
};
export const stubRouterGo = () => vi.spyOn(router, 'go').mockImplementation((path) => void (router.route = parse(`#${path}`)));

export function selectFile(file: File, root: ParentNode = document) {
  const input = q<HTMLInputElement>('input[type="file"]', root);
  Object.defineProperty(input, 'files', { configurable: true, value: [file] });
  input.dispatchEvent(new Event('change', { bubbles: true }));
  flushSync();
}

export async function withWidth(fn: () => Promise<void>, width = 600) {
  const spy = vi.spyOn(HTMLElement.prototype, 'clientWidth', 'get').mockReturnValue(width);
  try {
    await fn();
  } finally {
    spy.mockRestore();
  }
}

export function stubClientSize(w: number, h: number) {
  vi.spyOn(HTMLElement.prototype, 'clientWidth', 'get').mockReturnValue(w);
  vi.spyOn(HTMLElement.prototype, 'clientHeight', 'get').mockReturnValue(h);
}

export function captureDownloads(env?: BenchDomEnv) {
  const blobs = new Map<string, Blob>();
  const raw: Array<{ filename: string; type: string; blob: Blob }> = [];
  const createSpy = vi.spyOn(URL, 'createObjectURL').mockImplementation((b) => {
    const url = `blob:test/${blobs.size}`;
    blobs.set(url, b as Blob);
    return url;
  });
  const revokeSpy = vi.spyOn(URL, 'revokeObjectURL').mockImplementation(() => {});
  const clickSpy = vi.spyOn(HTMLAnchorElement.prototype, 'click').mockImplementation(function (this: HTMLAnchorElement) {
    const blob = blobs.get(this.getAttribute('href') ?? '');
    if (blob) raw.push({ filename: this.download, type: blob.type, blob });
  });
  clickSpy.mockClear();
  const cleanup = () => {
    try {
      revokePendingBlobUrls();
    } finally {
      createSpy.mockRestore();
      revokeSpy.mockRestore();
      clickSpy.mockRestore();
    }
  };
  env?.onCleanup(cleanup);
  const read = () => Promise.all(raw.map(async (r) => ({ filename: r.filename, type: r.type, text: await r.blob.text() })));
  return { raw, click: clickSpy, read, cleanup };
}

export function stubClipboard(env: BenchDomEnv) {
  const prev = Object.getOwnPropertyDescriptor(navigator, 'clipboard');
  const written: string[] = [];
  const writeText = vi.fn(async (s: string) => void written.push(s));
  Object.defineProperty(navigator, 'clipboard', { value: { writeText }, configurable: true });
  env.onCleanup(() => (prev ? Object.defineProperty(navigator, 'clipboard', prev) : Reflect.deleteProperty(navigator, 'clipboard')));
  return { written, writeText };
}

export async function clickMenuItem(root: ParentNode, triggerLabel: string, itemLabel: string) {
  const trigger = q<HTMLButtonElement>(`button[aria-haspopup="menu"][aria-label="${triggerLabel}"]`, root);
  expect(trigger).not.toBeNull();
  click(trigger);
  await tick();
  const item = qa<HTMLElement>('[role="menuitem"]', root).find((el) => el.textContent?.trim() === itemLabel);
  expect(item).not.toBeUndefined();
  click(item!);
  await settle(4);
}

export function speakChart(root: string) {
  const svg = q<SVGElement>(`${root} svg[aria-roledescription=chart]`);
  expect(svg, root).not.toBeNull();
  return ['ArrowRight', 'ArrowRight', 'End'].map((key) => (pressKey(svg, key), svg.closest('.xy')!.querySelector('[aria-live]')!.textContent ?? ''));
}

export async function findBenchWithEntries(opts: { minDone?: number; needRunning?: boolean } = {}) {
  const minDone = opts.minDone ?? 2;
  for (const bench of await hub.api.benches()) {
    const all = await hub.api.benchEntries(bench.id);
    const done = all.filter((e) => e.status === 'done');
    const running = all.find((e) => e.status === 'running' || e.status === 'queued');
    if (done.length >= minDone && (!opts.needRunning || running)) return { benchId: bench.id, bench, done, running };
  }
  throw new Error(`no mock bench with >=${minDone} done entries`);
}

export async function findTeacherFixture(completeOnly = true) {
  const [benches, models, datasets, jobs] = await Promise.all([hub.api.benches(), hub.api.models(), hub.api.datasets(), hub.api.labelJobs()]);
  const modelIds = new Set(models.map((m) => m.id));
  for (const bench of benches) {
    const entries = await hub.api.benchEntries(bench.id);
    const hit = entries.find((e) => e.contestant.kind === 'model' && modelIds.has(e.contestant.model_id) && e.status === 'done' && (!completeOnly || !e.score?.partial) && e.fingerprint === bench.fingerprint);
    if (hit && hit.contestant.kind === 'model') {
      return { bench, entries, models, datasets, jobs, teacher: hit.contestant.model_id, entryId: hit.id, realRes: await hub.api.benchResult(bench.id, hit.id) };
    }
  }
  throw new Error('no mock bench with eligible teacher entry');
}

function bindSignals<T extends Record<string, unknown>>(base: T, bindings: Record<string, Signal<unknown>>) {
  const props = { ...base };
  for (const [k, sig] of Object.entries(bindings)) {
    Object.defineProperty(props, k, { enumerable: true, configurable: true, get: () => sig.get(), set: (v) => sig.set(v) });
  }
  return props;
}

export async function mountAddEntry(
  env: BenchDomEnv,
  opts: { kind?: 'model' | 'agent' | 'external'; benchId?: string; onlyModels?: (m: Model) => boolean; interceptBenchImages?: (id: string) => Promise<BenchImagePage>; settleAfter?: boolean } = {},
) {
  const benchId = opts.benchId ?? 'bn_3c90';
  const benchImages = hub.api.benchImages;
  if (vi.isMockFunction(benchImages)) benchImages.mockRestore();
  const [bench, allModels, agents, entries, catalog, imagesPage] = await Promise.all([
    hub.api.bench(benchId), hub.api.models(), hub.api.labelAgents(), hub.api.benchEntries(benchId), hub.api.benchCatalog(), hub.api.benchImages(benchId, { limit: 1000 }),
  ]);
  const models = opts.onlyModels ? allModels.filter(opts.onlyModels) : allModels;
  const validJson = JSON.stringify(imagesPage.images.map((i) => ({ image: i.id, boxes: i.boxes.map((b) => ({ ...b, score: 0.8 })) })));
  if (opts.interceptBenchImages) vi.spyOn(hub.api, 'benchImages').mockImplementation((id) => opts.interceptBenchImages!(id));
  let choice!: AgentChoice;
  env.onCleanup(createRoot((dispose) => ((choice = new AgentChoice(() => agents)), dispose)));
  const isOpen = signal(true);
  const kind = signal<'model' | 'agent' | 'external'>(opts.kind ?? 'model');
  const onstarted = vi.fn();
  env.open(
    AddEntryDialog,
    bindSignals(
      { bench, catalog, entries, models, modelsError: undefined, agents, agentsError: undefined, retryAgents: () => {}, choice, onstarted },
      { open: isOpen as Signal<unknown>, kind: kind as Signal<unknown> },
    ),
  );
  if (opts.settleAfter ?? true) await settle();
  return { isOpen, kind, onstarted, bench, imagesPage, validJson };
}

export async function mountNewLoop(env: BenchDomEnv, opts: { teacher?: string | null; benchId?: string; open?: boolean; settleAfter?: boolean } = {}) {
  const benchId = opts.benchId ?? 'bn_3c90';
  const [bench, models, datasets, jobs, entries] = await Promise.all([hub.api.bench(benchId), hub.api.models(), hub.api.datasets(), hub.api.labelJobs(), hub.api.benchEntries(benchId)]);
  const isOpen = signal(opts.open ?? true);
  const onstarted = vi.fn();
  env.open(NewLoopDialog, bindSignals({ bench, models, datasets, jobs, entries, teacher: opts.teacher ?? null, onstarted }, { open: isOpen as Signal<unknown> }));
  if (opts.settleAfter ?? true) await settle();
  return { isOpen, onstarted, bench, entries };
}

export async function remoteUpdateWeight(benchId: string, match: (condition: string) => boolean, weight: number, updateFn = hub.api.updateBench.bind(hub.api)) {
  const b = await hub.api.bench(benchId);
  await updateFn(benchId, { plan: { ...b.plan, conditions: b.plan.conditions.map((c) => (match(c.condition) ? { ...c, weight } : c)) } });
}

export function holdNextUpdateBench(afterWrite = false) {
  const real = hub.api.updateBench.bind(hub.api);
  const gate = deferred();
  vi.spyOn(hub.api, 'updateBench').mockImplementationOnce(async (id, req) => {
    if (!afterWrite) return await gate.promise, real(id, req);
    const out = await real(id, req);
    await gate.promise;
    return out;
  });
  return { release: gate.resolve, real };
}

export const makeBox = (cls: number, x1: number, y1: number, x2: number, y2: number, score?: number) =>
  ({ class: cls, x1, y1, x2, y2, ...(score === undefined ? {} : { score }) }) as BenchEntryImage['detections'][number];

export const makeEntryImage = (id: string, boxes: BenchEntryImage['image']['boxes'], detections: BenchEntryImage['detections'], missed: number, wrong: number, file = `${id}.jpg`): BenchEntryImage =>
  ({ image: { id, file, width: 200, height: 200, boxes }, detections, missed, wrong });

export const makeBenchFixture = (over: Partial<Bench> = {}): Bench =>
  ({ id: 'bn_test', name: 'Test bench', description: '', source: { kind: 'dataset', dataset_id: 'ds_1' }, source_name: 'ds', fingerprint: 'fp_1', images: 10, boxes: 20, classes: ['bolt', 'nut'], entries: 1, active: false, best: null, created: '2026-01-01T00:00:00Z', plan: { conditions: [] }, ...over }) as unknown as Bench;

export const makeEntryFixture = (over: Partial<BenchEntry> = {}): BenchEntry =>
  ({ id: 'be_test', name: 'folo-s', status: 'done', scored: true, images: 360, conditions: true, missing_classes: [], conditions_run: 12, score: { total: 60, partial: false, axes: [] }, contestant: { kind: 'model', model_id: 'm_1', arch: 'folo-s', params: 1e6, imgsz: 640 }, ...over }) as unknown as BenchEntry;

export const makeAccuracyFixture = (over: Partial<BenchAccuracy> = {}): BenchAccuracy =>
  ({ map50_95: 0.75, map50: 0.9, map75: 0.8, precision: 0.85, recall: 0.82, f1: 0.83, map_small: null, map_medium: 0.74, map_large: 0.78, ci95: [0.7, 0.8], best_conf: 0.25, per_class: [], ...over }) as unknown as BenchAccuracy;

export const makeResultFixture = (conditions: { condition: string; severities: number[] }[] = [], entry = makeEntryFixture()): BenchResult => ({
  entry,
  accuracy: makeAccuracyFixture(),
  localization: { mean_iou: 0.8, matches: 10, histogram: [0, 0, 0, 0, 0, 2, 3, 3, 2, 0] },
  robustness: { retention: 0.8, conditions: conditions.map((c) => ({ condition: c.condition, weight: 1, retention: 0.8, points: c.severities.map((s) => ({ severity: s, map50_95: 0.6, map50: 0.75, retention: 0.8 })) })) },
  calibration: null,
  self_labeling: { target_precision: 0.9, threshold: null, precision: 0.8, recall: 0.5, mean_iou: 0.75, labels_per_image: 1, labels: 10, readiness: 'not_ready', curve: [] },
});
