// Shared test fixtures, mount helpers, DOM interaction helpers, and throw-safe LIFO teardown for New run tests.
import { flush, tick } from 'fw';
import { vi } from 'vitest';
import { hub } from '$lib/api/index';
import { MockApi, type Scenario } from '$lib/api/mock';
import type { Model, Run, TrainConfig } from '$lib/api/types';
import { parse, router } from '$lib/router';
import { toast } from '$lib/ui/toast';
import { render, type Rendered } from '../../../framework/testing';
import RunNew from '../RunNew';
import { DEFAULT_AUGMENT, type Draft } from './draft';
import { FIELD, type FormErrors } from './validation';

const cleanups: (() => void)[] = [];
const pendingBlobUrls = new Map<string, Blob>();

/** Registers a teardown callback executed in LIFO order by `teardownRunNew()`. */
export function onTeardown(fn: () => void) {
  cleanups.push(fn);
}

/** Revokes any tracked blob URLs created during a test and clears the map. */
export function revokePendingBlobUrls() {
  for (const url of [...pendingBlobUrls.keys()]) {
    try {
      URL.revokeObjectURL(url);
    } catch {
      // Ignore if URL API is absent.
    }
    pendingBlobUrls.delete(url);
  }
}

/** Throw-safe LIFO teardown: runs every registered cleanup, clears toasts/timers/mocks/storage, then rethrows first error. */
export function teardownRunNew() {
  let firstErr: unknown;
  const run = (fn: () => void) => {
    try {
      fn();
    } catch (err) {
      firstErr ??= err;
    }
  };
  while (cleanups.length) run(cleanups.pop()!);
  run(() => {
    toast.hold(false);
    for (const t of [...toast.items]) toast.dismiss(t.id);
  });
  run(revokePendingBlobUrls);
  run(() => vi.restoreAllMocks());
  run(() => vi.unstubAllGlobals());
  run(() => vi.useRealTimers());
  run(() => {
    if (typeof sessionStorage !== 'undefined') sessionStorage.clear();
  });
  if (firstErr !== undefined) throw firstErr;
}

/** Replaces a property descriptor on `obj` and restores the exact original descriptor in LIFO teardown. */
export function stubDescriptor<T extends object, K extends keyof T>(obj: T, key: K, desc: PropertyDescriptor) {
  const prev = Object.getOwnPropertyDescriptor(obj, key);
  Object.defineProperty(obj, key, { configurable: true, ...desc });
  onTeardown(() => {
    if (prev) Object.defineProperty(obj, key, prev);
    else delete (obj as Record<PropertyKey, unknown>)[key];
  });
}

/** Stubs `navigator.clipboard.writeText` and restores the original descriptor on teardown. */
export function stubClipboard(impl: (text: string) => Promise<void> = async () => {}) {
  const writeText = vi.fn(impl);
  stubDescriptor(navigator, 'clipboard', { value: { writeText }, writable: true });
  return writeText;
}

/** Captures `<a download>` clicks with strict blob-URL lookup and revokes leaked blob URLs on teardown. */
export function captureDownloads() {
  const files: { filename: string; blob: Blob }[] = [];
  let seq = 0;
  const origRevoke = URL.revokeObjectURL;
  const origClick = HTMLAnchorElement.prototype.click;
  stubDescriptor(URL, 'createObjectURL', {
    value: (blob: Blob) => {
      const url = `blob:test-${++seq}`;
      pendingBlobUrls.set(url, blob);
      return url;
    },
    writable: true,
  });
  stubDescriptor(URL, 'revokeObjectURL', {
    value: (url: string) => {
      pendingBlobUrls.delete(url);
      origRevoke?.call(URL, url);
    },
    writable: true,
  });
  stubDescriptor(HTMLAnchorElement.prototype, 'click', {
    value(this: HTMLAnchorElement) {
      if (this.hasAttribute('download')) {
        const blob = pendingBlobUrls.get(this.getAttribute('href') ?? '');
        if (!blob) throw new Error(`Missing blob for download href: ${this.getAttribute('href')}`);
        files.push({ filename: this.download, blob });
        return;
      }
      origClick.call(this);
    },
    writable: true,
  });
  return files;
}

/** Sets happy-dom viewport width and restores it automatically on teardown. */
export function setViewportWidth(width: number) {
  const prev = window.innerWidth;
  const set = (w: number) => (window as unknown as { happyDOM: { setViewport(v: { width: number }): void } }).happyDOM.setViewport({ width: w });
  set(width);
  onTeardown(() => set(prev));
}

function patchSelectChecked() {
  const orig = HTMLSelectElement.prototype.querySelector;
  stubDescriptor(HTMLSelectElement.prototype, 'querySelector', {
    value(this: HTMLSelectElement, sel: string) {
      return sel === ':checked' ? (this.options[this.selectedIndex] ?? null) : orig.call(this, sel);
    },
    writable: true,
  });
}

/** Polls a condition while flushing reactive updates until truthy. */
export async function until<T>(get: () => T | null | undefined | false, what = 'the condition'): Promise<T> {
  let v: T | null | undefined | false;
  await vi.waitFor(
    () => {
      flush();
      v = get();
      if (!v) throw new Error(`still waiting for ${what}`);
    },
    { timeout: 3000, interval: 10 },
  );
  return v as T;
}

/** Appends a fresh host `<div>` to `document.body` and removes it on teardown. */
export function mountHost(): HTMLElement {
  const host = document.createElement('div');
  document.body.appendChild(host);
  Element.prototype.scrollIntoView ??= () => {};
  onTeardown(() => host.remove());
  return host;
}

/** Renders a component into a fresh host `<div>` and unmounts + removes it on teardown. */
export function mountComponent(fn: () => JSX.Element): { target: HTMLElement; view: Rendered } {
  const target = mountHost();
  const view = render(fn, target);
  onTeardown(() => view.unmount());
  flush();
  return { target, view };
}

export interface MountRunNewOptions {
  scenario?: Scenario;
  query?: string;
  api?: MockApi;
  stubRouterGo?: boolean;
  waitFor?: 'dataset' | 'name' | 'none';
}

/** Mounts `<RunNew />` against a fresh `MockApi` (or supplied `api`) and waits until ready. */
export async function mountRunNew(opts: MountRunNewOptions = {}) {
  patchSelectChecked();
  const prevApi = hub.api;
  const prevMode = hub.mode;
  const api = opts.api ?? new MockApi(opts.scenario ?? 'normal', 0);
  api.imageUrl = async () => 'data:,';
  hub.api = api;
  hub.mode = 'mock';
  onTeardown(() => {
    hub.api = prevApi;
    hub.mode = prevMode;
  });
  if (opts.stubRouterGo) vi.spyOn(router, 'go').mockImplementation(() => {});
  router.route = parse(`#/runs/new${opts.query ?? ''}`);
  const { target, view } = mountComponent(() => RunNew());
  if (opts.waitFor !== 'none') {
    await until(() => target.querySelector('select#device option[value="gpu:0"]'), 'the device list');
    if (opts.waitFor === 'name') await until(() => (target.querySelector<HTMLInputElement>('input#name')?.value ? true : null), 'the run name');
    else await until(() => target.querySelector('input[name="dataset"]:checked'), 'the dataset');
  }
  return { api, target, view };
}

export function typeIn(root: ParentNode, sel: string, value: string | number, bubbles = true) {
  const el = root.querySelector<HTMLInputElement>(sel)!;
  el.value = String(value);
  el.dispatchEvent(new Event('input', { bubbles }));
  flush();
  return el;
}

export function chooseOpt(root: ParentNode, sel: string, value: string) {
  const el = root.querySelector<HTMLSelectElement>(sel)!;
  el.querySelector<HTMLOptionElement>(`option[value="${value}"]`)!.selected = true;
  el.dispatchEvent(new Event('change', { bubbles: true }));
  flush();
  return el;
}

export function pressKey(root: ParentNode, sel: string, key: string) {
  root.querySelector<HTMLElement>(sel)!.dispatchEvent(new KeyboardEvent('keydown', { key, bubbles: true }));
  flush();
}

export async function submitForm(root: ParentNode) {
  root.querySelector('form')!.dispatchEvent(new Event('submit', { cancelable: true, bubbles: true }));
  await tick();
}

export const cleanErrors = (): FormErrors => Object.fromEntries(Object.keys(FIELD).map((k) => [k, null])) as FormErrors;

export const makeDraft = (overrides: Partial<Draft> = {}): Draft => ({
  server: 'mock', query: '', datasetId: 'ds_1', arch: 'folo-s', epochs: 100, batch: '16', imgsz: '640',
  imgszChosen: false, device: 'auto', optimizer: 'auto', amp: false, e2e: false, lr0: 0.01, seed: '0',
  seedOver: false, weights: 'none', name: 'run-1', nameEdited: false, closeEdited: false, advancedOpen: false,
  augOpen: false, augment: { ...DEFAULT_AUGMENT, hsv: [...DEFAULT_AUGMENT.hsv] },
  cloud: { target: 'local', offerId: null, offerChosen: false, hours: null, hoursEdited: false },
  ...overrides,
});

export const makeTrainConfig = (overrides: Partial<TrainConfig> = {}): TrainConfig => ({
  name: 'run-alpha', dataset_id: 'ds_shapes', arch: 'folo-s', epochs: 100, batch: 16, imgsz: 640,
  device: 'auto', optimizer: 'auto', lr0: 0.01, weights: null, seed: 0,
  augment: { ...DEFAULT_AUGMENT, hsv: [...DEFAULT_AUGMENT.hsv] },
  ...overrides,
});

export const makeModel = (overrides: Partial<Model> = {}): Model => ({
  id: 'm_1', name: 'shapes-folo-s-best', arch: 'folo-s', imgsz: 640, classes: ['circle'],
  params: 7_179_024, flops_g: 18.2, bytes: 14_400_000, created: '2026-11-27T00:00:00Z', run_id: null, metrics: null,
  ...overrides,
});

export const makeRun = (overrides: Partial<Run> = {}, cfgOverrides: Partial<TrainConfig> = {}): Run => ({
  id: 'run_1', name: 'shapes-folo-s', status: 'completed', device: 'cpu', epoch: 1, epochs: 1, step: 1,
  steps_per_epoch: 1, eta_s: 0, model_id: null, created: '2026-11-27T00:00:00Z', started: '2026-11-27T00:00:01Z',
  finished: '2026-11-27T00:00:02Z', error: null, best: null,
  config: makeTrainConfig({ name: overrides.name ?? 'shapes-folo-s', ...cfgOverrides }),
  ...overrides,
});

export function memoryStorage() {
  const map = new Map<string, string>();
  let writes = 0;
  const storage = {
    get length() { return map.size; },
    clear: () => map.clear(),
    key: (i: number) => [...map.keys()][i] ?? null,
    getItem: (k: string) => map.get(k) ?? null,
    setItem: (k: string, v: string) => { writes++; map.set(k, v); },
    removeItem: (k: string) => void map.delete(k),
  } as Storage;
  return { storage, writes: () => writes, read: () => map.get('folo.runNew.draft') ?? null };
}

export const jsonResponse = (body: unknown, status = 200, headers: Record<string, string> = {}) =>
  new Response(JSON.stringify(body), { status, headers: { 'content-type': 'application/json', ...headers } });
