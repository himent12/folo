// Shared DOM harness, throw-safe LIFO teardown, download/clipboard/viewport stubs, and fixtures for Model(s) & Compare tests.
import { flush as flushSync } from 'fw';
import { afterEach, beforeEach, vi } from 'vitest';
import { render, type Rendered } from '../../../framework/testing';
import { hub } from '$lib/api/index';
import { MockApi, type Scenario } from '$lib/api/mock';
import type { Model } from '$lib/api/types';
import { revokePendingBlobUrls } from '$lib/tableExport';
import { toast } from '$lib/ui/toast';

export interface ModelDomEnv {
  readonly target: HTMLElement;
  readonly api: MockApi;
  onTeardown(fn: () => void): void;
  mount(fn: () => JSX.Element): Rendered;
  unmount(): void;
}

export const SYS = { cpu: { name: 'cpu', threads: 1, util: 0 }, memory: { used_bytes: 0, total_bytes: 1 }, gpus: [] };

export const makeModel = (over: Partial<Model> = {}): Model => ({
  id: 'm_x',
  name: 'shapes-n-best',
  arch: 'folo-n',
  imgsz: 640,
  classes: ['a'],
  params: 2_624_064,
  flops_g: 6.5,
  bytes: 5_400_000,
  created: '2026-11-01T00:00:00Z',
  run_id: null,
  metrics: null,
  ...over,
});

/** Marks a MockApi as a live server so export/download paths run instead of demo preview. */
export const asServer = (api: MockApi) => Object.defineProperty(api, 'mock', { value: false }) as MockApi;

export const clearToasts = () => {
  for (const t of [...toast.items]) toast.dismiss(t.id);
  toast.hold(false);
};

function stubDescriptorOn(cleanups: Array<() => void>, obj: object, key: PropertyKey, desc: PropertyDescriptor) {
  const prev = Object.getOwnPropertyDescriptor(obj, key);
  Object.defineProperty(obj, key, { configurable: true, ...desc });
  cleanups.push(() => (prev ? Object.defineProperty(obj, key, prev) : Reflect.deleteProperty(obj, key)));
}

/** Installs per-test MockApi, DOM host, dialog/scroll shims, and throw-safe LIFO teardown. */
export function useModelDom(opts: { scenario?: Scenario; latency?: number } = {}): ModelDomEnv {
  let target!: HTMLElement;
  let api!: MockApi;
  let view: Rendered | undefined;
  let cleanups: Array<() => void> = [];

  const unmount = () => {
    const prev = view;
    view = undefined;
    prev?.unmount();
  };

  beforeEach(() => {
    cleanups = [];
    const prevApi = hub.api;
    const prevMode = hub.mode;
    const prevEpoch = hub.epoch;
    api = new MockApi(opts.scenario ?? 'normal', opts.latency ?? 0);
    hub.api = api;
    hub.mode = 'mock';
    cleanups.push(() => {
      hub.api = prevApi;
      hub.mode = prevMode;
      hub.epoch = prevEpoch;
    });
    clearToasts();
    if (!HTMLDialogElement.prototype.showModal) {
      stubDescriptorOn(cleanups, HTMLDialogElement.prototype, 'showModal', {
        value(this: HTMLDialogElement) { this.open = true; },
        writable: true,
      });
    }
    if (!HTMLDialogElement.prototype.close) {
      stubDescriptorOn(cleanups, HTMLDialogElement.prototype, 'close', {
        value(this: HTMLDialogElement) { this.open = false; },
        writable: true,
      });
    }
    if (!Element.prototype.scrollIntoView) {
      stubDescriptorOn(cleanups, Element.prototype, 'scrollIntoView', { value: () => {}, writable: true });
    }
    target = document.body.appendChild(document.createElement('div'));
    cleanups.push(() => target.remove());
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
    run(unmount);
    while (cleanups.length) run(cleanups.pop()!);
    run(clearToasts);
    run(revokePendingBlobUrls);
    run(() => vi.useRealTimers());
    run(() => vi.unstubAllGlobals());
    run(() => vi.restoreAllMocks());
    if (hasErr) throw firstErr;
  });

  const env: ModelDomEnv = {
    get target() { return target; },
    get api() { return api; },
    onTeardown: (fn) => void cleanups.push(fn),
    mount(fn) {
      unmount();
      const next = render(fn, target);
      view = next;
      flushSync();
      return next;
    },
    unmount,
  };
  return env;
}

/** Replaces a property descriptor on `obj` and restores the exact original descriptor on teardown. */
export function stubDescriptor<T extends object, K extends keyof T>(env: ModelDomEnv, obj: T, key: K, desc: PropertyDescriptor) {
  const prev = Object.getOwnPropertyDescriptor(obj, key);
  Object.defineProperty(obj, key, { configurable: true, ...desc });
  env.onTeardown(() => (prev ? Object.defineProperty(obj, key, prev) : Reflect.deleteProperty(obj, key)));
}

/** Stubs `navigator.clipboard.writeText` and restores the exact original descriptor on teardown. */
export function stubClipboard(env: ModelDomEnv, impl: (text: string) => Promise<void> = async () => {}) {
  const writeText = vi.fn(impl);
  stubDescriptor(env, navigator, 'clipboard', { value: { writeText }, writable: true });
  return writeText;
}

/** Sets happy-dom viewport width and restores the previous width on teardown. */
export function setViewportWidth(env: ModelDomEnv, width: number) {
  const prev = window.innerWidth;
  const set = (w: number) => (window as unknown as { happyDOM: { setViewport(v: { width: number }): void } }).happyDOM.setViewport({ width: w });
  set(width);
  env.onTeardown(() => set(prev));
}

/** Stubs `window.matchMedia` using `matches(query)` and restores on teardown. */
export function stubMatchMedia(env: ModelDomEnv, matches: (q: string) => boolean) {
  stubDescriptor(env, window, 'matchMedia', {
    value: (q: string) => ({
      matches: matches(q),
      media: q,
      onchange: null,
      addListener() {},
      removeListener() {},
      addEventListener() {},
      removeEventListener() {},
      dispatchEvent: () => false,
    }),
    writable: true,
  });
}

/** Captures `<a download>` clicks with strict exact URL lookup and revokes pending blob URLs on teardown. */
export function captureDownloads(env: ModelDomEnv) {
  const blobs = new Map<string, Blob>();
  const files: Array<{ filename: string; blob: Blob }> = [];
  const revoked: string[] = [];
  const createSpy = vi.spyOn(URL, 'createObjectURL').mockImplementation((b) => {
    const url = `blob:test/${blobs.size + 1}`;
    blobs.set(url, b as Blob);
    return url;
  });
  const revokeSpy = vi.spyOn(URL, 'revokeObjectURL').mockImplementation((u) => void revoked.push(u));
  const clickSpy = vi.spyOn(HTMLAnchorElement.prototype, 'click').mockImplementation(function (this: HTMLAnchorElement) {
    if (!this.hasAttribute('download')) return;
    const href = this.getAttribute('href') ?? '';
    const blob = blobs.get(href);
    if (!blob) throw new Error(`Missing blob for download href: ${href}`);
    files.push({ filename: this.download, blob });
  });
  env.onTeardown(() => {
    try {
      revokePendingBlobUrls();
    } finally {
      createSpy.mockRestore();
      revokeSpy.mockRestore();
      clickSpy.mockRestore();
    }
  });
  return { files, revoked, createSpy, revokeSpy, clickSpy };
}

export async function until<T>(get: () => T | null | undefined | false, what = 'the condition', timeout = 4000): Promise<T> {
  let v: T | null | undefined | false;
  await vi.waitFor(() => {
    flushSync();
    v = get();
    if (!v) throw new Error(`still waiting for ${what}`);
  }, { timeout, interval: 10 });
  return v as T;
}

export function deferred<T = void>() {
  let resolve!: (v: T | PromiseLike<T>) => void;
  let reject!: (err: unknown) => void;
  const promise = new Promise<T>((res, rej) => ((resolve = res), (reject = rej)));
  return { promise, resolve, reject };
}

/** Advances fake timers by `ms` and drains microtasks + reactive flushes. */
export async function tickFake(ms = 0) {
  await vi.advanceTimersByTimeAsync(ms);
  for (let i = 0; i < 6; i++) {
    await vi.advanceTimersByTimeAsync(0);
    flushSync();
  }
}

export const q = <T extends Element = HTMLElement>(sel: string, root: ParentNode = document) => root.querySelector<T>(sel)!;
export const qa = <T extends Element = HTMLElement>(sel: string, root: ParentNode = document) => [...root.querySelectorAll<T>(sel)];
export const textOf = (sel: string, root: ParentNode = document) => root.querySelector(sel)?.textContent?.replace(/\s+/g, ' ').trim() ?? '';
export const click = (el: HTMLElement) => (el.click(), flushSync());
export const btn = (match: string | RegExp, root: ParentNode = document) =>
  qa<HTMLButtonElement>('button', root).find((b) => {
    const t = b.textContent?.replace(/\s+/g, ' ').trim() ?? '';
    return typeof match === 'string' ? t.startsWith(match) : match.test(t);
  });
export const radio = (label: string, root: ParentNode = document) =>
  qa<HTMLButtonElement>('[role="radio"]', root).find((b) => b.textContent?.trim() === label)!;
export const kvDd = (label: string, root: ParentNode) =>
  qa('#details .kv', root).find((kv) => kv.querySelector('dt')?.textContent === label)?.querySelector('dd');
export const pressKey = (target: EventTarget, key: string, opts: KeyboardEventInit = {}) => {
  const ev = new KeyboardEvent('keydown', { key, bubbles: true, cancelable: true, ...opts });
  target.dispatchEvent(ev);
  flushSync();
  return ev;
};
