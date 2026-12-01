// Shared DOM harness, interaction helpers, download/clipboard mocks, and fixture builders for Dataset(s) tests.
import { flush as flushSync, type Component } from 'fw';
import { createComponent } from 'fw/internal';
import { afterEach, beforeEach, vi } from 'vitest';
import { render, type Rendered } from '../../../framework/testing';
import type { Api } from '$lib/api/client';
import { hub } from '$lib/api/index';
import { MockApi, type Scenario } from '$lib/api/mock';
import type { Dataset, DatasetImage, DatasetImagesQuery, DatasetStats } from '$lib/api/types';
import { revokePendingBlobUrls } from '$lib/tableExport';
import { toast } from '$lib/ui/toast';
import { PAGE } from './pager';

export interface DatasetDomEnv {
  readonly target: HTMLElement;
  readonly api: MockApi;
  onCleanup(fn: () => void): void;
  mount(view: () => JSX.Element): Rendered;
  open<P extends object>(comp: Component<P>, props?: P): Rendered;
  unmount(): void;
}

export const clearToasts = () => {
  for (const t of [...toast.items]) toast.dismiss(t.id);
  toast.hold(false);
};

function shimProto<T extends object, K extends keyof T>(obj: T, key: K, impl: T[K]): (() => void) | undefined {
  if (obj[key] != null) return undefined;
  const prev = Object.getOwnPropertyDescriptor(obj, key);
  Object.defineProperty(obj, key, { value: impl, configurable: true, writable: true });
  return () => (prev ? Object.defineProperty(obj, key, prev) : Reflect.deleteProperty(obj, key));
}

/** Installs per-test MockApi, DOM container, dialog/matchMedia shims, and throw-safe LIFO teardown. */
export function useDatasetDom(opts: { scenario?: Scenario; latency?: number } = {}): DatasetDomEnv {
  let target!: HTMLElement;
  let api!: MockApi;
  let view: Rendered | undefined;
  let cleanups: Array<() => void> = [];
  let restores: Array<() => void> = [];

  const unmount = () => {
    const prev = view;
    view = undefined;
    prev?.unmount();
  };

  beforeEach(() => {
    api = new MockApi(opts.scenario ?? 'normal', opts.latency ?? 0);
    hub.api = api;
    hub.mode = 'mock';
    hub.features = null;
    clearToasts();
    cleanups = [];
    restores = [
      shimProto(HTMLDialogElement.prototype, 'showModal', function (this: HTMLDialogElement) { this.open = true; }),
      shimProto(HTMLDialogElement.prototype, 'close', function (this: HTMLDialogElement) { this.open = false; }),
      shimProto(window, 'matchMedia', (() => ({ matches: false, addEventListener() {}, removeEventListener() {} })) as unknown as typeof window.matchMedia),
      shimProto(Element.prototype, 'scrollIntoView', () => {}),
    ].filter((r): r is () => void => !!r);
    target = document.body.appendChild(document.createElement('div'));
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
    run(() => target?.remove());
    run(() => {
      hub.features = null;
      clearToasts();
    });
    run(revokePendingBlobUrls);
    run(() => vi.unstubAllGlobals());
    run(() => vi.restoreAllMocks());
    while (restores.length) run(restores.pop()!);
    if (hasErr) throw firstErr;
  });

  const env: DatasetDomEnv = {
    get target() { return target; },
    get api() { return api; },
    onCleanup: (fn) => void cleanups.push(fn),
    mount(fn) {
      unmount();
      view = render(fn, target);
      flushSync();
      return view;
    },
    open: <P extends object>(comp: Component<P>, props = {} as P) => env.mount(() => createComponent(comp, props)),
    unmount,
  };
  return env;
}

export const q = <T extends Element = HTMLElement>(sel: string, root: ParentNode = document) => root.querySelector<T>(sel)!;
export const qa = <T extends Element = HTMLElement>(sel: string, root: ParentNode = document) => [...root.querySelectorAll<T>(sel)];
export const click = (el: HTMLElement) => (el.click(), flushSync());
export const typeInput = (el: HTMLInputElement | HTMLTextAreaElement, value: string) => {
  el.value = value;
  el.dispatchEvent(new Event('input', { bubbles: true }));
  flushSync();
  return el;
};
export const submitForm = (form: HTMLFormElement = q<HTMLFormElement>('form')) => {
  form.dispatchEvent(new Event('submit', { cancelable: true, bubbles: true }));
  flushSync();
};
export const pressKey = (target: EventTarget, key: string, opts: KeyboardEventInit = {}) => {
  const ev = new KeyboardEvent('keydown', { key, bubbles: true, cancelable: true, ...opts });
  target.dispatchEvent(ev);
  flushSync();
  return ev;
};
const matchEl = (sel: string, match: string | RegExp, root: ParentNode = document) =>
  qa<HTMLButtonElement>(sel, root).find((el) => {
    const t = el.textContent?.replace(/\s+/g, ' ').trim() ?? '';
    return typeof match === 'string' ? t === match : match.test(t);
  });
export const button = (match: string | RegExp, root?: ParentNode) => matchEl('button', match, root);
export const radio = (match: string | RegExp, root?: ParentNode) => matchEl('[role="radio"]', match, root);

export async function until<T>(get: () => T | null | undefined | false, what: string, timeout = 3000): Promise<T> {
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

export const stubClientSize = (w: number, h: number) => {
  vi.spyOn(HTMLElement.prototype, 'clientWidth', 'get').mockReturnValue(w);
  vi.spyOn(HTMLElement.prototype, 'clientHeight', 'get').mockReturnValue(h);
};

/** Captures Blob downloads via strict exact URL lookup and revokes pending object URLs on cleanup. */
export function captureDownloads(env?: DatasetDomEnv) {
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
  return { raw, createSpy, revokeSpy, clickSpy, cleanup };
}

export function stubClipboard(env: DatasetDomEnv) {
  const prev = Object.getOwnPropertyDescriptor(navigator, 'clipboard');
  const writeText = vi.fn(async () => {});
  Object.defineProperty(navigator, 'clipboard', { value: { writeText }, configurable: true });
  env.onCleanup(() => (prev ? Object.defineProperty(navigator, 'clipboard', prev) : Reflect.deleteProperty(navigator, 'clipboard')));
  return writeText;
}

export const makeDataset = (over: Partial<Dataset> = {}): Dataset => ({
  id: 'ds_test', name: 'test-ds', path: '/data/test-ds', format: 'yolo',
  classes: ['bolt', 'nut', 'washer'], created: '2026-11-01T00:00:00Z',
  splits: { train: 800, val: 150, test: 50 }, ...over,
});

export const makeStats = (over: Partial<DatasetStats> = {}): DatasetStats => ({
  boxes: 3000, empty_images: 0, broken_labels: 0, class_counts: [1100, 1000, 900],
  box_size_hist: { edges: [0, 0.05, 0.2, 1], counts: [50, 950, 2000] },
  boxes_per_image_hist: { edges: [0, 1, 2, 4], counts: [0, 400, 600] }, ...over,
});

export const makeImg = (idx: number, prefix = 'img'): DatasetImage => ({
  id: `${prefix}_${idx}`, file: `${prefix}_${idx}.jpg`, split: 'train', width: 640, height: 480, boxes: [],
});

export function makePagedApi(
  opts: { total?: number; prefix?: () => string; filePrefix?: () => string; onRead?: (q: DatasetImagesQuery) => void | Promise<void>; onImageUrl?: (id: string) => void } = {},
): Api {
  const total = opts.total ?? 1000;
  return {
    datasetImages: async (_id: string, q: DatasetImagesQuery) => {
      await opts.onRead?.(q);
      const off = q.offset ?? 0;
      const end = Math.min(total, off + (q.limit ?? PAGE));
      const idPre = opts.prefix?.() ?? 'img';
      const filePre = opts.filePrefix?.() ?? idPre;
      return {
        total,
        images: Array.from({ length: Math.max(0, end - off) }, (_, k) => ({
          ...makeImg(off + k, idPre),
          file: `${filePre}_${off + k}.jpg`,
        })),
      };
    },
    imageUrl: async (_ds: string, id: string) => {
      opts.onImageUrl?.(id);
      return `data:image/png;base64,${id}`;
    },
  } as unknown as Api;
}
