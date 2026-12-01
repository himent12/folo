// Dataset(s) test helpers built on the shared throw-safe LIFO `routeTestHarness`, plus fixtures and download mocks.
import { flush as flushSync, type Component } from 'fw';
import { createComponent } from 'fw/internal';
import { afterEach, beforeEach, vi } from 'vitest';
import type { Api } from '$lib/api/client';
import { MockApi, type Scenario } from '$lib/api/mock';
import type { Dataset, DatasetImage, DatasetImagesQuery, DatasetStats } from '$lib/api/types';
import { revokePendingBlobUrls } from '$lib/tableExport';
import { toast } from '$lib/ui/toast';
import {
  click, deferred, mountView, onTeardown, pressKey, qa, resetSubcase, setupHub,
  stubClipboard as stubClip, stubDialogEnv, stubMatchMedia, teardownRoute, typeIn, unmountViews, until,
} from '../routeTestHarness.testing';
import { PAGE } from './ImageGrid';

export { click, deferred, pressKey, qa, until };

export interface DatasetDomEnv {
  readonly target: HTMLElement;
  readonly api: MockApi;
  onCleanup(fn: () => void): void;
  mount(view: () => JSX.Element): void;
  open<P extends object>(comp: Component<P>, props?: P): void;
  unmount(): void;
  resetSubcase(opts?: { scenario?: Scenario; latency?: number }): void;
}

export const clearToasts = () => { for (const t of [...toast.items]) toast.dismiss(t.id); toast.hold(false); };

/** Installs per-test MockApi, DOM container, dialog/matchMedia shims, and throw-safe LIFO teardown via `routeTestHarness`. */
export function useDatasetDom(opts: { scenario?: Scenario; latency?: number } = {}): DatasetDomEnv {
  let target!: HTMLElement;
  let api!: MockApi;
  const init = (o?: { scenario?: Scenario; latency?: number }) => {
    stubDialogEnv();
    if (!window.matchMedia) stubMatchMedia(false);
    api = setupHub(new MockApi(o?.scenario ?? opts.scenario ?? 'normal', o?.latency ?? opts.latency ?? 0), { features: null });
    clearToasts();
    target = document.body.appendChild(document.createElement('div'));
    onTeardown(() => target.remove());
  };

  beforeEach(() => init());
  afterEach(() => teardownRoute());

  const env: DatasetDomEnv = {
    get target() { return target; },
    get api() { return api; },
    onCleanup: onTeardown,
    mount(fn) { unmountViews(); mountView(fn, { target }); },
    open: <P extends object>(comp: Component<P>, props = {} as P) => env.mount(() => createComponent(comp, props)),
    unmount: unmountViews,
    resetSubcase(nextOpts) { resetSubcase(); init(nextOpts); },
  };
  return env;
}

export const q = <T extends Element = HTMLElement>(sel: string, root: ParentNode = document) => root.querySelector<T>(sel)!;
export const typeInput = typeIn;
export const submitForm = (form: HTMLFormElement = q<HTMLFormElement>('form')) => {
  form.dispatchEvent(new Event('submit', { cancelable: true, bubbles: true }));
  flushSync();
};
const matchEl = (sel: string, match: string | RegExp, root: ParentNode = document) =>
  qa<HTMLButtonElement>(sel, root).find((el) => {
    const t = el.textContent?.replace(/\s+/g, ' ').trim() ?? '';
    return typeof match === 'string' ? t === match : match.test(t);
  });
export const button = (match: string | RegExp, root?: ParentNode) => matchEl('button', match, root);
export const radio = (match: string | RegExp, root?: ParentNode) => matchEl('[role="radio"]', match, root);

export const stubClientSize = (w: number, h: number) => {
  vi.spyOn(HTMLElement.prototype, 'clientWidth', 'get').mockReturnValue(w);
  vi.spyOn(HTMLElement.prototype, 'clientHeight', 'get').mockReturnValue(h);
};

/** Captures Blob downloads via strict exact URL lookup and revokes pending object URLs on cleanup. */
export function captureDownloads(env?: DatasetDomEnv) {
  const blobs = new Map<string, Blob>(), raw: Array<{ filename: string; type: string; blob: Blob }> = [];
  const createSpy = vi.spyOn(URL, 'createObjectURL').mockImplementation((b) => { const url = `blob:test/${blobs.size}`; blobs.set(url, b as Blob); return url; });
  const revokeSpy = vi.spyOn(URL, 'revokeObjectURL').mockImplementation(() => {});
  const clickSpy = vi.spyOn(HTMLAnchorElement.prototype, 'click').mockImplementation(function (this: HTMLAnchorElement) {
    const href = this.getAttribute('href') ?? '';
    const blob = blobs.get(href);
    if (!blob) {
      if (this.hasAttribute('download')) throw new Error(`Unexpected <a download> click with uncaptured href: ${href}`);
      return;
    }
    raw.push({ filename: this.download, type: blob.type, blob });
  });
  const cleanup = () => { try { revokePendingBlobUrls(); } finally { createSpy.mockRestore(); revokeSpy.mockRestore(); clickSpy.mockRestore(); } };
  env?.onCleanup(cleanup);
  return { raw, createSpy, revokeSpy, clickSpy, cleanup };
}

export const stubClipboard = (_env?: DatasetDomEnv) => stubClip();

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
      const off = q.offset ?? 0, end = Math.min(total, off + (q.limit ?? PAGE));
      const idPre = opts.prefix?.() ?? 'img', filePre = opts.filePrefix?.() ?? idPre;
      return { total, images: Array.from({ length: Math.max(0, end - off) }, (_, k) => ({ ...makeImg(off + k, idPre), file: `${filePre}_${off + k}.jpg` })) };
    },
    imageUrl: async (_ds: string, id: string) => { opts.onImageUrl?.(id); return `data:image/png;base64,${id}`; },
  } as unknown as Api;
}
