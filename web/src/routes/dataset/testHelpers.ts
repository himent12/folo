// Dataset(s) test helpers built on the shared throw-safe LIFO `routeTestHarness`, plus fixtures and download mocks.
import { flush as flushSync, type Component } from 'fw';
import { createComponent } from 'fw/internal';
import { afterEach, beforeEach } from 'vitest';
import type { Api } from '$lib/api/client';
import { MockApi, type Scenario } from '$lib/api/mock';
import type { Dataset, DatasetImage, DatasetImagesQuery, DatasetStats } from '$lib/api/types';
import { toast } from '$lib/ui/toast';
import {
  captureDownloads as baseCaptureDownloads, click, deferred, findByText, hostEl, mountView, onTeardown, pressKey, qa, resetSubcase,
  setupHub, stubClientSize, stubClipboard as stubClip, stubDialogEnv, stubMatchMedia, teardownRoute, typeIn, unmountViews, until,
} from '../routeTestHarness.testing';
import { PAGE } from './ImageGrid';

export { click, deferred, pressKey, qa, stubClientSize, typeIn as typeInput, until };

export interface DatasetDomEnv {
  readonly target: HTMLElement; readonly api: MockApi; onCleanup(fn: () => void): void;
  mount(view: () => JSX.Element): void; open<P extends object>(comp: Component<P>, props?: P): void;
  unmount(): void; resetSubcase(opts?: { scenario?: Scenario; latency?: number }): void;
}

export const clearToasts = () => { for (const t of [...toast.items]) toast.dismiss(t.id); toast.hold(false); };

export function useDatasetDom(opts: { scenario?: Scenario; latency?: number } = {}): DatasetDomEnv {
  let target!: HTMLElement, api!: MockApi;
  const init = (o?: { scenario?: Scenario; latency?: number }) => {
    stubDialogEnv();
    if (!window.matchMedia) stubMatchMedia(false);
    api = setupHub(new MockApi(o?.scenario ?? opts.scenario ?? 'normal', o?.latency ?? opts.latency ?? 0), { features: null });
    clearToasts();
    target = hostEl('div');
  };
  beforeEach(() => init());
  afterEach(teardownRoute);
  const env: DatasetDomEnv = {
    get target() { return target; }, get api() { return api; }, onCleanup: onTeardown,
    mount(fn) { unmountViews(); mountView(fn, { target }); },
    open: <P extends object>(comp: Component<P>, props = {} as P) => env.mount(() => createComponent(comp, props)),
    unmount: unmountViews, resetSubcase(nextOpts) { resetSubcase(); init(nextOpts); },
  };
  return env;
}

export const q = <T extends Element = HTMLElement>(sel: string, root: ParentNode = document) => root.querySelector<T>(sel)!;
export const submitForm = (form: HTMLFormElement = q<HTMLFormElement>('form')) => { form.dispatchEvent(new Event('submit', { cancelable: true, bubbles: true })); flushSync(); };
export const button = (match: string | RegExp, root: ParentNode = document) => findByText(root, match, 'button');
export const radio = (match: string | RegExp, root: ParentNode = document) => findByText(root, match, '[role="radio"]');
export const captureDownloads = (_env?: DatasetDomEnv) => baseCaptureDownloads('blob:test/', { strictDownload: true });
export const stubClipboard = (_env?: DatasetDomEnv) => stubClip();

export const makeDataset = (over: Partial<Dataset> = {}): Dataset => ({
  id: 'ds_test', name: 'test-ds', path: '/data/test-ds', format: 'yolo', classes: ['bolt', 'nut', 'washer'],
  created: '2026-11-01T00:00:00Z', splits: { train: 800, val: 150, test: 50 }, ...over,
});
export const makeStats = (over: Partial<DatasetStats> = {}): DatasetStats => ({
  boxes: 3000, empty_images: 0, broken_labels: 0, class_counts: [1100, 1000, 900],
  box_size_hist: { edges: [0, 0.05, 0.2, 1], counts: [50, 950, 2000] },
  boxes_per_image_hist: { edges: [0, 1, 2, 4], counts: [0, 400, 600] }, ...over,
});
export const makeImg = (idx: number, prefix = 'img'): DatasetImage => ({ id: `${prefix}_${idx}`, file: `${prefix}_${idx}.jpg`, split: 'train', width: 640, height: 480, boxes: [] });

export function makePagedApi(
  opts: { total?: number; prefix?: () => string; filePrefix?: () => string; onRead?: (q: DatasetImagesQuery) => void | Promise<void>; onImageUrl?: (id: string) => void } = {},
): Api {
  const total = opts.total ?? 1000;
  return {
    datasetImages: async (_id: string, q: DatasetImagesQuery) => {
      await opts.onRead?.(q);
      const off = q.offset ?? 0, end = Math.min(total, off + (q.limit ?? PAGE)), idPre = opts.prefix?.() ?? 'img', filePre = opts.filePrefix?.() ?? idPre;
      return { total, images: Array.from({ length: Math.max(0, end - off) }, (_, k) => ({ ...makeImg(off + k, idPre), file: `${filePre}_${off + k}.jpg` })) };
    },
    imageUrl: async (_ds: string, id: string) => { opts.onImageUrl?.(id); return `data:image/png;base64,${id}`; },
  } as unknown as Api;
}
