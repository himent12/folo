// Shared throw-safe DOM mount harness, fixtures, and strict assertion/mock helpers for `routes/run/` tests.
import { flush as flushSync } from 'fw';
import { vi } from 'vitest';
import { hub } from '$lib/api/index';
import { MockApi } from '$lib/api/mock';
import type { Dataset, Epoch, LogLine, Model, Run, RunCloud, Step, TrainConfig } from '$lib/api/types';
import { toast } from '$lib/ui/toast';
import { render, type Rendered } from '../../../framework/testing';

export const GiB = 2 ** 30;
export const SHORT_WARN =
  'this run takes only 125 optimizer steps (5 epochs × 25: 800 training images, batch 32); a detector trained from scratch usually needs a few hundred steps to learn anything, so expect an mAP near 0. Train for at least 8 epochs, add images, or start from pretrained weights';
export const WARMUP_WARN =
  "warmup takes 75 of the run's 125 optimizer steps, so the learning rate reaches lr0 only in the second half of the run; lower warmup_epochs (now 3) or train for more epochs";

/** Dismisses every active toast so no auto-dismiss timers leak across tests. */
export function clearToasts(): void {
  for (const t of [...toast.items]) toast.dismiss(t.id);
}

/** Normalizes collapsed whitespace from a DOM element's text content. */
export const normText = (el: Element | null | undefined): string => el?.textContent?.replace(/\s+/g, ' ').trim() ?? '';

/** Flushes reactive updates repeatedly until `get()` returns a truthy value. */
export async function until<T>(get: () => T | null | undefined | false, what = 'condition', opts = { timeout: 4000, interval: 10 }): Promise<T> {
  let v: T | null | undefined | false = undefined;
  await vi.waitFor(() => {
    flushSync();
    v = get();
    if (!v) throw new Error(`still waiting for ${what}`);
  }, opts);
  return v as T;
}

/** Updates a text/search input and flushes synchronous reactive updates. */
export function setInput(el: HTMLInputElement, value: string): void {
  el.value = value;
  el.dispatchEvent(new Event('input', { bubbles: true }));
  flushSync();
}

/** Strictly finds an interactive element by label/text or throws a clear error. */
export function findControl<T extends HTMLElement = HTMLButtonElement>(root: ParentNode, match: string | RegExp, selector = 'button, [role="radio"], [role="menuitem"]'): T {
  const els = [...root.querySelectorAll<T>(selector)];
  const found = els.find((el) => {
    const label = el.getAttribute('aria-label') ?? normText(el);
    return typeof match === 'string' ? label === match || normText(el) === match : match.test(label) || match.test(normText(el));
  });
  if (!found) throw new Error(`Control ${String(match)} not found among [${els.map((e) => e.getAttribute('aria-label') ?? normText(e)).join(', ')}]`);
  return found;
}

/** Installs a spy `navigator.clipboard.writeText` and returns the mock function. */
export function mockClipboard() {
  const writeText = vi.fn(async (_text: string) => {});
  Object.defineProperty(navigator, 'clipboard', { value: { writeText }, configurable: true });
  return writeText;
}

/** Spies on Blob object URLs and `<a download>` clicks with strict filename lookup. */
export function mockDownloads(prefix = 'blob:test/') {
  const created: Array<{ blob: Blob; url: string }> = [];
  const revoked: string[] = [];
  const clicked: Array<{ href: string; download: string }> = [];
  vi.spyOn(URL, 'createObjectURL').mockImplementation((b) => {
    const url = `${prefix}${created.length}`;
    created.push({ blob: b as Blob, url });
    return url;
  });
  vi.spyOn(URL, 'revokeObjectURL').mockImplementation((u) => revoked.push(u));
  vi.spyOn(HTMLAnchorElement.prototype, 'click').mockImplementation(function (this: HTMLAnchorElement) {
    clicked.push({ href: this.href, download: this.download });
  });
  return {
    created,
    revoked,
    clicked,
    async textOf(download: string): Promise<string> {
      const click = clicked.find((c) => c.download === download);
      if (!click) throw new Error(`Download "${download}" not found among [${clicked.map((c) => c.download).join(', ')}]`);
      const entry = created.find((c) => c.url === click.href);
      if (!entry) throw new Error(`Blob for "${download}" (${click.href}) not found`);
      return entry.blob.text();
    },
  };
}

/** Temporarily defines `HTMLElement.prototype.clientWidth` inside a throw-safe `try/finally`. */
export async function withClientWidth<T>(width: number, fn: () => T | Promise<T>): Promise<T> {
  const proto = Object.getOwnPropertyDescriptor(HTMLElement.prototype, 'clientWidth');
  Object.defineProperty(HTMLElement.prototype, 'clientWidth', { configurable: true, get: () => width });
  try {
    return await fn();
  } finally {
    if (proto) Object.defineProperty(HTMLElement.prototype, 'clientWidth', proto);
    else delete (HTMLElement.prototype as { clientWidth?: number }).clientWidth;
  }
}

/** Throw-safe DOM test harness tracking mounted views, target container, timers, toasts, and matchMedia. */
export function createDomEnv() {
  let target: HTMLElement | undefined;
  let realMatchMedia: typeof window.matchMedia | undefined;
  const views: Rendered[] = [];
  const unmountAll = () => {
    while (views.length) {
      try { views.pop()!.unmount(); } catch { /* always finish cleanup */ }
    }
  };
  return {
    get target(): HTMLElement {
      if (!target) throw new Error('DOM env not set up');
      return target;
    },
    setup(opts: { mock?: boolean; fakeTimers?: boolean; matchMedia?: boolean } = {}) {
      clearToasts();
      globalThis.ResizeObserver ??= class { observe() {} disconnect() {} } as unknown as typeof ResizeObserver;
      HTMLDialogElement.prototype.showModal ??= function (this: HTMLDialogElement) { this.open = true; };
      if (opts.fakeTimers) vi.useFakeTimers();
      if (opts.matchMedia) {
        realMatchMedia = window.matchMedia;
        window.matchMedia = ((q: string) => ({ matches: false, media: q, addEventListener() {}, removeEventListener() {} })) as unknown as typeof window.matchMedia;
      }
      if (opts.mock) {
        hub.api = new MockApi('normal', 0);
        hub.mode = 'mock';
      }
      target = document.createElement('div');
      document.body.appendChild(target);
      return target;
    },
    mount(view: () => JSX.Element, replace = true): Rendered {
      if (replace) unmountAll();
      if (!target) document.body.appendChild((target = document.createElement('div')));
      const c = render(view, target);
      views.push(c);
      flushSync();
      return c;
    },
    unmountAll,
    teardown() {
      unmountAll();
      target?.remove();
      target = undefined;
      if (realMatchMedia) {
        window.matchMedia = realMatchMedia;
        realMatchMedia = undefined;
      }
      clearToasts();
      vi.useRealTimers();
      vi.restoreAllMocks();
    },
  };
}

export const makeConfig = (over: Partial<TrainConfig> = {}): TrainConfig => ({
  name: 'fasteners-s', dataset_id: 'ds_fasteners', arch: 'folo-s', epochs: 100, batch: 16, imgsz: 640, device: 'gpu:0',
  optimizer: 'auto', lr0: 0.01, weights: null,
  augment: { mosaic: 1, mixup: 0, hsv: [0.015, 0.7, 0.4], fliplr: 0.5, scale: 0.5, translate: 0.1, close_mosaic: 10 },
  seed: 0, ...over,
});

export const makeRun = (over: Partial<Omit<Run, 'config'>> & { config?: Partial<TrainConfig> } = {}): Run => {
  const { config, ...rest } = over;
  return {
    id: 'run_a2f0', name: 'shapes-hard-m', status: 'failed',
    config: makeConfig({ name: 'shapes-hard-m', dataset_id: 'ds_shapes_hard', arch: 'folo-m', batch: 32, imgsz: 960, ...config }),
    created: '2026-11-07T06:00:00Z', started: '2026-11-07T06:00:03Z', finished: '2026-11-07T06:16:00Z',
    epoch: 23, epochs: 100, step: 2875, steps_per_epoch: 125, eta_s: null, best: { epoch: 22, map50_95: 0.41 },
    device: 'NVIDIA GeForce RTX 4080 SUPER (vulkan)', model_id: null, error: null, ...rest,
  };
};

export const makeStep = (n: number, spe = 50, over: Partial<Step> = {}): Step => ({
  epoch: Math.ceil(n / spe), step: n, lr: 1e-3, loss: { box: 1, cls: 1, dfl: 1, total: 3 }, imgs_per_s: 40, eta_s: 200, steps_per_epoch: spe, epochs: 5, ...over,
});

export const makeEpoch = (n: number, map = 0.3, over: Partial<Epoch> = {}): Epoch => ({
  epoch: n, train_loss: { box: 1, cls: 1, dfl: 1, total: 3 },
  val: { map50: map * 1.5, map50_95: map, precision: 0.5, recall: 0.4, best_f1_conf: 0.3, per_class: [] },
  duration_s: 10, ...over,
});

export const makeCloud = (over: Partial<RunCloud> = {}): RunCloud => ({
  connection_id: 'cc_1', provider: 'runpod',
  offer: { id: 'o', gpu: 'RTX 4090', gpu_count: 1, vram_bytes: 24 * GiB, price_per_hour: 0.69, region: null, detail: 'Secure Cloud', availability: 'high' },
  instance_id: 'ci_1', phase: 'syncing', progress: { done_bytes: 1.2 * GiB, total_bytes: 4.8 * GiB },
  max_hours: 12, deadline: new Date(Date.now() + 3_600_000).toISOString(), cost_usd: 0.42, synced: null, ...over,
});

export const makeLog = (message: string, level: LogLine['level'] = 'info', t = '2026-11-12T10:00:00Z'): LogLine => ({ t, level, message });

export const makeModel = (over: Partial<Model> = {}): Model => ({
  id: 'm_fast_s', name: 'fasteners-s-best', arch: 'folo-s', classes: ['bolt', '=nut'], imgsz: 640, path: "D:/O'Brien/models/fasteners-s best.folo",
  params: 9_000_000, flops_g: 21.4, bytes: 18_000_000, created: '2026-11-20T00:05:00Z', run_id: 'run_exp1',
  metrics: { map50: 0.78, map50_95: 0.512, precision: 0.81, recall: 0.74 }, ...over,
});

export const makeDataset = (over: Partial<Dataset> = {}): Dataset => ({
  id: 'ds_fasteners', name: 'fasteners', path: 'D:/my data/fasteners', format: 'yolo', classes: ['bolt', '=nut'],
  created: '2026-11-01T00:00:00Z', splits: { train: 100, val: 20, test: 0 }, ...over,
});
