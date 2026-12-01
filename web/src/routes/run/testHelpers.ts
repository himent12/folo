// Shared fixtures, download spies, and routeTestHarness wrappers for `routes/run/`, `routes/runs/`, and `routes/compare/` tests.
import { flush as flushSync } from 'fw';
import { vi } from 'vitest';
import type { Dataset, Epoch, LogLine, Model, Run, RunCloud, Step, TrainConfig } from '$lib/api/types';
import { mountView, saveRouteState, setupHub, stubDialogEnv, stubMatchMedia, stubResizeObserver, textOf, unmountViews } from '../routeTestHarness.testing';

export { click, mountView, openRoute, q, qa, resetSubcase, setupHub, stubClipboard, teardownRoute, textOf, typeIn, until } from '../routeTestHarness.testing';

export const GiB = 2 ** 30;
export const SHORT_WARN = 'this run takes only 125 optimizer steps (5 epochs × 25: 800 training images, batch 32); a detector trained from scratch usually needs a few hundred steps to learn anything, so expect an mAP near 0. Train for at least 8 epochs, add images, or start from pretrained weights';
export const WARMUP_WARN = "warmup takes 75 of the run's 125 optimizer steps, so the learning rate reaches lr0 only in the second half of the run; lower warmup_epochs (now 3) or train for more epochs";

/** Strictly finds an interactive element by aria-label or normalized text content, or throws. */
export function findControl<T extends HTMLElement = HTMLButtonElement>(root: ParentNode, match: string | RegExp, selector = 'button, [role="radio"], [role="menuitem"]'): T {
  const els = [...root.querySelectorAll<T>(selector)];
  const found = els.find((el) => {
    const label = el.getAttribute('aria-label') ?? textOf(el);
    return typeof match === 'string' ? label === match || textOf(el) === match : match.test(label) || match.test(textOf(el));
  });
  if (!found) throw new Error(`Control ${String(match)} not found among [${els.map((e) => e.getAttribute('aria-label') ?? textOf(e)).join(', ')}]`);
  return found;
}

/** Spies on Blob object URLs and `<a download>` clicks with strict filename/href lookup (restored by teardownRoute). */
export function mockDownloads(prefix = 'blob:test/') {
  const created: Array<{ blob: Blob; url: string }> = [], revoked: string[] = [], clicked: Array<{ href: string; download: string; blob: Blob }> = [];
  vi.spyOn(URL, 'createObjectURL').mockImplementation((b) => { const url = `${prefix}${created.length}`; created.push({ blob: b as Blob, url }); return url; });
  vi.spyOn(URL, 'revokeObjectURL').mockImplementation((u) => revoked.push(u));
  vi.spyOn(HTMLAnchorElement.prototype, 'click').mockImplementation(function (this: HTMLAnchorElement) {
    if (!this.hasAttribute('download')) return;
    const href = this.getAttribute('href') ?? '';
    const entry = created.find((x) => x.url === href);
    if (!entry) throw new Error(`Missing blob for download href: ${href}`);
    clicked.push({ href, download: this.download, blob: entry.blob });
  });
  return {
    created, revoked, clicked,
    async textOf(download: string): Promise<string> {
      const c = clicked.find((x) => x.download === download);
      if (!c) throw new Error(`Download "${download}" not found among [${clicked.map((x) => x.download).join(', ')}]`);
      return c.blob.text();
    },
  };
}

/** Temporarily defines `HTMLElement.prototype.clientWidth` inside a throw-safe `try/finally`. */
export async function withClientWidth<T>(width: number, fn: () => T | Promise<T>): Promise<T> {
  const proto = Object.getOwnPropertyDescriptor(HTMLElement.prototype, 'clientWidth');
  Object.defineProperty(HTMLElement.prototype, 'clientWidth', { configurable: true, get: () => width });
  try { return await fn(); }
  finally { if (proto) Object.defineProperty(HTMLElement.prototype, 'clientWidth', proto); else delete (HTMLElement.prototype as { clientWidth?: number }).clientWidth; }
}

/** Installs dialog + ResizeObserver stubs and mounts a view (replacing any previous view in the same test). */
export function mountRunView(code: () => JSX.Element, opts: { mock?: boolean; matchMedia?: boolean; replace?: boolean } = {}) {
  saveRouteState();
  if (opts.replace !== false) unmountViews();
  stubDialogEnv();
  if (!globalThis.ResizeObserver) stubResizeObserver();
  if (opts.matchMedia) stubMatchMedia(false);
  if (opts.mock) setupHub('normal');
  const res = mountView(code);
  flushSync();
  return res;
}

export const makeConfig = (over: Partial<TrainConfig> = {}): TrainConfig => ({
  name: 'fasteners-s', dataset_id: 'ds_fasteners', arch: 'folo-s', epochs: 100, batch: 16, imgsz: 640, device: 'gpu:0', optimizer: 'auto', lr0: 0.01, weights: null,
  augment: { mosaic: 1, mixup: 0, hsv: [0.015, 0.7, 0.4], fliplr: 0.5, scale: 0.5, translate: 0.1, close_mosaic: 10 }, seed: 0, ...over,
});
export const makeRun = ({ config, ...rest }: Partial<Omit<Run, 'config'>> & { config?: Partial<TrainConfig> } = {}): Run => ({
  id: 'run_a2f0', name: 'shapes-hard-m', status: 'failed', config: makeConfig({ name: 'shapes-hard-m', dataset_id: 'ds_shapes_hard', arch: 'folo-m', batch: 32, imgsz: 960, ...config }),
  created: '2026-11-07T06:00:00Z', started: '2026-11-07T06:00:03Z', finished: '2026-11-07T06:16:00Z', epoch: 23, epochs: 100, step: 2875, steps_per_epoch: 125, eta_s: null,
  best: { epoch: 22, map50_95: 0.41 }, device: 'NVIDIA GeForce RTX 4080 SUPER (vulkan)', model_id: null, error: null, ...rest,
});
export const makeStep = (n: number, spe = 50, over: Partial<Step> = {}): Step => ({
  epoch: Math.ceil(n / spe), step: n, lr: 1e-3, loss: { box: 1, cls: 1, dfl: 1, total: 3 }, imgs_per_s: 40, eta_s: 200, steps_per_epoch: spe, epochs: 5, ...over,
});
export const makeEpoch = (n: number, map = 0.3, over: Partial<Epoch> = {}): Epoch => ({
  epoch: n, train_loss: { box: 1, cls: 1, dfl: 1, total: 3 }, val: { map50: map * 1.5, map50_95: map, precision: 0.5, recall: 0.4, best_f1_conf: 0.3, per_class: [] }, duration_s: 10, ...over,
});
export const makeCloud = (over: Partial<RunCloud> = {}): RunCloud => ({
  connection_id: 'cc_1', provider: 'runpod', offer: { id: 'o', gpu: 'RTX 4090', gpu_count: 1, vram_bytes: 24 * GiB, price_per_hour: 0.69, region: null, detail: 'Secure Cloud', availability: 'high' },
  instance_id: 'ci_1', phase: 'syncing', progress: { done_bytes: 1.2 * GiB, total_bytes: 4.8 * GiB }, max_hours: 12, deadline: new Date(Date.now() + 3_600_000).toISOString(), cost_usd: 0.42, synced: null, ...over,
});
export const makeLog = (message: string, level: LogLine['level'] = 'info', t = '2026-11-12T10:00:00Z'): LogLine => ({ t, level, message });
export const makeModel = (over: Partial<Model> = {}): Model => ({
  id: 'm_fast_s', name: 'fasteners-s-best', arch: 'folo-s', classes: ['bolt', '=nut'], imgsz: 640, path: "D:/O'Brien/models/fasteners-s best.folo",
  params: 9_000_000, flops_g: 21.4, bytes: 18_000_000, created: '2026-11-20T00:05:00Z', run_id: 'run_exp1', metrics: { map50: 0.78, map50_95: 0.512, precision: 0.81, recall: 0.74 }, ...over,
});
export const makeDataset = (over: Partial<Dataset> = {}): Dataset => ({
  id: 'ds_fasteners', name: 'fasteners', path: 'D:/my data/fasteners', format: 'yolo', classes: ['bolt', '=nut'], created: '2026-11-01T00:00:00Z', splits: { train: 100, val: 20, test: 0 }, ...over,
});
