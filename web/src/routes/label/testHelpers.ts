// Shared DOM harness, editor/route helpers, SSE stream capture, and fixtures for Labeling tests.
import { flush as flushSync, type Component } from 'fw';
import { createComponent } from 'fw/internal';
import { afterEach, beforeEach, vi } from 'vitest';
import type { Rendered } from '../../../framework/testing';
import type { Api, LabelEventHandlers } from '$lib/api/client';
import { hub } from '$lib/api/index';
import { MockApi, type Scenario } from '$lib/api/mock';
import type { LabelImage } from '$lib/api/types';
import { parse, router } from '$lib/router';
import {
  click as baseClick, deferred, hostEl, mountView, onTeardown, qa, resetSubcase as resetRouteSubcase,
  setupHub, stubDescriptor, stubDialogEnv, stubMatchMedia, teardownRoute, typeIn, unmountViews, until,
} from '../routeTestHarness.testing';
import LabelJobPage from '../LabelJob';

export { deferred, qa, until };

export interface LabelDomEnv {
  readonly target: HTMLElement;
  readonly api: MockApi;
  setApi(next: MockApi): MockApi;
  onCleanup(fn: () => void): void;
  mount(view: () => JSX.Element): Rendered;
  open<P extends object>(comp: Component<P>, props?: P): Rendered;
  unmount(): void;
  resetSubcase(scenario?: Scenario): void;
}

/** Installs per-test MockApi, DOM container, dialog/matchMedia shims, and throw-safe LIFO teardown. */
export function useLabelDom(opts: { scenario?: Scenario; latency?: number; bumpEpoch?: boolean } = {}): LabelDomEnv {
  let target!: HTMLElement;
  let api!: MockApi;

  const init = (scenario?: Scenario) => {
    api = setupHub(new MockApi(scenario ?? opts.scenario ?? 'normal', opts.latency ?? 0), { mode: 'mock', features: null, bumpEpoch: opts.bumpEpoch });
    // Mock image generation needs Canvas, which Happy DOM doesn't implement.
    vi.spyOn(api, 'labelImageUrl').mockImplementation(async (_, id) => 'data:,' + id);
    stubDialogEnv();
    stubMatchMedia(false);
    target = hostEl('div');
  };

  beforeEach(() => init());
  afterEach(teardownRoute);

  const env: LabelDomEnv = {
    get target() { return target; },
    get api() { return api; },
    setApi(next) { api = next; hub.api = next; return next; },
    onCleanup: onTeardown,
    mount: (fn) => { unmountViews(); return mountView(fn, { target }).view; },
    open: <P extends object>(comp: Component<P>, props = {} as P) => env.mount(() => createComponent(comp, props)),
    unmount: unmountViews,
    resetSubcase(scenario) { resetRouteSubcase(); init(scenario); },
  };
  return env;
}

export const q = <T extends Element = HTMLElement>(sel: string, root: ParentNode = document) => root.querySelector<T>(sel)!;
export const click = (el: HTMLElement | undefined) => baseClick(el!);
export const typeInput = (el: HTMLInputElement | HTMLTextAreaElement, value: string) => typeIn(el, value);
export const submitForm = (form: HTMLFormElement = q<HTMLFormElement>('dialog[open] form')) => {
  form.dispatchEvent(new Event('submit', { cancelable: true, bubbles: true }));
  flushSync();
};
export const pressKey = (k: string, init: KeyboardEventInit = {}, on: EventTarget = editor()!) => {
  const e = new KeyboardEvent('keydown', { key: k, bubbles: true, cancelable: true, ...init });
  on.dispatchEvent(e);
  flushSync();
  return e;
};
export const button = (match: string | RegExp, root: ParentNode = document) =>
  qa<HTMLButtonElement>('button', root).find((el) => {
    const t = el.textContent?.trim() ?? '';
    return typeof match === 'string' ? t === match : match.test(t);
  });
export const tick = (ms = 0) => new Promise((r) => setTimeout(r, ms));
export const settle = async (ms = 0) => { await tick(ms); flushSync(); };

export function stubClientSize(_env: LabelDomEnv, w: number, h: number) {
  stubDescriptor(HTMLElement.prototype, 'clientWidth', { get: () => w });
  stubDescriptor(HTMLElement.prototype, 'clientHeight', { get: () => h });
}

export const makeLabelImage = (over: Partial<LabelImage> = {}): LabelImage => ({
  id: 'im1', file: 'im1.jpg', width: 640, height: 480, status: 'pending', boxes: [], source: null, error: null, reviewed: false, ...over,
});

// ---------- Editor & LabelJob page helpers ----------
export const editor = () => document.querySelector<HTMLDialogElement>('dialog.label-editor');
export const asking = () => qa<HTMLDialogElement>('dialog[open]').find((d) => d.textContent?.includes('Save your changes?'));
export const removeDialog = () => qa<HTMLDialogElement>('dialog[open]').find((d) => d !== editor() && d.querySelector('h2')?.textContent?.startsWith('Remove '));
export const inEditor = (name: string | RegExp) => button(name, editor()!);
export const addBox = () => click(inEditor('Add box'));
export const byAria = (label: string, root: ParentNode = editor()!) => q<HTMLButtonElement>(`button[aria-label="${label}"]`, root);
export const boxBtn = () => q<HTMLButtonElement>('.boxes button', editor()!);
export const noteInput = () => q<HTMLInputElement>('input[placeholder*="differently"]', editor()!);
export const boxCount = () => Number(editor()!.querySelector('h3 .meta')?.textContent);
export const footer = () => editor()!.querySelector('footer')?.textContent ?? '';
export const editorStatus = () => editor()!.querySelector('[role="status"]')?.textContent ?? '';
export const selectedSize = () => editor()!.querySelector('.boxes button.on')?.getAttribute('aria-label');
export const firstSize = () => editor()!.querySelector('.boxes button')?.getAttribute('aria-label');

/** Happy DOM does not load the editor's image. Resolve the current source like a browser. */
export async function loadEditorImage() {
  const img = await until(() => editor()?.querySelector<HTMLImageElement>('.canvas img[src]'), 'editor image');
  img.dispatchEvent(new Event('load'));
  flushSync();
}

export async function openEditor(env: LabelDomEnv, image = '1', job = 'lb_7c21', extraQuery = '') {
  const at = `#/datasets/label/${job}?image=${image}${extraQuery}`;
  history.replaceState(history.state, '', at);
  router.route = parse(at);
  env.open(LabelJobPage);
  await until(() => editor()?.open && editor()?.querySelector('.ed'), 'editor open');
  await loadEditorImage();
}

export async function openJobPage(env: LabelDomEnv, path: string, scenario?: Scenario): Promise<MockApi> {
  if (scenario) env.setApi(new MockApi(scenario, 0));
  const at = `#${path}`;
  history.replaceState(history.state, '', at);
  router.route = parse(at);
  env.open(LabelJobPage);
  await until(() => document.querySelector('h1') && !document.querySelector('[aria-busy="true"][aria-label="Loading labeling job"]'), 'job page ready');
  return env.api;
}

export function captureLabelStream(api: Api = hub.api) {
  const real = api.labelEvents.bind(api);
  let held: LabelImage[] | null = null;
  let handlers: LabelEventHandlers = {};
  let opened = false;
  vi.spyOn(api, 'labelEvents').mockImplementation((id, h) => {
    handlers = h;
    return real(id, {
      ...h,
      connection: (s) => { if (s === 'open') opened = true; h.connection?.(s); },
      image: (img) => (held ? held.push(img) : h.image?.(img)),
    });
  });
  return {
    ready: async () => { await until(() => opened, 'stream open'); await tick(); flushSync(); },
    hold: () => { held = []; },
    release: () => { const due = held ?? []; held = null; due.forEach((img) => handlers.image?.(img)); },
    send: (img: LabelImage) => handlers.image?.(img),
  };
}

export function holdApiMethod<K extends 'reviewLabelImage' | 'updateLabelImage'>(method: K) {
  const gate = deferred<void>();
  const real = hub.api[method].bind(hub.api) as (...a: unknown[]) => Promise<LabelImage>;
  const spy = vi.spyOn(hub.api, method).mockImplementation(((...a: unknown[]) => gate.promise.then(() => real(...a))) as never);
  return { real, spy, go: () => gate.resolve() };
}

export function mockSoleImage(api: Api = hub.api) {
  const realList = api.labelImages.bind(api);
  let dropped = false;
  vi.spyOn(api, 'labelImages').mockImplementation(async (jobId, query) => {
    const page = await realList(jobId, query);
    const only = dropped ? [] : page.images.slice(0, 1);
    return { total: only.length, images: only };
  });
  vi.spyOn(api, 'deleteLabelImage').mockImplementation(async () => { dropped = true; });
}
