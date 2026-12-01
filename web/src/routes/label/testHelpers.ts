// Shared DOM harness, editor/route helpers, SSE stream capture, and fixtures for Labeling tests.
import { flush as flushSync, type Component } from 'fw';
import { createComponent } from 'fw/internal';
import { afterEach, beforeEach, vi } from 'vitest';
import { render, type Rendered } from '../../../framework/testing';
import type { Api, LabelEventHandlers } from '$lib/api/client';
import { hub, type Mode } from '$lib/api/index';
import { MockApi, type Scenario } from '$lib/api/mock';
import type { LabelImage } from '$lib/api/types';
import { parse, router } from '$lib/router';
import { revokePendingBlobUrls } from '$lib/tableExport';
import { toast } from '$lib/ui/toast';
import LabelJobPage from '../LabelJob';

export interface LabelDomEnv {
  readonly target: HTMLElement;
  readonly api: MockApi;
  setApi(next: MockApi): MockApi;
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
export function useLabelDom(opts: { scenario?: Scenario; latency?: number; bumpEpoch?: boolean } = {}): LabelDomEnv {
  let target!: HTMLElement;
  let api!: MockApi;
  let prevHub: { api: Api; mode: Mode; features: readonly string[] | null } | undefined;
  let view: Rendered | undefined;
  let cleanups: Array<() => void> = [];
  let restores: Array<() => void> = [];

  const unmount = () => {
    const prev = view;
    view = undefined;
    prev?.unmount();
  };

  beforeEach(() => {
    prevHub = { api: hub.api, mode: hub.mode, features: hub.features };
    api = new MockApi(opts.scenario ?? 'normal', opts.latency ?? 0);
    hub.api = api;
    hub.mode = 'mock';
    hub.features = null;
    if (opts.bumpEpoch) hub.epoch++;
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
      try { fn(); } catch (err) {
        if (!hasErr) { firstErr = err; hasErr = true; }
      }
    };
    run(unmount);
    while (cleanups.length) run(cleanups.pop()!);
    run(() => target?.remove());
    run(() => {
      if (prevHub) {
        hub.api = prevHub.api;
        hub.mode = prevHub.mode;
        hub.features = prevHub.features;
        prevHub = undefined;
      } else {
        hub.features = null;
      }
      clearToasts();
    });
    run(revokePendingBlobUrls);
    run(() => vi.useRealTimers());
    run(() => vi.unstubAllGlobals());
    run(() => vi.restoreAllMocks());
    while (restores.length) run(restores.pop()!);
    if (hasErr) throw firstErr;
  });

  const env: LabelDomEnv = {
    get target() { return target; },
    get api() { return api; },
    setApi(next) {
      api = next;
      hub.api = next;
      return next;
    },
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
export const click = (el: HTMLElement | undefined) => (el!.click(), flushSync());
export const typeInput = (el: HTMLInputElement | HTMLTextAreaElement, value: string) => {
  el.value = value;
  el.dispatchEvent(new Event('input', { bubbles: true }));
  flushSync();
  return el;
};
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

export function deferred<T = void>() {
  let resolve!: (v: T | PromiseLike<T>) => void;
  let reject!: (err: unknown) => void;
  const promise = new Promise<T>((res, rej) => ((resolve = res), (reject = rej)));
  return { promise, resolve, reject };
}

export async function until<T>(get: () => T | null | undefined | false, what = 'condition', timeout = 3000): Promise<T> {
  let v: T | null | undefined | false;
  await vi.waitFor(() => {
    flushSync();
    v = get();
    if (!v) throw new Error(`still waiting for ${what}`);
  }, { timeout, interval: 10 });
  return v as T;
}

export function stubClientSize(env: LabelDomEnv, w: number, h: number) {
  for (const [key, value] of [['clientWidth', w], ['clientHeight', h]] as const) {
    const prev = Object.getOwnPropertyDescriptor(HTMLElement.prototype, key);
    Object.defineProperty(HTMLElement.prototype, key, { configurable: true, get: () => value });
    env.onCleanup(() => (prev ? Object.defineProperty(HTMLElement.prototype, key, prev) : Reflect.deleteProperty(HTMLElement.prototype, key)));
  }
}

export const makeLabelImage = (over: Partial<LabelImage> = {}): LabelImage => ({
  id: 'im1', file: 'im1.jpg', width: 640, height: 480, status: 'pending', boxes: [], source: null, error: null, reviewed: false, ...over,
});

// ---------- Editor & LabelJob page helpers ----------
export const editor = () => document.querySelector<HTMLDialogElement>('dialog.label-editor');
export const asking = () => qa<HTMLDialogElement>('dialog[open]').find((d) => d.textContent?.includes('Save your changes?'));
export const removeDialog = () => qa<HTMLDialogElement>('dialog[open]').find((d) => d !== editor() && d.querySelector('h2')?.textContent?.startsWith('Remove '));
export const inEditor = (name: string | RegExp) => button(name, editor()!);
export const boxCount = () => Number(editor()!.querySelector('h3 .meta')?.textContent);
export const footer = () => editor()!.querySelector('footer')?.textContent ?? '';
export const editorStatus = () => editor()!.querySelector('[role="status"]')?.textContent ?? '';
export const selectedSize = () => editor()!.querySelector('.boxes button.on')?.getAttribute('aria-label');
export const firstSize = () => editor()!.querySelector('.boxes button')?.getAttribute('aria-label');

export async function openEditor(env: LabelDomEnv, image = '1', job = 'lb_7c21', extraQuery = '') {
  const at = `#/datasets/label/${job}?image=${image}${extraQuery}`;
  history.replaceState(history.state, '', at);
  router.route = parse(at);
  env.open(LabelJobPage);
  await until(() => editor()?.open && editor()?.querySelector('.ed'), 'editor open');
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
      connection: (s) => {
        if (s === 'open') opened = true;
        h.connection?.(s);
      },
      image: (img) => (held ? held.push(img) : h.image?.(img)),
    });
  });
  return {
    ready: async () => {
      await until(() => opened, 'stream open');
      await tick();
      flushSync();
    },
    hold: () => { held = []; },
    release: () => {
      const due = held ?? [];
      held = null;
      due.forEach((img) => handlers.image?.(img));
    },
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
  vi.spyOn(api, 'labelImages').mockImplementation(async (jobId, q) => {
    const page = await realList(jobId, q);
    const only = dropped ? [] : page.images.slice(0, 1);
    return { total: only.length, images: only };
  });
  vi.spyOn(api, 'deleteLabelImage').mockImplementation(async () => { dropped = true; });
}
