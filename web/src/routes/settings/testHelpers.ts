// Shared DOM harness, throw-safe LIFO teardown, property stubs, and query helpers for Settings tests.
import { flush as flushSync } from 'fw';
import { afterEach, beforeEach, vi } from 'vitest';
import { render, type Rendered } from '../../../framework/testing';
import { hub } from '$lib/api/index';
import { MockApi, type Scenario } from '$lib/api/mock';
import { prefs } from '$lib/prefs';
import { parse, router } from '$lib/router';
import { revokePendingBlobUrls } from '$lib/tableExport';
import { gridView } from '$lib/ui/gridView';
import { toast } from '$lib/ui/toast';

/** Per-test DOM host and teardown handle returned by {@link useSettingsDom}. */
export interface SettingsDomEnv {
  readonly target: HTMLElement;
  mount(fn: () => JSX.Element, opts?: { flush?: boolean }): Rendered;
  unmount(): void;
  onTeardown(fn: () => void): void;
  stubProp(obj: object, key: PropertyKey, desc: PropertyDescriptor): void;
  setWidth(width: number): void;
}

/** Dismisses every active toast and releases toast hover-hold. */
export const clearToasts = () => {
  for (const t of [...toast.items]) toast.dismiss(t.id);
  toast.hold(false);
};

/** Returns normalized, whitespace-collapsed text content for an element. */
export const text = (el: Element | null | undefined) => el?.textContent?.replace(/\s+/g, ' ').trim() ?? '';

/** Finds the first button under `root` whose normalized text equals `name`. */
export const btn = (root: ParentNode, name: string) => [...root.querySelectorAll<HTMLButtonElement>('button')].find((b) => text(b) === name);

/** Finds the first button under `root` whose normalized text includes `sub`. */
export const btnHas = (root: ParentNode, sub: string) => [...root.querySelectorAll<HTMLButtonElement>('button')].find((b) => text(b).includes(sub));

/** Returns the currently open `<dialog>` element, if any. */
export const dialog = () => document.querySelector<HTMLDialogElement>('dialog[open]');

/** Drains two microtask turns and flushes reactive updates synchronously. */
export async function flushMicro() {
  await Promise.resolve();
  await Promise.resolve();
  flushSync();
}

/** Sets an input's value, dispatches a bubbling `input` event, and flushes synchronously. */
export function typeIn(input: HTMLInputElement, value: string) {
  input.value = value;
  input.dispatchEvent(new Event('input', { bubbles: true }));
  flushSync();
}

/** Dispatches a cancelable `submit` event on the first form under `root` and flushes synchronously. */
export function submitForm(root: ParentNode) {
  root.querySelector('form')!.dispatchEvent(new Event('submit', { cancelable: true, bubbles: true }));
  flushSync();
}

/** Polls `get()` with synchronous flushes until it returns a truthy value or times out. */
export async function until<T>(get: () => T | null | undefined | false, what = 'condition'): Promise<T> {
  let v: T | null | undefined | false = undefined;
  await vi.waitFor(
    () => {
      flushSync();
      v = get();
      if (!v) throw new Error(`still waiting for ${what}`);
    },
    { timeout: 3000, interval: 10 },
  );
  return v as T;
}

/** Creates an externally resolvable/rejectable Promise tuple for gating async calls in tests. */
export function deferred<T = void>() {
  let resolve!: (v: T) => void;
  let reject!: (e: unknown) => void;
  const promise = new Promise<T>((ok, no) => { resolve = ok; reject = no; });
  return { promise, resolve, reject };
}

function stubDescriptorOn(cleanups: Array<() => void>, obj: object, key: PropertyKey, desc: PropertyDescriptor) {
  const prev = Object.getOwnPropertyDescriptor(obj, key);
  Object.defineProperty(obj, key, { configurable: true, ...desc });
  cleanups.push(() => (prev ? Object.defineProperty(obj, key, prev) : Reflect.deleteProperty(obj, key)));
}

/** Installs per-test DOM host, hub/prefs/router save-restore, dialog shims, and throw-safe LIFO teardown. */
export function useSettingsDom(opts: { scenario?: Scenario; version?: string } = {}): SettingsDomEnv {
  let target!: HTMLElement;
  let view: Rendered | undefined;
  let cleanups: Array<() => void> = [];

  const unmount = () => {
    const prev = view;
    view = undefined;
    prev?.unmount();
  };

  beforeEach(() => {
    cleanups = [];
    const savedHub = { api: hub.api, mode: hub.mode, version: hub.version, features: hub.features, serverMock: hub.serverMock, epoch: hub.epoch };
    const savedPrefs = { serverUrl: prefs.serverUrl, theme: prefs.theme, units: prefs.units };
    const savedGrid = { density: gridView.density, boxes: gridView.boxes };
    const savedRoute = router.route;
    cleanups.push(() => {
      hub.api = savedHub.api;
      hub.mode = savedHub.mode;
      hub.version = savedHub.version;
      hub.features = savedHub.features;
      hub.serverMock = savedHub.serverMock;
      hub.epoch = savedHub.epoch;
      prefs.serverUrl = savedPrefs.serverUrl;
      prefs.theme = savedPrefs.theme;
      prefs.units = savedPrefs.units;
      gridView.density = savedGrid.density;
      gridView.boxes = savedGrid.boxes;
      router.route = savedRoute;
    });
    hub.mode = 'mock';
    if (opts.scenario) hub.api = new MockApi(opts.scenario, 0);
    if (opts.version !== undefined) hub.version = opts.version;
    hub.features = null;
    hub.serverMock = null;
    router.route = parse('#/settings');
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
    target = document.body.appendChild(document.createElement('div'));
    cleanups.push(() => target.remove());
  });

  afterEach(() => {
    let firstErr: unknown;
    let hasErr = false;
    const run = (fn: () => void) => {
      try { fn(); } catch (err) { if (!hasErr) { firstErr = err; hasErr = true; } }
    };
    run(unmount);
    run(() => vi.unstubAllGlobals());
    run(() => vi.restoreAllMocks());
    while (cleanups.length) run(cleanups.pop()!);
    run(clearToasts);
    run(revokePendingBlobUrls);
    run(() => vi.useRealTimers());
    if (hasErr) throw firstErr;
  });

  return {
    get target() { return target; },
    mount(fn, { flush: doFlush = false } = {}) {
      unmount();
      view = render(fn, target);
      if (doFlush) flushSync();
      return view;
    },
    unmount,
    onTeardown: (fn) => cleanups.push(fn),
    stubProp: (obj, key, desc) => stubDescriptorOn(cleanups, obj, key, desc),
    setWidth(width) {
      const hd = (window as unknown as { happyDOM: { setViewport(v: { width: number }): void } }).happyDOM;
      const prev = window.innerWidth;
      hd.setViewport({ width });
      cleanups.push(() => hd.setViewport({ width: prev }));
    },
  };
}
