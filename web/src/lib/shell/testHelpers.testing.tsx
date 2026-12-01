// Shared throw-safe LIFO test harness, hub/DOM/dialog/key helpers, and fixtures for `src/lib/shell/` tests.
import { flush, render, type Rendered } from '../../../framework/testing';
import { vi } from 'vitest';
import { hub } from '$lib/api/index';
import { MockApi, type Scenario } from '$lib/api/mock';
import type { Run } from '$lib/api/types';
import { revokePendingBlobUrls } from '$lib/tableExport';
import { keyPrefs } from '$lib/ui/keyPrefs';
import { toast } from '$lib/ui/toast';
import { pageCommandList } from './pageCommands';
import { watched } from './runList';
import { gChord } from './shortcuts';

const cleanups: (() => void)[] = [];

/** Registers a cleanup callback run in LIFO order by `teardownShell()`. */
export const onShellTeardown = (fn: () => void) => void cleanups.push(fn);

/** Throw-safe LIFO teardown: drains cleanups (views, stubs, hub) BEFORE mocks, globals, timers, toasts, and blobs. */
export function teardownShell() {
  let firstErr: unknown;
  const run = (fn: () => void) => { try { fn(); } catch (err) { firstErr ??= err; } };
  while (cleanups.length) run(cleanups.pop()!);
  run(() => vi.restoreAllMocks());
  run(() => vi.unstubAllGlobals());
  run(() => vi.useRealTimers());
  run(() => { for (const t of [...toast.items]) toast.dismiss(t.id); toast.hold(false); });
  run(revokePendingBlobUrls);
  run(() => {
    watched.runs = undefined;
    watched.since = null;
    pageCommandList.items = [];
    keyPrefs.singleKeys = true;
    gChord.set(false);
    localStorage.removeItem('folo.palette.recent');
  });
  if (firstErr !== undefined) throw firstErr;
}

/** Replaces an own property descriptor on `obj` and restores the exact original descriptor in LIFO teardown. */
export function stubDescriptor<T extends object, K extends keyof T>(obj: T, key: K, desc: PropertyDescriptor) {
  const prev = Object.getOwnPropertyDescriptor(obj, key);
  Object.defineProperty(obj, key, { configurable: true, ...desc });
  onShellTeardown(() => (prev ? Object.defineProperty(obj, key, prev) : Reflect.deleteProperty(obj, key)));
}

/** Snapshots mutable `hub` fields and restores them in LIFO teardown. */
export function saveHub() {
  const snap = {
    api: hub.api, mode: hub.mode, features: hub.features, epoch: hub.epoch,
    version: hub.version, demoError: hub.demoError, demoSlow: hub.demoSlow,
  };
  onShellTeardown(() => {
    hub.api = snap.api;
    hub.mode = snap.mode;
    hub.features = snap.features;
    hub.epoch = snap.epoch;
    hub.version = snap.version;
    hub.demoError = snap.demoError;
    hub.demoSlow = snap.demoSlow;
  });
}

/** Saves `hub` state and installs a zero-latency `MockApi` for the current test. */
export function stubHubMock(scenario: Scenario = 'normal'): MockApi {
  saveHub();
  const api = new MockApi(scenario, 0);
  hub.api = api;
  hub.mode = 'mock';
  return api;
}

/** Appends a new element to `parent` (default `document.body`) and removes it in LIFO teardown. */
export function hostEl<K extends keyof HTMLElementTagNameMap>(tag: K, parent: Node = document.body): HTMLElementTagNameMap[K] {
  const el = document.createElement(tag);
  parent.appendChild(el);
  onShellTeardown(() => el.remove());
  return el;
}

/** Mounts a component into a fresh host (or `target`), tracks unmount in LIFO teardown before `flush()`, and returns handles. */
export function mountShell(code: () => JSX.Element, target?: HTMLElement): { target: HTMLElement; view: Rendered; unmount(): void } {
  const host = target ?? hostEl('div');
  let alive = true;
  const view = render(code, host);
  const unmount = () => { if (alive) ((alive = false), view.unmount()); };
  onShellTeardown(unmount);
  flush();
  return { target: host, view, unmount };
}

/** Polyfills `HTMLDialogElement.prototype.{showModal,close}` and `Element.prototype.scrollIntoView` when absent, restored on teardown. */
export function stubDialogEnv() {
  if (!HTMLDialogElement.prototype.showModal)
    stubDescriptor(HTMLDialogElement.prototype, 'showModal', { value(this: HTMLDialogElement) { this.open = true; }, writable: true });
  if (!HTMLDialogElement.prototype.close)
    stubDescriptor(HTMLDialogElement.prototype, 'close', { value(this: HTMLDialogElement) { this.open = false; this.dispatchEvent(new Event('close')); }, writable: true });
  if (!Element.prototype.scrollIntoView) stubDescriptor(Element.prototype, 'scrollIntoView', { value() {}, writable: true });
}

/** Dispatches a bubbling, cancelable `keydown` event on `el` and returns it. */
export function fireKey(el: EventTarget, key: string, init: KeyboardEventInit = {}): KeyboardEvent {
  const e = new KeyboardEvent('keydown', { key, bubbles: true, cancelable: true, ...init });
  el.dispatchEvent(e);
  return e;
}

/** Dispatches a `keydown` event on `el`, flushes reactive effects, and returns the event. */
export function pressKey(el: EventTarget, key: string, init: KeyboardEventInit = {}): KeyboardEvent {
  const e = fireKey(el, key, init);
  flush();
  return e;
}

/** Sets `input.value`, dispatches a bubbling `input` event, and flushes reactive effects. */
export function typeInput(el: HTMLInputElement, value: string) {
  el.value = value;
  el.dispatchEvent(new Event('input', { bubbles: true }));
  flush();
}

/** Stubs `window.matchMedia` with a custom query matcher, restored on teardown. */
export function stubMatchMedia(matches: (query: string) => boolean) {
  const real = window.matchMedia.bind(window);
  stubDescriptor(window, 'matchMedia', {
    value: (query: string) => ({ ...real(query), matches: matches(query), media: query, addEventListener() {}, removeEventListener() {} }) as unknown as MediaQueryList,
    writable: true,
  });
}

/** Builds mock run records with `training` running runs, `queued` queued runs, and one completed run. */
export async function makeMockRuns(training: number, queued: number): Promise<Run[]> {
  const [any] = await new MockApi('normal', 0).runs();
  const run = (i: number, status: Run['status']) => ({ ...any!, id: `r${i}`, name: `run-${i}`, status, cloud: undefined }) as Run;
  return [
    ...Array.from({ length: training }, (_, i) => run(i, 'running')),
    ...Array.from({ length: queued }, (_, i) => run(training + i, 'queued')),
    run(99, 'completed'),
  ];
}
