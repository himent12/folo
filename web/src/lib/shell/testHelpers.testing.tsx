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
export const onShellTeardown = (fn: () => void) => void cleanups.push(fn);

export function teardownShell() {
  let firstErr: unknown;
  const run = (fn: () => void) => { try { fn(); } catch (err) { firstErr ??= err; } };
  while (cleanups.length) run(cleanups.pop()!);
  for (const fn of [
    () => vi.restoreAllMocks(), () => vi.unstubAllGlobals(), () => vi.useRealTimers(),
    () => { for (const t of [...toast.items]) toast.dismiss(t.id); toast.hold(false); },
    revokePendingBlobUrls,
    () => {
      watched.runs = undefined; watched.since = null; pageCommandList.items = [];
      keyPrefs.singleKeys = true; gChord.set(false); localStorage.removeItem('folo.palette.recent');
    },
  ]) run(fn);
  if (firstErr !== undefined) throw firstErr;
}

export function stubDescriptor<T extends object, K extends keyof T>(obj: T, key: K, desc: PropertyDescriptor) {
  const prev = Object.getOwnPropertyDescriptor(obj, key);
  Object.defineProperty(obj, key, { configurable: true, ...desc });
  onShellTeardown(() => (prev ? Object.defineProperty(obj, key, prev) : Reflect.deleteProperty(obj, key)));
}

export function saveHub() {
  const snap = { api: hub.api, mode: hub.mode, features: hub.features, epoch: hub.epoch, version: hub.version, demoError: hub.demoError, demoSlow: hub.demoSlow };
  onShellTeardown(() => Object.assign(hub, snap));
}

export function stubHubMock(scenario: Scenario = 'normal'): MockApi {
  saveHub();
  const api = new MockApi(scenario, 0);
  hub.api = api; hub.mode = 'mock';
  return api;
}

export function hostEl<K extends keyof HTMLElementTagNameMap>(tag: K, parent: Node = document.body): HTMLElementTagNameMap[K] {
  const el = parent.appendChild(document.createElement(tag));
  onShellTeardown(() => el.remove());
  return el;
}

export function mountShell(code: () => JSX.Element, target?: HTMLElement): { target: HTMLElement; view: Rendered; unmount(): void } {
  const host = target ?? hostEl('div');
  let alive = true;
  const view = render(code, host);
  const unmount = () => { if (alive) (alive = false, view.unmount()); };
  onShellTeardown(unmount);
  flush();
  return { target: host, view, unmount };
}

export function stubDialogEnv() {
  if (!HTMLDialogElement.prototype.showModal) stubDescriptor(HTMLDialogElement.prototype, 'showModal', { value(this: HTMLDialogElement) { this.open = true; }, writable: true });
  if (!HTMLDialogElement.prototype.close) stubDescriptor(HTMLDialogElement.prototype, 'close', { value(this: HTMLDialogElement) { this.open = false; this.dispatchEvent(new Event('close')); }, writable: true });
  if (!Element.prototype.scrollIntoView) stubDescriptor(Element.prototype, 'scrollIntoView', { value() {}, writable: true });
}

export const fireKey = (el: EventTarget, key: string, init: KeyboardEventInit = {}) => {
  const e = new KeyboardEvent('keydown', { key, bubbles: true, cancelable: true, ...init });
  el.dispatchEvent(e);
  return e;
};
export const pressKey = (el: EventTarget, key: string, init: KeyboardEventInit = {}) => { const e = fireKey(el, key, init); flush(); return e; };
export const typeInput = (el: HTMLInputElement, value: string) => { el.value = value; el.dispatchEvent(new Event('input', { bubbles: true })); flush(); };

export function stubMatchMedia(matches: (query: string) => boolean) {
  const real = window.matchMedia.bind(window);
  stubDescriptor(window, 'matchMedia', {
    value: (query: string) => ({ ...real(query), matches: matches(query), media: query, addEventListener() {}, removeEventListener() {} }) as unknown as MediaQueryList,
    writable: true,
  });
}

export async function makeMockRuns(training: number, queued: number): Promise<Run[]> {
  const [any] = await new MockApi('normal', 0).runs();
  const run = (i: number, status: Run['status']) => ({ ...any!, id: `r${i}`, name: `run-${i}`, status, cloud: undefined }) as Run;
  return [...Array.from({ length: training }, (_, i) => run(i, 'running')), ...Array.from({ length: queued }, (_, i) => run(training + i, 'queued')), run(99, 'completed')];
}
