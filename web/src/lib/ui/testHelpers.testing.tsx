// Shared throw-safe LIFO test harness, DOM/event/stub helpers, and fixtures for `src/lib/ui/` tests.
import { flush, render, type Rendered } from '../../../framework/testing';
import { vi } from 'vitest';
import InfoButton from './InfoButton';
import Panel from './Panel';
import { toast } from './toast';

const cleanups: (() => void)[] = [];
const pendingBlobUrls = new Set<string>();

/** Registers a cleanup callback run in LIFO order by `teardownUi()`. */
export const onTeardown = (fn: () => void) => { cleanups.push(fn); };

/** Revokes any tracked blob URLs created during a test. */
export function revokePendingBlobUrls() {
  for (const url of [...pendingBlobUrls]) {
    try { URL.revokeObjectURL(url); } catch { /* ignore */ }
    pendingBlobUrls.delete(url);
  }
}

/** Throw-safe LIFO teardown: unmounts views and restores stubs BEFORE resetting timers, mocks, and toasts. */
export function teardownUi() {
  let firstErr: unknown;
  const run = (fn: () => void) => { try { fn(); } catch (err) { firstErr ??= err; } };
  while (cleanups.length) run(cleanups.pop()!);
  run(() => { toast.hold(false); for (const t of [...toast.items]) toast.dismiss(t.id); });
  run(revokePendingBlobUrls);
  run(() => vi.restoreAllMocks());
  run(() => vi.unstubAllGlobals());
  run(() => vi.useRealTimers());
  if (firstErr !== undefined) throw firstErr;
}

/** Replaces an own property descriptor on `obj` and restores the exact original descriptor in LIFO teardown. */
export function stubDescriptor<T extends object, K extends keyof T>(obj: T, key: K, desc: PropertyDescriptor) {
  const prev = Object.getOwnPropertyDescriptor(obj, key);
  Object.defineProperty(obj, key, { configurable: true, ...desc });
  onTeardown(() => (prev ? Object.defineProperty(obj, key, prev) : Reflect.deleteProperty(obj, key)));
}

/** Appends a new element to `document.body` (or `parent`) and removes it in LIFO teardown. */
export function hostEl<K extends keyof HTMLElementTagNameMap>(tag: K, parent: Node = document.body): HTMLElementTagNameMap[K] {
  const el = document.createElement(tag);
  parent.appendChild(el);
  onTeardown(() => el.remove());
  return el;
}

/** Mounts a component into a fresh host (or `target`), tracks unmount in LIFO teardown before `flush()`, and returns `{ target, view, unmount }`. */
export function mountUi(code: () => JSX.Element, target?: HTMLElement): { target: HTMLElement; view: Rendered; unmount(): void } {
  const host = target ?? hostEl('div');
  let alive = true;
  const view = render(code, host);
  const unmount = () => { if (alive) ((alive = false), view.unmount()); };
  onTeardown(unmount);
  flush();
  return { target: host, view, unmount };
}

/** Dispatches a bubbling, cancelable `keydown` event on `el` and returns it. */
export function fireKey(el: EventTarget, key: string, init: KeyboardEventInit = {}): KeyboardEvent {
  const e = new KeyboardEvent('keydown', { key, bubbles: true, cancelable: true, ...init });
  el.dispatchEvent(e);
  return e;
}

/** Dispatches a `PointerEvent` on `el`. */
export const firePointer = (el: EventTarget, type: string, init: PointerEventInit = {}) =>
  el.dispatchEvent(new PointerEvent(type, { bubbles: true, ...init }));

/** Dispatches a bubbling `FocusEvent` on `el`. */
export const fireFocus = (el: EventTarget, type: 'focusin' | 'focusout', relatedTarget: EventTarget | null = null) =>
  el.dispatchEvent(new FocusEvent(type, { bubbles: true, relatedTarget }));

/** Builds a `DOMRect` from partial coordinates/dimensions. */
export function makeRect(b: Partial<DOMRect> = {}): DOMRect {
  const left = b.left ?? b.x ?? 0;
  const top = b.top ?? b.y ?? 0;
  const width = b.width ?? ((b.right ?? left) - left);
  const height = b.height ?? ((b.bottom ?? top) - top);
  const r = { left, top, width, height, right: b.right ?? left + width, bottom: b.bottom ?? top + height, x: b.x ?? left, y: b.y ?? top };
  return { ...r, toJSON: () => r } as DOMRect;
}

/** Stubs `globalThis.ResizeObserver` with manual callback control and restores the exact descriptor on teardown. */
export function stubResizeObserver() {
  const callbacks: ResizeObserverCallback[] = [];
  const disconnect = vi.fn();
  class FakeResizeObserver {
    constructor(cb: ResizeObserverCallback) { callbacks.push(cb); }
    observe() {}
    unobserve() {}
    disconnect = disconnect;
  }
  stubDescriptor(globalThis, 'ResizeObserver', { value: FakeResizeObserver, writable: true });
  return { callbacks, disconnect, trigger: (i = 0) => callbacks[i]?.([], {} as ResizeObserver) };
}

/** Stubs `window.matchMedia` with a controllable matcher and change notifier, restored on teardown. */
export function stubMatchMedia(matches: (query: string) => boolean) {
  const listeners = new Set<(e: Event) => void>();
  stubDescriptor(window, 'matchMedia', {
    value: (query: string) =>
      ({
        get matches() { return matches(query); },
        media: query,
        addEventListener: (_: string, fn: (e: Event) => void) => listeners.add(fn),
        removeEventListener: (_: string, fn: (e: Event) => void) => listeners.delete(fn),
      }) as unknown as MediaQueryList,
    writable: true,
  });
  return { notify() { for (const fn of listeners) fn(new Event('change')); flush(); } };
}

/** Sets happy-dom viewport width and restores the prior width in LIFO teardown. */
export function setViewportWidth(width: number) {
  const prev = window.innerWidth;
  const set = (w: number) => (window as unknown as { happyDOM: { setViewport(v: { width: number }): void } }).happyDOM.setViewport({ width: w });
  set(width);
  onTeardown(() => set(prev));
}

/** Ensures `HTMLDialogElement.prototype.showModal` and `.close` exist in happy-dom, restored on teardown. */
export function stubDialogPolyfill() {
  if (!HTMLDialogElement.prototype.showModal) stubDescriptor(HTMLDialogElement.prototype, 'showModal', { value(this: HTMLDialogElement) { this.open = true; }, writable: true });
  if (!HTMLDialogElement.prototype.close) stubDescriptor(HTMLDialogElement.prototype, 'close', { value(this: HTMLDialogElement) { this.open = false; }, writable: true });
}

/** Chart panel fixture with a header `InfoButton chart` for phone/breakpoint tests. */
export function InfoPanel() {
  return (
    <Panel title="Box size" actions={() => <InfoButton chart label="How box size is measured" text="Size = √(box area ÷ image area)." />}>
      <p class="readout">44,433 boxes</p>
    </Panel>
  );
}
