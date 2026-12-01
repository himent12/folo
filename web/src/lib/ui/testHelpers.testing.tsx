// Shared throw-safe LIFO test harness, DOM/event/stub helpers, and fixtures for `src/lib/ui/` tests.
import { flush, render, type Rendered } from '../../../framework/testing';
import { vi } from 'vitest';
import { revokePendingBlobUrls } from '$lib/tableExport';
import InfoButton from './InfoButton';
import Panel from './Panel';
import { toast } from './toast';

const cleanups: (() => void)[] = [];
export const onTeardown = (fn: () => void) => { cleanups.push(fn); };

/** Throw-safe LIFO teardown: unmounts views and restores stubs BEFORE resetting mocks, globals, timers, toasts, and blobs. */
export function teardownUi() {
  let firstErr: unknown;
  const run = (fn: () => void) => { try { fn(); } catch (err) { firstErr ??= err; } };
  while (cleanups.length) run(cleanups.pop()!);
  run(() => vi.restoreAllMocks());
  run(() => vi.unstubAllGlobals());
  run(() => vi.useRealTimers());
  run(() => { for (const t of [...toast.items]) toast.dismiss(t.id); toast.hold(false); });
  run(revokePendingBlobUrls);
  if (firstErr !== undefined) throw firstErr;
}

export function stubDescriptor<T extends object, K extends keyof T>(obj: T, key: K, desc: PropertyDescriptor) {
  const prev = Object.getOwnPropertyDescriptor(obj, key);
  Object.defineProperty(obj, key, { configurable: true, ...desc });
  onTeardown(() => (prev ? Object.defineProperty(obj, key, prev) : Reflect.deleteProperty(obj, key)));
}

export function hostEl<K extends keyof HTMLElementTagNameMap>(tag: K, parent: Node = document.body): HTMLElementTagNameMap[K] {
  const el = document.createElement(tag);
  parent.appendChild(el);
  onTeardown(() => el.remove());
  return el;
}

export function mountUi(code: () => JSX.Element, target?: HTMLElement): { target: HTMLElement; view: Rendered; unmount(): void } {
  const host = target ?? hostEl('div');
  let alive = true;
  const view = render(code, host);
  const unmount = () => { if (alive) (alive = false, view.unmount()); };
  onTeardown(unmount);
  flush();
  return { target: host, view, unmount };
}

export function fireKey(el: EventTarget, key: string, init: KeyboardEventInit = {}): KeyboardEvent {
  const e = new KeyboardEvent('keydown', { key, bubbles: true, cancelable: true, ...init });
  el.dispatchEvent(e);
  return e;
}
export const firePointer = (el: EventTarget, type: string, init: PointerEventInit = {}) => el.dispatchEvent(new PointerEvent(type, { bubbles: true, ...init }));
export const fireFocus = (el: EventTarget, type: 'focusin' | 'focusout', relatedTarget: EventTarget | null = null) => el.dispatchEvent(new FocusEvent(type, { bubbles: true, relatedTarget }));

export function makeRect(b: Partial<DOMRect> = {}): DOMRect {
  const left = b.left ?? b.x ?? 0, top = b.top ?? b.y ?? 0;
  const width = b.width ?? ((b.right ?? left) - left), height = b.height ?? ((b.bottom ?? top) - top);
  const r = { left, top, width, height, right: b.right ?? left + width, bottom: b.bottom ?? top + height, x: b.x ?? left, y: b.y ?? top };
  return { ...r, toJSON: () => r } as DOMRect;
}

export function stubResizeObserver() {
  const callbacks: ResizeObserverCallback[] = [], disconnect = vi.fn();
  class FakeResizeObserver {
    constructor(cb: ResizeObserverCallback) { callbacks.push(cb); }
    observe() {} unobserve() {} disconnect = disconnect;
  }
  stubDescriptor(globalThis, 'ResizeObserver', { value: FakeResizeObserver, writable: true });
  return { callbacks, disconnect, trigger: (i = 0) => callbacks[i]?.([], {} as ResizeObserver) };
}

export function stubMatchMedia(matches: (query: string) => boolean) {
  const listeners = new Set<(e: Event) => void>();
  stubDescriptor(window, 'matchMedia', {
    value: (query: string) => ({
      get matches() { return matches(query); },
      media: query,
      addEventListener: (_: string, fn: (e: Event) => void) => listeners.add(fn),
      removeEventListener: (_: string, fn: (e: Event) => void) => listeners.delete(fn),
    }) as unknown as MediaQueryList,
    writable: true,
  });
  return { notify() { for (const fn of listeners) fn(new Event('change')); flush(); } };
}

export function setViewportWidth(width: number) {
  const prev = window.innerWidth;
  const set = (w: number) => (window as unknown as { happyDOM: { setViewport(v: { width: number }): void } }).happyDOM.setViewport({ width: w });
  set(width);
  onTeardown(() => set(prev));
}

export function stubDialogPolyfill() {
  if (!HTMLDialogElement.prototype.showModal) stubDescriptor(HTMLDialogElement.prototype, 'showModal', { value(this: HTMLDialogElement) { this.open = true; }, writable: true });
  if (!HTMLDialogElement.prototype.close) stubDescriptor(HTMLDialogElement.prototype, 'close', { value(this: HTMLDialogElement) { this.open = false; }, writable: true });
}

export function InfoPanel() {
  return (
    <Panel title="Box size" actions={() => <InfoButton chart label="How box size is measured" text="Size = √(box area ÷ image area)." />}>
      <p class="readout">44,433 boxes</p>
    </Panel>
  );
}
