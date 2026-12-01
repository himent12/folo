// Shared throw-safe LIFO DOM, event, and mock harness for chart tests.
import { flush, tick } from 'fw';
import { vi } from 'vitest';
import { render, type Rendered } from '../../../framework/testing';

/** Creates a full DOMRect object for bounding-box mocks. */
export const makeRect = (left: number, top: number, width: number, height: number): DOMRect =>
  ({ left, top, width, height, right: left + width, bottom: top + height, x: left, y: top, toJSON: () => ({}) }) as DOMRect;

/** Creates a per-test DOM/mock environment with throw-safe LIFO teardown. */
export function createChartEnv() {
  const views: Rendered[] = [];
  const cleanups: (() => void)[] = [];
  const targets: HTMLElement[] = [];
  const defer = (fn: () => void) => { cleanups.push(fn); };

  function patchProp<T extends object>(obj: T, prop: PropertyKey, desc: PropertyDescriptor) {
    const prev = Object.getOwnPropertyDescriptor(obj, prop);
    Object.defineProperty(obj, prop, { configurable: true, ...desc });
    defer(() => (prev ? Object.defineProperty(obj, prop, prev) : Reflect.deleteProperty(obj, prop)));
  }

  function mount(fn: () => JSX.Element, o: { width?: number; plotSelector?: string; protoWidth?: boolean } = {}) {
    const target = document.createElement('div');
    document.body.appendChild(target);
    targets.push(target);
    const runMount = () => {
      views.push(render(fn, target));
      if (o.width !== undefined && !o.protoWidth) {
        const plot = target.querySelector(o.plotSelector ?? '.plot')!;
        Object.defineProperty(plot, 'clientWidth', { configurable: true, value: o.width });
        plot.dispatchEvent(new Event('resize'));
      }
      flush();
    };
    if (o.protoWidth && o.width !== undefined) {
      const prev = Object.getOwnPropertyDescriptor(HTMLElement.prototype, 'clientWidth');
      Object.defineProperty(HTMLElement.prototype, 'clientWidth', { configurable: true, get: () => o.width });
      try {
        runMount();
        window.dispatchEvent(new Event('resize'));
        if (o.plotSelector) target.querySelector(o.plotSelector)?.dispatchEvent(new Event('resize'));
        flush();
      } finally {
        if (prev) Object.defineProperty(HTMLElement.prototype, 'clientWidth', prev);
        else Reflect.deleteProperty(HTMLElement.prototype, 'clientWidth');
      }
    } else {
      runMount();
    }
    return { target, view: views[views.length - 1]!, svg: target.querySelector<SVGSVGElement>('svg[aria-roledescription=chart]')! };
  }

  function withBlocker(el: HTMLElement, fn: () => void) {
    document.body.appendChild(el);
    try { fn(); } finally { el.remove(); }
  }

  function teardown() {
    let firstErr: unknown;
    const run = (fn: () => void) => { try { fn(); } catch (err) { firstErr ??= err; } };
    while (views.length) run(() => views.pop()!.unmount());
    run(() => vi.unstubAllGlobals());
    run(() => vi.restoreAllMocks());
    while (cleanups.length) run(() => cleanups.pop()!());
    while (targets.length) run(() => targets.pop()!.remove());
    if (firstErr !== undefined) throw firstErr;
  }

  return { mount, defer, patchProp, withBlocker, teardown };
}

export function sendKey(el: EventTarget, key: string, init: KeyboardEventInit = {}) {
  const ev = new KeyboardEvent('keydown', { key, bubbles: true, cancelable: true, ...init });
  el.dispatchEvent(ev);
  flush();
  return ev;
}
export async function sendKeyAsync(el: EventTarget, key: string, init: KeyboardEventInit = {}) {
  const ev = sendKey(el, key, init);
  await tick();
  await tick();
  return ev;
}
export function sendPtr(el: EventTarget, type: string, init: PointerEventInit = {}) {
  el.dispatchEvent(new PointerEvent(type, { bubbles: true, ...init }));
  flush();
}
export function tapAt(el: EventTarget, clientX: number, clientY = 50) {
  el.dispatchEvent(new PointerEvent('pointerdown', { pointerType: 'touch', clientX, clientY, bubbles: true }));
  el.dispatchEvent(new PointerEvent('pointerup', { pointerType: 'touch', clientX, clientY, bubbles: true }));
  flush();
}
