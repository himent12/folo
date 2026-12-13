// Shared test harness & DOM/reactive helpers for fw and Studio tests (vitest + happy-dom).
import { createRoot, effect, flush, render as mountRoot, tick } from 'fw';
import { afterEach, expect, vi } from 'vitest';

export interface Rendered {
  /** The element the component rendered into (appended to `document.body`). */
  container: HTMLElement;
  /** Disposes everything the component created and removes `container`. */
  unmount(): void;
}
export { flush, tick };

/** Renders `code()` into a fresh `<div>` in `document.body` (or into `target`); render effects have run. */
export function render(code: () => JSX.Element, target?: HTMLElement): Rendered {
  const container = target ?? document.body.appendChild(document.createElement('div'));
  const dispose = mountRoot(code, container);
  return { container, unmount() { dispose(); if (target === undefined) container.remove(); } };
}

/** Renders an HTML string's first child node (port of `createRawSnippet`). */
export function fromHTML(html: string): Node {
  const t = document.createElement('template');
  t.innerHTML = html.trim();
  return t.content.firstChild!;
}

export const html = (el: Element): string => el.innerHTML.replace(/<!---->/g, '');
export const attrs = (el: Element, keys: string[]): Record<string, string | null> => Object.fromEntries(keys.map((k) => [k, el.getAttribute(k)]));
export const expectSameNodes = (actual: readonly Node[], expected: readonly Node[]): void => {
  expect(actual).toHaveLength(expected.length);
  for (let i = 0; i < expected.length; i++) expect(actual[i]).toBe(expected[i]);
};

export function deferred<T>() {
  let resolve!: (v: T) => void, reject!: (e: unknown) => void;
  return { promise: new Promise<T>((res, rej) => ((resolve = res), (reject = rej))), resolve, reject };
}

export const advance = (ms = 0) => vi.advanceTimersByTimeAsync(ms);
export const until = <T,>(get: () => T, what = 'condition') =>
  vi.waitFor(() => { flush(); const v = get(); if (!v) throw new Error(`still waiting for ${what}`); return v as NonNullable<Exclude<T, false | 0 | ''>>; }, { timeout: 3000, interval: 10 });
export const settle = async (n = 5) => { for (let i = 0; i < n; i++) (await new Promise((r) => setTimeout(r, 0)), flush()); };

export function makeRect(left: number, top: number, width: number, height: number): DOMRect;
export function makeRect(b?: Partial<DOMRect>): DOMRect;
export function makeRect(a: number | Partial<DOMRect> = {}, top = 0, width = 0, height = 0): DOMRect {
  const b: Partial<DOMRect> = typeof a === 'number' ? { left: a, top, width, height } : a;
  const l = b.left ?? b.x ?? 0, t = b.top ?? b.y ?? 0, w = b.width ?? ((b.right ?? l) - l), h = b.height ?? ((b.bottom ?? t) - t);
  const r = { left: l, top: t, width: w, height: h, right: b.right ?? l + w, bottom: b.bottom ?? t + h, x: b.x ?? l, y: b.y ?? t };
  return { ...r, toJSON: () => r } as DOMRect;
}

export const fireKey = (el: EventTarget, key: string, init: KeyboardEventInit = {}): KeyboardEvent => {
  const e = new KeyboardEvent('keydown', { key, bubbles: true, cancelable: true, ...init });
  return (el.dispatchEvent(e), e);
};
export const pressKey = (el: EventTarget, key: string, init: KeyboardEventInit = {}) => { const e = fireKey(el, key, init); flush(); return e; };
export const pressKeyAsync = async (el: EventTarget, key: string, init: KeyboardEventInit = {}) => { const e = pressKey(el, key, init); await tick(); await tick(); return e; };
export const firePointer = (el: EventTarget, type: string, init: PointerEventInit = {}, doFlush = false) => {
  const r = el.dispatchEvent(new PointerEvent(type, { bubbles: true, ...init }));
  if (doFlush) flush();
  return r;
};
export const fireFocus = (el: EventTarget, type: 'focusin' | 'focusout', relatedTarget: EventTarget | null = null) =>
  el.dispatchEvent(new FocusEvent(type, { bubbles: true, relatedTarget }));
export const tapAt = (el: EventTarget, clientX: number, clientY = 50) => {
  firePointer(el, 'pointerdown', { pointerType: 'touch', clientX, clientY });
  firePointer(el, 'pointerup', { pointerType: 'touch', clientX, clientY }, true);
};
export const withBlocker = (el: HTMLElement, fn: () => void) => { document.body.appendChild(el); try { fn(); } finally { el.remove(); } };
export const typeInput = (el: HTMLInputElement, value: string) => { el.value = value; el.dispatchEvent(new Event('input', { bubbles: true })); flush(); };

type Watched<T> = T[] & { dispose(): void };
interface StubAnim { onfinish: (() => void) | null; cancel: ReturnType<typeof vi.fn>; currentTime: number; effect: unknown; keyframes: Keyframe[]; opts?: KeyframeAnimationOptions }
export interface ScopeOptions { autoAfterEach?: boolean; autoFlush?: boolean; restoreMocks?: boolean; afterMocks?: () => void }

/** Throw-safe LIFO test scope with DOM, reactive, timer, and mock helpers. */
export function createTestScope(opts: ScopeOptions = {}) {
  const cleanups: (() => void)[] = [], stateCleanups: (() => void)[] = [];
  const reset = () => {
    let firstErr: unknown, hasErr = false;
    const run = (fn: () => void) => { try { fn(); } catch (e) { if (!hasErr) { hasErr = true; firstErr = e; } } };
    while (cleanups.length) run(cleanups.pop()!);
    if (opts.restoreMocks) { run(() => vi.restoreAllMocks()); run(() => vi.unstubAllGlobals()); run(() => vi.useRealTimers()); }
    while (stateCleanups.length) run(stateCleanups.pop()!);
    if (opts.afterMocks) run(opts.afterMocks);
    if (hasErr) throw firstErr;
  };
  if (opts.autoAfterEach) afterEach(reset);

  const defer = (fn: () => void): (() => void) => {
    let done = false;
    const run = () => { if (!done) { done = true; fn(); } };
    cleanups.push(run);
    return run;
  };
  const deferState = (fn: () => void) => { stateCleanups.push(fn); };
  const subcase = <T,>(fn: () => T): T => {
    let result!: T, bodyErr: unknown, hasBodyErr = false, teardownErr: unknown, hasTeardownErr = false;
    try { result = fn(); } catch (e) { hasBodyErr = true; bodyErr = e; }
    try { reset(); } catch (e) { hasTeardownErr = true; teardownErr = e; }
    if (hasBodyErr) throw hasTeardownErr ? new AggregateError([bodyErr, teardownErr], 'subcase body and teardown both threw') : bodyErr;
    if (hasTeardownErr) throw teardownErr;
    return result;
  };
  const stubProp = <T extends object>(obj: T, key: PropertyKey, desc: PropertyDescriptor) => {
    const prev = Object.getOwnPropertyDescriptor(obj, key);
    Object.defineProperty(obj, key, { configurable: true, ...desc });
    defer(() => (prev ? Object.defineProperty(obj, key, prev) : Reflect.deleteProperty(obj, key)));
  };
  const hostEl = <K extends keyof HTMLElementTagNameMap>(tag: K, parent: Node = document.body): HTMLElementTagNameMap[K] => {
    const el = parent.appendChild(document.createElement(tag));
    return (defer(() => el.remove()), el);
  };
  const bodyDiv = (text?: string): HTMLDivElement => { const el = hostEl('div'); if (text !== undefined) el.append(text); return el; };
  const mount = (code: () => JSX.Element, target?: HTMLElement): { target: HTMLElement; container: HTMLElement; view: Rendered; unmount(): void } => {
    const host = target ?? document.body.appendChild(document.createElement('div'));
    const removeHost = target === undefined ? defer(() => host.remove()) : undefined;
    const view = render(code, host), dispose = defer(view.unmount);
    if (opts.autoFlush) flush();
    return { target: host, container: view.container, view, unmount() { try { dispose(); } finally { removeHost?.(); } } };
  };
  const root = (fn: (dispose: () => void) => void): (() => void) => { let stop!: () => void; return createRoot((d) => { stop = defer(d); fn(stop); return stop; }); };
  const watch = <T,>(fn: () => T): Watched<T> => {
    const seen = [] as unknown as Watched<T>;
    Object.defineProperty(seen, 'dispose', { value: root(() => effect(() => void seen.push(fn()))) });
    return (flush(), seen);
  };
  const spyOn = ((obj: object, key: PropertyKey) => {
    const spy = (vi.spyOn as (o: object, k: PropertyKey) => { mockRestore(): void })(obj, key);
    return (defer(() => spy.mockRestore()), spy);
  }) as typeof vi.spyOn;
  const stubMatchMedia = (match: boolean | ((query: string) => boolean) = false) => {
    let flag = typeof match === 'boolean' ? match : false;
    const listeners = new Set<(e: Event) => void>();
    const notify = (doFlush = typeof match === 'function') => { for (const fn of [...listeners]) fn(new Event('change')); if (doFlush) flush(); };
    stubProp(window, 'matchMedia', {
      value: (media: string) => ({ media, get matches() { return typeof match === 'function' ? match(media) : flag; }, addEventListener: (_: string, fn: (e: Event) => void) => listeners.add(fn), removeEventListener: (_: string, fn: (e: Event) => void) => listeners.delete(fn) }) as unknown as MediaQueryList,
      writable: true,
    });
    return { listeners, set(next: boolean, fire = false) { flag = next; if (fire) notify(false); }, notify };
  };
  const stubResizeObserver = () => {
    const callbacks: ResizeObserverCallback[] = [], disconnect = vi.fn();
    stubProp(globalThis, 'ResizeObserver', { value: class { constructor(cb: ResizeObserverCallback) { callbacks.push(cb); } observe() {} unobserve() {} disconnect = disconnect; }, writable: true });
    return { callbacks, disconnect, trigger: (i = 0) => callbacks[i]?.([], {} as ResizeObserver) };
  };
  const stubDialog = (d: { dispatchClose?: boolean; scrollIntoView?: boolean } = {}) => {
    if (!HTMLDialogElement.prototype.showModal) stubProp(HTMLDialogElement.prototype, 'showModal', { value(this: HTMLDialogElement) { this.open = true; }, writable: true });
    if (!HTMLDialogElement.prototype.close) stubProp(HTMLDialogElement.prototype, 'close', { value(this: HTMLDialogElement) { this.open = false; if (d.dispatchClose) this.dispatchEvent(new Event('close')); }, writable: true });
    if (d.scrollIntoView && !Element.prototype.scrollIntoView) stubProp(Element.prototype, 'scrollIntoView', { value() {}, writable: true });
  };
  const setViewportWidth = (width: number) => {
    const prev = window.innerWidth, set = (w: number) => (window as unknown as { happyDOM: { setViewport(v: { width: number }): void } }).happyDOM.setViewport({ width: w });
    set(width); defer(() => set(prev));
  };
  const stubRaf = (startNow = 1000) => {
    const queue = new Map<number, FrameRequestCallback>(); let nextId = 1, fakeNow = startNow;
    const origRaf = globalThis.requestAnimationFrame, origCancel = globalThis.cancelAnimationFrame;
    const nowSpy = vi.spyOn(performance, 'now').mockImplementation(() => fakeNow), cancel = vi.fn((id: number) => { queue.delete(id); });
    globalThis.requestAnimationFrame = ((cb: FrameRequestCallback) => { const id = nextId++; queue.set(id, cb); return id; }) as typeof requestAnimationFrame;
    globalThis.cancelAnimationFrame = cancel as typeof cancelAnimationFrame;
    defer(() => { nowSpy.mockRestore(); globalThis.requestAnimationFrame = origRaf; globalThis.cancelAnimationFrame = origCancel; });
    const runAll = () => { const batch = [...queue.values()]; queue.clear(); for (const cb of batch) cb(fakeNow); };
    return { queue, cancel, step(ms: number) { fakeNow += ms; runAll(); }, flush() { runAll(); flush(); } };
  };
  const stubAnimate = (el: Element): StubAnim[] => {
    const anims: StubAnim[] = [];
    (el as unknown as { animate: (k: Keyframe[], opts?: KeyframeAnimationOptions) => StubAnim }).animate = (keyframes, o) => {
      const a: StubAnim = { onfinish: null, cancel: vi.fn(), currentTime: 0, effect: {}, keyframes, opts: o };
      return (anims.push(a), a);
    };
    return anims;
  };
  const spyPropWrites = (target: object, prop: string, proto: object = target) => {
    const desc = Object.getOwnPropertyDescriptor(proto, prop)!, values: unknown[] = [];
    Object.defineProperty(target, prop, { configurable: true, get() { return desc.get!.call(this); }, set(v: unknown) { values.push(v); desc.set!.call(this, v); } });
    defer(() => { if (target === proto) Object.defineProperty(proto, prop, desc); else delete (target as Record<string, unknown>)[prop]; });
    return values;
  };
  const mountChart = (fn: () => JSX.Element, o: { width?: number; plotSelector?: string; protoWidth?: boolean } = {}) => {
    const target = hostEl('div');
    const run = () => {
      const m = mount(fn, target);
      if (o.width !== undefined && !o.protoWidth) { const plot = target.querySelector(o.plotSelector ?? '.plot')!; Object.defineProperty(plot, 'clientWidth', { configurable: true, value: o.width }); plot.dispatchEvent(new Event('resize')); }
      return (flush(), m);
    };
    let m!: ReturnType<typeof mount>;
    if (o.protoWidth && o.width !== undefined) {
      const prev = Object.getOwnPropertyDescriptor(HTMLElement.prototype, 'clientWidth');
      Object.defineProperty(HTMLElement.prototype, 'clientWidth', { configurable: true, get: () => o.width });
      try { m = run(); window.dispatchEvent(new Event('resize')); if (o.plotSelector) target.querySelector(o.plotSelector)?.dispatchEvent(new Event('resize')); flush(); }
      finally { if (prev) Object.defineProperty(HTMLElement.prototype, 'clientWidth', prev); else Reflect.deleteProperty(HTMLElement.prototype, 'clientWidth'); }
    } else m = run();
    return { target, view: m.view, svg: target.querySelector<SVGSVGElement>('svg[aria-roledescription=chart]')! };
  };

  return { reset, resetSubcase: reset, subcase, defer, deferState, stubProp, hostEl, bodyDiv, mount, mountChart, root, watch, spyOn, stubMatchMedia, stubResizeObserver, stubDialog, setViewportWidth, stubRaf, stubAnimate, spyPropWrites };
}

/** Pre-configured test scope for `framework/runtime/*.test.*`. */
export const useRuntimeTest = () => createTestScope({ autoAfterEach: true });
