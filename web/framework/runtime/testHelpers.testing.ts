// Shared test helpers for fw runtime tests: throw-safe LIFO teardown (`afterEach` + `resetSubcase`),
// reactive watchers, and DOM/mock stubs (`matchMedia`, `requestAnimationFrame`, `Element.animate`, property spies).
import { afterEach, expect, vi } from 'vitest';
import { createRoot, effect, flush } from './core';
import { render, type Rendered } from '../testing';

export type Watched<T> = T[] & { dispose(): void };
export interface StubAnim {
  onfinish: (() => void) | null;
  cancel: ReturnType<typeof vi.fn>;
  currentTime: number;
  effect: unknown;
  keyframes: Keyframe[];
  opts?: KeyframeAnimationOptions;
}

export const html = (el: Element): string => el.innerHTML.replace(/<!---->/g, '');
export const attrs = (el: Element, keys: string[]): Record<string, string | null> =>
  Object.fromEntries(keys.map((k) => [k, el.getAttribute(k)]));

/** Asserts two node lists have identical length and reference-equal (`toBe`) elements. */
export function expectSameNodes(actual: readonly Node[], expected: readonly Node[]): void {
  expect(actual).toHaveLength(expected.length);
  for (let i = 0; i < expected.length; i++) expect(actual[i]).toBe(expected[i]);
}

export function useRuntimeTest() {
  const cleanups: (() => void)[] = [];

  const resetSubcase = () => {
    let firstErr: unknown, hasErr = false;
    while (cleanups.length > 0) {
      try { cleanups.pop()!(); } catch (e) { if (!hasErr) { hasErr = true; firstErr = e; } }
    }
    if (hasErr) throw firstErr;
  };
  afterEach(resetSubcase);

  const subcase = <T>(fn: () => T): T => {
    let result!: T, bodyErr: unknown, hasBodyErr = false, teardownErr: unknown, hasTeardownErr = false;
    try { result = fn(); } catch (e) { hasBodyErr = true; bodyErr = e; }
    try { resetSubcase(); } catch (e) { hasTeardownErr = true; teardownErr = e; }
    if (hasBodyErr) throw hasTeardownErr ? new AggregateError([bodyErr, teardownErr], 'subcase body and teardown both threw') : bodyErr;
    if (hasTeardownErr) throw teardownErr;
    return result;
  };

  const defer = (fn: () => void): (() => void) => {
    let done = false;
    const run = () => { if (!done) { done = true; fn(); } };
    cleanups.push(run);
    return run;
  };

  const root = (fn: (dispose: () => void) => void): (() => void) => {
    let stop!: () => void;
    return createRoot((d) => { stop = defer(d); fn(stop); return stop; });
  };

  const watch = <T>(fn: () => T): Watched<T> => {
    const seen = [] as unknown as Watched<T>;
    const dispose = root(() => effect(() => void seen.push(fn())));
    Object.defineProperty(seen, 'dispose', { value: dispose });
    flush();
    return seen;
  };

  const mount = (code: () => JSX.Element, target?: HTMLElement): Rendered => {
    const ownHost = target === undefined;
    const host = target ?? document.body.appendChild(document.createElement('div'));
    const removeHost = ownHost ? defer(() => host.remove()) : undefined;
    const r = render(code, host);
    const dispose = defer(r.unmount);
    return {
      container: r.container,
      unmount() { try { dispose(); } finally { removeHost?.(); } },
    };
  };

  const bodyDiv = (text?: string): HTMLDivElement => {
    const el = document.body.appendChild(document.createElement('div'));
    if (text !== undefined) el.append(text);
    defer(() => el.remove());
    return el;
  };

  const spyOn = ((obj: object, key: PropertyKey) => {
    const spy = (vi.spyOn as (o: object, k: PropertyKey) => { mockRestore(): void })(obj, key);
    defer(() => spy.mockRestore());
    return spy;
  }) as typeof vi.spyOn;

  const stubMatchMedia = (initial = false) => {
    let matches = initial;
    const listeners = new Set<() => void>();
    const fake = (media: string) => ({
      media,
      get matches() { return matches; },
      addEventListener: (_: string, fn: () => void) => listeners.add(fn),
      removeEventListener: (_: string, fn: () => void) => listeners.delete(fn),
    }) as unknown as MediaQueryList;
    const spy = vi.spyOn(window, 'matchMedia').mockImplementation(fake);
    defer(() => spy.mockRestore());
    return {
      listeners,
      set(next: boolean, notify = false) { matches = next; if (notify) for (const fn of [...listeners]) fn(); },
      notify() { for (const fn of [...listeners]) fn(); },
    };
  };

  const stubRaf = (startNow = 1000) => {
    const queue = new Map<number, FrameRequestCallback>();
    let nextId = 1, fakeNow = startNow;
    const origRaf = globalThis.requestAnimationFrame, origCancel = globalThis.cancelAnimationFrame;
    const nowSpy = vi.spyOn(performance, 'now').mockImplementation(() => fakeNow);
    globalThis.requestAnimationFrame = ((cb: FrameRequestCallback) => { const id = nextId++; queue.set(id, cb); return id; }) as typeof requestAnimationFrame;
    globalThis.cancelAnimationFrame = ((id: number) => { queue.delete(id); }) as typeof cancelAnimationFrame;
    defer(() => { nowSpy.mockRestore(); globalThis.requestAnimationFrame = origRaf; globalThis.cancelAnimationFrame = origCancel; });
    return {
      queue,
      step(ms: number) {
        fakeNow += ms;
        const batch = [...queue.values()];
        queue.clear();
        for (const cb of batch) cb(fakeNow);
      },
    };
  };

  const stubAnimate = (el: Element): StubAnim[] => {
    const anims: StubAnim[] = [];
    (el as unknown as { animate: (k: Keyframe[], opts?: KeyframeAnimationOptions) => StubAnim }).animate = (keyframes, opts) => {
      const a: StubAnim = { onfinish: null, cancel: vi.fn(), currentTime: 0, effect: {}, keyframes, opts };
      anims.push(a);
      return a;
    };
    return anims;
  };

  const spyPropWrites = (target: object, prop: string, proto: object = target) => {
    const desc = Object.getOwnPropertyDescriptor(proto, prop)!;
    const values: unknown[] = [];
    Object.defineProperty(target, prop, {
      configurable: true,
      get() { return desc.get!.call(this); },
      set(v: unknown) { values.push(v); desc.set!.call(this, v); },
    });
    defer(() => {
      if (target === proto) Object.defineProperty(proto, prop, desc);
      else delete (target as Record<string, unknown>)[prop];
    });
    return values;
  };

  return { resetSubcase, subcase, defer, root, watch, mount, bodyDiv, spyOn, stubMatchMedia, stubRaf, stubAnimate, spyPropWrites };
}
