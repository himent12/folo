// Transitions (port of svelte/transition) and `Tween` (port of svelte/motion).

import { effectNow, isReader, onCleanup, renderEffect, signal, untrack, type Signal } from './core';
import { setLeave } from './dom';

export type EasingFunction = (t: number) => number;
export interface TransitionConfig {
  delay?: number;
  duration?: number;
  easing?: EasingFunction;
  css?: (t: number, u: number) => string;
  tick?: (t: number, u: number) => void;
}
export type TransitionFn<P = unknown> = (node: Element, params: P, options: { direction: 'in' | 'out' | 'both' }) => TransitionConfig;

/** `t` unchanged. */
export const linear: EasingFunction = (t) => t;
/** Svelte's `cubicOut`. */
export const cubicOut: EasingFunction = (t) => { const f = t - 1.0; return f * f * f + 1.0; };
/** Svelte's `cubicInOut`. */
export const cubicInOut: EasingFunction = (t) => (t < 0.5 ? 4.0 * t * t * t : 0.5 * Math.pow(2.0 * t - 2.0, 3.0) + 1.0);

function splitUnit(value: number | string): [number, string] {
  const m = typeof value === 'string' && value.match(/^\s*(-?[\d.]+)([^\s]*)\s*$/);
  return m ? [parseFloat(m[1]!), m[2] || 'px'] : [value as number, 'px'];
}

export interface FadeParams { delay?: number; duration?: number; easing?: EasingFunction }
export interface FlyParams extends FadeParams { x?: number | string; y?: number | string; opacity?: number }

/** Fades opacity from 0 (port of svelte/transition `fade`). */
export function fade(node: Element, { delay = 0, duration = 400, easing = linear }: FadeParams = {}): TransitionConfig {
  const o = +getComputedStyle(node).opacity;
  return { delay, duration, easing, css: (t) => `opacity: ${t * o}` };
}

/** Slides from an offset while fading (port of svelte/transition `fly`). */
export function fly(node: Element, { delay = 0, duration = 400, easing = cubicOut, x = 0, y = 0, opacity = 0 }: FlyParams = {}): TransitionConfig {
  const style = getComputedStyle(node);
  const targetOpacity = +style.opacity;
  const transform = style.transform === 'none' ? '' : style.transform;
  const od = targetOpacity * (1 - opacity);
  const [xValue, xUnit] = splitUnit(x), [yValue, yUnit] = splitUnit(y);
  return {
    delay,
    duration,
    easing,
    css: (t, u) => `\n\t\t\ttransform: ${transform} translate(${(1 - t) * xValue}${xUnit}, ${(1 - t) * yValue}${yUnit});\n\t\t\topacity: ${targetOpacity - od * u}`,
  };
}

// ---------------------------------------------------------------------------------------------------------------------
// Branch transition scopes

interface Manager { out?: (done: () => void) => (() => void) | void }
export interface Branch { t: Manager[] | null }
export type BranchTransitions = Manager[] | null;

const savedActive: boolean[] = [];
const savedManagers: (Manager[] | null)[] = [];
const savedIntro: boolean[] = [];
let branchDepth = 0, branchActive = false, branchManagers: Manager[] | null = null, intro = false;

/** Internal: starts a zero-allocation transition-tracking scope for a control-flow branch. */
export function enterBranch(introOk: boolean, track = true): void {
  savedActive[branchDepth] = branchActive;
  savedManagers[branchDepth] = branchManagers;
  savedIntro[branchDepth] = intro;
  branchDepth++;
  branchActive = track;
  branchManagers = null;
  intro = introOk;
}

/** Internal: ends the current branch scope and returns registered transitions (or `null`). */
export function exitBranch(): BranchTransitions {
  const t = branchManagers;
  branchDepth--;
  branchActive = savedActive[branchDepth]!;
  branchManagers = savedManagers[branchDepth]!;
  savedManagers[branchDepth] = null;
  intro = savedIntro[branchDepth]!;
  return t;
}

function collect(value: unknown, out: Node[], inRun = false): void {
  if (value instanceof Node) out.push(value);
  else if (Array.isArray(value)) for (const v of value) collect(v, out, inRun);
  else if (isReader(value) && (inRun || (value as { $$run?: 1 }).$$run === 1)) collect(untrack(value), out, true);
}

/** Internal: holds `value`'s top nodes in the DOM until all outro transitions in `b` finish. */
export function leaveBranch(b: Branch | BranchTransitions, value: unknown): boolean {
  const list = b === null ? null : Array.isArray(b) ? b : b.t;
  if (list === null || list.length === 0) return false;
  const outs = list.filter((m) => m.out);
  if (outs.length === 0) return false;
  const nodes: Node[] = [];
  collect(value, nodes);
  if (nodes.length === 0) return false;
  let remaining = outs.length, started = false, finished = false, cancelled = false;
  const dones: (() => void)[] = [], aborts: (() => void)[] = [];
  const start = () => {
    if (started || cancelled) return;
    started = true;
    for (const m of outs) {
      const abort = m.out!(() => {
        if (cancelled) return;
        if (--remaining === 0) { finished = true; for (const d of dones) d(); }
      });
      if (typeof abort === 'function') aborts.push(abort);
    }
  };
  const cancel = () => {
    if (finished || cancelled) return;
    cancelled = true;
    for (const a of aborts) a();
    aborts.length = 0;
  };
  for (const n of nodes) setLeave(n, (done) => { if (finished) done(); else dones.push(done); start(); return cancel; });
  return true;
}

// ---------------------------------------------------------------------------------------------------------------------
// Web Animations transition engine

interface Animation { abort(): void; deactivate(): void; t(): number }
const noop = () => {};

function toKeyframe(css: string): Keyframe {
  const keyframe: Keyframe = {};
  for (const part of css.split(';')) {
    const colon = part.indexOf(':');
    if (colon <= 0) continue;
    const property = part.slice(0, colon).trim();
    if (property) keyframe[property.replace(/-([a-z])/g, (_, c: string) => c.toUpperCase())] = part.slice(colon + 1).trim();
  }
  return keyframe;
}

function animate(
  el: Element,
  options: TransitionConfig,
  counterpart: Animation | undefined,
  t2: number,
  onFinish: () => void,
  shouldAbort?: () => boolean,
): Animation {
  const isIntro = t2 === 1;
  let aborted = false;
  counterpart?.deactivate();
  if (!options.duration && !options.delay) { onFinish(); return { abort: noop, deactivate: noop, t: () => t2 }; }
  const { delay = 0, css, tick, easing = linear } = options;
  let animation: globalThis.Animation | undefined;
  let getT = () => 1 - t2;
  let finish = onFinish;
  queueMicrotask(() => {
    if (aborted || shouldAbort?.()) { aborted = true; return; }
    if (typeof el.animate !== 'function') { getT = () => t2; tick?.(t2, 1 - t2); finish(); return; }
    const first: Keyframe[] = [];
    if (isIntro && counterpart === undefined) {
      tick?.(0, 1);
      if (css) { const k = toKeyframe(css(0, 1)); first.push(k, k); }
    }
    animation = el.animate(first, { duration: delay, fill: 'forwards' });
    animation.finished?.catch(noop);
    animation.onfinish = () => {
      if (aborted) return;
      animation!.cancel();
      const t1 = counterpart?.t() ?? 1 - t2;
      counterpart?.abort();
      const delta = t2 - t1;
      const duration = (options.duration ?? 0) * Math.abs(delta);
      const frames: Keyframe[] = [];
      if (duration > 0 && css) {
        const n = Math.ceil(duration / (1000 / 60));
        for (let i = 0; i <= n; i += 1) { const t = t1 + delta * easing(i / n); frames.push(toKeyframe(css(t, 1 - t))); }
      }
      if (duration > 0) getT = () => t1 + delta * easing((animation!.currentTime as number) / duration);
      animation = el.animate(frames, { duration, fill: 'forwards' });
      animation.finished?.catch(noop);
      animation.onfinish = () => { if (aborted) return; getT = () => t2; tick?.(t2, 1 - t2); finish(); };
    };
  });
  return {
    abort() {
      aborted = true;
      if (animation) { animation.cancel(); animation.effect = null; animation.onfinish = noop; }
    },
    deactivate() { finish = noop; },
    t: () => getT(),
  };
}

const IN = 1;
const OUT = 2;

/** Internal: `transition:fn` (3), `in:fn` (1), or `out:fn` (2) on `el`. */
export function transition<P>(el: Element, fn: TransitionFn<P>, params: (() => P) | undefined, flags: number): void {
  const direction = flags === (IN | OUT) ? 'both' : flags & IN ? 'in' : 'out';
  let options: TransitionConfig | undefined, introAnim: Animation | undefined, outroAnim: Animation | undefined;
  const html = el as HTMLElement;
  const inert = html.inert;
  const getOptions = () => (options ??= untrack(() => fn(el, (params?.() ?? {}) as P, { direction })));
  const manager: Manager = {};
  if (flags & OUT) {
    manager.out = (done) => {
      html.inert = true;
      const anim = (outroAnim = animate(el, getOptions(), introAnim, 0, () => {
        el.dispatchEvent(new CustomEvent('outroend'));
        done();
      }));
      return () => {
        anim.abort();
        introAnim?.abort();
        introAnim = undefined;
        html.inert = inert;
        if (outroAnim === anim) outroAnim = undefined;
      };
    };
  }
  if (branchActive) (branchManagers ??= []).push(manager);
  if (flags & IN && intro) {
    const stopIntro = () => { introAnim?.abort(); introAnim = options = undefined; };
    effectNow(() => {
      let disposed = false;
      untrack(() => {
        html.inert = inert;
        introAnim?.abort();
        introAnim = animate(
          el, getOptions(), outroAnim, 1,
          () => { el.dispatchEvent(new CustomEvent('introend')); stopIntro(); },
          flags & OUT ? () => disposed && outroAnim === undefined : undefined,
        );
      });
      if (!(flags & OUT)) return stopIntro;
      return () => { disposed = true; queueMicrotask(() => { if (outroAnim === undefined) stopIntro(); }); };
    });
  }
}

// ---------------------------------------------------------------------------------------------------------------------
// Tween (port of svelte/motion `Tween`)

export interface TweenOptions<T> {
  delay?: number;
  duration?: number | ((from: T, to: T) => number);
  easing?: EasingFunction;
  interpolate?: (a: T, b: T) => (t: number) => T;
}

interface Task { c: (now: number) => boolean; f: () => void }
interface TaskHandle { promise: Promise<void>; abort(): void }

const tasks = new Set<Task>();
const now = () => (typeof performance !== 'undefined' ? performance.now() : Date.now());
let scheduled: number | ReturnType<typeof setTimeout> | null = null;
let scheduledWithRaf = false;
let running = false;

function schedule(): void {
  if (scheduled !== null || running) return;
  if (typeof requestAnimationFrame === 'function') { scheduledWithRaf = true; scheduled = requestAnimationFrame(runTasks); }
  else { scheduledWithRaf = false; scheduled = setTimeout(runTasks, 16); }
}

function cancelScheduled(): void {
  if (scheduled === null) return;
  if (scheduledWithRaf) {
    if (typeof cancelAnimationFrame !== 'function') return;
    const id = scheduled as number;
    scheduled = null;
    cancelAnimationFrame(id);
  } else {
    const id = scheduled;
    scheduled = null;
    clearTimeout(id);
  }
}

function runTasks(): void {
  scheduled = null;
  running = true;
  let error: unknown, hasError = false;
  try {
    const t = now();
    for (const task of tasks) {
      try { if (!task.c(t) && tasks.delete(task)) task.f(); }
      catch (e) { tasks.delete(task); if (!hasError) { hasError = true; error = e; } }
    }
  } finally {
    running = false;
    if (tasks.size !== 0) schedule();
  }
  if (hasError) throw error;
}

function loop(c: (now: number) => boolean): TaskHandle {
  let task: Task;
  const promise = new Promise<void>((f) => tasks.add((task = { c, f })));
  schedule();
  return { promise, abort() { if (tasks.delete(task) && tasks.size === 0) cancelScheduled(); } };
}

function interpolator<T>(a: T, b: T): (t: number) => T {
  // eslint-disable-next-line no-self-compare
  if (a === b || a !== a) return () => a;
  const type = typeof a;
  if (type !== typeof b || Array.isArray(a) !== Array.isArray(b)) throw new Error('Cannot interpolate values of different type');
  if (Array.isArray(a)) {
    const arr = (b as unknown[]).map((bi, i) => interpolator((a as unknown[])[i], bi));
    return ((t: number) => arr.map((fn) => fn(t))) as (t: number) => T;
  }
  if (type === 'object') {
    if (!a || !b) throw new Error('Object cannot be null');
    if (Object.prototype.toString.call(a) === '[object Date]' && Object.prototype.toString.call(b) === '[object Date]') {
      const an = (a as unknown as Date).getTime(), delta = (b as unknown as Date).getTime() - an;
      return ((t: number) => new Date(an + t * delta)) as (t: number) => T;
    }
    const keys = Object.keys(b as object);
    const fns: Record<string, (t: number) => unknown> = {};
    for (const k of keys) fns[k] = interpolator((a as Record<string, unknown>)[k], (b as Record<string, unknown>)[k]);
    return ((t: number) => {
      const out: Record<string, unknown> = {};
      for (const k of keys) out[k] = fns[k]!(t);
      return out;
    }) as (t: number) => T;
  }
  if (type === 'number') {
    const delta = (b as number) - (a as number);
    return ((t: number) => (a as number) + t * delta) as (t: number) => T;
  }
  return () => b;
}

/** A value that eases toward its target (port of svelte/motion `Tween`). */
export class Tween<T> {
  #current: Signal<T>;
  #target: Signal<T>;
  #defaults: TweenOptions<T>;
  #task: TaskHandle | null = null;

  constructor(value: T, options: TweenOptions<T> = {}) {
    this.#current = signal(value);
    this.#target = signal(value);
    this.#defaults = options;
    onCleanup(() => this.#abort());
  }

  #abort(): void { const task = this.#task; this.#task = null; task?.abort(); }

  /** A tween that follows `fn()` (port of `Tween.of`). */
  static of<U>(fn: () => U, options?: TweenOptions<U>): Tween<U> {
    let init!: U, initSeq = 0, disposed = false, tween: Tween<U> | undefined;
    onCleanup(() => { disposed = true; });
    renderEffect(() => {
      const seq = ++initSeq, v = fn();
      if (tween === undefined) { if (seq === initSeq) init = v; }
      else if (!disposed) void tween.set(v);
    });
    tween = new Tween(init, options);
    return tween;
  }

  /** Eases to `value`; resolves when settled. */
  set(value: T, options?: TweenOptions<T>): Promise<void> {
    const prevTarget = this.#target.peek();
    this.#target.set(value);
    const hasCustomInterpolate = (options?.interpolate ?? this.#defaults.interpolate) !== undefined;
    if (this.#task === null && !hasCustomInterpolate && Object.is(this.#current.peek(), value)) return Promise.resolve();
    if (this.#task !== null && options === undefined && Object.is(prevTarget, value)) return this.#task.promise;
    const o = options ? { ...this.#defaults, ...options } : this.#defaults;
    const delay = o.delay ?? 0;
    let duration = o.duration ?? 400;
    const easing = o.easing ?? linear;
    const interpolate = o.interpolate ?? interpolator;
    if (typeof duration === 'number' && !(duration > 0)) {
      this.#abort();
      this.#current.set(value);
      return Promise.resolve();
    }
    const start = now() + delay;
    let fn: (t: number) => T, started = false, aborted = false, activePrev = this.#task;
    const abortPrev = () => { const p = activePrev; activePrev = null; p?.abort(); };
    const complete = () => { this.#current.set(value); if (this.#task === handle) this.#task = null; return false; };
    const raw = loop((t) => {
      try {
        if (aborted) return false;
        if (t < start) return true;
        if (!started) {
          started = true;
          const prev = this.#current.peek();
          if (typeof duration === 'function') duration = duration(prev, value);
          if (aborted) return false;
          abortPrev();
          if (aborted) return false;
          if (!(t - start < (duration as number))) return complete();
          fn = interpolate(prev, value);
          if (aborted) return false;
        }
        const elapsed = t - start;
        if (!(elapsed < (duration as number))) return complete();
        const eased = easing(elapsed / (duration as number));
        if (aborted) return false;
        const next = fn(eased);
        if (aborted) return false;
        this.#current.set(next);
        return true;
      } catch (e) {
        if (this.#task === handle) this.#task = null;
        handle.abort();
        throw e;
      }
    });
    const handle: TaskHandle = { promise: raw.promise, abort() { aborted = true; raw.abort(); abortPrev(); } };
    this.#task = handle;
    return handle.promise;
  }

  get current(): T { return this.#current.get(); }
  get target(): T { return this.#target.get(); }
  set target(v: T) { void this.set(v); }
}
