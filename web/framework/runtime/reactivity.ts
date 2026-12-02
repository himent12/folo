// Reactive data structures: `deep`, `snapshot`, `ReactiveMap`, `ReactiveSet`, `MediaQuery`, and `createSubscriber`.

import { isTracking, signal, untrack, watchedSignal, type Signal } from './core';

const STATE = Symbol.for('fw.deep');
const MISSING = Symbol('fw.missing');
const bump = (s: Signal<number>) => s.set((n) => n + 1);
const hasOwn = Object.prototype.hasOwnProperty;

function isPlain(v: unknown): v is object {
  if (typeof v !== 'object' || v === null) return false;
  const proto = Object.getPrototypeOf(v);
  return proto === Object.prototype || proto === Array.prototype || proto === null;
}

/** A deeply reactive proxy of a plain object or array (port of `$state({...})` / `$state([...])`). */
export function deep<T>(value: T): T {
  if (!isPlain(value) || STATE in (value as object)) return value;
  const target = value as Record<PropertyKey, unknown>;
  const keys = new Map<PropertyKey, Signal<number>>();
  const version = signal(0);
  const isArray = Array.isArray(target);
  const key = (prop: PropertyKey) => {
    let s = keys.get(prop);
    if (s === undefined) keys.set(prop, (s = signal(0)));
    return s;
  };
  const bumpProp = (prop: PropertyKey) => {
    const s = keys.get(prop);
    if (s) bump(s);
  };
  return new Proxy(target, {
    get(t, prop, receiver) {
      if (prop === STATE) return target;
      if (isTracking() && (hasOwn.call(t, prop) || !(prop in t))) key(prop).get();
      const v = Reflect.get(t, prop, receiver);
      if (isPlain(v) && !(STATE in v) && Object.getOwnPropertyDescriptor(t, prop)?.writable) return (t[prop] = deep(v));
      return v;
    },
    has(t, prop) {
      if (prop === STATE) return true;
      if (isTracking()) key(prop).get();
      return prop in t;
    },
    set(t, prop, v) {
      const had = hasOwn.call(t, prop);
      const old = t[prop];
      if (isArray && prop === 'length') {
        const arr = t as unknown as unknown[];
        const oldLen = arr.length;
        arr.length = v as number;
        if (oldLen !== arr.length) {
          for (let i = arr.length; i < oldLen; i++) bumpProp(String(i));
          bumpProp('length');
          bump(version);
        }
        return true;
      }
      const next = deep(v);
      t[prop] = next;
      if (!had || !Object.is(old, next)) {
        bumpProp(prop);
        if (!had) {
          bump(version);
          if (isArray) bumpProp('length');
        }
      }
      return true;
    },
    deleteProperty(t, prop) {
      if (!hasOwn.call(t, prop)) return true;
      delete t[prop];
      bumpProp(prop);
      bump(version);
      return true;
    },
    ownKeys(t) {
      version.get();
      return Reflect.ownKeys(t);
    },
    getOwnPropertyDescriptor(t, prop) {
      if (isTracking()) key(prop).get();
      return Reflect.getOwnPropertyDescriptor(t, prop);
    },
  }) as T;
}

/** The plain object or array behind a `deep` proxy (port of `$state.snapshot`). */
export function snapshot<T>(value: T): T {
  if (typeof value !== 'object' || value === null) return value;
  const src = ((value as Record<symbol, unknown>)[STATE] ?? value) as object;
  if (!isPlain(src)) return value;
  if (Array.isArray(src)) return src.map((v) => snapshot(v)) as T;
  const out: Record<string, unknown> = {};
  for (const k of Object.keys(src)) out[k] = snapshot((src as Record<string, unknown>)[k]);
  return out as T;
}

type KeySlot = Signal<number> | Set<Signal<number>>;

function bumpSlot(slot: KeySlot | undefined): void {
  if (slot === undefined) return;
  if (slot instanceof Set) for (const s of slot) bump(s);
  else bump(slot);
}

function slotSignal(slot: KeySlot): Signal<number> {
  return slot instanceof Set ? slot.values().next().value! : slot;
}

function keySignal<K>(keys: Map<K, KeySlot>, version: Signal<number>, k: K, read: () => unknown): Signal<number> {
  let stamp = version.peek();
  let snap = read();
  const unchanged = () => {
    const v = version.peek();
    if (v === stamp) return true;
    if (Object.is(read(), snap)) { stamp = v; return true; }
    return false;
  };
  const s = watchedSignal(
    0,
    (on) => {
      if (on) {
        const same = unchanged();
        snap = MISSING;
        stamp = version.peek();
        const cur = keys.get(k);
        if (cur === undefined) keys.set(k, s);
        else if (cur instanceof Set) cur.add(s);
        else if (cur !== s) keys.set(k, new Set([cur, s]));
        if (!same) bump(s);
      } else {
        stamp = version.peek();
        snap = read();
        const cur = keys.get(k);
        if (cur === s) keys.delete(k);
        else if (cur instanceof Set) {
          cur.delete(s);
          if (cur.size === 0) keys.delete(k);
          else if (cur.size === 1) keys.set(k, cur.values().next().value!);
        }
      }
    },
    unchanged,
  );
  return s;
}

function notifyKey<K>(keys: Map<K, KeySlot>, version: Signal<number>, k: K): void {
  bumpSlot(keys.get(k));
  bump(version);
}

function notifyAll<K>(keys: Map<K, KeySlot>, version: Signal<number>): void {
  for (const slot of keys.values()) bumpSlot(slot);
  bump(version);
}

/** A Map whose reads track and whose writes update readers (port of `SvelteMap`). */
export class ReactiveMap<K, V> extends Map<K, V> {
  #keys = new Map<K, KeySlot>();
  #version = signal(0);
  constructor(entries?: Iterable<readonly [K, V]> | null) {
    super();
    if (entries) for (const [k, v] of entries) super.set(k, v);
  }
  #track(k: K): void {
    const existing = this.#keys.get(k);
    if (existing !== undefined) slotSignal(existing).get();
    else keySignal(this.#keys, this.#version, k, () => (super.has(k) ? super.get(k) : MISSING)).get();
  }
  override get(k: K): V | undefined { if (isTracking()) this.#track(k); return super.get(k); }
  override has(k: K): boolean { if (isTracking()) this.#track(k); return super.has(k); }
  override set(k: K, v: V): this {
    const had = super.has(k), old = super.get(k);
    super.set(k, v);
    if (!had || !Object.is(old, v)) notifyKey(this.#keys, this.#version, k);
    return this;
  }
  override delete(k: K): boolean {
    const had = super.delete(k);
    if (had) notifyKey(this.#keys, this.#version, k);
    return had;
  }
  override clear(): void { if (super.size === 0) return; super.clear(); notifyAll(this.#keys, this.#version); }
  override get size(): number { this.#version.get(); return super.size; }
  override forEach(fn: (v: V, k: K, m: Map<K, V>) => void, thisArg?: unknown): void { this.#version.get(); super.forEach(fn, thisArg); }
  override keys(): MapIterator<K> { this.#version.get(); return super.keys(); }
  override values(): MapIterator<V> { this.#version.get(); return super.values(); }
  override entries(): MapIterator<[K, V]> { this.#version.get(); return super.entries(); }
  override [Symbol.iterator](): MapIterator<[K, V]> { return this.entries(); }
}

/** A Set whose reads track and whose writes update readers (port of `SvelteSet`). */
export class ReactiveSet<T> extends Set<T> {
  #keys = new Map<T, KeySlot>();
  #version = signal(0);
  constructor(values?: Iterable<T> | null) {
    super();
    if (values) for (const v of values) super.add(v);
  }
  override has(v: T): boolean {
    if (isTracking()) {
      const existing = this.#keys.get(v);
      if (existing !== undefined) slotSignal(existing).get();
      else keySignal(this.#keys, this.#version, v, () => super.has(v)).get();
    }
    return super.has(v);
  }
  override add(v: T): this {
    if (!super.has(v)) { super.add(v); notifyKey(this.#keys, this.#version, v); }
    return this;
  }
  override delete(v: T): boolean {
    const had = super.delete(v);
    if (had) notifyKey(this.#keys, this.#version, v);
    return had;
  }
  override clear(): void { if (super.size === 0) return; super.clear(); notifyAll(this.#keys, this.#version); }
  override get size(): number { this.#version.get(); return super.size; }
  override forEach(fn: (v: T, k: T, s: Set<T>) => void, thisArg?: unknown): void { this.#version.get(); super.forEach(fn, thisArg); }
  override keys(): SetIterator<T> { this.#version.get(); return super.keys(); }
  override values(): SetIterator<T> { this.#version.get(); return super.values(); }
  override entries(): SetIterator<[T, T]> { this.#version.get(); return super.entries(); }
  override [Symbol.iterator](): SetIterator<T> { return this.values(); }
}

const KEYWORDS = new Set(['all', 'print', 'screen', 'and', 'or', 'not', 'only']);

/** A media query's live result (port of svelte/reactivity `MediaQuery`), listened to only while tracked. */
export class MediaQuery {
  #mql: MediaQueryList | null;
  #version: Signal<number>;
  #last: boolean;
  #subscribed = false;
  constructor(query: string, _fallback?: boolean) {
    const text = /\(.+\)/.test(query) || query.split(/[\s,]+/).some((k) => KEYWORDS.has(k.trim())) ? query : `(${query})`;
    const mql = (this.#mql = typeof matchMedia === 'function' ? matchMedia(text) : null);
    this.#last = mql?.matches ?? false;
    let stop: (() => void) | undefined;
    const version = (this.#version = watchedSignal(0, (on) => {
      if (on) {
        this.#subscribed = true;
        const onChange = () => { this.#last = mql?.matches ?? false; bump(version); };
        mql?.addEventListener('change', onChange);
        stop = () => mql?.removeEventListener('change', onChange);
        if (mql && mql.matches !== this.#last) { this.#last = mql.matches; bump(version); }
      } else {
        this.#subscribed = false;
        const s = stop;
        stop = undefined;
        s?.();
      }
    }));
  }
  get current(): boolean {
    const value = this.#mql?.matches ?? false;
    if (!this.#subscribed && value !== this.#last) { this.#last = value; bump(this.#version); }
    if (isTracking()) this.#version.get();
    return value;
  }
  get(): boolean { return this.current; }
  peek(): boolean { return this.#mql?.matches ?? false; }
}

/** `new MediaQuery(query)` as a function. */
export function mediaQuery(query: string): MediaQuery { return new MediaQuery(query); }

/** Port of svelte/reactivity `createSubscriber`: starts `start(update)` once while tracked, stops when unwatched. */
export function createSubscriber(start: (update: () => void) => (() => void) | void): () => void {
  let stop: (() => void) | void;
  const version: Signal<number> = watchedSignal(0, (on) => {
    if (on) stop = untrack(() => start(() => bump(version)));
    else { const s = stop; stop = undefined; s?.(); }
  });
  return () => { if (isTracking()) version.get(); };
}
