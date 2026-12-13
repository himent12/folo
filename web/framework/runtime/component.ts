// Components and live props helpers (`mergeProps`, `splitProps`, `defaults`, `bindable`, `field`, `propMemo`, `propJsx`).

import { computed, memo, onCleanup, propOwners, propScope, runComponent, runWithOwner, signal, untrack, type Owner, type Reader, type Signal } from './core';

/** A component: called once with its props; returns what it renders. */
export type Component<P = Record<string, never>> = (props: P) => JSX.Element;
/** The props type of a component. */
export type ComponentProps<C> = C extends (props: infer P) => unknown ? P : never;
/** Internal: calls a component untracked, in an owner of its own (its context scope). */
export const createComponent = runComponent;

type AnyProps = Record<PropertyKey, unknown>;
type Source = AnyProps | (() => AnyProps | null | undefined) | null | undefined | false;

/** Internal marker on reactive props proxies (`mergeProps`, `splitProps`, `defaults`). */
export const PROXY = Symbol('fw.props');
const DEEP = Symbol.for('fw.deep'), MEMOS = Symbol('fw.memos'), JSX_MEMOS = Symbol('fw.jsxMemos');
const hasOwn = Object.prototype.hasOwnProperty;
const isInternal = (k: PropertyKey) => k === MEMOS || k === JSX_MEMOS;
const descriptor = (obj: object, key: PropertyKey) => Reflect.getOwnPropertyDescriptor(obj, key);
const resolve = (s: Source) => (typeof s === 'function' ? s() : s);

/** Internal: whether `o` is a reactive proxy (`mergeProps`, `splitProps`, `defaults`, `deep`, or custom prototype). */
export function isProxy(o: AnyProps): boolean {
  if (o[PROXY] || o[DEEP]) return true;
  const proto = Object.getPrototypeOf(o);
  return proto !== Object.prototype && proto !== null;
}

function setDataProp(target: AnyProps, key: PropertyKey, value: unknown, define = false): void {
  if (!define && key !== '__proto__') target[key as string] = value;
  else Object.defineProperty(target, key, { value, writable: true, enumerable: true, configurable: true });
}

let activePropOwner: Owner | null = null;
function readFrom(wrapper: object, src: AnyProps, key: PropertyKey): unknown {
  const o = activePropOwner === null ? propOwners.get(wrapper) : undefined;
  if (o === undefined) return src[key as string];
  activePropOwner = o;
  try { return src[key as string]; } finally { activePropOwner = null; }
}

const live = (src: AnyProps, key: PropertyKey, d = descriptor(src, key)): PropertyDescriptor => ({
  configurable: true,
  enumerable: true,
  get(this: object) { return readFrom(this, src, key); },
  set: d?.set ? (v: unknown) => (src[key as string] = v) : undefined,
});

function copyProp(out: AnyProps, src: AnyProps, key: PropertyKey, d = descriptor(src, key), define = false, readonly = false): void {
  if (d === undefined || (d.get === undefined && d.set === undefined)) setDataProp(out, key, d?.value, define);
  else Object.defineProperty(out, key, readonly ? { configurable: true, enumerable: true, get: () => src[key as string] } : live(src, key, d));
}

function makeSignalView<T>(get: () => T, write: (v: T) => void): Signal<T> {
  return { get, peek: () => untrack(get), set(v) { write(typeof v === 'function' ? (v as (p: T) => T)(untrack(get)) : v); } };
}

function propsProxy(h: {
  get: (proxy: AnyProps, key: PropertyKey) => unknown;
  set: (key: PropertyKey, value: unknown) => void;
  has: (key: PropertyKey) => boolean;
  keys: () => PropertyKey[];
  desc: (proxy: AnyProps, key: PropertyKey) => PropertyDescriptor | undefined;
}): AnyProps {
  const proxy: AnyProps = new Proxy({} as AnyProps, {
    get: (_, key) => (key === PROXY ? true : h.get(proxy, key)),
    set: (_, key, value) => (h.set(key, value), true),
    has: (_, key) => h.has(key),
    ownKeys: () => h.keys() as (string | symbol)[],
    getOwnPropertyDescriptor: (_, key) => h.desc(proxy, key),
  });
  return proxy;
}

type Merged<T extends unknown[]> = T extends [infer A, ...infer R] ? Omit<NonFunction<A>, keyof Merged<R>> & Merged<R> : unknown;
type NonFunction<A> = A extends () => infer O ? NonNullable<O> : NonNullable<A>;

/** Merges props objects keeping getters/setters live; later sources win. */
export function mergeProps<T extends Source[]>(...sources: T): Merged<T> {
  if (!sources.some((s) => typeof s === 'function' || (s && (s as AnyProps)[PROXY]))) {
    const out: AnyProps = {};
    for (const s of sources) if (s) for (const key of Reflect.ownKeys(s)) if (!isInternal(key)) copyProp(out, s as AnyProps, key, descriptor(s, key), true);
    return out as Merged<T>;
  }
  const find = (key: PropertyKey): AnyProps | undefined => {
    for (let i = sources.length - 1; i >= 0; i--) { const s = resolve(sources[i]); if (s && key in s) return s; }
    return undefined;
  };
  return propsProxy({
    get: (p, key) => { const s = find(key); return s ? readFrom(p, s, key) : undefined; },
    set: (key, value) => { const s = find(key); if (s) s[key as string] = value; },
    has: (key) => find(key) !== undefined,
    keys() {
      const keys = new Set<PropertyKey>();
      for (const s of sources) { const o = resolve(s); if (o) for (const k of Reflect.ownKeys(o)) if (!isInternal(k)) keys.add(k); }
      return [...keys];
    },
    desc: (_, key) => { const s = find(key); return s ? live(s, key) : undefined; },
  }) as Merged<T>;
}

/** Splits props into live objects with listed keys and one with the rest (port of `let { a, ...rest } = $props()`). */
export function splitProps<T extends object, K extends readonly (keyof T)[]>(props: T, keys: K): [Pick<T, K[number]>, Omit<T, K[number]>];
export function splitProps<T extends object, K1 extends readonly (keyof T)[], K2 extends readonly (keyof T)[]>(
  props: T, keys1: K1, keys2: K2,
): [Pick<T, K1[number]>, Pick<T, K2[number]>, Omit<T, K1[number] | K2[number]>];
export function splitProps(props: AnyProps, ...lists: readonly PropertyKey[][]): AnyProps[] {
  const excluded = new Set<PropertyKey>(lists.length === 1 ? lists[0] : lists.flat());
  const proxy = isProxy(props);
  const parts: AnyProps[] = lists.map((keys) => {
    const part: AnyProps = {};
    for (const key of keys) if (proxy) Object.defineProperty(part, key, live(props, key)); else copyProp(part, props, key);
    return part;
  });
  if (!proxy) {
    const rest: AnyProps = {};
    for (const key of Reflect.ownKeys(props)) if (!isInternal(key) && !excluded.has(key)) copyProp(rest, props, key);
    return [...parts, rest];
  }
  return [...parts, propsProxy({
    get: (p, key) => (excluded.has(key) ? undefined : readFrom(p, props, key)),
    set: (key, value) => { props[key as string] = value; },
    has: (key) => !excluded.has(key) && key in props,
    keys: () => Reflect.ownKeys(props).filter((k) => !isInternal(k) && !excluded.has(k)),
    desc: (_, key) => (excluded.has(key) || !(key in props) ? undefined : live(props, key)),
  })];
}

type WithDefaults<T, D> = Omit<T, keyof D> & { [K in keyof D & keyof T]-?: Exclude<T[K], undefined> };

/** Props with fallbacks while `undefined` or omitted (port of `let { x = 1 } = $props()`). */
export function defaults<T extends object, const D extends Partial<T>>(props: T, fallbacks: D): WithDefaults<T, D> {
  const p = props as AnyProps, d = fallbacks as AnyProps;
  if (!isProxy(p) && !isProxy(d)) {
    const out: AnyProps = {};
    for (const key of Reflect.ownKeys(p)) {
      if (isInternal(key)) continue;
      const dp = descriptor(p, key)!, hasFallback = hasOwn.call(d, key);
      if (dp.get === undefined && dp.set === undefined) {
        if (dp.value !== undefined || !hasFallback) setDataProp(out, key, dp.value);
        else copyProp(out, d, key, descriptor(d, key), false, true);
      } else if (hasFallback) {
        Object.defineProperty(out, key, {
          configurable: true, enumerable: true,
          get(this: object) { const v = readFrom(this, p, key); return v === undefined ? d[key as string] : v; },
          set: dp.set ? (v: unknown) => (p[key as string] = v) : undefined,
        });
      } else Object.defineProperty(out, key, live(p, key, dp));
    }
    for (const key of Reflect.ownKeys(d)) if (!isInternal(key) && !hasOwn.call(p, key)) copyProp(out, d, key, descriptor(d, key), false, true);
    return out as WithDefaults<T, D>;
  }
  const read = (w: object, key: PropertyKey) => { const v = readFrom(w, p, key); return v === undefined && key in d ? d[key as string] : v; };
  return propsProxy({
    get: read,
    set: (key, value) => { p[key as string] = value; },
    has: (key) => key in p || key in d,
    keys: () => [...new Set([...Reflect.ownKeys(p), ...Reflect.ownKeys(d)])].filter((k) => !isInternal(k)),
    desc: (w, key) => (!(key in p) && !(key in d) ? undefined : { ...live(p, key), get: () => read(w, key) }),
  }) as WithDefaults<T, D>;
}

/** A `$bindable` prop as a signal: forwards writes when bound, holds local writes until parent changes otherwise. */
export function bindable<T extends object, K extends keyof T>(props: T, key: K, fallback?: Exclude<T[K], undefined>): Signal<Exclude<T[K], undefined>>;
export function bindable<T extends object, K extends keyof T>(props: T, key: K): Signal<T[K]>;
export function bindable(props: AnyProps, key: string, fallback?: unknown): Signal<unknown> {
  if (descriptor(props, key)?.set) {
    return makeSignalView(() => { const v = props[key]; return v === undefined ? fallback : v; }, (v) => { props[key] = v; });
  }
  const parent = computed(() => ({ v: props[key] }));
  const local = signal<{ v: unknown; over: { v: unknown } } | null>(null, { equals: false });
  return makeSignalView(
    () => { const p = parent.get(), l = local.get(); return l !== null && l.over === p ? l.v : p.v === undefined ? fallback : p.v; },
    (v) => local.set({ v, over: parent.peek() }),
  );
}

function propStore<T>(holder: object, sym: symbol): Record<string, T | undefined> {
  let map = (holder as Record<symbol, Record<string, T | undefined> | undefined>)[sym];
  if (map === undefined) { map = Object.create(null) as Record<string, T | undefined>; Object.defineProperty(holder, sym, { value: map }); }
  return map;
}

/** Internal: memoizes a non-trivial component prop expression (`$.derived`). */
export function propMemo(holder: object, key: string, fn: () => unknown): unknown {
  return (propStore<ReturnType<typeof computed>>(holder, MEMOS)[key] ??= computed(fn)).get();
}

interface SiteRec { run: number; occ: number; list: (Reader<unknown> | undefined)[] }
interface JsxSlot { cond: Map<Owner | null, { reader: Reader<unknown>; claimedBy: object | null }>; bySite: WeakMap<object, SiteRec> }

function withoutPropOwner<T>(fn: () => T): T {
  if (activePropOwner === null) return fn();
  const prev = activePropOwner;
  activePropOwner = null;
  try { return fn(); } finally { activePropOwner = prev; }
}

function nextSiteSlot(bySite: WeakMap<object, SiteRec>, key: object, runId: number): [SiteRec, number] {
  let rec = bySite.get(key);
  if (rec === undefined) bySite.set(key, (rec = { run: runId, occ: 0, list: [] }));
  else if (rec.run !== runId) { rec.run = runId; rec.occ = 0; }
  return [rec, rec.occ++];
}

function mountSiteMemo(rec: SiteRec, idx: number, targetOwner: Owner | null, fn: () => unknown): unknown {
  const created = withoutPropOwner(() => runWithOwner(targetOwner, () => {
    const r = memo(fn, { raw: true });
    rec.list[idx] = r;
    if (targetOwner !== null) onCleanup(() => { if (rec.list[idx] === r) rec.list[idx] = undefined; });
    return r;
  }));
  return withoutPropOwner(created);
}

/** Internal: lazily memoizes a component prop that directly evaluates JSX, claiming cond checks and preserving distinct sites. */
export function propJsx(holder: object, key: string, fn: () => unknown): unknown {
  const slot = (propStore<JsxSlot>(holder, JSX_MEMOS)[key] ??= { cond: new Map(), bySite: new WeakMap() });
  const [target, site, runId, computedKey] = propScope();

  if (site === null) {
    const compOwner = target ?? activePropOwner ?? propOwners.get(holder) ?? null;
    if (computedKey !== null) {
      const [rec, idx] = nextSiteSlot(slot.bySite, computedKey, runId);
      if (idx > 0) return rec.list[idx] !== undefined ? withoutPropOwner(rec.list[idx]!) : mountSiteMemo(rec, idx, compOwner, fn);
    }
    let entry = slot.cond.get(compOwner);
    if (entry === undefined) {
      entry = withoutPropOwner(() => runWithOwner(compOwner, () => {
        const created = { reader: memo(fn, { raw: true }), claimedBy: null as object | null };
        slot.cond.set(compOwner, created);
        if (compOwner !== null) onCleanup(() => { if (slot.cond.get(compOwner) === created) slot.cond.delete(compOwner); });
        return created;
      }));
    }
    return withoutPropOwner(entry.reader);
  }

  const [rec, idx] = nextSiteSlot(slot.bySite, site, runId);
  if (rec.list[idx] !== undefined) return withoutPropOwner(rec.list[idx]!);

  if (slot.cond.size > 0) {
    for (let cur = target; cur !== null; cur = cur._parent) {
      const entry = slot.cond.get(cur);
      if (entry !== undefined && entry.claimedBy === null) {
        const claim = {};
        entry.claimedBy = claim;
        rec.list[idx] = entry.reader;
        if (target !== null) {
          runWithOwner(target, () => onCleanup(() => {
            if (entry.claimedBy === claim) entry.claimedBy = null;
            if (rec.list[idx] === entry.reader) rec.list[idx] = undefined;
          }));
        }
        return withoutPropOwner(entry.reader);
      }
    }
  }
  return mountSiteMemo(rec, idx, target, fn);
}

/** Internal: a memoized spread source (`{...attrs()}` on a component), read lazily. */
export function derive(fn: () => unknown): () => unknown { const c = computed(fn); return () => c.get(); }

/** Internal: a `bind:name={sig}` on a component, as a getter/setter pair for `mergeProps`. */
export function bound(name: string, sig: { get(): unknown; set(v: unknown): void }): AnyProps {
  return Object.defineProperty({}, name, { configurable: true, enumerable: true, get: () => sig.get(), set: (v) => sig.set(v) });
}

/** A `{get, set}` view of `obj[key]` (for `bind:value={field(form, 'name')}`). */
export function field<T extends object, K extends keyof T>(obj: T, key: K): Signal<T[K]> {
  return makeSignalView(() => obj[key], (v) => { obj[key] = v; });
}

let uid = 1;
/** A unique id per call (port of `$props.id()`: `c1`, `c2`, ...). */
export function createUniqueId(): string { return `c${uid++}`; }
