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
const hasOwn = Object.prototype.hasOwnProperty, isInternal = (k: PropertyKey) => k === MEMOS || k === JSX_MEMOS;
const descriptor = (obj: object, key: PropertyKey) => Reflect.getOwnPropertyDescriptor(obj, key);
const ownPublicKeys = (o: AnyProps) => Reflect.ownKeys(o).filter((k) => !isInternal(k));
const resolve = (s: Source) => (typeof s === 'function' ? s() : s);
/** Internal: whether `o` is a reactive proxy (`mergeProps`, `splitProps`, `defaults`, `deep`, or custom prototype). */
export function isProxy(o: AnyProps): boolean { if (o[PROXY] || o[DEEP]) return true; const proto = Object.getPrototypeOf(o); return proto !== Object.prototype && proto !== null; }
const setDataProp = (target: AnyProps, key: PropertyKey, value: unknown, define = false) => {
  if (!define && key !== '__proto__') target[key as string] = value;
  else Object.defineProperty(target, key, { value, writable: true, enumerable: true, configurable: true });
};

let activePropOwner: Owner | null = null;
function readFrom(wrapper: object, src: AnyProps, key: PropertyKey): unknown {
  const o = activePropOwner === null ? propOwners.get(wrapper) : undefined;
  if (o === undefined) return src[key as string];
  activePropOwner = o; try { return src[key as string]; } finally { activePropOwner = null; }
}
const live = (src: AnyProps, key: PropertyKey, d = descriptor(src, key)): PropertyDescriptor => ({
  configurable: true, enumerable: true, get(this: object) { return readFrom(this, src, key); }, set: d?.set ? (v: unknown) => (src[key as string] = v) : undefined,
});
function copyProp(out: AnyProps, src: AnyProps, key: PropertyKey, d = descriptor(src, key), define = false, readonly = false): void {
  if (d === undefined || (d.get === undefined && d.set === undefined)) setDataProp(out, key, d?.value, define);
  else Object.defineProperty(out, key, readonly ? { configurable: true, enumerable: true, get: () => src[key as string] } : live(src, key, d));
}
const makeSignalView = <T>(get: () => T, write: (v: T) => void): Signal<T> => ({
  get, peek: () => untrack(get), set(v) { write(typeof v === 'function' ? (v as (p: T) => T)(untrack(get)) : v); },
});
function propsProxy(h: { get: (p: AnyProps, k: PropertyKey) => unknown; set: (k: PropertyKey, v: unknown) => void; has: (k: PropertyKey) => boolean; keys: () => PropertyKey[]; desc: (p: AnyProps, k: PropertyKey) => PropertyDescriptor | undefined }): AnyProps {
  const proxy: AnyProps = new Proxy({} as AnyProps, {
    get: (_, k) => (k === PROXY ? true : h.get(proxy, k)), set: (_, k, v) => (h.set(k, v), true),
    has: (_, k) => h.has(k), ownKeys: () => h.keys() as (string | symbol)[], getOwnPropertyDescriptor: (_, k) => h.desc(proxy, k),
  });
  return proxy;
}

type Merged<T extends unknown[]> = T extends [infer A, ...infer R] ? Omit<NonFunction<A>, keyof Merged<R>> & Merged<R> : unknown;
type NonFunction<A> = A extends () => infer O ? NonNullable<O> : NonNullable<A>;
/** Merges props objects keeping getters/setters live; later sources win. */
export function mergeProps<T extends Source[]>(...sources: T): Merged<T> {
  if (!sources.some((s) => typeof s === 'function' || (s && (s as AnyProps)[PROXY]))) {
    const out: AnyProps = {};
    for (const s of sources) if (s) for (const k of ownPublicKeys(s as AnyProps)) copyProp(out, s as AnyProps, k, descriptor(s, k), true);
    return out as Merged<T>;
  }
  const find = (k: PropertyKey): AnyProps | undefined => { for (let i = sources.length - 1; i >= 0; i--) { const s = resolve(sources[i]); if (s && k in s) return s; } return undefined; };
  return propsProxy({
    get: (p, k) => { const s = find(k); return s ? readFrom(p, s, k) : undefined; },
    set: (k, v) => { const s = find(k); if (s) s[k as string] = v; }, has: (k) => find(k) !== undefined,
    keys: () => [...new Set(sources.flatMap((s) => { const o = resolve(s); return o ? ownPublicKeys(o) : []; }))],
    desc: (_, k) => { const s = find(k); return s ? live(s, k) : undefined; },
  }) as Merged<T>;
}

/** Splits props into live objects with listed keys and one with the rest (port of `let { a, ...rest } = $props()`). */
export function splitProps<T extends object, K extends readonly (keyof T)[]>(props: T, keys: K): [Pick<T, K[number]>, Omit<T, K[number]>];
/** Splits props into live objects with listed keys and one with the rest (port of `let { a, ...rest } = $props()`). */
export function splitProps<T extends object, K1 extends readonly (keyof T)[], K2 extends readonly (keyof T)[]>(props: T, keys1: K1, keys2: K2): [Pick<T, K1[number]>, Pick<T, K2[number]>, Omit<T, K1[number] | K2[number]>];
/** Splits props into live objects with listed keys and one with the rest (port of `let { a, ...rest } = $props()`). */
export function splitProps(props: AnyProps, ...lists: readonly PropertyKey[][]): AnyProps[] {
  const excluded = new Set<PropertyKey>(lists.length === 1 ? lists[0] : lists.flat()), proxy = isProxy(props);
  const parts = lists.map((keys) => { const part: AnyProps = {}; for (const k of keys) if (proxy) Object.defineProperty(part, k, live(props, k)); else copyProp(part, props, k); return part; });
  if (!proxy) { const rest: AnyProps = {}; for (const k of ownPublicKeys(props)) if (!excluded.has(k)) copyProp(rest, props, k); return [...parts, rest]; }
  return [...parts, propsProxy({
    get: (p, k) => (excluded.has(k) ? undefined : readFrom(p, props, k)), set: (k, v) => { props[k as string] = v; },
    has: (k) => !excluded.has(k) && k in props, keys: () => ownPublicKeys(props).filter((k) => !excluded.has(k)),
    desc: (_, k) => (excluded.has(k) || !(k in props) ? undefined : live(props, k)),
  })];
}

type WithDefaults<T, D> = Omit<T, keyof D> & { [K in keyof D & keyof T]-?: Exclude<T[K], undefined> };
/** Props with fallbacks while `undefined` or omitted (port of `let { x = 1 } = $props()`). */
export function defaults<T extends object, const D extends Partial<T>>(props: T, fallbacks: D): WithDefaults<T, D> {
  const p = props as AnyProps, d = fallbacks as AnyProps;
  if (!isProxy(p) && !isProxy(d)) {
    const out: AnyProps = {};
    for (const k of ownPublicKeys(p)) {
      const dp = descriptor(p, k)!, hasFb = hasOwn.call(d, k);
      if (dp.get === undefined && dp.set === undefined) { if (dp.value !== undefined || !hasFb) setDataProp(out, k, dp.value); else copyProp(out, d, k, descriptor(d, k), false, true); }
      else if (hasFb) Object.defineProperty(out, k, { configurable: true, enumerable: true, get(this: object) { const v = readFrom(this, p, k); return v === undefined ? d[k as string] : v; }, set: dp.set ? (v: unknown) => (p[k as string] = v) : undefined });
      else Object.defineProperty(out, k, live(p, k, dp));
    }
    for (const k of ownPublicKeys(d)) if (!hasOwn.call(p, k)) copyProp(out, d, k, descriptor(d, k), false, true);
    return out as WithDefaults<T, D>;
  }
  const read = (w: object, k: PropertyKey) => { const v = readFrom(w, p, k); return v === undefined && k in d ? d[k as string] : v; };
  return propsProxy({
    get: read, set: (k, v) => { p[k as string] = v; }, has: (k) => k in p || k in d,
    keys: () => [...new Set([...ownPublicKeys(p), ...ownPublicKeys(d)])],
    desc: (w, k) => (!(k in p) && !(k in d) ? undefined : { ...live(p, k), get: () => read(w, k) }),
  }) as WithDefaults<T, D>;
}

/** A `$bindable` prop as a signal: forwards writes when bound, holds local writes until parent changes otherwise. */
export function bindable<T extends object, K extends keyof T>(props: T, key: K, fallback?: Exclude<T[K], undefined>): Signal<Exclude<T[K], undefined>>;
/** A `$bindable` prop as a signal: forwards writes when bound, holds local writes until parent changes otherwise. */
export function bindable<T extends object, K extends keyof T>(props: T, key: K): Signal<T[K]>;
/** A `$bindable` prop as a signal: forwards writes when bound, holds local writes until parent changes otherwise. */
export function bindable(props: AnyProps, key: string, fallback?: unknown): Signal<unknown> {
  if (descriptor(props, key)?.set) return makeSignalView(() => { const v = props[key]; return v === undefined ? fallback : v; }, (v) => { props[key] = v; });
  const parent = computed(() => ({ v: props[key] })), local = signal<{ v: unknown; over: { v: unknown } } | null>(null, { equals: false });
  return makeSignalView(() => { const p = parent.get(), l = local.get(); return l !== null && l.over === p ? l.v : p.v === undefined ? fallback : p.v; }, (v) => local.set({ v, over: parent.peek() }));
}

function propStore<T>(holder: object, sym: symbol): Record<string, T | undefined> {
  let map = (holder as Record<symbol, Record<string, T | undefined> | undefined>)[sym];
  if (map === undefined) Object.defineProperty(holder, sym, { value: (map = Object.create(null) as Record<string, T | undefined>) });
  return map;
}
/** Internal: memoizes a non-trivial component prop expression (`$.derived`). */
export const propMemo = (holder: object, key: string, fn: () => unknown): unknown => (propStore<ReturnType<typeof computed>>(holder, MEMOS)[key] ??= computed(fn)).get();

interface SiteRec { run: number; occ: number; list: (Reader<unknown> | undefined)[] }
interface JsxSlot { cond: Map<Owner | null, { reader: Reader<unknown>; claimedBy: object | null }>; bySite: WeakMap<object, SiteRec> }
function withoutPropOwner<T>(fn: () => T): T { if (activePropOwner === null) return fn(); const prev = activePropOwner; activePropOwner = null; try { return fn(); } finally { activePropOwner = prev; } }
function nextSiteSlot(bySite: WeakMap<object, SiteRec>, key: object, runId: number): [SiteRec, number] {
  let rec = bySite.get(key);
  if (rec === undefined) bySite.set(key, (rec = { run: runId, occ: 0, list: [] }));
  else if (rec.run !== runId) { rec.run = runId; rec.occ = 0; }
  return [rec, rec.occ++];
}
const mountOwned = <T>(targetOwner: Owner | null, make: () => T): T => withoutPropOwner(() => runWithOwner(targetOwner, make));
const clearSlot = (rec: SiteRec, idx: number, r: Reader<unknown>) => { if (rec.list[idx] === r) rec.list[idx] = undefined; };
const mountSiteMemo = (rec: SiteRec, idx: number, targetOwner: Owner | null, fn: () => unknown): unknown =>
  withoutPropOwner(mountOwned(targetOwner, () => { const r = memo(fn, { raw: true }); rec.list[idx] = r; if (targetOwner !== null) onCleanup(() => clearSlot(rec, idx, r)); return r; }));

/** Internal: lazily memoizes a component prop that directly evaluates JSX, claiming cond checks and preserving distinct sites. */
export function propJsx(holder: object, key: string, fn: () => unknown): unknown {
  const slot = (propStore<JsxSlot>(holder, JSX_MEMOS)[key] ??= { cond: new Map(), bySite: new WeakMap() });
  const [target, site, runId, computedKey] = propScope();
  const reuseOrMount = (rec: SiteRec, idx: number, o: Owner | null) => rec.list[idx] !== undefined ? withoutPropOwner(rec.list[idx]!) : mountSiteMemo(rec, idx, o, fn);
  if (site === null) {
    const compOwner = target ?? activePropOwner ?? propOwners.get(holder) ?? null;
    if (computedKey !== null) { const [rec, idx] = nextSiteSlot(slot.bySite, computedKey, runId); if (idx > 0) return reuseOrMount(rec, idx, compOwner); }
    const entry = slot.cond.get(compOwner) ?? mountOwned(compOwner, () => {
      const created = { reader: memo(fn, { raw: true }), claimedBy: null as object | null };
      slot.cond.set(compOwner, created);
      if (compOwner !== null) onCleanup(() => { if (slot.cond.get(compOwner) === created) slot.cond.delete(compOwner); });
      return created;
    });
    return withoutPropOwner(entry.reader);
  }
  const [rec, idx] = nextSiteSlot(slot.bySite, site, runId);
  if (rec.list[idx] !== undefined) return withoutPropOwner(rec.list[idx]!);
  if (slot.cond.size > 0) for (let cur = target; cur !== null; cur = cur._parent) {
    const entry = slot.cond.get(cur);
    if (entry !== undefined && entry.claimedBy === null) {
      const claim = {}; entry.claimedBy = claim; rec.list[idx] = entry.reader;
      if (target !== null) runWithOwner(target, () => onCleanup(() => { if (entry.claimedBy === claim) entry.claimedBy = null; clearSlot(rec, idx, entry.reader); }));
      return withoutPropOwner(entry.reader);
    }
  }
  return mountSiteMemo(rec, idx, target, fn);
}

/** Internal: a memoized spread source (`{...attrs()}` on a component), read lazily. */
export const derive = (fn: () => unknown): (() => unknown) => { const c = computed(fn); return () => c.get(); };
/** Internal: a `bind:name={sig}` on a component, as a getter/setter pair for `mergeProps`. */
export const bound = (name: string, sig: { get(): unknown; set(v: unknown): void }): AnyProps =>
  Object.defineProperty({}, name, { configurable: true, enumerable: true, get: () => sig.get(), set: (v) => sig.set(v) });
/** A `{get, set}` view of `obj[key]` (for `bind:value={field(form, 'name')}`). */
export const field = <T extends object, K extends keyof T>(obj: T, key: K): Signal<T[K]> => makeSignalView(() => obj[key], (v) => { obj[key] = v; });
let uid = 1;
/** A unique id per call (port of `$props.id()`: `c1`, `c2`, ...). */
export const createUniqueId = (): string => `c${uid++}`;
