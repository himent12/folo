// Components and props. A component is a plain function `(props) => JSX.Element`, run once. Its props object has
// getters for dynamic values (the compiler emits them), so reading `props.x` where it is used tracks it; never
// destructure props at the top of a component (that reads them once). These helpers keep the getters intact.

import { computed, memo, onCleanup, propOwners, propScope, runComponent, runWithOwner, signal, untrack, type Owner, type Reader, type Signal } from './core';

/** A component: called once with its props; returns what it renders. */
export type Component<P = Record<string, never>> = (props: P) => JSX.Element;

/** The props type of a component. */
export type ComponentProps<C> = C extends (props: infer P) => unknown ? P : never;

/** Internal: calls a component untracked, in an owner of its own (its context scope). */
export function createComponent<P>(Comp: (props: P) => JSX.Element, props: P): JSX.Element {
  return runComponent(Comp, props);
}

type AnyProps = Record<PropertyKey, unknown>;
type Source = AnyProps | (() => AnyProps | null | undefined) | null | undefined | false;

/** Internal marker on reactive props proxies (`mergeProps`, `splitProps`, `defaults`). */
export const PROXY = Symbol('fw.props');
const DEEP = Symbol.for('fw.deep');
const MEMOS = Symbol('fw.memos');
const JSX_MEMOS = Symbol('fw.jsxMemos');

const isInternal = (k: PropertyKey) => k === MEMOS || k === JSX_MEMOS;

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

function resolve(s: Source): AnyProps | null | undefined | false {
  return typeof s === 'function' ? s() : s;
}

/** The descriptor `obj[key]` reads through (walking the prototype chain is not needed: props are own properties). */
function descriptor(obj: object, key: PropertyKey): PropertyDescriptor | undefined {
  return Reflect.getOwnPropertyDescriptor(obj, key);
}

/** The nearest component owner reading through a props wrapper (`splitProps`, `defaults`, `mergeProps`). */
let activePropOwner: Owner | null = null;

function readFrom(wrapper: object, src: AnyProps, key: PropertyKey): unknown {
  if (activePropOwner !== null) return src[key as string];
  const o = propOwners.get(wrapper);
  if (o === undefined) return src[key as string];
  activePropOwner = o;
  try {
    return src[key as string];
  } finally {
    activePropOwner = null;
  }
}

/** A live descriptor for `src[key]`: a getter, and a setter only if `src` has one (a bound prop). */
function live(src: AnyProps, key: PropertyKey, d = descriptor(src, key)): PropertyDescriptor {
  return {
    configurable: true,
    enumerable: true,
    get(this: object) {
      return readFrom(this, src, key);
    },
    set: d?.set ? (v: unknown) => (src[key as string] = v) : undefined,
  };
}

function copyProp(out: AnyProps, src: AnyProps, key: PropertyKey, d = descriptor(src, key), define = false): void {
  if (d === undefined) setDataProp(out, key, undefined, define);
  else if (d.get === undefined && d.set === undefined) setDataProp(out, key, d.value, define);
  else Object.defineProperty(out, key, live(src, key, d));
}

function copyFallback(out: AnyProps, d: AnyProps, key: PropertyKey): void {
  const dd = descriptor(d, key)!;
  if (dd.get === undefined && dd.set === undefined) setDataProp(out, key, dd.value);
  else Object.defineProperty(out, key, { configurable: true, enumerable: true, get: () => d[key as string] });
}

function makeSignalView<T>(get: () => T, write: (v: T) => void): Signal<T> {
  return {
    get,
    peek: () => untrack(get),
    set(v) {
      write(typeof v === 'function' ? (v as (p: T) => T)(untrack(get)) : v);
    },
  };
}

type Merged<T extends unknown[]> = T extends [infer A, ...infer R] ? Omit<NonFunction<A>, keyof Merged<R>> & Merged<R> : unknown;
type NonFunction<A> = A extends () => infer O ? NonNullable<O> : NonNullable<A>;

/**
 * Merges props objects; a later one wins for every key it has (even `undefined`, as with Svelte's spread). Getters and
 * setters are kept, so the result stays reactive and `$bindable` writes still reach the parent. A function source is
 * a reactive spread (`{...obj}` of a changing object): then the result is a proxy that re-reads it.
 */
export function mergeProps<T extends Source[]>(...sources: T): Merged<T> {
  let dynamic = false;
  for (const s of sources) if (typeof s === 'function' || (s && (s as AnyProps)[PROXY])) dynamic = true;
  if (!dynamic) {
    const out: AnyProps = {};
    for (const s of sources) {
      if (!s) continue;
      for (const key of Reflect.ownKeys(s)) if (!isInternal(key)) copyProp(out, s as AnyProps, key, descriptor(s, key), true);
    }
    return out as Merged<T>;
  }
  const find = (key: PropertyKey): AnyProps | undefined => {
    for (let i = sources.length - 1; i >= 0; i--) {
      const s = resolve(sources[i]);
      if (s && key in s) return s;
    }
    return undefined;
  };
  const proxy: AnyProps = new Proxy({} as AnyProps, {
    get(_, key) {
      if (key === PROXY) return true;
      const s = find(key);
      return s ? readFrom(proxy, s, key) : undefined;
    },
    set(_, key, value) {
      const s = find(key);
      if (s) s[key as string] = value;
      return true;
    },
    has: (_, key) => find(key) !== undefined,
    ownKeys() {
      const keys = new Set<PropertyKey>();
      for (const s of sources) {
        const o = resolve(s);
        if (o) for (const k of Reflect.ownKeys(o)) if (!isInternal(k)) keys.add(k);
      }
      return [...keys] as (string | symbol)[];
    },
    getOwnPropertyDescriptor(_, key) {
      const s = find(key);
      return s ? live(s, key) : undefined;
    },
  });
  return proxy as Merged<T>;
}

/**
 * Splits props into objects with the listed keys and one with the rest (port of `let { a, b, ...rest } = $props()`).
 * Every part stays live: reads go through to `props`, and so do writes (`$bindable`).
 */
export function splitProps<T extends object, K extends readonly (keyof T)[]>(props: T, keys: K): [Pick<T, K[number]>, Omit<T, K[number]>];
export function splitProps<T extends object, K1 extends readonly (keyof T)[], K2 extends readonly (keyof T)[]>(
  props: T,
  keys1: K1,
  keys2: K2,
): [Pick<T, K1[number]>, Pick<T, K2[number]>, Omit<T, K1[number] | K2[number]>];
export function splitProps(props: AnyProps, ...lists: readonly PropertyKey[][]): AnyProps[] {
  const excluded = new Set<PropertyKey>(lists.length === 1 ? lists[0] : lists.flat());
  if (!isProxy(props)) {
    const parts: AnyProps[] = lists.map((keys) => {
      const part: AnyProps = {};
      for (const key of keys) copyProp(part, props, key);
      return part;
    });
    const rest: AnyProps = {};
    for (const key of Reflect.ownKeys(props)) if (!isInternal(key) && !excluded.has(key)) copyProp(rest, props, key);
    parts.push(rest);
    return parts;
  }
  const parts: AnyProps[] = lists.map((keys) => {
    const part: AnyProps = {};
    for (const key of keys) Object.defineProperty(part, key, live(props, key));
    return part;
  });
  const restProxy: AnyProps = new Proxy({} as AnyProps, {
    get: (_, key) => (key === PROXY ? true : excluded.has(key) ? undefined : readFrom(restProxy, props, key)),
    set: (_, key, value) => ((props[key as string] = value), true),
    has: (_, key) => !excluded.has(key) && key in props,
    ownKeys: () => Reflect.ownKeys(props).filter((k) => !isInternal(k) && !excluded.has(k)) as (string | symbol)[],
    getOwnPropertyDescriptor: (_, key) => (excluded.has(key) || !(key in props) ? undefined : live(props, key)),
  });
  parts.push(restProxy);
  return parts;
}

type WithDefaults<T, D> = Omit<T, keyof D> & { [K in keyof D & keyof T]-?: Exclude<T[K], undefined> };

/**
 * Props with fallbacks: `props.x` is `defaults.x` while the parent passes `undefined` (or nothing), as with
 * `let { x = 1 } = $props()`. Other keys pass through; writes go to the parent.
 */
export function defaults<T extends object, const D extends Partial<T>>(props: T, fallbacks: D): WithDefaults<T, D> {
  const p = props as AnyProps;
  const d = fallbacks as AnyProps;
  if (!isProxy(p) && !isProxy(d)) {
    const out: AnyProps = {};
    for (const key of Reflect.ownKeys(p)) {
      if (isInternal(key)) continue;
      const dp = descriptor(p, key)!;
      const hasFallback = Object.prototype.hasOwnProperty.call(d, key);
      if (dp.get === undefined && dp.set === undefined) {
        if (dp.value !== undefined || !hasFallback) setDataProp(out, key, dp.value);
        else copyFallback(out, d, key);
      } else if (hasFallback) {
        Object.defineProperty(out, key, {
          configurable: true,
          enumerable: true,
          get(this: object) {
            const v = readFrom(this, p, key);
            return v === undefined ? d[key as string] : v;
          },
          set: dp.set ? (v: unknown) => (p[key as string] = v) : undefined,
        });
      } else Object.defineProperty(out, key, live(p, key, dp));
    }
    for (const key of Reflect.ownKeys(d)) {
      if (!isInternal(key) && !Object.prototype.hasOwnProperty.call(p, key)) copyFallback(out, d, key);
    }
    return out as WithDefaults<T, D>;
  }
  const read = (wrapper: object, key: PropertyKey) => {
    const v = readFrom(wrapper, p, key);
    return v === undefined && key in d ? d[key as string] : v;
  };
  const defProxy: AnyProps = new Proxy({} as AnyProps, {
    get: (_, key) => (key === PROXY ? true : read(defProxy, key)),
    set: (_, key, value) => ((p[key as string] = value), true),
    has: (_, key) => key in p || key in d,
    ownKeys: () => [...new Set([...Reflect.ownKeys(p), ...Reflect.ownKeys(d)])].filter((k) => !isInternal(k)) as (string | symbol)[],
    getOwnPropertyDescriptor: (_, key) => (!(key in p) && !(key in d) ? undefined : { ...live(p, key), get: () => read(defProxy, key) }),
  });
  return defProxy as WithDefaults<T, D>;
}

/**
 * A `$bindable` prop as a signal. Bound by the parent (`bind:value={sig}`): reads and writes go to the parent's
 * signal. Not bound: writes are local, until the parent's value changes (Svelte's semantics: any change, even back to
 * the value the write was made over). `fallback` stands in while the value is `undefined`.
 */
export function bindable<T extends object, K extends keyof T>(props: T, key: K, fallback?: Exclude<T[K], undefined>): Signal<Exclude<T[K], undefined>>;
export function bindable<T extends object, K extends keyof T>(props: T, key: K): Signal<T[K]>;
export function bindable(props: AnyProps, key: string, fallback?: unknown): Signal<unknown> {
  if (descriptor(props, key)?.set) {
    return makeSignalView(
      () => {
        const v = props[key];
        return v === undefined ? fallback : v;
      },
      (v) => {
        props[key] = v;
      },
    );
  }
  // As Svelte's prop: a local write holds until the parent's value changes, whatever it changes to (A → B → A too).
  // The parent's value is boxed anew each time what it reads changes, so a write holds while the box it was made over
  // is the current one.
  const parent = computed(() => ({ v: props[key] }));
  const local = signal<{ v: unknown; over: { v: unknown } } | null>(null, { equals: false });
  return makeSignalView(
    () => {
      const p = parent.get();
      const l = local.get();
      return l !== null && l.over === p ? l.v : p.v === undefined ? fallback : p.v;
    },
    (v) => local.set({ v, over: parent.peek() }),
  );
}

/**
 * Internal: a component prop memoized as Svelte 5 memoizes non-trivial prop expressions (`$.derived`): the getter
 * reads a lazy computed, so the child sees a new value (and its effects re-run) only when the value changed.
 */
export function propMemo(holder: object, key: string, fn: () => unknown): unknown {
  let memos = (holder as Record<symbol, Record<string, ReturnType<typeof computed>> | undefined>)[MEMOS];
  if (memos === undefined) Object.defineProperty(holder, MEMOS, { value: (memos = {}) });
  return (memos[key] ??= computed(fn)).get();
}

interface SiteRec {
  run: number;
  occ: number;
  list: (Reader<unknown> | undefined)[];
}

interface JsxSlot {
  cond: Map<Owner | null, { reader: Reader<unknown>; claimedBy: object | null }>;
  bySite: WeakMap<object, SiteRec>;
}

/** Runs `fn` with `activePropOwner` cleared so nested JSX props resolve against their own component owner. */
function withoutPropOwner<T>(fn: () => T): T {
  if (activePropOwner === null) return fn();
  const prev = activePropOwner;
  activePropOwner = null;
  try {
    return fn();
  } finally {
    activePropOwner = prev;
  }
}

function nextSiteSlot(bySite: WeakMap<object, SiteRec>, key: object, runId: number): [SiteRec, number] {
  let rec = bySite.get(key);
  if (rec === undefined) bySite.set(key, (rec = { run: runId, occ: 0, list: [] }));
  else if (rec.run !== runId) {
    rec.run = runId;
    rec.occ = 0;
  }
  return [rec, rec.occ++];
}

function mountSiteMemo(rec: SiteRec, idx: number, targetOwner: Owner | null, fn: () => unknown): unknown {
  const created = withoutPropOwner(() =>
    runWithOwner(targetOwner, () => {
      const r = memo(fn, { raw: true });
      rec.list[idx] = r;
      if (targetOwner !== null) onCleanup(() => { if (rec.list[idx] === r) rec.list[idx] = undefined; });
      return r;
    }),
  );
  return withoutPropOwner(() => created());
}

/**
 * Internal: a component prop whose expression directly evaluates JSX. Runs lazily inside a raw owning memo so:
 * - A presence check (`props.x ?` inside `cond`/`computed`) runs under the enclosing owner (never `null`) and is
 *   claimed by the first live insertion under that owner (no double-mount, no leaked effects).
 * - Distinct sibling insertions or multiple reads within one insertion (`[props.x, props.x]`) keep distinct DOM nodes.
 * - Reactive updates inside an insertion reuse its memo on the stable enclosing owner without double-mounting, and
 *   unsubscribed memos dispose their subtree when hidden.
 * - Returned functions (e.g. `flag ? <em /> : callback`) are preserved without eager invocation.
 */
export function propJsx(holder: object, key: string, fn: () => unknown): unknown {
  let slots = (holder as Record<symbol, Record<string, JsxSlot | undefined> | undefined>)[JSX_MEMOS];
  if (slots === undefined) Object.defineProperty(holder, JSX_MEMOS, { value: (slots = {}) });
  const slot = (slots[key] ??= { cond: new Map(), bySite: new WeakMap() });
  const [target, site, runId, computedKey] = propScope();

  // Read inside a non-owning computed / cond (`owner === null`): attach to the computed's creation owner or consuming component owner.
  if (site === null) {
    const compOwner = target ?? activePropOwner ?? propOwners.get(holder) ?? null;
    if (computedKey !== null) {
      const [rec, idx] = nextSiteSlot(slot.bySite, computedKey, runId);
      if (idx > 0) {
        const existing = rec.list[idx];
        return existing !== undefined ? withoutPropOwner(() => existing()) : mountSiteMemo(rec, idx, compOwner, fn);
      }
    }
    let entry = slot.cond.get(compOwner);
    if (entry === undefined) {
      entry = withoutPropOwner(() =>
        runWithOwner(compOwner, () => {
          const created = { reader: memo(fn, { raw: true }), claimedBy: null as object | null };
          slot.cond.set(compOwner, created);
          if (compOwner !== null) onCleanup(() => { if (slot.cond.get(compOwner) === created) slot.cond.delete(compOwner); });
          return created;
        }),
      );
    }
    return withoutPropOwner(() => entry!.reader());
  }

  // Read at a concrete insertion / effect / component site: track occurrence within each evaluation run.
  const [rec, idx] = nextSiteSlot(slot.bySite, site, runId);
  const existing = rec.list[idx];
  if (existing !== undefined) return withoutPropOwner(() => existing());

  // Claim an unclaimed `cond()` memo from an enclosing owner so `props.x ? <div>{props.x}</div> : null` mounts once.
  if (slot.cond.size > 0) {
    for (let cur = target; cur !== null; cur = cur._parent) {
      const entry = slot.cond.get(cur);
      if (entry !== undefined && entry.claimedBy === null) {
        const claim = {};
        entry.claimedBy = claim;
        rec.list[idx] = entry.reader;
        if (target !== null) {
          runWithOwner(target, () => {
            onCleanup(() => {
              if (entry.claimedBy === claim) entry.claimedBy = null;
              if (rec.list[idx] === entry.reader) rec.list[idx] = undefined;
            });
          });
        }
        return withoutPropOwner(() => entry.reader());
      }
    }
  }

  return mountSiteMemo(rec, idx, target, fn);
}

/** Internal: a memoized spread source (`{...attrs()}` on a component), read lazily. */
export function derive(fn: () => unknown): () => unknown {
  const c = computed(fn);
  return () => c.get();
}

/** Internal: a `bind:name={sig}` on a component, as a getter/setter pair for `mergeProps`. */
export function bound(name: string, sig: { get(): unknown; set(v: unknown): void }): AnyProps {
  const out: AnyProps = {};
  Object.defineProperty(out, name, { configurable: true, enumerable: true, get: () => sig.get(), set: (v) => sig.set(v) });
  return out;
}

/** A `{get, set}` view of `obj[key]` (for `bind:value={field(form, 'name')}` on a `deep` object or a props object). */
export function field<T extends object, K extends keyof T>(obj: T, key: K): Signal<T[K]> {
  return makeSignalView(
    () => obj[key],
    (v) => {
      obj[key] = v;
    },
  );
}

let uid = 1;
/** A unique id per call (port of `$props.id()`; the same `c1`, `c2`, ... sequence Svelte hands out). */
export function createUniqueId(): string {
  return `c${uid++}`;
}
