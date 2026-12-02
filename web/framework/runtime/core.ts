// Reactive core: signals, lazy computeds, effects, the owner tree, component context, and the scheduler.

/* eslint-disable @typescript-eslint/no-explicit-any */

import {
  ATTACHED, cleanupSources, clearUpstreamNotified, DISPOSED, dropSourcesThrough, FRESH, HAS_ERROR,
  linkDependency, needsToRecompute, NOTIFIED, OUTDATED, OWNING, prepareSources, retainSources, RUNNING,
  sortJobs, subscribeLink, TRACKING, unsubscribeLink, unsubscribeSources, unsubscribeTarget, USER,
  type Link, type Source, type Target,
} from './graph';
export { dropSourcesThrough };

export type Equals<T> = false | ((a: T, b: T) => boolean);
export interface SignalOptions<T> {
  /** When the new value counts as unchanged (default `Object.is`; `false` notifies on every write). */
  equals?: Equals<T>;
}

/** A readable reactive value: `get()` tracks, `peek()` does not. */
export interface ReadSignal<T> {
  get(): T;
  peek(): T;
}
/** A writable reactive value. `set` takes a value or an updater `(prev) => next`. */
export interface Signal<T> extends ReadSignal<T> {
  set(v: T | ((prev: T) => T)): void;
}
export type Cleanup = () => void;

let listener: Target | undefined;
let owner: Owner | null = null;
let globalVersion = 0;
let nextId = 0;
let runSeq = 0;
let activeRun = 0;
let splitTarget: Target | undefined;
let splitReads: Link[] | undefined;

function addDependency(source: Source): Link | undefined {
  if (listener === undefined) return undefined;
  const node = linkDependency(source, listener);
  if (listener === splitTarget && node === undefined && source._node !== undefined) splitReads!.push(source._node);
  return node;
}

/** Internal (text runs): runs `fn` while recording already-linked sources re-read on the active listener. */
export function trackPartReads<T>(fn: () => T): [T, unknown[]] {
  const prevTarget = splitTarget, prevReads = splitReads;
  const reads: Link[] = [];
  splitTarget = listener;
  splitReads = reads;
  try {
    return [fn(), reads];
  } finally {
    splitTarget = prevTarget;
    splitReads = prevReads;
  }
}

/** Internal (text runs): the last source read so far, to pass to `dropSourcesThrough`. */
export function sourceMark(): unknown {
  const tail = listener?._sources;
  return tail !== undefined && tail._v !== -1 ? tail : undefined;
}

// ---------------------------------------------------------------------------------------------------------------------
// Signals & Computeds

const is = Object.is;

class SignalNode<T> implements Source, Signal<T> {
  _value: T;
  _version = 0;
  _node: Link | undefined = undefined;
  _targets: Link | undefined = undefined;
  _equals: Equals<T>;
  constructor(value: T, equals: Equals<T> | undefined) {
    this._value = value;
    this._equals = equals === undefined ? is : equals;
  }
  _refresh(): boolean { return true; }
  _subscribe(node: Link): void { subscribeLink(this, node); }
  _unsubscribe(node: Link): void { unsubscribeLink(this, node); }
  get(): T {
    const node = addDependency(this);
    if (node !== undefined) node._v = this._version;
    return this._value;
  }
  peek(): T { return this._value; }
  set(v: T | ((prev: T) => T)): void {
    const value = typeof v === 'function' ? (v as (p: T) => T)(this._value) : v;
    if (this._equals !== false && this._equals(this._value, value)) return;
    this._value = value;
    this._version++;
    globalVersion++;
    for (let node = this._targets; node !== undefined; node = node._nt) node._t._notify();
  }
}

class WatchedSignalNode<T> extends SignalNode<T> {
  _watch: (on: boolean) => void;
  _check: (() => boolean) | undefined;
  constructor(value: T, watch: (on: boolean) => void, check?: () => boolean) {
    super(value, undefined);
    this._watch = watch;
    this._check = check;
  }
  override _refresh(): boolean { return this._targets !== undefined || this._check === undefined || this._check(); }
  override _subscribe(node: Link): void {
    const first = this._targets === undefined;
    subscribeLink(this, node);
    if (first && this._targets !== undefined) this._watch(true);
  }
  override _unsubscribe(node: Link): void {
    if (this._targets === undefined) return;
    unsubscribeLink(this, node);
    if (this._targets === undefined) this._watch(false);
  }
}

/** Internal: a signal that notifies `watch(true/false)` on first/last subscriber and optionally checks staleness when unwatched. */
export function watchedSignal<T>(value: T, watch: (on: boolean) => void, check?: () => boolean): Signal<T> {
  return new WatchedSignalNode(value, watch, check);
}

/** A writable reactive value (port of `$state` for primitives and `$state.raw`). */
export function signal<T>(value: T, options?: SignalOptions<T>): Signal<T>;
export function signal<T = undefined>(): Signal<T | undefined>;
export function signal<T>(value?: T, options?: SignalOptions<T>): Signal<T> {
  return new SignalNode(value as T, options?.equals);
}

/** Alias of `signal`, to read like the `$state` it replaces. */
export const state: typeof signal = signal;

const isBranchOwnerOf = (o: Owner, c: ComputedNode<unknown>) =>
  (c._flags & OWNING) !== 0 && o._parent === c._parent && o._id === c._id;

class ComputedNode<T> implements Source, Target, ReadSignal<T> {
  _value: T = undefined as T;
  _version = 0;
  _globalVersion = globalVersion - 1;
  _flags = OUTDATED;
  _id = nextId++;
  _parent: Owner | null = null;
  _depth = 0;
  _node: Link | undefined = undefined;
  _targets: Link | undefined = undefined;
  _sources: Link | undefined = undefined;
  _fn: () => T;
  _equals: Equals<T>;
  _onEmpty: (() => void) | undefined = undefined;
  constructor(fn: () => T, equals: Equals<T> | undefined) {
    this._fn = fn;
    this._equals = equals === undefined ? is : equals;
    const base = owner !== null && listener instanceof ComputedNode && isBranchOwnerOf(owner, listener) ? owner._parent : owner;
    this._parent = base ?? (listener instanceof ComputedNode ? listener._parent : null);
  }
  _refresh(): boolean {
    this._flags &= ~NOTIFIED;
    if (this._flags & RUNNING) return false;
    if ((this._flags & (OUTDATED | TRACKING)) === TRACKING) return true;
    this._flags &= ~OUTDATED;
    if (this._globalVersion === globalVersion) return true;
    this._globalVersion = globalVersion;
    this._flags |= RUNNING;
    try {
      if (this._version > 0 && !needsToRecompute(this)) return true;
      const prevListener = listener, prevOwner = owner, prevRun = activeRun;
      activeRun = ++runSeq;
      try {
        prepareSources(this);
        listener = this;
        owner = null;
        const value = this._fn();
        if (this._flags & HAS_ERROR || this._version === 0 || this._equals === false || !this._equals(this._value, value)) {
          this._value = value;
          this._flags &= ~HAS_ERROR;
          this._version++;
        }
      } catch (err) {
        this._value = err as T;
        this._flags |= HAS_ERROR;
        this._version++;
      } finally {
        listener = prevListener;
        owner = prevOwner;
        activeRun = prevRun;
      }
      cleanupSources(this);
      return true;
    } catch (err) {
      this._flags |= OUTDATED;
      this._globalVersion = -1;
      throw err;
    } finally {
      this._flags &= ~RUNNING;
    }
  }
  _subscribe(node: Link): void {
    if (this._targets === undefined) {
      this._flags |= OUTDATED | TRACKING;
      for (let n = this._sources; n !== undefined; n = n._ns) n._s._subscribe(n);
    }
    subscribeLink(this, node);
  }
  _unsubscribe(node: Link): void {
    if (this._targets === undefined) return;
    unsubscribeLink(this, node);
    if (this._targets === undefined) {
      this._flags = (this._flags & ~(NOTIFIED | TRACKING)) | OUTDATED;
      unsubscribeSources(this._sources, this._onEmpty);
    }
  }
  _notify(): void {
    if (!(this._flags & NOTIFIED)) {
      if (this._flags & OWNING) { renderQueue.push(this); schedule(); }
      this._flags |= OUTDATED | NOTIFIED;
      for (let node = this._targets; node !== undefined; node = node._nt) node._t._notify();
    }
  }
  get(): T {
    if (this._flags & RUNNING) throw new Error('fw: cycle detected in a computed');
    const node = addDependency(this);
    this._refresh();
    if (node !== undefined) node._v = this._version;
    if (this._flags & HAS_ERROR) throw this._value;
    return this._value;
  }
  peek(): T {
    const prev = listener;
    listener = undefined;
    try { return this.get(); } finally { listener = prev; }
  }
  _update(): void {
    if ((this._flags & (NOTIFIED | TRACKING)) !== (NOTIFIED | TRACKING)) return;
    const prev = listener;
    listener = undefined;
    try { this._refresh(); } finally { listener = prev; }
  }
}

/** A lazy, memoized derived value (port of `$derived` / `$derived.by`). */
export function computed<T>(fn: () => T, options?: SignalOptions<T>): ReadSignal<T> {
  return new ComputedNode(fn, options?.equals);
}

// ---------------------------------------------------------------------------------------------------------------------
// Owners & Context

/** A node of the owner tree: what effects, components and roots belong to, and are disposed with. */
export class Owner {
  _parent: Owner | null = null;
  _depth = 0;
  _prev: Owner | null = null;
  _next: Owner | null = null;
  _first: Owner | null = null;
  _last: Owner | null = null;
  _cleanups: Cleanup | Cleanup[] | null = null;
  _ctx: Map<unknown, unknown> | null = null;
  _flags = 0;
  _id = nextId++;
}

/** Internal: marks `c` as an owning computed flushed at its tree position in the render phase. */
export function owning(c: ReadSignal<unknown>): void {
  const n = c as ComputedNode<unknown>;
  n._flags |= OWNING;
  n._parent = owner;
  n._depth = owner === null ? 0 : owner._depth + 1;
}

function attach(parent: Owner | null, child: Owner): void {
  child._parent = parent;
  child._depth = parent === null ? 0 : parent._depth + 1;
  if (parent === null) return;
  if (parent._flags & DISPOSED) { child._flags |= DISPOSED; return; }
  child._flags |= ATTACHED;
  child._prev = parent._last;
  if (parent._last !== null) parent._last._next = child;
  else parent._first = child;
  parent._last = child;
}

function detach(child: Owner): void {
  const parent = child._parent;
  if (!(child._flags & ATTACHED) || parent === null) return;
  child._flags &= ~ATTACHED;
  if (child._prev !== null) child._prev._next = child._next;
  else parent._first = child._next;
  if (child._next !== null) child._next._prev = child._prev;
  else parent._last = child._prev;
  child._prev = child._next = null;
}

function addCleanup(node: Owner, fn: Cleanup): void {
  const c = node._cleanups;
  if (c === null) node._cleanups = fn;
  else if (typeof c === 'function') node._cleanups = [c, fn];
  else c.push(fn);
}

function cleanOwner(node: Owner): void {
  const prevListener = listener, prevOwner = owner;
  listener = undefined;
  owner = null;
  let err: unknown;
  let hasErr = false;
  try {
    while (node._first !== null) {
      const child = node._first;
      detach(child);
      try { disposeTree(child); } catch (e) { if (!hasErr) { hasErr = true; err = e; } }
    }
    const c = node._cleanups;
    if (c !== null) {
      node._cleanups = null;
      if (typeof c === 'function') {
        try { c(); } catch (e) { if (!hasErr) { hasErr = true; err = e; } }
      } else {
        for (const fn of c) {
          try { fn(); } catch (e) { if (!hasErr) { hasErr = true; err = e; } }
        }
      }
    }
  } finally {
    listener = prevListener;
    owner = prevOwner;
  }
  if (hasErr) throw err;
}

function disposeTree(node: Owner): void {
  if (node._flags & DISPOSED) return;
  node._flags |= DISPOSED;
  let err: unknown;
  let hasErr = false;
  try { cleanOwner(node); } catch (e) { err = e; hasErr = true; }
  if (node instanceof EffectNode && !(node._flags & RUNNING)) {
    try { unsubscribeTarget(node); } catch (e) { if (!hasErr) { err = e; hasErr = true; } }
  }
  if (hasErr) throw err;
}

/** Disposes an owner and everything under it, and unlinks it from its parent. */
export function dispose(node: Owner): void {
  detach(node);
  disposeTree(node);
}

function disposeSafe(node: Owner): void {
  try { dispose(node); } catch { /* keep the primary error */ }
}

/** The current owner (to restore later with `runWithOwner`). */
export function getOwner(): Owner | null { return owner; }

/** Runs `fn` with `o` as the owner and no tracking. */
export function runWithOwner<T>(o: Owner | null, fn: () => T): T {
  const prevOwner = owner, prevListener = listener;
  owner = o;
  listener = undefined;
  try { return fn(); } finally { owner = prevOwner; listener = prevListener; }
}

/** Runs `fn` in a new root owner and returns its result (port of `$effect.root`). */
export function createRoot<T>(fn: (dispose: () => void) => T, parent?: Owner | null): T {
  const root = new Owner();
  if (parent === undefined) {
    root._parent = owner;
    root._depth = owner === null ? 0 : owner._depth + 1;
  } else attach(parent, root);
  try {
    return runWithOwner(root, () => fn(() => dispose(root)));
  } catch (e) {
    disposeSafe(root);
    throw e;
  }
}

/** Registers `fn` to run when the current owner is disposed or re-runs. */
export function onCleanup(fn: Cleanup): void {
  if (owner === null) return;
  if (owner._flags & DISPOSED) runWithOwner(null, fn);
  else addCleanup(owner, fn);
}

/** A function that only reads (a memo or list accessor), safe to call inside a consuming effect. */
export type Reader<T> = (() => T) & { $$r: 1 };

/** Internal: marks `fn` as a reader. */
export function reader<T>(fn: () => T): Reader<T> {
  (fn as Reader<T>).$$r = 1;
  return fn as Reader<T>;
}

/** Whether `fn` is a reader. */
export function isReader(fn: unknown): fn is Reader<unknown> {
  return typeof fn === 'function' && (fn as Reader<unknown>).$$r === 1;
}

/** Internal: an owning memo whose created DOM/effects/components dispose on re-run or parent teardown. */
export function memo<T>(fn: () => T, options?: SignalOptions<T> & { raw?: boolean }): Reader<T> {
  const parent = owner;
  let root: Owner | null = null;
  const c = new ComputedNode<T>(() => {
    if (root !== null) {
      const prev = root;
      root = null;
      try {
        dispose(prev);
      } catch (e) {
        const stale = (c._flags & OUTDATED) !== 0 || c._globalVersion !== globalVersion;
        retainSources(c, stale, clearUpstreamNotified);
        if (stale && (c._flags & TRACKING) !== 0 && (c._flags & OUTDATED) === 0) c._notify();
        throw e;
      }
    }
    const r = new Owner();
    r._id = c._id;
    const dead = parent !== null && (parent._flags & DISPOSED) !== 0;
    if (dead) r._flags |= DISPOSED;
    else { root = r; attach(parent, r); }
    owner = r;
    try {
      const v = fn();
      return (!options?.raw && typeof v === 'function' && !isReader(v) ? memo(v as () => unknown) : v) as T;
    } catch (e) {
      if (!dead) { disposeSafe(r); root = null; }
      throw e;
    }
  }, options?.equals);
  c._flags |= OWNING;
  c._parent = parent;
  c._depth = parent === null ? 0 : parent._depth + 1;
  if (options?.raw) {
    c._onEmpty = () => {
      if (root === null) return;
      const prev = root;
      root = null;
      c._version = 0;
      c._globalVersion = globalVersion - 1;
      dispose(prev);
    };
  }
  const prev = listener;
  listener = undefined;
  try { c._refresh(); } finally { listener = prev; }
  return reader(() => c.get());
}

/** Internal: creates an attached child root owner. */
export function ownedRoot(parent: Owner | null): Owner {
  const root = new Owner();
  attach(parent, root);
  return root;
}

/** Internal: swaps the active owner for a zero-closure `try/finally` scope. */
export function swapOwner(next: Owner | null): Owner | null {
  const prev = owner;
  owner = next;
  return prev;
}

/** Sets a context value for the current component and its subtree (port of `setContext`). */
export function setContext<T>(key: unknown, value: T): T {
  if (owner === null) throw new Error('fw: setContext outside a component');
  (owner._ctx ??= new Map()).set(key, value);
  return value;
}

function findContext(key: unknown): Map<unknown, unknown> | null {
  for (let o = owner; o !== null; o = o._parent) if (o._ctx !== null && o._ctx.has(key)) return o._ctx;
  return null;
}

/** The nearest context value for `key` above the current owner (port of `getContext`). */
export function getContext<T>(key: unknown): T | undefined { return findContext(key)?.get(key) as T | undefined; }

/** Whether a context value for `key` is set above the current owner. */
export function hasContext(key: unknown): boolean { return findContext(key) !== null; }

export interface Context<T> {
  readonly key: symbol;
  readonly defaultValue: T;
  set(value: T): T;
  get(): T;
}

/** A typed context (port of Svelte's `createContext`). */
export function createContext<T>(defaultValue: T): Context<T>;
export function createContext<T>(): Context<T | undefined>;
export function createContext<T>(defaultValue?: T): Context<T | undefined> {
  const key = Symbol('context');
  return {
    key,
    defaultValue,
    set: (v) => setContext(key, v),
    get: () => (hasContext(key) ? getContext<T>(key) : defaultValue),
  };
}

// ---------------------------------------------------------------------------------------------------------------------
// Effects & Scheduler

interface Job {
  readonly _id: number;
  readonly _parent: Owner | null;
  readonly _depth: number;
  _flags: number;
  _update(): void;
}

let renderQueue: Job[] = [];
let renderSpare: Job[] = [];
let userQueue: EffectNode[] = [];
let userSpare: EffectNode[] = [];
let scheduled = false;
let flushing = false;
let batchDepth = 0;
let batchFlush = false;
let flushError: unknown;
let hasFlushError = false;
let deferredOwner: Owner | null | undefined = undefined;
let deferredFns: (() => void | Cleanup)[] | null = null;
const MAX_SPARE_QUEUE = 256;

class EffectNode extends Owner implements Target {
  _sources: Link | undefined = undefined;
  _fn: (prev: any) => any;
  _value: unknown;
  constructor(fn: (prev: any) => any, value: unknown, flags: number) {
    super();
    this._fn = fn;
    this._value = value;
    this._flags = flags | TRACKING | FRESH;
  }
  _notify(): void {
    if (!(this._flags & NOTIFIED)) {
      this._flags |= NOTIFIED;
      (this._flags & USER ? userQueue : renderQueue).push(this);
      schedule();
    }
  }
  _update(): void {
    if (this._flags & DISPOSED) return;
    const f = this._flags;
    this._flags = f & ~NOTIFIED;
    if (f & FRESH || needsToRecompute(this)) this._run();
  }
  _run(): void {
    cleanOwner(this);
    if (this._flags & DISPOSED) return;
    const prevListener = listener, prevOwner = owner, prevRun = activeRun;
    activeRun = ++runSeq;
    prepareSources(this);
    listener = this;
    owner = this;
    this._flags = (this._flags | RUNNING) & ~FRESH;
    let threw = false;
    try {
      if (this._flags & USER) {
        const r = this._fn(undefined);
        if (typeof r === 'function') {
          if (this._flags & DISPOSED) runWithOwner(null, r);
          else addCleanup(this, r);
        }
      } else this._value = this._fn(this._value);
    } catch (e) {
      threw = true;
      throw e;
    } finally {
      listener = prevListener;
      owner = prevOwner;
      activeRun = prevRun;
      this._flags &= ~RUNNING;
      try {
        cleanupSources(this);
      } finally {
        if (this._flags & DISPOSED) {
          try { cleanOwner(this); } catch (e) { if (!threw) throw e; }
          finally { try { unsubscribeTarget(this); } catch (e) { if (!threw) throw e; } }
        } else if (threw) {
          try { cleanOwner(this); } catch { /* keep the effect's own error */ }
        }
      }
    }
  }
}

function flushMicrotask(): void {
  scheduled = false;
  flush();
}

function schedule(): void {
  if (!scheduled) {
    scheduled = true;
    queueMicrotask(flushMicrotask);
  }
}

function recordFlushError(err: unknown): void {
  if (!hasFlushError) { hasFlushError = true; flushError = err; }
}

/** Internal: records a cleanup error for after the current flush, or throws immediately outside flush. */
export function deferFlushError(err: unknown): void {
  if (!flushing) throw err;
  recordFlushError(err);
}

function drain(isUser: boolean): void {
  const q = isUser ? userQueue : renderQueue;
  if (q.length === 0) return;
  if (isUser) userQueue = userSpare;
  else renderQueue = renderSpare;
  try {
    sortJobs(q);
    for (let i = 0; i < q.length; i++) {
      try { q[i]!._update(); } catch (e) { recordFlushError(e); }
    }
  } finally {
    const spare = q.length <= MAX_SPARE_QUEUE ? ((q.length = 0), q) : [];
    if (isUser) userSpare = spare as EffectNode[];
    else renderSpare = spare;
  }
}

/** Runs every pending effect synchronously in render-then-user cycles (port of `flushSync`). */
export function flush(): void {
  if (flushing) return;
  if (batchDepth > 0) { batchFlush = true; return; }
  flushing = true;
  const prevFlushError = flushError, prevHasFlushError = hasFlushError;
  flushError = undefined;
  hasFlushError = false;
  let hasErr = false;
  let err: unknown;
  let rounds = 0;
  try {
    while (renderQueue.length > 0 || userQueue.length > 0) {
      if (++rounds > 1000) {
        for (const e of renderQueue) e._flags &= ~NOTIFIED;
        for (const e of userQueue) e._flags &= ~NOTIFIED;
        renderQueue = [];
        renderSpare = [];
        userQueue = [];
        userSpare = [];
        throw new Error('fw: effects kept writing what they read (more than 1000 rounds in one flush)');
      }
      drain(false);
      drain(true);
    }
  } finally {
    hasErr = hasFlushError;
    err = flushError;
    flushError = prevFlushError;
    hasFlushError = prevHasFlushError;
    flushing = false;
  }
  if (hasErr) throw err;
}

/** Resolves after pending updates have been applied to the DOM (port of `tick`). */
export async function tick(): Promise<void> {
  await Promise.resolve();
  flush();
}

/** Groups writes; any `flush()` inside `fn` is deferred until the outermost batch finishes without throwing. */
export function batch<T>(fn: () => T): T {
  batchDepth++;
  let threw = false;
  try {
    return fn();
  } catch (e) {
    threw = true;
    throw e;
  } finally {
    batchDepth--;
    if (batchDepth === 0 && batchFlush) {
      batchFlush = false;
      if (!threw) flush();
    }
  }
}

/** Runs `fn` without tracking what it reads (port of `untrack`). */
export function untrack<T>(fn: () => T): T {
  if (listener === undefined) return fn();
  const prev = listener;
  listener = undefined;
  try { return fn(); } finally { listener = prev; }
}

/** Whether code runs inside an effect or computed that tracks reads. */
export function isTracking(): boolean { return listener !== undefined; }

/** Internal: a DOM binding that runs synchronously now and in the render phase on updates. */
export function renderEffect<T>(fn: (prev: T) => T, init?: T): void {
  if (owner !== null && (owner._flags & DISPOSED) !== 0) return;
  const e = new EffectNode(fn, init, 0);
  attach(owner, e);
  e._run();
}

/** A side effect (port of `$effect`): runs after DOM updates; top-level component effects defer until after render. */
export function effect(fn: () => void | Cleanup): void {
  if (deferredOwner !== undefined && owner === deferredOwner && listener === undefined) {
    if (deferredFns === null) deferredFns = [fn];
    else deferredFns.push(fn);
  } else effectNow(fn);
}

/** Internal: a user effect created immediately without component-mount deferral. */
export function effectNow(fn: () => void | Cleanup): void {
  if (owner !== null && (owner._flags & DISPOSED) !== 0) return;
  const e = new EffectNode(fn, undefined, USER);
  attach(owner, e);
  userQueue.push(e);
  e._flags |= NOTIFIED;
  schedule();
}

/** Internal: `[stableOwner, siteKey, runId, computedKey]` for `propJsx`. */
export function propScope(): readonly [Owner | null, object | null, number, object | null] {
  if (owner === null) {
    let p = listener instanceof ComputedNode ? listener._parent : null;
    while (p !== null && (p._flags & DISPOSED) !== 0) p = p._parent;
    return [p, null, activeRun, listener ?? null];
  }
  if ((owner as unknown) === listener) return [owner._parent, owner, activeRun, null];
  if (listener instanceof ComputedNode && isBranchOwnerOf(owner, listener)) return [owner._parent, listener, activeRun, null];
  return [owner, owner, activeRun, null];
}

/** Internal: maps each component's props object to its component owner (used by `propJsx`). */
export const propOwners = new WeakMap<object, Owner>();

/** Internal: creates a component owner and runs `Comp(props)` untracked with deferred effects. */
export function runComponent<P>(Comp: (props: P) => JSX.Element, props: P): JSX.Element {
  const o = new Owner();
  attach(owner, o);
  if (props !== null && typeof props === 'object') propOwners.set(props as object, o);
  const prevOwner = owner, prevListener = listener, prevDeferredOwner = deferredOwner, prevDeferredFns = deferredFns;
  owner = o;
  listener = undefined;
  deferredOwner = o;
  deferredFns = null;
  try {
    let out: JSX.Element;
    let fns: (() => void | Cleanup)[] | null;
    try {
      out = Comp(props);
      fns = deferredFns as (() => void | Cleanup)[] | null;
    } finally {
      deferredOwner = prevDeferredOwner;
      deferredFns = prevDeferredFns;
    }
    if (fns !== null) for (let i = 0; i < fns.length; i++) effectNow(fns[i]!);
    return out;
  } catch (e) {
    disposeSafe(o);
    throw e;
  } finally {
    owner = prevOwner;
    listener = prevListener;
  }
}

/** Like `effect`, but runs synchronously and before DOM bindings (port of `$effect.pre`). */
effect.pre = function pre(fn: () => void | Cleanup): void {
  renderEffect<unknown>(() => {
    const r = fn();
    if (typeof r === 'function') onCleanup(r);
    return undefined;
  });
};

/** Runs `fn` once after the component is in the DOM, untracked (port of `onMount`). */
export function onMount(fn: () => void | Cleanup): void { effect(() => untrack(fn)); }

/** Runs `fn` when the current component is torn down (port of `onDestroy`). */
export const onDestroy = onCleanup;
