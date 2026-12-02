// Control flow: `Show`, `For`, `Index`, `Switch`/`Match`, `Key`, `Dynamic`, and `Portal`.

import {
  computed, deferFlushError, dispose, getOwner, isReader, memo, onCleanup, ownedRoot, owning,
  reader, renderEffect, signal, swapOwner, untrack, type Owner, type ReadSignal, type Reader, type Signal,
} from './core';
import { ref, spread, type Ref } from './attrs';
import { createComponent, splitProps } from './component';
import { clearLeaves, insert, type PortalMarker } from './dom';
import { enterBranch, exitBranch, leaveBranch, type BranchTransitions } from './motion';

type Falsy = false | 0 | '' | null | undefined;
interface RowBase { root: Owner; value: JSX.Element; t: BranchTransitions }
interface FallbackSlot { root: Owner; value: JSX.Element }

const EMPTY_KEYS: readonly unknown[] = [];
const sameKey = (a: unknown, b: unknown): boolean => a === b || (a !== a && b !== b);
const settle = (v: JSX.Element): JSX.Element => (typeof v === 'function' && !isReader(v) ? memo(v as () => JSX.Element) : v);

function resolveChild(ch: unknown): JSX.Element;
function resolveChild<A>(ch: unknown, arg: A): JSX.Element;
function resolveChild<A>(ch: unknown, arg?: A): JSX.Element {
  if (typeof ch !== 'function' || isReader(ch)) return ch as JSX.Element;
  return arguments.length > 1 ? (ch as (a: A) => JSX.Element)(arg as A) : (ch as () => JSX.Element)();
}

function disposeSafe(root: Owner): void { try { dispose(root); } catch { /* keep the primary error */ } }
function disposeRoots(rows: readonly { root: Owner }[], from: number, to: number): void { for (let i = from; i < to; i++) disposeSafe(rows[i]!.root); }
function setItemSignal<T>(sig: Signal<T>, item: T): void { sig.set(typeof item === 'function' ? ((() => item) as unknown as T) : item); }

function mountList(mapped: ReadSignal<JSX.Element[]>): JSX.Element {
  owning(mapped);
  try { mapped.peek(); } catch { /* thrown again where the list is read */ }
  return reader(() => mapped.get());
}

function branchMemo<S>(select: () => S, render: (s: S) => JSX.Element): Reader<JSX.Element> {
  let ran = false, prevT: BranchTransitions = null, prevV: JSX.Element = undefined;
  return memo(() => {
    const s = select();
    if (prevT !== null) {
      const t0 = prevT, v0 = prevV;
      prevT = null;
      prevV = undefined;
      leaveBranch(t0, v0);
    }
    enterBranch(ran);
    let v: JSX.Element, t: BranchTransitions = null;
    try { v = render(s); } finally { t = exitBranch(); }
    ran = true;
    prevT = t;
    prevV = v;
    return settle(v);
  });
}

function initRow<A, B>(ran: boolean, fn: (a: A, b: B) => JSX.Element, a: A, b: B, row: RowBase): void {
  const prevOwner = swapOwner(row.root);
  try {
    enterBranch(ran);
    let raw: JSX.Element;
    try { raw = fn(a, b); } finally { row.t = exitBranch(); }
    row.value = settle(raw);
  } catch (e) {
    disposeSafe(row.root);
    throw e;
  } finally {
    swapOwner(prevOwner);
  }
}

function createFallback(parent: Owner | null, props: { fallback?: JSX.Element }, getRan: () => boolean): FallbackSlot {
  const root = ownedRoot(parent);
  const prevOwner = swapOwner(root);
  let value: JSX.Element;
  try {
    value = memo(() => {
      enterBranch(getRan(), false);
      try { return props.fallback; } finally { exitBranch(); }
    });
    (value as Reader<JSX.Element>)();
  } catch (e) {
    disposeSafe(root);
    throw e;
  } finally {
    swapOwner(prevOwner);
  }
  return { root, value };
}

function dropRow(row: RowBase): void {
  if (row.t !== null) leaveBranch(row.t, row.value);
  dispose(row.root);
}

function dropRows(rows: readonly RowBase[], from: number, to: number, noteDrop: (e: unknown) => void): void {
  for (let i = from; i < to; i++) try { dropRow(rows[i]!); } catch (e) { noteDrop(e); }
}

function rowValues(rows: readonly RowBase[], n = rows.length): JSX.Element[] {
  const next = new Array<JSX.Element>(n);
  for (let i = 0; i < n; i++) next[i] = rows[i]!.value;
  return next;
}

// ---------------------------------------------------------------------------------------------------------------------
// Show

export interface ShowProps<T> {
  when: T | Falsy;
  keyed?: boolean;
  fallback?: JSX.Element;
  children: JSX.Element | ((value: () => NonNullable<Exclude<T, Falsy>>) => JSX.Element);
}

/** `{#if when}children{:else}fallback{/if}`. */
export function Show<T>(props: ShowProps<T>): JSX.Element {
  const keyed = props.keyed;
  const value = computed(() => props.when);
  const cond = keyed ? value : computed(() => value.get(), { equals: (a, b) => !a === !b });
  return branchMemo(
    () => cond.get(),
    (c) => (!c ? props.fallback : untrack(() => resolveChild(props.children, keyed ? () => c : () => value.get()))),
  );
}

// ---------------------------------------------------------------------------------------------------------------------
// For

export interface ForProps<T> {
  each: readonly T[] | null | undefined | false;
  key?: (item: T, index: number) => unknown;
  fallback?: JSX.Element;
  children: (item: () => T, index: () => number) => JSX.Element;
}

interface Row<T> extends RowBase { key: unknown; item: T; sig: Signal<T> | null; idx: Signal<number> | null }

function matchesRange<T>(rows: readonly Row<T>[], keys: readonly unknown[], rowFrom: number, rowTo: number, keyFrom: number, ex1: unknown, ex2: unknown): boolean {
  for (let i = rowFrom, j = keyFrom; i <= rowTo; i++, j++) {
    const k = rows[i]!.key;
    if (!sameKey(k, keys[j]) || sameKey(k, ex1) || sameKey(k, ex2)) return false;
  }
  return true;
}

/** Keyed list (port of `{#each list as item, i (key)}`). */
export function For<T>(props: ForProps<T>): JSX.Element {
  const parent = getOwner(), keyFn = props.key, fn = props.children, withIndex = fn.length > 1;
  let rows: Row<T>[] = [], fallback: FallbackSlot | null = null, out: JSX.Element[] = [], outDirty = false, ran = false;

  const make = (item: T, i: number, key: unknown): Row<T> => {
    const sig = keyFn ? signal(item) : null;
    const idx = withIndex ? signal(i) : null;
    const row: Row<T> = { key, item, sig, idx, root: ownedRoot(parent), value: undefined, t: null };
    initRow(ran, fn, sig ? () => sig.get() : () => item, idx ? () => idx.get() : () => i, row);
    return row;
  };

  const update = (row: Row<T>, item: T, i: number) => {
    if (row.item !== item) { row.item = item; if (row.sig !== null) setItemSignal(row.sig, item); }
    row.idx?.set(i);
  };

  return mountList(computed(() => {
    const list = props.each || [];
    const n = list.length;
    let keys: readonly unknown[] = EMPTY_KEYS;
    if (n > 0) {
      const ks = new Array<unknown>(n);
      for (let j = 0; j < n; j++) ks[j] = keyFn ? keyFn(list[j]!, j) : list[j];
      keys = ks;
    }
    return untrack(() => {
      let dropErr: unknown, hasDropErr = false;
      const noteDrop = (e: unknown) => { if (!hasDropErr) { hasDropErr = true; dropErr = e; } };
      const done = (nextOut?: JSX.Element[]): JSX.Element[] => {
        ran = true;
        if (nextOut !== undefined) { out = nextOut; outDirty = false; }
        else if (outDirty) { out = n === 0 ? (fallback !== null ? [fallback.value] : []) : rowValues(rows, n); outDirty = false; }
        if (hasDropErr) deferFlushError(dropErr);
        return out;
      };
      if (n === 0) {
        if (rows.length > 0) { dropRows(rows, 0, rows.length, noteDrop); rows = []; outDirty = true; }
        if (fallback === null && 'fallback' in props) { fallback = createFallback(parent, props, () => ran); outDirty = true; }
        return done();
      }
      if (fallback !== null) {
        const prevFallback = fallback;
        fallback = null;
        outDirty = true;
        try { dispose(prevFallback.root); } catch (e) { noteDrop(e); }
      }
      const prevLen = rows.length;
      if (prevLen === 0) {
        outDirty = true;
        const next = new Array<Row<T>>(n), nextOut = new Array<JSX.Element>(n);
        let built = 0;
        try {
          for (let j = 0; j < n; j++) { const r = make(list[j]!, j, keys[j]); next[j] = r; nextOut[j] = r.value; built = j + 1; }
        } catch (e) { disposeRoots(next, 0, built); throw e; }
        rows = next;
        return done(nextOut);
      }
      let start = 0;
      const min = Math.min(prevLen, n);
      while (start < min && sameKey(rows[start]!.key, keys[start])) { update(rows[start]!, list[start]!, start); start++; }
      if (start === n && n === prevLen) return done();
      if (start === prevLen) {
        outDirty = true;
        const nextOut = new Array<JSX.Element>(n);
        for (let j = 0; j < start; j++) nextOut[j] = rows[j]!.value;
        try {
          for (let j = start; j < n; j++) { const r = make(list[j]!, j, keys[j]); rows.push(r); nextOut[j] = r.value; }
        } catch (e) { disposeRoots(rows, prevLen, rows.length); rows.length = prevLen; throw e; }
        return done(nextOut);
      }
      if (start === n) { outDirty = true; dropRows(rows, n, prevLen, noteDrop); rows.length = n; return done(); }
      const next = new Array<Row<T>>(n);
      for (let j = 0; j < start; j++) next[j] = rows[j]!;
      let end = prevLen - 1, newEnd = n - 1;
      while (end >= start && newEnd >= start && sameKey(rows[end]!.key, keys[newEnd])) { end--; newEnd--; }
      if (end < prevLen - 1 && (start <= end || start <= newEnd)) {
        const delta = new Map<unknown, number>();
        for (let j = start; j <= end; j++) delta.set(rows[j]!.key, (delta.get(rows[j]!.key) ?? 0) + 1);
        for (let j = start; j <= newEnd; j++) delta.set(keys[j], (delta.get(keys[j]) ?? 0) - 1);
        for (let j = newEnd + 1; j < n; j++) if ((delta.get(keys[j]) ?? 0) !== 0) { end = prevLen - 1; newEnd = n - 1; break; }
      }
      for (let oi = end + 1, ni = newEnd + 1; ni < n; oi++, ni++) update((next[ni] = rows[oi]!), list[ni]!, ni);
      if (start > end) {
        let built = start;
        try { for (let j = start; j <= newEnd; j++) { next[j] = make(list[j]!, j, keys[j]); built = j + 1; } }
        catch (e) { disposeRoots(next, start, built); throw e; }
      } else if (start > newEnd) {
        dropRows(rows, start, end + 1, noteDrop);
      } else if (start === end && start === newEnd) {
        if (sameKey(rows[start]!.key, keys[start])) update((next[start] = rows[start]!), list[start]!, start);
        else {
          try { dropRow(rows[start]!); } catch (e) { noteDrop(e); }
          try { next[start] = make(list[start]!, start, keys[start]); }
          catch (e) { rows.splice(start, 1); outDirty = true; throw e; }
        }
      } else if (end === newEnd && sameKey(rows[start]!.key, keys[newEnd]) && sameKey(rows[end]!.key, keys[start]) && matchesRange(rows, keys, start + 1, end - 1, start + 1, rows[start]!.key, rows[end]!.key)) {
        update((next[newEnd] = rows[start]!), list[newEnd]!, newEnd);
        update((next[start] = rows[end]!), list[start]!, start);
        for (let i = start + 1; i < end; i++) update((next[i] = rows[i]!), list[i]!, i);
      } else if (end === newEnd && sameKey(rows[end]!.key, keys[start]) && matchesRange(rows, keys, start, end - 1, start + 1, keys[start], keys[start])) {
        update((next[start] = rows[end]!), list[start]!, start);
        for (let i = start; i < end; i++) update((next[i + 1] = rows[i]!), list[i + 1]!, i + 1);
      } else if (end === newEnd && sameKey(rows[start]!.key, keys[newEnd]) && matchesRange(rows, keys, start + 1, end, start, keys[newEnd], keys[newEnd])) {
        for (let i = start; i < end; i++) update((next[i] = rows[i + 1]!), list[i]!, i);
        update((next[newEnd] = rows[start]!), list[newEnd]!, newEnd);
      } else {
        const first = new Map<unknown, number>();
        const chain = new Int32Array(newEnd - start + 1);
        for (let j = newEnd; j >= start; j--) {
          const k = keys[j], at = first.get(k);
          chain[j - start] = at === undefined ? -1 : at;
          first.set(k, j);
        }
        try {
          for (let i = start; i <= end; i++) {
            const row = rows[i]!, j = first.get(row.key);
            if (j !== undefined) {
              next[j] = row;
              const c = chain[j - start]!;
              if (c === -1) first.delete(row.key);
              else first.set(row.key, c);
            } else {
              rows[i] = undefined!;
              try { dropRow(row); } catch (e) { noteDrop(e); }
            }
          }
          for (let j = start; j <= newEnd; j++) {
            const row = next[j];
            if (row !== undefined) update(row, list[j]!, j);
            else next[j] = make(list[j]!, j, keys[j]);
          }
        } catch (e) {
          const kept = new Set(rows);
          for (let j = start; j <= newEnd; j++) { const r = next[j]; if (r !== undefined && !kept.has(r)) disposeSafe(r.root); }
          rows = rows.filter(Boolean);
          outDirty = true;
          throw e;
        }
      }
      rows = next;
      return done(rowValues(next, n));
    });
  }));
}

// ---------------------------------------------------------------------------------------------------------------------
// Index

export interface IndexProps<T> {
  each: readonly T[] | null | undefined | false;
  fallback?: JSX.Element;
  children: (item: () => T, index: number) => JSX.Element;
}

/** Positional list (port of an unkeyed `{#each}`). */
export function Index<T>(props: IndexProps<T>): JSX.Element {
  const parent = getOwner(), fn = props.children;
  const rows: (RowBase & { sig: Signal<T> })[] = [];
  let fallback: FallbackSlot | null = null, out: JSX.Element[] = [], outDirty = false, ran = false;
  return mountList(computed(() => {
    const list = props.each || [];
    const n = list.length;
    const items = n > 0 ? new Array<T>(n) : (EMPTY_KEYS as unknown as T[]);
    for (let i = 0; i < n; i++) items[i] = list[i]!;
    return untrack(() => {
      let dropErr: unknown, hasDropErr = false;
      const noteDrop = (e: unknown) => { if (!hasDropErr) { hasDropErr = true; dropErr = e; } };
      const prevLen = rows.length, common = Math.min(n, prevLen);
      for (let i = 0; i < common; i++) setItemSignal(rows[i]!.sig, items[i]!);
      if (n > prevLen) {
        outDirty = true;
        try {
          for (let i = prevLen; i < n; i++) {
            const sig = signal<T>(items[i]!);
            const row: RowBase & { sig: Signal<T> } = { sig, root: ownedRoot(parent), value: undefined, t: null };
            initRow(ran, fn, () => sig.get(), i, row);
            rows.push(row);
          }
        } catch (e) { disposeRoots(rows, prevLen, rows.length); rows.length = prevLen; throw e; }
      } else if (n < prevLen) {
        outDirty = true;
        dropRows(rows, n, prevLen, noteDrop);
        rows.length = n;
      }
      if (n === 0 && fallback === null && 'fallback' in props) {
        fallback = createFallback(parent, props, () => ran);
        outDirty = true;
      } else if (n > 0 && fallback !== null) {
        outDirty = true;
        const prevFallback = fallback;
        fallback = null;
        try { dispose(prevFallback.root); } catch (e) { noteDrop(e); }
      }
      ran = true;
      if (outDirty) { out = n === 0 ? (fallback !== null ? [fallback.value] : []) : rowValues(rows, n); outDirty = false; }
      if (hasDropErr) deferFlushError(dropErr);
      return out;
    });
  }));
}

// ---------------------------------------------------------------------------------------------------------------------
// Switch / Match, Key, Dynamic, Portal

const MATCH = Symbol('fw.match');
interface MatchProps<T> { when: T | Falsy; children: JSX.Element | ((value: () => NonNullable<Exclude<T, Falsy>>) => JSX.Element) }

/** One case of a `Switch`. */
export function Match<T>(props: MatchProps<T>): JSX.Element { return { [MATCH]: props } as unknown as JSX.Element; }

/** First matching `Match`, else `fallback`. */
export function Switch(props: { fallback?: JSX.Element; children: JSX.Element }): JSX.Element {
  const cases: MatchProps<unknown>[] = [];
  const gather = (v: unknown): void => {
    while (typeof v === 'function') v = (v as () => unknown)();
    if (Array.isArray(v)) for (const x of v) gather(x);
    else if (v && typeof v === 'object' && MATCH in v) cases.push((v as Record<symbol, MatchProps<unknown>>)[MATCH]!);
  };
  untrack(() => gather(props.children));
  const which = computed(() => { for (let i = 0; i < cases.length; i++) if (cases[i]!.when) return i; return -1; });
  return branchMemo(() => which.get(), (i) => (i < 0 ? props.fallback : untrack(() => resolveChild(cases[i]!.children, () => cases[i]!.when))));
}

/** Re-creates its content whenever `when` changes (port of `{#key when}`). */
export function Key<T>(props: { when: T; children: JSX.Element }): JSX.Element {
  const key = computed(() => props.when);
  return branchMemo(() => key.get(), () => untrack(() => resolveChild(props.children)));
}

const SVG_TAGS = new Set(
  'svg g path circle rect line polyline polygon ellipse text tspan defs use symbol clipPath mask pattern linearGradient radialGradient stop marker foreignObject'.split(' '),
);

export type DynamicProps<P> = { component: ((props: P) => JSX.Element) | string | null | undefined | false; $$scope?: string } & Record<string, unknown>;

/** Component or element chosen at runtime (port of `<svelte:element>` / `<svelte:component>`). */
export function Dynamic<P>(props: DynamicProps<P>): JSX.Element {
  const [local, others] = splitProps(props, ['component', '$$scope']);
  const c = computed(() => local.component);
  return memo(() => {
    const comp = c.get();
    if (!comp) return undefined;
    if (typeof comp === 'function') return untrack(() => createComponent(comp, others as P));
    return untrack(() => {
      const el = SVG_TAGS.has(comp) ? document.createElementNS('http://www.w3.org/2000/svg', comp) : document.createElement(comp);
      const [kids, attrs] = splitProps(others as Record<string, unknown>, ['children', 'ref']);
      spread(el, attrs, local.$$scope);
      const r = kids.ref;
      if (r != null) ref(el, r as Ref<Element>);
      insert(el, () => kids.children);
      return el;
    });
  });
}

/** Renders its children into `mount` (default `document.body`) between owned comment anchors. */
export function Portal(props: { mount?: Node; children: JSX.Element }): JSX.Element {
  const target = computed(() => props.mount ?? document.body);
  renderEffect(() => {
    const mount = target.get();
    const start = mount.appendChild(document.createComment(''));
    const end = mount.appendChild(document.createComment('')) as Comment & PortalMarker;
    const owned = new Set<Node>();
    end.$$owned = owned;
    let cleaned = false;
    const cleanup = () => {
      if (cleaned) return;
      cleaned = true;
      const parent = start.parentNode;
      if (parent !== null && end.parentNode === parent && (start.compareDocumentPosition(end) & Node.DOCUMENT_POSITION_FOLLOWING) !== 0) {
        for (let n = start.nextSibling; n !== null && n !== end; ) {
          const next: ChildNode | null = n.nextSibling;
          clearLeaves(n);
          parent.removeChild(n);
          owned.delete(n);
          n = next;
        }
      }
      for (const n of owned) { clearLeaves(n); n.parentNode?.removeChild(n); }
      owned.clear();
      end.$$owned = undefined;
      end.$$dead = true;
      start.remove();
      end.remove();
    };
    onCleanup(cleanup);
    const child = ownedRoot(getOwner());
    const prev = swapOwner(child);
    try {
      untrack(() => insert(mount, () => { if (cleaned) return undefined; const v = props.children; return cleaned ? undefined : v; }, end));
    } catch (e) {
      disposeSafe(child);
      cleanup();
      throw e;
    } finally {
      swapOwner(prev);
    }
  });
  return undefined;
}

export type { Reader };
