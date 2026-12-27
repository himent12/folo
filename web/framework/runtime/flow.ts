// Control flow: `Show`, `For`, `Index`, `Switch`/`Match`, `Key`, `Dynamic`, and `Portal`.
import { computed, deferFlushError, dispose, disposeSafe, getOwner, isReader, memo, onCleanup, ownedRoot, owning, reader, renderEffect, signal, swapOwner, untrack, type Owner, type ReadSignal, type Reader, type Signal } from './core';
import { ref, spread, type Ref } from './attrs';
import { createComponent, splitProps } from './component';
import { clearLeaves, insert, type PortalMarker } from './dom';
import { enterBranch, exitBranch, leaveBranch, type BranchTransitions } from './motion';

type Falsy = false | 0 | '' | null | undefined;
interface RowBase { root: Owner; value: JSX.Element; t: BranchTransitions }
interface FallbackSlot { root: Owner; value: JSX.Element }
const EMPTY: readonly unknown[] = [];
const sameKey = (a: unknown, b: unknown) => a === b || (a !== a && b !== b);
const settle = (v: JSX.Element): JSX.Element => (typeof v === 'function' && !isReader(v) ? memo(v as () => JSX.Element) : v);
function resolveChild<A>(ch: unknown, arg?: A): JSX.Element {
  return typeof ch !== 'function' || isReader(ch) ? (ch as JSX.Element) : arguments.length > 1 ? (ch as (a: A) => JSX.Element)(arg as A) : (ch as () => JSX.Element)();
}
const disposeRoots = (rows: readonly { root: Owner }[], from: number, to: number) => { for (let i = from; i < to; i++) disposeSafe(rows[i]!.root); };
const setItemSignal = <T>(sig: Signal<T>, item: T) => sig.set(typeof item === 'function' ? ((() => item) as unknown as T) : item);
const mountList = (mapped: ReadSignal<JSX.Element[]>): JSX.Element => { owning(mapped); try { mapped.peek(); } catch { /* rethrown on read */ } return reader(() => mapped.get()); };
const dropRow = (row: RowBase) => { if (row.t !== null) leaveBranch(row.t, row.value); dispose(row.root); };
const dropRows = (rows: readonly RowBase[], from: number, to: number, note: (e: unknown) => void) => { for (let i = from; i < to; i++) try { dropRow(rows[i]!); } catch (e) { note(e); } };
function rowValues(rows: readonly RowBase[], n = rows.length): JSX.Element[] {
  const out = new Array<JSX.Element>(n);
  for (let i = 0; i < n; i++) out[i] = rows[i]!.value;
  return out;
}
function buildRange<R extends RowBase>(target: R[], from: number, to: number, make: (i: number) => R, trimOnThrow = false): void {
  let built = from;
  try { for (let i = from; i < to; i++) { target[i] = make(i); built = i + 1; } }
  catch (e) { disposeRoots(target, from, built); if (trimOnThrow) target.length = from; throw e; }
}

function branchMemo<S>(select: () => S, render: (s: S) => JSX.Element): Reader<JSX.Element> {
  let ran = false, prevT: BranchTransitions = null, prevV: JSX.Element = undefined;
  return memo(() => {
    const s = select();
    if (prevT !== null) { const t0 = prevT, v0 = prevV; prevT = null; prevV = undefined; leaveBranch(t0, v0); }
    enterBranch(ran);
    let v: JSX.Element, t: BranchTransitions = null;
    try { v = render(s); } finally { t = exitBranch(); }
    ran = true; prevT = t; prevV = v;
    return settle(v);
  });
}
function initRow<A, B>(ran: boolean, fn: (a: A, b: B) => JSX.Element, a: A, b: B, row: RowBase): void {
  const prevOwner = swapOwner(row.root);
  try { enterBranch(ran); let raw: JSX.Element; try { raw = fn(a, b); } finally { row.t = exitBranch(); } row.value = settle(raw); }
  catch (e) { disposeSafe(row.root); throw e; }
  finally { swapOwner(prevOwner); }
}
function createListState(parent: Owner | null, props: { fallback?: JSX.Element }) {
  let fallback: FallbackSlot | null = null, out: JSX.Element[] = [];
  const state = { ran: false, dirty: false };
  const dropTracker = () => { let err: unknown, has = false; return { note(e: unknown) { if (!has) { has = true; err = e; } }, flush() { if (has) deferFlushError(err); } }; };
  const syncFallback = (empty: boolean, note: (e: unknown) => void) => {
    if (empty && fallback === null && 'fallback' in props) {
      const root = ownedRoot(parent), prevOwner = swapOwner(root);
      try { const value = memo(() => { enterBranch(state.ran, false); try { return props.fallback; } finally { exitBranch(); } }); (value as Reader<JSX.Element>)(); fallback = { root, value }; state.dirty = true; }
      catch (e) { disposeSafe(root); throw e; }
      finally { swapOwner(prevOwner); }
    } else if (!empty && fallback !== null) {
      const pf = fallback; fallback = null; state.dirty = true;
      try { dispose(pf.root); } catch (e) { note(e); }
    }
  };
  const finish = (rows: readonly RowBase[], n: number, drops: ReturnType<typeof dropTracker>, nextOut?: JSX.Element[]) => {
    state.ran = true;
    if (nextOut !== undefined) { out = nextOut; state.dirty = false; }
    else if (state.dirty) { out = n === 0 ? (fallback !== null ? [fallback.value] : []) : rowValues(rows, n); state.dirty = false; }
    drops.flush(); return out;
  };
  return { state, dropTracker, syncFallback, finish };
}

export interface ShowProps<T> { when: T | Falsy; keyed?: boolean; fallback?: JSX.Element; children: JSX.Element | ((value: () => NonNullable<Exclude<T, Falsy>>) => JSX.Element) }
/** `{#if when}children{:else}fallback{/if}`. */
export function Show<T>(props: ShowProps<T>): JSX.Element {
  const keyed = props.keyed, value = computed(() => props.when);
  const cond = keyed ? value : computed(() => value.get(), { equals: (a, b) => !a === !b });
  return branchMemo(() => cond.get(), (c) => (!c ? props.fallback : untrack(() => resolveChild(props.children, keyed ? () => c : () => value.get()))));
}

export interface ForProps<T> { each: readonly T[] | null | undefined | false; key?: (item: T, index: number) => unknown; fallback?: JSX.Element; children: (item: () => T, index: () => number) => JSX.Element }
interface Row<T> extends RowBase { key: unknown; item: T; sig: Signal<T> | null; idx: Signal<number> | null }
function matchesRange<T>(rows: readonly Row<T>[], keys: readonly unknown[], rowFrom: number, rowTo: number, keyFrom: number, ex1: unknown, ex2: unknown): boolean {
  for (let i = rowFrom, j = keyFrom; i <= rowTo; i++, j++) { const k = rows[i]!.key; if (!sameKey(k, keys[j]) || sameKey(k, ex1) || sameKey(k, ex2)) return false; }
  return true;
}

/** Keyed list (port of `{#each list as item, i (key)}`). */
export function For<T>(props: ForProps<T>): JSX.Element {
  const parent = getOwner(), keyFn = props.key, fn = props.children, withIndex = fn.length > 1, ls = createListState(parent, props);
  let rows: Row<T>[] = [];
  const make = (item: T, i: number, key: unknown): Row<T> => {
    const sig = keyFn ? signal(item) : null, idx = withIndex ? signal(i) : null;
    const row: Row<T> = { key, item, sig, idx, root: ownedRoot(parent), value: undefined, t: null };
    initRow(ls.state.ran, fn, sig ? () => sig.get() : () => item, idx ? () => idx.get() : () => i, row);
    return row;
  };
  const update = (row: Row<T>, item: T, i: number) => {
    if (row.item !== item) { row.item = item; if (row.sig !== null) setItemSignal(row.sig, item); }
    row.idx?.set(i);
  };
  return mountList(computed(() => {
    const list = props.each || [], n = list.length;
    let keys: readonly unknown[] = EMPTY;
    if (n > 0) { const arr = new Array<unknown>(n); for (let j = 0; j < n; j++) arr[j] = keyFn ? keyFn(list[j]!, j) : list[j]; keys = arr; }
    return untrack(() => {
      const drops = ls.dropTracker(), done = (nextOut?: JSX.Element[]) => ls.finish(rows, n, drops, nextOut), makeAt = (j: number) => make(list[j]!, j, keys[j]);
      if (n === 0) { if (rows.length > 0) { dropRows(rows, 0, rows.length, drops.note); rows = []; ls.state.dirty = true; } ls.syncFallback(true, drops.note); return done(); }
      ls.syncFallback(false, drops.note);
      const prevLen = rows.length;
      if (prevLen === 0) { ls.state.dirty = true; const next = new Array<Row<T>>(n); buildRange(next, 0, n, makeAt); rows = next; return done(rowValues(next, n)); }
      let start = 0; const min = Math.min(prevLen, n);
      while (start < min && sameKey(rows[start]!.key, keys[start])) { update(rows[start]!, list[start]!, start); start++; }
      if (start === n && n === prevLen) return done();
      if (start === prevLen) { ls.state.dirty = true; buildRange(rows, prevLen, n, makeAt, true); return done(rowValues(rows, n)); }
      if (start === n) { ls.state.dirty = true; dropRows(rows, n, prevLen, drops.note); rows.length = n; return done(); }
      const next = new Array<Row<T>>(n), place = (ni: number, oi: number) => update((next[ni] = rows[oi]!), list[ni]!, ni);
      for (let j = 0; j < start; j++) next[j] = rows[j]!;
      let end = prevLen - 1, newEnd = n - 1;
      while (end >= start && newEnd >= start && sameKey(rows[end]!.key, keys[newEnd])) { end--; newEnd--; }
      if (end < prevLen - 1 && (start <= end || start <= newEnd)) {
        const delta = new Map<unknown, number>();
        for (let j = start; j <= end; j++) delta.set(rows[j]!.key, (delta.get(rows[j]!.key) ?? 0) + 1);
        for (let j = start; j <= newEnd; j++) delta.set(keys[j], (delta.get(keys[j]) ?? 0) - 1);
        for (let j = newEnd + 1; j < n; j++) if ((delta.get(keys[j]) ?? 0) !== 0) { end = prevLen - 1; newEnd = n - 1; break; }
      }
      for (let oi = end + 1, ni = newEnd + 1; ni < n; oi++, ni++) place(ni, oi);
      if (start > end) buildRange(next, start, newEnd + 1, makeAt);
      else if (start > newEnd) dropRows(rows, start, end + 1, drops.note);
      else if (start === end && start === newEnd) {
        if (sameKey(rows[start]!.key, keys[start])) place(start, start);
        else { try { dropRow(rows[start]!); } catch (e) { drops.note(e); } try { next[start] = makeAt(start); } catch (e) { rows.splice(start, 1); ls.state.dirty = true; throw e; } }
      } else if (end === newEnd && sameKey(rows[start]!.key, keys[newEnd]) && sameKey(rows[end]!.key, keys[start]) && matchesRange(rows, keys, start + 1, end - 1, start + 1, rows[start]!.key, rows[end]!.key)) {
        place(newEnd, start); place(start, end); for (let i = start + 1; i < end; i++) place(i, i);
      } else if (end === newEnd && sameKey(rows[end]!.key, keys[start]) && matchesRange(rows, keys, start, end - 1, start + 1, keys[start], keys[start])) {
        place(start, end); for (let i = start; i < end; i++) place(i + 1, i);
      } else if (end === newEnd && sameKey(rows[start]!.key, keys[newEnd]) && matchesRange(rows, keys, start + 1, end, start, keys[newEnd], keys[newEnd])) {
        for (let i = start; i < end; i++) place(i, i + 1); place(newEnd, start);
      } else {
        const first = new Map<unknown, number>(), chain = new Int32Array(newEnd - start + 1);
        for (let j = newEnd; j >= start; j--) { const k = keys[j], at = first.get(k); chain[j - start] = at === undefined ? -1 : at; first.set(k, j); }
        try {
          for (let i = start; i <= end; i++) {
            const row = rows[i]!, j = first.get(row.key);
            if (j !== undefined) { next[j] = row; const c = chain[j - start]!; if (c === -1) first.delete(row.key); else first.set(row.key, c); }
            else { rows[i] = undefined!; try { dropRow(row); } catch (e) { drops.note(e); } }
          }
          for (let j = start; j <= newEnd; j++) { const row = next[j]; if (row !== undefined) update(row, list[j]!, j); else next[j] = makeAt(j); }
        } catch (e) {
          const kept = new Set(rows);
          for (let j = start; j <= newEnd; j++) { const r = next[j]; if (r !== undefined && !kept.has(r)) disposeSafe(r.root); }
          rows = rows.filter(Boolean); ls.state.dirty = true; throw e;
        }
      }
      rows = next; return done(rowValues(next, n));
    });
  }));
}

export interface IndexProps<T> { each: readonly T[] | null | undefined | false; fallback?: JSX.Element; children: (item: () => T, index: number) => JSX.Element }
/** Positional list (port of an unkeyed `{#each}`). */
export function Index<T>(props: IndexProps<T>): JSX.Element {
  const parent = getOwner(), fn = props.children, rows: (RowBase & { sig: Signal<T> })[] = [], ls = createListState(parent, props);
  return mountList(computed(() => {
    const list = props.each || [], n = list.length, items = n > 0 ? list.slice() : (EMPTY as unknown as T[]);
    return untrack(() => {
      const drops = ls.dropTracker(), prevLen = rows.length;
      for (let i = 0, common = Math.min(n, prevLen); i < common; i++) setItemSignal(rows[i]!.sig, items[i]!);
      if (n > prevLen) {
        ls.state.dirty = true;
        buildRange(rows, prevLen, n, (i) => { const sig = signal<T>(items[i]!), row: RowBase & { sig: Signal<T> } = { sig, root: ownedRoot(parent), value: undefined, t: null }; initRow(ls.state.ran, fn, () => sig.get(), i, row); return row; }, true);
      } else if (n < prevLen) { ls.state.dirty = true; dropRows(rows, n, prevLen, drops.note); rows.length = n; }
      ls.syncFallback(n === 0, drops.note);
      return ls.finish(rows, n, drops);
    });
  }));
}

const MATCH = Symbol('fw.match');
interface MatchProps<T> { when: T | Falsy; children: JSX.Element | ((value: () => NonNullable<Exclude<T, Falsy>>) => JSX.Element) }
export function Match<T>(props: MatchProps<T>): JSX.Element { return { [MATCH]: props } as unknown as JSX.Element; }
export function Switch(props: { fallback?: JSX.Element; children: JSX.Element }): JSX.Element {
  const cases: MatchProps<unknown>[] = [];
  const gather = (v: unknown): void => {
    while (typeof v === 'function') v = (v as () => unknown)();
    if (Array.isArray(v)) for (const x of v) gather(x);
    else if (v && typeof v === 'object' && MATCH in v) cases.push((v as Record<symbol, MatchProps<unknown>>)[MATCH]!);
  };
  untrack(() => gather(props.children));
  const which = computed(() => cases.findIndex((c) => c.when));
  return branchMemo(() => which.get(), (i) => (i < 0 ? props.fallback : untrack(() => resolveChild(cases[i]!.children, () => cases[i]!.when))));
}
export function Key<T>(props: { when: T; children: JSX.Element }): JSX.Element {
  const key = computed(() => props.when);
  return branchMemo(() => key.get(), () => untrack(() => resolveChild(props.children)));
}

const SVG_TAGS = new Set('svg g path circle rect line polyline polygon ellipse text tspan defs use symbol clipPath mask pattern linearGradient radialGradient stop marker foreignObject'.split(' '));
type DynamicProps<P> = { component: ((props: P) => JSX.Element) | string | null | undefined | false; $$scope?: string } & Record<string, unknown>;
export function Dynamic<P>(props: DynamicProps<P>): JSX.Element {
  const [local, others] = splitProps(props, ['component', '$$scope']), c = computed(() => local.component);
  return memo(() => {
    const comp = c.get();
    if (!comp) return undefined;
    if (typeof comp === 'function') return untrack(() => createComponent(comp, others as P));
    return untrack(() => {
      const el = SVG_TAGS.has(comp) ? document.createElementNS('http://www.w3.org/2000/svg', comp) : document.createElement(comp);
      const [kids, attrs] = splitProps(others as Record<string, unknown>, ['children', 'ref']);
      spread(el, attrs, local.$$scope);
      const elRef = kids.ref;
      if (elRef != null) ref(el, elRef as Ref<Element>);
      insert(el, () => kids.children);
      return el;
    });
  });
}

export function Portal(props: { mount?: Node; children: JSX.Element }): JSX.Element {
  const target = computed(() => props.mount ?? document.body);
  renderEffect(() => {
    const mount = target.get(), start = mount.appendChild(document.createComment('')), end = mount.appendChild(document.createComment('')) as Comment & PortalMarker;
    const owned = new Set<Node>(); end.$$owned = owned;
    let cleaned = false;
    const cleanup = () => {
      if (cleaned) return;
      cleaned = true;
      const parent = start.parentNode;
      if (parent !== null && end.parentNode === parent && (start.compareDocumentPosition(end) & Node.DOCUMENT_POSITION_FOLLOWING) !== 0)
        for (let n = start.nextSibling; n !== null && n !== end; ) { const next: ChildNode | null = n.nextSibling; clearLeaves(n); parent.removeChild(n); owned.delete(n); n = next; }
      for (const n of owned) { clearLeaves(n); n.parentNode?.removeChild(n); }
      owned.clear(); end.$$owned = undefined; end.$$dead = true; start.remove(); end.remove();
    };
    onCleanup(cleanup);
    const child = ownedRoot(getOwner()), prev = swapOwner(child);
    try { untrack(() => insert(mount, () => { if (cleaned) return undefined; const v = props.children; return cleaned ? undefined : v; }, end)); }
    catch (e) { disposeSafe(child); cleanup(); throw e; }
    finally { swapOwner(prev); }
  });
  return undefined;
}
export type { Reader };
