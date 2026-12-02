// DOM layer: cloned templates, outros, `insert` with keyed array reconciler, `render` mounting, and text runs.

import {
  createRoot, dropSourcesThrough, getOwner, isReader, memo, reader, renderEffect, runWithOwner,
  signal, sourceMark, trackPartReads, untrack, type Owner, type Reader, type Signal,
} from './core';
import { delegateRoot } from './events';

const UNSET = {};

// ---------------------------------------------------------------------------------------------------------------------
// Templates & Outros

/** Internal: a lazily-parsed cloner for a hoisted static HTML/SVG template. */
export function template(html: string, svg?: 1): () => Node {
  let node: Node | undefined;
  return () => {
    if (node === undefined) {
      const t = document.createElement('template');
      t.innerHTML = svg ? `<svg>${html}</svg>` : html;
      const first = t.content.firstChild!;
      node = svg ? first.firstChild! : first;
    }
    return node.cloneNode(true);
  };
}

type LeaveFn = (done: () => void) => (() => void) | void;
type Leaving = Node & { $$leave?: LeaveFn; $$cancelLeave?: () => void };
/** Internal: portal end marker carrying the set of nodes the portal owns. */
export type PortalMarker = Node & { $$owned?: Set<Node>; $$dead?: boolean };

let leaving = 0;
const activeLeaves = new Set<Leaving>();

const ownedOf = (marker: Node | null | undefined): Set<Node> | undefined =>
  marker != null ? (marker as PortalMarker).$$owned : undefined;

/** Internal: registers or cancels an outro callback on `node`. */
export function setLeave(node: Node, fn: LeaveFn | undefined): void {
  const n = node as Leaving;
  if (!fn) {
    if (n.$$leave !== undefined) { n.$$leave = undefined; activeLeaves.delete(n); leaving--; }
    n.$$cancelLeave?.();
    return;
  }
  n.$$cancelLeave?.();
  if (n.$$leave === undefined) { leaving++; activeLeaves.add(n); }
  n.$$leave = fn;
}

/** Internal: cancels every pending or started outro on `root` and its descendants. */
export function clearLeaves(root: Node): void {
  if (leaving === 0) return;
  for (const n of activeLeaves) if (n === root || root.contains(n)) setLeave(n, undefined);
}

function removeNode(node: Node, owned?: Set<Node>): void {
  const n = node as Leaving;
  const leave = n.$$leave;
  if (leave === undefined) {
    n.$$cancelLeave?.();
    owned?.delete(n);
    n.parentNode?.removeChild(n);
    return;
  }
  n.$$leave = undefined;
  let done = false, cancelled = false;
  let stop: (() => void) | void;
  const release = () => { n.$$cancelLeave = undefined; activeLeaves.delete(n); leaving--; };
  const cancel = () => {
    if (done || cancelled) return;
    cancelled = true;
    release();
    const s = stop;
    stop = undefined;
    if (typeof s === 'function') s();
  };
  const finish = () => {
    if (done || cancelled) return;
    done = true;
    release();
    owned?.delete(n);
    n.parentNode?.removeChild(n);
  };
  n.$$cancelLeave = cancel;
  try {
    stop = leave(finish);
    if (cancelled && typeof stop === 'function') { const s = stop; stop = undefined; s(); }
  } catch (e) {
    finish();
    throw e;
  }
}

// ---------------------------------------------------------------------------------------------------------------------
// insert & keyed array reconciler

type Current = unknown;

/** Internal: renders `value` into `parent` before `marker` (`null`: end, `undefined`: sole content). */
export function insert(parent: Node, value: unknown, marker?: Node | null, initial?: Current): void {
  if (marker !== undefined && initial === undefined) initial = [];
  if (typeof value !== 'function' || isReader(value)) {
    if (typeof value === 'function') renderEffect<Current>((c) => insertExpression(parent, value, c, marker), initial);
    else insertExpression(parent, value, initial, marker);
    return;
  }
  renderEffect<Current>((c) => insertExpression(parent, (value as () => unknown)(), c, marker, false, true), initial);
}

/** Internal: applies `value` over `current` and returns the new tracked state. */
export function insertExpression(parent: Node, value: unknown, current: Current, marker?: Node | null, unwrap?: boolean, expression?: boolean): Current {
  if (marker != null && (marker as PortalMarker).$$dead) return [];
  while (typeof current === 'function') current = current();
  if (value === current) return current;
  const t = typeof value;
  const multi = marker !== undefined;
  if (multi && Array.isArray(current) && current.length > 0) parent = (current[0] as Node).parentNode ?? parent;

  if (t === 'string' || t === 'number' || t === 'bigint') {
    const text = String(value);
    if (multi) {
      let node = Array.isArray(current) ? (current[0] as Node | undefined) : undefined;
      if (node !== undefined && node.nodeType === 3 && (current as Node[]).length >= 1) {
        if ((node as Text).data !== text) (node as Text).data = text;
      } else node = document.createTextNode(text);
      return cleanChildren(parent, current as Node[], marker, node);
    }
    if (typeof current === 'string' && current !== '' && parent.firstChild !== null && parent.firstChild.nodeType === 3) {
      (parent.firstChild as Text).data = text;
    } else if (leaving > 0 && Array.isArray(current) && current.length === 1 && (current[0] as Node).nodeType === 3) {
      if ((current[0] as Text).data !== text) (current[0] as Text).data = text;
      return current;
    } else if (leaving === 0 || (!Array.isArray(current) && !(current instanceof Node))) parent.textContent = text;
    else return cleanChildren(parent, current, undefined, document.createTextNode(text));
    return text;
  }

  if (value == null || t === 'boolean') return cleanChildren(parent, current, marker);

  if (t === 'function') {
    if (isReader(value) && !expression) return insertExpression(parent, value(), current, marker, unwrap);
    const read = isReader(value) ? value : memo(value as () => unknown);
    if (marker != null && (marker as PortalMarker).$$dead) return [];
    let cur: Current = current;
    renderEffect<Current>((c) => (cur = insertExpression(parent, read(), c, marker)), current);
    return () => cur;
  }

  if (Array.isArray(value)) {
    const currentArray = Array.isArray(current) ? (current as Node[]) : null;
    const len = value.length;
    const array = new Array<Node>(len);
    let nonNodeAt = -1;
    let nonNodeItem: unknown;
    for (let i = 0; i < len; i++) {
      const item = value[i];
      if (item !== null && typeof item === 'object' && (item as Node).nodeType !== undefined) array[i] = item as Node;
      else { nonNodeAt = i; nonNodeItem = item; break; }
    }
    if (nonNodeAt !== -1) {
      array.length = nonNodeAt;
      const dynamic = normalize(array, value, currentArray, unwrap, nonNodeAt, nonNodeItem);
      if (marker != null && (marker as PortalMarker).$$dead) return [];
      if (dynamic) {
        let cur: Current = current;
        renderEffect<Current>((c) => (cur = insertExpression(parent, array, c, marker, true)), current);
        return () => cur;
      }
    }
    if (array.length === 0) {
      const r = cleanChildren(parent, current, marker);
      if (multi) return r;
    } else if (currentArray !== null) {
      if (currentArray.length === 0) appendNodes(parent, array, marker);
      else reconcileArrays(parent, currentArray, array, marker);
    } else {
      if (current != null && current !== '') cleanChildren(parent, current, undefined);
      appendNodes(parent, array, marker);
    }
    return array;
  }

  const node = value as Node;
  if (multi) return cleanChildren(parent, current, marker, node);
  if (Array.isArray(current)) cleanChildren(parent, current, null, node);
  else if (current instanceof Node && (current as Leaving).$$leave !== undefined) {
    if (current.parentNode === parent) parent.insertBefore(node, current);
    else parent.appendChild(node);
    removeNode(current);
  } else if (current == null || current === '' || parent.firstChild === null) parent.appendChild(node);
  else parent.replaceChild(node, current instanceof Node && current.parentNode === parent ? current : parent.firstChild);
  return node;
}

function normalize(out: Node[], value: unknown[], current: Node[] | null, unwrap?: boolean, start = 0, first: unknown = UNSET): boolean {
  let dynamic = false;
  for (let i = start, len = value.length; i < len; i++) {
    let item = i === start && first !== UNSET ? first : value[i];
    const prev = current?.[out.length];
    if (item == null || item === true || item === false) continue;
    const t = typeof item;
    if (t === 'object' && (item as Node).nodeType !== undefined) out.push(item as Node);
    else if (Array.isArray(item)) dynamic = normalize(out, item, current, unwrap) || dynamic;
    else if (t === 'function') {
      if (!isReader(item)) item = memo(item as () => unknown);
      if (unwrap) {
        while (typeof item === 'function') item = isReader(item) ? item() : memo(item as () => unknown)();
        dynamic = normalize(out, Array.isArray(item) ? item : [item], current, unwrap) || dynamic;
      } else {
        out.push(item as unknown as Node);
        dynamic = true;
      }
    } else {
      const text = String(item);
      out.push(prev !== undefined && prev.nodeType === 3 && (prev as Text).data === text ? prev : document.createTextNode(text));
    }
  }
  return dynamic;
}

function appendNodes(parent: Node, array: Node[], marker: Node | null | undefined): void {
  const m = marker != null && marker.parentNode === parent ? marker : null;
  const owned = ownedOf(marker);
  for (let i = 0, len = array.length; i < len; i++) {
    const n = array[i]!;
    parent.insertBefore(n, m);
    owned?.add(n);
  }
}

function cleanChildren(parent: Node, current: Current, marker: Node | null | undefined, replacement?: Node): Current {
  if (marker === undefined) {
    if (leaving === 0) parent.textContent = '';
    else if (Array.isArray(current)) for (const n of current as Node[]) removeNode(n);
    else if (current instanceof Node) removeNode(current);
    else parent.textContent = '';
    if (replacement !== undefined) parent.appendChild(replacement);
    return replacement === undefined ? [] : [replacement];
  }
  const owned = ownedOf(marker);
  const ref = marker != null && marker.parentNode === parent ? marker : null;
  const node = replacement ?? document.createTextNode('');
  const cur = Array.isArray(current) ? (current as Node[]) : current instanceof Node ? [current] : [];
  if (cur.length > 0) {
    let inserted = false;
    for (let i = cur.length - 1; i >= 0; i--) {
      const el = cur[i]!;
      if (node === el) { inserted = true; continue; }
      const isParent = el.parentNode === parent;
      if (!inserted && i === 0) {
        if (isParent) {
          if ((el as Leaving).$$leave !== undefined) { parent.insertBefore(node, el); removeNode(el, owned); }
          else { parent.replaceChild(node, el); owned?.delete(el); }
        } else parent.insertBefore(node, ref);
        owned?.add(node);
      } else if (isParent) removeNode(el, owned);
      else owned?.delete(el);
    }
  } else {
    parent.insertBefore(node, ref);
    owned?.add(node);
  }
  return [node];
}

function matchesNodes(a: Node[], aOff: number, b: Node[], bOff: number, count: number): boolean {
  for (let k = 0; k < count; k++) if (a[aOff + k] !== b[bOff + k]) return false;
  return true;
}

type Focusable = Element & { focus?: (options?: FocusOptions) => void };

function findFocused(parent: Node): Focusable | null {
  if (typeof document === 'undefined') return null;
  const active = document.activeElement;
  return active != null && active !== document.body && active !== parent && parent.contains(active) ? (active as Focusable) : null;
}

function move(parent: Node, node: Node, ref: Node | null, active: Focusable | null): Focusable | null {
  const hadFocus = active !== null && node.contains(active);
  parent.insertBefore(node, ref);
  if (!hadFocus) return active;
  if (document.activeElement !== active) active.focus?.({ preventScroll: true });
  return document.activeElement === active ? null : findFocused(parent);
}

function reconcileArrays(parent: Node, a: Node[], b: Node[], marker: Node | null | undefined): void {
  let aStart = 0, bStart = 0, aEnd = a.length, bEnd = b.length;
  let active: Focusable | null | undefined;
  const tail = a[aEnd - 1]!;
  const after = tail.parentNode === parent ? tail.nextSibling : marker?.parentNode === parent ? marker : null;
  const anchor = (idx: number): Node | null => {
    for (let j = idx; j < b.length; j++) if (b[j]!.parentNode === parent) return b[j]!;
    return after;
  };
  for (;;) {
    while (aStart < aEnd && bStart < bEnd && a[aStart] === b[bStart]) { aStart++; bStart++; }
    while (aEnd > aStart && bEnd > bStart && a[aEnd - 1] === b[bEnd - 1]) { aEnd--; bEnd--; }
    if (
      aEnd - aStart > 1 && bEnd - bStart > 1 &&
      a[aStart] === b[bEnd - 1] && a[aEnd - 1] === b[bStart] &&
      a[aStart]!.parentNode === parent && a[aEnd - 1]!.parentNode === parent
    ) {
      if (active === undefined) active = findFocused(parent);
      if (aEnd - aStart === 2 && bEnd - bStart === 2) { move(parent, b[bStart]!, a[aStart]!, active); return; }
      const next = a[aEnd - 1]!.nextSibling;
      active = move(parent, b[bStart]!, a[aStart]!.nextSibling, active);
      active = move(parent, b[bEnd - 1]!, next, active);
      aStart++; bStart++; aEnd--; bEnd--;
      continue;
    }
    break;
  }
  const owned = ownedOf(marker);
  if (aStart === aEnd) {
    const ref = anchor(bEnd);
    while (bStart < bEnd) { const n = b[bStart++]!; parent.insertBefore(n, ref); owned?.add(n); }
    return;
  }
  if (bStart === bEnd) {
    while (aStart < aEnd) removeNode(a[aStart++]!, owned);
    return;
  }
  const aLen = aEnd - aStart, n = bEnd - bStart;
  if (aLen === 1 && n === 1) {
    const oldNode = a[aStart]!;
    if (oldNode.parentNode === parent && (oldNode as Leaving).$$leave === undefined) {
      const nextNode = b[bStart]!;
      parent.replaceChild(nextNode, oldNode);
      owned?.delete(oldNode);
      owned?.add(nextNode);
      return;
    }
  }
  if (aLen === n && n >= 3) {
    if (a[aEnd - 1] === b[bStart] && a[aStart]!.parentNode === parent && matchesNodes(a, aStart, b, bStart + 1, n - 1)) {
      if (active === undefined) active = findFocused(parent);
      move(parent, b[bStart]!, a[aStart]!, active);
      return;
    }
    if (a[aStart] === b[bEnd - 1]) {
      const ref = bEnd < b.length ? b[bEnd]! : after;
      if ((ref === null || ref.parentNode === parent) && matchesNodes(a, aStart + 1, b, bStart, n - 1)) {
        if (active === undefined) active = findFocused(parent);
        move(parent, b[bEnd - 1]!, ref, active);
        return;
      }
    }
  }
  const ownsParent = marker === undefined && aStart === 0 && aEnd === a.length && leaving === 0;
  if (ownsParent) {
    let disjoint = true;
    for (let i = bStart; i < bEnd; i++) if (b[i]!.parentNode !== null) { disjoint = false; break; }
    if (disjoint) for (let i = aStart; i < aEnd; i++) if (a[i]!.parentNode !== parent) { disjoint = false; break; }
    if (disjoint) { parent.textContent = ''; appendNodes(parent, b, null); return; }
  }
  const index = new Map<Node, number>();
  for (let i = bStart; i < bEnd; i++) index.set(b[i]!, i);
  const sources = new Int32Array(n).fill(-1);
  let reused = 0, moved = false, last = 0;
  for (let i = aStart; i < aEnd; i++) {
    const j = index.get(a[i]!);
    if (j === undefined) continue;
    if (a[i]!.parentNode !== parent) { moved = true; continue; }
    sources[j - bStart] = i;
    reused++;
    if (j < last) moved = true;
    else last = j;
  }
  if (reused === 0 && ownsParent) { parent.textContent = ''; appendNodes(parent, b, null); return; }
  if (reused < aLen) {
    for (let i = aStart; i < aEnd; i++) if (!index.has(a[i]!)) removeNode(a[i]!, owned);
    active = undefined;
  }
  if (moved) {
    const seq = lis(sources);
    let k = seq.length - 1;
    for (let i = n - 1; i >= 0; i--) {
      const node = b[bStart + i]!;
      const ref = anchor(bStart + i + 1);
      if (sources[i] === -1) { parent.insertBefore(node, ref); owned?.add(node); active = undefined; }
      else if (k < 0 || seq[k] !== i) {
        if (active === undefined) active = findFocused(parent);
        active = move(parent, node, ref, active);
      } else k--;
    }
  } else if (reused !== n) {
    for (let i = n - 1; i >= 0; i--) {
      if (sources[i] !== -1) continue;
      const node = b[bStart + i]!;
      parent.insertBefore(node, anchor(bStart + i + 1));
      owned?.add(node);
    }
  }
}

function lis(arr: Int32Array): number[] {
  const n = arr.length;
  const prev = new Int32Array(n);
  const tails: number[] = [];
  for (let i = 0; i < n; i++) {
    const v = arr[i]!;
    if (v === -1) continue;
    let lo = 0, hi = tails.length;
    while (lo < hi) {
      const mid = (lo + hi) >> 1;
      if (arr[tails[mid]!]! < v) lo = mid + 1;
      else hi = mid;
    }
    prev[i] = lo > 0 ? tails[lo - 1]! : -1;
    tails[lo] = i;
  }
  const out: number[] = new Array(tails.length);
  let k = tails.length > 0 ? tails[tails.length - 1]! : -1;
  for (let i = tails.length - 1; i >= 0; i--) { out[i] = k; k = prev[k]!; }
  return out;
}

// ---------------------------------------------------------------------------------------------------------------------
// Mounting (`render`)

/** Renders `code()` at the end of `container` with delegated events (port of Svelte's `mount`) and returns an unmount function. */
export function render(code: () => JSX.Element, container: Element | DocumentFragment): () => void {
  const undo = delegateRoot(container);
  const start = container.appendChild(document.createTextNode(''));
  const end = container.appendChild(document.createTextNode(''));
  const removeNodes = () => {
    for (let n: Node | null = start; n !== null; ) {
      const next: Node | null = n === end ? null : n.nextSibling;
      clearLeaves(n);
      n.parentNode?.removeChild(n);
      n = next;
    }
  };
  let dispose!: () => void;
  try {
    createRoot((d) => { dispose = d; insert(container, untrack(code), end); });
  } catch (e) {
    try { dispose?.(); } catch { /* keep the original render error */ } finally { undo(); removeNodes(); }
    throw e;
  }
  let unmounted = false;
  return () => {
    if (unmounted) return;
    unmounted = true;
    try { dispose(); } finally { undo(); removeNodes(); }
  };
}

// ---------------------------------------------------------------------------------------------------------------------
// Text runs (`run` / `runNode`)

type Part = string | (() => unknown);
interface Nodes { list: JSX.Element[]; sig: Signal<JSX.Element> | null }

const isText = (v: unknown) => v == null || typeof v === 'string' || typeof v === 'number' || typeof v === 'bigint' || typeof v === 'boolean';
const unwrap = (v: unknown) => { while (isReader(v)) v = v(); return v; };
const settle = (v: unknown): unknown =>
  typeof v === 'function' ? memo(() => settle((v as () => unknown)())) : Array.isArray(v) ? v.map(settle) : v;

function staticText(parts: Part[]): string | null {
  let s = '';
  for (const p of parts) { if (typeof p !== 'string') return null; s += p; }
  return s;
}

function bind(node: Text, parts: Part[], owner: Owner | null, nodes: Nodes | null): void {
  const fixed = staticText(parts);
  if (fixed !== null) { node.data = fixed; return; }
  let at = -1;
  let content: Signal<unknown> | undefined;
  renderEffect(() => {
    if (at >= 0) { const v = (parts[at] as () => unknown)(); content!.set(() => v); return; }
    let s = '';
    for (let i = 0; i < parts.length; i++) {
      const p = parts[i]!;
      if (typeof p === 'string') { s += p; continue; }
      const mark = sourceMark();
      let raw: unknown;
      let kept: unknown[] | undefined;
      if (mark !== undefined) [raw, kept] = trackPartReads(p);
      else raw = p();
      let v = raw;
      if (isReader(raw)) {
        v = untrack(() => unwrap(raw));
        if (isText(v)) unwrap(raw);
      }
      if (isText(v)) { if (v != null && typeof v !== 'boolean') s += v as string; continue; }
      dropSourcesThrough(mark, kept);
      at = i;
      content = signal<unknown>(raw);
      const before = parts.slice(0, i), after = parts.slice(i + 1);
      runWithOwner(owner, () => {
        bind(node, before, owner, nodes);
        const rendered = memo(() => settle(content!.get()));
        if (nodes !== null) {
          const rest = after.length > 0 ? document.createTextNode('') : null;
          nodes.list.splice(nodes.list.indexOf(node) + 1, 0, ...(rest !== null ? [rendered as JSX.Element, rest] : [rendered as JSX.Element]));
          if (rest !== null) bind(rest, after, owner, nodes);
          nodes.sig?.set(nodes.list.slice());
        } else {
          const rest = document.createTextNode('');
          const parent = node.parentNode!;
          parent.insertBefore(rest, node.nextSibling);
          insert(parent, rendered, rest);
          if (after.length > 0) bind(rest, after, owner, null);
        }
      });
      return;
    }
    if (node.data !== s) node.data = s;
  });
}

/** Internal: binds a template text node to a text run's parts. */
export function run(node: Text, parts: Part[]): void { bind(node, parts, getOwner(), null); }

/** Internal: a text run inside a fragment (returns a text node or a `$$run` reader for dynamic splits). */
export function runNode(parts: Part[]): JSX.Element {
  const node = document.createTextNode('');
  if (staticText(parts) !== null) { bind(node, parts, null, null); return node; }
  const nodes: Nodes = { list: [node], sig: null };
  bind(node, parts, getOwner(), nodes);
  const sig = (nodes.sig = signal<JSX.Element>(nodes.list.length === 1 ? node : (nodes.list.slice() as JSX.Element)));
  const read = reader(() => sig.get()) as Reader<JSX.Element> & { $$run?: 1 };
  read.$$run = 1;
  return read as unknown as JSX.Element;
}
