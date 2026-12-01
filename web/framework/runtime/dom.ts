// The DOM layer: cloned templates, `insert` (text, nodes, arrays, reactive functions) with a keyed array reconciler,
// and attribute, property, class and style setters with Svelte 5's semantics.

/* eslint-disable @typescript-eslint/no-explicit-any */

import { isReader, memo, renderEffect } from './core';

// ---------------------------------------------------------------------------------------------------------------------
// Templates

/**
 * Internal: a cloner for a static HTML template (the compiler hoists one per JSX root). Parsed on first use.
 * `svg`: the HTML is an SVG fragment, wrapped in `<svg>` to parse in the SVG namespace.
 */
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

// ---------------------------------------------------------------------------------------------------------------------
// Outros: a node can ask to leave later (an outro transition); `insert` then lets it finish before removing it.

type LeaveFn = (done: () => void) => (() => void) | void;
type Leaving = Node & { $$leave?: LeaveFn; $$cancelLeave?: () => void };
/** Internal: portal end marker carrying the set of nodes the portal owns (so teardown stays exact even if a marker is detached). */
export type PortalMarker = Node & { $$owned?: Set<Node>; $$dead?: boolean };
/** Nodes with a pending or in-flight outro: while any exist, clearing never takes the `textContent = ''` shortcut. */
let leaving = 0;
const activeLeaves = new Set<Leaving>();

function ownedOf(marker: Node | null | undefined): Set<Node> | undefined {
  return marker != null ? (marker as PortalMarker).$$owned : undefined;
}

function trackOwned(owned: Set<Node> | undefined, node: Node): void {
  if (owned !== undefined) owned.add(node);
}

/** Internal: `node` will run `fn(done)` instead of being removed at once. Passing `undefined` cancels any pending or active outro. */
export function setLeave(node: Node, fn: LeaveFn | undefined): void {
  const n = node as Leaving;
  if (!fn) {
    if (n.$$leave !== undefined) {
      n.$$leave = undefined;
      activeLeaves.delete(n);
      leaving--;
    }
    n.$$cancelLeave?.();
    return;
  }
  n.$$cancelLeave?.();
  if (n.$$leave === undefined) {
    leaving++;
    activeLeaves.add(n);
  }
  n.$$leave = fn;
}

/** Internal: cancels every pending or started outro on `root` and its descendants (called on root/portal teardown). */
export function clearLeaves(root: Node): void {
  if (leaving === 0) return;
  for (const n of activeLeaves) {
    if (n === root || root.contains(n)) setLeave(n, undefined);
  }
}

function removeNode(node: Node, owned?: Set<Node>): void {
  const n = node as Leaving;
  const leave = n.$$leave;
  if (leave !== undefined) {
    n.$$leave = undefined;
    let done = false;
    let cancelled = false;
    let stop: (() => void) | void;
    const release = () => {
      n.$$cancelLeave = undefined;
      activeLeaves.delete(n);
      leaving--;
    };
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
      if (cancelled && typeof stop === 'function') {
        const s = stop;
        stop = undefined;
        s();
      }
    } catch (e) {
      finish();
      throw e;
    }
  } else {
    n.$$cancelLeave?.();
    owned?.delete(n);
    n.parentNode?.removeChild(n);
  }
}

// ---------------------------------------------------------------------------------------------------------------------
// insert

/** What `insert` keeps between runs: a string (sole text content), a node, or the array of nodes in the DOM. */
type Current = unknown;

/**
 * Internal: renders `value` into `parent` before `marker` (`null`: at the end; `undefined`: as the parent's only
 * content). A function is reactive: re-evaluated in a render effect whenever what it reads changes. A function it
 * returns is a reader (read in the same effect) or a snippet (called in an effect of its own, so what the snippet
 * creates is not re-created when the outer function re-reads).
 */
export function insert(parent: Node, value: unknown, marker?: Node | null, initial?: Current): void {
  if (marker !== undefined && initial === undefined) initial = [];
  if (typeof value !== 'function' || isReader(value)) {
    if (typeof value === 'function') renderEffect<Current>((current) => insertExpression(parent, value, current, marker), initial);
    else insertExpression(parent, value, initial, marker);
    return;
  }
  // An expression (`{props.children}`, `{row()}`): re-evaluated when what it reads changes. A reader or snippet it
  // returns is read in an effect of its own, so a change inside a branch never re-runs the expression (which would
  // create the branch again).
  renderEffect<Current>((current) => insertExpression(parent, (value as () => unknown)(), current, marker, false, true), initial);
}

/**
 * Internal: applies `value` over `current` (what was rendered before) and returns what is rendered now. `expression`:
 * `value` is what an expression returned, so a reader it returned is read in an effect of its own.
 */
export function insertExpression(parent: Node, value: unknown, current: Current, marker?: Node | null, unwrap?: boolean, expression?: boolean): Current {
  if (marker != null && (marker as PortalMarker).$$dead) return [];
  while (typeof current === 'function') current = current();
  if (value === current) return current;
  const t = typeof value;
  const multi = marker !== undefined;
  // A fragment moved elsewhere (a portal, a reordered row) renders where its nodes are now.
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
    else {
      return cleanChildren(parent, current, undefined, document.createTextNode(text));
    }
    return text;
  }

  if (value == null || t === 'boolean') {
    return cleanChildren(parent, current, marker);
  }

  if (t === 'function') {
    // A reader read by `insert` itself is read here, in the effect that is running. A snippet is called once (a memo
    // owns what it creates) and read, like a reader an expression returned, in an effect of its own.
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
    // Single-pass copy for flat `Node[]` (the common `For`/`Index` case); reads each index at most once and hands off
    // to `normalize` at the first non-node element if any is found.
    const array = new Array<Node>(len);
    let nonNodeAt = -1;
    let nonNodeItem: unknown;
    for (let i = 0; i < len; i++) {
      const item = value[i];
      if (item !== null && typeof item === 'object' && (item as Node).nodeType !== undefined) array[i] = item as Node;
      else {
        nonNodeAt = i;
        nonNodeItem = item;
        break;
      }
    }
    if (nonNodeAt !== -1) {
      array.length = nonNodeAt;
      const dynamic = normalize(array, value, currentArray, unwrap, nonNodeAt, nonNodeItem);
      if (marker != null && (marker as PortalMarker).$$dead) return [];
      if (dynamic) {
        // Reactive parts: resolve them in an effect of their own, so the code that built the array does not re-run.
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

  // A node.
  const node = value as Node;
  if (multi) return cleanChildren(parent, current, marker, node);
  if (Array.isArray(current)) {
    cleanChildren(parent, current, null, node);
  } else if (current instanceof Node && (current as Leaving).$$leave !== undefined) {
    if (current.parentNode === parent) parent.insertBefore(node, current);
    else parent.appendChild(node);
    removeNode(current);
  } else if (current == null || current === '' || parent.firstChild === null) {
    parent.appendChild(node);
  } else {
    const target = current instanceof Node && current.parentNode === parent ? current : parent.firstChild;
    parent.replaceChild(node, target);
  }
  return node;
}

/**
 * Flattens `value` into nodes; returns true when it holds functions (reactive parts) that were not resolved. Before
 * resolving (`unwrap` false), a snippet in the array is wrapped in a memo once, so the array's effect only reads.
 */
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
      if (prev !== undefined && prev.nodeType === 3 && (prev as Text).data === text) out.push(prev);
      else out.push(document.createTextNode(text));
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
    trackOwned(owned, n);
  }
}

/**
 * Removes what `current` rendered, leaving `replacement` (or an empty text node, which keeps the position of a
 * multi-node insert) in its place.
 */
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
      if (node !== el) {
        const isParent = el.parentNode === parent;
        if (!inserted && i === 0) {
          if (isParent) {
            if ((el as Leaving).$$leave !== undefined) {
              parent.insertBefore(node, el);
              removeNode(el, owned);
            } else {
              parent.replaceChild(node, el);
              owned?.delete(el);
            }
          } else parent.insertBefore(node, ref);
          trackOwned(owned, node);
        } else if (isParent) removeNode(el, owned);
        else owned?.delete(el);
      } else inserted = true;
    }
  } else {
    parent.insertBefore(node, ref);
    trackOwned(owned, node);
  }
  return [node];
}

function matchesNodes(a: Node[], aOff: number, b: Node[], bOff: number, count: number): boolean {
  for (let k = 0; k < count; k++) if (a[aOff + k] !== b[bOff + k]) return false;
  return true;
}

function clearAndAppend(parent: Node, b: Node[]): void {
  parent.textContent = '';
  appendNodes(parent, b, null);
}

type Focusable = Element & { focus?: (options?: FocusOptions) => void };

/** The active element if it is a focusable descendant inside `parent`, computed once per reconcile before moving nodes. */
function findFocused(parent: Node): Focusable | null {
  if (typeof document === 'undefined') return null;
  const active = document.activeElement;
  return active != null && active !== document.body && active !== parent && parent.contains(active)
    ? (active as Focusable)
    : null;
}

/**
 * Moves a node that is already in `parent`, keeping focus where it was. With `insertBefore`, as Svelte moves rows:
 * Chrome's `moveBefore` would keep focus by itself, but a node moved with it stops restyling its descendants when
 * its own attributes change afterwards (a chip moved first, then pressed, kept its unpressed key).
 */
function move(parent: Node, node: Node, ref: Node | null, active: Focusable | null): Focusable | null {
  const hadFocus = active !== null && node.contains(active);
  parent.insertBefore(node, ref);
  if (!hadFocus) return active;
  if (document.activeElement !== active) active.focus?.({ preventScroll: true });
  return document.activeElement === active ? null : findFocused(parent);
}

/**
 * Updates the nodes `a` (in the DOM) to `b`: skips a common prefix and suffix, then reuses nodes by identity and moves
 * only those outside the longest increasing subsequence of their old positions (the minimal set of moves).
 */
function reconcileArrays(parent: Node, a: Node[], b: Node[], marker: Node | null | undefined): void {
  let aStart = 0;
  let bStart = 0;
  let aEnd = a.length;
  let bEnd = b.length;
  let active: Focusable | null | undefined;
  const tail = a[aEnd - 1]!;
  const after = tail.parentNode === parent ? tail.nextSibling : marker?.parentNode === parent ? marker : null;
  const anchor = (idx: number): Node | null => {
    for (let j = idx; j < b.length; j++) if (b[j]!.parentNode === parent) return b[j]!;
    return after;
  };
  for (;;) {
    while (aStart < aEnd && bStart < bEnd && a[aStart] === b[bStart]) {
      aStart++;
      bStart++;
    }
    while (aEnd > aStart && bEnd > bStart && a[aEnd - 1] === b[bEnd - 1]) {
      aEnd--;
      bEnd--;
    }
    // Two rows swapped end for end (udomdiff's swap): 1 move for an adjacent pair, 2 moves otherwise, no map.
    if (
      aEnd - aStart > 1 &&
      bEnd - bStart > 1 &&
      a[aStart] === b[bEnd - 1] &&
      a[aEnd - 1] === b[bStart] &&
      a[aStart]!.parentNode === parent &&
      a[aEnd - 1]!.parentNode === parent
    ) {
      if (active === undefined) active = findFocused(parent);
      if (aEnd - aStart === 2 && bEnd - bStart === 2) {
        move(parent, b[bStart]!, a[aStart]!, active);
        return;
      }
      const next = a[aEnd - 1]!.nextSibling;
      active = move(parent, b[bStart]!, a[aStart]!.nextSibling, active);
      active = move(parent, b[bEnd - 1]!, next, active);
      aStart++;
      bStart++;
      aEnd--;
      bEnd--;
      continue;
    }
    break;
  }
  const owned = ownedOf(marker);
  if (aStart === aEnd) {
    // Only insertions.
    const ref = anchor(bEnd);
    while (bStart < bEnd) {
      const n = b[bStart++]!;
      parent.insertBefore(n, ref);
      trackOwned(owned, n);
    }
    return;
  }
  if (bStart === bEnd) {
    // Only removals.
    while (aStart < aEnd) removeNode(a[aStart++]!, owned);
    return;
  }
  const aLen = aEnd - aStart;
  const n = bEnd - bStart;
  if (aLen === 1 && n === 1) {
    // Single-node replacement (only when `oldNode` is still attached to `parent` and has no outro): no map/typed array.
    const oldNode = a[aStart]!;
    if (oldNode.parentNode === parent && (oldNode as Leaving).$$leave === undefined) {
      const nextNode = b[bStart]!;
      parent.replaceChild(nextNode, oldNode);
      owned?.delete(oldNode);
      trackOwned(owned, nextNode);
      return;
    }
  }
  if (aLen === n && n >= 3) {
    // Single-node rotate right (moved earlier in the list) or left (moved later): 1 move, no map or LIS.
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
  // Fast full-replace check: when the insert owns `parent` with no active outros, every incoming node is unattached,
  // and every outgoing node is in `parent`, the sets are guaranteed disjoint (`reused === 0`), skipping Map/Int32Array.
  if (marker === undefined && aStart === 0 && aEnd === a.length && leaving === 0) {
    let disjoint = true;
    for (let i = bStart; i < bEnd; i++) if (b[i]!.parentNode !== null) { disjoint = false; break; }
    if (disjoint) for (let i = aStart; i < aEnd; i++) if (a[i]!.parentNode !== parent) { disjoint = false; break; }
    if (disjoint) return clearAndAppend(parent, b);
  }
  const index = new Map<Node, number>();
  for (let i = bStart; i < bEnd; i++) index.set(b[i]!, i);
  const sources = new Int32Array(n).fill(-1);
  let reused = 0;
  let moved = false;
  let last = 0;
  for (let i = aStart; i < aEnd; i++) {
    const j = index.get(a[i]!);
    if (j === undefined) continue;
    // A reused node detached externally cannot stay in LIS; mark moved so it is re-attached in place.
    if (a[i]!.parentNode !== parent) {
      moved = true;
      continue;
    }
    sources[j - bStart] = i;
    reused++;
    if (j < last) moved = true;
    else last = j;
  }
  if (reused === 0 && marker === undefined && aStart === 0 && aEnd === a.length && leaving === 0) {
    // Nothing kept and the insert owns the parent: one clear, then append.
    return clearAndAppend(parent, b);
  }
  if (reused < aEnd - aStart) {
    for (let i = aStart; i < aEnd; i++) if (!index.has(a[i]!)) removeNode(a[i]!, owned);
    active = undefined;
  }
  if (moved) {
    const seq = lis(sources);
    let k = seq.length - 1;
    for (let i = n - 1; i >= 0; i--) {
      const node = b[bStart + i]!;
      const ref = anchor(bStart + i + 1);
      if (sources[i] === -1) {
        parent.insertBefore(node, ref);
        trackOwned(owned, node);
        active = undefined;
      } else if (k < 0 || seq[k] !== i) {
        if (active === undefined) active = findFocused(parent);
        active = move(parent, node, ref, active);
      } else k--;
    }
  } else if (reused !== n) {
    for (let i = n - 1; i >= 0; i--) {
      if (sources[i] !== -1) continue;
      const ref = anchor(bStart + i + 1);
      const node = b[bStart + i]!;
      parent.insertBefore(node, ref);
      trackOwned(owned, node);
    }
  }
}

/** Indices (into `arr`) of a longest strictly increasing subsequence, ignoring -1 entries. */
function lis(arr: Int32Array): number[] {
  const n = arr.length;
  const prev = new Int32Array(n);
  const tails: number[] = [];
  for (let i = 0; i < n; i++) {
    const v = arr[i]!;
    if (v === -1) continue;
    let lo = 0;
    let hi = tails.length;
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
  for (let i = tails.length - 1; i >= 0; i--) {
    out[i] = k;
    k = prev[k]!;
  }
  return out;
}

// ---------------------------------------------------------------------------------------------------------------------
// Attributes and properties (Svelte 5 semantics)

/**
 * Attribute names whose DOM property is spelled differently (Svelte's ATTRIBUTE_ALIASES). The compiler knows the full
 * list of attributes set as properties; at runtime (spreads) a non-string value goes to a property whenever the element
 * has a setter of that name, as Svelte's set_attributes does.
 */
const ALIASES: Record<string, string> = {
  formnovalidate: 'formNoValidate',
  ismap: 'isMap',
  nomodule: 'noModule',
  playsinline: 'playsInline',
  readonly: 'readOnly',
  defaultvalue: 'defaultValue',
  defaultchecked: 'defaultChecked',
  srcobject: 'srcObject',
  novalidate: 'noValidate',
  allowfullscreen: 'allowFullscreen',
  disablepictureinpicture: 'disablePictureInPicture',
  disableremoteplayback: 'disableRemotePlayback',
};

/** The DOM property an attribute name is set through, if any (`readonly` → `readOnly`). */
export function propName(name: string): string | undefined {
  return ALIASES[name.toLowerCase()];
}

const settersCache = new Map<string, Set<string>>();
function setters(el: Element): Set<string> {
  const key = el.getAttribute('is') || el.nodeName;
  let set = settersCache.get(key);
  if (set !== undefined) return set;
  settersCache.set(key, (set = new Set()));
  let proto: object | null = el;
  const stop = Element.prototype;
  while (proto !== null && proto !== stop) {
    const descriptors = Object.getOwnPropertyDescriptors(proto);
    for (const k in descriptors) {
      if (descriptors[k]!.set && k !== 'innerHTML' && k !== 'textContent' && k !== 'innerText') set.add(k);
    }
    proto = Object.getPrototypeOf(proto);
  }
  return set;
}

/** Whether `el` has a DOM setter called `name` (cached per tag). */
export function hasSetter(el: Element, name: string): boolean {
  return setters(el).has(name);
}

const XLINK_NS = 'http://www.w3.org/1999/xlink';

/** Sets an attribute as Svelte does: `null`/`undefined` remove it; a non-string with a matching DOM setter is a property. */
export function setAttribute(el: Element, name: string, value: unknown): void {
  if (value == null) {
    if (name.startsWith('xlink:')) el.removeAttributeNS(XLINK_NS, name.slice(6));
    else el.removeAttribute(name);
  } else if (typeof value !== 'string' && setters(el).has(name)) (el as any)[name] = value;
  else if (name.startsWith('xlink:')) el.setAttributeNS(XLINK_NS, name, String(value));
  else el.setAttribute(name, value as string);
}

/** Sets a DOM property (`disabled`, `readOnly`, `open`, ...). */
export function setProperty(el: Element, name: string, value: unknown): void {
  (el as any)[name] = value;
}

/** `value` as Svelte sets it: skipped when unchanged, `null`/`undefined` → `''` (a `<progress>` always takes 0). */
export function setValue(el: Element, value: unknown): void {
  const e = el as HTMLInputElement & { __value?: unknown };
  if ((e.__value === (e.__value = value ?? undefined)) || ((e.value as unknown) === value && (value !== 0 || el.nodeName !== 'PROGRESS'))) return;
  e.value = (value ?? '') as string;
}

/** `checked` as Svelte sets it (skipped when unchanged). */
export function setChecked(el: Element, value: unknown): void {
  const e = el as HTMLInputElement & { __checked?: unknown };
  if (e.__checked === (e.__checked = value ?? undefined)) return;
  e.checked = value as boolean;
}

/** Internal: a reactive attribute. */
export function attr(el: Element, name: string, fn: () => unknown): void {
  renderEffect<unknown>((prev) => {
    const v = fn();
    if (v !== prev) setAttribute(el, name, v);
    return v;
  }, UNSET);
}

/** Internal: a reactive DOM property. */
export function prop(el: Element, name: string, fn: () => unknown): void {
  renderEffect<unknown>((prev) => {
    const v = fn();
    if (v !== prev) {
      if (name === 'value') setValue(el, v);
      else if (name === 'checked') setChecked(el, v);
      else (el as any)[name] = v;
    }
    return v;
  }, UNSET);
}

const UNSET = {};

// ---------------------------------------------------------------------------------------------------------------------
// Classes

/** `class` values as Svelte 5 takes them: a string, or clsx-style arrays and objects. */
export type ClassValue = string | number | bigint | boolean | null | undefined | ClassValue[] | Record<string, unknown>;

/** Joins class values (clsx). */
export function clsx(value: ClassValue): string {
  if (typeof value !== 'object' || value === null) return value == null || value === false || value === true ? '' : String(value);
  let out = '';
  if (Array.isArray(value)) {
    for (const v of value) {
      const s = clsx(v);
      if (s) out = out ? out + ' ' + s : s;
    }
  } else {
    for (const k in value) if (value[k]) out = out ? out + ' ' + k : k;
  }
  return out;
}

const WS = ' \t\n\r\f \u000b﻿';

/** Svelte's `to_class`: the value, the scope class, then directive classes added or removed. */
export function toClass(value: unknown, scope: string | undefined, directives?: Record<string, unknown>): string | null {
  let c = value == null ? '' : '' + value;
  if (scope) c = c ? c + ' ' + scope : scope;
  if (directives) {
    for (const key of Object.keys(directives)) {
      if (!key) continue;
      if (directives[key]) c = c ? c + ' ' + key : key;
      else if (c.length) {
        const len = key.length;
        let a = 0;
        while ((a = c.indexOf(key, a)) >= 0) {
          const b = a + len;
          if ((a === 0 || WS.includes(c[a - 1]!)) && (b === c.length || WS.includes(c[b]!))) c = (a === 0 ? '' : c.substring(0, a)) + c.substring(b + 1);
          else a = b;
        }
      }
    }
  }
  return c === '' ? null : c;
}

function writeClass(el: Element, c: string | null): void {
  if (c === null) el.removeAttribute('class');
  else if (el.namespaceURI === 'http://www.w3.org/1999/xhtml') (el as HTMLElement).className = c;
  else el.setAttribute('class', c);
}

/** Internal: applies a class string plus scope and `class:` directives, toggling only changed directives when base is unchanged. */
export function applyClass(
  el: Element,
  value: string,
  scope: string | undefined,
  d: Record<string, unknown> | undefined,
  prevValue: string | undefined,
  prevDirs: Record<string, unknown> | undefined,
): void {
  let dropped = false;
  if (prevDirs !== undefined) {
    for (const k in prevDirs) if (d === undefined || !(k in d)) { dropped = true; break; }
  }
  if (value !== prevValue || dropped) writeClass(el, toClass(value, scope, d));
  else if (d !== undefined) {
    for (const k in d) if (prevDirs === undefined || !(k in prevDirs) || !d[k] !== !prevDirs[k]) el.classList.toggle(k, !!d[k]);
  }
}

/**
 * Internal: a reactive `class` (plus the file's scope class, plus `class:` directives when the element has both).
 * Directive-only changes toggle just those classes, as Svelte does.
 */
export function className(el: Element, fn: () => unknown, scope?: string, dirs?: () => Record<string, unknown>): void {
  let prevValue: string | undefined;
  let prevDirs: Record<string, unknown> | undefined;
  renderEffect(() => {
    const value = clsx(fn() as ClassValue);
    const d = dirs?.();
    applyClass(el, value, scope, d, prevValue, prevDirs);
    prevValue = value;
    prevDirs = d;
  });
}

/** Internal: a `class:name={on}` directive on an element whose class is otherwise static. */
export function toggleClass(el: Element, name: string, fn: () => unknown): void {
  renderEffect<unknown>((prev) => {
    const on = !!fn();
    if (on !== prev) el.classList.toggle(name, on);
    return on;
  }, UNSET);
}

// ---------------------------------------------------------------------------------------------------------------------
// Styles: Svelte 5's `set_style` / `to_style`, step for step. The first application (and any change of the `style`
// attribute's value) writes the whole attribute text (`cssText`) with the directives appended; later changes of a
// directive alone go through `setProperty`. Chrome stores a value written either way slightly differently (an exact half
// pixel serializes as `17.2813px` one way and `17.2812px` the other), so the mechanism is the one Svelte uses.

/** `style` as a string (`cssText`) or an object of properties (`{ color: 'red', '--x': '2px' }`, as `style:` directives). */
export type StyleValue = string | null | undefined | false | Record<string, string | number | null | undefined | false>;

type Styles = Record<string, unknown>;

const kebab = new Map<string, string>();
/** A style object's key as a property name (`aspectRatio` → `aspect-ratio`; custom properties as they are). */
function cssName(k: string): string {
  if (k.charCodeAt(0) === 45 /* - */ || !/[A-Z]/.test(k)) return k;
  let n = kebab.get(k);
  if (n === undefined) kebab.set(k, (n = k.replace(/[A-Z]/g, (m) => '-' + m.toLowerCase())));
  return n;
}

/** A style object as directives (`false` is no value). */
function objectStyles(o: Record<string, unknown>): Styles {
  const out: Styles = {};
  for (const k in o) {
    const v = o[k];
    out[cssName(k)] = v === false ? undefined : v;
  }
  return out;
}

function appendStyles(styles: Styles, important: boolean): string {
  const separator = important ? ' !important;' : ';';
  let css = '';
  for (const key of Object.keys(styles)) {
    const value = styles[key];
    if (value != null && value !== '') css += ' ' + key + ': ' + value + separator;
  }
  return css;
}

function toCssName(name: string): string {
  return name[0] !== '-' || name[1] !== '-' ? name.toLowerCase() : name;
}

/** Svelte's `to_style`: the attribute's declarations minus those a directive sets, then the directives. */
export function toStyle(value: unknown, styles?: Styles, important?: Styles): string | null {
  if (!styles && !important) return value == null ? null : String(value);
  let out = '';
  if (value) {
    const text = String(value).replaceAll(/\/\*.*?\*\//g, '').trim();
    let inStr: false | string = false;
    let inApo = 0;
    let inComment = false;
    const reserved: string[] = [];
    if (styles) reserved.push(...Object.keys(styles).map(toCssName));
    if (important) reserved.push(...Object.keys(important).map(toCssName));
    let start = 0;
    let nameAt = -1;
    const len = text.length;
    for (let i = 0; i < len; i++) {
      const c = text[i]!;
      if (inComment) {
        if (c === '/' && text[i - 1] === '*') inComment = false;
      } else if (inStr) {
        if (inStr === c) inStr = false;
      } else if (c === '/' && text[i + 1] === '*') inComment = true;
      else if (c === '"' || c === "'") inStr = c;
      else if (c === '(') inApo++;
      else if (c === ')') inApo--;
      if (!inComment && inStr === false && inApo === 0) {
        if (c === ':' && nameAt === -1) nameAt = i;
        else if (c === ';' || i === len - 1) {
          if (nameAt !== -1) {
            const name = toCssName(text.substring(start, nameAt).trim());
            if (!reserved.includes(name)) {
              if (c !== ';') i++;
              out += ' ' + text.substring(start, i).trim() + ';';
            }
          }
          start = i + 1;
          nameAt = -1;
        }
      }
    }
  }
  if (styles) out += appendStyles(styles, false);
  if (important) out += appendStyles(important, true);
  out = out.trim();
  return out === '' ? null : out;
}

function hasStyleValue(v: unknown): boolean {
  return v != null && v !== '';
}

function updateStyles(el: HTMLElement, prev: Styles | undefined, next: Styles | undefined, priority?: string): void {
  if (next !== undefined) {
    for (const key in next) {
      const value = next[key];
      if ((prev === undefined ? undefined : prev[key]) !== value) {
        if (!hasStyleValue(value)) el.style.removeProperty(key);
        else el.style.setProperty(key, String(value), priority);
      }
    }
  }
  // Keys a style object no longer has (or all keys when a style object transitions to `''`).
  if (prev !== undefined) {
    for (const key in prev) {
      if ((next === undefined || !(key in next)) && hasStyleValue(prev[key])) el.style.removeProperty(key);
    }
  }
}

/** Reconciles overlapping normal and `!important` keys by effective value and priority in cascade order. */
function updateStyleMap(
  el: HTMLElement,
  prev: Styles | undefined,
  next: Styles | undefined,
  prevImportant: Styles | undefined,
  nextImportant: Styles | undefined,
): void {
  // 1. Remove keys no longer active in either normal or `!important` declarations.
  const removeIfGone = (key: string) => {
    if (!hasStyleValue(next?.[key]) && !hasStyleValue(nextImportant?.[key])) el.style.removeProperty(key);
  };
  if (prev !== undefined) for (const k in prev) if (hasStyleValue(prev[k])) removeIfGone(k);
  if (prevImportant !== undefined) for (const k in prevImportant) if (hasStyleValue(prevImportant[k])) removeIfGone(k);

  // 2. Apply normal declarations in `next` order (skipping keys overridden by `nextImportant`).
  if (next !== undefined) {
    for (const k in next) {
      const nVal = next[k];
      if (!hasStyleValue(nVal) || hasStyleValue(nextImportant?.[k])) continue;
      const wasImp = hasStyleValue(prevImportant?.[k]);
      const pVal = wasImp ? prevImportant![k] : prev?.[k];
      if (wasImp || !hasStyleValue(pVal) || pVal !== nVal) el.style.setProperty(k, String(nVal));
    }
  }

  // 3. Apply `!important` declarations in `nextImportant` order.
  if (nextImportant !== undefined) {
    for (const k in nextImportant) {
      const nVal = nextImportant[k];
      if (!hasStyleValue(nVal)) continue;
      const wasImp = hasStyleValue(prevImportant?.[k]);
      if (!wasImp || prevImportant![k] !== nVal) el.style.setProperty(k, String(nVal), 'important');
    }
  }
}

type StyleCached = HTMLElement & { $$style?: unknown };

/**
 * Svelte's `set_style`: `value` is the `style` attribute's value (`''` when the element only has directives), `next`
 * and `nextImportant` the directives (and style objects). The attribute text is rewritten when `value` changes (and
 * the first time); otherwise only the directives that changed are set.
 */
export function setStyle(el: Element, value: unknown, prev: Styles | undefined, next: Styles | undefined, prevImportant?: Styles, nextImportant?: Styles): void {
  const e = el as StyleCached;
  if (!('$$style' in e) || e.$$style !== value) {
    const text = toStyle(value, next, nextImportant);
    if (text == null) el.removeAttribute('style');
    else e.style.cssText = text;
    e.$$style = value;
    return;
  }
  if (!prevImportant && !nextImportant) {
    if (next || prev) updateStyles(e, prev, next);
  } else {
    updateStyleMap(e, prev, next, prevImportant, nextImportant);
  }
}

/** Internal: sets one static `style:prop={value}` directive without an effect (ignores `null`/`undefined`/`''`). */
export function setStyleProp(el: Element, prop: string, value: unknown, important?: boolean): void {
  if (value != null && value !== '') (el as HTMLElement).style.setProperty(prop, String(value), important ? 'important' : undefined);
}

/** Internal: a single reactive `style:prop={fn}` directive on an element with no `style` attribute or spread. */
export function styleProp(el: Element, prop: string, fn: () => unknown, important?: boolean): void {
  const style = (el as HTMLElement).style;
  const priority = important ? 'important' : undefined;
  renderEffect<string | null>((prev) => {
    const raw = fn();
    const v = raw == null || raw === '' ? null : String(raw);
    if (v !== prev) {
      if (v === null) style.removeProperty(prop);
      else style.setProperty(prop, v, priority);
    }
    return v;
  }, null);
}

/**
 * Internal: an element's `style` (a string, an object, or `''` when it has only directives) with its `style:`
 * directives (`dirs`, and `important` for `|important` ones), as Svelte's `set_style` in one render effect.
 */
export function bindStyle(el: Element, value: (() => StyleValue) | string | null, dirs?: () => Styles, important?: () => Styles): void {
  let prev: Styles | undefined;
  let prevImportant: Styles | undefined;
  renderEffect(() => {
    const [v, next] = styleParts(typeof value === 'function' ? value() : value, dirs?.());
    const nextImportant = important?.();
    setStyle(el, v, prev, next, prevImportant, nextImportant);
    prev = next;
    prevImportant = nextImportant;
  });
}

/** Internal (spreads): a spread's `style` value with the element's directives, as `bindStyle` takes them. */
export function styleParts(value: unknown, dirs: Styles | undefined): [unknown, Styles | undefined] {
  if (value !== null && typeof value === 'object') {
    const o = objectStyles(value as Record<string, unknown>);
    return ['', dirs === undefined ? o : Object.assign(o, dirs)];
  }
  return [value === false ? null : value, dirs];
}
