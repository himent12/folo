// Doubly linked dependency graph and zero-allocation tree-order job comparator for the reactive core.

export const NOTIFIED = 1;
export const OUTDATED = 2;
export const RUNNING = 4;
export const DISPOSED = 8;
export const HAS_ERROR = 16;
export const TRACKING = 32;
export const USER = 64;
export const FRESH = 128;
export const ATTACHED = 256;
export const OWNING = 512;

export interface Link {
  _s: Source;
  _ps: Link | undefined;
  _ns: Link | undefined;
  _t: Target;
  _pt: Link | undefined;
  _nt: Link | undefined;
  _v: number;
  _rb: Link | undefined;
}

export interface Source {
  _value: unknown;
  _version: number;
  _node: Link | undefined;
  _targets: Link | undefined;
  _refresh(): boolean;
  _subscribe(link: Link): void;
  _unsubscribe(link: Link): void;
}

export interface Target {
  _sources: Link | undefined;
  _flags: number;
  _notify(): void;
}

export interface TreeNode {
  readonly _id: number;
  readonly _parent: TreeNode | null;
  readonly _depth: number;
}

/** Appends or reuses the link from `source` to `target` at the tail of `target._sources`. */
export function linkDependency(source: Source, target: Target): Link | undefined {
  let node = source._node;
  if (node === undefined || node._t !== target) {
    node = { _v: 0, _s: source, _ps: target._sources, _ns: undefined, _t: target, _pt: undefined, _nt: undefined, _rb: node };
    if (target._sources !== undefined) target._sources._ns = node;
    target._sources = node;
    source._node = node;
    if (target._flags & TRACKING) source._subscribe(node);
    return node;
  }
  if (node._v === -1) {
    node._v = 0;
    if (node._ns !== undefined) {
      node._ns._ps = node._ps;
      if (node._ps !== undefined) node._ps._ns = node._ns;
      node._ps = target._sources;
      node._ns = undefined;
      target._sources!._ns = node;
      target._sources = node;
    }
    return node;
  }
  return undefined;
}

/** Before an evaluation: mark every current link unread (-1) and point `_sources` at the tail. */
export function prepareSources(target: Target): void {
  for (let node = target._sources; node !== undefined; node = node._ns) {
    const rb = node._s._node;
    if (rb !== undefined) node._rb = rb;
    node._s._node = node;
    node._v = -1;
    if (node._ns === undefined) {
      target._sources = node;
      break;
    }
  }
}

/** After an evaluation: drop unread links, restore outer source links, point `_sources` at the head. */
export function cleanupSources(target: Target): void {
  let node = target._sources;
  let head: Link | undefined;
  let err: unknown;
  let hasErr = false;
  while (node !== undefined) {
    const prev = node._ps;
    if (node._v === -1) {
      try {
        node._s._unsubscribe(node);
      } catch (e) {
        if (!hasErr) { hasErr = true; err = e; }
      }
      if (prev !== undefined) prev._ns = node._ns;
      if (node._ns !== undefined) node._ns._ps = prev;
    } else head = node;
    node._s._node = node._rb;
    if (node._rb !== undefined) node._rb = undefined;
    node = prev;
  }
  target._sources = head;
  if (hasErr) throw err;
}

/** Unsubscribes every link in `head` and runs optional `after`, rethrowing the first error after finishing all. */
export function unsubscribeSources(head: Link | undefined, after?: () => void): void {
  let err: unknown;
  let hasErr = false;
  for (let n = head; n !== undefined; n = n._ns) {
    try {
      n._s._unsubscribe(n);
    } catch (e) {
      if (!hasErr) { hasErr = true; err = e; }
    }
  }
  if (after !== undefined) {
    try {
      after();
    } catch (e) {
      if (!hasErr) { hasErr = true; err = e; }
    }
  }
  if (hasErr) throw err;
}

/** Clears `target._sources` and unsubscribes every link in it. */
export function unsubscribeTarget(target: Target): void {
  const sources = target._sources;
  target._sources = undefined;
  if (sources !== undefined) unsubscribeSources(sources);
}

/** Clears stale NOTIFIED flags on retained non-OWNING upstream computeds. */
export function clearUpstreamNotified(s: Source): void {
  const t = s as unknown as Partial<Target>;
  if (t._flags === undefined || (t._flags & (NOTIFIED | OWNING)) !== NOTIFIED) return;
  t._flags &= ~NOTIFIED;
  for (let node = t._sources; node !== undefined; node = node._ns) clearUpstreamNotified(node._s);
}

/** Internal (text runs): drops sources up to `mark`, keeping any links also in `keep`. */
export function dropSourcesThrough(mark: unknown, keep?: readonly unknown[]): void {
  const hasKeep = keep !== undefined && keep.length > 0;
  for (let node = mark as Link | undefined; node !== undefined; node = node._ps) {
    if (!hasKeep || !keep.includes(node)) node._v = -1;
  }
}

/** Restores unread links before `cleanupSources` runs so a pre-read teardown throw keeps dependencies. */
export function retainSources(target: Target, stale = false, onSource?: (s: Source) => void): void {
  for (let node = target._sources; node !== undefined; node = node._ps) {
    if (node._v === -1) node._v = stale ? -2 : node._s._version;
    onSource?.(node._s);
  }
}

/** Whether any source of `target` changed since it last ran (pulling computeds up to date). */
export function needsToRecompute(target: Target): boolean {
  for (let node = target._sources; node !== undefined; node = node._ns) {
    if (node._s._version !== node._v || !node._s._refresh() || node._s._version !== node._v) return true;
  }
  return false;
}

export function subscribeLink(source: Source, node: Link): void {
  if (source._targets !== node && node._pt === undefined) {
    node._nt = source._targets;
    if (source._targets !== undefined) source._targets._pt = node;
    source._targets = node;
  }
}

export function unsubscribeLink(source: Source, node: Link): void {
  if (source._targets === undefined) return;
  const prev = node._pt;
  const next = node._nt;
  if (prev !== undefined) { prev._nt = next; node._pt = undefined; }
  if (next !== undefined) { next._pt = prev; node._nt = undefined; }
  if (node === source._targets) source._targets = next;
}

/** Zero-allocation tree-order comparator matching lexicographic root-to-node `_id` paths. */
export function compareJobs(a: TreeNode, b: TreeNode): number {
  if (a._parent === b._parent) return a._id - b._id;
  let pa = a, pb = b, da = a._depth, db = b._depth;
  while (da > db) { pa = pa._parent!; da--; }
  while (db > da) { pb = pb._parent!; db--; }
  let diff = 0;
  while (pa !== pb) {
    if (pa._id !== pb._id) diff = pa._id - pb._id;
    const ap = pa._parent, bp = pb._parent;
    if (ap === bp) break;
    pa = ap!;
    pb = bp!;
  }
  return diff !== 0 ? diff : a._depth - b._depth;
}

/** Sorts a flush queue in tree order in place, fast-pathing 2-element and already-ordered queues. */
export function sortJobs<T extends TreeNode>(q: T[]): void {
  const len = q.length;
  if (len <= 1) return;
  if (len === 2) {
    const a = q[0]!, b = q[1]!;
    if ((a._parent === b._parent ? a._id - b._id : compareJobs(a, b)) > 0) { q[0] = b; q[1] = a; }
    return;
  }
  for (let i = 1; i < len; i++) {
    const prev = q[i - 1]!, cur = q[i]!;
    if ((prev._parent === cur._parent ? prev._id - cur._id : compareJobs(prev, cur)) > 0) {
      q.sort(compareJobs);
      return;
    }
  }
}
