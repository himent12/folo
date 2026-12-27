// Same-turn GET read coalescing (`shareApi` + `together`), phase-aligned shared poll timers (`pollTogether`), and structural sharing (`reuse`).
import type { Api } from './client';

interface Shared { key: string; promise: Promise<unknown>; ctrl: AbortController; waiting: number; callers: number; }
interface PollGroup { every: number; start: number; ticks: Set<() => void>; timer: ReturnType<typeof setInterval> | ReturnType<typeof setTimeout> | undefined; open: boolean; }

const joinable = new Map<string, Shared>(), groups = new Map<string, PollGroup>();
const shared = new WeakMap<object, Api>(), unshared = new WeakMap<object, Api>(), running = new Set<PollGroup>();
let clearing = false, hiddenWatch = false, scope: string[] | null = null;

function endOfTurn() {
  if (clearing) return;
  clearing = true;
  queueMicrotask(() => {
    clearing = false; joinable.clear();
    for (const [k, g] of groups) if (g.open) { g.open = false; groups.delete(k); }
  });
}

const READS = new Set<string>([
  'system', 'throughput', 'datasets', 'dataset', 'datasetImages', 'datasetIssues',
  'models', 'model', 'modelEval', 'runs', 'run', 'runCli', 'runMetrics', 'runLogs', 'runSamples',
  'cloudProviders', 'cloudConnections', 'cloudInstances',
  'labelAgents', 'labelJobs', 'labelJob', 'labelImages', 'labelLogs',
  'benchCatalog', 'benches', 'bench', 'benchEntries', 'benchEntry', 'benchResult',
  'benchEntryImages', 'benchLoops', 'benchLoop', 'benchImages',
  'worldEnvs', 'worldDatasets', 'worldDataset', 'worldDatasetEpisodes', 'worldEpisode',
  'worldRuns', 'worldRun', 'worldRunMetrics', 'worldRunSamples', 'worldModels', 'worldModel', 'worldSession',
  'rlAgents', 'rlBaseModels', 'rlEnvs', 'rlEnv', 'rlRuns', 'rlRun', 'rlRunMetrics', 'rlPolicies',
]);

/** Runs `fn` with same-turn GET coalescing enabled on shared `Api` instances, returning `{ value, key }`. */
export function together<T>(fn: () => T): { value: T; key: string } {
  const prev = scope, keys: string[] = (scope = []);
  try { return { value: fn(), key: keys.join(' ') }; } finally { scope = prev; }
}

export const abortError = () => new DOMException('The operation was aborted.', 'AbortError');
const drop = (entry: Shared) => { if (joinable.get(entry.key) === entry) joinable.delete(entry.key); entry.ctrl.abort(); };

/** Races `read` against `signal`, rejecting with `AbortError` and invoking `onAbort` if aborted first. */
export function raceAbort<T>(read: Promise<T>, signal: AbortSignal, onAbort?: () => void): Promise<T> {
  if (signal.aborted) { onAbort?.(); return Promise.reject(abortError()); }
  return new Promise<T>((resolve, reject) => {
    let slot: { ok: (v: T) => void; no: (e: unknown) => void } | null = {
      ok: (v) => { signal.removeEventListener('abort', left); resolve(v); },
      no: (e) => { signal.removeEventListener('abort', left); reject(e); },
    };
    const left = () => { slot = null; onAbort?.(); reject(abortError()); };
    signal.addEventListener('abort', left, { once: true });
    read.then((v) => slot?.ok(v), (e) => slot?.no(e));
  });
}

/** Bounds an abortable read with a deadline, throwing `onTimeout()` if the deadline expires before `signal` aborts. */
export async function readWithin<T>(signal: AbortSignal, ms: number, read: (s: AbortSignal) => Promise<T>, onTimeout: () => unknown): Promise<T> {
  const deadline = new AbortController(), within = AbortSignal.any([signal, deadline.signal]);
  const timer = setTimeout(() => deadline.abort(), ms);
  try { return await raceAbort(read(within), within); }
  catch (err) { if (deadline.signal.aborted && !signal.aborted) throw onTimeout(); throw err; }
  finally { clearTimeout(timer); }
}

function join<T>(entry: Shared, signal: AbortSignal | undefined): Promise<T> {
  const first = entry.callers++ === 0;
  entry.waiting++;
  const answer = entry.promise.then((v) => (first ? v : copy(v)) as T);
  return signal ? raceAbort(answer, signal, () => { if (--entry.waiting === 0) drop(entry); }) : answer;
}

/** Deep-copies plain objects and arrays; passes non-plain values through unchanged. */
export function copy<T>(v: T): T {
  if (Array.isArray(v)) return v.map(copy) as T;
  if (v !== null && typeof v === 'object' && Object.getPrototypeOf(v) === Object.prototype) {
    const out: Record<string, unknown> = {};
    for (const k in v) out[k] = copy((v as Record<string, unknown>)[k]);
    return out as T;
  }
  return v;
}

/** Wraps `api` so identical GET reads inside `together()` share one in-flight request (transparent outside). */
export function shareApi(api: Api): Api {
  let s = shared.get(api);
  if (s) return s;
  const fns = new Map<PropertyKey, unknown>();
  s = new Proxy(api, {
    get(target, prop) {
      const v = Reflect.get(target, prop, target);
      if (typeof v !== 'function') return v;
      let f = fns.get(prop);
      if (f === undefined || (f as { $of?: unknown }).$of !== v) {
        const method = v as (...a: unknown[]) => unknown, name = String(prop), read = READS.has(name);
        const wrapped = (...args: unknown[]) => {
          if (!read || scope === null) return method.apply(target, args);
          const signalAt = args.findIndex((a) => a instanceof AbortSignal);
          const signal = signalAt >= 0 ? (args[signalAt] as AbortSignal) : undefined;
          const key = `${name}(${args.map((a, i) => (i === signalAt ? '' : a === undefined ? '-' : JSON.stringify(a))).join(',')})`;
          scope.push(key);
          if (signal?.aborted) return Promise.reject(abortError());
          let entry = joinable.get(key);
          if (entry?.ctrl.signal.aborted) entry = undefined;
          if (!entry) {
            const ctrl = new AbortController(), call = [...args];
            if (signalAt >= 0) call[signalAt] = ctrl.signal;
            let promise: Promise<unknown>;
            try { promise = Promise.resolve(method.apply(target, call)); } catch (e) { promise = Promise.reject(e); }
            promise.catch(() => {});
            joinable.set(key, (entry = { key, promise, ctrl, waiting: 0, callers: 0 }));
            endOfTurn();
          }
          return join(entry, signal);
        };
        Object.assign(wrapped, { $of: v });
        f = new Proxy(wrapped, { get: (t, p) => (p in t ? Reflect.get(t, p) : Reflect.get(method, p, method)) });
        fns.set(prop, f);
      }
      return f;
    },
  });
  shared.set(api, s); unshared.set(s, api);
  return s;
}

export const unshare = (api: Api): Api => unshared.get(api) ?? api;

const hidden = () => typeof document !== 'undefined' && document.visibilityState === 'hidden';
function arm(g: PollGroup, now = Date.now()) {
  if (hidden()) return;
  const fire = () => { for (const t of [...g.ticks]) t(); }, elapsed = now - g.start;
  if (elapsed <= 0) { g.timer = setInterval(fire, g.every); return; }
  g.timer = setTimeout(() => { g.start = Date.now(); g.timer = setInterval(fire, g.every); fire(); }, g.every - (elapsed % g.every));
}
const disarm = (g: PollGroup) => { clearTimeout(g.timer as ReturnType<typeof setTimeout>); clearInterval(g.timer as ReturnType<typeof setInterval>); g.timer = undefined; };

/** Schedules `tick` every `every` ms, sharing one interval among same-turn pollers and pausing while hidden. */
export function pollTogether(every: number, tick: () => void): () => void {
  const id = String(every);
  let g = groups.get(id);
  if (!g?.open) {
    const start = Date.now();
    groups.set(id, (g = { every, start, ticks: new Set(), timer: undefined, open: true }));
    endOfTurn(); running.add(g);
    if (!hiddenWatch && typeof document !== 'undefined') { hiddenWatch = true; document.addEventListener('visibilitychange', () => { for (const x of running) { disarm(x); arm(x); } }); }
    arm(g, start);
  }
  const group = g, mine = () => tick();
  group.ticks.add(mine);
  return () => {
    group.ticks.delete(mine);
    if (group.ticks.size === 0 && running.delete(group)) { disarm(group); group.open = false; if (groups.get(id) === group) groups.delete(id); }
  };
}

const plain = (v: unknown): v is Record<string, unknown> => {
  if (v === null || typeof v !== 'object') return false;
  const p = Object.getPrototypeOf(v);
  return p === Object.prototype || p === null;
};

function same(prev: unknown, next: unknown): unknown {
  if (Object.is(prev, next)) return prev;
  if (Array.isArray(prev) && Array.isArray(next)) {
    let changed = prev.length !== next.length;
    const out = next.map((item, i) => { const v = i < prev.length ? same(prev[i], item) : item; if (v !== prev[i]) changed = true; return v; });
    return changed ? out : prev;
  }
  if (plain(prev) && plain(next)) {
    let changed = false, n = 0;
    const out: Record<string, unknown> = {};
    for (const k in next) { n++; const v = Object.hasOwn(prev, k) ? same(prev[k], next[k]) : next[k]; if (v !== prev[k] || !(k in prev)) changed = true; out[k] = v; }
    if (!changed) { let m = 0; for (const _ in prev) m++; if (m !== n) changed = true; }
    return !changed ? prev : Object.getPrototypeOf(next) === null ? Object.assign(Object.create(null), out) : out;
  }
  return next;
}

/** Runs `task` over `items` with at most `concurrency` in flight, stopping early when `stop()` returns true. */
export async function runPool<T>(items: readonly T[], concurrency: number, task: (item: T, index: number) => Promise<void>, stop?: () => boolean): Promise<void> {
  let idx = 0;
  await Promise.all(Array.from({ length: Math.min(concurrency, items.length) }, async () => {
    while (idx < items.length && !stop?.()) { const i = idx++; await task(items[i]!, i); }
  }));
}

/** Structurally reuses equal plain-object/array subtrees from `prev` (returns `prev` if deeply equal). */
export const reuse = <T>(prev: T, next: T): T => same(prev, next) as T;
