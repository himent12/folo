// Constants, metric definitions, reactive state, polling, metrics recovery, and chart derivation for Compare runs (`../RunCompare.tsx`).
import { computed, effect, MediaQuery, onCleanup, signal, untrack, type Signal } from 'fw';
import { ApiError, hub } from '$lib/api/index';
import { workerSilent } from '$lib/api/progress';
import { Resource } from '$lib/api/resource';
import { pollTogether, raceAbort, reuse } from '$lib/api/share';
import type { Epoch, Run, RunMetrics } from '$lib/api/types';
import { fitFloorNote, niceDomain, unitDomain, unitFitDomain, unitTop, UNIT_ZOOM_BELOW, UNIT_ZOOM_NOTE, withLabelRow } from '$lib/charts/domain';
import { nearest, type Pt } from '$lib/charts/downsample';
import type { Series } from '$lib/charts/LineChart';
import { axisReason, AXIS_REASON, runEnd, runLength, runX } from '$lib/charts/runAxis';
import { media } from '$lib/design/tokens';
import { origin } from '$lib/lineage';
import { router } from '$lib/router';
import { watched } from '$lib/shell/runList';
import { epochsDone } from '../run/runModel';

/** Polling cadence (ms) while any compared run is active or catching up. */
export const COMPARE_POLL_MS = 3000;
/** Time allowed for each Compare run list or metrics read. */
export const COMPARE_READ_TIMEOUT_MS = 10_000;
/** Maximum runs compared simultaneously. */
export const MAX = 4;
/** Tooltip explaining percentage-of-plan progress alignment. */
export const PROGRESS_HOW = 'Each run is drawn over its own planned epochs, so a short plan and a long one compare by the shape of their curves.';
/** Line dash pattern assigned per comparison slot. */
export const SLOT_PATTERN = [undefined, undefined, 'dash', 'dot'] as const;
/** Caveat banner text when compared runs trained on different datasets. */
export const DATA_CAVEAT = 'Compare mAP and loss values only within the same dataset.';

/** Horizontal alignment mode for Compare runs curves. */
export type Axis = 'epoch' | 'progress';
type MetricId = 'm95' | 'm50' | 'loss' | 'prec' | 'rec';
type YAxis = 'fit' | 'zero';

const RUN_SLOTS = [1, 2, 3, 4];
const METRICS: { id: MetricId; label: string; f: (e: Epoch) => number; unit?: boolean }[] = [
  { id: 'm95', label: 'mAP50-95', f: (e) => e.val.map50_95, unit: true },
  { id: 'm50', label: 'mAP50', f: (e) => e.val.map50, unit: true },
  { id: 'loss', label: 'Train loss', f: (e) => e.train_loss.total },
  { id: 'prec', label: 'Precision', f: (e) => e.val.precision, unit: true },
  { id: 'rec', label: 'Recall', f: (e) => e.val.recall, unit: true },
];
/** Segmented metric selector options. */
export const METRIC_OPTIONS = METRICS.map((m) => ({ value: m.id, label: m.label }));
/** Desktop X-axis alignment options. */
export const X_OPTIONS: { value: Axis; label: string }[] = [{ value: 'epoch', label: 'By epoch' }, { value: 'progress', label: 'By progress' }];
/** Compact phone X-axis alignment options. */
export const X_PHONE: { value: Axis; label: string }[] = [{ value: 'epoch', label: 'Epoch' }, { value: 'progress', label: 'Progress' }];
/** Y-axis scaling options. */
export const Y_OPTIONS: { value: YAxis; label: string }[] = [{ value: 'fit', label: 'Axis: Fit' }, { value: 'zero', label: 'Axis: From 0' }];

/** Display name of the weights a run started from, or null when trained from scratch. */
export function startFrom(weights: string | null, models: readonly { id: string; name: string }[] | undefined): string | null {
  const o = origin(weights, models ?? []);
  return o.kind === 'scratch' ? null : o.label;
}

const isActiveStatus = (s: Run['status']) => s === 'running' || s === 'stopping' || s === 'queued';
const runStamp = (r: Run) => `${r.status}:${r.epoch}`;
const samePts = (a: readonly Pt[], b: readonly Pt[]) => a.length === b.length && a.every((p, i) => Object.is(p.x, b[i]!.x) && Object.is(p.y, b[i]!.y));

function pruneRecord<T>(rec: Record<string, T>, keep: ReadonlySet<string>): Record<string, T> | null {
  const keys = Object.keys(rec);
  if (!keys.some((k) => !keep.has(k))) return null;
  const next: Record<string, T> = {};
  for (const k of keys) if (keep.has(k)) next[k] = rec[k]!;
  return next;
}

function dropKey<T>(sig: Signal<Record<string, T>>, key: string): Record<string, T> {
  const cur = sig.peek();
  if (!(key in cur)) return cur;
  const next = { ...cur };
  delete next[key];
  sig.set(next);
  return next;
}

// Abort just Compare's subscription to a shared read. Resource ignores ordinary
// cancellation, so report an expired deadline as a failed refresh instead.
async function readWithin<T>(signal: AbortSignal, subject: string, read: (s: AbortSignal) => Promise<T>): Promise<T> {
  const deadline = new AbortController();
  const within = AbortSignal.any([signal, deadline.signal]);
  const timer = setTimeout(() => deadline.abort(), COMPARE_READ_TIMEOUT_MS);
  try {
    // Individual metrics retries can bypass shared reads. Bound even a reader that ignores abort.
    return await raceAbort(read(within), within);
  } catch (error) {
    if (deadline.signal.aborted && !signal.aborted) throw new Error(`${subject} took too long to load.`);
    throw error;
  } finally {
    clearTimeout(timer);
  }
}

const readRuns = (signal: AbortSignal) => readWithin(signal, 'The run list', (s) => hub.api.runs(s));
const readMetrics = (id: string, signal: AbortSignal) => readWithin(signal, 'Run metrics', (s) => hub.api.runMetrics(id, s));

/** Reactive state controller for the Compare runs page. */
export function compareState() {
  const ids = computed(() => [...new Set((router.route.query.get('ids') ?? '').split(',').filter(Boolean))].slice(0, MAX), {
    equals: (a, b) => a.length === b.length && a.every((v, i) => v === b[i]),
  });
  const setIds = (next: string[]) => router.location.path === '/runs/compare' && router.go(`/runs/compare${next.length ? `?ids=${next.join(',')}` : ''}`, { replace: true });

  let borrowed = false, confirming = false, confirmSeq = 0, seriesRev = 0, metricsGen = 0, alive = true;
  const confirmed = signal(0);
  const runs = new Resource(readRuns, { startFrom: () => {
    const src = watched.source;
    // A pending loan bypasses readRuns and would inherit the shell's unbounded wait.
    if (!src || src.loading) return;
    borrowed = true;
    return src;
  } });
  // A successful probe starts a refresh. Only a committed list can confirm the cached status.
  const heldThrough = signal<number | null>(null);
  effect(() => { if (hub.offline) heldThrough.set(runs.committedSeq); });
  const runsStale = computed(() => runs.stale !== undefined || hub.offline || runs.committedSeq === heldThrough.get());
  const datasets = new Resource((s) => hub.api.datasets(s)), models = new Resource((s) => hub.api.models(s));
  const runById = computed(() => new Map<string, Run>((runs.data ?? []).map((r) => [r.id, r])));
  const chosen = computed(() => ids.get().map((id) => runById.get().get(id)).filter((r): r is Run => !!r));
  const moved = computed(() => chosen.get().map((r) => `${r.id}:${runStamp(r)}`).join(','));

  const dropped = signal<string[]>([]), metricErrors = signal<Record<string, unknown>>({}), retryingMetric = signal<Record<string, boolean>>({});
  const needRunsRefresh = signal(false), retryCtrls = new Map<string, AbortController>();
  const seriesCache = new Map<string, { epochs: readonly Epoch[]; axis: Axis; metric: MetricId; denom: number; points: Pt[]; rev: number }>();
  const abortRetries = () => { for (const c of retryCtrls.values()) c.abort(); retryCtrls.clear(); };
  onCleanup(() => { alive = false; abortRetries(); });

  let prevEpoch = untrack(() => hub.epoch);
  effect(() => {
    if (hub.epoch === prevEpoch) return;
    prevEpoch = hub.epoch; borrowed = confirming = false; confirmSeq++; abortRetries(); seriesCache.clear();
    untrack(() => { dropped.set([]); metricErrors.set({}); retryingMetric.set({}); needRunsRefresh.set(false); });
  });

  // Reconcile `?ids=` against loaded runs (confirming borrowed lists with a fresh read first).
  effect(() => {
    const list = runs.data; void confirmed.get();
    const cur = ids.get();
    if (!list || !cur.length) return;
    const known = new Set(list.map((r) => r.id)), missing = cur.filter((id) => !known.has(id));
    if (!missing.length) return;
    if (borrowed) {
      if (runs.refreshing || runs.error || runs.stale || confirming) return;
      confirming = true;
      const seq = ++confirmSeq, epoch = untrack(() => hub.epoch);
      void runs.refresh().then(() => {
        if (seq !== confirmSeq) return;
        confirming = false;
        if (!alive || untrack(() => hub.epoch) !== epoch || runs.refreshing || runs.error || runs.stale) return;
        borrowed = false; confirmed.set((n) => n + 1);
      });
      return;
    }
    untrack(() => {
      if (router.route.path !== '/runs/compare' || router.location.path !== '/runs/compare') return;
      dropped.set([...new Set([...dropped.peek(), ...missing])]);
      setIds(cur.filter((id) => known.has(id)));
    });
  });

  effect(() => {
    const cur = new Set(ids.get());
    for (const [id, ctrl] of retryCtrls) if (!cur.has(id)) (ctrl.abort(), retryCtrls.delete(id));
    untrack(() => {
      const e = pruneRecord(metricErrors.peek(), cur); if (e) metricErrors.set(e);
      const r = pruneRecord(retryingMetric.peek(), cur); if (r) retryingMetric.set(r);
    });
  });

  const refreshRunsAfter404 = () => { if (alive) runs.loading || runs.refreshing ? needRunsRefresh.set(true) : void runs.refresh(); };
  effect(() => {
    if (needRunsRefresh.get() && hub.mode !== 'connecting' && !runs.loading && !runs.refreshing) untrack(() => { needRunsRefresh.set(false); void runs.refresh(); });
  });

  const readAt = new WeakMap<object, { ids: string; byRun: Map<string, string | null> }>();
  const metrics = new Resource(async (s) => {
    const list = ids.get(), gen = ++metricsGen;
    abortRetries(); untrack(() => retryingMetric.set({}));
    const snapByRun = untrack(() => (runs.data ? new Map(chosen.get().map((r) => [r.id, runStamp(r)])) : null));
    const prev = untrack(() => metrics.data), prevByRun = prev ? readAt.get(prev)?.byRun : undefined;
    if (!list.length) {
      if (!s.aborted) untrack(() => metricErrors.set({}));
      const empty = new Map<string, RunMetrics>();
      readAt.set(empty, { ids: '', byRun: new Map() });
      return empty;
    }
    const settled = await Promise.allSettled(list.map((id) => readMetrics(id, s)));
    if (s.aborted) throw new DOMException('Aborted', 'AbortError');
    const read = new Map<string, RunMetrics>(), byRun = new Map<string, string | null>(), errs: Record<string, unknown> = {};
    let firstErr: unknown, failedCount = 0, saw404 = false;
    for (let i = 0; i < list.length; i++) {
      const id = list[i]!, res = settled[i]!, cached = prev?.get(id);
      if (res.status === 'fulfilled') {
        read.set(id, cached ? reuse(cached, res.value) : res.value);
        byRun.set(id, snapByRun?.get(id) ?? null);
      } else if (res.reason instanceof ApiError && res.reason.code === 'run_not_found') {
        if (snapByRun?.has(id)) (byRun.set(id, snapByRun.get(id)!), (saw404 = true));
      } else {
        failedCount++;
        if (firstErr === undefined) firstErr = res.reason;
        errs[id] = res.reason;
        if (cached) (read.set(id, cached), byRun.set(id, prevByRun?.get(id) ?? null));
      }
    }
    if (gen !== metricsGen) throw new DOMException('Aborted', 'AbortError');
    if (saw404) untrack(refreshRunsAfter404);
    if (failedCount > 0 && read.size === 0) { untrack(() => metricErrors.set({})); throw firstErr; }
    untrack(() => metricErrors.set(errs));
    readAt.set(read, { ids: list.join(','), byRun });
    return read;
  });

  const failedRuns = computed(() => chosen.get().filter((r) => metricErrors.get()[r.id] !== undefined));
  const hasMetricErrors = computed(() => failedRuns.get().length > 0);
  const failedWithCache = computed(() => failedRuns.get().some((r) => !!metrics.data?.has(r.id)));

  async function fetchRunMetrics(id: string) {
    if (!alive || retryingMetric.peek()[id] || metrics.loading || metrics.refreshing) return;
    const epoch = hub.epoch, gen = metricsGen;
    const stamp = untrack(() => { const r = runs.data?.find((x) => x.id === id); return r ? runStamp(r) : null; });
    retryCtrls.get(id)?.abort();
    const ctrl = new AbortController();
    retryCtrls.set(id, ctrl);
    retryingMetric.set({ ...retryingMetric.peek(), [id]: true });
    const staleCall = () => !alive || ctrl.signal.aborted || hub.epoch !== epoch || gen !== metricsGen || !ids.peek().includes(id);
    try {
      const m = await readMetrics(id, ctrl.signal);
      if (staleCall()) return;
      const prev = metrics.data, next = new Map(prev ?? []), cached = prev?.get(id);
      next.set(id, cached ? reuse(cached, m) : m);
      const nextByRun = new Map((prev ? readAt.get(prev)?.byRun : undefined) ?? []);
      nextByRun.set(id, stamp);
      readAt.set(next, { ids: ids.peek().join(','), byRun: nextByRun });
      const nextErrs = dropKey(metricErrors, id);
      metrics.error = undefined;
      if (Object.keys(nextErrs).length === 0) metrics.stale = undefined;
      metrics.set(next);
    } catch (err) {
      if (staleCall()) return;
      if (err instanceof ApiError && err.code === 'run_not_found') {
        if (stamp !== null && metrics.data) readAt.get(metrics.data)?.byRun.set(id, stamp);
        dropKey(metricErrors, id);
        return refreshRunsAfter404();
      }
      metricErrors.set({ ...metricErrors.peek(), [id]: err });
    } finally {
      if (retryCtrls.get(id) === ctrl) { retryCtrls.delete(id); if (alive) dropKey(retryingMetric, id); }
    }
  }

  const phoneQuery = new MediaQuery(media.phone, false), narrow = () => phoneQuery.current, cursor = signal<number | null>(null);
  const runCaughtUp = (r: Run, read: Map<string, RunMetrics>) =>
    (read.get(r.id)?.epochs.at(-1)?.epoch ?? 0) >= (r.status === 'failed' ? r.epoch : epochsDone(r.status, r.epoch));
  const runSynced = (r: Run, read: Map<string, RunMetrics>, byRun: Map<string, string | null> | undefined) =>
    metricErrors.get()[r.id] === undefined && !isActiveStatus(r.status) && ((byRun?.get(r.id) === runStamp(r)) || (byRun?.get(r.id) === null && runCaughtUp(r, read)));

  const needsPoll = computed(() => {
    if (!runs.data) return false;
    if (runs.stale !== undefined) return true;
    const cur = chosen.get();
    if (!cur.length) return false;
    if (cur.some((r) => isActiveStatus(r.status))) return true;
    if (metrics.loading || metrics.error !== undefined) return false;
    if (metrics.stale !== undefined || hasMetricErrors.get()) return true;
    const read = metrics.data, asked = read ? readAt.get(read) : undefined;
    return !!(read && asked && asked.ids === ids.get().join(',') && !cur.every((r) => runSynced(r, read, asked.byRun)));
  });

  effect(() => {
    if (!needsPoll.get()) return;
    return pollTogether(COMPARE_POLL_MS, () => {
      if (document.visibilityState === 'visible' && hub.mode !== 'connecting' && !untrack(() => runs.loading || runs.refreshing)) void runs.refresh();
    });
  });
  effect(() => {
    const onVisible = () => {
      if (document.visibilityState === 'visible' && hub.mode !== 'connecting' && ids.peek().length && !untrack(() => !runs.data || runs.loading || runs.refreshing || needsPoll.peek())) void runs.refresh();
    };
    document.addEventListener('visibilitychange', onVisible);
    return () => document.removeEventListener('visibilitychange', onVisible);
  });
  effect(() => {
    const stale = metrics.stale !== undefined, failed = Object.keys(metricErrors.get());
    if ((!stale && !failed.length) || hub.mode === 'connecting' || metrics.loading || metrics.refreshing || metrics.error !== undefined) return;
    const t = setTimeout(() => { if (stale) void metrics.refresh(); else for (const id of Object.keys(metricErrors.peek())) void fetchRunMetrics(id); }, COMPARE_POLL_MS);
    return () => clearTimeout(t);
  });
  effect(() => {
    const read = metrics.data;
    if (!read || !runs.data || metrics.loading || metrics.refreshing || metrics.stale !== undefined || metrics.error !== undefined) return;
    const asked = readAt.get(read);
    if (!asked || asked.ids !== ids.get().join(',')) return;
    const errs = metricErrors.get(), cur = chosen.get(); void moved.get();
    const behind = cur.filter((r) => errs[r.id] === undefined && asked.byRun.get(r.id) !== runStamp(r) && !(asked.byRun.get(r.id) === null && runCaughtUp(r, read))).map((r) => r.id);
    if (!behind.length) return;
    untrack(() => { if (!Object.keys(errs).length && behind.length === cur.length) void metrics.refresh(); else for (const id of behind) void fetchRunMetrics(id); });
  });

  const xChoice = signal<Axis | null>(null), reason = computed(() => axisReason(chosen.get()));
  const x = computed<Axis>(() => xChoice.get() ?? (reason.get() ? 'progress' : 'epoch'));
  const xAuto = computed(() => xChoice.get() === null && x.get() === 'progress');
  const progressWhy = computed(() => `Each run over % of its plan${xAuto.get() && reason.get() ? `; chosen because ${AXIS_REASON[reason.get()!]}` : ''}.`);
  const xQual = computed(() => (x.get() === 'progress' ? `by progress, % of planned epochs${xAuto.get() && reason.get() ? ` · ${AXIS_REASON[reason.get()!]}` : ''}` : 'by epoch'));
  const hint = signal<string | null>(null);

  let slotMemo: Record<string, number> = {};
  const slots = computed(() => {
    const cur = ids.get(), next: Record<string, number> = {};
    for (const id of cur) if (slotMemo[id] !== undefined) next[id] = slotMemo[id];
    for (const id of cur) { if (next[id] !== undefined) continue; let k = 0; while (Object.values(next).includes(k)) k++; next[id] = k; }
    return (slotMemo = next);
  });
  const slotOf = (id: string) => slots.get()[id] ?? Math.max(0, ids.get().indexOf(id));
  const color = (id: string) => `var(--chart-${RUN_SLOTS[slotOf(id)] ?? 1})`;
  const fill = (id: string) => `var(--chart-fill-${RUN_SLOTS[slotOf(id)] ?? 1})`;

  const metricId = signal<MetricId>('m95'), metricDef = computed(() => METRICS.find((m) => m.id === metricId.get())!), emptyEpochs: readonly Epoch[] = [];
  const series = computed(() => {
    const def = metricDef.get(), axis = x.get(), data = metrics.data, activeIds = new Set<string>();
    const out = chosen.get().map((r): Series => {
      activeIds.add(r.id);
      const eps = data?.get(r.id)?.epochs ?? emptyEpochs, denom = axis === 'progress' ? runLength(r) : 0;
      let cached = seriesCache.get(r.id);
      if (!cached || cached.epochs !== eps || cached.axis !== axis || cached.metric !== def.id || cached.denom !== denom) {
        const points = eps.map((e) => ({ x: runX(e.epoch, r, axis), y: def.f(e) }));
        cached = cached && samePts(cached.points, points)
          ? { epochs: eps, axis, metric: def.id, denom, points: cached.points, rev: cached.rev }
          : { epochs: eps, axis, metric: def.id, denom, points, rev: ++seriesRev };
        seriesCache.set(r.id, cached);
      }
      const mark = runEnd(r.status);
      const held = mark === 'live' && (runsStale.get() || workerSilent(r)
        || metrics.stale !== undefined || metrics.error !== undefined || metricErrors.get()[r.id] !== undefined);
      return { id: r.id, label: r.name, color: color(r.id), pattern: SLOT_PATTERN[slotOf(r.id)], end: held ? undefined : mark ?? undefined, points: cached.points, rev: cached.rev };
    });
    for (const id of seriesCache.keys()) if (!activeIds.has(id)) seriesCache.delete(id);
    return out;
  });
  const seriesById = computed(() => new Map<string, Series>(series.get().map((s) => [s.id, s])));
  const endOf = (id: string) => seriesById.get().get(id)?.end;
  const extent = computed(
    (): [number, number] | null => {
      let lo = Infinity, hi = -Infinity;
      for (const s of series.get()) for (const p of s.points) if (Number.isFinite(p.y)) { if (p.y < lo) lo = p.y; if (p.y > hi) hi = p.y; }
      return Number.isFinite(lo) ? [lo, hi] : null;
    },
    { equals: (a, b) => a === b || (!!a && !!b && a[0] === b[0] && a[1] === b[1]) },
  );
  const zoomed = computed(() => !!metricDef.get().unit && !!extent.get() && unitTop(extent.get()![1]) < UNIT_ZOOM_BELOW);
  const plotPx = computed(() => (narrow() ? 210 : 360));
  const yChoice = signal<YAxis | null>(null), yAxis = computed<YAxis>(() => yChoice.get() ?? (narrow() && x.get() === 'progress' ? 'zero' : 'fit'));
  const setY = (v: YAxis) => yChoice.set(v);
  const fitInputs = computed(() => {
    const all = series.get();
    return { ys: all.flatMap((s) => s.points.map((p) => p.y)), ends: all.map((s) => s.points.at(-1)?.y ?? NaN) };
  });
  const fit = computed(() => {
    const e = extent.get();
    if (!e) return undefined;
    if (!metricDef.get().unit) return niceDomain(yAxis.get() === 'zero' ? Math.min(0, e[0]) : e[0], e[1]);
    if (yAxis.get() !== 'fit') return unitDomain(narrow() ? e[1] : withLabelRow(e[1], plotPx.get()), plotPx.get());
    const { ys, ends } = fitInputs.get();
    return unitFitDomain(ys, ends, e[1], plotPx.get(), !narrow());
  });
  const floorNote = computed(() => fitFloorNote(fit.get(), metricDef.get().unit ? 2 : 0));
  const yCaption = computed(() => [zoomed.get() ? UNIT_ZOOM_NOTE : '', narrow() && floorNote.get() ? floorNote.get() : ''].filter(Boolean).join(' · ') || undefined);
  const height = computed(() => plotPx.get() + (yCaption.get() ? 24 : 8) + 22);

  function valueOf(id: string): number | null {
    const pts = seriesById.get().get(id)?.points ?? [], first = pts[0], last = pts[pts.length - 1];
    if (!first || !last) return null;
    const c = cursor.get();
    if (c === null) return last.y;
    const tol = pts.length > 1 ? (last.x - first.x) / (pts.length - 1) / 2 : 0.5;
    return c < first.x - tol || c > last.x + tol ? null : (pts[nearest(pts, c)]?.y ?? null);
  }

  const hovered = signal<string | null>(null), pinned = signal<string | null>(null);
  const highlight = computed(() => [hovered.get(), pinned.get()].find((v) => v !== null && ids.get().includes(v)) ?? null);
  const lastEps = computed(() => new Set(chosen.get().map((r) => metrics.data?.get(r.id)?.epochs.at(-1)?.epoch ?? null)));
  const readoutAt = computed(() => {
    const c = cursor.get(), m = metricId.get();
    let head: string;
    if (c === null) {
      const eps = lastEps.get(), [only] = eps;
      head = eps.size === 1 && only != null ? `Latest · ep ${only}` : "Latest · each run's last epoch";
    } else head = x.get() === 'epoch' ? `Epoch ${Math.round(c)}` : `${Math.round(c)}% through`;
    return head + (m === 'prec' || m === 'rec' ? ' · at best-F1 conf' : '');
  });
  const xDomain = computed<[number, number]>(() => (x.get() === 'epoch' ? [0, Math.max(1, ...chosen.get().map((r) => r.epochs))] : [0, 100]), { equals: (a, b) => a[0] === b[0] && a[1] === b[1] });
  const sameData = computed(() => new Set(chosen.get().map((r) => r.config.dataset_id)).size <= 1);
  const startOf = (r: Run) => startFrom(r.config.weights, models.data);
  const setX = (v: Axis) => xChoice.set(v), xBind = { get: () => x.get(), set: setX };
  let prevAxis = untrack(() => x.get());
  effect(() => { if (x.get() !== prevAxis) ((prevAxis = x.get()), untrack(() => cursor.set(null))); });

  const showSame = signal(false), managing = signal(false), allRuns = signal(false), otherAt = signal(0), baselineId = signal<string | null>(null);
  effect(() => { if (!narrow() || ids.get().length === 0) untrack(() => managing.set(false)); });
  effect(() => {
    const cur = ids.get();
    untrack(() => { for (const sig of [baselineId, pinned, hovered]) { const v = sig.get(); if (v !== null && !cur.includes(v)) sig.set(null); } });
  });
  const candidates = computed(() => (runs.data ?? []).filter((r) => !ids.get().includes(r.id) && r.status !== 'queued'));

  return {
    ids, setIds, runs, runsStale, datasets, metrics, chosen, dropped, metricErrors, retryingMetric, failedRuns, failedWithCache,
    fetchRunMetrics, narrow, cursor, hint, x, progressWhy, xQual, slotOf, fill, metricId, metricDef, series, fit,
    floorNote, yCaption, yAxis, setY, height, valueOf, hovered, pinned, highlight, readoutAt, xDomain, sameData,
    startOf, endOf, setX, xBind, showSame, managing, allRuns, otherAt, baselineId, candidates,
  };
}
