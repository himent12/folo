// Reactive state, polling, per-run metrics recovery, and chart derivation for Compare runs (`../RunCompare.tsx`).
import { computed, effect, MediaQuery, onCleanup, signal, untrack } from 'fw';
import { ApiError, hub } from '$lib/api/index';
import { Resource } from '$lib/api/resource';
import { pollTogether, reuse } from '$lib/api/share';
import type { Epoch, Run, RunMetrics } from '$lib/api/types';
import { fitFloorNote, niceDomain, unitDomain, unitFitDomain, unitTop, UNIT_ZOOM_BELOW, UNIT_ZOOM_NOTE, withLabelRow } from '$lib/charts/domain';
import { nearest, type Pt } from '$lib/charts/downsample';
import type { Series } from '$lib/charts/LineChart';
import { axisReason, AXIS_REASON, runEnd, runLength, runX } from '$lib/charts/runAxis';
import { media } from '$lib/design/tokens';
import { router } from '$lib/router';
import { watched } from '$lib/shell/runList';
import { epochsDone } from '../run/readings';
import { COMPARE_POLL_MS, isActiveStatus, MAX, METRICS, RUN_SLOTS, SLOT_PATTERN, startFrom, type Axis, type MetricId, type YAxis } from './config';

function pruneRecord<T>(rec: Record<string, T>, keep: ReadonlySet<string>): Record<string, T> | null {
  const keys = Object.keys(rec);
  if (!keys.some((k) => !keep.has(k))) return null;
  const next: Record<string, T> = {};
  for (const k of keys) if (keep.has(k)) next[k] = rec[k]!;
  return next;
}

export function compareState() {
  const ids = computed(() => [...new Set((router.route.query.get('ids') ?? '').split(',').filter(Boolean))].slice(0, MAX), {
    equals: (a, b) => a.length === b.length && a.every((v, i) => v === b[i]),
  });

  function setIds(next: string[]) {
    if (router.location.path !== '/runs/compare') return;
    router.go(`/runs/compare${next.length ? `?ids=${next.join(',')}` : ''}`, { replace: true });
  }

  let borrowed = false;
  let confirming = false;
  let confirmSeq = 0;
  const confirmed = signal(0);
  const runs = new Resource((s) => hub.api.runs(s), {
    startFrom: () => {
      const src = watched.source;
      if (src) borrowed = true;
      return src;
    },
  });
  const datasets = new Resource((s) => hub.api.datasets(s));
  const models = new Resource((s) => hub.api.models(s));
  const runById = computed(() => new Map<string, Run>((runs.data ?? []).map((r) => [r.id, r])));
  const chosen = computed(() => ids.get().map((id) => runById.get().get(id)).filter((r): r is Run => !!r));
  const runStamp = (r: Run) => `${r.status}:${r.epoch}`;
  const moved = computed(() => chosen.get().map((r) => `${r.id}:${runStamp(r)}`).join(','));

  const dropped = signal<string[]>([]);
  const metricErrors = signal<Record<string, unknown>>({});
  const retryingMetric = signal<Record<string, boolean>>({});
  const needRunsRefresh = signal(false);
  const retryCtrls = new Map<string, AbortController>();
  const seriesCache = new Map<string, { epochs: readonly Epoch[]; axis: Axis; metric: MetricId; denom: number; points: Pt[]; rev: number }>();
  let seriesRev = 0;
  let metricsGen = 0;
  let alive = true;
  const abortRetries = () => {
    for (const c of retryCtrls.values()) c.abort();
    retryCtrls.clear();
  };
  onCleanup(() => {
    alive = false;
    abortRetries();
  });

  let prevEpoch = untrack(() => hub.epoch);
  effect(() => {
    if (hub.epoch === prevEpoch) return;
    prevEpoch = hub.epoch;
    borrowed = false;
    confirming = false;
    confirmSeq++;
    abortRetries();
    seriesCache.clear();
    untrack(() => {
      dropped.set([]);
      metricErrors.set({});
      retryingMetric.set({});
      needRunsRefresh.set(false);
    });
  });

  // Reconcile `?ids=` against the loaded run list (confirming borrowed lists with a fresh read first).
  effect(() => {
    const list = runs.data;
    void confirmed.get();
    if (!list) return;
    const cur = ids.get();
    if (!cur.length) return;
    const known = new Set(list.map((r) => r.id));
    const missing = cur.filter((id) => !known.has(id));
    if (!missing.length) return;
    if (borrowed) {
      if (runs.refreshing || runs.error || runs.stale || confirming) return;
      confirming = true;
      const seq = ++confirmSeq;
      const epoch = untrack(() => hub.epoch);
      void runs.refresh().then(() => {
        if (seq !== confirmSeq) return;
        confirming = false;
        if (!alive || untrack(() => hub.epoch) !== epoch || runs.refreshing || runs.error || runs.stale) return;
        borrowed = false;
        confirmed.set((n) => n + 1);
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
    for (const [id, ctrl] of retryCtrls) {
      if (!cur.has(id)) {
        ctrl.abort();
        retryCtrls.delete(id);
      }
    }
    untrack(() => {
      const nextErrs = pruneRecord(metricErrors.peek(), cur);
      if (nextErrs) metricErrors.set(nextErrs);
      const nextRetry = pruneRecord(retryingMetric.peek(), cur);
      if (nextRetry) retryingMetric.set(nextRetry);
    });
  });

  function refreshRunsAfter404() {
    if (!alive) return;
    if (runs.loading || runs.refreshing) needRunsRefresh.set(true);
    else void runs.refresh();
  }
  effect(() => {
    if (!needRunsRefresh.get() || hub.mode === 'connecting' || runs.loading || runs.refreshing) return;
    untrack(() => {
      needRunsRefresh.set(false);
      void runs.refresh();
    });
  });

  const readAt = new WeakMap<object, { ids: string; byRun: Map<string, string | null> }>();
  const metrics = new Resource(async (s) => {
    const list = ids.get();
    const gen = ++metricsGen;
    abortRetries();
    untrack(() => retryingMetric.set({}));
    const snapByRun = untrack(() => (runs.data ? new Map(chosen.get().map((r) => [r.id, runStamp(r)])) : null));
    const prev = untrack(() => metrics.data);
    const prevByRun = prev ? readAt.get(prev)?.byRun : undefined;
    if (!list.length) {
      if (!s.aborted) untrack(() => metricErrors.set({}));
      const empty = new Map<string, RunMetrics>();
      readAt.set(empty, { ids: '', byRun: new Map() });
      return empty;
    }
    const settled = await Promise.allSettled(list.map((id) => hub.api.runMetrics(id, s)));
    if (s.aborted) throw new DOMException('Aborted', 'AbortError');
    const read = new Map<string, RunMetrics>();
    const byRun = new Map<string, string | null>();
    const errs: Record<string, unknown> = {};
    let firstErr: unknown;
    let failedCount = 0;
    let saw404 = false;
    for (let i = 0; i < list.length; i++) {
      const id = list[i]!;
      const res = settled[i]!;
      if (res.status === 'fulfilled') {
        const cached = prev?.get(id);
        read.set(id, cached ? reuse(cached, res.value) : res.value);
        byRun.set(id, snapByRun ? (snapByRun.get(id) ?? null) : null);
      } else {
        const err = res.reason;
        if (err instanceof ApiError && err.code === 'run_not_found') {
          if (snapByRun?.has(id)) {
            byRun.set(id, snapByRun.get(id)!);
            saw404 = true;
          }
          continue;
        }
        failedCount++;
        if (firstErr === undefined) firstErr = err;
        errs[id] = err;
        const cached = prev?.get(id);
        if (cached) {
          read.set(id, cached);
          byRun.set(id, prevByRun?.get(id) ?? null);
        }
      }
    }
    if (gen !== metricsGen) throw new DOMException('Aborted', 'AbortError');
    if (saw404) untrack(() => refreshRunsAfter404());
    if (failedCount > 0 && read.size === 0) {
      untrack(() => metricErrors.set({}));
      throw firstErr;
    }
    untrack(() => metricErrors.set(errs));
    readAt.set(read, { ids: list.join(','), byRun });
    return read;
  });

  const failedRuns = computed(() => chosen.get().filter((r) => metricErrors.get()[r.id] !== undefined));
  const hasMetricErrors = computed(() => failedRuns.get().length > 0);
  const failedWithCache = computed(() => failedRuns.get().some((r) => !!metrics.data?.has(r.id)));

  async function fetchRunMetrics(id: string) {
    if (!alive || retryingMetric.peek()[id] || metrics.loading || metrics.refreshing) return;
    const epoch = hub.epoch;
    const gen = metricsGen;
    const stamp = untrack(() => {
      const r = runs.data?.find((x) => x.id === id);
      return r ? runStamp(r) : null;
    });
    retryCtrls.get(id)?.abort();
    const ctrl = new AbortController();
    retryCtrls.set(id, ctrl);
    retryingMetric.set({ ...retryingMetric.peek(), [id]: true });
    const staleCall = () => !alive || ctrl.signal.aborted || hub.epoch !== epoch || gen !== metricsGen || !ids.peek().includes(id);
    const dropErr = () => {
      const curErrs = metricErrors.peek();
      if (!(id in curErrs)) return curErrs;
      const nextErrs = { ...curErrs };
      delete nextErrs[id];
      metricErrors.set(nextErrs);
      return nextErrs;
    };
    try {
      const m = await hub.api.runMetrics(id, ctrl.signal);
      if (staleCall()) return;
      const prev = metrics.data;
      const next = new Map(prev ?? []);
      const cached = prev?.get(id);
      next.set(id, cached ? reuse(cached, m) : m);
      const nextByRun = new Map((prev ? readAt.get(prev)?.byRun : undefined) ?? []);
      nextByRun.set(id, stamp);
      readAt.set(next, { ids: ids.peek().join(','), byRun: nextByRun });
      const nextErrs = dropErr();
      metrics.error = undefined;
      if (Object.keys(nextErrs).length === 0) metrics.stale = undefined;
      metrics.set(next);
    } catch (err) {
      if (staleCall()) return;
      if (err instanceof ApiError && err.code === 'run_not_found') {
        if (stamp !== null && metrics.data) readAt.get(metrics.data)?.byRun.set(id, stamp);
        dropErr();
        refreshRunsAfter404();
        return;
      }
      metricErrors.set({ ...metricErrors.peek(), [id]: err });
    } finally {
      if (retryCtrls.get(id) === ctrl) {
        retryCtrls.delete(id);
        if (alive) {
          const nextRetrying = { ...retryingMetric.peek() };
          delete nextRetrying[id];
          retryingMetric.set(nextRetrying);
        }
      }
    }
  }

  const phoneQuery = new MediaQuery(media.phone, false);
  const narrow = () => phoneQuery.current;
  const cursor = signal<number | null>(null);

  const runCaughtUp = (r: Run, read: Map<string, RunMetrics>) =>
    (read.get(r.id)?.epochs.at(-1)?.epoch ?? 0) >= (r.status === 'failed' ? r.epoch : epochsDone(r.status, r.epoch));
  const runSynced = (r: Run, read: Map<string, RunMetrics>, byRun: Map<string, string | null> | undefined) => {
    if (metricErrors.get()[r.id] !== undefined || isActiveStatus(r.status)) return false;
    const stamp = byRun?.get(r.id);
    return stamp === runStamp(r) || (stamp === null && runCaughtUp(r, read));
  };

  const needsPoll = computed(() => {
    if (!runs.data) return false;
    if (runs.stale !== undefined) return true;
    const cur = chosen.get();
    if (!cur.length) return false;
    if (cur.some((r) => isActiveStatus(r.status))) return true;
    if (metrics.loading || metrics.error !== undefined) return false;
    if (metrics.stale !== undefined || hasMetricErrors.get()) return true;
    const read = metrics.data;
    const asked = read ? readAt.get(read) : undefined;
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
      if (document.visibilityState !== 'visible') return;
      if (hub.mode === 'connecting' || !ids.peek().length || untrack(() => !runs.data || runs.loading || runs.refreshing || needsPoll.peek())) return;
      void runs.refresh();
    };
    document.addEventListener('visibilitychange', onVisible);
    return () => document.removeEventListener('visibilitychange', onVisible);
  });

  effect(() => {
    const stale = metrics.stale !== undefined;
    const failed = Object.keys(metricErrors.get());
    if ((!stale && !failed.length) || hub.mode === 'connecting' || metrics.loading || metrics.refreshing || metrics.error !== undefined) return;
    const t = setTimeout(() => {
      if (stale) void metrics.refresh();
      else for (const id of Object.keys(metricErrors.peek())) void fetchRunMetrics(id);
    }, COMPARE_POLL_MS);
    return () => clearTimeout(t);
  });
  effect(() => {
    const read = metrics.data;
    if (!read || !runs.data || metrics.loading || metrics.refreshing || metrics.stale !== undefined || metrics.error !== undefined) return;
    const asked = readAt.get(read);
    if (!asked || asked.ids !== ids.get().join(',')) return;
    const errs = metricErrors.get();
    const cur = chosen.get();
    void moved.get();
    const behind = cur
      .filter((r) => {
        if (errs[r.id] !== undefined) return false;
        const stamp = asked.byRun.get(r.id);
        return stamp !== runStamp(r) && !(stamp === null && runCaughtUp(r, read));
      })
      .map((r) => r.id);
    if (!behind.length) return;
    untrack(() => {
      if (!Object.keys(errs).length && behind.length === cur.length) void metrics.refresh();
      else for (const id of behind) void fetchRunMetrics(id);
    });
  });

  const xChoice = signal<Axis | null>(null);
  const reason = computed(() => axisReason(chosen.get()));
  const x = computed<Axis>(() => xChoice.get() ?? (reason.get() ? 'progress' : 'epoch'));
  const xAuto = computed(() => xChoice.get() === null && x.get() === 'progress');
  const progressWhy = computed(() => `Each run over % of its plan${xAuto.get() && reason.get() ? `; chosen because ${AXIS_REASON[reason.get()!]}` : ''}.`);
  const xQual = computed(() => (x.get() === 'progress' ? `by progress, % of planned epochs${xAuto.get() && reason.get() ? ` · ${AXIS_REASON[reason.get()!]}` : ''}` : 'by epoch'));
  const hint = signal<string | null>(null);

  let slotMemo: Record<string, number> = {};
  const slots = computed(() => {
    const cur = ids.get();
    const next: Record<string, number> = {};
    for (const id of cur) if (slotMemo[id] !== undefined) next[id] = slotMemo[id];
    for (const id of cur) {
      if (next[id] !== undefined) continue;
      let k = 0;
      while (Object.values(next).includes(k)) k++;
      next[id] = k;
    }
    slotMemo = next;
    return next;
  });
  const slotOf = (id: string) => slots.get()[id] ?? Math.max(0, ids.get().indexOf(id));
  const color = (id: string) => `var(--chart-${RUN_SLOTS[slotOf(id)] ?? 1})`;
  const fill = (id: string) => `var(--chart-fill-${RUN_SLOTS[slotOf(id)] ?? 1})`;

  const metricId = signal<MetricId>('m95');
  const metricDef = computed(() => METRICS.find((m) => m.id === metricId.get())!);
  const emptyEpochs: readonly Epoch[] = [];
  const samePts = (a: readonly Pt[], b: readonly Pt[]) => a.length === b.length && a.every((p, i) => Object.is(p.x, b[i]!.x) && Object.is(p.y, b[i]!.y));

  const series = computed(() => {
    const def = metricDef.get();
    const axis = x.get();
    const data = metrics.data;
    const activeIds = new Set<string>();
    const out = chosen.get().map((r): Series => {
      activeIds.add(r.id);
      const eps = data?.get(r.id)?.epochs ?? emptyEpochs;
      const denom = axis === 'progress' ? runLength(r) : 0;
      let cached = seriesCache.get(r.id);
      if (!cached || cached.epochs !== eps || cached.axis !== axis || cached.metric !== def.id || cached.denom !== denom) {
        const points = eps.map((e) => ({ x: runX(e.epoch, r, axis), y: def.f(e) }));
        cached = cached && samePts(cached.points, points)
          ? { epochs: eps, axis, metric: def.id, denom, points: cached.points, rev: cached.rev }
          : { epochs: eps, axis, metric: def.id, denom, points, rev: ++seriesRev };
        seriesCache.set(r.id, cached);
      }
      return {
        id: r.id,
        label: r.name,
        color: color(r.id),
        pattern: SLOT_PATTERN[slotOf(r.id)],
        end: runEnd(r.status) ?? undefined,
        points: cached.points,
        rev: cached.rev,
      };
    });
    for (const id of seriesCache.keys()) if (!activeIds.has(id)) seriesCache.delete(id);
    return out;
  });
  const seriesById = computed(() => new Map<string, Series>(series.get().map((s) => [s.id, s])));
  const extent = computed(
    (): [number, number] | null => {
      let lo = Infinity;
      let hi = -Infinity;
      for (const s of series.get()) {
        for (const p of s.points) {
          if (!Number.isFinite(p.y)) continue;
          if (p.y < lo) lo = p.y;
          if (p.y > hi) hi = p.y;
        }
      }
      return Number.isFinite(lo) ? [lo, hi] : null;
    },
    { equals: (a, b) => a === b || (!!a && !!b && a[0] === b[0] && a[1] === b[1]) },
  );
  const zoomed = computed(() => !!metricDef.get().unit && !!extent.get() && unitTop(extent.get()![1]) < UNIT_ZOOM_BELOW);
  const plotPx = computed(() => (narrow() ? 210 : 360));
  const yChoice = signal<YAxis | null>(null);
  const yAxis = computed<YAxis>(() => yChoice.get() ?? (narrow() && x.get() === 'progress' ? 'zero' : 'fit'));
  const setY = (v: YAxis) => yChoice.set(v);
  const ys = computed(() => series.get().flatMap((s) => s.points.map((p) => p.y)));
  const lastYs = computed(() => series.get().map((s) => s.points.at(-1)?.y ?? NaN));
  const fit = computed(() => {
    const e = extent.get();
    if (!e) return undefined;
    if (!metricDef.get().unit) return niceDomain(yAxis.get() === 'zero' ? Math.min(0, e[0]) : e[0], e[1]);
    if (yAxis.get() === 'fit') return unitFitDomain(ys.get(), lastYs.get(), e[1], plotPx.get(), !narrow());
    return unitDomain(narrow() ? e[1] : withLabelRow(e[1], plotPx.get()), plotPx.get());
  });
  const floorNote = computed(() => fitFloorNote(fit.get(), metricDef.get().unit ? 2 : 0));
  const yCaption = computed(() => [zoomed.get() ? UNIT_ZOOM_NOTE : '', narrow() && floorNote.get() ? floorNote.get() : ''].filter(Boolean).join(' · ') || undefined);
  const height = computed(() => plotPx.get() + (yCaption.get() ? 24 : 8) + 22);

  function valueOf(id: string): number | null {
    const pts = seriesById.get().get(id)?.points ?? [];
    const first = pts[0];
    const last = pts[pts.length - 1];
    if (!first || !last) return null;
    const c = cursor.get();
    if (c === null) return last.y;
    const tol = pts.length > 1 ? (last.x - first.x) / (pts.length - 1) / 2 : 0.5;
    return c < first.x - tol || c > last.x + tol ? null : (pts[nearest(pts, c)]?.y ?? null);
  }

  const hovered = signal<string | null>(null);
  const pinned = signal<string | null>(null);
  const highlight = computed(() => [hovered.get(), pinned.get()].find((v) => v !== null && ids.get().includes(v)) ?? null);
  const lastEps = computed(() => new Set(chosen.get().map((r) => metrics.data?.get(r.id)?.epochs.at(-1)?.epoch ?? null)));
  const latestNote = computed(() => {
    const [only] = lastEps.get();
    return lastEps.get().size === 1 && only != null ? `Latest · ep ${only}` : "Latest · each run's last epoch";
  });
  const readoutAt = computed(() => {
    const c = cursor.get();
    const m = metricId.get();
    return (c === null ? latestNote.get() : x.get() === 'epoch' ? `Epoch ${Math.round(c)}` : `${Math.round(c)}% through`) + (m === 'prec' || m === 'rec' ? ' · at best-F1 conf' : '');
  });
  const xDomain = computed<[number, number]>(() => (x.get() === 'epoch' ? [0, Math.max(1, ...chosen.get().map((r) => r.epochs))] : [0, 100]), {
    equals: (a, b) => a[0] === b[0] && a[1] === b[1],
  });

  const sameData = computed(() => new Set(chosen.get().map((r) => r.config.dataset_id)).size <= 1);
  const startOf = (r: Run) => startFrom(r.config.weights, models.data);
  const setX = (v: Axis) => xChoice.set(v);
  const xBind = { get: () => x.get(), set: setX };
  let prevAxis = untrack(() => x.get());
  effect(() => {
    if (x.get() === prevAxis) return;
    prevAxis = x.get();
    untrack(() => cursor.set(null));
  });

  const showSame = signal(false);
  const managing = signal(false);
  effect(() => { if (!narrow() || ids.get().length === 0) untrack(() => managing.set(false)); });
  const allRuns = signal(false);
  const otherAt = signal(0);
  const baselineId = signal<string | null>(null);
  effect(() => {
    const cur = ids.get();
    untrack(() => {
      for (const sig of [baselineId, pinned, hovered]) {
        const v = sig.get();
        if (v !== null && !cur.includes(v)) sig.set(null);
      }
    });
  });

  const candidates = computed(() => (runs.data ?? []).filter((r) => !ids.get().includes(r.id) && r.status !== 'queued'));

  return {
    ids, setIds, runs, datasets, metrics, chosen, dropped, metricErrors, retryingMetric, failedRuns, failedWithCache,
    fetchRunMetrics, narrow, cursor, hint, x, progressWhy, xQual, slotOf, fill, metricId, metricDef, series, fit,
    floorNote, yCaption, yAxis, setY, height, valueOf, hovered, pinned, highlight, readoutAt, xDomain, sameData,
    startOf, setX, xBind, showSame, managing, allRuns, otherAt, baselineId, candidates,
  };
}
