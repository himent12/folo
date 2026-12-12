// Reactive state, bounded parallel result loader, and derived chart/table datasets for BenchCompare.
import { computed, effect, onCleanup, ReactiveMap, signal, untrack } from 'fw';
import { hub } from '$lib/api/index';
import type { BenchEntry, BenchResult } from '$lib/api/types';
import { AXES, AXIS_NAME, isEntryActive } from '$lib/bench/rules';
import type { XYSeries } from '$lib/charts/xy';
import { metric, num } from '$lib/format';
import { router } from '$lib/router';
import { setCrumbs } from '$lib/shell/crumbs';
import { assignSlots, bestAsPrinted, classRows, COMPARE_MAX, compareIds, compareShown, conditionRows, dotDomain, finished, intervalDomain, labelTradeoff, SLOT_PATTERN, SLOTS, stale } from '../charts';
import { useBenchLive } from '../dialogForm';
import { compareCaveats, intervalsVerdict, scoreText } from '../words';
import type { DotKey } from './SideBySide';

const SHAPES = ['circle', 'square', 'diamond', 'triangle'] as const;
export const CLS_SHOWN = 12;

export interface Row { key: string; label: string; values: (number | null)[]; fmt: (v: number) => string; d: number; }

class BenchResults {
  #results = new ReactiveMap<string, BenchResult>();
  #errors = new ReactiveMap<string, unknown>();
  #asked = new Set<string>();
  #again = signal(0);
  #gen = 0;
  #ctx: string | null = null;

  constructor(benchId: () => string | null, entries: () => readonly BenchEntry[]) {
    onCleanup(() => { this.#gen++; });
    effect(() => {
      const id = benchId(), ctx = `${hub.epoch}:${id ?? ''}`;
      if (this.#ctx !== null && ctx !== this.#ctx) {
        this.#gen++;
        untrack(() => { this.#asked.clear(); this.#results.clear(); this.#errors.clear(); });
      }
      this.#ctx = ctx;
      const want = entries().filter(finished);
      if (!id || hub.mode === 'connecting') return;
      void this.#again.get();
      const api = hub.api, myGen = this.#gen;
      untrack(() => {
        const todo = want.filter((e) => !this.#asked.has(e.id));
        for (const e of todo) this.#asked.add(e.id);
        let next = 0;
        const worker = async () => {
          for (let e = todo[next++]; e; e = todo[next++]) {
            try {
              const res = await api.benchResult(id, e.id);
              if (myGen !== this.#gen) return;
              this.#results.set(e.id, res); this.#errors.delete(e.id);
            } catch (err) {
              if (myGen !== this.#gen) return;
              this.#errors.set(e.id, err);
            }
          }
        };
        for (let k = 0; k < Math.min(4, todo.length); k++) void worker();
      });
    });
  }
  get = (entryId: string) => this.#results.get(entryId);
  error = (entryId: string) => this.#errors.get(entryId);
  retry() {
    for (const id of this.#errors.keys()) this.#asked.delete(id);
    this.#errors.clear(); this.#again.set((n) => n + 1);
  }
}

/** Disambiguates duplicate entry names in a comparison using version, score, or entry ID. */
export function entryLabels(shown: readonly BenchEntry[], old: readonly boolean[]): Map<string, string> {
  const nameCounts = new Map<string, number>();
  for (const e of shown) nameCounts.set(e.name, (nameCounts.get(e.name) ?? 0) + 1);
  const draft = shown.map((e, i) => {
    if ((nameCounts.get(e.name) ?? 0) <= 1) return { id: e.id, label: e.name };
    const parts = [old[i] ? 'earlier version' : null, e.score ? `score ${scoreText(e.score.total)}` : null].filter(Boolean);
    return { id: e.id, label: parts.length ? `${e.name} · ${parts.join(' · ')}` : `${e.name} · ${e.id}` };
  });
  const labelCounts = new Map<string, number>();
  for (const d of draft) labelCounts.set(d.label, (labelCounts.get(d.label) ?? 0) + 1);
  return new Map(draft.map((d) => [d.id, (labelCounts.get(d.label) ?? 0) > 1 ? `${d.label} (${d.id})` : d.label]));
}

/** Reactive state, URL sync, and derived chart/table datasets for the BenchCompare screen. */
export function compareState() {
  const id = computed(() => router.route.params.id ?? '');
  const ids = computed(() => compareIds(router.route.query));
  const { live, unsupported, whenBench } = useBenchLive(() => id.get());
  const catalog = whenBench((s) => hub.api.benchCatalog(s));
  const bench = () => live.bench;
  const picked = computed(() => { const all = compareShown(ids.get(), live.entries); return { shown: all.shown.slice(0, COMPARE_MAX), missing: all.missing }; });
  const shown = computed(() => picked.get().shown);
  const pending = computed(() => {
    const room = Math.max(0, COMPARE_MAX - shown.get().length);
    if (!room) return [];
    const byId = new Map(live.entries.map((e) => [e.id, e]));
    return picked.get().missing.map((eid) => byId.get(eid)).filter((e): e is BenchEntry => !!e && isEntryActive(e)).slice(0, room);
  });
  const canAdd = computed(() => shown.get().length + pending.get().length < COMPARE_MAX);
  const dropped = signal<string[]>([]);
  const missingCount = computed(() => new Set([...dropped.get(), ...picked.get().missing]).size);

  let prevCtx = untrack(() => `${hub.epoch}:${id.get()}`), lastIdsKey = untrack(() => ids.get().join(',')), prunedKey: string | null = null;
  onCleanup(router.onEntry(() => { prunedKey = null; untrack(() => dropped.set([])); }));
  effect(() => {
    const ctx = `${hub.epoch}:${id.get()}`, key = ids.get().join(',');
    if (ctx !== prevCtx) { prevCtx = ctx; lastIdsKey = key; prunedKey = null; untrack(() => dropped.set([])); return; }
    if (key !== lastIdsKey) { lastIdsKey = key; const wasPruned = key === prunedKey; prunedKey = null; if (!wasPruned) untrack(() => dropped.set([])); }
  });
  effect(() => {
    const b = bench();
    if (live.loading || live.error || !b || b.id !== id.get() || !picked.get().missing.length) return;
    const activeIds = new Set(live.entries.filter(isEntryActive).map((e) => e.id));
    const unavailable = picked.get().missing.filter((eid) => !activeIds.has(eid));
    if (!unavailable.length) return;
    const dropSet = new Set(unavailable);
    untrack(() => {
      if (router.route.name !== 'bench-compare' || router.location.name !== 'bench-compare' || router.location.params.id !== id.peek()) return;
      const keep = ids.peek().filter((eid) => !dropSet.has(eid));
      prunedKey = keep.join(',');
      dropped.set([...new Set([...dropped.peek(), ...unavailable])]);
      setIds(keep);
    });
  });

  const results = new BenchResults(() => id.get() || null, () => shown.get());
  effect(() => setCrumbs({ label: 'Benchmarks', path: '/benchmarks' }, { label: bench()?.name ?? id.get(), path: `/benchmarks/${id.get()}` }, { label: 'Compare entries' }));

  function setIds(next: string[]) {
    if (router.location.name !== 'bench-compare' || router.location.params.id !== id.peek()) return;
    router.go(`/benchmarks/${encodeURIComponent(id.peek())}/compare${next.length ? `?entries=${next.map(encodeURIComponent).join(',')}` : ''}`, { replace: true });
  }
  const candidates = computed(() => { const now = new Set(shown.get().map((e) => e.id)); return live.entries.filter((e) => finished(e) && !now.has(e.id)); });
  const old = computed(() => shown.get().map((e) => !!bench() && stale(e, bench()!.fingerprint)));
  const labels = computed(() => entryLabels(shown.get(), old.get()));
  const labelOf = (e: BenchEntry) => labels.get().get(e.id) ?? e.name;

  let lastSlots: Record<string, number> = {};
  const slots = computed(() => (lastSlots = assignSlots(shown.get().map((e) => e.id), lastSlots)));
  const slotOf = (eid: string) => slots.get()[eid] ?? Math.max(0, shown.get().findIndex((e) => e.id === eid));
  const color = (eid: string) => `var(--chart-${SLOTS[slotOf(eid)] ?? 1})`;
  const fill = (eid: string) => `var(--chart-fill-${SLOTS[slotOf(eid)] ?? 1})`;
  const keys = computed<DotKey[]>(() => shown.get().map((e) => ({ id: e.id, name: labelOf(e), color: color(e.id), shape: SHAPES[slotOf(e.id)] ?? 'circle' })));

  const hovered = signal<string | null>(null), pinned = signal<string | null>(null);
  effect(() => {
    const cur = shown.get();
    if (pinned.peek() !== null && !cur.some((e) => e.id === pinned.peek())) pinned.set(null);
    if (hovered.peek() !== null && !cur.some((e) => e.id === hovered.peek())) hovered.set(null);
  });
  const highlight = computed(() => [hovered.get(), pinned.get()].find((x) => x !== null && shown.get().some((e) => e.id === x)) ?? null);

  const res = computed(() => shown.get().map((e) => results.get(e.id)));
  const loaded = computed(() => shown.get().length > 0 && res.get().every(Boolean));
  const canCompare = computed(() => shown.get().length >= 2);
  const exportReady = computed(() => !!bench() && canCompare.get() && loaded.get() && !catalog.loading);
  const failedResult = computed(() => shown.get().map((e) => ({ e, err: results.error(e.id) })).find((x) => x.err !== undefined));
  const caveats = computed(() => (bench() ? compareCaveats(shown.get(), bench()!) : []));
  const nameOf = (cid: string) => catalog.data?.conditions.find((c) => c.id === cid)?.name ?? cid;

  const rows = computed<Row[]>(() => {
    const s = shown.get();
    return [
      { key: 'score', label: 'Score', values: s.map((e) => e.score!.total), fmt: scoreText, d: 1 },
      ...AXES.map((a, k) => ({ key: a, label: a === 'accuracy' ? 'Accuracy · mAP50-95' : AXIS_NAME[a], values: s.map((e) => e.score!.axes[k]?.value ?? null), fmt: (v: number) => (a === 'accuracy' ? metric(v) : num(v, 2)), d: a === 'accuracy' ? 3 : 2 })),
    ];
  });
  const best = (key: string, values: (number | null)[], d: number) => {
    const o = old.get(), entries = shown.get(), accuracy = key === 'accuracy';
    const eligible = values.map((v, i) => o[i] || (accuracy && !entries[i]?.scored) ? null : v);
    return bestAsPrinted(eligible, d, accuracy ? entries.map((e) => e.ci95) : null);
  };
  const pendingIds = () => pending.peek().map((e) => e.id);
  const makeBaseline = (eid: string) => setIds([eid, ...shown.peek().map((e) => e.id).filter((x) => x !== eid), ...pendingIds()]);
  const rotateBaseline = () => { const cur = shown.peek().map((e) => e.id); if (cur.length >= 2) setIds([...cur.slice(1), cur[0]!, ...pendingIds()]); };
  const appendEntry = (eid: string): boolean => {
    const cur = shown.peek().map((e) => e.id), active = pendingIds();
    if (cur.length + active.length >= COMPARE_MAX || cur.includes(eid) || active.includes(eid)) return false;
    setIds([...cur, eid, ...active]); return true;
  };
  const dropShown = (eid: string) => setIds([...shown.peek().map((e) => e.id).filter((x) => x !== eid), ...pendingIds()]);

  const ivDomain = computed(() => intervalDomain(shown.get().flatMap((e) => (e.ci95 ? [e.ci95] : []))));
  const verdict = computed(() => intervalsVerdict(shown.get().flatMap((e, i) =>
    e.scored && !old.get()[i] && e.map50_95 != null ? [{ name: labelOf(e), map: e.map50_95, ci: e.ci95 }] : [])));
  const condRows = computed(() => (bench() && loaded.get() ? conditionRows(bench()!.plan.conditions.map((c) => c.condition), res.get()) : []));
  const condDomain = computed(() => dotDomain(condRows.get().flatMap((r) => r.values)));
  const noRobust = computed(() => shown.get().filter((_, i) => !res.get()[i]?.robustness));
  const calSeries = computed<XYSeries[]>(() => shown.get().flatMap((e, i) => {
    const c = res.get()[i]?.calibration;
    if (!c) return [];
    const n = c.bins.reduce((s, b) => s + b.count, 0);
    return [{ id: e.id, label: labelOf(e), color: color(e.id), pattern: SLOT_PATTERN[slotOf(e.id)], points: c.bins.filter((b) => b.count > 0).map((b) => ({ x: b.confidence!, y: b.precision!, r: 3.5, hollow: b.count < 0.05 * n })) }];
  }));
  const noCal = computed(() => shown.get().filter((_, i) => res.get()[i] && !res.get()[i]!.calibration));
  const calCursor = signal<number | null>(null);
  const slSeries = computed<XYSeries[]>(() => shown.get().flatMap((e, i) => {
    const s = res.get()[i]?.self_labeling;
    if (!s) return [];
    const pts = labelTradeoff(s.curve);
    return [{ id: e.id, label: labelOf(e), color: color(e.id), pattern: SLOT_PATTERN[slotOf(e.id)], points: pts, dots: pts.length === 1, line: pts.length > 1 }];
  }));
  const slMarks = computed(() => shown.get().flatMap((_, i) => { const s = res.get()[i]?.self_labeling; return s && s.recall > 0 ? [{ x: s.recall, y: s.precision, label: '' }] : []; }));
  const clsRows = computed(() => (bench() && loaded.get() ? classRows(bench()!.classes, bench()!.class_boxes, res.get()) : []));
  const allClasses = signal(false);
  const clsShown = computed(() => (allClasses.get() ? clsRows.get() : clsRows.get().slice(0, CLS_SHOWN)));
  const clsDomain = computed(() => dotDomain(clsRows.get().flatMap((r) => r.values)));

  return {
    id, live, bench, unsupported, picked, shown, pending, canAdd, dropped, missingCount, results, setIds,
    appendEntry, dropShown, rotateBaseline, candidates, slotOf, color, fill, keys, hovered, pinned, highlight,
    res, loaded, canCompare, exportReady, failedResult, caveats, nameOf, rows, old, labelOf, best, makeBaseline,
    ivDomain, verdict, condRows, condDomain, noRobust, calSeries, noCal, calCursor, slSeries, slMarks,
    clsRows, allClasses, clsShown, clsDomain,
  };
}
