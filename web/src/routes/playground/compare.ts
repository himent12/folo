// Pure comparison helpers for Playground Model A/B visual compare: Model B default, deltas, diff breakdown, and JSON.
import type { Model, Prediction } from '$lib/api/types';
import { ms } from '$lib/format';
import { exportFilterJson, predictionJson, type Det } from './viewState';

export type CompareViewMode = 'side-by-side' | 'split';
export type CompareClassPresence = 'both' | 'only-a' | 'only-b';
export interface CompareClassDiff { both: string[]; onlyA: string[]; onlyB: string[] }
export interface CompareClassRow { name: string; colorClass: number; countA: number | null; countB: number | null; delta: number | null; presence: CompareClassPresence | null }
export interface CompareSummary {
  countA: number | null; countB: number | null; countDelta: number | null;
  latencyA: number | null; latencyB: number | null; latencyDeltaMs: number | null; speedupRatio: number | null;
  classes: CompareClassRow[]; classDiff: CompareClassDiff | null;
}

export function pickDefaultModelB(modelA: Model | null, ranked: readonly Model[]): Model | null {
  if (!ranked.length) return null;
  if (!modelA) return ranked[1] ?? ranked[0] ?? null;
  const key = modelA.classes.join('|');
  return ranked.find((m) => m.id !== modelA.id && m.classes.join('|') === key) ?? ranked.find((m) => m.id !== modelA.id) ?? modelA;
}

export function summarizeComparison(opts: { boxesA: readonly Det[]; boxesB: readonly Det[]; predA: Prediction | null; predB: Prediction | null }): CompareSummary {
  const { boxesA, boxesB, predA, predB } = opts, hasA = predA !== null, hasB = predB !== null;
  const byName = new Map<string, { name: string; colorClass: number; a: number; b: number }>();
  const tally = (boxes: readonly Det[], side: 'a' | 'b') => {
    for (const b of boxes) {
      const key = b.name || `class ${b.class}`, existing = byName.get(key);
      if (existing) existing[side]++;
      else byName.set(key, { name: key, colorClass: b.class, a: side === 'a' ? 1 : 0, b: side === 'b' ? 1 : 0 });
    }
  };
  if (hasA) tally(boxesA, 'a');
  if (hasB) tally(boxesB, 'b');

  const classes: CompareClassRow[] = [...byName.values()]
    .map((r) => ({
      name: r.name, colorClass: r.colorClass, countA: hasA ? r.a : null, countB: hasB ? r.b : null,
      delta: hasA && hasB ? r.b - r.a : null,
      presence: hasA && hasB ? (r.a > 0 && r.b > 0 ? ('both' as const) : r.a > 0 ? ('only-a' as const) : ('only-b' as const)) : null,
    }))
    .sort((a, b) =>
      (b.delta === null ? -1 : Math.abs(b.delta)) - (a.delta === null ? -1 : Math.abs(a.delta)) ||
      (b.countA ?? 0) + (b.countB ?? 0) - ((a.countA ?? 0) + (a.countB ?? 0)) ||
      a.name.localeCompare(b.name),
    );
  const byPres = (p: CompareClassPresence) => classes.filter((c) => c.presence === p).map((c) => c.name);
  const countA = hasA ? boxesA.length : null, countB = hasB ? boxesB.length : null;
  const latencyA = hasA ? predA.timing.total_ms : null, latencyB = hasB ? predB.timing.total_ms : null;
  return {
    countA, countB, countDelta: countA !== null && countB !== null ? countB - countA : null,
    latencyA, latencyB, latencyDeltaMs: latencyA !== null && latencyB !== null ? latencyB - latencyA : null,
    speedupRatio: latencyA !== null && latencyB !== null && latencyA > 0 && latencyB > 0 ? latencyA / latencyB : null,
    classes, classDiff: hasA && hasB ? { both: byPres('both'), onlyA: byPres('only-a'), onlyB: byPres('only-b') } : null,
  };
}

export const formatSignedDelta = (delta: number | null): string => (delta === null ? '—' : delta > 0 ? `+${delta}` : String(delta));

export function formatLatencyComparison(summary: Pick<CompareSummary, 'latencyA' | 'latencyB' | 'latencyDeltaMs' | 'speedupRatio'>): string {
  const { latencyDeltaMs, speedupRatio } = summary;
  if (latencyDeltaMs === null) return '—';
  if (Math.abs(latencyDeltaMs) < 0.05) return 'Same latency';
  const diff = `${latencyDeltaMs > 0 ? '+' : '-'}${ms(Math.abs(latencyDeltaMs))}`;
  if (speedupRatio !== null) {
    if (speedupRatio >= 1.15) return `${diff} · B ${speedupRatio.toFixed(1)}× faster`;
    if (speedupRatio <= 1 / 1.15) return `${diff} · A ${(1 / speedupRatio).toFixed(1)}× faster`;
  }
  return diff;
}

export function formatCompareTimingMeta(predA: Prediction | null, predB: Prediction | null): string | null {
  const parts = [...(predA ? [`A ${ms(predA.timing.total_ms)}`] : []), ...(predB ? [`B ${ms(predB.timing.total_ms)}`] : [])];
  return parts.length ? parts.join(' · ') : null;
}

export function comparePredictionJson(opts: {
  view: CompareViewMode; predA: Prediction | null; predB: Prediction | null; hasResultA: boolean; hasResultB: boolean;
  boxesA: readonly Det[]; boxesB: readonly Det[]; modelAName: string; modelBName: string; runOnA: string; runOnB: string;
  o2oA: boolean; o2oB: boolean;
  filter: { conf: number; iou: number; maxDet: number; hiddenClasses?: readonly string[]; perClassConf?: Readonly<Record<number, number>> | null; perClassConfB?: Readonly<Record<number, number>> | null };
  summary: CompareSummary;
}) {
  const baseFilter = { conf: opts.filter.conf, iou: opts.filter.iou, maxDet: opts.filter.maxDet, hiddenClasses: opts.filter.hiddenClasses };
  const a = predictionJson(opts.predA, opts.hasResultA, opts.boxesA, { ...baseFilter, o2o: opts.o2oA, perClassConf: opts.filter.perClassConf });
  const b = predictionJson(opts.predB, opts.hasResultB, opts.boxesB, { ...baseFilter, o2o: opts.o2oB, perClassConf: opts.filter.perClassConfB ?? opts.filter.perClassConf });
  if (!a && !b) return null;
  return {
    mode: 'compare' as const,
    view: opts.view,
    image: opts.predA?.image ?? opts.predB?.image ?? null,
    filter: exportFilterJson({ ...baseFilter, o2o: opts.o2oA && opts.o2oB, perClassConf: opts.filter.perClassConf }),
    comparison: {
      count_a: opts.summary.countA, count_b: opts.summary.countB, count_delta: opts.summary.countDelta,
      latency_a_ms: opts.summary.latencyA, latency_b_ms: opts.summary.latencyB, latency_delta_ms: opts.summary.latencyDeltaMs,
      speedup_ratio: opts.summary.speedupRatio,
      class_diff: opts.summary.classDiff ? { both: [...opts.summary.classDiff.both], only_a: [...opts.summary.classDiff.onlyA], only_b: [...opts.summary.classDiff.onlyB] } : null,
      classes: opts.summary.classes.map((c) => ({ name: c.name, count_a: c.countA, count_b: c.countB, delta: c.delta, presence: c.presence })),
    },
    a: a ? { ...a, model_name: opts.modelAName, run_on: opts.runOnA } : null,
    b: b ? { ...b, model_name: opts.modelBName, run_on: opts.runOnB } : null,
  };
}
