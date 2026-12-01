// Pure chart geometry, domains, and comparison alignment for benchmark result and compare screens.
import type { BenchCalibration, BenchConditionResult, BenchEntry, BenchGeneration, BenchLabelPoint, BenchResult } from '$lib/api/types';
import { unitDomain, unitFitDomain, type Fit } from '$lib/charts/domain';
import type { XYPoint } from '$lib/charts/xy';
import { overlaps } from './leaderboard';

/** A bin holding less than this share of detections is drawn hollow. */
export const THIN_BIN = 0.05;
const R_MAX = 6;
const R_MIN = 2.5;
/** Reliability diagram x domain, from 0.1 (where detections enter) to 1. */
export const RELIABILITY_X: [number, number] = [0.1, 1];

/** Reliability diagram points: mean confidence vs precision per non-empty bin, sized by count. */
export function reliabilityPoints(c: Pick<BenchCalibration, 'bins'>): XYPoint[] {
  const filled = c.bins.filter((b) => b.count > 0 && b.confidence !== null && b.precision !== null);
  const n = filled.reduce((s, b) => s + b.count, 0);
  const most = Math.max(1, ...filled.map((b) => b.count));
  return filled.map((b) => ({ x: b.confidence!, y: b.precision!, r: R_MIN + (R_MAX - R_MIN) * Math.sqrt(b.count / most), hollow: b.count < THIN_BIN * n }));
}

/** Bin-count strip bars under the reliability diagram (bins from 0.1 up). */
export const reliabilityStrip = (c: Pick<BenchCalibration, 'bins'>) =>
  c.bins.filter((b) => b.lo >= 0.1 - 1e-9).map((b) => ({ x0: b.lo, x1: b.hi, v: b.count }));

/** Calibration bin whose mean confidence matches cursor position `x`. */
export const binAtConfidence = (c: Pick<BenchCalibration, 'bins'>, x: number) =>
  c.bins.find((b) => b.confidence !== null && Math.abs(b.confidence - x) < 1e-9) ?? null;

/** Precision and recall series along the self-labeling confidence sweep. */
export const labelCurves = (curve: readonly BenchLabelPoint[]) => ({
  precision: curve.map((p) => ({ x: p.confidence, y: p.labels > 0 ? p.precision : null })),
  recall: curve.map((p) => ({ x: p.confidence, y: p.labels > 0 ? p.recall : null })),
});

/** Self-labeling curve point at confidence `x` on the 0.01 grid. */
export const labelPointAt = (curve: readonly BenchLabelPoint[], x: number) =>
  curve.find((p) => Math.abs(p.confidence - x) < 5e-4) ?? null;

/** Precision-vs-recall tradeoff curve for comparing entries' self-labeling behavior. */
export const labelTradeoff = (curve: readonly BenchLabelPoint[]): XYPoint[] =>
  curve
    .filter((p) => p.labels > 0 && p.precision !== null)
    .map((p) => ({ x: p.recall, y: p.precision }))
    .sort((a, b) => a.x - b.x);

/** Severity curve for one condition starting at severity 0 (unchanged mAP). */
export const severityPoints = (c: Pick<BenchConditionResult, 'points'>, clean: number): XYPoint[] => [
  { x: 0, y: clean },
  ...c.points.map((p) => ({ x: p.severity, y: p.map50_95 })),
];

/** Shared y-axis domain for severity curves (0 up to the highest mAP drawn). */
export const severityDomain = (clean: number, conditions: readonly Pick<BenchConditionResult, 'points'>[], plotPx: number): Fit =>
  unitDomain(Math.max(clean, ...conditions.flatMap((c) => c.points.map((p) => p.map50_95))), plotPx);

/** Sorts condition results from lowest accuracy retention to highest. */
export const byWorstKept = <C extends Pick<BenchConditionResult, 'retention' | 'condition'>>(conditions: readonly C[]) =>
  [...conditions].sort((a, b) => a.retention - b.retention || a.condition.localeCompare(b.condition));

/** Per-generation mAP50-95 points with optional 95% confidence interval bars. */
export const generationPoints = (gens: readonly BenchGeneration[]): XYPoint[] =>
  gens.map((g) => ({ x: g.generation, y: g.map50_95, ...(g.ci95 ? { lo: g.ci95[0], hi: g.ci95[1] } : {}) }));

/** Fitted y-axis domain spanning every graded generation and its 95% interval. */
export function generationDomain(gens: readonly BenchGeneration[], plotPx: number): Fit {
  const vals = gens.flatMap((g) => [g.map50_95, ...(g.ci95 ?? [])]).filter((v): v is number => v !== null && Number.isFinite(v));
  if (!vals.length) return unitDomain(1, plotPx);
  const lo = Math.min(...vals);
  const hi = Math.max(...vals);
  return unitFitDomain([lo, hi], [lo], hi, plotPx);
}

/** Palette slot indices (1–4) and dash patterns for up to four compared entries. */
export const SLOTS = [1, 2, 3, 4] as const;
export const SLOT_PATTERN = [undefined, undefined, 'dash', 'dot'] as const;

/** Assigns stable 0-based color/shape slot indices to compared entry IDs, preserving prior slots. */
export function assignSlots(ids: readonly string[], prev: Readonly<Record<string, number>>): Record<string, number> {
  const next: Record<string, number> = {};
  const used = new Set<number>();
  for (const id of ids) if (prev[id] !== undefined) { next[id] = prev[id]!; used.add(prev[id]!); }
  for (const id of ids) {
    if (next[id] !== undefined) continue;
    let k = 0;
    while (used.has(k)) k++;
    next[id] = k;
    used.add(k);
  }
  return next;
}

export interface AlignedRow {
  key: string;
  values: (number | null)[];
}

/** Aligns per-condition retention values across compared entries in plan order. */
export const conditionRows = (planOrder: readonly string[], results: readonly (BenchResult | undefined)[]): AlignedRow[] =>
  planOrder
    .map((key) => ({ key, values: results.map((r) => r?.robustness?.conditions.find((c) => c.condition === key)?.retention ?? null) }))
    .filter((row) => row.values.some((v) => v !== null));

/** Aligns per-class AP50-95 across compared entries, sorted hardest (lowest mean AP) first. */
export function classRows(
  classes: readonly string[],
  classBoxes: readonly number[],
  results: readonly (BenchResult | undefined)[],
): (AlignedRow & { name: string; truths: number; graded: (number | null)[] })[] {
  const present = new Set<number>();
  for (const r of results) for (const c of r?.accuracy.per_class ?? []) present.add(c.class);
  const mean = (v: (number | null)[]) => {
    const xs = v.filter((x): x is number => x !== null);
    return xs.length ? xs.reduce((a, b) => a + b, 0) / xs.length : 1;
  };
  return [...present]
    .map((k) => ({
      key: String(k),
      name: classes[k] ?? `class ${k}`,
      truths: classBoxes[k] ?? 0,
      graded: results.map((r) => (r ? (r.accuracy.per_class.find((c) => c.class === k)?.truths ?? 0) : null)),
      values: results.map((r) => (r ? (r.accuracy.per_class.find((c) => c.class === k)?.map50_95 ?? null) : null)),
    }))
    .sort((a, b) => mean(a.values) - mean(b.values) || a.name.localeCompare(b.name));
}

/** Shared `[lo, hi]` domain on `[0, 1]` for an aligned dot-row chart with at least 0.2 span. */
export function dotDomain(values: readonly (number | null)[]): [number, number] {
  const v = values.filter((x): x is number => x !== null && Number.isFinite(x));
  if (!v.length) return [0, 1];
  let a = Math.max(0, Math.floor((Math.min(...v) - 0.02) * 20) / 20);
  const b = Math.min(1, Math.ceil((Math.max(...v) + 0.02) * 20) / 20);
  if (a < 0.3) a = 0;
  if (b - a < 0.2) a = Math.max(0, +(b - 0.2).toFixed(2));
  return [+a.toFixed(2), +b.toFixed(2)];
}

/** Splits requested compare IDs into finished scored entries and unavailable IDs. */
export function compareShown(ids: readonly string[], entries: readonly BenchEntry[]): { shown: BenchEntry[]; missing: string[] } {
  const shown: BenchEntry[] = [];
  const missing: string[] = [];
  for (const id of ids) {
    const e = entries.find((x) => x.id === id);
    if (e && e.status === 'done' && e.score) shown.push(e);
    else missing.push(id);
  }
  return { shown, missing };
}

/** Returns the sole winning index at `d` printed decimals, or empty if tied or overlapping its 95% interval. */
export function bestAsPrinted(values: readonly (number | null)[], d: number, intervals: readonly ((readonly [number, number]) | null)[] | null = null): Set<number> {
  const r = values.map((x) => (x === null ? null : Math.round(x * 10 ** d)));
  const v = r.filter((x): x is number => x !== null);
  if (v.length < 2) return new Set();
  const top = Math.max(...v);
  const at = r.flatMap((x, i) => (x === top ? [i] : []));
  if (at.length !== 1) return new Set();
  if (intervals) {
    const mine = intervals[at[0]!];
    if (!mine || intervals.some((c, i) => i !== at[0] && values[i] !== null && (!c || overlaps(c, mine)))) return new Set();
  }
  return new Set(at);
}

/** Signed difference `v - base` computed from their `d`-decimal printed values (`±0` when equal as printed). */
export function diffAsPrinted(v: number | null, base: number | null, d: number): string | null {
  if (v === null || base === null) return null;
  const x = (Math.round(v * 10 ** d) - Math.round(base * 10 ** d)) / 10 ** d;
  return x === 0 ? '±0' : `${x > 0 ? '+' : '−'}${Math.abs(x).toFixed(d)}`;
}
