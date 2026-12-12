// Pure chart geometry, domains, leaderboard ranking/selection, interval scales, comparison alignment, and heat ramp.
import type { BenchAxis, BenchCalibration, BenchConditionResult, BenchEntry, BenchGeneration, BenchLabelPoint, BenchResult } from '$lib/api/types';
import { AXES, rankEntries } from '$lib/bench/rules';
import { unitDomain, unitFitDomain, type Fit } from '$lib/charts/domain';
import type { XYPoint } from '$lib/charts/xy';

export const RELIABILITY_X: [number, number] = [0.1, 1];
export const SLOTS = [1, 2, 3, 4] as const;
export const SLOT_PATTERN = [undefined, undefined, 'dash', 'dot'] as const;
export const COMPARE_MIN = 2;
export const COMPARE_MAX = 4;
export const COMPARE_CAP_TIP = `Compare up to ${COMPARE_MAX} entries`;
export const TICK_GAP = 36;
export const axisColor = (axis: BenchAxis) => `var(--chart-${AXES.indexOf(axis) + 1})`;

const THIN_BIN = 0.05, FOCUS = 0.1, LOST_FULL = 0.6, STEPS = [0.05, 0.1, 0.2, 0.25, 0.5, 1];
const RAMP = { dark: { from: 0.1, end: 0.9 }, light: { from: 0.07, end: 0.9 } } as const;

export const finished = (e: BenchEntry) => e.status === 'done' && !!e.score;
export const stale = (e: Pick<BenchEntry, 'fingerprint'>, fingerprint: string) => !!e.fingerprint && e.fingerprint !== fingerprint;
export const along = (domain: readonly [number, number], v: number) =>
  domain[1] > domain[0] ? Math.max(0, Math.min(1, (v - domain[0]) / (domain[1] - domain[0]))) : 0.5;
export const overlaps = (x: readonly [number, number], y: readonly [number, number]) =>
  Math.round(x[0] * 1000) <= Math.round(y[1] * 1000) && Math.round(y[0] * 1000) <= Math.round(x[1] * 1000);

/** Stack neighbouring marks vertically without changing the x position that encodes their value. */
export function dotOffsets(domain: [number, number], values: (number | null)[], width: number) {
  const y = values.map(() => 0);
  if (!width) return y;
  const pts = values.flatMap((v, i) => (v === null ? [] : [{ x: along(domain, v) * width, i }])).sort((a, b) => a.x - b.x);
  for (let start = 0, end = 1; start < pts.length; start = end, end = start + 1) {
    while (end < pts.length && pts[end]!.x - pts[end - 1]!.x < 12) end++;
    pts.slice(start, end).sort((a, b) => a.i - b.i).forEach(({ i }, j, c) => { y[i] = (j - (c.length - 1) / 2) * 12; });
  }
  return y;
}

export function heatShare(kept: number, theme: 'dark' | 'light'): number {
  const lost = 1 - Math.min(1, Math.max(0, kept));
  if (lost < 0.005) return 0;
  const { from, end } = RAMP[theme];
  return from + Math.min(1, lost / LOST_FULL) * (end - from);
}

// ---------- leaderboard ranking, selection & interval scale ----------

export function ranks(entries: readonly BenchEntry[]): Map<string, number> {
  const done = rankEntries(entries).filter(finished), out = new Map<string, number>();
  done.forEach((e, i) => {
    const p = done[i - 1];
    const tied = p && p.score!.partial === e.score!.partial && Math.round(p.score!.total * 10) === Math.round(e.score!.total * 10);
    out.set(e.id, tied ? out.get(p.id)! : i + 1);
  });
  return out;
}

export const bandEntry = (entries: readonly BenchEntry[]) => {
  const done = rankEntries(entries).filter(finished);
  return done.find((e) => !e.score!.partial) ?? done[0];
};

export const compareHint = (n: number): string =>
  n === 0 ? `Select ${COMPARE_MIN}–${COMPARE_MAX} finished entries to compare`
    : n < COMPARE_MIN ? `Select one more entry to compare · ${COMPARE_MIN}–${COMPARE_MAX} entries`
      : n < COMPARE_MAX ? `${n} selected · up to ${COMPARE_MAX - n} more` : `${n} selected (the maximum)`;

export const compareReason = (n: number): string | null => (n < COMPARE_MIN ? compareHint(n) : null);

export function toggleSelection(selected: readonly string[], id: string, entries: readonly BenchEntry[]): string[] {
  if (selected.includes(id)) return selected.filter((x) => x !== id);
  const e = entries.find((x) => x.id === id);
  return !e || !finished(e) || selected.length >= COMPARE_MAX ? [...selected] : [...selected, id];
}

export const keepSelection = (selected: readonly string[], entries: readonly BenchEntry[]) =>
  selected.filter((id) => entries.some((e) => e.id === id && finished(e)));

export const comparePath = (benchId: string, selected: readonly string[], entries: readonly BenchEntry[]) =>
  `/benchmarks/${encodeURIComponent(benchId)}/compare?entries=${entries.filter((e) => selected.includes(e.id)).map((e) => encodeURIComponent(e.id)).join(',')}`;

export const compareIds = (q: URLSearchParams) => [...new Set((q.get('entries') ?? '').split(',').map((s) => s.trim()).filter(Boolean))];

export function intervalDomain(intervals: readonly (readonly [number, number])[]): [number, number] | null {
  if (!intervals.length) return null;
  let a = Math.max(0, Math.floor((Math.min(...intervals.map((c) => c[0])) - 0.01) * 20) / 20);
  let b = Math.min(1, Math.ceil((Math.max(...intervals.map((c) => c[1])) + 0.01) * 20) / 20);
  if (b - a < 0.1) { a = Math.max(0, Math.round(((a + b) / 2 - 0.05) * 20) / 20); b = Math.min(1, a + 0.1); a = Math.max(0, b - 0.1); }
  return [+a.toFixed(2), +b.toFixed(2)];
}

export function intervalScale(rows: readonly { id: string; ci: readonly [number, number] | null }[]): { domain: [number, number]; below: Set<string> } | null {
  const known = rows.filter((r): r is { id: string; ci: readonly [number, number] } => !!r.ci);
  if (!known[0]) return null;
  const floor = known[0].ci[0] - FOCUS;
  const below = new Set(known.filter((r) => r.ci[1] < floor).map((r) => r.id));
  const domain = intervalDomain(known.filter((r) => !below.has(r.id)).map((r) => r.ci));
  return domain ? { domain, below } : null;
}

export function scaleTicks(domain: readonly [number, number], width = 0, gap = TICK_GAP): number[] {
  const [a, b] = domain;
  if (!(b > a)) return [a];
  const known = width > 0;
  for (const step of STEPS) {
    if (known && (step / (b - a)) * width < gap) continue;
    const ticks: number[] = [];
    for (let k = Math.ceil(a / step - 1e-9); k * step <= b + 1e-9; k++) ticks.push(+(k * step).toFixed(2));
    if ((known || ticks.length <= 5) && ticks.length >= 2) return ticks;
  }
  return known && width >= gap ? [a, b] : [a];
}

export function boardOrder(entries: readonly BenchEntry[], fingerprint: string): BenchEntry[] {
  const order = rankEntries(entries), current: BenchEntry[] = [], earlier: BenchEntry[] = [], rest: BenchEntry[] = [];
  for (const e of order) (!finished(e) ? rest : stale(e, fingerprint) ? earlier : current).push(e);
  earlier.sort((a, b) => (b.score?.total ?? 0) - (a.score?.total ?? 0) || a.created.localeCompare(b.created) || a.id.localeCompare(b.id));
  return [...current, ...earlier, ...rest];
}

// ---------- chart series, domains & compare alignment ----------

/** Reliability diagram points: mean confidence vs precision per non-empty bin, sized by count or `fixedR`. */
export function reliabilityPoints(c: Pick<BenchCalibration, 'bins'>, fixedR?: number): XYPoint[] {
  const filled = c.bins.filter((b) => b.count > 0 && b.confidence !== null && b.precision !== null);
  const n = filled.reduce((s, b) => s + b.count, 0), most = Math.max(1, ...filled.map((b) => b.count));
  return filled.map((b) => ({ x: b.confidence!, y: b.precision!, r: fixedR ?? 2.5 + 3.5 * Math.sqrt(b.count / most), hollow: b.count < THIN_BIN * n }));
}

export const reliabilityStrip = (c: Pick<BenchCalibration, 'bins'>) =>
  c.bins.filter((b) => b.lo >= 0.1 - 1e-9).map((b) => ({ x0: b.lo, x1: b.hi, v: b.count }));

export const binAtConfidence = (c: Pick<BenchCalibration, 'bins'>, x: number) =>
  c.bins.find((b) => b.confidence !== null && Math.abs(b.confidence - x) < 1e-9) ?? null;

export const labelCurves = (curve: readonly BenchLabelPoint[]) => ({
  precision: curve.map((p) => ({ x: p.confidence, y: p.labels > 0 ? p.precision : null })),
  recall: curve.map((p) => ({ x: p.confidence, y: p.labels > 0 ? p.recall : null })),
});

export const labelPointAt = (curve: readonly BenchLabelPoint[], x: number) =>
  curve.find((p) => Math.abs(p.confidence - x) < 5e-4) ?? null;

export const labelTradeoff = (curve: readonly BenchLabelPoint[]): XYPoint[] =>
  curve.filter((p) => p.labels > 0 && p.precision !== null).map((p) => ({ x: p.recall, y: p.precision })).sort((a, b) => a.x - b.x);

export const severityPoints = (c: Pick<BenchConditionResult, 'points'>, clean: number): XYPoint[] => [
  { x: 0, y: clean }, ...c.points.map((p) => ({ x: p.severity, y: p.map50_95 })),
];

export const severityDomain = (clean: number, conditions: readonly Pick<BenchConditionResult, 'points'>[], plotPx: number): Fit =>
  unitDomain(Math.max(clean, ...conditions.flatMap((c) => c.points.map((p) => p.map50_95))), plotPx);

export const byWorstKept = <C extends Pick<BenchConditionResult, 'retention' | 'condition'>>(conditions: readonly C[]) =>
  [...conditions].sort((a, b) => a.retention - b.retention || a.condition.localeCompare(b.condition));

export const generationPoints = (gens: readonly BenchGeneration[]): XYPoint[] =>
  gens.map((g) => ({ x: g.generation, y: g.map50_95, ...(g.ci95 ? { lo: g.ci95[0], hi: g.ci95[1] } : {}) }));

export function generationDomain(gens: readonly BenchGeneration[], plotPx: number): Fit {
  const vals = gens.flatMap((g) => [g.map50_95, ...(g.ci95 ?? [])]).filter((v): v is number => v !== null && Number.isFinite(v));
  if (!vals.length) return unitDomain(1, plotPx);
  const lo = Math.min(...vals), hi = Math.max(...vals);
  return unitFitDomain([lo, hi], [lo], hi, plotPx);
}

export function assignSlots(ids: readonly string[], prev: Readonly<Record<string, number>>): Record<string, number> {
  const next: Record<string, number> = {}, used = new Set<number>();
  for (const id of ids) if (prev[id] !== undefined) used.add((next[id] = prev[id]!));
  for (const id of ids) if (next[id] === undefined) { let k = 0; while (used.has(k)) k++; used.add((next[id] = k)); }
  return next;
}

interface AlignedRow { key: string; values: (number | null)[]; }

export const conditionRows = (planOrder: readonly string[], results: readonly (BenchResult | undefined)[]): AlignedRow[] =>
  planOrder
    .map((key) => ({ key, values: results.map((r) => r?.robustness?.conditions.find((c) => c.condition === key)?.retention ?? null) }))
    .filter((row) => row.values.some((v) => v !== null));

export function classRows(
  classes: readonly string[], classBoxes: readonly number[], results: readonly (BenchResult | undefined)[],
): (AlignedRow & { name: string; truths: number; graded: (number | null)[] })[] {
  const present = new Set<number>();
  const byRes = results.map((r) => new Map((r?.accuracy.per_class ?? []).map((c) => (present.add(c.class), [c.class, c] as const))));
  const mean = (v: (number | null)[]) => { const xs = v.filter((x): x is number => x !== null); return xs.length ? xs.reduce((a, b) => a + b, 0) / xs.length : 1; };
  return [...present]
    .map((k) => ({
      key: String(k), name: classes[k] ?? `class ${k}`, truths: classBoxes[k] ?? 0,
      graded: results.map((r, i) => (r ? (byRes[i]!.get(k)?.truths ?? 0) : null)),
      values: results.map((r, i) => (r ? (byRes[i]!.get(k)?.map50_95 ?? null) : null)),
    }))
    .sort((a, b) => mean(a.values) - mean(b.values) || a.name.localeCompare(b.name));
}

export function dotDomain(values: readonly (number | null)[]): [number, number] {
  const v = values.filter((x): x is number => x !== null && Number.isFinite(x));
  if (!v.length) return [0, 1];
  let a = Math.max(0, Math.floor((Math.min(...v) - 0.02) * 20) / 20);
  const b = Math.min(1, Math.ceil((Math.max(...v) + 0.02) * 20) / 20);
  if (a < 0.3) a = 0;
  if (b - a < 0.2) a = Math.max(0, +(b - 0.2).toFixed(2));
  return [+a.toFixed(2), +b.toFixed(2)];
}

export function compareShown(ids: readonly string[], entries: readonly BenchEntry[]): { shown: BenchEntry[]; missing: string[] } {
  const shown: BenchEntry[] = [], missing: string[] = [];
  for (const id of ids) { const e = entries.find((x) => x.id === id); (e && finished(e) ? shown.push(e) : missing.push(id)); }
  return { shown, missing };
}

export function bestAsPrinted(values: readonly (number | null)[], d: number, intervals: readonly ((readonly [number, number]) | null)[] | null = null): Set<number> {
  const r = values.map((x) => (x === null ? null : Math.round(x * 10 ** d))), v = r.filter((x): x is number => x !== null);
  if (v.length < 2) return new Set();
  const top = Math.max(...v), at = r.flatMap((x, i) => (x === top ? [i] : []));
  if (at.length !== 1) return new Set();
  if (intervals) {
    const mine = intervals[at[0]!];
    if (!mine || intervals.some((c, i) => i !== at[0] && values[i] !== null && (!c || overlaps(c, mine)))) return new Set();
  }
  return new Set(at);
}

export function diffAsPrinted(v: number | null, base: number | null, d: number): string | null {
  if (v === null || base === null) return null;
  const x = (Math.round(v * 10 ** d) - Math.round(base * 10 ** d)) / 10 ** d;
  return x === 0 ? '±0' : `${x > 0 ? '+' : '−'}${Math.abs(x).toFixed(d)}`;
}
