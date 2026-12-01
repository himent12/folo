// Pure leaderboard ranking, compare selection, interval scale, and stale-fingerprint ordering.
import type { BenchEntry } from '$lib/api/types';
import { rankEntries } from '$lib/bench/rules';

export const finished = (e: BenchEntry) => e.status === 'done' && !!e.score;
export const COMPARE_MIN = 2;
export const COMPARE_MAX = 4;
export const COMPARE_CAP_TIP = `Compare up to ${COMPARE_MAX} entries`;
export const FOCUS = 0.1;
export const TICK_GAP = 36;
const STEPS = [0.05, 0.1, 0.2, 0.25, 0.5, 1];

export function ranks(entries: readonly BenchEntry[]): Map<string, number> {
  const done = rankEntries(entries).filter(finished);
  const out = new Map<string, number>();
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

export function compareHint(n: number): string {
  if (n === 0) return `Select ${COMPARE_MIN}–${COMPARE_MAX} finished entries to compare`;
  if (n < COMPARE_MIN) return `Select one more entry to compare · ${COMPARE_MIN}–${COMPARE_MAX} entries`;
  return n < COMPARE_MAX ? `${n} selected · up to ${COMPARE_MAX - n} more` : `${n} selected (the maximum)`;
}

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

export const compareIds = (q: URLSearchParams) => [
  ...new Set((q.get('entries') ?? '').split(',').map((s) => s.trim()).filter(Boolean)),
];

export function intervalDomain(intervals: readonly (readonly [number, number])[]): [number, number] | null {
  if (!intervals.length) return null;
  let a = Math.max(0, Math.floor((Math.min(...intervals.map((c) => c[0])) - 0.01) * 20) / 20);
  let b = Math.min(1, Math.ceil((Math.max(...intervals.map((c) => c[1])) + 0.01) * 20) / 20);
  if (b - a < 0.1) {
    a = Math.max(0, Math.round(((a + b) / 2 - 0.05) * 20) / 20);
    b = Math.min(1, a + 0.1);
    a = Math.max(0, b - 0.1);
  }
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

export const along = (domain: readonly [number, number], v: number) =>
  domain[1] > domain[0] ? Math.max(0, Math.min(1, (v - domain[0]) / (domain[1] - domain[0]))) : 0.5;

export const overlaps = (x: readonly [number, number], y: readonly [number, number]) => {
  const r = (v: number) => Math.round(v * 1000);
  return r(x[0]) <= r(y[1]) && r(y[0]) <= r(x[1]);
};

export const stale = (e: Pick<BenchEntry, 'fingerprint'>, fingerprint: string) => !!e.fingerprint && e.fingerprint !== fingerprint;

export function boardOrder(entries: readonly BenchEntry[], fingerprint: string): BenchEntry[] {
  const order = rankEntries(entries);
  const current = order.filter((e) => finished(e) && !stale(e, fingerprint));
  const earlier = order
    .filter((e) => finished(e) && stale(e, fingerprint))
    .sort((a, b) => (b.score?.total ?? 0) - (a.score?.total ?? 0) || a.created.localeCompare(b.created) || a.id.localeCompare(b.id));
  return [...current, ...earlier, ...order.filter((e) => !finished(e))];
}
