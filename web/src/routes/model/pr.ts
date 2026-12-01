// Precision-recall curve helpers for the Model view.
import type { ClassEvaluation } from '$lib/api/evaluation';
import { atBestF1, metric } from '$lib/format';

/** Drops zero-precision padding at the tail of a PR curve past its maximum recall. */
export function trimPrTail<P extends { y: number }>(points: readonly P[]): P[] {
  let end = points.length;
  while (end > 0 && !(points[end - 1]!.y > 0)) end--;
  return points.slice(0, end);
}

/** Case-insensitive substring match of a class name against a filter query (empty matches all). */
export function matchesClass(name: string, query: string): boolean {
  const q = query.trim().toLowerCase();
  return !q || name.toLowerCase().includes(q);
}

/** Interpolated precision of a PR curve at recall `r` (best precision at any recall >= r). */
export function precisionAt(curve: readonly { x: number; y: number }[], r: number): number {
  let best = 0;
  for (const p of curve) if (p.x >= r - 1e-9 && p.y > best) best = p.y;
  return best;
}

/** Per-recall quantile band across many PR curves. */
export function prEnvelope(
  curves: readonly (readonly { x: number; y: number }[])[],
  lo = 0.1,
  hi = 0.9,
  steps = 101,
): { lower: { x: number; y: number }[]; upper: { x: number; y: number }[] } {
  const lower: { x: number; y: number }[] = [];
  const upper: { x: number; y: number }[] = [];
  const q = (sorted: number[], f: number) => sorted[Math.min(sorted.length - 1, Math.max(0, Math.round(f * (sorted.length - 1))))] ?? 0;
  for (let i = 0; i < steps; i++) {
    const r = i / (steps - 1);
    const v = curves.map((c) => precisionAt(c, r)).sort((a, b) => a - b);
    lower.push({ x: r, y: q(v, lo) });
    upper.push({ x: r, y: q(v, hi) });
  }
  return { lower, upper };
}

/** Precision and recall items revealed in the phone details row of a class. */
export const classMetrics = (c: ClassEvaluation): { label: string; value: string }[] => [
  { label: 'Precision', value: metric(c.precision) },
  { label: 'Recall', value: metric(c.recall) },
];

/** Operating point caption naming `bestF1Conf` when reported; `iou` appends ", IoU 0.50". */
export function prContext(bestF1Conf: number | null | undefined, iou = true): string {
  const at = bestF1Conf != null && Number.isFinite(bestF1Conf) ? atBestF1(bestF1Conf) : 'at the confidence that maximises mean F1';
  return iou ? `${at}, IoU 0.50` : at;
}
