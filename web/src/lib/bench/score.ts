// Pure vision benchmark score definitions matching docs/BENCH.md (shared by screens, tests, and mock).
import type { BenchAxis, BenchAxisScore, BenchCalibrationBin, BenchConditionResult, BenchLabelPoint, BenchReadiness, BenchSeverityPoint } from '../api/types';
import { AXES, AXIS_WEIGHT, TARGET_PRECISION } from './rules';

const sum = <T>(xs: readonly T[], f: (x: T, i: number) => number) => xs.reduce((a, x, i) => a + f(x, i), 0);
export const MIN_LABELS = 10;

export const retention = (map: number, clean: number) => (clean > 0 ? Math.min(1, map / clean) : 0);
export const conditionRetention = (points: readonly Pick<BenchSeverityPoint, 'retention'>[]) => (points.length ? sum(points, (p) => p.retention) / points.length : 0);
export const robustnessAxis = (conditions: readonly Pick<BenchConditionResult, 'weight' | 'retention'>[]): number | null => {
  const w = sum(conditions, (c) => c.weight);
  return conditions.length && w > 0 ? sum(conditions, (c) => c.weight * c.retention) / w : null;
};
export const expectedCalibrationError = (bins: readonly BenchCalibrationBin[]): number => {
  const n = sum(bins, (b) => b.count);
  return n ? sum(bins, (b) => (b.count && b.confidence !== null && b.precision !== null ? (b.count / n) * Math.abs(b.confidence - b.precision) : 0)) : 0;
};
export const localizationAxis = (meanIou: number | null) => (meanIou === null ? 0 : Math.max(0, Math.min(1, (meanIou - 0.5) / 0.5)));
export const histogramMeanIou = (histogram: readonly number[]): number | null => {
  const n = sum(histogram, (c) => c);
  return n ? sum(histogram, (c, i) => c * (0.525 + i * 0.05)) / n : null;
};
export function labelOperatingPoint(curve: readonly BenchLabelPoint[], target = TARGET_PRECISION): { threshold: number | null; point: BenchLabelPoint | null } {
  const ok = (p: BenchLabelPoint) => p.labels >= MIN_LABELS && p.precision !== null && p.precision >= target - 1e-9;
  if (curve.length === 1) return { threshold: null, point: ok(curve[0]!) ? curve[0]! : null };
  const hit = [...curve].sort((a, b) => a.confidence - b.confidence).find(ok);
  return hit ? { threshold: hit.confidence, point: hit } : { threshold: null, point: null };
}
export const readiness = (recall: number): BenchReadiness => (recall >= 0.5 ? 'ready' : recall >= 0.25 ? 'partial' : 'not_ready');
export function scoreTotal(axes: readonly Pick<BenchAxisScore, 'value' | 'weight'>[]): number {
  const measured = axes.filter((a) => a.value !== null), w = sum(measured, (a) => a.weight);
  return w > 0 ? (100 * sum(measured, (a) => a.weight * (a.value ?? 0))) / w : 0;
}
export function axisShares(axes: readonly Pick<BenchAxisScore, 'axis' | 'value' | 'weight'>[]): Record<BenchAxis, number> {
  const w = sum(axes, (a) => (a.value !== null ? a.weight : 0));
  const out = Object.fromEntries(AXES.map((a) => [a, 0])) as Record<BenchAxis, number>;
  for (const a of axes) if (a.value !== null && w > 0) out[a.axis] = a.weight / w;
  return out;
}
export const axisScores = (values: Partial<Record<BenchAxis, number | null>>): BenchAxisScore[] =>
  AXES.map((axis) => ({ axis, value: values[axis] ?? null, weight: AXIS_WEIGHT[axis] }));
export const f1 = (precision: number, recall: number) => (precision + recall > 0 ? (2 * precision * recall) / (precision + recall) : 0);
