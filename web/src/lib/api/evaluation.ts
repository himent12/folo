// Transforms `GET /api/models/{id}/eval` into chart PR curves, mean curve, per-class rows, and reduced confusion matrices.
import { evalSource, matrixAt, type EvalSource, type MatrixAt } from '$lib/evaluated';
import type { ModelEval } from './types';

/** Per-class validation row with ground-truth instance count from the confusion matrix. */
export interface ClassEvaluation {
  class: number;
  ap50: number;
  ap50_95: number;
  precision: number;
  recall: number;
  instances: number;
}

/** View-ready model evaluation data derived from `ModelEval`. */
export interface Evaluation {
  perClass: ClassEvaluation[];
  curves: { x: number; y: number }[][];
  mean: { x: number; y: number }[];
  confusion: number[][];
  images: number;
  bestF1Conf: number | null;
  source: EvalSource;
  matrixAt: MatrixAt | null;
}

/** Converts a server `ModelEval` payload into view-ready curves, per-class stats, and provenance metadata. */
export function fromModelEval(e: ModelEval): Evaluation {
  const n = e.pr.length;
  const curves: { x: number; y: number }[][] = Array.from({ length: Math.max(e.confusion.length - 1, ...e.pr.map((c) => c.class + 1)) }, () => []);
  for (const c of e.pr) curves[c.class] = c.recall.map((x, i) => ({ x, y: c.precision[i] ?? 0 }));
  const points = e.pr[0]?.recall.length ?? 0;
  const mean = Array.from({ length: points }, (_, i) => ({
    x: e.pr[0]?.recall[i] ?? i / Math.max(1, points - 1),
    y: e.pr.reduce((a, c) => a + (c.precision[i] ?? 0), 0) / Math.max(1, n),
  }));
  const perClass = e.per_class.map((c) => ({
    class: c.class,
    ap50: c.map50,
    ap50_95: c.map50_95,
    precision: c.precision,
    recall: c.recall,
    instances: (e.confusion[c.class] ?? []).reduce((a, b) => a + b, 0),
  }));
  return { perClass, curves, mean, confusion: e.confusion, images: e.images, bestF1Conf: e.best_f1_conf ?? null, source: evalSource(e), matrixAt: matrixAt(e) };
}

/** Folds omitted classes of an (n+1)² confusion matrix into an "other" row/column while keeping background last. */
export function reduceConfusion(confusion: number[][], keep: number[]): number[][] {
  const n = confusion.length - 1;
  const kept = new Set(keep);
  const k = keep.length;
  const map = (i: number) => (i === n ? k + 1 : kept.has(i) ? keep.indexOf(i) : k);
  const out = Array.from({ length: k + 2 }, () => new Array<number>(k + 2).fill(0));
  for (let r = 0; r <= n; r++) for (let c = 0; c <= n; c++) out[map(r)]![map(c)]! += confusion[r]?.[c] ?? 0;
  return out;
}
