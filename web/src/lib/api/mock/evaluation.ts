// Deterministic evaluation synthesis for mock `GET /api/models/{id}/eval`: 101-point PR curves and confusion matrix.

import type { ClassMetrics, ModelEval, ModelMetrics } from '../types';
import { hash, rng } from './rng';
import { clamp, mean, r4 } from './util';

export interface ClassEvaluation {
  class: number;
  ap50: number;
  ap50_95: number;
  precision: number;
  recall: number;
  instances: number;
}

export interface Evaluation {
  perClass: ClassEvaluation[];
  curves: { x: number; y: number }[][];
  mean: { x: number; y: number }[];
  confusion: number[][];
}

export interface EvaluationInput {
  seed: string;
  classes: readonly string[];
  metrics: ModelMetrics | null;
  perClass?: readonly ClassMetrics[] | null;
  instances?: readonly number[] | null;
}

const LOOKALIKES = [
  ['bolt', 'screw', 'pin', 'rivet'], ['nut', 'washer', 'bearing'], ['circle', 'hexagon'],
  ['square', 'triangle', 'star', 'cross'], ['car', 'truck', 'bus', 'train'], ['bicycle', 'motorcycle'],
  ['cat', 'dog', 'teddy bear'], ['horse', 'cow', 'sheep', 'elephant'], ['cup', 'bowl', 'wine glass', 'vase', 'bottle'],
  ['chair', 'couch', 'bench', 'bed'], ['laptop', 'tv', 'keyboard', 'cell phone', 'remote'],
  ['handbag', 'backpack', 'suitcase'], ['orange', 'apple', 'banana', 'donut', 'cake'],
];

const GRID = 100;

/** 101-point monotone interpolated PR curve whose mean precision equals `ap` to four decimals. */
function prCurve(ap: number, recall: number, r: () => number): number[] {
  const pmax = clamp(0.985 + (r() - 0.5) * 0.02, 0.9, 1);
  const rmax = Math.max(clamp(recall + (1 - recall) * (0.35 + r() * 0.3), 0.05, 0.995), Math.min(0.999, ap / (0.97 * pmax)));
  const s = clamp(1.2 * (1 - clamp(ap / (pmax * rmax), 0.02, 0.97)), 0.02, 0.3) * (0.7 + 0.6 * r());
  const wiggle = Array.from({ length: GRID + 1 }, (_, i) => 1 + (r() - 0.5) * 0.03 * Math.sin((i / GRID) * Math.PI));
  const curve = (k: number, lift: number) => {
    const p = wiggle.map((w, i) => {
      const t = i / GRID / rmax;
      const y = t > 1 ? 0 : clamp(pmax * (1 - s * t) * (1 - t ** k) * w, 0, 1);
      return y + (1 - y) * lift;
    });
    for (let i = GRID - 1; i >= 0; i--) p[i] = Math.max(p[i]!, p[i + 1]!);
    return p.map(r4);
  };
  const solve = (f: (v: number) => number[], lo: number, hi: number, geometric: boolean) => {
    for (let i = 0; i < 80; i++) {
      const mid = geometric ? Math.sqrt(lo * hi) : (lo + hi) / 2;
      if (mean(f(mid)) < ap) lo = mid;
      else hi = mid;
    }
    return f(hi);
  };
  const K_MAX = 1e4;
  return mean(curve(K_MAX, 0)) >= ap ? solve((k) => curve(k, 0), 1e-4, K_MAX, true) : solve((l) => curve(K_MAX, l), 0, 1, false);
}

/** Trapezoid area under a curve (for tests). */
export function area(curve: { x: number; y: number }[]): number {
  let s = 0;
  for (let i = 1; i < curve.length; i++) s += ((curve[i]!.x - curve[i - 1]!.x) * (curve[i]!.y + curve[i - 1]!.y)) / 2;
  return s;
}

export function synthEvaluation(input: EvaluationInput): Evaluation {
  const n = input.classes.length;
  const seed = hash(input.seed);
  const m = input.metrics ?? { map50: 0.5, map50_95: 0.35, precision: 0.6, recall: 0.5 };

  let perClass: Omit<ClassEvaluation, 'instances'>[];
  if (input.perClass && input.perClass.length === n) {
    perClass = input.perClass.map((c) => ({ class: c.class, ap50: c.map50, ap50_95: c.map50_95, precision: c.precision, recall: c.recall }));
  } else {
    const r = rng(seed + 17);
    const raw = Array.from({ length: n }, () => (r() + r() + r() - 1.5) * 0.28);
    const rawMean = mean(raw);
    const dev = raw.map((d) => d - rawMean);
    const up = Math.min((0.995 - m.map50) / m.map50, (0.98 - m.map50_95) / m.map50_95);
    const down = Math.min(1 - 0.02 / m.map50, 1 - 0.01 / m.map50_95);
    const room = dev.reduce((k, d) => (d > 0 ? Math.min(k, up / d) : d < 0 ? Math.min(k, down / -d) : k), 1);
    perClass = dev.map((d, c) => {
      const e = 1 + room * d;
      return {
        class: c, ap50: r4(m.map50 * e), ap50_95: r4(m.map50_95 * e),
        precision: r4(clamp(m.precision * (0.6 + 0.4 * e) + (r() - 0.5) * 0.03, 0.05, 0.995)),
        recall: r4(clamp(m.recall * (0.55 + 0.45 * e) + (r() - 0.5) * 0.03, 0.05, 0.99)),
      };
    });
  }

  const rInst = rng(seed + 29);
  const instances = Array.from({ length: n }, (_, c) => {
    const given = input.instances?.[c];
    return given !== undefined ? Math.max(0, Math.round(given)) : Math.round(((n > 20 ? 2600 : 600) / (1 + c * (n > 20 ? 0.18 : 0.12))) * (0.7 + 0.6 * rInst()));
  });

  const curves = perClass.map((c, i) => prCurve(c.ap50, c.recall, rng(seed + 101 + i * 7919)).map((y, j) => ({ x: j / GRID, y })));
  const meanCurve = Array.from({ length: GRID + 1 }, (_, i) => ({ x: i / GRID, y: r4(mean(curves.map((cv) => cv[i]!.y))) }));

  const confusion = Array.from({ length: n + 1 }, () => new Array<number>(n + 1).fill(0));
  const r = rng(seed + 43);
  const groups = input.classes.map((name) => LOOKALIKES.findIndex((g) => g.includes(name)));
  for (let t = 0; t < n; t++) {
    const N = instances[t]!;
    const tp = Math.round(N * perClass[t]!.recall);
    confusion[t]![t] = tp;
    const missed = N - tp;
    const weights = input.classes.map((_, p) => (p === t ? 0 : groups[t]! >= 0 && groups[t] === groups[p] ? 1 + r() : r() < 2.5 / Math.max(2, n) ? 0.25 * r() : 0));
    const wsum = weights.reduce((a, b) => a + b, 0);
    const share = wsum > 0 ? (groups[t]! >= 0 ? 0.42 : 0.18) : 0;
    let confused = 0;
    if (wsum > 0) {
      for (let p = 0; p < n; p++) {
        if (p === t) continue;
        const k = Math.round((missed * share * weights[p]!) / wsum);
        confusion[t]![p] = k;
        confused += k;
      }
    }
    confusion[t]![n] = Math.max(0, missed - confused);
  }
  for (let p = 0; p < n; p++) {
    let predicted = 0;
    let wrongClass = 0;
    for (let t = 0; t < n; t++) {
      predicted += confusion[t]![p]!;
      if (t !== p) wrongClass += confusion[t]![p]!;
    }
    const prec = perClass[p]!.precision;
    confusion[n]![p] = Math.max(0, Math.round((predicted * (1 - prec)) / Math.max(0.05, prec)) - wrongClass);
  }

  return { perClass: perClass.map((c, i) => ({ ...c, instances: instances[i]! })), curves, mean: meanCurve, confusion };
}

export function toModelEval(ev: Evaluation, images: number): ModelEval {
  const pr = ev.curves.map((curve, c) => {
    const recall = curve.map((p) => p.x);
    const precision = curve.map((p) => p.y);
    for (let i = precision.length - 2; i >= 0; i--) precision[i] = Math.max(precision[i]!, precision[i + 1]!);
    const rounded = precision.map(r4);
    return { class: c, recall, precision: rounded, ap50: r4(mean(rounded)) };
  });
  return {
    pr,
    confusion: ev.confusion.map((row, r) => row.map((v, c) => (r === row.length - 1 && c === row.length - 1 ? 0 : Math.round(v)))),
    per_class: ev.perClass.map((c) => ({ class: c.class, map50: pr[c.class]?.ap50 ?? c.ap50, map50_95: c.ap50_95, precision: c.precision, recall: c.recall })),
    images,
  };
}
