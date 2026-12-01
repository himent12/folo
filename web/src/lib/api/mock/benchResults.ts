// Deterministic benchmark result synthesis (docs/BENCH.md) derived with `$lib/bench/score` so every axis reconciles.

import type {
  BenchAccuracy, BenchCalibration, BenchCalibrationBin, BenchConditionResult, BenchDetection, BenchImage,
  BenchLabelPoint, BenchLocalization, BenchPlan, BenchRobustness, BenchScore, BenchSelfLabeling,
} from '../types';
import {
  axisScores, conditionRetention, expectedCalibrationError, f1, histogramMeanIou, labelOperatingPoint,
  localizationAxis, readiness, retention, robustnessAxis, scoreTotal,
} from '../../bench/score';
import { TARGET_PRECISION } from '../../bench/rules';
import { HARDNESS } from './benchCatalog';
import { hash, rng } from './rng';
import { clamp, matchDetections, mean, predictBoxes, r2, r4 } from './util';

export interface Skill {
  map: number;
  fragility: number;
  fragile?: Partial<Record<string, number>>;
  ece: number;
  iou: number;
  selfRecall: number;
  labelCurve?: number;
  calibration?: 'mixed' | 'none';
  point?: { precision: number; recall: number };
}

export interface ResultInput {
  benchId: string;
  entryId: string;
  classes: number;
  plan: BenchPlan;
  benchImages: number;
  images: readonly Pick<BenchImage, 'width' | 'height' | 'boxes'>[];
  conditions: boolean;
  conditionsRun?: readonly string[] | null;
  scored: boolean;
  missing: ReadonlySet<number>;
  skill: Skill;
}

export interface GeneratedResult {
  accuracy: BenchAccuracy;
  robustness: BenchRobustness | null;
  calibration: BenchCalibration | null;
  localization: BenchLocalization;
  self_labeling: BenchSelfLabeling;
  score: BenchScore;
}

const SMALL = 32 * 32;
const LARGE = 96 * 96;

export function generateResult(input: ResultInput): GeneratedResult {
  const r = rng(hash(`result:${input.benchId}:${input.entryId}`));
  const jitter = (amp: number) => (r() - 0.5) * 2 * amp;
  const truths = new Array<number>(input.classes).fill(0);
  let small = 0;
  let medium = 0;
  let large = 0;
  for (const im of input.images)
    for (const b of im.boxes) {
      truths[b.class] = (truths[b.class] ?? 0) + 1;
      const a = (b.x2 - b.x1) * (b.y2 - b.y1);
      if (a < SMALL) small++;
      else if (a > LARGE) large++;
      else medium++;
    }
  const T = truths.reduce((a, b) => a + b, 0);
  const s = input.skill;

  // Accuracy
  const present = truths.map((n, c) => (n > 0 ? c : -1)).filter((c) => c >= 0);
  const known = present.filter((c) => !input.missing.has(c));
  const spread = known.map(() => jitter(0.16));
  const shift = mean(spread);
  const ap = new Map(known.map((c, i) => [c, r4(clamp(s.map * (1 + (spread[i]! - shift)), 0.01, 0.97))]));
  const per_class = present.map((c) => {
    const a = ap.get(c) ?? 0;
    return { class: c, truths: truths[c]!, map50_95: a, map50: a > 0 ? r4(clamp(a * 1.36 + 0.07, 0, 0.995)) : 0 };
  });
  const map50_95 = r4(mean(per_class.map((p) => p.map50_95)));
  const map50 = r4(mean(per_class.map((p) => p.map50)));
  const map75 = r4(clamp(mean(per_class.map((p) => (p.map50_95 > 0 ? p.map50_95 * 1.07 - 0.015 : 0))), 0, map50));
  const share = present.length ? known.length / present.length : 0;
  const precision = r4(clamp((0.46 + map50_95 * 0.72) * (0.5 + 0.5 * share)));
  const recall = r4(clamp((0.34 + map50_95 * 0.82) * share));
  const hw = 1.2 * Math.sqrt((map50_95 * (1 - map50_95)) / Math.max(1, input.images.length)) + 0.004;
  const skew = r() < 0.4 ? 1 : 0.75 + 0.5 * r();
  const accuracy: BenchAccuracy = {
    map50_95, ci95: [r4(clamp(map50_95 - hw * skew)), r4(clamp(map50_95 + hw / skew))],
    map50, map75, precision, recall, f1: r4(f1(precision, recall)),
    best_conf: input.scored ? r2(0.24 + r() * 0.24) : 1,
    map_small: small ? r4(clamp(map50_95 * 0.58 + jitter(0.02))) : null,
    map_medium: medium ? r4(clamp(map50_95 * 1.02 + jitter(0.02))) : null,
    map_large: large ? r4(clamp(map50_95 * 1.16 + jitter(0.02))) : null,
    per_class,
  };

  // Robustness
  let robustness: BenchRobustness | null = null;
  const ran = input.conditions ? input.plan.conditions.filter((c) => !input.conditionsRun || input.conditionsRun.includes(c.condition)) : [];
  if (ran.length) {
    const conditions: BenchConditionResult[] = ran.map((c) => {
      const hard = (HARDNESS[c.condition] ?? 0.4) * s.fragility * (s.fragile?.[c.condition] ?? 1);
      const points = c.severities.map((sev) => {
        const keep = clamp(1 - hard * (sev / 5) ** 1.35 + jitter(0.015), 0.02, 1.03);
        const m = r4(map50_95 * keep);
        return { severity: sev, map50_95: m, map50: r4(clamp(map50 * keep ** 0.85, 0, 0.995)), retention: r4(retention(m, map50_95)) };
      });
      return { condition: c.condition, weight: c.weight, retention: r4(conditionRetention(points)), points };
    });
    robustness = { retention: r4(robustnessAxis(conditions) ?? 0), conditions };
  }

  // Calibration
  let calibration: BenchCalibration | null = null;
  const detections = Math.round(T * 1.7 + input.images.length * 0.6);
  if (input.scored && detections > 0 && s.calibration !== 'none') {
    let bins: BenchCalibrationBin[];
    if (s.calibration === 'mixed') {
      bins = [0, 0.34, 0.26, 0.17, 0.1, 0.06, 0.035, 0.02, 0.01, 0.005].map((w, b) => {
        const count = b ? Math.max(3, Math.round(detections * w)) : 0;
        const conf = r4(b / 10 + 0.05 + jitter(0.01));
        const off = b <= 4 ? 0.07 + jitter(0.01) : -(0.12 + 0.05 * (b - 5));
        return { lo: b / 10, hi: (b + 1) / 10, count, confidence: count ? conf : null, precision: count ? r4(clamp(conf + off, 0.01, 0.995)) : null };
      });
    } else {
      const raw = [0, 0.21, 0.15, 0.11, 0.09, 0.08, 0.08, 0.08, 0.1, 0.1].map((w, b) => ({ b, n: Math.round(detections * w), conf: b ? r4(b / 10 + 0.05 + jitter(0.015)) : 0 }));
      const gaps = raw.map((x) => (x.n ? x.conf - 0.35 : 0));
      const n = raw.reduce((a, x) => a + x.n, 0);
      const k = s.ece / Math.max(1e-6, raw.reduce((a, x, i) => a + (x.n / n) * Math.abs(gaps[i]!), 0));
      bins = raw.map((x, i) => ({
        lo: x.b / 10, hi: (x.b + 1) / 10, count: x.n,
        confidence: x.n ? x.conf : null,
        precision: x.n ? r4(clamp(x.conf - k * gaps[i]! + jitter(0.006), 0.01, 0.995)) : null,
      }));
    }
    calibration = { ece: r4(expectedCalibrationError(bins)), detections: bins.reduce((a, x) => a + x.count, 0), bins };
  }

  // Localization
  const matches = Math.round(T * clamp(recall * 1.05));
  const wts = Array.from({ length: 10 }, (_, i) => Math.exp(-(((0.525 + i * 0.05 - (s.iou + 0.015)) / 0.09) ** 2)));
  const wsum = wts.reduce((a, b) => a + b, 0);
  const histogram = wts.map((w) => Math.floor((matches * w) / wsum));
  const peak = wts.indexOf(Math.max(...wts));
  histogram[peak] = histogram[peak]! + (matches - histogram.reduce((a, b) => a + b, 0));
  const meanIou = histogramMeanIou(histogram);
  const localization: BenchLocalization = { mean_iou: meanIou === null ? null : r4(meanIou), matches, histogram };

  // Self-labeling
  let curve: BenchLabelPoint[];
  if (!input.scored) {
    const p = s.point ?? { precision: 0.9, recall: 0.5 };
    const rec = r4(clamp(p.recall * share));
    curve = [{ confidence: 0, precision: r4(p.precision), recall: rec, labels: Math.round((T * rec) / Math.max(0.01, p.precision)) }];
  } else {
    const rmax = clamp(0.52 + map50_95 * 0.72, 0, 0.97) * share;
    const b = s.labelCurve ?? 1.6;
    const target = s.selfRecall * share;
    const pmin = 0.3;
    const pmax = target > 0 ? 0.985 : 0.86;
    const t0 = target > 0 && target < rmax ? 1 - (target / rmax) ** (1 / b) : 0;
    const q = (TARGET_PRECISION + 0.0006 - pmin) / (pmax - pmin);
    const width = 0.08;
    const c = target > 0 ? t0 - width * Math.log(q / (1 - q)) : 0.55;
    curve = Array.from({ length: 101 }, (_, i) => {
      const t = i / 100;
      const rec = r4(rmax * (1 - t) ** b);
      const prec = pmin + (pmax - pmin) / (1 + Math.exp(-(t - c) / width));
      const labels = rec > 0 ? Math.round((T * rec) / prec) : 0;
      return { confidence: t, precision: labels > 0 ? r4(prec) : null, recall: labels > 0 ? rec : 0, labels };
    });
  }
  const op = labelOperatingPoint(curve);
  const selfRecall = op.point?.recall ?? 0;
  const at = op.point ?? curve[0]!;
  const self_labeling: BenchSelfLabeling = {
    target_precision: TARGET_PRECISION, threshold: op.threshold, precision: at.precision ?? 0, recall: selfRecall,
    mean_iou: matches > 0 && localization.mean_iou !== null && at.labels > 0 ? r4(clamp(localization.mean_iou + (op.point ? 0.012 : -0.008), 0.5, 1)) : null,
    labels_per_image: r2(at.labels / Math.max(1, input.images.length)), labels: at.labels, readiness: readiness(selfRecall), curve,
  };

  // Score
  const axes = axisScores({
    accuracy: map50_95, robustness: robustness ? robustness.retention : null,
    self_labeling: r4(selfRecall), calibration: calibration ? r4(1 - calibration.ece) : null,
    localization: r4(localizationAxis(localization.mean_iou)),
  });
  const partial =
    (input.plan.conditions.length > 0 && !robustness) || !calibration || input.images.length < input.benchImages ||
    (!!robustness && robustness.conditions.length < input.plan.conditions.length);
  return { accuracy, robustness, calibration, localization, self_labeling, score: { total: r2(scoreTotal(axes)), partial, axes } };
}

export function imageDetections(
  image: Pick<BenchImage, 'width' | 'height' | 'boxes'>,
  o: { quality: number; seed: number; classes: number; missing: ReadonlySet<number>; bestConf: number; scored: boolean },
): { detections: BenchDetection[]; missed: number; wrong: number } {
  const known = image.boxes.filter((b) => !o.missing.has(b.class));
  const detections: BenchDetection[] = predictBoxes(known, image.width, image.height, o.quality, o.seed, o.classes)
    .filter((b) => !o.missing.has(b.class) && b.score >= (o.scored ? o.bestConf : 0.32))
    .map(({ class: c, x1, y1, x2, y2, score }) => ({ class: c, x1, y1, x2, y2, score: o.scored ? score : 1 }))
    .sort((a, b) => b.score - a.score);
  const { right, matched } = matchDetections(image.boxes, detections);
  return { detections, missed: image.boxes.length - matched, wrong: detections.length - right };
}
