// Operating point and server-calibrated threshold helpers for Model Detail (`#/models/<id>`).
import type { Evaluation } from '$lib/api/evaluation';
import type { ThresholdCalibration } from '$lib/api/types';
import { downloadText, safeFilename, toJson } from '$lib/tableExport';
import { roundConf, type PerClassConfMap } from '../playground/perClassConf';

export const THRESHOLD_CALIBRATION_FEATURE = 'threshold_calibration';

export interface ModelOperatingSummary {
  globalConf: number;
  macroF1: number;
  classCount: number;
}

export interface ModelClassThreshold {
  class: number;
  name: string;
  best_conf: number;
  best_f1: number;
  precision: number;
  recall: number;
  truths: number;
  preds: number;
}

/** Matches `folo_vision::ThresholdCalibration` (with human-readable `name` per class). */
export interface ModelThresholdCalibration {
  global: { best_conf: number; best_f1: number; precision: number; recall: number };
  macro_f1: number;
  per_class: ModelClassThreshold[];
}

export interface ServerModelCalibration {
  payload: ModelThresholdCalibration;
  perClassConf: PerClassConfMap;
}

const isUnit = (v: number | null | undefined): v is number => typeof v === 'number' && Number.isFinite(v) && v >= 0 && v <= 1;
const clamp01 = (v: number) => (Number.isFinite(v) ? Math.max(0, Math.min(1, v)) : 0);
const roundTo = (v: number, scale: number) => Math.round(clamp01(v) * scale) / scale;
const nonNegInt = (v: number) => Math.max(0, Math.round(Number.isFinite(v) ? v : 0));

/** Summarizes the evaluator's measured global operating point from `GET /api/models/{id}/eval`. */
export function buildModelOperatingPoint(ev: Evaluation): ModelOperatingSummary | null {
  if (!isUnit(ev.bestF1Conf)) return null;
  const byClass = new Map<number, (typeof ev.perClass)[number]>();
  for (const c of ev.perClass) {
    if (Number.isInteger(c.class) && c.class >= 0 && Number.isFinite(c.instances) && c.instances > 0 && !byClass.has(c.class)) {
      byClass.set(c.class, c);
    }
  }
  const evaluated = [...byClass.values()];
  if (!evaluated.length) return null;
  const f1Sum = evaluated.reduce((s, c) => {
    const p = clamp01(c.precision);
    const r = clamp01(c.recall);
    return s + (p + r > 0 ? (2 * p * r) / (p + r) : 0);
  }, 0);
  return { globalConf: roundConf(roundTo(ev.bestF1Conf, 1000)), macroF1: roundTo(f1Sum / evaluated.length, 10_000), classCount: evaluated.length };
}

/** Formats a server-computed `ThresholdCalibration` from `POST /api/val` for JSON download and Playground handoff. */
export function formatServerCalibration(
  cal: ThresholdCalibration | undefined | null,
  classes: readonly string[],
): ServerModelCalibration | null {
  if (!cal || !isUnit(cal.global?.best_conf)) return null;
  const byClass = new Map<number, (typeof cal.per_class)[number]>();
  for (const c of cal.per_class ?? []) {
    if (Number.isInteger(c.class) && c.class >= 0 && isUnit(c.best_conf) && !byClass.has(c.class)) byClass.set(c.class, c);
  }
  const sorted = [...byClass.values()].sort((a, b) => a.class - b.class);
  if (!sorted.length) return null;

  const perClassConf: PerClassConfMap = {};
  const per_class: ModelClassThreshold[] = sorted.map((c) => {
    const best_conf = roundConf(c.best_conf);
    perClassConf[c.class] = best_conf;
    return {
      class: c.class,
      name: c.name ?? classes[c.class] ?? `class ${c.class}`,
      best_conf,
      best_f1: roundTo(c.best_f1, 10_000),
      precision: roundTo(c.precision, 10_000),
      recall: roundTo(c.recall, 10_000),
      truths: nonNegInt(c.truths),
      preds: nonNegInt(c.preds),
    };
  });

  return {
    payload: {
      global: {
        best_conf: roundConf(cal.global.best_conf),
        best_f1: roundTo(cal.global.best_f1, 10_000),
        precision: roundTo(cal.global.precision, 10_000),
        recall: roundTo(cal.global.recall, 10_000),
      },
      macro_f1: roundTo(cal.macro_f1, 10_000),
      per_class,
    },
    perClassConf,
  };
}

/** Downloads `calibration.payload` as `<model-name>-thresholds.json`. */
export function downloadModelThresholds(modelName: string, calibration: ServerModelCalibration): boolean {
  const filename = safeFilename(`${modelName || 'model'}-thresholds`, 'json');
  return downloadText(toJson(calibration.payload), filename, 'application/json;charset=utf-8', 'model-thresholds');
}
