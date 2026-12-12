// Pure helpers for Model Detail (`#/models/<id>`): confusion ranking, PR curves, epoch provenance, CLI builders, and calibrated thresholds.
import type { ClassEvaluation, Evaluation } from '$lib/api/evaluation';
import type { Epoch, ExportFormat, Model, OnnxSwitches, Run, ThresholdCalibration } from '$lib/api/types';
import { atBestF1, metric } from '$lib/format';
import { downloadText, safeFilename, toJson } from '$lib/tableExport';
import { quote, weightsRef } from '$lib/trainCli';
import { roundConf, type PerClassConfMap } from '../playground/perClassConf';

// --- Confusion matrix & PR curves ---

export interface ConfusionEntry { kind: 'confused' | 'missed'; r: number; c: number; count: number; total: number; v: number; }

/** Row/column of model class `cls` in a full or reduced confusion matrix, or null when folded into Other. */
export const cmIndex = (cls: number, ids: readonly number[] | undefined): number | null =>
  cls < 0 ? null : !ids ? cls : (i => (i >= 0 ? i : null))(ids.indexOf(cls));

/** Strongest confusions and misses of an (n+1)x(n+1) matrix (last row/col background), ranked by true-class share. */
export function rankConfusions(conf: readonly (readonly number[])[], limit = 8, minRow = 20): ConfusionEntry[] {
  const k = conf.length - 1;
  const out: ConfusionEntry[] = [];
  for (let r = 0; r < k; r++) {
    const row = conf[r] ?? [];
    const total = row.reduce((a, b) => a + b, 0);
    if (total < minRow) continue;
    for (let c = 0; c <= k; c++) {
      const count = row[c] ?? 0;
      if (c !== r && count > 0) out.push({ kind: c === k ? 'missed' : 'confused', r, c, count, total, v: count / total });
    }
  }
  return out.sort((a, b) => b.v - a.v || b.count - a.count).slice(0, limit);
}

/** Drops zero-precision padding at the tail of a PR curve past its maximum recall. */
export function trimPrTail<P extends { y: number }>(points: readonly P[]): P[] {
  let end = points.length;
  while (end > 0 && !(points[end - 1]!.y > 0)) end--;
  return points.slice(0, end);
}

/** Case-insensitive substring match of a class name against a filter query (empty matches all). */
export const matchesClass = (name: string, query: string): boolean => {
  const q = query.trim().toLowerCase();
  return !q || name.toLowerCase().includes(q);
};

/** Interpolated precision of a PR curve at recall `r` (best precision at any recall >= r). */
export function precisionAt(curve: readonly { x: number; y: number }[], r: number): number {
  let best = 0;
  for (const p of curve) if (p.x >= r - 1e-9 && p.y > best) best = p.y;
  return best;
}

/** Per-recall quantile band across many PR curves. */
export function prEnvelope(curves: readonly (readonly { x: number; y: number }[])[], lo = 0.1, hi = 0.9, steps = 101) {
  const [lower, upper]: [{ x: number; y: number }[], { x: number; y: number }[]] = [[], []];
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
export const classMetrics = (c: ClassEvaluation) => [{ label: 'Precision', value: metric(c.precision) }, { label: 'Recall', value: metric(c.recall) }];

/** Operating point caption naming `bestF1Conf` when reported; `iou` appends ", IoU 0.50". */
export function prContext(ev: Evaluation, iou = true): string | null {
  const { bestF1Conf } = ev;
  if (bestF1Conf != null && !buildModelOperatingPoint(ev)) return null;
  const at = bestF1Conf != null && Number.isFinite(bestF1Conf) ? atBestF1(bestF1Conf) : 'at the confidence that maximises mean F1';
  return iou ? `${at}, IoU 0.50` : at;
}

// --- Epoch provenance ---

/** True for a run's `last.folo` model. */
export const isLast = (m: Pick<Model, 'id'>) => m.id.endsWith('-last');

/** Epochs a run finished (null when unknown). Completed/stopped runs trust checkpoint-backed `Run.epoch`. */
export function finishedEpochs(run: Pick<Run, 'status' | 'epoch'>, epochs: readonly Pick<Epoch, 'epoch'>[] | null | undefined): number | null {
  if (run.status === 'completed' || run.status === 'stopped') return run.epoch > 0 ? run.epoch : null;
  if (!epochs) return null;
  let n = 0;
  for (const e of epochs) if (e.epoch > n) n = e.epoch;
  return n > 0 && run.epoch <= n ? n : null;
}

/** Details "Trained for" summary: finished epochs vs planned count, or planned when finished count is unknown. */
export function trainedFor(m: Pick<Model, 'run_id' | 'trained_with'>, run: Pick<Run, 'id'> | null | undefined, done: number | null): string | null {
  const t = m.trained_with;
  if (!t) return null;
  const [unit, plannedStr, ran] = [t.epochs === 1 ? 'epoch' : 'epochs', t.epochs.toLocaleString('en-US'), run && m.run_id === run.id ? done : null];
  if (ran === null) return `${plannedStr} ${unit} planned at ${t.imgsz} px`;
  return ran < t.epochs ? `${ran.toLocaleString('en-US')} of ${plannedStr} ${unit} at ${t.imgsz} px` : `${plannedStr} ${unit} at ${t.imgsz} px`;
}

/** Provenance label ("best epoch 1 of 5", "last finished epoch, 2 of 5", etc.), or null when unavailable. */
export function weightsEpoch(m: Pick<Model, 'id' | 'run_id'>, run: Pick<Run, 'id' | 'epochs' | 'best'> | null | undefined, done: number | null): string | null {
  if (!run || m.run_id !== run.id) return null;
  const best = run.best?.epoch ?? null;
  if (isLast(m)) return done === null ? 'last finished epoch' : `${done >= run.epochs ? 'last epoch' : 'last finished epoch'}, ${done} of ${run.epochs}${best === done ? ', same weights as best' : ''}`;
  return best === null ? null : `best epoch ${best} of ${run.epochs}${done !== null && best === done ? ', same weights as last' : ''}`;
}

// --- CLI command builders ---

export type OnnxDynamicAxes = 'static' | 'batch' | 'hw' | 'full';
export type PredictSnippetMode = 'standard' | 'sahi' | 'tta' | 'track';
export type QuantizePreset = 'auto' | 'accurate' | 'p5-tail' | 'none';
export interface ModelCliResult { line: string; placeholder: string | null; }

export const ONNX_AXES_OPTIONS: readonly { value: OnnxDynamicAxes; label: string; desc: string }[] = [
  { value: 'static', label: 'Static', desc: 'Fixed batch 1 and training H×W.' },
  { value: 'batch', label: 'Batch', desc: 'Symbolic batch, fixed H×W (`--dynamic-batch`).' },
  { value: 'hw', label: 'H×W', desc: 'Fixed batch 1, symbolic H×W in multiples of 32 (`--dynamic-hw`).' },
  { value: 'full', label: 'Full', desc: 'Symbolic batch, height and width (`--dynamic`).' },
];
export const PREDICT_SNIPPET_OPTIONS: readonly { value: PredictSnippetMode; label: string; desc: string }[] = [
  { value: 'standard', label: 'Standard', desc: 'Single-pass inference on images or a folder.' },
  { value: 'sahi', label: 'SAHI tiled', desc: 'Overlapping 640 px crops (`--tile 640 --tile-overlap 0.2`) for small objects.' },
  { value: 'tta', label: 'TTA', desc: 'Multi-scale + horizontal flip ensembling (`--tta`).' },
  { value: 'track', label: 'ByteTrack', desc: 'Multi-object tracking across ordered frames (`--track`).' },
];
export const QUANTIZE_PRESET_OPTIONS: readonly { value: QuantizePreset; label: string; desc: string }[] = [
  { value: 'auto', label: 'Auto 5%', desc: 'Sensitivity-ranked selective f32 (`--f32-policy auto --max-f32-macs 0.05 --sqnr-threshold 35`). Run with `folo predict --precision int8`.' },
  { value: 'accurate', label: '10% f32', desc: 'Higher-sensitivity selective f32 budget (`--max-f32-macs 0.10 --sqnr-threshold 40`) to protect accuracy on hard layers.' },
  { value: 'p5-tail', label: 'P5 tail', desc: 'Keep `neck.out5.*` in f32 (`--f32-policy p5-tail`) and quantize all other eligible convs to int8.' },
  { value: 'none', label: 'Full int8', desc: 'Quantize every eligible backbone and neck conv to int8 (`--f32-policy none`).' },
];

const flagPart = (flag: string, value: string) => (value.startsWith('-') ? quote(`${flag}=${value}`) : `${flag} ${quote(value)}`);
const modelFlag = (model: Model) => {
  const ref = weightsRef(model.id, model);
  return ref.kind === 'placeholder' ? { part: `--model ${ref.value}`, placeholder: ref.file } : { part: flagPart('--model', ref.value), placeholder: null };
};
const AXES_FLAG: Partial<Record<OnnxDynamicAxes, string>> = { full: '--dynamic', batch: '--dynamic-batch', hw: '--dynamic-hw' };
const PREDICT_FLAGS: Record<PredictSnippetMode, readonly string[]> = { standard: [], sahi: ['--tile', '640', '--tile-overlap', '0.2'], tta: ['--tta'], track: ['--track'] };
const QUANTIZE_FLAGS: Record<QuantizePreset, readonly string[]> = {
  auto: ['--f32-policy', 'auto', '--max-f32-macs', '0.05', '--sqnr-threshold', '35'],
  accurate: ['--f32-policy', 'auto', '--max-f32-macs', '0.10', '--sqnr-threshold', '40'],
  'p5-tail': ['--f32-policy', 'p5-tail'],
  none: ['--f32-policy', 'none'],
};

/** Converts UI ONNX export options into the server's `OnnxSwitches` payload. */
export function onnxSwitchesForRequest(opts: { decode: boolean; half: boolean; axes: OnnxDynamicAxes; supportsSplitAxes: boolean }): OnnxSwitches {
  const base = { decode: opts.decode, half: opts.half };
  if (opts.axes === 'full') return { ...base, dynamic: true };
  if (opts.supportsSplitAxes && (opts.axes === 'batch' || opts.axes === 'hw')) return { ...base, dynamic: false, dynamic_batch: opts.axes === 'batch', dynamic_hw: opts.axes === 'hw' };
  return { ...base, dynamic: false };
}

/** Builds a copy-ready `folo export` command. */
export function buildExportCli(model: Model, opts: { format: ExportFormat; decode: boolean; half: boolean; axes: OnnxDynamicAxes }): ModelCliResult {
  const { part, placeholder } = modelFlag(model);
  const parts = ['folo export', part, '--format', opts.format];
  if (opts.format === 'onnx') {
    if (opts.decode) parts.push('--decode');
    if (AXES_FLAG[opts.axes]) parts.push(AXES_FLAG[opts.axes]!);
    if (opts.half) parts.push('--half');
  }
  return { line: parts.join(' '), placeholder };
}

/** Builds a copy-ready `folo val` command, optionally with `--save-thresholds`. */
export function buildValCli(model: Model, opts?: { datasetPath?: string | null; split?: string | null; saveThresholds?: boolean; thresholdsPath?: string }): ModelCliResult {
  const { part, placeholder } = modelFlag(model);
  const parts = ['folo val', part, opts?.datasetPath ? flagPart('--data', opts.datasetPath) : '--data <dataset>'];
  if (opts?.split && opts.split !== 'val') parts.push('--split', opts.split);
  if (opts?.saveThresholds !== false) parts.push(flagPart('--save-thresholds', opts?.thresholdsPath?.trim() || 'thresholds.json'));
  return { line: parts.join(' '), placeholder };
}

/** Builds a copy-ready `folo predict` snippet with optional `--thresholds`. */
export function buildPredictCli(model: Model, mode: PredictSnippetMode, opts?: { thresholdsPath?: string | null }): ModelCliResult {
  const { part, placeholder } = modelFlag(model);
  const parts = ['folo predict', part, mode === 'track' ? '<frames_dir>' : '<images>'];
  if (opts?.thresholdsPath) parts.push(flagPart('--thresholds', opts.thresholdsPath));
  parts.push(...PREDICT_FLAGS[mode]);
  return { line: parts.join(' '), placeholder };
}

/** Builds a copy-ready `folo quantize` int8 calibration command. */
export const buildQuantizeCli = (model: Model, preset: QuantizePreset): ModelCliResult => {
  const { part, placeholder } = modelFlag(model);
  return { line: ['folo quantize', part, '--data', '<dataset>', ...QUANTIZE_FLAGS[preset]].join(' '), placeholder };
};

// --- Calibrated thresholds ---

export const THRESHOLD_CALIBRATION_FEATURE = 'threshold_calibration';
export interface ModelOperatingSummary { globalConf: number; macroF1: number; classCount: number; }
export interface ModelClassThreshold { class: number; name: string; best_conf: number; best_f1: number; precision: number; recall: number; truths: number; preds: number; }
/** Matches `folo_vision::ThresholdCalibration` (with human-readable `name` per class). */
export interface ModelThresholdCalibration {
  global: { best_conf: number; best_f1: number; precision: number; recall: number };
  macro_f1: number;
  per_class: ModelClassThreshold[];
}
export interface ServerModelCalibration { payload: ModelThresholdCalibration; perClassConf: PerClassConfMap; }

const isUnit = (v: number | null | undefined): v is number => typeof v === 'number' && Number.isFinite(v) && v >= 0 && v <= 1;
const clamp01 = (v: number) => (Number.isFinite(v) ? Math.max(0, Math.min(1, v)) : 0);
const roundTo = (v: number, scale: number) => Math.round(clamp01(v) * scale) / scale;
const nonNegInt = (v: number) => Math.max(0, Math.round(Number.isFinite(v) ? v : 0));

/** Summarizes the evaluator's measured global operating point from `GET /api/models/{id}/eval`. */
export function buildModelOperatingPoint(ev: Evaluation): ModelOperatingSummary | null {
  if (!isUnit(ev.bestF1Conf)) return null;
  const byClass = new Map<number, (typeof ev.perClass)[number]>();
  for (const c of ev.perClass) {
    if (Number.isInteger(c.class) && c.class >= 0 && Number.isFinite(c.instances) && c.instances > 0 && !byClass.has(c.class)) byClass.set(c.class, c);
  }
  const evaluated = [...byClass.values()];
  if (!evaluated.length) return null;
  const f1Sum = evaluated.reduce((s, c) => {
    const [p, r] = [clamp01(c.precision), clamp01(c.recall)];
    return s + (p + r > 0 ? (2 * p * r) / (p + r) : 0);
  }, 0);
  // With no correct detections every cutoff ties at zero. The evaluator can
  // report 1.00, but applying that cutoff would hide almost all predictions.
  if (f1Sum === 0) return null;
  return { globalConf: roundConf(roundTo(ev.bestF1Conf, 1000)), macroF1: roundTo(f1Sum / evaluated.length, 10_000), classCount: evaluated.length };
}

/** Formats a server-computed `ThresholdCalibration` from `POST /api/val` for JSON download and Playground handoff. */
export function formatServerCalibration(cal: ThresholdCalibration | undefined | null, classes: readonly string[]): ServerModelCalibration | null {
  if (!cal || !isUnit(cal.global?.best_conf) || !isUnit(cal.global.best_f1) || cal.global.best_f1 === 0) return null;
  const byClass = new Map<number, (typeof cal.per_class)[number]>();
  for (const c of cal.per_class ?? []) {
    // A zero-F1 class has no measured optimum. Leave it on the global cutoff.
    if (!isUnit(c.best_f1) || c.best_f1 === 0) continue;
    if (Number.isInteger(c.class) && c.class >= 0 && isUnit(c.best_conf) && !byClass.has(c.class)) byClass.set(c.class, c);
  }
  const sorted = [...byClass.values()].sort((a, b) => a.class - b.class);
  if (!sorted.length) return null;
  const perClassConf: PerClassConfMap = {};
  const per_class: ModelClassThreshold[] = sorted.map((c) => {
    const best_conf = roundConf(c.best_conf);
    perClassConf[c.class] = best_conf;
    return { class: c.class, name: c.name ?? classes[c.class] ?? `class ${c.class}`, best_conf, best_f1: roundTo(c.best_f1, 10_000), precision: roundTo(c.precision, 10_000), recall: roundTo(c.recall, 10_000), truths: nonNegInt(c.truths), preds: nonNegInt(c.preds) };
  });
  return {
    payload: {
      global: { best_conf: roundConf(cal.global.best_conf), best_f1: roundTo(cal.global.best_f1, 10_000), precision: roundTo(cal.global.precision, 10_000), recall: roundTo(cal.global.recall, 10_000) },
      macro_f1: roundTo(cal.macro_f1, 10_000),
      per_class,
    },
    perClassConf,
  };
}

/** Downloads `calibration.payload` as `<model-name>-thresholds.json`. */
export const downloadModelThresholds = (modelName: string, calibration: ServerModelCalibration): boolean =>
  downloadText(toJson(calibration.payload), safeFilename(`${modelName || 'model'}-thresholds`, 'json'), 'application/json;charset=utf-8', 'model-thresholds');
