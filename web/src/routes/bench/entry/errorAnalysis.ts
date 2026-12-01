// Client-side per-image error-analysis diagnostics, filtering, and sorting for Benchmark Entry images.
import type { BenchEntryImage, Box } from '$lib/api/types';
import { iou, MATCH_IOU, matchImage } from '$lib/bench/match';
import { num } from '$lib/format';
import type { Outcome } from './MatchView';

export type ErrorFilter = 'all' | 'fn' | 'fp' | 'errors';
export type ErrorSort = 'worst' | 'order' | 'fn' | 'fp' | 'lowest-iou' | 'lowest-score';
export type BoxCause = 'tp' | 'class-mismatch' | 'localization' | 'duplicate' | 'background' | 'missed';

export interface BoxDiagnostic {
  /** Key matching MatchView (`d<i>` for detection i, `t<i>` for true box i). */
  key: string;
  outcome: Outcome;
  cause: BoxCause;
  cls: number;
  /** Overlapping GT or prediction class index on a class mismatch, else null. */
  otherCls: number | null;
  score: number | null;
  /** Matched IoU for TP, or highest overlapping IoU >= 0.1 for FP/FN, else null. */
  iou: number | null;
  box: { x1: number; y1: number; x2: number; y2: number };
  detail: string;
}

export interface ImageDiagnostics {
  tp: number;
  fp: number;
  fn: number;
  errors: number;
  truthCount: number;
  meanIou: number | null;
  minIou: number | null;
  minScore: number | null;
  meanScore: number | null;
  boxes: BoxDiagnostic[];
}

export interface AnalyzedImage {
  item: BenchEntryImage;
  index: number;
  diag: ImageDiagnostics;
}

export interface GalleryErrorSummary {
  total: number;
  withFn: number;
  withFp: number;
  withErrors: number;
  tp: number;
  fp: number;
  fn: number;
}

const OUTCOME_ORDER: Record<Outcome, number> = { wrong: 0, missed: 1, right: 2 };
const OVERLAP_FLOOR = 0.1;
const clsName = (classes: readonly string[], c: number) => classes[c] ?? `class ${c}`;
const rect = (b: Box) => ({ x1: b.x1, y1: b.y1, x2: b.x2, y2: b.y2 });

function bestOverlaps(target: Box, candidates: readonly Box[]) {
  let same = 0, diff = 0, diffCls: number | null = null;
  for (const c of candidates) {
    const v = iou(target, c);
    if (c.class === target.class) { if (v > same) same = v; }
    else if (v > diff) ((diff = v), (diffCls = c.class));
  }
  return { same, diff, diffCls };
}

/** Diagnoses every detection and missed ground-truth box in an evaluated benchmark image. */
export function diagnoseImage(im: BenchEntryImage, classes: readonly string[]): ImageDiagnostics {
  const truth = im.image.boxes;
  const match = matchImage(truth, im.detections);
  let iouSum = 0, iouCount = 0, minIou = Infinity, scoreSum = 0, scoreCount = 0, minScore = Infinity;
  const boxes: BoxDiagnostic[] = [];
  const push = (
    key: string, outcome: Outcome, cause: BoxCause, b: Box, score: number | null,
    boxIou: number | null, detail: string, otherCls: number | null = null,
  ) => boxes.push({ key, outcome, cause, cls: b.class, otherCls, score, iou: boxIou, box: rect(b), detail });

  for (const d of match.detections) {
    const sc = d.det.score ?? null;
    if (sc !== null && Number.isFinite(sc)) ((scoreSum += sc), scoreCount++, (minScore = Math.min(minScore, sc)));
    const key = `d${d.index}`;
    if (d.truth !== null) {
      ((iouSum += d.iou), iouCount++, (minIou = Math.min(minIou, d.iou)));
      push(key, 'right', 'tp', d.det, sc, d.iou, `TP · IoU ${num(d.iou, 2)}`);
      continue;
    }
    const { same, diff, diffCls } = bestOverlaps(d.det, truth);
    if (same >= MATCH_IOU) push(key, 'wrong', 'duplicate', d.det, sc, same, `Duplicate · IoU ${num(same, 2)}`);
    else if (diff >= OVERLAP_FLOOR && diffCls !== null && diff >= same)
      push(key, 'wrong', 'class-mismatch', d.det, sc, diff, `Class mismatch (GT: ${clsName(classes, diffCls)}) · IoU ${num(diff, 2)}`, diffCls);
    else if (same >= OVERLAP_FLOOR) push(key, 'wrong', 'localization', d.det, sc, same, `Localization · IoU ${num(same, 2)}`);
    else push(key, 'wrong', 'background', d.det, sc, null, 'Background FP');
  }

  const wrongBoxes = match.detections.filter((d) => d.truth === null).map((d) => d.det);
  truth.forEach((gt, idx) => {
    if (match.found[idx] !== null) return;
    const key = `t${idx}`;
    const { same, diff, diffCls } = bestOverlaps(gt, wrongBoxes);
    if (diff >= OVERLAP_FLOOR && diffCls !== null && diff >= same)
      push(key, 'missed', 'class-mismatch', gt, null, diff, `Missed · pred ${clsName(classes, diffCls)} (IoU ${num(diff, 2)})`, diffCls);
    else if (same >= OVERLAP_FLOOR) push(key, 'missed', 'localization', gt, null, same, `Missed · low IoU (${num(same, 2)})`);
    else push(key, 'missed', 'missed', gt, null, null, 'Missed · no detection');
  });

  boxes.sort((a, b) => OUTCOME_ORDER[a.outcome] - OUTCOME_ORDER[b.outcome]);
  const tp = truth.length - match.missed, fp = match.wrong, fn = match.missed;
  return {
    tp, fp, fn, errors: fp + fn, truthCount: truth.length,
    meanIou: iouCount > 0 ? iouSum / iouCount : null,
    minIou: iouCount > 0 ? minIou : null,
    minScore: scoreCount > 0 ? minScore : null,
    meanScore: scoreCount > 0 ? scoreSum / scoreCount : null,
    boxes,
  };
}

/** Summarizes error counts across loaded gallery images for filter chip counts. */
export function summarizeGalleryErrors(images: readonly BenchEntryImage[]): GalleryErrorSummary {
  let withFn = 0, withFp = 0, withErrors = 0, tp = 0, fp = 0, fn = 0;
  for (const im of images) {
    tp += Math.max(0, im.image.boxes.length - im.missed);
    fp += im.wrong;
    fn += im.missed;
    if (im.missed > 0) withFn++;
    if (im.wrong > 0) withFp++;
    if (im.missed + im.wrong > 0) withErrors++;
  }
  return { total: images.length, withFn, withFp, withErrors, tp, fp, fn };
}

const byMetric = (min: 'minIou' | 'minScore', mean: 'meanIou' | 'meanScore') => (a: AnalyzedImage, b: AnalyzedImage) =>
  (a.diag[min] ?? Infinity) - (b.diag[min] ?? Infinity) ||
  (a.diag[mean] ?? Infinity) - (b.diag[mean] ?? Infinity) ||
  b.diag.errors - a.diag.errors ||
  a.index - b.index;

const SORTS: Record<ErrorSort, (a: AnalyzedImage, b: AnalyzedImage) => number> = {
  order: (a, b) => a.index - b.index,
  worst: (a, b) => b.diag.errors - a.diag.errors || a.index - b.index,
  fn: (a, b) => b.diag.fn - a.diag.fn || b.diag.errors - a.diag.errors || a.index - b.index,
  fp: (a, b) => b.diag.fp - a.diag.fp || b.diag.errors - a.diag.errors || a.index - b.index,
  'lowest-iou': byMetric('minIou', 'meanIou'),
  'lowest-score': byMetric('minScore', 'meanScore'),
};

/** Filters and sorts loaded benchmark entry images by error focus and diagnostic metric. */
export function filterAndSortImages(images: readonly BenchEntryImage[], filter: ErrorFilter, sort: ErrorSort, classes: readonly string[]): AnalyzedImage[] {
  return images
    .map((item, index) => ({ item, index, diag: diagnoseImage(item, classes) }))
    .filter(({ diag }) => (filter === 'fn' ? diag.fn > 0 : filter === 'fp' ? diag.fp > 0 : filter === 'errors' ? diag.errors > 0 : true))
    .sort(SORTS[sort]);
}
