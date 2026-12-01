// Per-image error-analysis diagnostics, filtering, sorting, and CSV / JSON export builders for Benchmark Entry images.
import type { Bench, BenchEntry, BenchEntryImage, Box } from '$lib/api/types';
import { iou, MATCH_IOU, matchImage } from '$lib/bench/match';
import { num } from '$lib/format';
import { exportTableCsv, exportTableJson, type CsvCell } from '$lib/tableExport';
import { toast } from '$lib/ui/toast';

/** Match outcome encoding (solid line = right, solid + cross = wrong, dashed = missed). */
export type Outcome = 'right' | 'wrong' | 'missed';
export type ErrorFilter = 'all' | 'fn' | 'fp' | 'errors';
export type ErrorSort = 'worst' | 'order' | 'fn' | 'fp' | 'lowest-iou' | 'lowest-score';
export type BoxCause = 'tp' | 'class-mismatch' | 'localization' | 'duplicate' | 'background' | 'missed';
export type ErrorCategory = Exclude<BoxCause, 'tp'>;

export interface BoxDiagnostic {
  key: string;
  outcome: Outcome;
  cause: BoxCause;
  cls: number;
  otherCls: number | null;
  score: number | null;
  iou: number | null;
  box: { x1: number; y1: number; x2: number; y2: number };
  detail: string;
}

export interface ImageDiagnostics {
  tp: number; fp: number; fn: number; errors: number; truthCount: number;
  meanIou: number | null; minIou: number | null; minScore: number | null; meanScore: number | null;
  boxes: BoxDiagnostic[];
}
export interface AnalyzedImage { item: BenchEntryImage; index: number; diag: ImageDiagnostics; }
export interface GalleryErrorSummary { total: number; withFn: number; withFp: number; withErrors: number; tp: number; fp: number; fn: number; }

export interface BenchErrorExportRow {
  image_id: string; image_file: string; image_width: number; image_height: number;
  condition: string; severity: number | null; box_key: string;
  error_type: 'FP' | 'FN'; error_category: ErrorCategory;
  class_id: number; class_name: string; other_class_id: number | null; other_class_name: string | null;
  confidence: number | null; iou: number | null;
  x1: number; y1: number; x2: number; y2: number; detail: string;
}

export const ERROR_EXPORT_CSV_HEADERS = [
  'image_id', 'image_file', 'image_width', 'image_height', 'condition', 'severity', 'box_key',
  'error_type', 'error_category', 'class_id', 'class_name', 'other_class_id', 'other_class_name',
  'confidence', 'iou', 'x1', 'y1', 'x2', 'y2', 'detail',
] as const satisfies readonly (keyof BenchErrorExportRow)[];

export interface BenchErrorExportInput {
  bench: Pick<Bench, 'id' | 'name' | 'classes'>;
  entry: Pick<BenchEntry, 'id' | 'name' | 'scored'>;
  analyzed: readonly AnalyzedImage[];
  filter: ErrorFilter;
  sort: ErrorSort;
  conf: number | null;
  loadedImages: number;
  totalImages: number | null;
}

const OUTCOME_ORDER: Record<Outcome, number> = { wrong: 0, missed: 1, right: 2 };
const OVERLAP_FLOOR = 0.1;
const TOAST_KEY = 'bench-error-export';
const clsName = (classes: readonly string[], c: number) => classes[c] ?? `class ${c}`;
const round = (v: number, digits: number) => Number(v.toFixed(digits));
const coord = (v: number) => (Number.isFinite(v) ? round(v, 2) : 0);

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
  const truth = im.image.boxes, match = matchImage(truth, im.detections);
  let iouSum = 0, iouCount = 0, minIou = Infinity, scoreSum = 0, scoreCount = 0, minScore = Infinity;
  const boxes: BoxDiagnostic[] = [];
  const push = (key: string, outcome: Outcome, cause: BoxCause, b: Box, score: number | null, boxIou: number | null, detail: string, otherCls: number | null = null) =>
    boxes.push({ key, outcome, cause, cls: b.class, otherCls, score, iou: boxIou, box: { x1: b.x1, y1: b.y1, x2: b.x2, y2: b.y2 }, detail });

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
    else if (diff >= OVERLAP_FLOOR && diffCls !== null && diff >= same) push(key, 'wrong', 'class-mismatch', d.det, sc, diff, `Class mismatch (GT: ${clsName(classes, diffCls)}) · IoU ${num(diff, 2)}`, diffCls);
    else if (same >= OVERLAP_FLOOR) push(key, 'wrong', 'localization', d.det, sc, same, `Localization · IoU ${num(same, 2)}`);
    else push(key, 'wrong', 'background', d.det, sc, null, 'Background FP');
  }

  const wrongBoxes = match.detections.filter((d) => d.truth === null).map((d) => d.det);
  truth.forEach((gt, idx) => {
    if (match.found[idx] !== null) return;
    const key = `t${idx}`, { same, diff, diffCls } = bestOverlaps(gt, wrongBoxes);
    if (diff >= OVERLAP_FLOOR && diffCls !== null && diff >= same) push(key, 'missed', 'class-mismatch', gt, null, diff, `Missed · pred ${clsName(classes, diffCls)} (IoU ${num(diff, 2)})`, diffCls);
    else if (same >= OVERLAP_FLOOR) push(key, 'missed', 'localization', gt, null, same, `Missed · low IoU (${num(same, 2)})`);
    else push(key, 'missed', 'missed', gt, null, null, 'Missed · no detection');
  });

  boxes.sort((a, b) => OUTCOME_ORDER[a.outcome] - OUTCOME_ORDER[b.outcome]);
  const tp = truth.length - match.missed, fp = match.wrong, fn = match.missed;
  return { tp, fp, fn, errors: fp + fn, truthCount: truth.length, meanIou: iouCount > 0 ? iouSum / iouCount : null, minIou: iouCount > 0 ? minIou : null, minScore: scoreCount > 0 ? minScore : null, meanScore: scoreCount > 0 ? scoreSum / scoreCount : null, boxes };
}

/** Summarizes error counts across loaded gallery images for filter chip counts. */
export function summarizeGalleryErrors(images: readonly BenchEntryImage[]): GalleryErrorSummary {
  let withFn = 0, withFp = 0, withErrors = 0, tp = 0, fp = 0, fn = 0;
  for (const im of images) {
    tp += Math.max(0, im.image.boxes.length - im.missed); fp += im.wrong; fn += im.missed;
    if (im.missed > 0) withFn++;
    if (im.wrong > 0) withFp++;
    if (im.missed + im.wrong > 0) withErrors++;
  }
  return { total: images.length, withFn, withFp, withErrors, tp, fp, fn };
}

const byMetric = (min: 'minIou' | 'minScore', mean: 'meanIou' | 'meanScore') => (a: AnalyzedImage, b: AnalyzedImage) =>
  (a.diag[min] ?? Infinity) - (b.diag[min] ?? Infinity) || (a.diag[mean] ?? Infinity) - (b.diag[mean] ?? Infinity) || b.diag.errors - a.diag.errors || a.index - b.index;

const SORTS: Record<ErrorSort, (a: AnalyzedImage, b: AnalyzedImage) => number> = {
  order: (a, b) => a.index - b.index,
  worst: (a, b) => b.diag.errors - a.diag.errors || a.index - b.index,
  fn: (a, b) => b.diag.fn - a.diag.fn || b.diag.errors - a.diag.errors || a.index - b.index,
  fp: (a, b) => b.diag.fp - a.diag.fp || b.diag.errors - a.diag.errors || a.index - b.index,
  'lowest-iou': byMetric('minIou', 'meanIou'),
  'lowest-score': byMetric('minScore', 'meanScore'),
};

/** Filters and sorts loaded benchmark entry images by error focus and diagnostic metric. */
export const filterAndSortImages = (images: readonly BenchEntryImage[], filter: ErrorFilter, sort: ErrorSort, classes: readonly string[]): AnalyzedImage[] =>
  images
    .map((item, index) => ({ item, index, diag: diagnoseImage(item, classes) }))
    .filter(({ diag }) => (filter === 'fn' ? diag.fn > 0 : filter === 'fp' ? diag.fp > 0 : filter === 'errors' ? diag.errors > 0 : true))
    .sort(SORTS[sort]);

/** Fast short-circuit check for whether the active filtered gallery contains at least one exportable error box. */
export const hasBenchErrorRows = (analyzed: readonly AnalyzedImage[], filter: ErrorFilter): boolean =>
  analyzed.some(({ diag }) => (filter === 'fn' ? diag.fn > 0 : filter === 'fp' ? diag.fp > 0 : diag.errors > 0));

/** Collects FP / FN / localization failure rows matching the active gallery filter in sorted image order. */
export function collectBenchErrorRows(analyzed: readonly AnalyzedImage[], filter: ErrorFilter, classes: readonly string[], scored: boolean): BenchErrorExportRow[] {
  const rows: BenchErrorExportRow[] = [];
  for (const { item, diag } of analyzed) {
    for (const b of diag.boxes) {
      if (b.outcome === 'right' || b.cause === 'tp') continue;
      if ((filter === 'fn' && b.outcome !== 'missed') || (filter === 'fp' && b.outcome !== 'wrong')) continue;
      rows.push({
        image_id: item.image.id, image_file: item.image.file, image_width: item.image.width, image_height: item.image.height,
        condition: 'unchanged', severity: null, box_key: b.key, error_type: b.outcome === 'wrong' ? 'FP' : 'FN', error_category: b.cause,
        class_id: b.cls, class_name: clsName(classes, b.cls), other_class_id: b.otherCls, other_class_name: b.otherCls !== null ? clsName(classes, b.otherCls) : null,
        confidence: scored && b.score !== null && Number.isFinite(b.score) ? round(b.score, 4) : null,
        iou: b.iou !== null && Number.isFinite(b.iou) ? round(b.iou, 4) : null,
        x1: coord(b.box.x1), y1: coord(b.box.y1), x2: coord(b.box.x2), y2: coord(b.box.y2), detail: b.detail,
      });
    }
  }
  return rows;
}

/** Builds the structured JSON error-analysis report for the currently filtered benchmark entry gallery. */
export function buildBenchErrorExportJson(input: BenchErrorExportInput) {
  const errors = collectBenchErrorRows(input.analyzed, input.filter, input.bench.classes, input.entry.scored);
  let fp = 0, fn = 0;
  const byCategory: Record<ErrorCategory, number> = { duplicate: 0, 'class-mismatch': 0, localization: 0, background: 0, missed: 0 };
  for (const row of errors) {
    if (row.error_type === 'FP') fp++; else fn++;
    byCategory[row.error_category]++;
  }
  return {
    benchmark: { id: input.bench.id, name: input.bench.name },
    entry: { id: input.entry.id, name: input.entry.name, scored: input.entry.scored, conf: input.conf },
    filter: input.filter, sort: input.sort,
    loaded_images: input.loadedImages, total_images: input.totalImages, matching_images: input.analyzed.length,
    summary: { total_errors: errors.length, fp, fn, by_category: byCategory },
    errors,
  };
}

/** Builds RFC-4180 CSV rows aligned with `ERROR_EXPORT_CSV_HEADERS`. */
export const buildBenchErrorExportCsvRows = (rows: readonly BenchErrorExportRow[]): CsvCell[][] =>
  rows.map((r) => ERROR_EXPORT_CSV_HEADERS.map((h) => r[h]));

const errorFilenameBase = (input: Pick<BenchErrorExportInput, 'bench' | 'entry' | 'filter'>) =>
  `bench-${input.bench.name}-${input.entry.name}-${input.filter === 'all' || input.filter === 'errors' ? 'errors' : `${input.filter}-errors`}`;

function notifyExport(ok: boolean, format: 'CSV' | 'JSON', rows: readonly BenchErrorExportRow[], input: BenchErrorExportInput): boolean {
  if (ok) {
    const n = rows.length, imgs = new Set(rows.map((r) => r.image_id)).size;
    const base = `${n} ${n === 1 ? 'error' : 'errors'} across ${imgs} ${imgs === 1 ? 'image' : 'images'}`;
    const detail = input.totalImages !== null && input.loadedImages < input.totalImages ? `${base} (${input.loadedImages} of ${input.totalImages} loaded).` : `${base}.`;
    toast.success(`Error analysis ${format} exported`, detail, undefined, { key: TOAST_KEY });
  }
  return ok;
}

/** Downloads filtered FP / FN / localization failure cases as formula-safe RFC-4180 CSV. */
export function exportBenchErrorsCsv(input: BenchErrorExportInput): boolean {
  const rows = collectBenchErrorRows(input.analyzed, input.filter, input.bench.classes, input.entry.scored);
  return rows.length > 0 && notifyExport(exportTableCsv(errorFilenameBase(input), ERROR_EXPORT_CSV_HEADERS, buildBenchErrorExportCsvRows(rows), TOAST_KEY), 'CSV', rows, input);
}

/** Downloads filtered FP / FN / localization failure cases as structured JSON. */
export function exportBenchErrorsJson(input: BenchErrorExportInput): boolean {
  const payload = buildBenchErrorExportJson(input);
  return payload.errors.length > 0 && notifyExport(exportTableJson(errorFilenameBase(input), payload, TOAST_KEY), 'JSON', payload.errors, input);
}
