// Pure state types, threshold filtering, QA counts, summary stats, and JSON/CSV export helpers for Playground batch mode.
import type { Prediction } from '$lib/api/types';
import { filterDetections } from '$lib/detect/nms';
import type { BrowserPrecision, InferenceMeta } from '$lib/inference/browser';
import { exportTableCsv, exportTableJson, type CsvCell } from '$lib/tableExport';
import { toast } from '$lib/ui/toast';
import { isPredictionCutAt } from './allCandidates';
import type { PerClassConfMap } from './perClassConf';
import type { RunOn } from './predict';
import type { Source } from './source';
import { exportFilterJson, type Det } from './viewState';

export type BatchItemStatus = 'idle' | 'running' | 'done' | 'error';
export interface BatchItem { id: string; file: Blob; name: string; url: string; width: number; height: number; pred: Prediction | null; predKey: string | null; status: BatchItemStatus; error: string | null }
export interface BatchFilter { conf: number; iou: number; maxDet: number; o2o: boolean; perClassConf?: PerClassConfMap }
export interface BatchSummary { total: number; done: number; running: number; failed: number; pending: number; totalDetections: number; truncated: number }
export type BatchQaFilter = { kind: 'all' } | { kind: 'with-detections' } | { kind: 'empty' } | { kind: 'class'; classId: number };
export interface BatchQaClassCount { classId: number; name: string; imageCount: number; boxCount: number }
export interface BatchQaCounts { all: number; withDetections: number; empty: number; byClass: BatchQaClassCount[] }
export interface BatchEntry { item: BatchItem; index: number }
export interface BatchExportInput {
  items: readonly BatchItem[];
  modelId: string | null;
  modelName: string | null;
  runOn: RunOn;
  inference?: InferenceMeta;
  filter: BatchFilter;
  hidden: ReadonlySet<number>;
  classes: readonly string[];
  qaFilter?: BatchQaFilter;
  provisionalFilter?: boolean;
}

export const BATCH_CSV_HEADERS = ['filename', 'class', 'confidence', 'x1', 'y1', 'x2', 'y2', 'image_width', 'image_height'] as const;
export const BATCH_SUMMARY_CSV_HEADERS = ['filename', 'status', 'detections', 'classes', 'top_confidence', 'total_ms', 'image_width', 'image_height', 'error'] as const;

const EXPORT_KEY = 'playground-export';
const plural = (n: number, one: string, many = `${one}s`) => `${n} ${n === 1 ? one : many}`;

export function batchPredKey(modelId: string, runOn: RunOn, inferenceKey = 'standard', precision?: BrowserPrecision): string {
  const base = inferenceKey === 'standard' ? `${modelId}|${runOn}` : `${modelId}|${runOn}|${inferenceKey}`;
  return runOn !== 'server' && precision && precision !== 'auto' ? `${base}|prec:${precision}` : base;
}

export const batchItemSource = (item: BatchItem): Extract<Source, { kind: 'file' }> => ({
  kind: 'file', file: item.file, name: item.name, url: item.url, width: item.width, height: item.height, sharedUrl: true,
});

export function filterBatchBoxes(pred: Prediction | null, filter: BatchFilter, hidden: ReadonlySet<number>): Det[] {
  if (!pred) return [];
  const kept = filterDetections(pred.boxes, { conf: filter.conf, iou: filter.o2o ? 1 : filter.iou, maxDet: filter.maxDet, perClassConf: filter.perClassConf });
  return hidden.size ? kept.filter((b) => !hidden.has(b.class)) : kept;
}

export function summarizeBatch(items: readonly BatchItem[], filter: BatchFilter, hidden: ReadonlySet<number>): BatchSummary {
  let done = 0, running = 0, failed = 0, totalDetections = 0, truncated = 0;
  for (const item of items) {
    if (item.status === 'done' && item.pred) {
      done++;
      totalDetections += filterBatchBoxes(item.pred, filter, hidden).length;
      if (isPredictionCutAt(item.pred, filter.conf, filter.perClassConf)) truncated++;
    } else if (item.status === 'running') running++;
    else if (item.status === 'error') failed++;
  }
  return { total: items.length, done, running, failed, pending: Math.max(0, items.length - done - running), totalDetections, truncated };
}

export function matchesBatchQaFilter(item: BatchItem, qa: BatchQaFilter, filter: BatchFilter, hidden: ReadonlySet<number>): boolean {
  if (qa.kind === 'all') return true;
  if (item.status !== 'done' || !item.pred) return false;
  const boxes = filterBatchBoxes(item.pred, filter, hidden);
  return qa.kind === 'with-detections' ? boxes.length > 0 : qa.kind === 'empty' ? boxes.length === 0 : boxes.some((b) => b.class === qa.classId);
}

export function filterBatchItems(items: readonly BatchItem[], qa: BatchQaFilter, filter: BatchFilter, hidden: ReadonlySet<number>): BatchEntry[] {
  const out: BatchEntry[] = [];
  items.forEach((item, index) => { if (matchesBatchQaFilter(item, qa, filter, hidden)) out.push({ item, index }); });
  return out;
}

export function batchQaCounts(items: readonly BatchItem[], filter: BatchFilter, hidden: ReadonlySet<number>, classes: readonly string[]): BatchQaCounts {
  let withDetections = 0, empty = 0;
  const classMap = new Map<number, BatchQaClassCount>();
  for (const item of items) {
    if (item.status !== 'done' || !item.pred) continue;
    const boxes = filterBatchBoxes(item.pred, filter, hidden);
    if (!boxes.length) { empty++; continue; }
    withDetections++;
    const seen = new Set<number>();
    for (const b of boxes) {
      let entry = classMap.get(b.class);
      if (!entry) classMap.set(b.class, (entry = { classId: b.class, name: classes[b.class] ?? b.name ?? `class ${b.class}`, imageCount: 0, boxCount: 0 }));
      entry.boxCount++;
      if (!seen.has(b.class)) { seen.add(b.class); entry.imageCount++; }
    }
  }
  return { all: items.length, withDetections, empty, byClass: [...classMap.values()].sort((a, b) => b.imageCount - a.imageCount || b.boxCount - a.boxCount || a.classId - b.classId) };
}

function batchFilenameBase(input: BatchExportInput, suffix = ''): string {
  const qa = input.qaFilter;
  const slug = !qa || qa.kind === 'all' ? '' : qa.kind === 'with-detections' ? '-detected' : qa.kind === 'empty' ? '-empty' : `-${input.classes[qa.classId] ?? `class-${qa.classId}`}`;
  return `playground-batch-${input.modelName || 'detections'}${slug}${suffix}-${input.items.length}img`;
}

export function buildBatchJson(input: BatchExportInput) {
  const summary = summarizeBatch(input.items, input.filter, input.hidden);
  const hiddenClasses = input.hidden.size ? [...input.hidden].sort((a, b) => a - b).map((c) => input.classes[c] ?? `class ${c}`) : undefined;
  const qa = input.qaFilter && input.qaFilter.kind !== 'all'
    ? {
        ...(input.qaFilter.kind === 'class' ? { kind: 'class' as const, class: input.qaFilter.classId, name: input.classes[input.qaFilter.classId] ?? `class ${input.qaFilter.classId}` } : { kind: input.qaFilter.kind }),
        ...(input.provisionalFilter ? { provisional: true } : {}),
      }
    : undefined;
  return {
    model_id: input.modelId,
    model_name: input.modelName,
    backend: input.runOn,
    ...(input.inference ? { inference: input.inference } : {}),
    filter: exportFilterJson({ ...input.filter, hiddenClasses }),
    ...(qa ? { qa_filter: qa } : {}),
    summary: { total_images: summary.total, completed_images: summary.done, failed_images: summary.failed, total_detections: summary.totalDetections, ...(summary.truncated > 0 ? { truncated_images: summary.truncated } : {}) },
    images: input.items.map((item) => {
      const boxes = item.status === 'done' ? filterBatchBoxes(item.pred, input.filter, input.hidden) : [];
      const truncated = item.status === 'done' && isPredictionCutAt(item.pred, input.filter.conf, input.filter.perClassConf);
      return {
        filename: item.name,
        width: item.pred?.image.width ?? item.width,
        height: item.pred?.image.height ?? item.height,
        status: item.status,
        ...(truncated ? { truncated: true } : {}),
        ...(item.error ? { error: item.error } : {}),
        timing: item.pred?.timing ?? null,
        boxes: boxes.map((b) => ({ class: b.class, name: b.name, confidence: b.score, x1: b.x1, y1: b.y1, x2: b.x2, y2: b.y2 })),
      };
    }),
  };
}

export function buildBatchCsvRows(input: Pick<BatchExportInput, 'items' | 'filter' | 'hidden'>): CsvCell[][] {
  const rows: CsvCell[][] = [];
  for (const item of input.items) {
    if (item.status !== 'done' || !item.pred) continue;
    const width = item.pred.image.width || item.width, height = item.pred.image.height || item.height;
    for (const b of filterBatchBoxes(item.pred, input.filter, input.hidden)) {
      rows.push([item.name, b.name, Number(b.score.toFixed(4)), Number(b.x1.toFixed(2)), Number(b.y1.toFixed(2)), Number(b.x2.toFixed(2)), Number(b.y2.toFixed(2)), width, height]);
    }
  }
  return rows;
}

export function buildBatchSummaryCsvRows(input: Pick<BatchExportInput, 'items' | 'filter' | 'hidden'>): CsvCell[][] {
  return input.items.map((item) => {
    const width = item.pred?.image.width || item.width, height = item.pred?.image.height || item.height;
    if (item.status !== 'done' || !item.pred) return [item.name, item.status, 0, '', '', '', width, height, item.error ?? ''];
    const boxes = filterBatchBoxes(item.pred, input.filter, input.hidden);
    const counts = new Map<string, number>();
    let topScore = -1;
    for (const b of boxes) { counts.set(b.name, (counts.get(b.name) ?? 0) + 1); if (b.score > topScore) topScore = b.score; }
    const classes = [...counts.entries()].sort((a, b) => b[1] - a[1] || a[0].localeCompare(b[0])).map(([n, c]) => `${n}:${c}`).join('; ');
    return [item.name, item.status, boxes.length, classes, topScore >= 0 ? Number(topScore.toFixed(4)) : '', Number(item.pred.timing.total_ms.toFixed(2)), width, height, ''];
  });
}

function finishExport(ok: boolean, title: string, detail: string): boolean {
  if (ok) toast.success(title, detail, undefined, { key: EXPORT_KEY });
  return ok;
}

export function exportBatchJson(input: BatchExportInput): boolean {
  const s = summarizeBatch(input.items, input.filter, input.hidden);
  if (!s.done) return false;
  const payload = buildBatchJson(input);
  const trunc = payload.summary.truncated_images ?? 0;
  return finishExport(
    exportTableJson(batchFilenameBase(input), payload, EXPORT_KEY),
    'Batch JSON exported',
    `${plural(s.totalDetections, 'detection')} across ${plural(s.done, 'image')}${trunc ? ` (${trunc} capped at the candidate limit)` : ''}.`,
  );
}

export function exportBatchCsv(input: BatchExportInput): boolean {
  const s = summarizeBatch(input.items, input.filter, input.hidden);
  if (!s.done) return false;
  const rows = buildBatchCsvRows(input);
  return finishExport(
    exportTableCsv(batchFilenameBase(input), BATCH_CSV_HEADERS, rows, EXPORT_KEY),
    'Batch CSV exported',
    `${plural(rows.length, 'detection')} across ${plural(s.done, 'image')}${s.truncated ? ` (${s.truncated} capped at the candidate limit)` : ''}.`,
  );
}

export function exportBatchSummaryCsv(input: BatchExportInput): boolean {
  const s = summarizeBatch(input.items, input.filter, input.hidden);
  if (!s.done && !s.failed) return false;
  const rows = buildBatchSummaryCsvRows(input);
  const parts = [`${s.done} completed`, ...(s.failed > 0 ? [`${s.failed} failed`] : []), plural(s.totalDetections, 'detection')];
  return finishExport(
    exportTableCsv(batchFilenameBase(input, '-summary'), BATCH_SUMMARY_CSV_HEADERS, rows, EXPORT_KEY),
    'Batch summary CSV exported',
    `${plural(rows.length, 'image')} (${parts.join(', ')})${s.truncated || input.provisionalFilter ? ' (some items capped at the candidate limit)' : ''}.`,
  );
}
