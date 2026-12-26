// Batch helpers, QA filtering, JSON/CSV exports, and reactive multi-image batch session controller for Playground.
import { computed, effect, onCleanup, onWindow, signal, untrack, type Signal } from 'fw';
import type { Model, Prediction } from '$lib/api/types';
import { filterDetections } from '$lib/detect/nms';
import {
  DEFAULT_INFERENCE_CONFIG, DEFAULT_INFERENCE_PRESET, inferenceConfigKey, inferenceMetaOf, isDetectorLoadError,
  type BrowserEngine, type BrowserPrecision, type InferenceConfig, type InferenceMeta,
} from '$lib/inference/browser';
import { isOom } from '$lib/oom';
import { exportTableCsv, exportTableJson, type CsvCell } from '$lib/tableExport';
import { toast } from '$lib/ui/toast';
import { perClassConfKey, type PerClassConfMap } from './perClassConf';
import { exportFilterJson, takeImage } from './playgroundState';
import {
  activeLocalWeightsFile, askWithFloors, classifyPredictError, filterIouFor, isEngineSuppressed, hasCompletionFailed, isPredictionCutAt,
  markCompletionFailed, needsCandidateRefresh, needsPerClassFloorRefresh, noServerWeights, playgroundEffective, predPresetKey, presetPlan, refreshCandidates,
  sourceImageKey, type Det, type RunOn, type Source,
} from './predict';

type BatchItemStatus = 'idle' | 'running' | 'done' | 'error';
export interface BatchItem { id: string; file: Blob; name: string; url: string; width: number; height: number; pred: Prediction | null; predKey: string | null; status: BatchItemStatus; error: string | null }
export interface BatchFilter { conf: number; iou: number; maxDet: number; o2o: boolean; perClassConf?: PerClassConfMap }
export type BatchQaFilter = { kind: 'all' } | { kind: 'with-detections' } | { kind: 'empty' } | { kind: 'class'; classId: number };
interface BatchQaClassCount { classId: number; name: string; imageCount: number; boxCount: number }
interface BatchExportInput {
  items: readonly BatchItem[]; modelId: string | null; modelName: string | null; runOn: RunOn; inference?: InferenceMeta;
  filter: BatchFilter; hidden: ReadonlySet<number>; classes: readonly string[]; qaFilter?: BatchQaFilter; provisionalFilter?: boolean;
}

export const BATCH_CSV_HEADERS = ['filename', 'class', 'confidence', 'x1', 'y1', 'x2', 'y2', 'image_width', 'image_height'] as const;
export const BATCH_SUMMARY_CSV_HEADERS = ['filename', 'status', 'detections', 'classes', 'top_confidence', 'total_ms', 'image_width', 'image_height', 'error'] as const;

const EXPORT_KEY = 'playground-export';
const ARROW_BLOCKED = 'input, textarea, select, [contenteditable], [role="slider"], [role="radiogroup"], [role="tablist"], [role="menu"], [role="listbox"], tbody, [data-media-bar]';
const plural = (n: number, one: string, many = `${one}s`) => `${n} ${n === 1 ? one : many}`;
const errorText = (e: unknown) => (e instanceof Error && e.message ? e.message : 'Prediction failed');
let nextBatchId = 0;

export const batchPredKey = (modelId: string, runOn: RunOn, inferenceKey = 'standard', precision?: BrowserPrecision, presetKey?: string): string => {
  const base = inferenceKey === 'standard' ? `${modelId}|${runOn}` : `${modelId}|${runOn}|${inferenceKey}`;
  const withPrec = runOn !== 'server' && precision && precision !== 'auto' ? `${base}|prec:${precision}` : base;
  return presetKey && presetKey !== DEFAULT_INFERENCE_PRESET ? `${withPrec}|preset:${presetKey}` : withPrec;
};
const batchItemSource = (item: BatchItem): Extract<Source, { kind: 'file' }> => ({
  kind: 'file', file: item.file, name: item.name, url: item.url, width: item.width, height: item.height, sharedUrl: true,
});

export function filterBatchBoxes(pred: Prediction | null, filter: BatchFilter, hidden: ReadonlySet<number>): Det[] {
  if (!pred) return [];
  const kept = filterDetections(pred.boxes, { conf: filter.conf, iou: filterIouFor(pred, filter.iou, filter.o2o), maxDet: filter.maxDet, perClassConf: filter.perClassConf });
  return hidden.size ? kept.filter((b) => !hidden.has(b.class)) : kept;
}

export function summarizeBatch(items: readonly BatchItem[], filter: BatchFilter, hidden: ReadonlySet<number>) {
  let done = 0, running = 0, failed = 0, totalDetections = 0, truncated = 0;
  for (const item of items) {
    if (item.status === 'done' && item.pred) {
      done++; totalDetections += filterBatchBoxes(item.pred, filter, hidden).length;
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

export const filterBatchItems = (items: readonly BatchItem[], qa: BatchQaFilter, filter: BatchFilter, hidden: ReadonlySet<number>) =>
  items.reduce<{ item: BatchItem; index: number }[]>((out, item, index) => (matchesBatchQaFilter(item, qa, filter, hidden) && out.push({ item, index }), out), []);

export function batchQaCounts(items: readonly BatchItem[], filter: BatchFilter, hidden: ReadonlySet<number>, classes: readonly string[]) {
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

const batchFilenameBase = (input: BatchExportInput, suffix = '') => {
  const qa = input.qaFilter;
  const slug = !qa || qa.kind === 'all' ? '' : qa.kind === 'with-detections' ? '-detected' : qa.kind === 'empty' ? '-empty' : `-${input.classes[qa.classId] ?? `class-${qa.classId}`}`;
  return `playground-batch-${input.modelName || 'detections'}${slug}${suffix}-${input.items.length}img`;
};

export function buildBatchJson(input: BatchExportInput) {
  const summary = summarizeBatch(input.items, input.filter, input.hidden);
  const pred = input.items.find((item) => item.status === 'done')?.pred;
  const hiddenClasses = input.hidden.size ? [...input.hidden].sort((a, b) => a - b).map((c) => input.classes[c] ?? `class ${c}`) : undefined;
  const qa = input.qaFilter && input.qaFilter.kind !== 'all'
    ? { ...(input.qaFilter.kind === 'class' ? { kind: 'class' as const, class: input.qaFilter.classId, name: input.classes[input.qaFilter.classId] ?? `class ${input.qaFilter.classId}` } : { kind: input.qaFilter.kind }), ...(input.provisionalFilter ? { provisional: true } : {}) }
    : undefined;
  return {
    model_id: input.modelId, model_name: input.modelName, backend: input.runOn, ...(input.inference ? { inference: input.inference } : {}),
    filter: exportFilterJson({ ...input.filter, iou: isEngineSuppressed(pred) ? pred!.effective!.iou : input.filter.iou, hiddenClasses }), ...(qa ? { qa_filter: qa } : {}),
    summary: { total_images: summary.total, completed_images: summary.done, failed_images: summary.failed, total_detections: summary.totalDetections, ...(summary.truncated > 0 ? { truncated_images: summary.truncated } : {}) },
    images: input.items.map((item) => {
      const boxes = item.status === 'done' ? filterBatchBoxes(item.pred, input.filter, input.hidden) : [];
      const truncated = item.status === 'done' && isPredictionCutAt(item.pred, input.filter.conf, input.filter.perClassConf);
      return {
        filename: item.name, width: item.pred?.image.width ?? item.width, height: item.pred?.image.height ?? item.height, status: item.status,
        ...(truncated ? { truncated: true } : {}), ...(item.error ? { error: item.error } : {}), timing: item.pred?.timing ?? null,
        ...(item.pred?.effective ? { effective: playgroundEffective(item.pred, input.filter.iou, input.filter.o2o) } : {}),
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
    const boxes = filterBatchBoxes(item.pred, input.filter, input.hidden), counts = new Map<string, number>();
    let topScore = -1;
    for (const b of boxes) { counts.set(b.name, (counts.get(b.name) ?? 0) + 1); if (b.score > topScore) topScore = b.score; }
    const classes = [...counts.entries()].sort((a, b) => b[1] - a[1] || a[0].localeCompare(b[0])).map(([n, c]) => `${n}:${c}`).join('; ');
    return [item.name, item.status, boxes.length, classes, topScore >= 0 ? Number(topScore.toFixed(4)) : '', Number(item.pred.timing.total_ms.toFixed(2)), width, height, ''];
  });
}

const finishExport = (ok: boolean, title: string, detail: string) => (ok && toast.success(title, detail, undefined, { key: EXPORT_KEY }), ok);
const detExportDetail = (n: number, done: number, trunc: number) => `${plural(n, 'detection')} across ${plural(done, 'image')}${trunc ? ` (${trunc} capped at the candidate limit)` : ''}.`;

export function exportBatchJson(input: BatchExportInput): boolean {
  const s = summarizeBatch(input.items, input.filter, input.hidden);
  if (!s.done) return false;
  const payload = buildBatchJson(input);
  return finishExport(exportTableJson(batchFilenameBase(input), payload, EXPORT_KEY), 'Batch JSON exported', detExportDetail(s.totalDetections, s.done, payload.summary.truncated_images ?? 0));
}

export function exportBatchCsv(input: BatchExportInput): boolean {
  const s = summarizeBatch(input.items, input.filter, input.hidden);
  if (!s.done) return false;
  const rows = buildBatchCsvRows(input);
  return finishExport(exportTableCsv(batchFilenameBase(input), BATCH_CSV_HEADERS, rows, EXPORT_KEY), 'Batch CSV exported', detExportDetail(rows.length, s.done, s.truncated));
}

export function exportBatchSummaryCsv(input: BatchExportInput): boolean {
  const s = summarizeBatch(input.items, input.filter, input.hidden);
  if (!s.done && !s.failed) return false;
  const rows = buildBatchSummaryCsvRows(input);
  const parts = [`${s.done} completed`, ...(s.failed > 0 ? [`${s.failed} failed`] : []), plural(s.totalDetections, 'detection')];
  return finishExport(exportTableCsv(batchFilenameBase(input, '-summary'), BATCH_SUMMARY_CSV_HEADERS, rows, EXPORT_KEY), 'Batch summary CSV exported', `${plural(rows.length, 'image')} (${parts.join(', ')})${s.truncated || input.provisionalFilter ? ' (some items capped at the candidate limit)' : ''}.`);
}

// --- Reactive batch session controller ---

export interface UseBatchSessionInput {
  engine: BrowserEngine; model: () => Model | null; modelId: () => string | null; runOn: Signal<RunOn>;
  inference?: () => InferenceConfig; precision?: () => BrowserPrecision; iouOverride?: () => number | null;
  serverPresets?: () => boolean; localWeights: Signal<Map<string, File>>;
  compare: Signal<boolean>; o2o: () => boolean; conf: Signal<number>; iou: Signal<number>; maxDet: Signal<number>;
  perClassConf?: Signal<PerClassConfMap>; hidden: Signal<Set<number>>; classes: () => string[];
  source: Signal<Source | null>; pred: Signal<Prediction | null>; predSourceKey: Signal<string | null>;
  predicting: Signal<boolean>; error: Signal<unknown>; weightsMissing: Signal<boolean>;
  hover: Signal<Det | null>; picked: Signal<Det | null>; choose: () => () => boolean; cancelSinglePredict: () => void;
  onSingleFile: (source: Extract<Source, { kind: 'file' }>) => void;
  onActivateFrame: (source: Extract<Source, { kind: 'file' }>, cached: Prediction | null, bumpChoice?: boolean) => void;
  onEnterBatch: () => void; dropLocal: (id: string, f: File, e: unknown) => void;
}

export function useBatchSession(o: UseBatchSessionInput) {
  const items = signal<BatchItem[]>([]), activeIndex = signal(0), runningAll = signal(false), runningIndex = signal<number | null>(null);
  const qaFilter = signal<BatchQaFilter>({ kind: 'all' });

  const currentInference = (): InferenceConfig => (o.inference ? o.inference() : DEFAULT_INFERENCE_CONFIG);
  const currentPrecision = (on: RunOn): BrowserPrecision => (on !== 'server' && o.precision ? untrack(() => o.precision!()) : 'auto');
  const currentPresetKey = (on: RunOn, inf: InferenceConfig, track: boolean): string => {
    const serverPresets = o.serverPresets ? (track ? o.serverPresets() : untrack(() => o.serverPresets!())) : true;
    const key = () => presetPlan(on, inf, serverPresets, o.engine, () => (o.o2o() ? null : (o.iouOverride?.() ?? null))).pKey;
    return track ? key() : untrack(key);
  };
  const activeLocalFile = activeLocalWeightsFile(() => o.runOn.get(), o.modelId, o.localWeights);

  const active = computed(() => items.get().length >= 2);
  const filter = computed<BatchFilter>(() => ({ conf: o.conf.get(), iou: o.iou.get(), maxDet: o.maxDet.get(), o2o: o.o2o(), perClassConf: o.perClassConf?.get() }));
  const summary = computed(() => summarizeBatch(items.get(), filter.get(), o.hidden.get()));
  const qaCounts = computed(() => batchQaCounts(items.get(), filter.get(), o.hidden.get(), o.classes()));
  const visibleEntries = computed(() => filterBatchItems(items.get(), qaFilter.get(), filter.get(), o.hidden.get()));
  const exportableCount = computed(() => visibleEntries.get().filter((e) => e.item.status === 'done' && e.item.pred).length);
  const summaryExportableCount = computed(() => visibleEntries.get().filter((e) => (e.item.status === 'done' && e.item.pred) || e.item.status === 'error').length);
  const hasRefreshable = computed(() => {
    const f = filter.get(), on = o.runOn.get();
    return items.get().some((it) => it.status === 'done' && it.pred && needsCandidateRefresh(it.pred, f.conf, f.perClassConf, on) !== null);
  });

  const itemNeedsWork = (it: BatchItem, key: string, confVal: number, pcc: PerClassConfMap | undefined, on: RunOn): boolean => {
    if (it.status !== 'done' || !it.pred || it.predKey !== key) return true;
    const plan = needsCandidateRefresh(it.pred, confVal, pcc, on);
    return !!plan && !(plan.useAll && !needsPerClassFloorRefresh(it.pred, confVal, pcc) && hasCompletionFailed(it.pred));
  };

  const canRunAll = computed(() => {
    const s = summary.get();
    if (s.done < s.total) return true;
    const id = o.modelId();
    if (!id) return false;
    const on = o.runOn.get(), f = filter.get(), inf = currentInference();
    const key = batchPredKey(id, on, inferenceConfigKey(inf), on !== 'server' && o.precision ? o.precision() : 'auto', currentPresetKey(on, inf, true));
    return items.get().some((it) => itemNeedsWork(it, key, f.conf, f.perClassConf, on));
  });
  const canExport = computed(() => exportableCount.get() > 0 || (qaFilter.get().kind !== 'all' && hasRefreshable.get()));
  const canExportSummary = computed(() => summaryExportableCount.get() > 0 || (qaFilter.get().kind !== 'all' && hasRefreshable.get()));

  let destroyed = false, runSeq = 0, runCtrl: AbortController | null = null, stoppedKey: string | null = null, exportCtrl: AbortController | null = null;
  const revokeAll = (list: readonly BatchItem[]) => { for (const item of list) URL.revokeObjectURL(item.url); };
  const clearRunningItems = () => items.set((cur) => (cur.some((it) => it.status === 'running') ? cur.map((it) => (it.status === 'running' ? { ...it, status: it.pred ? 'done' : 'idle' } : it)) : cur));
  const updateItem = (index: number, patch: Partial<BatchItem>) => items.set((cur) => (index < 0 || index >= cur.length ? cur : cur.map((it, i) => (i === index ? { ...it, ...patch } : it))));

  function stopRunAll(markStopped = true) {
    const wasRunning = runningAll.peek();
    runSeq++; runCtrl?.abort(); runCtrl = null; exportCtrl?.abort(); exportCtrl = null;
    runningAll.set(false); runningIndex.set(null); clearRunningItems();
    if (wasRunning && markStopped) { const s = o.source.peek(); stoppedKey = s ? sourceImageKey(s) : null; o.predicting.set(false); }
  }

  function clear() {
    stoppedKey = null; stopRunAll(false); qaFilter.set({ kind: 'all' });
    const prev = items.peek();
    if (prev.length) { items.set([]); activeIndex.set(0); revokeAll(prev); }
  }

  function invalidatePredictions() {
    stoppedKey = null; stopRunAll(false); qaFilter.set({ kind: 'all' });
    items.set((cur) => (cur.length ? cur.map((it) => ({ ...it, pred: null, predKey: null, status: 'idle', error: null })) : cur));
  }

  const currentKey = () => {
    const id = o.modelId(), on = o.runOn.peek(), inf = untrack(currentInference);
    return id ? batchPredKey(id, on, inferenceConfigKey(inf), currentPrecision(on), currentPresetKey(on, inf, false)) : null;
  };

  function selectIndex(index: number) {
    const list = items.peek();
    if (list.length < 2) return;
    const clamped = Math.max(0, Math.min(list.length - 1, index)), cur = o.source.peek();
    if (clamped === activeIndex.peek() && cur?.kind === 'file' && cur.url === list[clamped]!.url) return;
    stoppedKey = null; activeIndex.set(clamped);
    const item = list[clamped]!, key = currentKey();
    o.onActivateFrame(batchItemSource(item), item.pred && key && item.predKey === key ? item.pred : null);
  }

  function setQaFilter(next: BatchQaFilter) {
    exportCtrl?.abort(); exportCtrl = null; qaFilter.set(next);
    if (next.kind === 'all') return;
    const vis = visibleEntries.peek();
    if (vis.length && !vis.some((e) => e.index === activeIndex.peek())) selectIndex(vis[0]!.index);
  }

  function step(delta: -1 | 1) {
    const list = items.peek();
    if (list.length < 2) return;
    if (qaFilter.peek().kind === 'all') {
      const next = Math.max(0, Math.min(list.length - 1, activeIndex.peek() + delta));
      if (next !== activeIndex.peek()) selectIndex(next);
      return;
    }
    const vis = visibleEntries.peek();
    if (!vis.length) return;
    const pos = vis.findIndex((e) => e.index === activeIndex.peek());
    if (pos < 0) return selectIndex(delta > 0 ? vis[0]!.index : vis.at(-1)!.index);
    const nextPos = Math.max(0, Math.min(vis.length - 1, pos + delta));
    if (nextPos !== pos) selectIndex(vis[nextPos]!.index);
  }

  async function loadFiles(files: readonly File[]) {
    if (!files.length) return;
    const isCurrent = o.choose(), decoded: BatchItem[] = [], failed: string[] = [];
    for (const file of files) {
      if (destroyed || !isCurrent()) return revokeAll(decoded);
      const res = await takeImage(file, file.name);
      if (destroyed || !isCurrent()) return revokeAll(decoded);
      if ('error' in res) { failed.push(res.error); continue; }
      decoded.push({ id: `batch_${++nextBatchId}`, file: res.file, name: res.name, url: URL.createObjectURL(res.file), width: res.width, height: res.height, pred: null, predKey: null, status: 'idle', error: null });
    }
    if (destroyed || !isCurrent()) return revokeAll(decoded);
    if (!decoded.length) return void toast.error(new Error(failed[0] ?? 'None of the selected files could be opened as images.'), 'Unsupported image', { key: 'image' });
    if (failed.length) toast.info(`Skipped ${plural(failed.length, 'unsupported file')}`, failed[0]!);
    if (decoded.length === 1) { const { file, name, url, width, height } = decoded[0]!; clear(); return o.onSingleFile({ kind: 'file', file, name, url, width, height }); }
    stopRunAll(false); stoppedKey = null; qaFilter.set({ kind: 'all' });
    const prev = items.peek();
    o.onEnterBatch(); items.set(decoded); activeIndex.set(0);
    if (prev.length) revokeAll(prev);
    o.onActivateFrame(batchItemSource(decoded[0]!), null, false);
  }

  interface RunCtx { id: string; on: RunOn; localFile: File | null; inf: InferenceConfig; prec: BrowserPrecision; iouOverride: number | null; o2o: boolean; serverPresets: boolean; conf: number; pcc: PerClassConfMap | undefined }

  async function completeIfCut(itemSource: Extract<Source, { kind: 'file' }>, p: Prediction, ctx: RunCtx, sig: AbortSignal): Promise<{ pred: Prediction; haltError?: unknown }> {
    const plan = needsCandidateRefresh(p, ctx.conf, ctx.pcc, ctx.on);
    if (!plan) return { pred: p };
    try { return { pred: await refreshCandidates({ pred: p, plan, engine: o.engine, model: ctx.id, source: itemSource, on: ctx.on, file: ctx.localFile, precision: ctx.prec, inference: ctx.inf, iouOverride: ctx.iouOverride, o2o: ctx.o2o, serverPresets: ctx.serverPresets, signal: sig }) }; }
    catch (e: unknown) {
      if (sig.aborted) return { pred: p };
      markCompletionFailed(p);
      const halt = isOom(e) || (ctx.on !== 'server' && !ctx.localFile && noServerWeights(e)) || (ctx.localFile && ctx.on !== 'server' && isDetectorLoadError(e));
      return halt ? { pred: p, haltError: e } : { pred: p };
    }
  }

  async function runAll() {
    const id = o.modelId(), list = items.peek();
    if (!id || list.length < 2 || runningAll.peek()) return;
    const on = o.runOn.peek(), inf = untrack(currentInference), prec = currentPrecision(on);
    const serverPresets = o.serverPresets ? untrack(() => o.serverPresets!()) : true;
    const isO2o = untrack(() => o.o2o());
    const iouOverride = isO2o ? null : (o.iouOverride ? untrack(() => o.iouOverride!()) : null);
    const ctx: RunCtx = { id, on, localFile: on === 'server' ? null : (o.localWeights.peek().get(id) ?? null), inf, prec, iouOverride, o2o: isO2o, serverPresets, conf: o.conf.peek(), pcc: o.perClassConf?.peek() };
    let key = batchPredKey(id, on, inferenceConfigKey(inf), prec, currentPresetKey(on, inf, false));
    if (list.every((it) => !itemNeedsWork(it, key, ctx.conf, ctx.pcc, on))) return;

    o.cancelSinglePredict(); exportCtrl?.abort(); exportCtrl = null; clearRunningItems();
    o.predicting.set(false); o.weightsMissing.set(false); o.error.set(null); stoppedKey = null;
    const seq = ++runSeq;
    runCtrl?.abort();
    const ctrl = (runCtrl = new AbortController());
    runningAll.set(true);
    let haltedOnNotice = false;
    const aborted = () => destroyed || seq !== runSeq || ctrl.signal.aborted;

    try {
      for (let i = 0; i < items.peek().length; i++) {
        if (aborted()) break;
        const item = items.peek()[i];
        if (!item) break;
        if (!itemNeedsWork(item, key, ctx.conf, ctx.pcc, on)) continue;
        runningIndex.set(i); updateItem(i, { status: 'running', error: null });
        if (i === activeIndex.peek()) { o.predicting.set(true); o.error.set(null); o.weightsMissing.set(false); }
        const itemSource = batchItemSource(item), frameKey = sourceImageKey(itemSource);
        try {
          const basePred = item.status === 'done' && item.pred && item.predKey === key
            ? item.pred
            : await askWithFloors({ engine: o.engine, model: id, source: itemSource, on, file: ctx.localFile, conf: ctx.conf, perClassConf: ctx.pcc, precision: prec, inference: inf, iouOverride: ctx.iouOverride, o2o: ctx.o2o, serverPresets: ctx.serverPresets, signal: ctrl.signal });
          if (aborted()) break;
          const { pred: p, haltError } = await completeIfCut(itemSource, basePred, ctx, ctrl.signal);
          if (aborted()) break;
          // The first detector load can discover a legacy runtime and fall back to Fast.
          key = batchPredKey(id, on, inferenceConfigKey(inf), prec, predPresetKey(p));
          updateItem(i, { pred: p, predKey: key, status: 'done', error: null });
          if (i === activeIndex.peek()) {
            o.pred.set(p); o.predSourceKey.set(frameKey); o.hover.set(null); o.picked.set(null);
            o.error.set(null); o.weightsMissing.set(false); o.predicting.set(false);
          }
          if (haltError) {
            haltedOnNotice = true;
            const kind = await classifyPredictError(haltError, on, ctx.localFile, prec);
            if (aborted()) break;
            if (kind === 'drop-local') o.dropLocal(id, ctx.localFile!, haltError);
            else if (kind === 'weights-missing') o.weightsMissing.set(true);
            else { o.error.set(haltError); if (isOom(haltError)) toast.error(haltError, 'Batch stopped: out of GPU memory'); }
            break;
          }
        } catch (e: unknown) {
          if (aborted()) break;
          const kind = await classifyPredictError(e, on, ctx.localFile, prec);
          if (aborted()) break;
          const isActive = i === activeIndex.peek();
          if (isActive) { o.predicting.set(false); o.pred.set(null); o.predSourceKey.set(null); }
          if (kind === 'drop-local' || kind === 'weights-missing') {
            updateItem(i, { status: 'idle', error: null }); haltedOnNotice = true;
            if (kind === 'drop-local') o.dropLocal(id, ctx.localFile!, e); else o.weightsMissing.set(true);
            break;
          }
          updateItem(i, { pred: null, predKey: null, status: 'error', error: errorText(e) });
          if (isActive) o.error.set(e);
          if (isOom(e) || (ctx.localFile && on !== 'server' && isDetectorLoadError(e))) {
            haltedOnNotice = true; o.error.set(e);
            if (isOom(e) && !isActive) toast.error(e, 'Batch stopped: out of GPU memory');
            break;
          }
        }
      }
    } finally {
      if (seq === runSeq) {
        runCtrl = null;
        const curSrc = o.source.peek();
        if (curSrc && (haltedOnNotice || (items.peek()[activeIndex.peek()]?.status === 'error' && !!o.error.peek()))) stoppedKey = sourceImageKey(curSrc);
        runningAll.set(false); runningIndex.set(null); clearRunningItems();
        if (!destroyed) o.predicting.set(false);
      }
    }
  }

  function runExport(kind: 'json' | 'csv' | 'summary-csv') {
    exportCtrl?.abort(); exportCtrl = null;
    const runOn = o.runOn.peek(), curFilter = filter.peek(), modelId = o.modelId(), modelName = o.model()?.name ?? null;
    const prec = currentPrecision(runOn), inf = untrack(currentInference);
    const fSnap = { ...curFilter, ...(curFilter.perClassConf ? { perClassConf: { ...curFilter.perClassConf } } : {}) };
    const hidden = new Set(o.hidden.peek()), classes = [...untrack(o.classes)], qa = qaFilter.peek();
    const key = modelId ? batchPredKey(modelId, runOn, inferenceConfigKey(inf), prec, currentPresetKey(runOn, inf, false)) : null;

    const doExport = () => {
      const all = items.peek(), exportItems = qa.kind === 'all' ? all : filterBatchItems(all, qa, fSnap, hidden).map((e) => e.item);
      const provisionalFilter = qa.kind !== 'all' && all.some((it) => it.status === 'done' && (isPredictionCutAt(it.pred, fSnap.conf, fSnap.perClassConf) || needsPerClassFloorRefresh(it.pred, fSnap.conf, fSnap.perClassConf)));
      if (qa.kind !== 'all' && !exportItems.length) return toast.info(provisionalFilter ? 'Could not refresh lower thresholds' : 'Nothing to export', provisionalFilter ? 'No images match the cached candidates, and refreshing lower-threshold candidates failed.' : 'No images match this filter after refreshing candidates.');
      if (all.some((it) => it.status === 'done' && needsPerClassFloorRefresh(it.pred, fSnap.conf, fSnap.perClassConf))) toast.info('Exported with higher threshold floor', 'Some images could not refresh lower thresholds; detections below their fetched floor may be missing.');
      const input = { items: exportItems, modelId, modelName, runOn, inference: inferenceMetaOf(inf), filter: fSnap, hidden, classes, qaFilter: qa, ...(provisionalFilter ? { provisionalFilter: true } : {}) };
      return kind === 'json' ? exportBatchJson(input) : kind === 'summary-csv' ? exportBatchSummaryCsv(input) : exportBatchCsv(input);
    };

    const cutIndices = items.peek().map((it, idx) => (it.status === 'done' && needsCandidateRefresh(it.pred, fSnap.conf, fSnap.perClassConf, runOn) ? idx : -1)).filter((i) => i >= 0);
    if (!cutIndices.length || !modelId || !key) return void doExport();
    const ctx: RunCtx = { id: modelId, on: runOn, localFile: runOn !== 'server' ? (o.localWeights.peek().get(modelId) ?? null) : null, inf, prec, iouOverride: fSnap.o2o ? null : (o.iouOverride ? untrack(() => o.iouOverride!()) : null), o2o: fSnap.o2o, serverPresets: o.serverPresets ? untrack(() => o.serverPresets!()) : true, conf: fSnap.conf, pcc: fSnap.perClassConf };
    const ctrl = (exportCtrl = new AbortController());
    void (async () => {
      for (const idx of cutIndices) {
        if (destroyed || ctrl.signal.aborted) return;
        const item = items.peek()[idx];
        if (!item?.pred || item.predKey !== key) continue;
        const { pred: next } = await completeIfCut(batchItemSource(item), item.pred, ctx, ctrl.signal);
        if (destroyed || ctrl.signal.aborted) return;
        if (next !== item.pred) { updateItem(idx, { pred: next }); if (idx === activeIndex.peek() && o.pred.peek() === item.pred) o.pred.set(next); }
      }
      if (!destroyed && !ctrl.signal.aborted) doExport();
    })();
  }

  effect(() => { if (!runningAll.get()) return; const curIdx = activeIndex.get(), runIdx = runningIndex.get(); untrack(() => o.predicting.set(runIdx !== null && runIdx === curIdx)); });

  let lastModelKey: string | null = null, lastLocalFile: File | null = null, lastThreshKey: string | null = null, lastCompare: boolean | null = null;
  effect(() => {
    const id = o.modelId(), on = o.runOn.get(), f = activeLocalFile.get(), inf = currentInference();
    const nextKey = id ? batchPredKey(id, on, inferenceConfigKey(inf), on !== 'server' && o.precision ? o.precision() : 'auto', currentPresetKey(on, inf, true)) : null;
    if (lastModelKey !== null && (nextKey !== lastModelKey || f !== lastLocalFile)) untrack(() => { if (items.peek().length) invalidatePredictions(); });
    lastModelKey = nextKey; lastLocalFile = f;
  });
  effect(() => {
    const k = `${o.conf.get()}|${o.iou.get()}|${o.maxDet.get()}|${perClassConfKey(o.perClassConf?.get())}`;
    if (lastThreshKey !== null && k !== lastThreshKey && untrack(() => runningAll.peek())) untrack(() => stopRunAll());
    lastThreshKey = k;
  });
  effect(() => { const c = o.compare.get(); if (lastCompare !== null && c !== lastCompare && untrack(() => runningAll.peek())) untrack(() => stopRunAll(false)); lastCompare = c; });

  onWindow('keydown', (e: KeyboardEvent) => {
    if (e.defaultPrevented || !active.peek() || e.ctrlKey || e.metaKey || e.altKey || (e.key !== 'ArrowLeft' && e.key !== 'ArrowRight') || document.querySelector('dialog[open]') || (e.target as Element | null)?.closest?.(ARROW_BLOCKED)) return;
    e.preventDefault(); step(e.key === 'ArrowLeft' ? -1 : 1);
  });
  onCleanup(() => { destroyed = true; clear(); });

  const findItemIndex = (s: Source) => (s.kind === 'file' && s.sharedUrl ? items.peek().findIndex((it) => it.file === s.file) : -1);

  return {
    items, activeIndex, active, runningAll, runningIndex, summary, qaFilter, qaCounts, visibleEntries,
    exportableCount, summaryExportableCount, canRunAll, canExport, canExportSummary, classes: o.classes,
    loadFiles, selectIndex, setQaFilter, step, runAll, stopRunAll, clear,
    wasStoppedFor: (s: Source) => stoppedKey !== null && stoppedKey === sourceImageKey(s),
    getCachedPred: (modelId: string, s: Source, runOn: RunOn, inferenceKey = 'standard', presetKey?: string): Prediction | null => {
      const item = items.peek()[findItemIndex(s)];
      return item?.pred && item.predKey === batchPredKey(modelId, runOn, inferenceKey, currentPrecision(runOn), presetKey) ? item.pred : null;
    },
    recordSingleResult: (s: Source, modelId: string, runOn: RunOn, pred: Prediction | null, err: unknown, inferenceKey = 'standard', presetKey?: string) => {
      const idx = findItemIndex(s);
      if (idx < 0) return;
      if (pred) updateItem(idx, { pred, predKey: batchPredKey(modelId, runOn, inferenceKey, currentPrecision(runOn), presetKey), status: 'done', error: null });
      else if (err) updateItem(idx, { pred: null, predKey: null, status: 'error', error: errorText(err) });
    },
    recordSingleBusy: (s: Source, busy: boolean) => {
      if (runningAll.peek()) return;
      const idx = findItemIndex(s), cur = items.peek()[idx];
      if (!cur) return;
      if (busy && cur.status !== 'done') updateItem(idx, { status: 'running', error: null });
      else if (!busy && cur.status === 'running') updateItem(idx, { status: cur.pred ? 'done' : 'idle' });
    },
    detectionCountFor: (item: BatchItem): { count: number; cut: boolean } | null => {
      if (item.status !== 'done' || !item.pred) return null;
      const f = filter.get();
      return { count: filterBatchBoxes(item.pred, f, o.hidden.get()).length, cut: isPredictionCutAt(item.pred, f.conf, f.perClassConf) };
    },
    onExportJson: () => runExport('json'), onExportCsv: () => runExport('csv'), onExportSummaryCsv: () => runExport('summary-csv'),
  };
}

export type BatchSession = ReturnType<typeof useBatchSession>;
