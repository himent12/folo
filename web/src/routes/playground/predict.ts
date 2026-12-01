// Playground image sources, server/browser WASM prediction dispatch, candidate-floor completion, and Model A predict hook.
import { computed, effect, signal, untrack, type Signal } from 'fw';
import { ApiError, type Api, type WeightsFormat } from '$lib/api/client';
import { hub } from '$lib/api/index';
import type { MockApi } from '$lib/api/mock';
import type { Dataset, DatasetImage as Img, PredictInput, PredictOptions, Prediction } from '$lib/api/types';
import { effectiveMinConf, thresholdForClass } from '$lib/detect/nms';
import {
  DEFAULT_INFERENCE_CONFIG, inferenceConfigKey, inferenceMetaKey, inferenceMetaOf, isDetectorLoadError,
  normalizeBrowserPrecision, sanitizeWasmPerClassConf, toServerTilePayload, toServerTtaPayload,
  type Backend, type BrowserEngine, type BrowserPrecision, type InferenceConfig, type WasmDetectOptions,
} from '$lib/inference/browser';
import { errorDetail, toast } from '$lib/ui/toast';
import { perClassConfKey, type PerClassConfMap } from './perClassConf';

export type Det = Prediction['boxes'][number];
export type Source =
  | { kind: 'file'; file: Blob; name: string; url: string; width: number; height: number; sharedUrl?: boolean }
  | { kind: 'dataset'; ds: Dataset; img: Img; at?: number };
export type RunOn = 'server' | Backend;
export type PredictErrorKind = 'drop-local' | 'weights-missing' | 'error';

export const FETCH = { conf: 0.01, iou: 1, max_det: 1000 };
export const ALL = { ...FETCH, max_det: 30_000 };
export const DEFAULTS = { conf: 0.25, iou: 0.7, maxDet: 300 };
export const BACKEND_NAME: Record<Backend, string> = { webgpu: 'WebGPU', cpu: 'CPU' };
export const px = (v: number) => Math.round(v);
export const score = (v: number) => v.toFixed(2);

const blobIds = new WeakMap<Blob, number>();
let nextBlobId = 0;

/** Stable cache key for a Playground image source (file identity or dataset+image id). */
export function sourceImageKey(s: Source): string {
  if (s.kind === 'dataset') return `dataset:${s.ds.id}:${s.img.id}`;
  let id = blobIds.get(s.file);
  if (id === undefined) blobIds.set(s.file, (id = ++nextBlobId));
  return `file:${id}`;
}

/** The image's bytes, for the in-browser runtime. */
export async function imageBlob(s: Source, sig: AbortSignal): Promise<Blob> {
  if (s.kind === 'file') return s.file;
  const res = await fetch(await hub.api.imageUrl(s.ds.id, s.img.id), { signal: sig });
  if (!res.ok) throw new Error(`Could not read ${s.img.file} (HTTP ${res.status}).`);
  return res.blob();
}

async function readSafetensorsHeaderLen(file: Blob, maxLen: bigint): Promise<{ n: bigint; firstByte: number } | null> {
  if (file.size < 10) return null;
  try {
    const head = new DataView(await file.slice(0, 9).arrayBuffer());
    const n = head.getBigUint64(0, true);
    return n >= 2n && n <= maxLen && 8n + n <= BigInt(file.size) ? { n, firstByte: head.getUint8(8) } : null;
  } catch { return null; }
}

/** Whether `file` starts like a .folo (safetensors) file. Reads its first 9 bytes only. */
export async function looksLikeFolo(file: Blob): Promise<boolean> {
  const h = await readSafetensorsHeaderLen(file, 100_000_000n);
  return h !== null && h.firstByte === 0x7b;
}

/** Inspects a local `.folo` file's safetensors JSON header for embedded `folo.quant` INT8 metadata. */
export async function hasFoloQuantMetadata(file: Blob): Promise<boolean> {
  const h = await readSafetensorsHeaderLen(file, 2_000_000n);
  if (!h) return false;
  try {
    const parsed = JSON.parse(new TextDecoder().decode(await file.slice(8, 8 + Number(h.n)).arrayBuffer())) as { __metadata__?: Record<string, unknown> };
    return typeof parsed.__metadata__?.['folo.quant'] === 'string' && parsed.__metadata__['folo.quant'].length > 0;
  } catch { return false; }
}

export function buildWasmDetectOptions(opts: { conf: number; iou: number; maxDet: number; perClassConf?: Readonly<Record<number, number>> | null; confInclusive?: boolean }): WasmDetectOptions {
  const perClassConf = sanitizeWasmPerClassConf(opts.perClassConf);
  return {
    conf: opts.conf, iou: opts.iou, maxDet: opts.maxDet,
    ...(perClassConf ? { perClassConf } : {}),
    ...(perClassConf || opts.confInclusive !== undefined ? { confInclusive: opts.confInclusive ?? true } : {}),
  };
}

export function simulate(p: Prediction, backend: Backend): Prediction {
  const t = backend === 'webgpu' ? { preprocess_ms: 2.5, inference_ms: 11.1, postprocess_ms: 0.2 } : { preprocess_ms: 6, inference_ms: 477, postprocess_ms: 8 };
  return { ...p, backend, device: backend === 'webgpu' ? 'gpu:0' : 'cpu', timing: { ...t, total_ms: t.preprocess_ms + t.inference_ms + t.postprocess_ms } };
}

export const candidateFloor = (p: Prediction, cap = FETCH.max_det): number | null =>
  p.boxes.length < cap ? null : p.boxes.reduce((m, b) => Math.min(m, b.score), Infinity);

export const noServerWeights = (e: unknown): boolean =>
  e instanceof ApiError && (e.status === 404 || e.status === 405 || e.status === 501) && e.code !== 'model_not_found';

export function serverFetchConf(minWantedConf: number): number {
  if (!Number.isFinite(minWantedConf) || minWantedConf >= FETCH.conf) return FETCH.conf;
  return minWantedConf <= 1e-4 ? 0 : Math.max(0, Math.floor((minWantedConf - 1e-4) * 1_000_000) / 1_000_000);
}

export const browserWeightsFormat = (backend: Backend, precision?: BrowserPrecision): WeightsFormat => {
  const p = normalizeBrowserPrecision(precision);
  return backend === 'cpu' && (p === 'auto' || p === 'int8') ? 'stored' : 'f16';
};

export const activeLocalWeightsFile = (runOn: () => RunOn, modelId: () => string | null, localWeights: Signal<Map<string, File>>) =>
  computed(() => { const on = runOn(), id = modelId(); return on === 'server' || !id ? null : (localWeights.get().get(id) ?? null); });

export function classifyPredictErrorSync(e: unknown, on: RunOn, file: File | null, precision: BrowserPrecision): PredictErrorKind | 'check-folo' {
  if (file && on !== 'server' && isDetectorLoadError(e)) return precision === 'int8' ? 'check-folo' : 'drop-local';
  return on !== 'server' && !file && noServerWeights(e) ? 'weights-missing' : 'error';
}

export async function classifyPredictError(e: unknown, on: RunOn, file: File | null, precision: BrowserPrecision): Promise<PredictErrorKind> {
  const sync = classifyPredictErrorSync(e, on, file, precision);
  return sync === 'check-folo' ? ((await looksLikeFolo(file!)) ? 'error' : 'drop-local') : sync;
}

export interface PredictTarget {
  engine: BrowserEngine;
  model: string;
  source: Source;
  on: RunOn;
  file: File | null;
  precision?: BrowserPrecision;
  inference?: InferenceConfig;
  signal: AbortSignal;
}

/** One prediction of the Playground's image with `options`, on server or in browser WASM. */
export function ask(r: PredictTarget & { api: Api; options: typeof FETCH; perClassConf?: Readonly<Record<number, number>> | null; confInclusive?: boolean }): Promise<Prediction> {
  const { api, model, source: s, on, options, inference, signal: sig } = r;
  const input: PredictInput = s.kind === 'file' ? { kind: 'file', file: s.file } : { kind: 'dataset', dataset_id: s.ds.id, image_id: s.img.id };
  const effectiveMaxDet = inference?.mode === 'sahi' || inference?.mode === 'tta' ? Math.max(options.max_det, ALL.max_det) : options.max_det;
  if (on === 'server') {
    const opts: PredictOptions = { model_id: model, ...options, max_det: effectiveMaxDet };
    if (inference?.mode === 'sahi') opts.tile = toServerTilePayload(inference.tile, effectiveMaxDet);
    else if (inference?.mode === 'tta') opts.tta = toServerTtaPayload(inference.tta, effectiveMaxDet, options.iou);
    const meta = inferenceMetaOf(inference);
    return api.predict(input, opts, sig).then((p) => (meta ? { ...p, inference: meta } : p));
  }
  if (api.mock) return (api as unknown as MockApi).predictInPage(input, { model_id: model, ...options }).then((p) => simulate(p, on));
  const effPrec = normalizeBrowserPrecision(r.precision ?? inference?.precision);
  const weightsFormat = browserWeightsFormat(on, effPrec);
  const wasmOpts = buildWasmDetectOptions({ conf: options.conf, iou: options.iou, maxDet: effectiveMaxDet, perClassConf: r.perClassConf, confInclusive: r.confInclusive });
  const tagPromise = r.file ? Promise.resolve(null) : weightsFormat === 'stored' ? api.modelWeightsTag(model, sig, 'stored') : api.modelWeightsTag(model, sig);
  return tagPromise.then((tag) => {
    if (sig.aborted) throw new DOMException('Superseded', 'AbortError');
    return r.engine.predict({
      modelId: model, file: r.file,
      download: () => (weightsFormat === 'stored' ? api.modelWeights(model, undefined, 'stored') : api.modelWeights(model)),
      tag, weightsFormat, backend: on, precision: effPrec,
      image: () => imageBlob(s, sig), imageKey: sourceImageKey(s),
      options: {
        conf: wasmOpts.conf ?? options.conf, iou: wasmOpts.iou ?? options.iou, maxDet: wasmOpts.maxDet ?? effectiveMaxDet,
        ...(wasmOpts.perClassConf ? { perClassConf: wasmOpts.perClassConf } : {}),
        ...(wasmOpts.confInclusive !== undefined ? { confInclusive: wasmOpts.confInclusive } : {}),
      },
      inference, signal: sig,
    });
  });
}

// --- Candidate-floor tracking, loose/full fetches, shared dispatch, and auto-completion ---

const ALL_KEY = 'all-candidates';
const complete = new WeakSet<Prediction>();
const completionFailed = new WeakSet<Prediction>();
const fetchedFloors = new WeakMap<Prediction, { base: number; inclusive: boolean; perClass: PerClassConfMap }>();

export interface RefreshPlan { useAll: boolean; lowMap: PerClassConfMap | undefined; fetchConf: number; key: string }

function collectIntMap(src: Readonly<Record<number, number>> | null | undefined, pred?: (v: number) => boolean): PerClassConfMap {
  const out: PerClassConfMap = {};
  if (!src) return out;
  for (const [k, v] of Object.entries(src)) {
    const id = Number(k);
    if (Number.isInteger(id) && id >= 0 && Number.isFinite(v) && (!pred || pred(v))) out[id] = v;
  }
  return out;
}

/** Extracts only per-class overrides strictly below `FETCH.conf` (`0.01`). */
export function loosePerClassFloor(perClassConf?: Readonly<Record<number, number>> | null): PerClassConfMap | undefined {
  const out = collectIntMap(perClassConf, (v) => v >= 0 && v < FETCH.conf);
  return Object.keys(out).length ? out : undefined;
}

export function recordFetchedFloors(p: Prediction, base: number, perClass?: Readonly<Record<number, number>> | null, inclusive = false): void {
  fetchedFloors.set(p, { base, inclusive, perClass: collectIntMap(perClass) });
}

export function needsPerClassFloorRefresh(p: Prediction | null, conf: number, perClassConf?: Readonly<Record<number, number>> | null): boolean {
  if (!p) return false;
  const { base = FETCH.conf, inclusive = false, perClass: prevMap = {} } = fetchedFloors.get(p) ?? {};
  const missing = (wanted: number, fetched: number) =>
    Number.isFinite(wanted) && (wanted < fetched - 1e-6 || (!inclusive && wanted < FETCH.conf && fetched > 0 && Math.abs(wanted - fetched) <= 1e-6));
  if (missing(conf, base)) return true;
  for (const [k, prevFloor] of Object.entries(prevMap)) if (missing(thresholdForClass(Number(k), conf, perClassConf), prevFloor)) return true;
  if (perClassConf) for (const [k, wanted] of Object.entries(perClassConf)) if (missing(wanted, prevMap[Number(k)] ?? base)) return true;
  return false;
}

export const markPredictionComplete = (p: Prediction): void => { completionFailed.delete(p); complete.add(p); };
export const markCompletionFailed = (p: Prediction): void => void completionFailed.add(p);
export const hasCompletionFailed = (p: Prediction): boolean => completionFailed.has(p);

export function isPredictionCutAt(p: Prediction | null, conf: number, perClassConf?: Readonly<Record<number, number>> | null): boolean {
  if (!p) return false;
  const f = candidateFloor(p, p.inference || complete.has(p) ? ALL.max_det : FETCH.max_det);
  return f !== null && effectiveMinConf(conf, perClassConf) <= f;
}

export function needsCompletionAt(p: Prediction | null, conf: number, perClassConf?: Readonly<Record<number, number>> | null): boolean {
  if (!p || p.inference || complete.has(p)) return false;
  const f = candidateFloor(p, FETCH.max_det);
  return f !== null && effectiveMinConf(conf, perClassConf) <= f;
}

export function needsCandidateRefresh(p: Prediction | null, conf: number, perClassConf?: Readonly<Record<number, number>> | null, on?: RunOn): RefreshPlan | null {
  if (!p) return null;
  const capNeeded = needsCompletionAt(p, conf, perClassConf), floorNeeded = needsPerClassFloorRefresh(p, conf, perClassConf);
  if (!capNeeded && !floorNeeded) return null;
  const useAll = capNeeded || complete.has(p), isBrowser = on ? on !== 'server' : !!p.backend;
  const lowMap = isBrowser ? loosePerClassFloor(perClassConf) : undefined;
  const fetchConf = isBrowser ? Math.min(FETCH.conf, conf) : serverFetchConf(effectiveMinConf(conf, perClassConf));
  return { useAll, lowMap, fetchConf, key: `${useAll ? 'all' : 'fetch'}|${fetchConf}|${perClassConfKey(lowMap)}` };
}

export async function askWithFloors(r: PredictTarget & { conf: number; perClassConf?: Readonly<Record<number, number>> | null; plan?: RefreshPlan }): Promise<Prediction> {
  const browser = r.on !== 'server';
  const lowMap = r.plan ? (browser ? r.plan.lowMap : undefined) : browser ? loosePerClassFloor(r.perClassConf) : undefined;
  const base = r.plan?.useAll ? ALL : FETCH;
  const reqConf = r.plan ? r.plan.fetchConf : browser ? Math.min(FETCH.conf, r.conf) : serverFetchConf(effectiveMinConf(r.conf, r.perClassConf));
  const reqOpts = reqConf === base.conf ? base : { ...base, conf: reqConf };
  const p = await ask({
    api: hub.api, engine: r.engine, model: r.model, source: r.source, on: r.on, file: r.file, options: reqOpts,
    ...(lowMap ? { perClassConf: lowMap, confInclusive: true } : {}),
    ...(browser && reqConf < FETCH.conf ? { confInclusive: true } : {}),
    precision: r.precision, inference: r.inference, signal: r.signal,
  });
  if (!r.signal.aborted) recordFetchedFloors(p, reqOpts.conf, lowMap, browser && (!!lowMap || reqConf < FETCH.conf));
  return p;
}

export async function refreshCandidates(r: PredictTarget & { pred: Prediction; plan: RefreshPlan }): Promise<Prediction> {
  const all = await askWithFloors({
    engine: r.engine, model: r.model, source: r.source, on: r.on, file: r.file,
    conf: r.plan.fetchConf, precision: r.precision, inference: r.inference, signal: r.signal, plan: r.plan,
  });
  if (r.signal.aborted) return r.pred;
  const next = { ...all, timing: r.pred.timing, cold: r.pred.cold, ...(r.pred.inference ? { inference: r.pred.inference } : {}) };
  r.engine.copyPredictionInfo(all, next);
  if (r.plan.useAll) markPredictionComplete(next);
  const info = fetchedFloors.get(all);
  if (info) fetchedFloors.set(next, info);
  return next;
}

/** Shared single/compare prediction dispatch: clears stale boxes, runs `askWithFloors`, and settles success or classified errors atomically. */
export function dispatchPrediction(r: Omit<PredictTarget, 'signal'> & {
  conf: number; perClassConf?: Readonly<Record<number, number>> | null; precision: BrowserPrecision; inference: InferenceConfig;
  infKey: string; precChanged: boolean; ctrl: AbortController;
  pred: Signal<Prediction | null>; predSourceKey: Signal<string | null>; predicting: Signal<boolean>;
  error: Signal<unknown>; weightsMissing: Signal<boolean>; hover: Signal<Det | null>; picked: Signal<Det | null>;
  onStart?: (staleModelChanged: boolean) => void; onSuccess?: (p: Prediction) => void; onSettled?: () => void;
  onFailure: (kind: PredictErrorKind, e: unknown) => void;
}): void {
  const frameKey = sourceImageKey(r.source);
  untrack(() => {
    r.predicting.set(true); r.error.set(null); r.weightsMissing.set(false);
    const p = r.pred.get();
    const stale = !!p && (p.model_id !== r.model || (p.backend ?? 'server') !== r.on || inferenceMetaKey(p.inference) !== r.infKey || r.precChanged);
    r.onStart?.(stale && p!.model_id !== r.model);
    if (stale) { r.pred.set(null); r.predSourceKey.set(null); r.hover.set(null); r.picked.set(null); }
  });
  const finishErr = (kind: PredictErrorKind, e: unknown) => {
    if (r.ctrl.signal.aborted) return;
    r.onSettled?.(); r.pred.set(null); r.predSourceKey.set(null); r.onFailure(kind, e); r.predicting.set(false);
  };
  askWithFloors({
    engine: r.engine, model: r.model, source: r.source, on: r.on, file: r.file,
    conf: r.conf, perClassConf: r.perClassConf, precision: r.precision, inference: r.inference, signal: r.ctrl.signal,
  }).then(
    (p) => {
      if (r.ctrl.signal.aborted) return;
      r.onSettled?.(); r.pred.set(p); r.predSourceKey.set(frameKey); r.hover.set(null); r.picked.set(null); r.predicting.set(false); r.onSuccess?.(p);
    },
    (e: unknown) => {
      if (r.ctrl.signal.aborted) return;
      const sync = classifyPredictErrorSync(e, r.on, r.file, r.precision);
      if (sync !== 'check-folo') return finishErr(sync, e);
      void looksLikeFolo(r.file!).then((ok) => finishErr(ok ? 'error' : 'drop-local', e), () => finishErr('drop-local', e));
    },
  );
}

/** Upgrades a cut/under-floored active prediction once in a single pass; returns whether the active answer is cut. */
export function askAllWhenCut(o: {
  pred: Signal<Prediction | null>; conf: () => number; perClassConf?: () => PerClassConfMap;
  model: () => string | null; source: () => Source | null; runOn: () => RunOn; precision?: () => BrowserPrecision;
  file: (model: string) => File | null; busy: () => boolean; engine: BrowserEngine; inference?: () => InferenceConfig;
  weightsMissing: () => void; onCompleted?: (source: Source, model: string, runOn: RunOn, next: Prediction) => void;
}): () => boolean {
  const floor = computed(() => { const p = o.pred.get(); return p ? candidateFloor(p, p.inference || complete.has(p) ? ALL.max_det : FETCH.max_det) : null; });
  const short = computed(
    () => { const p = o.pred.get(); if (!p) return null; const plan = needsCandidateRefresh(p, o.conf(), o.perClassConf?.(), o.runOn()); return plan ? { pred: p, plan } : null; },
    { equals: (a, b) => a === b || (a !== null && b !== null && a.pred === b.pred && a.plan.key === b.plan.key) },
  );
  const retry = signal(0);
  let failed: Prediction | null = null, lastRetry = 0;
  const takeBack = () => { if (failed) toast.clear(ALL_KEY); failed = null; };
  effect(() => { if (o.pred.get() !== failed) takeBack(); });
  effect(() => takeBack);

  effect(() => {
    const job = short.get(), p = job?.pred ?? null, plan = job?.plan ?? null, id = o.model(), s = o.source(), on = o.runOn();
    const retryTick = retry.get(), explicitRetry = retryTick !== lastRetry;
    lastRetry = retryTick;
    if (!p || !plan || !id || !s || p.model_id !== id || o.busy() || (!explicitRetry && completionFailed.has(p))) return;
    completionFailed.delete(p);
    const file = o.file(id), inference = o.inference ? untrack(() => o.inference!()) : DEFAULT_INFERENCE_CONFIG;
    if (inferenceMetaKey(p.inference) !== inferenceConfigKey(inference)) return;
    const ctrl = new AbortController();
    refreshCandidates({ pred: p, plan, engine: o.engine, model: id, source: s, on, file, precision: on !== 'server' && o.precision ? untrack(() => o.precision!()) : undefined, inference, signal: ctrl.signal }).then(
      (next) => { if (ctrl.signal.aborted || o.pred.peek() !== p) return; takeBack(); o.pred.set(next); o.onCompleted?.(s, id, on, next); },
      (e: unknown) => {
        if (ctrl.signal.aborted || o.pred.peek() !== p) return;
        if (on !== 'server' && !file && noServerWeights(e)) return o.weightsMissing();
        completionFailed.add(p);
        const below = floor.peek()?.toFixed(2);
        failed = p;
        toast.show({
          tone: 'error', title: 'Could not load every candidate',
          detail: below ? `Some boxes scored below ${below} may be missing. ${errorDetail(e)}` : errorDetail(e),
          action: { label: 'Retry', run: () => retry.set(retry.peek() + 1) }, key: ALL_KEY,
        });
      },
    );
    return () => ctrl.abort();
  });
  return () => floor.get() !== null;
}

// --- Model A single-prediction hook ---

export interface SinglePredictInput {
  modelId: () => string | null; source: Signal<Source | null>; runOn: Signal<RunOn>; localWeights: Signal<Map<string, File>>;
  retryTick: Signal<number>; restored: (model: string, s: Source, runOn: string, infKey?: string) => boolean;
  consumeReuse?: (model: string, s: Source, runOn: RunOn) => boolean;
  pred: Signal<Prediction | null>; predSourceKey: Signal<string | null>; predicting: Signal<boolean>;
  error: Signal<unknown>; weightsMissing: Signal<boolean>; hidden: Signal<Set<number>>; hover: Signal<Det | null>; picked: Signal<Det | null>;
  conf: Signal<number>; perClassConf?: Signal<PerClassConfMap>; engine: BrowserEngine;
  inference?: () => InferenceConfig; precision?: () => BrowserPrecision; dropLocal: (id: string, f: File, e: unknown) => void;
  isLiveStream?: () => boolean; isBatchRunningAll?: () => boolean;
  getCachedBatchPred?: (model: string, s: Source, runOn: RunOn, inferenceKey?: string) => Prediction | null;
  wasBatchStopped?: (s: Source) => boolean;
  onBatchResult?: (s: Source, model: string, runOn: RunOn, pred: Prediction | null, error: unknown, inferenceKey?: string) => void;
  onBatchBusy?: (s: Source, busy: boolean) => void; onRegisterAbort?: (abort: () => void) => void;
}

export function useSinglePredict(o: SinglePredictInput): () => boolean {
  const activeFile = activeLocalWeightsFile(() => o.runOn.get(), o.modelId, o.localWeights);
  let lastRetry = 0, lastPredPrecision: BrowserPrecision | null = null, activeCtrl: AbortController | null = null;
  o.onRegisterAbort?.(() => { if (!activeCtrl) return; activeCtrl.abort(); activeCtrl = null; o.predicting.set(false); });

  effect(() => {
    const id = o.modelId(), s = o.source.get(), on = o.runOn.get(), file = activeFile.get();
    const inf = o.inference ? o.inference() : DEFAULT_INFERENCE_CONFIG, infKey = inferenceConfigKey(inf);
    const prec: BrowserPrecision = on !== 'server' && o.precision ? o.precision() : 'auto';
    const retry = o.retryTick.get(), explicitRetry = retry !== lastRetry;
    lastRetry = retry;
    if (o.isBatchRunningAll?.()) return;

    if (!id || !s || untrack(() => o.restored(id, s, on, infKey) || !!o.consumeReuse?.(id, s, on))) {
      return untrack(() => {
        const curPred = o.pred.peek();
        if (s && curPred) { o.predSourceKey.set(sourceImageKey(s)); if (id) o.onBatchResult?.(s, id, on, curPred, null, infKey); }
        o.predicting.set(false); o.error.set(null); o.weightsMissing.set(false);
      });
    }
    const cached = !explicitRetry ? untrack(() => o.getCachedBatchPred?.(id, s, on, infKey) ?? null) : null;
    if (cached) {
      return untrack(() => {
        const same = o.pred.peek() === cached;
        o.pred.set(cached); o.predSourceKey.set(sourceImageKey(s)); o.predicting.set(false);
        if (!same) { o.error.set(null); o.weightsMissing.set(false); }
      });
    }
    if (!explicitRetry && untrack(() => !!o.wasBatchStopped?.(s))) return untrack(() => o.predicting.set(false));

    const ctrl = (activeCtrl = new AbortController());
    const precChanged = on !== 'server' && lastPredPrecision !== null && lastPredPrecision !== prec;
    lastPredPrecision = on !== 'server' ? prec : null;
    dispatchPrediction({
      engine: o.engine, model: id, source: s, on, file, conf: untrack(() => o.conf.peek()), perClassConf: untrack(() => o.perClassConf?.peek()),
      precision: prec, inference: inf, infKey, precChanged, ctrl, pred: o.pred, predSourceKey: o.predSourceKey,
      predicting: o.predicting, error: o.error, weightsMissing: o.weightsMissing, hover: o.hover, picked: o.picked,
      onStart: (modelChanged) => { o.onBatchBusy?.(s, true); if (modelChanged) o.hidden.set(new Set()); },
      onSettled: () => { if (activeCtrl === ctrl) activeCtrl = null; },
      onSuccess: (p) => o.onBatchResult?.(s, id, on, p, null, infKey),
      onFailure: (kind, e) => {
        o.hover.set(null); o.picked.set(null); o.onBatchBusy?.(s, false);
        if (kind === 'drop-local') o.dropLocal(id, file!, e);
        else if (kind === 'weights-missing') o.weightsMissing.set(true);
        else { o.error.set(e); o.onBatchResult?.(s, id, on, null, e, infKey); }
      },
    });
    return () => { ctrl.abort(); if (activeCtrl === ctrl) activeCtrl = null; untrack(() => o.onBatchBusy?.(s, false)); };
  });

  return askAllWhenCut({
    pred: o.pred, conf: () => o.conf.get(), perClassConf: o.perClassConf ? () => o.perClassConf!.get() : undefined,
    model: o.modelId, source: () => o.source.get(), runOn: () => o.runOn.get(),
    precision: o.precision ? () => untrack(() => o.precision!()) : undefined, file: () => activeFile.peek(),
    busy: () => o.predicting.get() || !!o.isLiveStream?.() || !!o.isBatchRunningAll?.(), engine: o.engine,
    inference: () => (o.inference ? untrack(() => o.inference!()) : DEFAULT_INFERENCE_CONFIG),
    weightsMissing: () => o.weightsMissing.set(true),
    onCompleted: (s, id, on, next) => o.onBatchResult?.(s, id, on, next, null, inferenceMetaKey(next.inference)),
  });
}
