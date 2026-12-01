// Server and browser WASM predictions for Playground, plus `.folo` safetensors header checks and error classification.
import { computed, type Signal } from 'fw';
import { ApiError, type Api, type WeightsFormat } from '$lib/api/client';
import type { MockApi } from '$lib/api/mock';
import type { PredictInput, PredictOptions, Prediction } from '$lib/api/types';
import {
  inferenceMetaOf,
  isDetectorLoadError,
  normalizeBrowserPrecision,
  sanitizeWasmPerClassConf,
  toServerTilePayload,
  toServerTtaPayload,
  type Backend,
  type BrowserEngine,
  type BrowserPrecision,
  type InferenceConfig,
  type WasmDetectOptions,
} from '$lib/inference/browser';
import { imageBlob, sourceImageKey, type Source } from './source';

export const FETCH = { conf: 0.01, iou: 1, max_det: 1000 };
export const ALL = { ...FETCH, max_det: 30_000 };
export const DEFAULTS = { conf: 0.25, iou: 0.7, maxDet: 300 };
export const BACKEND_NAME: Record<Backend, string> = { webgpu: 'WebGPU', cpu: 'CPU' };
export type RunOn = 'server' | Backend;
export type PredictErrorKind = 'drop-local' | 'weights-missing' | 'error';

/** Whether `file` starts like a .folo (safetensors) file. Reads its first 9 bytes only. */
export async function looksLikeFolo(file: Blob): Promise<boolean> {
  if (file.size < 10) return false;
  try {
    const head = new DataView(await file.slice(0, 9).arrayBuffer());
    const n = head.getBigUint64(0, true);
    return n >= 2n && n <= 100_000_000n && 8n + n <= BigInt(file.size) && head.getUint8(8) === 0x7b;
  } catch {
    return false;
  }
}

/** Inspects a local `.folo` file's safetensors JSON header for embedded `folo.quant` INT8 metadata. */
export async function hasFoloQuantMetadata(file: Blob): Promise<boolean> {
  if (file.size < 10) return false;
  try {
    const n = new DataView(await file.slice(0, 8).arrayBuffer()).getBigUint64(0, true);
    if (n < 2n || n > 2_000_000n || 8n + n > BigInt(file.size)) return false;
    const parsed = JSON.parse(new TextDecoder().decode(await file.slice(8, 8 + Number(n)).arrayBuffer())) as { __metadata__?: Record<string, unknown> };
    return typeof parsed.__metadata__?.['folo.quant'] === 'string' && parsed.__metadata__['folo.quant'].length > 0;
  } catch {
    return false;
  }
}

/** Builds `folo-wasm` per-call detect options (`conf`, `iou`, `maxDet`, `perClassConf`, `confInclusive`). */
export function buildWasmDetectOptions(opts: {
  conf: number;
  iou: number;
  maxDet: number;
  perClassConf?: Readonly<Record<number, number>> | null;
  confInclusive?: boolean;
}): WasmDetectOptions {
  const perClassConf = sanitizeWasmPerClassConf(opts.perClassConf);
  return {
    conf: opts.conf,
    iou: opts.iou,
    maxDet: opts.maxDet,
    ...(perClassConf ? { perClassConf } : {}),
    ...(perClassConf || opts.confInclusive !== undefined ? { confInclusive: opts.confInclusive ?? true } : {}),
  };
}

/** The demo simulates the browser path with documented speeds (docs/WASM.md). */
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

export function browserWeightsFormat(backend: Backend, precision?: BrowserPrecision): WeightsFormat {
  const p = normalizeBrowserPrecision(precision);
  return backend === 'cpu' && (p === 'auto' || p === 'int8') ? 'stored' : 'f16';
}

export const activeLocalWeightsFile = (runOn: () => RunOn, modelId: () => string | null, localWeights: Signal<Map<string, File>>) =>
  computed(() => {
    const on = runOn();
    const id = modelId();
    return on === 'server' || !id ? null : (localWeights.get().get(id) ?? null);
  });

/** Synchronous fast-path error classification; returns `'check-folo'` only when an int8 detector load error needs header inspection. */
export function classifyPredictErrorSync(
  e: unknown,
  on: RunOn,
  file: File | null,
  precision: BrowserPrecision,
): PredictErrorKind | 'check-folo' {
  if (file && on !== 'server' && isDetectorLoadError(e)) return precision === 'int8' ? 'check-folo' : 'drop-local';
  return on !== 'server' && !file && noServerWeights(e) ? 'weights-missing' : 'error';
}

export async function classifyPredictError(e: unknown, on: RunOn, file: File | null, precision: BrowserPrecision): Promise<PredictErrorKind> {
  const sync = classifyPredictErrorSync(e, on, file, precision);
  return sync === 'check-folo' ? ((await looksLikeFolo(file!)) ? 'error' : 'drop-local') : sync;
}

/** One prediction of the Playground's image with `options`, on server or in browser WASM. */
export function ask(r: {
  api: Api;
  engine: BrowserEngine;
  model: string;
  source: Source;
  on: RunOn;
  file: File | null;
  options: typeof FETCH;
  perClassConf?: Readonly<Record<number, number>> | null;
  confInclusive?: boolean;
  precision?: BrowserPrecision;
  inference?: InferenceConfig;
  signal: AbortSignal;
}): Promise<Prediction> {
  const { api, model, source: s, on, options, inference, signal } = r;
  const input: PredictInput = s.kind === 'file' ? { kind: 'file', file: s.file } : { kind: 'dataset', dataset_id: s.ds.id, image_id: s.img.id };
  const effectiveMaxDet = inference?.mode === 'sahi' || inference?.mode === 'tta' ? Math.max(options.max_det, ALL.max_det) : options.max_det;
  if (on === 'server') {
    const opts: PredictOptions = { model_id: model, ...options, max_det: effectiveMaxDet };
    if (inference?.mode === 'sahi') opts.tile = toServerTilePayload(inference.tile, effectiveMaxDet);
    else if (inference?.mode === 'tta') opts.tta = toServerTtaPayload(inference.tta, effectiveMaxDet, options.iou);
    const meta = inferenceMetaOf(inference);
    return api.predict(input, opts, signal).then((p) => (meta ? { ...p, inference: meta } : p));
  }
  if (api.mock) return (api as unknown as MockApi).predictInPage(input, { model_id: model, ...options }).then((p) => simulate(p, on));
  const effPrec = normalizeBrowserPrecision(r.precision ?? inference?.precision);
  const weightsFormat = browserWeightsFormat(on, effPrec);
  const wasmOpts = buildWasmDetectOptions({ conf: options.conf, iou: options.iou, maxDet: effectiveMaxDet, perClassConf: r.perClassConf, confInclusive: r.confInclusive });
  const tagPromise = r.file ? Promise.resolve(null) : weightsFormat === 'stored' ? api.modelWeightsTag(model, signal, 'stored') : api.modelWeightsTag(model, signal);
  return tagPromise.then((tag) => {
    if (signal.aborted) throw new DOMException('Superseded', 'AbortError');
    return r.engine.predict({
      modelId: model,
      file: r.file,
      download: () => (weightsFormat === 'stored' ? api.modelWeights(model, undefined, 'stored') : api.modelWeights(model)),
      tag,
      weightsFormat,
      backend: on,
      precision: effPrec,
      image: () => imageBlob(s, signal),
      imageKey: sourceImageKey(s),
      options: {
        conf: wasmOpts.conf ?? options.conf,
        iou: wasmOpts.iou ?? options.iou,
        maxDet: wasmOpts.maxDet ?? effectiveMaxDet,
        ...(wasmOpts.perClassConf ? { perClassConf: wasmOpts.perClassConf } : {}),
        ...(wasmOpts.confInclusive !== undefined ? { confInclusive: wasmOpts.confInclusive } : {}),
      },
      inference,
      signal,
    });
  });
}

export const px = (v: number) => Math.round(v);
export const score = (v: number) => v.toFixed(2);
