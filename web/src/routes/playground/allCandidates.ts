// Candidate-floor tracking, unified loose/full candidate fetches, shared prediction dispatch, and auto-completion.
import { computed, effect, signal, untrack, type Signal } from 'fw';
import { hub } from '$lib/api/index';
import type { Prediction } from '$lib/api/types';
import { effectiveMinConf, thresholdForClass } from '$lib/detect/nms';
import {
  DEFAULT_INFERENCE_CONFIG,
  inferenceConfigKey,
  inferenceMetaKey,
  type BrowserEngine,
  type BrowserPrecision,
  type InferenceConfig,
} from '$lib/inference/browser';
import { errorDetail, toast } from '$lib/ui/toast';
import { perClassConfKey, type PerClassConfMap } from './perClassConf';
import {
  ALL,
  ask,
  candidateFloor,
  classifyPredictErrorSync,
  FETCH,
  looksLikeFolo,
  noServerWeights,
  serverFetchConf,
  type PredictErrorKind,
  type RunOn,
} from './predict';
import { sourceImageKey, type Source } from './source';
import type { Det } from './viewState';

const KEY = 'all-candidates';
const complete = new WeakSet<Prediction>();
const completionFailed = new WeakSet<Prediction>();
const fetchedFloors = new WeakMap<Prediction, { base: number; inclusive: boolean; perClass: PerClassConfMap }>();

export interface RefreshPlan {
  useAll: boolean;
  lowMap: PerClassConfMap | undefined;
  fetchConf: number;
  key: string;
}

/** Extracts only per-class overrides strictly below `FETCH.conf` (`0.01`). */
export function loosePerClassFloor(perClassConf?: Readonly<Record<number, number>> | null): PerClassConfMap | undefined {
  if (!perClassConf) return undefined;
  const out: PerClassConfMap = {};
  let count = 0;
  for (const [k, v] of Object.entries(perClassConf)) {
    const id = Number(k);
    if (Number.isInteger(id) && id >= 0 && Number.isFinite(v) && v >= 0 && v < FETCH.conf) { out[id] = v; count++; }
  }
  return count > 0 ? out : undefined;
}

export function recordFetchedFloors(p: Prediction, base: number, perClass?: Readonly<Record<number, number>> | null, inclusive = false): void {
  const map: PerClassConfMap = {};
  if (perClass) {
    for (const [k, v] of Object.entries(perClass)) {
      const id = Number(k);
      if (Number.isInteger(id) && id >= 0 && Number.isFinite(v)) map[id] = v;
    }
  }
  fetchedFloors.set(p, { base, inclusive, perClass: map });
}

export function needsPerClassFloorRefresh(p: Prediction | null, conf: number, perClassConf?: Readonly<Record<number, number>> | null): boolean {
  if (!p) return false;
  const { base = FETCH.conf, inclusive = false, perClass: prevMap = {} } = fetchedFloors.get(p) ?? {};
  const missing = (wanted: number, fetched: number) =>
    Number.isFinite(wanted) &&
    (wanted < fetched - 1e-6 || (!inclusive && wanted < FETCH.conf && fetched > 0 && Math.abs(wanted - fetched) <= 1e-6));
  if (missing(conf, base)) return true;
  for (const [k, prevFloor] of Object.entries(prevMap)) {
    if (missing(thresholdForClass(Number(k), conf, perClassConf), prevFloor)) return true;
  }
  if (perClassConf) {
    for (const [k, wanted] of Object.entries(perClassConf)) {
      if (missing(wanted, prevMap[Number(k)] ?? base)) return true;
    }
  }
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

export function needsCandidateRefresh(
  p: Prediction | null,
  conf: number,
  perClassConf?: Readonly<Record<number, number>> | null,
  on?: RunOn,
): RefreshPlan | null {
  if (!p) return null;
  const capNeeded = needsCompletionAt(p, conf, perClassConf);
  const floorNeeded = needsPerClassFloorRefresh(p, conf, perClassConf);
  if (!capNeeded && !floorNeeded) return null;
  const useAll = capNeeded || complete.has(p);
  const isBrowser = on ? on !== 'server' : !!p.backend;
  const lowMap = isBrowser ? loosePerClassFloor(perClassConf) : undefined;
  const fetchConf = isBrowser ? Math.min(FETCH.conf, conf) : serverFetchConf(effectiveMinConf(conf, perClassConf));
  return { useAll, lowMap, fetchConf, key: `${useAll ? 'all' : 'fetch'}|${fetchConf}|${perClassConfKey(lowMap)}` };
}

export async function askWithFloors(r: {
  engine: BrowserEngine;
  model: string;
  source: Source;
  on: RunOn;
  file: File | null;
  conf: number;
  perClassConf?: Readonly<Record<number, number>> | null;
  precision?: BrowserPrecision;
  inference?: InferenceConfig;
  signal: AbortSignal;
  plan?: RefreshPlan;
}): Promise<Prediction> {
  const browser = r.on !== 'server';
  const lowMap = r.plan ? (browser ? r.plan.lowMap : undefined) : browser ? loosePerClassFloor(r.perClassConf) : undefined;
  const base = r.plan?.useAll ? ALL : FETCH;
  const reqConf = r.plan ? r.plan.fetchConf : browser ? Math.min(FETCH.conf, r.conf) : serverFetchConf(effectiveMinConf(r.conf, r.perClassConf));
  const reqOpts = reqConf === base.conf ? base : { ...base, conf: reqConf };
  const p = await ask({
    api: hub.api,
    engine: r.engine,
    model: r.model,
    source: r.source,
    on: r.on,
    file: r.file,
    options: reqOpts,
    ...(lowMap ? { perClassConf: lowMap, confInclusive: true } : {}),
    ...(browser && reqConf < FETCH.conf ? { confInclusive: true } : {}),
    precision: r.precision,
    inference: r.inference,
    signal: r.signal,
  });
  if (!r.signal.aborted) recordFetchedFloors(p, reqOpts.conf, lowMap, browser && (!!lowMap || reqConf < FETCH.conf));
  return p;
}

export async function refreshCandidates(r: {
  pred: Prediction;
  plan: RefreshPlan;
  engine: BrowserEngine;
  model: string;
  source: Source;
  on: RunOn;
  file: File | null;
  precision?: BrowserPrecision;
  inference?: InferenceConfig;
  signal: AbortSignal;
}): Promise<Prediction> {
  const all = await askWithFloors({ engine: r.engine, model: r.model, source: r.source, on: r.on, file: r.file, conf: r.plan.fetchConf, precision: r.precision, inference: r.inference, signal: r.signal, plan: r.plan });
  if (r.signal.aborted) return r.pred;
  const next = { ...all, timing: r.pred.timing, cold: r.pred.cold, ...(r.pred.inference ? { inference: r.pred.inference } : {}) };
  r.engine.copyPredictionInfo(all, next);
  if (r.plan.useAll) markPredictionComplete(next);
  const info = fetchedFloors.get(all);
  if (info) fetchedFloors.set(next, info);
  return next;
}

/** Shared single/compare prediction dispatch: clears stale boxes, runs `askWithFloors`, and settles success or classified errors atomically. */
export function dispatchPrediction(r: {
  engine: BrowserEngine;
  model: string;
  source: Source;
  on: RunOn;
  file: File | null;
  conf: number;
  perClassConf?: Readonly<Record<number, number>> | null;
  precision: BrowserPrecision;
  inference: InferenceConfig;
  infKey: string;
  precChanged: boolean;
  ctrl: AbortController;
  pred: Signal<Prediction | null>;
  predSourceKey: Signal<string | null>;
  predicting: Signal<boolean>;
  error: Signal<unknown>;
  weightsMissing: Signal<boolean>;
  hover: Signal<Det | null>;
  picked: Signal<Det | null>;
  onStart?: (staleModelChanged: boolean) => void;
  onSuccess?: (p: Prediction) => void;
  onSettled?: () => void;
  onFailure: (kind: PredictErrorKind, e: unknown) => void;
}): void {
  const frameKey = sourceImageKey(r.source);
  untrack(() => {
    r.predicting.set(true);
    r.error.set(null);
    r.weightsMissing.set(false);
    const p = r.pred.get();
    const stale = !!p && (p.model_id !== r.model || (p.backend ?? 'server') !== r.on || inferenceMetaKey(p.inference) !== r.infKey || r.precChanged);
    r.onStart?.(stale && p!.model_id !== r.model);
    if (stale) {
      r.pred.set(null);
      r.predSourceKey.set(null);
      r.hover.set(null);
      r.picked.set(null);
    }
  });
  const finishErr = (kind: PredictErrorKind, e: unknown) => {
    if (r.ctrl.signal.aborted) return;
    r.onSettled?.();
    r.pred.set(null);
    r.predSourceKey.set(null);
    r.onFailure(kind, e);
    r.predicting.set(false);
  };
  askWithFloors({ engine: r.engine, model: r.model, source: r.source, on: r.on, file: r.file, conf: r.conf, perClassConf: r.perClassConf, precision: r.precision, inference: r.inference, signal: r.ctrl.signal }).then(
    (p) => {
      if (r.ctrl.signal.aborted) return;
      r.onSettled?.();
      r.pred.set(p);
      r.predSourceKey.set(frameKey);
      r.hover.set(null);
      r.picked.set(null);
      r.predicting.set(false);
      r.onSuccess?.(p);
    },
    (e: unknown) => {
      if (r.ctrl.signal.aborted) return;
      const sync = classifyPredictErrorSync(e, r.on, r.file, r.precision);
      if (sync !== 'check-folo') return finishErr(sync, e);
      void looksLikeFolo(r.file!).then(
        (ok) => finishErr(ok ? 'error' : 'drop-local', e),
        () => finishErr('drop-local', e),
      );
    },
  );
}

/** Upgrades a cut/under-floored active prediction once in a single pass; returns whether the active answer is cut. */
export function askAllWhenCut(o: {
  pred: Signal<Prediction | null>;
  conf: () => number;
  perClassConf?: () => PerClassConfMap;
  model: () => string | null;
  source: () => Source | null;
  runOn: () => RunOn;
  precision?: () => BrowserPrecision;
  file: (model: string) => File | null;
  busy: () => boolean;
  engine: BrowserEngine;
  inference?: () => InferenceConfig;
  weightsMissing: () => void;
  onCompleted?: (source: Source, model: string, runOn: RunOn, next: Prediction) => void;
}): () => boolean {
  const floor = computed(() => {
    const p = o.pred.get();
    return p ? candidateFloor(p, p.inference || complete.has(p) ? ALL.max_det : FETCH.max_det) : null;
  });
  const short = computed(
    () => {
      const p = o.pred.get();
      if (!p) return null;
      const plan = needsCandidateRefresh(p, o.conf(), o.perClassConf?.(), o.runOn());
      return plan ? { pred: p, plan } : null;
    },
    { equals: (a, b) => a === b || (a !== null && b !== null && a.pred === b.pred && a.plan.key === b.plan.key) },
  );
  const retry = signal(0);
  let failed: Prediction | null = null;
  const takeBack = () => { if (failed) toast.clear(KEY); failed = null; };
  effect(() => { if (o.pred.get() !== failed) takeBack(); });
  effect(() => takeBack);

  let lastRetry = 0;
  effect(() => {
    const job = short.get();
    const p = job?.pred ?? null;
    const plan = job?.plan ?? null;
    const id = o.model();
    const s = o.source();
    const on = o.runOn();
    const retryTick = retry.get();
    const explicitRetry = retryTick !== lastRetry;
    lastRetry = retryTick;
    if (!p || !plan || !id || !s || p.model_id !== id || o.busy() || (!explicitRetry && completionFailed.has(p))) return;
    completionFailed.delete(p);
    const file = o.file(id);
    const inference = o.inference ? untrack(() => o.inference!()) : DEFAULT_INFERENCE_CONFIG;
    if (inferenceMetaKey(p.inference) !== inferenceConfigKey(inference)) return;
    const ctrl = new AbortController();
    refreshCandidates({
      pred: p,
      plan,
      engine: o.engine,
      model: id,
      source: s,
      on,
      file,
      precision: on !== 'server' && o.precision ? untrack(() => o.precision!()) : undefined,
      inference,
      signal: ctrl.signal,
    }).then(
      (next) => {
        if (ctrl.signal.aborted || o.pred.peek() !== p) return;
        takeBack();
        o.pred.set(next);
        o.onCompleted?.(s, id, on, next);
      },
      (e: unknown) => {
        if (ctrl.signal.aborted || o.pred.peek() !== p) return;
        if (on !== 'server' && !file && noServerWeights(e)) return o.weightsMissing();
        completionFailed.add(p);
        const below = floor.peek()?.toFixed(2);
        failed = p;
        toast.show({
          tone: 'error',
          title: 'Could not load every candidate',
          detail: below ? `Some boxes scored below ${below} may be missing. ${errorDetail(e)}` : errorDetail(e),
          action: { label: 'Retry', run: () => retry.set(retry.peek() + 1) },
          key: KEY,
        });
      },
    );
    return () => ctrl.abort();
  });
  return () => floor.get() !== null;
}
