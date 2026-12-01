// Model A prediction effect and busy-image full-candidate completion for Playground.
import { effect, untrack, type Signal } from 'fw';
import type { Prediction } from '$lib/api/types';
import {
  DEFAULT_INFERENCE_CONFIG,
  inferenceConfigKey,
  inferenceMetaKey,
  type BrowserEngine,
  type BrowserPrecision,
  type InferenceConfig,
} from '$lib/inference/browser';
import { askAllWhenCut, dispatchPrediction } from './allCandidates';
import type { PerClassConfMap } from './perClassConf';
import { activeLocalWeightsFile, type RunOn } from './predict';
import { sourceImageKey, type Source } from './source';
import type { Det } from './viewState';

export interface SinglePredictInput {
  modelId: () => string | null;
  source: Signal<Source | null>;
  runOn: Signal<RunOn>;
  localWeights: Signal<Map<string, File>>;
  retryTick: Signal<number>;
  restored: (model: string, s: Source, runOn: string, infKey?: string) => boolean;
  consumeReuse?: (model: string, s: Source, runOn: RunOn) => boolean;
  pred: Signal<Prediction | null>;
  predSourceKey: Signal<string | null>;
  predicting: Signal<boolean>;
  error: Signal<unknown>;
  weightsMissing: Signal<boolean>;
  hidden: Signal<Set<number>>;
  hover: Signal<Det | null>;
  picked: Signal<Det | null>;
  conf: Signal<number>;
  perClassConf?: Signal<PerClassConfMap>;
  engine: BrowserEngine;
  inference?: () => InferenceConfig;
  precision?: () => BrowserPrecision;
  dropLocal: (id: string, f: File, e: unknown) => void;
  isLiveStream?: () => boolean;
  isBatchRunningAll?: () => boolean;
  getCachedBatchPred?: (model: string, s: Source, runOn: RunOn, inferenceKey?: string) => Prediction | null;
  wasBatchStopped?: (s: Source) => boolean;
  onBatchResult?: (s: Source, model: string, runOn: RunOn, pred: Prediction | null, error: unknown, inferenceKey?: string) => void;
  onBatchBusy?: (s: Source, busy: boolean) => void;
  onRegisterAbort?: (abort: () => void) => void;
}

export function useSinglePredict(o: SinglePredictInput): () => boolean {
  const activeFile = activeLocalWeightsFile(() => o.runOn.get(), o.modelId, o.localWeights);
  let lastRetry = 0;
  let lastPredPrecision: BrowserPrecision | null = null;
  let activeCtrl: AbortController | null = null;

  o.onRegisterAbort?.(() => {
    if (!activeCtrl) return;
    activeCtrl.abort();
    activeCtrl = null;
    o.predicting.set(false);
  });

  effect(() => {
    const id = o.modelId();
    const s = o.source.get();
    const on = o.runOn.get();
    const file = activeFile.get();
    const inf = o.inference ? o.inference() : DEFAULT_INFERENCE_CONFIG;
    const infKey = inferenceConfigKey(inf);
    const prec: BrowserPrecision = on !== 'server' && o.precision ? o.precision() : 'auto';
    const retry = o.retryTick.get();
    const explicitRetry = retry !== lastRetry;
    lastRetry = retry;
    if (o.isBatchRunningAll?.()) return;

    if (!id || !s || untrack(() => o.restored(id, s, on, infKey) || !!o.consumeReuse?.(id, s, on))) {
      return untrack(() => {
        const curPred = o.pred.peek();
        if (s && curPred) {
          o.predSourceKey.set(sourceImageKey(s));
          if (id) o.onBatchResult?.(s, id, on, curPred, null, infKey);
        }
        o.predicting.set(false);
        o.error.set(null);
        o.weightsMissing.set(false);
      });
    }

    const cached = !explicitRetry ? untrack(() => o.getCachedBatchPred?.(id, s, on, infKey) ?? null) : null;
    if (cached) {
      return untrack(() => {
        const same = o.pred.peek() === cached;
        o.pred.set(cached);
        o.predSourceKey.set(sourceImageKey(s));
        o.predicting.set(false);
        if (!same) { o.error.set(null); o.weightsMissing.set(false); }
      });
    }
    if (!explicitRetry && untrack(() => !!o.wasBatchStopped?.(s))) return untrack(() => o.predicting.set(false));

    const ctrl = (activeCtrl = new AbortController());
    const precChanged = on !== 'server' && lastPredPrecision !== null && lastPredPrecision !== prec;
    lastPredPrecision = on !== 'server' ? prec : null;
    dispatchPrediction({
      engine: o.engine,
      model: id,
      source: s,
      on,
      file,
      conf: untrack(() => o.conf.peek()),
      perClassConf: untrack(() => o.perClassConf?.peek()),
      precision: prec,
      inference: inf,
      infKey,
      precChanged,
      ctrl,
      pred: o.pred,
      predSourceKey: o.predSourceKey,
      predicting: o.predicting,
      error: o.error,
      weightsMissing: o.weightsMissing,
      hover: o.hover,
      picked: o.picked,
      onStart: (modelChanged) => {
        o.onBatchBusy?.(s, true);
        if (modelChanged) o.hidden.set(new Set());
      },
      onSettled: () => { if (activeCtrl === ctrl) activeCtrl = null; },
      onSuccess: (p) => o.onBatchResult?.(s, id, on, p, null, infKey),
      onFailure: (kind, e) => {
        o.hover.set(null);
        o.picked.set(null);
        o.onBatchBusy?.(s, false);
        if (kind === 'drop-local') o.dropLocal(id, file!, e);
        else if (kind === 'weights-missing') o.weightsMissing.set(true);
        else { o.error.set(e); o.onBatchResult?.(s, id, on, null, e, infKey); }
      },
    });
    return () => {
      ctrl.abort();
      if (activeCtrl === ctrl) activeCtrl = null;
      untrack(() => o.onBatchBusy?.(s, false));
    };
  });

  return askAllWhenCut({
    pred: o.pred,
    conf: () => o.conf.get(),
    perClassConf: o.perClassConf ? () => o.perClassConf!.get() : undefined,
    model: o.modelId,
    source: () => o.source.get(),
    runOn: () => o.runOn.get(),
    precision: o.precision ? () => untrack(() => o.precision!()) : undefined,
    file: () => activeFile.peek(),
    busy: () => o.predicting.get() || !!o.isLiveStream?.() || !!o.isBatchRunningAll?.(),
    engine: o.engine,
    inference: () => (o.inference ? untrack(() => o.inference!()) : DEFAULT_INFERENCE_CONFIG),
    weightsMissing: () => o.weightsMissing.set(true),
    onCompleted: (s, id, on, next) => o.onBatchResult?.(s, id, on, next, null, inferenceMetaKey(next.inference)),
  });
}
