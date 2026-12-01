// Reactive controller for Playground Model A/B Visual Compare state (strictly inert when `compare` is false).
import { computed, effect, signal, untrack, type Signal } from 'fw';
import type { Model, Prediction } from '$lib/api/types';
import { filterDetections } from '$lib/detect/nms';
import {
  DEFAULT_INFERENCE_CONFIG,
  inferenceConfigKey,
  inferenceMetaKey,
  type BrowserEngine,
  type BrowserPrecision,
  type InferenceConfig,
} from '$lib/inference/browser';
import type { ModelChoice } from '$lib/scoreSummary';
import { askAllWhenCut, dispatchPrediction } from './allCandidates';
import { comparePredictionJson, pickDefaultModelB, summarizeComparison, type CompareViewMode } from './compare';
import { mapPerClassConfToClasses, type PerClassConfMap } from './perClassConf';
import { activeLocalWeightsFile, type RunOn } from './predict';
import { sourceImageKey, type Source } from './source';
import { classCounts, detectionIndex, visibleClasses, visibleRows, type Det } from './viewState';
import { createZoomState, resetZoomState } from './zoomState';

export interface CompareControllerInput {
  ranked: () => Model[];
  choices: () => ModelChoice<Model>[];
  modelA: () => Model | null;
  modelAId: () => string | null;
  chooseModelA: (id: string) => void;
  runOnA: Signal<RunOn>;
  predA: Signal<Prediction | null>;
  predSourceKeyA: Signal<string | null>;
  hoverA: Signal<Det | null>;
  pickedA: Signal<Det | null>;
  resultA: () => { boxes: Det[]; ms: number } | null;
  rowsA: () => { b: Det; i: number }[];
  o2oA: () => boolean;
  source: Signal<Source | null>;
  conf: Signal<number>;
  iou: Signal<number>;
  maxDet: Signal<number>;
  perClassConf?: Signal<PerClassConfMap>;
  hidden: Signal<Set<number>>;
  classesA: () => string[];
  browserOff: () => string | null;
  localWeights: Signal<Map<string, File>>;
  dropLocalB: (id: string, f: File, e: unknown) => void;
  badFileB: Signal<{ name: string; why: string | null } | null>;
  engine: BrowserEngine;
  inferenceFor?: (on: RunOn) => InferenceConfig;
  precisionFor?: (on: RunOn) => BrowserPrecision;
  isLiveStream?: () => boolean;
  isUnsyncedVideoPreview?: () => boolean;
}

export function createCompareController(input: CompareControllerInput) {
  const compare = signal(false), compareView = signal<CompareViewMode>('side-by-side'), splitPct = signal(50), inspectSide = signal<'a' | 'b'>('a');
  const pickedModelB = signal<string | null>(null), runOnB = signal<RunOn>('server'), predB = signal<Prediction | null>(null), predBSourceKey = signal<string | null>(null);
  const predictingB = signal(false), errorB = signal<unknown>(null), weightsMissingB = signal(false), retryTickB = signal(0);
  const hoverB = signal<Det | null>(null), pickedB = signal<Det | null>(null), hiddenBNames = signal<Set<string>>(new Set());
  const zoom = createZoomState();

  let reuseSwapA: string | null = null, reuseSwapB: string | null = null, lastModelBId: string | null = null, lastPrecB: BrowserPrecision | null = null;
  const infOf = (on: RunOn) => (input.inferenceFor ? input.inferenceFor(on) : DEFAULT_INFERENCE_CONFIG);
  const swapKey = (id: string, s: Source, on: RunOn, infKey: string) => `${id}|${sourceImageKey(s)}|${on}|${infKey}`;

  const modelB = computed((): Model | null => {
    const list = input.ranked();
    if (!list.length) return null;
    const wanted = pickedModelB.get();
    return (wanted && list.find((m) => m.id === wanted)) || pickDefaultModelB(input.modelA(), list);
  });
  const modelBId = computed(() => modelB.get()?.id ?? null);
  const o2oB = computed(() => modelB.get()?.head === 'o2o');
  const metaB = computed(() => input.choices().find((c) => c.model.id === modelBId.get())?.meta ?? null);
  const activeFileB = activeLocalWeightsFile(() => runOnB.get(), () => modelBId.get(), input.localWeights);

  effect(() => { if (input.browserOff() && untrack(() => runOnB.get()) !== 'server') runOnB.set('server'); });
  effect(() => { void modelBId.get(); void runOnB.get(); input.badFileB.set(null); });
  effect(() => {
    const id = modelBId.get();
    if (id !== null && lastModelBId !== null && id !== lastModelBId) untrack(() => hiddenBNames.set(new Set()));
    if (id !== null) lastModelBId = id;
  });

  function toggleCompare(next?: boolean) {
    const on = next ?? !compare.peek();
    if (on === compare.peek()) return;
    if (on) {
      runOnB.set(input.runOnA.peek());
      if (!pickedModelB.peek()) { const def = pickDefaultModelB(input.modelA(), input.ranked()); if (def) pickedModelB.set(def.id); }
      compare.set(true);
    } else {
      compare.set(false);
      inspectSide.set('a');
      hoverB.set(null);
      pickedB.set(null);
      predictingB.set(false);
    }
  }

  function swapModels() {
    const aId = input.modelAId();
    const bId = modelBId.peek();
    const prevRunA = input.runOnA.peek();
    const prevRunB = runOnB.peek();
    if (!aId || !bId || (aId === bId && prevRunA === prevRunB)) return;
    const s = input.source.peek();
    const prevPredA = input.predA.peek();
    const prevPredB = predB.peek();
    const prevKeyA = input.predSourceKeyA.peek();
    const prevKeyB = predBSourceKey.peek();
    const infKeyA = inferenceConfigKey(untrack(() => infOf(prevRunB)));
    const infKeyB = inferenceConfigKey(untrack(() => infOf(prevRunA)));
    const canReuse = (p: Prediction | null, id: string, on: RunOn, key: string | null, infKey: string) =>
      !!s && !!p && p.model_id === id && (p.backend ?? 'server') === on && key === sourceImageKey(s) && inferenceMetaKey(p.inference) === infKey;
    if (canReuse(prevPredB, bId, prevRunB, prevKeyB, infKeyA)) reuseSwapA = swapKey(bId, s!, prevRunB, infKeyA);
    if (canReuse(prevPredA, aId, prevRunA, prevKeyA, infKeyB)) reuseSwapB = swapKey(aId, s!, prevRunA, infKeyB);
    pickedModelB.set(aId);
    input.runOnA.set(prevRunB);
    runOnB.set(prevRunA);
    input.predA.set(prevPredB);
    input.predSourceKeyA.set(prevKeyB);
    predB.set(prevPredA);
    predBSourceKey.set(prevKeyA);
    input.hoverA.set(null);
    input.pickedA.set(null);
    hoverB.set(null);
    pickedB.set(null);
    input.chooseModelA(bId);
  }

  const consumeReuseA = (id: string, s: Source, on: RunOn): boolean => {
    const match = reuseSwapA !== null && reuseSwapA === swapKey(id, s, on, inferenceConfigKey(untrack(() => infOf(on))));
    reuseSwapA = null;
    return match;
  };

  function clearResults() {
    reuseSwapA = reuseSwapB = null;
    predB.set(null);
    predBSourceKey.set(null);
    errorB.set(null);
    weightsMissingB.set(false);
    hoverB.set(null);
    pickedB.set(null);
    hiddenBNames.set(new Set());
    resetZoomState(zoom, false);
  }

  const effectiveInfB = computed(() => infOf(runOnB.get()));
  const classesB = computed(() => modelB.get()?.classes ?? []);
  const perClassConfB = computed<PerClassConfMap>(() => mapPerClassConfToClasses(input.perClassConf?.get(), input.classesA(), classesB.get()));

  effect(() => {
    const onCompare = compare.get(), id = modelBId.get(), s = input.source.get(), on = runOnB.get(), file = activeFileB.get();
    const inf = effectiveInfB.get(), infKey = inferenceConfigKey(inf);
    const prec: BrowserPrecision = on !== 'server' && input.precisionFor ? input.precisionFor(on) : 'auto';
    void retryTickB.get();
    if (!onCompare || !id || !s) {
      return untrack(() => {
        predictingB.set(false);
        if (!onCompare) { reuseSwapB = null; errorB.set(null); weightsMissingB.set(false); inspectSide.set('a'); hoverB.set(null); pickedB.set(null); }
      });
    }
    const reused = untrack(() => { const hit = reuseSwapB !== null && reuseSwapB === swapKey(id, s, on, infKey); reuseSwapB = null; return hit; });
    if (reused) return untrack(() => { predictingB.set(false); errorB.set(null); weightsMissingB.set(false); });

    const ctrl = new AbortController(), precChanged = on !== 'server' && lastPrecB !== null && lastPrecB !== prec;
    lastPrecB = on !== 'server' ? prec : null;
    dispatchPrediction({
      engine: input.engine, model: id, source: s, on, file, conf: untrack(() => input.conf.peek()), perClassConf: untrack(() => perClassConfB.get()),
      precision: prec, inference: inf, infKey, precChanged, ctrl, pred: predB, predSourceKey: predBSourceKey,
      predicting: predictingB, error: errorB, weightsMissing: weightsMissingB, hover: hoverB, picked: pickedB,
      onSuccess: () => input.badFileB.set(null),
      onFailure: (kind, e) => {
        if (kind === 'drop-local') input.dropLocalB(id, file!, e);
        else if (kind === 'weights-missing') weightsMissingB.set(true);
        else { input.badFileB.set(null); errorB.set(e); }
      },
    });
    return () => ctrl.abort();
  });

  askAllWhenCut({
    pred: predB, conf: () => input.conf.get(), perClassConf: () => perClassConfB.get(),
    model: () => (compare.get() ? modelBId.get() : null), source: () => (compare.get() ? input.source.get() : null),
    runOn: () => runOnB.get(), precision: input.precisionFor ? () => untrack(() => input.precisionFor!(runOnB.peek())) : undefined,
    file: () => activeFileB.peek(), busy: () => predictingB.get() || !!input.isLiveStream?.(), engine: input.engine,
    inference: () => untrack(() => infOf(runOnB.peek())), weightsMissing: () => weightsMissingB.set(true),
  });

  const resultB = computed(() => {
    const p = predB.get();
    if (!p) return null;
    const t0 = performance.now();
    return { boxes: filterDetections(p.boxes, { conf: input.conf.get(), iou: o2oB.get() ? 1 : input.iou.get(), maxDet: input.maxDet.get(), perClassConf: perClassConfB.get() }), ms: performance.now() - t0 };
  });
  const keptB = computed(() => resultB.get()?.boxes ?? []);
  const allHiddenNames = computed(() => {
    const out = new Set<string>(hiddenBNames.get()), h = input.hidden.get();
    if (h.size) { const clsA = input.classesA(); for (const i of h) out.add(clsA[i] ?? `class ${i}`); }
    return out;
  });
  const hiddenB = computed(() => {
    const names = allHiddenNames.get(), out = new Set<number>();
    if (names.size) classesB.get().forEach((name, idx) => { if (names.has(name)) out.add(idx); });
    return out;
  });
  const toggleHiddenBName = (name: string) => {
    const next = new Set(hiddenBNames.peek());
    if (next.has(name)) next.delete(name); else next.add(name);
    hiddenBNames.set(next);
  };

  const onlyB = computed(() => visibleClasses(classesB.get(), hiddenB.get()));
  const rowsB = computed(() => visibleRows(keptB.get(), hiddenB.get()));
  const countsB = computed(() => classCounts(keptB.get()));
  const maxCountB = computed(() => Math.max(1, ...countsB.get().map((c) => c[1])));
  const selectedIdxB = computed(() => detectionIndex(pickedB.get(), keptB.get(), hiddenB.get()));
  const activeIdxB = computed(() => detectionIndex(hoverB.get(), keptB.get(), hiddenB.get()) ?? selectedIdxB.get());

  const curSourceKey = computed(() => { const s = input.source.get(); return s ? sourceImageKey(s) : null; });
  const freshOf = (predSig: Signal<Prediction | null>, keySig: Signal<string | null>) =>
    computed(() => (input.isUnsyncedVideoPreview?.() || curSourceKey.get() === null || keySig.get() !== curSourceKey.get() ? null : predSig.get()));
  const freshPredA = freshOf(input.predA, input.predSourceKeyA), freshPredB = freshOf(predB, predBSourceKey);

  const summary = computed(() => {
    const pA = freshPredA.get(), pB = freshPredB.get();
    return summarizeComparison({ boxesA: pA ? input.rowsA().map((r) => r.b) : [], boxesB: pB ? rowsB.get().map((r) => r.b) : [], predA: pA, predB: pB });
  });

  const compareJson = computed(() => {
    const pA = freshPredA.get(), pB = freshPredB.get(), names = allHiddenNames.get();
    return comparePredictionJson({
      view: compareView.get(), predA: pA, predB: pB, hasResultA: !!pA && !!input.resultA(), hasResultB: !!pB && !!resultB.get(),
      boxesA: pA ? input.rowsA().map((r) => r.b) : [], boxesB: pB ? rowsB.get().map((r) => r.b) : [],
      modelAName: input.modelA()?.name ?? input.modelAId() ?? 'Model A', modelBName: modelB.get()?.name ?? modelBId.get() ?? 'Model B',
      runOnA: input.runOnA.get(), runOnB: runOnB.get(), o2oA: input.o2oA(), o2oB: o2oB.get(),
      filter: { conf: input.conf.get(), iou: input.iou.get(), maxDet: input.maxDet.get(), hiddenClasses: names.size ? [...names].sort() : undefined, perClassConf: input.perClassConf?.get(), perClassConfB: perClassConfB.get() },
      summary: summary.get(),
    });
  });

  return {
    compare, compareView, splitPct, inspectSide, pickedModelB, modelB, modelBId, o2oB, metaB, runOnB,
    predB, predBSourceKey, predictingB, errorB, weightsMissingB, retryTickB, hoverB, pickedB,
    hiddenBNames, allHiddenNames, zoom, resultB, keptB, classesB, perClassConfB, hiddenB, onlyB, rowsB,
    countsB, maxCountB, selectedIdxB, activeIdxB, summary, compareJson,
    toggleCompare, toggleHiddenBName, swapModels, consumeReuseA, clearResults,
  };
}
