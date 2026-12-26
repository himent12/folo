// Pure comparison helpers and reactive Model A/B Visual Compare controller for Playground (inert when `compare` is false).
import { computed, effect, signal, untrack, type Signal } from 'fw';
import type { Model, Prediction } from '$lib/api/types';
import { filterDetections } from '$lib/detect/nms';
import { ms } from '$lib/format';
import { DEFAULT_INFERENCE_CONFIG, DEFAULT_INFERENCE_PRESET, inferenceConfigKey, inferenceMetaKey,  type BrowserEngine, type BrowserPrecision, type InferenceConfig } from '$lib/inference/browser';
import type { ModelChoice } from '$lib/scoreSummary';
import { mapPerClassConfToClasses, type PerClassConfMap } from './perClassConf';
import { classCounts, detectionIndex, exportFilterJson, predictionJson, visibleClasses, visibleRows } from './playgroundState';
import { activeLocalWeightsFile, askAllWhenCut, dispatchPrediction, filterIouFor, predPresetKey, presetPlan, sourceImageKey, type Det, type RunOn, type Source } from './predict';
import { createZoomState, resetZoomState } from './ZoomStage';

export type CompareViewMode = 'side-by-side' | 'split';
export type CompareClassPresence = 'both' | 'only-a' | 'only-b';
interface CompareClassRow { name: string; colorClass: number; countA: number | null; countB: number | null; delta: number | null; presence: CompareClassPresence | null }
export interface CompareSummary {
  countA: number | null; countB: number | null; countDelta: number | null;
  latencyA: number | null; latencyB: number | null; latencyDeltaMs: number | null; speedupRatio: number | null;
  classes: CompareClassRow[]; classDiff: { both: string[]; onlyA: string[]; onlyB: string[] } | null;
}

export function pickDefaultModelB(modelA: Model | null, ranked: readonly Model[]): Model | null {
  if (!ranked.length) return null;
  if (!modelA) return ranked[1] ?? ranked[0] ?? null;
  const key = modelA.classes.join('|');
  return ranked.find((m) => m.id !== modelA.id && m.classes.join('|') === key) ?? ranked.find((m) => m.id !== modelA.id) ?? modelA;
}

export function summarizeComparison({ boxesA, boxesB, predA, predB }: { boxesA: readonly Det[]; boxesB: readonly Det[]; predA: Prediction | null; predB: Prediction | null }): CompareSummary {
  const hasA = predA !== null, hasB = predB !== null;
  const byName = new Map<string, { name: string; colorClass: number; a: number; b: number }>();
  const tally = (boxes: readonly Det[], side: 'a' | 'b') => {
    for (const b of boxes) {
      const key = b.name || `class ${b.class}`, existing = byName.get(key);
      if (existing) existing[side]++;
      else byName.set(key, { name: key, colorClass: b.class, a: side === 'a' ? 1 : 0, b: side === 'b' ? 1 : 0 });
    }
  };
  if (hasA) tally(boxesA, 'a');
  if (hasB) tally(boxesB, 'b');

  const classes: CompareClassRow[] = [...byName.values()]
    .map((r) => ({
      name: r.name, colorClass: r.colorClass, countA: hasA ? r.a : null, countB: hasB ? r.b : null,
      delta: hasA && hasB ? r.b - r.a : null,
      presence: hasA && hasB ? (r.a > 0 && r.b > 0 ? ('both' as const) : r.a > 0 ? ('only-a' as const) : ('only-b' as const)) : null,
    }))
    .sort((a, b) => (b.delta === null ? -1 : Math.abs(b.delta)) - (a.delta === null ? -1 : Math.abs(a.delta)) || (b.countA ?? 0) + (b.countB ?? 0) - ((a.countA ?? 0) + (a.countB ?? 0)) || a.name.localeCompare(b.name));
  const byPres = (p: CompareClassPresence) => classes.filter((c) => c.presence === p).map((c) => c.name);
  const countA = hasA ? boxesA.length : null, countB = hasB ? boxesB.length : null;
  const latencyA = hasA ? predA.timing.total_ms : null, latencyB = hasB ? predB.timing.total_ms : null;
  return {
    countA, countB, countDelta: countA !== null && countB !== null ? countB - countA : null,
    latencyA, latencyB, latencyDeltaMs: latencyA !== null && latencyB !== null ? latencyB - latencyA : null,
    speedupRatio: latencyA !== null && latencyB !== null && latencyA > 0 && latencyB > 0 ? latencyA / latencyB : null,
    classes, classDiff: hasA && hasB ? { both: byPres('both'), onlyA: byPres('only-a'), onlyB: byPres('only-b') } : null,
  };
}

export const formatSignedDelta = (delta: number | null): string => (delta === null ? '—' : delta > 0 ? `+${delta}` : String(delta));

export function formatLatencyComparison({ latencyDeltaMs, speedupRatio }: Pick<CompareSummary, 'latencyA' | 'latencyB' | 'latencyDeltaMs' | 'speedupRatio'>): string {
  if (latencyDeltaMs === null) return '—';
  if (Math.abs(latencyDeltaMs) < 0.05) return 'Same latency';
  const diff = `${latencyDeltaMs > 0 ? '+' : '-'}${ms(Math.abs(latencyDeltaMs))}`;
  if (speedupRatio !== null && speedupRatio >= 1.15) return `${diff} · B ${speedupRatio.toFixed(1)}× faster`;
  if (speedupRatio !== null && speedupRatio <= 1 / 1.15) return `${diff} · A ${(1 / speedupRatio).toFixed(1)}× faster`;
  return diff;
}

export const formatCompareTimingMeta = (predA: Prediction | null, predB: Prediction | null): string | null =>
  [...(predA ? [`A ${ms(predA.timing.total_ms)}`] : []), ...(predB ? [`B ${ms(predB.timing.total_ms)}`] : [])].join(' · ') || null;

export function comparePredictionJson(opts: {
  view: CompareViewMode; predA: Prediction | null; predB: Prediction | null; hasResultA: boolean; hasResultB: boolean;
  boxesA: readonly Det[]; boxesB: readonly Det[]; modelAName: string; modelBName: string; runOnA: string; runOnB: string;
  o2oA: boolean; o2oB: boolean;
  filter: { conf: number; iou: number; maxDet: number; hiddenClasses?: readonly string[]; perClassConf?: Readonly<Record<number, number>> | null; perClassConfB?: Readonly<Record<number, number>> | null };
  summary: CompareSummary;
}) {
  const baseFilter = { conf: opts.filter.conf, iou: opts.filter.iou, maxDet: opts.filter.maxDet, hiddenClasses: opts.filter.hiddenClasses };
  const a = predictionJson(opts.predA, opts.hasResultA, opts.boxesA, { ...baseFilter, o2o: opts.o2oA, perClassConf: opts.filter.perClassConf });
  const b = predictionJson(opts.predB, opts.hasResultB, opts.boxesB, { ...baseFilter, o2o: opts.o2oB, perClassConf: opts.filter.perClassConfB ?? opts.filter.perClassConf });
  if (!a && !b) return null;
  const s = opts.summary;
  return {
    mode: 'compare' as const, view: opts.view, image: opts.predA?.image ?? opts.predB?.image ?? null,
    filter: exportFilterJson({ ...baseFilter, iou: a && 'iou' in a.filter ? a.filter.iou : b && 'iou' in b.filter ? b.filter.iou : baseFilter.iou, o2o: opts.o2oA && opts.o2oB, perClassConf: opts.filter.perClassConf }),
    comparison: {
      count_a: s.countA, count_b: s.countB, count_delta: s.countDelta,
      latency_a_ms: s.latencyA, latency_b_ms: s.latencyB, latency_delta_ms: s.latencyDeltaMs, speedup_ratio: s.speedupRatio,
      class_diff: s.classDiff ? { both: [...s.classDiff.both], only_a: [...s.classDiff.onlyA], only_b: [...s.classDiff.onlyB] } : null,
      classes: s.classes.map((c) => ({ name: c.name, count_a: c.countA, count_b: c.countB, delta: c.delta, presence: c.presence })),
    },
    a: a ? { ...a, model_name: opts.modelAName, run_on: opts.runOnA } : null,
    b: b ? { ...b, model_name: opts.modelBName, run_on: opts.runOnB } : null,
  };
}

// --- Reactive Compare controller ---

export interface CompareControllerInput {
  ranked: () => Model[]; choices: () => ModelChoice<Model>[]; modelA: () => Model | null; modelAId: () => string | null;
  chooseModelA: (id: string) => void; runOnA: Signal<RunOn>; predA: Signal<Prediction | null>; predSourceKeyA: Signal<string | null>;
  hoverA: Signal<Det | null>; pickedA: Signal<Det | null>; resultA: () => { boxes: Det[]; ms: number } | null; rowsA: () => { b: Det; i: number }[];
  o2oA: () => boolean; source: Signal<Source | null>; conf: Signal<number>; iou: Signal<number>; maxDet: Signal<number>;
  perClassConf?: Signal<PerClassConfMap>; hidden: Signal<Set<number>>; classesA: () => string[]; browserOff: () => string | null;
  localWeights: Signal<Map<string, File>>; dropLocalB: (id: string, f: File, e: unknown) => void;
  badFileB: Signal<{ name: string; why: string | null } | null>; engine: BrowserEngine;
  inferenceFor?: (on: RunOn) => InferenceConfig; precisionFor?: (on: RunOn) => BrowserPrecision;
  iouOverride?: () => number | null; serverPresets?: () => boolean;
  isLiveStream?: () => boolean; isUnsyncedVideoPreview?: () => boolean;
}

export function createCompareController(input: CompareControllerInput) {
  const compare = signal(false), compareView = signal<CompareViewMode>('side-by-side'), splitPct = signal(50), inspectSide = signal<'a' | 'b'>('a');
  const pickedModelB = signal<string | null>(null), runOnB = signal<RunOn>('server'), predB = signal<Prediction | null>(null), predBSourceKey = signal<string | null>(null);
  const predictingB = signal(false), errorB = signal<unknown>(null), weightsMissingB = signal(false), retryTickB = signal(0);
  const hoverB = signal<Det | null>(null), pickedB = signal<Det | null>(null), hiddenBNames = signal<Set<string>>(new Set());
  const zoom = createZoomState();
  let activeCtrlB: AbortController | null = null;
  const cancelPredictB = () => { activeCtrlB?.abort(); activeCtrlB = null; predictingB.set(false); };

  let reuseSwapA: string | null = null, reuseSwapB: string | null = null, lastModelBId: string | null = null, lastPrecB: BrowserPrecision | null = null;
  const infOf = (on: RunOn) => (input.inferenceFor ? input.inferenceFor(on) : DEFAULT_INFERENCE_CONFIG);
  const iouOverrideFor = (isO2o: boolean) => () => (isO2o ? null : (input.iouOverride?.() ?? null));
  const presetKeyOf = (on: RunOn, inf: InferenceConfig, isO2o: boolean): string => {
    const serverPresets = input.serverPresets ? input.serverPresets() : true;
    return presetPlan(on, inf, serverPresets, input.engine, iouOverrideFor(isO2o)).pKey;
  };
  const swapKey = (id: string, s: Source, on: RunOn, infKey: string, pKey: string = DEFAULT_INFERENCE_PRESET) => `${id}|${sourceImageKey(s)}|${on}|${infKey}|${pKey}`;

  const modelB = computed((): Model | null => {
    const list = input.ranked();
    if (!list.length) return null;
    const wanted = pickedModelB.get();
    return (wanted && list.find((m) => m.id === wanted)) || pickDefaultModelB(input.modelA(), list);
  });
  const modelBId = computed(() => modelB.get()?.id ?? null);
  const o2oB = computed(() => modelB.get()?.head === 'o2o');
  const iouOverrideB = computed<number | null>(() => (o2oB.get() ? null : (input.iouOverride?.() ?? null)));
  const metaB = computed(() => input.choices().find((c) => c.model.id === modelBId.get())?.meta ?? null);
  const activeFileB = activeLocalWeightsFile(() => runOnB.get(), () => modelBId.get(), input.localWeights);

  effect(() => { if (input.browserOff() && untrack(() => runOnB.get()) !== 'server') runOnB.set('server'); });
  effect(() => { void modelBId.get(); void runOnB.get(); input.badFileB.set(null); });
  effect(() => { const id = modelBId.get(); if (id !== null && lastModelBId !== null && id !== lastModelBId) untrack(() => hiddenBNames.set(new Set())); if (id !== null) lastModelBId = id; });

  function toggleCompare(next?: boolean) {
    const on = next ?? !compare.peek();
    if (on === compare.peek()) return;
    if (on) {
      runOnB.set(input.runOnA.peek());
      if (!pickedModelB.peek()) { const def = pickDefaultModelB(input.modelA(), input.ranked()); if (def) pickedModelB.set(def.id); }
      compare.set(true);
    } else { compare.set(false); inspectSide.set('a'); hoverB.set(null); pickedB.set(null); predictingB.set(false); }
  }

  function swapModels() {
    const aId = input.modelAId(), bId = modelBId.peek(), prevRunA = input.runOnA.peek(), prevRunB = runOnB.peek();
    if (!aId || !bId || (aId === bId && prevRunA === prevRunB)) return;
    const s = input.source.peek(), prevPredA = input.predA.peek(), prevPredB = predB.peek();
    const prevKeyA = input.predSourceKeyA.peek(), prevKeyB = predBSourceKey.peek();
    const infA = untrack(() => infOf(prevRunB)), infB = untrack(() => infOf(prevRunA));
    const infKeyA = inferenceConfigKey(infA), infKeyB = inferenceConfigKey(infB);
    const prevO2oA = untrack(() => input.o2oA()), prevO2oB = o2oB.peek();
    const pKeyA = untrack(() => presetKeyOf(prevRunB, infA, prevO2oB)), pKeyB = untrack(() => presetKeyOf(prevRunA, infB, prevO2oA));
    const canReuse = (p: Prediction | null, id: string, on: RunOn, key: string | null, infKey: string, pKey: string) =>
      !!s && !!p && p.model_id === id && (p.backend ?? 'server') === on && key === sourceImageKey(s) && inferenceMetaKey(p.inference) === infKey && predPresetKey(p) === pKey;
    if (canReuse(prevPredB, bId, prevRunB, prevKeyB, infKeyA, pKeyA)) reuseSwapA = swapKey(bId, s!, prevRunB, infKeyA, pKeyA);
    if (canReuse(prevPredA, aId, prevRunA, prevKeyA, infKeyB, pKeyB)) reuseSwapB = swapKey(aId, s!, prevRunA, infKeyB, pKeyB);
    pickedModelB.set(aId); input.runOnA.set(prevRunB); runOnB.set(prevRunA);
    input.predA.set(prevPredB); input.predSourceKeyA.set(prevKeyB); predB.set(prevPredA); predBSourceKey.set(prevKeyA);
    input.hoverA.set(null); input.pickedA.set(null); hoverB.set(null); pickedB.set(null);
    input.chooseModelA(bId);
  }

  const consumeReuseA = (id: string, s: Source, on: RunOn): boolean => {
    const inf = untrack(() => infOf(on));
    const match = reuseSwapA !== null && reuseSwapA === swapKey(id, s, on, inferenceConfigKey(inf), untrack(() => presetKeyOf(on, inf, input.o2oA())));
    reuseSwapA = null;
    return match;
  };

  function clearResults(resetHidden: boolean) {
    reuseSwapA = reuseSwapB = null;
    predB.set(null); predBSourceKey.set(null); errorB.set(null); weightsMissingB.set(false);
    hoverB.set(null); pickedB.set(null); resetZoomState(zoom, false);
    if (resetHidden) hiddenBNames.set(new Set());
  }

  const effectiveInfB = computed(() => infOf(runOnB.get()));
  const classesB = computed(() => modelB.get()?.classes ?? []);
  const perClassConfB = computed<PerClassConfMap>(() => mapPerClassConfToClasses(input.perClassConf?.get(), input.classesA(), classesB.get()));

  effect(() => {
    const onCompare = compare.get(), id = modelBId.get(), s = input.source.get(), on = runOnB.get(), file = activeFileB.get();
    const inf = effectiveInfB.get(), infKey = inferenceConfigKey(inf);
    const serverPresets = input.serverPresets ? input.serverPresets() : true;
    const isO2oB = o2oB.get();
    const { iouOv, pKey } = presetPlan(on, inf, serverPresets, input.engine, () => iouOverrideB.get());
    const prec: BrowserPrecision = on !== 'server' && input.precisionFor ? input.precisionFor(on) : 'auto';
    void retryTickB.get();
    if (!onCompare || !id || !s) {
      return untrack(() => {
        predictingB.set(false);
        if (!onCompare) { reuseSwapB = null; errorB.set(null); weightsMissingB.set(false); inspectSide.set('a'); hoverB.set(null); pickedB.set(null); }
      });
    }
    const reused = untrack(() => { const hit = reuseSwapB !== null && reuseSwapB === swapKey(id, s, on, infKey, pKey); reuseSwapB = null; return hit; });
    // As for A, clear the replaced target's error without dispatching on the old frame.
    if (reused || untrack(() => input.isUnsyncedVideoPreview?.())) {
      predictingB.set(false); errorB.set(null); weightsMissingB.set(false);
      return;
    }

    const ctrl = (activeCtrlB = new AbortController()), precChanged = on !== 'server' && lastPrecB !== null && lastPrecB !== prec;
    lastPrecB = on !== 'server' ? prec : null;
    dispatchPrediction({
      engine: input.engine, model: id, source: s, on, file, conf: untrack(() => input.conf.peek()), perClassConf: untrack(() => perClassConfB.get()),
      precision: prec, inference: inf, infKey, presetKey: pKey, iouOverride: iouOv, o2o: isO2oB, serverPresets, precChanged, ctrl, pred: predB, predSourceKey: predBSourceKey,
      predicting: predictingB, error: errorB, weightsMissing: weightsMissingB, hover: hoverB, picked: pickedB,
      onSettled: () => { if (activeCtrlB === ctrl) activeCtrlB = null; },
      onSuccess: () => input.badFileB.set(null),
      onFailure: (kind, e) => { if (kind === 'drop-local') input.dropLocalB(id, file!, e); else if (kind === 'weights-missing') weightsMissingB.set(true); else { input.badFileB.set(null); errorB.set(e); } },
    });
    return () => { ctrl.abort(); if (activeCtrlB === ctrl) activeCtrlB = null; };
  });

  askAllWhenCut({
    pred: predB, conf: () => input.conf.get(), perClassConf: () => perClassConfB.get(),
    model: () => (compare.get() ? modelBId.get() : null), source: () => (compare.get() ? input.source.get() : null),
    runOn: () => runOnB.get(), precision: input.precisionFor ? () => untrack(() => input.precisionFor!(runOnB.peek())) : undefined,
    file: () => activeFileB.peek(), busy: () => predictingB.get() || !!input.isLiveStream?.() || !!input.isUnsyncedVideoPreview?.(), engine: input.engine,
    inference: () => untrack(() => infOf(runOnB.peek())), iouOverride: () => iouOverrideB.get(), o2o: () => o2oB.get(), serverPresets: input.serverPresets,
    weightsMissing: () => weightsMissingB.set(true),
  });

  const resultB = computed(() => {
    const p = predB.get();
    if (!p) return null;
    const t0 = performance.now();
    return { boxes: filterDetections(p.boxes, { conf: input.conf.get(), iou: filterIouFor(p, input.iou.get(), o2oB.get()), maxDet: input.maxDet.get(), perClassConf: perClassConfB.get() }), ms: performance.now() - t0 };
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
  const toggleHiddenBName = (name: string) => { const next = new Set(hiddenBNames.peek()); if (next.has(name)) next.delete(name); else next.add(name); hiddenBNames.set(next); };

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
    countsB, maxCountB, selectedIdxB, activeIdxB, freshPredA, freshPredB, summary, compareJson,
    toggleCompare, toggleHiddenBName, swapModels, consumeReuseA, clearResults, cancelPredictB,
  };
}
