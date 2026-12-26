// Playground (`#/playground`): run a model on images, video, or live camera on the server or in this browser via
// folo-wasm, with instant threshold re-filtering, A/B compare, batch filmstrip, and tracking.
import Box from '$icons/box';
import Download from '$icons/download';
import FileJson from '$icons/file-json';
import GitCompareArrows from '$icons/git-compare-arrows';
import ImagePlus from '$icons/image-plus';
import RotateCcw from '$icons/rotate-ccw';
import { computed, css, effect, MediaQuery, onCleanup, signal, untrack, type Signal } from 'fw';
import { hub } from '$lib/api/index';
import type { Prediction } from '$lib/api/types';
import { media } from '$lib/design/tokens';
import { filterDetections } from '$lib/detect/nms';
import { BrowserEngine, type Backend } from '$lib/inference/browser';
import { isOom } from '$lib/oom';
import { router } from '$lib/router';
import Page from '$lib/shell/Page';
import { PlaygroundSections } from '$lib/shell/PhoneSections';
import { setCrumbs } from '$lib/shell/crumbs';
import Button from '$lib/ui/Button';
import EmptyState from '$lib/ui/EmptyState';
import ErrorState from '$lib/ui/ErrorState';
import Menu from '$lib/ui/Menu';
import Panel from '$lib/ui/Panel';
import { tooltip } from '$lib/ui/tooltip';

import FirstStepAction from './firstStep';
import BatchFilmstrip from './playground/BatchFilmstrip';
import CompareStage, { CompareSummaryPanel } from './playground/CompareStage';
import { usePlaygroundExport } from './playground/export';
import ImagePanel, { DatasetPicker } from './playground/ImagePanel';
import InferenceOptions, { useInferenceOptions } from './playground/InferenceOptions';
import { PLAYGROUND_ACCEPT, useMediaSession, VIDEO_ACCEPT } from './playground/media';
import MediaBar, { LiveMediaCanvas } from './playground/MediaBar';
import { hasPerClassConf, mapPerClassConfToClasses, normalizePerClassConf, type PerClassConfMap } from './playground/perClassConf';
import PerClassThresholds from './playground/PerClassThresholds';
import {
  areDefaultThresholds, classCounts, detectionIndex, holdNoticeFocus, predictionJson, sampleImages,
  smallerModelOf, sourceDims, sourceFullName, sourceShortName, useLocalWeights, useModelCatalog,
  usePlaygroundSelection, usePlaygroundSheet, usePlaygroundSource, useWasmAvailability, visibleClasses,
  visibleRows, whereLabel,
} from './playground/playgroundState';
import { DEFAULTS, filterIouFor, playgroundEffective, useSinglePredict, type Det, type RunOn } from './playground/predict';
import { usePresetProfiler } from './playground/PresetProfile';
import Rail, { DisplayToggles, ModelPickers, MoreBody, PhoneDetails, RailThresholds, SecondarySliders, SidePanels } from './playground/Rail';
import ResultsPanel, { ClassList } from './playground/ResultsPanel';
import { keepSession, playgroundPath } from './playground/session';
import { PlaygroundTiming } from './playground/TimingBar';
import { useBatchSession } from './playground/useBatchSession';
import { createCompareController, formatCompareTimingMeta, formatSignedDelta } from './playground/useCompare';
import { useTracking, type TrackingController } from './playground/tracking';
import { labelUnavailable } from './label/Dialogs';
import { setPendingVideoHandoff } from './video/handoffStore';
import { videoFeatureState } from './video/helpers';

export default function Playground() {
  setCrumbs({ label: 'Playground' });
  const phone = new MediaQuery(media.phone, false), narrow = new MediaQuery(media.upToLaptop, false);
  const pickerOpen = signal(false), pred = signal<Prediction | null>(null), predSourceKey = signal<string | null>(null);
  const runOn = signal<RunOn>('server'), mediaActive = signal(false);
  let fileInput!: HTMLInputElement, videoInput!: HTMLInputElement, weightsInput!: HTMLInputElement;

  const engine = new BrowserEngine();
  onCleanup(() => engine.dispose());
  const { system, webgpu, browserOff, trackerBrowserOff, runOnNote, serverPredictOptions, serverPresets, serverProfile } = useWasmAvailability(runOn, () => mediaActive.get());
  const canSendVideoToReview = computed(() =>
    !labelUnavailable(system.data) && videoFeatureState(system.data, hub.features) === 'confirmed',
  );

  // Late-bound controller hooks to break circular init order between source, compare, media, tracking, batch, and export.
  const late = {
    compareRunOn: (): RunOn | null => null, comparePredB: (): Prediction | null => null, modelBId: (): string | null => null,
    syncModelUrl: null as ((id: string) => void) | null, clearCompare: (_resetHidden: boolean) => {}, stopMedia: () => {}, clearBatch: () => {},
    loadBatchFiles: (_files: File[]) => {}, loadVideoFile: (_f: File) => {}, startWebcam: () => {},
    liveStream: () => false, unsyncedVideo: () => false, cancelSinglePredict: () => {},
    tracking: null as TrackingController | null,
  };

  const inf = useInferenceOptions({
    runOn, compareRunOn: () => late.compareRunOn(), activePredictions: () => [pred.get(), late.comparePredB()],
    engine, browserOff: () => browserOff.get(), serverPredictOptions: () => serverPredictOptions.get(), serverPresets: () => serverPresets.get(),
  });

  const where = computed(() => whereLabel(pred.get()));
  const predicting = signal(false), error = signal<unknown>(null), retryTick = signal(0);
  const conf = signal(DEFAULTS.conf), iou = signal(DEFAULTS.iou), iouOverridden = signal(false), maxDet = signal(DEFAULTS.maxDet), perClassConf = signal<PerClassConfMap>({});
  const rawIouOverride = computed<number | null>(() => (iouOverridden.get() ? iou.get() : null));
  const editIou = () => { if (!effectiveO2o.peek()) iouOverridden.set(true); };
  const resetIou = () => { iou.set(DEFAULTS.iou); iouOverridden.set(false); };
  const labels = signal(true), scores = signal(true), truth = signal(false), hidden = signal<Set<number>>(new Set());
  const hover = signal<Det | null>(null), picked = signal<Det | null>(null), tbody = signal<HTMLTableSectionElement>();
  const tab = signal<'detections' | 'classes' | 'json'>('detections');

  const { models, noDatasets, choices, ranked, queryModel, pickedModel, model, modelId, o2o, pickedMeta, chooseModel } = useModelCatalog((id) => {
    if (late.syncModelUrl) late.syncModelUrl(id);
    else router.go(playgroundPath({ model: id, source: source.peek(), conf: conf.peek(), iou: iou.peek(), iouOverridden: iouOverridden.peek(), o2o: o2o.peek(), maxDet: maxDet.peek(), preset: inf.preset.peek() }), { replace: true });
  });

  const resetFrame = (nextPred: Prediction | null, nextKey: string | null, resetHidden: boolean) => {
    pred.set(nextPred); predSourceKey.set(nextKey); error.set(null); weightsMissing.set(false); hover.set(null); picked.set(null);
    if (resetHidden) hidden.set(new Set());
    late.clearCompare(resetHidden);
  };

  const {
    source, src, seg, dragging, imageError, retryImage, choose, setSource, setBatchFrame, prepareMediaSource,
    setLiveFrame, setFiles, clear, onSeg, onpaste, ondrop, ondragover, ondragleave, isDestroyed,
  } = usePlaygroundSource({
    engine, hasModels: () => ranked.peek().length > 0,
    onResetState: () => resetFrame(null, null, true),
    onResetForBatchFrame: (cached, frameKey) => resetFrame(cached, frameKey, false),
    onClearExtra: () => moreOpen.set(false), onDropVideo: (f) => late.loadVideoFile(f), onOpenVideo: () => videoInput.click(),
    onStartWebcam: () => late.startWebcam(), onSwitchAwayFromMedia: () => late.stopMedia(), onClearBatch: () => late.clearBatch(),
    onLoadBatch: (files) => late.loadBatchFiles(files), openFilePicker: () => fileInput.click(), pickerOpen,
  });

  const { tablet, moreOpen, sheetEl, moreBtn, sheetShown, sheetTitle, closeSheet } = usePlaygroundSheet(narrow, phone, () => !!source.get());
  const { localWeights, weightsMissing, weightsTarget, badFile, badFileB, pickWeights, dropLocal } = useLocalWeights({ modelAId: () => modelId.peek(), modelBId: () => late.modelBId(), isDestroyed });
  const samples = sampleImages(model);

  const result = computed(() => {
    const p = pred.get();
    if (!p) return null;
    const t0 = performance.now(), tracked = late.tracking?.boxesFor(p) ?? null;
    const f = { conf: conf.get(), iou: filterIouFor(p, iou.get(), o2o.get()), maxDet: maxDet.get(), perClassConf: perClassConf.get() };
    const boxes = tracked ? filterDetections(tracked, { conf: 0, iou: f.iou, maxDet: f.maxDet }) : filterDetections(p.boxes, f);
    return { boxes, ms: performance.now() - t0 };
  });
  const kept = computed(() => result.get()?.boxes ?? []), classes = computed(() => model.get()?.classes ?? []);
  const only = computed(() => visibleClasses(classes.get(), hidden.get())), rows = computed(() => visibleRows(kept.get(), hidden.get()));
  const counts = computed(() => classCounts(kept.get())), maxCount = computed(() => Math.max(1, ...counts.get().map((c) => c[1])));

  const cmp = createCompareController({
    ranked: () => ranked.get(), choices: () => choices.get(), modelA: () => model.get(), modelAId: () => modelId.get(),
    chooseModelA: chooseModel, runOnA: runOn, predA: pred, predSourceKeyA: predSourceKey, hoverA: hover, pickedA: picked,
    resultA: () => result.get(), rowsA: () => rows.get(), o2oA: () => o2o.get(), source, conf, iou, maxDet, perClassConf,
    hidden, classesA: () => classes.get(), browserOff: () => browserOff.get(), localWeights,
    dropLocalB: (id, f, e) => dropLocal(id, f, e, badFileB), badFileB, engine,
    inferenceFor: inf.effectiveFor, precisionFor: inf.precisionFor, iouOverride: () => rawIouOverride.get(), serverPresets: () => serverPresets.get(), isLiveStream: () => late.liveStream(), isUnsyncedVideoPreview: () => late.unsyncedVideo(),
  });
  Object.assign(late, {
    clearCompare: cmp.clearResults, modelBId: () => cmp.modelBId.peek(),
    compareRunOn: () => (cmp.compare.get() ? cmp.runOnB.get() : null), comparePredB: () => (cmp.compare.get() ? cmp.predB.get() : null),
  });
  const effectiveO2o = computed(() => (cmp.compare.get() ? o2o.get() && cmp.o2oB.get() : o2o.get()));
  const activeIouOverride = computed<number | null>(() => (iouOverridden.get() && !effectiveO2o.get() ? iou.get() : null));
  const iouOverrideA = computed<number | null>(() => (iouOverridden.get() && !o2o.get() ? iou.get() : null));
  effect(() => { if (effectiveO2o.get() && (iouOverridden.get() || iou.get() !== DEFAULTS.iou)) untrack(resetIou); });

  const isInferenceBlocked = () => !modelId.get() || !!error.get() || weightsMissing.get() || (cmp.compare.get() && (!cmp.modelBId.get() || !!cmp.errorB.get() || cmp.weightsMissingB.get()));
  const mediaSession = useMediaSession({
    onFrame: (f) => setLiveFrame(f.blob, f.name, f.width, f.height, mediaSession.mode.peek() === 'webcam' ? 'webcam' : 'video'),
    isPredicting: () => predicting.get() || (cmp.compare.get() && cmp.predictingB.get()),
    isInferenceBlocked,
    hasValidResult: () => !!pred.peek() && (!cmp.compare.peek() || !!cmp.predB.peek()),
    lastLatencyMs: () => pred.peek()?.timing.total_ms ?? null,
    onStopped: () => seg.set(source.peek()?.kind ?? 'file'),
    onFrameObsolete: () => { late.cancelSinglePredict(); cmp.cancelPredictB(); },
    onTrackReset: () => { late.cancelSinglePredict(); late.tracking?.reset(); },
  });
  const tracking = (late.tracking = useTracking({
    engine, browserOff: () => trackerBrowserOff.get(), mediaMode: () => mediaSession.mode.get(),
    mediaKey: () => `${mediaSession.mode.get()}:${mediaSession.sessionSeq.get()}`,
    frameKey: () => (mediaSession.mode.get() === 'none' ? null : `${mediaSession.mode.get()}:${mediaSession.sessionSeq.get()}:${mediaSession.frameSeq.get()}`),
    frameMeta: () => mediaSession.lastFrameMeta.get(),
    predMatchesFrame: () => !!mediaSession.lastFrameMeta.get() && !!cmp.freshPredA.get(),
    sourceName: () => (mediaSession.mode.get() === 'video' ? mediaSession.videoName.get() || 'video' : 'webcam'),
    modelId: () => modelId.get(), modelName: () => model.get()?.name ?? null, classes: () => classes.get(), pred: () => pred.get(),
    conf: () => conf.get(), perClassConf: () => perClassConf.get(), iou: () => iou.get(), maxDet: () => maxDet.get(), o2o: () => o2o.get(),
  }));
  const visibleTrails = computed(() => { if (!tracking.enabled.get()) return undefined; const list = tracking.trails.get().filter((t) => !hidden.get().has(t.class)); return list.length ? list : undefined; });
  Object.assign(late, {
    stopMedia: () => mediaSession.stopAll(false),
    loadVideoFile: (f: File) => { prepareMediaSource('video'); mediaSession.loadVideo(f); },
    startWebcam: () => { prepareMediaSource('webcam'); void mediaSession.startWebcam(); },
    liveStream: () => mediaSession.liveStreaming.get(),
    unsyncedVideo: () => mediaSession.mode.get() === 'video' && (
      !mediaSession.frameSynced.get() || mediaSession.seeking.get() || mediaSession.awaitingCapture.get() || !!mediaSession.videoErr.get()
    ),
  });
  effect(() => mediaActive.set(mediaSession.mode.get() !== 'none'));

  let lastModelId: string | null = null, lastModelClasses: string[] = [];
  const restored = keepSession({
    source, pred, predMatchesSource: () => !!cmp.freshPredA.get(), runOn: runOn as Signal<string>,
    inference: { config: () => inf.config.get(), restore: inf.restore, preset: inf.preset }, conf, iou, iouOverridden, o2o: () => effectiveO2o.get(), maxDet, perClassConf, classes: () => classes.get(),
    onRestorePerClassOrigin: (origin) => { if (origin.modelId) { lastModelId = origin.modelId; lastModelClasses = origin.classes; } },
    labels, scores, truth, hidden, compare: cmp.compare, modelB: () => cmp.modelBId.get() ?? cmp.pickedModelB.get(),
    pickModelB: (id) => cmp.pickedModelB.set(id), compareView: cmp.compareView, setSource, setFiles, choose,
    model: () => modelId.get() ?? queryModel.get() ?? null, pickModel: (id) => pickedModel.set(id), onModelUrl: (write) => (late.syncModelUrl = write),
  });

  effect(() => {
    const id = modelId.get(), curClasses = classes.get();
    if (id !== null && lastModelId !== null && id !== lastModelId) {
      untrack(() => {
        hidden.set(new Set());
        const curPcc = perClassConf.peek();
        if (Object.keys(curPcc).length) perClassConf.set(mapPerClassConfToClasses(curPcc, lastModelClasses, curClasses));
        const curB = cmp.hiddenBNames.peek();
        if (curB.size) { const nextA = new Set(curClasses), keptB = new Set([...curB].filter((name) => !nextA.has(name))); if (keptB.size !== curB.size) cmp.hiddenBNames.set(keptB); }
      });
    }
    if (id !== null) { lastModelId = id; lastModelClasses = curClasses; }
  });

  const profiler = usePresetProfiler({
    modelId: () => modelId.get(), source: () => source.get(), runOn: () => runOn.get(),
    compareRunOn: () => late.compareRunOn(), localWeights: () => localWeights.get(), precision: () => inf.precision.get(),
    setPreset: (p) => { resetIou(); inf.setPreset(p); }, engine,
    iouOverride: () => activeIouOverride.get(),
    resetIou: () => {
      resetIou();
      const presetSel = '[aria-label="Inference preset"] button[role="radio"][aria-checked="true"]';
      const sheet = sheetShown.peek() ? sheetEl.peek() : null;
      const targets: (HTMLElement | null)[] = [
        ...(sheet ? [sheet.querySelector<HTMLElement>('#pg-iou-quick'), sheet.querySelector<HTMLElement>(presetSel)] : []),
        document.getElementById('pg-iou-quick'),
        document.getElementById('pg-iou'),
        ...document.querySelectorAll<HTMLElement>(presetSel),
      ];
      for (const el of targets) {
        if (!el || (narrow.peek() && el.closest('.aside.tucked'))) continue;
        el.focus();
        if (document.activeElement === el) return;
      }
    },
    sliderIou: () => iou.get(), enhanced: () => inf.displayMode.get() !== 'standard',
    streaming: () => mediaSession.liveStreaming.get(),
    serverPresets: () => serverPresets.get(), serverProfile: () => serverProfile.get(),
    browserOff: () => browserOff.get(),
  });

  const batch = useBatchSession({
    engine, model: () => model.peek(), modelId: () => modelId.get(), runOn, inference: () => inf.effective.get(), precision: () => inf.precision.get(),
    iouOverride: () => iouOverrideA.get(), serverPresets: () => serverPresets.get(),
    localWeights, compare: cmp.compare, o2o: () => o2o.get(), conf, iou, maxDet, perClassConf, hidden, classes: () => classes.get(),
    source, pred, predSourceKey, predicting, error, weightsMissing, hover, picked, choose, cancelSinglePredict: () => late.cancelSinglePredict(),
    onSingleFile: (s) => setSource(s), onActivateFrame: (s, cached, bump) => setBatchFrame(s, cached, bump),
    onEnterBatch: () => { late.stopMedia(); hidden.set(new Set()); cmp.hiddenBNames.set(new Set()); },
    dropLocal: (id, f, e) => dropLocal(id, f, e, badFile),
  });
  late.clearBatch = batch.clear; late.loadBatchFiles = (files) => void batch.loadFiles(files);

  const cut = useSinglePredict({
    modelId: () => modelId.get(), source, runOn, localWeights, retryTick, restored, consumeReuse: cmp.consumeReuseA,
    pred, predSourceKey, predicting, error, weightsMissing, hidden, hover, picked, conf, perClassConf, engine,
    inference: () => inf.effective.get(), precision: () => inf.precision.get(), iouOverride: () => iouOverrideA.get(), o2o: () => o2o.get(),
    serverPresets: () => serverPresets.get(), dropLocal: (id, f, e) => dropLocal(id, f, e, badFile),
    isLiveStream: () => mediaSession.liveStreaming.get(), isUnsyncedVideoPreview: late.unsyncedVideo, isBatchRunningAll: () => batch.runningAll.get(),
    getCachedBatchPred: batch.getCachedPred, wasBatchStopped: batch.wasStoppedFor, onBatchResult: batch.recordSingleResult,
    onBatchBusy: batch.recordSingleBusy, onRegisterAbort: (fn) => (late.cancelSinglePredict = fn),
  });

  const oom = computed(() => runOn.get() === 'server' && isOom(error.get()));
  const smaller = computed(() => smallerModelOf(model.get(), ranked.get()));
  const localBackend: Backend = webgpu ? 'webgpu' : 'cpu';
  const notice = computed(() => (!source.get() || predicting.get() ? null : weightsMissing.get() ? 'file' : error.get() && !pred.get() ? 'error' : null));
  effect(() => { void [modelId.get(), runOn.get()]; badFile.set(null); });
  const noticeEl = signal<HTMLElement>();
  effect(() => { const el = noticeEl.get(); if (el) return holdNoticeFocus(el); });

  const selectedIdx = computed(() => detectionIndex(picked.get(), kept.get(), hidden.get()));
  const activeIdx = computed(() => detectionIndex(hover.get(), kept.get(), hidden.get()) ?? selectedIdx.get());
  const { showingB, tableResult, tableRows, tableSelectedIdx, tableActiveIdx, tabRow, pickFromImage, pickFromImageB, pickFromTable, onrowkey } = usePlaygroundSelection({
    compare: cmp.compare, inspectSide: cmp.inspectSide, tab, tbody, keptA: () => kept.peek(), keptB: () => cmp.keptB.peek(),
    pickedA: picked, pickedB: cmp.pickedB, rowsA: () => rows.get(), rowsB: () => cmp.rowsB.get(), resultA: () => result.get(), resultB: () => cmp.resultB.get(),
    selectedIdxA: () => selectedIdx.get(), selectedIdxB: () => cmp.selectedIdxB.get(), activeIdxA: () => activeIdx.get(), activeIdxB: () => cmp.activeIdxB.get(),
    isNarrow: () => narrow.peek(), pickerOpen, sheetShown: () => sheetShown.peek(), closeSheet, onpaste,
  });

  const dims = computed(() => sourceDims(pred.get(), source.get()) ?? mediaSession.camDims.get() ?? mediaSession.videoDims.get());
  const sourceName = computed(() => sourceFullName(source.get())), shortName = computed(() => sourceShortName(source.get()));
  const truthBoxes = computed(() => { const s = source.get(); return truth.get() && s?.kind === 'dataset' ? s.img.boxes : []; });
  const truthOnly = computed(() => {
    const s = source.get();
    if (s?.kind !== 'dataset') return null;
    const names = cmp.compare.get() ? cmp.allHiddenNames.get() : new Set([...hidden.get()].map((i) => classes.get()[i] ?? `class ${i}`));
    return names.size ? new Set(s.ds.classes.map((name, idx) => (names.has(name) ? -1 : idx)).filter((idx) => idx >= 0)) : null;
  });

  // Keep the last overlay during playback. A paused frame needs its own prediction on each side.
  const liveOverlay = computed(() => mediaSession.liveStreaming.get() && !late.unsyncedVideo());
  const displayA = computed(() => liveOverlay.get() ? pred.get() : cmp.freshPredA.get());
  const displayB = computed(() => liveOverlay.get() ? cmp.predB.get() : cmp.freshPredB.get());

  const singleJson = computed(() => {
    const current = displayA.get();
    if (!current) return null;
    const h = hidden.get(), cls = classes.get();
    const hiddenClasses = h.size ? [...h].sort((a, b) => a - b).map((c) => cls[c] ?? `class ${c}`) : undefined;
    return predictionJson(current, !!result.get(), rows.get().map((r) => r.b), { conf: conf.get(), iou: iou.get(), maxDet: maxDet.get(), o2o: o2o.get(), hiddenClasses, perClassConf: perClassConf.get() });
  });
  const activeJson = computed(() => (cmp.compare.get() ? cmp.compareJson.get() : singleJson.get()));
  const { exportingPng, canExport, onExportPng, onExportCompareSideBySidePng, onExportJson } = usePlaygroundExport({
    source, src, dims: () => dims.get(), shortName: () => shortName.peek(), modelA: () => model.peek(), modelB: () => cmp.modelB.peek(),
    predA: pred, predB: cmp.predB, predSourceKeyA: predSourceKey, predSourceKeyB: cmp.predBSourceKey,
    resultA: () => result.get(), resultB: () => cmp.resultB.get(), rowsA: () => rows.peek(), rowsB: () => cmp.rowsB.peek(),
    classesA: () => classes.peek(), classesB: () => cmp.classesB.peek(), truthOnly: () => truthOnly.peek(), truthBoxes: () => truthBoxes.peek(),
    labels, scores, predictingA: predicting, predictingB: cmp.predictingB, errorA: error, errorB: cmp.errorB,
    weightsMissingA: weightsMissing, weightsMissingB: cmp.weightsMissingB, compare: cmp.compare, compareView: cmp.compareView,
    splitPct: cmp.splitPct, zoom: cmp.zoom, activeJson: () => activeJson.peek(),
    trailsA: () => (late.unsyncedVideo() ? undefined : visibleTrails.peek()), isUnsyncedVideoPreview: () => late.unsyncedVideo(), isLiveStreaming: () => late.liveStream(),
  });
  const toggleClass = (c: number) => { const next = new Set(hidden.peek()); next.has(c) ? next.delete(c) : next.add(c); hidden.set(next); };
  const toggleClassB = (cB: number) => {
    const nameB = cmp.classesB.peek()[cB] ?? `class ${cB}`;
    if (cmp.hiddenBNames.peek().has(nameB)) return cmp.toggleHiddenBName(nameB);
    const idxA = classes.peek().indexOf(nameB);
    idxA >= 0 ? toggleClass(idxA) : cmp.toggleHiddenBName(nameB);
  };
  const clearAllHidden = () => { hidden.set(new Set()); cmp.hiddenBNames.set(new Set()); };
  const resetThresholds = () => { conf.set(DEFAULTS.conf); resetIou(); maxDet.set(DEFAULTS.maxDet); perClassConf.set({}); };
  const isDefault = computed(() => areDefaultThresholds(conf.get(), iou.get(), maxDet.get(), effectiveO2o.get(), perClassConf.get(), iouOverridden.get()));
  const setClassConf = (classId: number, value: number) => perClassConf.set((cur) => normalizePerClassConf({ ...cur, [classId]: value }));
  const clearClassConf = (classId: number) => perClassConf.set((cur) => { if (!Object.prototype.hasOwnProperty.call(cur, classId)) return cur; const next = { ...cur }; delete next[classId]; return next; });

  const side = <T,>(a: () => T, b: () => T) => (showingB.get() ? b() : a());
  const sidePred = () => showingB.get() ? displayB.get() : displayA.get();
  const sideResult = () => sidePred() ? tableResult.get() : null;
  const sideCounts = () => sidePred() ? side(() => counts.get(), () => cmp.countsB.get()) : [];
  const sideHidden = () => side(() => hidden.get(), () => cmp.hiddenB.get());
  const sideWhere = () => (cmp.compare.get() ? '' : where.get());
  const unsyncedPreviewState = (): 'ready' | 'loading' | 'error' | null => {
    if (!late.unsyncedVideo()) return null;
    if (mediaSession.videoErr.get()) return 'error';
    if (!mediaSession.videoReady.get() || mediaSession.seeking.get()) return 'loading';
    return !mediaSession.autoDetect.get() || isInferenceBlocked() ? 'ready' : 'loading';
  };

  const retryPrediction = (tick: Signal<number>) => {
    if (late.unsyncedVideo()) void mediaSession.detectCurrentFrame();
    else tick.set((n) => n + 1);
  };

  const displayToggles = () => <DisplayToggles bind:labels={labels} bind:scores={scores} bind:truth={truth} dataset={source.get()?.kind === 'dataset'} />;
  const inferenceOpts = (inline: boolean) => <InferenceOptions ctrl={inf} inline={inline} profiler={profiler} effective={playgroundEffective(sidePred(), iou.get(), side(() => o2o.get(), () => cmp.o2oB.get()))} profileDisabled={!modelId.get()} />;
  const perClassThresholds = (inline: boolean) => (
    <PerClassThresholds classes={classes.get()} globalConf={conf.get()} perClassConf={perClassConf.get()} modelId={modelId.get()} modelName={model.get()?.name ?? null} inline={inline} onSetClassConf={setClassConf} onClearClassConf={clearClassConf} onResetAll={() => perClassConf.set({})} onImport={({ globalConf, perClassConf: next }) => { if (globalConf !== null) conf.set(globalConf); perClassConf.set(normalizePerClassConf(next)); }} />
  );
  const secondarySliders = (inline: boolean) => <SecondarySliders inline={inline} o2o={effectiveO2o.get()} bind:iou={iou} onIouEdit={editIou} bind:maxDet={maxDet} />;
  const railThresholds = () => <RailThresholds bind:conf={conf} bind:iou={iou} onIouEdit={editIou} bind:maxDet={maxDet} o2o={effectiveO2o.get()} perClassThresholds={() => perClassThresholds(false)} />;
  const moreBody = () => <MoreBody tablet={tablet.get()} o2o={effectiveO2o.get()} bind:conf={conf} bind:iou={iou} onIouEdit={editIou} bind:maxDet={maxDet} toggles={displayToggles} perClassThresholds={() => perClassThresholds(true)} inferenceOptions={() => inferenceOpts(true)} />;
  const resetButton = () => <Button size="sm" variant="ghost" icon={RotateCcw} disabled={isDefault.get()} onclick={resetThresholds}>Reset</Button>;
  const showAllButton = () => <>{hidden.get().size || (cmp.compare.get() && cmp.hiddenBNames.get().size) ? <Button size="sm" variant="ghost" onclick={clearAllHidden}>Show all</Button> : null}</>;
  const classList = () => (
    <ClassList result={sideResult()} counts={sideCounts()} pred={sidePred()} hidden={sideHidden()} classes={side(() => classes.get(), () => cmp.classesB.get())} maxCount={side(() => maxCount.get(), () => cmp.maxCountB.get())} perClassConf={side(() => perClassConf.get(), () => cmp.perClassConfB.get())} toggleClass={showingB.get() ? toggleClassB : toggleClass} />
  );

  const zoomResetKey = computed(() => { const m = mediaSession.mode.get(); return m === 'video' ? `video:${mediaSession.videoUrl.get() ?? ''}` : m === 'webcam' ? 'webcam' : undefined; });

  // Stable snippet reference so `<CompareStage>` never remounts when Model A's `pred` or `dims` object identity changes.
  const compareStage = () => (
    <CompareStage
      source={source.get()!} src={src.get()} dims={dims.get()!} sourceName={sourceName.get()} onImageLoad={(ok) => imageError.set(!ok)}
      view={cmp.compareView.get()} bind:splitPct={cmp.splitPct} zoom={cmp.zoom} zoomResetKey={zoomResetKey.get()} keepPrevious={mediaSession.mode.get() !== 'none'}
      labels={labels.get()} scores={scores.get()} truthBoxes={truthBoxes.get()} truthOnly={truthOnly.get()}
      sideA={{ model: model.get(), pred: cmp.freshPredA.get(), kept: cmp.freshPredA.get() ? kept.get() : [], visibleCount: cmp.freshPredA.get() ? rows.get().length : 0, classes: classes.get(), only: only.get(), activeIdx: activeIdx.get(), selectedIdx: selectedIdx.get(), predicting: predicting.get(), error: error.get(), onHover: (b) => hover.set(b), onSelect: pickFromImage }}
      sideB={{ model: cmp.modelB.get(), pred: cmp.freshPredB.get(), kept: cmp.freshPredB.get() ? cmp.keptB.get() : [], visibleCount: cmp.freshPredB.get() ? cmp.rowsB.get().length : 0, classes: cmp.classesB.get(), only: cmp.onlyB.get(), activeIdx: cmp.activeIdxB.get(), selectedIdx: cmp.selectedIdxB.get(), predicting: cmp.predictingB.get(), error: cmp.errorB.get(), onHover: (b) => cmp.hoverB.set(b), onSelect: pickFromImageB }}
      weightsMissingB={cmp.weightsMissingB.get()} badFileB={badFileB.get()} runOnB={cmp.runOnB.get()}
      onRetryB={() => retryPrediction(cmp.retryTickB)} onChooseWeightsB={() => { weightsTarget.set('b'); weightsInput.click(); }}
      onServerB={() => cmp.runOnB.set('server')} engine={engine}
    />
  );

  const timingBody = () => (
    <PlaygroundTiming sliderIou={iou.get()} compare={cmp.compare.get()} narrow={narrow.current} modelA={model.get()} modelB={cmp.modelB.get()} predA={displayA.get()} predB={displayB.get()} predictingA={predicting.get()} predictingB={cmp.predictingB.get()} resultMsA={displayA.get() ? (result.get()?.ms ?? null) : null} adapter={engine.info?.adapter} engine={engine} engineInfo={engine.info} />
  );

  const useLiveCanvas = computed(() => {
    const m = mediaSession.mode.get();
    if (m === 'webcam') return !cmp.compare.get() || !!mediaSession.camErr.get() || mediaSession.camStarting.get() || !source.get();
    if (m === 'video') return !!mediaSession.videoErr.get() || !source.get() || !mediaSession.frameSynced.get() || (!cmp.compare.get() && mediaSession.playing.get());
    return false;
  });
  const liveStage = () => {
    const isCam = mediaSession.mode.get() === 'webcam', isPreview = !isCam && !mediaSession.frameSynced.get() && !mediaSession.playing.get();
    const showBoxes = !!displayA.get();
    return (
      <LiveMediaCanvas
        video={mediaSession.videoEl.get()} mode={isCam ? 'webcam' : 'video'} active={isCam ? mediaSession.camActive.get() : mediaSession.playing.get()}
        starting={isCam && mediaSession.camStarting.get()} paused={isCam && mediaSession.camPaused.get()} preview={isPreview} renderTick={mediaSession.previewTick.get()}
        error={isCam ? mediaSession.camErr.get() : mediaSession.videoErr.get()} boxes={showBoxes ? rows.get().map((r) => r.b) : []} trails={showBoxes ? visibleTrails.get() : undefined}
        classes={classes.get()} labels={labels.get()} scores={scores.get()} fps={mediaSession.fps.get()} latencyMs={mediaSession.latencyMs.get()}
        onRetry={() => void mediaSession.startWebcam()} onDismiss={() => mediaSession.stopWebcam()}
      />
    );
  };
  const mediaBar = () => (
    <MediaBar
      media={mediaSession}
      predicting={predicting.get() || (cmp.compare.get() && cmp.predictingB.get())}
      tracking={tracking}
      onSendToVideoReview={canSendVideoToReview.get() ? () => {
        const file = mediaSession.videoFile.peek();
        if (!file) return;
        setPendingVideoHandoff({ file, modelId: modelId.peek() });
        router.go('/datasets/label/video');
      } : undefined}
    />
  );
  const batchBar = () => <BatchFilmstrip batch={batch} hasModel={!!modelId.get()} compare={cmp.compare.get()} />;
  const intro = () => <span>Run a model on any image, video, or live camera. Thresholds re-filter instantly in the browser.</span>;

  const comparisonReadout = computed(() => {
    if (!cmp.compare.get() || (!cmp.freshPredA.get() && !cmp.freshPredB.get())) return null;
    const b = showingB.get(), i = tableSelectedIdx.get(), { countA, countB, countDelta } = cmp.summary.get();
    const selected = i === null || !(b ? cmp.freshPredB.get() : cmp.freshPredA.get()) ? undefined : (b ? cmp.keptB.get() : kept.get())[i];
    return { countA, countB, deltaText: countDelta === null ? null : formatSignedDelta(countDelta), side: b ? 'B' : 'A', selected };
  });
  const pickers = (inRail: boolean) => (
    <ModelPickers compare={cmp.compare.get()} inRail={inRail} phone={phone.current} compact={phone.current && !!source.get() && !!dims.get()} ranked={ranked.get()} choices={choices.get()} modelAId={modelId.get()} modelBId={cmp.modelBId.get()} modelA={model.get()} modelB={cmp.modelB.get()} metaA={pickedMeta.get()} metaB={cmp.metaB.get()} chooseModelA={chooseModel} chooseModelB={(id) => cmp.pickedModelB.set(id)} swapModels={cmp.swapModels} runOnA={runOn} runOnB={cmp.runOnB} compareView={cmp.compareView} webgpu={webgpu} browserOff={browserOff.get()} runOnNote={runOnNote.get()} />
  );
  const compareSummary = (inRail: boolean) => (
    <CompareSummaryPanel rail={inRail} summary={cmp.summary.get()} modelAName={model.get()?.name ?? 'Model A'} modelBName={cmp.modelB.get()?.name ?? 'Model B'} hasAnyResult={!!cmp.freshPredA.get() || !!cmp.freshPredB.get()} predictingA={predicting.get()} predictingB={cmp.predictingB.get()} inspectSide={cmp.inspectSide.get()} onInspectSide={(s) => cmp.inspectSide.set(s)} canExport={canExport.get()} exportingPng={exportingPng.get()} onExportSideBySidePng={() => void onExportCompareSideBySidePng()} onExportCompareJson={onExportJson} />
  );
  const results = (rail: boolean) => (
    <ResultsPanel
      rail={rail} unsyncedPreview={unsyncedPreviewState()} classCount={sideCounts().length} classList={classList} showAllButton={showAllButton} onShowAll={clearAllHidden}
      result={sideResult()} bind:tab={tab} rows={sidePred() ? tableRows.get() : []}
      predicting={side(() => predicting.get(), () => cmp.predictingB.get())}
      notice={showingB.get() ? (cmp.weightsMissingB.get() ? 'file' : cmp.errorB.get() && !cmp.predB.get() ? 'error' : null) : notice.get()}
      json={activeJson.get()} pred={sidePred()} bind:conf={conf} maxDet={maxDet.get()}
      hasPerClassOverrides={hasPerClassConf(side(() => perClassConf.get(), () => cmp.perClassConfB.get()))} onResetPerClass={() => perClassConf.set({})}
      hidden={sideHidden()} bind:tbody={tbody} tabRow={tabRow.get()} activeIdx={tableActiveIdx.get()} selectedIdx={tableSelectedIdx.get()}
      hover={side(() => hover.get(), () => cmp.hoverB.get())} picked={side(() => picked.get(), () => cmp.pickedB.get())}
      onHover={(b) => (showingB.peek() ? cmp.hoverB.set(b) : hover.set(b))} onPick={pickFromTable} onrowkey={onrowkey}
    />
  );

  return (
    <>
      <input ref={(e) => (weightsInput = e)} type="file" accept=".folo" class="sr-only" tabindex={-1} aria-hidden="true" onchange={pickWeights} />
      <input ref={(e) => (fileInput = e)} type="file" accept={PLAYGROUND_ACCEPT} multiple class="sr-only" tabindex={-1} aria-hidden="true" onchange={(e) => { const files = [...(e.currentTarget.files ?? [])]; if (files.length) setFiles(files); e.currentTarget.value = ''; }} />
      <input ref={(e) => (videoInput = e)} type="file" accept={VIDEO_ACCEPT} class="sr-only" tabindex={-1} aria-hidden="true" onchange={(e) => { const f = e.currentTarget.files?.[0]; if (f) late.loadVideoFile(f); e.currentTarget.value = ''; }} />
      <video ref={mediaSession.videoEl} src={mediaSession.videoUrl.get() ?? undefined} muted playsinline preload="auto" class="media-decoder" aria-hidden="true" {...mediaSession.videoEvents}></video>

      <Page
        title="Playground" wide sub={source.get() && phone.current ? undefined : intro}
        actions={() => (
          <>
            {ranked.get().length > 0 ? <Button icon={GitCompareArrows} variant={cmp.compare.get() ? 'primary' : 'secondary'} aria-pressed={cmp.compare.get()} onclick={() => cmp.toggleCompare()}>Compare A/B</Button> : null}
            {canExport.get() && phone.current ? (
              <Menu icon={Download} text="Export" label="Export results" variant="secondary" disabled={exportingPng.get()} items={[{ label: 'Annotated PNG', icon: Download, onclick: () => void onExportPng() }, { label: 'Detections JSON', icon: FileJson, onclick: onExportJson }]} />
            ) : canExport.get() ? (
              <>
                <span use:tooltip={'Export annotated PNG'}><Button icon={Download} disabled={exportingPng.get()} aria-label="Export annotated PNG" onclick={() => void onExportPng()}>{narrow.current ? 'PNG' : 'Annotated PNG'}</Button></span>
                <span use:tooltip={'Export detections JSON'}><Button icon={FileJson} aria-label="Export detections JSON" onclick={onExportJson}>{narrow.current ? 'JSON' : 'Detections JSON'}</Button></span>
              </>
            ) : null}
            {ranked.get().length > 0 && !phone.current ? <Button icon={ImagePlus} onclick={() => fileInput.click()}>Open image</Button> : null}
          </>
        )}
      >
        <PlaygroundSections current="playground" features={hub.features ?? system.data?.features} />
        {narrow.current && ranked.get().length ? pickers(false) : null}

        {models.error && !models.data ? (
          <Panel><ErrorState error={models.error} retry={() => models.refresh()} title="Could not load models" compact /></Panel>
        ) : models.data && models.data.length === 0 ? (
          <Panel>
            <EmptyState icon={Box} title="No models to run" description={noDatasets.get() ? 'Models come from training runs, and a run needs a dataset first: add one, then start a run.' : 'Train a model first; its best weights show up here when the run finishes.'} actions={() => <FirstStepAction noDatasets={noDatasets.get()} />} />
          </Panel>
        ) : (
          <div class="layout" class:fit={!!source.get() && !!dims.get()}>
            <div class="main">
              <ImagePanel
                notice={notice.get()} bind:noticeEl={noticeEl} badFile={badFile.get()} model={model.get()}
                chooseWeights={() => { weightsTarget.set('a'); weightsInput.click(); }} browse={() => fileInput.click()}
                bind:runOn={runOn} error={error.get()} onRetry={() => retryPrediction(retryTick)} oom={oom.get()} browserOff={browserOff.get()}
                smaller={smaller.get()} localBackend={localBackend} chooseModel={chooseModel}
                ondragover={ondragover} ondragleave={ondragleave} ondrop={ondrop} source={source.get()} bind:seg={seg}
                onSeg={(v) => onSeg(v, mediaSession.mode.peek())} phone={phone.current} mediaActive={mediaSession.mode.get() !== 'none'}
                mediaLabel={mediaSession.mode.get() === 'webcam' ? 'Live camera' : mediaSession.videoName.get()}
                liveStage={useLiveCanvas.get() ? liveStage : null} mediaBar={mediaSession.mode.get() !== 'none' ? mediaBar : null}
                batchBar={batch.active.get() ? batchBar : null} zoomResetKey={zoomResetKey.get()} keepPrevious={mediaSession.mode.get() !== 'none'}
                onOpenVideo={() => videoInput.click()} onStartWebcam={() => late.startWebcam()} runOnNote={runOnNote.get()}
                sourceName={sourceName.get()} shortName={shortName.get()} dims={dims.get()} bind:pickerOpen={pickerOpen} clear={clear}
                dragging={dragging.get()} samples={samples.get()} setSource={setSource} src={src.get()} imageError={imageError.get()}
                onImageLoad={(ok) => imageError.set(!ok)} onImageRetry={retryImage} pred={displayA.get()}
                cut={cut()} kept={displayA.get() ? kept.get() : []} trails={displayA.get() ? visibleTrails.get() : undefined}
                truthBoxes={truthBoxes.get()} truthOnly={truthOnly.get()} classes={classes.get()} labels={labels.get()} scores={scores.get()}
                only={only.get()} activeIdx={activeIdx.get()} selectedIdx={selectedIdx.get()} bind:hover={hover} pickFromImage={pickFromImage}
                predicting={predicting.get()} unsyncedPreview={unsyncedPreviewState()} engine={engine} sheetShown={sheetShown.get()}
                tablet={tablet.get()} o2o={effectiveO2o.get()} rail={!narrow.current} bind:conf={conf} bind:iou={iou} onIouEdit={editIou}
                hasPerClassConf={hasPerClassConf(perClassConf.get())}
                result={displayA.get() ? result.get() : null} rows={displayA.get() ? rows.get() : []} hidden={hidden.get()}
                maxDet={maxDet.get()} weightsMissing={weightsMissing.get()} bind:moreBtn={moreBtn} closeSheet={closeSheet}
                bind:moreOpen={moreOpen} sheetTitle={sheetTitle.get()} bind:sheetEl={sheetEl} resetButton={resetButton} moreBody={moreBody}
                compareFacts={comparisonReadout.get()}
                compareStage={cmp.compare.get() && !!source.get() && !!dims.get() ? compareStage : null}
              />

              {narrow.current && cmp.compare.get() ? compareSummary(false) : null}
              {narrow.current ? results(false) : null}
              {source.get() && phone.current ? (
                <PhoneDetails result={sideResult()} counts={sideCounts()} hidden={sideHidden()} pred={sidePred()} where={sideWhere()} timingMeta={cmp.compare.get() ? formatCompareTimingMeta(displayA.get(), displayB.get()) : undefined} showAllButton={showAllButton} classList={classList} timingBody={timingBody} />
              ) : null}
            </div>

            {narrow.current ? (
              <SidePanels source={source.get()} result={sideResult()} counts={sideCounts()} pred={sidePred()} where={sideWhere()} bind:conf={conf} resetButton={resetButton} secondarySliders={secondarySliders} perClassThresholds={() => perClassThresholds(true)} inferenceOptions={() => inferenceOpts(true)} displayToggles={displayToggles} showAllButton={showAllButton} classList={classList} timingBody={timingBody} />
            ) : (
              <Rail
                inspecting={sideResult() && source.get() ? { model: side(() => model.get(), () => cmp.modelB.get())?.name ?? 'Model', side: cmp.compare.get() ? (showingB.get() ? 'B' : 'A') : null, conf: conf.get(), perClass: hasPerClassConf(side(() => perClassConf.get(), () => cmp.perClassConfB.get())) } : null}
                pickers={() => pickers(true)} inferenceOptions={() => inferenceOpts(false)} thresholds={railThresholds} resetButton={resetButton} toggles={source.get() ? displayToggles : null} compareSummary={cmp.compare.get() ? () => compareSummary(true) : null} detections={() => results(true)} timing={timingBody} where={!cmp.compare.get() && displayA.get() ? where.get() : null}
              />
            )}
          </div>
        )}
      </Page>

      <DatasetPicker bind:open={pickerOpen} prefer={classes.get()} onpick={(ds, img, at) => setSource({ kind: 'dataset', ds, img, at })} onclose={() => { const m = mediaSession.mode.peek(); seg.set(m !== 'none' ? m : (source.peek()?.kind ?? 'file')); }} />
    </>
  );
}

css`
  .media-decoder { position: fixed; left: -9999px; /* grid-ok: offscreen video decoder kept active for frame extraction */ width: 1px; height: 1px; opacity: 0; pointer-events: none; }
  .layout { display: grid; grid-template-columns: minmax(0, 1fr) 320px; gap: var(--space-4); align-items: start; --fit-h: max(420px, calc(100dvh - var(--size-topbar) - 148px)); --stage-h: calc(var(--fit-h) - 42px); }
  .main { display: grid; grid-template-columns: minmax(0, 1fr); gap: var(--space-4); min-width: 0; }
  @media (max-width: 1023px) { .layout { grid-template-columns: minmax(0, 1fr); --stage-h: max(360px, calc(100dvh - 220px)); } .main { display: contents; } }
  @media (min-width: 768px) and (max-width: 1023px) { .layout.fit { --stage-h: 50dvh; } }
  @media (max-width: 767px) { .layout:has(:global(.sheet)) { padding-bottom: 45dvh; } }
`;
