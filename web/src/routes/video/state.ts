// Reactive fw state controller for the 4-step Video Active Learning workflow (#/datasets/label/video).
import { computed, effect, onCleanup, signal, untrack } from 'fw';
import { hub } from '$lib/api/index';
import { modelsResource } from '$lib/api/models';
import { Resource } from '$lib/api/resource';
import type { LabelJob, Model } from '$lib/api/types';
import { UploadIncomplete, type UploadProgress } from '$lib/api/upload';
import { BrowserEngine, hasWebGpu, NO_WASM, probeWasm, servedBy, wasmFromFeatures, wasmFromSystem } from '$lib/inference/browser';
import { CLASSES_MAX } from '$lib/label';
import { router } from '$lib/router';
import { addClasses } from '$lib/ui/ClassChips';
import { toast } from '$lib/ui/toast';
import { DEFAULT_DHASH_THRESHOLD } from '$lib/video/dhash';
import {
  partitionIncompleteUpload, reservedTestConflictMessage, ReservedTestUploadConflictError,
  uploadVideoSelectionToJob, type UploadVideoSelectionResult,
} from '$lib/video/handoff';
import { DEFAULT_REVIEW_BUDGET } from '$lib/video/ranking';
import { DEFAULT_SAMPLING_CONFIG, type ClipRole } from '$lib/video/sampling';
import {
  createHtmlVideoFrameSource, createServerFrameDetector, createWasmFrameDetector, scanVideoClips, uniqueClipName,
  type FrameDetector, type ScanProgress, type ScanVideoResult, type SelectedVideoFrame, type VideoFrameSource,
} from '$lib/video/scanner';
import { isNotImplemented } from '../routeUi';
import { labelUnavailable } from '../label/Dialogs';
import { probeVideoFrameStep } from '../playground/media';
import { alignCompareBoxesToPrimary, classesMatchExactOrder, countSharedClassNames, resolveUploadClassMapping, type UploadClassMappingResult } from './classMap';
import { consumePendingVideoHandoff } from './handoffStore';
import {
  clampFloat, clampInt, createDemoLoopedStressClip, createDemoThreeClips, hasVideoFeature, isAbort, NONE_OPTION,
  suggestVideoJobName, VIDEO_RANDOM_HOLDOUT_GUARD_FEATURE, videoFeatureState,
  type ClipEntry, type PartialUploadRecovery, type ReasonFilter, type RuntimeChoice, type ScanModelMeta, type SplitFilter, type VideoStep,
} from './helpers';
import { createReviewAndEvalState, type WorkflowToken } from './reviewGateState';

export type { ClipEntry };

const EMPTY_MODEL_META: ScanModelMeta = { modelId: null, modelName: null, modelClasses: [], compareModelId: null, compareModelName: null };

/** Creates the reactive controller owning all 4 steps of `#/datasets/label/video` with strict resource and epoch isolation. */
export function createVideoActiveLearningState() {
  let alive = true, workflowGen = 0, scanGen = 0, clipSeq = 0, clipResetSeq = 0, uploadSeq = 0;
  let scanAbort: AbortController | null = null, uploadAbort: AbortController | null = null;
  let scanTimer: ReturnType<typeof setInterval> | null = null, classesEditedByUser = false;
  const clipLoadAborts = new Map<string, AbortController>();

  const captureToken = (): WorkflowToken => ({ gen: workflowGen, epoch: hub.epoch, api: hub.api });
  const isCurrent = (tok: WorkflowToken): boolean => alive && tok.gen === workflowGen && tok.epoch === hub.epoch;

  const engine = new BrowserEngine(), webgpu = hasWebGpu();
  const step = signal<VideoStep>('footage'), handoffNote = signal<string | null>(null);

  // Server resources & capability confirmation
  const system = new Resource((s) => hub.api.system(s)), saw501 = signal(false);
  effect(() => { void hub.epoch; void hub.back; saw501.set(false); });
  const noLabel = computed(() => labelUnavailable(system.data) || saw501.get());
  const models = modelsResource(), datasets = new Resource((s) => hub.api.datasets(s));
  const labelJobs = new Resource<LabelJob[] | undefined>(
    (s) => (noLabel.get() ? Promise.resolve(undefined) : hub.api.labelJobs(s).catch((e) => {
      if (isNotImplemented(e)) saw501.set(true);
      throw e;
    })),
  );
  const unsupported = computed(() => noLabel.get() || labelUnavailable(system.data, labelJobs.error));
  const videoFeatureStatus = computed(() => (unsupported.get() ? 'unsupported' : videoFeatureState(system.data, hub.features)));
  const videoSplitsUnsupported = computed(() => !unsupported.get() && videoFeatureStatus.get() === 'unsupported');
  const videoSplitsConfirmed = computed(() => !unsupported.get() && videoFeatureStatus.get() === 'confirmed');
  const videoSplitsPending = computed(() => !unsupported.get() && videoFeatureStatus.get() === 'pending');
  const hasRandomHoldoutGuard = computed(() => videoSplitsConfirmed.get() && hasVideoFeature(system.data, hub.features, VIDEO_RANDOM_HOLDOUT_GUARD_FEATURE));

  const probedWasm = signal<boolean | null>(null);
  const servedHere = computed(() => hub.api.mock || servedBy(hub.serverUrl));
  const wasmFromServer = computed(() => wasmFromSystem(system.data, servedHere.get()) ?? (hub.api.mock ? null : wasmFromFeatures(hub.features, servedHere.get())));
  effect(() => {
    if (hub.mode === 'connecting' || hub.api.mock || wasmFromServer.get() !== null || (servedHere.get() && system.loading)) return;
    let active = true;
    void probeWasm().then((v) => { if (active && alive) probedWasm.set(v); });
    return () => { active = false; };
  });
  const wasmSupported = computed(() => (wasmFromServer.get() ?? (hub.api.mock ? false : probedWasm.get())) === true);
  const wasmDisabledReason = computed(() => (wasmSupported.get() ? null : NO_WASM));

  // Step 1: Footage & Scan setup
  const clips = signal<ClipEntry[]>([]), dragging = signal(false);
  const primaryModelId = signal(''), compareModelId = signal(NONE_OPTION), runtime = signal<RuntimeChoice>('server');
  const reviewBudget = signal(DEFAULT_REVIEW_BUDGET), maxSamples = signal(DEFAULT_SAMPLING_CONFIG.maxSamples);
  const guardGapSec = signal(DEFAULT_SAMPLING_CONFIG.guardGapSec), dedupDhashDistance = signal(DEFAULT_DHASH_THRESHOLD), dedupLocalLuma = signal(true);
  const scanning = signal(false), scanProgress = signal<ScanProgress | null>(null), scanElapsedMs = signal(0);
  const scanError = signal<unknown>(null), scanCancelled = signal(false), scanResult = signal<ScanVideoResult | null>(null);
  const scanModelMeta = signal<ScanModelMeta>({ ...EMPTY_MODEL_META }), previewUrls = signal<Map<string, string>>(new Map());

  const readyClips = computed(() => clips.get().filter((c) => c.source !== null && !c.loading && !c.error));
  const hasSyntheticClips = computed(() => clips.get().some((c) => c.syntheticKind !== 'none'));
  const hasLoopedStressClip = computed(() => clips.get().some((c) => c.syntheticKind === 'looped_stress'));
  const primaryModel = computed<Model | null>(() => (models.data ?? []).find((m) => m.id === primaryModelId.get()) ?? null);
  const compareModel = computed<Model | null>(() => {
    const id = compareModelId.get();
    return id && id !== NONE_OPTION ? (models.data ?? []).find((m) => m.id === id) ?? null : null;
  });
  const compareClassWarning = computed<string | null>(() => {
    const primary = primaryModel.get(), compare = compareModel.get();
    if (!primary || !compare || primary.id === compare.id || countSharedClassNames(primary.classes, compare.classes) > 0) return null;
    return `Comparison model "${compare.name}" shares no class names with "${primary.name}". Every detection from "${compare.name}" will count as a disagreement.`;
  });

  // Step 2: Review queue & upload
  const clipFilter = signal(''), reasonFilter = signal<ReasonFilter>('all'), splitFilter = signal<SplitFilter>('all');
  const excludedIds = signal<Set<string>>(new Set()), uploadMode = signal<'new' | 'existing'>('new');
  const uploadJobName = signal(''), uploadClasses = signal<string[]>([]), uploadClassDraft = signal('');
  const uploadInstructions = signal(''), uploadExistingJobId = signal('');
  const uploading = signal(false), uploadProgress = signal<UploadProgress | null>(null), uploadError = signal<unknown>(null);
  const uploadConflict = signal<ReservedTestUploadConflictError | null>(null);
  const uploadPartial = signal<PartialUploadRecovery | null>(null), uploadResult = signal<UploadVideoSelectionResult | null>(null);

  const includedHardFrames = computed<SelectedVideoFrame[]>(() => {
    const res = scanResult.get(), ex = excludedIds.get();
    return res ? res.selectedFrames.filter((f) => !ex.has(f.candidate.id)) : [];
  });
  const availableScanClips = computed<string[]>(() => {
    const res = scanResult.get();
    if (!res) return [];
    return [...new Set([...res.selectedFrames, ...res.representativeFrames].map((f) => f.candidate.clip).filter(Boolean))];
  });
  const filteredHardFrames = computed<SelectedVideoFrame[]>(() => {
    const res = scanResult.get(), cf = clipFilter.get(), rf = reasonFilter.get(), sf = splitFilter.get();
    return res ? res.selectedFrames.filter((f) => (!cf || f.candidate.clip === cf) && (rf === 'all' || f.candidate.reasons.includes(rf)) && (sf === 'all' || f.candidate.splitHint === sf)) : [];
  });
  const filteredRepresentativeFrames = computed<SelectedVideoFrame[]>(() => {
    const res = scanResult.get(), cf = clipFilter.get(), rf = reasonFilter.get(), sf = splitFilter.get();
    if (!res || (rf !== 'all' && rf !== 'representative_holdout') || (sf !== 'all' && sf !== 'test')) return [];
    return cf ? res.representativeFrames.filter((f) => f.candidate.clip === cf) : res.representativeFrames;
  });
  const uploadTargetClasses = computed<readonly string[] | null>(() =>
    uploadMode.get() === 'new'
      ? addClasses(uploadClasses.get(), uploadClassDraft.get(), CLASSES_MAX)
      : ((labelJobs.data ?? []).find((j) => j.id === uploadExistingJobId.get().trim())?.classes ?? null),
  );
  const uploadClassCheck = computed<UploadClassMappingResult | null>(() => {
    const res = scanResult.get(), target = uploadTargetClasses.get();
    if (!res || !target?.length) return null;
    const sel = includedHardFrames.get(), rep = res.representativeFrames;
    return sel.length || rep.length ? resolveUploadClassMapping(sel, rep, scanModelMeta.get().modelClasses, target) : null;
  });

  const step34 = createReviewAndEvalState({
    step, models, datasets, labelJobs, videoSplitsConfirmed, hasRandomHoldoutGuard, isAlive: () => alive, captureToken, isCurrent,
  });

  // Default selection seeding
  function seedModelsDefaults(list: readonly Model[] | undefined): void {
    if (!list?.length) return;
    if (!primaryModelId.peek() || !list.some((m) => m.id === primaryModelId.peek())) {
      const chosen = list[0]!;
      primaryModelId.set(chosen.id);
      if (!classesEditedByUser) uploadClasses.set([...chosen.classes]);
    }
    if (!step34.fineTuneBaseModelId.peek() || !list.some((m) => m.id === step34.fineTuneBaseModelId.peek())) {
      const preferred = list.find((m) => m.id === primaryModelId.peek()) ?? list[0]!;
      step34.fineTuneBaseModelId.set(preferred.id); step34.fineTuneImgsz.set(preferred.imgsz);
    }
  }
  function seedLabelJobsDefault(list: readonly LabelJob[] | undefined): void {
    if (list?.length && (!uploadExistingJobId.peek() || !list.some((j) => j.id === uploadExistingJobId.peek()))) uploadExistingJobId.set(list[0]!.id);
  }
  function seedEvalDefaults(modelList: readonly Model[] | undefined, dsList: readonly { id: string; classes: readonly string[] }[] | undefined): void {
    let ds = dsList?.find((d) => d.id === step34.evalDatasetId.peek());
    if (!modelList?.length) {
      if (dsList?.length && !ds && !models.loading) step34.evalDatasetId.set(step34.exportedDataset.peek()?.id ?? dsList[0]!.id);
      return;
    }
    if (!dsList?.length && datasets.loading) return;
    let before = modelList.find((m) => m.id === step34.evalBeforeModelId.peek());
    const primary = before ? undefined : modelList.find((m) => m.id === primaryModelId.peek());
    const matchingModel = (classes: readonly string[], excludeId?: string) => modelList.find((m) => m.id !== excludeId && classesMatchExactOrder(classes, m.classes));

    if (dsList?.length && !ds) {
      const exported = step34.exportedDataset.peek(), preferred = before ?? primary;
      ds = (exported && dsList.find((d) => d.id === exported.id))
        ?? (preferred && dsList.find((d) => classesMatchExactOrder(d.classes, preferred.classes)));
      if (!ds && !before) {
        for (const cand of dsList) { before = matchingModel(cand.classes); if (before) { ds = cand; break; } }
      }
      if (!ds) { ds = dsList[0]!; before ??= primary ?? modelList[0]!; }
      step34.evalDatasetId.set(ds.id);
    }
    if (!before && ds && (!primary || !classesMatchExactOrder(ds.classes, primary.classes))) before = matchingModel(ds.classes);
    before ??= primary ?? modelList[0]!;
    if (step34.evalBeforeModelId.peek() !== before.id) { step34.evalBeforeModelId.set(before.id); step34.evalImgsz.set(before.imgsz); }
    if (!modelList.some((m) => m.id === step34.evalAfterModelId.peek())) {
      step34.evalAfterModelId.set(((ds && matchingModel(ds.classes, before.id)) ?? matchingModel(before.classes, before.id) ?? before).id);
    }
  }

  // Reactive synchronization effects
  effect(() => { if (!wasmSupported.get() && untrack(() => runtime.get()) !== 'server') runtime.set('server'); });
  effect(() => {
    const list = models.data, dsList = datasets.data;
    void datasets.loading; void models.loading;
    untrack(() => { seedModelsDefaults(list); seedEvalDefaults(list, dsList); });
  });
  effect(() => {
    const m = primaryModel.get();
    if (!m) return;
    untrack(() => {
      if (!classesEditedByUser) uploadClasses.set([...m.classes]);
      if (compareModelId.peek() === m.id) compareModelId.set(NONE_OPTION);
      if (!step34.fineTuneBaseModelId.peek()) { step34.fineTuneBaseModelId.set(m.id); step34.fineTuneImgsz.set(m.imgsz); }
    });
  });
  effect(() => { const list = labelJobs.data; if (list?.length) untrack(() => seedLabelJobsDefault(list)); });

  let lastQueryJob: string | null = null;
  const applyQueryJob = () => {
    if (router.route.name !== 'label-video') return;
    const qJob = router.route.query.get('job')?.trim() || null;
    if (qJob) { lastQueryJob = qJob; step34.activeJobId.set(qJob); step.set('finetune'); }
  };
  effect(() => {
    if (router.route.name !== 'label-video') return;
    const qJob = router.route.query.get('job')?.trim() || null;
    if (qJob && qJob !== lastQueryJob) untrack(applyQueryJob);
  });

  let lastEpoch = hub.epoch, hadConnection = hub.mode !== 'connecting';
  effect(() => {
    const ep = hub.epoch, mode = hub.mode;
    if (ep === lastEpoch) { if (mode !== 'connecting') hadConnection = true; return; }
    const initialConnect = !hadConnection && mode !== 'connecting';
    lastEpoch = ep; if (mode !== 'connecting') hadConnection = true;
    untrack(() => { resetServerBoundState(); if (initialConnect) applyQueryJob(); });
  });

  // Resource cleanup helpers
  const revokePreviewUrls = () => {
    const map = previewUrls.peek();
    if (map.size) { for (const url of map.values()) URL.revokeObjectURL(url); previewUrls.set(new Map()); }
  };
  const disposeClipSources = (list: readonly ClipEntry[]) => { for (const c of list) { try { c.source?.dispose(); } catch { /* ignore */ } } };
  const abortAllClipLoads = () => { for (const ctrl of clipLoadAborts.values()) ctrl.abort(); clipLoadAborts.clear(); };
  const clearScanTimer = () => { if (scanTimer !== null) { clearInterval(scanTimer); scanTimer = null; } };
  const resetQueue = () => {
    excludedIds.set(new Set()); clipFilter.set(''); reasonFilter.set('all'); splitFilter.set('all');
    uploadConflict.set(null); uploadPartial.set(null); uploadError.set(null); uploadResult.set(null);
  };
  function resetServerBoundState(): void {
    workflowGen++; scanGen++; uploadSeq++;
    scanAbort?.abort(); scanAbort = null; uploadAbort?.abort(); uploadAbort = null;
    clearScanTimer(); revokePreviewUrls();
    scanning.set(false); scanProgress.set(null); scanElapsedMs.set(0); scanError.set(null); scanCancelled.set(false);
    scanResult.set(null); scanModelMeta.set({ ...EMPTY_MODEL_META });
    primaryModelId.set(''); compareModelId.set(NONE_OPTION); uploadExistingJobId.set('');
    uploading.set(false); uploadProgress.set(null); resetQueue(); step34.resetAllStep34();
  }

  // Step 1 actions
  async function addFiles(files: readonly File[]): Promise<void> {
    if (!files.length) return;
    const seq = clipResetSeq, used = new Set(clips.peek().map((c) => c.clip));
    const placeholders: ClipEntry[] = files.map((file) => ({
      id: `clip_${++clipSeq}`, clip: uniqueClipName(file.name || 'video.mp4', used),
      durationMs: 0, width: 0, height: 0, fps: null, role: 'auto', source: null, file, loading: true, error: null, syntheticKind: 'none',
    }));
    clips.set([...clips.peek(), ...placeholders]);
    await Promise.all(placeholders.map(async (item) => {
      const ctrl = new AbortController();
      clipLoadAborts.set(item.id, ctrl);
      const stillOwned = () => alive && seq === clipResetSeq && !ctrl.signal.aborted && clips.peek().some((c) => c.id === item.id);
      try {
        const stepSec = await probeVideoFrameStep(item.file!);
        if (!stillOwned()) return;
        const fps = stepSec && stepSec > 0 ? Math.round((1 / stepSec) * 10) / 10 : undefined;
        const source = await createHtmlVideoFrameSource(item.file!, item.clip, { fps, role: item.role, signal: ctrl.signal });
        if (!stillOwned()) return source.dispose();
        clips.set(clips.peek().map((c) => (c.id === item.id
          ? { ...c, durationMs: source.durationMs, width: source.width, height: source.height, fps: source.fps ?? null, source, loading: false, error: null }
          : c)));
      } catch (err) {
        if (!stillOwned() || isAbort(err)) return;
        const msg = err instanceof Error ? err.message : `Could not decode "${item.clip}".`;
        clips.set(clips.peek().map((c) => (c.id === item.id ? { ...c, loading: false, error: msg } : c)));
      } finally { if (clipLoadAborts.get(item.id) === ctrl) clipLoadAborts.delete(item.id); }
    }));
  }

  function clearClips(): void { clipResetSeq++; abortAllClipLoads(); disposeClipSources(clips.peek()); clips.set([]); }
  function removeClip(id: string): void {
    clipLoadAborts.get(id)?.abort(); clipLoadAborts.delete(id);
    const cur = clips.peek(), target = cur.find((c) => c.id === id);
    if (target) { try { target.source?.dispose(); } catch { /* ignore */ } }
    clips.set(cur.filter((c) => c.id !== id));
  }
  const setClipRole = (id: string, role: ClipRole) => clips.set(clips.peek().map((c) => (c.id === id ? { ...c, role } : c)));

  function loadDemoClips(kind: 'three_clip_demo' | 'looped_stress'): void {
    clearClips(); handoffNote.set(null);
    const sources = kind === 'three_clip_demo' ? createDemoThreeClips() : [createDemoLoopedStressClip()];
    clips.set(sources.map((src) => ({
      id: `clip_${++clipSeq}`, clip: src.clip, durationMs: src.durationMs, width: src.width, height: src.height,
      fps: src.fps ?? null, role: src.role ?? 'auto', source: src, file: null, loading: false, error: null, syntheticKind: kind,
    })));
    if (kind === 'looped_stress' && maxSamples.peek() > 180) maxSamples.set(180);
  }

  function buildDetector(tok: WorkflowToken, model: Model, sig: AbortSignal): FrameDetector {
    const rt = runtime.peek();
    if (rt === 'server') return createServerFrameDetector(tok.api, model.id, { modelName: model.name, conf: 0.25, iou: 0.7 });
    return createWasmFrameDetector({ engine, modelId: model.id, modelName: model.name, backend: rt, download: () => tok.api.modelWeights(model.id, sig, 'f16'), conf: 0.25, iou: 0.7 });
  }

  async function startScan(): Promise<void> {
    const ready = readyClips.peek(), primary = primaryModel.peek();
    if (scanning.peek() || !ready.length || !primary) return;
    const tok = captureToken(), ctrl = new AbortController(), t0 = Date.now();
    scanAbort?.abort(); scanAbort = ctrl;
    scanning.set(true); scanError.set(null); scanCancelled.set(false); scanElapsedMs.set(0);
    scanProgress.set({ clipIndex: 0, clipName: ready[0]!.clip, processedSamples: 0, totalSamples: 0, candidatesFound: 0, phase: 'planning' });
    clearScanTimer();
    const myTimer = setInterval(() => { if (isCurrent(tok) && scanAbort === ctrl) scanElapsedMs.set(Date.now() - t0); }, 200);
    scanTimer = myTimer;
    try {
      const compare = compareModel.peek(), detector = buildDetector(tok, primary, ctrl.signal);
      const rawCmp = compare && compare.id !== primary.id ? buildDetector(tok, compare, ctrl.signal) : null;
      const compareDetector: FrameDetector | null = rawCmp && compare ? {
        modelId: rawCmp.modelId, modelName: rawCmp.modelName,
        detect: async (frame, sig) => alignCompareBoxesToPrimary(await rawCmp.detect(frame, sig), compare.classes, primary.classes),
        dispose: rawCmp.dispose ? () => rawCmp.dispose?.() : undefined,
      } : null;
      const wrappedSources: VideoFrameSource[] = ready.map((entry) => ({
        clip: entry.clip, durationMs: entry.durationMs, width: entry.width, height: entry.height,
        fps: entry.fps ?? undefined, role: entry.role, seekFrame: (ts, sig) => entry.source!.seekFrame(ts, sig), dispose: () => {},
      }));
      const budgetVal = clampInt(reviewBudget.peek(), 1, 500, DEFAULT_REVIEW_BUDGET);
      const maxSampVal = clampInt(maxSamples.peek(), 4, 2000, DEFAULT_SAMPLING_CONFIG.maxSamples);
      const gapVal = clampFloat(guardGapSec.peek(), 0, 300, DEFAULT_SAMPLING_CONFIG.guardGapSec);
      const dhashVal = clampInt(dedupDhashDistance.peek(), 0, 24, DEFAULT_DHASH_THRESHOLD);
      const localLumaVal = dedupLocalLuma.peek();

      const res = await scanVideoClips({
        sources: wrappedSources, detector, compareDetector,
        createTracker: runtime.peek() !== 'server' ? () => engine.createTracker({ highThresh: 0.25 }) : undefined,
        samplingConfig: { maxSamples: maxSampVal, guardGapSec: gapVal },
        selectionOptions: { budget: budgetVal, guardGapSec: gapVal, minDhashDistance: dhashVal, useLocalLumaCheck: localLumaVal },
        signal: ctrl.signal,
        onProgress: (p) => { if (isCurrent(tok) && scanAbort === ctrl) scanProgress.set(p); },
      });
      if (!isCurrent(tok) || scanAbort !== ctrl) return;
      scanElapsedMs.set(res.elapsedMs);
      if (res.cancelled) return void scanCancelled.set(true);

      revokePreviewUrls(); scanGen++; uploadSeq++; uploadAbort?.abort(); uploadAbort = null;
      uploading.set(false); uploadProgress.set(null);
      const urls = new Map<string, string>();
      if (typeof URL !== 'undefined' && typeof URL.createObjectURL === 'function') {
        for (const f of [...res.selectedFrames, ...res.representativeFrames]) urls.set(f.candidate.id, URL.createObjectURL(f.blob));
      }
      previewUrls.set(urls); scanResult.set(res);
      scanModelMeta.set({
        modelId: primary.id, modelName: primary.name, modelClasses: [...primary.classes],
        compareModelId: compareDetector ? compare!.id : null, compareModelName: compareDetector ? compare!.name : null,
      });
      resetQueue();
      if (!uploadJobName.peek().trim()) uploadJobName.set(suggestVideoJobName(ready[0]?.clip));
      if (!classesEditedByUser) uploadClasses.set([...primary.classes]);
      step34.exportGuardGapSec.set(gapVal); step34.exportDedupDhash.set(dhashVal); step34.exportDedupLocalLuma.set(localLumaVal);
      step.set('queue');
    } catch (err) {
      if (!isCurrent(tok) || scanAbort !== ctrl) return;
      if (isAbort(err)) scanCancelled.set(true); else scanError.set(err);
    } finally {
      if (scanTimer === myTimer) clearScanTimer();
      if (scanAbort === ctrl) { scanAbort = null; if (alive) scanning.set(false); }
    }
  }

  const cancelScan = () => scanAbort?.abort();

  // Step 2 actions
  function toggleFrameIncluded(candidateId: string): void {
    const next = new Set(excludedIds.peek());
    if (next.has(candidateId)) next.delete(candidateId); else next.add(candidateId);
    excludedIds.set(next);
  }
  const includeAllHardFrames = () => excludedIds.set(new Set());
  const excludeAllHardFrames = () => { const res = scanResult.peek(); if (res) excludedIds.set(new Set(res.selectedFrames.map((f) => f.candidate.id))); };
  const setUploadClasses = (next: string[]) => { classesEditedByUser = true; uploadClasses.set(next); };
  const attachJobToStep3 = (job: LabelJob) => { step34.activeJobId.set(job.id); step34.exportDatasetName.set(job.name); step34.refreshJobPreview(); };

  async function executeUpload(opts: {
    mode: 'new' | 'existing'; existingId: string; selectedFrames: readonly SelectedVideoFrame[];
    representativeFrames: readonly SelectedVideoFrame[]; priorPartial: PartialUploadRecovery | null;
  }): Promise<void> {
    const classes = addClasses(uploadClasses.peek(), uploadClassDraft.peek(), CLASSES_MAX);
    const tok = captureToken(), myScanGen = opts.priorPartial ? opts.priorPartial.scanGen : scanGen;
    const meta = opts.priorPartial ? opts.priorPartial.modelMeta : scanModelMeta.peek(), myUpload = ++uploadSeq;
    uploadAbort?.abort(); const ctrl = new AbortController(); uploadAbort = ctrl;
    const isActiveUpload = () => isCurrent(tok) && myUpload === uploadSeq && myScanGen === scanGen;

    uploading.set(true); uploadProgress.set(null); uploadError.set(null); uploadConflict.set(null); uploadResult.set(null);
    if (!opts.priorPartial) uploadPartial.set(null);

    try {
      const targetClasses = opts.mode === 'existing' ? (await tok.api.labelJob(opts.existingId, ctrl.signal)).classes : classes;
      if (!isActiveUpload() || uploadAbort !== ctrl) return;
      const mapped = resolveUploadClassMapping(opts.selectedFrames, opts.representativeFrames, meta.modelClasses, targetClasses);
      if (!mapped.ok) {
        if (opts.priorPartial) uploadPartial.set({ ...opts.priorPartial, cause: new Error(mapped.error) });
        else uploadError.set(new Error(mapped.error));
        return;
      }
      const uploaded = await uploadVideoSelectionToJob(tok.api, {
        ...(opts.mode === 'existing' ? { existingJobId: opts.existingId } : { jobName: uploadJobName.peek().trim(), classes, instructions: uploadInstructions.peek().trim() }),
        selectedFrames: mapped.selectedFrames, representativeFrames: mapped.representativeFrames,
        modelId: meta.modelId, modelName: meta.modelName, compareModelId: meta.compareModelId, compareModelName: meta.compareModelName,
        allowSkippedTest: false, signal: ctrl.signal, onProgress: (p) => { if (isActiveUpload()) uploadProgress.set(p); },
      });
      if (!isActiveUpload()) return;
      const prior = opts.priorPartial;
      const mergedResult: UploadVideoSelectionResult = prior
        ? { ...uploaded, added: { job: uploaded.job, added: [...prior.added, ...uploaded.added.added], skipped: [...prior.skipped, ...uploaded.added.skipped] } }
        : uploaded;
      uploadPartial.set(null); uploadResult.set(mergedResult); attachJobToStep3(mergedResult.job);
      toast.success('Frames uploaded to Labeling', `${mergedResult.added.added.length} added to ${mergedResult.job.name}`);
    } catch (err) {
      if (!isActiveUpload() || isAbort(err)) return;
      if (err instanceof UploadIncomplete) {
        const prior = opts.priorPartial;
        const combinedAdded = [...(prior?.added ?? []), ...err.added.added], combinedSkipped = [...(prior?.skipped ?? []), ...err.added.skipped];
        const part = partitionIncompleteUpload(opts.selectedFrames, opts.representativeFrames, err.unsent, err.added.skipped);
        const remCount = part.remainingRepresentativeFrames.length + part.remainingSelectedFrames.length, savedJob = err.added.job;
        const combinedPayload = { job: savedJob, added: combinedAdded, skipped: combinedSkipped };
        void labelJobs.refresh();
        if (part.skippedTestFrames.length > 0) {
          uploadPartial.set(null);
          uploadConflict.set(new ReservedTestUploadConflictError(
            reservedTestConflictMessage(part.skippedTestFrames, `Reserved test holdout conflict during partial upload (${remCount} unsent)`),
            part.skippedTestFrames, combinedPayload, savedJob,
          ));
          return;
        }
        attachJobToStep3(savedJob); uploadMode.set('existing'); uploadExistingJobId.set(savedJob.id);
        if (remCount === 0) {
          uploadPartial.set(null);
          uploadResult.set({ job: savedJob, added: combinedPayload, uploadedFiles: combinedAdded.map((im) => im.file), skippedTestFrames: [], testUploadConflict: null, warnings: [] });
        } else {
          uploadPartial.set({
            scanGen: myScanGen, modelMeta: meta, job: savedJob, added: combinedAdded, skipped: combinedSkipped,
            remainingRepresentativeFrames: part.remainingRepresentativeFrames, remainingSelectedFrames: part.remainingSelectedFrames,
            unsentCount: remCount, cause: err.cause,
          });
        }
      } else if (err instanceof ReservedTestUploadConflictError) {
        uploadPartial.set(null); uploadConflict.set(err); void labelJobs.refresh();
      } else if (opts.priorPartial) {
        uploadPartial.set({ ...opts.priorPartial, cause: err });
      } else {
        if (opts.mode === 'new') void labelJobs.refresh();
        uploadError.set(err);
      }
    } finally {
      if (uploadAbort === ctrl) uploadAbort = null;
      if (myUpload === uploadSeq && alive) uploading.set(false);
    }
  }

  async function uploadToLabeling(): Promise<void> {
    if (uploading.peek() || !videoSplitsConfirmed.get() || uploadPartial.peek()) return;
    const res = scanResult.peek(), selectedFrames = includedHardFrames.peek(), representativeFrames = res?.representativeFrames ?? [];
    if (!res || (!selectedFrames.length && !representativeFrames.length)) return;
    const mode = uploadMode.peek(), classes = addClasses(uploadClasses.peek(), uploadClassDraft.peek(), CLASSES_MAX), existingId = uploadExistingJobId.peek().trim();
    if ((mode === 'new' && (!uploadJobName.peek().trim() || !classes.length)) || (mode === 'existing' && !existingId)) return;
    await executeUpload({ mode, existingId, selectedFrames, representativeFrames, priorPartial: null });
  }

  async function resumePartialUpload(): Promise<void> {
    const partial = uploadPartial.peek();
    if (!partial || uploading.peek() || !videoSplitsConfirmed.get()) return;
    if (partial.scanGen !== scanGen) return void uploadPartial.set(null);
    await executeUpload({
      mode: 'existing', existingId: partial.job.id,
      selectedFrames: partial.remainingSelectedFrames, representativeFrames: partial.remainingRepresentativeFrames, priorPartial: partial,
    });
  }

  const dismissPartialUpload = () => { if (!uploading.peek()) uploadPartial.set(null); };

  function resetAll(): void {
    clearClips(); handoffNote.set(null); classesEditedByUser = false;
    uploadJobName.set(''); uploadClasses.set([]); uploadClassDraft.set(''); uploadInstructions.set('');
    resetServerBoundState();
    seedModelsDefaults(models.data); seedLabelJobsDefault(labelJobs.data); seedEvalDefaults(models.data, datasets.data);
    step.set('footage');
  }

  const handoff = consumePendingVideoHandoff();
  if (handoff) {
    if (handoff.modelId) { primaryModelId.set(handoff.modelId); step34.fineTuneBaseModelId.set(handoff.modelId); step34.evalBeforeModelId.set(handoff.modelId); }
    handoffNote.set(`Loaded "${handoff.file.name}" from Playground.`);
    void addFiles([handoff.file]);
  }

  onCleanup(() => {
    alive = false; workflowGen++; uploadSeq++;
    abortAllClipLoads(); scanAbort?.abort(); uploadAbort?.abort(); clearScanTimer();
    step34.disposeStep34(); disposeClipSources(clips.peek()); revokePreviewUrls(); engine.dispose();
  });

  return {
    step, handoffNote, system, models, datasets, labelJobs,
    unsupported, videoSplitsUnsupported, videoSplitsConfirmed, videoSplitsPending, hasRandomHoldoutGuard,
    webgpu, wasmSupported, wasmDisabledReason,
    clips, readyClips, hasSyntheticClips, hasLoopedStressClip, dragging,
    primaryModelId, compareModelId, primaryModel, compareModel, compareClassWarning, runtime,
    reviewBudget, maxSamples, guardGapSec, dedupDhashDistance, dedupLocalLuma,
    scanning, scanProgress, scanElapsedMs, scanError, scanCancelled, scanResult, previewUrls,
    addFiles, clearClips, removeClip, setClipRole, loadDemoClips, startScan, cancelScan,
    clipFilter, availableScanClips, reasonFilter, splitFilter, excludedIds, includedHardFrames, filteredHardFrames, filteredRepresentativeFrames,
    uploadMode, uploadJobName, uploadClasses, uploadClassDraft, uploadInstructions, uploadExistingJobId,
    uploadClassCheck, uploading, uploadProgress, uploadError, uploadConflict, uploadPartial, uploadResult,
    toggleFrameIncluded, includeAllHardFrames, excludeAllHardFrames, setUploadClasses, uploadToLabeling,
    resumePartialUpload, dismissPartialUpload,
    ...step34, resetAll,
  };
}

export type VideoWorkflowState = ReturnType<typeof createVideoActiveLearningState>;
