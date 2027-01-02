// Reactive fw state controller for all 4 steps of Video Active Learning (#/datasets/label/video).
import { computed, effect, onCleanup, signal, untrack, type Signal } from 'fw';
import type { Api } from '$lib/api/client';
import { hub } from '$lib/api/index';
import { detectorsResource, modelsChanged } from '$lib/api/models';
import { Resource } from '$lib/api/resource';
import { runsChanged } from '$lib/api/runs';
import type { Dataset, Device, LabelImage, LabelJob, LabelSplitStrategy, LabelSplitSummary, Model, Run, Split, TrainConfig } from '$lib/api/types';
import { UploadIncomplete, type UploadProgress } from '$lib/api/upload';
import { BrowserEngine, hasWebGpu, NO_WASM } from '$lib/inference/browser';
import { CLASSES_MAX } from '$lib/label';
import { router } from '$lib/router';
import { addClasses } from '$lib/ui/ClassChips';
import { toast } from '$lib/ui/toast';
import { DEFAULT_DHASH_THRESHOLD } from '$lib/video/dhash';
import {
  buildFineTuneTrainConfig, buildVideoDatasetRequest, evaluateBeforeAfterModels, exportReviewedVideoDataset,
  forEachLabelImagePage, partitionIncompleteUpload, reservedTestConflictMessage, ReservedTestUploadConflictError,
  startConfirmedFineTune, UnreviewedTestHoldoutError, uploadVideoSelectionToJob, waitForTrainingRun,
  type EvaluateBeforeAfterResult, type UploadVideoSelectionResult,
} from '$lib/video/handoff';
import { DEFAULT_REVIEW_BUDGET } from '$lib/video/ranking';
import { DEFAULT_SAMPLING_CONFIG, type ClipRole } from '$lib/video/sampling';
import {
  createHtmlVideoFrameSource, createServerFrameDetector, createWasmFrameDetector, scanVideoClips, uniqueClipName,
  type FrameDetector, type ScanProgress, type ScanVideoResult, type SelectedVideoFrame, type VideoFrameSource,
} from '$lib/video/scanner';
import { datasetsChanged } from '../datasets/changes';
import { probeVideoFrameStep } from '../playground/media';
import { useLabelJobs, useSystem, useWasmProbe } from '../routeUi';
import {
  alignCompareBoxesToPrimary, clampFloat, clampInt, classesMatchExactOrder, consumePendingVideoHandoff,
  countSharedClassNames, createDemoLoopedStressClip, createDemoThreeClips, formatClassListPreview, hasVideoFeature,
  isAbort, NONE_OPTION, resolveUploadClassMapping, suggestVideoJobName, VIDEO_RANDOM_HOLDOUT_GUARD_FEATURE,
  videoFeatureState, type ClipEntry, type EvalResultContext, type LaunchedRunContext, type PartialUploadRecovery,
  type ReasonFilter, type RuntimeChoice, type ScanModelMeta, type SplitFilter, type UploadClassMappingResult, type VideoStep,
} from './helpers';

export type { ClipEntry };
interface WorkflowToken { readonly gen: number; readonly epoch: number; readonly api: Api; }
const EMPTY_MODEL_META: ScanModelMeta = { modelId: null, modelName: null, modelClasses: [], compareModelId: null, compareModelName: null };
const isImageReviewed = (im: LabelImage): boolean => Boolean(im.reviewed && im.status === 'labeled');
const PREVIEW_DEBOUNCE_MS = 160;
const TERMINAL_STATUS = new Set<Run['status']>(['completed', 'failed', 'stopped']);

/** Creates the reactive controller owning all 4 steps of `#/datasets/label/video` with strict resource and epoch isolation. */
export function createVideoActiveLearningState() {
  let alive = true, workflowGen = 0, scanGen = 0, clipSeq = 0, clipResetSeq = 0, uploadSeq = 0;
  let runLaunchSeq = 0, stopSeq = 0, exportSeq = 0, lastJobKey = '', lastPreviewStaticKey = '';
  let lastJobEffectEpoch = hub.epoch, lastPreviewEffectEpoch = hub.epoch;
  let scanAbort: AbortController | null = null, uploadAbort: AbortController | null = null;
  let scanTimer: ReturnType<typeof setInterval> | null = null, previewTimer: ReturnType<typeof setTimeout> | null = null, classesEditedByUser = false;
  const clipLoadAborts = new Map<string, AbortController>();

  const captureToken = (): WorkflowToken => ({ gen: workflowGen, epoch: hub.epoch, api: hub.api });
  const isCurrent = (tok: WorkflowToken): boolean => alive && tok.gen === workflowGen && tok.epoch === hub.epoch;
  function requestSlot(error: Signal<unknown>, loading?: Signal<boolean>) {
    let owner: AbortController | null = null;
    const abort = () => { owner?.abort(); owner = null; };
    function start(tok: WorkflowToken) {
      abort(); const ctrl = new AbortController(); owner = ctrl; loading?.set(true); error.set(null);
      const finish = () => { if (owner !== ctrl) return; owner = null; if (loading && alive) loading.set(false); };
      return { signal: ctrl.signal, current: () => isCurrent(tok) && owner === ctrl, finish, cancel: () => { ctrl.abort(); finish(); } };
    }
    return { start, abort };
  }

  const engine = new BrowserEngine(), webgpu = hasWebGpu();
  const step = signal<VideoStep>('footage'), handoffNote = signal<string | null>(null);
  const system = useSystem(), { jobs: labelJobs, unsupported } = useLabelJobs(system);
  const models = detectorsResource(), datasets = new Resource((s) => hub.api.datasets(s));
  const videoFeatureStatus = computed(() => (unsupported.get() ? 'unsupported' : videoFeatureState(system.data, hub.features)));
  const videoSplitsUnsupported = computed(() => !unsupported.get() && videoFeatureStatus.get() === 'unsupported');
  const videoSplitsConfirmed = computed(() => !unsupported.get() && videoFeatureStatus.get() === 'confirmed');
  const videoSplitsPending = computed(() => !unsupported.get() && videoFeatureStatus.get() === 'pending');
  const hasRandomHoldoutGuard = computed(() => videoSplitsConfirmed.get() && hasVideoFeature(system.data, hub.features, VIDEO_RANDOM_HOLDOUT_GUARD_FEATURE));
  const { probed: probedWasm, fromServer: wasmFromServer } = useWasmProbe(system);
  const wasmSupported = computed(() => (wasmFromServer.get() ?? (hub.api.mock ? false : probedWasm.get())) === true);
  const wasmDisabledReason = computed(() => (wasmSupported.get() ? null : NO_WASM));

  // Step 1 signals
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
  const compareModel = computed<Model | null>(() => { const id = compareModelId.get(); return id && id !== NONE_OPTION ? (models.data ?? []).find((m) => m.id === id) ?? null : null; });
  const compareClassWarning = computed<string | null>(() => {
    const primary = primaryModel.get(), compare = compareModel.get();
    if (!primary || !compare || primary.id === compare.id || countSharedClassNames(primary.classes, compare.classes) > 0) return null;
    return `Comparison model "${compare.name}" shares no class names with "${primary.name}". Every detection from "${compare.name}" will count as a disagreement.`;
  });

  // Step 2 signals
  const clipFilter = signal(''), reasonFilter = signal<ReasonFilter>('all'), splitFilter = signal<SplitFilter>('all');
  const excludedIds = signal<Set<string>>(new Set()), uploadMode = signal<'new' | 'existing'>('new');
  const uploadJobName = signal(''), uploadClasses = signal<string[]>([]), uploadClassDraft = signal('');
  const uploadInstructions = signal(''), uploadExistingJobId = signal('');
  const uploading = signal(false), uploadProgress = signal<UploadProgress | null>(null), uploadError = signal<unknown>(null);
  const uploadConflict = signal<ReservedTestUploadConflictError | null>(null);
  const uploadPartial = signal<PartialUploadRecovery | null>(null), uploadResult = signal<UploadVideoSelectionResult | null>(null);

  const includedHardFrames = computed<SelectedVideoFrame[]>(() => { const res = scanResult.get(), ex = excludedIds.get(); return res ? res.selectedFrames.filter((f) => !ex.has(f.candidate.id)) : []; });
  const availableScanClips = computed<string[]>(() => { const res = scanResult.get(); return res ? [...new Set([...res.selectedFrames, ...res.representativeFrames].map((f) => f.candidate.clip).filter(Boolean))] : []; });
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
    uploadMode.get() === 'new' ? addClasses(uploadClasses.get(), uploadClassDraft.get(), CLASSES_MAX)
      : ((labelJobs.data ?? []).find((j) => j.id === uploadExistingJobId.get().trim())?.classes ?? null));
  const uploadClassCheck = computed<UploadClassMappingResult | null>(() => {
    const res = scanResult.get(), target = uploadTargetClasses.get();
    if (!res || !target?.length) return null;
    const sel = includedHardFrames.get(), rep = res.representativeFrames;
    return sel.length || rep.length ? resolveUploadClassMapping(sel, rep, scanModelMeta.get().modelClasses, target) : null;
  });

  // Step 3 & Step 4 signals
  const activeJobId = signal(''), jobRefreshTick = signal(0), activeJob = signal<LabelJob | null>(null);
  const jobLoading = signal(false), jobError = signal<unknown>(null);
  const unreviewedTotal = signal(0), unreviewedTestImages = signal<LabelImage[]>([]), reservedTestTotal = signal(0);
  const splitPreview = signal<LabelSplitSummary | null>(null), previewLoading = signal(false), previewError = signal<unknown>(null);
  const exportDatasetName = signal(''), exportSplitStrategy = signal<LabelSplitStrategy>('temporal_blocks');
  const exportValFraction = signal<'0.1' | '0.2' | '0.3'>('0.2'), exportGuardGapSec = signal(15);
  const exportDedupDhash = signal(DEFAULT_DHASH_THRESHOLD), exportDedupLocalLuma = signal(true);
  const exportReviewedOnly = signal(true), allowRandomDiscardHoldout = signal(false);
  const exporting = signal(false), exportError = signal<unknown>(null);
  const exportedDataset = signal<Dataset | null>(null), exportedForJobId = signal<string | null>(null);
  const fineTuneRunName = signal(''), fineTuneBaseModelId = signal(''), fineTuneEpochs = signal(20);
  const fineTuneBatch = signal(16), fineTuneImgsz = signal(640), fineTuneLr0 = signal(0.001), fineTuneDevice = signal<Device>('auto');
  const confirmFineTuneOpen = signal(false), pendingTrainConfig = signal<TrainConfig | null>(null);
  const pendingLaunchContext = signal<LaunchedRunContext | null>(null), startingRun = signal(false);
  const startRunError = signal<unknown>(null), activeRun = signal<Run | null>(null);
  const launchedRunContext = signal<LaunchedRunContext | null>(null), runWatchError = signal<unknown>(null), stoppingRunId = signal<string | null>(null);
  const evalDatasetId = signal(''), evalBeforeModelId = signal(''), evalAfterModelId = signal('');
  const evalSplit = signal<'auto' | Split>('auto'), evalImgsz = signal(640), evalConf = signal(0.001), evalIou = signal(0.7);
  const evaluating = signal(false), evalError = signal<unknown>(null);
  const evalResult = signal<EvaluateBeforeAfterResult | null>(null), evalResultContext = signal<EvalResultContext | null>(null);

  const stoppingRun = computed(() => Boolean(activeRun.get()?.id && stoppingRunId.get() === activeRun.get()?.id));
  const fineTuneBaseModel = computed<Model | null>(() => (models.data ?? []).find((m) => m.id === fineTuneBaseModelId.get()) ?? null);
  const activeExportedDataset = computed<Dataset | null>(() => { const ds = exportedDataset.get(), jobId = activeJobId.get().trim(); return ds && jobId && exportedForJobId.get() === jobId ? ds : null; });
  const fineTuneClassMismatch = computed<string | null>(() => {
    const ds = activeExportedDataset.get(), base = fineTuneBaseModel.get();
    if (!ds || !base || classesMatchExactOrder(ds.classes, base.classes)) return null;
    return `Exported dataset classes ${formatClassListPreview(ds.classes)} do not match base checkpoint "${base.name}" classes ${formatClassListPreview(base.classes)} in exact order. Fine-tuning can adapt the detection head, but Step 4 /api/val requires matching class lists in identical order to score "${base.name}" on this dataset.`;
  });
  const randomDiscardsHoldout = computed(() => exportSplitStrategy.get() === 'random' && (reservedTestTotal.get() > 0 || !hasRandomHoldoutGuard.get()));
  const blockedByRandomHoldout = computed(() => randomDiscardsHoldout.get() && !allowRandomDiscardHoldout.get());
  const evalClassMismatch = computed<string | null>(() => {
    const ds = (datasets.data ?? []).find((d) => d.id === evalDatasetId.get().trim());
    const before = (models.data ?? []).find((m) => m.id === evalBeforeModelId.get().trim());
    const after = (models.data ?? []).find((m) => m.id === evalAfterModelId.get().trim());
    if (!ds) return null;
    const issues: string[] = [];
    if (before && !classesMatchExactOrder(ds.classes, before.classes)) issues.push(`before model "${before.name}" has ${formatClassListPreview(before.classes)}`);
    if (after && (!before || after.id !== before.id) && !classesMatchExactOrder(ds.classes, after.classes)) issues.push(`after model "${after.name}" has ${formatClassListPreview(after.classes)}`);
    return issues.length ? `Cannot run /api/val: dataset "${ds.name}" has classes ${formatClassListPreview(ds.classes)}, but ${issues.join(' and ')} (server requires identical class names in the same order).` : null;
  });

  const jobs = requestSlot(jobError, jobLoading), previews = requestSlot(previewError, previewLoading);
  const datasetExports = requestSlot(exportError, exporting), runWatches = requestSlot(runWatchError), evaluations = requestSlot(evalError, evaluating);
  const clearPreviewTimer = () => { if (previewTimer !== null) { clearTimeout(previewTimer); previewTimer = null; } };
  const clearJobCounts = () => { activeJob.set(null); unreviewedTotal.set(0); unreviewedTestImages.set([]); reservedTestTotal.set(0); };
  const clearExportedDataset = () => { exportedDataset.set(null); exportedForJobId.set(null); };
  const cancelFineTuneConfirmation = () => { confirmFineTuneOpen.set(false); pendingTrainConfig.set(null); pendingLaunchContext.set(null); };
  const canAutoPrefillEval = () => step.peek() !== 'eval' && !evaluating.peek() && !evalResult.peek() && !evalError.peek();
  function clearJobScopedState(): void {
    jobs.abort(); previews.abort(); datasetExports.abort(); clearPreviewTimer(); clearJobCounts();
    jobLoading.set(false); jobError.set(null); splitPreview.set(null); previewLoading.set(false); previewError.set(null);
    exportDatasetName.set(''); exportError.set(null); exporting.set(false); clearExportedDataset();
    fineTuneRunName.set(''); startRunError.set(null); allowRandomDiscardHoldout.set(false); cancelFineTuneConfirmation();
  }

  // Default selection seeding
  function seedModelsDefaults(list: readonly Model[] | undefined): void {
    if (!list?.length) return;
    if (!primaryModelId.peek() || !list.some((m) => m.id === primaryModelId.peek())) {
      const chosen = list[0]!; primaryModelId.set(chosen.id);
      if (!classesEditedByUser) uploadClasses.set([...chosen.classes]);
    }
    if (!fineTuneBaseModelId.peek() || !list.some((m) => m.id === fineTuneBaseModelId.peek())) {
      const preferred = list.find((m) => m.id === primaryModelId.peek()) ?? list[0]!;
      fineTuneBaseModelId.set(preferred.id); fineTuneImgsz.set(preferred.imgsz);
    }
  }
  function seedLabelJobsDefault(list: readonly LabelJob[] | undefined): void {
    if (list?.length && (!uploadExistingJobId.peek() || !list.some((j) => j.id === uploadExistingJobId.peek()))) uploadExistingJobId.set(list[0]!.id);
  }
  function seedEvalDefaults(modelList: readonly Model[] | undefined, dsList: readonly { id: string; classes: readonly string[] }[] | undefined): void {
    let ds = dsList?.find((d) => d.id === evalDatasetId.peek());
    if (!modelList?.length) { if (dsList?.length && !ds && !models.loading) evalDatasetId.set(activeExportedDataset.peek()?.id ?? dsList[0]!.id); return; }
    if (!dsList?.length && datasets.loading) return;
    let before = modelList.find((m) => m.id === evalBeforeModelId.peek());
    const primary = before ? undefined : modelList.find((m) => m.id === primaryModelId.peek());
    const matchModel = (classes: readonly string[], excludeId?: string) => modelList.find((m) => m.id !== excludeId && classesMatchExactOrder(classes, m.classes));
    if (dsList?.length && !ds) {
      const exported = activeExportedDataset.peek(), pref = before ?? primary;
      ds = (exported && dsList.find((d) => d.id === exported.id)) ?? (pref && dsList.find((d) => classesMatchExactOrder(d.classes, pref.classes)));
      if (!ds && !before) for (const cand of dsList) { before = matchModel(cand.classes); if (before) { ds = cand; break; } }
      if (!ds) { ds = dsList[0]!; before ??= primary ?? modelList[0]!; }
      evalDatasetId.set(ds.id);
    }
    if (!before && ds && (!primary || !classesMatchExactOrder(ds.classes, primary.classes))) before = matchModel(ds.classes);
    before ??= primary ?? modelList[0]!;
    if (evalBeforeModelId.peek() !== before.id) { evalBeforeModelId.set(before.id); evalImgsz.set(before.imgsz); }
    if (!modelList.some((m) => m.id === evalAfterModelId.peek())) evalAfterModelId.set(((ds && matchModel(ds.classes, before.id)) ?? matchModel(before.classes, before.id) ?? before).id);
  }

  // Reactive sync effects
  effect(() => { if (!wasmSupported.get() && untrack(() => runtime.get()) !== 'server') runtime.set('server'); });
  effect(() => { const list = models.data, dsList = datasets.data; void datasets.loading; void models.loading; untrack(() => { seedModelsDefaults(list); seedEvalDefaults(list, dsList); }); });
  effect(() => {
    const m = primaryModel.get(); if (!m) return;
    untrack(() => {
      if (!classesEditedByUser) uploadClasses.set([...m.classes]);
      if (compareModelId.peek() === m.id) compareModelId.set(NONE_OPTION);
      if (!fineTuneBaseModelId.peek()) { fineTuneBaseModelId.set(m.id); fineTuneImgsz.set(m.imgsz); }
    });
  });
  effect(() => { const list = labelJobs.data; if (list?.length) untrack(() => seedLabelJobsDefault(list)); });
  effect(() => { if (exportSplitStrategy.get() !== 'random' && untrack(() => allowRandomDiscardHoldout.get())) allowRandomDiscardHoldout.set(false); });

  let lastQueryJob: string | null = null;
  const applyQueryJob = () => {
    if (router.route.name !== 'label-video') return;
    const qJob = router.route.query.get('job')?.trim() || null;
    if (qJob) { lastQueryJob = qJob; activeJobId.set(qJob); step.set('finetune'); }
  };
  effect(() => { if (router.route.name === 'label-video') { const qJob = router.route.query.get('job')?.trim() || null; if (qJob && qJob !== lastQueryJob) untrack(applyQueryJob); } });

  let lastEpoch = hub.epoch, hadConnection = hub.mode !== 'connecting';
  effect(() => {
    const ep = hub.epoch, mode = hub.mode;
    if (ep === lastEpoch) { if (mode !== 'connecting') hadConnection = true; return; }
    const initialConnect = !hadConnection && mode !== 'connecting';
    lastEpoch = ep; lastJobEffectEpoch = ep; lastPreviewEffectEpoch = ep;
    if (mode !== 'connecting') hadConnection = true;
    untrack(() => { resetServerBoundState(); if (initialConnect) applyQueryJob(); });
  });

  // Step 3 effects: job loader & split preview loader
  effect(() => {
    const jobId = activeJobId.get().trim(), epoch = hub.epoch, confirmed = videoSplitsConfirmed.get();
    jobRefreshTick.get();
    if (epoch !== lastJobEffectEpoch) { lastJobEffectEpoch = epoch; if (jobId) untrack(() => { activeJobId.set(''); clearJobScopedState(); }); return; }
    const jobKey = `${epoch}:${jobId}`;
    if (jobKey !== lastJobKey) { lastJobKey = jobKey; untrack(clearJobScopedState); }
    if (!jobId || !confirmed) { untrack(() => { jobs.abort(); jobLoading.set(false); clearJobCounts(); jobError.set(null); clearExportedDataset(); }); return; }
    const tok = captureToken(), snapExportSeq = exportSeq, request = jobs.start(tok);
    const currentJob = () => request.current() && activeJobId.peek().trim() === jobId;
    void (async () => {
      try {
        const job = await tok.api.labelJob(jobId, request.signal);
        if (!currentJob()) return;
        activeJob.set(job);
        if (!exportDatasetName.peek().trim()) exportDatasetName.set(job.name);
        const unrevTest: LabelImage[] = []; let unrevCount = 0, reservedCount = 0;
        const ok = await forEachLabelImagePage(tok.api, jobId, (images) => {
          for (const im of images) {
            const isTest = im.provenance?.split_hint === 'test';
            if (isTest) reservedCount++;
            if (!isImageReviewed(im)) { unrevCount++; if (isTest) unrevTest.push(im); }
          }
        }, { signal: request.signal, shouldContinue: currentJob });
        if (!ok) return;
        unreviewedTotal.set(unrevCount); unreviewedTestImages.set(unrevTest); reservedTestTotal.set(reservedCount);
        if (job.dataset_id && snapExportSeq === exportSeq && (exportedForJobId.peek() !== jobId || exportedDataset.peek()?.id !== job.dataset_id)) {
          const known = datasets.data?.find((d) => d.id === job.dataset_id) ?? await tok.api.dataset(job.dataset_id, request.signal).catch(() => null);
          if (!currentJob() || snapExportSeq !== exportSeq) return;
          if (known && (exportedForJobId.peek() !== jobId || exportedDataset.peek()?.id !== known.id)) {
            exportedDataset.set(known); exportedForJobId.set(jobId);
            if (!fineTuneRunName.peek().trim()) fineTuneRunName.set(`${known.name}-ft`);
            if (!evalDatasetId.peek()) evalDatasetId.set(known.id);
          }
        }
      } catch (err) {
        if (!request.current() || isAbort(err)) return;
        jobError.set(err); clearJobCounts(); if (snapExportSeq === exportSeq) clearExportedDataset();
      } finally { request.finish(); }
    })();
    return request.cancel;
  });

  const splitOptions = (splitStrategy: LabelSplitStrategy) => ({
    splitStrategy, valFraction: Number(exportValFraction.get()), reviewedOnly: exportReviewedOnly.get(),
    guardGapSec: splitStrategy === 'temporal_blocks' ? clampFloat(exportGuardGapSec.get(), 0, 300, 15) : undefined,
    dedupDhashDistance: clampInt(exportDedupDhash.get(), 0, 64, DEFAULT_DHASH_THRESHOLD), dedupLocalLuma: exportDedupLocalLuma.get(),
  });
  effect(() => {
    const jobId = activeJobId.get().trim(), options = splitOptions(exportSplitStrategy.get()), tick = jobRefreshTick.get(), epoch = hub.epoch, confirmed = videoSplitsConfirmed.get();
    if (epoch !== lastPreviewEffectEpoch || !jobId || !confirmed) {
      lastPreviewEffectEpoch = epoch;
      untrack(() => { clearPreviewTimer(); previews.abort(); previewLoading.set(false); previewError.set(null); splitPreview.set(null); });
      return;
    }
    const { splitStrategy, valFraction, dedupLocalLuma, reviewedOnly } = options;
    const staticKey = `${epoch}:${jobId}:${tick}:${splitStrategy}:${valFraction}:${dedupLocalLuma}:${reviewedOnly}`, debounce = staticKey === lastPreviewStaticKey;
    lastPreviewStaticKey = staticKey;
    const tok = captureToken(); clearPreviewTimer();
    const request = previews.start(tok), req = buildVideoDatasetRequest(options);
    const runPreview = () => {
      previewTimer = null;
      void tok.api.previewLabelDataset(jobId, req, request.signal).then(
        (preview) => { if (request.current() && activeJobId.peek().trim() === jobId) splitPreview.set(preview); },
        (err) => { if (request.current() && !isAbort(err)) { previewError.set(err); splitPreview.set(null); } },
      ).finally(request.finish);
    };
    if (debounce) previewTimer = setTimeout(runPreview, PREVIEW_DEBOUNCE_MS); else runPreview();
    return () => { clearPreviewTimer(); request.cancel(); };
  });

  // Resource cleanup helpers
  const revokePreviewUrls = () => { const map = previewUrls.peek(); if (map.size) { for (const u of map.values()) URL.revokeObjectURL(u); previewUrls.set(new Map()); } };
  const disposeClipSources = (list: readonly ClipEntry[]) => { for (const c of list) { try { c.source?.dispose(); } catch { /* ignore */ } } };
  const abortAllClipLoads = () => { for (const ctrl of clipLoadAborts.values()) ctrl.abort(); clipLoadAborts.clear(); };
  const clearScanTimer = () => { if (scanTimer !== null) { clearInterval(scanTimer); scanTimer = null; } };
  const resetQueue = () => { excludedIds.set(new Set()); clipFilter.set(''); reasonFilter.set('all'); splitFilter.set('all'); uploadConflict.set(null); uploadPartial.set(null); uploadError.set(null); uploadResult.set(null); };
  function resetServerBoundState(): void {
    workflowGen++; scanGen++; uploadSeq++; runLaunchSeq++; stopSeq++; exportSeq++;
    scanAbort?.abort(); scanAbort = null; uploadAbort?.abort(); uploadAbort = null;
    clearScanTimer(); revokePreviewUrls(); clearJobScopedState(); runWatches.abort(); evaluations.abort();
    scanning.set(false); scanProgress.set(null); scanElapsedMs.set(0); scanError.set(null); scanCancelled.set(false);
    scanResult.set(null); scanModelMeta.set({ ...EMPTY_MODEL_META }); primaryModelId.set(''); compareModelId.set(NONE_OPTION); uploadExistingJobId.set('');
    uploading.set(false); uploadProgress.set(null); resetQueue();
    lastJobKey = ''; lastPreviewStaticKey = ''; activeJobId.set(''); fineTuneBaseModelId.set('');
    startingRun.set(false); activeRun.set(null); launchedRunContext.set(null); runWatchError.set(null); stoppingRunId.set(null);
    evalDatasetId.set(''); evalBeforeModelId.set(''); evalAfterModelId.set(''); evaluating.set(false); evalError.set(null); evalResult.set(null); evalResultContext.set(null);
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
      const ctrl = new AbortController(); clipLoadAborts.set(item.id, ctrl);
      const stillOwned = () => alive && seq === clipResetSeq && !ctrl.signal.aborted && clips.peek().some((c) => c.id === item.id);
      try {
        const stepSec = await probeVideoFrameStep(item.file!); if (!stillOwned()) return;
        const fps = stepSec && stepSec > 0 ? Math.round((1 / stepSec) * 10) / 10 : undefined;
        const source = await createHtmlVideoFrameSource(item.file!, item.clip, { fps, role: item.role, signal: ctrl.signal });
        if (!stillOwned()) return source.dispose();
        clips.set(clips.peek().map((c) => (c.id === item.id ? { ...c, durationMs: source.durationMs, width: source.width, height: source.height, fps: source.fps ?? null, source, loading: false, error: null } : c)));
      } catch (err) {
        if (!stillOwned() || isAbort(err)) return;
        clips.set(clips.peek().map((c) => (c.id === item.id ? { ...c, loading: false, error: err instanceof Error ? err.message : `Could not decode "${item.clip}".` } : c)));
      } finally { if (clipLoadAborts.get(item.id) === ctrl) clipLoadAborts.delete(item.id); }
    }));
  }
  const clearClips = () => { clipResetSeq++; abortAllClipLoads(); disposeClipSources(clips.peek()); clips.set([]); };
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
    clips.set(sources.map((src) => ({ id: `clip_${++clipSeq}`, clip: src.clip, durationMs: src.durationMs, width: src.width, height: src.height, fps: src.fps ?? null, role: src.role ?? 'auto', source: src, file: null, loading: false, error: null, syntheticKind: kind })));
    if (kind === 'looped_stress' && maxSamples.peek() > 180) maxSamples.set(180);
  }
  function buildDetector(tok: WorkflowToken, model: Model, sig: AbortSignal): FrameDetector {
    const rt = runtime.peek();
    return rt === 'server' ? createServerFrameDetector(tok.api, model.id, { modelName: model.name, conf: 0.25, iou: 0.7 })
      : createWasmFrameDetector({ engine, modelId: model.id, modelName: model.name, backend: rt, download: () => tok.api.modelWeights(model.id, sig, 'f16'), conf: 0.25, iou: 0.7 });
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
      const budgetVal = clampInt(reviewBudget.peek(), 1, 500, DEFAULT_REVIEW_BUDGET), maxSampVal = clampInt(maxSamples.peek(), 4, 2000, DEFAULT_SAMPLING_CONFIG.maxSamples);
      const gapVal = clampFloat(guardGapSec.peek(), 0, 300, DEFAULT_SAMPLING_CONFIG.guardGapSec), dhashVal = clampInt(dedupDhashDistance.peek(), 0, 24, DEFAULT_DHASH_THRESHOLD), localLumaVal = dedupLocalLuma.peek();
      const res = await scanVideoClips({
        sources: wrappedSources, detector, compareDetector,
        createTracker: runtime.peek() !== 'server' ? () => engine.createTracker({ highThresh: 0.25 }) : undefined,
        samplingConfig: { maxSamples: maxSampVal, guardGapSec: gapVal },
        selectionOptions: { budget: budgetVal, guardGapSec: gapVal, minDhashDistance: dhashVal, useLocalLumaCheck: localLumaVal },
        signal: ctrl.signal, onProgress: (p) => { if (isCurrent(tok) && scanAbort === ctrl) scanProgress.set(p); },
      });
      if (!isCurrent(tok) || scanAbort !== ctrl) return;
      scanElapsedMs.set(res.elapsedMs);
      if (res.cancelled) return void scanCancelled.set(true);
      revokePreviewUrls(); scanGen++; uploadSeq++; uploadAbort?.abort(); uploadAbort = null; uploading.set(false); uploadProgress.set(null);
      const urls = new Map<string, string>();
      if (typeof URL !== 'undefined' && typeof URL.createObjectURL === 'function') for (const f of [...res.selectedFrames, ...res.representativeFrames]) urls.set(f.candidate.id, URL.createObjectURL(f.blob));
      previewUrls.set(urls); scanResult.set(res);
      scanModelMeta.set({ modelId: primary.id, modelName: primary.name, modelClasses: [...primary.classes], compareModelId: compareDetector ? compare!.id : null, compareModelName: compareDetector ? compare!.name : null });
      resetQueue();
      if (!uploadJobName.peek().trim()) uploadJobName.set(suggestVideoJobName(ready[0]?.clip));
      if (!classesEditedByUser) uploadClasses.set([...primary.classes]);
      exportGuardGapSec.set(gapVal); exportDedupDhash.set(dhashVal); exportDedupLocalLuma.set(localLumaVal);
      step.set('queue');
    } catch (err) { if (isCurrent(tok) && scanAbort === ctrl) { if (isAbort(err)) scanCancelled.set(true); else scanError.set(err); } }
    finally { if (scanTimer === myTimer) clearScanTimer(); if (scanAbort === ctrl) { scanAbort = null; if (alive) scanning.set(false); } }
  }
  const cancelScan = () => scanAbort?.abort();

  // Step 2 actions
  const toggleFrameIncluded = (id: string) => { const next = new Set(excludedIds.peek()); if (next.has(id)) next.delete(id); else next.add(id); excludedIds.set(next); };
  const includeAllHardFrames = () => excludedIds.set(new Set());
  const excludeAllHardFrames = () => { const res = scanResult.peek(); if (res) excludedIds.set(new Set(res.selectedFrames.map((f) => f.candidate.id))); };
  const setUploadClasses = (next: string[]) => { classesEditedByUser = true; uploadClasses.set(next); };
  const refreshJobPreview = () => { jobRefreshTick.set(jobRefreshTick.peek() + 1); void labelJobs.refresh(); };
  const attachJobToStep3 = (job: LabelJob) => { activeJobId.set(job.id); exportDatasetName.set(job.name); refreshJobPreview(); };

  async function executeUpload(opts: { mode: 'new' | 'existing'; existingId: string; selectedFrames: readonly SelectedVideoFrame[]; representativeFrames: readonly SelectedVideoFrame[]; priorPartial: PartialUploadRecovery | null }): Promise<void> {
    const classes = addClasses(uploadClasses.peek(), uploadClassDraft.peek(), CLASSES_MAX), tok = captureToken();
    const myScanGen = opts.priorPartial ? opts.priorPartial.scanGen : scanGen, meta = opts.priorPartial ? opts.priorPartial.modelMeta : scanModelMeta.peek(), myUpload = ++uploadSeq;
    uploadAbort?.abort(); const ctrl = new AbortController(); uploadAbort = ctrl;
    const isActiveUpload = () => isCurrent(tok) && myUpload === uploadSeq && myScanGen === scanGen;
    uploading.set(true); uploadProgress.set(null); uploadError.set(null); uploadConflict.set(null); uploadResult.set(null);
    if (!opts.priorPartial) uploadPartial.set(null);
    try {
      const targetClasses = opts.mode === 'existing' ? (await tok.api.labelJob(opts.existingId, ctrl.signal)).classes : classes;
      if (!isActiveUpload() || uploadAbort !== ctrl) return;
      const mapped = resolveUploadClassMapping(opts.selectedFrames, opts.representativeFrames, meta.modelClasses, targetClasses);
      if (!mapped.ok) { if (opts.priorPartial) uploadPartial.set({ ...opts.priorPartial, cause: new Error(mapped.error) }); else uploadError.set(new Error(mapped.error)); return; }
      const uploaded = await uploadVideoSelectionToJob(tok.api, {
        ...(opts.mode === 'existing' ? { existingJobId: opts.existingId } : { jobName: uploadJobName.peek().trim(), classes, instructions: uploadInstructions.peek().trim() }),
        selectedFrames: mapped.selectedFrames, representativeFrames: mapped.representativeFrames,
        modelId: meta.modelId, modelName: meta.modelName, compareModelId: meta.compareModelId, compareModelName: meta.compareModelName,
        allowSkippedTest: false, signal: ctrl.signal, onProgress: (p) => { if (isActiveUpload()) uploadProgress.set(p); },
      });
      if (!isActiveUpload()) return;
      const prior = opts.priorPartial;
      const mergedResult: UploadVideoSelectionResult = prior ? { ...uploaded, added: { job: uploaded.job, added: [...prior.added, ...uploaded.added.added], skipped: [...prior.skipped, ...uploaded.added.skipped] } } : uploaded;
      uploadPartial.set(null); uploadResult.set(mergedResult); attachJobToStep3(mergedResult.job);
      toast.success('Frames uploaded to Labeling', `${mergedResult.added.added.length} added to ${mergedResult.job.name}`);
    } catch (err) {
      if (!isActiveUpload() || isAbort(err)) return;
      if (err instanceof UploadIncomplete) {
        const prior = opts.priorPartial, combinedAdded = [...(prior?.added ?? []), ...err.added.added], combinedSkipped = [...(prior?.skipped ?? []), ...err.added.skipped];
        const part = partitionIncompleteUpload(opts.selectedFrames, opts.representativeFrames, err.unsent, err.added.skipped);
        const remCount = part.remainingRepresentativeFrames.length + part.remainingSelectedFrames.length, savedJob = err.added.job;
        const combinedPayload = { job: savedJob, added: combinedAdded, skipped: combinedSkipped };
        void labelJobs.refresh();
        if (part.skippedTestFrames.length > 0) {
          uploadPartial.set(null);
          uploadConflict.set(new ReservedTestUploadConflictError(reservedTestConflictMessage(part.skippedTestFrames, `Reserved test holdout conflict during partial upload (${remCount} unsent)`), part.skippedTestFrames, combinedPayload, savedJob));
          return;
        }
        attachJobToStep3(savedJob); uploadMode.set('existing'); uploadExistingJobId.set(savedJob.id);
        if (remCount === 0) {
          uploadPartial.set(null);
          uploadResult.set({ job: savedJob, added: combinedPayload, uploadedFiles: combinedAdded.map((im) => im.file), skippedTestFrames: [], testUploadConflict: null, warnings: [] });
        } else {
          uploadPartial.set({ scanGen: myScanGen, modelMeta: meta, job: savedJob, added: combinedAdded, skipped: combinedSkipped, remainingRepresentativeFrames: part.remainingRepresentativeFrames, remainingSelectedFrames: part.remainingSelectedFrames, unsentCount: remCount, cause: err.cause });
        }
      } else if (err instanceof ReservedTestUploadConflictError) { uploadPartial.set(null); uploadConflict.set(err); void labelJobs.refresh(); }
      else if (opts.priorPartial) uploadPartial.set({ ...opts.priorPartial, cause: err });
      else { if (opts.mode === 'new') void labelJobs.refresh(); uploadError.set(err); }
    } finally { if (uploadAbort === ctrl) uploadAbort = null; if (myUpload === uploadSeq && alive) uploading.set(false); }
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
    await executeUpload({ mode: 'existing', existingId: partial.job.id, selectedFrames: partial.remainingSelectedFrames, representativeFrames: partial.remainingRepresentativeFrames, priorPartial: partial });
  }
  const dismissPartialUpload = () => { if (!uploading.peek()) uploadPartial.set(null); };

  // Step 3 & Step 4 actions
  async function exportReviewedDataset(): Promise<void> {
    if (exporting.peek() || !videoSplitsConfirmed.get()) return;
    if (blockedByRandomHoldout.peek()) return void exportError.set(new Error('Confirm retiring the untouched test holdout or switch back to Temporal blocks before exporting.'));
    const jobId = activeJobId.peek().trim(); if (!jobId) return;
    const tok = captureToken(), request = datasetExports.start(tok), currentJob = () => request.current() && activeJobId.peek().trim() === jobId;
    try {
      const strategy = exportSplitStrategy.peek();
      if (strategy === 'random' && !allowRandomDiscardHoldout.peek()) {
        let liveReserved = 0;
        const ok = await forEachLabelImagePage(tok.api, jobId, (images) => { for (const im of images) if (im.provenance?.split_hint === 'test') liveReserved++; }, { signal: request.signal, shouldContinue: currentJob });
        if (!ok) return;
        reservedTestTotal.set(liveReserved);
        if (liveReserved > 0) return void exportError.set(new Error(`Cannot export with Random split: this job has ${liveReserved} reserved untouched test ${liveReserved === 1 ? 'frame' : 'frames'}. Confirm retiring the untouched test holdout or switch back to Temporal blocks.`));
      }
      const out = await exportReviewedVideoDataset(tok.api, jobId, buildVideoDatasetRequest({ name: exportDatasetName.peek().trim() || undefined, ...untrack(() => splitOptions(strategy)), refuseDiscardingTestHoldout: strategy === 'random' && !allowRandomDiscardHoldout.peek() }), request.signal);
      if (!currentJob()) return;
      exportSeq++; exportedDataset.set(out.dataset); exportedForJobId.set(jobId); splitPreview.set(out.preview); fineTuneRunName.set(`${out.dataset.name}-ft`);
      if (canAutoPrefillEval()) evalDatasetId.set(out.dataset.id);
      datasetsChanged(); void datasets.refresh();
      toast.success('Reviewed dataset exported', `${out.dataset.name} (${out.preview.train_images} train · ${out.preview.val_images} val · ${out.preview.test_images} test)`);
    } catch (err) {
      if (!request.current() || isAbort(err)) return;
      if (err instanceof UnreviewedTestHoldoutError) unreviewedTestImages.set([...err.unreviewedTestImages]);
      else if (err instanceof Error && /random split would discard the test holdout/i.test(err.message)) refreshJobPreview();
      exportError.set(err);
    } finally { request.finish(); }
  }
  function requestFineTuneConfirmation(): void {
    const ds = activeExportedDataset.peek(), base = fineTuneBaseModel.peek(), jobId = activeJobId.peek().trim();
    if (!ds || !base || !jobId) return;
    const name = fineTuneRunName.peek().trim() || `${ds.name}-ft`; fineTuneRunName.set(name); startRunError.set(null);
    const cfg = buildFineTuneTrainConfig({ name, datasetId: ds.id, baseModel: base, epochs: clampInt(fineTuneEpochs.peek(), 1, 500, 20), batch: clampInt(fineTuneBatch.peek(), 1, 256, 16), imgsz: clampInt(fineTuneImgsz.peek(), 32, 2048, base.imgsz), lr0: clampFloat(fineTuneLr0.peek(), 1e-6, 1, 0.001), device: fineTuneDevice.peek() });
    pendingTrainConfig.set(cfg);
    pendingLaunchContext.set({ jobId, datasetId: ds.id, datasetName: ds.name, datasetSplits: { ...ds.splits }, baseModelId: base.id, baseModelName: base.name, baseModelArch: base.arch, imgsz: cfg.imgsz });
    confirmFineTuneOpen.set(true);
  }
  function watchTrainingRun(runId: string, launchCtx: LaunchedRunContext, tok: WorkflowToken): void {
    const request = runWatches.start(tok);
    void waitForTrainingRun(tok.api, runId, { signal: request.signal, pollIntervalMs: 400, onUpdate: (r) => { if (request.current()) activeRun.set(r); } }).then((finalRun) => {
      if (!request.current()) return;
      request.finish(); runWatchError.set(null); activeRun.set(finalRun); runsChanged();
      if (finalRun.status === 'completed') {
        modelsChanged(); void models.refresh();
        if (canAutoPrefillEval()) { if (finalRun.model_id) evalAfterModelId.set(finalRun.model_id); evalBeforeModelId.set(launchCtx.baseModelId); evalDatasetId.set(launchCtx.datasetId); evalImgsz.set(launchCtx.imgsz); }
      }
    }, (err) => { if (request.current() && !isAbort(err)) { request.finish(); runWatchError.set(err); } });
  }
  const retryRunWatch = () => { const cur = activeRun.peek(), ctx = launchedRunContext.peek(); if (cur && ctx) { if (TERMINAL_STATUS.has(cur.status)) runWatchError.set(null); else watchTrainingRun(cur.id, ctx, captureToken()); } };
  async function confirmAndStartFineTune(): Promise<void> {
    const cfg = pendingTrainConfig.peek(), launchCtx = pendingLaunchContext.peek();
    if (!cfg || !launchCtx || startingRun.peek()) return;
    const tok = captureToken(), launchId = ++runLaunchSeq;
    cancelFineTuneConfirmation(); startingRun.set(true); startRunError.set(null);
    try {
      const run = await startConfirmedFineTune(tok.api, cfg, true);
      if (!isCurrent(tok) || launchId !== runLaunchSeq) return;
      stoppingRunId.set(null); activeRun.set(run); launchedRunContext.set(launchCtx); runsChanged();
      toast.success('Fine-tuning run started', run.name); watchTrainingRun(run.id, launchCtx, tok);
    } catch (err) { if (isCurrent(tok) && launchId === runLaunchSeq) startRunError.set(err); }
    finally { if (launchId === runLaunchSeq && alive) startingRun.set(false); }
  }
  function openRunEvaluation(): void {
    evaluations.abort(); evaluating.set(false);
    const ctx = launchedRunContext.peek(), run = activeRun.peek();
    if (ctx) { evalDatasetId.set(ctx.datasetId); evalBeforeModelId.set(ctx.baseModelId); evalImgsz.set(ctx.imgsz); }
    if (run?.model_id) evalAfterModelId.set(run.model_id);
    evalResult.set(null); evalResultContext.set(null); evalError.set(null); step.set('eval');
  }
  async function stopActiveRun(): Promise<void> {
    const cur = activeRun.peek(); if (!cur || stoppingRunId.peek() === cur.id) return;
    const tok = captureToken(), targetRunId = cur.id, myStop = ++stopSeq; stoppingRunId.set(targetRunId);
    try { const updated = await tok.api.stopRun(targetRunId); if (isCurrent(tok) && activeRun.peek()?.id === targetRunId) activeRun.set(updated); }
    catch (err) { if (isCurrent(tok) && activeRun.peek()?.id === targetRunId) runWatchError.set(err); }
    finally { if (myStop === stopSeq && alive) stoppingRunId.set(null); }
  }
  async function runEvaluation(): Promise<void> {
    const dsId = evalDatasetId.peek().trim(), beforeId = evalBeforeModelId.peek().trim(), afterId = evalAfterModelId.peek().trim();
    if (!dsId || !beforeId || !afterId || evaluating.peek()) return;
    const classIssue = evalClassMismatch.peek(); if (classIssue) return void evalError.set(new Error(classIssue));
    const tok = captureToken(), request = evaluations.start(tok);
    try {
      const splitChoice = evalSplit.peek();
      const res = await evaluateBeforeAfterModels(tok.api, {
        datasetId: dsId, beforeModelId: beforeId, afterModelId: afterId, split: splitChoice === 'auto' ? undefined : splitChoice,
        imgsz: clampInt(evalImgsz.peek(), 32, 2048, 640), conf: clampFloat(evalConf.peek(), 0.0001, 0.99, 0.001), iou: clampFloat(evalIou.peek(), 0.05, 0.99, 0.7), signal: request.signal,
      });
      if (!request.current()) return;
      const dsObj = datasets.data?.find((d) => d.id === dsId);
      evalResult.set(res);
      evalResultContext.set({ datasetId: dsId, datasetName: res.beforeReport.dataset_name || dsObj?.name || dsId, beforeModelId: res.beforeSnapshot.modelId, beforeModelName: res.beforeSnapshot.modelName, afterModelId: res.afterSnapshot.modelId, afterModelName: res.afterSnapshot.modelName });
    } catch (err) { if (request.current() && !isAbort(err)) evalError.set(err); } finally { request.finish(); }
  }
  function resetAll(): void {
    clearClips(); handoffNote.set(null); classesEditedByUser = false;
    uploadJobName.set(''); uploadClasses.set([]); uploadClassDraft.set(''); uploadInstructions.set('');
    resetServerBoundState(); seedModelsDefaults(models.data); seedLabelJobsDefault(labelJobs.data); seedEvalDefaults(models.data, datasets.data); step.set('footage');
  }

  const handoff = consumePendingVideoHandoff();
  if (handoff) {
    if (handoff.modelId) { primaryModelId.set(handoff.modelId); fineTuneBaseModelId.set(handoff.modelId); evalBeforeModelId.set(handoff.modelId); }
    handoffNote.set(`Loaded "${handoff.file.name}" from Playground.`); void addFiles([handoff.file]);
  }
  onCleanup(() => {
    alive = false; workflowGen++; uploadSeq++;
    abortAllClipLoads(); scanAbort?.abort(); uploadAbort?.abort(); clearScanTimer(); clearPreviewTimer();
    jobs.abort(); previews.abort(); datasetExports.abort(); runWatches.abort(); evaluations.abort();
    disposeClipSources(clips.peek()); revokePreviewUrls(); engine.dispose();
  });

  return {
    step, handoffNote, system, models, datasets, labelJobs, unsupported, videoSplitsUnsupported, videoSplitsConfirmed, videoSplitsPending, hasRandomHoldoutGuard,
    webgpu, wasmSupported, wasmDisabledReason, clips, readyClips, hasSyntheticClips, hasLoopedStressClip, dragging,
    primaryModelId, compareModelId, primaryModel, compareModel, compareClassWarning, runtime,
    reviewBudget, maxSamples, guardGapSec, dedupDhashDistance, dedupLocalLuma, scanning, scanProgress, scanElapsedMs, scanError, scanCancelled, scanResult, previewUrls,
    addFiles, clearClips, removeClip, setClipRole, loadDemoClips, startScan, cancelScan,
    clipFilter, availableScanClips, reasonFilter, splitFilter, excludedIds, includedHardFrames, filteredHardFrames, filteredRepresentativeFrames,
    uploadMode, uploadJobName, uploadClasses, uploadClassDraft, uploadInstructions, uploadExistingJobId,
    uploadClassCheck, uploading, uploadProgress, uploadError, uploadConflict, uploadPartial, uploadResult,
    toggleFrameIncluded, includeAllHardFrames, excludeAllHardFrames, setUploadClasses, uploadToLabeling, resumePartialUpload, dismissPartialUpload,
    activeJobId, activeJob, jobLoading, jobError, unreviewedTotal, unreviewedTestImages, reservedTestTotal,
    splitPreview, previewLoading, previewError, exportDatasetName, exportSplitStrategy, exportValFraction, exportGuardGapSec, exportDedupDhash,
    exportDedupLocalLuma, exportReviewedOnly, allowRandomDiscardHoldout, randomDiscardsHoldout, blockedByRandomHoldout,
    exporting, exportError, exportedDataset: activeExportedDataset, exportedForJobId, fineTuneClassMismatch,
    fineTuneRunName, fineTuneBaseModelId, fineTuneBaseModel, fineTuneEpochs, fineTuneBatch, fineTuneImgsz, fineTuneLr0, fineTuneDevice,
    confirmFineTuneOpen, pendingTrainConfig, pendingLaunchContext, startingRun, startRunError, activeRun, launchedRunContext, runWatchError, stoppingRun,
    refreshJobPreview, exportReviewedDataset, requestFineTuneConfirmation, cancelFineTuneConfirmation, confirmAndStartFineTune, retryRunWatch, openRunEvaluation, stopActiveRun,
    evalDatasetId, evalBeforeModelId, evalAfterModelId, evalSplit, evalImgsz, evalConf, evalIou, evalClassMismatch, evaluating, evalError, evalResult, evalResultContext, runEvaluation,
    resetAll,
  };
}
export type VideoWorkflowState = ReturnType<typeof createVideoActiveLearningState>;
