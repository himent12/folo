// Step 3 (review gate, split preview, reviewed export, confirmed fine-tuning) and Step 4 (matched before/after eval) reactive controller.
import { computed, effect, signal, untrack, type Signal } from 'fw';
import type { Api } from '$lib/api/client';
import { hub } from '$lib/api/index';
import { modelsChanged } from '$lib/api/models';
import type { Resource } from '$lib/api/resource';
import { runsChanged } from '$lib/api/runs';
import type {
  Dataset, Device, LabelImage, LabelJob, LabelSplitStrategy, LabelSplitSummary, Model, Run, Split, TrainConfig,
} from '$lib/api/types';
import { toast } from '$lib/ui/toast';
import { DEFAULT_DHASH_THRESHOLD } from '$lib/video/dhash';
import {
  buildFineTuneTrainConfig, buildVideoDatasetRequest, evaluateBeforeAfterModels, exportReviewedVideoDataset,
  startConfirmedFineTune, UnreviewedTestHoldoutError, waitForTrainingRun, type EvaluateBeforeAfterResult,
} from '$lib/video/handoff';
import { datasetsChanged } from '../datasets/changes';
import { classesMatchExactOrder, formatClassListPreview } from './classMap';
import {
  clampFloat, clampInt, isAbort, type EvalResultContext, type LaunchedRunContext, type VideoStep,
} from './helpers';

export interface WorkflowToken {
  readonly gen: number;
  readonly epoch: number;
  readonly api: Api;
}

export interface ReviewGateDeps {
  readonly step: Signal<VideoStep>;
  readonly models: Resource<Model[]>;
  readonly datasets: Resource<Dataset[]>;
  readonly labelJobs: Resource<LabelJob[] | undefined>;
  readonly videoSplitsConfirmed: { get(): boolean };
  readonly hasRandomHoldoutGuard: { get(): boolean };
  readonly isAlive: () => boolean;
  readonly captureToken: () => WorkflowToken;
  readonly isCurrent: (tok: WorkflowToken) => boolean;
}

const isImageReviewed = (im: LabelImage): boolean => Boolean(im.reviewed && im.status === 'labeled');
const PREVIEW_DEBOUNCE_MS = 160;

/** Creates the Step 3 and Step 4 reactive controller with strict job, generation, and connection isolation. */
export function createReviewAndEvalState(deps: ReviewGateDeps) {
  let jobAbort: AbortController | null = null;
  let previewAbort: AbortController | null = null;
  let previewTimer: ReturnType<typeof setTimeout> | null = null;
  let exportAbort: AbortController | null = null;
  let runWatchAbort: AbortController | null = null;
  let evalAbort: AbortController | null = null;
  let runLaunchSeq = 0;
  let stopSeq = 0;
  let exportSeq = 0;
  let lastJobKey = '';
  let lastPreviewStaticKey = '';
  let lastJobEffectEpoch = hub.epoch;
  let lastPreviewEffectEpoch = hub.epoch;

  // ---------- Step 3 signals ----------
  const activeJobId = signal<string>('');
  const jobRefreshTick = signal(0);
  const activeJob = signal<LabelJob | null>(null);
  const jobLoading = signal(false);
  const jobError = signal<unknown>(null);
  const unreviewedTotal = signal(0);
  const unreviewedTestImages = signal<LabelImage[]>([]);
  const reservedTestTotal = signal(0);
  const splitPreview = signal<LabelSplitSummary | null>(null);
  const previewLoading = signal(false);
  const previewError = signal<unknown>(null);

  const exportDatasetName = signal('');
  const exportSplitStrategy = signal<LabelSplitStrategy>('temporal_blocks');
  const exportValFraction = signal<'0.1' | '0.2' | '0.3'>('0.2');
  const exportGuardGapSec = signal<number>(15);
  const exportDedupDhash = signal<number>(DEFAULT_DHASH_THRESHOLD);
  const exportDedupLocalLuma = signal<boolean>(true);
  const exportReviewedOnly = signal<boolean>(true);
  const allowRandomDiscardHoldout = signal<boolean>(false);
  const exporting = signal(false);
  const exportError = signal<unknown>(null);
  const exportedDataset = signal<Dataset | null>(null);
  const exportedForJobId = signal<string | null>(null);

  const fineTuneRunName = signal('');
  const fineTuneBaseModelId = signal('');
  const fineTuneEpochs = signal<number>(20);
  const fineTuneBatch = signal<number>(16);
  const fineTuneImgsz = signal<number>(640);
  const fineTuneLr0 = signal<number>(0.001);
  const fineTuneDevice = signal<Device>('auto');
  const confirmFineTuneOpen = signal(false);
  const pendingTrainConfig = signal<TrainConfig | null>(null);
  const pendingLaunchContext = signal<LaunchedRunContext | null>(null);
  const startingRun = signal(false);
  const startRunError = signal<unknown>(null);
  const activeRun = signal<Run | null>(null);
  const launchedRunContext = signal<LaunchedRunContext | null>(null);
  const runWatchError = signal<unknown>(null);
  const stoppingRunId = signal<string | null>(null);

  const stoppingRun = computed(() => {
    const id = activeRun.get()?.id;
    return Boolean(id && stoppingRunId.get() === id);
  });
  const fineTuneBaseModel = computed<Model | null>(() => (deps.models.data ?? []).find((m) => m.id === fineTuneBaseModelId.get()) ?? null);
  const activeExportedDataset = computed<Dataset | null>(() => {
    const ds = exportedDataset.get();
    const jobId = activeJobId.get().trim();
    return ds && jobId && exportedForJobId.get() === jobId ? ds : null;
  });
  const fineTuneClassMismatch = computed<string | null>(() => {
    const ds = activeExportedDataset.get();
    const base = fineTuneBaseModel.get();
    if (!ds || !base || classesMatchExactOrder(ds.classes, base.classes)) return null;
    return `Exported dataset classes ${formatClassListPreview(ds.classes)} do not match base checkpoint "${base.name}" classes ${formatClassListPreview(base.classes)} in exact order. Fine-tuning can adapt the detection head, but Step 4 /api/val requires matching class lists in identical order to score "${base.name}" on this dataset.`;
  });
  const randomDiscardsHoldout = computed(() =>
    exportSplitStrategy.get() === 'random' && (reservedTestTotal.get() > 0 || !deps.hasRandomHoldoutGuard.get()),
  );
  const blockedByRandomHoldout = computed(() => randomDiscardsHoldout.get() && !allowRandomDiscardHoldout.get());

  // ---------- Step 4 signals ----------
  const evalDatasetId = signal('');
  const evalBeforeModelId = signal('');
  const evalAfterModelId = signal('');
  const evalSplit = signal<'auto' | Split>('auto');
  const evalImgsz = signal<number>(640);
  const evalConf = signal<number>(0.001);
  const evalIou = signal<number>(0.7);
  const evaluating = signal(false);
  const evalError = signal<unknown>(null);
  const evalResult = signal<EvaluateBeforeAfterResult | null>(null);
  const evalResultContext = signal<EvalResultContext | null>(null);

  const evalClassMismatch = computed<string | null>(() => {
    const ds = (deps.datasets.data ?? []).find((d) => d.id === evalDatasetId.get().trim());
    const before = (deps.models.data ?? []).find((m) => m.id === evalBeforeModelId.get().trim());
    const after = (deps.models.data ?? []).find((m) => m.id === evalAfterModelId.get().trim());
    if (!ds) return null;
    const issues: string[] = [];
    if (before && !classesMatchExactOrder(ds.classes, before.classes)) {
      issues.push(`before model "${before.name}" has ${formatClassListPreview(before.classes)}`);
    }
    if (after && (!before || after.id !== before.id) && !classesMatchExactOrder(ds.classes, after.classes)) {
      issues.push(`after model "${after.name}" has ${formatClassListPreview(after.classes)}`);
    }
    if (issues.length === 0) return null;
    return `Cannot run /api/val: dataset "${ds.name}" has classes ${formatClassListPreview(ds.classes)}, but ${issues.join(' and ')} (server requires identical class names in the same order).`;
  });

  function clearPreviewTimer(): void {
    if (previewTimer !== null) { clearTimeout(previewTimer); previewTimer = null; }
  }

  function clearJobScopedState(): void {
    jobAbort?.abort(); jobAbort = null;
    previewAbort?.abort(); previewAbort = null;
    exportAbort?.abort(); exportAbort = null;
    clearPreviewTimer();
    activeJob.set(null);
    jobLoading.set(false);
    jobError.set(null);
    unreviewedTotal.set(0);
    unreviewedTestImages.set([]);
    reservedTestTotal.set(0);
    splitPreview.set(null);
    previewLoading.set(false);
    previewError.set(null);
    exportDatasetName.set('');
    exportError.set(null);
    exporting.set(false);
    exportedDataset.set(null);
    exportedForJobId.set(null);
    fineTuneRunName.set('');
    startRunError.set(null);
    allowRandomDiscardHoldout.set(false);
    confirmFineTuneOpen.set(false);
    pendingTrainConfig.set(null);
    pendingLaunchContext.set(null);
  }

  // Switching back to Temporal blocks re-locks the Random holdout retirement acknowledgment.
  effect(() => {
    if (exportSplitStrategy.get() !== 'random' && untrack(() => allowRandomDiscardHoldout.get())) {
      allowRandomDiscardHoldout.set(false);
    }
  });

  // Effect A: Load active labeling job, full unreviewed + reserved-test counts, and job-scoped exported dataset.
  effect(() => {
    const jobId = activeJobId.get().trim();
    const tick = jobRefreshTick.get();
    const epoch = hub.epoch;
    const confirmed = deps.videoSplitsConfirmed.get();
    if (epoch !== lastJobEffectEpoch) {
      lastJobEffectEpoch = epoch;
      if (jobId) {
        untrack(() => { activeJobId.set(''); clearJobScopedState(); });
      }
      return;
    }
    const jobKey = `${epoch}:${jobId}`;

    if (jobKey !== lastJobKey) {
      lastJobKey = jobKey;
      untrack(() => clearJobScopedState());
    }

    if (!jobId || !confirmed) {
      untrack(() => {
        jobAbort?.abort(); jobAbort = null;
        jobLoading.set(false);
        activeJob.set(null);
        jobError.set(null);
        unreviewedTotal.set(0);
        unreviewedTestImages.set([]);
        reservedTestTotal.set(0);
        exportedDataset.set(null);
        exportedForJobId.set(null);
      });
      return;
    }

    void tick;
    const tok = deps.captureToken();
    const snapExportSeq = exportSeq;
    jobAbort?.abort();
    const ctrl = new AbortController();
    jobAbort = ctrl;
    untrack(() => {
      jobLoading.set(true);
      jobError.set(null);
    });

    void (async () => {
      try {
        const job = await tok.api.labelJob(jobId, ctrl.signal);
        if (!deps.isCurrent(tok) || jobAbort !== ctrl || activeJobId.peek().trim() !== jobId) return;
        activeJob.set(job);
        if (!exportDatasetName.peek().trim()) exportDatasetName.set(job.name);

        // Page all images once to obtain authoritative unreviewed count, unreviewed test frames,
        // and total reserved `split_hint: "test"` holdout count (including already-reviewed holdout frames).
        const unrevTest: LabelImage[] = [];
        let unrevCount = 0;
        let reservedCount = 0;
        let offset = 0;
        for (;;) {
          const page = await tok.api.labelImages(jobId, { offset, limit: 1000 }, ctrl.signal);
          if (!deps.isCurrent(tok) || jobAbort !== ctrl || activeJobId.peek().trim() !== jobId) return;
          for (const im of page.images) {
            const isTest = im.provenance?.split_hint === 'test';
            if (isTest) reservedCount++;
            if (!isImageReviewed(im)) {
              unrevCount++;
              if (isTest) unrevTest.push(im);
            }
          }
          offset += page.images.length;
          if (offset >= page.total || page.images.length === 0) break;
        }
        unreviewedTotal.set(unrevCount);
        unreviewedTestImages.set(unrevTest);
        reservedTestTotal.set(reservedCount);

        if (
          job.dataset_id
          && snapExportSeq === exportSeq
          && (exportedForJobId.peek() !== jobId || exportedDataset.peek()?.id !== job.dataset_id)
        ) {
          const known = deps.datasets.data?.find((d) => d.id === job.dataset_id)
            ?? await tok.api.dataset(job.dataset_id, ctrl.signal).catch(() => null);
          if (
            !deps.isCurrent(tok)
            || jobAbort !== ctrl
            || activeJobId.peek().trim() !== jobId
            || snapExportSeq !== exportSeq
          ) return;
          if (known && (exportedForJobId.peek() !== jobId || exportedDataset.peek()?.id !== known.id)) {
            exportedDataset.set(known);
            exportedForJobId.set(jobId);
            if (!fineTuneRunName.peek().trim()) fineTuneRunName.set(`${known.name}-ft`);
            if (!evalDatasetId.peek()) evalDatasetId.set(known.id);
          }
        }
      } catch (err) {
        if (!deps.isCurrent(tok) || jobAbort !== ctrl || isAbort(err)) return;
        jobError.set(err);
        activeJob.set(null);
        unreviewedTotal.set(0);
        unreviewedTestImages.set([]);
        reservedTestTotal.set(0);
        if (snapExportSeq === exportSeq) {
          exportedDataset.set(null);
          exportedForJobId.set(null);
        }
      } finally {
        if (jobAbort === ctrl) {
          jobAbort = null;
          if (deps.isAlive()) jobLoading.set(false);
        }
      }
    })();

    return () => {
      ctrl.abort();
      if (jobAbort === ctrl) {
        jobAbort = null;
        if (deps.isAlive()) jobLoading.set(false);
      }
    };
  });

  // Effect B: Split preview loader (debounced only when numeric fields change on the same job).
  effect(() => {
    const jobId = activeJobId.get().trim();
    const strategy = exportSplitStrategy.get();
    const valFrac = Number(exportValFraction.get());
    const gapSec = clampFloat(exportGuardGapSec.get(), 0, 300, 15);
    const dhashDist = clampInt(exportDedupDhash.get(), 0, 64, DEFAULT_DHASH_THRESHOLD);
    const localLuma = exportDedupLocalLuma.get();
    const reviewedOnly = exportReviewedOnly.get();
    const tick = jobRefreshTick.get();
    const epoch = hub.epoch;
    const confirmed = deps.videoSplitsConfirmed.get();
    if (epoch !== lastPreviewEffectEpoch) {
      lastPreviewEffectEpoch = epoch;
      untrack(() => {
        clearPreviewTimer();
        previewAbort?.abort(); previewAbort = null;
        previewLoading.set(false);
        previewError.set(null);
        splitPreview.set(null);
      });
      return;
    }

    if (!jobId || !confirmed) {
      untrack(() => {
        clearPreviewTimer();
        previewAbort?.abort(); previewAbort = null;
        previewLoading.set(false);
        previewError.set(null);
        splitPreview.set(null);
      });
      return;
    }

    const staticKey = `${epoch}:${jobId}:${tick}:${strategy}:${valFrac}:${localLuma}:${reviewedOnly}`;
    const debounce = staticKey === lastPreviewStaticKey;
    lastPreviewStaticKey = staticKey;

    const tok = deps.captureToken();
    clearPreviewTimer();
    previewAbort?.abort();
    const ctrl = new AbortController();
    previewAbort = ctrl;
    untrack(() => {
      previewLoading.set(true);
      previewError.set(null);
    });

    const req = buildVideoDatasetRequest({
      valFraction: valFrac,
      reviewedOnly,
      splitStrategy: strategy,
      ...(strategy === 'temporal_blocks' ? { guardGapSec: gapSec } : {}),
      dedupDhashDistance: dhashDist,
      dedupLocalLuma: localLuma,
    });

    const runPreview = () => {
      previewTimer = null;
      void tok.api.previewLabelDataset(jobId, req, ctrl.signal).then((preview) => {
        if (!deps.isCurrent(tok) || previewAbort !== ctrl || activeJobId.peek().trim() !== jobId) return;
        splitPreview.set(preview);
      }, (err) => {
        if (!deps.isCurrent(tok) || previewAbort !== ctrl || isAbort(err)) return;
        previewError.set(err);
        splitPreview.set(null);
      }).finally(() => {
        if (previewAbort === ctrl) {
          previewAbort = null;
          if (deps.isAlive()) previewLoading.set(false);
        }
      });
    };

    if (debounce) previewTimer = setTimeout(runPreview, PREVIEW_DEBOUNCE_MS);
    else runPreview();

    return () => {
      clearPreviewTimer();
      ctrl.abort();
      if (previewAbort === ctrl) {
        previewAbort = null;
        if (deps.isAlive()) previewLoading.set(false);
      }
    };
  });

  // ---------- Step 3 actions ----------
  function refreshJobPreview(): void {
    jobRefreshTick.set(jobRefreshTick.peek() + 1);
    void deps.labelJobs.refresh();
  }

  async function exportReviewedDataset(): Promise<void> {
    if (exporting.peek() || !deps.videoSplitsConfirmed.get()) return;
    if (blockedByRandomHoldout.peek()) {
      exportError.set(new Error('Confirm retiring the untouched test holdout or switch back to Temporal blocks before exporting.'));
      return;
    }
    const jobId = activeJobId.peek().trim();
    if (!jobId) return;

    const tok = deps.captureToken();
    exportAbort?.abort();
    const ctrl = new AbortController();
    exportAbort = ctrl;
    exporting.set(true);
    exportError.set(null);
    try {
      const strategy = exportSplitStrategy.peek();
      if (strategy === 'random' && !allowRandomDiscardHoldout.peek()) {
        // Re-verify live reserved test frames before Random export so uploads into the same job
        // or another session cannot bypass the explicit holdout-retirement confirmation.
        let liveReserved = 0;
        let offset = 0;
        for (;;) {
          const page = await tok.api.labelImages(jobId, { offset, limit: 1000 }, ctrl.signal);
          if (!deps.isCurrent(tok) || exportAbort !== ctrl || activeJobId.peek().trim() !== jobId) return;
          for (const im of page.images) {
            if (im.provenance?.split_hint === 'test') liveReserved++;
          }
          offset += page.images.length;
          if (offset >= page.total || page.images.length === 0) break;
        }
        reservedTestTotal.set(liveReserved);
        if (liveReserved > 0) {
          exportError.set(new Error(
            `Cannot export with Random split: this job has ${liveReserved} reserved untouched test ${liveReserved === 1 ? 'frame' : 'frames'}. Confirm retiring the untouched test holdout or switch back to Temporal blocks.`,
          ));
          return;
        }
      }
      const req = buildVideoDatasetRequest({
        name: exportDatasetName.peek().trim() || undefined,
        valFraction: Number(exportValFraction.peek()),
        reviewedOnly: exportReviewedOnly.peek(),
        splitStrategy: strategy,
        ...(strategy === 'temporal_blocks' ? { guardGapSec: clampFloat(exportGuardGapSec.peek(), 0, 300, 15) } : {}),
        dedupDhashDistance: clampInt(exportDedupDhash.peek(), 0, 64, DEFAULT_DHASH_THRESHOLD),
        dedupLocalLuma: exportDedupLocalLuma.peek(),
        refuseDiscardingTestHoldout: strategy === 'random' && !allowRandomDiscardHoldout.peek(),
      });
      const out = await exportReviewedVideoDataset(tok.api, jobId, req, ctrl.signal);
      if (!deps.isCurrent(tok) || exportAbort !== ctrl || activeJobId.peek().trim() !== jobId) return;
      exportSeq++;
      exportedDataset.set(out.dataset);
      exportedForJobId.set(jobId);
      splitPreview.set(out.preview);
      fineTuneRunName.set(`${out.dataset.name}-ft`);
      if (deps.step.peek() !== 'eval' && !evaluating.peek() && !evalResult.peek() && !evalError.peek()) {
        evalDatasetId.set(out.dataset.id);
      }
      datasetsChanged();
      void deps.datasets.refresh();
      toast.success('Reviewed dataset exported', `${out.dataset.name} (${out.preview.train_images} train · ${out.preview.val_images} val · ${out.preview.test_images} test)`);
    } catch (err) {
      if (!deps.isCurrent(tok) || exportAbort !== ctrl || isAbort(err)) return;
      if (err instanceof UnreviewedTestHoldoutError) {
        unreviewedTestImages.set([...err.unreviewedTestImages]);
      } else if (err instanceof Error && /random split would discard the test holdout/i.test(err.message)) {
        refreshJobPreview();
      }
      exportError.set(err);
    } finally {
      if (exportAbort === ctrl) {
        exportAbort = null;
        if (deps.isAlive()) exporting.set(false);
      }
    }
  }

  function requestFineTuneConfirmation(): void {
    const ds = activeExportedDataset.peek();
    const base = fineTuneBaseModel.peek();
    const jobId = activeJobId.peek().trim();
    if (!ds || !base || !jobId) return;
    const name = fineTuneRunName.peek().trim() || `${ds.name}-ft`;
    fineTuneRunName.set(name);
    startRunError.set(null);
    const cfg = buildFineTuneTrainConfig({
      name,
      datasetId: ds.id,
      baseModel: base,
      epochs: clampInt(fineTuneEpochs.peek(), 1, 500, 20),
      batch: clampInt(fineTuneBatch.peek(), 1, 256, 16),
      imgsz: clampInt(fineTuneImgsz.peek(), 32, 2048, base.imgsz),
      lr0: clampFloat(fineTuneLr0.peek(), 1e-6, 1, 0.001),
      device: fineTuneDevice.peek(),
    });
    pendingTrainConfig.set(cfg);
    pendingLaunchContext.set({
      jobId,
      datasetId: ds.id,
      datasetName: ds.name,
      datasetSplits: { ...ds.splits },
      baseModelId: base.id,
      baseModelName: base.name,
      baseModelArch: base.arch,
      imgsz: cfg.imgsz,
    });
    confirmFineTuneOpen.set(true);
  }

  function cancelFineTuneConfirmation(): void {
    confirmFineTuneOpen.set(false);
    pendingTrainConfig.set(null);
    pendingLaunchContext.set(null);
  }

  function watchTrainingRun(runId: string, launchCtx: LaunchedRunContext, tok: WorkflowToken): void {
    runWatchAbort?.abort();
    const ctrl = new AbortController();
    runWatchAbort = ctrl;
    runWatchError.set(null);
    void waitForTrainingRun(tok.api, runId, {
      signal: ctrl.signal,
      pollIntervalMs: 400,
      onUpdate: (r) => { if (deps.isCurrent(tok) && runWatchAbort === ctrl) activeRun.set(r); },
    }).then((finalRun) => {
      if (!deps.isCurrent(tok) || runWatchAbort !== ctrl) return;
      runWatchAbort = null;
      runWatchError.set(null);
      activeRun.set(finalRun);
      runsChanged();
      if (finalRun.status === 'completed') {
        modelsChanged();
        void deps.models.refresh();
        if (deps.step.peek() !== 'eval' && !evaluating.peek() && !evalResult.peek() && !evalError.peek()) {
          if (finalRun.model_id) evalAfterModelId.set(finalRun.model_id);
          evalBeforeModelId.set(launchCtx.baseModelId);
          evalDatasetId.set(launchCtx.datasetId);
          evalImgsz.set(launchCtx.imgsz);
        }
      }
    }, (err) => {
      if (!deps.isCurrent(tok) || runWatchAbort !== ctrl || isAbort(err)) return;
      runWatchAbort = null;
      runWatchError.set(err);
    });
  }

  function retryRunWatch(): void {
    const cur = activeRun.peek();
    const ctx = launchedRunContext.peek();
    if (!cur || !ctx) return;
    if (cur.status === 'completed' || cur.status === 'failed' || cur.status === 'stopped') {
      runWatchError.set(null);
      return;
    }
    watchTrainingRun(cur.id, ctx, deps.captureToken());
  }

  async function confirmAndStartFineTune(): Promise<void> {
    const cfg = pendingTrainConfig.peek();
    const launchCtx = pendingLaunchContext.peek();
    if (!cfg || !launchCtx || startingRun.peek()) return;
    const tok = deps.captureToken();
    const launchId = ++runLaunchSeq;
    confirmFineTuneOpen.set(false);
    pendingTrainConfig.set(null);
    pendingLaunchContext.set(null);
    startingRun.set(true);
    startRunError.set(null);
    try {
      const run = await startConfirmedFineTune(tok.api, cfg, true);
      if (!deps.isCurrent(tok) || launchId !== runLaunchSeq) return;
      stoppingRunId.set(null);
      activeRun.set(run);
      launchedRunContext.set(launchCtx);
      runsChanged();
      toast.success('Fine-tuning run started', run.name);
      watchTrainingRun(run.id, launchCtx, tok);
    } catch (err) {
      if (!deps.isCurrent(tok) || launchId !== runLaunchSeq) return;
      startRunError.set(err);
    } finally {
      if (launchId === runLaunchSeq && deps.isAlive()) startingRun.set(false);
    }
  }

  function openRunEvaluation(): void {
    evalAbort?.abort();
    evalAbort = null;
    evaluating.set(false);
    const ctx = launchedRunContext.peek();
    const run = activeRun.peek();
    if (ctx) {
      evalDatasetId.set(ctx.datasetId);
      evalBeforeModelId.set(ctx.baseModelId);
      evalImgsz.set(ctx.imgsz);
    }
    if (run?.model_id) evalAfterModelId.set(run.model_id);
    evalResult.set(null);
    evalResultContext.set(null);
    evalError.set(null);
    deps.step.set('eval');
  }

  async function stopActiveRun(): Promise<void> {
    const cur = activeRun.peek();
    if (!cur || stoppingRunId.peek() === cur.id) return;
    const tok = deps.captureToken();
    const targetRunId = cur.id;
    const myStop = ++stopSeq;
    stoppingRunId.set(targetRunId);
    try {
      const updated = await tok.api.stopRun(targetRunId);
      if (deps.isCurrent(tok) && activeRun.peek()?.id === targetRunId) activeRun.set(updated);
    } catch (err) {
      if (deps.isCurrent(tok) && activeRun.peek()?.id === targetRunId) runWatchError.set(err);
    } finally {
      if (myStop === stopSeq && deps.isAlive()) stoppingRunId.set(null);
    }
  }

  // ---------- Step 4 actions ----------
  async function runEvaluation(): Promise<void> {
    const dsId = evalDatasetId.peek().trim();
    const beforeId = evalBeforeModelId.peek().trim();
    const afterId = evalAfterModelId.peek().trim();
    if (!dsId || !beforeId || !afterId || evaluating.peek()) return;
    const classIssue = evalClassMismatch.peek();
    if (classIssue) {
      evalError.set(new Error(classIssue));
      return;
    }

    const tok = deps.captureToken();
    evalAbort?.abort();
    const ctrl = new AbortController();
    evalAbort = ctrl;
    evaluating.set(true);
    evalError.set(null);
    try {
      const splitChoice = evalSplit.peek();
      const res = await evaluateBeforeAfterModels(tok.api, {
        datasetId: dsId,
        beforeModelId: beforeId,
        afterModelId: afterId,
        split: splitChoice === 'auto' ? undefined : splitChoice,
        imgsz: clampInt(evalImgsz.peek(), 32, 2048, 640),
        conf: clampFloat(evalConf.peek(), 0.0001, 0.99, 0.001),
        iou: clampFloat(evalIou.peek(), 0.05, 0.99, 0.7),
        signal: ctrl.signal,
      });
      if (!deps.isCurrent(tok) || evalAbort !== ctrl) return;
      const dsObj = deps.datasets.data?.find((d) => d.id === dsId);
      evalResult.set(res);
      evalResultContext.set({
        datasetId: dsId,
        datasetName: res.beforeReport.dataset_name || dsObj?.name || dsId,
        beforeModelId: res.beforeSnapshot.modelId,
        beforeModelName: res.beforeSnapshot.modelName,
        afterModelId: res.afterSnapshot.modelId,
        afterModelName: res.afterSnapshot.modelName,
      });
    } catch (err) {
      if (!deps.isCurrent(tok) || evalAbort !== ctrl || isAbort(err)) return;
      evalError.set(err);
    } finally {
      if (evalAbort === ctrl) {
        evalAbort = null;
        if (deps.isAlive()) evaluating.set(false);
      }
    }
  }

  function resetAllStep34(): void {
    runLaunchSeq++;
    stopSeq++;
    exportSeq++;
    clearJobScopedState();
    runWatchAbort?.abort(); runWatchAbort = null;
    evalAbort?.abort(); evalAbort = null;
    lastJobKey = '';
    lastPreviewStaticKey = '';
    activeJobId.set('');
    fineTuneRunName.set('');
    fineTuneBaseModelId.set('');
    startingRun.set(false);
    startRunError.set(null);
    activeRun.set(null);
    launchedRunContext.set(null);
    runWatchError.set(null);
    stoppingRunId.set(null);
    evalDatasetId.set('');
    evalBeforeModelId.set('');
    evalAfterModelId.set('');
    evaluating.set(false);
    evalError.set(null);
    evalResult.set(null);
    evalResultContext.set(null);
  }

  function disposeStep34(): void {
    clearPreviewTimer();
    jobAbort?.abort(); jobAbort = null;
    previewAbort?.abort(); previewAbort = null;
    exportAbort?.abort(); exportAbort = null;
    runWatchAbort?.abort(); runWatchAbort = null;
    evalAbort?.abort(); evalAbort = null;
  }

  return {
    activeJobId, activeJob, jobLoading, jobError, unreviewedTotal, unreviewedTestImages, reservedTestTotal,
    splitPreview, previewLoading, previewError,
    exportDatasetName, exportSplitStrategy, exportValFraction, exportGuardGapSec, exportDedupDhash,
    exportDedupLocalLuma, exportReviewedOnly, allowRandomDiscardHoldout, randomDiscardsHoldout, blockedByRandomHoldout,
    exporting, exportError, exportedDataset: activeExportedDataset, exportedForJobId, fineTuneClassMismatch,
    fineTuneRunName, fineTuneBaseModelId, fineTuneBaseModel, fineTuneEpochs, fineTuneBatch,
    fineTuneImgsz, fineTuneLr0, fineTuneDevice, confirmFineTuneOpen, pendingTrainConfig, pendingLaunchContext,
    startingRun, startRunError, activeRun, launchedRunContext, runWatchError, stoppingRun,
    refreshJobPreview, exportReviewedDataset, requestFineTuneConfirmation, cancelFineTuneConfirmation,
    confirmAndStartFineTune, retryRunWatch, openRunEvaluation, stopActiveRun,
    evalDatasetId, evalBeforeModelId, evalAfterModelId, evalSplit, evalImgsz, evalConf, evalIou,
    evalClassMismatch, evaluating, evalError, evalResult, evalResultContext, runEvaluation,
    resetAllStep34, disposeStep34,
  };
}
