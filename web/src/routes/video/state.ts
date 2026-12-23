// Reactive fw state controller for the 4-step Video Active Learning workflow (#/datasets/label/video).
import { computed, effect, onCleanup, signal, untrack } from 'fw';
import { ApiError, hub } from '$lib/api/index';
import { modelsChanged, modelsResource } from '$lib/api/models';
import { Resource } from '$lib/api/resource';
import { runsChanged } from '$lib/api/runs';
import type {
  Dataset, Device, LabelImage, LabelJob, LabelSplitStrategy, LabelSplitSummary, Model, Run, Split, TrainConfig,
} from '$lib/api/types';
import type { UploadProgress } from '$lib/api/upload';
import {
  BrowserEngine, hasWebGpu, NO_WASM, probeWasm, servedBy, wasmFromFeatures, wasmFromSystem,
} from '$lib/inference/browser';
import { router } from '$lib/router';
import { addClasses } from '$lib/ui/ClassChips';
import { toast } from '$lib/ui/toast';
import { DEFAULT_DHASH_THRESHOLD } from '$lib/video/dhash';
import {
  buildFineTuneTrainConfig, buildVideoDatasetRequest, evaluateBeforeAfterModels, exportReviewedVideoDataset,
  ReservedTestUploadConflictError, startConfirmedFineTune, UnreviewedTestHoldoutError, uploadVideoSelectionToJob,
  waitForTrainingRun, type EvaluateBeforeAfterResult, type UploadVideoSelectionResult,
} from '$lib/video/handoff';
import { DEFAULT_REVIEW_BUDGET } from '$lib/video/ranking';
import { DEFAULT_SAMPLING_CONFIG, type ClipRole } from '$lib/video/sampling';
import {
  createHtmlVideoFrameSource, createServerFrameDetector, createWasmFrameDetector, scanVideoClips, uniqueClipName,
  type FrameDetector, type ScanProgress, type ScanVideoResult, type SelectedVideoFrame, type VideoFrameSource,
} from '$lib/video/scanner';
import { datasetsChanged } from '../datasets/changes';
import { labelUnavailable } from '../label/Dialogs';
import { probeVideoFrameStep } from '../playground/media';
import { consumePendingVideoHandoff } from './handoffStore';
import {
  createDemoLoopedStressClip, createDemoThreeClips, NONE_OPTION, suggestVideoJobName,
  type ReasonFilter, type RuntimeChoice, type SplitFilter, type VideoStep,
} from './helpers';

export interface ClipEntry {
  id: string;
  clip: string;
  durationMs: number;
  width: number;
  height: number;
  fps: number | null;
  role: ClipRole;
  source: VideoFrameSource | null;
  file: File | null;
  loading: boolean;
  error: string | null;
  syntheticKind: 'none' | 'three_clip_demo' | 'looped_stress';
}

const isAbort = (err: unknown): boolean =>
  (err instanceof DOMException && err.name === 'AbortError') || (err instanceof Error && err.name === 'AbortError');

const clampInt = (v: number, lo: number, hi: number, fallback: number): number =>
  Number.isFinite(v) ? Math.min(hi, Math.max(lo, Math.floor(v))) : fallback;

const clampFloat = (v: number, lo: number, hi: number, fallback: number): number =>
  Number.isFinite(v) ? Math.min(hi, Math.max(lo, v)) : fallback;

/** Creates the reactive controller owning all 4 steps of `#/datasets/label/video` with strict resource cleanup. */
export function createVideoActiveLearningState() {
  let alive = true;
  let clipSeq = 0;
  let clipResetSeq = 0;
  let scanAbort: AbortController | null = null;
  let scanTimer: ReturnType<typeof setInterval> | null = null;
  let jobAbort: AbortController | null = null;
  let runWatchAbort: AbortController | null = null;
  let evalAbort: AbortController | null = null;

  const engine = new BrowserEngine();
  const webgpu = hasWebGpu();
  const step = signal<VideoStep>('footage');
  const handoffNote = signal<string | null>(null);

  // ---------- Server resources & capabilities ----------
  const system = new Resource((s) => hub.api.system(s));
  const saw501 = signal(false);
  effect(() => { void hub.epoch; void hub.back; saw501.set(false); });
  const noLabel = computed(() => labelUnavailable(system.data) || saw501.get());
  const models = modelsResource();
  const datasets = new Resource((s) => hub.api.datasets(s));
  const labelJobs = new Resource<LabelJob[] | undefined>(
    (s) => (noLabel.get() ? Promise.resolve(undefined) : hub.api.labelJobs(s).catch((e) => {
      if (e instanceof ApiError && e.status === 501 && e.code === 'not_implemented') saw501.set(true);
      throw e;
    })),
  );
  const unsupported = computed(() => noLabel.get() || labelUnavailable(system.data, labelJobs.error));

  const probedWasm = signal<boolean | null>(null);
  const servedHere = computed(() => hub.api.mock || servedBy(hub.serverUrl));
  const wasmFromServer = computed(() =>
    wasmFromSystem(system.data, servedHere.get()) ?? (hub.api.mock ? null : wasmFromFeatures(hub.features, servedHere.get())),
  );
  effect(() => {
    if (hub.mode === 'connecting') return;
    if (hub.api.mock || wasmFromServer.get() !== null || (servedHere.get() && system.loading)) return;
    let active = true;
    void probeWasm().then((v) => { if (active && alive) probedWasm.set(v); });
    return () => { active = false; };
  });
  const wasmSupported = computed(() => (wasmFromServer.get() ?? (hub.api.mock ? false : probedWasm.get())) === true);
  const wasmDisabledReason = computed(() => (wasmSupported.get() ? null : NO_WASM));

  // ---------- Step 1: Footage & Scan setup ----------
  const clips = signal<ClipEntry[]>([]);
  const dragging = signal(false);
  const primaryModelId = signal<string>('');
  const compareModelId = signal<string>(NONE_OPTION);
  const runtime = signal<RuntimeChoice>('server');
  const reviewBudget = signal<number>(DEFAULT_REVIEW_BUDGET);
  const maxSamples = signal<number>(DEFAULT_SAMPLING_CONFIG.maxSamples);
  const guardGapSec = signal<number>(DEFAULT_SAMPLING_CONFIG.guardGapSec);
  const dedupDhashDistance = signal<number>(DEFAULT_DHASH_THRESHOLD);
  const dedupLocalLuma = signal<boolean>(true);

  const scanning = signal(false);
  const scanProgress = signal<ScanProgress | null>(null);
  const scanElapsedMs = signal(0);
  const scanError = signal<unknown>(null);
  const scanCancelled = signal(false);
  const scanResult = signal<ScanVideoResult | null>(null);
  const scanModelMeta = signal<{
    modelId: string | null; modelName: string | null; compareModelId: string | null; compareModelName: string | null;
  }>({ modelId: null, modelName: null, compareModelId: null, compareModelName: null });
  const previewUrls = signal<Map<string, string>>(new Map());

  const readyClips = computed(() => clips.get().filter((c) => c.source !== null && !c.loading && !c.error));
  const hasSyntheticClips = computed(() => clips.get().some((c) => c.syntheticKind !== 'none'));
  const hasLoopedStressClip = computed(() => clips.get().some((c) => c.syntheticKind === 'looped_stress'));
  const primaryModel = computed<Model | null>(() => (models.data ?? []).find((m) => m.id === primaryModelId.get()) ?? null);
  const compareModel = computed<Model | null>(() => {
    const id = compareModelId.get();
    return id && id !== NONE_OPTION ? (models.data ?? []).find((m) => m.id === id) ?? null : null;
  });

  // ---------- Step 2: Review queue & upload ----------
  const reasonFilter = signal<ReasonFilter>('all');
  const splitFilter = signal<SplitFilter>('all');
  const excludedIds = signal<Set<string>>(new Set());
  const uploadMode = signal<'new' | 'existing'>('new');
  const uploadJobName = signal('');
  const uploadClasses = signal<string[]>([]);
  const uploadClassDraft = signal('');
  const uploadInstructions = signal('');
  const uploadExistingJobId = signal('');
  const uploading = signal(false);
  const uploadProgress = signal<UploadProgress | null>(null);
  const uploadError = signal<unknown>(null);
  const uploadConflict = signal<ReservedTestUploadConflictError | null>(null);
  const uploadResult = signal<UploadVideoSelectionResult | null>(null);
  let classesEditedByUser = false;

  const includedHardFrames = computed<SelectedVideoFrame[]>(() => {
    const res = scanResult.get();
    if (!res) return [];
    const ex = excludedIds.get();
    return res.selectedFrames.filter((f) => !ex.has(f.candidate.id));
  });

  const filteredHardFrames = computed<SelectedVideoFrame[]>(() => {
    const res = scanResult.get();
    if (!res) return [];
    const rf = reasonFilter.get(), sf = splitFilter.get();
    return res.selectedFrames.filter((f) =>
      (rf === 'all' || f.candidate.reasons.includes(rf)) && (sf === 'all' || f.candidate.splitHint === sf),
    );
  });

  const filteredRepresentativeFrames = computed<SelectedVideoFrame[]>(() => {
    const res = scanResult.get();
    if (!res) return [];
    const rf = reasonFilter.get(), sf = splitFilter.get();
    if (rf !== 'all' && rf !== 'representative_holdout') return [];
    if (sf !== 'all' && sf !== 'test') return [];
    return res.representativeFrames;
  });

  // ---------- Step 3: Review gate, split preview & confirmed fine-tuning ----------
  const activeJobId = signal<string>('');
  const jobRefreshTick = signal(0);
  const activeJob = signal<LabelJob | null>(null);
  const jobLoading = signal(false);
  const jobError = signal<unknown>(null);
  const unreviewedTotal = signal(0);
  const unreviewedTestImages = signal<LabelImage[]>([]);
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
  const exporting = signal(false);
  const exportError = signal<unknown>(null);
  const exportedDataset = signal<Dataset | null>(null);

  const fineTuneRunName = signal('');
  const fineTuneBaseModelId = signal('');
  const fineTuneEpochs = signal<number>(20);
  const fineTuneBatch = signal<number>(16);
  const fineTuneImgsz = signal<number>(640);
  const fineTuneLr0 = signal<number>(0.001);
  const fineTuneDevice = signal<Device>('auto');
  const confirmFineTuneOpen = signal(false);
  const pendingTrainConfig = signal<TrainConfig | null>(null);
  const startingRun = signal(false);
  const startRunError = signal<unknown>(null);
  const activeRun = signal<Run | null>(null);
  const runWatchError = signal<unknown>(null);
  const stoppingRun = signal(false);

  const fineTuneBaseModel = computed<Model | null>(() => (models.data ?? []).find((m) => m.id === fineTuneBaseModelId.get()) ?? null);

  // ---------- Step 4: Honest matched-settings before/after evaluation ----------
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

  // ---------- Reactive synchronization effects ----------
  effect(() => {
    if (!wasmSupported.get() && untrack(() => runtime.get()) !== 'server') runtime.set('server');
  });

  effect(() => {
    const list = models.data;
    if (!list || list.length === 0) return;
    untrack(() => {
      const cur = primaryModelId.peek();
      if (!cur || !list.some((m) => m.id === cur)) {
        const chosen = list[0]!;
        primaryModelId.set(chosen.id);
        if (!classesEditedByUser) uploadClasses.set([...chosen.classes]);
      }
      const baseCur = fineTuneBaseModelId.peek();
      if (!baseCur || !list.some((m) => m.id === baseCur)) {
        const preferred = list.find((m) => m.id === primaryModelId.peek()) ?? list[0]!;
        fineTuneBaseModelId.set(preferred.id);
        fineTuneImgsz.set(preferred.imgsz);
      }
      if (!evalBeforeModelId.peek() || !list.some((m) => m.id === evalBeforeModelId.peek())) {
        const before = list.find((m) => m.id === primaryModelId.peek()) ?? list[0]!;
        evalBeforeModelId.set(before.id);
        evalImgsz.set(before.imgsz);
      }
      if (!evalAfterModelId.peek() || !list.some((m) => m.id === evalAfterModelId.peek())) {
        const after = list.find((m) => m.id !== evalBeforeModelId.peek()) ?? list[0]!;
        evalAfterModelId.set(after.id);
      }
    });
  });

  effect(() => {
    const m = primaryModel.get();
    if (!m) return;
    untrack(() => {
      if (!classesEditedByUser) uploadClasses.set([...m.classes]);
      if (compareModelId.peek() === m.id) compareModelId.set(NONE_OPTION);
      if (!fineTuneBaseModelId.peek()) {
        fineTuneBaseModelId.set(m.id);
        fineTuneImgsz.set(m.imgsz);
      }
    });
  });

  effect(() => {
    const list = labelJobs.data;
    if (!list || list.length === 0) return;
    untrack(() => {
      if (!uploadExistingJobId.peek() || !list.some((j) => j.id === uploadExistingJobId.peek())) {
        uploadExistingJobId.set(list[0]!.id);
      }
    });
  });

  effect(() => {
    const list = datasets.data;
    if (!list || list.length === 0) return;
    untrack(() => {
      if (!evalDatasetId.peek() || !list.some((d) => d.id === evalDatasetId.peek())) {
        evalDatasetId.set(exportedDataset.peek()?.id ?? list[0]!.id);
      }
    });
  });

  // Sync `?job=<id>` query parameter to Step 3.
  let lastQueryJob: string | null = null;
  effect(() => {
    if (router.route.name !== 'label-video') return;
    const qJob = router.route.query.get('job')?.trim() || null;
    if (qJob && qJob !== lastQueryJob) {
      lastQueryJob = qJob;
      untrack(() => {
        activeJobId.set(qJob);
        step.set('finetune');
      });
    }
  });

  // Live Step 3 job + unreviewed reserved test check + split preview loader.
  effect(() => {
    const jobId = activeJobId.get().trim();
    const strategy = exportSplitStrategy.get();
    const valFrac = Number(exportValFraction.get());
    const gapSec = clampFloat(exportGuardGapSec.get(), 0, 300, 15);
    const dhashDist = clampInt(exportDedupDhash.get(), 0, 24, DEFAULT_DHASH_THRESHOLD);
    const localLuma = exportDedupLocalLuma.get();
    const reviewedOnly = exportReviewedOnly.get();
    void jobRefreshTick.get();
    void hub.epoch;
    if (!jobId || unsupported.get()) {
      untrack(() => {
        activeJob.set(null); splitPreview.set(null); unreviewedTotal.set(0);
        unreviewedTestImages.set([]); jobError.set(null); previewError.set(null);
      });
      return;
    }

    jobAbort?.abort();
    const ctrl = new AbortController();
    jobAbort = ctrl;
    untrack(() => {
      jobLoading.set(true); previewLoading.set(true);
      jobError.set(null); previewError.set(null);
    });

    const req = buildVideoDatasetRequest({
      valFraction: valFrac,
      reviewedOnly,
      splitStrategy: strategy,
      guardGapSec: gapSec,
      dedupDhashDistance: dhashDist,
      dedupLocalLuma: localLuma,
    });

    void (async () => {
      try {
        const job = await hub.api.labelJob(jobId, ctrl.signal);
        if (!alive || ctrl.signal.aborted) return;
        activeJob.set(job);
        if (!exportDatasetName.peek().trim()) exportDatasetName.set(job.name);

        // Page unreviewed images to detect any unreviewed reserved test holdout frames upfront.
        const unrevTest: LabelImage[] = [];
        let offset = 0;
        let totalUnreviewed = 0;
        for (;;) {
          const page = await hub.api.labelImages(jobId, { reviewed: false, offset, limit: 1000 }, ctrl.signal);
          if (!alive || ctrl.signal.aborted) return;
          totalUnreviewed = page.total;
          for (const im of page.images) {
            if (im.provenance?.split_hint === 'test') unrevTest.push(im);
          }
          offset += page.images.length;
          if (offset >= page.total || page.images.length === 0) break;
        }
        unreviewedTotal.set(totalUnreviewed);
        unreviewedTestImages.set(unrevTest);
        jobLoading.set(false);

        if (job.dataset_id && !exportedDataset.peek()) {
          const known = datasets.data?.find((d) => d.id === job.dataset_id);
          if (known) {
            exportedDataset.set(known);
            if (!fineTuneRunName.peek().trim()) fineTuneRunName.set(`${known.name}-ft`);
            if (!evalDatasetId.peek()) evalDatasetId.set(known.id);
          } else {
            void hub.api.dataset(job.dataset_id, ctrl.signal).then((ds) => {
              if (!alive || ctrl.signal.aborted) return;
              if (!exportedDataset.peek()) exportedDataset.set(ds);
              if (!fineTuneRunName.peek().trim()) fineTuneRunName.set(`${ds.name}-ft`);
              if (!evalDatasetId.peek()) evalDatasetId.set(ds.id);
            }, () => {});
          }
        }

        try {
          const preview = await hub.api.previewLabelDataset(jobId, req, ctrl.signal);
          if (!alive || ctrl.signal.aborted) return;
          splitPreview.set(preview);
        } catch (err) {
          if (!alive || ctrl.signal.aborted || isAbort(err)) return;
          previewError.set(err);
          splitPreview.set(null);
        } finally {
          if (alive && !ctrl.signal.aborted) previewLoading.set(false);
        }
      } catch (err) {
        if (!alive || ctrl.signal.aborted || isAbort(err)) return;
        jobError.set(err);
        activeJob.set(null);
        splitPreview.set(null);
        jobLoading.set(false);
        previewLoading.set(false);
      }
    })();

    return () => { ctrl.abort(); };
  });

  // ---------- Resource cleanup helpers ----------
  function revokePreviewUrls(): void {
    const map = previewUrls.peek();
    if (map.size > 0) {
      for (const url of map.values()) URL.revokeObjectURL(url);
      previewUrls.set(new Map());
    }
  }

  function disposeClipSources(list: readonly ClipEntry[]): void {
    for (const c of list) {
      try { c.source?.dispose(); } catch { /* ignore cleanup errors */ }
    }
  }

  function clearScanTimer(): void {
    if (scanTimer !== null) { clearInterval(scanTimer); scanTimer = null; }
  }

  // ---------- Step 1 actions ----------
  async function addFiles(files: readonly File[]): Promise<void> {
    if (!files.length) return;
    const seq = clipResetSeq;
    const used = new Set(clips.peek().map((c) => c.clip));
    const placeholders: ClipEntry[] = [];
    for (const file of files) {
      const clip = uniqueClipName(file.name || 'video.mp4', used);
      placeholders.push({
        id: `clip_${++clipSeq}`, clip, durationMs: 0, width: 0, height: 0, fps: null,
        role: 'auto', source: null, file, loading: true, error: null, syntheticKind: 'none',
      });
    }
    clips.set([...clips.peek(), ...placeholders]);

    await Promise.all(placeholders.map(async (item) => {
      try {
        const stepSec = await probeVideoFrameStep(item.file!);
        const fps = stepSec && stepSec > 0 ? Math.round((1 / stepSec) * 10) / 10 : undefined;
        const source = await createHtmlVideoFrameSource(item.file!, item.clip, { fps, role: item.role });
        const stillThere = alive && seq === clipResetSeq && clips.peek().some((c) => c.id === item.id);
        if (!stillThere) {
          source.dispose();
          return;
        }
        clips.set(clips.peek().map((c) => (c.id === item.id ? {
          ...c,
          durationMs: source.durationMs,
          width: source.width,
          height: source.height,
          fps: source.fps ?? null,
          source,
          loading: false,
          error: null,
        } : c)));
      } catch (err) {
        if (!alive || seq !== clipResetSeq) return;
        const msg = err instanceof Error ? err.message : `Could not decode "${item.clip}".`;
        clips.set(clips.peek().map((c) => (c.id === item.id ? { ...c, loading: false, error: msg } : c)));
      }
    }));
  }

  function clearClips(): void {
    clipResetSeq++;
    disposeClipSources(clips.peek());
    clips.set([]);
  }

  function removeClip(id: string): void {
    const cur = clips.peek();
    const target = cur.find((c) => c.id === id);
    if (target) {
      try { target.source?.dispose(); } catch { /* ignore */ }
    }
    clips.set(cur.filter((c) => c.id !== id));
  }

  function setClipRole(id: string, role: ClipRole): void {
    clips.set(clips.peek().map((c) => (c.id === id ? { ...c, role } : c)));
  }

  function loadDemoClips(kind: 'three_clip_demo' | 'looped_stress'): void {
    clearClips();
    handoffNote.set(null);
    const sources = kind === 'three_clip_demo' ? createDemoThreeClips() : [createDemoLoopedStressClip()];
    const entries: ClipEntry[] = sources.map((src) => ({
      id: `clip_${++clipSeq}`,
      clip: src.clip,
      durationMs: src.durationMs,
      width: src.width,
      height: src.height,
      fps: src.fps ?? null,
      role: src.role ?? 'auto',
      source: src,
      file: null,
      loading: false,
      error: null,
      syntheticKind: kind,
    }));
    clips.set(entries);
    if (kind === 'looped_stress' && maxSamples.peek() > 180) {
      maxSamples.set(180);
    }
  }

  function buildDetector(model: Model, sig: AbortSignal): FrameDetector {
    const rt = runtime.peek();
    if (rt === 'server') {
      return createServerFrameDetector(hub.api, model.id, { modelName: model.name, conf: 0.25, iou: 0.7 });
    }
    return createWasmFrameDetector({
      engine,
      modelId: model.id,
      modelName: model.name,
      backend: rt,
      download: () => hub.api.modelWeights(model.id, sig, 'f16'),
      conf: 0.25,
      iou: 0.7,
    });
  }

  async function startScan(): Promise<void> {
    if (scanning.peek()) return;
    const ready = readyClips.peek();
    const primary = primaryModel.peek();
    if (!ready.length || !primary) return;

    scanAbort?.abort();
    const ctrl = new AbortController();
    scanAbort = ctrl;
    scanning.set(true);
    scanError.set(null);
    scanCancelled.set(false);
    scanProgress.set({
      clipIndex: 0, clipName: ready[0]!.clip, processedSamples: 0, totalSamples: 0, candidatesFound: 0, phase: 'planning',
    });
    const t0 = Date.now();
    scanElapsedMs.set(0);
    clearScanTimer();
    scanTimer = setInterval(() => { if (alive) scanElapsedMs.set(Date.now() - t0); }, 200);

    try {
      const compare = compareModel.peek();
      const detector = buildDetector(primary, ctrl.signal);
      const compareDetector = compare && compare.id !== primary.id ? buildDetector(compare, ctrl.signal) : null;
      const wrappedSources: VideoFrameSource[] = ready.map((entry) => ({
        clip: entry.clip,
        durationMs: entry.durationMs,
        width: entry.width,
        height: entry.height,
        fps: entry.fps ?? undefined,
        role: entry.role,
        seekFrame: (ts, sig) => entry.source!.seekFrame(ts, sig),
        dispose: () => {},
      }));

      const budgetVal = clampInt(reviewBudget.peek(), 1, 500, DEFAULT_REVIEW_BUDGET);
      const maxSampVal = clampInt(maxSamples.peek(), 4, 2000, DEFAULT_SAMPLING_CONFIG.maxSamples);
      const gapVal = clampFloat(guardGapSec.peek(), 0, 300, DEFAULT_SAMPLING_CONFIG.guardGapSec);
      const dhashVal = clampInt(dedupDhashDistance.peek(), 0, 24, DEFAULT_DHASH_THRESHOLD);
      const localLumaVal = dedupLocalLuma.peek();

      const res = await scanVideoClips({
        sources: wrappedSources,
        detector,
        compareDetector,
        createTracker: runtime.peek() !== 'server' ? () => engine.createTracker({ highThresh: 0.25 }) : undefined,
        samplingConfig: { maxSamples: maxSampVal, guardGapSec: gapVal },
        selectionOptions: {
          budget: budgetVal,
          guardGapSec: gapVal,
          minDhashDistance: dhashVal,
          useLocalLumaCheck: localLumaVal,
        },
        signal: ctrl.signal,
        onProgress: (p) => { if (alive && scanAbort === ctrl) scanProgress.set(p); },
      });

      if (!alive || scanAbort !== ctrl) return;
      scanElapsedMs.set(res.elapsedMs);
      if (res.cancelled) {
        scanCancelled.set(true);
        return;
      }

      revokePreviewUrls();
      const urls = new Map<string, string>();
      for (const frame of [...res.selectedFrames, ...res.representativeFrames]) {
        if (typeof URL !== 'undefined' && typeof URL.createObjectURL === 'function') {
          urls.set(frame.candidate.id, URL.createObjectURL(frame.blob));
        }
      }
      previewUrls.set(urls);
      scanResult.set(res);
      scanModelMeta.set({
        modelId: primary.id,
        modelName: primary.name,
        compareModelId: compareDetector ? compare!.id : null,
        compareModelName: compareDetector ? compare!.name : null,
      });
      excludedIds.set(new Set());
      reasonFilter.set('all');
      splitFilter.set('all');
      uploadConflict.set(null);
      uploadError.set(null);
      uploadResult.set(null);
      if (!uploadJobName.peek().trim()) uploadJobName.set(suggestVideoJobName(ready[0]?.clip));
      if (!classesEditedByUser) uploadClasses.set([...primary.classes]);
      exportGuardGapSec.set(gapVal);
      exportDedupDhash.set(dhashVal);
      exportDedupLocalLuma.set(localLumaVal);
      step.set('queue');
    } catch (err) {
      if (!alive || scanAbort !== ctrl) return;
      if (isAbort(err)) scanCancelled.set(true);
      else scanError.set(err);
    } finally {
      clearScanTimer();
      if (scanAbort === ctrl) {
        scanAbort = null;
        if (alive) scanning.set(false);
      }
    }
  }

  function cancelScan(): void {
    scanAbort?.abort();
  }

  // ---------- Step 2 actions ----------
  function toggleFrameIncluded(candidateId: string): void {
    const next = new Set(excludedIds.peek());
    if (next.has(candidateId)) next.delete(candidateId);
    else next.add(candidateId);
    excludedIds.set(next);
  }

  function includeAllHardFrames(): void { excludedIds.set(new Set()); }

  function excludeAllHardFrames(): void {
    const res = scanResult.peek();
    if (!res) return;
    excludedIds.set(new Set(res.selectedFrames.map((f) => f.candidate.id)));
  }

  function setUploadClasses(next: string[]): void {
    classesEditedByUser = true;
    uploadClasses.set(next);
  }

  async function uploadToLabeling(): Promise<void> {
    if (uploading.peek()) return;
    const res = scanResult.peek();
    if (!res) return;
    const selectedFrames = includedHardFrames.peek();
    const representativeFrames = res.representativeFrames;
    if (selectedFrames.length === 0 && representativeFrames.length === 0) return;

    const mode = uploadMode.peek();
    const classes = addClasses(uploadClasses.peek(), uploadClassDraft.peek(), 80);
    if (mode === 'new' && (!uploadJobName.peek().trim() || classes.length === 0)) return;
    if (mode === 'existing' && !uploadExistingJobId.peek().trim()) return;

    uploading.set(true);
    uploadProgress.set(null);
    uploadError.set(null);
    uploadConflict.set(null);
    uploadResult.set(null);

    try {
      const meta = scanModelMeta.peek();
      const uploaded = await uploadVideoSelectionToJob(hub.api, {
        ...(mode === 'existing'
          ? { existingJobId: uploadExistingJobId.peek().trim() }
          : { jobName: uploadJobName.peek().trim(), classes, instructions: uploadInstructions.peek().trim() }),
        selectedFrames,
        representativeFrames,
        modelId: meta.modelId,
        modelName: meta.modelName,
        compareModelId: meta.compareModelId,
        compareModelName: meta.compareModelName,
        allowSkippedTest: false,
        onProgress: (p) => { if (alive) uploadProgress.set(p); },
      });
      if (!alive) return;
      uploadResult.set(uploaded);
      activeJobId.set(uploaded.job.id);
      exportDatasetName.set(uploaded.job.name);
      void labelJobs.refresh();
      toast.success('Frames uploaded to Labeling', `${uploaded.added.added.length} added to ${uploaded.job.name}`);
    } catch (err) {
      if (!alive) return;
      if (err instanceof ReservedTestUploadConflictError) {
        uploadConflict.set(err);
        void labelJobs.refresh();
      } else {
        uploadError.set(err);
      }
    } finally {
      if (alive) uploading.set(false);
    }
  }

  // ---------- Step 3 actions ----------
  function refreshJobPreview(): void {
    jobRefreshTick.set(jobRefreshTick.peek() + 1);
    void labelJobs.refresh();
  }

  async function exportReviewedDataset(): Promise<void> {
    if (exporting.peek()) return;
    const jobId = activeJobId.peek().trim();
    if (!jobId) return;
    exporting.set(true);
    exportError.set(null);
    try {
      const req = buildVideoDatasetRequest({
        name: exportDatasetName.peek().trim() || undefined,
        valFraction: Number(exportValFraction.peek()),
        reviewedOnly: exportReviewedOnly.peek(),
        splitStrategy: exportSplitStrategy.peek(),
        guardGapSec: clampFloat(exportGuardGapSec.peek(), 0, 300, 15),
        dedupDhashDistance: clampInt(exportDedupDhash.peek(), 0, 24, DEFAULT_DHASH_THRESHOLD),
        dedupLocalLuma: exportDedupLocalLuma.peek(),
      });
      const out = await exportReviewedVideoDataset(hub.api, jobId, req);
      if (!alive) return;
      exportedDataset.set(out.dataset);
      splitPreview.set(out.preview);
      fineTuneRunName.set(`${out.dataset.name}-ft`);
      evalDatasetId.set(out.dataset.id);
      datasetsChanged();
      void datasets.refresh();
      toast.success('Reviewed dataset exported', `${out.dataset.name} (${out.preview.train_images} train · ${out.preview.val_images} val · ${out.preview.test_images} test)`);
    } catch (err) {
      if (!alive) return;
      if (err instanceof UnreviewedTestHoldoutError) {
        unreviewedTestImages.set([...err.unreviewedTestImages]);
      }
      exportError.set(err);
    } finally {
      if (alive) exporting.set(false);
    }
  }

  function requestFineTuneConfirmation(): void {
    const ds = exportedDataset.peek();
    const base = fineTuneBaseModel.peek();
    if (!ds || !base) return;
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
    confirmFineTuneOpen.set(true);
  }

  function cancelFineTuneConfirmation(): void {
    confirmFineTuneOpen.set(false);
    pendingTrainConfig.set(null);
  }

  function watchTrainingRun(runId: string): void {
    runWatchAbort?.abort();
    const ctrl = new AbortController();
    runWatchAbort = ctrl;
    runWatchError.set(null);
    void waitForTrainingRun(hub.api, runId, {
      signal: ctrl.signal,
      pollIntervalMs: 400,
      onUpdate: (r) => { if (alive && runWatchAbort === ctrl) activeRun.set(r); },
    }).then((finalRun) => {
      if (!alive || runWatchAbort !== ctrl) return;
      activeRun.set(finalRun);
      runsChanged();
      if (finalRun.status === 'completed') {
        modelsChanged();
        void models.refresh();
        if (finalRun.model_id) evalAfterModelId.set(finalRun.model_id);
        if (fineTuneBaseModelId.peek()) evalBeforeModelId.set(fineTuneBaseModelId.peek());
        if (exportedDataset.peek()) evalDatasetId.set(exportedDataset.peek()!.id);
      }
    }, (err) => {
      if (!alive || runWatchAbort !== ctrl || isAbort(err)) return;
      runWatchError.set(err);
    });
  }

  async function confirmAndStartFineTune(): Promise<void> {
    const cfg = pendingTrainConfig.peek();
    if (!cfg || startingRun.peek()) return;
    confirmFineTuneOpen.set(false);
    pendingTrainConfig.set(null);
    startingRun.set(true);
    startRunError.set(null);
    try {
      const run = await startConfirmedFineTune(hub.api, cfg, true);
      if (!alive) return;
      activeRun.set(run);
      runsChanged();
      toast.success('Fine-tuning run started', run.name);
      watchTrainingRun(run.id);
    } catch (err) {
      if (!alive) return;
      startRunError.set(err);
    } finally {
      if (alive) startingRun.set(false);
    }
  }

  async function stopActiveRun(): Promise<void> {
    const cur = activeRun.peek();
    if (!cur || stoppingRun.peek()) return;
    stoppingRun.set(true);
    try {
      const updated = await hub.api.stopRun(cur.id);
      if (alive) activeRun.set(updated);
    } catch (err) {
      if (alive) runWatchError.set(err);
    } finally {
      if (alive) stoppingRun.set(false);
    }
  }

  // ---------- Step 4 actions ----------
  async function runEvaluation(): Promise<void> {
    const dsId = evalDatasetId.peek().trim();
    const beforeId = evalBeforeModelId.peek().trim();
    const afterId = evalAfterModelId.peek().trim();
    if (!dsId || !beforeId || !afterId || evaluating.peek()) return;

    evalAbort?.abort();
    const ctrl = new AbortController();
    evalAbort = ctrl;
    evaluating.set(true);
    evalError.set(null);
    try {
      const splitChoice = evalSplit.peek();
      const res = await evaluateBeforeAfterModels(hub.api, {
        datasetId: dsId,
        beforeModelId: beforeId,
        afterModelId: afterId,
        split: splitChoice === 'auto' ? undefined : splitChoice,
        imgsz: clampInt(evalImgsz.peek(), 32, 2048, 640),
        conf: clampFloat(evalConf.peek(), 0.0001, 0.99, 0.001),
        iou: clampFloat(evalIou.peek(), 0.05, 0.99, 0.7),
        signal: ctrl.signal,
      });
      if (!alive || evalAbort !== ctrl) return;
      evalResult.set(res);
    } catch (err) {
      if (!alive || evalAbort !== ctrl || isAbort(err)) return;
      evalError.set(err);
    } finally {
      if (evalAbort === ctrl) {
        evalAbort = null;
        if (alive) evaluating.set(false);
      }
    }
  }

  function resetAll(): void {
    scanAbort?.abort();
    jobAbort?.abort();
    runWatchAbort?.abort();
    evalAbort?.abort();
    clearScanTimer();
    clearClips();
    revokePreviewUrls();
    handoffNote.set(null);
    scanning.set(false);
    scanProgress.set(null);
    scanElapsedMs.set(0);
    scanError.set(null);
    scanCancelled.set(false);
    scanResult.set(null);
    excludedIds.set(new Set());
    reasonFilter.set('all');
    splitFilter.set('all');
    uploadConflict.set(null);
    uploadError.set(null);
    uploadResult.set(null);
    exportError.set(null);
    exportedDataset.set(null);
    activeRun.set(null);
    runWatchError.set(null);
    startRunError.set(null);
    evalError.set(null);
    evalResult.set(null);
    step.set('footage');
  }

  // Consume any pending Playground handoff immediately on init.
  const handoff = consumePendingVideoHandoff();
  if (handoff) {
    if (handoff.modelId) {
      primaryModelId.set(handoff.modelId);
      fineTuneBaseModelId.set(handoff.modelId);
      evalBeforeModelId.set(handoff.modelId);
    }
    handoffNote.set(`Loaded "${handoff.file.name}" from Playground.`);
    void addFiles([handoff.file]);
  }

  onCleanup(() => {
    alive = false;
    scanAbort?.abort();
    jobAbort?.abort();
    runWatchAbort?.abort();
    evalAbort?.abort();
    clearScanTimer();
    disposeClipSources(clips.peek());
    revokePreviewUrls();
    engine.dispose();
  });

  return {
    step, handoffNote, system, models, datasets, labelJobs, unsupported,
    webgpu, wasmSupported, wasmDisabledReason,
    // Step 1
    clips, readyClips, hasSyntheticClips, hasLoopedStressClip, dragging,
    primaryModelId, compareModelId, primaryModel, compareModel, runtime,
    reviewBudget, maxSamples, guardGapSec, dedupDhashDistance, dedupLocalLuma,
    scanning, scanProgress, scanElapsedMs, scanError, scanCancelled, scanResult, previewUrls,
    addFiles, clearClips, removeClip, setClipRole, loadDemoClips, startScan, cancelScan,
    // Step 2
    reasonFilter, splitFilter, excludedIds, includedHardFrames, filteredHardFrames, filteredRepresentativeFrames,
    uploadMode, uploadJobName, uploadClasses, uploadClassDraft, uploadInstructions, uploadExistingJobId,
    uploading, uploadProgress, uploadError, uploadConflict, uploadResult,
    toggleFrameIncluded, includeAllHardFrames, excludeAllHardFrames, setUploadClasses, uploadToLabeling,
    // Step 3
    activeJobId, activeJob, jobLoading, jobError, unreviewedTotal, unreviewedTestImages,
    splitPreview, previewLoading, previewError,
    exportDatasetName, exportSplitStrategy, exportValFraction, exportGuardGapSec, exportDedupDhash,
    exportDedupLocalLuma, exportReviewedOnly, exporting, exportError, exportedDataset,
    fineTuneRunName, fineTuneBaseModelId, fineTuneBaseModel, fineTuneEpochs, fineTuneBatch,
    fineTuneImgsz, fineTuneLr0, fineTuneDevice, confirmFineTuneOpen, pendingTrainConfig,
    startingRun, startRunError, activeRun, runWatchError, stoppingRun,
    refreshJobPreview, exportReviewedDataset, requestFineTuneConfirmation, cancelFineTuneConfirmation,
    confirmAndStartFineTune, stopActiveRun,
    // Step 4
    evalDatasetId, evalBeforeModelId, evalAfterModelId, evalSplit, evalImgsz, evalConf, evalIou,
    evaluating, evalError, evalResult, runEvaluation,
    // Global
    resetAll,
  };
}

export type VideoWorkflowState = ReturnType<typeof createVideoActiveLearningState>;
