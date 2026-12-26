// Video active-learning handoff orchestration: labeling upload, reviewed dataset export, confirmed fine-tuning, and matched before/after eval.
import type { Api } from '$lib/api/client';
import type {
  Augment, Compute, CreateRunOptions, Dataset, Device, LabelDatasetRequest, LabelImage, LabelImagesAdded,
  LabelImagesQuery, LabelJob, LabelSplitStrategy, LabelSplitSummary, Model, Optimizer, Run, SkippedImage,
  Split, TrainConfig, UploadImageMeta, ValReport,
} from '$lib/api/types';
import { UPLOAD_MAX_BOXES_PER_IMAGE, type UploadProgress } from '$lib/api/upload';
import { DEFAULT_DHASH_THRESHOLD, formatDhash } from './dhash';
import {
  compareBeforeAfter, type BeforeAfterComparison, type CandidateFrame, type EvalRunSnapshot, type EvalSplitRole,
} from './ranking';
import { encodedFrameName, type SelectedVideoFrame } from './scanner';

interface UploadModelInfo {
  modelId?: string | null; modelName?: string | null; compareModelId?: string | null; compareModelName?: string | null;
}
export interface UploadFrameOptions extends UploadModelInfo { fileName?: string; blob?: Blob; }
export interface PreparedFrameUpload { file: File; meta: UploadImageMeta; }

export interface UploadVideoSelectionOptions extends UploadModelInfo {
  existingJobId?: string; jobName?: string; classes?: readonly string[]; instructions?: string;
  selectedFrames: readonly SelectedVideoFrame[]; representativeFrames?: readonly SelectedVideoFrame[];
  /** When `false` (default), throws `ReservedTestUploadConflictError` if any reserved `test` frame is skipped on ingest. */
  allowSkippedTest?: boolean;
  onProgress?: (p: UploadProgress) => void; signal?: AbortSignal;
}

export interface UploadVideoSelectionResult {
  job: LabelJob; added: LabelImagesAdded; uploadedFiles: string[];
  skippedTestFrames: SkippedImage[]; testUploadConflict: string | null; warnings: string[];
}

/** Thrown when one or more reserved `test` holdout frames are skipped during ingest (e.g. byte collision with an existing job image). */
export class ReservedTestUploadConflictError extends Error {
  constructor(
    message: string,
    readonly skippedTestFrames: readonly SkippedImage[],
    readonly added: LabelImagesAdded,
    readonly job: LabelJob,
  ) { super(message); this.name = 'ReservedTestUploadConflictError'; }
}

/** Thrown when `reviewed_only` export is attempted while reserved `test` holdout frames remain unreviewed in the job. */
export class UnreviewedTestHoldoutError extends Error {
  constructor(message: string, readonly unreviewedTestImages: readonly LabelImage[], readonly jobId: string) {
    super(message); this.name = 'UnreviewedTestHoldoutError';
  }
}

export interface VideoDatasetRequestOptions {
  name?: string | null; valFraction?: number; seed?: number; reviewedOnly?: boolean;
  splitStrategy?: LabelSplitStrategy; guardGapSec?: number | null; dedupDhashDistance?: number | null;
  dedupLocalLuma?: boolean | null; valClips?: readonly string[]; testClips?: readonly string[];
  refuseDiscardingTestHoldout?: boolean;
}

export interface ExportReviewedDatasetResult { preview: LabelSplitSummary; dataset: Dataset; }

export interface FineTuneConfigOptions {
  name: string; datasetId: string; baseModel: Pick<Model, 'id' | 'arch' | 'imgsz'>;
  epochs?: number; batch?: number; imgsz?: number; device?: Device; optimizer?: Optimizer;
  lr0?: number; augment?: Partial<Augment>; seed?: number; amp?: boolean; head?: 'o2m' | 'o2o'; compute?: Compute | null;
}

export interface WaitForRunOptions { signal?: AbortSignal; pollIntervalMs?: number; onUpdate?: (run: Run) => void; }

export interface EvaluateBeforeAfterOptions {
  datasetId: string; beforeModelId: string; afterModelId: string; split?: Split;
  imgsz?: number; conf?: number; iou?: number; presetOrResolutionNote?: string | null; signal?: AbortSignal;
}

export interface EvaluateBeforeAfterResult {
  split: Split; splitRole: EvalSplitRole; settings: { imgsz: number; conf: number; iou: number };
  beforeReport: ValReport; afterReport: ValReport; beforeSnapshot: EvalRunSnapshot; afterSnapshot: EvalRunSnapshot;
  comparison: BeforeAfterComparison;
}

export const DEFAULT_FINETUNE_AUGMENT: Augment = {
  mosaic: 0.5, mixup: 0, hsv: [0.015, 0.5, 0.35], fliplr: 0.5, scale: 0.35, translate: 0.1, close_mosaic: 5,
};

const TERMINAL_RUN_STATUSES = new Set<Run['status']>(['completed', 'failed', 'stopped']);
const isSelectedFrame = (v: SelectedVideoFrame | CandidateFrame): v is SelectedVideoFrame => 'candidate' in v && 'blob' in v;

/** Formats the conflict explanation shown when reserved test frames are skipped during upload. */
export function reservedTestConflictMessage(skipped: readonly SkippedImage[], prefix = 'Reserved test holdout conflict'): string {
  const details = skipped.map((s) => `${s.file} (${s.reason})`).join('; ');
  return `${prefix}: ${skipped.length} reserved test ${skipped.length === 1 ? 'frame was' : 'frames were'} skipped on ingest (${details}). Existing labels were not modified; use a separate job or remove duplicate non-test frames before exporting.`;
}

/** Streams pages of a labeling job's images to `onPage`, returning `false` if `shouldContinue` becomes false. */
export async function forEachLabelImagePage(
  api: Pick<Api, 'labelImages'>,
  jobId: string,
  onPage: (images: readonly LabelImage[]) => void,
  opts: { query?: Omit<LabelImagesQuery, 'offset' | 'limit'>; signal?: AbortSignal; shouldContinue?: () => boolean } = {},
): Promise<boolean> {
  for (let offset = 0; ;) {
    const page = await api.labelImages(jobId, { ...opts.query, offset, limit: 1000 }, opts.signal);
    if (opts.shouldContinue && !opts.shouldContinue()) return false;
    onPage(page.images);
    offset += page.images.length;
    if (offset >= page.total || page.images.length === 0) break;
  }
  return true;
}

/** Maps a selected video frame (or `CandidateFrame` + `blob`) into a `File` + PR #1236 `UploadImageMeta` pair. */
export function toUploadMeta(frame: SelectedVideoFrame | CandidateFrame, opts?: UploadFrameOptions): PreparedFrameUpload {
  const candidate = isSelectedFrame(frame) ? frame.candidate : frame;
  const blob = opts?.blob ?? (isSelectedFrame(frame) ? frame.blob : undefined);
  if (!blob) throw new Error(`toUploadMeta requires a Blob for frame "${candidate.id}".`);
  const fileName = opts?.fileName ?? (isSelectedFrame(frame) ? frame.fileName : encodedFrameName(candidate, blob));
  const validScored = candidate.boxes.flatMap((b, idx) => {
    const { class: cls, x1, y1, x2, y2 } = b;
    if (![x1, y1, x2, y2].every(Number.isFinite)) return [];
    const cx1 = Math.min(candidate.width, Math.max(0, Math.min(x1, x2)));
    const cy1 = Math.min(candidate.height, Math.max(0, Math.min(y1, y2)));
    const cx2 = Math.min(candidate.width, Math.max(0, Math.max(x1, x2)));
    const cy2 = Math.min(candidate.height, Math.max(0, Math.max(y1, y2)));
    return cx2 - cx1 >= 1 && cy2 - cy1 >= 1
      ? [{ idx, score: Number.isFinite(b.score) ? b.score : -Infinity, box: { class: cls, x1: cx1, y1: cy1, x2: cx2, y2: cy2 } }]
      : [];
  });
  if (validScored.length > UPLOAD_MAX_BOXES_PER_IMAGE) {
    validScored.sort((a, b) => b.score - a.score || a.idx - b.idx);
    validScored.length = UPLOAD_MAX_BOXES_PER_IMAGE;
  }
  const boxes = validScored.map((v) => v.box);
  return {
    file: new File([blob], fileName, { type: blob.type || 'image/jpeg' }),
    meta: {
      file: fileName, boxes,
      provenance: {
        clip: candidate.clip, timestamp_ms: candidate.timestampMs, frame_index: candidate.frameIndex,
        model_id: opts?.modelId ?? null, model_name: opts?.modelName ?? null,
        compare_model_id: opts?.compareModelId ?? null, compare_model_name: opts?.compareModelName ?? null,
        reasons: [...candidate.reasons], detail: candidate.detail || null, score: candidate.priorityScore,
        dhash: formatDhash(candidate.dhash), proposed_boxes: boxes.length, split_hint: candidate.splitHint,
      },
    },
  };
}

/** Compute the same test-first order and case-insensitive filenames for upload and partial retry. */
function planFrameUploads(selectedFrames: readonly SelectedVideoFrame[], representativeFrames: readonly SelectedVideoFrame[]) {
  const seen = new Set<string>(), usedNames = new Set<string>();
  const ordered: { frame: SelectedVideoFrame; isReservedTest: boolean; fileName: string }[] = [];
  const push = (frame: SelectedVideoFrame, isReservedTest: boolean) => {
    if (seen.has(frame.candidate.id)) return;
    seen.add(frame.candidate.id);
    let name = frame.fileName;
    if (usedNames.has(name.toLowerCase())) {
      const dot = name.lastIndexOf('.');
      const [stem, ext] = dot > 0 ? [name.slice(0, dot), name.slice(dot)] : [name, ''];
      for (let k = 2; usedNames.has(name.toLowerCase()); k++) name = `${stem}-${k}${ext}`;
    }
    usedNames.add(name.toLowerCase());
    ordered.push({ frame, isReservedTest, fileName: name });
  };
  for (const frame of representativeFrames) push(frame, true);
  for (const frame of selectedFrames) if (frame.candidate.splitHint === 'test') push(frame, true);
  for (const frame of selectedFrames) if (frame.candidate.splitHint !== 'test') push(frame, false);
  return ordered;
}

/**
 * Recover the unsent tail in upload order and surface skipped holdouts from acknowledged chunks.
 * Rebuild filenames with the full plan so collisions across the chunk boundary resolve identically.
 */
export function partitionIncompleteUpload(
  selectedFrames: readonly SelectedVideoFrame[],
  representativeFrames: readonly SelectedVideoFrame[],
  unsent: number,
  skipped: readonly SkippedImage[],
) {
  const ordered = planFrameUploads(selectedFrames, representativeFrames);
  const splitAt = ordered.length - Math.max(0, Math.min(ordered.length, Math.floor(unsent)));
  const sentReservedNames = new Set(ordered.slice(0, splitAt).filter((x) => x.isReservedTest).map((x) => x.fileName));
  const tail = ordered.slice(splitAt);
  return {
    remainingRepresentativeFrames: tail.filter((x) => x.isReservedTest).map((x) => x.frame),
    remainingSelectedFrames: tail.filter((x) => !x.isReservedTest).map((x) => x.frame),
    skippedTestFrames: skipped.filter((s) => sentReservedNames.has(s.file)),
  };
}

/**
 * Creates (or appends to) a labeling job and uploads frames with full provenance and box proposals.
 * Always uploads reserved `test` holdout frames FIRST (before `val`/`train`) so job-level SHA-256
 * deduplication never lets a colliding training frame evict a reserved test frame on ingest.
 * Never rewrites existing reviewed labels; surfaces or throws `ReservedTestUploadConflictError` if any reserved test frame is skipped.
 */
export async function uploadVideoSelectionToJob(
  api: Pick<Api, 'createLabelJob' | 'addLabelImages'>,
  opts: UploadVideoSelectionOptions,
): Promise<UploadVideoSelectionResult> {
  if (opts.signal?.aborted) throw new DOMException('Upload aborted.', 'AbortError');
  let jobId = opts.existingJobId?.trim();
  if (!jobId) {
    const jobName = opts.jobName?.trim();
    if (!jobName) throw new Error('uploadVideoSelectionToJob requires either `existingJobId` or a non-empty `jobName`.');
    if (!opts.classes?.length) throw new Error('uploadVideoSelectionToJob requires at least one class when creating a new job.');
    jobId = (await api.createLabelJob({ name: jobName, classes: [...opts.classes], instructions: opts.instructions ?? '' }, opts.signal)).id;
    if (opts.signal?.aborted) throw new DOMException('Upload aborted.', 'AbortError');
  }

  const orderedFrames = planFrameUploads(opts.selectedFrames, opts.representativeFrames ?? []);
  const reservedTestNames = new Set<string>(), files: File[] = [], metas: UploadImageMeta[] = [];
  const { modelId, modelName, compareModelId, compareModelName } = opts;
  for (const { frame, isReservedTest, fileName } of orderedFrames) {
    if (isReservedTest) reservedTestNames.add(fileName);
    const prepared = toUploadMeta(frame, { fileName, modelId, modelName, compareModelId, compareModelName });
    files.push(prepared.file); metas.push(prepared.meta);
  }
  if (opts.signal?.aborted) throw new DOMException('Upload aborted.', 'AbortError');

  const added = await api.addLabelImages(jobId, files, opts.onProgress, metas, opts.signal);
  const skippedTestFrames = added.skipped.filter((s) => reservedTestNames.has(s.file));
  const warnings: string[] = [];
  let testUploadConflict: string | null = null;
  if (skippedTestFrames.length > 0) {
    testUploadConflict = reservedTestConflictMessage(skippedTestFrames);
    warnings.push(testUploadConflict);
    if (!opts.allowSkippedTest) throw new ReservedTestUploadConflictError(testUploadConflict, skippedTestFrames, added, added.job);
  }
  return { job: added.job, added, uploadedFiles: files.map((f) => f.name), skippedTestFrames, testUploadConflict, warnings };
}

/** Builds a PR #1236 `LabelDatasetRequest` with safe temporal-block anti-leakage defaults. */
export function buildVideoDatasetRequest(opts?: VideoDatasetRequestOptions): LabelDatasetRequest {
  const splitStrategy = opts?.splitStrategy ?? 'temporal_blocks';
  return {
    ...(opts?.name !== undefined ? { name: opts.name } : {}),
    val_fraction: opts?.valFraction ?? 0.2,
    ...(opts?.seed !== undefined ? { seed: opts.seed } : {}),
    reviewed_only: opts?.reviewedOnly ?? true,
    split_strategy: splitStrategy,
    ...(splitStrategy === 'temporal_blocks'
      ? { guard_gap_s: opts?.guardGapSec === undefined ? 15 : opts.guardGapSec }
      : opts?.guardGapSec !== undefined ? { guard_gap_s: opts.guardGapSec } : {}),
    dedup_dhash_distance: opts?.dedupDhashDistance === undefined ? DEFAULT_DHASH_THRESHOLD : opts.dedupDhashDistance,
    dedup_local_luma: opts?.dedupLocalLuma === undefined ? true : opts.dedupLocalLuma,
    ...(opts?.valClips?.length ? { val_clips: [...opts.valClips] } : {}),
    ...(opts?.testClips?.length ? { test_clips: [...opts.testClips] } : {}),
    ...(opts?.refuseDiscardingTestHoldout ? { refuse_discarding_test_holdout: true } : {}),
  };
}

/**
 * Previews a labeling job split, refuses export when reserved untouched `test` frames are still unreviewed
 * under `reviewed_only` (preventing reviewed train duplicates from bypassing leakage dedup) or when
 * `train_images <= 0`, and exports the reviewed dataset.
 */
export async function exportReviewedVideoDataset(
  api: Pick<Api, 'previewLabelDataset' | 'createLabelDataset' | 'labelImages'>,
  jobId: string,
  req: LabelDatasetRequest = buildVideoDatasetRequest(),
  signal?: AbortSignal,
): Promise<ExportReviewedDatasetResult> {
  if (req.reviewed_only && (req.split_strategy ?? 'random') === 'temporal_blocks') {
    const testClips = new Set((req.test_clips ?? []).map((s) => s.trim()).filter(Boolean));
    const valClips = new Set((req.val_clips ?? []).map((s) => s.trim()).filter(Boolean));
    const unreviewedTest: LabelImage[] = [];
    await forEachLabelImagePage(api, jobId, (images) => {
      for (const im of images) {
        const clip = im.provenance?.clip?.trim() ?? '';
        if ((clip !== '' && testClips.has(clip)) || (im.provenance?.split_hint === 'test' && !(clip !== '' && valClips.has(clip)))) {
          unreviewedTest.push(im);
        }
      }
    }, { query: { reviewed: false }, signal });
    if (unreviewedTest.length > 0) {
      const sample = unreviewedTest.slice(0, 3).map((im) => im.file).join(', ');
      const extra = unreviewedTest.length > 3 ? ` (+${unreviewedTest.length - 3} more)` : '';
      throw new UnreviewedTestHoldoutError(
        `Cannot export dataset from job "${jobId}": ${unreviewedTest.length} reserved untouched test ${unreviewedTest.length === 1 ? 'frame is' : 'frames are'} still unreviewed (${sample}${extra}). Review or remove reserved test frames before exporting so cross-split deduplication and guard gaps protect the test holdout.`,
        unreviewedTest, jobId,
      );
    }
  }
  const preview = await api.previewLabelDataset(jobId, req, signal);
  if (preview.train_images <= 0) {
    const reasons: string[] = [];
    if (preview.reviewed_only && preview.excluded_unreviewed > 0) {
      reasons.push(`${preview.excluded_unreviewed} labeled image${preview.excluded_unreviewed === 1 ? '' : 's'} still unreviewed`);
    }
    if (preview.excluded_unlabeled > 0) reasons.push(`${preview.excluded_unlabeled} unlabeled`);
    if (preview.excluded_near_duplicates > 0) reasons.push(`${preview.excluded_near_duplicates} near-duplicates`);
    if (preview.excluded_guard_gap > 0) reasons.push(`${preview.excluded_guard_gap} inside guard gap`);
    throw new Error(`Cannot export dataset from job "${jobId}": 0 training images eligible${reasons.length ? ` (${reasons.join(', ')})` : ''}.`);
  }
  if (signal?.aborted) throw new DOMException('Export aborted.', 'AbortError');
  return { preview, dataset: await api.createLabelDataset(jobId, req, signal) };
}

/** Builds a safe fine-tuning `TrainConfig` starting from a base model checkpoint (does NOT start training). */
export function buildFineTuneTrainConfig(opts: FineTuneConfigOptions): TrainConfig {
  return {
    name: opts.name.trim(), dataset_id: opts.datasetId, arch: opts.baseModel.arch,
    epochs: Math.max(1, Math.floor(opts.epochs ?? 20)), batch: Math.max(1, Math.floor(opts.batch ?? 16)),
    imgsz: Math.max(32, Math.floor(opts.imgsz ?? opts.baseModel.imgsz)), device: opts.device ?? 'auto',
    optimizer: opts.optimizer ?? 'auto', lr0: opts.lr0 ?? 0.001, weights: opts.baseModel.id,
    augment: { ...DEFAULT_FINETUNE_AUGMENT, ...opts.augment }, seed: Math.floor(opts.seed ?? 42),
    ...(opts.amp !== undefined ? { amp: opts.amp } : {}),
    ...(opts.head !== undefined ? { head: opts.head } : {}),
    ...(opts.compute !== undefined ? { compute: opts.compute } : {}),
  };
}

/** Launches a prepared fine-tuning run ONLY after explicit user confirmation (`confirmed === true`). */
export function startConfirmedFineTune(api: Pick<Api, 'createRun'>, config: TrainConfig, confirmed: boolean, opts?: CreateRunOptions): Promise<Run> {
  if (confirmed !== true) {
    return Promise.reject(new Error('Fine-tuning requires explicit confirmation (`confirmed === true`) before launching a training run.'));
  }
  return api.createRun(config, opts);
}

/** Waits for a training run to reach a terminal state via SSE events + poll check, cleaning up on completion or abort. */
export async function waitForTrainingRun(api: Pick<Api, 'run' | 'runEvents'>, runId: string, opts?: WaitForRunOptions): Promise<Run> {
  const signal = opts?.signal;
  const abortedErr = () => new DOMException('Waiting for training run was aborted.', 'AbortError');
  if (signal?.aborted) throw abortedErr();
  const initial = await api.run(runId, signal);
  if (signal?.aborted) throw abortedErr();
  opts?.onUpdate?.(initial);
  if (TERMINAL_RUN_STATUSES.has(initial.status)) return initial;

  return new Promise<Run>((resolve, reject) => {
    let settled = false, checking = false, closeStream: (() => void) | null = null, timer: ReturnType<typeof setInterval> | null = null;
    const cleanup = () => {
      if (timer !== null) { clearInterval(timer); timer = null; }
      if (closeStream) { closeStream(); closeStream = null; }
      signal?.removeEventListener('abort', onAbort);
    };
    const finish = (run?: Run, err?: unknown) => {
      if (settled) return;
      settled = true; cleanup();
      if (err !== undefined) reject(err); else resolve(run!);
    };
    const pollNow = async () => {
      if (settled || checking) return;
      checking = true;
      try {
        const cur = await api.run(runId, signal);
        if (settled) return;
        opts?.onUpdate?.(cur);
        if (TERMINAL_RUN_STATUSES.has(cur.status)) finish(cur);
      } catch (err) { if (!settled) finish(undefined, err); }
      finally { checking = false; }
    };
    const onAbort = () => finish(undefined, abortedErr());
    signal?.addEventListener('abort', onAbort, { once: true });
    closeStream = api.runEvents(runId, {
      status: (ev) => { if (TERMINAL_RUN_STATUSES.has(ev.status)) void pollNow(); },
      epoch: () => void pollNow(),
      reconnect: () => void pollNow(),
    });
    if (settled) return cleanup();
    timer = setInterval(() => void pollNow(), Math.max(50, opts?.pollIntervalMs ?? 500));
  });
}

function splitBoxesForReport(dataset: Dataset, report: ValReport): number {
  const perClass = report.thresholds?.per_class;
  if (perClass) return perClass.filter((c) => c.class >= 0 && c.class < dataset.classes.length).reduce((acc, c) => acc + c.truths, 0);
  const totalImages = dataset.splits.train + dataset.splits.val + dataset.splits.test;
  return dataset.stats && totalImages > 0 ? Math.round(dataset.stats.boxes * (report.images / totalImages)) : 0;
}

function toEvalSnapshot(
  model: Model, dataset: Dataset, report: ValReport, splitRole: EvalSplitRole,
  conf: number, iou: number, presetOrResolutionNote: string | null, datasetRevision?: string | null,
): EvalRunSnapshot {
  return {
    modelId: model.id, modelName: model.name, split: report.split, splitRole, imgsz: report.imgsz, conf, iou,
    images: report.images, boxes: splitBoxesForReport(dataset, report),
    map50: report.val.map50, map50_95: report.val.map50_95, precision: report.val.precision, recall: report.val.recall,
    perClass: report.val.per_class.map((c) => ({
      class: c.class, name: dataset.classes[c.class] ?? model.classes[c.class] ?? `class ${c.class}`,
      map50: c.map50, map50_95: c.map50_95, precision: c.precision, recall: c.recall,
    })),
    ...(datasetRevision !== undefined ? { datasetRevision } : {}),
    ...(report.effective !== undefined ? { effective: report.effective } : {}),
    presetOrResolutionNote,
  };
}

/**
 * Evaluates before and after models on the exact same dataset split with explicitly pinned
 * `imgsz`, `conf`, and `iou` (preferring untouched `test` when available), verifying identical
 * evaluation inputs via each `ValReport.dataset_revision`, and returns an honest delta report.
 */
export async function evaluateBeforeAfterModels(api: Pick<Api, 'dataset' | 'model' | 'valModel'>, opts: EvaluateBeforeAfterOptions): Promise<EvaluateBeforeAfterResult> {
  if (typeof api.valModel !== 'function') throw new Error('This API client does not support `/api/val` (`valModel`).');
  const [dataset, beforeModel, afterModel] = await Promise.all([
    api.dataset(opts.datasetId, opts.signal), api.model(opts.beforeModelId, opts.signal), api.model(opts.afterModelId, opts.signal),
  ]);
  const split: Split = opts.split ?? (dataset.splits.test > 0 ? 'test' : dataset.splits.val > 0 ? 'val' : 'train');
  const splitRole: EvalSplitRole = split === 'test' ? 'untouched_test' : split === 'val' ? 'checkpoint_val' : 'train';
  const imgsz = Math.max(32, Math.floor(opts.imgsz ?? beforeModel.imgsz)), conf = opts.conf ?? 0.001, iou = opts.iou ?? 0.7;
  const note = opts.presetOrResolutionNote ?? `Pinned matched eval (imgsz=${imgsz}, conf=${conf}, iou=${iou})`;
  const beforeReport = await api.valModel({ model_id: beforeModel.id, dataset_id: dataset.id, split, imgsz, conf, iou }, opts.signal);
  const afterReport = await api.valModel({ model_id: afterModel.id, dataset_id: dataset.id, split, imgsz, conf, iou }, opts.signal);
  const beforeSnapshot = toEvalSnapshot(beforeModel, dataset, beforeReport, splitRole, conf, iou, note, beforeReport.dataset_revision ?? null);
  const afterSnapshot = toEvalSnapshot(afterModel, dataset, afterReport, splitRole, conf, iou, note, afterReport.dataset_revision ?? null);
  return { split, splitRole, settings: { imgsz, conf, iou }, beforeReport, afterReport, beforeSnapshot, afterSnapshot, comparison: compareBeforeAfter(beforeSnapshot, afterSnapshot) };
}
