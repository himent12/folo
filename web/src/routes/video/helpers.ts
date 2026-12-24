// Pure formatting, capability, badge mapping, and synthetic demo fixture helpers for Video Active Learning.
import type { LabelImage, LabelImagesAdded, LabelJob, Split, SystemInfo } from '$lib/api/types';
import { createLoopedStressSource, createSyntheticVideoSource, type SyntheticVideoSource } from '$lib/video/fixtures';
import { describeEffectiveMismatch, effectiveSettingsMatch } from '$lib/video/effective';
import type { BeforeAfterVerdict, EvalSplitRole } from '$lib/video/ranking';
import type { ClipRole } from '$lib/video/sampling';
import type { ScanPhase, SelectedVideoFrame, VideoFrameSource } from '$lib/video/scanner';
import type { SelectionReason } from '$lib/video/signals';

export { describeEffectiveMismatch, effectiveSettingsMatch };

export const VIDEO_PROVENANCE_FEATURE = 'label_provenance';
export const VIDEO_SPLITS_FEATURE = 'label_video_splits';
export const VIDEO_RANDOM_HOLDOUT_GUARD_FEATURE = 'label_random_holdout_guard';

export type VideoFeatureState = 'confirmed' | 'unsupported' | 'pending';

/** Returns true iff the server positively advertises `feature`. */
export function hasVideoFeature(
  system: SystemInfo | undefined,
  hubFeatures: readonly string[] | null,
  feature: string,
): boolean {
  const list = system ? (system.features ?? []) : hubFeatures;
  return Array.isArray(list) && list.includes(feature);
}

/**
 * Positively confirms that the connected server advertises both `label_provenance` and
 * `label_video_splits`. Returns `'pending'` while capabilities are still unknown (`hub.features === null`
 * and `/api/system` has not resolved) and `'unsupported'` once known to be missing.
 */
export function videoFeatureState(system: SystemInfo | undefined, hubFeatures: readonly string[] | null): VideoFeatureState {
  const list = system ? (system.features ?? []) : hubFeatures;
  if (list === null) return 'pending';
  return list.includes(VIDEO_PROVENANCE_FEATURE) && list.includes(VIDEO_SPLITS_FEATURE) ? 'confirmed' : 'unsupported';
}

export interface LaunchedRunContext {
  jobId: string;
  datasetId: string;
  datasetName: string;
  datasetSplits: { train: number; val: number; test: number };
  baseModelId: string;
  baseModelName: string;
  baseModelArch: string;
  imgsz: number;
}

export interface EvalResultContext {
  datasetId: string;
  datasetName: string;
  beforeModelId: string;
  beforeModelName: string;
  afterModelId: string;
  afterModelName: string;
}

export interface ScanModelMeta {
  readonly modelId: string | null;
  readonly modelName: string | null;
  readonly modelClasses: readonly string[];
  readonly compareModelId: string | null;
  readonly compareModelName: string | null;
}

export interface PartialUploadRecovery {
  readonly scanGen: number;
  readonly modelMeta: ScanModelMeta;
  readonly job: LabelJob;
  readonly added: readonly LabelImage[];
  readonly skipped: readonly LabelImagesAdded['skipped'][number][];
  readonly remainingRepresentativeFrames: readonly SelectedVideoFrame[];
  readonly remainingSelectedFrames: readonly SelectedVideoFrame[];
  readonly unsentCount: number;
  readonly cause: unknown;
}

/**
 * Orders frames identically to `uploadVideoSelectionToJob` (reserved test holdout first,
 * deduplicated by `candidate.id`, with matching case-insensitive filename disambiguation),
 * partitions into the acknowledged prefix and unsent tail after `UploadIncomplete`, and
 * identifies any reserved test frames that were skipped in acknowledged chunks.
 */
export function partitionIncompleteUpload(
  selectedFrames: readonly SelectedVideoFrame[],
  representativeFrames: readonly SelectedVideoFrame[],
  unsent: number,
  skipped: readonly LabelImagesAdded['skipped'][number][],
): {
  remainingRepresentativeFrames: SelectedVideoFrame[];
  remainingSelectedFrames: SelectedVideoFrame[];
  skippedTestFrames: LabelImagesAdded['skipped'][number][];
} {
  const seen = new Set<string>();
  const ordered: { frame: SelectedVideoFrame; isReservedTest: boolean; fileName: string }[] = [];
  const usedNames = new Set<string>();
  const pushOrdered = (frame: SelectedVideoFrame, isReservedTest: boolean) => {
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
  for (const frame of [...representativeFrames, ...selectedFrames.filter((f) => f.candidate.splitHint === 'test')]) {
    pushOrdered(frame, true);
  }
  for (const frame of selectedFrames) {
    if (frame.candidate.splitHint !== 'test') pushOrdered(frame, false);
  }
  const clampedUnsent = Math.max(0, Math.min(ordered.length, Math.floor(unsent)));
  const splitAt = ordered.length - clampedUnsent;
  const sentReservedNames = new Set(
    ordered.slice(0, splitAt).filter((x) => x.isReservedTest).map((x) => x.fileName),
  );
  const tail = ordered.slice(splitAt);
  return {
    remainingRepresentativeFrames: tail.filter((x) => x.isReservedTest).map((x) => x.frame),
    remainingSelectedFrames: tail.filter((x) => !x.isReservedTest).map((x) => x.frame),
    skippedTestFrames: skipped.filter((s) => sentReservedNames.has(s.file)),
  };
}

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

export const RESERVED_TEST_WARN_RE = /^\d+ reserved untouched test frame(?:\(s\)|s)? (?:is|are) still unreviewed\b/;

export const isAbort = (err: unknown): boolean =>
  (err instanceof DOMException && err.name === 'AbortError') || (err instanceof Error && err.name === 'AbortError');

export const clampInt = (v: number, lo: number, hi: number, fallback: number): number =>
  Number.isFinite(v) ? Math.min(hi, Math.max(lo, Math.floor(v))) : fallback;

export const clampFloat = (v: number, lo: number, hi: number, fallback: number): number =>
  Number.isFinite(v) ? Math.min(hi, Math.max(lo, v)) : fallback;

export type VideoStep = 'footage' | 'queue' | 'finetune' | 'eval';
export type RuntimeChoice = 'server' | 'webgpu' | 'cpu';
export type ReasonFilter = 'all' | SelectionReason;
export type SplitFilter = 'all' | Split;
export type BadgeTone = 'neutral' | 'accent' | 'success' | 'warning' | 'danger' | 'info' | 'outline';

/** Non-empty sentinel value for "None / placeholder" `<Select>` options so HTML `<option>` never falls back to label text. */
export const NONE_OPTION = '__none__';

export const CLIP_ROLE_OPTIONS: { value: ClipRole; label: string }[] = [
  { value: 'auto', label: 'Auto' },
  { value: 'train', label: 'Train' },
  { value: 'val', label: 'Val' },
  { value: 'test', label: 'Untouched test' },
];

export const REASON_META: Record<SelectionReason, { label: string; tone: BadgeTone }> = {
  uncertain: { label: 'Uncertain', tone: 'warning' },
  disappeared: { label: 'Disappeared', tone: 'danger' },
  disagreement: { label: 'Disagreement', tone: 'info' },
  empty_frame: { label: 'Empty frame', tone: 'outline' },
  representative_holdout: { label: 'Untouched test', tone: 'accent' },
};

export const SPLIT_META: Record<Split, { label: string; tone: BadgeTone }> = {
  train: { label: 'Train', tone: 'neutral' },
  val: { label: 'Val', tone: 'info' },
  test: { label: 'Test', tone: 'accent' },
};

export const PHASE_LABEL: Record<ScanPhase, string> = {
  planning: 'Planning samples',
  scanning: 'Scanning frames',
  ranking: 'Ranking candidates',
  encoding: 'Encoding frames',
  done: 'Scan complete',
  cancelled: 'Cancelled',
};

export const VERDICT_META: Record<BeforeAfterVerdict, { label: string; tone: BadgeTone }> = {
  improved: { label: 'Improved', tone: 'success' },
  regressed: { label: 'Regressed', tone: 'danger' },
  mixed: { label: 'Mixed', tone: 'warning' },
  unchanged: { label: 'Unchanged', tone: 'neutral' },
  unmatched: { label: 'Unmatched', tone: 'danger' },
};

export const SPLIT_ROLE_LABEL: Record<EvalSplitRole | 'mixed', string> = {
  untouched_test: 'Untouched test holdout',
  checkpoint_val: 'Checkpoint validation (val)',
  train: 'Training split',
  mixed: 'Mixed splits',
};

/** Formats milliseconds as `mm:ss.s` (or `h:mm:ss.s` when >= 1 hour). */
export function formatTimestampMs(ms: number): string {
  if (!Number.isFinite(ms) || ms <= 0) return '00:00.0';
  const totalTenths = Math.round(ms / 100);
  const tenths = totalTenths % 10;
  const totalSec = Math.floor(totalTenths / 10);
  const s = totalSec % 60;
  const totalMin = Math.floor(totalSec / 60);
  const m = totalMin % 60;
  const h = Math.floor(totalMin / 60);
  const secStr = `${String(s).padStart(2, '0')}.${tenths}`;
  if (h > 0) return `${h}:${String(m).padStart(2, '0')}:${secStr}`;
  return `${String(m).padStart(2, '0')}:${secStr}`;
}

/** Formats clip duration milliseconds concisely as `m:ss` or `h:mm:ss`. */
export function formatClipDuration(ms: number): string {
  if (!Number.isFinite(ms) || ms <= 0) return '0:00';
  const totalSec = Math.round(ms / 1000);
  const h = Math.floor(totalSec / 3600);
  const m = Math.floor((totalSec % 3600) / 60);
  const s = totalSec % 60;
  if (h > 0) return `${h}:${String(m).padStart(2, '0')}:${String(s).padStart(2, '0')}`;
  return `${m}:${String(s).padStart(2, '0')}`;
}

/** Formats a signed metric delta in percentage points (`+4.2 pp`, `-1.5 pp`). */
export function formatSignedPp(delta: number | null | undefined): string {
  if (delta === null || delta === undefined || !Number.isFinite(delta)) return '—';
  const pp = delta * 100;
  const fixed = Math.abs(pp) < 0.05 ? '0.0' : pp.toFixed(1);
  return pp > 0.049 ? `+${fixed} pp` : `${fixed} pp`;
}

/** Derives a clean default job or dataset name from the first clip name. */
export function suggestVideoJobName(clipName: string | undefined): string {
  const stem = (clipName ?? 'video')
    .replace(/\.[^.]+$/, '')
    .replace(/[^A-Za-z0-9._-]+/g, '-')
    .replace(/^-+|-+$/g, '')
    .slice(0, 48);
  return `${stem || 'video'}-review`;
}

/** Creates 3 independent synthetic fixed-camera court clips (auto split into train / val / untouched test). */
export function createDemoThreeClips(): SyntheticVideoSource[] {
  return [
    createSyntheticVideoSource({
      clip: 'court-demo-train.mp4',
      durationMs: 10_000,
      fps: 6,
      subjects: [
        { id: 1, class: 0, name: 'player', x0: 180, y0: 175, vx: 22, vy: 3, width: 28, height: 48, dropRangesMs: [[3800, 4200]] },
        { id: 2, class: 0, name: 'player', x0: 540, y0: 215, vx: -18, vy: -2, width: 28, height: 48 },
      ],
    }),
    createSyntheticVideoSource({
      clip: 'court-demo-val.mp4',
      durationMs: 10_000,
      fps: 6,
      subjects: [
        { id: 10, class: 0, name: 'player', x0: 150, y0: 195, vx: 26, vy: -1, width: 28, height: 48 },
        { id: 11, class: 0, name: 'player', x0: 610, y0: 220, vx: -20, vy: 2, width: 28, height: 48 },
      ],
    }),
    createSyntheticVideoSource({
      clip: 'court-demo-test.mp4',
      durationMs: 10_000,
      fps: 6,
      subjects: [
        { id: 20, class: 0, name: 'player', x0: 130, y0: 180, vx: 30, vy: 2, width: 28, height: 48 },
      ],
    }),
  ];
}

/** Creates a 30-minute repeated-loop synthetic stress source for verifying bounded sampling and dedup. */
export function createDemoLoopedStressClip(): SyntheticVideoSource {
  return createLoopedStressSource({
    clip: 'court-loop-30min-demo.webm',
    loopDurationMs: 30_000,
    totalDurationMs: 1_800_000,
    fps: 6,
  });
}
