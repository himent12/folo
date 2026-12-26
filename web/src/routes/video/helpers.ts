// Pure formatting, capability, badge mapping, and synthetic demo fixture helpers for Video Active Learning.
import type { LabelImage, LabelImagesAdded, LabelJob, Split, SystemInfo } from '$lib/api/types';
import { createLoopedStressSource, createSyntheticVideoSource, type SyntheticVideoSource } from '$lib/video/fixtures';
import { describeEffectiveMismatch, effectiveSettingsMatch } from '$lib/video/effective';
import type { BeforeAfterVerdict, EvalSplitRole } from '$lib/video/ranking';
import type { ClipRole } from '$lib/video/sampling';
import type { ScanPhase, SelectedVideoFrame, VideoFrameSource } from '$lib/video/scanner';
import type { SelectionReason } from '$lib/video/signals';

export { describeEffectiveMismatch, effectiveSettingsMatch };
export { isAbortError as isAbort } from '$lib/video/scanner';

export const VIDEO_PROVENANCE_FEATURE = 'label_provenance';
export const VIDEO_SPLITS_FEATURE = 'label_video_splits';
export const VIDEO_RANDOM_HOLDOUT_GUARD_FEATURE = 'label_random_holdout_guard';
export const RESERVED_TEST_WARN_RE = /^\d+ reserved untouched test frame(?:\(s\)|s)? (?:is|are) still unreviewed\b/;
/** Non-empty sentinel value for "None / placeholder" `<Select>` options so HTML `<option>` never falls back to label text. */
export const NONE_OPTION = '__none__';

export type VideoFeatureState = 'confirmed' | 'unsupported' | 'pending';
export type VideoStep = 'footage' | 'queue' | 'finetune' | 'eval';
export type RuntimeChoice = 'server' | 'webgpu' | 'cpu';
export type ReasonFilter = 'all' | SelectionReason;
export type SplitFilter = 'all' | Split;
export type BadgeTone = 'neutral' | 'accent' | 'success' | 'warning' | 'danger' | 'info' | 'outline';

export interface LaunchedRunContext {
  jobId: string; datasetId: string; datasetName: string; datasetSplits: { train: number; val: number; test: number };
  baseModelId: string; baseModelName: string; baseModelArch: string; imgsz: number;
}
export interface EvalResultContext {
  datasetId: string; datasetName: string; beforeModelId: string; beforeModelName: string; afterModelId: string; afterModelName: string;
}
export interface ScanModelMeta {
  readonly modelId: string | null; readonly modelName: string | null; readonly modelClasses: readonly string[];
  readonly compareModelId: string | null; readonly compareModelName: string | null;
}
export interface PartialUploadRecovery {
  readonly scanGen: number; readonly modelMeta: ScanModelMeta; readonly job: LabelJob;
  readonly added: readonly LabelImage[]; readonly skipped: readonly LabelImagesAdded['skipped'][number][];
  readonly remainingRepresentativeFrames: readonly SelectedVideoFrame[];
  readonly remainingSelectedFrames: readonly SelectedVideoFrame[];
  readonly unsentCount: number; readonly cause: unknown;
}
export interface ClipEntry {
  id: string; clip: string; durationMs: number; width: number; height: number; fps: number | null;
  role: ClipRole; source: VideoFrameSource | null; file: File | null; loading: boolean; error: string | null;
  syntheticKind: 'none' | 'three_clip_demo' | 'looped_stress';
}

const featureList = (system: SystemInfo | undefined, hubFeatures: readonly string[] | null) =>
  system ? (system.features ?? []) : hubFeatures;

/** Returns true iff the server positively advertises `feature`. */
export const hasVideoFeature = (system: SystemInfo | undefined, hubFeatures: readonly string[] | null, feature: string): boolean => {
  const list = featureList(system, hubFeatures);
  return Array.isArray(list) && list.includes(feature);
};

/** Positively confirms `label_provenance` and `label_video_splits` (`'pending'` while unknown, `'unsupported'` if absent). */
export function videoFeatureState(system: SystemInfo | undefined, hubFeatures: readonly string[] | null): VideoFeatureState {
  const list = featureList(system, hubFeatures);
  if (list === null) return 'pending';
  return list.includes(VIDEO_PROVENANCE_FEATURE) && list.includes(VIDEO_SPLITS_FEATURE) ? 'confirmed' : 'unsupported';
}

export const clampInt = (v: number, lo: number, hi: number, fallback: number): number =>
  Number.isFinite(v) ? Math.min(hi, Math.max(lo, Math.floor(v))) : fallback;
export const clampFloat = (v: number, lo: number, hi: number, fallback: number): number =>
  Number.isFinite(v) ? Math.min(hi, Math.max(lo, v)) : fallback;

export const CLIP_ROLE_OPTIONS: { value: ClipRole; label: string }[] = [
  { value: 'auto', label: 'Auto' }, { value: 'train', label: 'Train' }, { value: 'val', label: 'Val' }, { value: 'test', label: 'Untouched test' },
];
export const REASON_META: Record<SelectionReason, { label: string; tone: BadgeTone }> = {
  uncertain: { label: 'Uncertain', tone: 'warning' }, disappeared: { label: 'Disappeared', tone: 'danger' },
  disagreement: { label: 'Disagreement', tone: 'info' }, empty_frame: { label: 'Empty frame', tone: 'outline' },
  representative_holdout: { label: 'Untouched test', tone: 'accent' },
};
export const SPLIT_META: Record<Split, { label: string; tone: BadgeTone }> = {
  train: { label: 'Train', tone: 'neutral' }, val: { label: 'Val', tone: 'info' }, test: { label: 'Test', tone: 'accent' },
};
export const PHASE_LABEL: Record<ScanPhase, string> = {
  planning: 'Planning samples', scanning: 'Scanning frames', ranking: 'Ranking candidates',
  encoding: 'Encoding frames', done: 'Scan complete', cancelled: 'Cancelled',
};
export const VERDICT_META: Record<BeforeAfterVerdict, { label: string; tone: BadgeTone }> = {
  improved: { label: 'Improved', tone: 'success' }, regressed: { label: 'Regressed', tone: 'danger' },
  mixed: { label: 'Mixed', tone: 'warning' }, unchanged: { label: 'Unchanged', tone: 'neutral' }, unmatched: { label: 'Unmatched', tone: 'danger' },
};
export const SPLIT_ROLE_LABEL: Record<EvalSplitRole | 'mixed', string> = {
  untouched_test: 'Untouched test holdout', checkpoint_val: 'Checkpoint validation (val)', train: 'Training split', mixed: 'Mixed splits',
};

const pad2 = (n: number) => String(n).padStart(2, '0');

/** Formats milliseconds as `mm:ss.s` (or `h:mm:ss.s` when >= 1 hour). */
export function formatTimestampMs(ms: number): string {
  if (!Number.isFinite(ms) || ms <= 0) return '00:00.0';
  const tenths = Math.round(ms / 100), totalSec = Math.floor(tenths / 10);
  const h = Math.floor(totalSec / 3600), m = Math.floor((totalSec % 3600) / 60), s = `${pad2(totalSec % 60)}.${tenths % 10}`;
  return h > 0 ? `${h}:${pad2(m)}:${s}` : `${pad2(m)}:${s}`;
}

/** Formats clip duration milliseconds concisely as `m:ss` or `h:mm:ss`. */
export function formatClipDuration(ms: number): string {
  if (!Number.isFinite(ms) || ms <= 0) return '0:00';
  const totalSec = Math.round(ms / 1000), h = Math.floor(totalSec / 3600), m = Math.floor((totalSec % 3600) / 60), s = pad2(totalSec % 60);
  return h > 0 ? `${h}:${pad2(m)}:${s}` : `${m}:${s}`;
}

/** Formats a signed metric delta in percentage points (`+4.2 pp`, `-1.5 pp`). */
export function formatSignedPp(delta: number | null | undefined): string {
  if (delta == null || !Number.isFinite(delta)) return '—';
  const pp = delta * 100, fixed = Math.abs(pp) < 0.05 ? '0.0' : pp.toFixed(1);
  return pp > 0.049 ? `+${fixed} pp` : `${fixed} pp`;
}

/** Derives a clean default job or dataset name from the first clip name. */
export const suggestVideoJobName = (clipName: string | undefined): string =>
  `${(clipName ?? 'video').replace(/\.[^.]+$/, '').replace(/[^A-Za-z0-9._-]+/g, '-').replace(/^-+|-+$/g, '').slice(0, 48) || 'video'}-review`;

/** Creates 3 independent synthetic fixed-camera court clips (auto split into train / val / untouched test). */
export function createDemoThreeClips(): SyntheticVideoSource[] {
  const player = (id: number, x0: number, y0: number, vx: number, vy: number, dropRangesMs?: [number, number][]) =>
    ({ id, class: 0, name: 'player', x0, y0, vx, vy, width: 28, height: 48, ...(dropRangesMs ? { dropRangesMs } : {}) });
  return [
    createSyntheticVideoSource({ clip: 'court-demo-train.mp4', durationMs: 10_000, fps: 6, subjects: [player(1, 180, 175, 22, 3, [[3800, 4200]]), player(2, 540, 215, -18, -2)] }),
    createSyntheticVideoSource({ clip: 'court-demo-val.mp4', durationMs: 10_000, fps: 6, subjects: [player(10, 150, 195, 26, -1), player(11, 610, 220, -20, 2)] }),
    createSyntheticVideoSource({ clip: 'court-demo-test.mp4', durationMs: 10_000, fps: 6, subjects: [player(20, 130, 180, 30, 2)] }),
  ];
}

/** Creates a 30-minute repeated-loop synthetic stress source for verifying bounded sampling and dedup. */
export const createDemoLoopedStressClip = (): SyntheticVideoSource =>
  createLoopedStressSource({ clip: 'court-loop-30min-demo.webm', loopDurationMs: 30_000, totalDurationMs: 1_800_000, fps: 6 });
