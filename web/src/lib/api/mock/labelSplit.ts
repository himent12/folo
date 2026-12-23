// Mock labeling dataset split planner matching PR #1236: reviewed_only, temporal_blocks, guard_gap_s, and perceptual dedup.
import {
  LUMA_CELL_DIFF_THRESH,
  LUMA_GRID_LEN,
  LUMA_MAX_DIFF_CELLS,
  hammingDistance,
  lumaGridsNearDuplicate,
  parseDhash,
} from '../../video/dhash';
import type {
  LabelDatasetRequest,
  LabelImageProvenance,
  LabelImageStatus,
  LabelSplitStrategy,
  LabelSplitSummary,
  Split,
} from '../types';
import { badBody, r3 } from './util';

export interface SplitCandidateImage {
  id: string;
  file: string;
  status: LabelImageStatus;
  reviewed?: boolean;
  provenance?: LabelImageProvenance | null;
  contentKey: string;
  dhash: bigint | null;
  lumaGrid: Uint8Array | null;
}

export interface PlannedMockSplit<T extends SplitCandidateImage> {
  train: T[];
  val: T[];
  test: T[];
  summary: LabelSplitSummary;
}

function clipOf(im: SplitCandidateImage): string {
  return im.provenance?.clip?.trim() || im.file;
}

function timestampOf(im: SplitCandidateImage): number | null {
  const ts = im.provenance?.timestamp_ms;
  return typeof ts === 'number' && Number.isFinite(ts) ? ts : null;
}

function dhashOf(im: SplitCandidateImage): bigint | null {
  if (im.dhash !== null) return im.dhash;
  return im.provenance?.dhash ? parseDhash(im.provenance.dhash) : null;
}

function isNearDuplicate(
  a: SplitCandidateImage,
  b: SplitCandidateImage,
  maxDhash: number | null,
  useLocalLuma: boolean,
): boolean {
  if (a.contentKey && b.contentKey && a.contentKey === b.contentKey) return true;
  if (maxDhash === null) return false;
  const ha = dhashOf(a);
  const hb = dhashOf(b);
  if (ha === null || hb === null) return false;
  if (hammingDistance(ha, hb) > maxDhash) return false;
  if (
    useLocalLuma
    && a.lumaGrid
    && b.lumaGrid
    && a.lumaGrid.length === LUMA_GRID_LEN
    && b.lumaGrid.length === LUMA_GRID_LEN
  ) {
    return lumaGridsNearDuplicate(a.lumaGrid, b.lumaGrid, LUMA_CELL_DIFF_THRESH, LUMA_MAX_DIFF_CELLS);
  }
  return true;
}

function uniqueSorted(items: readonly string[]): string[] {
  return [...new Set(items)].sort((a, b) => (a < b ? -1 : a > b ? 1 : 0));
}

function compareByTime(a: SplitCandidateImage, b: SplitCandidateImage): number {
  const ca = clipOf(a);
  const cb = clipOf(b);
  if (ca !== cb) return ca < cb ? -1 : 1;
  const ta = timestampOf(a);
  const tb = timestampOf(b);
  if (ta !== null && tb !== null && ta !== tb) return ta - tb;
  return a.id < b.id ? -1 : a.id > b.id ? 1 : 0;
}

/** Evaluates a labeling job's images under `LabelDatasetRequest` rules without mutating job state. */
export function planMockLabelSplit<T extends SplitCandidateImage>(
  images: readonly T[],
  body: LabelDatasetRequest,
): PlannedMockSplit<T> {
  const valFraction = body.val_fraction ?? 0.2;
  if (!Number.isFinite(valFraction) || valFraction < 0 || valFraction > 0.5) {
    throw badBody('field `val_fraction`: between 0 and 0.5');
  }
  const strategy: LabelSplitStrategy = body.split_strategy ?? 'random';
  if (strategy !== 'random' && strategy !== 'temporal_blocks') {
    throw badBody(`field \`split_strategy\`: unknown variant \`${String(strategy)}\`, expected \`random\` or \`temporal_blocks\``);
  }

  const guardGapS = body.guard_gap_s === undefined ? null : body.guard_gap_s;
  if (guardGapS !== null) {
    if (!Number.isFinite(guardGapS) || guardGapS < 0 || guardGapS > 86_400) {
      throw badBody('field `guard_gap_s`: must be a finite number in 0..=86400');
    }
    if (strategy !== 'temporal_blocks') {
      throw badBody('guard_gap_s requires split_strategy "temporal_blocks"');
    }
  }

  const dedupDhash = body.dedup_dhash_distance === undefined ? null : body.dedup_dhash_distance;
  if (dedupDhash !== null && (!Number.isInteger(dedupDhash) || dedupDhash < 0 || dedupDhash > 64)) {
    throw badBody('field `dedup_dhash_distance`: integer between 0 and 64');
  }

  const useLocalLuma = body.dedup_local_luma ?? (strategy === 'temporal_blocks');
  const reviewedOnly = body.reviewed_only === true;
  const valClipSet = new Set((body.val_clips ?? []).map((s) => s.trim()).filter(Boolean));
  const testClipSet = new Set((body.test_clips ?? []).map((s) => s.trim()).filter(Boolean));
  if ((valClipSet.size > 0 || testClipSet.size > 0) && strategy !== 'temporal_blocks') {
    throw badBody('val_clips and test_clips require split_strategy "temporal_blocks"');
  }
  for (const c of testClipSet) {
    if (valClipSet.has(c)) throw badBody(`clip '${c}' cannot be listed in both val_clips and test_clips`);
  }

  let excludedUnlabeled = 0;
  let excludedUnreviewed = 0;
  const eligible: T[] = [];
  for (const im of images) {
    if (im.status !== 'labeled') {
      excludedUnlabeled++;
      continue;
    }
    if (reviewedOnly && !im.reviewed) {
      excludedUnreviewed++;
      continue;
    }
    eligible.push(im);
  }

  const warnings: string[] = [];
  let excludedNearDuplicates = 0;
  let excludedGuardGap = 0;

  let rawTest: T[] = [];
  let rawVal: T[] = [];
  let rawTrain: T[] = [];

  const hasVideoProvenance = eligible.some((i) => i.provenance != null);
  if (strategy === 'random') {
    const valCount = eligible.length > 1 ? Math.min(eligible.length - 1, Math.round(eligible.length * valFraction)) : 0;
    const splitTrain = eligible.slice(0, eligible.length - valCount);
    const splitVal = eligible.slice(eligible.length - valCount);
    if (dedupDhash !== null || hasVideoProvenance) {
      const kept: T[] = [];
      for (const im of splitTrain) {
        if (kept.some((k) => isNearDuplicate(im, k, dedupDhash, useLocalLuma))) { excludedNearDuplicates++; continue; }
        kept.push(im); rawTrain.push(im);
      }
      for (const im of splitVal) {
        if (kept.some((k) => isNearDuplicate(im, k, dedupDhash, useLocalLuma))) { excludedNearDuplicates++; continue; }
        kept.push(im); rawVal.push(im);
      }
    } else {
      rawTrain = splitTrain;
      rawVal = splitVal;
    }
    rawTest = [];
  } else {
    const unassigned: T[] = [];
    const overriddenTestClips = new Set<string>();
    for (const im of eligible) {
      const clip = clipOf(im);
      const hint = im.provenance?.split_hint ?? null;
      if (testClipSet.has(clip)) rawTest.push(im);
      else if (valClipSet.has(clip)) {
        if (hint === 'test') overriddenTestClips.add(clip);
        rawVal.push(im);
      } else if (hint === 'test') rawTest.push(im);
      else if (hint === 'val') rawVal.push(im);
      else if (hint === 'train') rawTrain.push(im);
      else unassigned.push(im);
    }
    for (const clip of [...overriddenTestClips].sort()) {
      warnings.push(`Clip '${clip}' had split_hint 'test' overridden to 'val' by val_clips.`);
    }

    if (unassigned.length > 0) {
      const byClip = new Map<string, T[]>();
      for (const im of unassigned) {
        const clip = clipOf(im);
        const list = byClip.get(clip);
        if (list) list.push(im);
        else byClip.set(clip, [im]);
      }
      const clipNames = [...byClip.keys()].sort((a, b) => (a < b ? -1 : a > b ? 1 : 0));
      if (rawVal.length === 0 && clipNames.length >= 2 && valFraction > 0) {
        const valClip = clipNames[clipNames.length - 1]!;
        for (const name of clipNames) {
          const list = byClip.get(name)!;
          if (name === valClip) rawVal.push(...list);
          else rawTrain.push(...list);
        }
      } else {
        for (const name of clipNames) {
          const list = byClip.get(name)!.sort(compareByTime);
          if (rawVal.length === 0 && valFraction > 0 && list.length >= 2) {
            const valCount = Math.max(1, Math.min(list.length - 1, Math.round(list.length * valFraction)));
            rawTrain.push(...list.slice(0, list.length - valCount));
            rawVal.push(...list.slice(list.length - valCount));
          } else {
            rawTrain.push(...list);
          }
        }
      }
    }

    // Protect reserved `test` first, then `train`, then `val` during dedup & guard-gap filtering
    // (matching the real Rust server's `splits/luma.rs` priority).
    rawTest.sort(compareByTime);
    rawTrain.sort(compareByTime);
    rawVal.sort(compareByTime);

    const guardGapMs = (guardGapS ?? 0) * 1000;
    const keptTest: T[] = [];
    const keptTrain: T[] = [];
    const keptVal: T[] = [];
    const allKept: { split: Split; im: T }[] = [];
    const runDedup = dedupDhash !== null || hasVideoProvenance;

    const tryAccept = (im: T, split: Split): boolean => {
      if (runDedup && allKept.some((k) => isNearDuplicate(im, k.im, dedupDhash, useLocalLuma))) {
        excludedNearDuplicates++;
        return false;
      }
      if (guardGapMs > 0) {
        const ts = timestampOf(im);
        const clip = clipOf(im);
        if (ts !== null) {
          for (const k of allKept) {
            if (k.split === split || clipOf(k.im) !== clip) continue;
            const kt = timestampOf(k.im);
            if (kt !== null && Math.abs(ts - kt) < guardGapMs) {
              excludedGuardGap++;
              return false;
            }
          }
        }
      }
      allKept.push({ split, im });
      if (split === 'test') keptTest.push(im);
      else if (split === 'train') keptTrain.push(im);
      else keptVal.push(im);
      return true;
    };

    for (const im of rawTest) tryAccept(im, 'test');
    for (const im of rawTrain) tryAccept(im, 'train');
    for (const im of rawVal) tryAccept(im, 'val');

    rawTest = keptTest;
    rawVal = keptVal;
    rawTrain = keptTrain;
  }

  const tagged: { split: Split; im: T }[] = [
    ...rawTest.map((im) => ({ split: 'test' as const, im })),
    ...rawVal.map((im) => ({ split: 'val' as const, im })),
    ...rawTrain.map((im) => ({ split: 'train' as const, im })),
  ];

  let minCrossGapMs: number | null = null;
  let minCrossDhash: number | null = null;
  for (let i = 0; i < tagged.length; i++) {
    const a = tagged[i]!;
    const ca = clipOf(a.im);
    const ta = timestampOf(a.im);
    const ha = dhashOf(a.im);
    for (let j = i + 1; j < tagged.length; j++) {
      const b = tagged[j]!;
      if (a.split === b.split) continue;
      const tb = timestampOf(b.im);
      if (ca === clipOf(b.im) && ta !== null && tb !== null) {
        const gap = Math.abs(ta - tb);
        if (minCrossGapMs === null || gap < minCrossGapMs) minCrossGapMs = gap;
      }
      const hb = dhashOf(b.im);
      if (ha !== null && hb !== null) {
        const dist = hammingDistance(ha, hb);
        if (minCrossDhash === null || dist < minCrossDhash) minCrossDhash = dist;
      }
    }
  }

  if (excludedUnreviewed > 0) {
    warnings.push(`Excluded ${excludedUnreviewed} unreviewed image${excludedUnreviewed === 1 ? '' : 's'} because reviewed_only is enabled.`);
  }
  if (excludedNearDuplicates > 0) {
    warnings.push(`Excluded ${excludedNearDuplicates} exact or near-duplicate image${excludedNearDuplicates === 1 ? '' : 's'} (protecting reserved test first).`);
  }
  if (excludedGuardGap > 0) {
    warnings.push(`Excluded ${excludedGuardGap} image${excludedGuardGap === 1 ? '' : 's'} within the ${guardGapS}s cross-split guard gap.`);
  }
  if (rawTrain.length === 0) {
    warnings.push('No training images remain after filtering; review more frames or adjust split settings before exporting.');
  }
  if (rawVal.length === 0 && rawTest.length === 0 && rawTrain.length > 0) {
    warnings.push('No validation or test holdout images are present in this export.');
  }

  const trainClips = uniqueSorted(rawTrain.map(clipOf));
  const valClips = uniqueSorted(rawVal.map(clipOf));
  const testClips = uniqueSorted(rawTest.map(clipOf));
  const summary: LabelSplitSummary = {
    strategy,
    reviewed_only: reviewedOnly,
    total_images: images.length,
    eligible_images: eligible.length,
    train_images: rawTrain.length,
    val_images: rawVal.length,
    test_images: rawTest.length,
    excluded_unreviewed: excludedUnreviewed,
    excluded_unlabeled: excludedUnlabeled,
    excluded_guard_gap: excludedGuardGap,
    excluded_near_duplicates: excludedNearDuplicates,
    guard_gap_s: guardGapS,
    dedup_dhash_distance: dedupDhash,
    ...(trainClips.length > 0 ? { train_clips: trainClips } : {}),
    ...(valClips.length > 0 ? { val_clips: valClips } : {}),
    ...(testClips.length > 0 ? { test_clips: testClips } : {}),
    min_cross_split_gap_s: minCrossGapMs !== null ? r3(minCrossGapMs / 1000) : null,
    min_cross_split_dhash_distance: minCrossDhash,
    ...(warnings.length > 0 ? { warnings } : {}),
  };

  return { train: rawTrain, val: rawVal, test: rawTest, summary };
}
