// Mock labeling dataset split planner matching Rust `folo-server::label::splits`:
// reviewed_only, temporal_blocks, clip overrides, guard_gap_s (before dedup, protecting test/val), and perceptual dedup.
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
  unmatchedValClips: string[];
  unmatchedTestClips: string[];
  unreviewedReservedTest: string[];
  discardedReservedTest: string[];
  summary: LabelSplitSummary;
}

type TemporalOrder = 'timestamp' | 'frame_index' | 'filename';

function clipOf(im: SplitCandidateImage): string | null {
  const c = im.provenance?.clip?.trim();
  return c ? c : null;
}

function timestampOf(im: SplitCandidateImage): number | null {
  const ts = im.provenance?.timestamp_ms;
  return typeof ts === 'number' && Number.isFinite(ts) ? ts : null;
}

function frameIndexOf(im: SplitCandidateImage): number | null {
  const idx = im.provenance?.frame_index;
  return typeof idx === 'number' && Number.isFinite(idx) ? idx : null;
}

function splitHintOf(im: SplitCandidateImage): Split | null {
  return im.provenance?.split_hint ?? null;
}

function dhashOf(im: SplitCandidateImage): bigint | null {
  if (im.dhash !== null) return im.dhash;
  return im.provenance?.dhash ? parseDhash(im.provenance.dhash) : null;
}

function valCount(n: number, frac: number): number {
  if (n <= 1 || frac <= 0) return 0;
  return Math.min(n - 1, Math.round(n * frac));
}

function validateClipList(raw: readonly string[] | undefined, field: string): string[] {
  const out: string[] = [];
  const seen = new Set<string>();
  for (const item of raw ?? []) {
    const trimmed = item.trim();
    if (!trimmed) throw badBody(`field \`${field}\`: clip names must not be empty`);
    if (!seen.has(trimmed)) {
      seen.add(trimmed);
      out.push(trimmed);
    }
  }
  return out;
}

function distinctClips<T extends SplitCandidateImage>(items: readonly T[]): string[] {
  const set = new Set<string>();
  for (const im of items) {
    const c = clipOf(im);
    if (c !== null) set.add(c);
  }
  return [...set].sort((a, b) => (a < b ? -1 : a > b ? 1 : 0));
}

function compareTemporal<T extends SplitCandidateImage>(
  order: TemporalOrder,
  a: { i: number; c: T },
  b: { i: number; c: T },
): number {
  const ca = clipOf(a.c) ?? '';
  const cb = clipOf(b.c) ?? '';
  if (ca !== cb) return ca < cb ? -1 : 1;
  if (order === 'timestamp') {
    const ta = timestampOf(a.c) ?? Number.MAX_SAFE_INTEGER;
    const tb = timestampOf(b.c) ?? Number.MAX_SAFE_INTEGER;
    if (ta !== tb) return ta - tb;
    const fa = frameIndexOf(a.c) ?? Number.MAX_SAFE_INTEGER;
    const fb = frameIndexOf(b.c) ?? Number.MAX_SAFE_INTEGER;
    if (fa !== fb) return fa - fb;
  } else if (order === 'frame_index') {
    const fa = frameIndexOf(a.c) ?? Number.MAX_SAFE_INTEGER;
    const fb = frameIndexOf(b.c) ?? Number.MAX_SAFE_INTEGER;
    if (fa !== fb) return fa - fb;
    const ta = timestampOf(a.c) ?? Number.MAX_SAFE_INTEGER;
    const tb = timestampOf(b.c) ?? Number.MAX_SAFE_INTEGER;
    if (ta !== tb) return ta - tb;
  }
  if (a.c.file !== b.c.file) return a.c.file < b.c.file ? -1 : 1;
  return a.i - b.i;
}

function pickValClips(clipCounts: ReadonlyMap<string, number>, total: number, targetVal: number): Set<string> {
  const remaining = [...clipCounts.entries()].sort((a, b) => (a[0] < b[0] ? -1 : a[0] > b[0] ? 1 : 0));
  const chosen = new Set<string>();
  let valTotal = 0;

  while (true) {
    let bestIdx = -1;
    let bestDiff = Infinity;
    let bestName = '';
    for (let i = 0; i < remaining.length; i++) {
      const [name, count] = remaining[i]!;
      if (valTotal + count >= total) continue;
      const diff = Math.abs(valTotal + count - targetVal);
      if (diff < bestDiff || (diff === bestDiff && name > bestName)) {
        bestDiff = diff;
        bestName = name;
        bestIdx = i;
      }
    }
    if (bestIdx < 0) break;
    const [name, count] = remaining[bestIdx]!;
    const nextTotal = valTotal + count;
    if (chosen.size > 0 && Math.abs(nextTotal - targetVal) >= Math.abs(valTotal - targetVal)) break;
    remaining.splice(bestIdx, 1);
    chosen.add(name);
    valTotal = nextTotal;
    if (valTotal >= targetVal) break;
  }
  return chosen;
}

function partitionTemporal<T extends SplitCandidateImage>(
  eligible: readonly T[],
  valFraction: number,
  valClips: readonly string[],
  testClips: readonly string[],
  warnings: string[],
): { train: T[]; val: T[]; test: T[]; unmatchedValClips: string[]; unmatchedTestClips: string[] } {
  const valWanted = new Set(valClips);
  const testWanted = new Set(testClips);

  // Step 1: carve out untouched `test` split (explicit `test_clips` + unlisted `split_hint: "test"` unless overridden by `val_clips`).
  const matchedTest = new Set<string>();
  const overriddenTest = new Set<string>();
  const pool: T[] = [];
  const test: T[] = [];
  for (const c of eligible) {
    const clip = clipOf(c);
    if (clip !== null && testWanted.has(clip)) {
      matchedTest.add(clip);
      test.push(c);
    } else if (splitHintOf(c) === 'test') {
      if (clip !== null && valWanted.has(clip)) {
        overriddenTest.add(clip);
        pool.push(c);
      } else {
        test.push(c);
      }
    } else {
      pool.push(c);
    }
  }
  const unmatchedTestClips: string[] = [];
  for (const clip of testClips) {
    if (!matchedTest.has(clip)) {
      unmatchedTestClips.push(clip);
      warnings.push(`Requested untouched test clip '${clip}' has no eligible images.`);
    }
  }
  for (const clip of [...overriddenTest].sort((a, b) => (a < b ? -1 : a > b ? 1 : 0))) {
    warnings.push(`Clip '${clip}' had split_hint 'test' overridden to 'val' by val_clips.`);
  }

  if (pool.length === 0) {
    warnings.push('Every eligible image belonged to the untouched test split, leaving no training images.');
    for (const clip of valClips) {
      warnings.push(`Requested held-out clip '${clip}' has no eligible images.`);
    }
    return { train: [], val: [], test, unmatchedValClips: [...valClips], unmatchedTestClips };
  }

  // Step 2: partition remaining pool into `train` and checkpoint-selection `val`.
  if (valClips.length > 0) {
    const matchedVal = new Set<string>();
    const train: T[] = [];
    const val: T[] = [];
    for (const c of pool) {
      const clip = clipOf(c);
      if (clip !== null && valWanted.has(clip)) {
        matchedVal.add(clip);
        val.push(c);
      } else {
        train.push(c);
      }
    }
    const unmatchedValClips: string[] = [];
    for (const clip of valClips) {
      if (!matchedVal.has(clip)) {
        unmatchedValClips.push(clip);
        warnings.push(`Requested held-out clip '${clip}' has no eligible images.`);
      }
    }
    if (train.length === 0) {
      warnings.push('Every eligible non-test image belonged to val_clips, leaving no training images.');
    }
    return { train, val, test, unmatchedValClips, unmatchedTestClips };
  }

  if (valFraction === 0) {
    return { train: pool, val: [], test, unmatchedValClips: [], unmatchedTestClips };
  }

  const hasValHint = pool.some((c) => splitHintOf(c) === 'val');
  const hasTrainHint = pool.some((c) => splitHintOf(c) !== 'val');
  if (hasValHint && hasTrainHint) {
    const train: T[] = [];
    const val: T[] = [];
    for (const c of pool) {
      if (splitHintOf(c) === 'val') val.push(c);
      else train.push(c);
    }
    return { train, val, test, unmatchedValClips: [], unmatchedTestClips };
  }

  const clipCounts = new Map<string, number>();
  for (const c of pool) {
    const clip = clipOf(c);
    if (clip !== null) clipCounts.set(clip, (clipCounts.get(clip) ?? 0) + 1);
  }
  const targetVal = valCount(pool.length, valFraction);
  if (clipCounts.size >= 2 && targetVal > 0) {
    const chosen = pickValClips(clipCounts, pool.length, targetVal);
    if (chosen.size > 0) {
      const train: T[] = [];
      const val: T[] = [];
      for (const c of pool) {
        const clip = clipOf(c);
        if (clip !== null && chosen.has(clip)) val.push(c);
        else train.push(c);
      }
      return { train, val, test, unmatchedValClips: [], unmatchedTestClips };
    }
  }

  let order: TemporalOrder;
  if (pool.every((c) => timestampOf(c) !== null)) {
    order = 'timestamp';
  } else if (pool.every((c) => frameIndexOf(c) !== null)) {
    order = 'frame_index';
  } else {
    if (targetVal > 0) {
      warnings.push('Frames lacked complete timestamps or frame_index; temporal_blocks fell back to filename order, which may not match video chronology.');
    }
    order = 'filename';
  }
  const ordered = pool.map((c, i) => ({ c, i })).sort((a, b) => compareTemporal(order, a, b)).map((x) => x.c);
  const splitAt = Math.max(0, ordered.length - targetVal);
  return {
    train: ordered.slice(0, splitAt),
    val: ordered.slice(splitAt),
    test,
    unmatchedValClips: [],
    unmatchedTestClips,
  };
}

function retainInPlace<T>(arr: T[], pred: (item: T) => boolean): number {
  let write = 0;
  let dropped = 0;
  for (let i = 0; i < arr.length; i++) {
    const item = arr[i]!;
    if (pred(item)) arr[write++] = item;
    else dropped++;
  }
  arr.length = write;
  return dropped;
}

function withinGuardGap(aMs: number, bMs: number, guardGapS: number): boolean {
  return Math.abs(aMs - bMs) / 1000 < guardGapS;
}

function excludeUntimedSharedClips<T extends SplitCandidateImage>(
  train: T[],
  val: T[],
  test: T[],
  warnings: string[],
): number {
  const droppedForUntimedTest = new Map<string, number>();
  const droppedUntimedByClip = new Map<string, number>();
  const droppedValForUntimedTrain = new Map<string, number>();
  const inc = (m: Map<string, number>, k: string) => m.set(k, (m.get(k) ?? 0) + 1);

  // Protect reserved `test` frames unconditionally (timed or untimed).
  const untimedTestClips = new Set<string>();
  for (const c of test) {
    const clip = clipOf(c);
    if (timestampOf(c) === null && clip !== null) untimedTestClips.add(clip);
  }
  if (untimedTestClips.size > 0) {
    for (const split of [train, val]) {
      retainInPlace(split, (c) => {
        const clip = clipOf(c);
        if (clip !== null && untimedTestClips.has(clip)) {
          inc(droppedForUntimedTest, clip);
          return false;
        }
        return true;
      });
    }
  }

  const clipMask = new Map<string, number>();
  [train, val, test].forEach((slice, idx) => {
    const bit = 1 << idx;
    for (const c of slice) {
      const clip = clipOf(c);
      if (clip !== null) clipMask.set(clip, (clipMask.get(clip) ?? 0) | bit);
    }
  });
  const shared = new Set<string>();
  for (const [clip, mask] of clipMask) {
    if ((mask & (mask - 1)) !== 0) shared.add(clip);
  }

  if (shared.size > 0) {
    retainInPlace(val, (c) => {
      const clip = clipOf(c);
      if (timestampOf(c) === null && clip !== null && shared.has(clip)) {
        inc(droppedUntimedByClip, clip);
        return false;
      }
      return true;
    });
    const testClips = new Set(distinctClips(test));
    if (testClips.size > 0) {
      retainInPlace(train, (c) => {
        const clip = clipOf(c);
        if (timestampOf(c) === null && clip !== null && testClips.has(clip)) {
          inc(droppedUntimedByClip, clip);
          return false;
        }
        return true;
      });
    }
    const valClips = new Set(distinctClips(val));
    if (valClips.size > 0 && train.length > 0) {
      const survivingTrain = train.filter((c) => {
        const clip = clipOf(c);
        return !(timestampOf(c) === null && clip !== null && valClips.has(clip));
      }).length;
      if (survivingTrain > 0) {
        retainInPlace(train, (c) => {
          const clip = clipOf(c);
          if (timestampOf(c) === null && clip !== null && valClips.has(clip)) {
            inc(droppedUntimedByClip, clip);
            return false;
          }
          return true;
        });
      } else {
        const untimedTrainClips = new Set<string>();
        for (const c of train) {
          const clip = clipOf(c);
          if (timestampOf(c) === null && clip !== null) untimedTrainClips.add(clip);
        }
        retainInPlace(val, (c) => {
          const clip = clipOf(c);
          if (clip !== null && untimedTrainClips.has(clip)) {
            inc(droppedValForUntimedTrain, clip);
            return false;
          }
          return true;
        });
      }
    }
  }

  let totalDropped = 0;
  const sortedEntries = (m: Map<string, number>) => [...m.entries()].sort((a, b) => (a[0] < b[0] ? -1 : a[0] > b[0] ? 1 : 0));
  for (const [clip, count] of sortedEntries(droppedForUntimedTest)) {
    totalDropped += count;
    warnings.push(`Excluded ${count} training/validation frame(s) from shared clip '${clip}' because reserved untouched test frame(s) on that clip lacked timestamps required by guard_gap_s.`);
  }
  for (const [clip, count] of sortedEntries(droppedUntimedByClip)) {
    totalDropped += count;
    warnings.push(`Excluded ${count} untimed frame(s) from shared clip '${clip}' because guard_gap_s requires timestamps to verify temporal separation.`);
  }
  for (const [clip, count] of sortedEntries(droppedValForUntimedTrain)) {
    totalDropped += count;
    warnings.push(`Excluded ${count} validation frame(s) from shared clip '${clip}' because all remaining training frames on that clip lacked timestamps required by guard_gap_s.`);
  }
  return totalDropped;
}

function enforcePairGap<T extends SplitCandidateImage>(
  trimSide: T[],
  protectSide: T[],
  guardGapS: number,
  keepTrimNonEmpty: boolean,
  protectLabel: string,
  warnings: string[],
): number {
  if (trimSide.length === 0 || protectSide.length === 0) return 0;
  const protectTimes = new Map<string, number[]>();
  for (const p of protectSide) {
    const clip = clipOf(p);
    const ts = timestampOf(p);
    if (clip !== null && ts !== null) {
      const list = protectTimes.get(clip);
      if (list) list.push(ts); else protectTimes.set(clip, [ts]);
    }
  }
  const collidesProtect = (c: T): boolean => {
    const clip = clipOf(c);
    const ts = timestampOf(c);
    if (clip === null || ts === null) return false;
    const pts = protectTimes.get(clip);
    return pts ? pts.some((pMs) => withinGuardGap(ts, pMs, guardGapS)) : false;
  };

  const surviving = trimSide.filter((c) => !collidesProtect(c)).length;
  if (!keepTrimNonEmpty || surviving > 0) {
    return retainInPlace(trimSide, (c) => !collidesProtect(c));
  }

  // Trimming `trimSide` would leave `train` empty; trim colliding `protectSide` frames instead.
  const trimTimes = new Map<string, number[]>();
  for (const t of trimSide) {
    const clip = clipOf(t);
    const ts = timestampOf(t);
    if (clip !== null && ts !== null) {
      const list = trimTimes.get(clip);
      if (list) list.push(ts); else trimTimes.set(clip, [ts]);
    }
  }
  const dropped = retainInPlace(protectSide, (p) => {
    const clip = clipOf(p);
    const ts = timestampOf(p);
    if (clip === null || ts === null) return true;
    const tts = trimTimes.get(clip);
    return !(tts ? tts.some((tMs) => withinGuardGap(ts, tMs, guardGapS)) : false);
  });
  if (dropped > 0 && protectSide.length === 0) {
    warnings.push(`Guard gap (${guardGapS.toFixed(1)}s) excluded all ${protectLabel} frames from the same clip; use a longer clip, a smaller guard gap, or a separate held-out clip.`);
  }
  return dropped;
}

function enforceGuardGaps<T extends SplitCandidateImage>(
  train: T[],
  val: T[],
  test: T[],
  guardGapS: number,
  warnings: string[],
): number {
  let dropped = excludeUntimedSharedClips(train, val, test, warnings);
  const trainBeforeTestGap = train.length;
  dropped += enforcePairGap(train, test, guardGapS, false, 'untouched test', warnings);
  if (trainBeforeTestGap > 0 && train.length === 0 && test.length > 0) {
    warnings.push(`Guard gap (${guardGapS.toFixed(1)}s) excluded all training frames colliding with the reserved untouched test set; use a longer clip, a smaller guard gap, or separate clips.`);
  }
  dropped += enforcePairGap(val, test, guardGapS, false, 'untouched test', warnings);
  dropped += enforcePairGap(train, val, guardGapS, true, 'validation', warnings);
  return dropped;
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

function deduplicateSplits<T extends SplitCandidateImage>(
  train: T[],
  val: T[],
  test: T[],
  maxDhash: number | null,
  useLocalLuma: boolean,
): number {
  // Match Rust `splits/luma.rs`: protect untouched `test` first, then `train`, then `val`.
  const kept: T[] = [];
  let dropped = 0;
  for (const slice of [test, train, val]) {
    dropped += retainInPlace(slice, (im) => {
      if (kept.some((k) => isNearDuplicate(im, k, maxDhash, useLocalLuma))) return false;
      kept.push(im);
      return true;
    });
  }
  return dropped;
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

  const valClips = validateClipList(body.val_clips, 'val_clips');
  const testClips = validateClipList(body.test_clips, 'test_clips');
  if ((valClips.length > 0 || testClips.length > 0) && strategy !== 'temporal_blocks') {
    throw badBody('val_clips and test_clips require split_strategy "temporal_blocks"');
  }
  const valClipSet = new Set(valClips);
  const testClipSet = new Set(testClips);
  for (const c of testClips) {
    if (valClipSet.has(c)) throw badBody(`clip '${c}' cannot be listed in both val_clips and test_clips`);
  }

  const reviewedOnly = body.reviewed_only === true;
  const checkReservedTest = reviewedOnly && strategy === 'temporal_blocks';
  const isReservedTest = (im: SplitCandidateImage): boolean => {
    const clip = clipOf(im);
    const inTest = clip !== null && testClipSet.has(clip);
    const hinted = splitHintOf(im) === 'test' && (clip === null || !valClipSet.has(clip));
    return inTest || hinted;
  };
  let excludedUnlabeled = 0;
  let excludedUnreviewed = 0;
  const eligible: T[] = [];
  const unreviewedReservedTest: string[] = [];
  const reservedTestImages: string[] = [];
  for (const im of images) {
    if (splitHintOf(im) === 'test') reservedTestImages.push(im.file);
    if (im.status !== 'labeled') {
      excludedUnlabeled++;
      if (checkReservedTest && isReservedTest(im)) unreviewedReservedTest.push(im.file);
      continue;
    }
    if (reviewedOnly && !im.reviewed) {
      excludedUnreviewed++;
      if (checkReservedTest && isReservedTest(im)) unreviewedReservedTest.push(im.file);
      continue;
    }
    eligible.push(im);
  }

  const discardedReservedTest = strategy === 'random' && body.refuse_discarding_test_holdout === true
    ? reservedTestImages
    : [];
  const warnings: string[] = [];
  if (discardedReservedTest.length > 0) {
    const sample = discardedReservedTest.slice(0, 3).join(', ');
    const extra = discardedReservedTest.length > 3 ? ` (+${discardedReservedTest.length - 3} more)` : '';
    warnings.push(
      `${discardedReservedTest.length} reserved untouched test frame(s) (${sample}${extra}) would be discarded by random split; confirm retiring the holdout or use temporal_blocks.`,
    );
  }
  if (unreviewedReservedTest.length > 0) {
    const sample = unreviewedReservedTest.slice(0, 3).join(', ');
    const extra = unreviewedReservedTest.length > 3 ? ` (+${unreviewedReservedTest.length - 3} more)` : '';
    warnings.push(
      `${unreviewedReservedTest.length} reserved untouched test frame(s) are still unreviewed (${sample}${extra}); review or remove them before exporting with reviewed_only so cross-split deduplication and guard gaps protect the test holdout.`,
    );
  }
  if (eligible.length === 0) {
    if (reviewedOnly && excludedUnreviewed > 0) {
      warnings.push(`All ${excludedUnreviewed} labeled image(s) are still unreviewed; review them before exporting with reviewed_only.`);
    } else {
      warnings.push('No eligible labeled images are available to split.');
    }
    for (const clip of testClips) warnings.push(`Requested untouched test clip '${clip}' has no eligible images.`);
    for (const clip of valClips) warnings.push(`Requested held-out clip '${clip}' has no eligible images.`);
    return {
      train: [], val: [], test: [],
      unmatchedValClips: [...valClips], unmatchedTestClips: [...testClips], unreviewedReservedTest, discardedReservedTest,
      summary: {
        strategy, reviewed_only: reviewedOnly, total_images: images.length, eligible_images: 0,
        train_images: 0, val_images: 0, test_images: 0,
        excluded_unreviewed: excludedUnreviewed, excluded_unlabeled: excludedUnlabeled,
        excluded_guard_gap: 0, excluded_near_duplicates: 0,
        guard_gap_s: guardGapS, dedup_dhash_distance: dedupDhash,
        min_cross_split_gap_s: null, min_cross_split_dhash_distance: null,
        warnings,
      },
    };
  }

  const hasVideoProvenance = eligible.some((i) => i.provenance != null);
  let train: T[];
  let val: T[];
  let test: T[];
  let unmatchedValClips: string[] = [];
  let unmatchedTestClips: string[] = [];

  if (strategy === 'random') {
    const vCount = valCount(eligible.length, valFraction);
    train = eligible.slice(0, eligible.length - vCount);
    val = eligible.slice(eligible.length - vCount);
    test = [];
  } else {
    const part = partitionTemporal(eligible, valFraction, valClips, testClips, warnings);
    train = part.train;
    val = part.val;
    test = part.test;
    unmatchedValClips = part.unmatchedValClips;
    unmatchedTestClips = part.unmatchedTestClips;
  }

  const initialValNonEmpty = val.length > 0;
  let warnedValEmpty = false;
  let excludedGuardGap = 0;
  if (strategy === 'temporal_blocks' && guardGapS !== null && guardGapS > 0) {
    const valBefore = val.length;
    const testBefore = test.length;
    excludedGuardGap = enforceGuardGaps(train, val, test, guardGapS, warnings);
    if (valBefore > 0 && val.length === 0) {
      warnedValEmpty = true;
      if (!warnings.some((w) => w.includes('validation') && w.includes('Guard gap'))) {
        warnings.push(`Guard gap (${guardGapS.toFixed(1)}s) excluded all validation frames; use a longer clip, a smaller guard gap, or a separate validation clip.`);
      }
    }
    if (testBefore > 0 && test.length === 0 && !warnings.some((w) => w.includes('untouched test') && w.includes('Guard gap'))) {
      warnings.push(`Guard gap (${guardGapS.toFixed(1)}s) excluded all untouched test frames; use a longer clip, a smaller guard gap, or a separate test clip.`);
    }
  }

  let excludedNearDuplicates = 0;
  let minCrossDhash: number | null = null;
  const needPerceptual = dedupDhash !== null;
  const useLocalLuma = needPerceptual && (body.dedup_local_luma ?? (strategy === 'temporal_blocks'));
  const trainBeforeDedup = train.length;
  const valBeforeDedup = val.length;
  const testBeforeDedup = test.length;
  if (needPerceptual || hasVideoProvenance) {
    excludedNearDuplicates = deduplicateSplits(train, val, test, dedupDhash, useLocalLuma);
    if (needPerceptual) {
      for (const [left, right] of [[train, val], [train, test], [val, test]] as const) {
        for (const a of left) {
          const ha = dhashOf(a);
          if (ha === null) continue;
          for (const b of right) {
            const hb = dhashOf(b);
            if (hb === null) continue;
            const dist = hammingDistance(ha, hb);
            if (minCrossDhash === null || dist < minCrossDhash) minCrossDhash = dist;
          }
        }
      }
    }
    if (trainBeforeDedup > 0 && train.length === 0 && test.length > 0) {
      warnings.push(
        dedupDhash !== null
          ? `All training images matched the reserved untouched test set within dHash distance ${dedupDhash} and were excluded to prevent leakage. Add independent training footage instead of repeating the held-out clip.`
          : 'All training images were exact byte duplicates of the reserved untouched test set and were excluded to prevent leakage. Add independent training footage instead of repeating the held-out clip.',
      );
    }
    if (valBeforeDedup > 0 && val.length === 0 && (train.length > 0 || test.length > 0)) {
      warnedValEmpty = true;
      warnings.push(
        dedupDhash !== null
          ? `All held-out validation images matched training or test images within dHash distance ${dedupDhash} and were excluded to prevent leakage. Add a separate clip for held-out evaluation.`
          : 'All held-out validation images were exact byte duplicates of training or test images and were excluded to prevent leakage. Add a separate clip for held-out evaluation.',
      );
    }
    if (testBeforeDedup > 0 && test.length === 0 && train.length > 0) {
      warnings.push(
        dedupDhash !== null
          ? `All untouched test images were excluded during deduplication within dHash distance ${dedupDhash}. Add an independent clip for untouched test evaluation.`
          : 'All untouched test images were excluded as exact byte duplicates during deduplication. Add an independent clip for untouched test evaluation.',
      );
    }
  }

  let minCrossGapMs: number | null = null;
  for (const [left, right] of [[train, val], [train, test], [val, test]] as const) {
    for (const a of left) {
      const ca = clipOf(a);
      const ta = timestampOf(a);
      if (ca === null || ta === null) continue;
      for (const b of right) {
        if (clipOf(b) !== ca) continue;
        const tb = timestampOf(b);
        if (tb === null) continue;
        const gap = Math.abs(ta - tb);
        if (minCrossGapMs === null || gap < minCrossGapMs) minCrossGapMs = gap;
      }
    }
  }

  if (val.length === 0 && train.length > 0 && !warnedValEmpty && (valFraction > 0 || valClips.length > 0) && !initialValNonEmpty) {
    warnings.push('No held-out validation images were selected (too few eligible images for the requested val_fraction).');
  }
  if (train.length === 0 && warnings.length === 0) {
    warnings.push('No training images remained after applying the requested split rules.');
  }

  const outTrainClips = distinctClips(train);
  const outValClips = distinctClips(val);
  const outTestClips = distinctClips(test);
  const summary: LabelSplitSummary = {
    strategy,
    reviewed_only: reviewedOnly,
    total_images: images.length,
    eligible_images: eligible.length,
    train_images: train.length,
    val_images: val.length,
    test_images: test.length,
    excluded_unreviewed: excludedUnreviewed,
    excluded_unlabeled: excludedUnlabeled,
    excluded_guard_gap: excludedGuardGap,
    excluded_near_duplicates: excludedNearDuplicates,
    guard_gap_s: guardGapS,
    dedup_dhash_distance: dedupDhash,
    ...(outTrainClips.length > 0 ? { train_clips: outTrainClips } : {}),
    ...(outValClips.length > 0 ? { val_clips: outValClips } : {}),
    ...(outTestClips.length > 0 ? { test_clips: outTestClips } : {}),
    min_cross_split_gap_s: minCrossGapMs !== null ? r3(minCrossGapMs / 1000) : null,
    min_cross_split_dhash_distance: minCrossDhash,
    ...(warnings.length > 0 ? { warnings } : {}),
  };

  return { train, val, test, unmatchedValClips, unmatchedTestClips, unreviewedReservedTest, discardedReservedTest, summary };
}
