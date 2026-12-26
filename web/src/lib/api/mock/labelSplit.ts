// Mock labeling dataset split planner matching Rust `folo-server::label::splits`:
// reviewed_only, temporal_blocks, clip overrides, guard_gap_s (before dedup, protecting test/val), and perceptual dedup.
import { LUMA_GRID_LEN, hammingDistance, lumaGridsNearDuplicate, parseDhash } from '../../video/dhash';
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

/** File sample used in both split preview warnings and dataset export errors. */
export function holdoutSample(files: readonly string[]): string {
  const extra = files.length > 3 ? ` (+${files.length - 3} more)` : '';
  return files.slice(0, 3).join(', ') + extra;
}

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

function validateClipList(raw: readonly string[] | undefined, field: string): Set<string> {
  const clips = new Set<string>();
  for (const item of raw ?? []) {
    const trimmed = item.trim();
    if (!trimmed) throw badBody(`field \`${field}\`: clip names must not be empty`);
    clips.add(trimmed);
  }
  return clips;
}

function clipsOf(items: readonly SplitCandidateImage[], untimedOnly = false): Set<string> {
  const clips = new Set<string>();
  for (const im of items) {
    const clip = clipOf(im);
    if (clip !== null && (!untimedOnly || timestampOf(im) === null)) clips.add(clip);
  }
  return clips;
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

// Move selected frames out of the training pool, preserving order on both sides.
function takeValidation<T>(pool: T[], selected: (item: T) => boolean): T[] {
  const val: T[] = [];
  retainInPlace(pool, (item) => {
    if (!selected(item)) return true;
    val.push(item);
    return false;
  });
  return val;
}

function temporalValidation<T extends SplitCandidateImage>(pool: T[], fraction: number, warnings: string[]): T[] {
  if (fraction === 0) return [];
  const hinted = (im: T) => splitHintOf(im) === 'val';
  if (pool.some(hinted) && !pool.every(hinted)) return takeValidation(pool, hinted);

  const clipCounts = new Map<string, number>();
  for (const im of pool) {
    const clip = clipOf(im);
    if (clip !== null) clipCounts.set(clip, (clipCounts.get(clip) ?? 0) + 1);
  }
  const target = valCount(pool.length, fraction);
  if (clipCounts.size >= 2 && target > 0) {
    const chosen = pickValClips(clipCounts, pool.length, target);
    if (chosen.size) return takeValidation(pool, (im) => chosen.has(clipOf(im) ?? ''));
  }

  // Sort only the local pool. Stable sorting keeps input order for equal filenames.
  const timed = pool.every((im) => timestampOf(im) !== null);
  const indexed = !timed && pool.every((im) => frameIndexOf(im) !== null);
  if (!timed && !indexed && target > 0) {
    warnings.push('Frames lacked complete timestamps or frame_index; temporal_blocks fell back to filename order, which may not match video chronology.');
  }
  const compare = (a: string, b: string) => a < b ? -1 : a > b ? 1 : 0;
  const byTime = (a: T, b: T) => (timestampOf(a) ?? Number.MAX_SAFE_INTEGER) - (timestampOf(b) ?? Number.MAX_SAFE_INTEGER);
  const byIndex = (a: T, b: T) => (frameIndexOf(a) ?? Number.MAX_SAFE_INTEGER) - (frameIndexOf(b) ?? Number.MAX_SAFE_INTEGER);
  pool.sort((a, b) => compare(clipOf(a) ?? '', clipOf(b) ?? '')
    || (timed ? byTime(a, b) || byIndex(a, b) : indexed ? byIndex(a, b) || byTime(a, b) : 0)
    || compare(a.file, b.file));
  return pool.splice(pool.length - target);
}

function retainInPlace<T>(arr: T[], pred: (item: T) => boolean): number {
  let write = 0;
  for (const item of arr) {
    if (pred(item)) arr[write++] = item;
  }
  const dropped = arr.length - write;
  arr.length = write;
  return dropped;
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
  function exclude(items: T[], clips: Set<string>, counts: Map<string, number>, untimedOnly: boolean) {
    if (!clips.size) return;
    retainInPlace(items, (im) => {
      const clip = clipOf(im);
      if (clip === null || !clips.has(clip) || (untimedOnly && timestampOf(im) !== null)) return true;
      counts.set(clip, (counts.get(clip) ?? 0) + 1);
      return false;
    });
  }

  // An untimed test frame rules out the entire clip in both other splits.
  const untimedTest = clipsOf(test, true);
  exclude(train, untimedTest, droppedForUntimedTest, false);
  exclude(val, untimedTest, droppedForUntimedTest, false);

  // Remove untimed validation frames shared with train or test, then protect test from train.
  const testClips = clipsOf(test);
  const otherClips = clipsOf(train);
  for (const clip of testClips) otherClips.add(clip);
  exclude(val, otherClips, droppedUntimedByClip, true);
  exclude(train, testClips, droppedUntimedByClip, true);

  // If removing untimed training frames would empty train, trim validation instead.
  const valClips = clipsOf(val);
  if (train.length && valClips.size) {
    if (train.some((im) => timestampOf(im) !== null || !valClips.has(clipOf(im) ?? ''))) {
      exclude(train, valClips, droppedUntimedByClip, true);
    } else {
      exclude(val, clipsOf(train), droppedValForUntimedTrain, false);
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

function outsideGap(protectedFrames: readonly SplitCandidateImage[], gapS: number) {
  const times = new Map<string, number[]>();
  for (const im of protectedFrames) {
    const clip = clipOf(im);
    const ts = timestampOf(im);
    if (clip === null || ts === null) continue;
    const list = times.get(clip);
    if (list) list.push(ts); else times.set(clip, [ts]);
  }
  return (im: SplitCandidateImage) => {
    const clip = clipOf(im);
    const ts = timestampOf(im);
    return clip === null || ts === null || !times.get(clip)?.some((t) => Math.abs(ts - t) / 1000 < gapS);
  };
}

function enforceGuardGaps<T extends SplitCandidateImage>(
  train: T[],
  val: T[],
  test: T[],
  guardGapS: number,
  warnings: string[],
): number {
  let dropped = excludeUntimedSharedClips(train, val, test, warnings);
  if (test.length && (train.length || val.length)) {
    const clearOfTest = outsideGap(test, guardGapS);
    const removed = retainInPlace(train, clearOfTest);
    if (removed && !train.length) {
      warnings.push(`Guard gap (${guardGapS.toFixed(1)}s) excluded all training frames colliding with the reserved untouched test set; use a longer clip, a smaller guard gap, or separate clips.`);
    }
    dropped += removed + retainInPlace(val, clearOfTest);
  }
  if (train.length && val.length) {
    const clearOfVal = outsideGap(val, guardGapS);
    if (train.some(clearOfVal)) return dropped + retainInPlace(train, clearOfVal);
    // Keep train nonempty by trimming validation instead.
    dropped += retainInPlace(val, outsideGap(train, guardGapS));
    if (!val.length) {
      warnings.push(`Guard gap (${guardGapS.toFixed(1)}s) excluded all validation frames from the same clip; use a longer clip, a smaller guard gap, or a separate held-out clip.`);
    }
  }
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
  if (useLocalLuma && a.lumaGrid?.length === LUMA_GRID_LEN && b.lumaGrid?.length === LUMA_GRID_LEN) {
    return lumaGridsNearDuplicate(a.lumaGrid, b.lumaGrid);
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

  const guardGapS = body.guard_gap_s ?? null;
  if (guardGapS !== null) {
    if (!Number.isFinite(guardGapS) || guardGapS < 0 || guardGapS > 86_400) {
      throw badBody('field `guard_gap_s`: must be a finite number in 0..=86400');
    }
    if (strategy !== 'temporal_blocks') {
      throw badBody('guard_gap_s requires split_strategy "temporal_blocks"');
    }
  }

  const dedupDhash = body.dedup_dhash_distance ?? null;
  if (dedupDhash !== null && (!Number.isInteger(dedupDhash) || dedupDhash < 0 || dedupDhash > 64)) {
    throw badBody('field `dedup_dhash_distance`: integer between 0 and 64');
  }

  const valClips = validateClipList(body.val_clips, 'val_clips');
  const testClips = validateClipList(body.test_clips, 'test_clips');
  const temporal = strategy === 'temporal_blocks';
  if ((valClips.size || testClips.size) && !temporal) {
    throw badBody('val_clips and test_clips require split_strategy "temporal_blocks"');
  }
  for (const clip of testClips) {
    if (valClips.has(clip)) throw badBody(`clip '${clip}' cannot be listed in both val_clips and test_clips`);
  }

  const reviewedOnly = body.reviewed_only === true;
  const unreviewedReservedTest: string[] = [];
  const discardedReservedTest: string[] = [];
  const missingTest = new Set(testClips);
  const missingVal = new Set(valClips);
  const overriddenTest = new Set<string>();
  const train: T[] = [];
  let val: T[] = [];
  const test: T[] = [];
  let excludedUnlabeled = 0;
  let excludedUnreviewed = 0;
  let hasVideoProvenance = false;

  // Use the same holdout rules for excluded and eligible images. Explicit clip
  // choices take precedence over test hints. Random splits ignore all hints.
  for (const im of images) {
    const clip = temporal ? clipOf(im) ?? '' : '';
    const hintedTest = splitHintOf(im) === 'test';
    const heldOut = valClips.has(clip);
    const reserved = temporal && (testClips.has(clip) || (hintedTest && !heldOut));
    if (!temporal && hintedTest && body.refuse_discarding_test_holdout === true) discardedReservedTest.push(im.file);
    if (im.status !== 'labeled' || (reviewedOnly && !im.reviewed)) {
      if (im.status !== 'labeled') excludedUnlabeled++;
      else excludedUnreviewed++;
      if (reviewedOnly && reserved) unreviewedReservedTest.push(im.file);
      continue;
    }
    hasVideoProvenance ||= im.provenance != null;
    if (reserved) {
      missingTest.delete(clip);
      test.push(im);
    } else if (heldOut) {
      missingVal.delete(clip);
      if (hintedTest) overriddenTest.add(clip);
      val.push(im);
    } else {
      train.push(im);
    }
  }

  const eligible = train.length + val.length + test.length;
  const unmatchedValClips = [...missingVal];
  const unmatchedTestClips = [...missingTest];
  const warnings: string[] = [];
  if (discardedReservedTest.length > 0) {
    warnings.push(
      `${discardedReservedTest.length} reserved untouched test frame(s) (${holdoutSample(discardedReservedTest)}) would be discarded by random split; confirm retiring the holdout or use temporal_blocks.`,
    );
  }
  if (unreviewedReservedTest.length > 0) {
    warnings.push(
      `${unreviewedReservedTest.length} reserved untouched test frame(s) are still unreviewed (${holdoutSample(unreviewedReservedTest)}); review or remove them before exporting with reviewed_only so cross-split deduplication and guard gaps protect the test holdout.`,
    );
  }
  if (eligible === 0) {
    if (reviewedOnly && excludedUnreviewed > 0) {
      warnings.push(`All ${excludedUnreviewed} labeled image(s) are still unreviewed; review them before exporting with reviewed_only.`);
    } else {
      warnings.push('No eligible labeled images are available to split.');
    }
  }
  for (const clip of unmatchedTestClips) warnings.push(`Requested untouched test clip '${clip}' has no eligible images.`);
  for (const clip of [...overriddenTest].sort()) {
    warnings.push(`Clip '${clip}' had split_hint 'test' overridden to 'val' by val_clips.`);
  }
  if (eligible && test.length === eligible) {
    warnings.push('Every eligible image belonged to the untouched test split, leaving no training images.');
  }
  for (const clip of unmatchedValClips) warnings.push(`Requested held-out clip '${clip}' has no eligible images.`);
  if (val.length && !train.length) {
    warnings.push('Every eligible non-test image belonged to val_clips, leaving no training images.');
  }

  if (train.length && !valClips.size) {
    val = temporal
      ? temporalValidation(train, valFraction, warnings)
      : train.splice(train.length - valCount(train.length, valFraction));
  }

  const initialValNonEmpty = val.length > 0;
  let excludedGuardGap = 0;
  if (strategy === 'temporal_blocks' && guardGapS !== null && guardGapS > 0) {
    excludedGuardGap = enforceGuardGaps(train, val, test, guardGapS, warnings);
    if (initialValNonEmpty && val.length === 0) {
      if (!warnings.some((w) => w.includes('validation') && w.includes('Guard gap'))) {
        warnings.push(`Guard gap (${guardGapS.toFixed(1)}s) excluded all validation frames; use a longer clip, a smaller guard gap, or a separate validation clip.`);
      }
    }
  }

  let excludedNearDuplicates = 0;
  let minCrossDhash: number | null = null;
  const needPerceptual = dedupDhash !== null;
  const useLocalLuma = needPerceptual && (body.dedup_local_luma ?? (strategy === 'temporal_blocks'));
  const trainBeforeDedup = train.length;
  const valBeforeDedup = val.length;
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
      warnings.push(
        dedupDhash !== null
          ? `All held-out validation images matched training or test images within dHash distance ${dedupDhash} and were excluded to prevent leakage. Add a separate clip for held-out evaluation.`
          : 'All held-out validation images were exact byte duplicates of training or test images and were excluded to prevent leakage. Add a separate clip for held-out evaluation.',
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

  if (val.length === 0 && train.length > 0 && (valFraction > 0 || valClips.size > 0) && !initialValNonEmpty) {
    warnings.push('No held-out validation images were selected (too few eligible images for the requested val_fraction).');
  }
  if (train.length === 0 && warnings.length === 0) {
    warnings.push('No training images remained after applying the requested split rules.');
  }

  const outTrainClips = [...clipsOf(train)].sort();
  const outValClips = [...clipsOf(val)].sort();
  const outTestClips = [...clipsOf(test)].sort();
  const summary: LabelSplitSummary = {
    strategy,
    reviewed_only: reviewedOnly,
    total_images: images.length,
    eligible_images: eligible,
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
