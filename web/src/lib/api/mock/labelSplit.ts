// Mock labeling dataset split planner matching Rust `folo-server::label::splits`:
// reviewed_only, temporal_blocks, clip overrides, guard_gap_s (before dedup, protecting test/val), and perceptual dedup.
import { LUMA_GRID_LEN, hammingDistance, lumaGridsNearDuplicate, parseDhash } from '../../video/dhash';
import type { LabelDatasetRequest, LabelImageProvenance, LabelImageStatus, LabelSplitStrategy, LabelSplitSummary, Split } from '../types';
import { badBody, r3 } from './util';

export interface SplitCandidateImage {
  id: string; file: string; status: LabelImageStatus; reviewed?: boolean; provenance?: LabelImageProvenance | null;
  contentKey: string; dhash: bigint | null; lumaGrid: Uint8Array | null;
}
export interface PlannedMockSplit<T extends SplitCandidateImage> {
  train: T[]; val: T[]; test: T[];
  unmatchedValClips: string[]; unmatchedTestClips: string[];
  unreviewedReservedTest: string[]; discardedReservedTest: string[];
  summary: LabelSplitSummary;
}

/** File sample used in both split preview warnings and dataset export errors. */
export const holdoutSample = (files: readonly string[]): string =>
  files.slice(0, 3).join(', ') + (files.length > 3 ? ` (+${files.length - 3} more)` : '');

const cmpAscii = (a: string, b: string) => (a < b ? -1 : a > b ? 1 : 0);
const clipOf = (im: SplitCandidateImage): string | null => im.provenance?.clip?.trim() || null;
const numOrNull = (v: unknown): number | null => (typeof v === 'number' && Number.isFinite(v) ? v : null);
const timestampOf = (im: SplitCandidateImage) => numOrNull(im.provenance?.timestamp_ms);
const frameIndexOf = (im: SplitCandidateImage) => numOrNull(im.provenance?.frame_index);
const splitHintOf = (im: SplitCandidateImage): Split | null => im.provenance?.split_hint ?? null;
const dhashOf = (im: SplitCandidateImage): bigint | null =>
  im.dhash !== null ? im.dhash : im.provenance?.dhash ? parseDhash(im.provenance.dhash) : null;
const valCount = (n: number, frac: number): number => (n <= 1 || frac <= 0 ? 0 : Math.min(n - 1, Math.round(n * frac)));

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

function retainInPlace<T>(arr: T[], pred: (item: T) => boolean): number {
  let write = 0;
  for (const item of arr) if (pred(item)) arr[write++] = item;
  const dropped = arr.length - write;
  arr.length = write;
  return dropped;
}

function pickValClips(clipCounts: ReadonlyMap<string, number>, total: number, targetVal: number): Set<string> {
  const remaining = [...clipCounts.entries()].sort((a, b) => cmpAscii(a[0], b[0]));
  const chosen = new Set<string>();
  let valTotal = 0;
  while (true) {
    let bestIdx = -1, bestDiff = Infinity, bestName = '';
    for (let i = 0; i < remaining.length; i++) {
      const [name, count] = remaining[i]!;
      if (valTotal + count >= total) continue;
      const diff = Math.abs(valTotal + count - targetVal);
      if (diff < bestDiff || (diff === bestDiff && name > bestName)) { bestDiff = diff; bestName = name; bestIdx = i; }
    }
    if (bestIdx < 0) break;
    const [name, count] = remaining[bestIdx]!, nextTotal = valTotal + count;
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
  retainInPlace(pool, (item) => (!selected(item) ? true : (val.push(item), false)));
  return val;
}

function temporalValidation<T extends SplitCandidateImage>(pool: T[], fraction: number, warnings: string[]): T[] {
  if (fraction === 0) return [];
  const hinted = (im: T) => splitHintOf(im) === 'val';
  if (pool.some(hinted) && !pool.every(hinted)) return takeValidation(pool, hinted);

  const clipCounts = new Map<string, number>();
  for (const im of pool) { const clip = clipOf(im); if (clip !== null) clipCounts.set(clip, (clipCounts.get(clip) ?? 0) + 1); }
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
  const byTime = (a: T, b: T) => (timestampOf(a) ?? Number.MAX_SAFE_INTEGER) - (timestampOf(b) ?? Number.MAX_SAFE_INTEGER);
  const byIndex = (a: T, b: T) => (frameIndexOf(a) ?? Number.MAX_SAFE_INTEGER) - (frameIndexOf(b) ?? Number.MAX_SAFE_INTEGER);
  pool.sort((a, b) => cmpAscii(clipOf(a) ?? '', clipOf(b) ?? '')
    || (timed ? byTime(a, b) || byIndex(a, b) : indexed ? byIndex(a, b) || byTime(a, b) : 0)
    || cmpAscii(a.file, b.file));
  return pool.splice(pool.length - target);
}

function excludeUntimedSharedClips<T extends SplitCandidateImage>(train: T[], val: T[], test: T[], warnings: string[]): number {
  const [droppedForUntimedTest, droppedUntimedByClip, droppedValForUntimedTrain] = [new Map<string, number>(), new Map<string, number>(), new Map<string, number>()];
  const exclude = (items: T[], clips: Set<string>, counts: Map<string, number>, untimedOnly: boolean) => {
    if (!clips.size) return;
    retainInPlace(items, (im) => {
      const clip = clipOf(im);
      if (clip === null || !clips.has(clip) || (untimedOnly && timestampOf(im) !== null)) return true;
      counts.set(clip, (counts.get(clip) ?? 0) + 1);
      return false;
    });
  };
  // An untimed test frame rules out the entire clip in both other splits.
  const untimedTest = clipsOf(test, true);
  exclude(train, untimedTest, droppedForUntimedTest, false);
  exclude(val, untimedTest, droppedForUntimedTest, false);
  // Remove untimed validation frames shared with train or test, then protect test from train.
  const testClips = clipsOf(test), otherClips = clipsOf(train);
  for (const clip of testClips) otherClips.add(clip);
  exclude(val, otherClips, droppedUntimedByClip, true);
  exclude(train, testClips, droppedUntimedByClip, true);
  // If removing untimed training frames would empty train, trim validation instead.
  const valClips = clipsOf(val);
  if (train.length && valClips.size) {
    if (train.some((im) => timestampOf(im) !== null || !valClips.has(clipOf(im) ?? ''))) exclude(train, valClips, droppedUntimedByClip, true);
    else exclude(val, clipsOf(train), droppedValForUntimedTrain, false);
  }

  let totalDropped = 0;
  const emit = (m: Map<string, number>, msg: (clip: string, count: number) => string) => {
    for (const [clip, count] of [...m.entries()].sort((a, b) => cmpAscii(a[0], b[0]))) { totalDropped += count; warnings.push(msg(clip, count)); }
  };
  emit(droppedForUntimedTest, (clip, count) => `Excluded ${count} training/validation frame(s) from shared clip '${clip}' because reserved untouched test frame(s) on that clip lacked timestamps required by guard_gap_s.`);
  emit(droppedUntimedByClip, (clip, count) => `Excluded ${count} untimed frame(s) from shared clip '${clip}' because guard_gap_s requires timestamps to verify temporal separation.`);
  emit(droppedValForUntimedTrain, (clip, count) => `Excluded ${count} validation frame(s) from shared clip '${clip}' because all remaining training frames on that clip lacked timestamps required by guard_gap_s.`);
  return totalDropped;
}

function outsideGap(protectedFrames: readonly SplitCandidateImage[], gapS: number) {
  const times = new Map<string, number[]>();
  for (const im of protectedFrames) {
    const clip = clipOf(im), ts = timestampOf(im);
    if (clip === null || ts === null) continue;
    const list = times.get(clip);
    if (list) list.push(ts); else times.set(clip, [ts]);
  }
  return (im: SplitCandidateImage) => {
    const clip = clipOf(im), ts = timestampOf(im);
    return clip === null || ts === null || !times.get(clip)?.some((t) => Math.abs(ts - t) / 1000 < gapS);
  };
}

function enforceGuardGaps<T extends SplitCandidateImage>(train: T[], val: T[], test: T[], guardGapS: number, warnings: string[]): number {
  let dropped = excludeUntimedSharedClips(train, val, test, warnings);
  if (test.length && (train.length || val.length)) {
    const clearOfTest = outsideGap(test, guardGapS), removed = retainInPlace(train, clearOfTest);
    if (removed && !train.length) warnings.push(`Guard gap (${guardGapS.toFixed(1)}s) excluded all training frames colliding with the reserved untouched test set; use a longer clip, a smaller guard gap, or separate clips.`);
    dropped += removed + retainInPlace(val, clearOfTest);
  }
  if (train.length && val.length) {
    const clearOfVal = outsideGap(val, guardGapS);
    if (train.some(clearOfVal)) return dropped + retainInPlace(train, clearOfVal);
    // Keep train nonempty by trimming validation instead.
    dropped += retainInPlace(val, outsideGap(train, guardGapS));
    if (!val.length) warnings.push(`Guard gap (${guardGapS.toFixed(1)}s) excluded all validation frames from the same clip; use a longer clip, a smaller guard gap, or a separate held-out clip.`);
  }
  return dropped;
}

function isNearDuplicate(a: SplitCandidateImage, b: SplitCandidateImage, maxDhash: number | null, useLocalLuma: boolean): boolean {
  if (a.contentKey && b.contentKey && a.contentKey === b.contentKey) return true;
  if (maxDhash === null) return false;
  const [ha, hb] = [dhashOf(a), dhashOf(b)];
  if (ha === null || hb === null || hammingDistance(ha, hb) > maxDhash) return false;
  return useLocalLuma && a.lumaGrid?.length === LUMA_GRID_LEN && b.lumaGrid?.length === LUMA_GRID_LEN
    ? lumaGridsNearDuplicate(a.lumaGrid, b.lumaGrid)
    : true;
}

function deduplicateSplits<T extends SplitCandidateImage>(train: T[], val: T[], test: T[], maxDhash: number | null, useLocalLuma: boolean): number {
  // Match Rust `splits/luma.rs`: protect untouched `test` first, then `train`, then `val`.
  const kept: T[] = [];
  let dropped = 0;
  for (const slice of [test, train, val]) {
    dropped += retainInPlace(slice, (im) => (kept.some((k) => isNearDuplicate(im, k, maxDhash, useLocalLuma)) ? false : (kept.push(im), true)));
  }
  return dropped;
}

function minCrossSplit<T>(train: readonly T[], val: readonly T[], test: readonly T[], measure: (a: T, b: T) => number | null): number | null {
  let best: number | null = null;
  for (const [left, right] of [[train, val], [train, test], [val, test]] as const) {
    for (const a of left) {
      for (const b of right) {
        const d = measure(a, b);
        if (d !== null && (best === null || d < best)) best = d;
      }
    }
  }
  return best;
}

/** Evaluates a labeling job's images under `LabelDatasetRequest` rules without mutating job state. */
export function planMockLabelSplit<T extends SplitCandidateImage>(images: readonly T[], body: LabelDatasetRequest): PlannedMockSplit<T> {
  const valFraction = body.val_fraction ?? 0.2;
  if (!Number.isFinite(valFraction) || valFraction < 0 || valFraction > 0.5) throw badBody('field `val_fraction`: between 0 and 0.5');
  const strategy: LabelSplitStrategy = body.split_strategy ?? 'random';
  if (strategy !== 'random' && strategy !== 'temporal_blocks') {
    throw badBody(`field \`split_strategy\`: unknown variant \`${String(strategy)}\`, expected \`random\` or \`temporal_blocks\``);
  }
  const guardGapS = body.guard_gap_s ?? null;
  if (guardGapS !== null) {
    if (!Number.isFinite(guardGapS) || guardGapS < 0 || guardGapS > 86_400) throw badBody('field `guard_gap_s`: must be a finite number in 0..=86400');
    if (strategy !== 'temporal_blocks') throw badBody('guard_gap_s requires split_strategy "temporal_blocks"');
  }
  const dedupDhash = body.dedup_dhash_distance ?? null;
  if (dedupDhash !== null && (!Number.isInteger(dedupDhash) || dedupDhash < 0 || dedupDhash > 64)) {
    throw badBody('field `dedup_dhash_distance`: integer between 0 and 64');
  }
  const valClips = validateClipList(body.val_clips, 'val_clips'), testClips = validateClipList(body.test_clips, 'test_clips');
  const temporal = strategy === 'temporal_blocks';
  if ((valClips.size || testClips.size) && !temporal) throw badBody('val_clips and test_clips require split_strategy "temporal_blocks"');
  for (const clip of testClips) if (valClips.has(clip)) throw badBody(`clip '${clip}' cannot be listed in both val_clips and test_clips`);

  const reviewedOnly = body.reviewed_only === true;
  const unreviewedReservedTest: string[] = [], discardedReservedTest: string[] = [];
  const missingTest = new Set(testClips), missingVal = new Set(valClips), overriddenTest = new Set<string>();
  const train: T[] = [], test: T[] = [];
  let val: T[] = [], excludedUnlabeled = 0, excludedUnreviewed = 0, hasVideoProvenance = false;

  // Use the same holdout rules for excluded and eligible images. Explicit clip choices beat test hints; random ignores all hints.
  for (const im of images) {
    const clip = temporal ? clipOf(im) ?? '' : '', hintedTest = splitHintOf(im) === 'test', heldOut = valClips.has(clip);
    const reserved = temporal && (testClips.has(clip) || (hintedTest && !heldOut));
    if (!temporal && hintedTest && body.refuse_discarding_test_holdout === true) discardedReservedTest.push(im.file);
    if (im.status !== 'labeled' || (reviewedOnly && !im.reviewed)) {
      if (im.status !== 'labeled') excludedUnlabeled++; else excludedUnreviewed++;
      if (reviewedOnly && reserved) unreviewedReservedTest.push(im.file);
      continue;
    }
    hasVideoProvenance ||= im.provenance != null;
    if (reserved) { missingTest.delete(clip); test.push(im); }
    else if (heldOut) { missingVal.delete(clip); if (hintedTest) overriddenTest.add(clip); val.push(im); }
    else train.push(im);
  }

  const eligible = train.length + val.length + test.length;
  const unmatchedValClips = [...missingVal], unmatchedTestClips = [...missingTest], warnings: string[] = [];
  if (discardedReservedTest.length) warnings.push(`${discardedReservedTest.length} reserved untouched test frame(s) (${holdoutSample(discardedReservedTest)}) would be discarded by random split; confirm retiring the holdout or use temporal_blocks.`);
  if (unreviewedReservedTest.length) warnings.push(`${unreviewedReservedTest.length} reserved untouched test frame(s) are still unreviewed (${holdoutSample(unreviewedReservedTest)}); review or remove them before exporting with reviewed_only so cross-split deduplication and guard gaps protect the test holdout.`);
  if (eligible === 0) warnings.push(reviewedOnly && excludedUnreviewed > 0 ? `All ${excludedUnreviewed} labeled image(s) are still unreviewed; review them before exporting with reviewed_only.` : 'No eligible labeled images are available to split.');
  for (const clip of unmatchedTestClips) warnings.push(`Requested untouched test clip '${clip}' has no eligible images.`);
  for (const clip of [...overriddenTest].sort()) warnings.push(`Clip '${clip}' had split_hint 'test' overridden to 'val' by val_clips.`);
  if (eligible && test.length === eligible) warnings.push('Every eligible image belonged to the untouched test split, leaving no training images.');
  for (const clip of unmatchedValClips) warnings.push(`Requested held-out clip '${clip}' has no eligible images.`);
  if (val.length && !train.length) warnings.push('Every eligible non-test image belonged to val_clips, leaving no training images.');

  if (train.length && !valClips.size) {
    val = temporal ? temporalValidation(train, valFraction, warnings) : train.splice(train.length - valCount(train.length, valFraction));
  }

  const initialValNonEmpty = val.length > 0;
  let excludedGuardGap = 0;
  if (temporal && guardGapS !== null && guardGapS > 0) {
    excludedGuardGap = enforceGuardGaps(train, val, test, guardGapS, warnings);
    if (initialValNonEmpty && !val.length && !warnings.some((w) => w.includes('validation') && w.includes('Guard gap'))) {
      warnings.push(`Guard gap (${guardGapS.toFixed(1)}s) excluded all validation frames; use a longer clip, a smaller guard gap, or a separate validation clip.`);
    }
  }

  let excludedNearDuplicates = 0, minCrossDhash: number | null = null;
  const needPerceptual = dedupDhash !== null, useLocalLuma = needPerceptual && (body.dedup_local_luma ?? temporal);
  const [trainBeforeDedup, valBeforeDedup] = [train.length, val.length];
  if (needPerceptual || hasVideoProvenance) {
    excludedNearDuplicates = deduplicateSplits(train, val, test, dedupDhash, useLocalLuma);
    if (needPerceptual) minCrossDhash = minCrossSplit(train, val, test, (a, b) => { const [ha, hb] = [dhashOf(a), dhashOf(b)]; return ha !== null && hb !== null ? hammingDistance(ha, hb) : null; });
    const dupKind = dedupDhash !== null ? `matched %TARGET% within dHash distance ${dedupDhash}` : 'were exact byte duplicates of %TARGET%';
    if (trainBeforeDedup > 0 && !train.length && test.length > 0) warnings.push(`All training images ${dupKind.replace('%TARGET%', 'the reserved untouched test set')} and were excluded to prevent leakage. Add independent training footage instead of repeating the held-out clip.`);
    if (valBeforeDedup > 0 && !val.length && (train.length > 0 || test.length > 0)) warnings.push(`All held-out validation images ${dupKind.replace('%TARGET%', 'training or test images')} and were excluded to prevent leakage. Add a separate clip for held-out evaluation.`);
  }

  const minCrossGapMs = minCrossSplit(train, val, test, (a, b) => {
    const [ca, ta, tb] = [clipOf(a), timestampOf(a), timestampOf(b)];
    return ca !== null && ta !== null && tb !== null && clipOf(b) === ca ? Math.abs(ta - tb) : null;
  });

  if (!val.length && train.length > 0 && (valFraction > 0 || valClips.size > 0) && !initialValNonEmpty) {
    warnings.push('No held-out validation images were selected (too few eligible images for the requested val_fraction).');
  }
  if (!train.length && !warnings.length) warnings.push('No training images remained after applying the requested split rules.');

  const [outTrainClips, outValClips, outTestClips] = [train, val, test].map((s) => [...clipsOf(s)].sort()) as [string[], string[], string[]];
  const summary: LabelSplitSummary = {
    strategy, reviewed_only: reviewedOnly, total_images: images.length, eligible_images: eligible,
    train_images: train.length, val_images: val.length, test_images: test.length,
    excluded_unreviewed: excludedUnreviewed, excluded_unlabeled: excludedUnlabeled,
    excluded_guard_gap: excludedGuardGap, excluded_near_duplicates: excludedNearDuplicates,
    guard_gap_s: guardGapS, dedup_dhash_distance: dedupDhash,
    ...(outTrainClips.length ? { train_clips: outTrainClips } : {}),
    ...(outValClips.length ? { val_clips: outValClips } : {}),
    ...(outTestClips.length ? { test_clips: outTestClips } : {}),
    min_cross_split_gap_s: minCrossGapMs !== null ? r3(minCrossGapMs / 1000) : null,
    min_cross_split_dhash_distance: minCrossDhash,
    ...(warnings.length ? { warnings } : {}),
  };
  return { train, val, test, unmatchedValClips, unmatchedTestClips, unreviewedReservedTest, discardedReservedTest, summary };
}
