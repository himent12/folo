// Deterministic diverse top-K review frame selection, cross-split anti-leakage, and honest before/after evaluation math.
import type { EffectiveInference, ScoredBox, Split } from '$lib/api/types';
import {
  DEFAULT_DHASH_THRESHOLD, LUMA_CELL_DIFF_THRESH, LUMA_GRID_LEN, LUMA_MAX_DIFF_CELLS, hammingDistance, lumaGridsNearDuplicate,
} from './dhash';
import { describeEffectiveMismatch, effectiveSettingsMatch } from './effective';
import type { SelectionReason } from './signals';

export { describeEffectiveMismatch, effectiveSettingsMatch };

/** Default hard-frame review queue budget. */
export const DEFAULT_REVIEW_BUDGET = 50;

export interface CandidateFrame {
  id: string; clip: string; timestampMs: number; frameIndex: number; width: number; height: number; dhash: bigint;
  /** Optional 64x36 mean-luminance signature (length 2304) to disambiguate static-camera dHash collisions. */
  lumaGrid?: Uint8Array;
  /** Optional exact content hash / key (e.g. SHA-256) that always blocks byte-identical copies across clips and splits. */
  contentKey?: string;
  boxes: ScoredBox[]; reasons: SelectionReason[]; detail: string;
  uncertaintyScore: number; disappearanceScore: number; disagreementScore: number; priorityScore: number;
  splitHint: Split; representative?: boolean;
}

export interface NearDuplicateOptions {
  /** Minimum perceptual dHash Hamming distance required to treat two frames as distinct (`>` threshold). Default: 6. */
  minDhashDistance?: number;
  /** Use 64x36 local luminance grid verification on dHash collisions when both frames carry `lumaGrid`. Default: true. */
  useLocalLumaCheck?: boolean;
  /** Per-cell luminance delta (`0..255`) required to treat a 64x36 cell as changed. Default: 10. */
  lumaCellDiffThresh?: number;
  /** Maximum differing cells (`0..=2304`) allowed for near-duplicates. Default: 6. */
  lumaMaxDiffCells?: number;
}

export interface ReviewSelectionOptions extends NearDuplicateOptions {
  /** Maximum number of hard frames selected for review. Default: 50. */
  budget?: number;
  /** Fraction of `budget` reserved for `val` candidates when present (clamped `0..=0.5`). Default: 0.2. */
  valBudgetFraction?: number;
  /** Optional minimum intra-clip temporal spacing (ms) between selected hard frames. Default: 0 (off). */
  minTemporalGapMs?: number;
  /** Cross-split same-clip guard gap in seconds. Default: 15. */
  guardGapSec?: number;
  /** Reserve top slots across active signal categories so no single signal dominates the queue. Default: true. */
  diversifyReasons?: boolean;
}

export interface ReviewSelectionResult {
  selected: CandidateFrame[]; representativeTest: CandidateFrame[];
  droppedDuplicates: number; droppedGuardGap: number; reasonCounts: Record<SelectionReason, number>; warnings: string[];
}

interface EvalMetrics { map50: number; map50_95: number; precision: number; recall: number; }
export interface PerClassEvalSnapshot extends EvalMetrics { class: number; name: string; }
export type EvalSplitRole = 'untouched_test' | 'checkpoint_val' | 'train';

export interface EvalRunSnapshot extends EvalMetrics {
  modelId: string; modelName: string; split: Split; splitRole: EvalSplitRole;
  imgsz: number; conf: number; iou: number; images: number; boxes: number;
  perClass: readonly PerClassEvalSnapshot[];
  /** Optional dataset revision verified across evaluation calls (`null` if revision changed or could not be verified). */
  datasetRevision?: string | null;
  /** Optional server-reported effective inference execution settings returned by `POST /api/val`. */
  effective?: EffectiveInference | null;
  presetOrResolutionNote?: string | null;
}

export type PerClassDeltaStatus = 'improved' | 'regressed' | 'unchanged' | 'added' | 'removed';
export interface PerClassEvalDelta {
  class: number; name: string; before: PerClassEvalSnapshot | null; after: PerClassEvalSnapshot | null;
  deltaMap50: number | null; deltaMap50_95: number | null; deltaPrecision: number | null; deltaRecall: number | null;
  status: PerClassDeltaStatus;
}
export type BeforeAfterVerdict = 'improved' | 'regressed' | 'mixed' | 'unchanged' | 'unmatched';
export interface BeforeAfterComparison {
  verdict: BeforeAfterVerdict; settingsMatched: boolean; settingDifferences: string[];
  splitRole: EvalSplitRole | 'mixed'; disclosure: string | null; deltas: EvalMetrics;
  perClass: PerClassEvalDelta[]; improvedClasses: string[]; regressedClasses: string[]; summary: string;
}

const ACTIVE_REASONS: readonly SelectionReason[] = ['disappeared', 'disagreement', 'empty_frame', 'uncertain'];
const METRIC_EPS = 0.001, SECONDARY_EPS = 0.01, FLOAT_SETTING_EPS = 1e-6;
const clamp01 = (v: number) => (Number.isFinite(v) ? Math.min(1, Math.max(0, v)) : 0);
const cmpStr = (a: string, b: string) => (a < b ? -1 : a > b ? 1 : 0);
const compareChronological = (a: CandidateFrame, b: CandidateFrame) => cmpStr(a.clip, b.clip) || a.timestampMs - b.timestampMs || cmpStr(a.id, b.id);
const compareCandidates = (a: CandidateFrame, b: CandidateFrame) => b.priorityScore - a.priorityScore || compareChronological(a, b);
const plural = (n: number, one: string, many = `${one}s`) => `${n} ${n === 1 ? one : many}`;

/** Combines normalized active-learning signal scores into a single deterministic priority in `[0, 1]`. */
export function computePriorityScore(scores: { uncertaintyScore: number; disappearanceScore: number; disagreementScore: number; emptyDrop?: boolean }): number {
  const u = clamp01(scores.uncertaintyScore), d = clamp01(scores.disappearanceScore), g = clamp01(scores.disagreementScore);
  const peak = Math.max(u, d, g, scores.emptyDrop ? 0.8 : 0);
  return clamp01(peak + (u + d + g - Math.max(u, d, g)) * 0.15);
}

/**
 * Two-stage exact + perceptual near-duplicate predicate:
 * 1. Exact `contentKey` match always returns `true` (blocks copies across clips and splits).
 * 2. Global 64-bit `dHash` distance `> minDhashDistance` returns `false` (distinct).
 * 3. On a `dHash` collision, if `useLocalLumaCheck` is enabled and both frames carry a 64x36 `lumaGrid`,
 *    disambiguates static-camera moving subjects via `lumaGridsNearDuplicate`.
 * 4. Otherwise falls back to classic `dHash` duplicate behavior (`true`).
 */
export function framesAreNearDuplicates(
  a: Pick<CandidateFrame, 'dhash' | 'lumaGrid' | 'contentKey'>,
  b: Pick<CandidateFrame, 'dhash' | 'lumaGrid' | 'contentKey'>,
  opts?: NearDuplicateOptions,
): boolean {
  if (a.contentKey && b.contentKey && a.contentKey === b.contentKey) return true;
  if (hammingDistance(a.dhash, b.dhash) > Math.max(0, Math.floor(opts?.minDhashDistance ?? DEFAULT_DHASH_THRESHOLD))) return false;
  if ((opts?.useLocalLumaCheck ?? true) && a.lumaGrid?.length === LUMA_GRID_LEN && b.lumaGrid?.length === LUMA_GRID_LEN) {
    return lumaGridsNearDuplicate(a.lumaGrid, b.lumaGrid, opts?.lumaCellDiffThresh ?? LUMA_CELL_DIFF_THRESH, opts?.lumaMaxDiffCells ?? LUMA_MAX_DIFF_CELLS);
  }
  return true;
}

/**
 * Selects a deterministic, perceptually diverse review queue up to `budget` frames while preserving
 * the untouched representative test holdout first, reserving a `val` quota so equal-priority `train`
 * clips cannot starve validation, and preventing cross-split leakage via exact/perceptual deduplication
 * (across all splits and clip IDs) plus same-clip `guardGapSec` enforcement.
 */
export function selectReviewFrames(candidates: readonly CandidateFrame[], opts?: ReviewSelectionOptions): ReviewSelectionResult {
  const budget = Math.max(0, Math.floor(opts?.budget ?? DEFAULT_REVIEW_BUDGET));
  const minDhashDistance = Math.max(0, Math.floor(opts?.minDhashDistance ?? DEFAULT_DHASH_THRESHOLD));
  const rawValFrac = opts?.valBudgetFraction ?? 0.2;
  const valBudgetFraction = Number.isFinite(rawValFrac) ? Math.min(0.5, Math.max(0, rawValFrac)) : 0.2;
  const minTemporalGapMs = Math.max(0, opts?.minTemporalGapMs ?? 0);
  const guardGapSec = Math.max(0, opts?.guardGapSec ?? 15), guardGapMs = guardGapSec * 1000;
  const diversifyReasons = opts?.diversifyReasons ?? true;
  const dedupOpts: NearDuplicateOptions = {
    minDhashDistance, useLocalLumaCheck: opts?.useLocalLumaCheck ?? true,
    lumaCellDiffThresh: opts?.lumaCellDiffThresh ?? LUMA_CELL_DIFF_THRESH, lumaMaxDiffCells: opts?.lumaMaxDiffCells ?? LUMA_MAX_DIFF_CELLS,
  };

  const repPool: CandidateFrame[] = [], valPool: CandidateFrame[] = [], trainPool: CandidateFrame[] = [];
  let ignoredNonRepTest = 0;
  for (const c of candidates) {
    if (c.splitHint === 'test') { if (c.representative === true) repPool.push(c); else ignoredNonRepTest++; }
    else (c.splitHint === 'train' ? trainPool : valPool).push(c);
  }

  let droppedDuplicates = 0, crossSplitDuplicates = 0, droppedGuardGap = 0;
  repPool.sort(compareChronological);
  const representativeTest: CandidateFrame[] = [];
  for (const c of repPool) {
    if (representativeTest.some((kept) => framesAreNearDuplicates(c, kept, dedupOpts))) droppedDuplicates++;
    else representativeTest.push(c);
  }

  valPool.sort(compareCandidates);
  trainPool.sort(compareCandidates);
  const selected: CandidateFrame[] = [], allAccepted: CandidateFrame[] = [...representativeTest];
  const valHandled = new Uint8Array(valPool.length), trainHandled = new Uint8Array(trainPool.length);
  const coveredReasons = new Set<SelectionReason>();

  const checkEligibility = (c: CandidateFrame): 'ok' | 'dup_same' | 'dup_cross' | 'guard_gap' | 'temporal_gap' => {
    for (const kept of allAccepted) {
      if (framesAreNearDuplicates(c, kept, dedupOpts)) return kept.splitHint !== c.splitHint ? 'dup_cross' : 'dup_same';
    }
    if (guardGapMs > 0 && allAccepted.some((k) => k.clip === c.clip && k.splitHint !== c.splitHint && Math.abs(c.timestampMs - k.timestampMs) < guardGapMs)) {
      return 'guard_gap';
    }
    if (minTemporalGapMs > 0 && selected.some((k) => k.clip === c.clip && Math.abs(c.timestampMs - k.timestampMs) < minTemporalGapMs)) {
      return 'temporal_gap';
    }
    return 'ok';
  };

  const pickFromPool = (pool: readonly CandidateFrame[], handled: Uint8Array, quota: number, seedDiversity: boolean): number => {
    if (quota <= 0 || !pool.length) return 0;
    let picked = 0;
    const tryPick = (idx: number): boolean => {
      const c = pool[idx]!, verdict = checkEligibility(c);
      handled[idx] = 1;
      if (verdict !== 'ok') {
        if (verdict === 'dup_cross' || verdict === 'dup_same') droppedDuplicates++;
        if (verdict === 'dup_cross') crossSplitDuplicates++;
        if (verdict === 'guard_gap') droppedGuardGap++;
        return false;
      }
      selected.push(c); allAccepted.push(c);
      for (const r of c.reasons) coveredReasons.add(r);
      picked++;
      return true;
    };
    for (let i = 0; i < pool.length; i++) if (!handled[i] && tryPick(i)) break;
    if (seedDiversity && picked < quota && budget >= ACTIVE_REASONS.length) {
      for (const reason of ACTIVE_REASONS) {
        if (picked >= quota || coveredReasons.has(reason)) continue;
        for (let i = 0; i < pool.length; i++) {
          if (!handled[i] && pool[i]!.priorityScore > 0 && pool[i]!.reasons.includes(reason) && tryPick(i)) break;
        }
      }
    }
    for (let i = 0; i < pool.length && picked < quota; i++) if (!handled[i]) tryPick(i);
    return picked;
  };

  const valQuota = valPool.length > 0 && budget > 0
    ? (!trainPool.length ? Math.min(valPool.length, budget) : budget >= 2 && valBudgetFraction > 0 ? Math.min(valPool.length, Math.max(1, Math.round(budget * valBudgetFraction))) : 0)
    : 0;
  let selectedValCount = pickFromPool(valPool, valHandled, valQuota, diversifyReasons);
  let selectedTrainCount = pickFromPool(trainPool, trainHandled, Math.max(0, budget - selected.length), diversifyReasons);
  if (selected.length < budget) selectedValCount += pickFromPool(valPool, valHandled, budget - selected.length, false);
  if (selected.length < budget) selectedTrainCount += pickFromPool(trainPool, trainHandled, budget - selected.length, false);

  selected.sort(compareCandidates);
  const reasonCounts: Record<SelectionReason, number> = { uncertain: 0, disappeared: 0, disagreement: 0, empty_frame: 0, representative_holdout: 0 };
  for (const frame of selected) for (const r of new Set(frame.reasons)) reasonCounts[r]++;
  for (const frame of representativeTest) for (const r of new Set<SelectionReason>([...frame.reasons, 'representative_holdout'])) reasonCounts[r]++;

  const hardPoolCount = valPool.length + trainPool.length, warnings: string[] = [];
  if (ignoredNonRepTest > 0) {
    warnings.push(`Ignored ${plural(ignoredNonRepTest, "non-representative 'test' candidate")}; untouched test holdout frames must be sampled independently before hard-frame ranking.`);
  }
  if (crossSplitDuplicates > 0) {
    warnings.push(`Prevented ${plural(crossSplitDuplicates, 'exact or perceptual near-duplicate frame')} from leaking across train/val/test splits (dHash distance <= ${minDhashDistance}).`);
  }
  if (droppedDuplicates > 0 && ((hardPoolCount > 0 && droppedDuplicates >= Math.max(5, Math.floor(candidates.length * 0.2))) || selected.length < budget)) {
    warnings.push(`Deduplicated ${plural(droppedDuplicates, 'near-duplicate frame')} (dHash distance <= ${minDhashDistance}); ${plural(selected.length, 'distinct hard frame')} selected.`);
  }
  if (droppedGuardGap > 0) warnings.push(`Skipped ${plural(droppedGuardGap, 'candidate frame')} within the ${guardGapSec}s cross-split guard gap.`);
  if (valPool.length > 0 && selectedValCount === 0) warnings.push(`No validation frames survived deduplication or guard-gap filtering (0 of ${valPool.length} val candidates kept); held-out validation material is missing.`);
  if (trainPool.length > 0 && selectedTrainCount === 0) warnings.push(`No training frames survived deduplication or guard-gap filtering (0 of ${trainPool.length} train candidates kept; all collided with held-out splits).`);
  if (selectedValCount === 0 && representativeTest.length === 0 && selected.length > 0) {
    warnings.push('No validation or untouched representative test frames were selected; add a separate holdout clip or enable split partitioning before evaluating.');
  }
  return { selected, representativeTest, droppedDuplicates, droppedGuardGap, reasonCounts, warnings };
}

const formatSignedDelta = (delta: number) => `${delta >= 0 ? '+' : ''}${(delta * 100).toFixed(1)} pp`;

/**
 * Compares before/after evaluation snapshots with strict setting verification, per-class regression
 * detection, and explicit disclosure when evaluated on checkpoint validation instead of untouched test.
 */
export function compareBeforeAfter(before: EvalRunSnapshot, after: EvalRunSnapshot): BeforeAfterComparison {
  const settingDifferences: string[] = [];
  const check = (cond: boolean, msg: string) => { if (cond) settingDifferences.push(msg); };
  check(before.split !== after.split, `Split differs: before ran on "${before.split}", after ran on "${after.split}".`);
  check(before.splitRole !== after.splitRole, `Split role differs: before used "${before.splitRole}", after used "${after.splitRole}".`);
  check(before.imgsz !== after.imgsz, `Image size differs: before imgsz=${before.imgsz}, after imgsz=${after.imgsz}.`);
  check(Math.abs(before.conf - after.conf) > FLOAT_SETTING_EPS, `Confidence threshold differs: before conf=${before.conf}, after conf=${after.conf}.`);
  check(Math.abs(before.iou - after.iou) > FLOAT_SETTING_EPS, `IoU threshold differs: before iou=${before.iou}, after iou=${after.iou}.`);
  check(before.images !== after.images, `Image count differs: before=${before.images}, after=${after.images}.`);
  check(before.boxes !== after.boxes, `Ground-truth box count differs: before=${before.boxes}, after=${after.boxes}.`);
  check(
    (before.datasetRevision !== undefined || after.datasetRevision !== undefined) && (!before.datasetRevision || !after.datasetRevision || before.datasetRevision !== after.datasetRevision),
    `Dataset revision changed or could not be verified across evaluations (before=${before.datasetRevision ?? 'unverified'}, after=${after.datasetRevision ?? 'unverified'}).`,
  );
  settingDifferences.push(...describeEffectiveMismatch(before.effective, after.effective));
  const beforeNote = before.presetOrResolutionNote?.trim() || null, afterNote = after.presetOrResolutionNote?.trim() || null;
  check(settingDifferences.length > 0 && Boolean(beforeNote || afterNote) && beforeNote !== afterNote, `Preset/resolution context: before=${beforeNote ?? 'none'}, after=${afterNote ?? 'none'}.`);

  const settingsMatched = settingDifferences.length === 0;
  const deltas: EvalMetrics = {
    map50_95: after.map50_95 - before.map50_95, map50: after.map50 - before.map50,
    precision: after.precision - before.precision, recall: after.recall - before.recall,
  };

  const beforeByClass = new Map(before.perClass.map((c) => [c.class, c]));
  const afterByClass = new Map(after.perClass.map((c) => [c.class, c]));
  const sortedIds = [...new Set([...beforeByClass.keys(), ...afterByClass.keys()])].sort((a, b) => a - b);
  const perClass: PerClassEvalDelta[] = [], improvedClasses: string[] = [], regressedClasses: string[] = [];

  for (const id of sortedIds) {
    const b = beforeByClass.get(id) ?? null, a = afterByClass.get(id) ?? null, name = a?.name ?? b?.name ?? `class ${id}`;
    const row: PerClassEvalDelta = {
      class: id, name, before: b, after: a,
      deltaMap50: b && a ? a.map50 - b.map50 : null,
      deltaMap50_95: b && a ? a.map50_95 - b.map50_95 : null,
      deltaPrecision: b && a ? a.precision - b.precision : null,
      deltaRecall: b && a ? a.recall - b.recall : null,
      status: !b ? 'added' : !a ? 'removed' : 'unchanged',
    };
    if (b && a) {
      const delta = Math.abs(row.deltaMap50_95!) <= METRIC_EPS ? row.deltaMap50! : row.deltaMap50_95!;
      if (delta < -METRIC_EPS) { row.status = 'regressed'; regressedClasses.push(name); }
      else if (delta > METRIC_EPS) { row.status = 'improved'; improvedClasses.push(name); }
    }
    perClass.push(row);
  }

  const splitRole: EvalSplitRole | 'mixed' = before.splitRole === after.splitRole ? before.splitRole : 'mixed';
  const disclosure = splitRole === 'checkpoint_val'
    ? 'Evaluated on the checkpoint-selection validation split (checkpoint_val), not an untouched test holdout; gains may be optimistic.'
    : splitRole === 'train'
      ? 'Evaluated on the training split; numbers reflect training fit rather than unseen generalization.'
      : splitRole === 'mixed'
        ? `Before and after evaluations ran on different split roles (${before.splitRole} vs ${after.splitRole}) and are not directly comparable.`
        : null;

  let verdict: BeforeAfterVerdict;
  if (!settingsMatched) {
    verdict = 'unmatched';
  } else {
    const { map50_95: dMap, map50: dMap50, precision: dPrec, recall: dRec } = deltas;
    const hasDrop = dMap50 < -METRIC_EPS || dPrec < -SECONDARY_EPS || dRec < -SECONDARY_EPS || regressedClasses.length > 0;
    const hasGain = dMap50 > METRIC_EPS || dPrec > SECONDARY_EPS || dRec > SECONDARY_EPS || improvedClasses.length > 0;
    verdict = dMap < -METRIC_EPS ? (!hasGain || (dMap <= -SECONDARY_EPS && dMap50 <= 0) ? 'regressed' : 'mixed')
      : dMap > METRIC_EPS ? (hasDrop ? 'mixed' : 'improved')
      : hasGain && hasDrop ? 'mixed'
      : hasGain ? 'improved'
      : hasDrop ? 'regressed'
      : 'unchanged';
  }

  const regNote = regressedClasses.length > 0 ? ` Regressed classes: ${regressedClasses.join(', ')}.` : '';
  const summary = verdict === 'unmatched'
    ? `Settings did not match (${plural(settingDifferences.length, 'difference')}); re-run both models with identical split, imgsz, conf, iou, and effective inference settings before judging improvement.`
    : verdict === 'improved'
      ? `${after.modelName} improved over ${before.modelName} (mAP50-95 ${formatSignedDelta(deltas.map50_95)}, mAP50 ${formatSignedDelta(deltas.map50)}).`
      : verdict === 'regressed'
        ? `${after.modelName} regressed vs ${before.modelName} (mAP50-95 ${formatSignedDelta(deltas.map50_95)}, mAP50 ${formatSignedDelta(deltas.map50)}).${regNote}`
        : verdict === 'mixed'
          ? `${after.modelName} had mixed results vs ${before.modelName} (mAP50-95 ${formatSignedDelta(deltas.map50_95)}, precision ${formatSignedDelta(deltas.precision)}, recall ${formatSignedDelta(deltas.recall)}).${regNote}`
          : `${after.modelName} matched ${before.modelName} within tolerance (mAP50-95 ${formatSignedDelta(deltas.map50_95)}).`;

  return { verdict, settingsMatched, settingDifferences, splitRole, disclosure, deltas, perClass, improvedClasses, regressedClasses, summary };
}
