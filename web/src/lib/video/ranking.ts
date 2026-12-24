// Deterministic diverse top-K review frame selection, cross-split anti-leakage, and honest before/after evaluation math.
import type { EffectiveInference, ScoredBox, Split } from '$lib/api/types';
import {
  DEFAULT_DHASH_THRESHOLD,
  LUMA_CELL_DIFF_THRESH,
  LUMA_GRID_LEN,
  LUMA_MAX_DIFF_CELLS,
  hammingDistance,
  lumaGridsNearDuplicate,
} from './dhash';
import { describeEffectiveMismatch, effectiveSettingsMatch } from './effective';
import type { SelectionReason } from './signals';

export { describeEffectiveMismatch, effectiveSettingsMatch };

/** Default hard-frame review queue budget. */
export const DEFAULT_REVIEW_BUDGET = 50;

export interface CandidateFrame {
  id: string;
  clip: string;
  timestampMs: number;
  frameIndex: number;
  width: number;
  height: number;
  dhash: bigint;
  /** Optional 64x36 mean-luminance signature (length 2304) to disambiguate static-camera dHash collisions. */
  lumaGrid?: Uint8Array;
  /** Optional exact content hash / key (e.g. SHA-256) that always blocks byte-identical copies across clips and splits. */
  contentKey?: string;
  boxes: ScoredBox[];
  reasons: SelectionReason[];
  detail: string;
  uncertaintyScore: number;
  disappearanceScore: number;
  disagreementScore: number;
  priorityScore: number;
  splitHint: Split;
  representative?: boolean;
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
  selected: CandidateFrame[];
  representativeTest: CandidateFrame[];
  droppedDuplicates: number;
  droppedGuardGap: number;
  reasonCounts: Record<SelectionReason, number>;
  warnings: string[];
}

export interface PerClassEvalSnapshot {
  class: number;
  name: string;
  map50: number;
  map50_95: number;
  precision: number;
  recall: number;
}

export type EvalSplitRole = 'untouched_test' | 'checkpoint_val' | 'train';

export interface EvalRunSnapshot {
  modelId: string;
  modelName: string;
  split: Split;
  splitRole: EvalSplitRole;
  imgsz: number;
  conf: number;
  iou: number;
  images: number;
  boxes: number;
  map50: number;
  map50_95: number;
  precision: number;
  recall: number;
  perClass: readonly PerClassEvalSnapshot[];
  /** Optional dataset revision verified across evaluation calls (`null` if revision changed or could not be verified). */
  datasetRevision?: string | null;
  /** Optional server-reported effective inference execution settings returned by `POST /api/val`. */
  effective?: EffectiveInference | null;
  presetOrResolutionNote?: string | null;
}

export type PerClassDeltaStatus = 'improved' | 'regressed' | 'unchanged' | 'added' | 'removed';

export interface PerClassEvalDelta {
  class: number;
  name: string;
  before: PerClassEvalSnapshot | null;
  after: PerClassEvalSnapshot | null;
  deltaMap50: number | null;
  deltaMap50_95: number | null;
  deltaPrecision: number | null;
  deltaRecall: number | null;
  status: PerClassDeltaStatus;
}

export type BeforeAfterVerdict = 'improved' | 'regressed' | 'mixed' | 'unchanged' | 'unmatched';

export interface BeforeAfterComparison {
  verdict: BeforeAfterVerdict;
  settingsMatched: boolean;
  settingDifferences: string[];
  splitRole: EvalSplitRole | 'mixed';
  disclosure: string | null;
  deltas: {
    map50_95: number;
    map50: number;
    precision: number;
    recall: number;
  };
  perClass: PerClassEvalDelta[];
  improvedClasses: string[];
  regressedClasses: string[];
  summary: string;
}

const ACTIVE_REASONS: readonly SelectionReason[] = ['disappeared', 'disagreement', 'empty_frame', 'uncertain'];
const METRIC_EPS = 0.001;
const SECONDARY_EPS = 0.01;
const FLOAT_SETTING_EPS = 1e-6;

function clamp01(v: number): number {
  return Number.isFinite(v) ? Math.min(1, Math.max(0, v)) : 0;
}

/** Combines normalized active-learning signal scores into a single deterministic priority in `[0, 1]`. */
export function computePriorityScore(scores: {
  uncertaintyScore: number;
  disappearanceScore: number;
  disagreementScore: number;
  emptyDrop?: boolean;
}): number {
  const u = clamp01(scores.uncertaintyScore);
  const d = clamp01(scores.disappearanceScore);
  const g = clamp01(scores.disagreementScore);
  const peak = Math.max(u, d, g, scores.emptyDrop ? 0.8 : 0);
  const support = (u + d + g - Math.max(u, d, g)) * 0.15;
  return clamp01(peak + support);
}

function compareCandidates(a: CandidateFrame, b: CandidateFrame): number {
  return (
    b.priorityScore - a.priorityScore
    || (a.clip < b.clip ? -1 : a.clip > b.clip ? 1 : 0)
    || a.timestampMs - b.timestampMs
    || (a.id < b.id ? -1 : a.id > b.id ? 1 : 0)
  );
}

function compareChronological(a: CandidateFrame, b: CandidateFrame): number {
  return (
    (a.clip < b.clip ? -1 : a.clip > b.clip ? 1 : 0)
    || a.timestampMs - b.timestampMs
    || (a.id < b.id ? -1 : a.id > b.id ? 1 : 0)
  );
}

function emptyReasonCounts(): Record<SelectionReason, number> {
  return {
    uncertain: 0,
    disappeared: 0,
    disagreement: 0,
    empty_frame: 0,
    representative_holdout: 0,
  };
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
  if (a.contentKey && b.contentKey && a.contentKey === b.contentKey) {
    return true;
  }
  const minDhashDistance = Math.max(0, Math.floor(opts?.minDhashDistance ?? DEFAULT_DHASH_THRESHOLD));
  if (hammingDistance(a.dhash, b.dhash) > minDhashDistance) {
    return false;
  }
  const useLocalLumaCheck = opts?.useLocalLumaCheck ?? true;
  if (
    useLocalLumaCheck
    && a.lumaGrid
    && b.lumaGrid
    && a.lumaGrid.length === LUMA_GRID_LEN
    && b.lumaGrid.length === LUMA_GRID_LEN
  ) {
    return lumaGridsNearDuplicate(
      a.lumaGrid,
      b.lumaGrid,
      opts?.lumaCellDiffThresh ?? LUMA_CELL_DIFF_THRESH,
      opts?.lumaMaxDiffCells ?? LUMA_MAX_DIFF_CELLS,
    );
  }
  return true;
}

/**
 * Selects a deterministic, perceptually diverse review queue up to `budget` frames while preserving
 * the untouched representative test holdout first, reserving a `val` quota so equal-priority `train`
 * clips cannot starve validation, and preventing cross-split leakage via exact/perceptual deduplication
 * (across all splits and clip IDs) plus same-clip `guardGapSec` enforcement.
 */
export function selectReviewFrames(
  candidates: readonly CandidateFrame[],
  opts?: ReviewSelectionOptions,
): ReviewSelectionResult {
  const budget = Math.max(0, Math.floor(opts?.budget ?? DEFAULT_REVIEW_BUDGET));
  const minDhashDistance = Math.max(0, Math.floor(opts?.minDhashDistance ?? DEFAULT_DHASH_THRESHOLD));
  const useLocalLumaCheck = opts?.useLocalLumaCheck ?? true;
  const lumaCellDiffThresh = opts?.lumaCellDiffThresh ?? LUMA_CELL_DIFF_THRESH;
  const lumaMaxDiffCells = opts?.lumaMaxDiffCells ?? LUMA_MAX_DIFF_CELLS;
  const rawValFrac = opts?.valBudgetFraction ?? 0.2;
  const valBudgetFraction = Number.isFinite(rawValFrac) ? Math.min(0.5, Math.max(0, rawValFrac)) : 0.2;
  const minTemporalGapMs = Math.max(0, opts?.minTemporalGapMs ?? 0);
  const guardGapSec = Math.max(0, opts?.guardGapSec ?? 15);
  const guardGapMs = guardGapSec * 1000;
  const diversifyReasons = opts?.diversifyReasons ?? true;

  const dedupOpts: NearDuplicateOptions = {
    minDhashDistance,
    useLocalLumaCheck,
    lumaCellDiffThresh,
    lumaMaxDiffCells,
  };

  const repPool: CandidateFrame[] = [];
  const valPool: CandidateFrame[] = [];
  const trainPool: CandidateFrame[] = [];
  let ignoredNonRepTest = 0;
  for (const c of candidates) {
    if (c.splitHint === 'test') {
      if (c.representative === true) repPool.push(c);
      else ignoredNonRepTest++;
    } else if (c.splitHint === 'train') {
      trainPool.push(c);
    } else {
      valPool.push(c);
    }
  }

  let droppedDuplicates = 0;
  let crossSplitDuplicates = 0;
  let droppedGuardGap = 0;

  // 1. Preserve representative holdout first (deduplicating within itself).
  repPool.sort(compareChronological);
  const representativeTest: CandidateFrame[] = [];
  for (const c of repPool) {
    const dup = representativeTest.some((kept) => framesAreNearDuplicates(c, kept, dedupOpts));
    if (dup) {
      droppedDuplicates++;
      continue;
    }
    representativeTest.push(c);
  }

  // 2. Deterministically rank val & train pools against all accepted frames (across every split and clip ID).
  valPool.sort(compareCandidates);
  trainPool.sort(compareCandidates);

  const selected: CandidateFrame[] = [];
  const allAccepted: CandidateFrame[] = [...representativeTest];
  const valHandled = new Uint8Array(valPool.length);
  const trainHandled = new Uint8Array(trainPool.length);
  const coveredReasons = new Set<SelectionReason>();

  const checkEligibility = (c: CandidateFrame): 'ok' | 'dup_same' | 'dup_cross' | 'guard_gap' | 'temporal_gap' => {
    for (const kept of allAccepted) {
      if (framesAreNearDuplicates(c, kept, dedupOpts)) {
        return kept.splitHint !== c.splitHint ? 'dup_cross' : 'dup_same';
      }
    }
    if (guardGapMs > 0) {
      for (const kept of allAccepted) {
        if (kept.clip === c.clip && kept.splitHint !== c.splitHint && Math.abs(c.timestampMs - kept.timestampMs) < guardGapMs) {
          return 'guard_gap';
        }
      }
    }
    if (minTemporalGapMs > 0) {
      for (const kept of selected) {
        if (kept.clip === c.clip && Math.abs(c.timestampMs - kept.timestampMs) < minTemporalGapMs) {
          return 'temporal_gap';
        }
      }
    }
    return 'ok';
  };

  const recordRejection = (verdict: 'dup_same' | 'dup_cross' | 'guard_gap' | 'temporal_gap'): void => {
    if (verdict === 'dup_cross') {
      droppedDuplicates++;
      crossSplitDuplicates++;
    } else if (verdict === 'dup_same') {
      droppedDuplicates++;
    } else if (verdict === 'guard_gap') {
      droppedGuardGap++;
    }
  };

  const pickFromPool = (pool: readonly CandidateFrame[], handled: Uint8Array, quota: number, seedDiversity: boolean): number => {
    if (quota <= 0 || pool.length === 0) return 0;
    let picked = 0;

    const acceptAt = (idx: number): void => {
      const c = pool[idx]!;
      handled[idx] = 1;
      selected.push(c);
      allAccepted.push(c);
      for (const r of c.reasons) coveredReasons.add(r);
      picked++;
    };

    // Phase A: accept top eligible candidate in this pool first, then seed uncovered active signal categories.
    for (let i = 0; i < pool.length && picked === 0; i++) {
      if (handled[i]) continue;
      const verdict = checkEligibility(pool[i]!);
      if (verdict === 'ok') {
        acceptAt(i);
      } else {
        handled[i] = 1;
        recordRejection(verdict);
      }
    }

    if (seedDiversity && picked < quota && budget >= ACTIVE_REASONS.length) {
      for (const reason of ACTIVE_REASONS) {
        if (picked >= quota || coveredReasons.has(reason)) continue;
        for (let i = 0; i < pool.length; i++) {
          if (handled[i]) continue;
          const c = pool[i]!;
          if (c.priorityScore <= 0 || !c.reasons.includes(reason)) continue;
          const verdict = checkEligibility(c);
          if (verdict === 'ok') {
            acceptAt(i);
            break;
          }
          handled[i] = 1;
          recordRejection(verdict);
        }
      }
    }

    // Phase B: fill remaining quota strictly in deterministic priority order.
    for (let i = 0; i < pool.length && picked < quota; i++) {
      if (handled[i]) continue;
      const verdict = checkEligibility(pool[i]!);
      handled[i] = 1;
      if (verdict === 'ok') {
        acceptAt(i);
      } else {
        recordRejection(verdict);
      }
    }

    return picked;
  };

  // Reserve a val quota whenever val candidates exist so equal-priority train clips cannot starve validation.
  let valQuota = 0;
  if (valPool.length > 0 && budget > 0) {
    if (trainPool.length === 0) {
      valQuota = Math.min(valPool.length, budget);
    } else if (budget >= 2 && valBudgetFraction > 0) {
      valQuota = Math.min(valPool.length, Math.max(1, Math.round(budget * valBudgetFraction)));
    }
  }

  let selectedValCount = pickFromPool(valPool, valHandled, valQuota, diversifyReasons);
  let selectedTrainCount = pickFromPool(trainPool, trainHandled, Math.max(0, budget - selected.length), diversifyReasons);

  // Spillover: if either split exhausted its distinct candidates before reaching `budget`, allow the other to fill remaining slots.
  if (selected.length < budget) {
    selectedValCount += pickFromPool(valPool, valHandled, budget - selected.length, false);
  }
  if (selected.length < budget) {
    selectedTrainCount += pickFromPool(trainPool, trainHandled, budget - selected.length, false);
  }

  selected.sort(compareCandidates);

  const reasonCounts = emptyReasonCounts();
  for (const frame of selected) {
    for (const r of new Set(frame.reasons)) reasonCounts[r]++;
  }
  for (const frame of representativeTest) {
    const reasons = new Set<SelectionReason>(frame.reasons);
    reasons.add('representative_holdout');
    for (const r of reasons) reasonCounts[r]++;
  }

  const hardPoolCount = valPool.length + trainPool.length;
  const warnings: string[] = [];
  if (ignoredNonRepTest > 0) {
    warnings.push(
      `Ignored ${ignoredNonRepTest} non-representative 'test' ${ignoredNonRepTest === 1 ? 'candidate' : 'candidates'}; untouched test holdout frames must be sampled independently before hard-frame ranking.`,
    );
  }
  if (crossSplitDuplicates > 0) {
    warnings.push(
      `Prevented ${crossSplitDuplicates} exact or perceptual near-duplicate ${crossSplitDuplicates === 1 ? 'frame' : 'frames'} `
      + `from leaking across train/val/test splits (dHash distance <= ${minDhashDistance}).`,
    );
  }
  if (droppedDuplicates > 0) {
    const highDupRate = hardPoolCount > 0 && droppedDuplicates >= Math.max(5, Math.floor(candidates.length * 0.2));
    if (highDupRate || selected.length < budget) {
      warnings.push(
        `Deduplicated ${droppedDuplicates} near-duplicate ${droppedDuplicates === 1 ? 'frame' : 'frames'} `
        + `(dHash distance <= ${minDhashDistance}); ${selected.length} distinct hard ${selected.length === 1 ? 'frame' : 'frames'} selected.`,
      );
    }
  }
  if (droppedGuardGap > 0) {
    warnings.push(
      `Skipped ${droppedGuardGap} candidate ${droppedGuardGap === 1 ? 'frame' : 'frames'} within the ${guardGapSec}s cross-split guard gap.`,
    );
  }
  if (valPool.length > 0 && selectedValCount === 0) {
    warnings.push(
      `No validation frames survived deduplication or guard-gap filtering (0 of ${valPool.length} val candidates kept); held-out validation material is missing.`,
    );
  }
  if (trainPool.length > 0 && selectedTrainCount === 0) {
    warnings.push(
      `No training frames survived deduplication or guard-gap filtering (0 of ${trainPool.length} train candidates kept; all collided with held-out splits).`,
    );
  }
  if (selectedValCount === 0 && representativeTest.length === 0 && selected.length > 0) {
    warnings.push(
      'No validation or untouched representative test frames were selected; add a separate holdout clip or enable split partitioning before evaluating.',
    );
  }

  return { selected, representativeTest, droppedDuplicates, droppedGuardGap, reasonCounts, warnings };
}

function formatSignedDelta(delta: number): string {
  const pct = (delta * 100).toFixed(1);
  return delta >= 0 ? `+${pct} pp` : `${pct} pp`;
}

/**
 * Compares before/after evaluation snapshots with strict setting verification, per-class regression
 * detection, and explicit disclosure when evaluated on checkpoint validation instead of untouched test.
 */
export function compareBeforeAfter(before: EvalRunSnapshot, after: EvalRunSnapshot): BeforeAfterComparison {
  const settingDifferences: string[] = [];
  if (before.split !== after.split) {
    settingDifferences.push(`Split differs: before ran on "${before.split}", after ran on "${after.split}".`);
  }
  if (before.splitRole !== after.splitRole) {
    settingDifferences.push(`Split role differs: before used "${before.splitRole}", after used "${after.splitRole}".`);
  }
  if (before.imgsz !== after.imgsz) {
    settingDifferences.push(`Image size differs: before imgsz=${before.imgsz}, after imgsz=${after.imgsz}.`);
  }
  if (Math.abs(before.conf - after.conf) > FLOAT_SETTING_EPS) {
    settingDifferences.push(`Confidence threshold differs: before conf=${before.conf}, after conf=${after.conf}.`);
  }
  if (Math.abs(before.iou - after.iou) > FLOAT_SETTING_EPS) {
    settingDifferences.push(`IoU threshold differs: before iou=${before.iou}, after iou=${after.iou}.`);
  }
  if (before.images !== after.images) {
    settingDifferences.push(`Image count differs: before=${before.images}, after=${after.images}.`);
  }
  if (before.boxes !== after.boxes) {
    settingDifferences.push(`Ground-truth box count differs: before=${before.boxes}, after=${after.boxes}.`);
  }
  if (before.datasetRevision !== undefined || after.datasetRevision !== undefined) {
    if (!before.datasetRevision || !after.datasetRevision || before.datasetRevision !== after.datasetRevision) {
      settingDifferences.push(
        `Dataset revision changed or could not be verified across evaluations (before=${before.datasetRevision ?? 'unverified'}, after=${after.datasetRevision ?? 'unverified'}).`,
      );
    }
  }
  settingDifferences.push(...describeEffectiveMismatch(before.effective, after.effective));

  const beforeNote = before.presetOrResolutionNote?.trim() || null;
  const afterNote = after.presetOrResolutionNote?.trim() || null;
  if (settingDifferences.length > 0 && (beforeNote || afterNote) && beforeNote !== afterNote) {
    settingDifferences.push(
      `Preset/resolution context: before=${beforeNote ?? 'none'}, after=${afterNote ?? 'none'}.`,
    );
  }

  const settingsMatched = settingDifferences.length === 0;
  const deltas = {
    map50_95: after.map50_95 - before.map50_95,
    map50: after.map50 - before.map50,
    precision: after.precision - before.precision,
    recall: after.recall - before.recall,
  };

  const beforeByClass = new Map<number, PerClassEvalSnapshot>();
  const afterByClass = new Map<number, PerClassEvalSnapshot>();
  const classIds = new Set<number>();
  for (const c of before.perClass) {
    beforeByClass.set(c.class, c);
    classIds.add(c.class);
  }
  for (const c of after.perClass) {
    afterByClass.set(c.class, c);
    classIds.add(c.class);
  }

  const sortedIds = [...classIds].sort((a, b) => a - b);
  const perClass: PerClassEvalDelta[] = [];
  const improvedClasses: string[] = [];
  const regressedClasses: string[] = [];

  for (const id of sortedIds) {
    const b = beforeByClass.get(id) ?? null;
    const a = afterByClass.get(id) ?? null;
    const name = a?.name ?? b?.name ?? `class ${id}`;

    if (b && a) {
      const dMap50 = a.map50 - b.map50;
      const dMap50_95 = a.map50_95 - b.map50_95;
      const dPrec = a.precision - b.precision;
      const dRec = a.recall - b.recall;

      let status: PerClassDeltaStatus = 'unchanged';
      if (dMap50_95 < -METRIC_EPS || (Math.abs(dMap50_95) <= METRIC_EPS && dMap50 < -METRIC_EPS)) {
        status = 'regressed';
        regressedClasses.push(name);
      } else if (dMap50_95 > METRIC_EPS || (Math.abs(dMap50_95) <= METRIC_EPS && dMap50 > METRIC_EPS)) {
        status = 'improved';
        improvedClasses.push(name);
      }
      perClass.push({
        class: id,
        name,
        before: b,
        after: a,
        deltaMap50: dMap50,
        deltaMap50_95: dMap50_95,
        deltaPrecision: dPrec,
        deltaRecall: dRec,
        status,
      });
    } else if (a) {
      perClass.push({
        class: id,
        name,
        before: null,
        after: a,
        deltaMap50: null,
        deltaMap50_95: null,
        deltaPrecision: null,
        deltaRecall: null,
        status: 'added',
      });
    } else if (b) {
      perClass.push({
        class: id,
        name,
        before: b,
        after: null,
        deltaMap50: null,
        deltaMap50_95: null,
        deltaPrecision: null,
        deltaRecall: null,
        status: 'removed',
      });
    }
  }

  const splitRole: EvalSplitRole | 'mixed' = before.splitRole === after.splitRole ? before.splitRole : 'mixed';
  let disclosure: string | null = null;
  if (splitRole === 'checkpoint_val') {
    disclosure = 'Evaluated on the checkpoint-selection validation split (checkpoint_val), not an untouched test holdout; gains may be optimistic.';
  } else if (splitRole === 'train') {
    disclosure = 'Evaluated on the training split; numbers reflect training fit rather than unseen generalization.';
  } else if (splitRole === 'mixed') {
    disclosure = `Before and after evaluations ran on different split roles (${before.splitRole} vs ${after.splitRole}) and are not directly comparable.`;
  }

  let verdict: BeforeAfterVerdict;
  if (!settingsMatched) {
    verdict = 'unmatched';
  } else {
    const { map50_95: dMap, map50: dMap50, precision: dPrec, recall: dRec } = deltas;
    const hasSecondaryDrop = dMap50 < -METRIC_EPS || dPrec < -SECONDARY_EPS || dRec < -SECONDARY_EPS || regressedClasses.length > 0;
    const hasSecondaryGain = dMap50 > METRIC_EPS || dPrec > SECONDARY_EPS || dRec > SECONDARY_EPS || improvedClasses.length > 0;

    if (dMap < -METRIC_EPS) {
      verdict = (!hasSecondaryGain || (dMap <= -SECONDARY_EPS && dMap50 <= 0)) ? 'regressed' : 'mixed';
    } else if (dMap > METRIC_EPS) {
      verdict = hasSecondaryDrop ? 'mixed' : 'improved';
    } else if (hasSecondaryGain && hasSecondaryDrop) {
      verdict = 'mixed';
    } else if (hasSecondaryGain) {
      verdict = 'improved';
    } else if (hasSecondaryDrop) {
      verdict = 'regressed';
    } else {
      verdict = 'unchanged';
    }
  }

  let summary: string;
  if (verdict === 'unmatched') {
    summary = `Settings did not match (${settingDifferences.length} difference${settingDifferences.length === 1 ? '' : 's'}); re-run both models with identical split, imgsz, conf, iou, and effective inference settings before judging improvement.`;
  } else if (verdict === 'improved') {
    summary = `${after.modelName} improved over ${before.modelName} (mAP50-95 ${formatSignedDelta(deltas.map50_95)}, mAP50 ${formatSignedDelta(deltas.map50)}).`;
  } else if (verdict === 'regressed') {
    const regNote = regressedClasses.length > 0 ? ` Regressed classes: ${regressedClasses.join(', ')}.` : '';
    summary = `${after.modelName} regressed vs ${before.modelName} (mAP50-95 ${formatSignedDelta(deltas.map50_95)}, mAP50 ${formatSignedDelta(deltas.map50)}).${regNote}`;
  } else if (verdict === 'mixed') {
    const regNote = regressedClasses.length > 0 ? ` Regressed classes: ${regressedClasses.join(', ')}.` : '';
    summary = `${after.modelName} had mixed results vs ${before.modelName} (mAP50-95 ${formatSignedDelta(deltas.map50_95)}, precision ${formatSignedDelta(deltas.precision)}, recall ${formatSignedDelta(deltas.recall)}).${regNote}`;
  } else {
    summary = `${after.modelName} matched ${before.modelName} within tolerance (mAP50-95 ${formatSignedDelta(deltas.map50_95)}).`;
  }

  return {
    verdict,
    settingsMatched,
    settingDifferences,
    splitRole,
    disclosure,
    deltas,
    perClass,
    improvedClasses,
    regressedClasses,
    summary,
  };
}
