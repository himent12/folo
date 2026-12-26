// Bounded long-video burst sampling and independent representative holdout planning.

export type SplitRole = 'train' | 'val' | 'test';
export type ClipRole = 'auto' | SplitRole;
export interface ClipSpec { clip: string; durationSec: number; fps?: number; role?: ClipRole; }

export interface SamplingConfig {
  /** Maximum total frames scheduled across the active-learning scan pool (and overall default cap). Default: 360. */
  maxSamples?: number;
  /** Nominal spacing (seconds) when a clip fits within its budget as a single contiguous sweep. Default: 0.5. */
  strideSec?: number;
  /** Consecutive frames per temporal burst when down-sampling long clips. Default: 6. */
  burstFrames?: number;
  /** Intra-burst frame spacing in seconds. Default: 0.5. */
  burstStepSec?: number;
  /** Minimum temporal guard gap (seconds) enforced between different splits carved from the same clip. Default: 15. */
  guardGapSec?: number;
  /** Target validation fraction when carving time blocks from a single clip. Default: 0.2. */
  valFraction?: number;
  /** Target untouched test holdout fraction when carving time blocks from a single clip. Default: 0.15. */
  testFraction?: number;
  /** Number of uniformly spaced representative holdout frames reserved for untouched `test`. Default: 15. */
  representativeTestBudget?: number;
  /** Optional minimum gap (seconds) between consecutive samples within the same clip. */
  minGapSameClipSec?: number;
}

export interface SamplePoint {
  clip: string; timestampMs: number; frameIndex: number; burstId: number;
  isBurstStart: boolean; splitRole: SplitRole; representative: boolean;
}
export interface ClipTimeRange {
  clip: string; splitRole: SplitRole; startSec: number; endSec: number;
  sampleCount: number; representative: boolean; source: 'whole_clip' | 'time_block';
}
export interface SamplingPlan {
  samples: SamplePoint[]; representativeHoldout: SamplePoint[]; clipRanges: ClipTimeRange[]; warnings: string[];
}

export const DEFAULT_SAMPLING_CONFIG: Required<Omit<SamplingConfig, 'minGapSameClipSec'>> = {
  maxSamples: 360, strideSec: 0.5, burstFrames: 6, burstStepSec: 0.5,
  guardGapSec: 15, valFraction: 0.2, testFraction: 0.15, representativeTestBudget: 15,
};

interface PlannedRange {
  clip: ClipSpec; splitRole: SplitRole; startSec: number; endSec: number;
  representative: boolean; source: 'whole_clip' | 'time_block';
}

const EOF_MARGIN_SEC = 0.05;
const clamp = (v: number, lo: number, hi: number) => Math.min(hi, Math.max(lo, v));
const maxTimestampSec = (durationSec: number) => Math.max(0, durationSec - EOF_MARGIN_SEC);
const rangeOf = (
  clip: ClipSpec, splitRole: SplitRole, startSec: number, endSec: number,
  source: 'whole_clip' | 'time_block' = 'time_block', representative = splitRole === 'test',
): PlannedRange => ({ clip, splitRole, startSec, endSec, representative, source });

function frameIndexFor(timestampMs: number, clip: ClipSpec, fallbackIndex: number): number {
  if (typeof clip.fps === 'number' && Number.isFinite(clip.fps) && clip.fps > 0) {
    return clamp(Math.round((timestampMs / 1000) * clip.fps), 0, Math.max(1, Math.floor(clip.durationSec * clip.fps)) - 1);
  }
  return fallbackIndex;
}

/** Allocates integer budgets across ranges proportionally to duration while guaranteeing >= 1 where possible. */
function allocateBudgets(ranges: readonly PlannedRange[], totalBudget: number): number[] {
  const n = ranges.length;
  if (n === 0 || totalBudget <= 0) return ranges.map(() => 0);
  if (totalBudget < n) {
    const out = ranges.map(() => 0);
    const ranked = ranges.map((r, i) => ({ i, dur: Math.max(0, r.endSec - r.startSec) })).sort((a, b) => b.dur - a.dur || a.i - b.i);
    for (let k = 0; k < totalBudget; k++) out[ranked[k]!.i] = 1;
    return out;
  }
  const weights = ranges.map((r) => Math.max(0.001, r.endSec - r.startSec));
  const totalWeight = weights.reduce((a, b) => a + b, 0);
  const floors = new Array<number>(n).fill(1), remaining = totalBudget - n;
  const fracs: { i: number; frac: number }[] = [];
  let assigned = 0;
  for (let i = 0; i < n; i++) {
    const exact = (remaining * weights[i]!) / totalWeight, extra = Math.floor(exact);
    floors[i] = 1 + extra; assigned += extra; fracs.push({ i, frac: exact - extra });
  }
  fracs.sort((a, b) => b.frac - a.frac || a.i - b.i);
  for (let k = 0; k < remaining - assigned; k++) floors[fracs[k]!.i]!++;
  return floors;
}

function sampleRange(
  range: PlannedRange, budget: number, strideSec: number, burstFrames: number,
  burstStepSec: number, minGapSec: number, nextBurstId: () => number,
): SamplePoint[] {
  if (budget <= 0) return [];
  const startMs = Math.ceil(range.startSec * 1000), endMs = Math.max(startMs, Math.floor(range.endSec * 1000));
  const spanMs = endMs - startMs, spanSec = spanMs / 1000;
  const effStride = Math.max(0.01, strideSec, minGapSec), effStep = Math.max(0.01, burstStepSec, minGapSec);
  const out: SamplePoint[] = [];

  // Suppress rounded duplicates before allocating a new independent burst or fallback frame index.
  function append(rawMs: number, sharedBurst?: number): void {
    const timestampMs = clamp(Math.round(rawMs), startMs, endMs), previous = out[out.length - 1];
    if (previous && timestampMs <= previous.timestampMs) return;
    const burstId = sharedBurst ?? nextBurstId();
    out.push({
      clip: range.clip.clip, timestampMs, frameIndex: frameIndexFor(timestampMs, range.clip, out.length),
      burstId, isBurstStart: previous?.burstId !== burstId, splitRole: range.splitRole, representative: range.representative,
    });
  }

  // Both holdouts and single-burst downsampling span the whole range. Only close scan points
  // share tracking history. Preserve the two spacing formulas' rounding at half milliseconds.
  function evenlySpaced(): SamplePoint[] {
    const minGapMs = Math.max(0, Math.round(minGapSec * 1000));
    const count = minGapMs > 0 ? Math.min(budget, Math.floor(spanMs / minGapMs) + 1) : budget;
    if (count <= 1 || spanMs === 0) { append((startMs + endMs) / 2); return out; }
    const stepMs = spanMs / (count - 1);
    const sharedBurst = !range.representative && stepMs <= effStep * 1000 * 1.5 ? nextBurstId() : undefined;
    for (let i = 0; i < count; i++) {
      if (range.representative) append(startMs + (i * spanMs) / (count - 1));
      else append(i === count - 1 ? endMs : startMs + i * stepMs, sharedBurst);
    }
    return out;
  }

  if (range.representative) return evenlySpaced();

  // Uniform contiguous sweep when the range fits inside its frame budget at `strideSec`.
  const uniformCount = spanSec === 0 ? 1 : Math.floor(spanSec / effStride) + 1;
  if (uniformCount <= budget) {
    const burstId = nextBurstId();
    for (let i = 0; i < uniformCount; i++) append(startMs + i * effStride * 1000, burstId);
    return out;
  }

  // Long-range bounded burst sampling: evenly distributed bursts reaching the final timestamp of the range.
  const k = Math.max(1, Math.min(burstFrames, budget)), burstSpanSec = (k - 1) * effStep;
  let burstCount = Math.max(1, Math.floor(budget / k));
  if (burstCount > 1 && burstSpanSec > 0) {
    burstCount = Math.min(burstCount, Math.max(1, Math.floor(spanSec / (burstSpanSec + effStep)) + 1));
  }
  if (burstCount === 1) return evenlySpaced();

  const lastBurstStartMs = Math.max(startMs, endMs - Math.round(burstSpanSec * 1000)), startSpanMs = lastBurstStartMs - startMs;
  for (let b = 0; b < burstCount; b++) {
    const burstId = nextBurstId();
    const burstStartMs = b === burstCount - 1 ? lastBurstStartMs : Math.round(startMs + (b * startSpanMs) / (burstCount - 1));
    for (let f = 0; f < k; f++) {
      append(b === burstCount - 1 && f === k - 1 ? endMs : burstStartMs + f * effStep * 1000, burstId);
    }
  }
  return out;
}

function carveTrainValBlocks(clip: ClipSpec, valFraction: number, guardGapSec: number, minBlockSec: number, warnings: string[], reason: string): PlannedRange[] {
  const endCap = maxTimestampSec(clip.durationSec), valDur = clip.durationSec * valFraction;
  const valStart = endCap - valDur, trainEnd = valStart - guardGapSec;
  if (valFraction > 0 && valDur >= minBlockSec && trainEnd >= minBlockSec) {
    warnings.push(`Validation split carved from a tail time block of "${clip.clip}" (${valStart.toFixed(1)}s–${endCap.toFixed(1)}s) with a ${guardGapSec}s guard gap ${reason}.`);
    return [rangeOf(clip, 'train', 0, trainEnd), rangeOf(clip, 'val', valStart, endCap)];
  }
  if (valFraction > 0) {
    warnings.push(`Clip "${clip.clip}" (${clip.durationSec.toFixed(1)}s) is too short to carve a separate validation block with a ${guardGapSec}s guard gap; assigned entirely to train.`);
  }
  return [rangeOf(clip, 'train', 0, endCap, 'whole_clip')];
}

function carveSingleClipBlocks(clip: ClipSpec, valFraction: number, testFraction: number, guardGapSec: number, minBlockSec: number, warnings: string[]): PlannedRange[] {
  if (testFraction <= 0) return carveTrainValBlocks(clip, valFraction, guardGapSec, minBlockSec, warnings, 'because test sampling is disabled');
  const endCap = maxTimestampSec(clip.durationSec), testDur = clip.durationSec * testFraction, testStart = endCap - testDur;
  const valEnd = testStart - guardGapSec, valDur = valFraction > 0 ? clip.durationSec * valFraction : 0;
  const valStart = valEnd - valDur, trainEnd3 = valStart - guardGapSec;

  if (valFraction > 0 && testDur >= minBlockSec && valDur >= minBlockSec && trainEnd3 >= minBlockSec) {
    warnings.push(
      `Single clip "${clip.clip}" partitioned into time blocks with ${guardGapSec}s guard gaps: `
      + `train (0.0s–${trainEnd3.toFixed(1)}s), val (${valStart.toFixed(1)}s–${valEnd.toFixed(1)}s), `
      + `and untouched representative test (${testStart.toFixed(1)}s–${endCap.toFixed(1)}s).`,
    );
    return [rangeOf(clip, 'train', 0, trainEnd3), rangeOf(clip, 'val', valStart, valEnd), rangeOf(clip, 'test', testStart, endCap)];
  }

  const trainEnd2 = testStart - guardGapSec;
  if (testDur >= minBlockSec && trainEnd2 >= minBlockSec) {
    warnings.push(
      `Single clip "${clip.clip}" (${clip.durationSec.toFixed(1)}s) partitioned into train (0.0s–${trainEnd2.toFixed(1)}s) `
      + `and untouched representative test (${testStart.toFixed(1)}s–${endCap.toFixed(1)}s) with a ${guardGapSec}s guard gap${valFraction > 0 ? '; too short for a separate validation block.' : '.'}`,
    );
    return [rangeOf(clip, 'train', 0, trainEnd2), rangeOf(clip, 'test', testStart, endCap)];
  }

  const shortMsg = `Single clip "${clip.clip}" (${clip.durationSec.toFixed(1)}s) is too short to carve an untouched test block separated by a ${guardGapSec}s guard gap`;
  if (valFraction > 0) {
    warnings.push(`${shortMsg}.`);
    return carveTrainValBlocks(clip, valFraction, guardGapSec, minBlockSec, warnings, 'because an untouched test block could not be carved');
  }
  warnings.push(`${shortMsg}; assigned entirely to train.`);
  return [rangeOf(clip, 'train', 0, endCap, 'whole_clip')];
}

/**
 * Builds a deterministic, bounded video sampling plan with independent representative holdout
 * frames carved out before hard-frame ranking and strict guard gaps across intra-clip splits.
 */
export function planVideoSampling(clips: readonly ClipSpec[], config?: SamplingConfig): SamplingPlan {
  const maxSamples = Math.max(0, Math.floor(config?.maxSamples ?? DEFAULT_SAMPLING_CONFIG.maxSamples));
  const strideSec = Math.max(0.01, config?.strideSec ?? DEFAULT_SAMPLING_CONFIG.strideSec);
  const burstFrames = Math.max(1, Math.floor(config?.burstFrames ?? DEFAULT_SAMPLING_CONFIG.burstFrames));
  const burstStepSec = Math.max(0.01, config?.burstStepSec ?? DEFAULT_SAMPLING_CONFIG.burstStepSec);
  const guardGapSec = Math.max(0, config?.guardGapSec ?? DEFAULT_SAMPLING_CONFIG.guardGapSec);
  const valFraction = clamp(config?.valFraction ?? DEFAULT_SAMPLING_CONFIG.valFraction, 0, 0.45);
  const testFraction = clamp(config?.testFraction ?? DEFAULT_SAMPLING_CONFIG.testFraction, 0, 0.45);
  const repBudget = Math.max(0, Math.floor(config?.representativeTestBudget ?? DEFAULT_SAMPLING_CONFIG.representativeTestBudget));
  const minGapSameClipSec = Math.max(0, config?.minGapSameClipSec ?? 0), minBlockSec = Math.max(1, strideSec);

  const warnings: string[] = [];
  const groups: Record<ClipRole, ClipSpec[]> = { train: [], val: [], test: [], auto: [] };
  for (const c of clips) {
    if (!Number.isFinite(c.durationSec) || c.durationSec <= 0) {
      warnings.push(`Skipped clip "${c.clip}" with non-positive duration (${c.durationSec}).`);
      continue;
    }
    const role = c.role || 'auto';
    if (Object.hasOwn(groups, role)) groups[role].push(c);
  }

  const plannedRanges: PlannedRange[] = [];
  const whole = (clip: ClipSpec, splitRole: SplitRole) => plannedRanges.push(rangeOf(clip, splitRole, 0, maxTimestampSec(clip.durationSec), 'whole_clip'));
  for (const role of ['train', 'val', 'test'] as const) for (const clip of groups[role]) whole(clip, role);

  const { auto } = groups, hasTrain = groups.train.length > 0, hasVal = groups.val.length > 0, hasTest = groups.test.length > 0;
  if (auto.length === 1 && !hasTest && !hasTrain && !hasVal) {
    plannedRanges.push(...carveSingleClipBlocks(auto[0]!, valFraction, testFraction, guardGapSec, minBlockSec, warnings));
  } else {
    const test = !hasTest && (auto.length >= 2 || hasTrain) ? auto.pop() : undefined;
    if (auto.length >= 2) {
      const val = (test || !hasVal) ? auto.pop() : undefined;
      for (const clip of auto) whole(clip, 'train');
      if (val) whole(val, 'val');
    } else if (auto.length === 1) {
      const first = auto[0]!;
      if (hasVal) whole(first, 'train');
      else if (hasTest && hasTrain) whole(first, 'val');
      else {
        const reason = test ? `because 2 auto clips were provided ("${test.clip}" is reserved as untouched representative test)` : 'because only one non-test clip was provided';
        plannedRanges.push(...carveTrainValBlocks(first, valFraction, guardGapSec, minBlockSec, warnings, reason));
      }
    }
    if (test) whole(test, 'test');
  }

  const holdoutRanges = plannedRanges.filter((r) => r.representative);
  const scanRanges = plannedRanges.filter((r) => !r.representative);
  const holdoutBudget = holdoutRanges.length > 0
    ? Math.min(repBudget, scanRanges.length > 0 && maxSamples > 0 ? Math.max(1, Math.floor(maxSamples / 2)) : maxSamples)
    : 0;

  let burstSeq = 0;
  const nextBurstId = () => burstSeq++, rangeSampleCounts = new Map<PlannedRange, number>();
  const sampleRanges = (ranges: PlannedRange[], budget: number) => {
    const budgets = allocateBudgets(ranges, budget), points: SamplePoint[] = [];
    for (const [i, range] of ranges.entries()) {
      const pts = sampleRange(range, budgets[i]!, strideSec, burstFrames, burstStepSec, minGapSameClipSec, nextBurstId);
      rangeSampleCounts.set(range, pts.length);
      points.push(...pts);
    }
    return points;
  };

  const samples = sampleRanges(scanRanges, Math.max(0, maxSamples - holdoutBudget));
  const representativeHoldout = sampleRanges(holdoutRanges, holdoutBudget);
  const clipRanges: ClipTimeRange[] = plannedRanges.map((r) => ({
    clip: r.clip.clip, splitRole: r.splitRole, startSec: r.startSec, endSec: r.endSec,
    sampleCount: rangeSampleCounts.get(r) ?? 0, representative: r.representative, source: r.source,
  }));
  return { samples, representativeHoldout, clipRanges, warnings };
}
