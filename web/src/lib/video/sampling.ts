// Bounded long-video burst sampling and independent representative holdout planning.

export type SplitRole = 'train' | 'val' | 'test';
export type ClipRole = 'auto' | SplitRole;

export interface ClipSpec {
  clip: string;
  durationSec: number;
  fps?: number;
  role?: ClipRole;
}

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
  clip: string;
  timestampMs: number;
  frameIndex: number;
  burstId: number;
  isBurstStart: boolean;
  splitRole: SplitRole;
  representative: boolean;
}

export interface ClipTimeRange {
  clip: string;
  splitRole: SplitRole;
  startSec: number;
  endSec: number;
  sampleCount: number;
  representative: boolean;
  source: 'whole_clip' | 'time_block';
}

export interface SamplingPlan {
  samples: SamplePoint[];
  representativeHoldout: SamplePoint[];
  clipRanges: ClipTimeRange[];
  warnings: string[];
}

export const DEFAULT_SAMPLING_CONFIG: Required<Omit<SamplingConfig, 'minGapSameClipSec'>> = {
  maxSamples: 360,
  strideSec: 0.5,
  burstFrames: 6,
  burstStepSec: 0.5,
  guardGapSec: 15,
  valFraction: 0.2,
  testFraction: 0.15,
  representativeTestBudget: 15,
};

interface PlannedRange {
  clip: ClipSpec;
  splitRole: SplitRole;
  startSec: number;
  endSec: number;
  representative: boolean;
  source: 'whole_clip' | 'time_block';
}

const EOF_MARGIN_SEC = 0.05;

function clamp(v: number, lo: number, hi: number): number {
  return Math.min(hi, Math.max(lo, v));
}

function maxTimestampSec(durationSec: number): number {
  return Math.max(0, durationSec - EOF_MARGIN_SEC);
}

function frameIndexFor(timestampMs: number, clip: ClipSpec, fallbackIndex: number): number {
  if (typeof clip.fps === 'number' && Number.isFinite(clip.fps) && clip.fps > 0) {
    const totalFrames = Math.max(1, Math.floor(clip.durationSec * clip.fps));
    return clamp(Math.round((timestampMs / 1000) * clip.fps), 0, totalFrames - 1);
  }
  return fallbackIndex;
}

/** Allocates integer budgets across ranges proportionally to duration while guaranteeing >= 1 where possible. */
function allocateBudgets(ranges: readonly PlannedRange[], totalBudget: number): number[] {
  const n = ranges.length;
  if (n === 0 || totalBudget <= 0) return ranges.map(() => 0);
  if (totalBudget < n) {
    const out = ranges.map(() => 0);
    const ranked = ranges
      .map((r, i) => ({ i, dur: Math.max(0, r.endSec - r.startSec) }))
      .sort((a, b) => b.dur - a.dur || a.i - b.i);
    for (let k = 0; k < totalBudget; k++) out[ranked[k]!.i] = 1;
    return out;
  }

  const weights = ranges.map((r) => Math.max(0.001, r.endSec - r.startSec));
  const totalWeight = weights.reduce((a, b) => a + b, 0);
  const floors = new Array<number>(n).fill(1);
  const remaining = totalBudget - n;
  const fracs: { i: number; frac: number }[] = [];
  let assigned = 0;

  for (let i = 0; i < n; i++) {
    const exact = (remaining * weights[i]!) / totalWeight;
    const extra = Math.floor(exact);
    floors[i] = 1 + extra;
    assigned += extra;
    fracs.push({ i, frac: exact - extra });
  }

  fracs.sort((a, b) => b.frac - a.frac || a.i - b.i);
  for (let k = 0; k < remaining - assigned; k++) {
    floors[fracs[k]!.i] = floors[fracs[k]!.i]! + 1;
  }
  return floors;
}

function sampleUniformHoldout(
  range: PlannedRange,
  budget: number,
  nextBurstId: () => number,
  minGapSec: number,
): SamplePoint[] {
  if (budget <= 0) return [];
  const startMs = Math.ceil(range.startSec * 1000);
  const endMs = Math.max(startMs, Math.floor(range.endSec * 1000));
  const spanMs = endMs - startMs;
  const minGapMs = Math.max(0, Math.round(minGapSec * 1000));
  const effectiveCount = minGapMs > 0 ? Math.min(budget, Math.floor(spanMs / minGapMs) + 1) : budget;

  if (effectiveCount <= 1 || spanMs === 0) {
    const ts = Math.round((startMs + endMs) / 2);
    return [{
      clip: range.clip.clip,
      timestampMs: ts,
      frameIndex: frameIndexFor(ts, range.clip, 0),
      burstId: nextBurstId(),
      isBurstStart: true,
      splitRole: 'test',
      representative: true,
    }];
  }

  const out: SamplePoint[] = [];
  let lastTs = -1;
  for (let i = 0; i < effectiveCount; i++) {
    const rawTs = Math.round(startMs + (i * spanMs) / (effectiveCount - 1));
    const ts = clamp(rawTs, startMs, endMs);
    if (ts <= lastTs) continue;
    lastTs = ts;
    out.push({
      clip: range.clip.clip,
      timestampMs: ts,
      frameIndex: frameIndexFor(ts, range.clip, out.length),
      burstId: nextBurstId(),
      isBurstStart: true,
      splitRole: 'test',
      representative: true,
    });
  }
  return out;
}

function sampleScanRange(
  range: PlannedRange,
  budget: number,
  strideSec: number,
  burstFrames: number,
  burstStepSec: number,
  minGapSec: number,
  nextBurstId: () => number,
): SamplePoint[] {
  if (budget <= 0) return [];
  const startMs = Math.ceil(range.startSec * 1000);
  const endMs = Math.max(startMs, Math.floor(range.endSec * 1000));
  const spanSec = (endMs - startMs) / 1000;
  const effStride = Math.max(0.01, strideSec, minGapSec);
  const effStep = Math.max(0.01, burstStepSec, minGapSec);

  // Uniform contiguous sweep when the range fits inside its frame budget at `strideSec`.
  const uniformCount = spanSec === 0 ? 1 : Math.floor(spanSec / effStride) + 1;
  if (uniformCount <= budget) {
    const burstId = nextBurstId();
    const out: SamplePoint[] = [];
    let lastTs = -1;
    for (let i = 0; i < uniformCount; i++) {
      const ts = clamp(Math.round(startMs + i * effStride * 1000), startMs, endMs);
      if (ts <= lastTs) continue;
      lastTs = ts;
      out.push({
        clip: range.clip.clip,
        timestampMs: ts,
        frameIndex: frameIndexFor(ts, range.clip, out.length),
        burstId,
        isBurstStart: out.length === 0,
        splitRole: range.splitRole,
        representative: false,
      });
    }
    return out;
  }

  // Long-range bounded burst sampling: evenly distributed bursts reaching the final timestamp of the range.
  const k = Math.max(1, Math.min(burstFrames, budget));
  let burstCount = Math.max(1, Math.floor(budget / k));
  const burstSpanSec = (k - 1) * effStep;

  // Ensure bursts never overlap each other if burstStepSec > strideSec.
  if (burstCount > 1 && burstSpanSec > 0) {
    const minSpacing = burstSpanSec + effStep;
    const maxNonOverlapping = Math.max(1, Math.floor(spanSec / minSpacing) + 1);
    if (burstCount > maxNonOverlapping) burstCount = maxNonOverlapping;
  }

  const out: SamplePoint[] = [];
  let lastTs = -1;

  if (burstCount === 1) {
    const spanMs = endMs - startMs;
    const minGapMs = Math.max(0, Math.round(minGapSec * 1000));
    const effectiveCount = minGapMs > 0 ? Math.min(budget, Math.floor(spanMs / minGapMs) + 1) : budget;
    if (effectiveCount <= 1 || spanMs === 0) {
      const ts = Math.round((startMs + endMs) / 2);
      return [{
        clip: range.clip.clip,
        timestampMs: ts,
        frameIndex: frameIndexFor(ts, range.clip, 0),
        burstId: nextBurstId(),
        isBurstStart: true,
        splitRole: range.splitRole,
        representative: false,
      }];
    }
    const stepMs = spanMs / (effectiveCount - 1);
    const contiguous = stepMs <= effStep * 1000 * 1.5;
    let burstId = nextBurstId();
    for (let f = 0; f < effectiveCount; f++) {
      const ts = f === effectiveCount - 1 ? endMs : clamp(Math.round(startMs + f * stepMs), startMs, endMs);
      if (ts <= lastTs) continue;
      if (f > 0 && !contiguous) burstId = nextBurstId();
      lastTs = ts;
      out.push({
        clip: range.clip.clip,
        timestampMs: ts,
        frameIndex: frameIndexFor(ts, range.clip, out.length),
        burstId,
        isBurstStart: f === 0 || !contiguous,
        splitRole: range.splitRole,
        representative: false,
      });
    }
    return out;
  }

  const burstSpanMs = Math.round(burstSpanSec * 1000);
  const lastBurstStartMs = Math.max(startMs, endMs - burstSpanMs);
  const startSpanMs = lastBurstStartMs - startMs;

  for (let b = 0; b < burstCount; b++) {
    const burstId = nextBurstId();
    const burstStartMs = b === burstCount - 1
      ? lastBurstStartMs
      : Math.round(startMs + (b * startSpanMs) / (burstCount - 1));
    let burstEmitted = 0;
    for (let f = 0; f < k; f++) {
      const rawTs = b === burstCount - 1 && f === k - 1
        ? endMs
        : Math.round(burstStartMs + f * effStep * 1000);
      const ts = clamp(rawTs, startMs, endMs);
      if (ts <= lastTs) continue;
      lastTs = ts;
      out.push({
        clip: range.clip.clip,
        timestampMs: ts,
        frameIndex: frameIndexFor(ts, range.clip, out.length),
        burstId,
        isBurstStart: burstEmitted === 0,
        splitRole: range.splitRole,
        representative: false,
      });
      burstEmitted++;
    }
  }
  return out;
}

function carveTrainValBlocks(
  clip: ClipSpec,
  valFraction: number,
  guardGapSec: number,
  minBlockSec: number,
  warnings: string[],
  reason: string,
): PlannedRange[] {
  const endCap = maxTimestampSec(clip.durationSec);
  const valDur = clip.durationSec * valFraction;
  const valStart = endCap - valDur;
  const trainEnd = valStart - guardGapSec;

  if (valFraction > 0 && valDur >= minBlockSec && trainEnd >= minBlockSec) {
    warnings.push(
      `Validation split carved from a tail time block of "${clip.clip}" (${valStart.toFixed(1)}s–${endCap.toFixed(1)}s) `
      + `with a ${guardGapSec}s guard gap ${reason}.`,
    );
    return [
      { clip, splitRole: 'train', startSec: 0, endSec: trainEnd, representative: false, source: 'time_block' },
      { clip, splitRole: 'val', startSec: valStart, endSec: endCap, representative: false, source: 'time_block' },
    ];
  }

  if (valFraction > 0) {
    warnings.push(
      `Clip "${clip.clip}" (${clip.durationSec.toFixed(1)}s) is too short to carve a separate validation block with a ${guardGapSec}s guard gap; assigned entirely to train.`,
    );
  }
  return [{ clip, splitRole: 'train', startSec: 0, endSec: endCap, representative: false, source: 'whole_clip' }];
}

function carveSingleClipBlocks(
  clip: ClipSpec,
  valFraction: number,
  testFraction: number,
  guardGapSec: number,
  minBlockSec: number,
  warnings: string[],
): PlannedRange[] {
  if (testFraction <= 0) {
    return carveTrainValBlocks(clip, valFraction, guardGapSec, minBlockSec, warnings, 'because test sampling is disabled');
  }

  const endCap = maxTimestampSec(clip.durationSec);
  const testDur = clip.durationSec * testFraction;
  const testStart = endCap - testDur;
  const valEnd = testStart - guardGapSec;
  const valDur = valFraction > 0 ? clip.durationSec * valFraction : 0;
  const valStart = valEnd - valDur;
  const trainEnd3 = valStart - guardGapSec;

  // Prefer 3 contiguous time blocks (train | guard | val | guard | test) when duration supports both gaps.
  if (valFraction > 0 && testDur >= minBlockSec && valDur >= minBlockSec && trainEnd3 >= minBlockSec) {
    warnings.push(
      `Single clip "${clip.clip}" partitioned into time blocks with ${guardGapSec}s guard gaps: `
      + `train (0.0s–${trainEnd3.toFixed(1)}s), val (${valStart.toFixed(1)}s–${valEnd.toFixed(1)}s), `
      + `and untouched representative test (${testStart.toFixed(1)}s–${endCap.toFixed(1)}s).`,
    );
    return [
      { clip, splitRole: 'train', startSec: 0, endSec: trainEnd3, representative: false, source: 'time_block' },
      { clip, splitRole: 'val', startSec: valStart, endSec: valEnd, representative: false, source: 'time_block' },
      { clip, splitRole: 'test', startSec: testStart, endSec: endCap, representative: true, source: 'time_block' },
    ];
  }

  // Fallback to 2 blocks (train | guard | test) when val is disabled or clip is too short for two guard gaps.
  const trainEnd2 = testStart - guardGapSec;
  if (testDur >= minBlockSec && trainEnd2 >= minBlockSec) {
    const valNote = valFraction > 0 ? '; too short for a separate validation block.' : '.';
    warnings.push(
      `Single clip "${clip.clip}" (${clip.durationSec.toFixed(1)}s) partitioned into train (0.0s–${trainEnd2.toFixed(1)}s) `
      + `and untouched representative test (${testStart.toFixed(1)}s–${endCap.toFixed(1)}s) with a ${guardGapSec}s guard gap${valNote}`,
    );
    return [
      { clip, splitRole: 'train', startSec: 0, endSec: trainEnd2, representative: false, source: 'time_block' },
      { clip, splitRole: 'test', startSec: testStart, endSec: endCap, representative: true, source: 'time_block' },
    ];
  }

  if (valFraction > 0) {
    warnings.push(
      `Single clip "${clip.clip}" (${clip.durationSec.toFixed(1)}s) is too short to carve an untouched test block separated by a ${guardGapSec}s guard gap.`,
    );
    return carveTrainValBlocks(
      clip,
      valFraction,
      guardGapSec,
      minBlockSec,
      warnings,
      'because an untouched test block could not be carved',
    );
  }

  warnings.push(
    `Single clip "${clip.clip}" (${clip.durationSec.toFixed(1)}s) is too short to carve an untouched test block separated by a ${guardGapSec}s guard gap; assigned entirely to train.`,
  );
  return [{ clip, splitRole: 'train', startSec: 0, endSec: endCap, representative: false, source: 'whole_clip' }];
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
  const representativeTestBudget = Math.max(
    0,
    Math.floor(config?.representativeTestBudget ?? DEFAULT_SAMPLING_CONFIG.representativeTestBudget),
  );
  const minGapSameClipSec = Math.max(0, config?.minGapSameClipSec ?? 0);
  const minBlockSec = Math.max(1, strideSec);

  const warnings: string[] = [];
  const validClips: ClipSpec[] = [];
  for (const c of clips) {
    if (!Number.isFinite(c.durationSec) || c.durationSec <= 0) {
      warnings.push(`Skipped clip "${c.clip}" with non-positive duration (${c.durationSec}).`);
      continue;
    }
    validClips.push(c);
  }

  if (validClips.length === 0) {
    return { samples: [], representativeHoldout: [], clipRanges: [], warnings };
  }

  const explicitTrain = validClips.filter((c) => c.role === 'train');
  const explicitVal = validClips.filter((c) => c.role === 'val');
  const explicitTest = validClips.filter((c) => c.role === 'test');
  const autoClips = validClips.filter((c) => !c.role || c.role === 'auto');

  const plannedRanges: PlannedRange[] = [];

  for (const c of explicitTrain) {
    plannedRanges.push({ clip: c, splitRole: 'train', startSec: 0, endSec: maxTimestampSec(c.durationSec), representative: false, source: 'whole_clip' });
  }
  for (const c of explicitVal) {
    plannedRanges.push({ clip: c, splitRole: 'val', startSec: 0, endSec: maxTimestampSec(c.durationSec), representative: false, source: 'whole_clip' });
  }
  for (const c of explicitTest) {
    plannedRanges.push({ clip: c, splitRole: 'test', startSec: 0, endSec: maxTimestampSec(c.durationSec), representative: true, source: 'whole_clip' });
  }

  if (autoClips.length > 0) {
    if (explicitTest.length > 0) {
      if (explicitVal.length === 0 && autoClips.length >= 2) {
        const valClip = autoClips[autoClips.length - 1]!;
        for (let i = 0; i < autoClips.length - 1; i++) {
          const c = autoClips[i]!;
          plannedRanges.push({ clip: c, splitRole: 'train', startSec: 0, endSec: maxTimestampSec(c.durationSec), representative: false, source: 'whole_clip' });
        }
        plannedRanges.push({ clip: valClip, splitRole: 'val', startSec: 0, endSec: maxTimestampSec(valClip.durationSec), representative: false, source: 'whole_clip' });
      } else if (explicitVal.length === 0 && explicitTrain.length === 0 && autoClips.length === 1) {
        plannedRanges.push(
          ...carveTrainValBlocks(autoClips[0]!, valFraction, guardGapSec, minBlockSec, warnings, 'because only one non-test clip was provided'),
        );
      } else {
        for (const c of autoClips) {
          const role: SplitRole = explicitVal.length === 0 && explicitTrain.length > 0 ? 'val' : 'train';
          plannedRanges.push({ clip: c, splitRole: role, startSec: 0, endSec: maxTimestampSec(c.durationSec), representative: false, source: 'whole_clip' });
        }
      }
    } else if (autoClips.length >= 3) {
      const testClip = autoClips[autoClips.length - 1]!;
      const valClip = autoClips[autoClips.length - 2]!;
      for (let i = 0; i < autoClips.length - 2; i++) {
        const c = autoClips[i]!;
        plannedRanges.push({ clip: c, splitRole: 'train', startSec: 0, endSec: maxTimestampSec(c.durationSec), representative: false, source: 'whole_clip' });
      }
      plannedRanges.push({ clip: valClip, splitRole: 'val', startSec: 0, endSec: maxTimestampSec(valClip.durationSec), representative: false, source: 'whole_clip' });
      plannedRanges.push({ clip: testClip, splitRole: 'test', startSec: 0, endSec: maxTimestampSec(testClip.durationSec), representative: true, source: 'whole_clip' });
    } else if (autoClips.length === 2) {
      const first = autoClips[0]!;
      const second = autoClips[1]!;
      if (explicitVal.length > 0) {
        plannedRanges.push({ clip: first, splitRole: 'train', startSec: 0, endSec: maxTimestampSec(first.durationSec), representative: false, source: 'whole_clip' });
      } else {
        plannedRanges.push(
          ...carveTrainValBlocks(
            first,
            valFraction,
            guardGapSec,
            minBlockSec,
            warnings,
            `because 2 auto clips were provided ("${second.clip}" is reserved as untouched representative test)`,
          ),
        );
      }
      plannedRanges.push({ clip: second, splitRole: 'test', startSec: 0, endSec: maxTimestampSec(second.durationSec), representative: true, source: 'whole_clip' });
    } else {
      const only = autoClips[0]!;
      if (explicitTrain.length > 0) {
        plannedRanges.push({ clip: only, splitRole: 'test', startSec: 0, endSec: maxTimestampSec(only.durationSec), representative: true, source: 'whole_clip' });
      } else if (explicitVal.length > 0) {
        plannedRanges.push({ clip: only, splitRole: 'train', startSec: 0, endSec: maxTimestampSec(only.durationSec), representative: false, source: 'whole_clip' });
      } else {
        plannedRanges.push(...carveSingleClipBlocks(only, valFraction, testFraction, guardGapSec, minBlockSec, warnings));
      }
    }
  }

  const holdoutRanges = plannedRanges.filter((r) => r.representative);
  const scanRanges = plannedRanges.filter((r) => !r.representative);

  // Reserve representative holdout first (outside the hard-frame candidate pool) while honoring maxSamples.
  const holdoutBudget = holdoutRanges.length > 0
    ? (scanRanges.length > 0 && maxSamples > 0
      ? Math.min(representativeTestBudget, Math.max(1, Math.floor(maxSamples / 2)))
      : Math.min(representativeTestBudget, maxSamples))
    : 0;
  const holdoutBudgets = allocateBudgets(holdoutRanges, holdoutBudget);

  let burstSeq = 0;
  const nextBurstId = () => burstSeq++;

  const rangeSampleCounts = new Map<PlannedRange, number>();
  const scanBudgets = allocateBudgets(scanRanges, Math.max(0, maxSamples - holdoutBudget));
  const samples: SamplePoint[] = [];

  for (let i = 0; i < scanRanges.length; i++) {
    const r = scanRanges[i]!;
    const pts = sampleScanRange(r, scanBudgets[i]!, strideSec, burstFrames, burstStepSec, minGapSameClipSec, nextBurstId);
    rangeSampleCounts.set(r, pts.length);
    samples.push(...pts);
  }

  const representativeHoldout: SamplePoint[] = [];
  for (let i = 0; i < holdoutRanges.length; i++) {
    const r = holdoutRanges[i]!;
    const pts = sampleUniformHoldout(r, holdoutBudgets[i]!, nextBurstId, minGapSameClipSec);
    rangeSampleCounts.set(r, pts.length);
    representativeHoldout.push(...pts);
  }

  const clipRanges: ClipTimeRange[] = plannedRanges.map((r) => ({
    clip: r.clip.clip,
    splitRole: r.splitRole,
    startSec: r.startSec,
    endSec: r.endSec,
    sampleCount: rangeSampleCounts.get(r) ?? 0,
    representative: r.representative,
    source: r.source,
  }));

  return { samples, representativeHoldout, clipRanges, warnings };
}
