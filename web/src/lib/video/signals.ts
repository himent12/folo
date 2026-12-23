// Active-learning frame signal extraction: uncertainty, disappearing tracks, and two-model disagreement.
import type { Box, ScoredBox } from '$lib/api/types';

export type SelectionReason =
  | 'uncertain'
  | 'disappeared'
  | 'disagreement'
  | 'empty_frame'
  | 'representative_holdout';

export type TrackableBox = ScoredBox & { track_id?: number };

export interface UncertaintyOptions {
  /** Minimum detection confidence considered active. Default: 0.25. */
  confThreshold?: number;
  /** Upper bound of the borderline/uncertain confidence band. Default: 0.6. */
  uncertainMaxConf?: number;
  /** Minimum IoU between different-class boxes to count as multi-class ambiguity. Default: 0.55. */
  duplicateIoU?: number;
}

export interface UncertaintySignal {
  score: number;
  uncertainCount: number;
  ambiguousPairs: number;
  minScore: number | null;
  detail: string | null;
}

export interface DisappearanceOptions {
  /** Minimum observations before a track is considered established. Default: 2. */
  minHits?: number;
  /** Maximum consecutive missed frames kept before retiring a lost track. Default: 3. */
  maxMissedFrames?: number;
  /** Fraction of frame width/height treated as the viewport exit border. Default: 0.06. */
  borderMarginFrac?: number;
  /** Greedy IoU association threshold when detections lack explicit `track_id`s. Default: 0.3. */
  fallbackMatchIoU?: number;
  /** Maximum missed-frame gap (inclusive) for a reappearing track to count as bridged flicker. Default: 2. */
  flickerWindowFrames?: number;
  /** Spatial IoU threshold to detect a bridged flicker across newly assigned track IDs. Default: 0.25. */
  flickerMatchIoU?: number;
}

export interface DisappearanceSignal {
  score: number;
  disappearedCount: number;
  bridgedFlickerCount: number;
  emptyDrop: boolean;
  detail: string | null;
}

export interface DisagreementOptions {
  /** Minimum IoU to pair boxes between Model A and Model B. Default: 0.5. */
  matchIoU?: number;
  /** Minimum confidence difference on matched boxes to score as confidence disagreement. Default: 0.25. */
  confGapThresh?: number;
}

export interface DisagreementSignal {
  score: number;
  unmatchedPrimary: number;
  unmatchedCompare: number;
  classMismatches: number;
  maxConfGap: number;
  detail: string | null;
}

function clamp01(v: number): number {
  return Number.isFinite(v) ? Math.min(1, Math.max(0, v)) : 0;
}

/** Exact pixel-space `xyxy` intersection-over-union (`0..1`). */
export function boxIoU(a: Pick<Box, 'x1' | 'y1' | 'x2' | 'y2'>, b: Pick<Box, 'x1' | 'y1' | 'x2' | 'y2'>): number {
  const ix = Math.max(0, Math.min(a.x2, b.x2) - Math.max(a.x1, b.x1));
  const iy = Math.max(0, Math.min(a.y2, b.y2) - Math.max(a.y1, b.y1));
  const inter = ix * iy;
  if (inter <= 0) return 0;
  const areaA = Math.max(0, a.x2 - a.x1) * Math.max(0, a.y2 - a.y1);
  const areaB = Math.max(0, b.x2 - b.x1) * Math.max(0, b.y2 - b.y1);
  const union = areaA + areaB - inter;
  return union > 0 ? inter / union : 0;
}

/**
 * Scores model uncertainty on a single frame from borderline-confidence detections
 * and overlapping multi-class predictions.
 */
export function scoreUncertainty(boxes: readonly ScoredBox[], opts?: UncertaintyOptions): UncertaintySignal {
  const confThreshold = opts?.confThreshold ?? 0.25;
  const uncertainMaxConf = Math.max(confThreshold, opts?.uncertainMaxConf ?? 0.6);
  const duplicateIoU = opts?.duplicateIoU ?? 0.55;

  const active = boxes.filter((b) => b.score >= confThreshold);
  if (active.length === 0) {
    return { score: 0, uncertainCount: 0, ambiguousPairs: 0, minScore: null, detail: null };
  }

  let minScore = Infinity;
  let uncertainCount = 0;
  let maxBoxUncertainty = 0;
  const bandSpan = Math.max(1e-6, uncertainMaxConf - confThreshold);

  for (const b of active) {
    if (b.score < minScore) minScore = b.score;
    if (b.score <= uncertainMaxConf) {
      uncertainCount++;
      // Highest priority near the confidence threshold or mid-band uncertainty.
      const frac = (b.score - confThreshold) / bandSpan;
      const boxU = 1 - 0.65 * frac;
      if (boxU > maxBoxUncertainty) maxBoxUncertainty = boxU;
    }
  }

  let ambiguousPairs = 0;
  for (let i = 0; i < active.length; i++) {
    const a = active[i]!;
    for (let j = i + 1; j < active.length; j++) {
      const b = active[j]!;
      if (a.class !== b.class && boxIoU(a, b) >= duplicateIoU) {
        ambiguousPairs++;
      }
    }
  }

  const confScore = uncertainCount > 0
    ? clamp01(maxBoxUncertainty * 0.72 + Math.min(1, uncertainCount / 4) * 0.28)
    : 0;
  const ambigScore = ambiguousPairs > 0
    ? clamp01(0.65 + 0.35 * Math.min(1, ambiguousPairs / 3))
    : 0;
  const score = clamp01(Math.max(confScore, ambigScore) + 0.15 * Math.min(confScore, ambigScore));

  const parts: string[] = [];
  if (uncertainCount > 0) {
    parts.push(`${uncertainCount} borderline ${uncertainCount === 1 ? 'box' : 'boxes'} (min ${minScore.toFixed(2)})`);
  }
  if (ambiguousPairs > 0) {
    parts.push(`${ambiguousPairs} overlapping class ${ambiguousPairs === 1 ? 'conflict' : 'conflicts'}`);
  }

  return {
    score,
    uncertainCount,
    ambiguousPairs,
    minScore: Number.isFinite(minScore) ? minScore : null,
    detail: parts.length > 0 ? parts.join(', ') : null,
  };
}

interface TrackState {
  key: string;
  explicitId: number | null;
  classId: number;
  name: string;
  box: Box;
  vx: number;
  vy: number;
  hits: number;
  missedFrames: number;
  missingWasInterior: boolean;
}

function shiftBox(b: Box, dx: number, dy: number): Box {
  return { class: b.class, x1: b.x1 + dx, y1: b.y1 + dy, x2: b.x2 + dx, y2: b.y2 + dy };
}

function boxCenter(b: Pick<Box, 'x1' | 'y1' | 'x2' | 'y2'>): [number, number] {
  return [(b.x1 + b.x2) / 2, (b.y1 + b.y2) / 2];
}

function isNearBorder(
  lastBox: Box,
  predBox: Box,
  vx: number,
  vy: number,
  width: number,
  height: number,
  borderMarginFrac: number,
): boolean {
  if (width <= 0 || height <= 0 || borderMarginFrac <= 0) return false;
  const mx = width * borderMarginFrac;
  const my = height * borderMarginFrac;
  if (predBox.x1 <= mx || predBox.y1 <= my || predBox.x2 >= width - mx || predBox.y2 >= height - my) {
    return true;
  }
  if (
    (lastBox.x1 <= mx && vx <= 0)
    || (lastBox.x2 >= width - mx && vx >= 0)
    || (lastBox.y1 <= my && vy <= 0)
    || (lastBox.y2 >= height - my && vy >= 0)
  ) {
    return true;
  }
  return false;
}

/**
 * Stateful temporal detector for interior object disappearances, bridged flicker drops, and sudden empty frames.
 * Supports explicit `track_id`s from `FoloTracker` as well as deterministic greedy IoU fallback tracking.
 * Call `reset()` at burst and clip boundaries so time jumps never trigger false disappearances.
 */
export class DisappearanceDetector {
  readonly #minHits: number;
  readonly #maxMissedFrames: number;
  readonly #borderMarginFrac: number;
  readonly #fallbackMatchIoU: number;
  readonly #flickerWindowFrames: number;
  readonly #flickerMatchIoU: number;
  #tracks = new Map<string, TrackState>();
  #nextFallbackId = 1;

  constructor(opts?: DisappearanceOptions) {
    this.#minHits = Math.max(1, Math.floor(opts?.minHits ?? 2));
    this.#maxMissedFrames = Math.max(1, Math.floor(opts?.maxMissedFrames ?? 3));
    this.#borderMarginFrac = clamp01(opts?.borderMarginFrac ?? 0.06);
    this.#fallbackMatchIoU = clamp01(opts?.fallbackMatchIoU ?? 0.3);
    this.#flickerWindowFrames = Math.max(1, Math.floor(opts?.flickerWindowFrames ?? 2));
    this.#flickerMatchIoU = clamp01(opts?.flickerMatchIoU ?? 0.25);
  }

  /** Clears all tracked history; call at every burst or clip boundary. */
  reset(): void {
    this.#tracks.clear();
    this.#nextFallbackId = 1;
  }

  /** Number of currently tracked (active or recently missed) objects. */
  get activeTrackCount(): number {
    let count = 0;
    for (const t of this.#tracks.values()) {
      if (t.missedFrames === 0) count++;
    }
    return count;
  }

  update(boxes: readonly TrackableBox[], width: number, height: number): DisappearanceSignal {
    const matchedKeys = new Set<string>();
    const matchedDetIndices = new Set<number>();
    let bridgedFlickerCount = 0;

    // 1. Direct association for detections carrying explicit track IDs.
    for (let i = 0; i < boxes.length; i++) {
      const b = boxes[i]!;
      if (typeof b.track_id !== 'number' || !Number.isFinite(b.track_id)) continue;
      const key = `id:${b.track_id}`;
      if (matchedKeys.has(key)) {
        matchedDetIndices.add(i);
        continue;
      }
      const existing = this.#tracks.get(key);
      if (existing) {
        matchedKeys.add(key);
        matchedDetIndices.add(i);
        if (this.#applyMatch(existing, b)) bridgedFlickerCount++;
      }
    }

    // 2. Greedy IoU fallback association for detections without explicit track IDs.
    const fallbackDets: number[] = [];
    for (let i = 0; i < boxes.length; i++) {
      if (matchedDetIndices.has(i)) continue;
      const b = boxes[i]!;
      if (typeof b.track_id === 'number' && Number.isFinite(b.track_id)) continue;
      fallbackDets.push(i);
    }

    if (fallbackDets.length > 0 && this.#tracks.size > 0) {
      const pairs: { key: string; detIdx: number; iou: number }[] = [];
      for (const track of this.#tracks.values()) {
        if (matchedKeys.has(track.key) || track.explicitId !== null) continue;
        const step = track.missedFrames + 1;
        const pred = shiftBox(track.box, track.vx * step, track.vy * step);
        for (const detIdx of fallbackDets) {
          const det = boxes[detIdx]!;
          if (det.class !== track.classId) continue;
          const overlap = Math.max(boxIoU(det, pred), boxIoU(det, track.box));
          if (overlap >= this.#fallbackMatchIoU) {
            pairs.push({ key: track.key, detIdx, iou: overlap });
          }
        }
      }
      pairs.sort((a, b) => b.iou - a.iou || (a.key < b.key ? -1 : a.key > b.key ? 1 : 0) || a.detIdx - b.detIdx);
      for (const pair of pairs) {
        if (matchedKeys.has(pair.key) || matchedDetIndices.has(pair.detIdx)) continue;
        const track = this.#tracks.get(pair.key)!;
        matchedKeys.add(pair.key);
        matchedDetIndices.add(pair.detIdx);
        if (this.#applyMatch(track, boxes[pair.detIdx]!)) bridgedFlickerCount++;
      }
    }

    // 3. Check unmatched detections for spatial bridged-flicker recovery of recently vanished interior tracks
    //    (e.g., when a tracker emits a new track_id after a 1-2 frame drop) and create new tracks.
    const retiredMissingKeys = new Set<string>();
    const seenNewKeys = new Set<string>();
    const newTracks: TrackState[] = [];
    for (let i = 0; i < boxes.length; i++) {
      if (matchedDetIndices.has(i)) continue;
      const b = boxes[i]!;
      const explicitId = typeof b.track_id === 'number' && Number.isFinite(b.track_id) ? b.track_id : null;
      const candidateKey = explicitId !== null ? `id:${explicitId}` : null;
      if (candidateKey !== null && seenNewKeys.has(candidateKey)) continue;
      let bestMissing: TrackState | null = null;
      let bestIoU = this.#flickerMatchIoU;
      for (const track of this.#tracks.values()) {
        if (matchedKeys.has(track.key) || retiredMissingKeys.has(track.key)) continue;
        if (
          track.classId !== b.class
          || !track.missingWasInterior
          || track.hits < this.#minHits
          || track.missedFrames < 1
          || track.missedFrames > this.#flickerWindowFrames
        ) {
          continue;
        }
        const pred = shiftBox(track.box, track.vx * (track.missedFrames + 1), track.vy * (track.missedFrames + 1));
        const overlap = Math.max(boxIoU(b, pred), boxIoU(b, track.box));
        if (overlap >= bestIoU) {
          bestIoU = overlap;
          bestMissing = track;
        }
      }
      if (bestMissing) {
        bridgedFlickerCount++;
        retiredMissingKeys.add(bestMissing.key);
      }

      const key = candidateKey ?? `iou:${this.#nextFallbackId++}`;
      seenNewKeys.add(key);
      newTracks.push({
        key,
        explicitId,
        classId: b.class,
        name: b.name,
        box: { class: b.class, x1: b.x1, y1: b.y1, x2: b.x2, y2: b.y2 },
        vx: bestMissing ? bestMissing.vx : 0,
        vy: bestMissing ? bestMissing.vy : 0,
        hits: bestMissing ? bestMissing.hits + 1 : 1,
        missedFrames: 0,
        missingWasInterior: false,
      });
    }

    // 4. Advance unmatched existing tracks and detect interior disappearances.
    let disappearedCount = 0;
    const toDelete: string[] = [...retiredMissingKeys];

    for (const track of this.#tracks.values()) {
      if (matchedKeys.has(track.key) || retiredMissingKeys.has(track.key)) continue;
      track.missedFrames++;
      if (track.missedFrames === 1 && track.hits >= this.#minHits) {
        const pred = shiftBox(track.box, track.vx, track.vy);
        if (!isNearBorder(track.box, pred, track.vx, track.vy, width, height, this.#borderMarginFrac)) {
          disappearedCount++;
          track.missingWasInterior = true;
        }
      }
      if (track.missedFrames > this.#maxMissedFrames) {
        toDelete.push(track.key);
      }
    }

    for (const key of toDelete) this.#tracks.delete(key);
    for (const t of newTracks) this.#tracks.set(t.key, t);

    const emptyDrop = boxes.length === 0 && disappearedCount > 0;
    if (disappearedCount === 0 && bridgedFlickerCount === 0) {
      return { score: 0, disappearedCount: 0, bridgedFlickerCount: 0, emptyDrop: false, detail: null };
    }

    const disappearScore = disappearedCount > 0 ? Math.min(1, 0.55 + 0.15 * Math.min(3, disappearedCount)) : 0;
    const flickerScore = bridgedFlickerCount > 0 ? Math.min(1, 0.78 + 0.12 * Math.min(2, bridgedFlickerCount)) : 0;
    const bonus = (emptyDrop ? 0.15 : 0) + (disappearedCount > 0 && bridgedFlickerCount > 0 ? 0.1 : 0);
    const score = clamp01(Math.max(disappearScore, flickerScore) + bonus);

    const parts: string[] = [];
    if (emptyDrop) {
      parts.push(`sudden empty frame (${disappearedCount} interior ${disappearedCount === 1 ? 'track' : 'tracks'} vanished)`);
    } else if (disappearedCount > 0) {
      parts.push(`${disappearedCount} tracked ${disappearedCount === 1 ? 'object' : 'objects'} disappeared inside frame`);
    }
    if (bridgedFlickerCount > 0) {
      parts.push(`${bridgedFlickerCount} ${bridgedFlickerCount === 1 ? 'object' : 'objects'} flickered back after drop`);
    }

    return { score, disappearedCount, bridgedFlickerCount, emptyDrop, detail: parts.join(', ') };
  }

  #applyMatch(track: TrackState, box: TrackableBox): boolean {
    const isFlicker = track.missingWasInterior
      && track.hits >= this.#minHits
      && track.missedFrames >= 1
      && track.missedFrames <= this.#flickerWindowFrames;
    const [oldCx, oldCy] = boxCenter(track.box);
    const [newCx, newCy] = boxCenter(box);
    const steps = track.missedFrames + 1;
    const instVx = (newCx - oldCx) / steps;
    const instVy = (newCy - oldCy) / steps;
    if (track.hits === 1) {
      track.vx = instVx;
      track.vy = instVy;
    } else {
      track.vx = 0.5 * track.vx + 0.5 * instVx;
      track.vy = 0.5 * track.vy + 0.5 * instVy;
    }
    track.box = { class: box.class, x1: box.x1, y1: box.y1, x2: box.x2, y2: box.y2 };
    track.name = box.name;
    track.hits++;
    track.missedFrames = 0;
    track.missingWasInterior = false;
    return isFlicker;
  }
}

/**
 * Scores disagreement between two models' detections on the same frame via greedy IoU matching
 * (unmatched primary/compare boxes, cross-class overlaps, localization drift, and confidence gaps).
 */
export function scoreModelDisagreement(
  primary: readonly ScoredBox[],
  compare: readonly ScoredBox[],
  opts?: DisagreementOptions,
): DisagreementSignal {
  const matchIoU = clamp01(opts?.matchIoU ?? 0.5);
  const confGapThresh = clamp01(opts?.confGapThresh ?? 0.25);

  if (primary.length === 0 && compare.length === 0) {
    return { score: 0, unmatchedPrimary: 0, unmatchedCompare: 0, classMismatches: 0, maxConfGap: 0, detail: null };
  }

  const usedPrimary = new Uint8Array(primary.length);
  const usedCompare = new Uint8Array(compare.length);

  // Pass 1: greedy same-class IoU matching.
  const sameClassPairs: { i: number; j: number; iou: number }[] = [];
  for (let i = 0; i < primary.length; i++) {
    const a = primary[i]!;
    for (let j = 0; j < compare.length; j++) {
      const b = compare[j]!;
      if (a.class !== b.class) continue;
      const overlap = boxIoU(a, b);
      if (overlap >= matchIoU) sameClassPairs.push({ i, j, iou: overlap });
    }
  }
  sameClassPairs.sort((a, b) => b.iou - a.iou || a.i - b.i || a.j - b.j);

  let sameClassMatches = 0;
  let maxConfGap = 0;
  let locDriftSum = 0;
  for (const pair of sameClassPairs) {
    if (usedPrimary[pair.i] || usedCompare[pair.j]) continue;
    usedPrimary[pair.i] = 1;
    usedCompare[pair.j] = 1;
    sameClassMatches++;
    const gap = Math.abs(primary[pair.i]!.score - compare[pair.j]!.score);
    if (gap > maxConfGap) maxConfGap = gap;
    if (pair.iou < 0.85) {
      locDriftSum += (0.85 - pair.iou) / Math.max(1e-6, 0.85 - matchIoU);
    }
  }

  // Pass 2: greedy cross-class overlap matching to separate class conflicts from pure misses.
  const crossClassPairs: { i: number; j: number; iou: number }[] = [];
  for (let i = 0; i < primary.length; i++) {
    if (usedPrimary[i]) continue;
    const a = primary[i]!;
    for (let j = 0; j < compare.length; j++) {
      if (usedCompare[j]) continue;
      const overlap = boxIoU(a, compare[j]!);
      if (overlap >= matchIoU) crossClassPairs.push({ i, j, iou: overlap });
    }
  }
  crossClassPairs.sort((a, b) => b.iou - a.iou || a.i - b.i || a.j - b.j);

  let classMismatches = 0;
  for (const pair of crossClassPairs) {
    if (usedPrimary[pair.i] || usedCompare[pair.j]) continue;
    usedPrimary[pair.i] = 1;
    usedCompare[pair.j] = 1;
    classMismatches++;
  }

  let unmatchedPrimary = 0;
  for (let i = 0; i < primary.length; i++) if (!usedPrimary[i]) unmatchedPrimary++;
  let unmatchedCompare = 0;
  for (let j = 0; j < compare.length; j++) if (!usedCompare[j]) unmatchedCompare++;

  const denom = Math.max(1, sameClassMatches + classMismatches + unmatchedPrimary + unmatchedCompare);
  const presenceScore = unmatchedPrimary + unmatchedCompare > 0
    ? clamp01(0.45 + 0.55 * ((unmatchedPrimary + 1.1 * unmatchedCompare) / denom))
    : 0;
  const classScore = classMismatches > 0
    ? clamp01(0.6 + 0.4 * (classMismatches / denom))
    : 0;
  const confScore = maxConfGap >= confGapThresh
    ? clamp01(0.35 + 0.65 * ((maxConfGap - confGapThresh) / Math.max(1e-6, 1 - confGapThresh)))
    : 0;
  const locScore = sameClassMatches > 0 ? clamp01((locDriftSum / sameClassMatches) * 0.45) : 0;

  const activeSignals = (presenceScore > 0 ? 1 : 0) + (classScore > 0 ? 1 : 0) + (confScore > 0 ? 1 : 0);
  const score = clamp01(Math.max(presenceScore, classScore, confScore, locScore) + (activeSignals >= 2 ? 0.1 : 0));

  const parts: string[] = [];
  if (unmatchedCompare > 0) parts.push(`${unmatchedCompare} missed vs compare model`);
  if (unmatchedPrimary > 0) parts.push(`${unmatchedPrimary} primary-only ${unmatchedPrimary === 1 ? 'box' : 'boxes'}`);
  if (classMismatches > 0) parts.push(`${classMismatches} class ${classMismatches === 1 ? 'mismatch' : 'mismatches'}`);
  if (maxConfGap >= confGapThresh) parts.push(`conf gap ${maxConfGap.toFixed(2)}`);
  if (parts.length === 0 && locScore > 0) parts.push('localization offset between models');

  return {
    score,
    unmatchedPrimary,
    unmatchedCompare,
    classMismatches,
    maxConfGap,
    detail: parts.length > 0 ? parts.join(', ') : null,
  };
}
