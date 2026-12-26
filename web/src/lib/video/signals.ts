// Active-learning frame signal extraction: uncertainty, disappearing tracks, and two-model disagreement.
import type { Box, ScoredBox } from '$lib/api/types';

export type SelectionReason = 'uncertain' | 'disappeared' | 'disagreement' | 'empty_frame' | 'representative_holdout';
export type TrackableBox = ScoredBox & { track_id?: number };

export interface UncertaintyOptions {
  /** Minimum detection confidence considered active. Default: 0.25. */
  confThreshold?: number;
  /** Upper bound of the borderline/uncertain confidence band. Default: 0.6. */
  uncertainMaxConf?: number;
  /** Minimum IoU between different-class boxes to count as multi-class ambiguity. Default: 0.55. */
  duplicateIoU?: number;
}
export interface UncertaintySignal { score: number; uncertainCount: number; ambiguousPairs: number; minScore: number | null; detail: string | null; }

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
export interface DisappearanceSignal { score: number; disappearedCount: number; bridgedFlickerCount: number; emptyDrop: boolean; detail: string | null; }

export interface DisagreementOptions {
  /** Minimum IoU to pair boxes between Model A and Model B. Default: 0.5. */
  matchIoU?: number;
  /** Minimum confidence difference on matched boxes to score as confidence disagreement. Default: 0.25. */
  confGapThresh?: number;
}
export interface DisagreementSignal { score: number; unmatchedPrimary: number; unmatchedCompare: number; classMismatches: number; maxConfGap: number; detail: string | null; }

const clamp01 = (v: number) => (Number.isFinite(v) ? Math.min(1, Math.max(0, v)) : 0);
const plainBox = (b: Box): Box => ({ class: b.class, x1: b.x1, y1: b.y1, x2: b.x2, y2: b.y2 });
const shiftBox = (b: Box, dx: number, dy: number): Box => ({ class: b.class, x1: b.x1 + dx, y1: b.y1 + dy, x2: b.x2 + dx, y2: b.y2 + dy });
const boxCenter = (b: Pick<Box, 'x1' | 'y1' | 'x2' | 'y2'>): [number, number] => [(b.x1 + b.x2) / 2, (b.y1 + b.y2) / 2];

/** Exact pixel-space `xyxy` intersection-over-union (`0..1`). */
export function boxIoU(a: Pick<Box, 'x1' | 'y1' | 'x2' | 'y2'>, b: Pick<Box, 'x1' | 'y1' | 'x2' | 'y2'>): number {
  const inter = Math.max(0, Math.min(a.x2, b.x2) - Math.max(a.x1, b.x1)) * Math.max(0, Math.min(a.y2, b.y2) - Math.max(a.y1, b.y1));
  if (inter <= 0) return 0;
  const union = Math.max(0, a.x2 - a.x1) * Math.max(0, a.y2 - a.y1) + Math.max(0, b.x2 - b.x1) * Math.max(0, b.y2 - b.y1) - inter;
  return union > 0 ? inter / union : 0;
}

/** Scores model uncertainty on a single frame from borderline-confidence detections and overlapping multi-class predictions. */
export function scoreUncertainty(boxes: readonly ScoredBox[], opts?: UncertaintyOptions): UncertaintySignal {
  const confThreshold = opts?.confThreshold ?? 0.25;
  const uncertainMaxConf = Math.max(confThreshold, opts?.uncertainMaxConf ?? 0.6);
  const duplicateIoU = opts?.duplicateIoU ?? 0.55;
  const active = boxes.filter((b) => b.score >= confThreshold);
  if (!active.length) return { score: 0, uncertainCount: 0, ambiguousPairs: 0, minScore: null, detail: null };

  let minScore = Infinity, uncertainCount = 0, maxBoxUncertainty = 0, ambiguousPairs = 0;
  const bandSpan = Math.max(1e-6, uncertainMaxConf - confThreshold);
  for (let i = 0; i < active.length; i++) {
    const a = active[i]!;
    if (a.score < minScore) minScore = a.score;
    if (a.score <= uncertainMaxConf) {
      uncertainCount++;
      maxBoxUncertainty = Math.max(maxBoxUncertainty, 1 - 0.65 * ((a.score - confThreshold) / bandSpan));
    }
    for (let j = i + 1; j < active.length; j++) {
      if (a.class !== active[j]!.class && boxIoU(a, active[j]!) >= duplicateIoU) ambiguousPairs++;
    }
  }

  const confScore = uncertainCount > 0 ? clamp01(maxBoxUncertainty * 0.72 + Math.min(1, uncertainCount / 4) * 0.28) : 0;
  const ambigScore = ambiguousPairs > 0 ? clamp01(0.65 + 0.35 * Math.min(1, ambiguousPairs / 3)) : 0;
  const score = clamp01(Math.max(confScore, ambigScore) + 0.15 * Math.min(confScore, ambigScore));
  const parts: string[] = [];
  if (uncertainCount > 0) parts.push(`${uncertainCount} borderline ${uncertainCount === 1 ? 'box' : 'boxes'} (min ${minScore.toFixed(2)})`);
  if (ambiguousPairs > 0) parts.push(`${ambiguousPairs} overlapping class ${ambiguousPairs === 1 ? 'conflict' : 'conflicts'}`);
  return { score, uncertainCount, ambiguousPairs, minScore: Number.isFinite(minScore) ? minScore : null, detail: parts.length ? parts.join(', ') : null };
}

interface TrackState {
  key: string; explicitId: number | null; classId: number; name: string;
  box: Box; vx: number; vy: number; hits: number; missedFrames: number; missingWasInterior: boolean;
}

function isNearBorder(lastBox: Box, predBox: Box, vx: number, vy: number, width: number, height: number, margin: number): boolean {
  if (width <= 0 || height <= 0 || margin <= 0) return false;
  const mx = width * margin, my = height * margin;
  return (
    predBox.x1 <= mx || predBox.y1 <= my || predBox.x2 >= width - mx || predBox.y2 >= height - my
    || (lastBox.x1 <= mx && vx <= 0) || (lastBox.x2 >= width - mx && vx >= 0)
    || (lastBox.y1 <= my && vy <= 0) || (lastBox.y2 >= height - my && vy >= 0)
  );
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
  reset(): void { this.#tracks.clear(); this.#nextFallbackId = 1; }

  /** Number of currently tracked (active or recently missed) objects. */
  get activeTrackCount(): number {
    let count = 0;
    for (const t of this.#tracks.values()) if (t.missedFrames === 0) count++;
    return count;
  }

  #isFlickerCandidate(t: TrackState): boolean {
    return t.missingWasInterior && t.hits >= this.#minHits && t.missedFrames >= 1 && t.missedFrames <= this.#flickerWindowFrames;
  }

  update(boxes: readonly TrackableBox[], width: number, height: number): DisappearanceSignal {
    const matchedKeys = new Set<string>(), matchedDetIndices = new Set<number>();
    let bridgedFlickerCount = 0;

    // 1. Direct association for detections carrying explicit track IDs.
    for (let i = 0; i < boxes.length; i++) {
      const b = boxes[i]!;
      if (typeof b.track_id !== 'number' || !Number.isFinite(b.track_id)) continue;
      const key = `id:${b.track_id}`;
      if (matchedKeys.has(key)) { matchedDetIndices.add(i); continue; }
      const existing = this.#tracks.get(key);
      if (existing) {
        matchedKeys.add(key); matchedDetIndices.add(i);
        if (this.#applyMatch(existing, b)) bridgedFlickerCount++;
      }
    }

    // 2. Greedy IoU fallback association for detections without explicit track IDs.
    const fallbackDets = boxes.flatMap((b, i) =>
      matchedDetIndices.has(i) || (typeof b.track_id === 'number' && Number.isFinite(b.track_id)) ? [] : [i],
    );
    if (fallbackDets.length > 0 && this.#tracks.size > 0) {
      const pairs: { key: string; detIdx: number; iou: number }[] = [];
      for (const track of this.#tracks.values()) {
        if (matchedKeys.has(track.key) || track.explicitId !== null) continue;
        const step = track.missedFrames + 1, pred = shiftBox(track.box, track.vx * step, track.vy * step);
        for (const detIdx of fallbackDets) {
          const det = boxes[detIdx]!;
          if (det.class !== track.classId) continue;
          const iou = Math.max(boxIoU(det, pred), boxIoU(det, track.box));
          if (iou >= this.#fallbackMatchIoU) pairs.push({ key: track.key, detIdx, iou });
        }
      }
      pairs.sort((a, b) => b.iou - a.iou || (a.key < b.key ? -1 : a.key > b.key ? 1 : 0) || a.detIdx - b.detIdx);
      for (const p of pairs) {
        if (matchedKeys.has(p.key) || matchedDetIndices.has(p.detIdx)) continue;
        matchedKeys.add(p.key); matchedDetIndices.add(p.detIdx);
        if (this.#applyMatch(this.#tracks.get(p.key)!, boxes[p.detIdx]!)) bridgedFlickerCount++;
      }
    }

    // 3. Check unmatched detections for spatial bridged-flicker recovery and create new tracks.
    const retiredMissingKeys = new Set<string>(), seenNewKeys = new Set<string>(), newTracks: TrackState[] = [];
    for (let i = 0; i < boxes.length; i++) {
      if (matchedDetIndices.has(i)) continue;
      const b = boxes[i]!;
      const explicitId = typeof b.track_id === 'number' && Number.isFinite(b.track_id) ? b.track_id : null;
      const candidateKey = explicitId !== null ? `id:${explicitId}` : null;
      if (candidateKey !== null && seenNewKeys.has(candidateKey)) continue;
      let bestMissing: TrackState | null = null, bestIoU = this.#flickerMatchIoU;
      for (const track of this.#tracks.values()) {
        if (matchedKeys.has(track.key) || retiredMissingKeys.has(track.key) || track.classId !== b.class || !this.#isFlickerCandidate(track)) continue;
        const pred = shiftBox(track.box, track.vx * (track.missedFrames + 1), track.vy * (track.missedFrames + 1));
        const iou = Math.max(boxIoU(b, pred), boxIoU(b, track.box));
        if (iou >= bestIoU) { bestIoU = iou; bestMissing = track; }
      }
      if (bestMissing) { bridgedFlickerCount++; retiredMissingKeys.add(bestMissing.key); }
      const key = candidateKey ?? `iou:${this.#nextFallbackId++}`;
      seenNewKeys.add(key);
      newTracks.push({
        key, explicitId, classId: b.class, name: b.name, box: plainBox(b),
        vx: bestMissing ? bestMissing.vx : 0, vy: bestMissing ? bestMissing.vy : 0,
        hits: bestMissing ? bestMissing.hits + 1 : 1, missedFrames: 0, missingWasInterior: false,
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
          disappearedCount++; track.missingWasInterior = true;
        }
      }
      if (track.missedFrames > this.#maxMissedFrames) toDelete.push(track.key);
    }
    for (const key of toDelete) this.#tracks.delete(key);
    for (const t of newTracks) this.#tracks.set(t.key, t);

    const emptyDrop = boxes.length === 0 && disappearedCount > 0;
    if (disappearedCount === 0 && bridgedFlickerCount === 0) {
      return { score: 0, disappearedCount: 0, bridgedFlickerCount: 0, emptyDrop: false, detail: null };
    }
    const disappearScore = disappearedCount > 0 ? Math.min(1, 0.55 + 0.15 * Math.min(3, disappearedCount)) : 0;
    const flickerScore = bridgedFlickerCount > 0 ? Math.min(1, 0.78 + 0.12 * Math.min(2, bridgedFlickerCount)) : 0;
    const score = clamp01(Math.max(disappearScore, flickerScore) + (emptyDrop ? 0.15 : 0) + (disappearedCount > 0 && bridgedFlickerCount > 0 ? 0.1 : 0));
    const parts: string[] = [];
    if (emptyDrop) parts.push(`sudden empty frame (${disappearedCount} interior ${disappearedCount === 1 ? 'track' : 'tracks'} vanished)`);
    else if (disappearedCount > 0) parts.push(`${disappearedCount} tracked ${disappearedCount === 1 ? 'object' : 'objects'} disappeared inside frame`);
    if (bridgedFlickerCount > 0) parts.push(`${bridgedFlickerCount} ${bridgedFlickerCount === 1 ? 'object' : 'objects'} flickered back after drop`);
    return { score, disappearedCount, bridgedFlickerCount, emptyDrop, detail: parts.join(', ') };
  }

  #applyMatch(track: TrackState, box: TrackableBox): boolean {
    const isFlicker = this.#isFlickerCandidate(track);
    const [oldCx, oldCy] = boxCenter(track.box), [newCx, newCy] = boxCenter(box), steps = track.missedFrames + 1;
    const instVx = (newCx - oldCx) / steps, instVy = (newCy - oldCy) / steps;
    track.vx = track.hits === 1 ? instVx : 0.5 * track.vx + 0.5 * instVx;
    track.vy = track.hits === 1 ? instVy : 0.5 * track.vy + 0.5 * instVy;
    track.box = plainBox(box); track.name = box.name; track.hits++; track.missedFrames = 0; track.missingWasInterior = false;
    return isFlicker;
  }
}

function greedyIoUMatch(
  primary: readonly ScoredBox[], compare: readonly ScoredBox[],
  usedP: Uint8Array, usedC: Uint8Array, minIoU: number, sameClassOnly: boolean,
  onMatch: (i: number, j: number, iou: number) => void,
): void {
  const pairs: { i: number; j: number; iou: number }[] = [];
  for (let i = 0; i < primary.length; i++) {
    if (usedP[i]) continue;
    for (let j = 0; j < compare.length; j++) {
      if (usedC[j] || (sameClassOnly && primary[i]!.class !== compare[j]!.class)) continue;
      const iou = boxIoU(primary[i]!, compare[j]!);
      if (iou >= minIoU) pairs.push({ i, j, iou });
    }
  }
  pairs.sort((a, b) => b.iou - a.iou || a.i - b.i || a.j - b.j);
  for (const p of pairs) {
    if (usedP[p.i] || usedC[p.j]) continue;
    usedP[p.i] = 1; usedC[p.j] = 1;
    onMatch(p.i, p.j, p.iou);
  }
}

/**
 * Scores disagreement between two models' detections on the same frame via greedy IoU matching
 * (unmatched primary/compare boxes, cross-class overlaps, localization drift, and confidence gaps).
 */
export function scoreModelDisagreement(primary: readonly ScoredBox[], compare: readonly ScoredBox[], opts?: DisagreementOptions): DisagreementSignal {
  const matchIoU = clamp01(opts?.matchIoU ?? 0.5), confGapThresh = clamp01(opts?.confGapThresh ?? 0.25);
  if (!primary.length && !compare.length) {
    return { score: 0, unmatchedPrimary: 0, unmatchedCompare: 0, classMismatches: 0, maxConfGap: 0, detail: null };
  }
  const usedPrimary = new Uint8Array(primary.length), usedCompare = new Uint8Array(compare.length);
  let sameClassMatches = 0, maxConfGap = 0, locDriftSum = 0, classMismatches = 0;

  greedyIoUMatch(primary, compare, usedPrimary, usedCompare, matchIoU, true, (i, j, iou) => {
    sameClassMatches++;
    maxConfGap = Math.max(maxConfGap, Math.abs(primary[i]!.score - compare[j]!.score));
    if (iou < 0.85) locDriftSum += (0.85 - iou) / Math.max(1e-6, 0.85 - matchIoU);
  });
  greedyIoUMatch(primary, compare, usedPrimary, usedCompare, matchIoU, false, () => { classMismatches++; });

  const unmatchedPrimary = usedPrimary.reduce((n, u) => n + (u ? 0 : 1), 0);
  const unmatchedCompare = usedCompare.reduce((n, u) => n + (u ? 0 : 1), 0);
  const denom = Math.max(1, sameClassMatches + classMismatches + unmatchedPrimary + unmatchedCompare);
  const presenceScore = unmatchedPrimary + unmatchedCompare > 0 ? clamp01(0.45 + 0.55 * ((unmatchedPrimary + 1.1 * unmatchedCompare) / denom)) : 0;
  const classScore = classMismatches > 0 ? clamp01(0.6 + 0.4 * (classMismatches / denom)) : 0;
  const confScore = maxConfGap >= confGapThresh ? clamp01(0.35 + 0.65 * ((maxConfGap - confGapThresh) / Math.max(1e-6, 1 - confGapThresh))) : 0;
  const locScore = sameClassMatches > 0 ? clamp01((locDriftSum / sameClassMatches) * 0.45) : 0;
  const activeSignals = (presenceScore > 0 ? 1 : 0) + (classScore > 0 ? 1 : 0) + (confScore > 0 ? 1 : 0);
  const score = clamp01(Math.max(presenceScore, classScore, confScore, locScore) + (activeSignals >= 2 ? 0.1 : 0));

  const parts: string[] = [];
  if (unmatchedCompare > 0) parts.push(`${unmatchedCompare} missed vs compare model`);
  if (unmatchedPrimary > 0) parts.push(`${unmatchedPrimary} primary-only ${unmatchedPrimary === 1 ? 'box' : 'boxes'}`);
  if (classMismatches > 0) parts.push(`${classMismatches} class ${classMismatches === 1 ? 'mismatch' : 'mismatches'}`);
  if (maxConfGap >= confGapThresh) parts.push(`conf gap ${maxConfGap.toFixed(2)}`);
  if (!parts.length && locScore > 0) parts.push('localization offset between models');
  return { score, unmatchedPrimary, unmatchedCompare, classMismatches, maxConfGap, detail: parts.length ? parts.join(', ') : null };
}
