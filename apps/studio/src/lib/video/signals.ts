// Active-learning frame signal extraction: uncertainty, disappearing tracks, and two-model disagreement.
import type { Box, ScoredBox } from '$lib/api/types';

export type SelectionReason = 'uncertain' | 'disappeared' | 'disagreement' | 'empty_frame' | 'representative_holdout';
export type TrackableBox = ScoredBox & { track_id?: number };
export interface UncertaintyOptions { confThreshold?: number; uncertainMaxConf?: number; duplicateIoU?: number; }
export interface UncertaintySignal { score: number; uncertainCount: number; ambiguousPairs: number; minScore: number | null; detail: string | null; }
export interface DisappearanceOptions { minHits?: number; maxMissedFrames?: number; borderMarginFrac?: number; fallbackMatchIoU?: number; flickerWindowFrames?: number; flickerMatchIoU?: number; }
export interface DisappearanceSignal { score: number; disappearedCount: number; bridgedFlickerCount: number; emptyDrop: boolean; detail: string | null; }
export interface DisagreementOptions { matchIoU?: number; confGapThresh?: number; }
export interface DisagreementSignal { score: number; unmatchedPrimary: number; unmatchedCompare: number; classMismatches: number; maxConfGap: number; detail: string | null; }
interface TrackState { key: string; explicitId: number | null; classId: number; name: string; box: Box; vx: number; vy: number; hits: number; missedFrames: number; missingWasInterior: boolean; }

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
  const confThresh = opts?.confThreshold ?? 0.25, maxConf = Math.max(confThresh, opts?.uncertainMaxConf ?? 0.6), dupIoU = opts?.duplicateIoU ?? 0.55;
  const active = boxes.filter((b) => b.score >= confThresh);
  if (!active.length) return { score: 0, uncertainCount: 0, ambiguousPairs: 0, minScore: null, detail: null };
  let minScore = Infinity, uncertainCount = 0, maxBoxU = 0, ambiguousPairs = 0;
  const span = Math.max(1e-6, maxConf - confThresh);
  for (let i = 0; i < active.length; i++) {
    const a = active[i]!;
    if (a.score < minScore) minScore = a.score;
    if (a.score <= maxConf) (uncertainCount++, (maxBoxU = Math.max(maxBoxU, 1 - 0.65 * ((a.score - confThresh) / span))));
    for (let j = i + 1; j < active.length; j++) if (a.class !== active[j]!.class && boxIoU(a, active[j]!) >= dupIoU) ambiguousPairs++;
  }
  const confScore = uncertainCount > 0 ? clamp01(maxBoxU * 0.72 + Math.min(1, uncertainCount / 4) * 0.28) : 0;
  const ambigScore = ambiguousPairs > 0 ? clamp01(0.65 + 0.35 * Math.min(1, ambiguousPairs / 3)) : 0;
  const parts = [
    uncertainCount > 0 ? `${uncertainCount} borderline ${uncertainCount === 1 ? 'box' : 'boxes'} (min ${minScore.toFixed(2)})` : '',
    ambiguousPairs > 0 ? `${ambiguousPairs} overlapping class ${ambiguousPairs === 1 ? 'conflict' : 'conflicts'}` : '',
  ].filter(Boolean);
  return { score: clamp01(Math.max(confScore, ambigScore) + 0.15 * Math.min(confScore, ambigScore)), uncertainCount, ambiguousPairs, minScore: Number.isFinite(minScore) ? minScore : null, detail: parts.length ? parts.join(', ') : null };
}

function isNearBorder(lastBox: Box, predBox: Box, vx: number, vy: number, width: number, height: number, margin: number): boolean {
  if (width <= 0 || height <= 0 || margin <= 0) return false;
  const mx = width * margin, my = height * margin;
  return predBox.x1 <= mx || predBox.y1 <= my || predBox.x2 >= width - mx || predBox.y2 >= height - my
    || (lastBox.x1 <= mx && vx <= 0) || (lastBox.x2 >= width - mx && vx >= 0) || (lastBox.y1 <= my && vy <= 0) || (lastBox.y2 >= width - mx && vy >= 0);
}

/** Stateful temporal detector for interior object disappearances, bridged flicker drops, and sudden empty frames. */
export class DisappearanceDetector {
  readonly #minHits: number; readonly #maxMissed: number; readonly #borderMargin: number;
  readonly #fallbackIoU: number; readonly #flickerWindow: number; readonly #flickerIoU: number;
  #tracks = new Map<string, TrackState>(); #nextFallbackId = 1;

  constructor(opts?: DisappearanceOptions) {
    this.#minHits = Math.max(1, Math.floor(opts?.minHits ?? 2)); this.#maxMissed = Math.max(1, Math.floor(opts?.maxMissedFrames ?? 3));
    this.#borderMargin = clamp01(opts?.borderMarginFrac ?? 0.06); this.#fallbackIoU = clamp01(opts?.fallbackMatchIoU ?? 0.3);
    this.#flickerWindow = Math.max(1, Math.floor(opts?.flickerWindowFrames ?? 2)); this.#flickerIoU = clamp01(opts?.flickerMatchIoU ?? 0.25);
  }
  reset(): void { this.#tracks.clear(); this.#nextFallbackId = 1; }
  get activeTrackCount(): number { let c = 0; for (const t of this.#tracks.values()) if (t.missedFrames === 0) c++; return c; }
  #isFlicker = (t: TrackState) => t.missingWasInterior && t.hits >= this.#minHits && t.missedFrames >= 1 && t.missedFrames <= this.#flickerWindow;

  update(boxes: readonly TrackableBox[], width: number, height: number): DisappearanceSignal {
    const matchedKeys = new Set<string>(), matchedDet = new Set<number>();
    let bridged = 0;
    for (let i = 0; i < boxes.length; i++) {
      const b = boxes[i]!;
      if (typeof b.track_id !== 'number' || !Number.isFinite(b.track_id)) continue;
      const key = `id:${b.track_id}`;
      if (matchedKeys.has(key)) { matchedDet.add(i); continue; }
      const existing = this.#tracks.get(key);
      if (existing) { matchedKeys.add(key); matchedDet.add(i); if (this.#applyMatch(existing, b)) bridged++; }
    }
    const fallbackDets = boxes.flatMap((b, i) => (matchedDet.has(i) || (typeof b.track_id === 'number' && Number.isFinite(b.track_id)) ? [] : [i]));
    if (fallbackDets.length > 0 && this.#tracks.size > 0) {
      const pairs: { key: string; detIdx: number; iou: number }[] = [];
      for (const track of this.#tracks.values()) {
        if (matchedKeys.has(track.key) || track.explicitId !== null) continue;
        const step = track.missedFrames + 1, pred = shiftBox(track.box, track.vx * step, track.vy * step);
        for (const detIdx of fallbackDets) {
          const det = boxes[detIdx]!;
          if (det.class !== track.classId) continue;
          const iou = Math.max(boxIoU(det, pred), boxIoU(det, track.box));
          if (iou >= this.#fallbackIoU) pairs.push({ key: track.key, detIdx, iou });
        }
      }
      pairs.sort((a, b) => b.iou - a.iou || (a.key < b.key ? -1 : a.key > b.key ? 1 : 0) || a.detIdx - b.detIdx);
      for (const p of pairs) if (!matchedKeys.has(p.key) && !matchedDet.has(p.detIdx)) { matchedKeys.add(p.key); matchedDet.add(p.detIdx); if (this.#applyMatch(this.#tracks.get(p.key)!, boxes[p.detIdx]!)) bridged++; }
    }
    const retired = new Set<string>(), seenNew = new Set<string>(), newTracks: TrackState[] = [];
    for (let i = 0; i < boxes.length; i++) {
      if (matchedDet.has(i)) continue;
      const b = boxes[i]!, explicitId = typeof b.track_id === 'number' && Number.isFinite(b.track_id) ? b.track_id : null, cKey = explicitId !== null ? `id:${explicitId}` : null;
      if (cKey !== null && seenNew.has(cKey)) continue;
      let bestMissing: TrackState | null = null, bestIoU = this.#flickerIoU;
      for (const track of this.#tracks.values()) {
        if (matchedKeys.has(track.key) || retired.has(track.key) || track.classId !== b.class || !this.#isFlicker(track)) continue;
        const pred = shiftBox(track.box, track.vx * (track.missedFrames + 1), track.vy * (track.missedFrames + 1));
        const iou = Math.max(boxIoU(b, pred), boxIoU(b, track.box));
        if (iou >= bestIoU) (bestIoU = iou, bestMissing = track);
      }
      if (bestMissing) (bridged++, retired.add(bestMissing.key));
      const key = cKey ?? `iou:${this.#nextFallbackId++}`;
      seenNew.add(key);
      newTracks.push({ key, explicitId, classId: b.class, name: b.name, box: plainBox(b), vx: bestMissing ? bestMissing.vx : 0, vy: bestMissing ? bestMissing.vy : 0, hits: bestMissing ? bestMissing.hits + 1 : 1, missedFrames: 0, missingWasInterior: false });
    }
    let disappearedCount = 0;
    const toDelete: string[] = [...retired];
    for (const track of this.#tracks.values()) {
      if (matchedKeys.has(track.key) || retired.has(track.key)) continue;
      track.missedFrames++;
      if (track.missedFrames === 1 && track.hits >= this.#minHits && !isNearBorder(track.box, shiftBox(track.box, track.vx, track.vy), track.vx, track.vy, width, height, this.#borderMargin)) (disappearedCount++, (track.missingWasInterior = true));
      if (track.missedFrames > this.#maxMissed) toDelete.push(track.key);
    }
    for (const k of toDelete) this.#tracks.delete(k);
    for (const t of newTracks) this.#tracks.set(t.key, t);
    const emptyDrop = boxes.length === 0 && disappearedCount > 0;
    if (disappearedCount === 0 && bridged === 0) return { score: 0, disappearedCount: 0, bridgedFlickerCount: 0, emptyDrop: false, detail: null };
    const disScore = disappearedCount > 0 ? Math.min(1, 0.55 + 0.15 * Math.min(3, disappearedCount)) : 0, flkScore = bridged > 0 ? Math.min(1, 0.78 + 0.12 * Math.min(2, bridged)) : 0;
    const parts = [
      emptyDrop ? `sudden empty frame (${disappearedCount} interior ${disappearedCount === 1 ? 'track' : 'tracks'} vanished)` : disappearedCount > 0 ? `${disappearedCount} tracked ${disappearedCount === 1 ? 'object' : 'objects'} disappeared inside frame` : '',
      bridged > 0 ? `${bridged} ${bridged === 1 ? 'object' : 'objects'} flickered back after drop` : '',
    ].filter(Boolean);
    return { score: clamp01(Math.max(disScore, flkScore) + (emptyDrop ? 0.15 : 0) + (disappearedCount > 0 && bridged > 0 ? 0.1 : 0)), disappearedCount, bridgedFlickerCount: bridged, emptyDrop, detail: parts.join(', ') };
  }

  #applyMatch(track: TrackState, box: TrackableBox): boolean {
    const isFlicker = this.#isFlicker(track), [ox, oy] = boxCenter(track.box), [nx, ny] = boxCenter(box), steps = track.missedFrames + 1, ivx = (nx - ox) / steps, ivy = (ny - oy) / steps;
    track.vx = track.hits === 1 ? ivx : 0.5 * track.vx + 0.5 * ivx; track.vy = track.hits === 1 ? ivy : 0.5 * track.vy + 0.5 * ivy;
    track.box = plainBox(box); track.name = box.name; track.hits++; track.missedFrames = 0; track.missingWasInterior = false;
    return isFlicker;
  }
}

function greedyIoUMatch(primary: readonly ScoredBox[], compare: readonly ScoredBox[], usedP: Uint8Array, usedC: Uint8Array, minIoU: number, sameClassOnly: boolean, onMatch: (i: number, j: number, iou: number) => void): void {
  const pairs: { i: number; j: number; iou: number }[] = [];
  for (let i = 0; i < primary.length; i++) if (!usedP[i]) for (let j = 0; j < compare.length; j++) if (!usedC[j] && (!sameClassOnly || primary[i]!.class === compare[j]!.class)) { const iou = boxIoU(primary[i]!, compare[j]!); if (iou >= minIoU) pairs.push({ i, j, iou }); }
  pairs.sort((a, b) => b.iou - a.iou || a.i - b.i || a.j - b.j);
  for (const p of pairs) if (!usedP[p.i] && !usedC[p.j]) (usedP[p.i] = 1, usedC[p.j] = 1, onMatch(p.i, p.j, p.iou));
}

/** Scores disagreement between two models' detections on the same frame via greedy IoU matching. */
export function scoreModelDisagreement(primary: readonly ScoredBox[], compare: readonly ScoredBox[], opts?: DisagreementOptions): DisagreementSignal {
  const matchIoU = clamp01(opts?.matchIoU ?? 0.5), confGapThresh = clamp01(opts?.confGapThresh ?? 0.25);
  if (!primary.length && !compare.length) return { score: 0, unmatchedPrimary: 0, unmatchedCompare: 0, classMismatches: 0, maxConfGap: 0, detail: null };
  const usedP = new Uint8Array(primary.length), usedC = new Uint8Array(compare.length);
  let sameClass = 0, maxConfGap = 0, locDrift = 0, classMismatches = 0;
  greedyIoUMatch(primary, compare, usedP, usedC, matchIoU, true, (i, j, iou) => { sameClass++; maxConfGap = Math.max(maxConfGap, Math.abs(primary[i]!.score - compare[j]!.score)); if (iou < 0.85) locDrift += (0.85 - iou) / Math.max(1e-6, 0.85 - matchIoU); });
  greedyIoUMatch(primary, compare, usedP, usedC, matchIoU, false, () => { classMismatches++; });
  const uP = usedP.reduce((n, u) => n + (u ? 0 : 1), 0), uC = usedC.reduce((n, u) => n + (u ? 0 : 1), 0), denom = Math.max(1, sameClass + classMismatches + uP + uC);
  const presS = uP + uC > 0 ? clamp01(0.45 + 0.55 * ((uP + 1.1 * uC) / denom)) : 0, clsS = classMismatches > 0 ? clamp01(0.6 + 0.4 * (classMismatches / denom)) : 0;
  const confS = maxConfGap >= confGapThresh ? clamp01(0.35 + 0.65 * ((maxConfGap - confGapThresh) / Math.max(1e-6, 1 - confGapThresh))) : 0, locS = sameClass > 0 ? clamp01((locDrift / sameClass) * 0.45) : 0;
  const active = (presS > 0 ? 1 : 0) + (clsS > 0 ? 1 : 0) + (confS > 0 ? 1 : 0);
  const parts = [uC > 0 ? `${uC} missed vs compare model` : '', uP > 0 ? `${uP} primary-only ${uP === 1 ? 'box' : 'boxes'}` : '', classMismatches > 0 ? `${classMismatches} class ${classMismatches === 1 ? 'mismatch' : 'mismatches'}` : '', maxConfGap >= confGapThresh ? `conf gap ${maxConfGap.toFixed(2)}` : ''].filter(Boolean);
  if (!parts.length && locS > 0) parts.push('localization offset between models');
  return { score: clamp01(Math.max(presS, clsS, confS, locS) + (active >= 2 ? 0.1 : 0)), unmatchedPrimary: uP, unmatchedCompare: uC, classMismatches, maxConfGap, detail: parts.length ? parts.join(', ') : null };
}
