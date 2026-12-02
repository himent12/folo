// Greedy per-class detection-to-truth matching at IoU >= 0.5, matching crates/folo-bench/src/score.rs.
import type { Box } from '../api/types';

export const MATCH_IOU = 0.5;
export interface MatchedDetection<D> { det: D; index: number; truth: number | null; iou: number }
export interface ImageMatch<D> { detections: MatchedDetection<D>[]; found: (number | null)[]; missed: number; wrong: number }

export function iou(a: Pick<Box, 'x1' | 'y1' | 'x2' | 'y2'>, b: Pick<Box, 'x1' | 'y1' | 'x2' | 'y2'>): number {
  const inter = Math.max(0, Math.min(a.x2, b.x2) - Math.max(a.x1, b.x1)) * Math.max(0, Math.min(a.y2, b.y2) - Math.max(a.y1, b.y1));
  const union = (a.x2 - a.x1) * (a.y2 - a.y1) + (b.x2 - b.x1) * (b.y2 - b.y1) - inter;
  return union > 0 ? inter / union : 0;
}

/** Matches an image's detections to its truth (docs/BENCH.md, Matching; IoU ties go to the later true box). */
export function matchImage<D extends Box & { score?: number }>(truth: readonly Box[], detections: readonly D[]): ImageMatch<D> {
  const order = detections.map((_, i) => i).sort((a, b) => (detections[b]!.score ?? 1) - (detections[a]!.score ?? 1) || a - b);
  const found: (number | null)[] = truth.map(() => null);
  const out: MatchedDetection<D>[] = detections.map((det, index) => ({ det, index, truth: null, iou: 0 }));
  for (const i of order) {
    const d = detections[i]!;
    let best = -1, bestIou = MATCH_IOU;
    for (let k = 0; k < truth.length; k++) {
      if (truth[k]!.class !== d.class || found[k] !== null) continue;
      const v = iou(truth[k]!, d);
      if (v >= bestIou) ((best = k), (bestIou = v));
    }
    if (best >= 0) ((found[best] = i), (out[i] = { det: d, index: i, truth: best, iou: bestIou }));
  }
  return { detections: out, found, missed: found.filter((f) => f === null).length, wrong: out.filter((m) => m.truth === null).length };
}
