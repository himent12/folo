// Keep the sample explorer in step with Desktop's screens/runs/samples.rs.
import type { Box, Sample } from '$lib/api/types';
import { matchImage } from '$lib/bench/match';

export type SampleFilter = 'all' | 'fp' | 'fn' | 'tp';
export type SampleSort = 'order' | 'worst' | 'fp' | 'fn';
export type ReviewedSample = Sample & { fp: number; fn: number; tp: number; meanIou: number | null };
export const sampleOrders: { value: SampleSort; label: string }[] = [
  { value: 'order', label: 'Original order' }, { value: 'worst', label: 'Worst errors' },
  { value: 'fp', label: 'Most false positives' }, { value: 'fn', label: 'Most misses' },
];

function validBox(b: Box) {
  return Number.isFinite(b.x1) && Number.isFinite(b.y1) && Number.isFinite(b.x2) && Number.isFinite(b.y2)
    && b.x2 > b.x1 && b.y2 > b.y1;
}

/** The confidence slider changes the detections being scored. Hiding a layer only changes the drawing. */
export function reviewSample(sample: Sample, confidence: number): ReviewedSample {
  const truth = sample.truth.filter(validBox);
  const kept = sample.pred.filter((p) => Number.isFinite(p.score) && p.score >= confidence);
  const pred = kept.filter(validBox);
  const { missed, detections } = matchImage(truth, pred);
  const tp = truth.length - missed;
  const meanIou = tp ? detections.reduce((sum, box) => sum + box.iou, 0) / tp : null;
  // A malformed prediction above the threshold still counts as a false positive.
  return { ...sample, truth, pred, tp, fp: kept.length - tp, fn: missed, meanIou };
}

/** Worst first, with misses then lower match IoU breaking ties. Preserve server order for equal samples. */
export function selectSamples(samples: ReviewedSample[], filter: SampleFilter, sort: SampleSort) {
  const selected = samples.filter((s) => filter === 'all' || s[filter] > 0);
  const errors = (s: ReviewedSample) => s.fp + s.fn;
  const iouKey = (s: ReviewedSample) => s.meanIou ?? (errors(s) ? 0 : 2);
  if (sort === 'worst') return selected.sort((a, b) => errors(b) - errors(a) || b.fn - a.fn || iouKey(a) - iouKey(b));
  if (sort === 'fp' || sort === 'fn') return selected.sort((a, b) => b[sort] - a[sort] || errors(b) - errors(a));
  return selected;
}
