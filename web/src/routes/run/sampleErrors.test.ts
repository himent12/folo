import { describe, expect, it } from 'vitest';
import type { Box, Sample } from '$lib/api/types';
import { reviewSample, selectSamples } from './sampleErrors';

const box = { x1: 0, y1: 0, x2: 8, y2: 8, class: 0 };
const detect = (score: number, b: Box = box) => ({ ...b, score, name: 'shape' });
const sample = (image_id: string, truth: Box[], pred: Sample['pred']): Sample =>
  ({ image_id, width: 32, height: 32, dataset_id: 'sample', truth, pred });

describe('Sample error explorer', () => {
  it('matches one box per truth by confidence, includes the IoU boundary and skips malformed truth', () => {
    const half = { ...box, x2: 4 }, bad = { ...box, x2: 0 };
    const s = sample('a', [box, bad], [detect(0.25), detect(0.9, half), detect(1, bad), detect(NaN)]);
    expect(reviewSample(s, 0.25)).toMatchObject({ tp: 1, fp: 2, fn: 0, meanIou: 0.5 });
    expect(reviewSample(s, 0.95)).toMatchObject({ tp: 0, fp: 1, fn: 1, meanIou: null });
    expect(reviewSample(sample('b', [box], [detect(1, { ...box, class: 1 })]), 0.25))
      .toMatchObject({ tp: 0, fp: 1, fn: 1 });
    expect(s.pred).toHaveLength(4);
  });

  it('keeps overlapping matches, resolves severity ties like Desktop and never changes server order', () => {
    const rows = [
      sample('empty', [], []), sample('matched', [box], [detect(1)]), sample('low-iou', [box], [detect(1, { ...box, x2: 5 })]),
      sample('extra', [], [detect(1), detect(0.8)]), sample('miss', [box, box], []),
      sample('both', [box], [detect(0.75), detect(0.8)]), sample('also-both', [box], [detect(0.75), detect(0.8)]),
    ].map((s) => reviewSample(s, 0.25));
    const ids = (list: typeof rows) => list.map((s) => s.image_id);
    expect(ids(selectSamples(rows, 'all', 'worst')))
      .toEqual(['miss', 'extra', 'both', 'also-both', 'low-iou', 'matched', 'empty']);
    expect(ids(selectSamples(rows, 'tp', 'fp'))).toEqual(['both', 'also-both', 'matched', 'low-iou']);
    expect(ids(selectSamples(rows, 'fn', 'fn'))).toEqual(['miss']);
    expect(ids(selectSamples(rows, 'fp', 'order'))).toEqual(['extra', 'both', 'also-both']);
    expect(rows[0]!.image_id).toBe('empty');
  });
});
