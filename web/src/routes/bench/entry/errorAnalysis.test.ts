import { describe, expect, it } from 'vitest';
import { makeBox as b, makeEntryImage } from '../testHelpers';
import { diagnoseImage, filterAndSortImages, summarizeGalleryErrors } from './errorAnalysis';

const CLASSES = ['bolt', 'nut', 'washer'];

describe('Per-image error-analysis diagnostics', () => {
  it('classifies TP, duplicate FP, localization FP, class-mismatch FP/FN, background FP, and pure missed FN', () => {
    const im = makeEntryImage(
      'img_diag',
      [b(0, 0, 0, 20, 20), b(1, 50, 50, 70, 70), b(2, 100, 100, 120, 120), b(0, 160, 160, 180, 180)],
      [b(0, 0, 0, 20, 20, 0.95), b(0, 1, 0, 21, 20, 0.72), b(0, 50, 50, 70, 70, 0.81), b(2, 100, 100, 110, 110, 0.64), b(1, 0, 160, 10, 170, 0.52)],
      3,
      4,
    );
    const d = diagnoseImage(im, CLASSES);
    expect([d.tp, d.fp, d.fn, d.errors]).toEqual([1, 4, 3, 7]);
    expect(d.meanIou).toBeCloseTo(1, 5);
    expect(d.minIou).toBeCloseTo(1, 5);
    expect(d.minScore).toBeCloseTo(0.52, 5);

    const byKey = new Map(d.boxes.map((x) => [x.key, x]));
    expect(['d0', 'd1', 'd2', 'd3', 'd4', 't1', 't2', 't3'].map((k) => byKey.get(k)?.cause)).toEqual([
      'tp',
      'duplicate',
      'class-mismatch',
      'localization',
      'background',
      'class-mismatch',
      'localization',
      'missed',
    ]);
    expect(byKey.get('d2')?.detail).toContain('GT: nut');
    expect(byKey.get('t1')?.detail).toContain('pred bolt');
  });

  it('filters by error focus and sorts deterministically by worst, FN, FP, lowest IoU, lowest score, and order', () => {
    const list = [
      makeEntryImage('clean', [b(0, 0, 0, 20, 20)], [b(0, 0, 0, 20, 20, 0.92)], 0, 0),
      makeEntryImage('low_iou_fp', [b(0, 0, 0, 20, 20)], [b(0, 0, 0, 20, 12, 0.85), b(1, 80, 80, 90, 90, 0.31), b(1, 120, 120, 130, 130, 0.45)], 0, 2),
      makeEntryImage('heavy_fn', [b(0, 0, 0, 20, 20), b(0, 40, 40, 60, 60), b(0, 80, 80, 100, 100)], [b(0, 0, 0, 20, 18, 0.78)], 2, 0),
      makeEntryImage(
        'mixed',
        [b(0, 0, 0, 20, 20), b(1, 50, 50, 70, 70)],
        [b(0, 0, 0, 20, 16, 0.65), b(2, 100, 100, 120, 120, 0.55), b(2, 130, 130, 150, 150, 0.5), b(2, 160, 160, 180, 180, 0.48)],
        1,
        3,
      ),
    ];
    expect(summarizeGalleryErrors(list)).toEqual({ total: 4, withFn: 2, withFp: 2, withErrors: 3, tp: 4, fp: 5, fn: 3 });

    const cases: Array<[Parameters<typeof filterAndSortImages>[1], Parameters<typeof filterAndSortImages>[2], string[]]> = [
      ['all', 'order', ['clean', 'low_iou_fp', 'heavy_fn', 'mixed']],
      ['all', 'worst', ['mixed', 'low_iou_fp', 'heavy_fn', 'clean']],
      ['fn', 'fn', ['heavy_fn', 'mixed']],
      ['fp', 'fp', ['mixed', 'low_iou_fp']],
      ['errors', 'order', ['low_iou_fp', 'heavy_fn', 'mixed']],
      ['all', 'lowest-iou', ['low_iou_fp', 'mixed', 'heavy_fn', 'clean']],
      ['all', 'lowest-score', ['low_iou_fp', 'mixed', 'heavy_fn', 'clean']],
    ];
    for (const [filter, sort, expected] of cases) {
      expect(filterAndSortImages(list, filter, sort, CLASSES).map((x) => x.item.image.id)).toEqual(expected);
    }
  });

  it('prefers higher-IoU class mismatch over weak same-class overlap and excludes unscored detections from meanScore', () => {
    const im = makeEntryImage(
      'precedence',
      [b(0, 0, 0, 40, 40), b(1, 30, 0, 70, 40)],
      [b(0, 30, 0, 70, 40, 0.8), b(2, 120, 120, 140, 140, Number.NaN)],
      2,
      2,
    );
    const d = diagnoseImage(im, CLASSES);
    const det0 = d.boxes.find((x) => x.key === 'd0')!;
    expect(det0.cause).toBe('class-mismatch');
    expect(det0.detail).toContain('GT: nut');
    expect(d.meanScore).toBeCloseTo(0.8, 5);
  });
});
