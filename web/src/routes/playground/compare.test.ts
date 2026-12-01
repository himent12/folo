import { describe, expect, it } from 'vitest';
import {
  comparePredictionJson,
  formatCompareTimingMeta,
  formatLatencyComparison,
  formatSignedDelta,
  pickDefaultModelB,
  summarizeComparison,
} from './compare';
import { makeBox, makeModel, makePred } from './testHelpers';
import { fittedImageRect, panToPx, pxToNormPan, viewportSplitToImagePct } from './zoomState';

const predA = makePred([makeBox(0, 'circle', 0.9), makeBox(1, 'square', 0.8, 60, 60, 120, 120)], {
  model_id: 'm_a',
  timing: { preprocess_ms: 2, inference_ms: 18, postprocess_ms: 1, total_ms: 21 },
});
const predB = makePred(
  [makeBox(0, 'circle', 0.95, 12, 12, 52, 52), makeBox(0, 'circle', 0.72, 200, 200, 240, 240), makeBox(2, 'triangle', 0.85, 300, 100, 360, 160)],
  { model_id: 'm_b', timing: { preprocess_ms: 2, inference_ms: 7.5, postprocess_ms: 0.5, total_ms: 10 } },
);

describe('playground/compare', () => {
  it('picks a distinct Model B with matching classes first, then any distinct model, then Model A', () => {
    const a = makeModel('m_a', 'folo-n', ['circle', 'square'], { name: 'shapes-s' });
    const other = makeModel('m_other', 'folo-n', ['person', 'car'], { name: 'coco-n' });
    const same = makeModel('m_b', 'folo-n', ['circle', 'square'], { name: 'shapes-n' });

    expect(pickDefaultModelB(a, [a, other, same])).toBe(same);
    expect(pickDefaultModelB(a, [a, other])).toBe(other);
    expect(pickDefaultModelB(a, [a])).toBe(a);
    expect(pickDefaultModelB(a, [])).toBeNull();
  });

  it('summarizes detection count deltas, per-class counts, latency speedup, and Compare A/B JSON', () => {
    const sum = summarizeComparison({ boxesA: predA.boxes, boxesB: predB.boxes, predA, predB });
    expect(sum).toMatchObject({
      countA: 2, countB: 3, countDelta: 1, latencyA: 21, latencyB: 10, latencyDeltaMs: -11,
      classDiff: { both: ['circle'], onlyA: ['square'], onlyB: ['triangle'] },
    });
    expect(sum.speedupRatio).toBeCloseTo(2.1);
    expect(sum.classes).toEqual([
      { name: 'circle', colorClass: 0, countA: 1, countB: 2, delta: 1, presence: 'both' },
      { name: 'square', colorClass: 1, countA: 1, countB: 0, delta: -1, presence: 'only-a' },
      { name: 'triangle', colorClass: 2, countA: 0, countB: 1, delta: 1, presence: 'only-b' },
    ]);

    const payload = comparePredictionJson({
      view: 'split', predA, predB, hasResultA: true, hasResultB: true, boxesA: predA.boxes, boxesB: predB.boxes,
      modelAName: 'shapes-s', modelBName: 'shapes-n', runOnA: 'server', runOnB: 'cpu', o2oA: true, o2oB: false,
      filter: { conf: 0.3, iou: 0.65, maxDet: 100 }, summary: sum,
    });
    expect(payload).toMatchObject({
      mode: 'compare', view: 'split', filter: { conf: 0.3, iou: 0.65, max_det: 100 },
      comparison: { count_delta: 1, class_diff: { both: ['circle'], only_a: ['square'], only_b: ['triangle'] } },
      a: { model_name: 'shapes-s', run_on: 'server' },
      b: { model_name: 'shapes-n', run_on: 'cpu', filter: { conf: 0.3, iou: 0.65, max_det: 100 } },
    });
    expect('iou' in (payload?.a?.filter ?? {})).toBe(false);
  });

  it('formats signed deltas, latency comparisons, and mobile timing headers', () => {
    expect([3, -2, 0, null].map(formatSignedDelta)).toEqual(['+3', '-2', '0', '—']);
    expect(formatLatencyComparison({ latencyA: 20, latencyB: 10, latencyDeltaMs: -10, speedupRatio: 2 })).toContain('B 2.0× faster');
    expect(formatLatencyComparison({ latencyA: 10, latencyB: 25, latencyDeltaMs: 15, speedupRatio: 0.4 })).toContain('A 2.5× faster');
    expect(formatLatencyComparison({ latencyA: 10, latencyB: 10.01, latencyDeltaMs: 0.01, speedupRatio: 0.999 })).toBe('Same latency');
    expect(formatLatencyComparison({ latencyA: null, latencyB: 10, latencyDeltaMs: null, speedupRatio: null })).toBe('—');

    expect(formatCompareTimingMeta(null, null)).toBeNull();
    expect(formatCompareTimingMeta(predA, null)).toBe('A 21.0 ms');
    expect(formatCompareTimingMeta(null, predB)).toBe('B 10.0 ms');
    expect(formatCompareTimingMeta(predA, predB)).toBe('A 21.0 ms · B 10.0 ms');
  });

  it('tracks unavailable model results as null without fabricating zero counts or misleading deltas', () => {
    const sum = summarizeComparison({ boxesA: predA.boxes, boxesB: [], predA, predB: null });
    expect(sum).toMatchObject({ countA: 2, countB: null, countDelta: null, classDiff: null });
    expect(sum.classes).toEqual([
      { name: 'circle', colorClass: 0, countA: 1, countB: null, delta: null, presence: null },
      { name: 'square', colorClass: 1, countA: 1, countB: null, delta: null, presence: null },
    ]);

    const payload = comparePredictionJson({
      view: 'side-by-side', predA, predB: null, hasResultA: true, hasResultB: false, boxesA: predA.boxes, boxesB: [],
      modelAName: 'shapes-s', modelBName: 'shapes-n', runOnA: 'server', runOnB: 'server', o2oA: false, o2oB: false,
      filter: { conf: 0.25, iou: 0.7, maxDet: 300 }, summary: sum,
    });
    expect(payload?.a).not.toBeNull();
    expect(payload?.b).toBeNull();
    expect(payload?.comparison).toMatchObject({ count_a: 2, count_b: null, count_delta: null, class_diff: null });
  });

  it('maps split-overlay divider and off-center zoom landmarks accurately across viewports', () => {
    for (const [splitPct, expected] of [[40, 0], [50, 50], [60, 100]] as const) {
      expect(viewportSplitToImagePct({ splitPct, viewportW: 1000, viewportH: 400, imgW: 200, imgH: 400, z: 1, nx: 0 })).toBeCloseTo(expected);
    }

    const sideRect = fittedImageRect(400, 400, 1200, 400);
    const splitRect = fittedImageRect(800, 400, 1200, 400);
    const z = 2;
    const nx = pxToNormPan(-0.15 * sideRect.rw * z, sideRect.rw, 400, z);
    const ny = pxToNormPan(0.2 * sideRect.rh * z, sideRect.rh, 400, z);
    expect(panToPx(nx, splitRect.rw, 800, z) / (splitRect.rw * z)).toBeCloseTo(-0.15);
    expect(panToPx(ny, splitRect.rh, 400, z) / (splitRect.rh * z)).toBeCloseTo(0.2);
  });
});
