import { describe, expect, it } from 'vitest';
import { DEFAULTS } from './predict';
import { makeBox, makeFileSource, makeModel, makePred } from './testHelpers';
import {
  areDefaultThresholds,
  classCounts,
  confidenceSummary,
  detectionIndex,
  deviceLabel,
  nextRowIndex,
  predictionJson,
  smallerModelOf,
  sourceDims,
  sourceFullName,
  sourceShortName,
  visibleClasses,
  visibleRows,
  whereLabel,
} from './viewState';

const samplePred = makePred([
  makeBox(1, 'square', 0.9, 0, 0, 10, 10),
  makeBox(0, 'circle', 0.8, 20, 20, 40, 40),
  makeBox(1, 'square', 0.7, 50, 50, 70, 70),
]);

describe('playground/viewState', () => {
  it('finds a smaller model with matching classes only', () => {
    const small = makeModel('m_n', 'folo-n', ['a', 'b']);
    const other = makeModel('m_n_other', 'folo-n', ['a', 'c']);
    const medium = makeModel('m_m', 'folo-m', ['a', 'b']);
    expect(smallerModelOf(medium, [other, small, medium])).toBe(small);
    expect(smallerModelOf(small, [small, medium])).toBeNull();
    expect(smallerModelOf(null, [small])).toBeNull();
  });

  it('formats where/device labels and derives source dimensions/names', () => {
    expect(whereLabel(null)).toBe('server');
    expect(whereLabel(samplePred)).toBe('server');
    expect(whereLabel({ ...samplePred, backend: 'webgpu' })).toBe('browser · WebGPU');
    expect(deviceLabel(samplePred, null)).toBe('gpu:0');
    expect(deviceLabel({ ...samplePred, backend: 'webgpu' }, 'RTX 4080')).toBe('WebGPU · RTX 4080');
    expect(deviceLabel({ ...samplePred, backend: 'cpu' }, 'ignored')).toBe('CPU');

    const src = makeFileSource('photo.jpg', { width: 320, height: 240 });
    expect(sourceDims(null, src)).toEqual({ width: 320, height: 240 });
    expect(sourceDims(samplePred, src)).toEqual({ width: 640, height: 480 });
    expect(sourceFullName(src)).toBe('photo.jpg');
    expect(sourceShortName(src)).toBe('photo.jpg');
  });

  it('computes visible classes, rows, counts, detection indices, and keyboard navigation', () => {
    const hidden = new Set([0]);
    expect(visibleClasses(['circle', 'square'], new Set())).toBeNull();
    expect([...(visibleClasses(['circle', 'square'], hidden) ?? [])]).toEqual([1]);
    expect(visibleRows(samplePred.boxes, hidden).map((r) => r.i)).toEqual([0, 2]);
    expect(classCounts(samplePred.boxes)).toEqual([[1, 2], [0, 1]]);
    expect(detectionIndex(samplePred.boxes[1]!, samplePred.boxes, hidden)).toBeNull();
    expect(detectionIndex(samplePred.boxes[2]!, samplePred.boxes, hidden)).toBe(2);

    const nav: [string, number, number, number | null][] = [
      ['ArrowDown', 0, 3, 1], ['ArrowDown', 2, 3, 2], ['ArrowUp', 0, 3, 0],
      ['Home', 2, 3, 0], ['End', 0, 3, 2], ['Enter', 1, 3, null], ['ArrowDown', 0, 0, null],
    ];
    for (const [k, i, len, out] of nav) expect(nextRowIndex(k, i, len)).toBe(out);
  });

  it('omits IoU for o2o models, serializes hidden_classes, and summarizes confidence distributions', () => {
    expect(areDefaultThresholds(DEFAULTS.conf, 0.3, DEFAULTS.maxDet, true)).toBe(true);
    expect(areDefaultThresholds(DEFAULTS.conf, 0.3, DEFAULTS.maxDet, false)).toBe(false);
    expect(areDefaultThresholds(0.5, DEFAULTS.iou, DEFAULTS.maxDet, true)).toBe(false);

    const o2oJson = predictionJson(samplePred, true, samplePred.boxes, { conf: 0.25, iou: 0.7, maxDet: 300, o2o: true });
    expect(o2oJson?.filter).toEqual({ conf: 0.25, max_det: 300 });
    expect('iou' in (o2oJson?.filter ?? {})).toBe(false);

    const o2mJson = predictionJson(samplePred, true, samplePred.boxes, { conf: 0.25, iou: 0.7, maxDet: 300, o2o: false });
    expect(o2mJson?.filter).toEqual({ conf: 0.25, iou: 0.7, max_det: 300 });

    const filtered = predictionJson(samplePred, true, samplePred.boxes.filter((b) => b.class !== 0), {
      conf: 0.25, iou: 0.7, maxDet: 300, o2o: false, hiddenClasses: ['circle'],
    });
    expect(filtered?.filter).toEqual({ conf: 0.25, iou: 0.7, max_det: 300, hidden_classes: ['circle'] });
    expect(filtered?.boxes.map((b) => b.name)).toEqual(['square', 'square']);

    const emptyHidden = predictionJson(samplePred, true, samplePred.boxes, { conf: 0.25, iou: 0.7, maxDet: 300, o2o: false, hiddenClasses: [] });
    expect('hidden_classes' in (emptyHidden?.filter ?? {})).toBe(false);

    expect(confidenceSummary([])).toBeNull();
    expect(confidenceSummary([{ b: { score: 0.92 } }, { b: { score: 0.61 } }, { b: { score: 0.33 } }])).toEqual({
      count: 3, min: 0.33, median: 0.61, max: 0.92, mean: (0.92 + 0.61 + 0.33) / 3, high: 1, mid: 1, low: 1,
    });
    const even = confidenceSummary([{ b: { score: 0.5 } }, { b: { score: 0.75 } }, { b: { score: 0.9 } }, { b: { score: 0.49 } }]);
    expect(even).toMatchObject({ count: 4, min: 0.49, max: 0.9, high: 2, mid: 1, low: 1 });
    expect(even?.median).toBeCloseTo(0.625);
  });
});
