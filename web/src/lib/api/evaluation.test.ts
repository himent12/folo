import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { fromModelEval, reduceConfusion } from './evaluation';
import { MockApi } from './mock';
import { teardownApi } from './testHelpers.testing';

describe('model evaluation (contract of GET /api/models/{id}/eval)', () => {
  beforeEach(() => { vi.useFakeTimers(); vi.setSystemTime(Date.parse('2026-11-08T14:30:00Z')); });
  afterEach(teardownApi);

  it('serves 101-point envelopes, a background-padded confusion and matching AP', async () => {
    const api = new MockApi('normal', 0);
    const e = await api.modelEval('m_fast_n');
    const n = (await api.model('m_fast_n')).classes.length;
    expect(e.pr).toHaveLength(n);
    for (const c of e.pr) {
      expect([c.recall.length, c.precision.length]).toEqual([101, 101]);
      for (let i = 1; i < 101; i++) expect(c.precision[i]!).toBeLessThanOrEqual(c.precision[i - 1]!);
      expect(c.ap50).toBeCloseTo(c.precision.reduce((a, b) => a + b, 0) / 101, 3);
      expect(e.per_class[c.class]!.map50).toBe(c.ap50);
    }
    expect([e.confusion.length, e.confusion[n]![n]]).toEqual([n + 1, 0]);
  });

  it('converts to view data with instances from confusion rows', async () => {
    const ev = fromModelEval(await new MockApi('normal', 0).modelEval('m_shapes_n'));
    expect([ev.curves.length, ev.mean.length, ev.perClass[0]!.instances]).toEqual([3, 101, ev.confusion[0]!.reduce((a, b) => a + b, 0)]);
  });

  it('keeps each curve at its class when a class has no ground truth (the server sends no curve for it)', async () => {
    const e = await new MockApi('normal', 0).modelEval('m_shapes_n');
    const ev = fromModelEval({ ...e, pr: [e.pr[0]!, e.pr[2]!], per_class: [e.per_class[0]!, e.per_class[2]!] });
    expect([ev.curves[0]!.map((p) => p.y), ev.curves[1], ev.curves[2]!.map((p) => p.y)]).toEqual([e.pr[0]!.precision, [], e.pr[2]!.precision]);
    expect(ev.mean[0]!.y).toBeCloseTo((e.pr[0]!.precision[0]! + e.pr[2]!.precision[0]!) / 2, 9);
  });
});

describe('reduceConfusion', () => {
  it('keeps row totals by folding omitted classes into "other"', () => {
    const r = reduceConfusion([[50, 30, 20, 5], [1, 40, 0, 2], [2, 0, 60, 3], [4, 6, 7, 0]], [0]);
    expect(r).toEqual([[50, 50, 5], [3, 100, 5], [4, 13, 0]]);
    expect(r[0]!.reduce((a, b) => a + b, 0)).toBe(105);
  });
});
