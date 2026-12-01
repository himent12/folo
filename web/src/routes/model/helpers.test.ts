// Unit tests for Model pure helpers: phone sections, confusion-matrix ranking, and PR curve utilities.
import { describe, expect, it } from 'vitest';
import { MODEL_SECTIONS, sectionShown } from '../Model';
import { cmIndex, rankConfusions } from './confusion';
import { matchesClass, precisionAt, prEnvelope, trimPrTail } from './pr';

describe('sectionShown', () => {
  it('shows every part on wider screens, and only the picked section on a phone', () => {
    for (const { value } of MODEL_SECTIONS) expect(sectionShown(false, 'curves', value)).toBe(true);
    expect(MODEL_SECTIONS.filter(({ value }) => sectionShown(true, 'confusion', value)).map((s) => s.value)).toEqual(['confusion']);
  });
});

describe('confusion helpers', () => {
  it('maps class ids in full and reduced matrices, returning null for classes folded into Other', () => {
    expect([cmIndex(0, undefined), cmIndex(7, undefined)]).toEqual([0, 7]);
    expect([cmIndex(5, [0, 2, 5, 9, -1]), cmIndex(9, [0, 2, 5, 9, -1])]).toEqual([2, 3]);
    expect([cmIndex(3, [0, 2, 5, -1]), cmIndex(-1, [0, 2, 5, -1])]).toEqual([null, null]);
  });

  it('ranks confusions and misses by true-class share while skipping rare classes and background', () => {
    const conf = [
      [90, 5, 0, 5],
      [0, 40, 0, 0],
      [0, 10, 60, 30],
      [4, 3, 2, 0],
    ];
    expect(rankConfusions(conf)).toEqual([
      { kind: 'missed', r: 2, c: 3, count: 30, total: 100, v: 0.3 },
      { kind: 'confused', r: 2, c: 1, count: 10, total: 100, v: 0.1 },
      { kind: 'confused', r: 0, c: 1, count: 5, total: 100, v: 0.05 },
      { kind: 'missed', r: 0, c: 3, count: 5, total: 100, v: 0.05 },
    ]);
    expect(rankConfusions(conf, 2).map((e) => [e.r, e.c])).toEqual([[2, 3], [2, 1]]);
    expect(rankConfusions(conf, 8, 101)).toEqual([]);
    expect(rankConfusions([[0]])).toEqual([]);
  });
});

describe('PR curve helpers', () => {
  const pts = (ys: number[]) => ys.map((y, i) => ({ x: i / Math.max(1, ys.length - 1), y }));
  const flat = (p: number, end: number) => [{ x: 0, y: p }, { x: end, y: p }];

  it('trims zero-precision tails while preserving interior zeros', () => {
    expect(trimPrTail(pts([1, 0.8, 0.4, 0, 0, 0])).map((p) => p.y)).toEqual([1, 0.8, 0.4]);
    expect(trimPrTail(pts([1, 0, 0.5])).length).toBe(3);
    expect(trimPrTail(pts([1, 0.9])).length).toBe(2);
    expect(trimPrTail(pts([0, 0]))).toEqual([]);
    expect(trimPrTail([])).toEqual([]);
  });

  it('matches class names case-insensitively and computes per-recall quantile envelopes', () => {
    expect([matchesClass('Traffic light', 'LIGHT'), matchesClass('person', ' '), matchesClass('person', 'car')]).toEqual([true, true, false]);
    expect([precisionAt(flat(0.8, 0.5), 0.6), precisionAt(flat(0.8, 0.5), 0.2)]).toEqual([0, 0.8]);
    const env = prEnvelope(Array.from({ length: 11 }, (_, i) => flat(i / 10, 1)), 0.1, 0.9, 3);
    expect(env.lower.map((p) => p.y)).toEqual([0.1, 0.1, 0.1]);
    expect(env.upper.map((p) => p.y)).toEqual([0.9, 0.9, 0.9]);
  });
});
