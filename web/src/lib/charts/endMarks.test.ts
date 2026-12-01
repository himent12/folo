import { describe, expect, it } from 'vitest';
import { BEST_R, endMarkInk, LIVE_INK, MERGE_PX, mergedEnds } from './endMarks';

describe('end marks', () => {
  it('merges a best ring around an end mark only when within MERGE_PX edge-to-edge', () => {
    const ends = [
      { id: 'a', end: 'live' as const, x: 100, y: 50, r: 4.25 },
      { id: 'b', end: undefined, x: 300, y: 50, r: 3.75 },
    ];
    const edge = BEST_R + 4.25 + MERGE_PX;
    expect(mergedEnds([{ x: 82, y: 50 }], ends)).toEqual([null]);
    expect(mergedEnds([{ x: 100, y: 50 }], ends)).toEqual(['a']);
    expect(mergedEnds([{ x: 97, y: 50 }], ends)).toEqual(['a']);
    expect(mergedEnds([{ x: 100 - edge + 0.1, y: 50 }], ends)).toEqual(['a']);
    expect(mergedEnds([{ x: 100 - edge, y: 50 }], ends)).toEqual([null]);
    expect(mergedEnds([{ x: 299, y: 50 }, { x: 10, y: 10 }], ends)).toEqual(['b', null]);
  });

  it('inks live ends lime, failed ink lines danger red, and series-hued failures in their own hue', () => {
    expect(endMarkInk('live', 'ink')).toBe(LIVE_INK);
    expect(endMarkInk(undefined, 'ink')).toBe('ink');
    expect(endMarkInk('failed', 'var(--text-primary)')).toBe('var(--danger-text)');
    expect(endMarkInk('stopped', 'var(--text-primary)')).toBe('var(--text-primary)');
    for (const hue of ['var(--chart-4)', 'var(--chart-text-4)', 'var(--chart-fill-2)', 'var(--chart-context)']) {
      expect(endMarkInk('failed', hue)).toBe(hue);
      expect(endMarkInk('stopped', hue)).toBe(hue);
    }
    expect(endMarkInk('live', 'var(--chart-4)')).toBe(LIVE_INK);
  });
});
