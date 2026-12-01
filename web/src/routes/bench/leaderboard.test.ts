import { describe, expect, it } from 'vitest';
import type { BenchEntry } from '$lib/api/types';
import {
  along, bandEntry, boardOrder, compareIds, comparePath, compareReason, intervalDomain,
  intervalScale, keepSelection, overlaps, ranks, scaleTicks, stale, TICK_GAP, toggleSelection,
} from './leaderboard';

const e = (id: string, total: number | null, status: BenchEntry['status'] = total === null ? 'running' : 'done', partial = false, created = '2026-11-01T00:00:00Z') =>
  ({ id, status, created, score: total === null ? null : { total, partial, axes: [] } }) as unknown as BenchEntry;

describe('ranks, stale ordering, and Compare selection', () => {
  it('ranks finished entries with ties, complete before partial, and stale below current', () => {
    expect([...ranks([e('a', 70), e('b', 60), e('c', 60), e('d', 50), e('x', null), e('f', null, 'failed')]).entries()]).toEqual([
      ['a', 1], ['b', 2], ['c', 2], ['d', 4],
    ]);

    const board = [e('agent', 80, 'done', true, '2026-11-02T00:00:00Z'), e('m1', 60, 'done', false, '2026-11-03T00:00:00Z'), e('m2', 60.02, 'done', false, '2026-11-01T00:00:00Z'), e('ext', 60, 'done', true), e('run', null)];
    expect([...ranks(board).entries()]).toEqual([['m2', 1], ['m1', 1], ['agent', 3], ['ext', 4]]);
    expect(bandEntry(board)?.id).toBe('m2');
    expect(bandEntry([e('agent', 80, 'done', true), e('ext', 60, 'done', true)])?.id).toBe('agent');
    expect(bandEntry([e('run', null)])).toBeUndefined();

    const fp = (x: BenchEntry, f: string) => ({ ...x, fingerprint: f }) as BenchEntry;
    const versioned = [fp(e('old-hi', 90, 'done', false, '2026-10-01T00:00:00Z'), 'old'), fp(e('m1', 70), 'now'), fp(e('agent', 80, 'done', true), 'now'), fp(e('old-lo', 40), 'old'), fp(e('run', null), 'now')];
    expect(boardOrder(versioned, 'now').map((x) => x.id)).toEqual(['m1', 'agent', 'old-hi', 'old-lo', 'run']);
    const current = versioned.filter((x) => !stale(x, 'now'));
    expect(bandEntry(current)?.id).toBe('m1');
    expect([...ranks(current).keys()]).toEqual(['m1', 'agent']);
    expect([stale(versioned[0]!, 'now'), stale(versioned[1]!, 'now')]).toEqual([true, false]);
  });

  it('tracks Compare selection (max 4 finished), board order, URL parsing, and enable reason', () => {
    const board = [e('a', 70), e('b', 60), e('c', 55), e('d', 50), e('g', 40), e('x', null)];
    let s: string[] = [];
    for (const id of ['a', 'x', 'b', 'c', 'd', 'g']) s = toggleSelection(s, id, board);
    expect(s).toEqual(['a', 'b', 'c', 'd']);
    expect(toggleSelection(s, 'b', board)).toEqual(['a', 'c', 'd']);
    expect(keepSelection(['a', 'gone', 'x'], board)).toEqual(['a']);
    expect(comparePath('bn_1', ['c', 'a'], board)).toBe('/benchmarks/bn_1/compare?entries=a,c');
    expect(compareIds(new URLSearchParams('entries=a,%20c,,d'))).toEqual(['a', 'c', 'd']);
    expect([Boolean(compareReason(0)), Boolean(compareReason(1)), compareReason(2), compareReason(4)]).toEqual([true, true, null, null]);
  });
});

describe('interval scale and ticks', () => {
  it('computes domains, clamping, overlap, focused outlier exclusion, and readable ticks', () => {
    expect(intervalDomain([])).toBeNull();
    expect(intervalDomain([[0.56, 0.62], [0.6, 0.67]])).toEqual([0.55, 0.7]);
    expect(intervalDomain([[0.601, 0.62]])).toEqual([0.55, 0.65]);
    expect(intervalDomain([[0.0, 0.03]])).toEqual([0, 0.1]);
    expect(intervalDomain([[0.97, 0.995]])).toEqual([0.9, 1]);

    expect(along([0.5, 0.7], 0.6)).toBeCloseTo(0.5, 9);
    expect([along([0.5, 0.7], 0.9), along([0.5, 0.7], 0.1)]).toEqual([1, 0]);
    expect([overlaps([0.56, 0.62], [0.6, 0.67]), overlaps([0.3, 0.48], [0.6, 0.67])]).toEqual([true, false]);

    const rows = [
      { id: 'a', ci: [0.62, 0.66] as [number, number] },
      { id: 'b', ci: [0.58, 0.63] as [number, number] },
      { id: 'c', ci: [0.53, 0.57] as [number, number] },
      { id: 'd', ci: [0.14, 0.17] as [number, number] },
      { id: 'e', ci: null },
    ];
    const s = intervalScale(rows)!;
    expect([...s.below]).toEqual(['d']);
    expect(s.domain).toEqual([0.5, 0.7]);
    expect(intervalScale(rows.slice(0, 2))!.domain).toEqual([0.55, 0.7]);
    expect(intervalScale([{ id: 'x', ci: null }])).toBeNull();

    expect(scaleTicks([0.55, 0.7])).toEqual([0.55, 0.6, 0.65, 0.7]);
    expect(scaleTicks([0.35, 0.7])).toEqual([0.4, 0.5, 0.6, 0.7]);
    expect(scaleTicks([0, 0.1])).toEqual([0, 0.05, 0.1]);
    expect(scaleTicks([0.9, 1])).toEqual([0.9, 0.95, 1]);

    const { domain, below } = intervalScale([
      { id: 'long', ci: [0.337, 0.402] },
      { id: 'coco', ci: [0.341, 0.404] },
      { id: 'agent', ci: [0.264, 0.445] },
    ])!;
    expect(below.size).toBe(0);
    expect(domain).toEqual([0.25, 0.5]);
    expect(scaleTicks(domain, 148)).toEqual([0.3, 0.4, 0.5]);
    expect(scaleTicks(domain, 108)).toEqual([0.3, 0.4, 0.5]);
    for (let w = 40; w <= 600; w += 4) {
      const t = scaleTicks(domain, w);
      expect(t.length, `${w} px`).toBeGreaterThanOrEqual(1);
      if (t.length > 1) {
        const minGap = Math.min(...t.slice(1).map((x, i) => ((x - t[i]!) / (domain[1] - domain[0])) * w));
        expect(minGap, `${w} px`).toBeGreaterThanOrEqual(TICK_GAP - 1e-9);
      }
      expect(new Set(t.slice(1).map((x, i) => (x - t[i]!).toFixed(2))).size, `${w} px`).toBeLessThanOrEqual(1);
      for (const x of t) expect(x >= domain[0] && x <= domain[1]).toBe(true);
    }
    expect(scaleTicks(domain, 400)).toEqual([0.25, 0.3, 0.35, 0.4, 0.45, 0.5]);
    expect(scaleTicks(domain, 30)).toEqual([0.25]);
  });
});
