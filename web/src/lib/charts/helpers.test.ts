// Unit tests for pure chart helpers: downsample, horizon, runAxis, layers, pin, hint, bestPulse, cmOverview, ink, legendColumns.
import { describe, expect, it } from 'vitest';
import { BestPulse, CompleteFocus } from './bestPulse';
import { legendColumns } from './ChartLegend';
import { overviewGeometry, overviewHit, overviewWindow, pageFit, pageRange } from './ConfusionMatrix';
import { downsample, nearest, smooth, ticks } from './downsample';
import { chartHint, claimOnce, KEY_HINT, TAP_HINT } from './hint';
import { runHorizon } from './horizon';
import { seriesText } from './ink';
import { paintOrder } from './layers';
import { SCRUB_SLOP, TAP_HIT, TouchGesture } from './pin';
import { axisReason, defaultAxis, lengthRatio, runEnd, runLength, runX } from './runAxis';

describe('downsample, smooth, nearest, ticks', () => {
  const pts = (ys: number[]) => ys.map((y, x) => ({ x, y }));

  it('keeps small inputs unchanged, preserves spikes/last point, smooths with bias correction, finds nearest x, and builds nice ticks', () => {
    const small = pts([1, 2, 3]);
    expect(downsample(small, 10)).toBe(small);

    const ys = Array.from({ length: 1000 }, (_, i) => (i === 517 ? 50 : Math.sin(i / 20)));
    const out = downsample(pts(ys), 50);
    expect(out.length).toBeLessThanOrEqual(101);
    expect(out.some((p) => p.y === 50)).toBe(true);
    expect(out.at(-1)!.x).toBe(999);
    expect(out.map((p) => p.x)).toEqual([...out.map((p) => p.x)].sort((a, b) => a - b));

    const sm = smooth(pts([10, 0, 0, 0]), 0.6);
    expect(sm[0]!.y).toBeCloseTo(10);
    expect(sm[3]!.y).toBeLessThan(sm[1]!.y);

    const p5 = pts([0, 0, 0, 0, 0]);
    expect([2.4, 2.6, -5, 99].map((x) => nearest(p5, x))).toEqual([2, 3, 0, 4]);
    expect(nearest([], 1)).toBe(-1);

    expect(ticks(0, 1, 4)).toEqual([0, 0.2, 0.4, 0.6, 0.8, 1]);
    expect(ticks(0, 100, 5)).toEqual([0, 20, 40, 60, 80, 100]);
  });
});

describe('runHorizon and runAxis', () => {
  it('computes observed and full x horizons', () => {
    expect(runHorizon(23.4, 100, 'observed')).toEqual([0, 24]);
    expect(runHorizon(150, 150, 'observed')).toEqual([0, 150]);
    expect(runHorizon(37.6, 100, 'observed')).toEqual([0, 38]);
    expect(runHorizon(38, 100, 'observed')).toEqual([0, 38]);
    expect(runHorizon(99.5, 100, 'observed')).toEqual([0, 100]);
    expect(runHorizon(100.2, 100, 'observed')).toEqual([0, 100]);
    expect(runHorizon(0.5, 100, 'observed')).toEqual([0, 1]);
    expect(runHorizon(38, 100, 'full')).toEqual([0, 100]);
    expect(runHorizon(0, 100, 'observed')).toEqual([0, 100]);
    expect(runHorizon(23, 0, 'observed')).toEqual([0, 23]);
    expect(runHorizon(22.4, 0, 'full')).toEqual([0, 23]);
    expect(runHorizon(0, 0, 'observed')).toEqual([0, 1]);
  });

  it('computes comparison axis lengths, default mode, positions, and end marks', () => {
    const live = { status: 'running', epoch: 38, epochs: 100 };
    const done = { status: 'completed', epoch: 150, epochs: 150 };
    const stopped = { status: 'stopped', epoch: 61, epochs: 100 };
    const failed = { status: 'failed', epoch: 23.4, epochs: 100 };
    expect([live, done, stopped, failed, { status: 'failed', epoch: 0, epochs: 50 }, { status: 'completed', epoch: 12, epochs: 0 }].map(runLength)).toEqual([100, 150, 100, 100, 50, 12]);
    expect(lengthRatio([live, done, stopped, failed])).toBeCloseTo(1.5);
    expect(axisReason([live, done, stopped, failed])).toBe('span');
    expect(defaultAxis([live, done, stopped, failed])).toBe('progress');
    expect(defaultAxis([live, stopped, failed])).toBe('epoch');
    expect(axisReason([done, { status: 'completed', epoch: 49, epochs: 49 }])).toBe('plans');
    expect(defaultAxis([done, { status: 'completed', epoch: 80, epochs: 80 }])).toBe('epoch');
    expect(defaultAxis([done, { status: 'completed', epoch: 70, epochs: 70 }])).toBe('progress');
    expect(defaultAxis([done, { status: 'failed', epoch: 3, epochs: 150 }])).toBe('epoch');
    expect(defaultAxis([failed])).toBe('epoch');
    expect([runX(23, failed, 'progress'), runX(61, stopped, 'progress'), runX(38, live, 'progress'), runX(150, done, 'progress'), runX(23, failed, 'epoch')]).toEqual([23, 61, 38, 100, 23]);
    expect(['running', 'stopping', 'stopped', 'failed', 'completed', 'queued'].map(runEnd)).toEqual(['live', 'live', 'stopped', 'failed', null, null]);
  });
});

describe('paintOrder', () => {
  const s = (id: string, end: number, extra: object = {}) => ({ id, points: [{ x: 0 }, { x: end }], ...extra });
  const ids = (xs: ReturnType<typeof s>[]) => paintOrder(xs, (t) => t).map((t) => t.id);

  it('orders context, solid, patterned, ended, front, and emphasised series with shorter series on top', () => {
    expect(ids([s('a', 38), s('b', 150), s('c', 61), s('d', 23)])).toEqual(['b', 'c', 'a', 'd']);
    expect(ids([s('sky', 38), s('amber', 150), s('magenta', 61, { pattern: 'dash' }), s('teal', 23, { pattern: 'dot' }), s('short', 10)])).toEqual(['amber', 'sky', 'short', 'magenta', 'teal']);
    expect(ids([s('mean', 1, { emphasis: true }), s('c0', 1, { context: true }), s('lit', 0.5, { emphasis: true }), s('c1', 0.2, { context: true })])).toEqual(['c0', 'c1', 'mean', 'lit']);
    expect(ids([s('total', 10), s('box', 10), s('cls', 10)])).toEqual(['total', 'box', 'cls']);
    expect(ids([s('total', 10, { emphasis: true }), s('box', 10, { front: true }), s('cls', 10, { pattern: 'dash' }), s('dfl', 10, { pattern: 'dot' })])).toEqual(['cls', 'dfl', 'box', 'total']);
    expect(ids([s('done', 150), s('live', 38, { end: 'live' }), s('stopped', 61, { pattern: 'dash', end: 'stopped' }), s('failed', 23, { end: 'failed' }), s('dotted', 100, { pattern: 'dot' })])).toEqual([
      'done', 'live', 'dotted', 'failed', 'stopped',
    ]);
  });
});

describe('TouchGesture, hint, BestPulse, CompleteFocus', () => {
  it('handles tap pin/toggle, sideways scrub, and vertical scroll cancellation', () => {
    expect(new TouchGesture(100, 50, null).up(100)).toEqual({ kind: 'set', px: 100 });
    expect(new TouchGesture(120, 50, 110).up(120)).toEqual({ kind: 'clear' });
    expect(new TouchGesture(110 + TAP_HIT + 1, 50, 110).up(110 + TAP_HIT + 1)).toEqual({ kind: 'set', px: 110 + TAP_HIT + 1 });
    const g = new TouchGesture(100, 50, null);
    expect(g.move(100 + SCRUB_SLOP - 1, 50)).toEqual({ kind: 'none' });
    expect(g.move(100 + SCRUB_SLOP, 51)).toEqual({ kind: 'set', px: 100 + SCRUB_SLOP });
    expect(g.move(140, 80)).toEqual({ kind: 'set', px: 140 });
    expect(g.up(140)).toEqual({ kind: 'none' });
    const v = new TouchGesture(100, 50, 60);
    expect(v.move(108, 70)).toEqual({ kind: 'none' });
    expect(v.cancel()).toEqual({ kind: 'none' });
  });

  it('claims session hints once and selects keyboard/touch hint priority', () => {
    const m = new Map<string, string>();
    const s: Storage = { get length() { return m.size; }, clear: () => m.clear(), getItem: (k) => m.get(k) ?? null, key: (i) => [...m.keys()][i] ?? null, removeItem: (k) => void m.delete(k), setItem: (k, v) => void m.set(k, v) };
    expect([claimOnce('k', () => s), claimOnce('k', () => s), claimOnce('other', () => s)]).toEqual([true, false, true]);
    expect(claimOnce('k', () => { throw new Error('blocked'); })).toBe(false);
    expect(claimOnce('k', () => ({ ...s, setItem: () => { throw new Error('quota'); } }) as Storage)).toBe(false);
    expect(chartHint({ reading: false, keyFocus: true, tap: false })).toBe(KEY_HINT);
    expect(chartHint({ reading: false, keyFocus: false, tap: true })).toBe(TAP_HINT);
    expect(chartHint({ reading: false, keyFocus: true, tap: true })).toBe(KEY_HINT);
    expect(chartHint({ reading: true, keyFocus: true, tap: true })).toBeNull();
    expect(chartHint({ reading: false, keyFocus: false, tap: false })).toBeNull();
  });

  it('tracks live best pulses and running-to-completed focus transitions', () => {
    const p1 = new BestPulse();
    expect([p1.see(12, true), p1.see(12, true), p1.see(13, true), p1.see(13, true), p1.see(15, true)]).toEqual([0, 0, 1, 1, 2]);
    const p2 = new BestPulse();
    expect([p2.see(null, true), p2.see(1, true), p2.see(2, false)]).toEqual([0, 1, 1]);

    const f1 = new CompleteFocus();
    expect([f1.see('completed'), f1.see('completed')]).toEqual([0, 0]);
    const f2 = new CompleteFocus();
    expect([f2.see('running'), f2.see('running'), f2.see('completed'), f2.see('completed')]).toEqual([0, 0, 1, 1]);
    const f3 = new CompleteFocus();
    f3.see('running');
    expect(f3.see('failed')).toBe(0);
  });
});

describe('cmOverview, seriesText, legendColumns', () => {
  it('computes overview geometry, hit testing, window bands, and whole-column paging', () => {
    const g14 = overviewGeometry(14, 168);
    expect(g14).toEqual({ cell: 11, gap: 1, size: 167 });
    expect(overviewGeometry(3).cell).toBe(20);
    expect(overviewGeometry(81).cell).toBe(6);

    const g9 = overviewGeometry(9, 168);
    expect(g9.cell).toBe(17);
    expect(overviewHit(0, 0, g9, 9)).toEqual({ r: 0, c: 0 });
    expect(overviewHit(17.5, 40, g9, 9)).toEqual({ r: 2, c: 0 });
    expect(overviewHit(18, 40, g9, 9)).toEqual({ r: 2, c: 1 });
    expect(overviewHit(g9.size - 1, g9.size - 1, g9, 9)).toEqual({ r: 8, c: 8 });
    expect(overviewHit(g9.size, 4, g9, 9)).toBeNull();
    expect(overviewHit(-1, 4, g9, 9)).toBeNull();

    expect(overviewWindow(1, 6, g14)).toEqual({ x: 0, w: 71 });
    expect(overviewWindow(9, 14, g14)).toEqual({ x: 96, w: 71 });

    const fit = pageFit(324, 98, 32, 2, 9)!;
    expect(fit.cols).toBe(6);
    expect(98 + fit.cols * (fit.cell + 2)).toBeLessThanOrEqual(324);
    expect(98 + fit.cols * (fit.cell + 2)).toBeGreaterThan(324 - 0.1 * fit.cols);
    expect(fit.cell).toBeGreaterThanOrEqual(32);
    expect(pageFit(324, 98, 44, 2, 9)!.cols).toBe(4);
    expect(pageFit(1200, 98, 32, 2, 9)).toBeNull();

    expect(pageRange(0, 36, 6, 9)).toEqual({ first: 1, last: 6 });
    expect(pageRange(108, 36, 6, 9)).toEqual({ first: 4, last: 9 });
    expect(pageRange(1.4 * 36, 36, 6, 9)).toEqual({ first: 2, last: 7 });
    expect(pageRange(99 * 36, 36, 6, 9)).toEqual({ first: 4, last: 9 });
  });

  it('maps series hues to text ink and wraps legend columns evenly', () => {
    expect(seriesText('var(--chart-1)')).toBe('var(--chart-text-1)');
    expect(seriesText('var(--chart-fill-4)')).toBe('var(--chart-text-4)');
    expect(seriesText('var(--text-primary)')).toBe('var(--text-primary)');
    expect(seriesText('var(--chart-context)')).toBe('var(--chart-context)');
    expect([[4, 3], [3, 2], [5, 4], [6, 4], [4, 4], [3, 0]].map(([n, f]) => legendColumns(n!, f!))).toEqual([2, 2, 3, 3, 4, 1]);
  });
});
