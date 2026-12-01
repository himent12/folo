import { describe, expect, it } from 'vitest';
import type { BenchEntry, BenchGeneration, BenchResult } from '$lib/api/types';
import { MockApi } from '$lib/api/mock/index';
import {
  assignSlots, byWorstKept, classRows, compareShown, conditionRows, dotDomain, generationDomain,
  generationPoints, labelCurves, labelTradeoff, reliabilityPoints, reliabilityStrip, severityDomain, severityPoints,
} from './charts';

describe('bench charts data helpers', () => {
  it('builds reliability points, strip counts, and hollow flags for thin bins', async () => {
    const cal = (await new MockApi('normal', 0).benchResult('bn_3c90', 'be_f101')).calibration!;
    const pts = reliabilityPoints(cal);
    const filled = cal.bins.filter((b) => b.count > 0);
    expect(pts.map((p) => [p.x, p.y])).toEqual(filled.map((b) => [b.confidence, b.precision]));
    expect(pts.every((p) => p.x >= 0.1)).toBe(true);
    const most = filled.reduce((a, b) => (b.count > a.count ? b : a));
    expect(Math.max(...pts.map((p) => p.r!))).toBe(pts[filled.indexOf(most)]!.r);
    expect(reliabilityStrip(cal).map((s) => s.v)).toEqual(cal.bins.slice(1).map((b) => b.count));

    expect(
      reliabilityPoints({
        bins: [
          { lo: 0.1, hi: 0.2, count: 3, confidence: 0.15, precision: 0.9 },
          { lo: 0.5, hi: 0.6, count: 600, confidence: 0.55, precision: 0.5 },
        ],
      }).map((p) => p.hollow),
    ).toEqual([true, false]);
  });

  it('builds label curves, tradeoff, robustness severity points/domain, and generation points/domain', () => {
    const curve = [
      { confidence: 0, precision: 0.6, recall: 0.8, labels: 100 },
      { confidence: 0.5, precision: 0.92, recall: 0.5, labels: 40 },
      { confidence: 1, precision: null, recall: 0, labels: 0 },
    ];
    const lc = labelCurves(curve);
    expect([lc.precision.map((p) => p.y), lc.recall.map((p) => p.y)]).toEqual([[0.6, 0.92, null], [0.8, 0.5, null]]);
    expect(labelTradeoff(curve)).toEqual([{ x: 0.5, y: 0.92 }, { x: 0.8, y: 0.6 }]);

    const c = { condition: 'haze', weight: 1, retention: 0.7, points: [{ severity: 1, map50_95: 0.6, map50: 0.8, retention: 0.94 }, { severity: 5, map50_95: 0.3, map50: 0.5, retention: 0.47 }] };
    expect(severityPoints(c, 0.64)).toEqual([{ x: 0, y: 0.64 }, { x: 1, y: 0.6 }, { x: 5, y: 0.3 }]);
    expect(severityDomain(0.64, [c], 200).domain[0]).toBe(0);
    expect(severityDomain(0.64, [c], 200).domain[1]).toBeGreaterThanOrEqual(0.64);
    expect(byWorstKept([{ condition: 'a', retention: 0.9 }, { condition: 'b', retention: 0.4 }]).map((x) => x.condition)).toEqual(['b', 'a']);

    const g = (generation: number, map50_95: number | null, ci95: [number, number] | null): BenchGeneration =>
      ({ generation, map50_95, ci95, labels: null, run_id: null, model_id: null, model_name: null, entry_id: null, score: null }) as BenchGeneration;
    const gens = [g(0, 0.794, [0.752, 0.831]), g(1, 0.816, [0.776, 0.854]), g(2, null, null)];
    expect(generationPoints(gens)).toEqual([{ x: 0, y: 0.794, lo: 0.752, hi: 0.831 }, { x: 1, y: 0.816, lo: 0.776, hi: 0.854 }, { x: 2, y: null }]);
    const fit = generationDomain(gens, 200);
    expect(fit.domain[0]).toBeLessThanOrEqual(0.752);
    expect(fit.domain[1]).toBeGreaterThanOrEqual(0.854);
    expect(fit.domain[0]).toBeGreaterThan(0);
  });

  it('assigns compare slots, aligns condition/class rows, fits dotDomain, and splits compareShown', () => {
    const a = assignSlots(['x', 'y', 'z'], {});
    expect(a).toEqual({ x: 0, y: 1, z: 2 });
    expect(assignSlots(['x', 'z'], a)).toEqual({ x: 0, z: 2 });
    expect(assignSlots(['x', 'z', 'w'], { x: 0, z: 2 })).toEqual({ x: 0, z: 2, w: 1 });

    const condRes = (conds: [string, number][]) =>
      ({ robustness: { retention: 0, conditions: conds.map(([condition, retention]) => ({ condition, retention, weight: 1, points: [] })) } }) as unknown as BenchResult;
    expect(conditionRows(['low_light', 'haze', 'jpeg'], [condRes([['low_light', 0.8], ['haze', 0.7]]), condRes([['haze', 0.6]]), undefined])).toEqual([
      { key: 'low_light', values: [0.8, null, null] },
      { key: 'haze', values: [0.7, 0.6, null] },
    ]);

    const clsRes = (aps: number[]) => ({ accuracy: { per_class: aps.map((map50_95, c) => ({ class: c, truths: 10 + c, map50: 0, map50_95 })) } }) as unknown as BenchResult;
    const rows = classRows(['bolt', 'nut', 'pin'], [605, 410, 77], [clsRes([0.8, 0.3, 0.6]), clsRes([0.7, 0.1, 0.65])]);
    expect(rows.map((r) => r.name)).toEqual(['nut', 'pin', 'bolt']);
    expect(rows[0]).toMatchObject({ truths: 410, graded: [11, 11], values: [0.3, 0.1] });

    expect([dotDomain([0.62, 0.95, 0.88]), dotDomain([0.1, 0.9]), dotDomain([0.9, 0.91]), dotDomain([null])]).toEqual([
      [0.6, 1], [0, 0.95], [0.75, 0.95], [0, 1],
    ]);

    const e = (id: string, status: BenchEntry['status']) => ({ id, status, score: status === 'done' ? { total: 1, partial: false, axes: [] } : null }) as BenchEntry;
    const shown = compareShown(['a', 'b', 'nope'], [e('a', 'done'), e('b', 'running')]);
    expect(shown.shown.map((x) => x.id)).toEqual(['a']);
    expect(shown.missing).toEqual(['b', 'nope']);
  });
});
