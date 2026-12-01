// @vitest-environment happy-dom
// Consolidated pure-unit tests for charts: domain, endLabels/textWidth, lineAxes/endMarks/layers/ink, confusionInk, areaOpacity, downsample, runAxis, pin/hint, bestPulse, cmOverview, legendColumns.
import { readFileSync } from 'node:fs';
import { afterEach, describe, expect, it, vi } from 'vitest';
import rawTokens from '../../../../design/tokens.json?raw';
import { customTheme } from '../design/themes';
import { themeIds, themes } from '../design/tokens';
import { BestPulse, CompleteFocus } from './bestPulse';
import { labelHigh, rampShare, sharePct } from './confusionInk';
import { overviewGeometry, overviewHit, overviewWindow, pageFit, pageRange } from './ConfusionMatrix';
import { capTicks, FIT_BELOW, fitFloorNote, holdDomain, logDomain, logMinors, logTicks, MAX_TICKS, niceDomain, prDomain, PR_ZOOM, stepDecimals, unitDomain, unitFitDomain, unitTop, unitZoomed, withLabelRow } from './domain';
import { downsample, nearest, smooth, ticks } from './downsample';
import { CLEAR, columnCapacity, GUTTER_SLOT, KEY_W, LABEL_GAP, LABEL_H, labelWidth, leaderOf, MAX_REACH, memoPlaceEndLabels, MORE_ID, needsLeader, placeEndLabels, resetTextMeasurerCache, textMeasurer, type EndPoint, type Placed, type PlaceOptions } from './endLabels';
import { runHorizon } from './horizon';
import { BEST_R, endMarkInk, LIVE_INK, MERGE_PX, mergedEnds, paintOrder, seriesText } from './lineAxes';
import { legendColumns } from './LineChart';
import { chartHint, claimOnce, KEY_HINT, SCRUB_SLOP, TAP_HINT, TAP_HIT, TouchGesture } from './pin';
import { axisReason, defaultAxis, lengthRatio, runEnd, runLength, runX } from './runAxis';
import { createChartEnv } from './testHelpers.testing';

const env = createChartEnv();
afterEach(() => {
  env.teardown();
  resetTextMeasurerCache();
  delete document.documentElement.dataset.theme;
  delete document.documentElement.dataset.themeId;
  document.documentElement.style.cssText = '';
});

describe('domain', () => {
  it('fits unitDomain with headroom, 3–5 nice gridlines, height-independent steps, zoom reporting, and monotonic caps', () => {
    expect(unitDomain(0.494, 290).domain).toEqual([0, 0.52]);
    expect(unitDomain(0.606, 360).domain).toEqual([0, 0.64]);
    expect(unitDomain(0.803, 122)).toEqual({ domain: [0, 0.86], ticks: [0, 0.4, 0.8], decimals: 1 });
    expect(unitDomain(0.803, 290)).toEqual({ domain: [0, 0.86], ticks: [0, 0.2, 0.4, 0.6, 0.8], decimals: 1 });
    expect(unitDomain(0.081, 170)).toMatchObject({ domain: [0, 0.086], ticks: [0, 0.02, 0.04, 0.06, 0.08] });
    expect(unitDomain(0.494, 290).ticks).toEqual([0, 0.25, 0.5]);
    expect(unitDomain(0.606, 360).ticks).toEqual([0, 0.2, 0.4, 0.6]);
    expect(unitTop(0.99)).toBe(1);
    for (const max of [0.004, 0.0099, 0.01, 0.037, 0.081, 0.1, 0.12, 0.27, 0.45, 0.5, 0.63, 0.71, 0.803, 0.88, 0.97, 1]) {
      const wide = unitDomain(max, 360), step = wide.ticks[1]!;
      if (max < 1) expect(max / wide.domain[1], `${max}`).toBeGreaterThan(0.8);
      expect(wide.ticks.length, `${max}`).toBeGreaterThanOrEqual(3);
      expect(wide.ticks.length, `${max}`).toBeLessThanOrEqual(MAX_TICKS);
      expect(wide.ticks.at(-1)! / wide.domain[1], `${max}`).toBeGreaterThanOrEqual(0.7);
      expect(wide.ticks.at(-1)!, `${max}`).toBeLessThanOrEqual(wide.domain[1] + 1e-9);
      for (const px of [60, 96, 110, 122, 138, 170, 210, 290]) {
        const f = unitDomain(max, px), at = `${max} @ ${px}px`, gap = f.ticks[1]! - f.ticks[0]!;
        expect(f.domain, at).toEqual(wide.domain);
        expect(f.decimals, at).toBe(wide.decimals);
        for (const t of f.ticks) expect(wide.ticks, at).toContain(t);
        expect(Math.round(gap / step) * step, at).toBeCloseTo(gap, 9);
        if ((px * 2 * step) / wide.domain[1] >= 32) expect((px * gap) / wide.domain[1], `${at} gap`).toBeGreaterThanOrEqual(32);
        expect(f.ticks.length, at).toBeGreaterThanOrEqual(2);
      }
    }
    expect([0.081, 0.2, 0.3].map((v) => unitZoomed(unitDomain(v, 170)))).toEqual([true, true, false]);
    expect(unitZoomed(null)).toBe(false);
    expect(unitDomain(1, 290)).toEqual({ domain: [0, 1], ticks: [0, 0.25, 0.5, 0.75, 1], decimals: 2 });
    expect([unitDomain(NaN, 290).domain, unitDomain(0, 290).domain]).toEqual([[0, 1], [0, 1]]);
    expect([0.31, 0.42, 0.48, 0.47, 0.5, 0.55, 0.57].map((_v, i, a) => unitDomain(Math.max(...a.slice(0, i + 1)), 290).domain[1])).toEqual([0.34, 0.46, 0.52, 0.52, 0.54, 0.58, 0.6]);
  });

  it('computes niceDomain, capTicks, stepDecimals, logTicks/Minors/Domain, holdDomain, withLabelRow, and prDomain', () => {
    expect(niceDomain(0.42, 3.1)).toEqual({ domain: [0, 4], ticks: [0, 1, 2, 3, 4], decimals: 0 });
    expect(niceDomain(0, 318 * 1.08)).toEqual({ domain: [0, 400], ticks: [0, 100, 200, 300, 400], decimals: 0 });
    expect(niceDomain(1.9, 2.6).ticks).toEqual([1.8, 2, 2.2, 2.4, 2.6]);
    expect(niceDomain(0, 0.0098)).toEqual({ domain: [0, 0.01], ticks: [0, 0.0025, 0.005, 0.0075, 0.01], decimals: 4 });
    expect(niceDomain(2, 2).domain[0]).toBeLessThanOrEqual(2);
    expect(niceDomain(2, 2).domain[1]).toBeGreaterThan(2);
    expect(niceDomain(Infinity, -Infinity).domain).toEqual([0, 1]);
    expect([capTicks(0, 1), capTicks(0, 0.7), capTicks(0, 150), capTicks(3, 3), capTicks(0, Infinity), capTicks(NaN, 1)]).toEqual([
      [0, 0.25, 0.5, 0.75, 1], [0, 0.2, 0.4, 0.6], [0, 50, 100, 150], [3], [], [],
    ]);
    const tiny = niceDomain(0, 9e-7), tinyCap = capTicks(0, 9e-7);
    expect(tiny.domain[1]).toBeGreaterThan(tiny.domain[0]);
    expect(new Set(tiny.ticks).size).toBe(tiny.ticks.length);
    expect(tiny.ticks.length).toBeGreaterThanOrEqual(3);
    expect(tiny.ticks.at(-1)).toBeGreaterThanOrEqual(9e-7);
    expect(new Set(tinyCap).size).toBe(tinyCap.length);
    expect([5, 0.5, 0.2, 0.25, 0.05, 0.0025, 2e-7].map(stepDecimals)).toEqual([0, 1, 1, 2, 2, 4, 7]);

    expect([logTicks(1, 10), logTicks(0.2, 10), logTicks(0.1, 100), logTicks(0.001, 1000), logTicks(0.15, 12), logTicks(0, 1), logTicks(1, Infinity)]).toEqual([
      [1, 2, 5, 10], [0.2, 0.5, 1, 2, 5, 10], [0.1, 1, 10, 100], [0.001, 0.1, 10, 1000], [0.2, 0.5, 1, 2, 5, 10], [], [],
    ]);
    expect([logMinors(0.2, 10), logMinors(0.01, 10), logMinors(1, 10), logMinors(0.1, 100), logMinors(0, 1)]).toEqual([
      [], [0.02, 0.05, 0.2, 0.5, 2, 5], [], [0.2, 0.5, 2, 5, 20, 50], [],
    ]);
    expect([logDomain(0.43, 3.2), logDomain(1, 2), logDomain(0, 3)]).toEqual([[0.2, 5], [1, 2], [0.1, 1]]);

    const d = (a: number, b: number) => ({ domain: [a, b] as [number, number] });
    let h = holdDomain(holdDomain(null, 'ep3', d(0, 4)), 'ep3', d(0, 3.5));
    expect(h.value.domain).toEqual([0, 4]);
    expect(holdDomain(h, 'ep4', d(0, 3.5)).value.domain).toEqual([0, 3.5]);
    expect(holdDomain(holdDomain(null, 'ep3', d(0, 300)), 'ep3', d(0, 400)).value.domain).toEqual([0, 400]);

    const fit = unitDomain(withLabelRow(0.606, 360), 360);
    expect((1 - 0.606 / fit.domain[1]) * 360).toBeGreaterThanOrEqual(24);
    expect([withLabelRow(0, 360), withLabelRow(0.5, 40)]).toEqual([0, 0.5]);
    const curve = (pts: [number, number][]) => pts.map(([x, y]) => ({ x, y }));
    const good = [curve([[0, 1], [0.5, 0.998], [0.9, 0.99], [0.97, 0.93], [0.99, 0.6]]), curve([[0, 1], [0.94, 0.95], [0.98, 0.4]])];
    expect(prDomain(good)).toEqual({ domain: [PR_ZOOM.floor, 1], ticks: [0.8, 0.85, 0.9, 0.95, 1], decimals: 2 });
    expect([prDomain([...good, curve([[0, 1], [0.6, 0.88], [0.9, 0.5]])]), prDomain([[], []])]).toEqual([null, null]);
  });

  it('hugs the 30th-percentile floor in unitFitDomain and falls back to 0 when low', () => {
    const climb = (n: number, end: number) => Array.from({ length: n }, (_, i) => end * (1 - Math.exp(-(i + 1) / (n * 0.12))));
    const runs = [climb(37, 0.597), climb(150, 0.604), climb(61, 0.595), climb(23, 0.494)], values = runs.flat(), ends = runs.map((r) => r.at(-1)!);
    const f = unitFitDomain(values, ends, 0.606, 360, true);
    expect(f.domain[0]).toBeGreaterThan(0.3);
    for (const e of ends) expect(e).toBeGreaterThan(f.domain[0]);
    expect(values.filter((v) => v < f.domain[0]).length / values.length).toBeLessThanOrEqual(FIT_BELOW + 0.02);
    expect(fitFloorNote(f)).toBe(`y from ${f.domain[0].toFixed(2)}`);

    const f2 = unitFitDomain([...Array(30).fill(0.2), ...Array(70).fill(0.425), 0.61], [0.5, 0.604], 0.61, 360, true);
    expect(f2).toMatchObject({ domain: [0.4, 0.625], ticks: [0.4, 0.45, 0.5, 0.55, 0.6] });
    expect(fitFloorNote(f2)).toBe('y from 0.40');
    expect(((f2.domain[1] - 0.604) / (f2.domain[1] - f2.domain[0])) * 360).toBeGreaterThanOrEqual(24);
    expect(unitFitDomain([...Array(30).fill(0.1), ...Array(70).fill(0.31), 0.53], [0.53], 0.53, 360)).toMatchObject({ domain: [0.3, 0.55], ticks: [0.3, 0.4, 0.5] });
    const g = unitFitDomain([...Array(30).fill(0.2), ...Array(70).fill(0.47), 0.61], [0.5, 0.604], 0.61, 360, true);
    expect(g.domain).toEqual([0.45, 0.625]);
    expect(fitFloorNote(g)).toBe('y from 0.45');

    for (const lo of [0.31, 0.42, 0.47, 0.55, 0.68, 0.81, 0.9])
      for (const max of [lo + 0.06, lo + 0.11, lo + 0.17, Math.min(1, lo + 0.35)]) {
        if (max > 1) continue;
        const vs = [...Array(30).fill(lo * 0.5), ...Array(70).fill(lo), max], wide = unitFitDomain(vs, [max], max, 360), at = `${lo}–${max}`, step = wide.ticks[1]! - wide.ticks[0]!;
        expect(wide.ticks.length, at).toBeGreaterThanOrEqual(3);
        expect(wide.ticks.length, at).toBeLessThanOrEqual(5);
        expect(wide.ticks[0], at).toBeGreaterThanOrEqual(wide.domain[0]);
        expect(wide.ticks.at(-1), at).toBeLessThanOrEqual(wide.domain[1]);
        expect(wide.domain[0], at).toBeLessThanOrEqual(lo);
        expect([0.001, 0.002, 0.0025, 0.005, 0.01, 0.02, 0.025, 0.05, 0.1, 0.2, 0.25, 0.5].some((s) => Math.abs(s - step) < 1e-9), at).toBe(true);
        expect(stepDecimals(wide.domain[0]), at).toBeLessThanOrEqual(Math.max(2, wide.decimals));
        if (wide.domain[0] > 0 && max < 1) {
          const minor = stepDecimals(step / 2) <= Math.max(2, wide.decimals) ? step / 2 : step;
          expect(wide.domain[1], at).toBeGreaterThan(max);
          expect(wide.domain[1] - max, at).toBeLessThanOrEqual(step / 2 + 0.02 * (max - lo) + 1e-9);
          expect(wide.domain[0], at).toBeLessThan(lo);
          expect(lo - wide.domain[0], at).toBeLessThanOrEqual(minor + 0.02 * (max - lo) + 1e-9);
        }
        for (const px of [96, 122, 210, 290]) {
          const sub = unitFitDomain(vs, [max], max, px);
          expect(sub.domain, `${at} @ ${px}`).toEqual(wide.domain);
          expect(sub.decimals, `${at} @ ${px}`).toBe(wide.decimals);
          for (const t of sub.ticks) expect(wide.ticks, `${at} @ ${px}`).toContain(t);
        }
      }
    const early = [10, 12].flatMap((n) => Array.from({ length: n }, (_, i) => (0.35 * (i + 1)) / n));
    expect(unitFitDomain(early, [0.3, 0.35], 0.35, 360)).toEqual(unitDomain(0.35, 360));
    expect(unitFitDomain(values, [...ends, 0.08], 0.606, 360)).toEqual(unitDomain(0.606, 360));
    expect(unitFitDomain([], [], 0.606, 360)).toEqual(unitDomain(0.606, 360));
    expect(fitFloorNote(unitDomain(0.606, 360))).toBeNull();
  });
});

describe('placeEndLabels & textMeasurer', () => {
  const bounds = { x0: 0, y0: 0, x1: 600, y1: 300 };
  const line = (pts: [number, number][]) => pts.map(([x, y]) => ({ x, y }));
  const flat = (y: number, x1 = 500) => line([[0, y], [x1, y]]);
  const place = (ends: readonly EndPoint[], curves: readonly (readonly { x: number; y: number }[])[] = [], gutter?: number, opts?: PlaceOptions, b = bounds) =>
    placeEndLabels(ends, curves, b, 2, gutter, opts);
  const clearance = (a: Placed, b: Placed) => Math.max(Math.max(b.x - (a.x + a.w), a.x - (b.x + b.w)), Math.abs(a.y - b.y) - LABEL_H);
  const assertDisjoint = (placed: Placed[]) => {
    for (let i = 0; i < placed.length; i++)
      for (let j = i + 1; j < placed.length; j++) {
        const [A, B] = [placed[i]!, placed[j]!];
        expect(Math.abs(A.y - B.y) >= 14 || A.x + labelWidth(A.label) <= B.x || B.x + labelWidth(B.label) <= A.x).toBe(true);
      }
  };
  const distance = (p: Placed, c: { x: number; y: number }[]) => {
    const box = { x0: p.x, x1: p.x + p.w, y0: p.y - LABEL_H / 2, y1: p.y + LABEL_H / 2 };
    let d = Infinity;
    for (let i = 1; i < c.length; i++) {
      const [a, b] = [c[i - 1]!, c[i]!];
      for (let t = 0; t <= 1; t += 1 / 200)
        d = Math.min(d, Math.hypot(Math.max(box.x0 - (a.x + (b.x - a.x) * t), 0, a.x + (b.x - a.x) * t - box.x1), Math.max(box.y0 - (a.y + (b.y - a.y) * t), 0, a.y + (b.y - a.y) * t - box.y1)));
    }
    return d;
  };
  const crosses = (l: { x1: number; y1: number; x2: number; y2: number }, c: { x: number; y: number }[]) => {
    const o = (p1: { x: number; y: number }, q: { x: number; y: number }, r: { x: number; y: number }) => Math.sign((q.x - p1.x) * (r.y - p1.y) - (q.y - p1.y) * (r.x - p1.x));
    const [L1, L2] = [{ x: l.x1, y: l.y1 }, { x: l.x2, y: l.y2 }];
    for (let i = 1; i < c.length; i++) if (o(c[i - 1]!, c[i]!, L1) !== o(c[i - 1]!, c[i]!, L2) && o(L1, L2, c[i - 1]!) !== o(L1, L2, c[i]!)) return true;
    return false;
  };

  it('places beside clear ends, ties moved labels with leaders, handles MAX_REACH/own-line preference, and stacks gutter columns with "+N more"', () => {
    const [p] = place([{ id: 'a', label: 'run-a', x: 300, y: 100 }], [line([[0, 200], [300, 100]])]);
    expect(p).toEqual({ id: 'a', label: 'run-a', x: 306, y: 100, ax: 300, ay: 100, w: labelWidth('run-a') });
    expect(needsLeader(p!)).toBe(false);
    const [moved] = place([{ id: 'a', label: 'shapes-hard-m · failed', x: 300, y: 100 }], [line([[0, 200], [300, 100]]), flat(100, 600), line([[300, 85], [600, 85]]), line([[300, 115], [600, 115]])]);
    const l = leaderOf(moved!, 5)!;
    expect(l).not.toBeNull();
    expect(Math.hypot(l.x1 - 300, l.y1 - 100)).toBeCloseTo(5, 5);
    expect(Math.abs(l.y2 - moved!.y)).toBeLessThanOrEqual(LABEL_H / 2 + 2);
    const [off] = place([{ id: 'a', label: 'run-a', x: 300, y: 100 }], [line([[0, 200], [300, 100]]), line([[0, 220], [300, 100], [600, 100]])]);
    expect(off!.y + 6 <= 98 || off!.y - 6 >= 102).toBe(true);
    const ends2 = [{ id: 'a', label: 'shapes-hard-s', x: 590, y: 150 }, { id: 'b', label: 'shapes-hard-m', x: 590, y: 151 }];
    const p2 = place(ends2);
    assertDisjoint(p2);
    expect(p2.length).toBe(2);
    expect(place([...ends2, { id: 'c', label: 'x', x: 590, y: 150 }], [], undefined, undefined, { x0: 560, y0: 130, x1: 600, y1: 170 }).length).toBeLessThan(3);

    const hatch = Array.from({ length: 31 }, (_, i) => flat(i * 10));
    const [far] = place([{ id: 'a', label: 'run-a', x: 300, y: 150 }], hatch);
    expect(far!.x).toBeGreaterThanOrEqual(500);
    expect(needsLeader(far!)).toBe(true);
    const [near] = place([{ id: 'a', label: 'run-a', x: 600 - labelWidth('run-a') - MAX_REACH + 10, y: 150 }], hatch);
    expect(near!.x).toBeGreaterThanOrEqual(500);
    expect(near!.x + labelWidth('run-a')).toBeLessThanOrEqual(600);
    const four = ['fasteners-s', 'fasteners-n', 'shapes-hard-s', 'shapes-hard-m'].map((label, i) => ({ id: label, label, x: 200 + i * 4, y: 120 + i * 3 }));
    const pFour = place(four, [line([[0, 280], [200, 120]]), line([[0, 280], [600, 110]])]);
    expect(pFour.map((q) => q.id).sort()).toEqual(four.map((e) => e.id).sort());
    assertDisjoint(pFour);
    const [own] = place([{ id: 'a', label: 'run-a', x: 300, y: 150, curve: 0 }], [hatch.flat().map((pt, i) => ({ x: (i % 2) * 500, y: pt.y }))]);
    expect(own!.x).toBeLessThan(500);
    expect(Math.abs(own!.y - 150)).toBeLessThanOrEqual(20);

    const gEnds = [{ id: 'total', label: 'total', x: 500, y: 100, curve: 0 }, { id: 'box', label: 'box', x: 500, y: 170, curve: 1 }, { id: 'cls', label: 'cls', x: 500, y: 200, curve: 2 }, { id: 'dfl', label: 'dfl', x: 500, y: 171, curve: 3 }];
    const gp = place(gEnds, [...gEnds.map((e) => flat(e.y)), ...hatch], 500), at = Object.fromEntries(gp.map((x) => [x.id, x]));
    expect(Object.keys(at).sort()).toEqual(['box', 'cls', 'dfl', 'total']);
    for (const e of gEnds) (expect(Math.abs(at[e.id]!.y - e.y)).toBeLessThanOrEqual(28), expect(at[e.id]!.x).toBe(506));
    assertDisjoint(gp);
    expect(at.total!.y < at.box!.y && at.box!.y < at.dfl!.y && at.dfl!.y < at.cls!.y).toBe(true);
    const low = ['a', 'b', 'c', 'd'].map((id, i) => ({ id, label: id, x: 500, y: 296 + i * 0.5 }));
    const lowPlaced = place(low, low.map((e) => flat(e.y)), 500);
    expect(lowPlaced).toHaveLength(4);
    for (const lp of lowPlaced) expect(lp.y + LABEL_H / 2).toBeLessThanOrEqual(300);

    const cap = columnCapacity(300), mk = (n: number) => Array.from({ length: n }, (_, i) => ({ id: `r${i}`, label: `run ${i}`, x: 500, y: 150 + i * 0.2 }));
    expect(cap).toBe(Math.floor((300 - LABEL_H) / GUTTER_SLOT) + 1);
    const inside = (ps: Placed[], maxY = 300) => {
      for (const x of ps) (expect(x.y - LABEL_H / 2).toBeGreaterThanOrEqual(0), expect(x.y + LABEL_H / 2).toBeLessThanOrEqual(maxY));
      const ys = ps.map((x) => x.y).sort((a, b) => a - b);
      for (let i = 1; i < ys.length; i++) expect(ys[i]! - ys[i - 1]!).toBeGreaterThanOrEqual(GUTTER_SLOT - 1e-9);
    };
    const full = place(mk(cap), [], 500), over = place(mk(cap + 1), [], 500), many = place(mk(30), [], 500, undefined, { x0: 0, y0: 0, x1: 600, y1: 120 });
    expect(full).toHaveLength(cap);
    expect(full.some((x) => x.id === MORE_ID)).toBe(false);
    inside(full);
    expect(over).toHaveLength(cap);
    expect(over.at(-1)!).toMatchObject({ id: MORE_ID, label: '+2 more', detached: true, more: [`r${cap - 1}`, `r${cap}`] });
    expect(over.slice(0, -1).map((x) => x.id)).toEqual(Array.from({ length: cap - 1 }, (_, i) => `r${i}`));
    inside(over);
    expect(many).toHaveLength(columnCapacity(120));
    inside(many, 120);
    expect(many.at(-1)!.label).toBe(`+${30 - columnCapacity(120) + 1} more`);
    expect(place(mk(3), [], 500, undefined, { x0: 0, y0: 0, x1: 600, y1: 10 })).toEqual([]);

    const ends3 = [{ id: 'box', label: 'box', x: 500, y: 170, curve: 0 }, { id: 'dfl', label: 'dfl', x: 500, y: 171, curve: 1 }, { id: 'cls', label: 'cls', x: 500, y: 210, curve: 2 }];
    const p3 = place(ends3, ends3.map((e) => flat(e.y)), 500, { gap: 10, lead: 14 }), at3 = Object.fromEntries(p3.map((x) => [x.id, x]));
    expect(at3.dfl!.y - at3.box!.y).toBe(GUTTER_SLOT);
    for (const e of ends3) expect(Math.abs(at3[e.id]!.y - e.y)).toBeLessThanOrEqual(GUTTER_SLOT / 2);
    expect(p3.some(needsLeader)).toBe(false);
    for (const x of p3) (expect(x.x).toBe(506), expect(x.x + labelWidth(x.label)).toBeLessThanOrEqual(600));
    const ends4 = ['a', 'b', 'c', 'd'].map((id, i) => ({ id, label: id, x: 500, y: 150 + i * 0.5, curve: i }));
    const p4 = place(ends4, ends4.map((e) => flat(e.y)), 500, { lead: 14 });
    expect(p4).toHaveLength(4);
    const ys4 = p4.map((x) => x.y).sort((a, b) => a - b);
    for (let i = 1; i < ys4.length; i++) expect(ys4[i]! - ys4[i - 1]!).toBeCloseTo(GUTTER_SLOT, 6);
    expect(p4.some(needsLeader)).toBe(true);
    for (const x of p4) { expect(x.x).toBe(514); const ld = leaderOf(x); if (ld) expect(Math.min(ld.x1, ld.x2)).toBeGreaterThanOrEqual(500); }
    const [single] = place([{ id: 'total', label: 'total', x: 500, y: 100, curve: 0 }], [flat(100)], 500, { gap: 10, lead: 14 });
    expect(single).toMatchObject({ x: 506, y: 100 });
    expect(needsLeader(single!)).toBe(false);
  });

  it('enforces gaps, curve clearance, detached fallback, no crossing leaders (seeded), speed, and memoisation', () => {
    let seed = 7;
    const rnd = () => (seed = (seed * 16807) % 2147483647) / 2147483647;
    const names = ['total', 'box', 'cls', 'dfl', 'fasteners-s', 'shapes-hard-m · failed'];
    for (let trial = 0; trial < 200; trial++) {
      const n = 2 + Math.floor(rnd() * 4), atEdge = rnd() < 0.5;
      const ends = Array.from({ length: n }, (_, i) => ({ id: `l${i}`, label: names[(trial + i) % names.length]!, x: atEdge ? 500 : 300 + Math.floor(rnd() * 200), y: 120 + Math.floor(rnd() * 60), curve: i }));
      const gap = [undefined, 2, 4, 10, 12, 16][trial % 6];
      const placed = place(ends, [...ends.map((e) => line([[0, e.y + 40], [e.x, e.y]])), flat(60)], atEdge ? 500 : undefined, { gap, lead: 14 });
      for (let i = 0; i < placed.length; i++)
        for (let j = i + 1; j < placed.length; j++) {
          const [A, B] = [placed[i]!, placed[j]!];
          if (atEdge && A.x >= 500 && B.x >= 500) expect(Math.abs(A.y - B.y), `trial ${trial}`).toBeGreaterThanOrEqual(GUTTER_SLOT - 1e-9);
          else expect(clearance(A, B), `trial ${trial}`).toBeGreaterThanOrEqual(Math.max(gap ?? 0, LABEL_GAP) - 1e-9);
        }
    }
    const lossEnds = [{ id: 'total', label: 'total', x: 500, y: 100, curve: 0 }, { id: 'box', label: 'box', x: 500, y: 176, curve: 1 }, { id: 'dfl', label: 'dfl', x: 500, y: 177, curve: 2 }, { id: 'cls', label: 'cls', x: 500, y: 243, curve: 3 }];
    const atL = Object.fromEntries(place(lossEnds, lossEnds.map((e) => flat(e.y)), 500, { lead: 14 }).map((x) => [x.id, x]));
    expect(atL.dfl!.y - atL.box!.y).toBe(GUTTER_SLOT);
    expect(needsLeader(atL.box!) || needsLeader(atL.dfl!)).toBe(false);

    const other = line([[0, 290], [190, 120], [300, 112], [600, 112]]), own = line([[0, 280], [200, 150]]);
    expect(distance(place([{ id: 'a', label: 'fasteners-s · live', x: 200, y: 100, curve: 0 }], [line([[0, 280], [200, 100]]), other])[0]!, other)).toBeGreaterThanOrEqual(CLEAR - 1e-6);
    const [q] = place([{ id: 'a', label: 'shapes-hard-m · failed', x: 200, y: 150, curve: 0 }], [own, other]);
    if (leaderOf(q!, 5)) expect(crosses(leaderOf(q!, 5)!, other)).toBe(false);
    const [g] = place([{ id: 'a', label: 'shapes-hard-m · failed', x: 200, y: 150, curve: 0 }], [own, line([[100, 140], [440, 140]]), ...[160, 175, 190].map((y) => line([[100, y], [440, y]]))], 440);
    expect(g).toMatchObject({ y: 150, detached: true });
    expect(g!.x).toBeGreaterThanOrEqual(440);
    expect(leaderOf(g!)).toBeNull();
    const above = line([[100, 140], [600, 140]]), below = [160, 175, 190].map((y) => line([[100, y], [600, y]]));
    const [f] = place([{ id: 'a', label: 'shapes-hard-m · failed', x: 200, y: 150, curve: 0 }], [own, above, ...below]);
    expect(f!.y).toBeLessThan(140);
    expect([above, ...below].filter((c) => crosses(leaderOf(f!, 5)!, c))).toEqual([above]);
    for (const c of [above, ...below]) expect(distance(f!, c)).toBeGreaterThanOrEqual(CLEAR - 1e-6);
    const atB = Object.fromEntries(place([{ id: 'a', label: 'shapes-hard-s · stopped', x: 200, y: 150, curve: 0 }, { id: 'b', label: 'fasteners-n', x: 500, y: 120, curve: 1 }], [own, line([[0, 270], [500, 120]])], 500, { lead: 14 }).map((x) => [x.id, x]));
    expect(atB.a!.x).toBeLessThan(500);
    expect(Math.hypot(atB.a!.x - 200, atB.a!.y - 150)).toBeLessThan(30);
    expect(needsLeader(atB.a!)).toBe(false);
    expect(atB.a!.detached).toBeUndefined();
    expect(atB.b!.x).toBeGreaterThanOrEqual(500);
    const [k] = place([{ id: 'f', label: 'shapes-hard-m · failed', x: 200, y: 146, curve: 0, w: 140 }], [line([[0, 300], [200, 146]]), ...Array.from({ length: 12 }, (_, i) => flat(100 + i * 8))], 500, { lead: 14 });
    expect(k).toMatchObject({ detached: true, w: 140 + KEY_W });
    expect(k!.x).toBeGreaterThanOrEqual(500);
    expect(leaderOf(k!)).toBeNull();
    const [c1, c2] = place([{ id: 'a', label: 'fasteners-s · live', x: 480, y: 150, curve: 0 }, { id: 'b', label: 'fasteners-n', x: 500, y: 152, curve: 1 }], [line([[0, 200], [480, 150]]), line([[0, 260], [500, 152]])], 500, { lead: 14 });
    expect(clearance(c1!, c2!) >= LABEL_GAP || (c1!.x === c2!.x && Math.abs(c1!.y - c2!.y) >= GUTTER_SLOT)).toBe(true);
    expect(place([{ id: 'a', label: 'shapes-hard-m · failed', x: 200, y: 150, curve: 0 }], [own, ...[150, 132, 168].map((y) => line([[100, y], [500, y]]))], 500)).toHaveLength(1);
    expect(needsLeader(place([{ id: 'a', label: 'shapes-hard-m · failed', x: 200, y: 150, curve: 0 }], [own], 500)[0]!)).toBe(false);

    seed = 11;
    const names2 = ['fasteners-s · live', 'box', 'shapes-hard-m · failed', 'dfl'];
    for (let trial = 0; trial < 150; trial++) {
      const n = 2 + Math.floor(rnd() * 3);
      const ends = Array.from({ length: n }, (_, i) => ({ id: `l${i}`, label: names2[i % 4]!, x: rnd() < 0.5 ? 440 : 100 + Math.floor(rnd() * 340), y: 100 + Math.floor(rnd() * 60), curve: i }));
      const curves = ends.map((e) => line([[0, e.y + 40 + rnd() * 40], [e.x * 0.5, e.y + rnd() * 20 - 10], [e.x, e.y]]));
      const placed = place(ends, curves, 440, { lead: 14 });
      expect(placed, `trial ${trial}`).toHaveLength(n);
      for (const x of placed) {
        const ld = leaderOf(x);
        if (!ld) continue;
        const ki = ends.findIndex((e) => e.id === x.id);
        curves.forEach((c, j) => j !== ki && expect(crosses(ld, c), `trial ${trial}`).toBe(false));
        for (const o of placed) {
          if (o === x) continue;
          const [t, b] = [o.y - LABEL_H / 2, o.y + LABEL_H / 2];
          expect(crosses(ld, line([[o.x, t], [o.x + o.w, t], [o.x + o.w, b], [o.x, b], [o.x, t]])), `trial ${trial}`).toBe(false);
        }
      }
    }

    let s2 = 7;
    const rand = () => (s2 = (s2 * 1664525 + 1013904223) >>> 0) / 2 ** 32;
    const curves = [360, 820, 500, 820].map((xe, k2) => {
      let y = 60 + k2 * 50;
      return Array.from({ length: 300 }, (_, i) => ({ x: 40 + ((xe - 40) * i) / 299, y: (y = Math.min(270, Math.max(15, y + (rand() - 0.5) * 40))) }));
    });
    const points = curves.map((c, k2) => ({ id: `r${k2}`, label: `shapes-hard-${k2} · failed`, x: c[299]!.x, y: c[299]!.y, curve: k2 }));
    const b = { x0: 40, y0: 8, x1: 958, y1: 278 };
    const timed = (gutter?: number) => {
      let best = Infinity;
      for (let i = 0; i < 5; i++) { const t = performance.now(); placeEndLabels(points, curves, b, 2, gutter, { lead: 14 }); best = Math.min(best, performance.now() - t); }
      return best;
    };
    const free = placeEndLabels(points, curves, b, 2, undefined, { lead: 14 });
    expect(free).toHaveLength(4);
    expect(free.some(needsLeader)).toBe(true);
    expect(timed()).toBeLessThan(50);
    const placed = placeEndLabels(points, curves, b, 2, 820, { lead: 14 });
    expect(placed).toHaveLength(4);
    expect(placed.some((x) => x.detached)).toBe(true);
    expect(timed(820)).toBeLessThan(50);

    const memo = memoPlaceEndLabels(), first = memo(points, curves, b, 2, 820, { lead: 14 });
    expect(first).toEqual(placed);
    const copy = <T extends object>(v: T[]) => v.map((o) => ({ ...o }));
    expect(memo(copy(points), curves.map(copy), { ...b }, 2, 820, { lead: 14 })).toBe(first);
    expect(memo(points, curves.map((c, k2) => (k2 === 1 ? c.map((pt) => ({ x: pt.x, y: pt.y + 1 })) : c)), b, 2, 820, { lead: 14 })).not.toBe(first);
    const again = memo(points, curves, b, 2, 820, { lead: 14 });
    expect(again).not.toBe(first);
    expect(again).toEqual(first);
    expect(memo(points, curves, { ...b, x1: 900 }, 2, 820, { lead: 14 })).not.toBe(again);
    expect(memo(points.map((pt, k2) => (k2 === 0 ? { ...pt, label: 'renamed' } : pt)), curves, { ...b, x1: 900 }, 2, 820, { lead: 14 })[0]!.label).toBe('renamed');
  });

  it('measures text via shared canvas with per-font caching, theme invalidation, font-load invalidation, and null fallback', async () => {
    const stubFontStyle = (size = () => '12px') =>
      vi.spyOn(window, 'getComputedStyle').mockImplementation(() => ({
        getPropertyValue: (prop: string) =>
          prop === '--weight-semibold' ? '600' : prop === '--weight-regular' ? '400' : prop === '--type-sm-size' ? size() : prop === '--font-sans' ? 'Geist' : '',
      }) as CSSStyleDeclaration);

    vi.spyOn(HTMLCanvasElement.prototype, 'getContext').mockReturnValue(null);
    expect(textMeasurer('semibold')('mAP@50')).toBe(labelWidth('mAP@50'));
    env.teardown(); resetTextMeasurerCache();

    const measureText1 = vi.fn((t: string) => ({ width: t.length * 7.2 }) as TextMetrics);
    const fakeCtx = { font: '', measureText: measureText1 } as unknown as CanvasRenderingContext2D;
    const origCreate = document.createElement.bind(document);
    let canvases = 0;
    vi.spyOn(document, 'createElement').mockImplementation(((tag: string, opts?: ElementCreationOptions) => {
      const el = origCreate(tag, opts);
      if (tag.toLowerCase() === 'canvas') (canvases++, vi.spyOn(el as HTMLCanvasElement, 'getContext').mockReturnValue(fakeCtx));
      return el;
    }) as typeof document.createElement);
    stubFontStyle();
    const bold1 = textMeasurer('semibold'), bold2 = textMeasurer('semibold'), reg = textMeasurer('regular');
    expect([bold1('loss'), bold2('loss'), reg('loss'), reg('loss')]).toEqual([Math.ceil(4 * 7.2) + 4, Math.ceil(4 * 7.2) + 4, Math.ceil(4 * 7.2), Math.ceil(4 * 7.2)]);
    expect(canvases).toBe(1);
    expect(measureText1).toHaveBeenCalledTimes(2);
    env.teardown(); resetTextMeasurerCache();

    let size = '12px';
    const measureText2 = vi.fn(() => ({ width: size === '14px' ? 40 : 30 }) as TextMetrics);
    vi.spyOn(HTMLCanvasElement.prototype, 'getContext').mockReturnValue({ font: '', measureText: measureText2 } as unknown as CanvasRenderingContext2D);
    const getCS = stubFontStyle(() => size);
    const m1 = textMeasurer('regular');
    document.documentElement.dataset.theme = 'dark';
    expect(m1('box')).toBe(30);
    expect(getCS).toHaveBeenCalledTimes(1);
    expect(m1('cls')).toBe(30);
    expect(getCS).toHaveBeenCalledTimes(1);
    size = '14px';
    document.documentElement.dataset.theme = 'light';
    expect(m1('box')).toBe(40);
    expect(getCS).toHaveBeenCalledTimes(2);
    env.teardown(); resetTextMeasurerCache();

    let loaded = false;
    const measureText3 = vi.fn(() => ({ width: loaded ? 40 : 30 }) as TextMetrics);
    vi.spyOn(HTMLCanvasElement.prototype, 'getContext').mockReturnValue({ font: '', measureText: measureText3 } as unknown as CanvasRenderingContext2D);
    stubFontStyle();
    const listeners = new Set<() => void>();
    let resolveReady!: () => void;
    const ready = new Promise<void>((r) => (resolveReady = r));
    env.patchProp(document, 'fonts', { value: { ready, addEventListener: (_t: string, fn: () => void) => listeners.add(fn), removeEventListener: (_t: string, fn: () => void) => listeners.delete(fn) } });
    env.defer(resetTextMeasurerCache);
    const m2 = textMeasurer('regular');
    expect(m2('mAP@50')).toBe(30);
    expect(measureText3).toHaveBeenCalledTimes(1);
    loaded = true;
    for (const fn of listeners) fn();
    expect(m2('mAP@50')).toBe(40);
    expect(measureText3).toHaveBeenCalledTimes(2);
    loaded = false;
    resolveReady();
    await ready;
    expect(m2('mAP@50')).toBe(30);
    expect(measureText3).toHaveBeenCalledTimes(3);
  });
});

describe('confusionInk, areaOpacity, endMarks, and chart helpers', () => {
  it('enforces confusion-matrix contrast >= 4.5:1 across dark/light themes and sharePct formatting', () => {
    const tokens = JSON.parse(rawTokens);
    const rgb = (h: string) => [1, 3, 5].map((i) => parseInt(h.slice(i, i + 2), 16) / 255);
    const lin = (c: number) => (c <= 0.04045 ? c / 12.92 : ((c + 0.055) / 1.055) ** 2.4);
    const gam = (c: number) => (c <= 0.0031308 ? 12.92 * c : 1.055 * c ** (1 / 2.4) - 0.055);
    const toOklab = (c: number[]) => {
      const [r, g, b] = c.map(lin) as [number, number, number];
      const l = Math.cbrt(0.4122214708 * r + 0.5363325363 * g + 0.0514459929 * b), m = Math.cbrt(0.2119034982 * r + 0.6806995451 * g + 0.1073969566 * b), s = Math.cbrt(0.0883024619 * r + 0.2817188376 * g + 0.6299787005 * b);
      return [0.2104542553 * l + 0.793617785 * m - 0.0040720468 * s, 1.9779984951 * l - 2.428592205 * m + 0.4505937099 * s, 0.0259040371 * l + 0.7827717662 * m - 0.808675766 * s];
    };
    const fromOklab = ([L, a, b]: number[]) => {
      const l = (L! + 0.3963377774 * a! + 0.2158037573 * b!) ** 3, m = (L! - 0.1055613458 * a! - 0.0638541728 * b!) ** 3, s = (L! - 0.0894841775 * a! - 1.291485548 * b!) ** 3;
      return [4.0767416621 * l - 3.3077115913 * m + 0.2309699292 * s, -1.2684380046 * l + 2.6097574011 * m - 0.3413193965 * s, -0.0041960863 * l - 0.7034186147 * m + 1.707614701 * s].map((x) => Math.min(1, Math.max(0, gam(x))));
    };
    const lum = (c: number[]) => { const [r, g, b] = c.map(lin) as [number, number, number]; return 0.2126 * r + 0.7152 * g + 0.0722 * b; };
    const contrast = (a: number[], b: number[]) => (Math.max(lum(a), lum(b)) + 0.05) / (Math.min(lum(a), lum(b)) + 0.05);
    for (const theme of ['dark', 'light'] as const) {
      const ink = toOklab(rgb(tokens.color[theme].text.primary)), panel = rgb(tokens.color[theme].bg.panel), base = toOklab(panel);
      const cell = (v: number) => fromOklab(ink.map((x, k) => x * rampShare(v, theme) + base[k]! * (1 - rampShare(v, theme))));
      const [lo, hi] = theme === 'dark' ? [[1, 1, 1], [0, 0, 0]] : [[0, 0, 0], [1, 1, 1]];
      let worst = Infinity;
      for (let i = 1; i <= 1000; i++) worst = Math.min(worst, contrast(labelHigh(i / 1000, theme) ? hi! : lo!, cell(i / 1000)));
      expect(worst).toBeGreaterThanOrEqual(4.5);
      const tones = [0.005, 0.02, 0.07, 0.1].map(cell);
      for (let i = 1; i < tones.length; i++) expect(contrast(tones[i]!, tones[i - 1]!)).toBeGreaterThanOrEqual(1.15);
      expect(rampShare(0.02, theme)).toBe(rampShare(0.04, theme));
      expect(rampShare(0.5, theme)).toBeGreaterThan(rampShare(0.1, theme));
      expect(rampShare(1, theme)).toBeCloseTo(0.94);
      expect(rampShare(0, theme)).toBe(0);
      expect(contrast(cell(0.001), panel)).toBeGreaterThanOrEqual(theme === 'dark' ? 1.5 : 1.3);
    }
    expect([0, 0.001, 0.0049, 0.006, 0.083, 0.085, 0.79, 1].map(sharePct)).toEqual(['', '<1', '<1', '1', '8', '9', '79', '100']);
  });

  it('scales LineChart and Sparkline area_opacity identically to default tokens', () => {
    const read = (path: string) => readFileSync(new URL(path, import.meta.url), 'utf8');
    const cssText = read('../design/tokens.css');
    const modeValue = (mode: 'dark' | 'light', name: string) => {
      const sel = mode === 'dark' ? ':root,\n:root[data-theme="dark"] {' : ':root[data-theme="light"] {';
      const block = cssText.slice(cssText.indexOf(sel), cssText.indexOf('}', cssText.indexOf(sel)));
      return Number(new RegExp(`  ${name}: ([\\d.]+);`).exec(block)![1]);
    };
    const evaluate = (calc: string, vars: Record<string, number>) => {
      const expr = calc.replace(/^calc\(|\)$/g, '').replace(/var\((--[\w-]+)\)/g, (_, n: string) => String(vars[n]));
      if (!/^[\d.\s*/]+$/.test(expr)) throw new Error(`not a product: ${expr}`);
      return Function(`return ${expr}`)() as number;
    };
    for (const mode of ['dark', 'light'] as const) {
      expect(modeValue(mode, '--chart-area-opacity-default')).toBe(themes[mode].color.chart.area_opacity);
      expect(modeValue(mode, '--chart-area-opacity')).toBe(themes[mode].color.chart.area_opacity);
    }
    for (const [file, selector, property, before] of [['./LineChart.tsx', '.area-top', 'stop-opacity', 0.08], ['./Sparkline.tsx', '.a', 'opacity', 0.12]] as const) {
      const calc = new RegExp(`\\${selector} \\{[^}]*?${property}: (calc\\([^;]*\\));`).exec(read(file))![1]!;
      for (const id of themeIds) {
        const t = themes[id], vars = { '--chart-area-opacity': t.color.chart.area_opacity, '--chart-area-opacity-default': themes[t.mode].color.chart.area_opacity };
        if (vars['--chart-area-opacity'] === vars['--chart-area-opacity-default']) expect(evaluate(calc, vars), id).toBe(before);
      }
      expect(customTheme({ folo_theme: 1, id: 'x', name: 'X', mode: 'dark', color: { chart: { area_opacity: 0 } } }).vars).toEqual([['--chart-area-opacity', '0']]);
      const at = (area: number) => evaluate(calc, { '--chart-area-opacity': area, '--chart-area-opacity-default': themes.dark.color.chart.area_opacity });
      expect(at(0)).toBe(0);
      expect(at(0.28)).toBeCloseTo(before * 2, 10);
    }
  });

  it('merges nearby end marks, inks live/failed marks, and exercises downsample, horizon, runAxis, paintOrder, TouchGesture, hint, pulses, cmOverview, seriesText, and legendColumns', () => {
    const ends = [{ id: 'a', end: 'live' as const, x: 100, y: 50, r: 4.25 }, { id: 'b', end: undefined, x: 300, y: 50, r: 3.75 }];
    const edge = BEST_R + 4.25 + MERGE_PX;
    expect([mergedEnds([{ x: 82, y: 50 }], ends), mergedEnds([{ x: 100, y: 50 }], ends), mergedEnds([{ x: 97, y: 50 }], ends), mergedEnds([{ x: 100 - edge + 0.1, y: 50 }], ends), mergedEnds([{ x: 100 - edge, y: 50 }], ends), mergedEnds([{ x: 299, y: 50 }, { x: 10, y: 10 }], ends)]).toEqual([
      [null], ['a'], ['a'], ['a'], [null], ['b', null],
    ]);
    expect([endMarkInk('live', 'ink'), endMarkInk(undefined, 'ink'), endMarkInk('failed', 'var(--text-primary)'), endMarkInk('stopped', 'var(--text-primary)'), endMarkInk('live', 'var(--chart-4)')]).toEqual([
      LIVE_INK, 'ink', 'var(--danger-text)', 'var(--text-primary)', LIVE_INK,
    ]);
    for (const hue of ['var(--chart-4)', 'var(--chart-text-4)', 'var(--chart-fill-2)', 'var(--chart-context)']) {
      expect(endMarkInk('failed', hue)).toBe(hue);
      expect(endMarkInk('stopped', hue)).toBe(hue);
    }

    const pts = (ys: number[]) => ys.map((y, x) => ({ x, y })), small = pts([1, 2, 3]);
    expect(downsample(small, 10)).toBe(small);
    const out = downsample(pts(Array.from({ length: 1000 }, (_, i) => (i === 517 ? 50 : Math.sin(i / 20)))), 50);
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
    expect([ticks(0, 1, 4), ticks(0, 100, 5)]).toEqual([[0, 0.2, 0.4, 0.6, 0.8, 1], [0, 20, 40, 60, 80, 100]]);

    expect([[23.4, 100, 'observed'], [150, 150, 'observed'], [37.6, 100, 'observed'], [38, 100, 'observed'], [99.5, 100, 'observed'], [100.2, 100, 'observed'], [0.5, 100, 'observed'], [38, 100, 'full'], [0, 100, 'observed'], [23, 0, 'observed'], [22.4, 0, 'full'], [0, 0, 'observed']].map(([o, pl, md]) => runHorizon(o as number, pl as number, md as 'observed' | 'full'))).toEqual([
      [0, 24], [0, 150], [0, 38], [0, 38], [0, 100], [0, 100], [0, 1], [0, 100], [0, 100], [0, 23], [0, 23], [0, 1],
    ]);

    const live = { status: 'running', epoch: 38, epochs: 100 }, done = { status: 'completed', epoch: 150, epochs: 150 }, stopped = { status: 'stopped', epoch: 61, epochs: 100 }, failed = { status: 'failed', epoch: 23.4, epochs: 100 };
    expect([live, done, stopped, failed, { status: 'failed', epoch: 0, epochs: 50 }, { status: 'completed', epoch: 12, epochs: 0 }].map(runLength)).toEqual([100, 150, 100, 100, 50, 12]);
    expect(lengthRatio([live, done, stopped, failed])).toBeCloseTo(1.5);
    expect([axisReason([live, done, stopped, failed]), defaultAxis([live, done, stopped, failed]), defaultAxis([live, stopped, failed]), axisReason([done, { status: 'completed', epoch: 49, epochs: 49 }]), defaultAxis([done, { status: 'completed', epoch: 80, epochs: 80 }]), defaultAxis([done, { status: 'completed', epoch: 70, epochs: 70 }]), defaultAxis([done, { status: 'failed', epoch: 3, epochs: 150 }]), defaultAxis([failed])]).toEqual([
      'span', 'progress', 'epoch', 'plans', 'epoch', 'progress', 'epoch', 'epoch',
    ]);
    expect([runX(23, failed, 'progress'), runX(61, stopped, 'progress'), runX(38, live, 'progress'), runX(150, done, 'progress'), runX(23, failed, 'epoch')]).toEqual([23, 61, 38, 100, 23]);
    expect(['running', 'stopping', 'stopped', 'failed', 'completed', 'queued'].map(runEnd)).toEqual(['live', 'live', 'stopped', 'failed', null, null]);

    const sr = (id: string, end: number, extra: object = {}) => ({ id, points: [{ x: 0 }, { x: end }], ...extra });
    const ids = (xs: ReturnType<typeof sr>[]) => paintOrder(xs, (t) => t).map((t) => t.id);
    expect(ids([sr('a', 38), sr('b', 150), sr('c', 61), sr('d', 23)])).toEqual(['b', 'c', 'a', 'd']);
    expect(ids([sr('sky', 38), sr('amber', 150), sr('magenta', 61, { pattern: 'dash' }), sr('teal', 23, { pattern: 'dot' }), sr('short', 10)])).toEqual(['amber', 'sky', 'short', 'magenta', 'teal']);
    expect(ids([sr('mean', 1, { emphasis: true }), sr('c0', 1, { context: true }), sr('lit', 0.5, { emphasis: true }), sr('c1', 0.2, { context: true })])).toEqual(['c0', 'c1', 'mean', 'lit']);
    expect(ids([sr('total', 10), sr('box', 10), sr('cls', 10)])).toEqual(['total', 'box', 'cls']);
    expect(ids([sr('total', 10, { emphasis: true }), sr('box', 10, { front: true }), sr('cls', 10, { pattern: 'dash' }), sr('dfl', 10, { pattern: 'dot' })])).toEqual(['cls', 'dfl', 'box', 'total']);
    expect(ids([sr('done', 150), sr('live', 38, { end: 'live' }), sr('stopped', 61, { pattern: 'dash', end: 'stopped' }), sr('failed', 23, { end: 'failed' }), sr('dotted', 100, { pattern: 'dot' })])).toEqual(['done', 'live', 'dotted', 'failed', 'stopped']);

    expect([new TouchGesture(100, 50, null).up(100), new TouchGesture(120, 50, 110).up(120), new TouchGesture(110 + TAP_HIT + 1, 50, 110).up(110 + TAP_HIT + 1)]).toEqual([{ kind: 'set', px: 100 }, { kind: 'clear' }, { kind: 'set', px: 110 + TAP_HIT + 1 }]);
    const g = new TouchGesture(100, 50, null), v = new TouchGesture(100, 50, 60);
    expect([g.move(100 + SCRUB_SLOP - 1, 50), g.move(100 + SCRUB_SLOP, 51), g.move(140, 80), g.up(140), v.move(108, 70), v.cancel()]).toEqual([{ kind: 'none' }, { kind: 'set', px: 100 + SCRUB_SLOP }, { kind: 'set', px: 140 }, { kind: 'none' }, { kind: 'none' }, { kind: 'none' }]);

    const m = new Map<string, string>();
    const st: Storage = { get length() { return m.size; }, clear: () => m.clear(), getItem: (k) => m.get(k) ?? null, key: (i) => [...m.keys()][i] ?? null, removeItem: (k) => void m.delete(k), setItem: (k, val) => void m.set(k, val) };
    expect([claimOnce('k', () => st), claimOnce('k', () => st), claimOnce('other', () => st), claimOnce('k', () => { throw new Error('blocked'); }), claimOnce('k', () => ({ ...st, setItem: () => { throw new Error('quota'); } }) as Storage)]).toEqual([true, false, true, false, false]);
    expect([chartHint({ reading: false, keyFocus: true, tap: false }), chartHint({ reading: false, keyFocus: false, tap: true }), chartHint({ reading: false, keyFocus: true, tap: true }), chartHint({ reading: true, keyFocus: true, tap: true }), chartHint({ reading: false, keyFocus: false, tap: false })]).toEqual([KEY_HINT, TAP_HINT, KEY_HINT, null, null]);

    const p1 = new BestPulse(), p2 = new BestPulse(), f1 = new CompleteFocus(), f2 = new CompleteFocus(), f3 = new CompleteFocus();
    expect([p1.see(12, true), p1.see(12, true), p1.see(13, true), p1.see(13, true), p1.see(15, true)]).toEqual([0, 0, 1, 1, 2]);
    expect([p2.see(null, true), p2.see(1, true), p2.see(2, false)]).toEqual([0, 1, 1]);
    expect([f1.see('completed'), f1.see('completed')]).toEqual([0, 0]);
    expect([f2.see('running'), f2.see('running'), f2.see('completed'), f2.see('completed')]).toEqual([0, 0, 1, 1]);
    f3.see('running'); expect(f3.see('failed')).toBe(0);

    const g14 = overviewGeometry(14, 168), g9 = overviewGeometry(9, 168);
    expect(g14).toEqual({ cell: 11, gap: 1, size: 167 });
    expect([overviewGeometry(3).cell, overviewGeometry(81).cell, g9.cell]).toEqual([20, 6, 17]);
    expect([overviewHit(0, 0, g9, 9), overviewHit(17.5, 40, g9, 9), overviewHit(18, 40, g9, 9), overviewHit(g9.size - 1, g9.size - 1, g9, 9), overviewHit(g9.size, 4, g9, 9), overviewHit(-1, 4, g9, 9)]).toEqual([{ r: 0, c: 0 }, { r: 2, c: 0 }, { r: 2, c: 1 }, { r: 8, c: 8 }, null, null]);
    expect([overviewWindow(1, 6, g14), overviewWindow(9, 14, g14)]).toEqual([{ x: 0, w: 71 }, { x: 96, w: 71 }]);
    const fit = pageFit(324, 98, 32, 2, 9)!;
    expect(fit.cols).toBe(6);
    expect(98 + fit.cols * (fit.cell + 2)).toBeLessThanOrEqual(324);
    expect(98 + fit.cols * (fit.cell + 2)).toBeGreaterThan(324 - 0.1 * fit.cols);
    expect(fit.cell).toBeGreaterThanOrEqual(32);
    expect([pageFit(324, 98, 44, 2, 9)!.cols, pageFit(1200, 98, 32, 2, 9)]).toEqual([4, null]);
    expect([pageRange(0, 36, 6, 9), pageRange(108, 36, 6, 9), pageRange(1.4 * 36, 36, 6, 9), pageRange(99 * 36, 36, 6, 9)]).toEqual([{ first: 1, last: 6 }, { first: 4, last: 9 }, { first: 2, last: 7 }, { first: 4, last: 9 }]);
    expect(['var(--chart-1)', 'var(--chart-fill-4)', 'var(--text-primary)', 'var(--chart-context)'].map(seriesText)).toEqual(['var(--chart-text-1)', 'var(--chart-text-4)', 'var(--text-primary)', 'var(--chart-context)']);
    expect([[4, 3], [3, 2], [5, 4], [6, 4], [4, 4], [3, 0]].map(([n, fn]) => legendColumns(n!, fn!))).toEqual([2, 2, 3, 3, 4, 1]);
  });
});
