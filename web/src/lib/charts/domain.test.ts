import { describe, expect, it } from 'vitest';
import { capTicks, FIT_BELOW, fitFloorNote, holdDomain, logDomain, logMinors, logTicks, MAX_TICKS, niceDomain, prDomain, PR_ZOOM, stepDecimals, unitDomain, unitFitDomain, unitTop, unitZoomed, withLabelRow } from './domain';

describe('unitDomain', () => {
  it('fits a 0–1 metric with headroom, 3–5 nice gridlines, and stable height-independent steps', () => {
    expect(unitDomain(0.494, 290).domain).toEqual([0, 0.52]);
    expect(unitDomain(0.606, 360).domain).toEqual([0, 0.64]);
    expect(unitDomain(0.803, 122)).toEqual({ domain: [0, 0.86], ticks: [0, 0.4, 0.8], decimals: 1 });
    expect(unitDomain(0.803, 290)).toEqual({ domain: [0, 0.86], ticks: [0, 0.2, 0.4, 0.6, 0.8], decimals: 1 });
    expect(unitDomain(0.081, 170)).toMatchObject({ domain: [0, 0.086], ticks: [0, 0.02, 0.04, 0.06, 0.08] });
    expect(unitDomain(0.494, 290).ticks).toEqual([0, 0.25, 0.5]);
    expect(unitDomain(0.606, 360).ticks).toEqual([0, 0.2, 0.4, 0.6]);
    expect(unitTop(0.99)).toBe(1);

    for (const max of [0.004, 0.0099, 0.01, 0.037, 0.081, 0.1, 0.12, 0.27, 0.45, 0.5, 0.63, 0.71, 0.803, 0.88, 0.97, 1]) {
      const wide = unitDomain(max, 360);
      if (max < 1) expect(max / wide.domain[1], `${max}`).toBeGreaterThan(0.8);
      expect(wide.ticks.length, `${max}`).toBeGreaterThanOrEqual(3);
      expect(wide.ticks.length, `${max}`).toBeLessThanOrEqual(MAX_TICKS);
      expect(wide.ticks.at(-1)! / wide.domain[1], `${max} top tick`).toBeGreaterThanOrEqual(0.7);
      expect(wide.ticks.at(-1)!, `${max}`).toBeLessThanOrEqual(wide.domain[1] + 1e-9);
      const step = wide.ticks[1]!;
      for (const px of [60, 96, 110, 122, 138, 170, 210, 290]) {
        const f = unitDomain(max, px);
        const at = `${max} @ ${px}px`;
        expect(f.domain, at).toEqual(wide.domain);
        expect(f.decimals, at).toBe(wide.decimals);
        for (const t of f.ticks) expect(wide.ticks, at).toContain(t);
        const gap = f.ticks[1]! - f.ticks[0]!;
        expect(Math.round(gap / step) * step, at).toBeCloseTo(gap, 9);
        if ((px * 2 * step) / wide.domain[1] >= 32) expect((px * gap) / wide.domain[1], `${at} gap`).toBeGreaterThanOrEqual(32);
        expect(f.ticks.length, at).toBeGreaterThanOrEqual(2);
      }
    }
  });

  it('reports zoom, caps at 1, falls back to 0–1 on empty/invalid, and moves monotonically in steps', () => {
    expect([0.081, 0.2, 0.3].map((v) => unitZoomed(unitDomain(v, 170)))).toEqual([true, true, false]);
    expect(unitZoomed(null)).toBe(false);
    expect(unitDomain(1, 290)).toEqual({ domain: [0, 1], ticks: [0, 0.25, 0.5, 0.75, 1], decimals: 2 });
    expect(unitDomain(NaN, 290).domain).toEqual([0, 1]);
    expect(unitDomain(0, 290).domain).toEqual([0, 1]);
    const seen = [0.31, 0.42, 0.48, 0.47, 0.5, 0.55, 0.57].map((_v, i, a) => unitDomain(Math.max(...a.slice(0, i + 1)), 290).domain[1]);
    expect(seen).toEqual([0.34, 0.46, 0.52, 0.52, 0.54, 0.58, 0.6]);
  });
});

describe('niceDomain, capTicks, logTicks, stepDecimals, logDomain, holdDomain', () => {
  it('computes nice linear domains, capped ticks, sub-micro precision, and invalid-range guards', () => {
    expect(niceDomain(0.42, 3.1)).toEqual({ domain: [0, 4], ticks: [0, 1, 2, 3, 4], decimals: 0 });
    expect(niceDomain(0, 318 * 1.08)).toEqual({ domain: [0, 400], ticks: [0, 100, 200, 300, 400], decimals: 0 });
    expect(niceDomain(1.9, 2.6).ticks).toEqual([1.8, 2, 2.2, 2.4, 2.6]);
    expect(niceDomain(0, 0.0098)).toEqual({ domain: [0, 0.01], ticks: [0, 0.0025, 0.005, 0.0075, 0.01], decimals: 4 });
    expect(niceDomain(2, 2).domain[0]).toBeLessThanOrEqual(2);
    expect(niceDomain(2, 2).domain[1]).toBeGreaterThan(2);
    expect(niceDomain(Infinity, -Infinity).domain).toEqual([0, 1]);

    expect(capTicks(0, 1)).toEqual([0, 0.25, 0.5, 0.75, 1]);
    expect(capTicks(0, 0.7)).toEqual([0, 0.2, 0.4, 0.6]);
    expect(capTicks(0, 150)).toEqual([0, 50, 100, 150]);
    expect(capTicks(3, 3)).toEqual([3]);
    expect(capTicks(0, Infinity)).toEqual([]);
    expect(capTicks(NaN, 1)).toEqual([]);

    const tiny = niceDomain(0, 9e-7);
    expect(tiny.domain[1]).toBeGreaterThan(tiny.domain[0]);
    expect(new Set(tiny.ticks).size).toBe(tiny.ticks.length);
    expect(tiny.ticks.length).toBeGreaterThanOrEqual(3);
    expect(tiny.ticks.at(-1)).toBeGreaterThanOrEqual(9e-7);
    const tinyCap = capTicks(0, 9e-7);
    expect(new Set(tinyCap).size).toBe(tinyCap.length);
    expect([5, 0.5, 0.2, 0.25, 0.05, 0.0025, 2e-7].map(stepDecimals)).toEqual([0, 1, 1, 2, 2, 4, 7]);
  });

  it('computes log domains, major ticks, and minor gridlines', () => {
    expect(logTicks(1, 10)).toEqual([1, 2, 5, 10]);
    expect(logTicks(0.2, 10)).toEqual([0.2, 0.5, 1, 2, 5, 10]);
    expect(logTicks(0.1, 100)).toEqual([0.1, 1, 10, 100]);
    expect(logTicks(0.001, 1000)).toEqual([0.001, 0.1, 10, 1000]);
    expect(logTicks(0.15, 12)).toEqual([0.2, 0.5, 1, 2, 5, 10]);
    expect(logTicks(0, 1)).toEqual([]);
    expect(logTicks(1, Infinity)).toEqual([]);
    expect(logMinors(0.2, 10)).toEqual([]);
    expect(logMinors(0.01, 10)).toEqual([0.02, 0.05, 0.2, 0.5, 2, 5]);
    expect(logMinors(1, 10)).toEqual([]);
    expect(logMinors(0.1, 100)).toEqual([0.2, 0.5, 2, 5, 20, 50]);
    expect(logMinors(0, 1)).toEqual([]);
    expect(logDomain(0.43, 3.2)).toEqual([0.2, 5]);
    expect(logDomain(1, 2)).toEqual([1, 2]);
    expect(logDomain(0, 3)).toEqual([0.1, 1]);
  });

  it('holds domain within an epoch while widening immediately when data exceeds it', () => {
    const d = (a: number, b: number) => ({ domain: [a, b] as [number, number] });
    let h = holdDomain(null, 'ep3', d(0, 4));
    h = holdDomain(h, 'ep3', d(0, 3.5));
    expect(h.value.domain).toEqual([0, 4]);
    h = holdDomain(h, 'ep4', d(0, 3.5));
    expect(h.value.domain).toEqual([0, 3.5]);

    let w = holdDomain(null, 'ep3', d(0, 300));
    w = holdDomain(w, 'ep3', d(0, 400));
    expect(w.value.domain).toEqual([0, 400]);
  });

  it('reserves a label row with withLabelRow and zooms near-perfect PR curves with prDomain', () => {
    const fit = unitDomain(withLabelRow(0.606, 360), 360);
    expect((1 - 0.606 / fit.domain[1]) * 360).toBeGreaterThanOrEqual(24);
    expect(withLabelRow(0, 360)).toBe(0);
    expect(withLabelRow(0.5, 40)).toBe(0.5);

    const curve = (pts: [number, number][]) => pts.map(([x, y]) => ({ x, y }));
    const good = [curve([[0, 1], [0.5, 0.998], [0.9, 0.99], [0.97, 0.93], [0.99, 0.6]]), curve([[0, 1], [0.94, 0.95], [0.98, 0.4]])];
    expect(prDomain(good)).toEqual({ domain: [PR_ZOOM.floor, 1], ticks: [0.8, 0.85, 0.9, 0.95, 1], decimals: 2 });
    expect(prDomain([...good, curve([[0, 1], [0.6, 0.88], [0.9, 0.5]])])).toBeNull();
    expect(prDomain([[], []])).toBeNull();
  });
});

describe('unitFitDomain', () => {
  const climb = (n: number, end: number) => Array.from({ length: n }, (_, i) => end * (1 - Math.exp(-(i + 1) / (n * 0.12))));
  const runs = [climb(37, 0.597), climb(150, 0.604), climb(61, 0.595), climb(23, 0.494)];
  const values = runs.flat();
  const ends = runs.map((r) => r.at(-1)!);

  it('hugs the 30th-percentile floor and data max with consistent steps across heights, falling back to 0 when low', () => {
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
        const vs = [...Array(30).fill(lo * 0.5), ...Array(70).fill(lo), max];
        const wide = unitFitDomain(vs, [max], max, 360);
        const at = `${lo}–${max}`;
        expect(wide.ticks.length, at).toBeGreaterThanOrEqual(3);
        expect(wide.ticks.length, at).toBeLessThanOrEqual(5);
        expect(wide.ticks[0], at).toBeGreaterThanOrEqual(wide.domain[0]);
        expect(wide.ticks.at(-1), at).toBeLessThanOrEqual(wide.domain[1]);
        expect(wide.domain[0], at).toBeLessThanOrEqual(lo);
        const step = wide.ticks[1]! - wide.ticks[0]!;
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
