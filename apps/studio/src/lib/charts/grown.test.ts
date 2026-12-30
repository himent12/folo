import { curveLinear, line } from 'd3-shape';
import { describe, expect, it } from 'vitest';
import { downsample, type Pt } from './downsample';
import { finiteXGrown, sampleGrown } from './grown';
import { memoPathsOf, pathsOf, type Series } from './lineAxes';
import { coordText, linePath } from './linePath';

const random = (seed: number) => () => { seed = (seed + 0x6d2b79f5) | 0; let t = Math.imul(seed ^ (seed >>> 15), 1 | seed); t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t; return ((t ^ (t >>> 14)) >>> 0) / 4294967296; };
const drawn = (positive: boolean) => (p: Pt) => Number.isFinite(p.x) && Number.isFinite(p.y) && (!positive || p.y > 0);
/** Each point the same object, without a printout of thousands of them when one is not. */
const same = (a: readonly Pt[], b: readonly Pt[]) => a.length === b.length && a.every((p, i) => p === b[i]);

describe('charts of a run that grows', () => {
  it('draws the points and the path a full pass would, through gaps, bursts, resizes, log axes and a restarted list', () => {
    const r = random(3), x = (v: number) => v * 0.7317 - 3, y = (v: number) => 200 - v * 3.3331;
    for (let run = 0; run < 120; run++) {
      const pts: Pt[] = [], gaps = [0, 0.01, 0.2, 0.7][run % 4]!, widths = [2 + Math.floor(r() * 60), 32 + Math.floor(r() * 300)];
      const next = (): Pt => ({
        x: r() < gaps / 4 ? NaN : pts.length,
        y: r() < gaps ? [NaN, Infinity, -Infinity, 0, -1][Math.floor(r() * 5)]! : run % 5 === 0 ? Math.floor(r() * 3) : run % 3 === 0 ? 100 / (pts.length + 1) + r() * 0.01 : (r() - 0.2) * 10,
      });
      for (let step = 0; step < 30; step++) {
        for (let k = r() < 0.7 ? 1 : Math.floor(r() * (r() < 0.2 ? 2000 : 60)); k > 0; k--) pts.push(next());
        if (r() < 0.03) pts.length = Math.floor(pts.length * r());
        const buckets = widths[r() < 0.85 ? 0 : 1]!, log = r() < 0.3, ok = drawn(log), want = downsample(pts, buckets, ok), got = sampleGrown(pts, buckets, log);
        expect(same(got, want), `run ${run}, step ${step}: points`).toBe(true);
        expect(linePath(got, ok, x, y) === line<Pt>().defined(ok).x((p) => x(p.x)).y((p) => y(p.y)).curve(curveLinear)(want), `run ${run}, step ${step}: path`).toBe(true);
        expect(finiteXGrown(pts)).toBe(pts.every((p) => Number.isFinite(p.x)));
      }
    }
  });

  it('writes coordinates as d3 does', () => {
    const r = random(5), d3 = (v: number) => String(Math.round(v * 1000) / 1000), wrong: number[] = [];
    for (let i = 0; i < 50_000; i++) { const v = (r() - 0.4) * 10 ** Math.floor(r() * 14 - 5); if (coordText(v) !== d3(v)) wrong.push(v); }
    for (const v of [0, -0, -0.0004, 0.0005, -1.5, 12, 0.1, 0.01, 0.12, 999.9995, 2147483.647, 2147483.648, -2147483.648, 1e21, NaN, Infinity, -Infinity]) if (coordText(v) !== d3(v)) wrong.push(v);
    expect(wrong).toEqual([]);
  });

  it('samples a series once for every y scale it eases through, and again when it grows, resizes or turns to a log axis', () => {
    const points = Array.from({ length: 5000 }, (_, i) => ({ x: i, y: Math.sin(i / 9) + 1 })), margin = { top: 8, right: 12, bottom: 22, left: 40 }, x = (v: number) => v / 10, scale = (k: number) => (v: number) => v * k;
    for (const grows of [true, false]) {
      const memo = memoPathsOf(), at = (width: number, k: number, log = false, rev = 0) => {
        const series: Series[] = [{ id: 'a', label: 'a', color: 'red', points, rev, grows }], y = scale(k), got = memo(series, 'linear', width, margin, 200, x, y, log);
        expect(got).toEqual(pathsOf([{ ...series[0]!, grows: false }], 'linear', width, margin, 200, x, y, log).map((o) => ({ ...o, s: series[0]! })));
        return got[0]!.sampled;
      };
      const first = at(400, -50);
      expect(at(400, -51)).toBe(first);
      expect(at(500, -51)).not.toBe(first);
      expect(at(500, -51, true)).not.toBe(at(500, -52));
      const before = at(500, -53); points.push({ x: points.length, y: 9 });
      expect(at(500, -53, false, 1)).not.toBe(before);
    }
    const loose: Series[] = [{ id: 'a', label: 'a', color: 'red', points: Array.from({ length: 1000 }, (_, i) => ({ x: i, y: 1 })) }], memo = memoPathsOf();
    memo(loose, 'linear', 300, margin, 200, x, scale(1), false); loose[0]!.points[501] = { x: 501, y: 500 };
    expect(memo(loose, 'linear', 300, margin, 200, x, scale(0.5), false)).toEqual(pathsOf(loose, 'linear', 300, margin, 200, x, scale(0.5), false));
  });
});
