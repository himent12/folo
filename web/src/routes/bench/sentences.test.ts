import { describe, expect, it } from 'vitest';
import type { BenchCalibrationBin, BenchLabelPoint, BenchLoop } from '$lib/api/types';
import { catalog } from '$lib/api/mock/benchCatalog';
import { metric } from '$lib/format';
import { bestAsPrinted, diffAsPrinted } from './charts';
import { makeEntryFixture } from './testHelpers';
import {
  axisRaw, calibrationReading, coverageFacts, digitsApart, forecastText, intervalsVerdict,
  labelForecast, loopVerdictText, mapWithInterval, partialWhy, selfLabelReading, share, shareApart,
} from './words';

const numbers = (s: string) => [...s.matchAll(/(\d[\d,]*(?:\.\d+)?)(%?)/g)].map((m) => Number(m[1]!.replace(/,/g, '')) / (m[2] ? 100 : 1));
const pt = (confidence: number, precision: number | null, recall: number, labels: number): BenchLabelPoint => ({ confidence, precision, recall, labels });
const bin = (lo: number, count: number, confidence: number, precision: number): BenchCalibrationBin => ({ lo, hi: lo + 0.1, count, confidence, precision });

describe('printing so the claim is true', () => {
  it('prints numbers apart and never rounds a share under 90% to 90% or a small share to 0%', () => {
    for (const [a, b] of [[0.8661, 0.866], [0.6201, 0.62], [0.5, 0.4999999], [0.1, 0.2]] as const) {
      const d = digitsApart(a, b);
      expect(Math.sign(Number(a.toFixed(d)) - Number(b.toFixed(d)))).toBe(Math.sign(a - b));
    }
    for (let x = 0.85; x < 0.9; x += 0.0007) {
      const t = shareApart(x, 0.9);
      expect(Number(t.replace('%', '')), t).toBeLessThan(90);
    }
    for (const x of [0.0001, 0.0008, 0.004, 0.0099]) expect(share(x)).not.toBe('0%');
    expect(share(0)).toBe('0%');
  });
});

describe('self-labeling & forecast sentences', () => {
  it('hold precision < 90% claims as printed, include label counts, and avoid "0.0 per image"', () => {
    for (let p = 0.5; p < 0.9; p += 0.0013) {
      const s = selfLabelReading({ threshold: null, precision: p, recall: 0, mean_iou: null, labels_per_image: 4, labels: 200, curve: [pt(0, p, 0.5, 200)] }, false);
      expect(Number(/are ([\d.]+)% right, short of/.exec(s)![1]), s).toBeLessThan(90);
      const raw = axisRaw('self_labeling', { self_labeling: { recall: 0, precision: p, threshold: null, labels: 200 } } as never, false)!;
      expect(Number(raw.split('%')[0]), raw).toBeLessThan(90);
    }
    for (const labels of [10, 11, 99, 1363]) {
      for (const lpi of [0.001, 0.04, 0.05, 2.5]) {
        const s = selfLabelReading({ threshold: 0.32, precision: 0.91, recall: 0.0008, mean_iou: 0.8, labels_per_image: lpi, labels, curve: [] }, true);
        expect(s).toContain(`${labels.toLocaleString('en-US')} labels`);
        expect(s).not.toMatch(/0\.0 per image| 0% of all objects/);
      }
    }
  });

  it('agrees with server stopping rules at every confidence and pool size', () => {
    const curve = Array.from({ length: 101 }, (_, i) => {
      const t = i / 100;
      const precision = 0.3 + 0.65 * t;
      const recall = 0.7 * (1 - t) ** 2;
      const labels = Math.round((3000 * recall) / precision);
      return pt(t, labels ? precision : null, labels ? recall : 0, labels);
    });
    for (let c = 0; c <= 1.0001; c += 0.05) {
      for (const pool of [8, 50, 1920]) {
        const f = labelForecast({ threshold: null, readiness: 'not_ready', curve }, 300, pool, Math.round(c * 100) / 100);
        expect(f.stops).toBe(f.images !== null && f.images < 10);
        const w = forecastText(f, pool);
        if (f.stops) expect(w.text).toMatch(/A loop stops when fewer than 10 pool images get a box\./);
        const m = /, ([\d.]+)% of its labels are right/.exec(w.text);
        if (m && /under the 90%/.test(w.text)) expect(Number(m[1])).toBeLessThan(90);
      }
    }
    const none = labelForecast({ threshold: null, readiness: 'not_ready', curve }, 300, 1920, null);
    expect(none).toMatchObject({ threshold: null, stops: true });
    expect(forecastText(none, 1920).text).toMatch(/stops before labeling/);
  });
});

describe('calibration, interval, partial & compare sentences', () => {
  it('calibration: quotes only a well-filled bin matching the tone sign as printed', () => {
    for (const lowGap of [-0.15, -0.05, 0.03, 0.12]) {
      for (const highGap of [-0.3, -0.04, 0.05, 0.4]) {
        for (const highCount of [3, 30, 300]) {
          const bins = [bin(0.1, 800, 0.15, 0.15 - lowGap), bin(0.5, 400, 0.55, 0.55 - (lowGap + highGap) / 2), bin(0.9, highCount, 0.95, Math.max(0, Math.min(1, 0.95 - highGap)))];
          const n = bins.reduce((s, b) => s + b.count, 0);
          const ece = bins.reduce((s, b) => s + (b.count / n) * Math.abs(b.confidence! - b.precision!), 0);
          const r = calibrationReading({ ece, bins });
          const m = /when it says ([\d.]+), it is right (\d+)%/.exec(r.sentence);
          if (!m) continue;
          const [said, right] = [Number(m[1]), Number(m[2]) / 100];
          if (r.tone === 'over') expect(said, r.sentence).toBeGreaterThan(right);
          if (r.tone === 'under') expect(said, r.sentence).toBeLessThan(right);
          if (r.tone === 'close') expect(Math.abs(said - right), r.sentence).toBeLessThanOrEqual(0.06);
          expect(bins.find((b) => b.confidence!.toFixed(2) === m[1])!.count, r.sentence).toBeGreaterThanOrEqual(20);
        }
      }
    }
  });

  it('intervals: loop verdict, symmetric ±, and clear separation match printed digits', () => {
    for (let k = 0; k < 400; k++) {
      const lo = 0.5 + k * 0.0011;
      const hi = lo + 0.02;
      for (const last of [hi + 0.00004, hi + 0.0004, lo - 0.00004, lo - 0.0005]) {
        const verdict = last > hi ? 'improved' : last < lo ? 'regressed' : 'held';
        const t = loopVerdictText({ verdict, generations: [{ generation: 0, map50_95: lo + 0.01, ci95: [lo, hi] }, { generation: 1, map50_95: last, ci95: null }] } as unknown as BenchLoop)!;
        const [g, a, b] = numbers(t.replace(/generation \d+ /, ''));
        if (verdict === 'improved') expect(g!, t).toBeGreaterThan(b!);
        if (verdict === 'regressed') expect(g!, t).toBeLessThan(a!);
      }
    }
    for (let k = 0; k < 300; k++) {
      const m = 0.3 + k * 0.00137;
      const ci: [number, number] = [m - 0.02 - (k % 3) * 0.0004, m + 0.02 + (k % 5) * 0.0003];
      const t = mapWithInterval(m, ci);
      const nums = numbers(t.replace('mAP50-95', ''));
      if (t.includes('±')) expect(Math.round(nums[0]! * 1000) - Math.round(ci[0] * 1000)).toBe(Math.round(ci[1] * 1000) - Math.round(nums[0]! * 1000));
      else expect(t).toContain(`${metric(ci[0])}–${metric(ci[1])}`);
    }
    for (let k = 0; k < 200; k++) {
      const gap = (k - 100) * 0.00003;
      const t = intervalsVerdict([{ name: 'lead', map: 0.7, ci: [0.62 + gap, 0.75] }, { name: 'other', map: 0.55, ci: [0.5, 0.62] }]);
      expect(/clearly ahead/.test(t), `${gap}: ${t}`).toBe(Math.round((0.62 + gap) * 1000) > 620);
    }
  });

  it('names calibration not measured for partial scored entry, and compares best/diff as printed', () => {
    const b = { images: 240, classes: ['koi', 'goldfish', 'frog'], plan: catalog().default_plan };
    const mkAxes = (cal: number | null) => (['accuracy', 'robustness', 'self_labeling', 'calibration', 'localization'] as const).map((axis) => ({ axis, value: axis === 'calibration' ? cal : 0.5, weight: 0.2 }));
    const e = makeEntryFixture({ images: 240, contestant: { kind: 'external' }, score: { total: 50, partial: true, axes: mkAxes(null) } });
    expect(coverageFacts(e, b)).toEqual(['calibration not measured']);
    expect(partialWhy(e, b)).toMatch(/calibration not measured/);
    expect(coverageFacts(makeEntryFixture({ images: 240, contestant: { kind: 'external' }, score: { total: 50, partial: true, axes: mkAxes(0.9) } }), b)).toEqual(['some conditions left out']);

    expect([...bestAsPrinted([0.6801, 0.6804, 0.5], 2)]).toEqual([]);
    expect([...bestAsPrinted([0.69, 0.6804, 0.5], 2)]).toEqual([0]);
    expect([diffAsPrinted(0.6804, 0.6751, 2), diffAsPrinted(0.6851, 0.6749, 2), diffAsPrinted(null, 0.5, 2)]).toEqual(['±0', '+0.02', null]);
    expect([...bestAsPrinted([0.641, 0.606], 3, [[0.62, 0.66], [0.58, 0.63]])]).toEqual([]);
    expect([...bestAsPrinted([0.641, 0.506], 3, [[0.62, 0.66], [0.48, 0.53]])]).toEqual([0]);
    expect([...bestAsPrinted([0.641, 0.506], 3, [[0.62, 0.66], null])]).toEqual([]);
  });
});
