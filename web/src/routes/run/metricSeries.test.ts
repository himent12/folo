// Incremental metric series equivalence (`Smoother`, `StepSeries`, `EpochSeries`, `liveHorizon`) vs full recomputation.
import { describe, expect, it } from 'vitest';
import { AppendLog } from '$lib/api/appendLog';
import { stepsPerEpoch } from '$lib/api/progress';
import type { Epoch, Step } from '$lib/api/types';
import { smooth, type Pt } from '$lib/charts/downsample';
import { countNonPositive, EpochSeries, joinExtents, liveHorizon, Smoother, StepSeries, type StepField } from './metricSeries';

function rng(seed: number) {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = Math.imul(a ^ (a >>> 15), a | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function value(r: () => number, scale: number): number {
  const u = r();
  if (u < 0.004) return NaN;
  if (u < 0.006) return Infinity;
  if (u < 0.01) return 0;
  if (u < 0.012) return -r();
  return r() * scale * (1 + 10 * r() ** 8);
}

const step = (r: () => number, i: number, spe: number): Step =>
  ({ step: i + 1, epoch: Math.floor(i / spe) + 1, loss: { total: value(r, 8), box: value(r, 3), cls: value(r, 2), dfl: value(r, 1.5) }, lr: value(r, 0.01), imgs_per_s: value(r, 400), eta_s: null }) as unknown as Step;

const FIELDS: Record<StepField, (s: Step) => number> = {
  total: (s) => s.loss.total,
  box: (s) => s.loss.box,
  cls: (s) => s.loss.cls,
  dfl: (s) => s.loss.dfl,
  lr: (s) => s.lr,
  ips: (s) => s.imgs_per_s,
};

function full(steps: Step[], runSpe: number, f: StepField, alpha: number): Pt[] {
  const spe = Math.max(1, stepsPerEpoch({ steps_per_epoch: runSpe }, steps));
  return smooth(steps.map((s) => ({ x: s.step / spe, y: FIELDS[f](s) })), alpha);
}

function fullExtent(lists: Pt[][], positive: boolean): [number, number] | null {
  let lo = Infinity;
  let hi = -Infinity;
  for (const pts of lists)
    for (const p of pts) {
      if (!Number.isFinite(p.y) || (positive && p.y <= 0)) continue;
      if (p.y < lo) lo = p.y;
      if (p.y > hi) hi = p.y;
    }
  return Number.isFinite(lo) ? [lo, hi] : null;
}

function same(a: readonly Pt[], b: readonly Pt[]) {
  expect(a.length).toBe(b.length);
  for (let i = 0; i < a.length; i++) {
    if (!Object.is(a[i]!.x, b[i]!.x) || !Object.is(a[i]!.y, b[i]!.y)) throw new Error(`point ${i}: ${a[i]!.x},${a[i]!.y} vs ${b[i]!.x},${b[i]!.y}`);
  }
}

describe('Smoother', () => {
  it('matches smooth() bit for bit across random chunk sizes', () => {
    for (const alpha of [0.6, 0.9, 0.98, 0.999]) {
      const r = rng(Math.round(alpha * 1000));
      const pts: Pt[] = Array.from({ length: 20_000 }, (_, i) => ({ x: i / 7, y: value(r, 5) }));
      const s = new Smoother(alpha);
      for (let n = 0; n < pts.length; ) {
        n = Math.min(pts.length, n + 1 + Math.floor(r() * 40));
        s.sync(pts.slice(0, n));
      }
      same(s.pts, smooth(pts, alpha));
    }
  });
});

describe('StepSeries', () => {
  it('matches full recomputation after every batch of a long live run', () => {
    const r = rng(7);
    const SPE = 37;
    const log = new AppendLog<Step>();
    const series = new StepSeries(log);
    const all: Step[] = [];
    let batches = 0;
    for (let i = 0; i < 12_000; ) {
      const n = 1 + Math.floor(r() * 25);
      for (let k = 0; k < n; k++, i++) {
        const s = step(r, i, SPE);
        all.push(s);
        log.push(s);
      }
      const runSpe = i < 500 ? 0 : SPE;
      series.sync(runSpe);
      if (batches++ % (i < 2000 ? 1 : 40) !== 0) continue;
      for (const alpha of [0, 0.6, 0.98]) {
        for (const f of ['total', 'box', 'cls', 'dfl'] as const) same(series.smoothed(f, alpha).pts, full(all, runSpe, f, alpha));
        const lists = [...(alpha > 0 ? [full(all, runSpe, 'total', 0)] : []), ...(['total', 'box', 'cls', 'dfl'] as const).map((f) => full(all, runSpe, f, alpha))];
        const tracks = [...(alpha > 0 ? [series.raw('total').ext] : []), ...(['total', 'box', 'cls', 'dfl'] as const).map((f) => series.smoothed(f, alpha).ext)];
        for (const positive of [false, true]) expect(joinExtents(tracks, positive)).toEqual(fullExtent(lists, positive));
      }
      same(series.smoothed('ips', 0.9).pts, full(all, runSpe, 'ips', 0.9));
      same(series.raw('lr').pts, full(all, runSpe, 'lr', 0));
      expect(series.lrMax()).toBe(all.reduce((m, s) => (s.lr > m ? s.lr : m), 0));
    }
  });

  it('resets on replace/rewind, updates when spe is learned, and counts non-positive values', () => {
    const r = rng(11);
    const log = new AppendLog<Step>();
    const series = new StepSeries(log);
    let steps = Array.from({ length: 900 }, (_, i) => step(r, i, 50));
    log.replace(steps);
    series.sync(0);
    const rev = series.rev;
    same(series.smoothed('total', 0.98).pts, full(steps, 0, 'total', 0.98));

    steps = steps.filter((s) => s.epoch <= 10);
    log.replace(steps);
    series.sync(0);
    expect(series.rev).toBeGreaterThan(rev);
    same(series.smoothed('total', 0.98).pts, full(steps, 0, 'total', 0.98));

    series.sync(40);
    same(series.smoothed('box', 0.9).pts, full(steps, 40, 'box', 0.9));
    const before = series.rev;
    series.sync(40);
    expect(series.rev).toBe(before);

    log.replace([
      { step: 1, epoch: 1, loss: { total: 0, box: -0.5, cls: 1, dfl: NaN }, lr: 1e-3, imgs_per_s: 10, eta_s: null } as unknown as Step,
      { step: 2, epoch: 1, loss: { total: 1.5, box: 0, cls: 0.5, dfl: 0.2 }, lr: 1e-3, imgs_per_s: 10, eta_s: null } as unknown as Step,
    ]);
    series.sync(10);
    expect(['total', 'box', 'cls', 'dfl'].map((f) => series.raw(f as StepField).ext.nonPos)).toEqual([1, 2, 0, 0]);
    expect(countNonPositive((['total', 'box', 'cls', 'dfl'] as const).map((f) => series.raw(f).ext))).toBe(3);
  });
});

describe('EpochSeries & liveHorizon', () => {
  it('appends epochs, resets on rewind, and steps live horizons cleanly', () => {
    const log = new AppendLog<Epoch>();
    const series = new EpochSeries(log);
    const ep = (n: number) => ({ epoch: n, val: { map50_95: n / 100, map50: n / 50, precision: 0.5, recall: 0.4 } }) as unknown as Epoch;
    for (let n = 1; n <= 30; n++) {
      log.push(ep(n));
      series.sync();
    }
    expect(series.points('map50_95').map((p) => p.x)).toEqual(Array.from({ length: 30 }, (_, i) => i + 1));
    log.replace([ep(1), ep(2)]);
    series.sync();
    expect(series.points('map50').map((p) => p.y)).toEqual([1 / 50, 2 / 50]);

    for (const observed of [0, 0.2, 1, 3.4]) expect(liveHorizon(observed, 5, 'observed')).toEqual([0, 5]);
    expect([1, 5.5, 11, 21, 51, 201].map((o) => liveHorizon(o, 300, 'observed')[1])).toEqual([5, 10, 20, 50, 100, 300]);
    expect(liveHorizon(3, 300, 'full')).toEqual([0, 300]);
  });
});
