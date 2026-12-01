import { describe, expect, it } from 'vitest';
import type { BenchGeneration, BenchLabelPoint, BenchLoop } from '$lib/api/types';
import { forecastText, labelForecast, labelsLine, loopErrorField, loopStatus, loopSteps, lowerConfidence, mapWithInterval, plusMinus } from './words';

const gen = (generation: number, o: Partial<BenchGeneration> = {}): BenchGeneration => ({
  generation, labels: null, run_id: null, model_id: null, model_name: null, entry_id: null, score: null, map50_95: null, ci95: null, ...o,
});
const LABELS = { threshold: 0.32, images: 1920, labeled_images: 1810, boxes: 8306, excluded: 0, dataset_id: 'ds_1' };
const GRADED = { score: 85.8, map50_95: 0.857, ci95: [0.848, 0.866] as [number, number] };
const teacher = gen(0, { model_id: 'm_t', model_name: 'shapes-teacher-best', entry_id: 'be_0' });
const loop = (phase: BenchLoop['phase'], generations: BenchGeneration[], status: BenchLoop['status'] = 'running') => ({ status, phase, generations });
const states = (l: ReturnType<typeof loop>) => loopSteps(l)?.steps.map((s) => `${s.name}: ${s.state}`);

function makeCurve(rmax: number, b: number, at: number, truths = 10000): BenchLabelPoint[] {
  return Array.from({ length: 101 }, (_, i) => {
    const t = i / 100;
    const recall = rmax * (1 - t) ** b;
    const precision = t >= at ? 0.92 + 0.07 * (t - at) : 0.3 + 0.6 * (t / at);
    const labels = Math.round((truths * recall) / precision);
    return { confidence: t, precision: labels ? precision : null, recall: labels ? recall : 0, labels };
  });
}

describe("a running loop's steps & labels", () => {
  it('walks the real server’s sequence for 2 generations, nothing done before it has happened', () => {
    const g0 = loop('benchmarking', [gen(0, { model_id: 'm_t', model_name: 'shapes-teacher-best' })]);
    expect(states(g0)).toEqual(['Benchmark grades the teacher: now']);
    expect(loopStatus(g0).label).toBe('Benchmarking the teacher');
    expect(states(loop('benchmarking', [teacher]))).toEqual(['Benchmark grades the teacher: now']);
    expect(loopSteps(loop('benchmarking', [teacher]))!.generation).toBe(0);

    const t = { ...teacher, ...GRADED };
    const trained = { labels: LABELS, run_id: 'run_1', model_id: 'm_1', model_name: 'shapes self-training gen 1-best' };
    const g1 = gen(1, { ...trained, entry_id: 'be_1', ...GRADED });

    for (const phase of ['benchmarking', 'labeling'] as const) {
      const l = loop(phase, [t, gen(1)]);
      expect(states(l)).toEqual(['Teacher labels the pool: now', 'Student trains: next', 'Benchmark grades the student: next']);
      expect(loopStatus(l).label).toBe('Labeling for gen 1');
    }
    for (const g of [gen(1, { labels: LABELS }), gen(1, { labels: LABELS, run_id: 'run_1' })]) {
      const l = loop('training', [t, g]);
      expect(states(l)).toEqual(['Teacher labels the pool: done', 'Student trains: now', 'Benchmark grades the student: next']);
      expect(loopStatus(l).label).toBe('Training gen 1');
    }
    for (const g of [gen(1, trained), gen(1, { ...trained, entry_id: 'be_1' })]) {
      const l = loop('benchmarking', [t, g]);
      expect(states(l)).toEqual(['Teacher labels the pool: done', 'Student trains: done', 'Benchmark grades the student: now']);
      expect(loopStatus(l).label).toBe('Benchmarking gen 1');
    }

    expect(loopStatus(loop('labeling', [t, g1, gen(2)])).label).toBe('Labeling for gen 2');
    expect(loopStatus(loop('training', [t, g1, gen(2, { labels: LABELS })])).label).toBe('Training gen 2');
    expect(loopStatus(loop('benchmarking', [t, g1, gen(2, { labels: LABELS, model_id: 'm_2', model_name: 'x' })])).label).toBe('Benchmarking gen 2');
    expect(loopSteps(loop(null, [t, g1], 'done'))).toBeNull();
    expect(loopStatus(loop(null, [t, g1], 'done')).label).toBe('Done');
    expect(loopStatus(loop(null, [t, gen(1)], 'failed')).label).toBe('Failed');
    expect(states(loop('training', [t, gen(1, { labels: LABELS })], 'stopping'))).toEqual(['Teacher labels the pool: done', 'Student trains: now', 'Benchmark grades the student: next']);
    expect(loopStatus({ status: 'running', phase: 'training' }).label).toBe('Training');
  });

  it('formats generation labelsLine and thin flag', () => {
    expect(labelsLine({ threshold: 0.31, images: 1920, labeled_images: 48, boxes: 243, excluded: 12 })).toEqual({
      text: 'kept 243 boxes on 48 of 1,920 pool images from confidence 0.31; 12 left out as benchmark images',
      thin: true,
    });
    expect(labelsLine(LABELS)).toEqual({ text: 'kept 8,306 boxes on 1,810 of 1,920 pool images from confidence 0.32', thin: false });
    expect(labelsLine({ threshold: 0.78, images: 1920, labeled_images: 13, boxes: 14, excluded: 1 })).toEqual({
      text: 'kept 14 boxes on 13 of 1,920 pool images from confidence 0.78; 1 left out as benchmark image',
      thin: true,
    });
    expect(labelsLine({ threshold: 0.5, images: 100, labeled_images: 10, boxes: 1, excluded: 0 }).text).toBe('kept 1 box on 10 of 100 pool images from confidence 0.50');
  });
});

describe("New loop's forecast of the teacher's labels", () => {
  const weak = makeCurve(0.6, 5, 0.78);
  const weakSelf = { threshold: weak.find((p) => (p.precision ?? 0) >= 0.9)!.confidence, readiness: 'not_ready' as const, curve: weak };
  const good = makeCurve(0.75, 1.6, 0.55);
  const goodT = good.find((p) => (p.precision ?? 0) >= 0.9)!;
  const goodSelf = { threshold: goodT.confidence, readiness: 'partial' as const, curve: good };

  it('reads good, starved, and stopping teachers accurately', () => {
    const f = labelForecast(goodSelf, 300, 1920, null);
    expect(f).toMatchObject({ threshold: goodT.confidence, from: 'entry', starved: false, stops: false });
    expect(f.recall).toBeCloseTo(goodT.recall, 9);
    expect(f.images).toBeGreaterThan(1000);
    expect(forecastText(f, 1920)).toMatchObject({ title: null, text: expect.stringContaining(goodT.confidence.toFixed(2)) });

    const fw = labelForecast(weakSelf, 300, 1920, null);
    expect(fw.starved).toBe(true);
    expect(fw.recall).toBeLessThan(0.01);
    const w = forecastText(fw, 1920);
    expect(w.title).not.toBeNull();
    expect(w.text).toMatch(/cover 0\.\d% of all objects/);

    const at = (recall: number) => labelForecast({ threshold: 0.5, readiness: 'partial', curve: [{ confidence: 0.5, precision: 0.92, recall, labels: Math.round(recall * 3000) }] }, 300, 1920, null);
    expect([at(0.09).starved, at(0.1).starved]).toEqual([true, false]);

    const tiny = { threshold: 0.78, readiness: 'not_ready' as const, curve: [{ confidence: 0.78, precision: 1, recall: 0.002, labels: 2 }] };
    const fStop = labelForecast(tiny, 300, 800, null);
    expect(fStop).toMatchObject({ images: 5, stops: true });
    expect(forecastText(fStop, 800).title).not.toBeNull();
    expect(labelForecast(tiny, 300, null, null).stops).toBe(false);
  });

  it('reads lower confidence cost live, guesses none when absent, and proposes lowerConfidence', () => {
    const low = labelForecast(weakSelf, 300, 1920, 0.3);
    expect(low).toMatchObject({ from: 'chosen', starved: false });
    expect(low.precision).toBeCloseTo(weak[30]!.precision!, 9);
    expect(low.recall).toBeCloseTo(weak[30]!.recall, 9);
    expect(forecastText(low, 1920).text).toMatch(/^From 0\.30, /);

    const lower = labelForecast(weakSelf, 300, 1920, 0.1);
    expect(lower.recall).toBeGreaterThan(low.recall);
    expect(lower.precision!).toBeLessThan(low.precision!);

    const never = labelForecast({ threshold: null, readiness: 'not_ready', curve: weak.map((p) => ({ ...p, precision: p.precision === null ? null : Math.min(0.8, p.precision) })) }, 300, 1920, null);
    expect(never).toMatchObject({ from: 'none', threshold: null, starved: true, stops: true });
    expect(JSON.stringify(forecastText(never, 1920))).not.toMatch(/0\.5/);
    expect(labelForecast({ threshold: null, readiness: 'not_ready', curve: weak }, 300, 1920, 0.3)).toMatchObject({ from: 'chosen', threshold: 0.3 });

    const none = labelForecast({ threshold: 0.9, readiness: 'not_ready', curve: [{ confidence: 0.99, precision: null, recall: 0, labels: 0 }] }, 300, 1920, 0.99);
    expect(none.images).toBe(0);
    expect(forecastText(none, 1920).text).toMatch(/^From 0\.99, it keeps no detection there/);

    expect([lowerConfidence(0.78, 0.19), lowerConfidence(0.4, 0.55), lowerConfidence(0.1, null)]).toEqual([0.19, 0.2, 0.05]);
  });
});

describe('loopErrorField & interval formatting', () => {
  it.each<[Parameters<typeof loopErrorField>[0], boolean, string | null]>([
    [{ code: 'invalid_config', message: 'imgsz must be at least 64 for training, got 32' }, false, 'imgsz'],
    [{ code: 'invalid_config', message: 'epochs must be at least 1' }, false, 'epochs'],
    [{ code: 'model_not_found', message: 'No model with id m_x (student.weights).' }, true, 'weights'],
    [{ code: 'model_not_found', message: 'No model with id m_x.' }, false, null],
    [{ code: 'device_not_found', message: 'No device gpu:3 on this machine.' }, false, null],
    [{ code: 'invalid_config', message: 'batch must be at least 1' }, false, null],
  ])('maps error %o -> %s', (err, hasWeights, field) => {
    expect(loopErrorField(err, hasWeights)).toBe(field);
  });

  it('prints "±" only when the interval is symmetric as printed, else the interval', () => {
    expect(plusMinus(0.641, [0.623, 0.659])).toBe('± 0.018');
    expect(mapWithInterval(0.641, [0.623, 0.659])).toBe('mAP50-95 0.641 ± 0.018');
    expect(plusMinus(0.354, [0.337, 0.402])).toBeNull();
    expect(mapWithInterval(0.354, [0.337, 0.402])).toBe('mAP50-95 0.354 (0.337–0.402)');
    expect(mapWithInterval(0.3531, [0.2644, 0.4449])).toBe('mAP50-95 0.353 (0.264–0.445)');
    expect(plusMinus(0.6414, [0.6233, 0.6594])).toBe('± 0.018');
    expect(mapWithInterval(0.5, null)).toBe('mAP50-95 0.500');
  });
});
