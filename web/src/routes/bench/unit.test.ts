// Pure unit tests for bench charts, heat ramp, leaderboard, loops, readings, sentence invariants, words, and error analysis.
import { rampFlip } from '$lib/charts/rampInk';
import { themeIds, themes } from '$lib/design/tokens';
import { describe, expect, it } from 'vitest';
import { catalog } from '$lib/api/mock/benchCatalog';
import { MockApi } from '$lib/api/mock/index';
import type { Bench, BenchAxisScore, BenchCalibrationBin, BenchCatalog, BenchEntry, BenchGeneration, BenchLabelPoint, BenchLoop, BenchResult } from '$lib/api/types';
import { scoreTotal } from '$lib/bench/score';
import { metric } from '$lib/format';
import {
  along, assignSlots, bandEntry, bestAsPrinted, boardOrder, byWorstKept, classRows, compareIds, comparePath,
  compareReason, compareShown, conditionRows, diffAsPrinted, dotDomain, generationDomain, generationPoints,
  heatShare, intervalDomain, intervalScale, keepSelection, labelCurves, labelTradeoff, overlaps,
  ranks, reliabilityPoints, reliabilityStrip, scaleTicks, severityDomain, severityPoints, stale, TICK_GAP, toggleSelection,
} from './charts';
import { diagnoseImage, filterAndSortImages, summarizeGalleryErrors } from './entry/errorExport';
import { makeBox as b, makeEntryFixture, makeEntryImage } from './testHelpers';
import {
  axisPoints, axisRaw, axisWhyNot, calibrationNone, calibrationReading, compareCaveats, contestantFacts, costFacts,
  coverageFacts, digitsApart, entryStatus, forecastText, hintText, intervalsVerdict, labelForecast, labelsLine,
  loopErrorField, loopPlanText, loopStatus, loopSteps, loopVerdictText, lowerConfidence, mapWithInterval,
  noModelHelp, partialWhy, plusMinus, progressFacts, robustnessReading, roundToTotal, selfLabelReading, share,
  shareApart, sharesNote, shortFingerprint, sourceKind, teacherEligibility, unreviewedText,
} from './words';

const pt = (confidence: number, precision: number | null, recall: number, labels: number): BenchLabelPoint => ({ confidence, precision, recall, labels });
const bin = (lo: number, count: number, confidence: number | null, precision: number | null): BenchCalibrationBin => ({ lo, hi: lo + 0.1, count, confidence, precision });
const entry = (o: Partial<BenchEntry> = {}) => makeEntryFixture({ name: 'x', ...o });
const bench4 = { images: 360, classes: ['a', 'b', 'c', 'd'], plan: catalog().default_plan } as unknown as Pick<Bench, 'images' | 'classes' | 'plan'>;

describe('charts, heat ramp, and leaderboard', () => {
  it('builds reliability, label, severity, generation, slot, condition/class rows, dotDomain, and compareShown', async () => {
    const cal = (await new MockApi('normal', 0).benchResult('bn_3c90', 'be_f101')).calibration!;
    const pts = reliabilityPoints(cal), filled = cal.bins.filter((x) => x.count > 0);
    expect(pts.map((p) => [p.x, p.y])).toEqual(filled.map((x) => [x.confidence, x.precision]));
    expect(pts.every((p) => p.x >= 0.1)).toBe(true);
    const most = filled.reduce((a, x) => (x.count > a.count ? x : a));
    expect(Math.max(...pts.map((p) => p.r!))).toBe(pts[filled.indexOf(most)]!.r);
    expect(reliabilityStrip(cal).map((s) => s.v)).toEqual(cal.bins.slice(1).map((x) => x.count));
    expect(reliabilityPoints({ bins: [bin(0.1, 3, 0.15, 0.9), bin(0.5, 600, 0.55, 0.5)] }).map((p) => p.hollow)).toEqual([true, false]);

    const curve = [pt(0, 0.6, 0.8, 100), pt(0.5, 0.92, 0.5, 40), pt(1, null, 0, 0)];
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
    expect([fit.domain[0] <= 0.752, fit.domain[1] >= 0.854, fit.domain[0] > 0]).toEqual([true, true, true]);

    const a = assignSlots(['x', 'y', 'z'], {});
    expect([a, assignSlots(['x', 'z'], a), assignSlots(['x', 'z', 'w'], { x: 0, z: 2 })]).toEqual([{ x: 0, y: 1, z: 2 }, { x: 0, z: 2 }, { x: 0, z: 2, w: 1 }]);
    const condRes = (conds: [string, number][]) => ({ robustness: { retention: 0, conditions: conds.map(([condition, retention]) => ({ condition, retention, weight: 1, points: [] })) } }) as unknown as BenchResult;
    expect(conditionRows(['low_light', 'haze', 'jpeg'], [condRes([['low_light', 0.8], ['haze', 0.7]]), condRes([['haze', 0.6]]), undefined])).toEqual([{ key: 'low_light', values: [0.8, null, null] }, { key: 'haze', values: [0.7, 0.6, null] }]);
    const clsRes = (aps: number[]) => ({ accuracy: { per_class: aps.map((map50_95, k) => ({ class: k, truths: 10 + k, map50: 0, map50_95 })) } }) as unknown as BenchResult;
    const rows = classRows(['bolt', 'nut', 'pin'], [605, 410, 77], [clsRes([0.8, 0.3, 0.6]), clsRes([0.7, 0.1, 0.65])]);
    expect(rows.map((r) => r.name)).toEqual(['nut', 'pin', 'bolt']);
    expect(rows[0]).toMatchObject({ truths: 410, graded: [11, 11], values: [0.3, 0.1] });
    expect([dotDomain([0.62, 0.95, 0.88]), dotDomain([0.1, 0.9]), dotDomain([0.9, 0.91]), dotDomain([null])]).toEqual([[0.6, 1], [0, 0.95], [0.75, 0.95], [0, 1]]);
    const mkE = (id: string, status: BenchEntry['status']) => ({ id, status, score: status === 'done' ? { total: 1, partial: false, axes: [] } : null }) as BenchEntry;
    const shown = compareShown(['a', 'b', 'nope'], [mkE('a', 'done'), mkE('b', 'running')]);
    expect([shown.shown.map((x) => x.id), shown.missing]).toEqual([['a'], ['b', 'nope']]);
  });

  it.each(themeIds)('robustness heat ramp keeps >= 4.5:1 contrast and monotonic intensity (%s)', (id) => {
    const { mode: theme, color } = themes[id];
    const rgb = (h: string) => [1, 3, 5].map((i) => parseInt(h.slice(i, i + 2), 16) / 255);
    const lin = (c: number) => (c <= 0.04045 ? c / 12.92 : ((c + 0.055) / 1.055) ** 2.4);
    const gam = (c: number) => (c <= 0.0031308 ? 12.92 * c : 1.055 * c ** (1 / 2.4) - 0.055);
    const toOklab = (c: number[]) => {
      const [r, g, b0] = c.map(lin) as [number, number, number];
      const l = Math.cbrt(0.4122214708 * r + 0.5363325363 * g + 0.0514459929 * b0), m = Math.cbrt(0.2119034982 * r + 0.6806995451 * g + 0.1073969566 * b0), s = Math.cbrt(0.0883024619 * r + 0.2817188376 * g + 0.6299787005 * b0);
      return [0.2104542553 * l + 0.793617785 * m - 0.0040720468 * s, 1.9779984951 * l - 2.428592205 * m + 0.4505937099 * s, 0.0259040371 * l + 0.7827717662 * m - 0.808675766 * s];
    };
    const fromOklab = ([L, a, b0]: number[]) => {
      const l = (L! + 0.3963377774 * a! + 0.2158037573 * b0!) ** 3, m = (L! - 0.1055613458 * a! - 0.0638541728 * b0!) ** 3, s = (L! - 0.0894841775 * a! - 1.291485548 * b0!) ** 3;
      return [4.0767416621 * l - 3.3077115913 * m + 0.2309699292 * s, -1.2684380046 * l + 2.6097574011 * m - 0.3413193965 * s, -0.0041960863 * l - 0.7034186147 * m + 1.707614701 * s].map((x) => Math.min(1, Math.max(0, gam(x))));
    };
    const lum = (c: number[]) => { const [r, g, b0] = c.map(lin) as [number, number, number]; return 0.2126 * r + 0.7152 * g + 0.0722 * b0; };
    const contrast = (a: number[], b0: number[]) => (Math.max(lum(a), lum(b0)) + 0.05) / (Math.min(lum(a), lum(b0)) + 0.05);
    const ink = toOklab(rgb(color.text.primary)), panel = rgb(color.bg.panel), base = toOklab(panel);
    const cell = (kept: number) => { const t = heatShare(kept, theme); return fromOklab(ink.map((x, k) => x * t + base[k]! * (1 - t))); };
    const [lo, hi] = theme === 'dark' ? [[1, 1, 1], [0, 0, 0]] : [[0, 0, 0], [1, 1, 1]];
    const cutoff = rampFlip(themes[id]);
    let worst = Infinity;
    for (let i = 0; i <= 1000; i++) worst = Math.min(worst, contrast(heatShare(i / 1000, theme) > cutoff ? hi! : lo!, cell(i / 1000)));
    expect(worst).toBeGreaterThanOrEqual(4.5);
    expect(heatShare(1, theme)).toBe(0);
    expect(heatShare(0.9, theme)).toBeGreaterThan(heatShare(0.97, theme));
    expect(heatShare(0.5, theme)).toBeGreaterThan(heatShare(0.9, theme));
    expect(heatShare(0.3, theme)).toBe(heatShare(0.1, theme));
    expect(contrast(cell(0.95), panel)).toBeGreaterThanOrEqual(1.15);
  });

  it('ranks entries, tracks compare selection, and computes interval domains, scales, and ticks', () => {
    const e = (id: string, total: number | null, status: BenchEntry['status'] = total === null ? 'running' : 'done', partial = false, created = '2026-11-01T00:00:00Z') =>
      ({ id, status, created, score: total === null ? null : { total, partial, axes: [] } }) as unknown as BenchEntry;
    expect([...ranks([e('a', 70), e('b', 60), e('c', 60), e('d', 50), e('x', null), e('f', null, 'failed')]).entries()]).toEqual([['a', 1], ['b', 2], ['c', 2], ['d', 4]]);
    const board = [e('agent', 80, 'done', true, '2026-11-02T00:00:00Z'), e('m1', 60, 'done', false, '2026-11-03T00:00:00Z'), e('m2', 60.02, 'done', false, '2026-11-01T00:00:00Z'), e('ext', 60, 'done', true), e('run', null)];
    expect([...ranks(board).entries()]).toEqual([['m2', 1], ['m1', 1], ['agent', 3], ['ext', 4]]);
    expect([bandEntry(board)?.id, bandEntry([e('agent', 80, 'done', true), e('ext', 60, 'done', true)])?.id, bandEntry([e('run', null)])]).toEqual(['m2', 'agent', undefined]);

    const fp = (x: BenchEntry, f: string) => ({ ...x, fingerprint: f }) as BenchEntry;
    const versioned = [fp(e('old-hi', 90, 'done', false, '2026-10-01T00:00:00Z'), 'old'), fp(e('m1', 70), 'now'), fp(e('agent', 80, 'done', true), 'now'), fp(e('old-lo', 40), 'old'), fp(e('run', null), 'now')];
    expect(boardOrder(versioned, 'now').map((x) => x.id)).toEqual(['m1', 'agent', 'old-hi', 'old-lo', 'run']);
    const cur = versioned.filter((x) => !stale(x, 'now'));
    expect([bandEntry(cur)?.id, [...ranks(cur).keys()], stale(versioned[0]!, 'now'), stale(versioned[1]!, 'now')]).toEqual(['m1', ['m1', 'agent'], true, false]);

    const selBoard = [e('a', 70), e('b', 60), e('c', 55), e('d', 50), e('g', 40), e('x', null)];
    let s: string[] = [];
    for (const id of ['a', 'x', 'b', 'c', 'd', 'g']) s = toggleSelection(s, id, selBoard);
    expect([s, toggleSelection(s, 'b', selBoard), keepSelection(['a', 'gone', 'x'], selBoard)]).toEqual([['a', 'b', 'c', 'd'], ['a', 'c', 'd'], ['a']]);
    expect(comparePath('bn_1', ['c', 'a'], selBoard)).toBe('/benchmarks/bn_1/compare?entries=a,c');
    expect(compareIds(new URLSearchParams('entries=a,%20c,,d'))).toEqual(['a', 'c', 'd']);
    expect([Boolean(compareReason(0)), Boolean(compareReason(1)), compareReason(2), compareReason(4)]).toEqual([true, true, null, null]);

    expect([intervalDomain([]), intervalDomain([[0.56, 0.62], [0.6, 0.67]]), intervalDomain([[0.601, 0.62]]), intervalDomain([[0, 0.03]]), intervalDomain([[0.97, 0.995]])]).toEqual([null, [0.55, 0.7], [0.55, 0.65], [0, 0.1], [0.9, 1]]);
    expect(along([0.5, 0.7], 0.6)).toBeCloseTo(0.5, 9);
    expect([along([0.5, 0.7], 0.9), along([0.5, 0.7], 0.1), overlaps([0.56, 0.62], [0.6, 0.67]), overlaps([0.3, 0.48], [0.6, 0.67])]).toEqual([1, 0, true, false]);

    const rows = [{ id: 'a', ci: [0.62, 0.66] as [number, number] }, { id: 'b', ci: [0.58, 0.63] as [number, number] }, { id: 'c', ci: [0.53, 0.57] as [number, number] }, { id: 'd', ci: [0.14, 0.17] as [number, number] }, { id: 'e', ci: null }];
    const sc = intervalScale(rows)!;
    expect([[...sc.below], sc.domain, intervalScale(rows.slice(0, 2))!.domain, intervalScale([{ id: 'x', ci: null }])]).toEqual([['d'], [0.5, 0.7], [0.55, 0.7], null]);
    expect([scaleTicks([0.55, 0.7]), scaleTicks([0.35, 0.7]), scaleTicks([0, 0.1]), scaleTicks([0.9, 1])]).toEqual([[0.55, 0.6, 0.65, 0.7], [0.4, 0.5, 0.6, 0.7], [0, 0.05, 0.1], [0.9, 0.95, 1]]);

    const { domain, below } = intervalScale([{ id: 'long', ci: [0.337, 0.402] }, { id: 'coco', ci: [0.341, 0.404] }, { id: 'agent', ci: [0.264, 0.445] }])!;
    expect([below.size, domain, scaleTicks(domain, 148), scaleTicks(domain, 108), scaleTicks(domain, 400), scaleTicks(domain, 30)]).toEqual([0, [0.25, 0.5], [0.3, 0.4, 0.5], [0.3, 0.4, 0.5], [0.25, 0.3, 0.35, 0.4, 0.45, 0.5], [0.25]]);
    for (let w = 40; w <= 600; w += 4) {
      const t = scaleTicks(domain, w);
      expect(t.length, `${w} px`).toBeGreaterThanOrEqual(1);
      if (t.length > 1) expect(Math.min(...t.slice(1).map((x, i) => ((x - t[i]!) / (domain[1] - domain[0])) * w))).toBeGreaterThanOrEqual(TICK_GAP - 1e-9);
      expect(new Set(t.slice(1).map((x, i) => (x - t[i]!).toFixed(2))).size).toBeLessThanOrEqual(1);
      for (const x of t) expect(x >= domain[0] && x <= domain[1]).toBe(true);
    }
  });
});

describe('loops, forecasts, and error mapping', () => {
  const gen = (generation: number, o: Partial<BenchGeneration> = {}): BenchGeneration => ({ generation, labels: null, run_id: null, model_id: null, model_name: null, entry_id: null, score: null, map50_95: null, ci95: null, ...o });
  const LABELS = { threshold: 0.32, images: 1920, labeled_images: 1810, boxes: 8306, excluded: 0, dataset_id: 'ds_1' };
  const GRADED = { score: 85.8, map50_95: 0.857, ci95: [0.848, 0.866] as [number, number] };
  const teacher = gen(0, { model_id: 'm_t', model_name: 'shapes-teacher-best', entry_id: 'be_0' });
  const loop = (phase: BenchLoop['phase'], generations: BenchGeneration[], status: BenchLoop['status'] = 'running') => ({ status, phase, generations });
  const states = (l: ReturnType<typeof loop>) => loopSteps(l)?.steps.map((s) => `${s.name}: ${s.state}`);
  const makeCurve = (rmax: number, exp: number, at: number, truths = 10000): BenchLabelPoint[] => Array.from({ length: 101 }, (_, i) => {
    const t = i / 100, recall = rmax * (1 - t) ** exp, precision = t >= at ? 0.92 + 0.07 * (t - at) : 0.3 + 0.6 * (t / at), labels = Math.round((truths * recall) / precision);
    return pt(t, labels ? precision : null, labels ? recall : 0, labels);
  });

  it('walks generation steps, statuses, labelsLine, forecasts, and interval formatting', () => {
    const g0 = loop('benchmarking', [gen(0, { model_id: 'm_t', model_name: 'shapes-teacher-best' })]);
    expect([states(g0), loopStatus(g0).label, states(loop('benchmarking', [teacher])), loopSteps(loop('benchmarking', [teacher]))!.generation]).toEqual([['Benchmark grades the teacher: now'], 'Benchmarking the teacher', ['Benchmark grades the teacher: now'], 0]);
    const t = { ...teacher, ...GRADED }, trained = { labels: LABELS, run_id: 'run_1', model_id: 'm_1', model_name: 'shapes self-training gen 1-best' }, g1 = gen(1, { ...trained, entry_id: 'be_1', ...GRADED });
    for (const phase of ['benchmarking', 'labeling'] as const) {
      const l = loop(phase, [t, gen(1)]);
      expect([states(l), loopStatus(l).label]).toEqual([['Teacher labels the pool: now', 'Student trains: next', 'Benchmark grades the student: next'], 'Labeling for gen 1']);
    }
    for (const g of [gen(1, { labels: LABELS }), gen(1, { labels: LABELS, run_id: 'run_1' })]) {
      const l = loop('training', [t, g]);
      expect([states(l), loopStatus(l).label]).toEqual([['Teacher labels the pool: done', 'Student trains: now', 'Benchmark grades the student: next'], 'Training gen 1']);
    }
    for (const g of [gen(1, trained), gen(1, { ...trained, entry_id: 'be_1' })]) {
      const l = loop('benchmarking', [t, g]);
      expect([states(l), loopStatus(l).label]).toEqual([['Teacher labels the pool: done', 'Student trains: done', 'Benchmark grades the student: now'], 'Benchmarking gen 1']);
    }
    expect([
      loopStatus(loop('labeling', [t, g1, gen(2)])).label, loopStatus(loop('training', [t, g1, gen(2, { labels: LABELS })])).label,
      loopStatus(loop('benchmarking', [t, g1, gen(2, { labels: LABELS, model_id: 'm_2', model_name: 'x' })])).label,
      loopSteps(loop(null, [t, g1], 'done')), loopStatus(loop(null, [t, g1], 'done')).label, loopStatus(loop(null, [t, gen(1)], 'failed')).label,
      states(loop('training', [t, gen(1, { labels: LABELS })], 'stopping')), loopStatus({ status: 'running', phase: 'training' }).label,
    ]).toEqual(['Labeling for gen 2', 'Training gen 2', 'Benchmarking gen 2', null, 'Done', 'Failed', ['Teacher labels the pool: done', 'Student trains: now', 'Benchmark grades the student: next'], 'Training']);

    expect(labelsLine({ threshold: 0.31, images: 1920, labeled_images: 48, boxes: 243, excluded: 12 })).toEqual({ text: 'kept 243 boxes on 48 of 1,920 pool images from confidence 0.31; 12 left out as benchmark images', thin: true });
    expect(labelsLine(LABELS)).toEqual({ text: 'kept 8,306 boxes on 1,810 of 1,920 pool images from confidence 0.32', thin: false });
    expect(labelsLine({ threshold: 0.78, images: 1920, labeled_images: 13, boxes: 14, excluded: 1 })).toEqual({ text: 'kept 14 boxes on 13 of 1,920 pool images from confidence 0.78; 1 left out as benchmark image', thin: true });
    expect(labelsLine({ threshold: 0.5, images: 100, labeled_images: 10, boxes: 1, excluded: 0 }).text).toBe('kept 1 box on 10 of 100 pool images from confidence 0.50');

    const weak = makeCurve(0.6, 5, 0.78), weakSelf = { threshold: weak.find((p) => (p.precision ?? 0) >= 0.9)!.confidence, readiness: 'not_ready' as const, curve: weak };
    const good = makeCurve(0.75, 1.6, 0.55), goodT = good.find((p) => (p.precision ?? 0) >= 0.9)!, goodSelf = { threshold: goodT.confidence, readiness: 'partial' as const, curve: good };
    const f = labelForecast(goodSelf, 300, 1920, null);
    expect(f).toMatchObject({ threshold: goodT.confidence, from: 'entry', starved: false, stops: false });
    expect(f.recall).toBeCloseTo(goodT.recall, 9);
    expect(f.images).toBeGreaterThan(1000);
    expect(forecastText(f, 1920)).toMatchObject({ title: null, text: expect.stringContaining(goodT.confidence.toFixed(2)) });

    const fw = labelForecast(weakSelf, 300, 1920, null), w = forecastText(fw, 1920);
    expect([fw.starved, fw.recall < 0.01, w.title !== null]).toEqual([true, true, true]);
    expect(w.text).toMatch(/cover 0\.\d% of all objects/);
    const atR = (recall: number) => labelForecast({ threshold: 0.5, readiness: 'partial', curve: [pt(0.5, 0.92, recall, Math.round(recall * 3000))] }, 300, 1920, null);
    expect([atR(0.09).starved, atR(0.1).starved]).toEqual([true, false]);
    const tiny = { threshold: 0.78, readiness: 'not_ready' as const, curve: [pt(0.78, 1, 0.002, 2)] };
    expect(labelForecast(tiny, 300, 800, null)).toMatchObject({ images: 5, stops: true });
    expect(forecastText(labelForecast(tiny, 300, 800, null), 800).title).not.toBeNull();
    expect(labelForecast(tiny, 300, null, null).stops).toBe(false);

    const low = labelForecast(weakSelf, 300, 1920, 0.3), lower = labelForecast(weakSelf, 300, 1920, 0.1);
    expect(low).toMatchObject({ from: 'chosen', starved: false });
    expect([low.precision, low.recall]).toEqual([weak[30]!.precision, weak[30]!.recall]);
    expect(forecastText(low, 1920).text).toMatch(/^From 0\.30, /);
    expect([lower.recall > low.recall, lower.precision! < low.precision!]).toEqual([true, true]);
    const never = labelForecast({ threshold: null, readiness: 'not_ready', curve: weak.map((p) => ({ ...p, precision: p.precision === null ? null : Math.min(0.8, p.precision) })) }, 300, 1920, null);
    expect(never).toMatchObject({ from: 'none', threshold: null, starved: true, stops: true });
    expect(JSON.stringify(forecastText(never, 1920))).not.toMatch(/0\.5/);
    expect(labelForecast({ threshold: null, readiness: 'not_ready', curve: weak }, 300, 1920, 0.3)).toMatchObject({ from: 'chosen', threshold: 0.3 });
    const none = labelForecast({ threshold: 0.9, readiness: 'not_ready', curve: [pt(0.99, null, 0, 0)] }, 300, 1920, 0.99);
    expect([none.images, /^From 0\.99, it keeps no detection there/.test(forecastText(none, 1920).text)]).toEqual([0, true]);
    expect([lowerConfidence(0.78, 0.19), lowerConfidence(0.4, 0.55), lowerConfidence(0.1, null)]).toEqual([0.19, 0.2, 0.05]);

    expect([plusMinus(0.641, [0.623, 0.659]), mapWithInterval(0.641, [0.623, 0.659]), plusMinus(0.354, [0.337, 0.402]), mapWithInterval(0.354, [0.337, 0.402]), mapWithInterval(0.3531, [0.2644, 0.4449]), plusMinus(0.6414, [0.6233, 0.6594]), mapWithInterval(0.5, null)]).toEqual([
      '± 0.018', 'mAP50-95 0.641 ± 0.018', null, 'mAP50-95 0.354 (0.337–0.402)', 'mAP50-95 0.353 (0.264–0.445)', '± 0.018', 'mAP50-95 0.500',
    ]);
  });

  it.each<[Parameters<typeof loopErrorField>[0], boolean, string | null]>([
    [{ code: 'invalid_config', message: 'imgsz must be at least 64 for training, got 32' }, false, 'imgsz'],
    [{ code: 'invalid_config', message: 'epochs must be at least 1' }, false, 'epochs'],
    [{ code: 'model_not_found', message: 'No model with id m_x (student.weights).' }, true, 'weights'],
    [{ code: 'model_not_found', message: 'No model with id m_x.' }, false, null],
    [{ code: 'device_not_found', message: 'No device gpu:3 on this machine.' }, false, null],
    [{ code: 'invalid_config', message: 'batch must be at least 1' }, false, null],
  ])('loopErrorField(%o)', (err, hasWeights, field) => expect(loopErrorField(err, hasWeights)).toBe(field));
});

describe('readings, sentence printing invariants, and words', () => {
  const axes = (v: (number | null)[]): BenchAxisScore[] => (['accuracy', 'robustness', 'self_labeling', 'calibration', 'localization'] as const).map((axis, i) => ({ axis, value: v[i] ?? null, weight: [0.35, 0.25, 0.2, 0.1, 0.1][i]! }));
  const quoted = (s: string) => /when it says ([\d.]+), it is right (\d+)%/.exec(s)?.slice(1).join(' → ') ?? null;
  const numbers = (s: string) => [...s.matchAll(/(\d[\d,]*(?:\.\d+)?)(%?)/g)].map((m) => Number(m[1]!.replace(/,/g, '')) / (m[2] ? 100 : 1));

  it('computes axis points, raw summaries, unmeasured reasons, selfLabel/robustness/compare/loop readings', () => {
    for (const a of [axes([0.64, 0.83, 0.58, 0.94, 0.62]), axes([0.39, null, 0.6, null, 0.4])]) expect(Object.values(axisPoints(a)).reduce<number>((s, x) => s + (x ?? 0), 0)).toBeCloseTo(scoreTotal(a), 6);
    expect(axisPoints(axes([0.39, null, 0.6, null, 0.4])).robustness).toBeNull();
    expect(roundToTotal([22.44, 20.74, 11.64, 9.44, 7.64], 71.9).reduce<number>((s, v) => s + (v ?? 0), 0)).toBeCloseTo(71.9, 6);
    expect(roundToTotal([10.05, null, 9.95], 20)).toEqual([10.1, null, 9.9]);
    expect(sharesNote(axes([0.6, 0.8, 0.5, 0.9, 0.6]))).toBeNull();
    expect(sharesNote(axes([0.6, 0.8, 0.5, null, 0.6]))).toMatch(/^Calibration was not measured: .* over 90%/);
    expect(sharesNote(axes([0.6, null, 0.5, null, 0.6]))).toMatch(/^Robustness and Calibration were not measured: .* over 65%/);

    const r = { accuracy: { map50_95: 0.641, ci95: [0.623, 0.659] }, robustness: { retention: 0.832, conditions: [] }, calibration: { ece: 0.061, detections: 10, bins: [] }, localization: { mean_iou: 0.84, matches: 10, histogram: [] }, self_labeling: { recall: 0.58, precision: 0.91, threshold: 0.62, labels: 1363 } } as unknown as BenchResult;
    for (const [axis, pat] of [['accuracy', /0\.641 ± 0\.018/], ['robustness', /83%/], ['self_labeling', /58%.*1,363 labels/], ['calibration', /0\.06/], ['localization', /0\.84/]] as const) expect(axisRaw(axis, r, true)).toMatch(pat);
    const none = { ...r, robustness: null, calibration: null, self_labeling: { recall: 0, precision: 0.84, threshold: null, labels: 105 } } as unknown as BenchResult;
    expect(axisRaw('robustness', none, false)).toBeNull();
    expect(axisRaw('self_labeling', none, false)).toMatch(/^84% .*under 90%/);
    expect(axisRaw('self_labeling', { ...none, self_labeling: { ...none.self_labeling, precision: 0.896 } }, false)).toMatch(/^89\.6% /);
    expect(axisRaw('self_labeling', { ...none, self_labeling: { ...none.self_labeling, precision: 1, labels: 6 } }, false)).toMatch(/too few/);

    const plan = catalog().default_plan, agent = { conditions: false, scored: false, contestant: { kind: 'agent' } } as BenchEntry;
    expect(axisWhyNot('robustness', agent, { plan })).not.toBe(axisWhyNot('robustness', agent, { plan: { conditions: [] } }));
    expect(axisWhyNot('calibration', agent, { plan })).not.toBe(axisWhyNot('calibration', { ...agent, contestant: { kind: 'external' } }, { plan }));
    expect(axisWhyNot('accuracy', agent, { plan })).toBeNull();

    expect(selfLabelReading({ threshold: 0.32, precision: 0.904, recall: 0.94, mean_iou: 0.84, labels_per_image: 4.54, labels: 1363, curve: [] }, true)).toMatch(/^From confidence 0\.32 up: 1,363 labels \(4\.5 per image\), 90% right, 94% of all objects/);
    const noThr = selfLabelReading({ threshold: null, precision: 0.62, recall: 0, mean_iou: 0.8, labels_per_image: 2.5, labels: 900, curve: [pt(0, 0.62, 0.8, 900), pt(0.5, 0.86, 0.4, 300), pt(0.78, 1, 0.0008, 1), pt(0.9, null, 0, 0)] }, true);
    expect(noThr).toMatch(/86% right, from 0\.50 up \(300 labels\).*From 0\.78 up its 1 label is 100% right, too few.*900 detections \(2\.5 per image\), 62% right\.$/);
    const weak = selfLabelReading({ threshold: null, precision: 0.016, recall: 0, mean_iou: 0.71, labels_per_image: 248.6, labels: 74593, curve: [pt(0, 0.016, 0.52, 74593), pt(0.5, 0.31, 0.05, 900), pt(0.78, 1, 0.0008, 1)] }, true);
    expect(weak).toMatch(/74,593 detections \(248\.6 per image\), 1\.6% right\.$/);
    expect(weak).not.toMatch(/248\.6 labels/);
    expect(selfLabelReading({ threshold: null, precision: 0.93, recall: 0.61, mean_iou: 0.81, labels_per_image: 4, labels: 200, curve: [pt(0, 0.93, 0.61, 200)] }, false)).toMatch(/200 labels \(4\.0 per image\) are 93% right and cover 61% of all objects/);
    expect(selfLabelReading({ threshold: null, precision: 0.84, recall: 0, mean_iou: null, labels_per_image: 4, labels: 200, curve: [pt(0, 0.84, 0.66, 200)] }, false)).toMatch(/are 84% right, short of the 90%/);
    expect(selfLabelReading({ threshold: null, precision: 1, recall: 0, mean_iou: 0.9, labels_per_image: 0.02, labels: 6, curve: [pt(0, 1, 0.01, 6)] }, false)).toMatch(/6 labels \(under 0\.1 per image\) are 100% right: too few/);

    const names: Record<string, string> = { distance: 'Distance', color_cast: 'Colour cast', haze: 'Haze' };
    expect(robustnessReading([{ condition: 'haze', retention: 0.8, points: [{ severity: 1, retention: 0.95 }, { severity: 5, retention: 0.62 }] }, { condition: 'distance', retention: 0.6, points: [{ severity: 1, retention: 0.9 }, { severity: 5, retention: 0.41 }] }, { condition: 'color_cast', retention: 0.97, points: [{ severity: 3, retention: 0.97 }] }], (id) => names[id] ?? id)).toMatch(/^Hardest: Distance, 41% kept at severity 5\. Easiest: Colour cast, 97% /);
    expect(robustnessReading([], (id) => id)).toBe('');

    const [ia, ib, ic] = [{ name: 'a', map: 0.64, ci: [0.62, 0.66] as [number, number] }, { name: 'b', map: 0.63, ci: [0.61, 0.65] as [number, number] }, { name: 'c', map: 0.4, ci: [0.35, 0.45] as [number, number] }];
    const apart = (t: string) => /clearly (ahead|below)/.test(t) && !/not clearly/.test(t);
    expect([apart(intervalsVerdict([ia, ib])), apart(intervalsVerdict([{ name: 'p', map: 0.7, ci: [0.6204, 0.72] }, { name: 'q', map: 0.5, ci: [0.45, 0.6201] }])), intervalsVerdict([ia])]).toEqual([false, false, '']);
    expect(intervalsVerdict([ic, ia])).toMatch(/^a is clearly ahead/);
    expect(intervalsVerdict([ia, ib, ic])).toMatch(/^a has the highest comparable mAP50-95\. b overlaps .*c is clearly below/);
    expect(intervalsVerdict([ia, ib, { ...ia, name: 'd' }])).toMatch(/none is clearly different/);

    const caveats = compareCaveats([entry({ id: 'x', name: 'Claude', images: 48, conditions: false, scored: false, conditions_run: 0 }), entry({ id: 'y', name: 'mini', conditions_run: 12, missing_classes: ['c', 'd'] }), entry({ id: 'z', name: 'ext', conditions_run: 4 })], bench4).map((x) => x.text);
    expect(caveats).toHaveLength(5);
    expect([/^Claude ran 48 of 360 images/.test(caveats[0]!), /^mini knows 2 of 4 classes/.test(caveats[3]!), /^ext ran 4 of 12 conditions/.test(caveats[4]!)]).toEqual([true, true, true]);
    expect(compareCaveats([entry({ id: 'e' }), entry({ id: 'f' })], bench4)).toEqual([]);

    const gens = [{ generation: 0, map50_95: 0.794, ci95: [0.752, 0.831] }, { generation: 3, map50_95: 0.857, ci95: [0.824, 0.89] }] as BenchLoop['generations'];
    expect(loopVerdictText({ verdict: 'improved', generations: gens })).toMatch(/generation 3 \(0\.857\) is above .* \(0\.752–0\.831\)/);
    expect(loopVerdictText({ verdict: 'held', generations: [gens[0]!, { ...gens[1]!, generation: 1, map50_95: 0.8 }] })).toMatch(/generation 1 \(0\.800\) is inside/);
    expect(loopVerdictText({ verdict: null, generations: gens })).toBeNull();
    expect(loopVerdictText({ verdict: 'improved', generations: [{ generation: 0, map50_95: 0.857, ci95: [0.8476, 0.866] }, { generation: 2, map50_95: 0.8661, ci95: [0.85, 0.88] }] as BenchLoop['generations'] })).toMatch(/\(0\.8661\) is above .* \(0\.8476–0\.8660\)/);
    expect(loopPlanText({ generations: 3, epochs: 30, poolImages: 4200, teacherEntry: false })).toBe('3 generations: 3 training runs of 30 epochs on up to 4,200 images, 4 benchmark entries');
    expect(loopPlanText({ generations: 1, epochs: 1, poolImages: null, teacherEntry: true })).toBe('1 generation: 1 training run of 1 epoch, 1 benchmark entry');

    const bCls = { classes: ['bolt', 'nut', 'washer'] };
    expect(teacherEligibility({ classes: ['Bolt', 'nut', 'washer'] }, bCls)).toEqual({ ok: true });
    for (const classes of [['nut', 'bolt', 'washer'], ['bolt', 'nut'], ['bolt', 'nut', 'washer', 'pin'], ['cat']]) expect(teacherEligibility({ classes }, bCls)).toMatchObject({ ok: false, why: expect.any(String) });
    expect(teacherEligibility({ classes: ['bolt', 'nut'] }, bCls)).toMatchObject({ why: expect.stringMatching(/2 of these 3/) });
  });

  it.each<[string, number, BenchCalibrationBin[], string, string | null]>([
    ['overconfident at worst full bin', 0.09, [bin(0, 0, null, null), bin(0.5, 400, 0.55, 0.5), bin(0.9, 300, 0.94, 0.78), bin(0.1, 3, 0.15, 0.9)], 'over', '0.94 → 78'],
    ['underconfident', 0.08, [bin(0.3, 500, 0.35, 0.52), bin(0.6, 200, 0.65, 0.7)], 'under', '0.35 → 52'],
    ['close to diagonal', 0.02, [bin(0.5, 300, 0.55, 0.54), bin(0.9, 300, 0.95, 0.93)], 'close', '0.55 → 54'],
    ['underconfident ignores thin overconfident top', 0.09, [bin(0.1, 900, 0.15, 0.24), bin(0.2, 600, 0.25, 0.33), bin(0.9, 12, 0.95, 0.4)], 'under', '0.15 → 24'],
    ['overconfident ignores thin underconfident top', 0.05, [bin(0.1, 1000, 0.15, 0.1), bin(0.9, 10, 0.95, 0.99)], 'over', '0.15 → 10'],
    ['thin bins quote none', 0.05, [bin(0.1, 10, 0.15, 0.1), bin(0.5, 10, 0.55, 0.5)], 'over', null],
  ])('calibrationReading: %s', (_label, ece, bins, tone, expectQuoted) => {
    const r = calibrationReading({ ece, bins });
    expect([r.tone, quoted(r.sentence)]).toEqual([tone, expectQuoted]);
    if (expectQuoted === null) expect(r.sentence).toContain(`ECE ${ece.toFixed(2)}`);
  });

  it('enforces printed-digit invariants across self-labeling, forecasts, calibration, intervals, partial facts, and best/diff', () => {
    const far = calibrationReading({ ece: 0.025, bins: [bin(0.2, 2000, 0.25, 0.26), bin(0.9, 200, 0.95, 0.6)] });
    expect([far.tone, quoted(far.sentence)]).toEqual(['close', '0.25 → 26']);
    expect(far.sentence).not.toBe(calibrationReading({ ece: 0.025, bins: [bin(0.2, 2000, 0.25, 0.26)] }).sentence);

    for (const [a, b0] of [[0.8661, 0.866], [0.6201, 0.62], [0.5, 0.4999999], [0.1, 0.2]] as const) {
      const d = digitsApart(a, b0);
      expect(Math.sign(Number(a.toFixed(d)) - Number(b0.toFixed(d)))).toBe(Math.sign(a - b0));
    }
    for (let x = 0.85; x < 0.9; x += 0.0007) expect(Number(shareApart(x, 0.9).replace('%', ''))).toBeLessThan(90);
    for (const x of [0.0001, 0.0008, 0.004, 0.0099]) expect(share(x)).not.toBe('0%');
    expect(share(0)).toBe('0%');

    for (let p = 0.5; p < 0.9; p += 0.0013) {
      const s = selfLabelReading({ threshold: null, precision: p, recall: 0, mean_iou: null, labels_per_image: 4, labels: 200, curve: [pt(0, p, 0.5, 200)] }, false);
      expect(Number(/are ([\d.]+)% right, short of/.exec(s)![1])).toBeLessThan(90);
      expect(Number(axisRaw('self_labeling', { self_labeling: { recall: 0, precision: p, threshold: null, labels: 200 } } as never, false)!.split('%')[0])).toBeLessThan(90);
    }
    for (const labels of [10, 11, 99, 1363]) for (const lpi of [0.001, 0.04, 0.05, 2.5]) {
      const s = selfLabelReading({ threshold: 0.32, precision: 0.91, recall: 0.0008, mean_iou: 0.8, labels_per_image: lpi, labels, curve: [] }, true);
      expect(s).toContain(`${labels.toLocaleString('en-US')} labels`);
      expect(s).not.toMatch(/0\.0 per image| 0% of all objects/);
    }

    const curve = Array.from({ length: 101 }, (_, i) => {
      const t = i / 100, precision = 0.3 + 0.65 * t, recall = 0.7 * (1 - t) ** 2, labels = Math.round((3000 * recall) / precision);
      return pt(t, labels ? precision : null, labels ? recall : 0, labels);
    });
    for (let c = 0; c <= 1.0001; c += 0.05) for (const pool of [8, 50, 1920]) {
      const f = labelForecast({ threshold: null, readiness: 'not_ready', curve }, 300, pool, Math.round(c * 100) / 100), w = forecastText(f, pool);
      expect(f.stops).toBe(f.images !== null && f.images < 10);
      if (f.stops) expect(w.text).toMatch(/A loop stops when fewer than 10 pool images get a box\./);
      const m = /, ([\d.]+)% of its labels are right/.exec(w.text);
      if (m && /under the 90%/.test(w.text)) expect(Number(m[1])).toBeLessThan(90);
    }
    const noneF = labelForecast({ threshold: null, readiness: 'not_ready', curve }, 300, 1920, null);
    expect(noneF).toMatchObject({ threshold: null, stops: true });
    expect(forecastText(noneF, 1920).text).toMatch(/stops before labeling/);

    for (const lowGap of [-0.15, -0.05, 0.03, 0.12]) for (const highGap of [-0.3, -0.04, 0.05, 0.4]) for (const highCount of [3, 30, 300]) {
      const bins = [bin(0.1, 800, 0.15, 0.15 - lowGap), bin(0.5, 400, 0.55, 0.55 - (lowGap + highGap) / 2), bin(0.9, highCount, 0.95, Math.max(0, Math.min(1, 0.95 - highGap)))];
      const n = bins.reduce((s, x) => s + x.count, 0), ece = bins.reduce((s, x) => s + (x.count / n) * Math.abs(x.confidence! - x.precision!), 0);
      const r = calibrationReading({ ece, bins }), m = /when it says ([\d.]+), it is right (\d+)%/.exec(r.sentence);
      if (!m) continue;
      const [said, right] = [Number(m[1]), Number(m[2]) / 100];
      if (r.tone === 'over') expect(said).toBeGreaterThan(right);
      if (r.tone === 'under') expect(said).toBeLessThan(right);
      if (r.tone === 'close') expect(Math.abs(said - right)).toBeLessThanOrEqual(0.06);
      expect(bins.find((x) => x.confidence!.toFixed(2) === m[1])!.count).toBeGreaterThanOrEqual(20);
    }

    for (let k = 0; k < 400; k++) {
      const lo = 0.5 + k * 0.0011, hi = lo + 0.02;
      for (const last of [hi + 0.00004, hi + 0.0004, lo - 0.00004, lo - 0.0005]) {
        const verdict = last > hi ? 'improved' : last < lo ? 'regressed' : 'held';
        const [g, a, b0] = numbers(loopVerdictText({ verdict, generations: [{ generation: 0, map50_95: lo + 0.01, ci95: [lo, hi] }, { generation: 1, map50_95: last, ci95: null }] } as unknown as BenchLoop)!.replace(/generation \d+ /, ''));
        if (verdict === 'improved') expect(g!).toBeGreaterThan(b0!);
        if (verdict === 'regressed') expect(g!).toBeLessThan(a!);
      }
    }
    for (let k = 0; k < 300; k++) {
      const m = 0.3 + k * 0.00137, ci: [number, number] = [m - 0.02 - (k % 3) * 0.0004, m + 0.02 + (k % 5) * 0.0003], t = mapWithInterval(m, ci);
      if (t.includes('±')) { const [v] = numbers(t.replace('mAP50-95', '')); expect(Math.round(v! * 1000) - Math.round(ci[0] * 1000)).toBe(Math.round(ci[1] * 1000) - Math.round(v! * 1000)); }
      else expect(t).toContain(`${metric(ci[0])}–${metric(ci[1])}`);
    }
    for (let k = 0; k < 200; k++) {
      const gap = (k - 100) * 0.00003;
      expect(/clearly ahead/.test(intervalsVerdict([{ name: 'lead', map: 0.7, ci: [0.62 + gap, 0.75] }, { name: 'other', map: 0.55, ci: [0.5, 0.62] }]))).toBe(Math.round((0.62 + gap) * 1000) > 620);
    }

    const pond = { images: 240, classes: ['koi', 'goldfish', 'frog'], plan: catalog().default_plan };
    const mkAxes = (cal: number | null) => (['accuracy', 'robustness', 'self_labeling', 'calibration', 'localization'] as const).map((axis) => ({ axis, value: axis === 'calibration' ? cal : 0.5, weight: 0.2 }));
    const eNoCal = entry({ images: 240, contestant: { kind: 'external' }, score: { total: 50, partial: true, axes: mkAxes(null) } });
    expect([coverageFacts(eNoCal, pond), /calibration not measured/.test(partialWhy(eNoCal, pond)), coverageFacts(entry({ images: 240, contestant: { kind: 'external' }, score: { total: 50, partial: true, axes: mkAxes(0.9) } }), pond)]).toEqual([['calibration not measured'], true, ['some conditions left out']]);
    expect([[...bestAsPrinted([0.6801, 0.6804, 0.5], 2)], [...bestAsPrinted([0.69, 0.6804, 0.5], 2)], diffAsPrinted(0.6804, 0.6751, 2), diffAsPrinted(0.6851, 0.6749, 2), diffAsPrinted(null, 0.5, 2)]).toEqual([[], [0], '±0', '+0.02', null]);
    expect([[...bestAsPrinted([0.641, 0.606], 3, [[0.62, 0.66], [0.58, 0.63]])], [...bestAsPrinted([0.641, 0.506], 3, [[0.62, 0.66], [0.48, 0.53]])], [...bestAsPrinted([0.641, 0.506], 3, [[0.62, 0.66], null])]]).toEqual([[], [0], []]);
  });

  it('summarizes coverage, sources, contestants, progress, costs, and unscored externals', () => {
    const partial = { total: 50, partial: true, axes: [] };
    expect([coverageFacts(entry(), bench4), coverageFacts(entry({ images: 48, conditions: false, scored: false, score: partial }), bench4), coverageFacts(entry({ score: partial }), bench4, 4), coverageFacts(entry({ score: partial }), bench4), coverageFacts(entry({ missing_classes: ['c', 'd'] }), bench4)]).toEqual([
      [], ['48 of 360 images', 'unchanged only', 'no confidences'], ['4 of 12 conditions'], ['some conditions left out'], ['knows 2 of 4 classes'],
    ]);
    expect([shortFingerprint('9c41aa00bb11e2a0'), sourceKind({ kind: 'dataset', dataset_id: 'd' }), sourceKind({ kind: 'dataset', dataset_id: 'generated', split: null })]).toEqual(['9c41…e2a0', sourceKind({ kind: 'dataset', dataset_id: 'd', split: 'val' }), 'generated scenes']);
    expect(noModelHelp({ classes: ['circle', 'square'], source: { kind: 'dataset', dataset_id: 'generated', split: null }, source_name: 'generated (64×640px, seed 0)' }).action).toEqual({ label: 'Start a training run', path: '/runs/new' });

    expect(contestantFacts(entry({ name: 'Claude Code · Sonnet', contestant: { kind: 'agent', agent: 'claude', model: 'sonnet', effort: 'medium' } }))).toEqual({ facts: ['Agent', 'medium effort'] });
    expect(contestantFacts(entry({ name: 'my agent', contestant: { kind: 'agent', agent: 'codex', model: null, effort: 'low' } }))).toEqual({ facts: ['Agent', 'Codex', 'Default model', 'low effort'] });
    expect(contestantFacts(entry({ name: 'Antigravity (gemini-4-neon)', contestant: { kind: 'agent', agent: 'antigravity', model: 'gemini-4-neon', effort: 'low' } }))).toEqual({ facts: ['Agent', 'low effort'] });
    expect(contestantFacts(entry({ contestant: { kind: 'model', model_id: 'm', arch: 'folo-s', params: 9_100_000, imgsz: 640 } }))).toEqual({ arch: 'folo-s', facts: ['9.1M params'] });
    expect(contestantFacts(entry({ contestant: { kind: 'external' }, scored: false })).facts).toEqual(['External', 'scored without confidences']);

    const ext = entry({ contestant: { kind: 'external' }, scored: false, score: partial }), agent = entry({ contestant: { kind: 'agent', agent: 'claude', model: null, effort: 'low' }, scored: false, score: partial });
    expect([coverageFacts(ext, bench4), coverageFacts(agent, bench4)]).toEqual([['scored without confidences'], ['no confidences']]);
    expect(axisWhyNot('calibration', ext, bench4)).toMatch(/scored without them/);
    expect(axisWhyNot('calibration', ext, bench4)).not.toMatch(/came without/);
    expect(compareCaveats([ext], bench4).map((c) => c.text).join(' ')).toContain('x was scored without confidences: its AP comes from one');
    expect(selfLabelReading({ threshold: null, precision: 0.93, recall: 0.61, mean_iou: null, labels_per_image: 4, labels: 200, curve: [] }, false, ext)).toMatch(/^It was scored without confidences, so it has one operating point/);
    expect([calibrationNone(ext), calibrationNone(agent), calibrationNone({ ...ext, scored: true })]).toEqual(['scored without confidences', 'no confidences', 'no detection on the unchanged images reached confidence 0.1']);

    const cat = catalog() as BenchCatalog;
    expect(progressFacts(entry({ status: 'running', progress: { done: 7196, total: 13320, condition: 'haze', severity: 3 } }), cat)).toEqual({ where: 'Haze, severity 3', pct: '54%' });
    expect(progressFacts(entry({ status: 'running', progress: { done: 10, total: 13320, condition: null, severity: null } }), cat).where).toBe('Unchanged images');
    expect(progressFacts(entry({ status: 'queued' }), cat)).toEqual({ where: 'Waiting for the GPU', pct: null });
    expect(costFacts(entry({ contestant: { kind: 'model', model_id: 'm', arch: 'folo-n', params: 1, imgsz: 640 }, speed: { device: 'gpu:0', ms_per_image: 2.35 } }))).toEqual({ value: '2.35 ms', sub: 'per image · gpu:0' });
    expect(costFacts(entry({ contestant: { kind: 'external' } }))).toBeNull();
    expect(costFacts(entry({ contestant: { kind: 'agent', agent: 'codex', model: null, effort: 'low' }, usage: { calls: 6, input_tokens: 100_000, cached_input_tokens: 0, output_tokens: 16_000, cost_usd: null } }))).toEqual({ value: '116k tokens', sub: '6 calls' });
    const open = entry({ status: 'running', contestant: { kind: 'external' }, progress: { done: 1200, total: 6000, condition: null, severity: null } });
    expect([progressFacts(open), entryStatus(open)]).toEqual([{ where: 'Receiving predictions', pct: '1,200 of 6,000 records' }, { status: 'running', label: 'Receiving' }]);
    const model = { ...open, contestant: { kind: 'model' }, progress: { done: 1200, total: 6000, condition: 'haze', severity: 3 } } as unknown as BenchEntry;
    expect([progressFacts(model).where, entryStatus(model).label]).toEqual(['haze, severity 3', 'Running']);
  });

  it.each<[string | null, string | null]>([
    ['start the entry again: POST /api/bench/benchmarks/{id}/entries', 'Start the entry again.'],
    ['its finished generations are kept; start a new loop to run the rest: POST /api/bench/benchmarks/{id}/loops', 'Its finished generations are kept; start a new loop to run the rest.'],
    ['start it again (POST /api/bench/benchmarks/{id}/entries with contestant.open: true) and send its parts without long pauses', 'Start it again and send its parts without long pauses.'],
    ['GET /api/runs/{id}/logs says why', 'The log of its training run says why.'],
    ["set min_confidence: its entry's self-labeling chart shows what each confidence costs in precision and coverage", 'Start a new loop with “Keep labels from confidence” set: its entry’s self-labeling chart shows what each confidence costs in precision and coverage.'],
    ['a lower min_confidence keeps more of its detections (the self-labeling chart of its benchmark entry shows what each confidence costs in precision); a better teacher finds more', 'A lower confidence (“Keep labels from confidence” in New loop) keeps more of its detections (the self-labeling chart of its benchmark entry shows what each confidence costs in precision); a better teacher finds more.'],
    ['start the entry again; a smaller max_images costs less to try', 'Start the entry again; fewer images cost less to try.'],
    ['Sign in to Claude Code on the server’s machine (run `claude` and follow /login), then add the entry again.', 'Sign in to Claude Code on the server’s machine (run `claude` and follow /login), then add the entry again.'],
    ['start the entry again once the server runs', 'Start the entry again once the server runs.'],
    [null, null],
    ['POST /api/bench/benchmarks/{id}/entries', null],
  ])('hintText(%j)', (input, expected) => expect(hintText(input)).toBe(expected));

  it.each<[number, number, RegExp]>([
    [12, 12, /^None of its 12 labeled images has been reviewed: their boxes become/],
    [1, 1, /^Its labeled image has not been reviewed: its boxes become/],
    [1, 8, /^1 of its 8 labeled images has not been reviewed: its boxes become/],
    [3, 8, /^3 of its 8 labeled images have not been reviewed: their boxes become/],
  ])('unreviewedText(%d, %d)', (u, n, pat) => expect(unreviewedText(u, n)).toMatch(pat));
});

describe('per-image error-analysis diagnostics', () => {
  const CLASSES = ['bolt', 'nut', 'washer'];
  it('classifies TP/FP/FN causes, filters/sorts deterministically, and prioritizes higher-IoU class mismatch', () => {
    const im = makeEntryImage('img_diag', [b(0, 0, 0, 20, 20), b(1, 50, 50, 70, 70), b(2, 100, 100, 120, 120), b(0, 160, 160, 180, 180)], [b(0, 0, 0, 20, 20, 0.95), b(0, 1, 0, 21, 20, 0.72), b(0, 50, 50, 70, 70, 0.81), b(2, 100, 100, 110, 110, 0.64), b(1, 0, 160, 10, 170, 0.52)], 3, 4);
    const d = diagnoseImage(im, CLASSES);
    expect([d.tp, d.fp, d.fn, d.errors]).toEqual([1, 4, 3, 7]);
    expect(d.meanIou).toBeCloseTo(1, 5); expect(d.minIou).toBeCloseTo(1, 5); expect(d.minScore).toBeCloseTo(0.52, 5);
    const byKey = new Map(d.boxes.map((x) => [x.key, x]));
    expect(['d0', 'd1', 'd2', 'd3', 'd4', 't1', 't2', 't3'].map((k) => byKey.get(k)?.cause)).toEqual(['tp', 'duplicate', 'class-mismatch', 'localization', 'background', 'class-mismatch', 'localization', 'missed']);
    expect([byKey.get('d2')?.detail, byKey.get('t1')?.detail]).toEqual([expect.stringContaining('GT: nut'), expect.stringContaining('pred bolt')]);

    const list = [
      makeEntryImage('clean', [b(0, 0, 0, 20, 20)], [b(0, 0, 0, 20, 20, 0.92)], 0, 0),
      makeEntryImage('low_iou_fp', [b(0, 0, 0, 20, 20)], [b(0, 0, 0, 20, 12, 0.85), b(1, 80, 80, 90, 90, 0.31), b(1, 120, 120, 130, 130, 0.45)], 0, 2),
      makeEntryImage('heavy_fn', [b(0, 0, 0, 20, 20), b(0, 40, 40, 60, 60), b(0, 80, 80, 100, 100)], [b(0, 0, 0, 20, 18, 0.78)], 2, 0),
      makeEntryImage('mixed', [b(0, 0, 0, 20, 20), b(1, 50, 50, 70, 70)], [b(0, 0, 0, 20, 16, 0.65), b(2, 100, 100, 120, 120, 0.55), b(2, 130, 130, 150, 150, 0.5), b(2, 160, 160, 180, 180, 0.48)], 1, 3),
    ];
    expect(summarizeGalleryErrors(list)).toEqual({ total: 4, withFn: 2, withFp: 2, withErrors: 3, tp: 4, fp: 5, fn: 3 });
    for (const [filter, sort, expected] of [
      ['all', 'order', ['clean', 'low_iou_fp', 'heavy_fn', 'mixed']], ['all', 'worst', ['mixed', 'low_iou_fp', 'heavy_fn', 'clean']],
      ['fn', 'fn', ['heavy_fn', 'mixed']], ['fp', 'fp', ['mixed', 'low_iou_fp']], ['errors', 'order', ['low_iou_fp', 'heavy_fn', 'mixed']],
      ['all', 'lowest-iou', ['low_iou_fp', 'mixed', 'heavy_fn', 'clean']], ['all', 'lowest-score', ['low_iou_fp', 'mixed', 'heavy_fn', 'clean']],
    ] as const) expect(filterAndSortImages(list, filter, sort, CLASSES).map((x) => x.item.image.id)).toEqual([...expected]);

    const prec = diagnoseImage(makeEntryImage('precedence', [b(0, 0, 0, 40, 40), b(1, 30, 0, 70, 40)], [b(0, 30, 0, 70, 40, 0.8), b(2, 120, 120, 140, 140, Number.NaN)], 2, 2), CLASSES);
    expect(prec.boxes.find((x) => x.key === 'd0')).toMatchObject({ cause: 'class-mismatch', detail: expect.stringContaining('GT: nut') });
    expect(prec.meanScore).toBeCloseTo(0.8, 5);
  });
});
