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
import { diagnoseImage, filterAndSortImages, summarizeGalleryErrors } from './export';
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
    const most = filled.reduce((a, x) => (x.count > a.count ? x : a));
    expect([pts.map((p) => [p.x, p.y]), pts.every((p) => p.x >= 0.1), Math.max(...pts.map((p) => p.r!)), reliabilityStrip(cal).map((s) => s.v), reliabilityPoints({ bins: [bin(0.1, 3, 0.15, 0.9), bin(0.5, 600, 0.55, 0.5)] }).map((p) => p.hollow)]).toEqual([
      filled.map((x) => [x.confidence, x.precision]), true, pts[filled.indexOf(most)]!.r, cal.bins.slice(1).map((x) => x.count), [true, false],
    ]);

    const curve = [pt(0, 0.6, 0.8, 100), pt(0.5, 0.92, 0.5, 40), pt(1, null, 0, 0)], lc = labelCurves(curve);
    expect([lc.precision.map((p) => p.y), lc.recall.map((p) => p.y), labelTradeoff(curve)]).toEqual([[0.6, 0.92, null], [0.8, 0.5, null], [{ x: 0.5, y: 0.92 }, { x: 0.8, y: 0.6 }]]);

    const c = { condition: 'haze', weight: 1, retention: 0.7, points: [{ severity: 1, map50_95: 0.6, map50: 0.8, retention: 0.94 }, { severity: 5, map50_95: 0.3, map50: 0.5, retention: 0.47 }] };
    expect([severityPoints(c, 0.64), severityDomain(0.64, [c], 200).domain[0], byWorstKept([{ condition: 'a', retention: 0.9 }, { condition: 'b', retention: 0.4 }]).map((x) => x.condition)]).toEqual([
      [{ x: 0, y: 0.64 }, { x: 1, y: 0.6 }, { x: 5, y: 0.3 }], 0, ['b', 'a'],
    ]);

    const g = (generation: number, map50_95: number | null, ci95: [number, number] | null): BenchGeneration => ({ generation, map50_95, ci95, labels: null, run_id: null, model_id: null, model_name: null, entry_id: null, score: null }) as BenchGeneration;
    const gens = [g(0, 0.794, [0.752, 0.831]), g(1, 0.816, [0.776, 0.854]), g(2, null, null)], fit = generationDomain(gens, 200);
    expect([generationPoints(gens), fit.domain[0] > 0 && fit.domain[0] <= 0.752 && fit.domain[1] >= 0.854]).toEqual([[{ x: 0, y: 0.794, lo: 0.752, hi: 0.831 }, { x: 1, y: 0.816, lo: 0.776, hi: 0.854 }, { x: 2, y: null }], true]);

    const a = assignSlots(['x', 'y', 'z'], {});
    expect([a, assignSlots(['x', 'z'], a), assignSlots(['x', 'z', 'w'], { x: 0, z: 2 })]).toEqual([{ x: 0, y: 1, z: 2 }, { x: 0, z: 2 }, { x: 0, z: 2, w: 1 }]);
    const condRes = (conds: [string, number][]) => ({ robustness: { retention: 0, conditions: conds.map(([condition, retention]) => ({ condition, retention, weight: 1, points: [] })) } }) as unknown as BenchResult;
    expect(conditionRows(['low_light', 'haze', 'jpeg'], [condRes([['low_light', 0.8], ['haze', 0.7]]), condRes([['haze', 0.6]]), undefined])).toEqual([{ key: 'low_light', values: [0.8, null, null] }, { key: 'haze', values: [0.7, 0.6, null] }]);
    const clsRes = (aps: number[]) => ({ accuracy: { per_class: aps.map((map50_95, k) => ({ class: k, truths: 10 + k, map50: 0, map50_95 })) } }) as unknown as BenchResult;
    const rows = classRows(['bolt', 'nut', 'pin'], [605, 410, 77], [clsRes([0.8, 0.3, 0.6]), clsRes([0.7, 0.1, 0.65])]);
    expect([rows.map((r) => r.name), rows[0], dotDomain([0.62, 0.95, 0.88]), dotDomain([0.9, 0.91]), dotDomain([null])]).toEqual([['nut', 'pin', 'bolt'], expect.objectContaining({ truths: 410, graded: [11, 11], values: [0.3, 0.1] }), [0.6, 1], [0.75, 0.95], [0, 1]]);
    const mkE = (id: string, status: BenchEntry['status']) => ({ id, status, score: status === 'done' ? { total: 1, partial: false, axes: [] } : null }) as BenchEntry;
    const shown = compareShown(['a', 'b', 'nope'], [mkE('a', 'done'), mkE('b', 'running')]);
    expect([shown.shown.map((x) => x.id), shown.missing]).toEqual([['a'], ['b', 'nope']]);
  });

  it.each(themeIds)('robustness heat ramp keeps >= 4.5:1 contrast and monotonic intensity (%s)', (id) => {
    const { mode: theme, color } = themes[id];
    const rgb = (h: string) => [1, 3, 5].map((i) => parseInt(h.slice(i, i + 2), 16) / 255);
    const lin = (c: number) => (c <= 0.04045 ? c / 12.92 : ((c + 0.055) / 1.055) ** 2.4), gam = (c: number) => (c <= 0.0031308 ? 12.92 * c : 1.055 * c ** (1 / 2.4) - 0.055);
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
    const [lo, hi] = theme === 'dark' ? [[1, 1, 1], [0, 0, 0]] : [[0, 0, 0], [1, 1, 1]], cutoff = rampFlip(themes[id]);
    let worst = Infinity;
    for (let i = 0; i <= 200; i++) worst = Math.min(worst, contrast(heatShare(i / 200, theme) > cutoff ? hi! : lo!, cell(i / 200)));
    expect([worst >= 4.5, heatShare(1, theme), heatShare(0.9, theme) > heatShare(0.97, theme), heatShare(0.5, theme) > heatShare(0.9, theme), heatShare(0.3, theme) === heatShare(0.1, theme), contrast(cell(0.95), panel) >= 1.15]).toEqual([true, 0, true, true, true, true]);
  });

  it('ranks entries, tracks compare selection, and computes interval domains, scales, and ticks', () => {
    const e = (id: string, total: number | null, status: BenchEntry['status'] = total === null ? 'running' : 'done', partial = false, created = '2026-11-01T00:00:00Z') => ({ id, status, created, score: total === null ? null : { total, partial, axes: [] } }) as unknown as BenchEntry;
    const board = [e('agent', 80, 'done', true, '2026-11-02T00:00:00Z'), e('m1', 60, 'done', false, '2026-11-03T00:00:00Z'), e('m2', 60.02, 'done', false, '2026-11-01T00:00:00Z'), e('ext', 60, 'done', true), e('run', null)];
    expect([[...ranks(board).entries()], bandEntry(board)?.id, bandEntry([e('agent', 80, 'done', true)])?.id, bandEntry([e('run', null)])]).toEqual([[['m2', 1], ['m1', 1], ['agent', 3], ['ext', 4]], 'm2', 'agent', undefined]);

    const fp = (x: BenchEntry, f: string) => ({ ...x, fingerprint: f }) as BenchEntry;
    const versioned = [fp(e('old-hi', 90, 'done', false, '2026-10-01T00:00:00Z'), 'old'), fp(e('m1', 70), 'now'), fp(e('agent', 80, 'done', true), 'now'), fp(e('old-lo', 40), 'old'), fp(e('run', null), 'now')];
    expect([boardOrder(versioned, 'now').map((x) => x.id), stale(versioned[0]!, 'now'), stale(versioned[1]!, 'now')]).toEqual([['m1', 'agent', 'old-hi', 'old-lo', 'run'], true, false]);

    const selBoard = [e('a', 70), e('b', 60), e('c', 55), e('d', 50), e('g', 40), e('x', null)];
    let s: string[] = []; for (const id of ['a', 'x', 'b', 'c', 'd', 'g']) s = toggleSelection(s, id, selBoard);
    expect([s, toggleSelection(s, 'b', selBoard), keepSelection(['a', 'gone', 'x'], selBoard), comparePath('bn_1', ['c', 'a'], selBoard), compareIds(new URLSearchParams('entries=a,%20c,,d')), [0, 1, 2, 4].map((n) => compareReason(n) !== null)]).toEqual([
      ['a', 'b', 'c', 'd'], ['a', 'c', 'd'], ['a'], '/benchmarks/bn_1/compare?entries=a,c', ['a', 'c', 'd'], [true, true, false, false],
    ]);

    expect([intervalDomain([]), intervalDomain([[0.56, 0.62], [0.6, 0.67]]), along([0.5, 0.7], 0.9), overlaps([0.56, 0.62], [0.6, 0.67]), overlaps([0.3, 0.48], [0.6, 0.67])]).toEqual([null, [0.55, 0.7], 1, true, false]);
    const sc = intervalScale([{ id: 'a', ci: [0.62, 0.66] }, { id: 'b', ci: [0.58, 0.63] }, { id: 'c', ci: [0.53, 0.57] }, { id: 'd', ci: [0.14, 0.17] }, { id: 'e', ci: null }])!;
    expect([[...sc.below], sc.domain, scaleTicks([0.55, 0.7]), scaleTicks([0.25, 0.5], 108), scaleTicks([0.25, 0.5], 30)]).toEqual([['d'], [0.5, 0.7], [0.55, 0.6, 0.65, 0.7], [0.3, 0.4, 0.5], [0.25]]);
    for (const w of [48, 108, 148, 240, 400]) {
      const t = scaleTicks([0.25, 0.5], w);
      expect(t.length).toBeGreaterThanOrEqual(1);
      if (t.length > 1) expect(Math.min(...t.slice(1).map((x, i) => ((x - t[i]!) / 0.25) * w))).toBeGreaterThanOrEqual(TICK_GAP - 1e-9);
    }
  });
});

describe('loops, forecasts, readings, words, and error diagnostics', () => {
  const gen = (generation: number, o: Partial<BenchGeneration> = {}): BenchGeneration => ({ generation, labels: null, run_id: null, model_id: null, model_name: null, entry_id: null, score: null, map50_95: null, ci95: null, ...o });
  const LABELS = { threshold: 0.32, images: 1920, labeled_images: 1810, boxes: 8306, excluded: 0, dataset_id: 'ds_1' };
  const GRADED = { score: 85.8, map50_95: 0.857, ci95: [0.848, 0.866] as [number, number] };
  const makeCurve = (rmax: number, exp: number, at: number): BenchLabelPoint[] => Array.from({ length: 101 }, (_, i) => {
    const t = i / 100, recall = rmax * (1 - t) ** exp, precision = t >= at ? 0.92 + 0.07 * (t - at) : 0.3 + 0.6 * (t / at), labels = Math.round((10000 * recall) / precision);
    return pt(t, labels ? precision : null, labels ? recall : 0, labels);
  });

  it('walks loop steps, labelsLine, forecasts, intervals, and error-field mapping', () => {
    const t = gen(0, { model_id: 'm_t', model_name: 't', entry_id: 'be_0', ...GRADED }), trained = { labels: LABELS, run_id: 'run_1', model_id: 'm_1', model_name: 's' };
    const st = (phase: BenchLoop['phase'], gens: BenchGeneration[], status: BenchLoop['status'] = 'running') => [loopSteps({ status, phase, generations: gens })?.steps.map((s) => `${s.name}: ${s.state}`) ?? null, loopStatus({ status, phase, generations: gens }).label];
    expect([
      st('benchmarking', [gen(0, { model_id: 'm_t', model_name: 't' })]),
      st('labeling', [t, gen(1)]), st('training', [t, gen(1, { labels: LABELS })]), st('benchmarking', [t, gen(1, trained)]),
      st(null, [t, gen(1, { ...trained, ...GRADED })], 'done'), st('training', [t, gen(1, { labels: LABELS })], 'stopping'),
    ]).toEqual([
      [['Benchmark grades the teacher: now'], 'Benchmarking the teacher'],
      [['Teacher labels the pool: now', 'Student trains: next', 'Benchmark grades the student: next'], 'Labeling for gen 1'],
      [['Teacher labels the pool: done', 'Student trains: now', 'Benchmark grades the student: next'], 'Training gen 1'],
      [['Teacher labels the pool: done', 'Student trains: done', 'Benchmark grades the student: now'], 'Benchmarking gen 1'],
      [null, 'Done'],
      [['Teacher labels the pool: done', 'Student trains: now', 'Benchmark grades the student: next'], 'Stopping'],
    ]);

    expect([labelsLine({ threshold: 0.31, images: 1920, labeled_images: 48, boxes: 243, excluded: 12 }), labelsLine(LABELS)]).toEqual([
      { text: 'kept 243 boxes on 48 of 1,920 pool images from confidence 0.31; 12 left out as benchmark images', thin: true },
      { text: 'kept 8,306 boxes on 1,810 of 1,920 pool images from confidence 0.32', thin: false },
    ]);

    const weak = makeCurve(0.6, 5, 0.78), weakSelf = { threshold: weak.find((p) => (p.precision ?? 0) >= 0.9)!.confidence, readiness: 'not_ready' as const, curve: weak };
    const good = makeCurve(0.75, 1.6, 0.55), goodT = good.find((p) => (p.precision ?? 0) >= 0.9)!, goodSelf = { threshold: goodT.confidence, readiness: 'partial' as const, curve: good };
    expect([labelForecast(goodSelf, 300, 1920, null), labelForecast(weakSelf, 300, 1920, null), labelForecast(weakSelf, 300, 1920, 0.3), labelForecast({ threshold: null, readiness: 'not_ready', curve: weak }, 300, 1920, null)]).toEqual([
      expect.objectContaining({ threshold: goodT.confidence, from: 'entry', starved: false, stops: false }),
      expect.objectContaining({ starved: true }),
      expect.objectContaining({ from: 'chosen', starved: false }),
      expect.objectContaining({ from: 'none', threshold: null, starved: true, stops: true }),
    ]);
    expect([forecastText(labelForecast({ threshold: 0.9, readiness: 'not_ready', curve: [pt(0.99, null, 0, 0)] }, 300, 1920, 0.99), 1920).text, lowerConfidence(0.78, 0.19), lowerConfidence(0.4, 0.55), lowerConfidence(0.1, null)]).toEqual([
      expect.stringMatching(/^From 0\.99, it keeps no detection there/), 0.19, 0.2, 0.05,
    ]);
    expect([plusMinus(0.641, [0.623, 0.659]), mapWithInterval(0.641, [0.623, 0.659]), mapWithInterval(0.354, [0.337, 0.402]), mapWithInterval(0.5, null)]).toEqual(['± 0.018', 'mAP50-95 0.641 ± 0.018', 'mAP50-95 0.354 (0.337–0.402)', 'mAP50-95 0.500']);
    for (const [err, w, out] of [[{ code: 'invalid_config', message: 'imgsz must be at least 64' }, false, 'imgsz'], [{ code: 'invalid_config', message: 'epochs must be at least 1' }, false, 'epochs'], [{ code: 'model_not_found', message: 'No model (student.weights).' }, true, 'weights'], [{ code: 'device_not_found', message: 'No device' }, false, null]] as const) expect(loopErrorField(err, w)).toBe(out);
  });

  it('computes readings, printed-digit invariants, coverage/cost/hint words, and error diagnostics', () => {
    const axes = (v: (number | null)[]): BenchAxisScore[] => (['accuracy', 'robustness', 'self_labeling', 'calibration', 'localization'] as const).map((axis, i) => ({ axis, value: v[i] ?? null, weight: [0.35, 0.25, 0.2, 0.1, 0.1][i]! }));
    const a1 = axes([0.64, 0.83, 0.58, 0.94, 0.62]);
    expect(Object.values(axisPoints(a1)).reduce<number>((s, x) => s + (x ?? 0), 0)).toBeCloseTo(scoreTotal(a1), 6);
    expect([roundToTotal([10.05, null, 9.95], 20), sharesNote(axes([0.6, null, 0.5, null, 0.6]))]).toEqual([[10.1, null, 9.9], expect.stringMatching(/^Robustness and Calibration were not measured: .* over 65%/)]);

    const r = { accuracy: { map50_95: 0.641, ci95: [0.623, 0.659] }, robustness: { retention: 0.832, conditions: [] }, calibration: { ece: 0.061, detections: 10, bins: [] }, localization: { mean_iou: 0.84, matches: 10, histogram: [] }, self_labeling: { recall: 0.58, precision: 0.91, threshold: 0.62, labels: 1363 } } as unknown as BenchResult;
    expect([axisRaw('accuracy', r, true), axisRaw('robustness', r, true), axisRaw('self_labeling', { ...r, self_labeling: { recall: 0, precision: 0.896, threshold: null, labels: 105 } } as never, false)]).toEqual([expect.stringMatching(/0\.641 ± 0\.018/), expect.stringMatching(/83%/), expect.stringMatching(/^89\.6% /)]);
    expect([
      selfLabelReading({ threshold: 0.32, precision: 0.904, recall: 0.94, mean_iou: 0.84, labels_per_image: 4.54, labels: 1363, curve: [] }, true),
      selfLabelReading({ threshold: null, precision: 0.93, recall: 0.61, mean_iou: 0.81, labels_per_image: 4, labels: 200, curve: [pt(0, 0.93, 0.61, 200)] }, false),
      robustnessReading([{ condition: 'haze', retention: 0.8, points: [{ severity: 5, retention: 0.62 }] }, { condition: 'distance', retention: 0.6, points: [{ severity: 5, retention: 0.41 }] }], (id) => id),
    ]).toEqual([expect.stringMatching(/^From confidence 0\.32 up: 1,363 labels/), expect.stringMatching(/200 labels .* 93% right/), expect.stringMatching(/^Hardest: distance, 41% kept/)]);

    const quoted = (s: string) => /when it says ([\d.]+), it is right (\d+)%/.exec(s)?.slice(1).join(' → ') ?? null;
    for (const [ece, bins, tone, qStr] of [
      [0.09, [bin(0.5, 400, 0.55, 0.5), bin(0.9, 300, 0.94, 0.78), bin(0.1, 3, 0.15, 0.9)], 'over', '0.94 → 78'],
      [0.09, [bin(0.1, 900, 0.15, 0.24), bin(0.9, 12, 0.95, 0.4)], 'under', '0.15 → 24'],
      [0.02, [bin(0.5, 300, 0.55, 0.54)], 'close', '0.55 → 54'],
      [0.05, [bin(0.1, 10, 0.15, 0.1)], 'over', null],
    ] as [number, BenchCalibrationBin[], string, string | null][]) expect([calibrationReading({ ece, bins }).tone, quoted(calibrationReading({ ece, bins }).sentence)]).toEqual([tone, qStr]);

    const [ia, ib, ic] = [{ name: 'a', map: 0.64, ci: [0.62, 0.66] as [number, number] }, { name: 'b', map: 0.63, ci: [0.61, 0.65] as [number, number] }, { name: 'c', map: 0.4, ci: [0.35, 0.45] as [number, number] }];
    expect([intervalsVerdict([ic, ia]), intervalsVerdict([ia, ib, ic]), intervalsVerdict([ia, ib, { ...ia, name: 'd' }]), digitsApart(0.8661, 0.866), shareApart(0.899, 0.9), share(0.0008), share(0)]).toEqual([
      expect.stringMatching(/^a is clearly ahead/), expect.stringMatching(/^a has the highest comparable mAP50-95\. b overlaps .*c is clearly below/), expect.stringMatching(/none is clearly different/), 4, '89.9%', '0.1%', '0%',
    ]);
    expect([
      loopVerdictText({ verdict: 'improved', generations: [{ generation: 0, map50_95: 0.857, ci95: [0.8476, 0.866] }, { generation: 2, map50_95: 0.8661, ci95: [0.85, 0.88] }] as BenchLoop['generations'] }),
      loopPlanText({ generations: 3, epochs: 30, poolImages: 4200, teacherEntry: false }),
      teacherEligibility({ classes: ['Bolt', 'nut'] }, { classes: ['bolt', 'nut'] }),
      teacherEligibility({ classes: ['nut', 'bolt'] }, { classes: ['bolt', 'nut'] }).ok,
      [...bestAsPrinted([0.6801, 0.6804, 0.5], 2)], [...bestAsPrinted([0.69, 0.6804, 0.5], 2)], diffAsPrinted(0.6804, 0.6751, 2), diffAsPrinted(0.6851, 0.6749, 2),
      [...bestAsPrinted([0.641, 0.606], 3, [[0.62, 0.66], [0.58, 0.63]])], [...bestAsPrinted([0.641, 0.506], 3, [[0.62, 0.66], [0.48, 0.53]])],
    ]).toEqual([expect.stringMatching(/\(0\.8661\) is above .* \(0\.8476–0\.8660\)/), '3 generations: 3 training runs of 30 epochs on up to 4,200 images, 4 benchmark entries', { ok: true }, false, [], [0], '±0', '+0.02', [], [0]]);

    const partial = { total: 50, partial: true, axes: [] }, ext = entry({ contestant: { kind: 'external' }, scored: false, score: partial });
    const cat = catalog() as BenchCatalog, open = entry({ status: 'running', contestant: { kind: 'external' }, progress: { done: 1200, total: 6000, condition: null, severity: null } });
    expect([
      coverageFacts(entry({ images: 48, conditions: false, scored: false, score: partial }), bench4), coverageFacts(ext, bench4), partialWhy(ext, bench4),
      shortFingerprint('9c41aa00bb11e2a0'), sourceKind({ kind: 'dataset', dataset_id: 'generated', split: null }), noModelHelp({ classes: ['circle'], source: { kind: 'dataset', dataset_id: 'generated', split: null }, source_name: 'gen' }).action.path,
      contestantFacts(entry({ contestant: { kind: 'model', model_id: 'm', arch: 'folo-s', params: 9_100_000, imgsz: 640 } })),
      calibrationNone(ext), calibrationNone({ ...ext, scored: true }),
      progressFacts(entry({ status: 'running', progress: { done: 7196, total: 13320, condition: 'haze', severity: 3 } }), cat),
      progressFacts(open), entryStatus(open), costFacts(entry({ contestant: { kind: 'model', model_id: 'm', arch: 'folo-n', params: 1, imgsz: 640 }, speed: { device: 'gpu:0', ms_per_image: 2.35 } })),
      compareCaveats([ext], bench4)[0]?.text, axisWhyNot('calibration', ext, bench4),
      hintText('start the entry again: POST /api/bench/benchmarks/{id}/entries'), hintText('GET /api/runs/{id}/logs says why'), hintText('POST /api/bench/benchmarks/{id}/entries'),
      unreviewedText(1, 8), unreviewedText(12, 12), metric(0.5),
    ]).toEqual([
      ['48 of 360 images', 'unchanged only', 'no confidences'], ['scored without confidences'], expect.stringMatching(/scored without confidences/),
      '9c41…e2a0', 'generated scenes', '/runs/new', { arch: 'folo-s', facts: ['9.1M params'] },
      'scored without confidences', 'no detection on the unchanged images reached confidence 0.1',
      { where: 'Haze, severity 3', pct: '54%' }, { where: 'Receiving predictions', pct: '1,200 of 6,000 records' }, { status: 'running', label: 'Receiving' }, { value: '2.35 ms', sub: 'per image · gpu:0' },
      expect.stringContaining('scored without confidences'), expect.stringMatching(/scored without them/),
      'Start the entry again.', 'The log of its training run says why.', null,
      expect.stringMatching(/^1 of its 8 labeled images/), expect.stringMatching(/^None of its 12 labeled images/), '0.500',
    ]);

    const CLASSES = ['bolt', 'nut', 'washer'];
    const im = makeEntryImage('img_diag', [b(0, 0, 0, 20, 20), b(1, 50, 50, 70, 70), b(2, 100, 100, 120, 120), b(0, 160, 160, 180, 180)], [b(0, 0, 0, 20, 20, 0.95), b(0, 1, 0, 21, 20, 0.72), b(0, 50, 50, 70, 70, 0.81), b(2, 100, 100, 110, 110, 0.64), b(1, 0, 160, 10, 170, 0.52)], 3, 4);
    const d = diagnoseImage(im, CLASSES), byKey = new Map(d.boxes.map((x) => [x.key, x]));
    expect([[d.tp, d.fp, d.fn, d.errors], ['d0', 'd1', 'd2', 'd3', 'd4', 't1', 't2', 't3'].map((k) => byKey.get(k)?.cause)]).toEqual([[1, 4, 3, 7], ['tp', 'duplicate', 'class-mismatch', 'localization', 'background', 'class-mismatch', 'localization', 'missed']]);
    const list = [
      makeEntryImage('clean', [b(0, 0, 0, 20, 20)], [b(0, 0, 0, 20, 20, 0.92)], 0, 0),
      makeEntryImage('low_iou_fp', [b(0, 0, 0, 20, 20)], [b(0, 0, 0, 20, 12, 0.85), b(1, 80, 80, 90, 90, 0.31), b(1, 120, 120, 130, 130, 0.45)], 0, 2),
      makeEntryImage('heavy_fn', [b(0, 0, 0, 20, 20), b(0, 40, 40, 60, 60), b(0, 80, 80, 100, 100)], [b(0, 0, 0, 20, 18, 0.78)], 2, 0),
      makeEntryImage('mixed', [b(0, 0, 0, 20, 20), b(1, 50, 50, 70, 70)], [b(0, 0, 0, 20, 16, 0.65), b(2, 100, 100, 120, 120, 0.55), b(2, 130, 130, 150, 150, 0.5), b(2, 160, 160, 180, 180, 0.48)], 1, 3),
    ];
    expect(summarizeGalleryErrors(list)).toEqual({ total: 4, withFn: 2, withFp: 2, withErrors: 3, tp: 4, fp: 5, fn: 3 });
    for (const [f, s, want] of [['all', 'worst', ['mixed', 'low_iou_fp', 'heavy_fn', 'clean']], ['fn', 'fn', ['heavy_fn', 'mixed']], ['fp', 'fp', ['mixed', 'low_iou_fp']], ['all', 'lowest-iou', ['low_iou_fp', 'mixed', 'heavy_fn', 'clean']]] as const) expect(filterAndSortImages(list, f, s, CLASSES).map((x) => x.item.image.id)).toEqual([...want]);
  });
});
