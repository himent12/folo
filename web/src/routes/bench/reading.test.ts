import { describe, expect, it } from 'vitest';
import type { BenchAxisScore, BenchCalibrationBin, BenchEntry, BenchLabelPoint, BenchLoop, BenchResult } from '$lib/api/types';
import { catalog } from '$lib/api/mock/benchCatalog';
import { scoreTotal } from '$lib/bench/score';
import { makeEntryFixture } from './testHelpers';
import {
  axisPoints, axisRaw, axisWhyNot, calibrationReading, compareCaveats, intervalsVerdict,
  loopPlanText, loopVerdictText, robustnessReading, roundToTotal, selfLabelReading, sharesNote, teacherEligibility,
} from './words';

const axes = (v: (number | null)[]): BenchAxisScore[] =>
  (['accuracy', 'robustness', 'self_labeling', 'calibration', 'localization'] as const).map((axis, i) => ({
    axis,
    value: v[i] ?? null,
    weight: [0.35, 0.25, 0.2, 0.1, 0.1][i]!,
  }));
const bin = (lo: number, count: number, confidence: number | null, precision: number | null): BenchCalibrationBin => ({ lo, hi: lo + 0.1, count, confidence, precision });
const pt = (confidence: number, precision: number | null, recall: number, labels: number): BenchLabelPoint => ({ confidence, precision, recall, labels });
const quoted = (sentence: string) => /when it says ([\d.]+), it is right (\d+)%/.exec(sentence)?.slice(1).join(' → ') ?? null;

describe('the score in rows', () => {
  it('gives each axis its points, rounds them to the total, and explains missing shares', () => {
    for (const a of [axes([0.64, 0.83, 0.58, 0.94, 0.62]), axes([0.39, null, 0.6, null, 0.4])]) {
      const sum = Object.values(axisPoints(a)).reduce<number>((s, x) => s + (x ?? 0), 0);
      expect(sum).toBeCloseTo(scoreTotal(a), 6);
    }
    expect(axisPoints(axes([0.39, null, 0.6, null, 0.4])).robustness).toBeNull();
    expect(roundToTotal([22.44, 20.74, 11.64, 9.44, 7.64], 71.9).reduce<number>((s, v) => s + (v ?? 0), 0)).toBeCloseTo(71.9, 6);
    expect(roundToTotal([10.05, null, 9.95], 20)).toEqual([10.1, null, 9.9]);

    expect(sharesNote(axes([0.6, 0.8, 0.5, 0.9, 0.6]))).toBeNull();
    expect(sharesNote(axes([0.6, 0.8, 0.5, null, 0.6]))).toMatch(/^Calibration was not measured: .* over 90%/);
    expect(sharesNote(axes([0.6, null, 0.5, null, 0.6]))).toMatch(/^Robustness and Calibration were not measured: .* over 65%/);
  });

  it('names the number behind each axis in its own unit and explains unmeasured axes', () => {
    const r = {
      accuracy: { map50_95: 0.641, ci95: [0.623, 0.659] },
      robustness: { retention: 0.832, conditions: [] },
      calibration: { ece: 0.061, detections: 10, bins: [] },
      localization: { mean_iou: 0.84, matches: 10, histogram: [] },
      self_labeling: { recall: 0.58, precision: 0.91, threshold: 0.62, labels: 1363 },
    } as unknown as BenchResult;
    for (const [axis, pat] of [
      ['accuracy', /0\.641 ± 0\.018/],
      ['robustness', /83%/],
      ['self_labeling', /58%.*1,363 labels/],
      ['calibration', /0\.06/],
      ['localization', /0\.84/],
    ] as const) {
      expect(axisRaw(axis, r, true)).toMatch(pat);
    }
    const none = { ...r, robustness: null, calibration: null, self_labeling: { recall: 0, precision: 0.84, threshold: null, labels: 105 } } as unknown as BenchResult;
    expect(axisRaw('robustness', none, false)).toBeNull();
    expect(axisRaw('self_labeling', none, false)).toMatch(/^84% .*under 90%/);
    expect(axisRaw('self_labeling', { ...none, self_labeling: { ...none.self_labeling, precision: 0.896 } }, false)).toMatch(/^89\.6% /);
    expect(axisRaw('self_labeling', { ...none, self_labeling: { ...none.self_labeling, precision: 1, labels: 6 } }, false)).toMatch(/too few/);

    const plan = catalog().default_plan;
    const agent = { conditions: false, scored: false, contestant: { kind: 'agent' } } as BenchEntry;
    const unchangedOnly = axisWhyNot('robustness', agent, { plan });
    expect(unchangedOnly).toBeTruthy();
    expect(axisWhyNot('robustness', agent, { plan: { conditions: [] } })).not.toBe(unchangedOnly);
    const agentCal = axisWhyNot('calibration', agent, { plan });
    expect(agentCal).toBeTruthy();
    expect(axisWhyNot('calibration', { ...agent, contestant: { kind: 'external' } }, { plan })).not.toBe(agentCal);
    expect(axisWhyNot('accuracy', agent, { plan })).toBeNull();
  });
});

describe('calibrationReading', () => {
  it.each<[string, number, BenchCalibrationBin[], string, string | null]>([
    ['overconfident at worst full bin', 0.09, [bin(0, 0, null, null), bin(0.5, 400, 0.55, 0.5), bin(0.9, 300, 0.94, 0.78), bin(0.1, 3, 0.15, 0.9)], 'over', '0.94 → 78'],
    ['underconfident', 0.08, [bin(0.3, 500, 0.35, 0.52), bin(0.6, 200, 0.65, 0.7)], 'under', '0.35 → 52'],
    ['close to diagonal', 0.02, [bin(0.5, 300, 0.55, 0.54), bin(0.9, 300, 0.95, 0.93)], 'close', '0.55 → 54'],
    ['underconfident ignores thin overconfident top', 0.09, [bin(0.1, 900, 0.15, 0.24), bin(0.2, 600, 0.25, 0.33), bin(0.9, 12, 0.95, 0.4)], 'under', '0.15 → 24'],
    ['overconfident ignores thin underconfident top', 0.05, [bin(0.1, 1000, 0.15, 0.1), bin(0.9, 10, 0.95, 0.99)], 'over', '0.15 → 10'],
    ['thin bins quote none', 0.05, [bin(0.1, 10, 0.15, 0.1), bin(0.5, 10, 0.55, 0.5)], 'over', null],
  ])('%s', (_label, ece, bins, tone, expectQuoted) => {
    const r = calibrationReading({ ece, bins });
    expect([r.tone, quoted(r.sentence)]).toEqual([tone, expectQuoted]);
    if (expectQuoted === null) expect(r.sentence).toContain(`ECE ${ece.toFixed(2)}`);
  });

  it('sends reader to the bins when close on average with a full outlier bin', () => {
    const far = calibrationReading({ ece: 0.025, bins: [bin(0.2, 2000, 0.25, 0.26), bin(0.9, 200, 0.95, 0.6)] });
    expect([far.tone, quoted(far.sentence)]).toEqual(['close', '0.25 → 26']);
    expect(far.sentence).not.toBe(calibrationReading({ ece: 0.025, bins: [bin(0.2, 2000, 0.25, 0.26)] }).sentence);
  });
});

describe('selfLabelReading & robustnessReading', () => {
  it('reads thresholded, unready, weak-teacher, and unscored self-labeling results', () => {
    expect(selfLabelReading({ threshold: 0.32, precision: 0.904, recall: 0.94, mean_iou: 0.84, labels_per_image: 4.54, labels: 1363, curve: [] }, true)).toMatch(
      /^From confidence 0\.32 up: 1,363 labels \(4\.5 per image\), 90% right, 94% of all objects/,
    );
    const noThr = selfLabelReading(
      { threshold: null, precision: 0.62, recall: 0, mean_iou: 0.8, labels_per_image: 2.5, labels: 900, curve: [pt(0, 0.62, 0.8, 900), pt(0.5, 0.86, 0.4, 300), pt(0.78, 1, 0.0008, 1), pt(0.9, null, 0, 0)] },
      true,
    );
    expect(noThr).toMatch(/86% right, from 0\.50 up \(300 labels\)/);
    expect(noThr).toMatch(/From 0\.78 up its 1 label is 100% right, too few/);
    expect(noThr).toMatch(/900 detections \(2\.5 per image\), 62% right\.$/);

    const weak = selfLabelReading(
      { threshold: null, precision: 0.016, recall: 0, mean_iou: 0.71, labels_per_image: 248.6, labels: 74593, curve: [pt(0, 0.016, 0.52, 74593), pt(0.5, 0.31, 0.05, 900), pt(0.78, 1, 0.0008, 1)] },
      true,
    );
    expect(weak).toMatch(/74,593 detections \(248\.6 per image\), 1\.6% right\.$/);
    expect(weak).not.toMatch(/248\.6 labels/);

    expect(selfLabelReading({ threshold: null, precision: 0.93, recall: 0.61, mean_iou: 0.81, labels_per_image: 4, labels: 200, curve: [pt(0, 0.93, 0.61, 200)] }, false)).toMatch(
      /200 labels \(4\.0 per image\) are 93% right and cover 61% of all objects/,
    );
    expect(selfLabelReading({ threshold: null, precision: 0.84, recall: 0, mean_iou: null, labels_per_image: 4, labels: 200, curve: [pt(0, 0.84, 0.66, 200)] }, false)).toMatch(/are 84% right, short of the 90%/);
    expect(selfLabelReading({ threshold: null, precision: 1, recall: 0, mean_iou: 0.9, labels_per_image: 0.02, labels: 6, curve: [pt(0, 1, 0.01, 6)] }, false)).toMatch(
      /6 labels \(under 0\.1 per image\) are 100% right: too few/,
    );
  });

  it('names the hardest condition at its worst severity, and the easiest on average', () => {
    const names: Record<string, string> = { distance: 'Distance', color_cast: 'Colour cast', haze: 'Haze' };
    const name = (id: string) => names[id] ?? id;
    const conds = [
      { condition: 'haze', retention: 0.8, points: [{ severity: 1, retention: 0.95 }, { severity: 5, retention: 0.62 }] },
      { condition: 'distance', retention: 0.6, points: [{ severity: 1, retention: 0.9 }, { severity: 5, retention: 0.41 }] },
      { condition: 'color_cast', retention: 0.97, points: [{ severity: 3, retention: 0.97 }] },
    ];
    expect(robustnessReading(conds, name)).toMatch(/^Hardest: Distance, 41% kept at severity 5\. Easiest: Colour cast, 97% /);
    expect(robustnessReading([], name)).toBe('');
  });
});

describe('comparing entries & loops in words', () => {
  it('verdicts intervals against the leader and lists non-like-for-like caveats', () => {
    const [a, b, c] = [
      { name: 'a', map: 0.64, ci: [0.62, 0.66] as [number, number] },
      { name: 'b', map: 0.63, ci: [0.61, 0.65] as [number, number] },
      { name: 'c', map: 0.4, ci: [0.35, 0.45] as [number, number] },
    ];
    const apart = (t: string) => /clearly (ahead|below)/.test(t) && !/not clearly/.test(t);
    expect(apart(intervalsVerdict([a, b]))).toBe(false);
    expect(intervalsVerdict([c, a])).toMatch(/^a is clearly ahead/);
    expect(intervalsVerdict([a, b, c])).toMatch(/^Against a, .*b overlaps .*c is clearly below/);
    expect(intervalsVerdict([a, b, { ...a, name: 'd' }])).toMatch(/none is clearly different/);
    expect(apart(intervalsVerdict([{ name: 'p', map: 0.7, ci: [0.6204, 0.72] }, { name: 'q', map: 0.5, ci: [0.45, 0.6201] }]))).toBe(false);
    expect(intervalsVerdict([a])).toBe('');

    const bench = { images: 360, classes: ['a', 'b', 'c', 'd'], plan: catalog().default_plan };
    const caveats = compareCaveats(
      [
        makeEntryFixture({ id: 'x', name: 'Claude', images: 48, conditions: false, scored: false, conditions_run: 0 }),
        makeEntryFixture({ id: 'y', name: 'mini', conditions_run: 12, missing_classes: ['c', 'd'] }),
        makeEntryFixture({ id: 'z', name: 'ext', conditions_run: 4 }),
      ],
      bench,
    ).map((x) => x.text);
    expect(caveats).toHaveLength(5);
    expect(caveats[0]).toMatch(/^Claude ran 48 of 360 images/);
    expect(caveats[3]).toMatch(/^mini knows 2 of 4 classes/);
    expect(caveats[4]).toMatch(/^ext ran 4 of 12 conditions/);
    expect(compareCaveats([makeEntryFixture({ id: 'e' }), makeEntryFixture({ id: 'f' })], bench)).toEqual([]);
  });

  it('formats loop verdicts, plans, and teacher eligibility', () => {
    const gens = [
      { generation: 0, map50_95: 0.794, ci95: [0.752, 0.831] },
      { generation: 3, map50_95: 0.857, ci95: [0.824, 0.89] },
    ] as BenchLoop['generations'];
    expect(loopVerdictText({ verdict: 'improved', generations: gens })).toMatch(/generation 3 \(0\.857\) is above .* \(0\.752–0\.831\)/);
    expect(loopVerdictText({ verdict: 'held', generations: [gens[0]!, { ...gens[1]!, generation: 1, map50_95: 0.8 }] })).toMatch(/generation 1 \(0\.800\) is inside/);
    expect(loopVerdictText({ verdict: null, generations: gens })).toBeNull();
    const real = [{ generation: 0, map50_95: 0.857, ci95: [0.8476, 0.866] }, { generation: 2, map50_95: 0.8661, ci95: [0.85, 0.88] }] as BenchLoop['generations'];
    expect(loopVerdictText({ verdict: 'improved', generations: real })).toMatch(/\(0\.8661\) is above .* \(0\.8476–0\.8660\)/);
    expect(loopPlanText({ generations: 3, epochs: 30, poolImages: 4200, teacherEntry: false })).toMatch(/^3 generations: 3 training runs of 30 epochs on up to 4,200 images, 4 benchmark entries$/);
    expect(loopPlanText({ generations: 1, epochs: 1, poolImages: null, teacherEntry: true })).toMatch(/^1 generation: 1 training run of 1 epoch, 1 benchmark entry$/);

    const bench = { classes: ['bolt', 'nut', 'washer'] };
    expect(teacherEligibility({ classes: ['Bolt', 'nut', 'washer'] }, bench)).toEqual({ ok: true });
    for (const classes of [['nut', 'bolt', 'washer'], ['bolt', 'nut'], ['bolt', 'nut', 'washer', 'pin'], ['cat']]) {
      expect(teacherEligibility({ classes }, bench), classes.join()).toMatchObject({ ok: false, why: expect.any(String) });
    }
    expect(teacherEligibility({ classes: ['bolt', 'nut'] }, bench)).toMatchObject({ why: expect.stringMatching(/2 of these 3/) });
  });
});
