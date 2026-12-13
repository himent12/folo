// Check identity, comparability, missing classes, report escaping and numeric deltas independently of the DOM.
import { describe, expect, it } from 'vitest';
import type { Model, ModelEval } from '$lib/api/types';
import { modelChoices, type ScoreContext } from '$lib/scoreSummary';
import { comparison, delta, pickModels, type Column } from './data';
import { report } from './report';

const ctx: ScoreContext = { kind: 'run', datasetId: 'ds', datasetName: 'shapes', split: 'val' };
function model(id: string, score: number, classes: string[] = ['bolt', 'nut']): Model {
  return {
    id, name: id, arch: 'folo2-s', classes, imgsz: 640, params: 7100000, bytes: 11223344, flops_g: 11.2,
    run_id: 'run', created: '', metrics: { map50_95: score, map50: 0.8, precision: 0.6, recall: 0.5, best_f1_conf: 0.31 },
  };
}
const evaluation = (values: number[]): ModelEval => ({
  dataset_id: 'ds', dataset_name: 'shapes', split: 'val', images: 12, pr: [], confusion: [],
  per_class: values.map((v, i) => ({ class: i, map50_95: v, map50: v + 0.1, precision: 0.5, recall: 0.4 })),
});
const column = (m: Model, e: ModelEval = evaluation([0.6, 0.5]), c = ctx): Column =>
  ({ choice: modelChoices([m], () => c)[0]!, report: e, revision: 'v1' });

describe('Model comparison', () => {
  it('fills a seeded baseline from its own group, deduplicates, skips deleted models and caps at four', () => {
    const choices = modelChoices([model('a', 0.2), model('b', 0.99), model('c', 0.61), model('d', 0.63), model('e', 0.4)],
      (m) => m.id === 'b' ? { ...ctx, datasetId: 'other' } : ctx);
    const choose = (...ids: string[]) => pickModels(choices, ids).map((c) => c.model.id);
    expect(choose()).toEqual(['d', 'c']);
    expect(choose('gone', 'a')).toEqual(['a', 'd']);
    expect(choose('b', 'gone', 'b', 'e', 'c', 'a', 'd')).toEqual(['b', 'e', 'c', 'a']);
  });

  it('aligns the union by class name and never manufactures a score or delta', () => {
    const a = model('a', 0.3), b = model('b', 0.5, ['nut', 'washer', 'bolt']);
    a.metrics = null;
    b.metrics = { ...b.metrics!, precision: 0, recall: 0, best_f1_conf: 1 };
    const data = comparison([column(a), column(b, evaluation([0.3, 0.5, NaN]))], 'metric');
    expect(data.caution).toBe('');
    expect(data.classes.map50_95).toEqual([
      { label: 'bolt', values: [0.6, null] }, { label: 'nut', values: [0.5, 0.3] }, { label: 'washer', values: [null, 0.5] },
    ]);
    expect(data.classes.map50_95.map((r) => delta(r, 1))).toEqual([null, -0.2, null]);
    expect(data.scores.at(-1)?.values).toEqual([null, null]);
    expect(report(data, 'csv')).toContain('summary,mAP50-95,,0.5,\r\n');
    expect(report(data, 'md')).toContain('| nut | 0.600 | 0.400 | -0.200 |');
    expect(delta({ label: '', values: [0.5, 0.4999] }, 1)).toBe(0);
  });

  it('never pairs duplicate names when the evaluation omits classes without ground truth', () => {
    const a = column(model('a', 0.3, ['nut', 'nut']), evaluation([0.8]));
    const b = column(model('b', 0.4, ['nut', 'nut']), evaluation([0.2]));
    b.report!.per_class[0]!.class = 1;
    const data = comparison([a, b], 'metric');
    expect(data.caution).toContain('duplicate class names');
    expect(data.classes.map50_95).toEqual([{ label: 'nut', values: [null, null] }]);
    expect(report(data, 'csv')).toContain('per_class_ap50_95,nut,,,\r\n');
    expect(report(data, 'md')).toContain('| nut | — | — | — |');
  });

  it('keeps individual AP but never subtracts scores across revisions, splits or different dataset sizes', () => {
    const a = column(model('a', 0.4, ['class1']), evaluation([0.2]));
    const b = column(model('b', 0.6, ['class1']), evaluation([0.7]));
    const variants = [
      { ...b, revision: undefined }, { ...b, revision: 'v2' },
      { ...b, report: { ...b.report!, images: 13 } },
      { ...b, report: { ...b.report!, dataset_id: 'unrelated' } },
      { ...b, report: { ...b.report!, split: 'train' as const } },
    ];
    for (const peer of variants) {
      const data = comparison([a, peer], 'metric');
      const r = data.classes.map50_95[0]!;
      expect(r.values).toEqual([0.2, 0.7]);
      expect(delta(r, 1)).toBeNull();
      expect(data.caution).toContain('same dataset revision');
      expect(report(data, 'md')).toContain('| class1 | 0.200 | 0.700 | — |');
      expect(report(data, 'csv')).toContain('per_class_ap50_95,class1,0.2,0.7,\r\n');
    }
    expect(delta(comparison([a, b], 'metric').classes.map50_95[0]!, 1)).toBe(0.5);
  });

  it('distinguishes current evaluations, unknown splits and training images from saved metrics', () => {
    const a = column(model('a', 0.5));
    for (const [change, expected] of [
      [{ dataset_id: 'other' }, 'different datasets'], [{ split: null }, 'could not be verified'],
      [{ dataset_id: null }, 'could not be verified'], [{ split: 'train' }, 'Training scores'],
    ] as const) {
      const data = comparison([a, column(model('b', 0.5), { ...evaluation([0.7]), ...change })], 'binary');
      expect(data.caution).toContain(expected);
      for (const format of ['csv', 'md'] as const) expect(report(data, format)).toContain(expected);
    }
    const file = column(model('b', 0.7), evaluation([0.5]), { kind: 'imported', datasetId: null, datasetName: null, split: null });
    const data = comparison([a, file], 'binary');
    expect(data.saved[0]).toContain('split unverified');
    expect(data.saved[1]).toContain('Imported');
    expect(data.current[1]).toContain('shapes · validation');
    expect(data.caution).toContain('Imported or published');
  });

  it('neutralizes formulas, quotes multiline CSV fields and escapes GFM in headers, classes and context', () => {
    const a = model('a', 0.123, ['@sum(A1)', 'x|y<z>']);
    a.name = '=HYPERLINK("a,b")\n|x';
    const data = comparison([column(a, { ...evaluation([0.4, 0.8]), dataset_name: '+x|<img>' }), column(model('b', 0.5))], 'binary');
    const csv = report(data, 'csv'), md = report(data, 'md');
    expect(csv).toContain(`"'=HYPERLINK(""a,b"")\n|x (baseline)"`);
    expect(csv).toContain("per_class_ap50_95,'@sum(A1),0.4,,\r\n");
    expect(csv).toContain("'+x|<img> · validation split · 12 images");
    expect(csv.split('\r\n').slice(0, -1).every((line) => line.replace(/"(?:[^"]|"")*"/g, '').split(',').length === 5)).toBe(true);
    expect(md).toContain('x\\|y\\<z\\>');
    expect(md).toContain('+x\\|\\<img\\>');
    expect(md).not.toContain('\n|x');
    expect(md).toContain('FOLO v2');
  });
});
