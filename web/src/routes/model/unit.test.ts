// Unit tests for Model pure helpers: sections, confusion ranking, PR curves, epoch provenance, CLI builders, and thresholds.
import { describe, expect, it } from 'vitest';
import type { Evaluation } from '$lib/api/evaluation';
import type { Model, ThresholdCalibration } from '$lib/api/types';
import { MODEL_SECTIONS, sectionShown } from '../Model';
import { parseThresholdsJson } from '../playground/perClassConf';
import {
  buildExportCli,
  buildModelOperatingPoint,
  buildPredictCli,
  buildQuantizeCli,
  buildValCli,
  cmIndex,
  finishedEpochs,
  formatServerCalibration,
  matchesClass,
  onnxSwitchesForRequest,
  precisionAt,
  prEnvelope,
  rankConfusions,
  trainedFor,
  trimPrTail,
  weightsEpoch,
} from './helpers';

const baseModel: Model = {
  id: 'm_fast_n', name: 'fasteners-n-best', arch: 'folo-n', imgsz: 640, classes: ['bolt', 'nut'],
  params: 2_624_064, flops_g: 6.5, bytes: 5_400_000, created: '2026-11-01T00:00:00Z',
  run_id: 'r_1', metrics: null, path: 'D:/folo/runs/fasteners-n/weights/best.folo',
};
const p = baseModel.path!;

describe('sectionShown, confusion & PR helpers', () => {
  it('shows every part on wider screens and only the active section on phones', () => {
    for (const { value } of MODEL_SECTIONS) expect(sectionShown(false, 'curves', value)).toBe(true);
    expect(MODEL_SECTIONS.filter(({ value }) => sectionShown(true, 'confusion', value)).map((s) => s.value)).toEqual(['confusion']);
  });

  it('maps class ids in full/reduced matrices and ranks confusions/misses by share', () => {
    expect([cmIndex(0, undefined), cmIndex(7, undefined)]).toEqual([0, 7]);
    expect([cmIndex(5, [0, 2, 5, 9, -1]), cmIndex(9, [0, 2, 5, 9, -1])]).toEqual([2, 3]);
    expect([cmIndex(3, [0, 2, 5, -1]), cmIndex(-1, [0, 2, 5, -1])]).toEqual([null, null]);
    const conf = [[90, 5, 0, 5], [0, 40, 0, 0], [0, 10, 60, 30], [4, 3, 2, 0]];
    expect(rankConfusions(conf)).toEqual([
      { kind: 'missed', r: 2, c: 3, count: 30, total: 100, v: 0.3 },
      { kind: 'confused', r: 2, c: 1, count: 10, total: 100, v: 0.1 },
      { kind: 'confused', r: 0, c: 1, count: 5, total: 100, v: 0.05 },
      { kind: 'missed', r: 0, c: 3, count: 5, total: 100, v: 0.05 },
    ]);
    expect(rankConfusions(conf, 2).map((e) => [e.r, e.c])).toEqual([[2, 3], [2, 1]]);
    expect(rankConfusions(conf, 8, 101)).toEqual([]);
    expect(rankConfusions([[0]])).toEqual([]);
  });

  it('trims PR tails, matches classes case-insensitively, and computes quantile envelopes', () => {
    const pts = (ys: number[]) => ys.map((y, i) => ({ x: i / Math.max(1, ys.length - 1), y }));
    const flat = (pr: number, end: number) => [{ x: 0, y: pr }, { x: end, y: pr }];
    expect(trimPrTail(pts([1, 0.8, 0.4, 0, 0, 0])).map((pt) => pt.y)).toEqual([1, 0.8, 0.4]);
    expect([trimPrTail(pts([1, 0, 0.5])).length, trimPrTail(pts([1, 0.9])).length]).toEqual([3, 2]);
    expect([trimPrTail(pts([0, 0])), trimPrTail([])]).toEqual([[], []]);
    expect([matchesClass('Traffic light', 'LIGHT'), matchesClass('person', ' '), matchesClass('person', 'car')]).toEqual([true, true, false]);
    expect([precisionAt(flat(0.8, 0.5), 0.6), precisionAt(flat(0.8, 0.5), 0.2)]).toEqual([0, 0.8]);
    const env = prEnvelope(Array.from({ length: 11 }, (_, i) => flat(i / 10, 1)), 0.1, 0.9, 3);
    expect([env.lower.map((pt) => pt.y), env.upper.map((pt) => pt.y)]).toEqual([[0.1, 0.1, 0.1], [0.9, 0.9, 0.9]]);
  });
});

describe('weightsEpoch, finishedEpochs & trainedFor', () => {
  const run = (best: number | null, epochs = 5) => ({ id: 'run_a', epochs, best: best === null ? null : { epoch: best, map50_95: 0.4 } });
  const [best, last] = [{ id: 'm_a', run_id: 'run_a' }, { id: 'm_a-last', run_id: 'run_a' }];
  const hist = (n: number) => Array.from({ length: n }, (_, i) => ({ epoch: i + 1 }));
  const tw = (epochs: number, run_id: string | null = 'run_a') => ({ run_id, trained_with: { amp: false, imgsz: 320, epochs } });

  it.each([
    [best, run(1), 5, 'best epoch 1 of 5'], [last, run(1), 5, 'last epoch, 5 of 5'],
    [best, run(5), 5, 'best epoch 5 of 5, same weights as last'], [last, run(5), 5, 'last epoch, 5 of 5, same weights as best'],
    [last, run(1, 50), 1, 'last finished epoch, 1 of 50, same weights as best'], [last, run(1, 50), 2, 'last finished epoch, 2 of 50'],
    [best, run(1, 50), 2, 'best epoch 1 of 50'], [last, run(1, 200), 101, 'last finished epoch, 101 of 200'],
    [best, run(1, 200), 101, 'best epoch 1 of 200'], [best, null, 5, null],
    [best, { ...run(1), id: 'run_b' }, 5, null], [best, run(null), 5, null],
    [last, run(null, 50), null, 'last finished epoch'], [best, run(5), null, 'best epoch 5 of 5'],
  ] as const)('weightsEpoch -> %s', (m, r, done, want) => expect(weightsEpoch(m, r, done)).toBe(want));

  it.each([
    ['stopped', 3, hist(2), 3], ['stopped', 3, null, 3], ['completed', 101, hist(101), 101], ['stopped', 0, [], null],
    ['failed', 2, hist(2), 2], ['queued', 3, hist(3), 3], ['running', 2, hist(2), 2],
    ['failed', 3, hist(2), null], ['queued', 3, hist(2), null], ['running', 3, hist(2), null], ['failed', 2, null, null], ['queued', 0, [], null],
  ] as const)('finishedEpochs(%s, %i) -> %s', (status, epoch, epochs, want) => expect(finishedEpochs({ status, epoch }, epochs)).toBe(want));

  it.each([
    [tw(50), run(1, 50), 1, '1 of 50 epochs at 320 px'], [tw(50), run(2, 50), 2, '2 of 50 epochs at 320 px'],
    [tw(200), run(1, 200), 101, '101 of 200 epochs at 320 px'], [tw(50), run(50, 50), 50, '50 epochs at 320 px'],
    [tw(1), run(1, 1), 1, '1 epoch at 320 px'], [tw(50), run(1, 50), null, '50 epochs planned at 320 px'],
    [tw(50), null, null, '50 epochs planned at 320 px'], [tw(50, null), null, null, '50 epochs planned at 320 px'],
    [tw(50, 'run_b'), run(1, 50), 1, '50 epochs planned at 320 px'], [{ run_id: null, trained_with: null }, null, null, null],
  ] as const)('trainedFor -> %s', (m, r, done, want) => expect(trainedFor(m, r, done)).toBe(want));
});

describe('CLI builders & threshold formatting', () => {
  it('builds export, val, predict, quantize CLI commands and ONNX request switches', () => {
    expect(buildExportCli(baseModel, { format: 'folo-f16', decode: true, half: true, axes: 'full' })).toEqual({ line: `folo export --model ${p} --format folo-f16`, placeholder: null });
    for (const [opts, tail] of [
      [{ decode: false, half: false, axes: 'static' }, ''], [{ decode: true, half: false, axes: 'batch' }, ' --decode --dynamic-batch'],
      [{ decode: false, half: true, axes: 'hw' }, ' --dynamic-hw --half'], [{ decode: true, half: true, axes: 'full' }, ' --decode --dynamic --half'],
    ] as const) expect(buildExportCli(baseModel, { format: 'onnx', ...opts }).line).toBe(`folo export --model ${p} --format onnx${tail}`);

    const published = { ...baseModel, id: 'folo-n-coco-v5', name: 'folo-n-coco-v5', path: undefined, source: 'published' as const };
    expect(buildExportCli(published, { format: 'onnx', decode: true, half: false, axes: 'batch' })).toEqual({ line: 'folo export --model folo-n-coco-v5 --format onnx --decode --dynamic-batch', placeholder: null });
    expect(buildExportCli({ ...baseModel, path: 'D:/my models/best.folo' }, { format: 'folo-f16', decode: false, half: false, axes: 'static' }).line).toBe("folo export --model 'D:/my models/best.folo' --format folo-f16");
    expect(buildExportCli({ ...baseModel, path: undefined }, { format: 'folo-f16', decode: false, half: false, axes: 'static' })).toEqual({ line: 'folo export --model <path to fasteners-n-best.folo> --format folo-f16', placeholder: 'fasteners-n-best.folo' });

    expect(buildValCli(baseModel).line).toBe(`folo val --model ${p} --data <dataset> --save-thresholds thresholds.json`);
    expect(buildValCli(baseModel, { datasetPath: 'D:/my data/fasteners', split: 'train', saveThresholds: true, thresholdsPath: 'fasteners-n-best-thresholds.json' }).line).toBe(
      `folo val --model ${p} --data 'D:/my data/fasteners' --split train --save-thresholds fasteners-n-best-thresholds.json`,
    );
    expect(buildValCli(baseModel, { split: 'test' }).line).toContain('--split test');
    expect(buildValCli(baseModel, { saveThresholds: false }).line).toBe(`folo val --model ${p} --data <dataset>`);

    for (const [mode, tail] of [['standard', '<images>'], ['sahi', '<images> --tile 640 --tile-overlap 0.2'], ['tta', '<images> --tta'], ['track', '<frames_dir> --track']] as const) {
      expect(buildPredictCli(baseModel, mode).line).toBe(`folo predict --model ${p} ${tail}`);
    }
    const predStd = buildPredictCli(baseModel, 'standard', { thresholdsPath: 'thresholds.json' }).line;
    expect(predStd).toBe(`folo predict --model ${p} <images> --thresholds thresholds.json`);
    expect(predStd).not.toContain('--conf');
    expect(buildPredictCli(baseModel, 'sahi', { thresholdsPath: 'thresholds.json' }).line).toBe(`folo predict --model ${p} <images> --thresholds thresholds.json --tile 640 --tile-overlap 0.2`);
    expect(buildPredictCli(baseModel, 'track', { thresholdsPath: 'my thresholds.json' }).line).toBe(`folo predict --model ${p} <frames_dir> --thresholds 'my thresholds.json' --track`);

    for (const [preset, flags] of [
      ['auto', '--f32-policy auto --max-f32-macs 0.05 --sqnr-threshold 35'], ['accurate', '--f32-policy auto --max-f32-macs 0.10 --sqnr-threshold 40'],
      ['p5-tail', '--f32-policy p5-tail'], ['none', '--f32-policy none'],
    ] as const) expect(buildQuantizeCli(baseModel, preset)).toEqual({ line: `folo quantize --model ${p} --data <dataset> ${flags}`, placeholder: null });
    expect(buildQuantizeCli({ ...baseModel, path: undefined }, 'auto')).toEqual({
      line: 'folo quantize --model <path to fasteners-n-best.folo> --data <dataset> --f32-policy auto --max-f32-macs 0.05 --sqnr-threshold 35',
      placeholder: 'fasteners-n-best.folo',
    });

    expect(onnxSwitchesForRequest({ decode: true, half: false, axes: 'batch', supportsSplitAxes: true })).toEqual({ decode: true, dynamic: false, dynamic_batch: true, dynamic_hw: false, half: false });
    expect(onnxSwitchesForRequest({ decode: false, half: true, axes: 'hw', supportsSplitAxes: true })).toEqual({ decode: false, dynamic: false, dynamic_batch: false, dynamic_hw: true, half: true });
    expect(onnxSwitchesForRequest({ decode: false, half: false, axes: 'batch', supportsSplitAxes: false })).toEqual({ decode: false, dynamic: false, half: false });
    expect(onnxSwitchesForRequest({ decode: false, half: false, axes: 'full', supportsSplitAxes: true })).toEqual({ decode: false, dynamic: true, half: false });
  });

  it('summarizes operating point and formats server ThresholdCalibration for download and Playground import', () => {
    const ev: Evaluation = {
      perClass: [
        { class: 0, ap50: 0.9, ap50_95: 0.7, precision: 0.75, recall: 0.9, instances: 20 },
        { class: 1, ap50: 0.82, ap50_95: 0.58, precision: 0.9, recall: 0.5, instances: 10 },
        { class: 2, ap50: 0, ap50_95: 0, precision: 0, recall: 0, instances: 0 },
      ],
      curves: [[], [], []], mean: [], confusion: [[19, 0, 0, 1], [0, 9, 0, 1], [0, 0, 0, 0], [3, 1, 0, 0]],
      images: 16, bestF1Conf: 0.4, source: { datasetId: 'ds_1', datasetName: 'fasteners', split: 'val', fallback: null }, matrixAt: { conf: 0.25, iou: 0.45 },
    };
    expect(buildModelOperatingPoint(ev)).toEqual({ globalConf: 0.4, macroF1: expect.any(Number), classCount: 2 });
    expect(buildModelOperatingPoint({ ...ev, bestF1Conf: null })).toBeNull();
    expect(buildModelOperatingPoint({ ...ev, bestF1Conf: 1, perClass: ev.perClass.map((c) => ({ ...c, precision: 0, recall: 0 })) })).toBeNull();
    expect(buildModelOperatingPoint({ ...ev, bestF1Conf: 1 })?.globalConf).toBe(1);
    expect(buildModelOperatingPoint({ ...ev, perClass: [{ class: 0, ap50: 0, ap50_95: 0, precision: 0, recall: 0, instances: 0 }] })).toBeNull();

    const raw: ThresholdCalibration = {
      global: { best_conf: 0.38, best_f1: 0.84, precision: 0.86, recall: 0.82 }, macro_f1: 0.87,
      per_class: [
        { class: 1, best_conf: 0.52, best_f1: 0.83, precision: 0.85, recall: 0.81, truths: 10, preds: 142 },
        { class: 0, best_conf: 0.28, best_f1: 0.91, precision: 0.92, recall: 0.9, truths: 20, preds: 35 },
      ],
    };
    const cal = formatServerCalibration(raw, ['bolt', 'nut'])!;
    expect(formatServerCalibration({ ...raw, global: { best_conf: 1, best_f1: 0, precision: 0, recall: 0 } }, ['bolt', 'nut'])).toBeNull();
    expect([cal.payload.global.best_conf, cal.payload.macro_f1]).toEqual([0.38, 0.87]);
    expect(cal.payload.per_class.map((c) => [c.class, c.name, c.best_conf, c.preds])).toEqual([[0, 'bolt', 0.28, 35], [1, 'nut', 0.52, 142]]);
    expect(cal.perClassConf).toEqual({ 0: 0.28, 1: 0.52 });
    const mixed = formatServerCalibration({
      ...raw, per_class: raw.per_class.map((c) => c.class === 1 ? { ...c, best_conf: 1, best_f1: 0, precision: 0, recall: 0 } : c),
    }, ['bolt', 'nut'])!;
    expect(mixed.perClassConf).toEqual({ 0: 0.28 });
    expect(mixed.payload.per_class.map((c) => c.name)).toEqual(['bolt']);
    const restored = parseThresholdsJson(JSON.stringify(mixed.payload), ['bolt', 'nut']);
    expect(restored.ok && [restored.globalConf, restored.perClassConf]).toEqual([0.38, { 0: 0.28 }]);
    const parsed = parseThresholdsJson(JSON.stringify(cal.payload), ['bolt', 'nut']);
    expect(parsed.ok && parsed.globalConf).toBe(0.38);
    expect(parsed.ok && parsed.perClassConf).toEqual({ 0: 0.28, 1: 0.52 });
  });
});
