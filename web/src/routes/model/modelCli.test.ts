import { describe, expect, it } from 'vitest';
import { buildExportCli, buildPredictCli, buildQuantizeCli, onnxSwitchesForRequest } from './modelCli';
import { makeModel } from './testHelpers';

const baseModel = makeModel({
  id: 'm_fast_n',
  name: 'fasteners-n-best',
  classes: ['bolt', 'nut'],
  run_id: 'r_1',
  path: 'D:/folo/runs/fasteners-n/weights/best.folo',
});
const p = baseModel.path!;

describe('modelCli', () => {
  it('builds folo export commands across formats, axes, published names, spaces, and placeholders', () => {
    expect(buildExportCli(baseModel, { format: 'folo-f16', decode: true, half: true, axes: 'full' })).toEqual({
      line: `folo export --model ${p} --format folo-f16`,
      placeholder: null,
    });
    for (const [opts, tail] of [
      [{ decode: false, half: false, axes: 'static' }, ''],
      [{ decode: true, half: false, axes: 'batch' }, ' --decode --dynamic-batch'],
      [{ decode: false, half: true, axes: 'hw' }, ' --dynamic-hw --half'],
      [{ decode: true, half: true, axes: 'full' }, ' --decode --dynamic --half'],
    ] as const) {
      expect(buildExportCli(baseModel, { format: 'onnx', ...opts }).line).toBe(`folo export --model ${p} --format onnx${tail}`);
    }

    const published = { ...baseModel, id: 'folo-n-coco-v5', name: 'folo-n-coco-v5', path: undefined, source: 'published' as const };
    expect(buildExportCli(published, { format: 'onnx', decode: true, half: false, axes: 'dynamic' as never })).toMatchObject({ placeholder: null });
    expect(buildExportCli(published, { format: 'onnx', decode: true, half: false, axes: 'batch' })).toEqual({
      line: 'folo export --model folo-n-coco-v5 --format onnx --decode --dynamic-batch',
      placeholder: null,
    });
    expect(buildExportCli({ ...baseModel, path: 'D:/my models/best.folo' }, { format: 'folo-f16', decode: false, half: false, axes: 'static' }).line).toBe(
      "folo export --model 'D:/my models/best.folo' --format folo-f16",
    );
    expect(buildExportCli({ ...baseModel, path: undefined }, { format: 'folo-f16', decode: false, half: false, axes: 'static' })).toEqual({
      line: 'folo export --model <path to fasteners-n-best.folo> --format folo-f16',
      placeholder: 'fasteners-n-best.folo',
    });
  });

  it('builds folo predict and folo quantize snippets with exact CLI flags', () => {
    for (const [mode, tail] of [
      ['standard', '<images>'],
      ['sahi', '<images> --tile 640 --tile-overlap 0.2'],
      ['tta', '<images> --tta'],
      ['track', '<frames_dir> --track'],
    ] as const) {
      expect(buildPredictCli(baseModel, mode).line).toBe(`folo predict --model ${p} ${tail}`);
    }
    for (const [preset, flags] of [
      ['auto', '--f32-policy auto --max-f32-macs 0.05 --sqnr-threshold 35'],
      ['accurate', '--f32-policy auto --max-f32-macs 0.10 --sqnr-threshold 40'],
      ['p5-tail', '--f32-policy p5-tail'],
      ['none', '--f32-policy none'],
    ] as const) {
      expect(buildQuantizeCli(baseModel, preset)).toEqual({ line: `folo quantize --model ${p} --data <dataset> ${flags}`, placeholder: null });
    }
    expect(buildQuantizeCli({ ...baseModel, path: undefined }, 'auto')).toEqual({
      line: 'folo quantize --model <path to fasteners-n-best.folo> --data <dataset> --f32-policy auto --max-f32-macs 0.05 --sqnr-threshold 35',
      placeholder: 'fasteners-n-best.folo',
    });
  });

  it('emits dynamic_batch / dynamic_hw only when supportsSplitAxes is true', () => {
    expect(onnxSwitchesForRequest({ decode: true, half: false, axes: 'batch', supportsSplitAxes: true })).toEqual({ decode: true, dynamic: false, dynamic_batch: true, dynamic_hw: false, half: false });
    expect(onnxSwitchesForRequest({ decode: false, half: true, axes: 'hw', supportsSplitAxes: true })).toEqual({ decode: false, dynamic: false, dynamic_batch: false, dynamic_hw: true, half: true });
    expect(onnxSwitchesForRequest({ decode: false, half: false, axes: 'batch', supportsSplitAxes: false })).toEqual({ decode: false, dynamic: false, half: false });
    expect(onnxSwitchesForRequest({ decode: false, half: false, axes: 'full', supportsSplitAxes: true })).toEqual({ decode: false, dynamic: true, half: false });
  });
});
