// @vitest-environment happy-dom
// Consolidated unit and component tests for Model sub-components: helpers, PrCurves, Thresholds calibration/handoff, ExportDialog, and DetailsList.
import { flush as flushSync, signal } from 'fw';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { HttpApi } from '$lib/api/client';
import { fromModelEval, type Evaluation } from '$lib/api/evaluation';
import { hub } from '$lib/api/index';
import { MockApi } from '$lib/api/mock';
import { modelsChanged } from '$lib/api/models';
import type { Model, ThresholdCalibration } from '$lib/api/types';
import { parse, router } from '$lib/router';
import { pendingBlobRevokeCount, revokePendingBlobUrls } from '$lib/tableExport';
import { toast } from '$lib/ui/toast';
import ModelPage, { MODEL_SECTIONS, sectionShown } from '../Model';
import Playground from '../Playground';
import { parseThresholdsJson } from '../playground/perClassConf';
import { consumeThresholdHandoff, HANDOFF_TTL_MS, perClassFromUrl, playgroundPath, serializePerClassParam, session, stageThresholdHandoff } from '../playground/session';
import {
  click, deferred, findByText, mountView, onTeardown, openRoute, q, qa, readSource, resetSubcase, setupHub, stubDialogEnv, stubMatchMedia, teardownRoute, textOf, unmountViews, until,
} from '../routeTestHarness.testing';
import CheckpointCli from '../run/CheckpointCli';
import { buildCheckpointCli } from '../run/runExport';
import ExportDialog from './ExportDialog';
import {
  buildExportCli, buildModelOperatingPoint, buildPredictCli, buildQuantizeCli, buildValCli, cmIndex,
  finishedEpochs, formatServerCalibration, matchesClass, onnxSwitchesForRequest, precisionAt, prEnvelope,
  rankConfusions, trainedFor, trimPrTail, weightsEpoch,
} from './helpers';
import PrCurves from './PrCurves';

const SYS = { cpu: { name: 'cpu', threads: 1, util: 0 }, memory: { used_bytes: 0, total_bytes: 1 }, gpus: [] };
const makeModel = (over: Partial<Model> = {}): Model => ({
  id: 'm_x', name: 'shapes-n-best', arch: 'folo-n', imgsz: 640, classes: ['a'],
  params: 2_624_064, flops_g: 6.5, bytes: 5_400_000, created: '2026-11-01T00:00:00Z', run_id: null, metrics: null, ...over,
});
const asServer = (api: MockApi) => Object.defineProperty(api, 'mock', { value: false }) as MockApi;
const radio = (label: string, root: ParentNode = document) => qa<HTMLButtonElement>('[role="radio"]', root).find((b) => textOf(b) === label)!;
const button = (text: string, root: ParentNode = document) => findByText(root, new RegExp(`^${text.replace(/[.*+?^${}()|[\]\\]/g, '\\$&')}`));
const fakeFile = (name: string, size = 1024) => new File([new Uint8Array(size)], name);
const reset = () => { resetSubcase(); stubDialogEnv(); session.set(null); consumeThresholdHandoff(null); };

function captureDownloads() {
  const [blobs, files, revoked] = [new Map<string, Blob>(), [] as Array<{ filename: string; blob: Blob }>, [] as string[]];
  const createSpy = vi.spyOn(URL, 'createObjectURL').mockImplementation((b) => { const u = `blob:test/${blobs.size + 1}`; blobs.set(u, b as Blob); return u; });
  const revokeSpy = vi.spyOn(URL, 'revokeObjectURL').mockImplementation((u) => void revoked.push(u));
  const clickSpy = vi.spyOn(HTMLAnchorElement.prototype, 'click').mockImplementation(function (this: HTMLAnchorElement) {
    if (!this.hasAttribute('download')) return;
    const blob = blobs.get(this.getAttribute('href') ?? '');
    if (!blob) throw new Error(`Missing blob for download href: ${this.getAttribute('href')}`);
    files.push({ filename: this.download, blob });
  });
  onTeardown(() => { try { revokePendingBlobUrls(); } finally { createSpy.mockRestore(); revokeSpy.mockRestore(); clickSpy.mockRestore(); } });
  return { files, revoked, clickSpy };
}

beforeEach(() => { stubDialogEnv(); session.set(null); consumeThresholdHandoff(null); });
afterEach(() => { session.set(null); consumeThresholdHandoff(null); teardownRoute(); });

describe('Model pure helpers: sections, confusion, PR, epoch provenance, CLI & thresholds', () => {
  const baseModel = makeModel({ id: 'm_fast_n', name: 'fasteners-n-best', classes: ['bolt', 'nut'], run_id: 'r_1', path: 'D:/folo/runs/fasteners-n/weights/best.folo' });
  const p = baseModel.path!;

  it('handles sectionShown, confusion index/ranking, PR trimming/matching/envelopes & epoch provenance', () => {
    expect([MODEL_SECTIONS.every(({ value }) => sectionShown(false, 'curves', value)), MODEL_SECTIONS.filter(({ value }) => sectionShown(true, 'confusion', value)).map((s) => s.value)]).toEqual([true, ['confusion']]);
    expect([cmIndex(0, undefined), cmIndex(7, undefined), cmIndex(5, [0, 2, 5, 9, -1]), cmIndex(9, [0, 2, 5, 9, -1]), cmIndex(3, [0, 2, 5, -1]), cmIndex(-1, [0, 2, 5, -1])]).toEqual([0, 7, 2, 3, null, null]);
    const conf = [[90, 5, 0, 5], [0, 40, 0, 0], [0, 10, 60, 30], [4, 3, 2, 0]];
    expect(rankConfusions(conf)).toEqual([
      { kind: 'missed', r: 2, c: 3, count: 30, total: 100, v: 0.3 }, { kind: 'confused', r: 2, c: 1, count: 10, total: 100, v: 0.1 },
      { kind: 'confused', r: 0, c: 1, count: 5, total: 100, v: 0.05 }, { kind: 'missed', r: 0, c: 3, count: 5, total: 100, v: 0.05 },
    ]);
    expect([rankConfusions(conf, 2).map((e) => [e.r, e.c]), rankConfusions(conf, 8, 101), rankConfusions([[0]])]).toEqual([[[2, 3], [2, 1]], [], []]);

    const pts = (ys: number[]) => ys.map((y, i) => ({ x: i / Math.max(1, ys.length - 1), y }));
    const flat = (pr: number, end: number) => [{ x: 0, y: pr }, { x: end, y: pr }];
    expect([trimPrTail(pts([1, 0.8, 0.4, 0, 0, 0])).map((pt) => pt.y), trimPrTail(pts([1, 0, 0.5])).length, trimPrTail(pts([1, 0.9])).length, trimPrTail(pts([0, 0])), trimPrTail([])]).toEqual([[1, 0.8, 0.4], 3, 2, [], []]);
    expect([matchesClass('Traffic light', 'LIGHT'), matchesClass('person', ' '), matchesClass('person', 'car'), precisionAt(flat(0.8, 0.5), 0.6), precisionAt(flat(0.8, 0.5), 0.2)]).toEqual([true, true, false, 0, 0.8]);
    const env = prEnvelope(Array.from({ length: 11 }, (_, i) => flat(i / 10, 1)), 0.1, 0.9, 3);
    expect([env.lower.map((pt) => pt.y), env.upper.map((pt) => pt.y)]).toEqual([[0.1, 0.1, 0.1], [0.9, 0.9, 0.9]]);

    const run = (best: number | null, epochs = 5) => ({ id: 'run_a', epochs, best: best === null ? null : { epoch: best, map50_95: 0.4 } });
    const [best, last] = [{ id: 'm_a', run_id: 'run_a' }, { id: 'm_a-last', run_id: 'run_a' }];
    const hist = (n: number) => Array.from({ length: n }, (_, i) => ({ epoch: i + 1 }));
    const tw = (epochs: number, run_id: string | null = 'run_a') => ({ run_id, trained_with: { amp: false, imgsz: 320, epochs } });
    for (const [m, r, done, want] of [
      [best, run(1), 5, 'best epoch 1 of 5'], [last, run(1), 5, 'last epoch, 5 of 5'], [best, run(5), 5, 'best epoch 5 of 5, same weights as last'],
      [last, run(5), 5, 'last epoch, 5 of 5, same weights as best'], [last, run(1, 50), 1, 'last finished epoch, 1 of 50, same weights as best'],
      [last, run(1, 50), 2, 'last finished epoch, 2 of 50'], [best, run(1, 50), 2, 'best epoch 1 of 50'], [last, run(1, 200), 101, 'last finished epoch, 101 of 200'],
      [best, run(1, 200), 101, 'best epoch 1 of 200'], [best, null, 5, null], [best, { ...run(1), id: 'run_b' }, 5, null],
      [best, run(null), 5, null], [last, run(null, 50), null, 'last finished epoch'], [best, run(5), null, 'best epoch 5 of 5'],
    ] as const) expect(weightsEpoch(m, r, done)).toBe(want);
    for (const [status, epoch, epochs, want] of [
      ['stopped', 3, hist(2), 3], ['stopped', 3, null, 3], ['completed', 101, hist(101), 101], ['stopped', 0, [], null],
      ['failed', 2, hist(2), 2], ['queued', 3, hist(3), 3], ['running', 2, hist(2), 2], ['failed', 3, hist(2), null],
      ['queued', 3, hist(2), null], ['running', 3, hist(2), null], ['failed', 2, null, null], ['queued', 0, [], null],
    ] as const) expect(finishedEpochs({ status, epoch }, epochs)).toBe(want);
    for (const [m, r, done, want] of [
      [tw(50), run(1, 50), 1, '1 of 50 epochs at 320 px'], [tw(50), run(2, 50), 2, '2 of 50 epochs at 320 px'],
      [tw(200), run(1, 200), 101, '101 of 200 epochs at 320 px'], [tw(50), run(50, 50), 50, '50 epochs at 320 px'],
      [tw(1), run(1, 1), 1, '1 epoch at 320 px'], [tw(50), run(1, 50), null, '50 epochs planned at 320 px'],
      [tw(50), null, null, '50 epochs planned at 320 px'], [tw(50, null), null, null, '50 epochs planned at 320 px'],
      [tw(50, 'run_b'), run(1, 50), 1, '50 epochs planned at 320 px'], [{ run_id: null, trained_with: null }, null, null, null],
    ] as const) expect(trainedFor(m, r, done)).toBe(want);
  });

  it('builds export, val, predict, quantize CLI commands, ONNX switches, operating point & ThresholdCalibration formatting', () => {
    expect(buildExportCli(baseModel, { format: 'folo-f16', decode: true, half: true, axes: 'full' })).toEqual({ line: `folo export --model ${p} --format folo-f16`, placeholder: null });
    for (const [opts, tail] of [
      [{ decode: false, half: false, axes: 'static' }, ''], [{ decode: true, half: false, axes: 'batch' }, ' --decode --dynamic-batch'],
      [{ decode: false, half: true, axes: 'hw' }, ' --dynamic-hw --half'], [{ decode: true, half: true, axes: 'full' }, ' --decode --dynamic --half'],
    ] as const) expect(buildExportCli(baseModel, { format: 'onnx', ...opts }).line).toBe(`folo export --model ${p} --format onnx${tail}`);
    expect([
      buildExportCli({ ...baseModel, id: 'folo-n-coco-v5', name: 'folo-n-coco-v5', path: undefined, source: 'published' }, { format: 'onnx', decode: true, half: false, axes: 'batch' }),
      buildExportCli({ ...baseModel, path: 'D:/my models/best.folo' }, { format: 'folo-f16', decode: false, half: false, axes: 'static' }).line,
      buildExportCli({ ...baseModel, path: undefined }, { format: 'folo-f16', decode: false, half: false, axes: 'static' }),
    ]).toEqual([
      { line: 'folo export --model folo-n-coco-v5 --format onnx --decode --dynamic-batch', placeholder: null },
      "folo export --model 'D:/my models/best.folo' --format folo-f16",
      { line: 'folo export --model <path to fasteners-n-best.folo> --format folo-f16', placeholder: 'fasteners-n-best.folo' },
    ]);
    expect([
      buildValCli(baseModel).line,
      buildValCli(baseModel, { datasetPath: 'D:/my data/fasteners', split: 'train', saveThresholds: true, thresholdsPath: 'fasteners-n-best-thresholds.json' }).line,
      buildValCli(baseModel, { split: 'test' }).line.includes('--split test'),
      buildValCli(baseModel, { saveThresholds: false }).line,
    ]).toEqual([
      `folo val --model ${p} --data <dataset> --save-thresholds thresholds.json`,
      `folo val --model ${p} --data 'D:/my data/fasteners' --split train --save-thresholds fasteners-n-best-thresholds.json`,
      true, `folo val --model ${p} --data <dataset>`,
    ]);
    for (const [mode, tail] of [['standard', '<images>'], ['sahi', '<images> --tile 640 --tile-overlap 0.2'], ['tta', '<images> --tta'], ['track', '<frames_dir> --track']] as const)
      expect(buildPredictCli(baseModel, mode).line).toBe(`folo predict --model ${p} ${tail}`);
    const predStd = buildPredictCli(baseModel, 'standard', { thresholdsPath: 'thresholds.json' }).line;
    expect([predStd, predStd.includes('--conf'), buildPredictCli(baseModel, 'sahi', { thresholdsPath: 'thresholds.json' }).line, buildPredictCli(baseModel, 'track', { thresholdsPath: 'my thresholds.json' }).line]).toEqual([
      `folo predict --model ${p} <images> --thresholds thresholds.json`, false,
      `folo predict --model ${p} <images> --thresholds thresholds.json --tile 640 --tile-overlap 0.2`,
      `folo predict --model ${p} <frames_dir> --thresholds 'my thresholds.json' --track`,
    ]);
    for (const [preset, flags] of [
      ['auto', '--f32-policy auto --max-f32-macs 0.05 --sqnr-threshold 35'], ['accurate', '--f32-policy auto --max-f32-macs 0.10 --sqnr-threshold 40'],
      ['p5-tail', '--f32-policy p5-tail'], ['none', '--f32-policy none'],
    ] as const) expect(buildQuantizeCli(baseModel, preset)).toEqual({ line: `folo quantize --model ${p} --data <dataset> ${flags}`, placeholder: null });
    expect(buildQuantizeCli({ ...baseModel, path: undefined }, 'auto')).toEqual({ line: 'folo quantize --model <path to fasteners-n-best.folo> --data <dataset> --f32-policy auto --max-f32-macs 0.05 --sqnr-threshold 35', placeholder: 'fasteners-n-best.folo' });
    expect([
      onnxSwitchesForRequest({ decode: true, half: false, axes: 'batch', supportsSplitAxes: true }),
      onnxSwitchesForRequest({ decode: false, half: true, axes: 'hw', supportsSplitAxes: true }),
      onnxSwitchesForRequest({ decode: false, half: false, axes: 'batch', supportsSplitAxes: false }),
      onnxSwitchesForRequest({ decode: false, half: false, axes: 'full', supportsSplitAxes: true }),
    ]).toEqual([
      { decode: true, dynamic: false, dynamic_batch: true, dynamic_hw: false, half: false },
      { decode: false, dynamic: false, dynamic_batch: false, dynamic_hw: true, half: true },
      { decode: false, dynamic: false, half: false }, { decode: false, dynamic: true, half: false },
    ]);

    const ev: Evaluation = {
      perClass: [{ class: 0, ap50: 0.9, ap50_95: 0.7, precision: 0.75, recall: 0.9, instances: 20 }, { class: 1, ap50: 0.82, ap50_95: 0.58, precision: 0.9, recall: 0.5, instances: 10 }, { class: 2, ap50: 0, ap50_95: 0, precision: 0, recall: 0, instances: 0 }],
      curves: [[], [], []], mean: [], confusion: [[19, 0, 0, 1], [0, 9, 0, 1], [0, 0, 0, 0], [3, 1, 0, 0]],
      images: 16, bestF1Conf: 0.4, source: { datasetId: 'ds_1', datasetName: 'fasteners', split: 'val', fallback: null }, matrixAt: { conf: 0.25, iou: 0.45 },
    };
    expect([
      buildModelOperatingPoint(ev), buildModelOperatingPoint({ ...ev, bestF1Conf: null }),
      buildModelOperatingPoint({ ...ev, bestF1Conf: 1, perClass: ev.perClass.map((c) => ({ ...c, precision: 0, recall: 0 })) }),
      buildModelOperatingPoint({ ...ev, bestF1Conf: 1 })?.globalConf,
      buildModelOperatingPoint({ ...ev, perClass: [{ class: 0, ap50: 0, ap50_95: 0, precision: 0, recall: 0, instances: 0 }] }),
    ]).toEqual([{ globalConf: 0.4, macroF1: expect.any(Number), classCount: 2 }, null, null, 1, null]);

    const raw: ThresholdCalibration = {
      global: { best_conf: 0.38, best_f1: 0.84, precision: 0.86, recall: 0.82 }, macro_f1: 0.87,
      per_class: [{ class: 1, best_conf: 0.52, best_f1: 0.83, precision: 0.85, recall: 0.81, truths: 10, preds: 142 }, { class: 0, best_conf: 0.28, best_f1: 0.91, precision: 0.92, recall: 0.9, truths: 20, preds: 35 }],
    };
    const cal = formatServerCalibration(raw, ['bolt', 'nut'])!;
    expect(formatServerCalibration({ ...raw, global: { best_conf: 1, best_f1: 0, precision: 0, recall: 0 } }, ['bolt', 'nut'])).toBeNull();
    expect([cal.payload.global.best_conf, cal.payload.macro_f1, cal.payload.per_class.map((c) => [c.class, c.name, c.best_conf, c.preds]), cal.perClassConf]).toEqual([0.38, 0.87, [[0, 'bolt', 0.28, 35], [1, 'nut', 0.52, 142]], { 0: 0.28, 1: 0.52 }]);
    const mixed = formatServerCalibration({ ...raw, per_class: raw.per_class.map((c) => (c.class === 1 ? { ...c, best_conf: 1, best_f1: 0, precision: 0, recall: 0 } : c)) }, ['bolt', 'nut'])!;
    expect([mixed.perClassConf, mixed.payload.per_class.map((c) => c.name)]).toEqual([{ 0: 0.28 }, ['bolt']]);
    const restored = parseThresholdsJson(JSON.stringify(mixed.payload), ['bolt', 'nut']), parsedCal = parseThresholdsJson(JSON.stringify(cal.payload), ['bolt', 'nut']);
    expect([restored.ok && [restored.globalConf, restored.perClassConf], parsedCal.ok && [parsedCal.globalConf, parsedCal.perClassConf]]).toEqual([[0.38, { 0: 0.28 }], [0.38, { 0: 0.28, 1: 0.52 }]]);
  });
});

describe('PrCurves on phones', () => {
  async function openPr(view: 'all' | 'curves' | 'classes', more: Partial<Parameters<typeof PrCurves>[0]> = {}) {
    stubMatchMedia(true);
    const api = setupHub('normal'), [model, raw] = await Promise.all([api.model('m_fast_n'), api.modelEval('m_fast_n')]);
    unmountViews();
    const { target } = mountView(() => <PrCurves classes={model.classes} ev={fromModelEval(raw)} map50={model.metrics?.map50 ?? null} view={view} {...more} />);
    return { target, raw };
  }

  it('traces classes from Curves, keeps legend a readout, separates trace/details controls, and shows operating point', async () => {
    const { target } = await openPr('curves');
    const trace = q<HTMLButtonElement>('.tools.bar .trace', target)!, tracer = q<HTMLElement>(`#${trace.getAttribute('aria-controls')}`, target)!;
    expect(tracer.hidden).toBe(true);
    click(trace); expect([trace.getAttribute('aria-expanded'), tracer.hidden]).toEqual(['true', false]);
    const chips = () => qa<HTMLButtonElement>('.t-chip', tracer), second = chips()[1]!.textContent;
    click(chips()[1]!);
    expect([chips()[0]!.textContent, chips()[0]!.getAttribute('aria-pressed'), chips()[0]!.getAttribute('aria-label'), qa('.legend .item', target).some((i) => i.textContent?.startsWith(`${second} `))]).toEqual([second, 'true', `Stop tracing ${second}`, true]);
    click(chips()[0]!); expect(chips().some((b) => b.getAttribute('aria-pressed') === 'true')).toBe(false);

    reset(); let back = 0;
    const { target: t2 } = await openPr('curves', { onback: () => back++, selected: [0] });
    expect(qa('.legend button, .legend .hint', t2)).toHaveLength(0);
    click(q<HTMLButtonElement>('.tools.bar button.back', t2)!); expect(back).toBe(1);

    reset(); const viewed: number[] = [];
    const { target: t3, raw } = await openPr('classes', { onviewcurve: (cls) => viewed.push(cls) });
    const row = q('table.table tbody tr', t3)!, [trBtn, disc] = [q<HTMLButtonElement>('button.cls', row)!, q<HTMLButtonElement>('button.disc', row)!], cls = Number(disc.dataset.cls);
    expect([/^Trace /.test(trBtn.getAttribute('aria-label') ?? ''), trBtn.getAttribute('aria-pressed'), trBtn.hasAttribute('aria-expanded'), disc.getAttribute('aria-expanded'), disc.hasAttribute('aria-pressed')]).toEqual([true, 'false', false, 'false', false]);
    click(disc);
    const at = `at conf ${raw.best_f1_conf!.toFixed(2)} (best F1)`;
    expect([disc.getAttribute('aria-expanded'), trBtn.getAttribute('aria-pressed'), !!t3.querySelector(`#${disc.getAttribute('aria-controls')}`), q('.foot', t3)!.textContent?.includes(`Precision and recall ${at}.`), q('tr.detail .ctx', t3)!.textContent]).toEqual(['true', 'false', true, true, `${at}, IoU 0.50`]);
    click(trBtn);
    expect([trBtn.getAttribute('aria-pressed'), disc.getAttribute('aria-expanded'), qa('tr.detail button', t3).some((b) => b.textContent?.includes('View curve'))]).toEqual(['true', 'true', false]);
    click(q<HTMLButtonElement>('.tools .to-curve', t3)!); expect(viewed).toEqual([cls]);
    click(disc); expect([disc.getAttribute('aria-expanded'), trBtn.getAttribute('aria-pressed')]).toEqual(['false', 'true']);
  });
});

describe('Calibrated thresholds CLI toggles, handoff & Playground preservation', () => {
  it('toggles --save-thresholds and --thresholds in ExportDialog CLI and CheckpointCli', async () => {
    const api = setupHub('normal');
    const model = makeModel({ id: 'm_fast_n', name: 'fasteners-n-best', classes: ['bolt', 'nut'], run_id: 'r_1', path: 'D:/folo/runs/fasteners-n/weights/best.folo' });
    mountView(() => <ExportDialog model={model} open={true} datasetPath="D:/data/fasteners" evalSplit="val" />);
    click(q<HTMLButtonElement>('[data-export-cli] button.cli-toggle')!);
    const valPre = await until(() => q('pre[aria-label="Validate CLI command"]'), 'val CLI'), predPre = q('pre[aria-label="Predict CLI command"]')!;
    expect([valPre.textContent, predPre.textContent?.includes('--thresholds')]).toEqual([`folo val --model ${model.path} --data D:/data/fasteners --save-thresholds fasteners-n-best-thresholds.json`, false]);
    const checks = qa<HTMLInputElement>('[data-export-cli] input[type="checkbox"]');
    expect(checks).toHaveLength(2);
    click(checks[0]!); click(checks[1]!);
    expect([valPre.textContent?.includes('--save-thresholds'), predPre.textContent?.includes('--thresholds fasteners-n-best-thresholds.json')]).toEqual([false, true]);

    unmountViews();
    const run = (await api.runs()).find((r) => r.status === 'completed' && r.model_id)!;
    const bundle = buildCheckpointCli(run, model, undefined, { datasetId: 'ds_1', datasetName: 'fasteners', split: 'test', fallback: null })!;
    expect(bundle.val).toContain('--split test');
    const { target } = mountView(() => <CheckpointCli bundle={bundle} />);
    click(q<HTMLButtonElement>('.ckpt-toggle', target)!); expect(q('pre.line', target)!.textContent).toBe(bundle.val);
    click(q<HTMLInputElement>('.ckpt-check input[type="checkbox"]', target)!);
    expect([q('pre.line', target)!.textContent, bundle.valThresholds.includes('--save-thresholds thresholds.json')]).toEqual([bundle.valThresholds, true]);
    click(radio('Predict', target));
    expect([q('pre.line', target)!.textContent, bundle.predictThresholds.includes('--thresholds thresholds.json')]).toEqual([bundle.predictThresholds, true]);
  });

  it('enforces handoff TTL/mode guards, calibrates & downloads JSON, hands off to Playground, and preserves oversized (>1200 char) maps', async () => {
    setupHub('normal');
    const now = vi.spyOn(Date, 'now').mockReturnValue(1_000_000);
    const stage = () => stageThresholdHandoff({ modelId: 'm_a', globalConf: 0.42, perClassConf: { 0: 0.5 }, classes: ['bolt'] });
    stage(); expect([consumeThresholdHandoff(null), consumeThresholdHandoff('m_a')]).toEqual([null, null]);
    stage(); hub.mode = 'live'; expect(consumeThresholdHandoff('m_a')).toBeNull();
    hub.mode = 'mock'; expect(consumeThresholdHandoff('m_a')).toBeNull();
    stage(); now.mockReturnValue(1_000_000 + HANDOFF_TTL_MS + 1); expect(consumeThresholdHandoff('m_a')).toBeNull();

    reset();
    const dl = captureDownloads(), navCalls: string[] = [];
    vi.spyOn(router, 'go').mockImplementation((path) => { navCalls.push(path); router.route = parse(`#${path}`); });
    const { target, api } = openRoute('/models/m_fast_n', () => <ModelPage />, { api: 'normal', syncHistory: false });
    expect((await until(() => q('[data-model-thresholds="operating-point"]', target), 'operating point bar')).textContent).toContain('Operating point');

    click(await until(() => q<HTMLButtonElement>('[data-download-thresholds]', target), 'download button'));
    await until(() => dl.files.length === 1, 'thresholds download');
    await until(() => q('[data-model-thresholds="calibrated"]', target), 'calibrated state');
    expect([dl.clickSpy.mock.calls.length, /-thresholds\.json$/.test(dl.files[0]!.filename)]).toEqual([1, true]);
    const [model, text] = [await api.model('m_fast_n'), await dl.files[0]!.blob.text()], parsedFile = JSON.parse(text);
    expect([parsedFile.per_class.length > 0, parsedFile.per_class.every((c: { preds: number }) => Number.isInteger(c.preds) && c.preds > 0), parseThresholdsJson(text, model.classes).ok]).toEqual([true, true, true]);

    click(q<HTMLButtonElement>('[data-apply-playground]', target)!);
    expect([navCalls.length, navCalls[0]!.includes('/playground?model=m_fast_n'), navCalls[0]!.includes(`conf=${parsedFile.global.best_conf}`), navCalls[0]!.includes('pcc='), Object.keys(perClassFromUrl(new URLSearchParams(navCalls[0]!.split('?')[1])) ?? {}).length]).toEqual([1, true, true, true, parsedFile.per_class.length]);
    const defLink = playgroundPath({ model: 'm_fast_n', source: null, conf: 0.25, iou: 0.7, maxDet: 300, perClassConf: { 0: 0.45 } });
    expect([serializePerClassParam({ 0: 0.45 }), defLink.includes('conf=0.25'), defLink.includes('pcc=0%3A0.45')]).toEqual(['0:0.45', true, true]);

    unmountViews();
    const { target: pgT } = mountView(() => <Playground />);
    await until(() => q('[data-per-class-badge]', pgT)?.textContent?.trim() === `${parsedFile.per_class.length} overrides`, 'per-class badge');
    expect(toast.items.some((t) => t.title === 'Calibrated thresholds applied')).toBe(true);
    router.route = parse('#/playground?model=m_fast_n');
    await until(() => q('[data-per-class-badge]', pgT)?.textContent?.trim() === 'Default', 'back clears pcc');
    expect(session.get()?.perClassConf).toEqual({});

    unmountViews();
    session.set({ source: null, pred: null, runOn: 'server', conf: 0.8, iou: 0.7, maxDet: 300, perClassConf: { 0: 0.9 }, perClassModelId: 'm_other', perClassClasses: ['cat'], labels: true, scores: true, truth: false, hidden: [] });
    router.route = parse('#/playground?model=m_fast_n&conf=0.25&pcc=');
    mountView(() => <Playground />);
    await until(() => session.get()?.perClassModelId === 'm_fast_n', 'explicit default link reload');
    expect([session.get()?.conf, session.get()?.perClassConf]).toEqual([0.25, {}]);

    reset();
    vi.spyOn(router, 'go').mockImplementation((path) => { router.route = parse(`#${path}`); });
    const bigMap: Record<number, number> = {};
    for (let i = 0; i < 160; i++) bigMap[i] = Math.round((0.1 + (i % 80) * 0.01) * 100) / 100;
    const bigPath = playgroundPath({ model: 'm_fast_n', source: null, conf: 0.25, iou: 0.7, maxDet: 300, perClassConf: bigMap, explicitConf: true, explicitPerClass: true });
    expect([serializePerClassParam(bigMap), bigPath.includes('pcc='), bigPath.includes('conf=0.25')]).toEqual([null, false, true]);
    const { target: pgBig } = openRoute('/playground?model=m_fast_n&conf=0.25&pcc=', () => <Playground />, { api: 'normal', syncHistory: false });
    click(await until(() => q<HTMLButtonElement>('button.pc-toggle', pgBig), 'per-class toggle'));
    click(q<HTMLButtonElement>('[data-per-class-import-btn]', pgBig)!);
    const ta = q<HTMLTextAreaElement>('textarea.pc-textarea', pgBig)!;
    ta.value = JSON.stringify(bigMap); ta.dispatchEvent(new Event('input', { bubbles: true })); flushSync();
    click(q<HTMLButtonElement>('[data-per-class-apply]', pgBig)!);
    await until(() => Object.keys(session.get()?.perClassConf ?? {}).length === 160, '160 overrides applied');
    await new Promise((r) => setTimeout(r, 360)); flushSync();
    expect(router.route.query.has('pcc')).toBe(false);
    unmountViews();
    const { target: pgBack } = mountView(() => <Playground />);
    await until(() => q('[data-per-class-badge]', pgBack)?.textContent?.trim() === '160 overrides', '160 overrides restored');
    expect(Object.keys(session.get()?.perClassConf ?? {})).toHaveLength(160);
  });
});

describe('ExportDialog', () => {
  const model = makeModel(), dlg = () => q('dialog')!, dlgText = () => textOf(dlg()), dBtn = (text: string) => button(text, dlg());
  const waitDone = () => until(() => dBtn('Done'), 'Done button'), waitSaved = () => until(() => dlg().querySelector('.where code'), 'saved path');
  const pickFormat = (fmt: 'folo-f16' | 'onnx') => click(q<HTMLInputElement>(`input[value="${fmt}"]`, dlg())!);
  const switchBoxes = () => qa<HTMLInputElement>('[role="group"] input[type="checkbox"]', dlg());
  const openDialog = (props: Partial<Parameters<typeof ExportDialog>[0]> = {}) => { unmountViews(); mountView(() => <ExportDialog model={model} open={true} {...props} />); };
  const setupHttp = (features?: string[]) => { const api = new HttpApi('http://folo.test'); if (features !== undefined) vi.spyOn(api, 'system').mockResolvedValue({ ...SYS, features }); setupHub(api); return api; };
  const pickOnnxSwitches = async () => { pickFormat('onnx'); return until(() => { const all = switchBoxes(); return all.length === 3 && all.every((b) => !b.disabled) ? all : null; }, 'ONNX switches'); };

  it('downloads f16 directly, handles server ONNX export + switches + legacy fallback', async () => {
    const api = setupHttp([]), [exp, get, dlCap] = [vi.spyOn(api, 'exportModel'), vi.spyOn(api, 'f16File').mockResolvedValue(fakeFile('shapes-n-best-f16.folo', 4096)), captureDownloads()];
    openDialog();
    const dl = await until(() => dBtn('Download shapes-n-best-f16.folo'), 'download button');
    expect(dl.classList.contains('primary')).toBe(true);
    click(dl); await waitDone();
    expect([get.mock.calls, exp.mock.calls.length, dlCap.clickSpy.mock.calls.length, dlCap.files.map((f) => f.filename), (await dlCap.files[0]!.blob.arrayBuffer()).byteLength, pendingBlobRevokeCount()]).toEqual([[['m_x']], 0, 1, ['shapes-n-best-f16.folo'], 4096, 1]);
    revokePendingBlobUrls();
    expect([pendingBlobRevokeCount(), dlCap.revoked.length, dBtn('Download'), q('.done', dlg())!.textContent?.includes('Nothing was written on the server.')]).toEqual([0, 1, undefined, true]);

    for (const features of [[], ['export_onnx_switches']] as const) {
      reset();
      const sApi = setupHub(asServer(new MockApi('normal', 0)));
      vi.spyOn(sApi, 'system').mockResolvedValue({ ...SYS, features: [...features] });
      vi.spyOn(sApi, 'exportModel').mockResolvedValue({ path: 'D:/folo/exports/shapes-n-best.onnx', bytes: 10_700_000 });
      const success = vi.spyOn(toast, 'success');
      openDialog(); pickFormat('onnx');
      click(await until(() => { const b = dBtn('Export'); return b && !b.disabled ? b : null; }, 'Export ready'));
      await waitSaved();
      const live = qa('p[role="status"]', dlg());
      expect([success.mock.calls.length, live.length, live[0]!.textContent, dBtn('Download'), dBtn('Done')!.classList.contains('primary'), /cannot download ONNX/.test(q('.note', dlg())!.textContent ?? '')]).toEqual([0, 1, 'Export finished: shapes-n-best.onnx, 10.2 MiB.', undefined, true, true]);
    }

    reset();
    const s2 = setupHub(asServer(new MockApi('normal', 0)));
    vi.spyOn(s2, 'system').mockResolvedValue({ ...SYS, features: ['export_onnx_switches'] });
    const run = vi.spyOn(s2, 'exportModel');
    openDialog({ model: { ...model, id: 'm_fast_n' } });
    expect((await until(() => (switchBoxes().length === 3 ? switchBoxes() : null), 'disabled switches')).every((b) => b.disabled)).toBe(true);
    const height = q('fieldset', dlg())!.childElementCount, boxes = await pickOnnxSwitches();
    expect([q('fieldset', dlg())!.childElementCount, boxes.map((b) => b.closest('label')?.querySelector('.sw-name')?.textContent)]).toEqual([height, ['Decode boxes in the graph', 'Dynamic input size', 'Half precision (f16)']]);
    click(boxes[0]!); click(boxes[2]!); click(dBtn('Export')!);
    expect([(await waitSaved()).textContent, run.mock.calls[0]]).toEqual([expect.stringMatching(/-f16\.onnx$/), ['m_fast_n', 'onnx', { decode: true, dynamic: false, half: true }]]);

    reset();
    const s3 = setupHub(asServer(new MockApi('normal', 0)));
    vi.spyOn(s3, 'system').mockResolvedValue({ ...SYS, features: [] });
    const runOld = vi.spyOn(s3, 'exportModel').mockResolvedValue({ path: 'D:/folo/exports/shapes-n-best.onnx', bytes: 10_700_000 });
    openDialog(); pickFormat('onnx');
    const expOld = await until(() => { const b = dBtn('Export'); return b && !b.disabled ? b : null; }, 'Export ready');
    expect(qa('input[type="checkbox"]', dlg())).toHaveLength(0);
    click(expOld); await waitSaved();
    expect(runOld).toHaveBeenCalledWith('m_x', 'onnx', undefined);
  });

  it('handles weights_onnx direct download, f16 estimate, slow/failed capability probes, and keyboard focus', async () => {
    const api = setupHttp(['export_onnx_switches', 'weights_onnx']);
    const [exp, get, dlCap] = [vi.spyOn(api, 'exportModel'), vi.spyOn(api, 'onnxFile').mockResolvedValue(fakeFile('shapes-n-best-f16.onnx', 2048)), captureDownloads()];
    openDialog();
    const boxes = await pickOnnxSwitches();
    await until(() => dBtn('Download shapes-n-best.onnx'), 'ONNX download button');
    const est = () => qa('.opt', dlg())[1]!.querySelector('.est')!.textContent!.trim();
    expect(est()).toMatch(/10\.3 MiB/);
    click(boxes[2]!); expect(est()).toMatch(/5\.1 MiB/);
    const dl = await until(() => dBtn('Download shapes-n-best-f16.onnx'), 'f16 button');
    expect([dl.classList.contains('primary'), dBtn('Export')]).toEqual([true, undefined]);
    click(dl); await waitDone();
    expect([get.mock.calls, exp.mock.calls.length, dlCap.clickSpy.mock.calls.length, dlCap.files.map((f) => f.filename), q('[role="status"]', dlg())!.textContent]).toEqual([[['m_x', { decode: false, dynamic: false, half: true }]], 0, 1, ['shapes-n-best-f16.onnx'], 'Downloaded shapes-n-best-f16.onnx, 2.0 KiB.']);

    reset();
    const apiW = setupHttp(), sysSpyW = vi.spyOn(apiW, 'system').mockResolvedValueOnce({ ...SYS, features: ['weights_onnx'] }).mockRejectedValueOnce(new Error('offline'));
    openDialog();
    const wBoxes = await pickOnnxSwitches(), beforeW = est();
    click(wBoxes[2]!); expect([est() !== beforeW, /5\.1 MiB/.test(est())]).toEqual([true, true]);
    const callsW = sysSpyW.mock.calls.length;
    hub.epoch++; flushSync();
    await until(() => sysSpyW.mock.calls.length === callsW + 1 && qa('input[type="checkbox"]', dlg()).length === 0, 'cleared switches');

    reset();
    const [apiG, sysGate] = [setupHttp(), deferred<typeof SYS & { features: string[] }>()];
    vi.spyOn(apiG, 'system').mockReturnValue(sysGate.promise);
    const [expG, getG] = [vi.spyOn(apiG, 'exportModel'), vi.spyOn(apiG, 'onnxFile').mockResolvedValue(fakeFile('shapes-n-best.onnx'))];
    captureDownloads(); openDialog();
    expect(dBtn('Download shapes-n-best-f16.folo')?.disabled).toBe(false);
    pickFormat('onnx');
    const pendingBtn = dBtn('Checking server…')!;
    expect(pendingBtn.disabled).toBe(true); click(pendingBtn); expect(expG).not.toHaveBeenCalled();
    sysGate.resolve({ ...SYS, features: ['export_onnx_switches', 'weights_onnx'] });
    const dlG = await until(() => { const b = dBtn('Download shapes-n-best.onnx'); return b && !b.disabled ? b : null; }, 'direct ONNX download');
    expect(switchBoxes()).toHaveLength(3);
    click(dlG); await waitDone();
    expect(getG).toHaveBeenCalledWith('m_x', { decode: false, dynamic: false, half: false });

    reset();
    const apiR = setupHttp(), sysSpyR = vi.spyOn(apiR, 'system').mockRejectedValueOnce(new Error('502 Bad Gateway')).mockResolvedValueOnce({ ...SYS, features: ['export_onnx_switches', 'weights_onnx'] });
    const [expR, getR] = [vi.spyOn(apiR, 'exportModel'), vi.spyOn(apiR, 'onnxFile').mockResolvedValue(fakeFile('shapes-n-best.onnx'))];
    captureDownloads(); openDialog(); pickFormat('onnx');
    expect((await until(() => dBtn('Retry'), 'capability Retry')).disabled).toBe(false);
    const expBtnR = dBtn('Export')!; expect(expBtnR.disabled).toBe(true); click(expBtnR); expect(expR).not.toHaveBeenCalled();
    pickFormat('folo-f16'); expect(dBtn('Download shapes-n-best-f16.folo')?.disabled).toBe(false);
    pickFormat('onnx'); const beforeR = sysSpyR.mock.calls.length; click(dBtn('Retry')!);
    const dlR = await until(() => { const b = dBtn('Download shapes-n-best.onnx'); return b && !b.disabled ? b : null; }, 'ONNX download after retry');
    expect(sysSpyR).toHaveBeenCalledTimes(beforeR + 1);
    click(dlR); await waitDone(); expect([getR.mock.calls.length, expR.mock.calls.length]).toEqual([1, 0]);

    reset(); setupHub('normal');
    openDialog({ model: { ...model, id: 'm_fast_n', name: 'fasteners-n-best' } });
    const expFocus = dBtn('Export')!; expFocus.focus(); click(expFocus); await waitDone();
    await until(() => document.activeElement?.textContent?.includes('Connect to a server'), 'focus on primary done action');
    expect(document.activeElement).not.toBe(document.body);
    click(dBtn('Export another')!);
    await until(() => document.activeElement?.matches('input[name="export-format"]:checked'), 'focus back on format radio');
  });

  it('handles in-flight close toasts, epoch/model switches, abort signals, demo previews, dynamic axes & CLI snippets', async () => {
    const startThenClose = async (api: HttpApi) => {
      vi.spyOn(api, 'system').mockResolvedValue(SYS); setupHub(api); openDialog();
      click(await until(() => dBtn('Download shapes-n-best-f16.folo'), 'download button'));
      expect(dlg().textContent).toContain('Preparing');
      click(dBtn('Cancel')!); if (!(dlg() as HTMLDialogElement).open) dlg().dispatchEvent(new Event('close')); flushSync();
    };
    const [api1, d1, dlCap1, success1] = [new HttpApi('http://folo.test'), deferred<File>(), captureDownloads(), vi.spyOn(toast, 'success')];
    vi.spyOn(api1, 'f16File').mockReturnValue(d1.promise); await startThenClose(api1);
    d1.resolve(fakeFile('shapes-n-best-f16.folo', 2048));
    await until(() => dlCap1.files.length > 0, 'saved file');
    expect([dlCap1.files.map((f) => f.filename), success1.mock.calls[0]]).toEqual([['shapes-n-best-f16.folo'], ['Downloaded shapes-n-best-f16.folo', '2.0 KiB']]);

    reset();
    const [api2, d2, failed] = [new HttpApi('http://folo.test'), deferred<File>(), vi.spyOn(toast, 'error')];
    vi.spyOn(api2, 'f16File').mockReturnValue(d2.promise); await startThenClose(api2);
    d2.reject(new Error('disk full')); await until(() => failed.mock.calls.length > 0, 'error toast');
    expect(failed.mock.calls[0]![1]).toBe('Could not export shapes-n-best');

    reset();
    const [api3, d3, dlCap3, success3] = [setupHttp([]), deferred<File>(), captureDownloads(), vi.spyOn(toast, 'success')];
    vi.spyOn(api3, 'f16File').mockReturnValue(d3.promise);
    openDialog(); click(await until(() => dBtn('Download shapes-n-best-f16.folo'), 'download button'));
    hub.epoch++; flushSync();
    expect([dlg().textContent?.includes('Preparing'), q<HTMLFieldSetElement>('fieldset', dlg())!.disabled]).toEqual([false, false]);
    d3.resolve(fakeFile('shapes-n-best-f16.folo', 2048)); await new Promise((r) => setTimeout(r, 20)); flushSync();
    expect([dlCap3.files, success3.mock.calls.length]).toEqual([[], 0]);

    const [d4, current, openSig] = [deferred<File>(), signal<Model>(model), signal(true)];
    vi.spyOn(api3, 'f16File').mockReturnValue(d4.promise);
    unmountViews(); mountView(() => <ExportDialog model={current.get()} bind:open={openSig} />);
    click(await until(() => dBtn('Download shapes-n-best-f16.folo'), 'Model A download'));
    current.set({ ...model, id: 'm_y', name: 'fasteners-s-best' }); flushSync();
    expect([dlg().textContent?.includes('Preparing'), Boolean(dBtn('Download fasteners-s-best-f16.folo'))]).toEqual([false, true]);
    d4.resolve(fakeFile('shapes-n-best-f16.folo', 2048)); await until(() => dlCap3.files.length === 1, 'Model A save');
    expect([success3.mock.calls[0], dlg().textContent?.includes('Downloaded')]).toEqual([['Downloaded shapes-n-best-f16.folo', '2.0 KiB'], false]);

    reset();
    const [apiA, sigs, openA] = [setupHttp(), [] as (AbortSignal | undefined)[], signal(true)];
    vi.spyOn(apiA, 'system').mockImplementation((s) => (sigs.push(s), new Promise(() => {})));
    mountView(() => <ExportDialog model={model} bind:open={openA} />);
    expect([sigs.length, sigs[0]?.aborted]).toEqual([1, false]);
    hub.epoch++; flushSync(); expect([sigs[0]?.aborted, sigs.length, sigs[1]?.aborted]).toEqual([true, 2, false]);
    openA.set(false); flushSync(); expect(sigs[1]?.aborted).toBe(true);

    for (const fmt of ['folo-f16', 'onnx'] as const) {
      reset(); setupHub('normal');
      const [clicked, success] = [vi.spyOn(HTMLAnchorElement.prototype, 'click').mockImplementation(() => {}), vi.spyOn(toast, 'success')];
      openDialog({ model: { ...model, id: 'm_fast_n', name: 'fasteners-n-best' } });
      if (fmt === 'onnx') pickFormat('onnx');
      await new Promise((r) => setTimeout(r, 20)); flushSync();
      expect([dlgText().includes('Demo: no file is created.'), dBtn('Download')]).toEqual([true, undefined]);
      click(dBtn('Export')!); await waitDone();
      const connect = qa<HTMLAnchorElement>('a', dlg()).find((a) => a.textContent?.includes('Connect to a server'))!;
      expect([
        dlgText().includes('Demo preview: no file was created'), dlgText().includes(fmt === 'onnx' ? 'fasteners-n-best.onnx' : '.folo'),
        /Export finished|Saved on the server|Downloaded/.test(dlgText()), dlg().querySelector('.ok:not(.quiet)'),
        connect.classList.contains('primary'), /settings$/.test(connect.getAttribute('href') ?? ''), clicked.mock.calls.length, success.mock.calls.length, q('[role="status"]', dlg())!.textContent,
      ]).toEqual([true, true, false, null, true, true, 0, 0, 'Demo preview: no file was created.']);
    }

    reset();
    const withPath = { ...model, path: 'D:/folo/models/shapes-n-best.folo' };
    const apiD = setupHttp(['export_onnx_switches', 'export_dynamic_axes', 'weights_onnx']);
    const [expD, dlSpyD] = [vi.spyOn(apiD, 'exportModel').mockResolvedValue({ path: 'D:/folo/exports/shapes-n-best-decoded.onnx', bytes: 10_200_000 }), vi.spyOn(apiD, 'onnxFile')];
    openDialog({ model: withPath }); pickFormat('onnx');
    const axesGroup = await until(() => dlg().querySelector('[role="radiogroup"][aria-label="Dynamic ONNX axes"]'), 'dynamic axes');
    expect(dBtn('Download shapes-n-best.onnx')).toBeDefined();
    click(radio('Batch', axesGroup)); expect(dBtn('Download')).toBeUndefined();
    const expBtnD = await until(() => dBtn('Export'), 'Export button');
    click(switchBoxes()[0]!); click(expBtnD); await waitSaved();
    expect([dlSpyD.mock.calls.length, expD.mock.calls[0], /Split dynamic-axis ONNX exports/.test(q('.note', dlg())!.textContent ?? '')]).toEqual([0, ['m_x', 'onnx', { decode: true, dynamic: false, dynamic_batch: true, dynamic_hw: false, half: false }], true]);

    reset();
    const apiIso = setupHttp(['export_onnx_switches', 'weights_onnx']), getIso = vi.spyOn(apiIso, 'onnxFile').mockResolvedValue(fakeFile('shapes-n-best.onnx'));
    captureDownloads(); openDialog({ model: withPath });
    const isoBoxes = await pickOnnxSwitches(); expect(isoBoxes[1]!.checked).toBe(false);
    click(q<HTMLButtonElement>('[data-export-cli] button.cli-toggle', dlg())!);
    click(radio('Batch', await until(() => dlg().querySelector('[role="radiogroup"][aria-label="CLI dynamic ONNX axes"]'), 'CLI axes')));
    expect([q('pre[aria-label="Export CLI command"]', dlg())!.textContent, isoBoxes[1]!.checked]).toEqual(['folo export --model D:/folo/models/shapes-n-best.folo --format onnx --dynamic-batch', false]);
    click(dBtn('Download shapes-n-best.onnx')!); await waitDone();
    expect(getIso).toHaveBeenCalledWith('m_x', { decode: false, dynamic: false, half: false });

    reset();
    setupHttp(['export_onnx_switches', 'export_dynamic_axes']);
    openDialog({ model: { ...withPath, head: 'o2o' } });
    const swGroup = await until(() => dlg().querySelector('[role="group"][aria-label="ONNX options"]'), 'ONNX options');
    expect([swGroup.textContent?.includes('end-to-end detections [batch, K, 6] (up to 300 per image)'), swGroup.textContent?.includes('no external NMS'), swGroup.textContent?.includes('NMS still runs outside')]).toEqual([true, true, false]);
    pickFormat('onnx'); click(radio('H×W', await until(() => dlg().querySelector('[role="radiogroup"][aria-label="Dynamic ONNX axes"]'), 'axes')));
    click(q<HTMLButtonElement>('[data-export-cli] button.cli-toggle', dlg())!);
    expect((await until(() => dlg().querySelector('pre[aria-label="Export CLI command"]'), 'export CLI')).textContent).toBe('folo export --model D:/folo/models/shapes-n-best.folo --format onnx --dynamic-hw');
    const [predPre, predGroup, quantPre, quantGroup] = [
      q('pre[aria-label="Predict CLI command"]', dlg())!, q('[role="radiogroup"][aria-label="Predict snippet mode"]', dlg())!,
      q('pre[aria-label="Quantize CLI command"]', dlg())!, q('[role="radiogroup"][aria-label="Quantize selective-f32 policy"]', dlg())!,
    ];
    expect(predPre.textContent).toContain('--tile 640 --tile-overlap 0.2');
    for (const [label, want] of [['TTA', 'folo predict --model D:/folo/models/shapes-n-best.folo <images> --tta'], ['ByteTrack', 'folo predict --model D:/folo/models/shapes-n-best.folo <frames_dir> --track']] as const) { click(radio(label, predGroup)); expect(predPre.textContent).toBe(want); }
    expect(quantPre.textContent).toBe('folo quantize --model D:/folo/models/shapes-n-best.folo --data <dataset> --f32-policy auto --max-f32-macs 0.05 --sqnr-threshold 35');
    click(radio('10% f32', quantGroup)); expect(quantPre.textContent).toContain('--max-f32-macs 0.10 --sqnr-threshold 40');
    for (const [label, want] of [['P5 tail', 'folo quantize --model D:/folo/models/shapes-n-best.folo --data <dataset> --f32-policy p5-tail'], ['Full int8', 'folo quantize --model D:/folo/models/shapes-n-best.folo --data <dataset> --f32-policy none']] as const) { click(radio(label, quantGroup)); expect(quantPre.textContent).toBe(want); }
  });
});

describe('Model provenance focus & DetailsList latency wrap', () => {
  it('keeps keyboard focus on the provenance source-run link across model/run refreshes and scopes .details dd.latency', async () => {
    const api = new MockApi('normal', 0), baseRun = await api.run((await api.model('m_fast_n')).run_id!);
    let runName = baseRun.name;
    vi.spyOn(api, 'run').mockImplementation(async () => ({ ...baseRun, name: runName }));
    const { target } = openRoute('/models/m_fast_n', () => <ModelPage />, { api, syncHistory: false });
    const runLink = await until(() => q<HTMLAnchorElement>('header a.link[href*="/runs/"]', target), 'source-run link');
    await until(() => runLink.textContent === baseRun.name, 'initial run name');
    runLink.focus(); expect(document.activeElement).toBe(runLink);
    runName = `${baseRun.name} (refreshed)`; modelsChanged(); flushSync();
    await until(() => runLink.textContent === runName, 'refreshed run name');
    expect([runLink.isConnected, document.activeElement === runLink]).toEqual([true, true]);
    expect(readSource('src/routes/model/SummaryPanels.tsx')).toMatch(/\.details dd\.latency\s*\{[^}]*overflow-wrap:\s*normal/);
  });
});
