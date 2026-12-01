// @vitest-environment happy-dom
import { flush as flushSync } from 'fw';
import { beforeEach, describe, expect, it, vi } from 'vitest';
import type { Evaluation } from '$lib/api/evaluation';
import { hub } from '$lib/api/index';
import type { ThresholdCalibration } from '$lib/api/types';
import { parse, router } from '$lib/router';
import { toast } from '$lib/ui/toast';
import ModelPage from '../Model';
import Playground from '../Playground';
import { parseThresholdsJson } from '../playground/perClassConf';
import {
  consumeThresholdHandoff,
  HANDOFF_TTL_MS,
  perClassFromUrl,
  playgroundPath,
  serializePerClassParam,
  session,
  stageThresholdHandoff,
} from '../playground/session';
import CheckpointCli from '../run/CheckpointCli';
import { buildCheckpointCli } from '../run/runExport';
import ExportDialog from './ExportDialog';
import { buildPredictCli, buildValCli } from './modelCli';
import { captureDownloads, click, makeModel, q, qa, radio, until, useModelDom } from './testHelpers';
import { buildModelOperatingPoint, formatServerCalibration } from './thresholds';

const env = useModelDom();

beforeEach(() => {
  session.set(null);
  consumeThresholdHandoff(null);
  env.onTeardown(() => {
    session.set(null);
    consumeThresholdHandoff(null);
  });
});

describe('buildModelOperatingPoint & formatServerCalibration', () => {
  it('requires a valid /eval bestF1Conf and formats server POST /api/val ThresholdCalibration', () => {
    const ev: Evaluation = {
      perClass: [
        { class: 0, ap50: 0.9, ap50_95: 0.7, precision: 0.75, recall: 0.9, instances: 20 },
        { class: 1, ap50: 0.82, ap50_95: 0.58, precision: 0.9, recall: 0.5, instances: 10 },
        { class: 2, ap50: 0, ap50_95: 0, precision: 0, recall: 0, instances: 0 },
      ],
      curves: [[], [], []],
      mean: [],
      confusion: [[19, 0, 0, 1], [0, 9, 0, 1], [0, 0, 0, 0], [3, 1, 0, 0]],
      images: 16,
      bestF1Conf: 0.4,
      source: { datasetId: 'ds_1', datasetName: 'fasteners', split: 'val', fallback: null },
      matrixAt: { conf: 0.25, iou: 0.45 },
    };
    expect(buildModelOperatingPoint(ev)).toEqual({ globalConf: 0.4, macroF1: expect.any(Number), classCount: 2 });
    expect(buildModelOperatingPoint({ ...ev, bestF1Conf: null })).toBeNull();
    expect(buildModelOperatingPoint({ ...ev, perClass: [{ class: 0, ap50: 0, ap50_95: 0, precision: 0, recall: 0, instances: 0 }] })).toBeNull();

    const raw: ThresholdCalibration = {
      global: { best_conf: 0.38, best_f1: 0.84, precision: 0.86, recall: 0.82 },
      macro_f1: 0.87,
      per_class: [
        { class: 1, best_conf: 0.52, best_f1: 0, precision: 0, recall: 0, truths: 10, preds: 142 },
        { class: 0, best_conf: 0.28, best_f1: 0.91, precision: 0.92, recall: 0.9, truths: 20, preds: 35 },
      ],
    };
    const cal = formatServerCalibration(raw, ['bolt', 'nut'])!;
    expect([cal.payload.global.best_conf, cal.payload.macro_f1]).toEqual([0.38, 0.87]);
    expect(cal.payload.per_class.map((c) => [c.class, c.name, c.best_conf, c.preds])).toEqual([
      [0, 'bolt', 0.28, 35],
      [1, 'nut', 0.52, 142],
    ]);
    expect(cal.perClassConf).toEqual({ 0: 0.28, 1: 0.52 });
    const parsed = parseThresholdsJson(JSON.stringify(cal.payload), ['bolt', 'nut']);
    expect(parsed.ok && parsed.globalConf).toBe(0.38);
    expect(parsed.ok && parsed.perClassConf).toEqual({ 0: 0.28, 1: 0.52 });
  });
});

describe('Calibrated thresholds CLI builders & toggles', () => {
  const model = makeModel({ id: 'm_fast_n', name: 'fasteners-n-best', classes: ['bolt', 'nut'], run_id: 'r_1', path: 'D:/folo/runs/fasteners-n/weights/best.folo' });
  const p = model.path!;

  it('builds folo val --save-thresholds and folo predict --thresholds commands cleanly', () => {
    expect(buildValCli(model).line).toBe(`folo val --model ${p} --data <dataset> --save-thresholds thresholds.json`);
    expect(buildValCli(model, { datasetPath: 'D:/my data/fasteners', split: 'train', saveThresholds: true, thresholdsPath: 'fasteners-n-best-thresholds.json' }).line).toBe(
      `folo val --model ${p} --data 'D:/my data/fasteners' --split train --save-thresholds fasteners-n-best-thresholds.json`,
    );
    expect(buildValCli(model, { split: 'test' }).line).toContain('--split test');
    expect(buildValCli(model, { saveThresholds: false }).line).toBe(`folo val --model ${p} --data <dataset>`);

    const predStd = buildPredictCli(model, 'standard', { thresholdsPath: 'thresholds.json' }).line;
    expect(predStd).toBe(`folo predict --model ${p} <images> --thresholds thresholds.json`);
    expect(predStd).not.toContain('--conf');
    expect(buildPredictCli(model, 'sahi', { thresholdsPath: 'thresholds.json' }).line).toBe(
      `folo predict --model ${p} <images> --thresholds thresholds.json --tile 640 --tile-overlap 0.2`,
    );
    expect(buildPredictCli(model, 'track', { thresholdsPath: 'my thresholds.json' }).line).toBe(
      `folo predict --model ${p} <frames_dir> --thresholds 'my thresholds.json' --track`,
    );
  });

  it('toggles --save-thresholds and --thresholds in ExportDialog CLI commands and Run CheckpointCli', async () => {
    env.mount(() => <ExportDialog model={model} open={true} datasetPath="D:/data/fasteners" evalSplit="val" />);
    click(q<HTMLButtonElement>('[data-export-cli] button.cli-toggle'));
    const valPre = await until(() => document.querySelector('pre[aria-label="Validate CLI command"]'), 'val CLI');
    expect(valPre.textContent).toBe(`folo val --model ${p} --data D:/data/fasteners --save-thresholds fasteners-n-best-thresholds.json`);
    const predPre = q('pre[aria-label="Predict CLI command"]');
    expect(predPre.textContent).not.toContain('--thresholds');

    const checks = qa<HTMLInputElement>('[data-export-cli] input[type="checkbox"]');
    expect(checks).toHaveLength(2);
    click(checks[0]!);
    expect(valPre.textContent).not.toContain('--save-thresholds');
    click(checks[1]!);
    expect(predPre.textContent).toContain('--thresholds fasteners-n-best-thresholds.json');

    const run = (await env.api.runs()).find((r) => r.status === 'completed' && r.model_id)!;
    const bundle = buildCheckpointCli(run, model, undefined, { datasetId: 'ds_1', datasetName: 'fasteners', split: 'test', fallback: null })!;
    expect(bundle.val).toContain('--split test');
    env.mount(() => <CheckpointCli bundle={bundle} />);
    click(q<HTMLButtonElement>('.ckpt-toggle', env.target));
    const ckptCheck = q<HTMLInputElement>('.ckpt-check input[type="checkbox"]', env.target);
    expect(q('pre.line', env.target).textContent).toBe(bundle.val);
    click(ckptCheck);
    expect(q('pre.line', env.target).textContent).toBe(bundle.valThresholds);
    expect(bundle.valThresholds).toContain('--save-thresholds thresholds.json');
    click(radio('Predict', env.target));
    expect(q('pre.line', env.target).textContent).toBe(bundle.predictThresholds);
    expect(bundle.predictThresholds).toContain('--thresholds thresholds.json');
  });
});

describe('Model Detail -> Playground calibration, handoff, history, and oversized map preservation', () => {
  it('enforces handoff TTL, clears on server switch, and refuses plain /playground without a matching modelId', () => {
    const now = vi.spyOn(Date, 'now').mockReturnValue(1_000_000);
    const stage = () => stageThresholdHandoff({ modelId: 'm_a', globalConf: 0.42, perClassConf: { 0: 0.5 }, classes: ['bolt'] });
    stage();
    expect([consumeThresholdHandoff(null), consumeThresholdHandoff('m_a')]).toEqual([null, null]);

    stage();
    hub.mode = 'live';
    expect(consumeThresholdHandoff('m_a')).toBeNull();
    hub.mode = 'mock';
    expect(consumeThresholdHandoff('m_a')).toBeNull();

    stage();
    now.mockReturnValue(1_000_000 + HANDOFF_TTL_MS + 1);
    expect(consumeThresholdHandoff('m_a')).toBeNull();
  });

  it('calibrates via POST /api/val, downloads JSON, hands off to Playground, and handles Back/Forward and reload', async () => {
    const dl = captureDownloads(env);
    const navCalls: string[] = [];
    vi.spyOn(router, 'go').mockImplementation((path) => {
      navCalls.push(path);
      router.route = parse(`#${path}`);
    });

    router.route = parse('#/models/m_fast_n');
    env.mount(() => <ModelPage />);
    const bar = await until(() => env.target.querySelector('[data-model-thresholds="operating-point"]'), 'operating point bar');
    expect(bar.textContent).toContain('Operating point');

    click(await until(() => env.target.querySelector<HTMLButtonElement>('[data-download-thresholds]'), 'download button'));
    await until(() => dl.files.length === 1, 'thresholds download');
    await until(() => env.target.querySelector('[data-model-thresholds="calibrated"]'), 'calibrated state');
    expect(dl.files[0]!.filename).toMatch(/-thresholds\.json$/);

    const model = await env.api.model('m_fast_n');
    const text = await dl.files[0]!.blob.text();
    const parsedFile = JSON.parse(text);
    expect(parsedFile.per_class.length).toBeGreaterThan(0);
    expect(parsedFile.per_class.every((c: { preds: number }) => Number.isInteger(c.preds) && c.preds > 0)).toBe(true);
    expect(parseThresholdsJson(text, model.classes).ok).toBe(true);

    click(q<HTMLButtonElement>('[data-apply-playground]', env.target));
    expect(navCalls).toHaveLength(1);
    expect(navCalls[0]).toContain('/playground?model=m_fast_n');
    expect(navCalls[0]).toContain(`conf=${parsedFile.global.best_conf}`);
    expect(navCalls[0]).toContain('pcc=');
    expect(Object.keys(perClassFromUrl(new URLSearchParams(navCalls[0]!.split('?')[1])) ?? {})).toHaveLength(parsedFile.per_class.length);
    expect(serializePerClassParam({ 0: 0.45 })).toBe('0:0.45');
    const defLink = playgroundPath({ model: 'm_fast_n', source: null, conf: 0.25, iou: 0.7, maxDet: 300, perClassConf: { 0: 0.45 } });
    expect(defLink).toContain('conf=0.25');
    expect(defLink).toContain('pcc=0%3A0.45');

    env.mount(() => <Playground />);
    await until(() => env.target.querySelector('[data-per-class-badge]')?.textContent?.trim() === `${parsedFile.per_class.length} overrides`, 'per-class badge');
    expect(toast.items.some((t) => t.title === 'Calibrated thresholds applied')).toBe(true);

    router.route = parse('#/playground?model=m_fast_n');
    await until(() => env.target.querySelector('[data-per-class-badge]')?.textContent?.trim() === 'Default', 'back clears pcc');
    expect(session.get()?.perClassConf).toEqual({});

    env.unmount();
    session.set({
      source: null, pred: null, runOn: 'server', conf: 0.8, iou: 0.7, maxDet: 300,
      perClassConf: { 0: 0.9 }, perClassModelId: 'm_other', perClassClasses: ['cat'],
      labels: true, scores: true, truth: false, hidden: [],
    });
    router.route = parse('#/playground?model=m_fast_n&conf=0.25&pcc=');
    env.mount(() => <Playground />);
    await until(() => session.get()?.perClassModelId === 'm_fast_n', 'explicit default link reload');
    expect(session.get()?.conf).toBe(0.25);
    expect(session.get()?.perClassConf).toEqual({});
  });

  it('preserves oversized (>1200 char) per-class threshold imports across navigate away and back instead of writing pcc=', async () => {
    vi.spyOn(router, 'go').mockImplementation((path) => { router.route = parse(`#${path}`); });
    const bigMap: Record<number, number> = {};
    for (let i = 0; i < 160; i++) bigMap[i] = Math.round((0.1 + (i % 80) * 0.01) * 100) / 100;
    expect(serializePerClassParam(bigMap)).toBeNull();
    const bigPath = playgroundPath({ model: 'm_fast_n', source: null, conf: 0.25, iou: 0.7, maxDet: 300, perClassConf: bigMap, explicitConf: true, explicitPerClass: true });
    expect(bigPath).not.toContain('pcc=');
    expect(bigPath).toContain('conf=0.25');

    router.route = parse('#/playground?model=m_fast_n&conf=0.25&pcc=');
    env.mount(() => <Playground />);
    click(await until(() => env.target.querySelector<HTMLButtonElement>('button.pc-toggle'), 'per-class toggle'));
    click(q<HTMLButtonElement>('[data-per-class-import-btn]', env.target));
    const ta = q<HTMLTextAreaElement>('textarea.pc-textarea', env.target);
    ta.value = JSON.stringify(bigMap);
    ta.dispatchEvent(new Event('input', { bubbles: true }));
    flushSync();
    click(q<HTMLButtonElement>('[data-per-class-apply]', env.target));
    await until(() => Object.keys(session.get()?.perClassConf ?? {}).length === 160, '160 overrides applied');

    await new Promise((r) => setTimeout(r, 360));
    flushSync();
    expect(router.route.query.has('pcc')).toBe(false);

    env.mount(() => <Playground />);
    await until(() => env.target.querySelector('[data-per-class-badge]')?.textContent?.trim() === '160 overrides', '160 overrides restored');
    expect(Object.keys(session.get()?.perClassConf ?? {})).toHaveLength(160);
  });
});
