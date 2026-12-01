// @vitest-environment happy-dom
// Unit & integration tests for Playground Inference Options (SAHI tiled inference & TTA):
// honest availability across demo / older server / live server `predict_options` / older WASM bundles,
// request cancellation & re-execution on mode/option toggles, timing metadata, and single/batch JSON exports.
import { flush as flushSync, signal } from 'fw';
import { afterEach, describe, expect, it, vi } from 'vitest';
import { hub } from '$lib/api/index';
import type { PredictOptions, Prediction } from '$lib/api/types';
import Playground from '../Playground';
import { isPredictionCutAt, needsCompletionAt } from './allCandidates';
import { batchPredKey, buildBatchJson } from './batch';
import { ALL, FETCH, type RunOn } from './predict';
import { session } from './session';
import type { Source } from './source';
import {
  btn,
  cleanupPlayground,
  click,
  clickTab,
  makeBatchItem,
  makeBox,
  makeCompareInput,
  makeDenseBoxes,
  makeFakeWasm,
  makeFileSource,
  makeLiveApi,
  makePred,
  mountPlaygroundView,
  mountView,
  openPlaygroundSample,
  sleep,
  until,
} from './testHelpers';
import { createCompareController } from './useCompare';
import { resolveInferenceAvailability, useInferenceOptions } from './useInferenceOptions';
import { predictionJson, whereLabel } from './viewState';

const pg = () => <Playground />;

async function openInfPanel(target: HTMLElement) {
  click(await until(() => target.querySelector<HTMLButtonElement>('[data-inference-options] button.inf-toggle'), 'inf toggle'));
  return until(() => target.querySelector('[role="radiogroup"][aria-label="Inference mode"]'), 'mode selector');
}

afterEach(cleanupPlayground);

describe('resolveInferenceAvailability & inference metadata', () => {
  it.each([
    { name: 'demo mode', input: { runOn: 'server' as const, isMock: true, browserOff: false, serverPredictOptions: true, wasmTiled: true, wasmTta: true }, expected: { sahi: false, tta: false }, notes: [/Demo mode/i] },
    { name: 'legacy server', input: { runOn: 'server' as const, isMock: false, browserOff: false, serverPredictOptions: false, wasmTiled: null, wasmTta: null }, expected: { sahi: false, tta: false }, notes: [/WebGPU or CPU/] },
    { name: 'modern server', input: { runOn: 'server' as const, isMock: false, browserOff: true, serverPredictOptions: true, wasmTiled: null, wasmTta: null }, expected: { sahi: true, tta: true, sahiReason: null, ttaReason: null, note: null }, notes: [] },
    { name: 'older WASM', input: { runOn: 'cpu' as const, isMock: false, browserOff: false, serverPredictOptions: false, wasmTiled: false, wasmTta: false }, expected: { sahi: false, tta: false }, notes: [/detectTiled/, /detectTta/] },
  ])('reports honest availability for $name', ({ input, expected, notes }) => {
    const res = resolveInferenceAvailability(input);
    expect(res).toMatchObject(expected);
    for (const pat of notes) expect(res.note).toMatch(pat);
  });

  it('reflects SAHI/TTA in whereLabel, single JSON export, batch cache keys, and batch JSON export', () => {
    const samplePred = makePred([makeBox(0, 'bolt', 0.91, 10, 20, 50, 60)], {
      model_id: 'm_1', image: { width: 1280, height: 720 }, backend: 'webgpu',
      inference: { mode: 'sahi', tile_size: 512, overlap: 0.2, full_image: true },
    });
    expect(whereLabel(samplePred)).toBe('browser · WebGPU · SAHI 512px');
    expect([batchPredKey('m_1', 'webgpu'), batchPredKey('m_1', 'webgpu', 'sahi:512:0.2:1')]).toEqual(['m_1|webgpu', 'm_1|webgpu|sahi:512:0.2:1']);
    expect(predictionJson(samplePred, true, samplePred.boxes, { conf: 0.25, iou: 0.7, maxDet: 300, o2o: false })?.inference).toEqual(samplePred.inference);

    const item = makeBatchItem({ id: 'b1', name: 'frame01.jpg', width: 1280, height: 720, pred: samplePred, predKey: 'm_1|webgpu|sahi:512:0.2:1', status: 'done' });
    const batch = buildBatchJson({
      items: [item], modelId: 'm_1', modelName: 'fasteners-n', runOn: 'webgpu',
      inference: samplePred.inference, filter: { conf: 0.25, iou: 0.7, maxDet: 300, o2o: false }, hidden: new Set(), classes: ['bolt'],
    });
    expect(batch.inference).toEqual(samplePred.inference);
  });
});

describe('Playground Inference Options UI & live server wiring', () => {
  it('sends SAHI tile and TTA payloads to live server with predict_options, updates timing strip and JSON, and aborts in-flight calls on toggle', async () => {
    const api = makeLiveApi(['run_cli', 'predict_options']);
    const seen: PredictOptions[] = [];
    const signals: (AbortSignal | undefined)[] = [];
    const origPredict = api.predict.bind(api);
    api.predict = vi.fn(async (input, opts, sig?: AbortSignal) => (seen.push(opts), signals.push(sig), origPredict(input, opts)));

    const { target } = await openPlaygroundSample(pg, { api, mode: 'live', features: ['run_cli', 'predict_options'] });
    expect(seen).toHaveLength(1);
    expect([seen[0]?.tile, seen[0]?.tta]).toEqual([undefined, undefined]);

    const modeGroup = await openInfPanel(target);
    btn(modeGroup, /^SAHI$/).click();
    await until(() => seen.length === 2, 'SAHI call');
    expect(seen[1]?.tile).toEqual({ tile_width: 640, tile_height: 640, overlap_x: 0.2, overlap_y: 0.2, full_image: true, max_det: 30_000 });
    expect(seen[1]?.max_det).toBe(30_000);
    await until(() => target.querySelector('section[aria-labelledby="pg-timing"]')?.textContent?.includes('SAHI 640px'), 'SAHI timing');

    btn(target.querySelector('[role="radiogroup"][aria-label="Tile size"]')!, /^512$/).click();
    await until(() => seen.length === 3, '512px SAHI call');
    expect(seen[2]?.tile?.tile_width).toBe(512);

    btn(modeGroup, /^TTA$/).click();
    await until(() => seen.length === 4, 'TTA call');
    expect(seen[3]?.tta).toEqual({ hflip: true, scales: [0.83, 1.0, 1.17], merge_iou: 0.7, max_det: 30_000 });
    await until(() => target.querySelector('section[aria-labelledby="pg-timing"]')?.textContent?.includes('TTA 3× + flip'), 'TTA timing');

    clickTab(target, 'JSON');
    const pre = await until(() => target.querySelector('#pg-panel pre'), 'JSON view');
    expect((JSON.parse((pre.textContent ?? '').replace(/\u00a0/g, ' ')) as { inference?: unknown }).inference).toEqual({ mode: 'tta', hflip: true, scales: [0.83, 1, 1.17] });

    api.predict = vi.fn((_input, _opts, sig?: AbortSignal) => (signals.push(sig), new Promise<Prediction>(() => {})));
    btn(modeGroup, /^SAHI$/).click();
    await until(() => signals.length === 5, 'in-flight SAHI request');
    expect(signals[4]!.aborted).toBe(false);
    click(btn(modeGroup, /^Standard$/));
    expect(signals[4]!.aborted).toBe(true);
  });

  it('disables SAHI and TTA on older servers, folo serve --mock (hub.serverMock), and when hub.features omits predict_options', async () => {
    const { target: t1, view } = mountPlaygroundView(pg, { mode: 'live', features: ['run_cli'] });
    const g1 = await openInfPanel(t1);
    expect([btn(g1, /^SAHI$/).disabled, btn(g1, /^TTA$/).disabled]).toEqual([true, true]);
    const note = t1.querySelector('.inf-note')!;
    expect(note.textContent).toMatch(/predict_options|does not support SAHI/i);
    expect(g1.getAttribute('aria-describedby')).toContain(note.id);
    view.unmount();

    const { target: t2 } = mountPlaygroundView(pg, { mode: 'live', features: ['run_cli', 'predict_options'], serverMock: true });
    const g2 = await openInfPanel(t2);
    expect([btn(g2, /^SAHI$/).disabled, btn(g2, /^TTA$/).disabled]).toEqual([true, true]);

    hub.serverMock = false;
    hub.features = ['run_cli'];
    flushSync();
    expect([btn(g2, /^SAHI$/).disabled, btn(g2, /^TTA$/).disabled]).toEqual([true, true]);
  });

  it('preserves SAHI mode across keepSession navigation without misattributing it to Standard', async () => {
    const api = makeLiveApi(['run_cli', 'predict_options']);
    const seen: PredictOptions[] = [];
    const origPredict = api.predict.bind(api);
    api.predict = vi.fn(async (input, opts) => (seen.push(opts), origPredict(input, opts)));

    const { target, view } = await openPlaygroundSample(pg, { api, mode: 'live', features: ['run_cli', 'predict_options'], waitForRows: false });
    await until(() => seen.length === 1, 'initial standard run');

    btn(await openInfPanel(target), /^SAHI$/).click();
    await until(() => seen.length === 2, 'SAHI run');
    await until(() => target.querySelector('section[aria-labelledby="pg-timing"]')?.textContent?.includes('SAHI 640px'), 'SAHI settled');

    view.unmount();
    const { target: t2, view: v2 } = mountPlaygroundView(pg, { api, mode: 'live', features: ['run_cli', 'predict_options'] });
    await until(() => t2.querySelector('#pg-panel tbody tr'), 'restored SAHI detections');
    expect(t2.querySelector('[data-inference-options] .inf-badge')?.textContent).toBe('SAHI 640px');
    expect(seen).toHaveLength(2);

    btn(await openInfPanel(t2), /^Standard$/).click();
    await until(() => seen.length === 3, 'standard re-run');
    expect([seen[2]?.tile, seen[2]?.tta]).toEqual([undefined, undefined]);
    await until(() => session.get()?.pred !== null, 'standard saved');

    const cur = session.get()!;
    v2.unmount();
    session.set({
      ...cur,
      inference: { mode: 'sahi', tile: { tileSize: 640, overlap: 0.2, fullImage: true }, tta: { hflip: true, scales: [0.83, 1, 1.17] } },
      pred: { ...cur.pred!, inference: { mode: 'sahi', tile_size: 640, overlap: 0.2, full_image: true } },
    });
    mountPlaygroundView(pg, { api, mode: 'live', features: ['run_cli'] });
    await until(() => seen.length === 4, 're-run as standard');
    expect([seen[3]?.tile, seen[3]?.tta]).toEqual([undefined, undefined]);
  });

  it('does not replay dense SAHI/TTA results (>1,000 boxes) and still reports a 30,000-box cap honestly', async () => {
    const denseSahi = makePred(makeDenseBoxes(FETCH.max_det + 200, { step: 0.00001, spread: false, name: 'bolt' }), {
      model_id: 'm_hard_s', image: { width: 640, height: 640 }, inference: { mode: 'sahi', tile_size: 640, overlap: 0.2, full_image: true },
    });
    const cappedSahi = { ...denseSahi, boxes: makeDenseBoxes(ALL.max_det, { step: 0.00001, spread: false, name: 'bolt' }) };

    expect([isPredictionCutAt(denseSahi, 0.01), needsCompletionAt(denseSahi, 0.01), isPredictionCutAt(cappedSahi, 0.01), needsCompletionAt(cappedSahi, 0.01)]).toEqual([false, false, true, false]);

    const api = makeLiveApi(['run_cli', 'predict_options']);
    const seen: PredictOptions[] = [];
    const origPredict = api.predict.bind(api);
    api.predict = vi.fn(async (input, opts) => (seen.push(opts), opts.tile ? denseSahi : origPredict(input, opts)));

    const { target } = await openPlaygroundSample(pg, { api, mode: 'live', features: ['run_cli', 'predict_options'], path: '#/playground?model=m_hard_s&conf=0.01', waitForRows: false });
    await until(() => seen.length === 1, 'initial run');
    btn(await openInfPanel(target), /^SAHI$/).click();
    await until(() => seen.length === 2, 'single SAHI run');
    await until(() => target.querySelector('section[aria-labelledby="pg-timing"]')?.textContent?.includes('SAHI 640px'), 'SAHI settled');
    await sleep(60);
    flushSync();
    expect(seen).toHaveLength(2);
    expect(seen[1]?.max_det).toBe(ALL.max_det);
  });

  it('does not loop Compare Model B browser weights downloads when ETag is absent under SAHI', async () => {
    const api = makeLiveApi(['run_cli', 'predict_options']);
    let downloads = 0;
    api.modelWeightsTag = vi.fn(async () => null);
    api.modelWeights = vi.fn(async () => (++downloads, new ArrayBuffer(16)));
    hub.api = api;
    hub.features = ['run_cli', 'predict_options'];
    hub.mode = 'live';

    const wasm = makeFakeWasm({
      detectTiled: ({ backend, modelId }) =>
        makePred([makeBox(0, 'bolt', 0.9, 1, 1, 5, 5)], { model_id: modelId, image: { width: 10, height: 10 }, device: 'cpu', backend }),
    });
    const engine = wasm.makeEngine();
    const runOnA = signal<RunOn>('server');
    let cmp!: ReturnType<typeof createCompareController>;
    const catalog = await api.models();
    const modelA = { ...catalog[0]!, id: 'm_a', name: 'A', classes: ['bolt'] };
    const modelB = { ...catalog[0]!, id: 'm_b', name: 'B', classes: ['bolt'] };

    mountView(() => {
      const inf = useInferenceOptions({
        runOn: runOnA, compareRunOn: () => (cmp?.compare.get() ? cmp.runOnB.get() : null),
        engine, browserOff: () => null, serverPredictOptions: () => true,
      });
      inf.setMode('sahi');
      cmp = createCompareController(makeCompareInput({
        engine, ranked: () => [modelA, modelB], modelA: () => modelA, runOnA,
        source: signal<Source | null>(makeFileSource('a.png', { width: 10, height: 10 })),
        classesA: () => ['bolt'], inferenceFor: inf.effectiveFor,
      }));
      cmp.runOnB.set('cpu');
      cmp.compare.set(true);
      return <div />;
    });

    await until(() => cmp.predB.get()?.boxes.length === 1, 'Compare Model B SAHI prediction');
    await sleep(60);
    flushSync();
    expect(downloads).toBe(1);
    expect(wasm.getTiledRuns()).toBe(1);
    expect(cmp.predB.get()?.inference?.mode).toBe('sahi');
  });
});
