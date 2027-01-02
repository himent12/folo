// @vitest-environment happy-dom
// Playground Compare A/B, Export, SAHI/TTA Inference Options, per-class thresholds, candidate floors, and browser INT8 precision tests.
import { createRoot, effect, flush as flushSync, signal } from 'fw';
import { afterEach, describe, expect, it, vi } from 'vitest';
import { hub } from '$lib/api/index';
import { MockApi } from '$lib/api/mock';
import type { PredictOptions, Prediction } from '$lib/api/types';
import { filterDetections } from '$lib/detect/nms';
import { BrowserEngine } from '$lib/inference/browser';
import { router } from '$lib/router';
import { pendingBlobRevokeCount, revokePendingBlobUrls } from '$lib/tableExport';
import { resolveInferenceAvailability, useInferenceOptions } from './InferenceOptions';
import { exportThresholdsJson, mapPerClassConfToClasses, normalizePerClassConf, parseThresholdsJson, type PerClassConfMap } from './perClassConf';
import { areDefaultThresholds, predictionJson, whereLabel } from './playgroundState';
import {
  ALL, ask, askAllWhenCut, askWithFloors, browserWeightsFormat, FETCH, isPredictionCutAt, loosePerClassFloor,
  needsCandidateRefresh, needsCompletionAt, needsPerClassFloorRefresh, recordFetchedFloors, serverFetchConf,
  sourceImageKey, useSinglePredict, type RunOn, type Source,
} from './predict';
import { PerClassThresholds } from './Rail';
import ResultsPanel, { PlaygroundTiming } from './ResultsPanel';
import { session } from './session';
import {
  btn, cleanupPlayground, click, clickTab, findBtn, makeBatchItem, makeBatchSessionInput, makeBox, makeCompareInput,
  makeDeferred, makeDenseBoxes, makeDetectorInfo, makeFakeWasm, makeFileSource, makeLiveApi, makePred,
  makeSinglePredictInput, makeTrackingInput, mockCanvas2d, mockDownloads, mountPlaygroundView, mountView,
  openPlaygroundSample, PNG_1X1, q, qa, setInput, sleep, textOf, until, type MountOpts,
} from './testHelpers';
import { useTracking } from './tracking';
import { batchPredKey, batchQaCounts, buildBatchCsvRows, buildBatchJson, filterBatchBoxes, useBatchSession } from './useBatchSession';
import { comparePredictionJson, createCompareController, summarizeComparison } from './useCompare';

const openCompare = (opts: MountOpts & { waitForRows?: boolean } = {}) => openPlaygroundSample({ path: '#/playground?model=m_hard_s', syncHistory: true, ...opts });
async function openInfPanel(target: HTMLElement) {
  click(await until(() => target.querySelector<HTMLButtonElement>('[data-inference-options] button.inf-toggle'), 'inf toggle'));
  return until(() => target.querySelector('[role="radiogroup"][aria-label="Inference mode"]'), 'mode selector');
}

afterEach(cleanupPlayground);

describe('Playground: Compare A/B, Export & Inference Options (SAHI / TTA)', () => {
  it('toggles Compare A/B, drags Split divider, swaps without refetching, and retries Model B', async () => {
    const { target, predictSpy } = await openCompare();
    const cmpBtn = btn(target, 'Compare A/B'); click(cmpBtn);
    await until(() => target.querySelector('[data-compare-view="side-by-side"]') && predictSpy.mock.calls.length === 2, 'side-by-side + Model B');
    expect(target.querySelector('#pg-compare-summary')?.textContent).toContain('A/B Summary');

    click(btn(target, /^Split$/, '[role="radio"]'));
    const divider = await until(() => target.querySelector<HTMLElement>('.split-divider[role="slider"]'), 'split divider');
    divider.dispatchEvent(new KeyboardEvent('keydown', { key: 'ArrowRight', shiftKey: true, bubbles: true })); flushSync();
    expect(divider.getAttribute('aria-valuenow')).toBe('60');
    const surface = divider.parentElement!;
    vi.spyOn(surface, 'getBoundingClientRect').mockReturnValue(new DOMRect(16, 50, 300, 220));
    for (const [key, start, x] of [['Home', 0, 40], ['End', 100, 292]] as const) {
      divider.dispatchEvent(new KeyboardEvent('keydown', { key, bubbles: true })); flushSync();
      divider.dispatchEvent(new PointerEvent('pointerdown', { pointerId: 2, clientX: x, button: 0, bubbles: true })); flushSync();
      window.dispatchEvent(new PointerEvent('pointermove', { pointerId: 2, clientX: ((start === 0 ? 316 : 16) + x) / 2 })); flushSync();
      expect(divider.getAttribute('aria-valuenow')).toBe('50'); window.dispatchEvent(new PointerEvent('pointerup', { pointerId: 2 }));
    }

    click(btn(target, /^Side by side$/, '[role="radio"]'));
    const stage = await until(() => target.querySelector('[data-compare-view="side-by-side"]'), 'side-by-side');
    click(q<HTMLButtonElement>(target, '[data-zoom="in"]')); expect(target.querySelector('.zoom-pct')?.textContent).toBe('150%');
    const selects = () => qa<HTMLSelectElement>(target, 'aside.rail select'), [a0, b0] = selects().map((s) => s.value), callsBefore = predictSpy.mock.calls.length;
    click(q<HTMLButtonElement>(target, 'button[aria-label="Swap Model A and Model B"]'));
    expect([selects().map((s) => s.value), router.route.query.get('model'), router.route.query.get('modelB')]).toEqual([[b0, a0], b0, a0]);
    await sleep(); expect(predictSpy.mock.calls.length).toBe(callsBefore);
    for (const sel of selects()) { sel.focus(); setInput(sel, [...sel.options].find((o) => o.value !== sel.value)!.value, 'change'); expect(document.activeElement).toBe(sel); }
    expect(target.querySelector('[data-compare-view="side-by-side"]')).toBe(stage);
    click(btn(target, 'Compare A/B')); expect(target.querySelector('[data-compare-view]')).toBeNull();
  });

  it('retries failed Model B prediction in Compare A/B', async () => {
    const api = new MockApi('normal', 0); api.imageUrl = async () => PNG_1X1;
    const origPredict = api.predict.bind(api); let failB = true;
    api.predict = async (input, opts) => (opts.model_id === 'm_shapes_n' && failB ? Promise.reject(new Error('Model B offline')) : origPredict(input, opts));
    const s1 = await openCompare({ api, path: '#/playground?model=m_hard_s&compare=1&modelB=m_shapes_n', waitForRows: false });
    const retryB = await until(() => findBtn(s1.target, 'Retry B'), 'Retry B');
    click(btn(s1.target, 'Model B', '[role="radio"]')); click(q<HTMLButtonElement>(s1.target, '#pg-json'));
    await until(() => s1.target.querySelector('#pg-panel pre'), 'compare JSON while B failed');
    failB = false; retryB.click(); await until(() => s1.target.querySelector('.ab-sum .delta') !== null, 'delta restored');
  });

  it('filters class diff pills, exports Side-by-side PNG & Compare JSON, and hides unsynced video comparisons', async () => {
    const sDiff = await openCompare({
      path: '#/playground?model=m_hard_s&compare=1&modelB=m_shapes_n&view=split', waitForRows: false,
      predict: async (_, opts) => makePred(opts.model_id === 'm_hard_s' ? [makeBox(0, 'circle', 0.92, 10, 10, 60, 60), makeBox(1, 'square', 0.86, 70, 10, 120, 60)] : [makeBox(0, 'circle', 0.95, 12, 12, 62, 62), makeBox(2, 'triangle', 0.88, 140, 20, 190, 70)], { model_id: opts.model_id }),
    });
    const diffStrip = await until(() => sDiff.target.querySelector<HTMLElement>('[data-class-diff]'), 'class diff');
    const pills = qa<HTMLButtonElement>(diffStrip, 'button.diff-pill'), clsNames = () => qa(sDiff.target, '.cls-table tbody td.lead .truncate').map(textOf);
    expect(pills.map(textOf)).toEqual(['Both 1', 'Only A 1', 'Only B 1']);
    click(pills[1]!); expect(clsNames()).toEqual(['square']); click(pills[1]!); expect(clsNames().sort()).toEqual(['circle', 'square', 'triangle']);
    const canvas = mockCanvas2d(); vi.stubGlobal('createImageBitmap', async () => ({ width: 640, height: 480, close: () => {} }));
    const dl = mockDownloads('blob:cmp-summary/');
    btn(sDiff.target, 'Side-by-side PNG', '[data-compare-export] button').click();
    await vi.waitFor(() => expect(dl.downloads).toHaveLength(1));
    expect([/\.png$/.test(dl.downloads[0]!.filename), Number(canvas.drawImageCalls[1]?.[0]) > 640]).toEqual([true, true]); revokePendingBlobUrls();
    click(btn(sDiff.target, 'Compare JSON', '[data-compare-export] button'));
    const parsed = JSON.parse(await dl.blobs.at(-1)!.text());
    expect([parsed.mode, parsed.comparison.class_diff, pendingBlobRevokeCount()]).toEqual(['compare', { both: ['circle'], only_a: ['square'], only_b: ['triangle'] }, 1]);
    revokePendingBlobUrls();
    click(pills[1]!); clickTab(sDiff.target, 'Classes'); click(await until(() => findBtn(sDiff.target, 'square', '#pg-panel ul.counts button'), 'square'));
    expect([pills[1]!.disabled, pills[1]!.getAttribute('aria-pressed')]).toEqual([true, 'false']);
    cleanupPlayground();

    const unsynced = signal(false), predA = signal(makePred([makeBox(0, 'circle', 0.9)], { model_id: 'm_a' }));
    const src = signal<Source | null>(makeFileSource('frame.jpg', { url: 'blob:video-frame-1', width: 640, height: 480 }));
    const engine = new BrowserEngine(), srcKey = sourceImageKey(src.get()!); let dispose!: () => void;
    try {
      const ctrl = createRoot((d) => {
        dispose = d;
        const c = createCompareController(makeCompareInput({
          engine, predA: predA as never, predSourceKeyA: signal<string | null>(srcKey),
          resultA: () => ({ boxes: [...predA.get().boxes], ms: 1 }), rowsA: () => predA.get().boxes.map((b, i) => ({ b, i })),
          source: src, isUnsyncedVideoPreview: () => unsynced.get(),
        }));
        c.predB.set(makePred([makeBox(0, 'circle', 0.85, 12, 12, 52, 52)], { model_id: 'm_b' })); c.predBSourceKey.set(srcKey); return c;
      });
      expect([ctrl.summary.get().classDiff, Boolean(ctrl.compareJson.get())]).toEqual([{ both: ['circle'], onlyA: [], onlyB: [] }, true]);
      unsynced.set(true); flushSync(); expect(ctrl.summary.get()).toMatchObject({ classDiff: null, countA: null, countB: null }); expect(ctrl.compareJson.get()).toBeNull();
    } finally { dispose?.(); engine.dispose(); }
  });

  it('reports SAHI/TTA availability, wires live payloads/aborts/keepSession/dense caps, and avoids ETag-less Compare download loops', async () => {
    for (const { input, expected, notes } of [
      { input: { runOn: 'server' as const, isMock: true, browserOff: false, serverPredictOptions: true, wasmTiled: true, wasmTta: true }, expected: { sahi: false, tta: false }, notes: [/Demo mode/i] },
      { input: { runOn: 'server' as const, isMock: false, browserOff: false, serverPredictOptions: false, wasmTiled: null, wasmTta: null }, expected: { sahi: false, tta: false }, notes: [/WebGPU or CPU/] },
      { input: { runOn: 'server' as const, isMock: false, browserOff: true, serverPredictOptions: true, wasmTiled: null, wasmTta: null }, expected: { sahi: true, tta: true, note: null }, notes: [] },
      { input: { runOn: 'cpu' as const, isMock: false, browserOff: false, serverPredictOptions: false, wasmTiled: false, wasmTta: false }, expected: { sahi: false, tta: false }, notes: [/detectTiled/, /detectTta/] },
    ]) {
      const res = resolveInferenceAvailability(input); expect(res).toMatchObject(expected);
      for (const pat of notes) expect(res.note).toMatch(pat);
    }

    const samplePred = makePred([makeBox(0, 'bolt', 0.91, 10, 20, 50, 60)], { model_id: 'm_1', image: { width: 1280, height: 720 }, backend: 'webgpu', inference: { mode: 'sahi', tile_size: 512, overlap: 0.2, full_image: true } });
    expect([whereLabel(samplePred), batchPredKey('m_1', 'webgpu', 'sahi:512:0.2:1'), predictionJson(samplePred, true, samplePred.boxes, { conf: 0.25, iou: 0.7, maxDet: 300, o2o: false })?.inference]).toEqual(['browser · WebGPU · SAHI 512px', 'm_1|webgpu|sahi:512:0.2:1', samplePred.inference]);

    const api = makeLiveApi(['run_cli', 'predict_options']), seen: PredictOptions[] = [], signals: (AbortSignal | undefined)[] = [], origPredict = api.predict.bind(api);
    api.predict = vi.fn(async (input, opts, sig?: AbortSignal) => (seen.push(opts), signals.push(sig), origPredict(input, opts)));
    const { target, view } = await openPlaygroundSample({ api, mode: 'live', features: ['run_cli', 'predict_options'] });
    const modeGroup = await openInfPanel(target);
    btn(modeGroup, /^SAHI$/).click(); await until(() => seen.length === 2, 'SAHI');
    expect([seen[1]?.tile, seen[1]?.max_det]).toEqual([{ tile_width: 640, tile_height: 640, overlap_x: 0.2, overlap_y: 0.2, full_image: true, max_det: 30_000 }, 30_000]);
    await until(() => target.querySelector('section[aria-labelledby="pg-timing"]')?.textContent?.includes('SAHI 640px'), 'SAHI timing');
    btn(q(target, '[role="radiogroup"][aria-label="Tile size"]'), /^512$/).click(); await until(() => seen.length === 3, '512px'); expect(seen[2]?.tile?.tile_width).toBe(512);
    btn(modeGroup, /^TTA$/).click(); await until(() => seen.length === 4, 'TTA');
    expect(seen[3]?.tta).toEqual({ hflip: true, scales: [0.83, 1.0, 1.17], merge_iou: 0.7, max_det: 30_000 });
    await until(() => target.querySelector('section[aria-labelledby="pg-timing"]')?.textContent?.includes('TTA 3× + flip'), 'TTA timing');
    api.predict = vi.fn((_, __, sig?: AbortSignal) => (signals.push(sig), new Promise<Prediction>(() => {})));
    btn(modeGroup, /^SAHI$/).click(); await until(() => signals.length === 5, 'in-flight SAHI');
    click(btn(modeGroup, /^Standard$/)); expect(signals[4]!.aborted).toBe(true);
    view.unmount(); cleanupPlayground();

    const sOld = mountPlaygroundView({ mode: 'live', features: ['run_cli'] }), g1 = await openInfPanel(sOld.target);
    expect([btn(g1, /^SAHI$/).disabled, btn(g1, /^TTA$/).disabled]).toEqual([true, true]);
    cleanupPlayground();

    const denseSahi = makePred(makeDenseBoxes(FETCH.max_det + 200, { step: 0.00001, spread: false, name: 'bolt' }), { model_id: 'm_hard_s', image: { width: 640, height: 640 }, inference: { mode: 'sahi', tile_size: 640, overlap: 0.2, full_image: true } });
    expect([isPredictionCutAt(denseSahi, 0.01), needsCompletionAt(denseSahi, 0.01), isPredictionCutAt({ ...denseSahi, boxes: makeDenseBoxes(ALL.max_det, { step: 0.00001, spread: false, name: 'bolt' }) }, 0.01)]).toEqual([false, false, true]);

    const apiCmp = makeLiveApi(['run_cli', 'predict_options']); let downloads = 0;
    apiCmp.modelWeightsTag = vi.fn(async () => null); apiCmp.modelWeights = vi.fn(async () => (++downloads, new ArrayBuffer(16)));
    hub.api = apiCmp; hub.features = ['run_cli', 'predict_options']; hub.mode = 'live';
    const wasm = makeFakeWasm({ detectTiled: ({ backend, modelId }) => makePred([makeBox(0, 'bolt', 0.9, 1, 1, 5, 5)], { model_id: modelId, image: { width: 10, height: 10 }, device: 'cpu', backend }) });
    const engine = wasm.makeEngine(), runOnA = signal<RunOn>('server'), catalog = await apiCmp.models();
    const modelA = { ...catalog[0]!, id: 'm_a', name: 'A', classes: ['bolt'] }, modelB = { ...catalog[0]!, id: 'm_b', name: 'B', classes: ['bolt'] };
    let cmp!: ReturnType<typeof createCompareController>;
    mountView(() => {
      const inf = useInferenceOptions({ runOn: runOnA, compareRunOn: () => (cmp?.compare.get() ? cmp.runOnB.get() : null), engine, browserOff: () => null, serverPredictOptions: () => true });
      inf.setMode('sahi');
      cmp = createCompareController(makeCompareInput({ engine, ranked: () => [modelA, modelB], modelA: () => modelA, runOnA, source: signal<Source | null>(makeFileSource('a.png', { width: 10, height: 10 })), classesA: () => ['bolt'], inferenceFor: inf.effectiveFor }));
      cmp.runOnB.set('cpu'); cmp.compare.set(true); return <div />;
    });
    await until(() => cmp.predB.get()?.boxes.length === 1, 'Compare Model B SAHI'); await sleep(40); flushSync();
    expect([downloads, wasm.getTiledRuns(), cmp.predB.get()?.inference?.mode]).toEqual([1, 1, 'sahi']);
  });
});

describe('Per-class confidence thresholds, candidate floors, ByteTrack thresholds & browser INT8 precision', () => {
  const classes = ['person', 'bicycle', 'car'];
  const pred = makePred([makeBox(0, 'circle', 0.55), makeBox(1, 'square', 0.35, 80, 80, 120, 120)]);

  it('imports/exports threshold JSON, wires Batch QA/Compare/BrowserEngine, and refreshes sub-0.01 floors', async () => {
    const cal = JSON.stringify({ global: { best_conf: 0.4, best_f1: 0.78 }, per_class: [{ class: 0, best_conf: 0.25, best_f1: 0.85 }, { class: 2, best_conf: 0.65, best_f1: 0.91 }] });
    expect(parseThresholdsJson(cal, classes)).toEqual({ ok: true, globalConf: 0.4, perClassConf: { 0: 0.25, 2: 0.65 }, confInclusive: true, appliedCount: 2, warnings: [] });
    const exported = exportThresholdsJson(0.4, { 0: 0.25, 2: 0.65 }, classes);
    expect(parseThresholdsJson(JSON.stringify(exported), classes)).toMatchObject({ ok: true, globalConf: 0.4, perClassConf: { 0: 0.25, 2: 0.65 } });
    expect([parseThresholdsJson('{"0": 0.4, "2": 0.72}', classes), parseThresholdsJson('{"person": 0.35, "Car": 0.8}', classes)]).toMatchObject([
      { ok: true, perClassConf: { 0: 0.4, 2: 0.72 } }, { ok: true, perClassConf: { 0: 0.35, 2: 0.8 } },
    ]);
    for (const bad of ['{"0": 1.2}', '{"-1": 0.5}', '{"unknown_cls": 0.5}', '{"0": 0.4, "person": 0.6}']) expect(parseThresholdsJson(bad, classes).ok).toBe(false);
    expect([mapPerClassConfToClasses({ 0: 0.4, 2: 0.8 }, ['circle', 'square', 'triangle'], ['triangle', 'circle', 'star']), areDefaultThresholds(0.25, 0.7, 300, false, { 0: 0.4 })]).toEqual([{ 0: 0.8, 1: 0.4 }, false]);

    const item = makeBatchItem({ id: 'b1', name: 'frame1.jpg', pred, predKey: 'm1|server', status: 'done' });
    const filter = { conf: 0.25, iou: 0.7, maxDet: 300, o2o: false, perClassConf: { 0: 0.7, 1: 0.3 } };
    const boxesA = filterBatchBoxes(pred, filter, new Set());
    expect([boxesA.map((b) => b.name), batchQaCounts([item], filter, new Set(), ['circle', 'square']).withDetections, buildBatchCsvRows({ items: [item], filter, hidden: new Set() }).length]).toEqual([['square'], 1, 1]);
    expect(buildBatchJson({ items: [item], modelId: 'm1', modelName: 'shapes-n', runOn: 'server', filter, hidden: new Set(), classes: ['circle', 'square'] }).filter).toMatchObject({ per_class_conf: { '0': 0.7, '1': 0.3 } });
    expect(comparePredictionJson({ view: 'side-by-side', predA: pred, predB: pred, hasResultA: true, hasResultB: true, boxesA, boxesB: pred.boxes, modelAName: 'A', modelBName: 'B', runOnA: 'server', runOnB: 'server', o2oA: false, o2oB: false, filter: { conf: 0.25, iou: 0.7, maxDet: 300, perClassConf: { 0: 0.7, 1: 0.3 } }, summary: summarizeComparison({ boxesA, boxesB: pred.boxes, predA: pred, predB: pred }) })?.comparison.class_diff?.only_b).toEqual(['circle']);
    expect([browserWeightsFormat('cpu', 'int8'), browserWeightsFormat('cpu', 'f32'), browserWeightsFormat('webgpu', 'int8')]).toEqual(['stored', 'f16', 'f16']);

    const api = new MockApi('normal', 0); Object.defineProperty(api, 'mock', { value: false });
    const tagFormats: (string | undefined)[] = [];
    api.modelWeightsTag = async (_id, _sig, fmt) => (tagFormats.push(fmt), `"etag-${fmt}"`); api.modelWeights = async () => new ArrayBuffer(16);
    const wasm = makeFakeWasm({ detect: ({ backend, modelId }) => ({ ...pred, model_id: modelId, backend }) }), engine = wasm.makeEngine(), src = makeFileSource('a.png', { width: 1, height: 1 });
    await ask({ api, engine, model: 'm1', source: src, on: 'cpu', file: null, options: FETCH, perClassConf: { 0: 0.6 }, confInclusive: true, precision: 'int8', signal: new AbortController().signal });
    await ask({ api, engine, model: 'm1', source: src, on: 'webgpu', file: null, options: FETCH, precision: 'auto', signal: new AbortController().signal });
    expect([wasm.detectOpts[0], engine.info?.precision, tagFormats]).toEqual([{ conf: 0.01, iou: 1, maxDet: 1000, perClassConf: { 0: 0.6 }, confInclusive: true }, 'int8', ['stored', undefined]]);

    expect([loosePerClassFloor({ 0: 0.8, 1: 0.005 }), serverFetchConf(0.25), serverFetchConf(0.005) < 0.005]).toEqual([{ 1: 0.005 }, 0.01, true]);
    const serverPred = makePred([makeBox(0, 'circle', 0.5, 0, 0, 10, 10)], { image: { width: 100, height: 100 } });
    recordFetchedFloors(serverPred, 0.01, undefined, false);
    expect([needsPerClassFloorRefresh(serverPred, 0.25, { 0: 0.005 }), needsCandidateRefresh(serverPred, 0.25, { 0: 0.005 }, 'server')!.fetchConf < 0.005]).toEqual([true, true]);

    const gate = makeDeferred(), refreshed = { ...serverPred, boxes: [...serverPred.boxes, makeBox(0, 'circle', 0.005, 20, 20, 30, 30)] };
    let calls = 0; api.predict = async (_input, opts) => { calls++; await gate.promise; return { ...refreshed, model_id: opts.model_id }; };
    hub.api = api; hub.mode = 'live';
    const dummyEngine = new BrowserEngine(async () => { throw new Error('unused'); });
    const predSig = signal<Prediction | null>(serverPred), confSig = signal(0.25), pccSig = signal<PerClassConfMap>({ 0: 0.005 });
    const dispose = createRoot((d) => (askAllWhenCut({ pred: predSig, conf: () => confSig.get(), perClassConf: () => pccSig.get(), model: () => 'm1', source: () => makeFileSource(), runOn: () => 'server', file: () => null, busy: () => false, engine: dummyEngine, weightsMissing: () => {} }), d));
    flushSync(); expect(calls).toBe(1); gate.resolve(); await vi.waitFor(() => expect(predSig.peek()?.boxes).toHaveLength(2)); dispose();

    const predictConfs: number[] = [];
    api.predict = async (_, opts) => (predictConfs.push(opts.conf ?? 0.01), makePred((opts.conf ?? 0.01) < 0.005 ? [makeBox(0, 'circle', 0.005, 10, 10, 40, 40)] : [], { model_id: opts.model_id, image: { width: 100, height: 100 } }));
    const perClassConf = signal<PerClassConfMap>({}); let batch!: ReturnType<typeof useBatchSession>;
    const disposeB = createRoot((d) => ((batch = useBatchSession(makeBatchSessionInput({ engine: dummyEngine, perClassConf }))), d));
    batch.items.set([makeBatchItem({ id: '1', url: 'blob:1' }), makeBatchItem({ id: '2', url: 'blob:2' })]);
    await batch.runAll(); perClassConf.set({ 0: 0.005 }); flushSync(); expect(batch.canRunAll.get()).toBe(true);
    await batch.runAll(); expect([predictConfs.length, predictConfs[2]! < 0.005, batch.items.peek().every((i) => i.pred?.boxes.length === 1)]).toEqual([4, true, true]);
    disposeB(); dummyEngine.dispose();
  });

  it('passes lowMap floors to WASM, applies ByteTrack per-class thresholds, guards INT8 local .folo/fallback, and filters live UI', async () => {
    const api = new MockApi('normal', 0); Object.defineProperty(api, 'mock', { value: false });
    api.modelWeightsTag = async () => '"etag-v1"'; api.modelWeights = async () => new ArrayBuffer(16); hub.api = api; hub.mode = 'live';
    const rawBoxes = [makeBox(0, 'circle', 0.9, 10, 10, 40, 40), makeBox(0, 'circle', 0.5, 60, 10, 90, 40), makeBox(1, 'square', 0.005, 10, 60, 40, 90)];
    const wasm = makeFakeWasm({ detect: ({ backend, modelId, opts }) => makePred(filterDetections(rawBoxes, { conf: opts?.conf ?? 0.01, iou: opts?.iou ?? 1, maxDet: opts?.maxDet ?? 1000, perClassConf: opts?.perClassConf }), { model_id: modelId, backend, device: backend === 'webgpu' ? 'gpu:0' : 'cpu' }) });
    const engine = wasm.makeEngine(), mixed = await askWithFloors({ engine, model: 'm1', source: makeFileSource('b.png', { width: 10, height: 10 }), on: 'cpu', file: null, conf: 0.25, perClassConf: { 0: 0.8, 1: 0.005 }, signal: new AbortController().signal });
    expect([wasm.detectOpts[0], mixed.boxes.map((b) => [b.class, b.score])]).toEqual([{ iou: 1, conf: 0.01, maxDet: 1000, perClassConf: { 1: 0.005 }, confInclusive: true }, [[0, 0.9], [0, 0.5], [1, 0.005]]]);

    const wasmT = makeFakeWasm({ withTracker: true, trackerMode: 'passthrough' });
    const predT = signal<Prediction | null>(null), frameSeq = signal(1), confT = signal(0.25), pccT = signal<PerClassConfMap>({ 0: 0.7 });
    let tracking!: ReturnType<typeof useTracking>;
    const dTr = createRoot((d) => ((tracking = useTracking(makeTrackingInput({ engine: wasmT.makeEngine(), mediaMode: () => 'webcam', mediaKey: () => 'webcam:1', frameKey: () => `webcam:1:${frameSeq.get()}`, classes: () => ['person', 'car'], pred: () => predT.get(), conf: () => confT.get(), perClassConf: () => pccT.get(), iou: () => 0.7, maxDet: () => 300 }))), d));
    tracking.setEnabled(true); flushSync(); await vi.waitFor(() => expect(wasmT.spy.created).toHaveLength(1));
    predT.set(makePred([makeBox(0, 'person', 0.5, 0, 0, 50, 50), makeBox(0, 'person', 0.85, 100, 0, 150, 50), makeBox(1, 'car', 0.4, 200, 0, 260, 50)])); flushSync();
    expect(wasmT.spy.updates[0]?.map((b) => Math.round(b.score * 1000))).toEqual([850, 400]);
    pccT.set({ 1: 0.005 }); flushSync(); await vi.waitFor(() => expect(wasmT.spy.created.at(-1)).toMatchObject({ highThresh: 0.005, lowThresh: 0.005, newTrackThresh: 0.005 })); dTr();

    const validBytes = new Uint8Array([2, 0, 0, 0, 0, 0, 0, 0, 0x7b, 0x7d]);
    const failEngine = makeFakeWasm({ loadError: new Error('checkpoint has no int8 quantization metadata') }).makeEngine();
    const dropLocal = vi.fn(), error = signal<unknown>(null);
    const d1 = createRoot((d) => (useSinglePredict(makeSinglePredictInput({ engine: failEngine, localWeights: signal(new Map([['m1', new File([validBytes], 'quant.folo')]])), error, dropLocal, precision: () => 'int8' })), d));
    flushSync(); await vi.waitFor(() => expect(error.peek()).toBeTruthy()); expect([dropLocal.mock.calls.length, String(error.peek())]).toEqual([0, expect.stringContaining('int8')]); d1();
    const headerGate = makeDeferred(); let headerStarted = false, cancelSingle = () => {};
    const slowFolo = new File([validBytes], 'slow.folo'); slowFolo.slice = (() => ((headerStarted = true), { arrayBuffer: () => headerGate.promise.then(() => validBytes.buffer) } as Blob)) as File['slice'];
    const abortErr = signal<unknown>(null), abortPred = signal(false), abortDrop = vi.fn();
    const dAbort = createRoot((d) => (useSinglePredict(makeSinglePredictInput({ engine: failEngine, localWeights: signal(new Map([['m1', slowFolo]])), predicting: abortPred, error: abortErr, dropLocal: abortDrop, precision: () => 'int8', onRegisterAbort: (fn) => (cancelSingle = fn) })), d));
    flushSync(); await vi.waitFor(() => expect(headerStarted).toBe(true)); cancelSingle(); headerGate.resolve(); await Promise.resolve();
    expect([abortPred.peek(), abortErr.peek(), abortDrop.mock.calls.length]).toEqual([false, null, 0]); dAbort();

    const engFb = makeFakeWasm({ info: ({ backend, modelId, precision }) => makeDetectorInfo({ backend, device: backend === 'webgpu' ? 'gpu:0' : 'cpu', precision: backend === 'webgpu' && precision === 'int8' ? 'f32' : ((precision ?? 'int8') as 'int8' | 'f32'), precisionFallback: backend === 'webgpu' && precision === 'int8' ? 'int8 runs on CPU; using f32 on WebGPU' : null, modelId }) }).makeEngine();
    const pWebgpuFb = await engFb.predict({ modelId: 'mA', file: null, download: async () => new Uint8Array([1]).buffer, tag: '"v1"', backend: 'webgpu', precision: 'int8', image: async () => new Blob(), options: { conf: 0.01, iou: 1, maxDet: 1000 } });
    const pCpuInt8 = await engFb.predict({ modelId: 'mB', file: null, download: async () => new Uint8Array([2]).buffer, tag: '"v2"', backend: 'cpu', precision: 'auto', image: async () => new Blob(), options: { conf: 0.01, iou: 1, maxDet: 1000 } });
    const { container } = mountView(() => <PlaygroundTiming compare={true} narrow={false} modelA={null} modelB={null} predA={pWebgpuFb} predB={pCpuInt8} predictingA={false} predictingB={false} resultMsA={0.1} engine={engFb} />);
    expect([container.querySelector('[data-precision-fallback]')?.textContent, container.querySelector('[data-browser-precision="int8"]')?.textContent]).toEqual([expect.stringContaining('runs on CPU'), 'INT8']);
    const runOn = signal<'server' | 'webgpu' | 'cpu'>('server'); let serverEffectRuns = 0, inf!: ReturnType<typeof useInferenceOptions>;
    const d2 = createRoot((d) => { inf = useInferenceOptions({ runOn, compareRunOn: () => 'webgpu', activePredictions: () => [pWebgpuFb], engine: engFb, browserOff: () => null, serverPredictOptions: () => true }); effect(() => { void inf.effectiveFor('server'); serverEffectRuns++; }); return d; });
    flushSync(); inf.precision.set('int8'); flushSync(); expect([serverEffectRuns, inf.activePrecisionFallback.get()]).toEqual([1, expect.stringContaining('runs on CPU')]); d2();
    cleanupPlayground();

    let predictCalls = 0;
    const { target, view } = await openPlaygroundSample({ path: '#/playground?model=m_shapes_s', predict: async (_, opts) => (predictCalls++, makePred([makeBox(0, 'circle', 0.85, 10, 10, 80, 80), makeBox(0, 'circle', 0.4, 100, 10, 160, 80), makeBox(1, 'square', 0.5, 200, 100, 280, 180)], { model_id: opts.model_id })) });
    await until(() => qa(target, '#pg-panel tbody tr').length === 3, '3 detections');
    click(q<HTMLButtonElement>(target, '[data-per-class-thresholds] button.pc-toggle'));
    setInput(q<HTMLInputElement>(target, '[data-class-threshold-row="0"] input[type="number"]'), '0.7', 'change');
    expect([qa(target, '#pg-panel tbody tr').length, target.querySelector('[data-per-class-badge]')?.textContent, predictCalls]).toEqual([2, '1 override', 1]);
    click(q<HTMLButtonElement>(target, '[data-per-class-import-btn]'));
    setInput(q<HTMLTextAreaElement>(target, '[data-per-class-import] textarea'), JSON.stringify({ global: { best_conf: 0.3 }, per_class: [{ class: 0, best_conf: 0.9 }, { class: 1, best_conf: 0.45 }] }));
    click(q<HTMLButtonElement>(target, '[data-per-class-apply]'));
    expect([qa(target, '#pg-panel tbody tr').length, target.querySelector('[data-per-class-badge]')?.textContent, predictCalls]).toEqual([1, '2 overrides', 1]);
    clickTab(target, 'Classes'); expect(target.querySelector('[data-class-conf-override="1"]')?.textContent?.trim()).toBe('≥0.45');
    click(q<HTMLButtonElement>(target, '[data-per-class-reset-all]')); clickTab(target, 'Detections');
    expect([qa(target, '#pg-panel tbody tr').length, target.querySelector('[data-per-class-badge]')?.textContent]).toEqual([3, 'Default']); view.unmount();

    const onReset = vi.fn();
    const v3 = mountView(() => <ResultsPanel result={{ boxes: [], ms: 0.1 }} rows={[]} predicting={false} notice={null} json={null} pred={makePred([makeBox(0, 'circle', 0.5, 0, 0, 10, 10)], { image: { width: 100, height: 100 } })} conf={0.25} hasPerClassOverrides={true} onResetPerClass={onReset} hidden={new Set()} tabRow={null} activeIdx={null} selectedIdx={null} onrowkey={() => {}} />);
    btn(v3.container, 'Reset per-class thresholds').click(); expect(onReset).toHaveBeenCalledTimes(1);
  });

  it('keeps PerClassThresholds numeric input synced after clamping, rounding, badInput, and clear', () => {
    const globalConf = signal(0.25), pcc = signal<PerClassConfMap>({});
    const { container } = mountView(() => (
      <PerClassThresholds modelId="m_shapes_s" modelName="shapes-s" classes={classes} globalConf={globalConf.get()} perClassConf={pcc.get()}
        onSetClassConf={(id, v) => pcc.set((cur) => normalizePerClassConf({ ...cur, [id]: v }))}
        onClearClassConf={(id) => pcc.set((cur) => { const next = { ...cur }; delete next[id]; return next; })}
        onResetAll={() => pcc.set({})}
        onImport={(res) => { if (res.globalConf !== null) globalConf.set(res.globalConf); pcc.set(normalizePerClassConf(res.perClassConf)); }} />
    ));
    click(q<HTMLButtonElement>(container, 'button.pc-toggle'));
    const numInput = q<HTMLInputElement>(container, '[data-class-threshold-row="0"] input[type="number"]');
    const slider = q<HTMLInputElement>(container, '[data-class-threshold-row="0"] input[type="range"]');
    const commit = (value: string, expected: number) => { setInput(numInput, value, 'change'); expect([pcc.peek()[0], slider.value, numInput.value]).toEqual([expected, String(expected), String(expected)]); };
    for (const [v, e] of [['1.5', 1], ['2.5', 1], ['-0.5', 0], ['0.5', 0.5]] as const) commit(v, e);
    for (const v of ['0.50004', '0.50', '1e309']) { setInput(numInput, v, 'change'); expect([pcc.peek()[0], numInput.value]).toEqual([0.5, '0.5']); }
    numInput.value = '0.35'; numInput.dispatchEvent(new Event('input', { bubbles: true })); flushSync(); expect([pcc.peek()[0], numInput.value]).toEqual([0.5, '0.35']);
    numInput.dispatchEvent(new Event('change', { bubbles: true })); flushSync(); expect([pcc.peek()[0], slider.value]).toEqual([0.35, '0.35']);
    setInput(slider, '1', 'input'); commit('1.5', 1);
    setInput(numInput, '   ', 'change'); expect([pcc.peek()[0], slider.value, numInput.value]).toEqual([undefined, '0.25', '']);

    let clearedViaWrite = false; const valDesc = Object.getOwnPropertyDescriptor(HTMLInputElement.prototype, 'value')!;
    Object.defineProperty(numInput, 'validity', { configurable: true, value: { badInput: true } });
    Object.defineProperty(numInput, 'value', { configurable: true, get() { return valDesc.get!.call(this); }, set(v: string) { if (v === '0') clearedViaWrite = true; valDesc.set!.call(this, v); } });
    numInput.dispatchEvent(new FocusEvent('blur', { bubbles: true })); flushSync();
    expect([clearedViaWrite, pcc.peek()[0], numInput.value]).toEqual([true, undefined, '']);
  });
});
