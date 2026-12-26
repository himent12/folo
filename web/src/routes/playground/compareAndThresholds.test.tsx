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
import Playground from '../Playground';
import { resolveInferenceAvailability, useInferenceOptions } from './InferenceOptions';
import { exportThresholdsJson, mapPerClassConfToClasses, normalizePerClassConf, parseThresholdsJson, type PerClassConfMap } from './perClassConf';
import PerClassThresholds from './PerClassThresholds';
import { areDefaultThresholds, predictionJson, whereLabel } from './playgroundState';
import {
  ALL, ask, askAllWhenCut, askWithFloors, browserWeightsFormat, FETCH, isPredictionCutAt, loosePerClassFloor,
  needsCandidateRefresh, needsCompletionAt, needsPerClassFloorRefresh, recordFetchedFloors, serverFetchConf,
  sourceImageKey, useSinglePredict, type RunOn, type Source,
} from './predict';
import ResultsPanel from './ResultsPanel';
import { session } from './session';
import {
  btn, cleanupPlayground, click, clickTab, findBtn, makeBatchItem, makeBatchSessionInput, makeBox, makeCompareInput,
  makeDeferred, makeDenseBoxes, makeDetectorInfo, makeFakeWasm, makeFileSource, makeLiveApi, makePred,
  makeSinglePredictInput, makeTrackingInput, mockCanvas2d, mockDownloads, mockWebcam, mountPlaygroundView, mountView,
  openPlaygroundSample, PNG_1X1, q, qa, setInput, sleep, textOf, until, type MountOpts,
} from './testHelpers';
import { PlaygroundTiming } from './TimingBar';
import { useTracking } from './tracking';
import { batchPredKey, batchQaCounts, buildBatchCsvRows, buildBatchJson, filterBatchBoxes, useBatchSession } from './useBatchSession';
import { comparePredictionJson, createCompareController, summarizeComparison } from './useCompare';

const pg = () => <Playground />;
const openCompare = (opts: MountOpts & { waitForRows?: boolean } = {}) => openPlaygroundSample(pg, { path: '#/playground?model=m_hard_s', syncHistory: true, ...opts });
async function openInfPanel(target: HTMLElement) {
  click(await until(() => target.querySelector<HTMLButtonElement>('[data-inference-options] button.inf-toggle'), 'inf toggle'));
  return until(() => target.querySelector('[role="radiogroup"][aria-label="Inference mode"]'), 'mode selector');
}

afterEach(cleanupPlayground);

describe('Playground: Compare A/B, Export & Inference Options (SAHI / TTA)', () => {
  it('toggles Compare A/B, drags Split divider, swaps keeping focus & stage, resets zoom, handles Model B retry/camera/B-only class hide, and exports PNG/JSON', async () => {
    const { target, predictSpy } = await openCompare();
    expect([predictSpy.mock.calls.length, target.querySelector('[data-compare-view]')]).toEqual([1, null]);
    const cmpBtn = btn(target, 'Compare A/B');
    expect(cmpBtn.getAttribute('aria-pressed')).toBe('false'); click(cmpBtn); expect(cmpBtn.getAttribute('aria-pressed')).toBe('true');
    await until(() => target.querySelector('[data-compare-view="side-by-side"]'), 'side-by-side stage');
    await until(() => predictSpy.mock.calls.length === 2, 'Model B prediction');
    expect([target.querySelector('#pg-compare-summary')?.textContent?.includes('A/B Summary'), !!target.querySelector('[data-compare-side="a"]'), !!target.querySelector('[data-compare-side="b"]')]).toEqual([true, true, true]);

    click(btn(target, /^Split$/, '[role="radio"]'));
    const divider = await until(() => target.querySelector<HTMLElement>('.split-divider[role="slider"]'), 'split divider');
    expect(divider.getAttribute('aria-valuenow')).toBe('50');
    divider.dispatchEvent(new KeyboardEvent('keydown', { key: 'ArrowRight', shiftKey: true, bubbles: true })); flushSync();
    expect(divider.getAttribute('aria-valuenow')).toBe('60');
    const surface = divider.parentElement!;
    vi.spyOn(surface, 'getBoundingClientRect').mockReturnValue(new DOMRect(16, 50, 300, 220));
    for (const [key, start, x] of [['Home', 0, 40], ['End', 100, 292]] as const) {
      divider.dispatchEvent(new KeyboardEvent('keydown', { key, bubbles: true })); flushSync();
      expect([divider.getAttribute('aria-valuenow'), surface.querySelector<HTMLElement>('.split-line')!.style.left]).toEqual([String(start), `${start}%`]);
      divider.dispatchEvent(new PointerEvent('pointerdown', { pointerId: 2, clientX: x, button: 0, bubbles: true })); flushSync();
      expect(divider.getAttribute('aria-valuenow')).toBe(String(start));
      window.dispatchEvent(new PointerEvent('pointermove', { pointerId: 2, clientX: ((start === 0 ? 316 : 16) + x) / 2 })); flushSync();
      expect(divider.getAttribute('aria-valuenow')).toBe('50'); window.dispatchEvent(new PointerEvent('pointerup', { pointerId: 2 }));
    }
    click(btn(target, /^Side by side$/, '[role="radio"]'));
    const stage = await until(() => target.querySelector('[data-compare-view="side-by-side"]'), 'side-by-side stage restored');
    click(q<HTMLButtonElement>(target, '[data-zoom="in"]')); expect(target.querySelector('.zoom-pct')?.textContent).toBe('150%');
    const dl0 = mockDownloads('blob:compare-json-');
    click(q<HTMLButtonElement>(target, 'button[aria-label="Export detections JSON"]')); expect([dl0.createUrl.mock.calls.length, dl0.clickSpy.mock.calls.length]).toEqual([1, 1]);
    const selects = () => qa<HTMLSelectElement>(target, 'aside.rail select'), [a0, b0] = selects().map((s) => s.value), callsBeforeSwap = predictSpy.mock.calls.length;
    click(q<HTMLButtonElement>(target, 'button[aria-label="Swap Model A and Model B"]'));
    expect([selects().map((s) => s.value), router.route.query.get('model'), router.route.query.get('modelB')]).toEqual([[b0, a0], b0, a0]);
    await sleep(); expect(predictSpy.mock.calls.length).toBe(callsBeforeSwap);
    for (const sel of selects()) { sel.focus(); setInput(sel, [...sel.options].find((o) => o.value !== sel.value)!.value, 'change'); expect(document.activeElement).toBe(sel); }
    await sleep(); flushSync(); expect(target.querySelector('[data-compare-view="side-by-side"]')).toBe(stage);
    click(q<HTMLButtonElement>(target, 'button[aria-label="Clear image"]'));
    (await until(() => target.querySelector<HTMLButtonElement>('button.sample'), 'sample after clear')).click();
    await until(() => target.querySelector('[data-compare-view="side-by-side"]'), 'compare stage on new image'); expect(target.querySelector('.zoom-pct')?.textContent).toBe('Fit');
    click(btn(target, 'Compare A/B')); expect([target.querySelector('[data-compare-view]'), target.querySelector('#pg-compare-summary')]).toEqual([null, null]);
    cleanupPlayground();

    const api = new MockApi('normal', 0); api.imageUrl = async () => PNG_1X1;
    const origPredict = api.predict.bind(api); let failB = true;
    api.predict = async (input, opts) => (opts.model_id === 'm_shapes_n' && failB ? Promise.reject(new Error('Model B offline')) : origPredict(input, opts));
    const s1 = await openCompare({ api, path: '#/playground?model=m_hard_s&compare=1&modelB=m_shapes_n', waitForRows: false });
    const retryB = await until(() => findBtn(s1.target, 'Retry B'), 'Retry B button'); expect(s1.target.querySelector('.ab-sum .delta')).toBeNull();
    click(btn(s1.target, 'Model B', '[role="radio"]')); click(q<HTMLButtonElement>(s1.target, '#pg-json'));
    await until(() => s1.target.querySelector('#pg-panel pre'), 'compare JSON while B failed');
    failB = false; retryB.click(); await until(() => s1.target.querySelector('.ab-sum .delta') !== null, 'delta restored after Retry B');
    cleanupPlayground();

    const sNoCam = mountPlaygroundView(pg, { path: '#/playground', syncHistory: true });
    click(await until(() => findBtn(sNoCam.target, 'Live camera'), 'live camera button'));
    expect((await until(() => sNoCam.target.querySelector('[data-live-media="webcam"] [role="alert"]'), 'inline camera error')).textContent).toContain('Camera access is unavailable');
    cleanupPlayground();

    const stop = vi.fn(), pending = makeDeferred<MediaStream>(); mockWebcam({ getUserMedia: () => pending.promise });
    const sCam = mountPlaygroundView(pg, { path: '#/playground', syncHistory: true });
    click(await until(() => findBtn(sCam.target, 'Live camera'), 'live camera button'));
    click(btn(await until(() => sCam.target.querySelector('[data-media-bar="webcam"]'), 'webcam bar'), 'Stop camera'));
    pending.resolve({ getTracks: () => [{ stop }] } as unknown as MediaStream); await sleep(10); expect(stop).toHaveBeenCalledTimes(1);
    cleanupPlayground();

    const apiCls = new MockApi('normal', 0); apiCls.imageUrl = async () => PNG_1X1;
    const origModels = apiCls.models.bind(apiCls), overrides: Record<string, string[]> = { m_hard_s: ['circle', 'square'], m_shapes_s: ['circle', 'star'], m_shapes_n: ['car', 'truck'] };
    apiCls.models = async () => (await origModels()).map((m) => (overrides[m.id] ? { ...m, classes: overrides[m.id]! } : m));
    apiCls.predict = async (_input, opts) => makePred(opts.model_id === 'm_shapes_n' ? [makeBox(0, 'car', 0.9, 20, 20, 80, 80), makeBox(1, 'truck', 0.85, 90, 20, 140, 80)] : [makeBox(0, 'circle', 0.9)], { model_id: opts.model_id });
    const sCls = await openCompare({ api: apiCls, path: '#/playground?model=m_hard_s&compare=1&modelB=m_shapes_n', waitForRows: false });
    await until(() => sCls.target.querySelector('.ab-sum .delta') !== null, 'both predictions loaded');
    click(btn(sCls.target, 'Model B', '[role="radio"]')); clickTab(sCls.target, 'Classes');
    click(await until(() => findBtn(sCls.target, 'car', '#pg-panel ul.counts button'), 'car toggle'));
    const readKpi = () => qa(q(sCls.target, '.ab-sum .k-vals'), ':scope > span').map(textOf);
    expect(readKpi()).toEqual(['A 1', 'vs', 'B 1', 'Δ 0']);
    const selectA = qa<HTMLSelectElement>(sCls.target, 'aside.rail select')[0]!;
    selectA.focus(); setInput(selectA, 'm_shapes_s', 'change'); expect(document.activeElement).toBe(selectA);
    await until(() => readKpi()[0] === 'A 1' && readKpi()[2] === 'B 1', 'B car stayed hidden');
    setInput(selectA, 'm_shapes_n', 'change'); expect(document.activeElement).toBe(selectA);
    await until(() => readKpi()[2] === 'B 2', 'B car unhidden when Model A includes car');
    cleanupPlayground();

    const sDiff = await openCompare({
      path: '#/playground?model=m_hard_s&compare=1&modelB=m_shapes_n&view=split', waitForRows: false,
      predict: async (_input, opts) => makePred(opts.model_id === 'm_hard_s' ? [makeBox(0, 'circle', 0.92, 10, 10, 60, 60), makeBox(1, 'square', 0.86, 70, 10, 120, 60)] : [makeBox(0, 'circle', 0.95, 12, 12, 62, 62), makeBox(2, 'triangle', 0.88, 140, 20, 190, 70)], { model_id: opts.model_id }),
    });
    const diffStrip = await until(() => sDiff.target.querySelector<HTMLElement>('[data-class-diff]'), 'class diff strip');
    const pills = qa<HTMLButtonElement>(diffStrip, 'button.diff-pill'), clsNames = () => qa(sDiff.target, '.cls-table tbody td.lead .truncate').map(textOf);
    expect(pills.map(textOf)).toEqual(['Both 1', 'Only A 1', 'Only B 1']);
    click(pills[1]!); expect(clsNames()).toEqual(['square']); click(pills[1]!); expect(clsNames().sort()).toEqual(['circle', 'square', 'triangle']);
    const canvas = mockCanvas2d(); vi.stubGlobal('createImageBitmap', async () => ({ width: 640, height: 480, close: () => {} }));
    const dl = mockDownloads('blob:cmp-summary/'), pngBtn = btn(sDiff.target, 'Side-by-side PNG', '[data-compare-export] button');
    expect(pngBtn.getAttribute('aria-label')).toBeNull(); pngBtn.click(); await vi.waitFor(() => expect(dl.downloads).toHaveLength(1));
    expect([/\.png$/.test(dl.downloads[0]!.filename), canvas.drawImageCalls[0]?.[0], Number(canvas.drawImageCalls[1]?.[0]) > 640]).toEqual([true, 0, true]); revokePendingBlobUrls();
    const jsonBtn = btn(sDiff.target, 'Compare JSON', '[data-compare-export] button'); expect(jsonBtn.getAttribute('aria-label')).toBeNull(); click(jsonBtn);
    const parsed = JSON.parse(await dl.blobs.at(-1)!.text());
    expect([parsed.mode, parsed.comparison.class_diff, pendingBlobRevokeCount()]).toEqual(['compare', { both: ['circle'], only_a: ['square'], only_b: ['triangle'] }, 1]);
    revokePendingBlobUrls(); expect([pendingBlobRevokeCount(), dl.revokedUrls.at(-1)]).toEqual([0, 'blob:cmp-summary/2']);
    click(pills[1]!); expect(pills[1]!.getAttribute('aria-pressed')).toBe('true');
    clickTab(sDiff.target, 'Classes'); click(await until(() => findBtn(sDiff.target, 'square', '#pg-panel ul.counts button'), 'square toggle'));
    expect([pills[1]!.disabled, pills[1]!.getAttribute('aria-pressed'), clsNames().sort()]).toEqual([true, 'false', ['circle', 'triangle']]);
    cleanupPlayground();

    let holdSecondB: (() => void) | null = null, bCalls = 0;
    const s2 = mountPlaygroundView(pg, {
      path: '#/playground?model=m_hard_s&compare=1&modelB=m_shapes_n', syncHistory: true,
      predict: async (_input, opts) => opts.model_id === 'm_shapes_n'
        ? (++bCalls === 2 && (await new Promise<void>((res) => (holdSecondB = res))), makePred([makeBox(0, 'triangle', 0.9, 20, 20, 80, 80)], { model_id: opts.model_id }))
        : makePred([makeBox(0, 'circle', 0.92)], { model_id: opts.model_id }),
    });
    const getSamples = () => { const list = qa<HTMLButtonElement>(s2.target, 'button.sample'); return list.length >= 2 ? list : null; };
    (await until(getSamples, 'two samples'))[0]!.click(); await until(() => s2.target.querySelector('[data-class-diff]'), 'frame 1 class diff');
    click(q<HTMLButtonElement>(s2.target, 'button[aria-label="Clear image"]')); (await until(getSamples, 'samples after clear'))[1]!.click();
    await until(() => holdSecondB !== null, 'Model B second request in flight'); await sleep(); flushSync(); expect(s2.target.querySelector('[data-class-diff]')).toBeNull();
    holdSecondB!(); await until(() => s2.target.querySelector('[data-class-diff]'), 'frame 2 class diff');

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
      { input: { runOn: 'server' as const, isMock: false, browserOff: true, serverPredictOptions: true, wasmTiled: null, wasmTta: null }, expected: { sahi: true, tta: true, sahiReason: null, ttaReason: null, note: null }, notes: [] },
      { input: { runOn: 'cpu' as const, isMock: false, browserOff: false, serverPredictOptions: false, wasmTiled: false, wasmTta: false }, expected: { sahi: false, tta: false }, notes: [/detectTiled/, /detectTta/] },
    ]) {
      const res = resolveInferenceAvailability(input); expect(res).toMatchObject(expected);
      for (const pat of notes) expect(res.note).toMatch(pat);
    }

    const samplePred = makePred([makeBox(0, 'bolt', 0.91, 10, 20, 50, 60)], { model_id: 'm_1', image: { width: 1280, height: 720 }, backend: 'webgpu', inference: { mode: 'sahi', tile_size: 512, overlap: 0.2, full_image: true } });
    expect([whereLabel(samplePred), batchPredKey('m_1', 'webgpu'), batchPredKey('m_1', 'webgpu', 'sahi:512:0.2:1'), predictionJson(samplePred, true, samplePred.boxes, { conf: 0.25, iou: 0.7, maxDet: 300, o2o: false })?.inference]).toEqual(['browser · WebGPU · SAHI 512px', 'm_1|webgpu', 'm_1|webgpu|sahi:512:0.2:1', samplePred.inference]);
    expect(buildBatchJson({ items: [makeBatchItem({ id: 'b1', name: 'frame01.jpg', width: 1280, height: 720, pred: samplePred, predKey: 'm_1|webgpu|sahi:512:0.2:1', status: 'done' })], modelId: 'm_1', modelName: 'fasteners-n', runOn: 'webgpu', inference: samplePred.inference, filter: { conf: 0.25, iou: 0.7, maxDet: 300, o2o: false }, hidden: new Set(), classes: ['bolt'] }).inference).toEqual(samplePred.inference);

    const api = makeLiveApi(['run_cli', 'predict_options']), seen: PredictOptions[] = [], signals: (AbortSignal | undefined)[] = [], origPredict = api.predict.bind(api);
    api.predict = vi.fn(async (input, opts, sig?: AbortSignal) => (seen.push(opts), signals.push(sig), origPredict(input, opts)));
    const { target } = await openPlaygroundSample(pg, { api, mode: 'live', features: ['run_cli', 'predict_options'] });
    expect([seen.length, seen[0]?.tile, seen[0]?.tta]).toEqual([1, undefined, undefined]);
    const modeGroup = await openInfPanel(target);
    btn(modeGroup, /^SAHI$/).click(); await until(() => seen.length === 2, 'SAHI call');
    expect([seen[1]?.tile, seen[1]?.max_det]).toEqual([{ tile_width: 640, tile_height: 640, overlap_x: 0.2, overlap_y: 0.2, full_image: true, max_det: 30_000 }, 30_000]);
    await until(() => target.querySelector('section[aria-labelledby="pg-timing"]')?.textContent?.includes('SAHI 640px'), 'SAHI timing');
    btn(q(target, '[role="radiogroup"][aria-label="Tile size"]'), /^512$/).click(); await until(() => seen.length === 3, '512px SAHI call'); expect(seen[2]?.tile?.tile_width).toBe(512);
    btn(modeGroup, /^TTA$/).click(); await until(() => seen.length === 4, 'TTA call');
    expect(seen[3]?.tta).toEqual({ hflip: true, scales: [0.83, 1.0, 1.17], merge_iou: 0.7, max_det: 30_000 });
    await until(() => target.querySelector('section[aria-labelledby="pg-timing"]')?.textContent?.includes('TTA 3× + flip'), 'TTA timing');
    clickTab(target, 'JSON'); const pre = await until(() => target.querySelector('#pg-panel pre'), 'JSON view');
    expect((JSON.parse((pre.textContent ?? '').replace(/\u00a0/g, ' ')) as { inference?: unknown }).inference).toEqual({ mode: 'tta', hflip: true, scales: [0.83, 1, 1.17] });
    api.predict = vi.fn((_input, _opts, sig?: AbortSignal) => (signals.push(sig), new Promise<Prediction>(() => {})));
    btn(modeGroup, /^SAHI$/).click(); await until(() => signals.length === 5, 'in-flight SAHI request'); expect(signals[4]!.aborted).toBe(false);
    click(btn(modeGroup, /^Standard$/)); expect(signals[4]!.aborted).toBe(true);
    cleanupPlayground();

    const sOld = mountPlaygroundView(pg, { mode: 'live', features: ['run_cli'] }), g1 = await openInfPanel(sOld.target), note = q(sOld.target, '.inf-note');
    expect([btn(g1, /^SAHI$/).disabled, btn(g1, /^TTA$/).disabled, /predict_options|does not support SAHI/i.test(note.textContent ?? ''), g1.getAttribute('aria-describedby')?.includes(note.id)]).toEqual([true, true, true, true]);
    cleanupPlayground();

    const sMock = mountPlaygroundView(pg, { mode: 'live', features: ['run_cli', 'predict_options'], serverMock: true }), g2 = await openInfPanel(sMock.target);
    expect([btn(g2, /^SAHI$/).disabled, btn(g2, /^TTA$/).disabled]).toEqual([true, true]);
    hub.serverMock = false; hub.features = ['run_cli']; flushSync(); expect([btn(g2, /^SAHI$/).disabled, btn(g2, /^TTA$/).disabled]).toEqual([true, true]);
    cleanupPlayground();

    const apiK = makeLiveApi(['run_cli', 'predict_options']), seenK: PredictOptions[] = [], origK = apiK.predict.bind(apiK);
    apiK.predict = vi.fn(async (input, opts) => (seenK.push(opts), origK(input, opts)));
    const sK1 = await openPlaygroundSample(pg, { api: apiK, mode: 'live', features: ['run_cli', 'predict_options'], waitForRows: false });
    await until(() => seenK.length === 1, 'initial standard run'); btn(await openInfPanel(sK1.target), /^SAHI$/).click(); await until(() => seenK.length === 2, 'SAHI run');
    await until(() => sK1.target.querySelector('section[aria-labelledby="pg-timing"]')?.textContent?.includes('SAHI 640px'), 'SAHI settled'); sK1.view.unmount();
    const sK2 = mountPlaygroundView(pg, { api: apiK, mode: 'live', features: ['run_cli', 'predict_options'] });
    await until(() => sK2.target.querySelector('#pg-panel tbody tr'), 'restored SAHI detections');
    expect([sK2.target.querySelector('[data-inference-options] .inf-badge')?.textContent, seenK.length]).toEqual(['Fast · SAHI 640px', 2]);
    btn(await openInfPanel(sK2.target), /^Standard$/).click(); await until(() => seenK.length === 3, 'standard re-run');
    expect([seenK[2]?.tile, seenK[2]?.tta]).toEqual([undefined, undefined]); await until(() => session.get()?.pred !== null, 'standard saved');
    const cur = session.get()!; sK2.view.unmount();
    session.set({ ...cur, inference: { mode: 'sahi', tile: { tileSize: 640, overlap: 0.2, fullImage: true }, tta: { hflip: true, scales: [0.83, 1, 1.17] } }, pred: { ...cur.pred!, inference: { mode: 'sahi', tile_size: 640, overlap: 0.2, full_image: true } } });
    mountPlaygroundView(pg, { api: apiK, mode: 'live', features: ['run_cli'] }); await until(() => seenK.length === 4, 're-run as standard');
    expect([seenK[3]?.tile, seenK[3]?.tta]).toEqual([undefined, undefined]);
    cleanupPlayground();

    const denseSahi = makePred(makeDenseBoxes(FETCH.max_det + 200, { step: 0.00001, spread: false, name: 'bolt' }), { model_id: 'm_hard_s', image: { width: 640, height: 640 }, inference: { mode: 'sahi', tile_size: 640, overlap: 0.2, full_image: true } });
    const cappedSahi = { ...denseSahi, boxes: makeDenseBoxes(ALL.max_det, { step: 0.00001, spread: false, name: 'bolt' }) };
    expect([isPredictionCutAt(denseSahi, 0.01), needsCompletionAt(denseSahi, 0.01), isPredictionCutAt(cappedSahi, 0.01), needsCompletionAt(cappedSahi, 0.01)]).toEqual([false, false, true, false]);
    const seenDense: PredictOptions[] = [], apiDense = makeLiveApi(['run_cli', 'predict_options']), origDense = apiDense.predict.bind(apiDense);
    apiDense.predict = vi.fn(async (input, opts) => (seenDense.push(opts), opts.tile ? denseSahi : origDense(input, opts)));
    const sDense = await openPlaygroundSample(pg, { api: apiDense, mode: 'live', features: ['run_cli', 'predict_options'], path: '#/playground?model=m_hard_s&conf=0.01', waitForRows: false });
    await until(() => seenDense.length === 1, 'initial run'); btn(await openInfPanel(sDense.target), /^SAHI$/).click();
    await until(() => seenDense.length === 2, 'single SAHI run'); await until(() => sDense.target.querySelector('section[aria-labelledby="pg-timing"]')?.textContent?.includes('SAHI 640px'), 'SAHI settled');
    await sleep(60); flushSync(); expect([seenDense.length, seenDense[1]?.max_det]).toEqual([2, ALL.max_det]);
    cleanupPlayground();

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
    await until(() => cmp.predB.get()?.boxes.length === 1, 'Compare Model B SAHI prediction'); await sleep(60); flushSync();
    expect([downloads, wasm.getTiledRuns(), cmp.predB.get()?.inference?.mode]).toEqual([1, 1, 'sahi']);
  });
});

describe('Per-class confidence thresholds, candidate floors, ByteTrack thresholds & browser INT8 precision', () => {
  const classes = ['person', 'bicycle', 'car'];
  const pred = makePred([makeBox(0, 'circle', 0.55), makeBox(1, 'square', 0.35, 80, 80, 120, 120)]);

  it('imports/exports threshold JSON, wires Batch QA/Compare/BrowserEngine, and refreshes sub-0.01 floors', async () => {
    const cal = JSON.stringify({
      global: { best_conf: 0.4, best_f1: 0.78, precision: 0.82, recall: 0.74 },
      per_class: [{ class: 0, best_conf: 0.25, best_f1: 0.85, precision: 0.86, recall: 0.84, truths: 20, preds: 19 }, { class: 2, best_conf: 0.65, best_f1: 0.91, precision: 0.92, recall: 0.9, truths: 15, preds: 15 }],
      macro_f1: 0.88,
    });
    expect(parseThresholdsJson(cal, classes)).toEqual({ ok: true, globalConf: 0.4, perClassConf: { 0: 0.25, 2: 0.65 }, confInclusive: true, appliedCount: 2, warnings: [] });
    const mixed = JSON.parse(cal); mixed.per_class[1].best_f1 = 0;
    expect(parseThresholdsJson(JSON.stringify(mixed), classes)).toMatchObject({ ok: true, globalConf: 0.4, appliedCount: 1, perClassConf: { 0: 0.25 } });
    const wrapped = parseThresholdsJson(JSON.stringify({ map50: 0.82, thresholds: JSON.parse(cal) }), classes);
    expect(wrapped.ok && wrapped.perClassConf).toEqual({ 0: 0.25, 2: 0.65 });
    const exported = exportThresholdsJson(0.4, { 0: 0.25, 2: 0.65 }, classes);
    expect(exported).toEqual({ schema: 'folo.thresholds.v1', global: { best_conf: 0.4 }, per_class: [{ class: 0, name: 'person', best_conf: 0.25 }, { class: 2, name: 'car', best_conf: 0.65 }] });
    const reimported = parseThresholdsJson(JSON.stringify(exported), classes); expect(reimported.ok && [reimported.globalConf, reimported.perClassConf]).toEqual([0.4, { 0: 0.25, 2: 0.65 }]);
    const extreme = parseThresholdsJson(JSON.stringify({ global: { best_conf: 0.005 }, per_class: [{ class: 0, best_conf: 0.985 }] }), classes);
    expect(extreme.ok && [extreme.globalConf, extreme.perClassConf]).toEqual([0.005, { 0: 0.985 }]);
    const valMetricsOnly = parseThresholdsJson(JSON.stringify({ best_f1_conf: 0.37, per_class: [{ class: 0, name: 'person', ap50: 0.88, ap50_95: 0.61 }] }), classes);
    expect(valMetricsOnly).toMatchObject({ ok: true, globalConf: 0.37, perClassConf: {} }); if (valMetricsOnly.ok) expect(valMetricsOnly.warnings[0]).toContain('best_f1_conf');
    expect([parseThresholdsJson('{"0": 0.4, "2": 0.72}', classes), parseThresholdsJson('{"person": 0.35, "Car": 0.8}', classes), parseThresholdsJson('{"person": 0.3, "4294967296": 0.5}', classes)]).toEqual([
      { ok: true, globalConf: null, perClassConf: { 0: 0.4, 2: 0.72 }, confInclusive: true, appliedCount: 2, warnings: [] },
      { ok: true, globalConf: null, perClassConf: { 0: 0.35, 2: 0.8 }, confInclusive: true, appliedCount: 2, warnings: [] },
      { ok: true, globalConf: null, perClassConf: { 0: 0.3 }, confInclusive: true, appliedCount: 1, warnings: ['Skipped unknown class: 4294967296.'] },
    ]);
    for (const bad of ['{"0": 1.2}', '{"-1": 0.5}', '{"unknown_cls": 0.5}', '{"0": 0.4, "person": 0.6}', '{"per_class":[{"class":0,"best_conf":0.4},{"class":0,"best_conf":0.5}]}']) expect(parseThresholdsJson(bad, classes).ok).toBe(false);
    expect([mapPerClassConfToClasses({ 0: 0.4, 2: 0.8 }, ['circle', 'square', 'triangle'], ['triangle', 'circle', 'star']), areDefaultThresholds(0.25, 0.7, 300, false, { 0: 0.4 }), areDefaultThresholds(0.25, 0.7, 300, false, {})]).toEqual([{ 0: 0.8, 1: 0.4 }, false, true]);

    const item = makeBatchItem({ id: 'b1', name: 'frame1.jpg', pred, predKey: 'm1|server', status: 'done' });
    const filter = { conf: 0.25, iou: 0.7, maxDet: 300, o2o: false, perClassConf: { 0: 0.7, 1: 0.3 } };
    expect(filterBatchBoxes(pred, filter, new Set()).map((b) => b.name)).toEqual(['square']);
    const qaRes = batchQaCounts([item], filter, new Set(), ['circle', 'square']);
    expect([qaRes.withDetections, qaRes.byClass.map((c) => [c.name, c.boxCount]), buildBatchCsvRows({ items: [item], filter, hidden: new Set() }).length]).toEqual([1, [['square', 1]], 1]);
    const json = buildBatchJson({ items: [item], modelId: 'm1', modelName: 'shapes-n', runOn: 'server', filter, hidden: new Set(), classes: ['circle', 'square'] });
    expect([json.filter, json.images[0]!.boxes.map((b) => b.name)]).toEqual([expect.objectContaining({ conf: 0.25, per_class_conf: { '0': 0.7, '1': 0.3 } }), ['square']]);
    const boxesA = filterBatchBoxes(pred, filter, new Set());
    const cmpJson = comparePredictionJson({ view: 'side-by-side', predA: pred, predB: pred, hasResultA: true, hasResultB: true, boxesA, boxesB: pred.boxes, modelAName: 'A', modelBName: 'B', runOnA: 'server', runOnB: 'server', o2oA: false, o2oB: false, filter: { conf: 0.25, iou: 0.7, maxDet: 300, perClassConf: { 0: 0.7, 1: 0.3 } }, summary: summarizeComparison({ boxesA, boxesB: pred.boxes, predA: pred, predB: pred }) });
    expect([cmpJson?.filter, cmpJson?.comparison.class_diff?.only_b]).toEqual([expect.objectContaining({ per_class_conf: { '0': 0.7, '1': 0.3 } }), ['circle']]);
    expect([browserWeightsFormat('cpu', 'auto'), browserWeightsFormat('cpu', 'int8'), browserWeightsFormat('cpu', 'f32'), browserWeightsFormat('cpu', 'f16'), browserWeightsFormat('webgpu', 'auto'), browserWeightsFormat('webgpu', 'int8')]).toEqual(['stored', 'stored', 'f16', 'f16', 'f16', 'f16']);

    const api = new MockApi('normal', 0); Object.defineProperty(api, 'mock', { value: false });
    const tagFormats: (string | undefined)[] = [], weightFormats: (string | undefined)[] = [];
    api.modelWeightsTag = async (_id, _sig, fmt) => (tagFormats.push(fmt), `"etag-${fmt}"`); api.modelWeights = async (_id, _sig, fmt) => (weightFormats.push(fmt), new ArrayBuffer(16));
    const wasm = makeFakeWasm({ detect: ({ backend, modelId }) => ({ ...pred, model_id: modelId, backend }) }), engine = wasm.makeEngine(), src = makeFileSource('a.png', { width: 1, height: 1 });
    await ask({ api, engine, model: 'm1', source: src, on: 'cpu', file: null, options: FETCH, perClassConf: { 0: 0.6 }, confInclusive: true, precision: 'int8', signal: new AbortController().signal });
    expect([wasm.detectOpts, engine.info?.precision]).toEqual([[{ conf: 0.01, iou: 1, maxDet: 1000, perClassConf: { 0: 0.6 }, confInclusive: true }], 'int8']);
    await ask({ api, engine, model: 'm1', source: src, on: 'webgpu', file: null, options: FETCH, precision: 'auto', signal: new AbortController().signal });
    expect([tagFormats, weightFormats]).toEqual([['stored', undefined], ['stored', undefined]]);

    expect([loosePerClassFloor({ 0: 0.8, 1: 0.005, 2: 0.01 }), loosePerClassFloor({ 0: 0.8 }), serverFetchConf(0.25), serverFetchConf(0)]).toEqual([{ 1: 0.005 }, undefined, 0.01, 0]);
    expect(serverFetchConf(0.005)).toBeLessThan(0.005);
    const serverPred = makePred([makeBox(0, 'circle', 0.5, 0, 0, 10, 10)], { image: { width: 100, height: 100 } });
    recordFetchedFloors(serverPred, 0.01, undefined, false);
    expect([needsPerClassFloorRefresh(serverPred, 0.25, { 0: 0.5 }), needsPerClassFloorRefresh(serverPred, 0.25, { 0: 0.005 })]).toEqual([false, true]);
    expect(needsCandidateRefresh(serverPred, 0.25, { 0: 0.005 }, 'server')?.fetchConf).toBeLessThan(0.005);
    const refreshed = { ...serverPred, boxes: [...serverPred.boxes, makeBox(0, 'circle', 0.005, 20, 20, 30, 30)] };
    recordFetchedFloors(refreshed, serverFetchConf(0.005), undefined, false);
    expect([needsPerClassFloorRefresh(refreshed, 0.25, { 0: 0.005 }), needsPerClassFloorRefresh(refreshed, 0.25, { 0: 0.001 })]).toEqual([false, true]);

    const gate = makeDeferred(); let calls = 0, failNext = false;
    api.predict = async (_input, opts) => { calls++; if (failNext) throw new Error('server down'); await gate.promise; return { ...refreshed, model_id: opts.model_id }; };
    hub.api = api; hub.mode = 'live';
    const dummyEngine = new BrowserEngine(async () => { throw new Error('unused'); });
    const predSig = signal<Prediction | null>(serverPred), confSig = signal(0.25), pccSig = signal<PerClassConfMap>({ 0: 0.005 }), srcF = makeFileSource();
    const dispose = createRoot((d) => (askAllWhenCut({ pred: predSig, conf: () => confSig.get(), perClassConf: () => pccSig.get(), model: () => 'm1', source: () => srcF, runOn: () => 'server', file: () => null, busy: () => false, engine: dummyEngine, weightsMissing: () => {} }), d));
    flushSync(); expect(calls).toBe(1); confSig.set(0.35); flushSync(); expect(calls).toBe(1);
    gate.resolve(); await vi.waitFor(() => expect(predSig.peek()?.boxes).toHaveLength(2));
    failNext = true; pccSig.set({ 0: 0.001 }); flushSync(); await vi.waitFor(() => expect(calls).toBe(2));
    confSig.set(0.4); flushSync(); expect(calls).toBe(2); dispose();

    const predictConfs: number[] = [];
    api.predict = async (_input, opts) => (predictConfs.push(opts.conf ?? 0.01), makePred((opts.conf ?? 0.01) < 0.005 ? [makeBox(0, 'circle', 0.005, 10, 10, 40, 40)] : [], { model_id: opts.model_id, image: { width: 100, height: 100 } }));
    const perClassConf = signal<PerClassConfMap>({}); let batch!: ReturnType<typeof useBatchSession>;
    const disposeB = createRoot((d) => ((batch = useBatchSession(makeBatchSessionInput({ engine: dummyEngine, perClassConf }))), d));
    batch.items.set([makeBatchItem({ id: '1', name: 'img1.png', url: 'blob:1', width: 100, height: 100 }), makeBatchItem({ id: '2', name: 'img2.png', url: 'blob:2', width: 100, height: 100 })]);
    await batch.runAll(); expect([predictConfs, batch.canRunAll.get()]).toEqual([[0.01, 0.01], false]);
    batch.setQaFilter({ kind: 'with-detections' }); flushSync(); expect([batch.canExport.get(), batch.canExportSummary.get()]).toEqual([false, false]);
    perClassConf.set({ 0: 0.005 }); flushSync(); expect([batch.canRunAll.get(), batch.canExport.get(), batch.canExportSummary.get()]).toEqual([true, true, true]);
    await batch.runAll(); expect([predictConfs.length, predictConfs[2]! < 0.005, batch.canRunAll.get(), batch.items.peek().every((i) => i.pred?.boxes.length === 1)]).toEqual([4, true, false, true]);
    disposeB(); dummyEngine.dispose();
  });

  it('passes lowMap floors to WASM, applies ByteTrack per-class thresholds, guards INT8 local .folo/abort/fallback, and filters live UI', async () => {
    const api = new MockApi('normal', 0); Object.defineProperty(api, 'mock', { value: false });
    api.modelWeightsTag = async () => '"etag-v1"'; api.modelWeights = async () => new ArrayBuffer(16); hub.api = api; hub.mode = 'live';
    const rawBoxes = [makeBox(0, 'circle', 0.9, 10, 10, 40, 40), makeBox(0, 'circle', 0.5, 60, 10, 90, 40), makeBox(1, 'square', 0.005, 10, 60, 40, 90)];
    const wasm = makeFakeWasm({ detect: ({ backend, modelId, opts }) => makePred(filterDetections(rawBoxes, { conf: opts?.conf ?? 0.01, iou: opts?.iou ?? 1, maxDet: opts?.maxDet ?? 1000, perClassConf: opts?.perClassConf }), { model_id: modelId, backend, device: backend === 'webgpu' ? 'gpu:0' : 'cpu' }) });
    const engine = wasm.makeEngine(), predSig = signal<Prediction | null>(null), confSig = signal(0.25), pccSig = signal<PerClassConfMap>({ 0: 0.8 });
    const dLow = createRoot((d) => (useSinglePredict(makeSinglePredictInput({ engine, pred: predSig, conf: confSig, perClassConf: pccSig })), d));
    flushSync(); await vi.waitFor(() => expect(predSig.peek()).not.toBeNull());
    expect([wasm.detectOpts, predSig.peek()!.boxes.map((b) => b.score)]).toEqual([[{ iou: 1, conf: 0.01, maxDet: 1000 }], [0.9, 0.5]]);
    const visible = () => filterDetections(predSig.peek()!.boxes, { conf: confSig.peek(), iou: 0.7, maxDet: 300, perClassConf: pccSig.peek() }).map((b) => b.score);
    expect(visible()).toEqual([0.9]); pccSig.set({}); flushSync(); expect([visible(), wasm.detectOpts.length]).toEqual([[0.9, 0.5], 1]); dLow();
    const mixed = await askWithFloors({ engine, model: 'm1', source: makeFileSource('b.png', { width: 10, height: 10 }), on: 'cpu', file: null, conf: 0.25, perClassConf: { 0: 0.8, 1: 0.005 }, signal: new AbortController().signal });
    expect([wasm.detectOpts[1], mixed.boxes.map((b) => [b.class, b.score])]).toEqual([{ iou: 1, conf: 0.01, maxDet: 1000, perClassConf: { 1: 0.005 }, confInclusive: true }, [[0, 0.9], [0, 0.5], [1, 0.005]]]);

    const wasmT = makeFakeWasm({ withTracker: true, trackerMode: 'passthrough' });
    const predT = signal<Prediction | null>(null), frameSeq = signal(1), confT = signal(0.25), maxDetT = signal(300), pccT = signal<PerClassConfMap>({ 0: 0.7 });
    let tracking!: ReturnType<typeof useTracking>;
    const dTr = createRoot((d) => ((tracking = useTracking(makeTrackingInput({ engine: wasmT.makeEngine(), mediaMode: () => 'webcam', mediaKey: () => 'webcam:1', frameKey: () => `webcam:1:${frameSeq.get()}`, classes: () => ['person', 'car'], pred: () => predT.get(), conf: () => confT.get(), perClassConf: () => pccT.get(), iou: () => 0.7, maxDet: () => maxDetT.get() }))), d));
    tracking.setEnabled(true); flushSync(); await vi.waitFor(() => expect(wasmT.spy.created).toHaveLength(1)); expect(wasmT.spy.created[0]?.highThresh).toBe(0.25);
    const scores = (i: number) => wasmT.spy.updates[i]?.map((b) => Math.round(b.score * 1000));
    predT.set(makePred([makeBox(0, 'person', 0.5, 0, 0, 50, 50), makeBox(0, 'person', 0.85, 100, 0, 150, 50), makeBox(1, 'car', 0.4, 200, 0, 260, 50)])); flushSync(); expect(scores(0)).toEqual([850, 400]);
    frameSeq.set(2); predT.set(makePred([makeBox(0, 'person', 0.15, 102, 0, 152, 50)])); flushSync(); expect(scores(1)).toEqual([150]);
    maxDetT.set(1); pccT.set({ 0: 0.7, 1: 0.15 }); flushSync(); await vi.waitFor(() => expect(wasmT.spy.created).toHaveLength(2)); expect(wasmT.spy.created[1]?.highThresh).toBe(0.15);
    frameSeq.set(3); predT.set(makePred([makeBox(0, 'person', 0.5, 0, 0, 50, 50), makeBox(1, 'car', 0.2, 200, 0, 260, 50)])); flushSync(); expect(scores(wasmT.spy.updates.length - 1)).toEqual([200]);
    maxDetT.set(300); pccT.set({ 1: 0.15 }); flushSync();
    const f4 = makePred([makeBox(0, 'person', 0.5, 0, 0, 50, 50), makeBox(1, 'car', 0.2, 200, 0, 260, 50)]);
    frameSeq.set(4); predT.set(f4); flushSync(); expect(tracking.boxesFor(f4)?.map((b) => b.class)).toEqual([0, 1]);
    confT.set(0.8); flushSync(); expect(tracking.boxesFor(f4)?.map((b) => b.class)).toEqual([1]);
    pccT.set({ 1: 0.005 }); flushSync(); await vi.waitFor(() => expect(wasmT.spy.created.at(-1)?.highThresh).toBe(0.005));
    expect(wasmT.spy.created.at(-1)).toMatchObject({ lowThresh: 0.005, newTrackThresh: 0.005 }); dTr();

    const validBytes = new Uint8Array([2, 0, 0, 0, 0, 0, 0, 0, 0x7b, 0x7d]);
    const failEngine = makeFakeWasm({ loadError: new Error('checkpoint has no int8 quantization metadata') }).makeEngine();
    const dropLocal = vi.fn(), error = signal<unknown>(null);
    const d1 = createRoot((d) => (useSinglePredict(makeSinglePredictInput({ engine: failEngine, localWeights: signal(new Map([['m1', new File([validBytes], 'quant.folo')]])), error, dropLocal, precision: () => 'int8' })), d));
    flushSync(); await vi.waitFor(() => expect(error.peek()).toBeTruthy()); expect([dropLocal.mock.calls.length, String(error.peek())]).toEqual([0, expect.stringContaining('int8')]); d1();
    const headerGate = makeDeferred(); let headerStarted = false, cancelSingle = () => {};
    const slowFolo = new File([validBytes], 'slow.folo'); slowFolo.slice = (() => ((headerStarted = true), { arrayBuffer: () => headerGate.promise.then(() => validBytes.buffer) } as Blob)) as File['slice'];
    const abortErr = signal<unknown>(null), abortPred = signal(false), abortDrop = vi.fn();
    const dAbort = createRoot((d) => (useSinglePredict(makeSinglePredictInput({ engine: failEngine, localWeights: signal(new Map([['m1', slowFolo]])), predicting: abortPred, error: abortErr, dropLocal: abortDrop, precision: () => 'int8', onRegisterAbort: (fn) => (cancelSingle = fn) })), d));
    flushSync(); await vi.waitFor(() => expect(headerStarted).toBe(true)); cancelSingle(); expect(abortPred.peek()).toBe(false);
    headerGate.resolve(); await Promise.resolve(); await Promise.resolve(); expect([abortErr.peek(), abortDrop.mock.calls.length]).toEqual([null, 0]); dAbort();
    const badReadFolo = new File([validBytes], 'unreadable.folo'); badReadFolo.slice = (() => ({ arrayBuffer: () => Promise.reject(new Error('not readable')) } as Blob)) as File['slice'];
    const badPred = signal(false), badDrop = vi.fn();
    const dBad = createRoot((d) => (useSinglePredict(makeSinglePredictInput({ engine: failEngine, localWeights: signal(new Map([['m1', badReadFolo]])), predicting: badPred, dropLocal: badDrop, precision: () => 'int8' })), d));
    flushSync(); await vi.waitFor(() => expect(badDrop).toHaveBeenCalledTimes(1)); expect(badPred.peek()).toBe(false); dBad();

    const engFb = makeFakeWasm({ info: ({ backend, modelId, precision }) => makeDetectorInfo({ backend, device: backend === 'webgpu' ? 'gpu:0' : 'cpu', precision: backend === 'webgpu' && precision === 'int8' ? 'f32' : ((precision ?? 'int8') as 'int8' | 'f32'), precisionFallback: backend === 'webgpu' && precision === 'int8' ? 'int8 runs on CPU; using f32 on WebGPU' : null, modelId }) }).makeEngine();
    const pWebgpuFallback = await engFb.predict({ modelId: 'mA', file: null, download: async () => new Uint8Array([1]).buffer, tag: '"v1"', backend: 'webgpu', precision: 'int8', image: async () => new Blob(), options: { conf: 0.01, iou: 1, maxDet: 1000 } });
    const pCpuInt8 = await engFb.predict({ modelId: 'mB', file: null, download: async () => new Uint8Array([2]).buffer, tag: '"v2"', backend: 'cpu', precision: 'auto', image: async () => new Blob(), options: { conf: 0.01, iou: 1, maxDet: 1000 } });
    const { container } = mountView(() => <PlaygroundTiming compare={true} narrow={false} modelA={null} modelB={null} predA={pWebgpuFallback} predB={pCpuInt8} predictingA={false} predictingB={false} resultMsA={0.1} engine={engFb} />);
    expect([container.querySelector('[data-precision-fallback]')?.textContent, container.querySelector('[data-browser-precision="int8"]')?.textContent]).toEqual([expect.stringContaining('runs on CPU'), 'INT8']);
    const runOn = signal<'server' | 'webgpu' | 'cpu'>('server'); let serverEffectRuns = 0, inf!: ReturnType<typeof useInferenceOptions>;
    const d2 = createRoot((d) => { inf = useInferenceOptions({ runOn, compareRunOn: () => 'webgpu', activePredictions: () => [pWebgpuFallback], engine: engFb, browserOff: () => null, serverPredictOptions: () => true }); effect(() => { void inf.effectiveFor('server'); serverEffectRuns++; }); return d; });
    flushSync(); inf.precision.set('int8'); flushSync(); expect([serverEffectRuns, inf.activePrecisionFallback.get()]).toEqual([1, expect.stringContaining('runs on CPU')]);
    inf.precision.set('f32'); flushSync(); expect([serverEffectRuns, inf.activePrecisionFallback.get()]).toEqual([1, null]); d2();
    cleanupPlayground();

    let predictCalls = 0;
    const { target, view } = await openPlaygroundSample(pg, { path: '#/playground?model=m_shapes_s', predict: async (_input, opts) => (predictCalls++, makePred([makeBox(0, 'circle', 0.85, 10, 10, 80, 80), makeBox(0, 'circle', 0.4, 100, 10, 160, 80), makeBox(1, 'square', 0.5, 200, 100, 280, 180)], { model_id: opts.model_id })) });
    await until(() => qa(target, '#pg-panel tbody tr').length === 3, '3 detections'); expect(predictCalls).toBe(1);
    click(q<HTMLButtonElement>(target, '[data-per-class-thresholds] button.pc-toggle'));
    setInput(q<HTMLInputElement>(target, '[data-class-threshold-row="0"] input[type="number"]'), '0.7', 'change');
    expect([qa(target, '#pg-panel tbody tr').length, target.querySelector('[data-per-class-badge]')?.textContent, predictCalls]).toEqual([2, '1 override', 1]);
    click(q<HTMLButtonElement>(target, '[data-per-class-import-btn]'));
    setInput(q<HTMLTextAreaElement>(target, '[data-per-class-import] textarea'), JSON.stringify({ global: { best_conf: 0.3 }, per_class: [{ class: 0, best_conf: 0.9 }, { class: 1, best_conf: 0.45 }] }));
    click(q<HTMLButtonElement>(target, '[data-per-class-apply]'));
    expect([qa(target, '#pg-panel tbody tr').length, target.querySelector('[data-per-class-badge]')?.textContent, predictCalls, target.querySelector('#pg-panel tbody tr')?.textContent]).toEqual([1, '2 overrides', 1, expect.stringContaining('square')]);
    clickTab(target, 'Classes'); expect(target.querySelector('[data-class-conf-override="1"]')?.textContent?.trim()).toBe('≥0.45');
    clickTab(target, 'JSON'); const parsedJ = JSON.parse((await until(() => target.querySelector('#pg-panel pre'), 'JSON view')).textContent!.replace(/\u00a0/g, ' ')) as { filter: { per_class_conf?: Record<string, number> }; boxes: unknown[] };
    expect([parsedJ.filter.per_class_conf, parsedJ.boxes.length]).toEqual([{ '0': 0.9, '1': 0.45 }, 1]);
    click(q<HTMLButtonElement>(target, '[data-per-class-reset-all]')); clickTab(target, 'Detections');
    expect([qa(target, '#pg-panel tbody tr').length, target.querySelector('[data-per-class-badge]')?.textContent, predictCalls]).toEqual([3, 'Default', 1]); view.unmount();

    const apiS = new MockApi('normal', 0); apiS.imageUrl = async () => 'data:,'; hub.api = apiS; hub.mode = 'mock';
    session.set({ source: null, pred: null, runOn: 'server', conf: 0.25, iou: 0.7, maxDet: 300, perClassConf: { 0: 0.85 }, perClassModelId: 'm_shapes_s', perClassClasses: ['circle', 'square', 'triangle'], labels: true, scores: true, truth: false, hidden: [] });
    const other = (await apiS.models()).find((m) => m.id !== 'm_shapes_s' && m.classes[0] !== 'circle')!;
    const s2u = mountPlaygroundView(pg, { api: apiS, path: `#/playground?model=${other.id}` });
    await until(() => s2u.target.querySelector('[data-per-class-badge]')?.textContent === 'Default', 'cleared override'); expect(session.get()?.perClassConf).toEqual({});

    const emptyPred = makePred([], { model_id: 'm_q8', image: { width: 640, height: 640 }, device: 'cpu', backend: 'cpu' });
    const int8Info = makeDetectorInfo({ precision: 'int8', family: 'folo2', headMode: 'o2o', hasIouHead: true, modelId: 'm_q8' });
    const v1 = mountView(() => <PlaygroundTiming compare={false} narrow={false} modelA={null} modelB={null} predA={emptyPred} predB={null} predictingA={false} predictingB={false} resultMsA={0.12} engineInfo={int8Info} />);
    expect([v1.container.querySelector('[data-browser-precision="int8"]')?.textContent, v1.container.querySelector('[data-precision-fallback]'), v1.container.querySelector('[data-browser-engine-info]')?.textContent]).toEqual(['INT8', null, expect.stringContaining('folo2-n · FOLO v2 · o2o · IoU head')]);
    expect(v1.container.querySelector('[data-browser-engine-info]')?.textContent).not.toContain('· INT8');
    const v2 = mountView(() => <PlaygroundTiming compare={false} narrow={false} modelA={null} modelB={null} predA={{ ...emptyPred, backend: 'webgpu', device: 'gpu:0' }} predB={null} predictingA={false} predictingB={false} resultMsA={0.08} engineInfo={{ ...int8Info, backend: 'webgpu', device: 'gpu:0', precision: 'f32', precisionFallback: 'int8 inference runs on the CPU; running in f32 on WebGPU' }} />);
    expect([v2.container.querySelector('[data-browser-precision="int8"]'), v2.container.querySelector('[data-precision-fallback]')?.textContent]).toEqual([null, 'int8 inference runs on the CPU; running in f32 on WebGPU']);
    expect(v2.container.querySelector('[data-browser-engine-info]')?.textContent).not.toContain('· INT8');
    const onReset = vi.fn();
    const v3 = mountView(() => <ResultsPanel result={{ boxes: [], ms: 0.1 }} rows={[]} predicting={false} notice={null} json={null} pred={makePred([makeBox(0, 'circle', 0.5, 0, 0, 10, 10)], { image: { width: 100, height: 100 } })} conf={0.25} hasPerClassOverrides={true} onResetPerClass={onReset} hidden={new Set()} tabRow={null} activeIdx={null} selectedIdx={null} onrowkey={() => {}} />);
    expect(v3.container.textContent).toContain('per-class threshold'); btn(v3.container, 'Reset per-class thresholds').click(); expect(onReset).toHaveBeenCalledTimes(1);
  });

  it('keeps PerClassThresholds numeric input synced after repeated clamping, rounding, and invalid edits', () => {
    const globalConf = signal(0.25), pcc = signal<PerClassConfMap>({});
    const { container } = mountView(() => (
      <PerClassThresholds
        modelId="m_shapes_s"
        modelName="shapes-s"
        classes={classes}
        globalConf={globalConf.get()}
        perClassConf={pcc.get()}
        onSetClassConf={(id, v) => pcc.set((cur) => normalizePerClassConf({ ...cur, [id]: v }))}
        onClearClassConf={(id) => pcc.set((cur) => { const next = { ...cur }; delete next[id]; return next; })}
        onResetAll={() => pcc.set({})}
        onImport={(res) => { if (res.globalConf !== null) globalConf.set(res.globalConf); pcc.set(normalizePerClassConf(res.perClassConf)); }}
      />
    ));
    click(q<HTMLButtonElement>(container, 'button.pc-toggle'));
    const numInput = q<HTMLInputElement>(container, '[data-class-threshold-row="0"] input[type="number"]');
    const slider = q<HTMLInputElement>(container, '[data-class-threshold-row="0"] input[type="range"]');

    // Repeated upper-bound clamping: 1.5 -> 1, then 2.5 -> 1 must keep the input synced to "1".
    setInput(numInput, '1.5', 'change');
    expect([pcc.peek()[0], slider.value, numInput.value]).toEqual([1, '1', '1']);
    setInput(numInput, '2.5', 'change');
    expect([pcc.peek()[0], slider.value, numInput.value]).toEqual([1, '1', '1']);

    // Repeated lower-bound clamping: -0.5 -> 0, then -9 -> 0 must keep the input synced to "0".
    setInput(numInput, '-0.5', 'change');
    expect([pcc.peek()[0], slider.value, numInput.value]).toEqual([0, '0', '0']);
    setInput(numInput, '-9', 'change');
    expect([pcc.peek()[0], slider.value, numInput.value]).toEqual([0, '0', '0']);

    // Precision rounding and equivalent formatting normalize back to canonical value.
    setInput(numInput, '0.5', 'change');
    expect([pcc.peek()[0], slider.value, numInput.value]).toEqual([0.5, '0.5', '0.5']);
    setInput(numInput, '0.50004', 'change');
    expect([pcc.peek()[0], numInput.value]).toEqual([0.5, '0.5']);
    setInput(numInput, '0.50', 'change');
    expect([pcc.peek()[0], numInput.value]).toEqual([0.5, '0.5']);

    // Non-finite or badInput edits keep the existing override and restore displayed text.
    setInput(numInput, '1e309', 'change');
    expect([pcc.peek()[0], numInput.value]).toEqual([0.5, '0.5']);
    Object.defineProperty(numInput, 'validity', { configurable: true, value: { badInput: true } });
    setInput(numInput, '', 'change');
    expect([pcc.peek()[0], numInput.value]).toEqual([0.5, '0.5']);
    Object.defineProperty(numInput, 'validity', { configurable: true, value: { badInput: false } });

    // Uncommitted intermediate text while typing is left alone until change/blur.
    numInput.value = '0.35';
    numInput.dispatchEvent(new Event('input', { bubbles: true }));
    flushSync();
    expect([pcc.peek()[0], numInput.value]).toEqual([0.5, '0.35']);
    numInput.dispatchEvent(new Event('change', { bubbles: true }));
    flushSync();
    expect([pcc.peek()[0], slider.value, numInput.value]).toEqual([0.35, '0.35', '0.35']);

    // Already-clamped via slider (1), then entering out-of-range (1.5) stays synced to "1".
    setInput(slider, '1', 'input');
    expect([pcc.peek()[0], numInput.value]).toEqual([1, '1']);
    setInput(numInput, '1.5', 'change');
    expect([pcc.peek()[0], slider.value, numInput.value]).toEqual([1, '1', '1']);

    // Clearing via empty or whitespace resets override and normalizes DOM text to "".
    setInput(numInput, '   ', 'change');
    expect([pcc.peek()[0], slider.value, numInput.value]).toEqual([undefined, '0.25', '']);

    // Blur clears badInput on an empty input (when browser suppresses change because value stayed "").
    let clearedViaValueWrite = false;
    const valDesc = Object.getOwnPropertyDescriptor(HTMLInputElement.prototype, 'value')!;
    Object.defineProperty(numInput, 'validity', { configurable: true, value: { badInput: true } });
    Object.defineProperty(numInput, 'value', {
      configurable: true,
      get() { return valDesc.get!.call(this); },
      set(v: string) { if (v === '0') clearedViaValueWrite = true; valDesc.set!.call(this, v); },
    });
    numInput.dispatchEvent(new FocusEvent('blur', { bubbles: true }));
    flushSync();
    expect([clearedViaValueWrite, pcc.peek()[0], numInput.value]).toEqual([true, undefined, '']);
  });
});
