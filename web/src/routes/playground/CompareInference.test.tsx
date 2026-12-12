// @vitest-environment happy-dom
// Playground Compare A/B, Export, and Inference Options (SAHI / TTA) unit & integration tests.
import { createRoot, flush as flushSync, signal } from 'fw';
import { afterEach, describe, expect, it, vi } from 'vitest';
import { hub } from '$lib/api/index';
import { MockApi } from '$lib/api/mock';
import type { PredictOptions, Prediction } from '$lib/api/types';
import { BrowserEngine } from '$lib/inference/browser';
import { router } from '$lib/router';
import { pendingBlobRevokeCount, revokePendingBlobUrls } from '$lib/tableExport';
import Playground from '../Playground';
import { resolveInferenceAvailability, useInferenceOptions } from './InferenceOptions';
import { predictionJson, whereLabel } from './playgroundState';
import { ALL, FETCH, isPredictionCutAt, needsCompletionAt, sourceImageKey, type RunOn, type Source } from './predict';
import { session } from './session';
import {
  btn,
  cleanupPlayground,
  click,
  clickTab,
  findBtn,
  makeBatchItem,
  makeBox,
  makeCompareInput,
  makeDeferred,
  makeDenseBoxes,
  makeFakeWasm,
  makeFileSource,
  makeLiveApi,
  makePred,
  mockCanvas2d,
  mockDownloads,
  mockWebcam,
  mountPlaygroundView,
  mountView,
  openPlaygroundSample,
  PNG_1X1,
  q,
  qa,
  setInput,
  sleep,
  textOf,
  until,
  type MountOpts,
} from './testHelpers';
import { batchPredKey, buildBatchJson } from './useBatchSession';
import { createCompareController } from './useCompare';

const pg = () => <Playground />;
const openCompare = (opts: MountOpts & { waitForRows?: boolean } = {}) =>
  openPlaygroundSample(pg, { path: '#/playground?model=m_hard_s', syncHistory: true, ...opts });

async function openInfPanel(target: HTMLElement) {
  click(await until(() => target.querySelector<HTMLButtonElement>('[data-inference-options] button.inf-toggle'), 'inf toggle'));
  return until(() => target.querySelector('[role="radiogroup"][aria-label="Inference mode"]'), 'mode selector');
}

afterEach(cleanupPlayground);

describe('Playground: Compare A/B and Export', () => {
  it('makes zero extra predictions when off, runs Model B on toggle, swaps cleanly keeping picker focus & stage identity, and resets zoom on image switch', async () => {
    const { target, predictSpy } = await openCompare();
    expect([predictSpy.mock.calls.length, target.querySelector('[data-compare-view]')]).toEqual([1, null]);

    const cmpBtn = btn(target, 'Compare A/B');
    expect(cmpBtn.getAttribute('aria-pressed')).toBe('false');
    click(cmpBtn);
    expect(cmpBtn.getAttribute('aria-pressed')).toBe('true');

    await until(() => target.querySelector('[data-compare-view="side-by-side"]'), 'side-by-side stage');
    await until(() => predictSpy.mock.calls.length === 2, 'Model B prediction');
    expect(target.querySelector('#pg-compare-summary')?.textContent).toContain('A/B Summary');
    expect([!!target.querySelector('[data-compare-side="a"]'), !!target.querySelector('[data-compare-side="b"]')]).toEqual([true, true]);

    click(btn(target, /^Split$/, '[role="radio"]'));
    const divider = await until(() => target.querySelector<HTMLElement>('.split-divider[role="slider"]'), 'split divider');
    expect(divider.getAttribute('aria-valuenow')).toBe('50');
    divider.dispatchEvent(new KeyboardEvent('keydown', { key: 'ArrowRight', shiftKey: true, bubbles: true }));
    flushSync();
    expect(divider.getAttribute('aria-valuenow')).toBe('60');

    const surface = divider.parentElement!;
    vi.spyOn(surface, 'getBoundingClientRect').mockReturnValue(new DOMRect(16, 50, 300, 220));
    for (const [key, start, x] of [['Home', 0, 40], ['End', 100, 292]] as const) {
      divider.dispatchEvent(new KeyboardEvent('keydown', { key, bubbles: true }));
      flushSync();
      expect(divider.getAttribute('aria-valuenow')).toBe(String(start));
      expect(surface.querySelector<HTMLElement>('.split-line')!.style.left).toBe(`${start}%`);
      // Picking up the inset grip must not move the image split.
      divider.dispatchEvent(new PointerEvent('pointerdown', { pointerId: 2, clientX: x, button: 0, bubbles: true }));
      flushSync();
      expect(divider.getAttribute('aria-valuenow')).toBe(String(start));
      const edge = start === 0 ? 316 : 16;
      window.dispatchEvent(new PointerEvent('pointermove', { pointerId: 2, clientX: (edge + x) / 2 }));
      flushSync();
      expect(divider.getAttribute('aria-valuenow')).toBe('50');
      window.dispatchEvent(new PointerEvent('pointerup', { pointerId: 2 }));
    }
    click(btn(target, /^Side by side$/, '[role="radio"]'));
    const stage = await until(() => target.querySelector('[data-compare-view="side-by-side"]'), 'side-by-side stage restored');

    click(q<HTMLButtonElement>(target, '[data-zoom="in"]'));
    expect(target.querySelector('.zoom-pct')?.textContent).toBe('150%');

    const dl = mockDownloads('blob:compare-json-');
    click(q<HTMLButtonElement>(target, 'button[aria-label="Export detections JSON"]'));
    expect([dl.createUrl.mock.calls.length, dl.clickSpy.mock.calls.length]).toEqual([1, 1]);

    const selects = () => qa<HTMLSelectElement>(target, 'aside.rail select');
    const [a0, b0] = selects().map((s) => s.value);
    const callsBeforeSwap = predictSpy.mock.calls.length;
    click(q<HTMLButtonElement>(target, 'button[aria-label="Swap Model A and Model B"]'));
    expect(selects().map((s) => s.value)).toEqual([b0, a0]);
    expect([router.route.query.get('model'), router.route.query.get('modelB')]).toEqual([b0, a0]);
    await sleep();
    expect(predictSpy.mock.calls.length).toBe(callsBeforeSwap);

    for (const sel of selects()) {
      sel.focus();
      setInput(sel, [...sel.options].find((o) => o.value !== sel.value)!.value, 'change');
      expect(document.activeElement).toBe(sel);
    }
    await sleep();
    flushSync();
    expect(target.querySelector('[data-compare-view="side-by-side"]')).toBe(stage);

    click(q<HTMLButtonElement>(target, 'button[aria-label="Clear image"]'));
    (await until(() => target.querySelector<HTMLButtonElement>('button.sample'), 'sample after clear')).click();
    await until(() => target.querySelector('[data-compare-view="side-by-side"]'), 'compare stage on new image');
    expect(target.querySelector('.zoom-pct')?.textContent).toBe('Fit');

    click(btn(target, 'Compare A/B'));
    expect([target.querySelector('[data-compare-view]'), target.querySelector('#pg-compare-summary')]).toEqual([null, null]);
  });

  it('shows Retry B on Model B failure, handles pending camera stop & missing getUserMedia, and isolates B-only class hiding', async () => {
    const api = new MockApi('normal', 0);
    api.imageUrl = async () => PNG_1X1;
    const origPredict = api.predict.bind(api);
    let failB = true;
    api.predict = async (input, opts) => (opts.model_id === 'm_shapes_n' && failB ? Promise.reject(new Error('Model B offline')) : origPredict(input, opts));
    const s1 = await openCompare({ api, path: '#/playground?model=m_hard_s&compare=1&modelB=m_shapes_n', waitForRows: false });
    const retryB = await until(() => findBtn(s1.target, 'Retry B'), 'Retry B button');
    expect(s1.target.querySelector('.ab-sum .delta')).toBeNull();
    click(btn(s1.target, 'Model B', '[role="radio"]'));
    click(q<HTMLButtonElement>(s1.target, '#pg-json'));
    await until(() => s1.target.querySelector('#pg-panel pre'), 'compare JSON while B failed');
    failB = false;
    retryB.click();
    await until(() => s1.target.querySelector('.ab-sum .delta') !== null, 'delta restored after Retry B');
    cleanupPlayground();

    const sNoCam = mountPlaygroundView(pg, { path: '#/playground', syncHistory: true });
    click(await until(() => findBtn(sNoCam.target, 'Live camera'), 'live camera button'));
    expect((await until(() => sNoCam.target.querySelector('[data-live-media="webcam"] [role="alert"]'), 'inline camera error')).textContent).toContain('Camera access is unavailable');
    cleanupPlayground();

    const stop = vi.fn(), pending = makeDeferred<MediaStream>();
    mockWebcam({ getUserMedia: () => pending.promise });
    const sCam = mountPlaygroundView(pg, { path: '#/playground', syncHistory: true });
    click(await until(() => findBtn(sCam.target, 'Live camera'), 'live camera button'));
    click(btn(await until(() => sCam.target.querySelector('[data-media-bar="webcam"]'), 'webcam bar'), 'Stop camera'));
    pending.resolve({ getTracks: () => [{ stop }] } as unknown as MediaStream);
    await sleep(10);
    expect(stop).toHaveBeenCalledTimes(1);
    cleanupPlayground();

    const apiCls = new MockApi('normal', 0);
    apiCls.imageUrl = async () => PNG_1X1;
    const origModels = apiCls.models.bind(apiCls);
    const overrides: Record<string, string[]> = { m_hard_s: ['circle', 'square'], m_shapes_s: ['circle', 'star'], m_shapes_n: ['car', 'truck'] };
    apiCls.models = async () => (await origModels()).map((m) => (overrides[m.id] ? { ...m, classes: overrides[m.id]! } : m));
    apiCls.predict = async (_input, opts) => makePred(
      opts.model_id === 'm_shapes_n' ? [makeBox(0, 'car', 0.9, 20, 20, 80, 80), makeBox(1, 'truck', 0.85, 90, 20, 140, 80)] : [makeBox(0, 'circle', 0.9)],
      { model_id: opts.model_id },
    );
    const { target } = await openCompare({ api: apiCls, path: '#/playground?model=m_hard_s&compare=1&modelB=m_shapes_n', waitForRows: false });
    await until(() => target.querySelector('.ab-sum .delta') !== null, 'both predictions loaded');
    click(btn(target, 'Model B', '[role="radio"]'));
    clickTab(target, 'Classes');
    click(await until(() => findBtn(target, 'car', '#pg-panel ul.counts button'), 'car toggle'));
    const readKpi = () => qa(q(target, '.ab-sum .k-vals'), ':scope > span').map(textOf);
    expect(readKpi()).toEqual(['A 1', 'vs', 'B 1', 'Δ 0']);

    const selectA = qa<HTMLSelectElement>(target, 'aside.rail select')[0]!;
    selectA.focus();
    setInput(selectA, 'm_shapes_s', 'change');
    expect(document.activeElement).toBe(selectA);
    await until(() => readKpi()[0] === 'A 1' && readKpi()[2] === 'B 1', 'B car stayed hidden');
    setInput(selectA, 'm_shapes_n', 'change');
    expect(document.activeElement).toBe(selectA);
    await until(() => readKpi()[2] === 'B 2', 'B car unhidden when Model A includes car');
  });

  it('shows class-diff breakdown & Compare PNG/JSON exports, and avoids cross-frame stale diffs or unsynced video summaries', async () => {
    const { target } = await openCompare({
      path: '#/playground?model=m_hard_s&compare=1&modelB=m_shapes_n&view=split', waitForRows: false,
      predict: async (_input, opts) => makePred(
        opts.model_id === 'm_hard_s'
          ? [makeBox(0, 'circle', 0.92, 10, 10, 60, 60), makeBox(1, 'square', 0.86, 70, 10, 120, 60)]
          : [makeBox(0, 'circle', 0.95, 12, 12, 62, 62), makeBox(2, 'triangle', 0.88, 140, 20, 190, 70)],
        { model_id: opts.model_id },
      ),
    });
    const diffStrip = await until(() => target.querySelector<HTMLElement>('[data-class-diff]'), 'class diff strip');
    const pills = qa<HTMLButtonElement>(diffStrip, 'button.diff-pill');
    expect(pills.map(textOf)).toEqual(['Both 1', 'Only A 1', 'Only B 1']);
    const clsNames = () => qa(target, '.cls-table tbody td.lead .truncate').map(textOf);
    click(pills[1]!);
    expect(clsNames()).toEqual(['square']);
    click(pills[1]!);
    expect(clsNames().sort()).toEqual(['circle', 'square', 'triangle']);

    const canvas = mockCanvas2d();
    vi.stubGlobal('createImageBitmap', async () => ({ width: 640, height: 480, close: () => {} }));
    const dl = mockDownloads('blob:cmp-summary/');
    const pngBtn = btn(target, 'Side-by-side PNG', '[data-compare-export] button');
    expect(pngBtn.getAttribute('aria-label')).toBeNull();
    pngBtn.click();
    await vi.waitFor(() => expect(dl.downloads).toHaveLength(1));
    expect(dl.downloads[0]!.filename).toMatch(/\.png$/);
    // Side-by-side export draws Model A at x=0 and Model B at x > 0 even while stage is in split mode.
    expect(canvas.drawImageCalls.map((c) => c[0])).toEqual([0, expect.any(Number)]);
    expect(canvas.drawImageCalls[1]![0]).toBeGreaterThan(640);
    revokePendingBlobUrls();

    const jsonBtn = btn(target, 'Compare JSON', '[data-compare-export] button');
    expect(jsonBtn.getAttribute('aria-label')).toBeNull();
    click(jsonBtn);
    const parsed = JSON.parse(await dl.blobs.at(-1)!.text());
    expect([parsed.mode, parsed.comparison.class_diff]).toEqual(['compare', { both: ['circle'], only_a: ['square'], only_b: ['triangle'] }]);
    expect(pendingBlobRevokeCount()).toBe(1);
    revokePendingBlobUrls();
    expect([pendingBlobRevokeCount(), dl.revokedUrls.at(-1)]).toEqual([0, 'blob:cmp-summary/2']);

    click(pills[1]!);
    expect(pills[1]!.getAttribute('aria-pressed')).toBe('true');
    clickTab(target, 'Classes');
    click(await until(() => findBtn(target, 'square', '#pg-panel ul.counts button'), 'square toggle'));
    expect([pills[1]!.disabled, pills[1]!.getAttribute('aria-pressed'), clsNames().sort()]).toEqual([true, 'false', ['circle', 'triangle']]);
    cleanupPlayground();

    let holdSecondB: (() => void) | null = null, bCalls = 0;
    const s2 = mountPlaygroundView(pg, {
      path: '#/playground?model=m_hard_s&compare=1&modelB=m_shapes_n', syncHistory: true,
      predict: async (_input, opts) => {
        if (opts.model_id === 'm_shapes_n') {
          if (++bCalls === 2) await new Promise<void>((res) => (holdSecondB = res));
          return makePred([makeBox(0, 'triangle', 0.9, 20, 20, 80, 80)], { model_id: opts.model_id });
        }
        return makePred([makeBox(0, 'circle', 0.92)], { model_id: opts.model_id });
      },
    });
    const getSamples = () => { const list = qa<HTMLButtonElement>(s2.target, 'button.sample'); return list.length >= 2 ? list : null; };
    (await until(getSamples, 'two samples'))[0]!.click();
    await until(() => s2.target.querySelector('[data-class-diff]'), 'frame 1 class diff');
    click(q<HTMLButtonElement>(s2.target, 'button[aria-label="Clear image"]'));
    (await until(getSamples, 'samples after clear'))[1]!.click();
    await until(() => holdSecondB !== null, 'Model B second request in flight');
    await sleep();
    flushSync();
    expect(s2.target.querySelector('[data-class-diff]')).toBeNull();
    holdSecondB!();
    await until(() => s2.target.querySelector('[data-class-diff]'), 'frame 2 class diff');

    const unsynced = signal(false), predA = signal(makePred([makeBox(0, 'circle', 0.9)], { model_id: 'm_a' }));
    const src = signal<Source | null>(makeFileSource('frame.jpg', { url: 'blob:video-frame-1', width: 640, height: 480 }));
    const engine = new BrowserEngine(), srcKey = sourceImageKey(src.get()!);
    let dispose!: () => void;
    try {
      const ctrl = createRoot((d) => {
        dispose = d;
        const c = createCompareController(makeCompareInput({
          engine, predA: predA as never, predSourceKeyA: signal<string | null>(srcKey),
          resultA: () => ({ boxes: [...predA.get().boxes], ms: 1 }), rowsA: () => predA.get().boxes.map((b, i) => ({ b, i })),
          source: src, isUnsyncedVideoPreview: () => unsynced.get(),
        }));
        c.predB.set(makePred([makeBox(0, 'circle', 0.85, 12, 12, 52, 52)], { model_id: 'm_b' }));
        c.predBSourceKey.set(srcKey);
        return c;
      });
      expect(ctrl.summary.get().classDiff).toEqual({ both: ['circle'], onlyA: [], onlyB: [] });
      expect(ctrl.compareJson.get()).not.toBeNull();
      unsynced.set(true);
      flushSync();
      expect(ctrl.summary.get()).toMatchObject({ classDiff: null, countA: null, countB: null });
      expect(ctrl.compareJson.get()).toBeNull();
    } finally { dispose?.(); engine.dispose(); }
  });
});

describe('Playground Inference Options (SAHI / TTA)', () => {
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

  it('reflects SAHI/TTA metadata, wires live server payloads/aborts, and disables on older or mock servers', async () => {
    const samplePred = makePred([makeBox(0, 'bolt', 0.91, 10, 20, 50, 60)], {
      model_id: 'm_1', image: { width: 1280, height: 720 }, backend: 'webgpu',
      inference: { mode: 'sahi', tile_size: 512, overlap: 0.2, full_image: true },
    });
    expect(whereLabel(samplePred)).toBe('browser · WebGPU · SAHI 512px');
    expect([batchPredKey('m_1', 'webgpu'), batchPredKey('m_1', 'webgpu', 'sahi:512:0.2:1')]).toEqual(['m_1|webgpu', 'm_1|webgpu|sahi:512:0.2:1']);
    expect(predictionJson(samplePred, true, samplePred.boxes, { conf: 0.25, iou: 0.7, maxDet: 300, o2o: false })?.inference).toEqual(samplePred.inference);
    const batch = buildBatchJson({
      items: [makeBatchItem({ id: 'b1', name: 'frame01.jpg', width: 1280, height: 720, pred: samplePred, predKey: 'm_1|webgpu|sahi:512:0.2:1', status: 'done' })],
      modelId: 'm_1', modelName: 'fasteners-n', runOn: 'webgpu', inference: samplePred.inference,
      filter: { conf: 0.25, iou: 0.7, maxDet: 300, o2o: false }, hidden: new Set(), classes: ['bolt'],
    });
    expect(batch.inference).toEqual(samplePred.inference);

    const api = makeLiveApi(['run_cli', 'predict_options']);
    const seen: PredictOptions[] = [], signals: (AbortSignal | undefined)[] = [];
    const origPredict = api.predict.bind(api);
    api.predict = vi.fn(async (input, opts, sig?: AbortSignal) => (seen.push(opts), signals.push(sig), origPredict(input, opts)));

    const { target } = await openPlaygroundSample(pg, { api, mode: 'live', features: ['run_cli', 'predict_options'] });
    expect([seen.length, seen[0]?.tile, seen[0]?.tta]).toEqual([1, undefined, undefined]);

    const modeGroup = await openInfPanel(target);
    btn(modeGroup, /^SAHI$/).click();
    await until(() => seen.length === 2, 'SAHI call');
    expect(seen[1]?.tile).toEqual({ tile_width: 640, tile_height: 640, overlap_x: 0.2, overlap_y: 0.2, full_image: true, max_det: 30_000 });
    expect(seen[1]?.max_det).toBe(30_000);
    await until(() => target.querySelector('section[aria-labelledby="pg-timing"]')?.textContent?.includes('SAHI 640px'), 'SAHI timing');

    btn(q(target, '[role="radiogroup"][aria-label="Tile size"]'), /^512$/).click();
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
    cleanupPlayground();

    const sOld = mountPlaygroundView(pg, { mode: 'live', features: ['run_cli'] });
    const g1 = await openInfPanel(sOld.target);
    expect([btn(g1, /^SAHI$/).disabled, btn(g1, /^TTA$/).disabled]).toEqual([true, true]);
    const note = q(sOld.target, '.inf-note');
    expect(note.textContent).toMatch(/predict_options|does not support SAHI/i);
    expect(g1.getAttribute('aria-describedby')).toContain(note.id);
    cleanupPlayground();

    const sMock = mountPlaygroundView(pg, { mode: 'live', features: ['run_cli', 'predict_options'], serverMock: true });
    const g2 = await openInfPanel(sMock.target);
    expect([btn(g2, /^SAHI$/).disabled, btn(g2, /^TTA$/).disabled]).toEqual([true, true]);
    hub.serverMock = false;
    hub.features = ['run_cli'];
    flushSync();
    expect([btn(g2, /^SAHI$/).disabled, btn(g2, /^TTA$/).disabled]).toEqual([true, true]);
  });

  it('preserves SAHI across keepSession, skips dense SAHI completion replays, and avoids ETag-less Compare Model B download loops', async () => {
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

    const s2 = mountPlaygroundView(pg, { api, mode: 'live', features: ['run_cli', 'predict_options'] });
    await until(() => s2.target.querySelector('#pg-panel tbody tr'), 'restored SAHI detections');
    expect([s2.target.querySelector('[data-inference-options] .inf-badge')?.textContent, seen.length]).toEqual(['SAHI 640px', 2]);
    btn(await openInfPanel(s2.target), /^Standard$/).click();
    await until(() => seen.length === 3, 'standard re-run');
    expect([seen[2]?.tile, seen[2]?.tta]).toEqual([undefined, undefined]);
    await until(() => session.get()?.pred !== null, 'standard saved');

    const cur = session.get()!;
    s2.view.unmount();
    session.set({
      ...cur,
      inference: { mode: 'sahi', tile: { tileSize: 640, overlap: 0.2, fullImage: true }, tta: { hflip: true, scales: [0.83, 1, 1.17] } },
      pred: { ...cur.pred!, inference: { mode: 'sahi', tile_size: 640, overlap: 0.2, full_image: true } },
    });
    const s3 = mountPlaygroundView(pg, { api, mode: 'live', features: ['run_cli'] });
    await until(() => seen.length === 4, 're-run as standard');
    expect([seen[3]?.tile, seen[3]?.tta]).toEqual([undefined, undefined]);
    cleanupPlayground();

    const denseSahi = makePred(makeDenseBoxes(FETCH.max_det + 200, { step: 0.00001, spread: false, name: 'bolt' }), {
      model_id: 'm_hard_s', image: { width: 640, height: 640 }, inference: { mode: 'sahi', tile_size: 640, overlap: 0.2, full_image: true },
    });
    const cappedSahi = { ...denseSahi, boxes: makeDenseBoxes(ALL.max_det, { step: 0.00001, spread: false, name: 'bolt' }) };
    expect([isPredictionCutAt(denseSahi, 0.01), needsCompletionAt(denseSahi, 0.01), isPredictionCutAt(cappedSahi, 0.01), needsCompletionAt(cappedSahi, 0.01)]).toEqual([false, false, true, false]);

    const seenDense: PredictOptions[] = [];
    const apiDense = makeLiveApi(['run_cli', 'predict_options']);
    const origDense = apiDense.predict.bind(apiDense);
    apiDense.predict = vi.fn(async (input, opts) => (seenDense.push(opts), opts.tile ? denseSahi : origDense(input, opts)));
    const sDense = await openPlaygroundSample(pg, { api: apiDense, mode: 'live', features: ['run_cli', 'predict_options'], path: '#/playground?model=m_hard_s&conf=0.01', waitForRows: false });
    await until(() => seenDense.length === 1, 'initial run');
    btn(await openInfPanel(sDense.target), /^SAHI$/).click();
    await until(() => seenDense.length === 2, 'single SAHI run');
    await until(() => sDense.target.querySelector('section[aria-labelledby="pg-timing"]')?.textContent?.includes('SAHI 640px'), 'SAHI settled');
    await sleep(60);
    flushSync();
    expect([seenDense.length, seenDense[1]?.max_det]).toEqual([2, ALL.max_det]);
    cleanupPlayground();

    const apiCmp = makeLiveApi(['run_cli', 'predict_options']);
    let downloads = 0;
    apiCmp.modelWeightsTag = vi.fn(async () => null);
    apiCmp.modelWeights = vi.fn(async () => (++downloads, new ArrayBuffer(16)));
    hub.api = apiCmp; hub.features = ['run_cli', 'predict_options']; hub.mode = 'live';
    const wasm = makeFakeWasm({
      detectTiled: ({ backend, modelId }) => makePred([makeBox(0, 'bolt', 0.9, 1, 1, 5, 5)], { model_id: modelId, image: { width: 10, height: 10 }, device: 'cpu', backend }),
    });
    const engine = wasm.makeEngine(), runOnA = signal<RunOn>('server');
    let cmp!: ReturnType<typeof createCompareController>;
    const catalog = await apiCmp.models();
    const modelA = { ...catalog[0]!, id: 'm_a', name: 'A', classes: ['bolt'] };
    const modelB = { ...catalog[0]!, id: 'm_b', name: 'B', classes: ['bolt'] };
    mountView(() => {
      const inf = useInferenceOptions({ runOn: runOnA, compareRunOn: () => (cmp?.compare.get() ? cmp.runOnB.get() : null), engine, browserOff: () => null, serverPredictOptions: () => true });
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
    expect([downloads, wasm.getTiledRuns(), cmp.predB.get()?.inference?.mode]).toEqual([1, 1, 'sahi']);
  });
});
