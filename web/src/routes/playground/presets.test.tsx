// @vitest-environment happy-dom
// Playground inference presets (Fast / Balanced / Accurate), effective settings, legacy server fallback, and live latency-budget auto-profiling tests.
import { flush, onCleanup, signal } from 'fw';
import { afterEach, describe, expect, it, vi } from 'vitest';
import { HttpApi } from '$lib/api/client';
import { hub } from '$lib/api/index';
import { mockEffectiveInference } from '$lib/api/mock/server';
import { MockApi } from '$lib/api/mock';
import { jsonRes, stubFetchCalls } from '$lib/api/testHelpers.testing';
import type { InferencePreset, PredictOptions } from '$lib/api/types';
import { BrowserEngine, DEFAULT_INFERENCE_CONFIG, effectiveSummary } from '$lib/inference/browser';
import Playground from '../Playground';
import ImagePanel from './ImagePanel';
import InferenceOptions, { useInferenceOptions } from './InferenceOptions';
import { askWithFloors, filterIouFor, playgroundEffective, presetCacheKey, type RunOn, type Source } from './predict';
import PresetProfile, { parseBudgetMs, resolvePresetAvailability, usePresetProfiler, type PresetProfilerInput } from './PresetProfile';
import { batchPredKey, useBatchSession } from './useBatchSession';
import { playgroundPath, presetFromUrl, session } from './session';
import {
  balancedPrediction, btn, cleanupPlayground, click, clickTab, findBtn, makeBatchItem, makeBatchSessionInput, makeBox, makeDeferred, makeFakeWasm,
  makeFileSource, makeLiveApi, makeImagePanelProps, makePred, mountController, mountView, openPlaygroundSample, PNG_1X1, q, qa, setInput,
  setViewportWidth, until, waitUrlSettled,
} from './testHelpers';

afterEach(() => { cleanupPlayground(); document.body.innerHTML = ''; });

const pg = () => <Playground />;
async function readPredictionJson(target: HTMLElement, what: string) {
  clickTab(target, 'JSON');
  return JSON.parse((await until(() => target.querySelector('#pg-panel pre'), what)).textContent!.replace(/\u00a0/g, ' '));
}
function recordPredictions(api: MockApi, predict = api.predict.bind(api)) {
  const seen: PredictOptions[] = [];
  api.imageUrl = async () => PNG_1X1;
  api.predict = async (input, options) => { seen.push({ ...options }); return predict(input, options); };
  return seen;
}
const useProfiler = (engine: BrowserEngine, options: Partial<PresetProfilerInput>) => usePresetProfiler({
  modelId: () => 'folo-n', source: () => null, runOn: () => 'server', localWeights: () => new Map(), precision: () => 'auto',
  setPreset: () => {}, engine, serverPresets: () => true, serverProfile: () => true, browserOff: () => null,
  iouOverride: () => null, sliderIou: () => 0.7, resetIou: () => {}, enhanced: () => false, ...options,
});

async function expectClearedIou(target: HTMLElement) {
  expect(findBtn(q(target, '[data-preset-controls]'), /Reset to preset/)).toBeUndefined();
  expect(btn(q(target, 'section[aria-labelledby="pg-thresholds"]'), /^Reset$/).disabled).toBe(true);
  await waitUrlSettled();
  expect(location.hash).not.toContain('iou=');
}

describe('Playground inference presets & latency-budget profiling', () => {
  it('resolves preset availability, budget validation, cache keys, filter IoU, and URL round-trips', () => {
    expect([parseBudgetMs(''), parseBudgetMs('33.3')]).toEqual([{ value: undefined, error: null }, { value: 33.3, error: null }]);
    for (const invalid of ['0', '-5', 'abc']) expect(parseBudgetMs(invalid).error, invalid).toBeTruthy();
    for (const [runOn, wasmProfile] of [['server', true], ['webgpu', false]] as const) {
      expect(resolvePresetAvailability({ runOn, isMock: false, serverPresets: false, serverProfile: false, browserOff: false, wasmProfile }), runOn).toMatchObject({ presets: false, profile: false });
    }
    expect([presetCacheKey('fast', 0.5), presetCacheKey('balanced', null), presetCacheKey('accurate', 0.65)]).toEqual(['fast', 'balanced', 'accurate:iou=0.65']);

    const balPred = balancedPrediction();
    const fastPred = makePred([], { effective: { ...balPred.effective!, preset: 'fast', iou: 1, fusion: 'none', score: 'none' } });
    const suppressedFast = { ...fastPred, effective: { ...fastPred.effective!, iou: 0.62 } };
    expect([filterIouFor(balPred, 0.7, false), filterIouFor(fastPred, 0.7, false), filterIouFor(fastPred, 0.7, true)]).toEqual([1, 0.7, 1]);
    expect([playgroundEffective(balPred, 0.45), playgroundEffective(fastPred, 0.45, true), playgroundEffective(suppressedFast, 0.45), playgroundEffective(fastPred, 0.45)?.iou, fastPred.effective?.iou])
      .toEqual([balPred.effective, fastPred.effective, suppressedFast.effective, 0.45, 1]);
    expect(effectiveSummary(balPred.effective)).toBe('Balanced · COCO o2m · SEBF · dfl-rank · IoU 0.78');
    for (const nms_kind of ['soft_gaussian', 'matrix_gaussian', 'diou']) {
      const gaussian = nms_kind !== 'diou';
      expect(effectiveSummary({ ...balPred.effective!, nms_kind, nms_sigma: gaussian ? 0.5 : null })).toContain(gaussian ? `${nms_kind} σ=0.50` : 'diou · IoU');
    }
    const path = (preset: InferencePreset) => playgroundPath({ model: 'folo-n', source: null, conf: 0.25, iou: 0.7, maxDet: 300, preset });
    const pAcc = path('accurate');
    expect([pAcc, path('balanced'), presetFromUrl(new URLSearchParams(pAcc.split('?')[1]))]).toEqual(['/playground?model=folo-n&preset=accurate', '/playground?model=folo-n', 'accurate']);
  });

  it('preserves explicit 0.70 from the URL and slider, and resets only IoU', async () => {
    const { target, predictSpy } = await openPlaygroundSample(pg, { path: '#/playground?model=folo-n&iou=0.7&conf=0.2&max=24&pcc=0:0.1', syncHistory: true });
    const controls = q(target, '[data-preset-controls]'), last = () => predictSpy.mock.calls.at(-1)?.[1];
    expect(last()?.iou).toBe(0.7);
    const reset = btn(controls, /Reset to preset/);
    reset.focus(); click(reset);
    expect(document.activeElement).toBe(q(target, '#pg-iou'));
    await until(() => controls.textContent?.includes('Preset uses IoU 0.78'), 'preset default');
    expect(last()?.iou).toBeUndefined();
    expect(session.get()).toMatchObject({ iouOverridden: false, conf: 0.2, maxDet: 24, perClassConf: { 0: 0.1 } });
    expect((await readPredictionJson(target, 'prediction JSON')).filter.iou).toBe(0.78);
    const slider = q<HTMLInputElement>(target, 'input[type="range"][min="0.05"]');
    setInput(slider, '0.55');
    await until(() => last()?.iou === 0.55, 'manual IoU');
    setInput(slider, '0.7');
    await until(() => last()?.iou === 0.7 && location.hash.includes('iou=0.7'), 'explicit 0.70');
    expect(session.get()).toMatchObject({ iouOverridden: true, iou: 0.7 });
    click(btn(controls, /^Accurate$/));
    await until(() => last()?.preset === 'accurate' && !location.hash.includes('iou='), 'preset change');
    expect([last()?.iou, session.get()?.iouOverridden]).toEqual([undefined, false]);
  });

  it('uses the live Fast client IoU in settings, timing, and JSON without refetching', async () => {
    const { target, predictSpy } = await openPlaygroundSample(pg, { path: '#/playground?model=folo-n&preset=fast' });
    expect(predictSpy.mock.calls.at(-1)?.[1]).toMatchObject({ preset: 'fast', iou: 1 });
    const requests = predictSpy.mock.calls.length;
    expect(q(target, '[data-effective-inference]').textContent).toContain('IoU 0.70');
    setInput(q<HTMLInputElement>(target, '#pg-iou'), '0.45');
    for (const sel of ['[data-effective-inference]', '[data-timing-effective]']) expect(q(target, sel).textContent).toContain('Fast · COCO o2m · IoU 0.45');
    expect(await readPredictionJson(target, 'Fast JSON')).toMatchObject({ effective: { iou: 0.45 }, filter: { iou: 0.45 } });
    expect(predictSpy.mock.calls).toHaveLength(requests);
  });

  it('discards old recommendations on edits, invalid budgets and cancelled re-profiles', async () => {
    const { api, target } = await openPlaygroundSample(pg, { path: '#/playground?model=folo-n' });
    const controls = q(target, '[data-preset-profiler]');
    click(btn(controls, /Auto-profile/));
    const budget = q<HTMLInputElement>(controls, 'input[aria-label="Latency budget (ms)"]');
    const run = () => click(btn(controls, /Profile device/)), report = () => controls.querySelector('[data-profile-report]');
    setInput(budget, '100'); run(); await until(report, 'first report');
    setInput(budget, '0.01');
    expect([report(), controls.querySelector('.prof-pill')]).toEqual([null, null]);
    run(); await until(() => controls.querySelector('.prof-tag.warn'), 'over budget');
    setInput(budget, '0'); run();
    expect([controls.querySelector('[role="alert"]')?.textContent, report()]).toEqual([expect.stringContaining('positive'), null]);
    setInput(budget, '100');
    expect(controls.querySelector('[role="alert"]')).toBeNull();
    run(); await until(report, 'new report');
    const gate = makeDeferred<Awaited<ReturnType<typeof api.profileModel>>>(), late = await api.profileModel('folo-n', { budget_ms: 100 });
    vi.spyOn(api, 'profileModel').mockImplementationOnce(() => gate.promise);
    run(); expect(report()).toBeNull();
    click(btn(controls, /^Cancel$/));
    gate.resolve(late); await gate.promise; flush();
    expect([report(), controls.querySelector('.prof-pill')]).toEqual([null, null]);
  });

  it('uses legacy capabilities in the no-throughput mock', async () => {
    const { target, predictSpy } = await openPlaygroundSample(pg, { scenario: 'no-throughput', features: null });
    const controls = q(target, '[data-preset-controls]');
    expect(btn(controls, /^Balanced$/).disabled).toBe(true);
    click(btn(controls, /Auto-profile/));
    expect([btn(controls, /Profile device/).disabled, predictSpy.mock.calls.at(-1)?.[1].preset]).toEqual([true, undefined]);
  });

  it('resolves mock tiers and sends checkpoint defaults or overrides through SAHI and TTA', async () => {
    const api = makeLiveApi(['inference_presets', 'predict_options']);
    hub.api = api;
    const model = (await api.models()).find((m) => m.id === 'm_shapes_n')!;
    expect(mockEffectiveInference(model, 'predict', { preset: 'accurate' })).toMatchObject({ checkpoint_profile: 'custom_o2m', score: 'dfl-loop', iou: 0.78 });
    expect(mockEffectiveInference({ ...model, arch: 'folo2-n' }, 'predict', { preset: 'accurate' })).toMatchObject({ checkpoint_profile: 'iou_head', score: 'none', iou: 0.7 });
    const spy = vi.spyOn(api, 'predict').mockImplementation(async (_, opts) => makePred([], { effective: mockEffectiveInference(model, 'predict', opts) }));
    const engine = new BrowserEngine();
    for (const mode of ['sahi', 'tta'] as const) for (const iouOverride of [null, 0.7]) {
      const p = await askWithFloors({ engine, model: model.id, source: makeFileSource('test.png'), on: 'server', file: null, conf: 0.25, iouOverride,
        inference: { ...DEFAULT_INFERENCE_CONFIG, preset: 'accurate', mode }, signal: new AbortController().signal });
      const opts = spy.mock.calls.at(-1)![1];
      expect(opts.iou).toBe(iouOverride ?? undefined);
      if (mode === 'tta') expect(opts.tta?.merge_iou).toBe(iouOverride ?? undefined);
      expect([p.effective?.iou, filterIouFor(p, 0.7, false)]).toEqual([iouOverride ?? 0.78, 1]);
    }
    engine.dispose();
  });

  it('clears Standard profiles and blocks profiling for SAHI and TTA while retaining the preset IoU hint', async () => {
    const features = ['predict_options', 'inference_presets', 'inference_profile'], api = makeLiveApi(features);
    api.imageUrl = async () => PNG_1X1;
    const spy = vi.spyOn(api, 'profileModel');
    const { target } = await openPlaygroundSample(pg, { api, mode: 'live', features, path: '#/playground?model=folo-n' });
    const controls = q(target, '[data-preset-controls]');
    click(btn(controls, /Auto-profile/));
    click(q<HTMLButtonElement>(target, 'button.inf-toggle'));
    const modes = q(target, '[role="radiogroup"][aria-label="Inference mode"]');
    for (const mode of ['SAHI', 'TTA']) {
      click(btn(controls, /Profile device/));
      await until(() => controls.querySelector('[data-profile-report]'), 'Standard profile');
      click(btn(modes, mode));
      expect([btn(controls, /Profile device/).disabled, controls.textContent?.includes('Switch Inference to Standard'), controls.querySelector('[data-profile-report]'), controls.querySelector('.prof-pill')])
        .toEqual([true, true, null, null]);
      await until(() => controls.textContent?.includes('Preset uses IoU 0.78'), 'enhanced IoU hint');
      expect(controls.textContent).not.toContain('Preset uses IoU 1.00');
      click(btn(modes, 'Standard'));
      expect([controls.querySelector('[data-profile-report]'), btn(controls, /Profile device/).disabled]).toEqual([null, false]);
    }
    expect(spy).toHaveBeenCalledTimes(2);
  });

  it('allows mixed-target presets on the capable side and keeps profiling on Model A', async () => {
    hub.api = makeLiveApi([]);
    const engine = makeFakeWasm().makeEngine(), a = signal<RunOn>('server'), b = signal<RunOn>('cpu');
    const { container } = mountView(() => {
      const inf = useInferenceOptions({ runOn: a, compareRunOn: () => b.get(), engine, browserOff: () => null, serverPredictOptions: () => false, serverPresets: () => false });
      inf.setPreset('fast');
      return <InferenceOptions ctrl={inf} profiler={useProfiler(engine, { modelId: () => 'm1', runOn: () => a.get(), compareRunOn: () => b.get(), setPreset: inf.setPreset, serverPresets: () => false, serverProfile: () => false })} />;
    });
    click(btn(container, /Auto-profile Model A/));
    expect([btn(container, /Profile device/).disabled, container.textContent?.includes('Model A uses legacy plain NMS')]).toEqual([true, true]);
    click(btn(container, /^Accurate$/));
    expect(q(container, '.inf-badge').textContent).toBe('Accurate (A: Fast)');
    a.set('cpu'); b.set('server'); flush();
    expect([btn(container, /Profile device/).disabled, container.textContent?.includes('Model B uses legacy plain NMS')]).toEqual([false, true]);
    click(btn(container, /^Balanced$/));
    expect(q(container, '.inf-badge').textContent).toBe('Balanced (B: Fast)');
    a.set('server'); flush();
    expect([q(container, '.inf-badge').textContent, btn(container, /^Accurate$/).disabled]).toEqual(['Fast', true]);
  });

  it('prevents overlapping WebGPU profile calls until cancelled measurements settle', async () => {
    const api = makeLiveApi([]); hub.api = api;
    const result = await api.profileModel('folo-n'), gate = makeDeferred<typeof result>(), profile = vi.fn(() => gate.promise);
    const wasm = makeFakeWasm(), load = wasm.mod.FoloDetector.load;
    wasm.mod.FoloDetector.load = async (...args) => ({ ...await load(...args), profile });
    const engine = wasm.makeEngine(), preset = signal<InferencePreset>('balanced'), localWeights = new Map([['folo-n', new File(['model'], 'weights.folo')]]);
    let ctrl!: ReturnType<typeof usePresetProfiler>;
    const { container } = mountView(() => {
      ctrl = useProfiler(engine, { runOn: () => 'webgpu', localWeights: () => localWeights, setPreset: (p) => preset.set(p) });
      return <PresetProfile preset={preset} setPreset={ctrl.selectPreset} profiler={ctrl} effective={null} />;
    });
    click(btn(container, /Auto-profile/));
    const first = ctrl.run();
    await until(() => profile.mock.calls.length === 1, 'WebGPU profile');
    click(btn(container, /^Cancel$/));
    expect([btn(container, /Cancelling/).disabled, await ctrl.run(), profile.mock.calls.length]).toEqual([true, null, 1]);
    gate.resolve(result);
    expect(await first).toBeNull();
    flush();
    expect([ctrl.report.get(), btn(container, /Profile device/).disabled]).toEqual([null, false]);
    expect(await ctrl.run()).toMatchObject({ backend: 'webgpu' });
    expect(profile).toHaveBeenCalledTimes(2);
  });

  it('caches Run all results with Fast when the first load discovers a legacy WASM bundle', async () => {
    hub.api = makeLiveApi([]);
    const wasm = makeFakeWasm(), engine = wasm.makeEngine();
    const params = makeBatchSessionInput({ engine, runOn: signal<RunOn>('cpu'), localWeights: signal(new Map([['m1', new File(['model'], 'weights.folo')]])),
      inference: () => ({ ...DEFAULT_INFERENCE_CONFIG, preset: 'accurate' }) });
    const batch = mountController(() => useBatchSession(params));
    batch.items.set([makeBatchItem({ id: '1' }), makeBatchItem({ id: '2' })]);
    flush();
    expect(engine.capabilities.profile).toBeNull();
    await batch.runAll(); flush();
    const key = batchPredKey('m1', 'cpu', 'standard', 'auto', 'fast');
    expect([engine.capabilities.profile, batch.items.get().map((i) => i.predKey), batch.canRunAll.get()]).toEqual([false, [key, key], false]);
    await batch.runAll();
    expect(wasm.detectOpts).toHaveLength(2);
  });

  it('invalidates reports and pending browser profiles when weights, probe, or connection change', async () => {
    hub.api = new MockApi('normal', 0);
    const src = signal<Source | null>(makeFileSource('test.png'));
    const weights = () => new Map([['folo-n', new File(['a'], 'local.folo', { lastModified: 1 })]]);
    const files = signal(weights()), engine = new BrowserEngine();
    const ctrl = mountController(() => { onCleanup(() => engine.dispose()); return useProfiler(engine, { source: () => src.get(), runOn: () => 'cpu', localWeights: () => files.get() }); });
    flush(); ctrl.budgetText.set('');
    for (const change of [() => files.set(weights()), () => src.set(makeFileSource('test.png')), () => hub.epoch++]) {
      const report = await ctrl.run();
      expect(report!.reason).toContain(`fast ${report!.presets[0]!.median_ms.toFixed(2)} ms`);
      const pending = ctrl.run();
      change(); flush();
      expect([ctrl.report.get(), await pending]).toEqual([null, null]);
    }
  });

  it('defaults to Balanced without iou=1, switches Fast/Balanced/Accurate, renders effective settings, and profiles with budget apply & override', async () => {
    const api = new MockApi('normal', 0), seen = recordPredictions(api);
    const { target } = await openPlaygroundSample(pg, { api, path: '#/playground?model=folo-n' });
    const waitEffective = (value: string, what: string) => until(() => target.querySelector('[data-effective-inference]')?.textContent?.includes(value), what);
    expect(seen.at(-1)).toMatchObject({ model_id: 'folo-n', preset: 'balanced' });
    expect([seen.at(-1)?.iou, q(target, '[data-effective-inference]').textContent?.includes('Balanced · COCO o2m · SEBF · dfl-rank · IoU 0.78'), q(target, '[data-timing-effective]').textContent?.includes('Balanced · COCO o2m')])
      .toEqual([undefined, true, true]);

    click(btn(q(target, '[data-preset-controls]'), /^Accurate$/));
    await waitEffective('edge refine', 'accurate effective');
    expect(seen.some((opts) => opts.preset === 'accurate')).toBe(true);
    await waitUrlSettled();
    expect(location.hash).toContain('preset=accurate');

    click(btn(q(target, '[data-preset-controls]'), /^Fast$/));
    await waitEffective('Fast · COCO o2m', 'fast effective');
    expect(seen.at(-1)).toMatchObject({ preset: 'fast', iou: 1 });

    click(q<HTMLButtonElement>(target, '[data-preset-profiler] .prof-toggle'));
    const budgetInput = q<HTMLInputElement>(target, 'input[aria-label="Latency budget (ms)"]');
    setInput(budgetInput, '50');
    click(btn(q(target, '[data-preset-profiler]'), /Profile device/));
    const reportEl = await until(() => target.querySelector<HTMLElement>('[data-profile-report]'), 'profile report');
    expect([reportEl.querySelectorAll('[data-profile-preset]').length, reportEl.textContent?.includes('accurate meets the 50.0 ms budget')]).toEqual([3, true]);

    click(btn(reportEl, /Apply Accurate/));
    await waitEffective('Accurate · COCO o2m', 'applied accurate');
    expect(seen.at(-1)?.preset).toBe('accurate');

    click(q<HTMLButtonElement>(reportEl, '[data-profile-preset="fast"]'));
    await until(() => reportEl.textContent?.includes('Override'), 'override tag');
    expect(reportEl.textContent).toContain('Apply Accurate');
    setInput(budgetInput, '0.01');
    click(btn(q(target, '[data-preset-profiler]'), /Profile device/));
    await until(() => target.querySelector('.prof-tag.warn')?.textContent === 'Fastest (over)', 'over budget');
    expect(target.querySelector('.prof-reason.warn')?.textContent).toContain('exceeds');
  });

  it('falls back cleanly to legacy plain NMS when connected to an older server lacking inference_presets', async () => {
    const features = ['export_onnx_switches'], api = makeLiveApi(features);
    const seen = recordPredictions(api, async (_input, opts) => makePred([makeBox(0, 'circle', 0.9, 10, 10, 60, 60)], { model_id: opts.model_id }));
    const { target } = await openPlaygroundSample(pg, { api, mode: 'live', features, path: '#/playground?model=m_shapes_n&preset=accurate' });
    flush();
    const controls = q(target, '[data-preset-controls]');
    expect([seen.at(-1)?.preset, seen.at(-1)?.iou, btn(controls, /^Balanced$/).disabled, btn(controls, /^Accurate$/).disabled, btn(controls, /^Fast$/).disabled,
      controls.textContent?.includes('does not advertise inference presets'), q(target, '.inf-badge').textContent])
      .toEqual([undefined, 1, true, true, false, true, 'Fast']);
  });

  it('sends preset without iou by default, forwards override_preset in profileModel, and enforces PR 3 mock bounds & 409 run_active', async () => {
    const sent = stubFetchCalls((url) => url.endsWith('/profile')
      ? jsonRes({ model_id: 'folo-n', arch: 'folo-n', device: 'gpu:0', precision: 'f32', task: 'predict', probe_size: { width: 640, height: 480 }, probe_source: 'synthetic', warmup: 5, repeats: 20, budget_ms: 25, presets: [], recommended: 'balanced', selected: 'fast', overridden: true, meets_budget: true, reason: 'ok' })
      : jsonRes(makePred([], { model_id: 'folo-n' })));
    const http = new HttpApi('http://127.0.0.1:7878');
    const input = { kind: 'dataset', dataset_id: 'ds_1', image_id: 'img_1' } as const;
    const opts = { model_id: 'folo-n', preset: 'balanced', conf: 0.01, max_det: 1000 } as const;
    await http.predict(input, opts);
    await http.predict(input, { ...opts, iou: 0.62 });
    const prof = await http.profileModel('folo-n', { budget_ms: 25, override_preset: 'fast' });

    const bodies = sent.map(({ init }) => (typeof init.body === 'string' ? JSON.parse(init.body) as Record<string, unknown> : {}));
    expect([bodies[0]?.preset, 'iou' in (bodies[0] ?? {}), bodies[1]?.iou, sent[2]?.url.includes('/api/models/folo-n/profile'), bodies[2], prof.selected, prof.overridden])
      .toEqual(['balanced', false, 0.62, true, { budget_ms: 25, override_preset: 'fast' }, 'fast', true]);

    const mock = new MockApi('normal', 0);
    for (const bad of [{ warmup: 21 }, { repeats: 101 }, { repeats: 0 }, { imgsz: 2080 }, { max_det: 3001 }, { imgsz: 2048, warmup: 10, repeats: 20 }, { dataset_id: 'ds_fasteners' }]) {
      await expect(mock.profileModel('folo-n', bad)).rejects.toMatchObject({ status: 400, code: 'invalid_body' });
    }
    await expect(mock.profileModel('missing', { imgsz: 2048, repeats: 100 })).rejects.toMatchObject({ status: 400 });
    const run = await mock.createRun({
      name: 'active-local', dataset_id: 'ds_fasteners', arch: 'folo-n', epochs: 5, batch: 8, imgsz: 640, device: 'gpu:0', optimizer: 'auto', lr0: 0.01, weights: null,
      augment: { mosaic: 1, close_mosaic: 1, mixup: 0, hsv: [0.015, 0.7, 0.4], fliplr: 0.5, scale: 0.5, translate: 0.1 }, seed: 0,
    });
    await expect(mock.profileModel('folo-n', {})).rejects.toMatchObject({ status: 409, code: 'run_active' });
    await mock.stopRun(run.id);
    await expect(mock.profileModel('folo-n', { override_preset: 'accurate' })).resolves.toMatchObject({ selected: 'accurate', overridden: true });
  });

  it('disables Auto-profile and clears reports while live video/webcam capture is streaming', async () => {
    const streaming = signal(false);
    const profiler = mountController(() => useProfiler(new BrowserEngine(), { streaming: () => streaming.get() }));
    expect(profiler.availability.get().profile).toBe(true);
    streaming.set(true); flush();
    expect([profiler.availability.get().profile, profiler.availability.get().profileNote, await profiler.run()])
      .toEqual([false, expect.stringContaining('Pause live capture'), null]);
    streaming.set(false); flush();
    expect([profiler.availability.get().profile, profiler.availability.get().profileNote]).toEqual([true, null]);
  });

  it('displays effective preset/override IoU, calibrated/per-class conf, and omits o2o IoU in compact .vfoot', async () => {
    const fi = (root: HTMLElement, re: RegExp) => [...q(root, '.vfoot').querySelectorAll<HTMLElement>('.fi')].find((el) => re.test(el.textContent ?? ''));
    setViewportWidth(820);
    const { target, view } = await openPlaygroundSample(pg, { path: '#/playground?model=folo-n&conf=0.453' });
    const iouBadge = () => fi(target, /^IoU /), confBadge = () => fi(target, /conf|per-class/i);

    await until(() => iouBadge()?.textContent === 'IoU 0.78', 'effective Balanced IoU in .vfoot');
    expect([iouBadge()?.classList.contains('wide'), confBadge()?.textContent, confBadge()?.classList.contains('wide')]).toEqual([false, 'conf ≥ 0.453', true]);

    const quickIou = q<HTMLInputElement>(target, '#pg-iou-quick');
    setInput(quickIou, '0.7');
    await until(() => iouBadge()?.textContent === 'IoU 0.70' && !iouBadge()?.classList.contains('wide'), 'explicit 0.70 override in .vfoot');

    click(btn(target, 'More settings', '.more-btn button'));
    const pop = await until(() => target.querySelector<HTMLElement>('#pg-more'), 'tablet popover');
    click(btn(pop, /^Accurate$/));
    await until(() => iouBadge()?.textContent === 'IoU 0.78', 'Accurate IoU in .vfoot');
    expect(iouBadge()?.classList.contains('wide')).toBe(false);

    click(btn(pop, /^Fast$/));
    await until(() => iouBadge()?.textContent === 'IoU 0.70' && iouBadge()?.classList.contains('wide'), 'Fast default IoU in .vfoot');
    setInput(quickIou, '0.45');
    expect([iouBadge()?.textContent, iouBadge()?.classList.contains('wide')]).toEqual(['IoU 0.45', false]);

    click(q<HTMLButtonElement>(pop, 'button.pc-toggle'));
    setInput(q<HTMLInputElement>(pop, '[data-class-threshold-row="0"] input[type="range"]'), '0.6');
    expect([confBadge()?.textContent, confBadge()?.classList.contains('wide')]).toEqual(['per-class conf', false]);
    view.unmount(); cleanupPlayground();

    setViewportWidth(390);
    const { target: o2oTarget, view: o2oView } = await openPlaygroundSample(pg, { path: '#/playground?model=m_shapes_s' });
    expect(q(o2oTarget, '.vfoot').textContent).not.toContain('IoU');
    o2oView.unmount(); cleanupPlayground();

    const bal = balancedPrediction();
    const o2oPred = () => makePred([], { effective: { ...bal.effective!, head: 'o2o' as const, checkpoint_profile: 'o2o' as const, iou: 0.7 } });
    const cmp = () => ({ countA: 2, countB: 3, deltaText: '+1', side: 'A', selected: undefined });
    const checkPanel = (over: { pred: ReturnType<typeof makePred> | null; iou?: number; conf?: number; hasPerClassConf?: boolean; compareFacts?: ReturnType<typeof cmp> | null }, check: (c: HTMLElement) => void) => {
      const v = mountView(() => (
        <ImagePanel {...makeImagePanelProps()} pred={over.pred} sheetShown={false} tablet={true} conf={over.conf ?? 0.25} hasPerClassConf={over.hasPerClassConf}
          iou={over.iou ?? 0.7} result={{ boxes: [], ms: 0.1 }} maxDet={300} closeSheet={() => {}} sheetTitle="More settings"
          resetButton={() => <span />} moreBody={() => <span />} compareFacts={over.compareFacts} />
      ));
      try { check(v.container); } finally { v.unmount(); }
    };

    checkPanel({ pred: o2oPred() }, (c) => expect([q(c, '.vfoot').textContent?.includes('IoU'), q(c, '.qconf').classList.contains('single'), c.querySelector('.qiou')]).toEqual([false, true, null]));
    checkPanel({ pred: o2oPred(), compareFacts: cmp() }, (c) => expect([q(c, '.qconf').classList.contains('single'), Boolean(c.querySelector('.qiou'))]).toEqual([false, true]));
    checkPanel({ pred: makePred([]), iou: 0.65 }, (c) => { const b = fi(c, /^IoU /); expect([b?.textContent, b?.classList.contains('wide')]).toEqual(['IoU 0.65', false]); });
    checkPanel({ pred: makePred([]), iou: 0.7 }, (c) => { const b = fi(c, /^IoU /); expect([b?.textContent, b?.classList.contains('wide')]).toEqual(['IoU 0.70', true]); });
    checkPanel({ pred: makePred([], { effective: { ...bal.effective!, preset: undefined, iou: 1 } }), iou: 0.65 }, (c) => {
      expect([q(c, '.vfoot').textContent?.includes('IoU 0.65'), q(c, '.vfoot').textContent?.includes('IoU 1.00')]).toEqual([true, false]);
    });
    checkPanel({ pred: bal, conf: 0.005, hasPerClassConf: false, compareFacts: cmp() }, (c) => expect(q(c, '.vfoot').textContent).toContain('conf ≥ 0.005'));
    checkPanel({ pred: bal, conf: 0.005, hasPerClassConf: true, compareFacts: cmp() }, (c) => {
      const b = fi(c, /^per-class conf$/); expect([Boolean(b), b?.classList.contains('wide')]).toEqual([true, false]);
    });
  });

  it('clears stale IoU overrides when switching from o2m to o2o, deep-linking to o2o, or running Fast on o2o', async () => {
    const eff = (r: HTMLElement) => q(r, '[data-effective-inference]').textContent ?? '';
    const api = new MockApi('normal', 0), seen = recordPredictions(api);
    const { target } = await openPlaygroundSample(pg, { api, path: '#/playground?model=m_fast_n', syncHistory: true });
    const controls = () => q(target, '[data-preset-controls]');
    const resetBtn = () => btn(q(target, 'section[aria-labelledby="pg-thresholds"]'), /^Reset$/);

    setInput(q<HTMLInputElement>(target, '#pg-iou'), '0.5');
    await until(() => seen.at(-1)?.model_id === 'm_fast_n' && seen.at(-1)?.iou === 0.5, 'm_fast_n iou=0.5');
    await waitUrlSettled();
    expect([location.hash.includes('iou=0.5'), eff(target).includes('iou'), Boolean(findBtn(controls(), /Reset to preset/)), resetBtn().disabled]).toEqual([true, true, true, false]);

    const modelSelect = q<HTMLSelectElement>(target, 'aside.rail select[aria-label="Model"]');
    setInput(modelSelect, 'm_shapes_s', 'change');
    expect(location.hash).not.toContain('iou=');
    await until(() => seen.at(-1)?.model_id === 'm_shapes_s' && target.querySelector('[data-effective-inference]')?.textContent?.includes('End-to-end o2o'), 'o2o effective');
    expect([seen.at(-1)?.iou, target.querySelector('#pg-iou'), target.querySelector('.no-nms')?.textContent?.includes('Not used'), eff(target).includes('iou'),
      findBtn(controls(), /Reset to preset/), resetBtn().disabled, session.get()?.iou, session.get()?.iouOverridden]).toEqual([undefined, null, true, false, undefined, true, 0.7, false]);
    await waitUrlSettled(); expect(location.hash).not.toContain('iou=');

    click(btn(controls(), /^Fast$/));
    await until(() => eff(target).includes('Fast · End-to-end o2o'), 'o2o fast effective');
    expect([seen.at(-1)?.model_id, seen.at(-1)?.preset, seen.at(-1)?.iou, eff(target).includes('iou')]).toEqual(['m_shapes_s', 'fast', undefined, false]);

    click(btn(controls(), /^Balanced$/));
    await until(() => seen.at(-1)?.preset === 'balanced', 'o2o balanced');
    setInput(modelSelect, 'm_fast_n', 'change');
    await until(() => seen.at(-1)?.model_id === 'm_fast_n', 'back to m_fast_n');
    expect([seen.at(-1)?.iou, q<HTMLInputElement>(target, '#pg-iou').value]).toEqual([undefined, '0.7']);
    await expectClearedIou(target); cleanupPlayground();

    const api2 = new MockApi('normal', 0), seen2 = recordPredictions(api2);
    const { target: t2 } = await openPlaygroundSample(pg, { api: api2, path: '#/playground?model=m_shapes_s&iou=0.5', syncHistory: true });
    await until(() => t2.querySelector('[data-effective-inference]')?.textContent?.includes('End-to-end o2o'), 'deep-linked o2o effective');
    expect([seen2.at(-1)?.model_id, seen2.at(-1)?.iou, eff(t2).includes('iou')]).toEqual(['m_shapes_s', undefined, false]);
    await expectClearedIou(t2); cleanupPlayground();

    const api3 = new MockApi('normal', 0), seen3 = recordPredictions(api3);
    const { target: t3 } = await openPlaygroundSample(pg, { api: api3, path: '#/playground?model=m_shapes_s&compare=1&modelB=m_fast_n&iou=0.5', syncHistory: true });
    await until(() => seen3.some((o) => o.model_id === 'm_shapes_s') && seen3.some((o) => o.model_id === 'm_fast_n'), 'deep-linked mixed A/B');
    expect([seen3.find((o) => o.model_id === 'm_shapes_s')?.iou, seen3.find((o) => o.model_id === 'm_fast_n')?.iou,
      q<HTMLInputElement>(t3, '#pg-iou').value, Boolean(findBtn(q(t3, '[data-preset-controls]'), /Reset to preset/))]).toEqual([undefined, 0.5, '0.5', true]);
    await waitUrlSettled(); expect(location.hash).toContain('iou=0.5');
  });

  it('keeps IoU override scoped to o2m sides in Compare A/B, reuses swapped predictions, clears when all sides are o2o, and focuses visible sliders on phone', async () => {
    const api = new MockApi('normal', 0), seen = recordPredictions(api);
    const { target } = await openPlaygroundSample(pg, { api, path: '#/playground?model=m_fast_n&compare=1&modelB=m_shapes_s', syncHistory: true });
    await until(() => seen.some((o) => o.model_id === 'm_fast_n') && seen.some((o) => o.model_id === 'm_shapes_s'), 'initial A/B predictions');
    const controls = () => q(target, '[data-preset-controls]');
    const resetBtn = () => btn(q(target, 'section[aria-labelledby="pg-thresholds"]'), /^Reset$/);
    const eff = () => q(target, '[data-effective-inference]').textContent ?? '';
    const o2oSeen = () => seen.filter((o) => o.model_id === 'm_shapes_s');

    const bCallsBefore = o2oSeen().length;
    setInput(q<HTMLInputElement>(target, '#pg-iou'), '0.5');
    await until(() => seen.some((o) => o.model_id === 'm_fast_n' && o.iou === 0.5), 'Model A iou=0.5');
    expect([o2oSeen().length, o2oSeen().every((o) => o.iou === undefined), Boolean(findBtn(controls(), /Reset to preset/)), resetBtn().disabled]).toEqual([bCallsBefore, true, true, false]);
    await waitUrlSettled(); expect(location.hash).toContain('iou=0.5');

    click(btn(target, 'Model B', '[role="radio"]'));
    await until(() => eff().includes('End-to-end o2o'), 'B o2o summary');
    expect(eff()).not.toContain('iou');

    const callsBeforeSwap = seen.length;
    click(q<HTMLButtonElement>(target, 'button[aria-label="Swap Model A and Model B"]')); flush();
    expect([seen.length, q<HTMLInputElement>(target, '#pg-iou').value, location.hash.includes('iou=0.5'), Boolean(findBtn(controls(), /Reset to preset/)), resetBtn().disabled])
      .toEqual([callsBeforeSwap, '0.5', true, true, false]);

    const aCallsBefore = o2oSeen().length;
    setInput(q<HTMLInputElement>(target, '#pg-iou'), '0.45');
    await until(() => seen.at(-1)?.model_id === 'm_fast_n' && seen.at(-1)?.iou === 0.45, 'Model B iou=0.45');
    expect(o2oSeen()).toHaveLength(aCallsBefore);
    click(btn(target, 'Model A', '[role="radio"]'));
    await until(() => eff().includes('End-to-end o2o'), 'A o2o summary'); expect(eff()).not.toContain('iou');
    click(btn(target, 'Model B', '[role="radio"]'));
    await until(() => eff().includes('IoU 0.45'), 'B o2m summary'); expect(eff()).toContain('iou');

    const resetPreset = btn(controls(), /Reset to preset/);
    resetPreset.focus(); click(resetPreset);
    expect(document.activeElement).toBe(q(target, '#pg-iou'));
    await until(() => seen.at(-1)?.model_id === 'm_fast_n' && seen.at(-1)?.iou === undefined, 'Model B reset');
    expect([o2oSeen().length, findBtn(controls(), /Reset to preset/), resetBtn().disabled]).toEqual([aCallsBefore, undefined, true]);

    setInput(q<HTMLInputElement>(target, '#pg-iou'), '0.55');
    await until(() => seen.at(-1)?.model_id === 'm_fast_n' && seen.at(-1)?.iou === 0.55, 'Model B iou=0.55');
    click(btn(target, 'Compare A/B')); flush();
    expect(target.querySelector('#pg-iou')).toBeNull();
    await expectClearedIou(target);

    click(btn(target, 'Compare A/B'));
    const selectB = () => qa<HTMLSelectElement>(target, 'aside.rail select')[1]!;
    setInput(selectB(), 'm_fast_n', 'change');
    await until(() => target.querySelector('#pg-iou'), 'slider back for o2o + o2m');
    setInput(q<HTMLInputElement>(target, '#pg-iou'), '0.55');
    await until(() => seen.at(-1)?.model_id === 'm_fast_n' && seen.at(-1)?.iou === 0.55, 'Model B iou=0.55 again');
    setInput(selectB(), 'm_shapes_s', 'change');
    await until(() => target.querySelector('#pg-iou') === null, 'slider hidden for o2o + o2o');
    await expectClearedIou(target); cleanupPlayground();

    for (const [width, trigger, panelSel, focusSel, keepOpen] of [
      [390, 'Thresholds', '#pg-more.sheet', '#pg-iou-quick', false],
      [900, 'More settings', '#pg-more.pop', '[aria-label="Inference preset"] button[role="radio"][aria-checked="true"]', true],
    ] as const) {
      setViewportWidth(width);
      const { target: t } = await openPlaygroundSample(pg, { path: '#/playground?model=m_fast_n&iou=0.5', syncHistory: true });
      click(btn(t, trigger, '.more-btn button'));
      const panel = await until(() => t.querySelector<HTMLElement>(panelSel), `${width}px panel`);
      click(btn(panel, /Reset to preset/));
      expect([keepOpen ? t.querySelector(panelSel) === panel : true, document.activeElement === q(panel, focusSel), findBtn(panel, /Reset to preset/), btn(panel, /^Reset$/).disabled])
        .toEqual([true, true, undefined, true]);
      cleanupPlayground();
    }

    const batchApi = new MockApi('normal', 0);
    const batchSeen = recordPredictions(batchApi, async (_input, opts) => makePred([], { model_id: opts.model_id }));
    hub.api = batchApi;
    const batchEngine = new BrowserEngine();
    const batch = mountController(() => useBatchSession(makeBatchSessionInput({
      engine: batchEngine, modelId: () => 'm_shapes_s', o2o: () => true, iouOverride: () => 0.5,
      inference: () => ({ ...DEFAULT_INFERENCE_CONFIG, preset: 'balanced' }),
    })));
    batch.items.set([makeBatchItem({ id: '1' }), makeBatchItem({ id: '2' })]);
    flush(); await batch.runAll(); flush();
    const key = batchPredKey('m_shapes_s', 'server', 'standard', 'auto', 'balanced');
    expect([batchSeen.length, batchSeen.every((o) => o.model_id === 'm_shapes_s' && o.iou === undefined), batch.items.get().map((i) => i.predKey)])
      .toEqual([2, true, [key, key]]);
    await askWithFloors({ engine: batchEngine, model: 'm_shapes_s', source: makeFileSource('legacy.png'), on: 'server', file: null, conf: 0.25, iouOverride: 0.5, o2o: true, serverPresets: false, signal: new AbortController().signal });
    expect([batchSeen.at(-1)?.model_id, batchSeen.at(-1)?.iou, batchSeen.at(-1)?.preset]).toEqual(['m_shapes_s', 1, undefined]);
    batchEngine.dispose();
  });
});
