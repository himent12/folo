// @vitest-environment happy-dom
// Playground inference presets (Fast / Balanced / Accurate), effective settings, legacy server fallback,
// and live latency-budget auto-profiling tests.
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
  makeFileSource, makeLiveApi, makePred, mountController, mountView, openPlaygroundSample, PNG_1X1, q, qa, setInput,
  setViewportWidth, until, waitUrlSettled,
} from './testHelpers';

afterEach(() => { cleanupPlayground(); document.body.innerHTML = ''; });

const pg = () => <Playground />;

async function readPredictionJson(target: HTMLElement, what: string) {
  clickTab(target, 'JSON');
  const pre = await until(() => target.querySelector('#pg-panel pre'), what);
  return JSON.parse(pre.textContent!.replace(/\u00a0/g, ' '));
}

// Snapshot request options at dispatch, even if a later slider edit mutates them.
function recordPredictions(api: MockApi, predict = api.predict.bind(api)) {
  const seen: PredictOptions[] = [];
  api.imageUrl = async () => PNG_1X1;
  api.predict = async (input, options) => {
    seen.push({ ...options });
    return predict(input, options);
  };
  return seen;
}

function useProfiler(engine: BrowserEngine, options: Partial<PresetProfilerInput>) {
  return usePresetProfiler({
    modelId: () => 'folo-n', source: () => null, runOn: () => 'server', localWeights: () => new Map(),
    precision: () => 'auto', setPreset: () => {}, engine, serverPresets: () => true, serverProfile: () => true,
    browserOff: () => null, iouOverride: () => null, sliderIou: () => 0.7, resetIou: () => {}, enhanced: () => false,
    ...options,
  });
}

describe('Playground inference presets & latency-budget profiling', () => {
  it('resolves preset availability, budget validation, cache keys, filter IoU, and URL round-trips', () => {
    expect(parseBudgetMs('')).toEqual({ value: undefined, error: null });
    expect(parseBudgetMs('33.3')).toEqual({ value: 33.3, error: null });
    for (const invalid of ['0', '-5', 'abc']) expect(parseBudgetMs(invalid).error, invalid).toBeTruthy();

    for (const [runOn, wasmProfile] of [['server', true], ['webgpu', false]] as const) {
      const availability = resolvePresetAvailability({ runOn, isMock: false, serverPresets: false, serverProfile: false, browserOff: false, wasmProfile });
      expect(availability, runOn).toMatchObject({ presets: false, profile: false });
    }

    expect([presetCacheKey('fast', 0.5), presetCacheKey('balanced', null), presetCacheKey('accurate', 0.65)])
      .toEqual(['fast', 'balanced', 'accurate:iou=0.65']);

    const balPred = balancedPrediction();
    const fastPred = makePred([], {
      effective: { ...balPred.effective!, preset: 'fast', iou: 1, fusion: 'none', score: 'none' },
    });
    expect([filterIouFor(balPred, 0.7, false), filterIouFor(fastPred, 0.7, false), filterIouFor(fastPred, 0.7, true)])
      .toEqual([1, 0.7, 1]);
    expect(playgroundEffective(balPred, 0.45)).toBe(balPred.effective);
    expect(playgroundEffective(fastPred, 0.45, true)).toBe(fastPred.effective);
    const suppressedFast = { ...fastPred, effective: { ...fastPred.effective!, iou: 0.62 } };
    expect(playgroundEffective(suppressedFast, 0.45)).toBe(suppressedFast.effective);
    expect(playgroundEffective(fastPred, 0.45)?.iou).toBe(0.45);
    expect(fastPred.effective?.iou).toBe(1);
    expect(effectiveSummary(balPred.effective)).toBe('Balanced · COCO o2m · SEBF · dfl-rank · IoU 0.78');

    for (const nms_kind of ['soft_gaussian', 'matrix_gaussian', 'diou']) {
      const gaussian = nms_kind !== 'diou';
      expect(effectiveSummary({ ...balPred.effective!, nms_kind, nms_sigma: gaussian ? 0.5 : null }))
        .toContain(gaussian ? `${nms_kind} σ=0.50` : 'diou · IoU');
    }
    const path = (preset: InferencePreset) => playgroundPath({ model: 'folo-n', source: null, conf: 0.25, iou: 0.7, maxDet: 300, preset });
    const pAcc = path('accurate'), pBal = path('balanced');
    expect([pAcc, pBal, presetFromUrl(new URLSearchParams(pAcc.split('?')[1]))])
      .toEqual(['/playground?model=folo-n&preset=accurate', '/playground?model=folo-n', 'accurate']);
  });

  it('preserves explicit 0.70 from the URL and slider, and resets only IoU', async () => {
    const { target, predictSpy } = await openPlaygroundSample(pg, { path: '#/playground?model=folo-n&iou=0.7&conf=0.2&max=24&pcc=0:0.1', syncHistory: true });
    const controls = q(target, '[data-preset-controls]');
    const last = () => predictSpy.mock.calls.at(-1)?.[1];
    expect(last()?.iou).toBe(0.7);
    const reset = btn(controls, /Reset to preset/);
    reset.focus();
    click(reset);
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
    expect(last()?.iou).toBeUndefined();
    expect(session.get()?.iouOverridden).toBe(false);
  });

  it('uses the live Fast client IoU in settings, timing, and JSON without refetching', async () => {
    const { target, predictSpy } = await openPlaygroundSample(pg, { path: '#/playground?model=folo-n&preset=fast' });
    expect(predictSpy.mock.calls.at(-1)?.[1]).toMatchObject({ preset: 'fast', iou: 1 });
    const requests = predictSpy.mock.calls.length;
    expect(q(target, '[data-effective-inference]').textContent).toContain('IoU 0.70');
    setInput(q<HTMLInputElement>(target, '#pg-iou'), '0.45');
    for (const sel of ['[data-effective-inference]', '[data-timing-effective]']) {
      expect(q(target, sel).textContent).toContain('Fast · COCO o2m · IoU 0.45');
    }
    expect(await readPredictionJson(target, 'Fast JSON')).toMatchObject({ effective: { iou: 0.45 }, filter: { iou: 0.45 } });
    expect(predictSpy.mock.calls).toHaveLength(requests);
  });

  it('discards old recommendations on edits, invalid budgets and cancelled re-profiles', async () => {
    const { api, target } = await openPlaygroundSample(pg, { path: '#/playground?model=folo-n' });
    const controls = q(target, '[data-preset-profiler]');
    click(btn(controls, /Auto-profile/));
    const budget = q<HTMLInputElement>(controls, 'input[aria-label="Latency budget (ms)"]');
    const run = () => click(btn(controls, /Profile device/));
    const report = () => controls.querySelector('[data-profile-report]');
    setInput(budget, '100');
    run();
    await until(report, 'first report');
    setInput(budget, '0.01');
    expect(report()).toBeNull();
    expect(controls.querySelector('.prof-pill')).toBeNull();
    run();
    await until(() => controls.querySelector('.prof-tag.warn'), 'over budget');
    setInput(budget, '0');
    run();
    expect(controls.querySelector('[role="alert"]')?.textContent).toContain('positive');
    expect(report()).toBeNull();
    setInput(budget, '100');
    expect(controls.querySelector('[role="alert"]')).toBeNull();
    run();
    await until(report, 'new report');
    const gate = makeDeferred<Awaited<ReturnType<typeof api.profileModel>>>();
    const late = await api.profileModel('folo-n', { budget_ms: 100 });
    vi.spyOn(api, 'profileModel').mockImplementationOnce(() => gate.promise);
    run();
    expect(report()).toBeNull();
    click(btn(controls, /^Cancel$/));
    gate.resolve(late);
    await gate.promise;
    flush();
    expect(report()).toBeNull();
    expect(controls.querySelector('.prof-pill')).toBeNull();
  });

  it('uses legacy capabilities in the no-throughput mock', async () => {
    const { target, predictSpy } = await openPlaygroundSample(pg, { scenario: 'no-throughput', features: null });
    const controls = q(target, '[data-preset-controls]');
    expect(btn(controls, /^Balanced$/).disabled).toBe(true);
    click(btn(controls, /Auto-profile/));
    expect(btn(controls, /Profile device/).disabled).toBe(true);
    expect(predictSpy.mock.calls.at(-1)?.[1].preset).toBeUndefined();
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
    const features = ['predict_options', 'inference_presets', 'inference_profile'];
    const api = makeLiveApi(features);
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
      expect(btn(controls, /Profile device/).disabled).toBe(true);
      expect(controls.textContent).toContain('Switch Inference to Standard');
      expect(controls.querySelector('[data-profile-report]')).toBeNull();
      expect(controls.querySelector('.prof-pill')).toBeNull();
      await until(() => controls.textContent?.includes('Preset uses IoU 0.78'), 'enhanced IoU hint');
      expect(controls.textContent).not.toContain('Preset uses IoU 1.00');
      click(btn(modes, 'Standard'));
      expect(controls.querySelector('[data-profile-report]')).toBeNull();
      expect(btn(controls, /Profile device/).disabled).toBe(false);
    }
    expect(spy).toHaveBeenCalledTimes(2);
  });

  it('allows mixed-target presets on the capable side and keeps profiling on Model A', async () => {
    hub.api = makeLiveApi([]);
    const engine = makeFakeWasm().makeEngine();
    const a = signal<RunOn>('server'), b = signal<RunOn>('cpu');
    const { container } = mountView(() => {
      const inf = useInferenceOptions({ runOn: a, compareRunOn: () => b.get(), engine,
        browserOff: () => null, serverPredictOptions: () => false, serverPresets: () => false });
      inf.setPreset('fast');
      const profiler = useProfiler(engine, {
        modelId: () => 'm1', runOn: () => a.get(), compareRunOn: () => b.get(), setPreset: inf.setPreset,
        serverPresets: () => false, serverProfile: () => false,
      });
      return <InferenceOptions ctrl={inf} profiler={profiler} />;
    });
    click(btn(container, /Auto-profile Model A/));
    expect(btn(container, /Profile device/).disabled).toBe(true);
    expect(container.textContent).toContain('Model A uses legacy plain NMS');
    click(btn(container, /^Accurate$/));
    expect(q(container, '.inf-badge').textContent).toBe('Accurate (A: Fast)');
    a.set('cpu'); b.set('server'); flush();
    expect(btn(container, /Profile device/).disabled).toBe(false);
    expect(container.textContent).toContain('Model B uses legacy plain NMS');
    click(btn(container, /^Balanced$/));
    expect(q(container, '.inf-badge').textContent).toBe('Balanced (B: Fast)');
    a.set('server'); flush();
    expect(q(container, '.inf-badge').textContent).toBe('Fast');
    expect(btn(container, /^Accurate$/).disabled).toBe(true);
  });

  it('prevents overlapping WebGPU profile calls until cancelled measurements settle', async () => {
    const api = makeLiveApi([]);
    hub.api = api;
    const result = await api.profileModel('folo-n');
    const gate = makeDeferred<typeof result>();
    const profile = vi.fn(() => gate.promise);
    const wasm = makeFakeWasm();
    const load = wasm.mod.FoloDetector.load;
    wasm.mod.FoloDetector.load = async (...args) => ({ ...await load(...args), profile });
    const engine = wasm.makeEngine(), preset = signal<InferencePreset>('balanced');
    const localWeights = new Map([['folo-n', new File(['model'], 'weights.folo')]]);
    let ctrl!: ReturnType<typeof usePresetProfiler>;
    const { container } = mountView(() => {
      ctrl = useProfiler(engine, { runOn: () => 'webgpu', localWeights: () => localWeights, setPreset: (p) => preset.set(p) });
      return <PresetProfile preset={preset} setPreset={ctrl.selectPreset} profiler={ctrl} effective={null} />;
    });
    click(btn(container, /Auto-profile/));
    const first = ctrl.run();
    await until(() => profile.mock.calls.length === 1, 'WebGPU profile');
    click(btn(container, /^Cancel$/));
    expect(btn(container, /Cancelling/).disabled).toBe(true);
    expect(await ctrl.run()).toBeNull();
    expect(profile).toHaveBeenCalledTimes(1);
    gate.resolve(result);
    expect(await first).toBeNull();
    flush();
    expect(ctrl.report.get()).toBeNull();
    expect(btn(container, /Profile device/).disabled).toBe(false);
    expect(await ctrl.run()).toMatchObject({ backend: 'webgpu' });
    expect(profile).toHaveBeenCalledTimes(2);
  });

  it('caches Run all results with Fast when the first load discovers a legacy WASM bundle', async () => {
    hub.api = makeLiveApi([]);
    const wasm = makeFakeWasm(), engine = wasm.makeEngine();
    const params = makeBatchSessionInput({ engine, runOn: signal<RunOn>('cpu'),
      localWeights: signal(new Map([['m1', new File(['model'], 'weights.folo')]])),
      inference: () => ({ ...DEFAULT_INFERENCE_CONFIG, preset: 'accurate' }) });
    const batch = mountController(() => useBatchSession(params));
    batch.items.set([makeBatchItem({ id: '1' }), makeBatchItem({ id: '2' })]);
    flush();
    expect(engine.capabilities.profile).toBeNull();
    await batch.runAll();
    flush();
    expect(engine.capabilities.profile).toBe(false);
    const key = batchPredKey('m1', 'cpu', 'standard', 'auto', 'fast');
    expect(batch.items.get().map((i) => i.predKey)).toEqual([key, key]);
    expect(batch.canRunAll.get()).toBe(false);
    await batch.runAll();
    expect(wasm.detectOpts).toHaveLength(2);
  });

  it('invalidates reports and pending browser profiles when weights, probe, or connection change', async () => {
    hub.api = new MockApi('normal', 0);
    const src = signal<Source | null>(makeFileSource('test.png'));
    const weights = () => new Map([['folo-n', new File(['a'], 'local.folo', { lastModified: 1 })]]);
    const files = signal(weights()), engine = new BrowserEngine();
    const ctrl = mountController(() => {
      onCleanup(() => engine.dispose());
      return useProfiler(engine, { source: () => src.get(), runOn: () => 'cpu', localWeights: () => files.get() });
    });
    flush();
    ctrl.budgetText.set('');
    for (const change of [() => files.set(weights()), () => src.set(makeFileSource('test.png')), () => hub.epoch++]) {
      const report = await ctrl.run();
      expect(report!.reason).toContain(`fast ${report!.presets[0]!.median_ms.toFixed(2)} ms`);
      const pending = ctrl.run();
      change(); flush();
      expect(ctrl.report.get()).toBeNull();
      expect(await pending).toBeNull();
    }
  });

  it('defaults to Balanced without iou=1, switches Fast/Balanced/Accurate, renders effective settings, and profiles with budget apply & override', async () => {
    const api = new MockApi('normal', 0), seen = recordPredictions(api);
    const { target } = await openPlaygroundSample(pg, { api, path: '#/playground?model=folo-n' });
    const waitEffective = (value: string, what: string) =>
      until(() => target.querySelector('[data-effective-inference]')?.textContent?.includes(value), what);
    // Default Balanced request omits iou so COCO o2m resolves to IoU 0.78 + SEBF + DFL-Rank.
    expect(seen.at(-1)).toMatchObject({ model_id: 'folo-n', preset: 'balanced' });
    expect(seen.at(-1)?.iou).toBeUndefined();
    expect(q(target, '[data-effective-inference]').textContent).toContain('Balanced · COCO o2m · SEBF · dfl-rank · IoU 0.78');
    expect(q(target, '[data-timing-effective]').textContent).toContain('Balanced · COCO o2m');

    // Switching to Accurate triggers a fresh request with preset='accurate' and RGB edge refinement.
    click(btn(q(target, '[data-preset-controls]'), /^Accurate$/));
    await waitEffective('edge refine', 'accurate effective');
    expect(seen.some((opts) => opts.preset === 'accurate')).toBe(true);
    await waitUrlSettled();
    expect(location.hash).toContain('preset=accurate');

    // Switching to Fast passes preset='fast' + iou=1 so client-side NMS keeps instant IoU re-filtering.
    click(btn(q(target, '[data-preset-controls]'), /^Fast$/));
    await waitEffective('Fast · COCO o2m', 'fast effective');
    expect(seen.at(-1)).toMatchObject({ preset: 'fast', iou: 1 });

    // Open Auto-profile latency budget and profile the active model against a tight budget.
    const profToggle = q<HTMLButtonElement>(target, '[data-preset-profiler] .prof-toggle');
    click(profToggle);
    const budgetInput = q<HTMLInputElement>(target, 'input[aria-label="Latency budget (ms)"]');
    setInput(budgetInput, '50');
    click(btn(q(target, '[data-preset-profiler]'), /Profile device/));
    const reportEl = await until(() => target.querySelector<HTMLElement>('[data-profile-report]'), 'profile report');
    expect(reportEl.querySelectorAll('[data-profile-preset]').length).toBe(3);
    expect(reportEl.textContent).toContain('accurate meets the 50.0 ms budget');

    // Apply recommended preset switches from Fast -> Accurate.
    click(btn(reportEl, /Apply Accurate/));
    await waitEffective('Accurate · COCO o2m', 'applied accurate');
    expect(seen.at(-1)?.preset).toBe('accurate');

    // Clicking a non-recommended row explicitly overrides the preset and shows the Override tag.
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
    const seen = recordPredictions(api, async (_input, opts) =>
      makePred([makeBox(0, 'circle', 0.9, 10, 10, 60, 60)], { model_id: opts.model_id }));
    const { target } = await openPlaygroundSample(pg, {
      api, mode: 'live', features, path: '#/playground?model=m_shapes_n&preset=accurate',
    });
    flush();
    expect(seen.at(-1)?.preset).toBeUndefined();
    expect(seen.at(-1)?.iou).toBe(1);
    const controls = q(target, '[data-preset-controls]');
    for (const label of [/^Balanced$/, /^Accurate$/]) expect(btn(controls, label).disabled, String(label)).toBe(true);
    expect(btn(controls, /^Fast$/).disabled).toBe(false);
    expect(controls.textContent).toContain('does not advertise inference presets');
    expect(q(target, '.inf-badge').textContent).toBe('Fast');
  });

  it('sends preset without iou by default, forwards override_preset in profileModel, and enforces PR 3 mock bounds & 409 run_active', async () => {
    const sent = stubFetchCalls((url) => url.endsWith('/profile')
      ? jsonRes({
          model_id: 'folo-n', arch: 'folo-n', device: 'gpu:0', precision: 'f32', task: 'predict',
          probe_size: { width: 640, height: 480 }, probe_source: 'synthetic', warmup: 5, repeats: 20,
          budget_ms: 25, presets: [], recommended: 'balanced', selected: 'fast', overridden: true,
          meets_budget: true, reason: 'ok',
        })
      : jsonRes(makePred([], { model_id: 'folo-n' })));
    const http = new HttpApi('http://127.0.0.1:7878');
    const input = { kind: 'dataset', dataset_id: 'ds_1', image_id: 'img_1' } as const;
    const opts = { model_id: 'folo-n', preset: 'balanced', conf: 0.01, max_det: 1000 } as const;
    await http.predict(input, opts);
    await http.predict(input, { ...opts, iou: 0.62 });
    const prof = await http.profileModel('folo-n', { budget_ms: 25, override_preset: 'fast' });

    const bodies = sent.map(({ init }) => typeof init.body === 'string' ? JSON.parse(init.body) as Record<string, unknown> : {});
    expect(bodies[0]?.preset).toBe('balanced');
    expect('iou' in (bodies[0] ?? {})).toBe(false);
    expect(bodies[1]?.iou).toBe(0.62);
    expect(sent[2]?.url).toContain('/api/models/folo-n/profile');
    expect(bodies[2]).toEqual({ budget_ms: 25, override_preset: 'fast' });
    expect([prof.selected, prof.overridden]).toEqual(['fast', true]);

    const mock = new MockApi('normal', 0);
    for (const bad of [
      { warmup: 21 }, { repeats: 101 }, { repeats: 0 }, { imgsz: 2080 }, { max_det: 3001 },
      { imgsz: 2048, warmup: 10, repeats: 20 }, { dataset_id: 'ds_fasteners' },
    ]) {
      await expect(mock.profileModel('folo-n', bad)).rejects.toMatchObject({ status: 400, code: 'invalid_body' });
    }
    await expect(mock.profileModel('missing', { imgsz: 2048, repeats: 100 })).rejects.toMatchObject({ status: 400 });
    const run = await mock.createRun({
      name: 'active-local', dataset_id: 'ds_fasteners', arch: 'folo-n', epochs: 5, batch: 8, imgsz: 640,
      device: 'gpu:0', optimizer: 'auto', lr0: 0.01, weights: null, augment: { mosaic: 1, close_mosaic: 1, mixup: 0, hsv: [0.015, 0.7, 0.4], fliplr: 0.5, scale: 0.5, translate: 0.1 }, seed: 0,
    });
    await expect(mock.profileModel('folo-n', {})).rejects.toMatchObject({ status: 409, code: 'run_active' });
    await mock.stopRun(run.id);
    await expect(mock.profileModel('folo-n', { override_preset: 'accurate' })).resolves.toMatchObject({ selected: 'accurate', overridden: true });
  });

  it('disables Auto-profile and clears reports while live video/webcam capture is streaming', async () => {
    const streaming = signal(false);
    const profiler = mountController(() => useProfiler(new BrowserEngine(), { streaming: () => streaming.get() }));
    expect(profiler.availability.get().profile).toBe(true);
    streaming.set(true);
    flush();
    expect(profiler.availability.get().profile).toBe(false);
    expect(profiler.availability.get().profileNote).toContain('Pause live capture');
    await expect(profiler.run()).resolves.toBeNull();
    streaming.set(false);
    flush();
    expect(profiler.availability.get().profile).toBe(true);
    expect(profiler.availability.get().profileNote).toBeNull();
  });

  it('displays effective preset/override IoU, calibrated/per-class conf, and omits o2o IoU in compact .vfoot', async () => {
    setViewportWidth(820);
    const { target, view } = await openPlaygroundSample(pg, { path: '#/playground?model=folo-n&conf=0.453' });
    const vfoot = () => q(target, '.vfoot');
    const iouBadge = () => [...vfoot().querySelectorAll<HTMLElement>('.fi')].find((el) => el.textContent?.startsWith('IoU '));
    const confBadge = () => [...vfoot().querySelectorAll<HTMLElement>('.fi')].find((el) => /conf|per-class/i.test(el.textContent ?? ''));

    // Balanced preset on COCO o2m resolves to IoU 0.78 even though the slider defaults to 0.70.
    await until(() => iouBadge()?.textContent === 'IoU 0.78', 'effective Balanced IoU in .vfoot');
    expect(iouBadge()?.classList.contains('wide')).toBe(false);
    expect(confBadge()?.textContent).toBe('conf ≥ 0.453');
    expect(confBadge()?.classList.contains('wide')).toBe(true);

    // Explicit slider override to 0.70 overrides the 0.78 preset and stays visible in .vfoot.
    const quickIou = q<HTMLInputElement>(target, '#pg-iou-quick');
    setInput(quickIou, '0.7');
    await until(() => iouBadge()?.textContent === 'IoU 0.70' && !iouBadge()?.classList.contains('wide'), 'explicit 0.70 override in .vfoot');

    // Accurate preset resets IoU override back to effective 0.78.
    click(btn(target, 'More settings', '.more-btn button'));
    const pop = await until(() => target.querySelector<HTMLElement>('#pg-more'), 'tablet popover');
    click(btn(pop, /^Accurate$/));
    await until(() => iouBadge()?.textContent === 'IoU 0.78', 'Accurate IoU in .vfoot');
    expect(iouBadge()?.classList.contains('wide')).toBe(false);

    // Fast preset uses live client-side slider IoU (hidden via .wide at default 0.70, visible when dragged).
    click(btn(pop, /^Fast$/));
    await until(() => iouBadge()?.textContent === 'IoU 0.70' && iouBadge()?.classList.contains('wide'), 'Fast default IoU in .vfoot');
    setInput(quickIou, '0.45');
    expect(iouBadge()?.textContent).toBe('IoU 0.45');
    expect(iouBadge()?.classList.contains('wide')).toBe(false);

    // Per-class confidence override surfaces in .vfoot instead of a misleading single global conf.
    click(q<HTMLButtonElement>(pop, 'button.pc-toggle'));
    setInput(q<HTMLInputElement>(pop, '[data-class-threshold-row="0"] input[type="range"]'), '0.6');
    expect(confBadge()?.textContent).toBe('per-class conf');
    expect(confBadge()?.classList.contains('wide')).toBe(false);
    view.unmount();
    cleanupPlayground();

    // End-to-end o2o models never show IoU in .vfoot, even when detected via effective.head.
    setViewportWidth(390);
    const { target: o2oTarget, view: o2oView } = await openPlaygroundSample(pg, { path: '#/playground?model=m_shapes_s' });
    expect(q(o2oTarget, '.vfoot').textContent).not.toContain('IoU');
    o2oView.unmount();
    cleanupPlayground();

    // Standalone ImagePanel guards: effective.head === 'o2o' without o2o prop, loose iou=1 fallback, and Compare conf formatting.
    const bal = balancedPrediction();
    const mountPanel = (over: {
      pred: ReturnType<typeof makePred> | null; iou?: number; conf?: number; hasPerClassConf?: boolean;
      compareFacts?: { countA: number | null; countB: number | null; deltaText: string | null; side: string; selected: undefined } | null;
    }) => mountView(() => (
      <ImagePanel
        notice={null} badFile={null} model={null} chooseWeights={() => {}} browse={() => {}}
        error={null} oom={false} browserOff={null} smaller={null} localBackend="cpu" chooseModel={() => {}}
        ondragover={() => {}} ondragleave={() => {}} ondrop={() => {}}
        source={{ kind: 'file', file: new File([], 'a.jpg'), name: 'a.jpg', url: 'blob:a', width: 100, height: 100 }}
        onSeg={() => {}} runOnNote={null} sourceName="a.jpg" shortName="a.jpg" dims={{ width: 100, height: 100 }}
        clear={() => {}} dragging={false} samples={undefined} setSource={() => {}} src="blob:a"
        pred={over.pred} kept={[]} truthBoxes={[]} classes={[]} labels={true} scores={true}
        only={null} activeIdx={null} selectedIdx={null} pickFromImage={() => {}} predicting={false}
        engine={{ phase: 'idle' } as unknown as BrowserEngine} sheetShown={false} tablet={true} rail={false}
        conf={over.conf ?? 0.25} hasPerClassConf={over.hasPerClassConf} iou={over.iou ?? 0.7}
        result={{ boxes: [], ms: 0.1 }} rows={[]} hidden={new Set()} maxDet={300} weightsMissing={false}
        closeSheet={() => {}} sheetTitle="More settings" resetButton={() => <span />} moreBody={() => <span />}
        compareFacts={over.compareFacts}
      />
    ));

    const vO2o = mountPanel({ pred: makePred([], { effective: { ...bal.effective!, head: 'o2o', checkpoint_profile: 'o2o', iou: 0.7 } }) });
    expect([q(vO2o.container, '.vfoot').textContent?.includes('IoU'), q(vO2o.container, '.qconf').classList.contains('single'), vO2o.container.querySelector('.qiou')]).toEqual([false, true, null]);
    vO2o.unmount();

    const vMixedCmp = mountPanel({
      pred: makePred([], { effective: { ...bal.effective!, head: 'o2o', checkpoint_profile: 'o2o', iou: 0.7 } }),
      compareFacts: { countA: 2, countB: 3, deltaText: '+1', side: 'A', selected: undefined },
    });
    expect([q(vMixedCmp.container, '.qconf').classList.contains('single'), Boolean(vMixedCmp.container.querySelector('.qiou'))]).toEqual([false, true]);
    vMixedCmp.unmount();

    const vLegacy = mountPanel({ pred: makePred([]), iou: 0.65 });
    const legacyIou = [...q(vLegacy.container, '.vfoot').querySelectorAll<HTMLElement>('.fi')].find((el) => el.textContent?.startsWith('IoU '));
    expect([legacyIou?.textContent, legacyIou?.classList.contains('wide')]).toEqual(['IoU 0.65', false]);
    vLegacy.unmount();

    const vLegacyDefault = mountPanel({ pred: makePred([]), iou: 0.7 });
    const legacyDefIou = [...q(vLegacyDefault.container, '.vfoot').querySelectorAll<HTMLElement>('.fi')].find((el) => el.textContent?.startsWith('IoU '));
    expect([legacyDefIou?.textContent, legacyDefIou?.classList.contains('wide')]).toEqual(['IoU 0.70', true]);
    vLegacyDefault.unmount();

    const vLoose = mountPanel({ pred: makePred([], { effective: { ...bal.effective!, preset: undefined, iou: 1 } }), iou: 0.65 });
    expect(q(vLoose.container, '.vfoot').textContent).toContain('IoU 0.65');
    expect(q(vLoose.container, '.vfoot').textContent).not.toContain('IoU 1.00');
    vLoose.unmount();

    const vCmp = mountPanel({ pred: bal, conf: 0.005, hasPerClassConf: false, compareFacts: { countA: 2, countB: 3, deltaText: '+1', side: 'A', selected: undefined } });
    expect(q(vCmp.container, '.vfoot').textContent).toContain('conf ≥ 0.005');
    vCmp.unmount();

    const vCmpPcc = mountPanel({ pred: bal, conf: 0.005, hasPerClassConf: true, compareFacts: { countA: 2, countB: 3, deltaText: '+1', side: 'A', selected: undefined } });
    const cmpConf = [...q(vCmpPcc.container, '.vfoot').querySelectorAll<HTMLElement>('.fi')].find((el) => el.textContent === 'per-class conf');
    expect([Boolean(cmpConf), cmpConf?.classList.contains('wide')]).toEqual([true, false]);
    vCmpPcc.unmount();
  });

  it('clears stale IoU overrides when switching from o2m to o2o, deep-linking to o2o, or running Fast on o2o', async () => {
    const api = new MockApi('normal', 0), seen = recordPredictions(api);
    const { target } = await openPlaygroundSample(pg, { api, path: '#/playground?model=m_fast_n', syncHistory: true });
    const controls = () => q(target, '[data-preset-controls]');
    const resetThresholdsBtn = () => btn(q(target, 'section[aria-labelledby="pg-thresholds"]'), /^Reset$/);

    // Custom IoU override on o2m model (`m_fast_n`)
    setInput(q<HTMLInputElement>(target, '#pg-iou'), '0.5');
    await until(() => seen.at(-1)?.model_id === 'm_fast_n' && seen.at(-1)?.iou === 0.5, 'm_fast_n iou=0.5');
    await waitUrlSettled();
    expect(location.hash).toContain('iou=0.5');
    expect(q(target, '[data-effective-inference]').textContent).toContain('iou');
    expect(findBtn(controls(), /Reset to preset/)).toBeTruthy();
    expect(resetThresholdsBtn().disabled).toBe(false);

    // Switch to o2o model (`m_shapes_s`): stale IoU override must vanish everywhere immediately
    const modelSelect = q<HTMLSelectElement>(target, 'aside.rail select[aria-label="Model"]');
    setInput(modelSelect, 'm_shapes_s', 'change');
    expect(location.hash).not.toContain('iou=');
    await until(() => seen.at(-1)?.model_id === 'm_shapes_s', 'm_shapes_s predict');
    await until(() => target.querySelector('[data-effective-inference]')?.textContent?.includes('End-to-end o2o'), 'o2o effective');
    expect(seen.at(-1)?.iou).toBeUndefined();
    expect(target.querySelector('#pg-iou')).toBeNull();
    expect(target.querySelector('.no-nms')?.textContent).toContain('Not used');
    expect(q(target, '[data-effective-inference]').textContent).not.toContain('iou');
    expect(findBtn(controls(), /Reset to preset/)).toBeUndefined();
    expect(resetThresholdsBtn().disabled).toBe(true);
    expect(session.get()).toMatchObject({ iou: 0.7, iouOverridden: false });
    await waitUrlSettled();
    expect(location.hash).not.toContain('iou=');

    // Fast preset on o2o also omits `iou` so preset overrides do not report `iou`
    click(btn(controls(), /^Fast$/));
    await until(() => target.querySelector('[data-effective-inference]')?.textContent?.includes('Fast · End-to-end o2o'), 'o2o fast effective');
    expect(seen.at(-1)?.model_id).toBe('m_shapes_s');
    expect(seen.at(-1)?.preset).toBe('fast');
    expect(seen.at(-1)?.iou).toBeUndefined();
    expect(q(target, '[data-effective-inference]').textContent).not.toContain('iou');

    // Switching back to o2m must not resurrect the stale 0.50 override
    click(btn(controls(), /^Balanced$/));
    await until(() => seen.at(-1)?.preset === 'balanced', 'o2o balanced');
    setInput(modelSelect, 'm_fast_n', 'change');
    await until(() => seen.at(-1)?.model_id === 'm_fast_n', 'back to m_fast_n');
    expect(seen.at(-1)?.iou).toBeUndefined();
    expect(q<HTMLInputElement>(target, '#pg-iou').value).toBe('0.7');
    expect(findBtn(controls(), /Reset to preset/)).toBeUndefined();
    expect(resetThresholdsBtn().disabled).toBe(true);
    await waitUrlSettled();
    expect(location.hash).not.toContain('iou=');
    cleanupPlayground();

    // Direct deep link to an o2o model with stale `&iou=0.5` strips it cleanly
    const api2 = new MockApi('normal', 0), seen2 = recordPredictions(api2);
    const { target: t2 } = await openPlaygroundSample(pg, { api: api2, path: '#/playground?model=m_shapes_s&iou=0.5', syncHistory: true });
    await until(() => t2.querySelector('[data-effective-inference]')?.textContent?.includes('End-to-end o2o'), 'deep-linked o2o effective');
    expect(seen2.at(-1)?.model_id).toBe('m_shapes_s');
    expect(seen2.at(-1)?.iou).toBeUndefined();
    expect(q(t2, '[data-effective-inference]').textContent).not.toContain('iou');
    expect(findBtn(q(t2, '[data-preset-controls]'), /Reset to preset/)).toBeUndefined();
    expect(btn(q(t2, 'section[aria-labelledby="pg-thresholds"]'), /^Reset$/).disabled).toBe(true);
    await waitUrlSettled();
    expect(location.hash).not.toContain('iou=');
    cleanupPlayground();

    // Deep link to Compare A/B with A=o2o, B=o2m and `&iou=0.5` preserves IoU only for B
    const api3 = new MockApi('normal', 0), seen3 = recordPredictions(api3);
    const { target: t3 } = await openPlaygroundSample(pg, {
      api: api3, path: '#/playground?model=m_shapes_s&compare=1&modelB=m_fast_n&iou=0.5', syncHistory: true,
    });
    await until(() => seen3.some((o) => o.model_id === 'm_shapes_s') && seen3.some((o) => o.model_id === 'm_fast_n'), 'deep-linked mixed A/B');
    expect(seen3.find((o) => o.model_id === 'm_shapes_s')?.iou).toBeUndefined();
    expect(seen3.find((o) => o.model_id === 'm_fast_n')?.iou).toBe(0.5);
    expect(q<HTMLInputElement>(t3, '#pg-iou').value).toBe('0.5');
    expect(findBtn(q(t3, '[data-preset-controls]'), /Reset to preset/)).toBeTruthy();
    await waitUrlSettled();
    expect(location.hash).toContain('iou=0.5');
  });

  it('keeps IoU override scoped to o2m sides in Compare A/B, reuses swapped predictions, clears when all sides are o2o, and focuses visible sliders on phone', async () => {
    const api = new MockApi('normal', 0), seen = recordPredictions(api);
    const { target } = await openPlaygroundSample(pg, {
      api, path: '#/playground?model=m_fast_n&compare=1&modelB=m_shapes_s', syncHistory: true,
    });
    await until(() => seen.some((o) => o.model_id === 'm_fast_n') && seen.some((o) => o.model_id === 'm_shapes_s'), 'initial A/B predictions');
    const controls = () => q(target, '[data-preset-controls]');
    const resetThresholdsBtn = () => btn(q(target, 'section[aria-labelledby="pg-thresholds"]'), /^Reset$/);

    // Set IoU=0.50 with A=o2m (m_fast_n), B=o2o (m_shapes_s): only A receives iou=0.5
    const bCallsBefore = seen.filter((o) => o.model_id === 'm_shapes_s').length;
    setInput(q<HTMLInputElement>(target, '#pg-iou'), '0.5');
    await until(() => seen.some((o) => o.model_id === 'm_fast_n' && o.iou === 0.5), 'Model A iou=0.5');
    expect(seen.filter((o) => o.model_id === 'm_shapes_s')).toHaveLength(bCallsBefore);
    expect(seen.filter((o) => o.model_id === 'm_shapes_s').every((o) => o.iou === undefined)).toBe(true);
    expect(findBtn(controls(), /Reset to preset/)).toBeTruthy();
    expect(resetThresholdsBtn().disabled).toBe(false);
    await waitUrlSettled();
    expect(location.hash).toContain('iou=0.5');

    // Inspect Model B (o2o): overrides do not mention `iou`
    click(btn(target, 'Model B', '[role="radio"]'));
    await until(() => q(target, '[data-effective-inference]').textContent?.includes('End-to-end o2o'), 'B o2o summary');
    expect(q(target, '[data-effective-inference]').textContent).not.toContain('iou');

    // Swap A and B -> A=m_shapes_s (o2o), B=m_fast_n (o2m): reuses both predictions with 0 refetches and keeps IoU=0.5 for B
    const callsBeforeSwap = seen.length;
    click(q<HTMLButtonElement>(target, 'button[aria-label="Swap Model A and Model B"]'));
    flush();
    expect(seen).toHaveLength(callsBeforeSwap);
    expect(q<HTMLInputElement>(target, '#pg-iou').value).toBe('0.5');
    expect(location.hash).toContain('iou=0.5');
    expect(findBtn(controls(), /Reset to preset/)).toBeTruthy();
    expect(resetThresholdsBtn().disabled).toBe(false);

    // Drag IoU to 0.45 while A=o2o, B=o2m: only Model B refetches
    const aCallsBefore = seen.filter((o) => o.model_id === 'm_shapes_s').length;
    setInput(q<HTMLInputElement>(target, '#pg-iou'), '0.45');
    await until(() => seen.at(-1)?.model_id === 'm_fast_n' && seen.at(-1)?.iou === 0.45, 'Model B iou=0.45');
    expect(seen.filter((o) => o.model_id === 'm_shapes_s')).toHaveLength(aCallsBefore);
    click(btn(target, 'Model A', '[role="radio"]'));
    await until(() => q(target, '[data-effective-inference]').textContent?.includes('End-to-end o2o'), 'A o2o summary');
    expect(q(target, '[data-effective-inference]').textContent).not.toContain('iou');
    click(btn(target, 'Model B', '[role="radio"]'));
    await until(() => q(target, '[data-effective-inference]').textContent?.includes('IoU 0.45'), 'B o2m summary');
    expect(q(target, '[data-effective-inference]').textContent).toContain('iou');

    // Reset to preset while A=o2o, B=o2m focuses #pg-iou and refetches only Model B
    const resetPreset = btn(controls(), /Reset to preset/);
    resetPreset.focus();
    click(resetPreset);
    expect(document.activeElement).toBe(q(target, '#pg-iou'));
    await until(() => seen.at(-1)?.model_id === 'm_fast_n' && seen.at(-1)?.iou === undefined, 'Model B reset');
    expect(seen.filter((o) => o.model_id === 'm_shapes_s')).toHaveLength(aCallsBefore);
    expect(findBtn(controls(), /Reset to preset/)).toBeUndefined();
    expect(resetThresholdsBtn().disabled).toBe(true);

    // Set IoU=0.55 again, then turn Compare A/B off (leaving only o2o Model A) -> clears stale IoU
    setInput(q<HTMLInputElement>(target, '#pg-iou'), '0.55');
    await until(() => seen.at(-1)?.model_id === 'm_fast_n' && seen.at(-1)?.iou === 0.55, 'Model B iou=0.55');
    click(btn(target, 'Compare A/B'));
    flush();
    expect(target.querySelector('#pg-iou')).toBeNull();
    expect(findBtn(controls(), /Reset to preset/)).toBeUndefined();
    expect(resetThresholdsBtn().disabled).toBe(true);
    await waitUrlSettled();
    expect(location.hash).not.toContain('iou=');

    // Re-enter Compare with A=m_shapes_s (o2o) and B=m_fast_n (o2m), set IoU=0.55, then switch B to m_shapes_s (o2o+o2o) -> clears stale IoU
    click(btn(target, 'Compare A/B'));
    const selectB = () => qa<HTMLSelectElement>(target, 'aside.rail select')[1]!;
    setInput(selectB(), 'm_fast_n', 'change');
    await until(() => target.querySelector('#pg-iou'), 'slider back for o2o + o2m');
    setInput(q<HTMLInputElement>(target, '#pg-iou'), '0.55');
    await until(() => seen.at(-1)?.model_id === 'm_fast_n' && seen.at(-1)?.iou === 0.55, 'Model B iou=0.55 again');
    setInput(selectB(), 'm_shapes_s', 'change');
    await until(() => target.querySelector('#pg-iou') === null, 'slider hidden for o2o + o2o');
    expect(findBtn(controls(), /Reset to preset/)).toBeUndefined();
    expect(resetThresholdsBtn().disabled).toBe(true);
    await waitUrlSettled();
    expect(location.hash).not.toContain('iou=');
    cleanupPlayground();

    // Phone layout: Reset to preset focuses visible #pg-iou-quick inside sheet, not tucked #pg-iou
    setViewportWidth(390);
    const { target: phoneTarget } = await openPlaygroundSample(pg, { path: '#/playground?model=m_fast_n&iou=0.5', syncHistory: true });
    click(btn(phoneTarget, 'Thresholds', '.more-btn button'));
    const sheet = await until(() => phoneTarget.querySelector<HTMLElement>('#pg-more.sheet'), 'phone sheet');
    click(btn(sheet, /Reset to preset/));
    expect(document.activeElement).toBe(q(sheet, '#pg-iou-quick'));
    expect(findBtn(sheet, /Reset to preset/)).toBeUndefined();
    expect(btn(sheet, /^Reset$/).disabled).toBe(true);
    cleanupPlayground();

    // Tablet layout (900px): Reset to preset inside #pg-more.pop keeps popover open and focuses active preset radio
    setViewportWidth(900);
    const { target: tabletTarget } = await openPlaygroundSample(pg, { path: '#/playground?model=m_fast_n&iou=0.5', syncHistory: true });
    click(btn(tabletTarget, 'More settings', '.more-btn button'));
    const pop = await until(() => tabletTarget.querySelector<HTMLElement>('#pg-more.pop'), 'tablet popover');
    click(btn(pop, /Reset to preset/));
    expect(tabletTarget.querySelector('#pg-more.pop')).toBe(pop);
    expect(document.activeElement).toBe(q(pop, '[aria-label="Inference preset"] button[role="radio"][aria-checked="true"]'));
    expect(findBtn(pop, /Reset to preset/)).toBeUndefined();
    expect(btn(pop, /^Reset$/).disabled).toBe(true);
    cleanupPlayground();

    // Batch o2o gating omits iou override & caches under bare preset key; legacy serverPresets:false keeps iou=1
    const batchApi = new MockApi('normal', 0);
    const batchSeen = recordPredictions(batchApi, async (_input, opts) => makePred([], { model_id: opts.model_id }));
    hub.api = batchApi;
    const batchEngine = new BrowserEngine();
    const batch = mountController(() => useBatchSession(makeBatchSessionInput({
      engine: batchEngine, modelId: () => 'm_shapes_s', o2o: () => true, iouOverride: () => 0.5,
      inference: () => ({ ...DEFAULT_INFERENCE_CONFIG, preset: 'balanced' }),
    })));
    batch.items.set([makeBatchItem({ id: '1' }), makeBatchItem({ id: '2' })]);
    flush();
    await batch.runAll();
    flush();
    expect(batchSeen).toHaveLength(2);
    expect(batchSeen.every((o) => o.model_id === 'm_shapes_s' && o.iou === undefined)).toBe(true);
    expect(batch.items.get().map((i) => i.predKey)).toEqual([
      batchPredKey('m_shapes_s', 'server', 'standard', 'auto', 'balanced'),
      batchPredKey('m_shapes_s', 'server', 'standard', 'auto', 'balanced'),
    ]);
    await askWithFloors({
      engine: batchEngine, model: 'm_shapes_s', source: makeFileSource('legacy.png'), on: 'server', file: null,
      conf: 0.25, iouOverride: 0.5, o2o: true, serverPresets: false, signal: new AbortController().signal,
    });
    expect(batchSeen.at(-1)).toMatchObject({ model_id: 'm_shapes_s', iou: 1 });
    expect(batchSeen.at(-1)?.preset).toBeUndefined();
    batchEngine.dispose();
  });
});
