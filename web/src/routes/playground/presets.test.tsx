// @vitest-environment happy-dom
// Playground inference presets (Fast / Balanced / Accurate), effective settings, legacy server fallback,
// and live latency-budget auto-profiling tests.
import { createRoot, flush, signal } from 'fw';
import { afterEach, describe, expect, it, vi } from 'vitest';
import { HttpApi } from '$lib/api/client';
import { hub } from '$lib/api/index';
import { mockEffectiveInference } from '$lib/api/mock/server';
import { MockApi } from '$lib/api/mock';
import type { InferencePreset, PredictOptions } from '$lib/api/types';
import { BrowserEngine, DEFAULT_INFERENCE_CONFIG, effectiveSummary } from '$lib/inference/browser';
import Playground from '../Playground';
import InferenceOptions, { useInferenceOptions } from './InferenceOptions';
import { askWithFloors, filterIouFor, playgroundEffective, presetCacheKey, type RunOn, type Source } from './predict';
import PresetProfile, { parseBudgetMs, resolvePresetAvailability, usePresetProfiler } from './PresetProfile';
import { batchPredKey, useBatchSession } from './useBatchSession';
import { playgroundPath, presetFromUrl, session } from './session';
import {
  btn, cleanupPlayground, click, clickTab, makeBatchItem, makeBatchSessionInput, makeBox, makeDeferred, makeFakeWasm,
  makeFileSource, makeLiveApi, makePred, mountView, openPlaygroundSample, PNG_1X1, q, setInput,
  until, waitUrlSettled,
} from './testHelpers';

afterEach(() => { cleanupPlayground(); document.body.innerHTML = ''; });

const pg = () => <Playground />;

describe('Playground inference presets & latency-budget profiling', () => {
  it('resolves preset availability, budget validation, cache keys, filter IoU, and URL round-trips', () => {
    expect(parseBudgetMs('')).toEqual({ value: undefined, error: null });
    expect(parseBudgetMs('33.3')).toEqual({ value: 33.3, error: null });
    expect(parseBudgetMs('0').error).toBeTruthy();
    expect(parseBudgetMs('-5').error).toBeTruthy();
    expect(parseBudgetMs('abc').error).toBeTruthy();

    expect(resolvePresetAvailability({
      runOn: 'server', isMock: false, serverPresets: false, serverProfile: false, browserOff: false, wasmProfile: true,
    })).toMatchObject({ presets: false, profile: false });
    expect(resolvePresetAvailability({
      runOn: 'webgpu', isMock: false, serverPresets: false, serverProfile: false, browserOff: false, wasmProfile: false,
    })).toMatchObject({ presets: false, profile: false });

    expect([presetCacheKey('fast', 0.5), presetCacheKey('balanced', null), presetCacheKey('accurate', 0.65)])
      .toEqual(['fast', 'balanced', 'accurate:iou=0.65']);

    const balPred = makePred([], {
      effective: {
        preset: 'balanced', task: 'predict', imgsz: 640, rect: true, conf: 0.01, iou: 0.78, max_det: 1000,
        multi_label: false, head: 'o2m', fusion: 'sebf', fusion_iou: 0.75, score: 'dfl-rank', nms_kind: 'standard',
        iou_alpha: 0.5, refine_edges: false, checkpoint_profile: 'coco_o2m',
      },
    });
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
    const pAcc = playgroundPath({ model: 'folo-n', source: null, conf: 0.25, iou: 0.7, maxDet: 300, preset: 'accurate' });
    const pBal = playgroundPath({ model: 'folo-n', source: null, conf: 0.25, iou: 0.7, maxDet: 300, preset: 'balanced' });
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
    clickTab(target, 'JSON');
    const pre = await until(() => target.querySelector('#pg-panel pre'), 'prediction JSON');
    expect(JSON.parse(pre.textContent!.replace(/\u00a0/g, ' ')).filter.iou).toBe(0.78);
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
    clickTab(target, 'JSON');
    const pre = await until(() => target.querySelector('#pg-panel pre'), 'Fast JSON');
    expect(JSON.parse(pre.textContent!.replace(/\u00a0/g, ' '))).toMatchObject({ effective: { iou: 0.45 }, filter: { iou: 0.45 } });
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
      const profiler = usePresetProfiler({
        modelId: () => 'm1', source: () => null, runOn: () => a.get(), compareRunOn: () => b.get(),
        localWeights: () => new Map(), precision: () => 'auto', setPreset: inf.setPreset, engine,
        serverPresets: () => false, serverProfile: () => false, browserOff: () => null,
        iouOverride: () => null, sliderIou: () => 0.7, resetIou: () => {}, enhanced: () => false,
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
      ctrl = usePresetProfiler({
        modelId: () => 'folo-n', source: () => null, runOn: () => 'webgpu', localWeights: () => localWeights,
        precision: () => 'auto', setPreset: (p) => preset.set(p), engine, serverPresets: () => true, serverProfile: () => true,
        browserOff: () => null, iouOverride: () => null, sliderIou: () => 0.7, resetIou: () => {}, enhanced: () => false,
      });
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
    let batch!: ReturnType<typeof useBatchSession>;
    const dispose = createRoot((d) => { batch = useBatchSession(params); return d; });
    try {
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
    } finally { dispose(); }
  });

  it('invalidates reports and pending browser profiles when weights, probe, or connection change', async () => {
    const api = new MockApi('normal', 0);
    hub.api = api;
    const src = signal<Source | null>(makeFileSource('test.png'));
    const weights = () => new Map([['folo-n', new File(['a'], 'local.folo', { lastModified: 1 })]]);
    const files = signal(weights()), engine = new BrowserEngine();
    let ctrl!: ReturnType<typeof usePresetProfiler>;
    const dispose = createRoot((d) => {
      ctrl = usePresetProfiler({ modelId: () => 'folo-n', source: () => src.get(), runOn: () => 'cpu', localWeights: () => files.get(),
        precision: () => 'auto', setPreset: () => {}, engine, serverPresets: () => true, serverProfile: () => true,
        browserOff: () => null, iouOverride: () => null, sliderIou: () => 0.7, resetIou: () => {}, enhanced: () => false });
      return d;
    });
    try {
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
    } finally { dispose(); engine.dispose(); }
  });

  it('defaults to Balanced without iou=1, switches Fast/Balanced/Accurate, renders effective settings, and profiles with budget apply & override', async () => {
    const api = new MockApi('normal', 0);
    api.imageUrl = async () => PNG_1X1;
    const seen: PredictOptions[] = [];
    const origPredict = api.predict.bind(api);
    api.predict = async (input, opts) => {
      seen.push({ ...opts });
      return origPredict(input, opts);
    };

    const { target } = await openPlaygroundSample(pg, { api, path: '#/playground?model=folo-n' });
    // Default Balanced request omits iou so COCO o2m resolves to IoU 0.78 + SEBF + DFL-Rank.
    expect(seen.at(-1)).toMatchObject({ model_id: 'folo-n', preset: 'balanced' });
    expect(seen.at(-1)?.iou).toBeUndefined();
    expect(q(target, '[data-effective-inference]').textContent).toContain('Balanced · COCO o2m · SEBF · dfl-rank · IoU 0.78');
    expect(q(target, '[data-timing-effective]').textContent).toContain('Balanced · COCO o2m');

    // Switching to Accurate triggers a fresh request with preset='accurate' and RGB edge refinement.
    click(btn(q(target, '[data-preset-controls]'), /^Accurate$/));
    await until(
      () => target.querySelector('[data-effective-inference]')?.textContent?.includes('edge refine'),
      'accurate effective',
    );
    expect(seen.some((s) => s.preset === 'accurate')).toBe(true);
    await waitUrlSettled();
    expect(location.hash).toContain('preset=accurate');

    // Switching to Fast passes preset='fast' + iou=1 so client-side NMS keeps instant IoU re-filtering.
    click(btn(q(target, '[data-preset-controls]'), /^Fast$/));
    await until(
      () => target.querySelector('[data-effective-inference]')?.textContent?.includes('Fast · COCO o2m'),
      'fast effective',
    );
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
    await until(
      () => target.querySelector('[data-effective-inference]')?.textContent?.includes('Accurate · COCO o2m'),
      'applied accurate',
    );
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
    const api = makeLiveApi(['export_onnx_switches']);
    api.imageUrl = async () => PNG_1X1;
    const seen: PredictOptions[] = [];
    api.predict = async (_input, opts) => {
      seen.push({ ...opts });
      return makePred([makeBox(0, 'circle', 0.9, 10, 10, 60, 60)], { model_id: opts.model_id });
    };
    const { target } = await openPlaygroundSample(pg, {
      api, mode: 'live', features: ['export_onnx_switches'], path: '#/playground?model=m_shapes_n&preset=accurate',
    });
    flush();
    expect(seen.at(-1)?.preset).toBeUndefined();
    expect(seen.at(-1)?.iou).toBe(1);
    const controls = q(target, '[data-preset-controls]');
    expect(btn(controls, /^Balanced$/).disabled).toBe(true);
    expect(btn(controls, /^Accurate$/).disabled).toBe(true);
    expect(btn(controls, /^Fast$/).disabled).toBe(false);
    expect(controls.textContent).toContain('does not advertise inference presets');
    expect(q(target, '.inf-badge').textContent).toBe('Fast');
  });

  it('sends preset without iou by default, forwards override_preset in profileModel, and enforces PR 3 mock bounds & 409 run_active', async () => {
    const sent: { url: string; body: Record<string, unknown> }[] = [];
    const origFetch = globalThis.fetch;
    globalThis.fetch = vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
      const url = String(input);
      const body = typeof init?.body === 'string' ? JSON.parse(init.body) as Record<string, unknown> : {};
      sent.push({ url, body });
      if (url.endsWith('/profile')) {
        return new Response(JSON.stringify({
          model_id: 'folo-n', arch: 'folo-n', device: 'gpu:0', precision: 'f32', task: 'predict',
          probe_size: { width: 640, height: 480 }, probe_source: 'synthetic', warmup: 5, repeats: 20,
          budget_ms: 25, presets: [], recommended: 'balanced', selected: 'fast', overridden: true,
          meets_budget: true, reason: 'ok',
        }), { status: 200, headers: { 'content-type': 'application/json' } });
      }
      return new Response(JSON.stringify(makePred([], { model_id: 'folo-n' })), {
        status: 200, headers: { 'content-type': 'application/json' },
      });
    }) as typeof fetch;

    try {
      const http = new HttpApi('http://127.0.0.1:7878');
      await http.predict({ kind: 'dataset', dataset_id: 'ds_1', image_id: 'img_1' }, { model_id: 'folo-n', preset: 'balanced', conf: 0.01, max_det: 1000 });
      await http.predict({ kind: 'dataset', dataset_id: 'ds_1', image_id: 'img_1' }, { model_id: 'folo-n', preset: 'balanced', conf: 0.01, iou: 0.62, max_det: 1000 });
      const prof = await http.profileModel('folo-n', { budget_ms: 25, override_preset: 'fast' });

      expect(sent[0]?.body.preset).toBe('balanced');
      expect('iou' in (sent[0]?.body ?? {})).toBe(false);
      expect(sent[1]?.body.iou).toBe(0.62);
      expect(sent[2]?.url).toContain('/api/models/folo-n/profile');
      expect(sent[2]?.body).toEqual({ budget_ms: 25, override_preset: 'fast' });
      expect([prof.selected, prof.overridden]).toEqual(['fast', true]);
    } finally {
      globalThis.fetch = origFetch;
    }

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
    const engine = new BrowserEngine();
    let profiler!: ReturnType<typeof usePresetProfiler>;
    const dispose = createRoot((d) => {
      profiler = usePresetProfiler({
        modelId: () => 'folo-n', source: () => null, runOn: () => 'server', localWeights: () => new Map(),
        precision: () => 'auto', iouOverride: () => null, sliderIou: () => 0.7, enhanced: () => false,
        streaming: () => streaming.get(), resetIou: () => {}, setPreset: () => {}, engine,
        serverPresets: () => true, serverProfile: () => true, browserOff: () => null,
      });
      return d;
    });
    try {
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
    } finally {
      dispose();
    }
  });
});
