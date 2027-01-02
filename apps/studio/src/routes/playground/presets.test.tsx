// @vitest-environment happy-dom
// Playground inference presets (Fast / Balanced / Accurate), effective settings, legacy server fallback, and live latency-budget auto-profiling tests.
import { flush, onCleanup, signal } from 'fw';
import { afterEach, describe, expect, it, vi } from 'vitest';
import { HttpApi } from '$lib/api/client';
import { hub } from '$lib/api/index';
import { mockEffectiveInference } from '$lib/api/mock/server';
import { MockApi } from '$lib/api/mock';
import { jsonRes, makeConfig, stubFetchCalls } from '$lib/api/testHelpers.testing';
import type { InferencePreset, PredictOptions } from '$lib/api/types';
import { BrowserEngine, DEFAULT_INFERENCE_CONFIG, effectiveSummary } from '$lib/inference/browser';
import ImagePanel from './ImagePanel';
import InferenceOptions, { parseBudgetMs, PresetProfile, resolvePresetAvailability, useInferenceOptions, usePresetProfiler, type PresetProfilerInput } from './InferenceOptions';
import { askWithFloors, filterIouFor, playgroundEffective, presetCacheKey, type RunOn, type Source } from './predict';
import { playgroundPath, presetFromUrl, session } from './session';
import {
  balancedPrediction, btn, cleanupPlayground, click, clickTab, findBtn, makeBatchItem, makeBatchSessionInput, makeBox, makeDeferred, makeFakeWasm,
  makeFileSource, makeImagePanelProps, makeLiveApi, makePred, mountController, mountView, openPlaygroundSample, PNG_1X1, q, qa, setInput,
  setViewportWidth, until, waitUrlSettled,
} from './testHelpers';
import { batchPredKey, useBatchSession } from './useBatchSession';

afterEach(() => { cleanupPlayground(); document.body.innerHTML = ''; });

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
  expect([findBtn(q(target, '[data-preset-controls]'), /Reset to preset/), btn(q(target, 'section[aria-labelledby="pg-thresholds"]'), /^Reset$/).disabled]).toEqual([undefined, true]);
  await waitUrlSettled(); expect(location.hash).not.toContain('iou=');
}

describe('Playground inference presets & latency-budget profiling', () => {
  it('resolves preset availability, budget validation, cache keys, filter IoU, effective summary, and URL round-trips', () => {
    expect([parseBudgetMs(''), parseBudgetMs('33.3')]).toEqual([{ value: undefined, error: null }, { value: 33.3, error: null }]);
    for (const invalid of ['0', '-5', 'abc']) expect(parseBudgetMs(invalid).error, invalid).toBeTruthy();
    for (const [runOn, wasmProfile] of [['server', true], ['webgpu', false]] as const) {
      expect(resolvePresetAvailability({ runOn, isMock: false, serverPresets: false, serverProfile: false, browserOff: false, wasmProfile })).toMatchObject({ presets: false, profile: false });
    }
    expect([presetCacheKey('fast', 0.5), presetCacheKey('balanced', null), presetCacheKey('accurate', 0.65)]).toEqual(['fast', 'balanced', 'accurate:iou=0.65']);
    const balPred = balancedPrediction(), fastPred = makePred([], { effective: { ...balPred.effective!, preset: 'fast', iou: 1, fusion: 'none', score: 'none' } });
    expect([filterIouFor(balPred, 0.7, false), filterIouFor(fastPred, 0.7, false), filterIouFor(fastPred, 0.7, true)]).toEqual([1, 0.7, 1]);
    expect([playgroundEffective(balPred, 0.45), playgroundEffective(fastPred, 0.45, true), playgroundEffective(fastPred, 0.45)?.iou]).toEqual([balPred.effective, fastPred.effective, 0.45]);
    expect(effectiveSummary(balPred.effective)).toBe('Balanced · COCO o2m · SEBF · dfl-rank · IoU 0.78');
    expect(effectiveSummary({ ...balPred.effective!, nms_kind: 'soft_gaussian', nms_sigma: 0.5 })).toContain('soft_gaussian σ=0.50');
    const pAcc = playgroundPath({ model: 'folo-n', source: null, conf: 0.25, iou: 0.7, maxDet: 300, preset: 'accurate' });
    expect([pAcc, presetFromUrl(new URLSearchParams(pAcc.split('?')[1]))]).toEqual(['/playground?model=folo-n&preset=accurate', 'accurate']);
  });

  it('preserves explicit 0.70 from URL/slider, resets only IoU, and uses Fast client IoU without refetching', async () => {
    const { target, predictSpy } = await openPlaygroundSample({ path: '#/playground?model=folo-n&iou=0.7&conf=0.2&max=24&pcc=0:0.1', syncHistory: true });
    const controls = q(target, '[data-preset-controls]'), last = () => predictSpy.mock.calls.at(-1)?.[1];
    expect(last()?.iou).toBe(0.7);
    const reset = btn(controls, /Reset to preset/); reset.focus(); click(reset);
    expect(document.activeElement).toBe(q(target, '#pg-iou'));
    await until(() => controls.textContent?.includes('Preset uses IoU 0.78'), 'preset default');
    expect([last()?.iou, session.get()?.iouOverridden, session.get()?.conf, (await readPredictionJson(target, 'JSON')).filter.iou]).toEqual([undefined, false, 0.2, 0.78]);
    const slider = q<HTMLInputElement>(target, 'input[type="range"][min="0.05"]');
    setInput(slider, '0.55'); await until(() => last()?.iou === 0.55, '0.55');
    setInput(slider, '0.7'); await until(() => last()?.iou === 0.7 && location.hash.includes('iou=0.7'), '0.70');
    click(btn(controls, /^Accurate$/)); await until(() => last()?.preset === 'accurate' && !location.hash.includes('iou='), 'accurate');
    click(btn(controls, /^Fast$/)); await until(() => last()?.preset === 'fast' && last()?.iou === 1 && target.querySelector('[data-effective-inference]')?.textContent?.includes('Fast · COCO o2m'), 'fast');
    const requests = predictSpy.mock.calls.length;
    setInput(q<HTMLInputElement>(target, '#pg-iou'), '0.45');
    for (const sel of ['[data-effective-inference]', '[data-timing-effective]']) expect(q(target, sel).textContent).toContain('Fast · COCO o2m · IoU 0.45');
    expect([await readPredictionJson(target, 'Fast JSON'), predictSpy.mock.calls.length]).toEqual([expect.objectContaining({ effective: expect.objectContaining({ iou: 0.45 }), filter: expect.objectContaining({ iou: 0.45 }) }), requests]);
  });

  it('profiles device with budget apply/override, discards stale/invalid/cancelled reports, and handles legacy/no-throughput servers', async () => {
    const api = new MockApi('normal', 0), seen = recordPredictions(api);
    const { target } = await openPlaygroundSample({ api, path: '#/playground?model=folo-n' });
    const controls = q(target, '[data-preset-profiler]'), run = () => click(btn(controls, /Profile device/)), report = () => controls.querySelector('[data-profile-report]');
    click(btn(controls, /Auto-profile/));
    const budget = q<HTMLInputElement>(controls, 'input[aria-label="Latency budget (ms)"]');
    setInput(budget, '50'); run();
    const reportEl = await until(report, 'report');
    expect([reportEl.querySelectorAll('[data-profile-preset]').length, reportEl.textContent?.includes('accurate meets the 50.0 ms budget')]).toEqual([3, true]);
    click(btn(reportEl, /Apply Accurate/)); await until(() => seen.at(-1)?.preset === 'accurate', 'applied');
    click(q<HTMLButtonElement>(reportEl, '[data-profile-preset="fast"]')); await until(() => reportEl.textContent?.includes('Override'), 'override');
    setInput(budget, '0.01'); expect(report()).toBeNull(); run(); await until(() => controls.querySelector('.prof-tag.warn')?.textContent === 'Fastest (over)', 'over');
    setInput(budget, '0'); run(); expect([controls.querySelector('[role="alert"]')?.textContent, report()]).toEqual([expect.stringContaining('positive'), null]);
    setInput(budget, '100'); run(); await until(report, 're-run');
    const gate = makeDeferred<Awaited<ReturnType<typeof api.profileModel>>>(), late = await api.profileModel('folo-n', { budget_ms: 100 });
    vi.spyOn(api, 'profileModel').mockImplementationOnce(() => gate.promise);
    run(); click(btn(controls, /^Cancel$/)); gate.resolve(late); await gate.promise; flush(); expect(report()).toBeNull();
    cleanupPlayground();

    const sNo = await openPlaygroundSample({ scenario: 'no-throughput', features: null });
    expect([btn(q(sNo.target, '[data-preset-controls]'), /^Balanced$/).disabled, sNo.predictSpy.mock.calls.at(-1)?.[1].preset]).toEqual([true, undefined]);
    cleanupPlayground();

    const features = ['export_onnx_switches'], apiLeg = makeLiveApi(features);
    const seenLeg = recordPredictions(apiLeg, async (_, opts) => makePred([makeBox(0, 'circle', 0.9, 10, 10, 60, 60)], { model_id: opts.model_id }));
    const sLeg = await openPlaygroundSample({ api: apiLeg, mode: 'live', features, path: '#/playground?model=m_shapes_n&preset=accurate' });
    expect([seenLeg.at(-1)?.preset, seenLeg.at(-1)?.iou, btn(q(sLeg.target, '[data-preset-controls]'), /^Balanced$/).disabled, q(sLeg.target, '.inf-badge').textContent]).toEqual([undefined, 1, true, 'Fast']);
  });

  it('sends preset IoU through SAHI/TTA, blocks profiling in SAHI/TTA, and handles mixed-target Compare presets', async () => {
    const features = ['predict_options', 'inference_presets', 'inference_profile'], api = makeLiveApi(features); hub.api = api;
    const model = (await api.models()).find((m) => m.id === 'm_shapes_n')!;
    expect([mockEffectiveInference(model, 'predict', { preset: 'accurate' }).iou, mockEffectiveInference({ ...model, arch: 'folo2-n' }, 'predict', { preset: 'accurate' }).checkpoint_profile]).toEqual([0.78, 'iou_head']);
    const spy = vi.spyOn(api, 'predict').mockImplementation(async (_, opts) => makePred([], { effective: mockEffectiveInference(model, 'predict', opts) })), engine = new BrowserEngine();
    for (const mode of ['sahi', 'tta'] as const) for (const iouOverride of [null, 0.7]) {
      const p = await askWithFloors({ engine, model: model.id, source: makeFileSource('test.png'), on: 'server', file: null, conf: 0.25, iouOverride, inference: { ...DEFAULT_INFERENCE_CONFIG, preset: 'accurate', mode }, signal: new AbortController().signal });
      expect([spy.mock.calls.at(-1)![1].iou, p.effective?.iou, filterIouFor(p, 0.7, false)]).toEqual([iouOverride ?? undefined, iouOverride ?? 0.78, 1]);
    }
    engine.dispose();

    const api2 = makeLiveApi(features); api2.imageUrl = async () => PNG_1X1;
    const profSpy = vi.spyOn(api2, 'profileModel'), { target } = await openPlaygroundSample({ api: api2, mode: 'live', features, path: '#/playground?model=folo-n' });
    const controls = q(target, '[data-preset-controls]'); click(btn(controls, /Auto-profile/)); click(q<HTMLButtonElement>(target, 'button.inf-toggle'));
    const modes = q(target, '[role="radiogroup"][aria-label="Inference mode"]');
    for (const mode of ['SAHI', 'TTA']) {
      click(btn(controls, /Profile device/)); await until(() => controls.querySelector('[data-profile-report]'), 'profile');
      click(btn(modes, mode)); expect([btn(controls, /Profile device/).disabled, controls.querySelector('[data-profile-report]')]).toEqual([true, null]);
      click(btn(modes, 'Standard')); expect(btn(controls, /Profile device/).disabled).toBe(false);
    }
    expect(profSpy).toHaveBeenCalledTimes(2);
    cleanupPlayground();

    hub.api = makeLiveApi([]); const eng = makeFakeWasm().makeEngine(), a = signal<RunOn>('server'), b = signal<RunOn>('cpu');
    const { container } = mountView(() => {
      const inf = useInferenceOptions({ runOn: a, compareRunOn: () => b.get(), engine: eng, browserOff: () => null, serverPredictOptions: () => false, serverPresets: () => false });
      inf.setPreset('fast');
      return <InferenceOptions ctrl={inf} profiler={useProfiler(eng, { modelId: () => 'm1', runOn: () => a.get(), compareRunOn: () => b.get(), setPreset: inf.setPreset, serverPresets: () => false, serverProfile: () => false })} />;
    });
    click(btn(container, /Auto-profile Model A/)); expect(btn(container, /Profile device/).disabled).toBe(true);
    click(btn(container, /^Accurate$/)); expect(q(container, '.inf-badge').textContent).toBe('Accurate (A: Fast)');
    a.set('cpu'); b.set('server'); flush(); click(btn(container, /^Balanced$/)); expect(q(container, '.inf-badge').textContent).toBe('Balanced (B: Fast)');
    a.set('server'); flush(); expect([q(container, '.inf-badge').textContent, btn(container, /^Accurate$/).disabled]).toEqual(['Fast', true]);
  });

  it('locks cancelled WebGPU profiles, caches legacy WASM Run all with Fast, invalidates browser profiles, and checks HttpApi/MockApi/streaming bounds', async () => {
    const api = makeLiveApi([]); hub.api = api;
    const result = await api.profileModel('folo-n'), gate = makeDeferred<typeof result>(), profile = vi.fn(() => gate.promise);
    const wasm = makeFakeWasm(), load = wasm.mod.FoloDetector.load; wasm.mod.FoloDetector.load = async (...args) => ({ ...await load(...args), profile });
    const engine = wasm.makeEngine(), preset = signal<InferencePreset>('balanced'), localWeights = new Map([['folo-n', new File(['m'], 'w.folo')]]);
    let ctrl!: ReturnType<typeof usePresetProfiler>;
    const { container } = mountView(() => { ctrl = useProfiler(engine, { runOn: () => 'webgpu', localWeights: () => localWeights, setPreset: (p) => preset.set(p) }); return <PresetProfile preset={preset} setPreset={ctrl.selectPreset} profiler={ctrl} effective={null} />; });
    click(btn(container, /Auto-profile/)); const first = ctrl.run(); await until(() => profile.mock.calls.length === 1, 'profile');
    click(btn(container, /^Cancel$/)); expect([btn(container, /Cancelling/).disabled, await ctrl.run()]).toEqual([true, null]);
    gate.resolve(result); expect(await first).toBeNull(); flush();
    expect(await ctrl.run()).toMatchObject({ backend: 'webgpu' }); expect(profile).toHaveBeenCalledTimes(2);

    const wasm2 = makeFakeWasm(), eng2 = wasm2.makeEngine();
    const batch = mountController(() => useBatchSession(makeBatchSessionInput({ engine: eng2, runOn: signal<RunOn>('cpu'), localWeights: signal(new Map([['m1', new File(['m'], 'w.folo')]])), inference: () => ({ ...DEFAULT_INFERENCE_CONFIG, preset: 'accurate' }) })));
    batch.items.set([makeBatchItem({ id: '1' }), makeBatchItem({ id: '2' })]); flush(); await batch.runAll(); flush();
    const key = batchPredKey('m1', 'cpu', 'standard', 'auto', 'fast');
    expect([eng2.capabilities.profile, batch.items.get().map((i) => i.predKey), batch.canRunAll.get()]).toEqual([false, [key, key], false]);

    hub.api = new MockApi('normal', 0);
    const src = signal<Source | null>(makeFileSource('test.png')), weights = () => new Map([['folo-n', new File(['a'], 'local.folo', { lastModified: 1 })]]);
    const files = signal(weights()), eng3 = new BrowserEngine(), streaming = signal(false);
    const pCtrl = mountController(() => { onCleanup(() => eng3.dispose()); return useProfiler(eng3, { source: () => src.get(), runOn: () => 'cpu', localWeights: () => files.get(), streaming: () => streaming.get() }); });
    flush(); pCtrl.budgetText.set('');
    for (const change of [() => files.set(weights()), () => src.set(makeFileSource('test.png')), () => hub.epoch++]) {
      const pending = pCtrl.run(); change(); flush(); expect([pCtrl.report.get(), await pending]).toEqual([null, null]);
    }
    streaming.set(true); flush(); expect([pCtrl.availability.get().profile, await pCtrl.run()]).toEqual([false, null]);

    const sent = stubFetchCalls((url) => url.endsWith('/profile')
      ? jsonRes({ model_id: 'folo-n', arch: 'folo-n', device: 'gpu:0', precision: 'f32', task: 'predict', probe_size: { width: 640, height: 480 }, probe_source: 'synthetic', warmup: 5, repeats: 20, budget_ms: 25, presets: [], recommended: 'balanced', selected: 'fast', overridden: true, meets_budget: true, reason: 'ok' })
      : jsonRes(makePred([], { model_id: 'folo-n' })));
    const http = new HttpApi('http://127.0.0.1:7878'), input = { kind: 'dataset', dataset_id: 'ds_1', image_id: 'img_1' } as const;
    await http.predict(input, { model_id: 'folo-n', preset: 'balanced', conf: 0.01, max_det: 1000 });
    await http.predict(input, { model_id: 'folo-n', preset: 'balanced', conf: 0.01, max_det: 1000, iou: 0.62 });
    const prof = await http.profileModel('folo-n', { budget_ms: 25, override_preset: 'fast' });
    const bodies = sent.map(({ init }) => (typeof init.body === 'string' ? JSON.parse(init.body) as Record<string, unknown> : {}));
    expect(['iou' in bodies[0]!, bodies[1]?.iou, bodies[2], prof.overridden]).toEqual([false, 0.62, { budget_ms: 25, override_preset: 'fast' }, true]);

    const mock = new MockApi('normal', 0);
    for (const bad of [{ warmup: 21 }, { repeats: 0 }, { imgsz: 2080 }, { max_det: 3001 }, { dataset_id: 'ds_fasteners' }]) {
      await expect(mock.profileModel('folo-n', bad)).rejects.toMatchObject({ status: 400, code: 'invalid_body' });
    }
    const run = await mock.createRun(makeConfig({ name: 'active-local', arch: 'folo-n', epochs: 5, batch: 8, augment: { ...makeConfig().augment, close_mosaic: 1 } }));
    await expect(mock.profileModel('folo-n', {})).rejects.toMatchObject({ status: 409, code: 'run_active' });
    await mock.stopRun(run.id);
    await expect(mock.profileModel('folo-n', { override_preset: 'accurate' })).resolves.toMatchObject({ selected: 'accurate', overridden: true });
  });

  it('displays effective preset/override IoU and per-class conf in compact .vfoot, omitting o2o IoU', async () => {
    const fi = (root: HTMLElement, re: RegExp) => [...q(root, '.vfoot').querySelectorAll<HTMLElement>('.fi')].find((el) => re.test(el.textContent ?? ''));
    setViewportWidth(820);
    const { target, view } = await openPlaygroundSample({ path: '#/playground?model=folo-n&conf=0.453' });
    const iouBadge = () => fi(target, /^IoU /), confBadge = () => fi(target, /conf|per-class/i);
    await until(() => iouBadge()?.textContent === 'IoU 0.78', 'Balanced IoU');
    expect([iouBadge()?.classList.contains('wide'), confBadge()?.textContent]).toEqual([false, 'conf ≥ 0.453']);
    setInput(q<HTMLInputElement>(target, '#pg-iou-quick'), '0.7');
    await until(() => iouBadge()?.textContent === 'IoU 0.70' && !iouBadge()?.classList.contains('wide'), 'explicit 0.70');
    click(btn(target, 'More settings', '.more-btn button'));
    const pop = await until(() => target.querySelector<HTMLElement>('#pg-more'), 'pop');
    click(btn(pop, /^Fast$/)); await until(() => iouBadge()?.textContent === 'IoU 0.70' && iouBadge()?.classList.contains('wide'), 'Fast IoU');
    click(q<HTMLButtonElement>(pop, 'button.pc-toggle'));
    setInput(q<HTMLInputElement>(pop, '[data-class-threshold-row="0"] input[type="range"]'), '0.6');
    expect([confBadge()?.textContent, confBadge()?.classList.contains('wide')]).toEqual(['per-class conf', false]);
    view.unmount(); cleanupPlayground();

    const bal = balancedPrediction(), o2oPred = makePred([], { effective: { ...bal.effective!, head: 'o2o', checkpoint_profile: 'o2o', iou: 0.7 } });
    const cmp = { countA: 2, countB: 3, deltaText: '+1', side: 'A', selected: undefined };
    const checkPanel = (over: { pred: ReturnType<typeof makePred> | null; iou?: number; conf?: number; hasPerClassConf?: boolean; compareFacts?: typeof cmp | null }, check: (c: HTMLElement) => void) => {
      const v = mountView(() => <ImagePanel {...makeImagePanelProps()} pred={over.pred} sheetShown={false} tablet={true} conf={over.conf ?? 0.25} hasPerClassConf={over.hasPerClassConf} iou={over.iou ?? 0.7} result={{ boxes: [], ms: 0.1 }} maxDet={300} closeSheet={() => {}} sheetTitle="More settings" resetButton={() => <span />} moreBody={() => <span />} compareFacts={over.compareFacts} />);
      try { check(v.container); } finally { v.unmount(); }
    };
    checkPanel({ pred: o2oPred }, (c) => expect([q(c, '.vfoot').textContent?.includes('IoU'), q(c, '.qconf').classList.contains('single')]).toEqual([false, true]));
    checkPanel({ pred: o2oPred, compareFacts: cmp }, (c) => expect(Boolean(c.querySelector('.qiou'))).toBe(true));
    checkPanel({ pred: bal, conf: 0.005, hasPerClassConf: true, compareFacts: cmp }, (c) => expect(Boolean(fi(c, /^per-class conf$/))).toBe(true));
  });

  it('clears stale IoU overrides on o2m->o2o switch, deep-links, Compare A/B swap/scoping, and phone/tablet reset focus', async () => {
    const eff = (r: HTMLElement) => q(r, '[data-effective-inference]').textContent ?? '';
    const api = new MockApi('normal', 0), seen = recordPredictions(api);
    const { target } = await openPlaygroundSample({ api, path: '#/playground?model=m_fast_n', syncHistory: true });
    setInput(q<HTMLInputElement>(target, '#pg-iou'), '0.5');
    await until(() => seen.at(-1)?.iou === 0.5, 'iou=0.5');
    const modelSel = q<HTMLSelectElement>(target, 'aside.rail select[aria-label="Model"]');
    setInput(modelSel, 'm_shapes_s', 'change');
    await until(() => seen.at(-1)?.model_id === 'm_shapes_s' && eff(target).includes('End-to-end o2o'), 'o2o');
    expect([seen.at(-1)?.iou, target.querySelector('#pg-iou'), session.get()?.iouOverridden]).toEqual([undefined, null, false]);
    await expectClearedIou(target); cleanupPlayground();

    const api2 = new MockApi('normal', 0), seen2 = recordPredictions(api2);
    const { target: t2 } = await openPlaygroundSample({ api: api2, path: '#/playground?model=m_shapes_s&iou=0.5', syncHistory: true });
    await until(() => eff(t2).includes('End-to-end o2o'), 'deep-linked o2o');
    expect(seen2.at(-1)?.iou).toBeUndefined(); await expectClearedIou(t2); cleanupPlayground();

    const api3 = new MockApi('normal', 0), seen3 = recordPredictions(api3);
    const { target: t3 } = await openPlaygroundSample({ api: api3, path: '#/playground?model=m_fast_n&compare=1&modelB=m_shapes_s', syncHistory: true });
    await until(() => seen3.some((o) => o.model_id === 'm_fast_n') && seen3.some((o) => o.model_id === 'm_shapes_s'), 'A/B');
    const o2oSeen = () => seen3.filter((o) => o.model_id === 'm_shapes_s'), bBefore = o2oSeen().length;
    setInput(q<HTMLInputElement>(t3, '#pg-iou'), '0.5');
    await until(() => seen3.some((o) => o.model_id === 'm_fast_n' && o.iou === 0.5) && eff(t3).includes('IoU 0.50'), 'A iou=0.5');
    expect([o2oSeen().length, o2oSeen().every((o) => o.iou === undefined)]).toEqual([bBefore, true]);
    const callsBeforeSwap = seen3.length;
    click(q<HTMLButtonElement>(t3, 'button[aria-label="Swap Model A and Model B"]')); flush();
    expect([seen3.length, q<HTMLInputElement>(t3, '#pg-iou').value]).toEqual([callsBeforeSwap, '0.5']);
    click(btn(t3, 'Compare A/B')); flush(); expect(t3.querySelector('#pg-iou')).toBeNull(); await expectClearedIou(t3);
  });

  it('focuses visible reset controls on phone/tablet and keeps batch o2o IoU clean', async () => {
    for (const [width, trigger, panelSel, focusSel] of [
      [390, 'Thresholds', '#pg-more.sheet', '#pg-iou-quick'],
      [900, 'More settings', '#pg-more.pop', '[aria-label="Inference preset"] button[role="radio"][aria-checked="true"]'],
    ] as const) {
      setViewportWidth(width);
      const { target: t } = await openPlaygroundSample({ path: '#/playground?model=m_fast_n&iou=0.5', syncHistory: true });
      click(btn(t, trigger, '.more-btn button'));
      const panel = await until(() => t.querySelector<HTMLElement>(panelSel), `${width}px panel`);
      click(btn(panel, /Reset to preset/)); expect(document.activeElement).toBe(q(panel, focusSel));
      cleanupPlayground();
    }

    const batchApi = new MockApi('normal', 0), batchSeen = recordPredictions(batchApi, async (_, opts) => makePred([], { model_id: opts.model_id }));
    hub.api = batchApi; const batchEngine = new BrowserEngine();
    const batch = mountController(() => useBatchSession(makeBatchSessionInput({ engine: batchEngine, modelId: () => 'm_shapes_s', o2o: () => true, iouOverride: () => 0.5, inference: () => ({ ...DEFAULT_INFERENCE_CONFIG, preset: 'balanced' }) })));
    batch.items.set([makeBatchItem({ id: '1' }), makeBatchItem({ id: '2' })]); flush(); await batch.runAll();
    expect(batchSeen.every((o) => o.iou === undefined)).toBe(true); batchEngine.dispose();
  });
});
