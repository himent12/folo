// Browser WASM inference tests: BrowserEngine (detector cache, SAHI/TTA, probe, canvas reuse) and BrowserWorldEngine (rollout safety, latent VAE).
import { afterEach, describe, expect, it, vi } from 'vitest';
import type { Prediction, SystemInfo } from '$lib/api/types';
import { deferred } from '../../../framework/testing';
import {
  BrowserEngine, DEFAULT_INFERENCE_CONFIG, detectorInfoBadge, probeWasm, resetDecodeCanvas, resetWasmProbe,
  servedBy, toImageData, wasmFromFeatures, wasmFromSystem,
  type Backend, type Detector, type DetectorInfo, type WasmDetectOptions, type WasmModule, type WasmPrecision, type WasmTileDetectOptions, type WasmTtaDetectOptions,
} from './browser';
import { BrowserWorldEngine, hasBrowserWorld, WorldBrowserEngine, type FoloWorldHandle, type WorldInfo, type WorldWasmModule } from './worldBrowser';

const tick = () => new Promise<void>((r) => setTimeout(r, 0));
const mkPred = (modelId: string, backend: Backend, total = 0): Prediction =>
  ({ model_id: modelId, image: { width: 1, height: 1 }, boxes: [], timing: { preprocess_ms: 0, inference_ms: total, postprocess_ms: 0, total_ms: total }, device: 'cpu', backend }) as Prediction;
const mkInfo = (backend: Backend, extra: Partial<DetectorInfo> = {}): DetectorInfo =>
  ({ backend, device: backend === 'webgpu' ? 'gpu:0' : 'cpu', adapter: null, fallback: null, arch: 'folo-n', imgsz: 64, classes: [], ...extra });

type LoadOpts = { backend: Backend; modelId: string; precision?: WasmPrecision };
function fakeWasm(opts: { onLoad?: (o: LoadOpts, bytes: Uint8Array) => Promise<Detector> | Partial<Detector> | void; enhanced?: boolean } = {}) {
  const loads: string[] = [], loadOpts: LoadOpts[] = [], freed: string[] = [];
  const detectCalls: (WasmDetectOptions | undefined)[] = [], tiledCalls: (WasmTileDetectOptions | undefined)[] = [], ttaCalls: (WasmTtaDetectOptions | undefined)[] = [];
  let hold: Promise<void> | null = null;
  const mod: WasmModule = {
    default: async () => {},
    FoloDetector: {
      load: async (bytes, lo) => {
        const tag = `${lo.modelId}:${bytes[0]}:${lo.backend}`;
        loads.push(tag); loadOpts.push({ ...lo });
        const custom = await opts.onLoad?.(lo, bytes);
        if (custom && 'detect' in custom && 'free' in custom) return custom as Detector;
        let alive = true;
        return {
          backend: lo.backend, info: () => mkInfo(lo.backend),
          detect: async (_img, _w, _h, dOpts) => { if (hold) await hold; if (!alive) throw new Error('freed'); detectCalls.push(dOpts); return mkPred(lo.modelId, lo.backend); },
          ...(opts.enhanced ? { detectTiled: async (_img, _w, _h, tOpts) => (tiledCalls.push(tOpts), mkPred(lo.modelId, lo.backend, 11)), detectTta: async (_img, _w, _h, ttaOpts) => (ttaCalls.push(ttaOpts), mkPred(lo.modelId, lo.backend, 16)) } : {}),
          free: () => { alive = false; freed.push(tag); }, ...(custom ?? {}),
        };
      },
    },
  };
  return { mod, loads, loadOpts, freed, detectCalls, tiledCalls, ttaCalls, holdUntil: (p: Promise<void> | null) => (hold = p) };
}

const pixels = async () => ({ data: new Uint8ClampedArray(4), width: 1, height: 1 }) as ImageData;
const req = (modelId: string, file: File | null, backend: Backend = 'cpu', byte = 1) => ({
  modelId, file, download: async () => new Uint8Array([byte]).buffer, tag: '"v1"' as string | null, backend,
  image: async () => new Blob(), options: { conf: 0.01, iou: 1, maxDet: 1000 },
});
afterEach(() => { vi.restoreAllMocks(); vi.unstubAllGlobals(); resetWasmProbe(); resetDecodeCanvas(); });

describe('BrowserEngine', () => {
  it('caches detectors/images, defers eviction, shares downloads, supports SAHI/TTA/precision/probes, and reuses decode canvas', async () => {
    const w = fakeWasm(), e = new BrowserEngine(async () => w.mod, pixels);
    await e.predict(req('m1', null)); await e.predict(req('m1', null)); await e.predict(req('m1', null, 'webgpu'));
    const f = new File([new Uint8Array([7])], 'best.folo', { lastModified: 1 });
    await e.predict(req('m1', f)); await e.predict({ ...req('m1', null, 'cpu', 2), tag: '"v2"' });
    expect(w.loads).toEqual(['m1:1:cpu', 'm1:1:webgpu', 'm1:7:cpu', 'm1:2:cpu']);
    let dl = 0; const uncached = () => ({ ...req('m9', null), tag: null, download: async () => (dl++, new Uint8Array([1]).buffer) });
    await e.predict(uncached()); await e.predict(uncached()); await tick();
    expect([dl, w.freed.filter((x) => x.startsWith('m9')).length]).toEqual([2, 2]);

    const w2 = fakeWasm(), e2 = new BrowserEngine(async () => w2.mod, pixels), gate = deferred<void>();
    await e2.predict(req('m1', null)); w2.holdUntil(gate.promise);
    const busy = e2.predict(req('m1', null)); await tick(); w2.holdUntil(null);
    await e2.predict(req('m2', null)); await e2.predict(req('m3', null));
    expect(w2.freed).toEqual([]); gate.resolve(); await busy; await tick(); expect(w2.freed).toEqual(['m1:1:cpu']);

    const w3 = fakeWasm(), e3 = new BrowserEngine(async () => w3.mod, pixels), gDl = deferred<void>();
    let dls = 0; const mkDl = (b: Backend) => ({ ...req('m1', null, b), tag: '"a"', download: async () => { if (++dls === 1) await gDl.promise; return new Uint8Array([1]).buffer; } });
    const both = Promise.all([e3.predict(mkDl('cpu')), e3.predict(mkDl('webgpu'))]); gDl.resolve(); await both;
    expect([dls, w3.loads]).toEqual([1, ['m1:1:cpu', 'm1:1:webgpu']]);

    let fetches = 0, decodes = 0;
    const eImg = new BrowserEngine(async () => w3.mod, async () => ({ data: new Uint8ClampedArray([++decodes, 0, 0, 255]), width: 1, height: 1 }) as ImageData);
    const imgReq = (imageKey: string) => ({ ...req('m1', null), imageKey, image: async () => (fetches++, new Blob()) });
    await eImg.predict(imgReq('k1')); await eImg.predict(imgReq('k1')); expect([fetches, decodes]).toEqual([1, 1]);
    eImg.clearImageCache(); await eImg.predict(imgReq('k1')); expect([fetches, decodes]).toEqual([2, 2]); eImg.dispose(); await tick();

    const compileA = deferred<Detector>(), wTake = fakeWasm({ onLoad: ({ modelId }) => (modelId === 'mA' ? compileA.promise : undefined) });
    const eTake = new BrowserEngine(async () => wTake.mod, pixels), cA = new AbortController();
    const pA1 = eTake.predict({ ...req('mA', f, 'cpu', 1), signal: cA.signal });
    await vi.waitFor(() => expect(eTake.phase).toBe('compile'));
    cA.abort(); await eTake.predict(req('mB', null, 'cpu', 2)); expect(eTake.phase).toBe('ready');
    const pA2 = eTake.predict(req('mA', f, 'cpu', 1)); compileA.reject(new Error('invalid weights'));
    await expect(pA1).rejects.toThrow('invalid weights'); await expect(pA2).rejects.toThrow('invalid weights');

    const wp = fakeWasm({ enhanced: true, onLoad: (o) => ({ info: () => mkInfo(o.backend, { precision: o.precision === 'int8' && o.backend === 'webgpu' ? 'f32' : (o.precision ?? 'int8'), precisionFallback: o.precision === 'int8' && o.backend === 'webgpu' ? 'int8 runs on CPU' : null, family: 'folo2', arch: 'folo2-n', headMode: 'o2o', hasIouHead: true, imgsz: 640, classes: ['c'], modelId: o.modelId }) }) });
    const ep = new BrowserEngine(async () => wp.mod, pixels);
    const p1 = await ep.predict({ ...req('m1', null, 'cpu'), precision: 'auto', options: { conf: 0.01, iou: 1, maxDet: 1000, perClassConf: { 0: 0.45 }, confInclusive: true } });
    const pSahi = await ep.predict({ ...req('m1', null, 'cpu'), precision: 'f32', inference: { ...DEFAULT_INFERENCE_CONFIG, mode: 'sahi', tile: { tileSize: 512, overlap: 0.3, fullImage: false } } });
    const pTta = await ep.predict({ ...req('m1', null, 'webgpu'), precision: 'int8', inference: { ...DEFAULT_INFERENCE_CONFIG, mode: 'tta', tta: { hflip: true, scales: [0.83, 1.0] } } });
    expect([ep.capabilities, detectorInfoBadge(ep.infoFor(p1)), pSahi.inference?.mode, pTta.inference?.mode, ep.infoFor(pTta)?.precisionFallback, ep.precisionFor(p1)])
      .toEqual([{ tiled: true, tta: true, tracker: false, profile: false }, 'folo2-n · FOLO v2 · o2o · IoU head · INT8', 'sahi', 'tta', 'int8 runs on CPU', 'auto']);
    const cloned = { ...p1 }; ep.copyPredictionInfo(p1, cloned); expect(ep.infoFor(cloned)?.precision).toBe('int8');
    const eOld = new BrowserEngine(async () => fakeWasm().mod, pixels);
    for (const [mode, code] of [['sahi', 'wasm_sahi_unsupported'], ['tta', 'wasm_tta_unsupported']] as const)
      await expect(eOld.predict({ ...req('m1', null), inference: { ...DEFAULT_INFERENCE_CONFIG, mode } })).rejects.toMatchObject({ status: 501, code });
    await expect(eOld.profile({ ...req('m1', null) })).rejects.toMatchObject({ status: 501, code: 'wasm_profile_unsupported' });

    const seenProf: unknown[][] = [];
    const seenPresetDetect: (WasmDetectOptions | undefined)[] = [];
    const wasmEff = {
      preset: 'balanced' as const, task: 'predict' as const, imgsz: 640, rect: true, conf: 0.01, iou: 0.78, max_det: 1000,
      multi_label: false, head: 'o2m' as const, fusion: 'sebf' as const, fusion_iou: 0.75, score: 'dfl-rank' as const,
      nms_kind: 'standard' as const, nms_sigma: null, iou_alpha: 0.5, refine_edges: false, checkpoint_profile: 'coco_o2m',
    };
    const wProf = fakeWasm({
      onLoad: (o) => ({
        detect: async (_img, _w, _h, dOpts) => {
          seenPresetDetect.push(dOpts);
          return { ...mkPred(o.modelId, o.backend), effective: wasmEff };
        },
        profile: async (...args: unknown[]) => {
          seenProf.push(args);
          const profOpts = (args.length > 1 ? args[3] : args[0]) as { budgetMs?: number; overridePreset?: 'fast' | 'balanced' | 'accurate' } | undefined;
          return {
            model_id: o.modelId, arch: 'folo-n', device: o.backend === 'webgpu' ? 'gpu:0' : 'cpu', precision: 'f32',
            task: 'predict', probe_size: { width: 640, height: 480 }, probe_source: args.length > 1 ? 'image' : 'synthetic',
            warmup: 3, repeats: 10, budget_ms: profOpts?.budgetMs ?? null, presets: [], recommended: 'balanced',
            selected: profOpts?.overridePreset ?? 'balanced', overridden: profOpts?.overridePreset != null,
            meets_budget: true, reason: 'balanced meets budget', backend: o.backend,
          };
        },
      }),
    });
    const eProf = new BrowserEngine(async () => wProf.mod, pixels);
    const predPreset = await eProf.predict({
      ...req('m1', null, 'cpu'),
      options: { preset: 'balanced', conf: 0.01, maxDet: 1000 },
    });
    expect(seenPresetDetect[0]).toEqual({ preset: 'balanced', conf: 0.01, maxDet: 1000 });
    expect(seenPresetDetect[0]?.iou).toBeUndefined();
    expect(predPreset.effective).toEqual(wasmEff);
    const profSyn = await eProf.profile({ modelId: 'm1', file: null, download: async () => new ArrayBuffer(8), tag: '"t1"', backend: 'cpu', options: { budgetMs: 16.7, overridePreset: 'fast' } });
    const profImg = await eProf.profile({ modelId: 'm1', file: null, download: async () => new ArrayBuffer(8), tag: '"t1"', backend: 'cpu', image: async () => new Blob(), imageKey: 'img1', options: { budgetMs: 16.7 } });
    expect([eProf.capabilities.profile, profSyn.probe_source, profSyn.selected, profSyn.overridden, profImg.probe_source, seenProf.length]).toEqual([true, 'synthetic', 'fast', true, 'image', 2]);
    expect(seenProf[0]?.[0]).toEqual({ budgetMs: 16.7, overridePreset: 'fast' });

    const answer = (types: Record<string, string | null>) => {
      const calls: string[] = [];
      return { calls, fetcher: (async (url: string) => { calls.push(url); const t = Object.entries(types).find(([k]) => url.endsWith(k))?.[1]; return t == null ? new Response(null, { status: 404 }) : new Response(null, { status: 200, headers: { 'content-type': t } }); }) as typeof fetch };
    };
    const ok = answer({ '.js': 'text/javascript', '.wasm': 'application/wasm' });
    expect([await probeWasm(ok.fetcher), await probeWasm(ok.fetcher), ok.calls.length]).toEqual([true, true, 2]);
    resetWasmProbe(); expect(await probeWasm(answer({ '.js': 'text/html', '.wasm': 'text/html' }).fetcher)).toBe(false);
    resetWasmProbe(); expect(await probeWasm((async () => new Response(null, { status: 503 })) as typeof fetch)).toBeNull();
    expect([wasmFromSystem({ features: ['web_wasm'] } as SystemInfo, true), wasmFromSystem({ features: ['run_cli'] } as SystemInfo, true), wasmFromFeatures(['web_wasm'], true), servedBy('', 'http://127.0.0.1:7878', false), servedBy('http://other:7878', 'http://127.0.0.1:7878', false)]).toEqual([true, false, true, true, false]);

    let created = 0, idx = 0; const sizes = [[10, 20], [10, 20], [30, 40]];
    const fakeCtx = () => ({ clearRect: () => {}, drawImage: () => {}, getImageData: (_x: number, _y: number, w: number, h: number) => ({ data: new Uint8ClampedArray(w * h * 4), width: w, height: h }) as ImageData });
    vi.stubGlobal('OffscreenCanvas', class { constructor(public width: number, public height: number) { created++; } getContext = fakeCtx; });
    vi.stubGlobal('createImageBitmap', async () => { const [width, height] = sizes[idx++]!; return { width, height, close: () => {} }; });
    expect([(await toImageData(new Blob())).width, (await toImageData(new Blob())).width, (await toImageData(new Blob())).width, created]).toEqual([10, 10, 30, 1]);
  });
});

describe('BrowserWorldEngine lifecycle, rollout safety & latent VAE loading', () => {
  const makeInfo = (arch = 'folo-world-n', overrides: Partial<WorldInfo> = {}): WorldInfo => ({
    arch, width: 4, height: 4, contextFrames: 4, latentSpace: false, memoryChannels: 0, defaultSolver: 'euler', defaultDenoiseSteps: 2,
    actionSpace: { kind: 'discrete', names: ['noop', 'up', 'down'] }, predictReward: true, predictDone: false, params: 1_000_000,
    backend: 'cpu', precision: 'f32', device: 'cpu', adapter: null, fallback: null, precisionFallback: null, simd128: true, threads: 1, shadowEnv: 'arena', ...overrides,
  });
  function makeHandle(label: string, calls: string[], stepImpl?: (action: number | number[], curStep: number) => Promise<{ step: number; width: number; height: number; rgba: Uint8Array; reward: number | null; done: boolean | null; latencyMs: number; realRgba: Uint8Array | null; realReward: number | null; realDone: boolean | null }>, infoOverrides: Partial<WorldInfo> = {}): FoloWorldHandle {
    let step = 0, nextSnap = 1; const snaps = new Map<number, number>(), info = makeInfo(label, infoOverrides);
    return {
      backend: () => 'cpu', info: () => info,
      resetEnv: (envId, seed) => (calls.push(`${label}:resetEnv:${envId}:${seed}`), step = 0, new Uint8Array(64)),
      resetRgba: () => { calls.push(`${label}:resetRgba`); step = 0; },
      step: async (action) => { step++; calls.push(`${label}:step:${JSON.stringify(action)}:${step}`); return stepImpl ? stepImpl(action, step) : { step, width: 4, height: 4, rgba: new Uint8Array(64), reward: 0.5, done: false, latencyMs: 5, realRgba: new Uint8Array(64), realReward: 0.5, realDone: false }; },
      fork: () => { const id = nextSnap++; snaps.set(id, step); calls.push(`${label}:fork:${id}@${step}`); return id; },
      restore: (id) => { step = snaps.get(id) ?? 0; calls.push(`${label}:restore:${id}@${step}`); },
      dropSnapshot: (id) => { snaps.delete(id); calls.push(`${label}:drop:${id}`); },
      setSampleConfig: (o) => { calls.push(`${label}:cfg:${o.solver}:${o.denoiseSteps}`); },
      free: () => { calls.push(`${label}:free`); },
    };
  }
  const worldMod = (load: NonNullable<WorldWasmModule['FoloWorld']>['load'], loadWithVae?: NonNullable<WorldWasmModule['FoloWorld']>['loadWithVae']): (() => Promise<WorldWasmModule>) =>
    async () => ({ default: vi.fn(async () => {}), FoloWorld: { load, ...(loadWithVae ? { loadWithVae } : {}) } });

  it('handles superseded downloads, deferred free during rollout, snapshot cleanup on error, and latent VAE loading', async () => {
    const calls: string[] = [], hA = makeHandle('A', calls), hB = makeHandle('B', calls);
    let n = 0; const engine = new BrowserWorldEngine(worldMod(vi.fn(async () => (++n === 1 ? hA : hB))));
    await engine.load({ modelId: 'model_a', download: async () => new ArrayBuffer(8), backend: 'cpu' });
    const dlB = deferred<ArrayBuffer>(); let sigB: AbortSignal | undefined;
    const loadB = engine.load({ modelId: 'model_b', download: (s) => ((sigB = s), dlB.promise), backend: 'cpu' });
    await Promise.resolve(); await Promise.resolve(); expect([engine.phase, sigB?.aborted]).toEqual(['weights', false]);
    expect(await engine.load({ modelId: 'model_a', download: async () => new ArrayBuffer(8), backend: 'cpu', solver: 'heun', denoiseSteps: 4 })).toBe(hA);
    expect([sigB?.aborted, engine.phase]).toEqual([true, 'ready']);
    dlB.resolve(new ArrayBuffer(8)); await expect(loadB).rejects.toMatchObject({ name: 'AbortError' });
    expect([engine.active === hA, calls.includes('A:free')]).toEqual([true, false]);
    await expect(engine.load({ modelId: 'wm_bad', download: async () => { throw new Error('404'); }, backend: 'cpu' })).rejects.toThrow('404');
    expect([engine.phase, engine.active, engine.info, calls.includes('A:free')]).toEqual(['idle', null, null, true]);
    await expect(engine.step(0)).rejects.toThrow('No browser world model loaded.');

    expect([await hasBrowserWorld(worldMod(vi.fn())), await hasBrowserWorld(async () => ({ default: vi.fn(async () => {}) } as unknown as WorldWasmModule))]).toEqual([true, false]);
    const okCalls: string[] = [], hOk = makeHandle('OK', okCalls), eOk = new BrowserWorldEngine(worldMod(vi.fn(async () => hOk)));
    await eOk.load({ modelId: 'wm_ok', download: async () => new ArrayBuffer(8), backend: 'cpu' });
    expect(eOk.resetEnv('arena', 7)).toHaveLength(64); await eOk.step(1); await eOk.step(2);
    const res = await eOk.rollout([[1, 1], [2, 2]]);
    expect([res.branches.length, res.branches.map((b) => b.frames.length), (await eOk.step(0)).step, okCalls.includes('OK:resetEnv:arena:7'), okCalls.includes('OK:restore:1@2'), okCalls.includes('OK:drop:1')]).toEqual([2, [2, 2], 3, true, true, true]);

    const gate = deferred<void>(), rCalls: string[] = [];
    const hR = makeHandle('R', rCalls, async (_a, s) => (await gate.promise, { step: s, width: 4, height: 4, rgba: new Uint8Array(64), reward: 0.25, done: false, latencyMs: 4, realRgba: null, realReward: null, realDone: null }));
    const e1 = new BrowserWorldEngine(worldMod(vi.fn(async () => hR)));
    await e1.load({ modelId: 'wm_r', download: async () => new ArrayBuffer(8), backend: 'cpu' });
    const rp = e1.rollout([[1, 1]]); await expect(e1.step(2)).rejects.toThrow(/already in progress/i);
    e1.dispose(); expect([e1.active, rCalls.includes('R:free')]).toEqual([null, false]);
    gate.resolve(); await expect(rp).rejects.toMatchObject({ name: 'AbortError' });
    expect([rCalls.indexOf('R:drop:1') >= 0, rCalls.indexOf('R:free') > rCalls.indexOf('R:drop:1')]).toEqual([true, true]);

    const c2: string[] = []; let count = 0;
    const hE = makeHandle('E', c2, async (_a, s) => { if (++count === 2) throw new Error('step failed'); return { step: s, width: 4, height: 4, rgba: new Uint8Array(64), reward: 0.1, done: false, latencyMs: 3, realRgba: null, realReward: null, realDone: null }; });
    const e2 = new BrowserWorldEngine(worldMod(vi.fn(async () => hE)));
    await e2.load({ modelId: 'wm_e', download: async () => new ArrayBuffer(8), backend: 'cpu' });
    await e2.step(1); await expect(e2.rollout([[2, 2]])).rejects.toThrow('step failed');
    expect([c2.includes('E:fork:1@1'), c2.filter((x) => x === 'E:restore:1@1').length, c2.includes('E:drop:1'), c2.includes('E:free')]).toEqual([true, 2, true, false]);

    const vCalls: string[] = [], latent = makeHandle('latent', vCalls, undefined, { width: 128, height: 72, latentSpace: true, memoryChannels: 32 });
    const loadSpy = vi.fn(async () => makeHandle('pixel', vCalls)), vaeSpy = vi.fn(async () => latent), vae = new Uint8Array([9, 8, 7, 6]);
    const eV = new WorldBrowserEngine(worldMod(loadSpy, vaeSpy));
    await eV.load({ modelId: 'wm_1', vaeId: 'vae_f8', download: async () => new Uint8Array([1, 2]), downloadVae: async () => vae, backend: 'webgpu', solver: 'midpoint', denoiseSteps: 4 });
    expect([vaeSpy.mock.calls.length, eV.width, eV.height, eV.latentSpace, eV.memoryChannels]).toEqual([1, 128, 72, true, 32]);
    await eV.load({ modelId: 'wm_1', vaeId: 'vae_f8', download: async () => new Uint8Array([1, 2]), downloadVae: async () => vae, backend: 'webgpu', solver: 'heun', denoiseSteps: 2 });
    expect([vaeSpy.mock.calls.length, vCalls.includes('latent:cfg:heun:2')]).toEqual([1, true]);
    await eV.load({ modelId: 'wm_1', vaeId: 'vae_v2', download: async () => new Uint8Array([1, 2]), vaeBytes: new Uint8Array([5]), backend: 'webgpu' });
    await eV.load({ modelId: 'wm_1', vaeId: 'vae_v2', download: async () => new Uint8Array([1, 2]), backend: 'webgpu' });
    expect([vaeSpy.mock.calls.length, loadSpy.mock.calls.length]).toEqual([2, 1]);
    const fbSpy = vi.fn(async () => makeHandle('fb', [], undefined, { width: 256, height: 144, latentSpace: true, memoryChannels: 16 }));
    const eFb = new WorldBrowserEngine(worldMod(fbSpy));
    await eFb.load({ modelId: 'wm_fb', download: async () => new Uint8Array([1]), vaeBytes: vae, backend: 'cpu' });
    expect([(fbSpy.mock.calls[0] as unknown as [Uint8Array, { vaeBytes?: Uint8Array }])[1].vaeBytes, eFb.width, eFb.height, eFb.memoryChannels]).toEqual([vae, 256, 144, 16]);
  });
});
