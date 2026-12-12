import { afterEach, describe, expect, it, vi } from 'vitest';
import type { Prediction, SystemInfo } from '$lib/api/types';
import {
  BrowserEngine, DEFAULT_INFERENCE_CONFIG, detectorInfoBadge, probeWasm, resetDecodeCanvas, resetWasmProbe,
  servedBy, toImageData, wasmFromFeatures, wasmFromSystem,
  type Backend, type Detector, type DetectorInfo, type WasmDetectOptions, type WasmModule, type WasmPrecision, type WasmTileDetectOptions, type WasmTtaDetectOptions,
} from './browser';

const tick = () => new Promise<void>((r) => setTimeout(r, 0));
const deferred = <T = void>() => { let resolve!: (v: T) => void, reject!: (e: Error) => void; return { promise: new Promise<T>((res, rej) => { resolve = res; reject = rej; }), resolve, reject }; };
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
          ...(opts.enhanced ? {
            detectTiled: async (_img, _w, _h, tOpts) => (tiledCalls.push(tOpts), mkPred(lo.modelId, lo.backend, 11)),
            detectTta: async (_img, _w, _h, ttaOpts) => (ttaCalls.push(ttaOpts), mkPred(lo.modelId, lo.backend, 16)),
          } : {}),
          free: () => { alive = false; freed.push(tag); },
          ...(custom ?? {}),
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
  it('caches by model/backend/ETag/file, defers eviction until idle, shares downloads, and handles abort/takeover/image cache', async () => {
    const w = fakeWasm(), e = new BrowserEngine(async () => w.mod, pixels);
    await e.predict(req('m1', null)); await e.predict(req('m1', null)); await e.predict(req('m1', null, 'webgpu'));
    const f = new File([new Uint8Array([7])], 'best.folo', { lastModified: 1 });
    await e.predict(req('m1', f)); await e.predict({ ...req('m1', null, 'cpu', 2), tag: '"v2"' });
    expect(w.loads).toEqual(['m1:1:cpu', 'm1:1:webgpu', 'm1:7:cpu', 'm1:2:cpu']);
    let dl = 0; const uncached = () => ({ ...req('m9', null), tag: null, download: async () => (dl++, new Uint8Array([1]).buffer) });
    await e.predict(uncached()); await e.predict(uncached()); await tick();
    expect([dl, w.freed.filter((x) => x.startsWith('m9')).length]).toEqual([2, 2]);

    const w2 = fakeWasm(), e2 = new BrowserEngine(async () => w2.mod, pixels), gate = deferred();
    await e2.predict(req('m1', null)); w2.holdUntil(gate.promise);
    const busy = e2.predict(req('m1', null)); await tick(); w2.holdUntil(null);
    await e2.predict(req('m2', null)); await e2.predict(req('m3', null));
    expect(w2.freed).toEqual([]); gate.resolve(); await busy; await tick(); expect(w2.freed).toEqual(['m1:1:cpu']);

    const w3 = fakeWasm(), e3 = new BrowserEngine(async () => w3.mod, pixels), gDl = deferred();
    let dls = 0; const mkDl = (b: Backend) => ({ ...req('m1', null, b), tag: '"a"', download: async () => { if (++dls === 1) await gDl.promise; return new Uint8Array([1]).buffer; } });
    const both = Promise.all([e3.predict(mkDl('cpu')), e3.predict(mkDl('webgpu'))]); gDl.resolve(); await both;
    expect([dls, w3.loads]).toEqual([1, ['m1:1:cpu', 'm1:1:webgpu']]);

    let fetches = 0, decodes = 0;
    const eImg = new BrowserEngine(async () => w3.mod, async () => ({ data: new Uint8ClampedArray([++decodes, 0, 0, 255]), width: 1, height: 1 }) as ImageData);
    const imgReq = (imageKey: string) => ({ ...req('m1', null), imageKey, image: async () => (fetches++, new Blob()) });
    await eImg.predict(imgReq('k1')); await eImg.predict(imgReq('k1')); expect([fetches, decodes]).toEqual([1, 1]);
    eImg.clearImageCache(); await eImg.predict(imgReq('k1')); expect([fetches, decodes]).toEqual([2, 2]);
    eImg.dispose(); await tick();

    const compileA = deferred<Detector>(), wTake = fakeWasm({ onLoad: ({ modelId }) => (modelId === 'mA' ? compileA.promise : undefined) });
    const eTake = new BrowserEngine(async () => wTake.mod, pixels), cA = new AbortController();
    const pA1 = eTake.predict({ ...req('mA', f, 'cpu', 1), signal: cA.signal });
    await vi.waitFor(() => expect(eTake.phase).toBe('compile'));
    cA.abort(); await eTake.predict(req('mB', null, 'cpu', 2)); expect(eTake.phase).toBe('ready');
    const pA2 = eTake.predict(req('mA', f, 'cpu', 1)); compileA.reject(new Error('invalid weights'));
    await expect(pA1).rejects.toThrow('invalid weights'); await expect(pA2).rejects.toThrow('invalid weights');
  });

  it('supports SAHI/TTA, 501 fallback, precision/perClassConf metadata, WASM probing, and canvas reuse', async () => {
    const wp = fakeWasm({
      enhanced: true,
      onLoad: (o) => ({
        info: () => mkInfo(o.backend, {
          precision: o.precision === 'int8' && o.backend === 'webgpu' ? 'f32' : (o.precision ?? 'int8'),
          precisionFallback: o.precision === 'int8' && o.backend === 'webgpu' ? 'int8 runs on CPU' : null,
          family: 'folo2', arch: 'folo2-n', headMode: 'o2o', hasIouHead: true, imgsz: 640, classes: ['c'], modelId: o.modelId,
        }),
      }),
    });
    const ep = new BrowserEngine(async () => wp.mod, pixels);
    const p1 = await ep.predict({ ...req('m1', null, 'cpu'), precision: 'auto', options: { conf: 0.01, iou: 1, maxDet: 1000, perClassConf: { 0: 0.45 }, confInclusive: true } });
    const pSahi = await ep.predict({ ...req('m1', null, 'cpu'), precision: 'f32', inference: { ...DEFAULT_INFERENCE_CONFIG, mode: 'sahi', tile: { tileSize: 512, overlap: 0.3, fullImage: false } } });
    const pTta = await ep.predict({ ...req('m1', null, 'webgpu'), precision: 'int8', inference: { ...DEFAULT_INFERENCE_CONFIG, mode: 'tta', tta: { hflip: true, scales: [0.83, 1.0] } } });
    expect([ep.capabilities, detectorInfoBadge(ep.infoFor(p1)), pSahi.inference?.mode, pTta.inference?.mode, ep.infoFor(pTta)?.precisionFallback, ep.precisionFor(p1)]).toEqual([
      { tiled: true, tta: true, tracker: false }, 'folo2-n · FOLO v2 · o2o · IoU head · INT8', 'sahi', 'tta', 'int8 runs on CPU', 'auto',
    ]);
    const cloned = { ...p1 }; ep.copyPredictionInfo(p1, cloned); expect(ep.infoFor(cloned)?.precision).toBe('int8');
    const eOld = new BrowserEngine(async () => fakeWasm().mod, pixels);
    await expect(eOld.predict({ ...req('m1', null), inference: { ...DEFAULT_INFERENCE_CONFIG, mode: 'sahi' } })).rejects.toMatchObject({ status: 501, code: 'wasm_sahi_unsupported' });
    await expect(eOld.predict({ ...req('m1', null), inference: { ...DEFAULT_INFERENCE_CONFIG, mode: 'tta' } })).rejects.toMatchObject({ status: 501, code: 'wasm_tta_unsupported' });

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
