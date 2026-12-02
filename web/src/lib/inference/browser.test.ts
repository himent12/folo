// BrowserEngine, WASM asset probe, and toImageData canvas-reuse tests.
import { afterEach, describe, expect, it, vi } from 'vitest';
import type { Prediction, SystemInfo } from '$lib/api/types';
import {
  BrowserEngine, DEFAULT_INFERENCE_CONFIG, detectorInfoBadge, probeWasm, resetDecodeCanvas, resetWasmProbe,
  servedBy, toImageData, wasmFromFeatures, wasmFromSystem,
  type Backend, type Detector, type DetectorInfo, type WasmDetectOptions, type WasmModule, type WasmPrecision, type WasmTileDetectOptions, type WasmTtaDetectOptions,
} from './browser';

const tick = () => new Promise<void>((r) => setTimeout(r, 0));
const deferred = <T = void>() => {
  let resolve!: (v: T) => void, reject!: (e: Error) => void;
  return { promise: new Promise<T>((res, rej) => { resolve = res; reject = rej; }), resolve, reject };
};
const mkPred = (modelId: string, backend: Backend, device = 'cpu', total = 0): Prediction =>
  ({ model_id: modelId, image: { width: 1, height: 1 }, boxes: [], timing: { preprocess_ms: 0, inference_ms: total, postprocess_ms: 0, total_ms: total }, device, backend }) as Prediction;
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
          detect: async (_img, _w, _h, dOpts) => { if (hold) await hold; if (!alive) throw new Error('detector was freed'); detectCalls.push(dOpts); return mkPred(lo.modelId, lo.backend); },
          ...(opts.enhanced ? {
            detectTiled: async (_img, _w, _h, tOpts) => (tiledCalls.push(tOpts), mkPred(lo.modelId, lo.backend, 'cpu', 11)),
            detectTta: async (_img, _w, _h, ttaOpts) => (ttaCalls.push(ttaOpts), mkPred(lo.modelId, lo.backend, 'cpu', 16)),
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
  it('caches per model/backend/file/ETag, frees evicted detectors only after use/load, and drops failed loads', async () => {
    const w = fakeWasm(), e = new BrowserEngine(async () => w.mod, pixels);
    await e.predict(req('m1', null)); await e.predict(req('m1', null)); await e.predict(req('m1', null, 'webgpu'));
    expect(w.loads).toEqual(['m1:1:cpu', 'm1:1:webgpu']);
    const f = new File([new Uint8Array([7])], 'best.folo', { lastModified: 1 });
    expect([(await e.predict(req('m1', f))).model_id, (await e.predict(req('m2', f))).model_id]).toEqual(['m1', 'm2']);
    await e.predict(req('m1', new File([new Uint8Array([9])], 'best.folo', { lastModified: 1 })));
    expect(w.loads.slice(2)).toEqual(['m1:7:cpu', 'm2:7:cpu', 'm1:9:cpu']);

    const w2 = fakeWasm(), e2 = new BrowserEngine(async () => w2.mod, pixels);
    await e2.predict({ ...req('m1', null), tag: '"a"' }); await e2.predict({ ...req('m1', null), tag: '"a"' }); await e2.predict({ ...req('m1', null, 'cpu', 2), tag: '"b"' });
    expect(w2.loads).toEqual(['m1:1:cpu', 'm1:2:cpu']);
    let dl = 0;
    const uncached = () => ({ ...req('m9', null), tag: null, download: async () => (dl++, new Uint8Array([1]).buffer) });
    await e2.predict(uncached()); await e2.predict(uncached()); await tick();
    expect([dl, w2.loads.slice(2), w2.freed]).toEqual([2, ['m9:1:cpu', 'm9:1:cpu'], ['m9:1:cpu', 'm9:1:cpu']]);

    // Eviction waits for active detect or in-flight load.
    const w3 = fakeWasm(), e3 = new BrowserEngine(async () => w3.mod, pixels), gate = deferred();
    await e3.predict(req('m1', null));
    w3.holdUntil(gate.promise);
    const busy = e3.predict(req('m1', null)); await tick(); w3.holdUntil(null);
    await e3.predict(req('m2', null)); await e3.predict(req('m3', null));
    expect(w3.freed).toEqual([]);
    gate.resolve(); expect((await busy).model_id).toBe('m1'); await tick();
    expect(w3.freed).toEqual(['m1:1:cpu']);

    const w4 = fakeWasm(), e4 = new BrowserEngine(async () => w4.mod, pixels), slow = deferred();
    const first = e4.predict({ ...req('m1', null), download: async () => (await slow.promise, new Uint8Array([1]).buffer) });
    await e4.predict(req('m2', null)); await e4.predict(req('m3', null));
    expect(w4.freed).toEqual([]);
    slow.resolve(); expect((await first).model_id).toBe('m1'); await tick();
    expect(w4.freed).toEqual(['m1:1:cpu']);

    const w5 = fakeWasm(); let failDecode = true;
    const e5 = new BrowserEngine(async () => w5.mod, async () => { if (failDecode) throw new Error('not an image'); return pixels(); });
    await expect(e5.predict(req('m1', null))).rejects.toThrow('not an image');
    failDecode = false; await e5.predict(req('m2', null)); await e5.predict(req('m3', null)); await tick();
    expect(w5.freed).toEqual(['m1:1:cpu']);
    await expect(e5.predict({ ...req('m4', null), download: () => Promise.reject(new Error('offline')) })).rejects.toThrow('offline');
    await e5.predict(req('m4', null));
    expect(w5.loads.filter((l) => l.startsWith('m4'))).toEqual(['m4:1:cpu']);
  });

  it('skips superseded requests, shares downloads, caches decoded images, disposes, and guards phase/takeover', async () => {
    const w = fakeWasm(); let decoded = 0;
    const e = new BrowserEngine(async () => w.mod, async () => (decoded++, pixels()));
    const slow = deferred(), download = async () => (await slow.promise, new Uint8Array([1]).buffer);
    const ctrls = [new AbortController(), new AbortController(), new AbortController()];
    const runs = ctrls.map((c) => e.predict({ ...req('m1', null), download, signal: c.signal }));
    ctrls[0]!.abort(); ctrls[1]!.abort(); slow.resolve();
    await expect(runs[0]).rejects.toMatchObject({ name: 'AbortError' });
    await expect(runs[1]).rejects.toMatchObject({ name: 'AbortError' });
    expect([(await runs[2]!).model_id, decoded, w.loads]).toEqual(['m1', 1, ['m1:1:cpu']]);

    const late = new AbortController();
    await expect(new BrowserEngine(async () => w.mod, async () => (late.abort(), pixels())).predict({ ...req('m2', null), signal: late.signal })).rejects.toMatchObject({ name: 'AbortError' });

    const wDl = fakeWasm(), eDl = new BrowserEngine(async () => wDl.mod, pixels), gate = deferred();
    let downloads = 0, seqDownloads = 0;
    const mkDl = (backend: Backend) => ({ ...req('m1', null, backend), tag: '"a"', download: async () => { if (++downloads === 1) await gate.promise; return new Uint8Array([1]).buffer; } });
    const both = Promise.all([eDl.predict(mkDl('cpu')), eDl.predict(mkDl('webgpu'))]);
    gate.resolve(); await both;
    expect([downloads, wDl.loads]).toEqual([1, ['m1:1:cpu', 'm1:1:webgpu']]);
    const eSeq = new BrowserEngine(async () => wDl.mod, pixels);
    const mkSeq = (backend: Backend) => ({ ...req('m2', null, backend), tag: '"b"', download: async () => (seqDownloads++, new Uint8Array([2]).buffer) });
    await eSeq.predict(mkSeq('cpu')); await eSeq.predict(mkSeq('webgpu'));
    expect(seqDownloads).toBe(2);

    const wImg = fakeWasm(); let fetches = 0, decodes = 0;
    const eImg = new BrowserEngine(async () => wImg.mod, async () => ({ data: new Uint8ClampedArray([++decodes, 0, 0, 255]), width: 1, height: 1 }) as ImageData);
    const imgReq = (imageKey: string, conf = 0.25) => ({ ...req('m1', null), imageKey, image: async () => (fetches++, new Blob()), options: { conf, iou: 1, maxDet: 1000 } });
    await eImg.predict(imgReq('dataset:d1:img1', 0.25)); await eImg.predict(imgReq('dataset:d1:img1', 0.05));
    expect([fetches, decodes]).toEqual([1, 1]);
    await eImg.predict(imgReq('dataset:d1:img2')); expect([fetches, decodes]).toEqual([2, 2]);
    eImg.clearImageCache(); await eImg.predict(imgReq('dataset:d1:img2')); expect([fetches, decodes]).toEqual([3, 3]);
    const sameBlob = new Blob([new Uint8Array([1, 2, 3])]);
    await eImg.predict({ ...req('m1', null), image: async () => sameBlob });
    await eImg.predict({ ...req('m1', null), image: async () => sameBlob });
    expect(decodes).toBe(4);
    eImg.dispose(); await tick(); expect(wImg.freed).toEqual(['m1:1:cpu']);
    await eImg.predict({ ...req('m1', null), image: async () => sameBlob }); expect(decodes).toBe(5);

    // Phase/info isolation + compile phase takeover.
    const wPh = fakeWasm(), ePh = new BrowserEngine(async () => wPh.mod, pixels);
    const h1 = deferred(), h2 = deferred(), h3 = deferred(), c1 = new AbortController();
    const p1 = ePh.predict({ ...req('m1', null, 'cpu', 1), signal: c1.signal, download: async () => (await h1.promise, new Uint8Array([1]).buffer) });
    c1.abort();
    const p2 = ePh.predict({ ...req('m2', null, 'webgpu', 2), download: async () => (await h2.promise, new Uint8Array([2]).buffer) });
    await Promise.resolve(); expect(ePh.phase).toBe('weights');
    h1.resolve(); await expect(p1).rejects.toMatchObject({ name: 'AbortError' });
    expect([ePh.phase, ePh.info]).toEqual(['weights', null]);
    h2.resolve(); expect([(await p2).model_id, ePh.phase, ePh.info?.backend]).toEqual(['m2', 'ready', 'webgpu']);

    const imgA = new AbortController(), dl3 = async () => (await h3.promise, new Uint8Array([3]).buffer);
    const runA = ePh.predict({ ...req('m3', null, 'cpu', 3), signal: imgA.signal, download: dl3 });
    imgA.abort();
    const runB = ePh.predict({ ...req('m3', null, 'cpu', 3), download: dl3 });
    h3.resolve(); await expect(runA).rejects.toMatchObject({ name: 'AbortError' });
    expect([(await runB).model_id, ePh.phase, ePh.info?.backend]).toEqual(['m3', 'ready', 'cpu']);

    const compileA = deferred<Detector>(), wTake = fakeWasm({ onLoad: ({ modelId }) => (modelId === 'mA' ? compileA.promise : undefined) });
    const eTake = new BrowserEngine(async () => wTake.mod, pixels), badFile = new File([new Uint8Array([1])], 'bad.folo', { lastModified: 1 }), cA = new AbortController();
    const pA1 = eTake.predict({ ...req('mA', badFile, 'cpu', 1), signal: cA.signal });
    await vi.waitFor(() => expect(eTake.phase).toBe('compile'));
    cA.abort(); await eTake.predict(req('mB', null, 'cpu', 2)); expect(eTake.phase).toBe('ready');
    const pA2 = eTake.predict(req('mA', badFile, 'cpu', 1)); expect(eTake.phase).toBe('compile');
    compileA.reject(new Error('invalid weights'));
    await expect(pA1).rejects.toThrow('invalid weights'); await expect(pA2).rejects.toThrow('invalid weights');
    expect(eTake.phase).toBe('compile');
  });

  it('supports SAHI/TTA, rejects 501 on older WASM, keeps capabilities stable, and forwards precision/perClassConf', async () => {
    const w = fakeWasm({ enhanced: true }), e = new BrowserEngine(async () => w.mod, pixels);
    expect(e.capabilities).toEqual({ tiled: null, tta: null, tracker: null });
    const sahiRes = await e.predict({ ...req('m1', null), inference: { ...DEFAULT_INFERENCE_CONFIG, mode: 'sahi', tile: { tileSize: 512, overlap: 0.3, fullImage: false } } });
    expect([e.capabilities, w.tiledCalls, sahiRes.inference]).toEqual([
      { tiled: true, tta: true, tracker: false },
      [{ conf: 0.01, iou: 1, maxDet: 1000, tileSize: 512, overlap: 0.3, fullImage: false }],
      { mode: 'sahi', tile_size: 512, overlap: 0.3, full_image: false },
    ]);
    const ttaRes = await e.predict({ ...req('m1', null), inference: { ...DEFAULT_INFERENCE_CONFIG, mode: 'tta', tta: { hflip: true, scales: [0.83, 1.0, 1.17] } } });
    expect([w.ttaCalls, ttaRes.inference]).toEqual([
      [{ conf: 0.01, iou: 1, maxDet: 1000, hflip: true, scales: [0.83, 1.0, 1.17], mergeIou: 0.7 }],
      { mode: 'tta', hflip: true, scales: [0.83, 1.0, 1.17] },
    ]);

    await e.predict({ ...req('m1', null), tag: null });
    const firstCaps = e.capabilities;
    await e.predict({ ...req('m1', null), tag: null });
    expect(e.capabilities).toBe(firstCaps);

    const eOld = new BrowserEngine(async () => fakeWasm().mod, pixels);
    await expect(eOld.predict({ ...req('m1', null), inference: { ...DEFAULT_INFERENCE_CONFIG, mode: 'sahi' } })).rejects.toMatchObject({ status: 501, code: 'wasm_sahi_unsupported' });
    expect(eOld.capabilities).toEqual({ tiled: false, tta: false, tracker: false });
    await expect(eOld.predict({ ...req('m1', null), inference: { ...DEFAULT_INFERENCE_CONFIG, mode: 'tta' } })).rejects.toMatchObject({ status: 501, code: 'wasm_tta_unsupported' });

    const wp = fakeWasm({
      enhanced: true,
      onLoad: (opts) => {
        const webgpuInt8 = opts.precision === 'int8' && opts.backend === 'webgpu';
        const info = mkInfo(opts.backend, {
          precision: webgpuInt8 ? 'f32' : (opts.precision ?? 'int8'),
          precisionFallback: webgpuInt8 ? 'int8 inference runs on the CPU; running in f32 on WebGPU' : null,
          family: 'folo2', arch: 'folo2-n', headMode: 'o2o', hasIouHead: true, imgsz: 640, classes: ['circle', 'square'], modelId: opts.modelId,
        });
        return { info: () => info };
      },
    });
    const ep = new BrowserEngine(async () => wp.mod, pixels);
    await ep.predict({ ...req('m1', null, 'cpu'), precision: 'auto', options: { conf: 0.01, iou: 1, maxDet: 1000, perClassConf: { 0: 0.45, 1: 0.7 }, confInclusive: true } });
    expect([wp.loadOpts[0], wp.detectCalls[0], ep.info?.precision, detectorInfoBadge(ep.info)]).toEqual([
      { backend: 'cpu', modelId: 'm1' },
      { conf: 0.01, iou: 1, maxDet: 1000, perClassConf: { 0: 0.45, 1: 0.7 }, confInclusive: true },
      'int8', 'folo2-n · FOLO v2 · o2o · IoU head · INT8',
    ]);
    await ep.predict({ ...req('m1', null, 'cpu'), precision: 'f32', options: { conf: 0.01, iou: 1, maxDet: 1000, perClassConf: { 1: 0.6 }, confInclusive: true }, inference: { ...DEFAULT_INFERENCE_CONFIG, mode: 'sahi' } });
    expect([wp.loadOpts[1], wp.tiledCalls[0]]).toEqual([{ backend: 'cpu', modelId: 'm1', precision: 'f32' }, expect.objectContaining({ perClassConf: { 1: 0.6 }, confInclusive: true, tileSize: 640 })]);

    const pInt8 = await ep.predict({ ...req('m1', null, 'cpu'), precision: 'auto', weightsFormat: 'stored' });
    const pWebgpu = await ep.predict({ ...req('m1', null, 'webgpu'), precision: 'int8', weightsFormat: 'f16', options: { conf: 0.01, iou: 1, maxDet: 1000, perClassConf: { 0: 0.3 }, confInclusive: true }, inference: { ...DEFAULT_INFERENCE_CONFIG, mode: 'tta' } });
    expect([wp.loadOpts.at(-1), wp.ttaCalls[0]]).toEqual([{ backend: 'webgpu', modelId: 'm1', precision: 'int8' }, expect.objectContaining({ perClassConf: { 0: 0.3 }, confInclusive: true })]);
    expect([ep.info?.precision, ep.infoFor(pInt8)?.precision, ep.infoFor(pInt8)?.precisionFallback, ep.precisionFor(pInt8), ep.precisionFor(pWebgpu)]).toEqual(['f32', 'int8', null, 'auto', 'int8']);
    expect(ep.infoFor(pWebgpu)?.precisionFallback).toContain('runs on the CPU');

    const fresh = new BrowserEngine(async () => wp.mod, pixels);
    expect([fresh.infoFor(pInt8)?.precision, fresh.precisionFor(pWebgpu), fresh.infoFor(pWebgpu)?.precisionFallback?.includes('runs on the CPU')]).toEqual(['int8', 'int8', true]);
    fresh.dispose();
    const cloned = { ...pInt8 };
    ep.copyPredictionInfo(pInt8, cloned);
    expect([ep.infoFor(cloned)?.precision, ep.precisionFor(cloned)]).toEqual(['int8', 'auto']);
    const loadsBefore = wp.loadOpts.length;
    await ep.predict({ ...req('m1', null, 'cpu'), precision: 'f32', weightsFormat: 'stored' });
    expect(wp.loadOpts.length).toBe(loadsBefore + 1);
  });
});

describe('WASM probe, origin checks, and toImageData canvas reuse', () => {
  const answer = (types: Record<string, string | null>) => {
    const calls: string[] = [];
    const fetcher = (async (url: string) => {
      calls.push(url);
      const type = Object.entries(types).find(([k]) => url.endsWith(k))?.[1];
      return type == null ? new Response(null, { status: 404 }) : new Response(null, { status: 200, headers: { 'content-type': type } });
    }) as typeof fetch;
    return { fetcher, calls };
  };
  const fakeCtx = (onClear?: (r: number[]) => void, onDraw?: () => void) => ({
    clearRect: (x: number, y: number, w: number, h: number) => onClear?.([x, y, w, h]),
    drawImage: () => onDraw?.(),
    getImageData: (_x: number, _y: number, w: number, h: number) => ({ data: new Uint8ClampedArray(w * h * 4), width: w, height: h }) as ImageData,
  });

  it('probes assets with caching/retry, checks server features/origin, and reuses/falls back decode canvases', async () => {
    const ok = answer({ '.js': 'text/javascript; charset=utf-8', '.wasm': 'application/wasm' });
    expect([await probeWasm(ok.fetcher), await probeWasm(ok.fetcher), ok.calls.length]).toEqual([true, true, 2]);
    resetWasmProbe(); expect(await probeWasm(answer({ '.js': 'text/html; charset=utf-8', '.wasm': 'text/html; charset=utf-8' }).fetcher)).toBe(false);
    resetWasmProbe(); expect(await probeWasm(answer({ '.js': 'text/javascript', '.wasm': null }).fetcher)).toBe(false);
    resetWasmProbe();
    const offline = (async () => Promise.reject(new TypeError('Failed to fetch'))) as typeof fetch;
    expect(await probeWasm(offline)).toBeNull();
    const ok2 = answer({ '.js': 'text/javascript', '.wasm': 'application/wasm' });
    expect([await probeWasm(ok2.fetcher), await probeWasm(offline), ok2.calls.length]).toEqual([true, true, 2]);
    resetWasmProbe();
    expect(await probeWasm((async () => new Response(null, { status: 503 })) as typeof fetch)).toBeNull();
    expect(await probeWasm(answer({ '.js': 'text/javascript', '.wasm': null }).fetcher)).toBe(false);

    const final = { features: ['queue_control', 'run_cli'] } as SystemInfo;
    for (const [sys, here, want] of [
      [{ features: ['web_wasm'] } as SystemInfo, true, true], [undefined, true, null],
      [{ features: ['run_cli', 'web_wasm'] } as SystemInfo, false, null], [{ features: ['web_wasm'] } as SystemInfo, undefined, null],
      [final, true, false], [final, false, null], [{ features: ['queue_control'] } as SystemInfo, true, null],
    ] as const) expect(wasmFromSystem(sys, here)).toBe(want);
    expect([wasmFromFeatures(['web_wasm'], true), wasmFromFeatures(['run_cli'], true), wasmFromFeatures(['run_cli'], false), wasmFromFeatures(null, true)]).toEqual([true, false, null, null]);
    for (const [url, origin, dev, want] of [
      ['', 'http://127.0.0.1:7878', false, true], ['http://127.0.0.1:7878', 'http://127.0.0.1:7878', false, true],
      ['http://gpu-box:7878', 'http://127.0.0.1:7878', false, false], ['', 'http://localhost:5173', true, false],
    ] as const) expect(servedBy(url, origin, dev)).toBe(want);

    let created = 0, idx = 0;
    const clearCalls: number[][] = [], drawCalls: number[][] = [], closed: number[] = [], sizes = [[10, 20], [10, 20], [30, 40]];
    class FakeOffscreenCanvas {
      constructor(public width: number, public height: number) { created++; }
      getContext() { return fakeCtx((r) => clearCalls.push(r), () => drawCalls.push([this.width, this.height])); }
    }
    vi.stubGlobal('OffscreenCanvas', FakeOffscreenCanvas);
    vi.stubGlobal('createImageBitmap', async () => { const i = idx++, [width, height] = sizes[i]!; return { width, height, close: () => closed.push(i) }; });
    const [a, b, c] = [await toImageData(new Blob()), await toImageData(new Blob()), await toImageData(new Blob())];
    expect([created, clearCalls, drawCalls, [a.width, b.width, c.width], closed]).toEqual([1, [[0, 0, 10, 20]], [[10, 20], [10, 20], [30, 40]], [10, 10, 30], [0, 1, 2]]);

    resetDecodeCanvas();
    let createdEl = 0;
    vi.stubGlobal('OffscreenCanvas', undefined);
    vi.stubGlobal('document', { createElement: (tag: string) => (expect(tag).toBe('canvas'), createdEl++, { width: 0, height: 0, getContext: () => fakeCtx() }) });
    vi.stubGlobal('createImageBitmap', async () => ({ width: 8, height: 6, close: () => {} }));
    expect([(await toImageData(new Blob())).width, (await toImageData(new Blob())).height, createdEl]).toEqual([8, 6, 1]);
    const engine = new BrowserEngine(async () => fakeWasm().mod, toImageData);
    engine.clearImageCache(); await toImageData(new Blob()); expect(createdEl).toBe(2);
    engine.dispose(); await toImageData(new Blob()); expect(createdEl).toBe(3);
  });
});
