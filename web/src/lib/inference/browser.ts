// Browser WASM inference via folo-wasm (WebGPU or wasm CPU).
import { ApiError } from '$lib/api/client';
import type { InferenceProfileReport, Prediction, SystemInfo } from '$lib/api/types';
import { signal } from 'fw';
import {
  inferenceMetaOf, normalizeBrowserPrecision, toWasmDetectOptions, toWasmTileOptions, toWasmTtaOptions,
  type BaseDetectOptions, type BrowserPrecision, type InferenceConfig, type WasmDetectOptions, type WasmPrecision,
  type WasmProfileOptions, type WasmTileDetectOptions, type WasmTtaDetectOptions,
} from './options';

export * from './options';
export type Backend = 'webgpu' | 'cpu';
export type Phase = 'idle' | 'runtime' | 'weights' | 'compile' | 'ready';
export interface BrowserCapabilities { tiled: boolean | null; tta: boolean | null; tracker: boolean | null; profile: boolean | null }
export interface DetectorInfo {
  backend: Backend; device: string; adapter: string | null; fallback: string | null; arch: string; imgsz: number; classes: string[];
  family?: 'folo' | 'folo2'; headMode?: 'o2m' | 'o2o'; hasO2o?: boolean; hasIouHead?: boolean; checkpointProfile?: string;
  precision?: WasmPrecision; precisionFallback?: string | null; simd128?: boolean; threads?: number; modelId?: string;
}
export interface FoloTrackConfig { highThresh: number; lowThresh: number; newTrackThresh: number; matchIou: number; secondMatchIou: number; tentativeMatchIou: number; trackBuffer: number; minHits: number; classAware: boolean }
export interface FoloTrackOptions extends Partial<FoloTrackConfig> { classes?: string[] }
export interface FoloTrackInputBox { class: number; name?: string; score: number; x1: number; y1: number; x2: number; y2: number }
export interface FoloTrackedBox extends Omit<FoloTrackInputBox, 'name'> { track_id: number; age: number; hits: number; state: 'tracked'; name: string }
export interface FoloTrackerInfo { frameId: number; activeTracks: number; lostTracks: number; config: FoloTrackConfig }
export interface Tracker { update(boxes: readonly FoloTrackInputBox[]): FoloTrackedBox[]; reset(): void; config(): FoloTrackConfig; info(): FoloTrackerInfo; free(): void }
export interface FoloTrackerConstructor { new (options?: FoloTrackOptions): Tracker }
export interface Detector {
  readonly backend: Backend; info(): DetectorInfo;
  detect(image: ImageData, width?: number, height?: number, options?: WasmDetectOptions): Promise<Prediction>;
  detectTiled?(image: ImageData, width?: number, height?: number, options?: WasmTileDetectOptions): Promise<Prediction>;
  detectTta?(image: ImageData, width?: number, height?: number, options?: WasmTtaDetectOptions): Promise<Prediction>;
  profile?(imageOrOptions?: ImageData | WasmProfileOptions | null, width?: number, height?: number, options?: WasmProfileOptions): Promise<InferenceProfileReport>;
  free(): void;
}
export interface WasmModule {
  default(): Promise<unknown>;
  FoloDetector: { load(bytes: Uint8Array, options: { backend: Backend; modelId: string; precision?: WasmPrecision }): Promise<Detector>; prototype?: Partial<Pick<Detector, 'detectTiled' | 'detectTta' | 'profile'>> };
  FoloTracker?: FoloTrackerConstructor;
}

export function detectorInfoBadge(info: DetectorInfo | null | undefined): string | null {
  if (!info) return null;
  const parts = [
    info.arch,
    (info.family === 'folo2' || info.arch.startsWith('folo2-')) && 'FOLO v2',
    (info.headMode === 'o2o' || info.headMode === 'o2m') && info.headMode,
    info.hasIouHead && 'IoU head',
    info.precision === 'int8' ? 'INT8' : info.precision === 'f16' ? 'f16' : '',
  ].filter(Boolean);
  return parts.length ? parts.join(' · ') : null;
}

export const BUILD_WASM_HINT = 'scripts/build-wasm.sh (or scripts\\build-wasm.ps1)';
export const NO_WASM = 'This build of Studio does not include the in-browser runtime.';
export const hasWebGpu = (): boolean => typeof navigator !== 'undefined' && 'gpu' in navigator;
export const PHASE_TEXT: Record<Phase, string> = {
  idle: '', runtime: 'Starting the in-browser runtime…', weights: 'Downloading the model…',
  compile: 'Loading the model into the browser…', ready: 'Running in the browser…',
};

let wasm: Promise<WasmModule> | null = null;
export function loadFoloWasm(): Promise<WasmModule> {
  if (!wasm) {
    const p = (async () => {
      let m: WasmModule;
      try { m = (await import(/* @vite-ignore */ `${import.meta.env.BASE_URL}folo-wasm/folo_wasm.js`)) as WasmModule; }
      catch { throw new ApiError(0, 'wasm_not_built', NO_WASM, `Run ${BUILD_WASM_HINT} before building or serving Studio.`); }
      await m.default();
      return m;
    })();
    wasm = p;
    p.catch(() => { if (wasm === p) wasm = null; });
  }
  return wasm;
}

export const wasmFromFeatures = (features: readonly string[] | null | undefined, servedHere = false): boolean | null =>
  !servedHere || !features ? null : features.includes('web_wasm') ? true : features.includes('run_cli') ? false : null;
export const wasmFromSystem = (system: SystemInfo | null | undefined, servedHere = false): boolean | null => wasmFromFeatures(system?.features, servedHere);
export function servedBy(serverUrl: string, origin = typeof location === 'undefined' ? '' : location.origin, dev = import.meta.env.DEV): boolean {
  if (dev || !origin) return false;
  try { return new URL(serverUrl || origin, origin).origin === origin; } catch { return false; }
}

const WASM_FILES = [['folo-wasm/folo_wasm.js', /javascript/], ['folo-wasm/folo_wasm_bg.wasm', /wasm/]] as const;
let probe: Promise<boolean | null> | null = null;
export function probeWasm(fetcher: typeof fetch = fetch): Promise<boolean | null> {
  if (probe) return probe;
  const p = Promise.all(WASM_FILES.map(([path, type]): Promise<boolean | null> =>
    fetcher(`${import.meta.env.BASE_URL}${path}`, { method: 'HEAD' }).then(
      (r) => (r.ok ? type.test(r.headers.get('content-type') ?? '') : r.status === 404 || r.status === 410 ? false : null),
      () => null,
    ),
  )).then((ok) => (ok.includes(false) ? false : ok.includes(null) ? null : true));
  probe = p;
  void p.then((v) => { if (v === null && probe === p) probe = null; });
  return p;
}
export function resetWasmProbe() { probe = null; }

const KEEP = 2;
const detectorLoadErrors = new WeakSet<object>();
export const isDetectorLoadError = (e: unknown): boolean => typeof e === 'object' && e !== null && detectorLoadErrors.has(e);
const predMetaMap = new WeakMap<Prediction, { info: DetectorInfo; precision: BrowserPrecision }>();
const predInfoVersion = signal(0);
const readMeta = (pred: Prediction | null | undefined) => (void predInfoVersion.get(), pred ? predMetaMap.get(pred) : undefined);

interface DetectorRequest {
  modelId: string; file: File | null; download: () => Promise<ArrayBuffer>; tag?: string | null;
  weightsFormat?: 'f16' | 'stored'; backend: Backend; precision?: BrowserPrecision; signal?: AbortSignal;
}
interface PredictRequest extends DetectorRequest { image: () => Promise<Blob>; imageKey?: string; options: BaseDetectOptions; inference?: InferenceConfig }
interface ProfileRequest extends DetectorRequest { image?: () => Promise<Blob>; imageKey?: string; options?: WasmProfileOptions }
interface DownloadSlot { key: string | null; bytes: Promise<ArrayBuffer>; readers: number }
interface Entry { detector: Promise<Detector>; users: number; evicted: boolean; phase: Phase; latestSeq: number; latestSignal?: AbortSignal }

const unsupportedWasm = (code: string, feature: string, method: string) =>
  new ApiError(501, code, `This browser runtime build does not support ${feature}.`, `Rebuild folo-wasm with ${BUILD_WASM_HINT} to enable ${method}.`);
const detCaps = (obj: Partial<Pick<Detector, 'detectTiled' | 'detectTta' | 'profile'>> | undefined): Partial<BrowserCapabilities> =>
  obj ? { tiled: typeof obj.detectTiled === 'function', tta: typeof obj.detectTta === 'function', profile: typeof obj.profile === 'function' } : {};

export class BrowserEngine {
  #profiling = signal(false);
  #phase = signal<Phase>('idle');
  #info = signal<DetectorInfo | null>(null);
  #capabilities = signal<BrowserCapabilities>({ tiled: null, tta: null, tracker: null, profile: null });
  #detectors = new Map<string, Entry>();
  #inFlightDownload: DownloadSlot | null = null;
  #lastImage: { key: string; data: ImageData } | null = null;
  #runtimeReady = false;
  #requestSeq = 0;

  get phase(): Phase { return this.#phase.get(); }
  set phase(v: Phase) { this.#phase.set(v); }
  get info(): DetectorInfo | null { return this.#info.get(); }
  set info(v: DetectorInfo | null) { this.#info.set(v); }
  /** WASM profiling cannot be interrupted once submitted, even when its caller aborts. */
  get profiling(): boolean { return this.#profiling.get(); }
  get capabilities(): BrowserCapabilities { return this.#capabilities.get(); }

  infoFor(pred: Prediction | null | undefined): DetectorInfo | null { return readMeta(pred)?.info ?? null; }
  precisionFor(pred: Prediction | null | undefined): BrowserPrecision | null { return readMeta(pred)?.precision ?? null; }
  copyPredictionInfo(from: Prediction | null | undefined, to: Prediction): void {
    const meta = from ? predMetaMap.get(from) : undefined;
    if (meta) (predMetaMap.set(to, meta), predInfoVersion.set((v) => v + 1));
  }

  constructor(readonly load: () => Promise<WasmModule> = loadFoloWasm, readonly decode: (image: Blob) => Promise<ImageData> = toImageData) {}

  #setPhase(phase: Phase, seq: number, signal?: AbortSignal) { if (seq === this.#requestSeq && !signal?.aborted) this.phase = phase; }
  clearImageCache() { this.#lastImage = null; resetDecodeCanvas(); }
  dispose() {
    this.#requestSeq++;
    for (const e of this.#detectors.values()) (e.evicted = true, this.#release(e));
    this.#detectors.clear(); this.#lastImage = null; this.#inFlightDownload = null; resetDecodeCanvas();
  }

  async predict(req: PredictRequest): Promise<Prediction> {
    const reqSeq = ++this.#requestSeq, entry = this.#detector(req, reqSeq);
    entry.users++;
    const superseded = () => { if (req.signal?.aborted) throw new DOMException('Superseded', 'AbortError'); };
    try {
      let det: Detector;
      try { det = await entry.detector; }
      catch (err) { if (typeof err === 'object' && err !== null) detectorLoadErrors.add(err); throw err; }
      superseded();
      this.#setCapabilities(detCaps(det));
      this.#setPhase('ready', reqSeq, req.signal);
      const pixels = await this.#pixels(req, superseded);
      superseded();
      // Presets and profile shipped together. The first request can precede capability discovery.
      const options = typeof det.profile !== 'function' && req.options.preset
        ? { ...req.options, preset: undefined, iou: 1 } : req.options;
      const mode = req.inference?.mode ?? 'standard';
      let p: Prediction;
      if (mode === 'sahi' && req.inference) {
        if (typeof det.detectTiled !== 'function') throw unsupportedWasm('wasm_sahi_unsupported', 'SAHI tiled inference', 'detectTiled');
        p = await det.detectTiled(pixels, undefined, undefined, toWasmTileOptions(options, req.inference.tile));
      } else if (mode === 'tta' && req.inference) {
        if (typeof det.detectTta !== 'function') throw unsupportedWasm('wasm_tta_unsupported', 'Test-Time Augmentation', 'detectTta');
        p = await det.detectTta(pixels, undefined, undefined, toWasmTtaOptions(options, req.inference.tta));
      } else p = await det.detect(pixels, undefined, undefined, toWasmDetectOptions(options));
      superseded();
      const detInfo = det.info();
      if (reqSeq === this.#requestSeq) this.info = detInfo;
      const meta = inferenceMetaOf(req.inference), out = meta ? { ...p, inference: meta } : { ...p };
      predMetaMap.set(out, { info: detInfo, precision: normalizeBrowserPrecision(req.precision) });
      predInfoVersion.set((v) => v + 1);
      return out;
    } finally { entry.users--; this.#release(entry); }
  }

  async profile(req: ProfileRequest): Promise<InferenceProfileReport> {
    if (this.#profiling.peek()) throw new ApiError(409, 'profile_busy', 'A browser profile is still running.');
    const reqSeq = ++this.#requestSeq, entry = this.#detector(req, reqSeq);
    this.#profiling.set(true);
    entry.users++;
    const superseded = () => { if (req.signal?.aborted) throw new DOMException('Superseded', 'AbortError'); };
    try {
      let det: Detector;
      try { det = await entry.detector; }
      catch (err) { if (typeof err === 'object' && err !== null) detectorLoadErrors.add(err); throw err; }
      superseded();
      this.#setCapabilities(detCaps(det));
      if (typeof det.profile !== 'function') throw unsupportedWasm('wasm_profile_unsupported', 'preset profiling', 'profile');
      this.#setPhase('ready', reqSeq, req.signal);
      let report: InferenceProfileReport;
      if (req.image) {
        const pixels = await this.#pixels({ image: req.image, imageKey: req.imageKey }, superseded);
        superseded();
        report = await det.profile(pixels, undefined, undefined, req.options);
      } else {
        report = await det.profile(req.options);
      }
      superseded();
      const detInfo = det.info();
      if (reqSeq === this.#requestSeq) this.info = detInfo;
      return { ...report, backend: detInfo.backend };
    } finally {
      this.#profiling.set(false);
      entry.users--;
      this.#release(entry);
    }
  }

  async createTracker(options?: FoloTrackOptions): Promise<Tracker | null> {
    const m = await this.load();
    this.#runtimeReady = true;
    this.#recordModuleCaps(m);
    return typeof m.FoloTracker === 'function' ? new m.FoloTracker(options) : null;
  }

  #setCapabilities(patch: Partial<BrowserCapabilities>) {
    const cur = this.#capabilities.peek();
    const next: BrowserCapabilities = {
      tiled: patch.tiled ?? cur.tiled, tta: patch.tta ?? cur.tta,
      tracker: patch.tracker ?? cur.tracker, profile: patch.profile ?? cur.profile,
    };
    if (cur.tiled !== next.tiled || cur.tta !== next.tta || cur.tracker !== next.tracker || cur.profile !== next.profile) this.#capabilities.set(next);
  }
  #recordModuleCaps(m: WasmModule) { this.#setCapabilities({ ...detCaps(m.FoloDetector?.prototype), tracker: typeof m.FoloTracker === 'function' }); }

  async #pixels(req: { image: () => Promise<Blob>; imageKey?: string }, superseded: () => void): Promise<ImageData> {
    let key = req.imageKey !== undefined ? `key:${req.imageKey}` : null;
    if (key && this.#lastImage?.key === key) return this.#lastImage.data;
    const blob = await req.image();
    superseded();
    key ??= `blob:${fileId(blob)}`;
    if (this.#lastImage?.key === key) return this.#lastImage.data;
    const data = await this.decode(blob);
    superseded();
    return (this.#lastImage = { key, data }).data;
  }

  #detector(req: DetectorRequest, reqSeq: number): Entry {
    const cacheable = !!req.file || !!req.tag, prec = normalizeBrowserPrecision(req.precision), fmt = req.weightsFormat ?? 'f16';
    const key = `${req.modelId}|${req.file ? `file#${fileId(req.file)}` : `server:${fmt}:${req.tag ?? ''}`}|${req.backend}|${prec}`;
    const hit = cacheable ? this.#detectors.get(key) : undefined;
    if (hit) {
      hit.latestSeq = reqSeq; hit.latestSignal = req.signal;
      if (hit.phase !== 'idle') this.#setPhase(hit.phase, reqSeq, req.signal);
      this.#detectors.delete(key); this.#detectors.set(key, hit);
      return hit;
    }
    const entry: Entry = { detector: null!, users: 0, evicted: !cacheable, phase: 'idle', latestSeq: reqSeq, latestSignal: req.signal };
    const setEntryPhase = (phase: Phase) => { entry.phase = phase; this.#setPhase(phase, entry.latestSeq, entry.latestSignal); };
    const detector = (async () => {
      if (!this.#runtimeReady) setEntryPhase('runtime');
      const m = await this.load();
      this.#runtimeReady = true; this.#recordModuleCaps(m);
      setEntryPhase('weights');
      const dl = req.file ? null : this.#acquireDownload(req);
      let bytes: Uint8Array | null = null;
      try {
        bytes = new Uint8Array(await (req.file ? req.file.arrayBuffer() : dl!.bytes));
        setEntryPhase('compile');
        const loading = m.FoloDetector.load(bytes, { backend: req.backend, modelId: req.modelId, ...(prec !== 'auto' ? { precision: prec } : {}) });
        bytes = null;
        const det = await loading;
        this.#setCapabilities(detCaps(det));
        entry.phase = 'ready';
        return det;
      } finally { bytes = null; if (dl) this.#releaseDownload(dl); }
    })();
    entry.detector = detector;
    if (!cacheable) return entry;
    this.#detectors.set(key, entry);
    detector.catch(() => { if (this.#detectors.get(key) === entry) this.#detectors.delete(key); });
    while (this.#detectors.size > KEEP) {
      const [old, e] = this.#detectors.entries().next().value!;
      this.#detectors.delete(old); e.evicted = true; this.#release(e);
    }
    return entry;
  }

  #acquireDownload(req: Pick<DetectorRequest, 'modelId' | 'download' | 'tag' | 'weightsFormat'>): DownloadSlot {
    if (!req.tag) return { key: null, bytes: req.download(), readers: 1 };
    const key = `${req.modelId}|${req.weightsFormat ?? 'f16'}|${req.tag}`;
    if (this.#inFlightDownload?.key === key) return (this.#inFlightDownload.readers++, this.#inFlightDownload);
    const slot: DownloadSlot = { key, bytes: req.download(), readers: 1 };
    this.#inFlightDownload = slot;
    slot.bytes.catch(() => { if (this.#inFlightDownload === slot) this.#inFlightDownload = null; });
    return slot;
  }
  #releaseDownload(slot: DownloadSlot) {
    slot.readers = Math.max(0, slot.readers - 1);
    if (slot.readers === 0 && this.#inFlightDownload === slot) this.#inFlightDownload = null;
  }
  #release(e: Entry) { if (e.evicted && e.users === 0) e.detector.then((d) => d.free(), () => {}); }
}

const fileIds = new WeakMap<Blob, number>();
let nextFileId = 0;
const fileId = (f: Blob) => { let id = fileIds.get(f); if (id === undefined) fileIds.set(f, (id = ++nextFileId)); return id; };

type DecodeCanvas = { canvas: OffscreenCanvas | HTMLCanvasElement; ctx: OffscreenCanvasRenderingContext2D | CanvasRenderingContext2D };
let decodeCanvas: DecodeCanvas | null = null;

function createDecodeCanvas(w: number, h: number): DecodeCanvas {
  const tryCtx = (canvas: OffscreenCanvas | HTMLCanvasElement) => {
    const ctx = canvas.getContext('2d', { willReadFrequently: true });
    return ctx ? ({ canvas, ctx } as DecodeCanvas) : null;
  };
  if (typeof OffscreenCanvas !== 'undefined') try { const c = tryCtx(new OffscreenCanvas(w, h)); if (c) return c; } catch { /* fall through */ }
  if (typeof document !== 'undefined') { const c = tryCtx(Object.assign(document.createElement('canvas'), { width: w, height: h })); if (c) return c; }
  throw new Error('This browser cannot read image pixels (no 2D canvas).');
}

export function resetDecodeCanvas() { if (decodeCanvas) (decodeCanvas.canvas.width = decodeCanvas.canvas.height = 0, decodeCanvas = null); }

export async function toImageData(blob: Blob): Promise<ImageData> {
  const bmp = await createImageBitmap(blob);
  try {
    const { width: w, height: h } = bmp;
    if (!decodeCanvas) decodeCanvas = createDecodeCanvas(w, h);
    else if (decodeCanvas.canvas.width !== w || decodeCanvas.canvas.height !== h) (decodeCanvas.canvas.width = w, decodeCanvas.canvas.height = h);
    else decodeCanvas.ctx.clearRect(0, 0, w, h);
    decodeCanvas.ctx.drawImage(bmp, 0, 0);
    return decodeCanvas.ctx.getImageData(0, 0, w, h);
  } finally { bmp.close(); }
}
