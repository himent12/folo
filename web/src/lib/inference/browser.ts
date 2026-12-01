// Running FOLO models in this browser via folo-wasm (crates/folo-wasm, docs/WASM.md) on WebGPU or wasm CPU.
import { ApiError } from '$lib/api/client';
import type { Prediction, SystemInfo } from '$lib/api/types';
import { signal } from 'fw';
import {
  inferenceMetaOf,
  normalizeBrowserPrecision,
  toWasmDetectOptions,
  toWasmTileOptions,
  toWasmTtaOptions,
  type BaseDetectOptions,
  type BrowserPrecision,
  type InferenceConfig,
  type WasmDetectOptions,
  type WasmPrecision,
  type WasmTileDetectOptions,
  type WasmTtaDetectOptions,
} from './options';

export * from './options';

export type Backend = 'webgpu' | 'cpu';

/** Whether the loaded folo-wasm build exposes SAHI (`detectTiled`), TTA (`detectTta`), and ByteTrack (`FoloTracker`). `null` until loaded. */
export interface BrowserCapabilities {
  tiled: boolean | null;
  tta: boolean | null;
  tracker: boolean | null;
}

/** `detector.info()` (crates/folo-wasm/src/lib.rs, docs/WASM.md). */
export interface DetectorInfo {
  backend: Backend;
  device: string;
  adapter: string | null;
  fallback: string | null;
  arch: string;
  imgsz: number;
  classes: string[];
  family?: 'folo' | 'folo2';
  headMode?: 'o2m' | 'o2o';
  hasO2o?: boolean;
  hasIouHead?: boolean;
  precision?: WasmPrecision;
  precisionFallback?: string | null;
  simd128?: boolean;
  threads?: number;
  modelId?: string;
}

/** Resolved ByteTrack configuration returned by `tracker.config()`. */
export interface FoloTrackConfig {
  highThresh: number;
  lowThresh: number;
  newTrackThresh: number;
  matchIou: number;
  secondMatchIou: number;
  tentativeMatchIou: number;
  trackBuffer: number;
  minHits: number;
  classAware: boolean;
}

/** Options accepted by `new FoloTracker(options)` (crates/folo-wasm/src/tracker/mod.rs). */
export interface FoloTrackOptions extends Partial<FoloTrackConfig> {
  classes?: string[];
}

/** Detection input shape accepted by `tracker.update(boxes)`. */
export interface FoloTrackInputBox {
  class: number;
  name?: string;
  score: number;
  x1: number;
  y1: number;
  x2: number;
  y2: number;
}

/** Confirmed active tracked detection returned by `tracker.update(boxes)`. */
export interface FoloTrackedBox extends Omit<FoloTrackInputBox, 'name'> {
  track_id: number;
  age: number;
  hits: number;
  state: 'tracked';
  name: string;
}

/** Live counters and config returned by `tracker.info()`. */
export interface FoloTrackerInfo {
  frameId: number;
  activeTracks: number;
  lostTracks: number;
  config: FoloTrackConfig;
}

/** Stateful ByteTrack multi-object tracker exposed by `folo-wasm`. */
export interface Tracker {
  update(boxes: readonly FoloTrackInputBox[]): FoloTrackedBox[];
  reset(): void;
  config(): FoloTrackConfig;
  info(): FoloTrackerInfo;
  free(): void;
}

export interface FoloTrackerConstructor {
  new (options?: FoloTrackOptions): Tracker;
}

/** Concise status badge text summarizing a loaded browser detector (including `folo2` family & head metadata). */
export function detectorInfoBadge(info: DetectorInfo | null | undefined): string | null {
  if (!info) return null;
  const parts: string[] = [];
  if (info.arch) parts.push(info.arch);
  if (info.family === 'folo2' || info.arch.startsWith('folo2-')) parts.push('FOLO v2');
  if (info.headMode === 'o2o' || info.headMode === 'o2m') parts.push(info.headMode);
  if (info.hasIouHead) parts.push('IoU head');
  if (info.precision === 'int8') parts.push('INT8');
  else if (info.precision === 'f16') parts.push('f16');
  return parts.length ? parts.join(' · ') : null;
}

export interface Detector {
  readonly backend: Backend;
  info(): DetectorInfo;
  detect(image: ImageData, width?: number, height?: number, options?: WasmDetectOptions): Promise<Prediction>;
  detectTiled?(image: ImageData, width?: number, height?: number, options?: WasmTileDetectOptions): Promise<Prediction>;
  detectTta?(image: ImageData, width?: number, height?: number, options?: WasmTtaDetectOptions): Promise<Prediction>;
  free(): void;
}

export interface WasmModule {
  default(): Promise<unknown>;
  FoloDetector: {
    load(bytes: Uint8Array, options: { backend: Backend; modelId: string; precision?: WasmPrecision }): Promise<Detector>;
    prototype?: Partial<Pick<Detector, 'detectTiled' | 'detectTta'>>;
  };
  FoloTracker?: FoloTrackerConstructor;
}

const BUILD_WASM_HINT = 'scripts/build-wasm.sh (or scripts\\build-wasm.ps1)';
let wasm: Promise<WasmModule> | null = null;

function loadWasm(): Promise<WasmModule> {
  if (!wasm) {
    const p = (async () => {
      let m: WasmModule;
      try {
        m = (await import(/* @vite-ignore */ `${import.meta.env.BASE_URL}folo-wasm/folo_wasm.js`)) as WasmModule;
      } catch {
        throw new ApiError(0, 'wasm_not_built', NO_WASM, `Run ${BUILD_WASM_HINT} before building or serving Studio.`);
      }
      await m.default();
      return m;
    })();
    wasm = p;
    p.catch(() => { if (wasm === p) wasm = null; });
  }
  return wasm;
}

/** Whether a same-origin server's `features` list confirms folo-wasm is bundled (null when another origin, dev, or older server). */
export function wasmFromFeatures(features: readonly string[] | null | undefined, servedHere = false): boolean | null {
  if (!servedHere || !features) return null;
  if (features.includes('web_wasm')) return true;
  return features.includes('run_cli') ? false : null;
}

/** Same as `wasmFromFeatures`, reading `system.features`. */
export const wasmFromSystem = (system: SystemInfo | null | undefined, servedHere = false): boolean | null =>
  wasmFromFeatures(system?.features, servedHere);

/** Whether `serverUrl` serves this page (same origin in a built Studio, not Vite dev). */
export function servedBy(serverUrl: string, origin = typeof location === 'undefined' ? '' : location.origin, dev = import.meta.env.DEV): boolean {
  if (dev || !origin) return false;
  try { return new URL(serverUrl || origin, origin).origin === origin; } catch { return false; }
}

const WASM_FILES = [
  ['folo-wasm/folo_wasm.js', /javascript/],
  ['folo-wasm/folo_wasm_bg.wasm', /wasm/],
] as const;

let probe: Promise<boolean | null> | null = null;

/** HEAD-probes the bundled folo-wasm assets; caches confirmed `true`/`false` for the session, retries `null`. */
export function probeWasm(fetcher: typeof fetch = fetch): Promise<boolean | null> {
  if (probe) return probe;
  const p = Promise.all(
    WASM_FILES.map(([path, type]): Promise<boolean | null> =>
      fetcher(`${import.meta.env.BASE_URL}${path}`, { method: 'HEAD' }).then(
        (r) => (r.ok ? type.test(r.headers.get('content-type') ?? '') : r.status === 404 || r.status === 410 ? false : null),
        () => null,
      ),
    ),
  ).then((ok) => (ok.includes(false) ? false : ok.includes(null) ? null : true));
  probe = p;
  void p.then((v) => { if (v === null && probe === p) probe = null; });
  return p;
}

/** Forgets the probe's answer (tests). */
export function resetWasmProbe() { probe = null; }

/** Reason shown when the browser runtime is missing from this build. */
export const NO_WASM = 'This build of Studio does not include the in-browser runtime.';

/** Whether the browser exposes WebGPU at all. */
export const hasWebGpu = (): boolean => typeof navigator !== 'undefined' && 'gpu' in navigator;

export type Phase = 'idle' | 'runtime' | 'weights' | 'compile' | 'ready';

/** Waiting-state wording for each load phase. */
export const PHASE_TEXT: Record<Phase, string> = {
  idle: '',
  runtime: 'Starting the in-browser runtime…',
  weights: 'Downloading the model…',
  compile: 'Loading the model into the browser…',
  ready: 'Running in the browser…',
};

const KEEP = 2;
const detectorLoadErrors = new WeakSet<object>();

/** True when `e` was thrown while loading a detector's runtime/weights rather than during inference. */
export const isDetectorLoadError = (e: unknown): boolean => typeof e === 'object' && e !== null && detectorLoadErrors.has(e);

/** Module-wide prediction metadata so restored Playground sessions keep INT8/fallback info across remounts. */
const predMetaMap = new WeakMap<Prediction, { info: DetectorInfo; precision: BrowserPrecision }>();
const predInfoVersion = signal(0);

interface DetectorRequest {
  modelId: string;
  file: File | null;
  download: () => Promise<ArrayBuffer>;
  tag?: string | null;
  weightsFormat?: 'f16' | 'stored';
  backend: Backend;
  precision?: BrowserPrecision;
  signal?: AbortSignal;
}

interface PredictRequest extends DetectorRequest {
  image: () => Promise<Blob>;
  imageKey?: string;
  options: BaseDetectOptions;
  inference?: InferenceConfig;
}

const unsupportedWasm = (code: string, feature: string, method: string) =>
  new ApiError(501, code, `This browser runtime build does not support ${feature}.`, `Rebuild folo-wasm with ${BUILD_WASM_HINT} to enable ${method}.`);

export class BrowserEngine {
  #phase = signal<Phase>('idle');
  #info = signal<DetectorInfo | null>(null);
  #capabilities = signal<BrowserCapabilities>({ tiled: null, tta: null, tracker: null });
  #detectors = new Map<string, Entry>();
  #inFlightDownload: DownloadSlot | null = null;
  #lastImage: { key: string; data: ImageData } | null = null;
  #runtimeReady = false;
  #requestSeq = 0;

  /** What the engine is doing for the latest request. */
  get phase(): Phase { return this.#phase.get(); }
  set phase(v: Phase) { this.#phase.set(v); }
  /** The detector that ran the latest prediction. */
  get info(): DetectorInfo | null { return this.#info.get(); }
  set info(v: DetectorInfo | null) { this.#info.set(v); }
  /** SAHI (`detectTiled`), TTA (`detectTta`), and tracker support detected on the loaded folo-wasm build. */
  get capabilities(): BrowserCapabilities { return this.#capabilities.get(); }

  /** Returns the `DetectorInfo` captured when `pred` was produced in this browser, or `null`. */
  infoFor(pred: Prediction | null | undefined): DetectorInfo | null {
    void predInfoVersion.get();
    return pred ? (predMetaMap.get(pred)?.info ?? null) : null;
  }

  /** Returns the requested `BrowserPrecision` that produced `pred`, or `null`. */
  precisionFor(pred: Prediction | null | undefined): BrowserPrecision | null {
    void predInfoVersion.get();
    return pred ? (predMetaMap.get(pred)?.precision ?? null) : null;
  }

  /** Copies prediction-bound `DetectorInfo` & requested precision onto a candidate-upgraded copy of `from`. */
  copyPredictionInfo(from: Prediction | null | undefined, to: Prediction): void {
    const meta = from ? predMetaMap.get(from) : undefined;
    if (!meta) return;
    predMetaMap.set(to, meta);
    predInfoVersion.set((v) => v + 1);
  }

  /** `load` provides the folo-wasm module and `decode` an image's pixels (tests pass fakes). */
  constructor(
    readonly load: () => Promise<WasmModule> = loadWasm,
    readonly decode: (image: Blob) => Promise<ImageData> = toImageData,
  ) {}

  #setPhase(phase: Phase, seq: number, signal?: AbortSignal) {
    if (seq === this.#requestSeq && !signal?.aborted) this.phase = phase;
  }

  /** Releases cached decoded pixels and the reusable decode canvas backing surface. */
  clearImageCache() {
    this.#lastImage = null;
    resetDecodeCanvas();
  }

  /** Frees all cached detectors and releases temporary image, canvas, and download references. */
  dispose() {
    this.#requestSeq++;
    for (const e of this.#detectors.values()) {
      e.evicted = true;
      this.#release(e);
    }
    this.#detectors.clear();
    this.#lastImage = null;
    this.#inFlightDownload = null;
    resetDecodeCanvas();
  }

  /** Runs `modelId` on an image in the browser, caching loaded detectors and decoded pixels. */
  async predict(req: PredictRequest): Promise<Prediction> {
    const reqSeq = ++this.#requestSeq;
    const entry = this.#detector(req, reqSeq);
    entry.users++;
    const superseded = () => { if (req.signal?.aborted) throw new DOMException('Superseded', 'AbortError'); };
    try {
      let det: Detector;
      try {
        det = await entry.detector;
      } catch (err) {
        if (typeof err === 'object' && err !== null) detectorLoadErrors.add(err);
        throw err;
      }
      superseded();
      this.#setCapabilities({ tiled: typeof det.detectTiled === 'function', tta: typeof det.detectTta === 'function' });
      this.#setPhase('ready', reqSeq, req.signal);
      const pixels = await this.#pixels(req, superseded);
      superseded();
      const mode = req.inference?.mode ?? 'standard';
      let p: Prediction;
      if (mode === 'sahi' && req.inference) {
        if (typeof det.detectTiled !== 'function') throw unsupportedWasm('wasm_sahi_unsupported', 'SAHI tiled inference', 'detectTiled');
        p = await det.detectTiled(pixels, undefined, undefined, toWasmTileOptions(req.options, req.inference.tile));
      } else if (mode === 'tta' && req.inference) {
        if (typeof det.detectTta !== 'function') throw unsupportedWasm('wasm_tta_unsupported', 'Test-Time Augmentation', 'detectTta');
        p = await det.detectTta(pixels, undefined, undefined, toWasmTtaOptions(req.options, req.inference.tta));
      } else {
        p = await det.detect(pixels, undefined, undefined, toWasmDetectOptions(req.options));
      }
      superseded();
      const detInfo = det.info();
      if (reqSeq === this.#requestSeq) this.info = detInfo;
      const meta = inferenceMetaOf(req.inference);
      const out = meta ? { ...p, inference: meta } : { ...p };
      predMetaMap.set(out, { info: detInfo, precision: normalizeBrowserPrecision(req.precision) });
      predInfoVersion.set((v) => v + 1);
      return out;
    } finally {
      entry.users--;
      this.#release(entry);
    }
  }

  /** Instantiates a fresh `folo-wasm` `FoloTracker` (ByteTrack), or `null` on older WASM builds. */
  async createTracker(options?: FoloTrackOptions): Promise<Tracker | null> {
    const m = await this.load();
    this.#runtimeReady = true;
    this.#recordModuleCaps(m);
    return typeof m.FoloTracker === 'function' ? new m.FoloTracker(options) : null;
  }

  #setCapabilities(patch: Partial<BrowserCapabilities>) {
    const cur = this.#capabilities.peek();
    const next: BrowserCapabilities = { tiled: patch.tiled ?? cur.tiled, tta: patch.tta ?? cur.tta, tracker: patch.tracker ?? cur.tracker };
    if (cur.tiled !== next.tiled || cur.tta !== next.tta || cur.tracker !== next.tracker) this.#capabilities.set(next);
  }

  #recordModuleCaps(m: WasmModule) {
    const proto = m.FoloDetector?.prototype;
    this.#setCapabilities({
      ...(proto ? { tiled: typeof proto.detectTiled === 'function', tta: typeof proto.detectTta === 'function' } : {}),
      tracker: typeof m.FoloTracker === 'function',
    });
  }

  async #pixels(req: { image: () => Promise<Blob>; imageKey?: string }, superseded: () => void): Promise<ImageData> {
    let key = req.imageKey !== undefined ? `key:${req.imageKey}` : null;
    if (key && this.#lastImage?.key === key) return this.#lastImage.data;
    const blob = await req.image();
    superseded();
    key ??= `blob:${fileId(blob)}`;
    if (this.#lastImage?.key === key) return this.#lastImage.data;
    const data = await this.decode(blob);
    superseded();
    this.#lastImage = { key, data };
    return data;
  }

  #detector(req: DetectorRequest, reqSeq: number): Entry {
    const cacheable = !!req.file || !!req.tag;
    const prec = normalizeBrowserPrecision(req.precision);
    const fmt = req.weightsFormat ?? 'f16';
    const key = `${req.modelId}|${req.file ? `file#${fileId(req.file)}` : `server:${fmt}:${req.tag ?? ''}`}|${req.backend}|${prec}`;
    const hit = cacheable ? this.#detectors.get(key) : undefined;
    if (hit) {
      hit.latestSeq = reqSeq;
      hit.latestSignal = req.signal;
      if (hit.phase !== 'idle') this.#setPhase(hit.phase, reqSeq, req.signal);
      this.#detectors.delete(key);
      this.#detectors.set(key, hit);
      return hit;
    }
    const entry: Entry = { detector: null!, users: 0, evicted: !cacheable, phase: 'idle', latestSeq: reqSeq, latestSignal: req.signal };
    const setEntryPhase = (phase: Phase) => {
      entry.phase = phase;
      this.#setPhase(phase, entry.latestSeq, entry.latestSignal);
    };
    const detector = (async () => {
      if (!this.#runtimeReady) setEntryPhase('runtime');
      const m = await this.load();
      this.#runtimeReady = true;
      this.#recordModuleCaps(m);
      setEntryPhase('weights');
      const dl = req.file ? null : this.#acquireDownload(req);
      let bytes: Uint8Array | null = null;
      try {
        bytes = new Uint8Array(await (req.file ? req.file.arrayBuffer() : dl!.bytes));
        setEntryPhase('compile');
        const loading = m.FoloDetector.load(bytes, {
          backend: req.backend,
          modelId: req.modelId,
          ...(prec !== 'auto' ? { precision: prec } : {}),
        });
        bytes = null;
        const det = await loading;
        this.#setCapabilities({ tiled: typeof det.detectTiled === 'function', tta: typeof det.detectTta === 'function' });
        entry.phase = 'ready';
        return det;
      } finally {
        bytes = null;
        if (dl) this.#releaseDownload(dl);
      }
    })();
    entry.detector = detector;
    if (!cacheable) return entry;
    this.#detectors.set(key, entry);
    detector.catch(() => { if (this.#detectors.get(key) === entry) this.#detectors.delete(key); });
    while (this.#detectors.size > KEEP) {
      const [old, e] = this.#detectors.entries().next().value!;
      this.#detectors.delete(old);
      e.evicted = true;
      this.#release(e);
    }
    return entry;
  }

  #acquireDownload(req: Pick<DetectorRequest, 'modelId' | 'download' | 'tag' | 'weightsFormat'>): DownloadSlot {
    if (!req.tag) return { key: null, bytes: req.download(), readers: 1 };
    const key = `${req.modelId}|${req.weightsFormat ?? 'f16'}|${req.tag}`;
    if (this.#inFlightDownload?.key === key) {
      this.#inFlightDownload.readers++;
      return this.#inFlightDownload;
    }
    const bytes = req.download();
    const slot: DownloadSlot = { key, bytes, readers: 1 };
    this.#inFlightDownload = slot;
    bytes.catch(() => { if (this.#inFlightDownload === slot) this.#inFlightDownload = null; });
    return slot;
  }

  #releaseDownload(slot: DownloadSlot) {
    slot.readers = Math.max(0, slot.readers - 1);
    if (slot.readers === 0 && this.#inFlightDownload === slot) this.#inFlightDownload = null;
  }

  #release(e: Entry) {
    if (e.evicted && e.users === 0) e.detector.then((d) => d.free(), () => {});
  }
}

interface DownloadSlot { key: string | null; bytes: Promise<ArrayBuffer>; readers: number; }
interface Entry { detector: Promise<Detector>; users: number; evicted: boolean; phase: Phase; latestSeq: number; latestSignal?: AbortSignal; }

const fileIds = new WeakMap<Blob, number>();
let nextFileId = 0;
function fileId(f: Blob): number {
  let id = fileIds.get(f);
  if (id === undefined) fileIds.set(f, (id = ++nextFileId));
  return id;
}

type DecodeCanvas = { canvas: OffscreenCanvas | HTMLCanvasElement; ctx: OffscreenCanvasRenderingContext2D | CanvasRenderingContext2D };
let decodeCanvas: DecodeCanvas | null = null;

function createDecodeCanvas(width: number, height: number): DecodeCanvas {
  if (typeof OffscreenCanvas !== 'undefined') {
    try {
      const canvas = new OffscreenCanvas(width, height);
      const ctx = canvas.getContext('2d', { willReadFrequently: true });
      if (ctx) return { canvas, ctx };
    } catch { /* fall through */ }
  }
  if (typeof document !== 'undefined') {
    const canvas = document.createElement('canvas');
    canvas.width = width;
    canvas.height = height;
    const ctx = canvas.getContext('2d', { willReadFrequently: true });
    if (ctx) return { canvas, ctx };
  }
  throw new Error('This browser cannot read image pixels (no 2D canvas).');
}

function getDecodeCanvas(width: number, height: number): DecodeCanvas {
  if (!decodeCanvas) return (decodeCanvas = createDecodeCanvas(width, height));
  if (decodeCanvas.canvas.width !== width || decodeCanvas.canvas.height !== height) {
    decodeCanvas.canvas.width = width;
    decodeCanvas.canvas.height = height;
  } else decodeCanvas.ctx.clearRect(0, 0, width, height);
  return decodeCanvas;
}

/** Releases the reusable decode canvas (tests and cleanup). */
export function resetDecodeCanvas() {
  if (!decodeCanvas) return;
  decodeCanvas.canvas.width = 0;
  decodeCanvas.canvas.height = 0;
  decodeCanvas = null;
}

/** Decodes an image to RGBA pixels (EXIF orientation applied, as browsers display it). */
export async function toImageData(blob: Blob): Promise<ImageData> {
  const bmp = await createImageBitmap(blob);
  try {
    const { ctx } = getDecodeCanvas(bmp.width, bmp.height);
    ctx.drawImage(bmp, 0, 0);
    return ctx.getImageData(0, 0, bmp.width, bmp.height);
  } finally {
    bmp.close();
  }
}
