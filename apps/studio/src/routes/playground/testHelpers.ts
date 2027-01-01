// Shared test helpers, fixture builders, and DOM/media/WASM mocks for Playground tests (built on routeTestHarness).
import { flush as flushSync, signal } from 'fw';
import { createComponent } from 'fw/internal';
import { vi } from 'vitest';
import type { Rendered } from '../../../framework/testing';
import type { Api } from '$lib/api/client';
import { hub } from '$lib/api/index';
import { MockApi, type Scenario } from '$lib/api/mock';
import type { Model, PredictBox, Prediction } from '$lib/api/types';
import {
  BrowserEngine, resetWasmProbe, type DetectorInfo, type FoloTrackConfig, type FoloTrackedBox,
  type FoloTrackInputBox, type FoloTrackOptions, type Tracker, type WasmDetectOptions, type WasmModule,
} from '$lib/inference/browser';
import Playground from '../Playground';
import {
  captureDownloads, clearToasts, click, deferred, mountRoot, mountView as baseMountView, onTeardown, openRoute, saveRouteState, selectFiles,
  setViewportWidth, stubClipboard, stubDescriptor, teardownRoute, textOf, until,
} from '../routeTestHarness.testing';
import type { Det, SinglePredictInput, Source } from './predict';
import { consumeThresholdHandoff, session, URL_DELAY_MS } from './session';
import type { BatchItem, UseBatchSessionInput } from './useBatchSession';
import type { CompareControllerInput } from './useCompare';
import type { MediaMode, MediaSession } from './media';
import type { UseTrackingInput } from './tracking';

export { clearToasts, click, deferred as makeDeferred, onTeardown as onTestCleanup, selectFiles, setViewportWidth, stubClipboard as mockClipboard, textOf, until };

export const PNG_1X1 = 'data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNk+M9QDwADhgGAWjR9awAAAABJRU5ErkJggg==';
export const PNG_HEAD = new Uint8Array([0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a, 0, 0, 0, 0]);
const DEFAULT_TIMING = { preprocess_ms: 1, inference_ms: 4, postprocess_ms: 1, total_ms: 6 };
const renderPlayground = () => createComponent(Playground, {});

export function cleanupPlayground(): void {
  try { session.set(null); consumeThresholdHandoff(null); resetWasmProbe(); }
  finally { try { teardownRoute(); } finally { hub.features = null; hub.serverMock = null; } }
}

export const sleep = (ms = 20) => new Promise<void>((r) => setTimeout(r, ms));
export const waitUrlSettled = async () => { await sleep(URL_DELAY_MS + 100); flushSync(); };
export const q = <T extends Element = HTMLElement>(root: ParentNode, sel: string) => root.querySelector<T>(sel)!;
export const qa = <T extends Element = HTMLElement>(root: ParentNode, sel: string) => [...root.querySelectorAll<T>(sel)];
export const findBtn = (root: ParentNode, match: string | RegExp, selector = 'button'): HTMLButtonElement | undefined =>
  qa<HTMLButtonElement>(root, selector).find((b) => { const t = b.textContent?.trim() ?? ''; return typeof match === 'string' ? t.includes(match) : match.test(t); });
export function btn(root: ParentNode, match: string | RegExp, selector = 'button'): HTMLButtonElement {
  const el = findBtn(root, match, selector);
  if (!el) throw new Error(`Button matching ${String(match)} not found (${selector})`);
  return el;
}
export function setInput(el: HTMLInputElement | HTMLTextAreaElement | HTMLSelectElement, value: string, event: 'input' | 'change' = 'input'): void {
  el.value = value; el.dispatchEvent(new Event(event, { bubbles: true })); flushSync();
}
export const clickTab = (root: ParentNode, name: string) => click(btn(root, name, '[role="tab"]'));
export async function chooseRunOn(root: ParentNode, label: string): Promise<void> {
  const g = await until(() => root.querySelector('[role="radiogroup"][aria-label="Run the model on"]'), 'Run on');
  click(await until(() => { const el = findBtn(g, new RegExp(`^${label}$`)); return el && !el.disabled ? el : null; }, `Run on ${label}`));
}
export async function firstDatasetImages(api: MockApi, limit = 3) {
  const ds = (await api.datasets())[0]!;
  return { ds, images: (await api.datasetImages(ds.id, { split: 'val', limit })).images };
}

export const makeBox = (cls: number, name: string, score: number, x1 = 10, y1 = 10, x2 = 50, y2 = 50, extra?: Partial<PredictBox>): PredictBox =>
  ({ class: cls, name, score, x1, y1, x2, y2, ...extra });
export const makePred = (boxes: PredictBox[] = [], over: Partial<Prediction> = {}): Prediction =>
  ({ model_id: 'm1', image: { width: 640, height: 480 }, boxes, timing: { ...DEFAULT_TIMING }, device: 'gpu:0', ...over });
/** Balanced COCO o2m prediction with the engine's own suppression settings. */
export const balancedPrediction = (boxes: PredictBox[] = []) => makePred(boxes, { effective: {
  preset: 'balanced', task: 'predict', imgsz: 640, rect: true, conf: 0.01, iou: 0.78, max_det: 1000,
  multi_label: false, head: 'o2m', fusion: 'sebf', fusion_iou: 0.75, score: 'dfl-rank', nms_kind: 'standard',
  iou_alpha: 0.5, refine_edges: false, checkpoint_profile: 'coco_o2m',
} });
export const makeDenseBoxes = (n: number, { start = 0.99, step = 0.0005, min = 0.02, spread = true, name = 'circle' } = {}): PredictBox[] =>
  Array.from({ length: n }, (_, i) => ({
    class: 0, name, score: Number(Math.max(min, start - i * step).toFixed(4)),
    x1: spread ? (i % 20) * 15 : 10, y1: spread ? Math.floor(i / 20) * 10 : 10,
    x2: spread ? (i % 20) * 15 + 10 : 40, y2: spread ? Math.floor(i / 20) * 10 + 8 : 40,
  }));
export const makeImageFile = (name: string, type = 'image/png'): File => new File([PNG_HEAD, new TextEncoder().encode(name)], name, { type });
export const makeFileSource = (name = 'a.png', over: Partial<Extract<Source, { kind: 'file' }>> = {}): Extract<Source, { kind: 'file' }> =>
  ({ kind: 'file', file: new Blob([new Uint8Array(4)]), name, url: `blob:${name}`, width: 100, height: 100, ...over });
export const makeBatchItem = (over: Partial<BatchItem> = {}): BatchItem =>
  ({ id: 'batch_1', file: new Blob(['img'], { type: 'image/png' }), name: 'frame-01.png', url: 'blob:frame-01', width: 640, height: 480, pred: null, predKey: null, status: 'idle', error: null, ...over });
export const makeModel = (id: string, arch: string, classes: string[], extra: Partial<Model> = {}): Model =>
  ({ id, name: id, arch, classes, head: 'o2m', ...extra }) as unknown as Model;
export const makeDetectorInfo = (over: Partial<DetectorInfo> = {}): DetectorInfo =>
  ({ backend: 'cpu', device: 'cpu', adapter: null, fallback: null, precision: 'f32', precisionFallback: null, arch: 'folo2-n', imgsz: 640, classes: ['circle'], ...over });

export interface AbortableCall { model: string; maxDet: number | undefined; signal: AbortSignal | undefined; resolve: (p: Prediction) => void; reject: (e: unknown) => void }
export function makeAbortablePredict() {
  const calls: AbortableCall[] = [], signals: AbortSignal[] = [];
  const predictSpy = vi.fn<Api['predict']>((_input, opts, sig) => {
    if (sig) signals.push(sig);
    return new Promise<Prediction>((resolve, reject) => {
      if (sig?.aborted) return reject(new DOMException('Aborted', 'AbortError'));
      sig?.addEventListener('abort', () => reject(new DOMException('Aborted', 'AbortError')), { once: true });
      calls.push({ model: opts.model_id, maxDet: opts.max_det, signal: sig, resolve, reject });
    });
  });
  return { predictSpy, calls, signals };
}

export interface MountOpts {
  scenario?: Scenario; path?: string; mode?: 'mock' | 'live'; features?: string[] | null; serverMock?: boolean | null;
  imageUrl?: MockApi['imageUrl']; predict?: Api['predict']; api?: MockApi; syncHistory?: boolean;
}
/** Leave system features untouched for probes that read the full mock response. */
export function makeLiveApi(features?: string[]): MockApi {
  vi.stubGlobal('fetch', vi.fn(async () => new Response(null, { status: 404 })));
  const api = new MockApi('normal', 0);
  Object.defineProperty(api, 'mock', { value: false });
  if (!features) return api;
  api.imageUrl = async () => 'data:,';
  const origSystem = api.system.bind(api);
  api.system = async () => ({ ...(await origSystem()), features });
  return api;
}

// Keep the harness unmount so explicit disposal also removes the host and cancels deferred cleanup.
const asView = ({ target, unmount }: ReturnType<typeof baseMountView>): Rendered => ({ container: target, unmount });
export const mountView = (renderFn: () => JSX.Element) => asView(baseMountView(renderFn));

/** Run a controller in the same teardown scope as mounted views. */
export function mountController<T>(setup: () => T): T {
  let controller!: T;
  mountRoot(() => { controller = setup(); });
  return controller;
}

export function mountPlaygroundView(renderOrOpts: (() => JSX.Element) | MountOpts = {}, maybeOpts?: MountOpts) {
  const [renderFn, opts] = typeof renderOrOpts === 'function' ? [renderOrOpts, maybeOpts ?? {}] : [renderPlayground, renderOrOpts];
  saveRouteState();
  const api = opts.api ?? (opts.mode === 'live' && opts.features ? makeLiveApi(opts.features) : new MockApi(opts.scenario ?? 'normal', 0));
  if (!opts.api) api.imageUrl = opts.imageUrl ?? (async () => PNG_1X1);
  if (opts.predict) api.predict = opts.predict;
  const predictSpy = vi.spyOn(api, 'predict');
  if (opts.serverMock !== undefined) hub.serverMock = opts.serverMock;
  const mounted = openRoute(opts.path ?? '#/playground?model=m_hard_s', renderFn, {
    api, mode: opts.mode, features: opts.features, syncHistory: opts.syncHistory ?? false, replace: false, flush: false,
  });
  return { target: mounted.target, api, view: asView(mounted), predictSpy };
}

export async function openPlaygroundSample(renderOrOpts: (() => JSX.Element) | (MountOpts & { waitForRows?: boolean }) = {}, maybeOpts?: MountOpts & { waitForRows?: boolean }) {
  const [renderFn, opts] = typeof renderOrOpts === 'function' ? [renderOrOpts, maybeOpts ?? {}] : [renderPlayground, renderOrOpts];
  const res = mountPlaygroundView(renderFn, opts);
  (await until(() => res.target.querySelector<HTMLButtonElement>('button.sample'), 'a sample image')).click();
  if (opts.waitForRows !== false) await until(() => res.target.querySelector('#pg-panel tbody tr'), 'the detections');
  return res;
}

export function mockDownloads(prefix = 'blob:dl-') {
  const dl = captureDownloads(prefix, { start: 1 });
  return {
    get blobs() { return dl.raw.map((r) => r.blob); }, downloads: dl.raw, createdUrls: dl.createdUrls, revokedUrls: dl.revokedUrls,
    createUrl: dl.createSpy, revokeUrl: dl.revokeSpy, clickSpy: dl.clickSpy,
  };
}

export function mockCanvas2d(opts: { onToBlob?: (cb: BlobCallback) => void; stubPrototype?: boolean } = {}) {
  const texts: string[] = [], lines: number[][] = [], drawImageCalls: Array<[number, number, number, number]> = [], calls: string[] = [];
  const rec = (name: string) => vi.fn(() => calls.push(name));
  const ctx = {
    save: rec('save'), restore: rec('restore'), beginPath: rec('beginPath'), rect: rec('rect'), clip: rec('clip'),
    strokeRect: rec('strokeRect'), fillRect: rec('fillRect'), setLineDash: rec('setLineDash'),
    moveTo: vi.fn(), stroke: vi.fn(), arc: vi.fn(), fill: vi.fn(), roundRect: vi.fn(),
    lineTo: vi.fn((x: number, y: number) => lines.push([x, y])),
    drawImage: vi.fn((_img: unknown, dx: number, dy: number, dw: number, dh: number) => drawImageCalls.push([dx, dy, dw, dh])),
    measureText: vi.fn((t: string) => ({ width: t.length * 7 })),
    fillText: vi.fn((text: string) => (texts.push(text), calls.push(`fillText:${text}`))),
    font: '', textBaseline: 'middle', lineWidth: 1, lineCap: 'butt', lineJoin: 'miter', strokeStyle: '', fillStyle: '', globalAlpha: 1,
  } as unknown as CanvasRenderingContext2D;
  if (opts.stubPrototype !== false) {
    vi.spyOn(HTMLCanvasElement.prototype, 'getContext').mockReturnValue(ctx);
    vi.spyOn(HTMLCanvasElement.prototype, 'toBlob').mockImplementation((cb) => (opts.onToBlob ? opts.onToBlob(cb) : cb(new Blob(['jpg'], { type: 'image/jpeg' }))));
  }
  return { ctx, texts, lines, drawImageCalls, calls };
}

export function mockVideoMedia(opts: { onToBlob?: (cb: BlobCallback) => void } = {}) {
  let seq = 0;
  const createUrlSpy = vi.spyOn(URL, 'createObjectURL').mockImplementation(() => `blob:mock-media-${++seq}`);
  const revokeSpy = vi.spyOn(URL, 'revokeObjectURL').mockImplementation(() => {});
  const canvas = mockCanvas2d({ onToBlob: opts.onToBlob });
  vi.spyOn(HTMLMediaElement.prototype, 'pause').mockImplementation(() => {});
  vi.spyOn(HTMLMediaElement.prototype, 'load').mockImplementation(() => {});
  return { createUrlSpy, revokeSpy, ...canvas };
}

export function mockWebcam(opts: { getUserMedia?: () => Promise<MediaStream>; play?: () => Promise<void>; withCanvas?: boolean } = {}) {
  const stopTrack = vi.fn();
  const fakeStream = { getTracks: () => [{ stop: stopTrack, addEventListener: vi.fn(), removeEventListener: vi.fn() }] } as unknown as MediaStream;
  let assignedSrc: MediaProvider | null = null;
  stubDescriptor(HTMLMediaElement.prototype, 'srcObject', { get: () => assignedSrc, set: (v: MediaProvider | null) => (assignedSrc = v) });
  stubDescriptor(navigator, 'mediaDevices', { value: { getUserMedia: vi.fn(opts.getUserMedia ?? (async () => fakeStream)) }, writable: true });
  const playSpy = vi.spyOn(HTMLMediaElement.prototype, 'play').mockImplementation(opts.play ?? (async () => undefined));
  const pauseSpy = vi.spyOn(HTMLMediaElement.prototype, 'pause').mockImplementation(() => {});
  if (opts.withCanvas) mockVideoMedia();
  return { stopTrack, fakeStream, getAssignedSrc: () => assignedSrc, playSpy, pauseSpy };
}

export function setupVideoElement(video: HTMLVideoElement, opts: { width?: number; height?: number; duration?: number; readyState?: number } = {}) {
  let currentTime = 0;
  const def = (k: string, value: unknown) => Object.defineProperty(video, k, { configurable: true, value });
  def('videoWidth', opts.width ?? 320); def('videoHeight', opts.height ?? 180);
  if (opts.duration !== undefined) def('duration', opts.duration);
  def('readyState', opts.readyState ?? 4);
  Object.defineProperty(video, 'currentTime', { configurable: true, get: () => currentTime, set: (v: number) => (currentTime = v) });
  return { getTime: () => currentTime, setTime: (v: number) => (currentTime = v), fire: (ev: string) => video.dispatchEvent(new Event(ev)) };
}

/** Video handoff uses CPU predictions for both the Playground decoder and the synthetic court scan. */
export function videoPrediction(model_id: string, boxes: PredictBox[], width = 800, height = 450): Prediction {
  return makePred(boxes, {
    model_id, image: { width, height }, device: 'cpu',
    timing: { preprocess_ms: 1, inference_ms: 2, postprocess_ms: 1, total_ms: 4 },
  });
}

/** Select the clip and deliver metadata and data events to the mounted decoder. */
export async function loadLocalVideo(target: HTMLElement, file: File, videoOpts: { width?: number; height?: number; duration?: number } = {}) {
  const videoInput = await until(() => qa<HTMLInputElement>(target, 'input[type="file"]').find((i) => i.accept.startsWith('video/mp4')), 'Playground video file input');
  selectFiles(videoInput, [file]);
  const bar = await until(() => target.querySelector<HTMLElement>('[data-media-bar="video"]'), 'MediaBar video bar');
  const decoder = q<HTMLVideoElement>(target, 'video.media-decoder'), vid = setupVideoElement(decoder, { duration: 5, ...videoOpts });
  vid.fire('loadedmetadata'); vid.fire('loadeddata');
  return { bar, decoder, videoInput, vid };
}

/** Load a local video in Playground and return the media controls after the decoder reports its first frame. */
export async function openPlaygroundVideo(api: MockApi, file: File, path = '/playground') {
  mockVideoMedia();
  api.imageUrl = async () => 'data:,';
  api.predict = async (_, opts) => videoPrediction(opts.model_id, [], 320, 180);
  const { target } = openRoute(path, renderPlayground, { api });
  const { bar } = await loadLocalVideo(target, file, { duration: 8 });
  flushSync();
  return bar;
}

interface FakeTrackerSpy { created: FoloTrackOptions[]; updates: FoloTrackInputBox[][]; skips: number[]; resets: number; frees: number }
interface FakeWasmOpts {
  withTracker?: boolean; countsSkipped?: boolean; trackerMode?: 'byte' | 'passthrough'; loadError?: Error;
  info?: (args: { backend: 'cpu' | 'webgpu'; modelId: string; precision?: string }) => DetectorInfo;
  detect?: (args: { backend: 'cpu' | 'webgpu'; modelId: string; opts?: WasmDetectOptions }) => Prediction;
  detectTiled?: (args: { backend: 'cpu' | 'webgpu'; modelId: string; opts?: WasmDetectOptions }) => Prediction;
}

export function makeFakeWasm(opts: FakeWasmOpts = {}) {
  const spy: FakeTrackerSpy = { created: [], updates: [], skips: [], resets: 0, frees: 0 }, detectOpts: (WasmDetectOptions | undefined)[] = [];
  let tiledRuns = 0, nextId = 1;
  const mode = opts.trackerMode ?? 'byte';
  const mod: WasmModule = {
    default: async () => {},
    FoloDetector: {
      load: async (_bytes, { backend, modelId, precision }) => {
        if (opts.loadError) throw opts.loadError;
        const emptyPred = () => makePred([], { model_id: modelId, image: { width: 1, height: 1 }, device: backend === 'webgpu' ? 'gpu:0' : 'cpu', backend });
        return {
          backend,
          info: () => (opts.info ? opts.info({ backend, modelId, precision }) : makeDetectorInfo({ backend, device: backend === 'webgpu' ? 'gpu:0' : 'cpu', precision: 'int8', modelId })),
          detect: async (_img, _w, _h, dOpts) => (detectOpts.push(dOpts), opts.detect ? opts.detect({ backend, modelId, opts: dOpts }) : emptyPred()),
          ...(opts.detectTiled ? { detectTiled: async (_img, _w, _h, dOpts) => (tiledRuns++, opts.detectTiled!({ backend, modelId, opts: dOpts })), detectTta: async (_img, _w, _h, dOpts) => (opts.detect ? opts.detect({ backend, modelId, opts: dOpts }) : emptyPred()) } : {}),
          free: () => {},
        };
      },
    },
    ...(opts.withTracker ? {
      FoloTracker: class FakeFoloTracker implements Tracker {
        #opts: FoloTrackOptions; #ids = new Map<number, number>(); #frameId = 0;
        constructor(tOpts: FoloTrackOptions = {}) { this.#opts = tOpts; spy.created.push({ ...tOpts }); }
        update(boxes: readonly FoloTrackInputBox[]): FoloTrackedBox[] {
          this.#frameId++; spy.updates.push([...boxes]);
          if (mode === 'passthrough') return boxes.map((b, i) => ({ ...b, name: b.name ?? String(b.class), track_id: i + 1, age: 1, hits: 1, state: 'tracked' }));
          const high = this.#opts.highThresh ?? 0.5, out: FoloTrackedBox[] = [];
          for (const b of boxes) {
            if (b.score < high) continue;
            let id = this.#ids.get(b.class);
            if (!id) this.#ids.set(b.class, (id = nextId++));
            out.push({ ...b, track_id: id, age: this.#frameId, hits: this.#frameId, state: 'tracked', name: b.name ?? `class${b.class}` });
          }
          return out.sort((a, b) => a.track_id - b.track_id);
        }
        skipFrames(frames: number): void { spy.skips.push(frames); }
        reset(): void { spy.resets++; this.#ids.clear(); this.#frameId = 0; nextId = 1; }
        config(): FoloTrackConfig { return { highThresh: this.#opts.highThresh ?? 0.5, lowThresh: this.#opts.lowThresh ?? 0.1, newTrackThresh: this.#opts.newTrackThresh ?? 0.6, matchIou: 0.2, secondMatchIou: 0.5, tentativeMatchIou: 0.3, trackBuffer: this.#opts.trackBuffer ?? 30, minHits: 1, classAware: true }; }
        info() { return { frameId: this.#frameId, activeTracks: this.#ids.size, lostTracks: 0, config: this.config() }; }
        free(): void { spy.frees++; }
      },
    } : {}),
  };
  if (opts.countsSkipped === false) delete mod.FoloTracker?.prototype?.skipFrames;
  const makeEngine = () => {
    const engine = new BrowserEngine(async () => mod, async () => ({ data: new Uint8ClampedArray(4), width: 1, height: 1 }) as ImageData);
    onTeardown(() => engine.dispose());
    return engine;
  };
  return { mod, spy, detectOpts, getTiledRuns: () => tiledRuns, makeEngine };
}

/** Fresh file, display state and idle engine shared by the ImagePanel mounts. */
export const makeImagePanelProps = () => ({
  notice: null, badFile: null, model: null, chooseWeights: () => {}, browse: () => {},
  error: null, oom: false, browserOff: null, smaller: null, localBackend: 'cpu' as const, chooseModel: () => {},
  ondragover: () => {}, ondragleave: () => {}, ondrop: () => {},
  source: { kind: 'file' as const, file: new File([], 'a.jpg'), name: 'a.jpg', url: 'blob:a', width: 100, height: 100 },
  onSeg: () => {}, runOnNote: null, sourceName: 'a.jpg', shortName: 'a.jpg', dims: { width: 100, height: 100 },
  clear: () => {}, dragging: false, samples: undefined, setSource: () => {}, src: 'blob:a',
  kept: [], truthBoxes: [], classes: [], labels: true, scores: true, only: null, activeIdx: null, selectedIdx: null,
  pickFromImage: () => {}, predicting: false, engine: { phase: 'idle' } as unknown as BrowserEngine,
  rail: false, rows: [], hidden: new Set<number>(), weightsMissing: false,
});

export const makeCompareInput = (over: Partial<CompareControllerInput> & { engine: BrowserEngine }): CompareControllerInput => ({
  ranked: () => [], choices: () => [], modelA: () => null, modelAId: () => 'm_a', chooseModelA: () => {},
  runOnA: signal<'server' | 'webgpu' | 'cpu'>('server'), predA: signal<Prediction | null>(null), predSourceKeyA: signal<string | null>(null),
  hoverA: signal<Det | null>(null), pickedA: signal<Det | null>(null), resultA: () => null, rowsA: () => [], o2oA: () => false,
  source: signal<Source | null>(null), conf: signal(0.25), iou: signal(0.7), maxDet: signal(300), hidden: signal(new Set<number>()),
  classesA: () => ['circle'], browserOff: () => null, localWeights: signal(new Map<string, File>()), dropLocalB: () => {},
  badFileB: signal<{ name: string; why: string | null } | null>(null), ...over,
});
export const makeTrackingInput = (over: Partial<UseTrackingInput> & { engine: BrowserEngine }): UseTrackingInput => ({
  browserOff: () => null, mediaMode: () => 'video', mediaKey: () => 'video:1', modelId: () => 'm1',
  classes: () => ['circle'], pred: () => null, conf: () => 0.25, iou: () => 0.45, maxDet: () => 300, o2o: () => false, ...over,
});
export const makeSinglePredictInput = (over: Partial<SinglePredictInput> & { engine: BrowserEngine }): SinglePredictInput => ({
  modelId: () => 'm1', source: signal<Source | null>(makeFileSource('a.png', { width: 10, height: 10 })),
  runOn: signal<'server' | 'webgpu' | 'cpu'>('cpu'), localWeights: signal(new Map<string, File>()),
  retryTick: signal(0), restored: () => false, consumeReuse: () => false, pred: signal<Prediction | null>(null),
  predSourceKey: signal<string | null>(null), predicting: signal(false), error: signal<unknown>(null), weightsMissing: signal(false),
  hidden: signal(new Set<number>()), hover: signal<Det | null>(null), picked: signal<Det | null>(null), conf: signal(0.25),
  perClassConf: signal({}), dropLocal: () => {}, ...over,
});
export const makeBatchSessionInput = (over: Partial<UseBatchSessionInput> & { engine: BrowserEngine }): UseBatchSessionInput => ({
  model: () => makeModel('m1', 'folo-n', ['circle']), modelId: () => 'm1', runOn: signal<'server' | 'webgpu' | 'cpu'>('server'),
  localWeights: signal(new Map<string, File>()), compare: signal(false), o2o: () => false, conf: signal(0.25), iou: signal(0.7), maxDet: signal(300),
  hidden: signal(new Set<number>()), classes: () => ['circle'], source: signal<Source | null>(null), pred: signal<Prediction | null>(null),
  predSourceKey: signal<string | null>(null), predicting: signal(false), error: signal<unknown>(null), weightsMissing: signal(false),
  hover: signal<Det | null>(null), picked: signal<Det | null>(null), choose: () => () => true, cancelSinglePredict: () => {},
  onSingleFile: () => {}, onActivateFrame: () => {}, onEnterBatch: () => {}, dropLocal: () => {}, ...over,
});
export const makeFakeMediaSession = (over: Record<string, unknown> = {}): MediaSession => ({
  mode: signal<MediaMode>('video'), videoUrl: signal<string | null>('blob:v'), videoReady: signal(true), seeking: signal(false),
  playing: signal(false), currentTime: signal(0.033), duration: signal(5), frameStep: signal(1 / 30), autoDetect: signal(true),
  speed: signal(1), frameSynced: signal(true), videoErr: signal<string | null>(null), camActive: signal(false), camStarting: signal(false),
  camPaused: signal(false), camErr: signal<string | null>(null), fps: signal(0), latencyMs: signal(0),
  togglePlay: vi.fn(), stepFrame: vi.fn(), seekTo: vi.fn(), setSpeed: vi.fn(), detectCurrentFrame: vi.fn(async () => true),
  closeVideo: vi.fn(), toggleCamPause: vi.fn(), stopWebcam: vi.fn(), ...over,
}) as unknown as MediaSession;
