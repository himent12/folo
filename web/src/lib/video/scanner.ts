// Video active-learning scanner: decoupled frame sources, server/WASM detector adapters, bounded blob cache, and ByteTrack burst resets.
import type { Api } from '$lib/api/client';
import type { ScoredBox } from '$lib/api/types';
import type { Backend, BrowserEngine, BrowserPrecision, Detector, Tracker } from '$lib/inference/browser';
import { dhashRgba, lumaGrid64x36Rgba } from './dhash';
import { computePriorityScore, selectReviewFrames, type CandidateFrame, type ReviewSelectionOptions, type ReviewSelectionResult } from './ranking';
import { DEFAULT_SAMPLING_CONFIG, planVideoSampling, type ClipRole, type ClipSpec, type SamplePoint, type SamplingConfig, type SamplingPlan } from './sampling';
import { DisappearanceDetector, scoreModelDisagreement, scoreUncertainty, type DisagreementOptions, type DisappearanceOptions, type SelectionReason, type TrackableBox, type UncertaintyOptions } from './signals';

export interface DecodedVideoFrame { clip: string; timestampMs: number; width: number; height: number; rgba: Uint8ClampedArray; blob?: Blob; }
export interface VideoFrameSource {
  readonly clip: string; readonly durationMs: number; readonly width: number; readonly height: number;
  readonly fps?: number; readonly role?: ClipRole;
  seekFrame(timestampMs: number, signal?: AbortSignal): Promise<DecodedVideoFrame>;
  dispose(): void;
}
export interface HtmlVideoSourceOptions { fps?: number; role?: ClipRole; seekTimeoutMs?: number; metadataTimeoutMs?: number; signal?: AbortSignal; }
export interface FrameDetector { readonly modelId?: string; readonly modelName?: string; detect(frame: DecodedVideoFrame, signal?: AbortSignal): Promise<ScoredBox[]>; dispose?(): void; }
export interface ServerFrameDetectorOptions { modelName?: string; conf?: number; iou?: number; maxDet?: number; jpegQuality?: number; encodeFrame?: (frame: DecodedVideoFrame) => Promise<Blob>; }
export type WasmFrameDetectorOptions =
  | { detector: Detector; modelId?: string; modelName?: string; conf?: number; iou?: number; maxDet?: number }
  | {
    engine: BrowserEngine; modelId: string; modelName?: string; backend: Backend; download: () => Promise<ArrayBuffer>;
    file?: File | null; tag?: string | null; weightsFormat?: 'f16' | 'stored'; precision?: BrowserPrecision;
    conf?: number; iou?: number; maxDet?: number; jpegQuality?: number; encodeFrame?: (frame: DecodedVideoFrame) => Promise<Blob>;
  };

export type ScanPhase = 'planning' | 'scanning' | 'ranking' | 'encoding' | 'done' | 'cancelled';
export interface ScanProgress { clipIndex: number; clipName: string; processedSamples: number; totalSamples: number; candidatesFound: number; phase: ScanPhase; }
export interface SelectedVideoFrame { candidate: CandidateFrame; blob: Blob; fileName: string; }

export interface ScanVideoOptions {
  sources: readonly VideoFrameSource[];
  detector: FrameDetector;
  compareDetector?: FrameDetector | null;
  samplingConfig?: SamplingConfig;
  selectionOptions?: ReviewSelectionOptions;
  uncertaintyOptions?: UncertaintyOptions;
  disappearanceOptions?: DisappearanceOptions;
  disagreementOptions?: DisagreementOptions;
  /** Gap (ms) above which temporal trackers reset between consecutive samples. Default: max(2500, 2.5 * burstStepSec). */
  burstResetGapMs?: number;
  /** Externally owned ByteTrack tracker (caller keeps ownership). */
  tracker?: Tracker | null;
  /** Factory for a scan-scoped ByteTrack tracker; always freed in `finally`. */
  createTracker?: () => Promise<Tracker | null> | Tracker | null;
  /** Maximum encoded blobs cached during scanning before re-encoding uncached winners in a second pass. Default: 64. */
  maxCachedJpegs?: number;
  encodeFrame?: (frame: DecodedVideoFrame) => Promise<Blob>;
  jpegQuality?: number;
  signal?: AbortSignal;
  onProgress?: (progress: ScanProgress) => void;
}

export interface ScanVideoResult {
  plan: SamplingPlan;
  selectedFrames: SelectedVideoFrame[];
  representativeFrames: SelectedVideoFrame[];
  selection: ReviewSelectionResult;
  warnings: string[];
  cancelled: boolean;
  decodedFrames: number;
  elapsedMs: number;
  usedTracker: boolean;
  maxRetainedBlobs: number;
}

const DEFAULT_SEEK_TIMEOUT_MS = 8_000;
const DEFAULT_METADATA_TIMEOUT_MS = 10_000;
const DEFAULT_MAX_CACHED_JPEGS = 64;
let nextWasmTagSeq = 0;

const abortError = () => new DOMException('Video scan aborted.', 'AbortError');
const isAbortError = (err: unknown) =>
  (err instanceof DOMException && err.name === 'AbortError') || (err instanceof Error && err.name === 'AbortError');

/** Disambiguates duplicate video clip names (e.g. two `game.mp4` files from different folders) while preserving extensions. */
export function uniqueClipName(raw: string, used: Set<string>): string {
  const base = raw.trim() || 'video.mp4';
  if (!used.has(base)) {
    used.add(base);
    return base;
  }
  const dot = base.lastIndexOf('.');
  const [stem, ext] = dot > 0 ? [base.slice(0, dot), base.slice(dot)] : [base, ''];
  for (let k = 2; ; k++) {
    const candidate = `${stem}-${k}${ext}`;
    if (!used.has(candidate)) {
      used.add(candidate);
      return candidate;
    }
  }
}

function sanitizeStem(name: string): string {
  const stem = name.replace(/\.[^.]+$/, '').replace(/[^A-Za-z0-9._-]+/g, '_').replace(/^_+|_+$/g, '');
  return stem || 'clip';
}

export function frameFileName(clip: string, timestampMs: number, frameIndex: number, ext = 'jpg'): string {
  return `${sanitizeStem(clip)}-t${Math.max(0, Math.round(timestampMs))}ms-f${Math.max(0, Math.round(frameIndex))}.${ext}`;
}

/** Deterministic 64-bit content digest over RGBA pixels (two independent 32-bit FNV-1a lanes). */
export function computeFrameContentKey(rgba: Uint8ClampedArray | Uint8Array, width: number, height: number): string {
  let h1 = 0x811c9dc5 ^ (width & 0xffff) ^ ((height & 0xffff) << 16);
  let h2 = 0x050c5d1f ^ (height & 0xffff) ^ ((width & 0xffff) << 16);
  for (let i = 0; i < rgba.length; i++) {
    const v = rgba[i]!;
    h1 = Math.imul(h1 ^ v, 0x01000193);
    h2 = Math.imul(h2 ^ ((v + i) & 0xff), 0x85ebca6b);
  }
  return `rgba:${width}x${height}:${(h1 >>> 0).toString(16).padStart(8, '0')}${(h2 >>> 0).toString(16).padStart(8, '0')}`;
}

/** Pure-TS uncompressed 24-bit BMP encoder (`image/bmp`) used when 2D canvas JPEG encoding is unavailable (e.g. Node). */
export function encodeRgbaToBmp24(rgba: Uint8ClampedArray | Uint8Array, width: number, height: number): Blob {
  const rowStride = Math.ceil((width * 3) / 4) * 4;
  const pixelBytes = rowStride * height;
  const totalBytes = 54 + pixelBytes;
  const buf = new Uint8Array(totalBytes);
  const view = new DataView(buf.buffer);
  buf[0] = 0x42; buf[1] = 0x4d;
  view.setUint32(2, totalBytes, true); view.setUint32(10, 54, true); view.setUint32(14, 40, true);
  view.setInt32(18, width, true); view.setInt32(22, -height, true);
  view.setUint16(26, 1, true); view.setUint16(28, 24, true); view.setUint32(34, pixelBytes, true);

  for (let y = 0; y < height; y++) {
    const srcRow = y * width * 4;
    const dstRow = 54 + y * rowStride;
    for (let x = 0; x < width; x++) {
      const s = srcRow + x * 4;
      const d = dstRow + x * 3;
      buf[d] = rgba[s + 2]!; buf[d + 1] = rgba[s + 1]!; buf[d + 2] = rgba[s]!;
    }
  }
  return new Blob([buf], { type: 'image/bmp' });
}

/** Encodes a `DecodedVideoFrame` to JPEG via canvas when available, falling back to 24-bit BMP in headless runtimes. */
export async function encodeFrameToJpeg(frame: DecodedVideoFrame, quality = 0.9): Promise<Blob> {
  if (frame.blob) return frame.blob;
  const { width, height, rgba } = frame;
  if (typeof OffscreenCanvas !== 'undefined') {
    try {
      const canvas = new OffscreenCanvas(width, height);
      const ctx = canvas.getContext('2d');
      if (ctx) {
        const imgData = typeof ImageData !== 'undefined' ? new ImageData(new Uint8ClampedArray(rgba), width, height) : ({ data: rgba, width, height } as ImageData);
        ctx.putImageData(imgData, 0, 0);
        return await canvas.convertToBlob({ type: 'image/jpeg', quality });
      }
    } catch { /* fall through */ }
  }
  if (typeof document !== 'undefined') {
    try {
      const canvas = Object.assign(document.createElement('canvas'), { width, height });
      const ctx = canvas.getContext('2d');
      if (ctx) {
        const imgData = ctx.createImageData(width, height);
        imgData.data.set(rgba);
        ctx.putImageData(imgData, 0, 0);
        const blob = await new Promise<Blob | null>((res) => canvas.toBlob(res, 'image/jpeg', quality));
        if (blob) return blob;
      }
    } catch { /* fall through */ }
  }
  return encodeRgbaToBmp24(rgba, width, height);
}

/** Creates a browser `HTMLVideoElement` + reusable 2D canvas `VideoFrameSource` with seek abort/timeout and URL cleanup. */
export async function createHtmlVideoFrameSource(file: File | Blob, clipName?: string, opts?: HtmlVideoSourceOptions): Promise<VideoFrameSource> {
  if (opts?.signal?.aborted) throw abortError();
  if (typeof document === 'undefined' || typeof URL === 'undefined' || typeof URL.createObjectURL !== 'function') {
    throw new Error('createHtmlVideoFrameSource requires a browser DOM environment.');
  }
  const clip = clipName?.trim() || ('name' in file && typeof file.name === 'string' && file.name ? file.name : 'video.mp4');
  const url = URL.createObjectURL(file);
  const video = Object.assign(document.createElement('video'), { muted: true, playsInline: true, preload: 'auto' });
  const seekTimeoutMs = Math.max(500, opts?.seekTimeoutMs ?? DEFAULT_SEEK_TIMEOUT_MS);
  const metadataTimeoutMs = Math.max(500, opts?.metadataTimeoutMs ?? DEFAULT_METADATA_TIMEOUT_MS);
  const loadSignal = opts?.signal;
  let disposed = false;
  let cancelPendingSeek: ((err: Error) => void) | null = null;

  const cleanupUrl = () => {
    if (disposed) return;
    disposed = true;
    const pending = cancelPendingSeek;
    cancelPendingSeek = null;
    // Settle and detach listeners before tearing down the media element so `video.load()` cannot race with `onError`.
    pending?.(new Error(`VideoFrameSource for "${clip}" has been disposed.`));
    video.pause(); video.removeAttribute('src'); video.load(); URL.revokeObjectURL(url);
  };

  try {
    await new Promise<void>((resolve, reject) => {
      if (loadSignal?.aborted) { reject(abortError()); return; }
      let done = false;
      const finish = (err?: unknown) => {
        if (done) return;
        done = true; clearTimeout(timer);
        video.removeEventListener('loadedmetadata', onLoaded); video.removeEventListener('error', onError);
        loadSignal?.removeEventListener('abort', onAbort);
        if (err) reject(err); else resolve();
      };
      const onLoaded = () => finish();
      const onError = () => finish(new Error(`Could not decode metadata for video "${clip}".`));
      const onAbort = () => finish(abortError());
      const timer = setTimeout(() => finish(new Error(`Timed out loading video metadata for "${clip}".`)), metadataTimeoutMs);
      // Attach listeners BEFORE assigning `video.src` so synchronous/fast metadata loads are never missed.
      video.addEventListener('loadedmetadata', onLoaded); video.addEventListener('error', onError);
      loadSignal?.addEventListener('abort', onAbort, { once: true });
      video.src = url;
      if (video.readyState >= 1) finish();
    });
    if (loadSignal?.aborted) throw abortError();
  } catch (err) {
    cleanupUrl();
    throw err;
  }

  const width = Math.max(1, video.videoWidth || 1);
  const height = Math.max(1, video.videoHeight || 1);
  const durationSec = Number.isFinite(video.duration) && video.duration > 0 ? video.duration : 0;
  const canvas = Object.assign(document.createElement('canvas'), { width, height });
  const ctx = canvas.getContext('2d', { willReadFrequently: true });
  if (!ctx) { cleanupUrl(); throw new Error('Browser 2D canvas context unavailable for video frame decoding.'); }

  return {
    clip, durationMs: Math.round(durationSec * 1000), width, height, fps: opts?.fps, role: opts?.role,
    async seekFrame(timestampMs: number, signal?: AbortSignal): Promise<DecodedVideoFrame> {
      if (disposed) throw new Error(`VideoFrameSource for "${clip}" has been disposed.`);
      if (signal?.aborted) throw abortError();
      const targetSec = durationSec > 0 ? Math.min(Math.max(0, durationSec - 0.05), Math.max(0, timestampMs / 1000)) : 0;
      const needsSeek = Math.abs(video.currentTime - targetSec) > 0.002;
      const needsData = video.readyState < 2;
      if (needsSeek || needsData) {
        await new Promise<void>((resolve, reject) => {
          let settled = false;
          let seeked = !needsSeek;
          const settle = (err?: unknown) => {
            if (settled) return;
            settled = true; clearTimeout(timer);
            if (cancelPendingSeek === onDispose) cancelPendingSeek = null;
            video.removeEventListener('seeked', onSeeked);
            video.removeEventListener('loadeddata', onData);
            video.removeEventListener('canplay', onData);
            video.removeEventListener('error', onError);
            signal?.removeEventListener('abort', onAbort);
            if (err) reject(err); else resolve();
          };
          const maybeReady = () => { if (seeked && video.readyState >= 2) settle(); };
          const onSeeked = () => { seeked = true; maybeReady(); };
          const onData = () => { maybeReady(); };
          const onError = () => settle(new Error(`Seek failed on "${clip}" at ${timestampMs} ms.`));
          const onAbort = () => settle(abortError());
          const onDispose = (err: Error) => settle(err);
          const timer = setTimeout(() => settle(new Error(`Seek timed out on "${clip}" at ${timestampMs} ms.`)), seekTimeoutMs);
          cancelPendingSeek = onDispose;
          // Listen for `loadeddata`/`canplay` alongside `seeked` so frame 0 at HAVE_METADATA never hangs waiting for a no-op seek.
          video.addEventListener('seeked', onSeeked);
          video.addEventListener('loadeddata', onData);
          video.addEventListener('canplay', onData);
          video.addEventListener('error', onError);
          signal?.addEventListener('abort', onAbort, { once: true });
          if (needsSeek) {
            video.currentTime = targetSec;
          } else if (video.readyState >= 2) {
            settle();
          }
        });
      }
      if (disposed) throw new Error(`VideoFrameSource for "${clip}" has been disposed.`);
      if (signal?.aborted) throw abortError();
      ctx.drawImage(video, 0, 0, width, height);
      return { clip, timestampMs: Math.round(targetSec * 1000), width, height, rgba: ctx.getImageData(0, 0, width, height).data };
    },
    dispose() { canvas.width = 0; canvas.height = 0; cleanupUrl(); },
  };
}

/** Adapts server `POST /api/predict` as a `FrameDetector`. */
export function createServerFrameDetector(api: Pick<Api, 'predict'>, modelId: string, opts?: ServerFrameDetectorOptions): FrameDetector {
  const encode = opts?.encodeFrame ?? ((f: DecodedVideoFrame) => encodeFrameToJpeg(f, opts?.jpegQuality ?? 0.9));
  return {
    modelId, modelName: opts?.modelName,
    async detect(frame: DecodedVideoFrame, signal?: AbortSignal): Promise<ScoredBox[]> {
      if (signal?.aborted) throw abortError();
      const blob = frame.blob ?? await encode(frame);
      if (signal?.aborted) throw abortError();
      const pred = await api.predict({ kind: 'file', file: blob }, { model_id: modelId, conf: opts?.conf, iou: opts?.iou, max_det: opts?.maxDet }, signal);
      return pred.boxes;
    },
  };
}

/** Adapts either a loaded `folo-wasm` `Detector` or `BrowserEngine` as a `FrameDetector`. */
export function createWasmFrameDetector(opts: WasmFrameDetectorOptions): FrameDetector {
  if ('detector' in opts) {
    const det = opts.detector;
    return {
      modelId: opts.modelId ?? det.info().modelId, modelName: opts.modelName,
      async detect(frame: DecodedVideoFrame, signal?: AbortSignal): Promise<ScoredBox[]> {
        if (signal?.aborted) throw abortError();
        const imgData = typeof ImageData !== 'undefined' ? new ImageData(new Uint8ClampedArray(frame.rgba), frame.width, frame.height) : ({ data: frame.rgba, width: frame.width, height: frame.height } as ImageData);
        return (await det.detect(imgData, frame.width, frame.height, { conf: opts.conf, iou: opts.iou, maxDet: opts.maxDet })).boxes;
      },
    };
  }
  const encode = opts.encodeFrame ?? ((f: DecodedVideoFrame) => encodeFrameToJpeg(f, opts.jpegQuality ?? 0.9));
  // BrowserEngine only caches a server detector when `file` or `tag` is present; assign an adapter-scoped
  // fallback tag when neither is supplied so a 360-frame scan downloads and compiles the model once.
  const cacheTag = opts.tag?.trim() || (opts.file ? undefined : `video-scan:${opts.modelId}:${++nextWasmTagSeq}`);
  return {
    modelId: opts.modelId, modelName: opts.modelName,
    async detect(frame: DecodedVideoFrame, signal?: AbortSignal): Promise<ScoredBox[]> {
      if (signal?.aborted) throw abortError();
      const blob = frame.blob ?? await encode(frame);
      if (signal?.aborted) throw abortError();
      // Omit `imageKey` so BrowserEngine keys its decoded pixel cache by unique Blob identity rather than clip name + timestamp.
      const pred = await opts.engine.predict({
        modelId: opts.modelId, file: opts.file ?? null, download: opts.download, tag: cacheTag,
        weightsFormat: opts.weightsFormat, backend: opts.backend, precision: opts.precision, signal,
        image: () => Promise.resolve(blob),
        options: { conf: opts.conf ?? 0.25, iou: opts.iou ?? 0.7, maxDet: opts.maxDet ?? 300 },
      });
      return pred.boxes;
    },
  };
}

interface CachedBlobEntry { blob: Blob; priority: number; representative: boolean; }

/**
 * Scans one or more `VideoFrameSource`s with bounded burst sampling, active-learning signal extraction,
 * optional ByteTrack tracking with burst resets, bounded JPEG blob memory, and deterministic top-K ranking.
 */
export async function scanVideoClips(opts: ScanVideoOptions): Promise<ScanVideoResult> {
  const startedAt = Date.now();
  const signal = opts.signal;
  const encode = opts.encodeFrame ?? ((f: DecodedVideoFrame) => encodeFrameToJpeg(f, opts.jpegQuality ?? 0.9));
  const maxCachedJpegs = Math.max(0, Math.floor(opts.maxCachedJpegs ?? DEFAULT_MAX_CACHED_JPEGS));
  const burstStepSec = opts.samplingConfig?.burstStepSec ?? DEFAULT_SAMPLING_CONFIG.burstStepSec;
  const strideSec = opts.samplingConfig?.strideSec ?? DEFAULT_SAMPLING_CONFIG.strideSec;
  const burstResetGapMs = Math.max(100, opts.burstResetGapMs ?? Math.max(2500, Math.round(Math.max(burstStepSec, strideSec) * 2500)));

  const seenClips = new Set<string>();
  for (const s of opts.sources) {
    const key = s.clip.trim();
    if (!key) throw new Error('VideoFrameSource `clip` must be a non-empty unique clip name.');
    if (seenClips.has(key)) {
      throw new Error(`Duplicate video clip name "${s.clip}" in scanVideoClips; assign a unique clip name to each source (e.g. via uniqueClipName).`);
    }
    seenClips.add(key);
  }

  const clipSpecs: ClipSpec[] = opts.sources.map((s) => ({ clip: s.clip, durationSec: s.durationMs / 1000, fps: s.fps, role: s.role }));
  opts.onProgress?.({ clipIndex: 0, clipName: opts.sources[0]?.clip ?? '', processedSamples: 0, totalSamples: 0, candidatesFound: 0, phase: 'planning' });
  const plan = planVideoSampling(clipSpecs, opts.samplingConfig);
  const warnings: string[] = [...plan.warnings];

  const byClip = new Map<string, SamplePoint[]>();
  for (const pt of [...plan.samples, ...plan.representativeHoldout]) {
    const list = byClip.get(pt.clip);
    if (list) list.push(pt); else byClip.set(pt.clip, [pt]);
  }
  for (const list of byClip.values()) list.sort((a, b) => a.timestampMs - b.timestampMs);

  const totalSamples = plan.samples.length + plan.representativeHoldout.length;
  const sourceByClip = new Map<string, VideoFrameSource>(opts.sources.map((s) => [s.clip, s]));

  let ownedTracker = false;
  let tracker: Tracker | null = opts.tracker ?? null;
  if (!tracker && opts.createTracker) {
    tracker = await opts.createTracker();
    ownedTracker = tracker !== null;
  }
  const usedTracker = tracker !== null;
  const disappearance = new DisappearanceDetector(opts.disappearanceOptions);

  const candidates: CandidateFrame[] = [];
  const blobCache = new Map<string, CachedBlobEntry>();
  let [maxRetainedBlobs, processedSamples, decodedFrames, lastClipIndex] = [0, 0, 0, 0];
  let cancelled = false;
  let lastClipName = opts.sources[0]?.clip ?? '';

  const maybeCacheBlob = async (id: string, frame: DecodedVideoFrame, priority: number, representative: boolean): Promise<void> => {
    if (maxCachedJpegs <= 0) return;
    if (blobCache.size >= maxCachedJpegs && !representative) {
      let evictKey: string | null = null;
      let evictPriority = Infinity;
      for (const [k, entry] of blobCache) {
        if (!entry.representative && entry.priority < evictPriority) { evictPriority = entry.priority; evictKey = k; }
      }
      if (evictKey === null || priority <= evictPriority) return;
      blobCache.delete(evictKey);
    }
    const blob = frame.blob ?? await encode(frame);
    if (signal?.aborted) return;
    if (blobCache.size >= maxCachedJpegs) {
      let evictKey: string | null = null;
      let evictScore = Infinity;
      for (const [k, entry] of blobCache) {
        const s = entry.representative ? entry.priority + 10 : entry.priority;
        if (s < evictScore) { evictScore = s; evictKey = k; }
      }
      if (evictKey !== null) blobCache.delete(evictKey);
    }
    blobCache.set(id, { blob, priority, representative });
    if (blobCache.size > maxRetainedBlobs) maxRetainedBlobs = blobCache.size;
  };

  try {
    outer: for (let clipIndex = 0; clipIndex < opts.sources.length; clipIndex++) {
      const source = opts.sources[clipIndex]!;
      lastClipIndex = clipIndex; lastClipName = source.clip;
      const points = byClip.get(source.clip) ?? [];
      if (points.length === 0) continue;

      tracker?.reset();
      disappearance.reset();
      let prevScanTs: number | null = null;
      let prevWasRep = false;

      for (const pt of points) {
        if (signal?.aborted) { cancelled = true; break outer; }
        let frame: DecodedVideoFrame;
        try { frame = await source.seekFrame(pt.timestampMs, signal); }
        catch (err) { if (signal?.aborted || isAbortError(err)) { cancelled = true; break outer; } throw err; }
        decodedFrames++;
        if (signal?.aborted) { cancelled = true; break outer; }

        const dhash = dhashRgba(frame.rgba, frame.width, frame.height);
        const lumaGrid = lumaGrid64x36Rgba(frame.rgba, frame.width, frame.height);
        const contentKey = computeFrameContentKey(frame.rgba, frame.width, frame.height);

        let boxes: ScoredBox[];
        try { boxes = await opts.detector.detect(frame, signal); }
        catch (err) { if (signal?.aborted || isAbortError(err)) { cancelled = true; break outer; } throw err; }
        if (signal?.aborted) { cancelled = true; break outer; }

        const id = `${source.clip}#${pt.frameIndex}@${frame.timestampMs}:${pt.representative ? 'rep' : 'scan'}`;
        if (pt.representative) {
          prevWasRep = true;
          candidates.push({
            id, clip: source.clip, timestampMs: frame.timestampMs, frameIndex: pt.frameIndex,
            width: frame.width, height: frame.height, dhash, lumaGrid, contentKey, boxes,
            reasons: ['representative_holdout'], detail: 'Representative untouched test holdout frame',
            uncertaintyScore: 0, disappearanceScore: 0, disagreementScore: 0, priorityScore: 0,
            splitHint: 'test', representative: true,
          });
          await maybeCacheBlob(id, frame, 0, true);
          if (signal?.aborted) { cancelled = true; break outer; }
        } else {
          if (pt.isBurstStart || prevWasRep || (prevScanTs !== null && (frame.timestampMs - prevScanTs) > burstResetGapMs)) {
            tracker?.reset();
            disappearance.reset();
          }
          prevWasRep = false; prevScanTs = frame.timestampMs;

          const trackableBoxes: TrackableBox[] = tracker
            ? tracker.update(boxes).map((t) => ({ class: t.class, name: t.name, score: t.score, x1: t.x1, y1: t.y1, x2: t.x2, y2: t.y2, track_id: t.track_id }))
            : boxes;

          const unc = scoreUncertainty(boxes, opts.uncertaintyOptions);
          const dis = disappearance.update(trackableBoxes, frame.width, frame.height);
          let disagreeScore = 0;
          let disagreeDetail: string | null = null;
          if (opts.compareDetector) {
            let compareBoxes: ScoredBox[];
            try { compareBoxes = await opts.compareDetector.detect(frame, signal); }
            catch (err) { if (signal?.aborted || isAbortError(err)) { cancelled = true; break outer; } throw err; }
            if (signal?.aborted) { cancelled = true; break outer; }
            const dSig = scoreModelDisagreement(boxes, compareBoxes, opts.disagreementOptions);
            disagreeScore = dSig.score; disagreeDetail = dSig.detail;
          }

          const reasons: SelectionReason[] = [];
          const details: string[] = [];
          if (unc.score > 0) { reasons.push('uncertain'); if (unc.detail) details.push(unc.detail); }
          if (dis.emptyDrop) reasons.push('empty_frame');
          if (dis.disappearedCount > 0 || dis.bridgedFlickerCount > 0) reasons.push('disappeared');
          if (dis.detail) details.push(dis.detail);
          if (disagreeScore > 0) { reasons.push('disagreement'); if (disagreeDetail) details.push(disagreeDetail); }

          const priorityScore = computePriorityScore({
            uncertaintyScore: unc.score, disappearanceScore: dis.score, disagreementScore: disagreeScore, emptyDrop: dis.emptyDrop,
          });
          candidates.push({
            id, clip: source.clip, timestampMs: frame.timestampMs, frameIndex: pt.frameIndex,
            width: frame.width, height: frame.height, dhash, lumaGrid, contentKey, boxes,
            reasons, detail: details.join('; '),
            uncertaintyScore: unc.score, disappearanceScore: dis.score, disagreementScore: disagreeScore,
            priorityScore, splitHint: pt.splitRole, representative: false,
          });
          await maybeCacheBlob(id, frame, priorityScore, false);
          if (signal?.aborted) { cancelled = true; break outer; }
        }

        processedSamples++;
        opts.onProgress?.({ clipIndex, clipName: source.clip, processedSamples, totalSamples, candidatesFound: candidates.length, phase: 'scanning' });
      }
    }

    if (cancelled) {
      opts.onProgress?.({ clipIndex: lastClipIndex, clipName: lastClipName, processedSamples, totalSamples, candidatesFound: candidates.length, phase: 'cancelled' });
      return {
        plan, selectedFrames: [], representativeFrames: [], selection: selectReviewFrames([], opts.selectionOptions),
        warnings, cancelled: true, decodedFrames, elapsedMs: Date.now() - startedAt, usedTracker, maxRetainedBlobs,
      };
    }

    opts.onProgress?.({ clipIndex: lastClipIndex, clipName: lastClipName, processedSamples, totalSamples, candidatesFound: candidates.length, phase: 'ranking' });
    const selection = selectReviewFrames(candidates, opts.selectionOptions);
    warnings.push(...selection.warnings);

    opts.onProgress?.({ clipIndex: lastClipIndex, clipName: lastClipName, processedSamples, totalSamples, candidatesFound: selection.selected.length + selection.representativeTest.length, phase: 'encoding' });
    const materialize = async (list: readonly CandidateFrame[]): Promise<SelectedVideoFrame[]> => {
      const out: SelectedVideoFrame[] = [];
      for (const candidate of list) {
        if (signal?.aborted) { cancelled = true; break; }
        let blob = blobCache.get(candidate.id)?.blob;
        if (!blob) {
          const src = sourceByClip.get(candidate.clip);
          if (!src) throw new Error(`Missing VideoFrameSource for clip "${candidate.clip}" during frame encoding.`);
          try {
            const frame = await src.seekFrame(candidate.timestampMs, signal);
            if (signal?.aborted) { cancelled = true; break; }
            blob = frame.blob ?? await encode(frame);
            if (signal?.aborted) { cancelled = true; break; }
          } catch (err) {
            if (signal?.aborted || isAbortError(err)) { cancelled = true; break; }
            throw err;
          }
        }
        if (signal?.aborted) { cancelled = true; break; }
        const ext = blob.type === 'image/bmp' ? 'bmp' : blob.type === 'image/png' ? 'png' : 'jpg';
        out.push({ candidate, blob, fileName: frameFileName(candidate.clip, candidate.timestampMs, candidate.frameIndex, ext) });
      }
      return out;
    };

    const selectedFrames = await materialize(selection.selected);
    const representativeFrames = cancelled || signal?.aborted ? [] : await materialize(selection.representativeTest);
    if (signal?.aborted) cancelled = true;

    if (cancelled) {
      opts.onProgress?.({
        clipIndex: lastClipIndex, clipName: lastClipName, processedSamples, totalSamples,
        candidatesFound: 0, phase: 'cancelled',
      });
      return {
        plan, selectedFrames: [], representativeFrames: [], selection: selectReviewFrames([], opts.selectionOptions),
        warnings, cancelled: true, decodedFrames, elapsedMs: Date.now() - startedAt, usedTracker, maxRetainedBlobs,
      };
    }

    opts.onProgress?.({
      clipIndex: lastClipIndex, clipName: lastClipName, processedSamples, totalSamples,
      candidatesFound: selectedFrames.length + representativeFrames.length, phase: 'done',
    });
    return {
      plan, selectedFrames, representativeFrames, selection, warnings,
      cancelled: false, decodedFrames, elapsedMs: Date.now() - startedAt, usedTracker, maxRetainedBlobs,
    };
  } finally {
    blobCache.clear();
    if (ownedTracker && tracker) {
      try { tracker.free(); } catch { /* ignore wasm cleanup errors */ }
    }
  }
}
