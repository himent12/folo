// Helpers, container frame-step probing (WebM/MP4), and reactive session controller for Playground video scrubbing and webcam detection.
import { computed, effect, onCleanup, onWindow, signal, untrack } from 'fw';

export const VIDEO_ACCEPT = 'video/mp4,video/webm,video/quicktime,.mp4,.webm,.mov';
export const PLAYGROUND_ACCEPT = `image/*,${VIDEO_ACCEPT}`;
export const DEFAULT_FRAME_STEP_SEC = 1 / 30, SCRUB_THROTTLE_MS = 120, LIVE_LOOP_FLOOR_MS = 30;
const MIN_FRAME_STEP_SEC = 1 / 240, MAX_FRAME_STEP_SEC = 2.0;

interface FrameThrottleOptions {
  minIntervalMs: number; onTrigger: () => void; now?: () => number;
  setTimer?: (fn: () => void, ms: number) => ReturnType<typeof setTimeout>; clearTimer?: (id: ReturnType<typeof setTimeout>) => void;
}

const safeStep = (step: number) => (Number.isFinite(step) && step > 0 ? step : DEFAULT_FRAME_STEP_SEC);
const boundaryTol = (step: number) => Math.min(0.00075, step * 0.15);
const round4 = (n: number) => Math.round(n * 10_000) / 10_000;

export const isValidFrameStep = (sec: number): boolean => Number.isFinite(sec) && sec >= MIN_FRAME_STEP_SEC && sec <= MAX_FRAME_STEP_SEC;
export const isVideoFile = (file: Pick<File, 'name' | 'type'>): boolean =>
  (!!file.type && file.type.toLowerCase().startsWith('video/')) || /\.(mp4|webm|mov|m4v|ogv)$/i.test(file.name);
export const clampMediaTime = (sec: number, duration: number): number =>
  !Number.isFinite(sec) || sec <= 0 ? 0 : Math.min(Number.isFinite(duration) && duration > 0 ? duration : 0, sec);
export const totalFramesFor = (duration: number, frameStep = DEFAULT_FRAME_STEP_SEC): number =>
  !Number.isFinite(duration) || duration <= 0 ? 0 : Math.max(1, Math.round(duration / safeStep(frameStep)));

export function stepFrameTime(current: number, deltaFrames: number, duration: number, frameStep = DEFAULT_FRAME_STEP_SEC): number {
  const step = safeStep(frameStep), cur = clampMediaTime(current, duration);
  if (!Number.isFinite(deltaFrames) || deltaFrames === 0) return round4(cur);
  const maxIdx = Math.max(0, totalFramesFor(duration, step) - 1);
  const curIdx = Math.min(maxIdx, Math.max(0, Math.floor((cur + boundaryTol(step)) / step)));
  const targetIdx = Math.min(maxIdx, Math.max(0, curIdx + deltaFrames));
  if (targetIdx === 0) return 0;
  return targetIdx === curIdx && deltaFrames > 0 ? round4(cur) : round4(clampMediaTime(targetIdx * step + Math.min(0.002, step * 0.1), duration));
}

export function formatMediaTime(sec: number): string {
  if (!Number.isFinite(sec) || sec < 0) return '0:00.0';
  const m = Math.floor(sec / 60), rem = sec - m * 60;
  return `${m}:${rem < 10 ? '0' : ''}${rem.toFixed(1)}`;
}

export function frameIndexAt(sec: number, frameStep = DEFAULT_FRAME_STEP_SEC, totalFrames?: number): number {
  if (!Number.isFinite(sec) || sec <= 0) return 1;
  const step = safeStep(frameStep), idx = Math.floor((sec + boundaryTol(step)) / step) + 1;
  return totalFrames && totalFrames > 0 ? Math.min(totalFrames, idx) : idx;
}

export const videoFrameName = (videoName: string, sec: number): string =>
  `${videoName.replace(/\.[^.]+$/, '') || 'video'}@${Number.isFinite(sec) && sec >= 0 ? sec.toFixed(2) : '0.00'}s.jpg`;

export function stopMediaStream(stream: MediaStream | null | undefined): void {
  for (const track of stream?.getTracks() ?? []) { try { track.stop(); } catch {} }
}

const ERR_DENIED = 'Camera permission was denied. Allow camera access in your browser settings and try again.';
const ERR_NOT_FOUND = 'No camera was found on this device.', ERR_BUSY = 'The camera is already in use by another application or could not be opened.', ERR_CONSTRAINTS = 'No camera matched the requested video constraints.';
const CAMERA_ERRORS: Record<string, string> = {
  NotAllowedError: ERR_DENIED, PermissionDeniedError: ERR_DENIED, SecurityError: ERR_DENIED, NotFoundError: ERR_NOT_FOUND, DevicesNotFoundError: ERR_NOT_FOUND,
  NotReadableError: ERR_BUSY, TrackStartError: ERR_BUSY, OverconstrainedError: ERR_CONSTRAINTS, ConstraintNotSatisfiedError: ERR_CONSTRAINTS,
};
export function describeCameraError(err: unknown): string {
  if (err == null) return 'Camera access is unavailable in this browser or context (requires HTTPS or localhost with camera support).';
  const name = err instanceof Error ? err.name : typeof err === 'object' && 'name' in err ? String((err as { name: unknown }).name) : '';
  return CAMERA_ERRORS[name] ?? (err instanceof Error && err.message ? err.message : 'Could not start the camera.');
}

export function createFrameThrottle(opts: FrameThrottleOptions) {
  const now = opts.now ?? (() => performance.now()), setTimer = opts.setTimer ?? ((fn, ms) => setTimeout(fn, ms)), clearTimer = opts.clearTimer ?? ((id) => clearTimeout(id)), minInterval = Math.max(0, opts.minIntervalMs);
  let timer: ReturnType<typeof setTimeout> | null = null, lastTriggerAt = -Infinity, flight = false, pending = false, pendingImmediate = false;
  const clearPendingTimer = () => { if (timer !== null) { clearTimer(timer); timer = null; } };
  const fireNow = () => { clearPendingTimer(); pending = pendingImmediate = false; lastTriggerAt = now(); opts.onTrigger(); };
  const armTrailing = (immediate: boolean) => {
    if (flight) { pending = true; pendingImmediate ||= immediate; return; }
    const elapsed = now() - lastTriggerAt;
    if (immediate || elapsed >= minInterval) return fireNow();
    pending = true;
    if (timer === null) timer = setTimer(() => { timer = null; if (!flight && pending) fireNow(); }, Math.max(0, minInterval - elapsed));
  };
  return {
    schedule: (immediate = false) => armTrailing(immediate), beginFlight: () => { flight = true; },
    endFlight() { if (!flight) return; flight = false; if (pending) { const imm = pendingImmediate; pending = pendingImmediate = false; armTrailing(imm); } },
    inFlight: () => flight, cancel: () => { clearPendingTimer(); flight = pending = pendingImmediate = false; },
  };
}

export function createFpsTracker(windowSize = 10) {
  const cap = Math.max(2, windowSize), stamps: number[] = [], latencies: number[] = [];
  const snapshot = () => {
    if (!latencies.length) return { fps: 0, latencyMs: 0 };
    const span = stamps.length >= 2 ? stamps.at(-1)! - stamps[0]! : 0;
    return { fps: Math.round((span > 0 ? ((stamps.length - 1) * 1000) / span : 0) * 10) / 10, latencyMs: Math.round((latencies.reduce((a, b) => a + b, 0) / latencies.length) * 10) / 10 };
  };
  return {
    record(latencyMs: number, atMs = performance.now()) {
      stamps.push(atMs); latencies.push(Number.isFinite(latencyMs) && latencyMs >= 0 ? latencyMs : 0);
      if (stamps.length > cap) { stamps.shift(); latencies.shift(); }
      return snapshot();
    },
    reset: () => { stamps.length = latencies.length = 0; }, snapshot,
  };
}

let captureCanvas: HTMLCanvasElement | null = null;
export function resetCaptureCanvas(): void { if (captureCanvas) { captureCanvas.width = captureCanvas.height = 0; captureCanvas = null; } }

/**
 * The camera picture that `video` shows, with the time the camera gave it. Null if the browser can't tell, or would draw it turned.
 * Firefox (162) has no camera time there: it stores `currentTime` cut to whole seconds, as if they were microseconds. That is never
 * larger than `currentTime`, and a real time always is, but for a 0 at the start. So the check below is what keeps Firefox on the clock.
 * `currentTime` has to be read after the picture was made, as here: read before, it can still be in the second before.
 */
function cameraFrame(video: HTMLVideoElement): VideoFrame | null {
  if (typeof VideoFrame !== 'function') return null;
  let frame: VideoFrame & { readonly rotation?: number; readonly flip?: boolean };
  try { frame = new VideoFrame(video); } catch { return null; }
  if (!frame.rotation && !frame.flip && frame.displayWidth === video.videoWidth && frame.displayHeight === video.videoHeight && frame.timestamp > video.currentTime) return frame;
  frame.close(); return null;
}

/** With `camera`, the picture and its `cameraMs` come from one object, so they belong together. Otherwise `cameraMs` is null. */
export async function captureVideoFrame(video: HTMLVideoElement, opts: { mime?: 'image/jpeg' | 'image/png'; quality?: number; camera?: boolean } = {}): Promise<{ blob: Blob; width: number; height: number; cameraMs: number | null }> {
  const { videoWidth: width, videoHeight: height } = video;
  if (!width || !height || video.readyState < 2) throw new Error('Video frame is not ready yet.');
  captureCanvas ??= document.createElement('canvas');
  if (captureCanvas.width !== width || captureCanvas.height !== height) { captureCanvas.width = width; captureCanvas.height = height; }
  const ctx = captureCanvas.getContext('2d');
  if (!ctx) throw new Error('2D canvas is unavailable in this browser.');
  let cameraMs: number | null = null;
  const frame = opts.camera ? cameraFrame(video) : null;
  if (frame) try { ctx.drawImage(frame, 0, 0, width, height); cameraMs = frame.timestamp / 1000; } catch {} finally { frame.close(); }
  if (cameraMs === null) ctx.drawImage(video, 0, 0, width, height);
  return new Promise((resolve, reject) =>
    captureCanvas!.toBlob((b) => (b ? resolve({ blob: b, width, height, cameraMs }) : reject(new Error('Could not encode video frame.'))), opts.mime ?? 'image/jpeg', opts.quality ?? 0.92),
  );
}

// --- Zero-dependency container header probe for local video frame duration (WebM/Matroska & MP4/MOV) ---

const HEAD_PROBE_BYTES = 512 * 1024, MAX_MOOV_BYTES = 2 * 1024 * 1024, MAX_TOP_BOXES = 64;
const ID_SEGMENT = 0x18538067, ID_INFO = 0x1549a966, ID_TIMESTAMP_SCALE = 0x2ad7b1, ID_TRACKS = 0x1654ae6b;
const ID_TRACK_ENTRY = 0xae, ID_TRACK_NUMBER = 0xd7, ID_TRACK_TYPE = 0x83, ID_DEFAULT_DURATION = 0x23e383;
const ID_CLUSTER = 0x1f43b675, ID_CLUSTER_TIMESTAMP = 0xe7, ID_SIMPLE_BLOCK = 0xa3, ID_BLOCK_GROUP = 0xa0, ID_BLOCK = 0xa1;
const EBML_TERMINATORS = new Set([0x1a45dfa3, ID_SEGMENT, ID_INFO, ID_TRACKS, ID_CLUSTER, 0x114d9b74, 0x1c53bb6b, 0x1043a770, 0x1254c367, 0x1941a469]);
const ISO_BMFF_BOXES = new Set(['ftyp', 'moov', 'mdat', 'free', 'wide', 'skip']);
const isEbmlMagic = (b: Uint8Array) => b.length >= 4 && b[0] === 0x1a && b[1] === 0x45 && b[2] === 0xdf && b[3] === 0xa3;

export function summarizeFrameDeltas(deltas: number[]): number | null {
  const valid = deltas.filter((d) => Number.isFinite(d) && d > 0).sort((a, b) => a - b);
  if (!valid.length) return null;
  const median = valid[Math.floor(valid.length / 2)]!;
  let sum = 0, count = 0;
  for (const d of valid) if (d >= median * 0.5 && d <= median * 1.5) { sum += d; count++; }
  return count > 0 ? sum / count : median;
}

function readUintBe(buf: Uint8Array, pos: number, len: number): number {
  if (len <= 0 || len > 8 || pos + len > buf.length) return 0;
  let val = 0;
  for (let i = 0; i < len; i++) val = val * 256 + buf[pos + i]!;
  return val;
}

function readEbmlId(buf: Uint8Array, pos: number, end: number): { id: number; next: number } | null {
  if (pos >= end) return null;
  for (let len = 1, mask = 0x80; mask >= 0x10; len++, mask >>= 1) if (buf[pos]! & mask) return pos + len <= end ? { id: readUintBe(buf, pos, len), next: pos + len } : null;
  return null;
}

function readEbmlSize(buf: Uint8Array, pos: number, end: number): { size: number | null; next: number } | null {
  if (pos >= end || buf[pos] === 0) return null;
  const b0 = buf[pos]!;
  let len = 1, mask = 0x80;
  while (len <= 8 && (b0 & mask) === 0) { len++; mask >>= 1; }
  if (len > 8 || pos + len > end) return null;
  const firstMask = mask - 1;
  let val = b0 & firstMask, allOnes = val === firstMask;
  for (let i = 1; i < len; i++) { const b = buf[pos + i]!; if (b !== 0xff) allOnes = false; val = val * 256 + b; }
  return { size: allOnes ? null : val, next: pos + len };
}

function walkEbml(buf: Uint8Array, start: number, end: number, opts: { unknownParent?: boolean; requireKnownSize?: boolean }, fn: (id: number, ds: number, de: number, sz: number | null) => boolean | void): number {
  for (let pos = start; pos < end;) {
    const idR = readEbmlId(buf, pos, end);
    if (!idR) break;
    if (opts.unknownParent && EBML_TERMINATORS.has(idR.id)) return pos;
    const szR = readEbmlSize(buf, idR.next, end);
    if (!szR || (opts.requireKnownSize && szR.size === null)) break;
    const dataEnd = szR.size === null ? end : Math.min(end, szR.next + szR.size);
    if (dataEnd < szR.next || fn(idR.id, szR.next, dataEnd, szR.size) === false || dataEnd <= pos) break;
    pos = dataEnd;
  }
  return end;
}

export function parseWebmFrameStep(buf: Uint8Array): number | null {
  if (!isEbmlMagic(buf)) return null;
  let timestampScale = 1_000_000, videoTrack: number | null = null, defaultDurationNs: number | null = null;
  const timestamps: number[] = [];

  walkEbml(buf, 0, buf.length, {}, (id, segStart, segEnd) => {
    if (id !== ID_SEGMENT) return;
    for (let sp = segStart; sp < segEnd;) {
      const sId = readEbmlId(buf, sp, segEnd), sSz = sId ? readEbmlSize(buf, sId.next, segEnd) : null;
      if (!sId || !sSz) break;
      const cStart = sSz.next, cEnd = sSz.size === null ? segEnd : Math.min(segEnd, cStart + sSz.size), unknownParent = sSz.size === null;
      let nextSp = cEnd;
      if (sId.id === ID_INFO) {
        nextSp = walkEbml(buf, cStart, cEnd, { unknownParent, requireKnownSize: true }, (iid, ds, _de, sz) => {
          if (iid === ID_TIMESTAMP_SCALE && sz! > 0 && sz! <= 8) { const sc = readUintBe(buf, ds, sz!); if (sc > 0) timestampScale = sc; }
        });
      } else if (sId.id === ID_TRACKS) {
        nextSp = walkEbml(buf, cStart, cEnd, { unknownParent }, (tid, ds, de) => {
          if (tid !== ID_TRACK_ENTRY) return;
          let num: number | null = null, type: number | null = null, defDur: number | null = null;
          walkEbml(buf, ds, de, { requireKnownSize: true }, (eid, eds, _ede, esz) => {
            if (eid === ID_TRACK_NUMBER) num = readUintBe(buf, eds, esz!);
            else if (eid === ID_TRACK_TYPE) type = readUintBe(buf, eds, esz!);
            else if (eid === ID_DEFAULT_DURATION) defDur = readUintBe(buf, eds, esz!);
          });
          if (type === 1 && videoTrack === null) { if (num !== null) videoTrack = num; if (defDur !== null && defDur > 0) defaultDurationNs = defDur; }
        });
        if (defaultDurationNs !== null && isValidFrameStep(defaultDurationNs / 1e9)) return false;
      } else if (sId.id === ID_CLUSTER && timestamps.length < 48) {
        let clusterTs = 0;
        const pushBlock = (bs: number, be: number) => {
          const trk = readEbmlSize(buf, bs, be);
          if (!trk || trk.size === null || trk.next + 2 > be) return;
          const raw = (buf[trk.next]! << 8) | buf[trk.next + 1]!;
          if (videoTrack === null || trk.size === videoTrack) timestamps.push(clusterTs + (raw >= 0x8000 ? raw - 0x10000 : raw));
        };
        nextSp = walkEbml(buf, cStart, cEnd, { unknownParent }, (clid, ds, de, sz) => {
          if (timestamps.length >= 48) return false;
          if (clid === ID_CLUSTER_TIMESTAMP && sz !== null) clusterTs = readUintBe(buf, ds, sz);
          else if (clid === ID_SIMPLE_BLOCK) pushBlock(ds, de);
          else if (clid === ID_BLOCK_GROUP) walkEbml(buf, ds, de, { requireKnownSize: true }, (bid, bds, bde) => { if (bid === ID_BLOCK) pushBlock(bds, bde); });
        });
      }
      if (nextSp <= sp) break;
      sp = nextSp;
    }
    return false;
  });

  if (defaultDurationNs !== null && isValidFrameStep(defaultDurationNs / 1e9)) return defaultDurationNs / 1e9;
  if (timestamps.length >= 2) {
    timestamps.sort((a, b) => a - b);
    const avgTicks = summarizeFrameDeltas(timestamps.slice(1).map((t, i) => t - timestamps[i]!).filter((d) => d > 0));
    if (avgTicks !== null) { const sec = (avgTicks * timestampScale) / 1e9; if (isValidFrameStep(sec)) return sec; }
  }
  return null;
}

const readU32 = (buf: Uint8Array, pos: number) => ((buf[pos]! << 24) | (buf[pos + 1]! << 16) | (buf[pos + 2]! << 8) | buf[pos + 3]!) >>> 0;
const readFourCC = (buf: Uint8Array, pos: number) => String.fromCharCode(buf[pos]!, buf[pos + 1]!, buf[pos + 2]!, buf[pos + 3]!);
interface BoxHeader { type: string; headerLen: number; size: number; bodyStart: number; end: number }

function readBox(buf: Uint8Array, pos: number, limit: number, maxSize = limit - pos): BoxHeader | null {
  if (pos + 8 > limit) return null;
  let size = readU32(buf, pos), headerLen = 8;
  const type = readFourCC(buf, pos + 4);
  if (size === 1) { if (pos + 16 > limit) return null; size = readU32(buf, pos + 8) * 4294967296 + readU32(buf, pos + 12); headerLen = 16; }
  else if (size === 0) size = maxSize;
  return size >= headerLen ? { type, headerLen, size, bodyStart: pos + headerLen, end: Math.min(limit, pos + size) } : null;
}

function walkBoxes(buf: Uint8Array, start: number, end: number, fn: (box: BoxHeader) => boolean | void): void {
  for (let pos = start; pos < end;) { const box = readBox(buf, pos, end); if (!box || box.end <= pos || fn(box) === false) break; pos = box.end; }
}

function parseSttsDelta(buf: Uint8Array, start: number, end: number): number | null {
  if (start + 8 > end) return null;
  const maxEntries = Math.min(readU32(buf, start + 4), 512), counts = new Map<number, number>();
  let totalSamples = 0;
  for (let i = 0, p = start + 8; i < maxEntries && p + 8 <= end; i++, p += 8) {
    const c = readU32(buf, p), d = readU32(buf, p + 4);
    if (c > 0 && d > 0) { counts.set(d, (counts.get(d) ?? 0) + c); totalSamples += c; }
  }
  if (!totalSamples) return null;
  const sorted = [...counts.entries()].sort((a, b) => a[0] - b[0]);
  let seen = 0, median = sorted[0]![0], weightedSum = 0, weightedCount = 0;
  for (const [d, c] of sorted) if ((seen += c) >= totalSamples / 2) { median = d; break; }
  const tol = Math.max(1, median * 0.1);
  for (const [d, c] of sorted) if (Math.abs(d - median) <= tol) { weightedSum += d * c; weightedCount += c; }
  return weightedCount > 0 ? weightedSum / weightedCount : median;
}

function parseMoovFrameStep(buf: Uint8Array, start: number, end: number): number | null {
  let found: number | null = null;
  walkBoxes(buf, start, end, (trak) => {
    if (trak.type !== 'trak') return;
    walkBoxes(buf, trak.bodyStart, trak.end, (mdia) => {
      if (mdia.type !== 'mdia') return;
      let isVideo = false, timescale = 0, sampleDelta: number | null = null;
      walkBoxes(buf, mdia.bodyStart, mdia.end, (mb) => {
        if (mb.type === 'hdlr' && mb.bodyStart + 12 <= mb.end) isVideo = readFourCC(buf, mb.bodyStart + 8) === 'vide';
        else if (mb.type === 'mdhd' && mb.bodyStart + 16 <= mb.end) {
          const ver = buf[mb.bodyStart]!;
          if (ver === 0) timescale = readU32(buf, mb.bodyStart + 12);
          else if (ver === 1 && mb.bodyStart + 24 <= mb.end) timescale = readU32(buf, mb.bodyStart + 20);
        } else if (mb.type === 'minf') walkBoxes(buf, mb.bodyStart, mb.end, (stbl) => {
          if (stbl.type === 'stbl') walkBoxes(buf, stbl.bodyStart, stbl.end, (sb) => { if (sb.type === 'stts') sampleDelta = parseSttsDelta(buf, sb.bodyStart, sb.end); });
        });
      });
      if (isVideo && timescale > 0 && sampleDelta !== null && isValidFrameStep(sampleDelta / timescale)) { found = sampleDelta / timescale; return false; }
    });
    if (found !== null) return false;
  });
  return found;
}

export function parseMp4FrameStep(buf: Uint8Array): number | null {
  let found: number | null = null;
  walkBoxes(buf, 0, buf.length, (box) => { if (box.type === 'moov') { const step = parseMoovFrameStep(buf, box.bodyStart, box.end); if (step !== null) { found = step; return false; } } });
  return found;
}

export async function probeVideoFrameStep(file: Blob): Promise<number | null> {
  try {
    if (!file || file.size < 8) return null;
    const head = new Uint8Array(await file.slice(0, Math.min(file.size, HEAD_PROBE_BYTES)).arrayBuffer());
    if (isEbmlMagic(head)) return parseWebmFrameStep(head);
    if (head.length < 8 || !ISO_BMFF_BOXES.has(readFourCC(head, 4))) return null;
    const fromHead = parseMp4FrameStep(head);
    if (fromHead !== null || file.size <= head.length) return fromHead;
    for (let i = 0, offset = 0; i < MAX_TOP_BOXES && offset + 8 <= file.size; i++) {
      const hdr = new Uint8Array(await file.slice(offset, Math.min(file.size, offset + 16)).arrayBuffer()), box = readBox(hdr, 0, hdr.length, file.size - offset);
      if (!box) break;
      if (box.type === 'moov') {
        const moovBody = new Uint8Array(await file.slice(offset + box.headerLen, offset + box.headerLen + Math.min(box.size - box.headerLen, MAX_MOOV_BYTES)).arrayBuffer());
        return parseMoovFrameStep(moovBody, 0, moovBody.length);
      }
      offset += box.size;
    }
    return null;
  } catch { return null; }
}

interface VideoFrameCallbackMeta { mediaTime: number; presentedFrames: number }
type VideoWithFrameCallback = HTMLVideoElement & {
  requestVideoFrameCallback?: (cb: (now: DOMHighResTimeStamp, meta: VideoFrameCallbackMeta) => void) => number;
  cancelVideoFrameCallback?: (id: number) => void;
};

export type MediaMode = 'none' | 'video' | 'webcam';
/** `timestampMs` is the time in the video, or since the camera's start when the picture was taken. `cameraMs` has the camera's own zero. */
export interface FrameMeta { frame: number; timestampMs: number; cameraMs?: number | null }
interface UseMediaSessionInput {
  onFrame: (frame: { blob: Blob; name: string; width: number; height: number }) => void; isPredicting: () => boolean;
  isInferenceBlocked: () => boolean; hasValidResult: () => boolean; lastLatencyMs: () => number | null;
  onStopped?: () => void; onTrackReset?: () => void; onFrameObsolete?: () => void;
}

export function useMediaSession(input: UseMediaSessionInput) {
  const mode = signal<MediaMode>('none'), videoEl = signal<HTMLVideoElement | undefined>(undefined), videoUrl = signal<string | null>(null);
  const videoFileState = signal<File | null>(null), videoFile = computed(() => videoFileState.get());
  const videoName = signal(''), duration = signal(0), currentTime = signal(0), frameStep = signal(DEFAULT_FRAME_STEP_SEC);
  const playing = signal(false), videoReady = signal(false), seeking = signal(false), awaitingCapture = signal(false);
  const videoErr = signal<string | null>(null), autoDetect = signal(true), videoDims = signal<{ width: number; height: number } | null>(null);
  const frameSynced = signal(false), previewTick = signal(0);
  const camActive = signal(false), camStarting = signal(false), camPaused = signal(false), camErr = signal<string | null>(null);
  const camDims = signal<{ width: number; height: number } | null>(null), fps = signal(0), latencyMs = signal(0);
  const sessionSeq = signal(0), frameSeq = signal(0), lastFrameMeta = signal<FrameMeta | null>(null);
  const canCamera = computed(() => typeof navigator !== 'undefined' && !!navigator.mediaDevices?.getUserMedia);
  const isLiveNow = () => (mode.peek() === 'webcam' && camActive.peek() && !camPaused.peek()) || (mode.peek() === 'video' && playing.peek() && autoDetect.peek());
  const liveStreaming = computed(() => (mode.get() === 'webcam' && camActive.get() && !camPaused.get()) || (mode.get() === 'video' && playing.get() && autoDetect.get()));

  let alive = true, camSeq = 0, captureSeq = 0, videoSeq = 0, camStartMs = 0, camFrameCount = 0, videoFrameCount = 0;
  let pendingForwardStep = false, containerStepKnown = false, initialVideoCaptured = false, waitingForInference = false;
  let lastEmittedVideoTime: number | null = null, lastFrameMediaTime: number | null = null, lastPresentedFrames = -1;
  let rVfcId: number | null = null, rVfcDeltas: number[] = [], stream: MediaStream | null = null, streamTrackCleanups: (() => void)[] = [];
  let frameSentAt = 0, liveTimer: ReturnType<typeof setTimeout> | null = null;
  const tracker = createFpsTracker(10);

  const clearLiveTimer = () => { if (liveTimer !== null) { clearTimeout(liveTimer); liveTimer = null; } };
  const clearFps = () => { tracker.reset(); fps.set(0); latencyMs.set(0); };
  const isCurrentWebcam = (seq: number) => alive && seq === camSeq && mode.peek() === 'webcam';
  const resetVideoTrackState = () => { lastEmittedVideoTime = null; videoFrameCount = 0; lastFrameMeta.set(null); input.onTrackReset?.(); };
  const cancelFrameObserver = () => { if (rVfcId !== null) { (videoEl.peek() as VideoWithFrameCallback | undefined)?.cancelVideoFrameCallback?.(rVfcId); rVfcId = null; } };

  function ensureFrameObserver(el: HTMLVideoElement, seq: number) {
    const v = el as VideoWithFrameCallback;
    if (containerStepKnown || typeof v.requestVideoFrameCallback !== 'function' || rVfcId !== null) return;
    const onVideoFrame = (_now: DOMHighResTimeStamp, meta: VideoFrameCallbackMeta) => {
      rVfcId = null;
      if (!alive || seq !== videoSeq || mode.peek() !== 'video' || containerStepKnown) return;
      if (playing.peek() && lastFrameMediaTime !== null && meta.presentedFrames === lastPresentedFrames + 1) {
        const dt = meta.mediaTime - lastFrameMediaTime;
        if (isValidFrameStep(dt)) {
          rVfcDeltas.push(dt); if (rVfcDeltas.length > 16) rVfcDeltas.shift();
          const est = summarizeFrameDeltas(rVfcDeltas);
          if (est !== null && isValidFrameStep(est)) frameStep.set(est);
        }
      }
      lastFrameMediaTime = meta.mediaTime; lastPresentedFrames = meta.presentedFrames;
      if (alive && seq === videoSeq && mode.peek() === 'video' && !containerStepKnown) rVfcId = v.requestVideoFrameCallback!(onVideoFrame);
    };
    rVfcId = v.requestVideoFrameCallback(onVideoFrame);
  }

  function releaseOwnedStream(owned: MediaStream, ownedCleanups: (() => void)[], targetEl?: HTMLVideoElement) {
    for (const off of ownedCleanups) off();
    stopMediaStream(owned);
    if (targetEl?.srcObject === owned) { targetEl.pause(); targetEl.srcObject = null; }
    if (stream === owned) { stream = null; streamTrackCleanups = []; }
  }

  const scrubThrottle = createFrameThrottle({ minIntervalMs: SCRUB_THROTTLE_MS, onTrigger: () => void captureAndEmit(false) });
  const sameTime = (a: number | undefined, b: number | null) => a !== undefined && b !== null && Math.abs(a - b) <= 0.0005;
  const atCapturedFrame = () => sameTime(videoEl.peek()?.currentTime, lastEmittedVideoTime);
  // A superseded encoder cannot be aborted. Only the current capture may release its throttle.
  const cancelCapture = () => { captureSeq++; waitingForInference = false; awaitingCapture.set(false); scrubThrottle.cancel(); clearLiveTimer(); };
  const beginSeek = () => { cancelCapture(); input.onFrameObsolete?.(); seeking.set(true); awaitingCapture.set(true); if (!autoDetect.peek()) frameSynced.set(false); };
  const discardStaleVideoFrame = () => { awaitingCapture.set(false); if (!atCapturedFrame()) frameSynced.set(false); };

  async function captureAndEmit(live: boolean): Promise<boolean> {
    const el = videoEl.peek(), m = mode.peek();
    if (!alive || !el || m === 'none' || (m === 'video' && (!videoReady.peek() || seeking.peek())) || (m === 'webcam' && (!camActive.peek() || el.readyState < 2))) return false;
    const seq = ++captureSeq, capturedTime = el.currentTime, capturedPerfMs = performance.now();
    if (m === 'video' && !live) awaitingCapture.set(true);
    scrubThrottle.beginFlight();
    try {
      const frame = await captureVideoFrame(el, { mime: 'image/jpeg', quality: live ? 0.88 : 0.94, camera: m === 'webcam' });
      if (!alive || seq !== captureSeq || mode.peek() !== m) return false;
      if (m === 'video') {
        if (el.paused && !sameTime(capturedTime, el.currentTime)) { cancelCapture(); discardStaleVideoFrame(); return false; }
        videoDims.set({ width: frame.width, height: frame.height }); videoErr.set(null); frameSynced.set(true);
        if (!sameTime(capturedTime, lastEmittedVideoTime)) { lastEmittedVideoTime = capturedTime; frameSeq.set((n) => n + 1); lastFrameMeta.set({ frame: ++videoFrameCount, timestampMs: Math.max(0, Math.round(capturedTime * 1000)) }); }
      } else {
        camDims.set({ width: frame.width, height: frame.height }); frameSeq.set((n) => n + 1);
        lastFrameMeta.set({ frame: ++camFrameCount, timestampMs: camStartMs > 0 ? Math.max(0, Math.round(capturedPerfMs - camStartMs)) : 0, cameraMs: frame.cameraMs });
      }
      frameSentAt = performance.now(); waitingForInference = true;
      input.onFrame({ blob: frame.blob, name: m === 'video' ? videoFrameName(videoName.peek(), capturedTime) : 'webcam-live.jpg', width: frame.width, height: frame.height });
      awaitingCapture.set(false);
      queueMicrotask(() => { if (alive && seq === captureSeq && !input.isPredicting() && waitingForInference) settleInferenceTick(); });
      return true;
    } catch (e) {
      if (!alive || seq !== captureSeq) return false;
      awaitingCapture.set(false);
      if (!live) (m === 'video' ? videoErr : camErr).set(e instanceof Error ? e.message : 'Could not read video frame.');
      scrubThrottle.endFlight();
      return false;
    }
  }

  function scheduleNextLiveTick() {
    clearLiveTimer();
    if (!alive || input.isInferenceBlocked() || !isLiveNow() || seeking.peek() || scrubThrottle.inFlight()) return;
    liveTimer = setTimeout(() => {
      liveTimer = null;
      if (!alive || input.isInferenceBlocked() || !isLiveNow() || seeking.peek() || scrubThrottle.inFlight()) return;
      void captureAndEmit(true).then((sent) => { if (!sent && alive && !input.isInferenceBlocked()) scheduleNextLiveTick(); });
    }, LIVE_LOOP_FLOOR_MS);
  }

  function settleInferenceTick() {
    if (!waitingForInference) return;
    waitingForInference = false;
    if (input.isInferenceBlocked()) {
      // endFlight would immediately run a queued pause capture and retry the failed model.
      scrubThrottle.cancel(); clearLiveTimer(); clearFps();
      const m = mode.peek();
      if (m === 'webcam' && camActive.peek() && !camPaused.peek()) { camPaused.set(true); videoEl.peek()?.pause(); }
      else if (m === 'video') { if (playing.peek()) { playing.set(false); videoEl.peek()?.pause(); } discardStaleVideoFrame(); }
      return;
    }
    scrubThrottle.endFlight();
    if (isLiveNow()) {
      if (input.hasValidResult()) { const snap = tracker.record(input.lastLatencyMs() ?? Math.max(0, performance.now() - frameSentAt)); fps.set(snap.fps); latencyMs.set(snap.latencyMs); }
      scheduleNextLiveTick();
    }
  }

  effect(() => { if (!input.isPredicting() && waitingForInference) untrack(settleInferenceTick); });
  const inferenceBlocked = computed(input.isInferenceBlocked);
  effect(() => { if (!inferenceBlocked.get() && liveStreaming.get() && !waitingForInference) untrack(scheduleNextLiveTick); });
  // A replacement model or compute target can unblock an auto-paused preview.
  // Observe only the blocked state so capture completion and failures cannot rearm themselves.
  effect(() => {
    if (!inferenceBlocked.get() && mode.peek() === 'video' && autoDetect.peek() && !playing.peek() && videoReady.peek() && !seeking.peek() && !awaitingCapture.peek() && !frameSynced.peek() && !videoErr.peek())
      untrack(() => scrubThrottle.schedule(true));
  });
  effect(() => {
    const auto = autoDetect.get();
    if (mode.peek() !== 'video') return;
    untrack(() => {
      if (!auto) { const moving = playing.peek() || awaitingCapture.peek(); cancelCapture(); clearFps(); if (moving) { input.onFrameObsolete?.(); frameSynced.set(false); } }
      else if (playing.peek()) { tracker.reset(); scheduleNextLiveTick(); }
      else if (videoReady.peek() && !seeking.peek() && !frameSynced.peek()) scrubThrottle.schedule(true);
    });
  });

  function stopCameraTracksOnly() {
    camSeq++; const el = videoEl.peek();
    if (stream) releaseOwnedStream(stream, streamTrackCleanups, el);
    else { for (const off of streamTrackCleanups) off(); streamTrackCleanups = []; if (el?.srcObject) { el.pause(); el.srcObject = null; } }
    camActive.set(false); camStarting.set(false); camPaused.set(false); camDims.set(null);
  }
  function clearVideoState() {
    videoSeq++; cancelFrameObserver();
    containerStepKnown = initialVideoCaptured = false; lastFrameMediaTime = lastEmittedVideoTime = null; lastPresentedFrames = -1; rVfcDeltas = [];
    const el = videoEl.peek(), old = videoUrl.peek();
    if (el && mode.peek() === 'video') { el.pause(); el.removeAttribute('src'); el.load(); }
    if (old) URL.revokeObjectURL(old);
    videoUrl.set(null); videoFileState.set(null); videoName.set(''); duration.set(0); currentTime.set(0); frameStep.set(DEFAULT_FRAME_STEP_SEC);
    playing.set(false); videoReady.set(false); seeking.set(false); awaitingCapture.set(false); videoErr.set(null); videoDims.set(null); frameSynced.set(false);
  }
  function resetSession(nextMode: MediaMode) {
    cancelCapture(); pendingForwardStep = false; clearFps(); clearVideoState(); stopCameraTracksOnly();
    camErr.set(null); lastFrameMeta.set(null); camStartMs = camFrameCount = videoFrameCount = 0;
    mode.set(nextMode); sessionSeq.set((n) => n + 1); input.onTrackReset?.();
  }
  const stopAll = (notify = false) => { const wasActive = mode.peek() !== 'none'; resetSession('none'); if (notify && wasActive) input.onStopped?.(); };
  function loadVideo(file: File) {
    resetSession('video');
    const seq = ++videoSeq; videoFileState.set(file); videoName.set(file.name); videoUrl.set(URL.createObjectURL(file));
    void probeVideoFrameStep(file).then((step) => { if (alive && seq === videoSeq && mode.peek() === 'video' && step !== null && isValidFrameStep(step)) { containerStepKnown = true; cancelFrameObserver(); frameStep.set(step); } });
  }

  async function startWebcam() {
    resetSession('webcam');
    if (!canCamera.peek()) return camErr.set(describeCameraError(null));
    const seq = ++camSeq; camStarting.set(true);
    try {
      let acquired: MediaStream;
      try { acquired = await navigator.mediaDevices.getUserMedia({ video: { facingMode: 'environment' }, audio: false }); }
      catch (firstErr) {
        if (!isCurrentWebcam(seq)) return;
        if (firstErr instanceof Error && (firstErr.name === 'OverconstrainedError' || firstErr.name === 'ConstraintNotSatisfiedError')) acquired = await navigator.mediaDevices.getUserMedia({ video: true, audio: false });
        else throw firstErr;
      }
      const el = videoEl.peek();
      if (!isCurrentWebcam(seq) || !el) return stopMediaStream(acquired);
      stream = acquired;
      const ownedCleanups = acquired.getTracks().map((track) => {
        const onEnded = () => { if (alive && stream === acquired) { stopCameraTracksOnly(); cancelCapture(); clearFps(); camErr.set('Camera stream ended unexpectedly.'); } };
        track.addEventListener?.('ended', onEnded);
        return () => track.removeEventListener?.('ended', onEnded);
      });
      streamTrackCleanups = ownedCleanups; el.srcObject = acquired;
      try { await el.play(); }
      catch (playErr) { releaseOwnedStream(acquired, ownedCleanups, el); if (!isCurrentWebcam(seq)) return; camActive.set(false); camPaused.set(false); throw playErr; }
      if (!isCurrentWebcam(seq)) return releaseOwnedStream(acquired, ownedCleanups, el);
      if (el.videoWidth > 0 && el.videoHeight > 0) camDims.set({ width: el.videoWidth, height: el.videoHeight });
      camStartMs = performance.now(); camActive.set(true); camPaused.set(false); scheduleNextLiveTick();
    } catch (err) { if (isCurrentWebcam(seq)) camErr.set(describeCameraError(err)); }
    finally { if (alive && seq === camSeq) camStarting.set(false); }
  }

  function toggleCamPause() {
    if (mode.peek() !== 'webcam' || !camActive.peek()) return;
    const el = videoEl.peek(), nextPaused = !camPaused.peek(); camPaused.set(nextPaused);
    if (nextPaused) { clearLiveTimer(); el?.pause(); void captureAndEmit(false); }
    else { clearFps(); void el?.play().catch(() => {}); scheduleNextLiveTick(); }
  }

  function seekTo(sec: number, immediate = false, preserveTracks = false) {
    if (mode.peek() !== 'video') return;
    lastFrameMediaTime = null; lastPresentedFrames = -1;
    const clamped = clampMediaTime(sec, duration.peek()), el = videoEl.peek();
    currentTime.set(clamped);
    if (!el || !Number.isFinite(clamped)) return;
    if (Math.abs(el.currentTime - clamped) > 0.001) { beginSeek(); pendingForwardStep = preserveTracks; if (!preserveTracks) resetVideoTrackState(); el.currentTime = clamped; }
    else if (autoDetect.peek()) scrubThrottle.schedule(immediate);
  }

  function stepFrame(delta: -1 | 1) {
    if (mode.peek() !== 'video' || !videoReady.peek()) return;
    const el = videoEl.peek(); if (el && !el.paused) el.pause();
    playing.set(false); clearLiveTimer();
    seekTo(stepFrameTime(currentTime.peek(), delta, duration.peek(), frameStep.peek()), true, delta === 1);
  }

  function togglePlay() {
    if (mode.peek() !== 'video' || !videoReady.peek()) return;
    const el = videoEl.peek(); if (!el) return;
    if (!el.paused) return el.pause();
    if (duration.peek() > 0 && el.currentTime >= duration.peek() - 0.01) { cancelCapture(); pendingForwardStep = false; resetVideoTrackState(); awaitingCapture.set(true); el.currentTime = 0; currentTime.set(0); }
    clearFps(); void el.play().catch(() => {});
  }

  const syncDims = (v: HTMLVideoElement, target: typeof videoDims) => { if (v.videoWidth > 0 && v.videoHeight > 0) target.set({ width: v.videoWidth, height: v.videoHeight }); };
  const markVideoReady = (v: HTMLVideoElement, captureInitial: boolean, observe: boolean) => {
    const ready = v.videoWidth > 0 && v.readyState >= 2; videoReady.set(ready);
    if (ready && observe) ensureFrameObserver(v, videoSeq);
    if (ready && captureInitial && !initialVideoCaptured) { initialVideoCaptured = true; void captureAndEmit(false); }
  };
  const onVideoStop = () => {
    if (mode.peek() !== 'video') return;
    playing.set(false); previewTick.set((t) => t + 1);
    if (seeking.peek()) return; // The seek already invalidated the capture. Wait for its decoded frame.
    cancelCapture();
    if (!atCapturedFrame()) input.onFrameObsolete?.();
    if (videoReady.peek() && autoDetect.peek() && !untrack(() => input.isInferenceBlocked())) scrubThrottle.schedule(true);
    else discardStaleVideoFrame();
  };

  const onVideo = (fn: (v: HTMLVideoElement) => void) => (e: Event) => { if (mode.peek() === 'video') fn(e.currentTarget as HTMLVideoElement); };
  const videoEvents = {
    onloadedmetadata: (e: Event) => { const v = e.currentTarget as HTMLVideoElement; if (mode.peek() === 'webcam') return syncDims(v, camDims); duration.set(Number.isFinite(v.duration) ? v.duration : 0); syncDims(v, videoDims); markVideoReady(v, false, false); videoErr.set(null); },
    onloadeddata: (e: Event) => { const v = e.currentTarget as HTMLVideoElement; if (mode.peek() === 'webcam') return syncDims(v, camDims); syncDims(v, videoDims); previewTick.set((t) => t + 1); markVideoReady(v, true, true); },
    oncanplay: onVideo((v) => markVideoReady(v, true, false)),
    onseeking: onVideo(() => { if (!seeking.peek()) beginSeek(); }),
    onseeked: onVideo((v) => {
      const wasForward = pendingForwardStep; pendingForwardStep = false;
      if (!wasForward) resetVideoTrackState();
      seeking.set(false); currentTime.set(v.currentTime); videoReady.set(v.videoWidth > 0 && v.readyState >= 2); previewTick.set((t) => t + 1);
      if (!autoDetect.peek()) { frameSynced.set(false); awaitingCapture.set(false); } else if (!playing.peek()) scrubThrottle.schedule(false); else scheduleNextLiveTick();
    }),
    ontimeupdate: onVideo((v) => currentTime.set(v.currentTime)),
    onplay: onVideo((v) => {
      ensureFrameObserver(v, videoSeq); playing.set(true);
      if (autoDetect.peek()) scheduleNextLiveTick(); else { cancelCapture(); input.onFrameObsolete?.(); frameSynced.set(false); }
    }),
    onpause: onVideoStop, onended: onVideoStop,
    onerror: onVideo(() => {
      cancelCapture(); input.onFrameObsolete?.(); videoReady.set(false); seeking.set(false); playing.set(false);
      videoErr.set('This browser could not decode the selected video file. Try an MP4 (H.264) or WebM video.');
    }),
  };

  onWindow('pagehide', () => stopAll(false));
  onCleanup(() => { alive = false; stopAll(false); resetCaptureCanvas(); });

  return {
    mode, videoEl, videoUrl, videoFile, videoName, duration, currentTime, frameStep, playing, videoReady, seeking, awaitingCapture,
    videoErr, autoDetect, videoDims, frameSynced, previewTick, camActive, camStarting, camPaused, camErr, camDims,
    canCamera, liveStreaming, fps, latencyMs, sessionSeq, frameSeq, lastFrameMeta, videoEvents,
    loadVideo, startWebcam, stopWebcam: () => stopAll(true), stopAll, toggleCamPause, seekTo, stepFrame, togglePlay,
    detectCurrentFrame: () => (mode.peek() === 'none' || seeking.peek() ? Promise.resolve(false) : (cancelCapture(), captureAndEmit(false))),
  };
}
export type MediaSession = ReturnType<typeof useMediaSession>;
