// Pure helpers for Playground local video scrubbing, live webcam capture, and container frame-step probing (WebM/MP4).
export const VIDEO_ACCEPT = 'video/mp4,video/webm,video/quicktime,.mp4,.webm,.mov';
export const PLAYGROUND_ACCEPT = `image/*,${VIDEO_ACCEPT}`;
export const DEFAULT_FRAME_STEP_SEC = 1 / 30;
export const SCRUB_THROTTLE_MS = 120;
export const LIVE_LOOP_FLOOR_MS = 30;
export const MIN_FRAME_STEP_SEC = 1 / 240;
export const MAX_FRAME_STEP_SEC = 2.0;

export interface FrameThrottleOptions {
  minIntervalMs: number; onTrigger: () => void; now?: () => number;
  setTimer?: (fn: () => void, ms: number) => ReturnType<typeof setTimeout>; clearTimer?: (id: ReturnType<typeof setTimeout>) => void;
}
export interface FrameThrottle { schedule: (immediate?: boolean) => void; beginFlight: () => void; endFlight: () => void; inFlight: () => boolean; cancel: () => void }
export interface FpsSnapshot { fps: number; latencyMs: number }
export interface FpsTracker { record: (latencyMs: number, atMs?: number) => FpsSnapshot; reset: () => void; snapshot: () => FpsSnapshot }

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
  if (targetIdx === curIdx && deltaFrames > 0) return round4(cur);
  return round4(clampMediaTime(targetIdx * step + Math.min(0.002, step * 0.1), duration));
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
  if (!stream) return;
  for (const track of stream.getTracks()) { try { track.stop(); } catch { /* already stopped */ } }
}

const ERR_DENIED = 'Camera permission was denied. Allow camera access in your browser settings and try again.';
const ERR_NOT_FOUND = 'No camera was found on this device.';
const ERR_BUSY = 'The camera is already in use by another application or could not be opened.';
const ERR_CONSTRAINTS = 'No camera matched the requested video constraints.';
const CAMERA_ERRORS: Record<string, string> = {
  NotAllowedError: ERR_DENIED, PermissionDeniedError: ERR_DENIED, SecurityError: ERR_DENIED,
  NotFoundError: ERR_NOT_FOUND, DevicesNotFoundError: ERR_NOT_FOUND,
  NotReadableError: ERR_BUSY, TrackStartError: ERR_BUSY,
  OverconstrainedError: ERR_CONSTRAINTS, ConstraintNotSatisfiedError: ERR_CONSTRAINTS,
};

export function describeCameraError(err: unknown): string {
  if (err == null) return 'Camera access is unavailable in this browser or context (requires HTTPS or localhost with camera support).';
  const name = err instanceof Error ? err.name : typeof err === 'object' && 'name' in err ? String((err as { name: unknown }).name) : '';
  return CAMERA_ERRORS[name] ?? (err instanceof Error && err.message ? err.message : 'Could not start the camera.');
}

export function createFrameThrottle(opts: FrameThrottleOptions): FrameThrottle {
  const now = opts.now ?? (() => performance.now());
  const setTimer = opts.setTimer ?? ((fn, ms) => setTimeout(fn, ms));
  const clearTimer = opts.clearTimer ?? ((id) => clearTimeout(id));
  const minInterval = Math.max(0, opts.minIntervalMs);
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
    schedule: (immediate = false) => armTrailing(immediate),
    beginFlight: () => { flight = true; },
    endFlight() { if (!flight) return; flight = false; if (pending) { const imm = pendingImmediate; pending = pendingImmediate = false; armTrailing(imm); } },
    inFlight: () => flight,
    cancel: () => { clearPendingTimer(); flight = pending = pendingImmediate = false; },
  };
}

export function createFpsTracker(windowSize = 10): FpsTracker {
  const cap = Math.max(2, windowSize), stamps: number[] = [], latencies: number[] = [];
  const compute = (): FpsSnapshot => {
    if (!latencies.length) return { fps: 0, latencyMs: 0 };
    const avgLatency = latencies.reduce((a, b) => a + b, 0) / latencies.length;
    const span = stamps.length >= 2 ? stamps[stamps.length - 1]! - stamps[0]! : 0;
    return { fps: Math.round((span > 0 ? ((stamps.length - 1) * 1000) / span : 0) * 10) / 10, latencyMs: Math.round(avgLatency * 10) / 10 };
  };
  return {
    record(latencyMs: number, atMs = performance.now()) {
      stamps.push(atMs); latencies.push(Number.isFinite(latencyMs) && latencyMs >= 0 ? latencyMs : 0);
      if (stamps.length > cap) stamps.shift();
      if (latencies.length > cap) latencies.shift();
      return compute();
    },
    reset: () => { stamps.length = latencies.length = 0; },
    snapshot: compute,
  };
}

let captureCanvas: HTMLCanvasElement | null = null;
export function resetCaptureCanvas(): void { if (captureCanvas) { captureCanvas.width = captureCanvas.height = 0; captureCanvas = null; } }

export async function captureVideoFrame(video: HTMLVideoElement, opts: { mime?: 'image/jpeg' | 'image/png'; quality?: number } = {}): Promise<{ blob: Blob; width: number; height: number }> {
  const { videoWidth: width, videoHeight: height } = video;
  if (!width || !height || video.readyState < 2) throw new Error('Video frame is not ready yet.');
  captureCanvas ??= document.createElement('canvas');
  if (captureCanvas.width !== width || captureCanvas.height !== height) { captureCanvas.width = width; captureCanvas.height = height; }
  const ctx = captureCanvas.getContext('2d');
  if (!ctx) throw new Error('2D canvas is unavailable in this browser.');
  ctx.drawImage(video, 0, 0, width, height);
  const blob = await new Promise<Blob>((resolve, reject) =>
    captureCanvas!.toBlob((b) => (b ? resolve(b) : reject(new Error('Could not encode video frame.'))), opts.mime ?? 'image/jpeg', opts.quality ?? 0.92),
  );
  return { blob, width, height };
}

// --- Zero-dependency container header probe for local video frame duration (WebM/Matroska & MP4/MOV) ---

const HEAD_PROBE_BYTES = 512 * 1024, MAX_MOOV_BYTES = 2 * 1024 * 1024, MAX_TOP_BOXES = 64;
const ID_SEGMENT = 0x18538067, ID_INFO = 0x1549a966, ID_TIMESTAMP_SCALE = 0x2ad7b1, ID_TRACKS = 0x1654ae6b;
const ID_TRACK_ENTRY = 0xae, ID_TRACK_NUMBER = 0xd7, ID_TRACK_TYPE = 0x83, ID_DEFAULT_DURATION = 0x23e383;
const ID_CLUSTER = 0x1f43b675, ID_CLUSTER_TIMESTAMP = 0xe7, ID_SIMPLE_BLOCK = 0xa3, ID_BLOCK_GROUP = 0xa0, ID_BLOCK = 0xa1;
const EBML_TERMINATORS = new Set([0x1a45dfa3, ID_SEGMENT, ID_INFO, ID_TRACKS, ID_CLUSTER, 0x114d9b74, 0x1c53bb6b, 0x1043a770, 0x1254c367, 0x1941a469]);
const ISO_BMFF_BOXES = new Set(['ftyp', 'moov', 'mdat', 'free', 'wide', 'skip']);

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
  for (let len = 1, mask = 0x80; mask >= 0x10; len++, mask >>= 1) {
    if (buf[pos]! & mask) return pos + len <= end ? { id: readUintBe(buf, pos, len), next: pos + len } : null;
  }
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
  if (buf.length < 4 || buf[0] !== 0x1a || buf[1] !== 0x45 || buf[2] !== 0xdf || buf[3] !== 0xa3) return null;
  let timestampScale = 1_000_000, videoTrack: number | null = null, defaultDurationNs: number | null = null;
  const timestamps: number[] = [];

  walkEbml(buf, 0, buf.length, {}, (id, segStart, segEnd) => {
    if (id !== ID_SEGMENT) return;
    for (let sp = segStart; sp < segEnd;) {
      const sId = readEbmlId(buf, sp, segEnd);
      if (!sId) break;
      const sSz = readEbmlSize(buf, sId.next, segEnd);
      if (!sSz) break;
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
  for (let pos = start; pos < end;) {
    const box = readBox(buf, pos, end);
    if (!box || box.end <= pos || fn(box) === false) break;
    pos = box.end;
  }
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
        } else if (mb.type === 'minf') {
          walkBoxes(buf, mb.bodyStart, mb.end, (stbl) => {
            if (stbl.type === 'stbl') walkBoxes(buf, stbl.bodyStart, stbl.end, (sb) => { if (sb.type === 'stts') sampleDelta = parseSttsDelta(buf, sb.bodyStart, sb.end); });
          });
        }
      });
      if (isVideo && timescale > 0 && sampleDelta !== null && isValidFrameStep(sampleDelta / timescale)) { found = sampleDelta / timescale; return false; }
    });
    if (found !== null) return false;
  });
  return found;
}

export function parseMp4FrameStep(buf: Uint8Array): number | null {
  let found: number | null = null;
  walkBoxes(buf, 0, buf.length, (box) => {
    if (box.type === 'moov') { const step = parseMoovFrameStep(buf, box.bodyStart, box.end); if (step !== null) { found = step; return false; } }
  });
  return found;
}

export async function probeVideoFrameStep(file: Blob): Promise<number | null> {
  try {
    if (!file || file.size < 8) return null;
    const head = new Uint8Array(await file.slice(0, Math.min(file.size, HEAD_PROBE_BYTES)).arrayBuffer());
    if (head.length >= 4 && head[0] === 0x1a && head[1] === 0x45 && head[2] === 0xdf && head[3] === 0xa3) return parseWebmFrameStep(head);
    if (head.length < 8 || !ISO_BMFF_BOXES.has(readFourCC(head, 4))) return null;
    const fromHead = parseMp4FrameStep(head);
    if (fromHead !== null || file.size <= head.length) return fromHead;
    for (let i = 0, offset = 0; i < MAX_TOP_BOXES && offset + 8 <= file.size; i++) {
      const hdr = new Uint8Array(await file.slice(offset, Math.min(file.size, offset + 16)).arrayBuffer());
      const box = readBox(hdr, 0, hdr.length, file.size - offset);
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
