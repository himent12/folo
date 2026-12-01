// Pure helpers for Playground local video frame scrubbing and live webcam detection.
export const VIDEO_ACCEPT = 'video/mp4,video/webm,video/quicktime,.mp4,.webm,.mov';
export const PLAYGROUND_ACCEPT = `image/*,${VIDEO_ACCEPT}`;
export const DEFAULT_FRAME_STEP_SEC = 1 / 30;
export const SCRUB_THROTTLE_MS = 120;
export const LIVE_LOOP_FLOOR_MS = 30;

export interface FrameThrottleOptions {
  minIntervalMs: number;
  onTrigger: () => void;
  now?: () => number;
  setTimer?: (fn: () => void, ms: number) => ReturnType<typeof setTimeout>;
  clearTimer?: (id: ReturnType<typeof setTimeout>) => void;
}
export interface FrameThrottle { schedule: (immediate?: boolean) => void; beginFlight: () => void; endFlight: () => void; inFlight: () => boolean; cancel: () => void }
export interface FpsSnapshot { fps: number; latencyMs: number }
export interface FpsTracker { record: (latencyMs: number, atMs?: number) => FpsSnapshot; reset: () => void; snapshot: () => FpsSnapshot }

const safeStep = (step: number) => (Number.isFinite(step) && step > 0 ? step : DEFAULT_FRAME_STEP_SEC);
const boundaryTol = (step: number) => Math.min(0.00075, step * 0.15);
const round4 = (n: number) => Math.round(n * 10_000) / 10_000;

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
  const step = safeStep(frameStep);
  const idx = Math.floor((sec + boundaryTol(step)) / step) + 1;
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
    endFlight() {
      if (!flight) return;
      flight = false;
      if (pending) { const imm = pendingImmediate; pending = pendingImmediate = false; armTrailing(imm); }
    },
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
      stamps.push(atMs);
      latencies.push(Number.isFinite(latencyMs) && latencyMs >= 0 ? latencyMs : 0);
      if (stamps.length > cap) stamps.shift();
      if (latencies.length > cap) latencies.shift();
      return compute();
    },
    reset: () => { stamps.length = latencies.length = 0; },
    snapshot: compute,
  };
}

let captureCanvas: HTMLCanvasElement | null = null;
export function resetCaptureCanvas(): void {
  if (captureCanvas) { captureCanvas.width = captureCanvas.height = 0; captureCanvas = null; }
}

export async function captureVideoFrame(
  video: HTMLVideoElement,
  opts: { mime?: 'image/jpeg' | 'image/png'; quality?: number } = {},
): Promise<{ blob: Blob; width: number; height: number }> {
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
