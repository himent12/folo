// Reactive session controller for Playground Local Video Frame Scrubber and Live Webcam Detection.
import { computed, effect, onCleanup, onWindow, signal, untrack } from 'fw';
import {
  captureVideoFrame,
  clampMediaTime,
  createFpsTracker,
  createFrameThrottle,
  DEFAULT_FRAME_STEP_SEC,
  describeCameraError,
  LIVE_LOOP_FLOOR_MS,
  resetCaptureCanvas,
  SCRUB_THROTTLE_MS,
  stepFrameTime,
  stopMediaStream,
  videoFrameName,
} from './media';
import { isValidFrameStep, probeVideoFrameStep, summarizeFrameDeltas } from './videoMeta';

interface VideoFrameCallbackMeta { mediaTime: number; presentedFrames: number }
type VideoWithFrameCallback = HTMLVideoElement & {
  requestVideoFrameCallback?: (cb: (now: DOMHighResTimeStamp, meta: VideoFrameCallbackMeta) => void) => number;
  cancelVideoFrameCallback?: (id: number) => void;
};

export type MediaMode = 'none' | 'video' | 'webcam';
export interface MediaFramePayload { blob: Blob; name: string; width: number; height: number }
export interface UseMediaSessionInput {
  onFrame: (frame: MediaFramePayload) => void;
  isPredicting: () => boolean;
  isInferenceBlocked: () => boolean;
  hasValidResult: () => boolean;
  lastLatencyMs: () => number | null;
  onStopped?: () => void;
  onTrackReset?: () => void;
}

export function useMediaSession(input: UseMediaSessionInput) {
  const mode = signal<MediaMode>('none');
  const videoEl = signal<HTMLVideoElement | undefined>(undefined);
  const videoUrl = signal<string | null>(null);
  const videoName = signal('');
  const duration = signal(0);
  const currentTime = signal(0);
  const frameStep = signal(DEFAULT_FRAME_STEP_SEC);
  const playing = signal(false);
  const videoReady = signal(false);
  const seeking = signal(false);
  const awaitingCapture = signal(false);
  const videoErr = signal<string | null>(null);
  const autoDetect = signal(true);
  const videoDims = signal<{ width: number; height: number } | null>(null);
  const frameSynced = signal(false);
  const previewTick = signal(0);
  const camActive = signal(false);
  const camStarting = signal(false);
  const camPaused = signal(false);
  const camErr = signal<string | null>(null);
  const camDims = signal<{ width: number; height: number } | null>(null);
  const fps = signal(0);
  const latencyMs = signal(0);
  const sessionSeq = signal(0);
  const frameSeq = signal(0);
  const lastFrameMeta = signal<{ frame: number; timestampMs: number } | null>(null);

  const canCamera = computed(() => typeof navigator !== 'undefined' && !!navigator.mediaDevices?.getUserMedia);
  const isLiveNow = () => (mode.peek() === 'webcam' && camActive.peek() && !camPaused.peek()) || (mode.peek() === 'video' && playing.peek() && autoDetect.peek());
  const liveStreaming = computed(() => (mode.get() === 'webcam' && camActive.get() && !camPaused.get()) || (mode.get() === 'video' && playing.get() && autoDetect.get()));

  let alive = true, camSeq = 0, captureSeq = 0, videoSeq = 0, camStartMs = 0, camFrameCount = 0, videoFrameCount = 0;
  let pendingForwardStep = false, containerStepKnown = false, initialVideoCaptured = false, waitingForInference = false;
  let lastEmittedVideoTime: number | null = null, lastFrameMediaTime: number | null = null, lastPresentedFrames = -1;
  let rVfcId: number | null = null, rVfcDeltas: number[] = [];
  let stream: MediaStream | null = null, streamTrackCleanups: (() => void)[] = [];
  let frameSentAt = 0, liveTimer: ReturnType<typeof setTimeout> | null = null;
  const tracker = createFpsTracker(10);

  const clearLiveTimer = () => { if (liveTimer !== null) { clearTimeout(liveTimer); liveTimer = null; } };
  const clearFps = () => { tracker.reset(); fps.set(0); latencyMs.set(0); };
  const resetTelemetry = () => { clearFps(); waitingForInference = false; clearLiveTimer(); };
  const isCurrentWebcam = (seq: number) => alive && seq === camSeq && mode.peek() === 'webcam';
  const resetVideoTrackState = () => { lastEmittedVideoTime = null; videoFrameCount = 0; lastFrameMeta.set(null); input.onTrackReset?.(); };
  const cancelFrameObserver = () => {
    if (rVfcId !== null) { (videoEl.peek() as VideoWithFrameCallback | undefined)?.cancelVideoFrameCallback?.(rVfcId); rVfcId = null; }
  };

  function ensureFrameObserver(el: HTMLVideoElement, seq: number) {
    const v = el as VideoWithFrameCallback;
    if (containerStepKnown || typeof v.requestVideoFrameCallback !== 'function' || rVfcId !== null) return;
    const onVideoFrame = (_now: DOMHighResTimeStamp, meta: VideoFrameCallbackMeta) => {
      rVfcId = null;
      if (!alive || seq !== videoSeq || mode.peek() !== 'video' || containerStepKnown) return;
      if (playing.peek() && lastFrameMediaTime !== null && meta.presentedFrames === lastPresentedFrames + 1) {
        const dt = meta.mediaTime - lastFrameMediaTime;
        if (isValidFrameStep(dt)) {
          rVfcDeltas.push(dt);
          if (rVfcDeltas.length > 16) rVfcDeltas.shift();
          const est = summarizeFrameDeltas(rVfcDeltas);
          if (est !== null && isValidFrameStep(est)) frameStep.set(est);
        }
      }
      lastFrameMediaTime = meta.mediaTime;
      lastPresentedFrames = meta.presentedFrames;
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

  async function captureAndEmit(live: boolean): Promise<boolean> {
    const el = videoEl.peek(), m = mode.peek();
    if (!alive || !el || m === 'none' || (m === 'video' && (!videoReady.peek() || seeking.peek())) || (m === 'webcam' && (!camActive.peek() || el.readyState < 2))) return false;
    const seq = ++captureSeq, capturedTime = el.currentTime, capturedPerfMs = performance.now();
    scrubThrottle.beginFlight();
    try {
      const frame = await captureVideoFrame(el, { mime: 'image/jpeg', quality: live ? 0.88 : 0.94 });
      if (!alive || seq !== captureSeq || mode.peek() !== m) { scrubThrottle.endFlight(); return false; }
      if (m === 'video') {
        videoDims.set({ width: frame.width, height: frame.height });
        frameSynced.set(true);
        if (lastEmittedVideoTime === null || Math.abs(capturedTime - lastEmittedVideoTime) > 0.0005) {
          lastEmittedVideoTime = capturedTime;
          frameSeq.set((n) => n + 1);
          lastFrameMeta.set({ frame: ++videoFrameCount, timestampMs: Math.max(0, Math.round(capturedTime * 1000)) });
        }
      } else {
        camDims.set({ width: frame.width, height: frame.height });
        frameSeq.set((n) => n + 1);
        lastFrameMeta.set({ frame: ++camFrameCount, timestampMs: camStartMs > 0 ? Math.max(0, Math.round(capturedPerfMs - camStartMs)) : 0 });
      }
      frameSentAt = performance.now();
      waitingForInference = true;
      input.onFrame({ blob: frame.blob, name: m === 'video' ? videoFrameName(videoName.peek(), capturedTime) : 'webcam-live.jpg', width: frame.width, height: frame.height });
      awaitingCapture.set(false);
      queueMicrotask(() => { if (alive && seq === captureSeq && !input.isPredicting() && waitingForInference) settleInferenceTick(); });
      return true;
    } catch (e) {
      scrubThrottle.endFlight();
      if (!alive || seq !== captureSeq) return false;
      if (!live) (m === 'video' ? videoErr : camErr).set(e instanceof Error ? e.message : 'Could not read video frame.');
      return false;
    }
  }

  function scheduleNextLiveTick() {
    clearLiveTimer();
    if (!alive || input.isInferenceBlocked() || !isLiveNow() || waitingForInference) return;
    liveTimer = setTimeout(() => {
      liveTimer = null;
      if (!alive || input.isInferenceBlocked() || !isLiveNow() || waitingForInference) return;
      void captureAndEmit(true).then((sent) => { if (!sent && alive && !input.isInferenceBlocked()) scheduleNextLiveTick(); });
    }, LIVE_LOOP_FLOOR_MS);
  }

  function settleInferenceTick() {
    if (!waitingForInference) return;
    waitingForInference = false;
    scrubThrottle.endFlight();
    if (input.isInferenceBlocked()) {
      clearLiveTimer();
      clearFps();
      const m = mode.peek();
      if (m === 'webcam' && camActive.peek() && !camPaused.peek()) { camPaused.set(true); videoEl.peek()?.pause(); }
      else if (m === 'video' && playing.peek()) { playing.set(false); videoEl.peek()?.pause(); }
      return;
    }
    if (isLiveNow()) {
      if (input.hasValidResult()) {
        const snap = tracker.record(input.lastLatencyMs() ?? Math.max(0, performance.now() - frameSentAt));
        fps.set(snap.fps);
        latencyMs.set(snap.latencyMs);
      }
      scheduleNextLiveTick();
    }
  }

  effect(() => { if (!input.isPredicting() && waitingForInference) untrack(settleInferenceTick); });
  effect(() => { if (!input.isInferenceBlocked() && liveStreaming.get() && !waitingForInference) untrack(scheduleNextLiveTick); });
  effect(() => {
    const auto = autoDetect.get();
    if (mode.peek() !== 'video') return;
    untrack(() => {
      if (!auto) {
        if (playing.peek() || awaitingCapture.peek()) { captureSeq++; frameSynced.set(false); }
        clearLiveTimer();
        scrubThrottle.cancel();
        clearFps();
      } else if (playing.peek()) { tracker.reset(); scheduleNextLiveTick(); }
      else if (videoReady.peek() && !seeking.peek() && !frameSynced.peek()) scrubThrottle.schedule(true);
    });
  });

  function stopCameraTracksOnly() {
    camSeq++;
    for (const off of streamTrackCleanups) off();
    streamTrackCleanups = [];
    stopMediaStream(stream);
    stream = null;
    const el = videoEl.peek();
    if (el?.srcObject) { el.pause(); el.srcObject = null; }
    camActive.set(false);
    camStarting.set(false);
    camPaused.set(false);
    camDims.set(null);
  }

  function clearVideoState() {
    videoSeq++;
    cancelFrameObserver();
    containerStepKnown = initialVideoCaptured = false;
    lastFrameMediaTime = lastEmittedVideoTime = null;
    lastPresentedFrames = -1;
    rVfcDeltas = [];
    const el = videoEl.peek();
    if (el && mode.peek() === 'video') {
      el.pause();
      el.removeAttribute('src');
      el.load();
    }
    const old = videoUrl.peek();
    if (old) URL.revokeObjectURL(old);
    videoUrl.set(null);
    videoName.set('');
    duration.set(0);
    currentTime.set(0);
    frameStep.set(DEFAULT_FRAME_STEP_SEC);
    playing.set(false);
    videoReady.set(false);
    seeking.set(false);
    awaitingCapture.set(false);
    videoErr.set(null);
    videoDims.set(null);
    frameSynced.set(false);
  }

  function resetSession(nextMode: MediaMode) {
    captureSeq++;
    pendingForwardStep = false;
    scrubThrottle.cancel();
    resetTelemetry();
    clearVideoState();
    stopCameraTracksOnly();
    camErr.set(null);
    lastFrameMeta.set(null);
    camStartMs = camFrameCount = videoFrameCount = 0;
    mode.set(nextMode);
    sessionSeq.set((n) => n + 1);
    input.onTrackReset?.();
  }

  function stopAll(notify = false) {
    const wasActive = mode.peek() !== 'none';
    resetSession('none');
    if (notify && wasActive) input.onStopped?.();
  }

  function loadVideo(file: File) {
    resetSession('video');
    const seq = ++videoSeq;
    videoName.set(file.name);
    videoUrl.set(URL.createObjectURL(file));
    void probeVideoFrameStep(file).then((step) => {
      if (!alive || seq !== videoSeq || mode.peek() !== 'video' || step === null || !isValidFrameStep(step)) return;
      containerStepKnown = true;
      cancelFrameObserver();
      frameStep.set(step);
    });
  }

  async function startWebcam() {
    resetSession('webcam');
    if (!canCamera.peek()) return camErr.set(describeCameraError(null));
    const seq = ++camSeq;
    camStarting.set(true);
    try {
      let acquired: MediaStream;
      try { acquired = await navigator.mediaDevices.getUserMedia({ video: { facingMode: 'environment' }, audio: false }); }
      catch (firstErr) {
        if (!isCurrentWebcam(seq)) return;
        if (firstErr instanceof Error && (firstErr.name === 'OverconstrainedError' || firstErr.name === 'ConstraintNotSatisfiedError')) {
          acquired = await navigator.mediaDevices.getUserMedia({ video: true, audio: false });
        } else throw firstErr;
      }
      const el = videoEl.peek();
      if (!isCurrentWebcam(seq) || !el) return stopMediaStream(acquired);

      stream = acquired;
      const ownedCleanups = acquired.getTracks().map((track) => {
        const onEnded = () => { if (alive && stream === acquired) { stopCameraTracksOnly(); resetTelemetry(); camErr.set('Camera stream ended unexpectedly.'); } };
        track.addEventListener?.('ended', onEnded);
        return () => track.removeEventListener?.('ended', onEnded);
      });
      streamTrackCleanups = ownedCleanups;
      el.srcObject = acquired;
      try { await el.play(); }
      catch (playErr) {
        releaseOwnedStream(acquired, ownedCleanups, el);
        if (!isCurrentWebcam(seq)) return;
        camActive.set(false); camPaused.set(false);
        throw playErr;
      }
      if (!isCurrentWebcam(seq)) return releaseOwnedStream(acquired, ownedCleanups, el);
      if (el.videoWidth > 0 && el.videoHeight > 0) camDims.set({ width: el.videoWidth, height: el.videoHeight });
      camStartMs = performance.now();
      camActive.set(true); camPaused.set(false);
      scheduleNextLiveTick();
    } catch (err) {
      if (isCurrentWebcam(seq)) camErr.set(describeCameraError(err));
    } finally {
      if (alive && seq === camSeq) camStarting.set(false);
    }
  }

  function toggleCamPause() {
    if (mode.peek() !== 'webcam' || !camActive.peek()) return;
    const el = videoEl.peek(), nextPaused = !camPaused.peek();
    camPaused.set(nextPaused);
    if (nextPaused) { clearLiveTimer(); el?.pause(); void captureAndEmit(false); }
    else { clearFps(); void el?.play().catch(() => {}); scheduleNextLiveTick(); }
  }

  function seekTo(sec: number, immediate = false, preserveTracks = false) {
    if (mode.peek() !== 'video') return;
    lastFrameMediaTime = null;
    lastPresentedFrames = -1;
    const clamped = clampMediaTime(sec, duration.peek());
    currentTime.set(clamped);
    const el = videoEl.peek();
    if (!el || !Number.isFinite(clamped)) return;
    if (Math.abs(el.currentTime - clamped) > 0.001) {
      captureSeq++; seeking.set(true); awaitingCapture.set(true); pendingForwardStep = preserveTracks;
      if (!preserveTracks) resetVideoTrackState();
      if (!autoDetect.peek()) frameSynced.set(false);
      el.currentTime = clamped;
    } else if (autoDetect.peek()) scrubThrottle.schedule(immediate);
  }

  function stepFrame(delta: -1 | 1) {
    if (mode.peek() !== 'video' || !videoReady.peek()) return;
    const el = videoEl.peek();
    if (el && !el.paused) el.pause();
    playing.set(false);
    clearLiveTimer();
    seekTo(stepFrameTime(currentTime.peek(), delta, duration.peek(), frameStep.peek()), true, delta === 1);
  }

  function togglePlay() {
    if (mode.peek() !== 'video' || !videoReady.peek()) return;
    const el = videoEl.peek();
    if (!el) return;
    if (!el.paused) return el.pause();
    if (duration.peek() > 0 && el.currentTime >= duration.peek() - 0.01) {
      captureSeq++; pendingForwardStep = false; resetVideoTrackState(); awaitingCapture.set(true);
      el.currentTime = 0; currentTime.set(0);
    }
    clearFps();
    if (!autoDetect.peek()) { captureSeq++; frameSynced.set(false); }
    void el.play().catch(() => {});
  }

  const syncDims = (v: HTMLVideoElement, target: typeof videoDims) => {
    if (v.videoWidth > 0 && v.videoHeight > 0) target.set({ width: v.videoWidth, height: v.videoHeight });
  };
  const markVideoReady = (v: HTMLVideoElement, captureInitial: boolean, observe: boolean) => {
    const ready = v.videoWidth > 0 && v.readyState >= 2;
    videoReady.set(ready);
    if (ready && observe) ensureFrameObserver(v, videoSeq);
    if (ready && captureInitial && !initialVideoCaptured) { initialVideoCaptured = true; void captureAndEmit(false); }
  };
  const onVideoStop = () => {
    if (mode.peek() !== 'video') return;
    playing.set(false); clearLiveTimer(); previewTick.set((t) => t + 1);
    if (videoReady.peek() && autoDetect.peek() && !untrack(() => input.isInferenceBlocked())) scrubThrottle.schedule(true);
    else if (!autoDetect.peek()) frameSynced.set(false);
  };

  const videoEvents = {
    onloadedmetadata: (e: Event & { currentTarget: HTMLVideoElement }) => {
      const v = e.currentTarget;
      if (mode.peek() === 'webcam') return syncDims(v, camDims);
      duration.set(Number.isFinite(v.duration) ? v.duration : 0);
      syncDims(v, videoDims);
      markVideoReady(v, false, false);
      videoErr.set(null);
    },
    onloadeddata: (e: Event & { currentTarget: HTMLVideoElement }) => {
      const v = e.currentTarget;
      if (mode.peek() === 'webcam') return syncDims(v, camDims);
      syncDims(v, videoDims);
      previewTick.set((t) => t + 1);
      markVideoReady(v, true, true);
    },
    oncanplay: (e: Event & { currentTarget: HTMLVideoElement }) => {
      if (mode.peek() === 'video') markVideoReady(e.currentTarget, true, false);
    },
    onseeking: () => { if (mode.peek() === 'video') { captureSeq++; seeking.set(true); awaitingCapture.set(true); } },
    onseeked: (e: Event & { currentTarget: HTMLVideoElement }) => {
      if (mode.peek() !== 'video') return;
      const v = e.currentTarget, wasForward = pendingForwardStep;
      pendingForwardStep = false;
      if (!wasForward) resetVideoTrackState();
      seeking.set(false); currentTime.set(v.currentTime);
      videoReady.set(v.videoWidth > 0 && v.readyState >= 2);
      previewTick.set((t) => t + 1);
      if (autoDetect.peek() && !playing.peek()) scrubThrottle.schedule(false);
      else if (!autoDetect.peek()) frameSynced.set(false);
    },
    ontimeupdate: (e: Event & { currentTarget: HTMLVideoElement }) => { if (mode.peek() === 'video') currentTime.set(e.currentTarget.currentTime); },
    onplay: (e: Event & { currentTarget: HTMLVideoElement }) => {
      if (mode.peek() !== 'video') return;
      ensureFrameObserver(e.currentTarget, videoSeq);
      playing.set(true);
      if (autoDetect.peek()) scheduleNextLiveTick();
      else { captureSeq++; frameSynced.set(false); }
    },
    onpause: onVideoStop,
    onended: onVideoStop,
    onerror: () => {
      if (mode.peek() !== 'video') return;
      videoReady.set(false);
      seeking.set(false);
      awaitingCapture.set(false);
      playing.set(false);
      clearLiveTimer();
      videoErr.set('This browser could not decode the selected video file. Try an MP4 (H.264) or WebM video.');
    },
  };

  onWindow('pagehide', () => stopAll(false));
  onCleanup(() => { alive = false; stopAll(false); resetCaptureCanvas(); });

  return {
    mode, videoEl, videoUrl, videoName, duration, currentTime, frameStep, playing, videoReady, seeking, awaitingCapture,
    videoErr, autoDetect, videoDims, frameSynced, previewTick, camActive, camStarting, camPaused, camErr, camDims,
    canCamera, liveStreaming, fps, latencyMs, sessionSeq, frameSeq, lastFrameMeta, videoEvents,
    loadVideo, startWebcam, stopWebcam: () => stopAll(true), stopAll, toggleCamPause, seekTo, stepFrame, togglePlay,
    detectCurrentFrame: (): Promise<boolean> => (mode.peek() === 'none' ? Promise.resolve(false) : (scrubThrottle.cancel(), captureAndEmit(false))),
  };
}

export type MediaSession = ReturnType<typeof useMediaSession>;
