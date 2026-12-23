// End-to-end Vitest orchestration tests for video scanning, looped stress, labeling/training handoff, and matched eval.
import { afterEach, describe, expect, it, vi } from 'vitest';
import { MockApi } from '$lib/api/mock';
import type { ScoredBox } from '$lib/api/types';
import type { BrowserEngine, Detector, FoloTrackInputBox, Tracker } from '$lib/inference/browser';
import { DEFAULT_DHASH_THRESHOLD, dhashRgba, formatDhash, hammingDistance } from './dhash';
import { createLoopedStressSource, createSyntheticVideoSource, type SyntheticVideoSource } from './fixtures';
import {
  ReservedTestUploadConflictError,
  UnreviewedTestHoldoutError,
  buildFineTuneTrainConfig,
  buildVideoDatasetRequest,
  evaluateBeforeAfterModels,
  exportReviewedVideoDataset,
  startConfirmedFineTune,
  toUploadMeta,
  uploadVideoSelectionToJob,
  waitForTrainingRun,
} from './handoff';
import { framesAreNearDuplicates } from './ranking';
import {
  createHtmlVideoFrameSource,
  createServerFrameDetector,
  createWasmFrameDetector,
  encodeRgbaToBmp24,
  scanVideoClips,
  uniqueClipName,
  type DecodedVideoFrame,
  type FrameDetector,
  type ScanProgress,
  type SelectedVideoFrame,
} from './scanner';
import { boxIoU } from './signals';

afterEach(() => {
  vi.useRealTimers();
  vi.restoreAllMocks();
});

/** Lightweight deterministic ByteTrack stub tracking `reset()` and `free()` calls. */
function makeStubTracker(): { tracker: Tracker; resets: number; freed: number; resetCount: () => number; freeCount: () => number } {
  let nextId = 1;
  let resets = 0;
  let freed = 0;
  let frameId = 0;
  let prev: { id: number; box: FoloTrackInputBox; hits: number }[] = [];

  const tracker: Tracker = {
    update(boxes) {
      frameId++;
      const usedPrev = new Set<number>();
      const out = boxes.map((b) => {
        let bestIdx = -1;
        let bestIou = 0.2;
        for (let i = 0; i < prev.length; i++) {
          if (usedPrev.has(i) || prev[i]!.box.class !== b.class) continue;
          const overlap = boxIoU(prev[i]!.box, b);
          if (overlap >= bestIou) { bestIou = overlap; bestIdx = i; }
        }
        if (bestIdx >= 0) {
          usedPrev.add(bestIdx);
          const hit = prev[bestIdx]!;
          return { ...b, name: b.name ?? `cls_${b.class}`, track_id: hit.id, age: 1, hits: hit.hits + 1, state: 'tracked' as const };
        }
        return { ...b, name: b.name ?? `cls_${b.class}`, track_id: nextId++, age: 1, hits: 1, state: 'tracked' as const };
      });
      prev = out.map((o) => ({ id: o.track_id, box: o, hits: o.hits }));
      return out;
    },
    reset() { resets++; prev = []; },
    config() {
      return { highThresh: 0.25, lowThresh: 0.1, newTrackThresh: 0.25, matchIou: 0.3, secondMatchIou: 0.2, tentativeMatchIou: 0.2, trackBuffer: 15, minHits: 1, classAware: true };
    },
    info() { return { frameId, activeTracks: prev.length, lostTracks: 0, config: tracker.config() }; },
    free() { freed++; prev = []; },
  };
  return { tracker, resets, freed, resetCount: () => resets, freeCount: () => freed };
}

function makeDetectorFromSources(
  sources: readonly SyntheticVideoSource[],
  opts?: {
    uncertainAtMs?: readonly number[];
    dropEmptyAtMs?: readonly number[];
    extraCompareAtMs?: readonly number[];
    modelId?: string;
    modelName?: string;
  },
): FrameDetector {
  const byClip = new Map(sources.map((s) => [s.clip, s]));
  return {
    modelId: opts?.modelId ?? 'm_primary',
    modelName: opts?.modelName ?? 'folo-s-primary',
    async detect(frame: DecodedVideoFrame): Promise<ScoredBox[]> {
      const src = byClip.get(frame.clip);
      if (!src) return [];
      if (opts?.dropEmptyAtMs?.some((t) => Math.abs(t - frame.timestampMs) <= 260)) return [];
      const truth = src.groundTruthAt(frame.timestampMs);
      const boxes: ScoredBox[] = [];
      for (const b of truth) {
        if (b.dropped) continue;
        const uncertain = opts?.uncertainAtMs?.some((t) => Math.abs(t - frame.timestampMs) <= 260);
        boxes.push({ class: b.class, name: b.name, score: uncertain ? 0.34 : 0.91, x1: b.x1, y1: b.y1, x2: b.x2, y2: b.y2 });
      }
      if (opts?.extraCompareAtMs?.some((t) => Math.abs(t - frame.timestampMs) <= 260)) {
        boxes.push({ class: 1, name: 'ball', score: 0.88, x1: 380, y1: 210, x2: 410, y2: 240 });
      }
      return boxes;
    },
  };
}

describe('video scanner orchestration', () => {
  it('scans multi-clip fixed-camera footage with uncertainty, disappearance, border-exit suppression, disagreement, burst resets, and bounded blob cache', async () => {
    // 3 clips: game.mp4 (train), game2.mp4 (val), game3.mp4 (untouched representative test).
    const game1 = createSyntheticVideoSource({
      clip: 'game.mp4',
      durationMs: 12_000,
      fps: 6,
      subjects: [
        // Interior player dropped at t=4000ms (disappearance + bridged flicker at 4500ms).
        { id: 1, class: 0, name: 'player', x0: 200, y0: 180, vx: 18, vy: 2, width: 28, height: 48, dropRangesMs: [[3900, 4100]] },
        // Border-exiting player walking off the left edge around t=2000ms -> must NOT trigger disappearance.
        { id: 2, class: 0, name: 'player', x0: 70, y0: 200, vx: -50, vy: 0, width: 28, height: 48 },
        // Steady player keeping frame non-empty except at forced emptyDrop t=8000ms.
        { id: 3, class: 0, name: 'player', x0: 500, y0: 210, vx: 12, vy: -2, width: 28, height: 48 },
      ],
    });
    const game2 = createSyntheticVideoSource({
      clip: 'game2.mp4',
      durationMs: 12_000,
      fps: 6,
      subjects: [
        { id: 10, class: 0, name: 'player', x0: 150, y0: 190, vx: 26, vy: 0, width: 28, height: 48 },
        { id: 11, class: 0, name: 'player', x0: 620, y0: 220, vx: -20, vy: 1, width: 28, height: 48 },
      ],
    });
    const game3 = createSyntheticVideoSource({
      clip: 'game3.mp4',
      durationMs: 12_000,
      fps: 6,
      subjects: [
        { id: 20, class: 0, name: 'player', x0: 120, y0: 170, vx: 32, vy: 3, width: 28, height: 48 },
      ],
    });

    // Verify fixed-camera global 9x8 dHash genuinely collides across player positions in game1.
    const fA = await game1.seekFrame(1000);
    const fB = await game1.seekFrame(6000);
    expect(hammingDistance(dhashRgba(fA.rgba, fA.width, fA.height), dhashRgba(fB.rgba, fB.width, fB.height))).toBe(0);

    const primary = makeDetectorFromSources([game1, game2, game3], {
      uncertainAtMs: [6000],
      dropEmptyAtMs: [8000],
    });
    const compare = makeDetectorFromSources([game1, game2, game3], {
      extraCompareAtMs: [10_000],
      modelId: 'm_compare',
      modelName: 'folo-m-compare',
    });

    const stubTracker = makeStubTracker();
    const progress: ScanProgress[] = [];
    const tinyEncode = async (f: DecodedVideoFrame) => new Blob([`${f.clip}:${f.timestampMs}`], { type: 'image/jpeg' });

    const res = await scanVideoClips({
      sources: [game1, game2, game3],
      detector: primary,
      compareDetector: compare,
      createTracker: () => stubTracker.tracker,
      samplingConfig: { maxSamples: 80, strideSec: 0.5, representativeTestBudget: 8 },
      selectionOptions: { budget: 18 },
      maxCachedJpegs: 6,
      encodeFrame: tinyEncode,
      onProgress: (p) => progress.push(p),
    });

    expect(res.cancelled).toBe(false);
    expect(res.usedTracker).toBe(true);
    expect(stubTracker.resetCount()).toBeGreaterThanOrEqual(2); // reset per clip/burst boundary
    expect(stubTracker.freeCount()).toBe(1); // locally created tracker always freed
    expect(res.maxRetainedBlobs).toBeLessThanOrEqual(6); // strict memory bound during scan

    // Untouched representative test frames from game3 preserved completely outside hard-frame pool.
    expect(res.representativeFrames.length).toBeGreaterThanOrEqual(4);
    expect(res.representativeFrames.every((f) => f.candidate.clip === 'game3.mp4' && f.candidate.splitHint === 'test' && f.candidate.representative)).toBe(true);
    expect(res.selectedFrames.every((f) => f.candidate.clip !== 'game3.mp4')).toBe(true);

    // Selected hard frames include both train (game.mp4) and val (game2.mp4) and cover every active signal category!
    expect(res.selectedFrames.some((f) => f.candidate.splitHint === 'train')).toBe(true);
    expect(res.selectedFrames.some((f) => f.candidate.splitHint === 'val')).toBe(true);
    expect(res.selection.reasonCounts.uncertain).toBeGreaterThan(0);
    expect(res.selection.reasonCounts.disappeared).toBeGreaterThan(0);
    expect(res.selection.reasonCounts.empty_frame).toBeGreaterThan(0);
    expect(res.selection.reasonCounts.disagreement).toBeGreaterThan(0);

    // Border exit around t=2000ms must NOT produce a false disappearance reason.
    const borderFrame = res.selectedFrames.find((f) => f.candidate.clip === 'game.mp4' && Math.abs(f.candidate.timestampMs - 2000) <= 500);
    expect(borderFrame?.candidate.reasons.includes('disappeared') ?? false).toBe(false);

    // Progress phases reached planning -> scanning -> ranking -> encoding -> done.
    const phases = new Set(progress.map((p) => p.phase));
    expect([...phases]).toEqual(expect.arrayContaining(['planning', 'scanning', 'ranking', 'encoding', 'done']));
  });

  it('supports real AbortController cancellation mid-scan and still frees owned trackers', async () => {
    const src = createSyntheticVideoSource({ clip: 'cancel.mp4', durationMs: 30_000, fps: 6, role: 'train' });
    const stubTracker = makeStubTracker();
    const ctrl = new AbortController();
    const phases: string[] = [];

    const res = await scanVideoClips({
      sources: [src],
      detector: makeDetectorFromSources([src]),
      createTracker: () => stubTracker.tracker,
      samplingConfig: { maxSamples: 60, strideSec: 0.5 },
      encodeFrame: async (f) => new Blob([`${f.timestampMs}`], { type: 'image/jpeg' }),
      signal: ctrl.signal,
      onProgress: (p) => {
        phases.push(p.phase);
        if (p.phase === 'scanning' && p.processedSamples === 4) ctrl.abort();
      },
    });

    expect(res.cancelled).toBe(true);
    expect(res.decodedFrames).toBe(4);
    expect(res.selectedFrames).toEqual([]);
    expect(phases.at(-1)).toBe('cancelled');
    expect(stubTracker.freeCount()).toBe(1);
  });

  it('handles a 30-minute repeated-loop clip with bounded samples, final-second reach, zero cross-loop leakage, and clean cancellation', async () => {
    const loop = createLoopedStressSource({ clip: 'court-repeats-30min.webm', loopDurationMs: 30_000, totalDurationMs: 1_800_000, fps: 6 });
    const detector = makeDetectorFromSources([loop], { uncertainAtMs: [5_000, 35_000, 65_000, 1_205_000] });

    const res = await scanVideoClips({
      sources: [loop],
      detector,
      samplingConfig: { maxSamples: 120, burstFrames: 6, burstStepSec: 0.5, guardGapSec: 15, representativeTestBudget: 12 },
      selectionOptions: { budget: 30, guardGapSec: 15 },
      maxCachedJpegs: 12,
      encodeFrame: async (f) => new Blob([`${f.clip}:${f.timestampMs}`], { type: 'image/jpeg' }),
    });

    expect(res.cancelled).toBe(false);
    expect(res.decodedFrames).toBeLessThanOrEqual(120);
    expect(res.maxRetainedBlobs).toBeLessThanOrEqual(12);

    // Final-second reach without seeking past EOF.
    const allPlanned = [...res.plan.samples, ...res.plan.representativeHoldout];
    const maxSec = Math.max(...allPlanned.map((p) => p.timestampMs)) / 1000;
    expect(maxSec).toBeGreaterThanOrEqual(1795);
    expect(maxSec).toBeLessThanOrEqual(1799.95);

    // Cross-loop near-duplicates are rejected and ZERO selected/representative pairs are near-duplicates.
    expect(res.selection.droppedDuplicates).toBeGreaterThan(0);
    const kept = [...res.representativeFrames, ...res.selectedFrames].map((f) => f.candidate);
    for (let i = 0; i < kept.length; i++) {
      for (let j = i + 1; j < kept.length; j++) {
        expect(framesAreNearDuplicates(kept[i]!, kept[j]!)).toBe(false);
      }
    }

    // Immediate pre-aborted cancellation exits cleanly with 0 decoded frames.
    const preAborted = new AbortController();
    preAborted.abort();
    const abortedRes = await scanVideoClips({ sources: [loop], detector, signal: preAborted.signal });
    expect(abortedRes.cancelled).toBe(true);
    expect(abortedRes.decodedFrames).toBe(0);
  });

  it('adapts both server /api/predict and folo-wasm Detector interfaces cleanly', async () => {
    const api = new MockApi('normal', 0);
    const src = createSyntheticVideoSource({ clip: 'adapter.mp4', durationMs: 2_000, role: 'train', eagerBlob: true });
    const frame = await src.seekFrame(500);

    const serverDet = createServerFrameDetector(api, 'm_shapes_n', { conf: 0.2, iou: 0.7 });
    const serverBoxes = await serverDet.detect(frame);
    expect(Array.isArray(serverBoxes)).toBe(true);

    const fakeWasmDetector: Detector = {
      backend: 'cpu',
      info: () => ({ backend: 'cpu', device: 'wasm', adapter: null, fallback: null, arch: 'folo-n', imgsz: 640, classes: ['player'], modelId: 'm_wasm' }),
      async detect(_img, w, h) {
        return {
          model_id: 'm_wasm',
          image: { width: w ?? 800, height: h ?? 450 },
          boxes: [{ class: 0, name: 'player', score: 0.77, x1: 100, y1: 100, x2: 140, y2: 160 }],
          timing: { preprocess_ms: 1, inference_ms: 2, postprocess_ms: 0.5, total_ms: 3.5 },
          device: 'wasm',
        };
      },
      free() {},
    };
    const wasmDet = createWasmFrameDetector({ detector: fakeWasmDetector, conf: 0.25 });
    const wasmBoxes = await wasmDet.detect(frame);
    expect(wasmBoxes).toHaveLength(1);
    expect(wasmBoxes[0]!.name).toBe('player');

    // BrowserEngine adapter supplies a stable cache tag when file and tag are omitted and omits imageKey so distinct clips never collide in the pixel cache.
    const seenReqs: { tag?: string | null; imageKey?: string }[] = [];
    const fakeEngine = {
      async predict(req: { tag?: string | null; imageKey?: string }) {
        seenReqs.push({ tag: req.tag, imageKey: req.imageKey });
        return {
          model_id: 'm_srv',
          image: { width: frame.width, height: frame.height },
          boxes: [],
          timing: { preprocess_ms: 1, inference_ms: 1, postprocess_ms: 1, total_ms: 3 },
          device: 'wasm',
        };
      },
    } as unknown as BrowserEngine;
    const engineDet = createWasmFrameDetector({
      engine: fakeEngine, modelId: 'm_srv', backend: 'cpu', download: async () => new ArrayBuffer(0),
    });
    await engineDet.detect(frame);
    await engineDet.detect(await src.seekFrame(1000));
    expect(seenReqs).toHaveLength(2);
    expect(typeof seenReqs[0]!.tag).toBe('string');
    expect(seenReqs[0]!.tag!.length).toBeGreaterThan(0);
    expect(seenReqs[1]!.tag).toBe(seenReqs[0]!.tag);
    expect(seenReqs.every((r) => r.imageKey === undefined)).toBe(true);
  });

  it('rejects duplicate clip names, cancels cleanly during encoding, and handles HTML video frame-0/abort/dispose', async () => {
    const used = new Set<string>();
    expect([uniqueClipName('game.mp4', used), uniqueClipName('game.mp4', used), uniqueClipName('game.mp4', used)])
      .toEqual(['game.mp4', 'game-2.mp4', 'game-3.mp4']);

    const dupA = createSyntheticVideoSource({ clip: 'game.mp4', durationMs: 4_000 });
    const dupB = createSyntheticVideoSource({ clip: 'game.mp4', durationMs: 4_000 });
    await expect(scanVideoClips({ sources: [dupA, dupB], detector: makeDetectorFromSources([dupA]) }))
      .rejects.toThrow(/duplicate video clip name/i);

    // Abort mid-materialize (after scan finishes and while re-encoding uncached winners): BOTH frame arrays must be empty.
    const sTrain = createSyntheticVideoSource({ clip: 'enc-tr.mp4', durationMs: 6_000, role: 'train' });
    const sTest = createSyntheticVideoSource({ clip: 'enc-te.mp4', durationMs: 6_000, role: 'test' });
    const ctrl = new AbortController();
    let encodes = 0;
    const phases: string[] = [];
    const encCancelled = await scanVideoClips({
      sources: [sTrain, sTest],
      detector: makeDetectorFromSources([sTrain, sTest]),
      samplingConfig: { maxSamples: 12, strideSec: 1.0, representativeTestBudget: 4 },
      selectionOptions: { budget: 6 },
      maxCachedJpegs: 0, // force materialize to seek & encode every winner
      signal: ctrl.signal,
      encodeFrame: async (f) => {
        encodes++;
        if (encodes === 2) ctrl.abort();
        return new Blob([`${f.clip}:${f.timestampMs}`], { type: 'image/jpeg' });
      },
      onProgress: (p) => phases.push(p.phase),
    });
    expect(encCancelled.cancelled).toBe(true);
    expect(encCancelled.selectedFrames).toEqual([]);
    expect(encCancelled.representativeFrames).toEqual([]);
    expect(phases.at(-1)).toBe('cancelled');

    // createHtmlVideoFrameSource: frame 0 at HAVE_METADATA resolves via loadeddata (no seek hang), abort & dispose clean up.
    const origDoc = globalThis.document;
    const origCreateUrl = URL.createObjectURL;
    const origRevokeUrl = URL.revokeObjectURL;
    let revoked = 0;
    let createdVideo!: {
      muted: boolean; playsInline: boolean; preload: string; readyState: number; videoWidth: number; videoHeight: number;
      duration: number; _currentTime: number; _src: string; listeners: Map<string, Set<() => void>>;
      src: string; currentTime: number;
      addEventListener: (ev: string, fn: () => void) => void;
      removeEventListener: (ev: string, fn: () => void) => void;
      dispatch: (ev: string) => void;
      pause: () => void; removeAttribute: (a: string) => void; load: () => void;
    };
    const fakeCanvas = {
      width: 0, height: 0,
      getContext: () => ({
        drawImage: () => {},
        getImageData: (_x: number, _y: number, w: number, h: number) => ({ data: new Uint8ClampedArray(w * h * 4).fill(128) }),
      }),
    };
    vi.stubGlobal('document', {
      createElement: (tag: string) => {
        if (tag === 'canvas') return fakeCanvas;
        const listeners = new Map<string, Set<() => void>>();
        const vid = {
          muted: false, playsInline: false, preload: '', readyState: 0, videoWidth: 16, videoHeight: 12, duration: 10,
          _currentTime: 0, _src: '', listeners,
          get src() { return this._src; },
          set src(v: string) {
            this._src = v;
            // Fire loadedmetadata synchronously after listeners are attached -> readyState = 1 (HAVE_METADATA).
            this.readyState = 1;
            queueMicrotask(() => this.dispatch('loadedmetadata'));
          },
          get currentTime() { return this._currentTime; },
          set currentTime(t: number) { this._currentTime = t; },
          addEventListener(ev: string, fn: () => void) {
            (listeners.get(ev) ?? listeners.set(ev, new Set()).get(ev)!).add(fn);
          },
          removeEventListener(ev: string, fn: () => void) { listeners.get(ev)?.delete(fn); },
          dispatch(ev: string) { for (const fn of [...(listeners.get(ev) ?? [])]) fn(); },
          pause() {}, removeAttribute() { this._src = ''; }, load() {},
        };
        createdVideo = vid;
        return vid;
      },
    });
    URL.createObjectURL = () => 'blob:fake-video';
    URL.revokeObjectURL = () => { revoked++; };
    try {
      const htmlSrc = await createHtmlVideoFrameSource(new Blob(['vid'], { type: 'video/mp4' }), 'cam.mp4', { seekTimeoutMs: 600 });
      // Frame 0 at readyState=1 (currentTime=0): resolves immediately when loadeddata fires without any seeked event!
      const f0Promise = htmlSrc.seekFrame(0);
      await Promise.resolve();
      createdVideo.readyState = 2;
      createdVideo.dispatch('loadeddata');
      const f0 = await f0Promise;
      expect(f0.width).toBe(16);
      expect(f0.timestampMs).toBe(0);

      // Aborting an in-flight seek rejects with AbortError and removes listeners.
      const seekCtrl = new AbortController();
      const abortSeek = htmlSrc.seekFrame(5_000, seekCtrl.signal);
      await Promise.resolve();
      seekCtrl.abort();
      await expect(abortSeek).rejects.toMatchObject({ name: 'AbortError' });

      // Disposing during an in-flight seek rejects cleanly, zeroes canvas, and revokes the object URL.
      const disposeSeek = htmlSrc.seekFrame(7_000);
      await Promise.resolve();
      htmlSrc.dispose();
      await expect(disposeSeek).rejects.toThrow(/disposed/i);
      expect(fakeCanvas.width).toBe(0);
      expect(revoked).toBe(1);
    } finally {
      URL.createObjectURL = origCreateUrl;
      URL.revokeObjectURL = origRevokeUrl;
      vi.stubGlobal('document', origDoc);
    }
  });
});

describe('video handoff end-to-end against MockApi', () => {
  it('uploads with provenance and empty proposals, enforces reviewed_only, exports 3-way dataset, gates fine-tune on confirmation, and runs matched eval', async () => {
    vi.useFakeTimers();
    vi.setSystemTime(Date.parse('2026-11-10T12:00:00Z'));

    const api = new MockApi('normal', 0);
    // Stop pre-seeded active/queued runs so our fine-tuning run starts immediately in MockApi.
    for (const id of ['run_7d1e', 'run_q4n2', 'run_q7c5']) await api.stopRun(id);
    vi.advanceTimersByTime(1500);

    // 1. Scan 3 small fixed-camera clips using real 24-bit BMP blobs (so MockApi decodes real 64x36 luma grids!).
    const cTrain = createSyntheticVideoSource({
      clip: 'game1.mp4',
      durationMs: 6_000,
      fps: 6,
      width: 160,
      height: 90,
      subjects: [{ id: 1, class: 0, name: 'player', x0: 20, y0: 25, vx: 18, vy: 2, width: 12, height: 22 }],
    });
    const cVal = createSyntheticVideoSource({
      clip: 'game2.mp4',
      durationMs: 6_000,
      fps: 6,
      width: 160,
      height: 90,
      subjects: [{ id: 2, class: 0, name: 'player', x0: 120, y0: 30, vx: -16, vy: 1, width: 12, height: 22 }],
    });
    const cTest = createSyntheticVideoSource({
      clip: 'game3.mp4',
      durationMs: 6_000,
      fps: 6,
      width: 160,
      height: 90,
      subjects: [{ id: 3, class: 0, name: 'player', x0: 40, y0: 40, vx: 15, vy: -2, width: 12, height: 22 }],
    });

    const det = makeDetectorFromSources([cTrain, cVal, cTest], { uncertainAtMs: [1000, 3000], dropEmptyAtMs: [4000] });
    const scan = await scanVideoClips({
      sources: [cTrain, cVal, cTest],
      detector: det,
      samplingConfig: { maxSamples: 30, strideSec: 1.0, representativeTestBudget: 4 },
      selectionOptions: { budget: 10 },
    });

    // Ensure at least one empty-frame proposal (boxes: []) is present in selectedFrames.
    const emptyFrame = scan.selectedFrames.find((f) => f.candidate.boxes.length === 0);
    expect(emptyFrame).toBeDefined();
    const sampleMeta = toUploadMeta(emptyFrame!, { modelId: 'm_shapes_e5', modelName: 'shapes-n-early' });
    expect(sampleMeta.meta.boxes).toEqual([]);
    expect(sampleMeta.meta.provenance?.proposed_boxes).toBe(0);
    expect(sampleMeta.meta.provenance?.dhash).toMatch(/^[0-9a-f]{16}$/);

    // Degenerate < 1px predicted boxes are filtered out by toUploadMeta so server check_boxes never fails a batch.
    const clampedMeta = toUploadMeta({
      ...emptyFrame!,
      candidate: {
        ...emptyFrame!.candidate,
        boxes: [
          { class: 0, name: 'player', score: 0.8, x1: 10, y1: 10, x2: 10.4, y2: 30 },
          { class: 0, name: 'player', score: 0.8, x1: -5, y1: 10, x2: 25, y2: 40 },
        ],
      },
    });
    expect(clampedMeta.meta.boxes).toEqual([{ class: 0, x1: 0, y1: 10, x2: 25, y2: 40 }]);
    expect(clampedMeta.meta.provenance?.proposed_boxes).toBe(1);

    // 2. Upload review + untouched test frames to a new labeling job.
    const uploaded = await uploadVideoSelectionToJob(api, {
      jobName: 'court-active-loop',
      classes: ['player', 'ball'],
      selectedFrames: scan.selectedFrames,
      representativeFrames: scan.representativeFrames,
      modelId: 'm_shapes_e5',
      modelName: 'shapes-n-early',
    });
    expect(uploaded.added.added.length).toBe(scan.selectedFrames.length + scan.representativeFrames.length);
    expect(uploaded.added.skipped).toEqual([]);
    expect(uploaded.added.added.every((im) => im.status === 'labeled' && im.source === 'model' && im.reviewed === false && im.provenance?.clip)).toBe(true);

    // Verify `reviewed` filter query parameter in MockApi.
    const unreviewedPage = await api.labelImages(uploaded.job.id, { reviewed: false, limit: 100 });
    const reviewedPage0 = await api.labelImages(uploaded.job.id, { reviewed: true, limit: 100 });
    expect(unreviewedPage.total).toBe(uploaded.added.added.length);
    expect(reviewedPage0.total).toBe(0);

    // 3. Confirm `reviewed_only: true` refuses export while reserved test frames are unreviewed (`UnreviewedTestHoldoutError`).
    const exportReq = buildVideoDatasetRequest({ name: 'court-v1', guardGapSec: 15, dedupDhashDistance: DEFAULT_DHASH_THRESHOLD, dedupLocalLuma: true });
    await expect(exportReviewedVideoDataset(api, uploaded.job.id, exportReq)).rejects.toBeInstanceOf(UnreviewedTestHoldoutError);

    // 4. Review all frames (editing one box + reviewing the rest) and confirm provenance survives edits & reviews.
    for (let i = 0; i < unreviewedPage.images.length; i++) {
      const im = unreviewedPage.images[i]!;
      const updated = i === 0
        ? await api.updateLabelImage(uploaded.job.id, im.id, [{ class: 0, x1: 10, y1: 10, x2: 40, y2: 50 }])
        : await api.reviewLabelImage(uploaded.job.id, im.id, true);
      expect(updated.reviewed).toBe(true);
      expect(updated.provenance?.clip).toBe(im.provenance?.clip);
    }

    // 5. Preview & export 3-way train/val/test dataset; confirm `last_export` and `splits.test > 0`.
    const { preview, dataset } = await exportReviewedVideoDataset(api, uploaded.job.id, exportReq);
    expect(preview.strategy).toBe('temporal_blocks');
    expect(preview.reviewed_only).toBe(true);
    expect(preview.train_images).toBeGreaterThan(0);
    expect(preview.val_images).toBeGreaterThan(0);
    expect(preview.test_images).toBeGreaterThan(0);
    expect(preview.train_clips ?? []).toEqual(['game1.mp4']);
    expect(preview.val_clips ?? []).toEqual(['game2.mp4']);
    expect(preview.test_clips ?? []).toEqual(['game3.mp4']);
    expect(preview.warnings ?? []).toEqual([]);
    expect(dataset.splits).toEqual({ train: preview.train_images, val: preview.val_images, test: preview.test_images });

    const jobAfterExport = await api.labelJob(uploaded.job.id);
    expect(jobAfterExport.last_export?.test_images).toBe(preview.test_images);

    // 6. Fine-tune config requires explicit confirmation (`confirmed: true`) before launching run.
    const baseModel = await api.model('m_shapes_e5');
    const cfg = buildFineTuneTrainConfig({ name: 'court-ft', datasetId: dataset.id, baseModel, epochs: 20, imgsz: 640 });
    await expect(startConfirmedFineTune(api, cfg, false)).rejects.toThrow(/confirmation/i);

    const run = await startConfirmedFineTune(api, cfg, true);
    const waitPromise = waitForTrainingRun(api, run.id, { pollIntervalMs: 100 });
    await vi.advanceTimersByTimeAsync(1500 + 600 * 1000 + 2000);
    const finished = await waitPromise;
    expect(finished.status).toBe('completed');
    expect(finished.model_id).toBeTruthy();

    // 7. Matched before/after evaluation pins imgsz/conf/iou on untouched `test` split (`splitRole: 'untouched_test'`).
    const origVal = api.valModel.bind(api);
    const valSpy = vi.spyOn(api, 'valModel');
    const evalImproved = await evaluateBeforeAfterModels(api, {
      datasetId: dataset.id,
      beforeModelId: 'm_shapes_e5',
      afterModelId: finished.model_id!,
      imgsz: 640,
      conf: 0.25,
      iou: 0.7,
    });
    expect(valSpy).toHaveBeenCalledTimes(2);
    expect(valSpy).toHaveBeenNthCalledWith(1, { model_id: 'm_shapes_e5', dataset_id: dataset.id, split: 'test', imgsz: 640, conf: 0.25, iou: 0.7 }, undefined);
    expect(valSpy).toHaveBeenNthCalledWith(2, { model_id: finished.model_id!, dataset_id: dataset.id, split: 'test', imgsz: 640, conf: 0.25, iou: 0.7 }, undefined);
    expect(evalImproved.split).toBe('test');
    expect(evalImproved.splitRole).toBe('untouched_test');
    expect(evalImproved.comparison.settingsMatched).toBe(true);
    expect(evalImproved.comparison.disclosure).toBeNull();
    expect(evalImproved.comparison.verdict).toBe('improved');

    // Honest regression when evaluating stronger -> weaker model.
    const evalRegressed = await evaluateBeforeAfterModels(api, {
      datasetId: dataset.id,
      beforeModelId: finished.model_id!,
      afterModelId: 'm_shapes_e5',
      imgsz: 640,
      conf: 0.25,
      iou: 0.7,
    });
    expect(evalRegressed.comparison.settingsMatched).toBe(true);
    expect(evalRegressed.comparison.verdict).toBe('regressed');

    // Honest unmatched verdict when after-report returns a different imgsz (e.g., checkpoint-dependent preset drift).
    let callIdx = 0;
    valSpy.mockImplementation(async (body) => {
      const report = await origVal(body);
      return ++callIdx === 2 ? { ...report, imgsz: 512 } : report;
    });
    const evalUnmatched = await evaluateBeforeAfterModels(api, {
      datasetId: dataset.id,
      beforeModelId: 'm_shapes_e5',
      afterModelId: finished.model_id!,
      imgsz: 640,
      conf: 0.25,
      iou: 0.7,
    });
    expect(evalUnmatched.comparison.settingsMatched).toBe(false);
    expect(evalUnmatched.comparison.verdict).toBe('unmatched');
    expect(evalUnmatched.comparison.settingDifferences.some((d) => /imgsz=640.*imgsz=512/.test(d))).toBe(true);

    // Honest unmatched verdict when ground-truth box counts differ between sequential eval reports (e.g., labels edited).
    let truthCallIdx = 0;
    valSpy.mockImplementation(async (body) => {
      const report = await origVal(body);
      if (++truthCallIdx === 2 && report.thresholds) {
        return {
          ...report,
          thresholds: {
            ...report.thresholds,
            per_class: report.thresholds.per_class.map((c, idx) => (idx === 0 ? { ...c, truths: c.truths + 5 } : c)),
          },
        };
      }
      return report;
    });
    const evalTruthDrift = await evaluateBeforeAfterModels(api, {
      datasetId: dataset.id,
      beforeModelId: 'm_shapes_e5',
      afterModelId: finished.model_id!,
      imgsz: 640,
      conf: 0.25,
      iou: 0.7,
    });
    expect(evalTruthDrift.comparison.settingsMatched).toBe(false);
    expect(evalTruthDrift.comparison.verdict).toBe('unmatched');
    expect(evalTruthDrift.comparison.settingDifferences.some((d) => /ground-truth box count differs/i.test(d))).toBe(true);

    // Zero-truth background-only report (`thresholds.per_class: []`) must stay 0 (never fallback to dataset.stats estimate).
    let zeroCallIdx = 0;
    valSpy.mockImplementation(async (body) => {
      const report = await origVal(body);
      if (++zeroCallIdx === 1 && report.thresholds) {
        return { ...report, thresholds: { ...report.thresholds, per_class: [] } };
      }
      return report;
    });
    const evalZeroVsNonZero = await evaluateBeforeAfterModels(api, {
      datasetId: dataset.id,
      beforeModelId: 'm_shapes_e5',
      afterModelId: finished.model_id!,
      imgsz: 640,
      conf: 0.25,
      iou: 0.7,
    });
    expect(evalZeroVsNonZero.beforeSnapshot.boxes).toBe(0);
    expect(evalZeroVsNonZero.afterSnapshot.boxes).toBeGreaterThan(0);
    expect(evalZeroVsNonZero.comparison.verdict).toBe('unmatched');

    // Dataset revision change between sequential `/api/val` reports (e.g., box moved preserving counts) MUST yield `unmatched`.
    let revCallIdx = 0;
    valSpy.mockImplementation(async (body) => {
      const report = await origVal(body);
      return { ...report, dataset_revision: ++revCallIdx === 1 ? 'split:aaa' : 'split:bbb' };
    });
    const evalRevDrift = await evaluateBeforeAfterModels(api, {
      datasetId: dataset.id,
      beforeModelId: 'm_shapes_e5',
      afterModelId: finished.model_id!,
      imgsz: 640,
      conf: 0.25,
      iou: 0.7,
    });
    expect(evalRevDrift.comparison.settingsMatched).toBe(false);
    expect(evalRevDrift.comparison.verdict).toBe('unmatched');
    expect(evalRevDrift.comparison.settingDifferences.some((d) => /dataset revision/i.test(d))).toBe(true);

    // Missing revisions across both reports and dataset reads MUST ALSO yield `unmatched` (never certify unverified data).
    valSpy.mockImplementation(async (body) => {
      const { dataset_revision: _omit, ...rest } = await origVal(body);
      return rest;
    });
    const evalUnverified = await evaluateBeforeAfterModels(api, {
      datasetId: dataset.id,
      beforeModelId: 'm_shapes_e5',
      afterModelId: finished.model_id!,
      imgsz: 640,
      conf: 0.25,
      iou: 0.7,
    });
    expect(evalUnverified.comparison.settingsMatched).toBe(false);
    expect(evalUnverified.comparison.verdict).toBe('unmatched');
    expect(evalUnverified.comparison.settingDifferences.some((d) => /dataset revision/i.test(d))).toBe(true);

    // Fallback to `checkpoint_val` disclosure when dataset has no `test` split, and defaults conf to 0.001 (COCO mAP).
    valSpy.mockRestore();
    const valDefaultSpy = vi.spyOn(api, 'valModel');
    const onValOnly = await evaluateBeforeAfterModels(api, {
      datasetId: 'ds_shapes',
      beforeModelId: 'm_shapes_e5',
      afterModelId: 'm_shapes_n',
      imgsz: 640,
      iou: 0.7,
    });
    expect(valDefaultSpy).toHaveBeenNthCalledWith(1, { model_id: 'm_shapes_e5', dataset_id: 'ds_shapes', split: 'val', imgsz: 640, conf: 0.001, iou: 0.7 }, undefined);
    expect(onValOnly.settings.conf).toBe(0.001);
    expect(onValOnly.split).toBe('val');
    expect(onValOnly.splitRole).toBe('checkpoint_val');
    expect(onValOnly.comparison.disclosure).toMatch(/checkpoint/i);
  });

  it('uploads reserved test frames before train/val and flags skipped reserved-test collisions without rewriting reviewed labels', async () => {
    const api = new MockApi('normal', 0);
    const src = createSyntheticVideoSource({
      clip: 'shared.mp4',
      durationMs: 4_000,
      width: 64,
      height: 36,
      subjects: [{ id: 1, class: 0, name: 'player', x0: 4, y0: 6, vx: 14, vy: 0, width: 10, height: 16 }],
    });
    const fShared = await src.seekFrame(1000);
    const fOther = await src.seekFrame(3000);
    const sharedBlob = encodeRgbaToBmp24(fShared.rgba, fShared.width, fShared.height);
    const otherBlob = encodeRgbaToBmp24(fOther.rgba, fOther.width, fOther.height);

    const mkSelected = (id: string, fileName: string, splitHint: 'train' | 'val' | 'test', blob: Blob, representative = false): SelectedVideoFrame => ({
      fileName,
      blob,
      candidate: {
        id, clip: `${splitHint}.mp4`, timestampMs: 1000, frameIndex: 6, width: 64, height: 36,
        dhash: dhashRgba(fShared.rgba, fShared.width, fShared.height),
        boxes: [{ class: 0, name: 'player', score: 0.85, x1: 4, y1: 4, x2: 20, y2: 20 }],
        reasons: representative ? ['representative_holdout'] : ['uncertain'],
        detail: representative ? 'holdout' : 'uncertain',
        uncertaintyScore: representative ? 0 : 0.7, disappearanceScore: 0, disagreementScore: 0, priorityScore: representative ? 0 : 0.7,
        splitHint, representative,
      },
    });

    // 1. Fresh job: reserved test frames are uploaded FIRST; distinct split provenance keeps both on ingest (matching Rust),
    //    authoritative server dHash overwrites client-supplied values, and split-time dedup protects `test` and drops colliding `train`.
    const trainCollide = mkSelected('tr_dup', 'train-dup.bmp', 'train', sharedBlob, false);
    const trainUnique = mkSelected('tr_ok', 'train-ok.bmp', 'train', otherBlob, false);
    const repTest: SelectedVideoFrame = {
      ...mkSelected('te_res', 'test-reserved.bmp', 'test', sharedBlob, true),
      candidate: { ...mkSelected('te_res', 'test-reserved.bmp', 'test', sharedBlob, true).candidate, dhash: 0x1234_5678_9abc_def0n },
    };

    const sys = await api.system();
    expect(sys.features).toEqual(expect.arrayContaining(['label_provenance', 'label_video_splits']));

    const freshRes = await uploadVideoSelectionToJob(api, {
      jobName: 'test-first-order',
      classes: ['player'],
      selectedFrames: [trainCollide, trainUnique],
      representativeFrames: [repTest],
    });
    expect(freshRes.uploadedFiles).toEqual(['test-reserved.bmp', 'train-dup.bmp', 'train-ok.bmp']);
    expect(freshRes.skippedTestFrames).toEqual([]);
    expect(freshRes.testUploadConflict).toBeNull();
    // Both distinct provenance copies enter the job (matching Rust), and client-spoofed dhash was overwritten by decoded dhash!
    expect(freshRes.added.added.map((im) => [im.file, im.provenance?.split_hint])).toEqual([
      ['test-reserved.bmp', 'test'],
      ['train-dup.bmp', 'train'],
      ['train-ok.bmp', 'train'],
    ]);
    expect(freshRes.added.added[0]!.provenance?.dhash).toBe(formatDhash(dhashRgba(fShared.rgba, fShared.width, fShared.height)));

    // 2. Leakage guard: if only the `train` copy is reviewed while the reserved `test` copy is still unreviewed,
    //    `temporal_blocks` refuses (both via `exportReviewedVideoDataset` and direct `createLabelDataset`),
    //    while `random` (which does not reserve a `test` split) skips unreviewed frames and succeeds cleanly!
    const trainImgs = freshRes.added.added.filter((im) => im.provenance?.split_hint === 'train');
    for (const im of trainImgs) await api.reviewLabelImage(freshRes.job.id, im.id, true);
    const splitReq = buildVideoDatasetRequest({ valFraction: 0, guardGapSec: 15, dedupDhashDistance: null });
    await expect(exportReviewedVideoDataset(api, freshRes.job.id, splitReq)).rejects.toBeInstanceOf(UnreviewedTestHoldoutError);
    await expect(api.createLabelDataset(freshRes.job.id, splitReq)).rejects.toMatchObject({ status: 400, code: 'invalid_dataset' });
    const randReq = buildVideoDatasetRequest({ name: 'rand-reviewed', valFraction: 0, reviewedOnly: true, splitStrategy: 'random' });
    expect(randReq.guard_gap_s).toBeUndefined();
    const randOk = await api.previewLabelDataset(freshRes.job.id, randReq);
    expect([randOk.train_images, randOk.excluded_unreviewed]).toEqual([2, 1]);
    expect((randOk.warnings ?? []).some((w) => /reserved untouched test/i.test(w))).toBe(false);
    const randExported = await exportReviewedVideoDataset(api, freshRes.job.id, randReq);
    expect(randExported.dataset.splits).toEqual({ train: 2, val: 0, test: 0 });

    // Once the reserved test copy is reviewed, exact dedup protects `test` and drops `train-dup.bmp` even without a dHash threshold!
    const testImg = freshRes.added.added.find((im) => im.provenance?.split_hint === 'test')!;
    await api.reviewLabelImage(freshRes.job.id, testImg.id, true);
    const { preview: dedupPrev } = await exportReviewedVideoDataset(api, freshRes.job.id, splitReq);
    expect(dedupPrev.test_images).toBe(1);
    expect(dedupPrev.train_images).toBe(1);
    expect(dedupPrev.excluded_near_duplicates).toBe(1);

    // 3. Re-uploading an exact duplicate reserved test frame (same bytes + provenance) skips on ingest -> ReservedTestUploadConflictError,
    //    never modifying existing reviewed labels!
    const reviewedBox = { class: 0, x1: 12, y1: 12, x2: 30, y2: 30 };
    await api.updateLabelImage(freshRes.job.id, testImg.id, [reviewedBox]);

    const conflictErr = await uploadVideoSelectionToJob(api, {
      existingJobId: freshRes.job.id,
      selectedFrames: [],
      representativeFrames: [repTest],
    }).catch((e: unknown) => e);
    expect(conflictErr).toBeInstanceOf(ReservedTestUploadConflictError);
    expect((conflictErr as ReservedTestUploadConflictError).skippedTestFrames.map((s) => s.file)).toEqual(['test-reserved.bmp']);

    const afterConflict = (await api.labelImages(freshRes.job.id, { ids: [testImg.id] })).images[0]!;
    expect(afterConflict.reviewed).toBe(true);
    expect(afterConflict.boxes).toEqual([reviewedBox]);
    expect(afterConflict.provenance?.split_hint).toBe('test');

    // With allowSkippedTest: true, returns explicit skippedTestFrames & actionable testUploadConflict instead of throwing.
    const allowedRes = await uploadVideoSelectionToJob(api, {
      existingJobId: freshRes.job.id,
      selectedFrames: [],
      representativeFrames: [repTest],
      allowSkippedTest: true,
    });
    expect(allowedRes.skippedTestFrames.map((s) => s.file)).toEqual(['test-reserved.bmp']);
    expect(allowedRes.testUploadConflict).toMatch(/reserved test holdout conflict/i);
    expect(allowedRes.warnings).toEqual([allowedRes.testUploadConflict]);

    // Crowded proposals (> 1,000 valid boxes on one frame) are capped by descending score to the server's 1,000-box limit.
    const crowdedPrepared = toUploadMeta({
      ...repTest,
      candidate: {
        ...repTest.candidate,
        boxes: Array.from({ length: 1_050 }, (_, idx) => ({
          class: 0, name: 'player', score: (idx + 1) / 1_050, x1: 2 + (idx % 10), y1: 2, x2: 20 + (idx % 10), y2: 20,
        })),
      },
    });
    expect(crowdedPrepared.meta.boxes?.length).toBe(1_000);
    expect(crowdedPrepared.meta.provenance?.proposed_boxes).toBe(1_000);
    // Highest-score box (idx = 1049 -> x1 = 11) must be kept first; lowest-score box (idx = 0) dropped.
    expect(crowdedPrepared.meta.boxes?.[0]?.x1).toBe(11);
  });

  it('matches Rust server split guard-gap ordering, untimed test protection, and strict clip validation in MockApi', async () => {
    const api = new MockApi('normal', 0);
    const job = await api.createLabelJob({ name: 'mock-parity', classes: ['player'] });
    const makeBmp = (seed: number) => {
      const rgba = new Uint8ClampedArray(32 * 24 * 4);
      for (let i = 0; i < 32 * 24; i++) {
        rgba[i * 4] = (i * 7 + seed * 41) & 0xff;
        rgba[i * 4 + 1] = (i * 13 + seed * 19) & 0xff;
        rgba[i * 4 + 2] = (i * 29 + seed * 53) & 0xff;
        rgba[i * 4 + 3] = 255;
      }
      return encodeRgbaToBmp24(rgba, 32, 24);
    };

    // Same-clip train=0s, train=100s, val=105s with guard_gap_s=15: must trim train=100s to preserve val (1 train / 1 val).
    const f0 = new File([makeBmp(1)], 't0.bmp', { type: 'image/bmp' });
    const f1 = new File([makeBmp(2)], 't100.bmp', { type: 'image/bmp' });
    const f2 = new File([makeBmp(3)], 'v105.bmp', { type: 'image/bmp' });
    const fUntimedTest = new File([makeBmp(4)], 'utest.bmp', { type: 'image/bmp' });
    const fTrainOnUntimedClip = new File([makeBmp(5)], 'utrain.bmp', { type: 'image/bmp' });
    const added = await api.addLabelImages(job.id, [f0, f1, f2, fUntimedTest, fTrainOnUntimedClip], undefined, [
      { file: 't0.bmp', boxes: [], provenance: { clip: 'clip_a.mp4', timestamp_ms: 0, split_hint: 'train' } },
      { file: 't100.bmp', boxes: [], provenance: { clip: 'clip_a.mp4', timestamp_ms: 100_000, split_hint: 'train' } },
      { file: 'v105.bmp', boxes: [], provenance: { clip: 'clip_a.mp4', timestamp_ms: 105_000, split_hint: 'val' } },
      { file: 'utest.bmp', boxes: [], provenance: { clip: 'clip_u.mp4', split_hint: 'test' } },
      { file: 'utrain.bmp', boxes: [], provenance: { clip: 'clip_u.mp4', timestamp_ms: 50_000, split_hint: 'train' } },
    ]);
    for (const im of added.added) await api.reviewLabelImage(job.id, im.id, true);

    const prev = await api.previewLabelDataset(job.id, {
      reviewed_only: true, split_strategy: 'temporal_blocks', guard_gap_s: 15, val_fraction: 0.2,
    });
    // train=100s trimmed to protect val=105s; utrain.bmp excluded to protect untimed reserved test utest.bmp!
    expect([prev.train_images, prev.val_images, prev.test_images]).toEqual([1, 1, 1]);
    expect(prev.excluded_guard_gap).toBe(2);
    expect(prev.test_clips).toEqual(['clip_u.mp4']);

    // val_fraction=0 must override split_hint:'val' (leaving val_images = 0).
    const noVal = await api.previewLabelDataset(job.id, {
      reviewed_only: true, split_strategy: 'temporal_blocks', guard_gap_s: 15, val_fraction: 0,
    });
    expect(noVal.val_images).toBe(0);
    expect(noVal.train_images).toBe(3);

    // Unmatched val_clips/test_clips warn in preview and refuse export with 400 invalid_dataset.
    const badPrev = await api.previewLabelDataset(job.id, {
      reviewed_only: true, split_strategy: 'temporal_blocks', test_clips: ['clip_u.mp4', 'typo.mp4'],
    });
    expect((badPrev.warnings ?? []).some((w) => /typo\.mp4/.test(w))).toBe(true);
    await expect(api.createLabelDataset(job.id, {
      reviewed_only: true, split_strategy: 'temporal_blocks', test_clips: ['clip_u.mp4', 'typo.mp4'],
    })).rejects.toMatchObject({ status: 400, code: 'invalid_dataset' });

    // Non-video job omits empty clip arrays on the wire.
    const plainJob = await api.createLabelJob({ name: 'plain-imgs', classes: ['player'] });
    const pAdded = await api.addLabelImages(plainJob.id, [new File([makeBmp(10)], 'a.bmp', { type: 'image/bmp' }), new File([makeBmp(11)], 'b.bmp', { type: 'image/bmp' })]);
    for (const im of pAdded.added) await api.updateLabelImage(plainJob.id, im.id, []);
    const plainPrev = await api.previewLabelDataset(plainJob.id, { val_fraction: 0.5 });
    expect(plainPrev.train_clips).toBeUndefined();
    expect(plainPrev.val_clips).toBeUndefined();
    expect(plainPrev.test_clips).toBeUndefined();

    // Atomic chunk upload validation in MockApi: invalid box on 2nd file leaves ZERO images inserted in the job,
    // and overlapping concurrent uploads of the same bytes deduplicate synchronously at commit time.
    const atomicJob = await api.createLabelJob({ name: 'atomic-chunk', classes: ['player'] });
    await expect(api.addLabelImages(
      atomicJob.id,
      [new File([makeBmp(20)], 'ok.bmp', { type: 'image/bmp' }), new File([makeBmp(21)], 'bad.bmp', { type: 'image/bmp' })],
      undefined,
      [
        { file: 'ok.bmp', boxes: [{ class: 0, x1: 2, y1: 2, x2: 10, y2: 10 }] },
        { file: 'bad.bmp', boxes: [{ class: 9, x1: 2, y1: 2, x2: 10, y2: 10 }] },
      ],
    )).rejects.toMatchObject({ status: 400, code: 'invalid_body' });
    expect((await api.labelJob(atomicJob.id)).counts.images).toBe(0);

    const dupBytes = makeBmp(33);
    const [u1, u2] = await Promise.all([
      api.addLabelImages(atomicJob.id, [new File([dupBytes], 'race1.bmp', { type: 'image/bmp' })]),
      api.addLabelImages(atomicJob.id, [new File([dupBytes], 'race2.bmp', { type: 'image/bmp' })]),
    ]);
    expect(u1.added.length + u2.added.length).toBe(1);
    expect(u1.skipped.length + u2.skipped.length).toBe(1);
    expect((await api.labelJob(atomicJob.id)).counts.images).toBe(1);
  });
});
