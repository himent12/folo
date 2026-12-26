// End-to-end Vitest orchestration tests for video scanning, looped stress, labeling/training handoff, and matched eval.
import { afterEach, describe, expect, it, vi } from 'vitest';
import { MockApi } from '$lib/api/mock';
import type { ScoredBox, ValReport } from '$lib/api/types';
import type { BrowserEngine, Detector, FoloTrackInputBox, Tracker } from '$lib/inference/browser';
import { DEFAULT_DHASH_THRESHOLD, dhashRgba, formatDhash, hammingDistance } from './dhash';
import { createLoopedStressSource, createSyntheticVideoSource, type SyntheticSubject, type SyntheticVideoSource } from './fixtures';
import {
  ReservedTestUploadConflictError, UnreviewedTestHoldoutError, buildFineTuneTrainConfig, buildVideoDatasetRequest,
  evaluateBeforeAfterModels, exportReviewedVideoDataset, startConfirmedFineTune, toUploadMeta, uploadVideoSelectionToJob, waitForTrainingRun,
} from './handoff';
import { framesAreNearDuplicates } from './ranking';
import {
  createHtmlVideoFrameSource, createServerFrameDetector, createWasmFrameDetector, encodeRgbaToBmp24, scanVideoClips, uniqueClipName,
  type DecodedVideoFrame, type FrameDetector, type ScanProgress, type SelectedVideoFrame,
} from './scanner';
import { boxIoU } from './signals';

afterEach(() => { vi.useRealTimers(); vi.restoreAllMocks(); });

function makeStubTracker(): Tracker {
  let nextId = 1, frameId = 0;
  let prev: { id: number; box: FoloTrackInputBox; hits: number }[] = [];
  const tracker: Tracker = {
    update(boxes) {
      frameId++;
      const usedPrev = new Set<number>();
      const out = boxes.map((b) => {
        let bestIdx = -1, bestIou = 0.2;
        for (let i = 0; i < prev.length; i++) {
          if (usedPrev.has(i) || prev[i]!.box.class !== b.class) continue;
          const overlap = boxIoU(prev[i]!.box, b);
          if (overlap >= bestIou) { bestIou = overlap; bestIdx = i; }
        }
        if (bestIdx >= 0) {
          usedPrev.add(bestIdx);
          return { ...b, name: b.name ?? `cls_${b.class}`, track_id: prev[bestIdx]!.id, age: 1, hits: prev[bestIdx]!.hits + 1, state: 'tracked' as const };
        }
        return { ...b, name: b.name ?? `cls_${b.class}`, track_id: nextId++, age: 1, hits: 1, state: 'tracked' as const };
      });
      prev = out.map((o) => ({ id: o.track_id, box: o, hits: o.hits }));
      return out;
    },
    reset: vi.fn(() => { prev = []; }),
    config: () => ({ highThresh: 0.25, lowThresh: 0.1, newTrackThresh: 0.25, matchIou: 0.3, secondMatchIou: 0.2, tentativeMatchIou: 0.2, trackBuffer: 15, minHits: 1, classAware: true }),
    info: () => ({ frameId, activeTracks: prev.length, lostTracks: 0, config: tracker.config() }),
    free: vi.fn(() => { prev = []; }),
  };
  return tracker;
}

function makeDetectorFromSources(
  sources: readonly SyntheticVideoSource[],
  opts?: { uncertainAtMs?: readonly number[]; dropEmptyAtMs?: readonly number[]; extraCompareAtMs?: readonly number[]; modelId?: string; modelName?: string },
): FrameDetector {
  const byClip = new Map(sources.map((s) => [s.clip, s]));
  const near = (ts: number, list?: readonly number[]) => list?.some((t) => Math.abs(t - ts) <= 260) ?? false;
  return {
    modelId: opts?.modelId ?? 'm_primary', modelName: opts?.modelName ?? 'folo-s-primary',
    async detect(frame: DecodedVideoFrame): Promise<ScoredBox[]> {
      const src = byClip.get(frame.clip);
      if (!src || near(frame.timestampMs, opts?.dropEmptyAtMs)) return [];
      const uncertain = near(frame.timestampMs, opts?.uncertainAtMs);
      const boxes: ScoredBox[] = src.groundTruthAt(frame.timestampMs).filter((b) => !b.dropped)
        .map((b) => ({ class: b.class, name: b.name, score: uncertain ? 0.34 : 0.91, x1: b.x1, y1: b.y1, x2: b.x2, y2: b.y2 }));
      if (near(frame.timestampMs, opts?.extraCompareAtMs)) boxes.push({ class: 1, name: 'ball', score: 0.88, x1: 380, y1: 210, x2: 410, y2: 240 });
      return boxes;
    },
  };
}

const tinyEncode = async (f: DecodedVideoFrame) => new Blob([`${f.clip}:${f.timestampMs}`], { type: 'image/jpeg' });

describe('video scanner orchestration', () => {
  it('scans multi-clip fixed-camera footage with uncertainty, disappearance, border-exit suppression, disagreement, burst resets, and bounded blob cache', async () => {
    const game = (clip: string, subjects: SyntheticSubject[]) => createSyntheticVideoSource({ clip, durationMs: 12_000, fps: 6, subjects });
    const player = { class: 0, name: 'player', width: 28, height: 48 };
    const game1 = game('game.mp4', [
      { ...player, id: 1, x0: 200, y0: 180, vx: 18, vy: 2, dropRangesMs: [[3900, 4100]] },
      { ...player, id: 2, x0: 70, y0: 200, vx: -50, vy: 0 },
      { ...player, id: 3, x0: 500, y0: 210, vx: 12, vy: -2 },
    ]);
    const sources = [
      game1,
      game('game2.mp4', [{ ...player, id: 10, x0: 150, y0: 190, vx: 26, vy: 0 }, { ...player, id: 11, x0: 620, y0: 220, vx: -20, vy: 1 }]),
      game('game3.mp4', [{ ...player, id: 20, x0: 120, y0: 170, vx: 32, vy: 3 }]),
    ];
    const [fA, fB] = await Promise.all([game1.seekFrame(1000), game1.seekFrame(6000)]);
    expect(hammingDistance(dhashRgba(fA.rgba, fA.width, fA.height), dhashRgba(fB.rgba, fB.width, fB.height))).toBe(0);

    const stubTracker = makeStubTracker(), progress: ScanProgress[] = [];
    const res = await scanVideoClips({
      sources, detector: makeDetectorFromSources(sources, { uncertainAtMs: [6000], dropEmptyAtMs: [8000] }),
      compareDetector: makeDetectorFromSources(sources, { extraCompareAtMs: [10_000], modelId: 'm_compare', modelName: 'folo-m-compare' }),
      createTracker: () => stubTracker, samplingConfig: { maxSamples: 80, strideSec: 0.5, representativeTestBudget: 8 },
      selectionOptions: { budget: 18 }, maxCachedJpegs: 6, encodeFrame: tinyEncode, onProgress: (p) => progress.push(p),
    });
    const borderFrame = res.selectedFrames.find((f) => f.candidate.clip === 'game.mp4' && Math.abs(f.candidate.timestampMs - 2000) <= 500);
    expect([
      res.cancelled, res.usedTracker, vi.mocked(stubTracker.reset).mock.calls.length >= 2, vi.mocked(stubTracker.free).mock.calls.length,
      res.maxRetainedBlobs <= 6, res.representativeFrames.length >= 4,
      res.representativeFrames.every((f) => f.candidate.clip === 'game3.mp4' && f.candidate.splitHint === 'test' && f.candidate.representative),
      res.selectedFrames.every((f) => f.candidate.clip !== 'game3.mp4'),
      res.selectedFrames.some((f) => f.candidate.splitHint === 'train'), res.selectedFrames.some((f) => f.candidate.splitHint === 'val'),
      res.selection.reasonCounts.uncertain > 0, res.selection.reasonCounts.disappeared > 0,
      res.selection.reasonCounts.empty_frame > 0, res.selection.reasonCounts.disagreement > 0,
      borderFrame?.candidate.reasons.includes('disappeared') ?? false,
    ]).toEqual([false, true, true, 1, true, true, true, true, true, true, true, true, true, true, false]);
    expect([...new Set(progress.map((p) => p.phase))]).toEqual(expect.arrayContaining(['planning', 'scanning', 'ranking', 'encoding', 'done']));
  });

  it('supports real AbortController cancellation mid-scan and still frees owned trackers', async () => {
    const src = createSyntheticVideoSource({ clip: 'cancel.mp4', durationMs: 30_000, fps: 6, role: 'train' });
    const stubTracker = makeStubTracker(), ctrl = new AbortController(), phases: string[] = [];
    const res = await scanVideoClips({
      sources: [src], detector: makeDetectorFromSources([src]), createTracker: () => stubTracker,
      samplingConfig: { maxSamples: 60, strideSec: 0.5 }, encodeFrame: tinyEncode, signal: ctrl.signal,
      onProgress: (p) => { phases.push(p.phase); if (p.phase === 'scanning' && p.processedSamples === 4) ctrl.abort(); },
    });
    expect([res.cancelled, res.decodedFrames, res.selectedFrames, phases.at(-1), vi.mocked(stubTracker.free).mock.calls.length]).toEqual([true, 4, [], 'cancelled', 1]);
  });

  it('handles a 30-minute repeated-loop clip with bounded samples, final-second reach, zero cross-loop leakage, and clean cancellation', async () => {
    const loop = createLoopedStressSource({ clip: 'court-repeats-30min.webm', loopDurationMs: 30_000, totalDurationMs: 1_800_000, fps: 6 });
    const detector = makeDetectorFromSources([loop], { uncertainAtMs: [5_000, 35_000, 65_000, 1_205_000] });
    const res = await scanVideoClips({
      sources: [loop], detector, samplingConfig: { maxSamples: 120, burstFrames: 6, burstStepSec: 0.5, guardGapSec: 15, representativeTestBudget: 12 },
      selectionOptions: { budget: 30, guardGapSec: 15 }, maxCachedJpegs: 12, encodeFrame: tinyEncode,
    });
    const maxSec = Math.max(...[...res.plan.samples, ...res.plan.representativeHoldout].map((p) => p.timestampMs)) / 1000;
    expect([res.cancelled, res.decodedFrames <= 120, res.maxRetainedBlobs <= 12, maxSec >= 1795 && maxSec <= 1799.95, res.selection.droppedDuplicates > 0])
      .toEqual([false, true, true, true, true]);
    const kept = [...res.representativeFrames, ...res.selectedFrames].map((f) => f.candidate);
    for (let i = 0; i < kept.length; i++) for (let j = i + 1; j < kept.length; j++) expect(framesAreNearDuplicates(kept[i]!, kept[j]!)).toBe(false);

    const preAborted = new AbortController(); preAborted.abort();
    const abortedRes = await scanVideoClips({ sources: [loop], detector, signal: preAborted.signal });
    expect([abortedRes.cancelled, abortedRes.decodedFrames]).toEqual([true, 0]);
  });

  it('adapts both server /api/predict and folo-wasm Detector interfaces cleanly', async () => {
    const api = new MockApi('normal', 0);
    const src = createSyntheticVideoSource({ clip: 'adapter.mp4', durationMs: 2_000, role: 'train', eagerBlob: true });
    const frame = await src.seekFrame(500);
    expect(Array.isArray(await createServerFrameDetector(api, 'm_shapes_n', { conf: 0.2, iou: 0.7 }).detect(frame))).toBe(true);

    const fakeWasmDetector: Detector = {
      backend: 'cpu', info: () => ({ backend: 'cpu', device: 'wasm', adapter: null, fallback: null, arch: 'folo-n', imgsz: 640, classes: ['player'], modelId: 'm_wasm' }),
      detect: async (_img, w, h) => ({
        model_id: 'm_wasm', image: { width: w ?? 800, height: h ?? 450 },
        boxes: [{ class: 0, name: 'player', score: 0.77, x1: 100, y1: 100, x2: 140, y2: 160 }],
        timing: { preprocess_ms: 1, inference_ms: 2, postprocess_ms: 0.5, total_ms: 3.5 }, device: 'wasm',
      }),
      free() {},
    };
    const wasmBoxes = await createWasmFrameDetector({ detector: fakeWasmDetector, conf: 0.25 }).detect(frame);
    expect([wasmBoxes.length, wasmBoxes[0]!.name]).toEqual([1, 'player']);

    const seenReqs: { tag?: string | null; imageKey?: string }[] = [];
    const fakeEngine = {
      predict: async (req: { tag?: string | null; imageKey?: string }) => (seenReqs.push({ tag: req.tag, imageKey: req.imageKey }), {
        model_id: 'm_srv', image: { width: frame.width, height: frame.height }, boxes: [],
        timing: { preprocess_ms: 1, inference_ms: 1, postprocess_ms: 1, total_ms: 3 }, device: 'wasm',
      }),
    } as unknown as BrowserEngine;
    const engineDet = createWasmFrameDetector({ engine: fakeEngine, modelId: 'm_srv', backend: 'cpu', download: async () => new ArrayBuffer(0) });
    await engineDet.detect(frame); await engineDet.detect(await src.seekFrame(1000));
    expect([seenReqs.length, typeof seenReqs[0]!.tag === 'string' && seenReqs[0]!.tag!.length > 0, seenReqs[1]!.tag === seenReqs[0]!.tag, seenReqs.every((r) => r.imageKey === undefined)])
      .toEqual([2, true, true, true]);
  });

  it('rejects duplicate clip names, cancels cleanly during encoding, and handles HTML video frame-0/abort/dispose', async () => {
    const used = new Set<string>();
    expect([uniqueClipName('game.mp4', used), uniqueClipName('game.mp4', used), uniqueClipName('game.mp4', used)]).toEqual(['game.mp4', 'game-2.mp4', 'game-3.mp4']);
    const dupA = createSyntheticVideoSource({ clip: 'game.mp4', durationMs: 4_000 }), dupB = createSyntheticVideoSource({ clip: 'game.mp4', durationMs: 4_000 });
    await expect(scanVideoClips({ sources: [dupA, dupB], detector: makeDetectorFromSources([dupA]) })).rejects.toThrow(/duplicate video clip name/i);

    const sTrain = createSyntheticVideoSource({ clip: 'enc-tr.mp4', durationMs: 6_000, role: 'train' });
    const sTest = createSyntheticVideoSource({ clip: 'enc-te.mp4', durationMs: 6_000, role: 'test' });
    const ctrl = new AbortController(), phases: string[] = [];
    let encodes = 0;
    const encCancelled = await scanVideoClips({
      sources: [sTrain, sTest], detector: makeDetectorFromSources([sTrain, sTest]),
      samplingConfig: { maxSamples: 12, strideSec: 1.0, representativeTestBudget: 4 }, selectionOptions: { budget: 6 }, maxCachedJpegs: 0,
      signal: ctrl.signal, encodeFrame: async (f) => { if (++encodes === 2) ctrl.abort(); return tinyEncode(f); }, onProgress: (p) => phases.push(p.phase),
    });
    expect([encCancelled.cancelled, encCancelled.selectedFrames, encCancelled.representativeFrames, phases.at(-1)]).toEqual([true, [], [], 'cancelled']);

    const revoked = vi.spyOn(URL, 'revokeObjectURL').mockImplementation(() => {});
    vi.spyOn(URL, 'createObjectURL').mockReturnValue('blob:fake-video');
    class FakeVideo extends EventTarget {
      readyState = 0; videoWidth = 16; videoHeight = 12; duration = 10; currentTime = 0;
      private url = '';
      get src() { return this.url; }
      set src(url: string) { this.url = url; this.readyState = 1; queueMicrotask(() => this.dispatchEvent(new Event('loadedmetadata'))); }
      pause() {} removeAttribute() { this.url = ''; } load() {}
    }
    const createdVideo = new FakeVideo();
    const fakeCanvas = { width: 0, height: 0, getContext: () => ({ drawImage: () => {}, getImageData: (_x: number, _y: number, w: number, h: number) => ({ data: new Uint8ClampedArray(w * h * 4).fill(128) }) }) };
    vi.stubGlobal('document', { createElement: (tag: string) => tag === 'canvas' ? fakeCanvas : createdVideo });
    try {
      const htmlSrc = await createHtmlVideoFrameSource(new Blob(['vid'], { type: 'video/mp4' }), 'cam.mp4', { seekTimeoutMs: 600 });
      const f0Promise = htmlSrc.seekFrame(0);
      await Promise.resolve(); createdVideo.readyState = 2; createdVideo.dispatchEvent(new Event('loadeddata'));
      const f0 = await f0Promise;
      expect([f0.width, f0.timestampMs]).toEqual([16, 0]);

      const seekCtrl = new AbortController(), abortSeek = htmlSrc.seekFrame(5_000, seekCtrl.signal);
      await Promise.resolve(); seekCtrl.abort();
      await expect(abortSeek).rejects.toMatchObject({ name: 'AbortError' });

      const disposeSeek = htmlSrc.seekFrame(7_000);
      await Promise.resolve(); htmlSrc.dispose();
      await expect(disposeSeek).rejects.toThrow(/disposed/i);
      expect([fakeCanvas.width, revoked.mock.calls.length]).toEqual([0, 1]);
    } finally { vi.unstubAllGlobals(); }
  });
});

describe('video handoff end-to-end against MockApi', () => {
  it('uploads with provenance and empty proposals, enforces reviewed_only, exports 3-way dataset, gates fine-tune on confirmation, and runs matched eval', async () => {
    vi.useFakeTimers(); vi.setSystemTime(Date.parse('2026-11-10T12:00:00Z'));
    const api = new MockApi('normal', 0);
    for (const id of ['run_7d1e', 'run_q4n2', 'run_q7c5']) await api.stopRun(id);
    vi.advanceTimersByTime(1500);

    const sources = [{ id: 1, x0: 20, y0: 25, vx: 18, vy: 2 }, { id: 2, x0: 120, y0: 30, vx: -16, vy: 1 }, { id: 3, x0: 40, y0: 40, vx: 15, vy: -2 }]
      .map((player) => createSyntheticVideoSource({ clip: `game${player.id}.mp4`, durationMs: 6_000, fps: 6, width: 160, height: 90, subjects: [{ ...player, class: 0, name: 'player', width: 12, height: 22 }] }));
    const scan = await scanVideoClips({
      sources, detector: makeDetectorFromSources(sources, { uncertainAtMs: [1000, 3000], dropEmptyAtMs: [4000] }),
      samplingConfig: { maxSamples: 30, strideSec: 1.0, representativeTestBudget: 4 }, selectionOptions: { budget: 10 },
    });

    const emptyFrame = scan.selectedFrames.find((f) => f.candidate.boxes.length === 0)!;
    const sampleMeta = toUploadMeta(emptyFrame, { modelId: 'm_shapes_e5', modelName: 'shapes-n-early' });
    const clampedMeta = toUploadMeta({ ...emptyFrame, candidate: { ...emptyFrame.candidate, boxes: [{ class: 0, name: 'player', score: 0.8, x1: 10, y1: 10, x2: 10.4, y2: 30 }, { class: 0, name: 'player', score: 0.8, x1: -5, y1: 10, x2: 25, y2: 40 }] } });
    expect([sampleMeta.meta.boxes, sampleMeta.meta.provenance?.proposed_boxes, /^[0-9a-f]{16}$/.test(sampleMeta.meta.provenance?.dhash ?? ''), clampedMeta.meta.boxes, clampedMeta.meta.provenance?.proposed_boxes])
      .toEqual([[], 0, true, [{ class: 0, x1: 0, y1: 10, x2: 25, y2: 40 }], 1]);

    const uploaded = await uploadVideoSelectionToJob(api, {
      jobName: 'court-active-loop', classes: ['player', 'ball'], selectedFrames: scan.selectedFrames, representativeFrames: scan.representativeFrames,
      modelId: 'm_shapes_e5', modelName: 'shapes-n-early',
    });
    const unreviewedPage = await api.labelImages(uploaded.job.id, { reviewed: false, limit: 100 });
    const reviewedPage0 = await api.labelImages(uploaded.job.id, { reviewed: true, limit: 100 });
    expect([
      uploaded.added.added.length, uploaded.added.skipped,
      uploaded.added.added.every((im) => im.status === 'labeled' && im.source === 'model' && im.reviewed === false && Boolean(im.provenance?.clip)),
      unreviewedPage.total, reviewedPage0.total,
    ]).toEqual([scan.selectedFrames.length + scan.representativeFrames.length, [], true, uploaded.added.added.length, 0]);

    const exportReq = buildVideoDatasetRequest({ name: 'court-v1', guardGapSec: 15, dedupDhashDistance: DEFAULT_DHASH_THRESHOLD, dedupLocalLuma: true });
    await expect(exportReviewedVideoDataset(api, uploaded.job.id, exportReq)).rejects.toBeInstanceOf(UnreviewedTestHoldoutError);

    for (let i = 0; i < unreviewedPage.images.length; i++) {
      const im = unreviewedPage.images[i]!;
      const updated = i === 0 ? await api.updateLabelImage(uploaded.job.id, im.id, [{ class: 0, x1: 10, y1: 10, x2: 40, y2: 50 }]) : await api.reviewLabelImage(uploaded.job.id, im.id, true);
      expect([updated.reviewed, updated.provenance?.clip]).toEqual([true, im.provenance?.clip]);
    }

    const { preview, dataset } = await exportReviewedVideoDataset(api, uploaded.job.id, exportReq);
    expect([
      preview.strategy, preview.reviewed_only, preview.train_images > 0, preview.val_images > 0, preview.test_images > 0,
      preview.train_clips ?? [], preview.val_clips ?? [], preview.test_clips ?? [], preview.warnings ?? [],
      dataset.splits, (await api.labelJob(uploaded.job.id)).last_export?.test_images,
    ]).toEqual(['temporal_blocks', true, true, true, true, ['game1.mp4'], ['game2.mp4'], ['game3.mp4'], [], { train: preview.train_images, val: preview.val_images, test: preview.test_images }, preview.test_images]);

    const cfg = buildFineTuneTrainConfig({ name: 'court-ft', datasetId: dataset.id, baseModel: await api.model('m_shapes_e5'), epochs: 20, imgsz: 640 });
    await expect(startConfirmedFineTune(api, cfg, false)).rejects.toThrow(/confirmation/i);
    const waitPromise = waitForTrainingRun(api, (await startConfirmedFineTune(api, cfg, true)).id, { pollIntervalMs: 100 });
    await vi.advanceTimersByTimeAsync(1500 + 600 * 1000 + 2000);
    const finished = await waitPromise;
    expect([finished.status, Boolean(finished.model_id)]).toEqual(['completed', true]);

    const origVal = api.valModel.bind(api), valSpy = vi.spyOn(api, 'valModel');
    const pair = { datasetId: dataset.id, beforeModelId: 'm_shapes_e5', afterModelId: finished.model_id!, imgsz: 640, conf: 0.25, iou: 0.7 };
    const evalImproved = await evaluateBeforeAfterModels(api, { ...pair });
    expect(valSpy).toHaveBeenCalledTimes(2);
    expect(valSpy).toHaveBeenNthCalledWith(1, { model_id: 'm_shapes_e5', dataset_id: dataset.id, split: 'test', imgsz: 640, conf: 0.25, iou: 0.7 }, undefined);
    expect(valSpy).toHaveBeenNthCalledWith(2, { model_id: finished.model_id!, dataset_id: dataset.id, split: 'test', imgsz: 640, conf: 0.25, iou: 0.7 }, undefined);
    const evalRegressed = await evaluateBeforeAfterModels(api, { ...pair, beforeModelId: pair.afterModelId, afterModelId: pair.beforeModelId });
    expect([evalImproved.split, evalImproved.splitRole, evalImproved.comparison.settingsMatched, evalImproved.comparison.disclosure, evalImproved.comparison.verdict, evalRegressed.comparison.settingsMatched, evalRegressed.comparison.verdict])
      .toEqual(['test', 'untouched_test', true, null, 'improved', true, 'regressed']);

    type EditReport = (report: ValReport) => ValReport;
    const unchanged: EditReport = (r) => r;
    const evaluateEdited = (before: EditReport, after: EditReport) => {
      valSpy.mockImplementationOnce(async (body) => before(await origVal(body))).mockImplementationOnce(async (body) => after(await origVal(body)));
      return evaluateBeforeAfterModels(api, { ...pair });
    };
    const expectDrift = async (reason: string, pattern: RegExp, before: EditReport, after: EditReport) => {
      const { comparison } = await evaluateEdited(before, after);
      expect([comparison.settingsMatched, comparison.verdict], reason).toEqual([false, 'unmatched']);
      expect(comparison.settingDifferences, reason).toContainEqual(expect.stringMatching(pattern));
    };

    await expectDrift('checkpoint preset drift', /imgsz=640.*imgsz=512/, unchanged, (r) => ({ ...r, imgsz: 512 }));
    await expectDrift('labels edited', /ground-truth box count differs/i, unchanged, (r) => r.thresholds ? { ...r, thresholds: { ...r.thresholds, per_class: r.thresholds.per_class.map((c, i) => i === 0 ? { ...c, truths: c.truths + 5 } : c) } } : r);
    const zeroVsNonZero = await evaluateEdited((r) => r.thresholds ? { ...r, thresholds: { ...r.thresholds, per_class: [] } } : r, unchanged);
    expect([zeroVsNonZero.beforeSnapshot.boxes, zeroVsNonZero.afterSnapshot.boxes > 0, zeroVsNonZero.comparison.verdict]).toEqual([0, true, 'unmatched']);
    await expectDrift('revision changed', /dataset revision/i, (r) => ({ ...r, dataset_revision: 'split:aaa' }), (r) => ({ ...r, dataset_revision: 'split:bbb' }));
    const omitRevision: EditReport = ({ dataset_revision: _omit, ...rest }) => rest;
    await expectDrift('both revisions missing', /dataset revision/i, omitRevision, omitRevision);

    valSpy.mockRestore();
    const valDefaultSpy = vi.spyOn(api, 'valModel');
    const onValOnly = await evaluateBeforeAfterModels(api, { datasetId: 'ds_shapes', beforeModelId: 'm_shapes_e5', afterModelId: 'm_shapes_n', imgsz: 640, iou: 0.7 });
    expect(valDefaultSpy).toHaveBeenNthCalledWith(1, { model_id: 'm_shapes_e5', dataset_id: 'ds_shapes', split: 'val', imgsz: 640, conf: 0.001, iou: 0.7 }, undefined);
    expect([onValOnly.settings.conf, onValOnly.split, onValOnly.splitRole, /checkpoint/i.test(onValOnly.comparison.disclosure ?? '')]).toEqual([0.001, 'val', 'checkpoint_val', true]);
  });

  it('uploads reserved test frames before train/val and flags skipped reserved-test collisions without rewriting reviewed labels', async () => {
    const api = new MockApi('normal', 0);
    const src = createSyntheticVideoSource({ clip: 'shared.mp4', durationMs: 4_000, width: 64, height: 36, subjects: [{ id: 1, class: 0, name: 'player', x0: 4, y0: 6, vx: 14, vy: 0, width: 10, height: 16 }] });
    const [fShared, fOther] = await Promise.all([src.seekFrame(1000), src.seekFrame(3000)]);
    const sharedBlob = encodeRgbaToBmp24(fShared.rgba, fShared.width, fShared.height), otherBlob = encodeRgbaToBmp24(fOther.rgba, fOther.width, fOther.height);
    const mkSelected = (id: string, fileName: string, splitHint: 'train' | 'val' | 'test', blob: Blob, representative = false): SelectedVideoFrame => ({
      fileName, blob, candidate: {
        id, clip: `${splitHint}.mp4`, timestampMs: 1000, frameIndex: 6, width: 64, height: 36, dhash: dhashRgba(fShared.rgba, fShared.width, fShared.height),
        boxes: [{ class: 0, name: 'player', score: 0.85, x1: 4, y1: 4, x2: 20, y2: 20 }],
        reasons: representative ? ['representative_holdout'] : ['uncertain'], detail: representative ? 'holdout' : 'uncertain',
        uncertaintyScore: representative ? 0 : 0.7, disappearanceScore: 0, disagreementScore: 0, priorityScore: representative ? 0 : 0.7, splitHint, representative,
      },
    });

    const trainCollide = mkSelected('tr_dup', 'train-dup.bmp', 'train', sharedBlob), trainUnique = mkSelected('tr_ok', 'train-ok.bmp', 'train', otherBlob);
    const repTest = mkSelected('te_res', 'test-reserved.bmp', 'test', sharedBlob, true);
    repTest.candidate.dhash = 0x1234_5678_9abc_def0n;
    expect((await api.system()).features).toEqual(expect.arrayContaining(['label_provenance', 'label_video_splits']));

    const freshRes = await uploadVideoSelectionToJob(api, { jobName: 'test-first-order', classes: ['player'], selectedFrames: [trainCollide, trainUnique], representativeFrames: [repTest] });
    expect([
      freshRes.uploadedFiles, freshRes.skippedTestFrames, freshRes.testUploadConflict,
      freshRes.added.added.map((im) => [im.file, im.provenance?.split_hint]),
      freshRes.added.added[0]!.provenance?.dhash,
    ]).toEqual([
      ['test-reserved.bmp', 'train-dup.bmp', 'train-ok.bmp'], [], null,
      [['test-reserved.bmp', 'test'], ['train-dup.bmp', 'train'], ['train-ok.bmp', 'train']],
      formatDhash(dhashRgba(fShared.rgba, fShared.width, fShared.height)),
    ]);

    for (const im of freshRes.added.added.filter((im) => im.provenance?.split_hint === 'train')) await api.reviewLabelImage(freshRes.job.id, im.id, true);
    const splitReq = buildVideoDatasetRequest({ valFraction: 0, guardGapSec: 15, dedupDhashDistance: null });
    await expect(exportReviewedVideoDataset(api, freshRes.job.id, splitReq)).rejects.toBeInstanceOf(UnreviewedTestHoldoutError);
    await expect(api.createLabelDataset(freshRes.job.id, splitReq)).rejects.toMatchObject({ status: 400, code: 'invalid_dataset' });

    const randReq = buildVideoDatasetRequest({ name: 'rand-reviewed', valFraction: 0, reviewedOnly: true, splitStrategy: 'random' });
    const randOk = await api.previewLabelDataset(freshRes.job.id, randReq), randExported = await exportReviewedVideoDataset(api, freshRes.job.id, randReq);
    expect([randReq.guard_gap_s, randOk.train_images, randOk.excluded_unreviewed, (randOk.warnings ?? []).some((w) => /reserved untouched test/i.test(w)), randExported.dataset.splits])
      .toEqual([undefined, 2, 1, false, { train: 2, val: 0, test: 0 }]);

    const testImg = freshRes.added.added.find((im) => im.provenance?.split_hint === 'test')!;
    await api.reviewLabelImage(freshRes.job.id, testImg.id, true);
    const { preview: dedupPrev } = await exportReviewedVideoDataset(api, freshRes.job.id, splitReq);
    expect([dedupPrev.test_images, dedupPrev.train_images, dedupPrev.excluded_near_duplicates]).toEqual([1, 1, 1]);

    const reviewedBox = { class: 0, x1: 12, y1: 12, x2: 30, y2: 30 };
    await api.updateLabelImage(freshRes.job.id, testImg.id, [reviewedBox]);
    const reupload = { existingJobId: freshRes.job.id, selectedFrames: [], representativeFrames: [repTest] };
    const conflictErr = await uploadVideoSelectionToJob(api, reupload).catch((e: unknown) => e);
    const afterConflict = (await api.labelImages(freshRes.job.id, { ids: [testImg.id] })).images[0]!;
    const allowedRes = await uploadVideoSelectionToJob(api, { ...reupload, allowSkippedTest: true });
    expect([
      conflictErr instanceof ReservedTestUploadConflictError, (conflictErr as ReservedTestUploadConflictError).skippedTestFrames.map((s) => s.file),
      afterConflict.reviewed, afterConflict.boxes, afterConflict.provenance?.split_hint,
      allowedRes.skippedTestFrames.map((s) => s.file), /reserved test holdout conflict/i.test(allowedRes.testUploadConflict ?? ''), allowedRes.warnings,
    ]).toEqual([true, ['test-reserved.bmp'], true, [reviewedBox], 'test', ['test-reserved.bmp'], true, [allowedRes.testUploadConflict]]);

    const crowded = toUploadMeta({
      ...repTest,
      candidate: { ...repTest.candidate, boxes: Array.from({ length: 1_050 }, (_, idx) => ({ class: 0, name: 'player', score: (idx + 1) / 1_050, x1: 2 + (idx % 10), y1: 2, x2: 20 + (idx % 10), y2: 20 })) },
    });
    expect([crowded.meta.boxes?.length, crowded.meta.provenance?.proposed_boxes, crowded.meta.boxes?.[0]?.x1]).toEqual([1_000, 1_000, 11]);
  });

  it('matches Rust server split guard-gap ordering, untimed test protection, and strict clip validation in MockApi', async () => {
    const api = new MockApi('normal', 0), job = await api.createLabelJob({ name: 'mock-parity', classes: ['player'] });
    const makeBmp = (seed: number) => {
      const rgba = new Uint8ClampedArray(32 * 24 * 4);
      for (let i = 0; i < 32 * 24; i++) {
        rgba[i * 4] = (i * 7 + seed * 41) & 0xff; rgba[i * 4 + 1] = (i * 13 + seed * 19) & 0xff;
        rgba[i * 4 + 2] = (i * 29 + seed * 53) & 0xff; rgba[i * 4 + 3] = 255;
      }
      return encodeRgbaToBmp24(rgba, 32, 24);
    };
    const added = await api.addLabelImages(job.id, [
      new File([makeBmp(1)], 't0.bmp', { type: 'image/bmp' }), new File([makeBmp(2)], 't100.bmp', { type: 'image/bmp' }),
      new File([makeBmp(3)], 'v105.bmp', { type: 'image/bmp' }), new File([makeBmp(4)], 'utest.bmp', { type: 'image/bmp' }),
      new File([makeBmp(5)], 'utrain.bmp', { type: 'image/bmp' }),
    ], undefined, [
      { file: 't0.bmp', boxes: [], provenance: { clip: 'clip_a.mp4', timestamp_ms: 0, split_hint: 'train' } },
      { file: 't100.bmp', boxes: [], provenance: { clip: 'clip_a.mp4', timestamp_ms: 100_000, split_hint: 'train' } },
      { file: 'v105.bmp', boxes: [], provenance: { clip: 'clip_a.mp4', timestamp_ms: 105_000, split_hint: 'val' } },
      { file: 'utest.bmp', boxes: [], provenance: { clip: 'clip_u.mp4', split_hint: 'test' } },
      { file: 'utrain.bmp', boxes: [], provenance: { clip: 'clip_u.mp4', timestamp_ms: 50_000, split_hint: 'train' } },
    ]);
    for (const im of added.added) await api.reviewLabelImage(job.id, im.id, true);

    const prev = await api.previewLabelDataset(job.id, { reviewed_only: true, split_strategy: 'temporal_blocks', guard_gap_s: 15, val_fraction: 0.2 });
    const noVal = await api.previewLabelDataset(job.id, { reviewed_only: true, split_strategy: 'temporal_blocks', guard_gap_s: 15, val_fraction: 0 });
    const badPrev = await api.previewLabelDataset(job.id, { reviewed_only: true, split_strategy: 'temporal_blocks', test_clips: ['clip_u.mp4', 'typo.mp4'] });
    expect([prev.train_images, prev.val_images, prev.test_images, prev.excluded_guard_gap, prev.test_clips, noVal.val_images, noVal.train_images, (badPrev.warnings ?? []).some((w) => /typo\.mp4/.test(w))])
      .toEqual([1, 1, 1, 2, ['clip_u.mp4'], 0, 3, true]);
    await expect(api.createLabelDataset(job.id, { reviewed_only: true, split_strategy: 'temporal_blocks', test_clips: ['clip_u.mp4', 'typo.mp4'] })).rejects.toMatchObject({ status: 400, code: 'invalid_dataset' });

    const plainJob = await api.createLabelJob({ name: 'plain-imgs', classes: ['player'] });
    for (const im of (await api.addLabelImages(plainJob.id, [new File([makeBmp(10)], 'a.bmp', { type: 'image/bmp' }), new File([makeBmp(11)], 'b.bmp', { type: 'image/bmp' })])).added) {
      await api.updateLabelImage(plainJob.id, im.id, []);
    }
    const plainPrev = await api.previewLabelDataset(plainJob.id, { val_fraction: 0.5 });
    expect([plainPrev.train_clips, plainPrev.val_clips, plainPrev.test_clips]).toEqual([undefined, undefined, undefined]);

    const atomicJob = await api.createLabelJob({ name: 'atomic-chunk', classes: ['player'] });
    await expect(api.addLabelImages(atomicJob.id, [new File([makeBmp(20)], 'ok.bmp', { type: 'image/bmp' }), new File([makeBmp(21)], 'bad.bmp', { type: 'image/bmp' })], undefined, [
      { file: 'ok.bmp', boxes: [{ class: 0, x1: 2, y1: 2, x2: 10, y2: 10 }] },
      { file: 'bad.bmp', boxes: [{ class: 9, x1: 2, y1: 2, x2: 10, y2: 10 }] },
    ])).rejects.toMatchObject({ status: 400, code: 'invalid_body' });
    expect((await api.labelJob(atomicJob.id)).counts.images).toBe(0);

    const dupBytes = makeBmp(33);
    const [u1, u2] = await Promise.all([
      api.addLabelImages(atomicJob.id, [new File([dupBytes], 'race1.bmp', { type: 'image/bmp' })]),
      api.addLabelImages(atomicJob.id, [new File([dupBytes], 'race2.bmp', { type: 'image/bmp' })]),
    ]);
    expect([u1.added.length + u2.added.length, u1.skipped.length + u2.skipped.length, (await api.labelJob(atomicJob.id)).counts.images]).toEqual([1, 1, 1]);
  });
});
