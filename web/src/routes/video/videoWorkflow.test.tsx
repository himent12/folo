// @vitest-environment happy-dom
// End-to-end Vitest UI tests for Active learning from video (#/datasets/label/video), LabelJobs entry, and Playground handoff.
import { flush } from 'fw';
import { afterEach, describe, expect, it, vi } from 'vitest';
import { hub, type Api } from '$lib/api/index';
import { MockApi } from '$lib/api/mock';
import type { Prediction, Run, ValReport } from '$lib/api/types';
import { parse, router, section } from '$lib/router';
import { backPath } from '$lib/shell/shortcuts';
import { encodeRgbaToBmp24 } from '$lib/video/scanner';
import LabelJobs from '../LabelJobs';
import Playground from '../Playground';
import { mockVideoMedia, selectFiles, setupVideoElement } from '../playground/testHelpers';
import {
  btn, chooseOpt, click, deferred, openRoute, q, qa, stubDialogEnv, teardownRoute, textOf, typeIn, until,
} from '../routeTestHarness.testing';
import VideoActiveLearning from '../VideoActiveLearning';
import { clearPendingVideoHandoff, consumePendingVideoHandoff, setPendingVideoHandoff } from './handoffStore';
import { formatTimestampMs } from './helpers';

afterEach(() => {
  clearPendingVideoHandoff();
  teardownRoute();
});

function stubBlobUrls() {
  let seq = 0;
  const created: string[] = [];
  const revoked: string[] = [];
  vi.spyOn(URL, 'createObjectURL').mockImplementation(() => {
    const url = `blob:video-test/${++seq}`;
    created.push(url);
    return url;
  });
  vi.spyOn(URL, 'revokeObjectURL').mockImplementation((u) => { revoked.push(u); });
  return { created, revoked };
}

function makeValReport(opts: {
  modelId: string;
  datasetId: string;
  datasetRevision?: string | null;
  split: 'train' | 'val' | 'test';
  imgsz: number;
  images: number;
  perClass: { class: number; map50: number; map50_95: number; precision: number; recall: number; truths: number }[];
}): ValReport {
  const n = Math.max(1, opts.perClass.length);
  const mean = (fn: (c: typeof opts.perClass[number]) => number) => opts.perClass.reduce((a, c) => a + fn(c), 0) / n;
  return {
    model_id: opts.modelId,
    dataset_id: opts.datasetId,
    dataset_name: 'court-eval',
    ...(opts.datasetRevision === undefined ? { dataset_revision: `rev:${opts.datasetId}:${opts.split}` } : opts.datasetRevision ? { dataset_revision: opts.datasetRevision } : {}),
    split: opts.split,
    imgsz: opts.imgsz,
    images: opts.images,
    val: {
      map50: mean((c) => c.map50),
      map50_95: mean((c) => c.map50_95),
      precision: mean((c) => c.precision),
      recall: mean((c) => c.recall),
      per_class: opts.perClass.map(({ class: cls, map50, map50_95, precision, recall }) => ({ class: cls, map50, map50_95, precision, recall })),
    },
    timing: { total_s: 0.4, per_image_ms: 10 },
    thresholds: {
      global: { best_conf: 0.35, best_f1: 0.8, precision: mean((c) => c.precision), recall: mean((c) => c.recall) },
      macro_f1: 0.8,
      per_class: opts.perClass.map((c) => ({
        class: c.class, best_conf: 0.35, best_f1: 0.8, precision: c.precision, recall: c.recall, truths: c.truths, preds: c.truths,
      })),
    },
  };
}

function stubHtmlVideoMetadata(durationSec = 18, width = 640, height = 360) {
  const origCreate = document.createElement.bind(document);
  vi.spyOn(document, 'createElement').mockImplementation(((tag: string, options?: ElementCreationOptions) => {
    const el = origCreate(tag, options);
    if (tag.toLowerCase() === 'video') {
      Object.defineProperty(el, 'videoWidth', { configurable: true, value: width });
      Object.defineProperty(el, 'videoHeight', { configurable: true, value: height });
      Object.defineProperty(el, 'duration', { configurable: true, value: durationSec });
      Object.defineProperty(el, 'readyState', { configurable: true, value: 4 });
      Object.defineProperty(el, 'src', {
        configurable: true,
        set() { queueMicrotask(() => el.dispatchEvent(new Event('loadedmetadata'))); },
        get() { return 'blob:stub'; },
      });
      vi.spyOn(el as HTMLVideoElement, 'pause').mockImplementation(() => {});
      vi.spyOn(el as HTMLVideoElement, 'load').mockImplementation(() => {});
    }
    if (tag.toLowerCase() === 'canvas') {
      vi.spyOn(el as HTMLCanvasElement, 'getContext').mockReturnValue({
        drawImage: vi.fn(),
        getImageData: vi.fn((_x: number, _y: number, w: number, h: number) => ({ data: new Uint8ClampedArray(w * h * 4), width: w, height: h })),
        createImageData: vi.fn((w: number, h: number) => ({ data: new Uint8ClampedArray(w * h * 4), width: w, height: h })),
        putImageData: vi.fn(),
      } as unknown as CanvasRenderingContext2D);
      vi.spyOn(el as HTMLCanvasElement, 'toBlob').mockImplementation((cb) => cb(null));
    }
    return el;
  }) as typeof document.createElement);
}

describe('Video active learning: routing, LabelJobs link, and Playground handoff', () => {
  it('routes #/datasets/label/video to label-video (not label-job), links from LabelJobs, and hands off video + model from Playground', async () => {
    expect(parse('#/datasets/label/video')).toMatchObject({ name: 'label-video', path: '/datasets/label/video', params: {} });
    expect(parse('#/datasets/label/video?job=lb_51d0').query.get('job')).toBe('lb_51d0');
    expect(parse('#/datasets/label/lb_51d0')).toMatchObject({ name: 'label-job', params: { id: 'lb_51d0' } });
    expect([section('label-video'), backPath({ name: 'label-video' })]).toEqual(['label-jobs', '/datasets/label']);

    // LabelJobs renders "From video" button linking to #/datasets/label/video when labeling is supported.
    const { target: ljTarget } = openRoute('/datasets/label', () => <LabelJobs />, { api: 'normal' });
    const fromVideoLink = await until(() => q<HTMLAnchorElement>('a[href="#/datasets/label/video"]', ljTarget), 'From video link');
    expect(textOf(fromVideoLink)).toBe('From video');

    // Handoff store clears after consume and rejects epoch mismatch.
    const sampleClip = new File(['ftyp'], 'match-clip.mp4', { type: 'video/mp4' });
    setPendingVideoHandoff({ file: sampleClip, modelId: 'm_hard_s' });
    hub.epoch++;
    expect(consumePendingVideoHandoff()).toBeNull();

    // Playground loads a video, exposes "Find review frames", stashes File + modelId, and navigates to /datasets/label/video.
    mockVideoMedia();
    const goSpy = vi.spyOn(router, 'go').mockImplementation(() => {});
    const pgApi = new MockApi('normal', 0);
    pgApi.imageUrl = async () => 'data:,';
    pgApi.predict = async (_input, opts) => ({
      model_id: opts.model_id, image: { width: 320, height: 180 }, boxes: [],
      timing: { preprocess_ms: 1, inference_ms: 2, postprocess_ms: 1, total_ms: 4 }, device: 'cpu',
    });
    const { target: pgTarget } = openRoute('/playground?model=m_hard_s', () => <Playground />, { api: pgApi });
    const videoInput = await until(() => qa<HTMLInputElement>('input[type="file"]', pgTarget).find((i) => i.accept.startsWith('video/mp4')), 'Playground video input');
    selectFiles(videoInput, [sampleClip]);
    const bar = await until(() => q('[data-media-bar="video"]', pgTarget), 'MediaBar video');
    const decoder = q<HTMLVideoElement>('video.media-decoder', pgTarget)!;
    const vid = setupVideoElement(decoder, { width: 320, height: 180, duration: 8 });
    vid.fire('loadedmetadata'); vid.fire('loadeddata'); flush();
    const reviewBtn = await until(() => {
      const b = q<HTMLButtonElement>('button[data-video-action="review-frames"]', bar);
      return b && !b.disabled ? b : null;
    }, 'Find review frames enabled');
    expect(textOf(reviewBtn)).toBe('Find review frames');
    click(reviewBtn);
    expect(goSpy).toHaveBeenCalledWith('/datasets/label/video');
    goSpy.mockRestore();

    // Mounting VideoActiveLearning consumes the pending handoff and preloads the clip + model.
    stubHtmlVideoMetadata(8, 320, 180);
    const { target: vidTarget } = openRoute('/datasets/label/video', () => <VideoActiveLearning />, { api: pgApi });
    await until(() => q('[data-handoff-banner]', vidTarget), 'handoff banner');
    expect(textOf(q('[data-handoff-banner]', vidTarget))).toContain('match-clip.mp4');
    await until(() => q('tr[data-clip-row="match-clip.mp4"]', vidTarget), 'handed-off clip row');
    const primarySel = await until(() => {
      const sel = q<HTMLSelectElement>('select[id$="-primary"]', vidTarget);
      return sel && sel.options.length > 0 ? sel : null;
    }, 'primary model selector');
    expect(primarySel.value).toBe('m_hard_s');
  });
});

describe('Video active learning: multi-clip scan, cancellation, filtering, and upload conflict handling', () => {
  it('supports live progress + real cancellation, full multi-clip triage with empty-frame badge & filters, object URL cleanup, and ReservedTestUploadConflictError banner', async () => {
    const urls = stubBlobUrls();
    const api = new MockApi('normal', 0);

    // Phase 1: Real cancellation mid-scan while predict is paused.
    let callIdx = 0;
    const holdCall = deferred<Prediction>();
    let abortedSignal: AbortSignal | undefined;
    const predictSpy = vi.spyOn(api as Api, 'predict').mockImplementation(async (_input, opts, sig) => {
      callIdx++;
      if (callIdx === 3) {
        abortedSignal = sig;
        sig?.addEventListener('abort', () => holdCall.reject(new DOMException('Aborted', 'AbortError')), { once: true });
        return holdCall.promise;
      }
      return {
        model_id: opts.model_id,
        image: { width: 800, height: 450 },
        boxes: [{ class: 0, name: 'bolt', score: 0.9, x1: 180, y1: 160, x2: 240, y2: 230 }],
        timing: { preprocess_ms: 1, inference_ms: 2, postprocess_ms: 1, total_ms: 4 },
        device: 'cpu',
      };
    });

    const { target, unmount } = openRoute('/datasets/label/video', () => <VideoActiveLearning />, { api });
    await until(() => q<HTMLSelectElement>('select[id$="-primary"]', target)?.options.length, 'models loaded');

    // Also verify multi-clip file picker duplicate-name disambiguation + clip role switching + clear/dispose.
    stubHtmlVideoMetadata(12, 640, 360);
    const fileInput = q<HTMLInputElement>('input[data-video-file-input]', target)!;
    selectFiles(fileInput, [
      new File(['a'], 'court.mp4', { type: 'video/mp4' }),
      new File(['b'], 'court.mp4', { type: 'video/mp4' }),
    ]);
    await until(() => q('tr[data-clip-row="court.mp4"]', target) && q('tr[data-clip-row="court-2.mp4"]', target), 'disambiguated duplicate clips');
    const roleSel = q<HTMLSelectElement>('tr[data-clip-row="court-2.mp4"] select', target)!;
    chooseOpt(roleSel, 'test');
    expect(roleSel.value).toBe('test');
    click(q<HTMLButtonElement>('tr[data-clip-row="court-2.mp4"] button[aria-label="Remove court-2.mp4"]', target)!);
    expect(q('tr[data-clip-row="court-2.mp4"]', target)).toBeNull();

    // Load 30-min looped stress fixture first to verify honest looped-stress warning.
    click(q<HTMLButtonElement>('button[data-load-demo="looped-stress"]', target)!);
    expect(textOf(q('[data-synthetic-warning]', target))).toContain('Never use looped repeats to claim real accuracy improvement');

    // Switch to 3-clip synthetic demo; set maxSamples=60 (contiguous 0.5s sweep) and reviewBudget=8 so upload stays fast.
    click(q<HTMLButtonElement>('button[data-load-demo="three-clip"]', target)!);
    expect(qa('tr[data-clip-row]', target)).toHaveLength(3);
    typeIn(q<HTMLInputElement>('input[id$="-budget"]', target)!, 8);
    typeIn(q<HTMLInputElement>('input[id$="-max-samples"]', target)!, 60);

    // Start scan -> wait until live progress is paused mid-scan on frame 3 -> click Cancel scan.
    click(q<HTMLButtonElement>('button[data-start-scan]', target)!);
    await until(() => abortedSignal && q('[data-scan-progress]', target), 'live scan progress paused mid-scan');
    expect(textOf(q('[data-scan-progress]', target))).toContain('samples');
    click(q<HTMLButtonElement>('button[data-cancel-scan]', target)!);
    await until(() => q('[data-scan-cancelled]', target), 'scan cancelled banner');
    expect(abortedSignal?.aborted).toBe(true);
    expect(q('[data-step-panel="footage"]', target)).not.toBeNull();

    // Phase 2: Full multi-clip scan triggering uncertain, disappeared, empty_frame, disagreement, and representative_holdout.
    const compareSel = q<HTMLSelectElement>('select[id$="-compare"]', target)!;
    const altModelId = [...compareSel.options].find((o) => o.value !== '__none__')!.value;
    chooseOpt(compareSel, altModelId);
    expect(compareSel.value).toBe(altModelId);

    const perModelCall = new Map<string, number>();
    predictSpy.mockImplementation(async (_input, opts) => {
      const n = (perModelCall.get(opts.model_id) ?? 0) + 1;
      perModelCall.set(opts.model_id, n);
      const isCompare = opts.model_id === altModelId;
      if (!isCompare) {
        // Frame 4: sudden empty drop after established interior track on frames 1-3.
        if (n === 4) {
          return { model_id: opts.model_id, image: { width: 800, height: 450 }, boxes: [], timing: { preprocess_ms: 1, inference_ms: 2, postprocess_ms: 1, total_ms: 4 }, device: 'cpu' };
        }
        // Frame 6: borderline confidence -> uncertain.
        const score = n === 6 ? 0.33 : 0.92;
        return {
          model_id: opts.model_id,
          image: { width: 800, height: 450 },
          boxes: [{ class: 0, name: 'bolt', score, x1: 220 + n * 4, y1: 180, x2: 270 + n * 4, y2: 240 }],
          timing: { preprocess_ms: 1, inference_ms: 2, postprocess_ms: 1, total_ms: 4 },
          device: 'cpu',
        };
      }
      // Compare model returns an extra box on frame 15 (far in time from frame 6 so it is perceptually distinct) -> disagreement.
      const extra = n === 15 ? [{ class: 1, name: 'nut', score: 0.89, x1: 420, y1: 190, x2: 470, y2: 240 }] : [];
      return {
        model_id: opts.model_id,
        image: { width: 800, height: 450 },
        boxes: [{ class: 0, name: 'bolt', score: 0.91, x1: 220 + n * 4, y1: 180, x2: 270 + n * 4, y2: 240 }, ...extra],
        timing: { preprocess_ms: 1, inference_ms: 2, postprocess_ms: 1, total_ms: 4 },
        device: 'cpu',
      };
    });

    click(q<HTMLButtonElement>('button[data-start-scan]', target)!);
    await until(() => q('[data-step-panel="queue"]', target), 'Step 2 Review queue');
    expect(perModelCall.get(altModelId)).toBeGreaterThan(0);

    // Untouched test holdout section & ranked hard-frame section are clearly separated.
    expect(qa('[data-holdout-section] [data-frame-card]', target).length).toBeGreaterThan(0);
    expect(qa('[data-hard-section] [data-frame-card]', target).length).toBeGreaterThan(0);
    expect(textOf(q('[data-hard-section]', target))).toContain('0 boxes (empty)');
    expect(urls.created.length).toBeGreaterThan(0);

    // Filter by reason ("Empty frame", "Uncertain", "Disagreement") -> shows matching candidates accurately.
    click(btn(target, /^Empty frame/, '[role="radio"]'));
    expect(qa('[data-holdout-section] [data-frame-card]', target)).toHaveLength(0);
    expect(qa('[data-hard-section] [data-frame-card]', target).length).toBeGreaterThanOrEqual(1);
    expect(textOf(q('[data-hard-section]', target))).toContain('0 boxes (empty)');
    click(btn(target, /^Uncertain/, '[role="radio"]'));
    expect(qa('[data-hard-section] [data-frame-card]', target).length).toBeGreaterThanOrEqual(1);
    click(btn(target, /^Disagreement/, '[role="radio"]'));
    expect(qa('[data-hard-section] [data-frame-card]', target).length).toBeGreaterThanOrEqual(1);

    // Filter by split ("Test") after resetting reason to "All" -> shows untouched representative test frames only.
    click(btn(target, /^All/, '[role="radio"]'));
    click(btn(target, /^Test/, '[role="radiogroup"][aria-label="Filter by split"] [role="radio"]'));
    expect(qa('[data-holdout-section] [data-frame-card]', target).length).toBeGreaterThan(0);
    expect(qa('[data-hard-section] [data-frame-card]', target)).toHaveLength(0);
    click(btn(target, /^All$/, '[role="radiogroup"][aria-label="Filter by split"] [role="radio"]'));

    // Filter by source clip -> restricts both hard and representative sections to that clip.
    const clipSel = q<HTMLSelectElement>('select[aria-label="Filter by source clip"]', target)!;
    expect(clipSel).not.toBeNull();
    chooseOpt(clipSel, 'court-demo-test.mp4');
    expect(qa('[data-holdout-section] [data-frame-card]', target).length).toBeGreaterThan(0);
    expect(qa('[data-hard-section] [data-frame-card]', target)).toHaveLength(0);
    chooseOpt(clipSel, '');
    expect(qa('[data-hard-section] [data-frame-card]', target).length).toBeGreaterThan(0);

    // Timestamp rounding happens before padding so 9,993 ms formats as 00:10.0 (not 00:010.0).
    expect(formatTimestampMs(9993)).toBe('00:10.0');
    expect(formatTimestampMs(59993)).toBe('01:00.0');
    expect(formatTimestampMs(3599990)).toBe('1:00:00.0');

    // Phase 3: Simulate ReservedTestUploadConflictError on upload — banner must show without silent bypass.
    const realAdd = api.addLabelImages.bind(api);
    const conflictSpy = vi.spyOn(api, 'addLabelImages').mockImplementationOnce(async (jobId, files, _prog, _meta) => {
      const job = await api.labelJob(jobId);
      return { added: [], skipped: [{ file: files[0]!.name, reason: 'duplicate of existing image in job' }], job };
    });
    typeIn(q<HTMLInputElement>('input[id$="-job-name"]', target)!, 'court-conflict-test');
    click(q<HTMLButtonElement>('button[data-upload-labeling]', target)!);
    const conflictBanner = await until(() => q('[data-test-upload-conflict]', target), 'ReservedTestUploadConflictError banner');
    expect(textOf(conflictBanner)).toContain('Reserved test holdout upload conflict');
    expect(textOf(conflictBanner)).toContain('Existing reviewed labels were not modified');
    expect(q('[data-upload-success]', target)).toBeNull();
    conflictSpy.mockRestore();

    // Phase 4: Successful upload sends reserved test frames FIRST and renders Labeling link.
    const uploadOrderSpy = vi.spyOn(api, 'addLabelImages').mockImplementation((jobId, files, prog, meta) => realAdd(jobId, files, prog, meta));
    typeIn(q<HTMLInputElement>('input[id$="-job-name"]', target)!, 'court-clean-job');
    click(q<HTMLButtonElement>('button[data-upload-labeling]', target)!);
    const uploadOutcome = await until(
      () => q('[data-upload-success]', target) ?? q('[data-test-upload-conflict]', target) ?? q('[data-step-panel="queue"] [role="alert"]', target),
      'upload outcome',
    );
    expect(uploadOutcome.hasAttribute('data-upload-success'), `unexpected upload outcome: ${textOf(uploadOutcome)}`).toBe(true);
    const successBanner = uploadOutcome;
    const sentMeta = uploadOrderSpy.mock.calls[0]?.[3] ?? [];
    expect(sentMeta[0]?.provenance?.split_hint).toBe('test');
    expect(q<HTMLAnchorElement>('[data-open-labeling-job]', successBanner)?.getAttribute('href')).toMatch(/^#\/datasets\/label\/lb_/);

    // Unmount revokes every preview object URL.
    const createdBeforeUnmount = [...urls.created];
    unmount();
    for (const u of createdBeforeUnmount) expect(urls.revoked).toContain(u);
  });
});

describe('Video active learning: Step 3 review gate, split preview, and explicit fine-tune confirmation', () => {
  it('blocks export while reserved test frames are unreviewed, unblocks after review, and requires explicit dialog confirmation before createRun', async () => {
    stubDialogEnv();
    const api = new MockApi('normal', 0);

    // Create a labeling job with 3 clips (train, val, untouched test) where test frames start unreviewed.
    const job = await api.createLabelJob({ name: 'gate-job', classes: ['player'] });
    const makeBmpFile = (name: string, shade: number) => {
      const rgba = new Uint8ClampedArray(64 * 36 * 4);
      for (let i = 0; i < rgba.length; i += 4) { rgba[i] = shade; rgba[i + 1] = (shade + 30) & 255; rgba[i + 2] = (shade + 60) & 255; rgba[i + 3] = 255; }
      return new File([encodeRgbaToBmp24(rgba, 64, 36)], name, { type: 'image/bmp' });
    };
    const uploaded = await api.addLabelImages(
      job.id,
      [
        makeBmpFile('clip-test-0.bmp', 10),
        makeBmpFile('clip-test-1.bmp', 45),
        makeBmpFile('clip-val-0.bmp', 90),
        makeBmpFile('clip-val-1.bmp', 135),
        makeBmpFile('clip-train-0.bmp', 180),
        makeBmpFile('clip-train-1.bmp', 225),
      ],
      undefined,
      [
        { file: 'clip-test-0.bmp', boxes: [{ class: 0, x1: 5, y1: 5, x2: 20, y2: 20 }], provenance: { clip: 'test.mp4', timestamp_ms: 1000, split_hint: 'test' } },
        { file: 'clip-test-1.bmp', boxes: [{ class: 0, x1: 10, y1: 5, x2: 25, y2: 20 }], provenance: { clip: 'test.mp4', timestamp_ms: 4000, split_hint: 'test' } },
        { file: 'clip-val-0.bmp', boxes: [{ class: 0, x1: 5, y1: 10, x2: 22, y2: 25 }], provenance: { clip: 'val.mp4', timestamp_ms: 1000, split_hint: 'val' } },
        { file: 'clip-val-1.bmp', boxes: [{ class: 0, x1: 12, y1: 10, x2: 28, y2: 25 }], provenance: { clip: 'val.mp4', timestamp_ms: 4000, split_hint: 'val' } },
        { file: 'clip-train-0.bmp', boxes: [{ class: 0, x1: 8, y1: 8, x2: 24, y2: 24 }], provenance: { clip: 'train.mp4', timestamp_ms: 1000, split_hint: 'train' } },
        { file: 'clip-train-1.bmp', boxes: [{ class: 0, x1: 16, y1: 8, x2: 32, y2: 24 }], provenance: { clip: 'train.mp4', timestamp_ms: 4000, split_hint: 'train' } },
      ],
    );
    // Mark ONLY train & val frames reviewed; leave test frames unreviewed.
    for (const im of uploaded.added) {
      if (im.provenance?.split_hint !== 'test') await api.reviewLabelImage(job.id, im.id, true);
    }

    const createDatasetSpy = vi.spyOn(api, 'createLabelDataset');
    const createRunSpy = vi.spyOn(api, 'createRun');

    // Open via ?job=<id> -> lands straight on Step 3!
    const { target } = openRoute(`/datasets/label/video?job=${job.id}`, () => <VideoActiveLearning />, { api });
    const gateBanner = await until(() => q('[data-unreviewed-test-gate]', target), 'unreviewed test gate banner');
    expect(textOf(gateBanner)).toContain('2 reserved untouched test frames');
    expect(q<HTMLAnchorElement>(`a[href="#/datasets/label/${job.id}?from=video"]`, target)).not.toBeNull();
    const exportBtn = q<HTMLButtonElement>('button[data-export-dataset]', target)!;
    expect(exportBtn.disabled).toBe(true);
    expect(createDatasetSpy).not.toHaveBeenCalled();

    // Switching Step 3 Split strategy to Random warns that it discards the reserved test holdout and keeps Export gated until explicitly confirmed.
    const randomRadio = btn(target, /^Random$/, '[role="radio"]');
    click(randomRadio);
    const randomWarn = await until(() => q('[data-random-holdout-warning]', target), 'random holdout warning');
    expect(textOf(randomWarn)).toContain('Random split discards the untouched test holdout');
    expect(exportBtn.disabled).toBe(true);
    const discardSwitch = q<HTMLInputElement>('input[id$="-discard-holdout"]', target)!;
    click(discardSwitch);
    await until(() => !exportBtn.disabled, 'explicit holdout retirement enables random export');
    const temporalRadio = btn(target, /Temporal blocks/, '[role="radio"]');
    click(temporalRadio);
    await until(() => !!q('[data-unreviewed-test-gate]', target) && exportBtn.disabled, 'temporal strategy restores holdout gate');

    // Mark the reserved test frames reviewed, then refresh Step 3 -> gate clears & live split preview shows splits.
    for (const im of uploaded.added) {
      if (im.provenance?.split_hint === 'test') await api.reviewLabelImage(job.id, im.id, true);
    }
    click(btn(target, 'Refresh'));
    await until(() => q('[data-review-gate-ready]', target), 'review gate ready');
    const preview = await until(() => q('[data-split-preview]', target), 'live split preview');
    expect(textOf(preview)).toContain('train.mp4');
    expect(textOf(preview)).toContain('test.mp4');
    expect(exportBtn.disabled).toBe(false);

    // Export reviewed dataset.
    click(exportBtn);
    await until(() => q('[data-exported-dataset]', target), 'exported dataset banner');
    expect(createDatasetSpy).toHaveBeenCalledTimes(1);

    // Open fine-tune confirmation dialog -> cancelling MUST NOT call createRun.
    const openConfirmBtn = await until(() => {
      const b = q<HTMLButtonElement>('button[data-open-finetune-confirm]', target);
      return b && !b.disabled ? b : null;
    }, 'Review & start fine-tune button');
    click(openConfirmBtn);
    const dlgSummary = await until(() => q('dialog[open] [data-finetune-confirm-summary]', target), 'confirmation dialog');
    expect(textOf(dlgSummary)).toContain('untouched test');
    expect(createRunSpy).not.toHaveBeenCalled();

    click(q<HTMLButtonElement>('button[data-cancel-finetune]', target)!);
    expect(q('dialog[open]', target)).toBeNull();
    expect(createRunSpy).not.toHaveBeenCalled();

    // Re-open confirmation and explicitly confirm -> createRun IS called once and run tracker renders.
    const fakeRun: Run = {
      ...(await api.runs())[0]!,
      id: 'run_ft_1',
      name: 'gate-job-ft',
      status: 'completed',
      epoch: 20,
      epochs: 20,
      model_id: 'm_fast_n',
      best: { epoch: 18, map50_95: 0.72 },
    };
    createRunSpy.mockResolvedValueOnce(fakeRun);
    vi.spyOn(api, 'run').mockResolvedValue(fakeRun);
    vi.spyOn(api, 'runEvents').mockReturnValue(() => {});

    click(openConfirmBtn);
    await until(() => q('dialog[open]', target), 'confirmation dialog reopened');
    click(q<HTMLButtonElement>('button[data-confirm-finetune]', target)!);
    await until(() => q('[data-active-run]', target), 'active run tracker');
    expect(createRunSpy).toHaveBeenCalledTimes(1);
    expect(createRunSpy.mock.calls[0]?.[0].weights).toBeTruthy();
    expect(q<HTMLAnchorElement>('[data-active-run] a[href="#/runs/run_ft_1"]', target)).not.toBeNull();
  });
});

describe('Video active learning: Step 4 honest matched-settings before/after evaluation', () => {
  it('renders untouched_test improvement, honest regression, checkpoint_val disclosure, and unmatched setting alerts', async () => {
    const api = new MockApi('normal', 0);
    const allDatasets = await api.datasets();
    const allModels = await api.models();
    const baseDs = allDatasets[0]!;
    const dsWithTest = { ...baseDs, id: 'ds_test_ok', name: 'court-with-test', classes: ['player', 'ball'], splits: { train: 20, val: 6, test: 8 } };
    const dsNoTest = { ...baseDs, id: 'ds_val_only', name: 'court-val-only', classes: ['player', 'ball'], splits: { train: 20, val: 6, test: 0 } };
    const mBefore = { ...allModels[0]!, id: 'm_court_base', name: 'court-base', classes: ['player', 'ball'] };
    const mAfter = { ...allModels[1]!, id: 'm_court_ft', name: 'court-ft', classes: ['player', 'ball'] };

    vi.spyOn(api, 'datasets').mockResolvedValue([dsWithTest, dsNoTest]);
    vi.spyOn(api, 'dataset').mockImplementation(async (id) => (id === dsNoTest.id ? dsNoTest : dsWithTest));
    vi.spyOn(api, 'models').mockResolvedValue([mBefore, mAfter]);
    vi.spyOn(api, 'model').mockImplementation(async (id) => (id === mAfter.id ? mAfter : mBefore));

    let mode: 'improved' | 'regressed' | 'val_only' | 'unmatched' = 'improved';
    let valCall = 0;
    const valSpy = vi.spyOn(api, 'valModel').mockImplementation(async (req) => {
      valCall++;
      const isAfter = valCall % 2 === 0;
      const split = req.split ?? 'val';
      if (mode === 'improved') {
        return makeValReport({
          modelId: req.model_id, datasetId: req.dataset_id, split, imgsz: req.imgsz ?? 640, images: 8,
          perClass: isAfter
            ? [{ class: 0, map50: 0.90, map50_95: 0.72, precision: 0.88, recall: 0.85, truths: 12 }, { class: 1, map50: 0.80, map50_95: 0.62, precision: 0.82, recall: 0.78, truths: 8 }]
            : [{ class: 0, map50: 0.80, map50_95: 0.60, precision: 0.81, recall: 0.76, truths: 12 }, { class: 1, map50: 0.70, map50_95: 0.50, precision: 0.74, recall: 0.68, truths: 8 }],
        });
      }
      if (mode === 'regressed') {
        return makeValReport({
          modelId: req.model_id, datasetId: req.dataset_id, split, imgsz: req.imgsz ?? 640, images: 8,
          perClass: isAfter
            ? [{ class: 0, map50: 0.72, map50_95: 0.50, precision: 0.70, recall: 0.68, truths: 12 }, { class: 1, map50: 0.55, map50_95: 0.35, precision: 0.60, recall: 0.52, truths: 8 }]
            : [{ class: 0, map50: 0.82, map50_95: 0.64, precision: 0.83, recall: 0.78, truths: 12 }, { class: 1, map50: 0.75, map50_95: 0.58, precision: 0.79, recall: 0.71, truths: 8 }],
        });
      }
      if (mode === 'val_only') {
        return makeValReport({
          modelId: req.model_id, datasetId: req.dataset_id, split, imgsz: req.imgsz ?? 640, images: 6,
          perClass: isAfter
            ? [{ class: 0, map50: 0.88, map50_95: 0.70, precision: 0.86, recall: 0.84, truths: 10 }, { class: 1, map50: 0.78, map50_95: 0.60, precision: 0.80, recall: 0.76, truths: 6 }]
            : [{ class: 0, map50: 0.80, map50_95: 0.61, precision: 0.80, recall: 0.75, truths: 10 }, { class: 1, map50: 0.70, map50_95: 0.51, precision: 0.72, recall: 0.67, truths: 6 }],
        });
      }
      // unmatched: server reports mismatched imgsz + ground-truth count on the second call.
      return makeValReport({
        modelId: req.model_id, datasetId: req.dataset_id, split,
        imgsz: isAfter ? 320 : 640,
        images: isAfter ? 7 : 8,
        perClass: [
          { class: 0, map50: 0.85, map50_95: 0.68, precision: 0.85, recall: 0.82, truths: isAfter ? 9 : 12 },
          { class: 1, map50: 0.75, map50_95: 0.58, precision: 0.76, recall: 0.72, truths: 8 },
        ],
      });
    });

    const { target } = openRoute('/datasets/label/video', () => <VideoActiveLearning />, { api });
    click(btn(target, /4\. Before \/ after eval/, '[role="tab"]'));
    const runEvalBtn = await until(() => {
      const b = q<HTMLButtonElement>('button[data-run-eval]', target);
      return b && !b.disabled ? b : null;
    }, 'Run matched evaluation button');

    // Case 1: Genuine improvement on untouched_test.
    click(runEvalBtn);
    const report1 = await until(() => q('[data-eval-report][data-verdict="improved"]', target), 'improved report');
    expect([report1.getAttribute('data-split-role'), !!q('[data-eval-untouched]', target), q('[data-eval-disclosure]', target)]).toEqual(['untouched_test', true, null]);
    expect(textOf(q('[data-eval-identities]', target))).toContain('Dataset: court-eval');
    expect(textOf(q('[data-eval-identities]', target))).toContain('Before:');
    expect(textOf(q('[data-eval-identities]', target))).toContain('After:');
    expect(textOf(q('[data-eval-settings]', target))).toContain('conf 0.001');
    expect(textOf(q('[data-per-class-table]', target))).toContain('player');
    expect(valSpy.mock.calls[0]?.[0]).toMatchObject({ split: 'test', conf: 0.001, iou: 0.7 });

    // Case 2: Honest regression display.
    mode = 'regressed';
    click(runEvalBtn);
    await until(() => q('[data-eval-report][data-verdict="regressed"]', target), 'regressed report');
    expect(textOf(q('[data-regressed-classes]', target))).toContain('player');
    expect(textOf(q('[data-regressed-classes]', target))).toContain('ball');
    expect(qa('tr.regressed-row', target)).toHaveLength(2);

    // Case 3: checkpoint_val disclosure when dataset has test === 0.
    mode = 'val_only';
    chooseOpt(q<HTMLSelectElement>('select[id$="-ds"]', target)!, dsNoTest.id);
    click(runEvalBtn);
    const disc = await until(() => q('[data-eval-disclosure="checkpoint_val"]', target), 'checkpoint_val disclosure');
    expect(textOf(disc)).toContain('checkpoint_val');
    expect(textOf(disc)).toContain('optimistic');

    // Case 4: Unmatched verdict when settings/truth counts differ — suppresses directional deltas & class verdicts.
    mode = 'unmatched';
    chooseOpt(q<HTMLSelectElement>('select[id$="-ds"]', target)!, dsWithTest.id);
    click(runEvalBtn);
    const unmatched = await until(() => q('[data-eval-unmatched]', target), 'unmatched banner');
    const unmatchedReport = q('[data-eval-report]', target)!;
    expect(unmatchedReport.getAttribute('data-verdict')).toBe('unmatched');
    expect(textOf(unmatched)).toContain('Image size differs');
    expect(textOf(unmatched)).toContain('Ground-truth box count differs');
    expect(textOf(unmatchedReport)).toContain('Unmatched before / after evaluation');
    expect(textOf(unmatchedReport)).not.toContain('Matched before / after result');
    expect(q('[data-regressed-classes]', unmatchedReport)).toBeNull();
    const unmatchedTable = textOf(q('[data-per-class-table]', unmatchedReport));
    expect(unmatchedTable).not.toContain('Δ mAP');
    expect(unmatchedTable).not.toContain('Improved');
    expect(unmatchedTable).not.toContain('Regressed');
    expect(qa('tr.regressed-row', unmatchedReport)).toHaveLength(0);
  });
});
