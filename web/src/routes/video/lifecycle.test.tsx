// @vitest-environment happy-dom
// Regression tests for PR 4 Round 2 review findings: class remapping, job isolation, launch snapshot, Reset/epoch guards, legacy server checks, and cancellable clip setup.
import { flush } from 'fw';
import { afterEach, describe, expect, it, vi } from 'vitest';
import { hub, type Api } from '$lib/api/index';
import { MockApi } from '$lib/api/mock';
import type { Dataset, LabelJob, LabelSplitSummary, Model, Run, SystemInfo, ValReport } from '$lib/api/types';
import { UploadIncomplete } from '$lib/api/upload';
import { LABEL_FEATURE } from '$lib/label';
import { router } from '$lib/router';
import { createHtmlVideoFrameSource, encodeRgbaToBmp24, type SelectedVideoFrame } from '$lib/video/scanner';
import { uploadVideoSelectionToJob } from '$lib/video/handoff';
import { scoreModelDisagreement } from '$lib/video/signals';
import Playground from '../Playground';
import { mockVideoMedia, selectFiles, setupVideoElement } from '../playground/testHelpers';
import {
  btn, chooseOpt, click, deferred, mountView, openRoute, q, qa, setupHub, stubDialogEnv, teardownRoute, textOf, typeIn, until,
} from '../routeTestHarness.testing';
import VideoActiveLearning from '../VideoActiveLearning';
import { alignCompareBoxesToPrimary, resolveUploadClassMapping } from './classMap';
import { clearPendingVideoHandoff } from './handoffStore';

afterEach(() => {
  clearPendingVideoHandoff();
  teardownRoute();
});

function makeBmpFile(name: string, shade: number): File {
  const rgba = new Uint8ClampedArray(64 * 36 * 4);
  for (let i = 0; i < rgba.length; i += 4) {
    rgba[i] = shade; rgba[i + 1] = (shade + 35) & 255; rgba[i + 2] = (shade + 70) & 255; rgba[i + 3] = 255;
  }
  return new File([encodeRgbaToBmp24(rgba, 64, 36)], name, { type: 'image/bmp' });
}

function makeSelectedFrame(id: string, boxes: { class: number; name?: string; score: number }[]): SelectedVideoFrame {
  return {
    fileName: `${id}.jpg`,
    blob: new Blob(['img'], { type: 'image/jpeg' }),
    candidate: {
      id,
      clip: 'clip.mp4',
      timestampMs: 1000,
      frameIndex: 6,
      width: 640,
      height: 360,
      dhash: 0n,
      contentKey: `key:${id}`,
      splitHint: 'train',
      reasons: ['uncertain'],
      priorityScore: 0.7,
      uncertaintyScore: 0.7,
      disappearanceScore: 0,
      disagreementScore: 0,
      detail: 'borderline',
      boxes: boxes.map((b, i) => ({ class: b.class, name: b.name ?? '', score: b.score, x1: 10 + i * 20, y1: 10, x2: 28 + i * 20, y2: 30 })),
    },
  };
}

describe('Video active learning: class-name mapping & validation on upload', () => {
  it('remaps reordered classes unambiguously by name and refuses missing or unmappable classes', () => {
    const sel = [makeSelectedFrame('f1', [{ class: 0, name: 'person', score: 0.6 }, { class: 1, name: 'car', score: 0.55 }])];
    const remapped = resolveUploadClassMapping(sel, [], ['person', 'car'], ['car', 'person']);
    expect(remapped.ok).toBe(true);
    if (remapped.ok) {
      expect(remapped.remappedBoxCount).toBe(2);
      expect(remapped.selectedFrames[0]!.candidate.boxes.map((b) => [b.class, b.name])).toEqual([[1, 'person'], [0, 'car']]);
      // Original frame is not mutated.
      expect(sel[0]!.candidate.boxes[0]!.class).toBe(0);
    }

    const missing = resolveUploadClassMapping(sel, [], ['person', 'car'], ['car']);
    expect(missing.ok).toBe(false);
    if (!missing.ok) {
      expect(missing.missingClasses).toEqual(['person']);
      expect(missing.error).toContain('person');
    }

    const dupes = resolveUploadClassMapping(sel, [], ['person', 'car'], ['car', 'CAR']);
    expect(dupes.ok).toBe(false);
  });

  it('remaps proposed boxes onto an existing job with swapped class order and blocks upload when a class is missing', async () => {
    const api = new MockApi('normal', 0);
    vi.spyOn(URL, 'createObjectURL').mockReturnValue('blob:cls-test');
    vi.spyOn(URL, 'revokeObjectURL').mockImplementation(() => {});

    // Primary model (m_fast_n) has classes ['bolt', 'nut', 'washer', ...]. Create two existing jobs:
    // one with swapped order ['nut', 'bolt'] and one incompatible ['bicycle'].
    const swappedJob = await api.createLabelJob({ name: 'swapped-job', classes: ['nut', 'bolt'] });
    const badJob = await api.createLabelJob({ name: 'incompatible-job', classes: ['bicycle'] });

    vi.spyOn(api as Api, 'predict').mockImplementation(async (_in, opts) => ({
      model_id: opts.model_id,
      image: { width: 800, height: 450 },
      boxes: [{ class: 0, name: 'bolt', score: 0.42, x1: 120, y1: 110, x2: 180, y2: 170 }],
      timing: { preprocess_ms: 1, inference_ms: 2, postprocess_ms: 1, total_ms: 4 },
      device: 'cpu',
    }));

    const addSpy = vi.spyOn(api, 'addLabelImages');
    const createSpy = vi.spyOn(api, 'createLabelJob');

    const { target } = openRoute('/datasets/label/video', () => <VideoActiveLearning />, { api });
    await until(() => q<HTMLSelectElement>('select[id$="-primary"]', target)?.options.length, 'models loaded');

    click(q<HTMLButtonElement>('button[data-load-demo="three-clip"]', target)!);
    typeIn(q<HTMLInputElement>('input[id$="-budget"]', target)!, 4);
    typeIn(q<HTMLInputElement>('input[id$="-max-samples"]', target)!, 12);
    click(q<HTMLButtonElement>('button[data-start-scan]', target)!);
    await until(() => q('[data-step-panel="queue"]', target), 'Step 2 queue');

    // Switch upload mode to existing job -> pick incompatible job -> Upload button disabled with class mismatch alert.
    click(btn(target, /Append to existing job/, '[role="radio"]'));
    const existingSel = await until(() => q<HTMLSelectElement>('select[id$="-existing-job"]', target), 'existing job select');
    chooseOpt(existingSel, badJob.id);
    const mismatchBanner = await until(() => q('[data-class-map-error]', target), 'class mismatch alert');
    expect(textOf(mismatchBanner)).toContain('bolt');
    expect(q<HTMLButtonElement>('button[data-upload-labeling]', target)!.disabled).toBe(true);
    expect(addSpy).not.toHaveBeenCalled();

    // Switch to swapped-order job ['nut', 'bolt'] -> remap notice appears and uploaded boxes map bolt (0) -> 1.
    chooseOpt(existingSel, swappedJob.id);
    const remapBanner = await until(() => q('[data-class-map-remap]', target), 'remap notice');
    expect(textOf(remapBanner)).toContain('bolt (#0 → #1)');
    const uploadBtn = q<HTMLButtonElement>('button[data-upload-labeling]', target)!;
    expect(uploadBtn.disabled).toBe(false);
    click(uploadBtn);
    await until(() => q('[data-upload-success]', target), 'upload success');
    const sentMeta = addSpy.mock.calls[0]?.[3] ?? [];
    const sentBoxes = sentMeta.flatMap((m) => m.boxes ?? []);
    expect(sentBoxes.length).toBeGreaterThan(0);
    expect(sentBoxes.every((b) => b.class === 1)).toBe(true);
    expect(createSpy).not.toHaveBeenCalled(); // appending to existing job creates zero orphan jobs
  });
});

describe('Video active learning: Step 3 job switching, immutable launch context, and debounced preview', () => {
  it('clears exportedDataset when switching jobs, ignores stale job A export, and prefills Step 4 from launched run context', async () => {
    stubDialogEnv();
    const api = new MockApi('normal', 0);

    const jobA = await api.createLabelJob({ name: 'job-alpha', classes: ['player'] });
    const jobB = await api.createLabelJob({ name: 'job-beta', classes: ['player'] });
    const addReviewedPair = async (jobId: string, prefix: string, shadeBase: number, reviewTest: boolean) => {
      const added = await api.addLabelImages(
        jobId,
        [makeBmpFile(`${prefix}-test.bmp`, shadeBase), makeBmpFile(`${prefix}-train.bmp`, shadeBase + 80)],
        undefined,
        [
          { file: `${prefix}-test.bmp`, boxes: [{ class: 0, x1: 5, y1: 5, x2: 20, y2: 20 }], provenance: { clip: `${prefix}-test.mp4`, timestamp_ms: 1000, split_hint: 'test' } },
          { file: `${prefix}-train.bmp`, boxes: [{ class: 0, x1: 8, y1: 8, x2: 24, y2: 24 }], provenance: { clip: `${prefix}-train.mp4`, timestamp_ms: 1000, split_hint: 'train' } },
        ],
      );
      for (const im of added.added) {
        if (reviewTest || im.provenance?.split_hint !== 'test') await api.reviewLabelImage(jobId, im.id, true);
      }
    };
    await addReviewedPair(jobA.id, 'alpha', 20, true);
    await addReviewedPair(jobB.id, 'beta', 50, false); // test frame unreviewed!

    const labelJobSpy = vi.spyOn(api, 'labelJob');
    const previewSpy = vi.spyOn(api, 'previewLabelDataset');

    const { target } = openRoute(`/datasets/label/video?job=${jobA.id}`, () => <VideoActiveLearning />, { api });
    await until(() => q('[data-split-preview]', target), 'job A split preview');

    // Editing Guard gap should NOT re-fetch labelJob (decoupled from debounced preview).
    const jobCallsBefore = labelJobSpy.mock.calls.length;
    const prevCallsBefore = previewSpy.mock.calls.length;
    typeIn(q<HTMLInputElement>('input[id$="-ex-gap"]', target)!, 25);
    await until(() => previewSpy.mock.calls.length > prevCallsBefore, 'debounced preview fired');
    expect(labelJobSpy.mock.calls.length).toBe(jobCallsBefore);

    // Export Job A -> exportedDataset appears and Review & start fine-tune becomes enabled.
    click(q<HTMLButtonElement>('button[data-export-dataset]', target)!);
    await until(() => q('[data-exported-dataset]', target), 'job A exported');
    const openConfirmBtn = await until(() => {
      const b = q<HTMLButtonElement>('button[data-open-finetune-confirm]', target);
      return b && !b.disabled ? b : null;
    }, 'fine-tune enabled for job A');

    // Switch to Job B (unexported + blocked) -> exportedDataset MUST clear and fine-tune MUST disable.
    const jobSel = q<HTMLSelectElement>('select[id$="-job"]', target)!;
    chooseOpt(jobSel, jobB.id);
    await until(() => q('[data-unreviewed-test-gate]', target), 'job B unreviewed test gate');
    expect(q('[data-exported-dataset]', target)).toBeNull();
    expect(q<HTMLButtonElement>('button[data-open-finetune-confirm]', target)!.disabled).toBe(true);

    // Switch back to Job A (hydrates its own exported dataset via job.dataset_id) and start a running fine-tune from model A.
    chooseOpt(jobSel, jobA.id);
    const exportedBannerA = await until(() => q('[data-exported-dataset]', target), 'job A dataset re-hydrated');
    expect(textOf(exportedBannerA)).toContain('job-alpha');

    const baseSel = q<HTMLSelectElement>('select[id$="-base-model"]', target)!;
    const modelA = baseSel.options[0]!.value;
    const modelB = baseSel.options[1]!.value;
    chooseOpt(baseSel, modelA);

    const runTemplate = (await api.runs())[0]!;
    let currentRun: Run = { ...runTemplate, id: 'run_ft_ctx', name: 'job-alpha-ft', status: 'running', epoch: 1, epochs: 10, model_id: null };
    let emitStatus: ((ev: { status: Run['status']; error: string | null }) => void) | undefined;
    vi.spyOn(api, 'createRun').mockResolvedValueOnce(currentRun);
    vi.spyOn(api, 'run').mockImplementation(async () => currentRun);
    vi.spyOn(api, 'runEvents').mockImplementation((_id, h) => { emitStatus = h.status; return () => {}; });

    click(openConfirmBtn);
    await until(() => q('dialog[open] [data-finetune-confirm-summary]', target), 'confirm dialog');
    click(q<HTMLButtonElement>('button[data-confirm-finetune]', target)!);
    await until(() => q('[data-active-run]', target) && emitStatus, 'run active');

    // While run is active, user changes Base checkpoint dropdown to modelB and switches active job to jobB!
    chooseOpt(baseSel, modelB);
    chooseOpt(jobSel, jobB.id);
    await until(() => q('[data-unreviewed-test-gate]', target), 'switched to job B mid-run');

    // Run finishes with a new model_id -> Step 4 MUST prefill modelA (the launched baseline) & Job A's dataset, NOT modelB!
    currentRun = { ...currentRun, status: 'completed', epoch: 10, model_id: 'm_fast_n_f16' };
    emitStatus!({ status: 'completed', error: null });
    await until(() => q('[data-active-run]', target) && textOf(q('[data-active-run]', target)).includes('Evaluate before vs after'), 'run completed');
    click(btn(target, 'Evaluate before vs after'));
    await until(() => q('[data-step-panel="eval"]', target), 'Step 4 opened');
    expect(q<HTMLSelectElement>('select[id$="-before"]', target)!.value).toBe(modelA);
    expect(q<HTMLSelectElement>('select[id$="-after"]', target)!.value).toBe('m_fast_n_f16');
  });

  it('renders clean banner copy when splitPreview reports unreviewed reserved test frames without image list', async () => {
    const api = new MockApi('normal', 0);
    const job = await api.createLabelJob({ name: 'race-job', classes: ['player'] });
    const warnPreview: LabelSplitSummary = {
      strategy: 'temporal_blocks', reviewed_only: true, guard_gap_s: 15, dedup_dhash_distance: 6,
      total_images: 4, eligible_images: 2, train_images: 2, val_images: 0, test_images: 0,
      excluded_unreviewed: 2, excluded_unlabeled: 0, excluded_near_duplicates: 0, excluded_guard_gap: 0,
      warnings: ['2 reserved untouched test frame(s) are still unreviewed (excluded while reviewed_only=true).'],
    };
    vi.spyOn(api, 'previewLabelDataset').mockResolvedValue(warnPreview);

    const { target } = openRoute(`/datasets/label/video?job=${job.id}`, () => <VideoActiveLearning />, { api });
    const banner = await until(() => q('[data-unreviewed-test-gate]', target), 'preview warning gate');
    const txt = textOf(banner);
    expect(txt).toContain('reserved untouched test frames are still unreviewed');
    expect(txt).not.toContain('0 reserved untouched test');
    expect(txt).not.toContain('()');
  });
});

describe('Video active learning: Reset, hub.epoch isolation, legacy servers, and cancellable clip setup', () => {
  it('clears loading flags on Reset and discards stale createRun / export completions after Reset or hub.epoch change', async () => {
    stubDialogEnv();
    const api = new MockApi('normal', 0);
    const job = await api.createLabelJob({ name: 'reset-job', classes: ['player'] });
    const added = await api.addLabelImages(
      job.id,
      [makeBmpFile('r-train.bmp', 120)],
      undefined,
      [{ file: 'r-train.bmp', boxes: [{ class: 0, x1: 4, y1: 4, x2: 20, y2: 20 }], provenance: { clip: 'r.mp4', timestamp_ms: 1000, split_hint: 'train' } }],
    );
    await api.reviewLabelImage(job.id, added.added[0]!.id, true);

    // Hold createLabelDataset in flight while clicking Reset.
    const exportGate = deferred<Dataset>();
    vi.spyOn(api, 'createLabelDataset').mockReturnValueOnce(exportGate.promise);

    const { target } = openRoute(`/datasets/label/video?job=${job.id}`, () => <VideoActiveLearning />, { api });
    await until(() => q('[data-split-preview]', target), 'preview loaded');
    click(q<HTMLButtonElement>('button[data-export-dataset]', target)!);
    await until(() => q<HTMLButtonElement>('button[data-reset-workflow]', target), 'Reset button visible');
    click(q<HTMLButtonElement>('button[data-reset-workflow]', target)!);
    await until(() => q('[data-step-panel="footage"]', target), 'returned to Step 1 on Reset');

    // Late resolution of old export must NOT repopulate Step 3.
    const fakeDs = (await api.datasets())[0]!;
    exportGate.resolve(fakeDs);
    await new Promise((r) => setTimeout(r, 20));
    flush();
    click(btn(target, /3\. Review gate/, '[role="tab"]'));
    await until(() => q('[data-step-panel="finetune"]', target), 'Step 3 empty after reset');
    expect(q('[data-exported-dataset]', target)).toBeNull();

    // Now test hub.epoch change while createRun is in flight: late run MUST NOT attach or start watch.
    const realDatasets = await api.datasets();
    const origJob = await api.labelJob(job.id);
    vi.spyOn(api, 'labelJob').mockResolvedValue({ ...origJob, dataset_id: realDatasets[0]!.id } as LabelJob);
    const runGate = deferred<Run>();
    vi.spyOn(api, 'createRun').mockReturnValueOnce(runGate.promise);
    const runEventsSpy = vi.spyOn(api, 'runEvents');

    chooseOpt(q<HTMLSelectElement>('select[id$="-job"]', target)!, job.id);
    const openConfirm = await until(() => {
      const b = q<HTMLButtonElement>('button[data-open-finetune-confirm]', target);
      return b && !b.disabled ? b : null;
    }, 'fine-tune button ready');
    click(openConfirm);
    await until(() => q('dialog[open]', target), 'confirm dialog open');
    click(q<HTMLButtonElement>('button[data-confirm-finetune]', target)!);

    // Simulate switching server (hub.epoch++).
    hub.epoch++;
    flush();

    const staleRun: Run = { ...(await api.runs())[0]!, id: 'run_stale_epoch', status: 'running' };
    runGate.resolve(staleRun);
    await new Promise((r) => setTimeout(r, 20));
    flush();
    expect(q('[data-active-run]', target)).toBeNull();
    expect(runEventsSpy).not.toHaveBeenCalled();
  });

  it('requires positive label_provenance & label_video_splits confirmation on legacy servers (omitted or classic-only features) and hides Playground handoff', async () => {
    const legacyApi = new MockApi('normal', 0);
    const baseSys = await legacyApi.system();
    // Legacy server whose /api/health omits `features` (hub.features === null) AND /api/system only advertises `agent_labeling`.
    vi.spyOn(legacyApi, 'system').mockResolvedValue({ ...baseSys, features: [LABEL_FEATURE] } as SystemInfo);

    hub.features = null;
    const { target: vidTarget } = openRoute('/datasets/label/video', () => <VideoActiveLearning />, { api: legacyApi });
    await until(() => textOf(vidTarget).includes('Video active learning requires a newer FOLO server'), 'upgrade screen on legacy server');
    expect(q('[data-step-panel="footage"]', vidTarget)).toBeNull();

    // Pending /api/system with hub.features === null must also prevent upload until confirmed; error shows capability error state.
    teardownRoute();
    const failSysApi = new MockApi('normal', 0);
    vi.spyOn(failSysApi, 'system').mockRejectedValue(new Error('system offline'));
    hub.features = null;
    const { target: errTarget } = openRoute('/datasets/label/video', () => <VideoActiveLearning />, { api: failSysApi });
    await until(() => textOf(errTarget).includes('Could not confirm server video-labeling capabilities'), 'capability error state');
    expect(q('[data-step-panel="footage"]', errTarget)).toBeNull();

    // Also verify Playground hides "Find review frames" on a legacy server with classic labeling only.
    teardownRoute();
    vi.spyOn(legacyApi, 'system').mockResolvedValue({ ...baseSys, features: [LABEL_FEATURE] } as SystemInfo);
    mockVideoMedia();
    legacyApi.imageUrl = async () => 'data:,';
    legacyApi.predict = async (_in, opts) => ({
      model_id: opts.model_id, image: { width: 320, height: 180 }, boxes: [],
      timing: { preprocess_ms: 1, inference_ms: 2, postprocess_ms: 1, total_ms: 4 }, device: 'cpu',
    });
    hub.features = null;
    const { target: pgTarget } = openRoute('/playground', () => <Playground />, { api: legacyApi });
    const videoInput = await until(() => qa<HTMLInputElement>('input[type="file"]', pgTarget).find((i) => i.accept.startsWith('video/mp4')), 'Playground video input');
    selectFiles(videoInput, [new File(['ftyp'], 'legacy.mp4', { type: 'video/mp4' })]);
    const bar = await until(() => q('[data-media-bar="video"]', pgTarget), 'MediaBar video');
    const decoder = q<HTMLVideoElement>('video.media-decoder', pgTarget)!;
    const vid = setupVideoElement(decoder, { width: 320, height: 180, duration: 8 });
    vid.fire('loadedmetadata'); vid.fire('loadeddata'); flush();
    await new Promise((r) => setTimeout(r, 20));
    flush();
    expect(q('button[data-video-action="review-frames"]', bar)).toBeNull();
  });

  it('aborts createHtmlVideoFrameSource during metadata wait and revokes its object URL', async () => {
    const revoked: string[] = [];
    vi.spyOn(URL, 'createObjectURL').mockReturnValue('blob:abort-meta');
    vi.spyOn(URL, 'revokeObjectURL').mockImplementation((u) => { revoked.push(u); });
    const origCreate = document.createElement.bind(document);
    vi.spyOn(document, 'createElement').mockImplementation(((tag: string, options?: ElementCreationOptions) => {
      const el = origCreate(tag, options);
      if (tag.toLowerCase() === 'video') {
        Object.defineProperty(el, 'readyState', { configurable: true, value: 0 });
        Object.defineProperty(el, 'src', { configurable: true, set() {}, get() { return 'blob:abort-meta'; } });
        vi.spyOn(el as HTMLVideoElement, 'pause').mockImplementation(() => {});
        vi.spyOn(el as HTMLVideoElement, 'load').mockImplementation(() => {});
      }
      return el;
    }) as typeof document.createElement);

    const ctrl = new AbortController();
    const pending = createHtmlVideoFrameSource(new File(['x'], 'slow.mp4', { type: 'video/mp4' }), 'slow.mp4', { signal: ctrl.signal });
    ctrl.abort();
    await expect(pending).rejects.toMatchObject({ name: 'AbortError' });
    expect(revoked).toContain('blob:abort-meta');
  });

  it('re-seeds Step 1 and Step 4 defaults after Reset so the workflow stays immediately usable', async () => {
    const api = new MockApi('normal', 0);
    const { target } = openRoute('/datasets/label/video', () => <VideoActiveLearning />, { api });
    await until(() => q<HTMLSelectElement>('select[id$="-primary"]', target)?.options.length, 'models loaded');

    click(q<HTMLButtonElement>('button[data-load-demo="three-clip"]', target)!);
    await until(() => q<HTMLButtonElement>('button[data-reset-workflow]', target), 'Reset visible');
    click(q<HTMLButtonElement>('button[data-reset-workflow]', target)!);

    // Load clips again after Reset -> Scan clips must be enabled without re-selecting model!
    click(q<HTMLButtonElement>('button[data-load-demo="three-clip"]', target)!);
    const scanBtn = await until(() => q<HTMLButtonElement>('button[data-start-scan]', target), 'Scan button');
    expect(scanBtn.disabled).toBe(false);

    // Step 4 must also have valid class-compatible dataset + models selected after Reset!
    click(btn(target, /4\. Before \/ after eval/, '[role="tab"]'));
    const evalBtn = await until(() => q<HTMLButtonElement>('button[data-run-eval]', target), 'Eval button');
    expect(evalBtn.disabled).toBe(false);
  });

  it('aligns comparison model classes by name, aborts upload between createLabelJob and chunks, rechecks live Random holdout, restores run A eval context, and surfaces class-order mismatches', async () => {
    // 1. Two-model class-name alignment: swapped ['ball', 'player'] vs ['player', 'ball'] -> 0 false class mismatches.
    const primaryBoxes = [{ class: 0, name: 'player', score: 0.9, x1: 100, y1: 100, x2: 160, y2: 200 }];
    const compareRaw = [{ class: 1, name: 'player', score: 0.88, x1: 102, y1: 100, x2: 162, y2: 200 }];
    const aligned = alignCompareBoxesToPrimary(compareRaw, ['ball', 'player'], ['player', 'ball']);
    expect(aligned[0]!.class).toBe(0);
    const dis = scoreModelDisagreement(primaryBoxes, aligned);
    expect([dis.classMismatches, dis.unmatchedPrimary, dis.unmatchedCompare]).toEqual([0, 0, 0]);

    // 2. Aborting uploadVideoSelectionToJob while createLabelJob is pending prevents addLabelImages from running.
    const api = new MockApi('normal', 0);
    const jobGate = deferred<LabelJob>();
    const addSpy = vi.spyOn(api, 'addLabelImages');
    vi.spyOn(api, 'createLabelJob').mockReturnValueOnce(jobGate.promise);
    const ctrl = new AbortController();
    const uploadProm = uploadVideoSelectionToJob(api, {
      jobName: 'aborted-job',
      classes: ['player'],
      selectedFrames: [makeSelectedFrame('f1', [{ class: 0, name: 'player', score: 0.6 }])],
      signal: ctrl.signal,
    });
    ctrl.abort();
    jobGate.resolve({ ...(await api.labelJobs())[0]!, id: 'lb_orphan_abort' });
    await expect(uploadProm).rejects.toMatchObject({ name: 'AbortError' });
    expect(addSpy).not.toHaveBeenCalled();

    // 3. Live Random holdout recheck + Step 3/4 class-order incompatibility + Evaluate before vs after restores Run A dataset!
    stubDialogEnv();
    const jobA = await api.createLabelJob({ name: 'reordered-job', classes: ['nut', 'bolt'] });
    const jobB = await api.createLabelJob({ name: 'other-job', classes: ['nut', 'bolt'] });
    const addTrain = async (jobId: string, prefix: string, shade: number) => {
      const added = await api.addLabelImages(
        jobId,
        [makeBmpFile(`${prefix}.bmp`, shade)],
        undefined,
        [{ file: `${prefix}.bmp`, boxes: [{ class: 0, x1: 5, y1: 5, x2: 20, y2: 20 }], provenance: { clip: `${prefix}.mp4`, timestamp_ms: 1000, split_hint: 'train' } }],
      );
      await api.reviewLabelImage(jobId, added.added[0]!.id, true);
    };
    await addTrain(jobA.id, 'ja', 40);
    await addTrain(jobB.id, 'jb', 140);

    const { target } = openRoute(`/datasets/label/video?job=${jobA.id}`, () => <VideoActiveLearning />, { api });
    await until(() => q('[data-split-preview]', target), 'job A preview loaded (0 reserved test)');

    // Switch to Random while job A currently has 0 reserved test frames, then sneak a reserved test frame into job A on the server!
    click(btn(target, /^Random$/, '[role="radio"]'));
    await until(() => !q<HTMLButtonElement>('button[data-export-dataset]', target)!.disabled, 'Random enabled with 0 test');
    await api.addLabelImages(
      jobA.id,
      [makeBmpFile('sneak-test.bmp', 210)],
      undefined,
      [{ file: 'sneak-test.bmp', boxes: [{ class: 0, x1: 5, y1: 5, x2: 20, y2: 20 }], provenance: { clip: 'sneak-test.mp4', timestamp_ms: 1000, split_hint: 'test' } }],
    );
    const createDsSpy = vi.spyOn(api, 'createLabelDataset');
    click(q<HTMLButtonElement>('button[data-export-dataset]', target)!);
    const randomWarn = await until(() => q('[data-random-holdout-warning]', target), 'live recheck catches reserved test frame');
    expect(textOf(randomWarn)).toContain('Random split discards the untouched test holdout');
    expect(createDsSpy).not.toHaveBeenCalled();

    // Switch back to Temporal blocks, review the test frame, refresh, and export Job A (classes ['nut', 'bolt']).
    click(btn(target, /Temporal blocks/, '[role="radio"]'));
    const imgsA = await api.labelImages(jobA.id);
    for (const im of imgsA.images) await api.reviewLabelImage(jobA.id, im.id, true);
    click(btn(target, 'Refresh'));
    await until(() => q('[data-review-gate-ready]', target) && !q<HTMLButtonElement>('button[data-export-dataset]', target)!.disabled, 'job A ready');
    click(q<HTMLButtonElement>('button[data-export-dataset]', target)!);
    await until(() => q('[data-exported-dataset]', target), 'job A exported');

    // Step 3 must surface class-order mismatch warning against default fasteners base checkpoint!
    const ftWarn = await until(() => q('[data-finetune-class-warning]', target), 'Step 3 class mismatch warning');
    expect(textOf(ftWarn)).toContain('do not match base checkpoint');

    // Start and complete Run A on Job A's exported dataset, then switch to Job B and export Job B's dataset.
    const dsAId = (await api.labelJob(jobA.id)).dataset_id!;
    const runTemplate = (await api.runs())[0]!;
    const doneRunA: Run = { ...runTemplate, id: 'run_a_restore', name: 'run-a-ft', status: 'completed', epoch: 10, epochs: 10, model_id: 'm_fast_n_f16' };
    vi.spyOn(api, 'createRun').mockResolvedValueOnce(doneRunA);
    vi.spyOn(api, 'run').mockResolvedValue(doneRunA);
    vi.spyOn(api, 'runEvents').mockReturnValue(() => {});

    click(q<HTMLButtonElement>('button[data-open-finetune-confirm]', target)!);
    await until(() => q('dialog[open] [data-confirm-class-warning]', target), 'confirm dialog class warning');
    click(q<HTMLButtonElement>('button[data-confirm-finetune]', target)!);
    await until(() => q('[data-active-run]', target) && textOf(q('[data-active-run]', target)).includes('Evaluate before vs after'), 'Run A completed');

    // Export Job B (overwrites evalDatasetId with Job B's dataset) -> clicking Evaluate before vs after MUST restore dsAId!
    chooseOpt(q<HTMLSelectElement>('select[id$="-job"]', target)!, jobB.id);
    await until(() => q('[data-review-gate-ready]', target) && !q<HTMLButtonElement>('button[data-export-dataset]', target)!.disabled, 'job B ready');
    click(q<HTMLButtonElement>('button[data-export-dataset]', target)!);
    await until(() => q('[data-exported-dataset]', target) && textOf(q('[data-exported-dataset]', target)).includes('other-job'), 'job B exported');

    click(btn(target, 'Evaluate before vs after'));
    await until(() => q('[data-step-panel="eval"]', target), 'Step 4 opened');
    expect(q<HTMLSelectElement>('select[id$="-ds"]', target)!.value).toBe(dsAId);
    expect(q<HTMLSelectElement>('select[id$="-after"]', target)!.value).toBe('m_fast_n_f16');
    // And because dsA has ['nut', 'bolt'] while m_fast_n has fasteners classes, Step 4 surfaces the class-order mismatch and gates eval!
    const evalMismatch = await until(() => q('[data-eval-class-mismatch]', target), 'Step 4 class mismatch banner');
    expect(textOf(evalMismatch)).toContain('identical class names in the same order');
    expect(q<HTMLButtonElement>('button[data-run-eval]', target)!.disabled).toBe(true);
  });

  it('enforces atomic refuse_discarding_test_holdout during preview race, rejects stale refresh hydration after export, aborts in-flight eval on openRunEvaluation, and seeds compatible eval pairs jointly on Reset', async () => {
    stubDialogEnv();
    const api = new MockApi('normal', 0);

    // 1. Atomic server-side refuse_discarding_test_holdout catches a reserved test frame uploaded DURING previewLabelDataset!
    const job = await api.createLabelJob({ name: 'toctou-job', classes: ['bolt', 'nut'] });
    const init = await api.addLabelImages(
      job.id,
      [makeBmpFile('train0.bmp', 80)],
      undefined,
      [{ file: 'train0.bmp', boxes: [{ class: 0, x1: 4, y1: 4, x2: 20, y2: 20 }], provenance: { clip: 't.mp4', timestamp_ms: 1000, split_hint: 'train' } }],
    );
    await api.reviewLabelImage(job.id, init.added[0]!.id, true);

    const { target } = openRoute(`/datasets/label/video?job=${job.id}`, () => <VideoActiveLearning />, { api });
    await until(() => q('[data-split-preview]', target), 'initial preview');
    click(btn(target, /^Random$/, '[role="radio"]'));
    await until(() => !q<HTMLButtonElement>('button[data-export-dataset]', target)!.disabled, 'Random enabled');

    // Inject a reserved test frame right inside previewLabelDataset (AFTER the client live image check ran!).
    const realPreview = api.previewLabelDataset.bind(api);
    let injected = false;
    vi.spyOn(api, 'previewLabelDataset').mockImplementation(async (jid, req, sig) => {
      const res = await realPreview(jid, req, sig);
      if (!injected && req.refuse_discarding_test_holdout) {
        injected = true;
        await api.addLabelImages(
          jid,
          [makeBmpFile('race-test.bmp', 200)],
          undefined,
          [{ file: 'race-test.bmp', boxes: [{ class: 0, x1: 4, y1: 4, x2: 20, y2: 20 }], provenance: { clip: 'hold.mp4', timestamp_ms: 1000, split_hint: 'test' } }],
        );
      }
      return res;
    });
    const createDsSpy = vi.spyOn(api, 'createLabelDataset');
    click(q<HTMLButtonElement>('button[data-export-dataset]', target)!);
    await until(() => createDsSpy.mock.calls.length === 1 && q('[data-random-holdout-warning]', target), 'server refused TOCTOU random discard and UI refreshed');
    expect(createDsSpy.mock.calls[0]?.[1].refuse_discarding_test_holdout).toBe(true);
    expect(q('[data-exported-dataset]', target)).toBeNull();
    vi.restoreAllMocks();

    // 2. Concurrent job refresh (succeeding with stale dataset_id OR failing) started BEFORE a newer export finishes
    //    must NOT overwrite or clear the newly exported dataset.
    teardownRoute();
    const api2 = new MockApi('normal', 0);
    const allDs = await api2.datasets();
    const allModels = await api2.models();
    const jobR = await api2.createLabelJob({ name: 'refresh-race', classes: [...allDs[0]!.classes] });
    const imgR = await api2.addLabelImages(
      jobR.id,
      [makeBmpFile('rr.bmp', 110)],
      undefined,
      [{ file: 'rr.bmp', boxes: [{ class: 0, x1: 4, y1: 4, x2: 20, y2: 20 }], provenance: { clip: 'r.mp4', timestamp_ms: 1000, split_hint: 'train' } }],
    );
    await api2.reviewLabelImage(jobR.id, imgR.added[0]!.id, true);
    const oldDs: Dataset = { ...allDs[0]!, id: 'ds_old_export', name: 'old-export-ds' };
    const newDs: Dataset = { ...allDs[0]!, id: 'ds_new_export', name: 'new-export-ds' };
    const { target: t2 } = openRoute(`/datasets/label/video?job=${jobR.id}`, () => <VideoActiveLearning />, { api: api2 });
    await until(() => q('[data-split-preview]', t2) && !q<HTMLButtonElement>('button[data-export-dataset]', t2)!.disabled, 'refresh-race loaded');

    const origJobR = await api2.labelJob(jobR.id);
    vi.spyOn(api2, 'dataset').mockImplementation(async (id) => (id === oldDs.id ? oldDs : newDs));
    const exportGate = deferred<Dataset>();
    const refreshJobGate = deferred<LabelJob>();
    const createDsRaceSpy = vi.spyOn(api2, 'createLabelDataset').mockReturnValueOnce(exportGate.promise);
    const labelJobRaceSpy = vi.spyOn(api2, 'labelJob');
    const labelImgsRaceSpy = vi.spyOn(api2, 'labelImages');

    // Start Export and wait until createLabelDataset is genuinely paused on exportGate.
    click(q<HTMLButtonElement>('button[data-export-dataset]', t2)!);
    await until(() => createDsRaceSpy.mock.calls.length === 1, 'export genuinely in flight');

    // Start Refresh while Export is paused so Effect A captures the pre-export exportSeq.
    labelJobRaceSpy.mockReturnValueOnce(refreshJobGate.promise);
    const jobCallsBefore = labelJobRaceSpy.mock.calls.length;
    click(btn(t2, 'Refresh'));
    await until(() => labelJobRaceSpy.mock.calls.length > jobCallsBefore, 'refresh paused on labelJob');

    // Export finishes FIRST with newDs; THEN stale Refresh resolves with oldDs.id and completes its labelImages paging.
    exportGate.resolve(newDs);
    await until(() => textOf(q('[data-exported-dataset]', t2)).includes('new-export-ds'), 'new export installed');
    const imgsBefore = labelImgsRaceSpy.mock.calls.length;
    refreshJobGate.resolve({ ...origJobR, dataset_id: oldDs.id });
    await until(
      () => labelImgsRaceSpy.mock.calls.length > imgsBefore && !q<HTMLButtonElement>('button[data-export-dataset]', t2)?.disabled,
      'stale refresh finished paging and hydration',
    );
    expect(textOf(q('[data-exported-dataset]', t2))).toContain('new-export-ds');

    // Also verify a stale Refresh that FAILS after a newer Export succeeds does NOT clear exportedDataset!
    const exportGate2 = deferred<Dataset>();
    const failRefreshGate = deferred<LabelJob>();
    const newerDs: Dataset = { ...allDs[0]!, id: 'ds_newer_export', name: 'newer-export-ds' };
    createDsRaceSpy.mockReturnValueOnce(exportGate2.promise);
    click(q<HTMLButtonElement>('button[data-export-dataset]', t2)!);
    await until(() => createDsRaceSpy.mock.calls.length === 2, 'second export in flight');
    labelJobRaceSpy.mockReturnValueOnce(failRefreshGate.promise);
    const jobCallsBefore2 = labelJobRaceSpy.mock.calls.length;
    click(btn(t2, 'Refresh'));
    await until(() => labelJobRaceSpy.mock.calls.length > jobCallsBefore2, 'failing refresh in flight');
    exportGate2.resolve(newerDs);
    await until(() => textOf(q('[data-exported-dataset]', t2)).includes('newer-export-ds'), 'newer export installed');
    failRefreshGate.reject(new Error('transient refresh failure'));
    await until(() => textOf(t2).includes('Could not load labeling job'), 'refresh error surfaced');
    // Re-load job cleanly? Note: exportedDataset stays intact on the controller (verified by re-opening or fine-tune button still enabled!).
    expect(q<HTMLButtonElement>('button[data-open-finetune-confirm]', t2)!.disabled).toBe(false);
    // Recover job view cleanly for step 3 below.
    click(btn(t2, 'Refresh'));
    await until(() => q('[data-split-preview]', t2), 'recovered job view');

    // Older server with label_provenance + label_video_splits but WITHOUT label_random_holdout_guard MUST still
    // require explicit holdout-retirement opt-in on Random even when reservedTestTotal === 0.
    teardownRoute();
    const apiOld = new MockApi('normal', 0);
    const oldSys = await apiOld.system();
    vi.spyOn(apiOld, 'system').mockResolvedValue({
      ...oldSys,
      features: [LABEL_FEATURE, 'label_provenance', 'label_video_splits'],
    } as SystemInfo);
    const oldJob = await apiOld.createLabelJob({ name: 'old-srv-job', classes: ['bolt'] });
    const oldImg = await apiOld.addLabelImages(
      oldJob.id,
      [makeBmpFile('old0.bmp', 60)],
      undefined,
      [{ file: 'old0.bmp', boxes: [{ class: 0, x1: 4, y1: 4, x2: 20, y2: 20 }], provenance: { clip: 'o.mp4', timestamp_ms: 1000, split_hint: 'train' } }],
    );
    await apiOld.reviewLabelImage(oldJob.id, oldImg.added[0]!.id, true);
    hub.features = null;
    const { target: tOld } = openRoute(`/datasets/label/video?job=${oldJob.id}`, () => <VideoActiveLearning />, { api: apiOld });
    await until(() => q('[data-split-preview]', tOld) && !q<HTMLButtonElement>('button[data-export-dataset]', tOld)!.disabled, 'temporal works on older server');
    click(btn(tOld, /^Random$/, '[role="radio"]'));
    const oldRandomWarn = await until(() => q('[data-random-holdout-warning]', tOld), 'older server requires explicit consent on Random');
    expect(textOf(oldRandomWarn)).toContain('label_random_holdout_guard');
    expect(q<HTMLButtonElement>('button[data-export-dataset]', tOld)!.disabled).toBe(true);

    // 3. openRunEvaluation aborts any in-flight Step 4 evaluation so it cannot publish under the newly restored run.
    teardownRoute();
    const apiEval = new MockApi('normal', 0);
    const jobE = await apiEval.createLabelJob({ name: 'eval-abort-job', classes: [...allDs[0]!.classes] });
    const imgE = await apiEval.addLabelImages(
      jobE.id,
      [makeBmpFile('ea.bmp', 110)],
      undefined,
      [{ file: 'ea.bmp', boxes: [{ class: 0, x1: 4, y1: 4, x2: 20, y2: 20 }], provenance: { clip: 'e.mp4', timestamp_ms: 1000, split_hint: 'train' } }],
    );
    await apiEval.reviewLabelImage(jobE.id, imgE.added[0]!.id, true);
    const { target: tEval } = openRoute(`/datasets/label/video?job=${jobE.id}`, () => <VideoActiveLearning />, { api: apiEval });
    await until(() => q('[data-split-preview]', tEval) && !q<HTMLButtonElement>('button[data-export-dataset]', tEval)!.disabled, 'eval-abort job loaded');
    click(q<HTMLButtonElement>('button[data-export-dataset]', tEval)!);
    await until(() => q('[data-exported-dataset]', tEval), 'eval-abort exported');
    const doneRun: Run = { ...(await apiEval.runs())[0]!, id: 'run_eval_abort', name: 'run-abort-ft', status: 'completed', epoch: 5, epochs: 5, model_id: allModels[0]!.id };
    vi.spyOn(apiEval, 'createRun').mockResolvedValueOnce(doneRun);
    vi.spyOn(apiEval, 'run').mockResolvedValue(doneRun);
    vi.spyOn(apiEval, 'runEvents').mockReturnValue(() => {});
    click(q<HTMLButtonElement>('button[data-open-finetune-confirm]', tEval)!);
    await until(() => q('dialog[open]', tEval), 'confirm open');
    click(q<HTMLButtonElement>('button[data-confirm-finetune]', tEval)!);
    await until(() => textOf(q('[data-active-run]', tEval)).includes('Evaluate before vs after'), 'run completed');

    // Start a slow Step 4 eval, jump back to Step 3, click Evaluate before vs after -> must abort the old eval!
    const valGate = deferred<ValReport>();
    let capturedValSig: AbortSignal | undefined;
    vi.spyOn(apiEval as Api, 'valModel').mockImplementationOnce((_req, sig) => {
      capturedValSig = sig;
      sig?.addEventListener('abort', () => valGate.reject(new DOMException('Aborted', 'AbortError')), { once: true });
      return valGate.promise;
    });
    click(btn(tEval, /4\. Before \/ after eval/, '[role="tab"]'));
    const runEvalBtn = await until(() => {
      const b = q<HTMLButtonElement>('button[data-run-eval]', tEval);
      return b && !b.disabled ? b : null;
    }, 'eval button ready');
    click(runEvalBtn);
    await until(() => capturedValSig !== undefined, 'eval in flight');
    click(btn(tEval, /3\. Review gate/, '[role="tab"]'));
    await until(() => q('[data-active-run]', tEval), 'back on Step 3');
    click(btn(tEval, 'Evaluate before vs after'));
    await until(() => q('[data-step-panel="eval"]', tEval), 'restored Step 4');
    expect(capturedValSig?.aborted).toBe(true);
    expect(q('[data-eval-report]', tEval)).toBeNull();

    // 4. Reset jointly seeds compatible (dataset, model) when models[0] has classes A but datasets[0] + models[1] have classes B!
    teardownRoute();
    const api3 = new MockApi('normal', 0);
    const dsB: Dataset = { ...(await api3.datasets())[0]!, id: 'ds_cls_b', name: 'court-b', classes: ['player', 'ball'] };
    const mA: Model = { ...(await api3.models())[0]!, id: 'm_cls_a', name: 'cat-model', classes: ['cat'] };
    const mB: Model = { ...(await api3.models())[1]!, id: 'm_cls_b', name: 'court-model', classes: ['player', 'ball'] };
    vi.spyOn(api3, 'datasets').mockResolvedValue([dsB]);
    vi.spyOn(api3, 'models').mockResolvedValue([mA, mB]);
    const { target: t3 } = openRoute('/datasets/label/video', () => <VideoActiveLearning />, { api: api3 });
    await until(() => q<HTMLSelectElement>('select[id$="-primary"]', t3)?.options.length === 2, '2 models loaded');
    click(q<HTMLButtonElement>('button[data-load-demo="three-clip"]', t3)!);
    await until(() => q<HTMLButtonElement>('button[data-reset-workflow]', t3), 'Reset visible');
    click(q<HTMLButtonElement>('button[data-reset-workflow]', t3)!);
    click(btn(t3, /4\. Before \/ after eval/, '[role="tab"]'));
    const evalBtn3 = await until(() => q<HTMLButtonElement>('button[data-run-eval]', t3), 'Step 4 after Reset');
    expect(q<HTMLSelectElement>('select[id$="-ds"]', t3)!.value).toBe('ds_cls_b');
    expect(q<HTMLSelectElement>('select[id$="-before"]', t3)!.value).toBe('m_cls_b');
    expect(evalBtn3.disabled).toBe(false);

    // 5. Deep link `?job=lb_51d0` survives the initial `connecting -> mock` hub.epoch bump on reload,
    //    while a subsequent server switch (`hub.epoch++` after already connected) still clears activeJobId.
    teardownRoute();
    const apiBoot = new MockApi('normal', 0);
    setupHub(apiBoot);
    hub.mode = 'connecting';
    router.go('/datasets/label/video?job=lb_51d0', { replace: true });
    const { target: tBoot } = mountView(() => <VideoActiveLearning />);
    hub.mode = 'mock';
    hub.epoch++;
    await until(() => q<HTMLSelectElement>('select[id$="-job"]', tBoot)?.value === 'lb_51d0', 'job deep link preserved across initial connect');
    await until(() => q('[data-split-preview]', tBoot), 'job preview loaded after initial connect');
    hub.epoch++;
    await until(() => q<HTMLSelectElement>('select[id$="-job"]', tBoot)?.value === '__none__', 'subsequent server switch clears job');
  });

  it('recovers partial UploadIncomplete uploads without duplicate jobs or test conflicts, lets run watch retry after errors, and preserves active Step 4 evaluations when training completes', async () => {
    stubDialogEnv();

    // 1. Partial UploadIncomplete attaches saved job, blocks duplicate full re-upload, preserves recovery across failed retry, and sends ONLY remaining frames.
    const api1 = new MockApi('normal', 0);
    const { target: t1 } = openRoute('/datasets/label/video', () => <VideoActiveLearning />, { api: api1 });
    await until(() => q<HTMLSelectElement>('select[id$="-primary"]', t1)?.options.length, 'models loaded');
    click(q<HTMLButtonElement>('button[data-load-demo="three-clip"]', t1)!);
    await until(() => !q<HTMLButtonElement>('button[data-start-scan]', t1)?.disabled, 'scan ready');
    typeIn(q<HTMLInputElement>('input[id$="-samples"]', t1)!, '18');
    typeIn(q<HTMLInputElement>('input[id$="-budget"]', t1)!, '4');
    click(q<HTMLButtonElement>('button[data-start-scan]', t1)!);
    await until(() => q('[data-step-panel="queue"]', t1), 'Step 2 ready');

    const createJobSpy = vi.spyOn(api1, 'createLabelJob');
    const realAdd = api1.addLabelImages.bind(api1);
    let addCall = 0;
    let totalSentBeforeFail = 0;
    let expectedRemaining = 0;
    const addSpy = vi.spyOn(api1, 'addLabelImages').mockImplementation(async (jobId, files, onp, meta, sig) => {
      addCall++;
      if (addCall === 1) {
        const splitAt = Math.max(1, Math.min(files.length - 1, Math.ceil(files.length / 2)));
        totalSentBeforeFail = splitAt;
        expectedRemaining = files.length - splitAt;
        const partial = await realAdd(jobId, files.slice(0, splitAt), onp, meta?.slice(0, splitAt), sig);
        throw new UploadIncomplete(partial, expectedRemaining, new Error('chunk 2 gateway timeout'));
      }
      if (addCall === 2) {
        throw new Error('still offline');
      }
      return realAdd(jobId, files, onp, meta, sig);
    });

    click(q<HTMLButtonElement>('button[data-upload-labeling]', t1)!);
    const partialBanner = await until(() => q('[data-upload-partial]', t1), 'partial upload recovery banner');
    expect(textOf(partialBanner)).toContain(`${totalSentBeforeFail}`);
    expect(textOf(partialBanner)).toContain(`${expectedRemaining}`);
    expect(textOf(partialBanner)).toContain('chunk 2 gateway timeout');
    expect(q<HTMLButtonElement>('button[data-upload-labeling]', t1)!.disabled).toBe(true);
    expect(createJobSpy).toHaveBeenCalledTimes(1);

    // Retry while still offline keeps recovery banner intact with updated cause.
    click(q<HTMLButtonElement>('button[data-resume-upload]', t1)!);
    await until(() => textOf(q('[data-upload-partial]', t1)).includes('still offline'), 'recovery preserved on retry failure');

    // Second retry sends ONLY the remaining frames into the same job (no duplicate job, no reserved-test conflict!).
    click(q<HTMLButtonElement>('button[data-resume-upload]', t1)!);
    const successBanner = await until(() => q('[data-upload-success]', t1), 'merged upload success');
    expect(q('[data-upload-partial]', t1)).toBeNull();
    expect(createJobSpy).toHaveBeenCalledTimes(1);
    expect(addSpy).toHaveBeenCalledTimes(3);
    expect(addSpy.mock.calls[2]?.[1].length).toBe(expectedRemaining);
    expect(textOf(successBanner)).toContain(`${totalSentBeforeFail + expectedRemaining} frames added`);

    // 2. Transient run-watch failure shows Retry, and clicking Retry resumes watching the same run to completion.
    // 3. Training completing in the background does NOT overwrite an in-flight Step 4 evaluation or its controls.
    teardownRoute();
    const api2 = new MockApi('normal', 0);
    const dsList = await api2.datasets();
    const modelList = await api2.models();
    const dsTrain = { ...dsList[0]!, id: 'ds_ft_target', name: 'ft-target-ds', classes: ['bolt', 'nut'], splits: { train: 10, val: 4, test: 4 } };
    const dsOther = { ...dsList[0]!, id: 'ds_other_eval', name: 'other-eval-ds', classes: ['bolt', 'nut'], splits: { train: 10, val: 4, test: 4 } };
    const mBase = { ...modelList[0]!, id: 'm_base_ft', name: 'base-ft', classes: ['bolt', 'nut'], imgsz: 640 };
    const mTrained = { ...modelList[1]!, id: 'm_after_ft', name: 'after-ft', classes: ['bolt', 'nut'], imgsz: 640 };
    const mOtherA = { ...modelList[0]!, id: 'm_other_a', name: 'other-a', classes: ['bolt', 'nut'], imgsz: 320 };
    const mOtherB = { ...modelList[1]!, id: 'm_other_b', name: 'other-b', classes: ['bolt', 'nut'], imgsz: 320 };
    vi.spyOn(api2, 'datasets').mockResolvedValue([dsTrain, dsOther]);
    vi.spyOn(api2, 'dataset').mockImplementation(async (id) => (id === dsOther.id ? dsOther : dsTrain));
    vi.spyOn(api2, 'models').mockResolvedValue([mBase, mTrained, mOtherA, mOtherB]);
    vi.spyOn(api2, 'model').mockImplementation(async (id) => ([mBase, mTrained, mOtherA, mOtherB].find((m) => m.id === id) ?? mBase));

    const job2 = await api2.createLabelJob({ name: 'watch-retry-job', classes: ['bolt', 'nut'] });
    const img2 = await api2.addLabelImages(
      job2.id,
      [makeBmpFile('w0.bmp', 95)],
      undefined,
      [{ file: 'w0.bmp', boxes: [{ class: 0, x1: 4, y1: 4, x2: 20, y2: 20 }], provenance: { clip: 'w.mp4', timestamp_ms: 1000, split_hint: 'train' } }],
    );
    await api2.reviewLabelImage(job2.id, img2.added[0]!.id, true);
    vi.spyOn(api2, 'createLabelDataset').mockResolvedValueOnce(dsTrain);

    const runBase = (await api2.runs())[0]!;
    const runningRun: Run = { ...runBase, id: 'run_retry_watch', name: 'retry-watch-ft', status: 'running', epoch: 2, epochs: 10, model_id: null };
    const completedRun: Run = { ...runningRun, status: 'completed', epoch: 10, model_id: mTrained.id };

    let runHandlers: { epoch?: (e: unknown) => void; status?: (s: { status: Run['status'] }) => void } | null = null;
    vi.spyOn(api2, 'createRun').mockResolvedValueOnce(runningRun);
    vi.spyOn(api2, 'runEvents').mockImplementation((_id, h) => {
      runHandlers = h as typeof runHandlers;
      return () => {};
    });
    let runPollCount = 0;
    let shouldCompleteRun = false;
    vi.spyOn(api2, 'run').mockImplementation(async () => {
      runPollCount++;
      if (runPollCount === 2) throw new Error('transient progress read failed');
      return shouldCompleteRun ? completedRun : runningRun;
    });

    const { target: t2 } = openRoute(`/datasets/label/video?job=${job2.id}`, () => <VideoActiveLearning />, { api: api2 });
    await until(() => q('[data-split-preview]', t2) && !q<HTMLButtonElement>('button[data-export-dataset]', t2)!.disabled, 'job2 ready');
    click(q<HTMLButtonElement>('button[data-export-dataset]', t2)!);
    await until(() => q('[data-exported-dataset]', t2), 'dsTrain exported');

    click(q<HTMLButtonElement>('button[data-open-finetune-confirm]', t2)!);
    await until(() => q('dialog[open]', t2), 'confirm dialog');
    click(q<HTMLButtonElement>('button[data-confirm-finetune]', t2)!);
    await until(() => q('[data-active-run]', t2) && runPollCount === 1 && runHandlers !== null, 'run started and watching');

    // Trigger a single failed progress read -> error appears WITH a Retry button.
    runHandlers!.epoch?.({});
    const retryBtn = await until(() => {
      const box = q('[data-active-run]', t2);
      if (!box || !textOf(box).includes('Lost live run updates')) return null;
      return Array.from(box.querySelectorAll('button')).find((b) => /Retry/i.test(b.textContent ?? '')) ?? null;
    }, 'run watch error with Retry button');

    // Click Retry -> resumes watching the same run (still running).
    click(retryBtn);
    await until(() => !textOf(q('[data-active-run]', t2)).includes('Lost live run updates') && runPollCount >= 3, 'run watch resumed');

    // Jump to Step 4, pick another pair (dsOther, mOtherA vs mOtherB), and start a paused evaluation.
    const valGate1 = deferred<ValReport>();
    const valGate2 = deferred<ValReport>();
    let valCalls = 0;
    vi.spyOn(api2, 'valModel').mockImplementation(() => (++valCalls === 1 ? valGate1.promise : valGate2.promise));

    click(btn(t2, /4\. Before \/ after eval/, '[role="tab"]'));
    await until(() => q<HTMLSelectElement>('select[id$="-ds"]', t2), 'Step 4 controls');
    chooseOpt(q<HTMLSelectElement>('select[id$="-ds"]', t2)!, dsOther.id);
    chooseOpt(q<HTMLSelectElement>('select[id$="-before"]', t2)!, mOtherA.id);
    chooseOpt(q<HTMLSelectElement>('select[id$="-after"]', t2)!, mOtherB.id);
    click(q<HTMLButtonElement>('button[data-run-eval]', t2)!);
    await until(() => valCalls === 1, 'Step 4 eval in flight');

    // Training finishes in the background while Step 4 eval is running -> Step 4 controls MUST stay untouched!
    shouldCompleteRun = true;
    runHandlers!.status?.({ status: 'completed' });
    await until(() => runPollCount >= 4, 'background run completion polled');
    flush();
    expect(q<HTMLSelectElement>('select[id$="-ds"]', t2)!.value).toBe(dsOther.id);
    expect(q<HTMLSelectElement>('select[id$="-before"]', t2)!.value).toBe(mOtherA.id);
    expect(q<HTMLSelectElement>('select[id$="-after"]', t2)!.value).toBe(mOtherB.id);

    // Finish the Step 4 evaluation -> report matches the selected Step 4 controls!
    const mkReport = (modelId: string, map: number): ValReport => ({
      model_id: modelId, dataset_id: dsOther.id, dataset_name: dsOther.name, split: 'test', images: 4, imgsz: 320,
      dataset_revision: 'rev_other',
      val: { map50: map, map50_95: map, precision: map, recall: map, per_class: [{ class: 0, map50: map, map50_95: map, precision: map, recall: map }] },
      timing: { total_s: 0.4, per_image_ms: 10 },
      thresholds: {
        global: { best_conf: 0.35, best_f1: map, precision: map, recall: map },
        macro_f1: map,
        per_class: [{ class: 0, best_conf: 0.35, best_f1: map, precision: map, recall: map, truths: 4, preds: 4 }],
      },
    });
    valGate1.resolve(mkReport(mOtherA.id, 0.55));
    await until(() => valCalls === 2, 'second eval call');
    valGate2.resolve(mkReport(mOtherB.id, 0.65));
    const report = await until(() => q('[data-eval-report]', t2), 'Step 4 report rendered');
    expect(textOf(q('[data-eval-identities]', report))).toContain('other-eval-ds');
    expect(textOf(q('[data-eval-identities]', report))).toContain('other-a');
    expect(textOf(q('[data-eval-identities]', report))).toContain('other-b');
    expect(q<HTMLSelectElement>('select[id$="-after"]', t2)!.value).toBe(mOtherB.id);

    // Returning to Step 3 shows Evaluate before vs after, and clicking it explicitly switches Step 4 to the trained run.
    click(btn(t2, /3\. Review gate/, '[role="tab"]'));
    const openEvalBtn = await until(() => {
      const box = q('[data-active-run]', t2);
      return box ? Array.from(box.querySelectorAll('button')).find((b) => /Evaluate before vs after/i.test(b.textContent ?? '')) ?? null : null;
    }, 'Evaluate before vs after button');
    click(openEvalBtn);
    await until(() => q('[data-step-panel="eval"]', t2), 'switched to Step 4 for completed run');
    expect(q<HTMLSelectElement>('select[id$="-ds"]', t2)!.value).toBe(dsTrain.id);
    expect(q<HTMLSelectElement>('select[id$="-before"]', t2)!.value).toBe(mBase.id);
    expect(q<HTMLSelectElement>('select[id$="-after"]', t2)!.value).toBe(mTrained.id);
    expect(q('[data-eval-report]', t2)).toBeNull();

    // 4. UploadIncomplete with a skipped reserved test frame in an acknowledged chunk MUST surface
    //    ReservedTestUploadConflictError instead of allowing Resume to report success.
    // 5. Completing a rescan while an earlier upload is in flight MUST discard any late UploadIncomplete from the old scan.
    teardownRoute();
    const api3 = new MockApi('normal', 0);
    const { target: t3 } = openRoute('/datasets/label/video', () => <VideoActiveLearning />, { api: api3 });
    await until(() => q<HTMLSelectElement>('select[id$="-primary"]', t3)?.options.length, 't3 models');
    click(q<HTMLButtonElement>('button[data-load-demo="three-clip"]', t3)!);
    await until(() => !q<HTMLButtonElement>('button[data-start-scan]', t3)?.disabled, 't3 scan ready');
    typeIn(q<HTMLInputElement>('input[id$="-samples"]', t3)!, '18');
    typeIn(q<HTMLInputElement>('input[id$="-budget"]', t3)!, '4');
    click(q<HTMLButtonElement>('button[data-start-scan]', t3)!);
    await until(() => q('[data-step-panel="queue"]', t3), 't3 queue ready');

    const conflictJob = await api3.createLabelJob({ name: 'conflict-partial', classes: ['bolt', 'nut', 'washer', 'screw'] });
    const addPartialConflictSpy = vi.spyOn(api3, 'addLabelImages').mockImplementationOnce(async (_jobId, files) => {
      throw new UploadIncomplete(
        { job: conflictJob, added: [], skipped: [{ file: files[0]!.name, reason: 'duplicate' }] },
        Math.max(1, files.length - 1),
        new Error('chunk 2 dropped'),
      );
    });
    click(q<HTMLButtonElement>('button[data-upload-labeling]', t3)!);
    const conflictBanner = await until(() => q('[data-test-upload-conflict]', t3), 'skipped test holdout conflict surfaced');
    expect(textOf(conflictBanner)).toContain('Reserved test holdout conflict during partial upload');
    expect(q('[data-upload-partial]', t3)).toBeNull();
    expect(addPartialConflictSpy).toHaveBeenCalledTimes(1);

    // Start another upload that stalls mid-flight, switch to Step 1 and finish a rescan, then fail the old upload with UploadIncomplete.
    const staleGate = deferred<never>();
    let staleFiles: File[] = [];
    let staleSignal: AbortSignal | undefined;
    vi.spyOn(api3, 'addLabelImages').mockImplementationOnce((_jobId, files, _onp, _meta, sig) => {
      staleFiles = files;
      staleSignal = sig;
      return staleGate.promise;
    });
    click(q<HTMLButtonElement>('button[data-upload-labeling]', t3)!);
    await until(() => staleFiles.length > 0, 'stale upload in flight');
    click(btn(t3, /1\. Footage & scan/, '[role="tab"]'));
    await until(() => q<HTMLButtonElement>('button[data-start-scan]', t3), 'back on Step 1');
    click(q<HTMLButtonElement>('button[data-start-scan]', t3)!);
    await until(() => q('[data-step-panel="queue"]', t3), 'rescan completed');
    expect(staleSignal?.aborted).toBe(true);
    staleGate.reject(new UploadIncomplete(
      { job: conflictJob, added: [], skipped: [] },
      Math.max(1, staleFiles.length - 1),
      new Error('late stale chunk error'),
    ));
    await Promise.resolve();
    flush();
    expect(q('[data-upload-partial]', t3)).toBeNull();
    expect(textOf(t3)).not.toContain('late stale chunk error');
  });
});
