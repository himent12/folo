// @vitest-environment happy-dom
// Regression tests for video active learning: class remapping, job isolation, launch snapshot, Reset/epoch guards, legacy server checks, and cancellable clip setup.
import { flush } from 'fw';
import { afterEach, describe, expect, it, vi } from 'vitest';
import { hub, type Api } from '$lib/api/index';
import { MockApi } from '$lib/api/mock';
import type { Dataset, LabelJob, LabelSplitSummary, Model, Run, SystemInfo, ValReport } from '$lib/api/types';
import { UploadIncomplete } from '$lib/api/upload';
import { LABEL_FEATURE } from '$lib/label';
import { router } from '$lib/router';
import { uploadVideoSelectionToJob } from '$lib/video/handoff';
import { createHtmlVideoFrameSource } from '$lib/video/scanner';
import { scoreModelDisagreement } from '$lib/video/signals';
import Playground from '../Playground';
import { openPlaygroundVideo, videoPrediction } from '../playground/testHelpers';
import { btn, chooseOpt, click, deferred, enabledButton, flushMicro, mountView, openRoute, q, setupHub, stubDialogEnv, teardownRoute, textOf, typeIn, until } from '../routeTestHarness.testing';
import VideoActiveLearning from '../VideoActiveLearning';
import { alignCompareBoxesToPrimary, resolveUploadClassMapping } from './classMap';
import { clearPendingVideoHandoff } from './handoffStore';
import { addFrame, makeBmpFile, makeSelectedFrame, makeValReport, openJob, openUploadQueue, trainingJob } from './testHelpers';

afterEach(() => { clearPendingVideoHandoff(); teardownRoute(); });

describe('Video active learning: class-name mapping & validation on upload', () => {
  it('remaps reordered classes unambiguously by name and refuses missing or unmappable classes', () => {
    const sel = [makeSelectedFrame('f1', [{ class: 0, name: 'person', score: 0.6 }, { class: 1, name: 'car', score: 0.55 }])];
    const remapped = resolveUploadClassMapping(sel, [], ['person', 'car'], ['car', 'person']);
    expect(remapped.ok).toBe(true);
    if (remapped.ok) {
      expect([remapped.remappedBoxCount, remapped.selectedFrames[0]!.candidate.boxes.map((b) => [b.class, b.name]), sel[0]!.candidate.boxes[0]!.class])
        .toEqual([2, [[1, 'person'], [0, 'car']], 0]);
    }
    const missing = resolveUploadClassMapping(sel, [], ['person', 'car'], ['car']);
    expect(missing.ok).toBe(false);
    if (!missing.ok) expect([missing.missingClasses, missing.error.includes('person')]).toEqual([['person'], true]);
    expect(resolveUploadClassMapping(sel, [], ['person', 'car'], ['car', 'CAR']).ok).toBe(false);
  });

  it('remaps proposed boxes onto an existing job with swapped class order and blocks upload when a class is missing', async () => {
    const api = new MockApi('normal', 0);
    vi.spyOn(URL, 'createObjectURL').mockReturnValue('blob:cls-test');
    vi.spyOn(URL, 'revokeObjectURL').mockImplementation(() => {});
    const swappedJob = await api.createLabelJob({ name: 'swapped-job', classes: ['nut', 'bolt'] });
    const badJob = await api.createLabelJob({ name: 'incompatible-job', classes: ['bicycle'] });
    vi.spyOn(api as Api, 'predict').mockImplementation(async (_, opts) => videoPrediction(opts.model_id, [{ class: 0, name: 'bolt', score: 0.42, x1: 120, y1: 110, x2: 180, y2: 170 }]));
    const addSpy = vi.spyOn(api, 'addLabelImages'), createSpy = vi.spyOn(api, 'createLabelJob');

    const { target } = openRoute('/datasets/label/video', () => <VideoActiveLearning />, { api });
    await until(() => q<HTMLSelectElement>('select[id$="-primary"]', target)?.options.length, 'models loaded');
    click(q<HTMLButtonElement>('button[data-load-demo="three-clip"]', target)!);
    typeIn(q<HTMLInputElement>('input[id$="-budget"]', target)!, 4);
    typeIn(q<HTMLInputElement>('input[id$="-max-samples"]', target)!, 12);
    click(q<HTMLButtonElement>('button[data-start-scan]', target)!);
    await until(() => q('[data-step-panel="queue"]', target), 'Step 2 queue');

    click(btn(target, /Append to existing job/, '[role="radio"]'));
    const existingSel = await until(() => q<HTMLSelectElement>('select[id$="-existing-job"]', target), 'existing job select');
    chooseOpt(existingSel, badJob.id);
    expect([textOf(await until(() => q('[data-class-map-error]', target), 'class mismatch alert')).includes('bolt'), q<HTMLButtonElement>('button[data-upload-labeling]', target)!.disabled, addSpy.mock.calls.length])
      .toEqual([true, true, 0]);

    chooseOpt(existingSel, swappedJob.id);
    expect(textOf(await until(() => q('[data-class-map-remap]', target), 'remap notice'))).toContain('bolt (#0 → #1)');
    const uploadBtn = q<HTMLButtonElement>('button[data-upload-labeling]', target)!;
    expect(uploadBtn.disabled).toBe(false);
    click(uploadBtn);
    await until(() => q('[data-upload-success]', target), 'upload success');
    const sentBoxes = (addSpy.mock.calls[0]?.[3] ?? []).flatMap((m) => m.boxes ?? []);
    expect([sentBoxes.length > 0, sentBoxes.every((b) => b.class === 1), createSpy.mock.calls.length]).toEqual([true, true, 0]);
  });
});

describe('Video active learning: Step 3 job switching, immutable launch context, and debounced preview', () => {
  it('clears exportedDataset when switching jobs, ignores stale job A export, and prefills Step 4 from launched run context', async () => {
    stubDialogEnv();
    const api = new MockApi('normal', 0);
    const jobA = await api.createLabelJob({ name: 'job-alpha', classes: ['player'] });
    const jobB = await api.createLabelJob({ name: 'job-beta', classes: ['player'] });
    const addPair = async (jobId: string, prefix: string, shade: number, reviewTest: boolean) => {
      const added = await api.addLabelImages(jobId, [makeBmpFile(`${prefix}-test.bmp`, shade), makeBmpFile(`${prefix}-train.bmp`, shade + 80)], undefined, [
        { file: `${prefix}-test.bmp`, boxes: [{ class: 0, x1: 5, y1: 5, x2: 20, y2: 20 }], provenance: { clip: `${prefix}-test.mp4`, timestamp_ms: 1000, split_hint: 'test' } },
        { file: `${prefix}-train.bmp`, boxes: [{ class: 0, x1: 8, y1: 8, x2: 24, y2: 24 }], provenance: { clip: `${prefix}-train.mp4`, timestamp_ms: 1000, split_hint: 'train' } },
      ]);
      for (const im of added.added) if (reviewTest || im.provenance?.split_hint !== 'test') await api.reviewLabelImage(jobId, im.id, true);
    };
    await addPair(jobA.id, 'alpha', 20, true);
    await addPair(jobB.id, 'beta', 50, false);

    const labelJobSpy = vi.spyOn(api, 'labelJob'), previewSpy = vi.spyOn(api, 'previewLabelDataset');
    const target = openJob(api, jobA);
    await until(() => q('[data-split-preview]', target), 'job A split preview');

    const [jobCallsBefore, prevCallsBefore] = [labelJobSpy.mock.calls.length, previewSpy.mock.calls.length];
    typeIn(q<HTMLInputElement>('input[id$="-ex-gap"]', target)!, 25);
    await until(() => previewSpy.mock.calls.length > prevCallsBefore, 'debounced preview fired');
    expect(labelJobSpy.mock.calls.length).toBe(jobCallsBefore);

    click(q<HTMLButtonElement>('button[data-export-dataset]', target)!);
    await until(() => q('[data-exported-dataset]', target), 'job A exported');
    const openConfirmBtn = await enabledButton(target, 'button[data-open-finetune-confirm]', 'fine-tune enabled for job A');

    const jobSel = q<HTMLSelectElement>('select[id$="-job"]', target)!;
    chooseOpt(jobSel, jobB.id);
    await until(() => q('[data-unreviewed-test-gate]', target), 'job B unreviewed test gate');
    expect([q('[data-exported-dataset]', target), q<HTMLButtonElement>('button[data-open-finetune-confirm]', target)!.disabled]).toEqual([null, true]);

    chooseOpt(jobSel, jobA.id);
    expect(textOf(await until(() => q('[data-exported-dataset]', target), 'job A dataset re-hydrated'))).toContain('job-alpha');

    const baseSel = q<HTMLSelectElement>('select[id$="-base-model"]', target)!;
    const [modelA, modelB] = [baseSel.options[0]!.value, baseSel.options[1]!.value];
    chooseOpt(baseSel, modelA);

    let currentRun: Run = { ...(await api.runs())[0]!, id: 'run_ft_ctx', name: 'job-alpha-ft', status: 'running', epoch: 1, epochs: 10, model_id: null };
    let emitStatus: ((ev: { status: Run['status']; error: string | null }) => void) | undefined;
    vi.spyOn(api, 'createRun').mockResolvedValueOnce(currentRun);
    vi.spyOn(api, 'run').mockImplementation(async () => currentRun);
    vi.spyOn(api, 'runEvents').mockImplementation((_id, h) => { emitStatus = h.status; return () => {}; });

    click(openConfirmBtn);
    await until(() => q('dialog[open] [data-finetune-confirm-summary]', target), 'confirm dialog');
    click(q<HTMLButtonElement>('button[data-confirm-finetune]', target)!);
    await until(() => q('[data-active-run]', target) && emitStatus, 'run active');

    chooseOpt(baseSel, modelB); chooseOpt(jobSel, jobB.id);
    await until(() => q('[data-unreviewed-test-gate]', target), 'switched to job B mid-run');

    currentRun = { ...currentRun, status: 'completed', epoch: 10, model_id: 'm_fast_n_f16' };
    emitStatus!({ status: 'completed', error: null });
    await until(() => textOf(q('[data-active-run]', target)).includes('Evaluate before vs after'), 'run completed');
    click(btn(target, 'Evaluate before vs after'));
    await until(() => q('[data-step-panel="eval"]', target), 'Step 4 opened');
    expect([q<HTMLSelectElement>('select[id$="-before"]', target)!.value, q<HTMLSelectElement>('select[id$="-after"]', target)!.value]).toEqual([modelA, 'm_fast_n_f16']);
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
    const target = openJob(api, job);
    const txt = textOf(await until(() => q('[data-unreviewed-test-gate]', target), 'preview warning gate'));
    expect([txt.includes('reserved untouched test frames are still unreviewed'), txt.includes('0 reserved untouched test'), txt.includes('()')]).toEqual([true, false, false]);
  });
});

describe('Video active learning: Reset, hub.epoch isolation, legacy servers, and cancellable clip setup', () => {
  it('clears loading flags on Reset and discards stale createRun / export completions after Reset or hub.epoch change', async () => {
    stubDialogEnv();
    const api = new MockApi('normal', 0);
    const job = await trainingJob(api, 'reset-job', ['player'], { file: 'r-train', clip: 'r', shade: 120 });
    const exportGate = deferred<Dataset>();
    vi.spyOn(api, 'createLabelDataset').mockReturnValueOnce(exportGate.promise);

    const target = openJob(api, job);
    await until(() => q('[data-split-preview]', target), 'preview loaded');
    click(q<HTMLButtonElement>('button[data-export-dataset]', target)!);
    click(await until(() => q<HTMLButtonElement>('button[data-reset-workflow]', target), 'Reset button visible'));
    await until(() => q('[data-step-panel="footage"]', target), 'returned to Step 1 on Reset');

    exportGate.resolve((await api.datasets())[0]!);
    await new Promise((r) => setTimeout(r, 20)); flush();
    click(btn(target, /3\. Review gate/, '[role="tab"]'));
    await until(() => q('[data-step-panel="finetune"]', target), 'Step 3 empty after reset');
    expect(q('[data-exported-dataset]', target)).toBeNull();

    const realDatasets = await api.datasets(), origJob = await api.labelJob(job.id), runGate = deferred<Run>();
    vi.spyOn(api, 'labelJob').mockResolvedValue({ ...origJob, dataset_id: realDatasets[0]!.id } as LabelJob);
    vi.spyOn(api, 'createRun').mockReturnValueOnce(runGate.promise);
    const runEventsSpy = vi.spyOn(api, 'runEvents');

    chooseOpt(q<HTMLSelectElement>('select[id$="-job"]', target)!, job.id);
    click(await enabledButton(target, 'button[data-open-finetune-confirm]', 'fine-tune button ready'));
    await until(() => q('dialog[open]', target), 'confirm dialog open');
    click(q<HTMLButtonElement>('button[data-confirm-finetune]', target)!);
    hub.epoch++; flush();
    runGate.resolve({ ...(await api.runs())[0]!, id: 'run_stale_epoch', status: 'running' });
    await new Promise((r) => setTimeout(r, 20)); flush();
    expect([q('[data-active-run]', target), runEventsSpy.mock.calls.length]).toEqual([null, 0]);
  });

  it('requires positive label_provenance & label_video_splits confirmation on legacy servers (omitted or classic-only features) and hides Playground handoff', async () => {
    const legacyApi = new MockApi('normal', 0), baseSys = await legacyApi.system();
    vi.spyOn(legacyApi, 'system').mockResolvedValue({ ...baseSys, features: [LABEL_FEATURE] } as SystemInfo);
    hub.features = null;
    const { target: vidTarget } = openRoute('/datasets/label/video', () => <VideoActiveLearning />, { api: legacyApi });
    await until(() => textOf(vidTarget).includes('Video active learning requires a newer FOLO server'), 'upgrade screen on legacy server');
    expect(q('[data-step-panel="footage"]', vidTarget)).toBeNull();

    teardownRoute();
    const failSysApi = new MockApi('normal', 0);
    vi.spyOn(failSysApi, 'system').mockRejectedValue(new Error('system offline'));
    hub.features = null;
    const { target: errTarget } = openRoute('/datasets/label/video', () => <VideoActiveLearning />, { api: failSysApi });
    await until(() => textOf(errTarget).includes('Could not confirm server video-labeling capabilities'), 'capability error state');
    expect(q('[data-step-panel="footage"]', errTarget)).toBeNull();

    teardownRoute();
    vi.spyOn(legacyApi, 'system').mockResolvedValue({ ...baseSys, features: [LABEL_FEATURE] } as SystemInfo);
    hub.features = null;
    const bar = await openPlaygroundVideo(() => <Playground />, legacyApi, new File(['ftyp'], 'legacy.mp4', { type: 'video/mp4' }));
    await new Promise((r) => setTimeout(r, 20)); flush();
    expect(q('button[data-video-action="review-frames"]', bar)).toBeNull();
  });

  it('aborts createHtmlVideoFrameSource during metadata wait and revokes its object URL', async () => {
    vi.spyOn(URL, 'createObjectURL').mockReturnValue('blob:abort-meta');
    const revoked = vi.spyOn(URL, 'revokeObjectURL').mockImplementation(() => {}), origCreate = document.createElement.bind(document);
    vi.spyOn(document, 'createElement').mockImplementation(((tag: string, options?: ElementCreationOptions) => {
      const el = origCreate(tag, options);
      if (tag.toLowerCase() === 'video') {
        Object.defineProperties(el, { readyState: { configurable: true, value: 0 }, src: { configurable: true, set() {}, get() { return 'blob:abort-meta'; } } });
        vi.spyOn(el as HTMLVideoElement, 'pause').mockImplementation(() => {});
        vi.spyOn(el as HTMLVideoElement, 'load').mockImplementation(() => {});
      }
      return el;
    }) as typeof document.createElement);

    const ctrl = new AbortController();
    const pending = createHtmlVideoFrameSource(new File(['x'], 'slow.mp4', { type: 'video/mp4' }), 'slow.mp4', { signal: ctrl.signal });
    ctrl.abort();
    await expect(pending).rejects.toMatchObject({ name: 'AbortError' });
    expect(revoked).toHaveBeenCalledWith('blob:abort-meta');
  });

  it('re-seeds Step 1 and Step 4 defaults after Reset so the workflow stays immediately usable', async () => {
    const api = new MockApi('normal', 0);
    const { target } = openRoute('/datasets/label/video', () => <VideoActiveLearning />, { api });
    await until(() => q<HTMLSelectElement>('select[id$="-primary"]', target)?.options.length, 'models loaded');
    click(q<HTMLButtonElement>('button[data-load-demo="three-clip"]', target)!);
    click(await until(() => q<HTMLButtonElement>('button[data-reset-workflow]', target), 'Reset visible'));
    click(q<HTMLButtonElement>('button[data-load-demo="three-clip"]', target)!);
    expect((await until(() => q<HTMLButtonElement>('button[data-start-scan]', target), 'Scan button')).disabled).toBe(false);
    click(btn(target, /4\. Before \/ after eval/, '[role="tab"]'));
    expect((await until(() => q<HTMLButtonElement>('button[data-run-eval]', target), 'Eval button')).disabled).toBe(false);
  });

  it('aligns comparison model classes by name, aborts upload between createLabelJob and chunks, rechecks live Random holdout, restores run A eval context, and surfaces class-order mismatches', async () => {
    const primaryBoxes = [{ class: 0, name: 'player', score: 0.9, x1: 100, y1: 100, x2: 160, y2: 200 }];
    const aligned = alignCompareBoxesToPrimary([{ class: 1, name: 'player', score: 0.88, x1: 102, y1: 100, x2: 162, y2: 200 }], ['ball', 'player'], ['player', 'ball']);
    const dis = scoreModelDisagreement(primaryBoxes, aligned);
    expect([aligned[0]!.class, dis.classMismatches, dis.unmatchedPrimary, dis.unmatchedCompare]).toEqual([0, 0, 0, 0]);

    const api = new MockApi('normal', 0), jobGate = deferred<LabelJob>(), addSpy = vi.spyOn(api, 'addLabelImages');
    vi.spyOn(api, 'createLabelJob').mockReturnValueOnce(jobGate.promise);
    const ctrl = new AbortController();
    const uploadProm = uploadVideoSelectionToJob(api, { jobName: 'aborted-job', classes: ['player'], selectedFrames: [makeSelectedFrame('f1', [{ class: 0, name: 'player', score: 0.6 }])], signal: ctrl.signal });
    ctrl.abort(); jobGate.resolve({ ...(await api.labelJobs())[0]!, id: 'lb_orphan_abort' });
    await expect(uploadProm).rejects.toMatchObject({ name: 'AbortError' });
    expect(addSpy).not.toHaveBeenCalled();

    stubDialogEnv();
    const jobA = await api.createLabelJob({ name: 'reordered-job', classes: ['nut', 'bolt'] });
    const jobB = await api.createLabelJob({ name: 'other-job', classes: ['nut', 'bolt'] });
    await addFrame(api, jobA.id, 'ja', 40, { inset: 5 });
    await addFrame(api, jobB.id, 'jb', 140, { inset: 5 });

    const target = openJob(api, jobA);
    await until(() => q('[data-split-preview]', target), 'job A preview loaded');
    click(btn(target, /^Random$/, '[role="radio"]'));
    await until(() => !q<HTMLButtonElement>('button[data-export-dataset]', target)!.disabled, 'Random enabled');
    await addFrame(api, jobA.id, 'sneak-test', 210, { split: 'test', inset: 5 });
    const createDsSpy = vi.spyOn(api, 'createLabelDataset');
    click(q<HTMLButtonElement>('button[data-export-dataset]', target)!);
    expect(textOf(await until(() => q('[data-random-holdout-warning]', target), 'live recheck catches test frame'))).toContain('Random split discards the untouched test holdout');
    expect(createDsSpy).not.toHaveBeenCalled();

    click(btn(target, /Temporal blocks/, '[role="radio"]'));
    for (const im of (await api.labelImages(jobA.id)).images) await api.reviewLabelImage(jobA.id, im.id, true);
    click(btn(target, 'Refresh'));
    await until(() => q('[data-review-gate-ready]', target) && !q<HTMLButtonElement>('button[data-export-dataset]', target)!.disabled, 'job A ready');
    click(q<HTMLButtonElement>('button[data-export-dataset]', target)!);
    await until(() => q('[data-exported-dataset]', target), 'job A exported');
    expect(textOf(await until(() => q('[data-finetune-class-warning]', target), 'Step 3 class mismatch warning'))).toContain('do not match base checkpoint');

    const dsAId = (await api.labelJob(jobA.id)).dataset_id!;
    const doneRunA: Run = { ...(await api.runs())[0]!, id: 'run_a_restore', name: 'run-a-ft', status: 'completed', epoch: 10, epochs: 10, model_id: 'm_fast_n_f16' };
    vi.spyOn(api, 'createRun').mockResolvedValueOnce(doneRunA);
    vi.spyOn(api, 'run').mockResolvedValue(doneRunA);
    vi.spyOn(api, 'runEvents').mockReturnValue(() => {});

    click(q<HTMLButtonElement>('button[data-open-finetune-confirm]', target)!);
    await until(() => q('dialog[open] [data-confirm-class-warning]', target), 'confirm dialog class warning');
    click(q<HTMLButtonElement>('button[data-confirm-finetune]', target)!);
    await until(() => textOf(q('[data-active-run]', target)).includes('Evaluate before vs after'), 'Run A completed');

    chooseOpt(q<HTMLSelectElement>('select[id$="-job"]', target)!, jobB.id);
    await until(() => q('[data-review-gate-ready]', target) && !q<HTMLButtonElement>('button[data-export-dataset]', target)!.disabled, 'job B ready');
    click(q<HTMLButtonElement>('button[data-export-dataset]', target)!);
    await until(() => textOf(q('[data-exported-dataset]', target)).includes('other-job'), 'job B exported');

    click(btn(target, 'Evaluate before vs after'));
    await until(() => q('[data-step-panel="eval"]', target), 'Step 4 opened');
    expect([
      q<HTMLSelectElement>('select[id$="-ds"]', target)!.value,
      q<HTMLSelectElement>('select[id$="-after"]', target)!.value,
      textOf(await until(() => q('[data-eval-class-mismatch]', target), 'Step 4 class mismatch banner')).includes('identical class names in the same order'),
      q<HTMLButtonElement>('button[data-run-eval]', target)!.disabled,
    ]).toEqual([dsAId, 'm_fast_n_f16', true, true]);
  });

  it('enforces atomic refuse_discarding_test_holdout during preview race, rejects stale refresh hydration after export, aborts in-flight eval on openRunEvaluation, and seeds compatible eval pairs jointly on Reset', async () => {
    stubDialogEnv();
    const api = new MockApi('normal', 0);
    const job = await trainingJob(api, 'toctou-job', ['bolt', 'nut'], { file: 'train0', clip: 't', shade: 80 });
    const target = openJob(api, job);
    await until(() => q('[data-split-preview]', target), 'initial preview');
    click(btn(target, /^Random$/, '[role="radio"]'));
    await until(() => !q<HTMLButtonElement>('button[data-export-dataset]', target)!.disabled, 'Random enabled');

    const realPreview = api.previewLabelDataset.bind(api);
    let injected = false;
    vi.spyOn(api, 'previewLabelDataset').mockImplementation(async (jid, req, sig) => {
      const res = await realPreview(jid, req, sig);
      if (!injected && req.refuse_discarding_test_holdout) { injected = true; await addFrame(api, jid, 'race-test', 200, { clip: 'hold', split: 'test' }); }
      return res;
    });
    const createDsSpy = vi.spyOn(api, 'createLabelDataset');
    click(q<HTMLButtonElement>('button[data-export-dataset]', target)!);
    await until(() => createDsSpy.mock.calls.length === 1 && q('[data-random-holdout-warning]', target), 'server refused TOCTOU random discard');
    expect([createDsSpy.mock.calls[0]?.[1].refuse_discarding_test_holdout, q('[data-exported-dataset]', target)]).toEqual([true, null]);
    vi.restoreAllMocks();

    teardownRoute();
    const api2 = new MockApi('normal', 0), [allDs, allModels] = await Promise.all([api2.datasets(), api2.models()]);
    const jobR = await trainingJob(api2, 'refresh-race', [...allDs[0]!.classes], { file: 'rr', clip: 'r', shade: 110 });
    const [oldDs, newDs, newerDs] = ['old', 'new', 'newer'].map((k) => ({ ...allDs[0]!, id: `ds_${k}_export`, name: `${k}-export-ds` })) as [Dataset, Dataset, Dataset];
    const t2 = openJob(api2, jobR);
    await until(() => q('[data-split-preview]', t2) && !q<HTMLButtonElement>('button[data-export-dataset]', t2)!.disabled, 'refresh-race loaded');
    const origJobR = await api2.labelJob(jobR.id);
    vi.spyOn(api2, 'dataset').mockImplementation(async (id) => (id === oldDs.id ? oldDs : newDs));
    const exportGate = deferred<Dataset>(), refreshJobGate = deferred<LabelJob>();
    const createDsRaceSpy = vi.spyOn(api2, 'createLabelDataset').mockReturnValueOnce(exportGate.promise);
    const labelJobRaceSpy = vi.spyOn(api2, 'labelJob'), labelImgsRaceSpy = vi.spyOn(api2, 'labelImages');

    click(q<HTMLButtonElement>('button[data-export-dataset]', t2)!);
    await until(() => createDsRaceSpy.mock.calls.length === 1, 'export in flight');
    labelJobRaceSpy.mockReturnValueOnce(refreshJobGate.promise);
    const jobCallsBefore = labelJobRaceSpy.mock.calls.length;
    click(btn(t2, 'Refresh'));
    await until(() => labelJobRaceSpy.mock.calls.length > jobCallsBefore, 'refresh paused');
    exportGate.resolve(newDs);
    await until(() => textOf(q('[data-exported-dataset]', t2)).includes('new-export-ds'), 'new export installed');
    const imgsBefore = labelImgsRaceSpy.mock.calls.length;
    refreshJobGate.resolve({ ...origJobR, dataset_id: oldDs.id });
    await until(() => labelImgsRaceSpy.mock.calls.length > imgsBefore && !q<HTMLButtonElement>('button[data-export-dataset]', t2)?.disabled, 'stale refresh finished');
    expect(textOf(q('[data-exported-dataset]', t2))).toContain('new-export-ds');

    const exportGate2 = deferred<Dataset>(), failRefreshGate = deferred<LabelJob>();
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
    expect(q<HTMLButtonElement>('button[data-open-finetune-confirm]', t2)!.disabled).toBe(false);
    click(btn(t2, 'Refresh'));
    await until(() => q('[data-split-preview]', t2), 'recovered job view');

    teardownRoute();
    const apiOld = new MockApi('normal', 0), oldSys = await apiOld.system();
    vi.spyOn(apiOld, 'system').mockResolvedValue({ ...oldSys, features: [LABEL_FEATURE, 'label_provenance', 'label_video_splits'] } as SystemInfo);
    const oldJob = await trainingJob(apiOld, 'old-srv-job', ['bolt'], { file: 'old0', clip: 'o', shade: 60 });
    hub.features = null;
    const tOld = openJob(apiOld, oldJob);
    await until(() => q('[data-split-preview]', tOld) && !q<HTMLButtonElement>('button[data-export-dataset]', tOld)!.disabled, 'temporal works on older server');
    click(btn(tOld, /^Random$/, '[role="radio"]'));
    expect([textOf(await until(() => q('[data-random-holdout-warning]', tOld), 'older server requires consent')).includes('label_random_holdout_guard'), q<HTMLButtonElement>('button[data-export-dataset]', tOld)!.disabled])
      .toEqual([true, true]);

    teardownRoute();
    const apiEval = new MockApi('normal', 0);
    const jobE = await trainingJob(apiEval, 'eval-abort-job', [...allDs[0]!.classes], { file: 'ea', clip: 'e', shade: 110 });
    const tEval = openJob(apiEval, jobE);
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

    const valGate = deferred<ValReport>();
    let capturedValSig: AbortSignal | undefined;
    vi.spyOn(apiEval as Api, 'valModel').mockImplementationOnce((_req, sig) => {
      capturedValSig = sig;
      sig?.addEventListener('abort', () => valGate.reject(new DOMException('Aborted', 'AbortError')), { once: true });
      return valGate.promise;
    });
    click(btn(tEval, /4\. Before \/ after eval/, '[role="tab"]'));
    click(await enabledButton(tEval, 'button[data-run-eval]', 'eval button ready'));
    await until(() => capturedValSig !== undefined, 'eval in flight');
    click(btn(tEval, /3\. Review gate/, '[role="tab"]'));
    await until(() => q('[data-active-run]', tEval), 'back on Step 3');
    click(btn(tEval, 'Evaluate before vs after'));
    await until(() => q('[data-step-panel="eval"]', tEval), 'restored Step 4');
    expect([capturedValSig?.aborted, q('[data-eval-report]', tEval)]).toEqual([true, null]);

    teardownRoute();
    const api3 = new MockApi('normal', 0);
    const dsB: Dataset = { ...(await api3.datasets())[0]!, id: 'ds_cls_b', name: 'court-b', classes: ['player', 'ball'] };
    const mA: Model = { ...(await api3.models())[0]!, id: 'm_cls_a', name: 'cat-model', classes: ['cat'] };
    const mB: Model = { ...(await api3.models())[1]!, id: 'm_cls_b', name: 'court-model', classes: ['player', 'ball'] };
    vi.spyOn(api3, 'datasets').mockResolvedValue([dsB]); vi.spyOn(api3, 'models').mockResolvedValue([mA, mB]);
    const { target: t3 } = openRoute('/datasets/label/video', () => <VideoActiveLearning />, { api: api3 });
    await until(() => q<HTMLSelectElement>('select[id$="-primary"]', t3)?.options.length === 2, '2 models loaded');
    click(q<HTMLButtonElement>('button[data-load-demo="three-clip"]', t3)!);
    click(await until(() => q<HTMLButtonElement>('button[data-reset-workflow]', t3), 'Reset visible'));
    click(btn(t3, /4\. Before \/ after eval/, '[role="tab"]'));
    const evalBtn3 = await until(() => q<HTMLButtonElement>('button[data-run-eval]', t3), 'Step 4 after Reset');
    expect([q<HTMLSelectElement>('select[id$="-ds"]', t3)!.value, q<HTMLSelectElement>('select[id$="-before"]', t3)!.value, evalBtn3.disabled])
      .toEqual(['ds_cls_b', 'm_cls_b', false]);

    teardownRoute();
    setupHub(new MockApi('normal', 0)); hub.mode = 'connecting';
    router.go('/datasets/label/video?job=lb_51d0', { replace: true });
    const { target: tBoot } = mountView(() => <VideoActiveLearning />);
    hub.mode = 'mock'; hub.epoch++;
    await until(() => q<HTMLSelectElement>('select[id$="-job"]', tBoot)?.value === 'lb_51d0', 'job deep link preserved');
    await until(() => q('[data-split-preview]', tBoot), 'job preview loaded');
    hub.epoch++;
    await until(() => q<HTMLSelectElement>('select[id$="-job"]', tBoot)?.value === '__none__', 'subsequent server switch clears job');
  });

  it('recovers partial UploadIncomplete uploads without duplicate jobs or test conflicts, lets run watch retry after errors, and preserves active Step 4 evaluations when training completes', async () => {
    stubDialogEnv();
    const api1 = new MockApi('normal', 0), t1 = await openUploadQueue(api1);
    const createJobSpy = vi.spyOn(api1, 'createLabelJob'), realAdd = api1.addLabelImages.bind(api1);
    let addCall = 0, totalSentBeforeFail = 0, expectedRemaining = 0;
    const addSpy = vi.spyOn(api1, 'addLabelImages').mockImplementation(async (jobId, files, onp, meta, sig) => {
      if (++addCall === 1) {
        totalSentBeforeFail = Math.max(1, Math.min(files.length - 1, Math.ceil(files.length / 2)));
        expectedRemaining = files.length - totalSentBeforeFail;
        throw new UploadIncomplete(await realAdd(jobId, files.slice(0, totalSentBeforeFail), onp, meta?.slice(0, totalSentBeforeFail), sig), expectedRemaining, new Error('chunk 2 gateway timeout'));
      }
      if (addCall === 2) throw new Error('still offline');
      return realAdd(jobId, files, onp, meta, sig);
    });

    click(q<HTMLButtonElement>('button[data-upload-labeling]', t1)!);
    const partialTxt = textOf(await until(() => q('[data-upload-partial]', t1), 'partial upload recovery banner'));
    expect([partialTxt.includes(`${totalSentBeforeFail}`), partialTxt.includes(`${expectedRemaining}`), partialTxt.includes('chunk 2 gateway timeout'), q<HTMLButtonElement>('button[data-upload-labeling]', t1)!.disabled, createJobSpy.mock.calls.length])
      .toEqual([true, true, true, true, 1]);

    click(q<HTMLButtonElement>('button[data-resume-upload]', t1)!);
    await until(() => textOf(q('[data-upload-partial]', t1)).includes('still offline'), 'recovery preserved on retry failure');
    click(q<HTMLButtonElement>('button[data-resume-upload]', t1)!);
    const successBanner = await until(() => q('[data-upload-success]', t1), 'merged upload success');
    expect([q('[data-upload-partial]', t1), createJobSpy.mock.calls.length, addSpy.mock.calls.length, addSpy.mock.calls[2]?.[1].length, textOf(successBanner).includes(`${totalSentBeforeFail + expectedRemaining} frames added`)])
      .toEqual([null, 1, 3, expectedRemaining, true]);

    teardownRoute();
    const api2 = new MockApi('normal', 0), [dsList, modelList] = await Promise.all([api2.datasets(), api2.models()]);
    const dsTrain = { ...dsList[0]!, id: 'ds_ft_target', name: 'ft-target-ds', classes: ['bolt', 'nut'], splits: { train: 10, val: 4, test: 4 } };
    const dsOther = { ...dsList[0]!, id: 'ds_other_eval', name: 'other-eval-ds', classes: ['bolt', 'nut'], splits: { train: 10, val: 4, test: 4 } };
    const [mBase, mTrained, mOtherA, mOtherB] = [
      { ...modelList[0]!, id: 'm_base_ft', name: 'base-ft', classes: ['bolt', 'nut'], imgsz: 640 },
      { ...modelList[1]!, id: 'm_after_ft', name: 'after-ft', classes: ['bolt', 'nut'], imgsz: 640 },
      { ...modelList[0]!, id: 'm_other_a', name: 'other-a', classes: ['bolt', 'nut'], imgsz: 320 },
      { ...modelList[1]!, id: 'm_other_b', name: 'other-b', classes: ['bolt', 'nut'], imgsz: 320 },
    ];
    vi.spyOn(api2, 'datasets').mockResolvedValue([dsTrain, dsOther]);
    vi.spyOn(api2, 'dataset').mockImplementation(async (id) => (id === dsOther.id ? dsOther : dsTrain));
    vi.spyOn(api2, 'models').mockResolvedValue([mBase, mTrained, mOtherA, mOtherB]);
    vi.spyOn(api2, 'model').mockImplementation(async (id) => ([mBase, mTrained, mOtherA, mOtherB].find((m) => m.id === id) ?? mBase));

    const job2 = await trainingJob(api2, 'watch-retry-job', ['bolt', 'nut'], { file: 'w0', clip: 'w', shade: 95 });
    vi.spyOn(api2, 'createLabelDataset').mockResolvedValueOnce(dsTrain);
    const runningRun: Run = { ...(await api2.runs())[0]!, id: 'run_retry_watch', name: 'retry-watch-ft', status: 'running', epoch: 2, epochs: 10, model_id: null };
    const completedRun: Run = { ...runningRun, status: 'completed', epoch: 10, model_id: mTrained.id };

    let runHandlers: { epoch?: (e: unknown) => void; status?: (s: { status: Run['status'] }) => void } | null = null, runPollCount = 0, shouldCompleteRun = false;
    vi.spyOn(api2, 'createRun').mockResolvedValueOnce(runningRun);
    vi.spyOn(api2, 'runEvents').mockImplementation((_id, h) => { runHandlers = h as typeof runHandlers; return () => {}; });
    vi.spyOn(api2, 'run').mockImplementation(async () => {
      if (++runPollCount === 2) throw new Error('transient progress read failed');
      return shouldCompleteRun ? completedRun : runningRun;
    });

    const t2 = openJob(api2, job2);
    await until(() => q('[data-split-preview]', t2) && !q<HTMLButtonElement>('button[data-export-dataset]', t2)!.disabled, 'job2 ready');
    click(q<HTMLButtonElement>('button[data-export-dataset]', t2)!);
    await until(() => q('[data-exported-dataset]', t2), 'dsTrain exported');
    click(q<HTMLButtonElement>('button[data-open-finetune-confirm]', t2)!);
    await until(() => q('dialog[open]', t2), 'confirm dialog');
    click(q<HTMLButtonElement>('button[data-confirm-finetune]', t2)!);
    await until(() => q('[data-active-run]', t2) && runPollCount === 1 && runHandlers !== null, 'run watching');

    runHandlers!.epoch?.({});
    click(await until(() => {
      const box = q('[data-active-run]', t2);
      return box && textOf(box).includes('Lost live run updates') ? btn(box, /Retry/i) : null;
    }, 'run watch error with Retry'));
    await until(() => !textOf(q('[data-active-run]', t2)).includes('Lost live run updates') && runPollCount >= 3, 'run watch resumed');

    const valGate1 = deferred<ValReport>(), valGate2 = deferred<ValReport>();
    let valCalls = 0;
    vi.spyOn(api2, 'valModel').mockImplementation(() => (++valCalls === 1 ? valGate1.promise : valGate2.promise));
    click(btn(t2, /4\. Before \/ after eval/, '[role="tab"]'));
    await until(() => q<HTMLSelectElement>('select[id$="-ds"]', t2), 'Step 4 controls');
    chooseOpt(q<HTMLSelectElement>('select[id$="-ds"]', t2)!, dsOther.id);
    chooseOpt(q<HTMLSelectElement>('select[id$="-before"]', t2)!, mOtherA.id);
    chooseOpt(q<HTMLSelectElement>('select[id$="-after"]', t2)!, mOtherB.id);
    click(q<HTMLButtonElement>('button[data-run-eval]', t2)!);
    await until(() => valCalls === 1, 'Step 4 eval in flight');

    shouldCompleteRun = true; runHandlers!.status?.({ status: 'completed' });
    await until(() => runPollCount >= 4, 'background run completion polled'); flush();
    expect([q<HTMLSelectElement>('select[id$="-ds"]', t2)!.value, q<HTMLSelectElement>('select[id$="-before"]', t2)!.value, q<HTMLSelectElement>('select[id$="-after"]', t2)!.value])
      .toEqual([dsOther.id, mOtherA.id, mOtherB.id]);

    const mkRep = (model_id: string, m: number) => makeValReport({ model_id, dataset_id: dsOther.id, split: 'test', imgsz: 320 }, [{ class: 0, map50: m, map50_95: m, precision: m, recall: m, truths: 4 }], 4, { datasetName: dsOther.name, revision: 'rev_other' });
    valGate1.resolve(mkRep(mOtherA.id, 0.55));
    await until(() => valCalls === 2, 'second eval call');
    valGate2.resolve(mkRep(mOtherB.id, 0.65));
    const report = await until(() => q('[data-eval-report]', t2), 'Step 4 report rendered');
    const idText = textOf(q('[data-eval-identities]', report));
    expect([idText.includes('other-eval-ds'), idText.includes('other-a'), idText.includes('other-b'), q<HTMLSelectElement>('select[id$="-after"]', t2)!.value])
      .toEqual([true, true, true, mOtherB.id]);

    click(btn(t2, /3\. Review gate/, '[role="tab"]'));
    click(await until(() => { const box = q('[data-active-run]', t2); return box && textOf(box).includes('Evaluate before vs after') ? btn(box, /Evaluate before vs after/i) : null; }, 'Evaluate before vs after'));
    await until(() => q('[data-step-panel="eval"]', t2), 'switched to Step 4 for completed run');
    expect([q<HTMLSelectElement>('select[id$="-ds"]', t2)!.value, q<HTMLSelectElement>('select[id$="-before"]', t2)!.value, q<HTMLSelectElement>('select[id$="-after"]', t2)!.value, q('[data-eval-report]', t2)])
      .toEqual([dsTrain.id, mBase.id, mTrained.id, null]);

    teardownRoute();
    const api3 = new MockApi('normal', 0), t3 = await openUploadQueue(api3);
    const conflictJob = await api3.createLabelJob({ name: 'conflict-partial', classes: ['bolt', 'nut', 'washer', 'screw'] });
    const addPartialConflictSpy = vi.spyOn(api3, 'addLabelImages').mockImplementationOnce(async (_jobId, files) => {
      throw new UploadIncomplete({ job: conflictJob, added: [], skipped: [{ file: files[0]!.name, reason: 'duplicate' }] }, Math.max(1, files.length - 1), new Error('chunk 2 dropped'));
    });
    click(q<HTMLButtonElement>('button[data-upload-labeling]', t3)!);
    expect([textOf(await until(() => q('[data-test-upload-conflict]', t3), 'skipped test conflict')).includes('Reserved test holdout conflict during partial upload'), q('[data-upload-partial]', t3), addPartialConflictSpy.mock.calls.length])
      .toEqual([true, null, 1]);

    const staleGate = deferred<never>();
    let staleFiles: File[] = [], staleSignal: AbortSignal | undefined;
    vi.spyOn(api3, 'addLabelImages').mockImplementationOnce((_jobId, files, _onp, _meta, sig) => { staleFiles = files; staleSignal = sig; return staleGate.promise; });
    click(q<HTMLButtonElement>('button[data-upload-labeling]', t3)!);
    await until(() => staleFiles.length > 0, 'stale upload in flight');
    click(btn(t3, /1\. Footage & scan/, '[role="tab"]'));
    click(await until(() => q<HTMLButtonElement>('button[data-start-scan]', t3), 'back on Step 1'));
    await until(() => q('[data-step-panel="queue"]', t3), 'rescan completed');
    expect(staleSignal?.aborted).toBe(true);
    staleGate.reject(new UploadIncomplete({ job: conflictJob, added: [], skipped: [] }, Math.max(1, staleFiles.length - 1), new Error('late stale chunk error')));
    await flushMicro();
    expect([q('[data-upload-partial]', t3), textOf(t3).includes('late stale chunk error')]).toEqual([null, false]);
  });
});
