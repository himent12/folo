// @vitest-environment happy-dom
// Regression tests for video active learning: class remapping, job isolation, launch snapshot, Reset/epoch guards, legacy server checks, and partial uploads.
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
import { openPlaygroundVideo, videoPrediction } from '../playground/testHelpers';
import { btn, chooseOpt, click, deferred, enabledButton, flushMicro, mountView, openRoute, q, setupHub, stubDialogEnv, teardownRoute, textOf, typeIn, until } from '../routeTestHarness.testing';
import VideoActiveLearning from '../VideoActiveLearning';
import { alignCompareBoxesToPrimary, clearPendingVideoHandoff, resolveUploadClassMapping } from './helpers';
import { addFrame, makeBmpFile, makeSelectedFrame, makeValReport, openJob, openUploadQueue, stubHtmlVideoMetadata, trainingJob } from './testHelpers';

afterEach(() => { clearPendingVideoHandoff(); teardownRoute(); });

const qBtn = (t: HTMLElement, attr: string) => q<HTMLButtonElement>(`button[${attr}]`, t)!;
const expBtn = (t: HTMLElement) => qBtn(t, 'data-export-dataset'), openFtBtn = (t: HTMLElement) => qBtn(t, 'data-open-finetune-confirm');
const sel = (t: HTMLElement, suffix: string) => q<HTMLSelectElement>(`select[id$="-${suffix}"]`, t)!;
const evalVals = (t: HTMLElement) => ['ds', 'before', 'after'].map((k) => sel(t, k).value);
const goTab = (t: HTMLElement, re: RegExp) => click(btn(t, re, '[role="tab"]'));
const waitExportReady = (t: HTMLElement, what: string) => until(() => q('[data-split-preview]', t) && !expBtn(t).disabled, what);
async function openRandomSplit(api: MockApi, job: LabelJob) {
  const t = openJob(api, job);
  await until(() => q('[data-split-preview]', t), 'preview loaded');
  click(btn(t, /^Random$/, '[role="radio"]')); await until(() => !expBtn(t).disabled, 'Random enabled');
  return t;
}
async function confirmFt(t: HTMLElement, dialogSel = 'dialog[open]') {
  click(openFtBtn(t)); await until(() => q(dialogSel, t), 'confirm dialog'); click(qBtn(t, 'data-confirm-finetune'));
}
async function mockCompletedRun(api: MockApi, over: Partial<Run>) {
  const doneRun: Run = { ...(await api.runs())[0]!, status: 'completed', epoch: 10, epochs: 10, ...over };
  vi.spyOn(api, 'createRun').mockResolvedValueOnce(doneRun); vi.spyOn(api, 'run').mockResolvedValue(doneRun); vi.spyOn(api, 'runEvents').mockReturnValue(() => {});
  return doneRun;
}

describe('Video active learning regressions', () => {
  it('remaps classes by name on upload, aligns compare boxes, and blocks missing/duplicate classes', async () => {
    const selF = [makeSelectedFrame('f1', [{ class: 0, name: 'person', score: 0.6 }, { class: 1, name: 'car', score: 0.55 }])];
    const remapped = resolveUploadClassMapping(selF, [], ['person', 'car'], ['car', 'person']);
    expect([remapped.ok, remapped.ok && remapped.remappedBoxCount, remapped.ok && remapped.selectedFrames[0]!.candidate.boxes.map((b) => [b.class, b.name])]).toEqual([true, 2, [[1, 'person'], [0, 'car']]]);
    expect([resolveUploadClassMapping(selF, [], ['person', 'car'], ['car']).ok, resolveUploadClassMapping(selF, [], ['person', 'car'], ['car', 'CAR']).ok]).toEqual([false, false]);

    const aligned = alignCompareBoxesToPrimary([{ class: 1, name: 'player', score: 0.88, x1: 102, y1: 100, x2: 162, y2: 200 }], ['ball', 'player'], ['player', 'ball']);
    expect([aligned[0]!.class, scoreModelDisagreement([{ class: 0, name: 'player', score: 0.9, x1: 100, y1: 100, x2: 160, y2: 200 }], aligned).classMismatches]).toEqual([0, 0]);

    const api = new MockApi('normal', 0);
    vi.spyOn(URL, 'createObjectURL').mockReturnValue('blob:cls-test'); vi.spyOn(URL, 'revokeObjectURL').mockImplementation(() => {});
    const swappedJob = await api.createLabelJob({ name: 'swapped-job', classes: ['nut', 'bolt'] });
    const badJob = await api.createLabelJob({ name: 'bad-job', classes: ['bicycle'] });
    vi.spyOn(api as Api, 'predict').mockImplementation(async (_, opts) => videoPrediction(opts.model_id, [{ class: 0, name: 'bolt', score: 0.42, x1: 120, y1: 110, x2: 180, y2: 170 }]));
    const addSpy = vi.spyOn(api, 'addLabelImages');
    const target = await openUploadQueue(api, '9', '3');
    click(btn(target, /Append to existing job/, '[role="radio"]'));
    const existingSel = await until(() => q<HTMLSelectElement>('select[id$="-existing-job"]', target), 'existing job');
    chooseOpt(existingSel, badJob.id);
    const uploadBtn = qBtn(target, 'data-upload-labeling');
    expect([textOf(await until(() => q('[data-class-map-error]', target), 'mismatch alert')).includes('bolt'), uploadBtn.disabled, addSpy.mock.calls.length]).toEqual([true, true, 0]);
    chooseOpt(existingSel, swappedJob.id);
    expect([textOf(await until(() => q('[data-class-map-remap]', target), 'remap notice')).includes('bolt (#0 → #1)'), uploadBtn.disabled]).toEqual([true, false]);
    click(uploadBtn); await until(() => q('[data-upload-success]', target), 'upload success');
    expect((addSpy.mock.calls[0]?.[3] ?? []).flatMap((m) => m.boxes ?? []).every((b) => b.class === 1)).toBe(true);
  });

  it('isolates Step 3 job switches, debounces preview, snapshots fine-tune launch context, and renders clean unreviewed preview banner', async () => {
    stubDialogEnv();
    const api = new MockApi('normal', 0);
    const jobA = await api.createLabelJob({ name: 'job-alpha', classes: ['player'] }), jobB = await api.createLabelJob({ name: 'job-beta', classes: ['player'] });
    const addPair = async (jobId: string, prefix: string, shade: number, reviewTest: boolean) => {
      const added = await api.addLabelImages(jobId, [makeBmpFile(`${prefix}-test.bmp`, shade), makeBmpFile(`${prefix}-train.bmp`, shade + 80)], undefined, [
        { file: `${prefix}-test.bmp`, boxes: [{ class: 0, x1: 5, y1: 5, x2: 20, y2: 20 }], provenance: { clip: `${prefix}-test.mp4`, timestamp_ms: 1000, split_hint: 'test' } },
        { file: `${prefix}-train.bmp`, boxes: [{ class: 0, x1: 8, y1: 8, x2: 24, y2: 24 }], provenance: { clip: `${prefix}-train.mp4`, timestamp_ms: 1000, split_hint: 'train' } },
      ]);
      for (const im of added.added) if (reviewTest || im.provenance?.split_hint !== 'test') await api.reviewLabelImage(jobId, im.id, true);
    };
    await addPair(jobA.id, 'alpha', 20, true); await addPair(jobB.id, 'beta', 50, false);

    const jobSpy = vi.spyOn(api, 'labelJob'), prevSpy = vi.spyOn(api, 'previewLabelDataset'), target = openJob(api, jobA);
    await until(() => q('[data-split-preview]', target), 'job A preview');
    const [jBefore, pBefore] = [jobSpy.mock.calls.length, prevSpy.mock.calls.length];
    typeIn(q<HTMLInputElement>('input[id$="-ex-gap"]', target)!, 25);
    await until(() => prevSpy.mock.calls.length > pBefore, 'debounced preview'); expect(jobSpy.mock.calls.length).toBe(jBefore);
    click(expBtn(target)); await until(() => q('[data-exported-dataset]', target), 'job A exported');
    await enabledButton(target, 'button[data-open-finetune-confirm]', 'ft enabled');

    const jobSel = sel(target, 'job'); chooseOpt(jobSel, jobB.id);
    await until(() => q('[data-unreviewed-test-gate]', target), 'job B gate');
    expect([q('[data-exported-dataset]', target), openFtBtn(target).disabled]).toEqual([null, true]);
    chooseOpt(jobSel, jobA.id); await until(() => textOf(q('[data-exported-dataset]', target)).includes('job-alpha'), 'job A re-hydrated');

    const baseSel = sel(target, 'base-model'), [modelA, modelB] = [baseSel.options[0]!.value, baseSel.options[1]!.value];
    chooseOpt(baseSel, modelA);
    let currentRun: Run = { ...(await api.runs())[0]!, id: 'run_ft_ctx', name: 'job-alpha-ft', status: 'running', epoch: 1, epochs: 10, model_id: null };
    let emitStatus: ((ev: { status: Run['status']; error: string | null }) => void) | undefined;
    vi.spyOn(api, 'createRun').mockResolvedValueOnce(currentRun); vi.spyOn(api, 'run').mockImplementation(async () => currentRun);
    vi.spyOn(api, 'runEvents').mockImplementation((_id, h) => { emitStatus = h.status; return () => {}; });
    await confirmFt(target, 'dialog[open] [data-finetune-confirm-summary]');
    await until(() => q('[data-active-run]', target) && emitStatus, 'run active');
    chooseOpt(baseSel, modelB); chooseOpt(jobSel, jobB.id); await until(() => q('[data-unreviewed-test-gate]', target), 'switched to B');
    currentRun = { ...currentRun, status: 'completed', epoch: 10, model_id: 'm_fast_n_f16' }; emitStatus!({ status: 'completed', error: null });
    await until(() => textOf(q('[data-active-run]', target)).includes('Evaluate before vs after'), 'run done');
    click(btn(target, 'Evaluate before vs after')); await until(() => q('[data-step-panel="eval"]', target), 'Step 4');
    expect([sel(target, 'before').value, sel(target, 'after').value]).toEqual([modelA, 'm_fast_n_f16']);
  });

  it('renders clean unreviewed preview banner and guards Reset, hub.epoch isolation, legacy servers, and aborts', async () => {
    const api2 = new MockApi('normal', 0), warnJob = await api2.createLabelJob({ name: 'race-job', classes: ['player'] });
    const warnPrev: LabelSplitSummary = { strategy: 'temporal_blocks', reviewed_only: true, guard_gap_s: 15, dedup_dhash_distance: 6, total_images: 4, eligible_images: 2, train_images: 2, val_images: 0, test_images: 0, excluded_unreviewed: 2, excluded_unlabeled: 0, excluded_near_duplicates: 0, excluded_guard_gap: 0, warnings: ['2 reserved untouched test frame(s) are still unreviewed (excluded while reviewed_only=true).'] };
    vi.spyOn(api2, 'previewLabelDataset').mockResolvedValue(warnPrev);
    const tWarn = openJob(api2, warnJob);
    const txt = textOf(await until(() => q('[data-unreviewed-test-gate]', tWarn), 'preview warning'));
    expect([txt.includes('reserved untouched test frames are still unreviewed'), txt.includes('0 reserved untouched test')]).toEqual([true, false]);
    teardownRoute();

    stubDialogEnv();
    const api = new MockApi('normal', 0), job = await trainingJob(api, 'reset-job', ['player'], { file: 'r-train', clip: 'r', shade: 120 });
    const exportGate = deferred<Dataset>(); vi.spyOn(api, 'createLabelDataset').mockReturnValueOnce(exportGate.promise);
    const target = openJob(api, job); await until(() => q('[data-split-preview]', target), 'preview');
    click(expBtn(target)); click(await until(() => qBtn(target, 'data-reset-workflow'), 'Reset visible'));
    await until(() => q('[data-step-panel="footage"]', target), 'Step 1');
    exportGate.resolve((await api.datasets())[0]!); await new Promise((r) => setTimeout(r, 20)); flush();
    goTab(target, /3\. Review gate/); await until(() => q('[data-step-panel="finetune"]', target), 'Step 3 empty');
    expect(q('[data-exported-dataset]', target)).toBeNull();

    const realDs = await api.datasets(), origJob = await api.labelJob(job.id), runGate = deferred<Run>();
    vi.spyOn(api, 'labelJob').mockResolvedValue({ ...origJob, dataset_id: realDs[0]!.id } as LabelJob);
    vi.spyOn(api, 'createRun').mockReturnValueOnce(runGate.promise);
    const runEventsSpy = vi.spyOn(api, 'runEvents');
    chooseOpt(sel(target, 'job'), job.id); await enabledButton(target, 'button[data-open-finetune-confirm]', 'ft ready');
    await confirmFt(target); hub.epoch++; flush();
    runGate.resolve({ ...(await api.runs())[0]!, id: 'run_stale_epoch', status: 'running' });
    await new Promise((r) => setTimeout(r, 20)); flush();
    expect([q('[data-active-run]', target), runEventsSpy.mock.calls.length]).toEqual([null, 0]);
  });

  it('gates legacy servers', async () => {
    const legacyApi = new MockApi('normal', 0), baseSys = await legacyApi.system(), failSysApi = new MockApi('normal', 0);
    for (const [a, setup, msg] of [
      [legacyApi, () => vi.spyOn(legacyApi, 'system').mockResolvedValue({ ...baseSys, features: [LABEL_FEATURE] } as SystemInfo), 'Video active learning requires a newer FOLO server'],
      [failSysApi, () => vi.spyOn(failSysApi, 'system').mockRejectedValue(new Error('offline')), 'Could not confirm server video-labeling capabilities'],
    ] as const) {
      setup(); hub.features = null;
      const { target: t } = openRoute('/datasets/label/video', () => <VideoActiveLearning />, { api: a });
      await until(() => textOf(t).includes(msg), msg); expect(q('[data-step-panel="footage"]', t)).toBeNull(); teardownRoute();
    }
    vi.spyOn(legacyApi, 'system').mockResolvedValue({ ...baseSys, features: [LABEL_FEATURE] } as SystemInfo); hub.features = null;
    const bar = await openPlaygroundVideo(legacyApi, new File(['ftyp'], 'legacy.mp4', { type: 'video/mp4' }));
    await new Promise((r) => setTimeout(r, 20)); flush(); expect(q('button[data-video-action="review-frames"]', bar)).toBeNull();
  });

  it('aborts metadata/upload and preserves deep link on boot', async () => {

    vi.spyOn(URL, 'createObjectURL').mockReturnValue('blob:abort-meta'); const revoked = vi.spyOn(URL, 'revokeObjectURL').mockImplementation(() => {});
    stubHtmlVideoMetadata(18, 640, 360, { readyState: 0, fireLoaded: false, src: 'blob:abort-meta', stubCanvas: false });
    const ctrl = new AbortController(), pending = createHtmlVideoFrameSource(new File(['x'], 'slow.mp4', { type: 'video/mp4' }), 'slow.mp4', { signal: ctrl.signal });
    ctrl.abort(); await expect(pending).rejects.toMatchObject({ name: 'AbortError' }); expect(revoked).toHaveBeenCalledWith('blob:abort-meta');

    const apiUp = new MockApi('normal', 0), jobGate = deferred<LabelJob>(), addSpy = vi.spyOn(apiUp, 'addLabelImages'), upCtrl = new AbortController();
    vi.spyOn(apiUp, 'createLabelJob').mockReturnValueOnce(jobGate.promise);
    const upProm = uploadVideoSelectionToJob(apiUp, { jobName: 'aborted', classes: ['player'], selectedFrames: [makeSelectedFrame('f1', [{ class: 0, name: 'player', score: 0.6 }])], signal: upCtrl.signal });
    upCtrl.abort(); jobGate.resolve({ ...(await apiUp.labelJobs())[0]!, id: 'lb_orphan' });
    await expect(upProm).rejects.toMatchObject({ name: 'AbortError' }); expect(addSpy).not.toHaveBeenCalled();

    setupHub(new MockApi('normal', 0)); hub.mode = 'connecting'; router.go('/datasets/label/video?job=lb_51d0', { replace: true });
    const { target: tBoot } = mountView(() => <VideoActiveLearning />);
    hub.mode = 'mock'; hub.epoch++;
    await until(() => sel(tBoot, 'job')?.value === 'lb_51d0' && q('[data-split-preview]', tBoot), 'deep link preserved');
    hub.epoch++; await until(() => sel(tBoot, 'job')?.value === '__none__', 'server switch clears job');
  });

  it('enforces TOCTOU holdout guard, rejects stale refresh hydration, aborts in-flight eval on openRunEvaluation, and seeds compatible eval defaults on Reset', async () => {
    stubDialogEnv();
    const api = new MockApi('normal', 0), job = await trainingJob(api, 'toctou-job', ['bolt', 'nut'], { file: 'train0', clip: 't', shade: 80 });
    const target = await openRandomSplit(api, job), realPrev = api.previewLabelDataset.bind(api);
    let injected = false;
    vi.spyOn(api, 'previewLabelDataset').mockImplementation(async (jid, req, sig) => {
      const res = await realPrev(jid, req, sig);
      if (!injected && req.refuse_discarding_test_holdout) { injected = true; await addFrame(api, jid, 'race-test', 200, { clip: 'hold', split: 'test' }); }
      return res;
    });
    const createDsSpy = vi.spyOn(api, 'createLabelDataset'); click(expBtn(target));
    await until(() => createDsSpy.mock.calls.length === 1 && q('[data-random-holdout-warning]', target), 'TOCTOU caught');
    expect([createDsSpy.mock.calls[0]?.[1].refuse_discarding_test_holdout, q('[data-exported-dataset]', target)]).toEqual([true, null]);
    vi.restoreAllMocks(); teardownRoute();

    const api2 = new MockApi('normal', 0), [allDs, allModels] = await Promise.all([api2.datasets(), api2.models()]);
    const jobR = await trainingJob(api2, 'refresh-race', [...allDs[0]!.classes], { file: 'rr', clip: 'r', shade: 110 });
    const [oldDs, newDs] = ['old', 'new'].map((k) => ({ ...allDs[0]!, id: `ds_${k}_export`, name: `${k}-export-ds` })) as [Dataset, Dataset];
    const t2 = openJob(api2, jobR); await waitExportReady(t2, 'refresh-race loaded');
    const origJobR = await api2.labelJob(jobR.id);
    vi.spyOn(api2, 'dataset').mockImplementation(async (id) => (id === oldDs.id ? oldDs : newDs));
    const exportGate = deferred<Dataset>(), refreshGate = deferred<LabelJob>();
    const createRaceSpy = vi.spyOn(api2, 'createLabelDataset').mockReturnValueOnce(exportGate.promise);
    const jobRaceSpy = vi.spyOn(api2, 'labelJob'), imgsRaceSpy = vi.spyOn(api2, 'labelImages');
    click(expBtn(t2)); await until(() => createRaceSpy.mock.calls.length === 1, 'export in flight');
    jobRaceSpy.mockReturnValueOnce(refreshGate.promise); const jBefore = jobRaceSpy.mock.calls.length;
    click(btn(t2, 'Refresh')); await until(() => jobRaceSpy.mock.calls.length > jBefore, 'refresh paused');
    exportGate.resolve(newDs); await until(() => textOf(q('[data-exported-dataset]', t2)).includes('new-export-ds'), 'new export');
    const iBefore = imgsRaceSpy.mock.calls.length; refreshGate.resolve({ ...origJobR, dataset_id: oldDs.id });
    await until(() => imgsRaceSpy.mock.calls.length > iBefore && !expBtn(t2).disabled, 'stale refresh done');
    expect(textOf(q('[data-exported-dataset]', t2))).toContain('new-export-ds');
    teardownRoute();

    const apiOld = new MockApi('normal', 0), oldSys = await apiOld.system();
    vi.spyOn(apiOld, 'system').mockResolvedValue({ ...oldSys, features: [LABEL_FEATURE, 'label_provenance', 'label_video_splits'] } as SystemInfo);
    const oldJob = await trainingJob(apiOld, 'old-srv', ['bolt'], { file: 'o0', clip: 'o', shade: 60 }); hub.features = null;
    const tOld = openJob(apiOld, oldJob); await waitExportReady(tOld, 'temporal ready');
    click(btn(tOld, /^Random$/, '[role="radio"]'));
    expect([textOf(await until(() => q('[data-random-holdout-warning]', tOld), 'consent needed')).includes('label_random_holdout_guard'), expBtn(tOld).disabled]).toEqual([true, true]);
    teardownRoute();

    const apiEval = new MockApi('normal', 0), jobE = await trainingJob(apiEval, 'eval-abort', [...allDs[0]!.classes], { file: 'ea', clip: 'e', shade: 110 });
    const tEval = openJob(apiEval, jobE); await waitExportReady(tEval, 'eval-abort ready');
    click(expBtn(tEval)); await until(() => q('[data-exported-dataset]', tEval), 'exported');
    await mockCompletedRun(apiEval, { id: 'run_eval_abort', name: 'run-abort-ft', epoch: 5, epochs: 5, model_id: allModels[0]!.id });
    await confirmFt(tEval); await until(() => textOf(q('[data-active-run]', tEval)).includes('Evaluate before vs after'), 'run done');
    const valGate = deferred<ValReport>(); let capturedSig: AbortSignal | undefined;
    vi.spyOn(apiEval as Api, 'valModel').mockImplementationOnce((_req, sig) => { capturedSig = sig; sig?.addEventListener('abort', () => valGate.reject(new DOMException('Aborted', 'AbortError')), { once: true }); return valGate.promise; });
    goTab(tEval, /4\. Before \/ after eval/); click(await enabledButton(tEval, 'button[data-run-eval]', 'eval ready'));
    await until(() => capturedSig !== undefined, 'eval in flight');
    goTab(tEval, /3\. Review gate/); click(btn(tEval, 'Evaluate before vs after'));
    await until(() => q('[data-step-panel="eval"]', tEval), 'Step 4');
    expect([capturedSig?.aborted, q('[data-eval-report]', tEval)]).toEqual([true, null]);
    teardownRoute();

    const api3 = new MockApi('normal', 0);
    const dsB: Dataset = { ...(await api3.datasets())[0]!, id: 'ds_cls_b', name: 'court-b', classes: ['player', 'ball'] };
    const mA: Model = { ...(await api3.models())[0]!, id: 'm_cls_a', name: 'cat-model', classes: ['cat'] };
    const mB: Model = { ...(await api3.models())[1]!, id: 'm_cls_b', name: 'court-model', classes: ['player', 'ball'] };
    vi.spyOn(api3, 'datasets').mockResolvedValue([dsB]); vi.spyOn(api3, 'models').mockResolvedValue([mA, mB]);
    const { target: t3 } = openRoute('/datasets/label/video', () => <VideoActiveLearning />, { api: api3 });
    await until(() => sel(t3, 'primary')?.options.length === 2, '2 models');
    click(qBtn(t3, 'data-load-demo="three-clip"')); click(await until(() => qBtn(t3, 'data-reset-workflow'), 'Reset'));
    goTab(t3, /4\. Before \/ after eval/);
    expect([sel(t3, 'ds').value, sel(t3, 'before').value, (await until(() => qBtn(t3, 'data-run-eval'), 'eval btn')).disabled]).toEqual(['ds_cls_b', 'm_cls_b', false]);
  });

  it('recovers partial UploadIncomplete uploads, retries run watch after errors, preserves active Step 4 eval on completion, and guards stale upload errors', async () => {
    stubDialogEnv();
    const api1 = new MockApi('normal', 0), t1 = await openUploadQueue(api1);
    const createJobSpy = vi.spyOn(api1, 'createLabelJob'), realAdd = api1.addLabelImages.bind(api1);
    let addCall = 0, sentBeforeFail = 0, expectedRem = 0;
    const addSpy = vi.spyOn(api1, 'addLabelImages').mockImplementation(async (jobId, files, onp, meta, sig) => {
      if (++addCall === 1) { sentBeforeFail = Math.max(1, Math.min(files.length - 1, Math.ceil(files.length / 2))); expectedRem = files.length - sentBeforeFail; throw new UploadIncomplete(await realAdd(jobId, files.slice(0, sentBeforeFail), onp, meta?.slice(0, sentBeforeFail), sig), expectedRem, new Error('chunk 2 timeout')); }
      if (addCall === 2) throw new Error('still offline');
      return realAdd(jobId, files, onp, meta, sig);
    });
    click(qBtn(t1, 'data-upload-labeling'));
    const pTxt = textOf(await until(() => q('[data-upload-partial]', t1), 'partial banner'));
    expect([pTxt.includes('chunk 2 timeout'), qBtn(t1, 'data-upload-labeling').disabled, createJobSpy.mock.calls.length]).toEqual([true, true, 1]);
    click(qBtn(t1, 'data-resume-upload')); await until(() => textOf(q('[data-upload-partial]', t1)).includes('still offline'), 'retry err');
    click(qBtn(t1, 'data-resume-upload'));
    const ok = await until(() => q('[data-upload-success]', t1), 'merged success');
    expect([q('[data-upload-partial]', t1), createJobSpy.mock.calls.length, addSpy.mock.calls[2]?.[1].length, textOf(ok).includes(`${sentBeforeFail + expectedRem} frames added`)]).toEqual([null, 1, expectedRem, true]);
  });

  it('retries run watch after errors, preserves active Step 4 eval on completion, and guards stale upload errors', async () => {
    stubDialogEnv();

    const api2 = new MockApi('normal', 0), [dsList, mList] = await Promise.all([api2.datasets(), api2.models()]);
    const [dsTrain, dsOther] = ([['ds_ft_target', 'ft-target-ds'], ['ds_other_eval', 'other-eval-ds']] as const).map(([id, name]) => ({ ...dsList[0]!, id, name, classes: ['bolt', 'nut'], splits: { train: 10, val: 4, test: 4 } })) as [Dataset, Dataset];
    const [mBase, mTrained, mOtherA, mOtherB] = ([[0, 'm_base_ft', 'base-ft', 640], [1, 'm_after_ft', 'after-ft', 640], [0, 'm_other_a', 'other-a', 320], [1, 'm_other_b', 'other-b', 320]] as const).map(([i, id, name, imgsz]) => ({ ...mList[i]!, id, name, classes: ['bolt', 'nut'], imgsz })) as [Model, Model, Model, Model];
    vi.spyOn(api2, 'datasets').mockResolvedValue([dsTrain, dsOther]); vi.spyOn(api2, 'dataset').mockImplementation(async (id) => (id === dsOther.id ? dsOther : dsTrain));
    vi.spyOn(api2, 'models').mockResolvedValue([mBase, mTrained, mOtherA, mOtherB]); vi.spyOn(api2, 'model').mockImplementation(async (id) => ([mBase, mTrained, mOtherA, mOtherB].find((m) => m.id === id) ?? mBase));
    const job2 = await trainingJob(api2, 'watch-retry', ['bolt', 'nut'], { file: 'w0', clip: 'w', shade: 95 });
    vi.spyOn(api2, 'createLabelDataset').mockResolvedValueOnce(dsTrain);
    const runningRun: Run = { ...(await api2.runs())[0]!, id: 'run_retry_watch', name: 'retry-watch-ft', status: 'running', epoch: 2, epochs: 10, model_id: null };
    const completedRun: Run = { ...runningRun, status: 'completed', epoch: 10, model_id: mTrained.id };
    let runH: { epoch?: (e: unknown) => void; status?: (s: { status: Run['status'] }) => void } | null = null, polls = 0, done = false;
    vi.spyOn(api2, 'createRun').mockResolvedValueOnce(runningRun); vi.spyOn(api2, 'runEvents').mockImplementation((_id, h) => { runH = h as typeof runH; return () => {}; });
    vi.spyOn(api2, 'run').mockImplementation(async () => { if (++polls === 2) throw new Error('progress read failed'); return done ? completedRun : runningRun; });

    const t2 = openJob(api2, job2); await waitExportReady(t2, 'job2 ready'); click(expBtn(t2)); await until(() => q('[data-exported-dataset]', t2), 'exported');
    await confirmFt(t2); await until(() => q('[data-active-run]', t2) && polls === 1 && runH !== null, 'watching');
    runH!.epoch?.({});
    click(await until(() => { const b = q('[data-active-run]', t2); return b && textOf(b).includes('Lost live run updates') ? btn(b, /Retry/i) : null; }, 'retry button'));
    await until(() => !textOf(q('[data-active-run]', t2)).includes('Lost live run updates') && polls >= 3, 'resumed');

    const v1 = deferred<ValReport>(), v2 = deferred<ValReport>(); let vCalls = 0;
    vi.spyOn(api2, 'valModel').mockImplementation(() => (++vCalls === 1 ? v1.promise : v2.promise));
    goTab(t2, /4\. Before \/ after eval/); chooseOpt(sel(t2, 'ds'), dsOther.id); chooseOpt(sel(t2, 'before'), mOtherA.id); chooseOpt(sel(t2, 'after'), mOtherB.id);
    click(qBtn(t2, 'data-run-eval')); await until(() => vCalls === 1, 'eval in flight');
    done = true; runH!.status?.({ status: 'completed' }); await until(() => polls >= 4, 'bg done'); flush();
    expect(evalVals(t2)).toEqual([dsOther.id, mOtherA.id, mOtherB.id]);
    const mkRep = (model_id: string, m: number) => makeValReport({ model_id, dataset_id: dsOther.id, split: 'test', imgsz: 320 }, [{ class: 0, map50: m, map50_95: m, precision: m, recall: m, truths: 4 }], 4, { datasetName: dsOther.name, revision: 'rev_other' });
    v1.resolve(mkRep(mOtherA.id, 0.55)); await until(() => vCalls === 2, 'val 2'); v2.resolve(mkRep(mOtherB.id, 0.65));
    await until(() => q('[data-eval-report]', t2), 'report');
    goTab(t2, /3\. Review gate/); click(await until(() => { const b = q('[data-active-run]', t2); return b && textOf(b).includes('Evaluate before vs after') ? btn(b, /Evaluate before vs after/i) : null; }, 'eval after'));
    await until(() => q('[data-step-panel="eval"]', t2), 'Step 4'); expect([...evalVals(t2), q('[data-eval-report]', t2)]).toEqual([dsTrain.id, mBase.id, mTrained.id, null]);
  });

  it('guards partial test-holdout conflicts and stale upload errors across rescan', async () => {
    const api3 = new MockApi('normal', 0), t3 = await openUploadQueue(api3);
    const conflictJob = await api3.createLabelJob({ name: 'conflict-partial', classes: ['bolt', 'nut', 'washer', 'screw'] });
    vi.spyOn(api3, 'addLabelImages').mockImplementationOnce(async (_j, files) => { throw new UploadIncomplete({ job: conflictJob, added: [], skipped: [{ file: files[0]!.name, reason: 'duplicate' }] }, Math.max(1, files.length - 1), new Error('chunk 2 dropped')); });
    click(qBtn(t3, 'data-upload-labeling'));
    expect([textOf(await until(() => q('[data-test-upload-conflict]', t3), 'conflict')).includes('Reserved test holdout conflict during partial upload'), q('[data-upload-partial]', t3)]).toEqual([true, null]);

    const staleGate = deferred<never>(); let staleFiles: File[] = [], staleSig: AbortSignal | undefined;
    vi.spyOn(api3, 'addLabelImages').mockImplementationOnce((_j, f, _p, _m, sig) => { staleFiles = f; staleSig = sig; return staleGate.promise; });
    click(qBtn(t3, 'data-upload-labeling')); await until(() => staleFiles.length > 0, 'in flight');
    goTab(t3, /1\. Footage & scan/); click(await until(() => qBtn(t3, 'data-start-scan'), 'rescan'));
    await until(() => q('[data-step-panel="queue"]', t3), 'rescanned'); expect(staleSig?.aborted).toBe(true);
    staleGate.reject(new UploadIncomplete({ job: conflictJob, added: [], skipped: [] }, Math.max(1, staleFiles.length - 1), new Error('late stale chunk error')));
    await flushMicro(); expect([q('[data-upload-partial]', t3), textOf(t3).includes('late stale chunk error')]).toEqual([null, false]);
  });
});
