// @vitest-environment happy-dom
// End-to-end Vitest UI tests for Active learning from video (#/datasets/label/video), LabelJobs entry, and Playground handoff.
import { readFileSync } from 'node:fs';
import { resolve } from 'node:path';
import { afterEach, describe, expect, it, vi } from 'vitest';
import { hub, type Api } from '$lib/api/index';
import { MockApi } from '$lib/api/mock';
import type { Prediction, Run, Split } from '$lib/api/types';
import { parse, router, section } from '$lib/router';
import { backPath } from '$lib/shell/shortcuts';
import LabelJobs from '../LabelJobs';
import Playground from '../Playground';
import { openPlaygroundVideo, selectFiles, videoPrediction } from '../playground/testHelpers';
import { btn, chooseOpt, click, deferred, enabledButton, openRoute, q, qa, stubDialogEnv, teardownRoute, textOf, typeIn, until } from '../routeTestHarness.testing';
import VideoActiveLearning from '../VideoActiveLearning';
import { clearPendingVideoHandoff, consumePendingVideoHandoff, setPendingVideoHandoff } from './handoffStore';
import { formatTimestampMs } from './helpers';
import { makeBmpFile, makeValReport, stubHtmlVideoMetadata } from './testHelpers';

afterEach(() => { clearPendingVideoHandoff(); teardownRoute(); });

describe('Video active learning: routing, LabelJobs link, and Playground handoff', () => {
  it('routes #/datasets/label/video to label-video (not label-job), links from LabelJobs, and hands off video + model from Playground', async () => {
    expect(parse('#/datasets/label/video')).toMatchObject({ name: 'label-video', path: '/datasets/label/video', params: {} });
    expect([parse('#/datasets/label/video?job=lb_51d0').query.get('job'), section('label-video'), backPath({ name: 'label-video' })])
      .toEqual(['lb_51d0', 'label-jobs', '/datasets/label']);
    expect(parse('#/datasets/label/lb_51d0')).toMatchObject({ name: 'label-job', params: { id: 'lb_51d0' } });

    const { target: ljTarget } = openRoute('/datasets/label', () => <LabelJobs />, { api: 'normal' });
    expect(textOf(await until(() => q<HTMLAnchorElement>('a[href="#/datasets/label/video"]', ljTarget), 'From video link'))).toBe('From video');

    const sampleClip = new File(['ftyp'], 'match-clip.mp4', { type: 'video/mp4' });
    setPendingVideoHandoff({ file: sampleClip, modelId: 'm_hard_s' });
    hub.epoch++;
    expect(consumePendingVideoHandoff()).toBeNull();

    const goSpy = vi.spyOn(router, 'go').mockImplementation(() => {}), pgApi = new MockApi('normal', 0);
    const bar = await openPlaygroundVideo(() => <Playground />, pgApi, sampleClip, '/playground?model=m_hard_s');
    const reviewBtn = await enabledButton(bar, 'button[data-video-action="review-frames"]', 'Find review frames enabled');
    expect(textOf(reviewBtn)).toBe('Find review frames');
    click(reviewBtn);
    expect(goSpy).toHaveBeenCalledWith('/datasets/label/video');
    goSpy.mockRestore();

    stubHtmlVideoMetadata(8, 320, 180);
    const { target: vidTarget } = openRoute('/datasets/label/video', () => <VideoActiveLearning />, { api: pgApi });
    expect(textOf(await until(() => q('[data-handoff-banner]', vidTarget), 'handoff banner'))).toContain('match-clip.mp4');
    await until(() => q('tr[data-clip-row="match-clip.mp4"]', vidTarget), 'handed-off clip row');
    const primarySel = await until(() => {
      const sel = q<HTMLSelectElement>('select[id$="-primary"]', vidTarget);
      return sel && sel.options.length > 0 ? sel : null;
    }, 'primary model selector');
    expect(primarySel.value).toBe('m_hard_s');
  });

  it('keeps Step 1 dropzone actions, Step 2 cards/banners, and workflow tabs within narrow 320px phone widths', () => {
    const api = new MockApi('normal', 0);
    const { target } = openRoute('/datasets/label/video', () => <VideoActiveLearning />, { api });
    const actions = q<HTMLElement>('.drop-zone .vf .center .actions', target)!;
    expect(actions).not.toBeNull();
    expect(qa('button', actions).map((b) => textOf(b))).toEqual([
      'Choose video clips',
      'Load 3-clip synthetic demo',
      'Load 30-min looped stress fixture',
    ]);

    const readCss = (rel: string) => readFileSync(resolve(process.cwd(), rel), 'utf8');
    const footageCss = readCss('src/routes/video/FootagePanel.tsx');
    expect(footageCss).toMatch(/\.drop-zone :global\(\.actions \.btn\)\s*\{[^}]*max-width: 100%;[^}]*height: auto;[^}]*min-height: var\(--h\);[^}]*white-space: normal;/);
    expect(footageCss).toMatch(/\.drop-zone :global\(\.actions \.btn svg\)\s*\{[^}]*flex-shrink: 0;/);
    expect(footageCss).toMatch(/\.drop-zone :global\(\.actions \.btn \.label\)\s*\{[^}]*min-width: 0;/);
    expect(footageCss).toMatch(/@media \(max-width: 767px\)\s*\{\s*\.drop-zone\s*\{\s*--vf-pad:/);

    const controlsCss = readCss('src/routes/video/Controls.tsx');
    expect(controlsCss).toMatch(/\.b-actions :global\(\.btn\)\s*\{[^}]*max-width: 100%;[^}]*height: auto;[^}]*min-height: var\(--h\);[^}]*white-space: normal;/);
    expect(controlsCss).toMatch(/\.b-actions :global\(\.btn svg\)\s*\{[^}]*flex-shrink: 0;/);
    expect(controlsCss).toMatch(/\.b-actions :global\(\.btn \.label\)\s*\{[^}]*min-width: 0;/);
    expect(controlsCss).toMatch(/\.b-body :global\(\.ui-meta > span\)\s*\{[^}]*max-width: 100%;[^}]*white-space: normal;[^}]*overflow-wrap: anywhere;/);

    const queueCss = readCss('src/routes/video/ReviewQueuePanel.tsx');
    expect(queueCss).toContain('minmax(min(256px, 100%), 1fr)');

    const evalCss = readCss('src/routes/video/BeforeAfterPanel.tsx');
    expect(evalCss).toMatch(/\.eval-wrap, \.report-wrap, \.stack\s*\{[^}]*min-width: 0;/);
    expect(evalCss).toMatch(/\.effective-settings\s*\{[^}]*min-width: 0;/);
    expect(evalCss).toMatch(/\.effective-settings :global\(\.ui-meta\) > span\s*\{[^}]*max-width: 100%;[^}]*white-space: normal;[^}]*overflow-wrap: anywhere;/);

    const workflowCss = readCss('src/routes/VideoActiveLearning.tsx');
    expect(workflowCss).toMatch(/\.workflow :global\(\.tabs button\)\s*\{[^}]*max-width: 100%;[^}]*min-width: 0;/);
    expect(workflowCss).toMatch(/\.workflow :global\(\.tabs \.meta\)\s*\{[^}]*overflow: hidden;[^}]*text-overflow: ellipsis;/);
  });
});

describe('Video active learning: multi-clip scan, cancellation, filtering, and upload conflict handling', () => {
  it('supports duplicate clip disambiguation, demo warnings, live scan progress, and real cancellation', async () => {
    let callIdx = 0;
    const api = new MockApi('normal', 0), holdCall = deferred<Prediction>();
    let abortedSignal: AbortSignal | undefined;
    vi.spyOn(api as Api, 'predict').mockImplementation(async (_input, opts, sig) => {
      if (++callIdx === 3) {
        abortedSignal = sig;
        sig?.addEventListener('abort', () => holdCall.reject(new DOMException('Aborted', 'AbortError')), { once: true });
        return holdCall.promise;
      }
      return videoPrediction(opts.model_id, [{ class: 0, name: 'bolt', score: 0.9, x1: 180, y1: 160, x2: 240, y2: 230 }]);
    });

    const { target } = openRoute('/datasets/label/video', () => <VideoActiveLearning />, { api });
    await until(() => q<HTMLSelectElement>('select[id$="-primary"]', target)?.options.length, 'models loaded');

    stubHtmlVideoMetadata(12, 640, 360);
    selectFiles(q<HTMLInputElement>('input[data-video-file-input]', target)!, [
      new File(['a'], 'court.mp4', { type: 'video/mp4' }), new File(['b'], 'court.mp4', { type: 'video/mp4' }),
    ]);
    await until(() => q('tr[data-clip-row="court.mp4"]', target) && q('tr[data-clip-row="court-2.mp4"]', target), 'disambiguated duplicate clips');
    const roleSel = q<HTMLSelectElement>('tr[data-clip-row="court-2.mp4"] select', target)!;
    chooseOpt(roleSel, 'test'); expect(roleSel.value).toBe('test');
    click(q<HTMLButtonElement>('tr[data-clip-row="court-2.mp4"] button[aria-label="Remove court-2.mp4"]', target)!);
    expect(q('tr[data-clip-row="court-2.mp4"]', target)).toBeNull();

    click(q<HTMLButtonElement>('button[data-load-demo="looped-stress"]', target)!);
    expect(textOf(q('[data-synthetic-warning]', target))).toContain('Never use looped repeats to claim real accuracy improvement');

    click(q<HTMLButtonElement>('button[data-load-demo="three-clip"]', target)!);
    expect(qa('tr[data-clip-row]', target)).toHaveLength(3);
    typeIn(q<HTMLInputElement>('input[id$="-budget"]', target)!, 8);
    typeIn(q<HTMLInputElement>('input[id$="-max-samples"]', target)!, 60);

    click(q<HTMLButtonElement>('button[data-start-scan]', target)!);
    await until(() => abortedSignal && q('[data-scan-progress]', target), 'live scan progress paused mid-scan');
    expect(textOf(q('[data-scan-progress]', target))).toContain('samples');
    click(q<HTMLButtonElement>('button[data-cancel-scan]', target)!);
    await until(() => q('[data-scan-cancelled]', target), 'scan cancelled banner');
    expect([abortedSignal?.aborted, Boolean(q('[data-step-panel="footage"]', target))]).toEqual([true, true]);
  });

  it('runs multi-clip triage with empty-frame badge & filters, upload conflict banner, and object URL cleanup', async () => {
    let seq = 0;
    const created = vi.spyOn(URL, 'createObjectURL').mockImplementation(() => `blob:video-test/${++seq}`);
    const revoked = vi.spyOn(URL, 'revokeObjectURL').mockImplementation(() => {});
    const api = new MockApi('normal', 0);
    const { target, unmount } = openRoute('/datasets/label/video', () => <VideoActiveLearning />, { api });
    await until(() => q<HTMLSelectElement>('select[id$="-primary"]', target)?.options.length, 'models loaded');

    click(q<HTMLButtonElement>('button[data-load-demo="three-clip"]', target)!);
    typeIn(q<HTMLInputElement>('input[id$="-budget"]', target)!, 8);
    typeIn(q<HTMLInputElement>('input[id$="-max-samples"]', target)!, 60);

    const compareSel = q<HTMLSelectElement>('select[id$="-compare"]', target)!;
    const altModelId = [...compareSel.options].find((o) => o.value !== '__none__')!.value;
    chooseOpt(compareSel, altModelId); expect(compareSel.value).toBe(altModelId);

    const perModelCall = new Map<string, number>();
    vi.spyOn(api as Api, 'predict').mockImplementation(async (_input, opts) => {
      const n = (perModelCall.get(opts.model_id) ?? 0) + 1; perModelCall.set(opts.model_id, n);
      const isCompare = opts.model_id === altModelId;
      if (!isCompare && n === 4) return videoPrediction(opts.model_id, []);
      const boxes = [{ class: 0, name: 'bolt', score: isCompare ? 0.91 : n === 6 ? 0.33 : 0.92, x1: 220 + n * 4, y1: 180, x2: 270 + n * 4, y2: 240 }];
      if (isCompare && n === 15) boxes.push({ class: 1, name: 'nut', score: 0.89, x1: 420, y1: 190, x2: 470, y2: 240 });
      return videoPrediction(opts.model_id, boxes);
    });

    click(q<HTMLButtonElement>('button[data-start-scan]', target)!);
    await until(() => q('[data-step-panel="queue"]', target), 'Step 2 Review queue');
    const holdoutN = () => qa('[data-holdout-section] [data-frame-card]', target).length;
    const hardN = () => qa('[data-hard-section] [data-frame-card]', target).length;
    expect([
      (perModelCall.get(altModelId) ?? 0) > 0, holdoutN() > 0, hardN() > 0,
      textOf(q('[data-hard-section]', target)).includes('0 boxes (empty)'), created.mock.calls.length > 0,
    ]).toEqual([true, true, true, true, true]);

    click(btn(target, /^Empty frame/, '[role="radio"]'));
    expect([holdoutN(), hardN() >= 1, textOf(q('[data-hard-section]', target)).includes('0 boxes (empty)')]).toEqual([0, true, true]);
    click(btn(target, /^Uncertain/, '[role="radio"]')); expect(hardN()).toBeGreaterThanOrEqual(1);
    click(btn(target, /^Disagreement/, '[role="radio"]')); expect(hardN()).toBeGreaterThanOrEqual(1);

    click(btn(target, /^All/, '[role="radio"]'));
    const splitGroup = q<HTMLElement>('[role="radiogroup"][aria-label="Filter by split"]', target)!;
    expect(splitGroup.classList.contains('wrap')).toBe(true);
    click(btn(target, /^Test/, '[role="radiogroup"][aria-label="Filter by split"] [role="radio"]'));
    expect([holdoutN() > 0, hardN()]).toEqual([true, 0]);
    click(btn(target, /^All$/, '[role="radiogroup"][aria-label="Filter by split"] [role="radio"]'));

    const clipSel = q<HTMLSelectElement>('select[aria-label="Filter by source clip"]', target)!;
    chooseOpt(clipSel, 'court-demo-test.mp4'); expect([holdoutN() > 0, hardN()]).toEqual([true, 0]);
    chooseOpt(clipSel, ''); expect(hardN()).toBeGreaterThan(0);
    expect([formatTimestampMs(9993), formatTimestampMs(59993), formatTimestampMs(3599990)]).toEqual(['00:10.0', '01:00.0', '1:00:00.0']);

    const realAdd = api.addLabelImages.bind(api);
    const conflictSpy = vi.spyOn(api, 'addLabelImages').mockImplementationOnce(async (jobId, files) => ({
      added: [], skipped: [{ file: files[0]!.name, reason: 'duplicate of existing image in job' }], job: await api.labelJob(jobId),
    }));
    typeIn(q<HTMLInputElement>('input[id$="-job-name"]', target)!, 'court-conflict-test');
    click(q<HTMLButtonElement>('button[data-upload-labeling]', target)!);
    const conflictBanner = await until(() => q('[data-test-upload-conflict]', target), 'ReservedTestUploadConflictError banner');
    expect([textOf(conflictBanner).includes('Reserved test holdout upload conflict'), textOf(conflictBanner).includes('Existing reviewed labels were not modified'), q('[data-upload-success]', target)])
      .toEqual([true, true, null]);
    conflictSpy.mockRestore();

    const uploadOrderSpy = vi.spyOn(api, 'addLabelImages').mockImplementation((jobId, files, prog, meta) => realAdd(jobId, files, prog, meta));
    typeIn(q<HTMLInputElement>('input[id$="-job-name"]', target)!, 'court-clean-job');
    click(q<HTMLButtonElement>('button[data-upload-labeling]', target)!);
    const outcome = await until(() => q('[data-upload-success]', target) ?? q('[data-test-upload-conflict]', target) ?? q('[data-step-panel="queue"] [role="alert"]', target), 'upload outcome');
    expect(outcome.hasAttribute('data-upload-success'), `unexpected upload outcome: ${textOf(outcome)}`).toBe(true);
    expect(uploadOrderSpy.mock.calls[0]?.[3]?.[0]?.provenance?.split_hint).toBe('test');
    expect(q<HTMLAnchorElement>('[data-open-labeling-job]', outcome)?.getAttribute('href')).toMatch(/^#\/datasets\/label\/lb_/);

    const createdBeforeUnmount = [...created.mock.results];
    unmount();
    for (const { value } of createdBeforeUnmount) expect(revoked).toHaveBeenCalledWith(value);
  });
});

describe('Video active learning: Step 3 review gate, split preview, and explicit fine-tune confirmation', () => {
  it('blocks export while reserved test frames are unreviewed, unblocks after review, and requires explicit dialog confirmation before createRun', async () => {
    stubDialogEnv();
    const api = new MockApi('normal', 0);
    const job = await api.createLabelJob({ name: 'gate-job', classes: ['player'] });
    const mkFrame = (split: Split, index: 0 | 1, shade: number, [x1, y1, x2, y2]: [number, number, number, number]) => {
      const file = makeBmpFile(`clip-${split}-${index}.bmp`, shade, 30);
      return { file, meta: { file: file.name, boxes: [{ class: 0, x1, y1, x2, y2 }], provenance: { clip: `${split}.mp4`, timestamp_ms: index === 0 ? 1000 : 4000, split_hint: split } } };
    };
    const frames = [
      mkFrame('test', 0, 10, [5, 5, 20, 20]), mkFrame('test', 1, 45, [10, 5, 25, 20]),
      mkFrame('val', 0, 90, [5, 10, 22, 25]), mkFrame('val', 1, 135, [12, 10, 28, 25]),
      mkFrame('train', 0, 180, [8, 8, 24, 24]), mkFrame('train', 1, 225, [16, 8, 32, 24]),
    ];
    const uploaded = await api.addLabelImages(job.id, frames.map((f) => f.file), undefined, frames.map((f) => f.meta));
    for (const im of uploaded.added) if (im.provenance?.split_hint !== 'test') await api.reviewLabelImage(job.id, im.id, true);

    const createDatasetSpy = vi.spyOn(api, 'createLabelDataset'), createRunSpy = vi.spyOn(api, 'createRun');
    const { target } = openRoute(`/datasets/label/video?job=${job.id}`, () => <VideoActiveLearning />, { api });
    const gateBanner = await until(() => q('[data-unreviewed-test-gate]', target), 'unreviewed test gate banner');
    const exportBtn = q<HTMLButtonElement>('button[data-export-dataset]', target)!;
    expect([textOf(gateBanner).includes('2 reserved untouched test frames'), Boolean(q(`a[href="#/datasets/label/${job.id}?from=video"]`, target)), exportBtn.disabled, createDatasetSpy.mock.calls.length])
      .toEqual([true, true, true, 0]);

    click(btn(target, /^Random$/, '[role="radio"]'));
    expect(textOf(await until(() => q('[data-random-holdout-warning]', target), 'random holdout warning'))).toContain('Random split discards the untouched test holdout');
    expect(exportBtn.disabled).toBe(true);
    click(q<HTMLInputElement>('input[id$="-discard-holdout"]', target)!);
    await until(() => !exportBtn.disabled, 'explicit holdout retirement enables random export');
    click(btn(target, /Temporal blocks/, '[role="radio"]'));
    await until(() => !!q('[data-unreviewed-test-gate]', target) && exportBtn.disabled, 'temporal strategy restores holdout gate');

    for (const im of uploaded.added) if (im.provenance?.split_hint === 'test') await api.reviewLabelImage(job.id, im.id, true);
    click(btn(target, 'Refresh'));
    await until(() => q('[data-review-gate-ready]', target), 'review gate ready');
    const preview = await until(() => q('[data-split-preview]', target), 'live split preview');
    expect([textOf(preview).includes('train.mp4'), textOf(preview).includes('test.mp4'), exportBtn.disabled]).toEqual([true, true, false]);

    click(exportBtn);
    await until(() => q('[data-exported-dataset]', target), 'exported dataset banner');
    expect(createDatasetSpy).toHaveBeenCalledTimes(1);

    const openConfirmBtn = await enabledButton(target, 'button[data-open-finetune-confirm]', 'Review & start fine-tune button');
    click(openConfirmBtn);
    expect(textOf(await until(() => q('dialog[open] [data-finetune-confirm-summary]', target), 'confirmation dialog'))).toContain('untouched test');
    expect(createRunSpy).not.toHaveBeenCalled();
    click(q<HTMLButtonElement>('button[data-cancel-finetune]', target)!);
    expect([q('dialog[open]', target), createRunSpy.mock.calls.length]).toEqual([null, 0]);

    const fakeRun: Run = { ...(await api.runs())[0]!, id: 'run_ft_1', name: 'gate-job-ft', status: 'completed', epoch: 20, epochs: 20, model_id: 'm_fast_n', best: { epoch: 18, map50_95: 0.72 } };
    createRunSpy.mockResolvedValueOnce(fakeRun);
    vi.spyOn(api, 'run').mockResolvedValue(fakeRun);
    vi.spyOn(api, 'runEvents').mockReturnValue(() => {});

    click(openConfirmBtn);
    await until(() => q('dialog[open]', target), 'confirmation dialog reopened');
    click(q<HTMLButtonElement>('button[data-confirm-finetune]', target)!);
    await until(() => q('[data-active-run]', target), 'active run tracker');
    expect([createRunSpy.mock.calls.length, Boolean(createRunSpy.mock.calls[0]?.[0].weights), Boolean(q('[data-active-run] a[href="#/runs/run_ft_1"]', target))])
      .toEqual([1, true, true]);
  });
});

describe('Video active learning: Step 4 honest matched-settings before/after evaluation', () => {
  it('renders untouched_test improvement, honest regression, checkpoint_val disclosure, and unmatched setting alerts', async () => {
    const api = new MockApi('normal', 0), [allDatasets, allModels] = await Promise.all([api.datasets(), api.models()]);
    const dsWithTest = { ...allDatasets[0]!, id: 'ds_test_ok', name: 'court-with-test', classes: ['player', 'ball'], splits: { train: 20, val: 6, test: 8 } };
    const dsNoTest = { ...allDatasets[0]!, id: 'ds_val_only', name: 'court-val-only', classes: ['player', 'ball'], splits: { train: 20, val: 6, test: 0 } };
    const mBefore = { ...allModels[0]!, id: 'm_court_base', name: 'court-base', classes: ['player', 'ball'] };
    const mAfter = { ...allModels[1]!, id: 'm_court_ft', name: 'court-ft', classes: ['player', 'ball'] };

    vi.spyOn(api, 'datasets').mockResolvedValue([dsWithTest, dsNoTest]);
    vi.spyOn(api, 'dataset').mockImplementation(async (id) => (id === dsNoTest.id ? dsNoTest : dsWithTest));
    vi.spyOn(api, 'models').mockResolvedValue([mBefore, mAfter]);
    vi.spyOn(api, 'model').mockImplementation(async (id) => (id === mAfter.id ? mAfter : mBefore));

    const pair = (a: [number, number, number, number, number], b: [number, number, number, number, number]) => [
      { class: 0, map50: a[0], map50_95: a[1], precision: a[2], recall: a[3], truths: a[4] },
      { class: 1, map50: b[0], map50_95: b[1], precision: b[2], recall: b[3], truths: b[4] },
    ];
    const scores = {
      improved: { before: pair([0.80, 0.60, 0.81, 0.76, 12], [0.70, 0.50, 0.74, 0.68, 8]), after: pair([0.90, 0.72, 0.88, 0.85, 12], [0.80, 0.62, 0.82, 0.78, 8]) },
      regressed: { before: pair([0.82, 0.64, 0.83, 0.78, 12], [0.75, 0.58, 0.79, 0.71, 8]), after: pair([0.72, 0.50, 0.70, 0.68, 12], [0.55, 0.35, 0.60, 0.52, 8]) },
      val_only: { before: pair([0.80, 0.61, 0.80, 0.75, 10], [0.70, 0.51, 0.72, 0.67, 6]), after: pair([0.88, 0.70, 0.86, 0.84, 10], [0.78, 0.60, 0.80, 0.76, 6]) },
    };
    let mode: keyof typeof scores | 'unmatched' = 'improved', valCall = 0;
    const valSpy = vi.spyOn(api, 'valModel').mockImplementation(async (req) => {
      const isAfter = ++valCall % 2 === 0;
      return mode !== 'unmatched'
        ? makeValReport(req, scores[mode][isAfter ? 'after' : 'before'], mode === 'val_only' ? 6 : 8)
        : makeValReport(req, pair([0.85, 0.68, 0.85, 0.82, isAfter ? 9 : 12], [0.75, 0.58, 0.76, 0.72, 8]), isAfter ? 7 : 8, { imgsz: isAfter ? 320 : 640 });
    });

    const { target } = openRoute('/datasets/label/video', () => <VideoActiveLearning />, { api });
    click(btn(target, /4\. Before \/ after eval/, '[role="tab"]'));
    const runEvalBtn = await enabledButton(target, 'button[data-run-eval]', 'Run matched evaluation button');

    click(runEvalBtn);
    const report1 = await until(() => q('[data-eval-report][data-verdict="improved"]', target), 'improved report');
    const idTxt = textOf(q('[data-eval-identities]', target));
    expect([
      report1.getAttribute('data-split-role'), Boolean(q('[data-eval-untouched]', target)), q('[data-eval-disclosure]', target),
      idTxt.includes('Dataset: court-eval') && idTxt.includes('Before:') && idTxt.includes('After:'),
      textOf(q('[data-eval-settings]', target)).includes('conf 0.001'), textOf(q('[data-per-class-table]', target)).includes('player'),
    ]).toEqual(['untouched_test', true, null, true, true, true]);
    expect(valSpy.mock.calls[0]?.[0]).toMatchObject({ split: 'test', conf: 0.001, iou: 0.7 });

    mode = 'regressed'; click(runEvalBtn);
    await until(() => q('[data-eval-report][data-verdict="regressed"]', target), 'regressed report');
    const regTxt = textOf(q('[data-regressed-classes]', target));
    expect([regTxt.includes('player'), regTxt.includes('ball'), qa('tr.regressed-row', target).length]).toEqual([true, true, 2]);

    mode = 'val_only'; chooseOpt(q<HTMLSelectElement>('select[id$="-ds"]', target)!, dsNoTest.id); click(runEvalBtn);
    const discTxt = textOf(await until(() => q('[data-eval-disclosure="checkpoint_val"]', target), 'checkpoint_val disclosure'));
    expect([discTxt.includes('checkpoint_val'), discTxt.includes('optimistic')]).toEqual([true, true]);

    mode = 'unmatched'; chooseOpt(q<HTMLSelectElement>('select[id$="-ds"]', target)!, dsWithTest.id); click(runEvalBtn);
    const unmatchedTxt = textOf(await until(() => q('[data-eval-unmatched]', target), 'unmatched banner'));
    const unmatchedReport = q('[data-eval-report]', target)!, repTxt = textOf(unmatchedReport), tblTxt = textOf(q('[data-per-class-table]', unmatchedReport));
    expect([
      unmatchedReport.getAttribute('data-verdict'), unmatchedTxt.includes('Image size differs'), unmatchedTxt.includes('Ground-truth box count differs'),
      repTxt.includes('Unmatched before / after evaluation'), repTxt.includes('Matched before / after result'),
      q('[data-regressed-classes]', unmatchedReport), tblTxt.includes('Δ mAP'), tblTxt.includes('Improved'), tblTxt.includes('Regressed'),
      qa('tr.regressed-row', unmatchedReport).length,
    ]).toEqual(['unmatched', true, true, true, false, null, false, false, false, 0]);
  });
});
