// @vitest-environment happy-dom
// End-to-end Vitest UI tests for Active learning from video (#/datasets/label/video), LabelJobs entry, Playground handoff, and matched/effective evaluation.
import { afterEach, describe, expect, it, vi } from 'vitest';
import { hub, type Api } from '$lib/api/index';
import { MockApi } from '$lib/api/mock';
import type { Dataset, EffectiveInference, Model, Prediction, Run, Split, ValRequest } from '$lib/api/types';
import { parse, router, section } from '$lib/router';
import { backPath } from '$lib/shell/shortcuts';
import { evaluateBeforeAfterModels, type EvaluateBeforeAfterResult } from '$lib/video/handoff';
import { createTestScope } from '../../../framework/testing';
import LabelJobs from '../LabelJobs';
import { openPlaygroundVideo, selectFiles, videoPrediction } from '../playground/testHelpers';
import { btn, chooseOpt, click, deferred, enabledButton, openRoute, q, qa, stubDialogEnv, teardownRoute, textOf, typeIn, until } from '../routeTestHarness.testing';
import VideoActiveLearning from '../VideoActiveLearning';
import { EvalComparisonReport } from './BeforeAfterPanel';
import { clearPendingVideoHandoff, consumePendingVideoHandoff, describeEffectiveMismatch, effectiveSettingsMatch, formatTimestampMs, setPendingVideoHandoff } from './helpers';
import { makeBmpFile, makeEffective, makeValReport, stubHtmlVideoMetadata } from './testHelpers';

const scope = createTestScope({ autoAfterEach: true, autoFlush: true });
afterEach(() => { clearPendingVideoHandoff(); teardownRoute(); });

describe('Video active learning: routing, handoff, scan, queue, review gate, and evaluation', () => {
  it('routes #/datasets/label/video, links from LabelJobs, and hands off video + model from Playground', async () => {
    expect([parse('#/datasets/label/video').name, parse('#/datasets/label/video?job=lb_51d0').query.get('job'), section('label-video'), backPath({ name: 'label-video' }), parse('#/datasets/label/lb_51d0').name])
      .toEqual(['label-video', 'lb_51d0', 'label-jobs', '/datasets/label', 'label-job']);
    const { target: ljTarget } = openRoute('/datasets/label', () => <LabelJobs />, { api: 'normal' });
    expect(textOf(await until(() => q<HTMLAnchorElement>('a[href="#/datasets/label/video"]', ljTarget), 'From video link'))).toBe('From video');

    const sampleClip = new File(['ftyp'], 'match-clip.mp4', { type: 'video/mp4' });
    setPendingVideoHandoff({ file: sampleClip, modelId: 'm_hard_s' }); hub.epoch++;
    expect(consumePendingVideoHandoff()).toBeNull();

    const goSpy = vi.spyOn(router, 'go').mockImplementation(() => {}), pgApi = new MockApi('normal', 0);
    const bar = await openPlaygroundVideo(pgApi, sampleClip, '/playground?model=m_hard_s');
    click(await enabledButton(bar, 'button[data-video-action="review-frames"]', 'Find review frames'));
    expect(goSpy).toHaveBeenCalledWith('/datasets/label/video'); goSpy.mockRestore();

    stubHtmlVideoMetadata(8, 320, 180);
    const { target: vidTarget } = openRoute('/datasets/label/video', () => <VideoActiveLearning />, { api: pgApi });
    expect(textOf(await until(() => q('[data-handoff-banner]', vidTarget), 'handoff banner'))).toContain('match-clip.mp4');
    await until(() => q('tr[data-clip-row="match-clip.mp4"]', vidTarget), 'handed-off clip');
    const primarySel = await until(() => { const s = q<HTMLSelectElement>('select[id$="-primary"]', vidTarget); return s?.options.length ? s : null; }, 'primary model');
    expect(primarySel.value).toBe('m_hard_s');
  });

  it('handles duplicate clip names, demo warnings, and live scan cancellation', async () => {
    let callIdx = 0; const api = new MockApi('normal', 0), holdCall = deferred<Prediction>(); let abortedSig: AbortSignal | undefined;
    const cancelSpy = vi.spyOn(api as Api, 'predict').mockImplementation(async (_input, opts, sig) => {
      if (++callIdx === 3) { abortedSig = sig; sig?.addEventListener('abort', () => holdCall.reject(new DOMException('Aborted', 'AbortError')), { once: true }); return holdCall.promise; }
      return videoPrediction(opts.model_id, [{ class: 0, name: 'bolt', score: 0.9, x1: 180, y1: 160, x2: 240, y2: 230 }]);
    });
    const { target } = openRoute('/datasets/label/video', () => <VideoActiveLearning />, { api });
    await until(() => q<HTMLSelectElement>('select[id$="-primary"]', target)?.options.length, 'models loaded');
    stubHtmlVideoMetadata(12, 640, 360);
    selectFiles(q<HTMLInputElement>('input[data-video-file-input]', target)!, [new File(['a'], 'court.mp4', { type: 'video/mp4' }), new File(['b'], 'court.mp4', { type: 'video/mp4' })]);
    await until(() => q('tr[data-clip-row="court.mp4"]', target) && q('tr[data-clip-row="court-2.mp4"]', target), 'disambiguated clips');
    chooseOpt(q<HTMLSelectElement>('tr[data-clip-row="court-2.mp4"] select', target)!, 'test');
    click(q<HTMLButtonElement>('tr[data-clip-row="court-2.mp4"] button[aria-label="Remove court-2.mp4"]', target)!);
    expect(q('tr[data-clip-row="court-2.mp4"]', target)).toBeNull();
    click(q<HTMLButtonElement>('button[data-load-demo="looped-stress"]', target)!);
    expect(textOf(q('[data-synthetic-warning]', target))).toContain('Never use looped repeats to claim real accuracy improvement');
    click(q<HTMLButtonElement>('button[data-load-demo="three-clip"]', target)!);
    typeIn(q<HTMLInputElement>('input[id$="-budget"]', target)!, 8); typeIn(q<HTMLInputElement>('input[id$="-max-samples"]', target)!, 60);
    click(q<HTMLButtonElement>('button[data-start-scan]', target)!);
    await until(() => abortedSig && q('[data-scan-progress]', target), 'scan paused');
    click(q<HTMLButtonElement>('button[data-cancel-scan]', target)!);
    await until(() => q('[data-scan-cancelled]', target), 'scan cancelled');
    expect([abortedSig?.aborted, Boolean(q('[data-step-panel="footage"]', target))]).toEqual([true, true]);
    cancelSpy.mockRestore();
  });

  it('runs multi-clip triage filters, upload conflicts, and object URL cleanup', async () => {

    let seq = 0;
    const created = vi.spyOn(URL, 'createObjectURL').mockImplementation(() => `blob:video-test/${++seq}`);
    const revoked = vi.spyOn(URL, 'revokeObjectURL').mockImplementation(() => {});
    const api2 = new MockApi('normal', 0), { target: t2, unmount } = openRoute('/datasets/label/video', () => <VideoActiveLearning />, { api: api2 });
    await until(() => q<HTMLSelectElement>('select[id$="-primary"]', t2)?.options.length, 'models loaded');
    click(q<HTMLButtonElement>('button[data-load-demo="three-clip"]', t2)!);
    typeIn(q<HTMLInputElement>('input[id$="-budget"]', t2)!, 8); typeIn(q<HTMLInputElement>('input[id$="-max-samples"]', t2)!, 60);
    const compareSel = q<HTMLSelectElement>('select[id$="-compare"]', t2)!, altModelId = [...compareSel.options].find((o) => o.value !== '__none__')!.value;
    chooseOpt(compareSel, altModelId);
    const perModelCall = new Map<string, number>();
    vi.spyOn(api2 as Api, 'predict').mockImplementation(async (_input, opts) => {
      const n = (perModelCall.get(opts.model_id) ?? 0) + 1; perModelCall.set(opts.model_id, n);
      const isCmp = opts.model_id === altModelId;
      if (!isCmp && n === 4) return videoPrediction(opts.model_id, []);
      const boxes = [{ class: 0, name: 'bolt', score: isCmp ? 0.91 : n === 6 ? 0.33 : 0.92, x1: 220 + n * 4, y1: 180, x2: 270 + n * 4, y2: 240 }];
      if (isCmp && n === 15) boxes.push({ class: 1, name: 'nut', score: 0.89, x1: 420, y1: 190, x2: 470, y2: 240 });
      return videoPrediction(opts.model_id, boxes);
    });
    click(q<HTMLButtonElement>('button[data-start-scan]', t2)!);
    await until(() => q('[data-step-panel="queue"]', t2), 'Step 2 queue');
    const holdoutN = () => qa('[data-holdout-section] [data-frame-card]', t2).length, hardN = () => qa('[data-hard-section] [data-frame-card]', t2).length;
    expect([(perModelCall.get(altModelId) ?? 0) > 0, holdoutN() > 0, hardN() > 0, textOf(q('[data-hard-section]', t2)).includes('0 boxes (empty)'), created.mock.calls.length > 0]).toEqual([true, true, true, true, true]);
    click(btn(t2, /^Empty frame/, '[role="radio"]')); expect([holdoutN(), hardN() >= 1]).toEqual([0, true]);
    click(btn(t2, /^All/, '[role="radio"]'));
    click(btn(t2, /^Test/, '[role="radiogroup"][aria-label="Filter by split"] [role="radio"]')); expect([holdoutN() > 0, hardN()]).toEqual([true, 0]);
    click(btn(t2, /^All$/, '[role="radiogroup"][aria-label="Filter by split"] [role="radio"]'));
    chooseOpt(q<HTMLSelectElement>('select[aria-label="Filter by source clip"]', t2)!, 'court-demo-test.mp4'); expect([holdoutN() > 0, hardN()]).toEqual([true, 0]);
    chooseOpt(q<HTMLSelectElement>('select[aria-label="Filter by source clip"]', t2)!, '');
    expect([formatTimestampMs(9993), formatTimestampMs(59993), formatTimestampMs(3599990)]).toEqual(['00:10.0', '01:00.0', '1:00:00.0']);

    const realAdd = api2.addLabelImages.bind(api2);
    const conflictSpy = vi.spyOn(api2, 'addLabelImages').mockImplementationOnce(async (jobId, files) => ({ added: [], skipped: [{ file: files[0]!.name, reason: 'duplicate' }], job: await api2.labelJob(jobId) }));
    typeIn(q<HTMLInputElement>('input[id$="-job-name"]', t2)!, 'court-conflict-test');
    click(q<HTMLButtonElement>('button[data-upload-labeling]', t2)!);
    expect(textOf(await until(() => q('[data-test-upload-conflict]', t2), 'conflict banner'))).toContain('Reserved test holdout upload conflict');
    conflictSpy.mockRestore();

    const orderSpy = vi.spyOn(api2, 'addLabelImages').mockImplementation((j, f, p, m) => realAdd(j, f, p, m));
    typeIn(q<HTMLInputElement>('input[id$="-job-name"]', t2)!, 'court-clean-job');
    click(q<HTMLButtonElement>('button[data-upload-labeling]', t2)!);
    const ok = await until(() => q('[data-upload-success]', t2), 'upload success');
    expect([orderSpy.mock.calls[0]?.[3]?.[0]?.provenance?.split_hint, q<HTMLAnchorElement>('[data-open-labeling-job]', ok)?.getAttribute('href')]).toEqual(['test', expect.stringMatching(/^#\/datasets\/label\/lb_/)]);
    const urls = [...created.mock.results]; unmount();
    for (const { value } of urls) expect(revoked).toHaveBeenCalledWith(value);
  }, 15000);

  it('enforces Step 3 review gate, random holdout opt-in, and explicit fine-tune dialog confirmation', async () => {
    stubDialogEnv();
    const api = new MockApi('normal', 0), job = await api.createLabelJob({ name: 'gate-job', classes: ['player'] });
    const mk = (split: Split, i: 0 | 1, shade: number, [x1, y1, x2, y2]: [number, number, number, number]) => {
      const file = makeBmpFile(`clip-${split}-${i}.bmp`, shade, 30);
      return { file, meta: { file: file.name, boxes: [{ class: 0, x1, y1, x2, y2 }], provenance: { clip: `${split}.mp4`, timestamp_ms: i ? 4000 : 1000, split_hint: split } } };
    };
    const frames = [mk('test', 0, 10, [5, 5, 20, 20]), mk('test', 1, 45, [10, 5, 25, 20]), mk('val', 0, 90, [5, 10, 22, 25]), mk('train', 0, 180, [8, 8, 24, 24])];
    const uploaded = await api.addLabelImages(job.id, frames.map((f) => f.file), undefined, frames.map((f) => f.meta));
    for (const im of uploaded.added) if (im.provenance?.split_hint !== 'test') await api.reviewLabelImage(job.id, im.id, true);

    const createDsSpy = vi.spyOn(api, 'createLabelDataset'), createRunSpy = vi.spyOn(api, 'createRun');
    const { target } = openRoute(`/datasets/label/video?job=${job.id}`, () => <VideoActiveLearning />, { api });
    const gateTxt = textOf(await until(() => q('[data-unreviewed-test-gate]', target), 'gate banner'));
    const exportBtn = q<HTMLButtonElement>('button[data-export-dataset]', target)!;
    expect([gateTxt.includes('2 reserved untouched test frames'), exportBtn.disabled]).toEqual([true, true]);

    click(btn(target, /^Random$/, '[role="radio"]'));
    expect([textOf(await until(() => q('[data-random-holdout-warning]', target), 'random warning')).includes('Random split discards the untouched test holdout'), exportBtn.disabled]).toEqual([true, true]);
    click(q<HTMLInputElement>('input[id$="-discard-holdout"]', target)!);
    await until(() => !exportBtn.disabled, 'opt-in enables random');
    click(btn(target, /Temporal blocks/, '[role="radio"]'));
    await until(() => !!q('[data-unreviewed-test-gate]', target) && exportBtn.disabled, 'temporal restores gate');

    for (const im of uploaded.added) if (im.provenance?.split_hint === 'test') await api.reviewLabelImage(job.id, im.id, true);
    click(btn(target, 'Refresh'));
    await until(() => q('[data-review-gate-ready]', target) && q('[data-split-preview]', target) && !exportBtn.disabled, 'review gate ready');
    click(exportBtn); await until(() => q('[data-exported-dataset]', target), 'exported');
    expect(createDsSpy).toHaveBeenCalledTimes(1);

    const openConfirm = await enabledButton(target, 'button[data-open-finetune-confirm]', 'confirm button');
    click(openConfirm);
    expect([textOf(await until(() => q('dialog[open] [data-finetune-confirm-summary]', target), 'confirm dialog')).includes('untouched test'), createRunSpy.mock.calls.length]).toEqual([true, 0]);
    click(q<HTMLButtonElement>('button[data-cancel-finetune]', target)!);
    expect([q('dialog[open]', target), createRunSpy.mock.calls.length]).toEqual([null, 0]);

    const fakeRun: Run = { ...(await api.runs())[0]!, id: 'run_ft_1', name: 'gate-job-ft', status: 'completed', epoch: 20, epochs: 20, model_id: 'm_fast_n', best: { epoch: 18, map50_95: 0.72 } };
    createRunSpy.mockResolvedValueOnce(fakeRun); vi.spyOn(api, 'run').mockResolvedValue(fakeRun); vi.spyOn(api, 'runEvents').mockReturnValue(() => {});
    click(openConfirm); await until(() => q('dialog[open]', target), 'reopened');
    click(q<HTMLButtonElement>('button[data-confirm-finetune]', target)!);
    await until(() => q('[data-active-run]', target), 'active run');
    expect([createRunSpy.mock.calls.length, Boolean(createRunSpy.mock.calls[0]?.[0].weights), Boolean(q('[data-active-run] a[href="#/runs/run_ft_1"]', target))]).toEqual([1, true, true]);
  });

  it('Step 4 renders improved, regressed, checkpoint_val disclosure, unmatched alerts, and effective-inference compatibility checks', async () => {
    const base = makeEffective({ checkpoint_profile: 'coco_o2m', preset: undefined, overrides: ['iou'], notes: ['legacy'] });
    const tuned = makeEffective({ checkpoint_profile: 'custom_o2m', preset: null, overrides: [], notes: [], nms_sigma: undefined });
    expect([effectiveSettingsMatch(base, tuned), effectiveSettingsMatch(undefined, undefined), effectiveSettingsMatch(base, undefined), effectiveSettingsMatch(undefined, tuned)]).toEqual([true, true, false, false]);
    for (const [field, value] of Object.entries({ imgsz: 512, rect: true, conf: 0.25, iou: 0.78, max_det: 100, multi_label: false, head: 'o2o', fusion: 'sebf', fusion_iou: 0.65, score: 'dfl-rank', nms_kind: 'diou', nms_sigma: 0.5, iou_alpha: 0.25, refine_edges: true } satisfies Partial<EffectiveInference>)) {
      expect(describeEffectiveMismatch(base, makeEffective({ [field]: value }))[0], field).toContain(field);
    }

    const mountReport = (res: EvaluateBeforeAfterResult) => scope.mount(() => <EvalComparisonReport result={res} />).target;
    const ds: Dataset = { id: 'ds_h', name: 'court-h', path: 'D:/h', format: 'yolo', classes: ['person', 'ball'], created: '2026-11-08T00:00:00Z', splits: { train: 40, val: 10, test: 12 } };
    const mB: Model = { id: 'folo-n', name: 'folo-n', arch: 'folo-n', imgsz: 640, classes: ['person', 'ball'], params: 2_366_352, flops_g: 5.49, bytes: 1_800_000, created: '2026-11-01T00:00:00Z', run_id: null, metrics: null, head: 'o2m', source: 'published' };
    const mA: Model = { ...mB, id: 'm_tuned', name: 'court-tuned', run_id: 'r1', source: 'run' };
    const evalEff = (bEff?: EffectiveInference, aEff?: EffectiveInference) => evaluateBeforeAfterModels({
      dataset: async () => ds, model: async (id) => (id === mB.id ? mB : mA),
      valModel: async (req: ValRequest) => makeValReport(req, req.model_id === mB.id ? [{ class: 0, map50: 0.66, map50_95: 0.44, precision: 0.72, recall: 0.64, truths: 18 }] : [{ class: 0, map50: 0.78, map50_95: 0.55, precision: 0.83, recall: 0.75, truths: 18 }], 12, { datasetName: ds.name, revision: 'v1', effective: req.model_id === mB.id ? bEff : aEff }),
    }, { datasetId: ds.id, beforeModelId: mB.id, afterModelId: mA.id, split: 'test', imgsz: 640, conf: 0.001, iou: 0.7 });

    const matchedRes = await evalEff(makeEffective({ checkpoint_profile: 'coco_o2m' }), makeEffective());
    expect([matchedRes.comparison.verdict, mountReport(matchedRes).textContent?.includes('+11.0 pp')]).toEqual(['improved', true]);
    const mismatchRes = await evalEff(makeEffective({ fusion: 'sebf', iou: 0.78, refine_edges: true }), makeEffective());
    const mismatchTxt = mountReport(mismatchRes).textContent ?? '';
    expect([mismatchRes.comparison.verdict, mismatchTxt.includes('Effective fusion differs: sebf vs none'), mismatchTxt.includes('Δ mAP50-95')]).toEqual(['unmatched', true, false]);
    const oneSided = await evalEff(makeEffective(), undefined);
    expect([oneSided.comparison.verdict, mountReport(oneSided).textContent?.includes('before present, after missing')]).toEqual(['unmatched', true]);
    expect((await evalEff()).comparison.verdict).toBe('improved');
    expect((await evaluateBeforeAfterModels(new MockApi('normal', 0), { datasetId: 'ds_fasteners', beforeModelId: 'folo-n', afterModelId: 'm_coco_s', split: 'val', imgsz: 640, conf: 0.001, iou: 0.7 })).comparison.settingsMatched).toBe(true);

    const api = new MockApi('normal', 0), [allDs, allM] = await Promise.all([api.datasets(), api.models()]);
    const dsTest = { ...allDs[0]!, id: 'ds_test_ok', name: 'court-with-test', classes: ['player', 'ball'], splits: { train: 20, val: 6, test: 8 } };
    const dsVal = { ...allDs[0]!, id: 'ds_val_only', name: 'court-val-only', classes: ['player', 'ball'], splits: { train: 20, val: 6, test: 0 } };
    const mBefore = { ...allM[0]!, id: 'm_court_base', name: 'court-base', classes: ['player', 'ball'] };
    const mAfter = { ...allM[1]!, id: 'm_court_ft', name: 'court-ft', classes: ['player', 'ball'] };
    vi.spyOn(api, 'datasets').mockResolvedValue([dsTest, dsVal]); vi.spyOn(api, 'dataset').mockImplementation(async (id) => (id === dsVal.id ? dsVal : dsTest));
    vi.spyOn(api, 'models').mockResolvedValue([mBefore, mAfter]); vi.spyOn(api, 'model').mockImplementation(async (id) => (id === mAfter.id ? mAfter : mBefore));

    const pair = (a: [number, number, number, number, number], b: [number, number, number, number, number]) => [
      { class: 0, map50: a[0], map50_95: a[1], precision: a[2], recall: a[3], truths: a[4] }, { class: 1, map50: b[0], map50_95: b[1], precision: b[2], recall: b[3], truths: b[4] },
    ];
    const scores = {
      improved: { before: pair([0.80, 0.60, 0.81, 0.76, 12], [0.70, 0.50, 0.74, 0.68, 8]), after: pair([0.90, 0.72, 0.88, 0.85, 12], [0.80, 0.62, 0.82, 0.78, 8]) },
      regressed: { before: pair([0.82, 0.64, 0.83, 0.78, 12], [0.75, 0.58, 0.79, 0.71, 8]), after: pair([0.72, 0.50, 0.70, 0.68, 12], [0.55, 0.35, 0.60, 0.52, 8]) },
      val_only: { before: pair([0.80, 0.61, 0.80, 0.75, 10], [0.70, 0.51, 0.72, 0.67, 6]), after: pair([0.88, 0.70, 0.86, 0.84, 10], [0.78, 0.60, 0.80, 0.76, 6]) },
    };
    let mode: keyof typeof scores | 'unmatched' = 'improved', valCall = 0;
    vi.spyOn(api, 'valModel').mockImplementation(async (req) => {
      const isAfter = ++valCall % 2 === 0;
      return mode !== 'unmatched' ? makeValReport(req, scores[mode][isAfter ? 'after' : 'before'], mode === 'val_only' ? 6 : 8)
        : makeValReport(req, pair([0.85, 0.68, 0.85, 0.82, isAfter ? 9 : 12], [0.75, 0.58, 0.76, 0.72, 8]), isAfter ? 7 : 8, { imgsz: isAfter ? 320 : 640 });
    });

    const { target } = openRoute('/datasets/label/video', () => <VideoActiveLearning />, { api });
    click(btn(target, /4\. Before \/ after eval/, '[role="tab"]'));
    const runEval = await enabledButton(target, 'button[data-run-eval]', 'eval button');

    click(runEval);
    const rep1 = await until(() => q('[data-eval-report][data-verdict="improved"]', target), 'improved');
    expect([rep1.getAttribute('data-split-role'), Boolean(q('[data-eval-untouched]', target)), q('[data-eval-disclosure]', target)]).toEqual(['untouched_test', true, null]);

    mode = 'regressed'; click(runEval);
    await until(() => q('[data-eval-report][data-verdict="regressed"]', target), 'regressed');
    expect(qa('tr.regressed-row', target)).toHaveLength(2);

    mode = 'val_only'; chooseOpt(q<HTMLSelectElement>('select[id$="-ds"]', target)!, dsVal.id); click(runEval);
    expect(textOf(await until(() => q('[data-eval-disclosure="checkpoint_val"]', target), 'disclosure'))).toContain('optimistic');

    mode = 'unmatched'; chooseOpt(q<HTMLSelectElement>('select[id$="-ds"]', target)!, dsTest.id); click(runEval);
    const uTxt = textOf(await until(() => q('[data-eval-unmatched]', target), 'unmatched'));
    const uRep = q('[data-eval-report]', target)!;
    expect([uRep.getAttribute('data-verdict'), uTxt.includes('Image size differs'), textOf(q('[data-per-class-table]', uRep)).includes('Δ mAP'), qa('tr.regressed-row', uRep).length]).toEqual(['unmatched', true, false, 0]);
  });
});
