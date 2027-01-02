// @vitest-environment happy-dom
// Playground multi-image batch filmstrip/QA/exports, local video scrubber, live webcam, and ByteTrack tracking tests.
import { flush as flushSync, signal } from 'fw';
import { afterEach, describe, expect, it, vi } from 'vitest';
import { ApiError, type Api } from '$lib/api/client';
import { MockApi } from '$lib/api/mock';
import type { Prediction } from '$lib/api/types';
import DetectionView from '$lib/detect/DetectionView';
import { BrowserEngine, detectorInfoBadge } from '$lib/inference/browser';
import { parse, router } from '$lib/router';
import { pendingBlobRevokeCount, revokePendingBlobUrls, toCsv } from '$lib/tableExport';
import { toast } from '$lib/ui/toast';
import { drawAnnotations } from './export';
import type { MediaMode } from './media';
import MediaBar from './MediaBar';
import { predictionJson } from './playgroundState';
import ResultsPanel, { PlaygroundTiming } from './ResultsPanel';
import {
  type AbortableCall, balancedPrediction, btn, cleanupPlayground, click, findBtn, loadLocalVideo, makeAbortablePredict, makeBox, makeDeferred, makeDenseBoxes,
  makeDetectorInfo, makeFakeMediaSession, makeFakeWasm, makeImageFile, makePred, makeTrackingInput,
  mockCanvas2d, mockDownloads, mockVideoMedia, mockWebcam, mountPlaygroundView, mountView, onTestCleanup,
  PNG_HEAD, q, qa, selectFiles, setInput, setupVideoElement, sleep, until, type MountOpts,
} from './testHelpers';
import {
  buildTrackExportCsvRows, buildTrackExportJson, formatBoxChipText, TRACK_CSV_HEADERS,
  skippedFrames, TrackHistoryRecorder, TrackTrailHistory, trackerOptionsForConf, useTracking,
} from './tracking';

const mountPg = (opts: MountOpts = {}) => mountPlaygroundView({ path: '#/playground?model=m_hard_s', syncHistory: true, ...opts });
const predFrame = (x: number, score = 0.9, modelId = 'm1'): Prediction =>
  makePred([makeBox(0, 'circle', score, x, 20, x + 40, 60)], { model_id: modelId, image: { width: 640, height: 360 }, device: 'cpu', backend: 'cpu' });
const batchPred = (model_id: string, boxes: Prediction['boxes']) => makePred(boxes, { model_id, image: { width: 320, height: 240 }, device: 'cpu' });
const fakeBatchPred = (modelId: string, count: number) =>
  batchPred(modelId, Array.from({ length: count }, (_, i) => makeBox(i % 2, i % 2 === 0 ? 'circle' : 'square', Number((0.95 - i * 0.1).toFixed(2)), 10 + i * 20, 10, 40 + i * 20, 40)));
const WEBM_10FPS = new Uint8Array([
  0x1a, 0x45, 0xdf, 0xa3, 0x84, 0x42, 0x86, 0x81, 0x01, 0x18, 0x53, 0x80, 0x67, 0xff,
  0x15, 0x49, 0xa9, 0x66, 0x87, 0x2a, 0xd7, 0xb1, 0x83, 0x0f, 0x42, 0x40,
  0x16, 0x54, 0xae, 0x6b, 0x88, 0xae, 0x86, 0xd7, 0x81, 0x01, 0x83, 0x81, 0x01,
  0x1f, 0x43, 0xb6, 0x75, 0x99, 0xe7, 0x81, 0x00,
  0xa3, 0x85, 0x81, 0x00, 0x00, 0x80, 0x00, 0xa3, 0x85, 0x81, 0x00, 0x64, 0x80, 0x00, 0xa3, 0x85, 0x81, 0x00, 0xc8, 0x80, 0x00,
]);

async function setupBatch(files: (File | string)[], predict: Api['predict'], path = '#/playground?model=m_hard_s') {
  vi.stubGlobal('createImageBitmap', async () => ({ width: 320, height: 240, close: () => {} }));
  const dl = mockDownloads('blob:batch-'), res = mountPlaygroundView({ path, predict });
  await until(() => res.target.querySelector('.model-pick, #compare-meta-B'), 'model picker');
  const pickFiles = (items: (File | string)[]) => selectFiles(q<HTMLInputElement>(res.target, 'input[type="file"][multiple]'),
    items.map((item) => typeof item === 'string' ? makeImageFile(item) : item));
  pickFiles(files);
  return {
    ...res, dl, pickFiles,
    thumbs: () => qa(res.target, '[data-batch-filmstrip] [role="option"]'),
    exportBtn: (f: 'json' | 'csv' | 'summary-csv') => q<HTMLButtonElement>(res.target, `button[data-batch-export="${f}"]`),
    badge: (i: number) => res.target.querySelector(`[data-batch-idx="${i}"] [data-batch-badge]`)?.textContent,
    pos: () => res.target.querySelector('[data-batch-pos]')?.textContent?.trim(),
    nextBtn: () => q<HTMLButtonElement>(res.target, 'button[aria-label="Next image"]'),
    prevBtn: () => q<HTMLButtonElement>(res.target, 'button[aria-label="Previous image"]'),
    runAll: () => btn(res.target, 'Run all', '[data-batch-bar] button'),
  };
}

const openPendingBatch = async (...names: string[]) => { const p = makeAbortablePredict(); return { ...await setupBatch(names, p.predictSpy), ...p }; };
const answerFrame = (calls: AbortableCall[], count: number, fail?: { model: string; message: string }) =>
  calls.forEach((c) => fail && c.model === fail.model ? c.reject(new Error(fail.message)) : c.resolve(fakeBatchPred(c.model, count)));
const makeJpeg = () => new Blob(['jpg'], { type: 'image/jpeg' });
async function openPlayback(name: string, compare: boolean, onToBlob?: (cb: BlobCallback) => void) {
  mockVideoMedia({ onToBlob });
  const pending = makeAbortablePredict(), path = '#/playground?model=m_hard_s' + (compare ? '&compare=1&modelB=m_shapes_n' : '');
  const { target } = mountPg({ path, predict: pending.predictSpy });
  return { ...pending, ...await loadLocalVideo(target, new File(['video'], name, { type: 'video/mp4' })), target };
}
async function startComparison(name: string, encode?: (cb: BlobCallback) => void) {
  const encodes: BlobCallback[] = [], state = await openPlayback(name, true, encode ?? ((cb) => encodes.push(cb))), { calls, target, vid } = state;
  if (!encode) encodes.shift()!(makeJpeg());
  await until(() => calls.length === 2, 'initial predictions'); answerFrame(calls, 1);
  await until(() => target.querySelector('[data-class-diff]'), 'initial comparison');
  vid.setTime(0.2); vid.fire('play');
  if (!encode) { await until(() => encodes.length === 1, 'live capture'); encodes.shift()!(makeJpeg()); }
  await until(() => calls.length === 4, 'live predictions');
  return { ...state, encodes };
}

function mountTracker(engine: BrowserEngine, opts: {
  webcam?: boolean; mediaBar?: Record<string, unknown>; iou?: number; classes?: string[];
  frameKey?: string; frameMeta?: { frame: number; timestampMs: number } | null; matches?: boolean; pred?: Prediction; maxObservations?: number;
} = {}) {
  const mediaMode = signal<MediaMode>(opts.webcam ? 'webcam' : 'video'), mediaKey = signal<string | null>(`${mediaMode.get()}:1`);
  const frameKey = signal<string | null>(opts.frameKey ?? null), frameMeta = signal(opts.frameMeta ?? null);
  const matches = signal(opts.matches ?? true), modelId = signal<string | null>('m1'), classes = signal(opts.classes ?? ['circle']);
  const pred = signal<Prediction | null>(opts.pred ?? null), iou = signal(opts.iou ?? 0.45), maxDet = signal(300), conf = signal(0.25), perClassConf = signal<Record<number, number>>({});
  const fakeMedia = opts.mediaBar ? makeFakeMediaSession({ mode: mediaMode, ...opts.mediaBar }) : null;
  let ctrl!: ReturnType<typeof useTracking>;
  const view = mountView(() => {
    ctrl = useTracking(makeTrackingInput({
      engine, mediaMode: () => mediaMode.get(), mediaKey: () => mediaKey.get(),
      frameKey: opts.frameKey ? () => frameKey.get() : undefined, frameMeta: opts.frameMeta !== undefined ? () => frameMeta.get() : undefined,
      predMatchesFrame: opts.matches === undefined ? undefined : () => matches.get(), maxObservations: opts.maxObservations,
      sourceName: () => 'clip.mp4', modelId: () => modelId.get(), modelName: () => 'shapes-s',
      classes: () => classes.get(), pred: () => pred.get(), iou: () => iou.get(), maxDet: () => maxDet.get(), conf: () => conf.get(), perClassConf: () => perClassConf.get(),
    }));
    return fakeMedia ? <MediaBar media={fakeMedia} predicting={false} tracking={ctrl} /> : <div />;
  });
  return { ctrl, view, host: view.container, mediaKey, frameKey, frameMeta, matches, modelId, classes, pred, iou, maxDet, conf, perClassConf };
}

afterEach(cleanupPlayground);

describe('Playground multi-image batch filmstrip & QA filter', () => {
  it('runs Run all, steps via buttons/keys, exports JSON/CSV, keeps Compare B-only class filter within batch and resets on new batch', async () => {
    const files = [makeImageFile('img-1.png'), makeImageFile('img-22.png'), makeImageFile('img-333.png')];
    const countsBySize = new Map([[files[0]!.size, 1], [files[1]!.size, 3], [files[2]!.size, 2]]);
    const predictSpy = vi.fn<Api['predict']>(async (input, opts) => fakeBatchPred(opts.model_id, countsBySize.get(input.kind === 'file' ? input.file.size : 0) ?? 1));
    const { target, dl, thumbs, badge, pos, nextBtn, runAll } = await setupBatch(files, predictSpy);
    await until(() => thumbs().length === 3 && badge(0) === '1', '3 thumbs & first badge');
    expect([pos(), predictSpy.mock.calls.length]).toEqual(['1 / 3', 1]);
    runAll().click(); await until(() => badge(2) === '2', 'third badge');
    expect([badge(1), predictSpy.mock.calls.length, target.querySelector('[data-batch-summary]')?.textContent]).toEqual(['3', 3, expect.stringContaining('3/3 run')]);
    click(nextBtn()); expect([pos(), target.querySelector('.src-name')?.textContent]).toEqual(['2 / 3', 'img-22.png']);
    for (const [key, wantPos, wantName] of [['ArrowRight', '3 / 3', 'img-333.png'], ['ArrowLeft', '2 / 3', 'img-22.png']] as const) {
      window.dispatchEvent(new KeyboardEvent('keydown', { key, bubbles: true })); flushSync();
      expect([pos(), target.querySelector('.src-name')?.textContent]).toEqual([wantPos, wantName]);
    }
    expect(predictSpy).toHaveBeenCalledTimes(3);
    q<HTMLButtonElement>(target, 'button[aria-label="Export batch JSON"]').click();
    q<HTMLButtonElement>(target, 'button[aria-label="Export batch CSV"]').click();
    expect(dl.clickSpy).toHaveBeenCalledTimes(2);
    btn(target, 'Compare A/B').click(); await until(() => target.querySelector('[data-compare-view]'), 'compare stage');
    nextBtn().click(); await until(() => pos() === '3 / 3', 'stepped in compare');
  });

  it('keeps Compare B-only class filter within batch and resets on new batch', async () => {
    const sB = await setupBatch(['one.png', 'two.png'], async (_, opts) => makePred([makeBox(0, opts.model_id === 'm_fast_n' ? 'bolt' : 'circle', 0.9)], { model_id: opts.model_id }), '#/playground?model=m_shapes_n&compare=1&modelB=m_fast_n');
    const countB = () => qa(sB.target, '.ab-sum .k-vals > span')[2]?.textContent?.trim(), ready = () => until(() => sB.target.querySelector('.ab-sum .delta'), 'both models');
    await ready(); click(btn(sB.target, 'Model B', '[role="radio"]')); click(btn(sB.target, 'Classes', '[role="tab"]'));
    click(await until(() => findBtn(sB.target, 'bolt', '#pg-panel ul.counts button'), 'bolt class')); expect(countB()).toBe('B 0');
    for (const step of [sB.nextBtn, sB.prevBtn]) { click(step()); await ready(); expect(countB()).toBe('B 0'); }
    sB.pickFiles(['other.png', 'another.png']);
    await until(() => sB.target.querySelector('.src-name')?.textContent === 'other.png', 'new batch'); await ready(); expect(countB()).toBe('B 1');
  });

  it('aborts Run all on Stop/unmount/Compare/threshold, revokes URLs, and resolves decode races', async () => {
    const s1 = await openPendingBatch('a.png', 'bb.png', 'ccc.png');
    await until(() => s1.calls.length === 1, 'initial'); s1.calls[0]!.resolve(fakeBatchPred('m_hard_s', 2));
    await until(() => s1.badge(0) === '2', 'img 0 done'); s1.runAll().click(); await until(() => s1.calls.length === 2, 'img 1 in flight');
    click(btn(s1.target, 'Stop', '[data-batch-bar] button'));
    expect([s1.signals[1]?.aborted, s1.predictSpy.mock.calls.length, s1.badge(1)]).toEqual([true, 2, '—']);
    click(q<HTMLButtonElement>(s1.target, 'button[aria-label="Clear image"]'));
    expect([s1.target.querySelector('[data-batch-bar]'), s1.dl.createdUrls.every((u) => s1.dl.revokedUrls.includes(u))]).toEqual([null, true]);
    cleanupPlayground();

    const s2 = await openPendingBatch('p1.png', 'p22.png', 'p333.png');
    await until(() => s2.calls.length === 1, 'init'); click(s2.runAll()); expect(s2.calls[0]!.signal?.aborted).toBe(true);
    await until(() => s2.calls.length === 2, 'item 0'); s2.calls[1]!.resolve(fakeBatchPred('m_hard_s', 2));
    await until(() => s2.calls.length === 3, 'item 1'); expect(s2.target.querySelector('.stage .busy')).toBeNull();
    click(s2.nextBtn()); expect(s2.target.querySelector('.stage .busy')).not.toBeNull();
    click(btn(s2.target, 'Compare A/B')); expect(s2.calls[2]!.signal?.aborted).toBe(true);
    await until(() => s2.calls.filter((c) => c.model === 'm_hard_s').length >= 4, 'Model A resumed');
    s2.view.unmount(); expect(s2.signals.every((s) => s.aborted) && s2.dl.createdUrls.every((u) => s2.dl.revokedUrls.includes(u))).toBe(true);
    cleanupPlayground();

    const s3 = await openPendingBatch('t1.png', 't22.png');
    await until(() => s3.calls.length === 1, 'item 0'); s3.calls[0]!.resolve(fakeBatchPred('m_hard_s', 2));
    await until(() => s3.badge(0) === '2', 'cached'); s3.runAll().click(); await until(() => s3.calls.length === 2, 'item 1');
    setInput(q<HTMLInputElement>(s3.target, 'input[type="range"]'), '0.5'); expect([s3.signals[1]?.aborted, s3.badge(0)]).toEqual([true, '2']);
    router.route = parse('#/playground?model=m_shapes_n'); flushSync(); await until(() => s3.badge(0) !== '2', 'stale cleared');

    let resolveSecond!: (bmp: { width: number; height: number; close(): void }) => void, calls = 0;
    vi.stubGlobal('createImageBitmap', () => (++calls === 2 ? new Promise((r) => (resolveSecond = r)) : Promise.resolve({ width: 100, height: 100, close: () => {} })));
    const beforeUrls = s3.dl.createdUrls.length; s3.pickFiles(['slow-a.png', 'slow-b.png']);
    await until(() => s3.dl.createdUrls.length === beforeUrls + 1 && calls === 2, 'slow-a URL');
    const supersededUrl = s3.dl.createdUrls.at(-1)!; s3.pickFiles(['winner.png']);
    await until(() => s3.target.querySelector('.src-name')?.textContent === 'winner.png', 'winner');
    const winnerUrl = s3.dl.createdUrls.at(-1)!; resolveSecond({ width: 320, height: 240, close: () => {} });
    await until(() => s3.dl.revokedUrls.includes(supersededUrl), 'superseded revoked'); flushSync();
    expect([s3.target.querySelector('[data-batch-bar]'), s3.dl.revokedUrls.includes(winnerUrl)]).toEqual([null, false]);
  });

  it('handles failed retries, dense ALL cap/export cancellation, keyboard guards, and Compare Model A labels + focus', async () => {
    let failNow = false;
    const predictSpy = vi.fn<Api['predict']>(async (_, opts) => (failNow ? Promise.reject(new Error('Server 500')) : fakeBatchPred(opts.model_id, 1)));
    const sErr = await setupBatch(['e1.png', 'e22.png'], predictSpy); await until(() => sErr.badge(0) === '1', 'img 0');
    failNow = true; sErr.nextBtn().click(); await until(() => sErr.badge(1) === '!', 'img 1 failed');
    const sumFail = sErr.exportBtn('summary-csv'); expect(sumFail.disabled).toBe(false); sumFail.click();
    expect(await sErr.dl.blobs.at(-1)!.text()).toContain('e22.png,error,0,,,,320,240,Server 500');
    const callsBefore = predictSpy.mock.calls.length; sErr.runAll().click();
    await until(() => predictSpy.mock.calls.length === callsBefore + 1, 'retried once'); await sleep(20);
    expect([predictSpy.mock.calls.length, Boolean(sErr.target.querySelector('.notice'))]).toEqual([callsBefore + 1, true]);
  });

  it('handles dense ALL cap/export cancellation, keyboard guards, and mixed file drops', async () => {
    const dense1000 = makeDenseBoxes(1000), pending = makeAbortablePredict(), all = pending.predictSpy;
    for (let i = 0; i < 2; i++) all.mockRejectedValueOnce(new Error('ALL failed'));
    const sCap = await setupBatch(['cap1.png', 'cap22.png'], (input, opts, signal) =>
      opts.max_det === 30_000 ? all(input, opts, signal) : Promise.resolve(batchPred(opts.model_id, dense1000)));
    await until(() => sCap.badge(0)?.includes('+'), 'capped +');
    click(sCap.nextBtn()); sCap.runAll().click();
    await until(() => sCap.badge(1)?.includes('+') && !sCap.target.querySelector('button[data-batch-run]')?.textContent?.includes('Stop'), 'item 1 capped');
    const jBtn = sCap.exportBtn('json'); jBtn.click(); await until(() => pending.calls.length > 0, 'export ALL');
    setInput(q<HTMLInputElement>(sCap.target, 'input[type="range"]'), '0.8'); jBtn.click();
    expect([pending.calls.at(-1)?.signal?.aborted, sCap.dl.clickSpy.mock.calls.length]).toEqual([true, 1]);
    q<HTMLInputElement>(sCap.target, 'input[type="range"]').dispatchEvent(new KeyboardEvent('keydown', { key: 'ArrowRight', bubbles: true })); flushSync();
    expect(sCap.pos()).toBe('2 / 2');
    sCap.pickFiles([new File([PNG_HEAD, 'a'], 'no-mime-a.png', { type: '' }), new File([PNG_HEAD, 'bb'], 'no-mime-b.png', { type: '' }), new File(['ftyp'], 'clip.mp4', { type: 'video/mp4' })]);
    await until(() => sCap.thumbs().length === 2, '2 empty-MIME images'); expect(sCap.target.querySelector('[data-media-bar]')).toBeNull();
  });

  it('labels Compare Model A batch actions and preserves scroll & focus across Run all', async () => {
    const origScroll = Element.prototype.scrollIntoView, scrollSpy = vi.fn();
    Element.prototype.scrollIntoView = scrollSpy; onTestCleanup(() => (Element.prototype.scrollIntoView = origScroll));
    const s0 = await openPendingBatch('f1.png', 'f22.png');
    await until(() => s0.calls.length === 1, 'init'); s0.calls[0]!.resolve(fakeBatchPred('m_hard_s', 2)); await until(() => s0.badge(0) === '2', 'done');
    const cmpBtn = btn(s0.target, 'Compare A/B'); click(cmpBtn);
    const runBtn = q<HTMLButtonElement>(s0.target, 'button[data-batch-run]'), jsonBtn = s0.exportBtn('json'), csvBtn = s0.exportBtn('csv');
    expect([runBtn.textContent?.trim(), jsonBtn.textContent?.trim(), csvBtn.textContent?.trim()]).toEqual(['Run all A', 'A JSON', 'A CSV']);
    click(cmpBtn); runBtn.focus(); click(runBtn); expect([runBtn.textContent?.trim(), document.activeElement === runBtn]).toEqual(['Stop', true]);
    s0.calls.at(-1)!.resolve(fakeBatchPred('m_hard_s', 1));
    await until(() => runBtn.disabled && document.activeElement === jsonBtn, 'focus moved to JSON'); expect(scrollSpy).not.toHaveBeenCalled();
  });

  it('filters QA views, class filter, empty state, and cancels/completes filtered exports', async () => {
    const f1 = makeImageFile('a.png'), f2 = makeImageFile('bb.png'), f3 = makeImageFile('ccc.png');
    const bySize = new Map([[f1.size, [makeBox(0, 'circle', 0.92)]], [f2.size, []], [f3.size, [makeBox(1, 'square', 0.88, 20, 20, 70, 70), makeBox(0, 'circle', 0.55, 80, 20, 120, 60)]]]);
    const { target, dl, thumbs, exportBtn, badge, pos, nextBtn, prevBtn } = await setupBatch([f1, f2, f3], async (input, opts) =>
      makePred(bySize.get(input.kind === 'file' ? input.file.size : 0) ?? [], { model_id: opts.model_id, image: { width: 320, height: 240 }, timing: { preprocess_ms: 1, inference_ms: 5, postprocess_ms: 1, total_ms: 7 }, device: 'cpu' }));
    await until(() => badge(0) === '1', 'img 0');
    q<HTMLButtonElement>(target, 'button[data-batch-run]').click(); await until(() => target.querySelector('[data-batch-summary]')?.textContent?.includes('3/3 run'), '3/3 run');
    expect(['all', 'with-detections', 'empty'].map((k) => target.querySelector(`[data-qa-filter="${k}"] .qa-count`)?.textContent?.trim())).toEqual(['3', '2', '1']);
    click(q<HTMLButtonElement>(target, '[data-qa-filter="empty"]'));
    expect([thumbs().length, target.querySelector('.src-name')?.textContent, pos()]).toEqual([1, 'bb.png', '1 / 1']);
    const summaryBtn = exportBtn('summary-csv'); summaryBtn.click();
    expect([dl.downloads[0]!.filename.includes('-empty-summary-1img.csv'), (await dl.downloads[0]!.blob.text()).includes('bb.png,done,0,,,7,320,240,')]).toEqual([true, true]);
    click(q<HTMLButtonElement>(target, '[data-qa-filter="with-detections"]'));
    nextBtn().focus(); nextBtn().click(); await vi.waitFor(() => expect([nextBtn().disabled, document.activeElement === target.querySelector('[data-batch-idx="2"]')]).toEqual([true, true]));
    prevBtn().focus(); prevBtn().click(); await vi.waitFor(() => expect(document.activeElement).toBe(target.querySelector('[data-batch-idx="0"]')));
    const strip = q(target, '[data-batch-filmstrip]');
    for (const [key, name] of [['End', 'ccc.png'], ['Home', 'a.png'], ['ArrowRight', 'ccc.png']] as const) {
      strip.dispatchEvent(new KeyboardEvent('keydown', { key, bubbles: true, cancelable: true })); flushSync(); expect(target.querySelector('.src-name')?.textContent).toBe(name);
    }
    setInput(q<HTMLSelectElement>(target, '[data-batch-class-filter] select'), '1', 'change');
    expect(target.querySelector('[data-batch-filmstrip] [role="option"]')?.getAttribute('data-batch-idx')).toBe('2');
    setInput(q<HTMLInputElement>(target, 'input[type="range"]'), '0.91');
    expect([Boolean(target.querySelector('[data-batch-empty]')), exportBtn('json').disabled, summaryBtn.disabled]).toEqual([true, true, true]);
    const showAllBtn = q<HTMLButtonElement>(target, '[data-batch-empty] button'); showAllBtn.focus(); click(showAllBtn); await Promise.resolve();
    expect([thumbs().length, document.activeElement === target.querySelector('[data-qa-filter="all"]')]).toEqual([3, true]);
    cleanupPlayground();

    const dense1000 = makeDenseBoxes(1000, { spread: false }), fullWithSquare = [...dense1000, makeBox(1, 'square', 0.4, 5, 5, 15, 15)];
    const fDense = makeImageFile('dense-cap.png'), fSquare = makeImageFile('plain-square.png'), pending = makeAbortablePredict();
    const all = vi.fn<Api['predict']>(async (_, opts) => batchPred(opts.model_id, fullWithSquare)).mockRejectedValueOnce(new Error('transient')).mockImplementationOnce(pending.predictSpy);
    const sCap = await setupBatch([fDense, fSquare], (input, opts, signal) => input.kind === 'file' && input.file.size === fSquare.size
      ? Promise.resolve(batchPred(opts.model_id, [makeBox(1, 'square', 0.85)]))
      : (opts.max_det === 30_000 ? all(input, opts, signal) : Promise.resolve(batchPred(opts.model_id, dense1000))));
    await until(() => sCap.badge(0)?.includes('+'), 'capped');
    q<HTMLButtonElement>(sCap.target, 'button[data-batch-run]').click(); await until(() => sCap.target.querySelector('[data-batch-summary]')?.textContent?.includes('2/2 run'), 'both run');
    const classSel = q<HTMLSelectElement>(sCap.target, '[data-batch-class-filter] select'); setInput(classSel, '1', 'change');
    const jCap = sCap.exportBtn('json'); jCap.click(); await until(() => pending.calls.length > 0, 'ALL in flight');
    click(q<HTMLButtonElement>(sCap.target, '[data-qa-filter="empty"]')); expect(pending.calls[0]?.signal?.aborted).toBe(true);
    setInput(classSel, '1', 'change'); jCap.click(); await until(() => sCap.dl.clickSpy.mock.calls.length === 1, 'filtered JSON');
    expect((JSON.parse(await sCap.dl.blobs.at(-1)!.text()) as { images: { filename: string }[] }).images.map((im) => im.filename)).toEqual(['dense-cap.png', 'plain-square.png']);
  });
});

describe('Playground: Local Video Frame Scrubber, Live Webcam & ByteTrack', () => {
  const openCamera = async (api?: MockApi) => { const view = mountPg({ api }); click(await until(() => findBtn(view.target, 'Live camera'), 'Live camera')); return view; };

  it('handles webcam permission, pause/stop, unmount abort, stale play errors, and auto-pause on predict failure', async () => {
    mockWebcam({ getUserMedia: async () => { throw Object.assign(new Error('Permission denied'), { name: 'NotAllowedError' }); } });
    const s0 = await openCamera(), alert0 = await until(() => s0.target.querySelector('[data-live-media="webcam"] [role="alert"]'), 'camera error');
    expect(alert0.textContent).toContain('Camera permission was denied');
    click(btn(alert0, 'Back to Playground')); await until(() => s0.target.querySelector('button.sample'), 'DropZone restored');
    cleanupPlayground();

    const cam = mockWebcam(), s1 = await openCamera(), hud = await until(() => s1.target.querySelector('[data-live-media="webcam"] .live-hud'), 'HUD');
    expect([hud.textContent?.includes('LIVE'), cam.playSpy.mock.calls.length > 0]).toEqual([true, true]);
    click(btn(s1.target, /^Pause$/, '[data-media-bar="webcam"] button')); expect([hud.textContent?.includes('PAUSED'), cam.pauseSpy.mock.calls.length > 0]).toEqual([true, true]);
    click(btn(s1.target, 'Stop camera', '[data-media-bar="webcam"] button')); expect([cam.stopTrack.mock.calls.length, cam.getAssignedSrc(), s1.target.querySelector('[data-media-bar="webcam"]')]).toEqual([1, null, null]);
    cleanupPlayground();

    const stopPending = vi.fn(), pending = makeDeferred<MediaStream>(); mockWebcam({ getUserMedia: () => pending.promise });
    const s2 = await openCamera(); await until(() => s2.target.querySelector('[data-media-bar="webcam"]'), 'bar'); s2.view.unmount();
    pending.resolve({ getTracks: () => [{ stop: stopPending }] } as unknown as MediaStream); await sleep(10); expect(stopPending).toHaveBeenCalledTimes(1);
    cleanupPlayground();

    mockWebcam({ withCanvas: true });
    const api = new MockApi('normal', 0), origModels = api.models.bind(api), modelsGate = makeDeferred<Awaited<ReturnType<typeof api.models>>>();
    api.models = () => modelsGate.promise;
    const predictSpy = vi.spyOn(api, 'predict').mockRejectedValue(new Error('server offline')), s4 = await openCamera(api);
    setupVideoElement(q<HTMLVideoElement>(s4.target, 'video.media-decoder'), { width: 320, height: 240 });
    await until(() => s4.target.querySelector('[data-live-media="webcam"] .live-hud'), 'LIVE HUD');
    expect(predictSpy).toHaveBeenCalledTimes(0); modelsGate.resolve(await origModels());
    await until(() => s4.target.querySelector('[data-live-media="webcam"] .live-hud')?.textContent?.includes('PAUSED'), 'auto-paused');
    await sleep(60); expect(predictSpy).toHaveBeenCalledTimes(1);
  });

  it('gates video exports, parses 10 fps WebM + restores focus, and hides Compare results in Auto-off preview/error', async () => {
    const media = mockVideoMedia(), firstPred = makeDeferred<Prediction>(), secondPred = makeDeferred<Prediction>(); let call = 0;
    const predOf = (model_id: string) => makePred([makeBox(0, 'circle', 0.91, 20, 20, 120, 120)], { model_id, image: { width: 640, height: 360 } });
    const sv1 = mountPg({ predict: (_, opts) => (++call === 1 ? firstPred.promise : call === 2 ? secondPred.promise : Promise.resolve(predOf(opts.model_id))) });
    const { bar, decoder, vid } = await loadLocalVideo(sv1.target, new File(['v'], 'warehouse.mp4', { type: 'video/mp4' }), { width: 640, height: 360, duration: 10 });
    await until(() => sv1.predictSpy.mock.calls.length === 1, 'initial frame');
    expect([bar.textContent?.includes('0:00.0 / 0:10.0'), sv1.target.querySelector('button[aria-label="Export annotated PNG"]')]).toEqual([true, null]);
    firstPred.resolve(predOf('m_hard_s')); await until(() => sv1.target.querySelector('button[aria-label="Export annotated PNG"]'), 'PNG enabled');
    const stepFwd = q<HTMLButtonElement>(bar, 'button[aria-label="Step forward 1 frame"]');
    click(stepFwd); vid.fire('seeked'); await until(() => sv1.predictSpy.mock.calls.length === 2, 'stepped');
    expect([decoder.currentTime > 0, sv1.target.querySelector('button[aria-label="Export annotated PNG"]')]).toEqual([true, null]);
    secondPred.resolve(predOf('m_hard_s')); await until(() => sv1.target.querySelector('button[aria-label="Export detections JSON"]'), 'JSON enabled');
    const autoSw = q<HTMLInputElement>(bar, 'input[role="switch"]'); click(autoSw);
    click(stepFwd); vid.fire('seeked'); flushSync();
    expect([(await until(() => sv1.target.querySelector('[data-live-media="video"] .live-hud'), 'PREVIEW')).textContent?.includes('PREVIEW'), sv1.predictSpy.mock.calls.length]).toEqual([true, 2]);
    click(q<HTMLButtonElement>(sv1.target, 'button[aria-label="Clear image"]')); expect(media.revokeSpy.mock.calls.length).toBeGreaterThan(0);
    cleanupPlayground();

    mockVideoMedia();
    const emptyPred = makePred([], { model_id: 'm_hard_s', image: { width: 320, height: 180 }, device: 'cpu' }), sv2 = mountPg({ predict: async () => emptyPred });
    const v2 = await loadLocalVideo(sv2.target, new File([WEBM_10FPS], 'ten-fps.webm', { type: 'video/webm' }), { width: 320, height: 180, duration: 1.1 });
    await until(() => v2.bar.textContent?.includes('f 1 / 11'), '10 fps f 1 / 11'); click(q<HTMLInputElement>(v2.bar, 'input[role="switch"]'));
    const fwd = q<HTMLButtonElement>(v2.bar, 'button[aria-label="Step forward 1 frame"]'), back = q<HTMLButtonElement>(v2.bar, 'button[aria-label="Step back 1 frame"]');
    fwd.focus(); click(fwd); expect([v2.decoder.currentTime.toFixed(3), fwd.disabled]).toEqual(['0.102', true]);
    document.body.focus(); v2.vid.fire('seeked'); await until(() => document.activeElement === fwd, 'focus restored to +1f');
    expect(v2.bar.textContent).toContain('f 2 / 11');
    const detectGate = makeDeferred<Prediction>(); vi.spyOn(sv2.api, 'predict').mockImplementation(() => detectGate.promise);
    const detectBtn = q<HTMLButtonElement>(v2.bar, 'button[data-video-action="detect"]');
    detectBtn.focus(); detectBtn.click(); await until(() => detectBtn.disabled, 'detect disabled');
    document.body.focus(); detectGate.resolve(emptyPred); await until(() => document.activeElement === detectBtn, 'focus restored to Detect');
    click(back); v2.vid.fire('seeked'); flushSync(); expect(v2.bar.textContent).toContain('f 1 / 11');
    cleanupPlayground();

    mockVideoMedia();
    const sCmp = mountPg({ path: '#/playground?model=m_hard_s&compare=1&modelB=m_shapes_n', predict: async (_, opts) => makePred([makeBox(0, opts?.model_id === 'm_hard_s' ? 'circle' : 'square', 0.9, 10, 10, 60, 60)], { model_id: opts?.model_id ?? 'm_hard_s', image: { width: 320, height: 180 } }) });
    const vc = await loadLocalVideo(sCmp.target, new File(['v'], 'compare-seek.mp4', { type: 'video/mp4' }), { width: 320, height: 180, duration: 5 });
    await until(() => sCmp.target.querySelector('[data-class-diff]'), 'initial compare');
    click(q<HTMLInputElement>(vc.bar, 'input[role="switch"]')); click(q<HTMLButtonElement>(vc.bar, 'button[aria-label="Step forward 1 frame"]')); vc.vid.fire('seeked'); flushSync();
    expect([sCmp.target.querySelector('[data-class-diff]'), sCmp.target.querySelector('.copy-json'), qa(sCmp.target, '#pg-panel tbody tr').length, sCmp.target.querySelector('#pg-panel .placeholder')?.textContent?.includes('click Detect frame')]).toEqual([null, null, 0, true]);
    vc.vid.fire('error'); flushSync();
    expect(sCmp.target.querySelector('.vb-facts, .vfoot')?.textContent).toContain('Video unavailable');
  });

  it.each([false, true])('hides old video results from seek through prediction (compare=%s)', async (compare) => {
    const { target, bar, vid, calls } = await openPlayback('step.mp4', compare), sides = compare ? 2 : 1;
    await until(() => calls.length === sides, 'initial'); answerFrame(calls, 1);
    await until(() => target.querySelector('button[aria-label="Export detections JSON"]'), 'ready');
    if (compare) click(btn(target, 'Model B', '[role="radio"]'));
    const rows = () => qa(target, '#pg-panel tbody tr').length; expect(rows()).toBe(1);
    click(q<HTMLButtonElement>(bar, '[data-video-action="step-fwd"]'));
    expect(target.querySelector('.copy-json, button[aria-label="Export detections JSON"]')).toBeNull();
    vid.fire('seeked'); await until(() => calls.length === sides * 2, 'next');
    expect([rows(), target.querySelector('.stage [data-box], .copy-json, .timing')]).toEqual([0, null]);
    const next = calls.slice(sides); next.find((c) => c.model === 'm_hard_s')!.resolve(fakeBatchPred('m_hard_s', 2));
    if (compare) { await sleep(10); expect(rows()).toBe(0); next.find((c) => c.model === 'm_shapes_n')!.resolve(fakeBatchPred('m_shapes_n', 3)); }
    await until(() => rows() === (compare ? 3 : 2), 'new rows');
    vid.fire('play'); vid.setTime(1); vid.fire('pause'); flushSync();
    expect(target.querySelector('#pg-panel tbody tr, .copy-json, button[aria-label="Export detections JSON"]')).toBeNull();
  });

  it.each(['automatic', 'manual'])('hides earlier A result until redetection when B fails (%s pause)', async (pause) => {
    const encode = vi.fn((cb: BlobCallback) => cb(makeJpeg()));
    const { target, bar, vid, calls } = await startComparison('pause.mp4', encode), live = calls.slice(2);
    const finishA = () => live.find((c) => c.model === 'm_hard_s')!.resolve(fakeBatchPred('m_hard_s', 2));
    if (pause === 'automatic') { finishA(); await until(() => qa(target, '#pg-panel tbody tr').length === 2, 'live A'); }
    vid.setTime(0.9); live.find((c) => c.model === 'm_shapes_n')!.reject(new Error('Model B failed'));
    if (pause === 'manual') { await until(() => findBtn(target, 'Retry B'), 'B failed'); vid.fire('pause'); finishA(); }
    await until(() => !q<HTMLButtonElement>(bar, '[data-video-action="detect"]').disabled && bar.querySelector('button[aria-label="Play video"]'), 'paused');
    const prev = () => target.querySelector('.stage [data-box], #pg-panel tbody tr, .copy-json, button[aria-label="Export detections JSON"]');
    if (pause === 'automatic') vid.fire('pause'); flushSync();
    expect([encode.mock.calls.length, findBtn(target, 'Retry B'), prev()]).toEqual([2, undefined, null]);
    click(q<HTMLButtonElement>(bar, '[data-video-action="detect"]')); await until(() => calls.length === 6, 'paused predict');
    answerFrame(calls.slice(4), 3); await until(() => qa(target, '#pg-panel tbody tr').length === 3, 'paused rows');
    expect(target.querySelector('.src-name')?.textContent).toContain('0.90s');
  });

  it.each([
    { side: 'A', auto: true, failsAgain: false }, { side: 'B', auto: true, failsAgain: false },
    { side: 'B', auto: false, failsAgain: false }, { side: 'B', auto: true, failsAgain: true },
  ])('uses paused frame when replacing failed Model $side (Auto=$auto, failsAgain=$failsAgain)', async ({ side, auto, failsAgain }) => {
    const { target, bar, vid, calls, predictSpy, encodes } = await startComparison('replace.mp4');
    vid.setTime(0.9); answerFrame(calls.slice(2), 2, { model: side === 'A' ? 'm_hard_s' : 'm_shapes_n', message: 'Model failed' });
    await until(() => bar.querySelector('button[aria-label="Play video"]'), 'auto-pause'); vid.fire('pause'); flushSync();
    if (!auto) click(q<HTMLInputElement>(bar, 'input[role="switch"]'));
    setInput(q<HTMLSelectElement>(target, `aside.rail select[aria-label="Model ${side}"]`), 'm_shapes_s', 'change');
    expect(calls).toHaveLength(4);
    if (!auto) { expect(encodes).toHaveLength(0); click(q<HTMLButtonElement>(bar, '[data-video-action="detect"]')); }
    const paused = makeJpeg(); encodes.shift()!(paused); await until(() => calls.length === 6, 'replacement');
    for (const [input] of predictSpy.mock.calls.slice(4)) expect(input.kind === 'file' && input.file).toBe(paused);
    answerFrame(calls.slice(4), 3, failsAgain ? { model: 'm_shapes_s', message: 'Replacement failed' } : undefined);
    if (failsAgain) { await until(() => findBtn(target, 'Retry B'), 'manual retry'); expect(encodes).toHaveLength(0); return; }
    await until(() => target.querySelector('[data-class-diff]'), 'replacement comparison');
    expect(target.querySelector('.src-name')?.textContent).toContain('0.90s');
  });

  it('supersedes pending Model B on step/scrub/pause, discards late encodes, and retries Model A on paused playhead', async () => {
    for (const action of ['step', 'scrub', 'pause'] as const) {
      const { target, bar, vid, calls } = await openPlayback('step.mp4', true);
      await until(() => calls.length === 2, 'init'); const b = calls.find((c) => c.model === 'm_shapes_n')!;
      calls.find((c) => c.model === 'm_hard_s')!.resolve(fakeBatchPred('m_hard_s', 1));
      await until(() => target.querySelector('#pg-panel tbody tr'), 'A');
      if (action === 'pause') { vid.fire('play'); vid.setTime(0.9); vid.fire('pause'); }
      else { if (action === 'step') click(q<HTMLButtonElement>(bar, '[data-video-action="step-fwd"]')); else setInput(q<HTMLInputElement>(bar, '.scrubber input'), '0.9'); vid.fire('seeked'); }
      await until(() => calls.length === 4, action); expect(b.signal?.aborted).toBe(true);
      answerFrame(calls.slice(2), 2); await until(() => qa(target, '#pg-panel tbody tr').length === 2, 'updated');
      cleanupPlayground();
    }

    const encodes: BlobCallback[] = [], jpeg = makeJpeg();
    const { target, bar, vid, calls } = await openPlayback('retry.mp4', false, (cb) => encodes.push(cb));
    const auto = q<HTMLInputElement>(bar, 'input[role="switch"]');
    click(auto); encodes.shift()!(jpeg); await Promise.resolve(); flushSync(); expect(calls).toHaveLength(0);
    click(auto); encodes.shift()!(jpeg); await until(() => calls.length === 1, 'init');
    vid.fire('play'); vid.setTime(0.9); calls[0]!.reject(new Error('Model A failed'));
    const retry = await until(() => findBtn(target, /^Retry$/), 'A failure');
    vid.fire('pause'); click(retry); encodes.shift()!(jpeg); await until(() => calls.length === 2, 'retry');
    calls[1]!.resolve(fakeBatchPred('m_hard_s', 2));
    await until(() => target.querySelector('.src-name')?.textContent?.includes('0.90s'), 'retry 0.90s');
  });

  it('tracks engine-kept boxes, skipFrames/reset timing, and lasting_tracks under last class', async () => {
    expect([[null, 100], [100, null], [100, 100], [200, 100], [0, 33], [0, 50], [0, 67], [0, 100], [0, 1000], [0, NaN]].map(([a, b]) => skippedFrames(a!, b!)))
      .toEqual([0, 0, 0, 0, 0, 1, 1, 2, 29, 0]);

    const wasm = makeFakeWasm({ withTracker: true, trackerMode: 'passthrough' }), { ctrl, pred } = mountTracker(wasm.makeEngine(), { frameKey: 'still', iou: 0.7 });
    ctrl.setEnabled(true);
    const bal = balancedPrediction([makeBox(0, 'circle', 0.9, 0, 0, 100, 100), makeBox(0, 'circle', 0.8, 15, 0, 115, 100)]);
    pred.set(bal); flushSync(); await vi.waitFor(() => expect(wasm.spy.updates[0]).toHaveLength(2));
    const acc = { ...bal, effective: { ...bal.effective!, preset: 'accurate' as const } };
    pred.set(acc); flushSync(); pred.set({ ...acc, inference: { mode: 'tta', hflip: true, scales: [1] } }); flushSync();
    expect(wasm.spy.updates).toHaveLength(3);

    const wasmS = makeFakeWasm({ withTracker: true }), t = mountTracker(wasmS.makeEngine(), { frameKey: 'video:1:0', frameMeta: { frame: 0, timestampMs: 0 } });
    let frame = 0;
    const show = async (timestampMs: number) => {
      const n = wasmS.spy.updates.length; t.frameKey.set(`video:1:${++frame}`); t.frameMeta.set({ frame, timestampMs }); t.pred.set({ ...predFrame(10), model_id: t.modelId.get()! }); flushSync();
      await vi.waitFor(() => expect(wasmS.spy.updates).toHaveLength(n + 1)); return wasmS.spy.skips.splice(0);
    };
    t.ctrl.setEnabled(true);
    for (const [ms, skips] of [[500, []], [600, [2]], [1600, [29]], [900, []], [1000, [2]]] as const) expect(await show(ms)).toEqual(skips);
    expect(wasmS.spy.created).toMatchObject([{ trackBuffer: 60 }]);
    for (const [i, change] of [() => t.ctrl.reset(), () => t.conf.set(0.4), () => t.modelId.set('m2'), () => t.mediaKey.set('video:2')].entries()) {
      change(); flushSync(); const ms = 5000 * (i + 1); expect([await show(ms), await show(ms + 100)]).toEqual([[], [2]]);
    }
    const old = makeFakeWasm({ withTracker: true, countsSkipped: false }), o = mountTracker(old.makeEngine(), { frameKey: 'video:1:1', frameMeta: { frame: 1, timestampMs: 0 } });
    o.ctrl.setEnabled(true); o.pred.set(predFrame(10)); flushSync(); await vi.waitFor(() => expect(old.spy.updates).toHaveLength(1));
    o.frameKey.set('video:1:2'); o.frameMeta.set({ frame: 2, timestampMs: 1000 }); o.pred.set(predFrame(20)); flushSync();
    expect([old.spy.skips, old.spy.created[0]!.trackBuffer]).toEqual([[], undefined]);

    const runRec = (...results: (readonly [ms: number | null, ...boxes: (readonly [id: number, cls: number])[]])[]) => {
      const rec = new TrackHistoryRecorder();
      for (const [i, [ms, ...boxes]] of results.entries()) rec.record(i, ms, boxes.map(([track_id, cls]) => ({ track_id, class: cls, name: '', score: 0.9, x1: 0, y1: 0, x2: 9, y2: 9 })), ['person', 'car']);
      return rec.summary();
    };
    const lasting = (...times: (number | null)[]) => runRec(...times.map((ms) => [ms, [1, 0] as const] as const)).lasting_tracks;
    expect([lasting(500), lasting(500, 1499), lasting(500, 1500), lasting(5000, 4000), lasting(null)]).toEqual([0, 0, 1, 1, 1]);
    const s = runRec([0, [1, 0], [2, 0]], [400, [1, 0], [3, 1]], [1000, [1, 1], [4, 0]]);
    expect(s).toMatchObject({ active_tracks: 2, unique_tracks: 4, lasting_tracks: 1, observations_recorded: 6 });
    expect(s.by_class).toEqual([{ class_id: 1, class_name: 'car', unique_tracks: 2, lasting_tracks: 1, observations: 4 }, { class_id: 0, class_name: 'person', unique_tracks: 2, lasting_tracks: 0, observations: 2 }]);
  });

  it('bridges FoloTracker lifecycle/trails/badges, guards duplicate/mismatched frames, and exports bounded CSV/JSON trajectories', async () => {
    const withT = makeFakeWasm({ withTracker: true }), e1 = withT.makeEngine(), e2 = makeFakeWasm({ withTracker: false }).makeEngine();
    const tr = await e1.createTracker(trackerOptionsForConf(0.25)); expect([tr !== null, e1.capabilities.tracker, await e2.createTracker(), e2.capabilities.tracker]).toEqual([true, true, null, false]);
    tr!.free(); expect(withT.spy.frees).toBe(1);
    expect(detectorInfoBadge(makeDetectorInfo({ backend: 'webgpu', device: 'gpu:0', adapter: 'RTX 4080', arch: 'folo2-s', family: 'folo2', headMode: 'o2o', hasO2o: true, hasIouHead: true, precision: 'f16' }))).toBe('folo2-s · FOLO v2 · o2o · IoU head · f16');

    const hist = new TrackTrailHistory(3, 1);
    expect(hist.update([{ track_id: 1, class: 0, x1: 0, y1: 0, x2: 20, y2: 20 }])).toEqual([]);
    hist.update([{ track_id: 1, class: 0, x1: 10, y1: 0, x2: 30, y2: 20 }]); hist.update([{ track_id: 1, class: 0, x1: 20, y1: 0, x2: 40, y2: 20 }]);
    const t4 = hist.update([{ track_id: 1, class: 0, x1: 30, y1: 0, x2: 50, y2: 20 }]);
    expect([t4[0]!.points.length, hist.update([]).length, hist.update([]).length, formatBoxChipText({ class: 0, score: 0.91, track_id: 4 }, ['circle'], true)]).toEqual([3, 1, 0, '#4 circle 0.91']);
    const { ctx, texts, lines } = mockCanvas2d({ stubPrototype: false });
    drawAnnotations(ctx, { boxes: [{ class: 0, score: 0.91, x1: 30, y1: 0, x2: 50, y2: 20, track_id: 4 }], trails: t4, classes: ['circle'], labels: true, scores: true }, { ox: 0, oy: 0, width: 320, height: 180 });
    expect([lines.length >= 2, texts.includes('#4 circle 0.91')]).toEqual([true, true]);

    const { ctrl: cNo, host: hNo } = mountTracker(e2, { webcam: true, mediaBar: { camActive: signal(true), videoUrl: signal(null), videoReady: signal(false), fps: signal(24), latencyMs: signal(12) } });
    expect([q<HTMLInputElement>(hNo, '[data-track-toggle] input[role="switch"]').disabled, cNo.disabledReason.get()?.includes('FoloTracker')]).toEqual([true, true]);
    const failEngine = new BrowserEngine(async () => { throw new ApiError(0, 'wasm_not_built', 'not built'); });
    const { ctrl: cFail } = mountTracker(failEngine, { webcam: true }); cFail.setEnabled(true); flushSync();
    await vi.waitFor(() => expect(cFail.disabledReason.get()).toContain('folo-wasm')); failEngine.dispose();

    const wasmB = makeFakeWasm({ withTracker: true });
    const { ctrl: cb, host, pred: predB, iou, maxDet, view: viewB, frameKey, frameMeta } = mountTracker(wasmB.makeEngine(), {
      frameKey: 'video:1:1', frameMeta: { frame: 1, timestampMs: 33 }, classes: ['circle', 'square'], mediaBar: {},
    });
    const toggle = q<HTMLInputElement>(host, '[data-track-toggle] input[role="switch"]'); toggle.focus(); cb.setEnabled(true); flushSync();
    const csvBtn = q<HTMLButtonElement>(host, '[data-export-tracks="csv"]'), jsonBtn = q<HTMLButtonElement>(host, '[data-export-tracks="json"]');
    const fb1 = predFrame(10); predB.set(fb1); flushSync(); await vi.waitFor(() => expect(cb.boxesFor(fb1)?.[0]?.track_id).toBe(1));
    expect(document.activeElement).toBe(toggle);
    predB.set(predFrame(10)); iou.set(0.7); maxDet.set(10); flushSync(); expect(wasmB.spy.updates).toHaveLength(1);
    frameKey.set('video:1:2'); frameMeta.set({ frame: 2, timestampMs: 1033 });
    predB.set({ ...predFrame(20), boxes: [makeBox(0, 'circle', 0.9, 20, 20, 60, 60), makeBox(1, 'square', 0.88, 90, 30, 140, 80)] }); flushSync();
    expect(cb.summary.get()).toMatchObject({ active_tracks: 2, unique_tracks: 2, lasting_tracks: 1, observations_recorded: 3 });
    const dl = mockDownloads('blob:track-'); csvBtn.click(); jsonBtn.click();
    const csvText = await dl.blobs[0]!.text(), jsonParsed = JSON.parse(await dl.blobs[1]!.text());
    expect([csvText.includes('2,1033,2,1,square,0.88,90,30,140,80\r\n'), jsonParsed.source, jsonParsed.summary.unique_tracks, pendingBlobRevokeCount()]).toEqual([true, 'clip.mp4', 2, 2]);
    revokePendingBlobUrls(); click(q<HTMLButtonElement>(host, '[data-clear-tracks]')); expect([wasmB.spy.resets, csvBtn.disabled]).toEqual([1, true]); viewB.unmount();

    const pWebgpu: Prediction = { ...predFrame(20), backend: 'webgpu', device: 'gpu:0' }, trackedBox = { ...pWebgpu.boxes[0]!, track_id: 7 };
    const json = predictionJson(pWebgpu, true, [trackedBox], { conf: 0.25, iou: 0.45, maxDet: 300, o2o: false });
    vi.spyOn(HTMLElement.prototype, 'clientWidth', 'get').mockReturnValue(640); vi.spyOn(HTMLElement.prototype, 'clientHeight', 'get').mockReturnValue(360);
    const info = makeDetectorInfo({ backend: 'webgpu', device: 'gpu:0', adapter: 'RTX 4080', arch: 'folo2-n', family: 'folo2', headMode: 'o2m', hasIouHead: true, precision: 'f16' });
    const { container: uiHost } = mountView(() => (
      <div>
        <DetectionView src="data:image/gif;base64,R0lGODlhAQABAAAAACw=" width={640} height={360} alt="tracked" boxes={[trackedBox]} trails={[{ track_id: 7, class: 0, points: [{ x: 10, y: 20 }, { x: 30, y: 40 }] }]} classes={['circle']} />
        <ResultsPanel result={{ boxes: [trackedBox], ms: 0.1 }} rows={[{ b: trackedBox, i: 0 }]} predicting={false} notice={null} json={json} pred={pWebgpu} hidden={new Set()} tabRow={0} activeIdx={null} selectedIdx={null} onrowkey={() => {}} />
        <PlaygroundTiming compare={false} narrow={false} modelA={null} modelB={null} predA={pWebgpu} predB={null} predictingA={false} predictingB={false} resultMsA={0.1} adapter="RTX 4080" engineInfo={info} />
      </div>
    ));
    expect([uiHost.querySelector('.track-id')?.textContent, uiHost.querySelector('svg.trails polyline')?.getAttribute('points'), uiHost.querySelector('tbody tr')?.getAttribute('aria-label')?.includes('track #7'), uiHost.querySelector('[data-browser-engine-info]')?.textContent?.includes('folo2-n · FOLO v2')]).toEqual(['#7', '10.0,20.0 30.0,40.0', true, true]);

    const rec = new TrackHistoryRecorder(3, 100);
    rec.record(1, 33, [{ track_id: 1, class: 0, name: '=person', score: 0.91, x1: 10, y1: 20, x2: 50, y2: 80 }, { track_id: 2, class: 1, name: 'car', score: 0.85, x1: 100, y1: 40, x2: 200, y2: 120 }], ['=person', 'car']);
    const s2r = rec.record(2, 67, [{ track_id: 1, class: 0, name: '=person', score: 0.93, x1: 14, y1: 22, x2: 54, y2: 82 }, { track_id: 3, class: 0, name: '=person', score: 0.77, x1: 60, y1: 30, x2: 90, y2: 70 }], ['=person', 'car']);
    expect([s2r.truncated, toCsv(TRACK_CSV_HEADERS, buildTrackExportCsvRows(rec.observations())).includes("2,67,1,0,'=person,0.93,14,22,54,82\r\n"), buildTrackExportJson({ sourceName: 'traffic.mp4', mode: 'video', modelId: 'm_1', modelName: 'folo-s', summary: s2r, observations: rec.observations() }).summary.unique_tracks]).toEqual([true, true, 3]);

    const wasm2 = makeFakeWasm({ withTracker: true }), { ctrl: c2, frameKey: fk2, frameMeta: fm2, pred: p2, matches } = mountTracker(wasm2.makeEngine(), {
      frameKey: 'video:1:2', frameMeta: { frame: 2, timestampMs: 67 }, matches: false, classes: ['circle', 'square'], pred: predFrame(10), maxObservations: 1,
    });
    c2.setEnabled(true); flushSync(); await vi.waitFor(() => expect(wasm2.spy.created).toHaveLength(1)); expect(c2.getObservations()).toEqual([]);
    p2.set(predFrame(99)); matches.set(true); flushSync();
    fk2.set('video:1:3'); fm2.set({ frame: 3, timestampMs: 100 }); p2.set({ ...predFrame(120), boxes: [makeBox(1, 'square', 0.9, 120, 20, 160, 60)] }); flushSync();
    expect([c2.summary.get().unique_tracks, c2.getObservations().length, c2.exportTracksCsv(), toast.items.at(-1)?.detail]).toEqual([2, 1, true, '1 unique track · 1 row.']);
  });
});
