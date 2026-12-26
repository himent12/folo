// @vitest-environment happy-dom
// Playground multi-image batch filmstrip/QA/exports, local video scrubber, live webcam, and ByteTrack tracking tests.
import { flush as flushSync, signal, type Signal } from 'fw';
import { afterEach, describe, expect, it, vi } from 'vitest';
import { ApiError, type Api } from '$lib/api/client';
import { MockApi } from '$lib/api/mock';
import type { Prediction } from '$lib/api/types';
import DetectionView from '$lib/detect/DetectionView';
import { BrowserEngine, detectorInfoBadge } from '$lib/inference/browser';
import { parse, router } from '$lib/router';
import { pendingBlobRevokeCount, revokePendingBlobUrls, toCsv } from '$lib/tableExport';
import { toast } from '$lib/ui/toast';
import Playground from '../Playground';
import { drawAnnotations } from './export';
import type { MediaMode } from './media';
import MediaBar from './MediaBar';
import { predictionJson } from './playgroundState';
import ResultsPanel from './ResultsPanel';
import {
  btn, cleanupPlayground, click, findBtn, makeAbortablePredict, makeBox, makeDeferred, makeDenseBoxes,
  makeDetectorInfo, makeFakeMediaSession, makeFakeWasm, makeImageFile, makePred, makeTrackingInput,
  mockCanvas2d, mockDownloads, mockVideoMedia, mockWebcam, mountPlaygroundView, mountView, onTestCleanup,
  PNG_HEAD, q, qa, selectFiles, setInput, setupVideoElement, sleep, until,
} from './testHelpers';
import { PlaygroundTiming } from './TimingBar';
import {
  buildTrackExportCsvRows, buildTrackExportJson, formatBoxChipText, TRACK_CSV_HEADERS,
  TrackHistoryRecorder, TrackTrailHistory, trackerOptionsForConf, useTracking,
} from './tracking';

const pg = () => <Playground />;
const mountPg = (opts: Parameters<typeof mountPlaygroundView>[1] = {}) => mountPlaygroundView(pg, { path: '#/playground?model=m_hard_s', syncHistory: true, ...opts });
const predFrame = (x: number, score = 0.9, modelId = 'm1'): Prediction =>
  makePred([makeBox(0, 'circle', score, x, 20, x + 40, 60)], { model_id: modelId, image: { width: 640, height: 360 }, device: 'cpu', backend: 'cpu' });
const fakeBatchPred = (modelId: string, count: number): Prediction =>
  makePred(Array.from({ length: count }, (_, i) => makeBox(i % 2, i % 2 === 0 ? 'circle' : 'square', Number((0.95 - i * 0.1).toFixed(2)), 10 + i * 20, 10, 40 + i * 20, 40)), { model_id: modelId, image: { width: 320, height: 240 }, device: 'cpu' });
const WEBM_10FPS = new Uint8Array([
  0x1a, 0x45, 0xdf, 0xa3, 0x84, 0x42, 0x86, 0x81, 0x01, 0x18, 0x53, 0x80, 0x67, 0xff,
  0x15, 0x49, 0xa9, 0x66, 0x87, 0x2a, 0xd7, 0xb1, 0x83, 0x0f, 0x42, 0x40,
  0x16, 0x54, 0xae, 0x6b, 0x88, 0xae, 0x86, 0xd7, 0x81, 0x01, 0x83, 0x81, 0x01,
  0x1f, 0x43, 0xb6, 0x75, 0x99, 0xe7, 0x81, 0x00,
  0xa3, 0x85, 0x81, 0x00, 0x00, 0x80, 0x00, 0xa3, 0x85, 0x81, 0x00, 0x64, 0x80, 0x00, 0xa3, 0x85, 0x81, 0x00, 0xc8, 0x80, 0x00,
]);

async function setupBatch(predictImpl?: Api['predict'], path = '#/playground?model=m_hard_s') {
  vi.stubGlobal('createImageBitmap', async () => ({ width: 320, height: 240, close: () => {} }));
  const dl = mockDownloads('blob:batch-'), res = mountPlaygroundView(pg, { path, predict: predictImpl });
  await until(() => res.target.querySelector('.model-pick, #compare-meta-B'), 'model picker');
  return {
    ...res, dl,
    pickFiles: (files: File[]) => selectFiles(q<HTMLInputElement>(res.target, 'input[type="file"][multiple]'), files),
    badge: (idx: number) => res.target.querySelector(`[data-batch-idx="${idx}"] [data-batch-badge]`)?.textContent,
    pos: () => res.target.querySelector('[data-batch-pos]')?.textContent?.trim(),
    nextBtn: () => q<HTMLButtonElement>(res.target, 'button[aria-label="Next image"]'),
    prevBtn: () => q<HTMLButtonElement>(res.target, 'button[aria-label="Previous image"]'),
    runAll: () => btn(res.target, 'Run all', '[data-batch-bar] button'),
  };
}

async function loadLocalVideo(target: HTMLElement, file: File, videoOpts: { width?: number; height?: number; duration?: number } = {}) {
  await until(() => target.querySelector('input[accept*="video/mp4"]'), 'video file input');
  const videoInput = qa<HTMLInputElement>(target, 'input[type="file"]').find((i) => i.accept.startsWith('video/mp4'))!;
  selectFiles(videoInput, [file]);
  const bar = await until(() => target.querySelector<HTMLElement>('[data-media-bar="video"]'), 'video bar');
  const decoder = q<HTMLVideoElement>(target, 'video.media-decoder'), vid = setupVideoElement(decoder, { duration: 5, ...videoOpts });
  vid.fire('loadedmetadata'); vid.fire('loadeddata');
  return { bar, decoder, videoInput, vid };
}

function mountTracker(engine: BrowserEngine, opts: {
  mediaMode?: Signal<MediaMode>; mediaKey?: Signal<string | null>; frameKey?: Signal<string | null>;
  frameMeta?: Signal<{ frame: number; timestampMs: number } | null>; predMatchesFrame?: Signal<boolean>;
  modelId?: Signal<string | null>; classes?: Signal<string[]>; pred?: Signal<Prediction | null>;
  iou?: Signal<number>; maxDet?: Signal<number>; maxObservations?: number; withMediaBar?: boolean; mediaBarOverrides?: Record<string, unknown>;
} = {}) {
  const mediaMode = opts.mediaMode ?? signal<MediaMode>('video'), mediaKey = opts.mediaKey ?? signal<string | null>('video:1');
  const modelId = opts.modelId ?? signal<string | null>('m1'), classes = opts.classes ?? signal<string[]>(['circle']);
  const pred = opts.pred ?? signal<Prediction | null>(null), iou = opts.iou ?? signal(0.45), maxDet = opts.maxDet ?? signal(300);
  const fakeMedia = opts.withMediaBar ? makeFakeMediaSession({ mode: mediaMode, ...opts.mediaBarOverrides }) : null;
  let ctrl!: ReturnType<typeof useTracking>;
  const view = mountView(() => {
    ctrl = useTracking(makeTrackingInput({
      engine, mediaMode: () => mediaMode.get(), mediaKey: () => mediaKey.get(),
      ...(opts.frameKey ? { frameKey: () => opts.frameKey!.get() } : {}),
      ...(opts.frameMeta ? { frameMeta: () => opts.frameMeta!.get() } : {}),
      ...(opts.predMatchesFrame ? { predMatchesFrame: () => opts.predMatchesFrame!.get() } : {}),
      sourceName: () => 'clip.mp4', modelId: () => modelId.get(), modelName: () => 'shapes-s',
      classes: () => classes.get(), pred: () => pred.get(), iou: () => iou.get(), maxDet: () => maxDet.get(),
      ...(opts.maxObservations !== undefined ? { maxObservations: opts.maxObservations } : {}),
    }));
    return fakeMedia ? <MediaBar media={fakeMedia} predicting={false} tracking={ctrl} /> : <div />;
  });
  return { ctrl, view, host: view.container, mediaKey, modelId, classes, pred, iou, maxDet };
}

afterEach(cleanupPlayground);

describe('Playground multi-image batch filmstrip & QA filter', () => {
  it('keeps B-only class visibility within the batch and resets it for a new batch', async () => {
    const { target, pickFiles, nextBtn, prevBtn } = await setupBatch(async (_, opts) => makePred(
      [makeBox(0, opts.model_id === 'm_fast_n' ? 'bolt' : 'circle', 0.9)], { model_id: opts.model_id },
    ), '#/playground?model=m_shapes_n&compare=1&modelB=m_fast_n');
    const countB = () => qa(target, '.ab-sum .k-vals > span')[2]?.textContent?.trim();
    const ready = () => until(() => target.querySelector('.ab-sum .delta'), 'both models answered');
    pickFiles([makeImageFile('one.png'), makeImageFile('two.png')]);
    await ready();
    click(btn(target, 'Model B', '[role="radio"]'));
    click(btn(target, 'Classes', '[role="tab"]'));
    click(await until(() => findBtn(target, 'bolt', '#pg-panel ul.counts button'), 'bolt class'));
    expect(countB()).toBe('B 0');
    for (const step of [nextBtn, prevBtn]) {
      click(step());
      await ready();
      expect(countB()).toBe('B 0');
    }
    pickFiles([makeImageFile('other.png'), makeImageFile('another.png')]);
    await until(() => target.querySelector('.src-name')?.textContent === 'other.png', 'new batch');
    await ready();
    expect(countB()).toBe('B 1');
  });

  it('loads multiple images, runs Run All, steps with buttons/keyboard, exports JSON/CSV, and supports Compare A/B', async () => {
    const files = [makeImageFile('img-1.png'), makeImageFile('img-22.png'), makeImageFile('img-333.png')];
    const countsBySize = new Map([[files[0]!.size, 1], [files[1]!.size, 3], [files[2]!.size, 2]]);
    const predictSpy = vi.fn<Api['predict']>(async (input, opts) => fakeBatchPred(opts.model_id, countsBySize.get(input.kind === 'file' ? input.file.size : 0) ?? 1));
    const { target, dl, pickFiles, badge, pos, nextBtn, runAll } = await setupBatch(predictSpy);
    pickFiles(files);
    await until(() => qa(target, '[data-batch-filmstrip] [role="option"]').length === 3, '3 thumbnails');
    await until(() => badge(0) === '1', 'first image badge');
    expect([pos(), predictSpy.mock.calls.length]).toEqual(['1 / 3', 1]);
    runAll().click(); await until(() => badge(2) === '2', 'third image badge');
    expect([badge(1), predictSpy.mock.calls.length, target.querySelector('[data-batch-summary]')?.textContent]).toEqual(['3', 3, expect.stringContaining('3/3 run')]);
    expect(target.querySelector('[data-batch-summary]')?.textContent).toContain('6 dets');
    click(nextBtn()); expect([pos(), target.querySelector('.src-name')?.textContent]).toEqual(['2 / 3', 'img-22.png']);
    window.dispatchEvent(new KeyboardEvent('keydown', { key: 'ArrowRight', bubbles: true })); flushSync();
    expect([pos(), target.querySelector('.src-name')?.textContent]).toEqual(['3 / 3', 'img-333.png']);
    window.dispatchEvent(new KeyboardEvent('keydown', { key: 'ArrowLeft', bubbles: true })); flushSync();
    expect([pos(), predictSpy.mock.calls.length]).toEqual(['2 / 3', 3]);
    const jsonBtn = q<HTMLButtonElement>(target, 'button[aria-label="Export batch JSON"]'), csvBtn = q<HTMLButtonElement>(target, 'button[aria-label="Export batch CSV"]');
    expect([jsonBtn.disabled, csvBtn.disabled]).toEqual([false, false]); jsonBtn.click(); csvBtn.click(); expect(dl.clickSpy).toHaveBeenCalledTimes(2);
    btn(target, 'Compare A/B').click(); await until(() => target.querySelector('[data-compare-view]'), 'compare stage');
    expect(target.querySelector('[data-batch-bar]')).not.toBeNull(); nextBtn().click();
    await until(() => pos() === '3 / 3', 'stepped to image 3'); expect(target.querySelector('[data-compare-view]')).not.toBeNull();
  });

  it('aborts Run All on Stop/unmount/Compare/threshold, revokes URLs, handles decode races, and preserves errors/focus/Compare labels', async () => {
    const ab1 = makeAbortablePredict(), s1 = await setupBatch(ab1.predictSpy);
    s1.pickFiles([makeImageFile('a.png'), makeImageFile('bb.png'), makeImageFile('ccc.png')]);
    await until(() => ab1.calls.length === 1, 'initial predict'); ab1.calls[0]!.resolve(fakeBatchPred('m_hard_s', 2));
    await until(() => s1.badge(0) === '2', 'img 0 done'); s1.runAll().click(); await until(() => ab1.calls.length === 2, 'img 1 in flight');
    click(btn(s1.target, 'Stop', '[data-batch-bar] button'));
    expect([ab1.signals[1]?.aborted, ab1.predictSpy.mock.calls.length, s1.badge(1)]).toEqual([true, 2, '—']);
    click(q<HTMLButtonElement>(s1.target, 'button[aria-label="Clear image"]'));
    expect([s1.target.querySelector('[data-batch-bar]'), s1.dl.createdUrls.length]).toEqual([null, 3]);
    for (const u of s1.dl.createdUrls) expect(s1.dl.revokedUrls).toContain(u);
    cleanupPlayground();

    const ab2 = makeAbortablePredict(), s2 = await setupBatch(ab2.predictSpy);
    s2.pickFiles([makeImageFile('x.png'), makeImageFile('yy.png')]);
    await until(() => qa(s2.target, '[data-batch-filmstrip] [role="option"]').length === 2, '2 thumbs');
    s2.runAll().click(); await until(() => ab2.signals.length >= 2, 'runAll signal'); s2.view.unmount();
    expect([ab2.signals.every((s) => s.aborted), s2.dl.createdUrls.length]).toEqual([true, 2]);
    for (const u of s2.dl.createdUrls) expect(s2.dl.revokedUrls).toContain(u);
    cleanupPlayground();

    const ab3 = makeAbortablePredict(), s3 = await setupBatch(ab3.predictSpy);
    s3.pickFiles([makeImageFile('p1.png'), makeImageFile('p22.png'), makeImageFile('p333.png')]);
    await until(() => ab3.calls.length === 1, 'initial single predict'); click(s3.runAll()); expect(ab3.calls[0]!.signal?.aborted).toBe(true);
    await until(() => ab3.calls.length === 2, 'batch runAll item 0'); ab3.calls[1]!.resolve(fakeBatchPred('m_hard_s', 2));
    await until(() => ab3.calls.length === 3, 'batch runAll item 1'); expect(s3.target.querySelector('.stage .busy')).toBeNull();
    click(s3.nextBtn()); expect(s3.target.querySelector('.stage .busy')).not.toBeNull();
    click(s3.prevBtn()); expect(s3.target.querySelector('.stage .busy')).toBeNull();
    click(btn(s3.target, 'Compare A/B'));
    expect([ab3.calls[2]!.signal?.aborted, qa(s3.target, '[data-batch-bar] button').some((b) => b.textContent?.includes('Stop'))]).toEqual([true, false]);
    cleanupPlayground();

    const ab4 = makeAbortablePredict(), s4 = await setupBatch(ab4.predictSpy);
    s4.pickFiles([makeImageFile('t1.png'), makeImageFile('t22.png')]);
    await until(() => ab4.calls.length === 1, 'item 0 started'); ab4.calls[0]!.resolve(fakeBatchPred('m_hard_s', 2));
    await until(() => s4.badge(0) === '2', 'item 0 cached'); s4.runAll().click(); await until(() => ab4.calls.length === 2, 'item 1 in flight');
    setInput(q<HTMLInputElement>(s4.target, 'input[type="range"]'), '0.5'); expect([ab4.signals[1]?.aborted, s4.badge(0)]).toEqual([true, '2']);
    router.route = parse('#/playground?model=m_shapes_n'); flushSync(); await until(() => s4.badge(0) !== '2', 'stale badge cleared');

    let decodeIdx = 0;
    vi.stubGlobal('createImageBitmap', async () => (++decodeIdx === 1 ? Promise.reject(new Error('corrupt')) : { width: 100, height: 100, close: () => {} }));
    s4.pickFiles([makeImageFile('bad.png'), makeImageFile('good.png')]);
    await until(() => s4.target.querySelector('.src-name')?.textContent === 'good.png', 'single valid image'); expect(s4.target.querySelector('[data-batch-bar]')).toBeNull();

    let resolveSecond!: (bmp: { width: number; height: number; close(): void }) => void, calls = 0;
    vi.stubGlobal('createImageBitmap', () => (++calls === 2 ? new Promise((r) => (resolveSecond = r)) : Promise.resolve({ width: 100, height: 100, close: () => {} })));
    const beforeUrls = s4.dl.createdUrls.length;
    s4.pickFiles([makeImageFile('slow-a.png'), makeImageFile('slow-b.png')]);
    await until(() => s4.dl.createdUrls.length === beforeUrls + 1 && calls === 2, 'slow-a URL allocated');
    const supersededUrl = s4.dl.createdUrls.at(-1)!;
    s4.pickFiles([makeImageFile('winner.png')]);
    await until(() => s4.target.querySelector('.src-name')?.textContent === 'winner.png', 'single image won');
    const winnerUrl = s4.dl.createdUrls.at(-1)!;
    resolveSecond({ width: 320, height: 240, close: () => {} });
    await until(() => s4.dl.revokedUrls.includes(supersededUrl), 'superseded URL revoked'); flushSync();
    expect([s4.target.querySelector('.src-name')?.textContent, s4.target.querySelector('[data-batch-bar]'), s4.dl.revokedUrls.includes(winnerUrl)]).toEqual(['winner.png', null, false]);
    cleanupPlayground();

    let failNow = false;
    const predictSpy = vi.fn<Api['predict']>(async (_input, opts) => (failNow ? Promise.reject(new Error('Server 500 boom')) : fakeBatchPred(opts.model_id, 1)));
    const sErr = await setupBatch(predictSpy);
    sErr.pickFiles([makeImageFile('e1.png'), makeImageFile('e22.png')]); await until(() => sErr.badge(0) === '1', 'img 0 ok');
    failNow = true; sErr.nextBtn().click(); await until(() => sErr.badge(1) === '!', 'img 1 failed');
    const callsBefore = predictSpy.mock.calls.length; sErr.runAll().click();
    await until(() => predictSpy.mock.calls.length === callsBefore + 1, 'runAll retried once');
    await sleep(30); flushSync(); expect([predictSpy.mock.calls.length, !!sErr.target.querySelector('.notice')]).toEqual([callsBefore + 1, true]);
    cleanupPlayground();

    const abCmp = makeAbortablePredict(), sCmp = await setupBatch(abCmp.predictSpy);
    sCmp.pickFiles([makeImageFile('cmp1.png'), makeImageFile('cmp22.png')]); await until(() => abCmp.calls.length === 1, 'initial predict');
    sCmp.runAll().click(); await until(() => abCmp.calls.length === 2, 'batch runAll item 0');
    btn(sCmp.target, 'Compare A/B').click();
    await until(() => abCmp.calls[1]!.signal?.aborted && abCmp.calls.filter((c) => c.model === 'm_hard_s').length >= 3, 'Model A resumed');
    abCmp.calls.filter((c) => c.model === 'm_hard_s').at(-1)!.resolve(fakeBatchPred('m_hard_s', 2));
    await until(() => sCmp.badge(0) === '2', 'Model A populated');
    cleanupPlayground();

    const dense1000 = makeDenseBoxes(1000); let allCalls = 0, exportSig: AbortSignal | undefined, exportPending = false;
    const sCap = await setupBatch((_input, opts, signal) => {
      if (opts.max_det === 30_000) {
        if (++allCalls <= 2) return Promise.reject(new Error('ALL temporarily failed'));
        exportSig = signal; exportPending = true;
        return new Promise<Prediction>((_res, rej) => signal?.addEventListener('abort', () => rej(new DOMException('Aborted', 'AbortError')), { once: true }));
      }
      return Promise.resolve(makePred(dense1000, { model_id: opts.model_id, image: { width: 320, height: 240 }, device: 'cpu' }));
    });
    sCap.pickFiles([makeImageFile('cap1.png'), makeImageFile('cap22.png')]); await until(() => sCap.badge(0)?.includes('+'), 'capped + badge');
    const allBefore = allCalls; click(sCap.nextBtn()); sCap.runAll().click();
    await until(() => sCap.badge(1)?.includes('+'), 'item 1 capped');
    await until(() => !sCap.target.querySelector('button[data-batch-run]')?.textContent?.includes('Stop'), 'Run All exited'); expect(allCalls).toBe(allBefore + 1);
    const jBtn = q<HTMLButtonElement>(sCap.target, 'button[data-batch-export="json"]');
    jBtn.click(); await until(() => exportPending, 'async export ALL started'); expect(sCap.dl.clickSpy).toHaveBeenCalledTimes(0);
    setInput(q<HTMLInputElement>(sCap.target, 'input[type="range"]'), '0.8'); jBtn.click();
    expect([exportSig?.aborted, sCap.dl.clickSpy.mock.calls.length]).toEqual([true, 1]); await Promise.resolve(); expect(sCap.dl.clickSpy).toHaveBeenCalledTimes(1);
    cleanupPlayground();

    const full1005 = [...dense1000, makeBox(1, 'square', 0.4, 5, 5, 15, 15)]; let sawAll = false;
    const denseSpy = vi.fn<Api['predict']>(async (_input, opts) => { if (opts.max_det === 30_000) sawAll = true; return makePred(opts.max_det === 30_000 ? full1005 : dense1000, { model_id: opts.model_id, image: { width: 320, height: 240 }, device: 'cpu' }); });
    const sDense = await setupBatch(denseSpy);
    sDense.pickFiles([makeImageFile('dense1.png'), makeImageFile('dense22.png')]); await until(() => sawAll, 'ALL fetched');
    sDense.runAll().click(); await until(() => sDense.target.querySelector('[data-batch-summary]')?.textContent?.includes('2/2 run'), 'both dense completed');
    expect(denseSpy.mock.calls.filter((c) => c[1].max_det === 30_000).length).toBeGreaterThanOrEqual(2);
    q<HTMLInputElement>(sDense.target, 'input[type="range"]').dispatchEvent(new KeyboardEvent('keydown', { key: 'ArrowRight', bubbles: true })); flushSync(); expect(sDense.pos()).toBe('1 / 2');
    const altEv = new KeyboardEvent('keydown', { key: 'ArrowRight', altKey: true, bubbles: true, cancelable: true });
    q(sDense.target, '[data-batch-filmstrip]').dispatchEvent(altEv); flushSync(); expect([altEv.defaultPrevented, sDense.pos()]).toEqual([false, '1 / 2']);
    sDense.pickFiles([new File([PNG_HEAD, 'a'], 'no-mime-a.png', { type: '' }), new File([PNG_HEAD, 'bb'], 'no-mime-b.png', { type: '' }), new File(['ftyp'], 'clip.mp4', { type: 'video/mp4' })]);
    await until(() => qa(sDense.target, '[data-batch-filmstrip] [role="option"]').length === 2, '2 empty-MIME images'); expect(sDense.target.querySelector('[data-media-bar]')).toBeNull();
  });

  it('preserves scroll & focus across Run all/Stop/JSON, labels Compare Model A scope, and filters QA views & exports', async () => {
    const origScroll = Element.prototype.scrollIntoView, scrollIntoViewSpy = vi.fn();
    Element.prototype.scrollIntoView = scrollIntoViewSpy; onTestCleanup(() => (Element.prototype.scrollIntoView = origScroll));
    const ab = makeAbortablePredict(), s0 = await setupBatch(ab.predictSpy);
    s0.pickFiles([makeImageFile('f1.png'), makeImageFile('f22.png')]);
    await until(() => qa(s0.target, '[data-batch-filmstrip] [role="option"]').length === 2, '2 thumbnails'); expect(scrollIntoViewSpy).not.toHaveBeenCalled();
    const strip0 = q<HTMLDivElement>(s0.target, '[data-batch-filmstrip]');
    const rect = (left: number, right: number, width: number) => ({ left, right, width, top: 0, bottom: 60, height: 60, x: left, y: 0, toJSON: () => ({}) } as DOMRect);
    vi.spyOn(strip0, 'getBoundingClientRect').mockReturnValue(rect(0, 100, 100));
    vi.spyOn(q<HTMLButtonElement>(strip0, 'button[data-batch-idx="1"]'), 'getBoundingClientRect').mockReturnValue(rect(120, 204, 84));
    strip0.scrollLeft = 0;
    await until(() => ab.calls.length === 1, 'item 0 predict'); ab.calls[0]!.resolve(fakeBatchPred('m_hard_s', 2)); await until(() => s0.badge(0) === '2', 'item 0 done');
    const cmpBtn = btn(s0.target, 'Compare A/B'); click(cmpBtn);
    const runBtn = q<HTMLButtonElement>(s0.target, 'button[data-batch-run]'), jsonBtn = q<HTMLButtonElement>(s0.target, 'button[data-batch-export="json"]'), csvBtn = q<HTMLButtonElement>(s0.target, 'button[data-batch-export="csv"]');
    expect(s0.target.querySelector('[data-batch-summary]')?.textContent).toContain('Model A ·');
    expect([runBtn.textContent?.trim(), jsonBtn.textContent?.trim(), csvBtn.textContent?.trim()]).toEqual(['Run all A', 'A JSON', 'A CSV']);
    expect([runBtn.getAttribute('aria-label'), jsonBtn.getAttribute('aria-label'), csvBtn.getAttribute('aria-label')]).toEqual([expect.stringContaining('Run all A'), expect.stringContaining('A JSON'), expect.stringContaining('A CSV')]);
    click(cmpBtn); runBtn.focus(); click(runBtn); expect([runBtn.textContent?.trim(), document.activeElement === runBtn]).toEqual(['Stop', true]);
    vi.spyOn(q<HTMLButtonElement>(strip0, 'button[data-batch-idx="0"]'), 'getBoundingClientRect').mockReturnValue(rect(-80, 4, 84));
    strip0.scrollLeft = 60; ab.calls.at(-1)!.resolve(fakeBatchPred('m_hard_s', 1));
    await until(() => runBtn.disabled && document.activeElement === jsonBtn, 'focus moved to Batch JSON'); expect(strip0.scrollLeft).toBe(60);
    strip0.scrollLeft = 0; click(s0.nextBtn()); expect([strip0.scrollLeft > 0, scrollIntoViewSpy.mock.calls.length]).toEqual([true, 0]);
    click(cmpBtn); expect([runBtn.textContent?.trim(), runBtn.getAttribute('aria-label')]).toEqual(['All A run', expect.stringContaining('All A run')]);
    click(cmpBtn); const before = ab.calls.length; s0.pickFiles([makeImageFile('b1.png'), makeImageFile('b22.png')]);
    await until(() => ab.calls.length > before, 'second batch item 0'); ab.calls.at(-1)!.resolve(fakeBatchPred('m_hard_s', 1)); await until(() => s0.badge(0) === '1', 'second batch item 0 done');
    const runBtn2 = q<HTMLButtonElement>(s0.target, 'button[data-batch-run]'); runBtn2.focus(); const beforeRun = ab.calls.length; click(runBtn2);
    expect(runBtn2.textContent?.trim()).toBe('Stop'); runBtn2.blur(); expect(document.activeElement).toBe(document.body);
    await until(() => ab.calls.length > beforeRun, 'second batch item 1'); ab.calls.at(-1)!.resolve(fakeBatchPred('m_hard_s', 1));
    await until(() => runBtn2.disabled, 'second batch completed'); await Promise.resolve(); expect(document.activeElement).toBe(document.body);
    cleanupPlayground();

    const f1 = makeImageFile('a.png'), f2 = makeImageFile('bb.png'), f3 = makeImageFile('ccc.png');
    const bySize = new Map([[f1.size, [makeBox(0, 'circle', 0.92)]], [f2.size, []], [f3.size, [makeBox(1, 'square', 0.88, 20, 20, 70, 70), makeBox(0, 'circle', 0.55, 80, 20, 120, 60)]]]);
    const { target, dl, pickFiles, badge, pos, nextBtn, prevBtn } = await setupBatch(async (input, opts) =>
      makePred(bySize.get(input.kind === 'file' ? input.file.size : 0) ?? [], { model_id: opts.model_id, image: { width: 320, height: 240 }, timing: { preprocess_ms: 1, inference_ms: 5, postprocess_ms: 1, total_ms: 7 }, device: 'cpu' }));
    pickFiles([f1, f2, f3]); await until(() => badge(0) === '1', 'img 0 done');
    q<HTMLButtonElement>(target, 'button[data-batch-run]').click(); await until(() => target.querySelector('[data-batch-summary]')?.textContent?.includes('3/3 run'), 'all 3 run');
    expect(['all', 'with-detections', 'empty'].map((k) => target.querySelector(`[data-qa-filter="${k}"] .qa-count`)?.textContent?.trim())).toEqual(['3', '2', '1']);
    click(q<HTMLButtonElement>(target, '[data-qa-filter="empty"]'));
    expect([qa(target, '[data-batch-filmstrip] [role="option"]').length, target.querySelector('.src-name')?.textContent, pos(), target.querySelector('[data-batch-match-count]')?.textContent]).toEqual([1, 'bb.png', '1 / 1', expect.stringContaining('1 of 3')]);
    const summaryBtn = q<HTMLButtonElement>(target, 'button[data-batch-export="summary-csv"]');
    expect(summaryBtn.disabled).toBe(false); summaryBtn.click(); expect(dl.downloads[0]!.filename).toContain('-empty-summary-1img.csv');
    const emptyCsv = await dl.downloads[0]!.blob.text();
    expect([emptyCsv.includes('filename,status,detections,classes,top_confidence,total_ms,image_width,image_height,error'), emptyCsv.includes('bb.png,done,0,,,7,320,240,')]).toEqual([true, true]);
    click(q<HTMLButtonElement>(target, '[data-qa-filter="with-detections"]'));
    expect(qa(target, '[data-batch-filmstrip] [role="option"]').map((e) => e.getAttribute('data-batch-idx'))).toEqual(['0', '2']);
    nextBtn().focus(); nextBtn().click(); await vi.waitFor(() => expect([nextBtn().disabled, document.activeElement === target.querySelector('[data-batch-idx="2"]')]).toEqual([true, true]));
    expect(target.querySelector('.src-name')?.textContent).toBe('ccc.png');
    prevBtn().focus(); prevBtn().click(); await vi.waitFor(() => expect([prevBtn().disabled, document.activeElement === target.querySelector('[data-batch-idx="0"]')]).toEqual([true, true]));
    const strip = q(target, '[data-batch-filmstrip]');
    for (const [key, expectedName] of [['End', 'ccc.png'], ['Home', 'a.png'], ['ArrowRight', 'ccc.png']] as const) {
      strip.dispatchEvent(new KeyboardEvent('keydown', { key, bubbles: true, cancelable: true })); flushSync(); expect(target.querySelector('.src-name')?.textContent).toBe(expectedName);
    }
    setInput(q<HTMLSelectElement>(target, '[data-batch-class-filter] select'), '1', 'change');
    expect(target.querySelector('[data-batch-filmstrip] [role="option"]')?.getAttribute('data-batch-idx')).toBe('2');
    setInput(q<HTMLInputElement>(target, 'input[type="range"]'), '0.91');
    expect([!!target.querySelector('[data-batch-empty]'), q<HTMLButtonElement>(target, 'button[data-batch-export="json"]').disabled, summaryBtn.disabled]).toEqual([true, true, true]);
    const showAllBtn = q<HTMLButtonElement>(target, '[data-batch-empty] button'); showAllBtn.focus(); click(showAllBtn); await Promise.resolve();
    expect([qa(target, '[data-batch-filmstrip] [role="option"]').length, document.activeElement === target.querySelector('[data-qa-filter="all"]')]).toEqual([3, true]);
    cleanupPlayground();

    const sFail = await setupBatch(async () => { throw new Error('GPU timeout'); });
    sFail.pickFiles([makeImageFile('fail1.png'), makeImageFile('fail22.png')]); await until(() => sFail.badge(0) === '!', 'img 0 failed');
    const sumFail = q<HTMLButtonElement>(sFail.target, 'button[data-batch-export="summary-csv"]');
    expect([q<HTMLButtonElement>(sFail.target, 'button[data-batch-export="json"]').disabled, q<HTMLButtonElement>(sFail.target, 'button[data-batch-export="csv"]').disabled, sumFail.disabled]).toEqual([true, true, false]);
    sumFail.click(); expect(await sFail.dl.blobs.at(-1)!.text()).toContain('fail1.png,error,0,,,,320,240,GPU timeout');
    cleanupPlayground();

    const dense1000 = makeDenseBoxes(1000, { spread: false }), fullWithSquare = [...dense1000, makeBox(1, 'square', 0.4, 5, 5, 15, 15)];
    const fDense = makeImageFile('dense-cap.png'), fSquare = makeImageFile('plain-square.png');
    let allAttempts = 0, deferredSig: AbortSignal | undefined, exportStarted = false;
    const sCap = await setupBatch((input, opts, signal) => {
      const sz = input.kind === 'file' ? input.file.size : 0, pred = (boxes: Prediction['boxes']) => makePred(boxes, { model_id: opts.model_id, image: { width: 320, height: 240 }, device: 'cpu' });
      if (sz === fSquare.size) return Promise.resolve(pred([makeBox(1, 'square', 0.85)]));
      if (opts.max_det === 30_000) {
        if (++allAttempts === 1) return Promise.reject(new Error('transient ALL failure'));
        if (allAttempts === 2) { deferredSig = signal; exportStarted = true; return new Promise<Prediction>((_res, rej) => signal?.addEventListener('abort', () => rej(new DOMException('Aborted', 'AbortError')), { once: true })); }
        return Promise.resolve(pred(fullWithSquare));
      }
      return Promise.resolve(pred(dense1000));
    });
    sCap.pickFiles([fDense, fSquare]); await until(() => sCap.badge(0)?.includes('+'), 'item 0 capped');
    q<HTMLButtonElement>(sCap.target, 'button[data-batch-run]').click(); await until(() => sCap.target.querySelector('[data-batch-summary]')?.textContent?.includes('2/2 run'), 'both run');
    const classSelect = q<HTMLSelectElement>(sCap.target, '[data-batch-class-filter] select'); setInput(classSelect, '1', 'change');
    expect(qa(sCap.target, '[data-batch-filmstrip] [role="option"]')).toHaveLength(1);
    const jCap = q<HTMLButtonElement>(sCap.target, 'button[data-batch-export="json"]'); jCap.click(); await until(() => exportStarted, 'export ALL in flight');
    click(q<HTMLButtonElement>(sCap.target, '[data-qa-filter="empty"]')); expect(deferredSig?.aborted).toBe(true);
    await Promise.resolve(); expect(sCap.dl.clickSpy).toHaveBeenCalledTimes(0);
    setInput(classSelect, '1', 'change'); jCap.click(); await until(() => sCap.dl.clickSpy.mock.calls.length === 1, 'filtered JSON exported');
    expect((JSON.parse(await sCap.dl.blobs.at(-1)!.text()) as { images: { filename: string }[] }).images.map((im) => im.filename)).toEqual(['dense-cap.png', 'plain-square.png']);
  });
});

describe('Playground: Local Video Frame Scrubber, Live Webcam & ByteTrack', () => {
  it('handles webcam permission/pause/stop/unmount/play errors/auto-pause, video export gating, Auto-off previews/Compare hiding, and 10 fps WebM + focus', async () => {
    mockWebcam({ getUserMedia: async () => { throw Object.assign(new Error('Permission denied'), { name: 'NotAllowedError' }); } });
    const s0 = mountPg(); click(await until(() => findBtn(s0.target, 'Live camera'), 'Live camera button'));
    const alert0 = await until(() => s0.target.querySelector('[data-live-media="webcam"] [role="alert"]'), 'camera error');
    expect(alert0.textContent).toContain('Camera permission was denied');
    click(btn(alert0, 'Back to Playground')); await until(() => s0.target.querySelector('button.sample'), 'DropZone restored');
    cleanupPlayground();

    const cam = mockWebcam(), s1 = mountPg(); click(await until(() => findBtn(s1.target, 'Live camera'), 'Live camera button'));
    const hud = await until(() => s1.target.querySelector('[data-live-media="webcam"] .live-hud'), 'live webcam HUD');
    expect([hud.textContent?.includes('LIVE'), cam.playSpy.mock.calls.length > 0]).toEqual([true, true]);
    click(btn(s1.target, /^Pause$/, '[data-media-bar="webcam"] button')); expect([hud.textContent?.includes('PAUSED'), cam.pauseSpy.mock.calls.length > 0]).toEqual([true, true]);
    click(btn(s1.target, 'Stop camera', '[data-media-bar="webcam"] button')); expect([cam.stopTrack.mock.calls.length, cam.getAssignedSrc(), s1.target.querySelector('[data-media-bar="webcam"]')]).toEqual([1, null, null]);
    cleanupPlayground();

    const stopPending = vi.fn(), pending = makeDeferred<MediaStream>(); mockWebcam({ getUserMedia: () => pending.promise });
    const s2 = mountPg(); click(await until(() => findBtn(s2.target, 'Live camera'), 'Live camera button'));
    await until(() => s2.target.querySelector('[data-media-bar="webcam"]'), 'webcam bar'); s2.view.unmount();
    pending.resolve({ getTracks: () => [{ stop: stopPending }] } as unknown as MediaStream); await sleep(10); expect(stopPending).toHaveBeenCalledTimes(1);
    cleanupPlayground();

    const stopFirst = vi.fn(), stopSecond = vi.fn(), play1 = makeDeferred<void>();
    const mkStream = (stop: () => void) => ({ getTracks: () => [{ stop, addEventListener: vi.fn(), removeEventListener: vi.fn() }] }) as unknown as MediaStream;
    let streamIdx = 0, playCall = 0;
    mockWebcam({ getUserMedia: async () => (++streamIdx === 1 ? mkStream(stopFirst) : mkStream(stopSecond)), play: () => (++playCall === 1 ? play1.promise : Promise.reject(new Error('Autoplay blocked'))) });
    const s3 = mountPg(); click(await until(() => findBtn(s3.target, 'Live camera'), 'Live camera button')); await until(() => playCall === 1, 'first play pending');
    click(qa<HTMLButtonElement>(s3.target, '[role="radio"]').find((b) => b.textContent?.includes('Camera') || b.getAttribute('aria-label') === 'Camera')!);
    expect([(await until(() => s3.target.querySelector('[data-live-media="webcam"] [role="alert"]'), 'play error')).textContent?.includes('Autoplay blocked'), stopSecond.mock.calls.length]).toEqual([true, 1]);
    play1.reject(new Error('Stale play failure')); await sleep(10); expect([stopFirst.mock.calls.length > 0, stopSecond.mock.calls.length]).toEqual([true, 1]);
    cleanupPlayground();

    mockWebcam({ withCanvas: true });
    const api = new MockApi('normal', 0), origModels = api.models.bind(api), modelsGate = makeDeferred<Awaited<ReturnType<typeof api.models>>>();
    api.models = () => modelsGate.promise;
    const predictSpy = vi.spyOn(api, 'predict').mockRejectedValue(new Error('server offline')), s4 = mountPg({ api });
    click(await until(() => findBtn(s4.target, 'Live camera'), 'Live camera button'));
    setupVideoElement(q<HTMLVideoElement>(s4.target, 'video.media-decoder'), { width: 320, height: 240 });
    await until(() => s4.target.querySelector('[data-live-media="webcam"] .live-hud'), 'LIVE HUD while models load');
    expect(predictSpy).toHaveBeenCalledTimes(0); modelsGate.resolve(await origModels());
    await until(() => predictSpy.mock.calls.length === 1, 'first webcam prediction');
    const pausedHud = await until(() => { const el = s4.target.querySelector('[data-live-media="webcam"] .live-hud'); return el?.textContent?.includes('PAUSED') ? el : null; }, 'webcam auto-paused');
    expect(pausedHud.textContent).toContain('PAUSED'); await sleep(120); expect(predictSpy).toHaveBeenCalledTimes(1);
    cleanupPlayground();

    const media = mockVideoMedia(), firstPred = makeDeferred<Prediction>(), secondPred = makeDeferred<Prediction>();
    let call = 0; const predOf = (modelId: string) => makePred([makeBox(0, 'circle', 0.91, 20, 20, 120, 120)], { model_id: modelId, image: { width: 640, height: 360 } });
    const sv1 = mountPg({ predict: (_input, opts) => (++call === 1 ? firstPred.promise : call === 2 ? secondPred.promise : Promise.resolve(predOf(opts.model_id))) });
    const { bar, decoder, vid } = await loadLocalVideo(sv1.target, new File(['video-bytes'], 'warehouse.mp4', { type: 'video/mp4' }), { width: 640, height: 360, duration: 10 });
    await until(() => sv1.predictSpy.mock.calls.length === 1, 'initial video frame prediction');
    expect([bar.textContent?.includes('0:00.0 / 0:10.0'), sv1.target.querySelector('button[aria-label="Export annotated PNG"]')]).toEqual([true, null]);
    firstPred.resolve(predOf('m_hard_s')); await until(() => sv1.target.querySelector('button[aria-label="Export annotated PNG"]'), 'Export PNG enabled');
    expect(sv1.target.querySelector('button[aria-label="Export detections JSON"]')).not.toBeNull();
    const stepFwd = q<HTMLButtonElement>(bar, 'button[aria-label="Step forward 1 frame"]');
    click(stepFwd); vid.fire('seeked'); await until(() => sv1.predictSpy.mock.calls.length === 2, 'stepped video frame prediction');
    expect([decoder.currentTime > 0, sv1.target.querySelector('button[aria-label="Export annotated PNG"]')]).toEqual([true, null]);
    secondPred.resolve(predOf('m_hard_s')); await until(() => sv1.target.querySelector('button[aria-label="Export annotated PNG"]'), 'Export PNG enabled after stepped frame');
    expect(sv1.target.querySelector('button[aria-label="Export detections JSON"]')).not.toBeNull();
    const autoSwitch = q<HTMLInputElement>(bar, 'input[role="switch"]'), spaceEv = new KeyboardEvent('keydown', { key: ' ', bubbles: true, cancelable: true });
    autoSwitch.dispatchEvent(spaceEv); click(autoSwitch); expect([spaceEv.defaultPrevented, autoSwitch.checked]).toEqual([false, false]);
    click(stepFwd); vid.fire('seeked'); flushSync();
    expect([(await until(() => sv1.target.querySelector('[data-live-media="video"] .live-hud'), 'video PREVIEW HUD')).textContent?.includes('PREVIEW'), sv1.predictSpy.mock.calls.length]).toEqual([true, 2]);
    click(q<HTMLButtonElement>(sv1.target, 'button[aria-label="Clear image"]')); expect([sv1.target.querySelector('[data-media-bar="video"]'), media.revokeSpy.mock.calls.length > 0]).toEqual([null, true]);
    cleanupPlayground();

    mockVideoMedia();
    const emptyPred = makePred([], { model_id: 'm_hard_s', image: { width: 320, height: 180 }, device: 'cpu' }), sv2 = mountPg({ predict: async () => emptyPred });
    const v2 = await loadLocalVideo(sv2.target, new File([WEBM_10FPS], 'ten-fps.webm', { type: 'video/webm' }), { width: 320, height: 180, duration: 1.1 });
    await until(() => v2.bar.textContent?.includes('f 1 / 11'), '10 fps frame count f 1 / 11'); click(q<HTMLInputElement>(v2.bar, 'input[role="switch"]'));
    const fwd = q<HTMLButtonElement>(v2.bar, 'button[aria-label="Step forward 1 frame"]'), back = q<HTMLButtonElement>(v2.bar, 'button[aria-label="Step back 1 frame"]');
    click(fwd); expect(v2.decoder.currentTime).toBeCloseTo(0.102, 3); v2.vid.fire('seeked'); flushSync(); expect(v2.bar.textContent).toContain('f 2 / 11');
    click(back); expect(v2.decoder.currentTime).toBe(0); v2.vid.fire('seeked'); flushSync(); expect(v2.bar.textContent).toContain('f 1 / 11');
    back.focus(); click(back); expect(back.disabled).toBe(false); document.body.focus(); expect(document.activeElement).toBe(document.body);
    fwd.focus(); click(fwd); expect(fwd.disabled).toBe(true); document.body.focus(); v2.vid.fire('seeked'); await until(() => document.activeElement === fwd, 'focus restored to +1f');
    const detectGate = makeDeferred<Prediction>(); let detectStarted = false;
    vi.spyOn(sv2.api, 'predict').mockImplementation(() => ((detectStarted = true), detectGate.promise));
    const detectBtn = q<HTMLButtonElement>(v2.bar, 'button[data-video-action="detect"]');
    detectBtn.focus(); detectBtn.click(); await until(() => detectBtn.disabled && detectStarted, 'detect disabled while predicting');
    document.body.focus(); detectGate.resolve(emptyPred); await until(() => document.activeElement === detectBtn, 'focus restored to Detect frame');
    fwd.focus(); click(fwd); document.body.focus(); document.body.dispatchEvent(new PointerEvent('pointerdown', { bubbles: true }));
    v2.vid.fire('seeked'); flushSync(); await Promise.resolve(); expect(document.activeElement).toBe(document.body);
    back.focus(); click(back); expect(back.disabled).toBe(true); document.body.focus();
    selectFiles(v2.videoInput, [new File([WEBM_10FPS], 'ten-fps-2.webm', { type: 'video/webm' })]);
    v2.vid.fire('loadedmetadata'); v2.vid.fire('loadeddata'); flushSync(); await Promise.resolve(); expect(document.activeElement).toBe(document.body);
    cleanupPlayground();

    mockVideoMedia();
    const sCmp = mountPg({
      path: '#/playground?model=m_hard_s&compare=1&modelB=m_shapes_n',
      predict: async (_input, opts) => makePred([makeBox(0, (opts?.model_id ?? 'm_hard_s') === 'm_hard_s' ? 'circle' : 'square', 0.9, 10, 10, 60, 60)], { model_id: opts?.model_id ?? 'm_hard_s', image: { width: 320, height: 180 } }),
    });
    const vc = await loadLocalVideo(sCmp.target, new File(['video-bytes'], 'compare-seek.mp4', { type: 'video/mp4' }), { width: 320, height: 180, duration: 5 });
    await until(() => sCmp.predictSpy.mock.calls.length >= 2 && sCmp.target.querySelector('[data-class-diff]'), 'initial compare');
    expect([!!sCmp.target.querySelector('#pg-compare-summary'), !!sCmp.target.querySelector('.copy-json')]).toEqual([true, true]);
    const autoSw = q<HTMLInputElement>(vc.bar, 'input[role="switch"]'); click(autoSw); expect(autoSw.checked).toBe(false);
    const callsBefore = sCmp.predictSpy.mock.calls.length, dBtn = q<HTMLButtonElement>(vc.bar, 'button[data-video-action="detect"]');
    click(q<HTMLButtonElement>(vc.bar, 'button[aria-label="Step forward 1 frame"]'));
    expect([dBtn.disabled, sCmp.target.querySelector('#pg-panel .placeholder')?.textContent, sCmp.target.querySelector('.vb-facts, .vfoot')?.textContent?.includes('Preview frame — not yet detected')]).toEqual([true, 'Preview frame not yet detected.', true]);
    vc.vid.fire('seeked'); flushSync();
    const facts = sCmp.target.querySelector('.vb-facts, .vfoot')?.textContent ?? '';
    expect([sCmp.predictSpy.mock.calls.length, dBtn.disabled, sCmp.target.querySelector('[data-class-diff]'), sCmp.target.querySelector('.copy-json'), sCmp.target.querySelector('.tbar'), qa(sCmp.target, '#pg-panel tbody tr').length, sCmp.target.querySelector('#pg-panel .placeholder')?.textContent?.includes('click Detect frame'), facts.includes('Preview frame — not yet detected'), facts.includes('shown')]).toEqual([callsBefore, false, null, null, null, 0, true, true, false]);
    const classesTab = findBtn(sCmp.target, 'Classes', '[role="tab"]');
    if (classesTab) { expect(classesTab.textContent?.trim()).toBe('Classes'); click(classesTab); expect([sCmp.target.querySelector('ul.counts'), sCmp.target.querySelector('#pg-panel .placeholder')?.textContent?.includes('click Detect frame')]).toEqual([null, true]); }
    click(btn(sCmp.target, /^JSON$/, '[role="tab"]'));
    expect([qa(sCmp.target, '#pg-panel tbody tr').length, sCmp.target.querySelector('#pg-panel .placeholder')?.textContent?.includes('click Detect frame')]).toEqual([0, true]);
    vc.vid.fire('error'); flushSync();
    const errFacts = sCmp.target.querySelector('.vb-facts, .vfoot')?.textContent ?? '';
    expect([(sCmp.target.querySelector('#pg-panel .placeholder')?.textContent ?? '').includes('Detect frame'), errFacts.includes('Video unavailable'), errFacts.includes('Waiting for a model')]).toEqual([false, true, false]);
  });

  it.each([false, true])('hides old video results from seek through prediction (compare=%s)', async (compare) => {
    mockVideoMedia();
    const { calls, predictSpy } = makeAbortablePredict();
    const { target } = mountPg({
      path: '#/playground?model=m_hard_s' + (compare ? '&compare=1&modelB=m_shapes_n' : ''), predict: predictSpy,
    });
    const { bar, vid } = await loadLocalVideo(target, new File(['video'], 'step.mp4', { type: 'video/mp4' }));
    const sides = compare ? 2 : 1;
    await until(() => calls.length === sides, 'initial predictions');
    for (const c of calls) c.resolve(fakeBatchPred(c.model, 1));
    await until(() => target.querySelector('button[aria-label="Export detections JSON"]'), 'initial results');
    if (compare) click(btn(target, 'Model B', '[role="radio"]'));
    const rows = () => qa(target, '#pg-panel tbody tr').length;
    expect(rows()).toBe(1);
    click(q<HTMLButtonElement>(bar, '[data-video-action="step-fwd"]'));
    expect(target.querySelector('.copy-json, button[aria-label="Export detections JSON"]')).toBeNull();
    vid.fire('seeked');
    await until(() => calls.length === sides * 2, 'next frame predictions');
    expect(rows()).toBe(0);
    expect(target.querySelector('.stage [data-box], .copy-json, .timing')).toBeNull();
    click(q<HTMLButtonElement>(target, '#pg-json'));
    expect(target.querySelector('#pg-panel pre')).toBeNull();
    const next = calls.slice(sides);
    const a = next.find((c) => c.model === 'm_hard_s')!;
    a.resolve(fakeBatchPred(a.model, 2));
    await until(() => target.querySelector('#pg-panel pre'), 'new frame JSON');
    click(q<HTMLButtonElement>(target, '#pg-detections'));
    if (compare) {
      expect(rows()).toBe(0);
      const b = next.find((c) => c.model === 'm_shapes_n')!;
      b.resolve(fakeBatchPred(b.model, 3));
    }
    await until(() => rows() === (compare ? 3 : 2), 'new frame rows for the inspected model');
    expect(target.querySelector('button[aria-label="Export detections JSON"]')).not.toBeNull();
    vid.fire('play');
    vid.setTime(1);
    vid.fire('pause');
    flushSync();
    expect(target.querySelector('#pg-panel tbody tr, .copy-json, button[aria-label="Export detections JSON"]')).toBeNull();
  });

  it.each(['automatic', 'manual'])('hides an earlier A result until redetection when B fails (%s pause)', async (pause) => {
    const encode = vi.fn((cb: BlobCallback) => cb(new Blob(['jpg'], { type: 'image/jpeg' })));
    mockVideoMedia({ onToBlob: encode });
    const { calls, predictSpy } = makeAbortablePredict();
    const { target } = mountPg({ path: '#/playground?model=m_hard_s&compare=1&modelB=m_shapes_n', predict: predictSpy });
    const { bar, vid } = await loadLocalVideo(target, new File(['video'], 'pause.mp4', { type: 'video/mp4' }));
    await until(() => calls.length === 2, 'initial predictions');
    for (const c of calls) c.resolve(fakeBatchPred(c.model, 1));
    await until(() => target.querySelector('[data-class-diff]'), 'initial comparison');
    vid.setTime(0.2);
    vid.fire('play');
    await until(() => calls.length === 4, 'live predictions');
    const live = calls.slice(2);
    const finishA = () => live.find((c) => c.model === 'm_hard_s')!.resolve(fakeBatchPred('m_hard_s', 2));
    if (pause === 'automatic') {
      finishA();
      await until(() => qa(target, '#pg-panel tbody tr').length === 2, 'live A');
    }
    vid.setTime(0.9);
    live.find((c) => c.model === 'm_shapes_n')!.reject(new Error('Model B failed during playback'));
    if (pause === 'manual') {
      await until(() => findBtn(target, 'Retry B'), 'B failed before A settled');
      vid.fire('pause');
      finishA();
    }
    await until(() => !q<HTMLButtonElement>(bar, '[data-video-action="detect"]').disabled && bar.querySelector('button[aria-label="Play video"]'), 'paused after failure');
    const previous = () => target.querySelector('.stage [data-box], #pg-panel tbody tr, .copy-json, button[aria-label^="Export annotated"], button[aria-label="Export detections JSON"]');
    expect(previous()).toBeNull();
    if (pause === 'automatic') vid.fire('pause');
    flushSync();
    expect(encode).toHaveBeenCalledTimes(2);
    expect(findBtn(target, 'Retry B')).toBeUndefined();
    expect(previous()).toBeNull();
    expect(target.querySelector('#pg-panel .placeholder')?.textContent).toContain('Detect frame');
    click(q<HTMLButtonElement>(bar, '[data-video-action="detect"]'));
    await until(() => calls.length === 6, 'paused predictions');
    expect(previous()).toBeNull();
    for (const c of calls.slice(4)) c.resolve(fakeBatchPred(c.model, 3));
    await until(() => target.querySelector('button[aria-label="Export detections JSON"]'), 'paused frame export');
    expect(qa(target, '#pg-panel tbody tr')).toHaveLength(3);
    expect(target.querySelector('.src-name')?.textContent).toContain('0.90s');
  });

  it.each([
    { side: 'A', auto: true, failsAgain: false }, { side: 'B', auto: true, failsAgain: false },
    { side: 'B', auto: false, failsAgain: false }, { side: 'B', auto: true, failsAgain: true },
  ])('uses the paused frame when replacing failed Model $side (Auto=$auto, failsAgain=$failsAgain)', async ({ side, auto, failsAgain }) => {
    const encodes: BlobCallback[] = [], jpeg = () => new Blob(['jpg'], { type: 'image/jpeg' });
    mockVideoMedia({ onToBlob: (cb) => encodes.push(cb) });
    const { calls, predictSpy } = makeAbortablePredict();
    const { target } = mountPg({ path: '#/playground?model=m_hard_s&compare=1&modelB=m_shapes_n', predict: predictSpy });
    const { bar, vid } = await loadLocalVideo(target, new File(['video'], 'replace.mp4', { type: 'video/mp4' }));
    encodes.shift()!(jpeg());
    await until(() => calls.length === 2, 'initial predictions');
    for (const c of calls) c.resolve(fakeBatchPred(c.model, 1));
    await until(() => target.querySelector('[data-class-diff]'), 'initial comparison');
    vid.setTime(0.2);
    vid.fire('play');
    await until(() => encodes.length === 1, 'live capture');
    encodes.shift()!(jpeg());
    await until(() => calls.length === 4, 'live predictions');
    vid.setTime(0.9);
    const failed = side === 'A' ? 'm_hard_s' : 'm_shapes_n';
    for (const c of calls.slice(2)) {
      if (c.model === failed) c.reject(new Error('Model failed'));
      else c.resolve(fakeBatchPred(c.model, 2));
    }
    await until(() => bar.querySelector('button[aria-label="Play video"]'), 'auto-pause');
    vid.fire('pause');
    flushSync();
    expect(encodes).toHaveLength(0);
    if (!auto) click(q<HTMLInputElement>(bar, 'input[role="switch"]'));
    setInput(q<HTMLSelectElement>(target, `aside.rail select[aria-label="Model ${side}"]`), 'm_shapes_s', 'change');
    expect(calls).toHaveLength(4);
    if (!auto) {
      expect(encodes).toHaveLength(0);
      expect(target.querySelector('#pg-panel .placeholder')?.textContent).toContain('Detect frame');
      click(q<HTMLButtonElement>(bar, '[data-video-action="detect"]'));
    }
    expect(encodes).toHaveLength(1);
    const paused = jpeg();
    encodes.shift()!(paused);
    await until(() => calls.length === 6, 'replacement predictions');
    for (const [input] of predictSpy.mock.calls.slice(4)) expect(input.kind === 'file' && input.file).toBe(paused);
    expect(calls.slice(4).map((c) => c.model)).toContain('m_shapes_s');
    for (const c of calls.slice(4)) {
      if (failsAgain && c.model === 'm_shapes_s') c.reject(new Error('Replacement failed'));
      else c.resolve(fakeBatchPred(c.model, 3));
    }
    if (failsAgain) {
      await until(() => findBtn(target, 'Retry B'), 'manual retry after replacement failure');
      expect(calls).toHaveLength(6);
      expect(encodes).toHaveLength(0);
      return;
    }
    await until(() => target.querySelector('[data-class-diff]'), 'replacement comparison');
    expect(target.querySelector('.src-name')?.textContent).toContain('0.90s');
    expect(target.querySelector('button[aria-label="Export detections JSON"]')).not.toBeNull();
    expect(encodes).toHaveLength(0);
  });

  it.each(['step', 'scrub', 'pause'])('lets a %s supersede pending Model B inference without waiting for a response', async (action) => {
    mockVideoMedia();
    const { calls, predictSpy } = makeAbortablePredict();
    const { target } = mountPg({ path: '#/playground?model=m_hard_s&compare=1&modelB=m_shapes_n', predict: predictSpy });
    const { bar, vid } = await loadLocalVideo(target, new File(['video'], 'step.mp4', { type: 'video/mp4' }));
    await until(() => calls.length === 2, 'initial predictions');
    const b = calls.find((c) => c.model === 'm_shapes_n')!;
    calls.find((c) => c.model === 'm_hard_s')!.resolve(fakeBatchPred('m_hard_s', 1));
    await until(() => target.querySelector('#pg-panel tbody tr'), 'initial A');
    if (action === 'pause') {
      vid.fire('play');
      vid.setTime(0.9);
      vid.fire('pause');
    } else {
      if (action === 'step') click(q<HTMLButtonElement>(bar, '[data-video-action="step-fwd"]'));
      else setInput(q<HTMLInputElement>(bar, '.scrubber input'), '0.9');
      vid.fire('seeked');
    }
    await until(() => calls.length === 4, 'fresh predictions while B is pending');
    expect(b.signal?.aborted).toBe(true);
    for (const c of calls.slice(2)) c.resolve(fakeBatchPred(c.model, 2));
    await until(() => target.querySelector('[data-class-diff]'), 'stepped comparison');
    expect(qa(target, '#pg-panel tbody tr')).toHaveLength(2);
  });

  it.each(['Auto off', 'B failed'])('discards a late manual encode after the playhead stops (%s)', async (mode) => {
    const encodes: BlobCallback[] = [], jpeg = new Blob(['jpg'], { type: 'image/jpeg' });
    mockVideoMedia({ onToBlob: (cb) => encodes.push(cb) });
    const { calls, predictSpy } = makeAbortablePredict();
    const { target } = mountPg({ path: '#/playground?model=m_hard_s&compare=1&modelB=m_shapes_n', predict: predictSpy });
    const { bar, vid } = await loadLocalVideo(target, new File(['video'], 'pause.mp4', { type: 'video/mp4' }));
    const detect = q<HTMLButtonElement>(bar, '[data-video-action="detect"]');
    encodes.shift()!(jpeg);
    await until(() => calls.length === 2, 'initial predictions');
    for (const c of calls) {
      if (mode === 'B failed' && c.model === 'm_shapes_n') c.reject(new Error('B failed'));
      else c.resolve(fakeBatchPred(c.model, 1));
    }
    await until(() => !detect.disabled && target.querySelector('.copy-json'), 'initial detection');
    if (mode === 'Auto off') click(q<HTMLInputElement>(bar, 'input[role="switch"]'));
    vid.fire('play');
    vid.setTime(0.2);
    click(detect);
    const stale = encodes.shift()!;
    vid.setTime(0.9);
    vid.fire('pause');
    stale(jpeg);
    await Promise.resolve(); await Promise.resolve(); flushSync();
    expect(calls).toHaveLength(2);
    expect(target.querySelector('.src-name')?.textContent).toBe('pause.mp4');
    expect(target.querySelector('.stage [data-box], #pg-panel tbody tr, .copy-json, button[aria-label^="Export"]')).toBeNull();
    click(detect);
    encodes.shift()!(jpeg);
    await until(() => calls.length === 4, 'paused predictions');
    for (const c of calls.slice(2)) c.resolve(fakeBatchPred(c.model, 2));
    await until(() => target.querySelector('[data-class-diff]'), 'paused comparison');
    expect(target.querySelector('.src-name')?.textContent).toContain('0.90s');
  });

  it('cancels initial encoding when Auto turns off and retries Model A on the paused playhead', async () => {
    const encodes: BlobCallback[] = [], jpeg = new Blob(['jpg'], { type: 'image/jpeg' });
    mockVideoMedia({ onToBlob: (cb) => encodes.push(cb) });
    const { calls, predictSpy } = makeAbortablePredict();
    const { target } = mountPg({ predict: predictSpy });
    const { bar, vid } = await loadLocalVideo(target, new File(['video'], 'retry.mp4', { type: 'video/mp4' }));
    const auto = q<HTMLInputElement>(bar, 'input[role="switch"]');
    click(auto);
    encodes.shift()!(jpeg);
    await Promise.resolve(); await Promise.resolve(); flushSync();
    expect(calls).toHaveLength(0);
    click(auto);
    encodes.shift()!(jpeg);
    await until(() => calls.length === 1, 'initial prediction');
    vid.fire('play');
    vid.setTime(0.9);
    calls[0]!.reject(new Error('Model A failed'));
    const retry = await until(() => findBtn(target, /^Retry$/), 'A failure');
    vid.fire('pause');
    click(retry);
    expect(encodes).toHaveLength(1);
    encodes.shift()!(jpeg);
    await until(() => calls.length === 2, 'retry on paused frame');
    calls[1]!.resolve(fakeBatchPred('m_hard_s', 2));
    await until(() => target.querySelector('button[aria-label="Export detections JSON"]'), 'retry export');
    expect(target.querySelector('.src-name')?.textContent).toContain('0.90s');
  });

  it('tracks both engine-kept boxes and re-evaluates a paused frame on preset and mode changes', async () => {
    const wasm = makeFakeWasm({ withTracker: true, trackerMode: 'passthrough' });
    const { ctrl, pred } = mountTracker(wasm.makeEngine(), { frameKey: signal<string | null>('still'), iou: signal(0.7) });
    ctrl.setEnabled(true);
    const boxes = [makeBox(0, 'circle', 0.9, 0, 0, 100, 100), makeBox(0, 'circle', 0.8, 15, 0, 115, 100)];
    const balanced = makePred(boxes, { effective: {
      preset: 'balanced', task: 'predict', imgsz: 640, rect: true, conf: 0.01, iou: 0.78, max_det: 1000,
      multi_label: false, head: 'o2m', fusion: 'sebf', fusion_iou: 0.75, score: 'dfl-rank', nms_kind: 'standard',
      iou_alpha: 0.5, refine_edges: false, checkpoint_profile: 'coco_o2m',
    } });
    pred.set(balanced); flushSync();
    await vi.waitFor(() => expect(wasm.spy.updates[0]).toHaveLength(2));
    const accurate = { ...balanced, effective: { ...balanced.effective!, preset: 'accurate' as const } };
    pred.set(accurate); flushSync();
    pred.set({ ...accurate, inference: { mode: 'tta', hflip: true, scales: [1] } }); flushSync();
    expect(wasm.spy.updates).toHaveLength(3);
  });

  it('bridges FoloTracker lifecycle/trails/badges, guards duplicate frames, keeps toggle focus, and exports bounded CSV/JSON trajectories', async () => {
    const withT = makeFakeWasm({ withTracker: true }), e1 = withT.makeEngine(), opts = trackerOptionsForConf(0.25);
    expect(opts.classes).toBeUndefined();
    const tr = await e1.createTracker(opts); expect([tr !== null, e1.capabilities.tracker]).toEqual([true, true]); tr!.free(); expect(withT.spy.frees).toBe(1);
    const e2 = makeFakeWasm({ withTracker: false }).makeEngine(); expect([await e2.createTracker(), e2.capabilities.tracker]).toEqual([null, false]);
    expect(detectorInfoBadge(makeDetectorInfo({ backend: 'webgpu', device: 'gpu:0', adapter: 'RTX 4080', arch: 'folo2-s', family: 'folo2', headMode: 'o2o', hasO2o: true, hasIouHead: true, precision: 'f16' }))).toBe('folo2-s · FOLO v2 · o2o · IoU head · f16');

    const hist = new TrackTrailHistory(3, 1);
    expect(hist.update([{ track_id: 1, class: 0, x1: 0, y1: 0, x2: 20, y2: 20 }])).toEqual([]);
    expect(hist.update([{ track_id: 1, class: 0, x1: 10, y1: 0, x2: 30, y2: 20 }])[0]!.points).toEqual([{ x: 10, y: 10 }, { x: 20, y: 10 }]);
    hist.update([{ track_id: 1, class: 0, x1: 20, y1: 0, x2: 40, y2: 20 }]);
    const t4 = hist.update([{ track_id: 1, class: 0, x1: 30, y1: 0, x2: 50, y2: 20 }]);
    expect([t4[0]!.points.length, hist.update([]).length, hist.update([]).length, formatBoxChipText({ class: 0, score: 0.91, track_id: 4 }, ['circle'], true)]).toEqual([3, 1, 0, '#4 circle 0.91']);
    const { ctx, texts, lines } = mockCanvas2d({ stubPrototype: false });
    drawAnnotations(ctx, { boxes: [{ class: 0, score: 0.91, x1: 30, y1: 0, x2: 50, y2: 20, track_id: 4 }], trails: t4, classes: ['circle'], labels: true, scores: true }, { ox: 0, oy: 0, width: 320, height: 180 });
    expect([lines.length >= 2, texts.includes('#4 circle 0.91')]).toEqual([true, true]);

    const wasm = makeFakeWasm({ withTracker: true }), { ctrl, view, mediaKey, modelId, pred } = mountTracker(wasm.makeEngine());
    ctrl.setEnabled(true); const f1 = predFrame(10); pred.set(f1); flushSync();
    await vi.waitFor(() => expect(ctrl.boxesFor(f1)?.[0]?.track_id).toBe(1)); expect([wasm.spy.created.length, ctrl.activeCount.get()]).toEqual([1, 1]);
    const f2 = predFrame(24); pred.set(f2); flushSync(); expect([ctrl.boxesFor(f2)?.[0]?.track_id, ctrl.trails.get().length, wasm.spy.updates.length]).toEqual([1, 1, 2]);
    for (const [i, trigger] of [() => ctrl.reset(), () => modelId.set('m2'), () => mediaKey.set('video:2'), () => ctrl.setEnabled(false)].entries()) {
      trigger(); flushSync(); expect(wasm.spy.resets).toBe(i + 1);
      if (i === 0) expect([ctrl.trails.get(), ctrl.activeCount.get()]).toEqual([[], 0]);
    }
    view.unmount(); expect(wasm.spy.frees).toBe(1);

    const { ctrl: cNo, host: hNo } = mountTracker(e2, { mediaMode: signal<MediaMode>('webcam'), mediaKey: signal<string | null>('webcam:1'), withMediaBar: true, mediaBarOverrides: { camActive: signal(true), videoUrl: signal(null), videoReady: signal(false), fps: signal(24), latencyMs: signal(12) } });
    const toggle0 = q<HTMLInputElement>(hNo, '[data-track-toggle] input[role="switch"]');
    expect([toggle0.disabled, cNo.disabledReason.get()?.includes('FoloTracker'), hNo.querySelector(`#${toggle0.getAttribute('aria-describedby')!}`)?.textContent?.includes('FoloTracker')]).toEqual([true, true, true]);

    const failEngine = new BrowserEngine(async () => { throw new ApiError(0, 'wasm_not_built', 'not built'); });
    const { ctrl: cFail } = mountTracker(failEngine, { mediaMode: signal<MediaMode>('webcam'), mediaKey: signal<string | null>('webcam:1') });
    cFail.setEnabled(true); flushSync(); await vi.waitFor(() => expect(cFail.disabledReason.get()).toContain('folo-wasm'));
    expect([cFail.enabled.get(), cFail.supported.get()]).toEqual([false, false]); failEngine.dispose();

    const wasmB = makeFakeWasm({ withTracker: true }), frameKey = signal<string | null>('video:1:1');
    const frameMeta = signal<{ frame: number; timestampMs: number } | null>({ frame: 1, timestampMs: 33 });
    const { ctrl: cb, host, modelId: midB, classes: clsB, pred: predB, iou, maxDet, view: viewB } = mountTracker(wasmB.makeEngine(), { frameKey, frameMeta, classes: signal(['circle', 'square']), withMediaBar: true });
    expect(host.querySelector('[data-track-summary]')).toBeNull();
    const toggle = q<HTMLInputElement>(host, '[data-track-toggle] input[role="switch"]'); toggle.focus(); cb.setEnabled(true); flushSync();
    const csvBtn = q<HTMLButtonElement>(host, '[data-export-tracks="csv"]'), jsonBtn = q<HTMLButtonElement>(host, '[data-export-tracks="json"]');
    expect([Boolean(host.querySelector('[data-track-summary]')), csvBtn.disabled, jsonBtn.disabled]).toEqual([true, true, true]);
    const fb1 = predFrame(10); predB.set(fb1); flushSync(); await vi.waitFor(() => expect(cb.boxesFor(fb1)?.[0]?.track_id).toBe(1));
    expect([document.activeElement === toggle, host.querySelector('[data-track-toggle] input[role="switch"]') === toggle]).toEqual([true, true]);
    const f1Dup = predFrame(10); predB.set(f1Dup); iou.set(0.7); maxDet.set(10); flushSync(); expect([wasmB.spy.updates.length, cb.boxesFor(f1Dup)?.[0]?.track_id]).toEqual([1, 1]);
    predB.set(null); flushSync(); const f1Retry = { ...predFrame(12), backend: 'webgpu' as const }; predB.set(f1Retry); flushSync();
    expect([wasmB.spy.updates.length, cb.boxesFor(f1Retry)?.[0]?.track_id]).toEqual([2, 1]);
    frameKey.set('video:1:2'); frameMeta.set({ frame: 2, timestampMs: 67 });
    predB.set({ ...predFrame(20), boxes: [makeBox(0, 'circle', 0.9, 20, 20, 60, 60), makeBox(1, 'square', 0.88, 90, 30, 140, 80)] }); flushSync();
    expect(cb.summary.get()).toMatchObject({ active_tracks: 2, unique_tracks: 2, observations_recorded: 4 });
    expect([host.querySelector('[data-track-unique]')?.textContent?.includes('2 active · 2 unique IDs'), host.querySelector('[data-track-classes]')?.textContent?.includes('circle 1'), host.querySelector('[data-track-classes]')?.textContent?.includes('square 1')]).toEqual([true, true, true]);
    const dl = mockDownloads('blob:track-'); expect([csvBtn.disabled, jsonBtn.disabled]).toEqual([false, false]); csvBtn.click(); jsonBtn.click();
    const csvText = await dl.blobs[0]!.text(), jsonParsed = JSON.parse(await dl.blobs[1]!.text());
    expect([dl.clickSpy.mock.calls.length, csvText.includes('frame,timestamp_ms,track_id,class_id,class_name,confidence,x1,y1,x2,y2\r\n'), csvText.includes('2,67,2,1,square,0.88,90,30,140,80\r\n'), jsonParsed.source, jsonParsed.model_name, jsonParsed.observations.length, pendingBlobRevokeCount()]).toEqual([2, true, true, 'clip.mp4', 'shapes-s', 4, 2]);
    revokePendingBlobUrls();
    click(q<HTMLButtonElement>(host, '[data-clear-tracks]')); expect([wasmB.spy.resets, cb.summary.get().observations_recorded, csvBtn.disabled, jsonBtn.disabled]).toEqual([1, 0, true, true]);
    midB.set('m2'); clsB.set(['bolt']); frameKey.set('video:1:3');
    const f3 = makePred([makeBox(0, 'bolt', 0.9, 20, 20, 60, 60)], { model_id: 'm2', image: { width: 640, height: 360 }, device: 'cpu', backend: 'cpu' });
    predB.set(f3); flushSync(); expect(cb.boxesFor(f3)?.[0]?.name).toBe('bolt'); viewB.unmount();

    const pWebgpu: Prediction = { ...predFrame(20), backend: 'webgpu', device: 'gpu:0' }, trackedBox = { ...pWebgpu.boxes[0]!, track_id: 7 };
    const json = predictionJson(pWebgpu, true, [trackedBox], { conf: 0.25, iou: 0.45, maxDet: 300, o2o: false });
    expect(json?.boxes[0]).toMatchObject({ track_id: 7, class: 0, name: 'circle' });
    vi.spyOn(HTMLElement.prototype, 'clientWidth', 'get').mockReturnValue(640); vi.spyOn(HTMLElement.prototype, 'clientHeight', 'get').mockReturnValue(360);
    const info = makeDetectorInfo({ backend: 'webgpu', device: 'gpu:0', adapter: 'RTX 4080', arch: 'folo2-n', family: 'folo2', headMode: 'o2m', hasIouHead: true, precision: 'f16' });
    const predSig = signal<Prediction>(pWebgpu);
    const { container: uiHost } = mountView(() => (
      <div>
        <DetectionView src="data:image/gif;base64,R0lGODlhAQABAAAAACw=" width={640} height={360} alt="tracked frame" boxes={[trackedBox]} trails={[{ track_id: 7, class: 0, points: [{ x: 10, y: 20 }, { x: 30, y: 40 }] }]} classes={['circle']} />
        <ResultsPanel result={{ boxes: [trackedBox], ms: 0.1 }} rows={[{ b: trackedBox, i: 0 }]} predicting={false} notice={null} json={json} pred={predSig.get()} hidden={new Set()} tabRow={0} activeIdx={null} selectedIdx={null} onrowkey={() => {}} />
        <PlaygroundTiming compare={false} narrow={false} modelA={null} modelB={null} predA={predSig.get()} predB={null} predictingA={false} predictingB={false} resultMsA={0.1} adapter="RTX 4080" engineInfo={info} />
      </div>
    ));
    expect([uiHost.querySelector('.track-id')?.textContent, uiHost.querySelector('svg.trails polyline')?.getAttribute('points'), uiHost.querySelector('tbody tr')?.getAttribute('aria-label')?.includes('track #7'), uiHost.querySelector('[data-browser-engine-info]')?.textContent?.includes('folo2-n · FOLO v2 · o2m · IoU head · f16')]).toEqual(['#7', '10.0,20.0 30.0,40.0', true, true]);
    predSig.set(predFrame(20)); flushSync(); expect(uiHost.querySelector('[data-browser-engine-info]')).toBeNull();

    const rec = new TrackHistoryRecorder(3, 100);
    expect(rec.record(1, 33, [{ track_id: 1, class: 0, name: '=person', score: 0.91234, x1: 10.126, y1: 20, x2: 50, y2: 80 }, { track_id: 2, class: 1, name: 'car', score: 0.85, x1: 100, y1: 40, x2: 200, y2: 120 }], ['=person', 'car'])).toMatchObject({ active_tracks: 2, unique_tracks: 2, frames_recorded: 1, observations_recorded: 2, truncated: false });
    const s2r = rec.record(2, 67, [{ track_id: 1, class: 0, name: '=person', score: 0.93, x1: 14, y1: 22, x2: 54, y2: 82 }, { track_id: 3, class: 0, name: '=person', score: 0.77, x1: 60, y1: 30, x2: 90, y2: 70 }], ['=person', 'car']);
    const obs = rec.observations();
    expect(s2r).toMatchObject({ active_tracks: 2, unique_tracks: 3, observations_recorded: 3, observations_dropped: 1, truncated: true });
    expect([s2r.by_class[0], obs.map((o) => [o.frame, o.track_id]), toCsv(TRACK_CSV_HEADERS, buildTrackExportCsvRows(obs)).includes("2,67,1,0,'=person,0.93,14,22,54,82\r\n")]).toEqual([{ class_id: 0, class_name: '=person', unique_tracks: 2, observations: 3 }, [[1, 2], [2, 1], [2, 3]], true]);
    expect(buildTrackExportJson({ sourceName: 'traffic.mp4', mode: 'video', modelId: 'm_1', modelName: 'folo-s', summary: s2r, observations: obs })).toMatchObject({ source: 'traffic.mp4', summary: { unique_tracks: 3 } });
    rec.clear(); expect([rec.observations(), rec.summary().unique_tracks]).toEqual([[], 0]);

    const wasm2 = makeFakeWasm({ withTracker: true }), fk2 = signal<string | null>('video:1:2'), fm2 = signal<{ frame: number; timestampMs: number } | null>({ frame: 2, timestampMs: 67 }), matches = signal(false), p2 = signal<Prediction | null>(predFrame(10));
    const { ctrl: c2 } = mountTracker(wasm2.makeEngine(), { frameKey: fk2, frameMeta: fm2, predMatchesFrame: matches, classes: signal(['circle', 'square']), pred: p2, maxObservations: 1 });
    c2.setEnabled(true); flushSync(); await vi.waitFor(() => expect(wasm2.spy.created).toHaveLength(1)); flushSync(); expect([wasm2.spy.updates.length, c2.getObservations()]).toEqual([0, []]);
    p2.set(predFrame(99)); matches.set(true); flushSync(); expect(c2.getObservations()).toEqual([expect.objectContaining({ frame: 2, timestamp_ms: 67, x1: 99, track_id: 1 })]);
    fk2.set('video:1:3'); fm2.set({ frame: 3, timestampMs: 100 }); p2.set({ ...predFrame(120), boxes: [makeBox(1, 'square', 0.9, 120, 20, 160, 60)] }); flushSync();
    expect([c2.summary.get().unique_tracks, c2.getObservations().length, c2.exportTracksCsv(), toast.items.at(-1)?.detail]).toEqual([2, 1, true, '1 unique track · 1 row.']);

    const wasm3 = makeFakeWasm({ withTracker: true }), fk3 = signal<string | null>('video:1:1'), fm3 = signal<{ frame: number; timestampMs: number } | null>({ frame: 1, timestampMs: 33 }), p3 = signal<Prediction | null>(null);
    const { ctrl: c3 } = mountTracker(wasm3.makeEngine(), { frameKey: fk3, frameMeta: fm3, pred: p3 });
    c3.setEnabled(true); p3.set(predFrame(10)); flushSync(); await vi.waitFor(() => expect(c3.getObservations()).toHaveLength(1));
    fk3.set('video:1:2'); fm3.set({ frame: 2, timestampMs: 67 }); p3.set(predFrame(20)); flushSync();
    fk3.set('video:1:3'); fm3.set(null); p3.set(predFrame(30)); flushSync(); expect(c3.getObservations().map((o) => o.frame)).toEqual([1, 2, 3]);
  });
});
