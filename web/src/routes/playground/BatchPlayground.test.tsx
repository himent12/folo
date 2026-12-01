// @vitest-environment happy-dom
// Playground multi-image batch filmstrip, sequential Run All, abort/cleanup, Compare integration,
// QA filtering (All / With detections / Empty / Specific class), and Batch JSON / CSV / Summary CSV exports.
import { flush as flushSync } from 'fw';
import { afterEach, describe, expect, it, vi } from 'vitest';
import type { Api } from '$lib/api/client';
import type { Prediction } from '$lib/api/types';
import { parse, router } from '$lib/router';
import Playground from '../Playground';
import {
  btn,
  cleanupPlayground,
  click,
  makeAbortablePredict,
  makeBox,
  makeDenseBoxes,
  makeImageFile,
  makePred,
  mockDownloads,
  mountPlaygroundView,
  onTestCleanup,
  PNG_HEAD,
  q,
  qa,
  selectFiles,
  setInput,
  sleep,
  until,
} from './testHelpers';

const pg = () => <Playground />;
const fakeBatchPred = (modelId: string, count: number): Prediction =>
  makePred(
    Array.from({ length: count }, (_, i) =>
      makeBox(i % 2, i % 2 === 0 ? 'circle' : 'square', Number((0.95 - i * 0.1).toFixed(2)), 10 + i * 20, 10, 40 + i * 20, 40),
    ),
    { model_id: modelId, image: { width: 320, height: 240 }, device: 'cpu' },
  );

async function setupBatch(predictImpl?: Api['predict']) {
  vi.stubGlobal('createImageBitmap', async () => ({ width: 320, height: 240, close: () => {} }));
  const dl = mockDownloads('blob:batch-');
  const res = mountPlaygroundView(pg, { path: '#/playground?model=m_hard_s', predict: predictImpl });
  await until(() => res.target.querySelector('.model-pick'), 'model picker');
  const pickFiles = (files: File[]) => selectFiles(q<HTMLInputElement>(res.target, 'input[type="file"][multiple]'), files);
  const badge = (idx: number) => res.target.querySelector(`[data-batch-idx="${idx}"] [data-batch-badge]`)?.textContent;
  const pos = () => res.target.querySelector('[data-batch-pos]')?.textContent?.trim();
  const nextBtn = () => q<HTMLButtonElement>(res.target, 'button[aria-label="Next image"]');
  const prevBtn = () => q<HTMLButtonElement>(res.target, 'button[aria-label="Previous image"]');
  const runAll = () => btn(res.target, 'Run all', '[data-batch-bar] button');
  return { ...res, dl, pickFiles, badge, pos, nextBtn, prevBtn, runAll };
}

afterEach(cleanupPlayground);

describe('Playground multi-image batch filmstrip', () => {
  it('loads multiple images, runs Run All, steps with buttons/keyboard, exports JSON/CSV, and supports Compare A/B', async () => {
    const files = [makeImageFile('img-1.png'), makeImageFile('img-22.png'), makeImageFile('img-333.png')];
    const countsBySize = new Map([[files[0]!.size, 1], [files[1]!.size, 3], [files[2]!.size, 2]]);
    const predictSpy = vi.fn<Api['predict']>(async (input, opts) =>
      fakeBatchPred(opts.model_id, countsBySize.get(input.kind === 'file' ? input.file.size : 0) ?? 1),
    );
    const { target, dl, pickFiles, badge, pos, nextBtn, runAll } = await setupBatch(predictSpy);
    pickFiles(files);

    await until(() => qa(target, '[data-batch-filmstrip] [role="option"]').length === 3, '3 thumbnails');
    await until(() => badge(0) === '1', 'first image badge');
    expect([pos(), predictSpy.mock.calls.length]).toEqual(['1 / 3', 1]);

    runAll().click();
    await until(() => badge(2) === '2', 'third image badge');
    expect([badge(1), predictSpy.mock.calls.length]).toEqual(['3', 3]);
    expect(target.querySelector('[data-batch-summary]')?.textContent).toContain('3/3 run');
    expect(target.querySelector('[data-batch-summary]')?.textContent).toContain('6 dets');

    click(nextBtn());
    expect([pos(), target.querySelector('.src-name')?.textContent]).toEqual(['2 / 3', 'img-22.png']);
    window.dispatchEvent(new KeyboardEvent('keydown', { key: 'ArrowRight', bubbles: true }));
    flushSync();
    expect([pos(), target.querySelector('.src-name')?.textContent]).toEqual(['3 / 3', 'img-333.png']);
    window.dispatchEvent(new KeyboardEvent('keydown', { key: 'ArrowLeft', bubbles: true }));
    flushSync();
    expect([pos(), predictSpy.mock.calls.length]).toEqual(['2 / 3', 3]);

    const jsonBtn = q<HTMLButtonElement>(target, 'button[aria-label="Export batch JSON"]');
    const csvBtn = q<HTMLButtonElement>(target, 'button[aria-label="Export batch CSV"]');
    expect([jsonBtn.disabled, csvBtn.disabled]).toEqual([false, false]);
    jsonBtn.click(); csvBtn.click();
    expect(dl.clickSpy).toHaveBeenCalledTimes(2);

    btn(target, 'Compare A/B').click();
    await until(() => target.querySelector('[data-compare-view]'), 'compare stage');
    expect(target.querySelector('[data-batch-bar]')).not.toBeNull();
    nextBtn().click();
    await until(() => pos() === '3 / 3', 'stepped to image 3');
    expect(target.querySelector('[data-compare-view]')).not.toBeNull();
  });

  it('aborts Run All on Stop, unmount, Compare toggle, and threshold change; revokes URLs and handles partial decode & stale decode races', async () => {
    const ab1 = makeAbortablePredict();
    const s1 = await setupBatch(ab1.predictSpy);
    s1.pickFiles([makeImageFile('a.png'), makeImageFile('bb.png'), makeImageFile('ccc.png')]);
    await until(() => ab1.calls.length === 1, 'initial predict');
    ab1.calls[0]!.resolve(fakeBatchPred('m_hard_s', 2));
    await until(() => s1.badge(0) === '2', 'img 0 done');

    s1.runAll().click();
    await until(() => ab1.calls.length === 2, 'img 1 in flight');
    click(btn(s1.target, 'Stop', '[data-batch-bar] button'));
    expect([ab1.signals[1]?.aborted, ab1.predictSpy.mock.calls.length, s1.badge(1)]).toEqual([true, 2, '—']);
    click(q<HTMLButtonElement>(s1.target, 'button[aria-label="Clear image"]'));
    expect([s1.target.querySelector('[data-batch-bar]'), s1.dl.createdUrls.length]).toEqual([null, 3]);
    for (const u of s1.dl.createdUrls) expect(s1.dl.revokedUrls).toContain(u);
    cleanupPlayground();

    const ab2 = makeAbortablePredict();
    const s2 = await setupBatch(ab2.predictSpy);
    s2.pickFiles([makeImageFile('x.png'), makeImageFile('yy.png')]);
    await until(() => qa(s2.target, '[data-batch-filmstrip] [role="option"]').length === 2, '2 thumbs');
    s2.runAll().click();
    await until(() => ab2.signals.length >= 2, 'runAll signal');
    s2.view.unmount();
    expect([ab2.signals.every((s) => s.aborted), s2.dl.createdUrls.length]).toEqual([true, 2]);
    for (const u of s2.dl.createdUrls) expect(s2.dl.revokedUrls).toContain(u);
    cleanupPlayground();

    const ab3 = makeAbortablePredict();
    const s3 = await setupBatch(ab3.predictSpy);
    s3.pickFiles([makeImageFile('p1.png'), makeImageFile('p22.png'), makeImageFile('p333.png')]);
    await until(() => ab3.calls.length === 1, 'initial single predict');
    click(s3.runAll());
    expect(ab3.calls[0]!.signal?.aborted).toBe(true);
    await until(() => ab3.calls.length === 2, 'batch runAll item 0');
    ab3.calls[1]!.resolve(fakeBatchPred('m_hard_s', 2));
    await until(() => ab3.calls.length === 3, 'batch runAll item 1');
    expect(s3.target.querySelector('.stage .busy')).toBeNull();
    click(s3.nextBtn());
    expect(s3.target.querySelector('.stage .busy')).not.toBeNull();
    click(s3.prevBtn());
    expect(s3.target.querySelector('.stage .busy')).toBeNull();
    click(btn(s3.target, 'Compare A/B'));
    expect(ab3.calls[2]!.signal?.aborted).toBe(true);
    expect(qa(s3.target, '[data-batch-bar] button').some((b) => b.textContent?.includes('Stop'))).toBe(false);
    cleanupPlayground();

    const ab4 = makeAbortablePredict();
    const s4 = await setupBatch(ab4.predictSpy);
    s4.pickFiles([makeImageFile('t1.png'), makeImageFile('t22.png')]);
    await until(() => ab4.calls.length === 1, 'item 0 started');
    ab4.calls[0]!.resolve(fakeBatchPred('m_hard_s', 2));
    await until(() => s4.badge(0) === '2', 'item 0 cached');
    s4.runAll().click();
    await until(() => ab4.calls.length === 2, 'item 1 in flight');
    setInput(q<HTMLInputElement>(s4.target, 'input[type="range"]'), '0.5');
    expect([ab4.signals[1]?.aborted, s4.badge(0)]).toEqual([true, '2']);
    router.route = parse('#/playground?model=m_shapes_n'); flushSync();
    await until(() => s4.badge(0) !== '2', 'stale badge cleared');

    let decodeIdx = 0;
    vi.stubGlobal('createImageBitmap', async () => (++decodeIdx === 1 ? Promise.reject(new Error('corrupt')) : { width: 100, height: 100, close: () => {} }));
    s4.pickFiles([makeImageFile('bad.png'), makeImageFile('good.png')]);
    await until(() => s4.target.querySelector('.src-name')?.textContent === 'good.png', 'single valid image');
    expect(s4.target.querySelector('[data-batch-bar]')).toBeNull();

    let resolveSecond!: (bmp: { width: number; height: number; close(): void }) => void;
    let calls = 0;
    vi.stubGlobal('createImageBitmap', () => (++calls === 2 ? new Promise((r) => (resolveSecond = r)) : Promise.resolve({ width: 100, height: 100, close: () => {} })));
    const beforeUrls = s4.dl.createdUrls.length;
    s4.pickFiles([makeImageFile('slow-a.png'), makeImageFile('slow-b.png')]);
    await until(() => s4.dl.createdUrls.length === beforeUrls + 1 && calls === 2, 'slow-a URL allocated');
    const supersededUrl = s4.dl.createdUrls.at(-1)!;
    s4.pickFiles([makeImageFile('winner.png')]);
    await until(() => s4.target.querySelector('.src-name')?.textContent === 'winner.png', 'single image won');
    const winnerUrl = s4.dl.createdUrls.at(-1)!;
    resolveSecond({ width: 320, height: 240, close: () => {} });
    await until(() => s4.dl.revokedUrls.includes(supersededUrl), 'superseded URL revoked');
    flushSync();
    expect([s4.target.querySelector('.src-name')?.textContent, s4.target.querySelector('[data-batch-bar]'), s4.dl.revokedUrls.includes(winnerUrl)]).toEqual(['winner.png', null, false]);
  });

  it('preserves active error state, resumes Model A after Compare abort, guards keyboard/mixed files, and completes capped ALL items cleanly', async () => {
    let failNow = false;
    const predictSpy = vi.fn<Api['predict']>(async (_input, opts) => (failNow ? Promise.reject(new Error('Server 500 boom')) : fakeBatchPred(opts.model_id, 1)));
    const s1 = await setupBatch(predictSpy);
    s1.pickFiles([makeImageFile('e1.png'), makeImageFile('e22.png')]);
    await until(() => s1.badge(0) === '1', 'img 0 ok');
    failNow = true;
    s1.nextBtn().click();
    await until(() => s1.badge(1) === '!', 'img 1 failed');
    const callsBefore = predictSpy.mock.calls.length;
    s1.runAll().click();
    await until(() => predictSpy.mock.calls.length === callsBefore + 1, 'runAll retried once');
    await sleep(30); flushSync();
    expect([predictSpy.mock.calls.length, !!s1.target.querySelector('.notice')]).toEqual([callsBefore + 1, true]);
    cleanupPlayground();

    const ab = makeAbortablePredict();
    const s2 = await setupBatch(ab.predictSpy);
    s2.pickFiles([makeImageFile('cmp1.png'), makeImageFile('cmp22.png')]);
    await until(() => ab.calls.length === 1, 'initial predict');
    s2.runAll().click();
    await until(() => ab.calls.length === 2, 'batch runAll item 0');
    btn(s2.target, 'Compare A/B').click();
    await until(() => ab.calls[1]!.signal?.aborted && ab.calls.filter((c) => c.model === 'm_hard_s').length >= 3, 'Model A resumed');
    ab.calls.filter((c) => c.model === 'm_hard_s').at(-1)!.resolve(fakeBatchPred('m_hard_s', 2));
    await until(() => s2.badge(0) === '2', 'Model A populated');
    cleanupPlayground();

    const dense1000 = makeDenseBoxes(1000);
    let allCalls = 0, exportSig: AbortSignal | undefined, exportPending = false;
    const s3 = await setupBatch((_input, opts, signal) => {
      if (opts.max_det === 30_000) {
        if (++allCalls <= 2) return Promise.reject(new Error('ALL temporarily failed'));
        exportSig = signal; exportPending = true;
        return new Promise<Prediction>((_res, rej) => signal?.addEventListener('abort', () => rej(new DOMException('Aborted', 'AbortError')), { once: true }));
      }
      return Promise.resolve(makePred(dense1000, { model_id: opts.model_id, image: { width: 320, height: 240 }, device: 'cpu' }));
    });
    s3.pickFiles([makeImageFile('cap1.png'), makeImageFile('cap22.png')]);
    await until(() => s3.badge(0)?.includes('+'), 'capped + badge');
    const allBefore = allCalls;
    click(s3.nextBtn()); s3.runAll().click();
    await until(() => s3.badge(1)?.includes('+'), 'item 1 capped');
    await until(() => !s3.target.querySelector('button[data-batch-run]')?.textContent?.includes('Stop'), 'Run All exited');
    expect(allCalls).toBe(allBefore + 1);

    const jsonBtn = q<HTMLButtonElement>(s3.target, 'button[data-batch-export="json"]');
    jsonBtn.click();
    await until(() => exportPending, 'async export ALL started');
    expect(s3.dl.clickSpy).toHaveBeenCalledTimes(0);
    setInput(q<HTMLInputElement>(s3.target, 'input[type="range"]'), '0.8');
    jsonBtn.click();
    expect([exportSig?.aborted, s3.dl.clickSpy.mock.calls.length]).toEqual([true, 1]);
    await Promise.resolve();
    expect(s3.dl.clickSpy).toHaveBeenCalledTimes(1);
    cleanupPlayground();

    const full1005 = [...dense1000, makeBox(1, 'square', 0.4, 5, 5, 15, 15)];
    let sawAll = false;
    const denseSpy = vi.fn<Api['predict']>(async (_input, opts) => {
      if (opts.max_det === 30_000) sawAll = true;
      return makePred(opts.max_det === 30_000 ? full1005 : dense1000, { model_id: opts.model_id, image: { width: 320, height: 240 }, device: 'cpu' });
    });
    const s4 = await setupBatch(denseSpy);
    s4.pickFiles([makeImageFile('dense1.png'), makeImageFile('dense22.png')]);
    await until(() => sawAll, 'ALL fetched');
    s4.runAll().click();
    await until(() => s4.target.querySelector('[data-batch-summary]')?.textContent?.includes('2/2 run'), 'both dense completed');
    expect(denseSpy.mock.calls.filter((c) => c[1].max_det === 30_000).length).toBeGreaterThanOrEqual(2);

    q<HTMLInputElement>(s4.target, 'input[type="range"]').dispatchEvent(new KeyboardEvent('keydown', { key: 'ArrowRight', bubbles: true }));
    flushSync();
    expect(s4.pos()).toBe('1 / 2');
    const altEv = new KeyboardEvent('keydown', { key: 'ArrowRight', altKey: true, bubbles: true, cancelable: true });
    q(s4.target, '[data-batch-filmstrip]').dispatchEvent(altEv);
    flushSync();
    expect([altEv.defaultPrevented, s4.pos()]).toEqual([false, '1 / 2']);
    s4.pickFiles([new File([PNG_HEAD, 'a'], 'no-mime-a.png', { type: '' }), new File([PNG_HEAD, 'bb'], 'no-mime-b.png', { type: '' }), new File(['ftyp'], 'clip.mp4', { type: 'video/mp4' })]);
    await until(() => qa(s4.target, '[data-batch-filmstrip] [role="option"]').length === 2, '2 empty-MIME images');
    expect(s4.target.querySelector('[data-media-bar]')).toBeNull();
  });

  it('preserves page scroll on filmstrip mount, keeps focus across Run all -> Stop -> Batch JSON, and labels Model A scope in Compare mode (Playtest R20)', async () => {
    const origScroll = Element.prototype.scrollIntoView, scrollIntoViewSpy = vi.fn();
    Element.prototype.scrollIntoView = scrollIntoViewSpy;
    onTestCleanup(() => (Element.prototype.scrollIntoView = origScroll));

    const ab = makeAbortablePredict();
    const { target, pickFiles, badge, nextBtn } = await setupBatch(ab.predictSpy);
    pickFiles([makeImageFile('f1.png'), makeImageFile('f22.png')]);
    await until(() => qa(target, '[data-batch-filmstrip] [role="option"]').length === 2, '2 thumbnails');
    expect(scrollIntoViewSpy).not.toHaveBeenCalled();

    const strip = q<HTMLDivElement>(target, '[data-batch-filmstrip]');
    const rect = (left: number, right: number, width: number) => ({ left, right, width, top: 0, bottom: 60, height: 60, x: left, y: 0, toJSON: () => ({}) } as DOMRect);
    vi.spyOn(strip, 'getBoundingClientRect').mockReturnValue(rect(0, 100, 100));
    vi.spyOn(q<HTMLButtonElement>(strip, 'button[data-batch-idx="1"]'), 'getBoundingClientRect').mockReturnValue(rect(120, 204, 84));
    strip.scrollLeft = 0;

    await until(() => ab.calls.length === 1, 'item 0 predict');
    ab.calls[0]!.resolve(fakeBatchPred('m_hard_s', 2));
    await until(() => badge(0) === '2', 'item 0 done');

    const cmpBtn = btn(target, 'Compare A/B');
    click(cmpBtn);
    const runBtn = q<HTMLButtonElement>(target, 'button[data-batch-run]');
    const jsonBtn = q<HTMLButtonElement>(target, 'button[data-batch-export="json"]');
    const csvBtn = q<HTMLButtonElement>(target, 'button[data-batch-export="csv"]');
    expect(target.querySelector('[data-batch-summary]')?.textContent).toContain('Model A ·');
    expect([runBtn.textContent?.trim(), jsonBtn.textContent?.trim(), csvBtn.textContent?.trim()]).toEqual(['Run all A', 'A JSON', 'A CSV']);
    expect([runBtn.getAttribute('aria-label'), jsonBtn.getAttribute('aria-label'), csvBtn.getAttribute('aria-label')]).toEqual([
      expect.stringContaining('Run all A'), expect.stringContaining('A JSON'), expect.stringContaining('A CSV'),
    ]);
    click(cmpBtn);

    runBtn.focus(); click(runBtn);
    expect(runBtn.textContent?.trim()).toBe('Stop');
    expect(document.activeElement).toBe(runBtn);
    vi.spyOn(q<HTMLButtonElement>(strip, 'button[data-batch-idx="0"]'), 'getBoundingClientRect').mockReturnValue(rect(-80, 4, 84));
    strip.scrollLeft = 60;
    ab.calls.at(-1)!.resolve(fakeBatchPred('m_hard_s', 1));
    await until(() => runBtn.disabled && document.activeElement === jsonBtn, 'focus moved to Batch JSON');
    expect(strip.scrollLeft).toBe(60);

    strip.scrollLeft = 0; click(nextBtn());
    expect([strip.scrollLeft > 0, scrollIntoViewSpy.mock.calls.length]).toEqual([true, 0]);
    click(cmpBtn);
    expect([runBtn.textContent?.trim(), runBtn.getAttribute('aria-label')]).toEqual(['All A run', expect.stringContaining('All A run')]);

    click(cmpBtn);
    const before = ab.calls.length;
    pickFiles([makeImageFile('b1.png'), makeImageFile('b22.png')]);
    await until(() => ab.calls.length > before, 'second batch item 0');
    ab.calls.at(-1)!.resolve(fakeBatchPred('m_hard_s', 1));
    await until(() => badge(0) === '1', 'second batch item 0 done');
    const runBtn2 = q<HTMLButtonElement>(target, 'button[data-batch-run]');
    runBtn2.focus();
    const beforeRun = ab.calls.length;
    click(runBtn2);
    expect(runBtn2.textContent?.trim()).toBe('Stop');
    runBtn2.blur();
    expect(document.activeElement).toBe(document.body);
    await until(() => ab.calls.length > beforeRun, 'second batch item 1');
    ab.calls.at(-1)!.resolve(fakeBatchPred('m_hard_s', 1));
    await until(() => runBtn2.disabled, 'second batch completed');
    await Promise.resolve();
    expect(document.activeElement).toBe(document.body);
  });
});

describe('Playground batch QA filter and summary export', () => {
  it('filters filmstrip by With detections / Empty / Specific class with live counts, keyboard navigation, and filtered/all-failed/capped exports', async () => {
    const f1 = makeImageFile('a.png'), f2 = makeImageFile('bb.png'), f3 = makeImageFile('ccc.png');
    const bySize = new Map([
      [f1.size, [makeBox(0, 'circle', 0.92)]], [f2.size, []],
      [f3.size, [makeBox(1, 'square', 0.88, 20, 20, 70, 70), makeBox(0, 'circle', 0.55, 80, 20, 120, 60)]],
    ]);
    const { target, dl, pickFiles, badge, pos, nextBtn, prevBtn } = await setupBatch(async (input, opts) =>
      makePred(bySize.get(input.kind === 'file' ? input.file.size : 0) ?? [], {
        model_id: opts.model_id, image: { width: 320, height: 240 },
        timing: { preprocess_ms: 1, inference_ms: 5, postprocess_ms: 1, total_ms: 7 }, device: 'cpu',
      }),
    );
    pickFiles([f1, f2, f3]);
    await until(() => badge(0) === '1', 'img 0 done');
    q<HTMLButtonElement>(target, 'button[data-batch-run]').click();
    await until(() => target.querySelector('[data-batch-summary]')?.textContent?.includes('3/3 run'), 'all 3 run');
    expect(['all', 'with-detections', 'empty'].map((k) => target.querySelector(`[data-qa-filter="${k}"] .qa-count`)?.textContent?.trim())).toEqual(['3', '2', '1']);

    click(q<HTMLButtonElement>(target, '[data-qa-filter="empty"]'));
    expect([qa(target, '[data-batch-filmstrip] [role="option"]').length, target.querySelector('.src-name')?.textContent, pos()]).toEqual([1, 'bb.png', '1 / 1']);
    expect(target.querySelector('[data-batch-match-count]')?.textContent).toContain('1 of 3');

    const summaryBtn = q<HTMLButtonElement>(target, 'button[data-batch-export="summary-csv"]');
    expect(summaryBtn.disabled).toBe(false);
    summaryBtn.click();
    expect(dl.downloads[0]!.filename).toContain('-empty-summary-1img.csv');
    const emptyCsv = await dl.downloads[0]!.blob.text();
    expect(emptyCsv).toContain('filename,status,detections,classes,top_confidence,total_ms,image_width,image_height,error');
    expect(emptyCsv).toContain('bb.png,done,0,,,7,320,240,');

    click(q<HTMLButtonElement>(target, '[data-qa-filter="with-detections"]'));
    expect(qa(target, '[data-batch-filmstrip] [role="option"]').map((e) => e.getAttribute('data-batch-idx'))).toEqual(['0', '2']);
    nextBtn().focus(); nextBtn().click();
    await vi.waitFor(() => {
      expect(nextBtn().disabled).toBe(true);
      const thumb2 = target.querySelector('[data-batch-idx="2"]');
      expect(thumb2).not.toBeNull();
      expect(document.activeElement).toBe(thumb2);
    });
    expect(target.querySelector('.src-name')?.textContent).toBe('ccc.png');
    prevBtn().focus(); prevBtn().click();
    await vi.waitFor(() => {
      expect(prevBtn().disabled).toBe(true);
      const thumb0 = target.querySelector('[data-batch-idx="0"]');
      expect(thumb0).not.toBeNull();
      expect(document.activeElement).toBe(thumb0);
    });

    const strip = q(target, '[data-batch-filmstrip]');
    for (const [key, expectedName] of [['End', 'ccc.png'], ['Home', 'a.png'], ['ArrowRight', 'ccc.png']] as const) {
      strip.dispatchEvent(new KeyboardEvent('keydown', { key, bubbles: true, cancelable: true }));
      flushSync();
      expect(target.querySelector('.src-name')?.textContent).toBe(expectedName);
    }

    setInput(q<HTMLSelectElement>(target, '[data-batch-class-filter] select'), '1', 'change');
    expect(target.querySelector('[data-batch-filmstrip] [role="option"]')?.getAttribute('data-batch-idx')).toBe('2');
    setInput(q<HTMLInputElement>(target, 'input[type="range"]'), '0.91');
    expect([!!target.querySelector('[data-batch-empty]'), q<HTMLButtonElement>(target, 'button[data-batch-export="json"]').disabled, summaryBtn.disabled]).toEqual([true, true, true]);
    const showAllBtn = q<HTMLButtonElement>(target, '[data-batch-empty] button');
    showAllBtn.focus(); click(showAllBtn);
    await Promise.resolve();
    expect(qa(target, '[data-batch-filmstrip] [role="option"]')).toHaveLength(3);
    const allFilter = target.querySelector('[data-qa-filter="all"]');
    expect(allFilter).not.toBeNull();
    expect(document.activeElement).toBe(allFilter);
    cleanupPlayground();

    const sFail = await setupBatch(async () => { throw new Error('GPU timeout'); });
    sFail.pickFiles([makeImageFile('fail1.png'), makeImageFile('fail22.png')]);
    await until(() => sFail.badge(0) === '!', 'img 0 failed');
    const sumFail = q<HTMLButtonElement>(sFail.target, 'button[data-batch-export="summary-csv"]');
    expect([q<HTMLButtonElement>(sFail.target, 'button[data-batch-export="json"]').disabled, q<HTMLButtonElement>(sFail.target, 'button[data-batch-export="csv"]').disabled, sumFail.disabled]).toEqual([true, true, false]);
    sumFail.click();
    expect(await sFail.dl.blobs.at(-1)!.text()).toContain('fail1.png,error,0,,,,320,240,GPU timeout');
    cleanupPlayground();

    const dense1000 = makeDenseBoxes(1000, { spread: false }), fullWithSquare = [...dense1000, makeBox(1, 'square', 0.4, 5, 5, 15, 15)];
    const fDense = makeImageFile('dense-cap.png'), fSquare = makeImageFile('plain-square.png');
    let allAttempts = 0, deferredSig: AbortSignal | undefined, exportStarted = false;
    const sCap = await setupBatch((input, opts, signal) => {
      const sz = input.kind === 'file' ? input.file.size : 0;
      const pred = (boxes: Prediction['boxes']) => makePred(boxes, { model_id: opts.model_id, image: { width: 320, height: 240 }, device: 'cpu' });
      if (sz === fSquare.size) return Promise.resolve(pred([makeBox(1, 'square', 0.85)]));
      if (opts.max_det === 30_000) {
        if (++allAttempts === 1) return Promise.reject(new Error('transient ALL failure'));
        if (allAttempts === 2) {
          deferredSig = signal; exportStarted = true;
          return new Promise<Prediction>((_res, rej) => signal?.addEventListener('abort', () => rej(new DOMException('Aborted', 'AbortError')), { once: true }));
        }
        return Promise.resolve(pred(fullWithSquare));
      }
      return Promise.resolve(pred(dense1000));
    });
    sCap.pickFiles([fDense, fSquare]);
    await until(() => sCap.badge(0)?.includes('+'), 'item 0 capped');
    q<HTMLButtonElement>(sCap.target, 'button[data-batch-run]').click();
    await until(() => sCap.target.querySelector('[data-batch-summary]')?.textContent?.includes('2/2 run'), 'both run');

    const classSelect = q<HTMLSelectElement>(sCap.target, '[data-batch-class-filter] select');
    setInput(classSelect, '1', 'change');
    expect(qa(sCap.target, '[data-batch-filmstrip] [role="option"]')).toHaveLength(1);
    const jsonBtn = q<HTMLButtonElement>(sCap.target, 'button[data-batch-export="json"]');
    jsonBtn.click();
    await until(() => exportStarted, 'export ALL in flight');
    click(q<HTMLButtonElement>(sCap.target, '[data-qa-filter="empty"]'));
    expect(deferredSig?.aborted).toBe(true);
    await Promise.resolve();
    expect(sCap.dl.clickSpy).toHaveBeenCalledTimes(0);

    setInput(classSelect, '1', 'change');
    jsonBtn.click();
    await until(() => sCap.dl.clickSpy.mock.calls.length === 1, 'filtered JSON exported');
    const payload = JSON.parse(await sCap.dl.blobs.at(-1)!.text()) as { images: { filename: string }[] };
    expect(payload.images.map((im) => im.filename)).toEqual(['dense-cap.png', 'plain-square.png']);
  });
});
