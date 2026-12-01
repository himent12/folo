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
  const pickFiles = (files: File[]) => selectFiles(res.target.querySelector<HTMLInputElement>('input[type="file"][multiple]')!, files);
  const badge = (idx: number) => res.target.querySelector(`[data-batch-idx="${idx}"] [data-batch-badge]`)?.textContent;
  const pos = () => res.target.querySelector('[data-batch-pos]')?.textContent?.trim();
  const nextBtn = () => res.target.querySelector<HTMLButtonElement>('button[aria-label="Next image"]')!;
  const prevBtn = () => res.target.querySelector<HTMLButtonElement>('button[aria-label="Previous image"]')!;
  const runAll = () => btn(res.target, 'Run all', '[data-batch-bar] button');
  return { ...res, dl, pickFiles, badge, pos, nextBtn, prevBtn, runAll };
}

afterEach(cleanupPlayground);

describe('Playground multi-image batch filmstrip', () => {
  it('loads multiple images into a filmstrip, runs sequential Run All, steps with buttons/keyboard, and exports JSON/CSV', async () => {
    const files = [makeImageFile('img-1.png'), makeImageFile('img-22.png'), makeImageFile('img-333.png')];
    const countsBySize = new Map([[files[0]!.size, 1], [files[1]!.size, 3], [files[2]!.size, 2]]);
    const predictSpy = vi.fn<Api['predict']>(async (input, opts) =>
      fakeBatchPred(opts.model_id, countsBySize.get(input.kind === 'file' ? input.file.size : 0) ?? 1),
    );
    const { target, dl, pickFiles, badge, pos, nextBtn, runAll } = await setupBatch(predictSpy);
    pickFiles(files);

    await until(() => target.querySelectorAll('[data-batch-filmstrip] [role="option"]').length === 3, '3 thumbnails');
    await until(() => badge(0) === '1', 'first image badge');
    expect(pos()).toBe('1 / 3');
    expect(predictSpy).toHaveBeenCalledTimes(1);

    runAll().click();
    await until(() => badge(2) === '2', 'third image badge');
    expect(badge(1)).toBe('3');
    expect(target.querySelector('[data-batch-summary]')?.textContent).toContain('3/3 run');
    expect(target.querySelector('[data-batch-summary]')?.textContent).toContain('6 dets');
    expect(predictSpy).toHaveBeenCalledTimes(3);

    click(nextBtn());
    expect([pos(), target.querySelector('.src-name')?.textContent]).toEqual(['2 / 3', 'img-22.png']);
    window.dispatchEvent(new KeyboardEvent('keydown', { key: 'ArrowRight', bubbles: true }));
    flushSync();
    expect([pos(), target.querySelector('.src-name')?.textContent]).toEqual(['3 / 3', 'img-333.png']);
    window.dispatchEvent(new KeyboardEvent('keydown', { key: 'ArrowLeft', bubbles: true }));
    flushSync();
    expect(pos()).toBe('2 / 3');
    expect(predictSpy).toHaveBeenCalledTimes(3);

    const jsonBtn = target.querySelector<HTMLButtonElement>('button[aria-label="Export batch JSON"]')!;
    const csvBtn = target.querySelector<HTMLButtonElement>('button[aria-label="Export batch CSV"]')!;
    expect([jsonBtn.disabled, csvBtn.disabled]).toEqual([false, false]);
    jsonBtn.click();
    csvBtn.click();
    expect(dl.clickSpy).toHaveBeenCalledTimes(2);
  });

  it('aborts in-flight Run All on Stop and route unmount while revoking every object URL without leaks', async () => {
    const ab1 = makeAbortablePredict();
    const s1 = await setupBatch(ab1.predictSpy);
    s1.pickFiles([makeImageFile('a.png'), makeImageFile('bb.png'), makeImageFile('ccc.png')]);
    await until(() => ab1.calls.length === 1, 'initial predict');
    ab1.calls[0]!.resolve(fakeBatchPred('m_hard_s', 2));
    await until(() => s1.badge(0) === '2', 'img 0 done');

    s1.runAll().click();
    await until(() => ab1.calls.length === 2, 'img 1 in flight');
    click(btn(s1.target, 'Stop', '[data-batch-bar] button'));
    expect(ab1.signals[1]?.aborted).toBe(true);
    expect(ab1.predictSpy).toHaveBeenCalledTimes(2);
    expect(s1.badge(1)).toBe('—');

    click(s1.target.querySelector<HTMLButtonElement>('button[aria-label="Clear image"]')!);
    expect(s1.target.querySelector('[data-batch-bar]')).toBeNull();
    expect(s1.dl.createdUrls).toHaveLength(3);
    for (const u of s1.dl.createdUrls) expect(s1.dl.revokedUrls).toContain(u);
    cleanupPlayground();

    const ab2 = makeAbortablePredict();
    const s2 = await setupBatch(ab2.predictSpy);
    s2.pickFiles([makeImageFile('x.png'), makeImageFile('yy.png')]);
    await until(() => s2.target.querySelectorAll('[data-batch-filmstrip] [role="option"]').length === 2, '2 thumbs');
    s2.runAll().click();
    await until(() => ab2.signals.length >= 2, 'runAll signal');
    s2.view.unmount();
    expect(ab2.signals.every((s) => s.aborted)).toBe(true);
    expect(s2.dl.createdUrls).toHaveLength(2);
    for (const u of s2.dl.createdUrls) expect(s2.dl.revokedUrls).toContain(u);
  });

  it('supports Compare A/B cleanly alongside the batch filmstrip', async () => {
    const { target, pickFiles, badge, pos, nextBtn } = await setupBatch(async (_input, opts) =>
      fakeBatchPred(opts.model_id, opts.model_id === 'm_hard_s' ? 2 : 1),
    );
    pickFiles([makeImageFile('c1.png'), makeImageFile('c22.png')]);
    await until(() => badge(0) === '2', 'batch ready');
    btn(target, 'Compare A/B').click();
    await until(() => target.querySelector('[data-compare-view]'), 'compare stage');
    expect(target.querySelector('[data-batch-bar]')).not.toBeNull();
    nextBtn().click();
    await until(() => pos() === '2 / 2', 'stepped to image 2');
    expect(target.querySelector('[data-compare-view]')).not.toBeNull();
  });

  it('cancels in-flight single predict synchronously on Run All and aborts on Compare toggle', async () => {
    const ab = makeAbortablePredict();
    const s = await setupBatch(ab.predictSpy);
    s.pickFiles([makeImageFile('p1.png'), makeImageFile('p22.png'), makeImageFile('p333.png')]);
    await until(() => ab.calls.length === 1, 'initial single predict');

    click(s.runAll());
    expect(ab.calls[0]!.signal?.aborted).toBe(true);
    await until(() => ab.calls.length === 2, 'batch runAll item 0');
    expect(ab.predictSpy).toHaveBeenCalledTimes(2);

    ab.calls[1]!.resolve(fakeBatchPred('m_hard_s', 2));
    await until(() => ab.calls.length === 3, 'batch runAll item 1');
    expect(s.target.querySelector('.stage .busy')).toBeNull();
    click(s.nextBtn());
    expect(s.target.querySelector('.stage .busy')).not.toBeNull();
    click(s.prevBtn());
    expect(s.target.querySelector('.stage .busy')).toBeNull();

    click(btn(s.target, 'Compare A/B'));
    expect(ab.calls[2]!.signal?.aborted).toBe(true);
    expect([...s.target.querySelectorAll('[data-batch-bar] button')].some((b) => b.textContent?.includes('Stop'))).toBe(false);
  });

  it('aborts Run All on threshold change, invalidates on model switch, and falls back to single-image on partial decode failure', async () => {
    const ab = makeAbortablePredict();
    const { target, pickFiles, badge, runAll } = await setupBatch(ab.predictSpy);
    pickFiles([makeImageFile('t1.png'), makeImageFile('t22.png')]);
    await until(() => ab.calls.length === 1, 'item 0 started');
    ab.calls[0]!.resolve(fakeBatchPred('m_hard_s', 2));
    await until(() => badge(0) === '2', 'item 0 cached');

    runAll().click();
    await until(() => ab.calls.length === 2, 'item 1 in flight');
    setInput(target.querySelector<HTMLInputElement>('input[type="range"]')!, '0.5');
    expect(ab.signals[1]?.aborted).toBe(true);
    expect(badge(0)).toBe('2');

    router.route = parse('#/playground?model=m_shapes_n');
    flushSync();
    await until(() => badge(0) !== '2', 'stale badge cleared');

    let decodeIdx = 0;
    vi.stubGlobal('createImageBitmap', async () => {
      if (++decodeIdx === 1) throw new Error('corrupt');
      return { width: 100, height: 100, close: () => {} };
    });
    pickFiles([makeImageFile('bad.png'), makeImageFile('good.png')]);
    await until(() => target.querySelector('.src-name')?.textContent === 'good.png', 'single valid image');
    expect(target.querySelector('[data-batch-bar]')).toBeNull();
  });

  it('preserves error state without duplicate requests when Run All fails on the active image', async () => {
    let failNow = false;
    const predictSpy = vi.fn<Api['predict']>(async (_input, opts) => {
      if (failNow) throw new Error('Server 500 boom');
      return fakeBatchPred(opts.model_id, 1);
    });
    const { target, pickFiles, badge, nextBtn, runAll } = await setupBatch(predictSpy);
    pickFiles([makeImageFile('e1.png'), makeImageFile('e22.png')]);
    await until(() => badge(0) === '1', 'img 0 ok');

    failNow = true;
    nextBtn().click();
    await until(() => badge(1) === '!', 'img 1 failed');
    const callsBefore = predictSpy.mock.calls.length;

    runAll().click();
    await until(() => predictSpy.mock.calls.length === callsBefore + 1, 'runAll retried once');
    await sleep(30);
    flushSync();
    expect(predictSpy.mock.calls.length).toBe(callsBefore + 1);
    expect(target.querySelector('.notice')).not.toBeNull();
  });

  it('prevents an older batch decode from superseding a newer single-image pick and revokes superseded batch URLs', async () => {
    let resolveSecond!: (bmp: { width: number; height: number; close(): void }) => void;
    let calls = 0;
    const s = await setupBatch(async (_input, opts) => fakeBatchPred(opts.model_id, 1));
    vi.stubGlobal('createImageBitmap', () =>
      ++calls === 2 ? new Promise((r) => (resolveSecond = r)) : Promise.resolve({ width: 100, height: 100, close: () => {} }),
    );
    s.pickFiles([makeImageFile('slow-a.png'), makeImageFile('slow-b.png')]);
    await until(() => s.dl.createdUrls.length === 1 && calls === 2, 'slow-a URL allocated');
    const supersededUrl = s.dl.createdUrls[0]!;

    s.pickFiles([makeImageFile('winner.png')]);
    await until(() => s.target.querySelector('.src-name')?.textContent === 'winner.png', 'single image won');
    const winnerUrl = s.dl.createdUrls.at(-1)!;

    resolveSecond({ width: 320, height: 240, close: () => {} });
    await until(() => s.dl.revokedUrls.includes(supersededUrl), 'superseded URL revoked');
    flushSync();
    expect(s.target.querySelector('.src-name')?.textContent).toBe('winner.png');
    expect(s.target.querySelector('[data-batch-bar]')).toBeNull();
    expect(s.dl.revokedUrls).not.toContain(winnerUrl);
  });

  it('lets Model A resume cleanly when Compare A/B aborts Run All mid-first-frame', async () => {
    const ab = makeAbortablePredict();
    const s = await setupBatch(ab.predictSpy);
    s.pickFiles([makeImageFile('cmp1.png'), makeImageFile('cmp22.png')]);
    await until(() => ab.calls.length === 1, 'initial predict');
    s.runAll().click();
    await until(() => ab.calls.length === 2, 'batch runAll item 0');

    btn(s.target, 'Compare A/B').click();
    await until(() => ab.calls[1]!.signal?.aborted && ab.calls.filter((c) => c.model === 'm_hard_s').length >= 3, 'Model A resumed');
    ab.calls.filter((c) => c.model === 'm_hard_s').at(-1)!.resolve(fakeBatchPred('m_hard_s', 2));
    await until(() => s.badge(0) === '2', 'Model A populated');
  });

  it('does not replay failed ALL on Run All exit, aborts stale async export on higher conf, and syncs ALL completion', async () => {
    const dense1000 = makeDenseBoxes(1000);
    let allCalls = 0;
    let exportSig: AbortSignal | undefined;
    let exportPending = false;
    const s = await setupBatch((_input, opts, signal) => {
      if (opts.max_det === 30_000) {
        if (++allCalls <= 2) return Promise.reject(new Error('ALL temporarily failed'));
        exportSig = signal;
        exportPending = true;
        return new Promise<Prediction>((_res, rej) =>
          signal?.addEventListener('abort', () => rej(new DOMException('Aborted', 'AbortError')), { once: true }),
        );
      }
      return Promise.resolve(makePred(dense1000, { model_id: opts.model_id, image: { width: 320, height: 240 }, device: 'cpu' }));
    });
    s.pickFiles([makeImageFile('cap1.png'), makeImageFile('cap22.png')]);
    await until(() => s.badge(0)?.includes('+'), 'capped + badge');
    const allBefore = allCalls;

    click(s.nextBtn());
    s.runAll().click();
    await until(() => s.badge(1)?.includes('+'), 'item 1 capped');
    await until(() => !s.target.querySelector('button[data-batch-run]')?.textContent?.includes('Stop'), 'Run All exited');
    expect(allCalls).toBe(allBefore + 1);

    const jsonBtn = s.target.querySelector<HTMLButtonElement>('button[data-batch-export="json"]')!;
    jsonBtn.click();
    await until(() => exportPending, 'async export ALL started');
    expect(s.dl.clickSpy).toHaveBeenCalledTimes(0);
    setInput(s.target.querySelector<HTMLInputElement>('input[type="range"]')!, '0.8');
    jsonBtn.click();
    expect(exportSig?.aborted).toBe(true);
    expect(s.dl.clickSpy).toHaveBeenCalledTimes(1);
    await Promise.resolve();
    expect(s.dl.clickSpy).toHaveBeenCalledTimes(1);
    cleanupPlayground();

    const full1005 = [...dense1000, makeBox(1, 'square', 0.4, 5, 5, 15, 15)];
    let sawAll = false;
    const denseSpy = vi.fn<Api['predict']>(async (_input, opts) => {
      if (opts.max_det === 30_000) sawAll = true;
      return makePred(opts.max_det === 30_000 ? full1005 : dense1000, { model_id: opts.model_id, image: { width: 320, height: 240 }, device: 'cpu' });
    });
    const s2 = await setupBatch(denseSpy);
    s2.pickFiles([makeImageFile('dense1.png'), makeImageFile('dense22.png')]);
    await until(() => sawAll, 'ALL fetched');
    s2.runAll().click();
    await until(() => s2.target.querySelector('[data-batch-summary]')?.textContent?.includes('2/2 run'), 'both dense completed');
    expect(denseSpy.mock.calls.filter((c) => c[1].max_det === 30_000).length).toBeGreaterThanOrEqual(2);
  });

  it('ignores input/Alt keyboard events and routes mixed empty-MIME images plus video into batch mode', async () => {
    const { target, pickFiles, pos } = await setupBatch(async (_input, opts) => fakeBatchPred(opts.model_id, 1));
    pickFiles([makeImageFile('k1.png'), makeImageFile('k22.png')]);
    await until(() => target.querySelectorAll('[data-batch-filmstrip] [role="option"]').length === 2, '2 thumbs');

    target.querySelector<HTMLInputElement>('input[type="range"]')!.dispatchEvent(new KeyboardEvent('keydown', { key: 'ArrowRight', bubbles: true }));
    flushSync();
    expect(pos()).toBe('1 / 2');

    const altEv = new KeyboardEvent('keydown', { key: 'ArrowRight', altKey: true, bubbles: true, cancelable: true });
    target.querySelector<HTMLElement>('[data-batch-filmstrip]')!.dispatchEvent(altEv);
    flushSync();
    expect(altEv.defaultPrevented).toBe(false);
    expect(pos()).toBe('1 / 2');

    pickFiles([
      new File([PNG_HEAD, 'a'], 'no-mime-a.png', { type: '' }),
      new File([PNG_HEAD, 'bb'], 'no-mime-b.png', { type: '' }),
      new File(['ftyp'], 'clip.mp4', { type: 'video/mp4' }),
    ]);
    await until(() => target.querySelectorAll('[data-batch-filmstrip] [role="option"]').length === 2, '2 empty-MIME images');
    expect(target.querySelector('[data-media-bar]')).toBeNull();
  });

  it('preserves page scroll on filmstrip mount, keeps focus across Run all -> Stop -> Batch JSON, and labels Model A scope in Compare mode (Playtest R20)', async () => {
    const origScroll = Element.prototype.scrollIntoView;
    const scrollIntoViewSpy = vi.fn();
    Element.prototype.scrollIntoView = scrollIntoViewSpy;
    onTestCleanup(() => (Element.prototype.scrollIntoView = origScroll));

    const ab = makeAbortablePredict();
    const { target, pickFiles, badge, nextBtn } = await setupBatch(ab.predictSpy);
    pickFiles([makeImageFile('f1.png'), makeImageFile('f22.png')]);
    await until(() => target.querySelectorAll('[data-batch-filmstrip] [role="option"]').length === 2, '2 thumbnails');

    expect(scrollIntoViewSpy).not.toHaveBeenCalled();
    const strip = target.querySelector<HTMLDivElement>('[data-batch-filmstrip]')!;
    const rect = (left: number, right: number, width: number) => ({ left, right, width, top: 0, bottom: 60, height: 60, x: left, y: 0, toJSON: () => ({}) } as DOMRect);
    vi.spyOn(strip, 'getBoundingClientRect').mockReturnValue(rect(0, 100, 100));
    vi.spyOn(strip.querySelector<HTMLButtonElement>('button[data-batch-idx="1"]')!, 'getBoundingClientRect').mockReturnValue(rect(120, 204, 84));
    strip.scrollLeft = 0;

    await until(() => ab.calls.length === 1, 'item 0 predict');
    ab.calls[0]!.resolve(fakeBatchPred('m_hard_s', 2));
    await until(() => badge(0) === '2', 'item 0 done');

    const cmpBtn = btn(target, 'Compare A/B');
    click(cmpBtn);
    const runBtn = target.querySelector<HTMLButtonElement>('button[data-batch-run]')!;
    const jsonBtn = target.querySelector<HTMLButtonElement>('button[data-batch-export="json"]')!;
    const csvBtn = target.querySelector<HTMLButtonElement>('button[data-batch-export="csv"]')!;
    expect(target.querySelector('[data-batch-summary]')?.textContent).toContain('Model A ·');
    expect([runBtn.textContent?.trim(), jsonBtn.textContent?.trim(), csvBtn.textContent?.trim()]).toEqual(['Run all A', 'A JSON', 'A CSV']);
    expect([runBtn.getAttribute('aria-label'), jsonBtn.getAttribute('aria-label'), csvBtn.getAttribute('aria-label')]).toEqual([
      expect.stringContaining('Run all A'), expect.stringContaining('A JSON'), expect.stringContaining('A CSV'),
    ]);
    click(cmpBtn);

    runBtn.focus();
    click(runBtn);
    expect(runBtn.textContent?.trim()).toBe('Stop');
    expect(document.activeElement).toBe(runBtn);

    vi.spyOn(strip.querySelector<HTMLButtonElement>('button[data-batch-idx="0"]')!, 'getBoundingClientRect').mockReturnValue(rect(-80, 4, 84));
    strip.scrollLeft = 60;
    ab.calls.at(-1)!.resolve(fakeBatchPred('m_hard_s', 1));
    await until(() => runBtn.disabled && document.activeElement === jsonBtn, 'focus moved to Batch JSON');
    expect(strip.scrollLeft).toBe(60);

    strip.scrollLeft = 0;
    click(nextBtn());
    expect(strip.scrollLeft).toBeGreaterThan(0);
    expect(scrollIntoViewSpy).not.toHaveBeenCalled();

    click(cmpBtn);
    expect(runBtn.textContent?.trim()).toBe('All A run');
    expect(runBtn.getAttribute('aria-label')).toContain('All A run');

    click(cmpBtn);
    const before = ab.calls.length;
    pickFiles([makeImageFile('b1.png'), makeImageFile('b22.png')]);
    await until(() => ab.calls.length > before, 'second batch item 0');
    ab.calls.at(-1)!.resolve(fakeBatchPred('m_hard_s', 1));
    await until(() => badge(0) === '1', 'second batch item 0 done');
    const runBtn2 = target.querySelector<HTMLButtonElement>('button[data-batch-run]')!;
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
  it('filters filmstrip by With detections / Empty / Specific class with live counts, keyboard navigation, and filtered exports', async () => {
    const f1 = makeImageFile('a.png');
    const f2 = makeImageFile('bb.png');
    const f3 = makeImageFile('ccc.png');
    const bySize = new Map([
      [f1.size, [makeBox(0, 'circle', 0.92)]],
      [f2.size, []],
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
    target.querySelector<HTMLButtonElement>('button[data-batch-run]')!.click();
    await until(() => target.querySelector('[data-batch-summary]')?.textContent?.includes('3/3 run'), 'all 3 run');

    expect(['all', 'with-detections', 'empty'].map((k) => target.querySelector(`[data-qa-filter="${k}"] .qa-count`)?.textContent?.trim())).toEqual(['3', '2', '1']);

    click(target.querySelector<HTMLButtonElement>('[data-qa-filter="empty"]')!);
    expect(target.querySelectorAll('[data-batch-filmstrip] [role="option"]')).toHaveLength(1);
    expect([target.querySelector('.src-name')?.textContent, pos()]).toEqual(['bb.png', '1 / 1']);
    expect(target.querySelector('[data-batch-match-count]')?.textContent).toContain('1 of 3');

    const summaryBtn = target.querySelector<HTMLButtonElement>('button[data-batch-export="summary-csv"]')!;
    expect(summaryBtn.disabled).toBe(false);
    summaryBtn.click();
    expect(dl.downloads).toHaveLength(1);
    expect(dl.downloads[0]!.filename).toContain('-empty-summary-1img.csv');
    const emptyCsv = await dl.downloads[0]!.blob.text();
    expect(emptyCsv).toContain('filename,status,detections,classes,top_confidence,total_ms,image_width,image_height,error');
    expect(emptyCsv).toContain('bb.png,done,0,,,7,320,240,');

    click(target.querySelector<HTMLButtonElement>('[data-qa-filter="with-detections"]')!);
    expect([...target.querySelectorAll('[data-batch-filmstrip] [role="option"]')].map((e) => e.getAttribute('data-batch-idx'))).toEqual(['0', '2']);
    nextBtn().focus();
    nextBtn().click();
    await vi.waitFor(() => {
      expect(nextBtn().disabled).toBe(true);
      expect(document.activeElement).toBe(target.querySelector('[data-batch-idx="2"]'));
    });
    expect(target.querySelector('.src-name')?.textContent).toBe('ccc.png');
    prevBtn().focus();
    prevBtn().click();
    await vi.waitFor(() => {
      expect(prevBtn().disabled).toBe(true);
      expect(document.activeElement).toBe(target.querySelector('[data-batch-idx="0"]'));
    });

    const strip = target.querySelector<HTMLElement>('[data-batch-filmstrip]')!;
    for (const [key, expectedName] of [['End', 'ccc.png'], ['Home', 'a.png'], ['ArrowRight', 'ccc.png']] as const) {
      strip.dispatchEvent(new KeyboardEvent('keydown', { key, bubbles: true, cancelable: true }));
      flushSync();
      expect(target.querySelector('.src-name')?.textContent).toBe(expectedName);
    }

    setInput(target.querySelector<HTMLSelectElement>('[data-batch-class-filter] select')!, '1', 'change');
    expect(target.querySelector('[data-batch-filmstrip] [role="option"]')?.getAttribute('data-batch-idx')).toBe('2');

    setInput(target.querySelector<HTMLInputElement>('input[type="range"]')!, '0.91');
    expect(target.querySelector('[data-batch-empty]')).not.toBeNull();
    expect([target.querySelector<HTMLButtonElement>('button[data-batch-export="json"]')!.disabled, summaryBtn.disabled]).toEqual([true, true]);

    const showAllBtn = target.querySelector<HTMLButtonElement>('[data-batch-empty] button')!;
    showAllBtn.focus();
    click(showAllBtn);
    await Promise.resolve();
    expect(target.querySelectorAll('[data-batch-filmstrip] [role="option"]')).toHaveLength(3);
    expect(document.activeElement).toBe(target.querySelector('[data-qa-filter="all"]'));
  });

  it('enables Summary CSV on an all-failed batch and exports failure diagnostics while keeping detection exports disabled', async () => {
    const s = await setupBatch(async () => {
      throw new Error('GPU timeout');
    });
    s.pickFiles([makeImageFile('fail1.png'), makeImageFile('fail22.png')]);
    await until(() => s.badge(0) === '!', 'img 0 failed');
    expect(s.target.querySelector<HTMLButtonElement>('button[data-batch-export="json"]')!.disabled).toBe(true);
    expect(s.target.querySelector<HTMLButtonElement>('button[data-batch-export="csv"]')!.disabled).toBe(true);
    const summaryBtn = s.target.querySelector<HTMLButtonElement>('button[data-batch-export="summary-csv"]')!;
    expect(summaryBtn.disabled).toBe(false);
    summaryBtn.click();
    expect(await s.dl.blobs.at(-1)!.text()).toContain('fail1.png,error,0,,,,320,240,GPU timeout');
  });

  it('completes capped non-matching items before filtered export and aborts stale export if QA filter changes mid-flight', async () => {
    const dense1000 = makeDenseBoxes(1000, { spread: false });
    const fullWithSquare = [...dense1000, makeBox(1, 'square', 0.4, 5, 5, 15, 15)];
    const fDense = makeImageFile('dense-cap.png');
    const fSquare = makeImageFile('plain-square.png');
    let allAttempts = 0;
    let deferredSig: AbortSignal | undefined;
    let exportStarted = false;

    const s = await setupBatch((input, opts, signal) => {
      const sz = input.kind === 'file' ? input.file.size : 0;
      const pred = (boxes: Prediction['boxes']) =>
        makePred(boxes, { model_id: opts.model_id, image: { width: 320, height: 240 }, device: 'cpu' });
      if (sz === fSquare.size) return Promise.resolve(pred([makeBox(1, 'square', 0.85)]));
      if (opts.max_det === 30_000) {
        if (++allAttempts === 1) return Promise.reject(new Error('transient ALL failure'));
        if (allAttempts === 2) {
          deferredSig = signal;
          exportStarted = true;
          return new Promise<Prediction>((_res, rej) =>
            signal?.addEventListener('abort', () => rej(new DOMException('Aborted', 'AbortError')), { once: true }),
          );
        }
        return Promise.resolve(pred(fullWithSquare));
      }
      return Promise.resolve(pred(dense1000));
    });

    s.pickFiles([fDense, fSquare]);
    await until(() => s.badge(0)?.includes('+'), 'item 0 capped');
    s.target.querySelector<HTMLButtonElement>('button[data-batch-run]')!.click();
    await until(() => s.target.querySelector('[data-batch-summary]')?.textContent?.includes('2/2 run'), 'both run');

    const classSelect = s.target.querySelector<HTMLSelectElement>('[data-batch-class-filter] select')!;
    setInput(classSelect, '1', 'change');
    expect(s.target.querySelectorAll('[data-batch-filmstrip] [role="option"]')).toHaveLength(1);

    const jsonBtn = s.target.querySelector<HTMLButtonElement>('button[data-batch-export="json"]')!;
    jsonBtn.click();
    await until(() => exportStarted, 'export ALL in flight');
    click(s.target.querySelector<HTMLButtonElement>('[data-qa-filter="empty"]')!);
    expect(deferredSig?.aborted).toBe(true);
    await Promise.resolve();
    expect(s.dl.clickSpy).toHaveBeenCalledTimes(0);

    setInput(classSelect, '1', 'change');
    jsonBtn.click();
    await until(() => s.dl.clickSpy.mock.calls.length === 1, 'filtered JSON exported');
    const payload = JSON.parse(await s.dl.blobs.at(-1)!.text()) as { images: { filename: string }[] };
    expect(payload.images.map((im) => im.filename)).toEqual(['dense-cap.png', 'plain-square.png']);
  });
});
