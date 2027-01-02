// @vitest-environment happy-dom
// Pure & DOM helper unit tests: intake, viewState, predict/session/json/catalog/notice, compare, zoom, export, media & batch helpers.
import { createRoot, flush as flushSync, signal } from 'fw';
import { afterEach, describe, expect, it, vi } from 'vitest';
import { hub } from '$lib/api/index';
import type { Dataset, DatasetImage, Model, Prediction } from '$lib/api/types';
import { pendingBlobRevokeCount, revokePendingBlobUrls, toCsv } from '$lib/tableExport';
import { toast } from '$lib/ui/toast';
import { compareBadgeText, drawAnnotations, exportComparePng, exportDetectionsJson, exportFilename, visibleTruthBoxes } from './export';
import { jsonLines, jsonText, jsonTokens } from './ResultsPanel';
import {
  clampMediaTime, createFpsTracker, createFrameThrottle, DEFAULT_FRAME_STEP_SEC, describeCameraError, formatMediaTime,
  frameIndexAt, isVideoFile, parseMp4FrameStep, parseWebmFrameStep, probeVideoFrameStep, stepFrameTime, stopMediaStream,
  summarizeFrameDeltas, totalFramesFor, videoFrameName,
} from './media';
import {
  areDefaultThresholds, classCounts, confidenceSummary, detectionIndex, deviceLabel, droppedImages, focusNotice,
  followVanished, holdNoticeFocus, missing, nextRowIndex, predictionJson, serverReads, smallerModelOf, sourceDims,
  sourceFullName, sourceShortName, takeImage, vanished, visibleClasses, visibleRows, whereLabel,
} from './playgroundState';
import { buildWasmDetectOptions, DEFAULTS, looksLikeFolo } from './predict';
import { fromUrl, playgroundPath, session, type Session } from './session';
import { cleanupPlayground, clearToasts, makeBatchItem, makeBox, makeFileSource, makeModel, makePred, mockCanvas2d, mockDownloads, onTestCleanup, sleep } from './testHelpers';
import {
  BATCH_CSV_HEADERS, BATCH_SUMMARY_CSV_HEADERS, batchPredKey, batchQaCounts, buildBatchCsvRows, buildBatchJson,
  buildBatchSummaryCsvRows, exportBatchCsv, exportBatchJson, exportBatchSummaryCsv, filterBatchBoxes, filterBatchItems,
  matchesBatchQaFilter, summarizeBatch, type BatchFilter, type BatchItem,
} from './useBatchSession';
import { comparePredictionJson, formatCompareTimingMeta, formatLatencyComparison, formatSignedDelta, pickDefaultModelB, summarizeComparison } from './useCompare';
import { createZoomState, fittedImageRect, panToPx, pxToNormPan, splitGeometry, visibleLabelSlice } from './ZoomStage';

afterEach(() => { cleanupPlayground(); document.body.innerHTML = ''; });

const bytes = (...b: number[]) => new Uint8Array(b);
const GIF = bytes(0x47, 0x49, 0x46, 0x38, 0x39, 0x61, 0, 0, 0, 0, 0, 0), PNG = bytes(0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a, 0, 0, 0, 0);
const concat = (...parts: Uint8Array[]): Uint8Array<ArrayBuffer> => { const out = new Uint8Array(new ArrayBuffer(parts.reduce((n, p) => n + p.length, 0))); let off = 0; for (const p of parts) { out.set(p, off); off += p.length; } return out; };
const ebmlVint = (n: number | null) => n === null ? bytes(0xff) : n < 0x7f ? bytes(0x80 | n) : bytes(0x40 | (n >> 8), n & 0xff);
const ebmlUint = (v: number, len = 4) => Uint8Array.from({ length: len }, (_, i) => Math.floor(v / 256 ** (len - 1 - i)) & 0xff);
const ebmlId = (id: number) => { const out: number[] = []; for (let v = id; v > 0; v = Math.floor(v / 256)) out.unshift(v & 0xff); return new Uint8Array(out); };
const ebmlElem = (id: number, body: Uint8Array, unknown = false) => concat(ebmlId(id), ebmlVint(unknown ? null : body.length), body);
const simpleBlock = (track: number, relTs: number) => ebmlElem(0xa3, bytes(0x80 | track, (relTs >> 8) & 0xff, relTs & 0xff, 0x80, 0x00));
const u32 = (n: number) => bytes((n >>> 24) & 0xff, (n >>> 16) & 0xff, (n >>> 8) & 0xff, n & 0xff), fourcc = (s: string) => new Uint8Array([...s].map((c) => c.charCodeAt(0)));
const mp4Box = (type: string, body: Uint8Array) => concat(u32(body.length + 8), fourcc(type), body);
const safetensors = (header: string, data = 8, claim?: number) => { const json = new TextEncoder().encode(header), len = new DataView(new ArrayBuffer(8)); len.setBigUint64(0, BigInt(claim ?? json.length), true); return new Blob([len.buffer, json, new Uint8Array(data)]); };

describe('intake, viewState, folo headers, session URLs, json, catalog, and notice focus', () => {
  const samplePred = makePred([makeBox(1, 'square', 0.9, 0, 0, 10, 10), makeBox(0, 'circle', 0.8, 20, 20, 40, 40), makeBox(1, 'square', 0.7, 50, 50, 70, 70)]);

  it('handles image magic bytes, GIF conversion, decode errors, viewState derivations, safetensors, session/URL, json, catalog, and notice focus', async () => {
    expect([serverReads(PNG), serverReads(bytes(0xff, 0xd8, 0xff, 0xe0)), serverReads(GIF)]).toEqual([true, true, false]);
    vi.stubGlobal('createImageBitmap', async () => ({ width: 4, height: 3, close: () => {} }));
    const png = new Blob([PNG], { type: 'image/png' });
    vi.spyOn(HTMLCanvasElement.prototype, 'getContext').mockReturnValue({ drawImage: () => {} } as never);
    vi.spyOn(HTMLCanvasElement.prototype, 'toBlob').mockImplementation((cb) => cb(png));
    expect(await takeImage(new Blob([GIF], { type: 'image/gif' }), 'anim.gif')).toMatchObject({ file: png, width: 4, height: 3, converted: true });
    vi.stubGlobal('createImageBitmap', async () => { throw new Error('nope'); });
    expect([(await takeImage(new Blob(['text'], { type: 'text/plain' }), 'notes.txt')), droppedImages([new File(['x'], 'a.txt', { type: 'text/plain' }), new File(['x'], 'b.jpg', { type: 'image/jpeg' })]).map((x) => x.name)]).toEqual([
      { error: 'notes.txt is not an image. Use a JPEG, PNG, BMP or WebP file.' }, ['b.jpg'],
    ]);

    const small = makeModel('m_n', 'folo-n', ['a', 'b']), medium = makeModel('m_m', 'folo-m', ['a', 'b']), src = makeFileSource('photo.jpg', { width: 320, height: 240 }), hidden = new Set([0]);
    expect([
      smallerModelOf(medium, [small, medium]), whereLabel({ ...samplePred, backend: 'webgpu' }), deviceLabel({ ...samplePred, backend: 'webgpu' }, 'RTX 4080'),
      sourceDims(null, src), sourceFullName(src), sourceShortName(src),
      [...(visibleClasses(['circle', 'square'], hidden) ?? [])], visibleRows(samplePred.boxes, hidden).map((r) => r.i), classCounts(samplePred.boxes),
      detectionIndex(samplePred.boxes[1]!, samplePred.boxes, hidden), nextRowIndex('ArrowDown', 0, 3), nextRowIndex('End', 0, 3),
      areDefaultThresholds(DEFAULTS.conf, 0.3, DEFAULTS.maxDet, true), areDefaultThresholds(DEFAULTS.conf, 0.3, DEFAULTS.maxDet, false),
      'iou' in (predictionJson(samplePred, true, samplePred.boxes, { conf: 0.25, iou: 0.7, maxDet: 300, o2o: true })?.filter ?? {}),
      predictionJson(samplePred, true, samplePred.boxes.filter((b) => b.class !== 0), { conf: 0.25, iou: 0.7, maxDet: 300, o2o: false, hiddenClasses: ['circle'] })?.filter,
      confidenceSummary([{ b: { score: 0.92 } }, { b: { score: 0.61 } }, { b: { score: 0.33 } }]),
    ]).toEqual([
      small, 'browser · WebGPU', 'WebGPU · RTX 4080', { width: 320, height: 240 }, 'photo.jpg', 'photo.jpg',
      [1], [0, 2], [[1, 2], [0, 1]], null, 1, 2, true, false, false, { conf: 0.25, iou: 0.7, max_det: 300, hidden_classes: ['circle'] },
      expect.objectContaining({ count: 3, min: 0.33, median: 0.61, max: 0.92, high: 1, mid: 1, low: 1 }),
    ]);

    expect([await looksLikeFolo(safetensors('{"__metadata__":{"folo.arch":"folo-n"}}')), await looksLikeFolo(safetensors('{"a":1}', 0, 4096)), buildWasmDetectOptions({ conf: 0.01, iou: 1, maxDet: 1000, perClassConf: { 0: 0.4 } })]).toEqual([
      true, false, { conf: 0.01, iou: 1, maxDet: 1000, perClassConf: { 0: 0.4 }, confInclusive: true },
    ]);

    const s = { source: null, pred: null, runOn: 'server', conf: 0.4, iou: 0.7, maxDet: 300, labels: true, scores: true, truth: false, hidden: [] } satisfies Session;
    hub.mode = 'live'; session.set(s); expect(session.get()).toBe(s); hub.mode = 'mock'; expect(session.get()).toBeNull(); hub.mode = 'live'; expect(session.get()).toBe(s);
    const ds = { id: 'ds_1', name: 'shapes' } as Dataset, img = { id: 'im 7', file: 'a.jpg', split: 'val' } as DatasetImage;
    const path = playgroundPath({ model: 'm_a', source: { kind: 'dataset', ds, img, at: 12 }, conf: 0.5, iou: 0.7, maxDet: 300 });
    expect([path, fromUrl(new URLSearchParams(path.split('?')[1])), playgroundPath({ model: 'm_fast_n', source: null, conf: 0.25, iou: 0.5, iouOverridden: true, o2o: false, maxDet: 300 }), playgroundPath({ model: 'm_shapes_s', source: null, conf: 0.25, iou: 0.5, iouOverridden: true, o2o: true, maxDet: 300 })]).toEqual([
      '/playground?model=m_a&dataset=ds_1&image=im+7&split=val&at=12&conf=0.5', { model: 'm_a', image: { dataset: 'ds_1', image: 'im 7', split: 'val', at: 12 }, conf: 0.5, iou: null, maxDet: null }, '/playground?model=m_fast_n&iou=0.5', '/playground?model=m_shapes_s',
    ]);

    const v = { model_id: 'm_1', image: { width: 640, height: 480 }, boxes: [{ class: 0, name: 'bolt', score: 0.93 }], ok: true, none: null };
    const text = jsonText(v), lines = jsonLines(jsonTokens(v));
    expect([JSON.parse(text), lines.map((l) => ' '.repeat(l.indent) + l.tokens.map((x) => x.v).join(''))]).toEqual([v, text.split('\n')]);

    const m = (id: string) => ({ id, name: `${id}-best` }) as Model;
    expect([vanished(m('a'), m('b'), [m('b')])?.id, missing('m_gone', [m('a')])]).toEqual(['a', 'm_gone']);
    const list1 = signal<Model[]>([m('a'), m('b')]), adopted: string[] = [];
    const stop1 = createRoot((d) => (followVanished(() => list1.get()[0] ?? null, () => list1.get(), () => null, (id) => adopted.push(id)), d));
    flushSync(); list1.set([m('b')]); flushSync(); expect([adopted, toast.items[0]?.title]).toEqual([['b'], 'a-best no longer exists']); stop1(); clearToasts();

    const origScroll = Element.prototype.scrollIntoView; onTestCleanup(() => (Element.prototype.scrollIntoView = origScroll));
    const strip = document.body.appendChild(document.createElement('div')); strip.innerHTML = '<p class="title">Prediction failed</p><button>Retry</button>';
    const into = vi.fn(); Element.prototype.scrollIntoView = into;
    const h = focusNotice(strip); expect([document.activeElement === h, into.mock.calls.length]).toEqual([true, 0]);
    const stopFocus = holdNoticeFocus(strip); strip.innerHTML = '<p class="title">Failed</p>'; await sleep(0); expect(document.activeElement).toBe(strip.querySelector('.title')); stopFocus();
  });
});

describe('compare, zoom math, export, media probing, and batch QA helpers', () => {
  const predA = makePred([makeBox(0, 'circle', 0.9), makeBox(1, 'square', 0.8, 60, 60, 120, 120)], { model_id: 'm_a', timing: { preprocess_ms: 2, inference_ms: 18, postprocess_ms: 1, total_ms: 21 } });
  const predB = makePred([makeBox(0, 'circle', 0.95, 12, 12, 52, 52), makeBox(2, 'triangle', 0.85, 300, 100, 360, 160)], { model_id: 'm_b', timing: { preprocess_ms: 2, inference_ms: 7.5, postprocess_ms: 0.5, total_ms: 10 } });

  it('summarizes comparisons, computes zoom/split geometry, and downloads annotated PNG & JSON', async () => {
    const a = makeModel('m_a', 'folo-n', ['circle', 'square']), other = makeModel('m_other', 'folo-n', ['person']), same = makeModel('m_b', 'folo-n', ['circle', 'square']);
    const sum = summarizeComparison({ boxesA: predA.boxes, boxesB: predB.boxes, predA, predB });
    const payload = comparePredictionJson({ view: 'split', predA, predB, hasResultA: true, hasResultB: true, boxesA: predA.boxes, boxesB: predB.boxes, modelAName: 'A', modelBName: 'B', runOnA: 'server', runOnB: 'cpu', o2oA: true, o2oB: false, filter: { conf: 0.3, iou: 0.65, maxDet: 100 }, summary: sum });
    expect([
      pickDefaultModelB(a, [a, other, same]), sum.classDiff, 'iou' in (payload?.a?.filter ?? {}),
      [3, -2, 0, null].map(formatSignedDelta), formatLatencyComparison({ latencyA: 20, latencyB: 10, latencyDeltaMs: -10, speedupRatio: 2 }),
      formatCompareTimingMeta(predA, predB), exportFilename('Sample (01)', 'png'), compareBadgeText('B', 'shapes-n', null, null),
      visibleTruthBoxes([{ class: 0, x1: 0, y1: 0, x2: 10, y2: 10 }, { class: 1, x1: 20, y1: 20, x2: 30, y2: 30 }], new Set([1])).map((b) => b.class),
    ]).toEqual([same, { both: ['circle'], onlyA: ['square'], onlyB: ['triangle'] }, false, ['+3', '-2', '0', '—'], expect.stringContaining('B 2.0× faster'), 'A 21.0 ms · B 10.0 ms', 'sample-01.png', 'B · shapes-n · unavailable', [1]]);

    const zoom = createZoomState(); zoom.viewportW.set(400); zoom.viewportH.set(400); zoom.z.set(2);
    expect([visibleLabelSlice(zoom, 640, 640), panToPx(4, 200, 1000, 4)]).toEqual([[25, 75, 25, 75], 300]);
    const split = splitGeometry({ viewportW: 1000, viewportH: 400, imgW: 200, imgH: 400, z: 1, nx: 0, splitPct: 10 });
    expect([split.divider, split.imagePct]).toEqual([42, 10]);
    const sideRect = fittedImageRect(400, 400, 1200, 400), splitRect = fittedImageRect(800, 400, 1200, 400);
    expect(panToPx(pxToNormPan(-0.15 * sideRect.rw * 2, sideRect.rw, 400, 2), splitRect.rw, 800, 2) / (splitRect.rw * 2)).toBeCloseTo(-0.15);

    const { ctx, calls } = mockCanvas2d({ stubPrototype: false });
    drawAnnotations(ctx, { boxes: [{ class: 0, x1: 20, y1: 40, x2: 120, y2: 140, score: 0.91 }], truth: [{ class: 0, x1: 18, y1: 38, x2: 118, y2: 138 }], classes: ['circle'], labels: true, scores: true }, { ox: 0, oy: 0, width: 640, height: 480 });
    expect([calls.includes('setLineDash'), calls.includes('fillText:circle 0.91')]).toEqual([true, true]);

    const dl = mockDownloads('blob:mock-');
    expect([exportDetectionsJson('frame-01', { boxes: [] }), pendingBlobRevokeCount()]).toEqual([true, 1]);
    revokePendingBlobUrls(); expect(pendingBlobRevokeCount()).toBe(0);

    const { ctx: c2, texts, drawImageCalls } = mockCanvas2d({ stubPrototype: false }), origCreate = document.createElement.bind(document);
    vi.spyOn(document, 'createElement').mockImplementation(((tag: string) => {
      const el = origCreate(tag);
      if (tag === 'canvas') { vi.spyOn(el as HTMLCanvasElement, 'getContext').mockReturnValue(c2); vi.spyOn(el as HTMLCanvasElement, 'toBlob').mockImplementation((cb) => cb(new Blob(['png'], { type: 'image/png' }))); }
      return el;
    }) as typeof document.createElement);
    vi.stubGlobal('createImageBitmap', vi.fn(async () => ({ width: 320, height: 240, close: vi.fn() })));
    expect(await exportComparePng({ source: makeFileSource('frame.png', { file: new File(['x'], 'frame.png', { type: 'image/png' }), width: 320, height: 240 }), src: null, width: 320, height: 240, view: 'side-by-side', splitPct: 50, layerA: { boxes: [], classes: ['circle'], labels: true, scores: true, caption: 'A · 1 det' }, layerB: { boxes: [], classes: ['circle'], labels: true, scores: true, caption: 'B · unavailable' }, filenameBase: 'cmp' })).toBe(true);
    expect([drawImageCalls, texts.includes('A · 1 det')]).toEqual([[[0, 32, 320, 240], [324, 32, 320, 240]], true]);
    revokePendingBlobUrls();
  });

  it('handles media timing/throttle/FPS/container probes and batch QA/CSV/JSON exports', async () => {
    expect([
      isVideoFile({ name: 'clip.mp4', type: 'video/mp4' }), isVideoFile({ name: 'photo.jpg', type: 'image/jpeg' }),
      clampMediaTime(-2, 10), clampMediaTime(15, 10), stepFrameTime(0.033, -1, 10, DEFAULT_FRAME_STEP_SEC),
      formatMediaTime(65.34), frameIndexAt(0.25, 0.1), totalFramesFor(1.1, 0.1), videoFrameName('traffic.mp4', 4.25),
      describeCameraError(Object.assign(new Error('denied'), { name: 'NotAllowedError' })),
    ]).toEqual([true, false, 0, 10, 0, '1:05.3', 3, 11, 'traffic@4.25s.jpg', expect.stringContaining('permission was denied')]);

    vi.useFakeTimers();
    try {
      let now = 1000; const fired: number[] = [];
      const throttle = createFrameThrottle({ minIntervalMs: 120, now: () => now, onTrigger: () => { fired.push(now); throttle.beginFlight(); } });
      throttle.schedule(false); now = 1050; throttle.schedule(false); throttle.endFlight(); now = 1120; vi.advanceTimersByTime(70);
      expect(fired).toEqual([1000, 1120]); throttle.cancel();
    } finally { vi.useRealTimers(); }

    const tracker = createFpsTracker(4);
    expect([tracker.record(6, 1000), tracker.record(6, 1050)]).toEqual([{ fps: 0, latencyMs: 6 }, { fps: 20, latencyMs: 6 }]);
    const stopA = vi.fn(); stopMediaStream({ getTracks: () => [{ stop: stopA }] } as unknown as MediaStream); expect(stopA).toHaveBeenCalledTimes(1);

    expect(summarizeFrameDeltas([33, 34, 33, 33, 34, 33])).toBeCloseTo(33.333, 2);
    const webm = concat(ebmlElem(0x1a45dfa3, ebmlElem(0x4286, bytes(1))), ebmlElem(0x18538067, concat(ebmlElem(0x1549a966, ebmlElem(0x2ad7b1, ebmlUint(1_000_000, 4))), ebmlElem(0x1654ae6b, ebmlElem(0xae, concat(ebmlElem(0xd7, bytes(1)), ebmlElem(0x83, bytes(1))))), ebmlElem(0x1f43b675, concat(ebmlElem(0xe7, ebmlUint(0, 2)), ...[0, 100, 200, 300].map((t) => simpleBlock(1, t))))), true));
    expect(parseWebmFrameStep(webm)).toBeCloseTo(0.1, 6);
    const mdhd = mp4Box('mdhd', concat(new Uint8Array(12), u32(10_000), new Uint8Array(4)));
    const stts = mp4Box('minf', mp4Box('stbl', mp4Box('stts', concat(new Uint8Array(4), u32(1), u32(10), u32(1000)))));
    const mp4 = concat(mp4Box('ftyp', fourcc('isom0000')), mp4Box('moov', mp4Box('trak', mp4Box('mdia', concat(mp4Box('hdlr', concat(new Uint8Array(8), fourcc('vide'), new Uint8Array(12))), mdhd, stts)))));
    expect([parseMp4FrameStep(mp4), await probeVideoFrameStep(new Blob([mp4], { type: 'video/mp4' })), await probeVideoFrameStep(new Blob(['bad']))]).toEqual([expect.closeTo(0.1, 6), expect.closeTo(0.1, 6), null]);

    const FILTER: BatchFilter = { conf: 0.25, iou: 0.7, maxDet: 300, o2o: false }, KEY = batchPredKey('m_shapes_s', 'server');
    const predOf = (boxes: Prediction['boxes']) => makePred(boxes, { model_id: 'm_shapes_s', image: { width: 640, height: 480 }, device: 'cpu' });
    const doneItem = (id: string, name: string, boxes: Prediction['boxes']): BatchItem => makeBatchItem({ id, name, width: 640, height: 480, status: 'done', predKey: KEY, pred: predOf(boxes) });
    const items = [doneItem('b1', '=evil.png', [makeBox(0, 'circle', 0.91, 10, 20, 110, 120), makeBox(1, 'square', 0.55, 150, 40, 250, 140)]), doneItem('b2', 'empty.png', []), makeBatchItem({ id: 'b3', name: 'broken.png', status: 'error', error: 'HTTP 500' })];
    expect([filterBatchBoxes(items[0]!.pred, FILTER, new Set([1])).length, summarizeBatch(items, FILTER, new Set()), batchQaCounts(items, FILTER, new Set(), ['circle', 'square']).empty, filterBatchItems(items, { kind: 'empty' }, FILTER, new Set()).map((x) => x.index), matchesBatchQaFilter(items[2]!, { kind: 'empty' }, FILTER, new Set())]).toEqual([
      1, { total: 3, done: 2, running: 0, failed: 1, pending: 1, totalDetections: 2, truncated: 0 }, 1, [1], false,
    ]);
    const rows = buildBatchCsvRows({ items, filter: FILTER, hidden: new Set([1]) });
    expect([toCsv(BATCH_CSV_HEADERS, rows).includes("'=evil.png"), toCsv(BATCH_SUMMARY_CSV_HEADERS, buildBatchSummaryCsvRows({ items, filter: FILTER, hidden: new Set() })).includes("'=evil.png"), buildBatchJson({ items, modelId: 'm_shapes_s', modelName: 's', runOn: 'server', filter: FILTER, hidden: new Set(), classes: ['circle', 'square'] }).summary.completed_images]).toEqual([true, true, 2]);
    const dl = mockDownloads('blob:exp-'), base = { items, modelId: 'm_shapes_s', modelName: 's', runOn: 'server' as const, filter: FILTER, hidden: new Set<number>(), classes: ['circle', 'square'] };
    expect([exportBatchJson(base), exportBatchCsv(base), exportBatchSummaryCsv(base), dl.clickSpy.mock.calls.length]).toEqual([true, true, true, 3]);
    revokePendingBlobUrls();
  });
});
