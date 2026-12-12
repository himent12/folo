// @vitest-environment happy-dom
// Consolidated pure & DOM helper unit tests: intake, viewState, predict/session/json/catalog/notice, compare, and export.
import { createRoot, flush as flushSync, signal } from 'fw';
import { afterEach, describe, expect, it, vi } from 'vitest';
import { hub } from '$lib/api/index';
import type { Dataset, DatasetImage, Model } from '$lib/api/types';
import { pendingBlobRevokeCount, revokePendingBlobUrls } from '$lib/tableExport';
import { toast } from '$lib/ui/toast';
import { compareBadgeText, drawAnnotations, exportComparePng, exportDetectionsJson, exportFilename, visibleTruthBoxes } from './export';
import { jsonLines, jsonText, jsonTokens } from './JsonView';
import {
  areDefaultThresholds, classCounts, confidenceSummary, detectionIndex, deviceLabel, droppedImages, focusNotice,
  followVanished, holdNoticeFocus, missing, nextRowIndex, predictionJson, serverReads, smallerModelOf, sourceDims,
  sourceFullName, sourceShortName, takeImage, vanished, visibleClasses, visibleRows, whereLabel,
} from './playgroundState';
import { buildWasmDetectOptions, DEFAULTS, hasFoloQuantMetadata, looksLikeFolo } from './predict';
import { fromUrl, playgroundPath, session, type Session } from './session';
import { cleanupPlayground, clearToasts, makeBox, makeFileSource, makeModel, makePred, mockCanvas2d, mockDownloads, onTestCleanup, sleep } from './testHelpers';
import { comparePredictionJson, formatCompareTimingMeta, formatLatencyComparison, formatSignedDelta, pickDefaultModelB, summarizeComparison } from './useCompare';
import { createZoomState, fittedImageRect, panToPx, pxToNormPan, splitGeometry, visibleLabelSlice } from './ZoomStage';

afterEach(() => { cleanupPlayground(); document.body.innerHTML = ''; });

const bytes = (...b: number[]) => new Uint8Array(b);
const GIF = bytes(0x47, 0x49, 0x46, 0x38, 0x39, 0x61, 0, 0, 0, 0, 0, 0);
const PNG = bytes(0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a, 0, 0, 0, 0);

function safetensors(header: string, data = 8, claim?: number): Blob {
  const json = new TextEncoder().encode(header), len = new DataView(new ArrayBuffer(8));
  len.setBigUint64(0, BigInt(claim ?? json.length), true);
  return new Blob([len.buffer, json, new Uint8Array(data)]);
}

describe('intake: serverReads, takeImage, droppedImages', () => {
  const bitmap = { width: 4, height: 3, close: () => {} };

  it('detects supported image magic bytes, converts GIF to PNG, reports damaged/non-image files, and filters drops', async () => {
    for (const [b, ok] of [
      [bytes(0xff, 0xd8, 0xff, 0xe0), true], [PNG, true], [bytes(0x42, 0x4d, 0, 0), true],
      [bytes(0x52, 0x49, 0x46, 0x46, 0, 0, 0, 0, 0x57, 0x45, 0x42, 0x50), true],
      [GIF, false], [bytes(0x52, 0x49, 0x46, 0x46, 0, 0, 0, 0, 0x57, 0x41, 0x56, 0x45), false],
    ] as const) expect(serverReads(b)).toBe(ok);

    vi.stubGlobal('createImageBitmap', async () => bitmap);
    const png = new Blob([PNG], { type: 'image/png' });
    vi.spyOn(HTMLCanvasElement.prototype, 'getContext').mockReturnValue({ drawImage: () => {} } as never);
    vi.spyOn(HTMLCanvasElement.prototype, 'toBlob').mockImplementation((cb) => cb(png));
    expect(await takeImage(new Blob([GIF], { type: 'image/gif' }), 'anim.gif')).toMatchObject({ file: png, name: 'anim.gif', width: 4, height: 3, converted: true });
    expect(await takeImage(png, 'a.png')).toMatchObject({ file: png, converted: false });

    vi.stubGlobal('createImageBitmap', async () => { throw new Error('nope'); });
    expect(await takeImage(new Blob(['text'], { type: 'image/jpeg' }), 'fake.jpg')).toEqual({ error: 'fake.jpg could not be opened as an image. Use a JPEG, PNG, BMP or WebP file.' });
    expect(await takeImage(new Blob(['text'], { type: 'text/plain' }), 'notes.txt')).toEqual({ error: 'notes.txt is not an image. Use a JPEG, PNG, BMP or WebP file.' });
    const cut = new Blob([bytes(0xff, 0xd8, 0xff, 0xe0, 0, 0x10, 0x4a, 0x46)], { type: 'image/jpeg' });
    expect(await takeImage(cut, 'truncated-half.jpg')).toEqual({ error: 'truncated-half.jpg could not be decoded: the file may be truncated or damaged.' });

    const f = (name: string, type: string) => new File(['x'], name, { type });
    expect(droppedImages([f('a.txt', 'text/plain'), f('b.jpg', 'image/jpeg'), f('c.png', 'image/png')]).map((x) => x.name)).toEqual(['b.jpg', 'c.png']);
    expect(droppedImages([f('a.txt', 'text/plain'), f('b.txt', 'text/plain')]).map((x) => x.name)).toEqual(['a.txt']);
    expect(droppedImages(undefined)).toEqual([]);
  });
});

describe('viewState, folo headers, session URLs, json, catalog, and notice focus', () => {
  const samplePred = makePred([makeBox(1, 'square', 0.9, 0, 0, 10, 10), makeBox(0, 'circle', 0.8, 20, 20, 40, 40), makeBox(1, 'square', 0.7, 50, 50, 70, 70)]);

  it('derives smaller models, labels, dims, visibility, keyboard nav, JSON filters, and confidence summaries', () => {
    const small = makeModel('m_n', 'folo-n', ['a', 'b']), other = makeModel('m_n_other', 'folo-n', ['a', 'c']), medium = makeModel('m_m', 'folo-m', ['a', 'b']);
    expect([smallerModelOf(medium, [other, small, medium]), smallerModelOf(small, [small, medium]), smallerModelOf(null, [small])]).toEqual([small, null, null]);

    expect([whereLabel(null), whereLabel(samplePred), whereLabel({ ...samplePred, backend: 'webgpu' })]).toEqual(['server', 'server', 'browser · WebGPU']);
    expect([deviceLabel(samplePred, null), deviceLabel({ ...samplePred, backend: 'webgpu' }, 'RTX 4080'), deviceLabel({ ...samplePred, backend: 'cpu' }, 'ignored')]).toEqual(['gpu:0', 'WebGPU · RTX 4080', 'CPU']);

    const src = makeFileSource('photo.jpg', { width: 320, height: 240 });
    expect([sourceDims(null, src), sourceDims(samplePred, src), sourceFullName(src), sourceShortName(src)]).toEqual([{ width: 320, height: 240 }, { width: 640, height: 480 }, 'photo.jpg', 'photo.jpg']);

    const hidden = new Set([0]);
    expect(visibleClasses(['circle', 'square'], new Set())).toBeNull();
    expect([...(visibleClasses(['circle', 'square'], hidden) ?? [])]).toEqual([1]);
    expect(visibleRows(samplePred.boxes, hidden).map((r) => r.i)).toEqual([0, 2]);
    expect(classCounts(samplePred.boxes)).toEqual([[1, 2], [0, 1]]);
    expect([detectionIndex(samplePred.boxes[1]!, samplePred.boxes, hidden), detectionIndex(samplePred.boxes[2]!, samplePred.boxes, hidden)]).toEqual([null, 2]);
    for (const [k, i, len, out] of [['ArrowDown', 0, 3, 1], ['ArrowDown', 2, 3, 2], ['ArrowUp', 0, 3, 0], ['Home', 2, 3, 0], ['End', 0, 3, 2], ['Enter', 1, 3, null], ['ArrowDown', 0, 0, null]] as const) {
      expect(nextRowIndex(k, i, len)).toBe(out);
    }

    expect([areDefaultThresholds(DEFAULTS.conf, 0.3, DEFAULTS.maxDet, true), areDefaultThresholds(DEFAULTS.conf, 0.3, DEFAULTS.maxDet, false), areDefaultThresholds(0.5, DEFAULTS.iou, DEFAULTS.maxDet, true)]).toEqual([true, false, false]);
    const o2oJson = predictionJson(samplePred, true, samplePred.boxes, { conf: 0.25, iou: 0.7, maxDet: 300, o2o: true });
    expect(o2oJson?.filter).toEqual({ conf: 0.25, max_det: 300 });
    expect('iou' in (o2oJson?.filter ?? {})).toBe(false);
    expect(predictionJson(samplePred, true, samplePred.boxes, { conf: 0.25, iou: 0.7, maxDet: 300, o2o: false })?.filter).toEqual({ conf: 0.25, iou: 0.7, max_det: 300 });
    const filtered = predictionJson(samplePred, true, samplePred.boxes.filter((b) => b.class !== 0), { conf: 0.25, iou: 0.7, maxDet: 300, o2o: false, hiddenClasses: ['circle'] });
    expect([filtered?.filter, filtered?.boxes.map((b) => b.name)]).toEqual([{ conf: 0.25, iou: 0.7, max_det: 300, hidden_classes: ['circle'] }, ['square', 'square']]);
    expect('hidden_classes' in (predictionJson(samplePred, true, samplePred.boxes, { conf: 0.25, iou: 0.7, maxDet: 300, o2o: false, hiddenClasses: [] })?.filter ?? {})).toBe(false);

    expect(confidenceSummary([])).toBeNull();
    expect(confidenceSummary([{ b: { score: 0.92 } }, { b: { score: 0.61 } }, { b: { score: 0.33 } }])).toEqual({ count: 3, min: 0.33, median: 0.61, max: 0.92, mean: (0.92 + 0.61 + 0.33) / 3, high: 1, mid: 1, low: 1 });
    const even = confidenceSummary([{ b: { score: 0.5 } }, { b: { score: 0.75 } }, { b: { score: 0.9 } }, { b: { score: 0.49 } }]);
    expect(even).toMatchObject({ count: 4, min: 0.49, max: 0.9, high: 2, mid: 1, low: 1 });
    expect(even?.median).toBeCloseTo(0.625);
  });

  it('validates safetensors headers, scopes session, round-trips URLs & JSON tokens, announces vanished models, and holds notice focus', async () => {
    expect(await looksLikeFolo(safetensors('{"__metadata__":{"folo.arch":"folo-n"}}'))).toBe(true);
    const unreadable = { size: 16, slice: () => ({ arrayBuffer: () => Promise.reject(new Error('unreadable')) }) } as unknown as Blob;
    for (const bad of [new Blob([bytes(0xff, 0xd8, 0xff, 0xe0, 0, 0x10, 0x4a, 0x46, 0x49, 0x46, 0, 1)]), safetensors('{"a":1}', 0, 4096), safetensors('["a"]'), new Blob(['tiny']), unreadable]) {
      expect(await looksLikeFolo(bad)).toBe(false);
    }
    expect(await hasFoloQuantMetadata(safetensors('{"__metadata__":{"folo.arch":"folo2-n","folo.quant":"{\\"version\\":1}"}}'))).toBe(true);
    expect([await hasFoloQuantMetadata(safetensors('{"__metadata__":{"folo.arch":"folo2-n"}}')), await hasFoloQuantMetadata(new Blob(['tiny']))]).toEqual([false, false]);
    expect(buildWasmDetectOptions({ conf: 0.01, iou: 1, maxDet: 1000 })).toEqual({ conf: 0.01, iou: 1, maxDet: 1000 });
    expect(buildWasmDetectOptions({ conf: 0.01, iou: 1, maxDet: 1000, perClassConf: { 0: 0.4, 2: 0.75 } })).toEqual({ conf: 0.01, iou: 1, maxDet: 1000, perClassConf: { 0: 0.4, 2: 0.75 }, confInclusive: true });

    const s = { source: null, pred: null, runOn: 'server', conf: 0.4, iou: 0.7, maxDet: 300, labels: true, scores: true, truth: false, hidden: [] } satisfies Session;
    hub.mode = 'live'; session.set(s); expect(session.get()).toBe(s);
    hub.mode = 'mock'; expect(session.get()).toBeNull();
    hub.mode = 'live'; expect(session.get()).toBe(s);

    const ds = { id: 'ds_1', name: 'shapes' } as Dataset, img = { id: 'im 7', file: 'a.jpg', split: 'val' } as DatasetImage;
    const path = playgroundPath({ model: 'm_a', source: { kind: 'dataset', ds, img, at: 12 }, conf: 0.5, iou: 0.7, maxDet: 300 });
    expect(path).toBe('/playground?model=m_a&dataset=ds_1&image=im+7&split=val&at=12&conf=0.5');
    expect(fromUrl(new URLSearchParams(path.split('?')[1]))).toEqual({ model: 'm_a', image: { dataset: 'ds_1', image: 'im 7', split: 'val', at: 12 }, conf: 0.5, iou: null, maxDet: null });
    expect(playgroundPath({ model: null, source: makeFileSource('x.png', { width: 1, height: 1 }), conf: 0.25, iou: 0.7, maxDet: 300 })).toBe('/playground');
    expect(fromUrl(new URLSearchParams('conf=2&iou=x&max=0&dataset=ds_1&image=i&split=nope'))).toEqual({ model: null, image: null, conf: null, iou: null, maxDet: null });
    const imageRef = { dataset: 'ds_2', image: 'im 9', split: 'val' as const, at: 4 };
    expect(playgroundPath({ model: 'm_b', source: null, imageRef, conf: 0.25, iou: 0.7, maxDet: 300 })).toBe('/playground?model=m_b&dataset=ds_2&image=im+9&split=val&at=4');
    expect(playgroundPath({ model: 'm_b', source: { kind: 'dataset', ds, img, at: 12 }, imageRef, conf: 0.25, iou: 0.7, maxDet: 300 })).toBe('/playground?model=m_b&dataset=ds_2&image=im+9&split=val&at=4');

    const v = { model_id: 'm_1', image: { width: 640, height: 480 }, boxes: [{ class: 0, name: 'bolt', score: 0.93, x1: 1, y1: 2, x2: 3, y2: 4 }, { class: 1, name: 'nut "m6"', score: 0.5, x1: 5, y1: 6, x2: 7, y2: 8 }], empty: [], ok: true, none: null };
    const text = jsonText(v);
    expect(JSON.parse(text)).toEqual(v);
    expect(text.split('\n')).toContain('  "image": { "width": 640, "height": 480 },');
    expect(text.split('\n').filter((l) => l.includes('"score"'))).toHaveLength(2);
    const t = jsonTokens({ a: 'x', b: 1, c: false });
    expect([t.filter((x) => x.t === 'key').map((x) => x.v), t.find((x) => x.t === 'num')?.v, t.find((x) => x.t === 'lit')?.v]).toEqual([['"a"', '"b"', '"c"'], '1', 'false']);
    const lines = jsonLines(jsonTokens(v));
    expect(lines.map((l) => ' '.repeat(l.indent) + l.tokens.map((x) => x.v).join(''))).toEqual(text.split('\n'));
    expect(lines.find((l) => l.tokens.some((x) => x.v === '"bolt"'))?.indent).toBe(4);
    expect(lines.every((l) => l.tokens.every((x) => !x.v.includes('\n')))).toBe(true);

    const m = (id: string) => ({ id, name: `${id}-best` }) as Model;
    expect([vanished(m('a'), m('b'), [m('b')])?.id, vanished(m('a'), m('b'), [m('a'), m('b')]), vanished(null, m('b'), [m('b')]), vanished(m('a'), null, [])]).toEqual(['a', null, null, null]);
    expect([missing('m_gone', [m('a')]), missing('a', [m('a')]), missing(null, [m('a')]), missing('m_gone', [])]).toEqual(['m_gone', null, null, null]);

    const list1 = signal<Model[]>([m('a'), m('b')]), adopted1: string[] = [];
    const stop1 = createRoot((d) => (followVanished(() => list1.get()[0] ?? null, () => list1.get(), () => null, (id) => adopted1.push(id)), d));
    flushSync(); list1.set([m('b')]); flushSync(); list1.set([m('b'), m('c')]); flushSync();
    expect([adopted1, toast.items.map((x) => x.title)]).toEqual([['b'], ['a-best no longer exists']]);
    stop1();

    clearToasts();
    const list2 = signal<Model[]>([]), wanted = signal<string | null>('m_gone'), adopted2: string[] = [];
    const stop2 = createRoot((d) => (followVanished(() => list2.get().find((x) => x.id === wanted.get()) ?? list2.get()[0] ?? null, () => list2.get(), () => wanted.get(), (id) => (adopted2.push(id), wanted.set(id))), d));
    flushSync(); expect(toast.items).toEqual([]);
    list2.set([m('a'), m('b')]); flushSync(); list2.set([m('a'), m('b'), m('c')]); flushSync();
    expect([adopted2, toast.items.map((x) => [x.title, x.detail])]).toEqual([['a'], [['The linked model was not found', 'It was deleted or the link is wrong. Showing a-best instead.']]]);
    stop2();

    const origScroll = Element.prototype.scrollIntoView;
    onTestCleanup(() => (Element.prototype.scrollIntoView = origScroll));
    const strip = document.body.appendChild(document.createElement('div'));
    strip.innerHTML = '<p class="title">Prediction failed</p><button>Retry</button>';
    const focusSpy = vi.spyOn(HTMLElement.prototype, 'focus'), into = vi.fn();
    Element.prototype.scrollIntoView = into;
    const h = focusNotice(strip);
    expect(h).not.toBeNull();
    expect(document.activeElement).toBe(h);
    expect(h!.tabIndex).toBe(-1);
    expect(focusSpy).toHaveBeenCalledWith({ preventScroll: true });
    expect(into).not.toHaveBeenCalled();
    vi.spyOn(h!, 'getBoundingClientRect').mockReturnValue({ top: window.innerHeight + 40, bottom: window.innerHeight + 60, height: 20 } as DOMRect);
    focusNotice(strip);
    expect(into).toHaveBeenCalledWith({ block: 'nearest' });

    const stopFocus = holdNoticeFocus(strip);
    strip.innerHTML = '<p class="title">Prediction failed</p><button>Retry</button>';
    await sleep(0);
    expect(document.activeElement).toBe(strip.querySelector('.title'));
    const retry = strip.querySelector('button')!;
    retry.focus(); strip.querySelector('.title')!.remove();
    await sleep(0);
    expect(document.activeElement).toBe(retry);
    stopFocus();
  });
});

describe('compare & zoom math', () => {
  const predA = makePred([makeBox(0, 'circle', 0.9), makeBox(1, 'square', 0.8, 60, 60, 120, 120)], { model_id: 'm_a', timing: { preprocess_ms: 2, inference_ms: 18, postprocess_ms: 1, total_ms: 21 } });
  const predB = makePred([makeBox(0, 'circle', 0.95, 12, 12, 52, 52), makeBox(0, 'circle', 0.72, 200, 200, 240, 240), makeBox(2, 'triangle', 0.85, 300, 100, 360, 160)], { model_id: 'm_b', timing: { preprocess_ms: 2, inference_ms: 7.5, postprocess_ms: 0.5, total_ms: 10 } });

  it('picks Model B, summarizes deltas/unavailable sides, formats compare JSON/timing, and maps split/zoom coordinates', () => {
    const a = makeModel('m_a', 'folo-n', ['circle', 'square'], { name: 'shapes-s' });
    const other = makeModel('m_other', 'folo-n', ['person', 'car'], { name: 'coco-n' });
    const same = makeModel('m_b', 'folo-n', ['circle', 'square'], { name: 'shapes-n' });
    expect([pickDefaultModelB(a, [a, other, same]), pickDefaultModelB(a, [a, other]), pickDefaultModelB(a, [a]), pickDefaultModelB(a, [])]).toEqual([same, other, a, null]);

    const sum = summarizeComparison({ boxesA: predA.boxes, boxesB: predB.boxes, predA, predB });
    expect(sum).toMatchObject({ countA: 2, countB: 3, countDelta: 1, latencyA: 21, latencyB: 10, latencyDeltaMs: -11, classDiff: { both: ['circle'], onlyA: ['square'], onlyB: ['triangle'] } });
    expect(sum.speedupRatio).toBeCloseTo(2.1);
    expect(sum.classes).toEqual([
      { name: 'circle', colorClass: 0, countA: 1, countB: 2, delta: 1, presence: 'both' },
      { name: 'square', colorClass: 1, countA: 1, countB: 0, delta: -1, presence: 'only-a' },
      { name: 'triangle', colorClass: 2, countA: 0, countB: 1, delta: 1, presence: 'only-b' },
    ]);

    const payload = comparePredictionJson({ view: 'split', predA, predB, hasResultA: true, hasResultB: true, boxesA: predA.boxes, boxesB: predB.boxes, modelAName: 'shapes-s', modelBName: 'shapes-n', runOnA: 'server', runOnB: 'cpu', o2oA: true, o2oB: false, filter: { conf: 0.3, iou: 0.65, maxDet: 100 }, summary: sum });
    expect(payload).toMatchObject({ mode: 'compare', view: 'split', filter: { conf: 0.3, iou: 0.65, max_det: 100 }, comparison: { count_delta: 1, class_diff: { both: ['circle'], only_a: ['square'], only_b: ['triangle'] } }, a: { model_name: 'shapes-s', run_on: 'server' }, b: { model_name: 'shapes-n', run_on: 'cpu', filter: { conf: 0.3, iou: 0.65, max_det: 100 } } });
    expect('iou' in (payload?.a?.filter ?? {})).toBe(false);

    expect([3, -2, 0, null].map(formatSignedDelta)).toEqual(['+3', '-2', '0', '—']);
    expect(formatLatencyComparison({ latencyA: 20, latencyB: 10, latencyDeltaMs: -10, speedupRatio: 2 })).toContain('B 2.0× faster');
    expect(formatLatencyComparison({ latencyA: 10, latencyB: 25, latencyDeltaMs: 15, speedupRatio: 0.4 })).toContain('A 2.5× faster');
    expect([formatLatencyComparison({ latencyA: 10, latencyB: 10.01, latencyDeltaMs: 0.01, speedupRatio: 0.999 }), formatLatencyComparison({ latencyA: null, latencyB: 10, latencyDeltaMs: null, speedupRatio: null })]).toEqual(['Same latency', '—']);
    expect([formatCompareTimingMeta(null, null), formatCompareTimingMeta(predA, null), formatCompareTimingMeta(null, predB), formatCompareTimingMeta(predA, predB)]).toEqual([null, 'A 21.0 ms', 'B 10.0 ms', 'A 21.0 ms · B 10.0 ms']);

    const unavail = summarizeComparison({ boxesA: predA.boxes, boxesB: [], predA, predB: null });
    expect(unavail).toMatchObject({ countA: 2, countB: null, countDelta: null, classDiff: null });
    const unavailPayload = comparePredictionJson({ view: 'side-by-side', predA, predB: null, hasResultA: true, hasResultB: false, boxesA: predA.boxes, boxesB: [], modelAName: 'shapes-s', modelBName: 'shapes-n', runOnA: 'server', runOnB: 'server', o2oA: false, o2oB: false, filter: { conf: 0.25, iou: 0.7, maxDet: 300 }, summary: unavail });
    expect([unavailPayload?.a !== null, unavailPayload?.b, unavailPayload?.comparison]).toEqual([true, null, expect.objectContaining({ count_a: 2, count_b: null, count_delta: null, class_diff: null })]);

    const zoom = createZoomState();
    zoom.viewportW.set(400); zoom.viewportH.set(400);
    expect(visibleLabelSlice(zoom, 640, 640)).toBeUndefined();
    zoom.z.set(2);
    expect(visibleLabelSlice(zoom, 640, 640)).toEqual([25, 75, 25, 75]);
    zoom.ny.set(-0.5);
    expect(visibleLabelSlice(zoom, 640, 640, [25, 50])).toEqual([25, 50, 50, 100]);
    expect(visibleLabelSlice(zoom, 640, 320)).toEqual([25, 75, 25, 100]);
    const portrait = { viewportW: 1000, viewportH: 400, imgW: 200, imgH: 400, z: 1, nx: 0 };
    for (const [splitPct, expected] of [[0, 40], [10, 42], [50, 50], [100, 60]] as const) {
      const split = splitGeometry({ ...portrait, splitPct });
      expect(split.divider).toBeCloseTo(expected);
      expect(split.imagePct).toBeCloseTo(splitPct);
    }
    const crop = splitGeometry({ ...portrait, imgW: 1000, z: 2, nx: 0.2, splitPct: 10 });
    expect(crop.divider).toBeCloseTo(10);
    expect(crop.imagePct).toBeCloseTo(20);
    expect(crop.start).toBeCloseTo(15);
    expect(crop.end).toBeCloseTo(65);
    expect(panToPx(4, 200, 1000, 4)).toBe(300);
    const sideRect = fittedImageRect(400, 400, 1200, 400), splitRect = fittedImageRect(800, 400, 1200, 400), z = 2;
    expect(panToPx(pxToNormPan(-0.15 * sideRect.rw * z, sideRect.rw, 400, z), splitRect.rw, 800, z) / (splitRect.rw * z)).toBeCloseTo(-0.15);
    expect(panToPx(pxToNormPan(0.2 * sideRect.rh * z, sideRect.rh, 400, z), splitRect.rh, 400, z) / (splitRect.rh * z)).toBeCloseTo(0.2);
  });
});

describe('export: filenames, annotations, JSON & side-by-side PNG downloads', () => {
  it('formats filenames/captions, filters truth boxes, draws annotations, and downloads JSON & side-by-side PNG', async () => {
    expect([exportFilename('Sample Image (01) vs Model B', 'png'), exportFilename('Sample Image (01)', 'json'), exportFilename('   ', 'png')]).toEqual(['sample-image-01-vs-model-b.png', 'sample-image-01.json', 'export.png']);
    expect([compareBadgeText('A', 'shapes-s', 1, 14.2), compareBadgeText('B', 'shapes-n', 4, null), compareBadgeText('B', 'shapes-n', null, null)]).toEqual(['A · shapes-s · 1 det · 14.2 ms', 'B · shapes-n · 4 dets', 'B · shapes-n · unavailable']);

    const truth = [{ class: 0, x1: 0, y1: 0, x2: 10, y2: 10 }, { class: 1, x1: 20, y1: 20, x2: 30, y2: 30 }, { class: 2, x1: 40, y1: 40, x2: 50, y2: 50 }];
    expect([visibleTruthBoxes(truth, null), visibleTruthBoxes(truth, new Set([1, 2])), visibleTruthBoxes(truth, new Set([0, 1]))].map((l) => l.map((b) => b.class))).toEqual([[0, 1, 2], [1, 2], [0, 1]]);

    const { ctx, calls } = mockCanvas2d({ stubPrototype: false });
    drawAnnotations(ctx, { boxes: [{ class: 0, x1: 20, y1: 40, x2: 120, y2: 140, score: 0.91 }, { class: 1, x1: 200, y1: 80, x2: 300, y2: 180, score: 0.77 }], truth: [{ class: 0, x1: 18, y1: 38, x2: 118, y2: 138 }], classes: ['circle', 'square'], labels: true, scores: true }, { ox: 0, oy: 0, width: 640, height: 480 });
    expect(calls).toContain('setLineDash');
    expect(calls.filter((c) => c === 'strokeRect')).toHaveLength(5);
    expect(calls).toContain('fillText:circle 0.91');
    expect(calls).toContain('fillText:square 0.77');

    const dl = mockDownloads('blob:mock-json-');
    expect(exportDetectionsJson('frame-01-shapes-s', { model_id: 'm_1', boxes: [] })).toBe(true);
    expect([dl.createUrl.mock.calls.length, dl.clickSpy.mock.calls.length, pendingBlobRevokeCount()]).toEqual([1, 1, 1]);
    revokePendingBlobUrls();
    expect([pendingBlobRevokeCount(), dl.revokeUrl.mock.calls[0]?.[0]]).toEqual([0, 'blob:mock-json-1']);

    let canvasW = 0, canvasH = 0;
    const { ctx: c2, texts, drawImageCalls } = mockCanvas2d({ stubPrototype: false });
    const origCreate = document.createElement.bind(document);
    vi.spyOn(document, 'createElement').mockImplementation(((tag: string) => {
      const el = origCreate(tag);
      if (tag === 'canvas') {
        const c = el as HTMLCanvasElement;
        vi.spyOn(c, 'getContext').mockReturnValue(c2);
        vi.spyOn(c, 'toBlob').mockImplementation((cb) => { canvasW = c.width; canvasH = c.height; cb(new Blob(['png-bytes'], { type: 'image/png' })); });
      }
      return el;
    }) as typeof document.createElement);
    vi.stubGlobal('createImageBitmap', vi.fn(async () => ({ width: 320, height: 240, close: vi.fn() })));

    const ok = await exportComparePng({
      source: makeFileSource('frame.png', { file: new File(['x'], 'frame.png', { type: 'image/png' }), width: 320, height: 240 }),
      src: null, width: 320, height: 240, view: 'side-by-side', splitPct: 50,
      layerA: { boxes: [{ class: 0, x1: 10, y1: 10, x2: 50, y2: 50, score: 0.9 }], classes: ['circle'], labels: true, scores: true, caption: compareBadgeText('A', 'shapes-s', 1, 12) },
      layerB: { boxes: [], classes: ['circle'], labels: true, scores: true, caption: compareBadgeText('B', 'shapes-n', null, null) },
      filenameBase: 'frame-shapes-s-vs-shapes-n',
    });
    expect([ok, canvasW, canvasH, drawImageCalls]).toEqual([true, 644, 272, [[0, 32, 320, 240], [324, 32, 320, 240]]]);
    expect(texts).toContain('A · shapes-s · 1 det · 12.0 ms');
    expect(texts).toContain('B · shapes-n · unavailable');
    expect(pendingBlobRevokeCount()).toBe(1);
    revokePendingBlobUrls();
    expect(pendingBlobRevokeCount()).toBe(0);
  });
});
