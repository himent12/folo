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
const GIF = bytes(0x47, 0x49, 0x46, 0x38, 0x39, 0x61, 0, 0, 0, 0, 0, 0);
const PNG = bytes(0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a, 0, 0, 0, 0);
const concat = (...parts: Uint8Array[]): Uint8Array<ArrayBuffer> => {
  const out = new Uint8Array(new ArrayBuffer(parts.reduce((n, p) => n + p.length, 0)));
  let off = 0;
  for (const p of parts) { out.set(p, off); off += p.length; }
  return out;
};
const ebmlVint = (n: number | null) => n === null ? new Uint8Array([0xff]) : n < 0x7f ? new Uint8Array([0x80 | n]) : n < 0x3fff ? new Uint8Array([0x40 | (n >> 8), n & 0xff]) : new Uint8Array([0x20 | (n >> 16), (n >> 8) & 0xff, n & 0xff]);
const ebmlUint = (v: number, len = 4) => Uint8Array.from({ length: len }, (_, i) => Math.floor(v / 256 ** (len - 1 - i)) & 0xff);
const ebmlId = (id: number) => { const out: number[] = []; for (let v = id; v > 0; v = Math.floor(v / 256)) out.unshift(v & 0xff); return new Uint8Array(out); };
const ebmlElem = (id: number, body: Uint8Array, unknown = false) => concat(ebmlId(id), ebmlVint(unknown ? null : body.length), body);
const simpleBlock = (track: number, relTs: number) => ebmlElem(0xa3, new Uint8Array([0x80 | track, (relTs >> 8) & 0xff, relTs & 0xff, 0x80, 0x00]));
const u32 = (n: number) => new Uint8Array([(n >>> 24) & 0xff, (n >>> 16) & 0xff, (n >>> 8) & 0xff, n & 0xff]);
const fourcc = (s: string) => new Uint8Array([...s].map((c) => c.charCodeAt(0)));
const mp4Box = (type: string, body: Uint8Array) => concat(u32(body.length + 8), fourcc(type), body);

function safetensors(header: string, data = 8, claim?: number): Blob {
  const json = new TextEncoder().encode(header), len = new DataView(new ArrayBuffer(8));
  len.setBigUint64(0, BigInt(claim ?? json.length), true);
  return new Blob([len.buffer, json, new Uint8Array(data)]);
}

function makeWebm(opts: { defaultDurationNs?: number; blocks?: { track: number; relTs: number }[]; unknownSegmentSize?: boolean; extraClusters?: Uint8Array[] }): Uint8Array {
  const ebml = ebmlElem(0x1a45dfa3, ebmlElem(0x4286, new Uint8Array([1]))), info = ebmlElem(0x1549a966, ebmlElem(0x2ad7b1, ebmlUint(1_000_000, 4)));
  const videoParts = [ebmlElem(0xd7, new Uint8Array([1])), ebmlElem(0x83, new Uint8Array([1])), ...(opts.defaultDurationNs !== undefined ? [ebmlElem(0x23e383, ebmlUint(opts.defaultDurationNs, 4))] : [])];
  const tracks = ebmlElem(0x1654ae6b, concat(ebmlElem(0xae, concat(ebmlElem(0xd7, new Uint8Array([2])), ebmlElem(0x83, new Uint8Array([2])))), ebmlElem(0xae, concat(...videoParts))));
  const clusters = opts.extraClusters ?? [ebmlElem(0x1f43b675, concat(ebmlElem(0xe7, ebmlUint(0, 2)), ...(opts.blocks ?? []).map((b) => simpleBlock(b.track, b.relTs))))];
  return concat(ebml, ebmlElem(0x18538067, concat(info, tracks, ...clusters), opts.unknownSegmentSize));
}

function makeMp4(opts: { timescale: number; stts: [number, number][]; trailingMoov?: boolean; mdhdV1?: boolean }): Uint8Array<ArrayBuffer> {
  const ftyp = mp4Box('ftyp', fourcc('isom0000')), hdlr = (tag: string) => mp4Box('hdlr', concat(new Uint8Array(8), fourcc(tag), new Uint8Array(12)));
  const mdhd = mp4Box('mdhd', opts.mdhdV1 ? concat(new Uint8Array([1, 0, 0, 0]), new Uint8Array(16), u32(opts.timescale), new Uint8Array(8)) : concat(new Uint8Array(12), u32(opts.timescale), new Uint8Array(4)));
  const minf = mp4Box('minf', mp4Box('stbl', mp4Box('stts', concat(new Uint8Array(4), u32(opts.stts.length), ...opts.stts.map(([c, d]) => concat(u32(c), u32(d)))))));
  const moov = mp4Box('moov', concat(mp4Box('trak', mp4Box('mdia', concat(hdlr('soun'), mdhd, minf))), mp4Box('trak', mp4Box('mdia', concat(hdlr('vide'), mdhd, minf)))));
  return opts.trailingMoov ? concat(ftyp, mp4Box('mdat', new Uint8Array(600 * 1024)), moov) : concat(ftyp, moov);
}

describe('intake, viewState, folo headers, session URLs, json, catalog, and notice focus', () => {
  const samplePred = makePred([makeBox(1, 'square', 0.9, 0, 0, 10, 10), makeBox(0, 'circle', 0.8, 20, 20, 40, 40), makeBox(1, 'square', 0.7, 50, 50, 70, 70)]);

  it('detects supported image magic bytes, converts GIF to PNG, reports damaged/non-image files, and filters drops', async () => {
    for (const [b, ok] of [
      [bytes(0xff, 0xd8, 0xff, 0xe0), true], [PNG, true], [bytes(0x42, 0x4d, 0, 0), true],
      [bytes(0x52, 0x49, 0x46, 0x46, 0, 0, 0, 0, 0x57, 0x45, 0x42, 0x50), true],
      [GIF, false], [bytes(0x52, 0x49, 0x46, 0x46, 0, 0, 0, 0, 0x57, 0x41, 0x56, 0x45), false],
    ] as const) expect(serverReads(b)).toBe(ok);

    vi.stubGlobal('createImageBitmap', async () => ({ width: 4, height: 3, close: () => {} }));
    const png = new Blob([PNG], { type: 'image/png' });
    vi.spyOn(HTMLCanvasElement.prototype, 'getContext').mockReturnValue({ drawImage: () => {} } as never);
    vi.spyOn(HTMLCanvasElement.prototype, 'toBlob').mockImplementation((cb) => cb(png));
    expect(await takeImage(new Blob([GIF], { type: 'image/gif' }), 'anim.gif')).toMatchObject({ file: png, name: 'anim.gif', width: 4, height: 3, converted: true });
    expect(await takeImage(png, 'a.png')).toMatchObject({ file: png, converted: false });

    vi.stubGlobal('createImageBitmap', async () => { throw new Error('nope'); });
    expect(await takeImage(new Blob(['text'], { type: 'image/jpeg' }), 'fake.jpg')).toEqual({ error: 'fake.jpg could not be opened as an image. Use a JPEG, PNG, BMP or WebP file.' });
    expect(await takeImage(new Blob(['text'], { type: 'text/plain' }), 'notes.txt')).toEqual({ error: 'notes.txt is not an image. Use a JPEG, PNG, BMP or WebP file.' });
    expect(await takeImage(new Blob([bytes(0xff, 0xd8, 0xff, 0xe0, 0, 0x10, 0x4a, 0x46)], { type: 'image/jpeg' }), 'truncated-half.jpg')).toEqual({ error: 'truncated-half.jpg could not be decoded: the file may be truncated or damaged.' });

    const f = (name: string, type: string) => new File(['x'], name, { type });
    expect(droppedImages([f('a.txt', 'text/plain'), f('b.jpg', 'image/jpeg'), f('c.png', 'image/png')]).map((x) => x.name)).toEqual(['b.jpg', 'c.png']);
    expect(droppedImages([f('a.txt', 'text/plain'), f('b.txt', 'text/plain')]).map((x) => x.name)).toEqual(['a.txt']);
    expect(droppedImages(undefined)).toEqual([]);
  });

  it('derives smaller models, labels, dims, visibility, keyboard nav, JSON filters, and confidence summaries', () => {
    const small = makeModel('m_n', 'folo-n', ['a', 'b']), other = makeModel('m_n_other', 'folo-n', ['a', 'c']), medium = makeModel('m_m', 'folo-m', ['a', 'b']);
    expect([smallerModelOf(medium, [other, small, medium]), smallerModelOf(small, [small, medium]), smallerModelOf(null, [small])]).toEqual([small, null, null]);
    expect([whereLabel(null), whereLabel(samplePred), whereLabel({ ...samplePred, backend: 'webgpu' })]).toEqual(['server', 'server', 'browser · WebGPU']);
    expect([deviceLabel(samplePred, null), deviceLabel({ ...samplePred, backend: 'webgpu' }, 'RTX 4080'), deviceLabel({ ...samplePred, backend: 'cpu' }, 'ignored')]).toEqual(['gpu:0', 'WebGPU · RTX 4080', 'CPU']);

    const src = makeFileSource('photo.jpg', { width: 320, height: 240 }), hidden = new Set([0]);
    expect([sourceDims(null, src), sourceDims(samplePred, src), sourceFullName(src), sourceShortName(src)]).toEqual([{ width: 320, height: 240 }, { width: 640, height: 480 }, 'photo.jpg', 'photo.jpg']);
    expect([visibleClasses(['circle', 'square'], new Set()), [...(visibleClasses(['circle', 'square'], hidden) ?? [])], visibleRows(samplePred.boxes, hidden).map((r) => r.i), classCounts(samplePred.boxes)]).toEqual([null, [1], [0, 2], [[1, 2], [0, 1]]]);
    expect([detectionIndex(samplePred.boxes[1]!, samplePred.boxes, hidden), detectionIndex(samplePred.boxes[2]!, samplePred.boxes, hidden)]).toEqual([null, 2]);
    for (const [k, i, len, out] of [['ArrowDown', 0, 3, 1], ['ArrowDown', 2, 3, 2], ['ArrowUp', 0, 3, 0], ['Home', 2, 3, 0], ['End', 0, 3, 2], ['Enter', 1, 3, null], ['ArrowDown', 0, 0, null]] as const) expect(nextRowIndex(k, i, len)).toBe(out);

    expect([
      areDefaultThresholds(DEFAULTS.conf, 0.3, DEFAULTS.maxDet, true),
      areDefaultThresholds(DEFAULTS.conf, 0.3, DEFAULTS.maxDet, false),
      areDefaultThresholds(0.5, DEFAULTS.iou, DEFAULTS.maxDet, true),
      areDefaultThresholds(DEFAULTS.conf, DEFAULTS.iou, DEFAULTS.maxDet, false, {}, true),
      areDefaultThresholds(DEFAULTS.conf, 0.5, DEFAULTS.maxDet, true, {}, true),
      areDefaultThresholds(DEFAULTS.conf, DEFAULTS.iou, DEFAULTS.maxDet, true, {}, true),
    ]).toEqual([true, false, false, false, true, true]);
    const o2oJson = predictionJson(samplePred, true, samplePred.boxes, { conf: 0.25, iou: 0.7, maxDet: 300, o2o: true });
    expect([o2oJson?.filter, 'iou' in (o2oJson?.filter ?? {})]).toEqual([{ conf: 0.25, max_det: 300 }, false]);
    expect(predictionJson(samplePred, true, samplePred.boxes, { conf: 0.25, iou: 0.7, maxDet: 300, o2o: false })?.filter).toEqual({ conf: 0.25, iou: 0.7, max_det: 300 });
    const filtered = predictionJson(samplePred, true, samplePred.boxes.filter((b) => b.class !== 0), { conf: 0.25, iou: 0.7, maxDet: 300, o2o: false, hiddenClasses: ['circle'] });
    expect([filtered?.filter, filtered?.boxes.map((b) => b.name), 'hidden_classes' in (predictionJson(samplePred, true, samplePred.boxes, { conf: 0.25, iou: 0.7, maxDet: 300, o2o: false, hiddenClasses: [] })?.filter ?? {})]).toEqual([{ conf: 0.25, iou: 0.7, max_det: 300, hidden_classes: ['circle'] }, ['square', 'square'], false]);

    expect(confidenceSummary([])).toBeNull();
    expect(confidenceSummary([{ b: { score: 0.92 } }, { b: { score: 0.61 } }, { b: { score: 0.33 } }])).toEqual({ count: 3, min: 0.33, median: 0.61, max: 0.92, mean: (0.92 + 0.61 + 0.33) / 3, high: 1, mid: 1, low: 1 });
    const even = confidenceSummary([{ b: { score: 0.5 } }, { b: { score: 0.75 } }, { b: { score: 0.9 } }, { b: { score: 0.49 } }]);
    expect(even).toMatchObject({ count: 4, min: 0.49, max: 0.9, high: 2, mid: 1, low: 1 });
    expect(even?.median).toBeCloseTo(0.625);
  });

  it('validates safetensors headers, scopes session, round-trips URLs & JSON tokens, announces vanished models, and holds notice focus', async () => {
    expect(await looksLikeFolo(safetensors('{"__metadata__":{"folo.arch":"folo-n"}}'))).toBe(true);
    const unreadable = { size: 16, slice: () => ({ arrayBuffer: () => Promise.reject(new Error('unreadable')) }) } as unknown as Blob;
    for (const bad of [new Blob([bytes(0xff, 0xd8, 0xff, 0xe0, 0, 0x10, 0x4a, 0x46, 0x49, 0x46, 0, 1)]), safetensors('{"a":1}', 0, 4096), safetensors('["a"]'), new Blob(['tiny']), unreadable]) expect(await looksLikeFolo(bad)).toBe(false);
    expect(buildWasmDetectOptions({ conf: 0.01, iou: 1, maxDet: 1000 })).toEqual({ conf: 0.01, iou: 1, maxDet: 1000 });
    expect(buildWasmDetectOptions({ conf: 0.01, iou: 1, maxDet: 1000, perClassConf: { 0: 0.4, 2: 0.75 } })).toEqual({ conf: 0.01, iou: 1, maxDet: 1000, perClassConf: { 0: 0.4, 2: 0.75 }, confInclusive: true });

    const s = { source: null, pred: null, runOn: 'server', conf: 0.4, iou: 0.7, maxDet: 300, labels: true, scores: true, truth: false, hidden: [] } satisfies Session;
    hub.mode = 'live'; session.set(s); expect(session.get()).toBe(s);
    hub.mode = 'mock'; expect(session.get()).toBeNull();
    hub.mode = 'live'; expect(session.get()).toBe(s);

    const ds = { id: 'ds_1', name: 'shapes' } as Dataset, img = { id: 'im 7', file: 'a.jpg', split: 'val' } as DatasetImage;
    const path = playgroundPath({ model: 'm_a', source: { kind: 'dataset', ds, img, at: 12 }, conf: 0.5, iou: 0.7, maxDet: 300 });
    expect([path, fromUrl(new URLSearchParams(path.split('?')[1]))]).toEqual(['/playground?model=m_a&dataset=ds_1&image=im+7&split=val&at=12&conf=0.5', { model: 'm_a', image: { dataset: 'ds_1', image: 'im 7', split: 'val', at: 12 }, conf: 0.5, iou: null, maxDet: null }]);
    expect([playgroundPath({ model: null, source: makeFileSource('x.png', { width: 1, height: 1 }), conf: 0.25, iou: 0.7, maxDet: 300 }), fromUrl(new URLSearchParams('conf=2&iou=x&max=0&dataset=ds_1&image=i&split=nope'))]).toEqual(['/playground', { model: null, image: null, conf: null, iou: null, maxDet: null }]);
    const imageRef = { dataset: 'ds_2', image: 'im 9', split: 'val' as const, at: 4 };
    expect([
      playgroundPath({ model: 'm_b', source: null, imageRef, conf: 0.25, iou: 0.7, maxDet: 300 }),
      playgroundPath({ model: 'm_b', source: { kind: 'dataset', ds, img, at: 12 }, imageRef, conf: 0.25, iou: 0.7, maxDet: 300 }),
      playgroundPath({ model: 'm_fast_n', source: null, conf: 0.25, iou: 0.5, iouOverridden: true, o2o: false, maxDet: 300 }),
      playgroundPath({ model: 'm_shapes_s', source: null, conf: 0.25, iou: 0.5, iouOverridden: true, o2o: true, maxDet: 300 }),
    ]).toEqual([
      '/playground?model=m_b&dataset=ds_2&image=im+9&split=val&at=4',
      '/playground?model=m_b&dataset=ds_2&image=im+9&split=val&at=4',
      '/playground?model=m_fast_n&iou=0.5',
      '/playground?model=m_shapes_s',
    ]);

    const v = { model_id: 'm_1', image: { width: 640, height: 480 }, boxes: [{ class: 0, name: 'bolt', score: 0.93, x1: 1, y1: 2, x2: 3, y2: 4 }, { class: 1, name: 'nut "m6"', score: 0.5, x1: 5, y1: 6, x2: 7, y2: 8 }], empty: [], ok: true, none: null };
    const text = jsonText(v);
    expect(JSON.parse(text)).toEqual(v);
    expect(text.split('\n')).toContain('  "image": { "width": 640, "height": 480 },');
    expect(text.split('\n').filter((l) => l.includes('"score"'))).toHaveLength(2);
    const t = jsonTokens({ a: 'x', b: 1, c: false }), lines = jsonLines(jsonTokens(v));
    expect([t.filter((x) => x.t === 'key').map((x) => x.v), t.find((x) => x.t === 'num')?.v, t.find((x) => x.t === 'lit')?.v]).toEqual([['"a"', '"b"', '"c"'], '1', 'false']);
    expect([lines.map((l) => ' '.repeat(l.indent) + l.tokens.map((x) => x.v).join('')), lines.find((l) => l.tokens.some((x) => x.v === '"bolt"'))?.indent, lines.every((l) => l.tokens.every((x) => !x.v.includes('\n')))]).toEqual([text.split('\n'), 4, true]);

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
    expect([h !== null, document.activeElement === h, h!.tabIndex]).toEqual([true, true, -1]);
    expect(focusSpy).toHaveBeenCalledWith({ preventScroll: true });
    expect(into).not.toHaveBeenCalled();
    vi.spyOn(h!, 'getBoundingClientRect').mockReturnValue({ top: window.innerHeight + 40, bottom: window.innerHeight + 60, height: 20 } as DOMRect);
    focusNotice(strip);
    expect(into).toHaveBeenCalledWith({ block: 'nearest' });

    const stopFocus = holdNoticeFocus(strip);
    strip.innerHTML = '<p class="title">Prediction failed</p><button>Retry</button>';
    await sleep(0); expect(document.activeElement).toBe(strip.querySelector('.title'));
    const retry = strip.querySelector('button')!; retry.focus(); strip.querySelector('.title')!.remove();
    await sleep(0); expect(document.activeElement).toBe(retry);
    stopFocus();
  });
});

describe('compare, zoom math, and export', () => {
  const predA = makePred([makeBox(0, 'circle', 0.9), makeBox(1, 'square', 0.8, 60, 60, 120, 120)], { model_id: 'm_a', timing: { preprocess_ms: 2, inference_ms: 18, postprocess_ms: 1, total_ms: 21 } });
  const predB = makePred([makeBox(0, 'circle', 0.95, 12, 12, 52, 52), makeBox(0, 'circle', 0.72, 200, 200, 240, 240), makeBox(2, 'triangle', 0.85, 300, 100, 360, 160)], { model_id: 'm_b', timing: { preprocess_ms: 2, inference_ms: 7.5, postprocess_ms: 0.5, total_ms: 10 } });

  it('picks Model B, summarizes deltas/unavailable sides, formats compare JSON/timing, and maps split/zoom coordinates', () => {
    const a = makeModel('m_a', 'folo-n', ['circle', 'square'], { name: 'shapes-s' }), other = makeModel('m_other', 'folo-n', ['person', 'car'], { name: 'coco-n' }), same = makeModel('m_b', 'folo-n', ['circle', 'square'], { name: 'shapes-n' });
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

    const zoom = createZoomState(); zoom.viewportW.set(400); zoom.viewportH.set(400);
    expect(visibleLabelSlice(zoom, 640, 640)).toBeUndefined();
    zoom.z.set(2); expect(visibleLabelSlice(zoom, 640, 640)).toEqual([25, 75, 25, 75]);
    zoom.ny.set(-0.5); expect([visibleLabelSlice(zoom, 640, 640, [25, 50]), visibleLabelSlice(zoom, 640, 320)]).toEqual([[25, 50, 50, 100], [25, 75, 25, 100]]);
    const portrait = { viewportW: 1000, viewportH: 400, imgW: 200, imgH: 400, z: 1, nx: 0 };
    for (const [splitPct, expected] of [[0, 40], [10, 42], [50, 50], [100, 60]] as const) {
      const split = splitGeometry({ ...portrait, splitPct });
      expect(split.divider).toBeCloseTo(expected); expect(split.imagePct).toBeCloseTo(splitPct);
    }
    const crop = splitGeometry({ ...portrait, imgW: 1000, z: 2, nx: 0.2, splitPct: 10 });
    expect(crop.divider).toBeCloseTo(10); expect(crop.imagePct).toBeCloseTo(20); expect(crop.start).toBeCloseTo(15); expect(crop.end).toBeCloseTo(65);
    expect(panToPx(4, 200, 1000, 4)).toBe(300);
    const sideRect = fittedImageRect(400, 400, 1200, 400), splitRect = fittedImageRect(800, 400, 1200, 400), z = 2;
    expect(panToPx(pxToNormPan(-0.15 * sideRect.rw * z, sideRect.rw, 400, z), splitRect.rw, 800, z) / (splitRect.rw * z)).toBeCloseTo(-0.15);
    expect(panToPx(pxToNormPan(0.2 * sideRect.rh * z, sideRect.rh, 400, z), splitRect.rh, 400, z) / (splitRect.rh * z)).toBeCloseTo(0.2);
  });

  it('formats filenames/captions, filters truth boxes, draws annotations, and downloads JSON & side-by-side PNG', async () => {
    expect([exportFilename('Sample Image (01) vs Model B', 'png'), exportFilename('Sample Image (01)', 'json'), exportFilename('   ', 'png')]).toEqual(['sample-image-01-vs-model-b.png', 'sample-image-01.json', 'export.png']);
    expect([compareBadgeText('A', 'shapes-s', 1, 14.2), compareBadgeText('B', 'shapes-n', 4, null), compareBadgeText('B', 'shapes-n', null, null)]).toEqual(['A · shapes-s · 1 det · 14.2 ms', 'B · shapes-n · 4 dets', 'B · shapes-n · unavailable']);

    const truth = [{ class: 0, x1: 0, y1: 0, x2: 10, y2: 10 }, { class: 1, x1: 20, y1: 20, x2: 30, y2: 30 }, { class: 2, x1: 40, y1: 40, x2: 50, y2: 50 }];
    expect([visibleTruthBoxes(truth, null), visibleTruthBoxes(truth, new Set([1, 2])), visibleTruthBoxes(truth, new Set([0, 1]))].map((l) => l.map((b) => b.class))).toEqual([[0, 1, 2], [1, 2], [0, 1]]);

    const { ctx, calls } = mockCanvas2d({ stubPrototype: false });
    drawAnnotations(ctx, { boxes: [{ class: 0, x1: 20, y1: 40, x2: 120, y2: 140, score: 0.91 }, { class: 1, x1: 200, y1: 80, x2: 300, y2: 180, score: 0.77 }], truth: [{ class: 0, x1: 18, y1: 38, x2: 118, y2: 138 }], classes: ['circle', 'square'], labels: true, scores: true }, { ox: 0, oy: 0, width: 640, height: 480 });
    expect([calls.includes('setLineDash'), calls.filter((c) => c === 'strokeRect').length, calls.includes('fillText:circle 0.91'), calls.includes('fillText:square 0.77')]).toEqual([true, 5, true, true]);

    const dl = mockDownloads('blob:mock-json-');
    expect(exportDetectionsJson('frame-01-shapes-s', { model_id: 'm_1', boxes: [] })).toBe(true);
    expect([dl.createUrl.mock.calls.length, dl.clickSpy.mock.calls.length, pendingBlobRevokeCount()]).toEqual([1, 1, 1]);
    revokePendingBlobUrls();
    expect([pendingBlobRevokeCount(), dl.revokeUrl.mock.calls[0]?.[0]]).toEqual([0, 'blob:mock-json-1']);

    let canvasW = 0, canvasH = 0;
    const { ctx: c2, texts, drawImageCalls } = mockCanvas2d({ stubPrototype: false }), origCreate = document.createElement.bind(document);
    vi.spyOn(document, 'createElement').mockImplementation(((tag: string) => {
      const el = origCreate(tag);
      if (tag === 'canvas') { const c = el as HTMLCanvasElement; vi.spyOn(c, 'getContext').mockReturnValue(c2); vi.spyOn(c, 'toBlob').mockImplementation((cb) => { canvasW = c.width; canvasH = c.height; cb(new Blob(['png-bytes'], { type: 'image/png' })); }); }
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
    expect([ok, canvasW, canvasH, drawImageCalls, texts.includes('A · shapes-s · 1 det · 12.0 ms'), texts.includes('B · shapes-n · unavailable'), pendingBlobRevokeCount()]).toEqual([true, 644, 272, [[0, 32, 320, 240], [324, 32, 320, 240]], true, true, 1]);
    revokePendingBlobUrls();
    expect(pendingBlobRevokeCount()).toBe(0);
  });
});

describe('media helpers, container probing, and batch QA/export helpers', () => {
  it('detects videos, steps/clamps/formats timestamps, throttles scrubs, tracks FPS, stops streams, and maps camera errors', () => {
    for (const [f, ok] of [[{ name: 'clip.mp4', type: 'video/mp4' }, true], [{ name: 'clip.webm', type: '' }, true], [{ name: 'clip.MOV', type: '' }, true], [{ name: 'photo.jpg', type: 'image/jpeg' }, false], [{ name: 'weights.folo', type: '' }, false]] as const) expect(isVideoFile(f)).toBe(ok);
    expect([clampMediaTime(-2, 10), clampMediaTime(15, 10), clampMediaTime(NaN, 10), clampMediaTime(3, NaN)]).toEqual([0, 10, 0, 0]);
    const next = stepFrameTime(1.0, 1, 10, DEFAULT_FRAME_STEP_SEC), from33ms = stepFrameTime(0.033, 1, 10, DEFAULT_FRAME_STEP_SEC);
    expect(next > 1.033 && next < 1.04 && from33ms > 0.067 && from33ms < 0.075).toBe(true);
    expect([stepFrameTime(0.01, -1, 10, DEFAULT_FRAME_STEP_SEC), frameIndexAt(0.033, DEFAULT_FRAME_STEP_SEC, 300), stepFrameTime(0.033, -1, 10, DEFAULT_FRAME_STEP_SEC), stepFrameTime(9.99, 1, 10, DEFAULT_FRAME_STEP_SEC)]).toEqual([0, 2, 0, 9.99]);
    const f1 = stepFrameTime(0, 1, 1.1, 0.1);
    expect(f1).toBeCloseTo(0.102, 3); expect(stepFrameTime(f1, 1, 1.1, 0.1)).toBeCloseTo(0.202, 3);
    expect(stepFrameTime(0.165, -1, 1.1, 0.1)).toBe(0); expect(stepFrameTime(1.1, -1, 1.1, 0.1)).toBeCloseTo(0.902, 3);
    expect([0, 65.34, -5, NaN].map(formatMediaTime)).toEqual(['0:00.0', '1:05.3', '0:00.0', '0:00.0']);
    expect([frameIndexAt(0, 0.1), frameIndexAt(0.25, 0.1), frameIndexAt(1.1, 0.1, 11), totalFramesFor(3, 0.1), totalFramesFor(1.1, 0.1), totalFramesFor(0)]).toEqual([1, 3, 11, 30, 11, 0]);
    expect([videoFrameName('traffic.mp4', 4.25), videoFrameName('clip', -1)]).toEqual(['traffic@4.25s.jpg', 'clip@0.00s.jpg']);

    vi.useFakeTimers();
    try {
      let now = 1000; const fired: number[] = [];
      const throttle = createFrameThrottle({ minIntervalMs: 120, now: () => now, onTrigger: () => { fired.push(now); throttle.beginFlight(); } });
      throttle.schedule(false); expect([fired, throttle.inFlight()]).toEqual([[1000], true]);
      for (let i = 0; i < 10; i++) { now += 10; throttle.schedule(false); }
      now = 1050; throttle.endFlight(); expect(fired).toEqual([1000]);
      now = 1120; vi.advanceTimersByTime(70); expect(fired).toEqual([1000, 1120]);
      throttle.schedule(false); throttle.cancel(); expect(throttle.inFlight()).toBe(false);
      now = 1500; vi.advanceTimersByTime(500); expect(fired).toEqual([1000, 1120]);
    } finally { vi.useRealTimers(); }

    const tracker = createFpsTracker(4);
    expect([tracker.snapshot(), tracker.record(6, 1000), tracker.record(6, 1050)]).toEqual([{ fps: 0, latencyMs: 0 }, { fps: 0, latencyMs: 6 }, { fps: 20, latencyMs: 6 }]);
    tracker.reset(); expect([tracker.record(6, 1000), tracker.record(6, 1000)]).toEqual([{ fps: 0, latencyMs: 6 }, { fps: 0, latencyMs: 6 }]);
    tracker.reset(); expect([tracker.record(50, 1000), tracker.record(40, 1100), tracker.record(60, 1200)]).toEqual([{ fps: 0, latencyMs: 50 }, { fps: 10, latencyMs: 45 }, { fps: 10, latencyMs: 50 }]);
    tracker.reset(); expect(tracker.snapshot()).toEqual({ fps: 0, latencyMs: 0 });

    const stopA = vi.fn(), stopB = vi.fn(() => { throw new Error('already ended'); });
    stopMediaStream({ getTracks: () => [{ stop: stopA }, { stop: stopB }] } as unknown as MediaStream);
    expect([stopA.mock.calls.length, stopB.mock.calls.length]).toEqual([1, 1]);
    expect(() => stopMediaStream(null)).not.toThrow();
    expect(describeCameraError(null)).toContain('unavailable');
    for (const [name, msg] of [['NotAllowedError', 'permission was denied'], ['NotFoundError', 'No camera was found'], ['NotReadableError', 'already in use']] as const) {
      expect(describeCameraError(Object.assign(new Error(name), { name }))).toContain(msg);
    }
  });

  it('probes WebM and MP4 container frame durations and rejects corrupt inputs safely', async () => {
    expect(summarizeFrameDeltas([33, 34, 33, 33, 34, 33])).toBeCloseTo(33.333, 2);
    expect(summarizeFrameDeltas([100, 100, 200, 100, 100])).toBeCloseTo(100, 5);
    expect(parseWebmFrameStep(makeWebm({ defaultDurationNs: 100_000_000 }))).toBeCloseTo(0.1, 6);
    expect(parseWebmFrameStep(makeWebm({ unknownSegmentSize: true, blocks: [{ track: 2, relTs: 0 }, { track: 1, relTs: 0 }, { track: 2, relTs: 20 }, { track: 2, relTs: 40 }, { track: 1, relTs: 100 }, { track: 2, relTs: 60 }, { track: 1, relTs: 200 }, { track: 1, relTs: 300 }] }))).toBeCloseTo(0.1, 6);
    expect(parseWebmFrameStep(makeWebm({ blocks: [0, 33, 67, 100, 133, 167, 200].map((relTs) => ({ track: 1, relTs })) }))).toBeCloseTo(1 / 30, 4);
    const c1 = ebmlElem(0x1f43b675, concat(ebmlElem(0xe7, ebmlUint(0, 2)), simpleBlock(1, 0)), true);
    const c2 = ebmlElem(0x1f43b675, concat(ebmlElem(0xe7, ebmlUint(100, 2)), simpleBlock(1, 0), simpleBlock(1, 100), simpleBlock(1, 200)), true);
    expect(parseWebmFrameStep(makeWebm({ unknownSegmentSize: true, extraClusters: [c1, c2] }))).toBeCloseTo(0.1, 6);

    expect(parseMp4FrameStep(makeMp4({ timescale: 10_000, stts: [[10, 1000], [1, 1500]] }))).toBeCloseTo(0.1, 6);
    expect(parseMp4FrameStep(makeMp4({ timescale: 1000, stts: [[120, 33], [60, 34]] }))).toBeCloseTo(1 / 30, 5);
    expect(parseMp4FrameStep(makeMp4({ timescale: 30_000, stts: [[120, 1001]], mdhdV1: true }))).toBeCloseTo(1001 / 30_000, 6);
    expect(await probeVideoFrameStep(new Blob([makeMp4({ timescale: 24_000, stts: [[48, 1000]], trailingMoov: true })], { type: 'video/mp4' }))).toBeCloseTo(1 / 24, 6);
    expect([parseWebmFrameStep(new Uint8Array([0x1a, 0x45, 0xdf, 0xa3, 0, 0])), parseMp4FrameStep(new Uint8Array([0, 0, 0, 0, 0x66, 0x74, 0x79, 0x70])), await probeVideoFrameStep(new Blob(['not a video'], { type: 'text/plain' })), await probeVideoFrameStep(new Blob([]))]).toEqual([null, null, null, null]);
  });

  it('filters boxes, summarizes batch progress, builds formula-safe JSON/CSV, replaces export toasts, and computes QA counts/summary CSV', () => {
    const FILTER: BatchFilter = { conf: 0.25, iou: 0.7, maxDet: 300, o2o: false }, KEY = batchPredKey('m_shapes_s', 'server');
    const TIMING = { preprocess_ms: 1.2, inference_ms: 8.5, postprocess_ms: 0.3, total_ms: 10 };
    const predOf = (boxes: Prediction['boxes'], width = 640, height = 480): Prediction => makePred(boxes, { model_id: 'm_shapes_s', image: { width, height }, timing: TIMING, device: 'cpu' });
    const doneItem = (id: string, name: string, boxes: Prediction['boxes'], width = 640, height = 480): BatchItem => makeBatchItem({ id, name, width, height, status: 'done', predKey: KEY, pred: predOf(boxes, width, height) });

    const pred = predOf([makeBox(0, 'circle', 0.92, 10, 10, 110, 110), makeBox(0, 'circle', 0.85, 12, 12, 112, 112), makeBox(1, 'square', 0.6, 200, 50, 300, 150), makeBox(2, 'triangle', 0.15, 320, 60, 400, 140)]);
    expect([filterBatchBoxes(pred, FILTER, new Set()).length, filterBatchBoxes(pred, { ...FILTER, o2o: true }, new Set()).length, filterBatchBoxes(pred, FILTER, new Set([1])).length, filterBatchBoxes(null, FILTER, new Set()).length]).toEqual([2, 3, 1, 0]);

    const items: BatchItem[] = [doneItem('b1', 'a.png', [makeBox(0, 'circle', 0.9, 0, 0, 40, 40), makeBox(1, 'square', 0.1, 50, 50, 90, 90)]), makeBatchItem({ id: 'b2', name: 'b.png', status: 'running' }), makeBatchItem({ id: 'b3', name: 'c.png', status: 'error', error: 'HTTP 500' }), makeBatchItem({ id: 'b4', name: 'd.png', status: 'idle' })];
    expect(summarizeBatch(items, FILTER, new Set())).toEqual({ total: 4, done: 1, running: 1, failed: 1, pending: 2, totalDetections: 1, truncated: 0 });

    const expItems: BatchItem[] = [doneItem('b1', '=evil.png', [makeBox(0, 'circle', 0.91234, 10.126, 20.5, 110.25, 120.75), makeBox(1, 'square', 0.55, 150, 40, 250, 140)], 800, 600), doneItem('b2', 'empty.png', []), makeBatchItem({ id: 'b3', name: 'broken.png', status: 'error', error: 'Decode failed' })];
    const json = buildBatchJson({ items: expItems, modelId: 'm_shapes_s', modelName: 'shapes-s-best', runOn: 'server', filter: FILTER, hidden: new Set([1]), classes: ['circle', 'square'] });
    expect([json.summary, json.filter, json.images[0]!.boxes.length, json.images[1]!.boxes, json.images[2]!.error]).toEqual([{ total_images: 3, completed_images: 2, failed_images: 1, total_detections: 1 }, { conf: 0.25, iou: 0.7, max_det: 300, hidden_classes: ['square'] }, 1, [], 'Decode failed']);
    const rows = buildBatchCsvRows({ items: expItems, filter: FILTER, hidden: new Set([1]) });
    expect(rows).toEqual([['=evil.png', 'circle', 0.9123, 10.13, 20.5, 110.25, 120.75, 800, 600]]);
    expect(toCsv(BATCH_CSV_HEADERS, rows)).toContain("'=evil.png,circle,0.9123,10.13,20.5,110.25,120.75,800,600\r\n");

    const dl = mockDownloads('blob:export-');
    const idleInput = { items: [makeBatchItem()], modelId: 'm_shapes_s', modelName: 'shapes-s', runOn: 'server' as const, filter: FILTER, hidden: new Set<number>(), classes: ['circle'] };
    expect([exportBatchJson(idleInput), exportBatchCsv(idleInput), dl.clickSpy.mock.calls.length]).toEqual([false, false, 0]);
    const doneInput = { ...idleInput, items: [doneItem('b1', 'frame-01.png', [makeBox(0, 'circle', 0.88, 1, 2, 30, 40)])] };
    vi.useFakeTimers();
    try {
      expect([exportBatchJson(doneInput), toast.items.length, toast.items[0]?.key, toast.items[0]?.title]).toEqual([true, 1, 'playground-export', 'Batch JSON exported']);
      expect([exportBatchCsv(doneInput), toast.items.length, toast.items[0]?.key, toast.items[0]?.title]).toEqual([true, 1, 'playground-export', 'Batch CSV exported']);
      dl.createUrl.mockImplementationOnce(() => { throw new Error('Blocked'); });
      expect([exportBatchCsv(doneInput), toast.items.length, toast.items[0]?.key, toast.items[0]?.tone, toast.items[0]?.title]).toEqual([false, 1, 'playground-export', 'error', 'Download failed']);
      expect([exportBatchCsv(doneInput), toast.items.length, toast.items[0]?.key, toast.items[0]?.tone, toast.items[0]?.title]).toEqual([true, 1, 'playground-export', 'success', 'Batch CSV exported']);
      vi.advanceTimersByTime(1000);
      expect([dl.createUrl.mock.calls.length, dl.clickSpy.mock.calls.length, dl.revokeUrl.mock.calls.length]).toEqual([4, 3, 3]);
    } finally { vi.useRealTimers(); }

    const qaItems: BatchItem[] = [doneItem('b1', 'both.png', [makeBox(0, 'circle', 0.91, 0, 0, 30, 30), makeBox(1, 'square', 0.65, 40, 10, 80, 50), makeBox(0, 'circle', 0.52, 90, 10, 120, 40)]), doneItem('b2', 'empty.png', []), doneItem('b3', 'only-square.png', [makeBox(1, 'square', 0.84)]), makeBatchItem({ id: 'b4', name: '=failed.png', status: 'error', error: 'HTTP 500' })];
    expect(batchQaCounts(qaItems, FILTER, new Set(), ['circle', 'square'])).toEqual({ all: 4, withDetections: 2, empty: 1, byClass: [{ classId: 1, name: 'square', imageCount: 2, boxCount: 2 }, { classId: 0, name: 'circle', imageCount: 1, boxCount: 2 }] });
    expect([filterBatchItems(qaItems, { kind: 'with-detections' }, FILTER, new Set()), filterBatchItems(qaItems, { kind: 'empty' }, FILTER, new Set()), filterBatchItems(qaItems, { kind: 'class', classId: 0 }, FILTER, new Set())].map((l) => l.map((e) => e.index))).toEqual([[0, 2], [1], [0]]);
    expect(matchesBatchQaFilter(qaItems[3]!, { kind: 'empty' }, FILTER, new Set())).toBe(false);
    const summaryRows = buildBatchSummaryCsvRows({ items: qaItems, filter: FILTER, hidden: new Set() });
    expect(summaryRows).toEqual([['both.png', 'done', 3, 'circle:2; square:1', 0.91, 10, 640, 480, ''], ['empty.png', 'done', 0, '', '', 10, 640, 480, ''], ['only-square.png', 'done', 1, 'square:1', 0.84, 10, 640, 480, ''], ['=failed.png', 'error', 0, '', '', '', 640, 480, 'HTTP 500']]);
    expect(toCsv(BATCH_SUMMARY_CSV_HEADERS, summaryRows)).toContain("'=failed.png,error,0,,,,640,480,HTTP 500\r\n");
    const base = { modelId: 'm_shapes_s', modelName: 'shapes-s', runOn: 'server' as const, filter: FILTER, hidden: new Set<number>(), classes: ['circle', 'square'] };
    expect(buildBatchJson({ ...base, items: [qaItems[0]!], qaFilter: { kind: 'class', classId: 0 } }).qa_filter).toEqual({ kind: 'class', class: 0, name: 'circle' });
    expect([exportBatchSummaryCsv({ ...base, items: qaItems }), toast.items[0]?.title]).toEqual([true, 'Batch summary CSV exported']);
  });
});
