// @vitest-environment happy-dom
// Consolidated pure unit tests for Playground media timing/throttle/container probing and batch QA/export helpers.
import { afterEach, describe, expect, it, vi } from 'vitest';
import type { Prediction } from '$lib/api/types';
import { toCsv } from '$lib/tableExport';
import { toast } from '$lib/ui/toast';
import {
  clampMediaTime, createFpsTracker, createFrameThrottle, DEFAULT_FRAME_STEP_SEC, describeCameraError, formatMediaTime,
  frameIndexAt, isVideoFile, parseMp4FrameStep, parseWebmFrameStep, probeVideoFrameStep, stepFrameTime, stopMediaStream,
  summarizeFrameDeltas, totalFramesFor, videoFrameName,
} from './media';
import { cleanupPlayground, makeBatchItem, makeBox, makePred, mockDownloads } from './testHelpers';
import {
  BATCH_CSV_HEADERS, BATCH_SUMMARY_CSV_HEADERS, batchPredKey, batchQaCounts, buildBatchCsvRows, buildBatchJson,
  buildBatchSummaryCsvRows, exportBatchCsv, exportBatchJson, exportBatchSummaryCsv, filterBatchBoxes, filterBatchItems,
  matchesBatchQaFilter, summarizeBatch, type BatchFilter, type BatchItem,
} from './useBatchSession';

afterEach(cleanupPlayground);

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

function makeWebm(opts: { defaultDurationNs?: number; blocks?: { track: number; relTs: number }[]; unknownSegmentSize?: boolean; extraClusters?: Uint8Array[] }): Uint8Array {
  const ebml = ebmlElem(0x1a45dfa3, ebmlElem(0x4286, new Uint8Array([1])));
  const info = ebmlElem(0x1549a966, ebmlElem(0x2ad7b1, ebmlUint(1_000_000, 4)));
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

describe('media helpers & container frame-step probing', () => {
  it('detects videos, steps/clamps/formats timestamps, throttles scrubs, tracks FPS, stops streams, and maps camera errors', () => {
    for (const [f, ok] of [[{ name: 'clip.mp4', type: 'video/mp4' }, true], [{ name: 'clip.webm', type: '' }, true], [{ name: 'clip.MOV', type: '' }, true], [{ name: 'photo.jpg', type: 'image/jpeg' }, false], [{ name: 'weights.folo', type: '' }, false]] as const) {
      expect(isVideoFile(f)).toBe(ok);
    }
    expect([clampMediaTime(-2, 10), clampMediaTime(15, 10), clampMediaTime(NaN, 10), clampMediaTime(3, NaN)]).toEqual([0, 10, 0, 0]);
    const next = stepFrameTime(1.0, 1, 10, DEFAULT_FRAME_STEP_SEC), from33ms = stepFrameTime(0.033, 1, 10, DEFAULT_FRAME_STEP_SEC);
    expect(next > 1.033 && next < 1.04 && from33ms > 0.067 && from33ms < 0.075).toBe(true);
    expect([stepFrameTime(0.01, -1, 10, DEFAULT_FRAME_STEP_SEC), frameIndexAt(0.033, DEFAULT_FRAME_STEP_SEC, 300), stepFrameTime(0.033, -1, 10, DEFAULT_FRAME_STEP_SEC), stepFrameTime(9.99, 1, 10, DEFAULT_FRAME_STEP_SEC)]).toEqual([0, 2, 0, 9.99]);
    const f1 = stepFrameTime(0, 1, 1.1, 0.1);
    expect(f1).toBeCloseTo(0.102, 3);
    expect(stepFrameTime(f1, 1, 1.1, 0.1)).toBeCloseTo(0.202, 3);
    expect(stepFrameTime(0.165, -1, 1.1, 0.1)).toBe(0);
    expect(stepFrameTime(1.1, -1, 1.1, 0.1)).toBeCloseTo(0.902, 3);
    expect([0, 65.34, -5, NaN].map(formatMediaTime)).toEqual(['0:00.0', '1:05.3', '0:00.0', '0:00.0']);
    expect([frameIndexAt(0, 0.1), frameIndexAt(0.25, 0.1), frameIndexAt(1.1, 0.1, 11), totalFramesFor(3, 0.1), totalFramesFor(1.1, 0.1), totalFramesFor(0)]).toEqual([1, 3, 11, 30, 11, 0]);
    expect([videoFrameName('traffic.mp4', 4.25), videoFrameName('clip', -1)]).toEqual(['traffic@4.25s.jpg', 'clip@0.00s.jpg']);

    vi.useFakeTimers();
    try {
      let now = 1000;
      const fired: number[] = [];
      const throttle = createFrameThrottle({ minIntervalMs: 120, now: () => now, onTrigger: () => { fired.push(now); throttle.beginFlight(); } });
      throttle.schedule(false);
      expect([fired, throttle.inFlight()]).toEqual([[1000], true]);
      for (let i = 0; i < 10; i++) { now += 10; throttle.schedule(false); }
      now = 1050; throttle.endFlight(); expect(fired).toEqual([1000]);
      now = 1120; vi.advanceTimersByTime(70); expect(fired).toEqual([1000, 1120]);
      throttle.schedule(false); throttle.cancel();
      expect(throttle.inFlight()).toBe(false);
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
});

describe('batch helpers, QA filtering, and CSV/JSON exports', () => {
  const FILTER: BatchFilter = { conf: 0.25, iou: 0.7, maxDet: 300, o2o: false };
  const KEY = batchPredKey('m_shapes_s', 'server'), TIMING = { preprocess_ms: 1.2, inference_ms: 8.5, postprocess_ms: 0.3, total_ms: 10 };
  const predOf = (boxes: Prediction['boxes'], width = 640, height = 480): Prediction => makePred(boxes, { model_id: 'm_shapes_s', image: { width, height }, timing: TIMING, device: 'cpu' });
  const doneItem = (id: string, name: string, boxes: Prediction['boxes'], width = 640, height = 480): BatchItem => makeBatchItem({ id, name, width, height, status: 'done', predKey: KEY, pred: predOf(boxes, width, height) });

  it('filters boxes, summarizes batch progress, builds formula-safe JSON/CSV, replaces export toasts, and computes QA counts/summary CSV', () => {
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
      expect(exportBatchJson(doneInput)).toBe(true);
      expect(toast.items).toEqual([expect.objectContaining({ key: 'playground-export', title: 'Batch JSON exported' })]);
      expect(exportBatchCsv(doneInput)).toBe(true);
      expect(toast.items).toEqual([expect.objectContaining({ key: 'playground-export', title: 'Batch CSV exported' })]);
      dl.createUrl.mockImplementationOnce(() => { throw new Error('Blocked'); });
      expect(exportBatchCsv(doneInput)).toBe(false);
      expect(toast.items).toEqual([expect.objectContaining({ key: 'playground-export', tone: 'error', title: 'Download failed' })]);
      expect(exportBatchCsv(doneInput)).toBe(true);
      expect(toast.items).toEqual([expect.objectContaining({ key: 'playground-export', tone: 'success', title: 'Batch CSV exported' })]);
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
    expect(exportBatchSummaryCsv({ ...base, items: qaItems })).toBe(true);
    expect(toast.items[0]?.title).toBe('Batch summary CSV exported');
  });
});
