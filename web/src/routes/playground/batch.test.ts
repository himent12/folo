// @vitest-environment happy-dom
import { afterEach, describe, expect, it, vi } from 'vitest';
import type { Prediction } from '$lib/api/types';
import { toCsv } from '$lib/tableExport';
import { toast } from '$lib/ui/toast';
import {
  BATCH_CSV_HEADERS,
  BATCH_SUMMARY_CSV_HEADERS,
  batchPredKey,
  batchQaCounts,
  buildBatchCsvRows,
  buildBatchJson,
  buildBatchSummaryCsvRows,
  exportBatchCsv,
  exportBatchJson,
  exportBatchSummaryCsv,
  filterBatchBoxes,
  filterBatchItems,
  matchesBatchQaFilter,
  summarizeBatch,
  type BatchFilter,
  type BatchItem,
} from './batch';
import { cleanupPlayground, makeBatchItem, makeBox, makePred, mockDownloads } from './testHelpers';

const FILTER: BatchFilter = { conf: 0.25, iou: 0.7, maxDet: 300, o2o: false };
const KEY = batchPredKey('m_shapes_s', 'server');
const TIMING = { preprocess_ms: 1.2, inference_ms: 8.5, postprocess_ms: 0.3, total_ms: 10 };
const predOf = (boxes: Prediction['boxes'], width = 640, height = 480): Prediction =>
  makePred(boxes, { model_id: 'm_shapes_s', image: { width, height }, timing: TIMING, device: 'cpu' });
const doneItem = (id: string, name: string, boxes: Prediction['boxes'], width = 640, height = 480): BatchItem =>
  makeBatchItem({ id, name, width, height, status: 'done', predKey: KEY, pred: predOf(boxes, width, height) });

afterEach(cleanupPlayground);

describe('playground batch helpers', () => {
  it('filters cached predictions with live thresholds, o2o NMS bypass, and hidden classes', () => {
    const pred = predOf([
      makeBox(0, 'circle', 0.92, 10, 10, 110, 110),
      makeBox(0, 'circle', 0.85, 12, 12, 112, 112),
      makeBox(1, 'square', 0.6, 200, 50, 300, 150),
      makeBox(2, 'triangle', 0.15, 320, 60, 400, 140),
    ]);
    expect(filterBatchBoxes(pred, FILTER, new Set())).toHaveLength(2);
    expect(filterBatchBoxes(pred, { ...FILTER, o2o: true }, new Set())).toHaveLength(3);
    expect(filterBatchBoxes(pred, FILTER, new Set([1]))).toHaveLength(1);
    expect(filterBatchBoxes(null, FILTER, new Set())).toEqual([]);
  });

  it('summarizes batch progress and visible detection totals across items', () => {
    const items: BatchItem[] = [
      doneItem('b1', 'a.png', [makeBox(0, 'circle', 0.9, 0, 0, 40, 40), makeBox(1, 'square', 0.1, 50, 50, 90, 90)]),
      makeBatchItem({ id: 'b2', name: 'b.png', status: 'running' }),
      makeBatchItem({ id: 'b3', name: 'c.png', status: 'error', error: 'HTTP 500' }),
      makeBatchItem({ id: 'b4', name: 'd.png', status: 'idle' }),
    ];
    expect(summarizeBatch(items, FILTER, new Set())).toEqual({
      total: 4, done: 1, running: 1, failed: 1, pending: 2, totalDetections: 1, truncated: 0,
    });
  });

  it('builds structured Batch JSON and RFC-4180 Batch CSV rows with formula neutralization', () => {
    const items: BatchItem[] = [
      doneItem('b1', '=evil.png', [
        makeBox(0, 'circle', 0.91234, 10.126, 20.5, 110.25, 120.75),
        makeBox(1, 'square', 0.55, 150, 40, 250, 140),
      ], 800, 600),
      doneItem('b2', 'empty.png', []),
      makeBatchItem({ id: 'b3', name: 'broken.png', status: 'error', error: 'Decode failed' }),
    ];

    const json = buildBatchJson({
      items, modelId: 'm_shapes_s', modelName: 'shapes-s-best', runOn: 'server',
      filter: FILTER, hidden: new Set([1]), classes: ['circle', 'square'],
    });
    expect(json.summary).toEqual({ total_images: 3, completed_images: 2, failed_images: 1, total_detections: 1 });
    expect(json.filter).toEqual({ conf: 0.25, iou: 0.7, max_det: 300, hidden_classes: ['square'] });
    expect(json.images[0]!.boxes).toHaveLength(1);
    expect(json.images[1]!.boxes).toEqual([]);
    expect(json.images[2]!.error).toBe('Decode failed');

    const rows = buildBatchCsvRows({ items, filter: FILTER, hidden: new Set([1]) });
    expect(rows).toEqual([['=evil.png', 'circle', 0.9123, 10.13, 20.5, 110.25, 120.75, 800, 600]]);
    const csv = toCsv(BATCH_CSV_HEADERS, rows);
    expect(csv).toContain('filename,class,confidence,x1,y1,x2,y2,image_width,image_height\r\n');
    expect(csv).toContain("'=evil.png,circle,0.9123,10.13,20.5,110.25,120.75,800,600\r\n");
  });

  it('refuses export when no images have completed, replaces export toasts in place, and revokes blob URLs', () => {
    const dl = mockDownloads('blob:export-');
    const idleInput = {
      items: [makeBatchItem()], modelId: 'm_shapes_s', modelName: 'shapes-s',
      runOn: 'server' as const, filter: FILTER, hidden: new Set<number>(), classes: ['circle'],
    };
    expect(exportBatchJson(idleInput)).toBe(false);
    expect(exportBatchCsv(idleInput)).toBe(false);
    expect(dl.clickSpy).not.toHaveBeenCalled();

    const doneInput = { ...idleInput, items: [doneItem('b1', 'frame-01.png', [makeBox(0, 'circle', 0.88, 1, 2, 30, 40)])] };
    vi.useFakeTimers();
    try {
      expect(exportBatchJson(doneInput)).toBe(true);
      expect(toast.items).toHaveLength(1);
      expect(toast.items[0]).toMatchObject({ key: 'playground-export', title: 'Batch JSON exported' });

      expect(exportBatchCsv(doneInput)).toBe(true);
      expect(toast.items).toHaveLength(1);
      expect(toast.items[0]).toMatchObject({ key: 'playground-export', title: 'Batch CSV exported' });

      dl.createUrl.mockImplementationOnce(() => {
        throw new Error('Blocked');
      });
      expect(exportBatchCsv(doneInput)).toBe(false);
      expect(toast.items).toHaveLength(1);
      expect(toast.items[0]).toMatchObject({ key: 'playground-export', tone: 'error', title: 'Download failed' });

      expect(exportBatchCsv(doneInput)).toBe(true);
      expect(toast.items).toHaveLength(1);
      expect(toast.items[0]).toMatchObject({ key: 'playground-export', tone: 'success', title: 'Batch CSV exported' });

      expect(dl.createUrl).toHaveBeenCalledTimes(4);
      expect(dl.clickSpy).toHaveBeenCalledTimes(3);
      vi.advanceTimersByTime(1000);
      expect(dl.revokeUrl).toHaveBeenCalledTimes(3);
    } finally {
      vi.useRealTimers();
    }
  });

  it('computes live QA filter counts, filters batch items by detections/empty/class, and builds per-image summary CSV + filtered JSON', () => {
    const items: BatchItem[] = [
      doneItem('b1', 'both.png', [
        makeBox(0, 'circle', 0.91, 0, 0, 30, 30),
        makeBox(1, 'square', 0.65, 40, 10, 80, 50),
        makeBox(0, 'circle', 0.52, 90, 10, 120, 40),
      ]),
      doneItem('b2', 'empty.png', []),
      doneItem('b3', 'only-square.png', [makeBox(1, 'square', 0.84)]),
      makeBatchItem({ id: 'b4', name: '=failed.png', status: 'error', error: 'HTTP 500' }),
    ];

    expect(batchQaCounts(items, FILTER, new Set(), ['circle', 'square'])).toEqual({
      all: 4, withDetections: 2, empty: 1,
      byClass: [
        { classId: 1, name: 'square', imageCount: 2, boxCount: 2 },
        { classId: 0, name: 'circle', imageCount: 1, boxCount: 2 },
      ],
    });
    expect(filterBatchItems(items, { kind: 'with-detections' }, FILTER, new Set()).map((e) => e.index)).toEqual([0, 2]);
    expect(filterBatchItems(items, { kind: 'empty' }, FILTER, new Set()).map((e) => e.index)).toEqual([1]);
    expect(filterBatchItems(items, { kind: 'class', classId: 0 }, FILTER, new Set()).map((e) => e.index)).toEqual([0]);
    expect(matchesBatchQaFilter(items[3]!, { kind: 'empty' }, FILTER, new Set())).toBe(false);

    const summaryRows = buildBatchSummaryCsvRows({ items, filter: FILTER, hidden: new Set() });
    expect(summaryRows).toEqual([
      ['both.png', 'done', 3, 'circle:2; square:1', 0.91, 10, 640, 480, ''],
      ['empty.png', 'done', 0, '', '', 10, 640, 480, ''],
      ['only-square.png', 'done', 1, 'square:1', 0.84, 10, 640, 480, ''],
      ['=failed.png', 'error', 0, '', '', '', 640, 480, 'HTTP 500'],
    ]);
    const csv = toCsv(BATCH_SUMMARY_CSV_HEADERS, summaryRows);
    expect(csv).toContain('filename,status,detections,classes,top_confidence,total_ms,image_width,image_height,error\r\n');
    expect(csv).toContain("'=failed.png,error,0,,,,640,480,HTTP 500\r\n");

    const base = { modelId: 'm_shapes_s', modelName: 'shapes-s', runOn: 'server' as const, filter: FILTER, hidden: new Set<number>(), classes: ['circle', 'square'] };
    expect(buildBatchJson({ ...base, items: [items[0]!], qaFilter: { kind: 'class', classId: 0 } }).qa_filter).toEqual({ kind: 'class', class: 0, name: 'circle' });

    const dl = mockDownloads('blob:summary-');
    expect(exportBatchSummaryCsv({ ...base, items })).toBe(true);
    expect(dl.clickSpy).toHaveBeenCalledTimes(1);
    expect(toast.items[0]?.title).toBe('Batch summary CSV exported');
  });
});
