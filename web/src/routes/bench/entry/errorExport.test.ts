// @vitest-environment happy-dom
// Unit tests for Benchmark Entry Error-Analysis CSV / JSON export (FP / FN / localization failure rows).
import { afterEach, describe, expect, it, vi } from 'vitest';
import { pendingBlobRevokeCount, revokePendingBlobUrls, toCsv } from '$lib/tableExport';
import { toast } from '$lib/ui/toast';
import { captureDownloads, makeBox as b, makeEntryImage } from '../testHelpers';
import { filterAndSortImages } from './errorAnalysis';
import { buildBenchErrorExportCsvRows, buildBenchErrorExportJson, collectBenchErrorRows, ERROR_EXPORT_CSV_HEADERS, exportBenchErrorsCsv, exportBenchErrorsJson } from './errorExport';

const CLASSES = ['bolt', '=nut', 'washer'];
const BENCH = { id: 'bn_1', name: 'Fasteners QA', classes: CLASSES };
const ENTRY = { id: 'be_1', name: 'folo-s', scored: true };
const IMAGES = [
  makeEntryImage(
    'im_1',
    [b(0, 0, 0, 20, 20), b(1, 50, 50, 70, 70), b(2, 100, 100, 120, 120)],
    [b(0, 0, 0, 20, 20, 0.95), b(0, 50, 50, 70, 70, 0.81), b(2, 100, 100, 110, 110, 0.64), b(1, 160, 160, 180, 180, 0.42)],
    2,
    3,
    'img_01.jpg',
  ),
  makeEntryImage('im_clean', [b(0, 10, 10, 30, 30)], [b(0, 10, 10, 30, 30, 0.99)], 0, 0, 'clean.jpg'),
];

afterEach(() => {
  revokePendingBlobUrls();
  for (const t of [...toast.items]) toast.dismiss(t.id);
  toast.hold(false);
  vi.restoreAllMocks();
});

describe('bench/entry/errorExport', () => {
  it('collects only FP/FN error boxes matching the active filter, excludes TPs, and handles unscored entries', () => {
    const analyzedAll = filterAndSortImages(IMAGES, 'all', 'worst', CLASSES);
    const allErrors = collectBenchErrorRows(analyzedAll, 'all', CLASSES, true);
    expect(allErrors.map((r) => [r.box_key, r.error_type, r.error_category])).toEqual([
      ['d1', 'FP', 'class-mismatch'],
      ['d2', 'FP', 'localization'],
      ['d3', 'FP', 'background'],
      ['t1', 'FN', 'class-mismatch'],
      ['t2', 'FN', 'localization'],
    ]);
    expect(allErrors[0]).toMatchObject({
      image_id: 'im_1', image_file: 'img_01.jpg', condition: 'unchanged', severity: null,
      class_name: 'bolt', other_class_name: '=nut', confidence: 0.81, iou: 1, x1: 50, y1: 50, x2: 70, y2: 70,
    });

    expect(collectBenchErrorRows(filterAndSortImages(IMAGES, 'fn', 'fn', CLASSES), 'fn', CLASSES, true).map((r) => r.error_type)).toEqual(['FN', 'FN']);
    expect(collectBenchErrorRows(filterAndSortImages(IMAGES, 'fp', 'fp', CLASSES), 'fp', CLASSES, true).map((r) => r.error_type)).toEqual(['FP', 'FP', 'FP']);
    expect(collectBenchErrorRows(analyzedAll, 'all', CLASSES, false).every((r) => r.confidence === null)).toBe(true);
  });

  it('builds formula-safe RFC-4180 CSV and structured JSON downloads with toast feedback and Blob cleanup', () => {
    const input = {
      bench: BENCH, entry: ENTRY, analyzed: filterAndSortImages(IMAGES, 'errors', 'worst', CLASSES),
      filter: 'errors' as const, sort: 'worst' as const, conf: 0.5, loadedImages: 2, totalImages: 10,
    };
    const json = buildBenchErrorExportJson(input);
    expect(json.summary).toEqual({
      total_errors: 5, fp: 3, fn: 2,
      by_category: { duplicate: 0, 'class-mismatch': 2, localization: 2, background: 1, missed: 0 },
    });

    const csv = toCsv(ERROR_EXPORT_CSV_HEADERS, buildBenchErrorExportCsvRows(json.errors));
    expect(csv).toContain('image_id,image_file,image_width,image_height,condition,severity,box_key,error_type,error_category');
    expect(csv).toContain("'=nut");

    const dl = captureDownloads();
    expect(exportBenchErrorsCsv(input)).toBe(true);
    expect(dl.raw[0]?.filename).toBe('bench-fasteners-qa-folo-s-errors.csv');
    expect(toast.items[0]).toMatchObject({ title: 'Error analysis CSV exported', detail: expect.stringContaining('5 errors across 1 image (2 of 10 loaded)') });

    const analyzedAll = filterAndSortImages(IMAGES, 'all', 'worst', CLASSES);
    expect(exportBenchErrorsJson({ ...input, filter: 'all', analyzed: analyzedAll })).toBe(true);
    expect(toast.items[0]).toMatchObject({ title: 'Error analysis JSON exported', detail: expect.stringContaining('5 errors across 1 image (2 of 10 loaded)') });
    expect(dl.click).toHaveBeenCalledTimes(2);
    expect(pendingBlobRevokeCount()).toBe(2);
    revokePendingBlobUrls();

    const cleanOnly = filterAndSortImages([IMAGES[1]!], 'all', 'worst', CLASSES);
    expect(exportBenchErrorsCsv({ ...input, analyzed: cleanOnly })).toBe(false);
    expect(exportBenchErrorsJson({ ...input, analyzed: cleanOnly })).toBe(false);
  });
});
