// @vitest-environment happy-dom
import { describe, expect, it, vi } from 'vitest';
import type { IssueCounts } from '$lib/api/types';
import { toCsv } from '$lib/tableExport';
import { toast } from '$lib/ui/toast';
import {
  buildDatasetHealthReportCsvRows,
  buildDatasetHealthReportJson,
  DATASET_REPORT_CSV_HEADERS,
  exportDatasetReportCsv,
  exportDatasetReportJson,
} from './reportExport';
import { captureDownloads, makeDataset, makeStats, useDatasetDom } from './testHelpers';

const DS = makeDataset({ id: 'ds_parts', name: 'parts-qa', path: 'D:/datasets/parts-qa', classes: ['bolt', '=nut', 'washer'], created: '2026-11-10T00:00:00Z', splits: { train: 80, val: 20, test: 0 } });
const ST = makeStats({ boxes: 650, empty_images: 15, broken_labels: 2, class_counts: [600, 50, 0], box_size_hist: { edges: [0, 0.05, 1], counts: [100, 550] }, boxes_per_image_hist: { edges: [0, 1, 4, 8], counts: [15, 60, 25] } });
const COUNTS: IssueCounts = { error: 2, warning: 4, info: 15, by_kind: { broken_label: 2, clipped_box: 3, duplicate_image: 1, empty_image: 15 } };

describe('dataset health report export', () => {
  const env = useDatasetDom();

  it('builds a structured JSON report with splits, sorted classes, findings, and known/unknown check issues', () => {
    const json = buildDatasetHealthReportJson(DS, ST, COUNTS);
    expect(json.dataset).toMatchObject({ id: 'ds_parts', name: 'parts-qa', format: 'yolo' });
    expect(json.summary).toMatchObject({
      total_images: 100, total_boxes: 650, boxes_per_image: 6.5, empty_images: 15, empty_image_pct: 15,
      broken_labels: 2, class_count: 3, present_classes: 2, missing_classes: 1, imbalance_ratio: 12, tiny_boxes: 100,
    });
    expect(json.splits).toEqual({ train: 80, val: 20, test: 0, train_pct: 80, val_pct: 20, test_pct: 0 });
    expect(json.classes).toEqual([
      { class_id: 0, name: 'bolt', boxes: 600, share_pct: 92.31, status: 'ok' },
      { class_id: 1, name: '=nut', boxes: 50, share_pct: 7.69, status: 'rare' },
      { class_id: 2, name: 'washer', boxes: 0, share_pct: 0, status: 'missing' },
    ]);
    for (const id of ['broken', 'missing', 'imbalance']) expect(json.health_findings.some((f) => f.id === id)).toBe(true);
    expect([json.check_issues?.duplicate_images, json.check_issues?.duplicate_labels]).toEqual([1, 0]);
    expect(json.check_issues?.by_kind).toEqual([
      { kind: 'broken_label', label: 'Broken label', severity: 'error', count: 2 },
      { kind: 'clipped_box', label: 'Clipped box', severity: 'warning', count: 3 },
      { kind: 'duplicate_image', label: 'Duplicate image', severity: 'warning', count: 1 },
      { kind: 'empty_image', label: 'Empty image', severity: 'info', count: 15 },
    ]);

    const future = buildDatasetHealthReportJson(DS, ST, { ...COUNTS, by_kind: { ...COUNTS.by_kind, future_check: 2 } as unknown as IssueCounts['by_kind'] });
    expect(future.check_issues?.by_kind.find((e) => e.kind === 'future_check')).toEqual({ kind: 'future_check', label: 'Future check', severity: 'unknown', count: 2 });
  });

  it('builds formula-safe RFC-4180 CSV rows and triggers CSV/JSON downloads with toast feedback', () => {
    const rows = buildDatasetHealthReportCsvRows(DS, ST, COUNTS);
    expect(rows.some((r) => r[0] === 'split' && r[1] === 'train' && r[2] === 80)).toBe(true);
    expect(rows.some((r) => r[0] === 'class' && r[1] === '=nut' && r[2] === 50)).toBe(true);
    expect(rows.some((r) => r[0] === 'check_issue' && r[1] === 'Clipped box' && r[2] === 3)).toBe(true);
    const csv = toCsv(DATASET_REPORT_CSV_HEADERS, rows);
    expect(csv).toContain('section,name,count,share_pct,severity,detail\r\n');
    expect(csv).toContain("class,'=nut,50,7.69,warning,fewer than 100 boxes\r\n");

    const dl = captureDownloads(env);
    vi.useFakeTimers();
    env.onCleanup(() => void vi.useRealTimers());
    expect(exportDatasetReportCsv(DS, ST, COUNTS)).toBe(true);
    expect(toast.items[0]?.title).toBe('Health report CSV exported');
    expect(exportDatasetReportJson(DS, ST, COUNTS)).toBe(true);
    expect([toast.items.length, toast.items[0]?.title]).toEqual([1, 'Health report JSON exported']);
    expect([dl.createSpy.mock.calls.length, dl.clickSpy.mock.calls.length, dl.raw.length]).toEqual([2, 2, 2]);
    vi.advanceTimersByTime(1000);
    expect(dl.revokeSpy).toHaveBeenCalledTimes(2);
  });
});
