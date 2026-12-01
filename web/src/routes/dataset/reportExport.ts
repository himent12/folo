/** Dataset Health & Class-Balance Report export builders (CSV & JSON) for `StatsTab`. */
import type { Dataset, DatasetStats, IssueCounts, IssueSeverity } from '$lib/api/types';
import { count } from '$lib/format';
import { exportTableCsv, exportTableJson, type CsvCell } from '$lib/tableExport';
import { toast } from '$lib/ui/toast';
import { computeDatasetInsights, FEW_BOXES, healthChecks, TINY_SIZE } from './health';
import { KIND_LABEL, kindLabel, KINDS } from './IssueList';

export const DATASET_REPORT_CSV_HEADERS = ['section', 'name', 'count', 'share_pct', 'severity', 'detail'] as const;

const SEVERITY_ORDER: readonly IssueSeverity[] = ['error', 'warning', 'info'];
const round2 = (n: number) => Number(n.toFixed(2));
const reportFilenameBase = (d: Dataset) => `dataset-health-${d.name || d.id}`;

function prepareReport(dataset: Dataset, stats: DatasetStats, counts?: IssueCounts) {
  const insights = computeDatasetInsights(dataset, stats, counts);
  const findings = healthChecks(dataset, stats, counts).filter((h) => h.severity !== 'ok');
  const classes = [
    ...insights.presentClasses.map((c) => ({
      class_id: c.cls,
      name: c.name,
      boxes: c.count,
      share_pct: round2(c.sharePct),
      status: (c.count < FEW_BOXES ? 'rare' : 'ok') as 'missing' | 'rare' | 'ok',
    })),
    ...insights.missingClasses.map((m) => ({
      class_id: m.cls,
      name: m.name,
      boxes: 0,
      share_pct: 0,
      status: 'missing' as const,
    })),
  ].sort((a, b) => b.boxes - a.boxes || a.class_id - b.class_id);

  let tinyBoxes = 0;
  stats.box_size_hist.counts.forEach((c, i) => {
    if ((stats.box_size_hist.edges[i + 1] ?? Infinity) <= TINY_SIZE + 1e-12) tinyBoxes += c;
  });

  const byKind: { kind: string; label: string; severity: IssueSeverity | 'unknown'; count: number }[] = [];
  if (counts) {
    const seen = new Set<string>();
    for (const severity of SEVERITY_ORDER) {
      for (const kind of KINDS[severity]) {
        seen.add(kind);
        const n = counts.by_kind[kind] ?? 0;
        if (n > 0) byKind.push({ kind, label: KIND_LABEL[kind], severity, count: n });
      }
    }
    for (const [kind, n] of Object.entries(counts.by_kind)) {
      if (!seen.has(kind) && n && n > 0) byKind.push({ kind, label: kindLabel(kind), severity: 'unknown', count: n });
    }
  }
  return { insights, findings, classes, tinyBoxes, byKind };
}

/** Builds a structured JSON health, split, class-balance, and check-issues report for a dataset. */
export function buildDatasetHealthReportJson(dataset: Dataset, stats: DatasetStats, counts?: IssueCounts) {
  const { insights, findings, classes, tinyBoxes, byKind } = prepareReport(dataset, stats, counts);
  const splitPct = (s: 'train' | 'val' | 'test') => round2(insights.splits.find((x) => x.split === s)?.pct ?? 0);
  return {
    dataset: { id: dataset.id, name: dataset.name, format: dataset.format, path: dataset.path, created: dataset.created },
    summary: {
      total_images: insights.totalImages,
      total_boxes: insights.totalBoxes,
      boxes_per_image: insights.boxesPerImage !== null ? round2(insights.boxesPerImage) : null,
      empty_images: insights.emptyImages,
      empty_image_pct: round2(insights.emptyPct),
      broken_labels: insights.brokenLabels,
      class_count: dataset.classes.length,
      present_classes: insights.presentClasses.length,
      missing_classes: insights.missingClasses.length,
      imbalance_ratio: insights.imbalanceRatio,
      tiny_boxes: tinyBoxes,
      tiny_box_pct: round2(insights.tinyBoxPct),
      finding_count: findings.length,
    },
    splits: {
      train: dataset.splits.train, val: dataset.splits.val, test: dataset.splits.test,
      train_pct: splitPct('train'), val_pct: splitPct('val'), test_pct: splitPct('test'),
    },
    classes,
    health_findings: findings.map((f) => ({
      id: f.id, severity: f.severity, title: f.title, detail: f.detail,
      ...(f.files !== undefined ? { files: f.files } : {}),
    })),
    check_issues: counts
      ? {
          error: counts.error, warning: counts.warning, info: counts.info,
          duplicate_images: counts.by_kind.duplicate_image ?? 0,
          duplicate_labels: counts.by_kind.duplicate_label ?? 0,
          by_kind: byKind,
        }
      : null,
  };
}

/** Builds RFC-4180 CSV rows covering summary metrics, splits, classes, health findings, and check issues. */
export function buildDatasetHealthReportCsvRows(dataset: Dataset, stats: DatasetStats, counts?: IssueCounts): CsvCell[][] {
  const { insights, findings, classes, tinyBoxes, byKind } = prepareReport(dataset, stats, counts);
  const rows: CsvCell[][] = [
    ['summary', 'total_images', insights.totalImages, '', '', `${dataset.format} dataset`],
    ['summary', 'total_boxes', insights.totalBoxes, '', '', insights.boxesPerImage !== null ? `${insights.boxesPerImage.toFixed(2)} boxes/image` : ''],
    ['summary', 'empty_images', insights.emptyImages, round2(insights.emptyPct), insights.emptyWarn ? 'warning' : 'ok', 'images without boxes'],
    ['summary', 'broken_labels', insights.brokenLabels, '', insights.brokenLabels > 0 ? 'danger' : 'ok', insights.brokenLabels > 0 ? 'unparseable label files' : 'all labels parse'],
  ];
  if (insights.imbalanceRatio !== null) {
    rows.push([
      'summary', 'class_imbalance_ratio', insights.imbalanceRatio, '', insights.imbalanced ? 'warning' : 'ok',
      insights.mostCommon && insights.rarest ? `${insights.mostCommon.name} (${insights.mostCommon.count}) vs ${insights.rarest.name} (${insights.rarest.count})` : '',
    ]);
  }
  rows.push(['summary', 'tiny_boxes', tinyBoxes, round2(insights.tinyBoxPct), insights.tinyWarn ? 'warning' : 'ok', 'boxes under 5% of image side']);

  for (const sp of insights.splits) {
    const sev = sp.split === 'val' && sp.count === 0 ? 'warning' : sp.split === 'train' && sp.count === 0 ? 'danger' : 'ok';
    rows.push(['split', sp.split, sp.count, round2(sp.pct), sev, `${sp.split} split images`]);
  }
  for (const c of classes) {
    const sev = c.status === 'missing' ? 'danger' : c.status === 'rare' ? 'warning' : 'ok';
    const detail = c.status === 'missing' ? 'no boxes' : c.status === 'rare' ? `fewer than ${FEW_BOXES} boxes` : 'represented';
    rows.push(['class', c.name, c.boxes, c.share_pct, sev, detail]);
  }
  if (findings.length === 0) {
    rows.push(['health', 'No problems found', 0, '', 'ok', 'Labels parse, every class is represented and class balance is within 5×.']);
  } else {
    for (const f of findings) rows.push(['health', f.title, f.files ?? '', '', f.severity, f.detail]);
  }
  for (const entry of byKind) rows.push(['check_issue', entry.label, entry.count, '', entry.severity, entry.kind]);
  return rows;
}

/** Downloads the dataset health & class-balance report as RFC-4180 CSV with toast feedback. */
export function exportDatasetReportCsv(dataset: Dataset, stats: DatasetStats, counts?: IssueCounts): boolean {
  const rows = buildDatasetHealthReportCsvRows(dataset, stats, counts);
  const ok = exportTableCsv(reportFilenameBase(dataset), DATASET_REPORT_CSV_HEADERS, rows, 'dataset-report-export');
  if (ok) {
    toast.success('Health report CSV exported', `${dataset.name} · ${count(dataset.classes.length, 'class')}, ${rows.length} rows.`, undefined, { key: 'dataset-report-export' });
  }
  return ok;
}

/** Downloads the dataset health & class-balance report as pretty-printed JSON with toast feedback. */
export function exportDatasetReportJson(dataset: Dataset, stats: DatasetStats, counts?: IssueCounts): boolean {
  const payload = buildDatasetHealthReportJson(dataset, stats, counts);
  const ok = exportTableJson(reportFilenameBase(dataset), payload, 'dataset-report-export');
  if (ok) {
    toast.success('Health report JSON exported', `${dataset.name} · ${count(payload.summary.class_count, 'class')}, ${count(payload.summary.finding_count, 'finding')}.`, undefined, { key: 'dataset-report-export' });
  }
  return ok;
}
