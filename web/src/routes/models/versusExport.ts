// Shared formatting and Markdown/CSV report builders for `Models -> Versus` (`Engine speed`).
import type { ThroughputTable } from '$lib/api/types';
import { advantage, BENCH_SOURCE, unlike, unlikeCondition, versusYolo26n, type Versus as VersusRow } from '$lib/benchmarks';
import { deviceName, num } from '$lib/format';
import type { CsvCell } from '$lib/tableExport';
import { latencyMs, latencyRange, measuredLatency, measuredTraining } from '$lib/throughput';

export interface VersusReportRow {
  source: 'reference' | 'server';
  id?: string;
  metric: string;
  unit: string;
  folo: string;
  yolo: string;
  foloCsv: number;
  yoloCsv: number | string;
  comparison: string;
  note: string;
}

/** Formats a reference benchmark numeric value according to its unit. */
export const fmtVersusVal = (v: VersusRow, x: number) => num(x, v.unit === 'ms' ? (x < 10 ? 2 : 1) : 0);

/** Formats speed advantage ("1.66× faster") or memory share ("17% less memory"). */
export function versusLead(v: VersusRow): string {
  const a = advantage(v);
  const ahead = a >= 1;
  if (v.unit === 'MiB') return `${Math.round(Math.abs(1 - v.folo / v.yolo) * 100)}% ${ahead ? 'less' : 'more'} memory`;
  return ahead ? `${a.toFixed(2)}× faster` : `${(1 / a).toFixed(2)}× slower`;
}

/** Human label for this server's measured batch-1 latency row (GPU vs CPU-only servers). */
export const latencyMetricLabel = (device: string) => (device === 'cpu' ? 'CPU end to end, batch 1' : 'GPU end to end, batch 1');

/** Builds this server's live folo-n rows from `GET /api/system/throughput`. */
export function serverVersusRows(table?: ThroughputTable | null): VersusReportRow[] {
  const lat = measuredLatency(table ?? null, 'folo-n');
  const train = measuredTraining(table ?? null, 'folo-n');
  const rows: VersusReportRow[] = [];
  if (lat) {
    rows.push({
      source: 'server',
      id: 'lat',
      metric: latencyMetricLabel(lat.device),
      unit: 'ms',
      folo: latencyMs(lat.latency_ms),
      yolo: 'not run here',
      foloCsv: lat.latency_ms,
      yoloCsv: 'not run here',
      comparison: 'Measured here',
      note: `${latencyRange(lat.latency_ms_low, lat.latency_ms_high)} · ${num(lat.samples)} predictions${lat.precision === 'f32' ? '' : ` · ${lat.precision}`}`,
    });
  }
  if (train) {
    rows.push({
      source: 'server',
      id: 'train',
      metric: `Training, batch ${train.batch}`,
      unit: 'img/s',
      folo: `${num(train.imgs_per_s)} img/s`,
      yolo: 'not run here',
      foloCsv: train.imgs_per_s,
      yoloCsv: 'not run here',
      comparison: 'Measured here',
      note: `${train.mosaic ? `${num(train.mosaic.low)}–${num(train.mosaic.high)} img/s · ` : ''}${num(train.samples)} samples · whole trainer`,
    });
  }
  return rows;
}

/** Builds the flat list of `Versus` rows (reference + optional live server rows). */
export function buildVersusReport(table?: ThroughputTable | null): { rows: VersusReportRow[]; serverDevice: string | null } {
  const refRows: VersusReportRow[] = versusYolo26n.map((v) => {
    const diff = unlike[v.metric];
    return {
      source: 'reference',
      metric: v.metric,
      unit: v.unit,
      folo: fmtVersusVal(v, v.folo),
      yolo: fmtVersusVal(v, v.yolo),
      foloCsv: v.folo,
      yoloCsv: v.yolo,
      comparison: diff ? `— (${unlikeCondition(diff)})` : versusLead(v),
      note: v.note ?? '',
    };
  });
  const serverRows = serverVersusRows(table);
  return {
    rows: [...refRows, ...serverRows],
    serverDevice: table && serverRows.length ? deviceName(table.device_name) : null,
  };
}

const escMd = (s: string) => s.replaceAll('|', '\\|').replace(/[\r\n]+/g, ' ');

/** Renders a GitHub-Flavored Markdown table for pasting into PRs, issues, or notebooks. */
export function versusMarkdown(table?: ThroughputTable | null): string {
  const { rows, serverDevice } = buildVersusReport(table);
  const refRows = rows.filter((r) => r.source === 'reference');
  const serverRows = rows.filter((r) => r.source === 'server');
  const lines = [
    `# Engine speed (${BENCH_SOURCE})`,
    '',
    '| Measured | folo-n | YOLO26n | folo-n vs YOLO26n | Notes |',
    '| --- | ---: | ---: | --- | --- |',
    ...refRows.map((r) => `| ${escMd(`${r.metric} (${r.unit})`)} | ${escMd(r.folo)} | ${escMd(r.yolo)} | ${escMd(r.comparison)} | ${escMd(r.note)} |`),
  ];
  if (serverRows.length) {
    lines.push(
      '',
      `## Measured on this server (${escMd(serverDevice ?? 'local')})`,
      '',
      '| Measured | folo-n | YOLO26n | Status | Notes |',
      '| --- | ---: | ---: | --- | --- |',
      ...serverRows.map((r) => `| ${escMd(r.metric)} | ${escMd(r.folo)} | ${escMd(r.yolo)} | ${escMd(r.comparison)} | ${escMd(r.note)} |`),
    );
  }
  return `${lines.join('\n')}\n`;
}

/** Builds CSV headers and rows for `exportTableCsv`. */
export function versusCsv(table?: ThroughputTable | null): { filenameBase: string; headers: string[]; rows: CsvCell[][] } {
  const { rows, serverDevice } = buildVersusReport(table);
  return {
    filenameBase: 'folo-engine-speed-versus',
    headers: ['source', 'device', 'metric', 'unit', 'folo_n', 'yolo26n', 'comparison', 'note'],
    rows: rows.map((r) => [
      r.source,
      r.source === 'server' ? (serverDevice ?? '') : 'RTX 4080 SUPER / i7-14700KF',
      r.metric,
      r.unit,
      r.foloCsv,
      r.yoloCsv,
      r.comparison,
      r.note,
    ]),
  };
}
