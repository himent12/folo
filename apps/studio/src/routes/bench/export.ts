// Pure CSV / JSON / Markdown payload builders for Benchmarks, Leaderboard, and BenchCompare exports.
import type { Bench, BenchEntry, BenchEntryImage, BenchResult, Box, LabelAgent } from '$lib/api/types';
import { iou, MATCH_IOU, matchImage } from '$lib/bench/match';
import { AXES } from '$lib/bench/rules';
import { num } from '$lib/format';
import { exportTable, exportTableCsv, exportTableJson, type CsvCell } from '$lib/tableExport';
import { toast } from '$lib/ui/toast';
import { copyWithToast, escMd, finite } from '../routeUi';
import { ranks, stale } from './charts';
import type { Row } from './compare/SideBySide';
import { contestantFacts, imagesText, keptText, sourceKind } from './words';

interface CompareConditionRow { key: string; name: string; values: (number | null)[]; }
interface TableExportPayload { filenameBase: string; headers: string[]; rows: CsvCell[][]; json: unknown; }

const BENCH_HEADERS = ['id', 'name', 'source', 'source_kind', 'images', 'classes', 'conditions', 'entries', 'active', 'leader_name', 'leader_score', 'leader_partial', 'created'] as const;
const mdRow = (cells: string[]) => `| ${cells.join(' | ')} |`;

/** Builds CSV/JSON export payload for the benchmarks list table. */
export function benchmarksExport(list: readonly Bench[]): TableExportPayload {
  const items = list.map((b) => ({
    id: b.id, name: b.name, source: b.source_name, source_kind: sourceKind(b.source), images: b.images,
    classes: b.classes.length, conditions: b.plan.conditions.length, entries: b.entries, active: b.active,
    leader_name: b.best?.name ?? null, leader_score: b.best?.score ?? null, leader_partial: b.best?.partial ?? null, created: b.created,
  }));
  return { filenameBase: 'folo-benchmarks', headers: [...BENCH_HEADERS], rows: items.map((r) => BENCH_HEADERS.map((k) => r[k])), json: { count: items.length, benchmarks: items } };
}

/** Builds CSV/JSON export payload for a benchmark's leaderboard entries. */
export function leaderboardExport(bench: Bench, entries: readonly BenchEntry[], agents?: readonly LabelAgent[]): TableExportPayload {
  const rankMap = ranks(entries.filter((e) => !stale(e, bench.fingerprint)));
  const headers = ['rank', 'id', 'name', 'contestant', 'status', 'score', 'partial', 'earlier_version', ...AXES, 'map50_95', 'ci95_low', 'ci95_high', 'images', 'total_images', 'created'];
  const items = entries.map((e) => {
    const isStale = stale(e, bench.fingerprint), who = contestantFacts(e, agents);
    return {
      rank: isStale ? null : (rankMap.get(e.id) ?? null), id: e.id, name: e.name, contestant: [who.arch, ...who.facts].filter(Boolean).join(' · '),
      status: e.status, score: e.score?.total ?? null, partial: e.score?.partial ?? null, earlier_version: isStale,
      axes: Object.fromEntries(AXES.map((a) => [a, e.score?.axes.find((x) => x.axis === a)?.value ?? null])) as Record<(typeof AXES)[number], number | null>,
      map50_95: e.map50_95 ?? null, ci95: e.ci95 ?? null, images: e.images, total_images: bench.images, created: e.created,
    };
  });
  return {
    filenameBase: `benchmark-${bench.name}-leaderboard`,
    headers,
    rows: items.map((r) => [r.rank, r.id, r.name, r.contestant, r.status, r.score, r.partial, r.earlier_version, ...AXES.map((a) => r.axes[a]), r.map50_95, r.ci95?.[0] ?? null, r.ci95?.[1] ?? null, r.images, r.total_images, r.created]),
    json: { benchmark: { id: bench.id, name: bench.name, fingerprint: bench.fingerprint, images: bench.images, classes: bench.classes }, count: items.length, entries: items },
  };
}

function compareCols(shown: readonly BenchEntry[], first: string, nameOf: (e: BenchEntry) => string, map = (s: string) => s) {
  const headers = [first], align = ['---'];
  shown.forEach((e, i) => {
    const n = map(nameOf(e));
    headers.push(i === 0 ? `${n} (baseline)` : n);
    align.push('---:');
    if (i > 0) (headers.push(`${n} vs baseline`), align.push('---:'));
  });
  return { headers, align };
}

function deltaInfo(v: number | null, base: number | null, d: number, comparable: boolean, pp = false): { delta: number | null; printed: string | null } {
  const fv = finite(v), fb = finite(base);
  if (!comparable || fv === null || fb === null) return { delta: null, printed: null };
  const scale = pp ? 100 : 10 ** d, diff = Math.round(fv * scale) - Math.round(fb * scale), raw = diff / scale;
  return {
    delta: diff === 0 ? 0 : raw,
    printed: diff === 0 ? (pp ? '±0 pp' : '±0') : `${diff > 0 ? '+' : '−'}${pp ? `${Math.abs(diff)} pp` : Math.abs(raw).toFixed(d)}`,
  };
}

/** Builds CSV/JSON export payload for a side-by-side entry comparison (measures + stress conditions). */
export function compareExport(
  bench: Bench, shown: readonly BenchEntry[], tableRows: readonly Row[], old: readonly boolean[],
  best: (key: string, values: (number | null)[], d: number) => Set<number>, caveats: readonly { text: string }[],
  results: readonly (BenchResult | undefined)[], conditions: readonly CompareConditionRow[] = [], labelOf?: (e: BenchEntry) => string,
): TableExportPayload {
  const entryName = (e: BenchEntry) => (labelOf ? labelOf(e) : e.name);
  const { headers } = compareCols(shown, 'measure', entryName);
  const rows: CsvCell[][] = [];
  const collect = <T,>(label: string, vals: (number | null)[], d: number, pp: boolean, mapItem: (e: BenchEntry, i: number, v: number | null, delta: number | null, printed: string | null) => T) => {
    const baseVal = vals[0] ?? null, csvRow: CsvCell[] = [label];
    const items = shown.map((e, i) => {
      const v = vals[i] ?? null, { delta, printed } = deltaInfo(v, baseVal, d, i > 0 && !old[i] && !old[0], pp);
      csvRow.push(v);
      if (i > 0) csvRow.push(delta);
      return mapItem(e, i, v, delta, printed);
    });
    rows.push(csvRow);
    return items;
  };
  const measures = tableRows.map((row) => {
    const winners = best(row.key, row.values, row.d);
    return { key: row.key, label: row.label, values: collect(row.label, row.values, row.d, false, (e, i, value, delta, delta_printed) => ({ id: e.id, name: entryName(e), value, delta, delta_printed, best: winners.has(i) })) };
  });
  const conditionItems = conditions.map((cond) => ({
    condition: cond.key, name: cond.name,
    values: collect(`Condition · ${cond.name}`, cond.values, 2, true, (e, _i, retention, delta, delta_printed) => ({ id: e.id, name: entryName(e), retention, delta, delta_printed })),
  }));
  return {
    filenameBase: `benchmark-${bench.name}-compare`, headers, rows,
    json: {
      benchmark: { id: bench.id, name: bench.name, fingerprint: bench.fingerprint, images: bench.images },
      baseline_id: shown[0]?.id ?? null, caveats: caveats.map((c) => c.text),
      entries: shown.map((e, i) => ({
        id: e.id, name: entryName(e), baseline: i === 0, earlier_version: old[i] ?? false,
        score: e.score?.total ?? null, partial: e.score?.partial ?? null, map50_95: e.map50_95 ?? null, ci95: e.ci95 ?? null,
        ece: results[i]?.calibration?.ece ?? null,
        self_labeling: results[i]?.self_labeling ? { threshold: results[i]!.self_labeling!.threshold, recall: results[i]!.self_labeling!.recall, precision: results[i]!.self_labeling!.precision } : null,
      })),
      measures, ...(conditionItems.length ? { conditions: conditionItems } : {}),
    },
  };
}

/** Renders a side-by-side benchmark comparison as a GitHub-flavored Markdown report. */
export function compareMarkdown(
  bench: Bench, shown: readonly BenchEntry[], tableRows: readonly Row[], old: readonly boolean[],
  best: (key: string, values: (number | null)[], d: number) => Set<number>, caveats: readonly { text: string }[],
  conditions: readonly CompareConditionRow[] = [], labelOf?: (e: BenchEntry) => string,
): string {
  const entryName = (e: BenchEntry) => (labelOf ? labelOf(e) : e.name);
  const { headers: colHeaders, align: colAlign } = compareCols(shown, 'Measure', entryName, escMd);
  const lines = [
    `# Benchmark comparison: ${escMd(bench.name)}`, '',
    `${imagesText(bench.images)} · ${shown.length} entries · baseline: **${escMd(shown[0] ? entryName(shown[0]) : '—')}**`, '',
    '## Score & axes', '', mdRow(colHeaders), mdRow(colAlign),
  ];
  const pushGrid = (label: string, values: (number | null)[], fmt: (v: number) => string, d: number, winners: Set<number> | null, pp = false) => {
    const baseVal = values[0] ?? null, cells = [escMd(label)];
    shown.forEach((_, i) => {
      const v = finite(values[i]);
      cells.push(v === null ? '—' : winners?.has(i) ? `**${escMd(fmt(v))}**` : escMd(fmt(v)));
      if (i > 0) { const { printed } = deltaInfo(v, baseVal, d, !old[i] && !old[0], pp); cells.push(printed ? escMd(printed) : '—'); }
    });
    lines.push(mdRow(cells));
  };
  for (const row of tableRows) pushGrid(row.label, row.values, row.fmt, row.d, best(row.key, row.values, row.d));
  if (conditions.length) {
    lines.push('', '## Stress conditions (accuracy kept)', '', mdRow(['Condition', ...colHeaders.slice(1)]), mdRow(colAlign));
    for (const cond of conditions) pushGrid(cond.name, cond.values, keptText, 2, null, true);
  }
  if (caveats.length) lines.push('', '### Notes', '', ...caveats.map((c) => `- ${escMd(c.text)}`));
  return `${lines.join('\n')}\n`;
}

interface CompareExportContext {
  bench: Bench | undefined; shown: readonly BenchEntry[]; rows: readonly Row[]; old: readonly boolean[];
  best: (key: string, values: (number | null)[], d: number) => Set<number>; caveats: readonly { text: string }[];
  results: readonly (BenchResult | undefined)[]; conditions: readonly CompareConditionRow[]; labelOf: (e: BenchEntry) => string;
}

/** Downloads a benchmark comparison as CSV or JSON and returns a live-region status message. */
export function runCompareDownload(format: 'csv' | 'json', c: CompareExportContext): string | null {
  if (!c.bench || c.shown.length < 2) return null;
  const p = compareExport(c.bench, c.shown, c.rows, c.old, c.best, c.caveats, c.results, c.conditions, c.labelOf);
  return exportTable(format, p) ? `Exported comparison of ${c.shown.length} entries as ${format.toUpperCase()}.` : null;
}

/** Copies the Markdown benchmark comparison to the clipboard, shows a toast, and returns an announcement string. */
export async function runCompareCopyMarkdown(c: CompareExportContext): Promise<string | null> {
  if (!c.bench || c.shown.length < 2) return null;
  const ok = await copyWithToast(
    compareMarkdown(c.bench, c.shown, c.rows, c.old, c.best, c.caveats, c.conditions, c.labelOf),
    'Markdown copied', 'Could not copy Markdown', `Comparison of ${c.shown.length} entries copied to clipboard.`,
    { key: 'bench-compare-export', failDetail: 'Your browser blocked clipboard access.' },
  );
  return ok ? `Copied comparison of ${c.shown.length} entries as Markdown.` : null;
}

export type Outcome = 'right' | 'wrong' | 'missed';
export type ErrorFilter = 'all' | 'fn' | 'fp' | 'errors';
export type ErrorSort = 'worst' | 'order' | 'fn' | 'fp' | 'lowest-iou' | 'lowest-score';
type BoxCause = 'tp' | 'class-mismatch' | 'localization' | 'duplicate' | 'background' | 'missed';
type ErrorCategory = Exclude<BoxCause, 'tp'>;
interface BoxDiagnostic { key: string; outcome: Outcome; cause: BoxCause; cls: number; otherCls: number | null; score: number | null; iou: number | null; box: { x1: number; y1: number; x2: number; y2: number }; detail: string; }
export interface ImageDiagnostics { tp: number; fp: number; fn: number; errors: number; truthCount: number; meanIou: number | null; minIou: number | null; minScore: number | null; meanScore: number | null; boxes: BoxDiagnostic[]; }
interface AnalyzedImage { item: BenchEntryImage; index: number; diag: ImageDiagnostics; }
interface BenchErrorExportRow { image_id: string; image_file: string; image_width: number; image_height: number; condition: string; severity: number | null; box_key: string; error_type: 'FP' | 'FN'; error_category: ErrorCategory; class_id: number; class_name: string; other_class_id: number | null; other_class_name: string | null; confidence: number | null; iou: number | null; x1: number; y1: number; x2: number; y2: number; detail: string; }
interface BenchErrorExportInput { bench: Pick<Bench, 'id' | 'name' | 'classes'>; entry: Pick<BenchEntry, 'id' | 'name' | 'scored'>; analyzed: readonly AnalyzedImage[]; filter: ErrorFilter; sort: ErrorSort; conf: number | null; loadedImages: number; totalImages: number | null; }
export const ERROR_EXPORT_CSV_HEADERS = ['image_id', 'image_file', 'image_width', 'image_height', 'condition', 'severity', 'box_key', 'error_type', 'error_category', 'class_id', 'class_name', 'other_class_id', 'other_class_name', 'confidence', 'iou', 'x1', 'y1', 'x2', 'y2', 'detail'] as const satisfies readonly (keyof BenchErrorExportRow)[];
const OUTCOME_ORDER: Record<Outcome, number> = { wrong: 0, missed: 1, right: 2 };
const OVERLAP_FLOOR = 0.1, ERROR_TOAST_KEY = 'bench-error-export';
const clsName = (classes: readonly string[], c: number) => classes[c] ?? `class ${c}`;
const round = (v: number, d: number) => Number(v.toFixed(d)), coord = (v: number) => (Number.isFinite(v) ? round(v, 2) : 0);
const matchesFilter = (d: ImageDiagnostics, f: ErrorFilter, all: boolean) => f === 'fn' ? d.fn > 0 : f === 'fp' ? d.fp > 0 : f === 'errors' ? d.errors > 0 : all || d.errors > 0;
function bestOverlaps(target: Box, candidates: readonly Box[]) {
  let same = 0, diff = 0, diffCls: number | null = null;
  for (const c of candidates) { const v = iou(target, c); if (c.class === target.class) { if (v > same) same = v; } else if (v > diff) ((diff = v), (diffCls = c.class)); }
  return { same, diff, diffCls };
}
/** Diagnoses every detection and missed ground-truth box in an evaluated benchmark image. */
export function diagnoseImage(im: BenchEntryImage, classes: readonly string[]): ImageDiagnostics {
  const truth = im.image.boxes, match = matchImage(truth, im.detections), boxes: BoxDiagnostic[] = [];
  let iouSum = 0, iouCount = 0, minIou = Infinity, scoreSum = 0, scoreCount = 0, minScore = Infinity;
  const push = (key: string, outcome: Outcome, cause: BoxCause, b: Box, score: number | null, boxIou: number | null, detail: string, otherCls: number | null = null) =>
    boxes.push({ key, outcome, cause, cls: b.class, otherCls, score, iou: boxIou, box: { x1: b.x1, y1: b.y1, x2: b.x2, y2: b.y2 }, detail });
  for (const d of match.detections) {
    const sc = d.det.score ?? null;
    if (sc !== null && Number.isFinite(sc)) ((scoreSum += sc), scoreCount++, (minScore = Math.min(minScore, sc)));
    const key = `d${d.index}`;
    if (d.truth !== null) { ((iouSum += d.iou), iouCount++, (minIou = Math.min(minIou, d.iou))); push(key, 'right', 'tp', d.det, sc, d.iou, `TP · IoU ${num(d.iou, 2)}`); continue; }
    const { same, diff, diffCls } = bestOverlaps(d.det, truth);
    if (same >= MATCH_IOU) push(key, 'wrong', 'duplicate', d.det, sc, same, `Duplicate · IoU ${num(same, 2)}`);
    else if (diff >= OVERLAP_FLOOR && diffCls !== null && diff >= same) push(key, 'wrong', 'class-mismatch', d.det, sc, diff, `Class mismatch (GT: ${clsName(classes, diffCls)}) · IoU ${num(diff, 2)}`, diffCls);
    else if (same >= OVERLAP_FLOOR) push(key, 'wrong', 'localization', d.det, sc, same, `Localization · IoU ${num(same, 2)}`);
    else push(key, 'wrong', 'background', d.det, sc, null, 'Background FP');
  }
  const wrongBoxes = match.detections.filter((d) => d.truth === null).map((d) => d.det);
  truth.forEach((gt, idx) => {
    if (match.found[idx] !== null) return;
    const { same, diff, diffCls } = bestOverlaps(gt, wrongBoxes);
    if (diff >= OVERLAP_FLOOR && diffCls !== null && diff >= same) push(`t${idx}`, 'missed', 'class-mismatch', gt, null, diff, `Missed · pred ${clsName(classes, diffCls)} (IoU ${num(diff, 2)})`, diffCls);
    else if (same >= OVERLAP_FLOOR) push(`t${idx}`, 'missed', 'localization', gt, null, same, `Missed · low IoU (${num(same, 2)})`);
    else push(`t${idx}`, 'missed', 'missed', gt, null, null, 'Missed · no detection');
  });
  boxes.sort((a, b) => OUTCOME_ORDER[a.outcome] - OUTCOME_ORDER[b.outcome]);
  const tp = truth.length - match.missed, fp = match.wrong, fn = match.missed;
  return { tp, fp, fn, errors: fp + fn, truthCount: truth.length, meanIou: iouCount > 0 ? iouSum / iouCount : null, minIou: iouCount > 0 ? minIou : null, minScore: scoreCount > 0 ? minScore : null, meanScore: scoreCount > 0 ? scoreSum / scoreCount : null, boxes };
}
/** Summarizes error counts across loaded gallery images for filter chip counts. */
export function summarizeGalleryErrors(images: readonly BenchEntryImage[]) {
  let withFn = 0, withFp = 0, withErrors = 0, tp = 0, fp = 0, fn = 0;
  for (const im of images) { tp += Math.max(0, im.image.boxes.length - im.missed); fp += im.wrong; fn += im.missed; if (im.missed > 0) withFn++; if (im.wrong > 0) withFp++; if (im.missed + im.wrong > 0) withErrors++; }
  return { total: images.length, withFn, withFp, withErrors, tp, fp, fn };
}
const byMetric = (min: 'minIou' | 'minScore', mean: 'meanIou' | 'meanScore') => (a: AnalyzedImage, b: AnalyzedImage) =>
  (a.diag[min] ?? Infinity) - (b.diag[min] ?? Infinity) || (a.diag[mean] ?? Infinity) - (b.diag[mean] ?? Infinity) || b.diag.errors - a.diag.errors || a.index - b.index;
const SORTS: Record<ErrorSort, (a: AnalyzedImage, b: AnalyzedImage) => number> = {
  order: (a, b) => a.index - b.index, worst: (a, b) => b.diag.errors - a.diag.errors || a.index - b.index,
  fn: (a, b) => b.diag.fn - a.diag.fn || b.diag.errors - a.diag.errors || a.index - b.index,
  fp: (a, b) => b.diag.fp - a.diag.fp || b.diag.errors - a.diag.errors || a.index - b.index,
  'lowest-iou': byMetric('minIou', 'meanIou'), 'lowest-score': byMetric('minScore', 'meanScore'),
};
/** Filters and sorts loaded benchmark entry images by error focus and diagnostic metric. */
export const filterAndSortImages = (images: readonly BenchEntryImage[], filter: ErrorFilter, sort: ErrorSort, classes: readonly string[]): AnalyzedImage[] =>
  images.map((item, index) => ({ item, index, diag: diagnoseImage(item, classes) })).filter(({ diag }) => matchesFilter(diag, filter, true)).sort(SORTS[sort]);
export const hasBenchErrorRows = (analyzed: readonly AnalyzedImage[], filter: ErrorFilter): boolean => analyzed.some(({ diag }) => matchesFilter(diag, filter, false));
/** Collects FP / FN / localization failure rows matching the active gallery filter in sorted image order. */
export function collectBenchErrorRows(analyzed: readonly AnalyzedImage[], filter: ErrorFilter, classes: readonly string[], scored: boolean): BenchErrorExportRow[] {
  const rows: BenchErrorExportRow[] = [];
  for (const { item, diag } of analyzed) {
    for (const b of diag.boxes) {
      if (b.outcome === 'right' || b.cause === 'tp' || (filter === 'fn' && b.outcome !== 'missed') || (filter === 'fp' && b.outcome !== 'wrong')) continue;
      rows.push({
        image_id: item.image.id, image_file: item.image.file, image_width: item.image.width, image_height: item.image.height, condition: 'unchanged', severity: null, box_key: b.key,
        error_type: b.outcome === 'wrong' ? 'FP' : 'FN', error_category: b.cause, class_id: b.cls, class_name: clsName(classes, b.cls),
        other_class_id: b.otherCls, other_class_name: b.otherCls !== null ? clsName(classes, b.otherCls) : null,
        confidence: scored && b.score !== null && Number.isFinite(b.score) ? round(b.score, 4) : null, iou: b.iou !== null && Number.isFinite(b.iou) ? round(b.iou, 4) : null,
        x1: coord(b.box.x1), y1: coord(b.box.y1), x2: coord(b.box.x2), y2: coord(b.box.y2), detail: b.detail,
      });
    }
  }
  return rows;
}
/** Builds the structured JSON error-analysis report for the currently filtered benchmark entry gallery. */
export function buildBenchErrorExportJson(input: BenchErrorExportInput) {
  const errors = collectBenchErrorRows(input.analyzed, input.filter, input.bench.classes, input.entry.scored);
  let fp = 0, fn = 0; const byCategory: Record<ErrorCategory, number> = { duplicate: 0, 'class-mismatch': 0, localization: 0, background: 0, missed: 0 };
  for (const row of errors) ((row.error_type === 'FP' ? fp++ : fn++), byCategory[row.error_category]++);
  return {
    benchmark: { id: input.bench.id, name: input.bench.name }, entry: { id: input.entry.id, name: input.entry.name, scored: input.entry.scored, conf: input.conf },
    filter: input.filter, sort: input.sort, loaded_images: input.loadedImages, total_images: input.totalImages, matching_images: input.analyzed.length,
    summary: { total_errors: errors.length, fp, fn, by_category: byCategory }, errors,
  };
}
/** Builds RFC-4180 CSV rows aligned with `ERROR_EXPORT_CSV_HEADERS`. */
export const buildBenchErrorExportCsvRows = (rows: readonly BenchErrorExportRow[]): CsvCell[][] => rows.map((r) => ERROR_EXPORT_CSV_HEADERS.map((h) => r[h]));
function runErrorExport(format: 'CSV' | 'JSON', input: BenchErrorExportInput): boolean {
  const payload = buildBenchErrorExportJson(input), rows = payload.errors;
  if (!rows.length) return false;
  const base = `bench-${input.bench.name}-${input.entry.name}-${input.filter === 'all' || input.filter === 'errors' ? 'errors' : `${input.filter}-errors`}`;
  const ok = format === 'CSV' ? exportTableCsv(base, ERROR_EXPORT_CSV_HEADERS, buildBenchErrorExportCsvRows(rows), ERROR_TOAST_KEY) : exportTableJson(base, payload, ERROR_TOAST_KEY);
  if (ok) {
    const n = rows.length, imgs = new Set(rows.map((r) => r.image_id)).size, summary = `${n} ${n === 1 ? 'error' : 'errors'} across ${imgs} ${imgs === 1 ? 'image' : 'images'}`;
    toast.success(`Error analysis ${format} exported`, input.totalImages !== null && input.loadedImages < input.totalImages ? `${summary} (${input.loadedImages} of ${input.totalImages} loaded).` : `${summary}.`, undefined, { key: ERROR_TOAST_KEY });
  }
  return ok;
}
export const exportBenchErrorsCsv = (input: BenchErrorExportInput): boolean => runErrorExport('CSV', input);
export const exportBenchErrorsJson = (input: BenchErrorExportInput): boolean => runErrorExport('JSON', input);
