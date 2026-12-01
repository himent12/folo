// Pure CSV / JSON / Markdown payload builders for Benchmarks, Leaderboard, and BenchCompare exports.
import type { Bench, BenchEntry, BenchResult, LabelAgent } from '$lib/api/types';
import { AXES } from '$lib/bench/rules';
import { exportTableCsv, exportTableJson, type CsvCell } from '$lib/tableExport';
import { toast } from '$lib/ui/toast';
import { diffAsPrinted, ranks, stale } from './charts';
import type { Row } from './compare/state';
import { contestantFacts, imagesText, keptText, sourceKind } from './words';

export interface CompareConditionRow { key: string; name: string; values: (number | null)[]; }
export interface TableExportPayload { filenameBase: string; headers: string[]; rows: CsvCell[][]; json: unknown; }

const BENCH_HEADERS = ['id', 'name', 'source', 'source_kind', 'images', 'classes', 'conditions', 'entries', 'active', 'leader_name', 'leader_score', 'leader_partial', 'created'] as const;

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

const escMd = (s: string) => s.replace(/[\r\n]+/g, ' ').replace(/[\\|`*_~[\]<>&]/g, '\\$&');
const finite = (v: number | null): v is number => v !== null && Number.isFinite(v);
const mdRow = (cells: string[]) => `| ${cells.join(' | ')} |`;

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
  if (!comparable || !finite(v) || !finite(base)) return { delta: null, printed: null };
  if (pp) {
    const pts = Math.round(v * 100) - Math.round(base * 100);
    return { delta: pts === 0 ? 0 : pts / 100, printed: pts === 0 ? '±0 pp' : `${pts > 0 ? '+' : '−'}${Math.abs(pts)} pp` };
  }
  const scale = 10 ** d, raw = (Math.round(v * scale) - Math.round(base * scale)) / scale;
  return { delta: Object.is(raw, -0) ? 0 : raw, printed: diffAsPrinted(v, base, d) };
}

/** Builds CSV/JSON export payload for a side-by-side entry comparison (measures + stress conditions). */
export function compareExport(
  bench: Bench,
  shown: readonly BenchEntry[],
  tableRows: readonly Row[],
  old: readonly boolean[],
  best: (key: string, values: (number | null)[], d: number) => Set<number>,
  caveats: readonly { text: string }[],
  results: readonly (BenchResult | undefined)[],
  conditions: readonly CompareConditionRow[] = [],
  labelOf?: (e: BenchEntry) => string,
): TableExportPayload {
  const entryName = (e: BenchEntry) => (labelOf ? labelOf(e) : e.name);
  const { headers } = compareCols(shown, 'measure', entryName);
  const rows: CsvCell[][] = [];

  const measures = tableRows.map((row) => {
    const winners = best(row.key, row.values, row.d), baseVal = row.values[0] ?? null, csvRow: CsvCell[] = [row.label];
    const values = shown.map((e, i) => {
      const v = row.values[i] ?? null, { delta, printed } = deltaInfo(v, baseVal, row.d, i > 0 && !old[i] && !old[0]);
      csvRow.push(v);
      if (i > 0) csvRow.push(delta);
      return { id: e.id, name: entryName(e), value: v, delta, delta_printed: printed, best: winners.has(i) };
    });
    rows.push(csvRow);
    return { key: row.key, label: row.label, values };
  });

  const conditionItems = conditions.map((cond) => {
    const baseVal = cond.values[0] ?? null, csvRow: CsvCell[] = [`Condition · ${cond.name}`];
    const values = shown.map((e, i) => {
      const v = cond.values[i] ?? null, { delta, printed } = deltaInfo(v, baseVal, 2, i > 0 && !old[i] && !old[0], true);
      csvRow.push(v);
      if (i > 0) csvRow.push(delta);
      return { id: e.id, name: entryName(e), retention: v, delta, delta_printed: printed };
    });
    rows.push(csvRow);
    return { condition: cond.key, name: cond.name, values };
  });

  return {
    filenameBase: `benchmark-${bench.name}-compare`,
    headers,
    rows,
    json: {
      benchmark: { id: bench.id, name: bench.name, fingerprint: bench.fingerprint, images: bench.images },
      baseline_id: shown[0]?.id ?? null,
      caveats: caveats.map((c) => c.text),
      entries: shown.map((e, i) => ({
        id: e.id, name: entryName(e), baseline: i === 0, earlier_version: old[i] ?? false,
        score: e.score?.total ?? null, partial: e.score?.partial ?? null, map50_95: e.map50_95 ?? null, ci95: e.ci95 ?? null,
        ece: results[i]?.calibration?.ece ?? null,
        self_labeling: results[i]?.self_labeling ? { threshold: results[i]!.self_labeling!.threshold, recall: results[i]!.self_labeling!.recall, precision: results[i]!.self_labeling!.precision } : null,
      })),
      measures,
      ...(conditionItems.length ? { conditions: conditionItems } : {}),
    },
  };
}

/** Renders a side-by-side benchmark comparison as a GitHub-flavored Markdown report. */
export function compareMarkdown(
  bench: Bench,
  shown: readonly BenchEntry[],
  tableRows: readonly Row[],
  old: readonly boolean[],
  best: (key: string, values: (number | null)[], d: number) => Set<number>,
  caveats: readonly { text: string }[],
  conditions: readonly CompareConditionRow[] = [],
  labelOf?: (e: BenchEntry) => string,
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
      const v = values[i] ?? null, okV = finite(v);
      cells.push(!okV ? '—' : winners?.has(i) ? `**${escMd(fmt(v))}**` : escMd(fmt(v)));
      if (i > 0) {
        const { printed } = deltaInfo(v, baseVal, d, !old[i] && !old[0], pp);
        cells.push(printed ? escMd(printed) : '—');
      }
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

export interface CompareExportContext {
  bench: Bench | undefined;
  shown: readonly BenchEntry[];
  rows: readonly Row[];
  old: readonly boolean[];
  best: (key: string, values: (number | null)[], d: number) => Set<number>;
  caveats: readonly { text: string }[];
  results: readonly (BenchResult | undefined)[];
  conditions: readonly CompareConditionRow[];
  labelOf: (e: BenchEntry) => string;
}

/** Downloads a benchmark comparison as CSV or JSON and returns a live-region status message. */
export function runCompareDownload(format: 'csv' | 'json', c: CompareExportContext): string | null {
  if (!c.bench || c.shown.length < 2) return null;
  const p = compareExport(c.bench, c.shown, c.rows, c.old, c.best, c.caveats, c.results, c.conditions, c.labelOf);
  const ok = format === 'csv' ? exportTableCsv(p.filenameBase, p.headers, p.rows) : exportTableJson(p.filenameBase, p.json);
  return ok ? `Exported comparison of ${c.shown.length} entries as ${format.toUpperCase()}.` : null;
}

/** Copies the Markdown benchmark comparison to the clipboard, shows a toast, and returns an announcement string. */
export async function runCompareCopyMarkdown(c: CompareExportContext): Promise<string | null> {
  if (!c.bench || c.shown.length < 2) return null;
  try {
    await navigator.clipboard.writeText(compareMarkdown(c.bench, c.shown, c.rows, c.old, c.best, c.caveats, c.conditions, c.labelOf));
    toast.success('Markdown copied', `Comparison of ${c.shown.length} entries copied to clipboard.`, undefined, { key: 'bench-compare-export' });
    return `Copied comparison of ${c.shown.length} entries as Markdown.`;
  } catch {
    toast.error(new Error('Your browser blocked clipboard access.'), 'Could not copy Markdown', { key: 'bench-compare-export' });
    return null;
  }
}
