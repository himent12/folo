// Rectangular comparison exports. Only computed numbers enter numeric cells. All labels go through the shared escapers.
import { metric } from '$lib/format';
import { toCsv, type CsvCell } from '$lib/tableExport';
import { escMd } from '../routeUi';
import { delta, signed, type Comparison, type ScoreRow } from './data';

/** Build a complete CSV or GFM report, including both AP measures and all selected models on phones. */
export function report(data: Comparison, format: 'csv' | 'md'): string {
  const md = format === 'md';
  const pair = (value: (i: number) => CsvCell, diff?: (i: number) => CsvCell) =>
    data.models.flatMap((_, i) => i ? [value(i), diff?.(i)] : [value(i)]);
  const headers = data.names.flatMap((name, i) => i ? [name, md ? `${name} Δ` : `${name} delta vs baseline`] : [`${name} (baseline)`]);
  const rows: CsvCell[][] = [];
  const lines = ['# Model comparison', ''];
  if (data.caution) lines.push(`> ${data.caution}`, '');
  const tableRow = (cells: CsvCell[]) => `| ${cells.map((v) => v == null ? '—' : escMd(String(v))).join(' | ')} |`;
  function section(title: string, first: string) {
    if (md) lines.push(`## ${title}`, '', tableRow([first, ...headers]), `| --- |${' ---: |'.repeat(headers.length)}`);
  }
  function add(section: string, label: string, cells: CsvCell[]) {
    if (md) lines.push(tableRow([label, ...cells]));
    else rows.push([section, label, ...cells]);
  }
  function scores(section: string, values: ScoreRow[]) {
    for (const r of values) add(section, r.label, pair(
      (i) => md ? metric(r.values[i]) : r.values[i],
      (i) => {
        if (!md) {
          const base = r.values[0], value = r.values[i];
          return base == null || value == null ? null : value - base;
        }
        const d = delta(r, i);
        return d === null ? null : signed(d);
      },
    ));
  }

  section('Saved metrics', 'Metric');
  add('summary', 'Model ID', pair((i) => data.models[i]!.id));
  add('summary', 'Saved scores', pair((i) => data.saved[i]));
  if (data.caution && !md) add('summary', 'Evaluation caveat', pair((i) => i === 0 ? data.caution : null));
  scores('summary', data.scores);
  for (const row of data.details) add('summary', !md && row.csvLabel ? row.csvLabel : row.label, pair((i) => (!md && row.raw ? row.raw : row.values)[i]));

  for (const [key, label] of [['map50_95', 'AP50-95'], ['map50', 'AP50']] as const) {
    lines.push('');
    section(`Per-class ${label}`, 'Class');
    add('evaluation', md ? 'Evaluation' : label, pair((i) => data.current[i]));
    scores(`per_class_${key.slice(1)}`, data.classes[key]);
  }
  return md ? `${lines.join('\n')}\n` : toCsv(['section', 'metric', ...headers], rows);
}
