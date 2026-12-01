// Pure CSV / JSON payload builder for the Models list (`#/models`), preserving group filter and sort order.
import type { Model } from '$lib/api/types';
import type { ScoreContext } from '$lib/scoreSummary';
import type { CsvCell } from '$lib/tableExport';

export interface ExportModelGroup {
  key: string;
  label: string;
  ctx: ScoreContext;
  ranked: boolean;
  rows: readonly Model[];
}

export interface ModelsExportPayload {
  filenameBase: string;
  headers: string[];
  rows: CsvCell[][];
  json: unknown;
}

const HEADERS = [
  'group', 'dataset', 'split', 'ranked', 'mark', 'id', 'name', 'arch',
  'imgsz', 'params', 'classes', 'bytes', 'map50_95', 'map50', 'source_run', 'created',
] as const;

export function modelsExport(
  groups: readonly ExportModelGroup[],
  bestMarks: ReadonlyMap<string, string>,
  sourceName: (m: Model) => string,
): ModelsExportPayload {
  const items: Record<(typeof HEADERS)[number], CsvCell>[] = [];
  const rows: CsvCell[][] = [];

  for (const g of groups) {
    for (const m of g.rows) {
      const item: Record<(typeof HEADERS)[number], CsvCell> = {
        group: g.label,
        dataset: g.ctx.datasetName ?? null,
        split: g.ctx.split ?? null,
        ranked: g.ranked,
        mark: bestMarks.get(m.id) ?? null,
        id: m.id,
        name: m.name,
        arch: m.arch,
        imgsz: m.imgsz,
        params: m.params,
        classes: m.classes.length,
        bytes: m.bytes,
        map50_95: m.metrics?.map50_95 ?? null,
        map50: m.metrics?.map50 ?? null,
        source_run: sourceName(m) || null,
        created: m.created,
      };
      items.push(item);
      rows.push(HEADERS.map((h) => item[h]));
    }
  }

  return {
    filenameBase: 'folo-models',
    headers: [...HEADERS],
    rows,
    json: { count: items.length, groups: groups.length, models: items },
  };
}
