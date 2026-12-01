// URL-synced list state (`?group=&sort=&dir=&q=`) and CSV/JSON export payload builder for Models (`#/models`).
import type { Model } from '$lib/api/types';
import type { ScoreContext } from '$lib/scoreSummary';
import type { CsvCell } from '$lib/tableExport';

export type ModelSortKey = 'name' | 'arch' | 'classes' | 'bytes' | 'map50_95' | 'map50' | 'source' | 'created';
export type Dir = 'asc' | 'desc';

export interface ModelListState { group: string; sort: ModelSortKey; dir: Dir; q: string; }
export interface ExportModelGroup { key: string; label: string; ctx: ScoreContext; ranked: boolean; rows: readonly Model[]; }
export interface ModelsExportPayload { filenameBase: string; headers: string[]; rows: CsvCell[][]; json: unknown; }

const SORTS: readonly ModelSortKey[] = ['name', 'arch', 'classes', 'bytes', 'map50_95', 'map50', 'source', 'created'];
const TEXT_SORTS: ReadonlySet<ModelSortKey> = new Set(['name', 'arch', 'source']);
const HEADERS = ['group', 'dataset', 'split', 'ranked', 'mark', 'id', 'name', 'arch', 'imgsz', 'params', 'classes', 'bytes', 'map50_95', 'map50', 'source_run', 'created'] as const;

export const DEFAULT_STATE: ModelListState = { group: 'all', sort: 'map50_95', dir: 'desc', q: '' };

/** Reads view state from URL query params; unknown sort/dir fall back to defaults. */
export function readState(query: URLSearchParams): ModelListState {
  const rawSort = query.get('sort');
  const rawDir = query.get('dir');
  const sort: ModelSortKey = rawSort && SORTS.includes(rawSort as ModelSortKey) ? (rawSort as ModelSortKey) : 'map50_95';
  const dir: Dir = rawDir === 'asc' || rawDir === 'desc' ? rawDir : TEXT_SORTS.has(sort) ? 'asc' : 'desc';
  return { group: query.get('group')?.trim() || 'all', sort, dir, q: (query.get('q') ?? '').replace(/[\r\n]+/g, '') };
}

/** Serializes `s` to a query string with defaults omitted. */
export function writeState(s: ModelListState): string {
  const q = new URLSearchParams();
  if (s.group && s.group !== 'all') q.set('group', s.group);
  if (s.q) q.set('q', s.q);
  if (s.sort !== 'map50_95' || s.dir !== 'desc') { q.set('sort', s.sort); q.set('dir', s.dir); }
  return q.toString();
}

/** Describes active filters when 0 models match. */
export function emptyFilterSummary(s: Pick<ModelListState, 'group' | 'q'>, groupLabel?: string | null): string {
  const term = s.q.trim();
  const hasGroup = s.group !== 'all';
  if (hasGroup && term) return groupLabel ? `No models in ${groupLabel} match "${term}".` : `No models match the selected group filter and "${term}".`;
  if (hasGroup) return groupLabel ? `No models in ${groupLabel} right now.` : 'No models match the selected group filter.';
  return term ? `No models match "${term}".` : 'Try another dataset or search term.';
}

let leftFor: { entry: number; query: string } | null = null;

/** Remembers the list's query when navigating into a model page so Escape restores it. */
export function leftForModel(entry: number, query: string): void {
  leftFor = query ? { entry, query } : null;
}

/** Restores the remembered query once when returning to bare `/models` immediately after that model page. */
export function returnQuery(entry: number, query: URLSearchParams): string | null {
  const l = leftFor;
  leftFor = null;
  return l && l.query && !query.toString() && entry === l.entry + 1 ? l.query : null;
}

/** Builds CSV/JSON export payloads for the grouped Models list, preserving active group filter and sort order. */
export function modelsExport(groups: readonly ExportModelGroup[], bestMarks: ReadonlyMap<string, string>, sourceName: (m: Model) => string): ModelsExportPayload {
  const items: Record<(typeof HEADERS)[number], CsvCell>[] = [];
  const rows: CsvCell[][] = [];
  for (const g of groups) {
    for (const m of g.rows) {
      const item: Record<(typeof HEADERS)[number], CsvCell> = {
        group: g.label, dataset: g.ctx.datasetName ?? null, split: g.ctx.split ?? null, ranked: g.ranked, mark: bestMarks.get(m.id) ?? null,
        id: m.id, name: m.name, arch: m.arch, imgsz: m.imgsz, params: m.params, classes: m.classes.length, bytes: m.bytes,
        map50_95: m.metrics?.map50_95 ?? null, map50: m.metrics?.map50 ?? null, source_run: sourceName(m) || null, created: m.created,
      };
      items.push(item);
      rows.push(HEADERS.map((h) => item[h]));
    }
  }
  return { filenameBase: 'folo-models', headers: [...HEADERS], rows, json: { count: items.length, groups: groups.length, models: items } };
}
