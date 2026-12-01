// URL-synced view state for the Models list (`?group=&sort=&dir=&q=`), omitting defaults.

export type ModelSortKey = 'name' | 'arch' | 'classes' | 'bytes' | 'map50_95' | 'map50' | 'source' | 'created';
export type Dir = 'asc' | 'desc';

export interface ModelListState {
  group: string;
  sort: ModelSortKey;
  dir: Dir;
  q: string;
}

const SORTS: readonly ModelSortKey[] = ['name', 'arch', 'classes', 'bytes', 'map50_95', 'map50', 'source', 'created'];
const TEXT_SORTS: ReadonlySet<ModelSortKey> = new Set(['name', 'arch', 'source']);

export const DEFAULT_STATE: ModelListState = { group: 'all', sort: 'map50_95', dir: 'desc', q: '' };

/** Reads view state from URL query params; unknown sort/dir fall back to defaults. */
export function readState(query: URLSearchParams): ModelListState {
  const rawSort = query.get('sort');
  const rawDir = query.get('dir');
  const sort: ModelSortKey = rawSort && SORTS.includes(rawSort as ModelSortKey) ? (rawSort as ModelSortKey) : 'map50_95';
  const dir: Dir = rawDir === 'asc' || rawDir === 'desc' ? rawDir : TEXT_SORTS.has(sort) ? 'asc' : 'desc';
  return {
    group: query.get('group')?.trim() || 'all',
    sort,
    dir,
    q: (query.get('q') ?? '').replace(/[\r\n]+/g, ''),
  };
}

/** Serializes `s` to a query string with defaults omitted. */
export function writeState(s: ModelListState): string {
  const q = new URLSearchParams();
  if (s.group && s.group !== 'all') q.set('group', s.group);
  if (s.q) q.set('q', s.q);
  if (s.sort !== 'map50_95' || s.dir !== 'desc') {
    q.set('sort', s.sort);
    q.set('dir', s.dir);
  }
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
