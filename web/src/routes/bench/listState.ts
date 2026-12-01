// Benchmarks list URL query state (source/status filter, sort, search) and return-query restoration.
export type BenchFilter = 'all' | 'dataset' | 'label_job' | 'generated' | 'active';
export type BenchSortKey = 'name' | 'source' | 'images' | 'classes' | 'conditions' | 'entries' | 'leader' | 'created';
export type Dir = 'asc' | 'desc';

export interface BenchListState {
  filter: BenchFilter;
  sort: BenchSortKey;
  dir: Dir;
  q: string;
}

const FILTERS: readonly BenchFilter[] = ['all', 'dataset', 'label_job', 'generated', 'active'];
const SORTS: readonly BenchSortKey[] = ['name', 'source', 'images', 'classes', 'conditions', 'entries', 'leader', 'created'];
const TEXT_SORTS: ReadonlySet<BenchSortKey> = new Set(['name', 'source']);
const FILTER_LABELS: Record<Exclude<BenchFilter, 'all'>, string> = {
  dataset: 'dataset',
  label_job: 'labeling-job',
  generated: 'generated',
  active: 'running',
};
const OWN_KEYS = new Set(['source', 'sort', 'dir', 'q']);

export const DEFAULT_STATE: BenchListState = { filter: 'all', sort: 'created', dir: 'desc', q: '' };

export function readState(query: URLSearchParams): BenchListState {
  const rawFilter = query.get('source');
  const rawSort = query.get('sort');
  const rawDir = query.get('dir');
  const sort: BenchSortKey = rawSort && SORTS.includes(rawSort as BenchSortKey) ? (rawSort as BenchSortKey) : 'created';
  return {
    filter: rawFilter && FILTERS.includes(rawFilter as BenchFilter) ? (rawFilter as BenchFilter) : 'all',
    sort,
    dir: rawDir === 'asc' || rawDir === 'desc' ? rawDir : TEXT_SORTS.has(sort) ? 'asc' : 'desc',
    q: (query.get('q') ?? '').replace(/[\r\n]+/g, ''),
  };
}

export function writeState(s: BenchListState, preserve?: URLSearchParams): string {
  const q = new URLSearchParams();
  if (preserve) for (const [k, v] of preserve.entries()) if (!OWN_KEYS.has(k)) q.append(k, v);
  if (s.filter !== 'all') q.set('source', s.filter);
  if (s.q) q.set('q', s.q);
  if (s.sort !== 'created' || s.dir !== 'desc') {
    q.set('sort', s.sort);
    q.set('dir', s.dir);
  }
  return q.toString();
}

export function emptyFilterSummary(s: Pick<BenchListState, 'filter' | 'q'>): string {
  const term = s.q.trim();
  const kind = s.filter === 'all' ? null : FILTER_LABELS[s.filter];
  if (kind && term) return `No ${kind} benchmarks match "${term}".`;
  if (kind) return `No ${kind} benchmarks right now.`;
  if (term) return `No benchmarks match "${term}".`;
  return 'Try another source or search term.';
}

let leftFor: { entry: number; query: string } | null = null;
export const leftForBench = (entry: number, query: string): void => { leftFor = query ? { entry, query } : null; };
export function returnQuery(entry: number, query: URLSearchParams): string | null {
  const l = leftFor;
  leftFor = null;
  return l && l.query && !query.toString() && entry === l.entry + 1 ? l.query : null;
}
