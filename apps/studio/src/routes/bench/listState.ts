// Benchmarks list URL query state (source/status filter, sort, search) and return-query restoration.
import { cleanQuery, copyParams, createReturnMemory, emptySummaryText, readEnum } from '../routeUi';

export type BenchFilter = 'all' | 'dataset' | 'label_job' | 'generated' | 'active';
export type BenchSortKey = 'name' | 'source' | 'images' | 'classes' | 'conditions' | 'entries' | 'leader' | 'created';
export type Dir = 'asc' | 'desc';
export interface BenchListState extends Record<string, unknown> { filter: BenchFilter; sort: BenchSortKey; dir: Dir; q: string; }

const FILTERS: readonly BenchFilter[] = ['all', 'dataset', 'label_job', 'generated', 'active'];
const SORTS: readonly BenchSortKey[] = ['name', 'source', 'images', 'classes', 'conditions', 'entries', 'leader', 'created'];
const TEXT_SORTS = new Set<BenchSortKey>(['name', 'source']);
const FILTER_LABELS: Record<Exclude<BenchFilter, 'all'>, string> = { dataset: 'dataset', label_job: 'labeling-job', generated: 'generated', active: 'running' };
export const DEFAULT_STATE: BenchListState = { filter: 'all', sort: 'created', dir: 'desc', q: '' };

export function readState(query: URLSearchParams): BenchListState {
  const sort = readEnum(query.get('sort'), SORTS, 'created');
  return { filter: readEnum(query.get('source'), FILTERS, 'all'), sort, dir: readEnum(query.get('dir'), ['asc', 'desc'] as const, TEXT_SORTS.has(sort) ? 'asc' : 'desc'), q: cleanQuery(query) };
}

export function writeState(s: BenchListState, preserve?: URLSearchParams): string {
  const q = copyParams(preserve, ['source', 'sort', 'dir', 'q']);
  if (s.filter !== 'all') q.set('source', s.filter);
  if (s.q) q.set('q', s.q);
  if (s.sort !== 'created' || s.dir !== 'desc') (q.set('sort', s.sort), q.set('dir', s.dir));
  return q.toString();
}

export const emptyFilterSummary = (s: Pick<BenchListState, 'filter' | 'q'>): string =>
  emptySummaryText(s.filter === 'all' ? null : FILTER_LABELS[s.filter], s.q.trim(), 'benchmarks', 'right now.', 'Try another source or search term.');

const mem = createReturnMemory();
export const leftForBench = mem.leave, returnQuery = mem.restore;
