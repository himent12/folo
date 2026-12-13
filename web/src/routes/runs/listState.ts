// URL-synced Runs list view state (filter, search, sort, Compare selection), stable sorting, and Compare hints.
import { runProgress, trainingSeconds } from '$lib/api/progress';
import type { Run, RunStatus } from '$lib/api/types';
import { cleanQuery, createReturnMemory, emptySummaryText, finite, readEnum, sortByKey } from '../routeUi';

export const COMPARE_MIN = 2, COMPARE_MAX = 4, COMPARE_CAP_TIP = `Compare up to ${COMPARE_MAX} runs`;

export const compareHint = (n: number): string =>
  n === 0 ? `Select ${COMPARE_MIN}–${COMPARE_MAX} runs to compare`
  : n < COMPARE_MIN ? `Select one more run to compare · ${COMPARE_MIN}–${COMPARE_MAX} runs`
  : n < COMPARE_MAX ? `${n} selected · up to ${COMPARE_MAX - n} more`
  : `${n} selected (the maximum)`;
export const compareReason = (n: number): string | null => (n < COMPARE_MIN ? compareHint(n) : null);

export type Filter = 'all' | 'active' | 'completed' | 'failed';
export const groups: Record<Filter, RunStatus[]> = {
  all: ['queued', 'running', 'stopping', 'stopped', 'completed', 'failed'],
  active: ['queued', 'running', 'stopping'],
  completed: ['completed', 'stopped'],
  failed: ['failed'],
};
export type SortKey = 'created' | 'map' | 'progress' | 'duration';
export type Dir = 'asc' | 'desc';
export interface ListState extends Record<string, unknown> { filter: Filter; q: string; sort: SortKey; dir: Dir; sel: string[]; }

const SORTS: readonly SortKey[] = ['created', 'map', 'progress', 'duration'];
const FILTERS: readonly Filter[] = ['all', 'active', 'completed', 'failed'];
const FILTER_LABELS: Record<Exclude<Filter, 'all'>, string> = { active: 'active', completed: 'finished', failed: 'failed' };
export const DEFAULT_STATE: ListState = { filter: 'all', q: '', sort: 'created', dir: 'desc', sel: [] };

export const emptyFilterSummary = (s: Pick<ListState, 'filter' | 'q'>): string =>
  emptySummaryText(s.filter === 'all' ? null : FILTER_LABELS[s.filter], s.q.trim(), 'runs', 'right now.', 'Try another status filter or search term.');

const uniqueSelection = (ids: readonly string[]) => [...new Set(ids.filter(Boolean))].slice(0, COMPARE_MAX);

export const readState = (query: URLSearchParams): ListState => ({
  filter: readEnum(query.get('status'), FILTERS, 'all'),
  q: cleanQuery(query),
  sort: readEnum(query.get('sort'), SORTS, 'created'),
  dir: readEnum(query.get('dir'), ['asc', 'desc'] as const, 'desc'),
  sel: uniqueSelection((query.get('sel') ?? '').split(',')),
});

export function writeState(s: ListState): string {
  const q = new URLSearchParams();
  if (s.filter !== 'all') q.set('status', s.filter);
  if (s.q) q.set('q', s.q);
  if (s.sort !== 'created' || s.dir !== 'desc') (q.set('sort', s.sort), q.set('dir', s.dir));
  const sel = uniqueSelection(s.sel);
  if (sel.length) q.set('sel', sel.join(','));
  return q.toString().replaceAll('%2C', ',');
}

const sortKeyOf = (r: Run, by: SortKey, now: number): number | null =>
  finite(by === 'created' ? Date.parse(r.created) : by === 'map' ? r.best?.map50_95 : by === 'progress' ? runProgress(r) : trainingSeconds(r, now));

export const sortRuns = (runs: readonly Run[], by: SortKey, dir: Dir, now = Date.now()): Run[] =>
  sortByKey(runs, (r) => sortKeyOf(r, by, now), dir, () => 0);

const mem = createReturnMemory();
export const leftForRun = mem.leave, returnQuery = mem.restore;
