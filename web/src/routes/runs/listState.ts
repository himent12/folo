// URL-synced Runs list view state (filter, search, sort, Compare selection), stable sorting, and Compare hints.
import { runProgress, trainingSeconds } from '$lib/api/progress';
import type { Run, RunStatus } from '$lib/api/types';

export const COMPARE_MIN = 2;
export const COMPARE_MAX = 4;
export const COMPARE_CAP_TIP = `Compare up to ${COMPARE_MAX} runs`;

/** Visible compare selection prerequisite line for `n` selected runs. */
export function compareHint(n: number): string {
  if (n === 0) return `Select ${COMPARE_MIN}–${COMPARE_MAX} runs to compare`;
  if (n < COMPARE_MIN) return `Select one more run to compare · ${COMPARE_MIN}–${COMPARE_MAX} runs`;
  if (n < COMPARE_MAX) return `${n} selected · up to ${COMPARE_MAX - n} more`;
  return `${n} selected (the maximum)`;
}

/** Why Compare is disabled, or null once it can run. */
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

export interface ListState {
  filter: Filter;
  q: string;
  sort: SortKey;
  dir: Dir;
  sel: string[];
}

const SORTS: SortKey[] = ['created', 'map', 'progress', 'duration'];
const FILTER_LABELS: Record<Exclude<Filter, 'all'>, string> = { active: 'active', completed: 'finished', failed: 'failed' };
export const DEFAULT_STATE: ListState = { filter: 'all', q: '', sort: 'created', dir: 'desc', sel: [] };

/** Describes active filters when 0 runs match for empty-state recovery. */
export function emptyFilterSummary(s: Pick<ListState, 'filter' | 'q'>): string {
  const term = s.q.trim();
  const status = s.filter === 'all' ? null : FILTER_LABELS[s.filter];
  if (status && term) return `No ${status} runs match "${term}".`;
  if (status) return `No ${status} runs right now.`;
  if (term) return `No runs match "${term}".`;
  return 'Try another status filter or search term.';
}

const uniqueSelection = (ids: readonly string[]) => [...new Set(ids.filter(Boolean))].slice(0, COMPARE_MAX);

/** Parses URL query into `ListState`, falling back to defaults for unknown values. */
export function readState(query: URLSearchParams): ListState {
  const [status, sort, dir] = [query.get('status'), query.get('sort'), query.get('dir')];
  return {
    filter: status && Object.hasOwn(groups, status) ? (status as Filter) : 'all',
    q: (query.get('q') ?? '').replace(/[\r\n]+/g, ''),
    sort: sort && SORTS.includes(sort as SortKey) ? (sort as SortKey) : 'created',
    dir: dir === 'asc' || dir === 'desc' ? dir : 'desc',
    sel: uniqueSelection((query.get('sel') ?? '').split(',')),
  };
}

/** Serializes `ListState` into URL query parameters, omitting defaults. */
export function writeState(s: ListState): string {
  const q = new URLSearchParams();
  if (s.filter !== 'all') q.set('status', s.filter);
  if (s.q) q.set('q', s.q);
  if (s.sort !== 'created' || s.dir !== 'desc') (q.set('sort', s.sort), q.set('dir', s.dir));
  const sel = uniqueSelection(s.sel);
  if (sel.length) q.set('sel', sel.join(','));
  return q.toString().replaceAll('%2C', ',');
}

function sortKeyOf(r: Run, by: SortKey, now: number): number | null {
  const v = by === 'created' ? Date.parse(r.created) : by === 'map' ? (r.best ? r.best.map50_95 : null) : by === 'progress' ? runProgress(r) : trainingSeconds(r, now);
  return v !== null && Number.isFinite(v) ? v : null;
}

/** Stable sort of `runs` by `by` and `dir`, placing null/non-finite keys last in either direction. */
export function sortRuns(runs: readonly Run[], by: SortKey, dir: Dir, now = Date.now()): Run[] {
  const sign = dir === 'asc' ? 1 : -1;
  return runs
    .map((r, i) => ({ r, i, k: sortKeyOf(r, by, now) }))
    .sort((a, b) => (a.k === null ? (b.k === null ? a.i - b.i : 1) : b.k === null ? -1 : (a.k - b.k) * sign || a.i - b.i))
    .map((x) => x.r);
}

let leftFor: { entry: number; query: string } | null = null;

/** Records the list query when leaving for a run page at history `entry`. */
export function leftForRun(entry: number, query: string): void {
  leftFor = { entry, query };
}

/** Returns the saved query once when opening a bare `/runs` immediately after that run page. */
export function returnQuery(entry: number, query: URLSearchParams): string | null {
  const l = leftFor;
  leftFor = null;
  return l && l.query && !query.toString() && entry === l.entry + 1 ? l.query : null;
}
