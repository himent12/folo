// URL query-param state sync (`?status=&q=`) and return-query restoration for the Labeling jobs list.
import { cleanQuery, copyParams, createReturnMemory, emptySummaryText, readEnum } from '../routeUi';

export type LabelFilter = 'all' | 'active' | 'failed' | 'idle';
export interface LabelListState extends Record<string, unknown> { filter: LabelFilter; q: string; }

const FILTERS: readonly LabelFilter[] = ['all', 'active', 'failed', 'idle'];
const FILTER_LABELS: Record<Exclude<LabelFilter, 'all'>, string> = { active: 'labeling', failed: 'failed', idle: 'idle' };
export const DEFAULT_STATE: LabelListState = { filter: 'all', q: '' };

export const readState = (query: URLSearchParams): LabelListState => ({ filter: readEnum(query.get('status'), FILTERS, 'all'), q: cleanQuery(query) });

export function writeState(s: LabelListState, preserve?: URLSearchParams): string {
  const q = copyParams(preserve, ['status', 'q']);
  if (s.filter !== 'all') q.set('status', s.filter);
  if (s.q) q.set('q', s.q);
  return q.toString();
}

export const emptyFilterSummary = (s: Pick<LabelListState, 'filter' | 'q'>): string =>
  emptySummaryText(s.filter === 'all' ? null : FILTER_LABELS[s.filter], s.q.trim(), 'labeling jobs', 'right now.', 'Try another status or search term.');

const mem = createReturnMemory();
export const leftForLabelJob = mem.leave, returnQuery = mem.restore;
