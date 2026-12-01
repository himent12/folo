// URL query-param state sync (`?status=&q=`) and return-query restoration for the Labeling jobs list.
export type LabelFilter = 'all' | 'active' | 'failed' | 'idle';

export interface LabelListState {
  filter: LabelFilter;
  q: string;
}

const FILTERS: readonly LabelFilter[] = ['all', 'active', 'failed', 'idle'];
const FILTER_LABELS: Record<Exclude<LabelFilter, 'all'>, string> = { active: 'labeling', failed: 'failed', idle: 'idle' };

export const DEFAULT_STATE: LabelListState = { filter: 'all', q: '' };

export function readState(query: URLSearchParams): LabelListState {
  const raw = query.get('status');
  return {
    filter: raw && FILTERS.includes(raw as LabelFilter) ? (raw as LabelFilter) : 'all',
    q: (query.get('q') ?? '').replace(/[\r\n]+/g, ''),
  };
}

export function writeState(s: LabelListState, preserve?: URLSearchParams): string {
  const q = new URLSearchParams();
  if (preserve) {
    for (const [k, v] of preserve.entries()) if (k !== 'status' && k !== 'q') q.append(k, v);
  }
  if (s.filter !== 'all') q.set('status', s.filter);
  if (s.q) q.set('q', s.q);
  return q.toString();
}

export function emptyFilterSummary(s: Pick<LabelListState, 'filter' | 'q'>): string {
  const term = s.q.trim();
  const status = s.filter === 'all' ? null : FILTER_LABELS[s.filter];
  if (status && term) return `No ${status} labeling jobs match "${term}".`;
  if (status) return `No ${status} labeling jobs right now.`;
  if (term) return `No labeling jobs match "${term}".`;
  return 'Try another status or search term.';
}

let leftFor: { entry: number; query: string } | null = null;

export function leftForLabelJob(entry: number, query: string): void {
  leftFor = query ? { entry, query } : null;
}

export function returnQuery(entry: number, query: URLSearchParams): string | null {
  const l = leftFor;
  leftFor = null;
  return l && l.query && !query.toString() && entry === l.entry + 1 ? l.query : null;
}
