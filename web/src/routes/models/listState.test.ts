import { describe, expect, it } from 'vitest';
import { DEFAULT_STATE, emptyFilterSummary, leftForModel, readState, returnQuery, writeState } from './listState';

describe('the Models list state in the URL', () => {
  it('round-trips with defaults omitted and picks sensible default sort direction per column', () => {
    const s = { group: '~published', sort: 'bytes', dir: 'asc', q: 'folo-n' } as const;
    const q = writeState(s);
    expect(q).toBe('group=%7Epublished&q=folo-n&sort=bytes&dir=asc');
    expect(readState(new URLSearchParams(q))).toEqual(s);
    expect(writeState(DEFAULT_STATE)).toBe('');
    expect(readState(new URLSearchParams('sort=name'))).toEqual({ ...DEFAULT_STATE, sort: 'name', dir: 'asc' });
    expect(readState(new URLSearchParams('sort=bytes'))).toEqual({ ...DEFAULT_STATE, sort: 'bytes', dir: 'desc' });
    expect(readState(new URLSearchParams('group=%20%20&sort=unknown&dir=sideways'))).toEqual(DEFAULT_STATE);
    expect(readState(new URLSearchParams('group=%20~published%20&q=fo%0Alo'))).toEqual({ ...DEFAULT_STATE, group: '~published', q: 'folo' });
  });

  it.each([
    [{ group: '~published', q: 'zebra' }, 'Published weights', 'No models in Published weights match "zebra".'],
    [{ group: 'ds_missing:val', q: 'zebra' }, null, 'No models match the selected group filter and "zebra".'],
    [{ group: '~imported', q: '' }, 'Imported', 'No models in Imported right now.'],
    [{ group: 'ds_missing:val', q: '' }, null, 'No models match the selected group filter.'],
    [{ group: 'all', q: 'zebra' }, undefined, 'No models match "zebra".'],
    [{ group: 'all', q: '' }, undefined, 'Try another dataset or search term.'],
  ] as const)('summarizes empty filter state %o -> %s', (state, label, want) => {
    expect(emptyFilterSummary(state, label)).toBe(want);
  });

  it('restores the query once when returning from a model page to bare /models', () => {
    leftForModel(7, 'group=~published&q=coco');
    expect(returnQuery(8, new URLSearchParams())).toBe('group=~published&q=coco');
    expect(returnQuery(8, new URLSearchParams())).toBeNull();
    leftForModel(7, 'q=coco');
    expect(returnQuery(9, new URLSearchParams())).toBeNull();
  });
});
