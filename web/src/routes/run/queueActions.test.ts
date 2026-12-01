// Queue menu ordering, wait-time summation, removal copy, and deduplicated queue toasts.
import { afterEach, describe, expect, it } from 'vitest';
import { toast } from '$lib/ui/toast';
import { queueItems, queueToastKey, queueWait, REMOVE_LABEL, removedToast, removeDescription } from './queueActions';
import { clearToasts } from './testHelpers';

const labels = (...a: Parameters<typeof queueItems>) => queueItems(...a).map((i) => i.label);
const noop = () => {};

afterEach(() => clearToasts());

describe('queueActions', () => {
  it('builds canonical queue menu items in order with Remove destructive last', () => {
    expect(labels(2, 3, { name: 'live' }, noop, noop)).toEqual(['Start next', 'Move up', 'Move down', REMOVE_LABEL]);
    expect(labels(1, 2, { name: 'live' }, noop, noop)).toEqual(['Move down', REMOVE_LABEL]);
    expect(labels(2, 2, { name: 'live' }, noop, noop)).toEqual(['Start next', 'Move up', REMOVE_LABEL]);
    expect(labels(1, 1, null, noop, noop)).toEqual(['Start now', REMOVE_LABEL]);
    expect(queueItems(1, 1, null, noop, noop).at(-1)?.danger).toBe(true);
  });

  it('computes queueWait sums, unknown-part floors, and null when nothing is known', () => {
    expect(queueWait(420, [{ lo: 3000, hi: 3600 }])).toEqual({ lo: 3420, hi: 4020, known: true });
    expect(queueWait(undefined, [{ lo: 60, hi: 120 }])).toEqual({ lo: 60, hi: 120, known: true });
    expect(queueWait(420, [null])).toEqual({ lo: 420, hi: 420, known: false });
    expect(queueWait(null, [{ lo: 60, hi: 120 }])).toEqual({ lo: 60, hi: 120, known: false });
    expect(queueWait(null, [null])).toBeNull();
    expect(queueWait(undefined, [])).toBeNull();
  });

  it('matches removeDescription to started state and replaces only the same run’s queued toast', () => {
    expect(removeDescription({ started: null })).toMatch(/nothing is lost: it leaves the queue and the runs list/);
    expect(removeDescription({ started: '2026-11-07T06:00:03Z' })).toMatch(/keeps what it trained so far/);

    clearToasts();
    toast.success('Queued q-two', '1st in queue', undefined, { key: queueToastKey('run_q2') });
    toast.success('Queued q-three', '2nd in queue', undefined, { key: queueToastKey('run_q3') });
    removedToast({ id: 'run_q2', name: 'q-two' });
    expect(toast.items.map((t) => t.title)).toEqual(['Queued q-three', 'Removed q-two from the queue']);
  });
});
