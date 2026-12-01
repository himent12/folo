// @vitest-environment happy-dom
import { createRoot, flush as flushSync, signal } from 'fw';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { hub } from '$lib/api/index';
import { Resource } from '$lib/api/resource';
import { datasetPresence, type DatasetPresence } from './newDatasets';

type List = { id: string }[];
interface Call { resolve: (v: List) => void; reject: (e: unknown) => void; }

let stops: Array<() => void> = [];
let prevMode: typeof hub.mode;

function setup(initial: string[]) {
  const calls: Call[] = [];
  const ids = signal<string[]>(initial);
  let presence!: (id: string) => DatasetPresence;
  const stop = createRoot((dispose) => {
    const datasets = new Resource<List>(() => new Promise<List>((resolve, reject) => { calls.push({ resolve, reject }); }), { poll: 5000 });
    presence = datasetPresence(datasets, () => ids.get());
    return dispose;
  });
  stops.push(stop);
  flushSync();
  const last = () => calls.at(-1)!;
  const settle = (ms = 0) => vi.advanceTimersByTimeAsync(ms);
  return {
    calls,
    ids,
    last,
    settle,
    at: (id: string) => (flushSync(), presence(id)),
    ok: async (list: string[]) => { last().resolve(list.map((id) => ({ id }))); await settle(); },
    fail: async () => { last().reject(new Error('503')); await settle(); },
  };
}

describe('datasetPresence', () => {
  beforeEach(() => {
    stops = [];
    prevMode = hub.mode;
    vi.useFakeTimers();
    hub.mode = 'mock';
  });
  afterEach(() => {
    while (stops.length) stops.pop()!();
    hub.mode = prevMode;
    vi.useRealTimers();
  });

  it('is unknown while the first read is delayed, then registered by it; removed only by a read sent after', async () => {
    const t = setup([]);
    await t.settle();
    t.ids.set(['ds_a', 'ds_b']);
    expect([t.at('ds_a'), t.at('ds_b'), t.calls.length]).toEqual(['unknown', 'unknown', 1]);
    await t.ok(['ds_a']);
    expect([t.at('ds_a'), t.at('ds_b'), t.calls.length]).toEqual(['registered', 'unknown', 2]);
    await t.ok(['ds_a']);
    expect(t.at('ds_b')).toBe('removed');
  });

  it('is registered by the first list that has the id, with no read after it', async () => {
    const t = setup(['ds_a']);
    await t.settle();
    expect(t.calls).toHaveLength(1);
    await t.ok(['ds_a', 'ds_b']);
    expect([t.at('ds_a'), t.calls.length]).toEqual(['registered', 1]);
    t.ids.set(['ds_a', 'ds_b']);
    expect(t.at('ds_b')).toBe('registered');
    await t.settle();
    expect(t.calls).toHaveLength(1);
  });

  it('stays unknown when the first read fails, and the poll settles it', async () => {
    const t = setup(['ds_a']);
    await t.settle();
    for (const c of t.calls) c.reject(new Error('503'));
    await t.settle();
    expect(t.at('ds_a')).toBe('unknown');
    await t.settle(5000);
    await t.ok(['ds_a']);
    expect(t.at('ds_a')).toBe('registered');
  });

  it('says removed once the dataset leaves the list while the page is open', async () => {
    const t = setup(['ds_a']);
    await t.settle();
    await t.ok(['ds_a']);
    expect(t.at('ds_a')).toBe('registered');
    await t.settle(5000);
    expect(t.at('ds_a')).toBe('registered');
    const polls = t.calls.length;
    await t.ok([]);
    expect([t.at('ds_a'), t.calls.length]).toEqual(['removed', polls]);
  });

  it('never calls a new id removed when the read for it fails', async () => {
    const t = setup(['ds_old']);
    await t.settle();
    await t.ok([]);
    await t.ok([]);
    expect(t.at('ds_old')).toBe('removed');
    const before = t.calls.length;
    t.ids.set(['ds_new']);
    flushSync();
    expect(t.calls.length).toBe(before + 1);
    await t.fail();
    expect(t.at('ds_new')).toBe('unknown');
    await t.settle(5000);
    expect(t.calls.length).toBe(before + 2);
    await t.settle(5000);
    expect(t.calls.length).toBe(before + 2);
    await t.ok(['ds_new']);
    expect(t.at('ds_new')).toBe('registered');
  });

  it('does not count an answer to a read sent before the id was learned', async () => {
    const t = setup([]);
    await t.settle();
    await t.ok([]);
    await t.settle(5000);
    const early = t.last();
    t.ids.set(['ds_new']);
    flushSync();
    expect(t.last()).toBe(early);
    early.resolve([]);
    await t.settle();
    expect(t.at('ds_new')).toBe('unknown');
    expect(t.last()).not.toBe(early);
    await t.ok(['ds_new']);
    expect(t.at('ds_new')).toBe('registered');
  });

  it('keeps what the last good answer said when a later read fails', async () => {
    const t = setup(['ds_a', 'ds_b']);
    await t.settle();
    await t.ok(['ds_a']);
    await t.ok(['ds_a']);
    expect([t.at('ds_a'), t.at('ds_b')]).toEqual(['registered', 'removed']);
    await t.settle(5000);
    await t.fail();
    expect([t.at('ds_a'), t.at('ds_b')]).toEqual(['registered', 'removed']);
  });
});
