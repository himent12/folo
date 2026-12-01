// @vitest-environment happy-dom
import { flush as flushSync } from 'fw';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { ApiError, type Api, type BenchEventHandlers } from './client';
import { hub } from './index';
import { STREAM_GRACE_MS } from './live';
import { applyById, LiveBench, RESYNC_MS } from './liveBench';
import { MockApi } from './mock';
import { deferred, root, saveHub, teardownApi, tick } from './testHelpers.testing';
import type { Bench, BenchEntry, BenchLoop } from './types';

const entry = (id: string, status: BenchEntry['status'], total: number | null = null, created = '2026-11-09T10:00:00Z'): BenchEntry =>
  ({ id, bench_id: 'bn_1', name: id, status, created, score: total === null ? null : { total, partial: false, axes: [] }, progress: { done: 0, total: 10, condition: null, severity: null } }) as unknown as BenchEntry;
const loop = (id: string, created: string, status: BenchLoop['status'] = 'running'): BenchLoop => ({ id, bench_id: 'bn_1', name: id, status, created }) as unknown as BenchLoop;
const bench = (name: string, entries = 0): Bench => ({ id: 'bn_1', name, entries }) as unknown as Bench;

describe('applyById', () => {
  it('replaces in place, removes, and adds new ones at the end', () => {
    const out = applyById([entry('a', 'done'), entry('b', 'running'), entry('c', 'failed')], [['b', entry('b', 'done')], ['c', null], ['d', entry('d', 'queued')]]);
    expect(out.map((e) => `${e.id} ${e.status}`)).toEqual(['a done', 'b done', 'd queued']);
  });
});

describe('LiveBench ordering', () => {
  let handlers: BenchEventHandlers = {};
  let entries = deferred<BenchEntry[]>();
  let snapshot: Bench = bench('first');
  const loads = vi.fn();

  beforeEach(() => {
    saveHub();
    vi.useFakeTimers();
    entries = deferred<BenchEntry[]>();
    snapshot = bench('first');
    loads.mockReset();
    const fake: Partial<Api> = {
      mock: false,
      bench: () => Promise.resolve(snapshot),
      benchEntries: () => (loads(), entries.promise),
      benchLoops: () => Promise.resolve([loop('l1', '2026-11-01T00:00:00Z', 'done')]),
      benchEvents: (_id, h) => ((handlers = h), () => {}),
    };
    hub.api = fake as Api;
    hub.mode = 'live';
  });
  afterEach(teardownApi);

  function mount() {
    let live!: LiveBench;
    const stop = root(() => { live = new LiveBench(() => 'bn_1'); });
    flushSync();
    return { live, stop };
  }

  it('applies entry, loop and removal events heard during the load over its answer, in leaderboard order', async () => {
    const { live } = mount();
    expect(live.loading).toBe(true);
    handlers.entry?.(entry('b', 'done', 80));
    handlers.removed?.({ id: 'c' });
    handlers.loop?.(loop('l2', '2026-11-09T00:00:00Z'));
    entries.resolve([entry('a', 'done', 70), entry('b', 'running'), entry('c', 'failed')]);
    await tick();
    expect([live.loading, live.entries.map((e) => `${e.id} ${e.status}`), live.loops.map((l) => l.id)]).toEqual([false, ['b done', 'a done'], ['l2', 'l1']]);
  });

  it('keeps the benchmark of a `bench` event over an older snapshot, and loads the lists again after it', async () => {
    const { live } = mount();
    handlers.bench?.(bench('renamed', 3));
    entries.resolve([entry('a', 'done', 70)]);
    await tick();
    expect([live.bench?.name, loads.mock.calls.length]).toEqual(['renamed', 1]);
    entries = deferred<BenchEntry[]>();
    handlers.bench?.(bench('renamed', 4));
    handlers.bench?.(bench('renamed', 4));
    await tick(RESYNC_MS);
    entries.resolve([entry('a', 'done', 70), entry('z', 'queued')]);
    await tick();
    expect([loads.mock.calls.length, live.entries.map((e) => e.id)]).toEqual([2, ['a', 'z']]);
  });

  it("shows an action's answer, except for an entry the stream told of after the action began", async () => {
    const { live } = mount();
    entries.resolve([entry('a', 'running')]);
    await tick();
    let mark = live.mark();
    handlers.entry?.(entry('a', 'stopped'));
    live.putEntry(entry('a', 'stopping'), mark);
    expect(live.entries[0]?.status).toBe('stopped');
    mark = live.mark();
    live.putEntry(entry('n', 'queued', null, '2026-11-09T11:00:00Z'), mark);
    expect(live.entries.map((e) => e.id)).toEqual(['n', 'a']);
    live.dropEntry('n');
    expect(live.entries.map((e) => e.id)).toEqual(['a']);
  });

  it("keeps a bench event that arrived while an action was answered, over the action's older answer", async () => {
    const { live } = mount();
    entries.resolve([]);
    await tick();
    const answer = deferred<Bench>();
    const acting = live.act(() => answer.promise);
    handlers.bench?.(bench('from the stream'));
    answer.resolve(bench('from the answer'));
    await acting;
    expect(live.bench?.name).toBe('from the stream');
    await live.act(() => Promise.resolve(bench('saved')));
    expect(live.bench?.name).toBe('saved');
  });

  it('loads again when the stream opens and after a reconnect, and calls a stream lost only after the grace', async () => {
    const { live } = mount();
    entries.resolve([]);
    await tick();
    expect(loads).toHaveBeenCalledTimes(1);
    handlers.connection?.('open');
    await tick(RESYNC_MS);
    expect(loads).toHaveBeenCalledTimes(2);
    handlers.connection?.('reconnecting');
    await tick(RESYNC_MS);
    expect(loads).toHaveBeenCalledTimes(3);
    await tick(STREAM_GRACE_MS - RESYNC_MS - 1);
    expect(live.lost).toBeNull();
    await tick(1);
    expect(live.lost).not.toBeNull();
    handlers.connection?.('open');
    handlers.reconnect?.();
    await tick();
    expect([loads.mock.calls.length, live.lost]).toEqual([4, null]);
  });

  it('notices a benchmark deleted elsewhere: a 404 on a load shows it gone, closes its stream, clears timers, and ignores late events', async () => {
    const closes = vi.fn();
    const events = hub.api.benchEvents;
    hub.api.benchEvents = (id, h) => (events(id, h), closes);
    const { live } = mount();
    entries.resolve([entry('a', 'done', 70)]);
    await tick();
    expect(live.bench?.name).toBe('first');
    const gone = new ApiError(404, 'bench_not_found', 'No benchmark with id bn_1.');
    hub.api.bench = () => Promise.reject(gone);
    handlers.connection?.('reconnecting');
    await tick(RESYNC_MS);
    expect([live.error, live.bench, live.entries, live.connection, live.lost, vi.getTimerCount()]).toEqual([gone, undefined, [], 'idle', null, 0]);
    expect(closes).toHaveBeenCalledOnce();
    const n = loads.mock.calls.length;
    handlers.connection?.('reconnecting');
    handlers.bench?.(bench('zombie'));
    handlers.entry?.(entry('z', 'running'));
    await tick(60_000);
    expect([loads.mock.calls.length, live.bench, live.entries, live.lost]).toEqual([n, undefined, [], null]);
  });

  it('aborts in-flight requests and clears timers on unmount', async () => {
    const signals: (AbortSignal | undefined)[] = [];
    hub.api = { ...hub.api, bench: (_id, s) => (signals.push(s), new Promise(() => {})), benchEntries: (_id, s) => (signals.push(s), new Promise(() => {})), benchLoops: (_id, s) => (signals.push(s), new Promise(() => {})) } as Api;
    const { stop } = mount();
    handlers.connection?.('reconnecting');
    await tick();
    expect(signals).toHaveLength(3);
    expect(signals.every((s) => s && !s.aborted)).toBe(true);
    stop();
    expect([signals.every((s) => s?.aborted), vi.getTimerCount()]).toEqual([true, 0]);
  });

  it('clears all retry timers on teardown after overlapping failed resyncs', async () => {
    const { stop } = mount();
    entries.resolve([]);
    await tick();
    hub.api.bench = () => Promise.reject(new Error('flaky'));
    handlers.reconnect?.();
    handlers.reconnect?.();
    await tick();
    stop();
    expect(vi.getTimerCount()).toBe(0);
  });

  it('shows a first load that failed as the error, even after a bench event, never as an empty board', async () => {
    const { live } = mount();
    handlers.bench?.(bench('from the stream'));
    const down = new ApiError(500, 'internal', 'boom');
    entries = deferred<BenchEntry[]>();
    hub.api.benchEntries = () => Promise.reject(down);
    live.retry();
    flushSync();
    await tick();
    expect([live.error, live.bench, live.listed]).toEqual([down, undefined, false]);
    handlers.bench?.(bench('again'));
    expect(live.bench).toBeUndefined();
  });

  it('says so when the benchmark cannot be loaded, and loads again on retry', async () => {
    hub.api = { ...hub.api, bench: () => Promise.reject(new Error('gone')) } as Api;
    const { live } = mount();
    entries.resolve([]);
    await tick();
    expect(live.error).toBeInstanceOf(Error);
    expect(live.loading).toBe(false);
    hub.api = { ...hub.api, bench: () => Promise.resolve(bench('back')) } as Api;
    live.retry();
    flushSync();
    await tick();
    expect(live.bench?.name).toBe('back');
  });

  it('ignores a deferred act() response from the previous server when a new server has the same benchmark id', async () => {
    snapshot = bench('server-A');
    const { live } = mount();
    entries.resolve([]);
    await tick();
    expect(live.bench?.name).toBe('server-A');
    const saveA = deferred<Bench>();
    const pending = live.act(() => saveA.promise);
    snapshot = bench('server-B');
    entries = deferred<BenchEntry[]>();
    hub.epoch++;
    flushSync();
    entries.resolve([]);
    await tick();
    expect(live.bench?.name).toBe('server-B');
    saveA.resolve(bench('server-A-saved'));
    await pending;
    flushSync();
    expect(live.bench?.name).toBe('server-B');
    const saveB = deferred<Bench>();
    const pendingB = live.act(() => saveB.promise);
    hub.mode = 'connecting';
    saveB.resolve(bench('server-B-stale'));
    await pendingB;
    flushSync();
    expect(live.bench?.name).toBe('server-B');
  });

  it('tracks post-load resync network failures in resyncError without hiding the board, and clears on recovery', async () => {
    const { live } = mount();
    entries.resolve([]);
    await tick();
    expect([live.listed, live.error, live.resyncError]).toEqual([true, undefined, undefined]);
    const netErr = new ApiError(0, 'network', 'Failed to fetch');
    const spy = vi.spyOn(hub.api, 'benchEntries').mockRejectedValue(netErr);
    handlers.connection?.('reconnecting');
    await tick(RESYNC_MS + 10);
    expect([live.bench?.name, live.error, live.resyncError]).toEqual(['first', undefined, netErr]);
    spy.mockResolvedValue([]);
    await tick(1100);
    expect(live.resyncError).toBeUndefined();
    const [older, newer] = [deferred<BenchEntry[]>(), deferred<BenchEntry[]>()];
    let call = 0;
    spy.mockImplementation(() => (++call === 1 ? older.promise : newer.promise));
    handlers.reconnect?.();
    handlers.reconnect?.();
    newer.resolve([]);
    await tick();
    expect(live.resyncError).toBeUndefined();
    older.reject(netErr);
    await tick();
    expect(live.resyncError).toBeUndefined();
  });
});

describe('LiveBench with the mock', () => {
  afterEach(teardownApi);

  it('follows the running entry through its conditions, and the leaderboard when it finishes', async () => {
    saveHub();
    vi.useFakeTimers({ now: Date.parse('2026-11-09T12:00:00Z') });
    hub.api = new MockApi('normal', 0);
    hub.mode = 'mock';
    let live!: LiveBench;
    root(() => { live = new LiveBench(() => 'bn_3c90'); });
    flushSync();
    await tick(400);
    expect(live.bench?.name).toBe('Fasteners val');
    const run = () => live.entries.find((e) => e.id === 'be_f108')!;
    expect(run().status).toBe('running');
    const before = run().progress.done;
    await tick(5000);
    expect(run().progress.done).toBeGreaterThan(before);
    await tick(70_000);
    expect(run().status).toBe('done');
    const done = live.entries.filter((e) => e.status === 'done');
    const complete = done.filter((e) => !e.score!.partial);
    const partial = done.filter((e) => e.score!.partial);
    expect(done.map((e) => e.id)).toEqual([...complete, ...partial].map((e) => e.id));
    for (const g of [complete, partial]) expect(g.map((e) => e.score!.total)).toEqual([...g.map((e) => e.score!.total)].sort((a, b) => b - a));
    expect([done.find((e) => e.id === 'be_f108')!.score!.partial, live.bench?.entries]).toEqual([false, live.entries.length]);
  });
});
