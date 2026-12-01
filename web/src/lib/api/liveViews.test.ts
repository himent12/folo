// @vitest-environment happy-dom
// LiveLabelJob & LiveBench SSE reconciliation, pagination, frame batching, optimistic actions, 404/resync handling, and mock runs.
import { effect, flush } from 'fw';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { ApiError, type Api, type BenchEventHandlers, type LabelEventHandlers } from './client';
import { hub } from './index';
import { STREAM_GRACE_MS } from './live';
import { applyById, LiveBench, RESYNC_MS } from './liveBench';
import { applyChanges, LiveLabelJob, upsertImage } from './liveLabel';
import { MockApi } from './mock';
import { BATCH_MS } from './mock/label';
import { deferred, root, saveHub, teardownApi, tick } from './testHelpers.testing';
import type { Bench, BenchEntry, BenchLoop, LabelImage, LabelImagePage, LabelJob } from './types';

afterEach(teardownApi);

const img = (id: string, status: LabelImage['status'] = 'pending'): LabelImage =>
  ({ id, file: `${id}.jpg`, width: 640, height: 480, status, boxes: [], source: null, error: null });
const job = (status: LabelJob['status'], images = 3) =>
  ({ id: 'lb_1', name: 'j', status, counts: { images, pending: images, labeled: 0, failed: 0, boxes: 0 } }) as LabelJob;
const entry = (id: string, status: BenchEntry['status'], total: number | null = null, created = '2026-11-09T10:00:00Z'): BenchEntry =>
  ({ id, bench_id: 'bn_1', name: id, status, created, score: total === null ? null : { total, partial: false, axes: [] }, progress: { done: 0, total: 10, condition: null, severity: null } }) as unknown as BenchEntry;
const loop = (id: string, created: string, status: BenchLoop['status'] = 'running'): BenchLoop => ({ id, bench_id: 'bn_1', name: id, status, created }) as unknown as BenchLoop;
const bench = (name: string, entries = 0): Bench => ({ id: 'bn_1', name, entries }) as unknown as Bench;

describe('applyById, upsertImage, and applyChanges', () => {
  it('replaces in place, removes, appends new items in order, and merges bulk lists in one pass', () => {
    const list = [img('1'), img('2')];
    expect(upsertImage(list, img('2', 'labeled')).map((i) => `${i.id} ${i.status}`)).toEqual(['1 pending', '2 labeled']);
    expect(upsertImage(list, img('3')).map((i) => i.id)).toEqual(['1', '2', '3']);
    expect(list.map((i) => i.status)).toEqual(['pending', 'pending']);

    const changes = new Map<string, LabelImage | null>([['2', img('2', 'labeling')], ['1', null], ['4', img('4')]]);
    expect(applyChanges([img('1'), img('2'), img('3')], changes).map((i) => `${i.id} ${i.status}`)).toEqual(['2 labeling', '3 pending', '4 pending']);
    expect(applyChanges([img('1'), img('2')], [['5', img('5')], ['2', img('2', 'labeled')], ['4', img('4')], ['5', img('5', 'labeling')]]).map((i) => `${i.id} ${i.status}`)).toEqual(['1 pending', '2 labeled', '5 labeling', '4 pending']);
    expect(applyById([entry('a', 'done'), entry('b', 'running'), entry('c', 'failed')], [['b', entry('b', 'done')], ['c', null], ['d', entry('d', 'queued')]]).map((e) => `${e.id} ${e.status}`)).toEqual(['a done', 'b done', 'd queued']);

    let reads = 0;
    const counted = (i: LabelImage) => new Proxy(i, { get: (t, k) => (k === 'id' && reads++, Reflect.get(t, k)) });
    const bulkList = Array.from({ length: 10_000 }, (_, i) => counted(img(String(i))));
    const answer = Array.from({ length: 10_000 }, (_, i) => counted(img(String(i + 5_000), 'labeled')));
    const out = applyChanges(bulkList, answer.map((i) => [i.id, i] as const));
    expect([out.length, out[4_999]?.status, out[5_000]?.status, out.at(-1)?.id]).toEqual([15_000, 'pending', 'labeled', '14999']);
    expect(reads).toBeLessThan(100_000);
  });
});

describe('LiveLabelJob', () => {
  let handlers: LabelEventHandlers = {};
  let page = deferred<LabelImagePage>();
  let snapshot: LabelJob = job('idle');
  const loads = vi.fn();

  const resetFake = () => {
    page = deferred<LabelImagePage>();
    snapshot = job('idle');
    loads.mockReset();
    const fake: Partial<Api> = {
      mock: false,
      labelJob: () => Promise.resolve(snapshot),
      labelImages: () => (loads(), page.promise),
      labelLogs: () => Promise.resolve({ lines: [{ t: '2026-11-09T10:00:00Z', level: 'info', message: 'added 3 images' }] }),
      labelEvents: (_id, h) => ((handlers = h), () => {}),
    };
    hub.api = fake as Api;
    hub.mode = 'live';
  };
  beforeEach(() => { saveHub(); vi.useFakeTimers(); resetFake(); });

  const mount = () => { let live!: LiveLabelJob; const stop = root(() => { live = new LiveLabelJob(() => 'lb_1'); }); flush(); return { live, stop }; };
  const spyClose = () => { const closes = vi.fn(); const events = hub.api.labelEvents; hub.api.labelEvents = (id, h) => (events(id, h), closes); return closes; };

  it('merges in-flight SSE events, maintains append log ordering, reloads, and pages large/mutating jobs', async () => {
    const { live: l1, stop: s1 } = mount();
    expect(l1.loading).toBe(true);
    handlers.image?.(img('2', 'labeling'));
    handlers.removed?.({ id: '3' });
    handlers.job?.(job('running'));
    page.resolve({ total: 3, images: [img('1'), img('2'), img('3')] });
    await tick();
    expect([l1.loading, l1.job?.status, l1.images.map((i) => `${i.id} ${i.status}`), l1.logs.map((l) => l.message)]).toEqual([false, 'running', ['1 pending', '2 labeling'], ['added 3 images']]);

    const r0 = l1.logsLog.read(null);
    handlers.log?.({ t: '2026-11-09T10:00:05Z', level: 'info', message: 'b' });
    const r1 = l1.logsLog.read(r0.cursor);
    expect([r1.reset, r1.added.map((l) => l.message)]).toEqual([false, ['b']]);
    handlers.log?.({ t: '2026-11-09T10:00:01Z', level: 'info', message: 'a' });
    expect([l1.logsLog.read(r1.cursor).reset, l1.logs.map((l) => l.message)]).toEqual([true, ['added 3 images', 'a', 'b']]);

    page = deferred<LabelImagePage>();
    handlers.reload?.({});
    page.resolve({ total: 3, images: [img('1', 'labeled'), img('2'), img('3')] });
    await tick();
    expect([loads.mock.calls.length, l1.images.map((i) => `${i.id} ${i.status}`)]).toEqual([2, ['1 labeled', '2 pending', '3 pending']]);
    s1();

    const all = Array.from({ length: 2500 }, (_, i) => img(String(i + 1)));
    hub.api = { ...hub.api, labelImages: (_id: string, q: { offset?: number; limit?: number } = {}) => Promise.resolve({ total: all.length, images: all.slice(q.offset ?? 0, (q.offset ?? 0) + (q.limit ?? 100)) }) } as Api;
    const { live: l2, stop: s2 } = mount();
    await tick();
    expect([l2.images.length, l2.images.at(-1)?.id]).toEqual([2500, '2500']);
    s2();

    let server = Array.from({ length: 1001 }, (_, i) => img(String(i + 1)));
    let calls = 0;
    hub.api = {
      ...hub.api,
      labelImages: async (_id: string, q: { offset?: number; limit?: number } = {}) => {
        await Promise.resolve();
        const p = { total: server.length, images: server.slice(q.offset ?? 0, (q.offset ?? 0) + (q.limit ?? 100)) };
        if (++calls === 1) { server = server.filter((i) => i.id !== '5'); handlers.removed?.({ id: '5' }); }
        return p;
      },
    } as Api;
    const { live: l3 } = mount();
    await tick();
    expect([l3.images.length, l3.images.some((i) => i.id === '5'), l3.images.at(-1)?.id]).toEqual([1000, false, '1001']);
  });

  it('reconciles put/drop/act with SSE events, in-flight reloads, grace periods, and epoch switches', async () => {
    const { live: l1, stop: s1 } = mount();
    page.resolve({ total: 3, images: [img('1'), img('2'), img('3')] });
    await tick();
    let mark = l1.mark();
    handlers.removed?.({ id: '2' });
    l1.put([img('2'), img('4')], mark);
    expect(l1.images.map((i) => i.id)).toEqual(['1', '3', '4']);
    mark = l1.mark();
    handlers.image?.(img('1', 'labeling'));
    l1.put([img('1', 'labeled')], mark);
    expect(l1.images[0]?.status).toBe('labeling');
    l1.put([img('3', 'labeled')], l1.mark());
    expect(l1.images.map((i) => `${i.id} ${i.status}`)).toEqual(['1 labeling', '3 labeled', '4 pending']);

    page = deferred<LabelImagePage>();
    handlers.reload?.({});
    l1.put([img('1', 'labeled')], l1.mark());
    l1.drop('3');
    page.resolve({ total: 2, images: [img('1'), img('3')] });
    await tick();
    expect(l1.images.map((i) => `${i.id} ${i.status}`)).toEqual(['1 labeled']);

    const staleMark = l1.mark();
    page = deferred<LabelImagePage>();
    handlers.reload?.({});
    page.resolve({ total: 1, images: [img('1')] });
    await tick();
    l1.put([img('2')], staleMark);
    expect(l1.images.map((i) => i.id)).toEqual(['1']);
    const again = l1.mark();
    page = deferred<LabelImagePage>();
    handlers.reload?.({});
    l1.put([img('3')], again);
    expect(l1.images.map((i) => i.id)).toEqual(['1', '3']);
    page.resolve({ total: 1, images: [img('1')] });
    await tick();
    expect(l1.images.map((i) => i.id)).toEqual(['1']);

    const answer = deferred<LabelJob>();
    const acting = l1.act(() => answer.promise);
    handlers.job?.(job('stopping'));
    answer.resolve(job('running'));
    await acting;
    expect(l1.job?.status).toBe('stopping');
    await l1.act(() => Promise.resolve(job('idle')));
    expect(l1.job?.status).toBe('idle');

    const staleAct = deferred<LabelJob>();
    const act2 = l1.act(() => staleAct.promise);
    snapshot = { ...job('idle'), id: 'lb_1', name: 'new-server-job' };
    page = deferred<LabelImagePage>();
    hub.epoch += 1;
    flush();
    page.resolve({ total: 0, images: [] });
    await tick();
    expect(l1.job?.name).toBe('new-server-job');
    staleAct.resolve({ ...job('running'), id: 'lb_1', name: 'old-server-job' });
    await act2;
    expect([l1.job?.name, l1.job?.status]).toEqual(['new-server-job', 'idle']);
    s1();

    resetFake();
    const { live: l2 } = mount();
    page.resolve({ total: 1, images: [img('1')] });
    await tick();
    expect(loads).toHaveBeenCalledTimes(1);
    handlers.connection?.('open');
    await tick();
    expect(loads).toHaveBeenCalledTimes(2);
    handlers.connection?.('reconnecting');
    await tick(STREAM_GRACE_MS - 1);
    expect(l2.lost).toBeNull();
    await tick(1);
    expect(l2.lost).not.toBeNull();
    handlers.connection?.('open');
    handlers.reconnect?.();
    await tick();
    expect([loads.mock.calls.length, l2.lost]).toEqual([3, null]);
  });

  it('closes streams on 404 (on reconnect, initial load, or reload), rAF-batches bursts, and cleans up on unmount', async () => {
    const gone = new ApiError(404, 'label_job_not_found', 'No labeling job with id lb_1.');
    const c1 = spyClose();
    const { live: l1, stop: s1 } = mount();
    page.resolve({ total: 1, images: [img('1')] });
    await tick();
    handlers.connection?.('open');
    await tick();
    const asked1 = vi.fn(() => Promise.reject(gone));
    hub.api.labelJob = asked1;
    handlers.connection?.('reconnecting');
    handlers.connection?.('reconnecting');
    expect(asked1).toHaveBeenCalledOnce();
    await tick();
    expect([l1.error, l1.job, l1.images, l1.connection, c1.mock.calls.length]).toEqual([gone, undefined, [], 'idle', 1]);
    await tick(60_000);
    expect([asked1.mock.calls.length, l1.lost]).toEqual([1, null]);
    s1();

    resetFake();
    const c2 = spyClose();
    const asked2 = vi.fn(() => Promise.reject(gone));
    hub.api.labelJob = asked2;
    const { live: l2, stop: s2 } = mount();
    page.resolve({ total: 0, images: [] });
    await tick();
    expect([l2.error, l2.connection, c2.mock.calls.length]).toEqual([gone, 'idle', 1]);
    handlers.connection?.('reconnecting');
    handlers.job?.(job('running'));
    handlers.image?.(img('9'));
    await tick(60_000);
    expect([l2.job, l2.images, l2.connection, l2.lost, asked2.mock.calls.length]).toEqual([undefined, [], 'idle', null, 1]);
    s2();

    resetFake();
    const c3 = spyClose();
    const { live: l3, stop: s3 } = mount();
    page.resolve({ total: 1, images: [img('1')] });
    await tick();
    handlers.connection?.('open');
    await tick();
    const asked3 = vi.fn(() => Promise.reject(gone));
    hub.api.labelJob = asked3;
    handlers.reload?.({});
    await tick();
    expect([l3.error, l3.job, l3.images, c3.mock.calls.length]).toEqual([gone, undefined, [], 1]);
    handlers.job?.(job('running'));
    await tick(60_000);
    expect([asked3.mock.calls.length, l3.job]).toEqual([1, undefined]);
    s3();

    resetFake();
    let l4!: LiveLabelJob;
    let [imageUpdates, versionUpdates] = [0, 0];
    const s4 = root(() => {
      l4 = new LiveLabelJob(() => 'lb_1');
      effect(() => { void l4.images; imageUpdates++; });
      effect(() => { void l4.version; versionUpdates++; });
    });
    flush();
    page.resolve({ total: 3, images: [img('1'), img('2'), img('3')] });
    await tick(20);
    imageUpdates = versionUpdates = 0;
    handlers.image?.(img('1', 'labeling'));
    handlers.image?.(img('1', 'labeled'));
    handlers.image?.(img('2', 'labeled'));
    handlers.image?.(img('4', 'pending'));
    handlers.log?.({ t: '2026-11-09T10:00:05Z', level: 'info', message: 'l1' });
    handlers.log?.({ t: '2026-11-09T10:00:06Z', level: 'info', message: 'l2' });
    flush();
    expect([imageUpdates, versionUpdates]).toEqual([0, 0]);
    await tick(20);
    expect([imageUpdates, versionUpdates, l4.images.map((i) => `${i.id} ${i.status}`), l4.logs.slice(-2).map((l) => l.message)]).toEqual([1, 1, ['1 labeled', '2 labeled', '3 pending', '4 pending'], ['l1', 'l2']]);
    imageUpdates = 0;
    handlers.removed?.({ id: '2' });
    handlers.image?.(img('3', 'labeled'));
    handlers.image?.(img('5', 'pending'));
    await tick(20);
    expect([imageUpdates, l4.images.map((i) => `${i.id} ${i.status}`)]).toEqual([1, ['1 labeled', '3 labeled', '4 pending', '5 pending']]);
    handlers.image?.(img('1', 'pending'));
    l4.drop('5');
    expect(l4.images.map((i) => `${i.id} ${i.status}`)).toEqual(['1 pending', '3 labeled', '4 pending']);
    const [d1, d2] = [deferred<LabelImagePage>(), deferred<LabelImagePage>()];
    let n = 0;
    hub.api.labelImages = () => (n++ === 0 ? d1.promise : d2.promise);
    handlers.reload?.({});
    handlers.reload?.({});
    d1.promise.catch(() => {});
    d2.promise.catch(() => {});
    hub.api.labelJob = () => Promise.reject(new Error('flaky'));
    handlers.reload?.({});
    handlers.reload?.({});
    await tick();
    s4();
    expect(vi.getTimerCount()).toBe(0);

    resetFake();
    const signals: (AbortSignal | undefined)[] = [];
    hub.api = {
      ...hub.api,
      labelJob: (_id, s) => (signals.push(s), new Promise(() => {})),
      labelImages: (_id, _q, s) => (signals.push(s), new Promise(() => {})),
      labelLogs: (_id, _limit, s) => (signals.push(s), new Promise(() => {})),
    } as Api;
    const { stop: s5 } = mount();
    handlers.image?.(img('1', 'labeling'));
    handlers.connection?.('reconnecting');
    await tick();
    expect(signals).toHaveLength(4);
    expect(signals.every((s) => s && !s.aborted)).toBe(true);
    s5();
    expect([signals.every((s) => s?.aborted), vi.getTimerCount()]).toEqual([true, 0]);
  });

  it('follows a live mock labeling job as batches complete', async () => {
    vi.setSystemTime(Date.parse('2026-11-09T12:00:00Z'));
    hub.api = new MockApi('normal', 0);
    hub.mode = 'mock';
    let live!: LiveLabelJob;
    root(() => { live = new LiveLabelJob(() => 'lb_3f9a'); });
    flush();
    await tick(100);
    expect(live.images).toHaveLength(96);
    const done = live.job!.run!.done + live.job!.run!.failed;
    await tick(3 * BATCH_MS);
    expect(live.job!.run!.done + live.job!.run!.failed).toBe(done + 12);
    expect(live.images.filter((i) => i.status === 'labeled' || i.status === 'failed')).toHaveLength(done + 12);
    expect(live.images.filter((i) => i.status === 'labeling')).toHaveLength(12);
    expect(live.logs.some((l) => l.message.startsWith('call '))).toBe(true);
  });
});

describe('LiveBench', () => {
  let handlers: BenchEventHandlers = {};
  let entries = deferred<BenchEntry[]>();
  let snapshot: Bench = bench('first');
  const loads = vi.fn();

  const resetFake = () => {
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
  };
  beforeEach(() => { saveHub(); vi.useFakeTimers(); resetFake(); });

  const mount = () => { let live!: LiveBench; const stop = root(() => { live = new LiveBench(() => 'bn_1'); }); flush(); return { live, stop }; };

  it('merges in-flight SSE events in leaderboard order, coalesces resyncs, and reconciles putEntry/dropEntry/act', async () => {
    const { live: l1, stop: s1 } = mount();
    expect(l1.loading).toBe(true);
    handlers.entry?.(entry('b', 'done', 80));
    handlers.removed?.({ id: 'c' });
    handlers.loop?.(loop('l2', '2026-11-09T00:00:00Z'));
    entries.resolve([entry('a', 'done', 70), entry('b', 'running'), entry('c', 'failed')]);
    await tick();
    expect([l1.loading, l1.entries.map((e) => `${e.id} ${e.status}`), l1.loops.map((l) => l.id)]).toEqual([false, ['b done', 'a done'], ['l2', 'l1']]);
    s1();

    resetFake();
    const { live: l2, stop: s2 } = mount();
    handlers.bench?.(bench('renamed', 3));
    entries.resolve([entry('a', 'done', 70)]);
    await tick();
    expect([l2.bench?.name, loads.mock.calls.length]).toEqual(['renamed', 1]);
    entries = deferred<BenchEntry[]>();
    handlers.bench?.(bench('renamed', 4));
    handlers.bench?.(bench('renamed', 4));
    await tick(RESYNC_MS);
    entries.resolve([entry('a', 'done', 70), entry('z', 'queued')]);
    await tick();
    expect([loads.mock.calls.length, l2.entries.map((e) => e.id)]).toEqual([2, ['a', 'z']]);

    let mark = l2.mark();
    handlers.entry?.(entry('a', 'stopped'));
    l2.putEntry(entry('a', 'stopping'), mark);
    expect(l2.entries.find((e) => e.id === 'a')?.status).toBe('stopped');
    mark = l2.mark();
    l2.putEntry(entry('n', 'queued', null, '2026-11-09T11:00:00Z'), mark);
    expect(l2.entries.map((e) => e.id)).toContain('n');
    l2.dropEntry('n');
    expect(l2.entries.map((e) => e.id)).not.toContain('n');

    const answer = deferred<Bench>();
    const acting = l2.act(() => answer.promise);
    handlers.bench?.(bench('from the stream'));
    answer.resolve(bench('from the answer'));
    await acting;
    expect(l2.bench?.name).toBe('from the stream');
    await l2.act(() => Promise.resolve(bench('saved')));
    expect(l2.bench?.name).toBe('saved');

    const saveA = deferred<Bench>();
    const pendingA = l2.act(() => saveA.promise);
    snapshot = bench('server-B');
    entries = deferred<BenchEntry[]>();
    hub.epoch++;
    flush();
    entries.resolve([]);
    await tick();
    expect(l2.bench?.name).toBe('server-B');
    saveA.resolve(bench('server-A-saved'));
    await pendingA;
    flush();
    expect(l2.bench?.name).toBe('server-B');
    const saveB = deferred<Bench>();
    const pendingB = l2.act(() => saveB.promise);
    hub.mode = 'connecting';
    saveB.resolve(bench('server-B-stale'));
    await pendingB;
    flush();
    expect(l2.bench?.name).toBe('server-B');
    s2();
  });

  it('handles grace periods, 404 gone, initial/resync errors, retries, and clean abort/timer teardown', async () => {
    const { live: l1, stop: s1 } = mount();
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
    expect(l1.lost).toBeNull();
    await tick(1);
    expect(l1.lost).not.toBeNull();
    handlers.connection?.('open');
    handlers.reconnect?.();
    await tick();
    expect([loads.mock.calls.length, l1.lost]).toEqual([4, null]);

    const netErr = new ApiError(0, 'network', 'Failed to fetch');
    const spy = vi.spyOn(hub.api, 'benchEntries').mockRejectedValue(netErr);
    handlers.connection?.('reconnecting');
    await tick(RESYNC_MS + 10);
    expect([l1.bench?.name, l1.error, l1.resyncError]).toEqual(['first', undefined, netErr]);
    spy.mockResolvedValue([]);
    await tick(1100);
    expect(l1.resyncError).toBeUndefined();
    const [older, newer] = [deferred<BenchEntry[]>(), deferred<BenchEntry[]>()];
    let call = 0;
    spy.mockImplementation(() => (++call === 1 ? older.promise : newer.promise));
    handlers.reconnect?.();
    handlers.reconnect?.();
    newer.resolve([]);
    await tick();
    expect(l1.resyncError).toBeUndefined();
    older.reject(netErr);
    await tick();
    expect(l1.resyncError).toBeUndefined();
    s1();

    resetFake();
    const closes = vi.fn();
    const ev = hub.api.benchEvents;
    hub.api.benchEvents = (id, h) => (ev(id, h), closes);
    const { live: l2, stop: s2 } = mount();
    entries.resolve([entry('a', 'done', 70)]);
    await tick();
    const gone = new ApiError(404, 'bench_not_found', 'No benchmark with id bn_1.');
    hub.api.bench = () => Promise.reject(gone);
    handlers.connection?.('reconnecting');
    await tick(RESYNC_MS);
    expect([l2.error, l2.bench, l2.entries, l2.connection, l2.lost, vi.getTimerCount(), closes.mock.calls.length]).toEqual([gone, undefined, [], 'idle', null, 0, 1]);
    const nBefore = loads.mock.calls.length;
    handlers.connection?.('reconnecting');
    handlers.bench?.(bench('zombie'));
    handlers.entry?.(entry('z', 'running'));
    await tick(60_000);
    expect([loads.mock.calls.length, l2.bench, l2.entries, l2.lost]).toEqual([nBefore, undefined, [], null]);
    s2();

    resetFake();
    const { live: l3, stop: s3 } = mount();
    handlers.bench?.(bench('from the stream'));
    const down = new ApiError(500, 'internal', 'boom');
    hub.api.benchEntries = () => Promise.reject(down);
    l3.retry();
    flush();
    await tick();
    expect([l3.error, l3.bench, l3.listed]).toEqual([down, undefined, false]);
    handlers.bench?.(bench('again'));
    expect(l3.bench).toBeUndefined();
    hub.api.benchEntries = () => Promise.resolve([]);
    hub.api.bench = () => Promise.reject(new Error('gone'));
    l3.retry();
    flush();
    await tick();
    expect([l3.error instanceof Error, l3.loading]).toEqual([true, false]);
    hub.api.bench = () => Promise.resolve(bench('back'));
    l3.retry();
    flush();
    await tick();
    expect(l3.bench?.name).toBe('back');
    hub.api.bench = () => Promise.reject(new Error('flaky'));
    handlers.reconnect?.();
    handlers.reconnect?.();
    await tick();
    s3();
    expect(vi.getTimerCount()).toBe(0);

    resetFake();
    const signals: (AbortSignal | undefined)[] = [];
    hub.api = { ...hub.api, bench: (_id, s) => (signals.push(s), new Promise(() => {})), benchEntries: (_id, s) => (signals.push(s), new Promise(() => {})), benchLoops: (_id, s) => (signals.push(s), new Promise(() => {})) } as Api;
    const { stop: s4 } = mount();
    handlers.connection?.('reconnecting');
    await tick();
    expect([signals.length, signals.every((s) => s && !s.aborted)]).toEqual([3, true]);
    s4();
    expect([signals.every((s) => s?.aborted), vi.getTimerCount()]).toEqual([true, 0]);
  });

  it('follows a live mock benchmark entry through completion and ranks leaderboard', async () => {
    vi.setSystemTime(Date.parse('2026-11-09T12:00:00Z'));
    hub.api = new MockApi('normal', 0);
    hub.mode = 'mock';
    let live!: LiveBench;
    root(() => { live = new LiveBench(() => 'bn_3c90'); });
    flush();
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
