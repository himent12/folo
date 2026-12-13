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
  it('replaces in place, removes, appends in order, and merges bulk lists linearly', () => {
    const list = [img('1'), img('2')];
    expect(upsertImage(list, img('2', 'labeled')).map((i) => `${i.id} ${i.status}`)).toEqual(['1 pending', '2 labeled']);
    expect(upsertImage(list, img('3')).map((i) => i.id)).toEqual(['1', '2', '3']);
    expect(applyChanges([img('1'), img('2'), img('3')], new Map<string, LabelImage | null>([['2', img('2', 'labeling')], ['1', null], ['4', img('4')]])).map((i) => `${i.id} ${i.status}`)).toEqual(['2 labeling', '3 pending', '4 pending']);
    expect(applyById([entry('a', 'done'), entry('b', 'running'), entry('c', 'failed')], [['b', entry('b', 'done')], ['c', null], ['d', entry('d', 'queued')]]).map((e) => `${e.id} ${e.status}`)).toEqual(['a done', 'b done', 'd queued']);

    let reads = 0;
    const counted = (i: LabelImage) => new Proxy(i, { get: (t, k) => (k === 'id' && reads++, Reflect.get(t, k)) });
    const bulkList = Array.from({ length: 2000 }, (_, i) => counted(img(String(i))));
    const answer = Array.from({ length: 2000 }, (_, i) => counted(img(String(i + 1000), 'labeled')));
    const out = applyChanges(bulkList, answer.map((i) => [i.id, i] as const));
    expect([out.length, out[999]?.status, out[1000]?.status, reads < 20_000]).toEqual([3000, 'pending', 'labeled', true]);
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
    hub.api = {
      mock: false,
      labelJob: () => Promise.resolve(snapshot),
      labelImages: () => (loads(), page.promise),
      labelLogs: () => Promise.resolve({ lines: [{ t: '2026-11-09T10:00:00Z', level: 'info', message: 'added 3 images' }] }),
      labelEvents: (_id, h) => ((handlers = h), () => {}),
    } as Partial<Api> as Api;
    hub.mode = 'live';
  };
  beforeEach(() => { saveHub(); vi.useFakeTimers(); resetFake(); });

  const mount = () => { let live!: LiveLabelJob; const stop = root(() => { live = new LiveLabelJob(() => 'lb_1'); }); flush(); return { live, stop }; };

  it('merges in-flight SSE events, maintains log order, pages large jobs, and reconciles put/drop/act/epoch switches', async () => {
    const { live: l1, stop: s1 } = mount();
    handlers.image?.(img('2', 'labeling'));
    handlers.removed?.({ id: '3' });
    handlers.job?.(job('running'));
    page.resolve({ total: 3, images: [img('1'), img('2'), img('3')] });
    await tick();
    expect([l1.loading, l1.job?.status, l1.images.map((i) => `${i.id} ${i.status}`)]).toEqual([false, 'running', ['1 pending', '2 labeling']]);

    const r0 = l1.logsLog.read(null);
    handlers.log?.({ t: '2026-11-09T10:00:05Z', level: 'info', message: 'b' });
    expect(l1.logsLog.read(r0.cursor).added.map((l) => l.message)).toEqual(['b']);
    handlers.log?.({ t: '2026-11-09T10:00:01Z', level: 'info', message: 'a' });
    expect(l1.logs.map((l) => l.message)).toEqual(['added 3 images', 'a', 'b']);

    // put/drop vs SSE and reloads, plus act() vs SSE & epoch switch.
    const mark = l1.mark();
    handlers.image?.(img('1', 'labeling'));
    l1.put([img('1', 'labeled'), img('4')], mark);
    expect(l1.images.map((i) => `${i.id} ${i.status}`)).toEqual(['1 labeling', '2 labeling', '4 pending']);
    l1.drop('4'); expect(l1.images.map((i) => i.id)).toEqual(['1', '2']);

    const answer = deferred<LabelJob>(), acting = l1.act(() => answer.promise);
    handlers.job?.(job('stopping')); answer.resolve(job('running')); await acting;
    expect(l1.job?.status).toBe('stopping');

    const staleAct = deferred<LabelJob>(), act2 = l1.act(() => staleAct.promise);
    snapshot = { ...job('idle'), id: 'lb_1', name: 'new-server-job' };
    page = deferred<LabelImagePage>(); hub.epoch += 1; flush();
    page.resolve({ total: 0, images: [] }); await tick();
    staleAct.resolve({ ...job('running'), id: 'lb_1', name: 'old-server-job' }); await act2;
    expect([l1.job?.name, l1.job?.status]).toEqual(['new-server-job', 'idle']);
    s1();

    const all = Array.from({ length: 1200 }, (_, i) => img(String(i + 1)));
    hub.api = { ...hub.api, labelImages: (_id: string, q: { offset?: number; limit?: number } = {}) => Promise.resolve({ total: all.length, images: all.slice(q.offset ?? 0, (q.offset ?? 0) + (q.limit ?? 100)) }) } as Api;
    const { live: l2 } = mount(); await tick();
    expect([l2.images.length, l2.images.at(-1)?.id]).toEqual([1200, '1200']);
  });

  it('closes streams on 404, rAF-batches bursts, respects grace period, and aborts on unmount', async () => {
    const gone = new ApiError(404, 'label_job_not_found', 'No labeling job with id lb_1.');
    const closes = vi.fn();
    const events = hub.api.labelEvents; hub.api.labelEvents = (id, h) => (events(id, h), closes);
    const { live: l1, stop: s1 } = mount();
    page.resolve({ total: 1, images: [img('1')] }); await tick();
    handlers.connection?.('open'); await tick();
    const asked = vi.fn(() => Promise.reject(gone)); hub.api.labelJob = asked;
    handlers.connection?.('reconnecting'); handlers.connection?.('reconnecting'); await tick();
    expect([l1.error, l1.job, l1.connection, closes.mock.calls.length, asked.mock.calls.length]).toEqual([gone, undefined, 'idle', 1, 1]);
    s1();

    resetFake();
    let l2!: LiveLabelJob, imageUpdates = 0;
    const s2 = root(() => { l2 = new LiveLabelJob(() => 'lb_1'); effect(() => { void l2.images; imageUpdates++; }); });
    flush(); page.resolve({ total: 2, images: [img('1'), img('2')] }); await tick(20);
    imageUpdates = 0;
    handlers.image?.(img('1', 'labeling')); handlers.image?.(img('1', 'labeled')); handlers.removed?.({ id: '2' });
    flush(); expect(imageUpdates).toBe(0);
    await tick(20); expect([imageUpdates, l2.images.map((i) => `${i.id} ${i.status}`)]).toEqual([1, ['1 labeled']]);
    handlers.connection?.('reconnecting'); await tick(STREAM_GRACE_MS); expect(l2.lost).not.toBeNull();
    handlers.connection?.('open'); handlers.reconnect?.(); await tick(); expect(l2.lost).toBeNull();
    s2(); expect(vi.getTimerCount()).toBe(0);

    resetFake();
    const signals: (AbortSignal | undefined)[] = [];
    hub.api = { ...hub.api, labelJob: (_id, s) => (signals.push(s), new Promise(() => {})), labelImages: (_id, _q, s) => (signals.push(s), new Promise(() => {})), labelLogs: (_id, _l, s) => (signals.push(s), new Promise(() => {})) } as Api;
    const { stop: s3 } = mount(); await tick(); s3();
    expect([signals.length, signals.every((s) => s?.aborted), vi.getTimerCount()]).toEqual([3, true, 0]);
  });

  it('follows a live mock labeling job as batches complete', async () => {
    vi.setSystemTime(Date.parse('2026-11-09T12:00:00Z'));
    hub.api = new MockApi('normal', 0); hub.mode = 'mock';
    let live!: LiveLabelJob; root(() => { live = new LiveLabelJob(() => 'lb_3f9a'); }); flush();
    await tick(100); expect(live.images).toHaveLength(96);
    const done = live.job!.run!.done + live.job!.run!.failed;
    await tick(3 * BATCH_MS);
    expect([live.job!.run!.done + live.job!.run!.failed, live.images.filter((i) => i.status === 'labeling').length, live.logs.some((l) => l.message.startsWith('call '))]).toEqual([done + 12, 12, true]);
  });
});

describe('LiveBench', () => {
  let handlers: BenchEventHandlers = {};
  let entries = deferred<BenchEntry[]>();
  let snapshot: Bench = bench('first');
  const loads = vi.fn();

  const resetFake = () => {
    entries = deferred<BenchEntry[]>(); snapshot = bench('first'); loads.mockReset();
    hub.api = {
      mock: false,
      bench: () => Promise.resolve(snapshot),
      benchEntries: () => (loads(), entries.promise),
      benchLoops: () => Promise.resolve([loop('l1', '2026-11-01T00:00:00Z', 'done')]),
      benchEvents: (_id, h) => ((handlers = h), () => {}),
    } as Partial<Api> as Api;
    hub.mode = 'live';
  };
  beforeEach(() => { saveHub(); vi.useFakeTimers(); resetFake(); });

  const mount = () => { let live!: LiveBench; const stop = root(() => { live = new LiveBench(() => 'bn_1'); }); flush(); return { live, stop }; };

  it('merges SSE events in leaderboard order, coalesces resyncs, reconciles putEntry/dropEntry/act, and handles 404/errors/aborts', async () => {
    const { live: l1, stop: s1 } = mount();
    handlers.entry?.(entry('b', 'done', 80)); handlers.removed?.({ id: 'c' }); handlers.loop?.(loop('l2', '2026-11-09T00:00:00Z'));
    entries.resolve([entry('a', 'done', 70), entry('b', 'running'), entry('c', 'failed')]); await tick();
    expect([l1.loading, l1.entries.map((e) => `${e.id} ${e.status}`), l1.loops.map((l) => l.id)]).toEqual([false, ['b done', 'a done'], ['l2', 'l1']]);

    entries = deferred<BenchEntry[]>();
    snapshot = bench('renamed', 4);
    handlers.bench?.(snapshot); handlers.bench?.(snapshot);
    await tick(RESYNC_MS); entries.resolve([entry('a', 'done', 70), entry('z', 'queued')]); await tick();
    expect([l1.bench?.name, loads.mock.calls.length, l1.entries.map((e) => e.id)]).toEqual(['renamed', 2, ['a', 'z']]);

    const mark = l1.mark(); handlers.entry?.(entry('a', 'stopped')); l1.putEntry(entry('a', 'stopping'), mark);
    expect(l1.entries.find((e) => e.id === 'a')?.status).toBe('stopped');
    l1.putEntry(entry('n', 'queued'), l1.mark()); l1.dropEntry('n');
    expect(l1.entries.map((e) => e.id)).not.toContain('n');

    const answer = deferred<Bench>(), acting = l1.act(() => answer.promise);
    handlers.bench?.(bench('from stream')); answer.resolve(bench('from answer')); await acting;
    expect(l1.bench?.name).toBe('from stream');

    const netErr = new ApiError(0, 'network', 'Failed to fetch');
    const spy = vi.spyOn(hub.api, 'benchEntries').mockRejectedValue(netErr);
    handlers.connection?.('reconnecting'); await tick(RESYNC_MS + 10);
    expect([l1.error, l1.resyncError]).toEqual([undefined, netErr]);
    spy.mockResolvedValue([]); await tick(1100); expect(l1.resyncError).toBeUndefined();
    await tick(STREAM_GRACE_MS); expect(l1.lost).not.toBeNull();
    handlers.connection?.('open'); handlers.reconnect?.(); await tick(); expect(l1.lost).toBeNull();
    s1();

    resetFake();
    const closes = vi.fn(), ev = hub.api.benchEvents; hub.api.benchEvents = (id, h) => (ev(id, h), closes);
    const { live: l2, stop: s2 } = mount(); entries.resolve([entry('a', 'done', 70)]); await tick();
    const gone = new ApiError(404, 'bench_not_found', 'No benchmark'); hub.api.bench = () => Promise.reject(gone);
    handlers.connection?.('reconnecting'); await tick(RESYNC_MS);
    expect([l2.error, l2.bench, l2.connection, closes.mock.calls.length, vi.getTimerCount()]).toEqual([gone, undefined, 'idle', 1, 0]);
    s2();

    resetFake();
    const signals: (AbortSignal | undefined)[] = [];
    hub.api = { ...hub.api, bench: (_id, s) => (signals.push(s), new Promise(() => {})), benchEntries: (_id, s) => (signals.push(s), new Promise(() => {})), benchLoops: (_id, s) => (signals.push(s), new Promise(() => {})) } as Api;
    const { stop: s3 } = mount(); await tick(); s3();
    expect([signals.length, signals.every((s) => s?.aborted), vi.getTimerCount()]).toEqual([3, true, 0]);
  });

  it('follows a live mock benchmark entry through completion and ranks leaderboard', async () => {
    vi.setSystemTime(Date.parse('2026-11-09T12:00:00Z'));
    hub.api = new MockApi('normal', 0); hub.mode = 'mock';
    let live!: LiveBench; root(() => { live = new LiveBench(() => 'bn_3c90'); }); flush();
    await tick(400);
    const run = () => live.entries.find((e) => e.id === 'be_f108')!;
    const before = run().progress.done;
    await tick(5000); expect(run().progress.done).toBeGreaterThan(before);
    await tick(70_000); expect(run().status).toBe('done');
    const done = live.entries.filter((e) => e.status === 'done');
    const complete = done.filter((e) => !e.score!.partial), partial = done.filter((e) => e.score!.partial);
    expect(done.map((e) => e.id)).toEqual([...complete, ...partial].map((e) => e.id));
    for (const g of [complete, partial]) expect(g.map((e) => e.score!.total)).toEqual([...g.map((e) => e.score!.total)].sort((a, b) => b - a));
  });
});
