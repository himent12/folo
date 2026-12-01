// @vitest-environment happy-dom
import { effect, flush as flushSync } from 'fw';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { ApiError, type Api, type RunEventHandlers } from './client';
import { hub } from './index';
import { keepStepsPerEpoch, LiveRun, mergeBy, STREAM_GRACE_MS, streamedRun, streamedStatus } from './live';
import { deferred, makeEpoch, makeStep, root, setupLiveRun, teardownApi, tick } from './testHelpers.testing';
import type { Run, RunMetrics } from './types';

describe('mergeBy', () => {
  it('unions by key, preferring the newer list', () => {
    const m = mergeBy([1, 2, 3].map((n) => makeStep(n)), [{ ...makeStep(3), lr: 9 }, makeStep(4)], (s) => s.step);
    expect(m.map((s) => s.step)).toEqual([1, 2, 3, 4]);
    expect(m[2]!.lr).toBe(9);
  });
});

describe('keepStepsPerEpoch', () => {
  const run = (id: string, spe: number) => ({ id, steps_per_epoch: spe }) as Run;
  it("keeps a learned figure over a snapshot that still says 0, takes the snapshot's own, never another run's", () => {
    expect(keepStepsPerEpoch(run('a', 0), run('a', 12)).steps_per_epoch).toBe(12);
    expect(keepStepsPerEpoch(run('a', 10), run('a', 12)).steps_per_epoch).toBe(10);
    expect(keepStepsPerEpoch(run('b', 0), run('a', 12)).steps_per_epoch).toBe(0);
    expect(keepStepsPerEpoch(run('b', 0), null).steps_per_epoch).toBe(0);
  });
});

describe('LiveRun ordering', () => {
  let ctx: Awaited<ReturnType<typeof setupLiveRun>>;
  let metrics: ReturnType<typeof deferred<RunMetrics>>;

  beforeEach(async () => {
    ctx = await setupLiveRun();
    metrics = deferred<RunMetrics>();
    ctx.setFake({ runMetrics: () => metrics.promise });
  });
  afterEach(teardownApi);

  it('calls the stream lost only after the grace, timed from its first error, as of the last event heard', async () => {
    const { live } = ctx.mount();
    metrics.resolve({ steps: [], epochs: [] });
    ctx.handlers.connection?.('open');
    await tick(1000);
    ctx.handlers.step?.(makeStep(3));
    const heard = Date.now();
    await tick(1000);
    ctx.handlers.connection?.('reconnecting');
    await tick(STREAM_GRACE_MS - 1000);
    ctx.handlers.connection?.('reconnecting');
    expect(live.lost).toBeNull();
    await tick(1000);
    expect(live.lost).toBe(heard);
    metrics = deferred<RunMetrics>();
    ctx.handlers.connection?.('open');
    ctx.handlers.reconnect?.();
    await tick(5000);
    expect(live.lost).toBe(heard);
    metrics.resolve({ steps: [1, 2, 3, 4].map((n) => makeStep(n)), epochs: [] });
    await tick();
    expect(live.lost).toBeNull();
    ctx.handlers.connection?.('reconnecting');
    await tick(STREAM_GRACE_MS - 100);
    ctx.handlers.connection?.('open');
    await tick(1000);
    expect(live.lost).toBeNull();
  });

  it('notices a run deleted elsewhere: a dropped stream whose run answers 404 shows it gone, and the stream closes', async () => {
    const closes = vi.fn();
    let h: RunEventHandlers = {};
    hub.api.runEvents = (_id, cb) => ((h = cb), closes);
    const { live } = ctx.mount();
    metrics.resolve({ steps: [makeStep(1)], epochs: [] });
    h.connection?.('open');
    await tick();
    expect(live.run?.id).toBe('run_7d1e');
    h.connection?.('reconnecting');
    await tick();
    expect([live.run?.id, live.error]).toEqual(['run_7d1e', undefined]);
    h.connection?.('open');
    const gone = new ApiError(404, 'run_not_found', 'No run with id run_7d1e.');
    const asked = vi.fn(() => Promise.reject(gone));
    hub.api.run = asked;
    h.connection?.('reconnecting');
    await tick();
    expect([live.error, live.run, live.connection, live.lost]).toEqual([gone, undefined, 'idle', null]);
    expect(closes).toHaveBeenCalledTimes(1);
    const n = asked.mock.calls.length;
    h.connection?.('reconnecting');
    await tick(60_000);
    expect(asked.mock.calls.length).toBe(n);
    expect(live.lost).toBeNull();
  });

  it('does not fire onEnded a second time when an already-completed run returns 404 on reconnect', async () => {
    const closes = vi.fn();
    const onEnded = vi.fn();
    let h: RunEventHandlers = {};
    const doneSnap: Run = { ...ctx.snapshot, status: 'completed', epoch: 2, epochs: 2, step: 4, best: { epoch: 2, map50_95: 0.3 } };
    hub.api = {
      ...hub.api,
      run: vi.fn(async () => doneSnap),
      runMetrics: vi.fn(async () => ({ steps: [makeStep(1), makeStep(2)], epochs: [makeEpoch(1), makeEpoch(2)] })),
      runEvents: (_id, cb) => ((h = cb), closes),
    } as Api;
    const { live } = ctx.mount(() => 'run_7d1e', { onEnded });
    h.connection?.('open');
    await tick();
    expect(live.run?.status).toBe('completed');
    expect(onEnded).toHaveBeenCalledTimes(1);

    const gone = new ApiError(404, 'run_not_found', 'No run with id run_7d1e.');
    hub.api.run = vi.fn(() => Promise.reject(gone));
    h.connection?.('reconnecting');
    await tick();
    expect([live.error, live.run, live.loading, live.lost]).toEqual([gone, undefined, false, null]);
    expect(closes).toHaveBeenCalledTimes(1);
    expect(onEnded).toHaveBeenCalledTimes(1);
  });

  it('lends its run to the shell (streamedRun) while it is up, never while it loads or is lost, nor after unmount', async () => {
    const { live, stop } = ctx.mount();
    expect(streamedRun('run_7d1e')).toBeUndefined();
    metrics.resolve({ steps: [], epochs: [] });
    ctx.handlers.connection?.('open');
    await tick();
    ctx.handlers.step?.({ ...makeStep(3), epoch: 59 });
    await tick(20);
    expect(streamedRun('run_7d1e')?.epoch).toBe(59);
    expect(streamedRun('run_other')).toBeUndefined();
    ctx.handlers.connection?.('reconnecting');
    await tick(STREAM_GRACE_MS);
    expect(live.lost).not.toBeNull();
    expect(streamedRun('run_7d1e')).toBeUndefined();
    stop();
    expect(streamedRun('run_7d1e')).toBeUndefined();
  });

  it('exposes streamedStatus without notifying subscribers on step ticks, only on status or liveness changes', async () => {
    let live!: LiveRun;
    const seen: (string | undefined)[] = [];
    const stop = root(() => {
      live = new LiveRun(() => 'run_7d1e');
      effect(() => void seen.push(streamedStatus('run_7d1e')));
    });
    flushSync();
    expect(seen).toEqual([undefined]);
    metrics.resolve({ steps: [], epochs: [] });
    ctx.handlers.connection?.('open');
    await tick();
    flushSync();
    expect(seen).toEqual([undefined, 'running']);
    ctx.handlers.step?.(makeStep(3));
    await tick(20);
    ctx.handlers.step?.(makeStep(4));
    await tick(20);
    flushSync();
    expect(seen).toEqual([undefined, 'running']);
    ctx.handlers.status?.({ status: 'completed', error: null });
    flushSync();
    expect(seen).toEqual([undefined, 'running', 'completed']);
    stop();
    expect(streamedStatus('run_7d1e')).toBeUndefined();
  });

  it('calls a reopened stream current again on its first step, even while the history load is still pending', async () => {
    const { live } = ctx.mount();
    metrics.resolve({ steps: [], epochs: [] });
    ctx.handlers.connection?.('open');
    await tick();
    ctx.handlers.connection?.('reconnecting');
    await tick(STREAM_GRACE_MS);
    expect(live.lost).not.toBeNull();
    metrics = deferred<RunMetrics>();
    ctx.handlers.connection?.('open');
    ctx.handlers.reconnect?.();
    await tick();
    expect(live.lost).not.toBeNull();
    ctx.handlers.step?.(makeStep(9));
    expect(live.lost).toBeNull();
  });

  it('learns steps per epoch once steps flow when the start snapshot still said 0 (a real run loading its data)', async () => {
    let spe = 0;
    hub.api = { ...hub.api, run: () => Promise.resolve({ ...ctx.snapshot, status: 'running', step: 0, steps_per_epoch: spe }) } as Api;
    const { live } = ctx.mount();
    metrics.resolve({ steps: [], epochs: [] });
    await tick();
    expect(live.run?.steps_per_epoch).toBe(0);
    spe = 12;
    ctx.handlers.step?.(makeStep(1));
    await tick();
    expect([live.run?.steps_per_epoch, live.run?.step]).toEqual([12, 1]);
  });

  it('takes the run length from step and status events, without re-reading the run', async () => {
    let reads = 0;
    hub.api = { ...hub.api, run: () => (reads++, Promise.resolve({ ...ctx.snapshot, status: 'running', step: 0, steps_per_epoch: 0 })) } as Api;
    const { live } = ctx.mount();
    metrics.resolve({ steps: [], epochs: [] });
    await tick();
    const before = reads;
    ctx.handlers.status?.({ status: 'running', error: null, steps_per_epoch: 12, epochs: 3 });
    expect([live.run?.steps_per_epoch, live.run?.epochs]).toEqual([12, 3]);
    ctx.handlers.step?.({ ...makeStep(1), steps_per_epoch: 12, epochs: 3 });
    await tick();
    expect(reads).toBe(before);
    ctx.handlers.status?.({ status: 'running', error: null, steps_per_epoch: 0, epochs: 3 });
    expect(live.run?.steps_per_epoch).toBe(12);
  });

  it('skips runLogs requests and log buffering when created with { logs: false } (#309)', async () => {
    const runLogs = vi.fn(() => Promise.resolve({ lines: [{ t: '2026-11-08T14:00:00Z', level: 'info' as const, message: 'hi' }] }));
    hub.api = { ...hub.api, runLogs } as Api;
    const { live } = ctx.mount(() => 'run_7d1e', { logs: false });
    metrics.resolve({ steps: [], epochs: [] });
    ctx.handlers.connection?.('open');
    await tick();
    ctx.handlers.log?.({ t: '2026-11-08T14:00:01Z', level: 'info', message: 'streamed' });
    await tick(20);
    expect(runLogs).not.toHaveBeenCalled();
    expect([live.logs, live.logsEarlier]).toEqual([[], 0]);
  });

  it('keeps a learned steps per epoch when an older snapshot (0) is applied after it', async () => {
    let spe = 0;
    hub.api = { ...hub.api, run: () => Promise.resolve({ ...ctx.snapshot, status: 'running', step: 0, steps_per_epoch: spe }) } as Api;
    const { live } = ctx.mount();
    metrics.resolve({ steps: [], epochs: [] });
    await tick();
    metrics = deferred<RunMetrics>();
    ctx.handlers.reconnect?.();
    await tick();
    spe = 12;
    ctx.handlers.step?.(makeStep(1));
    await tick();
    expect(live.run?.steps_per_epoch).toBe(12);
    metrics.resolve({ steps: [], epochs: [] });
    await tick();
    expect(live.run?.steps_per_epoch).toBe(12);
  });

  it('keeps events that arrive while history loads, and newer status wins', async () => {
    const { live } = ctx.mount();
    ctx.handlers.step?.(makeStep(3));
    ctx.handlers.status?.({ status: 'stopping', error: null });
    metrics.resolve({ steps: [makeStep(1), makeStep(2)], epochs: [] });
    await tick();
    expect(live.steps.map((s) => s.step)).toEqual([1, 2, 3]);
    expect([live.run?.status, live.run?.step]).toEqual(['stopping', 3]);
    metrics = deferred<RunMetrics>();
    ctx.handlers.reconnect?.();
    ctx.handlers.step?.(makeStep(4));
    metrics.resolve({ steps: [1, 2, 3].map((n) => makeStep(n)), epochs: [] });
    await tick();
    expect(live.steps.map((s) => s.step)).toEqual([1, 2, 3, 4]);
  });

  it('reloads history once the stream opens, so nothing emitted before the subscription is lost', async () => {
    const { live } = ctx.mount();
    metrics.resolve({ steps: [makeStep(1), makeStep(2)], epochs: [] });
    await tick();
    expect(live.steps.map((s) => s.step)).toEqual([1, 2]);
    metrics = deferred<RunMetrics>();
    ctx.handlers.connection?.('open');
    metrics.resolve({ steps: [1, 2, 3].map((n) => makeStep(n)), epochs: [] });
    await tick();
    expect(live.steps.map((s) => s.step)).toEqual([1, 2, 3]);
  });

  it('retries a failed history sync until it succeeds', async () => {
    const { live } = ctx.mount();
    metrics.resolve({ steps: [makeStep(1), makeStep(2)], epochs: [] });
    await tick();
    let fail = true;
    hub.api.runMetrics = () => (fail ? Promise.reject(new Error('flaky')) : Promise.resolve({ steps: [1, 2, 3].map((n) => makeStep(n)), epochs: [] }));
    ctx.handlers.connection?.('open');
    await tick();
    expect(live.steps.map((s) => s.step)).toEqual([1, 2]);
    fail = false;
    await tick(1000);
    expect(live.steps.map((s) => s.step)).toEqual([1, 2, 3]);
  });

  it("keeps a failed first history as an error beside the run (a finished run's snapshot still comes), until a sync gets it", async () => {
    hub.api.runMetrics = () => Promise.reject(new Error('500'));
    const { live } = ctx.mount();
    ctx.handlers.status?.({ status: 'stopped', error: null });
    await tick();
    expect(live.run).toBeDefined();
    expect(live.error).toBeInstanceOf(Error);
    hub.api.runMetrics = () => Promise.resolve({ steps: [makeStep(1)], epochs: [] });
    ctx.handlers.reconnect?.();
    await tick();
    expect(live.error).toBeUndefined();
    expect(live.steps).toHaveLength(1);
  });

  it('refreshes the snapshot on a terminal status even while history is loading', async () => {
    let calls = 0;
    hub.api.run = () => (calls++, Promise.resolve({ ...ctx.snapshot, status: calls > 1 ? 'completed' : 'running', model_id: calls > 1 ? 'm_new' : null }));
    const { live } = ctx.mount();
    ctx.handlers.status?.({ status: 'completed', error: null });
    await tick();
    metrics.resolve({ steps: [makeStep(1)], epochs: [] });
    await tick();
    expect([live.run?.status, live.run?.model_id]).toEqual(['completed', 'm_new']);
  });

  it('does not re-fetch an already-completed run on stream open or initial terminal status (#309)', async () => {
    const doneSnap: Run = { ...ctx.snapshot, status: 'completed', epoch: 2, epochs: 2, step: 4, best: { epoch: 2, map50_95: 0.3 } };
    const runSpy = vi.fn(async () => doneSnap);
    const metricsSpy = vi.fn(async () => ({ steps: [makeStep(1), makeStep(2)], epochs: [makeEpoch(1), makeEpoch(2)] }));
    const logsSpy = vi.fn(async () => ({ lines: [] }));
    hub.api = { ...hub.api, run: runSpy, runMetrics: metricsSpy, runLogs: logsSpy } as Api;
    const { live } = ctx.mount();
    await tick();
    ctx.handlers.connection?.('open');
    ctx.handlers.status?.({ status: 'completed', error: null });
    await tick();
    expect(live.run?.status).toBe('completed');
    expect([runSpy.mock.calls.length, metricsSpy.mock.calls.length, logsSpy.mock.calls.length]).toEqual([1, 1, 1]);
  });

  it('does not cascade stale-generation syncs when a completed run opens while initial load is in flight (#309)', async () => {
    const doneSnap: Run = { ...ctx.snapshot, status: 'completed', epoch: 2, epochs: 2, step: 4, best: { epoch: 2, map50_95: 0.3 } };
    const [first, second] = [deferred<RunMetrics>(), deferred<RunMetrics>()];
    let calls = 0;
    const full = { steps: [makeStep(1), makeStep(2)], epochs: [makeEpoch(1), makeEpoch(2)] };
    const runSpy = vi.fn(async () => doneSnap);
    const metricsSpy = vi.fn(() => (++calls === 1 ? first.promise : calls === 2 ? second.promise : Promise.resolve(full)));
    const logsSpy = vi.fn(async () => ({ lines: [] }));
    hub.api = { ...hub.api, run: runSpy, runMetrics: metricsSpy, runLogs: logsSpy } as Api;
    const { live } = ctx.mount();
    ctx.handlers.connection?.('open');
    ctx.handlers.status?.({ status: 'completed', error: null });
    first.resolve(full);
    second.resolve(full);
    await tick();
    expect(live.run?.status).toBe('completed');
    expect([runSpy.mock.calls.length, metricsSpy.mock.calls.length, logsSpy.mock.calls.length]).toEqual([2, 2, 2]);
  });

  it('shares the terminal snapshot request with sync when an active run finishes (#309)', async () => {
    let ended = false;
    const runSpy = vi.fn(async () => ({ ...ctx.snapshot, status: ended ? ('completed' as const) : ('running' as const), epoch: 2, epochs: 2, best: { epoch: 2, map50_95: 0.3 }, model_id: ended ? 'm_final' : null }));
    const metricsSpy = vi.fn(async () => ({ steps: ended ? [1, 2, 3].map((n) => makeStep(n)) : [makeStep(1), makeStep(2)], epochs: [makeEpoch(1), makeEpoch(2)] }));
    const logsSpy = vi.fn(async () => ({ lines: [] }));
    hub.api = { ...hub.api, run: runSpy, runMetrics: metricsSpy, runLogs: logsSpy } as Api;
    const { live } = ctx.mount();
    await tick();
    ctx.handlers.connection?.('open');
    await tick();
    expect(runSpy).toHaveBeenCalledTimes(2);
    ctx.handlers.step?.(makeStep(3));
    ended = true;
    ctx.handlers.status?.({ status: 'completed', error: null });
    await tick();
    expect([live.run?.status, live.run?.model_id, live.steps.map((s) => s.step)]).toEqual(['completed', 'm_final', [1, 2, 3]]);
    expect([runSpy.mock.calls.length, metricsSpy.mock.calls.length, logsSpy.mock.calls.length]).toEqual([3, 3, 3]);
  });

  it('still resyncs when a stopped run completes before SSE delivers status (#309 review)', async () => {
    let completed = false;
    hub.api = {
      ...hub.api,
      run: vi.fn(async () => ({ ...ctx.snapshot, status: completed ? ('completed' as const) : ('stopped' as const), epoch: completed ? 2 : 1, epochs: 2, best: { epoch: completed ? 2 : 1, map50_95: 0.3 }, model_id: completed ? 'm_resumed' : null })),
      runMetrics: vi.fn(async () => ({ steps: completed ? [makeStep(1), makeStep(2)] : [makeStep(1)], epochs: completed ? [makeEpoch(1), makeEpoch(2)] : [makeEpoch(1)] })),
      runLogs: vi.fn(async () => ({ lines: [] })),
    } as Api;
    const { live } = ctx.mount();
    await tick();
    expect([live.run?.status, live.run?.model_id]).toEqual(['stopped', null]);
    completed = true;
    ctx.handlers.status?.({ status: 'completed', error: null });
    await tick();
    expect([live.run?.status, live.run?.model_id, live.epochs.map((e) => e.epoch)]).toEqual(['completed', 'm_resumed', [1, 2]]);
  });

  it('still applies a completed run snapshot when /metrics rejects before terminal status arrives (#309 review)', async () => {
    const doneSnap: Run = { ...ctx.snapshot, status: 'completed', epoch: 2, epochs: 2, best: { epoch: 2, map50_95: 0.3 }, model_id: 'm_done' };
    hub.api = { ...hub.api, run: vi.fn(async () => doneSnap), runMetrics: vi.fn(async () => { throw new Error('metrics unavailable'); }), runLogs: vi.fn(async () => ({ lines: [] })) } as Api;
    const { live } = ctx.mount();
    ctx.handlers.connection?.('open');
    await tick();
    expect(live.run).toBeUndefined();
    ctx.handlers.status?.({ status: 'completed', error: null });
    await tick();
    expect([live.run?.status, live.run?.model_id]).toEqual(['completed', 'm_done']);
  });

  it('falls back to a full terminal sync when an in-flight post-open snapshot resolves as running (#309 review)', async () => {
    const [firstSnap, openSnap, firstMetrics, openMetrics] = [deferred<Run>(), deferred<Run>(), deferred<RunMetrics>(), deferred<RunMetrics>()];
    let runCalls = 0;
    let metricsCalls = 0;
    const runningSnap: Run = { ...ctx.snapshot, status: 'running', epoch: 1, epochs: 2, best: { epoch: 1, map50_95: 0.2 }, model_id: null };
    const finalSnap: Run = { ...ctx.snapshot, status: 'completed', epoch: 2, epochs: 2, best: { epoch: 2, map50_95: 0.4 }, model_id: 'm_final' };
    hub.api = {
      ...hub.api,
      run: vi.fn(() => (++runCalls === 1 ? firstSnap.promise : runCalls === 2 ? openSnap.promise : Promise.resolve(finalSnap))),
      runMetrics: vi.fn(() => (++metricsCalls === 1 ? firstMetrics.promise : metricsCalls === 2 ? openMetrics.promise : Promise.resolve({ steps: [makeStep(1), makeStep(2)], epochs: [makeEpoch(1), makeEpoch(2)] }))),
      runLogs: vi.fn(async () => ({ lines: [] })),
    } as Api;
    const { live } = ctx.mount();
    ctx.handlers.connection?.('open');
    ctx.handlers.status?.({ status: 'completed', error: null });
    firstSnap.resolve(runningSnap);
    openSnap.resolve(runningSnap);
    firstMetrics.resolve({ steps: [makeStep(1)], epochs: [makeEpoch(1)] });
    openMetrics.resolve({ steps: [makeStep(1)], epochs: [makeEpoch(1)] });
    await tick();
    expect([live.run?.status, live.run?.model_id, live.epochs.map((e) => e.epoch)]).toEqual(['completed', 'm_final', [1, 2]]);
  });

  it('closes the SSE stream immediately when the initial load returns 404', async () => {
    const closes = vi.fn();
    let h: RunEventHandlers = {};
    const gone = new ApiError(404, 'run_not_found', 'No run with id run_missing.');
    const runSpy = vi.fn(() => Promise.reject(gone));
    hub.api = { ...hub.api, run: runSpy, runMetrics: vi.fn(() => Promise.reject(gone)), runLogs: vi.fn(() => Promise.reject(gone)), runEvents: (_id, cb) => ((h = cb), closes) } as Api;
    const { live } = ctx.mount(() => 'run_missing');
    await tick();
    expect([live.error, live.loading, live.connection, live.lost]).toEqual([gone, false, 'idle', null]);
    expect(closes).toHaveBeenCalledTimes(1);
    const calls = runSpy.mock.calls.length;
    h.connection?.('reconnecting');
    await tick(60_000);
    expect(runSpy.mock.calls.length).toBe(calls);
  });

  it('keeps the live stream open when only /metrics returns a generic 404 while the run snapshot succeeds', async () => {
    const closes = vi.fn();
    let h: RunEventHandlers = {};
    hub.api = { ...hub.api, run: vi.fn(async () => ({ ...ctx.snapshot, status: 'running', step: 2 })), runMetrics: vi.fn(() => Promise.reject(new ApiError(404, 'http_404', 'Not Found'))), runLogs: vi.fn(async () => ({ lines: [] })), runEvents: (_id, cb) => ((h = cb), closes) } as Api;
    const { live } = ctx.mount();
    await tick();
    expect(live.error).toBeInstanceOf(ApiError);
    expect(live.loading).toBe(false);
    expect(closes).not.toHaveBeenCalled();
    h.connection?.('open');
    expect(live.connection).toBe('open');
  });

  it('keeps the live stream open when /metrics returns a generic 404 alongside a transient /run 503', async () => {
    const closes = vi.fn();
    hub.api = { ...hub.api, run: vi.fn(() => Promise.reject(new ApiError(503, 'http_503', 'Service Unavailable'))), runMetrics: vi.fn(() => Promise.reject(new ApiError(404, 'http_404', 'Not Found'))), runLogs: vi.fn(async () => ({ lines: [] })), runEvents: () => closes } as Api;
    const { live } = ctx.mount();
    await tick();
    expect(live.error).toBeInstanceOf(ApiError);
    expect(live.loading).toBe(false);
    expect(closes).not.toHaveBeenCalled();
  });

  it('exits loading on cold-load connectError while hub is connecting and delegates retry() to hub.connect()', async () => {
    const refused = new ApiError(0, 'connect_refused', 'This server needs a token.');
    vi.spyOn(hub, 'connectError', 'get').mockReturnValue(refused);
    const connectSpy = vi.spyOn(hub, 'connect').mockResolvedValue(undefined);
    hub.mode = 'connecting';
    const { live } = ctx.mount();
    expect([live.loading, live.error]).toEqual([false, refused]);
    live.retry();
    expect(connectSpy).toHaveBeenCalledTimes(1);
  });
});
