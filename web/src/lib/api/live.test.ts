// @vitest-environment happy-dom
// LiveRun stream ordering, frame batching, chunked log trimming, and end-of-run results reconciliation.
import { effect, flush } from 'fw';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { RunModel } from '../../routes/run/runModel';
import { ApiError, type Api, type RunEventHandlers } from './client';
import { hub } from './index';
import { keepStepsPerEpoch, LiveRun, LOG_TRIM_BATCH, MAX_LOGS, mergeBy, STREAM_GRACE_MS, streamedRun, streamedStatus } from './live';
import { epochsValidated } from './progress';
import { deferred, logTime, makeEpoch, makeStep, root, setupLiveRun, teardownApi, tick } from './testHelpers.testing';
import type { Run, RunLogs, RunMetrics, Step } from './types';

afterEach(teardownApi);

describe('mergeBy and keepStepsPerEpoch', () => {
  it('merges sorted lists preferring newer entries and preserves learned steps_per_epoch', () => {
    const m = mergeBy([1, 2, 3].map((n) => makeStep(n)), [{ ...makeStep(3), lr: 9 }, makeStep(4)], (s) => s.step);
    expect([m.map((s) => s.step), m[2]!.lr]).toEqual([[1, 2, 3, 4], 9]);
    const run = (id: string, spe: number) => ({ id, steps_per_epoch: spe }) as Run;
    expect([
      keepStepsPerEpoch(run('a', 0), run('a', 12)).steps_per_epoch,
      keepStepsPerEpoch(run('a', 10), run('a', 12)).steps_per_epoch,
      keepStepsPerEpoch(run('b', 0), run('a', 12)).steps_per_epoch,
      keepStepsPerEpoch(run('b', 0), null).steps_per_epoch,
    ]).toEqual([12, 10, 0, 0]);
  });
});

describe('LiveRun ordering, liveness, errors, batching, and log trimming', () => {
  let ctx: Awaited<ReturnType<typeof setupLiveRun>>;
  let metrics: ReturnType<typeof deferred<RunMetrics>>;

  beforeEach(async () => {
    ctx = await setupLiveRun();
    metrics = deferred<RunMetrics>();
    ctx.setFake({ runMetrics: () => metrics.promise });
  });

  it('tracks liveness after grace, recovers on step/sync, and exposes streamedRun/streamedStatus', async () => {
    const seen: (string | undefined)[] = [];
    let live!: LiveRun;
    const stop = root(() => { live = new LiveRun(() => 'run_7d1e'); effect(() => void seen.push(streamedStatus('run_7d1e'))); });
    flush(); expect([streamedRun('run_7d1e'), seen]).toEqual([undefined, [undefined]]);
    metrics.resolve({ steps: [], epochs: [] });
    ctx.handlers.connection?.('open'); await tick(1000); flush();
    expect(seen).toEqual([undefined, 'running']);

    ctx.handlers.step?.({ ...makeStep(3), epoch: 59 });
    const heard = Date.now();
    await tick(1000); flush();
    expect([streamedRun('run_7d1e')?.epoch, streamedRun('run_other'), seen]).toEqual([59, undefined, [undefined, 'running']]);

    ctx.handlers.connection?.('reconnecting');
    await tick(STREAM_GRACE_MS - 1000); expect(live.lost).toBeNull();
    await tick(1000); expect([live.lost, streamedRun('run_7d1e')]).toEqual([heard, undefined]);

    metrics = deferred<RunMetrics>();
    ctx.handlers.connection?.('open'); ctx.handlers.reconnect?.(); await tick(1000);
    expect(live.lost).toBe(heard);
    ctx.handlers.step?.(makeStep(9)); expect(live.lost).toBeNull();
    ctx.handlers.status?.({ status: 'completed', error: null }); flush();
    expect(streamedStatus('run_7d1e')).toBe('completed');
    stop(); expect([streamedRun('run_7d1e'), streamedStatus('run_7d1e')]).toEqual([undefined, undefined]);
  });

  it('closes stream on run 404, keeps open on metrics-only 404, learns steps_per_epoch, and respects logs:false & connectError', async () => {
    const closes = vi.fn();
    let h: RunEventHandlers = {};
    const gone = new ApiError(404, 'run_not_found', 'No run with id run_7d1e.');
    hub.api.runEvents = (_id, cb) => ((h = cb), closes);
    const { live: l1, stop: s1 } = ctx.mount();
    metrics.resolve({ steps: [makeStep(1)], epochs: [] }); h.connection?.('open'); await tick();
    const asked = vi.fn(() => Promise.reject(gone));
    hub.api.run = asked; h.connection?.('reconnecting'); await tick();
    expect([l1.error, l1.run, l1.connection, l1.lost, closes.mock.calls.length]).toEqual([gone, undefined, 'idle', null, 1]);
    const n = asked.mock.calls.length;
    h.connection?.('reconnecting'); await tick(60_000); expect(asked).toHaveBeenCalledTimes(n);
    s1();

    const closes2 = vi.fn();
    hub.api = { ...hub.api, run: vi.fn(async () => ({ ...ctx.snapshot, status: 'running', step: 2 })), runMetrics: vi.fn(() => Promise.reject(new ApiError(404, 'http_404', 'Not Found'))), runLogs: vi.fn(async () => ({ lines: [] })), runEvents: () => closes2 } as Api;
    const { live: l2, stop: s2 } = ctx.mount(); await tick();
    expect([l2.error instanceof ApiError, l2.loading, closes2.mock.calls.length]).toEqual([true, false, 0]);
    s2();

    let reads = 0;
    metrics = deferred<RunMetrics>();
    const runLogs = vi.fn(() => Promise.resolve({ lines: [{ t: logTime(0), level: 'info' as const, message: 'hi' }] }));
    ctx.setFake({ run: () => (reads++, Promise.resolve({ ...ctx.snapshot, status: 'running', step: 0, steps_per_epoch: 0 })), runMetrics: () => metrics.promise, runLogs });
    const { live: l3, stop: s3 } = ctx.mount(() => 'run_7d1e', { logs: false });
    metrics.resolve({ steps: [], epochs: [] }); await tick();
    const before = reads;
    ctx.handlers.status?.({ status: 'running', error: null, steps_per_epoch: 12, epochs: 3 });
    ctx.handlers.step?.({ ...makeStep(1), steps_per_epoch: 12, epochs: 3 });
    ctx.handlers.log?.({ t: logTime(1), level: 'info', message: 'streamed' });
    await tick(20);
    expect([l3.run?.steps_per_epoch, l3.run?.epochs, reads, runLogs.mock.calls.length, l3.logs]).toEqual([12, 3, before, 0, []]);
    s3();

    const refused = new ApiError(0, 'connect_refused', 'This server needs a token.');
    vi.spyOn(hub, 'connectError', 'get').mockReturnValue(refused);
    const connectSpy = vi.spyOn(hub, 'connect').mockResolvedValue(undefined);
    hub.mode = 'connecting';
    const { live: l4 } = ctx.mount();
    expect([l4.loading, l4.error]).toEqual([false, refused]);
    l4.retry(); expect(connectSpy).toHaveBeenCalledTimes(1);
  });

  it('preserves in-flight events, retries failed syncs, and deduplicates terminal snapshots', async () => {
    const { live: l1, stop: s1 } = ctx.mount();
    ctx.handlers.step?.(makeStep(3));
    ctx.handlers.status?.({ status: 'stopping', error: null });
    metrics.resolve({ steps: [makeStep(1), makeStep(2)], epochs: [] }); await tick();
    expect([l1.steps.map((s) => s.step), l1.run?.status, l1.run?.step]).toEqual([[1, 2, 3], 'stopping', 3]);
    let fail = true;
    hub.api.runMetrics = () => (fail ? Promise.reject(new Error('flaky')) : Promise.resolve({ steps: [1, 2, 3, 4].map((n) => makeStep(n)), epochs: [] }));
    ctx.handlers.connection?.('open'); await tick();
    fail = false; await tick(1000); expect(l1.steps.map((s) => s.step)).toEqual([1, 2, 3, 4]);
    s1();

    const doneSnap: Run = { ...ctx.snapshot, status: 'completed', epoch: 2, epochs: 2, step: 4, best: { epoch: 2, map50_95: 0.3 }, model_id: 'm_done' };
    const full = { steps: [makeStep(1), makeStep(2)], epochs: [makeEpoch(1), makeEpoch(2)] };
    const runSpy = vi.fn(async () => doneSnap), metricsSpy = vi.fn(async () => full), logsSpy = vi.fn(async () => ({ lines: [] }));
    hub.api = { ...hub.api, run: runSpy, runMetrics: metricsSpy, runLogs: logsSpy } as Api;
    const { live: l2, stop: s2 } = ctx.mount();
    await tick(); ctx.handlers.connection?.('open'); ctx.handlers.status?.({ status: 'completed', error: null }); await tick();
    expect([l2.run?.status, runSpy.mock.calls.length, metricsSpy.mock.calls.length, logsSpy.mock.calls.length]).toEqual(['completed', 1, 1, 1]);
    s2();

    let ended = false;
    hub.api = {
      ...hub.api,
      run: vi.fn(async () => ({ ...ctx.snapshot, status: ended ? ('completed' as const) : ('stopped' as const), epoch: ended ? 2 : 1, epochs: 2, model_id: ended ? 'm_resumed' : null })),
      runMetrics: vi.fn(async () => ({ steps: ended ? [makeStep(1), makeStep(2)] : [makeStep(1)], epochs: ended ? [makeEpoch(1), makeEpoch(2)] : [makeEpoch(1)] })),
      runLogs: vi.fn(async () => ({ lines: [] })),
    } as Api;
    const { live: l3 } = ctx.mount(); await tick();
    ended = true; ctx.handlers.status?.({ status: 'completed', error: null }); await tick();
    expect([l3.run?.status, l3.run?.model_id, l3.epochs.map((e) => e.epoch)]).toEqual(['completed', 'm_resumed', [1, 2]]);
  });

  it('coalesces step bursts per frame, flushes pending steps on status, and trims logs in batches', async () => {
    ctx.setFake({ run: () => Promise.resolve({ ...ctx.snapshot, status: 'running', step: 2, steps_per_epoch: 0 }), runMetrics: () => Promise.resolve({ steps: [makeStep(1), makeStep(2)], epochs: [] }) });
    let live!: LiveRun, runUpdates = 0, versionUpdates = 0;
    const stop1 = root(() => {
      live = new LiveRun(() => 'run_7d1e');
      effect(() => { void live.run; runUpdates++; });
      effect(() => { void live.version; versionUpdates++; });
    });
    flush(); await tick(20); runUpdates = versionUpdates = 0;
    for (let i = 3; i <= 22; i++) ctx.handlers.step?.({ ...makeStep(i, i), eta_s: 100 - i, ...(i === 5 ? { steps_per_epoch: 42 } : {}) });
    flush(); expect([runUpdates, versionUpdates, live.steps.at(-1)?.step]).toEqual([0, 0, 22]);
    await tick(20);
    expect([runUpdates, versionUpdates, live.run?.step, live.run?.eta_s, live.run?.steps_per_epoch]).toEqual([1, 1, 22, 78, 42]);
    runUpdates = 0;
    ctx.handlers.step?.({ ...makeStep(25, 25), eta_s: 42 });
    ctx.handlers.status?.({ status: 'stopping', error: null }); flush();
    expect([live.run?.status, live.run?.step, runUpdates]).toEqual(['stopping', 25, 1]);
    stop1();

    const initial = Array.from({ length: MAX_LOGS }, (_, i) => ({ t: logTime(i), level: 'info' as const, message: `init ${i}` }));
    ctx.setFake({ run: () => Promise.resolve({ ...ctx.snapshot, status: 'running' }), runLogs: () => Promise.resolve({ lines: initial, total: MAX_LOGS }) });
    const { live: l2 } = ctx.mount(); await tick();
    for (let i = 0; i < LOG_TRIM_BATCH; i++) ctx.handlers.log?.({ t: logTime(MAX_LOGS + i), level: 'info', message: `s ${i}` });
    expect([l2.logs.length, l2.logsEarlier]).toEqual([MAX_LOGS, LOG_TRIM_BATCH]);
    for (let i = 0; i < 10; i++) ctx.handlers.log?.({ t: logTime(MAX_LOGS + LOG_TRIM_BATCH + i), level: 'info', message: `b ${i}` });
    hub.api.runLogs = () => Promise.resolve({ lines: l2.logs.slice(-500) });
    ctx.handlers.reconnect?.(); await tick();
    expect([l2.logs.length, l2.logsEarlier]).toEqual([MAX_LOGS, LOG_TRIM_BATCH + 10]);
  });
});

describe('LiveRun at a run’s end (issue #327)', () => {
  const steps: Step[] = [1, 2, 3, 4].map((n) => ({ ...makeStep(n, 1), eta_s: 4 - n }));
  const ep = makeEpoch(1);
  const readings = (live: LiveRun) =>
    new RunModel({ get run() { return live.run; }, steps: live.stepsLog, epochs: live.epochsLog, get version() { return live.version; }, get server() { return live.server; }, get shortAnswers() { return live.shortAnswers; } });

  let ctx: Awaited<ReturnType<typeof setupLiveRun>>;
  let running: Run, completed: Run;
  let run: () => Promise<Run>, metrics: () => Promise<RunMetrics>, logs: () => Promise<RunLogs>;
  let calls = 0, signals: (AbortSignal | undefined)[] = [], live!: LiveRun, stop = () => {};

  beforeEach(async () => {
    ctx = await setupLiveRun();
    running = { ...ctx.snapshot, status: 'running', epochs: 1, epoch: 1, step: 4, steps_per_epoch: 4, best: null };
    completed = { ...running, status: 'completed', best: { epoch: 1, map50_95: 0.3 }, eta_s: null };
    run = () => Promise.resolve(running);
    metrics = () => Promise.resolve({ steps, epochs: [] });
    logs = () => Promise.resolve({ lines: [] });
    [calls, signals] = [0, []];
    ctx.setFake({
      run: (_id, s) => (signals.push(s), run()),
      runMetrics: (_id, s) => (calls++, signals.push(s), metrics()),
      runLogs: (_id, _n, s) => (signals.push(s), logs()),
    });
    ({ live, stop } = ctx.mount());
    ctx.handlers.connection?.('open'); await tick();
  });

  it('re-polls short history, ignores stalled logs/stale failures, aborts on unmount, and stops after 3 short answers', async () => {
    const before = deferred<RunMetrics>(), after = deferred<Run>();
    metrics = () => before.promise; run = () => after.promise;
    ctx.handlers.reconnect?.();
    metrics = () => Promise.resolve({ steps, epochs: [ep] }); run = () => Promise.resolve(completed);
    before.resolve({ steps, epochs: [] }); after.resolve(completed); await tick();
    expect([live.run?.status, live.epochs.length, epochsValidated(live.server!)]).toEqual(['completed', 0, 1]);
    await tick(1000); expect(live.epochs.map((e) => e.epoch)).toEqual([1]);
    stop();

    run = () => Promise.resolve(running); metrics = () => Promise.resolve({ steps, epochs: [] });
    ({ live, stop } = ctx.mount()); ctx.handlers.connection?.('open'); await tick();
    logs = () => new Promise(() => {});
    const [stale, final] = [deferred<RunMetrics>(), deferred<RunMetrics>()];
    metrics = () => stale.promise; ctx.handlers.reconnect?.();
    metrics = () => final.promise; run = () => Promise.resolve(completed);
    ctx.handlers.status?.({ status: 'completed', error: null }); await tick();
    const asked = calls;
    stale.reject(new Error('Boom.')); await tick(5000); expect([live.error, calls]).toEqual([undefined, asked]);
    final.resolve({ steps, epochs: [ep] }); await tick();
    expect(live.epochs.map((e) => e.epoch)).toEqual([1]);
    stop(); expect(signals.every((s) => s?.aborted)).toBe(true); expect(vi.getTimerCount()).toBe(0);

    run = () => Promise.resolve(running); metrics = () => Promise.resolve({ steps, epochs: [] }); logs = () => Promise.resolve({ lines: [] });
    ({ live, stop } = ctx.mount()); ctx.handlers.connection?.('open'); await tick();
    const three: Run = { ...completed, epochs: 3, epoch: 3, best: { epoch: 3, map50_95: 0.4 } };
    const m3 = readings(live);
    run = () => Promise.resolve(three); metrics = () => Promise.resolve({ steps, epochs: [ep] });
    const asked3 = calls;
    ctx.handlers.status?.({ status: 'completed', error: null }); await tick();
    expect([m3.pending.get(), m3.shortNote.get()]).toEqual([true, null]);
    await tick(60_000);
    expect([calls - asked3, live.epochs.map((e) => e.epoch), m3.pending.get(), m3.final.get(), live.error]).toEqual([3, [1], false, false, undefined]);
    expect(m3.shortNote.get()?.title).toBe('Epochs 2–3 are missing from its history');
    await tick(120_000); expect([calls - asked3, vi.getTimerCount()]).toEqual([3, 0]);
  });
});
