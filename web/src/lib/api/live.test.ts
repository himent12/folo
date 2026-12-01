// @vitest-environment happy-dom
// LiveRun stream ordering, frame batching, chunked log trimming, and end-of-run results reconciliation (#309, #327).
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

describe('LiveRun ordering, liveness, and errors', () => {
  let ctx: Awaited<ReturnType<typeof setupLiveRun>>;
  let metrics: ReturnType<typeof deferred<RunMetrics>>;

  beforeEach(async () => {
    ctx = await setupLiveRun();
    metrics = deferred<RunMetrics>();
    ctx.setFake({ runMetrics: () => metrics.promise });
  });

  it('marks lost only after grace, recovers on step or sync, and exposes streamedRun/streamedStatus', async () => {
    const { live, stop } = ctx.mount();
    expect(streamedRun('run_7d1e')).toBeUndefined();
    metrics.resolve({ steps: [], epochs: [] });
    ctx.handlers.connection?.('open');
    await tick(1000);
    ctx.handlers.step?.({ ...makeStep(3), epoch: 59 });
    const heard = Date.now();
    await tick(1000);
    expect([streamedRun('run_7d1e')?.epoch, streamedRun('run_other')]).toEqual([59, undefined]);
    ctx.handlers.connection?.('reconnecting');
    await tick(STREAM_GRACE_MS - 1000);
    ctx.handlers.connection?.('reconnecting');
    expect(live.lost).toBeNull();
    await tick(1000);
    expect([live.lost, streamedRun('run_7d1e')]).toEqual([heard, undefined]);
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
    stop();
    expect(streamedRun('run_7d1e')).toBeUndefined();
  });

  it('streamedStatus updates only on status or liveness changes, not on step ticks', async () => {
    const seen: (string | undefined)[] = [];
    const stop = root(() => {
      new LiveRun(() => 'run_7d1e');
      effect(() => void seen.push(streamedStatus('run_7d1e')));
    });
    flush();
    expect(seen).toEqual([undefined]);
    metrics.resolve({ steps: [], epochs: [] });
    ctx.handlers.connection?.('open');
    await tick();
    flush();
    expect(seen).toEqual([undefined, 'running']);
    ctx.handlers.step?.(makeStep(3));
    await tick(20);
    ctx.handlers.step?.(makeStep(4));
    await tick(20);
    flush();
    expect(seen).toEqual([undefined, 'running']);
    ctx.handlers.status?.({ status: 'completed', error: null });
    flush();
    expect(seen).toEqual([undefined, 'running', 'completed']);
    stop();
    expect(streamedStatus('run_7d1e')).toBeUndefined();
  });

  it('closes stream on 404 (on reconnect or initial load), avoids double onEnded, and keeps stream open on metrics-only 404', async () => {
    const closes = vi.fn();
    let h: RunEventHandlers = {};
    hub.api.runEvents = (_id, cb) => ((h = cb), closes);
    const { live, stop } = ctx.mount();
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
    expect([asked.mock.calls.length, live.lost]).toEqual([n, null]);
    stop();

    const closes2 = vi.fn();
    const onEnded = vi.fn();
    let h2: RunEventHandlers = {};
    const doneSnap: Run = { ...ctx.snapshot, status: 'completed', epoch: 2, epochs: 2, step: 4, best: { epoch: 2, map50_95: 0.3 } };
    hub.api = { ...hub.api, run: vi.fn(async () => doneSnap), runMetrics: vi.fn(async () => ({ steps: [makeStep(1), makeStep(2)], epochs: [makeEpoch(1), makeEpoch(2)] })), runEvents: (_id, cb) => ((h2 = cb), closes2) } as Api;
    const { live: l2, stop: s2 } = ctx.mount(() => 'run_7d1e', { onEnded });
    h2.connection?.('open');
    await tick();
    expect([l2.run?.status, onEnded.mock.calls.length]).toEqual(['completed', 1]);
    hub.api.run = vi.fn(() => Promise.reject(gone));
    h2.connection?.('reconnecting');
    await tick();
    expect([l2.error, l2.run, l2.loading, l2.lost, closes2.mock.calls.length, onEnded.mock.calls.length]).toEqual([gone, undefined, false, null, 1, 1]);
    s2();

    const closes3 = vi.fn();
    let h3: RunEventHandlers = {};
    const runSpy = vi.fn(() => Promise.reject(gone));
    hub.api = { ...hub.api, run: runSpy, runMetrics: vi.fn(() => Promise.reject(gone)), runLogs: vi.fn(() => Promise.reject(gone)), runEvents: (_id, cb) => ((h3 = cb), closes3) } as Api;
    const { live: l3, stop: s3 } = ctx.mount(() => 'run_missing');
    await tick();
    expect([l3.error, l3.loading, l3.connection, l3.lost, closes3.mock.calls.length]).toEqual([gone, false, 'idle', null, 1]);
    const c3 = runSpy.mock.calls.length;
    h3.connection?.('reconnecting');
    await tick(60_000);
    expect(runSpy.mock.calls.length).toBe(c3);
    s3();

    const closes4 = vi.fn();
    let h4: RunEventHandlers = {};
    hub.api = { ...hub.api, run: vi.fn(async () => ({ ...ctx.snapshot, status: 'running', step: 2 })), runMetrics: vi.fn(() => Promise.reject(new ApiError(404, 'http_404', 'Not Found'))), runLogs: vi.fn(async () => ({ lines: [] })), runEvents: (_id, cb) => ((h4 = cb), closes4) } as Api;
    const { live: l4, stop: s4 } = ctx.mount();
    await tick();
    expect([l4.error instanceof ApiError, l4.loading, closes4.mock.calls.length]).toEqual([true, false, 0]);
    h4.connection?.('open');
    expect(l4.connection).toBe('open');
    s4();

    const closes5 = vi.fn();
    hub.api = { ...hub.api, run: vi.fn(() => Promise.reject(new ApiError(503, 'http_503', 'Service Unavailable'))), runMetrics: vi.fn(() => Promise.reject(new ApiError(404, 'http_404', 'Not Found'))), runLogs: vi.fn(async () => ({ lines: [] })), runEvents: () => closes5 } as Api;
    const { live: l5 } = ctx.mount();
    await tick();
    expect([l5.error instanceof ApiError, l5.loading, closes5.mock.calls.length]).toEqual([true, false, 0]);
  });

  it('learns steps_per_epoch from events or fallback fetch, skips logs when disabled, and respects connectError', async () => {
    let spe = 0;
    hub.api = { ...hub.api, run: () => Promise.resolve({ ...ctx.snapshot, status: 'running', step: 0, steps_per_epoch: spe }) } as Api;
    const { live: l1, stop: s1 } = ctx.mount();
    metrics.resolve({ steps: [], epochs: [] });
    await tick();
    expect(l1.run?.steps_per_epoch).toBe(0);
    metrics = deferred<RunMetrics>();
    ctx.handlers.reconnect?.();
    await tick();
    spe = 12;
    ctx.handlers.step?.(makeStep(1));
    await tick();
    expect([l1.run?.steps_per_epoch, l1.run?.step]).toEqual([12, 1]);
    metrics.resolve({ steps: [], epochs: [] });
    await tick();
    expect(l1.run?.steps_per_epoch).toBe(12);
    s1();

    let reads = 0;
    metrics = deferred<RunMetrics>();
    hub.api = { ...hub.api, run: () => (reads++, Promise.resolve({ ...ctx.snapshot, status: 'running', step: 0, steps_per_epoch: 0 })), runMetrics: () => metrics.promise } as Api;
    const { live: l2, stop: s2 } = ctx.mount();
    metrics.resolve({ steps: [], epochs: [] });
    await tick();
    const before = reads;
    ctx.handlers.status?.({ status: 'running', error: null, steps_per_epoch: 12, epochs: 3 });
    expect([l2.run?.steps_per_epoch, l2.run?.epochs]).toEqual([12, 3]);
    ctx.handlers.step?.({ ...makeStep(1), steps_per_epoch: 12, epochs: 3 });
    await tick();
    expect(reads).toBe(before);
    ctx.handlers.status?.({ status: 'running', error: null, steps_per_epoch: 0, epochs: 3 });
    expect(l2.run?.steps_per_epoch).toBe(12);
    s2();

    const runLogs = vi.fn(() => Promise.resolve({ lines: [{ t: '2026-11-08T14:00:00Z', level: 'info' as const, message: 'hi' }] }));
    metrics = deferred<RunMetrics>();
    hub.api = { ...hub.api, runLogs, runMetrics: () => metrics.promise } as Api;
    const { live: l3, stop: s3 } = ctx.mount(() => 'run_7d1e', { logs: false });
    metrics.resolve({ steps: [], epochs: [] });
    ctx.handlers.connection?.('open');
    await tick();
    ctx.handlers.log?.({ t: '2026-11-08T14:00:01Z', level: 'info', message: 'streamed' });
    await tick(20);
    expect(runLogs).not.toHaveBeenCalled();
    expect([l3.logs, l3.logsEarlier]).toEqual([[], 0]);
    s3();

    const refused = new ApiError(0, 'connect_refused', 'This server needs a token.');
    vi.spyOn(hub, 'connectError', 'get').mockReturnValue(refused);
    const connectSpy = vi.spyOn(hub, 'connect').mockResolvedValue(undefined);
    hub.mode = 'connecting';
    const { live: l4 } = ctx.mount();
    expect([l4.loading, l4.error]).toEqual([false, refused]);
    l4.retry();
    expect(connectSpy).toHaveBeenCalledTimes(1);
  });

  it('preserves in-flight events, reloads on open, retries failed syncs, and handles terminal sync races', async () => {
    const { live: l1, stop: s1 } = ctx.mount();
    ctx.handlers.step?.(makeStep(3));
    ctx.handlers.status?.({ status: 'stopping', error: null });
    metrics.resolve({ steps: [makeStep(1), makeStep(2)], epochs: [] });
    await tick();
    expect([l1.steps.map((s) => s.step), l1.run?.status, l1.run?.step]).toEqual([[1, 2, 3], 'stopping', 3]);
    metrics = deferred<RunMetrics>();
    ctx.handlers.reconnect?.();
    ctx.handlers.step?.(makeStep(4));
    metrics.resolve({ steps: [1, 2, 3].map((n) => makeStep(n)), epochs: [] });
    await tick();
    expect(l1.steps.map((s) => s.step)).toEqual([1, 2, 3, 4]);
    s1();

    metrics = deferred<RunMetrics>();
    const { live: l2, stop: s2 } = ctx.mount();
    metrics.resolve({ steps: [makeStep(1), makeStep(2)], epochs: [] });
    await tick();
    let fail = true;
    hub.api.runMetrics = () => (fail ? Promise.reject(new Error('flaky')) : Promise.resolve({ steps: [1, 2, 3].map((n) => makeStep(n)), epochs: [] }));
    ctx.handlers.connection?.('open');
    await tick();
    expect(l2.steps.map((s) => s.step)).toEqual([1, 2]);
    fail = false;
    await tick(1000);
    expect(l2.steps.map((s) => s.step)).toEqual([1, 2, 3]);
    s2();

    hub.api.runMetrics = () => Promise.reject(new Error('500'));
    const { live: l3, stop: s3 } = ctx.mount();
    ctx.handlers.status?.({ status: 'stopped', error: null });
    await tick();
    expect([l3.run !== undefined, l3.error instanceof Error]).toEqual([true, true]);
    hub.api.runMetrics = () => Promise.resolve({ steps: [makeStep(1)], epochs: [] });
    ctx.handlers.reconnect?.();
    await tick();
    expect([l3.error, l3.steps.length]).toEqual([undefined, 1]);
    s3();

    let calls = 0;
    metrics = deferred<RunMetrics>();
    hub.api.run = () => (calls++, Promise.resolve({ ...ctx.snapshot, status: calls > 1 ? 'completed' : 'running', model_id: calls > 1 ? 'm_new' : null }));
    hub.api.runMetrics = () => metrics.promise;
    const { live: l4 } = ctx.mount();
    ctx.handlers.status?.({ status: 'completed', error: null });
    await tick();
    metrics.resolve({ steps: [makeStep(1)], epochs: [] });
    await tick();
    expect([l4.run?.status, l4.run?.model_id]).toEqual(['completed', 'm_new']);
  });

  it('deduplicates completed-run syncs, shares terminal snapshot requests, and handles stopped->completed & metrics errors (#309)', async () => {
    const doneSnap: Run = { ...ctx.snapshot, status: 'completed', epoch: 2, epochs: 2, step: 4, best: { epoch: 2, map50_95: 0.3 }, model_id: 'm_done' };
    const full = { steps: [makeStep(1), makeStep(2)], epochs: [makeEpoch(1), makeEpoch(2)] };
    const runSpy = vi.fn(async () => doneSnap);
    const metricsSpy = vi.fn(async () => full);
    const logsSpy = vi.fn(async () => ({ lines: [] }));
    hub.api = { ...hub.api, run: runSpy, runMetrics: metricsSpy, runLogs: logsSpy } as Api;
    const { live: l1, stop: s1 } = ctx.mount();
    await tick();
    ctx.handlers.connection?.('open');
    ctx.handlers.status?.({ status: 'completed', error: null });
    await tick();
    expect([l1.run?.status, runSpy.mock.calls.length, metricsSpy.mock.calls.length, logsSpy.mock.calls.length]).toEqual(['completed', 1, 1, 1]);
    s1();

    const [first, second] = [deferred<RunMetrics>(), deferred<RunMetrics>()];
    let mc = 0;
    const r2 = vi.fn(async () => doneSnap);
    const m2 = vi.fn(() => (++mc === 1 ? first.promise : mc === 2 ? second.promise : Promise.resolve(full)));
    const lg2 = vi.fn(async () => ({ lines: [] }));
    hub.api = { ...hub.api, run: r2, runMetrics: m2, runLogs: lg2 } as Api;
    const { live: l2, stop: s2 } = ctx.mount();
    ctx.handlers.connection?.('open');
    ctx.handlers.status?.({ status: 'completed', error: null });
    first.resolve(full);
    second.resolve(full);
    await tick();
    expect([l2.run?.status, r2.mock.calls.length, m2.mock.calls.length, lg2.mock.calls.length]).toEqual(['completed', 2, 2, 2]);
    s2();

    let ended = false;
    const r3 = vi.fn(async () => ({ ...ctx.snapshot, status: ended ? ('completed' as const) : ('running' as const), epoch: 2, epochs: 2, best: { epoch: 2, map50_95: 0.3 }, model_id: ended ? 'm_final' : null }));
    const m3 = vi.fn(async () => ({ steps: ended ? [1, 2, 3].map((n) => makeStep(n)) : [makeStep(1), makeStep(2)], epochs: [makeEpoch(1), makeEpoch(2)] }));
    const lg3 = vi.fn(async () => ({ lines: [] }));
    hub.api = { ...hub.api, run: r3, runMetrics: m3, runLogs: lg3 } as Api;
    const { live: l3, stop: s3 } = ctx.mount();
    await tick();
    ctx.handlers.connection?.('open');
    await tick();
    expect(r3).toHaveBeenCalledTimes(2);
    ctx.handlers.step?.(makeStep(3));
    ended = true;
    ctx.handlers.status?.({ status: 'completed', error: null });
    await tick();
    expect([l3.run?.status, l3.run?.model_id, l3.steps.map((s) => s.step), r3.mock.calls.length, m3.mock.calls.length, lg3.mock.calls.length]).toEqual(['completed', 'm_final', [1, 2, 3], 3, 3, 3]);
    s3();

    let completed = false;
    hub.api = {
      ...hub.api,
      run: vi.fn(async () => ({ ...ctx.snapshot, status: completed ? ('completed' as const) : ('stopped' as const), epoch: completed ? 2 : 1, epochs: 2, best: { epoch: completed ? 2 : 1, map50_95: 0.3 }, model_id: completed ? 'm_resumed' : null })),
      runMetrics: vi.fn(async () => ({ steps: completed ? [makeStep(1), makeStep(2)] : [makeStep(1)], epochs: completed ? [makeEpoch(1), makeEpoch(2)] : [makeEpoch(1)] })),
      runLogs: vi.fn(async () => ({ lines: [] })),
    } as Api;
    const { live: l4, stop: s4 } = ctx.mount();
    await tick();
    expect([l4.run?.status, l4.run?.model_id]).toEqual(['stopped', null]);
    completed = true;
    ctx.handlers.status?.({ status: 'completed', error: null });
    await tick();
    expect([l4.run?.status, l4.run?.model_id, l4.epochs.map((e) => e.epoch)]).toEqual(['completed', 'm_resumed', [1, 2]]);
    s4();

    hub.api = { ...hub.api, run: vi.fn(async () => doneSnap), runMetrics: vi.fn(async () => { throw new Error('metrics unavailable'); }), runLogs: vi.fn(async () => ({ lines: [] })) } as Api;
    const { live: l5, stop: s5 } = ctx.mount();
    ctx.handlers.connection?.('open');
    await tick();
    expect(l5.run).toBeUndefined();
    ctx.handlers.status?.({ status: 'completed', error: null });
    await tick();
    expect([l5.run?.status, l5.run?.model_id]).toEqual(['completed', 'm_done']);
    s5();

    const [firstSnap, openSnap, firstMetrics, openMetrics] = [deferred<Run>(), deferred<Run>(), deferred<RunMetrics>(), deferred<RunMetrics>()];
    let [rc, mc6] = [0, 0];
    const runningSnap: Run = { ...ctx.snapshot, status: 'running', epoch: 1, epochs: 2, best: { epoch: 1, map50_95: 0.2 }, model_id: null };
    const finalSnap: Run = { ...ctx.snapshot, status: 'completed', epoch: 2, epochs: 2, best: { epoch: 2, map50_95: 0.4 }, model_id: 'm_final' };
    hub.api = {
      ...hub.api,
      run: vi.fn(() => (++rc === 1 ? firstSnap.promise : rc === 2 ? openSnap.promise : Promise.resolve(finalSnap))),
      runMetrics: vi.fn(() => (++mc6 === 1 ? firstMetrics.promise : mc6 === 2 ? openMetrics.promise : Promise.resolve(full))),
      runLogs: vi.fn(async () => ({ lines: [] })),
    } as Api;
    const { live: l6 } = ctx.mount();
    ctx.handlers.connection?.('open');
    ctx.handlers.status?.({ status: 'completed', error: null });
    firstSnap.resolve(runningSnap);
    openSnap.resolve(runningSnap);
    firstMetrics.resolve({ steps: [makeStep(1)], epochs: [makeEpoch(1)] });
    openMetrics.resolve({ steps: [makeStep(1)], epochs: [makeEpoch(1)] });
    await tick();
    expect([l6.run?.status, l6.run?.model_id, l6.epochs.map((e) => e.epoch)]).toEqual(['completed', 'm_final', [1, 2]]);
  });
});

describe('LiveRun frame batching and chunked log trimming', () => {
  let ctx: Awaited<ReturnType<typeof setupLiveRun>>;
  beforeEach(async () => { ctx = await setupLiveRun(); });

  it('coalesces step bursts into one animation frame, trims logs in batches, and flushes pending steps on status', async () => {
    ctx.setFake({ run: () => Promise.resolve({ ...ctx.snapshot, status: 'running', step: 2, steps_per_epoch: 0 }), runMetrics: () => Promise.resolve({ steps: [makeStep(1), makeStep(2)], epochs: [] }) });
    let live!: LiveRun;
    let [runUpdates, versionUpdates] = [0, 0];
    const stop1 = root(() => {
      live = new LiveRun(() => 'run_7d1e');
      effect(() => { void live.run; runUpdates++; });
      effect(() => { void live.version; versionUpdates++; });
    });
    flush();
    await tick(20);
    runUpdates = versionUpdates = 0;
    for (let i = 3; i <= 22; i++) ctx.handlers.step?.({ ...makeStep(i, i), eta_s: 100 - i, ...(i === 5 ? { steps_per_epoch: 42 } : {}) });
    flush();
    expect([runUpdates, versionUpdates, live.steps.at(-1)?.step]).toEqual([0, 0, 22]);
    await tick(20);
    expect([runUpdates, versionUpdates, live.run?.step, live.run?.epoch, live.run?.eta_s, live.run?.steps_per_epoch]).toEqual([1, 1, 22, 22, 78, 42]);
    stop1();

    const initial = Array.from({ length: MAX_LOGS }, (_, i) => ({ t: logTime(i), level: 'info' as const, message: `init ${i}` }));
    ctx.setFake({ run: () => Promise.resolve({ ...ctx.snapshot, status: 'running' }), runLogs: () => Promise.resolve({ lines: initial, total: MAX_LOGS }) });
    const { live: l2, stop: stop2 } = ctx.mount();
    await tick();
    expect([l2.logs.length, l2.logsEarlier]).toEqual([MAX_LOGS, 0]);
    for (let i = 0; i < LOG_TRIM_BATCH - 1; i++) ctx.handlers.log?.({ t: logTime(MAX_LOGS + i), level: 'info', message: `stream ${i}` });
    expect([l2.logs.length, l2.logsEarlier]).toEqual([MAX_LOGS + LOG_TRIM_BATCH - 1, 0]);
    ctx.handlers.log?.({ t: logTime(MAX_LOGS + LOG_TRIM_BATCH - 1), level: 'info', message: `stream ${LOG_TRIM_BATCH - 1}` });
    expect([l2.logs.length, l2.logsEarlier]).toEqual([MAX_LOGS, LOG_TRIM_BATCH]);
    for (let i = 0; i < 10; i++) ctx.handlers.log?.({ t: logTime(MAX_LOGS + LOG_TRIM_BATCH + i), level: 'info', message: `buf ${i}` });
    expect(l2.logs.length).toBe(MAX_LOGS + 10);
    hub.api.runLogs = () => Promise.resolve({ lines: l2.logs.slice(-500) });
    ctx.handlers.reconnect?.();
    await tick();
    expect([l2.logs.length, l2.logsEarlier]).toEqual([MAX_LOGS, LOG_TRIM_BATCH + 10]);
    stop2();

    ctx.setFake({ run: () => Promise.resolve({ ...ctx.snapshot, status: 'running', step: 2, steps_per_epoch: 10 }), runMetrics: () => Promise.resolve({ steps: [makeStep(1), makeStep(2)], epochs: [] }) });
    let l3!: LiveRun;
    let updates3 = 0;
    root(() => { l3 = new LiveRun(() => 'run_7d1e'); effect(() => { void l3.run; updates3++; }); });
    flush();
    await tick(20);
    updates3 = 0;
    ctx.handlers.step?.({ ...makeStep(9, 3), eta_s: 42 });
    ctx.handlers.status?.({ status: 'stopping', error: null });
    flush();
    expect([l3.run?.status, l3.run?.step, l3.run?.epoch, updates3]).toEqual(['stopping', 9, 3, 1]);
    await tick(20);
    expect([updates3, l3.run?.step]).toEqual([1, 9]);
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
  let calls = 0;
  let signals: (AbortSignal | undefined)[] = [];
  let live!: LiveRun;
  let stop = () => {};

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
    ctx.handlers.connection?.('open');
    await tick();
    expect([live.run?.status, live.steps.length, live.epochs.length]).toEqual(['running', 4, 0]);
  });

  it('re-polls short history after reconnect, ignores stalled logs, and downloads slow final metrics once', async () => {
    const before = deferred<RunMetrics>();
    const after = deferred<Run>();
    metrics = () => before.promise;
    run = () => after.promise;
    ctx.handlers.reconnect?.();
    metrics = () => Promise.resolve({ steps, epochs: [ep] });
    run = () => Promise.resolve(completed);
    before.resolve({ steps, epochs: [] });
    after.resolve(completed);
    await tick();
    expect([live.run?.status, live.epochs.length, epochsValidated(live.server!)]).toEqual(['completed', 0, 1]);
    await tick(1000);
    expect(live.epochs.map((e) => e.epoch)).toEqual([1]);
    ctx.handlers.status?.({ status: 'completed', error: null });
    await tick();
    expect(live.epochs.map((e) => e.epoch)).toEqual([1]);
  });

  it('applies final metrics despite stalled logs, slow downloads, stale resync failures, and aborts on unmount', async () => {
    logs = () => new Promise(() => {});
    run = () => Promise.resolve(completed);
    metrics = () => Promise.resolve({ steps, epochs: [ep] });
    ctx.handlers.status?.({ status: 'completed', error: null });
    await tick();
    expect([live.epochs.map((e) => e.epoch), live.error]).toEqual([[1], undefined]);
    stop();

    ({ live, stop } = ctx.mount());
    ctx.handlers.connection?.('open');
    await tick();
    const slow = deferred<RunMetrics>();
    run = () => Promise.resolve(completed);
    metrics = () => slow.promise;
    ctx.handlers.status?.({ status: 'completed', error: null });
    const asked = calls;
    await tick(55_000);
    expect([live.error, calls]).toEqual([undefined, asked]);
    slow.resolve({ steps, epochs: [ep] });
    await tick(60_000);
    expect([live.error, calls, live.epochs.map((e) => e.epoch)]).toEqual([undefined, asked, [1]]);

    run = () => new Promise(() => {});
    metrics = () => new Promise(() => {});
    logs = () => new Promise(() => {});
    const before = signals.length;
    ctx.handlers.reconnect?.();
    ctx.handlers.connection?.('reconnecting');
    await tick();
    expect(signals.length - before).toBe(4);
    stop();
    expect(signals.every((s) => s?.aborted)).toBe(true);
    expect(vi.getTimerCount()).toBe(0);
  });

  it('ignores stale resync failure, publishes streamed end epoch immediately, waits for final snapshot, and stops after 3 short answers', async () => {
    const [stale, final] = [deferred<RunMetrics>(), deferred<RunMetrics>()];
    metrics = () => stale.promise;
    ctx.handlers.reconnect?.();
    metrics = () => final.promise;
    run = () => Promise.resolve(completed);
    ctx.handlers.status?.({ status: 'completed', error: null });
    await tick();
    const asked = calls;
    stale.reject(new Error('Boom.'));
    await tick(5000);
    expect([live.error, calls]).toEqual([undefined, asked]);
    final.resolve({ steps, epochs: [ep] });
    await tick();
    expect(live.epochs.map((e) => e.epoch)).toEqual([1]);
    stop();

    run = () => Promise.resolve(running);
    metrics = () => Promise.resolve({ steps, epochs: [] });
    ({ live, stop } = ctx.mount());
    ctx.handlers.connection?.('open');
    await tick();
    const final2 = deferred<RunMetrics>();
    metrics = () => final2.promise;
    run = () => Promise.resolve(completed);
    ctx.handlers.epoch?.(ep);
    const v = live.version;
    ctx.handlers.status?.({ status: 'completed', error: null });
    expect(live.version).toBeGreaterThan(v);
    expect(live.epochs).toHaveLength(1);
    final2.resolve({ steps, epochs: [ep] });
    await tick();
    expect(live.epochs).toHaveLength(1);
    stop();

    run = () => Promise.resolve(running);
    metrics = () => Promise.resolve({ steps, epochs: [] });
    ({ live, stop } = ctx.mount());
    ctx.handlers.connection?.('open');
    await tick();
    const two: Run = { ...completed, epochs: 2, epoch: 2, best: { epoch: 2, map50_95: 0.4 } };
    const m = readings(live);
    ctx.handlers.epoch?.(ep);
    ctx.handlers.connection?.('reconnecting');
    const [snap, history] = [deferred<Run>(), deferred<RunMetrics>()];
    run = () => snap.promise;
    metrics = () => history.promise;
    ctx.handlers.connection?.('open');
    ctx.handlers.reconnect?.();
    ctx.handlers.status?.({ status: 'completed', error: null });
    await tick();
    expect([live.run?.status, live.epochs.map((e) => e.epoch), live.results?.final, m.final.get(), m.pending.get()]).toEqual(['completed', [1], false, false, false]);
    snap.resolve(two);
    history.resolve({ steps, epochs: [ep, { ...ep, epoch: 2 }] });
    await tick();
    expect([live.epochs.map((e) => e.epoch), live.results?.final, m.final.get()]).toEqual([[1, 2], true, true]);
    stop();

    run = () => Promise.resolve(running);
    metrics = () => Promise.resolve({ steps, epochs: [] });
    ({ live, stop } = ctx.mount());
    ctx.handlers.connection?.('open');
    await tick();
    const three: Run = { ...completed, epochs: 3, epoch: 3, best: { epoch: 3, map50_95: 0.4 } };
    const m3 = readings(live);
    run = () => Promise.resolve(three);
    metrics = () => Promise.resolve({ steps, epochs: [ep] });
    const asked3 = calls;
    ctx.handlers.status?.({ status: 'completed', error: null });
    await tick();
    expect([m3.pending.get(), m3.shortNote.get()]).toEqual([true, null]);
    await tick(60_000);
    expect([calls - asked3, live.epochs.map((e) => e.epoch), m3.pending.get(), m3.final.get(), live.error]).toEqual([3, [1], false, false, undefined]);
    expect(m3.shortNote.get()).toEqual({
      title: 'Epochs 2–3 are missing from its history',
      why: "The run's record names 3 validated epochs; its history ends at epoch 1. The readings show what was recorded.",
    });
    await tick(120_000);
    expect([calls - asked3, vi.getTimerCount()]).toEqual([3, 0]);
  });
});
