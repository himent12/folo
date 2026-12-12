// @vitest-environment happy-dom
// LiveRun lifecycle tests: resume rewinding/reconciliation, queue/cloud/long-log SSE events, and stop race handling.
import { flush, signal } from 'fw';
import { afterEach, beforeEach, describe, expect, it } from 'vitest';
import { stopDescription, stoppedToast } from '../../routes/run/StopRun';
import { toast } from '$lib/ui/toast';
import type { Api } from './client';
import { hub } from './index';
import { deferred, logTime, makeEpoch, makeStep, setupLiveRun, teardownApi, tick } from './testHelpers.testing';
import type { Run, RunLogs, RunMetrics } from './types';

afterEach(teardownApi);

describe('LiveRun resume reconciliation', () => {
  let ctx: Awaited<ReturnType<typeof setupLiveRun>>;
  let serverStatus: Run['status'] = 'stopped', serverStep = 4, hold = false;
  let history: RunMetrics, gate: Promise<RunMetrics> | null = null, snapGate: Promise<Run> | null = null;

  const at = (n: number, epoch: number, total = 3) => makeStep(n, epoch, total);
  const startRun = async () => { const m = ctx.mount(); await tick(); return m; };
  const resumeQueued = (live: Awaited<ReturnType<typeof startRun>>['live']) =>
    live.resume(() => Promise.resolve({ ...ctx.snapshot, status: 'queued', step: 4, epoch: 2 }));
  const resetServer = (status: Run['status'] = 'stopped') => {
    [serverStatus, hold, gate, snapGate, serverStep] = [status, false, null, null, 4];
    history = { steps: [at(1, 1), at(2, 1), at(3, 2), at(4, 2)], epochs: [makeEpoch(1)] };
  };

  beforeEach(async () => {
    ctx = await setupLiveRun();
    resetServer();
    ctx.setFake({
      run: () => {
        if (hold) return new Promise<Run>(() => {});
        const g = snapGate; snapGate = null;
        return g ?? Promise.resolve({ ...ctx.snapshot, status: serverStatus, step: serverStep, epoch: 2, best: { epoch: 1, map50_95: 0.3 } });
      },
      runMetrics: () => { const g = gate; gate = null; return g ?? Promise.resolve(history); },
    });
  });

  it('rewinds to last finished epoch, respects earlier SSE status, drops pre-resume history, and handles concurrent terminal syncs', async () => {
    const { live: l1, stop: s1 } = await startRun();
    serverStatus = 'queued'; await resumeQueued(l1); await tick();
    expect([l1.steps.map((s) => s.step), l1.run?.epoch, l1.run?.step]).toEqual([[1, 2], 1, 2]);
    history = { steps: [at(1, 1), at(2, 1), at(3, 2, 70), at(4, 2, 60), at(5, 3)], epochs: [makeEpoch(1), makeEpoch(2)] };
    serverStatus = 'completed'; ctx.handlers.reconnect?.(); await tick();
    expect([l1.steps.map((s) => s.step), l1.steps[2]?.loss.total]).toEqual([[1, 2, 3, 4, 5], 70]);
    s1();

    resetServer();
    const { live: l2, stop: s2 } = await startRun();
    hold = true;
    const response = deferred<Run>(), pending = l2.resume(() => response.promise);
    serverStatus = 'running'; ctx.handlers.status?.({ status: 'running', error: null });
    expect(l2.steps.map((s) => s.step)).toEqual([1, 2]);
    response.resolve({ ...ctx.snapshot, status: 'queued', step: 4, epoch: 2 });
    await pending; await tick(); expect(l2.run?.status).toBe('running');
    s2();

    resetServer();
    const { live: l3, stop: s3 } = await startRun();
    const old = deferred<RunMetrics>(); gate = old.promise; ctx.handlers.reconnect?.();
    serverStatus = 'running'; await resumeQueued(l3);
    ctx.handlers.step?.(at(3, 2, 70)); ctx.handlers.step?.(at(4, 2, 60));
    history = { steps: [at(1, 1), at(2, 1), at(3, 2, 70), at(4, 2, 60)], epochs: [makeEpoch(1)] };
    old.resolve({ steps: [at(1, 1), at(2, 1), at(3, 2), at(4, 2)], epochs: [makeEpoch(1)] }); await tick();
    expect(l3.steps.map((s) => [s.step, s.loss.total])).toEqual([[1, 3], [2, 3], [3, 70], [4, 60]]);
    s3();

    resetServer('running');
    const { live: l4, stop: s4 } = await startRun();
    const late = deferred<Run>(); snapGate = late.promise;
    ctx.handlers.status?.({ status: 'stopped', error: null }); await resumeQueued(l4);
    late.resolve({ ...ctx.snapshot, status: 'stopped', step: 4, epoch: 2 }); await tick();
    expect(l4.run?.status).not.toBe('stopped');
    s4();

    resetServer('running');
    const { live: l5 } = await startRun();
    const stale = deferred<RunMetrics>(); gate = stale.promise; ctx.handlers.reconnect?.();
    ctx.handlers.step?.(at(5, 3));
    history = { steps: [at(1, 1), at(2, 1), at(3, 2), at(4, 2), at(5, 3)], epochs: [makeEpoch(1), makeEpoch(2), makeEpoch(3)] };
    serverStatus = 'completed'; ctx.handlers.epoch?.(makeEpoch(3)); ctx.handlers.status?.({ status: 'completed', error: null }); await tick();
    stale.resolve({ steps: [at(1, 1), at(2, 1)], epochs: [] }); await tick();
    expect([l5.steps.map((s) => s.step), l5.epochs.map((e) => e.epoch), l5.run?.status]).toEqual([[1, 2, 3, 4, 5], [1, 2, 3], 'completed']);
  });
});

describe('LiveRun queue, cloud, and long-log accounting', () => {
  it('reconciles SSE queue/cloud events over older snapshots and tracks long-log totals', async () => {
    const ctx = await setupLiveRun('run_q7c5');
    const started = { ...ctx.snapshot, status: 'running' as const, queue_position: null, resolved: { optimizer: 'adamw', lr0: 0.000833 } as Run['resolved'] };
    let snap: Run = ctx.snapshot;
    ctx.setFake({ run: () => Promise.resolve(snap) });
    const { live: l1, stop: s1 } = ctx.mount(); await tick();
    expect(l1.run?.queue_position).toBe(2);
    ctx.handlers.queue?.({ position: 1, waiting: 2 }); expect([l1.run?.queue_position, l1.waiting]).toEqual([1, 2]);
    snap = started; ctx.handlers.status?.({ status: 'running', error: null }); await tick();
    expect([l1.run?.queue_position, l1.run?.resolved?.lr0]).toEqual([null, 0.000833]);
    s1();

    const qSnap = deferred<Run>();
    ctx.setFake({ run: () => qSnap.promise });
    const { live: lq, stop: sq } = ctx.mount();
    ctx.handlers.queue?.({ position: 1, waiting: 2 }); qSnap.resolve(ctx.snapshot); await tick();
    expect([lq.run?.status, lq.run?.queue_position, lq.waiting]).toEqual(['queued', 1, 2]);
    sq();

    const cloudCtx = await setupLiveRun('run_c9e4', 'cloud-upload');
    const cSnap = deferred<Run>(); cloudCtx.setFake({ run: () => cSnap.promise });
    const { live: lc, stop: sc } = cloudCtx.mount();
    const next = { ...cloudCtx.snapshot.cloud!, phase: 'training', progress: null };
    cloudCtx.handlers.cloud?.(next); cSnap.resolve(cloudCtx.snapshot); await tick();
    expect(lc.run?.cloud?.phase).toBe('training');
    cloudCtx.handlers.cloud?.({ ...next, phase: 'collecting', progress: { done_bytes: 1, total_bytes: 2 } });
    expect(lc.run?.cloud).toMatchObject({ phase: 'collecting', progress: { done_bytes: 1, total_bytes: 2 } });
    sc();

    const lines = Array.from({ length: 2000 }, (_, i) => ({ t: logTime(i), level: 'info' as const, message: `epoch ${i + 705}` }));
    let logD = deferred<RunLogs>();
    ctx.setFake({ run: () => Promise.resolve({ ...ctx.snapshot, status: 'running' }), runLogs: () => logD.promise });
    const { live: l2 } = ctx.mount();
    for (let i = 0; i < 10; i++) ctx.handlers.log?.({ t: logTime(i % 2 ? 2000 + i : 100 + i), level: 'info', message: `late ${i}` });
    logD.resolve({ lines, total: 2704 }); await tick();
    expect([l2.logs.length, l2.logsEarlier]).toEqual([2000, 714]);
    logD = deferred(); ctx.handlers.reconnect?.(); logD.resolve({ lines: lines.slice(-500) }); await tick();
    expect(l2.logsEarlier).toBe(714);
  });
});

describe('LiveRun.stop and stoppedToast', () => {
  let ctx: Awaited<ReturnType<typeof setupLiveRun>>;
  let serverStatus: Run['status'] = 'running';

  beforeEach(async () => {
    ctx = await setupLiveRun();
    serverStatus = 'running';
    ctx.setFake({ run: () => Promise.resolve({ ...ctx.snapshot, status: serverStatus, step: 2 }) });
  });

  const stoppingSnap = () => ({ ...ctx.snapshot, status: 'stopping' as const, step: 2 });

  it('prefers newer stream/attempt state over late stop answers and ignores answers after run switch', async () => {
    const m1 = ctx.mount(); await tick();
    const a1 = deferred<Run>(), p1 = m1.live.stop(() => a1.promise);
    serverStatus = 'completed'; ctx.handlers.status?.({ status: 'completed', error: null }); await tick();
    a1.resolve(stoppingSnap()); const now1 = await p1;
    expect([now1?.status, m1.live.run?.status]).toEqual(['completed', 'completed']);
    stoppedToast(now1!, 0);
    expect(toast.items.map((t) => [t.title, t.detail])).toEqual([[`${ctx.snapshot.name} completed`, 'It finished before the stop took effect, with all its results.']]);
    m1.stop();

    serverStatus = 'running';
    const m2 = ctx.mount(); await tick();
    const now2 = await m2.live.stop(() => Promise.resolve(stoppingSnap()));
    expect([now2?.status, m2.live.run?.status]).toEqual(['stopping', 'stopping']);
    m2.stop();

    const runId = signal<string>('run_a');
    (hub.api as Partial<Api>).run = (id) => Promise.resolve({ ...ctx.snapshot, id, name: id, status: id === 'run_a' ? 'running' : 'completed', step: 2 });
    const { live } = ctx.mount(() => runId.get()); await tick();
    const [stopA, resumeA] = [deferred<Run>(), deferred<Run>()];
    const pStop = live.stop(() => stopA.promise), pRes = live.resume(() => resumeA.promise);
    runId.set('run_b'); flush(); await tick();
    stopA.resolve({ ...ctx.snapshot, id: 'run_a', name: 'run_a', status: 'stopping', step: 2 });
    resumeA.resolve({ ...ctx.snapshot, id: 'run_a', name: 'run_a', status: 'queued', step: 1 });
    await Promise.all([pStop, pRes]);
    expect([live.run?.id, live.run?.status, live.server?.id]).toEqual(['run_b', 'completed', 'run_b']);
  });

  it('formats stoppedToast and stopDescription accurately across statuses', () => {
    stoppedToast({ name: 'r', epoch: 1, status: 'stopping' }, 0);
    stoppedToast({ name: 'r', epoch: 1, status: 'stopped' }, 0);
    stoppedToast({ name: 's', epoch: 3, status: 'stopped' }, 2);
    stoppedToast({ name: 'f', epoch: 1, status: 'failed' }, 0);
    stoppedToast({ name: 'r', epoch: 2, status: 'running' }, 1);
    expect(toast.items.map((t) => [t.title, t.detail])).toEqual([
      ['Stopping r', 'No epoch had finished yet. Unless one finishes before it stops, nothing is saved.'],
      ['Stopped r', undefined],
      ['Stopped s', 'The checkpoint from epoch 2 is kept.'],
      ['f failed', 'Its page has the error and the log.'],
    ]);
    expect(stopDescription({ status: 'running' }, 0)).toBe('Training stops after the current step. No epoch has finished yet: unless one finishes first, nothing is saved.');
  });
});
