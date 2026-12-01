// @vitest-environment happy-dom
// LiveRun lifecycle tests: resume rewinding/reconciliation, queue/cloud/long-log SSE events, and stop race handling (#382, #389).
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
  let serverStatus: Run['status'] = 'stopped';
  let history: RunMetrics;
  let gate: Promise<RunMetrics> | null = null;
  let serverStep = 4;
  let snapGate: Promise<Run> | null = null;
  let hold = false;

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
        const g = snapGate;
        snapGate = null;
        return g ?? Promise.resolve({ ...ctx.snapshot, status: serverStatus, step: serverStep, epoch: 2, best: { epoch: 1, map50_95: 0.3 } });
      },
      runMetrics: () => { const g = gate; gate = null; return g ?? Promise.resolve(history); },
    });
  });

  it('rewinds to last finished epoch, respects earlier SSE status, and accepts post-interruption history', async () => {
    const { live: l1, stop: s1 } = await startRun();
    expect(l1.steps.map((s) => s.step)).toEqual([1, 2, 3, 4]);
    serverStatus = 'queued';
    await resumeQueued(l1);
    expect([l1.steps.map((s) => s.step), l1.run?.epoch, l1.run?.step]).toEqual([[1, 2], 1, 2]);
    await tick();
    expect([l1.steps.map((s) => s.step), l1.run?.step, l1.run?.epoch]).toEqual([[1, 2], 2, 1]);
    ctx.handlers.step?.(at(3, 2, 90));
    expect(l1.steps.at(-1)?.loss.total).toBe(90);
    s1();

    resetServer();
    const { live: l2, stop: s2 } = await startRun();
    hold = true;
    const response = deferred<Run>();
    const pending = l2.resume(() => response.promise);
    serverStatus = 'running';
    ctx.handlers.status?.({ status: 'running', error: null });
    expect(l2.steps.map((s) => s.step)).toEqual([1, 2]);
    response.resolve({ ...ctx.snapshot, status: 'queued', step: 4, epoch: 2 });
    await pending;
    expect(l2.run?.status).toBe('running');
    await tick();
    expect(l2.run?.status).toBe('running');
    s2();

    resetServer();
    const { live: l3 } = await startRun();
    serverStatus = 'queued';
    await resumeQueued(l3);
    await tick();
    expect(l3.steps.map((s) => s.step)).toEqual([1, 2]);
    history = { steps: [at(1, 1), at(2, 1), at(3, 2, 70), at(4, 2, 60), at(5, 3), at(6, 3)], epochs: [makeEpoch(1), makeEpoch(2)] };
    serverStatus = 'completed';
    ctx.handlers.reconnect?.();
    await tick();
    expect([l3.steps.map((s) => s.step), l3.steps[2]?.loss.total]).toEqual([[1, 2, 3, 4, 5, 6], 70]);
  });

  it('drops pre-resume history, recovers stopped replays, preserves streamed replay steps, and keeps duplicate steps intact', async () => {
    const { live: l1, stop: s1 } = await startRun();
    const old = deferred<RunMetrics>();
    gate = old.promise;
    ctx.handlers.reconnect?.();
    serverStatus = 'running';
    await resumeQueued(l1);
    ctx.handlers.step?.(at(3, 2, 70));
    ctx.handlers.step?.(at(4, 2, 60));
    ctx.handlers.step?.(at(5, 3, 50));
    history = { steps: [at(1, 1), at(2, 1), at(3, 2, 70), at(4, 2, 60), at(5, 3, 50)], epochs: [makeEpoch(1), makeEpoch(2)] };
    old.resolve({ steps: [at(1, 1), at(2, 1), at(3, 2), at(4, 2)], epochs: [makeEpoch(1)] });
    await tick();
    expect(l1.steps.map((s) => [s.step, s.loss.total])).toEqual([[1, 3], [2, 3], [3, 70], [4, 60], [5, 50]]);
    s1();

    resetServer();
    const { live: l2, stop: s2 } = await startRun();
    serverStatus = 'queued';
    await resumeQueued(l2);
    history = { steps: [at(1, 1), at(2, 1), at(3, 2, 80)], epochs: [makeEpoch(1)] };
    serverStatus = 'stopped';
    serverStep = 3;
    ctx.handlers.reconnect?.();
    await tick();
    expect([l2.steps.map((s) => [s.step, s.loss.total]), l2.run?.step, l2.run?.status]).toEqual([[[1, 3], [2, 3], [3, 80]], 3, 'stopped']);
    s2();

    resetServer();
    const { live: l3, stop: s3 } = await startRun();
    serverStatus = 'running';
    const slow = deferred<RunMetrics>();
    gate = slow.promise;
    await resumeQueued(l3);
    ctx.handlers.reconnect?.();
    ctx.handlers.step?.(at(3, 2, 70));
    slow.resolve({ steps: [at(1, 1), at(2, 1), at(3, 2), at(4, 2)], epochs: [makeEpoch(1)] });
    await tick();
    expect(l3.steps.map((s) => [s.step, s.loss.total])).toEqual([[1, 3], [2, 3], [3, 70]]);
    s3();

    resetServer('running');
    const { live: l4, stop: s4 } = await startRun();
    ctx.handlers.step?.(at(3, 2));
    expect([l4.steps.map((s) => s.step), l4.epochs.map((e) => e.epoch)]).toEqual([[1, 2, 3, 4], [1]]);
    s4();

    resetServer();
    const { live: l5 } = await startRun();
    history = { steps: [at(1, 1), at(2, 1), at(3, 2, 80)], epochs: [makeEpoch(1)] };
    serverStep = 3;
    ctx.handlers.reconnect?.();
    await tick();
    expect([l5.steps.map((s) => [s.step, s.loss.total]), l5.run?.step]).toEqual([[[1, 3], [2, 3], [3, 80]], 3]);
  });

  it('ignores stale terminal snapshots/replays and fetches final history across concurrent loads', async () => {
    resetServer('running');
    const { live: l1, stop: s1 } = await startRun();
    const late = deferred<Run>();
    snapGate = late.promise;
    ctx.handlers.status?.({ status: 'stopped', error: null });
    await resumeQueued(l1);
    expect(l1.run?.status).toBe('queued');
    late.resolve({ ...ctx.snapshot, status: 'stopped', step: 4, epoch: 2 });
    await tick();
    expect(l1.run?.status).not.toBe('stopped');
    s1();

    resetServer();
    const { live: l2, stop: s2 } = await startRun();
    serverStatus = 'running';
    await resumeQueued(l2);
    const a = deferred<RunMetrics>();
    gate = a.promise;
    ctx.handlers.reconnect?.();
    ctx.handlers.step?.(at(3, 2, 70));
    history = { steps: [at(1, 1), at(2, 1), at(3, 2, 70)], epochs: [makeEpoch(1)] };
    serverStatus = 'stopped';
    serverStep = 3;
    ctx.handlers.status?.({ status: 'stopped', error: null });
    await tick();
    a.resolve({ steps: [at(1, 1), at(2, 1), at(3, 2), at(4, 2)], epochs: [makeEpoch(1)] });
    await tick();
    expect(l2.steps.map((s) => [s.step, s.loss.total])).toEqual([[1, 3], [2, 3], [3, 70]]);
    s2();

    resetServer('running');
    const { live: l3, stop: s3 } = await startRun();
    const a3 = deferred<RunMetrics>();
    gate = a3.promise;
    ctx.handlers.reconnect?.();
    ctx.handlers.step?.(at(5, 3));
    history = { steps: [at(1, 1), at(2, 1), at(3, 2), at(4, 2), at(5, 3)], epochs: [makeEpoch(1), makeEpoch(2)] };
    serverStatus = 'completed';
    ctx.handlers.reconnect?.();
    await tick();
    a3.resolve({ steps: [at(1, 1), at(2, 1), at(3, 2), at(4, 2)], epochs: [makeEpoch(1)] });
    await tick();
    expect(l3.steps.map((s) => s.step)).toEqual([1, 2, 3, 4, 5]);
    s3();

    resetServer('running');
    const { live: l4, stop: s4 } = await startRun();
    const a4 = deferred<RunMetrics>();
    gate = a4.promise;
    ctx.handlers.reconnect?.();
    ctx.handlers.step?.(at(5, 3));
    history = { steps: [at(1, 1), at(2, 1), at(3, 2), at(4, 2), at(5, 3)], epochs: [makeEpoch(1), makeEpoch(2), makeEpoch(3)] };
    serverStatus = 'completed';
    ctx.handlers.epoch?.(makeEpoch(3));
    ctx.handlers.status?.({ status: 'completed', error: null });
    await tick();
    a4.resolve({ steps: [at(1, 1), at(2, 1)], epochs: [] });
    await tick();
    expect([l4.steps.map((s) => s.step), l4.epochs.map((e) => e.epoch), l4.run?.status]).toEqual([[1, 2, 3, 4, 5], [1, 2, 3], 'completed']);
    s4();

    resetServer('running');
    const [first, second] = [deferred<RunMetrics>(), deferred<RunMetrics>()];
    gate = first.promise;
    const { live: l5, stop: s5 } = ctx.mount();
    gate = second.promise;
    ctx.handlers.connection?.('open');
    ctx.handlers.step?.(at(5, 3));
    history = { steps: [at(1, 1), at(2, 1), at(3, 2), at(4, 2), at(5, 3)], epochs: [makeEpoch(1), makeEpoch(2), makeEpoch(3)] };
    serverStatus = 'completed';
    ctx.handlers.status?.({ status: 'completed', error: null });
    const partial = { steps: [at(1, 1), at(2, 1)], epochs: [makeEpoch(1)] };
    first.resolve(partial);
    second.resolve(partial);
    await tick();
    expect(l5.steps.map((s) => s.step)).toEqual([1, 2, 3, 4, 5]);
    s5();

    resetServer('running');
    const { live: l6 } = await startRun();
    serverStatus = 'completed';
    history = { steps: [at(1, 1), at(2, 1)], epochs: [makeEpoch(1)] };
    ctx.handlers.reconnect?.();
    await tick();
    expect(l6.run?.status).toBe('completed');
    history = { steps: [at(1, 1), at(2, 1), at(3, 2), at(4, 2), at(5, 3)], epochs: [makeEpoch(1), makeEpoch(2), makeEpoch(3)] };
    ctx.handlers.status?.({ status: 'completed', error: null });
    await tick();
    expect(l6.steps.map((s) => s.step)).toEqual([1, 2, 3, 4, 5]);
  });
});

describe('LiveRun queue, cloud, and long-log accounting', () => {
  it('reconciles SSE queue positions across initial snapshots, reconnects, and run start', async () => {
    const ctx = await setupLiveRun('run_q7c5');
    const started = { ...ctx.snapshot, status: 'running' as const, queue_position: null, resolved: { optimizer: 'adamw', lr0: 0.000833 } as Run['resolved'] };
    let snap: Run = ctx.snapshot;
    ctx.setFake({ run: () => Promise.resolve(snap) });
    const { live: l1, stop: s1 } = ctx.mount();
    await tick();
    expect(l1.run?.queue_position).toBe(2);
    ctx.handlers.queue?.({ position: 1, waiting: 2 });
    expect([l1.run?.queue_position, l1.waiting]).toEqual([1, 2]);
    snap = started;
    ctx.handlers.status?.({ status: 'running', error: null });
    expect(l1.run?.queue_position).toBeNull();
    await tick();
    expect(l1.run?.resolved?.lr0).toBe(0.000833);
    s1();

    const waiting = () => {
      const snaps: ReturnType<typeof deferred<Run>>[] = [];
      ctx.setFake({ run: () => { const d = deferred<Run>(); snaps.push(d); return d.promise; } });
      return { snaps, ...ctx.mount() };
    };
    const w1 = waiting();
    expect(ctx.snapshot.queue_position).toBe(2);
    ctx.handlers.queue?.({ position: 1, waiting: 2 });
    expect(w1.live.run).toBeUndefined();
    w1.snaps[0]!.resolve(ctx.snapshot);
    await tick();
    expect([w1.live.run?.status, w1.live.run?.queue_position, w1.live.waiting]).toEqual(['queued', 1, 2]);
    w1.stop();

    const w2 = waiting();
    w2.snaps[0]!.resolve(ctx.snapshot);
    await tick();
    ctx.handlers.reconnect?.();
    expect(w2.snaps).toHaveLength(2);
    ctx.handlers.queue?.({ position: 1, waiting: 2 });
    expect(w2.live.run?.queue_position).toBe(1);
    w2.snaps[1]!.resolve(ctx.snapshot);
    await tick();
    expect(w2.live.run?.queue_position).toBe(1);
    w2.stop();

    const w3 = waiting();
    ctx.handlers.status?.({ status: 'running', error: null });
    w3.snaps[0]!.resolve(ctx.snapshot);
    await tick();
    expect([w3.live.run?.status, w3.live.run?.queue_position]).toEqual(['running', null]);
  });

  it('keeps latest cloud event over older snapshots and tracks long-log totals accurately', async () => {
    const cloudCtx = await setupLiveRun('run_c9e4', 'cloud-upload');
    const snap = deferred<Run>();
    cloudCtx.setFake({ run: () => snap.promise });
    const { live: lc, stop: sc } = cloudCtx.mount();
    const next = { ...cloudCtx.snapshot.cloud!, phase: 'training', progress: null };
    cloudCtx.handlers.cloud?.(next);
    snap.resolve(cloudCtx.snapshot);
    await tick();
    expect(lc.run?.cloud?.phase).toBe('training');
    cloudCtx.handlers.cloud?.({ ...next, phase: 'collecting', progress: { done_bytes: 1, total_bytes: 2 } });
    expect(lc.run?.cloud).toMatchObject({ phase: 'collecting', progress: { done_bytes: 1, total_bytes: 2 } });
    sc();

    const ctx = await setupLiveRun('run_q7c5');
    const limits: (number | undefined)[] = [];
    const lines = Array.from({ length: 2000 }, (_, i) => ({ t: logTime(i), level: 'info' as const, message: `epoch ${i + 705}` }));
    ctx.setFake({ run: () => Promise.resolve({ ...ctx.snapshot, status: 'completed' }), runLogs: (_id, limit) => (limits.push(limit), Promise.resolve({ lines, total: 2704 })) });
    const { live: l1, stop: s1 } = ctx.mount();
    await tick();
    expect([limits, l1.logs.length, l1.logsEarlier]).toEqual([[2000], 2000, 704]);
    s1();

    let history = deferred<RunLogs>();
    ctx.setFake({ run: () => Promise.resolve({ ...ctx.snapshot, status: 'running' }), runLogs: () => history.promise });
    const { live: l2 } = ctx.mount();
    for (let i = 0; i < 10; i++) ctx.handlers.log?.({ t: logTime(i % 2 ? 2000 + i : 100 + i), level: 'info', message: `late ${i}` });
    history.resolve({ lines, total: 2704 });
    await tick();
    expect([l2.logs.length, l2.logsEarlier]).toEqual([2000, 714]);
    const [first, second] = [deferred<RunLogs>(), deferred<RunLogs>()];
    history = first;
    ctx.handlers.reconnect?.();
    history = second;
    ctx.handlers.reconnect?.();
    const now = [...l2.logs];
    for (let i = 0; i < 10; i++) ctx.handlers.log?.({ t: logTime(200 + i), level: 'info', message: `cloud ${i}` });
    first.resolve({ lines: now, total: 2714 });
    await tick();
    second.resolve({ lines: now, total: 2714 });
    await tick();
    expect(l2.logsEarlier).toBe(724);
    history = deferred();
    ctx.handlers.reconnect?.();
    history.resolve({ lines: lines.slice(-500) });
    await tick();
    expect(l2.logsEarlier).toBe(724);
  });
});

describe('LiveRun.stop and stoppedToast (#382, #389)', () => {
  let ctx: Awaited<ReturnType<typeof setupLiveRun>>;
  let serverStatus: Run['status'] = 'running';

  beforeEach(async () => {
    ctx = await setupLiveRun();
    serverStatus = 'running';
    ctx.setFake({ run: () => Promise.resolve({ ...ctx.snapshot, status: serverStatus, step: 2 }) });
  });

  const stoppingSnap = () => ({ ...ctx.snapshot, status: 'stopping' as const, step: 2 });
  const started = async () => {
    serverStatus = 'running';
    const m = ctx.mount();
    await tick();
    expect(m.live.run?.status).toBe('running');
    return m;
  };

  it('prefers newer stream/snapshot/attempt state over late stop answers and ignores answers after run switch', async () => {
    const m1 = await started();
    const a1 = deferred<Run>();
    const p1 = m1.live.stop(() => a1.promise);
    serverStatus = 'completed';
    ctx.handlers.status?.({ status: 'completed', error: null });
    await tick();
    a1.resolve(stoppingSnap());
    const now1 = await p1;
    expect([now1?.status, m1.live.run?.status]).toEqual(['completed', 'completed']);
    stoppedToast(now1!, 0);
    expect(toast.items.map((t) => [t.title, t.detail])).toEqual([[`${ctx.snapshot.name} completed`, 'It finished before the stop took effect, with all its results.']]);
    m1.stop();

    const m2 = await started();
    const a2 = deferred<Run>();
    const p2 = m2.live.stop(() => a2.promise);
    m2.live.run = { ...m2.live.run!, status: 'completed' };
    a2.resolve(stoppingSnap());
    expect([(await p2)?.status, m2.live.run?.status]).toEqual(['completed', 'completed']);
    m2.stop();

    const m3 = await started();
    const a3 = deferred<Run>();
    const p3 = m3.live.stop(() => a3.promise);
    serverStatus = 'stopped';
    ctx.handlers.status?.({ status: 'stopped', error: null });
    await tick();
    serverStatus = 'running';
    ctx.handlers.status?.({ status: 'running', error: null });
    await tick();
    a3.resolve(stoppingSnap());
    expect([(await p3)?.status, m3.live.run?.status]).toEqual(['running', 'running']);
    m3.stop();

    const m4 = await started();
    const now4 = await m4.live.stop(() => Promise.resolve(stoppingSnap()));
    expect([now4?.status, m4.live.run?.status]).toEqual(['stopping', 'stopping']);
    m4.stop();

    const m5 = await started();
    const a5 = deferred<Run>();
    const p5 = m5.live.stop(() => a5.promise);
    ctx.handlers.status?.({ status: 'running', error: null });
    a5.resolve(stoppingSnap());
    expect((await p5)?.status).toBe('running');
    ctx.handlers.status?.({ status: 'stopping', error: null });
    expect(m5.live.run?.status).toBe('stopping');
    m5.stop();

    const m6 = await started();
    const a6 = deferred<Run>();
    const p6 = m6.live.stop(() => a6.promise);
    m6.live.run = { ...m6.live.run!, status: 'queued' };
    ctx.handlers.status?.({ status: 'queued', error: null });
    a6.resolve(stoppingSnap());
    expect([(await p6)?.status, m6.live.run?.status]).toEqual(['queued', 'queued']);
    m6.stop();

    const runId = signal<string>('run_a');
    (hub.api as Partial<Api>).run = (id) => Promise.resolve({ ...ctx.snapshot, id, name: id, status: id === 'run_a' ? 'running' : 'completed', step: 2 });
    const { live } = ctx.mount(() => runId.get());
    await tick();
    expect(live.run?.id).toBe('run_a');
    const [stopAnswer, resumeAnswer] = [deferred<Run>(), deferred<Run>()];
    const pendingStop = live.stop(() => stopAnswer.promise);
    const pendingResume = live.resume(() => resumeAnswer.promise);
    runId.set('run_b');
    flush();
    await tick();
    expect([live.run?.id, live.run?.status]).toEqual(['run_b', 'completed']);
    stopAnswer.resolve({ ...ctx.snapshot, id: 'run_a', name: 'run_a', status: 'stopping', step: 2 });
    resumeAnswer.resolve({ ...ctx.snapshot, id: 'run_a', name: 'run_a', status: 'queued', step: 1 });
    await Promise.all([pendingStop, pendingResume]);
    expect([live.run?.id, live.run?.status, live.server?.id]).toEqual(['run_b', 'completed', 'run_b']);
  });

  it('formats stoppedToast and stopDescription accurately across statuses', () => {
    stoppedToast({ name: 'r', epoch: 1, status: 'stopping' }, 0);
    expect(toast.items.map((t) => t.detail)).toEqual(['No epoch had finished yet. Unless one finishes before it stops, nothing is saved.']);
    for (const t of [...toast.items]) toast.dismiss(t.id);

    stoppedToast({ name: 'r', epoch: 1, status: 'stopped' }, 0);
    stoppedToast({ name: 's', epoch: 3, status: 'stopped' }, 2);
    stoppedToast({ name: 'f', epoch: 1, status: 'failed' }, 0);
    expect(toast.items.map((t) => [t.title, t.detail])).toEqual([
      ['Stopped r', undefined],
      ['Stopped s', 'The checkpoint from epoch 2 is kept.'],
      ['f failed', 'Its page has the error and the log.'],
    ]);
    for (const t of [...toast.items]) toast.dismiss(t.id);

    stoppedToast({ name: 'r', epoch: 2, status: 'running' }, 1);
    stoppedToast({ name: 'q', epoch: 2, status: 'queued' }, 1);
    expect(toast.items).toEqual([]);
    expect(stopDescription({ status: 'running' }, 0)).toBe('Training stops after the current step. No epoch has finished yet: unless one finishes first, nothing is saved.');
  });
});
