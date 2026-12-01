// @vitest-environment happy-dom
// LiveRun tests for resume rewinding/reconciliation, training queue events, cloud phase events, and long-log accounting.
import { afterEach, beforeEach, describe, expect, it } from 'vitest';
import { deferred, logTime, makeEpoch, makeStep, setupLiveRun, teardownApi, tick } from './testHelpers.testing';
import type { Run, RunLogs, RunMetrics } from './types';

describe('LiveRun resume', () => {
  let ctx: Awaited<ReturnType<typeof setupLiveRun>>;
  let serverStatus: Run['status'] = 'stopped';
  let history: RunMetrics;
  let gate: Promise<RunMetrics> | null = null;
  let serverStep = 4;
  let snapGate: Promise<Run> | null = null;
  let hold = false;

  const at = (n: number, epoch: number, total = 3) => makeStep(n, epoch, total);
  const startRun = async () => { const m = ctx.mount(); await tick(); return m.live; };
  const resumeQueued = (live: Awaited<ReturnType<typeof startRun>>) =>
    live.resume(() => Promise.resolve({ ...ctx.snapshot, status: 'queued', step: 4, epoch: 2 }));

  beforeEach(async () => {
    ctx = await setupLiveRun();
    serverStatus = 'stopped';
    hold = false;
    gate = null;
    snapGate = null;
    serverStep = 4;
    history = { steps: [at(1, 1), at(2, 1), at(3, 2), at(4, 2)], epochs: [makeEpoch(1)] };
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
  afterEach(teardownApi);

  it('rewinds to the last finished epoch so repeated steps are shown', async () => {
    const live = await startRun();
    expect(live.steps.map((s) => s.step)).toEqual([1, 2, 3, 4]);
    serverStatus = 'queued';
    await resumeQueued(live);
    expect([live.steps.map((s) => s.step), live.run?.epoch, live.run?.step]).toEqual([[1, 2], 1, 2]);
    await tick();
    expect([live.steps.map((s) => s.step), live.run?.step, live.run?.epoch]).toEqual([[1, 2], 2, 1]);
    ctx.handlers.step?.(at(3, 2, 90));
    expect(live.steps.at(-1)?.loss.total).toBe(90);
  });

  it('keeps a status event that arrives before the resume response', async () => {
    const live = await startRun();
    hold = true;
    const response = deferred<Run>();
    const pending = live.resume(() => response.promise);
    serverStatus = 'running';
    ctx.handlers.status?.({ status: 'running', error: null });
    expect(live.steps.map((s) => s.step)).toEqual([1, 2]);
    response.resolve({ ...ctx.snapshot, status: 'queued', step: 4, epoch: 2 });
    await pending;
    expect(live.run?.status).toBe('running');
    await tick();
    expect(live.run?.status).toBe('running');
  });

  it('accepts history again once it reaches past the interrupted attempt (reconnect after the run went on)', async () => {
    const live = await startRun();
    serverStatus = 'queued';
    await resumeQueued(live);
    await tick();
    expect(live.steps.map((s) => s.step)).toEqual([1, 2]);
    history = { steps: [at(1, 1), at(2, 1), at(3, 2, 70), at(4, 2, 60), at(5, 3), at(6, 3)], epochs: [makeEpoch(1), makeEpoch(2)] };
    serverStatus = 'completed';
    ctx.handlers.reconnect?.();
    await tick();
    expect(live.steps.map((s) => s.step)).toEqual([1, 2, 3, 4, 5, 6]);
    expect(live.steps[2]?.loss.total).toBe(70);
  });

  it('drops history requested before the resume, even when it lands after resumed steps', async () => {
    const live = await startRun();
    const old = deferred<RunMetrics>();
    gate = old.promise;
    ctx.handlers.reconnect?.();
    serverStatus = 'running';
    await resumeQueued(live);
    ctx.handlers.step?.(at(3, 2, 70));
    ctx.handlers.step?.(at(4, 2, 60));
    ctx.handlers.step?.(at(5, 3, 50));
    history = { steps: [at(1, 1), at(2, 1), at(3, 2, 70), at(4, 2, 60), at(5, 3, 50)], epochs: [makeEpoch(1), makeEpoch(2)] };
    old.resolve({ steps: [at(1, 1), at(2, 1), at(3, 2), at(4, 2)], epochs: [makeEpoch(1)] });
    await tick();
    expect(live.steps.map((s) => [s.step, s.loss.total])).toEqual([[1, 3], [2, 3], [3, 70], [4, 60], [5, 50]]);
  });

  it('recovers a resumed attempt that stopped inside the repeated range while disconnected', async () => {
    const live = await startRun();
    serverStatus = 'queued';
    await resumeQueued(live);
    history = { steps: [at(1, 1), at(2, 1), at(3, 2, 80)], epochs: [makeEpoch(1)] };
    serverStatus = 'stopped';
    serverStep = 3;
    ctx.handlers.reconnect?.();
    await tick();
    expect(live.steps.map((s) => [s.step, s.loss.total])).toEqual([[1, 3], [2, 3], [3, 80]]);
    expect([live.run?.step, live.run?.status]).toEqual([3, 'stopped']);
  });

  it('keeps the steps the new attempt streamed over history that still holds the interrupted attempt', async () => {
    const live = await startRun();
    serverStatus = 'running';
    const slow = deferred<RunMetrics>();
    gate = slow.promise;
    await resumeQueued(live);
    ctx.handlers.reconnect?.();
    ctx.handlers.step?.(at(3, 2, 70));
    slow.resolve({ steps: [at(1, 1), at(2, 1), at(3, 2), at(4, 2)], epochs: [makeEpoch(1)] });
    await tick();
    expect(live.steps.map((s) => [s.step, s.loss.total])).toEqual([[1, 3], [2, 3], [3, 70]]);
  });

  it('never removes data for a late or duplicate step in an ordinary run', async () => {
    serverStatus = 'running';
    const live = await startRun();
    expect(live.steps.map((s) => s.step)).toEqual([1, 2, 3, 4]);
    ctx.handlers.step?.(at(3, 2));
    expect([live.steps.map((s) => s.step), live.epochs.map((e) => e.epoch)]).toEqual([[1, 2, 3, 4], [1]]);
  });

  it('drops a cached interrupted suffix when a resume happened elsewhere while disconnected', async () => {
    const live = await startRun();
    history = { steps: [at(1, 1), at(2, 1), at(3, 2, 80)], epochs: [makeEpoch(1)] };
    serverStep = 3;
    ctx.handlers.reconnect?.();
    await tick();
    expect(live.steps.map((s) => [s.step, s.loss.total])).toEqual([[1, 3], [2, 3], [3, 80]]);
    expect(live.run?.step).toBe(3);
  });

  it('ignores a terminal snapshot requested before the resume response rewound the view', async () => {
    serverStatus = 'running';
    const live = await startRun();
    const late = deferred<Run>();
    snapGate = late.promise;
    ctx.handlers.status?.({ status: 'stopped', error: null });
    await resumeQueued(live);
    expect(live.run?.status).toBe('queued');
    late.resolve({ ...ctx.snapshot, status: 'stopped', step: 4, epoch: 2 });
    await tick();
    expect(live.run?.status).not.toBe('stopped');
  });

  it('drops a history response from the replay that lands after the final reconcile', async () => {
    const live = await startRun();
    serverStatus = 'running';
    await resumeQueued(live);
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
    expect(live.steps.map((s) => [s.step, s.loss.total])).toEqual([[1, 3], [2, 3], [3, 70]]);
  });

  it('drops an older history response in an ordinary finished run', async () => {
    serverStatus = 'running';
    const live = await startRun();
    const a = deferred<RunMetrics>();
    gate = a.promise;
    ctx.handlers.reconnect?.();
    ctx.handlers.step?.(at(5, 3));
    history = { steps: [at(1, 1), at(2, 1), at(3, 2), at(4, 2), at(5, 3)], epochs: [makeEpoch(1), makeEpoch(2)] };
    serverStatus = 'completed';
    ctx.handlers.reconnect?.();
    await tick();
    a.resolve({ steps: [at(1, 1), at(2, 1), at(3, 2), at(4, 2)], epochs: [makeEpoch(1)] });
    await tick();
    expect(live.steps.map((s) => s.step)).toEqual([1, 2, 3, 4, 5]);
  });

  it('keeps the final steps when a partial history lands after the run completed', async () => {
    serverStatus = 'running';
    const live = await startRun();
    const a = deferred<RunMetrics>();
    gate = a.promise;
    ctx.handlers.reconnect?.();
    ctx.handlers.step?.(at(5, 3));
    history = { steps: [at(1, 1), at(2, 1), at(3, 2), at(4, 2), at(5, 3)], epochs: [makeEpoch(1), makeEpoch(2), makeEpoch(3)] };
    serverStatus = 'completed';
    ctx.handlers.epoch?.(makeEpoch(3));
    ctx.handlers.status?.({ status: 'completed', error: null });
    await tick();
    a.resolve({ steps: [at(1, 1), at(2, 1)], epochs: [] });
    await tick();
    expect([live.steps.map((s) => s.step), live.epochs.map((e) => e.epoch), live.run?.status]).toEqual([[1, 2, 3, 4, 5], [1, 2, 3], 'completed']);
  });

  it('fetches the final history when the run ends while the first history loads are still pending', async () => {
    serverStatus = 'running';
    const [first, second] = [deferred<RunMetrics>(), deferred<RunMetrics>()];
    gate = first.promise;
    const { live } = ctx.mount();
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
    expect(live.steps.map((s) => s.step)).toEqual([1, 2, 3, 4, 5]);
  });

  it('fetches the final history even when a terminal snapshot was applied before the terminal event', async () => {
    serverStatus = 'running';
    const live = await startRun();
    serverStatus = 'completed';
    history = { steps: [at(1, 1), at(2, 1)], epochs: [makeEpoch(1)] };
    ctx.handlers.reconnect?.();
    await tick();
    expect(live.run?.status).toBe('completed');
    history = { steps: [at(1, 1), at(2, 1), at(3, 2), at(4, 2), at(5, 3)], epochs: [makeEpoch(1), makeEpoch(2), makeEpoch(3)] };
    ctx.handlers.status?.({ status: 'completed', error: null });
    await tick();
    expect(live.steps.map((s) => s.step)).toEqual([1, 2, 3, 4, 5]);
  });
});

describe('LiveRun: the training queue (docs/API.md, SSE queue)', () => {
  afterEach(teardownApi);

  async function waitingRun() {
    const ctx = await setupLiveRun('run_q7c5');
    const snaps: ReturnType<typeof deferred<Run>>[] = [];
    ctx.setFake({ run: () => { const d = deferred<Run>(); snaps.push(d); return d.promise; } });
    const { live } = ctx.mount();
    return { ctx, queued: ctx.snapshot, snaps, live };
  }

  it('keeps the latest queue event as the run’s place, drops it once the run starts, then reads `resolved`', async () => {
    const ctx = await setupLiveRun('run_q7c5');
    const started = { ...ctx.snapshot, status: 'running' as const, queue_position: null, resolved: { optimizer: 'adamw', lr0: 0.000833 } as Run['resolved'] };
    let snap: Run = ctx.snapshot;
    ctx.setFake({ run: () => Promise.resolve(snap) });
    const { live } = ctx.mount();
    await tick();
    expect(live.run?.queue_position).toBe(2);
    ctx.handlers.queue?.({ position: 1, waiting: 2 });
    expect([live.run?.queue_position, live.waiting]).toEqual([1, 2]);
    snap = started;
    ctx.handlers.status?.({ status: 'running', error: null });
    expect(live.run?.queue_position).toBeNull();
    await tick();
    expect(live.run?.resolved?.lr0).toBe(0.000833);
  });

  it('keeps a queue event that arrives before the first snapshot, over the older place it holds', async () => {
    const { ctx, queued, snaps, live } = await waitingRun();
    expect(queued.queue_position).toBe(2);
    ctx.handlers.queue?.({ position: 1, waiting: 2 });
    expect(live.run).toBeUndefined();
    snaps[0]!.resolve(queued);
    await tick();
    expect([live.run?.status, live.run?.queue_position, live.waiting]).toEqual(['queued', 1, 2]);
  });

  it('keeps a queue event that arrives while a reconnect reloads, over the place its snapshot captured', async () => {
    const { ctx, queued, snaps, live } = await waitingRun();
    snaps[0]!.resolve(queued);
    await tick();
    expect(live.run?.queue_position).toBe(2);
    ctx.handlers.reconnect?.();
    expect(snaps).toHaveLength(2);
    ctx.handlers.queue?.({ position: 1, waiting: 2 });
    expect(live.run?.queue_position).toBe(1);
    snaps[1]!.resolve(queued);
    await tick();
    expect(live.run?.queue_position).toBe(1);
  });

  it('drops the place a snapshot holds once a newer status says the run started', async () => {
    const { ctx, queued, snaps, live } = await waitingRun();
    ctx.handlers.status?.({ status: 'running', error: null });
    snaps[0]!.resolve(queued);
    await tick();
    expect([live.run?.status, live.run?.queue_position]).toEqual(['running', null]);
  });
});

describe('LiveRun: a cloud run (docs/API.md, SSE cloud)', () => {
  afterEach(teardownApi);

  it('keeps the latest cloud event over a snapshot requested before it', async () => {
    const ctx = await setupLiveRun('run_c9e4', 'cloud-upload');
    const snap = deferred<Run>();
    ctx.setFake({ run: () => snap.promise });
    const { live } = ctx.mount();
    const next = { ...ctx.snapshot.cloud!, phase: 'training', progress: null };
    ctx.handlers.cloud?.(next);
    snap.resolve(ctx.snapshot);
    await tick();
    expect(live.run?.cloud?.phase).toBe('training');
    ctx.handlers.cloud?.({ ...next, phase: 'collecting', progress: { done_bytes: 1, total_bytes: 2 } });
    expect(live.run?.cloud).toMatchObject({ phase: 'collecting', progress: { done_bytes: 1, total_bytes: 2 } });
  });
});

describe('LiveRun: a long log', () => {
  afterEach(teardownApi);

  it('asks for as many lines as it keeps, and counts the older ones the server has (the panel says them)', async () => {
    const ctx = await setupLiveRun('run_q7c5');
    const limits: (number | undefined)[] = [];
    const lines = Array.from({ length: 2000 }, (_, i) => ({ t: logTime(i), level: 'info' as const, message: `epoch ${i + 705}` }));
    ctx.setFake({ run: () => Promise.resolve({ ...ctx.snapshot, status: 'completed' }), runLogs: (_id, limit) => (limits.push(limit), Promise.resolve({ lines, total: 2704 })) });
    const { live } = ctx.mount();
    await tick();
    expect([limits, live.logs.length, live.logsEarlier]).toEqual([[2000], 2000, 704]);
  });

  it('adds the lines streamed after the server counted them, and keeps its count when a later load has none', async () => {
    const ctx = await setupLiveRun('run_q7c5');
    const lines = Array.from({ length: 2000 }, (_, i) => ({ t: logTime(i), level: 'info' as const, message: `epoch ${i + 705}` }));
    let history = deferred<RunLogs>();
    ctx.setFake({ run: () => Promise.resolve({ ...ctx.snapshot, status: 'running' }), runLogs: () => history.promise });
    const { live } = ctx.mount();
    for (let i = 0; i < 10; i++) ctx.handlers.log?.({ t: logTime(i % 2 ? 2000 + i : 100 + i), level: 'info', message: `late ${i}` });
    history.resolve({ lines, total: 2704 });
    await tick();
    expect([live.logs.length, live.logsEarlier]).toEqual([2000, 714]);
    const [first, second] = [deferred<RunLogs>(), deferred<RunLogs>()];
    history = first;
    ctx.handlers.reconnect?.();
    history = second;
    ctx.handlers.reconnect?.();
    const now = [...live.logs];
    for (let i = 0; i < 10; i++) ctx.handlers.log?.({ t: logTime(200 + i), level: 'info', message: `cloud ${i}` });
    first.resolve({ lines: now, total: 2714 });
    await tick();
    second.resolve({ lines: now, total: 2714 });
    await tick();
    expect(live.logsEarlier).toBe(724);
    history = deferred();
    ctx.handlers.reconnect?.();
    history.resolve({ lines: lines.slice(-500) });
    await tick();
    expect(live.logsEarlier).toBe(724);
  });
});
