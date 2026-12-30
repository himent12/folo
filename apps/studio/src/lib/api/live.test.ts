// @vitest-environment happy-dom
// LiveRun, LiveLabelJob & LiveBench stream ordering, batching, log trimming, reconciliation, and lifecycles.
import { effect, flush, signal } from 'fw';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { RunModel } from '../../routes/run/runModel';
import { stopDescription, stoppedToast } from '../../routes/run/StopRun';
import { toast } from '$lib/ui/toast';
import { ApiError, type Api, type BenchEventHandlers, type LabelEventHandlers, type RunEventHandlers } from './client';
import { hub } from './index';
import { applyReplay, keepStepsPerEpoch, LiveRun, LOG_TRIM_BATCH, MAX_LOGS, mergeBy, STREAM_GRACE_MS, streamedRun, streamedStatus } from './live';
import { applyById, LiveBench, RESYNC_MS } from './liveBench';
import { applyChanges, LiveLabelJob, upsertImage } from './liveLabel';
import { MockApi } from './mock';
import { BATCH_MS } from './mock/label';
import { epochsValidated } from './progress';
import { deferred, logTime, makeEpoch, makeStep, root, saveHub, setupLiveRun, teardownApi, tick } from './testHelpers.testing';
import type { Bench, BenchEntry, BenchLoop, Epoch, LabelImage, LabelImagePage, LabelJob, Run, RunLogs, RunMetrics, Step } from './types';

afterEach(teardownApi);

describe('mergeBy, keepStepsPerEpoch & LiveRun streaming', () => {
  let ctx: Awaited<ReturnType<typeof setupLiveRun>>, metrics: ReturnType<typeof deferred<RunMetrics>>;
  beforeEach(async () => { ctx = await setupLiveRun(); metrics = deferred<RunMetrics>(); ctx.setFake({ runMetrics: () => metrics.promise }); });

  it('merges sorted lists, preserves steps_per_epoch, tracks liveness/grace/streamedRun, and handles 404/logs:false/connectError', async () => {
    const m = mergeBy([1, 2, 3].map((n) => makeStep(n)), [{ ...makeStep(3), lr: 9 }, makeStep(4)], (s) => s.step);
    const run = (id: string, spe: number) => ({ id, steps_per_epoch: spe }) as Run;
    expect([m.map((s) => s.step), m[2]!.lr, keepStepsPerEpoch(run('a', 0), run('a', 12)).steps_per_epoch, keepStepsPerEpoch(run('a', 10), run('a', 12)).steps_per_epoch, keepStepsPerEpoch(run('b', 0), run('a', 12)).steps_per_epoch, keepStepsPerEpoch(run('b', 0), null).steps_per_epoch])
      .toEqual([[1, 2, 3, 4], 9, 12, 10, 0, 0]);

    const seen: (string | undefined)[] = []; let live!: LiveRun;
    const stop = root(() => { live = new LiveRun(() => 'run_7d1e'); effect(() => void seen.push(streamedStatus('run_7d1e'))); });
    flush(); expect([streamedRun('run_7d1e'), seen]).toEqual([undefined, [undefined]]);
    metrics.resolve({ steps: [], epochs: [] }); ctx.handlers.connection?.('open'); await tick(1000); flush(); expect(seen).toEqual([undefined, 'running']);
    ctx.handlers.step?.({ ...makeStep(3), epoch: 59 }); const heard = Date.now(); await tick(1000); flush();
    expect([streamedRun('run_7d1e')?.epoch, streamedRun('run_other'), seen]).toEqual([59, undefined, [undefined, 'running']]);
    ctx.handlers.connection?.('reconnecting'); await tick(STREAM_GRACE_MS - 1000); expect(live.lost).toBeNull();
    await tick(1000); expect([live.lost, streamedRun('run_7d1e')]).toEqual([heard, undefined]);
    metrics = deferred<RunMetrics>(); ctx.handlers.connection?.('open'); ctx.handlers.reconnect?.(); await tick(1000); expect(live.lost).toBe(heard);
    ctx.handlers.step?.(makeStep(9)); expect(live.lost).toBeNull();
    ctx.handlers.status?.({ status: 'completed', error: null }); flush(); expect(streamedStatus('run_7d1e')).toBe('completed');
    stop(); expect([streamedRun('run_7d1e'), streamedStatus('run_7d1e')]).toEqual([undefined, undefined]);

    metrics = deferred<RunMetrics>(); ctx.setFake({ runMetrics: () => metrics.promise });
    const closes = vi.fn(); let h: RunEventHandlers = {}; const gone = new ApiError(404, 'run_not_found', 'No run with id run_7d1e.');
    hub.api.runEvents = (_id, cb) => ((h = cb), closes);
    const { live: l1, stop: s1 } = ctx.mount();
    metrics.resolve({ steps: [makeStep(1)], epochs: [] }); h.connection?.('open'); await tick();
    const asked = vi.fn(() => Promise.reject(gone)); hub.api.run = asked; h.connection?.('reconnecting'); await tick();
    expect([l1.error, l1.run, l1.connection, l1.lost, closes.mock.calls.length]).toEqual([gone, undefined, 'idle', null, 1]);
    const n = asked.mock.calls.length; h.connection?.('reconnecting'); await tick(60_000); expect(asked).toHaveBeenCalledTimes(n); s1();

    const closes2 = vi.fn();
    hub.api = { ...hub.api, run: vi.fn(async () => ({ ...ctx.snapshot, status: 'running', step: 2 })), runMetrics: vi.fn(() => Promise.reject(new ApiError(404, 'http_404', 'Not Found'))), runLogs: vi.fn(async () => ({ lines: [] })), runEvents: () => closes2 } as Api;
    const { live: l2, stop: s2 } = ctx.mount(); await tick(); expect([l2.error instanceof ApiError, l2.loading, closes2.mock.calls.length]).toEqual([true, false, 0]); s2();

    let reads = 0; metrics = deferred<RunMetrics>();
    const runLogs = vi.fn(() => Promise.resolve({ lines: [{ t: logTime(0), level: 'info' as const, message: 'hi' }] }));
    ctx.setFake({ run: () => (reads++, Promise.resolve({ ...ctx.snapshot, status: 'running', step: 0, steps_per_epoch: 0 })), runMetrics: () => metrics.promise, runLogs });
    const { live: l3, stop: s3 } = ctx.mount(() => 'run_7d1e', { logs: false }); metrics.resolve({ steps: [], epochs: [] }); await tick();
    const before = reads;
    ctx.handlers.status?.({ status: 'running', error: null, steps_per_epoch: 12, epochs: 3 });
    ctx.handlers.step?.({ ...makeStep(1), steps_per_epoch: 12, epochs: 3 });
    ctx.handlers.log?.({ t: logTime(1), level: 'info', message: 'streamed' }); await tick(20);
    expect([l3.run?.steps_per_epoch, l3.run?.epochs, reads, runLogs.mock.calls.length, l3.logs]).toEqual([12, 3, before, 0, []]); s3();

    const refused = new ApiError(0, 'connect_refused', 'This server needs a token.');
    vi.spyOn(hub, 'connectError', 'get').mockReturnValue(refused);
    const connectSpy = vi.spyOn(hub, 'connect').mockResolvedValue(undefined);
    hub.mode = 'connecting'; const { live: l4 } = ctx.mount();
    expect([l4.loading, l4.error]).toEqual([false, refused]); l4.retry(); expect(connectSpy).toHaveBeenCalledTimes(1);
  });

  it('preserves in-flight events, retries syncs, deduplicates terminal snaps, coalesces step bursts, and trims logs', async () => {
    const { live: l1, stop: s1 } = ctx.mount();
    ctx.handlers.step?.(makeStep(3)); ctx.handlers.status?.({ status: 'stopping', error: null });
    metrics.resolve({ steps: [makeStep(1), makeStep(2)], epochs: [] }); await tick();
    expect([l1.steps.map((s) => s.step), l1.run?.status, l1.run?.step]).toEqual([[1, 2, 3], 'stopping', 3]);
    let fail = true; hub.api.runMetrics = () => (fail ? Promise.reject(new Error('flaky')) : Promise.resolve({ steps: [1, 2, 3, 4].map((n) => makeStep(n)), epochs: [] }));
    ctx.handlers.connection?.('open'); await tick(); fail = false; await tick(1000); expect(l1.steps.map((s) => s.step)).toEqual([1, 2, 3, 4]); s1();

    const doneSnap: Run = { ...ctx.snapshot, status: 'completed', epoch: 2, epochs: 2, step: 4, best: { epoch: 2, map50_95: 0.3 }, model_id: 'm_done' };
    const runSpy = vi.fn(async () => doneSnap), metricsSpy = vi.fn(async () => ({ steps: [makeStep(1), makeStep(2)], epochs: [makeEpoch(1), makeEpoch(2)] })), logsSpy = vi.fn(async () => ({ lines: [] }));
    hub.api = { ...hub.api, run: runSpy, runMetrics: metricsSpy, runLogs: logsSpy } as Api;
    const { live: l2, stop: s2 } = ctx.mount(); await tick(); ctx.handlers.connection?.('open'); ctx.handlers.status?.({ status: 'completed', error: null }); await tick();
    expect([l2.run?.status, runSpy.mock.calls.length, metricsSpy.mock.calls.length, logsSpy.mock.calls.length]).toEqual(['completed', 1, 1, 1]); s2();

    let ended = false;
    hub.api = { ...hub.api, run: vi.fn(async () => ({ ...ctx.snapshot, status: ended ? ('completed' as const) : ('stopped' as const), epoch: ended ? 2 : 1, epochs: 2, model_id: ended ? 'm_resumed' : null })), runMetrics: vi.fn(async () => ({ steps: ended ? [makeStep(1), makeStep(2)] : [makeStep(1)], epochs: ended ? [makeEpoch(1), makeEpoch(2)] : [makeEpoch(1)] })), runLogs: vi.fn(async () => ({ lines: [] })) } as Api;
    const { live: l3, stop: s3 } = ctx.mount(); await tick(); ended = true; ctx.handlers.status?.({ status: 'completed', error: null }); await tick();
    expect([l3.run?.status, l3.run?.model_id, l3.epochs.map((e) => e.epoch)]).toEqual(['completed', 'm_resumed', [1, 2]]); s3();

    ctx.setFake({ run: () => Promise.resolve({ ...ctx.snapshot, status: 'running', step: 2, steps_per_epoch: 0 }), runMetrics: () => Promise.resolve({ steps: [makeStep(1), makeStep(2)], epochs: [] }) });
    let live!: LiveRun, runUpdates = 0, versionUpdates = 0;
    const stop1 = root(() => { live = new LiveRun(() => 'run_7d1e'); effect(() => { void live.run; runUpdates++; }); effect(() => { void live.version; versionUpdates++; }); });
    flush(); await tick(20); runUpdates = versionUpdates = 0;
    for (let i = 3; i <= 22; i++) ctx.handlers.step?.({ ...makeStep(i, i), eta_s: 100 - i, ...(i === 5 ? { steps_per_epoch: 42 } : {}) });
    flush(); expect([runUpdates, versionUpdates, live.steps.at(-1)?.step]).toEqual([0, 0, 22]);
    await tick(20); expect([runUpdates, versionUpdates, live.run?.step, live.run?.eta_s, live.run?.steps_per_epoch]).toEqual([1, 1, 22, 78, 42]);
    runUpdates = 0; ctx.handlers.step?.({ ...makeStep(25, 25), eta_s: 42 }); ctx.handlers.status?.({ status: 'stopping', error: null }); flush();
    expect([live.run?.status, live.run?.step, runUpdates]).toEqual(['stopping', 25, 1]); stop1();

    const initial = Array.from({ length: MAX_LOGS }, (_, i) => ({ t: logTime(i), level: 'info' as const, message: `init ${i}` }));
    ctx.setFake({ run: () => Promise.resolve({ ...ctx.snapshot, status: 'running' }), runLogs: () => Promise.resolve({ lines: initial, total: MAX_LOGS }) });
    const { live: l4 } = ctx.mount(); await tick();
    for (let i = 0; i < LOG_TRIM_BATCH; i++) ctx.handlers.log?.({ t: logTime(MAX_LOGS + i), level: 'info', message: `s ${i}` });
    expect([l4.logs.length, l4.logsEarlier]).toEqual([MAX_LOGS, LOG_TRIM_BATCH]);
    for (let i = 0; i < 10; i++) ctx.handlers.log?.({ t: logTime(MAX_LOGS + LOG_TRIM_BATCH + i), level: 'info', message: `b ${i}` });
    hub.api.runLogs = () => Promise.resolve({ lines: l4.logs.slice(-500) }); ctx.handlers.reconnect?.(); await tick();
    expect([l4.logs.length, l4.logsEarlier]).toEqual([MAX_LOGS, LOG_TRIM_BATCH + 10]);
  });

  it('re-polls short history at run end, ignores stalled logs/stale failures, aborts on unmount, and stops after 3 short answers', async () => {
    const steps: Step[] = [1, 2, 3, 4].map((n) => ({ ...makeStep(n, 1), eta_s: 4 - n })), ep = makeEpoch(1);
    const running: Run = { ...ctx.snapshot, status: 'running', epochs: 1, epoch: 1, step: 4, steps_per_epoch: 4, best: null };
    const completed: Run = { ...running, status: 'completed', best: { epoch: 1, map50_95: 0.3 }, eta_s: null };
    let run = () => Promise.resolve(running), runM = () => Promise.resolve({ steps, epochs: [] as ReturnType<typeof makeEpoch>[] }), logs = () => Promise.resolve({ lines: [] } as RunLogs);
    let calls = 0; const signals: (AbortSignal | undefined)[] = [];
    ctx.setFake({ run: (_id, s) => (signals.push(s), run()), runMetrics: (_id, s) => (calls++, signals.push(s), runM()), runLogs: (_id, _n, s) => (signals.push(s), logs()) });
    const mountOpen = async () => { const m = ctx.mount(); ctx.handlers.connection?.('open'); await tick(); return m; };

    let { live, stop } = await mountOpen();
    const before = deferred<RunMetrics>(), after = deferred<Run>();
    runM = () => before.promise; run = () => after.promise; ctx.handlers.reconnect?.();
    runM = () => Promise.resolve({ steps, epochs: [ep] }); run = () => Promise.resolve(completed);
    before.resolve({ steps, epochs: [] }); after.resolve(completed); await tick();
    expect([live.run?.status, live.epochs.length, epochsValidated(live.server!)]).toEqual(['completed', 0, 1]);
    await tick(1000); expect(live.epochs.map((e) => e.epoch)).toEqual([1]); stop();

    run = () => Promise.resolve(running); runM = () => Promise.resolve({ steps, epochs: [] });
    ({ live, stop } = await mountOpen()); logs = () => new Promise(() => {});
    const [stale, final] = [deferred<RunMetrics>(), deferred<RunMetrics>()];
    runM = () => stale.promise; ctx.handlers.reconnect?.(); runM = () => final.promise; run = () => Promise.resolve(completed);
    ctx.handlers.status?.({ status: 'completed', error: null }); await tick();
    const asked = calls; stale.reject(new Error('Boom.')); await tick(5000); expect([live.error, calls]).toEqual([undefined, asked]);
    final.resolve({ steps, epochs: [ep] }); await tick(); expect(live.epochs.map((e) => e.epoch)).toEqual([1]);
    stop(); expect([signals.every((s) => s?.aborted), vi.getTimerCount()]).toEqual([true, 0]);

    run = () => Promise.resolve(running); runM = () => Promise.resolve({ steps, epochs: [] }); logs = () => Promise.resolve({ lines: [] });
    ({ live, stop } = await mountOpen());
    const three: Run = { ...completed, epochs: 3, epoch: 3, best: { epoch: 3, map50_95: 0.4 } };
    const m3 = new RunModel({ get run() { return live.run; }, steps: live.stepsLog, epochs: live.epochsLog, get version() { return live.version; }, get server() { return live.server; }, get shortAnswers() { return live.shortAnswers; } });
    run = () => Promise.resolve(three); runM = () => Promise.resolve({ steps, epochs: [ep] });
    const asked3 = calls; ctx.handlers.status?.({ status: 'completed', error: null }); await tick();
    expect([m3.pending.get(), m3.shortNote.get()]).toEqual([true, null]);
    await tick(60_000);
    expect([calls - asked3, live.epochs.map((e) => e.epoch), m3.pending.get(), m3.final.get(), live.error, m3.shortNote.get()?.title])
      .toEqual([3, [1], false, false, undefined, 'Epochs 2–3 are missing from its history']);
    await tick(120_000); expect([calls - asked3, vi.getTimerCount()]).toEqual([3, 0]);
  });
});

describe('LiveRun resume, queue, cloud, long-log & stop lifecycles', () => {
  it('folds a replay into a history as one replacement per event would, and only appends when nothing held is replaced', async () => {
    const naive = (steps: Step[], epochs: Epoch[], r: { steps: Step[]; epochs: Epoch[] }): [Step[], Epoch[]] => {
      for (const s of r.steps) [steps, epochs] = [[...steps.filter((x) => x.step < s.step), s], epochs.filter((e) => e.epoch < s.epoch)];
      for (const e of r.epochs) epochs = [...epochs.filter((x) => x.epoch < e.epoch), e];
      return [steps, epochs];
    };
    let seed = 7; const rnd = (n: number) => (seed = (seed * 48271) % 2147483647) % n;
    for (let round = 0; round < 300; round++) {
      const spe = 1 + rnd(5), history = (from: number, n: number) => Array.from({ length: n }, (_, i) => makeStep(from + i, Math.ceil((from + i) / spe), round));
      const steps = history(1, rnd(30)), epochs = Array.from({ length: rnd(8) }, (_, i) => makeEpoch(i + 1));
      // A second reconnect can send steps the first one already replayed.
      const replay = { steps: [...history(1 + rnd(30), rnd(12)), ...history(1 + rnd(30), rnd(12))], epochs: Array.from({ length: rnd(4) }, () => makeEpoch(1 + rnd(9))) };
      const [heldSteps, heldEpochs] = [[...steps], [...epochs]], got = applyReplay(steps, epochs, replay), want = naive(steps, epochs, replay);
      expect(got[0].length === want[0].length && got[0].every((s, i) => s === want[0][i]) && got[1].length === want[1].length && got[1].every((e, i) => e === want[1][i])).toBe(true);
      expect([steps, epochs]).toEqual([heldSteps, heldEpochs]);
    }

    const ctx = await setupLiveRun(), at = (n: number, epoch: number, total = 3) => makeStep(n, epoch, total);
    let hold = false; const answer = <T>(x: T) => (hold ? new Promise<T>(() => {}) : Promise.resolve(x));
    ctx.setFake({ run: () => answer<Run>({ ...ctx.snapshot, status: 'stopped', step: 6, epoch: 3 }), runMetrics: () => answer<RunMetrics>({ steps: [at(1, 1), at(2, 1), at(3, 2), at(4, 2), at(5, 3), at(6, 3)], epochs: [makeEpoch(1), makeEpoch(2)] }) });
    const { live, stop } = ctx.mount(); await tick(); hold = true;
    await live.resume(() => Promise.resolve({ ...ctx.snapshot, status: 'queued', step: 6, epoch: 3 }));
    const held = () => [live.steps.map((s) => [s.step, s.loss.total]), live.epochs.map((e) => e.epoch)], gen = live.stepsLog.gen, epochGen = live.epochsLog.gen;
    expect(held()).toEqual([[[1, 3], [2, 3], [3, 3], [4, 3]], [1, 2]]);
    ctx.handlers.step?.(at(5, 3, 50)); expect([held(), live.stepsLog.gen, live.epochsLog.gen]).toEqual([[[[1, 3], [2, 3], [3, 3], [4, 3], [5, 50]], [1, 2]], gen, epochGen]);
    ctx.handlers.step?.(at(3, 2, 30)); expect([held(), live.stepsLog.gen, live.epochsLog.gen]).toEqual([[[[1, 3], [2, 3], [3, 30]], [1]], gen + 1, epochGen + 1]);
    ctx.handlers.epoch?.(makeEpoch(2)); ctx.handlers.epoch?.(makeEpoch(2)); expect([held()[1], live.epochsLog.gen]).toEqual([[1, 2], epochGen + 2]); stop();
  });

  it('rewinds on resume, respects earlier SSE status, drops pre-resume history, and handles concurrent terminal syncs', async () => {
    const ctx = await setupLiveRun();
    let serverStatus: Run['status'] = 'stopped', hold = false, history: RunMetrics, gate: Promise<RunMetrics> | null = null, snapGate: Promise<Run> | null = null;
    const at = (n: number, epoch: number, total = 3) => makeStep(n, epoch, total);
    const startRun = async () => { const m = ctx.mount(); await tick(); return m; };
    const resumeQueued = (live: LiveRun) => live.resume(() => Promise.resolve({ ...ctx.snapshot, status: 'queued', step: 4, epoch: 2 }));
    const resetServer = (status: Run['status'] = 'stopped') => {
      [serverStatus, hold, gate, snapGate] = [status, false, null, null];
      history = { steps: [at(1, 1), at(2, 1), at(3, 2), at(4, 2)], epochs: [makeEpoch(1)] };
    };
    resetServer();
    ctx.setFake({
      run: () => { if (hold) return new Promise<Run>(() => {}); const g = snapGate; snapGate = null; return g ?? Promise.resolve({ ...ctx.snapshot, status: serverStatus, step: 4, epoch: 2, best: { epoch: 1, map50_95: 0.3 } }); },
      runMetrics: () => { const g = gate; gate = null; return g ?? Promise.resolve(history); },
    });

    const { live: l1, stop: s1 } = await startRun();
    serverStatus = 'queued'; await resumeQueued(l1); await tick();
    expect([l1.steps.map((s) => s.step), l1.run?.epoch, l1.run?.step]).toEqual([[1, 2], 1, 2]);
    history = { steps: [at(1, 1), at(2, 1), at(3, 2, 70), at(4, 2, 60), at(5, 3)], epochs: [makeEpoch(1), makeEpoch(2)] };
    serverStatus = 'completed'; ctx.handlers.reconnect?.(); await tick();
    expect([l1.steps.map((s) => s.step), l1.steps[2]?.loss.total]).toEqual([[1, 2, 3, 4, 5], 70]); s1();

    resetServer(); const { live: l2, stop: s2 } = await startRun(); hold = true;
    const response = deferred<Run>(), pending = l2.resume(() => response.promise);
    serverStatus = 'running'; ctx.handlers.status?.({ status: 'running', error: null }); expect(l2.steps.map((s) => s.step)).toEqual([1, 2]);
    response.resolve({ ...ctx.snapshot, status: 'queued', step: 4, epoch: 2 }); await pending; await tick(); expect(l2.run?.status).toBe('running'); s2();

    resetServer(); const { live: l3, stop: s3 } = await startRun();
    const old = deferred<RunMetrics>(); gate = old.promise; ctx.handlers.reconnect?.(); serverStatus = 'running'; await resumeQueued(l3);
    ctx.handlers.step?.(at(3, 2, 70)); ctx.handlers.step?.(at(4, 2, 60));
    history = { steps: [at(1, 1), at(2, 1), at(3, 2, 70), at(4, 2, 60)], epochs: [makeEpoch(1)] };
    old.resolve({ steps: [at(1, 1), at(2, 1), at(3, 2), at(4, 2)], epochs: [makeEpoch(1)] }); await tick();
    expect(l3.steps.map((s) => [s.step, s.loss.total])).toEqual([[1, 3], [2, 3], [3, 70], [4, 60]]); s3();

    resetServer('running'); const { live: l4, stop: s4 } = await startRun();
    const late = deferred<Run>(); snapGate = late.promise; ctx.handlers.status?.({ status: 'stopped', error: null }); await resumeQueued(l4);
    late.resolve({ ...ctx.snapshot, status: 'stopped', step: 4, epoch: 2 }); await tick(); expect(l4.run?.status).not.toBe('stopped'); s4();

    resetServer('running'); const { live: l5 } = await startRun();
    const stale = deferred<RunMetrics>(); gate = stale.promise; ctx.handlers.reconnect?.(); ctx.handlers.step?.(at(5, 3));
    history = { steps: [at(1, 1), at(2, 1), at(3, 2), at(4, 2), at(5, 3)], epochs: [makeEpoch(1), makeEpoch(2), makeEpoch(3)] };
    serverStatus = 'completed'; ctx.handlers.epoch?.(makeEpoch(3)); ctx.handlers.status?.({ status: 'completed', error: null }); await tick();
    stale.resolve({ steps: [at(1, 1), at(2, 1)], epochs: [] }); await tick();
    expect([l5.steps.map((s) => s.step), l5.epochs.map((e) => e.epoch), l5.run?.status]).toEqual([[1, 2, 3, 4, 5], [1, 2, 3], 'completed']);
  });

  it('reconciles SSE queue/cloud/long-log events, prefers newer stream state over late stop, and formats stop toasts', async () => {
    const ctx = await setupLiveRun('run_q7c5');
    const started = { ...ctx.snapshot, status: 'running' as const, queue_position: null, resolved: { optimizer: 'adamw', lr0: 0.000833 } as Run['resolved'] };
    let snap: Run = ctx.snapshot; ctx.setFake({ run: () => Promise.resolve(snap) });
    const { live: l1, stop: s1 } = ctx.mount(); await tick(); expect(l1.run?.queue_position).toBe(2);
    ctx.handlers.queue?.({ position: 1, waiting: 2 }); expect([l1.run?.queue_position, l1.waiting]).toEqual([1, 2]);
    snap = started; ctx.handlers.status?.({ status: 'running', error: null }); await tick();
    expect([l1.run?.queue_position, l1.run?.resolved?.lr0]).toEqual([null, 0.000833]); s1();

    const qSnap = deferred<Run>(); ctx.setFake({ run: () => qSnap.promise });
    const { live: lq, stop: sq } = ctx.mount(); ctx.handlers.queue?.({ position: 1, waiting: 2 }); qSnap.resolve(ctx.snapshot); await tick();
    expect([lq.run?.status, lq.run?.queue_position, lq.waiting]).toEqual(['queued', 1, 2]); sq();

    const cloudCtx = await setupLiveRun('run_c9e4', 'cloud-upload'), cSnap = deferred<Run>(); cloudCtx.setFake({ run: () => cSnap.promise });
    const { live: lc, stop: sc } = cloudCtx.mount(), next = { ...cloudCtx.snapshot.cloud!, phase: 'training', progress: null };
    cloudCtx.handlers.cloud?.(next); cSnap.resolve(cloudCtx.snapshot); await tick(); expect(lc.run?.cloud?.phase).toBe('training');
    cloudCtx.handlers.cloud?.({ ...next, phase: 'collecting', progress: { done_bytes: 1, total_bytes: 2 } });
    expect(lc.run?.cloud).toMatchObject({ phase: 'collecting', progress: { done_bytes: 1, total_bytes: 2 } }); sc();

    const lines = Array.from({ length: 2000 }, (_, i) => ({ t: logTime(i), level: 'info' as const, message: `epoch ${i + 705}` }));
    let logD = deferred<RunLogs>(); ctx.setFake({ run: () => Promise.resolve({ ...ctx.snapshot, status: 'running' }), runLogs: () => logD.promise });
    const { live: l2, stop: s2 } = ctx.mount();
    for (let i = 0; i < 10; i++) ctx.handlers.log?.({ t: logTime(i % 2 ? 2000 + i : 100 + i), level: 'info', message: `late ${i}` });
    logD.resolve({ lines, total: 2704 }); await tick(); expect([l2.logs.length, l2.logsEarlier]).toEqual([2000, 714]);
    logD = deferred(); ctx.handlers.reconnect?.(); logD.resolve({ lines: lines.slice(-500) }); await tick(); expect(l2.logsEarlier).toBe(714); s2();

    const sCtx = await setupLiveRun(); let serverStatus: Run['status'] = 'running';
    sCtx.setFake({ run: () => Promise.resolve({ ...sCtx.snapshot, status: serverStatus, step: 2 }) });
    const stoppingSnap = () => ({ ...sCtx.snapshot, status: 'stopping' as const, step: 2 });
    const m1 = sCtx.mount(); await tick(); const a1 = deferred<Run>(), p1 = m1.live.stop(() => a1.promise);
    serverStatus = 'completed'; sCtx.handlers.status?.({ status: 'completed', error: null }); await tick();
    a1.resolve(stoppingSnap()); const now1 = await p1; expect([now1?.status, m1.live.run?.status]).toEqual(['completed', 'completed']);
    stoppedToast(now1!, 0);
    expect(toast.items.map((t) => [t.title, t.detail])).toEqual([[`${sCtx.snapshot.name} completed`, 'It finished before the stop took effect, with all its results.']]); m1.stop();

    serverStatus = 'running'; const m2 = sCtx.mount(); await tick();
    const now2 = await m2.live.stop(() => Promise.resolve(stoppingSnap())); expect([now2?.status, m2.live.run?.status]).toEqual(['stopping', 'stopping']); m2.stop();

    const runId = signal<string>('run_a');
    (hub.api as Partial<Api>).run = (id) => Promise.resolve({ ...sCtx.snapshot, id, name: id, status: id === 'run_a' ? 'running' : 'completed', step: 2 });
    const { live } = sCtx.mount(() => runId.get()); await tick();
    const [stopA, resumeA] = [deferred<Run>(), deferred<Run>()];
    const pStop = live.stop(() => stopA.promise), pRes = live.resume(() => resumeA.promise);
    runId.set('run_b'); flush(); await tick();
    stopA.resolve({ ...sCtx.snapshot, id: 'run_a', name: 'run_a', status: 'stopping', step: 2 });
    resumeA.resolve({ ...sCtx.snapshot, id: 'run_a', name: 'run_a', status: 'queued', step: 1 });
    await Promise.all([pStop, pRes]); expect([live.run?.id, live.run?.status, live.server?.id]).toEqual(['run_b', 'completed', 'run_b']);

    for (const t of [...toast.items]) toast.dismiss(t.id);
    for (const [r, e] of [[{ name: 'r', epoch: 1, status: 'stopping' as const }, 0], [{ name: 'r', epoch: 1, status: 'stopped' as const }, 0], [{ name: 's', epoch: 3, status: 'stopped' as const }, 2], [{ name: 'f', epoch: 1, status: 'failed' as const }, 0], [{ name: 'r', epoch: 2, status: 'running' as const }, 1]] as const) stoppedToast(r, e);
    expect(toast.items.map((t) => [t.title, t.detail])).toEqual([
      ['Stopping r', 'No epoch had finished yet. Unless one finishes before it stops, nothing is saved.'],
      ['Stopped r', undefined], ['Stopped s', 'The checkpoint from epoch 2 is kept.'], ['f failed', 'Its page has the error and the log.'],
    ]);
    expect(stopDescription({ status: 'running' }, 0)).toBe('Training stops after the current step. No epoch has finished yet: unless one finishes first, nothing is saved.');
  });
});

describe('LiveLabelJob & LiveBench', () => {
  const img = (id: string, status: LabelImage['status'] = 'pending'): LabelImage =>
    ({ id, file: `${id}.jpg`, width: 640, height: 480, status, boxes: [], source: null, error: null });
  const job = (status: LabelJob['status'], images = 3) =>
    ({ id: 'lb_1', name: 'j', status, counts: { images, pending: images, labeled: 0, failed: 0, boxes: 0 } }) as LabelJob;
  const entry = (id: string, status: BenchEntry['status'], total: number | null = null, created = '2026-11-09T10:00:00Z'): BenchEntry =>
    ({ id, bench_id: 'bn_1', name: id, status, created, score: total === null ? null : { total, partial: false, axes: [] }, progress: { done: 0, total: 10, condition: null, severity: null } }) as unknown as BenchEntry;
  const loop = (id: string, created: string, status: BenchLoop['status'] = 'running'): BenchLoop => ({ id, bench_id: 'bn_1', name: id, status, created }) as unknown as BenchLoop;
  const bench = (name: string, entries = 0): Bench => ({ id: 'bn_1', name, entries }) as unknown as Bench;
  beforeEach(() => { saveHub(); vi.useFakeTimers(); });

  it('reconciles applyById/upsertImage/applyChanges linearly and manages LiveLabelJob streams, pagination, 404s, batching, and mock jobs', async () => {
    const list = [img('1'), img('2')];
    expect([upsertImage(list, img('2', 'labeled')).map((i) => `${i.id} ${i.status}`), upsertImage(list, img('3')).map((i) => i.id)]).toEqual([['1 pending', '2 labeled'], ['1', '2', '3']]);
    expect(applyChanges([img('1'), img('2'), img('3')], new Map<string, LabelImage | null>([['2', img('2', 'labeling')], ['1', null], ['4', img('4')]])).map((i) => `${i.id} ${i.status}`)).toEqual(['2 labeling', '3 pending', '4 pending']);
    expect(applyById([entry('a', 'done'), entry('b', 'running'), entry('c', 'failed')], [['b', entry('b', 'done')], ['c', null], ['d', entry('d', 'queued')]]).map((e) => `${e.id} ${e.status}`)).toEqual(['a done', 'b done', 'd queued']);
    let reads = 0;
    const counted = (i: LabelImage) => new Proxy(i, { get: (t, k) => (k === 'id' && reads++, Reflect.get(t, k)) });
    const out = applyChanges(Array.from({ length: 2000 }, (_, i) => counted(img(String(i)))), Array.from({ length: 2000 }, (_, i) => counted(img(String(i + 1000), 'labeled'))).map((i) => [i.id, i] as const));
    expect([out.length, out[999]?.status, out[1000]?.status, reads < 20_000]).toEqual([3000, 'pending', 'labeled', true]);

    let handlers: LabelEventHandlers = {}, page = deferred<LabelImagePage>(), snapshot = job('idle');
    const resetFake = () => {
      page = deferred<LabelImagePage>(); snapshot = job('idle');
      hub.api = { mock: false, labelJob: () => Promise.resolve(snapshot), labelImages: () => page.promise, labelLogs: () => Promise.resolve({ lines: [{ t: '2026-11-09T10:00:00Z', level: 'info', message: 'added 3 images' }] }), labelEvents: (_id, h) => ((handlers = h), () => {}) } as Partial<Api> as Api;
      hub.mode = 'live';
    };
    const mount = () => { let live!: LiveLabelJob; const stop = root(() => { live = new LiveLabelJob(() => 'lb_1'); }); flush(); return { live, stop }; };
    resetFake();
    const { live: l1, stop: s1 } = mount();
    handlers.image?.(img('2', 'labeling')); handlers.removed?.({ id: '3' }); handlers.job?.(job('running'));
    page.resolve({ total: 3, images: [img('1'), img('2'), img('3')] }); await tick();
    expect([l1.loading, l1.job?.status, l1.images.map((i) => `${i.id} ${i.status}`)]).toEqual([false, 'running', ['1 pending', '2 labeling']]);
    const r0 = l1.logsLog.read(null);
    handlers.log?.({ t: '2026-11-09T10:00:05Z', level: 'info', message: 'b' }); expect(l1.logsLog.read(r0.cursor).added.map((l) => l.message)).toEqual(['b']);
    handlers.log?.({ t: '2026-11-09T10:00:01Z', level: 'info', message: 'a' }); expect(l1.logs.map((l) => l.message)).toEqual(['added 3 images', 'a', 'b']);
    const mark = l1.mark(); handlers.image?.(img('1', 'labeling')); l1.put([img('1', 'labeled'), img('4')], mark);
    expect(l1.images.map((i) => `${i.id} ${i.status}`)).toEqual(['1 labeling', '2 labeling', '4 pending']);
    l1.drop('4'); expect(l1.images.map((i) => i.id)).toEqual(['1', '2']);
    const ans = deferred<LabelJob>(), acting = l1.act(() => ans.promise);
    handlers.job?.(job('stopping')); ans.resolve(job('running')); await acting; expect(l1.job?.status).toBe('stopping');
    const staleAct = deferred<LabelJob>(), act2 = l1.act(() => staleAct.promise);
    snapshot = { ...job('idle'), id: 'lb_1', name: 'new-server-job' }; page = deferred<LabelImagePage>(); hub.epoch += 1; flush();
    page.resolve({ total: 0, images: [] }); await tick(); staleAct.resolve({ ...job('running'), id: 'lb_1', name: 'old-server-job' }); await act2;
    expect([l1.job?.name, l1.job?.status]).toEqual(['new-server-job', 'idle']); s1();

    const all = Array.from({ length: 1200 }, (_, i) => img(String(i + 1)));
    hub.api = { ...hub.api, labelImages: (_id: string, q: { offset?: number; limit?: number } = {}) => Promise.resolve({ total: all.length, images: all.slice(q.offset ?? 0, (q.offset ?? 0) + (q.limit ?? 100)) }) } as Api;
    const { live: l2, stop: s2 } = mount(); await tick(); expect([l2.images.length, l2.images.at(-1)?.id]).toEqual([1200, '1200']); s2();

    resetFake();
    const gone = new ApiError(404, 'label_job_not_found', 'No labeling job with id lb_1.'), closes = vi.fn(), ev = hub.api.labelEvents;
    hub.api.labelEvents = (id, h) => (ev(id, h), closes);
    const { live: l3, stop: s3 } = mount(); page.resolve({ total: 1, images: [img('1')] }); await tick(); handlers.connection?.('open'); await tick();
    const asked = vi.fn(() => Promise.reject(gone)); hub.api.labelJob = asked; handlers.connection?.('reconnecting'); handlers.connection?.('reconnecting'); await tick();
    expect([l3.error, l3.job, l3.connection, closes.mock.calls.length, asked.mock.calls.length]).toEqual([gone, undefined, 'idle', 1, 1]); s3();

    resetFake();
    let l4!: LiveLabelJob, imageUpdates = 0;
    const s4 = root(() => { l4 = new LiveLabelJob(() => 'lb_1'); effect(() => { void l4.images; imageUpdates++; }); });
    flush(); page.resolve({ total: 2, images: [img('1'), img('2')] }); await tick(20); imageUpdates = 0;
    handlers.image?.(img('1', 'labeling')); handlers.image?.(img('1', 'labeled')); handlers.removed?.({ id: '2' });
    flush(); expect(imageUpdates).toBe(0); await tick(20); expect([imageUpdates, l4.images.map((i) => `${i.id} ${i.status}`)]).toEqual([1, ['1 labeled']]);
    handlers.connection?.('reconnecting'); await tick(STREAM_GRACE_MS); expect(l4.lost).not.toBeNull();
    handlers.connection?.('open'); handlers.reconnect?.(); await tick(); expect(l4.lost).toBeNull(); s4(); expect(vi.getTimerCount()).toBe(0);

    resetFake();
    const signals: (AbortSignal | undefined)[] = [];
    hub.api = { ...hub.api, labelJob: (_id, s) => (signals.push(s), new Promise(() => {})), labelImages: (_id, _q, s) => (signals.push(s), new Promise(() => {})), labelLogs: (_id, _l, s) => (signals.push(s), new Promise(() => {})) } as Api;
    const { stop: s5 } = mount(); await tick(); s5(); expect([signals.length, signals.every((s) => s?.aborted), vi.getTimerCount()]).toEqual([3, true, 0]);

    vi.setSystemTime(Date.parse('2026-11-09T12:00:00Z'));
    hub.api = new MockApi('normal', 0); hub.mode = 'mock';
    let liveM!: LiveLabelJob; const sM = root(() => { liveM = new LiveLabelJob(() => 'lb_3f9a'); }); flush();
    await tick(100); expect(liveM.images).toHaveLength(96);
    const done = liveM.job!.run!.done + liveM.job!.run!.failed; await tick(3 * BATCH_MS);
    expect([liveM.job!.run!.done + liveM.job!.run!.failed, liveM.images.filter((i) => i.status === 'labeling').length, liveM.logs.some((l) => l.message.startsWith('call '))]).toEqual([done + 12, 12, true]); sM();
  });

  it('manages LiveBench SSE order, coalesced resyncs, optimistic ops, 404s, aborts, and live mock benchmarks', async () => {
    let handlers: BenchEventHandlers = {}, entries = deferred<BenchEntry[]>(), snapshot = bench('first');
    const loads = vi.fn();
    const resetFake = () => {
      entries = deferred<BenchEntry[]>(); snapshot = bench('first'); loads.mockReset();
      hub.api = { mock: false, bench: () => Promise.resolve(snapshot), benchEntries: () => (loads(), entries.promise), benchLoops: () => Promise.resolve([loop('l1', '2026-11-01T00:00:00Z', 'done')]), benchEvents: (_id, h) => ((handlers = h), () => {}) } as Partial<Api> as Api;
      hub.mode = 'live';
    };
    const mount = () => { let live!: LiveBench; const stop = root(() => { live = new LiveBench(() => 'bn_1'); }); flush(); return { live, stop }; };
    resetFake();
    const { live: l1, stop: s1 } = mount();
    handlers.entry?.(entry('b', 'done', 80)); handlers.removed?.({ id: 'c' }); handlers.loop?.(loop('l2', '2026-11-09T00:00:00Z'));
    entries.resolve([entry('a', 'done', 70), entry('b', 'running'), entry('c', 'failed')]); await tick();
    expect([l1.loading, l1.entries.map((e) => `${e.id} ${e.status}`), l1.loops.map((l) => l.id)]).toEqual([false, ['b done', 'a done'], ['l2', 'l1']]);

    entries = deferred<BenchEntry[]>(); snapshot = bench('renamed', 4); handlers.bench?.(snapshot); handlers.bench?.(snapshot);
    await tick(RESYNC_MS); entries.resolve([entry('a', 'done', 70), entry('z', 'queued')]); await tick();
    expect([l1.bench?.name, loads.mock.calls.length, l1.entries.map((e) => e.id)]).toEqual(['renamed', 2, ['a', 'z']]);

    const mark = l1.mark(); handlers.entry?.(entry('a', 'stopped')); l1.putEntry(entry('a', 'stopping'), mark);
    expect(l1.entries.find((e) => e.id === 'a')?.status).toBe('stopped');
    l1.putEntry(entry('n', 'queued'), l1.mark()); l1.dropEntry('n'); expect(l1.entries.map((e) => e.id)).not.toContain('n');
    const answer = deferred<Bench>(), acting = l1.act(() => answer.promise);
    handlers.bench?.(bench('from stream')); answer.resolve(bench('from answer')); await acting; expect(l1.bench?.name).toBe('from stream');

    const netErr = new ApiError(0, 'network', 'Failed to fetch'), spy = vi.spyOn(hub.api, 'benchEntries').mockRejectedValue(netErr);
    handlers.connection?.('reconnecting'); await tick(RESYNC_MS + 10); expect([l1.error, l1.resyncError]).toEqual([undefined, netErr]);
    spy.mockResolvedValue([]); await tick(1100); expect(l1.resyncError).toBeUndefined();
    await tick(STREAM_GRACE_MS); expect(l1.lost).not.toBeNull();
    handlers.connection?.('open'); handlers.reconnect?.(); await tick(); expect(l1.lost).toBeNull(); s1();

    resetFake();
    const closes = vi.fn(), ev = hub.api.benchEvents; hub.api.benchEvents = (id, h) => (ev(id, h), closes);
    const { live: l2, stop: s2 } = mount(); entries.resolve([entry('a', 'done', 70)]); await tick();
    const gone = new ApiError(404, 'bench_not_found', 'No benchmark'); hub.api.bench = () => Promise.reject(gone);
    handlers.connection?.('reconnecting'); await tick(RESYNC_MS);
    expect([l2.error, l2.bench, l2.connection, closes.mock.calls.length, vi.getTimerCount()]).toEqual([gone, undefined, 'idle', 1, 0]); s2();

    resetFake();
    const signals: (AbortSignal | undefined)[] = [];
    hub.api = { ...hub.api, bench: (_id, s) => (signals.push(s), new Promise(() => {})), benchEntries: (_id, s) => (signals.push(s), new Promise(() => {})), benchLoops: (_id, s) => (signals.push(s), new Promise(() => {})) } as Api;
    const { stop: s3 } = mount(); await tick(); s3(); expect([signals.length, signals.every((s) => s?.aborted), vi.getTimerCount()]).toEqual([3, true, 0]);

    vi.setSystemTime(Date.parse('2026-11-09T12:00:00Z'));
    hub.api = new MockApi('normal', 0); hub.mode = 'mock';
    let liveM!: LiveBench; root(() => { liveM = new LiveBench(() => 'bn_3c90'); }); flush(); await tick(400);
    const run = () => liveM.entries.find((e) => e.id === 'be_f108')!, before = run().progress.done;
    await tick(5000); expect(run().progress.done).toBeGreaterThan(before);
    await tick(70_000); expect(run().status).toBe('done');
    const done = liveM.entries.filter((e) => e.status === 'done'), complete = done.filter((e) => !e.score!.partial), partial = done.filter((e) => e.score!.partial);
    expect(done.map((e) => e.id)).toEqual([...complete, ...partial].map((e) => e.id));
    for (const g of [complete, partial]) expect(g.map((e) => e.score!.total)).toEqual([...g.map((e) => e.score!.total)].sort((a, b) => b - a));
  });
});
