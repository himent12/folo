// @vitest-environment happy-dom
// A run's end while a view follows it (issue #327): validated epochs reach the view regardless of arrival order.
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { RunModel } from '../../routes/run/runModel';
import type { LiveRun } from './live';
import { epochsValidated } from './progress';
import { deferred, makeEpoch, makeStep, setupLiveRun, teardownApi, tick } from './testHelpers.testing';
import type { Run, RunLogs, RunMetrics, Step } from './types';

const steps: Step[] = [1, 2, 3, 4].map((n) => ({ ...makeStep(n, 1), eta_s: 4 - n }));
const ep = makeEpoch(1);
const readings = (live: LiveRun) =>
  new RunModel({
    get run() { return live.run; },
    steps: live.stepsLog,
    epochs: live.epochsLog,
    get version() { return live.version; },
    get server() { return live.server; },
    get shortAnswers() { return live.shortAnswers; },
  });

describe('LiveRun at a run’s end (issue #327)', () => {
  let ctx: Awaited<ReturnType<typeof setupLiveRun>>;
  let running: Run;
  let completed: Run;
  let run: () => Promise<Run>;
  let metrics: () => Promise<RunMetrics>;
  let logs: () => Promise<RunLogs>;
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
    calls = 0;
    signals = [];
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
  afterEach(teardownApi);

  it('asks again when a reconnect read the history before the validation and the snapshot after the end', async () => {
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

  it('applies the final metrics while its log request stalls', async () => {
    logs = () => new Promise(() => {});
    run = () => Promise.resolve(completed);
    metrics = () => Promise.resolve({ steps, epochs: [ep] });
    ctx.handlers.status?.({ status: 'completed', error: null });
    await tick();
    expect([live.epochs.map((e) => e.epoch), live.error]).toEqual([[1], undefined]);
  });

  it('lets a slow final history download for as long as it keeps arriving, and applies it once', async () => {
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
  });

  it('aborts its requests and clears its timers when the view goes, with requests stalled', async () => {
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

  it('ignores a resync that fails after the end started the final history request, and its retry', async () => {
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
  });

  it('publishes the epoch the stream delivered with the end, not a frame later', async () => {
    const final = deferred<RunMetrics>();
    metrics = () => final.promise;
    run = () => Promise.resolve(completed);
    ctx.handlers.epoch?.(ep);
    const v = live.version;
    ctx.handlers.status?.({ status: 'completed', error: null });
    expect(live.version).toBeGreaterThan(v);
    expect(live.epochs).toHaveLength(1);
    final.resolve({ steps, epochs: [ep] });
    await tick();
    expect(live.epochs).toHaveLength(1);
  });

  it('calls nothing final after a lost stream until the late ended snapshot and the last epoch are in', async () => {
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
    expect([live.run?.status, live.epochs.map((e) => e.epoch)]).toEqual(['completed', [1]]);
    expect([live.results?.final, m.final.get(), m.pending.get()]).toEqual([false, false, false]);
    snap.resolve(two);
    history.resolve({ steps, epochs: [ep, { ...ep, epoch: 2 }] });
    await tick();
    expect([live.epochs.map((e) => e.epoch), live.results?.final, m.final.get()]).toEqual([[1, 2], true, true]);
  });

  it('takes a history that stays short of the ended snapshot as all there is after three answers, and stops asking', async () => {
    const three: Run = { ...completed, epochs: 3, epoch: 3, best: { epoch: 3, map50_95: 0.4 } };
    const m = readings(live);
    run = () => Promise.resolve(three);
    metrics = () => Promise.resolve({ steps, epochs: [ep] });
    const asked = calls;
    ctx.handlers.status?.({ status: 'completed', error: null });
    await tick();
    expect([m.pending.get(), m.shortNote.get()]).toEqual([true, null]);
    await tick(60_000);
    expect([calls - asked, live.epochs.map((e) => e.epoch), m.pending.get(), m.final.get(), live.error]).toEqual([3, [1], false, false, undefined]);
    expect(m.shortNote.get()).toEqual({
      title: 'Epochs 2–3 are missing from its history',
      why: "The run's record names 3 validated epochs; its history ends at epoch 1. The readings show what was recorded.",
    });
    await tick(120_000);
    expect([calls - asked, vi.getTimerCount()]).toEqual([3, 0]);
  });
});
