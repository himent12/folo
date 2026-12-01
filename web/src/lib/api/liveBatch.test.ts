// @vitest-environment happy-dom
import { effect, flush as flushSync } from 'fw';
import { afterEach, beforeEach, describe, expect, it } from 'vitest';
import { hub } from './index';
import { LiveRun, LOG_TRIM_BATCH, MAX_LOGS } from './live';
import { logTime, makeStep, root, setupLiveRun, teardownApi, tick } from './testHelpers.testing';

describe('LiveRun frame batching and chunked log trimming', () => {
  let ctx: Awaited<ReturnType<typeof setupLiveRun>>;

  beforeEach(async () => { ctx = await setupLiveRun(); });
  afterEach(teardownApi);

  it('coalesces a burst of step events into a single run and version update on the next animation frame', async () => {
    ctx.setFake({
      run: () => Promise.resolve({ ...ctx.snapshot, status: 'running', step: 2, steps_per_epoch: 0 }),
      runMetrics: () => Promise.resolve({ steps: [makeStep(1), makeStep(2)], epochs: [] }),
    });
    let live!: LiveRun;
    let runUpdates = 0;
    let versionUpdates = 0;
    root(() => {
      live = new LiveRun(() => 'run_7d1e');
      effect(() => { void live.run; runUpdates++; });
      effect(() => { void live.version; versionUpdates++; });
    });
    flushSync();
    await tick(20);
    runUpdates = versionUpdates = 0;
    for (let i = 3; i <= 22; i++) {
      ctx.handlers.step?.({ ...makeStep(i, i), eta_s: 100 - i, ...(i === 5 ? { steps_per_epoch: 42 } : {}) });
    }
    flushSync();
    expect([runUpdates, versionUpdates, live.steps.at(-1)?.step]).toEqual([0, 0, 22]);
    await tick(20);
    expect([runUpdates, versionUpdates, live.run?.step, live.run?.epoch, live.run?.eta_s, live.run?.steps_per_epoch]).toEqual([1, 1, 22, 22, 78, 42]);
  });

  it('batches live log trimming in chunks of LOG_TRIM_BATCH while keeping total line counts exact', async () => {
    const initial = Array.from({ length: MAX_LOGS }, (_, i) => ({ t: logTime(i), level: 'info' as const, message: `init ${i}` }));
    ctx.setFake({ run: () => Promise.resolve({ ...ctx.snapshot, status: 'running' }), runLogs: () => Promise.resolve({ lines: initial, total: MAX_LOGS }) });
    const { live } = ctx.mount();
    await tick();
    expect([live.logs.length, live.logsEarlier]).toEqual([MAX_LOGS, 0]);
    for (let i = 0; i < LOG_TRIM_BATCH - 1; i++) ctx.handlers.log?.({ t: logTime(MAX_LOGS + i), level: 'info', message: `stream ${i}` });
    expect([live.logs.length, live.logsEarlier]).toEqual([MAX_LOGS + LOG_TRIM_BATCH - 1, 0]);
    ctx.handlers.log?.({ t: logTime(MAX_LOGS + LOG_TRIM_BATCH - 1), level: 'info', message: `stream ${LOG_TRIM_BATCH - 1}` });
    expect([live.logs.length, live.logsEarlier]).toEqual([MAX_LOGS, LOG_TRIM_BATCH]);
    for (let i = 0; i < 10; i++) ctx.handlers.log?.({ t: logTime(MAX_LOGS + LOG_TRIM_BATCH + i), level: 'info', message: `buf ${i}` });
    expect(live.logs.length).toBe(MAX_LOGS + 10);
    hub.api.runLogs = () => Promise.resolve({ lines: live.logs.slice(-500) });
    ctx.handlers.reconnect?.();
    await tick();
    expect([live.logs.length, live.logsEarlier]).toEqual([MAX_LOGS, LOG_TRIM_BATCH + 10]);
  });

  it('preserves pending step progress when status arrives mid-frame without double-updating on the next frame', async () => {
    ctx.setFake({
      run: () => Promise.resolve({ ...ctx.snapshot, status: 'running', step: 2, steps_per_epoch: 10 }),
      runMetrics: () => Promise.resolve({ steps: [makeStep(1), makeStep(2)], epochs: [] }),
    });
    let live!: LiveRun;
    let runUpdates = 0;
    root(() => {
      live = new LiveRun(() => 'run_7d1e');
      effect(() => { void live.run; runUpdates++; });
    });
    flushSync();
    await tick(20);
    runUpdates = 0;
    ctx.handlers.step?.({ ...makeStep(9, 3), eta_s: 42 });
    ctx.handlers.status?.({ status: 'stopping', error: null });
    flushSync();
    expect([live.run?.status, live.run?.step, live.run?.epoch, runUpdates]).toEqual(['stopping', 9, 3, 1]);
    await tick(20);
    expect([runUpdates, live.run?.step]).toEqual([1, 9]);
  });
});
