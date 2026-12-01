// @vitest-environment happy-dom
// A late Stop answer (issue #382): the stream may say the run ended while the stop was on its way.
import { flush as flushSync, signal } from 'fw';
import { afterEach, beforeEach, describe, expect, it } from 'vitest';
import { stopDescription, stoppedToast } from '../../routes/run/StopRun';
import { toast } from '$lib/ui/toast';
import type { Api } from './client';
import { hub } from './index';
import { deferred, setupLiveRun, teardownApi, tick } from './testHelpers.testing';
import type { Run } from './types';

describe('LiveRun.stop', () => {
  let ctx: Awaited<ReturnType<typeof setupLiveRun>>;
  let serverStatus: Run['status'] = 'running';

  beforeEach(async () => {
    ctx = await setupLiveRun();
    serverStatus = 'running';
    ctx.setFake({ run: () => Promise.resolve({ ...ctx.snapshot, status: serverStatus, step: 2 }) });
  });
  afterEach(teardownApi);

  const stoppingSnap = () => ({ ...ctx.snapshot, status: 'stopping' as const, step: 2 });
  async function started() {
    const { live } = ctx.mount();
    await tick();
    expect(live.run?.status).toBe('running');
    return live;
  }

  it('keeps a Completed the stream reported while the stop was on its way', async () => {
    const live = await started();
    const answer = deferred<Run>();
    const pending = live.stop(() => answer.promise);
    serverStatus = 'completed';
    ctx.handlers.status?.({ status: 'completed', error: null });
    await tick();
    expect(live.run?.status).toBe('completed');
    answer.resolve(stoppingSnap());
    const now = await pending;
    expect([now?.status, live.run?.status]).toEqual(['completed', 'completed']);
    stoppedToast(now!, 0);
    expect(toast.items.map((t) => [t.title, t.detail])).toEqual([[`${ctx.snapshot.name} completed`, 'It finished before the stop took effect, with all its results.']]);
  });

  it('keeps an end a snapshot brought while the stop was on its way (no status event)', async () => {
    const live = await started();
    const answer = deferred<Run>();
    const pending = live.stop(() => answer.promise);
    live.run = { ...live.run!, status: 'completed' };
    answer.resolve(stoppingSnap());
    expect([(await pending)?.status, live.run?.status]).toEqual(['completed', 'completed']);
  });

  it('keeps a newer attempt: stopped, then resumed elsewhere, before the answer came (review of #389, round 2)', async () => {
    const live = await started();
    const answer = deferred<Run>();
    const pending = live.stop(() => answer.promise);
    serverStatus = 'stopped';
    ctx.handlers.status?.({ status: 'stopped', error: null });
    await tick();
    serverStatus = 'running';
    ctx.handlers.status?.({ status: 'running', error: null });
    await tick();
    answer.resolve(stoppingSnap());
    expect([(await pending)?.status, live.run?.status]).toEqual(['running', 'running']);
  });

  it('applies the answer when no status event came meanwhile', async () => {
    const live = await started();
    const now = await live.stop(() => Promise.resolve(stoppingSnap()));
    expect([now?.status, live.run?.status]).toEqual(['stopping', 'stopping']);
  });

  it("leaves the run to the stream once it reported a status meanwhile (a reconnect's running): its stopping follows", async () => {
    const live = await started();
    const answer = deferred<Run>();
    const pending = live.stop(() => answer.promise);
    ctx.handlers.status?.({ status: 'running', error: null });
    answer.resolve(stoppingSnap());
    expect((await pending)?.status).toBe('running');
    ctx.handlers.status?.({ status: 'stopping', error: null });
    expect(live.run?.status).toBe('stopping');
  });

  it('keeps a newer attempt a snapshot brought before its status event (review of #389, round 3)', async () => {
    const live = await started();
    const answer = deferred<Run>();
    const pending = live.stop(() => answer.promise);
    live.run = { ...live.run!, status: 'queued' };
    ctx.handlers.status?.({ status: 'queued', error: null });
    answer.resolve(stoppingSnap());
    expect([(await pending)?.status, live.run?.status]).toEqual(['queued', 'queued']);
  });

  it('ignores late stop and resume answers after switching to another run id', async () => {
    const runId = signal<string>('run_a');
    (hub.api as Partial<Api>).run = (id) => Promise.resolve({ ...ctx.snapshot, id, name: id, status: id === 'run_a' ? 'running' : 'completed', step: 2 });
    const { live } = ctx.mount(() => runId.get());
    await tick();
    expect(live.run?.id).toBe('run_a');
    const [stopAnswer, resumeAnswer] = [deferred<Run>(), deferred<Run>()];
    const pendingStop = live.stop(() => stopAnswer.promise);
    const pendingResume = live.resume(() => resumeAnswer.promise);
    runId.set('run_b');
    flushSync();
    await tick();
    expect([live.run?.id, live.run?.status]).toEqual(['run_b', 'completed']);
    stopAnswer.resolve({ ...ctx.snapshot, id: 'run_a', name: 'run_a', status: 'stopping', step: 2 });
    resumeAnswer.resolve({ ...ctx.snapshot, id: 'run_a', name: 'run_a', status: 'queued', step: 1 });
    await Promise.all([pendingStop, pendingResume]);
    expect([live.run?.id, live.run?.status, live.server?.id]).toEqual(['run_b', 'completed', 'run_b']);
  });
});

describe('stoppedToast', () => {
  afterEach(teardownApi);

  it('does not claim nothing is saved before the run has stopped', () => {
    stoppedToast({ name: 'r', epoch: 1, status: 'stopping' }, 0);
    expect(toast.items.map((t) => t.detail)).toEqual(['No epoch had finished yet. Unless one finishes before it stops, nothing is saved.']);
  });

  it('tells a run that ended before the answer came as it ended, claiming only the epochs known finished', () => {
    stoppedToast({ name: 'r', epoch: 1, status: 'stopped' }, 0);
    stoppedToast({ name: 's', epoch: 3, status: 'stopped' }, 2);
    stoppedToast({ name: 'f', epoch: 1, status: 'failed' }, 0);
    expect(toast.items.map((t) => [t.title, t.detail])).toEqual([
      ['Stopped r', undefined],
      ['Stopped s', 'The checkpoint from epoch 2 is kept.'],
      ['f failed', 'Its page has the error and the log.'],
    ]);
  });

  it('says nothing for a run the page shows active again (resumed elsewhere since, or its stopping not streamed yet)', () => {
    stoppedToast({ name: 'r', epoch: 2, status: 'running' }, 1);
    stoppedToast({ name: 'q', epoch: 2, status: 'queued' }, 1);
    expect(toast.items).toEqual([]);
  });

  it('the confirm does not promise nothing is saved either', () => {
    expect(stopDescription({ status: 'running' }, 0)).toBe('Training stops after the current step. No epoch has finished yet: unless one finishes first, nothing is saved.');
  });
});
