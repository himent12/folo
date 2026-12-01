// @vitest-environment happy-dom
import { effect, flush as flushSync } from 'fw';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { ApiError, type Api, type LabelEventHandlers } from './client';
import { hub } from './index';
import { STREAM_GRACE_MS } from './live';
import { applyChanges, LiveLabelJob, upsertImage } from './liveLabel';
import { MockApi } from './mock';
import { BATCH_MS } from './mock/label';
import { deferred, root, saveHub, teardownApi, tick } from './testHelpers.testing';
import type { LabelImage, LabelImagePage, LabelJob } from './types';

const img = (id: string, status: LabelImage['status'] = 'pending'): LabelImage =>
  ({ id, file: `${id}.jpg`, width: 640, height: 480, status, boxes: [], source: null, error: null });
const job = (status: LabelJob['status'], images = 3) =>
  ({ id: 'lb_1', name: 'j', status, counts: { images, pending: images, labeled: 0, failed: 0, boxes: 0 } }) as LabelJob;

describe('upsertImage and applyChanges', () => {
  it('replaces an image in place, or adds a new one at the end', () => {
    const list = [img('1'), img('2')];
    expect(upsertImage(list, img('2', 'labeled')).map((i) => `${i.id} ${i.status}`)).toEqual(['1 pending', '2 labeled']);
    expect(upsertImage(list, img('3')).map((i) => i.id)).toEqual(['1', '2', '3']);
    expect(list.map((i) => i.status)).toEqual(['pending', 'pending']);
  });

  it('applies what the stream said over a loaded list, removals included', () => {
    const changes = new Map<string, LabelImage | null>([['2', img('2', 'labeling')], ['1', null], ['4', img('4')]]);
    expect(applyChanges([img('1'), img('2'), img('3')], changes).map((i) => `${i.id} ${i.status}`)).toEqual(['2 labeling', '3 pending', '4 pending']);
  });

  it('keeps the order: changed images in place, new ones at the end in the order given', () => {
    const out = applyChanges([img('1'), img('2')], [['5', img('5')], ['2', img('2', 'labeled')], ['4', img('4')], ['5', img('5', 'labeling')]]);
    expect(out.map((i) => `${i.id} ${i.status}`)).toEqual(['1 pending', '2 labeled', '5 labeling', '4 pending']);
  });

  it('merges a bulk answer in one pass, not a search of the list per image', () => {
    let reads = 0;
    const counted = (i: LabelImage) => new Proxy(i, { get: (t, k) => (k === 'id' && reads++, Reflect.get(t, k)) });
    const list = Array.from({ length: 10_000 }, (_, i) => counted(img(String(i))));
    const answer = Array.from({ length: 10_000 }, (_, i) => counted(img(String(i + 5_000), 'labeled')));
    const out = applyChanges(list, answer.map((i) => [i.id, i] as const));
    expect([out.length, out[4_999]?.status, out[5_000]?.status, out.at(-1)?.id]).toEqual([15_000, 'pending', 'labeled', '14999']);
    expect(reads).toBeLessThan(100_000);
  });
});

describe('LiveLabelJob ordering', () => {
  let handlers: LabelEventHandlers = {};
  let page = deferred<LabelImagePage>();
  let snapshot: LabelJob = job('idle');
  const loads = vi.fn();

  beforeEach(() => {
    saveHub();
    vi.useFakeTimers();
    page = deferred<LabelImagePage>();
    snapshot = job('idle');
    loads.mockReset();
    const fake: Partial<Api> = {
      mock: false,
      labelJob: () => Promise.resolve(snapshot),
      labelImages: () => (loads(), page.promise),
      labelLogs: () => Promise.resolve({ lines: [{ t: '2026-11-09T10:00:00Z', level: 'info', message: 'added 3 images' }] }),
      labelEvents: (_id, h) => ((handlers = h), () => {}),
    };
    hub.api = fake as Api;
    hub.mode = 'live';
  });
  afterEach(teardownApi);

  function mount() {
    let live!: LiveLabelJob;
    const stop = root(() => { live = new LiveLabelJob(() => 'lb_1'); });
    flushSync();
    return { live, stop };
  }
  function spyClose() {
    const closes = vi.fn();
    const events = hub.api.labelEvents;
    hub.api.labelEvents = (id, h) => (events(id, h), closes);
    return closes;
  }

  it('applies image and job events heard during the load over its answer', async () => {
    const { live } = mount();
    expect(live.loading).toBe(true);
    handlers.image?.(img('2', 'labeling'));
    handlers.removed?.({ id: '3' });
    handlers.job?.(job('running'));
    page.resolve({ total: 3, images: [img('1'), img('2'), img('3')] });
    await tick();
    expect([live.loading, live.job?.status]).toEqual([false, 'running']);
    expect(live.images.map((i) => `${i.id} ${i.status}`)).toEqual(['1 pending', '2 labeling']);
    expect(live.logs.map((l) => l.message)).toEqual(['added 3 images']);
  });

  it('keeps its log as an append log: a later line is appended in place, one out of order replaces the list', async () => {
    const { live } = mount();
    page.resolve({ total: 0, images: [] });
    await tick();
    const r0 = live.logsLog.read(null);
    expect(r0.added.map((l) => l.message)).toEqual(['added 3 images']);
    handlers.log?.({ t: '2026-11-09T10:00:05Z', level: 'info', message: 'b' });
    const r1 = live.logsLog.read(r0.cursor);
    expect([r1.reset, r1.added.map((l) => l.message)]).toEqual([false, ['b']]);
    handlers.log?.({ t: '2026-11-09T10:00:01Z', level: 'info', message: 'a' });
    expect([live.logsLog.read(r1.cursor).reset, live.logs.map((l) => l.message)]).toEqual([true, ['added 3 images', 'a', 'b']]);
  });

  it('loads the images again on reload, replacing its list', async () => {
    const { live } = mount();
    page.resolve({ total: 1, images: [img('1')] });
    await tick();
    expect(loads).toHaveBeenCalledTimes(1);
    page = deferred<LabelImagePage>();
    handlers.reload?.({});
    page.resolve({ total: 3, images: [img('1', 'labeled'), img('2'), img('3')] });
    await tick();
    expect(loads).toHaveBeenCalledTimes(2);
    expect(live.images.map((i) => `${i.id} ${i.status}`)).toEqual(['1 labeled', '2 pending', '3 pending']);
  });

  it('loads every page of a large job', async () => {
    const all = Array.from({ length: 2500 }, (_, i) => img(String(i + 1)));
    hub.api = { ...hub.api, labelImages: (_id: string, q: { offset?: number; limit?: number } = {}) => Promise.resolve({ total: all.length, images: all.slice(q.offset ?? 0, (q.offset ?? 0) + (q.limit ?? 100)) }) } as Api;
    const { live } = mount();
    await tick();
    expect([live.images.length, live.images.at(-1)?.id]).toEqual([2500, '2500']);
  });

  it('loads again when an image was removed while it loaded page after page, so no image is skipped', async () => {
    let server = Array.from({ length: 1001 }, (_, i) => img(String(i + 1)));
    let calls = 0;
    hub.api = {
      ...hub.api,
      labelImages: async (_id: string, q: { offset?: number; limit?: number } = {}) => {
        await Promise.resolve();
        const p = { total: server.length, images: server.slice(q.offset ?? 0, (q.offset ?? 0) + (q.limit ?? 100)) };
        if (++calls === 1) { server = server.filter((i) => i.id !== '5'); handlers.removed?.({ id: '5' }); }
        return p;
      },
    } as Api;
    const { live } = mount();
    await tick();
    expect([live.images.length, live.images.some((i) => i.id === '5'), live.images.at(-1)?.id]).toEqual([1000, false, '1001']);
  });

  it("shows an action's answer, except for an image the stream told of after the action began", async () => {
    const { live } = mount();
    page.resolve({ total: 3, images: [img('1'), img('2'), img('3')] });
    await tick();
    let mark = live.mark();
    handlers.removed?.({ id: '2' });
    live.put([img('2'), img('4')], mark);
    expect(live.images.map((i) => i.id)).toEqual(['1', '3', '4']);
    mark = live.mark();
    handlers.image?.(img('1', 'labeling'));
    live.put([img('1', 'labeled')], mark);
    expect(live.images[0]?.status).toBe('labeling');
    live.put([img('3', 'labeled')], live.mark());
    expect(live.images.map((i) => `${i.id} ${i.status}`)).toEqual(['1 labeling', '3 labeled', '4 pending']);
  });

  it('applies an answer and a removal over a load that was in flight, which may predate them', async () => {
    const { live } = mount();
    page.resolve({ total: 2, images: [img('1'), img('2')] });
    await tick();
    page = deferred<LabelImagePage>();
    handlers.reload?.({});
    live.put([img('1', 'labeled')], live.mark());
    live.drop('2');
    page.resolve({ total: 2, images: [img('1'), img('2')] });
    await tick();
    expect(live.images.map((i) => `${i.id} ${i.status}`)).toEqual(['1 labeled']);
  });

  it('does not let an answer bring back what a list asked for since the action began no longer has', async () => {
    const { live } = mount();
    page.resolve({ total: 1, images: [img('1')] });
    await tick();
    const mark = live.mark();
    page = deferred<LabelImagePage>();
    handlers.reload?.({});
    page.resolve({ total: 1, images: [img('1')] });
    await tick();
    live.put([img('2')], mark);
    expect(live.images.map((i) => i.id)).toEqual(['1']);
    const again = live.mark();
    page = deferred<LabelImagePage>();
    handlers.reload?.({});
    live.put([img('3')], again);
    expect(live.images.map((i) => i.id)).toEqual(['1', '3']);
    page.resolve({ total: 1, images: [img('1')] });
    await tick();
    expect(live.images.map((i) => i.id)).toEqual(['1']);
  });

  it('loads again when the stream opens and after a reconnect, and calls a stream lost only after the grace', async () => {
    const { live } = mount();
    page.resolve({ total: 1, images: [img('1')] });
    await tick();
    expect(loads).toHaveBeenCalledTimes(1);
    handlers.connection?.('open');
    await tick();
    expect(loads).toHaveBeenCalledTimes(2);
    handlers.connection?.('reconnecting');
    await tick(STREAM_GRACE_MS - 1);
    expect(live.lost).toBeNull();
    await tick(1);
    expect(live.lost).not.toBeNull();
    handlers.connection?.('open');
    handlers.reconnect?.();
    await tick();
    expect([loads.mock.calls.length, live.lost]).toEqual([3, null]);
  });

  it("keeps a job event that arrived while an action was answered, over the action's older answer", async () => {
    const { live } = mount();
    page.resolve({ total: 0, images: [] });
    await tick();
    const answer = deferred<LabelJob>();
    const acting = live.act(() => answer.promise);
    handlers.job?.(job('stopping'));
    answer.resolve(job('running'));
    await acting;
    expect(live.job?.status).toBe('stopping');
    await live.act(() => Promise.resolve(job('idle')));
    expect(live.job?.status).toBe('idle');
  });

  it('ignores a stale act() answer for the same job id after a server epoch switch', async () => {
    const { live } = mount();
    page.resolve({ total: 0, images: [] });
    await tick();
    expect([live.job?.id, live.job?.status]).toEqual(['lb_1', 'idle']);
    const stale = deferred<LabelJob>();
    const acting = live.act(() => stale.promise);
    snapshot = { ...job('idle'), id: 'lb_1', name: 'new-server-job' };
    page = deferred<LabelImagePage>();
    hub.epoch += 1;
    flushSync();
    page.resolve({ total: 0, images: [] });
    await tick();
    expect(live.job?.name).toBe('new-server-job');
    stale.resolve({ ...job('running'), id: 'lb_1', name: 'old-server-job' });
    await acting;
    expect([live.job?.name, live.job?.status]).toEqual(['new-server-job', 'idle']);
  });

  it('notices a job deleted elsewhere: a dropped stream whose job answers 404 shows it gone, and the stream closes', async () => {
    const closes = spyClose();
    const { live } = mount();
    page.resolve({ total: 1, images: [img('1')] });
    await tick();
    handlers.connection?.('open');
    await tick();
    expect(live.job?.id).toBe('lb_1');
    const gone = new ApiError(404, 'label_job_not_found', 'No labeling job with id lb_1.');
    const asked = vi.fn(() => Promise.reject(gone));
    hub.api.labelJob = asked;
    handlers.connection?.('reconnecting');
    handlers.connection?.('reconnecting');
    expect(asked).toHaveBeenCalledOnce();
    await tick();
    expect([live.error, live.job, live.images, live.connection]).toEqual([gone, undefined, [], 'idle']);
    expect(closes).toHaveBeenCalledOnce();
    await tick(60_000);
    expect([asked.mock.calls.length, live.lost]).toEqual([1, null]);
  });

  it('shows a job deleted before the page opened as gone, closes its stream and ignores what comes late', async () => {
    const closes = spyClose();
    const gone = new ApiError(404, 'label_job_not_found', 'No labeling job with id lb_1.');
    const asked = vi.fn(() => Promise.reject(gone));
    hub.api.labelJob = asked;
    const { live } = mount();
    page.resolve({ total: 0, images: [] });
    await tick();
    expect([live.error, live.connection]).toEqual([gone, 'idle']);
    expect(closes).toHaveBeenCalledOnce();
    handlers.connection?.('reconnecting');
    handlers.job?.(job('running'));
    handlers.image?.(img('9'));
    await tick(60_000);
    expect([live.job, live.images, live.connection, live.lost, asked.mock.calls.length]).toEqual([undefined, [], 'idle', null, 1]);
  });

  it('notices a job deleted elsewhere when the stream asks for a reload and the history answers 404', async () => {
    const closes = spyClose();
    const { live } = mount();
    page.resolve({ total: 1, images: [img('1')] });
    await tick();
    handlers.connection?.('open');
    await tick();
    const gone = new ApiError(404, 'label_job_not_found', 'No labeling job with id lb_1.');
    const asked = vi.fn(() => Promise.reject(gone));
    hub.api.labelJob = asked;
    handlers.reload?.({});
    await tick();
    expect([live.error, live.job, live.images]).toEqual([gone, undefined, []]);
    expect(closes).toHaveBeenCalledOnce();
    handlers.job?.(job('running'));
    await tick(60_000);
    expect([asked.mock.calls.length, live.job]).toEqual([1, undefined]);
  });

  it('rAF-batches bursts of image and log events into a single reactive flush', async () => {
    let live!: LiveLabelJob;
    let imageUpdates = 0;
    let versionUpdates = 0;
    root(() => {
      live = new LiveLabelJob(() => 'lb_1');
      effect(() => { void live.images; imageUpdates++; });
      effect(() => { void live.version; versionUpdates++; });
    });
    flushSync();
    page.resolve({ total: 3, images: [img('1'), img('2'), img('3')] });
    await tick(20);
    imageUpdates = versionUpdates = 0;
    handlers.image?.(img('1', 'labeling'));
    handlers.image?.(img('1', 'labeled'));
    handlers.image?.(img('2', 'labeled'));
    handlers.image?.(img('4', 'pending'));
    handlers.log?.({ t: '2026-11-09T10:00:05Z', level: 'info', message: 'l1' });
    handlers.log?.({ t: '2026-11-09T10:00:06Z', level: 'info', message: 'l2' });
    flushSync();
    expect([imageUpdates, versionUpdates]).toEqual([0, 0]);
    await tick(20);
    expect([imageUpdates, versionUpdates]).toEqual([1, 1]);
    expect(live.images.map((i) => `${i.id} ${i.status}`)).toEqual(['1 labeled', '2 labeled', '3 pending', '4 pending']);
    expect(live.logs.slice(-2).map((l) => l.message)).toEqual(['l1', 'l2']);
    imageUpdates = 0;
    handlers.removed?.({ id: '2' });
    handlers.image?.(img('3', 'labeled'));
    handlers.image?.(img('5', 'pending'));
    await tick(20);
    expect(imageUpdates).toBe(1);
    expect(live.images.map((i) => `${i.id} ${i.status}`)).toEqual(['1 labeled', '3 labeled', '4 pending', '5 pending']);
  });

  it('aborts in-flight requests and cancels pending frames on unmount', async () => {
    const signals: (AbortSignal | undefined)[] = [];
    hub.api = {
      ...hub.api,
      labelJob: (_id, s) => (signals.push(s), new Promise(() => {})),
      labelImages: (_id, _q, s) => (signals.push(s), new Promise(() => {})),
      labelLogs: (_id, _limit, s) => (signals.push(s), new Promise(() => {})),
    } as Api;
    const { stop } = mount();
    handlers.image?.(img('1', 'labeling'));
    handlers.connection?.('reconnecting');
    await tick();
    expect(signals).toHaveLength(4);
    expect(signals.every((s) => s && !s.aborted)).toBe(true);
    stop();
    expect(signals.every((s) => s?.aborted)).toBe(true);
    expect(vi.getTimerCount()).toBe(0);
  });

  it('flushes pending SSE image updates on drop() and clears timers after overlapping failed resyncs', async () => {
    const { live, stop } = mount();
    page.resolve({ total: 2, images: [img('1'), img('2')] });
    await tick(20);
    handlers.image?.(img('1', 'labeled'));
    live.drop('2');
    expect(live.images.map((i) => `${i.id} ${i.status}`)).toEqual(['1 labeled']);
    const [d1, d2] = [deferred<LabelImagePage>(), deferred<LabelImagePage>()];
    let n = 0;
    hub.api.labelImages = () => (n++ === 0 ? d1.promise : d2.promise);
    handlers.reload?.({});
    handlers.reload?.({});
    d1.promise.catch(() => {});
    d2.promise.catch(() => {});
    hub.api.labelJob = () => Promise.reject(new Error('flaky'));
    handlers.reload?.({});
    handlers.reload?.({});
    await tick();
    stop();
    expect(vi.getTimerCount()).toBe(0);
  });
});

describe('LiveLabelJob with the mock', () => {
  afterEach(teardownApi);

  it('follows a running job as the agent labels its images', async () => {
    saveHub();
    vi.useFakeTimers({ now: Date.parse('2026-11-09T12:00:00Z') });
    hub.api = new MockApi('normal', 0);
    hub.mode = 'mock';
    let live!: LiveLabelJob;
    root(() => { live = new LiveLabelJob(() => 'lb_3f9a'); });
    flushSync();
    await tick(100);
    expect(live.images).toHaveLength(96);
    const done = live.job!.run!.done + live.job!.run!.failed;
    await tick(3 * BATCH_MS);
    expect(live.job!.run!.done + live.job!.run!.failed).toBe(done + 12);
    expect(live.images.filter((i) => i.status === 'labeled' || i.status === 'failed')).toHaveLength(done + 12);
    expect(live.images.filter((i) => i.status === 'labeling')).toHaveLength(12);
    expect(live.logs.some((l) => l.message.startsWith('call '))).toBe(true);
  });
});
