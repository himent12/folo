// @vitest-environment happy-dom
// Resource polling/lending (`startFrom`), request/timer sharing (`shareApi`, `pollTogether`, `reuse`), `followedDatasets`, and `modelsResource`.
import { flush, signal } from 'fw';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { watched } from '$lib/shell/runList';
import type { ListedDataset } from '../../routes/datasets/problem';
import type { Api } from './client';
import { followedDatasets } from './datasetReads';
import { hub } from './index';
import { modelsKey, modelsResource } from './models';
import { Resource, START_FRESH, type ResourceOptions } from './resource';
import { pollTogether, reuse, shareApi, together, unshare } from './share';
import { deferred, onStateTeardown, root, saveHub, teardownApi, tick } from './testHelpers.testing';
import type { Model, Run } from './types';

afterEach(teardownApi);

interface Call<T> { resolve: (v: T) => void; reject: (e: unknown) => void; signal: AbortSignal; }
const reads = <T>() => {
  const calls: Call<T>[] = [];
  return { calls, fetcher: (signal: AbortSignal) => new Promise<T>((resolve, reject) => void calls.push({ resolve, reject, signal })) };
};
function mountRes<T>(fetcher: (s: AbortSignal) => Promise<T>, opts?: ResourceOptions<T>) {
  let r!: Resource<T>;
  const stop = root(() => (r = new Resource(fetcher, opts)));
  flush();
  return { r, stop };
}

describe('Resource', () => {
  beforeEach(() => { saveHub(); vi.useFakeTimers(); hub.mode = 'mock'; });

  it('polls without aborting slow refreshes, keeps error without loading flash, pauses while connecting, and aborts on destroy', async () => {
    const c1 = reads<number>();
    const { r: r1 } = mountRes(c1.fetcher, { poll: 100 });
    c1.calls[0]!.resolve(1);
    await tick();
    expect(r1.data).toBe(1);
    await tick(100);
    expect(c1.calls).toHaveLength(2);
    await tick(500);
    expect(c1.calls).toHaveLength(2);
    c1.calls[1]!.resolve(2);
    await tick();
    expect(r1.data).toBe(2);

    const c2 = reads<number>();
    const { r: r2 } = mountRes(c2.fetcher, { poll: 100 });
    c2.calls[0]!.reject(new Error('offline'));
    await tick();
    expect(r2.error).toBeInstanceOf(Error);
    await tick(100);
    expect([c2.calls.length, r2.error instanceof Error, r2.loading]).toEqual([2, true, false]);
    c2.calls[1]!.reject(new Error('still offline'));
    await tick();
    expect((r2.error as Error).message).toBe('still offline');
    void r2.refresh();
    expect(r2.loading).toBe(true);

    let calls = 0;
    let lastSignal: AbortSignal | undefined;
    const { r: r3, stop } = mountRes((signal) => ((lastSignal = signal), Promise.resolve(++calls)), { poll: 100 });
    await tick();
    expect(r3.data).toBe(1);
    hub.mode = 'connecting';
    flush();
    await tick(500);
    expect(calls).toBe(1);
    hub.mode = 'mock';
    stop();
    expect(lastSignal?.aborted).toBe(true);
  });

  it('drops prior server data on epoch change, ignores post-cleanup results/calls, and handles sync throws safely', async () => {
    let fail = false;
    const { r } = mountRes(() => (fail ? Promise.reject(new Error('HTTP 500')) : Promise.resolve('server A')));
    await tick();
    expect(r.data).toBe('server A');
    fail = true;
    hub.epoch++;
    flush();
    expect([r.data, r.updated, r.loading]).toEqual([undefined, null, true]);
    await tick();
    expect([r.data, (r.error as Error).message]).toEqual([undefined, 'HTTP 500']);

    const d = deferred<number>();
    const { r: r2, stop: stop2 } = mountRes(() => d.promise);
    stop2();
    d.resolve(5);
    await tick();
    expect(r2.data).toBeUndefined();

    let n = 0;
    const { r: r3, stop: stop3 } = mountRes(() => Promise.resolve(++n));
    await tick();
    expect([n, r3.data]).toEqual([1, 1]);
    stop3();
    await r3.refresh();
    await r3.invalidate();
    expect([n, r3.data, r3.refreshing]).toEqual([1, 1, false]);

    let syncFail = true;
    let r4!: Resource<string>;
    root(() => { r4 = new Resource(() => { if (syncFail) throw new Error('sync boom'); return Promise.resolve('ok'); }); });
    expect(() => flush()).not.toThrow();
    await tick();
    expect([(r4.error as Error)?.message, r4.loading]).toEqual(['sync boom', false]);
    syncFail = false;
    await r4.refresh();
    expect([r4.error, r4.data]).toEqual([undefined, 'ok']);

    const id = signal('a');
    const seen: { id: string; signal: AbortSignal }[] = [];
    const { r: r5 } = mountRes((sig) => {
      const cur = id.get();
      seen.push({ id: cur, signal: sig });
      return Promise.resolve(`v:${cur}`);
    });
    await tick();
    expect([r5.data, seen.map((x) => x.id)]).toEqual(['v:a', ['a']]);
    id.set('b');
    flush();
    expect(seen[0]!.signal.aborted).toBe(true);
    await tick();
    expect([r5.data, seen.map((x) => x.id)]).toEqual(['v:b', ['a', 'b']]);
  });

  it('disposes synchronously before first flush and swallows rejections if fetcher disposes mid-refresh', async () => {
    let calls = 0;
    let r!: Resource<number>;
    const stop = root(() => { r = new Resource(() => (calls++, Promise.resolve(1))); });
    stop();
    await r.refresh();
    await r.invalidate();
    expect(calls).toBe(0);

    const unhandled: unknown[] = [];
    const onUnhandled = (reason: unknown) => unhandled.push(reason);
    process.on('unhandledRejection', onUnhandled);
    try {
      let disposeNow!: () => void;
      let throwOnSecond = false;
      let r2!: Resource<number>;
      disposeNow = root(() => {
        r2 = new Resource(() => {
          if (throwOnSecond) { disposeNow(); throw new Error('disposed mid-refresh'); }
          return Promise.resolve(7);
        });
      });
      flush();
      await tick();
      expect(r2.data).toBe(7);
      throwOnSecond = true;
      await r2.refresh();
      await tick();
      expect(unhandled).toEqual([]);
    } finally {
      process.off('unhandledRejection', onUnhandled);
    }
  });

  it('handles hub connecting/connectError transitions, refresh() delegation, and startFrom error clearing', async () => {
    const refused = new Error('token required');
    let connErr: Error | null = refused;
    vi.spyOn(hub, 'connectError', 'get').mockImplementation(() => connErr as never);
    const connectSpy = vi.spyOn(hub, 'connect').mockResolvedValue(undefined);

    const { r } = mountRes(() => Promise.resolve('server A'));
    await tick();
    expect(r.data).toBe('server A');
    hub.mode = 'connecting';
    flush();
    expect(r.data).toBe('server A');
    await r.refresh();
    expect(connectSpy).not.toHaveBeenCalled();

    hub.epoch++;
    flush();
    expect([r.data, r.loading, r.error]).toEqual([undefined, false, refused]);
    await r.refresh();
    expect(connectSpy).toHaveBeenCalledTimes(1);

    connErr = null;
    hub.epoch++;
    flush();
    expect([r.data, r.loading, r.refreshing]).toEqual([undefined, true, false]);
    await r.refresh();
    expect(connectSpy).toHaveBeenCalledTimes(1);

    hub.mode = 'mock';
    const pending = deferred<string>();
    let sourceCalls = 0;
    const { r: source } = mountRes(() => (++sourceCalls <= 2 ? Promise.resolve('live data') : pending.promise));
    await tick();
    expect(source.data).toBe('live data');

    let cachedFetches = 0;
    let cachedFollower!: Resource<string>;
    root(() => { cachedFollower = new Resource(() => (cachedFetches++, Promise.resolve('fallback')), { startFrom: () => source }); });
    cachedFollower.error = refused;
    cachedFollower.stale = refused;
    cachedFollower.refreshing = true;
    flush();
    expect([cachedFetches, cachedFollower.data, cachedFollower.error, cachedFollower.stale, cachedFollower.loading, cachedFollower.refreshing]).toEqual([0, 'live data', undefined, undefined, false, false]);

    connErr = refused;
    hub.mode = 'connecting';
    const { r: reconnectFollower } = mountRes(() => Promise.resolve('fallback'), { startFrom: () => source });
    expect([reconnectFollower.error, reconnectFollower.loading]).toEqual([refused, false]);

    connErr = null;
    hub.mode = 'mock';
    flush();
    await tick();
    expect([reconnectFollower.data, reconnectFollower.error, reconnectFollower.loading]).toEqual(['live data', undefined, false]);

    void source.refresh();
    expect(source.refreshing).toBe(true);
    hub.mode = 'connecting';
    hub.epoch++;
    flush();
    expect([source.data, source.refreshing]).toEqual([undefined, false]);
  });
});

describe('Resource startFrom lending', () => {
  beforeEach(() => { saveHub(); vi.useFakeTimers(); hub.mode = 'mock'; });

  it('clones in-flight/fresh sibling reads, expires after START_FRESH, and falls back on failure/dispose/stall', async () => {
    const [lead, own] = [reads<{ n: number[] }>(), reads<{ n: number[] }>()];
    const { r: a } = mountRes(lead.fetcher);
    const { r: b } = mountRes(own.fetcher, { startFrom: () => a });
    expect([own.calls.length, b.loading]).toEqual([0, true]);
    lead.calls[0]!.resolve({ n: [1] });
    await tick();
    expect(b.data).toEqual({ n: [1] });
    expect(b.data).not.toBe(a.data);
    expect([b.loading, own.calls.length]).toEqual([false, 0]);

    const at = a.updated;
    await tick(START_FRESH - 1);
    const fresh = reads<{ n: number[] }>();
    const { r: bFresh } = mountRes(fresh.fetcher, { startFrom: () => a });
    expect([fresh.calls.length, bFresh.data, bFresh.updated, bFresh.loading]).toEqual([0, { n: [1] }, at, false]);
    await tick(1);
    const old = reads<{ n: number[] }>();
    const { r: cOld } = mountRes(old.fetcher, { startFrom: () => a });
    expect([old.calls.length, cOld.data]).toEqual([1, undefined]);

    const [l2, o2] = [reads<number>(), reads<number>()];
    const { r: a2 } = mountRes(l2.fetcher);
    const { r: b2 } = mountRes(o2.fetcher, { startFrom: () => a2 });
    const o3 = reads<number>();
    const { stop: stopGone } = mountRes(o3.fetcher, { startFrom: () => a2 });
    stopGone();
    l2.calls[0]!.reject(new Error('the shell read failed'));
    await tick();
    expect([(a2.error as Error).message, o2.calls.length, b2.error, b2.loading, o3.calls.length]).toEqual(['the shell read failed', 1, undefined, true, 0]);
    o2.calls[0]!.reject(new Error('its own'));
    await tick();
    expect((b2.error as Error).message).toBe('its own');

    const [l3, w3, o4] = [reads<number>(), reads<number>(), reads<number>()];
    const { r: a3 } = mountRes(l3.fetcher);
    const { r: b3, stop: stopB3 } = mountRes(w3.fetcher, { startFrom: () => a3 });
    stopB3();
    await tick();
    expect(w3.calls).toHaveLength(0);
    mountRes(o4.fetcher, { startFrom: () => b3 });
    expect(o4.calls).toHaveLength(1);

    const [l4, o5] = [reads<number>(), reads<number>()];
    const { r: a4 } = mountRes(l4.fetcher);
    const { r: b4 } = mountRes(o5.fetcher, { poll: 100, startFrom: () => a4 });
    await tick(99);
    expect(o5.calls).toHaveLength(0);
    await tick(1);
    expect(o5.calls).toHaveLength(1);
    await tick(300);
    expect(o5.calls).toHaveLength(1);
    o5.calls[0]!.resolve(2);
    await tick();
    expect(b4.data).toBe(2);
    l4.calls[0]!.resolve(1);
    await tick();
    expect(b4.data).toBe(2);
  });

  it('skips stale/quiet-refresh leaders and ignores leaders from prior server epochs', async () => {
    const lead = reads<number>();
    const { r: a } = mountRes(lead.fetcher);
    lead.calls[0]!.resolve(1);
    await tick();
    void a.refresh();
    lead.calls[1]!.reject(new Error('offline'));
    await tick();
    expect(a.stale).toBeInstanceOf(Error);
    const afterFail = reads<number>();
    mountRes(afterFail.fetcher, { startFrom: () => a });
    expect(afterFail.calls).toHaveLength(1);

    void a.refresh();
    lead.calls[2]!.resolve(2);
    await tick();
    await tick(START_FRESH);
    void a.refresh();
    const duringRefresh = reads<number>();
    mountRes(duringRefresh.fetcher, { startFrom: () => a });
    expect(duringRefresh.calls).toHaveLength(1);

    const [l2, o2] = [reads<number>(), reads<number>()];
    const { r: a2, stop: stopA2 } = mountRes(l2.fetcher);
    l2.calls[0]!.resolve(1);
    await tick();
    const { r: b2, stop: stopB2 } = mountRes(o2.fetcher, { startFrom: () => a2 });
    expect(b2.data).toBe(1);
    hub.epoch++;
    flush();
    expect([l2.calls.length, o2.calls.length, b2.data]).toEqual([2, 1, undefined]);
    stopB2();
    l2.calls[1]!.resolve(2);
    await tick();
    expect(a2.data).toBe(2);
    stopA2();
    hub.epoch++;
    const next = reads<number>();
    const { r: c2 } = mountRes(next.fetcher, { startFrom: () => a2 });
    expect([next.calls.length, c2.data]).toEqual([1, undefined]);
  });
});

describe('shareApi, pollTogether, and reuse', () => {
  beforeEach(() => { saveHub(); vi.useFakeTimers(); hub.mode = 'mock'; });

  function counting() {
    const calls: string[] = [];
    const api = {
      mock: false,
      runs: (signal?: AbortSignal) => {
        calls.push('runs');
        return new Promise((resolve, reject) => {
          const t = setTimeout(() => resolve([{ id: 'a', n: calls.length }]), 10);
          signal?.addEventListener('abort', () => (clearTimeout(t), reject(new DOMException('aborted', 'AbortError'))));
        });
      },
      run: (id: string) => (calls.push(`run ${id}`), Promise.resolve({ id })),
      stopRun: (id: string) => (calls.push(`stop ${id}`), Promise.resolve({ id })),
    };
    return { api: api as unknown as Api, calls };
  }

  it('deduplicates same-turn reads, isolates clones, preserves spies/unwrapping, and handles aborts', async () => {
    const { api, calls } = counting();
    const s = shareApi(api);
    expect(shareApi(api)).toBe(s);
    expect(unshare(s)).toBe(api);

    const [a, b, c] = [together(() => s.runs()).value, together(() => s.runs()).value, together(() => s.run('x')).value];
    expect(calls).toEqual(['runs', 'run x']);
    await tick(10);
    const [ra, rb] = (await Promise.all([a, b, c])) as unknown as [unknown[], unknown[]];
    expect(ra).toEqual(rb);
    expect(ra).not.toBe(rb);
    expect(together(() => (void s.run('r1'), 1)).key).toBe('run("r1")');

    const c2 = counting();
    const s2 = shareApi(c2.api);
    void together(() => s2.runs()).value.catch(() => {});
    await Promise.resolve();
    void together(() => s2.runs()).value.catch(() => {});
    void s2.runs();
    void together(() => s2.stopRun('x')).value;
    void together(() => s2.stopRun('x')).value;
    expect(c2.calls).toEqual(['runs', 'runs', 'runs', 'stop x', 'stop x']);

    const spied = shareApi({ runs: vi.fn(async () => []) } as unknown as Api);
    void spied.runs();
    expect(vi.mocked(spied.runs).mock.calls.length).toBe(1);
  });

  it('aborts shared requests only when all callers abort and evicts same-turn aborted reads (#309)', async () => {
    const c3 = counting();
    const s3 = shareApi(c3.api);
    const [one, two] = [new AbortController(), new AbortController()];
    const p1 = together(() => s3.runs(one.signal)).value;
    const p2 = together(() => s3.runs(two.signal)).value;
    one.abort();
    await expect(p1).rejects.toThrow('aborted');
    await tick(10);
    await expect(p2).resolves.toEqual([{ id: 'a', n: 1 }]);

    const c4 = counting();
    const s4 = shareApi(c4.api);
    const [first, second, already] = [new AbortController(), new AbortController(), new AbortController()];
    const pa = together(() => s4.runs(first.signal)).value;
    first.abort();
    const pb = together(() => s4.runs(second.signal)).value;
    expect(c4.calls).toEqual(['runs', 'runs']);
    await expect(pa).rejects.toThrow('aborted');
    await tick(10);
    await expect(pb).resolves.toEqual([{ id: 'a', n: 2 }]);
    already.abort();
    await expect(together(() => s4.runs(already.signal)).value).rejects.toThrow('aborted');
    expect(c4.calls).toEqual(['runs', 'runs']);
  });

  it('shares Resource polls and preserves equal references via reuse()', async () => {
    const { api, calls } = counting();
    hub.api = api;
    let a!: Resource<Run[]>;
    let b!: Resource<Run[]>;
    const stop = root(() => { a = new Resource((s) => hub.api.runs(s), { poll: 100 }); b = new Resource((s) => hub.api.runs(s), { poll: 100 }); });
    flush();
    expect(calls).toEqual(['runs']);
    await tick(10);
    expect(a.data).toEqual(b.data);
    await tick(100);
    expect(calls).toEqual(['runs', 'runs']);
    stop();
    await tick(1000);
    expect(calls).toHaveLength(2);

    let n = 0;
    const { r } = mountRes(() => Promise.resolve([{ id: 'a', v: 1 }, { id: 'b', v: n++ < 2 ? 1 : 2 }]));
    await tick();
    const first = r.data!;
    await r.refresh();
    expect(r.data).toBe(first);
    await r.refresh();
    expect(r.data).not.toBe(first);
    expect(r.data![0]).toBe(first[0]);
    expect(r.data![1]).toEqual({ id: 'b', v: 2 });

    const prevDate = { a: [1, 2, { x: 1 }], b: { c: 'd' }, when: new Date(0) };
    expect(reuse(prevDate, structuredClone(prevDate))).not.toBe(prevDate);
    const p2 = { a: [1, 2, { x: 1 }], b: { c: 'd' } };
    expect(reuse(p2, structuredClone(p2))).toBe(p2);
    const next = reuse(p2, { a: [1, 2, { x: 2 }], b: { c: 'd' } });
    expect(next).not.toBe(p2);
    expect(next.b).toBe(p2.b);
    expect(next.a[2]).toEqual({ x: 2 });
    expect(reuse(p2, { a: [1, 2, { x: 1 }] } as typeof p2)).not.toBe(p2);
    expect(reuse(p2, { ...structuredClone(p2), e: 1 } as typeof p2)).not.toBe(p2);
  });

  it('pollTogether shares one interval, avoids dead same-turn groups, and reads Date.now() once on arm', async () => {
    const [a, b, c] = [vi.fn(), vi.fn(), vi.fn()];
    const stopA = pollTogether(50, a);
    const stopB = pollTogether(50, b);
    expect(vi.getTimerCount()).toBe(1);
    vi.advanceTimersByTime(100);
    expect([a.mock.calls.length, b.mock.calls.length]).toEqual([2, 2]);
    stopA();
    vi.advanceTimersByTime(50);
    expect([a.mock.calls.length, b.mock.calls.length]).toEqual([2, 3]);
    stopB();
    expect(vi.getTimerCount()).toBe(0);
    await Promise.resolve();
    const stopC = pollTogether(50, c);
    vi.advanceTimersByTime(49);
    expect(c).not.toHaveBeenCalled();
    vi.advanceTimersByTime(1);
    expect(c).toHaveBeenCalledOnce();
    stopC();

    const [d, e] = [vi.fn(), vi.fn()];
    const stopD = pollTogether(50, d);
    stopD();
    const stopE = pollTogether(50, e);
    expect(vi.getTimerCount()).toBe(1);
    vi.advanceTimersByTime(100);
    expect([d.mock.calls.length, e.mock.calls.length]).toEqual([0, 2]);
    stopE();
    expect(vi.getTimerCount()).toBe(0);

    vi.useRealTimers();
    vi.useFakeTimers({ toFake: ['setInterval', 'clearInterval'] });
    let tickNow = 1_000;
    const nowSpy = vi.spyOn(Date, 'now').mockImplementation(() => tickNow++);
    const f = vi.fn();
    const stopF = pollTogether(30_000, f);
    expect(nowSpy).toHaveBeenCalledTimes(1);
    vi.advanceTimersByTime(30_000);
    expect(f).toHaveBeenCalledTimes(1);
    stopF();
  });
});

describe('followedDatasets and modelsResource', () => {
  it('followedDatasets retries failed re-reads on poll, skips stale list answers, and re-reads once on additions', async () => {
    saveHub();
    vi.useFakeTimers();
    hub.mode = 'mock';
    const s = {
      ids: ['a', 'b'], fail: false, lists: 0, stats: 0,
      datasets: () => {
        s.lists++;
        const [ids, fail] = [[...s.ids], s.fail];
        return new Promise((ok, no) => setTimeout(() => (fail ? no(new Error('offline')) : ok(ids.map((id) => ({ id, name: id })))), 10));
      },
      dataset: (id: string) => (s.stats++, new Promise((ok) => setTimeout(() => ok({ id, name: id, splits: { train: 1, val: 0, test: 0 } }), 10))),
    };
    hub.api = s as never;
    const ids = (r: Resource<ListedDataset[]>) => r.data?.map((d) => d.id);
    const follow = async () => {
      let r!: Resource<ListedDataset[]>;
      const stop = root(() => (r = followedDatasets(1000)));
      flush();
      await tick(50);
      expect(ids(r)).toEqual(['a', 'b']);
      return { r, stop };
    };

    const { r: r1, stop: s1 } = await follow();
    s.ids = ['a'];
    await tick(955);
    s.fail = true;
    const before = s.lists;
    await tick(3000);
    expect(s.lists - before).toBeLessThanOrEqual(4);
    expect(ids(r1)).toEqual(['a', 'b']);
    s.fail = false;
    await tick(1100);
    expect(ids(r1)).toEqual(['a']);
    s1();

    s.ids = ['a', 'b'];
    const { r: r2, stop: s2 } = await follow();
    s.ids = ['a'];
    const done = r2.refresh();
    await tick(30);
    await done;
    flush();
    expect(ids(r2)).toEqual(['a']);
    const statsBefore = s.stats;
    await tick(2000);
    expect(s.stats).toBe(statsBefore);
    s2();

    s.ids = ['a', 'b'];
    const { r: r3 } = await follow();
    const st3 = s.stats;
    s.ids = ['a', 'b', 'c'];
    await tick(1100);
    expect([ids(r3), s.stats - st3]).toEqual([['a', 'b', 'c'], 3]);
    await tick(3000);
    expect(s.stats - st3).toBe(3);
  });

  it('modelsKey & modelsResource refresh when a run ends, is deleted, or the tab returns', async () => {
    const run = (id: string, status: Run['status'], model_id: string | null = null) => ({ id, status, model_id }) as Run;
    const model = (id: string) => ({ id, name: id }) as Model;
    const before = modelsKey([run('a', 'completed', 'm_a'), run('b', 'running')]);
    expect(modelsKey([run('b', 'running'), run('a', 'completed', 'm_a')])).toBe(before);
    expect(modelsKey([run('a', 'completed', 'm_a'), run('b', 'stopping')])).toBe(before);
    expect(modelsKey([run('a', 'completed', 'm_a'), run('b', 'completed', 'm_b')])).not.toBe(before);
    expect(modelsKey([run('b', 'running')])).not.toBe(before);

    saveHub();
    const prevRuns = watched.runs;
    onStateTeardown(() => { watched.runs = prevRuns; });
    const lists = [[model('m_a')], [model('m_a'), model('m_b')], [model('m_b')]];
    let i = 0;
    hub.api = { mock: true, models: async () => lists[Math.min(i++, lists.length - 1)]! } as unknown as Api;
    hub.mode = 'mock';
    watched.runs = undefined;

    let r!: ReturnType<typeof modelsResource>;
    root(() => { r = modelsResource(); });
    flush();
    await vi.waitFor(() => expect(r.data?.map((m) => m.id)).toEqual(['m_a']));
    watched.runs = [run('a', 'completed', 'm_a'), run('b', 'running')];
    flush();
    await Promise.resolve();
    expect(r.data?.map((m) => m.id)).toEqual(['m_a']);
    watched.runs = [run('a', 'completed', 'm_a'), run('b', 'completed', 'm_b')];
    flush();
    await vi.waitFor(() => expect(r.data?.map((m) => m.id)).toEqual(['m_a', 'm_b']));
    document.dispatchEvent(new Event('visibilitychange'));
    flush();
    await vi.waitFor(() => expect(r.data?.map((m) => m.id)).toEqual(['m_b']));
    expect(r.loading).toBe(false);
  });
});
