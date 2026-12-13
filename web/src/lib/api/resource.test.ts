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

  it('polls without aborting slow refreshes, keeps error without loading flash, pauses while connecting, and resets on epoch/dep change', async () => {
    const c1 = reads<number>(), { r: r1 } = mountRes(c1.fetcher, { poll: 100 });
    c1.calls[0]!.resolve(1); await tick(); expect(r1.data).toBe(1);
    await tick(100); await tick(500); expect(c1.calls).toHaveLength(2);
    c1.calls[1]!.resolve(2); await tick(); expect(r1.data).toBe(2);

    const c2 = reads<number>(), { r: r2 } = mountRes(c2.fetcher, { poll: 100 });
    c2.calls[0]!.reject(new Error('offline')); await tick();
    await tick(100); expect([c2.calls.length, r2.error instanceof Error, r2.loading]).toEqual([2, true, false]);
    void r2.refresh(); expect(r2.loading).toBe(true);

    let fail = false;
    const { r: r3, stop: s3 } = mountRes(() => (fail ? Promise.reject(new Error('HTTP 500')) : Promise.resolve('server A')), { poll: 100 });
    await tick(); expect(r3.data).toBe('server A');
    hub.mode = 'connecting'; flush(); await tick(500);
    hub.mode = 'mock'; fail = true; hub.epoch++; flush();
    expect([r3.data, r3.updated, r3.loading]).toEqual([undefined, null, true]);
    await tick(); expect((r3.error as Error).message).toBe('HTTP 500');
    s3();

    const id = signal('a'), seen: { id: string; signal: AbortSignal }[] = [];
    const { r: r4, stop: s4 } = mountRes((sig) => (seen.push({ id: id.get(), signal: sig }), Promise.resolve(`v:${id.get()}`)));
    await tick(); id.set('b'); flush();
    expect(seen[0]!.signal.aborted).toBe(true);
    await tick(); expect(r4.data).toBe('v:b');
    s4(); await r4.refresh(); await r4.invalidate(); expect(seen).toHaveLength(2);
  });

  it('handles sync throws, synchronous pre-flush dispose, and connectError transitions', async () => {
    let syncFail = true, r!: Resource<string>;
    root(() => { r = new Resource(() => { if (syncFail) throw new Error('sync boom'); return Promise.resolve('ok'); }); });
    expect(() => flush()).not.toThrow(); await tick();
    expect([(r.error as Error)?.message, r.loading]).toEqual(['sync boom', false]);
    syncFail = false; await r.refresh(); expect([r.error, r.data]).toEqual([undefined, 'ok']);

    let calls = 0, rSync!: Resource<number>;
    const stopSync = root(() => { rSync = new Resource(() => (calls++, Promise.resolve(1))); });
    stopSync(); await rSync.refresh(); await rSync.invalidate(); expect(calls).toBe(0);

    const refused = new Error('token required');
    let connErr: Error | null = refused;
    vi.spyOn(hub, 'connectError', 'get').mockImplementation(() => connErr as never);
    const connectSpy = vi.spyOn(hub, 'connect').mockResolvedValue(undefined);
    const { r: rc } = mountRes(() => Promise.resolve('server A')); await tick();
    hub.mode = 'connecting'; hub.epoch++; flush();
    expect([rc.data, rc.loading, rc.error]).toEqual([undefined, false, refused]);
    await rc.refresh(); expect(connectSpy).toHaveBeenCalledTimes(1);
    connErr = null; hub.mode = 'mock'; flush(); await tick();
    expect([rc.data, rc.error]).toEqual(['server A', undefined]);
  });

  it('startFrom clones in-flight/fresh leaders, expires after START_FRESH, and skips failed/stale/old-epoch leaders', async () => {
    const [lead, own] = [reads<{ n: number[] }>(), reads<{ n: number[] }>()];
    const { r: a } = mountRes(lead.fetcher);
    const { r: b } = mountRes(own.fetcher, { startFrom: () => a });
    expect([own.calls.length, b.loading]).toEqual([0, true]);
    lead.calls[0]!.resolve({ n: [1] }); await tick();
    expect(b.data).toEqual({ n: [1] }); expect(b.data).not.toBe(a.data);

    await tick(START_FRESH - 1);
    const fresh = reads<{ n: number[] }>(), { r: bFresh } = mountRes(fresh.fetcher, { startFrom: () => a });
    expect([fresh.calls.length, bFresh.data, bFresh.loading]).toEqual([0, { n: [1] }, false]);
    await tick(1);
    const old = reads<{ n: number[] }>(); mountRes(old.fetcher, { startFrom: () => a });
    expect(old.calls).toHaveLength(1);

    const [l2, o2] = [reads<number>(), reads<number>()];
    const { r: a2 } = mountRes(l2.fetcher);
    const { r: b2 } = mountRes(o2.fetcher, { startFrom: () => a2 });
    l2.calls[0]!.reject(new Error('lead failed')); await tick();
    expect([o2.calls.length, b2.error, b2.loading]).toEqual([1, undefined, true]);

    void a.refresh(); lead.calls[1]!.reject(new Error('offline')); await tick();
    const afterStale = reads<{ n: number[] }>(); mountRes(afterStale.fetcher, { startFrom: () => a });
    expect(afterStale.calls).toHaveLength(1);

    hub.epoch++; flush();
    expect(b.data).toBeUndefined();
  });
});

describe('shareApi, pollTogether, and reuse', () => {
  beforeEach(() => { saveHub(); vi.useFakeTimers(); hub.mode = 'mock'; });

  function counting() {
    const calls: string[] = [];
    const api = {
      mock: false,
      runs: (signal?: AbortSignal) => (calls.push('runs'), new Promise((resolve, reject) => {
        const t = setTimeout(() => resolve([{ id: 'a', n: calls.length }]), 10);
        signal?.addEventListener('abort', () => (clearTimeout(t), reject(new DOMException('aborted', 'AbortError'))));
      })),
      run: (id: string) => (calls.push(`run ${id}`), Promise.resolve({ id })),
      stopRun: (id: string) => (calls.push(`stop ${id}`), Promise.resolve({ id })),
    };
    return { api: api as unknown as Api, calls };
  }

  it('deduplicates same-turn reads, isolates clones, respects aborts, and shares Resource polls + reuse()', async () => {
    const { api, calls } = counting(), s = shareApi(api);
    expect([shareApi(api), unshare(s)]).toEqual([s, api]);
    const [a, b] = [together(() => s.runs()).value, together(() => s.runs()).value];
    expect(calls).toEqual(['runs']); await tick(10);
    const [ra, rb] = (await Promise.all([a, b])) as unknown as [unknown[], unknown[]];
    expect(ra).toEqual(rb); expect(ra).not.toBe(rb);
    void together(() => s.stopRun('x')).value; void together(() => s.stopRun('x')).value;
    expect(calls.filter((c) => c === 'stop x')).toHaveLength(2);

    const [one, two] = [new AbortController(), new AbortController()];
    const p1 = together(() => s.runs(one.signal)).value, p2 = together(() => s.runs(two.signal)).value;
    one.abort(); await expect(p1).rejects.toThrow('aborted');
    await tick(10); await expect(p2).resolves.toBeTruthy();

    // #309: when the final caller aborts, a new reader in the same turn starts a fresh request.
    const prevCalls = calls.length, solo = new AbortController();
    const pSolo = together(() => s.runs(solo.signal)).value;
    solo.abort();
    const pFresh = together(() => s.runs()).value;
    await expect(pSolo).rejects.toThrow('aborted');
    await tick(10);
    await expect(pFresh).resolves.toBeTruthy();
    expect(calls.length).toBe(prevCalls + 2);

    const c2 = counting(); hub.api = c2.api;
    let raRes!: Resource<Run[]>, rbRes!: Resource<Run[]>;
    const stop = root(() => { raRes = new Resource((sig) => hub.api.runs(sig), { poll: 100 }); rbRes = new Resource((sig) => hub.api.runs(sig), { poll: 100 }); });
    flush(); expect(c2.calls).toEqual(['runs']);
    await tick(10); expect(raRes.data).toEqual(rbRes.data);
    await tick(100); expect(c2.calls).toEqual(['runs', 'runs']);
    stop(); await tick(500); expect(c2.calls).toHaveLength(2);

    const p = { a: [1, 2, { x: 1 }], b: { c: 'd' } };
    expect(reuse(p, structuredClone(p))).toBe(p);
    const next = reuse(p, { a: [1, 2, { x: 2 }], b: { c: 'd' } });
    expect([next !== p, next.b === p.b, next.a[2]]).toEqual([true, true, { x: 2 }]);
    const withDate = { when: new Date(0) };
    expect(reuse(withDate, structuredClone(withDate))).not.toBe(withDate);
  });

  it('pollTogether shares one interval and avoids dead same-turn groups', async () => {
    const [a, b, c] = [vi.fn(), vi.fn(), vi.fn()];
    const stopA = pollTogether(50, a), stopB = pollTogether(50, b);
    expect(vi.getTimerCount()).toBe(1);
    vi.advanceTimersByTime(100); expect([a.mock.calls.length, b.mock.calls.length]).toEqual([2, 2]);
    stopA(); vi.advanceTimersByTime(50); expect([a.mock.calls.length, b.mock.calls.length]).toEqual([2, 3]);
    stopB(); expect(vi.getTimerCount()).toBe(0);
    const stopC = pollTogether(50, c); vi.advanceTimersByTime(50); expect(c).toHaveBeenCalledOnce(); stopC();
  });
});

describe('followedDatasets and modelsResource', () => {
  it('followedDatasets retries failed polls and re-reads stats on additions', async () => {
    saveHub(); vi.useFakeTimers(); hub.mode = 'mock';
    const s = {
      ids: ['a', 'b'], fail: false, stats: 0,
      datasets: () => (s.fail ? Promise.reject(new Error('offline')) : Promise.resolve(s.ids.map((id) => ({ id, name: id })))),
      dataset: (id: string) => (s.stats++, Promise.resolve({ id, name: id, splits: { train: 1, val: 0, test: 0 } })),
    };
    hub.api = s as never;
    let r!: Resource<ListedDataset[]>;
    root(() => (r = followedDatasets(1000))); flush(); await tick(50);
    expect(r.data?.map((d) => d.id)).toEqual(['a', 'b']);
    s.ids = ['a']; s.fail = true; await tick(1100); expect(r.data?.map((d) => d.id)).toEqual(['a', 'b']);
    s.fail = false; await tick(1100); expect(r.data?.map((d) => d.id)).toEqual(['a']);
    const stBefore = s.stats; s.ids = ['a', 'b', 'c']; await tick(1100);
    expect([r.data?.map((d) => d.id), s.stats - stBefore]).toEqual([['a', 'b', 'c'], 3]);
  });

  it('modelsKey & modelsResource refresh when a run ends or the tab returns', async () => {
    const run = (id: string, status: Run['status'], model_id: string | null = null) => ({ id, status, model_id }) as Run;
    const model = (id: string) => ({ id, name: id }) as Model;
    const before = modelsKey([run('a', 'completed', 'm_a'), run('b', 'running')]);
    expect(modelsKey([run('b', 'stopping'), run('a', 'completed', 'm_a')])).toBe(before);
    expect(modelsKey([run('a', 'completed', 'm_a'), run('b', 'completed', 'm_b')])).not.toBe(before);

    saveHub(); const prevRuns = watched.runs; onStateTeardown(() => { watched.runs = prevRuns; });
    const lists = [[model('m_a')], [model('m_a'), model('m_b')], [model('m_b')]]; let i = 0;
    hub.api = { mock: true, models: async () => lists[Math.min(i++, lists.length - 1)]! } as unknown as Api;
    hub.mode = 'mock'; watched.runs = undefined;

    let r!: ReturnType<typeof modelsResource>; root(() => { r = modelsResource(); }); flush();
    await vi.waitFor(() => expect(r.data?.map((m) => m.id)).toEqual(['m_a']));
    watched.runs = [run('a', 'completed', 'm_a'), run('b', 'running')]; flush(); await Promise.resolve();
    watched.runs = [run('a', 'completed', 'm_a'), run('b', 'completed', 'm_b')]; flush();
    await vi.waitFor(() => expect(r.data?.map((m) => m.id)).toEqual(['m_a', 'm_b']));
    document.dispatchEvent(new Event('visibilitychange')); flush();
    await vi.waitFor(() => expect(r.data?.map((m) => m.id)).toEqual(['m_b']));
  });
});
