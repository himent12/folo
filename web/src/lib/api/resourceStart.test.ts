// @vitest-environment happy-dom
// Resource `startFrom` lending semantics (#309): reuses fresh or in-flight sibling reads, falls back on failure/stall/epoch change.
import { flush as flushSync } from 'fw';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { hub } from './index';
import { Resource, START_FRESH, type ResourceOptions } from './resource';
import { root, saveHub, teardownApi, tick } from './testHelpers.testing';

interface Call<T> { resolve: (v: T) => void; reject: (e: unknown) => void; signal: AbortSignal; }
function reads<T>() {
  const calls: Call<T>[] = [];
  const fetcher = (signal: AbortSignal) => new Promise<T>((resolve, reject) => void calls.push({ resolve, reject, signal }));
  return { calls, fetcher };
}
function mountRes<T>(fetcher: (s: AbortSignal) => Promise<T>, opts?: ResourceOptions<T>) {
  let r!: Resource<T>;
  const stop = root(() => (r = new Resource(fetcher, opts)));
  flushSync();
  return { r, stop };
}

describe('Resource startFrom', () => {
  beforeEach(() => { saveHub(); vi.useFakeTimers(); hub.mode = 'mock'; });
  afterEach(teardownApi);

  it('waits on the read the other is loading, and gets a copy of its own', async () => {
    const [lead, own] = [reads<{ n: number[] }>(), reads<{ n: number[] }>()];
    const { r: a } = mountRes(lead.fetcher);
    const { r: b } = mountRes(own.fetcher, { startFrom: () => a });
    expect([own.calls.length, b.loading]).toEqual([0, true]);
    lead.calls[0]!.resolve({ n: [1] });
    await tick();
    expect(b.data).toEqual({ n: [1] });
    expect(b.data).not.toBe(a.data);
    expect([b.loading, own.calls.length]).toEqual([false, 0]);
  });

  it('takes an answer that has just arrived, with its time; an older one is asked for again', async () => {
    const lead = reads<number>();
    const { r: a } = mountRes(lead.fetcher);
    lead.calls[0]!.resolve(1);
    await tick();
    const at = a.updated;
    await tick(START_FRESH - 1);
    const fresh = reads<number>();
    const { r: b } = mountRes(fresh.fetcher, { startFrom: () => a });
    expect([fresh.calls.length, b.data, b.updated, b.loading]).toEqual([0, 1, at, false]);
    await tick(1);
    const old = reads<number>();
    const { r: c } = mountRes(old.fetcher, { startFrom: () => a });
    expect([old.calls.length, c.data]).toEqual([1, undefined]);
  });

  it('asks for itself when the read it waits on fails, and reports its own outcome', async () => {
    const [lead, own] = [reads<number>(), reads<number>()];
    const { r: a } = mountRes(lead.fetcher);
    const { r: b } = mountRes(own.fetcher, { startFrom: () => a });
    expect(own.calls).toHaveLength(0);
    lead.calls[0]!.reject(new Error('the shell read failed'));
    await tick();
    expect([(a.error as Error).message, own.calls.length, b.error, b.loading]).toEqual(['the shell read failed', 1, undefined, true]);
    own.calls[0]!.reject(new Error('its own'));
    await tick();
    expect((b.error as Error).message).toBe('its own');
  });

  it('asks nothing once it is gone, when the read it waited on fails', async () => {
    const [lead, own] = [reads<number>(), reads<number>()];
    const { r: a } = mountRes(lead.fetcher);
    const { stop } = mountRes(own.fetcher, { startFrom: () => a });
    stop();
    lead.calls[0]!.reject(new Error('failed'));
    await tick();
    expect(own.calls).toHaveLength(0);
  });

  it('stops lending a read once it is gone, while the read it waited on is still out', async () => {
    const [lead, waiting, own] = [reads<number>(), reads<number>(), reads<number>()];
    const { r: a } = mountRes(lead.fetcher);
    const { r: b, stop: stopB } = mountRes(waiting.fetcher, { startFrom: () => a });
    expect(waiting.calls).toHaveLength(0);
    stopB();
    await tick();
    expect(waiting.calls).toHaveLength(0);
    mountRes(own.fetcher, { startFrom: () => b });
    expect(own.calls).toHaveLength(1);
  });

  it('stops waiting on a stalled read at its first poll, and a late answer changes nothing', async () => {
    const [lead, own] = [reads<number>(), reads<number>()];
    const { r: a } = mountRes(lead.fetcher);
    const { r: b } = mountRes(own.fetcher, { poll: 100, startFrom: () => a });
    await tick(99);
    expect(own.calls).toHaveLength(0);
    await tick(1);
    expect(own.calls).toHaveLength(1);
    await tick(300);
    expect(own.calls).toHaveLength(1);
    own.calls[0]!.resolve(2);
    await tick();
    expect(b.data).toBe(2);
    lead.calls[0]!.resolve(1);
    await tick();
    expect(b.data).toBe(2);
  });

  it('does not take data whose refresh failed, or wait on a quiet refresh', async () => {
    const lead = reads<number>();
    const { r: a } = mountRes(lead.fetcher);
    lead.calls[0]!.resolve(1);
    await tick();
    const whileFresh = reads<number>();
    const { r: fresh, stop: stopFresh } = mountRes(whileFresh.fetcher, { startFrom: () => a });
    expect([whileFresh.calls.length, fresh.data]).toEqual([0, 1]);
    stopFresh();
    void a.refresh();
    lead.calls[1]!.reject(new Error('offline'));
    await tick();
    expect(a.stale).toBeInstanceOf(Error);
    const afterFailure = reads<number>();
    mountRes(afterFailure.fetcher, { startFrom: () => a });
    expect(afterFailure.calls).toHaveLength(1);
    void a.refresh();
    lead.calls[2]!.resolve(2);
    await tick();
    await tick(START_FRESH);
    void a.refresh();
    const duringRefresh = reads<number>();
    mountRes(duringRefresh.fetcher, { startFrom: () => a });
    expect(duringRefresh.calls).toHaveLength(1);
  });

  it('starts from nothing of another server, and only its first fetch follows', async () => {
    const [lead, own] = [reads<number>(), reads<number>()];
    const { r: a, stop: stopA } = mountRes(lead.fetcher);
    lead.calls[0]!.resolve(1);
    await tick();
    const { r: b, stop: stopB } = mountRes(own.fetcher, { startFrom: () => a });
    expect(b.data).toBe(1);
    hub.epoch++;
    flushSync();
    expect([lead.calls.length, own.calls.length, b.data]).toEqual([2, 1, undefined]);
    stopB();
    lead.calls[1]!.resolve(2);
    await tick();
    expect(a.data).toBe(2);
    stopA();
    hub.epoch++;
    const next = reads<number>();
    const { r: c } = mountRes(next.fetcher, { startFrom: () => a });
    expect([next.calls.length, c.data]).toEqual([1, undefined]);
  });
});
