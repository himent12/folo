// @vitest-environment happy-dom
import { flush as flushSync } from 'fw';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { hub } from './index';
import { Resource } from './resource';
import { deferred, root, saveHub, teardownApi, tick } from './testHelpers.testing';

describe('Resource', () => {
  beforeEach(() => { saveHub(); vi.useFakeTimers(); hub.mode = 'mock'; });
  afterEach(teardownApi);

  it('does not let polls abort a slow refresh', async () => {
    const calls: ReturnType<typeof deferred<number>>[] = [];
    let r!: Resource<number>;
    root(() => { r = new Resource(() => { const d = deferred<number>(); calls.push(d); return d.promise; }, { poll: 100 }); });
    flushSync();
    calls[0]!.resolve(1);
    await tick();
    expect(r.data).toBe(1);
    await tick(100);
    expect(calls).toHaveLength(2);
    await tick(500);
    expect(calls).toHaveLength(2);
    calls[1]!.resolve(2);
    await tick();
    expect(r.data).toBe(2);
  });

  it('keeps a known error on screen through polls (no loading flash, so offline actions stay gated)', async () => {
    const calls: ReturnType<typeof deferred<number>>[] = [];
    let r!: Resource<number>;
    root(() => { r = new Resource(() => { const d = deferred<number>(); calls.push(d); return d.promise; }, { poll: 100 }); });
    flushSync();
    calls[0]!.reject(new Error('offline'));
    await tick();
    expect(r.error).toBeInstanceOf(Error);
    await tick(100);
    expect([calls.length, r.error instanceof Error, r.loading]).toEqual([2, true, false]);
    calls[1]!.reject(new Error('still offline'));
    await tick();
    expect((r.error as Error).message).toBe('still offline');
    void r.refresh();
    expect(r.loading).toBe(true);
  });

  it('does not poll while the hub reconnects, and aborts on destroy', async () => {
    let calls = 0;
    let lastSignal: AbortSignal | undefined;
    let r!: Resource<number>;
    const stop = root(() => { r = new Resource((signal) => ((lastSignal = signal), Promise.resolve(++calls)), { poll: 100 }); });
    flushSync();
    await tick();
    expect(r.data).toBe(1);
    hub.mode = 'connecting';
    flushSync();
    await tick(500);
    expect(calls).toBe(1);
    hub.mode = 'mock';
    stop();
    expect(lastSignal?.aborted).toBe(true);
  });

  it("drops the last server's data on a reconnect: the new one's failure shows, not that data (review R4)", async () => {
    let fail = false;
    let r!: Resource<string>;
    root(() => { r = new Resource(() => (fail ? Promise.reject(new Error('HTTP 500')) : Promise.resolve('server A'))); });
    flushSync();
    await tick();
    expect(r.data).toBe('server A');
    fail = true;
    hub.epoch++;
    flushSync();
    expect([r.data, r.updated, r.loading]).toEqual([undefined, null, true]);
    await tick();
    expect([r.data, (r.error as Error).message]).toEqual([undefined, 'HTTP 500']);
  });

  it('ignores results that arrive after cleanup', async () => {
    const d = deferred<number>();
    let r!: Resource<number>;
    const stop = root(() => { r = new Resource(() => d.promise); });
    flushSync();
    stop();
    d.resolve(5);
    await tick();
    expect(r.data).toBeUndefined();
  });

  it('ignores refresh() and invalidate() calls after cleanup without issuing leaked requests', async () => {
    let calls = 0;
    let r!: Resource<number>;
    const stop = root(() => { r = new Resource(() => Promise.resolve(++calls)); });
    flushSync();
    await tick();
    expect([calls, r.data]).toEqual([1, 1]);
    stop();
    await r.refresh();
    await r.invalidate();
    expect([calls, r.data, r.refreshing]).toEqual([1, 1, false]);
  });

  it('turns synchronous fetcher throws into error state without crashing reactive effects', async () => {
    let fail = true;
    let r!: Resource<string>;
    root(() => { r = new Resource(() => { if (fail) throw new Error('sync boom'); return Promise.resolve('ok'); }); });
    expect(() => flushSync()).not.toThrow();
    await tick();
    expect([(r.error as Error)?.message, r.loading]).toEqual(['sync boom', false]);
    fail = false;
    await r.refresh();
    expect([r.error, r.data]).toEqual([undefined, 'ok']);
  });

  it('marks disposed synchronously before first flush and consumes rejections if a refresh fetcher disposes and throws', async () => {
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
      flushSync();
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

  it('clears previous server data on epoch change while connecting, surfaces connectError, and delegates refresh() to hub.connect()', async () => {
    let r!: Resource<string>;
    root(() => { r = new Resource(() => Promise.resolve('server A')); });
    flushSync();
    await tick();
    expect(r.data).toBe('server A');
    const refused = new Error('token required');
    vi.spyOn(hub, 'connectError', 'get').mockReturnValue(refused as never);
    const connectSpy = vi.spyOn(hub, 'connect').mockResolvedValue(undefined);
    hub.mode = 'connecting';
    hub.epoch++;
    flushSync();
    expect([r.data, r.loading, r.error]).toEqual([undefined, false, refused]);
    await r.refresh();
    expect(connectSpy).toHaveBeenCalledTimes(1);
  });

  it('does not restart hub.connect() from background refresh() while holding same-server data or probing', async () => {
    let r!: Resource<string>;
    root(() => { r = new Resource(() => Promise.resolve('server A')); });
    flushSync();
    await tick();
    expect(r.data).toBe('server A');
    const connectSpy = vi.spyOn(hub, 'connect').mockResolvedValue(undefined);
    const errSpy = vi.spyOn(hub, 'connectError', 'get').mockReturnValue(new Error('offline') as never);
    hub.mode = 'connecting';
    flushSync();
    expect(r.data).toBe('server A');
    await r.refresh();
    expect(connectSpy).not.toHaveBeenCalled();
    errSpy.mockReturnValue(null);
    hub.epoch++;
    flushSync();
    expect([r.data, r.loading, r.refreshing]).toEqual([undefined, true, false]);
    await r.refresh();
    expect(connectSpy).not.toHaveBeenCalled();
  });

  it('clears stale error/stale when startFrom lends cached data, recovers from connectError, and resets refreshing on epoch switch', async () => {
    const refused = new Error('token required');
    let err: Error | null = null;
    vi.spyOn(hub, 'connectError', 'get').mockImplementation(() => err as never);
    let source!: Resource<string>;
    let cachedFollower!: Resource<string>;
    let reconnectFollower!: Resource<string>;
    let cachedFetches = 0;
    const pending = deferred<string>();
    let sourceCalls = 0;
    root(() => { source = new Resource(() => (++sourceCalls <= 2 ? Promise.resolve('live data') : pending.promise)); });
    flushSync();
    await tick();
    expect(source.data).toBe('live data');

    root(() => { cachedFollower = new Resource(() => (cachedFetches++, Promise.resolve('fallback')), { startFrom: () => source }); });
    cachedFollower.error = refused;
    cachedFollower.stale = refused;
    cachedFollower.refreshing = true;
    flushSync();
    expect([cachedFetches, cachedFollower.data, cachedFollower.error, cachedFollower.stale, cachedFollower.loading, cachedFollower.refreshing]).toEqual([0, 'live data', undefined, undefined, false, false]);

    err = refused;
    hub.mode = 'connecting';
    root(() => { reconnectFollower = new Resource(() => Promise.resolve('fallback'), { startFrom: () => source }); });
    flushSync();
    expect([reconnectFollower.error, reconnectFollower.loading]).toEqual([refused, false]);

    err = null;
    hub.mode = 'mock';
    flushSync();
    await tick();
    expect([reconnectFollower.data, reconnectFollower.error, reconnectFollower.loading]).toEqual(['live data', undefined, false]);

    void source.refresh();
    expect(source.refreshing).toBe(true);
    hub.mode = 'connecting';
    hub.epoch++;
    flushSync();
    expect([source.data, source.refreshing]).toEqual([undefined, false]);
  });
});
