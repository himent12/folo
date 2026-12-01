import { computed, createRoot, effect, flush } from 'fw';
import { afterEach, describe, expect, it, vi } from 'vitest';
import type { Api } from '$lib/api/client';
import { hub } from '$lib/api/index';
import { MockApi } from '$lib/api/mock';
import { ImagePager, MAX_CACHED_PAGES, PAGE } from './pager';
import { deferred, makeImg, makePagedApi } from './testHelpers';

describe('ImagePager', () => {
  const saved = hub.api;
  afterEach(() => {
    hub.api = saved;
  });

  it('surfaces failed pages, retries cleanly, reloads empty filters, and isolates per-page reactivity', async () => {
    const mock = new MockApi('normal', 0);
    let failOnce = true;
    hub.api = {
      datasetImages: (id, q) => (q.offset === 100 && failOnce ? ((failOnce = false), Promise.reject(new Error('flaky'))) : mock.datasetImages(id, q)),
    } as Api;
    const pager = new ImagePager('ds_fasteners', undefined, undefined);
    await pager.at(0);
    expect(pager.total).toBe(2400);
    await pager.at(150);
    expect([!!pager.error, pager.get(150)]).toEqual([true, undefined]);
    pager.retry();
    await pager.at(150);
    expect([pager.error, pager.get(150)?.id !== undefined]).toEqual([undefined, true]);

    // Empty filter reloads page 0 when no rows are mounted.
    let none = true;
    hub.api = { datasetImages: async (id, q) => (none ? { total: 0, images: [] } : mock.datasetImages(id, q)) } as Api;
    const emptyPager = new ImagePager('ds_fasteners', undefined, 2);
    await emptyPager.at(0);
    expect(emptyPager.total).toBe(0);
    none = false;
    emptyPager.reload();
    await vi.waitFor(() => expect(emptyPager.total).toBeGreaterThan(0));

    // Per-page reactivity isolation: loading page 1 does not wake page 0 readers.
    hub.api = { datasetImages: (id, q) => mock.datasetImages(id, q) } as Api;
    const iso = new ImagePager('ds_fasteners', undefined, undefined);
    let p0 = 0;
    let p0Rev = 0;
    let p1 = 0;
    const stop = createRoot((dispose) => {
      effect(() => { void iso.get(0); p0++; });
      effect(() => { void iso.revisionOf(0); p0Rev++; });
      effect(() => { void iso.get(PAGE); p1++; });
      return dispose;
    });
    try {
      flush();
      expect([p0, p0Rev, p1]).toEqual([1, 1, 1]);
      await iso.at(0);
      flush();
      expect([p0, p0Rev, p1]).toEqual([2, 2, 1]);
      await iso.at(PAGE);
      flush();
      expect([p0, p0Rev, p1]).toEqual([2, 2, 2]);
    } finally {
      stop();
    }
  });

  it('handles reload(): drops stale answers, keeps failed reloads for retry, re-reads inflight pages, and refuses stale find()', async () => {
    const mock = new MockApi('normal', 0);
    let first = 'before.jpg';
    let hold: Promise<void> | null = null;
    const reads: number[] = [];
    hub.api = {
      datasetImages: async (id, q) => {
        const name = first;
        reads.push(q.offset ?? 0);
        const page = await mock.datasetImages(id, q);
        if (hold) await hold;
        return { ...page, images: page.images.map((im, k) => (k === 0 && q.offset === 0 ? { ...im, file: name } : im)) };
      },
    } as Api;
    const p1 = new ImagePager('ds_fasteners', undefined, undefined);
    await p1.at(0);
    expect(p1.get(0)?.file).toBe('before.jpg');
    const g1 = deferred();
    hold = g1.promise;
    const early = p1.at(250);
    first = 'after.jpg';
    p1.reload();
    hold = null;
    expect([p1.get(0)?.file, p1.indexOf(p1.get(0)!.id)]).toEqual(['before.jpg', 0]);
    await vi.waitFor(() => expect(p1.get(0)?.file).toBe('after.jpg'));
    g1.resolve();
    await early.catch(() => undefined);
    expect([p1.get(250), reads.filter((o) => o === 0).length, p1.revision, p1.revisionOf(0), p1.revisionOf(250), p1.refreshed]).toEqual([undefined, 2, 1, 1, 0, 1]);

    // Failed reload keeps old page for Retry; find() rejects when page cannot be reloaded.
    let fail = false;
    const flakyApi: Partial<Api> = { datasetImages: (id, q) => (fail ? Promise.reject(new Error('offline')) : mock.datasetImages(id, q)) };
    hub.api = flakyApi as Api;
    const p2 = new ImagePager('ds_fasteners', undefined, undefined);
    const last = await p2.at(99);
    fail = true;
    p2.reload();
    p2.get(0);
    await vi.waitFor(() => expect(p2.error).toBeTruthy());
    expect(p2.get(0)?.id).toBeDefined();
    await expect(p2.find(last!.id)).rejects.toThrow('offline');
    const spy = vi.spyOn(flakyApi, 'datasetImages');
    fail = false;
    p2.retry();
    await vi.waitFor(() => expect(p2.error).toBeUndefined());
    expect(spy).toHaveBeenCalledOnce();

    // In-flight page at reload() is requested again once read.
    const g2 = deferred();
    let firstInflight = true;
    hub.api = {
      datasetImages: async (id, q) => {
        if (q.offset === 100 && firstInflight) {
          firstInflight = false;
          await g2.promise;
        }
        return mock.datasetImages(id, q);
      },
    } as Api;
    const p3 = new ImagePager('ds_fasteners', undefined, undefined);
    await p3.at(0);
    p3.ensure(100, 120);
    p3.reload();
    g2.resolve();
    expect(p3.get(100)).toBeUndefined();
    await vi.waitFor(() => expect(p3.get(100)?.id).toBeDefined());
  });

  it('enforces LRU eviction, prioritizes visible pages in ensure(), protects observed pages, and handles 1-page caps', async () => {
    const reads: number[] = [];
    let ver = 'v1';
    hub.api = makePagedApi({ total: 1200, filePrefix: () => ver, onRead: (q) => void reads.push((q.offset ?? 0) / PAGE) });

    expect(MAX_CACHED_PAGES).toBe(50);
    const lru = new ImagePager('ds_big', undefined, undefined, 0, 3);
    await lru.at(0);
    await lru.at(PAGE);
    await lru.at(2 * PAGE);
    expect([lru.cachedPages, lru.get(0)?.id]).toEqual([3, 'img_0']);
    await lru.at(3 * PAGE); // evicts page 1
    expect([lru.cachedPages, lru.get(0)?.id, lru.get(2 * PAGE)?.id, lru.get(3 * PAGE)?.id, lru.get(PAGE), lru.indexOf(`img_${PAGE}`)]).toEqual([
      3, 'img_0', `img_${2 * PAGE}`, `img_${3 * PAGE}`, undefined, -1,
    ]);
    const before = reads.length;
    expect((await lru.at(PAGE))?.id).toBe(`img_${PAGE}`);
    expect([reads.length, lru.cachedPages]).toEqual([before + 1, 3]);

    // ensure() requests visible pages [3, 4] before overscan [2, 5].
    const order = new ImagePager('ds_big', undefined, undefined);
    await order.at(0);
    reads.length = 0;
    order.ensure(2 * PAGE, 6 * PAGE, 3 * PAGE, 5 * PAGE);
    await vi.waitFor(() => expect(reads).toHaveLength(4));
    expect(reads).toEqual([3, 4, 2, 5]);

    // Observed page 0 survives missing-image find() scan and updates on reload(); 1-page cap never self-evicts found page.
    const obs = new ImagePager('ds_big', undefined, 0, 0, 3);
    let seen: string | undefined;
    const stopObs = createRoot((dispose) => {
      effect(() => { seen = obs.get(0)?.file; });
      return dispose;
    });
    try {
      await obs.at(0);
      flush();
      expect(seen).toBe('v1_0.jpg');
      expect([await obs.find('img_missing'), obs.get(0)?.file, obs.indexOf('img_0')]).toEqual([-1, 'v1_0.jpg', 0]);
      ver = 'v2';
      obs.reload();
      flush();
      await vi.waitFor(() => { flush(); expect(seen).toBe('v2_0.jpg'); });
    } finally {
      stopObs();
    }

    const cap1 = new ImagePager('ds_big', undefined, undefined, 0, 1);
    const stopCap = createRoot((dispose) => {
      effect(() => { void cap1.get(0); });
      return dispose;
    });
    try {
      await cap1.at(0);
      flush();
      expect([await cap1.find('img_500'), cap1.indexOf('img_500'), cap1.get(500)?.id]).toEqual([500, 500, 'img_500']);
    } finally {
      stopCap();
    }

    // Concurrent at() under 1-page cap returns each caller's loaded page.
    const gA = deferred();
    const gB = deferred();
    hub.api = makePagedApi({
      total: 500,
      onRead: async (q) => {
        if ((q.offset ?? 0) === 0) await gA.promise;
        if ((q.offset ?? 0) === PAGE) await gB.promise;
      },
    });
    const conc = new ImagePager('ds_big', undefined, undefined, 0, 1);
    const a = conc.at(0);
    const b = conc.at(PAGE);
    gA.resolve();
    gB.resolve();
    expect((await Promise.all([a, b])).map((im) => im?.id)).toEqual(['img_0', `img_${PAGE}`]);
  });

  it('re-subscribes detached computeds, retries interrupted find(), and bails out cleanly on dispose()', async () => {
    let tag = 'v1';
    hub.api = makePagedApi({ total: 200, filePrefix: () => tag });
    const det = new ImagePager('ds_detach', undefined, undefined);
    const first = computed(() => det.get(0));
    const seen: (string | undefined)[] = [];
    const s1 = createRoot((dispose) => { effect(() => void seen.push(first.get()?.file)); return dispose; });
    flush();
    expect(seen).toEqual([undefined]);
    s1();
    await det.at(0);
    flush();
    const s2 = createRoot((dispose) => { effect(() => void seen.push(first.get()?.file)); return dispose; });
    try {
      flush();
      expect(seen.at(-1)).toBe('v1_0.jpg');
      tag = 'v2';
      det.reload();
      flush();
      await Promise.resolve();
      await Promise.resolve();
      flush();
      expect(seen.at(-1)).toBe('v2_0.jpg');
    } finally {
      s2();
    }

    // reload() interrupting initial page-0 find(), cold single-page class lookup, and post-dispose bailout.
    const g1 = deferred();
    const g2 = deferred();
    let calls = 0;
    hub.api = makePagedApi({
      total: 300,
      prefix: () => 'alpha',
      onRead: async () => {
        const my = ++calls;
        if (my === 1) await g1.promise;
        else if (my === 2) await g2.promise;
      },
    });
    const rf = new ImagePager('ds_reload_find', undefined, 0);
    const pendingFound = rf.find('alpha_3');
    rf.reload();
    g1.resolve();
    await new Promise((r) => setTimeout(r, 0));
    expect(rf.total).toBeNull();
    g2.resolve();
    expect([await pendingFound, calls]).toEqual([3, 2]);
    rf.dispose();
    expect([await rf.find('alpha_missing'), await rf.at(250), calls]).toEqual([-1, undefined, 2]);

    let smallCalls = 0;
    hub.api = makePagedApi({ total: 10, onRead: () => void smallCalls++ });
    const cold = new ImagePager('ds_small_class', undefined, 0);
    expect([await cold.find('img_3'), smallCalls]).toEqual([3, 1]);

    // Un-aborted at() after dispose() does not cache or return; aborted find() scan resolves to -1.
    const pageGate = deferred<{ total: number; images: ReturnType<typeof makeImg>[] }>();
    hub.api = { datasetImages: () => pageGate.promise } as unknown as Api;
    const dp1 = new ImagePager('ds_dispose_page', undefined, undefined);
    const pendingAt = dp1.at(0);
    dp1.dispose();
    pageGate.resolve({ total: 10, images: [makeImg(0, 'beta')] });
    expect([await pendingAt, dp1.get(0), dp1.total]).toEqual([undefined, undefined, null]);

    let scanCalls = 0;
    const scanStarted = deferred();
    hub.api = {
      datasetImages: (_id, _q, sig) => {
        scanCalls++;
        if (scanCalls === 1) return Promise.resolve({ total: 500, images: Array.from({ length: PAGE }, (_, k) => makeImg(k, 'beta')) });
        return new Promise((_res, rej) => {
          sig?.addEventListener('abort', () => rej(new DOMException('aborted', 'AbortError')), { once: true });
          scanStarted.resolve();
        });
      },
    } as Api;
    const dp2 = new ImagePager('ds_dispose_scan', undefined, 0);
    const pendingFind = dp2.find('beta_450');
    await scanStarted.promise;
    expect(scanCalls).toBe(2);
    dp2.dispose();
    expect(await pendingFind).toBe(-1);
  });
});
