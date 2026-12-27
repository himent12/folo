import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { specs } from './datasets';
import { renderImage } from './render';
import { ThumbnailPool, type Thumbnail } from './thumbnails';
import { UrlCache } from './util';

vi.mock('./render', () => ({ renderImage: vi.fn(async () => new Blob(['inline'])) }));

const request = (index: number): Thumbnail => ({ spec: specs[0]!, index, thumb: 256 });
const worker = () => ({ postMessage: vi.fn(), terminate: vi.fn() }) as unknown as Worker;
const finish = (w: Worker, value: string) => w.onmessage?.({ data: new Blob([value]) } as MessageEvent);

describe('demo grid thumbnails', () => {
  beforeEach(() => vi.useFakeTimers());
  afterEach(() => { vi.clearAllMocks(); vi.useRealTimers(); });

  it('discards abandoned queued tiles, reuses a worker and shuts it down at idle', async () => {
    const w = worker(), start = vi.fn(() => w), pool = new ThumbnailPool(start, 1);
    const [first, dropped, last] = [pool.render(request(0), () => true), pool.render(request(1), () => false), pool.render(request(2), () => true)];
    const rejected = expect(dropped).rejects.toMatchObject({ name: 'AbortError' });
    expect(w.postMessage).toHaveBeenCalledTimes(1);
    finish(w, 'first'); await rejected;
    expect(w.postMessage).toHaveBeenCalledTimes(2);
    expect(w.postMessage).toHaveBeenLastCalledWith(request(2));
    finish(w, 'last');
    expect([await (await first).text(), await (await last).text()]).toEqual(['first', 'last']);
    expect(start).toHaveBeenCalledTimes(1);
    await vi.runAllTimersAsync();
    expect(w.terminate).toHaveBeenCalledTimes(1);
    expect(renderImage).not.toHaveBeenCalled();
  });

  it('keeps shared work alive for another viewer and releases rejected entries for retry', async () => {
    const cache = new UrlCache(3), a = new AbortController(), b = new AbortController();
    let wanted!: () => boolean, reject!: (e: Error) => void;
    const make = vi.fn((needed: () => boolean) => ((wanted = needed), new Promise<Blob>((_, fail) => { reject = fail; })));
    const first = cache.get('shared', make, a.signal);
    expect(cache.get('shared', make, b.signal)).toBe(first);
    a.abort(); expect(wanted()).toBe(true);
    b.abort(); expect(wanted()).toBe(false);
    expect([cache.get('shared', make), wanted()]).toEqual([first, true]);
    expect(make).toHaveBeenCalledTimes(1);
    reject(new Error('render failure'));
    await expect(first).rejects.toThrow('render failure');
    URL.revokeObjectURL(await cache.get('shared', async () => new Blob(['retry'])));
  });

  it('ignores an already-aborted request without poisoning the cache for the next viewer', async () => {
    const cache = new UrlCache(3), a = new AbortController(), b = new AbortController();
    a.abort();
    const make = vi.fn(async () => new Blob(['fresh']));
    await expect(cache.get('aborted', make, a.signal)).rejects.toMatchObject({ name: 'AbortError' });
    expect(make).not.toHaveBeenCalled();
    const url = await cache.get('aborted', make, b.signal);
    expect(make).toHaveBeenCalledTimes(1);
    await expect(cache.get('aborted', make, a.signal)).rejects.toMatchObject({ name: 'AbortError' });
    URL.revokeObjectURL(url);
  });

  it.each([1, 2])('evicts an abandoned queued job synchronously before a fresh viewer requests it (%i workers)', async (limit) => {
    const workers: Worker[] = [], pool = new ThumbnailPool(() => { const w = worker(); workers.push(w); return w; }, limit);
    const cache = new UrlCache(16), getTile = (key: string, idx: number, sig?: AbortSignal) => cache.get(key, (wanted, drop) => pool.render(request(idx), wanted, drop), sig);
    const active = Array.from({ length: limit }, (_, i) => getTile(`a-${i}`, i));
    const staleCtrl = new AbortController(), stale = getTile('target', 9, staleCtrl.signal);
    const staleRejected = expect(stale).rejects.toMatchObject({ name: 'AbortError' });
    staleCtrl.abort();
    finish(workers[0]!, 'done-0');
    URL.revokeObjectURL(await active[0]!);
    // Immediately after A finishes, a fresh viewer asks for the same key while stale's rejection settles.
    const fresh = getTile('target', 9, new AbortController().signal);
    expect(fresh).not.toBe(stale);
    await staleRejected;
    finish(workers[0]!, 'fresh-9');
    const url = await fresh;
    expect(url).toMatch(/^blob:/);
    URL.revokeObjectURL(url);
    for (let i = 1; i < limit; i++) { finish(workers[i]!, `done-${i}`); URL.revokeObjectURL(await active[i]!); }
  });

  it.each(['blocked', 'encoding', 'timeout'])('falls back and drains the queue after %s failure', async (mode) => {
    const w = worker(), start = vi.fn(() => { if (mode === 'blocked') throw new Error('workers disabled'); return w; });
    const pool = new ThumbnailPool(start, 1), a = pool.render(request(0), () => true), b = pool.render(request(1), () => true);
    if (mode === 'encoding') w.onmessage?.({ data: null } as MessageEvent);
    if (mode === 'timeout') await vi.runAllTimersAsync();
    expect([await (await a).text(), await (await b).text()]).toEqual(['inline', 'inline']);
    expect([start.mock.calls.length, vi.mocked(renderImage).mock.calls.length]).toEqual([1, 2]);
    if (mode !== 'blocked') expect(w.terminate).toHaveBeenCalledOnce();
  });
});
