// @vitest-environment happy-dom
import { flush } from 'fw';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { render } from '../../../framework/testing';
import { hub } from '$lib/api/index';
import ImageGrid from './ImageGrid';
import { ImagePager } from './pager';
import { deferred, makePagedApi } from './testHelpers';

describe('ImageGrid visible-over-overscan thumbnail priority', () => {
  const saved = hub.api;
  let gridTop = 0;

  beforeEach(() => {
    vi.useFakeTimers();
    gridTop = 0;
    vi.spyOn(HTMLElement.prototype, 'clientWidth', 'get').mockImplementation(function (this: HTMLElement) {
      return this.classList.contains('grid') ? 800 : 0;
    });
    vi.spyOn(HTMLElement.prototype, 'getBoundingClientRect').mockImplementation(function (this: HTMLElement) {
      const top = this.classList.contains('grid') ? gridTop : 0;
      return { top, bottom: top, left: 0, right: 0, width: 800, height: 0, x: 0, y: top, toJSON: () => ({}) } as DOMRect;
    });
    vi.spyOn(window, 'innerHeight', 'get').mockReturnValue(460);
  });

  afterEach(() => {
    hub.api = saved;
    vi.restoreAllMocks();
    vi.useRealTimers();
    document.body.innerHTML = '';
  });

  const idxOf = (id: string) => Number(id.replace('img_', ''));

  async function mountGrid(pager: ImagePager, onopen: (i: number, id: string) => void = () => {}) {
    const view = render(() => <ImageGrid pager={pager} classes={['car']} density="m" boxes={false} only={null} onopen={onopen} />);
    flush();
    await vi.advanceTimersByTimeAsync(40);
    flush();
    return view;
  }

  it('requests visible row thumbnails immediately and defers overscan thumbnails by one frame (cached and async pages)', async () => {
    const requested: string[] = [];
    const gate = deferred();
    let gateOff = -1;
    hub.api = makePagedApi({
      total: 400,
      onRead: async (q) => {
        if ((q.offset ?? 0) === gateOff) await gate.promise;
      },
      onImageUrl: (id) => requested.push(id),
    });

    const pager = new ImagePager('ds_1', undefined, undefined);
    await pager.at(0);
    await pager.at(100);
    const { unmount } = await mountGrid(pager);
    try {
      requested.length = 0;
      gridTop = -10 * 154;
      window.dispatchEvent(new Event('scroll'));
      await vi.advanceTimersByTimeAsync(16);
      flush();
      const immediate = [...requested];
      expect(immediate.length).toBeGreaterThan(0);
      expect(immediate.every((id) => idxOf(id) >= 40 && idxOf(id) < 52)).toBe(true);
      await vi.advanceTimersByTimeAsync(20);
      flush();
      expect(requested.length).toBeGreaterThan(immediate.length);
      expect([requested.some((id) => idxOf(id) < 40), requested.some((id) => idxOf(id) >= 52)]).toEqual([true, true]);

      // Async uncached page 2: waits while in flight, then prioritizes visible rows 220..231 before leading overscan.
      requested.length = 0;
      gateOff = 200;
      gridTop = -55 * 154;
      window.dispatchEvent(new Event('scroll'));
      await vi.advanceTimersByTimeAsync(64);
      flush();
      expect(requested).toEqual([]);
      gate.resolve();
      await vi.advanceTimersByTimeAsync(0);
      flush();
      expect(requested.length).toBeGreaterThan(0);
      expect(requested.every((id) => idxOf(id) >= 220 && idxOf(id) < 232)).toBe(true);
      await vi.advanceTimersByTimeAsync(20);
      flush();
      expect(requested.some((id) => idxOf(id) < 220)).toBe(true);
    } finally {
      unmount();
    }
  });

  it('ignores a stale async tile open if unmounted or superseded by a newer activation', async () => {
    let gate = deferred();
    hub.api = makePagedApi({
      total: 400,
      onRead: async (q) => {
        if ((q.offset ?? 0) === 100) await gate.promise;
      },
    });
    const opened: Array<[number, string]> = [];
    const pager1 = new ImagePager('ds_1', undefined, undefined);
    await pager1.at(0);
    gridTop = -24 * 154;
    const v1 = render(() => <ImageGrid pager={pager1} classes={['car']} density="m" boxes={false} only={null} onopen={(i, id) => opened.push([i, id])} />);
    flush();
    v1.container.querySelector<HTMLElement>('[data-i="100"]')!.click();
    v1.unmount();
    gate.resolve();
    await vi.advanceTimersByTimeAsync(0);
    flush();
    expect(opened).toEqual([]);

    gate = deferred();
    const pager2 = new ImagePager('ds_2', undefined, undefined);
    await pager2.at(0);
    const v2 = render(() => <ImageGrid pager={pager2} classes={['car']} density="m" boxes={false} only={null} onopen={(i, id) => opened.push([i, id])} />);
    try {
      flush();
      v2.container.querySelector<HTMLElement>('[data-i="100"]')!.click();
      v2.container.querySelector<HTMLElement>('[data-i="99"]')!.click();
      gate.resolve();
      await vi.advanceTimersByTimeAsync(0);
      flush();
      expect(opened).toEqual([[99, 'img_99']]);
    } finally {
      v2.unmount();
    }
  });

  it('defers overscan mounts across rapid scroll, sets fetchpriority, and avoids page-0 reload when scrolled deep', async () => {
    const requested: string[] = [];
    const pageLoads: number[] = [];
    hub.api = makePagedApi({
      total: 400,
      onRead: (q) => void pageLoads.push(q.offset ?? 0),
      onImageUrl: (id) => void requested.push(id),
    });
    const pager = new ImagePager('ds_1', undefined, undefined);
    await Promise.all([pager.at(0), pager.at(100), pager.at(200)]);
    const { container, unmount } = await mountGrid(pager);
    try {
      requested.length = 0;
      const allowed = new Set([20, 26, 32].flatMap((r) => Array.from({ length: 12 }, (_, k) => r * 4 + k)));
      for (const row of [20, 26, 32]) {
        gridTop = -row * 154;
        window.dispatchEvent(new Event('scroll'));
        await vi.advanceTimersByTimeAsync(16);
        flush();
      }
      expect(requested.length).toBeGreaterThan(0);
      expect(requested.every((id) => allowed.has(idxOf(id)))).toBe(true);
      expect(requested.some((id) => idxOf(id) >= 140)).toBe(false);

      await vi.advanceTimersByTimeAsync(0);
      flush();
      expect(container.querySelector<HTMLImageElement>('[data-i="128"] img')?.getAttribute('fetchpriority')).toBe('high');

      await vi.advanceTimersByTimeAsync(20);
      flush();
      expect(requested.some((id) => idxOf(id) >= 140)).toBe(true);
      await vi.advanceTimersByTimeAsync(0);
      flush();
      expect(container.querySelector<HTMLImageElement>('[data-i="140"] img')?.getAttribute('fetchpriority')).toBe('low');

      pageLoads.length = 0;
      pager.reload();
      flush();
      await vi.advanceTimersByTimeAsync(0);
      expect(pageLoads).not.toContain(0);
    } finally {
      unmount();
    }
  });
});
