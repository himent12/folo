// @vitest-environment happy-dom
import { flush, signal } from 'fw';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import TileGrid, { type TileGridProps } from './TileGrid';
import { hostEl, makeRect, mountUi, stubResizeObserver, teardownUi } from './testHelpers.testing';

describe('TileGrid scroll scheduling and tabindex stability', () => {
  let gridTop = 0;
  let gridWidth = 800;

  beforeEach(() => {
    vi.useFakeTimers();
    gridTop = 0;
    gridWidth = 800;
    vi.spyOn(HTMLElement.prototype, 'clientWidth', 'get').mockImplementation(function (this: HTMLElement) {
      return this.classList.contains('grid') ? gridWidth : 0;
    });
    vi.spyOn(HTMLElement.prototype, 'getBoundingClientRect').mockImplementation(function (this: HTMLElement) {
      const top = this.classList.contains('grid') ? gridTop : 0;
      return makeRect({ left: 0, top, width: 800, height: 0, right: 0 });
    });
    vi.spyOn(window, 'innerHeight', 'get').mockReturnValue(600);
  });

  afterEach(teardownUi);

  const mountGrid = (over: Partial<TileGridProps> = {}) =>
    mountUi(() => (
      <TileGrid
        total={400}
        density="m"
        aspect={4 / 3}
        label={(i) => `tile ${i}`}
        onopen={() => {}}
        toolbar=".toolbar"
        tile={(i) => <span>{i()}</span>}
        {...over}
      />
    ));

  const scrollToTop = async (top: number, ms = 20) => {
    gridTop = top;
    window.dispatchEvent(new Event('scroll'));
    await vi.advanceTimersByTimeAsync(ms);
    flush();
  };

  it('does not starve rAF measurement during continuous high-frequency scroll events', async () => {
    const ranges: [number, number][] = [];
    const cancelSpy = vi.spyOn(window, 'cancelAnimationFrame');
    const rafSpy = vi.spyOn(window, 'requestAnimationFrame');
    mountGrid({ onrange: (lo, hi) => ranges.push([lo, hi]) });
    ranges.length = 0;
    cancelSpy.mockClear();
    rafSpy.mockClear();
    for (let k = 1; k <= 6; k++) await scrollToTop(-k * 160, 8);
    await vi.advanceTimersByTimeAsync(20);
    flush();
    expect(cancelSpy).not.toHaveBeenCalled();
    expect(ranges.length).toBeGreaterThanOrEqual(2);
    expect(ranges.at(-1)![0]).toBeGreaterThan(0);
  });

  it('keeps tabIdx on the first visible row without churning on sub-row pixel scrolls', async () => {
    const { target } = mountGrid();
    await scrollToTop(-1000);
    const tabCell = () => target.querySelector<HTMLElement>('.cell[tabindex="0"]')?.dataset.i;
    const before = tabCell();
    expect(Number(before)).toBeGreaterThan(0);
    await scrollToTop(-1005);
    expect(tabCell()).toBe(before);
  });

  it('clamps onrange bounds to [0, total] and keeps a valid Tab stop when a focused partial row shrinks', async () => {
    const total = signal(10);
    const ranges: [number, number, number, number][] = [];
    const { target } = mountUi(() => (
      <TileGrid
        total={total.get()}
        density="m"
        aspect={4 / 3}
        label={(i) => `tile ${i}`}
        onopen={() => {}}
        onrange={(lo, hi, visLo, visHi) => ranges.push([lo, hi, visLo, visHi])}
        toolbar=".toolbar"
        directional
        tile={(i) => <span>{i()}</span>}
      />
    ));
    const lastRange = ranges.at(-1)!;
    expect(lastRange[0]).toBeGreaterThanOrEqual(0);
    expect(lastRange[1]).toBeLessThanOrEqual(10);
    expect(lastRange[2]).toBeGreaterThanOrEqual(lastRange[0]);
    expect(lastRange[3]).toBeGreaterThanOrEqual(lastRange[2]);
    expect(lastRange[3]).toBeLessThanOrEqual(lastRange[1]);

    target.querySelector<HTMLElement>('.cell[data-i="9"]')!.dispatchEvent(new FocusEvent('focus'));
    flush();
    expect(target.querySelector<HTMLElement>('.cell[tabindex="0"]')?.dataset.i).toBe('9');
    total.set(9);
    flush();
    const active = target.querySelector<HTMLElement>('.cell[tabindex="0"]');
    expect(active).not.toBeNull();
    expect(Number(active!.dataset.i)).toBeLessThan(9);

    await scrollToTop(1200);
    const below = ranges.at(-1)!;
    expect(below.every((v) => v >= 0 && v <= 9)).toBe(true);
    expect(below[2]).toBeLessThanOrEqual(below[3]);
  });

  it('biases overscan 3:1 toward scroll direction, caches toolbar queries, and guards invalid aspect ratios', async () => {
    const tb = hostEl('div');
    tb.className = 'toolbar';
    const qsSpy = vi.spyOn(document, 'querySelector');
    const aspect = signal(4 / 3);
    const ranges: [number, number, number, number][] = [];
    const { target } = mountUi(() => (
      <TileGrid
        total={400}
        density="m"
        aspect={aspect.get()}
        label={(i) => `tile ${i}`}
        onopen={() => {}}
        onrange={(lo, hi, visLo, visHi) => ranges.push([lo, hi, visLo, visHi])}
        toolbar=".toolbar"
        directional
        tile={(i) => <span>{i()}</span>}
      />
    ));
    qsSpy.mockClear();

    await scrollToTop(-20 * 154);
    const down = ranges.at(-1)!;
    expect(down[2] - down[0]).toBe(4);
    expect(down[1] - down[3]).toBe(12);
    expect(qsSpy).not.toHaveBeenCalled();

    await scrollToTop(-10 * 154 - 40);
    const up = ranges.at(-1)!;
    expect(up[2] - up[0]).toBe(12);
    expect(up[1] - up[3]).toBe(4);

    const beforeSubRow = ranges.length;
    await scrollToTop(-10 * 154 - 36);
    expect(ranges.length).toBe(beforeSubRow);

    tb.remove();
    const tb2 = hostEl('div');
    tb2.className = 'toolbar';
    qsSpy.mockClear();
    window.dispatchEvent(new Event('resize'));
    await vi.advanceTimersByTimeAsync(20);
    flush();
    expect(qsSpy).toHaveBeenCalledWith('.toolbar');

    aspect.set(0);
    flush();
    const h = parseFloat((target.querySelector('.grid') as HTMLElement).style.height);
    expect(Number.isFinite(h) && h > 0).toBe(true);
  });

  it('defers ResizeObserver width updates via coalesced rAF, skips height-only notifications, and cleans up on unmount', async () => {
    const ro = stubResizeObserver();
    const rafSpy = vi.spyOn(window, 'requestAnimationFrame');
    const cafSpy = vi.spyOn(window, 'cancelAnimationFrame');
    const { target, unmount } = mountGrid({ total: 16 });
    const grid = target.querySelector('.grid') as HTMLElement;
    const initialHeight = grid.style.height;
    const initialCols = grid.getAttribute('aria-colcount');
    expect(initialCols).toBe('4');
    expect(ro.callbacks.length).toBe(1);

    rafSpy.mockClear();
    ro.trigger();
    expect(rafSpy).not.toHaveBeenCalled();

    gridWidth = 360;
    ro.trigger();
    ro.trigger();
    flush();
    expect(rafSpy).toHaveBeenCalledTimes(1);
    expect(grid.style.height).toBe(initialHeight);
    expect(grid.getAttribute('aria-colcount')).toBe(initialCols);

    await vi.advanceTimersByTimeAsync(20);
    flush();
    expect(grid.getAttribute('aria-colcount')).toBe('2');
    expect(grid.style.height).not.toBe(initialHeight);

    gridWidth = 600;
    ro.trigger();
    unmount();
    expect(cafSpy).toHaveBeenCalled();
    expect(ro.disconnect).toHaveBeenCalledTimes(1);
  });
});
