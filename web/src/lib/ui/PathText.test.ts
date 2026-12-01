// @vitest-environment happy-dom
import { afterEach, describe, expect, it, vi } from 'vitest';
import PathText, { splitPath } from './PathText';
import { mountUi, stubResizeObserver, teardownUi } from './testHelpers.testing';

afterEach(teardownUi);

describe('splitPath', () => {
  it('keeps the folder and the one holding it whole, so folders of one name in two places read apart', () => {
    expect(splitPath('D:/folo-sweep3/studio-data/work/messy/place-a/cells')).toEqual({
      head: 'D:/folo-sweep3/studio-data/work/messy',
      tail: '/place-a/cells',
    });
    expect(splitPath('D:/folo-sweep3/studio-data/work/messy/place-b/cells').tail).toBe('/place-b/cells');
  });

  it('cuts nothing off a short path, and reads back slashes and a trailing separator', () => {
    expect(splitPath('D:/data/coco')).toEqual({ head: '', tail: 'D:/data/coco' });
    expect(splitPath('/data/coco/')).toEqual({ head: '', tail: '/data/coco' });
    expect(splitPath('C:\\Users\\me\\data\\bccd')).toEqual({ head: 'C:\\Users\\me', tail: '\\data\\bccd' });
    expect(splitPath('/')).toEqual({ head: '', tail: '/' });
    expect(splitPath('D:/')).toEqual({ head: '', tail: 'D:/' });
    expect(splitPath('C:\\')).toEqual({ head: '', tail: 'C:\\' });
  });
});

describe('PathText ResizeObserver deferral', () => {
  it('defers .cut class toggles from ResizeObserver via coalesced rAF and cancels on unmount', async () => {
    vi.useFakeTimers();
    const ro = stubResizeObserver();
    const rafSpy = vi.spyOn(window, 'requestAnimationFrame');
    const cafSpy = vi.spyOn(window, 'cancelAnimationFrame');

    const { target, unmount } = mountUi(() => PathText({ path: 'D:/folo-sweep3/studio-data/work/messy/place-a/cells' }));
    const root = target.querySelector('.ui-path') as HTMLElement;
    const head = root.querySelector('.head') as HTMLElement;
    let headScrollW = 100;
    let headClientW = 100;
    Object.defineProperty(head, 'scrollWidth', { get: () => headScrollW });
    Object.defineProperty(head, 'clientWidth', { get: () => headClientW });

    expect(root.classList.contains('cut')).toBe(false);
    expect(ro.callbacks.length).toBe(1);

    headScrollW = 240;
    headClientW = 100;
    ro.trigger();
    ro.trigger();
    expect(rafSpy).toHaveBeenCalledTimes(1);
    expect(root.classList.contains('cut')).toBe(false);

    await vi.advanceTimersByTimeAsync(20);
    expect(root.classList.contains('cut')).toBe(true);

    ro.trigger();
    unmount();
    expect(cafSpy).toHaveBeenCalled();
    expect(ro.disconnect).toHaveBeenCalledTimes(1);
  });
});
