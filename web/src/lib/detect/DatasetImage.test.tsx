// @vitest-environment happy-dom
import { flush as flushSync, signal } from 'fw';
import { afterAll, afterEach, beforeAll, describe, expect, it, vi } from 'vitest';
import { hub } from '$lib/api/index';
import { MockApi } from '$lib/api/mock';
import { PROBE_DELAYS, Reach } from '$lib/api/reach';
import { render as fwRender } from '../../../framework/testing';
import DatasetImage from './DatasetImage';

const cleanups: (() => void)[] = [];
let target: HTMLElement;

const size = {
  clientWidth: Object.getOwnPropertyDescriptor(HTMLElement.prototype, 'clientWidth'),
  clientHeight: Object.getOwnPropertyDescriptor(HTMLElement.prototype, 'clientHeight'),
};
beforeAll(() => {
  Object.defineProperty(HTMLElement.prototype, 'clientWidth', { configurable: true, get: () => 200 });
  Object.defineProperty(HTMLElement.prototype, 'clientHeight', { configurable: true, get: () => 200 });
});
afterAll(() => {
  if (size.clientWidth) Object.defineProperty(HTMLElement.prototype, 'clientWidth', size.clientWidth);
  if (size.clientHeight) Object.defineProperty(HTMLElement.prototype, 'clientHeight', size.clientHeight);
});

afterEach(() => {
  while (cleanups.length) {
    try { cleanups.pop()!(); } catch { /* keep draining */ }
  }
  vi.restoreAllMocks();
  vi.unstubAllGlobals();
  vi.useRealTimers();
});

async function until<T>(get: () => T | null | undefined | false, what = 'the condition'): Promise<T> {
  let v: T | null | undefined | false = undefined;
  await vi.waitFor(() => {
    flushSync();
    v = get();
    if (!v) throw new Error(`still waiting for ${what}`);
  }, { timeout: 2000, interval: 5 });
  return v as T;
}

const waitImg = () => until(() => target.querySelector('img'), 'the image');
const waitFail = () => until(() => target.querySelector('.failed'), 'the failure');
const waitBox = () => until(() => target.querySelector('.box'), 'the boxes');

function mountImage(imageUrl: () => Promise<string>, inside = 'div') {
  const api = new MockApi('normal', 0);
  api.imageUrl = vi.fn(imageUrl);
  hub.api = api;
  const host = document.createElement(inside);
  target = host;
  document.body.appendChild(host);
  cleanups.push(() => host.remove());
  const view = fwRender(
    () => <DatasetImage datasetId="ds" imageId="img" width={100} height={100} classes={['a']} boxes={[{ class: 0, x1: 10, y1: 10, x2: 50, y2: 50 }]} />,
    host,
  );
  cleanups.push(() => view.unmount());
  flushSync();
  return { url: api.imageUrl as ReturnType<typeof vi.fn>, unmount: () => view.unmount() };
}

function spyBack() {
  const back = signal(0);
  vi.spyOn(hub, 'back', 'get').mockImplementation(() => back.get());
  return back;
}

function reachOver(probe: () => Promise<void>) {
  const reach = new Reach();
  reach.reset(probe);
  vi.spyOn(hub, 'suspect').mockImplementation(() => reach.suspect());
  vi.spyOn(hub, 'back', 'get').mockImplementation(() => reach.back);
  return reach;
}

describe('DatasetImage', () => {
  it('holds a skeleton and draws no boxes until loaded, and shows failure on image error', async () => {
    mountImage(async () => 'data:,a');
    const img = await waitImg();
    expect([target.querySelector('.cover .sk') !== null, target.querySelector('.box'), target.querySelector('.dsimg')?.getAttribute('aria-busy')]).toEqual([true, null, 'true']);
    img.dispatchEvent(new Event('load'));
    await waitBox();
    expect([target.querySelector('.cover'), target.querySelector('.dsimg')?.getAttribute('aria-busy')]).toEqual([null, 'false']);
    img.dispatchEvent(new Event('error'));
    await waitFail();
    expect([target.querySelector('img'), target.querySelector('.box')]).toEqual([null, null]);
  });

  it('says the image is unavailable when its URL cannot be resolved, and retries', async () => {
    let fail = true;
    const { url } = mountImage(async () => { if (fail) throw new Error('offline'); return 'data:,b'; });
    const failed = await waitFail();
    expect(failed.textContent).toContain('Image unavailable');
    expect(target.querySelector('.box')).toBeNull();
    fail = false;
    const retry = failed.querySelector<HTMLButtonElement>('button.retry')!;
    expect(retry.textContent).toBe('Retry');
    retry.click();
    const img = await waitImg();
    expect([url.mock.calls.length, target.querySelector('.failed')]).toEqual([2, null]);
    img.dispatchEvent(new Event('load'));
    await waitBox();
  });

  it('auto-retries a failed image on server recovery and leaves loaded images alone', async () => {
    const back = spyBack();
    let fail = true;
    const { url } = mountImage(async () => { if (fail) throw new Error('offline'); return 'data:,c'; });
    await waitFail();
    fail = false;
    back.set(1);
    const img = await waitImg();
    expect(url).toHaveBeenCalledTimes(2);
    img.dispatchEvent(new Event('load'));
    await waitBox();
    back.set(2);
    flushSync();
    expect(url).toHaveBeenCalledTimes(2);
  });

  it('retries an in-flight image that fails after recovery, then stops on post-recovery failure (stress s1-datasets-8)', async () => {
    const back = spyBack();
    const { url } = mountImage(async () => 'data:,d');
    const first = await waitImg();
    back.set(1);
    flushSync();
    expect(url).toHaveBeenCalledTimes(1);
    first.dispatchEvent(new Event('error'));
    const second = await until(() => { const im = target.querySelector('img'); return im !== first && im; }, 'the image again');
    expect([url.mock.calls.length, target.querySelector('.failed')]).toEqual([2, null]);
    second.dispatchEvent(new Event('error'));
    await waitFail();
    expect(url).toHaveBeenCalledTimes(2);
  });

  it('triggers server probe on image failure and retries once outage clears (stress s1-datasets-8)', async () => {
    let up = false;
    const probe = vi.fn(async () => { if (!up) throw new Error('nothing answered'); });
    const reach = reachOver(probe);
    vi.useFakeTimers({ toFake: ['setTimeout', 'clearTimeout'] });
    const { url } = mountImage(async () => '/api/datasets/ds/images/img?thumb=256');
    const first = await waitImg();
    first.dispatchEvent(new Event('error'));
    await waitFail();
    expect([probe.mock.calls.length, reach.offline]).toEqual([1, true]);
    up = true;
    await vi.advanceTimersByTimeAsync(PROBE_DELAYS[0]!);
    const again = await waitImg();
    expect(again).not.toBe(first);
    expect([url.mock.calls.length, target.querySelector('.failed')]).toEqual([2, null]);
  });

  it('retries once when outage ended before probe landed (stress s1-datasets-8)', async () => {
    const probe = vi.fn(async () => {});
    const reach = reachOver(probe);
    const { url } = mountImage(async () => '/api/datasets/ds/images/img?thumb=256');
    (await waitImg()).dispatchEvent(new Event('error'));
    const again = await until(() => url.mock.calls.length === 2 && target.querySelector('img'), 'the image again');
    expect([probe.mock.calls.length, reach.back, target.querySelector('.failed')]).toEqual([1, 0, null]);
    again.dispatchEvent(new Event('load'));
    await waitBox();
  });

  it('shows a broken file as failed after that one retry, and asks no more', async () => {
    const probe = vi.fn(async () => {});
    const reach = reachOver(probe);
    const { url } = mountImage(async () => '/api/datasets/ds/images/img?thumb=256');
    (await waitImg()).dispatchEvent(new Event('error'));
    const second = await until(() => url.mock.calls.length === 2 && target.querySelector('img'), 'the retry');
    second.dispatchEvent(new Event('error'));
    await waitFail();
    await until(() => probe.mock.calls.length === 2 && !reach.offline, 'the second check');
    await new Promise((r) => setTimeout(r, 20));
    flushSync();
    expect([reach.back, url.mock.calls.length, target.querySelector('.failed') !== null]).toEqual([0, 2, true]);
  });

  it('refetches on dataset revision change', async () => {
    const api = new MockApi('normal', 0);
    api.imageUrl = vi.fn(async () => '/api/datasets/ds/images/0?thumb=256');
    hub.api = api;
    const host = document.createElement('div');
    target = host;
    document.body.appendChild(host);
    cleanups.push(() => host.remove());
    const rev = signal(0);
    const view = fwRender(() => <DatasetImage datasetId="ds" imageId="0" rev={rev.get()} width={100} height={100} classes={['a']} />, host);
    cleanups.push(() => view.unmount());
    const src = () => target.querySelector('img')?.getAttribute('src');
    expect(await until(src, 'the image')).toBe('/api/datasets/ds/images/0?thumb=256');
    rev.set(2);
    await until(() => src()?.endsWith('&rev=2'), 'the new revision');
    expect(api.imageUrl).toHaveBeenCalledTimes(2);
  });

  it('strips src on retry or unmount so detached images stop loading (stress s1-datasets-2)', async () => {
    const { unmount } = mountImage(async () => '/api/datasets/ds/images/img?thumb=256');
    const first = await waitImg();
    first.dispatchEvent(new Event('error'));
    await waitFail();
    expect([first.isConnected, first.hasAttribute('src')]).toEqual([false, false]);
    target.querySelector<HTMLButtonElement>('button.retry')!.click();
    const second = await waitImg();
    expect(second).not.toBe(first);
    unmount();
    expect(second.hasAttribute('src')).toBe(false);
  });

  it('inside a button, retries instead of picking and updates/restores host aria-label', async () => {
    let fail = true;
    const { url } = mountImage(async () => { if (fail) throw new Error('offline'); return 'data:,a'; }, 'button');
    const onclick = vi.fn();
    document.body.addEventListener('click', onclick);
    cleanups.push(() => document.body.removeEventListener('click', onclick));
    target.setAttribute('aria-label', 'Use img_0004.jpg');
    const failed = await waitFail();
    expect([failed.querySelector('button'), failed.querySelector('[aria-hidden="true"].retry')]).toEqual([null, null]);
    expect(target.textContent).toContain('Image unavailable');
    expect(target.textContent).toContain('Retry');

    target.click();
    expect(onclick).not.toHaveBeenCalled();
    await until(() => url.mock.calls.length === 2 && target.querySelector('.failed'), 'a second attempt');
    expect(target.getAttribute('aria-label')).toBe('Use img_0004.jpg: image unavailable, activate to retry');

    target.querySelector<HTMLElement>('.retry')!.click();
    expect(onclick).not.toHaveBeenCalled();
    await until(() => url.mock.calls.length === 3 && target.querySelector('.failed'), 'a third attempt');

    fail = false;
    target.click();
    await until(() => !target.querySelector('.failed'), 'the recovery');
    expect(target.getAttribute('aria-label')).toBe('Use img_0004.jpg');
  });
});
