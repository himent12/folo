// @vitest-environment happy-dom
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { retryFailedStyles, watchFailedStyles } from './failedStyles';

const settings = (window as unknown as { happyDOM: { settings: { handleDisabledFileLoadingAsSuccess: boolean } } }).happyDOM.settings;
const network = (up: boolean) => void (settings.handleDisabledFileLoadingAsSuccess = up);

function link(href: string) {
  const l = document.createElement('link');
  l.rel = 'stylesheet';
  l.crossOrigin = '';
  l.setAttribute('nonce', 'n0');
  l.href = href;
  document.head.appendChild(l);
  return l;
}
const loaded = new WeakSet<Element>();
document.addEventListener('load', (e) => void loaded.add(e.target as Element), true);
const sheets = () =>
  [...document.head.querySelectorAll<HTMLLinkElement>('link[rel=stylesheet]')].map((l) => `${l.href.replace('http://x/assets/', '')}${loaded.has(l) ? '' : ' (failed)'}`);

describe('failed stylesheets', () => {
  let stop = () => {};
  beforeEach(() => void vi.spyOn(process.stderr, 'write').mockImplementation(() => true));
  afterEach(() => {
    stop();
    stop = () => {};
    document.head.replaceChildren();
    network(false);
    vi.restoreAllMocks();
  });

  it('asks again for a failed stylesheet in place with its attributes, preserving order', async () => {
    stop = watchFailedStyles();
    network(true); link('http://x/assets/index-1.css');
    network(false); const dead = link('http://x/assets/shared-1.css');
    network(true); link('http://x/assets/Overview-1.css');
    expect(sheets()).toEqual(['index-1.css', 'shared-1.css (failed)', 'Overview-1.css']);
    await retryFailedStyles();
    expect(sheets()).toEqual(['index-1.css', 'shared-1.css', 'Overview-1.css']);
    const again = document.head.querySelectorAll('link')[1]!;
    expect(again).not.toBe(dead);
    expect(again.isConnected && !dead.isConnected).toBe(true);
    const attrs = (el: Element) => el.getAttributeNames().map((n) => `${n}=${el.getAttribute(n)}`).sort();
    expect(attrs(again)).toEqual(attrs(dead));
    await retryFailedStyles();
    expect(document.head.querySelectorAll('link')[1]).toBe(again);
  });

  it('never rejects on failed retry, retries later, deduplicates concurrent retries, and ignores non-stylesheets', async () => {
    stop = watchFailedStyles();
    network(true); link('http://x/assets/index-2.css');
    network(false); link('http://x/assets/shared-2.css');
    network(true); link('http://x/assets/Settings-2.css');
    network(false);
    await expect(retryFailedStyles()).resolves.toBeUndefined();
    expect(sheets()).toEqual(['index-2.css', 'shared-2.css (failed)', 'Settings-2.css']);
    network(true);
    await expect(retryFailedStyles()).resolves.toBeUndefined();
    expect(sheets()).toEqual(['index-2.css', 'shared-2.css', 'Settings-2.css']);

    network(false); link('http://x/assets/shared-3.css');
    network(true);
    await Promise.all([retryFailedStyles(), retryFailedStyles()]);
    expect(sheets()).toEqual(['index-2.css', 'shared-2.css', 'Settings-2.css', 'shared-3.css']);

    const icon = document.createElement('link');
    icon.rel = 'icon';
    icon.href = 'http://x/favicon.svg';
    document.head.appendChild(icon);
    icon.dispatchEvent(new Event('error'));
    await expect(retryFailedStyles()).resolves.toBeUndefined();
    expect(document.head.lastElementChild).toBe(icon);
  });
});
