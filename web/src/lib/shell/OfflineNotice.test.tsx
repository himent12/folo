// @vitest-environment happy-dom
import { flush, signal } from 'fw';
import { afterEach, describe, expect, it, vi } from 'vitest';
import { hub } from '$lib/api/index';
import { parse, router } from '$lib/router';
import OfflineNotice from './OfflineNotice';
import { mountShell, saveHub, teardownShell } from './testHelpers.testing';

afterEach(teardownShell);

const mountNotice = () => mountShell(() => <OfflineNotice />).target;
const mountInHeader = () =>
  mountShell(() => (
    <header>
      <OfflineNotice />
      <div class="actions"><button type="button" class="search">Search</button></div>
    </header>
  )).target;

describe('OfflineNotice', () => {
  it('keeps an empty live region mounted while online with no visible actions', () => {
    saveHub();
    vi.spyOn(hub, 'offline', 'get').mockReturnValue(false);
    router.route = parse('#/runs');
    const el = mountNotice();
    expect(el.querySelector('.notice')?.classList.contains('idle')).toBe(true);
    expect(el.querySelector('[role="status"]')?.textContent).toBe('');
    expect(el.querySelector('.actions')).toBeNull();
  });

  it('shows Retry and Settings outside the live region when offline, and hides Settings on /settings', () => {
    saveHub();
    vi.spyOn(hub, 'offline', 'get').mockReturnValue(true);
    vi.spyOn(hub, 'refused', 'get').mockReturnValue(null);
    router.route = parse('#/runs');
    const el = mountNotice();

    const status = el.querySelector('[role="status"]')!;
    const retry = el.querySelector<HTMLButtonElement>('button.action')!;
    const settings = el.querySelector<HTMLAnchorElement>('a.action')!;
    expect([el.querySelector('.long')?.textContent, el.querySelector('.short')?.textContent]).toEqual(["Can't reach folo serve. Retrying…", 'Offline']);
    expect([retry.textContent?.trim(), settings.textContent?.trim(), settings.getAttribute('href')]).toEqual(['Retry', 'Settings', '#/settings?section=connection']);
    expect([status.contains(retry), status.contains(settings)]).toEqual([false, false]);

    router.route = parse('#/settings'); flush();
    expect(el.querySelector('a.action')).toBeNull();
    expect(el.querySelector<HTMLButtonElement>('button.action')?.textContent?.trim()).toBe('Retry');

    router.route = parse('#/datasets'); flush();
    expect(el.querySelector<HTMLAnchorElement>('a.action')?.getAttribute('href')).toBe('#/settings?section=connection');
  });

  it('keeps keyboard focus on Retry during hub.connect(), guards duplicates, and hands focus off on recovery', async () => {
    saveHub();
    const offline = signal(true);
    vi.spyOn(hub, 'offline', 'get').mockImplementation(() => offline.get());
    vi.spyOn(hub, 'refused', 'get').mockReturnValue(null);
    let resolveConnect!: () => void;
    const connect = vi.spyOn(hub, 'connect').mockImplementation(() => new Promise<void>((r) => { offline.set(false); resolveConnect = r; }));

    router.route = parse('#/runs');
    const el = mountInHeader();
    const retry = el.querySelector<HTMLButtonElement>('.notice button.action')!;
    retry.focus(); retry.click(); flush();

    expect(connect).toHaveBeenCalledTimes(1);
    expect([el.querySelector('.notice')?.classList.contains('idle'), retry.disabled, retry.getAttribute('aria-disabled'), retry.getAttribute('aria-busy'), retry.textContent?.trim()]).toEqual([false, false, 'true', 'true', 'Retrying…']);
    expect(document.activeElement).toBe(retry);

    retry.click();
    expect(connect).toHaveBeenCalledTimes(1);

    offline.set(true); resolveConnect(); await Promise.resolve(); flush();
    expect([el.querySelector('.notice')?.classList.contains('idle'), retry.hasAttribute('aria-disabled'), retry.hasAttribute('aria-busy'), retry.textContent?.trim()]).toEqual([false, false, false, 'Retry']);
    expect(document.activeElement).toBe(retry);

    retry.click(); flush(); resolveConnect(); await Promise.resolve(); flush();
    expect([el.querySelector('.notice')?.classList.contains('idle'), el.querySelector('.notice .actions')]).toEqual([true, null]);
    expect(document.activeElement).toBe(el.querySelector('button.search'));
  });

  it('preserves refusal wording across Retry while hub.connect() clears hub.refused mid-probe', async () => {
    saveHub();
    const offline = signal(true), refused = signal<string | null>('This server refuses access (403).');
    vi.spyOn(hub, 'offline', 'get').mockImplementation(() => offline.get());
    vi.spyOn(hub, 'refused', 'get').mockImplementation(() => refused.get());
    let resolveConnect!: () => void;
    vi.spyOn(hub, 'connect').mockImplementation(() => new Promise<void>((r) => { offline.set(false); refused.set(null); resolveConnect = r; }));

    router.route = parse('#/models');
    const el = mountNotice();
    const checkCopy = () => expect([el.querySelector('.long')?.textContent, el.querySelector('.short')?.textContent]).toEqual(['This server refuses access (403). Retrying…', 'Not connected']);
    checkCopy();
    expect(el.querySelector('a.action')?.getAttribute('href')).toBe('#/settings?section=connection');

    el.querySelector<HTMLButtonElement>('button.action')!.click(); flush();
    checkCopy();

    offline.set(true); refused.set('This server refuses access (403).');
    resolveConnect(); await Promise.resolve(); flush();
    checkCopy();
  });

  it('shows a recoverable Reload action for demo evaluation errors and slow demo loads (even while offline) and hands off focus on recovery', () => {
    saveHub();
    const offline = signal(false);
    vi.spyOn(hub, 'offline', 'get').mockImplementation(() => offline.get());
    router.route = parse('#/');
    const el = mountInHeader();
    expect(el.querySelector('.notice')?.classList.contains('idle')).toBe(true);

    offline.set(true); hub.demoSlow = true; flush();
    expect([el.querySelector('.notice')?.classList.contains('idle'), el.querySelector('.long')?.textContent, el.querySelector('.short')?.textContent]).toEqual([false, 'Demo data is taking a while to load.', 'Loading demo…']);
    expect([...el.querySelectorAll('.actions .action')].map((a) => a.textContent?.trim())).toEqual(['Reload']);

    const reloadBtn = el.querySelector<HTMLButtonElement>('.notice button.action')!;
    reloadBtn.focus(); expect(document.activeElement).toBe(reloadBtn);
    offline.set(false); hub.demoSlow = false; flush();
    expect(el.querySelector('.notice')?.classList.contains('idle')).toBe(true);
    expect(document.activeElement).toBe(el.querySelector('button.search'));

    hub.demoError = new SyntaxError('bad demo chunk'); flush();
    expect([el.querySelector('.notice')?.classList.contains('bad'), el.querySelector('.long')?.textContent, el.querySelector('.short')?.textContent]).toEqual([true, 'Demo data failed to load.', 'Demo failed']);
    expect([...el.querySelectorAll('.actions .action')].map((a) => a.textContent?.trim())).toEqual(['Reload']);

    hub.demoError = null; flush();
    expect(el.querySelector('.notice')?.classList.contains('idle')).toBe(true);
  });
});
