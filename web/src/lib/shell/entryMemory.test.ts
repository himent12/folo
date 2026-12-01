// @vitest-environment happy-dom
// Per-history-entry scroll restoration and server-scoped entryState across Back/Forward and reloads.
import { signal } from 'fw';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { hub } from '$lib/api/index';
import { router } from '$lib/router';
import { tabHistory, type TabHistory } from '$lib/tabHistory.testing';
import { entryState, installEntryMemory, restoringScroll, returnedToPosition } from './entryMemory';
import { focusRoute } from './routeFocus';
import { onShellTeardown, saveHub, teardownShell } from './testHelpers.testing';

describe('entryMemory', () => {
  let tab: TabHistory, uninstall: () => void, height = 5000, y = 0;

  const scroll = (to: number) => { y = to; window.dispatchEvent(new Event('scroll')); };
  const settle = () => vi.advanceTimersByTimeAsync(1);
  const frames = (n: number) => vi.advanceTimersByTimeAsync(n * 16);

  beforeEach(() => {
    vi.useFakeTimers();
    sessionStorage.clear();
    saveHub();
    tab = tabHistory();
    router.go('/', { replace: true });
    height = 5000; y = 0;
    vi.spyOn(window, 'scrollY', 'get').mockImplementation(() => y);
    vi.spyOn(window, 'scrollTo').mockImplementation(((_x: number, to: number) => scroll(Math.min(to, Math.max(0, height - window.innerHeight)))) as typeof window.scrollTo);
    vi.spyOn(document.documentElement, 'scrollHeight', 'get').mockImplementation(() => height);
    uninstall = installEntryMemory();
    onShellTeardown(() => uninstall());
  });
  afterEach(teardownShell);

  it('brings an entry back to its scroll on Back and Forward, once the page is tall enough', async () => {
    router.go('/runs'); scroll(1200);
    router.go('/runs/run_1'); scroll(0); scroll(700);

    height = 900; tab.back(); await settle();
    expect([router.route.path, restoringScroll()]).toEqual(['/runs', true]);
    height = 5000; await frames(2); expect(window.scrollY).toBe(1200);
    await frames(40); expect(restoringScroll()).toBe(false);

    tab.forward(); await settle(); await frames(40);
    expect(window.scrollY).toBe(700);
  });

  it("waits for the entry's own screen while the one before is held on display, and route focus keeps it (review R3)", async () => {
    router.go('/runs'); scroll(600);
    router.go('/datasets/ds_1'); scroll(0);

    const loading = signal(true);
    const release = router.holdWhile(() => loading.get());
    onShellTeardown(release);
    tab.back(); await settle();
    expect(router.route.path).toBe('/datasets/ds_1');
    await frames(60);
    expect([restoringScroll(), window.scrollY]).toEqual([true, 0]);

    loading.set(false); height = 900;
    expect(router.route.path).toBe('/runs');
    await frames(2); height = 5000; await frames(2);
    expect(window.scrollY).toBe(600);
    focusRoute(document.body);
    expect(window.scrollY).toBe(600);
    await frames(40);
    expect([restoringScroll(), window.scrollY]).toEqual([false, 600]);
  });

  it('gives way to the user, and starts a new entry at a place an old one had with nothing kept', async () => {
    router.go('/runs'); const runs = router.entry; scroll(1200);
    router.go('/models'); tab.back(); await settle();
    window.dispatchEvent(new Event('wheel'));
    expect(restoringScroll()).toBe(false);

    router.go('/models'); scroll(400); tab.back(); await settle();
    router.go('/settings'); expect(router.entry).toBe(runs + 1);
    tab.back(); await settle(); tab.forward(); await settle(); await frames(40);
    expect(window.scrollY).toBe(0);
  });

  it('keeps no screen value from another server: its ids are not the one in use (review R4)', () => {
    hub.mode = 'live';
    router.go('/runs');
    const picked = entryState<string[]>('runs.compare');
    picked.set(['run_1', 'run_2']);
    expect(picked.get()).toEqual(['run_1', 'run_2']);
    const url = vi.spyOn(hub, 'serverUrl', 'get').mockReturnValue('http://other:7878');
    expect(picked.get()).toBeUndefined();
    picked.set(['run_9']);
    url.mockRestore();
    expect(picked.get()).toBeUndefined();
    hub.mode = 'mock';
    expect(picked.get()).toBeUndefined();
  });

  it('keeps a screen value with its entry', async () => {
    router.go('/runs');
    const picked = entryState<string[]>('runs.compare');
    expect(picked.get()).toBeUndefined();
    picked.set(['run_1', 'run_2']);
    router.go('/runs/run_1'); expect(picked.get()).toBeUndefined();
    tab.back(); await settle();
    expect(picked.get()).toEqual(['run_1', 'run_2']);
  });

  it('reads back only entries of the shape it writes', async () => {
    const at = router.entry;
    const reload = (entries: unknown) => {
      sessionStorage.setItem('folo.entries', JSON.stringify(entries));
      uninstall();
      uninstall = installEntryMemory();
    };
    reload([[at, 5], ['a', {}]]); expect(() => scroll(400)).not.toThrow();
    reload([[at, { y: 'x' }]]); expect(restoringScroll()).toBe(false);
    reload({ [at]: { y: 300 } }); expect(restoringScroll()).toBe(false);
    reload([[at + 1, { y: 300, state: [] }], [at, { y: 640 }], [at + 2, null]]);
    await frames(40);
    expect(window.scrollY).toBe(640);
  });

  it('says when the entry on display was come back to with a position kept for it, after the restore too', async () => {
    router.go('/settings?section=units'); expect(returnedToPosition()).toBe(false);
    scroll(2000); router.go('/runs'); tab.back(); await settle();
    expect(returnedToPosition()).toBe(true);
    await frames(40);
    expect([restoringScroll(), returnedToPosition()]).toEqual([false, true]);

    router.go('/settings?section=about'); expect(returnedToPosition()).toBe(false);
    scroll(0); router.go('/runs'); tab.back(); await settle();
    expect(returnedToPosition()).toBe(false);

    scroll(900); uninstall();
    sessionStorage.setItem('folo.entries', JSON.stringify([[router.entry, { y: 900 }]]));
    uninstall = installEntryMemory();
    expect(returnedToPosition()).toBe(true);
  });
});
