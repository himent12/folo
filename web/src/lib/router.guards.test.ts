// @vitest-environment happy-dom
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { router, type NavigationGuard } from './router';
import { tabHistory, type TabHistory } from './tabHistory.testing';

const JOB = '/datasets/label/lb_1';

describe('router guards', () => {
  let tab: TabHistory;
  const cleanups: (() => void)[] = [];
  const addGuard = (g: NavigationGuard) => {
    const off = router.guard(g);
    cleanups.push(off);
    return off;
  };
  const hold = () => {
    const held: { to: string; proceed: () => void }[] = [];
    const off = addGuard((to, proceed) => { held.push({ to: to.path, proceed }); return false; });
    return { held, off };
  };

  beforeEach(() => {
    tab = tabHistory();
    router.go('/', { replace: true });
    router.go('/datasets');
    router.go(`${JOB}?image=3`);
  });

  afterEach(() => {
    while (cleanups.length) {
      try { cleanups.pop()!(); } catch { /* keep draining */ }
    }
    vi.restoreAllMocks();
    vi.useRealTimers();
  });

  it('holds router.go and replace, continuing when the page proceeds', () => {
    const { held } = hold();
    router.go('/runs');
    expect([router.route.path, location.hash, held.map((h) => h.to)]).toEqual([JOB, `#${JOB}?image=3`, ['/runs']]);
    held[0]!.proceed();
    expect(router.route.path).toBe('/runs');
    expect(tab.hashes()).toEqual(['#/', '#/datasets', `#${JOB}?image=3`, '#/runs']);

    router.go(`${JOB}?image=3`, { replace: true });
    held.at(-1)!.proceed();
    router.go(`${JOB}?image=4`, { replace: true });
    expect(router.route.query.get('image')).toBe('3');
    held.at(-1)!.proceed();
    expect(router.route.query.get('image')).toBe('4');
    expect(tab.hashes()).toEqual(['#/', '#/datasets', `#${JOB}?image=3`, `#${JOB}?image=4`]);
  });

  it('holds a followed link and continues to it when the page proceeds', async () => {
    const { held } = hold();
    tab.follow('#/runs');
    await tab.settle();
    expect([router.route.path, location.hash, held.map((h) => h.to)]).toEqual([JOB, `#${JOB}?image=3`, ['/runs']]);
    held[0]!.proceed();
    await tab.settle();
    expect([router.route.path, location.hash, tab.at()]).toEqual(['/runs', '#/runs', 3]);
    expect(tab.hashes()).toEqual(['#/', '#/datasets', `#${JOB}?image=3`, '#/runs']);
  });

  it('holds Back without losing history; dropping keeps the tab in place, letting go allows Back/Forward', async () => {
    const { held, off } = hold();
    tab.back();
    await tab.settle();
    expect([held.map((h) => h.to), router.route.path, location.hash, tab.at()]).toEqual([['/datasets'], JOB, `#${JOB}?image=3`, 2]);
    expect(tab.hashes()).toEqual(['#/', '#/datasets', `#${JOB}?image=3`]);

    off();
    tab.back();
    await tab.settle();
    expect(router.route.path).toBe('/datasets');
    tab.forward();
    await tab.settle();
    expect([router.route.path, router.route.query.get('image')]).toEqual([JOB, '3']);
  });

  it('continues a held Back by travelling there, two entries back too', async () => {
    const { held } = hold();
    history.go(-2);
    await tab.settle();
    expect([held.map((h) => h.to), router.route.path, tab.at()]).toEqual([['/'], JOB, 2]);
    held[0]!.proceed();
    await tab.settle();
    expect([router.route.path, location.hash, tab.at()]).toEqual(['/', '#/', 0]);
    expect(tab.hashes()).toEqual(['#/', '#/datasets', `#${JOB}?image=3`]);
    tab.forward();
    await tab.settle();
    expect([held.map((h) => h.to), router.route.path, tab.at()]).toEqual([['/', '/datasets'], '/', 0]);
  });

  it('goes through with a held Back released before arrival, and queues follow-up go calls', async () => {
    let asked = 0;
    let off = addGuard((_to, proceed) => (asked++ ? true : (queueMicrotask(proceed), false)));
    tab.back();
    await tab.settle();
    expect([router.route.path, location.hash, tab.at()]).toEqual(['/datasets', '#/datasets', 1]);
    expect(tab.hashes()).toEqual(['#/', '#/datasets', `#${JOB}?image=3`]);

    asked = 0;
    off();
    off = addGuard((_to, proceed) => (asked++ ? true : (queueMicrotask(() => (proceed(), router.go('/models'))), false)));
    tab.back();
    await tab.settle();
    expect([router.route.path, location.hash]).toEqual(['/models', '#/models']);

    off();
    let seenHash = '';
    const off3 = addGuard((to) => {
      queueMicrotask(() => {
        seenHash = location.hash;
        off3();
        router.go(to.path);
      });
      return false;
    });
    tab.back();
    await tab.settle();
    expect([seenHash, router.route.path, location.hash]).toEqual(['#/', '/', '#/']);
  });

  it('holds Back to an entry from before the app kept places, wherever that entry is', async () => {
    vi.restoreAllMocks();
    router.go(`${JOB}?image=3`, { replace: true });
    tab = tabHistory(['#/datasets']);
    const { held } = hold();
    vi.useFakeTimers();
    tab.back();
    await vi.advanceTimersByTimeAsync(1200);
    vi.useRealTimers();
    expect([held.map((h) => h.to), router.route.path, location.hash]).toEqual([['/datasets'], JOB, `#${JOB}?image=3`]);
    held[0]!.proceed();
    await tab.settle();
    expect([router.route.path, location.hash]).toEqual(['/datasets', '#/datasets']);
  });

  it('lets everything through once the guard is removed, or while it says yes', async () => {
    const off = addGuard(() => true);
    router.go('/models');
    expect(router.route.path).toBe('/models');
    off();
    hold().off();
    router.go('/runs');
    expect(router.route.path).toBe('/runs');
    tab.follow('#/settings');
    await tab.settle();
    expect(router.route.path).toBe('/settings');
    tab.back();
    await tab.settle();
    expect(router.route.path).toBe('/runs');
  });

  it('does not re-run guards when popstate and hashchange both fire for a non-canonical hash', async () => {
    const seen: string[] = [];
    addGuard((to) => (seen.push(`${to.path}?${String(to.query)}`), true));
    tab.follow('#/runs?q=hello%20world');
    await tab.settle();
    window.dispatchEvent(new HashChangeEvent('hashchange'));
    await tab.settle();
    expect([router.route.name, router.route.query.get('q'), seen]).toEqual(['runs', 'hello world', ['/runs?q=hello+world']]);
  });

  it('chains multiple simultaneous navigation guards sequentially when an earlier guard holds and proceeds', () => {
    const log: string[] = [];
    let proceed1!: () => void;
    let proceed2!: () => void;
    addGuard((_to, p) => (log.push('g1'), (proceed1 = p), false));
    addGuard((_to, p) => (log.push('g2'), (proceed2 = p), false));
    router.go('/runs');
    expect([log, router.route.path]).toEqual([['g1'], JOB]);
    proceed1();
    expect([log, router.route.path]).toEqual([['g1', 'g2'], JOB]);
    proceed2();
    expect(router.route.path).toBe('/runs');
  });
});
