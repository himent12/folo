// @vitest-environment happy-dom
import { signal } from 'fw';
import { afterEach, describe, expect, it, vi } from 'vitest';
import { hub } from '$lib/api/index';
import type { Run } from '$lib/api/types';
import { router } from '$lib/router';
import { tabHistory, type TabHistory } from '$lib/tabHistory.testing';
import { keyPrefs } from '$lib/ui/keyPrefs';
import { rowNav } from '$lib/ui/rowNav';
import { groupResults, highlight, highlightItem, rank, type Item, type Rankable } from './commandPalette/scoring';
import { dock, holdDock } from './dock';
import { entryState, installEntryMemory, restoringScroll, returnedToPosition } from './entryMemory';
import { mainNav, tabNav, tabOf } from './nav';
import { focusRoute, holdRouteFocus, isNewPage, landOn, routeFocusTarget } from './routeFocus';
import { runEndMessage, runEnds } from './RunWatch';
import { backPath, G_CHORD_MS, gChord, installShortcuts, shortcutList, showShortcuts } from './shortcuts';
import { fireKey, hostEl, onShellTeardown, saveHub, stubMatchMedia, teardownShell } from './testHelpers.testing';

afterEach(teardownShell);

describe('command palette scoring & grouping', () => {
  it('ranks empty/entity/alias/id/word queries, invalidates mutations, highlights UTF-16 safely, and groups', () => {
    const items: (Rankable & { id: string })[] = [
      { id: 'nav-runs', group: 'Go to', label: 'Runs' },
      { id: 'theme', group: 'Actions', label: 'Switch theme (now dark)', match: ['Toggle theme'] },
      { id: 'act-train-shapes', group: 'Actions', label: 'New run on shapes', match: ['shapes', 'Train shapes'], scoped: true },
      { id: 'act-try-best', group: 'Actions', label: 'Open shapes-s-best in Playground', match: ['shapes-s-best', 'Playground shapes-s-best'], scoped: true },
      { id: 'ds-shapes', group: 'Datasets', label: 'shapes', scoped: true },
      { id: 'model-best', group: 'Models', label: 'shapes-s-best', scoped: true },
      { id: 'run-a', group: 'Runs', label: 'shapes long', entityId: 'run_8f5b', scoped: true },
      { id: 'ds-b', group: 'Datasets', label: 'bccd', entityId: 'ds_1d06', scoped: true },
      { id: 'nav-new', group: 'Actions', label: 'New training run' },
    ];
    const ids = (q: string) => rank(items, q).map((i) => i.id);
    expect([ids(''), ids('toggle theme')[0], ids('playground shapes-s')[0], ids('run_8f5b'), ids('8f5b'), ids('ds_1d'), ids('8f5'), ids('ntr'), ids('zzz')]).toEqual([
      ['nav-runs', 'theme', 'nav-new'], 'theme', 'act-try-best', ['run-a'], ['run-a'], ['ds-b'], [], ['nav-new'], [],
    ]);
    const r = ids('shapes');
    expect([r.indexOf('ds-shapes'), r.indexOf('model-best') < r.indexOf('act-try-best')]).toEqual([0, true]);

    const dynamic: (Rankable & { id: string })[] = [{ id: 'a', group: 'Runs', label: 'alpha-baseline', entityId: 'run_1111', scoped: true }];
    expect(rank(dynamic, 'alpha').map((x) => x.id)).toEqual(['a']);
    dynamic[0]!.label = 'gamma-tuned'; dynamic[0]!.match = ['special-alias'];
    expect([rank(dynamic, 'alpha'), rank(dynamic, 'gamma').map((x) => x.id), rank(dynamic, 'special').map((x) => x.id)]).toEqual([[], ['a'], ['a']]);

    expect([highlight('shapes s', 'shapes-small').filter((x) => x.m).map((x) => x.s), highlight('', 'x'), highlight('x', '')]).toEqual([['shapes', 's'], [{ s: 'x', m: false }], []]);
    expect([highlight('a', 'İabc').map((p) => p.s).join(''), highlightItem('a', { group: 'Runs', label: 'İ a' }).map((p) => p.s).join('')]).toEqual(['İabc', 'İ a']);

    const stub = (id: string, group: string, describes?: boolean) => ({ id, group, label: id, describes, run: () => {} }) as unknown as Item;
    const grouped = groupResults([stub('act-1', 'Actions', true), stub('ds-1', 'Datasets'), stub('act-2', 'Actions', true)]);
    expect([grouped.map((g) => g.group), grouped.flatMap((g) => g.items.map((x) => [x.item.id, x.n]))]).toEqual([['Datasets', 'Actions'], [['ds-1', 0], ['act-1', 1], ['act-2', 2]]]);
  });
});

describe('dock, nav, RunWatch, and routeFocus', () => {
  it('handles dock holds, nav tab mapping, runEnd transitions, and routeFocus/holdRouteFocus', async () => {
    const docked = () => document.documentElement.hasAttribute('data-dock');
    const a = holdDock(), b = holdDock(); onShellTeardown(() => { a(); b(); });
    a(); expect(docked()).toBe(true); b(); expect(docked()).toBe(false);
    const action = dock(hostEl('div')); onShellTeardown(() => action.destroy());
    expect([docked(), /px$/.test(document.documentElement.style.getPropertyValue('--dock-h'))]).toEqual([true, true]);
    action.destroy(); expect([docked(), document.documentElement.style.getPropertyValue('--dock-h')]).toEqual([false, '']);

    expect([mainNav.every((n) => tabNav.some((t) => t.id === tabOf(n.id))), tabOf('benchmarks')]).toEqual([true, 'models']);
    const run = (id: string, status: Run['status'], extra: Partial<Run> = {}) => ({ id, name: id, status, epoch: 23, epochs: 100, error: null, best: null, ...extra }) as unknown as Run;
    expect(runEnds([run('a', 'running'), run('b', 'running'), run('c', 'stopping')], [run('a', 'completed'), run('b', 'failed', { error: 'boom' }), run('c', 'failed', { error: 'the GPU ran out of memory' })]).map((e) => [e.run.id, e.kind])).toEqual([['a', 'completed'], ['b', 'failed'], ['c', 'oom']]);
    expect(runEnds([run('a', 'running'), run('b', 'queued')], [run('a', 'stopped'), run('b', 'failed')])).toEqual([]);
    expect(runEndMessage({ kind: 'completed', run: run('a', 'completed', { best: { epoch: 3, map50_95: 0.00042 } }) }).detail).toEqual(['Finished training', 'best mAP50-95 0.00042 at epoch 3']);

    expect([isNewPage('/runs', '/runs/run_7d1e'), isNewPage('/runs', '/runs')]).toEqual([true, false]);
    const mkMain = (html: string) => { const el = hostEl('main'); el.tabIndex = -1; el.innerHTML = html; return el; };
    const m1 = mkMain('<h1 tabindex="-1" data-route-focus>Settings</h1><h2 id="u" tabindex="-1">Units</h2>');
    const u = m1.querySelector<HTMLElement>('#u')!; landOn(u);
    const scrollTo = vi.spyOn(window, 'scrollTo').mockImplementation(() => {});
    expect([routeFocusTarget(m1) === u, focusRoute(m1) === u, document.activeElement === u, scrollTo.mock.calls.length]).toEqual([true, true, true, 0]);
    const m2 = mkMain('<div aria-busy="true">Loading</div>');
    onShellTeardown(holdRouteFocus(m2));
    m2.innerHTML = '<h1 tabindex="-1" data-route-focus>Loaded</h1>';
    await new Promise((r) => setTimeout(r, 0));
    expect(document.activeElement?.textContent).toBe('Loaded');
    const m3 = mkMain('<h1 tabindex="-1" data-route-focus>Model</h1><button>Retry</button>');
    onShellTeardown(holdRouteFocus(m3));
    const btn = m3.querySelector('button')!; btn.focus();
    m3.querySelector('h1')!.replaceWith(Object.assign(document.createElement('h1'), { textContent: 'X', tabIndex: -1 }));
    await new Promise((r) => setTimeout(r, 0));
    expect(document.activeElement).toBe(btn);
  });
});

describe('entryMemory & shortcuts', () => {
  it('restores scroll on traverse/held screens, validates stored shapes, and scopes entryState', async () => {
    vi.useFakeTimers(); sessionStorage.clear(); saveHub();
    const tab: TabHistory = tabHistory(); router.go('/', { replace: true });
    let height = 5000, y = 0;
    const scroll = (to: number) => { y = to; window.dispatchEvent(new Event('scroll')); };
    vi.spyOn(window, 'scrollY', 'get').mockImplementation(() => y);
    vi.spyOn(window, 'scrollTo').mockImplementation(((_x: number, to: number) => scroll(Math.min(to, Math.max(0, height - window.innerHeight)))) as typeof window.scrollTo);
    vi.spyOn(document.documentElement, 'scrollHeight', 'get').mockImplementation(() => height);
    let uninstall = installEntryMemory(); onShellTeardown(() => uninstall());
    const settle = () => vi.advanceTimersByTimeAsync(1), frames = (n: number) => vi.advanceTimersByTimeAsync(n * 16);
    const reload = (entries: unknown) => { sessionStorage.setItem('folo.entries', JSON.stringify(entries)); uninstall(); uninstall = installEntryMemory(); };

    router.go('/runs'); scroll(1200); router.go('/datasets/ds_1'); scroll(0);
    const loading = signal(true); onShellTeardown(router.holdWhile(() => loading.get()));
    tab.back(); await settle();
    expect([router.route.path, restoringScroll()]).toEqual(['/datasets/ds_1', true]);
    loading.set(false); height = 900; await frames(2); height = 5000; await frames(2);
    expect([router.route.path, window.scrollY, returnedToPosition()]).toEqual(['/runs', 1200, true]);
    focusRoute(document.body); await frames(40); expect([restoringScroll(), window.scrollY]).toEqual([false, 1200]);

    router.go('/models'); tab.back(); await settle();
    window.dispatchEvent(new Event('wheel')); expect(restoringScroll()).toBe(false);
    reload([[router.entry, { y: 'bad' }]]); expect(restoringScroll()).toBe(false);
    reload([[router.entry, { y: 640 }]]); await frames(40); expect([window.scrollY, returnedToPosition()]).toEqual([640, true]);

    hub.mode = 'live'; router.go('/runs');
    const picked = entryState<string[]>('runs.compare');
    picked.set(['run_1']);
    const url = vi.spyOn(hub, 'serverUrl', 'get').mockReturnValue('http://other:7878');
    expect(picked.get()).toBeUndefined(); url.mockRestore();
    hub.mode = 'mock'; expect(picked.get()).toBeUndefined();
    picked.set(['run_3']); router.go('/runs/run_1'); tab.back(); await settle();
    expect(picked.get()).toEqual(['run_3']);
  });

  it('handles single-key prefs, Escape backPath, G-chord navigation/timeout/guards, and dialog isolation', () => {
    vi.useFakeTimers();
    const palette = vi.fn(), shortcuts = vi.fn(), onGChord = vi.fn();
    const uninstall = installShortcuts({ palette, shortcuts, gChord: onGChord }); onShellTeardown(uninstall);
    const go = vi.spyOn(router, 'go').mockImplementation(() => {});
    const key = (k: string, init: KeyboardEventInit = {}, el: EventTarget = window) => fireKey(el, k, init);

    key('?'); key('n'); expect([shortcuts.mock.calls.length, go.mock.calls[0]]).toEqual([1, ['/runs/new']]);
    keyPrefs.singleKeys = false; shortcuts.mockClear(); go.mockClear();
    for (const k of ['?', 'n', 'g']) key(k);
    expect([shortcuts.mock.calls.length, go.mock.calls.length, gChord.get()]).toEqual([0, 0, false]);
    key('k', { ctrlKey: true }); showShortcuts(); expect([palette.mock.calls.length, shortcuts.mock.calls.length]).toEqual([1, 1]);

    const t = hostEl('table'); t.innerHTML = '<tbody><tr data-row data-id="r0"><td>r0</td></tr><tr data-row data-id="r1"><td>r1</td></tr></tbody>';
    const rows = [...t.querySelectorAll<HTMLTableRowElement>('tr')], nav = rowNav(t); onShellTeardown(() => nav.destroy());
    rows[0]!.focus(); key('j', {}, rows[0]!); expect(document.activeElement).toBe(rows[0]);
    key('ArrowDown', {}, rows[0]!); expect(document.activeElement).toBe(rows[1]); t.remove();

    keyPrefs.singleKeys = true;
    vi.spyOn(router, 'route', 'get').mockReturnValue({ name: 'run', params: { id: 'r' }, query: new URLSearchParams(), path: '/runs/r' });
    key('Escape'); expect(go).toHaveBeenCalledWith('/runs'); go.mockClear();
    const pop = hostEl('div'); pop.className = 'info-pop open'; key('Escape'); expect(go).not.toHaveBeenCalled(); pop.remove();

    key('g'); key('R', { shiftKey: true }); expect([gChord.get(), go.mock.calls[0]]).toEqual([false, ['/runs']]);
    key('g'); vi.advanceTimersByTime(G_CHORD_MS); expect(gChord.get()).toBe(false);
    key('g'); key('Escape'); expect(gChord.get()).toBe(false);
    const dlg = hostEl('dialog'); dlg.setAttribute('open', ''); palette.mockClear();
    key('k', { ctrlKey: true }); expect(palette).not.toHaveBeenCalled();
    dlg.className = 'shortcuts'; key('k', { ctrlKey: true }); expect(palette).toHaveBeenCalledTimes(1);
    dlg.remove();

    expect(['run', 'model', 'label-job', 'settings'].map((name) => backPath({ name }))).toEqual(['/runs', '/models', '/datasets/label', null]);
    expect(shortcutList).toEqual(expect.arrayContaining([expect.objectContaining({ keys: 'B', group: 'Charts', single: true })]));
    stubMatchMedia((q) => q.includes('hover: none')); shortcuts.mockClear();
    key('?'); showShortcuts(); expect(shortcuts).not.toHaveBeenCalled();
    uninstall(); expect(gChord.get()).toBe(false);
  });
});
