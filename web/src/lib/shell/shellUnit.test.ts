// @vitest-environment happy-dom
// Shell unit tests: palette scoring/grouping, dock, nav, RunWatch ends, routeFocus, entryMemory, and shortcuts.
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
  const items: (Rankable & { id: string })[] = [
    { id: 'nav-runs', group: 'Go to', label: 'Runs' },
    { id: 'theme', group: 'Actions', label: 'Switch theme (now dark)', match: ['Toggle theme'] },
    { id: 'act-train-shapes', group: 'Actions', label: 'New run on shapes', match: ['shapes', 'Train shapes'], scoped: true },
    { id: 'act-try-best', group: 'Actions', label: 'Open shapes-s-best in Playground', match: ['shapes-s-best', 'Playground shapes-s-best'], scoped: true },
    { id: 'ds-shapes', group: 'Datasets', label: 'shapes', scoped: true },
    { id: 'model-best', group: 'Models', label: 'shapes-s-best', scoped: true },
  ];
  const ids = (q: string) => rank(items, q).map((i) => i.id);

  it('ranks empty/entity/alias/id/word queries, invalidates mutated cache, highlights UTF-16 safely, and groups results', () => {
    expect(ids('')).toEqual(['nav-runs', 'theme']);
    const r = ids('shapes');
    expect([r.indexOf('ds-shapes'), r.includes('act-train-shapes'), r.indexOf('model-best') < r.indexOf('act-try-best')]).toEqual([0, true, true]);
    expect([ids('toggle theme')[0], ids('playground shapes-s')[0], ids('new run on sha')[0], ids('zzz')]).toEqual(['theme', 'act-try-best', 'act-train-shapes', []]);

    const withIds = [
      ...items,
      { id: 'run-a', group: 'Runs', label: 'shapes long', entityId: 'run_8f5b', scoped: true },
      { id: 'run-b', group: 'Runs', label: 'bccd baseline', entityId: 'run_7b01', scoped: true },
      { id: 'ds-b', group: 'Datasets', label: 'bccd', entityId: 'ds_1d06', scoped: true },
    ];
    const rId = (q: string) => rank(withIds, q).map((i) => i.id);
    expect([rId('run_8f5b'), rId('RUN_8F5B '), rId('8f5b'), rId('ds_1d'), rId('8f5'), rId('b01')]).toEqual([['run-a'], ['run-a'], ['run-a'], ['ds-b'], [], []]);
    expect(rank([...withIds, { id: 'model-x', group: 'Models', label: 'run_8f5b', scoped: true }], 'run_8f5b').map((i) => i.id)).toEqual(['run-a', 'model-x']);

    const more: (Rankable & { id: string })[] = [
      ...items,
      { id: 'act-try-five', group: 'Actions', label: 'Open shapes-five-n-best in Playground', match: ['shapes-five-n-best'], scoped: true },
      { id: 'act-train-five', group: 'Actions', label: 'New run on shapes-five', match: ['shapes-five'], scoped: true },
      { id: 'ds-five', group: 'Datasets', label: 'shapes-five', scoped: true },
      { id: 'ds-small', group: 'Datasets', label: 'shapes-small', scoped: true },
      { id: 'set-cloud', group: 'Settings', label: 'Cloud', match: ['Cloud compute'], scoped: true },
      { id: 'nav-new', group: 'Actions', label: 'New training run' },
    ];
    const rMore = (q: string) => rank(more, q).map((i) => i.id);
    expect([rMore('cloud'), rMore('shapes s')[0], rMore('five').indexOf('ds-five') < rMore('five').indexOf('act-train-five'), rMore('ntr')]).toEqual([['set-cloud'], 'ds-small', true, ['nav-new']]);

    const marked = (q: string, t: string) => highlight(q, t).filter((x) => x.m).map((x) => x.s);
    expect([marked('shapes s', 'shapes-small'), marked('small', 'shapes-small'), marked('cloud', 'Open shapes in Playground')]).toEqual([['shapes', 's'], ['small'], []]);
    expect([highlight('', 'shapes-small'), highlight('shapes', '')]).toEqual([[{ s: 'shapes-small', m: false }], []]);

    const dynamic: (Rankable & { id: string })[] = [
      { id: 'a', group: 'Runs', label: 'alpha-baseline', entityId: 'run_1111', scoped: true },
      { id: 'b', group: 'Runs', label: 'beta-baseline', entityId: 'run_2222', scoped: true },
    ];
    expect([rank(dynamic, 'alpha').map((x) => x.id), rank(dynamic, 'beta').map((x) => x.id)]).toEqual([['a'], ['b']]);
    dynamic[0]!.label = 'gamma-tuned'; dynamic[0]!.match = ['special-alias'];
    expect([rank(dynamic, 'alpha'), rank(dynamic, 'gamma').map((x) => x.id), rank(dynamic, 'special').map((x) => x.id)]).toEqual([[], ['a'], ['a']]);
    dynamic[0]!.match.push('pushed-alias');
    expect(rank(dynamic, 'pushed').map((x) => x.id)).toEqual(['a']);

    for (const label of ['İa', 'İ a', 'İabc']) {
      expect(highlight('a', label).map((p) => p.s).join('')).toBe(label);
      expect(highlightItem('a', { group: 'Runs', label }).map((p) => p.s).join('')).toBe(label);
    }

    const stub = (id: string, group: string, describes?: boolean) => ({ id, group, label: id, describes, run: () => {} }) as unknown as Item;
    const grouped = groupResults([stub('act-1', 'Actions', true), stub('ds-1', 'Datasets'), stub('act-2', 'Actions', true)]);
    expect(grouped.map((g) => g.group)).toEqual(['Datasets', 'Actions']);
    expect(grouped.flatMap((g) => g.items.map((x) => [x.item.id, x.n]))).toEqual([['ds-1', 0], ['act-1', 1], ['act-2', 2]]);
  });
});

describe('dock, nav, and RunWatch', () => {
  it('nests dock holds, publishes --dock-h, maps every section to a phone tab, and detects run end transitions', () => {
    const docked = () => document.documentElement.hasAttribute('data-dock');
    expect(docked()).toBe(false);
    const a = holdDock(), b = holdDock();
    onShellTeardown(() => { a(); b(); });
    expect(docked()).toBe(true);
    a(); a(); expect(docked()).toBe(true);
    b(); expect(docked()).toBe(false);
    const action = dock(hostEl('div'));
    onShellTeardown(() => action.destroy());
    expect([docked(), /px$/.test(document.documentElement.style.getPropertyValue('--dock-h'))]).toEqual([true, true]);
    action.destroy();
    expect([docked(), document.documentElement.style.getPropertyValue('--dock-h')]).toEqual([false, '']);

    for (const n of mainNav) expect(tabNav.some((t) => t.id === tabOf(n.id)), n.id).toBe(true);
    expect(tabOf('benchmarks')).toBe('models');

    const run = (id: string, status: Run['status'], extra: Partial<Run> = {}) =>
      ({ id, name: id, status, epoch: 23, epochs: 100, error: null, best: null, ...extra }) as unknown as Run;
    expect(runEnds(undefined, [run('a', 'completed')])).toEqual([]);
    expect(runEnds(
      [run('a', 'running'), run('b', 'running'), run('c', 'stopping'), run('d', 'running')],
      [run('a', 'completed'), run('b', 'failed', { error: 'boom' }), run('c', 'failed', { error: 'the GPU ran out of memory (wgpu backend: Out of Memory)' }), run('d', 'running')],
    ).map((e) => [e.run.id, e.kind])).toEqual([['a', 'completed'], ['b', 'failed'], ['c', 'oom']]);
    expect(runEnds([run('a', 'running'), run('b', 'queued'), run('c', 'completed')], [run('a', 'stopped'), run('b', 'failed'), run('c', 'completed')])).toEqual([]);
    expect(runEndMessage({ kind: 'completed', run: run('a', 'completed', { best: { epoch: 3, map50_95: 0.00042 } }) }).detail).toEqual(['Finished training', 'best mAP50-95 0.00042 at epoch 3']);
  });
});

describe('routeFocus', () => {
  const mkMain = (html: string) => { const el = hostEl('main'); el.tabIndex = -1; el.innerHTML = html; return el; };

  it('targets heading/landing/main, respects landOn without scrolling, and holds focus across loading swaps unless user moves it', async () => {
    expect([isNewPage('/runs', '/runs/run_7d1e'), isNewPage('/runs', '/runs')]).toEqual([true, false]);

    const m1 = mkMain('<div class="page"><header><h1 tabindex="-1" data-route-focus>Runs</h1></header><button>Filter</button></div>');
    const h1 = m1.querySelector('h1')!;
    expect(routeFocusTarget(m1)).toBe(h1);
    expect(focusRoute(m1)).toBe(h1);
    expect(document.activeElement).toBe(h1);

    const m2 = mkMain('<h1 tabindex="-1" data-route-focus>Settings</h1><section><h2 id="units-title" tabindex="-1">Units</h2></section>');
    const units = m2.querySelector<HTMLElement>('#units-title')!;
    landOn(units);
    const scrollTo = vi.spyOn(window, 'scrollTo').mockImplementation(() => {});
    expect(focusRoute(m2)).toBe(units);
    expect(document.activeElement).toBe(units);
    expect(scrollTo).not.toHaveBeenCalled();
    landOn(m2.querySelector<HTMLElement>('h1')!);
    expect(units.hasAttribute('data-route-landing')).toBe(false);

    const m3 = mkMain('<div aria-busy="true">Loading run</div>');
    onShellTeardown(holdRouteFocus(m3));
    expect(document.activeElement).toBe(m3);
    m3.innerHTML = '<div class="page"><h1 tabindex="-1" data-route-focus>shapes long</h1><button>Compare</button></div>';
    await new Promise((r) => setTimeout(r, 0));
    expect(document.activeElement?.textContent).toBe('shapes long');

    const m4 = mkMain('<h1 tabindex="-1" data-route-focus>Model</h1>');
    onShellTeardown(holdRouteFocus(m4));
    expect(document.activeElement?.textContent).toBe('Model');
    m4.innerHTML = '<h1 tabindex="-1" data-route-focus>fasteners-n-best</h1>';
    await new Promise((r) => setTimeout(r, 0));
    expect(document.activeElement?.textContent).toBe('fasteners-n-best');

    const m5 = mkMain('<h1 tabindex="-1" data-route-focus>Model</h1><button>Retry</button>');
    onShellTeardown(holdRouteFocus(m5));
    const button = m5.querySelector('button')!;
    button.focus();
    m5.querySelector('h1')!.replaceWith(Object.assign(document.createElement('h1'), { textContent: 'loaded', tabIndex: -1 }));
    await new Promise((r) => setTimeout(r, 0));
    expect(document.activeElement).toBe(button);
  });
});

describe('entryMemory', () => {
  function setup() {
    vi.useFakeTimers(); sessionStorage.clear(); saveHub();
    const tab: TabHistory = tabHistory();
    router.go('/', { replace: true });
    let height = 5000, y = 0;
    const scroll = (to: number) => { y = to; window.dispatchEvent(new Event('scroll')); };
    vi.spyOn(window, 'scrollY', 'get').mockImplementation(() => y);
    vi.spyOn(window, 'scrollTo').mockImplementation(((_x: number, to: number) => scroll(Math.min(to, Math.max(0, height - window.innerHeight)))) as typeof window.scrollTo);
    vi.spyOn(document.documentElement, 'scrollHeight', 'get').mockImplementation(() => height);
    let uninstall = installEntryMemory();
    onShellTeardown(() => uninstall());
    return {
      tab, scroll, setHeight: (h: number) => (height = h),
      settle: () => vi.advanceTimersByTimeAsync(1), frames: (n: number) => vi.advanceTimersByTimeAsync(n * 16),
      reload: (entries: unknown) => { sessionStorage.setItem('folo.entries', JSON.stringify(entries)); uninstall(); uninstall = installEntryMemory(); },
      reinstall: () => { uninstall(); uninstall = installEntryMemory(); },
    };
  }

  it('restores scroll on Back/Forward, waits for held screens, yields to input, and validates stored shapes', async () => {
    const s = setup();
    router.go('/runs'); s.scroll(1200);
    router.go('/runs/run_1'); s.scroll(0); s.scroll(700);
    s.setHeight(900); s.tab.back(); await s.settle();
    expect([router.route.path, restoringScroll()]).toEqual(['/runs', true]);
    s.setHeight(5000); await s.frames(2); expect(window.scrollY).toBe(1200);
    await s.frames(40); expect(restoringScroll()).toBe(false);
    s.tab.forward(); await s.settle(); await s.frames(40); expect(window.scrollY).toBe(700);

    // Held screen + routeFocus preservation.
    router.go('/runs'); s.scroll(600);
    router.go('/datasets/ds_1'); s.scroll(0);
    const loading = signal(true);
    onShellTeardown(router.holdWhile(() => loading.get()));
    s.tab.back(); await s.settle();
    expect(router.route.path).toBe('/datasets/ds_1');
    await s.frames(60); expect([restoringScroll(), window.scrollY]).toEqual([true, 0]);
    loading.set(false); s.setHeight(900); expect(router.route.path).toBe('/runs');
    await s.frames(2); s.setHeight(5000); await s.frames(2); expect(window.scrollY).toBe(600);
    focusRoute(document.body); expect(window.scrollY).toBe(600);
    await s.frames(40); expect([restoringScroll(), window.scrollY]).toEqual([false, 600]);

    // User wheel cancels restore; new entry overwrites old slot cleanly.
    router.go('/runs'); const runsEntry = router.entry; s.scroll(1200);
    router.go('/models'); s.tab.back(); await s.settle();
    window.dispatchEvent(new Event('wheel')); expect(restoringScroll()).toBe(false);
    router.go('/models'); s.scroll(400); s.tab.back(); await s.settle();
    router.go('/settings'); expect(router.entry).toBe(runsEntry + 1);
    s.tab.back(); await s.settle(); s.tab.forward(); await s.settle(); await s.frames(40);
    expect(window.scrollY).toBe(0);

    // Shape validation on reload.
    const at = router.entry;
    s.reload([[at, 5], ['a', {}]]); expect(() => s.scroll(400)).not.toThrow();
    s.reload([[at, { y: 'x' }]]); expect(restoringScroll()).toBe(false);
    s.reload({ [at]: { y: 300 } }); expect(restoringScroll()).toBe(false);
    s.reload([[at + 1, { y: 300, state: [] }], [at, { y: 640 }], [at + 2, null]]);
    await s.frames(40); expect(window.scrollY).toBe(640);
  });

  it('scopes entryState by entry and server and tracks returnedToPosition across traverses and reloads', async () => {
    const s = setup();
    hub.mode = 'live'; router.go('/runs');
    const picked = entryState<string[]>('runs.compare');
    expect(picked.get()).toBeUndefined();
    picked.set(['run_1', 'run_2']);
    expect(picked.get()).toEqual(['run_1', 'run_2']);
    const url = vi.spyOn(hub, 'serverUrl', 'get').mockReturnValue('http://other:7878');
    expect(picked.get()).toBeUndefined();
    picked.set(['run_9']); url.mockRestore(); expect(picked.get()).toBeUndefined();
    hub.mode = 'mock'; expect(picked.get()).toBeUndefined();
    picked.set(['run_3']); router.go('/runs/run_1'); expect(picked.get()).toBeUndefined();
    s.tab.back(); await s.settle(); expect(picked.get()).toEqual(['run_3']);

    router.go('/settings?section=units'); expect(returnedToPosition()).toBe(false);
    s.scroll(2000); router.go('/runs'); s.tab.back(); await s.settle();
    expect(returnedToPosition()).toBe(true);
    await s.frames(40); expect([restoringScroll(), returnedToPosition()]).toEqual([false, true]);
    router.go('/settings?section=about'); expect(returnedToPosition()).toBe(false);
    s.scroll(0); router.go('/runs'); s.tab.back(); await s.settle();
    expect(returnedToPosition()).toBe(false);
    s.scroll(900);
    s.reload([[router.entry, { y: 900 }]]);
    expect(returnedToPosition()).toBe(true);
  });
});

describe('shortcuts', () => {
  const key = (k: string, init: KeyboardEventInit = {}, el: EventTarget = window) => fireKey(el, k, init);
  const setup = () => {
    const palette = vi.fn(), shortcuts = vi.fn(), onGChord = vi.fn();
    const uninstall = installShortcuts({ palette, shortcuts, gChord: onGChord });
    onShellTeardown(uninstall);
    return { palette, shortcuts, onGChord, uninstall };
  };

  it('handles single-key pref persistence, rowNav, touch-only guard, Escape backPath, and shortcutList entries', () => {
    const { palette, shortcuts } = setup();
    const go = vi.spyOn(router, 'go').mockImplementation(() => {});
    expect(keyPrefs.singleKeys).toBe(true);
    keyPrefs.singleKeys = false; expect(localStorage.getItem('folo.singleKeys')).toBe('off');
    keyPrefs.singleKeys = true; expect(localStorage.getItem('folo.singleKeys')).toBe('on');
    key('?'); expect(shortcuts).toHaveBeenCalledOnce();
    key('n'); expect(go).toHaveBeenCalledWith('/runs/new');

    keyPrefs.singleKeys = false; shortcuts.mockClear(); go.mockClear();
    for (const k of ['?', 'n', 'g', 'r']) key(k);
    expect([shortcuts.mock.calls.length, go.mock.calls.length]).toEqual([0, 0]);
    key('k', { ctrlKey: true }); expect(palette).toHaveBeenCalledOnce();
    showShortcuts(); expect(shortcuts).toHaveBeenCalledOnce();

    const t = hostEl('table');
    t.innerHTML = `<tbody>${[0, 1, 2].map((i) => `<tr data-row data-id="r${i}"><td>r${i}</td></tr>`).join('')}</tbody>`;
    const rows = [...t.querySelectorAll<HTMLTableRowElement>('tr')];
    const toggle = vi.fn(), nav = rowNav(t, { toggle });
    onShellTeardown(() => nav.destroy());
    key('j'); expect(document.activeElement).not.toBe(rows[0]);
    rows[0]!.focus();
    key('j', {}, rows[0]!); expect(document.activeElement).toBe(rows[0]);
    key('x', {}, rows[0]!); expect(toggle).not.toHaveBeenCalled();
    key('ArrowDown', {}, rows[0]!); expect(document.activeElement).toBe(rows[1]);
    t.remove();

    keyPrefs.singleKeys = true; shortcuts.mockClear();
    stubMatchMedia((q) => q.includes('hover: none'));
    key('?'); showShortcuts(); expect(shortcuts).not.toHaveBeenCalled();

    // Escape detail-page back navigation & guards.
    vi.spyOn(router, 'route', 'get').mockReturnValue({ name: 'run', params: { id: 'r' }, query: new URLSearchParams(), path: '/runs/r' });
    key('Escape'); expect(go).toHaveBeenCalledWith('/runs');
    go.mockClear();
    const b = hostEl('button'); b.focus(); key('Escape', {}, b); expect(go).not.toHaveBeenCalled(); b.remove();
    const pop = hostEl('div'); pop.className = 'info-pop open'; key('Escape'); expect(go).not.toHaveBeenCalled(); pop.remove();
    const nativePop = hostEl('div'); nativePop.setAttribute('popover', 'auto');
    const origQs = document.querySelector.bind(document);
    vi.spyOn(document, 'querySelector').mockImplementation((sel: string) => (sel === '[popover]:popover-open' ? nativePop : origQs(sel)));
    key('Escape'); expect(go).not.toHaveBeenCalled();

    expect(['run', 'run-compare', 'model', 'dataset', 'label-jobs', 'label-job', 'runs', 'settings'].map((name) => backPath({ name }))).toEqual([
      '/runs', '/runs', '/models', '/datasets', '/datasets', '/datasets/label', null, null,
    ]);
    expect(shortcutList).toEqual(expect.arrayContaining([
      expect.objectContaining({ keys: 'B', group: 'Charts', label: 'Make the next run or entry the baseline (Compare)', single: true }),
      expect.objectContaining({ keys: '1–4', group: 'Charts', label: 'Pin or unpin a run or entry (Compare)', single: true }),
      expect.objectContaining({ keys: 'Escape', group: 'Charts', label: 'Unpin the highlighted run or entry (Compare)', single: true }),
    ]));
  });

  it('arms, navigates, cancels, and guards G-chord state across timers, dialogs, inputs, and modifiers', () => {
    vi.useFakeTimers();
    const { palette, onGChord, uninstall } = setup();
    const go = vi.spyOn(router, 'go').mockImplementation(() => {});
    vi.spyOn(router, 'route', 'get').mockReturnValue({ name: 'run', params: { id: 'r' }, query: new URLSearchParams(), path: '/runs/r' });

    expect(gChord.get()).toBe(false);
    key('g'); expect([gChord.get(), onGChord.mock.calls.length]).toEqual([true, 1]);
    key('g', { repeat: true }); expect(onGChord).toHaveBeenCalledTimes(1);
    key('Shift', { shiftKey: true }); expect(gChord.get()).toBe(true);
    key('R', { shiftKey: true }); expect([gChord.get(), go.mock.calls[0]]).toEqual([false, ['/runs']]);
    go.mockClear();

    key('g'); expect(gChord.get()).toBe(true); vi.advanceTimersByTime(G_CHORD_MS); expect(gChord.get()).toBe(false);
    key('g'); expect(gChord.get()).toBe(true); key('Escape'); expect([gChord.get(), go.mock.calls.length]).toEqual([false, 0]);
    key('g'); expect(gChord.get()).toBe(true); window.dispatchEvent(new Event('blur')); expect(gChord.get()).toBe(false);

    onGChord.mockClear();
    const input = hostEl('input'); input.focus(); key('g', {}, input); expect([gChord.get(), onGChord.mock.calls.length]).toEqual([false, 0]); input.remove();
    key('g', { ctrlKey: true }); key('G', { shiftKey: true }); expect([gChord.get(), onGChord.mock.calls.length]).toEqual([false, 0]);

    const dlg = hostEl('dialog'); dlg.setAttribute('open', '');
    key('g'); expect([gChord.get(), onGChord.mock.calls.length]).toEqual([false, 0]);
    key('k', { ctrlKey: true }); expect(palette).not.toHaveBeenCalled();
    dlg.className = 'shortcuts'; key('k', { ctrlKey: true }); expect(palette).toHaveBeenCalledTimes(1);
    dlg.className = 'palette'; key('k', { ctrlKey: true }); expect(palette).toHaveBeenCalledTimes(2);
    dlg.remove();

    keyPrefs.singleKeys = false; key('g'); expect([gChord.get(), onGChord.mock.calls.length]).toEqual([false, 0]);
    keyPrefs.singleKeys = true; key('g'); expect(gChord.get()).toBe(true);
    uninstall(); expect(gChord.get()).toBe(false);
  });
});
