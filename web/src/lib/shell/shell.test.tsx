// @vitest-environment happy-dom
// Shell chrome & CommandPalette tests: OfflineNotice, Sidebar, SidebarLive, TabBar, Topbar, ConnectionStatus, Page, Ident, and CommandPalette.
import { readFileSync } from 'node:fs';
import { resolve } from 'node:path';
import { flush, signal, type Signal } from 'fw';
import { describe, expect, it, vi } from 'vitest';
import { ApiError, type Api } from '$lib/api/client';
import { hub } from '$lib/api/index';
import { LiveRun } from '$lib/api/live';
import { MockApi } from '$lib/api/mock';
import { together } from '$lib/api/share';
import { deferred, saveHub as saveHubTo, stubHubMock as stubHub, tick } from '$lib/api/testHelpers.testing';
import type { Run } from '$lib/api/types';
import { LABEL_FEATURE } from '$lib/label';
import { prefs } from '$lib/prefs';
import { parse, router } from '$lib/router';
import { tabHistory, type TabHistory } from '$lib/tabHistory.testing';
import { revokePendingBlobUrls } from '$lib/tableExport';
import Ident, { identKind } from '$lib/ui/Ident';
import { keyPrefs } from '$lib/ui/keyPrefs';
import { rowNav } from '$lib/ui/rowNav';
import StatusBadge from '$lib/ui/StatusBadge';
import { toast } from '$lib/ui/toast';
import { createTestScope, fireKey, fromHTML, pressKey, typeInput } from '../../../framework/testing';
import CommandPalette from './CommandPalette';
import { groupResults, highlight, highlightItem, rank, type Item, type Rankable } from './commandPalette/scoring';
import ConnectionStatus from './ConnectionStatus';
import { setCrumbs } from './crumbs';
import { dock, holdDock } from './dock';
import { entryState, installEntryMemory, restoringScroll, returnedToPosition } from './entryMemory';
import { mainNav, tabNav, tabOf } from './nav';
import OfflineNotice from './OfflineNotice';
import Page, { type PageProps } from './Page';
import { pageCommandList } from './pageCommands';
import { focusRoute, holdRouteFocus, isNewPage, landOn, routeFocusTarget } from './routeFocus';
import { watched } from './runList';
import RunWatch, { runEndMessage, runEnds } from './RunWatch';
import { backPath, G_CHORD_MS, gChord, installShortcuts, shortcutList, showShortcuts } from './shortcuts';
import ShortcutsDialog from './ShortcutsDialog';
import Sidebar from './Sidebar';
import SidebarLive from './SidebarLive';
import { sidebar } from './sidebarState';
import TabBar from './TabBar';
import Topbar from './Topbar';

const { defer, hostEl, mount: mountShell, root, stubDialog, stubMatchMedia, stubProp: stubDescriptor } = createTestScope({
  autoAfterEach: true, autoFlush: true, restoreMocks: true,
  afterMocks: () => {
    for (const t of [...toast.items]) toast.dismiss(t.id); toast.hold(false); revokePendingBlobUrls();
    watched.runs = undefined; watched.since = null; pageCommandList.items = []; keyPrefs.singleKeys = true;
    gChord.set(false); localStorage.removeItem('folo.palette.recent'); prefs.sidebarCollapsed = false;
    prefs.useTheme('dark'); prefs.useTheme('light'); prefs.theme = 'dark';
  },
});
const saveHub = () => saveHubTo(defer, false);
const stubHubMock = (s: 'normal' = 'normal') => stubHub(s, defer);
const combobox = () => document.querySelector<HTMLInputElement>('input[role="combobox"]')!;
const options = () => [...document.querySelectorAll<HTMLElement>('[role="option"]')].map((o) => o.querySelector('.label')?.textContent?.trim());
const offered = (id: string) => document.getElementById(`pi-${id}`) !== null;
const mountPalette = (openSig?: Signal<boolean>, onshortcuts = () => {}) =>
  mountShell(() => (openSig ? <CommandPalette bind:open={openSig} onshortcuts={onshortcuts} /> : <CommandPalette open onshortcuts={onshortcuts} />));
async function openWith(query: string, ready = '[role="option"][id^="pi-act-"]') {
  const handle = mountPalette(), input = combobox();
  await vi.waitFor(() => { typeInput(input, query); if (!document.querySelector(ready)) throw new Error('waiting'); });
  return { input, ...handle };
}
function arrowTo(input: HTMLInputElement, id: string) {
  for (let i = 0; i < 40 && input.getAttribute('aria-activedescendant') !== `pi-${id}`; i++) pressKey(input, 'ArrowDown');
  expect(input.getAttribute('aria-activedescendant')).toBe(`pi-${id}`);
}
async function makeMockRuns(training: number, queued: number): Promise<Run[]> {
  const [any] = await new MockApi('normal', 0).runs();
  const run = (i: number, status: Run['status']) => ({ ...any!, id: `r${i}`, name: `run-${i}`, status, cloud: undefined }) as Run;
  return [...Array.from({ length: training }, (_, i) => run(i, 'running')), ...Array.from({ length: queued }, (_, i) => run(training + i, 'queued')), run(99, 'completed')];
}

describe('RunWatch', () => {
  it('holds the last snapshot on timeout, resumes polling and announces completion only once despite late replies', async () => {
    vi.useFakeTimers();
    router.route = parse('#/runs');
    const api: Api = stubHubMock(), run = await api.run('run_7d1e');
    const late = deferred<Run[]>(), recovery = deferred<Run[]>();
    const reads = vi.spyOn(api, 'runs').mockResolvedValueOnce([run]).mockReturnValueOnce(late.promise)
      .mockReturnValue(recovery.promise);
    const show = vi.spyOn(toast, 'show');
    const { target } = mountShell(() => <><RunWatch /><SidebarLive collapsed={false} /></>);
    const row = () => target.querySelector('.live-run')?.getAttribute('aria-label');
    await tick();
    const updated = watched.source!.updated;
    await tick(2000 + 11_999);
    expect(reads).toHaveBeenCalledTimes(2);
    expect(row()).toMatch(/^Training/);
    await tick(1);
    expect(reads.mock.calls[1]![0]?.aborted).toBe(true);
    expect(watched.since).toBe(updated);
    expect(row()).toMatch(/^Last known/);
    expect(show).not.toHaveBeenCalled();

    // The retry can start on the same tick as the timeout or on the next poll.
    await tick(2000);
    expect(reads).toHaveBeenCalledTimes(3);
    recovery.resolve([{ ...run, status: 'completed' }]);
    await tick();
    expect(watched.since).toBeNull();
    expect(row()).toBeUndefined();
    expect(show).toHaveBeenCalledWith(expect.objectContaining({ title: run.name, tone: 'success' }));
    late.resolve([run]);
    await tick();
    expect(watched.runs?.[0]?.status).toBe('completed');
    await tick(2000);
    expect(show).toHaveBeenCalledTimes(1);
  });

  it('prefers a healthy run stream during a list timeout and falls back to the held row when it closes', async () => {
    vi.useFakeTimers();
    const api = stubHubMock(), run = await api.run('run_7d1e');
    vi.spyOn(api, 'runs').mockResolvedValueOnce([run]).mockReturnValue(new Promise(() => {}));
    const { target } = mountShell(() => <><RunWatch /><SidebarLive collapsed={false} /></>);
    const stop = root(() => new LiveRun(() => run.id, { logs: false }));
    const row = () => target.querySelector('.live-run')?.getAttribute('aria-label');
    await tick(14_500);
    expect(watched.since).not.toBeNull();
    expect(row()).toMatch(/^Training/);
    expect(row()).not.toContain(`epoch ${run.epoch} of`);
    stop(); flush();
    expect(row()).toMatch(/^Last known/);
    expect(row()).toContain(`epoch ${run.epoch} of`);
  });

  it('retries a stalled first load without cancelling another subscriber to the same read', async () => {
    vi.useFakeTimers();
    const api: Api = stubHubMock(), late = deferred<Run[]>();
    const reads = vi.spyOn(api, 'runs').mockReturnValueOnce(late.promise);
    mountShell(() => <RunWatch />);
    const other = together(() => hub.api.runs(new AbortController().signal)).value;
    expect(reads).toHaveBeenCalledTimes(1);
    await tick(14_500);
    expect(reads.mock.calls[0]![0]?.aborted).toBe(false);
    expect(watched.runs?.length).toBeGreaterThan(0);
    late.resolve([]);
    await expect(other).resolves.toEqual([]);
    expect(watched.runs?.length).toBeGreaterThan(0);
  });
});

describe('Shell chrome: OfflineNotice, Sidebar, SidebarLive, TabBar, Topbar, ConnectionStatus, Page & Ident', () => {
  it('handles offline/refused/demo states, Retry focus handoff, and SidebarLive epoch switches', async () => {
    saveHub();
    const offline = signal(false), refused = signal<string | null>(null);
    vi.spyOn(hub, 'offline', 'get').mockImplementation(() => offline.get());
    vi.spyOn(hub, 'refused', 'get').mockImplementation(() => refused.get());
    let resolveConnect!: () => void;
    const connect = vi.spyOn(hub, 'connect').mockImplementation(() => new Promise<void>((r) => { offline.set(false); refused.set(null); resolveConnect = r; }));

    router.route = parse('#/runs');
    const el = mountShell(() => <header><OfflineNotice /><div class="actions"><button type="button" class="search">Search</button></div></header>).target;
    expect(el.querySelector('.notice')?.classList.contains('idle')).toBe(true);
    offline.set(true); flush();
    const retry = el.querySelector<HTMLButtonElement>('.notice button.action')!;
    expect([el.querySelector('.short')?.textContent, el.querySelector<HTMLAnchorElement>('.notice a.action')?.getAttribute('href')]).toEqual(['Offline', '#/settings?section=connection']);
    router.route = parse('#/settings'); flush(); expect(el.querySelector('.notice a.action')).toBeNull();
    router.route = parse('#/runs'); flush();
    retry.focus(); retry.click(); retry.click(); flush();
    expect([connect.mock.calls.length, retry.getAttribute('aria-busy'), document.activeElement === retry]).toEqual([1, 'true', true]);
    resolveConnect(); await Promise.resolve(); flush();
    expect([el.querySelector('.notice')?.classList.contains('idle'), document.activeElement === el.querySelector('button.search')]).toEqual([true, true]);

    offline.set(true); refused.set('This server refuses access (403).'); flush(); expect(el.querySelector('.short')?.textContent).toBe('Blocked');
    hub.demoSlow = true; flush(); expect(el.querySelector('.short')?.textContent).toBe('Loading demo…');
    hub.demoSlow = false; hub.demoError = new SyntaxError('bad'); flush();
    expect([el.querySelector('.notice')?.classList.contains('bad'), el.querySelector('.short')?.textContent]).toEqual([true, 'Demo failed']);
    hub.demoError = null; offline.set(false); refused.set(null); flush();

    const [any] = await new MockApi('normal', 0).runs();
    const mk = (id: string, o: Partial<Run> = {}) => ({ ...any!, id, name: id, status: 'running', epoch: 1, epochs: 5, steps_per_epoch: 20, step: 7, eta_s: 240, cloud: undefined, ...o }) as Run;
    watched.runs = [mk('on-a')];
    const sl = mountShell(() => <SidebarLive collapsed={false} />), row = () => sl.target.querySelector<HTMLAnchorElement>('a.live-run')!;
    expect(row().getAttribute('aria-label')).toContain('estimating time left…');
    watched.runs = [mk('on-a', { epoch: 2, step: 21, eta_s: 180 })]; flush(); expect(row().getAttribute('aria-label')).toContain('3m left');
    hub.epoch++; flush(); expect(sl.target.querySelector('.live-run')).toBeNull();
    watched.runs = [mk('on-b')]; flush(); expect(sl.target.querySelector('[aria-live]')!.textContent).toBe('');
    watched.runs = [mk('next-on-b')]; flush(); expect(sl.target.querySelector('[aria-live]')!.textContent).toBe('next-on-b started training');
  });

  it('keeps Labeling in the Tools group on job details and in Datasets on a phone', () => {
    router.route = parse('#/datasets/label/job-1'); sidebar.narrow = false; prefs.sidebarCollapsed = false;
    const { target, unmount } = mountShell(() => <><Sidebar /><TabBar /></>);
    const active = target.querySelector('.sidebar [aria-current="location"]')!;
    expect(active.getAttribute('href')).toBe('#/datasets/label');
    expect(active.closest('ul')?.getAttribute('aria-label')).toBe('Tools');
    expect(target.querySelectorAll('.sidebar .item.active')).toHaveLength(1);
    expect(target.querySelectorAll('.tabbar a')).toHaveLength(5);
    const phone = target.querySelector('.tabbar a.active')!;
    expect(phone.getAttribute('href')).toBe('#/datasets');
    expect(phone.getAttribute('aria-label')).toContain('current section Labeling');
    router.route = parse('#/datasets/label'); flush();
    expect(active.getAttribute('aria-current')).toBe('page');
    unmount();
  });

  it('renders Runs badges, phone nav, scroll padding, Topbar crumbs/theme tooltip, ConnectionStatus, Page, and Ident', async () => {
    router.route = parse('#/'); sidebar.narrow = false; prefs.sidebarCollapsed = false;
    const s1 = mountShell(() => <Sidebar />); watched.runs = await makeMockRuns(1, 2); flush();
    expect([s1.target.querySelector('a[href="#/runs"] .badge')!.textContent, s1.target.querySelector('a[href="#/runs"]')!.getAttribute('aria-label')]).toEqual(['3', 'Runs 3, 1 training, 2 queued']);
    watched.since = Date.now() - 60_000; flush(); expect(s1.target.querySelector('a[href="#/runs"] .badge')!.classList.contains('held')).toBe(true);
    watched.since = null; s1.unmount();
    prefs.sidebarCollapsed = true; const s2 = mountShell(() => <Sidebar />); expect(s2.target.querySelector('a[href="#/runs"] .live-dot')).not.toBeNull(); s2.unmount();

    const tb = mountShell(() => <TabBar />); expect(tb.target.querySelector('a[href="#/runs"] .live-dot')).not.toBeNull();
    for (const [route, parent, section] of [['/benchmarks/bn123', 'models', 'Benchmarks'], ['/world', 'playground', 'World Models']] as const) {
      router.route = parse('#' + route); flush();
      const active = tb.target.querySelector('.active')!;
      expect([active.getAttribute('href'), active.getAttribute('aria-current'), active.getAttribute('aria-label')?.includes('current section ' + section)]).toEqual(['#/' + parent, 'location', true]);
    }
    tb.unmount();

    const baseCss = readFileSync(resolve(import.meta.dirname, '../design/base.css'), 'utf8');
    expect([baseCss.includes('--toast-h: 0px;'), baseCss.includes('scroll-padding-top: calc(var(--size-topbar) + var(--space-3));'), /@media \(max-width: 767px\)\s*\{\s*html\s*\{[^}]*--tabbar-h/.test(baseCss)]).toEqual([true, true, true]);
    for (const rel of ['../../routes/Settings.tsx', '../../routes/BenchEntry.tsx', '../../routes/Model.tsx'])
      expect(readFileSync(resolve(import.meta.dirname, rel), 'utf8')).not.toMatch(/scroll-margin-top:[^\n;]*--size-topbar/);

    vi.useFakeTimers(); prefs.useTheme('midnight'); prefs.theme = 'dark';
    const { target: shell } = mountShell(() => <Topbar onsearch={() => {}} />);
    setCrumbs({ label: 'Runs', path: '/runs' }, { label: 'fasteners-s' }); flush();
    expect([...shell.querySelectorAll('.crumbs li:not(.sep)')].map((li) => li.textContent?.trim())).toEqual(['Runs', 'fasteners-s']);
    const btn = shell.querySelector<HTMLButtonElement>('.theme-wrap button')!;
    vi.spyOn(btn, 'matches').mockImplementation((sel: string) => sel === ':focus-visible');
    btn.dispatchEvent(new FocusEvent('focusin', { bubbles: true })); vi.advanceTimersByTime(10);
    const tip = document.getElementById('folo-tooltip')!;
    expect([btn.getAttribute('aria-label'), tip.textContent]).toEqual(['Cycle theme (Midnight, dark)', 'Theme: Midnight (dark) · click to cycle']);
    btn.click(); flush(); expect(tip.textContent).toBe('Theme: Light · click to cycle');
    prefs.installThemes([{ file: 'sepia.json', ok: true, theme: { folo_theme: 1, id: 'sepia-test', name: 'Sepia', mode: 'light', base: 'paper' } }]);
    defer(() => prefs.removeTheme('sepia-test')); prefs.useTheme('sepia-test'); prefs.theme = 'light'; flush();
    expect(tip.textContent).toBe('Theme: Sepia (light) · click to cycle'); vi.useRealTimers();

    saveHub(); hub.mode = 'mock'; hub.version = '0.1.0';
    const c1 = mountShell(() => <ConnectionStatus collapsed={false} />); expect(c1.target.querySelector('.conn .line')!.textContent).toBe('Demo data · v0.1.0');
    hub.mode = 'connecting'; hub.demoError = new SyntaxError('bad'); flush(); expect(c1.target.querySelector('.conn .label')!.textContent).toBe('Demo failed'); c1.unmount();

    const onclick = vi.fn(), text = (s: string) => () => fromHTML(`<span>${s}</span>`);
    const pg = mountShell(() => <Page {...({ title: 'folo-s-best', children: text('body'), actions: text('Try'), badge: <StatusBadge run={{ status: 'running' }} />, more: [{ label: 'Export', onclick }], moreLabel: 'More' } as unknown as PageProps)} />);
    pg.target.querySelector<HTMLButtonElement>('.more-wide button')!.click();
    expect([pg.target.querySelector('.title-line h1 + .badge-slot .badge')!.textContent, onclick.mock.calls.length, identKind('folo-s'), identKind('run_7d1e'), identKind('best.folo')]).toEqual(['Running', 1, 'name', 'id', 'id']);
    const idView = mountShell(() => <><Ident value="folo-s" /><Ident value="run_7d1e" /><Ident value="folo-s" kind="id" /></>);
    expect([...idView.target.querySelectorAll('.ident')].map((e) => e.classList.contains('mono'))).toEqual([false, true, true]);
  });
});

describe('CommandPalette entities, capabilities, async isolation & lifecycle', () => {
  it('offers entity/cloud/recent/page actions, gates LABEL_FEATURE reactively, and handles touch-only & late arrivals', async () => {
    stubHubMock('normal'); stubDialog({ dispatchClose: true, scrollIntoView: true });
    const go = vi.spyOn(router, 'go').mockImplementation(() => {});
    const m1 = await openWith('fasteners');
    expect(options().indexOf('fasteners')).toBeLessThan(options().indexOf('New run on fasteners'));
    arrowTo(m1.input, 'act-train-ds_fasteners'); pressKey(m1.input, 'Enter'); expect(go).toHaveBeenCalledWith('/runs/new?dataset=ds_fasteners'); m1.unmount();

    for (const [q, id, route] of [['run_q4n2', 'run-run_q4n2', '/runs/run_q4n2'], ['warehouse-bins', 'label-lb_7c21', '/datasets/label/lb_7c21'], ['reinforcement learning', 'world-rl', '/world?tab=rl']] as const) {
      const m = await openWith(q, `#pi-${id}`); document.getElementById(`pi-${id}`)!.click(); expect(go).toHaveBeenCalledWith(route); m.unmount();
    }
    const loop = (await Promise.all((await hub.api.benches()).map((b) => hub.api.benchLoops(b.id)))).flat()[0]!;
    const m4 = await openWith(loop.name, `#pi-loop-${loop.id}`); document.getElementById(`pi-loop-${loop.id}`)!.click();
    expect(go).toHaveBeenLastCalledWith(`/benchmarks/${loop.bench_id}/loops/${loop.id}`); m4.unmount();

    hub.api = new MockApi('cloud-upload', 0);
    const m5 = await openWith('shapes-hard-x', '#pi-run-run_c9e4');
    expect(document.querySelector('#pi-run-run_c9e4 .hint')?.textContent?.trim()).toMatch(/^Uploading data/); m5.unmount();

    stubHubMock('normal'); localStorage.setItem('folo.palette.recent', JSON.stringify(['nav-models']));
    const stop = vi.fn(); pageCommandList.items = [{ id: 'stop', label: 'Stop run', icon: (await import('$icons/square')).default, run: stop }];
    const m6 = mountPalette();
    expect([...document.querySelectorAll('.group')].map((g) => g.textContent?.trim()).slice(0, 3)).toEqual(['This page', 'Recent', 'Go to']);
    pressKey(combobox(), 'Enter'); expect(stop).toHaveBeenCalledOnce(); m6.unmount();

    vi.useFakeTimers({ toFake: ['setTimeout', 'clearTimeout'] });
    const m7 = await openWith('fasteners'); vi.advanceTimersByTime(600); flush();
    expect(document.querySelector('[role="status"]')!.textContent).toBe(`${options().length} results`);
    typeInput(m7.input, 'zzzzqqq'); vi.advanceTimersByTime(600); flush();
    expect(document.querySelector('[role="status"]')!.textContent).toBe('No results'); m7.unmount(); vi.useRealTimers();

    hub.api = new MockApi('cloud-off', 0);
    const m8 = await openWith('settings', '[id="pi-settings-connection"]');
    await vi.waitFor(async () => expect((await hub.api.system()).features).not.toContain('cloud')); flush();
    expect(document.querySelector('[id="pi-settings-cloud"]')).toBeNull(); m8.unmount();

    stubHubMock('normal'); hub.features = null;
    const m9 = await openWith('new', '[id^="pi-act-train-"]'); arrowTo(m9.input, 'label-new');
    hub.features = ['queue_control']; flush(); expect([offered('label-new'), m9.input.getAttribute('aria-activedescendant')]).toEqual([false, document.querySelector('[role="option"]')!.id]);
    hub.features = ['queue_control', LABEL_FEATURE]; flush(); expect(offered('label-new')).toBe(true); m9.unmount();

    hub.features = null; let lateBench!: () => void;
    const api = hub.api as MockApi, origBenches = api.benches.bind(api);
    vi.spyOn(api, 'benches').mockImplementation(() => new Promise((r) => (lateBench = () => r(origBenches()))));
    const m10 = await openWith('new', '[id="pi-new-run"]'); lateBench();
    await vi.waitFor(() => (flush(), expect(document.querySelector('[role="option"]')!.id).toBe('pi-bench-new')));
    expect(m10.input.getAttribute('aria-activedescendant')).toBe('pi-new-run'); pressKey(m10.input, 'Enter'); expect(go).toHaveBeenCalledWith('/runs/new'); m10.unmount();

    stubMatchMedia((q) => q.includes('hover: none')); await openWith('o', '[role="option"]');
    expect([options().includes('Collapse sidebar'), document.querySelector('.palette footer'), document.querySelector('.palette kbd')]).toEqual([false, null, null]);
  });

  it('only offers sidebar actions where the sidebar is visible', () => {
    stubHubMock(); stubDialog({ dispatchClose: true, scrollIntoView: true });
    const visible = signal(false);
    vi.spyOn(sidebar, 'visible', 'get').mockImplementation(() => visible.get());
    const palette = mountPalette();
    expect(offered('sidebar')).toBe(false);
    expect(offered('shortcuts')).toBe(true);
    visible.set(true); flush(); expect(offered('sidebar')).toBe(true);
    visible.set(false); flush(); expect(offered('sidebar')).toBe(false);
    palette.unmount();

    const help = mountShell(() => <ShortcutsDialog open />);
    expect(help.target.textContent).not.toContain('Collapse or expand the sidebar');
    keyPrefs.singleKeys = false; flush();
    expect(help.target.textContent).not.toContain('Collapse or expand the sidebar');
    visible.set(true); flush();
    expect(help.target.textContent).toContain('Collapse or expand the sidebar');
    help.unmount();

    keyPrefs.singleKeys = true;
    defer(installShortcuts({ palette: vi.fn(), shortcuts: vi.fn() }));
    const toggle = vi.spyOn(sidebar, 'toggle').mockImplementation(() => {});
    visible.set(false);
    expect(pressKey(window, '[').defaultPrevented).toBe(false);
    expect(toggle).not.toHaveBeenCalled();
    visible.set(true);
    expect(pressKey(window, '[').defaultPrevented).toBe(true);
    expect(toggle).toHaveBeenCalledOnce();
  });

  it('leaves candidate navigation and confirmation to the IME in the command palette', () => {
    stubHubMock(); stubDialog({ dispatchClose: true, scrollIntoView: true });
    const toggle = vi.fn(), run = vi.fn(), open = signal(true);
    defer(installShortcuts({ palette: toggle, shortcuts: vi.fn() }));
    pageCommandList.items = [{ id: 'example', label: 'Example', icon: mainNav[0]!.icon, run }];
    mountPalette(open);
    const input = combobox(), selected = () => input.getAttribute('aria-activedescendant');
    const initial = selected();
    for (const composition of [{ isComposing: true }, { keyCode: 229 }]) {
      for (const key of ['ArrowDown', 'ArrowUp', 'Enter', 'k']) {
        expect(pressKey(input, key, { ...composition, ctrlKey: key === 'k' }).defaultPrevented).toBe(false);
        expect(selected()).toBe(initial);
      }
    }
    expect(toggle).not.toHaveBeenCalled();
    expect(run).not.toHaveBeenCalled();
    expect(open.get()).toBe(true);
    pressKey(input, 'Enter');
    expect(run).toHaveBeenCalledOnce();
    expect(open.get()).toBe(false);
  });

  it('aborts stale fetches on close/switch, caps loop concurrency at 6, and handles pointer/focus/cancel', async () => {
    stubHubMock('normal'); stubDialog({ dispatchClose: true, scrollIntoView: true });
    const allRuns = await (hub.api as MockApi).runs();
    const staleRun: Run = { ...allRuns[0]!, id: 'run_stale_1', name: 'stale-run' }, freshRun: Run = { ...allRuns[0]!, id: 'run_fresh_2', name: 'fresh-run' };
    let resolveFirst!: (r: Run[]) => void, firstSignal: AbortSignal | undefined, call = 0;
    vi.spyOn(hub.api, 'runs').mockImplementation((sig?: AbortSignal) => (++call === 1 ? ((firstSignal = sig), new Promise<Run[]>((r) => (resolveFirst = r))) : Promise.resolve([freshRun])));
    const open = signal(true), m1 = mountPalette(open);
    open.set(false); flush(); expect(firstSignal?.aborted).toBe(true); open.set(true); flush();
    await vi.waitFor(() => (typeInput(combobox(), 'fresh-run'), expect(document.getElementById('pi-run-run_fresh_2')).not.toBeNull()));
    resolveFirst([staleRun]); await Promise.resolve(); flush(); typeInput(combobox(), 'stale-run'); expect(document.getElementById('pi-run-run_stale_1')).toBeNull(); m1.unmount();

    const hung = new MockApi('normal', 0); let hungSignal: AbortSignal | undefined;
    hung.runs = (s?: AbortSignal) => ((hungSignal = s), new Promise(() => {}));
    hub.api = hung; hub.epoch++; const m2 = mountPalette(signal(true)); typeInput(combobox(), 'zzzz-none');
    expect(document.querySelector('.none')?.textContent).toContain('Searching');
    hub.api = new MockApi('normal', 0); hub.epoch++; flush(); expect(hungSignal?.aborted).toBe(true);
    await vi.waitFor(() => (flush(), expect(document.querySelector('.none')?.textContent).toContain('No matches'))); m2.unmount();

    hub.features = ['queue_control'];
    const api = hub.api as MockApi, baseBench = (await api.benches())[0]!;
    let inFlight = 0, maxInFlight = 0; const resolvers: (() => void)[] = [], jobsSpy = vi.spyOn(api, 'labelJobs');
    vi.spyOn(api, 'benches').mockResolvedValue(Array.from({ length: 10 }, (_, i) => ({ ...baseBench, id: `bn_c${i}`, name: `Bench ${i}` })));
    vi.spyOn(api, 'benchLoops').mockImplementation(() => new Promise((r) => { maxInFlight = Math.max(maxInFlight, ++inFlight); resolvers.push(() => { inFlight--; r([]); }); }));
    const m3 = mountPalette(); await vi.waitFor(() => (flush(), expect(document.getElementById('pi-bench-new')).not.toBeNull()));
    expect([jobsSpy.mock.calls.length, maxInFlight]).toEqual([0, 0]);
    typeInput(combobox(), 'x'); await vi.waitFor(() => expect(resolvers.length).toBe(6));
    while (resolvers.length) { resolvers.shift()!(); await Promise.resolve(); }
    expect(maxInFlight).toBe(6); m3.unmount();

    hub.api = new MockApi('normal', 0); hub.epoch++;
    vi.spyOn(hub.api, 'runs').mockRejectedValue(new ApiError(500, 'internal', 'db down'));
    const m4 = mountPalette(); typeInput(combobox(), 'zzzz-none');
    await vi.waitFor(() => (flush(), expect(document.querySelector('.none')?.textContent).toContain('could not load runs'))); m4.unmount();

    stubHubMock('normal'); const opener = hostEl('button'); opener.focus();
    const open5 = signal(true), m5 = mountPalette(open5), input = combobox();
    typeInput(input, 'models'); document.querySelector<HTMLButtonElement>('.search button.clear')!.click(); flush();
    expect([input.value, document.activeElement === input]).toEqual(['', true]);
    const items = [...document.querySelectorAll<HTMLElement>('[role="option"]')];
    const move = (el: HTMLElement, x: number, y: number) => (el.dispatchEvent(new PointerEvent('pointermove', { clientX: x, clientY: y, bubbles: true })), flush());
    move(items[0]!, 120, 200); pressKey(input, 'ArrowDown'); move(items[2]!, 120, 200); expect(input.getAttribute('aria-activedescendant')).toBe(items[1]!.id);
    move(items[2]!, 124, 240); expect(input.getAttribute('aria-activedescendant')).toBe(items[2]!.id);
    pressKey(input, 'End', { ctrlKey: true }); expect(input.getAttribute('aria-activedescendant')).toBe(items.at(-1)!.id);
    document.getElementById('pi-theme')!.click(); flush(); expect(document.activeElement).toBe(opener); m5.unmount();

    const queued: HTMLDialogElement[] = [];
    stubDescriptor(HTMLDialogElement.prototype, 'close', { value(this: HTMLDialogElement) { this.open = false; queued.push(this); }, writable: true });
    const open6 = signal(true); mountPalette(open6);
    const dlg = document.querySelector<HTMLDialogElement>('dialog.palette')!, cancelEv = new Event('cancel', { cancelable: true });
    dlg.dispatchEvent(cancelEv); open6.set(true); flush();
    for (const d of queued.splice(0)) d.dispatchEvent(new Event('close')); flush();
    expect([cancelEv.defaultPrevented, dlg.open, open6.get()]).toEqual([true, true, true]);
  });

  it('scores/highlights/groups palette items, manages dock/nav/RunWatch/routeFocus, entryMemory, and keyboard shortcuts', async () => {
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
    expect([ids(''), ids('toggle theme')[0], ids('playground shapes-s')[0], ids('run_8f5b'), ids('8f5b'), ids('ds_1d'), ids('8f5'), ids('ntr'), ids('zzz')]).toEqual([['nav-runs', 'theme', 'nav-new'], 'theme', 'act-try-best', ['run-a'], ['run-a'], ['ds-b'], [], ['nav-new'], []]);
    const r = ids('shapes'); expect([r.indexOf('ds-shapes'), r.indexOf('model-best') < r.indexOf('act-try-best')]).toEqual([0, true]);
    const dyn: (Rankable & { id: string })[] = [{ id: 'a', group: 'Runs', label: 'alpha-baseline', entityId: 'run_1111', scoped: true }];
    expect(rank(dyn, 'alpha').map((x) => x.id)).toEqual(['a']);
    dyn[0]!.label = 'gamma-tuned'; dyn[0]!.match = ['special-alias'];
    expect([rank(dyn, 'alpha'), rank(dyn, 'gamma').map((x) => x.id), rank(dyn, 'special').map((x) => x.id)]).toEqual([[], ['a'], ['a']]);
    expect([highlight('shapes s', 'shapes-small').filter((x) => x.m).map((x) => x.s), highlight('', 'x'), highlight('x', ''), highlight('a', 'İabc').map((p) => p.s).join(''), highlightItem('a', { group: 'Runs', label: 'İ a' }).map((p) => p.s).join('')]).toEqual([['shapes', 's'], [{ s: 'x', m: false }], [], 'İabc', 'İ a']);
    const stub = (id: string, group: string, describes?: boolean) => ({ id, group, label: id, describes, run: () => {} }) as unknown as Item;
    const grouped = groupResults([stub('act-1', 'Actions', true), stub('ds-1', 'Datasets'), stub('act-2', 'Actions', true)]);
    expect([grouped.map((g) => g.group), grouped.flatMap((g) => g.items.map((x) => [x.item.id, x.n]))]).toEqual([['Datasets', 'Actions'], [['ds-1', 0], ['act-1', 1], ['act-2', 2]]]);

    const docked = () => document.documentElement.hasAttribute('data-dock');
    const a = holdDock(), b = holdDock(); defer(() => { a(); b(); }); a(); expect(docked()).toBe(true); b(); expect(docked()).toBe(false);
    const action = dock(hostEl('div')); defer(() => action.destroy());
    expect([docked(), /px$/.test(document.documentElement.style.getPropertyValue('--dock-h'))]).toEqual([true, true]);
    action.destroy(); expect([docked(), document.documentElement.style.getPropertyValue('--dock-h')]).toEqual([false, '']);
    expect([mainNav.every((n) => tabNav.some((t) => t.id === tabOf(n.id))), tabOf('benchmarks')]).toEqual([true, 'models']);

    const run = (id: string, status: Run['status'], extra: Partial<Run> = {}) => ({ id, name: id, status, epoch: 23, epochs: 100, error: null, best: null, ...extra }) as unknown as Run;
    expect(runEnds([run('a', 'running'), run('b', 'running'), run('c', 'stopping')], [run('a', 'completed'), run('b', 'failed', { error: 'boom' }), run('c', 'failed', { error: 'the GPU ran out of memory' })]).map((e) => [e.run.id, e.kind])).toEqual([['a', 'completed'], ['b', 'failed'], ['c', 'oom']]);
    expect([runEnds([run('a', 'running'), run('b', 'queued')], [run('a', 'stopped'), run('b', 'failed')]), runEndMessage({ kind: 'completed', run: run('a', 'completed', { best: { epoch: 3, map50_95: 0.00042 } }) }).detail]).toEqual([[], ['Finished training', 'best mAP50-95 0.00042 at epoch 3']]);

    expect([isNewPage('/runs', '/runs/run_7d1e'), isNewPage('/runs', '/runs')]).toEqual([true, false]);
    const mkMain = (html: string) => Object.assign(hostEl('main'), { tabIndex: -1, innerHTML: html });
    const m1 = mkMain('<h1 tabindex="-1" data-route-focus>Settings</h1><h2 id="u" tabindex="-1">Units</h2>'), u = m1.querySelector<HTMLElement>('#u')!;
    landOn(u); const scrollTo = vi.spyOn(window, 'scrollTo').mockImplementation(() => {});
    expect([routeFocusTarget(m1) === u, focusRoute(m1) === u, document.activeElement === u, scrollTo.mock.calls.length]).toEqual([true, true, true, 0]);
    const m2 = mkMain('<div aria-busy="true">Loading</div>'); defer(holdRouteFocus(m2));
    m2.innerHTML = '<h1 tabindex="-1" data-route-focus>Loaded</h1>'; await new Promise((r) => setTimeout(r, 0)); expect(document.activeElement?.textContent).toBe('Loaded');
    const m3 = mkMain('<h1 tabindex="-1" data-route-focus>Model</h1><button>Retry</button>'), btn = m3.querySelector('button')!;
    defer(holdRouteFocus(m3)); btn.focus(); m3.querySelector('h1')!.replaceWith(Object.assign(document.createElement('h1'), { textContent: 'X', tabIndex: -1 }));
    await new Promise((r) => setTimeout(r, 0)); expect(document.activeElement).toBe(btn);
    scrollTo.mockRestore();

    // entryMemory
    vi.useFakeTimers(); sessionStorage.clear(); saveHub();
    const tab: TabHistory = tabHistory(); router.go('/', { replace: true });
    let height = 5000, y = 0;
    const scroll = (to: number) => { y = to; window.dispatchEvent(new Event('scroll')); };
    vi.spyOn(window, 'scrollY', 'get').mockImplementation(() => y);
    vi.spyOn(window, 'scrollTo').mockImplementation(((_x: number, to: number) => scroll(Math.min(to, Math.max(0, height - window.innerHeight)))) as typeof window.scrollTo);
    vi.spyOn(document.documentElement, 'scrollHeight', 'get').mockImplementation(() => height);
    let uninstall = installEntryMemory(); defer(() => uninstall());
    const settle = () => vi.advanceTimersByTimeAsync(1), frames = (n: number) => vi.advanceTimersByTimeAsync(n * 16);
    const reload = (entries: unknown) => { sessionStorage.setItem('folo.entries', JSON.stringify(entries)); uninstall(); uninstall = installEntryMemory(); };
    router.go('/runs'); scroll(1200); router.go('/datasets/ds_1'); scroll(0);
    const loading = signal(true); defer(router.holdWhile(() => loading.get()));
    tab.back(); await settle(); expect([router.route.path, restoringScroll()]).toEqual(['/datasets/ds_1', true]);
    loading.set(false); height = 900; await frames(2); height = 5000; await frames(2);
    expect([router.route.path, window.scrollY, returnedToPosition()]).toEqual(['/runs', 1200, true]);
    focusRoute(document.body); await frames(40); expect([restoringScroll(), window.scrollY]).toEqual([false, 1200]);
    router.go('/models'); tab.back(); await settle(); window.dispatchEvent(new Event('wheel')); expect(restoringScroll()).toBe(false);
    reload([[router.entry, { y: 'bad' }]]); expect(restoringScroll()).toBe(false);
    reload([[router.entry, { y: 640 }]]); await frames(40); expect([window.scrollY, returnedToPosition()]).toEqual([640, true]);
    hub.mode = 'live'; router.go('/runs');
    const picked = entryState<string[]>('runs.compare'); picked.set(['run_1']);
    const url = vi.spyOn(hub, 'serverUrl', 'get').mockReturnValue('http://other:7878'); expect(picked.get()).toBeUndefined(); url.mockRestore();
    hub.mode = 'mock'; expect(picked.get()).toBeUndefined();
    picked.set(['run_3']); router.go('/runs/run_1'); tab.back(); await settle(); expect(picked.get()).toEqual(['run_3']);

    // shortcuts
    const palette = vi.fn(), shortcuts = vi.fn(), onGChord = vi.fn(), offSc = installShortcuts({ palette, shortcuts, gChord: onGChord }); defer(offSc);
    const go = vi.spyOn(router, 'go').mockImplementation(() => {});
    const key = (k: string, init: KeyboardEventInit = {}, el: EventTarget = window) => fireKey(el, k, init);
    key('?'); key('n'); expect([shortcuts.mock.calls.length, go.mock.calls[0]]).toEqual([1, ['/runs/new']]);
    keyPrefs.singleKeys = false; shortcuts.mockClear(); go.mockClear();
    for (const k of ['?', 'n', 'g']) key(k); expect([shortcuts.mock.calls.length, go.mock.calls.length, gChord.get()]).toEqual([0, 0, false]);
    key('k', { ctrlKey: true }); showShortcuts(); expect([palette.mock.calls.length, shortcuts.mock.calls.length]).toEqual([1, 1]);
    const t = hostEl('table'); t.innerHTML = '<tbody><tr data-row data-id="r0"><td>r0</td></tr><tr data-row data-id="r1"><td>r1</td></tr></tbody>';
    const rows = [...t.querySelectorAll<HTMLTableRowElement>('tr')], nav = rowNav(t); defer(() => nav.destroy());
    rows[0]!.focus(); key('j', {}, rows[0]!); expect(document.activeElement).toBe(rows[0]);
    key('ArrowDown', {}, rows[0]!); expect(document.activeElement).toBe(rows[1]); t.remove();
    keyPrefs.singleKeys = true;
    vi.spyOn(router, 'route', 'get').mockReturnValue({ name: 'run', params: { id: 'r' }, query: new URLSearchParams(), path: '/runs/r' });
    key('Escape'); expect(go).toHaveBeenCalledWith('/runs'); go.mockClear();
    const pop = hostEl('div'); pop.className = 'info-pop open'; key('Escape'); expect(go).not.toHaveBeenCalled(); pop.remove();
    key('g'); key('R', { shiftKey: true }); expect([gChord.get(), go.mock.calls[0]]).toEqual([false, ['/runs']]);
    key('g'); key('l'); expect(go).toHaveBeenLastCalledWith('/datasets/label');
    key('g'); key('e'); expect(go).toHaveBeenLastCalledWith('/rl');
    key('g'); vi.advanceTimersByTime(G_CHORD_MS); expect(gChord.get()).toBe(false);
    key('g'); key('Escape'); expect(gChord.get()).toBe(false);
    const dlg = hostEl('dialog'); dlg.setAttribute('open', ''); palette.mockClear();
    key('k', { ctrlKey: true }); expect(palette).not.toHaveBeenCalled();
    dlg.className = 'shortcuts'; key('k', { ctrlKey: true }); expect(palette).toHaveBeenCalledTimes(1); dlg.remove();
    expect(['run', 'model', 'label-job', 'label-jobs', 'settings'].map((name) => backPath({ name }))).toEqual(['/runs', '/models', '/datasets/label', null, null]);
    expect(shortcutList).toEqual(expect.arrayContaining([expect.objectContaining({ keys: 'B', group: 'Charts', single: true })]));
    stubMatchMedia((q) => q.includes('hover: none')); shortcuts.mockClear();
    key('?'); showShortcuts(); expect(shortcuts).not.toHaveBeenCalled();
    const { target } = mountShell(() => <Topbar onsearch={palette} />);
    expect(target.querySelector('button.shortcuts')).toBeNull();
    offSc(); expect(gChord.get()).toBe(false);
  });
});
