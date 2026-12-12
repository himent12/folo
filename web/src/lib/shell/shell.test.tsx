// @vitest-environment happy-dom
// Shell component contracts: OfflineNotice, Page, Sidebar, SidebarLive, TabBar, Topbar, ConnectionStatus, base.css scroll padding, and Ident.
import { readFileSync } from 'node:fs';
import { resolve } from 'node:path';
import { flush, signal } from 'fw';
import { afterEach, describe, expect, it, vi } from 'vitest';
import { hub } from '$lib/api/index';
import { MockApi } from '$lib/api/mock';
import type { Run } from '$lib/api/types';
import { prefs } from '$lib/prefs';
import { parse, router } from '$lib/router';
import Ident, { identKind } from '$lib/ui/Ident';
import StatusBadge from '$lib/ui/StatusBadge';
import { fromHTML } from '../../../framework/testing';
import ConnectionStatus from './ConnectionStatus';
import { setCrumbs } from './crumbs';
import OfflineNotice from './OfflineNotice';
import Page, { type PageProps } from './Page';
import { watched } from './runList';
import Sidebar from './Sidebar';
import SidebarLive from './SidebarLive';
import { sidebar } from './sidebarState';
import TabBar from './TabBar';
import { makeMockRuns, mountShell, onShellTeardown, saveHub, teardownShell } from './testHelpers.testing';
import Topbar from './Topbar';

afterEach(() => {
  teardownShell();
  prefs.sidebarCollapsed = false;
  prefs.useTheme('dark');
  prefs.useTheme('light');
  prefs.theme = 'dark';
});

describe('OfflineNotice', () => {
  const mountNotice = () => mountShell(() => <OfflineNotice />).target;
  const mountInHeader = () =>
    mountShell(() => <header><OfflineNotice /><div class="actions"><button type="button" class="search">Search</button></div></header>).target;

  it('keeps an empty live region online, shows Retry/Settings offline, and hides Settings on /settings', () => {
    saveHub();
    const offline = signal(false);
    vi.spyOn(hub, 'offline', 'get').mockImplementation(() => offline.get());
    vi.spyOn(hub, 'refused', 'get').mockReturnValue(null);
    router.route = parse('#/runs');
    const el = mountNotice();
    expect([el.querySelector('.notice')?.classList.contains('idle'), el.querySelector('[role="status"]')?.textContent, el.querySelector('.actions')]).toEqual([true, '', null]);

    offline.set(true); flush();
    const status = el.querySelector('[role="status"]')!;
    const retry = el.querySelector<HTMLButtonElement>('button.action')!;
    const settings = el.querySelector<HTMLAnchorElement>('a.action')!;
    expect([el.querySelector('.long')?.textContent, el.querySelector('.short')?.textContent]).toEqual(["Can't reach folo serve. Retrying…", 'Offline']);
    expect([retry.textContent?.trim(), settings.textContent?.trim(), settings.getAttribute('href')]).toEqual(['Retry', 'Settings', '#/settings?section=connection']);
    expect([status.contains(retry), status.contains(settings)]).toEqual([false, false]);

    router.route = parse('#/settings'); flush();
    expect([el.querySelector('a.action'), el.querySelector<HTMLButtonElement>('button.action')?.textContent?.trim()]).toEqual([null, 'Retry']);
    router.route = parse('#/datasets'); flush();
    expect(el.querySelector<HTMLAnchorElement>('a.action')?.getAttribute('href')).toBe('#/settings?section=connection');
  });

  it('guards Retry focus & duplicates during hub.connect(), preserves refusal copy, and handles demo slow/error Reload', async () => {
    saveHub();
    const offline = signal(true), refused = signal<string | null>(null);
    vi.spyOn(hub, 'offline', 'get').mockImplementation(() => offline.get());
    vi.spyOn(hub, 'refused', 'get').mockImplementation(() => refused.get());
    let resolveConnect!: () => void;
    const connect = vi.spyOn(hub, 'connect').mockImplementation(() => new Promise<void>((r) => { offline.set(false); refused.set(null); resolveConnect = r; }));

    router.route = parse('#/runs');
    const el = mountInHeader();
    const retry = el.querySelector<HTMLButtonElement>('.notice button.action')!;
    retry.focus(); retry.click(); flush();
    expect(connect).toHaveBeenCalledTimes(1);
    expect([el.querySelector('.notice')?.classList.contains('idle'), retry.disabled, retry.getAttribute('aria-disabled'), retry.getAttribute('aria-busy'), retry.textContent?.trim()]).toEqual([false, false, 'true', 'true', 'Retrying…']);
    expect(document.activeElement).toBe(retry);
    retry.click(); expect(connect).toHaveBeenCalledTimes(1);

    offline.set(true); resolveConnect(); await Promise.resolve(); flush();
    expect([el.querySelector('.notice')?.classList.contains('idle'), retry.hasAttribute('aria-disabled'), retry.hasAttribute('aria-busy'), retry.textContent?.trim()]).toEqual([false, false, false, 'Retry']);
    expect(document.activeElement).toBe(retry);

    retry.click(); flush(); resolveConnect(); await Promise.resolve(); flush();
    expect([el.querySelector('.notice')?.classList.contains('idle'), el.querySelector('.notice .actions')]).toEqual([true, null]);
    expect(document.activeElement).toBe(el.querySelector('button.search'));

    // Refusal wording preserved mid-probe.
    offline.set(true); refused.set('This server refuses access (403).'); flush();
    const checkCopy = () => expect([el.querySelector('.long')?.textContent, el.querySelector('.short')?.textContent]).toEqual(['This server refuses access (403). Retrying…', 'Blocked']);
    checkCopy();
    el.querySelector<HTMLButtonElement>('.notice button.action')!.click(); flush();
    checkCopy();
    offline.set(true); refused.set('This server refuses access (403).'); resolveConnect(); await Promise.resolve(); flush();
    checkCopy();

    // Demo slow & error take precedence with Reload and focus handoff.
    hub.demoSlow = true; flush();
    expect([el.querySelector('.notice')?.classList.contains('idle'), el.querySelector('.long')?.textContent, el.querySelector('.short')?.textContent]).toEqual([false, 'Demo data is taking a while to load.', 'Loading demo…']);
    expect([...el.querySelectorAll('.notice .actions .action')].map((a) => a.textContent?.trim())).toEqual(['Reload']);
    const reloadBtn = el.querySelector<HTMLButtonElement>('.notice button.action')!;
    reloadBtn.focus(); expect(document.activeElement).toBe(reloadBtn);
    offline.set(false); refused.set(null); hub.demoSlow = false; flush();
    expect(el.querySelector('.notice')?.classList.contains('idle')).toBe(true);
    expect(document.activeElement).toBe(el.querySelector('button.search'));

    hub.demoError = new SyntaxError('bad demo chunk'); flush();
    expect([el.querySelector('.notice')?.classList.contains('bad'), el.querySelector('.long')?.textContent, el.querySelector('.short')?.textContent]).toEqual([true, 'Demo data failed to load.', 'Demo failed']);
    expect([...el.querySelectorAll('.notice .actions .action')].map((a) => a.textContent?.trim())).toEqual(['Reload']);
    hub.demoError = null; flush();
    expect(el.querySelector('.notice')?.classList.contains('idle')).toBe(true);
  });
});

describe('SidebarLive', () => {
  it('shows name, percent, settled ETA, and stays silent on a newly switched server (review R4)', async () => {
    saveHub();
    const [any] = await new MockApi('normal', 0).runs();
    const run = { ...any!, status: 'running', epoch: 1, epochs: 5, steps_per_epoch: 20, step: 7, eta_s: 240, best: null, cloud: undefined } as Run;
    watched.runs = [run];
    const first = mountShell(() => <SidebarLive collapsed={false} />);
    const row = () => first.target.querySelector<HTMLAnchorElement>('a.live-run')!;
    expect([row().querySelector('.name')!.textContent, row().querySelector('.pct')!.textContent]).toEqual([run.name, expect.stringMatching(/^\d+%$/)]);
    expect(row().textContent).not.toContain('Epoch');
    expect(row().getAttribute('aria-label')).toContain('epoch 1 of 5');
    expect(row().getAttribute('aria-label')).toContain('estimating time left…');
    expect(row().getAttribute('aria-label')).not.toContain('4m left');

    watched.runs = [{ ...run, epoch: 2, step: 21, eta_s: 180 }]; flush();
    expect([row().getAttribute('aria-label')?.includes('epoch 2 of 5'), row().getAttribute('aria-label')?.includes('3m left'), row().getAttribute('href')]).toEqual([true, true, `#/runs/${run.id}`]);
    first.unmount();

    const mk = (id: string) => ({ ...any!, id, name: id, status: 'running', cloud: undefined }) as Run;
    watched.runs = [mk('on-a')];
    const { target } = mountShell(() => <SidebarLive collapsed={false} />);
    const said = () => target.querySelector('[aria-live]')!.textContent;
    expect(target.textContent).toContain('on-a');
    hub.epoch++; flush(); expect(target.querySelector('.live-run')).toBeNull();
    watched.runs = [mk('on-b')]; flush(); expect([target.textContent?.includes('on-b'), said()]).toEqual([true, '']);
    watched.runs = [mk('next-on-b')]; flush(); expect(said()).toBe('next-on-b started training');
  });
});

describe('Shell chrome: Runs badge, scroll padding, Topbar, ConnectionStatus, Page, and Ident', () => {
  it('renders Runs badge, collapsed live dot, held stale state, and TabBar parity', async () => {
    router.route = parse('#/'); sidebar.narrow = false; prefs.sidebarCollapsed = false;
    const s1 = mountShell(() => <Sidebar />);
    const runsRow = (root: HTMLElement) => root.querySelector<HTMLAnchorElement>('a[href="#/runs"]')!;
    expect(runsRow(s1.target).querySelector('.badge')).toBeNull();
    watched.runs = await makeMockRuns(1, 2); flush();
    expect([runsRow(s1.target).querySelector('.badge')!.textContent, runsRow(s1.target).getAttribute('aria-label'), s1.target.querySelectorAll('.badge').length]).toEqual(['3', 'Runs 3, 1 training, 2 queued', 1]);
    s1.unmount();

    prefs.sidebarCollapsed = true;
    const s2 = mountShell(() => <Sidebar />);
    watched.runs = await makeMockRuns(0, 2); flush();
    expect([runsRow(s2.target).querySelector('.live-dot'), runsRow(s2.target).getAttribute('aria-label')]).toEqual([null, 'Runs, 2 queued']);
    watched.runs = await makeMockRuns(1, 1); flush();
    expect(runsRow(s2.target).querySelector('.live-dot')).not.toBeNull();
    watched.since = Date.now() - 60_000; flush();
    expect([runsRow(s2.target).querySelector('.live-dot'), runsRow(s2.target).getAttribute('aria-label')]).toEqual([null, 'Runs, 1 training, 1 queued (last known)']);
    s2.unmount();

    prefs.sidebarCollapsed = false;
    const s3 = mountShell(() => <Sidebar />);
    const badge = s3.target.querySelector('a[href="#/runs"] .badge')!;
    expect([badge.textContent, badge.classList.contains('held')]).toEqual(['2', true]);
    watched.since = null; flush();
    expect(badge.classList.contains('held')).toBe(false);
    s3.unmount();

    watched.runs = []; flush();
    const tb = mountShell(() => <TabBar />);
    const tab = runsRow(tb.target);
    expect([tab.querySelector('.live-dot'), tab.getAttribute('aria-label')]).toEqual([null, null]);
    watched.runs = await makeMockRuns(1, 1); flush();
    expect([tab.querySelector('.live-dot') !== null, tab.getAttribute('aria-label')]).toEqual([true, 'Runs, 1 training, 1 queued']);
  });

  it('keeps grouped phone navigation distinct from the current page', () => {
    const { target } = mountShell(() => <TabBar />);
    for (const [route, parent, section] of [['/benchmarks/bn123', 'models', 'Benchmarks'], ['/world', 'playground', 'World Models']] as const) {
      router.route = parse('#' + route); flush();
      const active = target.querySelector('.active')!;
      expect(active.getAttribute('href')).toBe('#/' + parent);
      expect(active.getAttribute('aria-label')).toContain('current section ' + section);
      expect(active.getAttribute('aria-current')).toBe('location');
      expect(target.querySelectorAll('[aria-current]')).toHaveLength(1);
      router.route = parse('#/' + parent); flush();
      expect(active.getAttribute('aria-current')).toBe('page');
    }
  });

  it('clears topbar/tabbar in base.css scroll padding without double-counting --size-topbar', () => {
    const baseCss = readFileSync(resolve(import.meta.dirname, '../design/base.css'), 'utf8');
    expect(baseCss).toContain('--toast-h: 0px;');
    expect(baseCss).toContain('scroll-padding-top: calc(var(--size-topbar) + var(--space-3));');
    expect(baseCss).toContain('scroll-padding-bottom: calc(var(--dock-h) + var(--space-4));');
    expect(baseCss).toMatch(/@media \(max-width: 767px\)\s*\{\s*html\s*\{[^}]*scroll-padding-bottom:\s*calc\(var\(--tabbar-h\) \+ var\(--dock-h\) \+ var\(--toast-h\) \+ var\(--space-4\) \+ env\(safe-area-inset-bottom\)\);/);
    for (const rel of ['../../routes/Settings.tsx', '../../routes/BenchEntry.tsx', '../../routes/Model.tsx']) {
      expect(readFileSync(resolve(import.meta.dirname, rel), 'utf8')).not.toMatch(/scroll-margin-top:[^\n;]*--size-topbar/);
    }
  });

  it('renders Topbar nested crumbs and live custom theme tooltip', () => {
    vi.useFakeTimers();
    prefs.useTheme('midnight'); prefs.theme = 'dark';
    const { target: shell } = mountShell(() => <Topbar onsearch={() => {}} />);
    setCrumbs({ label: 'Runs' }); flush();
    expect(shell.querySelector('.crumbs')!.classList.contains('top')).toBe(true);
    setCrumbs({ label: 'Runs', path: '/runs' }, { label: 'fasteners-s' }); flush();
    expect(shell.querySelector('.crumbs')!.classList.contains('top')).toBe(false);
    expect([...shell.querySelectorAll('.crumbs li:not(.sep)')].map((li) => li.textContent?.trim())).toEqual(['Runs', 'fasteners-s']);
    expect([...shell.querySelectorAll('a, button')].some((b) => b.textContent?.includes('New run'))).toBe(false);

    const btn = shell.querySelector<HTMLButtonElement>('.theme-wrap button')!;
    expect([btn.hasAttribute('title'), btn.getAttribute('aria-label')]).toEqual([false, 'Cycle theme (Midnight, dark)']);
    vi.spyOn(btn, 'matches').mockImplementation((sel: string) => sel === ':focus-visible' || Element.prototype.matches.call(btn, sel));
    btn.dispatchEvent(new FocusEvent('focusin', { bubbles: true }));
    vi.advanceTimersByTime(10);
    const tip = document.getElementById('folo-tooltip')!;
    const check = (aria: string, tipText: string) => expect([btn.getAttribute('aria-label'), tip.hasAttribute('data-show'), tip.textContent]).toEqual([aria, true, tipText]);
    expect(btn.getAttribute('aria-describedby')).toBe('folo-tooltip');
    check('Cycle theme (Midnight, dark)', 'Theme: Midnight (dark) · click to cycle');
    btn.click(); flush(); check('Cycle theme (Light)', 'Theme: Light · click to cycle');
    prefs.useTheme('paper'); flush(); check('Cycle theme (Paper, light)', 'Theme: Paper (light) · click to cycle');
    btn.click(); flush(); expect(prefs.theme).toBe('system');
    const resolved = prefs.resolvedTheme, named = resolved === 'dark' ? 'Midnight' : 'Paper', defName = resolved === 'dark' ? 'Dark' : 'Light';
    check(`Cycle theme (${named}, system, ${resolved})`, `Theme: ${named} (system, ${resolved}) · click to cycle`);
    prefs.useTheme(resolved); flush(); check(`Cycle theme (${defName}, system)`, `Theme: ${defName} (system) · click to cycle`);
    prefs.installThemes([{ file: 'sepia.json', ok: true, theme: { folo_theme: 1, id: 'sepia-test', name: 'Sepia', mode: 'light', base: 'paper' } }]);
    onShellTeardown(() => prefs.removeTheme('sepia-test'));
    prefs.useTheme('sepia-test'); prefs.theme = 'light'; flush();
    check('Cycle theme (Sepia, light)', 'Theme: Sepia (light) · click to cycle');
  });

  it('renders ConnectionStatus source/version/demo states, Page header badge & more menu, and Ident mono rules', () => {
    saveHub();
    hub.mode = 'mock'; hub.version = '0.1.0';
    const c1 = mountShell(() => <ConnectionStatus collapsed={false} />);
    expect([c1.target.querySelector('.conn .line')!.textContent, c1.target.querySelector('.conn .label')!.textContent]).toEqual(['Demo data · v0.1.0', 'Demo data']);
    vi.spyOn(hub, 'offline', 'get').mockReturnValue(true);
    hub.mode = 'connecting'; hub.demoSlow = true; flush();
    expect([c1.target.querySelector('.conn .label')!.textContent, c1.target.querySelector('.conn')!.classList.contains('offline'), c1.target.querySelector('.conn .ver')]).toEqual(['Loading demo…', false, null]);
    hub.demoSlow = false; hub.demoError = new SyntaxError('bad demo'); flush();
    expect([c1.target.querySelector('.conn .label')!.textContent, c1.target.querySelector('.conn')!.classList.contains('offline'), c1.target.querySelector('.conn .ver')]).toEqual(['Demo failed', true, null]);
    c1.unmount();

    const onclick = vi.fn(), text = (s: string) => () => fromHTML(`<span>${s}</span>`);
    const props = { title: 'folo-s-best', children: text('body'), actions: text('Try'), badge: <StatusBadge run={{ status: 'running' }} />, more: [{ label: 'Export', onclick }], moreLabel: 'More model actions' } as unknown as PageProps;
    const pg = mountShell(() => <Page {...props} />);
    expect([pg.target.querySelector('.title-line h1')!.textContent?.trim(), pg.target.querySelector('.title-line h1 + .badge-slot .badge')!.textContent]).toEqual(['folo-s-best', 'Running']);
    pg.target.querySelector<HTMLButtonElement>('.more-wide button')!.click();
    expect(onclick).toHaveBeenCalledOnce();
    expect(pg.target.querySelector('.more-phone button[aria-haspopup="menu"]')!.getAttribute('aria-label')).toBe('More model actions');
    pg.unmount();

    for (const v of ['folo-s', 'folo-n', 'yolo26n', 'folo-s-coco80', 'folo-n-best']) expect(identKind(v), v).toBe('name');
    for (const v of ['best.folo', 'D:/data/fasteners', 'run_7d1e', 'm_fast_n', '9f2c1a7b3e4d5c6f', 'folo-run_c3d5-4c1a']) expect(identKind(v), v).toBe('id');
    const idView = mountShell(() => <><Ident value="folo-s" /><Ident value="run_7d1e" /><Ident value="folo-s" kind="id" /></>);
    expect([...idView.target.querySelectorAll('.ident')].map((e) => e.classList.contains('mono'))).toEqual([false, true, true]);
  });
});
