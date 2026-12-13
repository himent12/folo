// @vitest-environment happy-dom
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

afterEach(() => { teardownShell(); prefs.sidebarCollapsed = false; prefs.useTheme('dark'); prefs.useTheme('light'); prefs.theme = 'dark'; });

describe('OfflineNotice & SidebarLive', () => {
  it('handles offline/refused/demoSlow/demoError states, Retry deduplication & focus handoff, and SidebarLive epoch switches', async () => {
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

    offline.set(true); refused.set('This server refuses access (403).'); flush();
    expect(el.querySelector('.short')?.textContent).toBe('Blocked');
    hub.demoSlow = true; flush(); expect(el.querySelector('.short')?.textContent).toBe('Loading demo…');
    hub.demoSlow = false; hub.demoError = new SyntaxError('bad'); flush();
    expect([el.querySelector('.notice')?.classList.contains('bad'), el.querySelector('.short')?.textContent]).toEqual([true, 'Demo failed']);
    hub.demoError = null; offline.set(false); refused.set(null); flush();

    const [any] = await new MockApi('normal', 0).runs();
    const mk = (id: string, o: Partial<Run> = {}) => ({ ...any!, id, name: id, status: 'running', epoch: 1, epochs: 5, steps_per_epoch: 20, step: 7, eta_s: 240, cloud: undefined, ...o }) as Run;
    watched.runs = [mk('on-a')];
    const sl = mountShell(() => <SidebarLive collapsed={false} />);
    const row = () => sl.target.querySelector<HTMLAnchorElement>('a.live-run')!;
    expect(row().getAttribute('aria-label')).toContain('estimating time left…');
    watched.runs = [mk('on-a', { epoch: 2, step: 21, eta_s: 180 })]; flush();
    expect(row().getAttribute('aria-label')).toContain('3m left');
    hub.epoch++; flush(); expect(sl.target.querySelector('.live-run')).toBeNull();
    watched.runs = [mk('on-b')]; flush(); expect(sl.target.querySelector('[aria-live]')!.textContent).toBe('');
    watched.runs = [mk('next-on-b')]; flush(); expect(sl.target.querySelector('[aria-live]')!.textContent).toBe('next-on-b started training');
  });
});

describe('Shell chrome: Sidebar, TabBar, scroll padding, Topbar, ConnectionStatus, Page, and Ident', () => {
  it('renders Runs badges, grouped phone nav, base.css scroll padding, Topbar crumbs/theme tooltip, ConnectionStatus, Page, and Ident', async () => {
    router.route = parse('#/'); sidebar.narrow = false; prefs.sidebarCollapsed = false;
    const s1 = mountShell(() => <Sidebar />);
    watched.runs = await makeMockRuns(1, 2); flush();
    expect([s1.target.querySelector('a[href="#/runs"] .badge')!.textContent, s1.target.querySelector('a[href="#/runs"]')!.getAttribute('aria-label')]).toEqual(['3', 'Runs 3, 1 training, 2 queued']);
    watched.since = Date.now() - 60_000; flush();
    expect(s1.target.querySelector('a[href="#/runs"] .badge')!.classList.contains('held')).toBe(true);
    watched.since = null; s1.unmount();

    prefs.sidebarCollapsed = true;
    const s2 = mountShell(() => <Sidebar />);
    expect(s2.target.querySelector('a[href="#/runs"] .live-dot')).not.toBeNull(); s2.unmount();

    const tb = mountShell(() => <TabBar />);
    expect(tb.target.querySelector('a[href="#/runs"] .live-dot')).not.toBeNull();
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

    vi.useFakeTimers();
    prefs.useTheme('midnight'); prefs.theme = 'dark';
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
    onShellTeardown(() => prefs.removeTheme('sepia-test'));
    prefs.useTheme('sepia-test'); prefs.theme = 'light'; flush();
    expect(tip.textContent).toBe('Theme: Sepia (light) · click to cycle');
    vi.useRealTimers();

    saveHub(); hub.mode = 'mock'; hub.version = '0.1.0';
    const c1 = mountShell(() => <ConnectionStatus collapsed={false} />);
    expect(c1.target.querySelector('.conn .line')!.textContent).toBe('Demo data · v0.1.0');
    hub.mode = 'connecting'; hub.demoError = new SyntaxError('bad'); flush();
    expect(c1.target.querySelector('.conn .label')!.textContent).toBe('Demo failed'); c1.unmount();

    const onclick = vi.fn(), text = (s: string) => () => fromHTML(`<span>${s}</span>`);
    const pg = mountShell(() => <Page {...({ title: 'folo-s-best', children: text('body'), actions: text('Try'), badge: <StatusBadge run={{ status: 'running' }} />, more: [{ label: 'Export', onclick }], moreLabel: 'More' } as unknown as PageProps)} />);
    pg.target.querySelector<HTMLButtonElement>('.more-wide button')!.click();
    expect([pg.target.querySelector('.title-line h1 + .badge-slot .badge')!.textContent, onclick.mock.calls.length]).toEqual(['Running', 1]);
    expect([identKind('folo-s'), identKind('run_7d1e'), identKind('best.folo')]).toEqual(['name', 'id', 'id']);
    const idView = mountShell(() => <><Ident value="folo-s" /><Ident value="run_7d1e" /><Ident value="folo-s" kind="id" /></>);
    expect([...idView.target.querySelectorAll('.ident')].map((e) => e.classList.contains('mono'))).toEqual([false, true, true]);
  });
});
