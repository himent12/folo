// @vitest-environment happy-dom
// Shell visual & a11y contracts (design/UNIFIED.md §1–2): Runs badge/live dot, root scroll padding, topbar crumbs & theme tooltip, footer status, detail header, and Ident.
import { readFileSync } from 'node:fs';
import { resolve } from 'node:path';
import { flush } from 'fw';
import { afterEach, describe, expect, it, vi } from 'vitest';
import { hub } from '$lib/api/index';
import { prefs } from '$lib/prefs';
import { parse, router } from '$lib/router';
import Ident, { identKind } from '$lib/ui/Ident';
import StatusBadge from '$lib/ui/StatusBadge';
import ConnectionStatus from './ConnectionStatus';
import { setCrumbs } from './crumbs';
import Page from './Page';
import { watched } from './runList';
import Sidebar from './Sidebar';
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

describe('the Runs badge', () => {
  it('counts the training and the waiting runs at the end of the Runs row, and names them', async () => {
    router.route = parse('#/'); sidebar.narrow = false; prefs.sidebarCollapsed = false;
    const { target: shell } = mountShell(() => <Sidebar />);
    const runsRow = () => shell.querySelector<HTMLAnchorElement>('a[href="#/runs"]')!;
    expect(runsRow().querySelector('.badge')).toBeNull();
    watched.runs = await makeMockRuns(1, 2); flush();
    expect(runsRow().querySelector('.badge')!.textContent).toBe('3');
    expect(runsRow().getAttribute('aria-label')).toBe('Runs, 1 training, 2 queued');
    expect(shell.querySelectorAll('.badge')).toHaveLength(1);
  });

  it('becomes a lime dot on the icon rail while a run trains (the count in the tooltip and the name)', async () => {
    router.route = parse('#/'); sidebar.narrow = false; prefs.sidebarCollapsed = true;
    const { target: shell } = mountShell(() => <Sidebar />);
    const runsRow = () => shell.querySelector<HTMLAnchorElement>('a[href="#/runs"]')!;
    watched.runs = await makeMockRuns(0, 2); flush();
    expect(runsRow().querySelector('.live-dot')).toBeNull();
    expect(runsRow().getAttribute('aria-label')).toBe('Runs, 2 queued');
    watched.runs = await makeMockRuns(1, 0); flush();
    expect(runsRow().querySelector('.live-dot')).not.toBeNull();
    expect(runsRow().getAttribute('aria-label')).toBe('Runs, 1 training');
  });

  it('says its counts are the last known once the list stops refreshing, with no lime dot', async () => {
    router.route = parse('#/'); sidebar.narrow = false; prefs.sidebarCollapsed = true;
    const first = mountShell(() => <Sidebar />);
    watched.runs = await makeMockRuns(1, 1); flush();
    const runsRow = () => first.target.querySelector<HTMLAnchorElement>('a[href="#/runs"]')!;
    expect(runsRow().querySelector('.live-dot')).not.toBeNull();
    watched.since = Date.now() - 60_000; flush();
    expect(runsRow().querySelector('.live-dot')).toBeNull();
    expect(runsRow().getAttribute('aria-label')).toBe('Runs, 1 training, 1 queued (last known)');
    first.unmount();

    prefs.sidebarCollapsed = false;
    const { target: shell } = mountShell(() => <Sidebar />);
    const badge = shell.querySelector('a[href="#/runs"] .badge')!;
    expect([badge.textContent, badge.classList.contains('held')]).toEqual(['2', true]);
    watched.since = null; flush();
    expect(badge.classList.contains('held')).toBe(false);
  });

  it('marks the tab bar the same way', async () => {
    router.route = parse('#/');
    const { target: shell } = mountShell(() => <TabBar />);
    watched.runs = await makeMockRuns(1, 1); flush();
    const tab = shell.querySelector<HTMLAnchorElement>('a[href="#/runs"]')!;
    expect(tab.querySelector('.live-dot')).not.toBeNull();
    expect(tab.getAttribute('aria-label')).toBe('Runs, 1 training, 1 queued');
  });
});

describe('root scroll padding', () => {
  it('clears the sticky topbar and fixed phone tab bar without double-counting --size-topbar in section scroll-margin-top', () => {
    const baseCss = readFileSync(resolve(import.meta.dirname, '../design/base.css'), 'utf8');
    expect(baseCss).toContain('--toast-h: 0px;');
    expect(baseCss).toContain('scroll-padding-top: calc(var(--size-topbar) + var(--space-3));');
    expect(baseCss).toContain('scroll-padding-bottom: calc(var(--dock-h) + var(--space-4));');
    expect(baseCss).toMatch(/@media \(max-width: 767px\)\s*\{\s*html\s*\{[^}]*scroll-padding-bottom:\s*calc\(var\(--tabbar-h\) \+ var\(--dock-h\) \+ var\(--toast-h\) \+ var\(--space-4\) \+ env\(safe-area-inset-bottom\)\);/);
    for (const rel of ['../../routes/Settings.tsx', '../../routes/BenchEntry.tsx', '../../routes/Model.tsx']) {
      expect(readFileSync(resolve(import.meta.dirname, rel), 'utf8')).not.toMatch(/scroll-margin-top:[^\n;]*--size-topbar/);
    }
  });
});

describe('the top bar', () => {
  it('shows the trail on a nested page only, and never a New run', () => {
    const { target: shell } = mountShell(() => <Topbar onsearch={() => {}} />);
    setCrumbs({ label: 'Runs' }); flush();
    expect(shell.querySelector('.crumbs')!.classList.contains('top')).toBe(true);
    setCrumbs({ label: 'Runs', path: '/runs' }, { label: 'fasteners-s' }); flush();
    expect(shell.querySelector('.crumbs')!.classList.contains('top')).toBe(false);
    expect([...shell.querySelectorAll('.crumbs li:not(.sep)')].map((li) => li.textContent?.trim())).toEqual(['Runs', 'fasteners-s']);
    expect([...shell.querySelectorAll('a, button')].some((b) => b.textContent?.includes('New run'))).toBe(false);
  });

  it('uses a custom tooltip showing the active theme name and mode on the theme toggle, updating live on keyboard activation', () => {
    vi.useFakeTimers();
    prefs.useTheme('midnight'); prefs.theme = 'dark';
    const { target: shell } = mountShell(() => <Topbar onsearch={() => {}} />);
    const btn = shell.querySelector<HTMLButtonElement>('.theme-wrap button')!;
    expect([btn.hasAttribute('title'), btn.getAttribute('aria-label')]).toEqual([false, 'Cycle theme (Midnight, dark)']);

    vi.spyOn(btn, 'matches').mockImplementation((sel: string) => sel === ':focus-visible' || Element.prototype.matches.call(btn, sel));
    btn.dispatchEvent(new FocusEvent('focusin', { bubbles: true }));
    vi.advanceTimersByTime(10);
    const tip = document.getElementById('folo-tooltip')!;
    const check = (aria: string, tipText: string) => {
      expect(btn.getAttribute('aria-label')).toBe(aria);
      expect(tip.hasAttribute('data-show')).toBe(true);
      expect(tip.textContent).toBe(tipText);
    };
    expect(btn.getAttribute('aria-describedby')).toBe('folo-tooltip');
    check('Cycle theme (Midnight, dark)', 'Theme: Midnight (dark) · click to cycle');

    btn.click(); flush();
    check('Cycle theme (Light)', 'Theme: Light · click to cycle');

    prefs.useTheme('paper'); flush();
    check('Cycle theme (Paper, light)', 'Theme: Paper (light) · click to cycle');

    btn.click(); flush();
    expect(prefs.theme).toBe('system');
    const resolved = prefs.resolvedTheme, named = resolved === 'dark' ? 'Midnight' : 'Paper', defName = resolved === 'dark' ? 'Dark' : 'Light';
    check(`Cycle theme (${named}, system, ${resolved})`, `Theme: ${named} (system, ${resolved}) · click to cycle`);

    prefs.useTheme(resolved); flush();
    check(`Cycle theme (${defName}, system)`, `Theme: ${defName} (system) · click to cycle`);

    prefs.installThemes([{ file: 'sepia.json', ok: true, theme: { folo_theme: 1, id: 'sepia-test', name: 'Sepia', mode: 'light', base: 'paper' } }]);
    onShellTeardown(() => prefs.removeTheme('sepia-test'));
    prefs.useTheme('sepia-test'); prefs.theme = 'light'; flush();
    check('Cycle theme (Sepia, light)', 'Theme: Sepia (light) · click to cycle');
  });
});

describe('the sidebar foot', () => {
  it('says the data source and the version on one line', () => {
    saveHub();
    hub.mode = 'mock'; hub.version = '0.1.0';
    const { target: shell } = mountShell(() => <ConnectionStatus collapsed={false} />);
    expect(shell.querySelector('.conn .line')!.textContent).toBe('Demo data · v0.1.0');
    expect(shell.querySelector('.conn .label')!.textContent).toBe('Demo data');
  });

  it('says Demo failed or Loading demo… instead of Server offline when demo chunk loading fails or stalls (even while offline)', () => {
    saveHub();
    vi.spyOn(hub, 'offline', 'get').mockReturnValue(true);
    hub.mode = 'connecting'; hub.demoSlow = true;
    const { target: shell } = mountShell(() => <ConnectionStatus collapsed={false} />);
    expect([shell.querySelector('.conn .label')!.textContent, shell.querySelector('.conn')!.classList.contains('offline'), shell.querySelector('.conn .ver')]).toEqual(['Loading demo…', false, null]);
    hub.demoSlow = false; hub.demoError = new SyntaxError('bad demo'); flush();
    expect([shell.querySelector('.conn .label')!.textContent, shell.querySelector('.conn')!.classList.contains('offline'), shell.querySelector('.conn .ver')]).toEqual(['Demo failed', true, null]);
  });
});

describe('the detail header', () => {
  it("puts a status badge on the title's line, after the name", () => {
    const { target: shell } = mountShell(() => <Page title="fasteners-s" badge={<StatusBadge run={{ status: 'running' }} />}><p>body</p></Page>);
    const line = shell.querySelector('.title-line')!;
    expect(line.querySelector('h1')!.textContent?.trim()).toBe('fasteners-s');
    expect(line.querySelector('h1 + .badge-slot .badge')!.textContent).toBe('Running');
  });
});

describe('names and identifiers', () => {
  it('sets an architecture, and a model named for one, in sans; paths, files, server ids and fingerprints in mono', () => {
    for (const v of ['folo-s', 'folo-n', 'yolo26n', 'folo-s-coco80', 'folo-n-best']) expect(identKind(v), v).toBe('name');
    for (const v of ['best.folo', 'D:/data/fasteners', 'run_7d1e', 'm_fast_n', '9f2c1a7b3e4d5c6f', 'folo-run_c3d5-4c1a']) expect(identKind(v), v).toBe('id');
    const { target: shell } = mountShell(() => <><Ident value="folo-s" /><Ident value="run_7d1e" /><Ident value="folo-s" kind="id" /></>);
    expect([...shell.querySelectorAll('.ident')].map((e) => e.classList.contains('mono'))).toEqual([false, true, true]);
  });
});
