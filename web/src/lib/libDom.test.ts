// @vitest-environment happy-dom
// Browser/DOM utility tests: failedStyles, prefs + custom themes, router + navigation guards, and tableExport.
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { signal } from 'fw';
import { toast } from '$lib/ui/toast';
import { keyPrefs } from './ui/keyPrefs';
import { parseThemeFile, type CustomThemeFile, type ParsedFile } from './design/themes';
import { retryFailedStyles, watchFailedStyles } from './failedStyles';
import { PrefsStore, sanitize, THEMES_KEY } from './prefs';
import { hashUrl, parse, router, section, type NavigationGuard, type RouteName } from './router';
import { tabHistory, type TabHistory } from './tabHistory.testing';
import {
  downloadBlob, downloadText, escapeCsvCell, exportTableCsv, exportTableJson,
  pendingBlobRevokeCount, revokePendingBlobUrls, safeFilename, toCsv, toJson, type CsvCell,
} from './tableExport';

const realStorage = localStorage;
const cleanups: (() => void)[] = [];
const defer = (fn: () => void) => void cleanups.push(fn);
const fromOtherTab = (key: string, value: string) => {
  realStorage.setItem(key, value);
  window.dispatchEvent(new StorageEvent('storage', { key, newValue: value }));
};

function wrapStorage(over: Partial<Pick<Storage, 'getItem' | 'setItem' | 'removeItem'>>): Storage {
  return {
    getItem: over.getItem ?? ((k) => realStorage.getItem(k)),
    setItem: over.setItem ?? ((k, v) => realStorage.setItem(k, v)),
    removeItem: over.removeItem ?? ((k) => realStorage.removeItem(k)),
    clear: () => realStorage.clear(),
    key: (i) => realStorage.key(i),
    get length() { return realStorage.length; },
  };
}

afterEach(() => {
  let firstErr: unknown;
  const run = (fn: () => void) => { try { fn(); } catch (err) { firstErr ??= err; } };
  while (cleanups.length) run(cleanups.pop()!);
  run(revokePendingBlobUrls);
  run(() => document.head.replaceChildren());
  run(() => { toast.items = []; });
  run(() => vi.useRealTimers());
  run(() => vi.unstubAllGlobals());
  run(() => vi.restoreAllMocks());
  run(() => realStorage.clear());
  if (firstErr !== undefined) throw firstErr;
});

describe('failedStyles', () => {
  const settings = (window as unknown as { happyDOM: { settings: { handleDisabledFileLoadingAsSuccess: boolean } } }).happyDOM.settings;
  const network = (up: boolean) => void (settings.handleDisabledFileLoadingAsSuccess = up);
  let loaded = new WeakSet<Element>();
  const onLoad = (e: Event) => void loaded.add(e.target as Element);
  const link = (href: string) => {
    const l = Object.assign(document.createElement('link'), { rel: 'stylesheet', crossOrigin: '', href });
    l.setAttribute('nonce', 'n0');
    document.head.appendChild(l);
    return l;
  };
  const sheets = () => [...document.head.querySelectorAll<HTMLLinkElement>('link[rel=stylesheet]')].map((l) => `${l.href.replace('http://x/assets/', '')}${loaded.has(l) ? '' : ' (failed)'}`);

  beforeEach(() => {
    loaded = new WeakSet();
    document.addEventListener('load', onLoad, true);
    defer(() => { document.removeEventListener('load', onLoad, true); network(false); });
    vi.spyOn(process.stderr, 'write').mockImplementation(() => true);
  });

  it('retries failed stylesheets in place preserving order and attributes, deduplicates concurrent retries, and ignores non-stylesheets', async () => {
    defer(watchFailedStyles());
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

    network(false); link('http://x/assets/shared-2.css');
    await expect(retryFailedStyles()).resolves.toBeUndefined();
    expect(sheets()).toEqual(['index-1.css', 'shared-1.css', 'Overview-1.css', 'shared-2.css (failed)']);
    network(true);
    await expect(retryFailedStyles()).resolves.toBeUndefined();
    expect(sheets()).toEqual(['index-1.css', 'shared-1.css', 'Overview-1.css', 'shared-2.css']);

    network(false); link('http://x/assets/shared-3.css');
    network(true);
    await Promise.all([retryFailedStyles(), retryFailedStyles()]);
    expect(sheets()).toEqual(['index-1.css', 'shared-1.css', 'Overview-1.css', 'shared-2.css', 'shared-3.css']);

    const icon = Object.assign(document.createElement('link'), { rel: 'icon', href: 'http://x/favicon.svg' });
    document.head.appendChild(icon);
    icon.dispatchEvent(new Event('error'));
    await expect(retryFailedStyles()).resolves.toBeUndefined();
    expect(document.head.lastElementChild).toBe(icon);
  });
});

describe('prefs & themes', () => {
  const KEY = 'folo.prefs';
  const read = () => JSON.parse(localStorage.getItem(KEY)!) as Record<string, unknown>;
  const file = (name: string, text: string): ParsedFile => ({ file: name, ...parseThemeFile(text) });
  const night: CustomThemeFile = { folo_theme: 1, id: 'night', name: 'Night', mode: 'dark', base: 'midnight', color: { bg: { app: '#0B0D12' } } };
  const theme = (id: string, name = id.toUpperCase()) => file(`${id}.json`, JSON.stringify({ ...night, id, name }));
  const ids = (p: PrefsStore) => p.customThemes.map((t) => t.id);
  const storedIds = () => (JSON.parse(realStorage.getItem(THEMES_KEY)!) as { id: string }[]).map((t) => t.id);

  beforeEach(() => realStorage.clear());

  it('merges preferences across tabs, recovers from write errors, syncs singleKeys, and sanitizes bad types', () => {
    const a = new PrefsStore(), b = new PrefsStore();
    a.theme = 'light'; a.units = 'metric'; a.serverUrl = 'http://gpu-box:7878/';
    b.sidebarCollapsed = true;
    expect(read()).toMatchObject({ theme: 'light', units: 'metric', serverUrl: 'http://gpu-box:7878', sidebarCollapsed: true });
    expect(localStorage.getItem('folo.theme')).toBe('light');
    fromOtherTab(KEY, JSON.stringify({ ...read(), later: 1 }));
    b.units = 'binary';
    expect(read()).toMatchObject({ later: 1, theme: 'light', units: 'binary' });

    realStorage.clear();
    const c = new PrefsStore();
    const full = vi.spyOn(localStorage, 'setItem').mockImplementation(() => { throw new DOMException('full', 'QuotaExceededError'); });
    c.serverUrl = 'http://gpu-box:7878';
    full.mockRestore();
    expect(localStorage.getItem(KEY)).toBeNull();
    c.sidebarCollapsed = true;
    expect(read()).toMatchObject({ serverUrl: 'http://gpu-box:7878', sidebarCollapsed: true });

    realStorage.clear();
    const d = new PrefsStore();
    const full2 = vi.spyOn(localStorage, 'setItem').mockImplementation(() => { throw new DOMException('full', 'QuotaExceededError'); });
    d.units = 'metric';
    full2.mockRestore();
    fromOtherTab(KEY, JSON.stringify({ theme: 'dark', serverUrl: '', units: 'binary', sidebarCollapsed: true, labelAgent: null }));
    expect([d.units, d.sidebarCollapsed]).toEqual(['metric', true]);
    d.theme = 'light';
    expect(read()).toMatchObject({ units: 'metric', sidebarCollapsed: true, theme: 'light' });

    realStorage.clear();
    const e = new PrefsStore();
    expect([e.theme, e.units, e.sidebarCollapsed, e.serverUrl]).toEqual(['dark', 'binary', false, '']);
    fromOtherTab(KEY, JSON.stringify({ theme: 'light', serverUrl: 'http://gpu-box:7878', units: 'metric', sidebarCollapsed: true, labelAgent: null }));
    fromOtherTab('folo.theme', 'light');
    expect([e.theme, e.resolvedTheme, e.units, e.sidebarCollapsed, e.serverUrl]).toEqual(['light', 'light', 'metric', true, '']);
    realStorage.clear();
    window.dispatchEvent(new StorageEvent('storage', { key: null }));
    expect([e.theme, e.units, e.sidebarCollapsed]).toEqual(['dark', 'binary', false]);

    localStorage.setItem(KEY, JSON.stringify({ labelAgent: 'antigravity' }));
    const ag = new PrefsStore();
    expect(ag.labelAgent).toBe('antigravity');
    ag.units = 'metric';
    expect(read()).toMatchObject({ labelAgent: 'antigravity', units: 'metric' });

    realStorage.clear();
    const l1 = new PrefsStore();
    expect([l1.lossSmoothing, l1.lossScale]).toEqual(['0.98', 'log']);
    l1.lossSmoothing = '0'; l1.lossScale = 'lin';
    expect(read()).toMatchObject({ lossSmoothing: '0', lossScale: 'lin' });
    const l2 = new PrefsStore();
    expect([l2.lossSmoothing, l2.lossScale]).toEqual(['0', 'lin']);
    fromOtherTab(KEY, JSON.stringify({ ...read(), lossSmoothing: '0.6', lossScale: 'log' }));
    expect([l2.lossSmoothing, l2.lossScale]).toEqual(['0.6', 'log']);
    localStorage.setItem(KEY, JSON.stringify({ lossSmoothing: '0.5', lossScale: 'exp' }));
    expect([new PrefsStore().lossSmoothing, new PrefsStore().lossScale]).toEqual(['0.98', 'log']);

    fromOtherTab('folo.singleKeys', 'off'); expect(keyPrefs.singleKeys).toBe(false);
    fromOtherTab('folo.singleKeys', 'on'); expect(keyPrefs.singleKeys).toBe(true);

    for (const stored of [
      { serverUrl: 42, theme: 'neon', units: 7, sidebarCollapsed: 'yes', labelAgent: 'gpt' },
      { serverUrl: null, theme: null, units: null, sidebarCollapsed: null, labelAgent: null },
      [1, 2, 3], 'http://x',
    ]) {
      realStorage.clear();
      localStorage.setItem(KEY, JSON.stringify(stored));
      const p = new PrefsStore();
      expect([p.serverUrl, p.theme, p.units, p.sidebarCollapsed, p.labelAgent]).toEqual(['', 'dark', 'binary', false, null]);
    }
    realStorage.clear();
    localStorage.setItem(KEY, JSON.stringify({ serverUrl: 'http://gpu-box:7878', theme: 'light', units: 'metric', sidebarCollapsed: 1, later: { a: 1 } }));
    const keep = new PrefsStore();
    expect([keep.serverUrl, keep.theme, keep.units, keep.sidebarCollapsed]).toEqual(['http://gpu-box:7878', 'light', 'metric', false]);
    keep.units = 'binary';
    expect(read()).toMatchObject({ later: { a: 1 }, serverUrl: 'http://gpu-box:7878', units: 'binary' });
    realStorage.clear();
    const p2 = new PrefsStore();
    fromOtherTab(KEY, JSON.stringify({ theme: 5, sidebarCollapsed: 'yes' }));
    expect([p2.theme, p2.sidebarCollapsed]).toEqual(['dark', false]);
  });

  it('manages theme slots, mode switching, custom themes, cross-tab sync, catalog identity, and broken storage', () => {
    const p = new PrefsStore();
    expect([p.darkTheme, p.lightTheme, p.activeTheme.id]).toEqual(['dark', 'light', 'dark']);
    p.theme = 'light';
    expect(p.activeTheme).toMatchObject({ id: 'light', base: 'light', mode: 'light', vars: [] });

    realStorage.clear();
    expect(sanitize({ darkTheme: 'gone', lightTheme: 7 })).toMatchObject({ darkTheme: 'gone', lightTheme: 'light' });
    localStorage.setItem(KEY, JSON.stringify({ theme: 'dark', darkTheme: 'gone' }));
    const g = new PrefsStore();
    expect([g.darkTheme, g.activeTheme.id, g.slotTheme('dark').id]).toEqual(['gone', 'dark', 'dark']);
    g.installThemes([file('gone.json', JSON.stringify({ ...night, id: 'gone' }))]);
    expect(g.activeTheme).toMatchObject({ id: 'gone', custom: true });

    realStorage.clear();
    const s = new PrefsStore();
    expect(s.useTheme('paper')).toBe(true);
    expect([s.theme, s.lightTheme, s.darkTheme, s.activeTheme.id]).toEqual(['light', 'paper', 'dark', 'paper']);
    s.useTheme('midnight');
    expect([s.theme, s.darkTheme, s.lightTheme]).toEqual(['dark', 'midnight', 'paper']);
    s.theme = 'system'; s.useTheme('contrast-light');
    expect([s.theme, s.lightTheme, s.useTheme('nothing')]).toEqual(['system', 'contrast-light', false]);
    expect(read()).toMatchObject({ theme: 'system', darkTheme: 'midnight', lightTheme: 'contrast-light' });
    const q = new PrefsStore();
    expect([q.theme, q.darkTheme, q.lightTheme]).toEqual(['system', 'midnight', 'contrast-light']);

    realStorage.clear();
    const c = new PrefsStore();
    expect(c.installThemes([file('night.json', JSON.stringify(night)), file('bad.json', '{')]).map((x) => x.ok)).toEqual([true, false]);
    expect(JSON.parse(localStorage.getItem(THEMES_KEY)!)).toEqual([night]);
    expect(c.themesFor('dark').map((t) => t.id)).toEqual(['dark', 'midnight', 'dim', 'contrast-dark', 'night']);
    c.useTheme('night');
    expect(c.activeTheme).toMatchObject({ id: 'night', base: 'midnight', vars: [['--bg-app', '#0b0d12']] });
    c.removeTheme('night');
    expect([c.darkTheme, c.activeTheme.id, c.customThemes.length, JSON.parse(localStorage.getItem(THEMES_KEY)!)]).toEqual(['night', 'dark', 0, []]);

    realStorage.clear();
    const t = new PrefsStore();
    fromOtherTab(THEMES_KEY, JSON.stringify([night]));
    fromOtherTab(KEY, JSON.stringify({ theme: 'dark', darkTheme: 'night' }));
    expect(t.activeTheme.id).toBe('night');
    new PrefsStore().installThemes([file('b.json', JSON.stringify({ ...night, id: 'b', name: 'B' }))]);
    fromOtherTab(THEMES_KEY, localStorage.getItem(THEMES_KEY)!);
    expect(ids(t)).toEqual(['night', 'b']);
    realStorage.clear();
    window.dispatchEvent(new StorageEvent('storage', { key: null }));
    expect([t.customThemes.length, t.activeTheme.id]).toEqual([0, 'dark']);

    realStorage.clear();
    const cat = new PrefsStore();
    cat.installThemes([
      file('z.json', JSON.stringify({ ...night, id: 'zulu', name: 'Zulu' })),
      file('a.json', JSON.stringify({ ...night, id: 'amber', name: 'Amber', mode: 'light', base: 'paper' })),
    ]);
    expect([ids(cat), cat.installedThemes.map((x) => x.id)]).toEqual([['zulu', 'amber'], ['amber', 'zulu']]);
    const list = cat.themesFor('dark');
    expect(cat.themesFor('dark')).toBe(list);
    expect(cat.slotTheme('dark')).toBe(list[0]);
    expect(cat.installedThemes[1]).toBe(list.at(-1));
    expect(cat.installedThemes[0]).toBe(cat.themesFor('light').at(-1));
    cat.installThemes([file('m.json', JSON.stringify({ ...night, id: 'm', name: 'M' }))]);
    expect(cat.themesFor('dark')).not.toBe(list);

    realStorage.clear();
    localStorage.setItem(THEMES_KEY, '[{"folo_theme":1');
    expect(new PrefsStore().customThemes).toEqual([]);
    localStorage.setItem(THEMES_KEY, JSON.stringify([night, { ...night, id: 'x', mode: 'grey' }]));
    expect(ids(new PrefsStore())).toEqual(['night']);
  });

  it('handles quota-full, blocked, null, and opaque-origin localStorage for custom themes', async () => {
    let refuse = true;
    vi.stubGlobal('localStorage', wrapStorage({
      setItem: (k, v) => { if (refuse && k === THEMES_KEY) throw new DOMException('full', 'QuotaExceededError'); realStorage.setItem(k, v); },
    }));
    const p = new PrefsStore();
    expect(p.installThemes([theme('a')])[0]).toMatchObject({ ok: true, replaced: false });
    expect([p.themesUnsaved, localStorage.getItem(THEMES_KEY), p.useTheme('a')]).toEqual([true, null, true]);
    expect(p.installThemes([theme('b')])[0]).toMatchObject({ ok: true, replaced: false });
    expect([ids(p), p.activeTheme.id]).toEqual([['a', 'b'], 'a']);
    expect(p.installThemes([theme('a')])[0]).toMatchObject({ ok: true, replaced: true });
    fromOtherTab(THEMES_KEY, JSON.stringify([{ ...night, id: 'c', name: 'C' }]));
    expect(ids(p)).toEqual(['c', 'a', 'b']);
    refuse = false;
    p.removeTheme('c');
    expect([p.themesUnsaved, storedIds()]).toEqual([false, ['a', 'b']]);

    realStorage.clear();
    const p2 = new PrefsStore();
    p2.installThemes([theme('a'), theme('b')]);
    refuse = true;
    p2.removeTheme('a');
    expect([ids(p2), p2.themesUnsaved, storedIds()]).toEqual([['b'], true, ['a', 'b']]);
    p2.installThemes([theme('c')]);
    expect(ids(p2)).toEqual(['b', 'c']);
    fromOtherTab(KEY, JSON.stringify({ theme: 'dark' }));
    window.dispatchEvent(new StorageEvent('storage', { key: THEMES_KEY }));
    expect(ids(p2)).toEqual(['b', 'c']);

    vi.stubGlobal('localStorage', null);
    const nl = new PrefsStore();
    expect(nl.installThemes([theme('aaa')])).toEqual([{ file: 'aaa.json', ok: true, id: 'aaa', name: 'AAA', replaced: false }]);
    expect([ids(nl), nl.themesUnsaved, nl.themesFor('dark').map((t) => t.id).includes('aaa'), nl.useTheme('aaa'), nl.activeTheme.id]).toEqual([['aaa'], true, true, true, 'aaa']);
    expect(nl.installThemes([theme('bbb')])[0]).toMatchObject({ ok: true, replaced: false });
    expect(nl.installThemes([theme('aaa', 'Again')])[0]).toMatchObject({ ok: true, replaced: true });
    expect(ids(nl)).toEqual(['aaa', 'bbb']);
    nl.removeTheme('aaa');
    expect([ids(nl), nl.activeTheme.id]).toEqual([['bbb'], 'dark']);

    vi.unstubAllGlobals();
    realStorage.clear();
    realStorage.setItem(THEMES_KEY, JSON.stringify([{ ...night, id: 'old', name: 'Old' }]));
    let blocked = false;
    const fail = () => { if (blocked) throw new DOMException('blocked', 'SecurityError'); };
    vi.stubGlobal('localStorage', wrapStorage({
      getItem: (k) => (fail(), realStorage.getItem(k)),
      setItem: (k, v) => (fail(), realStorage.setItem(k, v)),
      removeItem: (k) => (fail(), realStorage.removeItem(k)),
    }));
    const blk = new PrefsStore();
    expect(ids(blk)).toEqual(['old']);
    blocked = true;
    blk.installThemes([theme('a'), theme('b')]);
    blk.removeTheme('old');
    expect([ids(blk), blk.themesUnsaved]).toEqual([['a', 'b'], true]);
    blk.removeTheme('a');
    expect([ids(blk), blk.useTheme('b')]).toEqual([['b'], true]);
    window.dispatchEvent(new StorageEvent('storage', { key: THEMES_KEY }));
    expect(ids(blk)).toEqual(['b']);
    blocked = false;
    realStorage.setItem(THEMES_KEY, JSON.stringify([{ ...night, id: 'old', name: 'Old' }, { ...night, id: 'other', name: 'Other' }]));
    window.dispatchEvent(new StorageEvent('storage', { key: THEMES_KEY }));
    expect([ids(blk), blk.themesUnsaved]).toEqual([['other', 'b'], true]);
    blk.installThemes([theme('c')]);
    expect([ids(blk), blk.themesUnsaved, storedIds()]).toEqual([['other', 'b', 'c'], false, ['other', 'b', 'c']]);

    vi.unstubAllGlobals();
    realStorage.clear();
    const own = Object.getOwnPropertyDescriptor(globalThis, 'localStorage');
    Object.defineProperty(globalThis, 'localStorage', { configurable: true, get() { throw new DOMException('denied', 'SecurityError'); } });
    try {
      expect(() => typeof localStorage).toThrow('denied');
      vi.resetModules();
      const { prefs } = await import('./prefs');
      const { keyPrefs: kp } = await import('./ui/keyPrefs');
      expect([prefs.theme, prefs.darkTheme, prefs.customThemes, kp.singleKeys]).toEqual(['dark', 'dark', [], true]);
      expect(prefs.installThemes([theme('aaa')])).toEqual([{ file: 'aaa.json', ok: true, id: 'aaa', name: 'AAA', replaced: false }]);
      expect([ids(prefs), prefs.themesUnsaved, prefs.useTheme('aaa'), prefs.activeTheme.id]).toEqual([['aaa'], true, true, 'aaa']);
      prefs.theme = 'light';
      expect(prefs.resolvedTheme).toBe('light');
      window.dispatchEvent(new StorageEvent('storage', { key: THEMES_KEY }));
      expect(ids(prefs)).toEqual(['aaa']);
    } finally {
      if (own) Object.defineProperty(globalThis, 'localStorage', own);
      else delete (globalThis as { localStorage?: Storage }).localStorage;
      vi.resetModules();
    }
    expect(localStorage.getItem(THEMES_KEY)).toBeNull();
  });
});

describe('router & navigation guards', () => {
  const JOB = '/datasets/label/lb_1';

  it('parses hashes, maps sections, rewrites direct path URLs, and holds route reactively', () => {
    const parseCases: [string, Partial<{ name: RouteName; path: string; params: Record<string, string> }>][] = [
      ['', { name: 'overview', path: '/' }], ['#/', { name: 'overview', path: '/' }], ['#', { name: 'overview', path: '/' }],
      ['#?tab=1', { name: 'overview', path: '/' }], ['#//', { name: 'overview', path: '/' }], ['#///', { name: 'overview', path: '/' }],
      ['#//?x=1', { name: 'overview', path: '/' }], ['#/runs/run%207d1e', { name: 'run', params: { id: 'run 7d1e' } }],
      ['#/runs/new', { name: 'run-new' }], ['#/runs/compare?ids=a,b', { name: 'run-compare' }], ['#/datasets/label', { name: 'label-jobs' }],
      ['#/datasets/label/lb_3f9a?image=17&show=failed', { name: 'label-job', params: { id: 'lb_3f9a' } }],
      ['#/datasets/labels', { name: 'dataset', params: { id: 'labels' } }], ['#/datasets/label/lb_1/x', { name: 'not-found' }],
      ['#/datasets/%ZZ', { name: 'not-found' }], ['#/nope/nope', { name: 'not-found' }],
      ['#a', { name: 'not-found', path: 'a' }], ['#x?tab=1', { name: 'not-found', path: 'x' }],
    ];
    for (const [h, want] of parseCases) expect(parse(h), h).toMatchObject(want);
    const ds = parse('#/datasets/ds_1/?split=val&class=2');
    expect([ds.name, ds.query.get('split'), ds.query.get('class'), parse('#/datasets/label?new=1').query.get('new'), parse('#/datasets/label/lb_3f9a?image=17&show=failed').query.get('image')]).toEqual([
      'dataset', 'val', '2', '1', '17',
    ]);
    const q = parse('#/runs?q=why?what=1&tag=a?b');
    expect([q.name, q.path, q.query.get('q'), q.query.get('tag')]).toEqual(['runs', '/runs', 'why?what=1', 'a?b']);

    for (const [r, want] of [['run', 'runs'], ['run-new', 'runs'], ['dataset', 'datasets'], ['model', 'models'], ['label-jobs', 'datasets'], ['label-job', 'datasets']] as [RouteName, string][])
      expect(section(r)).toBe(want);

    const at = (pathname: string, search = '', hash = '') => hashUrl({ pathname, search, hash });
    for (const [p, s, h, want] of [
      ['/datasets', '', '', '/#/datasets'], ['/runs/run_7d1e', '', '', '/#/runs/run_7d1e'], ['/runs/new', '', '', '/#/runs/new'],
      ['/models/m_31aa/', '', '', '/#/models/m_31aa'], ['/playground', '?mock=1', '', '/?mock=1#/playground'],
      ['/settings', '', '', '/#/settings'], ['/datasets/label/lb_1', '', '', '/#/datasets/label/lb_1'],
      ['/datasets', '', '#/datasets', '/#/datasets'], ['/datasets', '', '#/runs?ids=a', '/#/runs?ids=a'],
      ['/', '', '', null], ['///', '', '', null], ['/', '', '#/runs', null], ['/index.html', '', '', null],
      ['/run/definitely-missing', '', '', '/#/run/definitely-missing'],
      ['/run/definitely-missing', '?mock=1&foo=bar', '', '/?mock=1#/run/definitely-missing?foo=bar'],
      ['/nope/nope', '', '', '/#/nope/nope'], ['/nope/nope', '', '#/runs', '/#/runs'], ['/favicon.svg', '', '', '/#/favicon.svg'],
    ] as [string, string, string, string | null][]) expect(at(p, s, h), `${p}${s}${h}`).toBe(want);
    expect(parse(at('/run/definitely-missing')!.slice(1))).toMatchObject({ name: 'not-found', path: '/run/definitely-missing' });
    const route = (url: string | null) => parse(url!.slice(url!.indexOf('#')));
    const retry = at('/runs/new', '?from=run_a&batch=8');
    expect([retry, Object.fromEntries(route(retry).query)]).toEqual(['/#/runs/new?from=run_a&batch=8', { from: 'run_a', batch: '8' }]);
    const cmp = at('/runs/compare', '?ids=a,b');
    expect([route(cmp).name, route(cmp).query.get('ids')]).toEqual(['run-compare', 'a,b']);
    const both = at('/runs/new', '?mock=1&from=run%20a%26b&scenario=gpu-unplugged&name=caf%C3%A9+n2');
    expect(both).toMatch(/^\/\?mock=1&scenario=gpu-unplugged#\/runs\/new\?/);
    expect(new URLSearchParams(both!.slice(0, both!.indexOf('#')).replace(/^\/\?/, '')).get('mock')).toBe('1');
    expect(Object.fromEntries(route(both).query)).toEqual({ from: 'run a&b', name: 'café n2' });
    expect([
      hashUrl({ pathname: '/studio/runs', search: '', hash: '' }, '/studio/'),
      hashUrl({ pathname: '/studio/nope', search: '', hash: '' }, '/studio/'),
      hashUrl({ pathname: '/other/runs', search: '', hash: '' }, '/studio/'),
    ]).toEqual(['/studio/#/runs', '/studio/#/nope', null]);

    router.route = parse('#/runs/run_a');
    const ready = signal(false);
    const release = router.holdWhile((to) => to.name === 'model' && !ready.get());
    defer(() => { release(); router.route = parse('#/'); });
    router.route = parse('#/models/model_b');
    expect([router.location.params.id, router.route.params.id]).toEqual(['model_b', 'run_a']);
    ready.set(true);
    expect(router.route.params.id).toBe('model_b');
    router.route = parse('#/runs/run_c');
    expect(router.route.params.id).toBe('run_c');
  });

  describe('guards', () => {
    let tab: TabHistory;
    const addGuard = (g: NavigationGuard) => { const off = router.guard(g); defer(off); return off; };
    const hold = () => {
      const held: { to: string; proceed: () => void }[] = [];
      const off = addGuard((to, proceed) => (held.push({ to: to.path, proceed }), false));
      return { held, off };
    };

    beforeEach(() => {
      tab = tabHistory();
      router.go('/', { replace: true });
      router.go('/datasets');
      router.go(`${JOB}?image=3`);
    });

    it('holds router.go and replace, continuing when the page proceeds', () => {
      const { held } = hold();
      router.go('/runs');
      expect([router.route.path, location.hash, held.map((h) => h.to)]).toEqual([JOB, `#${JOB}?image=3`, ['/runs']]);
      held[0]!.proceed();
      expect([router.route.path, tab.hashes()]).toEqual(['/runs', ['#/', '#/datasets', `#${JOB}?image=3`, '#/runs']]);
      router.go(`${JOB}?image=3`, { replace: true }); held.at(-1)!.proceed();
      router.go(`${JOB}?image=4`, { replace: true });
      expect(router.route.query.get('image')).toBe('3');
      held.at(-1)!.proceed();
      expect([router.route.query.get('image'), tab.hashes()]).toEqual(['4', ['#/', '#/datasets', `#${JOB}?image=3`, `#${JOB}?image=4`]]);
    });

    it('holds a followed link and continues to it when the page proceeds', async () => {
      const { held } = hold();
      tab.follow('#/runs');
      await tab.settle();
      expect([router.route.path, location.hash, held.map((h) => h.to), tab.at()]).toEqual([JOB, `#${JOB}?image=3`, ['/runs'], 2]);
      held[0]!.proceed();
      await tab.settle();
      expect([router.route.path, location.hash, tab.at()]).toEqual(['/runs', '#/runs', 3]);
      expect(tab.hashes()).toEqual(['#/', '#/datasets', `#${JOB}?image=3`, '#/runs']);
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

    it('preserves history on held Back, supports multi-step Back, microtask proceed/go, pre-app entries, non-canonical hash, and guard chaining', async () => {
      const { held, off } = hold();
      tab.back(); await tab.settle();
      expect([held.map((h) => h.to), router.route.path, location.hash, tab.at()]).toEqual([['/datasets'], JOB, `#${JOB}?image=3`, 2]);
      expect(tab.hashes()).toEqual(['#/', '#/datasets', `#${JOB}?image=3`]);
      off();
      tab.back(); await tab.settle(); expect(router.route.path).toBe('/datasets');
      tab.forward(); await tab.settle(); expect([router.route.path, router.route.query.get('image')]).toEqual([JOB, '3']);

      const h2 = hold();
      history.go(-2); await tab.settle();
      expect([h2.held.map((h) => h.to), router.route.path, tab.at()]).toEqual([['/'], JOB, 2]);
      h2.held[0]!.proceed(); await tab.settle();
      expect([router.route.path, location.hash, tab.at()]).toEqual(['/', '#/', 0]);
      expect(tab.hashes()).toEqual(['#/', '#/datasets', `#${JOB}?image=3`]);
      tab.forward(); await tab.settle();
      expect([h2.held.map((h) => h.to), router.route.path, tab.at()]).toEqual([['/', '/datasets'], '/', 0]);
      h2.off();

      tab.forward(); await tab.settle(); tab.forward(); await tab.settle();
      let asked = 0;
      let offM = addGuard((_to, proceed) => (asked++ ? true : (queueMicrotask(proceed), false)));
      tab.back(); await tab.settle();
      expect([router.route.path, location.hash, tab.at()]).toEqual(['/datasets', '#/datasets', 1]);
      expect(tab.hashes()).toEqual(['#/', '#/datasets', `#${JOB}?image=3`]);
      asked = 0; offM();
      offM = addGuard((_to, proceed) => (asked++ ? true : (queueMicrotask(() => (proceed(), router.go('/models'))), false)));
      tab.back(); await tab.settle();
      expect([router.route.path, location.hash]).toEqual(['/models', '#/models']);
      offM();
      let seenHash = '';
      const off3 = addGuard((to) => { queueMicrotask(() => { seenHash = location.hash; off3(); router.go(to.path); }); return false; });
      tab.back(); await tab.settle();
      expect([seenHash, router.route.path, location.hash]).toEqual(['#/', '/', '#/']);

      const seen: string[] = [];
      const offSeen = addGuard((to) => (seen.push(`${to.path}?${String(to.query)}`), true));
      tab.follow('#/runs?q=hello%20world'); await tab.settle();
      window.dispatchEvent(new HashChangeEvent('hashchange')); await tab.settle();
      expect([router.route.name, router.route.query.get('q'), seen]).toEqual(['runs', 'hello world', ['/runs?q=hello+world']]);
      offSeen();

      const log: string[] = [];
      let p1!: () => void, p2!: () => void;
      const g1 = addGuard((_to, p) => (log.push('g1'), (p1 = p), false));
      const g2 = addGuard((_to, p) => (log.push('g2'), (p2 = p), false));
      router.go('/models'); expect([log, router.route.path]).toEqual([['g1'], '/runs']);
      p1(); expect([log, router.route.path]).toEqual([['g1', 'g2'], '/runs']);
      p2(); expect(router.route.path).toBe('/models');
      g1(); g2();

      vi.restoreAllMocks();
      router.go(`${JOB}?image=3`, { replace: true });
      tab = tabHistory(['#/datasets']);
      const pre = hold();
      vi.useFakeTimers();
      tab.back();
      await vi.advanceTimersByTimeAsync(1200);
      vi.useRealTimers();
      expect([pre.held.map((h) => h.to), router.route.path, location.hash]).toEqual([['/datasets'], JOB, `#${JOB}?image=3`]);
      pre.held[0]!.proceed(); await tab.settle();
      expect([router.route.path, location.hash]).toEqual(['/datasets', '#/datasets']);
    });
  });
});

describe('tableExport', () => {
  it('escapes RFC-4180 cells, builds CSV/JSON/filenames, downloads blobs, and revokes timers cleanly', async () => {
    const cases: [CsvCell, string][] = [
      [null, ''], [undefined, ''], [true, 'true'], [false, 'false'],
      [0.842, '0.842'], [-0.05, '-0.05'], [-42, '-42'], [Number.NaN, ''], [Number.POSITIVE_INFINITY, ''],
      ['plain', 'plain'], ['a, b', '"a, b"'], ['say "hi"', '"say ""hi"""'], ['line1\nline2', '"line1\nline2"'],
      ['=SUM(A1:A2)', "'=SUM(A1:A2)"], ['+1+1', "'+1+1"], ['-2+3', "'-2+3"], ['@SUM(A1:A2)', "'@SUM(A1:A2)"],
      ['@SUM(1,2)', `"'@SUM(1,2)"`], ['\uFF1DSUM(A1)', "'\uFF1DSUM(A1)"], ['\uFF0B1+1', "'\uFF0B1+1"],
      ['\uFF0D2+3', "'\uFF0D2+3"], ['\uFF20SUM(A1)', "'\uFF20SUM(A1)"], ['  =CMD()', "'  =CMD()"],
      ['  \uFF1DCMD()', "'  \uFF1DCMD()"], ['\t=1', "'\t=1"], ['\nfoo', `"'\nfoo"`], ['\rfoo', `"'\rfoo"`],
      ['=HYPERLINK("http://x","a,b")', `"'=HYPERLINK(""http://x"",""a,b"")"`],
    ];
    for (const [input, want] of cases) expect(escapeCsvCell(input)).toBe(want);

    expect(toCsv(['=Header', 'Score'], [['=evil,1', -0.04], ['ok', null]])).toBe("'=Header,Score\r\n\"'=evil,1\",-0.04\r\nok,\r\n");
    expect(toJson({ a: 1 })).toBe('{\n  "a": 1\n}\n');
    expect(() => toJson(undefined)).toThrow();
    expect([
      safeFilename('Sorting tray, night shift (v2)!', 'csv'), safeFilename('   ///   ', 'json'),
      safeFilename('a'.repeat(120), 'csv'), safeFilename(`${'a'.repeat(79)} bbb`, 'csv'),
    ]).toEqual(['sorting-tray-night-shift-v2.csv', 'export.json', `${'a'.repeat(80)}.csv`, `${'a'.repeat(79)}.csv`]);

    vi.useFakeTimers();
    const created: Array<{ blob: Blob; url: string }> = [], revoked: string[] = [], clicked: Array<{ href: string; download: string }> = [];
    vi.spyOn(URL, 'createObjectURL').mockImplementation((b) => { const url = `blob:test/${created.length}`; created.push({ blob: b as Blob, url }); return url; });
    vi.spyOn(URL, 'revokeObjectURL').mockImplementation((u) => revoked.push(u));
    vi.spyOn(HTMLAnchorElement.prototype, 'click').mockImplementation(function (this: HTMLAnchorElement) { clicked.push({ href: this.href, download: this.download }); });

    expect([exportTableCsv('Fasteners Val', ['col'], [['v']]), exportTableJson('Fasteners Val', { ok: true })]).toEqual([true, true]);
    expect(clicked).toEqual([{ href: 'blob:test/0', download: 'fasteners-val.csv' }, { href: 'blob:test/1', download: 'fasteners-val.json' }]);
    expect([created[0]!.blob.type, created[1]!.blob.type]).toEqual(['text/csv;charset=utf-8', 'application/json;charset=utf-8']);
    expect([await created[0]!.blob.text(), await created[1]!.blob.text()]).toEqual(['col\r\nv\r\n', '{\n  "ok": true\n}\n']);
    expect(document.querySelectorAll('a[download]')).toHaveLength(0);
    vi.advanceTimersByTime(1000);
    expect(revoked).toEqual(['blob:test/0', 'blob:test/1']);

    const circular: Record<string, unknown> = {};
    circular.self = circular;
    expect([exportTableJson('bad', circular), exportTableJson('undef', undefined)]).toEqual([false, false]);
    expect(toast.items.some((t) => t.title === 'Download failed' && t.tone === 'error')).toBe(true);

    toast.items = [];
    vi.spyOn(HTMLAnchorElement.prototype, 'click').mockImplementation(() => { throw new Error('blocked'); });
    expect(downloadText('x', 'x.csv', 'text/csv')).toBe(false);
    expect(revoked).toContain('blob:test/2');
    expect(toast.items.some((t) => t.title === 'Download failed' && t.tone === 'error')).toBe(true);
    expect(pendingBlobRevokeCount()).toBe(0);

    vi.spyOn(HTMLAnchorElement.prototype, 'click').mockImplementation(() => {});
    const beforeLen = revoked.length;
    expect([downloadBlob(new Blob(['a']), 'a.png'), downloadBlob(new Blob(['b']), 'b.png'), pendingBlobRevokeCount()]).toEqual([true, true, 2]);
    revokePendingBlobUrls();
    expect([pendingBlobRevokeCount(), revoked.slice(beforeLen)]).toEqual([0, ['blob:test/3', 'blob:test/4']]);
    vi.advanceTimersByTime(5000);
    expect(revoked).toHaveLength(beforeLen + 2);
  });
});
