// @vitest-environment happy-dom
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { signal } from 'fw';
import { toast } from '$lib/ui/toast';
import { keyPrefs } from './ui/keyPrefs';
import { parseThemeFile, type CustomThemeFile, type ParsedFile } from './design/themes';
import { retryFailedStyles, watchFailedStyles } from './failedStyles';
import { PrefsStore, sanitize, THEMES_KEY } from './prefs';
import { hashUrl, parse, router, section, type NavigationGuard, type RouteName } from './router';
import { tabHistory, type TabHistory } from './tabHistory.testing';
import { downloadBlob, downloadText, escapeCsvCell, exportTableCsv, exportTableJson, pendingBlobRevokeCount, revokePendingBlobUrls, safeFilename, toCsv, toJson, type CsvCell } from './tableExport';

const realStorage = localStorage;
const cleanups: (() => void)[] = [];
const defer = (fn: () => void) => void cleanups.push(fn);
const fromOtherTab = (key: string, value: string) => { realStorage.setItem(key, value); window.dispatchEvent(new StorageEvent('storage', { key, newValue: value })); };
const wrapStorage = (over: Partial<Pick<Storage, 'getItem' | 'setItem' | 'removeItem'>>): Storage => ({
  getItem: over.getItem ?? ((k) => realStorage.getItem(k)), setItem: over.setItem ?? ((k, v) => realStorage.setItem(k, v)),
  removeItem: over.removeItem ?? ((k) => realStorage.removeItem(k)), clear: () => realStorage.clear(), key: (i) => realStorage.key(i), get length() { return realStorage.length; },
});

afterEach(() => {
  while (cleanups.length) cleanups.pop()!();
  revokePendingBlobUrls(); document.head.replaceChildren(); toast.items = [];
  vi.useRealTimers(); vi.unstubAllGlobals(); vi.restoreAllMocks(); realStorage.clear();
});

describe('failedStyles', () => {
  const settings = (window as unknown as { happyDOM: { settings: { handleDisabledFileLoadingAsSuccess: boolean } } }).happyDOM.settings;
  const network = (up: boolean) => void (settings.handleDisabledFileLoadingAsSuccess = up);
  let loaded = new WeakSet<Element>();
  const onLoad = (e: Event) => void loaded.add(e.target as Element);
  const link = (href: string) => { const l = Object.assign(document.createElement('link'), { rel: 'stylesheet', crossOrigin: '', href }); l.setAttribute('nonce', 'n0'); document.head.appendChild(l); return l; };
  const sheets = () => [...document.head.querySelectorAll<HTMLLinkElement>('link[rel=stylesheet]')].map((l) => `${l.href.replace('http://x/assets/', '')}${loaded.has(l) ? '' : ' (failed)'}`);

  beforeEach(() => { loaded = new WeakSet(); document.addEventListener('load', onLoad, true); defer(() => { document.removeEventListener('load', onLoad, true); network(false); }); vi.spyOn(process.stderr, 'write').mockImplementation(() => true); });

  it('retries failed stylesheets in place preserving order/attrs, deduplicates concurrent retries, and ignores icons', async () => {
    defer(watchFailedStyles());
    network(true); link('http://x/assets/a.css');
    network(false); const dead = link('http://x/assets/b.css');
    network(true); link('http://x/assets/c.css');
    expect(sheets()).toEqual(['a.css', 'b.css (failed)', 'c.css']);
    await Promise.all([retryFailedStyles(), retryFailedStyles()]);
    const again = document.head.querySelectorAll('link')[1]!;
    expect([sheets(), again !== dead, again.getAttribute('nonce')]).toEqual([['a.css', 'b.css', 'c.css'], true, 'n0']);
    const icon = Object.assign(document.createElement('link'), { rel: 'icon', href: 'http://x/favicon.svg' });
    document.head.appendChild(icon); icon.dispatchEvent(new Event('error'));
    await retryFailedStyles(); expect(document.head.lastElementChild).toBe(icon);
  });
});

describe('prefs & themes', () => {
  const KEY = 'folo.prefs';
  const read = () => JSON.parse(localStorage.getItem(KEY)!) as Record<string, unknown>;
  const file = (name: string, text: string): ParsedFile => ({ file: name, ...parseThemeFile(text) });
  const night: CustomThemeFile = { folo_theme: 1, id: 'night', name: 'Night', mode: 'dark', base: 'midnight', color: { bg: { app: '#0B0D12' } } };
  const theme = (id: string, name = id.toUpperCase()) => file(`${id}.json`, JSON.stringify({ ...night, id, name }));
  const ids = (p: PrefsStore) => p.customThemes.map((t) => t.id);

  it('merges cross-tab prefs, recovers from quota errors, sanitizes bad inputs, and syncs singleKeys', () => {
    const a = new PrefsStore(), b = new PrefsStore();
    a.theme = 'light'; a.units = 'metric'; a.serverUrl = 'http://gpu-box:7878/'; b.sidebarCollapsed = true;
    expect(read()).toMatchObject({ theme: 'light', units: 'metric', serverUrl: 'http://gpu-box:7878', sidebarCollapsed: true });
    fromOtherTab(KEY, JSON.stringify({ ...read(), later: 1, lossSmoothing: '0.6', lossScale: 'lin' }));
    b.units = 'binary';
    expect([read(), b.lossSmoothing, b.lossScale]).toEqual([expect.objectContaining({ later: 1, units: 'binary' }), '0.6', 'lin']);

    realStorage.clear();
    const c = new PrefsStore();
    const full = vi.spyOn(localStorage, 'setItem').mockImplementation(() => { throw new DOMException('full', 'QuotaExceededError'); });
    c.units = 'metric'; full.mockRestore();
    fromOtherTab(KEY, JSON.stringify({ theme: 'dark', units: 'binary', sidebarCollapsed: true }));
    expect([c.units, c.sidebarCollapsed]).toEqual(['metric', true]);

    fromOtherTab('folo.singleKeys', 'off'); expect(keyPrefs.singleKeys).toBe(false);
    fromOtherTab('folo.singleKeys', 'on'); expect(keyPrefs.singleKeys).toBe(true);
    for (const stored of [{ serverUrl: 42, theme: 'neon', units: 7, sidebarCollapsed: 'yes', labelAgent: 'gpt' }, [1, 2]]) {
      realStorage.clear(); localStorage.setItem(KEY, JSON.stringify(stored));
      const p = new PrefsStore();
      expect([p.serverUrl, p.theme, p.units, p.sidebarCollapsed, p.labelAgent]).toEqual(['', 'dark', 'binary', false, null]);
    }
  });

  it('manages theme slots, custom themes, cross-tab sync, and quota/null/blocked/opaque storage', async () => {
    expect(sanitize({ darkTheme: 'gone', lightTheme: 7 })).toMatchObject({ darkTheme: 'gone', lightTheme: 'light' });
    const s = new PrefsStore();
    expect([s.useTheme('paper'), s.theme, s.lightTheme, s.activeTheme.id, s.useTheme('nothing')]).toEqual([true, 'light', 'paper', 'paper', false]);
    s.theme = 'system'; s.useTheme('contrast-light'); expect([s.theme, s.lightTheme]).toEqual(['system', 'contrast-light']);
    expect(s.installThemes([file('night.json', JSON.stringify(night)), file('bad.json', '{')]).map((x) => x.ok)).toEqual([true, false]);
    s.theme = 'dark'; s.useTheme('night'); expect(s.activeTheme).toMatchObject({ id: 'night', base: 'midnight', vars: [['--bg-app', '#0b0d12']] });
    const list = s.themesFor('dark'); expect(s.themesFor('dark')).toBe(list);
    s.removeTheme('night'); expect([s.activeTheme.id, s.customThemes.length]).toEqual(['dark', 0]);

    fromOtherTab(THEMES_KEY, JSON.stringify([night])); fromOtherTab(KEY, JSON.stringify({ theme: 'dark', darkTheme: 'night' }));
    expect(s.activeTheme.id).toBe('night');
    realStorage.clear(); window.dispatchEvent(new StorageEvent('storage', { key: null }));
    expect([s.customThemes.length, s.activeTheme.id]).toEqual([0, 'dark']);

    let refuse = true;
    vi.stubGlobal('localStorage', wrapStorage({ setItem: (k, v) => { if (refuse && k === THEMES_KEY) throw new DOMException('full', 'QuotaExceededError'); realStorage.setItem(k, v); } }));
    const q = new PrefsStore();
    q.installThemes([theme('a'), theme('b')]);
    expect([ids(q), q.themesUnsaved, q.useTheme('a')]).toEqual([['a', 'b'], true, true]);
    fromOtherTab(THEMES_KEY, JSON.stringify([{ ...night, id: 'c', name: 'C' }]));
    expect(ids(q)).toEqual(['c', 'a', 'b']);
    refuse = false; q.removeTheme('c'); expect([q.themesUnsaved, ids(q)]).toEqual([false, ['a', 'b']]);

    vi.stubGlobal('localStorage', null);
    const nl = new PrefsStore(); nl.installThemes([theme('aaa')]);
    expect([ids(nl), nl.themesUnsaved, nl.useTheme('aaa')]).toEqual([['aaa'], true, true]);

    vi.unstubAllGlobals(); realStorage.clear();
    const own = Object.getOwnPropertyDescriptor(globalThis, 'localStorage');
    Object.defineProperty(globalThis, 'localStorage', { configurable: true, get() { throw new DOMException('denied', 'SecurityError'); } });
    try {
      vi.resetModules();
      const { prefs } = await import('./prefs');
      prefs.installThemes([theme('aaa')]);
      expect([ids(prefs), prefs.themesUnsaved, prefs.useTheme('aaa')]).toEqual([['aaa'], true, true]);
    } finally {
      if (own) Object.defineProperty(globalThis, 'localStorage', own);
      else delete (globalThis as { localStorage?: Storage }).localStorage;
      vi.resetModules();
    }
  });
});

describe('router & navigation guards', () => {
  const JOB = '/datasets/label/lb_1';

  it('parses hashes, rewrites path URLs, holds route reactively, and enforces navigation guards across push/link/Back/Forward/chaining', async () => {
    for (const [h, want] of [
      ['', { name: 'overview', path: '/' }], ['#///', { name: 'overview', path: '/' }], ['#/runs/run%207d1e', { name: 'run', params: { id: 'run 7d1e' } }],
      ['#/datasets/label/lb_3f9a?image=17', { name: 'label-job', params: { id: 'lb_3f9a' } }], ['#/datasets/%ZZ', { name: 'not-found' }], ['#a', { name: 'not-found', path: 'a' }],
    ] as [string, Partial<{ name: RouteName; path: string; params: Record<string, string> }>][]) expect(parse(h), h).toMatchObject(want);
    expect([section('run-new'), section('label-job'), hashUrl({ pathname: '/playground', search: '?mock=1', hash: '' }), hashUrl({ pathname: '/studio/runs', search: '', hash: '' }, '/studio/'), hashUrl({ pathname: '/', search: '', hash: '' })]).toEqual([
      'runs', 'label-jobs', '/?mock=1#/playground', '/studio/#/runs', null,
    ]);
    const both = hashUrl({ pathname: '/runs/new', search: '?mock=1&from=run%20a%26b&scenario=oom', hash: '' })!;
    expect(Object.fromEntries(parse(both.slice(both.indexOf('#'))).query)).toEqual({ from: 'run a&b' });

    router.route = parse('#/runs/run_a');
    const ready = signal(false), rel = router.holdWhile((to) => to.name === 'model' && !ready.get());
    defer(() => { rel(); router.route = parse('#/'); });
    router.route = parse('#/models/model_b'); expect([router.location.params.id, router.route.params.id]).toEqual(['model_b', 'run_a']);
    ready.set(true); expect(router.route.params.id).toBe('model_b');

    let tab: TabHistory = tabHistory();
    const addGuard = (g: NavigationGuard) => { const off = router.guard(g); defer(off); return off; };
    const hold = () => { const held: { to: string; proceed: () => void }[] = []; const off = addGuard((to, proceed) => (held.push({ to: to.path, proceed }), false)); return { held, off }; };
    router.go('/', { replace: true }); router.go('/datasets'); router.go(`${JOB}?image=3`);

    const h1 = hold();
    router.go('/runs'); expect([router.route.path, h1.held.map((x) => x.to)]).toEqual([JOB, ['/runs']]);
    h1.held[0]!.proceed(); expect(router.route.path).toBe('/runs');
    h1.off(); router.go(`${JOB}?image=3`, { replace: true });

    const h2 = hold();
    tab.follow('#/runs'); await tab.settle(); expect(router.route.path).toBe(JOB);
    h2.held[0]!.proceed(); await tab.settle(); expect(router.route.path).toBe('/runs');
    h2.off(); tab.back(); await tab.settle(); expect(router.route.path).toBe(JOB);

    const h3 = hold();
    history.go(-2); await tab.settle(); expect([h3.held.map((x) => x.to), router.route.path, tab.at()]).toEqual([['/datasets'], JOB, 3]);
    h3.held[0]!.proceed(); await tab.settle(); expect([router.route.path, tab.at()]).toEqual(['/datasets', 1]);
    h3.off();

    const log: string[] = []; let p1!: () => void, p2!: () => void;
    const g1 = addGuard((_to, p) => (log.push('g1'), (p1 = p), false)), g2 = addGuard((_to, p) => (log.push('g2'), (p2 = p), false));
    router.go('/models'); p1(); p2(); expect([log, router.route.path]).toEqual([['g1', 'g2'], '/models']);
    g1(); g2();

    vi.restoreAllMocks();
    router.go(`${JOB}?image=3`, { replace: true }); tab = tabHistory(['#/datasets']);
    const pre = hold(); vi.useFakeTimers(); tab.back(); await vi.advanceTimersByTimeAsync(1200); vi.useRealTimers();
    expect([pre.held.map((x) => x.to), router.route.path]).toEqual([['/datasets'], JOB]);
    pre.held[0]!.proceed(); await tab.settle(); expect(router.route.path).toBe('/datasets');
  });
});

describe('tableExport', () => {
  it('escapes RFC-4180 + formula-injection cells, builds CSV/JSON/filenames, downloads, and revokes timers', async () => {
    for (const [input, want] of [
      [null, ''], [true, 'true'], [-0.05, '-0.05'], [NaN, ''], ['a, b', '"a, b"'], ['say "hi"', '"say ""hi"""'],
      ['=SUM(A1:A2)', "'=SUM(A1:A2)"], ['+1+1', "'+1+1"], ['-2+3', "'-2+3"], ['@SUM(1,2)', `"'@SUM(1,2)"`],
      ['\uFF1DSUM(A1)', "'\uFF1DSUM(A1)"], ['  =CMD()', "'  =CMD()"], ['\nfoo', `"'\nfoo"`],
    ] as [CsvCell, string][]) expect(escapeCsvCell(input)).toBe(want);
    expect([toCsv(['=H', 'S'], [['=x,1', -0.04], ['ok', null]]), toJson({ a: 1 }), safeFilename('Sorting tray (v2)!', 'csv'), safeFilename('   ///   ', 'json')]).toEqual([
      "'=H,S\r\n\"'=x,1\",-0.04\r\nok,\r\n", '{\n  "a": 1\n}\n', 'sorting-tray-v2.csv', 'export.json',
    ]);

    vi.useFakeTimers();
    const created: Array<{ blob: Blob; url: string }> = [], revoked: string[] = [];
    vi.spyOn(URL, 'createObjectURL').mockImplementation((b) => { const url = `blob:test/${created.length}`; created.push({ blob: b as Blob, url }); return url; });
    vi.spyOn(URL, 'revokeObjectURL').mockImplementation((u) => revoked.push(u));
    vi.spyOn(HTMLAnchorElement.prototype, 'click').mockImplementation(() => {});
    expect([exportTableCsv('Val', ['col'], [['v']]), exportTableJson('Val', { ok: true }), await created[0]!.blob.text()]).toEqual([true, true, 'col\r\nv\r\n']);
    vi.advanceTimersByTime(1000); expect(revoked).toEqual(['blob:test/0', 'blob:test/1']);

    const circular: Record<string, unknown> = {}; circular.self = circular;
    expect([exportTableJson('bad', circular), toast.items.some((t) => t.title === 'Download failed')]).toEqual([false, true]);
    vi.spyOn(HTMLAnchorElement.prototype, 'click').mockImplementation(() => { throw new Error('blocked'); });
    expect([downloadText('x', 'x.csv', 'text/csv'), pendingBlobRevokeCount()]).toEqual([false, 0]);
    vi.spyOn(HTMLAnchorElement.prototype, 'click').mockImplementation(() => {});
    downloadBlob(new Blob(['a']), 'a.png'); expect(pendingBlobRevokeCount()).toBe(1);
    revokePendingBlobUrls(); expect(pendingBlobRevokeCount()).toBe(0);
  });
});
