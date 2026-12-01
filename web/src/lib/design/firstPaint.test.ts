// @vitest-environment happy-dom
// Verifies index.html's first-paint script matches applyTheme + PrefsStore across all theme-cases.json and handovers.
import { readFileSync } from 'node:fs';
import { resolve } from 'node:path';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { PrefsStore, THEMES_KEY } from '../prefs';
import { jsonProblem } from '../../../../design/json-scan.mjs';
import { applyTheme } from './applyTheme';
import { colorVars, themeIdPattern, themeIds, themes } from './tokens';

const html = readFileSync(resolve(process.cwd(), 'index.html'), 'utf8');
const source = /<script id="first-paint">([\s\S]*?)<\/script>/.exec(html)![1]!;
const root = document.documentElement;
const cases = JSON.parse(readFileSync(resolve(process.cwd(), '../design/theme-cases.json'), 'utf8')) as {
  invalid: { what: string; theme?: unknown; text?: string }[];
  valid: { what: string; theme?: unknown; text?: string }[];
};

function state() {
  const vars = Array.from({ length: root.style.length }, (_, i) => root.style.item(i)).filter((n) => n.startsWith('--')).sort();
  return { theme: root.dataset.theme, themeId: root.dataset.themeId, vars: vars.map((n) => [n, root.style.getPropertyValue(n)]) };
}
function reset() {
  root.removeAttribute('style');
  delete root.dataset.theme;
  delete root.dataset.themeId;
}
const runScript = () => new Function(source)();
const firstPaint = () => (reset(), runScript(), state());
const app = () => (reset(), applyTheme(root, new PrefsStore().activeTheme), state());
const osDark = (dark: boolean) => vi.stubGlobal('matchMedia', (q: string) => ({ matches: dark && q.includes('dark'), media: q, addEventListener() {}, removeEventListener() {} }));
const store = (stored: Record<string, string>) => Object.entries(stored).forEach(([k, v]) => localStorage.setItem(k, v));
const J = JSON.stringify;

const night = { folo_theme: 1, id: 'night', name: 'Night', mode: 'dark', base: 'midnight', color: { $c: 1, bg: { app: '#0B0D12' }, chart: { series: ['#000001', '#000002', '#000003', '#000004', '#000005', '#000006'], area_opacity: 0.3 } } };
const pale = { folo_theme: 1, id: 'pale', name: 'Pale', mode: 'light', color: { text: { primary: '#111111' } } };
const malformed = { ...night, color: { 'bg.app': '#123456', space: { '4': 999 }, 'size-sidebar': 123 } };

describe('the first-paint script', () => {
  beforeEach(() => { localStorage.clear(); osDark(true); });
  afterEach(() => { reset(); localStorage.clear(); vi.restoreAllMocks(); vi.unstubAllGlobals(); });

  it("has tokens.ts's built-in themes and colour tokens (scripts/tokens.mjs writes them)", () => {
    const T = JSON.parse(/const T = (\{[^\n]*\});\n/.exec(source)![1]!) as { dark: string[]; light: string[]; id: string; color: Record<string, unknown>; number: string[] };
    expect(T.id).toBe(themeIdPattern);
    expect(source).toContain('new RegExp(T.id).test(c.id)');
    expect({ dark: T.dark, light: T.light }).toEqual({ dark: themeIds.filter((id) => themes[id].mode === 'dark'), light: themeIds.filter((id) => themes[id].mode === 'light') });
    const names = (v: unknown): string[] => (typeof v === 'string' ? [v] : Array.isArray(v) ? (v as string[]) : Object.values(v as object).flatMap(names));
    expect([names(T.color), T.number]).toEqual([colorVars.map(([, name]) => name), ['--chart-area-opacity']]);
  });

  const states: [string, Record<string, string>, 'dark' | 'light'][] = [
    ['nothing stored', {}, 'dark'],
    ['light mode', { 'folo.theme': 'light' }, 'light'],
    ['a built-in dark theme', { 'folo.theme': 'dark', 'folo.prefs': J({ darkTheme: 'midnight' }) }, 'dark'],
    ['a built-in light theme', { 'folo.theme': 'light', 'folo.prefs': J({ lightTheme: 'contrast-light' }) }, 'light'],
    ['a theme of the other mode in a slot', { 'folo.theme': 'dark', 'folo.prefs': J({ darkTheme: 'paper' }) }, 'dark'],
    ['an id that names nothing', { 'folo.theme': 'light', 'folo.prefs': J({ lightTheme: 'gone' }) }, 'light'],
    ['a custom dark theme on its base', { 'folo.theme': 'dark', 'folo.prefs': J({ darkTheme: 'night' }), [THEMES_KEY]: J([night, pale]) }, 'dark'],
    ['a custom light theme on the default', { 'folo.theme': 'light', 'folo.prefs': J({ lightTheme: 'pale' }), [THEMES_KEY]: J([night, pale]) }, 'light'],
    ['the other mode in use', { 'folo.theme': 'light', 'folo.prefs': J({ darkTheme: 'night' }), [THEMES_KEY]: J([night]) }, 'light'],
    ['broken JSON everywhere', { 'folo.theme': 'dark', 'folo.prefs': '{', [THEMES_KEY]: '[' }, 'dark'],
    ['the mode in folo.prefs only', { 'folo.prefs': J({ theme: 'light', lightTheme: 'paper' }) }, 'light'],
    ['an invalid legacy key over folo.prefs', { 'folo.theme': 'blue', 'folo.prefs': J({ theme: 'light', lightTheme: 'paper' }) }, 'light'],
    ['a valid legacy key wins over folo.prefs', { 'folo.theme': 'dark', 'folo.prefs': J({ theme: 'light', darkTheme: 'dim' }) }, 'dark'],
    ['an invalid mode everywhere', { 'folo.theme': 'blue', 'folo.prefs': J({ theme: 7 }) }, 'dark'],
    ['folo.prefs not an object', { 'folo.theme': 'light', 'folo.prefs': '["paper"]' }, 'light'],
    ['an active entry with flattened and non-colour keys', { 'folo.prefs': J({ darkTheme: 'night' }), [THEMES_KEY]: J([malformed]) }, 'dark'],
    ['a broken entry before a good one with its id', { 'folo.prefs': J({ darkTheme: 'night' }), [THEMES_KEY]: J([{ ...night, name: '' }, night]) }, 'dark'],
    ['a good entry before a broken one with its id', { 'folo.prefs': J({ darkTheme: 'night' }), [THEMES_KEY]: J([night, malformed]) }, 'dark'],
    ['an entry with an unknown key', { 'folo.prefs': J({ darkTheme: 'night' }), [THEMES_KEY]: J([{ ...night, extra: 1 }]) }, 'dark'],
    ['an entry deeper than the palette', { 'folo.prefs': J({ darkTheme: 'night' }), [THEMES_KEY]: J([{ ...night, color: { bg: { app: { deeper: { still: '#000000' } } } } }]) }, 'dark'],
    ['a flag-shaped id with a base and colours', { 'folo.prefs': J({ darkTheme: '--help' }), [THEMES_KEY]: J([{ ...night, id: '--help' }]) }, 'dark'],
    ['a stored list that is not a list', { 'folo.prefs': J({ darkTheme: 'night' }), [THEMES_KEY]: J({ night }) }, 'dark'],
  ];
  for (const [what, stored, mode] of states) {
    it(`shows what the app shows: ${what}`, () => {
      store(stored);
      const first = firstPaint();
      expect(first).toEqual(app());
      expect(first.theme).toBe(mode);
    });
  }

  for (const dark of [true, false]) {
    it(`follows the OS under System, ${dark ? 'dark' : 'light'}`, () => {
      osDark(dark);
      store({ 'folo.theme': 'system', 'folo.prefs': J({ theme: 'system', darkTheme: 'night', lightTheme: 'pale' }), [THEMES_KEY]: J([night, pale]) });
      const first = firstPaint();
      expect(first).toEqual(app());
      expect([first.theme, first.themeId]).toEqual(dark ? ['dark', 'midnight'] : ['light', 'light']);
      expect(first.vars).toContainEqual(dark ? ['--bg-app', '#0b0d12'] : ['--text-primary', '#111111']);
    });
  }

  const IMPORT_ONLY = ['name: must not hold control or invisible characters', 'name: must have a visible character'];
  const marked = (valid: boolean, entry: Record<string, unknown>) =>
    !valid && entry !== null && typeof entry === 'object' && !Array.isArray(entry) && !('color' in entry) ? { ...entry, color: { bg: { app: '#010203' } } } : entry;
  const entries = [...cases.invalid.map((c) => ({ ...c, valid: false })), ...cases.valid.map((c) => ({ ...c, valid: true }))]
    .filter((c) => (c as { hex?: string }).hex === undefined)
    .map((c) => {
      const importOnly = IMPORT_ONLY.includes((c as { error?: string }).error ?? '');
      const valid = c.valid || (c.text !== undefined && jsonProblem(c.text) !== undefined) || importOnly;
      const parsed = (c.text !== undefined ? JSON.parse(c.text.replace(/^\uFEFF/, '')) : c.theme) as Record<string, unknown>;
      return { what: c.what, valid, entry: importOnly ? { ...parsed, base: 'midnight' } : marked(valid, parsed) };
    });

  it('has the shared format cases to replay, marks invalid entries without colours, and stores import-only names on midnight', () => {
    expect(entries.length).toBeGreaterThan(50);
    expect(entries.filter((e) => e.valid && e.entry?.base === 'midnight' && e.what.startsWith('raw: name with')).length).toBe(14);
    expect(entries.filter((e) => !e.valid && (e.entry?.color as { bg?: { app?: string } } | undefined)?.bg?.app === '#010203').length).toBeGreaterThan(20);
  });

  for (const { what, valid, entry } of entries) {
    it(`applies a stored entry only when the app would (${valid ? 'valid' : 'invalid'}: ${what})`, () => {
      const mode = entry && (entry as { mode?: unknown }).mode === 'light' ? 'light' : 'dark';
      const id = entry && typeof (entry as { id?: unknown }).id === 'string' ? (entry as { id: string }).id : 'x';
      store({ 'folo.theme': mode, 'folo.prefs': J({ [`${mode}Theme`]: id }), [THEMES_KEY]: J([entry]) });
      const first = firstPaint();
      expect(first).toEqual(app());
      if (valid) expect(first.themeId).toBe((entry.base as string | undefined) ?? mode);
      else expect([first.themeId, first.vars]).toEqual([(themes as Record<string, { mode: string }>)[id]?.mode === mode ? id : mode, []]);
    });
  }

  it('sets a custom theme, hands over cleanly to applyTheme, and preserves non-theme inline properties', () => {
    store({ 'folo.prefs': J({ darkTheme: 'night' }), [THEMES_KEY]: J([night]) });
    const s = firstPaint();
    expect(s.themeId).toBe('midnight');
    expect(s.vars).toEqual(expect.arrayContaining([['--bg-app', '#0b0d12'], ['--chart-6', '#000006'], ['--chart-area-opacity', '0.3']]));

    for (const stored of [
      { 'folo.prefs': J({ darkTheme: 'night' }), [THEMES_KEY]: J([night]) },
      { 'folo.prefs': J({ darkTheme: 'night' }), [THEMES_KEY]: J([malformed]) },
      { 'folo.prefs': J({ theme: 'light', lightTheme: 'pale' }), [THEMES_KEY]: J([pale]) },
    ] as Record<string, string>[]) {
      localStorage.clear();
      store(stored);
      const shown = app();
      reset();
      runScript();
      applyTheme(root, new PrefsStore().activeTheme);
      expect(state()).toEqual(shown);
    }

    localStorage.clear();
    reset();
    root.style.setProperty('--dock-h', '64px');
    store({ 'folo.prefs': J({ darkTheme: 'night' }), [THEMES_KEY]: J([night]) });
    const p = new PrefsStore();
    applyTheme(root, p.activeTheme);
    p.useTheme('dim');
    applyTheme(root, p.activeTheme);
    expect([state().vars, root.dataset.themeId]).toEqual([[['--dock-h', '64px']], 'dim']);
  });
});
