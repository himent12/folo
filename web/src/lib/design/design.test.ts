// @vitest-environment happy-dom
// Theme format validation (design/theme-cases.json), catalog resolution, and index.html first-paint parity with applyTheme + PrefsStore.
import { readFileSync } from 'node:fs';
import { resolve } from 'node:path';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { jsonProblem } from '../../../../design/json-scan.mjs';
import { PrefsStore, THEMES_KEY } from '../prefs';
import { applyTheme } from './applyTheme';
import { checkCustomTheme, compareCodePoints, cssVarsOf, customTheme, findTheme, importThemes, parseThemeFile, readStoredThemes, readThemeFile, resolveTheme, themesFor, type CustomThemeFile, type ParsedFile } from './themes';
import { colorVars, themeIdPattern, themeIds, themes } from './tokens';

const designDir = resolve(process.cwd(), '../design');
const html = readFileSync(resolve(process.cwd(), 'index.html'), 'utf8');
const source = /<script id="first-paint">([\s\S]*?)<\/script>/.exec(html)![1]!;
type Case = { what: string; theme?: unknown; text?: string; hex?: string };
const cases = JSON.parse(readFileSync(resolve(designDir, 'theme-cases.json'), 'utf8')) as {
  invalid: (Case & { error: string })[];
  valid: (Case & { expect: { base: string; name: string; description?: string; color: Record<string, unknown> } })[];
};

const root = document.documentElement;
const J = JSON.stringify;
const night = { folo_theme: 1, id: 'night', name: 'Night', mode: 'dark', base: 'midnight', color: { $c: 1, bg: { app: '#0B0D12' }, chart: { series: ['#000001', '#000002', '#000003', '#000004', '#000005', '#000006'], area_opacity: 0.3 } } };
const pale = { folo_theme: 1, id: 'pale', name: 'Pale', mode: 'light', color: { text: { primary: '#111111' } } };
const malformed = { ...night, color: { 'bg.app': '#123456', space: { '4': 999 }, 'size-sidebar': 123 } };
const mkFile = (over: Partial<CustomThemeFile> = {}): CustomThemeFile => ({ folo_theme: 1, id: 'night', name: 'Night', mode: 'dark', ...over });

const state = () => {
  const vars = Array.from({ length: root.style.length }, (_, i) => root.style.item(i)).filter((n) => n.startsWith('--')).sort();
  return { theme: root.dataset.theme, themeId: root.dataset.themeId, vars: vars.map((n) => [n, root.style.getPropertyValue(n)]) };
};
const reset = () => { root.removeAttribute('style'); delete root.dataset.theme; delete root.dataset.themeId; };
const runScript = () => new Function(source)();
const firstPaint = () => (reset(), runScript(), state());
const app = () => (reset(), applyTheme(root, new PrefsStore().activeTheme), state());
const osDark = (dark: boolean) => vi.stubGlobal('matchMedia', (q: string) => ({ matches: dark && q.includes('dark'), media: q, addEventListener() {}, removeEventListener() {} }));
const store = (stored: Record<string, string>) => Object.entries(stored).forEach(([k, v]) => localStorage.setItem(k, v));

describe('custom theme validation, resolution, and importing (design/theme-cases.json)', () => {
  const bytesOf = (c: Case) => (c.hex !== undefined ? Uint8Array.from(c.hex.match(/../g)!.map((h) => parseInt(h, 16))) : c.text !== undefined ? new TextEncoder().encode(c.text) : undefined);
  async function check(c: Case) {
    const bytes = bytesOf(c);
    if (!bytes) return checkCustomTheme(c.theme);
    const { file: _, ...r } = await readThemeFile(new File([bytes], 'case.json', { type: 'application/json' }));
    return r;
  }
  const sameError = (got: string, want: string) => got === want || (want === '(file): not valid JSON' && got.startsWith(`${want} (`));
  const at = (o: unknown, path: string) => path.split('.').reduce<unknown>((v, k) => (v as Record<string, unknown> | undefined)?.[k], o);

  it('matches design/theme-cases.json, enforces 1 MiB/depth/read guards, and validates example themes', async () => {
    expect(cases.invalid.length).toBeGreaterThan(30);
    expect([...cases.invalid, ...cases.valid].filter((c) => c.text !== undefined).length).toBeGreaterThanOrEqual(8);
    expect([...cases.invalid, ...cases.valid].filter((c) => c.hex !== undefined).length).toBeGreaterThanOrEqual(10);
    for (const c of cases.invalid) {
      const r = await check(c);
      expect(r.ok, c.what).toBe(false);
      if (!r.ok && !sameError(r.error, c.error)) expect(r.error, c.what).toBe(c.error);
    }
    for (const c of cases.valid) {
      const r = await check(c);
      if (!r.ok) throw new Error(`${c.what}: ${r.error}`);
      const t = customTheme(r.theme);
      expect([t.base, t.name], c.what).toEqual([c.expect.base, c.expect.name]);
      if (c.expect.description !== undefined) expect(t.description, c.what).toBe(c.expect.description);
      for (const [path, v] of Object.entries(c.expect.color)) expect(at(t.color, path), `${c.what}: ${path}`).toBe(v);
    }

    const bad = parseThemeFile('{ "folo_theme": 1,');
    expect([bad.ok, !bad.ok && /^\(file\): not valid JSON \(/.test(bad.error)]).toEqual([false, true]);
    expect(parseThemeFile(J({ $comment: 'x', folo_theme: 1, id: 'a', name: ' A ', mode: 'dark', color: { $n: 1, bg: { $w: 2, app: '#000000' } } }))).toEqual({
      ok: true, theme: { folo_theme: 1, id: 'a', name: 'A', mode: 'dark', color: { bg: { app: '#000000' } } },
    });

    const big = new File(['{}'.padEnd((1 << 20) + 1, ' ')], 'big.json');
    big.arrayBuffer = () => Promise.reject(new Error('a refused file was read'));
    expect(await readThemeFile(big)).toEqual({ file: 'big.json', ok: false, error: '(file): larger than 1 MB; not a theme' });
    expect(await readThemeFile(new File([J(mkFile({ id: 'edge' })).padEnd(1 << 20, ' ')], 'edge.json'))).toMatchObject({ file: 'edge.json', ok: true, theme: { id: 'edge' } });

    const n = (1 << 19) - 100;
    const deep = `{"folo_theme": 1, "id": "deep", "name": "Deep", "mode": "dark", "$c": ${'['.repeat(n)}${']'.repeat(n)}}`;
    expect(deep.length).toBeLessThanOrEqual(1 << 20);
    expect(await readThemeFile(new File([deep], 'deep.json'))).toEqual({ file: 'deep.json', ok: false, error: '(file): not valid JSON (nested too deep)' });
    expect(await readThemeFile({ name: 'denied.json', size: 10, arrayBuffer: () => Promise.reject(new Error('denied')) } as unknown as File)).toEqual({
      file: 'denied.json', ok: false, error: "(file): couldn't read (denied)",
    });
    for (const name of ['night-shift.json', 'sepia.json']) expect(parseThemeFile(readFileSync(resolve(designDir, 'themes', name), 'utf8')).ok, name).toBe(true);
  });

  it('orders catalogs by code point, resolves palettes/CSS vars matching tokens.css, and imports/replaces safely', () => {
    const customs = [mkFile({ id: 'zz', name: 'Zebra' }), mkFile({ id: 'aa', name: 'Apple' }), mkFile({ id: 'pl', name: 'Pale', mode: 'light' })];
    expect([themesFor('dark', customs).map((t) => t.id), themesFor('light', customs).map((t) => t.id), themeIds[0]]).toEqual([
      [...themeIds.filter((id) => themes[id].mode === 'dark'), 'aa', 'zz'], ['light', 'paper', 'contrast-light', 'pl'], 'dark',
    ]);
    const names = ['😀 Smile', 'Ａpple', 'éclair', 'Ember', 'apple', 'Same', 'same'];
    expect(themesFor('dark', names.map((name, i) => mkFile({ id: `t${names.length - i}`, name }))).slice(4).map((t) => t.name)).toEqual([
      'apple', 'Ember', 'same', 'Same', 'éclair', 'Ａpple', '😀 Smile',
    ]);
    expect([compareCodePoints('\uFFFF', '😀') < 0, '\uFFFF' < '😀']).toEqual([true, false]);
    expect([
      resolveTheme('midnight', 'dark', []).id, resolveTheme('gone', 'dark', []).id, resolveTheme('paper', 'dark', []).id,
      resolveTheme('night', 'light', [mkFile()]).id, findTheme('night', []), findTheme('paper', [])?.mode,
    ]).toEqual(['midnight', 'dark', 'dark', 'light', undefined, 'light']);
    expect(resolveTheme('night', 'dark', [mkFile()])).toMatchObject({ id: 'night', custom: true, base: 'dark' });

    const t = customTheme(mkFile({ base: 'midnight', color: { bg: { app: '#0B0D12' }, chart: { series: ['#000001', '#000002', '#000003', '#000004', '#000005', '#000006'], area_opacity: 0.2 } } }));
    expect([t.base, t.color.bg.app, t.color.bg.panel, t.color.chart.fill]).toEqual(['midnight', '#0B0D12', themes.midnight.color.bg.panel, themes.midnight.color.chart.fill]);
    expect([t.vars, resolveTheme('midnight', 'dark', []).vars]).toEqual([[['--bg-app', '#0b0d12'], ...[1, 2, 3, 4, 5, 6].map((i) => [`--chart-${i}`, `#00000${i}`]), ['--chart-area-opacity', '0.2']], []]);
    const cssText = readFileSync(resolve(import.meta.dirname, './tokens.css'), 'utf8');
    for (const [, name] of colorVars) expect(cssText).toContain(`  ${name}: `);
    for (const id of themeIds) expect(cssText.includes(`:root[data-theme-id="${id}"]`), id).toBe(id !== 'dark' && id !== 'light');
    expect(cssVarsOf({ focus: '#ABCDEF', chart: { text: ['#000000'], swatch_edge: '#FFFFFF1F' }, accent: { solid_hover: '#111111' } })).toEqual([
      ['--focus', '#abcdef'], ['--chart-text-1', '#000000'], ['--chart-swatch-edge', '#ffffff1f'], ['--accent-solid-hover', '#111111'],
    ]);

    expect([readStoredThemes([mkFile({ name: 'A​B' })]).map((x) => x.name), readStoredThemes([mkFile({ name: 'ㅤ' })]).map((x) => x.name)]).toEqual([['A​B'], ['ㅤ']]);
    const parsed = (name: string, v: unknown): ParsedFile => ({ file: name, ...parseThemeFile(J(v)) });
    const { themes: out, results } = importThemes([mkFile({ id: 'a', name: 'A' }), mkFile({ id: 'b', name: 'B' })], [
      parsed('a2.json', mkFile({ id: 'a', name: 'A two' })),
      parsed('c.json', mkFile({ id: 'c', name: 'C' })),
      parsed('typo.json', { ...mkFile({ id: 'd' }), color: { bg: { ap: '#000000' } } }),
      parsed('c-again.json', mkFile({ id: 'c', name: 'C again' })),
    ]);
    expect(out.map((x) => `${x.id}:${x.name}`)).toEqual(['a:A two', 'b:B', 'c:C again']);
    expect(results).toEqual([
      { file: 'a2.json', ok: true, id: 'a', name: 'A two', replaced: true },
      { file: 'c.json', ok: true, id: 'c', name: 'C', replaced: false },
      { file: 'typo.json', ok: false, error: 'color.bg.ap: not a colour token' },
      { file: 'c-again.json', ok: true, id: 'c', name: 'C again', replaced: true },
    ]);
    expect([readStoredThemes({}), readStoredThemes([mkFile(), { ...mkFile(), mode: 'dusk' }, mkFile({ name: 'Twice' }), 7]).map((x) => x.name)]).toEqual([[], ['Night']]);
  });
});

describe('first-paint script parity with applyTheme + PrefsStore', () => {
  beforeEach(() => { localStorage.clear(); osDark(true); });
  afterEach(() => { reset(); localStorage.clear(); vi.restoreAllMocks(); vi.unstubAllGlobals(); });

  it('matches tokens.ts metadata, all storage states, OS system mode, theme-cases.json, and applyTheme handover', () => {
    const T = JSON.parse(/const T = (\{[^\n]*\});\n/.exec(source)![1]!) as { dark: string[]; light: string[]; id: string; color: Record<string, unknown>; number: string[] };
    expect([T.id, source.includes('new RegExp(T.id).test(c.id)')]).toEqual([themeIdPattern, true]);
    expect({ dark: T.dark, light: T.light }).toEqual({ dark: themeIds.filter((id) => themes[id].mode === 'dark'), light: themeIds.filter((id) => themes[id].mode === 'light') });
    const names = (v: unknown): string[] => (typeof v === 'string' ? [v] : Array.isArray(v) ? (v as string[]) : Object.values(v as object).flatMap(names));
    expect([names(T.color), T.number]).toEqual([colorVars.map(([, name]) => name), ['--chart-area-opacity']]);

    const states: [string, Record<string, string>, 'dark' | 'light'][] = [
      ['empty', {}, 'dark'], ['light', { 'folo.theme': 'light' }, 'light'],
      ['builtin dark', { 'folo.theme': 'dark', 'folo.prefs': J({ darkTheme: 'midnight' }) }, 'dark'],
      ['builtin light', { 'folo.theme': 'light', 'folo.prefs': J({ lightTheme: 'contrast-light' }) }, 'light'],
      ['wrong mode slot', { 'folo.theme': 'dark', 'folo.prefs': J({ darkTheme: 'paper' }) }, 'dark'],
      ['missing id', { 'folo.theme': 'light', 'folo.prefs': J({ lightTheme: 'gone' }) }, 'light'],
      ['custom dark', { 'folo.theme': 'dark', 'folo.prefs': J({ darkTheme: 'night' }), [THEMES_KEY]: J([night, pale]) }, 'dark'],
      ['custom light', { 'folo.theme': 'light', 'folo.prefs': J({ lightTheme: 'pale' }), [THEMES_KEY]: J([night, pale]) }, 'light'],
      ['other mode stored', { 'folo.theme': 'light', 'folo.prefs': J({ darkTheme: 'night' }), [THEMES_KEY]: J([night]) }, 'light'],
      ['broken JSON', { 'folo.theme': 'dark', 'folo.prefs': '{', [THEMES_KEY]: '[' }, 'dark'],
      ['prefs-only mode', { 'folo.prefs': J({ theme: 'light', lightTheme: 'paper' }) }, 'light'],
      ['invalid legacy over prefs', { 'folo.theme': 'blue', 'folo.prefs': J({ theme: 'light', lightTheme: 'paper' }) }, 'light'],
      ['valid legacy over prefs', { 'folo.theme': 'dark', 'folo.prefs': J({ theme: 'light', darkTheme: 'dim' }) }, 'dark'],
      ['invalid mode everywhere', { 'folo.theme': 'blue', 'folo.prefs': J({ theme: 7 }) }, 'dark'],
      ['prefs array', { 'folo.theme': 'light', 'folo.prefs': '["paper"]' }, 'light'],
      ['malformed color keys', { 'folo.prefs': J({ darkTheme: 'night' }), [THEMES_KEY]: J([malformed]) }, 'dark'],
      ['broken before good', { 'folo.prefs': J({ darkTheme: 'night' }), [THEMES_KEY]: J([{ ...night, name: '' }, night]) }, 'dark'],
      ['good before broken', { 'folo.prefs': J({ darkTheme: 'night' }), [THEMES_KEY]: J([night, malformed]) }, 'dark'],
      ['unknown key', { 'folo.prefs': J({ darkTheme: 'night' }), [THEMES_KEY]: J([{ ...night, extra: 1 }]) }, 'dark'],
      ['too deep', { 'folo.prefs': J({ darkTheme: 'night' }), [THEMES_KEY]: J([{ ...night, color: { bg: { app: { deeper: { still: '#000000' } } } } }]) }, 'dark'],
      ['flag id', { 'folo.prefs': J({ darkTheme: '--help' }), [THEMES_KEY]: J([{ ...night, id: '--help' }]) }, 'dark'],
      ['themes object', { 'folo.prefs': J({ darkTheme: 'night' }), [THEMES_KEY]: J({ night }) }, 'dark'],
    ];
    for (const [what, stored, mode] of states) {
      localStorage.clear(); store(stored);
      const first = firstPaint();
      expect(first, what).toEqual(app());
      expect(first.theme, what).toBe(mode);
    }

    for (const dark of [true, false]) {
      localStorage.clear(); osDark(dark);
      store({ 'folo.theme': 'system', 'folo.prefs': J({ theme: 'system', darkTheme: 'night', lightTheme: 'pale' }), [THEMES_KEY]: J([night, pale]) });
      const first = firstPaint();
      expect(first).toEqual(app());
      expect([first.theme, first.themeId]).toEqual(dark ? ['dark', 'midnight'] : ['light', 'light']);
      expect(first.vars).toContainEqual(dark ? ['--bg-app', '#0b0d12'] : ['--text-primary', '#111111']);
    }

    osDark(true);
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
    expect(entries.length).toBeGreaterThan(50);
    expect(entries.filter((e) => e.valid && e.entry?.base === 'midnight' && e.what.startsWith('raw: name with')).length).toBe(14);
    expect(entries.filter((e) => !e.valid && (e.entry?.color as { bg?: { app?: string } } | undefined)?.bg?.app === '#010203').length).toBeGreaterThan(20);
    for (const { what, valid, entry } of entries) {
      localStorage.clear();
      const mode = entry && (entry as { mode?: unknown }).mode === 'light' ? 'light' : 'dark';
      const id = entry && typeof (entry as { id?: unknown }).id === 'string' ? (entry as { id: string }).id : 'x';
      store({ 'folo.theme': mode, 'folo.prefs': J({ [`${mode}Theme`]: id }), [THEMES_KEY]: J([entry]) });
      const first = firstPaint();
      expect(first, what).toEqual(app());
      if (valid) expect(first.themeId, what).toBe((entry.base as string | undefined) ?? mode);
      else expect([first.themeId, first.vars], what).toEqual([(themes as Record<string, { mode: string }>)[id]?.mode === mode ? id : mode, []]);
    }

    localStorage.clear();
    store({ 'folo.prefs': J({ darkTheme: 'night' }), [THEMES_KEY]: J([night]) });
    const s = firstPaint();
    expect(s.themeId).toBe('midnight');
    expect(s.vars).toEqual(expect.arrayContaining([['--bg-app', '#0b0d12'], ['--chart-6', '#000006'], ['--chart-area-opacity', '0.3']]));
    for (const stored of [
      { 'folo.prefs': J({ darkTheme: 'night' }), [THEMES_KEY]: J([night]) },
      { 'folo.prefs': J({ darkTheme: 'night' }), [THEMES_KEY]: J([malformed]) },
      { 'folo.prefs': J({ theme: 'light', lightTheme: 'pale' }), [THEMES_KEY]: J([pale]) },
    ] as Record<string, string>[]) {
      localStorage.clear(); store(stored);
      const shown = app();
      reset(); runScript(); applyTheme(root, new PrefsStore().activeTheme);
      expect(state()).toEqual(shown);
    }

    localStorage.clear(); reset();
    root.style.setProperty('--dock-h', '64px');
    store({ 'folo.prefs': J({ darkTheme: 'night' }), [THEMES_KEY]: J([night]) });
    const p = new PrefsStore();
    applyTheme(root, p.activeTheme);
    p.useTheme('dim');
    applyTheme(root, p.activeTheme);
    expect([state().vars, root.dataset.themeId]).toEqual([[['--dock-h', '64px']], 'dim']);
  });
});
