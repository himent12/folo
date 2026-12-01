// Custom theme format and theme resolution against shared `design/theme-cases.json`.
import { readFileSync } from 'node:fs';
import { describe, expect, it } from 'vitest';
import { checkCustomTheme, compareCodePoints, cssVarsOf, customTheme, findTheme, importThemes, parseThemeFile, readStoredThemes, readThemeFile, resolveTheme, themesFor, type CustomThemeFile, type ParsedFile } from './themes';
import { colorVars, themeIds, themes } from './tokens';

const design = new URL('../../../../design/', import.meta.url);
type Case = { what: string; theme?: unknown; text?: string; hex?: string };
const cases = JSON.parse(readFileSync(new URL('theme-cases.json', design), 'utf8')) as {
  invalid: (Case & { error: string })[];
  valid: (Case & { expect: { base: string; name: string; description?: string; color: Record<string, unknown> } })[];
};
const bytesOf = (c: Case) => (c.hex !== undefined ? Uint8Array.from(c.hex.match(/../g)!.map((h) => parseInt(h, 16))) : c.text !== undefined ? new TextEncoder().encode(c.text) : undefined);
async function check(c: Case): Promise<{ ok: true; theme: CustomThemeFile } | { ok: false; error: string }> {
  const bytes = bytesOf(c);
  if (!bytes) return checkCustomTheme(c.theme);
  const { file: _, ...r } = await readThemeFile(new File([bytes], 'case.json', { type: 'application/json' }));
  return r;
}
const sameError = (got: string, want: string) => got === want || (want === '(file): not valid JSON' && got.startsWith(`${want} (`));
const at = (o: unknown, path: string) => path.split('.').reduce<unknown>((v, k) => (v as Record<string, unknown> | undefined)?.[k], o);
const file = (over: Partial<CustomThemeFile> = {}): CustomThemeFile => ({ folo_theme: 1, id: 'night', name: 'Night', mode: 'dark', ...over });

describe('custom theme files (design/theme-cases.json)', () => {
  it('refuses every invalid case with its exact path and message and accepts every valid case', async () => {
    expect(cases.invalid.length).toBeGreaterThan(30);
    expect([...cases.invalid, ...cases.valid].filter((c) => c.text !== undefined).length, 'the raw cases').toBeGreaterThanOrEqual(8);
    expect([...cases.invalid, ...cases.valid].filter((c) => c.hex !== undefined).length, 'the byte cases').toBeGreaterThanOrEqual(10);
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
  });

  it('handles invalid JSON, comments, 1 MiB limit, deep nesting, read errors, and example files', async () => {
    const bad = parseThemeFile('{ "folo_theme": 1,');
    expect(bad.ok).toBe(false);
    expect(!bad.ok && bad.error).toMatch(/^\(file\): not valid JSON \(/);
    expect(parseThemeFile(JSON.stringify({ $comment: 'x', folo_theme: 1, id: 'a', name: ' A ', mode: 'dark', color: { $n: 1, bg: { $w: 2, app: '#000000' } } }))).toEqual({
      ok: true, theme: { folo_theme: 1, id: 'a', name: 'A', mode: 'dark', color: { bg: { app: '#000000' } } },
    });

    const big = new File(['{}'.padEnd((1 << 20) + 1, ' ')], 'big.json');
    big.arrayBuffer = () => Promise.reject(new Error('a refused file was read'));
    expect(await readThemeFile(big)).toEqual({ file: 'big.json', ok: false, error: '(file): larger than 1 MB; not a theme' });
    expect(await readThemeFile(new File([JSON.stringify(file({ id: 'edge' })).padEnd(1 << 20, ' ')], 'edge.json'))).toMatchObject({ file: 'edge.json', ok: true, theme: { id: 'edge' } });

    const n = (1 << 19) - 100;
    const deep = `{"folo_theme": 1, "id": "deep", "name": "Deep", "mode": "dark", "$c": ${'['.repeat(n)}${']'.repeat(n)}}`;
    expect(deep.length).toBeLessThanOrEqual(1 << 20);
    expect(await readThemeFile(new File([deep], 'deep.json'))).toEqual({ file: 'deep.json', ok: false, error: '(file): not valid JSON (nested too deep)' });

    const throwing = { name: 'denied.json', size: 10, arrayBuffer: () => Promise.reject(new Error('denied')) } as unknown as File;
    expect(await readThemeFile(throwing)).toEqual({ file: 'denied.json', ok: false, error: "(file): couldn't read (denied)" });

    for (const name of ['night-shift.json', 'sepia.json']) {
      expect(parseThemeFile(readFileSync(new URL(`themes/${name}`, design), 'utf8')).ok, name).toBe(true);
    }
  });
});

describe('resolution & importing', () => {
  it('orders modes/code-points, resolves defaults/overrides, and matches tokens.css', () => {
    const customs = [file({ id: 'zz', name: 'Zebra' }), file({ id: 'aa', name: 'Apple' }), file({ id: 'pl', name: 'Pale', mode: 'light' })];
    expect(themesFor('dark', customs).map((t) => t.id)).toEqual([...themeIds.filter((id) => themes[id].mode === 'dark'), 'aa', 'zz']);
    expect(themesFor('light', customs).map((t) => t.id)).toEqual(['light', 'paper', 'contrast-light', 'pl']);
    expect(themeIds[0]).toBe('dark');

    const names = ['😀 Smile', 'Ａpple', 'éclair', 'Ember', 'apple', 'Same', 'same'];
    expect(themesFor('dark', names.map((name, i) => file({ id: `t${names.length - i}`, name }))).slice(4).map((t) => t.name)).toEqual([
      'apple', 'Ember', 'same', 'Same', 'éclair', 'Ａpple', '😀 Smile',
    ]);
    expect(compareCodePoints('\uFFFF', '😀')).toBeLessThan(0);
    expect('\uFFFF' < '😀').toBe(false);

    expect([
      resolveTheme('midnight', 'dark', []).id, resolveTheme('gone', 'dark', []).id, resolveTheme('paper', 'dark', []).id,
      resolveTheme('night', 'light', [file()]).id, findTheme('night', []), findTheme('paper', [])?.mode,
    ]).toEqual(['midnight', 'dark', 'dark', 'light', undefined, 'light']);
    expect(resolveTheme('night', 'dark', [file()])).toMatchObject({ id: 'night', custom: true, base: 'dark' });

    const t = customTheme(file({ base: 'midnight', color: { bg: { app: '#0B0D12' }, chart: { series: ['#000001', '#000002', '#000003', '#000004', '#000005', '#000006'], area_opacity: 0.2 } } }));
    expect([t.base, t.color.bg.app, t.color.bg.panel, t.color.chart.fill]).toEqual(['midnight', '#0B0D12', themes.midnight.color.bg.panel, themes.midnight.color.chart.fill]);
    expect(t.vars).toEqual([['--bg-app', '#0b0d12'], ...[1, 2, 3, 4, 5, 6].map((i) => [`--chart-${i}`, `#00000${i}`]), ['--chart-area-opacity', '0.2']]);
    expect(resolveTheme('midnight', 'dark', []).vars).toEqual([]);

    const cssText = readFileSync(new URL('./tokens.css', import.meta.url), 'utf8');
    for (const [, name] of colorVars) expect(cssText).toContain(`  ${name}: `);
    for (const id of themeIds) expect(cssText.includes(`:root[data-theme-id="${id}"]`), id).toBe(id !== 'dark' && id !== 'light');
    expect(cssVarsOf({ focus: '#ABCDEF', chart: { text: ['#000000'], swatch_edge: '#FFFFFF1F' }, accent: { solid_hover: '#111111' } })).toEqual([
      ['--focus', '#abcdef'], ['--chart-text-1', '#000000'], ['--chart-swatch-edge', '#ffffff1f'], ['--accent-solid-hover', '#111111'],
    ]);
  });

  it('installs, replaces in place, preserves legacy stored names, and skips broken/duplicate stored entries', () => {
    expect([readStoredThemes([file({ name: 'A​B' })]).map((t) => t.name), readStoredThemes([file({ name: 'ㅤ' })]).map((t) => t.name)]).toEqual([['A​B'], ['ㅤ']]);
    const parsed = (name: string, v: unknown): ParsedFile => ({ file: name, ...parseThemeFile(JSON.stringify(v)) });
    const { themes: out, results } = importThemes([file({ id: 'a', name: 'A' }), file({ id: 'b', name: 'B' })], [
      parsed('a2.json', file({ id: 'a', name: 'A two' })),
      parsed('c.json', file({ id: 'c', name: 'C' })),
      parsed('typo.json', { ...file({ id: 'd' }), color: { bg: { ap: '#000000' } } }),
      parsed('c-again.json', file({ id: 'c', name: 'C again' })),
    ]);
    expect(out.map((t) => `${t.id}:${t.name}`)).toEqual(['a:A two', 'b:B', 'c:C again']);
    expect(results).toEqual([
      { file: 'a2.json', ok: true, id: 'a', name: 'A two', replaced: true },
      { file: 'c.json', ok: true, id: 'c', name: 'C', replaced: false },
      { file: 'typo.json', ok: false, error: 'color.bg.ap: not a colour token' },
      { file: 'c-again.json', ok: true, id: 'c', name: 'C again', replaced: true },
    ]);
    expect(readStoredThemes({})).toEqual([]);
    expect(readStoredThemes([file(), { ...file(), mode: 'dusk' }, file({ name: 'Twice' }), 7]).map((t) => t.name)).toEqual(['Night']);
  });
});
