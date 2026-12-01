// @vitest-environment happy-dom
import { flush } from 'fw';
import { beforeEach, describe, expect, it, vi } from 'vitest';
import { parseThemeFile, THEME_FILE_MAX, type ParsedFile } from '$lib/design/themes';
import { prefs } from '$lib/prefs';
import { rank } from '$lib/shell/commandPalette/scoring';
import { themeCommands } from '$lib/shell/themeCommands';
import Appearance, { importPicked, readPicked, resultText } from './Appearance';
import { until, useSettingsDom } from './testHelpers';

const night = { folo_theme: 1, id: 'night', name: 'Night', mode: 'dark', base: 'midnight' };
const themeJson = (over: Record<string, unknown> = {}) => JSON.stringify({ ...night, ...over });
const parsed = (name: string, v: unknown): ParsedFile => ({ file: name, ...parseThemeFile(JSON.stringify(v)) });
const resetThemes = () => {
  for (const t of [...prefs.customThemes]) prefs.removeTheme(t.id);
  prefs.useTheme('light');
  prefs.useTheme('dark');
  prefs.theme = 'dark';
};

const env = useSettingsDom();
beforeEach(() => { resetThemes(); env.onTeardown(resetThemes); });

const show = () => env.mount(() => <Appearance />, { flush: true });
const q = <T extends Element = Element>(s: string) => env.target.querySelector<T>(`#appearance ${s}`);
const select = (mode: 'dark' | 'light') => env.target.querySelector<HTMLSelectElement>(`#appearance-${mode}`)!;
const choose = (mode: 'dark' | 'light', id: string) => {
  const s = select(mode);
  s.querySelector<HTMLOptionElement>(`option[value="${id}"]`)!.selected = true;
  s.dispatchEvent(new Event('change', { bubbles: true }));
  flush();
};

async function importFiles(files: [string, string][]) {
  const input = q<HTMLInputElement>('input[type="file"]')!;
  Object.defineProperty(input, 'files', { configurable: true, value: files.map(([name, body]) => new File([body], name, { type: 'application/json' })) });
  input.dispatchEvent(new Event('change', { bubbles: true }));
  await until(() => q('.result')?.textContent?.includes(files[0]![0]), 'import results');
}

describe('Settings › Appearance', () => {
  it('has four rows: the mode, the dark and light themes, custom themes', () => {
    show();
    expect([...env.target.querySelectorAll('#appearance .s-name')].map((n) => n.textContent)).toEqual(['Theme', 'Dark theme', 'Light theme', 'Custom themes']);
    expect([...select('dark').options].map((o) => o.textContent)).toEqual(['Dark', 'Midnight', 'Dim', 'High contrast dark']);
    expect([...select('light').options].map((o) => o.value)).toEqual(['light', 'paper', 'contrast-light']);
    expect(env.target.querySelector('#appearance')!.textContent).toContain('Used when the theme is Dark, or System while your system is dark.');
    expect([select('dark').getAttribute('aria-describedby'), env.target.querySelector('label[for="appearance-light"]')?.textContent]).toEqual(['appearance-dark-desc', 'Light theme']);
  });

  it('picking a light theme under Dark switches the mode; under System it only fills the slot', () => {
    show();
    choose('light', 'paper');
    expect([prefs.theme, prefs.lightTheme, prefs.activeTheme.id]).toEqual(['light', 'paper', 'paper']);
    expect([...env.target.querySelectorAll('[role="radio"]')].map((r) => r.getAttribute('aria-checked'))).toEqual(['false', 'true', 'false']);
    prefs.theme = 'system';
    flush();
    choose('dark', 'dim');
    expect([prefs.theme, prefs.darkTheme]).toEqual(['system', 'dim']);
  });

  it('re-picking the theme a slot shows does nothing; another one applies', () => {
    show();
    choose('light', 'light');
    expect([prefs.theme, prefs.lightTheme, prefs.activeTheme.id]).toEqual(['dark', 'light', 'dark']);
    prefs.installThemes([parsed('n.json', night)]);
    prefs.useTheme('night');
    prefs.removeTheme('night');
    prefs.theme = 'light';
    flush();
    choose('dark', 'dark');
    expect([prefs.theme, prefs.darkTheme, prefs.activeTheme.id]).toEqual(['light', 'night', 'light']);
    choose('dark', 'midnight');
    expect([prefs.theme, prefs.darkTheme, prefs.activeTheme.id]).toEqual(['dark', 'midnight', 'midnight']);
  });

  it('shows the default as selected while the stored id names no theme', () => {
    prefs.installThemes([parsed('n.json', night)]);
    prefs.useTheme('night');
    show();
    expect(select('dark').value).toBe('night');
    prefs.removeTheme('night');
    flush();
    expect([prefs.darkTheme, select('dark').value]).toEqual(['night', 'dark']);
  });

  it('imports several files, says what each did, lists them with Remove', async () => {
    show();
    expect(q('.themes')).toBeNull();
    await importFiles([['night.json', themeJson()], ['typo.json', themeJson({ id: 'typo', color: { bg: { ap: '#000000' } } })], ['notes.txt', 'hello']]);
    const badJsonMsg = (() => { try { JSON.parse('hello'); return ''; } catch (e) { return (e as Error).message; } })();
    expect([...env.target.querySelectorAll('#appearance .result')].map((r) => [r.textContent, r.classList.contains('bad')])).toEqual([
      ['Installed Night (night.json)', false],
      ['typo.json: color.bg.ap: not a colour token', true],
      [`notes.txt: not valid JSON (${badJsonMsg})`, true],
    ]);
    const item = q('.themes li')!;
    expect([item.querySelector('.t-name')?.textContent, item.textContent?.includes('based on Midnight')]).toEqual(['Night', true]);
    expect([...select('dark').options].map((o) => o.value)).toEqual(['dark', 'midnight', 'dim', 'contrast-dark', 'night']);
    expect(select('dark').querySelector('optgroup')?.label).toBe('Custom');
    await importFiles([['night-2.json', themeJson({ name: 'Night two' })]]);
    expect(q('.result')?.textContent).toBe('Replaced Night two (night-2.json)');
    q<HTMLButtonElement>('button[aria-label="Remove Night two"]')!.click();
    flush();
    expect([prefs.customThemes, q('.themes')]).toEqual([[], null]);
  });

  it('lists installed themes alphabetically and hands off focus cleanly on removal', async () => {
    show();
    await importFiles([['zulu.json', themeJson({ id: 'zulu', name: 'Zulu' })]]);
    await importFiles([['amber.json', themeJson({ id: 'amber', name: 'Amber', mode: 'light', base: 'paper' })]]);
    expect([...env.target.querySelectorAll('#appearance .themes .t-name')].map((n) => n.textContent)).toEqual(['Amber', 'Zulu']);

    const removeAmber = q<HTMLButtonElement>('button[aria-label="Remove Amber"]')!;
    removeAmber.focus();
    removeAmber.click();
    flush();
    await Promise.resolve();
    expect(document.activeElement).toBe(q<HTMLButtonElement>('button[aria-label="Remove Zulu"]'));

    (document.activeElement as HTMLButtonElement).click();
    flush();
    await Promise.resolve();
    expect(document.activeElement?.textContent?.trim()).toBe('Import theme…');
  });
});

describe('a theme name wider than its select (issue #382)', () => {
  let perChar = 10;
  beforeEach(() => {
    perChar = 10;
    vi.spyOn(HTMLCanvasElement.prototype, 'getContext').mockReturnValue({ font: '', measureText: (t: string) => ({ width: t.length * perChar }) } as unknown as CanvasRenderingContext2D);
    vi.spyOn(HTMLSelectElement.prototype, 'clientWidth', 'get').mockReturnValue(100);
    vi.stubGlobal('ResizeObserver', class { constructor(private cb: () => void) {} observe() { this.cb(); } disconnect() {} });
  });

  it('says the whole name under the row when cut, clears when it fits, and re-measures on font load', () => {
    const long = 'Night shift with the long name';
    prefs.installThemes([parsed('n.json', { ...night, name: long }), parsed('s.json', { ...night, id: 'short', name: 'Short' })]);
    prefs.useTheme('night');
    show();
    const desc = () => env.target.querySelector('#appearance-dark-desc')!;
    expect([desc().querySelector('.whole')?.textContent, select('dark').getAttribute('aria-describedby')]).toEqual([`Chosen: ${long}`, 'appearance-dark-desc']);
    choose('dark', 'short');
    expect([desc().querySelector('.whole'), desc().textContent]).toEqual([null, 'Used when the theme is Dark, or System while your system is dark.']);

    const fonts = new EventTarget();
    env.stubProp(document, 'fonts', { value: fonts });
    perChar = 2;
    prefs.useTheme('night');
    show();
    expect(desc().querySelector('.whole')).toBeNull();
    perChar = 10;
    fonts.dispatchEvent(new Event('loadingdone'));
    flush();
    expect(desc().querySelector('.whole')?.textContent).toBe(`Chosen: ${long}`);
  });
});

describe('importing large picks and failed saves', () => {
  let log: string[] = [];
  beforeEach(() => { log = []; });
  const file = (name: string, size: number, body: string, gate?: Promise<void>) =>
    ({
      name, size,
      arrayBuffer: async () => {
        if (size > THEME_FILE_MAX) throw new Error('a refused file was read');
        log.push(`read ${name}`);
        await gate;
        return new TextEncoder().encode(body).buffer;
      },
    }) as unknown as File;

  it('refuses a file over 1 MB unread and checks each file before reading the next', async () => {
    const pick = [file('a.json', 10, themeJson()), file('huge.json', THEME_FILE_MAX + 1, ''), file('b.json', 10, '{')];
    const files = readPicked(pick);
    expect((await files.next()).value).toMatchObject({ file: 'a.json', ok: true, theme: { id: 'night' } });
    expect(log).toEqual(['read a.json']);
    expect((await files.next()).value).toEqual({ file: 'huge.json', ok: false, error: '(file): larger than 1 MB; not a theme' });
    expect(log).toEqual(['read a.json']);
    expect((await files.next()).value).toMatchObject({ file: 'b.json', ok: false });
    expect([log, (await files.next()).done]).toEqual([['read a.json', 'read b.json'], true]);
    expect((await importPicked(pick)).map(resultText)).toEqual(['Installed Night (a.json)', 'huge.json: larger than 1 MB; not a theme', expect.stringMatching(/^b\.json: not valid JSON/)]);
    expect((await importPicked([file('edge.json', THEME_FILE_MAX, themeJson().padEnd(THEME_FILE_MAX, ' '))]))[0]).toMatchObject({ ok: true, replaced: true });
  });

  it('serializes concurrent picks in selection order so the later pick wins', async () => {
    let release!: () => void;
    const gate = new Promise<void>((r) => (release = r));
    const one = importPicked([file('first.json', 10, themeJson({ name: 'First' }), gate)]);
    const two = importPicked([file('second.json', 10, themeJson({ name: 'Second' }))]);
    await new Promise((r) => setTimeout(r, 10));
    expect([log, prefs.customThemes.length]).toEqual([['read first.json'], 0]);
    release();
    expect([(await one).map(resultText), (await two).map(resultText), prefs.customThemes.map((t) => t.name)]).toEqual([
      ['Installed First (first.json)'], ['Replaced Second (second.json)'], ['Second'],
    ]);
  });

  it('isolates deeply nested or unreadable files while installing valid siblings', async () => {
    const n = 400_000;
    const deep = `{"folo_theme": 1, "id": "deep", "name": "Deep", "mode": "dark", "$c": ${'['.repeat(n)}${']'.repeat(n)}}`;
    const gone = { name: 'gone.json', get size(): number { throw new Error('gone'); }, arrayBuffer: () => Promise.reject(new Error('never read')) } as unknown as File;
    const results = await importPicked([file('a.json', 10, themeJson()), file('deep.json', deep.length, deep), gone, file('b.json', 10, themeJson({ id: 'dusk', name: 'Dusk' }))]);
    expect(results.map(resultText)).toEqual(['Installed Night (a.json)', 'deep.json: not valid JSON (nested too deep)', "gone.json: couldn't read (gone)", 'Installed Dusk (b.json)']);
    expect(prefs.customThemes.map((t) => t.id)).toEqual(['night', 'dusk']);
  });

  it('reports install failure and storage quota errors cleanly, and cleans up document.fonts listeners', async () => {
    vi.spyOn(prefs, 'installThemes').mockImplementationOnce(() => { throw new Error('boom'); });
    show();
    await importFiles([['night.json', themeJson()]]);
    expect(q('.result')?.textContent).toBe("night.json: couldn't import (boom)");
    await importFiles([['dusk.json', themeJson({ id: 'dusk', name: 'Dusk' })]]);
    expect(q('.result')?.textContent).toBe('Installed Dusk (dusk.json)');

    resetThemes();
    let refuse = true;
    const real = localStorage;
    vi.stubGlobal('localStorage', {
      getItem: (k: string) => real.getItem(k),
      setItem: (k: string, v: string) => { if (refuse && k === 'folo.themes') throw new DOMException('full', 'QuotaExceededError'); real.setItem(k, v); },
      removeItem: (k: string) => real.removeItem(k),
      clear: () => real.clear(),
      key: (i: number) => real.key(i),
      get length() { return real.length; },
    });
    show();
    expect(q('.unsaved')).toBeNull();
    await importFiles([['night.json', themeJson()]]);
    expect([
      q('.unsaved')?.textContent,
      [...env.target.querySelectorAll('#appearance .themes .t-name')].map((n) => n.textContent),
    ]).toEqual([
      "Couldn't save to this browser's storage; your custom themes last until you close this tab.",
      ['Night'],
    ]);
    choose('dark', 'night');
    expect(prefs.activeTheme.id).toBe('night');
    refuse = false;
    await importFiles([['dusk2.json', themeJson({ id: 'dusk2', name: 'Dusk 2' })]]);
    expect(q('.unsaved')).toBeNull();

    const active = new Set<EventListenerOrEventListenerObject>();
    env.stubProp(document, 'fonts', {
      value: { addEventListener: (_: string, fn: EventListenerOrEventListenerObject) => active.add(fn), removeEventListener: (_: string, fn: EventListenerOrEventListenerObject) => active.delete(fn) },
    });
    for (let visit = 0; visit < 3; visit++) {
      show();
      expect(active.size).toBe(2);
      env.unmount();
      expect(active.size).toBe(0);
    }
  });
});

describe("the palette's theme commands", () => {
  it('offers one per theme for a query, custom ones too, and applies the mode/slot rule', () => {
    prefs.installThemes([parsed('n.json', night)]);
    const items = themeCommands();
    expect(items.map((i) => i.label)).toEqual([
      'Theme: Dark', 'Theme: Midnight', 'Theme: Dim', 'Theme: High contrast dark', 'Theme: Night',
      'Theme: Light', 'Theme: Paper', 'Theme: High contrast light',
    ]);
    expect([items.every((i) => i.scoped), rank(items, ''), rank(items, 'paper')[0]?.label, rank(items, 'theme').length, items[0]!.hint]).toEqual([
      true, [], 'Theme: Paper', items.length, ['Dark', 'in use'],
    ]);
    items.find((i) => i.label === 'Theme: Paper')!.run();
    expect([prefs.theme, prefs.lightTheme]).toEqual(['light', 'paper']);
    themeCommands().find((i) => i.label === 'Theme: Night')!.run();
    expect([prefs.theme, prefs.darkTheme, prefs.activeTheme.base]).toEqual(['dark', 'night', 'midnight']);
  });
});
