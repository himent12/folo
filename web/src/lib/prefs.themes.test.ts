// @vitest-environment happy-dom
// Theme preferences (design/THEMES.md): per-mode slots, mode switching, custom themes store across tabs & quota/blocked storage.
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { parseThemeFile, type CustomThemeFile, type ParsedFile } from './design/themes';
import { PrefsStore, sanitize, THEMES_KEY } from './prefs';

const file = (name: string, text: string): ParsedFile => ({ file: name, ...parseThemeFile(text) });
const prefsOf = () => JSON.parse(localStorage.getItem('folo.prefs')!) as Record<string, unknown>;
const night: CustomThemeFile = { folo_theme: 1, id: 'night', name: 'Night', mode: 'dark', base: 'midnight', color: { bg: { app: '#0B0D12' } } };
const theme = (id: string, name = id.toUpperCase()) => file(`${id}.json`, JSON.stringify({ ...night, id, name }));
const ids = (p: PrefsStore) => p.customThemes.map((t) => t.id);
const storedIds = () => (JSON.parse(realStorage.getItem(THEMES_KEY)!) as { id: string }[]).map((t) => t.id);

const realStorage = localStorage;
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

describe('theme preferences', () => {
  beforeEach(() => realStorage.clear());
  afterEach(() => {
    vi.restoreAllMocks();
    vi.unstubAllGlobals();
    realStorage.clear();
  });

  it('defaults each mode to its own theme', () => {
    const p = new PrefsStore();
    expect([p.darkTheme, p.lightTheme, p.activeTheme.id]).toEqual(['dark', 'light', 'dark']);
    p.theme = 'light';
    expect(p.activeTheme).toMatchObject({ id: 'light', base: 'light', mode: 'light', vars: [] });
  });

  it('keeps a stored id that names no theme, and shows the default for it', () => {
    expect(sanitize({ darkTheme: 'gone', lightTheme: 7 })).toMatchObject({ darkTheme: 'gone', lightTheme: 'light' });
    localStorage.setItem('folo.prefs', JSON.stringify({ theme: 'dark', darkTheme: 'gone' }));
    const p = new PrefsStore();
    expect([p.darkTheme, p.activeTheme.id, p.slotTheme('dark').id]).toEqual(['gone', 'dark', 'dark']);
    p.installThemes([file('gone.json', JSON.stringify({ ...night, id: 'gone' }))]);
    expect(p.activeTheme).toMatchObject({ id: 'gone', custom: true });
  });

  it('picks a theme of the other mode: switches the mode under Dark or Light, keeps System', () => {
    const p = new PrefsStore();
    expect(p.useTheme('paper')).toBe(true);
    expect([p.theme, p.lightTheme, p.darkTheme, p.activeTheme.id]).toEqual(['light', 'paper', 'dark', 'paper']);
    p.useTheme('midnight');
    expect([p.theme, p.darkTheme, p.lightTheme]).toEqual(['dark', 'midnight', 'paper']);
    p.theme = 'system';
    p.useTheme('contrast-light');
    expect([p.theme, p.lightTheme]).toEqual(['system', 'contrast-light']);
    expect(p.useTheme('nothing')).toBe(false);
    expect(prefsOf()).toMatchObject({ theme: 'system', darkTheme: 'midnight', lightTheme: 'contrast-light' });
    const q = new PrefsStore();
    expect([q.theme, q.darkTheme, q.lightTheme]).toEqual(['system', 'midnight', 'contrast-light']);
  });

  it('installs, stores, removes custom themes; a mode that used a removed one shows its default', () => {
    const p = new PrefsStore();
    const r = p.installThemes([file('night.json', JSON.stringify(night)), file('bad.json', '{')]);
    expect(r.map((x) => x.ok)).toEqual([true, false]);
    expect(JSON.parse(localStorage.getItem(THEMES_KEY)!)).toEqual([night]);
    expect(p.themesFor('dark').map((t) => t.id)).toEqual(['dark', 'midnight', 'dim', 'contrast-dark', 'night']);
    p.useTheme('night');
    expect(p.activeTheme).toMatchObject({ id: 'night', base: 'midnight', vars: [['--bg-app', '#0b0d12']] });
    p.removeTheme('night');
    expect([p.darkTheme, p.activeTheme.id, p.customThemes.length]).toEqual(['night', 'dark', 0]);
    expect(JSON.parse(localStorage.getItem(THEMES_KEY)!)).toEqual([]);
  });

  it("follows another tab's custom themes and theme choices", () => {
    const p = new PrefsStore();
    fromOtherTab(THEMES_KEY, JSON.stringify([night]));
    fromOtherTab('folo.prefs', JSON.stringify({ theme: 'dark', darkTheme: 'night' }));
    expect(p.activeTheme.id).toBe('night');
    new PrefsStore().installThemes([file('b.json', JSON.stringify({ ...night, id: 'b', name: 'B' }))]);
    fromOtherTab(THEMES_KEY, localStorage.getItem(THEMES_KEY)!);
    expect(ids(p)).toEqual(['night', 'b']);
    localStorage.clear();
    window.dispatchEvent(new StorageEvent('storage', { key: null }));
    expect([p.customThemes.length, p.activeTheme.id]).toEqual([0, 'dark']);
  });

  describe('when the browser refuses to write folo.themes (storage full), reads still working', () => {
    let refuse = true;
    beforeEach(() => {
      refuse = true;
      vi.stubGlobal('localStorage', wrapStorage({
        setItem: (k, v) => {
          if (refuse && k === THEMES_KEY) throw new DOMException('full', 'QuotaExceededError');
          realStorage.setItem(k, v);
        },
      }));
    });

    it('keeps an unsaved import over the stored list: import A, select A, import B keeps both', () => {
      const p = new PrefsStore();
      expect(p.installThemes([theme('a')])[0]).toMatchObject({ ok: true, replaced: false });
      expect([p.themesUnsaved, localStorage.getItem(THEMES_KEY)]).toEqual([true, null]);
      expect(p.useTheme('a')).toBe(true);
      expect(p.installThemes([theme('b')])[0]).toMatchObject({ ok: true, replaced: false });
      expect([ids(p), p.activeTheme.id]).toEqual([['a', 'b'], 'a']);
      expect(p.installThemes([theme('a')])[0]).toMatchObject({ ok: true, replaced: true });
      fromOtherTab(THEMES_KEY, JSON.stringify([{ ...night, id: 'c', name: 'C' }]));
      expect(ids(p)).toEqual(['c', 'a', 'b']);
      refuse = false;
      p.removeTheme('c');
      expect([p.themesUnsaved, storedIds()]).toEqual([false, ['a', 'b']]);
    });

    it('a failed removal is not undone by the next operation', () => {
      refuse = false;
      const p = new PrefsStore();
      p.installThemes([theme('a'), theme('b')]);
      refuse = true;
      p.removeTheme('a');
      expect([ids(p), p.themesUnsaved, storedIds()]).toEqual([['b'], true, ['a', 'b']]);
      p.installThemes([theme('c')]);
      expect(ids(p)).toEqual(['b', 'c']);
      fromOtherTab('folo.prefs', JSON.stringify({ theme: 'dark' }));
      window.dispatchEvent(new StorageEvent('storage', { key: THEMES_KEY }));
      expect(ids(p)).toEqual(['b', 'c']);
    });
  });

  describe("when storage can't be read or written (blocked, or localStorage null)", () => {
    it('localStorage null: an import installs for this tab, usable in the selects and removable', () => {
      vi.stubGlobal('localStorage', null);
      const p = new PrefsStore();
      expect(p.installThemes([theme('aaa')])).toEqual([{ file: 'aaa.json', ok: true, id: 'aaa', name: 'AAA', replaced: false }]);
      expect([ids(p), p.themesUnsaved]).toEqual([['aaa'], true]);
      expect(p.themesFor('dark').map((t) => t.id)).toContain('aaa');
      expect(p.useTheme('aaa')).toBe(true);
      expect(p.activeTheme.id).toBe('aaa');
      expect(p.installThemes([theme('bbb')])[0]).toMatchObject({ ok: true, replaced: false });
      expect(p.installThemes([theme('aaa', 'Again')])[0]).toMatchObject({ ok: true, replaced: true });
      expect(ids(p)).toEqual(['aaa', 'bbb']);
      p.removeTheme('aaa');
      expect([ids(p), p.activeTheme.id]).toEqual([['bbb'], 'dark']);
    });

    it('localStorage itself throwing (an opaque origin): Studio starts, and an import lasts for the tab', async () => {
      const own = Object.getOwnPropertyDescriptor(globalThis, 'localStorage');
      Object.defineProperty(globalThis, 'localStorage', { configurable: true, get() { throw new DOMException('denied', 'SecurityError'); } });
      try {
        expect(() => typeof localStorage).toThrow('denied');
        vi.resetModules();
        const { prefs } = await import('./prefs');
        const { keyPrefs } = await import('./ui/keyPrefs');
        expect([prefs.theme, prefs.darkTheme, prefs.customThemes, keyPrefs.singleKeys]).toEqual(['dark', 'dark', [], true]);
        expect(prefs.installThemes([theme('aaa')])).toEqual([{ file: 'aaa.json', ok: true, id: 'aaa', name: 'AAA', replaced: false }]);
        expect([ids(prefs), prefs.themesUnsaved]).toEqual([['aaa'], true]);
        expect(prefs.useTheme('aaa')).toBe(true);
        expect(prefs.activeTheme.id).toBe('aaa');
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

    it('reads and writes both throwing: the same, then reconciled over what storage holds once it is back', () => {
      realStorage.setItem(THEMES_KEY, JSON.stringify([{ ...night, id: 'old', name: 'Old' }]));
      let blocked = false;
      const fail = () => { if (blocked) throw new DOMException('blocked', 'SecurityError'); };
      vi.stubGlobal('localStorage', wrapStorage({
        getItem: (k) => (fail(), realStorage.getItem(k)),
        setItem: (k, v) => (fail(), realStorage.setItem(k, v)),
        removeItem: (k) => (fail(), realStorage.removeItem(k)),
      }));
      const p = new PrefsStore();
      expect(ids(p)).toEqual(['old']);
      blocked = true;
      p.installThemes([theme('a'), theme('b')]);
      p.removeTheme('old');
      expect([ids(p), p.themesUnsaved]).toEqual([['a', 'b'], true]);
      p.removeTheme('a');
      expect([ids(p), p.useTheme('b')]).toEqual([['b'], true]);
      window.dispatchEvent(new StorageEvent('storage', { key: THEMES_KEY }));
      expect(ids(p)).toEqual(['b']);
      blocked = false;
      realStorage.setItem(THEMES_KEY, JSON.stringify([{ ...night, id: 'old', name: 'Old' }, { ...night, id: 'other', name: 'Other' }]));
      window.dispatchEvent(new StorageEvent('storage', { key: THEMES_KEY }));
      expect([ids(p), p.themesUnsaved]).toEqual([['other', 'b'], true]);
      p.installThemes([theme('c')]);
      expect([ids(p), p.themesUnsaved, storedIds()]).toEqual([['other', 'b', 'c'], false, ['other', 'b', 'c']]);
    });
  });

  it('lists the installed themes in catalog order, resolves once per catalog, and ignores broken storage', () => {
    const p = new PrefsStore();
    p.installThemes([
      file('z.json', JSON.stringify({ ...night, id: 'zulu', name: 'Zulu' })),
      file('a.json', JSON.stringify({ ...night, id: 'amber', name: 'Amber', mode: 'light', base: 'paper' })),
    ]);
    expect(ids(p)).toEqual(['zulu', 'amber']);
    expect(p.installedThemes.map((t) => t.id)).toEqual(['amber', 'zulu']);
    const list = p.themesFor('dark');
    expect(p.themesFor('dark')).toBe(list);
    expect(p.slotTheme('dark')).toBe(list[0]);
    expect(p.installedThemes[1]).toBe(list.at(-1));
    expect(p.installedThemes[0]).toBe(p.themesFor('light').at(-1));
    p.installThemes([file('m.json', JSON.stringify({ ...night, id: 'm', name: 'M' }))]);
    expect(p.themesFor('dark')).not.toBe(list);

    localStorage.setItem(THEMES_KEY, '[{"folo_theme":1');
    expect(new PrefsStore().customThemes).toEqual([]);
    localStorage.setItem(THEMES_KEY, JSON.stringify([night, { ...night, id: 'x', mode: 'grey' }]));
    expect(ids(new PrefsStore())).toEqual(['night']);
  });
});
