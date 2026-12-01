// @vitest-environment happy-dom
// Preferences across tabs (shell F2) and type sanitization of stored values (s6-shell-1).
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { PrefsStore } from './prefs';
import { keyPrefs } from './ui/keyPrefs';

const KEY = 'folo.prefs';
const read = () => JSON.parse(localStorage.getItem(KEY)!) as Record<string, unknown>;
const fromOtherTab = (key: string, value: string) => {
  localStorage.setItem(key, value);
  window.dispatchEvent(new StorageEvent('storage', { key, newValue: value }));
};

beforeEach(() => localStorage.clear());
afterEach(() => {
  vi.restoreAllMocks();
  localStorage.clear();
});

describe('preferences across tabs', () => {
  it('saving one preference keeps what another tab stored for the others', () => {
    const a = new PrefsStore();
    const b = new PrefsStore();
    a.theme = 'light';
    a.units = 'metric';
    a.serverUrl = 'http://gpu-box:7878/';
    b.sidebarCollapsed = true;
    expect(read()).toMatchObject({ theme: 'light', units: 'metric', serverUrl: 'http://gpu-box:7878', sidebarCollapsed: true });
    expect(localStorage.getItem('folo.theme')).toBe('light');
    fromOtherTab(KEY, JSON.stringify({ ...read(), later: 1 }));
    b.units = 'binary';
    expect(read()).toMatchObject({ later: 1, theme: 'light', units: 'binary' });
  });

  it('keeps a change whose write failed for the next save, even if another tab saves meanwhile', () => {
    const a = new PrefsStore();
    const full = vi.spyOn(localStorage, 'setItem').mockImplementation(() => { throw new DOMException('full', 'QuotaExceededError'); });
    a.serverUrl = 'http://gpu-box:7878';
    full.mockRestore();
    expect(localStorage.getItem(KEY)).toBeNull();
    a.sidebarCollapsed = true;
    expect(read()).toMatchObject({ serverUrl: 'http://gpu-box:7878', sidebarCollapsed: true });

    localStorage.clear();
    const b = new PrefsStore();
    const full2 = vi.spyOn(localStorage, 'setItem').mockImplementation(() => { throw new DOMException('full', 'QuotaExceededError'); });
    b.units = 'metric';
    full2.mockRestore();
    fromOtherTab(KEY, JSON.stringify({ theme: 'dark', serverUrl: '', units: 'binary', sidebarCollapsed: true, labelAgent: null }));
    expect([b.units, b.sidebarCollapsed]).toEqual(['metric', true]);
    b.theme = 'light';
    expect(read()).toMatchObject({ units: 'metric', sidebarCollapsed: true, theme: 'light' });
  });

  it("shows another tab's theme, units and sidebar at once, but keeps its own server address", () => {
    const b = new PrefsStore();
    expect([b.theme, b.units, b.sidebarCollapsed, b.serverUrl]).toEqual(['dark', 'binary', false, '']);
    fromOtherTab(KEY, JSON.stringify({ theme: 'light', serverUrl: 'http://gpu-box:7878', units: 'metric', sidebarCollapsed: true, labelAgent: null }));
    fromOtherTab('folo.theme', 'light');
    expect([b.theme, b.resolvedTheme, b.units, b.sidebarCollapsed, b.serverUrl]).toEqual(['light', 'light', 'metric', true, '']);
    localStorage.clear();
    window.dispatchEvent(new StorageEvent('storage', { key: null }));
    expect([b.theme, b.units, b.sidebarCollapsed]).toEqual(['dark', 'binary', false]);
  });

  it('accepts antigravity as a stored labeling agent and preserves it across saves', () => {
    localStorage.setItem(KEY, JSON.stringify({ labelAgent: 'antigravity' }));
    const a = new PrefsStore();
    expect(a.labelAgent).toBe('antigravity');
    a.units = 'metric';
    expect(read()).toMatchObject({ labelAgent: 'antigravity', units: 'metric' });
  });

  it('persists loss smoothing and Y scale across stores, syncs across tabs, and sanitizes invalid values', () => {
    const a = new PrefsStore();
    expect([a.lossSmoothing, a.lossScale]).toEqual(['0.98', 'log']);
    a.lossSmoothing = '0';
    a.lossScale = 'lin';
    expect(read()).toMatchObject({ lossSmoothing: '0', lossScale: 'lin' });
    const b = new PrefsStore();
    expect([b.lossSmoothing, b.lossScale]).toEqual(['0', 'lin']);
    fromOtherTab(KEY, JSON.stringify({ ...read(), lossSmoothing: '0.6', lossScale: 'log' }));
    expect([b.lossSmoothing, b.lossScale]).toEqual(['0.6', 'log']);
    localStorage.setItem(KEY, JSON.stringify({ lossSmoothing: '0.5', lossScale: 'exp' }));
    expect([new PrefsStore().lossSmoothing, new PrefsStore().lossScale]).toEqual(['0.98', 'log']);
  });

  it('turns single-key shortcuts off and on as another tab does', () => {
    fromOtherTab('folo.singleKeys', 'off');
    expect(keyPrefs.singleKeys).toBe(false);
    fromOtherTab('folo.singleKeys', 'on');
    expect(keyPrefs.singleKeys).toBe(true);
  });
});

describe('stored preferences of the wrong type', () => {
  for (const [what, stored] of [
    ['wrong types', { serverUrl: 42, theme: 'neon', units: 7, sidebarCollapsed: 'yes', labelAgent: 'gpt' }],
    ['nulls', { serverUrl: null, theme: null, units: null, sidebarCollapsed: null, labelAgent: null }],
    ['an array', [1, 2, 3]],
    ['a string', 'http://x'],
  ] as const) {
    it(`fall back to the defaults: ${what}`, () => {
      localStorage.setItem(KEY, JSON.stringify(stored));
      const p = new PrefsStore();
      expect([p.serverUrl, p.theme, p.units, p.sidebarCollapsed, p.labelAgent]).toEqual(['', 'dark', 'binary', false, null]);
    });
  }

  it('keep the values of the right type and the keys of a later version', () => {
    localStorage.setItem(KEY, JSON.stringify({ serverUrl: 'http://gpu-box:7878', theme: 'light', units: 'metric', sidebarCollapsed: 1, later: { a: 1 } }));
    const p = new PrefsStore();
    expect([p.serverUrl, p.theme, p.units, p.sidebarCollapsed]).toEqual(['http://gpu-box:7878', 'light', 'metric', false]);
    p.units = 'binary';
    expect(read()).toMatchObject({ later: { a: 1 }, serverUrl: 'http://gpu-box:7878', units: 'binary' });
  });

  it('a value of the wrong type from another tab is not taken', () => {
    const p = new PrefsStore();
    fromOtherTab(KEY, JSON.stringify({ theme: 5, sidebarCollapsed: 'yes' }));
    expect([p.theme, p.sidebarCollapsed]).toEqual(['dark', false]);
  });
});
