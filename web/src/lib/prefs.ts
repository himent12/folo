// User preferences, persisted to localStorage, and the custom themes installed in this browser (`folo.themes`).

import { computed, signal, type Signal } from 'fw';
import type { LabelAgentId } from './api/types';
import { defaultThemeId, importThemes, readStoredThemes, themeCatalog, type CustomThemeFile, type ImportResult, type Mode, type ParsedFile, type Theme } from './design/themes';

export type ThemePref = 'dark' | 'light' | 'system';
export type Units = 'metric' | 'binary';
export type LossSmoothingPref = '0' | '0.6' | '0.9' | '0.98';
export type LossScalePref = 'lin' | 'log';

interface Prefs {
  theme: ThemePref;
  darkTheme: string;
  lightTheme: string;
  serverUrl: string;
  units: Units;
  sidebarCollapsed: boolean;
  labelAgent: LabelAgentId | null;
  lossSmoothing: LossSmoothingPref;
  lossScale: LossScalePref;
}

const KEY = 'folo.prefs';
/** The installed custom themes: an array of checked theme files (design/THEMES.md, Custom themes). */
export const THEMES_KEY = 'folo.themes';
const defaults: Prefs = {
  theme: 'dark',
  darkTheme: 'dark',
  lightTheme: 'light',
  serverUrl: '',
  units: 'binary',
  sidebarCollapsed: false,
  labelAgent: null,
  lossSmoothing: '0.98',
  lossScale: 'log',
};
const SYNC_KEYS = ['theme', 'darkTheme', 'lightTheme', 'units', 'sidebarCollapsed', 'labelAgent', 'lossSmoothing', 'lossScale'] as const;
const isThemeId = (v: unknown): v is string => typeof v === 'string' && v.length > 0 && v.length <= 80;
const oneOf = <T>(...vals: readonly T[]) => (v: unknown): v is T => vals.includes(v as T);
const isThemePref = oneOf<ThemePref>('dark', 'light', 'system');
const isUnits = oneOf<Units>('metric', 'binary');
const isAgent = oneOf<LabelAgentId | null>(null, 'claude', 'codex', 'antigravity');
const isSmooth = oneOf<LossSmoothingPref>('0', '0.6', '0.9', '0.98');
const isScale = oneOf<LossScalePref>('lin', 'log');

/** Replaces wrong-typed stored values with defaults while preserving unknown keys from newer versions (s6-shell-1). */
export function sanitize(raw: unknown): Prefs {
  const o: Record<string, unknown> = raw !== null && typeof raw === 'object' && !Array.isArray(raw) ? { ...(raw as Record<string, unknown>) } : {};
  const pick = <T>(v: unknown, ok: (v: unknown) => v is T, d: T): T => (ok(v) ? v : d);
  return {
    ...o,
    theme: pick(o.theme, isThemePref, defaults.theme),
    darkTheme: pick(o.darkTheme, isThemeId, defaults.darkTheme),
    lightTheme: pick(o.lightTheme, isThemeId, defaults.lightTheme),
    serverUrl: pick(o.serverUrl, (v): v is string => typeof v === 'string', defaults.serverUrl).trim(),
    units: pick(o.units, isUnits, defaults.units),
    sidebarCollapsed: pick(o.sidebarCollapsed, (v): v is boolean => typeof v === 'boolean', defaults.sidebarCollapsed),
    labelAgent: pick(o.labelAgent, isAgent, defaults.labelAgent),
    lossSmoothing: pick(o.lossSmoothing, isSmooth, defaults.lossSmoothing),
    lossScale: pick(o.lossScale, isScale, defaults.lossScale),
  } as Prefs;
}

function stored(): Prefs | null {
  try {
    const raw = localStorage.getItem(KEY);
    const theme = localStorage.getItem('folo.theme');
    let parsed: unknown = {};
    try { parsed = raw ? JSON.parse(raw) : {}; } catch { /* broken JSON -> defaults */ }
    const p = sanitize(parsed);
    if (isThemePref(theme)) p.theme = theme;
    return p;
  } catch {
    return null;
  }
}

function storedThemes(): CustomThemeFile[] | null {
  let raw: string | null;
  try { raw = localStorage.getItem(THEMES_KEY); } catch { return null; }
  try { return readStoredThemes(raw ? JSON.parse(raw) : []); } catch { return []; }
}

type ThemesChange = { put: CustomThemeFile[] } | { remove: string };

function applyChange(themes: readonly CustomThemeFile[], change: ThemesChange): CustomThemeFile[] {
  if ('remove' in change) return themes.filter((t) => t.id !== change.remove);
  const out = [...themes];
  for (const t of change.put) {
    const at = out.findIndex((x) => x.id === t.id);
    if (at >= 0) out[at] = t;
    else out.push(t);
  }
  return out;
}

/** Exported for tests; the app uses `prefs`. */
export class PrefsStore {
  #p: { [K in keyof Prefs]: Signal<Prefs[K]> };
  #rest: Prefs;
  #dirty = new Set<keyof Prefs>();
  #systemDark = signal(true);
  #resolved = computed<'dark' | 'light'>(() => {
    const t = this.#p.theme.get();
    return t === 'system' ? (this.#systemDark.get() ? 'dark' : 'light') : t;
  });
  #customThemes = signal<CustomThemeFile[]>([]);
  #themesKnown: CustomThemeFile[] = [];
  #themesPending: ThemesChange[] = [];
  #themesUnsaved = signal(false);
  #catalog = computed(() => themeCatalog(this.#customThemes.get()));
  #active = computed<Theme>(() => this.slotTheme(this.#resolved.get()));

  constructor() {
    // Read storage only inside try/catch (touching `localStorage` on an opaque origin throws).
    const p = stored() ?? { ...defaults };
    this.#rest = p;
    this.#p = Object.fromEntries((Object.keys(defaults) as (keyof Prefs)[]).map((k) => [k, signal(p[k])])) as { [K in keyof Prefs]: Signal<Prefs[K]> };
    this.#customThemes.set(this.#current());
    if (typeof window === 'undefined') return;
    const mq = matchMedia('(prefers-color-scheme: dark)');
    this.#systemDark.set(mq.matches);
    mq.addEventListener('change', (e) => this.#systemDark.set(e.matches));
    window.addEventListener('storage', (e) => {
      if (e.key === null || e.key === THEMES_KEY) this.#customThemes.set(this.#current());
      if (e.key !== null && e.key !== KEY && e.key !== 'folo.theme') return;
      const next = stored();
      if (!next) return;
      this.#rest = next;
      // Follow every pref except serverUrl (this tab stays on its connected server); keep dirty local writes.
      for (const k of SYNC_KEYS) if (!this.#dirty.has(k)) (this.#p[k] as Signal<unknown>).set(next[k]);
    });
  }

  /** The mode on screen (`data-theme`): the preference, or the operating system's under System. */
  get resolvedTheme(): 'dark' | 'light' { return this.#resolved.get(); }
  /** The theme on screen, resolved (its palette, its `data-theme-id`, a custom theme's inline colours). */
  get activeTheme(): Theme { return this.#active.get(); }
  /** The stored theme id of each mode (may name no theme now: `slotTheme` says what shows). */
  get darkTheme() { return this.#p.darkTheme.get(); }
  get lightTheme() { return this.#p.lightTheme.get(); }

  /** The theme a mode shows: its stored choice, or the mode's default when that names no theme of the mode. */
  slotTheme(mode: Mode): Theme {
    const { byId } = this.#catalog.get();
    const t = byId.get(this.#p[mode === 'dark' ? 'darkTheme' : 'lightTheme'].get());
    return t && t.mode === mode ? t : byId.get(defaultThemeId(mode))!;
  }

  /** The themes of a mode: built-ins in order, then custom ones by name. */
  themesFor(mode: Mode): readonly Theme[] { return this.#catalog.get()[mode]; }
  /** True while a change to the custom themes is not saved (storage refused/full): lasts for this tab. */
  get themesUnsaved(): boolean { return this.#themesUnsaved.get(); }
  /** The custom themes installed in this browser, as stored (in the order installed). */
  get customThemes(): readonly CustomThemeFile[] { return this.#customThemes.get(); }
  /** The installed custom themes resolved, in catalog name order. */
  get installedThemes(): readonly Theme[] { return this.#catalog.get().custom; }

  /** Picks theme `id` for its mode; switches mode under Dark/Light, keeps System. False when unknown. */
  useTheme(id: string): boolean {
    const t = this.#catalog.peek().byId.get(id);
    if (!t) return false;
    this.#set(t.mode === 'dark' ? 'darkTheme' : 'lightTheme', t.id);
    const mode = this.#p.theme.peek();
    if (mode !== 'system' && mode !== t.mode) this.theme = t.mode;
    return true;
  }

  /** Installs parsed files (`readThemeFile`), replacing matching ids, and reports per-file outcomes. */
  installThemes(files: readonly ParsedFile[]): ImportResult[] {
    const { accepted, results } = importThemes(this.#current(), files);
    if (accepted.length) this.#changeThemes({ put: accepted });
    return results;
  }

  /** Removes custom theme `id`; a mode using it falls back to its default while keeping the stored id. */
  removeTheme(id: string) {
    this.#changeThemes({ remove: id });
  }

  #current(): CustomThemeFile[] {
    const cur = storedThemes();
    if (cur) this.#themesKnown = cur;
    return this.#themesPending.reduce(applyChange, this.#themesKnown);
  }

  #changeThemes(change: ThemesChange) {
    this.#themesPending.push(change);
    const themes = this.#current();
    this.#customThemes.set(themes);
    try {
      localStorage.setItem(THEMES_KEY, JSON.stringify(themes));
      this.#themesKnown = themes;
      this.#themesPending = [];
      this.#themesUnsaved.set(false);
    } catch {
      this.#themesUnsaved.set(true);
    }
  }

  #set<K extends keyof Prefs>(key: K, v: Prefs[K]) {
    this.#p[key].set(v);
    this.#save(key);
  }

  get theme() { return this.#p.theme.get(); }
  set theme(v: ThemePref) { this.#set('theme', v); }
  get serverUrl() { return this.#p.serverUrl.get(); }
  set serverUrl(v: string) { this.#set('serverUrl', v.trim().replace(/\/+$/, '')); }
  get units() { return this.#p.units.get(); }
  set units(v: Units) { this.#set('units', v); }
  get sidebarCollapsed() { return this.#p.sidebarCollapsed.get(); }
  set sidebarCollapsed(v: boolean) { this.#set('sidebarCollapsed', v); }
  get labelAgent() { return this.#p.labelAgent.get(); }
  set labelAgent(v: LabelAgentId | null) { this.#set('labelAgent', v); }
  get lossSmoothing() { return this.#p.lossSmoothing.get(); }
  set lossSmoothing(v: LossSmoothingPref) { this.#set('lossSmoothing', v); }
  get lossScale() { return this.#p.lossScale.get(); }
  set lossScale(v: LossScalePref) { this.#set('lossScale', v); }

  /** Cycle dark → light → system. */
  cycleTheme() {
    this.theme = this.theme === 'dark' ? 'light' : this.theme === 'light' ? 'system' : 'dark';
  }

  /** Merges dirty local changes over current storage so concurrent tabs never clobber each other (shell F2). */
  #save<K extends keyof Prefs>(key: K) {
    this.#dirty.add(key);
    const out = { ...(stored() ?? this.#rest) } as Record<keyof Prefs, unknown>;
    for (const k of this.#dirty) out[k] = this.#p[k].peek();
    this.#rest = out as Prefs;
    try {
      localStorage.setItem(KEY, JSON.stringify(out));
      localStorage.setItem('folo.theme', this.#rest.theme);
      this.#dirty.clear();
    } catch {
      /* storage may be unavailable (private mode); preferences last for the session */
    }
  }
}

export const prefs = new PrefsStore();
