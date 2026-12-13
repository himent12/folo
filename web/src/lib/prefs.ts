// User preferences, persisted to localStorage, and custom themes installed in this browser (`folo.themes`).
import { computed, signal, type Signal } from 'fw';
import type { LabelAgentId } from './api/types';
import { defaultThemeId, importThemes, readStoredThemes, themeCatalog, type CustomThemeFile, type ImportResult, type Mode, type ParsedFile, type Theme } from './design/themes';

export type ThemePref = 'dark' | 'light' | 'system';
export type Units = 'metric' | 'binary';
export type LossSmoothingPref = '0' | '0.6' | '0.9' | '0.98';
export type LossScalePref = 'lin' | 'log';

interface Prefs {
  theme: ThemePref; darkTheme: string; lightTheme: string; serverUrl: string; units: Units;
  sidebarCollapsed: boolean; labelAgent: LabelAgentId | null; lossSmoothing: LossSmoothingPref; lossScale: LossScalePref;
}

const KEY = 'folo.prefs';
export const THEMES_KEY = 'folo.themes';
const defaults: Prefs = {
  theme: 'dark', darkTheme: 'dark', lightTheme: 'light', serverUrl: '', units: 'binary',
  sidebarCollapsed: false, labelAgent: null, lossSmoothing: '0.98', lossScale: 'log',
};
const SYNC_KEYS = ['theme', 'darkTheme', 'lightTheme', 'units', 'sidebarCollapsed', 'labelAgent', 'lossSmoothing', 'lossScale'] as const;
const isThemeId = (v: unknown): v is string => typeof v === 'string' && v.length > 0 && v.length <= 80;
const oneOf = <T>(...vals: readonly T[]) => (v: unknown): v is T => vals.includes(v as T);
const CHECKS: { [K in keyof Prefs]: (v: unknown) => v is Prefs[K] } = {
  theme: oneOf<ThemePref>('dark', 'light', 'system'), darkTheme: isThemeId, lightTheme: isThemeId,
  serverUrl: (v): v is string => typeof v === 'string', units: oneOf<Units>('metric', 'binary'),
  sidebarCollapsed: (v): v is boolean => typeof v === 'boolean', labelAgent: oneOf<LabelAgentId | null>(null, 'claude', 'codex', 'antigravity'),
  lossSmoothing: oneOf<LossSmoothingPref>('0', '0.6', '0.9', '0.98'), lossScale: oneOf<LossScalePref>('lin', 'log'),
};

export function sanitize(raw: unknown): Prefs {
  const o: Record<string, unknown> = raw !== null && typeof raw === 'object' && !Array.isArray(raw) ? { ...(raw as Record<string, unknown>) } : {};
  for (const k of Object.keys(defaults) as (keyof Prefs)[]) o[k] = CHECKS[k](o[k]) ? o[k] : defaults[k];
  o.serverUrl = (o.serverUrl as string).trim();
  return o as unknown as Prefs;
}

function stored(): Prefs | null {
  try {
    const raw = localStorage.getItem(KEY), theme = localStorage.getItem('folo.theme');
    let parsed: unknown = {};
    try { parsed = raw ? JSON.parse(raw) : {}; } catch { /* broken JSON -> defaults */ }
    const p = sanitize(parsed);
    if (CHECKS.theme(theme)) p.theme = theme;
    return p;
  } catch { return null; }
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
    if (at >= 0) out[at] = t; else out.push(t);
  }
  return out;
}

export class PrefsStore {
  #p: { [K in keyof Prefs]: Signal<Prefs[K]> };
  #rest: Prefs;
  #dirty = new Set<keyof Prefs>();
  #systemDark = signal(true);
  #resolved = computed<'dark' | 'light'>(() => { const t = this.#p.theme.get(); return t === 'system' ? (this.#systemDark.get() ? 'dark' : 'light') : t; });
  #customThemes = signal<CustomThemeFile[]>([]);
  #themesKnown: CustomThemeFile[] = [];
  #themesPending: ThemesChange[] = [];
  #themesUnsaved = signal(false);
  #catalog = computed(() => themeCatalog(this.#customThemes.get()));
  #active = computed<Theme>(() => this.slotTheme(this.#resolved.get()));

  constructor() {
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
      for (const k of SYNC_KEYS) if (!this.#dirty.has(k)) (this.#p[k] as Signal<unknown>).set(next[k]);
    });
  }

  get resolvedTheme(): 'dark' | 'light' { return this.#resolved.get(); }
  get activeTheme(): Theme { return this.#active.get(); }
  get darkTheme() { return this.#p.darkTheme.get(); }
  get lightTheme() { return this.#p.lightTheme.get(); }
  slotTheme(mode: Mode): Theme {
    const { byId } = this.#catalog.get(), t = byId.get(this.#p[mode === 'dark' ? 'darkTheme' : 'lightTheme'].get());
    return t && t.mode === mode ? t : byId.get(defaultThemeId(mode))!;
  }
  themesFor(mode: Mode): readonly Theme[] { return this.#catalog.get()[mode]; }
  get themesUnsaved(): boolean { return this.#themesUnsaved.get(); }
  get customThemes(): readonly CustomThemeFile[] { return this.#customThemes.get(); }
  get installedThemes(): readonly Theme[] { return this.#catalog.get().custom; }

  useTheme(id: string): boolean {
    const t = this.#catalog.peek().byId.get(id);
    if (!t) return false;
    this.#set(t.mode === 'dark' ? 'darkTheme' : 'lightTheme', t.id);
    const mode = this.#p.theme.peek();
    if (mode !== 'system' && mode !== t.mode) this.theme = t.mode;
    return true;
  }

  installThemes(files: readonly ParsedFile[]): ImportResult[] {
    const { accepted, results } = importThemes(this.#current(), files);
    if (accepted.length) this.#changeThemes({ put: accepted });
    return results;
  }
  removeTheme(id: string) { this.#changeThemes({ remove: id }); }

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
      this.#themesKnown = themes; this.#themesPending = []; this.#themesUnsaved.set(false);
    } catch { this.#themesUnsaved.set(true); }
  }
  #set<K extends keyof Prefs>(key: K, v: Prefs[K]) { this.#p[key].set(v); this.#save(key); }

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

  cycleTheme() { this.theme = this.theme === 'dark' ? 'light' : this.theme === 'light' ? 'system' : 'dark'; }

  #save<K extends keyof Prefs>(key: K) {
    this.#dirty.add(key);
    const out = { ...(stored() ?? this.#rest) } as Record<keyof Prefs, unknown>;
    for (const k of this.#dirty) out[k] = this.#p[k].peek();
    this.#rest = out as Prefs;
    try {
      localStorage.setItem(KEY, JSON.stringify(out));
      localStorage.setItem('folo.theme', this.#rest.theme);
      this.#dirty.clear();
    } catch { /* storage unavailable */ }
  }
}

export const prefs = new PrefsStore();
