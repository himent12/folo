// Colour themes (design/THEMES.md): built-ins from tokens.ts, custom theme validation (matching contrast.mjs/Desktop), and catalogs.
import { jsonProblem } from '../../../../design/json-scan.mjs';
import { colorVars, themeIdPattern, themeIds, themes as builtins, type Palette, type ThemeId } from './tokens';

export type Mode = 'dark' | 'light';
export interface CustomThemeFile { folo_theme: 1; id: string; name: string; mode: Mode; base?: ThemeId; description?: string; color?: Record<string, unknown> }
export interface Theme { id: string; name: string; mode: Mode; description: string; custom: boolean; base: ThemeId; color: Palette; vars: [string, string][] }
export type ParsedFile = { file: string; ok: true; theme: CustomThemeFile } | { file: string; ok: false; error: string };
export interface ThemeCatalog { readonly dark: readonly Theme[]; readonly light: readonly Theme[]; readonly custom: readonly Theme[]; readonly byId: ReadonlyMap<string, Theme> }
export type ImportResult = { file: string; ok: true; id: string; name: string; replaced: boolean } | { file: string; ok: false; error: string };
type ThemeCheckResult = { ok: true; theme: CustomThemeFile } | { ok: false; error: string };

export const THEME_FORMAT = 1, RESERVED_ID = 'system', THEME_FILE_MAX = 1 << 20;
export const TOO_LARGE = '(file): larger than 1 MB; not a theme', NOT_UTF8 = '(file): not UTF-8 text';

const HEX = /^#(?:[0-9A-Fa-f]{6}|[0-9A-Fa-f]{8})$/, ID = new RegExp(themeIdPattern);
const KEYS = ['folo_theme', 'id', 'name', 'mode', 'base', 'description', 'color'];
const NAME_MAX = 40, DESCRIPTION_MAX = 120;
const utf8 = new TextDecoder('utf-8', { fatal: true, ignoreBOM: true });
const trim = (s: string) => s.replace(/^\p{White_Space}+|\p{White_Space}+$/gu, '');
const cpLen = (s: string) => [...s].length;
const HIDDEN = /[\p{Cc}\p{Zl}\p{Zp}]|(?![\u200C\u200D])\p{Cf}/u;
const VISIBLE = /(?![ᅟᅠㅤﾠ⠀])[\p{L}\p{N}\p{P}\p{S}]/u;
const isObj = (v: unknown): v is Record<string, unknown> => v !== null && typeof v === 'object' && !Array.isArray(v);
const isMeta = (k: string) => k.startsWith('$');
const VAR = new Map(colorVars.map(([path, name]) => [path, name]));
const msgOf = (e: unknown) => (e instanceof Error ? e.message : String(e));

export const defaultThemeId = (mode: Mode): ThemeId => mode;
export const isBuiltinId = (id: string): id is ThemeId => (themeIds as readonly string[]).includes(id);

export function compareCodePoints(a: string, b: string): number {
  const x = a[Symbol.iterator](), y = b[Symbol.iterator]();
  for (;;) {
    const p = x.next(), q = y.next();
    if (p.done || q.done) return (p.done ? 0 : 1) - (q.done ? 0 : 1);
    const d = p.value.codePointAt(0)! - q.value.codePointAt(0)!;
    if (d) return d;
  }
}

export function builtinTheme(id: ThemeId): Theme {
  const t = builtins[id];
  return { id: t.id, name: t.name, mode: t.mode, description: t.description, custom: false, base: t.id, color: t.color, vars: [] };
}

function merge(base: Record<string, unknown>, over: unknown, path: string): Record<string, unknown> {
  if (!isObj(over)) throw new Error(path === 'color' ? 'color: must be an object' : `${path}: must be an object of colour tokens`);
  const out: Record<string, unknown> = { ...base };
  const notColour = (at: string) => new Error(`${at}: not a #RRGGBB or #RRGGBBAA colour`);
  for (const [k, v] of Object.entries(over)) {
    if (isMeta(k)) continue;
    const at = `${path}.${k}`;
    if (!Object.hasOwn(base, k)) throw new Error(`${at}: not a colour token`);
    const b = base[k];
    if (isObj(b)) out[k] = merge(b, v, at);
    else if (Array.isArray(b)) {
      if (!Array.isArray(v) || v.length !== b.length) throw new Error(`${at}: must be a list of ${b.length} colours`);
      v.forEach((x, i) => { if (typeof x !== 'string' || !HEX.test(x)) throw notColour(`${at}.${i}`); });
      out[k] = [...v];
    } else if (typeof b === 'number') {
      if (typeof v !== 'number' || !(v >= 0 && v <= 1)) throw new Error(`${at}: must be a number from 0 to 1`);
      out[k] = v;
    } else {
      if (typeof v !== 'string' || !HEX.test(v)) throw notColour(at);
      out[k] = v;
    }
  }
  return out;
}

const strip = (v: unknown): unknown =>
  Array.isArray(v) ? [...v] : !isObj(v) ? v : Object.fromEntries(Object.entries(v).filter(([k]) => !isMeta(k)).map(([k, x]) => [k, strip(x)]));

function check(raw: unknown, imported: boolean): CustomThemeFile {
  if (!isObj(raw)) throw new Error('(file): must be a JSON object');
  for (const k of Object.keys(raw)) if (!isMeta(k) && !KEYS.includes(k)) throw new Error(`${k}: unknown key`);
  const need = (k: string) => { if (raw[k] === undefined) throw new Error(`${k}: required`); return raw[k]; };
  if (need('folo_theme') !== THEME_FORMAT) throw new Error(`folo_theme: must be ${THEME_FORMAT}`);
  const id = need('id');
  if (typeof id !== 'string' || !ID.test(id)) throw new Error('id: must be 1 to 40 characters of a-z, 0-9 and -, starting with a letter or digit');
  if (isBuiltinId(id)) throw new Error(`id: "${id}" is a built-in theme`);
  if (id === RESERVED_ID) throw new Error(`id: "${RESERVED_ID}" is reserved`);
  const name = need('name'), trimmed = typeof name === 'string' ? trim(name) : '';
  if (!trimmed || cpLen(trimmed) > NAME_MAX) throw new Error(`name: must be 1 to ${NAME_MAX} characters`);
  if (imported && HIDDEN.test(trimmed)) throw new Error('name: must not hold control or invisible characters');
  if (imported && !VISIBLE.test(trimmed)) throw new Error('name: must have a visible character');
  const rawDescription = raw.description, description = typeof rawDescription === 'string' ? trim(rawDescription) : undefined;
  if (rawDescription !== undefined && (description === undefined || cpLen(description) > DESCRIPTION_MAX))
    throw new Error(`description: must be at most ${DESCRIPTION_MAX} characters`);
  const mode = need('mode');
  if (mode !== 'dark' && mode !== 'light') throw new Error('mode: must be "dark" or "light"');
  const base = raw.base;
  if (base !== undefined) {
    if (typeof base !== 'string' || !isBuiltinId(base)) throw new Error('base: not a built-in theme');
    if (builtins[base].mode !== mode) throw new Error(`base: "${base}" is a ${builtins[base].mode} theme, not ${mode}`);
  }
  const color = raw.color;
  if (color !== undefined) merge(builtins[(base as ThemeId | undefined) ?? defaultThemeId(mode)].color as unknown as Record<string, unknown>, color, 'color');
  return {
    folo_theme: 1, id, name: trimmed, mode,
    ...(base !== undefined ? { base: base as ThemeId } : {}),
    ...(description !== undefined ? { description } : {}),
    ...(color !== undefined ? { color: strip(color) as Record<string, unknown> } : {}),
  };
}

export function checkCustomTheme(raw: unknown, imported = false): ThemeCheckResult {
  try { return { ok: true, theme: check(raw, imported) }; }
  catch (e) { return { ok: false, error: (e as Error).message }; }
}

export function parseThemeFile(text: string): ThemeCheckResult {
  const problem = jsonProblem(text);
  if (problem) return { ok: false, error: `(file): not valid JSON (${problem})` };
  try { return checkCustomTheme(JSON.parse(text), true); }
  catch (e) { return { ok: false, error: `(file): not valid JSON (${(e as Error).message})` }; }
}

export function parseThemeBytes(bytes: Uint8Array): ThemeCheckResult {
  const body = bytes[0] === 0xef && bytes[1] === 0xbb && bytes[2] === 0xbf ? bytes.subarray(3) : bytes;
  let text: string;
  try { text = utf8.decode(body); } catch { return { ok: false, error: NOT_UTF8 }; }
  return parseThemeFile(text);
}

export async function readThemeFile(f: File): Promise<ParsedFile> {
  const file = f.name;
  let bytes: Uint8Array;
  try {
    if (f.size > THEME_FILE_MAX) return { file, ok: false, error: TOO_LARGE };
    bytes = new Uint8Array(await f.arrayBuffer());
  } catch (e) { return { file, ok: false, error: `(file): couldn't read (${msgOf(e)})` }; }
  if (bytes.length > THEME_FILE_MAX) return { file, ok: false, error: TOO_LARGE };
  try { return { file, ...parseThemeBytes(bytes) }; }
  catch (e) { return { file, ok: false, error: `(file): couldn't check (${msgOf(e)})` }; }
}

function leaves(color: Record<string, unknown>, prefix = ''): [string, unknown][] {
  const out: [string, unknown][] = [];
  for (const [k, v] of Object.entries(color)) {
    if (isMeta(k)) continue;
    const path = prefix ? `${prefix}.${k}` : k;
    if (Array.isArray(v)) v.forEach((x, i) => out.push([`${path}.${i}`, x]));
    else if (isObj(v)) out.push(...leaves(v, path));
    else out.push([path, v]);
  }
  return out;
}

export const cssVarsOf = (color: Record<string, unknown>): [string, string][] =>
  leaves(color).flatMap(([path, v]): [string, string][] => {
    const name = VAR.get(path);
    return name ? [[name, typeof v === 'number' ? String(v) : String(v).toLowerCase()]] : [];
  });

export function customTheme(file: CustomThemeFile): Theme {
  const base = file.base ?? defaultThemeId(file.mode), over = file.color ?? {};
  return {
    id: file.id, name: file.name, mode: file.mode, description: file.description ?? '', custom: true, base,
    color: merge(builtins[base].color as unknown as Record<string, unknown>, over, 'color') as unknown as Palette,
    vars: cssVarsOf(over),
  };
}

export function resolveTheme(id: string, mode: Mode, customs: readonly CustomThemeFile[]): Theme {
  if (isBuiltinId(id) && builtins[id].mode === mode) return builtinTheme(id);
  const c = customs.find((t) => t.id === id && t.mode === mode);
  return c ? customTheme(c) : builtinTheme(defaultThemeId(mode));
}

export function findTheme(id: string, customs: readonly CustomThemeFile[]): Theme | undefined {
  if (isBuiltinId(id)) return builtinTheme(id);
  const c = customs.find((t) => t.id === id);
  return c ? customTheme(c) : undefined;
}

export const themesFor = (mode: Mode, customs: readonly CustomThemeFile[]): readonly Theme[] => themeCatalog(customs)[mode];

export function themeCatalog(customs: readonly CustomThemeFile[]): ThemeCatalog {
  const byId = new Map<string, Theme>(themeIds.map((id) => [id, builtinTheme(id)]));
  const mine = customs.map((f) => ({ t: customTheme(f), key: f.name.toLowerCase() }))
    .sort((a, b) => compareCodePoints(a.key, b.key) || compareCodePoints(a.t.id, b.t.id));
  for (const { t } of mine) if (!byId.has(t.id)) byId.set(t.id, t);
  const custom = mine.map(({ t }) => t).filter((t) => byId.get(t.id) === t);
  const list = (mode: Mode) => [...themeIds.filter((id) => builtins[id].mode === mode).map((id) => byId.get(id)!), ...custom.filter((t) => t.mode === mode)];
  return { dark: list('dark'), light: list('light'), custom, byId };
}

export function importThemes(installed: readonly CustomThemeFile[], files: readonly ParsedFile[]): { themes: CustomThemeFile[]; accepted: CustomThemeFile[]; results: ImportResult[] } {
  const themes = [...installed], accepted: CustomThemeFile[] = [];
  const results: ImportResult[] = files.map((r) => {
    if (!r.ok) return r;
    accepted.push(r.theme);
    const at = themes.findIndex((t) => t.id === r.theme.id);
    if (at >= 0) themes[at] = r.theme; else themes.push(r.theme);
    return { file: r.file, ok: true, id: r.theme.id, name: r.theme.name, replaced: at >= 0 };
  });
  return { themes, accepted, results };
}

export function readStoredThemes(raw: unknown): CustomThemeFile[] {
  if (!Array.isArray(raw)) return [];
  const out: CustomThemeFile[] = [];
  for (const x of raw) {
    const r = checkCustomTheme(x);
    if (r.ok && !out.some((t) => t.id === r.theme.id)) out.push(r.theme);
  }
  return out;
}
