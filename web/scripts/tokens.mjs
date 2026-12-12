// Resolves built-in themes and generates web/src/lib/design/tokens.{css,ts} + index.html's first-paint `const T = ...;` line.
//   node scripts/tokens.mjs [--check]
import { existsSync, readFileSync, writeFileSync } from 'node:fs';
import { relative, resolve } from 'node:path';
import { isMain, rootFrom } from './entries.mjs';

export const HEX = /^#([0-9A-Fa-f]{6}|[0-9A-Fa-f]{8})$/;
export const THEME_ID = /^[a-z0-9][a-z0-9-]{0,39}$/;
export const MODES = /** @type {const} */ (['dark', 'light']);
export const isMeta = (/** @type {string} */ k) => k.startsWith('$');
const isObj = (/** @type {unknown} */ v) => v !== null && typeof v === 'object' && !Array.isArray(v);
const assertHex = (/** @type {unknown} */ v, /** @type {string} */ where) => {
  if (typeof v !== 'string' || !HEX.test(v)) throw new Error(`${where}: expected #RRGGBB or #RRGGBBAA, got ${JSON.stringify(v)}`);
  return v;
};

/** Maps a colour token path to its CSS custom property (`chart.series.0` -> `--chart-1`, `bg.app` -> `--bg-app`). */
export function cssVar(/** @type {string} */ path) {
  const m = /^chart\.(series|fill|text)\.(\d+)$/.exec(path);
  return m ? `--chart-${m[1] === 'series' ? '' : `${m[1]}-`}${Number(m[2]) + 1}` : `--${path.replace(/[_.]/g, '-')}`;
}

/** Every leaf of a palette in key order, as [token path, value]: arrays by index (`chart.series.0`). @param {Record<string, unknown>} color @returns {[string, string | number][]} */
export function leaves(color, prefix = '') {
  /** @type {[string, string | number][]} */ const out = [];
  for (const [k, v] of Object.entries(color)) {
    if (isMeta(k)) continue;
    const path = prefix ? `${prefix}.${k}` : k;
    if (Array.isArray(v)) v.forEach((x, i) => out.push([`${path}.${i}`, x]));
    else if (isObj(v)) out.push(...leaves(/** @type {Record<string, unknown>} */ (v), path));
    else out.push([path, /** @type {string | number} */ (v)]);
  }
  return out;
}

/** Merges `over` into a copy of `base` key by key (arrays replaced whole), throwing with `where` on any schema mismatch. @param {Record<string, unknown>} base @param {Record<string, unknown>} over @param {string} where @returns {Record<string, unknown>} */
export function mergePalette(base, over, where) {
  /** @type {Record<string, unknown>} */ const out = {};
  for (const [k, v] of Object.entries(base)) if (!isMeta(k)) out[k] = Array.isArray(v) ? [...v] : isObj(v) ? mergePalette(/** @type {any} */ (v), {}, '') : v;
  for (const [k, v] of Object.entries(over)) {
    if (isMeta(k)) continue;
    const path = `${where}.${k}`;
    if (!(k in out)) throw new Error(`${path}: not a colour token`);
    const b = out[k];
    if (isObj(b)) { if (!isObj(v)) throw new Error(`${path}: expected a group of colour tokens`); out[k] = mergePalette(/** @type {any} */ (b), /** @type {any} */ (v), path); }
    else if (Array.isArray(b)) { if (!Array.isArray(v) || v.length !== b.length) throw new Error(`${path}: expected an array of ${b.length} colours`); v.forEach((x, i) => assertHex(x, `${path}[${i}]`)); out[k] = [...v]; }
    else if (typeof b === 'number') { if (typeof v !== 'number' || !(v >= 0 && v <= 1)) throw new Error(`${path}: expected a number from 0 to 1, got ${JSON.stringify(v)}`); out[k] = v; }
    else out[k] = assertHex(v, path);
  }
  return out;
}

/** Resolves built-in themes of `tokens` in listed order, validating ids, modes, names, and overrides. @param {any} tokens @returns {{ id: string, name: string, mode: 'dark' | 'light', description: string, color: Record<string, unknown>, over: Record<string, unknown> }[]} */
export function builtinThemes(tokens) {
  if (!isObj(tokens.themes)) throw new Error('themes: expected an object of themes');
  /** @type {{ id: string, name: string, mode: 'dark' | 'light', description: string, color: Record<string, unknown>, over: Record<string, unknown> }[]} */ const out = [];
  /** @type {Set<string>} */ const seen = new Set();
  const stripMeta = (/** @type {any} */ v) => Array.isArray(v) ? [...v] : isObj(v) ? Object.fromEntries(Object.entries(v).filter(([k]) => !isMeta(k)).map(([k, x]) => [k, stripMeta(x)])) : v;
  for (const [id, th] of Object.entries(tokens.themes)) {
    if (isMeta(id)) continue;
    const where = `themes.${id}`;
    if (!THEME_ID.test(id)) throw new Error(`${where}: an id is 1-40 of a-z, 0-9 and -, starting with a letter or digit`);
    if (id === 'system') throw new Error(`${where}: "system" is reserved (Desktop's --theme system is the mode)`);
    if (!isObj(th)) throw new Error(`${where}: expected an object`);
    const t = /** @type {Record<string, unknown>} */ (th);
    for (const k of Object.keys(t)) if (!isMeta(k) && !['name', 'mode', 'description', 'color'].includes(k)) throw new Error(`${where}.${k}: unknown key`);
    const mode = t.mode;
    if (mode !== 'dark' && mode !== 'light') throw new Error(`${where}.mode: expected "dark" or "light", got ${JSON.stringify(mode)}`);
    if (typeof t.name !== 'string' || !t.name.trim()) throw new Error(`${where}.name: expected a name`);
    if (t.description !== undefined && typeof t.description !== 'string') throw new Error(`${where}.description: expected a string`);
    const over = t.color ?? {};
    if (!isObj(over)) throw new Error(`${where}.color: expected an object`);
    const first = !seen.has(mode);
    seen.add(mode);
    if (first && id !== mode) throw new Error(`${where}: the first ${mode} theme must be "${mode}", the mode's default`);
    if (first && leaves(/** @type {any} */ (over)).length) throw new Error(`${where}.color: the default ${mode} theme has no overrides`);
    const base = tokens.color?.[mode];
    if (!isObj(base)) throw new Error(`color.${mode}: missing`);
    out.push({ id, name: t.name.trim(), mode, description: typeof t.description === 'string' ? t.description : '', color: mergePalette(base, /** @type {any} */ (over), `${where}.color`), over: stripMeta(over) });
  }
  for (const m of MODES) if (!seen.has(m)) throw new Error(`themes: no ${m} theme`);
  return out;
}

if (isMain(import.meta.url)) {
  const root = rootFrom(import.meta.url), designDir = resolve(root, '..', 'design'), outDir = resolve(root, 'src', 'lib', 'design');
  const t = JSON.parse(readFileSync(resolve(designDir, 'tokens.json'), 'utf8')), themes = builtinThemes(t);
  const kebab = (/** @type {string} */ s) => String(s).replace(/[_.]/g, '-'), px = (/** @type {number} */ n) => (n === 0 ? '0' : `${n}px`);
  const hex = (/** @type {unknown} */ v, /** @type {string} */ w) => assertHex(v, w).toUpperCase(), css = (/** @type {unknown} */ v, /** @type {string} */ w) => hex(v, w).toLowerCase();
  const shadow = (/** @type {any[]} */ ls, /** @type {string} */ w) => ls.map((l) => `${px(l.x)} ${px(l.y)} ${px(l.blur)} ${px(l.spread)} ${css(l.color, w)}`).join(', ');
  const colorVars = (/** @type {Record<string, unknown>} */ c, /** @type {string} */ w) => leaves(c).map(([p, v]) => [cssVar(p), typeof v === 'number' ? String(v) : css(v, `${w}.${p}`)]);
  const wrap = (/** @type {string[]} */ items, sep = '  ', max = 140) => {
    /** @type {string[]} */ const lines = [];
    let cur = '';
    for (const it of items) {
      if (cur && cur.length + sep.length + it.length > max) (lines.push(`  ${cur}`), (cur = it));
      else cur = cur ? `${cur}${sep}${it}` : it;
    }
    if (cur) lines.push(`  ${cur}`);
    return lines.join('\n');
  };
  const block = (/** @type {string} */ sel, /** @type {string[][]} */ vars) => `${sel} {\n${wrap(vars.map(([k, v]) => `${k}: ${v};`))}\n}\n`;

  const themeVars = (/** @type {'dark' | 'light'} */ name) => {
    const out = colorVars(t.color[name], `color.${name}`), area = t.color[name].chart?.area_opacity;
    if (typeof area !== 'number' || !(area > 0)) throw new Error(`color.${name}.chart.area_opacity: expected a number above 0`);
    out.push(['--chart-area-opacity-default', String(area)]);
    for (const [k, ls] of Object.entries(t.shadow[name])) if (!isMeta(k)) out.push([`--shadow-${k}`, shadow(ls, `shadow.${name}.${k}`)]);
    return out;
  };

  const staticVars = () => {
    const fam = (/** @type {{ family: string, fallback: string[] }} */ f) => [`"${f.family}"`, ...f.fallback.map((x) => (/\s/.test(x) ? `"${x}"` : x))].join(', ');
    const out = [['--font-sans', fam(t.font.sans)], ['--font-mono', fam(t.font.mono)]];
    const push = (/** @type {Record<string, any>} */ o, /** @type {(k: string, v: any) => string[]} */ fn) => { for (const [k, v] of Object.entries(o)) if (!isMeta(k)) out.push(fn(k, v)); };
    push(t.font.weight, (k, v) => [`--weight-${k}`, String(v)]);
    for (const [k, s] of Object.entries(t.type)) if (!isMeta(k)) out.push([`--type-${k}-size`, px(s.size)], [`--type-${k}-line`, px(s.line)], [`--type-${k}-tracking`, s.tracking === 0 ? '0' : `${s.tracking}em`], [`--type-${k}-weight`, String(s.weight)]);
    push(t.space, (k, v) => [`--space-${kebab(k)}`, px(v)]);
    push(t.radius, (k, v) => [`--radius-${k}`, px(v)]);
    for (const [k, v] of Object.entries(t.size)) if (!isMeta(k)) {
      if (typeof v === 'object') push(v, (k2, v2) => [`--${kebab(k)}-${k2}`, px(v2)]);
      else out.push([`--size-${kebab(k)}`, px(v)]);
    }
    push(t.motion.duration, (k, v) => [`--dur-${k}`, `${v}ms`]);
    push(t.motion.easing, (k, v) => [`--ease-${k}`, `cubic-bezier(${v.join(', ')})`]);
    push(t.z, (k, v) => [`--z-${k}`, String(v)]);
    t.classes.palette.forEach((/** @type {string} */ c, /** @type {number} */ i) => out.push([`--class-${i}`, css(c, `classes.palette[${i}]`)]));
    out.push(['--class-chip-text', css(t.classes.chip_text, 'classes.chip_text')], ['--class-halo', css(t.classes.halo, 'classes.halo')], ['--class-fill-opacity', String(t.classes.fill_opacity)]);
    return out;
  };

  const fontFaces = () => {
    const rel = relative(outDir, designDir).replace(/\\/g, '/');
    return [t.font.sans, t.font.mono].flatMap((f) => f.weights.map((/** @type {number} */ w) => {
      const file = f.files[String(w)];
      if (!file) throw new Error(`font ${f.family}: no file for weight ${w}`);
      if (!existsSync(resolve(designDir, `${file}.woff2`))) throw new Error(`missing ${file}.woff2`);
      return `@font-face { font-family: "${f.family}"; font-style: normal; font-weight: ${w}; font-display: swap; src: url("${rel}/${file}.woff2") format("woff2"); }\n`;
    })).join('');
  };

  const buildCss = () => [
    '/* Generated by web/scripts/tokens.mjs from design/tokens.json. Do not edit by hand. */\n',
    fontFaces(), block(':root', staticVars()),
    block(':root,\n:root[data-theme="dark"]', [['color-scheme', 'dark'], ...themeVars('dark')]),
    block(':root[data-theme="light"]', [['color-scheme', 'light'], ...themeVars('light')]),
    ...themes.filter((th) => th.id !== th.mode).map((th) => block(`:root[data-theme-id="${th.id}"]`, colorVars(th.color, `themes.${th.id}.color`))),
    `@media (prefers-reduced-motion: reduce) { :root { ${Object.keys(t.motion.duration).map((k) => `--dur-${k}: 0ms;`).join(' ')} } }\n`,
  ].join('\n');

  const paletteType = (/** @type {Record<string, unknown>} */ c) =>
    Object.entries(c).filter(([k]) => !isMeta(k)).map(([k, v]) =>
      Array.isArray(v) ? `readonly ${k}: readonly string[];`
        : isObj(v) ? `readonly ${k}: { ${paletteType(/** @type {Record<string, unknown>} */ (v))} };`
          : `readonly ${k}: ${typeof v === 'number' ? 'number' : 'string'};`).join(' ');

  const buildTs = () => {
    const bp = t.breakpoint, tiers = Object.entries(bp).filter(([k]) => !isMeta(k));
    if (tiers.map(([k]) => k).join() !== 'tablet,laptop,desktop' || !tiers.every(([, v], i) => i === 0 || v > tiers[i - 1][1]))
      throw new Error('breakpoint: expected ascending tablet, laptop, desktop');
    const data = {
      classPalette: t.classes.palette.map((/** @type {string} */ c) => hex(c, 'palette')), classChipText: hex(t.classes.chip_text, 'chip_text'),
      classHalo: hex(t.classes.halo, 'halo'), classFillOpacity: t.classes.fill_opacity,
      duration: t.motion.duration, easing: t.motion.easing,
      size: Object.fromEntries(Object.entries(t.size).filter(([k]) => !isMeta(k))), breakpoint: Object.fromEntries(tiers),
      media: {
        phone: `(max-width: ${bp.tablet - 1}px)`, tabletUp: `(min-width: ${bp.tablet}px)`,
        upToLaptop: `(max-width: ${bp.laptop - 1}px)`, laptopUp: `(min-width: ${bp.laptop}px)`,
        upToDesktop: `(max-width: ${bp.desktop - 1}px)`, desktop: `(min-width: ${bp.desktop}px)`,
      },
    };
    const body = Object.entries(data).map(([k, v]) => `export const ${k} = ${JSON.stringify(v)} as const;`).join('\n');
    const pFields = Object.entries(t.color.dark).filter(([k]) => !isMeta(k)).map(([k, v]) =>
      `  ${Array.isArray(v) ? `readonly ${k}: readonly string[];` : isObj(v) ? `readonly ${k}: { ${paletteType(/** @type {Record<string, unknown>} */ (v))} };` : `readonly ${k}: ${typeof v === 'number' ? 'number' : 'string'};`}`).join('\n');
    const entries = themes.map((th) => {
      const col = th.id === th.mode ? `BASE.${th.mode}` : `ov(BASE.${th.mode}, ${JSON.stringify(th.over)})`;
      return `  ${JSON.stringify(th.id)}: { id: ${JSON.stringify(th.id)}, name: ${JSON.stringify(th.name)}, mode: ${JSON.stringify(th.mode)}, description: ${JSON.stringify(th.description)}, color: ${col} },`;
    }).join('\n');
    const vars = wrap(leaves(t.color.dark).map(([p]) => `[${JSON.stringify(p)}, ${JSON.stringify(cssVar(p))}],`), ' ');
    return `// Generated by web/scripts/tokens.mjs from design/tokens.json. Do not edit by hand.\n\n${body}\n
/** Colour for detection class \`i\` (wraps around the 16-colour palette). */
export const classColor = (i: number): string => classPalette[((i % classPalette.length) + classPalette.length) % classPalette.length] ?? classPalette[0];

/** A theme's colours: the shape of \`color.dark\` in tokens.json (design/THEMES.md). */
export interface Palette {\n${pFields}\n}

/** The built-in themes' ids, in the order Settings and the palette list them; the first of each mode is its default. */
export const themeIds = ${JSON.stringify(themes.map((th) => th.id))} as const;
export type ThemeId = (typeof themeIds)[number];
/** A theme id's pattern (design/THEMES.md, \`id\`), as a RegExp source: index.html's first-paint script has the same. */
export const themeIdPattern = ${JSON.stringify(THEME_ID.source)} as const;
export interface BuiltinTheme { readonly id: ThemeId; readonly name: string; readonly mode: 'dark' | 'light'; readonly description: string; readonly color: Palette }

const BASE: Record<'dark' | 'light', Palette> = {
  dark: ${JSON.stringify(themes.find((th) => th.id === 'dark')?.color)},
  light: ${JSON.stringify(themes.find((th) => th.id === 'light')?.color)},
};
const ov = (b: unknown, o: Record<string, unknown>): Palette => Object.fromEntries(
  Object.entries(b as Record<string, unknown>).map(([k, v]) => [k, o[k] === undefined ? v : v && typeof v === 'object' && !Array.isArray(v) ? ov(v, o[k] as Record<string, unknown>) : o[k]]),
) as unknown as Palette;

/** Every built-in theme, resolved. */
export const themes: Readonly<Record<ThemeId, BuiltinTheme>> = {\n${entries}\n};

/** Every colour token path (arrays by index) and its CSS custom property, in tokens.css's order. */
export const colorVars: readonly (readonly [string, string])[] = [\n${vars}\n];\n`;
  };

  const buildIndex = () => {
    /** @type {string[]} */ const number = [];
    /** @returns {Record<string, unknown>} */
    const shape = (/** @type {Record<string, unknown>} */ c, /** @type {string} */ pre) =>
      Object.fromEntries(Object.entries(c).filter(([k]) => !isMeta(k)).map(([k, v]) => {
        const path = pre ? `${pre}.${k}` : k;
        if (Array.isArray(v)) return [k, v.map((_, i) => cssVar(`${path}.${i}`))];
        if (isObj(v)) return [k, shape(/** @type {Record<string, unknown>} */ (v), path)];
        if (typeof v === 'number') number.push(cssVar(path));
        return [k, cssVar(path)];
      }));
    const ids = (/** @type {string} */ mode) => themes.filter((th) => th.mode === mode).map((th) => th.id);
    const data = { dark: ids('dark'), light: ids('light'), id: THEME_ID.source, color: shape(t.color.dark, ''), number };
    const html = readFileSync(resolve(root, 'index.html'), 'utf8');
    const line = /(<script id="first-paint">[\s\S]*?\n[ \t]*const T = )[^\n]*;\n/;
    if (!line.test(html)) throw new Error('index.html: the first-paint script has no `const T = ...;` line');
    return html.replace(line, (_, head) => `${head}${JSON.stringify(data)};\n`);
  };

  const files = [[resolve(outDir, 'tokens.css'), buildCss()], [resolve(outDir, 'tokens.ts'), buildTs()], [resolve(root, 'index.html'), buildIndex()]];
  if (process.argv.includes('--check')) {
    const stale = files.filter(([p, s]) => !existsSync(p) || readFileSync(p, 'utf8') !== s);
    if (stale.length) (console.error(`stale generated tokens: ${stale.map(([p]) => relative(root, p)).join(', ')}; run npm run tokens`), process.exit(1));
    console.log('tokens up to date');
  } else {
    for (const [p, s] of files) writeFileSync(p, s);
    console.log(`wrote ${files.map(([p]) => relative(root, p)).join(', ')}`);
  }
}
