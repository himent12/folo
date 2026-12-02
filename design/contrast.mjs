// Colour & custom-theme checks for design/tokens.json (WCAG 2 contrast, CVD OKLab separation, elevation).
//   node design/contrast.mjs [--all] | --theme <file> [--all]
import { closeSync, existsSync, fstatSync, openSync, readdirSync, readFileSync, readSync, realpathSync } from 'node:fs';
import { resolve as resolvePath } from 'node:path';
import { fileURLToPath } from 'node:url';
import { jsonProblem } from './json-scan.mjs';

const tokens = JSON.parse(readFileSync(new URL('./tokens.json', import.meta.url), 'utf8'));
const TEXT = 4.5, MARK = 3, HC_TEXT = 7, HC_MARK = 4.5, SEPARATION = 7;
const SURFACES = ['bg.app', 'bg.panel', 'bg.raised', 'bg.overlay', 'bg.inset'];
const STATUS = ['success', 'warning', 'danger', 'info'];
const MODES = ['dark', 'light'];
const HEADER = ['folo_theme', 'id', 'name', 'mode', 'base', 'description', 'color'];
const COLOUR = /^#[0-9a-fA-F]{6}([0-9a-fA-F]{2})?$/;
const HIDDEN = /[\p{Cc}\p{Zl}\p{Zp}]|(?![\u200C\u200D])\p{Cf}/u;
const VISIBLE = /(?![\u115F\u1160\u3164\uFFA0\u2800])[\p{L}\p{N}\p{P}\p{S}]/u;

const isComment = (k) => k.startsWith('$');
const isObject = (v) => v !== null && typeof v === 'object' && !Array.isArray(v);
const trim = (s) => s.replace(/^\p{White_Space}+|\p{White_Space}+$/gu, '');
const cpLen = (s) => [...s].length;

function merge(base, over) {
  const out = structuredClone(base);
  for (const [k, v] of Object.entries(over ?? {})) {
    if (!isComment(k)) out[k] = isObject(v) && isObject(out[k]) ? merge(out[k], v) : structuredClone(v);
  }
  return out;
}

export const builtIns = Object.entries(tokens.themes).filter(([id]) => !isComment(id)).map(([id, t]) => ({ id, ...t }));
const builtInById = new Map(builtIns.map((t) => [t.id, t]));

export function builtInPalette(id) {
  const t = builtInById.get(id);
  if (!t) throw new Error(`no built-in theme ${id}`);
  return merge(tokens.color[t.mode], t.color);
}

function validateColor(color, base, path) {
  if (!isObject(color)) return `${path}: must be an object`;
  for (const [k, v] of Object.entries(color)) {
    if (isComment(k)) continue;
    const p = `${path}.${k}`;
    if (!Object.hasOwn(base, k)) return `${p}: not a colour token`;
    const shape = base[k];
    if (isObject(shape)) {
      if (!isObject(v)) return `${p}: must be an object of colour tokens`;
      const e = validateColor(v, shape, p);
      if (e) return e;
    } else if (Array.isArray(shape)) {
      if (!Array.isArray(v) || v.length !== shape.length) return `${p}: must be a list of ${shape.length} colours`;
      const bad = v.findIndex((c) => typeof c !== 'string' || !COLOUR.test(c));
      if (bad >= 0) return `${p}.${bad}: not a #RRGGBB or #RRGGBBAA colour`;
    } else if (typeof shape === 'number') {
      if (typeof v !== 'number' || !Number.isFinite(v) || v < 0 || v > 1) return `${p}: must be a number from 0 to 1`;
    } else if (typeof v !== 'string' || !COLOUR.test(v)) return `${p}: not a #RRGGBB or #RRGGBBAA colour`;
  }
  return null;
}

export function validateTheme(json) {
  const fail = (error) => ({ error });
  if (!isObject(json)) return fail('(file): must be a JSON object');
  for (const k of Object.keys(json)) if (!isComment(k) && !HEADER.includes(k)) return fail(`${k}: unknown key`);
  if (!('folo_theme' in json)) return fail('folo_theme: required');
  if (json.folo_theme !== 1) return fail('folo_theme: must be 1');
  if (!('id' in json)) return fail('id: required');
  if (typeof json.id !== 'string' || !/^[a-z0-9][a-z0-9-]{0,39}$/.test(json.id)) {
    return fail('id: must be 1 to 40 characters of a-z, 0-9 and -, starting with a letter or digit');
  }
  if (builtInById.has(json.id)) return fail(`id: "${json.id}" is a built-in theme`);
  if (json.id === 'system') return fail('id: "system" is reserved');
  if (!('name' in json)) return fail('name: required');
  const name = typeof json.name === 'string' ? trim(json.name) : '';
  if (cpLen(name) < 1 || cpLen(name) > 40) return fail('name: must be 1 to 40 characters');
  if (HIDDEN.test(name)) return fail('name: must not hold control or invisible characters');
  if (!VISIBLE.test(name)) return fail('name: must have a visible character');
  const description = typeof json.description === 'string' ? trim(json.description) : undefined;
  if ('description' in json && (description === undefined || cpLen(description) > 120)) return fail('description: must be at most 120 characters');
  if (!('mode' in json)) return fail('mode: required');
  if (!MODES.includes(json.mode)) return fail('mode: must be "dark" or "light"');
  let base = json.mode;
  if ('base' in json) {
    const b = typeof json.base === 'string' ? builtInById.get(json.base) : undefined;
    if (!b) return fail('base: not a built-in theme');
    if (b.mode !== json.mode) return fail(`base: "${json.base}" is a ${b.mode} theme, not ${json.mode}`);
    base = b.id;
  }
  const basePalette = builtInPalette(base);
  if ('color' in json) {
    const e = validateColor(json.color, basePalette, 'color');
    if (e) return fail(e);
  }
  return { theme: { id: json.id, name, mode: json.mode, base, description, palette: merge(basePalette, json.color) } };
}

// Colour maths (WCAG 2 luminance/contrast and Machado 2009 CVD in linear RGB -> OKLab).
const hex = (h) => {
  const m = /^#([0-9a-f]{6})([0-9a-f]{2})?$/i.exec(h);
  if (!m) throw new Error(`not a #RRGGBB(AA) colour: ${h}`);
  const n = parseInt(m[1], 16);
  return { r: (n >> 16) & 255, g: (n >> 8) & 255, b: n & 255, a: m[2] ? parseInt(m[2], 16) / 255 : 1 };
};
const rgb = (c) => (typeof c === 'string' ? hex(c) : c);
const over = (top, under) => {
  const t = rgb(top), u = rgb(under), mix = (k) => t[k] * t.a + u[k] * (1 - t.a);
  return { r: mix('r'), g: mix('g'), b: mix('b'), a: 1 };
};
const toLinear = (c) => {
  const { r, g, b } = rgb(c);
  return [r, g, b].map((v) => ((v /= 255) <= 0.04045 ? v / 12.92 : ((v + 0.055) / 1.055) ** 2.4));
};
const luminance = (c) => { const [r, g, b] = toLinear(c); return 0.2126 * r + 0.7152 * g + 0.0722 * b; };
export const contrast = (a, b) => {
  const [hi, lo] = [luminance(a), luminance(b)].sort((x, y) => y - x);
  return (hi + 0.05) / (lo + 0.05);
};

const CVD = {
  normal: null,
  protan: [[0.152286, 1.052583, -0.204868], [0.114503, 0.786281, 0.099216], [-0.003882, -0.048116, 1.051998]],
  deutan: [[0.367322, 0.860646, -0.227968], [0.280085, 0.672501, 0.047413], [-0.01182, 0.04294, 0.968881]],
  tritan: [[1.255528, -0.076749, -0.178779], [-0.078411, 0.930809, 0.147602], [0.004733, 0.691367, 0.3039]],
};
const oklab = ([r, g, b]) => {
  const l = Math.cbrt(0.4122214708 * r + 0.5363325363 * g + 0.0514459929 * b);
  const m = Math.cbrt(0.2119034982 * r + 0.6806995451 * g + 0.1073969566 * b);
  const s = Math.cbrt(0.0883024619 * r + 0.2817188376 * g + 0.6299787005 * b);
  return [0.2104542553 * l + 0.793617785 * m - 0.0040720468 * s, 1.9779984951 * l - 2.428592205 * m + 0.4505937099 * s, 0.0259040371 * l + 0.7827717662 * m - 0.808675766 * s];
};
const seen = (h, mat) => {
  const c = toLinear(h);
  return mat ? mat.map((row) => Math.min(1, Math.max(0, row[0] * c[0] + row[1] * c[1] + row[2] * c[2]))) : c;
};
const distance = (a, b, mat) => 100 * Math.hypot(...oklab(seen(a, mat)).map((v, i) => v - oklab(seen(b, mat))[i]));

function rules(palette, hc) {
  const tinted = (tint, surfaces = SURFACES) => surfaces.map((s) => [tint, s]);
  const ROWS = [['bg.hover', 'bg.panel'], ['bg.selected', 'bg.panel']];
  const onTint = (tint, surfaces) => [...SURFACES, ...ROWS, ...tinted(tint, surfaces), ...ROWS.map((r) => [tint, ...r])];
  return [
    ...['text.primary', 'text.secondary', 'text.tertiary'].map((fg) => ({ fg, on: SURFACES, kind: 'text' })),
    { fg: 'accent.text', on: onTint('accent.muted', SURFACES.filter((s) => s !== 'bg.inset')), kind: 'text' },
    { fg: 'accent.on', on: ['accent.solid', 'accent.solid_hover'], kind: 'text' },
    { fg: 'accent.on', on: ['accent.line'], kind: hc ? 'mark' : 'text', min: hc ? MARK : undefined },
    ...['accent.line', 'focus', 'line.control'].map((fg) => ({ fg, on: SURFACES, kind: 'mark' })),
    ...(hc ? [{ fg: 'line.default', on: ['bg.app'], kind: 'mark', min: MARK }] : []),
    ...STATUS.map((s) => ({ fg: `${s}.text`, on: onTint(`${s}.muted`), kind: 'text' })),
    ...STATUS.map((s) => ({ fg: `${s}.solid`, on: SURFACES, kind: 'mark' })),
    { fg: 'text.inverse', on: ['danger.fill', 'danger.fill_hover'], kind: 'text' },
    { fg: 'text.secondary', on: tinted('bg.active'), kind: 'text' },
    { fg: 'chart.label', on: ['bg.panel', 'bg.inset'], kind: 'text' },
    ...palette.chart.series.map((_, i) => ({ fg: `chart.series.${i}`, on: ['bg.panel', 'bg.inset'], kind: 'mark' })),
    { fg: 'chart.context', on: ['bg.panel'], kind: 'mark' },
    ...palette.chart.text.map((_, i) => ({ fg: `chart.text.${i}`, on: SURFACES, kind: 'text' })),
  ].map((r) => ({ ...r, min: r.min ?? (r.kind === 'text' ? (hc ? HC_TEXT : TEXT) : hc ? HC_MARK : MARK) }));
}

const SETS = [
  ...[0, 1, 2, 3, 4].map((i) => ({ what: `chart.series ${i} / ${i + 1}`, paths: [`chart.series.${i}`, `chart.series.${i + 1}`] })),
  { what: 'loss box / cls / dfl', paths: ['chart.series.1', 'chart.series.4', 'chart.series.3'] },
];
const ELEVATION = {
  dark: [['bg.inset', 'bg.app', true], ['bg.app', 'bg.panel', true], ['bg.panel', 'bg.raised', false], ['bg.raised', 'bg.overlay', false]],
  light: [['bg.inset', 'bg.app', true], ['bg.app', 'bg.raised', false], ['bg.raised', 'bg.panel', false], ['bg.raised', 'bg.overlay', false], ['bg.overlay', 'bg.panel', false]],
};

function get(palette, path) {
  const v = path.split('.').reduce((acc, k) => acc?.[k], palette);
  if (typeof v !== 'string') throw new Error(`no colour at color.${path}`);
  return v;
}

export function checkTheme({ mode, palette, highContrast }) {
  const failures = [], passes = [];
  let checked = 0;
  const record = (ok, line) => { checked++; (ok ? passes : failures).push(line); };
  for (const { fg, on, min } of rules(palette, highContrast)) {
    for (const bg of on) {
      const layers = Array.isArray(bg) ? bg : [bg];
      const ground = layers.reduceRight((under, top) => (under ? over(get(palette, top), under) : get(palette, top)), null);
      const ink = get(palette, fg);
      const ratio = contrast(hex(ink).a < 1 ? over(ink, ground) : ink, ground);
      record(ratio >= min, `${fg.padEnd(18)} on ${layers.join(' over ').padEnd(30)} ${ratio.toFixed(2).padStart(5)} (min ${min})`);
    }
  }
  for (const [lo, hi, strict] of ELEVATION[mode]) {
    const [a, b] = [luminance(get(palette, lo)), luminance(get(palette, hi))];
    record(strict ? a < b : a <= b, `elevation: ${lo} ${get(palette, lo)} ${strict ? '<' : '<='} ${hi} ${get(palette, hi)} in lightness`);
  }
  for (const { what, paths } of SETS) {
    for (let i = 0; i < paths.length; i++) {
      for (let j = i + 1; j < paths.length; j++) {
        for (const [vision, mat] of Object.entries(CVD)) {
          const d = distance(get(palette, paths[i]), get(palette, paths[j]), mat);
          record(d >= SEPARATION, `${what}: ${paths[i]} vs ${paths[j]} (${vision})`.padEnd(72) + `ΔE ${d.toFixed(1).padStart(5)} (min ${SEPARATION})`);
        }
      }
    }
  }
  return { checked, failures, passes };
}

const isHighContrast = (id) => id.startsWith('contrast-');

// File reading & CLI.
export const THEME_FILE_MAX = 1 << 20;
const TOO_LARGE = '(file): larger than 1 MB; not a theme';
const utf8 = new TextDecoder('utf-8', { fatal: true, ignoreBOM: true });

export function parseThemeText(text) {
  const problem = jsonProblem(text);
  if (problem) return { error: `(file): not valid JSON (${problem})` };
  try { return validateTheme(JSON.parse(text)); }
  catch (e) { return { error: `(file): not valid JSON (${e.message})` }; }
}

export function parseThemeBytes(bytes) {
  const body = bytes[0] === 0xef && bytes[1] === 0xbb && bytes[2] === 0xbf ? bytes.subarray(3) : bytes;
  let text;
  try { text = utf8.decode(body); } catch { return { error: '(file): not UTF-8 text' }; }
  return parseThemeText(text);
}

export function readAtMost(fd, max) {
  const buf = Buffer.alloc(max);
  let got = 0;
  while (got < max) {
    const n = readSync(fd, buf, got, max - got, null);
    if (n === 0) break;
    got += n;
  }
  return buf.subarray(0, got);
}

export function readThemeFile(file) {
  let bytes, fd;
  try {
    fd = openSync(file, 'r');
    if (fstatSync(fd).size > THEME_FILE_MAX) return { error: TOO_LARGE };
    bytes = readAtMost(fd, THEME_FILE_MAX + 1);
  } catch (e) {
    return { error: `(file): ${e.code === 'ENOENT' ? 'not found' : `couldn't read (${e.message})`}` };
  } finally {
    if (fd !== undefined) closeSync(fd);
  }
  if (bytes.length > THEME_FILE_MAX) return { error: TOO_LARGE };
  try { return parseThemeBytes(bytes); }
  catch (e) { return { error: `(file): couldn't check (${e instanceof Error ? e.message : String(e)})` }; }
}

export const caseBytes = (c) => (c.hex !== undefined ? Buffer.from(c.hex, 'hex') : c.text !== undefined ? Buffer.from(c.text, 'utf8') : undefined);
export const validateCase = (c) => { const bytes = caseBytes(c); return bytes ? parseThemeBytes(bytes) : validateTheme(c.theme); };
export const sameError = (got, want) => got === want || (want === '(file): not valid JSON' && typeof got === 'string' && got.startsWith(`${want} (`));

function main(argv) {
  const all = argv.includes('--all'), at = argv.indexOf('--theme');
  const targets = [];
  let invalid = 0, replayed = 0;
  if (at >= 0) {
    const file = argv[at + 1];
    if (!file) { console.error('contrast: --theme needs a file'); return 2; }
    const { error, theme } = readThemeFile(resolvePath(file));
    if (error) { console.error(`contrast: ${file}: ${error}`); return 1; }
    targets.push({ label: `${theme.id} (${file}, ${theme.mode} on ${theme.base})`, ...theme, highContrast: isHighContrast(theme.base) });
  } else {
    for (const t of builtIns) {
      const e = MODES.includes(t.mode) ? validateColor(t.color, tokens.color[t.mode], `themes.${t.id}.color`) : `themes.${t.id}.mode: must be "dark" or "light"`;
      if (e) { console.error(`contrast: tokens.json: ${e}`); invalid++; continue; }
      targets.push({ label: `${t.id} (${t.mode})`, id: t.id, mode: t.mode, palette: builtInPalette(t.id), highContrast: isHighContrast(t.id) });
    }
    const cases = JSON.parse(readFileSync(new URL('./theme-cases.json', import.meta.url), 'utf8'));
    replayed = cases.invalid.length + cases.valid.length;
    for (const c of cases.invalid) {
      const got = validateCase(c).error;
      if (!sameError(got, c.error)) { console.error(`contrast: theme-cases.json, invalid "${c.what}": expected ${JSON.stringify(c.error)}, got ${JSON.stringify(got)}`); invalid++; }
    }
    for (const c of cases.valid) {
      const got = validateCase(c).error;
      if (got) { console.error(`contrast: theme-cases.json, valid "${c.what}": refused with ${JSON.stringify(got)}`); invalid++; }
    }
    const dir = fileURLToPath(new URL('./themes/', import.meta.url));
    for (const f of existsSync(dir) ? readdirSync(dir).filter((x) => x.endsWith('.json')).sort() : []) {
      const { error, theme } = readThemeFile(resolvePath(dir, f));
      if (error) { console.error(`contrast: design/themes/${f}: ${error}`); invalid++; continue; }
      targets.push({ label: `${theme.id} (themes/${f}, ${theme.mode} on ${theme.base})`, ...theme, highContrast: isHighContrast(theme.base) });
    }
  }

  let checked = 0, failed = 0;
  for (const t of targets) {
    const r = checkTheme(t);
    checked += r.checked;
    failed += r.failures.length;
    const floors = t.highContrast ? `text ${HC_TEXT}:1, marks ${HC_MARK}:1` : `text ${TEXT}:1, marks ${MARK}:1`;
    if (r.failures.length) {
      console.error(`FAIL ${t.label}: ${r.failures.length} of ${r.checked} checks below the minimum (${floors})`);
      for (const f of r.failures) console.error(`       ${f}`);
    } else console.log(`ok   ${t.label}: ${r.checked} checks (${floors}, CVD ΔE ${SEPARATION})`);
    if (all) for (const p of r.passes) console.log(`       ${p}`);
  }
  if (failed || invalid) {
    const parts = [failed && `${failed} of ${checked} checks below the minimum`, invalid && `${invalid} invalid theme${invalid > 1 ? 's' : ''} or format case${invalid > 1 ? 's' : ''}`];
    console.error(`contrast: ${parts.filter(Boolean).join(', ')} (design/README.md, Colour; design/THEMES.md)`);
    return 1;
  }
  console.log(`contrast: all ${checked} colour checks pass in ${targets.length} theme${targets.length > 1 ? 's' : ''}${replayed ? `; the ${replayed} format cases of theme-cases.json hold` : ''}`);
  return 0;
}

const canonical = (p) => { try { return realpathSync(p).replace(/^\\\\\?\\/, ''); } catch { return resolvePath(p).replace(/^\\\\\?\\/, ''); } };
if (process.argv[1] && canonical(process.argv[1]) === canonical(fileURLToPath(import.meta.url))) process.exitCode = main(process.argv.slice(2));
