// fw Vite plugin: compiles `.tsx` JSX, scopes `css\`...\`` as virtual `.fw.css` modules, and serves `$icons/<name>`.
import { existsSync, readFileSync as read, realpathSync } from 'node:fs';
import { basename, isAbsolute, relative, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import type { Plugin } from 'vite';
import { scopeCss } from './css.ts';
import { transformJsx } from './jsx.ts';

export { scopeCss, specificity } from './css.ts';
export { transformJsx } from './jsx.ts';

/** Prefix of every scope class (`fw-1x2y3z`). */
export const SCOPE_PREFIX = 'fw-';
const CSS_QUERY = '.fw.css', ICON = '\0fw-icon:';
const realCache = new Map<string, string | null>();
const realCase = (file: string): string | null => {
  if (!realCache.has(file)) { try { realCache.set(file, basename(realpathSync.native(file))); } catch { realCache.set(file, null); } }
  return realCache.get(file)!;
};

/** Stable FNV-1a scope class of `file` relative to `root`. */
export function scopeClass(file: string, root: string): string {
  const rel = relative(root, file).replace(/\\/g, '/');
  let h = 0x811c9dc5;
  for (let i = 0; i < rel.length; i++) h = Math.imul(h ^ rel.charCodeAt(i), 0x01000193);
  return SCOPE_PREFIX + (h >>> 0).toString(36);
}

export interface FwOptions { include?: (id: string) => boolean }

export function fw(options: FwOptions = {}): Plugin {
  let root = process.cwd(), icons: Record<string, unknown> | undefined;
  const css = new Map<string, string>();
  const include = options.include ?? ((id: string) => id.endsWith('.tsx') && !id.includes('/node_modules/'));
  const cssFile = (id: string) => { const f = id.slice(0, -CSS_QUERY.length); return isAbsolute(f) && existsSync(f) ? f : resolve(root, '.' + f).split('\\').join('/'); };
  const compile = (code: string, file: string) => {
    const scope = scopeClass(file, root), out = transformJsx(code, file, { scope });
    if (out.css !== undefined) css.set(file, scopeCss(out.css, scope)); else css.delete(file);
    return out;
  };

  return {
    name: 'fw', enforce: 'pre',
    configResolved(config) { root = config.root; },
    async resolveId(id, importer, opts) {
      if (id.startsWith('$icons/')) return ICON + id.slice(7);
      if (id.endsWith(CSS_QUERY)) return cssFile(id) + CSS_QUERY;
      if (!importer || importer.includes('/node_modules/') || !/^(?:\.\.?\/|\$lib)/.test(id)) return undefined;
      const r = await this.resolve(id, importer, { ...opts, skipSelf: true });
      if (!r || r.external) return r;
      const file = r.id.split('?')[0]!, real = realCase(file), want = basename(id);
      if (real !== null && basename(file) !== real && real.toLowerCase() === basename(file).toLowerCase()) {
        const prefix = id.slice(0, id.length - want.length), ext = real.slice(real.lastIndexOf('.'));
        this.error(`fw: "${id}" in ${relative(root, importer)} resolves to ${real} (the disk ignores case). Import the file you mean with its extension (e.g. "${prefix}${want}.tsx"), or "${prefix}${real.slice(0, -ext.length)}" for ${real}.`);
      }
      return r;
    },
    load(id) {
      if (id.startsWith(ICON)) {
        const name = id.slice(ICON.length);
        icons ??= JSON.parse(read(fileURLToPath(new URL('../icons/lucide.json', import.meta.url)), 'utf8')) as Record<string, unknown>;
        if (!Object.hasOwn(icons, name)) throw new Error(`fw: the lucide icon "${name}" is not vendored: run \`node framework/tools/icons.mjs --add\``);
        return `import { createIcon } from 'fw/icon';\nexport default /*#__PURE__*/ createIcon(${JSON.stringify(icons[name])});\n`;
      }
      if (!id.endsWith(CSS_QUERY)) return undefined;
      const file = cssFile(id);
      if (!css.has(file)) compile(read(file, 'utf8'), file);
      return css.get(file) ?? '';
    },
    handleHotUpdate(ctx) {
      if (!include(ctx.file)) return undefined;
      const mod = ctx.server.moduleGraph.getModuleById(ctx.file + CSS_QUERY);
      return mod ? [...ctx.modules, mod] : undefined;
    },
    transform(code, id) {
      const file = id.split('?')[0]!;
      if (file !== id || !include(file)) return undefined;
      const out = compile(code, file);
      return out.css === undefined ? { code: out.code, map: out.map } : { code: `${out.code}\nimport ${JSON.stringify(file + CSS_QUERY)};\n`, map: out.map };
    },
  };
}
