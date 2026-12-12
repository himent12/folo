// Build-time check (vite.config.ts): fails if any emitted CSS rule has a vendor-prefixed declaration without its unprefixed twin.
const PREFIXED = /-(?:webkit|moz|ms)-(backdrop-filter|mask-image|user-select|appearance|text-size-adjust)\s*:/g;

/** Rules of `css` that declare a prefixed property without its unprefixed twin, as "selector: -webkit-prop". @param {string} css @returns {string[]} */
export function missingTwins(css) {
  const out = [];
  for (const [, sel, body] of css.replace(/\/\*[\s\S]*?\*\//g, '').matchAll(/([^{}]*)\{([^{}]*)\}/g)) {
    if (/::-(?:webkit|moz|ms)-/.test(sel)) continue;
    for (const p of body.matchAll(PREFIXED)) if (!new RegExp(`(?:^|[;\\s])${p[1]}\\s*:`).test(body)) out.push(`${sel.trim()}: ${p[0].replace(/\s*:$/, '')}`);
  }
  return out;
}

/** Vite plugin that fails the build when an emitted stylesheet has a prefixed declaration without its twin. @returns {import('vite').Plugin} */
export const builtCssCheck = () => ({
  name: 'folo-built-css-check', apply: 'build', enforce: 'post',
  generateBundle(_options, bundle) {
    const bad = Object.values(bundle).flatMap((f) => (f.type === 'asset' && f.fileName.endsWith('.css') ? missingTwins(String(f.source)).map((r) => `${f.fileName}: ${r}`) : []));
    if (bad.length) this.error(`prefixed declaration without its unprefixed twin (write the unprefixed property only; the build adds the prefix):\n  ${bad.join('\n  ')}`);
  },
});
