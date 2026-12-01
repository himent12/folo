// Build-time check (used by vite.config.ts): fails if any emitted stylesheet rule has a vendor-prefixed
// declaration without its unprefixed twin (lightningcss drops the unprefixed property when prefixed comes after).

const PREFIXED = /-(?:webkit|moz|ms)-(backdrop-filter|mask-image|user-select|appearance|text-size-adjust)\s*:/g;

/**
 * Rules of `css` that declare a prefixed property without its unprefixed twin, as "selector: -webkit-prop".
 * @param {string} css
 * @returns {string[]}
 */
export function missingTwins(css) {
  const out = [];
  for (const [, selector, body] of css.replace(/\/\*[\s\S]*?\*\//g, '').matchAll(/([^{}]*)\{([^{}]*)\}/g)) {
    if (/::-(?:webkit|moz|ms)-/.test(selector)) continue;
    for (const p of body.matchAll(PREFIXED)) {
      if (!new RegExp(`(?:^|[;\\s])${p[1]}\\s*:`).test(body)) out.push(`${selector.trim()}: ${p[0].replace(/\s*:$/, '')}`);
    }
  }
  return out;
}

/** Vite plugin that fails the build when an emitted stylesheet has a prefixed declaration without its twin. @returns {import('vite').Plugin} */
export function builtCssCheck() {
  return {
    name: 'folo-built-css-check',
    apply: 'build',
    enforce: 'post',
    generateBundle(_options, bundle) {
      const bad = [];
      for (const file of Object.values(bundle)) {
        if (file.type !== 'asset' || !file.fileName.endsWith('.css')) continue;
        for (const rule of missingTwins(String(file.source))) bad.push(`${file.fileName}: ${rule}`);
      }
      if (bad.length) {
        this.error(`prefixed declaration without its unprefixed twin (write the unprefixed property only; the build adds the prefix):\n  ${bad.join('\n  ')}`);
      }
    },
  };
}
