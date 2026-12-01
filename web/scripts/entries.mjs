// Shared helpers for web/scripts/: production builds, Vite dev/preview servers, Playwright browser launch,
// CLI flag parsing, page error watchers, and stats.

import { resolve } from 'node:path';
import { chromium } from 'playwright-core';
import { createServer, preview } from 'vite';

/**
 * Builds the app into `outDir` (no source maps).
 * @param {string} root the web/ folder
 * @param {string} outDir
 * @returns {Promise<{ input: Record<string, string> }>}
 */
export async function buildApps(root, outDir) {
  const { build } = await import('vite');
  const input = { index: resolve(root, 'index.html') };
  await build({ root, logLevel: 'silent', plugins: [entriesPlugin(input)], build: { outDir, emptyOutDir: true, sourcemap: false, reportCompressedSize: false } });
  return { input };
}

/**
 * A plugin that makes `input` the build's entries, whatever the config file says.
 * @param {Record<string, string>} input
 * @returns {import('vite').Plugin}
 */
export function entriesPlugin(input) {
  return {
    name: 'folo-script-entries',
    enforce: 'post',
    config(c) {
      c.build ??= {};
      c.build.rollupOptions ??= {};
      c.build.rollupOptions.input = input;
    },
  };
}

/** Returns the value following `flag` in `args`, or `undefined` when `flag` is absent. Throws if `flag` has no value. */
export function opt(/** @type {string[]} */ args, /** @type {string} */ flag) {
  const i = args.lastIndexOf(flag);
  if (i < 0) return undefined;
  if (i + 1 >= args.length) throw new Error(`${flag}: missing value`);
  return args[i + 1];
}

/** Positional arguments, skipping flags and the values of `valued` flags. */
export function positionalArgs(/** @type {string[]} */ args, /** @type {string[]} */ valued = []) {
  return args.filter((a, i) => !a.startsWith('--') && !valued.includes(args[i - 1]));
}

/**
 * Launches installed Chrome (channel "chrome"), falling back to Playwright's Chromium unless `FOLO_SHOOT_BROWSER=chrome`.
 * @param {{ args?: string[], fallback?: boolean, logFallback?: boolean }} [opts]
 */
export async function launchBrowser({ args = [], fallback = true, logFallback = false } = {}) {
  const want = process.env.FOLO_SHOOT_BROWSER;
  if (!fallback) return chromium.launch({ channel: 'chrome', headless: true, args });
  if (want !== 'chromium') {
    try {
      return await chromium.launch({ channel: 'chrome', headless: true, args });
    } catch (e) {
      if (want === 'chrome') throw e;
    }
  }
  try {
    const b = await chromium.launch({ headless: true, args });
    if (logFallback) console.log(`Using Playwright's Chromium ${b.version()} (no Chrome, or FOLO_SHOOT_BROWSER=chromium).`);
    return b;
  } catch (e) {
    if (!logFallback) throw e;
    throw new Error(
      "No browser: install Chrome, or Playwright's Chromium with `npx playwright-core install chromium` " +
        `(on Linux its system libraries too: \`npx playwright-core install-deps chromium\`).\n${e instanceof Error ? e.message : e}`,
    );
  }
}

/**
 * Starts a Vite dev or preview server on localhost and returns `{ base, close }`.
 * @param {{ root: string, port: number, prod?: boolean, outDir?: string, build?: boolean, api?: string }} opts
 * @returns {Promise<{ base: string, close(): Promise<void> }>}
 */
export async function serveVite({ root, port, prod = false, outDir, build = true, api }) {
  const listen = { host: '127.0.0.1', port, strictPort: false };
  /** @type {{ resolvedUrls: import('vite').ResolvedServerUrls | null, close(): Promise<void> }} */
  let server;
  if (prod) {
    if (!outDir) throw new Error('serveVite: prod requires outDir');
    if (build) await buildApps(root, outDir);
    server = await preview({
      root,
      logLevel: 'error',
      build: { outDir },
      preview: { ...listen, ...(api ? { proxy: { '/api': { target: api, changeOrigin: true } } } : {}) },
    });
  } else {
    const dev = await createServer({ root, logLevel: 'error', server: listen });
    await dev.listen();
    server = dev;
  }
  const base = (server.resolvedUrls?.local[0] ?? `http://127.0.0.1:${port}/`).replace(/\/$/, '');
  return { base, close: () => server.close() };
}

/**
 * Records page errors, console errors, and failed HTTP responses into `problems`.
 * @param {import('playwright-core').Page} page
 * @param {string[]} problems
 * @param {{ base: string, prefix?: string, apiOnly?: boolean, ignore404Console?: boolean, ignoreWeights404?: boolean, watchFailed?: boolean }} opts
 */
export function watchPage(page, problems, { base, prefix = '', apiOnly = true, ignore404Console = false, ignoreWeights404 = false, watchFailed = false }) {
  const tag = (/** @type {string} */ msg) => problems.push(prefix ? `${prefix}: ${msg}` : msg);
  page.on('pageerror', (e) => tag(`pageerror: ${e.message}`));
  page.on('console', (m) => {
    if (m.type() === 'error' && !(ignore404Console && m.text().includes('404 (Not Found)'))) tag(`console: ${m.text()}`);
  });
  if (watchFailed) {
    page.on('requestfailed', (r) => {
      const why = r.failure()?.errorText ?? '';
      if (!why.includes('ERR_ABORTED')) tag(`failed: ${r.method()} ${r.url().replace(base, '')} (${why})`);
    });
  }
  page.on('response', (r) => {
    if (r.status() < 400) return;
    if (apiOnly && !r.url().includes('/api/')) return;
    if (ignoreWeights404 && /\/weights$/.test(r.url())) return;
    tag(`${r.status()} ${r.request().method()} ${r.url().replace(base, '')}`);
  });
}

/** Median of a numeric sample (NaN when empty). */
export function median(/** @type {number[]} */ xs) {
  const s = [...xs].sort((a, b) => a - b);
  return s.length ? (s.length % 2 ? s[(s.length - 1) / 2] : (s[s.length / 2 - 1] + s[s.length / 2]) / 2) : NaN;
}
