// Shared helpers for web/scripts/: builds, Vite/FOLO servers, Playwright launch/contexts, CLI args, page watchers, stats.

import { spawn } from 'node:child_process';
import { realpathSync } from 'node:fs';
import { dirname, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';

/** Returns the `web/` root folder from a `web/scripts/*.mjs` module's `import.meta.url`. */
export const rootFrom = (/** @type {string} */ metaUrl) => resolve(dirname(fileURLToPath(metaUrl)), '..');

const stripWinPrefix = (/** @type {string} */ p) =>
  p.replace(/^\\\\\?\\UNC\\/i, '\\\\').replace(/^\\\\\?\\/, '');

function canonicalPath(/** @type {string} */ p) {
  const stripped = stripWinPrefix(p);
  for (const candidate of stripped !== p ? [p, resolve(stripped)] : [resolve(stripped)]) {
    try {
      return stripWinPrefix(realpathSync.native(candidate));
    } catch {}
  }
  return resolve(stripped);
}

/** Whether `metaUrl` is the entrypoint executed directly by Node. */
export const isMain = (/** @type {string} */ metaUrl, /** @type {string | undefined} */ entry = process.argv[1]) =>
  Boolean(entry && canonicalPath(entry) === canonicalPath(fileURLToPath(metaUrl)));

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

/** A plugin that makes `input` the build's entries, whatever the config file says. @param {Record<string, string>} input @returns {import('vite').Plugin} */
export const entriesPlugin = (input) => ({
  name: 'folo-script-entries',
  enforce: 'post',
  config(c) {
    ((c.build ??= {}).rollupOptions ??= {}).input = input;
  },
});

/** Returns the value following `flag` in `args`, or `undefined` when absent. Throws if `flag` has no value. */
export function opt(/** @type {string[]} */ args, /** @type {string} */ flag) {
  const i = args.lastIndexOf(flag);
  if (i < 0) return undefined;
  if (i + 1 >= args.length) throw new Error(`${flag}: missing value`);
  return args[i + 1];
}

/** Positional arguments, skipping flags and the values of `valued` flags. */
export const positionalArgs = (/** @type {string[]} */ args, /** @type {string[]} */ valued = []) =>
  args.filter((a, i) => !a.startsWith('--') && !valued.includes(args[i - 1]));

/** Parses `--only a,b` into `{ only, picked }`. */
export function onlyFilter(/** @type {string[]} */ args) {
  const only = opt(args, '--only');
  const parts = only ? only.split(',').map((s) => s.trim()).filter(Boolean) : [];
  return { only, picked: (/** @type {string} */ name) => !parts.length || parts.some((p) => name.includes(p)) };
}

/**
 * Launches installed Chrome (channel "chrome"), falling back to Playwright's Chromium unless `FOLO_SHOOT_BROWSER=chrome`.
 * @param {{ args?: string[], fallback?: boolean, logFallback?: boolean }} [opts]
 */
export async function launchBrowser({ args = [], fallback = true, logFallback = false } = {}) {
  const { chromium } = await import('playwright-core');
  const want = process.env.FOLO_SHOOT_BROWSER;
  if (!fallback) return chromium.launch({ channel: 'chrome', headless: true, args });
  if (want !== 'chromium') {
    try { return await chromium.launch({ channel: 'chrome', headless: true, args }); }
    catch (e) { if (want === 'chrome') throw e; }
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
  const { createServer, preview } = await import('vite');
  const listen = { host: '127.0.0.1', port, strictPort: false };
  /** @type {{ resolvedUrls: import('vite').ResolvedServerUrls | null, close(): Promise<void> }} */
  let server;
  if (prod) {
    if (!outDir) throw new Error('serveVite: prod requires outDir');
    if (build) await buildApps(root, outDir);
    server = await preview({ root, logLevel: 'error', build: { outDir }, preview: { ...listen, ...(api ? { proxy: { '/api': { target: api, changeOrigin: true } } } : {}) } });
  } else {
    const dev = await createServer({ root, logLevel: 'error', server: listen });
    await dev.listen();
    server = dev;
  }
  return { base: (server.resolvedUrls?.local[0] ?? `http://127.0.0.1:${port}/`).replace(/\/$/, ''), close: () => server.close() };
}

/**
 * Spawns `folo serve --json ...` and resolves once it prints its `{"event":"listening",...}` line.
 * @param {string} binary
 * @param {string[]} foloArgs
 * @param {{ stderr?: 'inherit' | 'ignore', timeoutMs?: number, onExit?: (why: string) => void }} [opts]
 * @returns {Promise<{ listening: any, base: string, close(): Promise<void> }>}
 */
export function spawnFolo(binary, foloArgs, { stderr = 'inherit', timeoutMs = 60_000, onExit } = {}) {
  const child = spawn(binary, foloArgs, { stdio: ['ignore', 'pipe', stderr] });
  let listening = false, stopping = false, settled = false;
  const stopChild = () => {
    stopping = true;
    if (child.exitCode === null && child.signalCode === null && child.pid !== undefined) {
      try { child.kill(); } catch {}
    }
  };
  const close = () =>
    new Promise((done) => {
      if (child.exitCode !== null || child.signalCode !== null || child.pid === undefined) return done(undefined);
      stopping = true;
      let finished = false;
      const finish = () => {
        if (finished) return;
        finished = true;
        clearTimeout(t);
        child.off('exit', finish);
        done(undefined);
      };
      const t = setTimeout(finish, 5000);
      t.unref?.();
      child.once('exit', finish);
      try { child.kill(); } catch { finish(); }
    });
  return new Promise((ok, fail) => {
    let out = '';
    const timer = timeoutMs
      ? setTimeout(() => {
          if (settled) return;
          settled = true;
          stopChild();
          fail(new Error(`${binary} serve did not say it listens within ${timeoutMs / 1000} s`));
        }, timeoutMs)
      : null;
    child.on('error', (e) => {
      if (timer) clearTimeout(timer);
      if (settled) return;
      settled = true;
      stopChild();
      fail(new Error(`${binary}: ${e.message}`));
    });
    child.on('exit', (code, signal) => {
      if (timer) clearTimeout(timer);
      if (!settled) {
        settled = true;
        fail(new Error(`${binary} serve exited (${code ?? signal}) before listening`));
      } else if (listening && !stopping) {
        onExit?.(`${code ?? signal}`);
      }
    });
    child.stdout.setEncoding('utf8');
    child.stdout.on('data', (chunk) => {
      if (settled) return;
      out += chunk;
      let nl;
      while ((nl = out.indexOf('\n')) !== -1) {
        const line = out.slice(0, nl).trim();
        out = out.slice(nl + 1);
        if (!line) continue;
        try {
          const rec = JSON.parse(line);
          if (rec && typeof rec === 'object' && rec.event === 'listening' && typeof rec.url === 'string') {
            listening = true;
            settled = true;
            if (timer) clearTimeout(timer);
            ok({ listening: rec, base: rec.url.replace(/\/$/, ''), close });
            return;
          }
        } catch {}
      }
    });
  });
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
  page.on('console', (m) => { if (m.type() === 'error' && !(ignore404Console && m.text().includes('404 (Not Found)'))) tag(`console: ${m.text()}`); });
  if (watchFailed) {
    page.on('requestfailed', (r) => {
      const why = r.failure()?.errorText ?? '';
      if (!why.includes('ERR_ABORTED')) tag(`failed: ${r.method()} ${r.url().replace(base, '')} (${why})`);
    });
  }
  page.on('response', (r) => {
    if (r.status() < 400 || (apiOnly && !r.url().includes('/api/')) || (ignoreWeights404 && /\/weights$/.test(r.url()))) return;
    tag(`${r.status()} ${r.request().method()} ${r.url().replace(base, '')}`);
  });
}

/** Median of a numeric sample (NaN when empty). */
export function median(/** @type {number[]} */ xs) {
  const s = [...xs].sort((a, b) => a - b);
  return s.length ? (s.length % 2 ? s[(s.length - 1) / 2] : (s[s.length / 2 - 1] + s[s.length / 2]) / 2) : NaN;
}
