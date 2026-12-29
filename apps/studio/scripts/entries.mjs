// Shared helpers for apps/studio/scripts/: builds, Vite/FOLO servers, Playwright launch/contexts, CLI args, page watchers, stats.
import { spawn } from 'node:child_process';
import { existsSync, realpathSync } from 'node:fs';
import { dirname, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';

/** Returns the `apps/studio/` root folder from an `apps/studio/scripts/*.mjs` module's `import.meta.url`. */
export const rootFrom = (/** @type {string} */ metaUrl) => resolve(dirname(fileURLToPath(metaUrl)), '..');
/** Short UTC timestamp (`YYYY-MM-DD-HH-MM`) for output directory names. */
export const timeStamp = () => new Date().toISOString().slice(0, 16).replace(/[:T]/g, '-');
/** Default scratch/report output directory under `D:/folo-build/ui-fast-runtime/` (when `D:/` exists) or `apps/studio/shots/`. */
export const defaultOut = (/** @type {string} */ root, /** @type {string} */ sub) => resolve(existsSync('D:/') ? `D:/folo-build/ui-fast-runtime/${sub}` : resolve(root, 'shots', sub));
/** Whole elapsed seconds since `started` (`Date.now()`). */
export const elapsed = (/** @type {number} */ started) => Math.round((Date.now() - started) / 1000);
/** Throws an Error with `msg` when `ok` is falsy. */
export const check = (/** @type {unknown} */ ok, /** @type {string} */ msg) => { if (!ok) throw new Error(msg); };

const stripWinPrefix = (/** @type {string} */ p) => p.replace(/^\\\\\?\\UNC\\/i, '\\\\').replace(/^\\\\\?\\/, '');
function canonicalPath(/** @type {string} */ p) {
  const s = stripWinPrefix(p);
  for (const c of s !== p ? [p, resolve(s)] : [resolve(s)]) { try { return stripWinPrefix(realpathSync.native(c)); } catch {} }
  return resolve(s);
}

/** Whether `metaUrl` is the entrypoint executed directly by Node. */
export const isMain = (/** @type {string} */ metaUrl, /** @type {string | undefined} */ entry = process.argv[1]) =>
  Boolean(entry && canonicalPath(entry) === canonicalPath(fileURLToPath(metaUrl)));

/** Builds the app into `outDir` (no source maps). @param {string} root @param {string} outDir @returns {Promise<{ input: Record<string, string> }>} */
export async function buildApps(root, outDir) {
  const { build } = await import('vite'), input = { index: resolve(root, 'index.html') };
  const plugin = { name: 'folo-script-entries', enforce: /** @type {const} */ ('post'), config(/** @type {any} */ c) { ((c.build ??= {}).rollupOptions ??= {}).input = input; } };
  await build({ root, logLevel: 'silent', plugins: [plugin], build: { outDir, emptyOutDir: true, sourcemap: false, reportCompressedSize: false } });
  return { input };
}

/** Returns the value following `flag` in `args`, or `undefined` when absent. Throws if `flag` has no value. */
export function opt(/** @type {string[]} */ args, /** @type {string} */ flag) {
  const i = args.lastIndexOf(flag);
  if (i < 0) return undefined;
  check(i + 1 < args.length, `${flag}: missing value`);
  return args[i + 1];
}

/** Positional arguments, skipping flags and the values of `valued` flags. */
export const positionalArgs = (/** @type {string[]} */ args, /** @type {string[]} */ valued = []) =>
  args.filter((a, i) => !a.startsWith('--') && !valued.includes(args[i - 1]));

/** Parses `--only a,b` into `{ only, picked }`. */
export function onlyFilter(/** @type {string[]} */ args) {
  const only = opt(args, '--only'), parts = only ? only.split(',').map((s) => s.trim()).filter(Boolean) : [];
  return { only, picked: (/** @type {string} */ name) => !parts.length || parts.some((p) => name.includes(p)) };
}

/** Launches installed Chrome (channel "chrome"), falling back to Playwright's Chromium unless `FOLO_SHOOT_BROWSER=chrome`. @param {{ args?: string[], fallback?: boolean, logFallback?: boolean, respectEnv?: boolean }} [opts] */
export async function launchBrowser({ args = [], fallback = true, logFallback = false, respectEnv = true } = {}) {
  const { chromium } = await import('playwright-core'), want = respectEnv ? process.env.FOLO_SHOOT_BROWSER : undefined;
  if (!fallback) return chromium.launch({ channel: 'chrome', headless: true, args });
  if (want !== 'chromium') { try { return await chromium.launch({ channel: 'chrome', headless: true, args }); } catch (e) { if (want === 'chrome') throw e; } }
  try {
    const b = await chromium.launch({ headless: true, args });
    if (logFallback) console.log(`Using Playwright's Chromium ${b.version()} (no Chrome, or FOLO_SHOOT_BROWSER=chromium).`);
    return b;
  } catch (e) {
    if (!logFallback) throw e;
    throw new Error(`No browser: install Chrome, or Playwright's Chromium with \`npx playwright-core install chromium\` (on Linux its system libraries too: \`npx playwright-core install-deps chromium\`).\n${e instanceof Error ? e.message : e}`);
  }
}

/** Opens a new page in a fresh browser context and optionally attaches `watchPage`. @param {import('playwright-core').Browser} browser @param {{ viewport?: { width: number, height: number }, colorScheme?: 'dark' | 'light', problems?: string[], watch?: Parameters<typeof watchPage>[2] }} [opts] */
export async function openPage(browser, { viewport = { width: 1440, height: 900 }, colorScheme = 'dark', problems, watch } = {}) {
  const page = await (await browser.newContext({ viewport, colorScheme })).newPage();
  if (problems && watch) watchPage(page, problems, watch);
  return page;
}

/** Starts a Vite dev or preview server on localhost and returns `{ base, close }`. @param {{ root: string, port: number, prod?: boolean, outDir?: string, build?: boolean, api?: string }} opts @returns {Promise<{ base: string, close(): Promise<void> }>} */
export async function serveVite({ root, port, prod = false, outDir, build = true, api }) {
  const { createServer, preview } = await import('vite'), listen = { host: '127.0.0.1', port, strictPort: false };
  /** @type {{ resolvedUrls: import('vite').ResolvedServerUrls | null, close(): Promise<void> }} */ let server;
  if (prod) {
    check(outDir, 'serveVite: prod requires outDir');
    if (build) await buildApps(root, /** @type {string} */ (outDir));
    server = await preview({ root, logLevel: 'error', build: { outDir }, preview: { ...listen, ...(api ? { proxy: { '/api': { target: api, changeOrigin: true } } } : {}) } });
  } else { server = await createServer({ root, logLevel: 'error', server: listen }); await /** @type {any} */ (server).listen(); }
  return { base: (server.resolvedUrls?.local[0] ?? `http://127.0.0.1:${port}/`).replace(/\/$/, ''), close: () => server.close() };
}

/** Spawns `folo serve --json ...` and resolves once it prints its `{"event":"listening",...}` line. @param {string} binary @param {string[]} foloArgs @param {{ stderr?: 'inherit' | 'ignore', timeoutMs?: number, onExit?: (why: string) => void }} [opts] @returns {Promise<{ listening: any, base: string, close(): Promise<void> }>} */
export function spawnFolo(binary, foloArgs, { stderr = 'inherit', timeoutMs = 60_000, onExit } = {}) {
  const child = spawn(binary, foloArgs, { stdio: ['ignore', 'pipe', stderr] });
  let listening = false, stopping = false, settled = false;
  const alive = () => child.exitCode === null && child.signalCode === null && child.pid !== undefined;
  const kill = () => { stopping = true; if (alive()) try { child.kill(); } catch {} };
  const close = () => new Promise((done) => {
    if (!alive()) return done(undefined);
    stopping = true; let finished = false;
    const finish = () => { if (!finished) ((finished = true), clearTimeout(t), child.off('exit', finish), done(undefined)); };
    const t = setTimeout(finish, 5000); t.unref?.(); child.once('exit', finish);
    try { child.kill(); } catch { finish(); }
  });
  return new Promise((ok, fail) => {
    let out = '';
    const abort = (/** @type {string} */ msg, doKill = false) => { if (timer) clearTimeout(timer); if (!settled) ((settled = true), doKill && kill(), fail(new Error(msg))); };
    const timer = timeoutMs ? setTimeout(() => abort(`${binary} serve did not say it listens within ${timeoutMs / 1000} s`, true), timeoutMs) : null;
    child.on('error', (e) => abort(`${binary}: ${e.message}`, true));
    child.on('exit', (code, signal) => { if (!settled) abort(`${binary} serve exited (${code ?? signal}) before listening`); else if (listening && !stopping) onExit?.(`${code ?? signal}`); });
    child.stdout.setEncoding('utf8');
    child.stdout.on('data', (chunk) => {
      if (settled) return;
      out += chunk;
      for (let nl; (nl = out.indexOf('\n')) !== -1; ) {
        const line = out.slice(0, nl).trim(); out = out.slice(nl + 1);
        if (!line) continue;
        try { const rec = JSON.parse(line); if (rec?.event === 'listening' && typeof rec.url === 'string') return ((listening = settled = true), timer && clearTimeout(timer), ok({ listening: rec, base: rec.url.replace(/\/$/, ''), close })); } catch {}
      }
    });
  });
}

/** Records page errors, console errors, and failed HTTP responses into `problems`. @param {import('playwright-core').Page} page @param {string[]} problems @param {{ base: string, prefix?: string, apiOnly?: boolean, ignore404Console?: boolean, ignoreWeights404?: boolean, watchFailed?: boolean }} opts */
export function watchPage(page, problems, { base, prefix = '', apiOnly = true, ignore404Console = false, ignoreWeights404 = false, watchFailed = false }) {
  const tag = (/** @type {string} */ msg) => problems.push(prefix ? `${prefix}: ${msg}` : msg);
  page.on('pageerror', (e) => tag(`pageerror: ${e.message}`));
  page.on('console', (m) => { if (m.type() === 'error' && !(ignore404Console && m.text().includes('404 (Not Found)'))) tag(`console: ${m.text()}`); });
  if (watchFailed) page.on('requestfailed', (r) => { const why = r.failure()?.errorText ?? ''; if (!why.includes('ERR_ABORTED')) tag(`failed: ${r.method()} ${r.url().replace(base, '')} (${why})`); });
  page.on('response', (r) => { if (r.status() >= 400 && (!apiOnly || r.url().includes('/api/')) && !(ignoreWeights404 && /\/weights$/.test(r.url()))) tag(`${r.status()} ${r.request().method()} ${r.url().replace(base, '')}`); });
}

/** Fetches JSON from `url`, throwing on non-OK status. @param {string} url @param {RequestInit} [init] */
export async function fetchJson(url, init) {
  const r = await fetch(url, init);
  if (!r.ok) throw new Error(`${init?.method ?? 'GET'} ${url}: ${r.status} ${await r.text()}`);
  return r.json();
}

/** Reports collected smoke problems or `okMsg`, setting exit code on failure. @param {string[]} problems @param {string} okMsg @param {{ exit?: boolean, dedupe?: boolean }} [opts] */
export function reportProblems(problems, okMsg, { exit = false, dedupe = false } = {}) {
  const list = dedupe ? [...new Set(problems)] : problems;
  if (!list.length) return void console.log(okMsg);
  console.log(`${list.length} problem(s):\n  ${list.join('\n  ')}`);
  if (exit) process.exit(1); else process.exitCode = 1;
}

/** Median of a numeric sample (NaN when empty). */
export function median(/** @type {number[]} */ xs) {
  const s = [...xs].sort((a, b) => a - b);
  return s.length ? (s.length % 2 ? s[(s.length - 1) / 2] : (s[s.length / 2 - 1] + s[s.length / 2]) / 2) : NaN;
}
