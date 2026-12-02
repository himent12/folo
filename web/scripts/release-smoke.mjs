// Checks a release build's embedded Studio end to end (server, WebGPU, and CPU Playground detection).
//   node web/scripts/release-smoke.mjs --folo <folo binary> --weights <model.folo> [--backends server,webgpu,cpu] [--shots <dir>] [--keep] [--verbose]
import { copyFileSync, mkdirSync, mkdtempSync, rmSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { basename, join, resolve } from 'node:path';
import { launchBrowser, opt, spawnFolo, watchPage } from './entries.mjs';

const args = process.argv.slice(2), folo = opt(args, '--folo'), weights = opt(args, '--weights');
if (!folo || !weights) {
  console.error('usage: node web/scripts/release-smoke.mjs --folo <folo binary> --weights <model.folo> [--backends server,webgpu,cpu] [--shots <dir>] [--keep]');
  process.exit(2);
}
/** @type {Record<string, string>} */ const LABEL = { server: 'Server', webgpu: 'WebGPU', cpu: 'CPU' };
const backends = (opt(args, '--backends') ?? 'server,webgpu,cpu').split(',');
const bad = backends.filter((b) => !LABEL[b]);
if (bad.length) (console.error(`unknown backends: ${bad.join(', ')} (server, webgpu, cpu)`), process.exit(2));
const shotsArg = opt(args, '--shots'), shots = shotsArg ? resolve(shotsArg) : undefined;
if (shots) mkdirSync(shots, { recursive: true });

const dataDir = mkdtempSync(join(tmpdir(), 'folo-release-smoke-'));
mkdirSync(join(dataDir, 'models'));
copyFileSync(weights, join(dataDir, 'models', basename(weights)));

/** @type {string[]} */ const problems = [];
/** @type {{ close(): Promise<void> } | undefined} */ let server;
let browser;
try {
  const started = await spawnFolo(resolve(folo), ['serve', '--data-dir', dataDir, '--port', '0', '--json'], { stderr: args.includes('--verbose') ? 'inherit' : 'ignore', timeoutMs: 0 });
  server = started;
  const { listening, base } = started;
  console.log(`folo serve ${base} (web_source: ${listening.web_source})`);
  if (listening.web_source !== 'embedded') problems.push(`web_source is ${listening.web_source}, not the embedded Studio`);

  const api = async (/** @type {string} */ path, /** @type {RequestInit | undefined} */ init = undefined) => {
    const r = await fetch(`${base}/api${path}`, init);
    if (!r.ok) throw new Error(`${init?.method ?? 'GET'} /api${path}: ${r.status} ${await r.text()}`);
    return r.json();
  };
  await api('/datasets/synthetic', {
    method: 'POST', headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ name: 'release-smoke', images: 10, classes: ['circle', 'square', 'triangle'], imgsz: 320, seed: 1 }),
  });
  const model = (await api('/models')).models[0];
  if (!model) throw new Error(`folo serve lists no model for ${weights}`);
  console.log(`model ${model.id} (${model.name}, ${model.arch})`);

  browser = await launchBrowser({ fallback: false, args: ['--enable-unsafe-webgpu'] });
  const page = await (await browser.newContext({ viewport: { width: 1440, height: 900 }, colorScheme: 'dark' })).newPage();
  watchPage(page, problems, { base, apiOnly: false, watchFailed: true });
  /** @type {string[]} */ const wasm = [];
  page.on('response', (r) => r.url().includes('/folo-wasm/') && wasm.push(`${r.status()} ${r.headers()['content-type']} ${r.url().replace(base, '')}`));

  await page.goto(`${base}/#/playground?model=${model.id}`, { waitUntil: 'networkidle' });
  const sample = page.locator('button.sample').first();
  await sample.waitFor({ timeout: 30_000 });
  await sample.click();
  for (const b of backends) {
    const t0 = Date.now();
    await page.getByRole('radio', { name: LABEL[b] }).click();
    const done = b === 'server' ? 'server' : `browser · ${LABEL[b]}`;
    try { await page.waitForFunction((d) => !document.querySelector('.busy') && document.querySelector('.timing')?.textContent?.includes(d), done, { timeout: 180_000 }); }
    catch { problems.push(`${b}: no result within 180 s; the page shows: ${(await page.locator('main').first().innerText()).replace(/\s+/g, ' ').slice(0, 400)}`); continue; }
    const timing = (await page.locator('.timing').first().innerText()).replace(/\s+/g, ' ');
    const found = (await page.getByText(/shown of/).first().innerText().catch(() => '?')).replace(/\s+/g, ' ');
    console.log(`  ${b}: ${Date.now() - t0} ms; ${found}; ${timing}`);
    if (shots) await page.screenshot({ path: join(shots, `playground-${b}.png`) });
  }
  for (const w of wasm) console.log(`  ${w}`);
  if (backends.some((b) => b !== 'server') && !wasm.some((w) => w.startsWith('200 application/wasm'))) problems.push('folo_wasm_bg.wasm was not served as application/wasm');
} finally {
  await browser?.close();
  await server?.close();
  if (!args.includes('--keep')) rmSync(dataDir, { recursive: true, force: true });
  else console.log(`data dir kept: ${dataDir}`);
}
if (problems.length) (console.log(`${problems.length} problems:\n  ${problems.join('\n  ')}`), process.exit(1));
console.log('the embedded Playground ran on every backend; no page errors, console errors or failed requests');
