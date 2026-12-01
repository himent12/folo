// Live smoke test against a real `folo serve`: starts a short run via New run, watches it train, visits all views,
// and optionally runs in-browser folo-wasm inference on WebGPU and CPU.
//   FOLO_API=http://127.0.0.1:7979 npm run live-smoke -- <out dir> [--epochs 3] [--watch 120] [--weights <.folo>]
import { mkdirSync } from 'node:fs';
import { dirname, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import { launchBrowser, opt, positionalArgs, serveVite, watchPage } from './entries.mjs';

const root = resolve(dirname(fileURLToPath(import.meta.url)), '..');
const api = process.env.FOLO_API ?? 'http://127.0.0.1:7878';
const args = process.argv.slice(2);
const out = resolve(root, positionalArgs(args, ['--epochs', '--watch', '--weights'])[0] ?? 'shots/live');
const epochs = Number(opt(args, '--epochs') ?? 3);
const watchS = Number(opt(args, '--watch') ?? 120);
const weights = opt(args, '--weights') ?? null;
if (!(epochs > 0)) throw new Error('--epochs: expected a positive number');
if (!(watchS >= 0)) throw new Error('--watch: expected a non-negative number');
mkdirSync(out, { recursive: true });

const ds = (await fetch(`${api}/api/datasets`).then((r) => r.json())).datasets[0];
if (!ds) throw new Error(`No dataset on ${api}; create one first (see the header of this script).`);

const server = await serveVite({ root, port: 5196 });
const browser = await launchBrowser({ fallback: false, args: ['--enable-unsafe-webgpu'] });
/** @type {string[]} */
const problems = [];
let n = 0;

async function shot(/** @type {import('playwright-core').Page} */ page, /** @type {string} */ name) {
  const vp = page.viewportSize();
  const h = await page.evaluate(() => document.documentElement.scrollHeight);
  if (vp && h > vp.height) {
    await page.setViewportSize({ width: vp.width, height: Math.min(h, 8000) });
    await page.waitForTimeout(600);
  }
  await page.screenshot({ path: resolve(out, `${String(++n).padStart(2, '0')}-${name}.png`) });
  if (vp) await page.setViewportSize(vp);
}

async function open(/** @type {{ width: number, height: number }} */ viewport) {
  const page = await (await browser.newContext({ viewport, colorScheme: 'dark' })).newPage();
  watchPage(page, problems, { base: server.base, ignore404Console: true, ignoreWeights404: true });
  return page;
}

try {
  const page = await open({ width: 1440, height: 900 });
  await page.goto(`${server.base}/#/runs/new?dataset=${ds.id}`, { waitUntil: 'networkidle' });
  await page.getByLabel('Epochs').first().fill(String(epochs));
  await page.getByRole('radio', { name: '320' }).first().click();
  await shot(page, 'desktop-new-run');
  await page.getByRole('button', { name: /^(Start training|Queue run)$/ }).first().click();
  await page.waitForURL(/#\/runs\/run_/, { timeout: 30_000 });
  const runPath = page.url().replace(`${server.base}/#`, '');
  console.log(`run: ${runPath}`);

  const t0 = Date.now();
  let last = '';
  while (Date.now() - t0 < watchS * 1000) {
    await page.waitForTimeout(8000);
    const status = (await page.locator('.badge').first().textContent())?.trim() ?? '';
    await shot(page, `desktop-run-${Math.round((Date.now() - t0) / 1000)}s-${status.toLowerCase()}`);
    if (status !== last) console.log(`  ${Math.round((Date.now() - t0) / 1000)}s: ${status}`);
    last = status;
    if (['Completed', 'Failed', 'Stopped'].includes(status)) break;
  }

  const models = (await fetch(`${api}/api/models`).then((r) => r.json())).models;
  for (const [vp, viewport] of /** @type {const} */ ([['desktop', { width: 1440, height: 900 }], ['mobile', { width: 390, height: 844 }]])) {
    const p = vp === 'desktop' ? page : await open(viewport);
    const paths = ['/', '/runs', runPath, '/models', `/datasets/${ds.id}?tab=stats`, ...(models[0] ? [`/models/${models[0].id}`] : [])];
    for (const path of vp === 'desktop' ? paths.filter((x) => x !== runPath) : paths) {
      await p.goto(`${server.base}/#${path}`, { waitUntil: 'networkidle' });
      await p.waitForTimeout(2000);
      await shot(p, `${vp}-${path.replace(/[/?=#]+/g, '_').replace(/^_/, '') || 'overview'}`);
    }
    await p.goto(`${server.base}/#/playground${models[0] ? `?model=${models[0].id}` : ''}`, { waitUntil: 'networkidle' });
    const sample = p.locator('button.sample').first();
    try {
      await sample.waitFor({ timeout: 10_000 });
      await sample.click();
      await p.waitForTimeout(4000);
    } catch {
      problems.push(`${vp}: no playground sample to try`);
    }
    await shot(p, `${vp}-playground`);
  }

  if (weights) {
    await page.goto(`${server.base}/#/models`, { waitUntil: 'networkidle' });
    await page.goto(`${server.base}/#/playground${models[0] ? `?model=${models[0].id}` : ''}`, { waitUntil: 'networkidle' });
    await page.locator('button.sample').first().click();
    await page.waitForFunction(() => !document.querySelector('.busy'), null, { timeout: 60_000 });
    for (const backend of ['WebGPU', 'CPU']) {
      const start = Date.now();
      await page.getByRole('radio', { name: backend }).click();
      const need = page.getByRole('button', { name: 'Choose .folo file' });
      if (backend === 'WebGPU' && (await need.waitFor({ timeout: 5000 }).then(() => true, () => false))) await page.locator('input[accept=".folo"]').setInputFiles(weights);
      await page.waitForFunction((b) => !document.querySelector('.busy') && document.body.innerText.includes(`browser · ${b}`), backend, { timeout: 120_000 });
      const timing = (await page.locator('.timing').first().innerText()).replace(/\s+/g, ' ');
      console.log(`  in the browser, ${backend}: ready in ${Date.now() - start} ms; ${timing}`);
      await shot(page, `desktop-playground-${backend.toLowerCase()}`);
    }
  }
} finally {
  await browser.close();
  await server.close();
}

console.log(`${n} shots -> ${out}`);
if (problems.length) {
  console.log(`${problems.length} problems:\n  ${problems.join('\n  ')}`);
  process.exit(1);
}
console.log('no page errors, console errors or failed API calls');
