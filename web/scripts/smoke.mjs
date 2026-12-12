// Visits Studio's core routes against a running FOLO server and reports page/console/API errors.
//   FOLO_API=http://127.0.0.1:7979 npm run smoke
import { resolve } from 'node:path';
import { launchBrowser, rootFrom, serveVite, watchPage } from './entries.mjs';

const api = process.env.FOLO_API ?? 'http://127.0.0.1:7878';
const server = await serveVite({ root: rootFrom(import.meta.url), port: 5197 });
const [res, ds, models] = await Promise.all(['/api/runs', '/api/datasets', '/api/models'].map((p) => fetch(`${api}${p}`).then((r) => r.json())));
const runIds = res.runs.map((/** @type {{ id: string }} */ r) => r.id);
const dsId = ds.datasets[0]?.id, modelId = models.models[0]?.id, shots = process.env.SMOKE_SHOTS;
const paths = [
  '/', '/datasets',
  ...ds.datasets.map((/** @type {{ id: string }} */ d) => `/datasets/${d.id}?tab=stats`),
  ...(dsId ? [`/datasets/${dsId}?tab=images`] : []),
  '/runs', ...runIds.map((/** @type {string} */ id) => `/runs/${id}`), '/runs/new',
  runIds.length ? `/runs/compare?ids=${runIds.slice(0, 3).join(',')}` : '/runs/compare',
  '/models', ...models.models.map((/** @type {{ id: string }} */ m) => `/models/${m.id}`),
  modelId ? `/playground?model=${modelId}` : '/playground', '/world', '/settings',
];

const browser = await launchBrowser({ fallback: false });
/** @type {string[]} */ const problems = [];
try {
  for (const path of paths) {
    const page = await browser.newPage();
    watchPage(page, problems, { base: server.base, prefix: path });
    // A run keeps its SSE request open even after its final epoch. Wait for the screen and
    // the visible data to load, so that a healthy live connection cannot time out the smoke test.
    await page.goto(`${server.base}/#${path}`, { waitUntil: 'domcontentloaded' });
    await page.waitForFunction(() => {
      if (!document.querySelector('.conn.live, .conn.offline') || !document.querySelector('main h1, main [role=alert]')) return false;
      return ![...document.querySelectorAll('main .sk')].some((el) => {
        const r = el.getBoundingClientRect();
        return r.width && r.height && r.top < innerHeight && r.bottom > 0;
      });
    });
    await page.evaluate(() => document.fonts.ready);
    const mode = await page.evaluate(() => document.querySelector('.conn')?.textContent?.trim());
    if (!mode?.startsWith('Connected')) problems.push(`${path}: not connected to the server (status: ${mode})`);
    for (const e of (await page.locator('[role=alert]').allTextContents()).filter((t) => t.trim() && !/^\s*Failed at epoch/.test(t)))
      problems.push(`${path}: alert: ${e.replace(/\s+/g, ' ').trim().slice(0, 160)}`);
    if (shots) await page.screenshot({ path: resolve(shots, `${path.replace(/[^\w]+/g, '_') || 'root'}.png`), fullPage: true });
    await page.close();
  }
} finally {
  await browser.close();
  await server.close();
}

console.log(`${paths.length} routes checked against ${api}`);
if (problems.length) (console.log(`${problems.length} problem(s):\n  ${[...new Set(problems)].join('\n  ')}`), (process.exitCode = 1));
else console.log('no problems');
