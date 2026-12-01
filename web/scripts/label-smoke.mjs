// Live smoke test of agent labeling against a real `folo serve` and a real agent CLI (spends tokens).
//   FOLO_API=http://127.0.0.1:7979 npm run label-smoke -- <out dir> --images <folder> [--agent claude|codex|antigravity] [--classes person,car] [--count 6]
import { mkdirSync, readdirSync } from 'node:fs';
import { dirname, join, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import { launchBrowser, opt, positionalArgs, serveVite, watchPage } from './entries.mjs';

const root = resolve(dirname(fileURLToPath(import.meta.url)), '..');
const api = process.env.FOLO_API ?? 'http://127.0.0.1:7878';
const args = process.argv.slice(2);
const out = resolve(root, positionalArgs(args, ['--agent', '--classes', '--images', '--count'])[0] ?? 'shots/label-live');
const agent = opt(args, '--agent') ?? 'claude';
const agentName = new Map([['claude', 'Claude Code'], ['codex', 'Codex'], ['antigravity', 'Antigravity']]).get(agent);
const classes = (opt(args, '--classes') ?? 'person,car').split(',');
const folder = opt(args, '--images');
const count = Number(opt(args, '--count') ?? 6);
if (!folder || !agentName) throw new Error('usage: npm run label-smoke -- <out dir> --images <folder> [--agent claude|codex|antigravity] [--classes a,b] [--count 6]');
const files = readdirSync(folder).filter((f) => /\.(jpe?g|png|bmp|webp)$/i.test(f)).slice(0, count).map((f) => join(folder, f));
if (files.length < 2) throw new Error(`${folder} needs at least 2 images`);
mkdirSync(out, { recursive: true });

const found = (await fetch(`${api}/api/label/agents`).then((r) => r.json())).agents.find((/** @type {{ id: string }} */ a) => a.id === agent);
if (!found?.available) throw new Error(`${agentName} is not available on ${api}: ${found?.hint ?? 'the server has no agent labeling'}`);

const server = await serveVite({ root, port: 5197 });
const browser = await launchBrowser({ fallback: false });
/** @type {string[]} */
const problems = [];
let n = 0;
const shot = (/** @type {import('playwright-core').Page} */ page, /** @type {string} */ name) =>
  page.screenshot({ path: resolve(out, `${String(++n).padStart(2, '0')}-${name}.png`) });
const idIn = (/** @type {import('playwright-core').Page} */ page, /** @type {string} */ prefix) => new RegExp(`${prefix}_[0-9a-f]+`).exec(page.url())?.[0] ?? '';

async function idle(/** @type {import('playwright-core').Page} */ page, /** @type {string} */ id, timeoutS = 300) {
  for (const t0 = Date.now(); Date.now() - t0 < timeoutS * 1000; await page.waitForTimeout(500)) {
    const j = await fetch(`${api}/api/label/jobs/${id}`).then((r) => r.json());
    if (j.status === 'idle') return j;
  }
  throw new Error(`the run of ${id} did not end within ${timeoutS} s`);
}

try {
  const page = await (await browser.newContext({ viewport: { width: 1440, height: 900 }, colorScheme: 'dark' })).newPage();
  watchPage(page, problems, { base: server.base });

  await page.goto(`${server.base}/#/datasets/label`, { waitUntil: 'networkidle' });
  await page.getByRole('button', { name: 'New labeling job' }).first().click();
  const dialog = page.locator('dialog[open]');
  await dialog.getByLabel('Name').fill(`label-smoke-${agent}`);
  for (const c of classes) {
    await dialog.getByLabel('Classes').fill(c);
    await dialog.getByLabel('Classes').press('Enter');
  }
  await dialog.getByLabel('Instructions for the agent').fill('Everyday photos. Label every instance, also partly hidden ones.');
  await shot(page, 'new-job');
  await dialog.getByRole('button', { name: 'Create job' }).click();
  await page.waitForURL(/#\/datasets\/label\/lb_/, { timeout: 15_000 });
  const id = idIn(page, 'lb');
  console.log(`job: ${id} (${files.length} images, classes ${classes.join(', ')})`);

  await page.locator('input[type=file][multiple]').setInputFiles(files);
  await page.waitForFunction((count) => document.querySelectorAll('[role=gridcell]').length >= count, files.length, { timeout: 60_000 });
  await shot(page, 'uploaded');

  await page.getByRole('radio', { name: agentName }).click();
  await page.getByRole('button', { name: new RegExp(`^Label ${files.length} images$`) }).click();
  await page.getByRole('button', { name: 'Stop' }).waitFor({ timeout: 15_000 });
  await shot(page, 'running');
  const t0 = Date.now();
  let done = await idle(page, id);
  const u = done.run.usage;
  console.log(
    `${agentName} (${done.run.model ?? 'its default model'}, ${done.run.effort}): ${done.run.outcome} in ${Math.round((Date.now() - t0) / 1000)} s; ` +
      `${done.counts.labeled} labeled, ${done.counts.failed} failed, ${done.counts.boxes} boxes; ` +
      `${u.calls} calls, ${u.input_tokens} tokens in (${u.cached_input_tokens} cached), ${u.output_tokens} out${u.cost_usd === null ? '' : `, $${u.cost_usd.toFixed(4)}`}`,
  );
  if (done.run.outcome !== 'completed') problems.push(`the run ended ${done.run.outcome}: ${done.run.error}`);
  if (done.counts.labeled !== files.length) problems.push(`${done.counts.labeled} of ${files.length} images were labeled`);
  await page.getByRole('button', { name: 'Label all again' }).waitFor({ timeout: 15_000 });
  await shot(page, 'labeled');

  const images = (await fetch(`${api}/api/label/jobs/${id}/images`).then((r) => r.json())).images;
  const boxed = images.find((/** @type {{ boxes: unknown[] }} */ i) => i.boxes.length > 0);
  if (!boxed) problems.push('the agent drew no box at all');
  else {
    await page.goto(`${server.base}/#/datasets/label/${id}?image=${boxed.id}`, { waitUntil: 'networkidle' });
    const editor = page.locator('dialog[open]').first();
    await editor.locator('ul.boxes button').first().click();
    await shot(page, 'editor');
    await editor.getByRole('button', { name: 'Delete box' }).click();
    await editor.getByRole('button', { name: 'Save', exact: true }).click();
    await page.waitForFunction(
      async ({ url, want }) => (await fetch(url).then((r) => r.json())).images.some((/** @type {{ source: string, boxes: unknown[] }} */ i) => i.source === 'manual' && i.boxes.length === want),
      { url: `/api/label/jobs/${id}/images`, want: boxed.boxes.length - 1 },
      { timeout: 15_000 },
    );
    await editor.getByLabel('Ask the agent again').fill('Keep the boxes tight around the visible part.');
    await editor.getByRole('button', { name: `Ask ${agentName}` }).click();
    await page.waitForTimeout(1500);
    await shot(page, 'asked-again');
    done = await idle(page, id);
    if (done.run.total !== 1 || done.run.outcome !== 'completed') problems.push(`asking again: ${JSON.stringify(done.run)}`);
    await page.keyboard.press('Escape');
  }

  await page.goto(`${server.base}/#/datasets/label/${id}`, { waitUntil: 'networkidle' });
  await page.getByRole('button', { name: 'Create dataset' }).first().click();
  await shot(page, 'create-dataset');
  await page.locator('dialog[open]').getByRole('button', { name: 'Create dataset' }).click();
  await page.getByRole('button', { name: 'Open dataset' }).click({ timeout: 30_000 });
  await page.waitForURL(/#\/datasets\/ds_/, { timeout: 15_000 });
  await page.waitForLoadState('networkidle');
  await page.waitForTimeout(1500);
  await shot(page, 'dataset');
  const ds = await fetch(`${api}/api/datasets/${idIn(page, 'ds')}`).then((r) => r.json());
  console.log(`dataset: ${ds.name} at ${ds.path}: ${ds.splits.train} train, ${ds.splits.val} val, ${ds.stats.boxes} boxes`);
  if (ds.splits.train + ds.splits.val !== files.length) problems.push(`the dataset has ${ds.splits.train + ds.splits.val} of ${files.length} images`);

  const phone = await (await browser.newContext({ viewport: { width: 390, height: 844 }, colorScheme: 'light' })).newPage();
  phone.on('pageerror', (e) => problems.push(`phone pageerror: ${e.message}`));
  await phone.goto(`${server.base}/#/datasets/label/${id}`, { waitUntil: 'networkidle' });
  await phone.waitForTimeout(1500);
  await shot(phone, 'phone-job');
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
