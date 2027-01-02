// Memory check on the production build in a real browser (part of `npm run qa`; runs on shard 2 in CI).
import { mkdtempSync, rmSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join, resolve } from 'node:path';
import { check, isMain, launchBrowser, opt, rootFrom, serveVite } from './entries.mjs';

const WARM = 2, COUNTED = 5, PER_VISIT = 300, JOB = '#/datasets/label/lb_7c21', REST = '#/nothing-here';

/** @param {string} name @param {number[]} nodes */
export function leakProblem(name, nodes) {
  const seen = nodes.slice(WARM - 1), slopes = seen.flatMap((n, i) => seen.slice(i + 1).map((later, k) => (later - n) / (k + 1))).sort((a, b) => a - b);
  const each = Math.round(slopes[slopes.length >> 1]);
  return each > PER_VISIT ? `${name}: a visit leaves ${each} DOM nodes behind (${nodes.join(', ')}), at most ${PER_VISIT} expected` : '';
}

if (isMain(import.meta.url)) {
  const root = rootFrom(import.meta.url), args = process.argv.slice(2), shard = process.env.FOLO_QA_SHARD;
  if (shard && !/^2\/|^1\/1$/.test(shard)) (console.log(`Leaks: run by shard 2, not ${shard}.`), process.exit(0));
  /** @typedef {import('playwright-core').Page} Page */
  const shown = (/** @type {Page} */ page, /** @type {string} */ sel) => page.waitForFunction((s) => { const all = [...document.querySelectorAll(s)]; return all.length > 0 && all.every((el) => el.querySelector('img.loaded')); }, sel);
  const CASES = [
    { name: 'grid', hash: JOB, use: async (/** @type {Page} */ page) => { await shown(page, '.cell .dsimg'); await page.evaluate(() => scrollTo(0, document.documentElement.scrollHeight)); await page.waitForFunction(() => !document.querySelector('[data-i="0"]')); await shown(page, '.cell .dsimg'); } },
    { name: 'editor', hash: `${JOB}?image=1`, use: (/** @type {Page} */ page) => shown(page, 'dialog.label-editor .canvas') },
  ];
  const given = opt(args, '--base'), dist = opt(args, '--dist'), only = opt(args, '--only')?.split(','), problems = [];
  check(!only || only.every((n) => CASES.some((c) => c.name === n)), `--only ${only}: expected ${CASES.map((c) => c.name).join(', ')}`);
  let server, browser, made = '';
  try {
    let base = given?.replace(/\/$/, '');
    if (!base) { if (!dist) made = mkdtempSync(join(tmpdir(), 'folo-leaks-')); server = await serveVite({ root, port: 5196, prod: true, outDir: dist ? resolve(dist) : made, build: !dist }); base = server.base; }
    browser = await launchBrowser();
    for (const c of CASES.filter((x) => !only || only.includes(x.name))) {
      const ctx = await browser.newContext({ viewport: { width: 1280, height: 480 } }), page = await ctx.newPage(), cdp = await ctx.newCDPSession(page);
      page.on('pageerror', (e) => problems.push(`${c.name}: uncaught ${e.message}`));
      const go = (/** @type {string} */ hash) => page.evaluate((h) => { location.hash = h; }, hash);
      const count = async () => { await cdp.send('HeapProfiler.collectGarbage'); return (await cdp.send('Memory.getDOMCounters')).nodes; };
      const nodes = /** @type {number[]} */ ([]);
      await page.goto(`${base}/?mock=1${REST}`);
      for (let i = 0; i < WARM + COUNTED; i++) {
        const step = async (/** @type {string} */ what, /** @type {() => Promise<unknown>} */ fn) => { try { await fn(); } catch (e) { throw new Error(`${c.name}, visit ${i + 1}: ${what}: ${e instanceof Error ? e.message : e}`); } };
        await go(c.hash); await step('its images did not show', () => c.use(page));
        await go(REST); await step('the page did not go', () => page.waitForFunction(() => !document.querySelector('.cell, dialog.label-editor')));
        let n = await count();
        for (const end = Date.now() + 5_000; Date.now() < end; ) { await page.waitForTimeout(50); const again = await count(); if (again === n) break; n = again; }
        nodes.push(n);
      }
      const problem = leakProblem(c.name, nodes); if (problem) problems.push(problem);
      if (args.includes('--verbose') || !problem) console.log(`${c.name}: ${nodes.join(', ')} DOM nodes after each visit`);
      await ctx.close();
    }
  } finally {
    await browser?.close().catch((e) => console.error(`leaks: closing the browser: ${e}`));
    await server?.close().catch((e) => console.error(`leaks: closing the server: ${e}`));
    if (made) rmSync(made, { recursive: true, force: true });
  }
  if (problems.length) (console.error(`LEAKS: ${problems.length} problem(s)\n${problems.join('\n')}`), (process.exitCode = 1));
  else console.log('Leaks: the labeling pages are freed when they are left.');
}
