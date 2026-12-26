// Load-fault recovery checks on the production build (part of `npm run qa`; runs on shard 1 in CI).
//   node scripts/load-faults.mjs [--dist dir] [--base url] [--only case,...] [--delay regex=ms] [--retry-wait ms] [--verbose]
import { mkdtempSync, rmSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join, resolve } from 'node:path';
import { isMain, launchBrowser, opt, rootFrom, serveVite } from './entries.mjs';

/** What the reference `sheets` (`/assets/<name>-<hash>.css`) of screen `title` lacks (`<title>-*.css` and `shared-*.css`). @param {string} title @param {string[]} sheets */
export const referenceGaps = (title, sheets) => [`${title}-*.css`, 'shared-*.css'].filter((n) => !sheets.some((s) => new RegExp(`/assets/${n.slice(0, -6)}-[^/]+\\.css$`).test(s)));

if (isMain(import.meta.url)) {
  const root = rootFrom(import.meta.url), args = process.argv.slice(2), shard = process.env.FOLO_QA_SHARD;
  if (shard && !shard.startsWith('1/')) (console.log(`Load faults: run by shard 1, not ${shard}.`), process.exit(0));

  const SCREENS = [{ hash: '#/', title: 'Overview' }, { hash: '#/settings', title: 'Settings' }];
  const overviewCss = (/** @type {string} */ u) => /\/assets\/Overview-[^/]+\.css$/.test(u);
  /** @type {{ name: string, pick: (url: string) => boolean, fails: number, asked: number, first: 'shows' | 'says' | 'any', gone?: boolean }[]} */
  const CASES = [
    { name: 'stylesheet', pick: (u) => /\/assets\/[^/]+\.css$/.test(u) && !/\/assets\/(?:index|Overview)-[^/]+\.css$/.test(u), fails: 1, asked: 2, first: 'any' },
    { name: 'screen-css', pick: overviewCss, fails: 1, asked: 2, first: 'says' },
    { name: 'screen-css-gone', pick: overviewCss, fails: Infinity, asked: 2, first: 'says', gone: true },
    { name: 'mock', pick: (u) => /\/assets\/mock-[^/]+\.js$/.test(u), fails: 2, asked: 3, first: 'shows' },
  ];

  const watchSheets = () => {
    /** @type {WeakMap<Element, 'load' | 'error'>} */ const sheets = new WeakMap();
    /** @type {Record<string, string[]>} */ const atShow = {};
    /** @type {Record<string, true>} */ const said = {};
    const applies = (/** @type {HTMLLinkElement} */ l) => l.sheet !== null && !l.disabled && !l.sheet.disabled && (!l.media || matchMedia(l.media).matches);
    Object.defineProperties(window, { __sheets: { value: sheets }, __applies: { value: applies }, __atShow: { value: atShow }, __said: { value: said } });
    for (const outcome of /** @type {const} */ (['load', 'error']))
      document.addEventListener(outcome, (e) => { if (e.target instanceof HTMLLinkElement && e.target.rel === 'stylesheet') sheets.set(e.target, outcome); }, true);
    new MutationObserver(() => {
      const title = document.querySelector('.page h1')?.textContent?.trim();
      if (!title) return;
      if (!(title in said) && document.body?.innerText.includes('Could not load this screen')) said[title] = true;
      if (!(title in atShow)) atShow[title] = /** @type {HTMLLinkElement[]} */ ([...document.querySelectorAll('link[rel=stylesheet]')]).filter((l) => sheets.get(l) === 'load' && applies(l)).map((l) => new URL(l.href).pathname);
    }).observe(document, { childList: true, subtree: true, characterData: true });
  };

  const state = (/** @type {import('playwright-core').Page} */ page) => page.evaluate(() => {
    const links = /** @type {HTMLLinkElement[]} */ ([...document.querySelectorAll('link[rel=stylesheet]')]), w = /** @type {any} */ (window);
    const outcome = /** @type {WeakMap<Element, 'load' | 'error'>} */ (w.__sheets), applies = /** @type {(l: HTMLLinkElement) => boolean} */ (w.__applies);
    const path = (/** @type {HTMLLinkElement} */ l) => new URL(l.href).pathname, title = document.querySelector('.page h1')?.textContent?.trim() ?? '';
    return {
      title, failed: document.body.innerText.includes('Could not load this screen'), said: title in w.__said, conn: document.querySelector('.conn .label')?.textContent?.trim() ?? '',
      sheets: [...new Set(links.filter((l) => outcome.get(l) === 'load' && applies(l)).map(path))], dead: links.filter((l) => outcome.get(l) === 'error').map(path),
      loading: links.filter((l) => !outcome.has(l)).map(path), inert: links.filter((l) => outcome.get(l) === 'load' && !applies(l)).map(path),
    };
  });

  /** @param {import('playwright-core').Page} page @param {(s: Awaited<ReturnType<typeof state>>) => boolean} ok @param {string} [orError] */
  async function until(page, ok, orError, ms = 15_000) {
    let s = await state(page);
    for (const end = Date.now() + ms; Date.now() < end; ) {
      s = await state(page);
      if (ok(s) || (orError !== undefined && s.failed && s.title === orError)) return s;
      await page.waitForTimeout(100);
    }
    return s;
  }
  const showing = (/** @type {string} */ title) => (/** @type {Awaited<ReturnType<typeof state>>} */ s) => s.title === title && !s.failed && s.conn === 'Demo data';
  const ordered = (/** @type {string[]} */ sheets) => sheets.filter((f) => /\/assets\/(index|shared|Overview|Settings)-[^/]+\.css$/.test(f));
  async function retryIfThere(/** @type {import('playwright-core').Page} */ page, ms = 5_000) {
    const button = page.getByRole('button', { name: 'Retry' }).first();
    for (const end = Date.now() + ms; Date.now() < end; ) {
      if ((await button.count()) === 0) return false;
      try { await button.click({ timeout: Math.max(1, Math.min(1_000, end - Date.now())) }); return true; }
      catch (e) { if (!(e instanceof Error && e.name === 'TimeoutError')) throw e; }
    }
    return false;
  }

  const given = opt(args, '--base'), dist = opt(args, '--dist'), delayArg = opt(args, '--delay');
  const delay = delayArg ? { re: new RegExp(delayArg.slice(0, delayArg.lastIndexOf('='))), ms: Number(delayArg.slice(delayArg.lastIndexOf('=') + 1)) } : null;
  if (delay && !(delay.ms >= 0)) throw new Error(`--delay ${delayArg}: expected <regex>=<ms>`);
  const retryWaitArg = opt(args, '--retry-wait'), retryWait = Number(retryWaitArg ?? 0);
  if (!(retryWait >= 0)) throw new Error(`--retry-wait ${retryWaitArg}: expected <ms>`);
  const only = opt(args, '--only')?.split(',');
  /** @type {string[]} */ const problems = [];
  /** @type {{ base: string, close(): Promise<void> } | undefined} */ let server;
  /** @type {import('playwright-core').Browser | undefined} */ let browser;
  let made = '';

  /** @param {import('playwright-core').Browser} b @param {(ctx: import('playwright-core').BrowserContext, page: import('playwright-core').Page) => Promise<void>} fn */
  async function withWatched(b, fn) {
    const ctx = await b.newContext();
    try { await ctx.addInitScript(watchSheets); await fn(ctx, await ctx.newPage()); } finally { await ctx.close(); }
  }

  try {
    let base = given?.replace(/\/$/, '');
    if (!base) {
      if (!dist) made = mkdtempSync(join(tmpdir(), 'folo-load-faults-'));
      server = await serveVite({ root, port: 5197, prod: true, outDir: dist ? resolve(dist) : made, build: !dist });
      base = server.base;
    }
    browser = await launchBrowser();

    if (!only || only.includes('tool-chunks')) await withWatched(browser, async (ctx, page) => {
      // Exclude intentional idle preloads. A cold Overview should not pay for unrelated tools.
      await ctx.addInitScript(() => Object.defineProperty(navigator, 'connection', { value: { saveData: true } }));
      const tools = new Set();
      page.on('request', (request) => {
        const match = /\/assets\/(video-tools|bench-dialogs)-[^/]+\.js$/.exec(new URL(request.url()).pathname);
        if (match) tools.add(match[1]);
      });
      await page.goto(`${base}/?mock=1#/`);
      for (const [hash, title, expected] of [
        ['#/', 'Overview', ''], ['#/playground', 'Playground', 'video-tools'],
        ['#/benchmarks', 'Benchmarks', 'bench-dialogs,video-tools'],
      ]) {
        if (hash !== '#/') await page.evaluate((h) => (location.hash = h), hash);
        const ready = showing(title);
        if (!ready(await until(page, ready))) throw new Error(`Tool chunks: ${title} did not open`);
        const got = [...tools].sort().join(',');
        if (got !== expected) problems.push(`${title}: expected tool chunks [${expected}], got [${got}]`);
      }
    });

    /** @type {Record<string, string[]>} */ const clean = {}, cleanOrder = {};
    for (const sc of SCREENS) await withWatched(browser, async (_ctx, page) => {
      await page.goto(`${base}/?mock=1${sc.hash}`);
      const s = await until(page, showing(sc.title));
      if (!showing(sc.title)(s)) throw new Error(`a clean load of ${sc.hash} never showed: ${JSON.stringify(s)}`);
      const at = await page.evaluate((t) => /** @type {any} */ (window).__atShow[t], sc.title);
      if (!at?.length) throw new Error(`a clean load of ${sc.hash}: no stylesheet loaded when it showed`);
      const gaps = referenceGaps(sc.title, at);
      if (gaps.length) throw new Error(`a clean load of ${sc.hash}: ${gaps.join(' and ')} had not loaded when it showed (${at.join(', ')})`);
      clean[sc.hash] = at;
    });
    await withWatched(browser, async (_ctx, page) => {
      await page.goto(`${base}/?mock=1${SCREENS[0].hash}`);
      for (const [i, sc] of SCREENS.entries()) {
        if (i > 0) await page.evaluate((h) => (location.hash = h), sc.hash);
        const s = await until(page, (x) => showing(sc.title)(x) && clean[sc.hash].every((f) => x.sheets.includes(f)));
        if (!showing(sc.title)(s)) throw new Error(`a clean load of ${sc.hash} never showed: ${JSON.stringify(s)}`);
        cleanOrder[sc.hash] = ordered(s.sheets);
      }
    });

    for (const c of CASES) {
      if (only && !only.includes(c.name)) continue;
      await withWatched(browser, async (ctx, page) => {
        /** @type {string[]} */ const errors = [];
        page.on('pageerror', (e) => errors.push(e.message));
        const outcomes = { finished: 0, failed: 0 };
        let failed = '', asked = 0;
        const ofFailed = (/** @type {import('playwright-core').Request} */ r) => failed !== '' && new URL(r.url()).pathname === failed;
        page.on('requestfinished', (r) => ofFailed(r) && outcomes.finished++);
        page.on('requestfailed', (r) => ofFailed(r) && outcomes.failed++);
        if (args.includes('--verbose')) {
          page.on('requestfailed', (r) => console.log(`    x ${new URL(r.url()).pathname} ${r.failure()?.errorText} (${r.resourceType()})`));
          page.on('requestfinished', (r) => /\/assets\//.test(r.url()) && console.log(`    ok ${new URL(r.url()).pathname} (${r.resourceType()})`));
          page.on('console', (m) => console.log(`    console.${m.type()}: ${m.text()}`));
        }
        await ctx.route((u) => u.pathname.startsWith('/assets/'), async (route) => {
          const url = new URL(route.request().url()).pathname;
          if (!failed && c.pick(url)) failed = url;
          if (url !== failed) { if (delay?.re.test(url)) await new Promise((later) => setTimeout(later, delay.ms)); return route.continue(); }
          return ++asked <= c.fails ? route.abort('connectionreset') : route.continue();
        });
        const log = [`${c.name}:`], say = (/** @type {string} */ m) => log.push(`  ${m}`), fail = (/** @type {string} */ m) => (problems.push(`${c.name}: ${m}`), say(`FAIL ${m}`));

        await page.goto(`${base}/?mock=1${SCREENS[0].hash}`);
        await page.evaluate(() => Object.defineProperty(window, '__faults', { value: true }));
        for (const [i, sc] of SCREENS.entries()) {
          if (i > 0) await page.evaluate((h) => (location.hash = h), sc.hash);
          let s = await until(page, showing(sc.title), sc.title);
          if (i === 0 && c.first === 'says' && !s.failed && !s.said) fail(`${sc.hash} did not say it could not load while ${failed} failed (as main does)`);
          if (s.failed && !(i === 0 && c.first !== 'shows')) fail(`${sc.hash} said it could not load: ${await page.evaluate(() => document.querySelector('main')?.textContent?.replace(/\s+/g, ' ').slice(0, 300))}`);
          if (s.failed && c.gone) { say(`${sc.hash}: "Could not load this screen" (${failed} gone, asked ${asked} time(s)), as on main`); continue; }
          if (s.failed) {
            if (retryWait) await page.waitForTimeout(retryWait);
            const clicked = await retryIfThere(page);
            say(`${sc.hash}: "Could not load this screen" (${failed} failed ${asked} time(s)); ${clicked ? 'Retry' : 'no Retry left to click (the error went away: the screen was loaded again meanwhile)'}`);
          } else if (s.said) say(`${sc.hash}: "Could not load this screen" for a moment, gone before the first look (the screen was loaded again meanwhile)`);
          const want = clean[sc.hash].filter((f) => !(c.gone && f === failed));
          s = await until(page, (x) => showing(sc.title)(x) && want.every((f) => x.sheets.includes(f)));
          if (!showing(sc.title)(s)) fail(`${sc.hash} did not show: title "${s.title}", load error ${s.failed}, footer "${s.conn}"`);
          const missing = want.filter((x) => !s.sheets.includes(x)), order = ordered(s.sheets), inOrder = cleanOrder[sc.hash].filter((f) => order.includes(f));
          if (missing.length) fail(`${sc.hash} without ${missing.map((x) => (s.inert.includes(x) ? `${x} (loaded, does not apply)` : x)).join(', ')}`);
          if (order.filter((f) => inOrder.includes(f)).join() !== inOrder.join()) fail(`${sc.hash}: stylesheets in the order ${order.join(', ')}; a clean load: ${inOrder.join(', ')}`);
          const dead = s.dead.filter((x) => !(c.gone && x === failed));
          if (dead.length) fail(`${sc.hash} has a failed stylesheet link: ${dead.join(', ')}`);
          if (showing(sc.title)(s) && !missing.length && !dead.length) say(`${sc.hash}: shown with every stylesheet it needs${c.gone ? ' but the one gone' : ''}, in order, footer "${s.conn}" (${s.loading.length} other(s) still loading)`);
        }
        if (failed) {
          const end = await state(page), css = failed.endsWith('.css');
          if (c.gone) { if (outcomes.finished > 0 || (css && end.sheets.includes(failed))) fail(`${failed} loaded, but it is gone for good`); }
          else if (outcomes.finished === 0) fail(`${failed} never loaded (${outcomes.failed} request(s) failed)`);
          else if (css && !end.sheets.includes(failed)) fail(`${failed} loaded, but no link of it has and applies (${end.loading.includes(failed) ? 'still loading' : end.inert.includes(failed) ? 'loaded, does not apply' : 'not linked'})`);
        }
        if (!failed) fail('the request to fail was never made');
        else if (asked < c.asked) fail(`${failed} asked for ${asked} time(s), expected at least ${c.asked} (the retry never went out)`);
        else say(`${failed} asked for ${asked} time(s), ${Math.min(asked, c.fails)} failed`);
        if (!(await page.evaluate(() => '__faults' in window))) fail('the page reloaded');
        if (errors.length) fail(`uncaught: ${errors.join(' | ')}`);
        console.log(log.join('\n'));
      });
    }
  } finally {
    await browser?.close().catch((e) => console.error(`load-faults: closing the browser: ${e}`));
    await server?.close().catch((e) => console.error(`load-faults: closing the server: ${e}`));
    if (made) rmSync(made, { recursive: true, force: true });
  }
  if (problems.length) (console.error(`LOAD FAULTS: ${problems.length} problem(s)\n${problems.join('\n')}`), (process.exitCode = 1));
  else console.log('Load faults: Studio recovered from every case.');
}
