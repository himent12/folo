// Exercise the built site without a server. Installed Chrome only, matching check-charts.ts.
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { resolve, sep } from 'node:path';
import { pathToFileURL } from 'node:url';
import { chromium, type Page } from 'playwright-core';
import { DIST_DIR, REPO_DIR } from './config.ts';
import { detectorComparison } from './detectors.ts';

const site = 'https://folo.test/';
const browser = await chromium.launch({ channel: 'chrome' });
const errors: string[] = [];

async function builtPage(width: number, javaScriptEnabled = true) {
  const page = await browser.newPage({ viewport: { width, height: 780 }, javaScriptEnabled, colorScheme: 'dark' });
  page.on('pageerror', (error) => errors.push(error.message));
  await page.route('**/*', async (route) => {
    const url = new URL(route.request().url());
    const relative = decodeURIComponent(url.pathname.slice(1));
    const path = resolve(DIST_DIR, relative, url.pathname.endsWith('/') ? 'index.html' : '');
    if (!url.href.startsWith(site) || !path.startsWith(DIST_DIR + sep)) return route.abort();
    await route.fulfill({ path });
  });
  return page;
}

async function downloadData(page: Page, extension: 'csv' | 'svg') {
  const download = page.waitForEvent('download');
  await page.locator('.detector-' + extension).click();
  const file = await download;
  assert.equal(file.suggestedFilename(), 'folo-models-v2.' + extension);
  const chunks: Buffer[] = [];
  for await (const chunk of await file.createReadStream()) chunks.push(chunk);
  return Buffer.concat(chunks).toString('utf8');
}

async function verifySettings(page: Page) {
  const records = detectorComparison();
  const failures = await page.evaluate(async (records) => {
    await document.fonts.ready;
    const figure = document.querySelector('.detector-chart')!;
    const [score, cost] = figure.querySelectorAll('select');
    const check = figure.querySelector('input')!;
    const plot = figure.querySelector('svg.detector-plot')!;
    const faults: string[] = [];
    const width = figure.getBoundingClientRect().width;
    for (const edges of [true, false]) {
      check.checked = edges;
      for (let y = 0; y < score.length; y++)
        for (let x = 0; x < cost.length; x++) {
          score.selectedIndex = y;
          cost.selectedIndex = x;
          cost.dispatchEvent(new Event('change'));
          const note = `${width}px, ${score.value}, ${cost.value}, edges=${edges}`;
          const caption = figure.querySelector('figcaption')!.textContent;
          const definition = [
            'ten box overlap',
            'at least 0.50',
            'at least 0.75',
            'up to 1,024',
            '1,024 to 9,216',
            'at least 9,216',
            'average recall',
          ];
          if (!caption.includes(definition[y])) faults.push('Incorrect score definition at ' + note);
          const labels = [...plot.querySelectorAll('text')].map((e) => e.getBoundingClientRect());
          for (let i = 0; i < labels.length; i++) {
            const a = labels[i];
            if (a.left < 0 || a.right > innerWidth) faults.push('Clipped text at ' + note);
            for (const b of labels.slice(i + 1)) {
              if (
                Math.min(a.right, b.right) - Math.max(a.left, b.left) > 1 &&
                Math.min(a.bottom, b.bottom) - Math.max(a.top, b.top) > 1
              ) {
                faults.push('Overlapping labels at ' + note);
              }
            }
          }
          if (figure.scrollWidth > figure.clientWidth + 1) faults.push('Overflow at ' + note);
          const rows = [...figure.querySelectorAll('tbody tr')];
          if (rows.length !== 4 || plot.querySelectorAll('.plot-mark').length !== 4)
            faults.push('Missing models at ' + note);
          for (const row of rows) {
            const r = records.models.find(
              (m) =>
                m.model === row.getAttribute('data-model') &&
                (m.mode === 'nms' || m.mode === (edges ? 'edges' : 'rank')),
            )!;
            const [price, result] = row.querySelectorAll('td');
            if (
              price.textContent !== r.costs[x].toFixed(x === 2 ? 3 : 2) ||
              result.textContent !== r.scores[y].toFixed(2)
            ) {
              faults.push('Incorrect comparison at ' + note);
            }
          }
        }
    }
    return faults;
  }, records);
  assert.deepEqual(failures, []);
}

try {
  for (const width of [320, 390, 639, 640, 800, 1440]) {
    const page = await builtPage(width);
    await page.goto(site + 'benchmarks/');
    await page.locator('.detector-chart').waitFor();
    await verifySettings(page);
    const dark = page.locator('img.theme-dark[src$="/accuracy-dark.svg"]');
    await dark.evaluate((img: HTMLImageElement) => img.decode());
    const file = await dark.evaluate((img: HTMLImageElement) => img.currentSrc);
    assert.ok(file.endsWith(width <= 639 ? 'accuracy-narrow-dark.svg' : 'accuracy-dark.svg'));
    const offline = page.locator('.detector-chart [download]');
    assert.equal(await offline.evaluate((link: HTMLAnchorElement) => link.href), site + 'folo-detectors.html');
    if (width === 390) {
      // A native file download bypasses Playwright's page routes. Fetch the actual
      // link target through the same file-backed route and check the complete payload.
      assert.equal(await offline.getAttribute('download'), 'folo-detectors.html');
      const html = await offline.evaluate(async (link: HTMLAnchorElement) => {
        const response = await fetch(link.href);
        if (!response.ok) throw new Error(`Offline comparison returned ${response.status}`);
        return response.text();
      });
      assert.equal(html, readFileSync(resolve(DIST_DIR, 'folo-detectors.html'), 'utf8'));
    }
    const header = page.locator('.detector-chart thead button').nth(1);
    await page.locator('.detector-cost').selectOption({ index: 0 });
    await page.locator('.detector-chart input').check();
    assert.equal(
      await page.locator('.detector-chart tbody tr[data-model="folo-n"] td').last().innerText(),
      detectorComparison()
        .models.find((m) => m.model === 'folo-n' && m.mode === 'edges')!
        .scores.at(-1)!
        .toFixed(2),
    );
    await page.locator('.detector-chart input').uncheck();
    await header.click();
    assert.equal(await page.locator('.detector-chart tbody th').first().innerText(), 'folo-n');
    await page.keyboard.press('Enter');
    assert.equal(await page.locator('.detector-chart tbody th').first().innerText(), 'YOLO26s');
    const nano = page.locator('.detector-chart tbody tr[data-model="folo-n"] button');
    await page.locator('.detector-score').selectOption('AP');
    await nano.focus();
    await page.keyboard.press('Space');
    assert.equal(await nano.getAttribute('aria-pressed'), 'true');
    const delta = page.locator('.detector-chart tbody tr[data-model="folo-s"] td small');
    assert.deepEqual(await delta.allTextContents(), ['+3.13', '+5.44']);
    const smallAP = page.locator('.detector-chart tbody tr[data-model="folo-s"] td').last();
    assert.equal(await smallAP.getAttribute('aria-label'), '45.58, difference from folo-n +5.44');
    await page.locator('.detector-chart input').check();
    assert.deepEqual(await delta.allTextContents(), ['+3.13', '+5.37']);
    await page.locator('.detector-hint button').click();
    assert.equal(await page.locator('.detector-chart tbody small').count(), 0);
    assert.equal(await smallAP.getAttribute('aria-label'), null);
    assert.ok(await nano.evaluate((button) => document.activeElement === button));
    const mark = page.locator('.detector-plot g[data-model="folo-n"] .plot-mark');
    await mark.click();
    assert.equal(await nano.getAttribute('aria-pressed'), 'true');
    assert.equal(await page.locator('.detector-plot .plot-reference').count(), 2);
    const xml = await downloadData(page, 'svg');
    assert.match(xml, /AP vs\. Download \(MB\)/);
    assert.match(xml, /folo-n  ·  reference/);
    assert.match(xml, /40\.36/);
    assert.doesNotMatch(xml, /var\(--|<script/);
    assert.ok(
      await page.evaluate((xml) => {
        const doc = new DOMParser().parseFromString(xml, 'image/svg+xml');
        const points = doc.querySelectorAll('.plot-mark');
        return (
          doc.documentElement.localName === 'svg' &&
          points.length === 4 &&
          !!points[0].getAttribute('fill') &&
          doc.querySelectorAll('.plot-reference').length === 2
        );
      }, xml),
    );
    await mark.click();
    assert.equal(await page.locator('.detector-plot .plot-reference').count(), 0);
    await page.locator('.detector-chart input').uncheck();
    const csv = await downloadData(page, 'csv');
    assert.equal(csv.trim().split('\r\n').length, 5);
    assert.match(csv, /"folo-n","DFL-Rank","40.14"/);
    await page.locator('.theme-toggle').click();
    assert.equal(await page.locator('html').getAttribute('data-theme'), 'light');
    const picture = page.locator('img.theme-light[src$="/accuracy-light.svg"]');
    assert.ok(await picture.isVisible());
    await picture.evaluate((img: HTMLImageElement) => img.decode());
    const selected = await picture.evaluate((img: HTMLImageElement) => img.currentSrc);
    assert.ok(selected.endsWith(width <= 639 ? 'accuracy-narrow-light.svg' : 'accuracy-light.svg'));
    await page.goto(site);
    const chart = page.locator('.detector-chart');
    await chart.evaluate((node) => {
      node.closest('details')!.open = true;
    });
    await chart.waitFor();
    assert.equal(await chart.locator('tbody tr').count(), 4);
    assert.ok(
      await chart.evaluate(
        (el) => el.getBoundingClientRect().width >= 280 && el.scrollWidth <= el.clientWidth + 1,
      ),
    );
    assert.equal(
      await chart.locator('[download]').evaluate((link: HTMLAnchorElement) => link.href),
      site + 'folo-detectors.html',
    );
    await page.close();
  }
  const offlineUrl = pathToFileURL(resolve(DIST_DIR, 'folo-detectors.html')).href;
  const offline = await browser.newPage({ viewport: { width: 380, height: 810 }, offline: true });
  offline.on('pageerror', (e) => errors.push(e.message));
  const resources: string[] = [];
  offline.on('request', (request) => {
    if (request.url() !== offlineUrl && !request.url().startsWith('data:')) resources.push(request.url());
  });
  await offline.goto(offlineUrl);
  await verifySettings(offline);
  assert.equal(await offline.locator('[download]').count(), 0);
  const saved = await downloadData(offline, 'svg');
  assert.match(saved, /AR100 vs\. p90 \(ms\)/);
  assert.match(saved, /512 calls on 64 photos/);
  assert.match(saved, /SEBF and DFL-Rank at IoU 0\.78/);
  assert.ok(!saved.includes('+ edges'));
  const table = await downloadData(offline, 'csv');
  assert.match(table, /i7-14700KF P-core 1 thread p90/);
  assert.match(table, /"folo-n","DFL-Rank","40.14"/);
  assert.deepEqual(resources, []);
  await offline.close();

  const staticFile = await browser.newPage({ javaScriptEnabled: false, offline: true });
  for (const width of [390, 900]) {
    await staticFile.setViewportSize({ width, height: 800 });
    for (const colorScheme of ['dark', 'light'] as const) {
      await staticFile.emulateMedia({ colorScheme });
      await staticFile.goto(offlineUrl);
      const image = staticFile.locator('img[data-detectors]');
      const src = await image.evaluate(async (img: HTMLImageElement) => {
        await img.decode();
        return img.currentSrc;
      });
      const suffix = (width <= 639 ? 'narrow-' : '') + colorScheme;
      const source = resolve(REPO_DIR, 'docs/img/charts/models-v2-' + suffix + '.svg');
      assert.equal(src, 'data:image/svg+xml;base64,' + readFileSync(source).toString('base64'));
    }
  }
  await staticFile.close();

  const page = await builtPage(390, false);
  await page.goto(site + 'benchmarks/');
  assert.equal(await page.locator('.detector-chart').count(), 0);
  const fallback = page.locator('img.theme-dark[src$="models-v2-dark.svg"]');
  assert.ok(await fallback.isVisible());
  assert.ok(
    await fallback.evaluate(
      (img: HTMLImageElement) => img.currentSrc.endsWith('models-v2-narrow-dark.svg') && img.naturalWidth > 0,
    ),
  );
  await page.close();
  assert.deepEqual(errors, []);
  console.log(
    'Detector comparison passed at six widths, including sorting, SVG, CSV, offline use and static fallback.',
  );
} finally {
  await browser.close();
}
