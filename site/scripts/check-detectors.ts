// Exercise the built site without a server, using the same browser as check-charts.ts.
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { resolve, sep } from 'node:path';
import { pathToFileURL } from 'node:url';
import { chromium, type Page } from 'playwright-core';
import { DIST_DIR, REPO_DIR } from './config.ts';
import { detectorComparison } from './detectors.ts';

const site = 'https://folo.test/';
const browser = await chromium.launch(process.env.FOLO_SHOOT_BROWSER === 'chromium' ? {} : { channel: 'chrome' });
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

// Nearly level points can hide a small difference. Check the visible labels and accessible description.
async function checkMatchup(page: Page, xml: string, expected: string[]) {
  const { desc, labels } = await page.evaluate((xml) => {
    const doc = new DOMParser().parseFromString(xml, 'image/svg+xml');
    const desc = doc.querySelector('svg > desc')!.textContent;
    const labels = Array.from(doc.querySelectorAll('svg > text'), (el) => el.textContent);
    return { desc, labels };
  }, xml);
  for (const value of expected) {
    assert.ok(desc.includes(value), 'Missing from SVG description: ' + value);
    assert.ok(labels.some((label) => label.includes(value)), 'Missing from visible SVG: ' + value);
  }
}

async function verifySettings(page: Page) {
  const records = detectorComparison();
  const failures = await page.evaluate(async (records) => {
    await document.fonts.ready;
    const figure = document.querySelector('.detector-chart')!;
    const [score, cost, head] = figure.querySelectorAll('select');
    const check = figure.querySelector('input')!;
    const plot = figure.querySelector('svg.detector-plot')!;
    plot.scrollIntoView({ block: 'center', behavior: 'instant' });
    const faults: string[] = [];
    const { width, left, right } = figure.getBoundingClientRect();
    for (const mode of ['e2e', 'nms']) {
      head.value = mode;
      for (const edges of [true, false]) {
        check.checked = edges;
        for (let y = 0; y < score.length; y++)
          for (let x = 0; x < cost.length; x++) {
            score.selectedIndex = y;
            cost.selectedIndex = x;
            cost.dispatchEvent(new Event('change'));
            const note = `${width}px, ${score.value}, ${cost.value}, head=${mode}, edges=${edges}`;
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
            if (!caption.includes(mode === 'nms' ? 'NMS at IoU 0.70' : 'default end-to-end head'))
              faults.push('Incorrect YOLO26 method at ' + note);
            if (caption.includes('variation between rounds') !== (x >= 3)) faults.push('Timing caveat at ' + note);
            const marks = [...plot.querySelectorAll('.plot-mark')];
            for (const mark of marks) {
              const rect = mark.getBoundingClientRect();
              const hit = document.elementFromPoint(rect.left + rect.width / 2, rect.top + rect.height / 2);
              const model = mark.closest('[data-model]')!;
              if (hit?.closest('[data-model]') !== model)
                faults.push('Wrong target for ' + model.getAttribute('data-model') + ' at ' + note);
            }
            const labels = [...plot.querySelectorAll('text')].map((e) => e.getBoundingClientRect());
            const points = marks.map((e) => e.getBoundingClientRect());
            for (let i = 0; i < labels.length; i++) {
              const a = labels[i];
              if (a.left < left || a.right > right) faults.push('Clipped text at ' + note);
              for (const b of [...labels.slice(i + 1), ...points]) {
                if (
                  Math.min(a.right, b.right) - Math.max(a.left, b.left) > 1 &&
                  Math.min(a.bottom, b.bottom) - Math.max(a.top, b.top) > 1
                ) {
                  faults.push('Label overlaps another label or a mark at ' + note);
                }
              }
            }
            if (figure.scrollWidth > figure.clientWidth + 1) faults.push('Overflow at ' + note);
            const rows = [...figure.querySelectorAll('tbody tr')];
            if (rows.length !== 4 || marks.length !== 4) faults.push('Missing models at ' + note);
            for (const row of rows) {
              const r = records.models.find(
                (m) =>
                  m.model === row.getAttribute('data-model') &&
                  m.mode === (m.folo ? (edges ? 'edges' : 'rank') : mode),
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
    const matchup = page.locator('.detector-matchup strong');
    const head = page.getByRole('combobox', { name: 'YOLO26 head' });
    assert.equal(await head.inputValue(), 'e2e');
    assert.deepEqual(await matchup.allTextContents(), ['Nano +0.08 AP', 'Small −2.00 AP']);
    await page.locator('.detector-cost').selectOption('Median (ms)');
    const yolo = page.locator('.detector-chart tbody tr[data-model="yolo26n"] td');
    assert.deepEqual(await yolo.allTextContents(), ['69.69', '40.28']);
    await head.selectOption('nms');
    assert.deepEqual(await matchup.allTextContents(), ['Nano −0.53 AP', 'Small −2.77 AP']);
    assert.deepEqual(await yolo.allTextContents(), ['69.05', '40.89']);
    await page.locator('.detector-edges input').uncheck();
    assert.deepEqual(await matchup.allTextContents(), ['Nano −0.75 AP', 'Small −2.92 AP']);
    await head.selectOption('e2e');
    assert.deepEqual(await matchup.allTextContents(), ['Nano −0.14 AP', 'Small −2.15 AP']);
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
    const nanoPlot = page.locator('.detector-plot g[data-model="folo-n"]');
    await page.locator('.detector-score').selectOption('AP');
    await nano.focus();
    await page.keyboard.press('Space');
    await page.keyboard.press('Space');
    await header.hover();
    assert.ok(await nanoPlot.evaluate((el) => el.classList.contains('is-highlighted')));
    await page.keyboard.press('Space');
    assert.equal(await nano.getAttribute('aria-pressed'), 'true');
    const row = page.locator('.detector-chart tbody tr[data-model="folo-n"]');
    await row.hover();
    const tint = await row.evaluate((el) => {
      const cells = [...el.children].map((cell) => getComputedStyle(cell).backgroundColor);
      return { cells, row: getComputedStyle(el).backgroundColor };
    });
    assert.ok(tint.cells.every((fill) => fill === 'rgba(0, 0, 0, 0)'));
    await header.hover();
    assert.equal(await row.evaluate((el) => getComputedStyle(el).backgroundColor), tint.row);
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
    const mark = nanoPlot.locator('.plot-mark');
    await mark.click();
    assert.equal(await nano.getAttribute('aria-pressed'), 'true');
    assert.equal(await page.locator('.detector-plot .plot-reference').count(), 2);
    const xml = await downloadData(page, 'svg');
    assert.match(xml, /AP vs\. Download \(MB\)/);
    assert.match(xml, /folo-n  ·  reference/);
    assert.match(xml, /YOLO26n, NMS, AP 40\.89 COCO points/);
    assert.match(xml, /folo-n \(reference\), DFL-Rank \+ edges, AP 40\.36 COCO points, Download \(MB\) 1\.80/);
    assert.doesNotMatch(xml, /var\(--|<script/);
    await checkMatchup(page, xml, [
      'FOLO v2 + edges vs. YOLO26 NMS', 'Nano −0.53 AP', 'Small −2.77 AP', 'NMS at IoU 0.70',
    ]);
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
    assert.match(
      csv,
      /"Accuracy confidence","Latency confidence","Latency batch size","Latency images","Timed calls"/,
    );
    for (const line of csv.trim().split('\r\n').slice(1)) {
      const selection = line.startsWith('"folo-') ? '"SEBF","0.78"' : '"None","0.7"';
      assert.ok(line.includes(selection + ',"300","640x640"'));
      assert.ok(line.endsWith('"640x640","FP32","COCO val2017","5000","0.001","0.25","1","64","512"'));
    }
    // These two centers are less than one pixel apart. The standalone figure
    // must keep both marks visible after it leaves the original document.
    await page.locator('.detector-score').selectOption('AP small');
    await page.locator('.detector-cost').selectOption('GFLOPs');
    const close = await downloadData(page, 'svg');
    if (width === 390) assert.equal(await downloadData(page, 'svg'), close);
    // The table should sort independently of label placement in the plot.
    await header.click();
    const sorted = await downloadData(page, 'svg');
    await checkMatchup(page, sorted, ['FOLO v2 vs. YOLO26 NMS', 'Nano −0.05 AP small', 'Small −4.67 AP small']);
    assert.ok(
      await page.evaluate(([before, after]) => {
        const parse = (xml: string) => new DOMParser().parseFromString(xml, 'image/svg+xml');
        const doc = parse(before), reordered = parse(after);
        const order = (svg: Document) =>
          [...svg.querySelectorAll('svg > text')]
            .map((t) => t.textContent)
            .filter((s) => /^(folo-|YOLO26)[ns]$/.test(s))
            .join(',');
        const labels = (svg: Document) =>
          [...svg.querySelectorAll('[data-model] text')].map((t) => t.outerHTML).join('');
        const halves = [...doc.querySelectorAll('[clip-path]')];
        return (
          order(doc) === 'YOLO26s,folo-s,folo-n,YOLO26n' &&
          order(reordered) === 'YOLO26n,folo-n,folo-s,YOLO26s' &&
          labels(doc) === labels(reordered) &&
          halves.length >= 2 &&
          halves.every((g) => !!doc.getElementById(g.getAttribute('clip-path')!.slice(5, -1)))
        );
      }, [close, sorted]),
    );
    await page.locator('.detector-cost').selectOption('Median (ms)');
    assert.match(await downloadData(page, 'svg'), /variation between rounds/);
    await page.locator('.theme-toggle').click();
    assert.equal(await page.locator('html').getAttribute('data-theme'), 'light');
    const picture = page.locator('img.theme-light[src$="/accuracy-light.svg"]');
    assert.ok(await picture.isVisible());
    await picture.evaluate((img: HTMLImageElement) => img.decode());
    const selected = await picture.evaluate((img: HTMLImageElement) => img.currentSrc);
    assert.ok(selected.endsWith(width <= 639 ? 'accuracy-narrow-light.svg' : 'accuracy-light.svg'));
    if (width === 390) {
      const light = await downloadData(page, 'svg');
      const paper = (xml: string) => xml.match(/<rect [^>]*fill="([^"]+)"/)?.[1];
      assert.ok(paper(light) && paper(xml) && paper(light) !== paper(xml));
      await page.emulateMedia({ media: 'print' });
      assert.ok(await page.locator('.detector-chart').isHidden());
      assert.ok(await page.locator('.detector-fallback img.theme-light').isVisible());
      await page.emulateMedia({ media: 'screen' });
    }
    await page.goto(site);
    const downloads = page.locator('.l-numbers table').first();
    assert.ok(await downloads.evaluate((table) => {
      const frame = table.parentElement!;
      return frame.scrollWidth <= frame.clientWidth + 1;
    }), 'Model settings and times should fit at ' + width);
    assert.deepEqual(await downloads.locator('tbody tr').evaluateAll(
      (rows) => rows.map((row) => Array.from(row.children, (cell) => cell.textContent)),
    ), [
      ['folo-n', 'On', '40.36', '49.96'],
      ['folo-n', 'Off', '40.14', '49.79'],
      ['folo-s', 'On', '45.73', '154.83'],
      ['folo-s', 'Off', '45.58', '154.97'],
    ]);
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
  assert.deepEqual(await offline.locator('.detector-matchup strong').allTextContents(), [
    'Nano +0.08 AP', 'Small −2.00 AP',
  ]);
  await offline.locator('.detector-cost').selectOption('Median (ms)');
  const endToEnd = await downloadData(offline, 'svg');
  await checkMatchup(offline, endToEnd, [
    'FOLO v2 + edges vs. YOLO26 end-to-end', 'Nano +0.08 AP', 'Small −2.00 AP', 'default end-to-end head',
  ]);
  assert.doesNotMatch(endToEnd, /IoU 0\.70/);
  assert.match(endToEnd, /YOLO26n, End-to-end, AP 40\.28 COCO points, Median \(ms\) 69\.69/);
  assert.match(endToEnd, /YOLO26s, End-to-end, AP 47\.73 COCO points, Median \(ms\) 216\.83/);
  const full = await downloadData(offline, 'csv');
  assert.match(full, /"yolo26n","End-to-end","40\.28"[^\r\n]*"None","","300"/);
  assert.match(full, /"yolo26s","End-to-end","47\.73"[^\r\n]*"None","","300"/);
  // Exercise the longest pair of labels with the longest head name and a latency footnote.
  await offline.locator('.detector-score').selectOption('AP medium');
  const widest = await downloadData(offline, 'svg');
  await verifySettings(offline);
  assert.equal(await offline.locator('[download]').count(), 0);
  const saved = await downloadData(offline, 'svg');
  assert.match(saved, /AR100 vs\. p90 \(ms\)/);
  const downloaded = await browser.newPage({ viewport: { width: 320, height: 640 }, offline: true });
  await downloaded.goto('data:image/svg+xml,' + encodeURIComponent(saved));
  const frame = await downloaded.locator('svg').boundingBox();
  assert.ok(frame && frame.width === 320 && frame.height === 320);
  await downloaded.goto('data:image/svg+xml,' + encodeURIComponent(widest));
  const collisions = await downloaded.locator('svg').evaluate((svg: SVGSVGElement) => {
    const bounds = svg.getBoundingClientRect();
    const labels = [...svg.querySelectorAll(':scope > text')];
    const boxes = labels.map((node) => node.getBoundingClientRect());
    return labels.filter((_, i) => {
      const a = boxes[i];
      if (a.left < bounds.left || a.right > bounds.right) return true;
      return boxes.slice(i + 1).some(
        (b) => a.left < b.right && a.right > b.left && a.top < b.bottom && a.bottom > b.top,
      );
    }).map((node) => node.textContent);
  });
  assert.deepEqual(collisions, [], 'Downloaded chart labels must fit without overlap');
  await downloaded.close();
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

  const blocked = await builtPage(390);
  await blocked.route('**/assets/detectors-*.js', (route) => route.abort());
  const fallbackNotice = blocked.waitForEvent('console', (m) =>
    m.text().includes('Displaying the static benchmark chart'),
  );
  await blocked.goto(site + 'benchmarks/');
  await fallbackNotice;
  assert.ok(await blocked.locator('img.theme-dark[src$="models-v2-dark.svg"]').isVisible());
  await blocked.close();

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
