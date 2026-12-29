// Exercise the built site without a server, using the same browser as check-charts.ts.
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { resolve, sep } from 'node:path';
import { pathToFileURL } from 'node:url';
import { chromium, type Locator, type Page } from 'playwright-core';
import { DIST_DIR, browserOptions, chartDataUri } from './config.ts';
import { detectorComparison } from './detectors.ts';

const site = 'https://folo.test/';
const browser = await chromium.launch(browserOptions());
const errors: string[] = [];

async function builtPage(width: number, javaScriptEnabled = true) {
  const page = await browser.newPage({ viewport: { width, height: 780 }, javaScriptEnabled, colorScheme: 'dark' });
  page.on('pageerror', (e) => errors.push(e.message));
  await page.route('**/*', async (route) => {
    const url = new URL(route.request().url());
    const path = resolve(DIST_DIR, decodeURIComponent(url.pathname.slice(1)), url.pathname.endsWith('/') ? 'index.html' : '');
    if (!url.href.startsWith(site) || !path.startsWith(DIST_DIR + sep)) return route.abort();
    await route.fulfill({ path });
  });
  return page;
}

const decodedSrc = (img: Locator) => img.evaluate(async (n: HTMLImageElement) => (await n.decode(), n.currentSrc));
const expectMatchup = async (page: Page, expected: string[]) => assert.deepEqual(await page.locator('.detector-matchup strong').allTextContents(), expected);
const expectPatterns = (text: string, pats: RegExp[]) => { for (const pat of pats) assert.match(text, pat); };
const textsOf = (loc: Locator) => loc.allTextContents();
const rowOf = (page: Page, model: string) => page.locator(`.detector-chart tbody tr[data-model="${model}"]`);

async function downloadData(page: Page, ext: 'csv' | 'svg') {
  const [file] = await Promise.all([page.waitForEvent('download'), page.locator('.detector-' + ext).click()]);
  assert.equal(file.suggestedFilename(), 'folo-models-v2.' + ext);
  const chunks: Buffer[] = [];
  for await (const chunk of await file.createReadStream()) chunks.push(chunk);
  return Buffer.concat(chunks).toString('utf8');
}

async function checkMatchup(page: Page, xml: string, expected: string[]) {
  const { desc, labels } = await page.evaluate((s) => {
    const doc = new DOMParser().parseFromString(s, 'image/svg+xml');
    return { desc: doc.querySelector('svg > desc')!.textContent, labels: [...doc.querySelectorAll('svg > text')].map((e) => e.textContent) };
  }, xml);
  for (const v of expected) {
    assert.ok(desc.includes(v), 'Missing from SVG description: ' + v);
    assert.ok(labels.some((l) => l.includes(v)), 'Missing from visible SVG: ' + v);
  }
}

async function verifySettings(page: Page) {
  const failures = await page.evaluate(async (recs) => {
    await document.fonts.ready;
    const figure = document.querySelector('.detector-chart')!, [score, cost, head] = figure.querySelectorAll('select');
    const check = figure.querySelector('input')!, plot = figure.querySelector('svg.detector-plot')!;
    plot.scrollIntoView({ block: 'center', behavior: 'instant' });
    const faults: string[] = [], { width, left, right } = figure.getBoundingClientRect();
    const defs = ['ten box overlap', 'at least 0.50', 'at least 0.75', 'up to 1,024', '1,024 to 9,216', 'at least 9,216', 'average recall'];
    for (const mode of ['e2e', 'nms']) {
      head.value = mode;
      for (const edges of [true, false]) {
        check.checked = edges;
        for (let y = 0; y < score.length; y++)
          for (let x = 0; x < cost.length; x++) {
            score.selectedIndex = y; cost.selectedIndex = x; cost.dispatchEvent(new Event('change'));
            const note = `${width}px, ${score.value}, ${cost.value}, head=${mode}, edges=${edges}`, caption = figure.querySelector('figcaption')!.textContent;
            if (!caption.includes(defs[y])) faults.push('Incorrect score definition at ' + note);
            if (!caption.includes(mode === 'nms' ? 'NMS at IoU 0.70' : 'default end-to-end head')) faults.push('Incorrect YOLO26 method at ' + note);
            if (caption.includes('variation between rounds') !== (x >= 3)) faults.push('Timing caveat at ' + note);
            const marks = [...plot.querySelectorAll('.plot-mark')];
            for (const mark of marks) {
              const r = mark.getBoundingClientRect(), model = mark.closest('[data-model]')!;
              if (document.elementFromPoint(r.left + r.width / 2, r.top + r.height / 2)?.closest('[data-model]') !== model)
                faults.push('Wrong target for ' + model.getAttribute('data-model') + ' at ' + note);
            }
            const labels = [...plot.querySelectorAll('text')].map((e) => e.getBoundingClientRect()), points = marks.map((e) => e.getBoundingClientRect());
            for (let i = 0; i < labels.length; i++) {
              const a = labels[i];
              if (a.left < left || a.right > right) faults.push('Clipped text at ' + note);
              for (const b of [...labels.slice(i + 1), ...points])
                if (Math.min(a.right, b.right) - Math.max(a.left, b.left) > 1 && Math.min(a.bottom, b.bottom) - Math.max(a.top, b.top) > 1)
                  faults.push('Label overlaps another label or a mark at ' + note);
            }
            const rows = [...figure.querySelectorAll('tbody tr')];
            if (figure.scrollWidth > figure.clientWidth + 1) faults.push('Overflow at ' + note);
            if (rows.length !== 4 || marks.length !== 4) faults.push('Missing models at ' + note);
            for (const row of rows) {
              const r = recs.models.find((m) => m.model === row.getAttribute('data-model') && m.mode === (m.folo ? (edges ? 'edges' : 'rank') : mode))!;
              const [price, result] = row.querySelectorAll('td');
              if (price.textContent !== r.costs[x].toFixed(x === 2 ? 3 : 2) || result.textContent !== r.scores[y].toFixed(2))
                faults.push('Incorrect comparison at ' + note);
            }
          }
      }
    }
    return faults;
  }, detectorComparison());
  assert.deepEqual(failures, []);
}

try {
  const foloNEdgesAr100 = detectorComparison().models.find((m) => m.model === 'folo-n' && m.mode === 'edges')!.scores.at(-1)!.toFixed(2);

  for (const width of [320, 390, 639, 640, 800, 1440]) {
    const page = await builtPage(width);
    await page.goto(site + 'benchmarks/'); await page.locator('.detector-chart').waitFor();
    const head = page.getByRole('combobox', { name: 'YOLO26 head' }), cost = page.locator('.detector-cost'), score = page.locator('.detector-score'), edges = page.locator('.detector-edges input');
    const yolo = rowOf(page, 'yolo26n').locator('td'), row = rowOf(page, 'folo-n'), nano = row.locator('button'), nanoPlot = page.locator('.detector-plot g[data-model="folo-n"]');
    assert.equal(await head.inputValue(), 'e2e'); await expectMatchup(page, ['Nano +0.08 AP', 'Small −2.00 AP']);
    await cost.selectOption('Median (ms)'); assert.deepEqual(await textsOf(yolo), ['69.69', '40.28']);
    await head.selectOption('nms'); await expectMatchup(page, ['Nano −0.53 AP', 'Small −2.77 AP']); assert.deepEqual(await textsOf(yolo), ['69.05', '40.89']);
    await edges.uncheck(); await expectMatchup(page, ['Nano −0.75 AP', 'Small −2.92 AP']);
    await head.selectOption('e2e'); await expectMatchup(page, ['Nano −0.14 AP', 'Small −2.15 AP']);
    await verifySettings(page);

    assert.ok((await decodedSrc(page.locator('img.theme-dark[src$="/accuracy-dark.svg"]'))).endsWith(width <= 639 ? 'accuracy-narrow-dark.svg' : 'accuracy-dark.svg'));
    const offline = page.locator('.detector-chart [download]');
    assert.equal(await offline.evaluate((l: HTMLAnchorElement) => l.href), site + 'folo-detectors.html');
    if (width === 390) {
      assert.equal(await offline.getAttribute('download'), 'folo-detectors.html');
      const html = await offline.evaluate(async (l: HTMLAnchorElement) => { const r = await fetch(l.href); if (!r.ok) throw new Error(`Offline comparison returned ${r.status}`); return r.text(); });
      assert.equal(html, readFileSync(resolve(DIST_DIR, 'folo-detectors.html'), 'utf8'));
    }

    const header = page.locator('.detector-chart thead button').nth(1);
    await cost.selectOption({ index: 0 }); await edges.check();
    assert.equal(await row.locator('td').last().innerText(), foloNEdgesAr100);
    await edges.uncheck(); await header.click(); assert.equal(await page.locator('.detector-chart tbody th').first().innerText(), 'folo-n');
    await page.keyboard.press('Enter'); assert.equal(await page.locator('.detector-chart tbody th').first().innerText(), 'YOLO26s');

    await score.selectOption('AP'); await nano.focus();
    await page.keyboard.press('Space'); await page.keyboard.press('Space'); await header.hover();
    assert.ok(await nanoPlot.evaluate((el) => el.classList.contains('is-highlighted')));
    await page.keyboard.press('Space'); assert.equal(await nano.getAttribute('aria-pressed'), 'true');
    await row.hover();
    const tint = await row.evaluate((el) => ({ cells: [...el.children].map((c) => getComputedStyle(c).backgroundColor), row: getComputedStyle(el).backgroundColor }));
    assert.ok(tint.cells.every((fill) => fill === 'rgba(0, 0, 0, 0)'));
    await header.hover(); assert.equal(await row.evaluate((el) => getComputedStyle(el).backgroundColor), tint.row);

    const smallRow = rowOf(page, 'folo-s'), delta = smallRow.locator('td small'), smallAP = smallRow.locator('td').last();
    assert.deepEqual(await textsOf(delta), ['+3.13', '+5.44']);
    assert.equal(await smallAP.getAttribute('aria-label'), '45.58, difference from folo-n +5.44');
    await edges.check(); assert.deepEqual(await textsOf(delta), ['+3.13', '+5.37']);
    await page.locator('.detector-hint button').click();
    assert.equal(await page.locator('.detector-chart tbody small').count(), 0);
    assert.equal(await smallAP.getAttribute('aria-label'), null);
    assert.ok(await nano.evaluate((b) => document.activeElement === b));

    const mark = nanoPlot.locator('.plot-mark');
    await mark.click(); assert.equal(await nano.getAttribute('aria-pressed'), 'true');
    assert.equal(await page.locator('.detector-plot .plot-reference').count(), 2);
    const xml = await downloadData(page, 'svg');
    expectPatterns(xml, [/AP vs\. Download \(MB\)/, /folo-n  ·  reference/, /YOLO26n, NMS, AP 40\.89 COCO points/, /folo-n \(reference\), DFL-Rank \+ edges, AP 40\.36 COCO points, Download \(MB\) 1\.80/]);
    assert.doesNotMatch(xml, /var\(--|<script/);
    await checkMatchup(page, xml, ['FOLO v2 + edges vs. YOLO26 NMS', 'Nano −0.53 AP', 'Small −2.77 AP', 'NMS at IoU 0.70']);
    assert.ok(await page.evaluate((s) => {
      const doc = new DOMParser().parseFromString(s, 'image/svg+xml'), pts = doc.querySelectorAll('.plot-mark');
      return doc.documentElement.localName === 'svg' && pts.length === 4 && !!pts[0].getAttribute('fill') && doc.querySelectorAll('.plot-reference').length === 2;
    }, xml));
    await mark.click(); assert.equal(await page.locator('.detector-plot .plot-reference').count(), 0);

    await edges.uncheck();
    const csv = await downloadData(page, 'csv'), csvLines = csv.trim().split('\r\n');
    assert.equal(csvLines.length, 5);
    expectPatterns(csv, [/"folo-n","DFL-Rank","40.14"/, /"Accuracy confidence","Latency confidence","Latency batch size","Latency images","Timed calls"/]);
    for (const line of csvLines.slice(1)) {
      assert.ok(line.includes((line.startsWith('"folo-') ? '"SEBF","0.78"' : '"None","0.7"') + ',"300","640x640"')
        && line.endsWith('"640x640","FP32","COCO val2017","5000","0.001","0.25","1","64","512"'));
    }

    await score.selectOption('AP small'); await cost.selectOption('GFLOPs');
    const close = await downloadData(page, 'svg');
    if (width === 390) assert.equal(await downloadData(page, 'svg'), close);
    await header.click();
    const sorted = await downloadData(page, 'svg');
    await checkMatchup(page, sorted, ['FOLO v2 vs. YOLO26 NMS', 'Nano −0.05 AP small', 'Small −4.67 AP small']);
    assert.ok(await page.evaluate(([before, after]) => {
      const parse = (s: string) => new DOMParser().parseFromString(s, 'image/svg+xml'), doc = parse(before), reordered = parse(after);
      const order = (svg: Document) => [...svg.querySelectorAll('svg > text')].map((t) => t.textContent).filter((s) => /^(folo-|YOLO26)[ns]$/.test(s)).join(',');
      const labels = (svg: Document) => [...svg.querySelectorAll('[data-model] text')].map((t) => t.outerHTML).join('');
      const halves = [...doc.querySelectorAll('[clip-path]')];
      return order(doc) === 'YOLO26s,folo-s,folo-n,YOLO26n' && order(reordered) === 'YOLO26n,folo-n,folo-s,YOLO26s' && labels(doc) === labels(reordered) && halves.length >= 2 && halves.every((g) => !!doc.getElementById(g.getAttribute('clip-path')!.slice(5, -1)));
    }, [close, sorted]));

    await cost.selectOption('Median (ms)'); assert.match(await downloadData(page, 'svg'), /variation between rounds/);
    await page.locator('.theme-toggle').click(); assert.equal(await page.locator('html').getAttribute('data-theme'), 'light');
    const picture = page.locator('img.theme-light[src$="/accuracy-light.svg"]');
    assert.ok(await picture.isVisible() && (await decodedSrc(picture)).endsWith(width <= 639 ? 'accuracy-narrow-light.svg' : 'accuracy-light.svg'));
    if (width === 390) {
      const paper = (s: string) => s.match(/<rect [^>]*fill="([^"]+)"/)?.[1], light = await downloadData(page, 'svg');
      assert.ok(paper(light) && paper(xml) && paper(light) !== paper(xml));
      await page.emulateMedia({ media: 'print' });
      assert.ok(await page.locator('.detector-chart').isHidden() && await page.locator('.detector-fallback img.theme-light').isVisible());
      await page.emulateMedia({ media: 'screen' });
    }

    await page.goto(site);
    const downloads = page.locator('.l-numbers table').first(), chart = page.locator('.detector-chart');
    assert.ok(await downloads.evaluate((t) => t.parentElement!.scrollWidth <= t.parentElement!.clientWidth + 1), 'Model settings and times should fit at ' + width);
    assert.deepEqual(await downloads.locator('tbody tr').evaluateAll((rs) => rs.map((r) => Array.from(r.children, (c) => c.textContent))), [
      ['folo-n', 'On', '40.36', '49.96'], ['folo-n', 'Off', '40.14', '49.79'], ['folo-s', 'On', '45.73', '154.83'], ['folo-s', 'Off', '45.58', '154.97'],
    ]);
    await chart.evaluate((n) => { n.closest('details')!.open = true; }); await chart.waitFor();
    assert.equal(await chart.locator('tbody tr').count(), 4);
    assert.ok(await chart.evaluate((el) => el.getBoundingClientRect().width >= 280 && el.scrollWidth <= el.clientWidth + 1));
    assert.equal(await chart.locator('[download]').evaluate((l: HTMLAnchorElement) => l.href), site + 'folo-detectors.html');

    await page.locator('.doc-groups a[href="overview/"]').click();
    await page.waitForURL(site + 'overview/');
    const overview = page.locator('article .prose');
    assert.equal(await overview.locator('img[src*="logo-wordmark"]').count(), 0);
    assert.equal(await overview.locator('table tbody tr').count(), 2);
    assert.ok(await overview.locator('a[href="https://getfolo.net/#detector"]').isVisible());
    assert.ok(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth), 'Overview overflows at ' + width);
    await page.close();
  }

  const offlineUrl = pathToFileURL(resolve(DIST_DIR, 'folo-detectors.html')).href, resources: string[] = [];
  const offline = await browser.newPage({ viewport: { width: 380, height: 810 }, offline: true });
  offline.on('pageerror', (e) => errors.push(e.message));
  offline.on('request', (req) => { if (req.url() !== offlineUrl && !req.url().startsWith('data:')) resources.push(req.url()); });
  await offline.goto(offlineUrl); await expectMatchup(offline, ['Nano +0.08 AP', 'Small −2.00 AP']);
  await offline.locator('.detector-cost').selectOption('Median (ms)');
  const endToEnd = await downloadData(offline, 'svg');
  await checkMatchup(offline, endToEnd, ['FOLO v2 + edges vs. YOLO26 end-to-end', 'Nano +0.08 AP', 'Small −2.00 AP', 'default end-to-end head']);
  assert.doesNotMatch(endToEnd, /IoU 0\.70/);
  expectPatterns(endToEnd, [/YOLO26n, End-to-end, AP 40\.28 COCO points, Median \(ms\) 69\.69/, /YOLO26s, End-to-end, AP 47\.73 COCO points, Median \(ms\) 216\.83/]);
  expectPatterns(await downloadData(offline, 'csv'), [/"yolo26n","End-to-end","40\.28"[^\r\n]*"None","","300"/, /"yolo26s","End-to-end","47\.73"[^\r\n]*"None","","300"/]);
  await offline.locator('.detector-score').selectOption('AP medium');
  const widest = await downloadData(offline, 'svg');
  await verifySettings(offline); assert.equal(await offline.locator('[download]').count(), 0);
  const saved = await downloadData(offline, 'svg');
  expectPatterns(saved, [/AR100 vs\. p90 \(ms\)/, /512 calls on 64 photos/, /SEBF and DFL-Rank at IoU 0\.78/]);
  assert.ok(!saved.includes('+ edges'));

  const downloaded = await browser.newPage({ viewport: { width: 320, height: 640 }, offline: true });
  await downloaded.goto('data:image/svg+xml,' + encodeURIComponent(saved));
  const frame = await downloaded.locator('svg').boundingBox();
  assert.ok(frame && frame.width === 320 && frame.height === 320);
  await downloaded.goto('data:image/svg+xml,' + encodeURIComponent(widest));
  const collisions = await downloaded.locator('svg').evaluate((svg: SVGSVGElement) => {
    const bounds = svg.getBoundingClientRect(), labels = [...svg.querySelectorAll(':scope > text')], boxes = labels.map((n) => n.getBoundingClientRect());
    return labels.filter((_, i) => {
      const a = boxes[i];
      return a.left < bounds.left || a.right > bounds.right || boxes.slice(i + 1).some((b) => a.left < b.right && a.right > b.left && a.top < b.bottom && a.bottom > b.top);
    }).map((n) => n.textContent);
  });
  assert.deepEqual(collisions, [], 'Downloaded chart labels must fit without overlap');
  await downloaded.close();
  expectPatterns(await downloadData(offline, 'csv'), [/i7-14700KF P-core 1 thread p90/, /"folo-n","DFL-Rank","40.14"/]);
  assert.deepEqual(resources, []); await offline.close();

  const staticFile = await browser.newPage({ javaScriptEnabled: false, offline: true });
  for (const width of [390, 900]) {
    await staticFile.setViewportSize({ width, height: 800 });
    for (const colorScheme of ['dark', 'light'] as const) {
      await staticFile.emulateMedia({ colorScheme }); await staticFile.goto(offlineUrl);
      assert.equal(await decodedSrc(staticFile.locator('img[data-detectors]')), chartDataUri((width <= 639 ? 'narrow-' : '') + colorScheme));
    }
  }
  await staticFile.close();

  const blocked = await builtPage(390);
  await blocked.route('**/assets/detectors-*.js', (r) => r.abort());
  const notice = blocked.waitForEvent('console', (m) => m.text().includes('Displaying the static benchmark chart'));
  await blocked.goto(site + 'benchmarks/'); await notice;
  assert.ok(await blocked.locator('img.theme-dark[src$="models-v2-dark.svg"]').isVisible()); await blocked.close();

  const page = await builtPage(390, false);
  await page.goto(site + 'benchmarks/'); assert.equal(await page.locator('.detector-chart').count(), 0);
  const fallback = page.locator('img.theme-dark[src$="models-v2-dark.svg"]');
  assert.ok(await fallback.isVisible() && await fallback.evaluate((img: HTMLImageElement) => img.currentSrc.endsWith('models-v2-narrow-dark.svg') && img.naturalWidth > 0));
  await page.close(); assert.deepEqual(errors, []);
  console.log('Detector comparison passed at six widths, including sorting, SVG, CSV, offline use and static fallback.');
} finally { await browser.close(); }
