// Check the final, standalone SVGs with Chrome or Playwright's Chromium. No web server needed.
import { readFileSync, readdirSync } from 'node:fs';
import { resolve } from 'node:path';
import { pathToFileURL } from 'node:url';
import { chromium } from 'playwright-core';
import { REPO_DIR, browserOptions } from './config.ts';

const charts = resolve(REPO_DIR, 'docs/img/charts');
const fonts = ['Regular', 'Medium', 'SemiBold'].map((s, i) =>
  `@font-face{font-family:Geist;font-weight:${400 + i * 100};src:url(data:font/woff2;base64,${readFileSync(resolve(REPO_DIR, 'design/fonts', `Geist-${s}.woff2`)).toString('base64')})}`,
);
const browser = await chromium.launch(browserOptions());
try {
  const page = await browser.newPage(), phone = await browser.newPage({ viewport: { width: 320, height: 800 }, offline: true });
  const files = readdirSync(charts).filter((f) => f.endsWith('.svg'));
  if (!files.length) throw new Error('No benchmark figures found');
  const failures: string[] = [];
  for (const file of files) {
    await phone.goto(pathToFileURL(resolve(charts, file)).href);
    const fits = await phone.evaluate(() => {
      const svg = document.querySelector('svg')!, { width, height } = svg.getBoundingClientRect(), box = svg.viewBox.baseVal;
      return width === innerWidth && Math.abs(height - (width * box.height) / box.width) < 1;
    });
    if (!fits) failures.push(`${file} does not fit a 320 px window as a standalone document`);
    await page.setContent(`<style>${fonts.join('')}</style>${readFileSync(resolve(charts, file), 'utf8')}`);
    const errors = await page.evaluate(async () => {
      const svg = document.querySelector('svg')!, bounds = svg.getBoundingClientRect(), problems: string[] = [];
      for (const family of ['Geist', 'system-ui', 'Arial']) {
        svg.style.fontFamily = family; svg.getBoundingClientRect(); await document.fonts.ready;
        const labels = [...svg.querySelectorAll('text, g[transform]')].map((n) => ({ label: n.textContent?.trim() || 'wordmark', box: n.getBoundingClientRect() }));
        const panel = svg.querySelector(':scope > rect');
        const marks = [...svg.querySelectorAll('rect, circle, path[fill]:not([fill="none"])')]
          .filter((n) => n !== panel && !n.closest('defs, g[transform]'))
          .map((n) => ({ label: n.localName, box: n.getBoundingClientRect() }));
        for (const [i, { label, box }] of labels.entries()) {
          if (box.left < bounds.left || box.right > bounds.right || box.top < bounds.top || box.bottom > bounds.bottom)
            problems.push(`${family} clips “${label}”`);
          for (const { label: oLabel, box: b } of labels.slice(i + 1).concat(marks))
            if (Math.min(box.right, b.right) - Math.max(box.left, b.left) > 0.5 && Math.min(box.bottom, b.bottom) - Math.max(box.top, b.top) > 1)
              problems.push(`${family} overlaps “${label}” with “${oLabel}”`);
        }
      }
      return problems;
    });
    failures.push(...errors.map((e) => `${file}: ${e}`));
  }
  if (failures.length) throw new Error(failures.join('\n'));
  console.log(`Verified labels on ${files.length} charts in Geist, system-ui and Arial`);
} finally {
  await browser.close();
}
