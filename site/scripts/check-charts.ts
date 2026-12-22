// Check the final, standalone SVGs with Chrome or Playwright's Chromium. No web server needed.
import { readFileSync, readdirSync } from 'node:fs';
import { resolve } from 'node:path';
import { pathToFileURL } from 'node:url';
import { chromium } from 'playwright-core';
import { REPO_DIR } from './config.ts';

const charts = resolve(REPO_DIR, 'docs/img/charts');
const fonts = ['Regular', 'Medium', 'SemiBold'].map((style, i) => {
  const font = readFileSync(resolve(REPO_DIR, 'design/fonts', `Geist-${style}.woff2`));
  return `@font-face{font-family:Geist;font-weight:${400 + i * 100};src:url(data:font/woff2;base64,${font.toString('base64')})}`;
});
const browser = await chromium.launch(process.env.FOLO_SHOOT_BROWSER === 'chromium' ? {} : { channel: 'chrome' });
try {
  const page = await browser.newPage();
  const phone = await browser.newPage({ viewport: { width: 320, height: 800 }, offline: true });
  const files = readdirSync(charts).filter((file) => file.endsWith('.svg'));
  if (!files.length) throw new Error('No benchmark figures found');
  const failures = [];
  for (const file of files) {
    // A downloaded SVG opens as a document without the docs site's responsive CSS.
    await phone.goto(pathToFileURL(resolve(charts, file)).href);
    const fits = await phone.evaluate(() => {
      const svg = document.querySelector('svg')!;
      const { width, height } = svg.getBoundingClientRect();
      const box = svg.viewBox.baseVal;
      return width === innerWidth && Math.abs(height - (width * box.height) / box.width) < 1;
    });
    if (!fits) failures.push(`${file} does not fit a 320 px window as a standalone document`);
    await page.setContent(`<style>${fonts.join('')}</style>${readFileSync(resolve(charts, file), 'utf8')}`);
    const errors = await page.evaluate(async () => {
      const svg = document.querySelector('svg')!;
      const bounds = svg.getBoundingClientRect();
      const problems: string[] = [];
      // A standalone GitHub image can fall back to a different font on each platform.
      for (const family of ['Geist', 'system-ui', 'Arial']) {
        svg.style.fontFamily = family;
        svg.getBoundingClientRect();
        await document.fonts.ready;
        const labels = [...svg.querySelectorAll('text, g[transform]')].map((node) => ({
          label: node.textContent?.trim() || 'wordmark',
          box: node.getBoundingClientRect(),
        }));
        // Check text against filled marks too. The panel, patterns and wordmark paths
        // are decoration, and two measured points can legitimately coincide.
        const panel = svg.querySelector(':scope > rect');
        const marks = [...svg.querySelectorAll('rect, circle, path[fill]:not([fill="none"])')]
          .filter((node) => node !== panel && !node.closest('defs, g[transform]'))
          .map((node) => ({ label: node.localName, box: node.getBoundingClientRect() }));
        for (const [i, { label, box }] of labels.entries()) {
          if (
            box.left < bounds.left ||
            box.right > bounds.right ||
            box.top < bounds.top ||
            box.bottom > bounds.bottom
          ) {
            problems.push(`${family} clips “${label}”`);
          }
          for (const other of labels.slice(i + 1).concat(marks)) {
            const b = other.box;
            const dx = Math.min(box.right, b.right) - Math.max(box.left, b.left);
            const dy = Math.min(box.bottom, b.bottom) - Math.max(box.top, b.top);
            if (dx > 0.5 && dy > 1) problems.push(`${family} overlaps “${label}” with “${other.label}”`);
          }
        }
      }
      return problems;
    });
    for (const error of errors) failures.push(`${file}: ${error}`);
  }
  if (failures.length) throw new Error(failures.join('\n'));
  console.log(`Verified labels on ${files.length} charts in Geist, system-ui and Arial`);
} finally {
  await browser.close();
}
