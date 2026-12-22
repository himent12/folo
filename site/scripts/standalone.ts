// A file:// comparison that can be shared without the rest of the site or a web server.
import { readFileSync, writeFileSync } from 'node:fs';
import { resolve } from 'node:path';
import { build } from 'vite';
import { BLOB_URL, DIST_DIR, REPO_DIR, SITE_DIR } from './config.ts';
import { detectorComparison } from './detectors.ts';
import { LOGO } from './layout.ts';
import { escapeHtml } from './markdown.ts';
import { tokensCss } from './tokens.ts';

// Reuse the exact component and stylesheet from the documentation pages.
const built = await build({
  configFile: false,
  logLevel: 'warn',
  build: {
    write: false,
    lib: { entry: resolve(SITE_DIR, 'src/detectors.ts'), formats: ['iife'], name: 'FoloDetectors' },
  },
});
const bundle = Array.isArray(built) ? built[0] : built;
if (!('output' in bundle)) throw new Error('Missing detector bundle');
const entry = bundle.output.find((file) => file.type === 'chunk' && file.isEntry);
const css = bundle.output.find((file) => file.type === 'asset' && file.fileName.endsWith('.css'));
if (entry?.type !== 'chunk' || css?.type !== 'asset') throw new Error('Missing detector code or styles');

const style = (file: string) => readFileSync(resolve(SITE_DIR, 'src/styles', file + '.css'), 'utf8');
const fallback = (suffix: string) =>
  'data:image/svg+xml;base64,' +
  readFileSync(resolve(REPO_DIR, 'docs/img/charts/models-v2-' + suffix + '.svg')).toString('base64');
const data = escapeHtml(JSON.stringify(detectorComparison()));
const html = `<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>FOLO models-v2 and YOLO26 · Detector comparison</title>
<style>
${tokensCss()}
${style('base')}
${style('prose')}
${css.source}
main { max-width: 830px; margin: auto; padding: clamp(10px, 3vw, 24px); }
.prose picture img { width: 100%; height: auto; border: 0; border-radius: 0; background: none; }
header { display: flex; gap: 14px; align-items: center; padding: 8px 0 20px; }
h1 { font: var(--weight-medium) 16px var(--font-sans); color: var(--text-secondary); }
footer { margin-top: 16px; color: var(--text-secondary); font-size: var(--type-sm-size); }
footer a { text-decoration: underline; text-underline-offset: 3px; }
</style>
</head>
<body>
<main>
<header>${LOGO}<h1>FOLO models-v2 and YOLO26</h1></header>
<div class="prose">
<p><picture>
  <source media="screen and (prefers-color-scheme: dark) and (max-width: 639px)" srcset="${fallback('narrow-dark')}">
  <source media="screen and (max-width: 639px)" srcset="${fallback('narrow-light')}">
  <source media="screen and (prefers-color-scheme: dark)" srcset="${fallback('dark')}">
  <img src="${fallback('light')}" data-detectors="${data}" alt="COCO AP with edge refinement versus download size. FOLO Nano scores 40.36 and Small 45.73. With the default end-to-end head, YOLO26n scores 40.28 and YOLO26s 47.73.">
</picture></p>
</div>
<footer>
Accuracy and latency come from separate tests.
<a href="${BLOB_URL}/docs/BENCHMARKS.md#current-detector-downloads">Methods and source data on GitHub</a>
</footer>
</main>
<script>${entry.code}
FoloDetectors.compare(document.querySelector('img[data-detectors]'))</script>
</body>
</html>`;
writeFileSync(resolve(DIST_DIR, 'folo-detectors.html'), html);
console.log('Wrote dist/folo-detectors.html for offline use');
