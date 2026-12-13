// One set of outlines for Studio, Desktop, the docs and the Windows icon.
// npm run artwork writes the SVGs and ICO. --check needs no browser.
import { existsSync, readFileSync, writeFileSync } from 'node:fs';
import { resolve } from 'node:path';
import { launchBrowser, opt, rootFrom } from './entries.mjs';

const root = resolve(rootFrom(import.meta.url), '..');
const read = (name) => JSON.parse(readFileSync(resolve(root, 'design', name), 'utf8'));
const { mark, wordmark, navigation } = read('artwork.json');
const { dark, light } = read('tokens.json').color;
const check = process.argv.includes('--check');
const iconOut = opt(process.argv, '--ico-out');

function emit(name, source) {
  if (iconOut) return;
  const file = resolve(root, name);
  if (check) {
    if (!existsSync(file) || readFileSync(file, 'utf8').replace(/\r\n/g, '\n') !== source)
      throw new Error(`${name} is stale. Run npm run artwork in web/.`);
  } else writeFileSync(file, source);
}

const svg = ({ width, height }, body) =>
  `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 ${width} ${height}" width="${width}" height="${height}">\n${body}\n</svg>\n`;
const path = (d, color) => `  <path d="${d}" fill="${color}" fill-rule="evenodd"/>`;
const logo = (art, palette) => path(art.ink, palette.text.primary) + '\n' + path(art.accent, palette.accent.line);
// Keep the border portable to SVG readers that only accept six-digit colours.
const border = dark.line.strong;
const opacity = border.length === 9 ? Number.parseInt(border.slice(7), 16) / 255 : 1;
const tile = svg({ width: 64, height: 64 },
  `  <rect width="64" height="64" rx="15" fill="${dark.bg.panel}"/>
  <rect x=".5" y=".5" width="63" height="63" rx="14.5" fill="none" stroke="${border.slice(0, 7)}" stroke-opacity="${opacity.toFixed(4)}"/>
  <g transform="translate(8 8) scale(2)">
${logo(mark, dark)}
  </g>`);

emit('design/logo.svg', svg(mark, logo(mark, dark)));
emit('design/logo-wordmark.svg', svg(wordmark, logo(wordmark, dark)));
emit('design/logo-wordmark-light.svg', svg(wordmark, logo(wordmark, light)));
emit('design/logo-icon.svg', tile);
emit('web/public/favicon.svg', tile);

const icons = 'apps/desktop/assets/icons';
// Two matching alpha masks let folo-ui tint both layers independently, including custom themes.
for (const [name, art] of Object.entries({ wordmark, mark })) {
  emit(`${icons}/logo-${name}.svg`, svg(art, path(art.ink, '#fff')));
  emit(`${icons}/logo-${name}-accent.svg`, svg(art, path(art.accent, '#fff')));
}
for (const [name, d] of Object.entries(navigation)) {
  emit(`${icons}/nav-${name}.svg`, svg({ width: 24, height: 24 },
    `  <path d="${d}" fill="none" stroke="#fff" stroke-width="1.75" stroke-linejoin="round" stroke-linecap="round"/>`));
}

// Windows accepts PNG frames in an ICO directory. Render the same SVG separately at every target size.
async function windowsIcon(file) {
  const browser = await launchBrowser();
  try {
    const page = await browser.newPage();
    const sizes = [16, 20, 24, 32, 40, 48, 64, 256];
    const frames = await page.evaluate(async ({ tile, sizes }) => {
      const source = new Image();
      source.src = 'data:image/svg+xml;charset=utf-8,' + encodeURIComponent(tile);
      await source.decode();
      const canvas = document.createElement('canvas');
      return sizes.map((size) => {
        canvas.width = canvas.height = size;
        const context = canvas.getContext('2d');
        if (!context) throw new Error('Could not render the Windows icon.');
        context.drawImage(source, 0, 0, size, size);
        return canvas.toDataURL('image/png').split(',')[1];
      });
    }, { tile, sizes });
    const header = Buffer.alloc(6 + sizes.length * 16);
    header.writeUInt16LE(1, 2);
    header.writeUInt16LE(sizes.length, 4);
    let offset = header.length;
    const images = frames.map((data, i) => {
      const png = Buffer.from(data, 'base64'), at = 6 + i * 16;
      header[at] = header[at + 1] = sizes[i] % 256;
      header.writeUInt16LE(1, at + 4);
      header.writeUInt16LE(32, at + 6);
      header.writeUInt32LE(png.length, at + 8);
      header.writeUInt32LE(offset, at + 12);
      offset += png.length;
      return png;
    });
    writeFileSync(file, Buffer.concat([header, ...images]));
  } finally {
    await browser.close();
  }
}
if (!check) await windowsIcon(iconOut ?? resolve(root, 'apps/desktop/assets/folo.ico'));
