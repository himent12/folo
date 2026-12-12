// Shared chart helpers (tools/charts/render.mjs): theme from design/tokens.json, SVG primitives, layout & text metrics.
import { readFileSync } from 'node:fs';

export const tokens = JSON.parse(readFileSync(new URL('../../design/tokens.json', import.meta.url), 'utf8'));

const rgba = (h) => {
  const m = /^#([0-9a-f]{6})([0-9a-f]{2})?$/i.exec(h);
  if (!m) throw new Error(`not a #RRGGBB(AA) colour: ${h}`);
  const v = parseInt(m[1], 16);
  return [(v >> 16) & 255, (v >> 8) & 255, v & 255, m[2] ? parseInt(m[2], 16) / 255 : 1];
};
const mixHex = (a, b, f) => `#${[0, 1, 2].map((i) => Math.round(a[i] * (1 - f) + b[i] * f).toString(16).padStart(2, '0')).join('').toUpperCase()}`;
export const over = (top, under) => { const t = rgba(top); return mixHex(rgba(under), t, t[3]); };
export const blend = (hex, other, amount) => mixHex(rgba(hex), rgba(other), amount);

export function theme(mode) {
  const c = tokens.color[mode], dark = mode === 'dark', surface = c.bg.panel, card = c.bg.raised;
  return {
    mode, surface, card, track: over(dark ? '#FFFFFF09' : '#0A0E140B', card),
    border: over(c.line.default, surface), cardBorder: over(c.line.subtle, surface), divider: over(c.line.subtle, card),
    ink: c.text.primary, ink2: c.text.secondary, ink3: c.text.tertiary,
    grid: over(c.chart.grid, card), axis: over(c.chart.axis, card), tick: c.chart.label, series: c.chart.series,
    seriesGrad: c.chart.series.map((col) => ({ from: blend(col, '#000000', dark ? 0.14 : 0.18), to: blend(col, dark ? '#FFFFFF' : '#000000', dark ? 0.1 : 0.04) })),
    reference: dark ? c.chart.context : c.text.tertiary,
    accentBg: over(c.accent.muted, card), accentBorder: over(dark ? '#C5F82A38' : '#67940040', card), accentText: c.accent.text,
    neutralBg: over(c.bg.active, card), neutralBorder: over(c.line.default, card), neutralText: c.text.secondary,
    mutedBg: over(c.bg.hover, card), mutedBorder: over(c.line.subtle, card), mutedText: c.text.secondary,
    warnBg: over(c.warning.muted, card), warnBorder: over(dark ? '#FFB54738' : '#BD780038', card), warnText: c.warning.text,
  };
}

const fontStack = (f) => [f.family, ...f.fallback].map((s) => (/\s/.test(s) ? `'${s}'` : s)).join(', ');
export const FONT = fontStack(tokens.font.sans), FONT_MONO = fontStack(tokens.font.mono);
export const esc = (s) => String(s).replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;').replace(/"/g, '&quot;');
export const n = (v) => String(Math.round(v * 100) / 100);

export function textWidth(str, size, weight = 400, mono = false) {
  if (mono) return String(str).length * size * (weight >= 600 ? 0.63 : 0.61);
  let em = 0;
  for (const ch of String(str)) {
    em += ch === ' ' || /[.,:;·'|!]/.test(ch) ? 0.28 : /[0-9]/.test(ch) ? 0.6 : /[iljtfr()\-–−/]/.test(ch) ? 0.36
      : /[mwMW]/.test(ch) ? 0.86 : /[A-Z]/.test(ch) ? 0.68 : 0.56;
  }
  return em * size * (weight >= 600 ? 1.05 : 1);
}

export function wrap(str, size, width) {
  const lines = [];
  let cur = '';
  const pushToken = (word) => {
    if (textWidth(word, size) <= width) { cur = word; return; }
    let chunk = '';
    for (const ch of word) { if (chunk && textWidth(chunk + ch, size) > width) { lines.push(chunk); chunk = ch; } else chunk += ch; }
    cur = chunk;
  };
  for (const word of String(str).split(' ')) {
    const next = cur ? `${cur} ${word}` : word;
    if (cur && textWidth(next, size) > width) { lines.push(cur); pushToken(word); }
    else if (!cur && textWidth(word, size) > width) pushToken(word);
    else cur = next;
  }
  if (cur) lines.push(cur);
  return lines;
}

export const text = (x, y, str, { size = 13, weight = 400, fill, anchor = 'start', tracking, mono = false } = {}) =>
  `<text ${[`x="${n(x)}"`, `y="${n(y)}"`, `font-size="${size}"`, mono && `font-family="${esc(FONT_MONO)}"`, weight !== 400 && `font-weight="${weight}"`, anchor !== 'start' && `text-anchor="${anchor}"`, tracking && `letter-spacing="${tracking}"`, `fill="${fill}"`].filter(Boolean).join(' ')}>${esc(str)}</text>`;

export const runs = (x, y, parts, { size = 13, anchor = 'start', mono = false } = {}) =>
  `<text x="${n(x)}" y="${n(y)}" font-size="${size}"${mono ? ` font-family="${esc(FONT_MONO)}"` : ''}${anchor !== 'start' ? ` text-anchor="${anchor}"` : ''} xml:space="preserve">${parts.map(([str, o = {}]) => `<tspan ${[o.size && `font-size="${o.size}"`, o.mono && `font-family="${esc(FONT_MONO)}"`, o.weight && `font-weight="${o.weight}"`, `fill="${o.fill}"`].filter(Boolean).join(' ')}>${esc(str)}</tspan>`).join('')}</text>`;

export function bar(x, y, w, h, fill) {
  if (!(w > 0)) return '';
  const width = Math.max(w, 2), r = Math.min(3.5, h / 2, width);
  return `<path d="M${n(x)} ${n(y)}h${n(width - r)}a${n(r)} ${n(r)} 0 0 1 ${n(r)} ${n(r)}v${n(h - 2 * r)}a${n(r)} ${n(r)} 0 0 1 ${n(-r)} ${n(r)}h${n(-(width - r))}z" fill="${fill}"/>`;
}

export const pillWidth = (str, { size = 11.5, weight = 600, mono = true, padX = 8, minW = 0 } = {}) =>
  Math.max(minW, Math.ceil(textWidth(str, size, weight, mono) + padX * 2));

export function pill(x, y, str, { bg, border, fill, size = 11.5, weight = 600, mono = true, anchor = 'end', padX = 8, height = 22, minW = 0 } = {}) {
  const w = pillWidth(str, { size, weight, mono, padX, minW }), rx = anchor === 'end' ? x - w : anchor === 'middle' ? x - w / 2 : x;
  return `<rect x="${n(rx)}" y="${n(y)}" width="${n(w)}" height="${n(height)}" rx="6" fill="${bg}"${border ? ` stroke="${border}"` : ''}/>\n${text(rx + w / 2, y + height / 2 + size * 0.34, str, { size, weight, fill, anchor: 'middle', mono })}`;
}

export const line = (x1, y1, x2, y2, stroke, width = 1, dash = '') =>
  `<path d="M${n(x1)} ${n(y1)}L${n(x2)} ${n(y2)}" stroke="${stroke}" stroke-width="${width}"${dash ? ` stroke-dasharray="${dash}"` : ''} fill="none"/>`;
export const hGrad = (id, from, to) => `<linearGradient id="${id}" x1="0" y1="0" x2="1" y2="0"><stop offset="0%" stop-color="${from}"/><stop offset="100%" stop-color="${to}"/></linearGradient>`;
export const vAreaGrad = (id, colour, topOpacity) => `<linearGradient id="${id}" x1="0" y1="0" x2="0" y2="1"><stop offset="0%" stop-color="${colour}" stop-opacity="${topOpacity}"/><stop offset="100%" stop-color="${colour}" stop-opacity="0"/></linearGradient>`;
export const seriesFill = (colour, t) => (colour === 'reference' ? t.reference : `url(#g-${colour})`);
export const swatchFill = (colour, t) => (colour === 'reference' ? t.reference : t.series[Number(colour.replace('series', ''))]);
export const cardRect = (x, y, w, h, t) => `<rect x="${n(x)}" y="${n(y)}" width="${n(w)}" height="${n(h)}" rx="8" fill="${t.card}" stroke="${t.cardBorder}"/>`;
export const assertFits = (title, what, width, room) => { if (width > room) throw new Error(`${title}: ${what} needs about ${Math.round(width)} px and has ${Math.round(room)}`); };

export function seriesDefs(series, t) {
  const defs = [], seen = new Set();
  for (const s of series) {
    if (s.colour === 'reference' || seen.has(s.colour)) continue;
    seen.add(s.colour);
    const g = t.seriesGrad[Number(s.colour.replace('series', ''))];
    defs.push(hGrad(`g-${s.colour}`, g.from, g.to));
  }
  return defs;
}

export function drawTitle(out, spec, t, width, pad, subtitleFitSize = 12) {
  assertFits(spec.title, 'the title', textWidth(spec.title, 17, 600), width - 2 * pad);
  assertFits(spec.title, 'the subtitle', textWidth(spec.subtitle ?? '', subtitleFitSize), width - 2 * pad);
  out.push(text(pad, pad + 16, spec.title, { size: 17, weight: 600, fill: t.ink, tracking: '-0.015em' }));
  if (spec.subtitle) out.push(text(pad, pad + 35, spec.subtitle, { size: 12, fill: t.ink3 }));
}

export function drawHeader(out, spec, t, { width, pad, subtitleFitSize = 12, swatchW, gap }) {
  drawTitle(out, spec, t, width, pad, subtitleFitSize);
  let y = pad;
  const items = spec.series.map((s) => ({ s, w: swatchW + textWidth(s.label, 12, s.strong ? 500 : 400) }));
  let lx = width - pad - (items.reduce((a, b) => a + b.w, 0) + Math.max(0, items.length - 1) * gap);
  const wrapped = pad + textWidth(spec.title, 17, 600) + 20 > lx, ly = wrapped ? (lx = pad, y += 44) : y + 6;
  for (const { s, w } of items) {
    out.push(`<rect x="${n(lx)}" y="${n(ly + 1)}" width="9" height="9" rx="2.5" fill="${swatchFill(s.colour, t)}"/>`,
      text(lx + 14, ly + 9.5, s.label, { size: 12, weight: s.strong ? 500 : 400, fill: s.strong ? t.ink : t.ink2 }));
    lx += w + gap;
  }
  return y + (wrapped ? 22 : 48);
}

export function drawCardHead(out, chartTitle, title, hint, hx, rightX, hy, maxW, hintSize, t) {
  assertFits(chartTitle, `header of "${title}"`, textWidth(title, 13, 600) + (hint ? textWidth(hint, hintSize) + 12 : 0), maxW);
  out.push(text(hx, hy, title, { size: 13, weight: 600, fill: t.ink }));
  if (hint) out.push(text(rightX, hy, hint, { size: hintSize, fill: t.ink3, anchor: 'end' }));
}

export function drawBarRow(out, { hx, py, rowH, label, detail, detailSize, detailDy, barX, barMaxW, barH, barGap, values, valStrs, scale, series, valRightX, valSize, valDy, ranges, t }) {
  if (detail) out.push(text(hx, py + 18, label, { size: 12.5, weight: 500, fill: t.ink }), text(hx, py + detailDy, detail, { size: detailSize, fill: t.ink3 }));
  else out.push(text(hx, py + rowH / 2 + 4, label, { size: 12.5, weight: 500, fill: t.ink }));
  const count = values.length;
  let by = py + (rowH - (count * barH + (count - 1) * barGap)) / 2;
  for (let i = 0; i < count; i++) {
    const s = series[i];
    out.push(`<rect x="${n(barX)}" y="${n(by)}" width="${n(barMaxW)}" height="${barH}" rx="3" fill="${t.track}"/>`);
    const barEl = bar(barX, by, values[i] * scale, barH, seriesFill(s.colour, t));
    if (barEl) out.push(barEl);
    if (ranges) {
      const [lo, hi] = ranges[i], xLo = barX + lo * scale, xHi = barX + hi * scale, wy = by + barH / 2;
      for (const [stroke, sw, cap] of [[t.mode === 'dark' ? '#08090B' : '#FFFFFF', 3.2, 3.5], [t.ink, 1.5, 3]]) {
        out.push(line(xLo, wy, xHi, wy, stroke, sw), line(xLo, wy - cap, xLo, wy + cap, stroke, sw), line(xHi, wy - cap, xHi, wy + cap, stroke, sw));
      }
    }
    out.push(text(valRightX, by + barH / 2 + valDy, valStrs[i], { size: valSize, weight: s.strong ? 600 : 400, fill: s.strong ? t.ink : t.ink2, anchor: 'end', mono: true }));
    by += barH + barGap;
  }
}

export function drawFooter(out, footer, t, width, pad, y) {
  if (!footer?.length) return y;
  y -= 2;
  for (const l of footer.flatMap((p) => wrap(p, 11.5, width - 2 * pad))) { out.push(text(pad, y + 12, l, { size: 11.5, fill: t.ink3 })); y += 16; }
  return y;
}

export const frame = (width, height, t, { title, desc, defs = [] }, body) => [
  `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 ${width} ${n(height)}" width="${width}" height="${n(height)}" role="img" aria-labelledby="t d" font-family="${esc(FONT)}">`,
  `<title id="t">${esc(title)}</title>`, `<desc id="d">${esc(desc)}</desc>`,
  ...(defs.length ? ['<defs>', ...defs, '</defs>'] : []),
  `<rect x="0.5" y="0.5" width="${width - 1}" height="${n(height - 1)}" rx="10" fill="${t.surface}" stroke="${t.border}"/>`,
  ...body, '</svg>', '',
].join('\n');
